use super::*;
use std::cmp::Reverse;

const BUDGET: usize = 209_247_968;
type Counts = [[u32; NEXP]; N_PHYS];

#[derive(Default)]
enum Learning {
    #[default]
    Idle,
    Collecting(Box<Counts>),
    Ready(Box<Counts>),
}

impl Learning {
    fn begin(&mut self) {
        if matches!(self, Self::Idle) {
            *self = Self::Collecting(Box::new([[0; NEXP]; N_PHYS]));
        }
    }

    fn observe(&mut self, layer: usize, expert: usize) {
        if let Self::Collecting(counts) = self {
            counts[layer][expert] = counts[layer][expert].saturating_add(1);
        }
    }

    fn finish(&mut self, eos: bool) {
        if matches!(self, Self::Collecting(_)) {
            let Self::Collecting(counts) = std::mem::take(self) else {
                unreachable!()
            };
            if eos && counts.iter().flatten().any(|&n| n > 0) {
                *self = Self::Ready(counts);
            }
        }
    }
}

fn select(counts: &Counts, bytes: &[usize; N_PHYS], mut spare: usize) -> [u128; N_PHYS] {
    let mut ranking = Vec::new();
    for (layer, row) in counts.iter().enumerate() {
        if bytes[layer] <= spare {
            ranking.extend(
                row.iter()
                    .enumerate()
                    .filter(|&(_, &n)| n != 0)
                    .map(|(id, &n)| (Reverse(n), layer, id)),
            );
        }
    }
    ranking.sort_unstable();
    let mut masks = [0; N_PHYS];
    for (_, layer, id) in ranking {
        if bytes[layer] <= spare {
            masks[layer] |= 1 << id;
            spare -= bytes[layer];
        }
    }
    masks
}

struct Layer {
    ids: u128,
    stacks: [DedicatedBuffer<u8>; 2],
}

#[derive(Default)]
pub(super) struct Cache {
    learning: Learning,
    layers: [Option<Layer>; N_PHYS],
    bytes: usize,
}

impl Cache {
    pub(super) fn observe(&mut self, layer: usize, expert: usize) {
        self.learning.observe(layer, expert);
    }

    pub(super) fn mask(&self, layer: usize) -> u128 {
        self.layers[layer].as_ref().map_or(0, |hot| hot.ids)
    }

    pub(super) fn args(&self, layer: usize, stream: &Arc<Stream>) -> [u32; 8] {
        let Layer { ids, stacks } = self.layers[layer].as_ref().unwrap();
        let gu = crate::driver::address(stacks[0].buffer().device_ptr(stream).0);
        let dn = crate::driver::address(stacks[1].buffer().device_ptr(stream).0);
        [
            gu as u32,
            (gu >> 32) as u32,
            dn as u32,
            (dn >> 32) as u32,
            *ids as u32,
            (*ids >> 32) as u32,
            (*ids >> 64) as u32,
            (*ids >> 96) as u32,
        ]
    }

    fn install(&mut self, model: &RuntimeModel, stream: &Arc<Stream>, spare: usize) -> Result<()> {
        let Learning::Ready(counts) = &self.learning else {
            return Ok(());
        };
        let bytes = std::array::from_fn(|layer| {
            let expert = model.layers[layer].experts.q4().unwrap();
            (expert.gu.expert_bytes + expert.dn.expert_bytes) as usize
        });
        let mut pairs = 0;
        for (layer, ids) in select(counts, &bytes, spare.min(BUDGET))
            .into_iter()
            .enumerate()
        {
            if ids == 0 {
                continue;
            }
            let expert = model.layers[layer].experts.q4().unwrap();
            let n = ids.count_ones() as usize;
            let alloc = |stride: u64| {
                DedicatedBuffer::allocate_words(
                    stream,
                    n * stride as usize,
                                    )
            };
            let Some(mut gu) = alloc(expert.gu.expert_bytes)? else {
                break;
            };
            let Some(mut dn) = alloc(expert.dn.expert_bytes)? else {
                break;
            };
            let mut upload = || -> Result<()> {
                for (w, dst) in [(expert.gu, &mut gu), (expert.dn, &mut dn)] {
                    let stride = w.expert_bytes as usize;
                    let mut out = 0;
                    for run in expert_runs(ids) {
                        let len = run.len() * stride;
                        let source = model.weights[layer].packed_span(
                            &model.g,
                            w.off as usize + run.start * stride,
                            len,
                        );
                        stream
                            .memcpy_htod(source, &mut dst.buffer_mut().slice_mut(out..out + len))?;
                        out += len;
                    }
                }
                Ok(())
            };
            if let Err(error) = upload() {
                fence_for_drop(stream);
                return Err(error);
            }
            self.layers[layer] = Some(Layer {
                ids,
                stacks: [gu, dn],
            });
            self.bytes += n * bytes[layer];
            pairs += n;
        }
        if self.bytes != 0 {
            self.learning = Learning::Idle;
            eprintln!(
                "[inkspren] Q4 hot experts: {pairs} pairs, {} bytes",
                self.bytes
            );
        }
        Ok(())
    }
}

impl Device {
    fn hot(&mut self) -> Option<&mut Cache> {
        match &mut self.weights {
            WeightStorage::Q4(cache) => cache.hot.as_mut(),
            #[cfg(feature = "iq3")]
            _ => None,
        }
    }

    pub(crate) fn begin_hot_turn(&mut self) {
        if let Some(hot) = self.hot().filter(|hot| hot.bytes == 0) {
            hot.learning.begin();
        }
    }

    /// Ends a turn that decoded alone. An error while giving the annex back only gets a log line:
    /// it must not end the server, and the next prefill asks for the annex again.
    pub(crate) fn finish_hot_turn(&mut self, eos: bool) {
        if let Some(hot) = self.hot() {
            hot.learning.finish(eos);
        }
        if let Err(error) = self.release_annex() {
            eprintln!("[experts] event=annex_release_failed error={error:?}");
        }
    }

    pub(crate) fn install_hot_pairs(
        &mut self,
        model: &RuntimeModel,
        reserve: usize,
    ) -> Result<()> {
        if !self
            .hot()
            .is_some_and(|hot| matches!(hot.learning, Learning::Ready(_)))
        {
            return Ok(());
        }
        let headroom = self.cache_headroom(reserve)?;
        let spare = headroom
            .hip_free
            .min(headroom.pci_free)
            .saturating_sub(headroom.reserve_bytes);
        let stream = Arc::clone(&self.stream);
        self.hot().unwrap().install(model, &stream, spare)
    }

    pub(crate) fn hot_pair_bytes(&self) -> usize {
        match &self.weights {
            WeightStorage::Q4(cache) => cache.hot.as_ref().map_or(0, |hot| hot.bytes),
            #[cfg(feature = "iq3")]
            _ => 0,
        }
    }

    /// Gives back all VRAM that only makes decode faster: the hot pairs and the annex.
    pub(crate) fn release_hot_pairs(&mut self) -> Result<()> {
        self.release_annex()?;
        if self.hot_pair_bytes() == 0 {
            return Ok(());
        }
        // Hot kernels are only launched from cold visits and never captured in a graph.
        // Their packed raw pointers may still be read by queued work on this stream.
        self.stream.synchronize()?;
        let hot = self.hot().unwrap();
        let mut error = None;
        for layer in hot.layers.iter_mut().filter_map(Option::take) {
            for stack in layer.stacks {
                if let Err(err) = stack.retire() {
                    error.get_or_insert(err);
                }
            }
        }
        eprintln!(
            "[inkspren] Q4 hot experts released: {} bytes",
            std::mem::take(&mut hot.bytes)
        );
        error.map_or(Ok(()), |err| Err(err.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_natural_nonempty_turn_supplies_training() {
        let mut l = Learning::default();
        l.begin();
        l.observe(3, 17);
        l.finish(false);
        l.begin();
        l.finish(true);
        assert!(matches!(l, Learning::Idle));
        l.begin();
        l.observe(7, 63);
        l.observe(7, 63);
        l.observe(7, 127);
        l.finish(true);
        l.begin();
        l.observe(3, 17);
        l.finish(false);
        let Learning::Ready(counts) = l else {
            panic!("lost complete turn")
        };
        assert_eq!((counts[3][17], counts[7][63], counts[7][127]), (0, 2, 1));
    }

    #[test]
    fn ranks_by_frequency_then_layer_then_id_and_never_splits_pairs() {
        let mut counts = [[0; NEXP]; N_PHYS];
        counts[1][127] = 10;
        counts[2][2] = 6;
        counts[2][3] = 6;
        counts[3][63] = 6;
        counts[4][1] = 1;
        let mut sizes = [4; N_PHYS];
        sizes[1] = 11;
        assert_eq!(select(&counts, &sizes, 3), [0; N_PHYS]);
        let masks = select(&counts, &sizes, 9);
        assert_eq!(masks[2], 0b1100);
        assert_eq!(masks.iter().map(|mask| mask.count_ones()).sum::<u32>(), 2);
        let masks = select(&counts, &sizes, 15);
        assert_eq!(masks[1], 1u128 << 127);
        assert_eq!(masks[2], 1 << 2);
        assert_eq!(masks.iter().map(|mask| mask.count_ones()).sum::<u32>(), 2);
    }
}

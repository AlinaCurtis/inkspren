use crate::model::{E, FF, HD, NEXP, NH, NKV, NREL, TOPK};
use inkspren_core::guidance::Guidance;
use std::ops::Range;

// ----------------------------------------------------------------------------- activation arena (f32 offsets)
#[derive(Clone, Copy)]
pub struct Arena {
    pub q: u32,
    pub gate: u32,
    pub k: u32,
    pub v: u32,
    pub rel: u32,
    pub sink: u32,
    pub kdyn: u32,
    pub vdyn: u32,
    pub attn_g: u32,
    pub inp: [u32; 3],
    pub msg: [u32; 4],
    pub cin: [u32; 3],
    pub ctrlg: [u32; 4],
    pub ssp: [u32; 4],
    pub cat: [u32; 4],
    pub fin: u32,
    pub finc: u32,
    pub fout: u32,
    pub rlog: u32,
    pub sel_log: u32,
    pub act: u32,
    pub part: u32,
    pub logits: u32,
    pub amax: u32,
    pub loopcd_reference: Option<u32>,
    pub max_split: u32,
    pub stride: u32,
}
pub(crate) const N_VEC: usize = 16;
/// `sel_log` offset of an entry past every visit's (`N_SLOT` of 64): the next cold layer's
/// predicted top-k during decode (see `Spill::predicted`).
pub(crate) const PREDICTED_SEL: u32 = 63 * 16;
pub(crate) const ARGMAX_PARTS: usize = 128;

impl Arena {
    pub(crate) fn new(
        max_split: usize,
        vocab_pad: usize,
        width: usize,
        guidance: Guidance,
    ) -> Arena {
        let mut o = (N_VEC * E) as u32;
        let mut take = |n: usize| {
            let r = o;
            o += n.div_ceil(64) as u32 * 64;
            r
        };
        let q = take(NH * HD);
        let gate = take(NH * HD);
        let k = take(NKV * HD);
        let v = take(NKV * HD);
        let rel = take(NH * NREL);
        let sink = take(NH);
        let kdyn = take(32);
        let vdyn = take(32);
        let attn_g = take(NH * HD);
        let inp = [take(E), take(E), take(E)];
        let msg = [take(E), take(E), take(E), take(E)];
        let cin = [take(E), take(E), take(E)];
        let ctrlg = [take(64), take(64), take(64), take(64)];
        let ssp = [take(128), take(128), take(128), take(128)];
        let cat = [take(2 * E), take(2 * E), take(2 * E), take(2 * E)];
        let fin = take(E);
        let finc = take(E);
        let fout = take(E);
        let rlog = take(NEXP);
        let sel_log = take(64 * 16);
        let act = take(TOPK * FF);
        let part = take(NH * max_split * (HD + 2));
        let loopcd_reference = match guidance {
            Guidance::Off => None,
            Guidance::Hidden => Some(take(2 * E)),
        };
        let stride = o;
        // The head projects one row at a time. The staged Q4 router borrows
        // this tail before the head runs, outside every row's live operands.
        let logits = stride * width as u32;
        let amax = logits + vocab_pad.max(width * TOPK).next_multiple_of(64) as u32;
        Arena {
            q,
            gate,
            k,
            v,
            rel,
            sink,
            kdyn,
            vdyn,
            attn_g,
            inp,
            msg,
            cin,
            ctrlg,
            ssp,
            cat,
            fin,
            finc,
            fout,
            rlog,
            sel_log,
            act,
            part,
            logits,
            amax,
            loopcd_reference,
            max_split: max_split as u32,
            stride,
        }
    }

    pub(crate) fn rows(self, rows: Range<usize>) -> Range<usize> {
        let stride = self.stride as usize;
        rows.start * stride..rows.end * stride
    }

    pub(crate) fn allocation_words(self) -> usize {
        self.amax as usize + 2 * ARGMAX_PARTS
    }

    pub fn vec(i: usize) -> u32 {
        (i * E) as u32
    }
}

/// Round-robin vector allocator that never hands out a vector whose bit is live.
#[derive(Clone, Copy)]
pub(crate) struct VecAlloc {
    pub(crate) next: usize,
    pub(crate) n: usize,
}

/// Bit `v` is set while vector `v` is still read by a residual block, a pin or the
/// current input. Building it costs no allocation.
#[derive(Clone, Copy, Default)]
pub(crate) struct Live(pub(crate) u32);

impl Live {
    #[inline]
    pub(crate) fn keep(&mut self, vector: usize) {
        debug_assert!(vector < 32);
        self.0 |= 1 << vector;
    }
}

impl VecAlloc {
    pub(crate) fn alloc(&mut self, live: Live) -> usize {
        for _ in 0..self.n {
            let c = self.next;
            self.next = (self.next + 1) % self.n;
            if c != 0 && live.0 & (1 << c) == 0 {
                return c;
            }
        }
        panic!("vector pool exhausted");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PrefillPolicy, MAX_SPLIT};

    #[test]
    fn output_scratch_follows_all_rows_and_hidden_references() {
        const VOCAB_PAD: usize = 201_024;
        for policy in [
            PrefillPolicy::Reference,
            PrefillPolicy::ReferenceWide,
            PrefillPolicy::Fast,
        ] {
            let width = policy.width();
            let split = if policy.is_fast() { 8 } else { MAX_SPLIT };
            let off = Arena::new(split, VOCAB_PAD, width, Guidance::Off);
            let hidden = Arena::new(split, VOCAB_PAD, width, Guidance::Hidden);
            assert_eq!(off.loopcd_reference, None);
            assert_eq!(hidden.loopcd_reference, Some(off.stride));
            assert_eq!(hidden.stride, off.stride + (2 * E) as u32);
            for arena in [off, hidden] {
                assert_eq!(arena.rows(0..width).end, arena.logits as usize);
                assert_eq!(arena.amax - arena.logits, VOCAB_PAD as u32);
                assert_eq!(
                    arena.allocation_words() - arena.amax as usize,
                    2 * ARGMAX_PARTS
                );
                assert!(arena.fout as usize + E <= arena.rows(0..1).end);
                let final_row = arena.rows(width - 1..width);
                assert!(final_row.start + arena.sel_log as usize + 48 * 2 * TOPK <= final_row.end);
                assert!(48 * 2 * TOPK <= PREDICTED_SEL as usize);
                assert!(arena.sel_log + PREDICTED_SEL + (2 * TOPK) as u32 <= arena.act);
                assert!(arena.logits as usize + width * TOPK <= arena.amax as usize);
            }
        }
    }

    #[test]
    fn small_vocabulary_still_leaves_room_for_the_fast_route_gather() {
        let width = PrefillPolicy::Fast.width();
        let arena = Arena::new(8, 129, width, Guidance::Off);
        assert_eq!(arena.amax as usize - arena.logits as usize, width * TOPK);
    }

    #[test]
    fn single_split_kv4_arena_fits_moe_sum_and_saves_stride() {
        let split8 = Arena::new(8, 201_024, 512, Guidance::Hidden);
        let split1 = Arena::new(1, 201_024, 512, Guidance::Hidden);
        assert!(split1.part as usize + E <= split1.stride as usize);
        assert_eq!(split8.stride - split1.stride, 21_824);
    }
}

pub(crate) mod decode_graph;
pub(crate) mod prefill;
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) mod prefill_graph;

/// The residual inputs a mix job reads: every live block start, then the new vector.
fn live_states(blocks: &[usize]) -> ArrayVec<usize, 6> {
    blocks.iter().copied().collect()
}

/// Per-row expert operands of one grouped launch.
#[derive(Clone, Copy)]
enum Routed<'a> {
    /// Every row addresses one token-local layout, shifted by the arena stride.
    Uniform(&'a MoeArgs),
    Rows(&'a [MoeArgs]),
}

impl Routed<'_> {
    fn at(&self, row: usize) -> &MoeArgs {
        match self {
            Self::Uniform(moe) => moe,
            Self::Rows(rows) => &rows[row],
        }
    }
}

use super::abi::*;
use super::arena::{Arena, Live, VecAlloc, ARGMAX_PARTS, N_VEC, PREDICTED_SEL};
use super::KernelId;
use inkspren_core::traversal::Blocks;
use arrayvec::ArrayVec;
use super::cache::Geometry;
use super::decode_graph::GraphBuilder;
use super::device::{DecodeBindings, Device};
#[cfg(feature = "iq3")]
use super::iq3_dispatch::{ExpertRows, PostOffsets};
use super::model::*;
use super::prefill::PrefillPolicy;
use super::{ImageRows, LogitReadout};
use super::Result;
use inkspren_core::gguf::{T_BF16, T_IQ3_XXS, T_IQ4_XS, T_Q4_K, T_Q5_K, T_Q6_K, T_Q8_0};
use crate::driver::LaunchConfig;
use inkspren_core::traversal::Visit;
use std::ops::Range;
use std::sync::OnceLock;

/// The flash sliding-window prefill kernel (lever 24). On by default on CUDA since 2026-12-08;
/// `INK_SWA_FLASH=0` brings back the old kernel. KV8 caches always use the old kernel.
pub(crate) fn swa_flash_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "cuda") && !env_is_zero("INK_SWA_FLASH"))
}

/// One launch per sliding-window visit instead of 128-row tiles (with the flash kernel only).
/// On by default; `INK_SWA_WIDE=0` turns it off.
pub(crate) fn swa_wide_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| swa_flash_enabled() && !env_is_zero("INK_SWA_WIDE"))
}

fn env_is_zero(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "0")
}

pub(crate) fn log_swa_switches(encoding: super::cache::Encoding) {
    if !cfg!(feature = "cuda") || encoding.is_kv8() {
        return;
    }
    if !swa_flash_enabled() {
        eprintln!("[inkspren] CUDA SWA: old kernel (INK_SWA_FLASH=0)");
    } else if swa_wide_enabled() {
        eprintln!("[inkspren] CUDA SWA: flash kernel + wide launch enabled (default; INK_SWA_FLASH=0 or INK_SWA_WIDE=0 turns them off)");
    } else {
        eprintln!("[inkspren] CUDA SWA: flash kernel enabled, wide launch off (INK_SWA_WIDE=0)");
    }
}

mod controller;
mod loopcd;
#[cfg(any(feature = "rocm", feature = "cuda"))]
mod multistream;
mod packed_dense;
mod tail;
#[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
mod whole_decode;
#[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
pub(super) mod verify_graph;
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(super) mod wavefront;

use packed_dense::Projection;

const SPLIT_TARGET: usize = 8;
const TENSOR_QUERY_TILE: usize = 16;

fn split_work(nkeys: usize) -> (usize, usize) {
    let kps = 32 * nkeys.div_ceil(32 * SPLIT_TARGET);
    (kps, nkeys.div_ceil(kps))
}

/// `INK_WHT_TRACE=<path>` appends one record per batch-1 sparse visit with cold pages:
/// u32 words `[0x57544831, slot, pos, far, cold_pages, words, cache_pages]`, then for each
/// KV head `words` mask words over the cold pages (bits >= cold_pages are device pages).
fn trace_head_masks(
    stream: &std::sync::Arc<crate::driver::Stream>,
    a: &super::cache::pager::wht::SparseArgs,
    slot: usize,
    pos: usize,
    cold_pages: usize,
    cache_pages: usize,
) {
    use std::io::Write;
    use std::sync::{Mutex, OnceLock};
    static TRACE: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = OnceLock::new();
    let Some(trace) = TRACE
        .get_or_init(|| {
            let path = std::env::var_os("INK_WHT_TRACE")?;
            let file = std::fs::File::create(&path)
                .unwrap_or_else(|e| panic!("INK_WHT_TRACE={}: {e}", path.to_string_lossy()));
            Some(Mutex::new(std::io::BufWriter::new(file)))
        })
        .as_ref()
    else {
        return;
    };
    let far = a.far as usize;
    let (base, row) = a.mask_layout();
    // SAFETY: group 0's masks lie inside the selector scratch or the pass-shared store, which
    // outlive this stream-ordered copy; the view is leaked, never freed.
    let view = unsafe { crate::driver::upgrade_ptr::<u32>(stream, base, (NKV - 1) * row + a.mask_words()) }
        .expect("wrap selector scratch");
    let host = stream.clone_dtoh(&view);
    crate::driver::leak_slice(view);
    let host = host.expect("read selector masks");
    let words = cold_pages.div_ceil(32);
    let mut record = vec![
        0x5754_4831,
        slot as u32,
        pos as u32,
        far as u32,
        cold_pages as u32,
        words as u32,
        cache_pages as u32,
    ];
    for g in 0..NKV {
        record.extend_from_slice(&host[g * row..][..words]);
    }
    let bytes: Vec<u8> = record.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut out = trace.lock().unwrap();
    out.write_all(&bytes).and_then(|()| out.flush()).expect("write INK_WHT_TRACE");
}

#[cfg(feature = "cuda")]
fn cuda_dp4a_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("INK_CUDA_DP4A").is_none_or(|v| v != "0"))
}

/// CUDA IQ3_XXS decode matvec with all of a warp's weight loads first (`k_mv_iq3_xxs_lf`,
/// lever 8 item 6, DECODE_ITEMS.md): on unless `INK_IQ3_LF=0`. Both give the same output.
#[cfg(feature = "cuda")]
fn iq3_lf_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("INK_IQ3_LF").is_none_or(|v| v != "0"))
}

/// CUDA B1 mixes write the next dp4a matvec's input pre-quantized as well, so that matvec
/// needs no `k_quant_x_q8_b1` launch (lever 8 item 5, DECODE_ITEMS.md): on unless
/// `INK_MIX_Q8=0`. Both give the same output.
#[cfg(feature = "cuda")]
fn mix_q8_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("INK_MIX_Q8").is_none_or(|v| v != "0"))
}

/// Words of one pre-quantized dp4a input of `k` values: 8 packed words, a scale and a sum per 32.
#[cfg(feature = "cuda")]
const fn preq_words(k: u32) -> u32 {
    (k / 32) * 10
}

/// CUDA K-quant decode matvecs with U blocks' loads first (`k_mv_q{4,5,6}k_dp4a_preq_lf{2,3}`,
/// lever 8 item 6, DECODE_ITEMS.md): `INK_QK_LF=0|2|3`, default 2 (fastest in-stream,
/// 2026-12-12). All give the same output.
#[cfg(feature = "cuda")]
fn qk_lf() -> u32 {
    static U: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *U.get_or_init(|| match std::env::var("INK_QK_LF").as_deref() {
        Ok("0") => 0,
        Ok("3") => 3,
        _ => 2,
    })
}

/// CUDA K-quant dense prefill with staged activations and 64-token tiles: on unless
/// `INK_QK_STAGED=0`. Both kernels give the same output.
fn qk_staged() -> bool {
    static STAGED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STAGED.get_or_init(|| std::env::var_os("INK_QK_STAGED").is_none_or(|v| v != "0"))
}

/// CUDA Q8_0 dense prefill with coalesced staging of weights and pre-quantized activations
/// (`k_mv_q8_wmma_staged`): on unless `INK_Q8_STAGED=0`. Both kernels give the same output.
fn q8_staged() -> bool {
    static STAGED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STAGED.get_or_init(|| std::env::var_os("INK_Q8_STAGED").is_none_or(|v| v != "0"))
}

/// CUDA Q8_0 prefill launches with few 64-row tiles (loop controllers' down projections, the
/// router) run `k_mv_q8_wmma16`, 16-token tiles: on unless `INK_Q8_TILE16=0`. Same output.
fn q8_tile16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("INK_Q8_TILE16").is_none_or(|v| v != "0"))
}

/// CUDA Q8_0 prefill v2 (`k_quant_x_q8_split` + `k_mv_q8_wmma_split{128,64,32,16}`, lever 4 v2):
/// on unless `INK_Q8_V2=0`. Bit-identical to `k_mv_q8_wmma`.
fn q8_v2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("INK_Q8_V2").is_none_or(|v| v != "0"))
}

/// CUDA pre-quantization of small-row Q8_0 prefill launches (`total_nrows < 512`, i.e. the loop
/// controllers' down projections and the MoE router): on unless `INK_Q8_CTRL_PREQ=0` or
/// `INK_Q8_V2=0`. Bit-identical to `k_mv_q8_wmma`.
fn q8_ctrl_preq() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        q8_v2() && std::env::var_os("INK_Q8_CTRL_PREQ").is_none_or(|v| v != "0")
    })
}

fn q8_staged_geom_fits(s: &Seg, stride: u32) -> bool {
    let offset = (u64::from(s.w_hi) << 32) | u64::from(s.w_lo);
    stride.is_multiple_of(4)
        && s.k.is_multiple_of(256)
        && s.row_bytes.is_multiple_of(16)
        && s.nrows.is_multiple_of(64)
        && offset.is_multiple_of(8)
}

/// Whether `k_mv_q8_wmma_staged` can run segment `s`: pre-quantized activations in a 4-word
/// aligned slot and stride (uint4 copies), K a multiple of 256 so rows are 16-byte multiples and
/// 4-block weight segments 8-byte aligned (uint2 copies), and whole 64-row tiles.
fn q8_staged_fits(s: &Seg, stride: u32) -> bool {
    s.in2_off >= 0 && s.in2_off % 4 == 0 && q8_staged_geom_fits(s, stride)
}

/// Key blocks per q load in the KV4 page fold: `INK_FOLD_KB=1|2|4` (default 4). Every setting
/// gives the same output.
fn fold_key_blocks() -> usize {
    static BLOCKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BLOCKS.get_or_init(|| match std::env::var("INK_FOLD_KB").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 4,
    })
}

/// The tensor-core KV4 prefill fold (`k_wht_fold_pages_kv4_tc`, CUDA only): on by default,
/// `INK_FOLD_TC=0` keeps the scalar fold. Decode (one row) always uses the scalar fold.
fn fold_tensor_cores() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "cuda") && std::env::var("INK_FOLD_TC").as_deref() != Ok("0")
    })
}

fn image_row(images: &[ImageRows], pos: usize) -> Option<(&ImageRows, usize)> {
    images.iter().find_map(|rows| rows.row(pos).map(|row| (rows, row)))
}

pub(super) struct Step<'a> {
    model: &'a RuntimeModel,
    device: &'a mut Device,
    cache: &'a Geometry,
    pager: Option<&'a mut super::cache::pager::Pager>,
    ar: Arena,
    weight: usize,
    sliding: bool,
    visit: usize,
    arena_index: usize,
    row_offset: usize,
    reuse_experts: bool,
    generation: bool,
    recording: Option<(GraphBuilder, DecodeBindings)>,
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    whole_meta: Option<[u32; 2]>,
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    draft_rows: usize,
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    verifier_prefix: [u32; 3],
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    verify_live: Option<verify_graph::LiveInputs>,
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    paged_capture: Option<verify_graph::PagedCapture>,
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    verify_patch_eager: bool,
    prefill: PrefillPolicy,
    ms_strict_width: Option<usize>,
    /// Inputs the last launch, a CUDA B1 mix, also wrote pre-quantized: (float offset, Q8 slot).
    /// Only the next launch may use them: `mv_in` takes them, every other launch clears them.
    #[cfg(feature = "cuda")]
    prequant: ArrayVec<(u32, u32), 3>,
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    ms_rows: Option<&'a [inkspren_core::multistream::tick::Row]>,
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    ms_visit: Option<Visit>,
    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    shared_history: Option<&'a crate::serve::sharing::Master>,
}

impl<'a> Step<'a> {
    fn is_verify_live(&self) -> bool {
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        {
            self.verify_live.is_some()
        }
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        {
            false
        }
    }

    pub(super) fn new(
        model: &'a RuntimeModel,
        device: &'a mut Device,
        cache: &'a Geometry,
        ar: Arena,
        prefill: PrefillPolicy,
    ) -> Self {
        Self {
            model,
            device,
            cache,
            pager: None,
            ar,
            weight: EMBED_SET,
            sliding: true,
            visit: 0,
            arena_index: 0,
            row_offset: 0,
            reuse_experts: false,
            generation: false,
            recording: None,
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            whole_meta: None,
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            draft_rows: 0,
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            verifier_prefix: [0; 3],
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            verify_live: None,
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            paged_capture: None,
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            verify_patch_eager: false,
            prefill,
            ms_strict_width: None,
            #[cfg(feature = "cuda")]
            prequant: ArrayVec::new(),
            #[cfg(any(feature = "rocm", feature = "cuda"))]
            ms_rows: None,
            #[cfg(any(feature = "rocm", feature = "cuda"))]
            ms_visit: None,
            #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
            shared_history: None,
        }
    }

    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(super) fn use_shared_history(
        &mut self,
        master: &'a crate::serve::sharing::Master,
    ) {
        self.shared_history = Some(master);
    }

    pub(super) fn use_pager(&mut self, pager: Option<&'a mut super::cache::pager::Pager>) {
        self.pager = pager;
    }

    fn paged_attention(
        &mut self,
        slot: usize,
        base: AttnArgs,
        rows: usize,
        remaining: usize,
    ) -> Result<()> {
        use super::cache::pager::TILE_ROWS;
        use super::paged_attention::{windows, HistoryTile, MultiArgs, PagedArgs, SPLITS};
        let stride = self.ar.stride as usize;
        let (act, arena_stride) = self.act_rows(remaining);
        let arena_base = u32::try_from((remaining - 1) * stride)?;
        let weight = self.weight;
        let pos = base.pos as usize;
        // Positions are unbounded (a session may run past the GGUF metadata), so the
        // scale is formed for the rows of this tile only.
        let mut tau = [0.; super::paged_attention::MAX_QUERIES];
        for (scale, at) in tau.iter_mut().zip(pos..pos + rows) {
            *scale = full_tau(self.model, at);
        }
        let args = PagedArgs::new(base, arena_base, arena_stride, &tau[..rows]);
        if self.pager.as_ref().is_some_and(|p| p.wht.is_some()) {
            return self.wht_attention(slot, args, pos, rows, act);
        }
        let pager = self.pager.as_deref_mut().expect("paged full attention");
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let journal = self.verifier_prefix;
        let issue = |device: &mut Device,
                     name: KernelId,
                     args: &PagedArgs,
                     (x, y, z): (usize, usize, usize),
                     kv: Option<&mut crate::driver::Buffer<u16>>| {
            let config = LaunchConfig {
                grid_dim: (x as u32, y as u32, z as u32),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let pack = ArgPack::new(std::slice::from_ref(args));
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            let (name, pack) = if name == KernelId::PagedKvPrepare && journal != [0; 3] {
                (KernelId::PagedKvPreparePrefix, ArgPack::with_prefix(args, journal))
            } else {
                (name, pack)
            };
            device.dispatch_kv(
                name,
                &pack,
                config,
                weight,
                false,
                act.clone(),
                kv,
            )
        };
        let tensor = rows >= 16;
        let (history, current, grid) = if tensor {
            (
                KernelId::PagedTensorHistory,
                KernelId::PagedTensorCurrent,
                (rows.div_ceil(16), NH, 1),
            )
        } else {
            (
                KernelId::PagedAttnHistory,
                KernelId::PagedAttnCurrent,
                (rows, SPLITS, NKV),
            )
        };
        pager.check_start(slot, pos)?;
        let kv8 = self.cache.encoding().is_kv8();
        issue(
            self.device,
            KernelId::PagedKvPrepare,
            &args,
            (NKV, 1, 1),
            kv8.then_some(&mut pager.current),
        )?;
        let origin = pager.resident_rows;
        let vector_words = base.istr as usize;
        let head_stride = base.gstr as usize;
        let mut start = 0;
        let mut page_index = 0;
        if self.generation && rows == 1 {
            page_index = pager.device_pages(slot);
            let prefix = HistoryTile::prefix(
                0,
                origin,
                base.k_base as usize,
                base.v_base as usize,
                head_stride,
                vector_words,
            );
            let v8 = pager.has_v8_pages(slot);
            for (first, count) in windows(origin.div_ceil(TILE_ROWS) + page_index) {
                let multi = MultiArgs::new(args, origin, prefix, first, count, 0);
                let (table, scratch) = pager.window(slot);
                self.device
                    .paged_window(&multi, count, act.clone(), table, scratch, v8)?;
            }
            start = (origin + page_index * TILE_ROWS).min(pos);
        } else {
            while start < origin {
                let n = (origin - start).min(TILE_ROWS);
                let tile = HistoryTile::prefix(
                    start,
                    n,
                    base.k_base as usize + start * vector_words,
                    base.v_base as usize + start * vector_words,
                    head_stride,
                    vector_words,
                );
                issue(
                    self.device,
                    history,
                    &args.history(tile, start == 0),
                    grid,
                    None,
                )?;
                start += n;
            }
        }
        for i in page_index..pager.page_count(slot) {
            let (page, n, packed) = pager.page(self.device, slot, i, i % 2)?;
            let reader = match (packed, tensor) {
                (true, true) => KernelId::PagedTensorHistoryV8,
                (true, false) => KernelId::PagedAttnHistoryV8,
                (false, _) => history,
            };
            issue(
                self.device,
                reader,
                &args.history(HistoryTile::packed(start, n, vector_words), start == 0),
                grid,
                Some(page),
            )?;
            start += n;
        }
        assert_eq!(start, pos);
        issue(self.device, current, &args.current(start == 0), grid, None)?;
        if !tensor {
            issue(
                self.device,
                KernelId::PagedAttnFinish,
                &args,
                (NH, rows, 1),
                None,
            )?;
        }
        if !kv8 {
            issue(
                self.device,
                KernelId::PagedKvPack,
                &args.pack(0),
                (rows, NKV, 1),
                Some(&mut pager.current),
            )?;
        }
        pager.commit(self.device, slot, pos..pos + rows)
    }

    fn wht_attention(
        &mut self,
        slot: usize,
        base: super::paged_attention::PagedArgs,
        pos: usize,
        rows: usize,
        act: std::ops::Range<usize>,
    ) -> Result<()> {
        use super::cache::pager::wht::{
            far_pages, fold_shape, FetchArgs, FoldArgs, Page, RecentArgs, SparseArgs, WhtArgs,
            PAGE_ROWS, QUERY_GROUP, SELECT_TILE_PAGES,
        };
        use super::driver::Buffer;
        use super::paged_attention::{HistoryTile, PAGE_ROWS as RAW_TILE, SPLITS};
        use super::driver::{DevicePtr, DevicePtrMut};
        let pager = self.pager.as_deref_mut().unwrap();
        let overhead = pager.allocated_workspace().0;
        let pool = pager.wht.as_mut().unwrap();
        let end = pos + rows;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let journal = self.verifier_prefix;
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let journal = [0; 3];
        let independent = journal != [0; 3] && pool.mode == super::cache::pager::wht::Mode::Kv4;
        let hybrid = pool.recent.is_some();
        let (k, v, cap) = self.cache.slot(slot);
        let [k, v, cap] = [k as usize, v as usize, cap as usize];
        let encoding = self.cache.encoding();
        let kv8 = encoding.is_kv8();
        let vw = encoding.vector_words();
        if hybrid {
            pool.import_until(self.device, overhead, slot, [k, v, cap], pos, encoding, false)?;
        } else {
            assert_eq!(pool.visits[slot].rows, pos);
            pool.reserve(self.device, overhead, slot, end)?;
        }
        // Cold pages imply eager decode: their selector readback already waits on the host.
        if rows == 1 && pool.visits[slot].first_device > 0 {
            pool.grow_cold_cache(self.device, overhead)?;
        }
        let stream = self.device.stream.clone();
        let launch = |device: &mut Device,
                      name,
                      args: &ArgPack,
                      grid,
                      block,
                      kv: Option<&mut Buffer<u16>>| {
            device.dispatch_kv(
                name,
                args,
                LaunchConfig {
                    grid_dim: grid,
                    block_dim: (block, 1, 1),
                    shared_mem_bytes: 0,
                },
                self.weight,
                false,
                act.clone(),
                kv,
            )
        };
        let issue =
            |device: &mut Device, name, args: &ArgPack, grid, kv: Option<&mut Buffer<u16>>| {
                launch(device, name, args, grid, 128, kv)
            };
        let mean_keys = pool.mean_keys(self.device)?;
        let prepared = WhtArgs {
            chunk: base,
            visit: slot as u32,
            mode: pool.mode,
            page_start: 0,
            valid_rows: 0,
            first_row: 0,
            row_count: 0,
            v2: pool.v2,
            mu: [mean_keys as u32, (mean_keys >> 32) as u32],
        };
        let packed = |a| ArgPack::new(&[a]);
        let prepare = (KernelId::PagedKvPrepare, ArgPack::new(&[base]));
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let prepare = if journal == [0; 3] { prepare } else {
            (KernelId::PagedKvPreparePrefix, ArgPack::with_prefix(&base, journal))
        };
        issue(
            self.device,
            prepare.0,
            &prepare.1,
            (NKV as u32, 1, 1),
            kv8.then_some(&mut pager.current),
        )?;
        let head_grid = (rows as u32, NKV as u32, 1);
        // Compute exact recent partials before the sparse query transform overwrites Q/R.
        let recent = if let Some(recent) = &mut pool.recent {
            let start = far_pages(pos) * PAGE_ROWS;
            assert!(end - start <= cap);
            let grid = (rows as u32, SPLITS as u32, NKV as u32);
            let mut first = start;
            while first < pos {
                let ring = first % cap;
                let count = (pos - first).min(RAW_TILE).min(cap - ring);
                let tile = HistoryTile::prefix(first, count, k + ring * vw, v + ring * vw,
                                               cap * vw, vw);
                issue(self.device, KernelId::PagedAttnHistory,
                      &ArgPack::new(&[base.history(tile, first == start)]), grid, None)?;
                first += count;
            }
            issue(self.device, KernelId::PagedAttnCurrent,
                  &ArgPack::new(&[base.current(pos == start)]), grid, None)?;
            let (ptr, guard) = recent.states.device_ptr_mut(&stream);
            let args = ArgPack::new(&[RecentArgs::new(base, ptr as usize, slot)]);
            issue(self.device, KernelId::WhtRecentSave, &args, (NH as u32, rows as u32, 1), None)?;
            Some((args, guard))
        } else { None };
        issue(
            self.device,
            KernelId::WhtQuery,
            &packed(prepared),
            head_grid,
            None,
        )?;
        let fold_kernel = match pool.mode {
            super::cache::pager::wht::Mode::Kv4 if independent => KernelId::WhtFoldPagesKv4Independent,
            super::cache::pager::wht::Mode::Kv4 => KernelId::WhtFoldPagesKv4,
            #[cfg(test)]
            super::cache::pager::wht::Mode::K3V2 => KernelId::WhtFoldPages,
        };
        let visit = &mut pool.visits[slot];
        let logical_pages = if hybrid { far_pages(pos) } else { end.div_ceil(PAGE_ROWS) };
        let hot = visit.first_device..logical_pages;
        let table_slice = (!hot.is_empty()).then(|| visit.table.as_ref().unwrap().slice(hot.clone()));
        let (table, table_guard) = table_slice.as_ref().map_or((0, None), |table| {
            let (ptr, guard) = table.device_ptr(&stream);
            (ptr as usize, Some(guard))
        });
        let (_, tiles) = fold_shape(logical_pages, rows);
        let (partial, partial_guard) = if tiles > 1 {
            let (ptr, guard) = pool.partial.as_mut().unwrap().device_ptr_mut(&stream);
            (ptr as usize, Some(guard))
        } else {
            (0, None)
        };
        // `reused`: an earlier pass of this layer already selected these rows' pages
        // (INK_KV4_SHARE_SELECT), so the masks are in place and the selector must not run.
        let mut attend = |device: &mut Device, sparse: Option<SparseArgs>, reused: bool| -> Result<()> {
            let groups = if independent { rows } else { rows.div_ceil(QUERY_GROUP) };
            let scored = sparse.filter(|a| a.top > 0 && a.top < a.far);
            if let Some(a) = scored.filter(|_| !reused) {
                // Score page tiles across the device, then pick each group's top pages.
                let (score, topk) = if independent {
                    (KernelId::WhtSelectScoreIndependent, KernelId::WhtSelectTopkIndependent)
                } else {
                    (KernelId::WhtSelectScore, KernelId::WhtSelectTopk)
                };
                let args = ArgPack::new(&[a]);
                let tiles = (a.far as usize).div_ceil(SELECT_TILE_PAGES);
                launch(device, score, &args, (groups as u32, NKV as u32, tiles as u32), 256, None)?;
                launch(device, topk, &args, (groups as u32, NKV as u32, 1), 256, None)?;
            }
            if !hybrid {
                let append = ArgPack::new(&[FoldArgs::new(
                    prepared,
                    sparse,
                    table as usize,
                    partial,
                    hot.clone(),
                    rows,
                    true,
                )]);
                issue(device, KernelId::WhtAppendChunk, &append, head_grid, None)?;
                let sealed = end / PAGE_ROWS - pos / PAGE_ROWS;
                if sparse.is_some() && sealed != 0 {
                    issue(
                        device,
                        KernelId::WhtSealChunk,
                        &append,
                        (NKV as u32, sealed as u32, 1),
                        None,
                    )?;
                }
            }
            let fold_with = |device: &mut Device,
                             table: usize,
                             range: std::ops::Range<usize>,
                             emit,
                             per_head|
             -> Result<()> {
                let (_, tiles) = fold_shape(range.len(), rows);
                let args = ArgPack::new(&[FoldArgs::new(
                    prepared, sparse, table, partial, range, rows, emit,
                )
                .per_head(per_head)]);
                if rows > 1 && tiles == 1 && fold_kernel == KernelId::WhtFoldPagesKv4 && fold_tensor_cores() {
                    // One CTA per (16-row selection group, KV head, query head).
                    let grid = (rows.div_ceil(QUERY_GROUP) as u32, NKV as u32, (NH / NKV) as u32);
                    return issue(device, KernelId::WhtFoldPagesKv4Tc, &args, grid, None);
                }
                let kernel = match fold_key_blocks() {
                    1 if fold_kernel == KernelId::WhtFoldPagesKv4 => KernelId::WhtFoldPagesKv4Kb1,
                    2 if fold_kernel == KernelId::WhtFoldPagesKv4 => KernelId::WhtFoldPagesKv4Kb2,
                    _ => fold_kernel,
                };
                issue(
                    device,
                    kernel,
                    &args,
                    (rows as u32, NKV as u32, tiles as u32),
                    None,
                )?;
                if tiles > 1 {
                    issue(device, KernelId::WhtMergePages, &args, (1, NH as u32, 1), None)?;
                }
                Ok(())
            };
            let fold = |device: &mut Device, table, range, emit| fold_with(device, table, range, emit, false);
            if hot.start != 0 {
                let cold = &mut pool.cold;
                let mut gpu_done = false;
                if rows == 1 && super::cache::pager::wht::cold::gpu_cache_enabled() {
                    if let Some(a) = scored {
                        assert!(
                            hot.start <= a.far as usize,
                            "wht hot.start > a.far: slot={slot} pos={pos} rows={rows} hybrid={hybrid} hot={hot:?} a_far={} visit_rows={} visit_pages={}",
                            a.far,
                            visit.rows,
                            visit.pages.len()
                        );
                        let cache_pages = cold.cache_pages();
                        if let Some(table_buf) = cold.fetch_cached_gpu(
                            &stream,
                            slot,
                            &visit.pages,
                            hot.start,
                            &a,
                            |lookup_args, gather_args, grid_x| {
                                let p_lookup = ArgPack::new(&[lookup_args]);
                                launch(device, KernelId::WhtCacheLookup, &p_lookup, (1, 1, 1), 256, None)?;
                                let p_gather = ArgPack::new(&[gather_args]);
                                launch(
                                    device,
                                    KernelId::WhtGatherHeadsIndirect,
                                    &p_gather,
                                    (grid_x, 4, 1),
                                    256,
                                    None,
                                )
                            },
                        )? {
                            trace_head_masks(&stream, &a, slot, pos, hot.start, cache_pages);
                            let (ptr, guard) = table_buf.device_ptr(&stream);
                            fold_with(device, ptr as usize, 0..hot.start, false, true)?;
                            drop(guard);
                            gpu_done = true;
                        }
                    }
                }
                if !gpu_done {
                    let cold_pages = hot.start;
                    let cache_pages = cold.cache_pages();
                    let mut host_select_t0 = None;
                    let heads = if let Some(a) = scored {
                        assert!(
                            hot.start <= a.far as usize,
                            "wht hot.start > a.far: slot={slot} pos={pos} rows={rows} hybrid={hybrid} hot={hot:?} a_far={} visit_rows={} visit_pages={}",
                            a.far,
                            visit.rows,
                            visit.pages.len()
                        );
                        if rows == 1 {
                            if let Some(prof) = cold.profile.as_mut() {
                                prof.on_visit_start(&stream, pos, cold_pages, cache_pages)?;
                            }
                        }
                        let words = hot.start.div_ceil(32);
                        let fetch = pool.fetch.as_mut().unwrap();
                        let wait = std::time::Instant::now();
                        let (ptr, guard) = fetch.device_ptr_mut(&stream);
                        issue(
                            device,
                            if independent { KernelId::WhtFetchUnionIndependent } else { KernelId::WhtFetchUnion },
                            &ArgPack::new(&[FetchArgs::new(a, ptr as usize, words)]),
                            (words.div_ceil(128) as u32, 1, 1),
                            None,
                        )?;
                        drop(guard);
                        if rows == 1 {
                            if let Some(prof) = cold.profile.as_mut() {
                                prof.on_after_union(&stream)?;
                            }
                        }
                        // One mask per KV head, `words` apart.
                        let heads = stream.clone_dtoh(&fetch.slice(..NKV * words))?;
                        if rows == 1 {
                            if let Some(prof) = cold.profile.as_mut() {
                                prof.on_after_dtoh(&stream)?;
                            }
                        }
                        stream.synchronize()?;
                        if rows == 1 {
                            if let Some(prof) = cold.profile.as_mut() {
                                prof.on_after_sync()?;
                                host_select_t0 = Some(std::time::Instant::now());
                            }
                        }
                        cold.traffic.selector_readback += (NKV * words * size_of::<u32>()) as u64;
                        cold.traffic.selector_wait += wait.elapsed();
                        if rows == 1 {
                            trace_head_masks(&stream, &a, slot, pos, hot.start, cold.cache_pages());
                        }
                        Some(heads)
                    } else {
                        None
                    };
                    let union: Option<Vec<u32>> = heads.as_ref().map(|heads| {
                        let words = heads.len() / NKV;
                        (0..words).map(|w| (0..NKV).fold(0, |bits, g| bits | heads[g * words + w])).collect()
                    });
                    let all_selected = union.is_none() && sparse.is_none_or(|a| a.top >= a.far);
                    // Decode replays the last token's pages; prefill sweeps far more than fit.
                    let victims = if rows == 1 {
                        super::cache::pager::wht::cold::Victims::Lru
                    } else {
                        super::cache::pager::wht::cold::Victims::ScanResistant
                    };
                    // (logical page, place, mask of the KV heads that read it exactly)
                    let mut selected: Vec<(usize, super::cache::pager::wht::cold::Location, u8)> = Vec::new();
                    if let (Some(mask), Some(heads)) = (union.as_ref(), heads.as_ref()) {
                        let words = mask.len();
                        for (word_idx, &word) in mask.iter().enumerate() {
                            let mut bits = word;
                            let base = word_idx * 32;
                            while bits != 0 {
                                let bit = bits.trailing_zeros() as usize;
                                let logical = base + bit;
                                if logical >= hot.start {
                                    break;
                                }
                                let Page::Backed(place) = visit.pages[logical] else {
                                    unreachable!("cold prefix")
                                };
                                let readers = (0..NKV).fold(0u8, |readers, g| {
                                    readers | (((heads[g * words + word_idx] >> bit) & 1) as u8) << g
                                });
                                selected.push((logical, place, readers));
                                bits &= bits - 1;
                            }
                        }
                    } else if all_selected {
                        selected.reserve(hot.start);
                        for logical in 0..hot.start {
                            let Page::Backed(place) = visit.pages[logical] else {
                                unreachable!("cold prefix")
                            };
                            selected.push((logical, place, u8::MAX));
                        }
                    }
                    if let (Some(prof), Some(t0)) = (cold.profile.as_mut(), host_select_t0) {
                        prof.add_host_select(t0.elapsed().as_secs_f64() * 1000.0);
                        prof.in_visit = true;
                    }
                    if selected.is_empty() {
                        cold.traffic.skipped_cold += hot.start as u64;
                        fold(device, 0, 0..hot.start, false)?;
                    } else if let Some(table_buf) =
                        cold.fetch_cached_range(&stream, hot.start, &selected, victims, |args, count| {
                            let args = ArgPack::new(&[args]);
                            launch(device, KernelId::WhtGatherHeads, &args, (count as u32, 4, 1), 256, None)
                        })?
                    {
                        let (ptr, guard) = table_buf.device_ptr(&stream);
                        fold_with(device, ptr as usize, 0..hot.start, false, true)?;
                        drop(guard);
                        if rows == 1 {
                            if let Some(prof) = cold.profile.as_mut() {
                                prof.on_after_fold(&stream)?;
                            }
                        }
                    } else {
                        use super::cache::pager::wht::cold::FETCH_PAGES;
                        let mut empty_start: Option<usize> = None;
                        let mut stage_slot = 0usize;
                        for start in (0..hot.start).step_by(FETCH_PAGES) {
                            let stop = (start + FETCH_PAGES).min(hot.start);
                            let mut places = [None; FETCH_PAGES];
                            let mut any_selected = false;
                            for logical in start..stop {
                                let is_sel = union
                                    .as_ref()
                                    .map_or(all_selected, |mask| {
                                        mask[logical / 32] & (1 << (logical % 32)) != 0
                                    });
                                if is_sel {
                                    let Page::Backed(place) = visit.pages[logical] else {
                                        unreachable!("cold prefix")
                                    };
                                    places[logical - start] = Some(place);
                                    any_selected = true;
                                }
                            }
                            if any_selected {
                                if let Some(es) = empty_start.take() {
                                    // Coalesce contiguous unselected cold spans into a single centroid-only fold.
                                    fold(device, 0, es..start, false)?;
                                }
                                let staged = cold.fetch_batch(&stream, &places[..stop - start], stage_slot % 2)?;
                                stage_slot += 1;
                                let (ptr, guard) = staged.device_ptr(&stream);
                                fold(device, ptr as usize, start..stop, false)?;
                                drop(guard);
                            } else if empty_start.is_none() {
                                empty_start = Some(start);
                            }
                        }
                        if let Some(es) = empty_start.take() {
                            fold(device, 0, es..hot.start, false)?;
                        }
                    }
                    if let Some(prof) = cold.profile.as_mut() {
                        prof.in_visit = false;
                    }
                }
            }
            if !hot.is_empty() {
                fold(device, table, hot.clone(), !hybrid)?;
            }
            Ok(())
        };
        if let Some(s) = &mut pool.selection {
            s.dispatch(self.device, slot, pos, rows, prepared, |device, args, reused| {
                attend(device, Some(args), reused)
            })?;
        } else {
            attend(self.device, None, false)?;
        }
        drop((table_guard, partial_guard));
        if let Some((args, guard)) = recent {
            issue(self.device, KernelId::WhtRecentFinish, &args, (NH as u32, rows as u32, 1), None)?;
            let tile = HistoryTile::prefix(0, cap, k, v, cap * vw, vw);
            issue(self.device, KernelId::PagedKvCommitRecent,
                  &ArgPack::new(&[base.commit_recent(tile)]), head_grid, None)?;
            drop(guard);
        } else {
            visit.rows = end;
        }
        Ok(())
    }

    // The Inkling2 embedding graph applies token RMSNorm only to looked-up tokens.
    fn media_residual(&mut self, image: &ImageRows, row: usize) -> Result<()> {
        self.device.stage_media_row(self.ar, self.arena_index, image, row)
    }

    fn embed(&mut self, pos: usize, tile_row: usize) -> Result<()> {
        let model = self.model;
        self.weight = EMBED_SET;
        // Stride zero makes the existing kernel use the selected tile row, not the token ID.
        let embed = EmbedArgs {
            emb_lo: tile_row as u32 * model.tok_embd.row_bytes,
            emb_hi: 0,
            row_bytes: 0,
            norm_off: model.tok_norm,
            out0: Arena::vec(0),
            out1: Arena::vec(0),
            tok_index: pos as u32,
            eps: model.eps,
        };
        let kernel = if model.tok_embd.ty == inkspren_core::gguf::T_IQ4_XS {
            KernelId::EmbedIq4Xs
        } else {
            KernelId::Embed
        };
        self.go(kernel, &embed, (1, 1, 1), 256)
    }

    fn embed_batch(&mut self, tokens: usize) -> Result<()> {
        let model = self.model;
        self.weight = EMBED_SET;
        let (arenas, arena_stride) = self.act_rows(tokens);
        let args = EmbedBatchArgs {
            row_bytes: model.tok_embd.row_bytes,
            norm_off: model.tok_norm,
            out0: Arena::vec(0),
            arena_stride,
            tokens: tokens as u32,
            eps: model.eps,
        };
        let kernel = if model.tok_embd.ty == inkspren_core::gguf::T_IQ4_XS {
            KernelId::EmbedIq4XsBatch
        } else {
            KernelId::EmbedBatch
        };
        self.go_in(kernel, &args, (tokens, 1, 1), 256, arenas, 0)
    }

    pub(super) fn decode(
        &mut self,
        pos: usize,
        token: u32,
        logits: bool,
        argmax: bool,
        generation: bool,
    ) -> Result<()> {
        super::driver::profile_window(pos);
        // Recorded graphs launch without rebinding; one bind covers the whole step.
        self.device.stream.context().bind_to_thread()?;
        self.generation = generation;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        {
            #[cfg(feature = "rocm")]
            let whole_ok = argmax || self.device.implants.has_verify_transaction();
            #[cfg(feature = "cuda")]
            let whole_ok = true;
            if logits && generation && whole_ok && self.can_capture_whole() {
                return self.decode_whole(pos, token, argmax);
            }
        }
        self.device.stage_embedding(self.model, &[token])?;
        self.decode_body(pos, logits, argmax)
    }

    fn decode_visit_b1(
        &mut self,
        pos: usize,
        visit: Visit,
        cur: usize,
        blocks: &mut Blocks,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> Result<usize> {
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        self.draft_enter(visit, cur)?;
        self.loopcd_before(visit, 1, blocks, cur)?;
        let (out, moe) = self.layer_inputs(pos, visit, cur, blocks, msg, va, pinned)?;
        self.experts(visit.slot, &moe)?;
        self.loopcd_after(visit, 1, blocks, out)?;
        Ok(out)
    }

    fn decode_body(&mut self, pos: usize, logits: bool, argmax: bool) -> Result<()> {
        self.embed(pos, 0)?;
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let (cur, mut blocks) =
            inkspren_core::traversal::execute(|visit, cur, blocks, msg, pinned| -> Result<usize> {
                self.decode_visit_b1(pos, visit, cur, blocks, msg, &mut va, pinned)
            })?;
        if logits {
            self.output(pos, cur, &mut blocks, argmax)?;
        } else {
            debug_assert!(!argmax);
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            self.draft_head(cur, &mut blocks)?;
        }
        Ok(())
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(super) fn decode_prefix_until(
        &mut self,
        pos: usize,
        cut_coda_layer: usize,
    ) -> Result<(usize, Blocks, usize)> {
        self.embed(pos, 0)?;
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks = Blocks::new();
        let mut current = 0;
        for layer in 0..LOOP_START {
            current = self.decode_visit_b1(
                pos,
                Visit { layer, slot: layer },
                current,
                &mut blocks,
                None,
                &mut va,
                &[],
            )?;
        }
        let prelude = current;
        let prelude_blocks = blocks.clone();
        let mut message: Option<(usize, usize)> = None;
        for pass in 0..N_PASS {
            if message.is_some() {
                current = prelude;
                blocks.clone_from(&prelude_blocks);
            }
            let pin;
            let pinned: &[_] = if let Some((first, last)) = message {
                pin = [prelude, first, last];
                &pin
            } else {
                std::slice::from_ref(&prelude)
            };
            let first = if pass == 0 {
                LOOP_START
            } else {
                N_PHYS + (pass - 1) * (LOOP_END - LOOP_START)
            };
            for (offset, layer) in (LOOP_START..LOOP_END).enumerate() {
                current = self.decode_visit_b1(
                    pos,
                    Visit {
                        layer,
                        slot: first + offset,
                    },
                    current,
                    &mut blocks,
                    message,
                    &mut va,
                    pinned,
                )?;
            }
            message = Some((blocks[prelude_blocks.len() + 1], current));
        }
        for layer in LOOP_END..cut_coda_layer {
            current = self.decode_visit_b1(
                pos,
                Visit { layer, slot: layer },
                current,
                &mut blocks,
                None,
                &mut va,
                &[],
            )?;
        }
        Ok((current, blocks, va.next))
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_coda_tail(
        &mut self,
        pos: usize,
        from_layer: usize,
        mut cur: usize,
        mut blocks: Blocks,
        va_next: usize,
        logits: bool,
        argmax: bool,
    ) -> Result<()> {
        let mut va = VecAlloc {
            next: va_next,
            n: N_VEC,
        };
        for layer in from_layer..N_PHYS {
            cur = self.decode_visit_b1(
                pos,
                Visit { layer, slot: layer },
                cur,
                &mut blocks,
                None,
                &mut va,
                &[],
            )?;
        }
        if logits {
            self.output(pos, cur, &mut blocks, argmax)?;
        }
        Ok(())
    }

    pub(super) fn prefill_chunk(
        &mut self,
        start: usize,
        ids: &[u32],
        emit: bool,
        readout: Option<&mut LogitReadout<'_>>,
        cancel: Option<&dyn Fn() -> bool>,
        images: &[ImageRows],
    ) -> Result<()> {
        self.device.stage_embedding(self.model, ids)?;
        self.prefill_body(start, ids.len(), emit, readout, cancel, images, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_body(
        &mut self,
        start: usize,
        count: usize,
        emit: bool,
        readout: Option<&mut LogitReadout<'_>>,
        cancel: Option<&dyn Fn() -> bool>,
        images: &[ImageRows],
        all_argmax: bool,
    ) -> Result<()> {
        super::driver::profile_window(start);
        let positions = start..start + count;
        let first_readout = readout.as_ref().map(|readout| readout.first);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let captured = if images.is_empty() && first_readout.is_none() && self.verify_live.is_none() {
            self.try_prefill_graph(positions.clone(), cancel)?
        } else {
            None
        };
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let captured = None;
        let (cur, mut blocks) = match captured {
            Some(result) => result,
            None => self.prefill_trunk(positions.clone(), first_readout, cancel, images)?,
        };
        let last = positions.end - 1;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        self.draft_head(cur, &mut blocks)?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if let Some(live) = self.verify_live {
            blocks.push(cur);
            return self.verify_output(live, positions, &blocks);
        }
        if all_argmax || first_readout.is_some_and(|first| first <= last) {
            #[cfg(all(feature = "cuda", feature = "iq3"))]
            if all_argmax
                && first_readout.is_none()
                && (2..=8).contains(&count)
                && self.prefill.is_fast()
                && cuda_dp4a_enabled()
                && self.model.output.ty == T_IQ4_XS
                && self.model.output.k.is_multiple_of(256)
                && (self.model.output.k as usize / 32) * 10 * count <= TOPK * FF
                && (self.model.output.off as u32).is_multiple_of(4)
                && self.model.output.row_bytes.is_multiple_of(4)
                && self.ar.fout.is_multiple_of(4)
                && self.ar.stride.is_multiple_of(4)
                && !self.device.has_policy()
            {
                if self.draft_rows != count {
                    blocks.push(cur);
                    self.mix_head(0..count, &blocks)?;
                    blocks.pop();
                }
                let ar = self.ar;
                let head = &self.model.output;
                let args = VerifyIq4ArgmaxArgs {
                    weight: [head.off as u32, (head.off >> 32) as u32],
                    row_bytes: head.row_bytes,
                    nrows: head.rows as u32,
                    k: head.k as u32,
                    input: ar.fout,
                    stride: ar.stride,
                    q8_off: ar.act,
                    part_off: ar.logits,
                    width: count as u32,
                };
                let nb = (head.k as usize) / 32;
                self.go_in(
                    KernelId::QuantX8Batch,
                    &args,
                    (nb.div_ceil(16), count, 1),
                    128,
                    0..ar.allocation_words(),
                    0,
                )?;
                self.go_in(
                    KernelId::VerifyIq4XsArgmax,
                    &args,
                    (ARGMAX_PARTS, 1, 1),
                    128,
                    0..ar.allocation_words(),
                    0,
                )?;
                let act = 0..ar.allocation_words();
                for pos in start..=last {
                    let am = ArgmaxArgs {
                        logits_off: ar.logits,
                        n: self.model.n_vocab as u32,
                        part_off: ar.logits + (last - pos) as u32 * (2 * ARGMAX_PARTS as u32),
                        nparts: ARGMAX_PARTS as u32,
                        out_index: pos as u32 + 1,
                        ..Default::default()
                    };
                    self.go_in(KernelId::Argmax2, &am, (1, 1, 1), 32, act.clone(), 0)?;
                }
                if emit {
                    self.output(last, cur, &mut blocks, true)?;
                }
                return Ok(());
            }
            let mut readout = readout;
            let first = if all_argmax {
                start
            } else {
                start.max(first_readout.unwrap())
            };
            blocks.push(cur);
            for pos in first..=last {
                self.project_head(last - pos, &blocks)?;
                if let Some(readout) = readout.as_deref_mut().filter(|r| r.first <= pos) {
                    readout.read(self.device, self.ar, pos)?;
                }
                if all_argmax {
                    self.write_argmax(pos, self.ar.logits)?;
                }
            }
            blocks.pop();
        }
        if emit {
            self.output(last, cur, &mut blocks, true)?;
        }
        Ok(())
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    fn try_prefill_graph(
        &mut self,
        positions: Range<usize>,
        cancel: Option<&dyn Fn() -> bool>,
    ) -> Result<Option<(usize, Blocks)>> {
        use super::prefill_graph::Shape;
        let rows = positions.len();
        if self.pager.is_some() || rows < 512 {
            return Ok(None);
        }
        let stream = self.device.stream.clone();
        let Some(graph) = self.device.prefill_graph_mut() else { return Ok(None); };
        let tail = rows % super::prefill::ATTENTION_PREFILL_WIDTH;
        let last = positions.end;
        let short = if (1..TENSOR_QUERY_TILE).contains(&tail) {
            [split_work(last.min(EXT)).1 as u8, split_work(last).1 as u8]
        } else {
            [0; 2]
        };
        let shape = Shape { rows, caps: self.cache.capacities_now(), short };
        super::prefill::check_cancelled(cancel)?;
        graph.begin(&stream, shape)?;
        let body = self.prefill_trunk(positions, None, cancel, &[]);
        let graph = self.device.prefill_graph_mut().unwrap();
        let result = match body {
            Ok(value) => value,
            Err(error) => {
                super::driver::before_cleanup(&error);
                graph.abort();
                return Err(error);
            }
        };
        if graph.finish(&stream, cancel)? {
            Ok(Some(result))
        } else {
            // The command check has not submitted any state-changing kernels.
            self.visit = 0;
            self.arena_index = 0;
            self.sliding = true;
            Ok(None)
        }
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    fn cut_prefill_graph(&mut self) -> Result<()> {
        if self.device.prefill_graph_active() {
            let stream = self.device.stream.clone();
            self.device.prefill_graph_mut().unwrap().cut(&stream)?;
        }
        Ok(())
    }

    fn prefill_checkpoint(&self, cancel: Option<&dyn Fn() -> bool>) -> Result<()> {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.device.prefill_graph_active() {
            // Recording and plan checks have no outstanding launches for this chunk.
            return super::prefill::check_cancelled(cancel);
        }
        super::prefill::checkpoint(&self.device.stream, cancel)
    }

    fn prefill_trunk(
        &mut self,
        positions: Range<usize>,
        first_readout: Option<usize>,
        cancel: Option<&dyn Fn() -> bool>,
        images: &[ImageRows],
    ) -> Result<(usize, Blocks)> {
        let group_ffn_prep = self.prefill.is_fast();
        let last = positions.end - 1;
        self.reuse_experts = true;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let batched_embed = images.is_empty() && self.verify_live.is_none() && positions.len() > 1;
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let batched_embed = images.is_empty() && positions.len() > 1;
        if batched_embed {
            self.arena_index = 0;
            self.embed_batch(positions.len())?;
            self.prefill_checkpoint(cancel)?;
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            self.cut_prefill_graph()?;
        } else {
            for (tile, pos) in positions.clone().enumerate() {
                self.arena_index = last - pos;
                if let Some((image, row)) = image_row(images, pos) {
                    // The projector row stands in for the lookup, so a placeholder id never
                    // reaches the embedding table.
                    self.media_residual(image, row)?;
                } else {
                    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
                    if let Some(live) = self.verify_live {
                        self.verify_embed(tile, live)?;
                    } else {
                        self.embed(pos, tile)?;
                    }
                    #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
                    self.embed(pos, tile)?;
                }
                if (tile + 1).is_multiple_of(super::prefill::FAST_PREFILL_WIDTH) || pos == last {
                    self.prefill_checkpoint(cancel)?;
                    #[cfg(all(feature = "rocm", feature = "iq3"))]
                    self.cut_prefill_graph()?;
                }
            }
        }
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let grouped = self.prefill.batches_experts();
        let mut routed = Vec::with_capacity(if grouped && !group_ffn_prep { positions.len() } else { 0 });
        inkspren_core::traversal::execute(|visit, cur, blocks, msg, pinned| -> Result<usize> {
                #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
                self.draft_enter(visit, cur)?;
                self.loopcd_before(visit, positions.len(), blocks, cur)?;
                if group_ffn_prep {
                    let out = self.grouped_ffn_visit(
                        positions.clone(),
                        first_readout,
                        visit,
                        cur,
                        blocks,
                        msg,
                        &mut va,
                        pinned,
                        cancel,
                    )?;
                    self.loopcd_after(visit, positions.len(), blocks, out)?;
                    self.prefill_checkpoint(cancel)?;
                    #[cfg(all(feature = "rocm", feature = "iq3"))]
                    if self.visit.is_multiple_of(4) && self.visit < N_SLOT {
                        self.cut_prefill_graph()?;
                    }
                    return Ok(out);
                }
                let old_visit = self.visit;
                let batched = self.pager.is_some() && !self.model.layers[visit.layer].swa;
                if batched {
                    for pos in positions.clone() {
                        self.arena_index = last - pos;
                        self.layer_attention_head(visit, cur, blocks, msg)?;
                    }
                    self.visit += 1;
                    let base = self.attention_args(positions.start, visit);
                    self.paged_attention(visit.slot, base, positions.len(), positions.len())?;
                }
                let mut issue = |step: &mut Self,
                                 pos,
                                 blocks: &mut Blocks,
                                 va: &mut VecAlloc|
                 -> Result<usize> {
                    step.arena_index = last - pos;
                    let (out, moe) = if batched {
                        let tail = step.attention_output_layout(visit, cur, blocks, va, pinned);
                        step.after_attention(pos, visit, tail, blocks, msg.is_some(), va, pinned)?
                    } else {
                        step.visit = old_visit;
                        step.layer_inputs(pos, visit, cur, blocks, msg, va, pinned)?
                    };
                    if grouped {
                        routed.push(moe);
                    } else {
                        step.experts(visit.slot, &moe)?;
                    }
                    Ok(out)
                };
                // Each arena uses the traversal's vector layout. Only the last token commits IDs.
                for pos in positions.start..last {
                    let mut token_va = va;
                    issue(self, pos, &mut blocks.clone(), &mut token_va)?;
                }
                let out = issue(self, last, blocks, &mut va)?;
                if grouped {
                    self.grouped_experts(visit.slot, Routed::Rows(&routed), routed.len(), routed.len())?;
                    routed.clear();
                }
                self.loopcd_after(visit, positions.len(), blocks, out)?;
                Ok(out)
            })
    }

    fn write_argmax(&mut self, pos: usize, logits_off: u32) -> Result<()> {
        let ar = self.ar;
        let act = 0..ar.allocation_words();
        let am = ArgmaxArgs {
            logits_off,
            n: self.model.n_vocab as u32,
            part_off: ar.amax,
            nparts: ARGMAX_PARTS as u32,
            out_index: pos as u32 + 1,
            ..Default::default()
        };
        self.go_in(KernelId::Argmax1, &am, (ARGMAX_PARTS, 1, 1), 1024, act.clone(), 0)?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if let Some(live) = self.verify_live {
            return self.whole_argmax(am, live.meta_at(pos), act);
        }
        self.go_in(KernelId::Argmax2, &am, (1, 1, 1), 32, act, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn grouped_ffn_visit(
        &mut self,
        positions: Range<usize>,
        first_readout: Option<usize>,
        visit: Visit,
        cur: usize,
        blocks: &mut Blocks,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
        cancel: Option<&dyn Fn() -> bool>,
    ) -> Result<usize> {
        self.bind_attention(visit.layer)?;
        let xin = self.attention_prep(cur, blocks, msg, positions.len())?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let first_readout = if self.draft_rows != 0 { Some(positions.start) } else { first_readout };
        let query_start = self.final_tail_start(visit, &positions, first_readout);
        let tokens = positions.end - query_start;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let first_readout = if self.draft_rows != 0 { Some(positions.start) } else { first_readout };
        let post_rows = self
            .native_final_post_rows(visit, &positions, first_readout)
            .unwrap_or(tokens);
        self.attention_projections(positions.len(), tokens, visit, xin)?;
        self.prefill_checkpoint(cancel)?;
        let mid = self.attention_output_chunk(
            positions,
            query_start,
            visit,
            cur,
            blocks,
            va,
            pinned,
            cancel,
        )?;
        let x_off = self.ffn_prep(blocks, mid, msg.is_some(), tokens)?;
        self.router_projection(visit.layer, x_off, tokens)?;
        let (out, moe) = self.route_args(visit, blocks, mid, x_off, va, pinned);
        self.router_topk(&moe, tokens)?;
        self.grouped_experts(visit.slot, Routed::Uniform(&moe), tokens, post_rows)?;
        Ok(out)
    }

    fn act_rows(&self, tokens: usize) -> (Range<usize>, u32) {
        if tokens == 1 {
            (self.act_range(), 0)
        } else {
            // Physical rows run in reverse chronological order. All prep stages
            // are token-local and can index the span from its low address.
            let start = self.row_offset;
            (self.ar.rows(start..start + tokens), self.ar.stride)
        }
    }

    fn act_range(&self) -> Range<usize> {
        self.ar.rows(self.arena_index..self.arena_index + 1)
    }

    fn output(
        &mut self,
        pos: usize,
        cur: usize,
        blocks: &mut Blocks,
        argmax: bool,
    ) -> Result<()> {
        debug_assert_eq!(self.arena_index, 0);
        blocks.push(cur);
        self.project_head(0, blocks)?;
        if argmax {
            let ar = self.ar;
            let act = 0..ar.allocation_words();
            let am = ArgmaxArgs {
                logits_off: ar.logits,
                n: self.model.n_vocab as u32,
                part_off: ar.amax,
                nparts: ARGMAX_PARTS as u32,
                out_index: pos as u32 + 1,
                ..Default::default()
            };
            self.go_in(KernelId::Argmax1, &am, (ARGMAX_PARTS, 1, 1), 1024, act.clone(), 0)?;
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            if let Some(meta) = self.whole_meta {
                return self.whole_argmax(am, meta, act);
            }
            self.go_in(KernelId::Argmax2, &am, (1, 1, 1), 32, act, 0)?;
        }
        Ok(())
    }

    // A selected row supplies the head input, but the logits always go to the
    // shared tail. A caller inspecting several rows must read each result first.
    fn mix_head(&mut self, rows: Range<usize>, states: &[usize]) -> Result<()> {
        debug_assert!(self.recording.is_none());
        let model = self.model;
        let ar = self.ar;
        let input = ar.rows(rows.clone());
        debug_assert!(input.end <= ar.logits as usize);
        self.weight = OUTPUT_SET;
        self.device.bind(model, OUTPUT_SET)?;
        let mut job = self.mix_job(
            states,
            model.output_res_query as i32,
            1,
            &[ar.fout],
            &[model.output_norm as i32],
        );
        if rows.len() > 1 {
            job.tstride = ar.stride;
        }
        self.mix_in(KernelId::Mix, &[job], rows.len(), input)
    }

    fn project_head(&mut self, row: usize, states: &[usize]) -> Result<()> {
        let ar = self.ar;
        let fout = ar.rows(row..row + 1).start as u32 + ar.fout;
        self.mix_head(row..row + 1, states)?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if self.draft_rows == 1 {
            self.draft_tap(3, fout)?;
        }
        self.project_mixed_head(fout)
    }

    fn project_mixed_head(&mut self, fout: u32) -> Result<()> {
        let model = self.model;
        let ar = self.ar;
        self.device.project_policy(fout as usize)?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if model.output.ty == inkspren_core::gguf::T_Q5_K {
            let head = &model.output;
            return self.go_in(
                KernelId::VerifyQ5Head,
                &verify_graph::HeadArgs {
                    weight: [head.off as u32, (head.off >> 32) as u32],
                    row_bytes: head.row_bytes,
                    rows: head.rows as u32,
                    k: head.k as u32,
                    input: fout,
                    stride: ar.stride,
                    logits: ar.logits,
                    extra_logits: ar.logits,
                    width: 1,
                },
                ((head.rows as usize).div_ceil(8), 1, 1),
                128,
                0..ar.allocation_words(),
                0,
            );
        }
        #[cfg(feature = "cuda")]
        if self.prefill.is_fast()
            && cuda_dp4a_enabled()
            && model.output.ty == T_IQ4_XS
            && model.output.k.is_multiple_of(256)
            && fout.is_multiple_of(4)
            && (model.output.off as u32).is_multiple_of(4)
            && model.output.row_bytes.is_multiple_of(4)
            && (model.output.k as usize / 32) * 10 <= TOPK * FF
        {
            let mut seg = Self::seg(&model.output, fout, ar.logits);
            seg.in2_off = ar.act as i32;
            let (args, blocks) = self.mv_args(&[seg], 0, 16);
            self.go_in(
                KernelId::QuantX8B1,
                &args,
                ((model.output.k as usize / 32).div_ceil(16), 1, 1),
                128,
                0..ar.allocation_words(),
                0,
            )?;
            return self.go_in(
                KernelId::MvIq4XsDp4aPreq,
                &args,
                (blocks, 1, 1),
                128,
                0..ar.allocation_words(),
                0,
            );
        }
        self.mv_in(
            &[Self::seg(&model.output, fout, ar.logits)],
            1,
            0..ar.allocation_words(),
            0,
        )
    }

    fn go<T: Argument>(
        &mut self,
        name: KernelId,
        arg: &T,
        grid: (usize, usize, usize),
        threads: u32,
    ) -> Result<()> {
        self.go_in(name, arg, grid, threads, self.act_range(), 0)
    }

    // Journal-carrying twin of `go_in`: a verifier prefix reroutes the launch
    // to the prefix kernel so conv taps reach the trial journal as well.
    fn go_history<T: Argument>(
        &mut self,
        names: [KernelId; 2],
        args: &T,
        grid: (usize, usize, usize),
        threads: u32,
        act: Range<usize>,
    ) -> Result<()> {
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if self.verifier_prefix != [0; 3] {
            return self.go_packed(
                names[1],
                &ArgPack::with_prefix(args, self.verifier_prefix),
                grid,
                threads,
                act,
                0,
            );
        }
        self.go_in(names[0], args, grid, threads, act, 0)
    }

    fn go_in<T: Argument>(
        &mut self,
        name: KernelId,
        arg: &T,
        grid: (usize, usize, usize),
        threads: u32,
        act_range: Range<usize>,
        shared_mem_bytes: u32,
    ) -> Result<()> {
        self.go_packed(
            name,
            &ArgPack::new(std::slice::from_ref(arg)),
            grid,
            threads,
            act_range,
            shared_mem_bytes,
        )
    }

    fn go_packed(
        &mut self,
        name: KernelId,
        args: &ArgPack,
        (x, y, z): (usize, usize, usize),
        threads: u32,
        act_range: Range<usize>,
        shared_mem_bytes: u32,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.prequant.clear();
        let config = LaunchConfig {
            grid_dim: (x as u32, y as u32, z as u32),
            block_dim: (threads, 1, 1),
            shared_mem_bytes,
        };
        if let Some((graph, bindings)) = &mut self.recording {
            self.device.add_decode_node(
                graph,
                bindings,
                name,
                args,
                config,
                self.weight,
                self.sliding,
                act_range.start,
            )
        } else {
            self.device
                .dispatch(name, args, config, self.weight, self.sliding, act_range)
        }
    }

    fn seg(w: &QW, in_off: u32, out_off: u32) -> Seg {
        Seg {
            w_lo: w.off as u32,
            w_hi: (w.off >> 32) as u32,
            row_bytes: w.row_bytes,
            wtype: w.ty,
            nrows: w.rows,
            k: w.k,
            in_off,
            in2_off: -1,
            norm_off: -1,
            ss_off: -1,
            out_off,
            ..Default::default()
        }
    }

    fn seg_pb(off: u32, rows: u32, k: u32, in_off: u32, out_off: u32) -> Seg {
        debug_assert!(k.is_multiple_of(32));
        Seg {
            w_lo: off,
            row_bytes: k / 32 * 34,
            wtype: T_Q8_0,
            weight_src: MV_WEIGHT_PB,
            nrows: rows,
            k,
            in_off,
            in2_off: -1,
            norm_off: -1,
            ss_off: -1,
            out_off,
            ..Default::default()
        }
    }

    fn mv(&mut self, segs: &[Seg]) -> Result<()> {
        self.mv_rows(segs, 1)
    }

    fn mv_args(&self, segs: &[Seg], tstride: u32, row_tile: u32) -> (MvArgs, usize) {
        let mut args = MvArgs {
            nseg: segs.len() as u32,
            tstride,
            ..Default::default()
        };
        let mut blocks = 0;
        for (dst, &seg) in args.seg.iter_mut().zip(segs) {
            *dst = Seg {
                tg_start: blocks,
                ..seg
            };
            blocks += seg.nrows.div_ceil(row_tile);
        }
        args.set_seg_starts();
        (args, blocks as usize)
    }

    fn mv_rows(&mut self, segs: &[Seg], tokens: usize) -> Result<()> {
        let (arenas, tstride) = self.act_rows(tokens);
        self.mv_in(segs, tokens, arenas, tstride)
    }

    fn mv_in(
        &mut self,
        segs: &[Seg],
        tokens: usize,
        arenas: Range<usize>,
        tstride: u32,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        let pre = std::mem::take(&mut self.prequant);
        #[cfg(feature = "cuda")]
        if tokens == 1 && self.prefill.is_fast() && cuda_dp4a_enabled() {
            let mut q8: ArrayVec<Seg, 12> = ArrayVec::new();
            let mut iq4: ArrayVec<Seg, 12> = ArrayVec::new();
            let mut q6k: ArrayVec<Seg, 12> = ArrayVec::new();
            let mut q5k: ArrayVec<Seg, 12> = ArrayVec::new();
            let mut q4k: ArrayVec<Seg, 12> = ArrayVec::new();
            let mut bf16: ArrayVec<Seg, 12> = ArrayVec::new();
            let mut iq3: ArrayVec<Seg, 12> = ArrayVec::new();
            let mut other: ArrayVec<Seg, 12> = ArrayVec::new();
            let mut dp4a_count = 0usize;
            let act_limit = (TOPK * FF) as u32;
            let act_end = self.ar.act + act_limit;
            let disjoint_act = |off: u32, len: u32| off + len <= self.ar.act || off >= act_end;
            let mut can_preq = true;
            let mut unique_q: ArrayVec<Seg, 12> = ArrayVec::new();
            // Slots the mix filled come first in `act`; this launch's own start after them.
            let mut q_cursor = pre.len() as u32 * preq_words(E as u32);
            let mut pre_used = false;
            let mut push_dp4a = |dst: &mut ArrayVec<Seg, 12>, mut s: Seg| {
                dp4a_count += 1;
                if can_preq
                    && disjoint_act(s.in_off, s.k)
                    && disjoint_act(s.out_off, s.nrows)
                    && (s.res_off < 0 || disjoint_act(s.res_off as u32, s.nrows))
                {
                    if let Some(slot) = unique_q
                        .iter()
                        .find(|u| u.in_off == s.in_off && u.k == s.k)
                        .map(|u| u.in2_off)
                    {
                        s.in2_off = slot;
                    } else if let Some(&(_, slot)) =
                        pre.iter().find(|&&(src, _)| src == s.in_off && s.k == E as u32)
                    {
                        s.in2_off = slot as i32;
                        pre_used = true;
                    } else {
                        let words = (s.k / 32) * 10;
                        if q_cursor + words <= act_limit {
                            let slot = (self.ar.act + q_cursor) as i32;
                            q_cursor += words;
                            s.in2_off = slot;
                            unique_q.push(s);
                        } else {
                            can_preq = false;
                        }
                    }
                } else {
                    can_preq = false;
                }
                dst.push(s);
            };
            for &s in segs {
                if s.wtype == T_Q8_0
                    && s.k.is_multiple_of(32)
                    && s.in_off.is_multiple_of(4)
                    && s.w_lo.is_multiple_of(2)
                    && s.row_bytes.is_multiple_of(2)
                {
                    push_dp4a(&mut q8, s);
                } else if s.wtype == T_IQ4_XS
                    && s.k.is_multiple_of(256)
                    && s.in_off.is_multiple_of(4)
                    && s.w_lo.is_multiple_of(4)
                    && s.row_bytes.is_multiple_of(4)
                {
                    push_dp4a(&mut iq4, s);
                } else if s.wtype == T_Q6_K
                    && s.k.is_multiple_of(256)
                    && s.in_off.is_multiple_of(4)
                    && s.w_lo.is_multiple_of(2)
                    && s.row_bytes.is_multiple_of(2)
                {
                    push_dp4a(&mut q6k, s);
                } else if s.wtype == T_Q5_K
                    && s.k.is_multiple_of(256)
                    && s.in_off.is_multiple_of(4)
                    && s.w_lo.is_multiple_of(16)
                    && s.row_bytes.is_multiple_of(16)
                {
                    push_dp4a(&mut q5k, s);
                } else if s.wtype == T_Q4_K
                    && s.k.is_multiple_of(256)
                    && s.in_off.is_multiple_of(4)
                    && s.w_lo.is_multiple_of(16)
                    && s.row_bytes.is_multiple_of(16)
                {
                    push_dp4a(&mut q4k, s);
                } else if s.wtype == T_BF16
                    && s.k.is_multiple_of(8)
                    && s.in_off.is_multiple_of(4)
                    && s.w_lo.is_multiple_of(16)
                    && s.row_bytes.is_multiple_of(16)
                {
                    bf16.push(s);
                } else if s.wtype == T_IQ3_XXS
                    && iq3_lf_enabled()
                    && s.in_off.is_multiple_of(4)
                    && s.k.is_multiple_of(256)
                    && s.k / 256 <= 12
                    && s.w_lo.is_multiple_of(2)
                    && s.row_bytes.is_multiple_of(2)
                {
                    // k_mv's IQ3_XXS math with the loads first (lever 8 item 6).
                    iq3.push(s);
                } else {
                    other.push(s);
                }
            }
            let use_preq = can_preq && dp4a_count > 0 && (pre_used || !unique_q.is_empty());
            if use_preq && !unique_q.is_empty() {
                let (qargs, _) = self.mv_args(&unique_q, tstride, 8);
                let max_groups = unique_q.iter().map(|s| (s.k / 32) as usize).max().unwrap_or(0);
                self.go_in(
                    KernelId::QuantX8B1,
                    &qargs,
                    (max_groups.div_ceil(16), unique_q.len(), 1),
                    128,
                    arenas.clone(),
                    0,
                )?;
            }
            let (k_q8, q8_tile, k_iq4, k_q6k, k_q5k, k_q4k) = if use_preq {
                let q8_rows: u32 = q8.iter().map(|s| s.nrows).sum();
                let (kq, kt) = if q8_rows <= 256 {
                    (KernelId::MvQ8Dp4aPreq1r, 1u32)
                } else {
                    (KernelId::MvQ8Dp4aPreq, 4u32)
                };
                let (q6, q5, q4) = match qk_lf() {
                    2 => (KernelId::MvQ6kDp4aPreqLf2, KernelId::MvQ5kDp4aPreqLf2, KernelId::MvQ4kDp4aPreqLf2),
                    3 => (KernelId::MvQ6kDp4aPreqLf3, KernelId::MvQ5kDp4aPreqLf3, KernelId::MvQ4kDp4aPreqLf3),
                    _ => (KernelId::MvQ6kDp4aPreq, KernelId::MvQ5kDp4aPreq, KernelId::MvQ4kDp4aPreq),
                };
                (kq, kt, KernelId::MvIq4XsDp4aPreq, q6, q5, q4)
            } else {
                (
                    KernelId::MvQ8Dp4a,
                    8u32,
                    KernelId::MvIq4XsDp4a,
                    KernelId::MvQ6kDp4a,
                    KernelId::MvQ5kDp4a,
                    KernelId::MvQ4kDp4a,
                )
            };
            for (kernel, row_tile, group) in [
                (k_q8, q8_tile, &q8[..]),
                (k_iq4, 16, &iq4[..]),
                (k_q6k, 8, &q6k[..]),
                (k_q5k, 8, &q5k[..]),
                (k_q4k, 8, &q4k[..]),
                (KernelId::MvBf161r, 1, &bf16[..]),
                (KernelId::MvIq3XxsLf, 8, &iq3[..]),
                (KernelId::Mv, 8, &other[..]),
            ] {
                if !group.is_empty() {
                    let (args, blocks) = self.mv_args(group, tstride, row_tile);
                    self.go_in(kernel, &args, (blocks, 1, 1), 128, arenas.clone(), 0)?;
                }
            }
            return Ok(());
        }
        let (args, blocks) = self.mv_args(segs, tstride, 8);
        self.go_in(
            if tokens == 1 { KernelId::Mv } else { KernelId::MvFfnCtrl },
            &args,
            (blocks, tokens, 1),
            128,
            arenas,
            0,
        )
    }

    fn mix_rows(&mut self, jobs: &[MixJob], tokens: usize) -> Result<()> {
        self.mix_rows_with(KernelId::Mix, jobs, tokens)
    }

    fn mix_rows_with(&mut self, kernel: KernelId, jobs: &[MixJob], tokens: usize) -> Result<()> {
        self.mix_in(kernel, jobs, tokens, self.act_rows(tokens).0)
    }

    fn mix_in(
        &mut self,
        kernel: KernelId,
        jobs: &[MixJob],
        tokens: usize,
        arenas: Range<usize>,
    ) -> Result<()> {
        self.go_packed(
            kernel,
            &ArgPack::new(jobs),
            (jobs.len(), tokens, 1),
            #[cfg(feature = "cuda")]
            576,
            #[cfg(not(feature = "cuda"))]
            192,
            arenas,
            0,
        )
    }

    fn mix_job(
        &self,
        states: &[usize],
        q_off: i32,
        n_q: u32,
        outs: &[u32],
        norms: &[i32],
    ) -> MixJob {
        let mut job = MixJob {
            n_s: states.len() as u32,
            n_q,
            q_off,
            eps: self.model.eps,
            norm_off: [-1; 4],
            ncopy: [[-1; 3]; 4],
            hcopy: [[-1; 3]; 4],
            hout: [-1; 4],
            hstride: (2 * E) as u32,
            ..Default::default()
        };
        for (off, &state) in job.s_off.iter_mut().zip(states) {
            *off = Arena::vec(state);
        }
        job.out_off[..outs.len()].copy_from_slice(outs);
        job.norm_off[..norms.len()].copy_from_slice(norms);
        job
    }

    /// Asks a decode mix to also write its first `outs` outputs pre-quantized, into the
    /// `act` slots `mv_in` would quantize them to (lever 8 item 5). Returns what to hand to
    /// `self.prequant` once the mix is launched; empty when the next matvec quantizes itself.
    #[cfg(feature = "cuda")]
    fn mix_prequant(&self, job: &mut MixJob, outs: usize, tokens: usize) -> ArrayVec<(u32, u32), 3> {
        let mut pre = ArrayVec::new();
        if tokens == 1
            && self.generation
            && self.prefill.is_fast()
            && cuda_dp4a_enabled()
            && mix_q8_enabled()
            && job.tstride == 0
            && self.ar.act.is_multiple_of(64)
        {
            for q in 0..outs.min(3) {
                job.q8_out |= self.ar.act | (1 << q);
                pre.push((job.out_off[q], self.ar.act + q as u32 * preq_words(E as u32)));
            }
        }
        pre
    }

    /// `jobs` are consecutive controller channels starting at `first`, each reading
    /// its message from that channel's concat slot.
    fn ctrl_down(&mut self, jobs: &[CtrlJob], first: usize, tokens: usize) -> Result<()> {
        let ar = self.ar;
        let segs: ArrayVec<Seg, 4> = jobs
            .iter()
            .enumerate()
            .map(|(c, j)| Self::seg_pb(j.d_off, 64, (2 * E) as u32, ar.cat[first + c], j.out_off))
            .collect();
        if self.prefill.is_fast() && (tokens >= 2 || cfg!(feature = "rocm")) {
            self.mv_q8_projection(&segs, tokens)
        } else {
            self.mv_rows(&segs, tokens)
        }
    }

    fn ctrl_apply(&mut self, jobs: &[CtrlJob], first: usize, tokens: usize) -> Result<()> {
        self.ctrl_down(jobs, first, tokens)?;
        let (arenas, tstride) = self.act_rows(tokens);
        let apply = Self::ctrl_args(jobs, tstride);
        self.go_in(
            KernelId::CtrlApply,
            &apply,
            (E / 32, jobs.len(), tokens),
            256,
            arenas,
            0,
        )
    }

    fn ctrl_args(jobs: &[CtrlJob], tstride: u32) -> CtrlArgs {
        let mut apply = CtrlArgs {
            n_c: jobs.len() as u32,
            tstride,
            ..Default::default()
        };
        apply.job[..jobs.len()].copy_from_slice(jobs);
        apply
    }

    fn ctrl(&mut self, jobs: &[CtrlJob], first: usize, tokens: usize) -> Result<()> {
        self.ctrl_norm(jobs, first, tokens, controller::Site::Ffn)
    }

    fn ctrl_norm(
        &mut self,
        jobs: &[CtrlJob],
        first: usize,
        tokens: usize,
        site: controller::Site,
    ) -> Result<()> {
        #[cfg(any(feature = "rocm", all(test, all(feature = "cuda", feature = "iq3"))))]
        if self.ms_rows.is_some() && self.device.has_imsa() {
            return self.ms_controllers(jobs, first, tokens);
        }
        // For prefill (T >= 16), project all gain/forget matrices through MvQ8Wmma in one
        // batched tensor-core launch into dead arena scratch, then run one register-only
        // post+RMSNorm pass instead of reading controller weights once per token.
        if self.prefill.is_fast()
            && !self.generation
            && tokens >= 16
            && self.ms_strict_width.is_none()
        {
            self.ctrl_down(jobs, first, tokens)?;
            let ar = self.ar;
            let scratch: [u32; 6] = match site {
                controller::Site::Attention => [
                    ar.q,
                    ar.gate,
                    ar.attn_g,
                    ar.act,
                    ar.act + E as u32,
                    ar.act + (2 * E) as u32,
                ],
                controller::Site::Ffn => [ar.act, ar.act + E as u32, 0, 0, 0, 0],
            };
            debug_assert!(jobs.len() * 2 <= scratch.len());
            let mut segs: ArrayVec<Seg, 6> = ArrayVec::new();
            let mut post_jobs: ArrayVec<CtrlJob, 4> = ArrayVec::new();
            for (idx, &j) in jobs.iter().enumerate() {
                let dg_off = scratch[idx * 2];
                let df_off = scratch[idx * 2 + 1];
                segs.push(Self::seg_pb(j.gain_off, E as u32, 64, j.out_off, dg_off));
                segs.push(Self::seg_pb(j.forget_off, E as u32, 64, j.out_off, df_off));
                post_jobs.push(CtrlJob {
                    gain_off: dg_off,
                    forget_off: df_off,
                    ..j
                });
            }
            self.mv_q8_projection(&segs, tokens)?;
            let (arenas, tstride) = self.act_rows(tokens);
            return self.go_in(
                KernelId::CtrlPostNorm,
                &Self::ctrl_args(&post_jobs, tstride),
                (tokens, post_jobs.len(), 1),
                192,
                arenas,
                0,
            );
        }
        let fused = match controller::select(self.prefill, self.generation, tokens, site) {
            controller::Norm::Split => None,
            controller::Norm::LastArrival => Some((KernelId::CtrlNormB1, (E / 32, jobs.len(), tokens), 256)),
            controller::Norm::Row(threads) => {
                Some((KernelId::CtrlNormRow, (tokens, jobs.len(), 1), threads))
            }
        };
        if let Some((kernel, grid, threads)) = fused {
            self.ctrl_down(jobs, first, tokens)?;
            let (arenas, tstride) = self.act_rows(tokens);
            return self.go_in(
                kernel,
                &Self::ctrl_args(jobs, tstride),
                grid,
                threads,
                arenas,
                0,
            );
        }
        self.ctrl_apply(jobs, first, tokens)?;
        let (arenas, tstride) = self.act_rows(tokens);
        let mut norm = NormArgs {
            n: jobs.len() as u32,
            nparts: (E / 32) as u32,
            eps: 1e-6,
            tstride,
            ..Default::default()
        };
        for (d, j) in norm.job.iter_mut().zip(jobs) {
            *d = NormJob {
                in_off: j.res_out,
                out_off: j.res_out,
                w_off: j.norm_w as u32,
                ss_off: j.ss_off,
            };
        }
        self.go_in(KernelId::Norm, &norm, (jobs.len(), tokens, 1), 256, arenas, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_inputs(
        &mut self,
        pos: usize,
        visit: Visit,
        cur: usize,
        blocks: &mut Blocks,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> Result<(usize, MoeArgs)> {
        self.layer_attention_head(visit, cur, blocks, msg)?;
        // No route-dependent copies in this region. A staged set aliases the
        // next cold bind, so only a stable per-layer allocation can be recorded.
        let recordable = self.generation && self.device.can_record_decode(self.weight);
        #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
        let recordable = recordable && self.shared_history.is_none();
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let recordable = recordable && self.whole_meta.is_none();
        // Traced router inputs are read eagerly in `route`, so no visit may replay a graph.
        #[cfg(feature = "iq3")]
        let recordable = recordable && !crate::experts::trace::inputs_enabled();
        let hit = recordable && self.device.decode_graphs().unwrap()[visit.slot].is_some();
        if hit {
            return self.replay_decode_graph(pos, visit, cur, blocks, va);
        }
        let (mid, output) = self.attention_tail_layout(pos, visit, cur, blocks, va, pinned)?;
        self.pre_attn_out_proj(visit)?;
        if recordable {
            let bindings = self.device.decode_bindings(self.weight, self.sliding);
            self.recording = Some((GraphBuilder::new(&self.device.stream)?, bindings));
        }
        let submitted =
            self.after_attention(pos, visit, (mid, output), blocks, msg.is_some(), va, pinned);
        if let Some((builder, _)) = self.recording.take() {
            let routed = submitted?;
            let expected = if msg.is_some() { 6 } else { 4 };
            #[cfg(feature = "cuda")]
            assert!(builder.node_count() >= expected);
            #[cfg(not(feature = "cuda"))]
            assert_eq!(builder.node_count(), expected);
            let graph = builder.finish(routed, va.next)?;
            let routed = graph.route;
            let graph = self.device.decode_graphs().unwrap()[visit.slot].insert(graph);
            graph.launch()?;
            Ok(routed)
        } else {
            submitted
        }
    }

    /// The recorded graph carries its own output layout and vector cursor, so a hit
    /// only owes the attention and the block start that later visits still read.
    fn replay_decode_graph(
        &mut self,
        pos: usize,
        visit: Visit,
        cur: usize,
        blocks: &mut Blocks,
        va: &mut VecAlloc,
    ) -> Result<(usize, MoeArgs)> {
        self.visit += 1;
        self.attention_and_combine(pos, visit)?;
        if visit.layer.is_multiple_of(BLOCK) {
            blocks.push(cur);
        }
        self.pre_attn_out_proj(visit)?;
        let graph = self.device.decode_graphs().unwrap()[visit.slot].as_ref().unwrap();
        graph.launch()?;
        va.next = graph.next_vec;
        Ok(graph.route)
    }

    fn pre_attn_out_proj(&mut self, visit: Visit) -> Result<()> {
        let base_off = (self.act_range().start + self.ar.attn_g as usize) as u32;
        self.pre_attn_out_rows(visit, base_off, 0, 1)
    }

    /// This step runs inside a patch-transaction verify trial.
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    fn patch_trial(&self) -> bool {
        self.verify_patch_eager || self.verify_live.is_some_and(|live| live.patch_transaction)
    }

    #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
    fn patch_trial(&self) -> bool {
        false
    }

    fn pre_attn_out_rows(&mut self, visit: Visit, base_off: u32, stride: u32, width: u32) -> Result<()> {
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if self.patch_trial() {
            return self.device.scale_verify_heads(visit.layer, visit.slot, base_off, stride, width);
        }
        self.device.run_pre_attn_out_proj(visit.layer, visit.slot, self.generation, base_off, stride, width)
    }

    #[allow(clippy::too_many_arguments)]
    fn after_attention(
        &mut self,
        pos: usize,
        visit: Visit,
        (mid, output): (usize, Seg),
        blocks: &[usize],
        use_ctl: bool,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> Result<(usize, MoeArgs)> {
        self.attention_post(pos, visit, output)?;
        let x_off = self.ffn_prep(blocks, mid, use_ctl, 1)?;
        self.route(visit, blocks, mid, x_off, va, pinned)
    }

    fn layer_attention_head(
        &mut self,
        visit: Visit,
        cur: usize,
        blocks: &[usize],
        msg: Option<(usize, usize)>,
    ) -> Result<()> {
        self.bind_attention(visit.layer)?;
        let xin = self.attention_prep(cur, blocks, msg, 1)?;
        self.attention_projections(1, 1, visit, xin)
    }

    fn bind_attention(&mut self, ip: usize) -> Result<()> {
        self.weight = ip;
        self.device.bind(self.model, ip)?;
        self.sliding = self.model.layers[ip].swa;
        Ok(())
    }

    fn attention_prep(
        &mut self,
        cur: usize,
        blocks: &[usize],
        msg: Option<(usize, usize)>,
        tokens: usize,
    ) -> Result<[u32; 3]> {
        let ip = self.weight;
        let model = self.model;
        let l = &model.layers[ip];
        let ar = self.ar;
        let tstride = self.act_rows(tokens).1;
        #[cfg(feature = "iq3")]
        let iq3 = model.uses_packed_iq();
        #[cfg(not(feature = "iq3"))]
        let iq3 = false;
        let mix = if controller::iq3_bundle(self.prefill, self.generation, tokens, iq3) {
            KernelId::MixB1Attn
        } else {
            KernelId::Mix
        };

        // ---- attention inputs: depth mix (+ loop control) -> normalized q/k/v inputs
        let norms: [i32; 3] = if l.swa {
            [l.attn_norm; 3]
        } else {
            [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm]
        };
        let mut st = live_states(blocks);
        st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin = if let Some((b0, b1)) = msg {
            let lw = &model.loops[ip - LOOP_START];
            // raw mixed inputs u_j -> inp[j]; RMSNorm'd copies -> cat[j][0:E]; messages m_j -> msg[j], normalized -> cat[j][E:2E]
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa {
                ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32];
            } else {
                for j in 0..3 {
                    ja.ncopy[j][0] = ar.cat[j] as i32;
                }
            }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 {
                jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32;
            }
            ja.tstride = tstride;
            jm.tstride = tstride;
            self.mix_rows_with(mix, &[ja, jm], tokens)?;
            let cj: [CtrlJob; 3] = std::array::from_fn(|j| {
                let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                CtrlJob {
                    u_off: u,
                    m_off: ar.msg[j],
                    d_off: lw.down[j],
                    out_off: ar.ctrlg[j],
                    gain_off: lw.gain[j],
                    forget_off: lw.forget[j],
                    res_out: ar.cin[j],
                    ss_off: ar.ssp[j],
                    norm_w: norms[j],
                    ctr: 8 + j as u32,
                }
            });
            self.ctrl_norm(&cj, 0, tokens, controller::Site::Attention)?;
            ar.cin
        } else {
            let nn: ArrayVec<i32, 3> = if l.swa {
                ArrayVec::from_iter([l.attn_norm])
            } else {
                norms.into()
            };
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn);
            ja.tstride = tstride;
            #[cfg(feature = "cuda")]
            let pre = self.mix_prequant(&mut ja, if l.swa { 1 } else { nq as usize }, tokens);
            self.mix_rows_with(mix, &[ja], tokens)?;
            #[cfg(feature = "cuda")]
            {
                self.prequant = pre;
            }
            if l.swa {
                [ar.inp[0]; 3]
            } else {
                ar.inp
            }
        };
        Ok(xin)
    }

    fn attention_projections(
        &mut self,
        rows: usize,
        query_rows: usize,
        visit: Visit,
        xin: [u32; 3],
    ) -> Result<()> {
        let l = &self.model.layers[visit.layer];
        let ar = self.ar;
        let mut segs: ArrayVec<Seg, 8> = [
            Self::seg(&l.wq, xin[0], ar.q),
            Self::seg(&l.wgate, xin[0], ar.gate),
            Self::seg(&l.wrel, xin[0], ar.rel),
            Self::seg(&l.wsink, xin[0], ar.sink),
            Self::seg(&l.wk, xin[1], ar.k),
            Self::seg(&l.wv, xin[2], ar.v),
        ]
        .into_iter()
        .collect();
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
            segs.push(Self::seg(kp, xin[1], ar.kdyn));
            segs.push(Self::seg(vp, xin[2], ar.vdyn));
        }
        debug_assert!(segs.iter().all(|s| s.epi == 0));
        if query_rows < rows {
            let (query, kv) = segs.split_at(4);
            self.attention_projection_tiles(kv, rows)?;
            self.attention_projection_tiles(query, query_rows)?;
        } else if self.prefill.is_fast() && self.ms_strict_width.unwrap_or(rows) >= 2 {
            self.attention_projection_tiles(&segs, rows)?;
        } else {
            self.mv_rows(&segs, rows)?;
        }
        if self.device.has_persona_attn_proj(visit.layer) {
            let (arenas, arena_stride) = self.act_rows(rows);
            self.device.run_post_attn_proj(
                visit.layer,
                arenas.start as u32,
                arena_stride,
                rows as u32,
                xin,
                ar.q,
                ar.gate,
                ar.rel,
                ar.sink,
                ar.k,
                ar.v,
                self.patch_trial(),
            )?;
        }
        Ok(())
    }

    fn attention_projection_tiles(&mut self, segs: &[Seg], tokens: usize) -> Result<()> {
        let (q8, other): (Vec<_>, Vec<_>) = segs.iter().copied().partition(|s| s.wtype == T_Q8_0);
        if !q8.is_empty() {
            self.mv_q8_projection(&q8, tokens)?;
        }
        let (qk, fallback): (Vec<_>, Vec<_>) = other
            .into_iter()
            .partition(|s| matches!(s.wtype, T_Q4_K | T_Q5_K | T_Q6_K | T_IQ3_XXS | T_IQ4_XS | T_BF16));
        if !qk.is_empty() {
            self.mv_qk_projection(&qk, tokens, Projection::Input)?;
        }
        if !fallback.is_empty() {
            self.mv_rows(&fallback, tokens)?;
        }
        Ok(())
    }

    fn mv_q8_projection(&mut self, segs: &[Seg], tokens: usize) -> Result<()> {
        let (arenas, stride) = self.act_rows(tokens);
        let covered = if self.ms_strict_width.is_none() && stride.is_multiple_of(4) {
            tokens / 16 * 16
        } else {
            0
        };
        if covered == 0 {
            return self.mv_projection_tile::<4>(KernelId::MvQ8Proj, segs, tokens, 0);
        }
        let eligible = |s: &Seg| {
            s.wtype == T_Q8_0
                && s.epi == 0
                && s.nrows.is_multiple_of(64)
                && s.k.is_multiple_of(32)
                && s.row_bytes == s.k / 32 * 34
                && s.in_off.is_multiple_of(4)
        };
        let split_segs;
        let segs = if segs.iter().all(eligible) {
            segs
        } else {
            let (matrix, vector): (Vec<_>, Vec<_>) = segs.iter().copied().partition(eligible);
            self.mv_projection_tile::<4>(KernelId::MvQ8Proj, &vector, tokens, 0)?;
            if matrix.is_empty() {
                return Ok(());
            }
            split_segs = matrix;
            &split_segs
        };
        let split = arenas.start + covered * stride as usize;
        // Pre-quantize unique large-K inputs ONCE into dead ar.act (9 words/32 floats, 4x
        // smaller & MALL-resident) so all row-blocks skip redundant f32 reads + quantization.
        let act_limit = (super::model::TOPK * super::model::FF) as u32;
        let act_end = self.ar.act + act_limit;
        let disjoint_act = |off: u32, len: u32| off + len <= self.ar.act || off >= act_end;
        let total_nrows: u32 = segs.iter().map(|s| s.nrows).sum();
        let act0 = self.ar.act.next_multiple_of(4);
        let small_staged = cfg!(feature = "cuda")
            && q8_staged()
            && q8_ctrl_preq()
            && covered >= 16
            && total_nrows >= 64
            && segs.iter().all(|s| q8_staged_geom_fits(s, stride));
        let can_prequant = cfg!(any(feature = "rocm", feature = "cuda"))
            && ((covered >= 64 && total_nrows >= 512) || small_staged)
            && segs.iter().all(|s| {
                s.k >= 256 && disjoint_act(s.in_off, s.k) && disjoint_act(s.out_off, s.nrows)
            });
        let mut q_segs: ArrayVec<Seg, 8> = ArrayVec::new();
        let mut unique_q: ArrayVec<Seg, 8> = ArrayVec::new();
        let mut q_cursor = act0 - self.ar.act;
        if can_prequant {
            let mut ok = true;
            for &s in segs {
                let found = unique_q
                    .iter()
                    .find(|u| u.in_off == s.in_off && u.k == s.k)
                    .map(|u| u.in2_off);
                let slot = if let Some(off) = found {
                    off
                } else {
                    let words = ((s.k / 32) * 9).next_multiple_of(4);
                    if q_cursor + words > act_limit {
                        ok = false;
                        break;
                    }
                    let off = (self.ar.act + q_cursor) as i32;
                    q_cursor += words;
                    unique_q.push(Seg { in2_off: off, ..s });
                    off
                };
                q_segs.push(Seg { in2_off: slot, ..s });
            }
            if ok && !unique_q.is_empty() {
                let (mv, _) = self.mv_args(&unique_q, stride, 64);
                let max_groups = unique_q.iter().map(|s| (s.k / 32) as usize).max().unwrap_or(0);
                let qargs = MvQ8Args {
                    mv,
                    tokens: covered as u32,
                };
                let use_split = cfg!(feature = "cuda")
                    && q8_staged()
                    && q8_v2()
                    && q_segs.iter().all(|s| q8_staged_fits(s, stride));
                self.go_in(
                    if use_split { KernelId::QuantX8Split } else { KernelId::QuantX8 },
                    &qargs,
                    (max_groups.div_ceil(64), covered, unique_q.len()),
                    256,
                    arenas.start..split,
                    0,
                )?;
                if use_split {
                    self.mv_q8_split_in(&q_segs, covered, arenas.start..split, stride)?;
                } else {
                    self.mv_matrix_in(KernelId::MvQ8Wmma, &q_segs, covered, arenas.start..split, stride)?;
                }
            } else {
                self.mv_matrix_in(KernelId::MvQ8Wmma, segs, covered, arenas.start..split, stride)?;
            }
        } else {
            self.mv_matrix_in(KernelId::MvQ8Wmma, segs, covered, arenas.start..split, stride)?;
        }
        if covered != tokens {
            // Advance from the lowest physical address, not the oldest logical token.
            let tail = tokens - covered;
            let (mv, blocks) = self.mv_args(segs, stride, 8);
            let args = MvQ8Args {
                mv,
                tokens: tail as u32,
            };
            self.go_in(
                KernelId::MvQ8Proj,
                &args,
                (blocks, tail.div_ceil(4), 1),
                128,
                split..arenas.end,
                0,
            )?;
        }
        Ok(())
    }

    fn mv_q8_split_in(
        &mut self,
        segs: &[Seg],
        tokens: usize,
        arenas: Range<usize>,
        stride: u32,
    ) -> Result<()> {
        if tokens >= 64 && segs.iter().all(|s| s.nrows.is_multiple_of(128)) {
            let (mv128, blocks128) = self.mv_args(segs, stride, 128);
            if blocks128 * tokens.div_ceil(128) >= 46 {
                return self.go_in(
                    KernelId::MvQ8WmmaSplit128,
                    &MvQ8Args { mv: mv128, tokens: tokens as u32 },
                    (blocks128, tokens.div_ceil(128), 1),
                    256,
                    arenas,
                    0,
                );
            }
        }
        let (mv, blocks) = self.mv_args(segs, stride, 64);
        let args = MvQ8Args {
            mv,
            tokens: tokens as u32,
        };
        if q8_tile16() && tokens.is_multiple_of(16) && blocks * tokens.div_ceil(64) < 92 {
            if blocks * tokens.div_ceil(32) >= 32 {
                return self.go_in(
                    KernelId::MvQ8WmmaSplit32,
                    &args,
                    (blocks, tokens.div_ceil(32), 1),
                    128,
                    arenas,
                    0,
                );
            }
            return self.go_in(
                KernelId::MvQ8WmmaSplit16,
                &args,
                (blocks, tokens / 16, 1),
                128,
                arenas,
                0,
            );
        }
        self.go_in(
            KernelId::MvQ8WmmaSplit64,
            &args,
            (blocks, tokens.div_ceil(64), 1),
            128,
            arenas,
            0,
        )
    }

    fn mv_matrix_in(
        &mut self,
        kernel: KernelId,
        segs: &[Seg],
        tokens: usize,
        arenas: Range<usize>,
        stride: u32,
    ) -> Result<()> {
        let (mv, blocks) = self.mv_args(segs, stride, 64);
        let args = MvQ8Args {
            mv,
            tokens: tokens as u32,
        };
        // CUDA: the K-quant projection stages activations for 64-token tiles.
        if cfg!(feature = "cuda") && kernel == KernelId::MvQkWmma && qk_staged() {
            return self.go_in(
                KernelId::MvQkWmma64,
                &args,
                (blocks, tokens.div_ceil(64), 1),
                128,
                arenas,
                0,
            );
        }
        if cfg!(feature = "cuda")
            && kernel == KernelId::MvQ8Wmma
            && q8_staged()
            && segs.iter().all(|s| q8_staged_fits(s, stride))
        {
            return self.go_in(
                KernelId::MvQ8WmmaStaged,
                &args,
                (blocks, tokens.div_ceil(64), 1),
                128,
                arenas,
                0,
            );
        }
        // CUDA: a launch with fewer CTAs than two per SM runs 16-token tiles (same output).
        if cfg!(feature = "cuda")
            && kernel == KernelId::MvQ8Wmma
            && q8_tile16()
            && tokens.is_multiple_of(16)
            && blocks * tokens.div_ceil(64) < 92
        {
            return self.go_in(
                KernelId::MvQ8Wmma16,
                &args,
                (blocks, tokens / 16, 1),
                128,
                arenas,
                0,
            );
        }
        let token_tile = if (cfg!(feature = "rocm")
            && matches!(kernel, KernelId::MvQ8Wmma | KernelId::MvQkWmma))
            || (cfg!(feature = "cuda") && matches!(kernel, KernelId::MvQ8Wmma))
        {
            64
        } else {
            32
        };
        self.go_in(
            kernel,
            &args,
            (blocks, tokens.div_ceil(token_tile), 1),
            128,
            arenas,
            0,
        )
    }

    fn mv_projection_tile<const RHS: usize>(
        &mut self,
        kernel: KernelId,
        segs: &[Seg],
        tokens: usize,
        shared: u32,
    ) -> Result<()> {
        let (arenas, stride) = self.act_rows(tokens);
        self.mv_projection_tile_in::<RHS>(kernel, segs, tokens, shared, arenas, stride)
    }

    fn mv_projection_tile_in<const RHS: usize>(
        &mut self,
        kernel: KernelId,
        segs: &[Seg],
        tokens: usize,
        shared: u32,
        arenas: Range<usize>,
        stride: u32,
    ) -> Result<()> {
        let grid_y = tokens.div_ceil(RHS);
        let single_row = matches!(kernel, KernelId::MvQ8Proj)
            && grid_y == 1
            && segs.iter().map(|s| s.nrows).sum::<u32>() <= 256;
        let (launch_kernel, row_tile, threads) = if single_row {
            (KernelId::MvQ8Proj1r, 1, 32)
        } else {
            (kernel, 8, 128)
        };
        let (mv, blocks) = self.mv_args(segs, stride, row_tile);
        let args = MvQ8Args {
            mv,
            tokens: tokens as u32,
        };
        self.go_in(launch_kernel, &args, (blocks, grid_y, 1), threads, arenas, shared)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_tail_layout(
        &mut self,
        pos: usize,
        visit: Visit,
        cur: usize,
        blocks: &mut Blocks,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> Result<(usize, Seg)> {
        self.visit += 1;
        self.attention_and_combine(pos, visit)?;
        Ok(self.attention_output_layout(visit, cur, blocks, va, pinned))
    }

    fn attention_post(&mut self, _pos: usize, visit: Visit, so: Seg) -> Result<()> {
        if self.device.has_persona_wo(visit.layer) {
            let raw = Seg { epi: 0, ..so };
            self.mv(&[raw])?;
            let base = self.act_range().start as u32;
            self.device.run_post_attn_out_proj(
                visit.layer,
                base + raw.in_off,
                base + raw.out_off,
                0,
                1,
                self.patch_trial(),
            )?;
            let args = AttnPostArgs {
                out_off: so.out_off,
                res_off: so.res_off,
                cs_off: so.cs_off,
                convw_off: so.convw_off,
                arena_stride: 0,
                tokens: 1,
            };
            return self.go(KernelId::AttnPostChunk, &args, (E / 32, 1, 1), 32);
        }
        self.mv(&[so])?;
        Ok(())
    }

    fn attention_and_combine(&mut self, pos: usize, visit: Visit) -> Result<()> {
        if !self.sliding && self.pager.is_some() {
            return self.paged_attention(visit.slot, self.attention_args(pos, visit), 1, 1);
        }
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if let Some(meta) = self.whole_meta {
            return self.whole_attention(visit, meta);
        }
        let nsplit = self.attention(pos, visit)?;
        self.attention_combine(nsplit)
    }

    /// The row-independent half of one visit's attention arguments, with whether the
    /// layer is sliding-window. Built once per visit, not once per row of a chunk.
    fn visit_args(&self, Visit { layer: ip, slot }: Visit) -> (AttnArgs, bool) {
        let l = &self.model.layers[ip];
        let ar = self.ar;
        let (kb, vb, kcap) = self.cache.slot(slot);
        let words = self.cache.encoding().vector_words() as u32;
        let base = AttnArgs {
            cap: kcap,
            k_base: kb,
            v_base: vb,
            cs_off: (slot * NCH * 3) as u32,
            q_off: ar.q,
            k_off: ar.k,
            v_off: ar.v,
            r_off: ar.rel,
            sink_off: ar.sink,
            kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 },
            vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 },
            part_off: ar.part,
            kconv_w: l.k_conv,
            vconv_w: l.v_conv,
            qclip_w: l.q_clip,
            relclip_w: l.rel_clip,
            relbias_w: l.rel_bias,
            gate_off: ar.gate,
            out_off: ar.attn_g,
            gstr: kcap * words,
            istr: words,
            ..Default::default()
        };
        (base, l.swa)
    }

    /// One row over a visit's shared arguments: its position, scale and work split.
    fn row_args(&self, (base, swa): &(AttnArgs, bool), pos: usize) -> AttnArgs {
        let tau = if *swa { 1.0 } else { full_tau(self.model, pos) };
        let nkeys = if *swa { (pos + 1).min(EXT) } else { pos + 1 };
        let (kps, nsplit) = if self.ar.max_split <= 1 {
            (nkeys.next_multiple_of(32).max(32), 1)
        } else {
            split_work(nkeys)
        };
        AttnArgs {
            pos: pos as u32,
            nkeys: nkeys as u32,
            first_pos: (pos + 1 - nkeys) as u32,
            ring: *swa as u32,
            kps: kps as u32,
            nsplit: nsplit as u32,
            pad: 1,
            tau,
            ..*base
        }
    }

    fn attention_args(&self, pos: usize, visit: Visit) -> AttnArgs {
        self.row_args(&self.visit_args(visit), pos)
    }

    fn attention(&mut self, pos: usize, visit: Visit) -> Result<u32> {
        let aa = self.attention_args(pos, visit);
        #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
        if let Some(master) = self.shared_history {
            let args = master.attention_args(aa, visit.slot);
            let act_range = self.act_range();
            self.device
                .dispatch_shared_attention(master.bank(self.sliding), &args, act_range)?;
            return Ok(aa.nsplit);
        }
        self.go(KernelId::Attn, &aa, (aa.nsplit as usize, NKV, 1), 128)?;
        Ok(aa.nsplit)
    }

    fn attention_combine(&mut self, nsplit: u32) -> Result<()> {
        let ar = self.ar;
        let ca = CombineArgs {
            part_off: ar.part,
            nsplit,
            gate_off: ar.gate,
            out_off: ar.attn_g,
        };
        self.go(KernelId::AttnCombine, &ca, (NH, 1, 1), 128)
    }

    fn attention_output_layout(
        &self,
        Visit { layer: ip, slot }: Visit,
        cur: usize,
        blocks: &mut Blocks,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> (usize, Seg) {
        let ar = self.ar;
        let l = &self.model.layers[ip];
        let cs_slot = (slot * NCH * 3) as u32;
        let block_start = ip % BLOCK == 0;
        let mut live = Live::default();
        live.keep(cur);
        for &vector in blocks.iter().chain(pinned) {
            live.keep(vector);
        }
        let mid = va.alloc(live);
        let mut so = Self::seg(&l.wo, ar.attn_g, Arena::vec(mid));
        so.epi = 1;
        so.res_off = if block_start {
            -1
        } else {
            Arena::vec(cur) as i32
        };
        so.cs_off = cs_slot + (2 * NKV * HD * 3) as u32;
        so.convw_off = l.attn_post_conv;
        if block_start {
            blocks.push(cur);
        }
        (mid, so)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_output_chunk(
        &mut self,
        positions: Range<usize>,
        query_start: usize,
        visit: Visit,
        cur: usize,
        blocks: &mut Blocks,
        va: &mut VecAlloc,
        pinned: &[usize],
        cancel: Option<&dyn Fn() -> bool>,
    ) -> Result<usize> {
        let tokens = positions.end - query_start;
        self.visit += 1;
        // Keep the original attention spans: even a span with no queries still
        // advances K/V and its convolution taps for every row.
        #[cfg(feature = "rocm")]
        let width = {
            let swa = self.model.layers[visit.layer].swa;
            let cap = self.cache.slot(visit.slot).2 as usize;
            let tensor_wide = !self.is_verify_live()
                && (swa || self.pager.is_none())
                && positions.len() >= TENSOR_QUERY_TILE
                && if swa {
                    cap == EXT
                } else {
                    positions.end <= cap
                };
            if tensor_wide {
                EXT
            } else {
                super::prefill::ATTENTION_PREFILL_WIDTH
            }
        };
        #[cfg(not(feature = "rocm"))]
        let width = {
            let swa = self.model.layers[visit.layer].swa;
            let cap = self.cache.slot(visit.slot).2 as usize;
            let wide_swa = cfg!(feature = "cuda")
                && swa
                && swa_wide_enabled()
                && !self.cache.encoding().is_kv8()
                && !self.is_verify_live()
                && query_start <= positions.start
                && positions.len() >= TENSOR_QUERY_TILE
                && cap == EXT;
            if wide_swa {
                EXT
            } else {
                super::prefill::ATTENTION_PREFILL_WIDTH
            }
        };
        for (tile, start) in (positions.start..positions.end).step_by(width).enumerate() {
            let end = (start + width).min(positions.end);
            let first = start.max(query_start);
            let kv_prepared = first > start;
            if kv_prepared {
                self.prepare_full_kv(start..end, positions.end - start, visit)?;
            }
            if first < end {
                self.attention_chunk(first..end, positions.end - first, visit, kv_prepared)?;
            }
            // Large histories make attention dominate a visit; bound outstanding tiles too.
            if (tile + 1).is_multiple_of(4) || end == positions.end {
                self.prefill_checkpoint(cancel)?;
            }
        }
        {
            let (arenas, arena_stride) = self.act_rows(tokens);
            let base_off = (arenas.start + self.ar.attn_g as usize) as u32;
            self.pre_attn_out_rows(visit, base_off, arena_stride, tokens as u32)?;
        }
        let (mid, so) = self.attention_output_layout(visit, cur, blocks, va, pinned);
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let no_prefix = self.verifier_prefix == [0; 3];
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let no_prefix = true;
        let par_post = self.prefill.is_fast() && tokens >= 16 && no_prefix;
        let fused_post = self.prefill.is_fast()
            && !par_post
            && (2..=4).contains(&tokens)
            && !self.device.has_persona_wo(visit.layer)
            && {
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                {
                    !self.device.prefill_graph_active()
                }
                #[cfg(not(all(feature = "rocm", feature = "iq3")))]
                {
                    true
                }
            }
            && matches!(
                so.wtype,
                T_Q8_0 | T_Q4_K | T_Q5_K | T_Q6_K | T_IQ3_XXS | T_IQ4_XS | T_BF16
            );
        if fused_post {
            let kernel = if so.wtype == T_Q8_0 {
                KernelId::MvQ8Proj
            } else {
                KernelId::MvQkProj
            };
            let (arenas, stride) = self.act_rows(tokens);
            let (mv, blocks) = self.mv_args(&[so], stride, 8);
            let args = MvQ8Args {
                mv,
                tokens: tokens as u32,
            };
            self.go_history([kernel, kernel], &args, (blocks, 1, 1), 128, arenas)?;
            return Ok(mid);
        }
        let raw = Seg {
            epi: 0,
            out_off: if par_post { self.ar.fout } else { so.out_off },
            ..so
        };
        if self.prefill.is_fast() && raw.wtype == T_Q8_0 && tokens >= 2 {
            self.mv_q8_projection(&[raw], tokens)?;
        } else if matches!(raw.wtype, T_Q4_K | T_Q5_K | T_Q6_K | T_IQ3_XXS | T_IQ4_XS | T_BF16) {
            self.mv_qk_projection(&[raw], tokens, Projection::Output)?;
        } else {
            self.mv_rows(&[raw], tokens)?;
        }
        if self.device.has_persona_wo(visit.layer) {
            let (arenas, arena_stride) = self.act_rows(tokens);
            self.device.run_post_attn_out_proj(
                visit.layer,
                arenas.start as u32 + raw.in_off,
                arenas.start as u32 + raw.out_off,
                arena_stride,
                tokens as u32,
                self.patch_trial(),
            )?;
        }
        let (arenas, arena_stride) = self.act_rows(tokens);
        if par_post {
            let args = AttnPostParArgs {
                in_off: raw.out_off,
                out_off: so.out_off,
                res_off: so.res_off,
                cs_off: so.cs_off,
                convw_off: so.convw_off,
                arena_stride,
                tokens: tokens as u32,
            };
            self.go_in(
                KernelId::AttnPostPar,
                &args,
                (E / 64, tokens.div_ceil(8), 1),
                64,
                arenas.clone(),
                0,
            )?;
            self.go_in(KernelId::AttnPostCs, &args, (E / 64, 1, 1), 64, arenas, 0)?;
        } else {
            let args = AttnPostArgs {
                out_off: so.out_off,
                res_off: so.res_off,
                cs_off: so.cs_off,
                convw_off: so.convw_off,
                arena_stride,
                tokens: tokens as u32,
            };
            self.go_history(
                [KernelId::AttnPostChunk, KernelId::AttnPostChunkPrefix],
                &args,
                (E / 32, 1, 1),
                32,
                arenas,
            )?;
        }
        Ok(mid)
    }

    fn prepare_full_kv(
        &mut self,
        positions: Range<usize>,
        remaining: usize,
        visit: Visit,
    ) -> Result<()> {
        let (arenas, arena_stride) = self.act_rows(remaining);
        let args = self.full_attention_args(
            positions,
            visit,
            (remaining - 1) as u32 * arena_stride,
            arena_stride,
        );
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if self.verify_live.is_some() {
            return self.verify_prepare_full(&args, arenas);
        }
        self.go_history(
            [KernelId::FullKvPrepare, KernelId::FullKvPreparePrefix],
            &args,
            (NKV, 1, 1),
            128,
            arenas,
        )
    }

    fn attention_chunk(
        &mut self,
        positions: Range<usize>,
        remaining: usize,
        visit: Visit,
        kv_prepared: bool,
    ) -> Result<()> {
        let tokens = positions.len();
        self.arena_index = 0;
        if !self.sliding && self.pager.is_some() {
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            if let Some(cap) = &mut self.paged_capture {
                return cap.cut(visit.slot, visit.layer, self.weight, remaining);
            }
            return self.paged_attention(
                visit.slot,
                self.attention_args(positions.start, visit),
                tokens,
                remaining,
            );
        }
        let (arenas, arena_stride) = self.act_rows(remaining);
        let mut args = CombineChunkArgs {
            part_off: self.ar.part,
            gate_off: self.ar.gate,
            out_off: self.ar.attn_g,
            arena_base: (remaining - 1) as u32 * arena_stride,
            arena_stride,
            nsplit: [0; super::prefill::ATTENTION_PREFILL_WIDTH],
        };
        let swa = self.model.layers[visit.layer].swa;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if self.verify_live.is_some() {
            self.verify_attention(positions, visit, arenas.clone(), &args, swa, kv_prepared)?;
            return self.verify_combine(&args, tokens, arenas, swa);
        }
        let cap = self.cache.slot(visit.slot).2 as usize;
        let grouped = tokens > 1
            && if swa {
                tokens <= cap
            } else {
                positions.end <= cap
            };
        let tensor = grouped && tokens >= TENSOR_QUERY_TILE && (!swa || cap == EXT);
        if grouped {
            self.grouped_attention(
                positions.clone(),
                visit,
                arenas.clone(),
                &mut args,
                swa,
                tensor,
                kv_prepared,
            )?;
        } else {
            debug_assert!(!kv_prepared);
            for (row, pos) in positions.clone().enumerate() {
                self.arena_index = remaining - 1 - row;
                let nsplit = self.attention(pos, visit)?;
                args.nsplit[row] = nsplit;
            }
        }
        if !tensor {
            self.go_in(
                KernelId::AttnCombineChunk,
                &args,
                (NH, tokens, 1),
                128,
                arenas.clone(),
                0,
            )?;
        }
        Ok(())
    }

    fn full_attention_args(
        &self,
        positions: Range<usize>,
        visit: Visit,
        arena_base: u32,
        arena_stride: u32,
    ) -> FullAttentionArgs {
        FullAttentionArgs {
            attn: self.attention_args(positions.start, visit),
            arena_base,
            arena_stride,
            tokens: positions.len() as u32,
            tau: [0.; super::prefill::ATTENTION_PREFILL_WIDTH],
            partition: [0; super::prefill::ATTENTION_PREFILL_WIDTH],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn grouped_attention(
        &mut self,
        positions: Range<usize>,
        visit: Visit,
        arenas: Range<usize>,
        combine: &mut CombineChunkArgs,
        swa: bool,
        tensor: bool,
        kv_prepared: bool,
    ) -> Result<()> {
        let tokens = positions.len();
        let mut args = self.full_attention_args(
            positions.clone(),
            visit,
            combine.arena_base,
            combine.arena_stride,
        );
        #[cfg(feature = "rocm")]
        let rocm_tensor = tensor;
        #[cfg(not(feature = "rocm"))]
        let rocm_tensor = false;
        let cuda_swa_flash = cfg!(feature = "cuda")
            && swa
            && tensor
            && swa_flash_enabled()
            && !self.cache.encoding().is_kv8();
        let queries = if rocm_tensor || cuda_swa_flash {
            if rocm_tensor {
                args.tau[0] = self.model.log_alpha;
                args.tau[1] = self.model.log_floor;
            }
            (0, 0, 0)
        } else {
            let visit_args = self.visit_args(visit);
            for (i, pos) in positions.enumerate() {
                let a = self.row_args(&visit_args, pos);
                args.tau[i] = a.tau;
                args.partition[i] = pack_partition(a.kps, a.nsplit);
                combine.nsplit[i] = a.nsplit;
            }
            let max_splits = *combine.nsplit[..tokens].iter().max().unwrap() as usize;
            (tokens, max_splits, NKV)
        };
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let par_kv = rocm_tensor && self.verifier_prefix == [0; 3];
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let par_kv = rocm_tensor;
        if swa {
            debug_assert!(!kv_prepared && tokens <= args.attn.cap as usize);
            let args = SlidingAttentionArgs {
                chunk: args,
                kv_stage_off: self.ar.act,
            };
            // Keep the old ring unchanged until all causal readers finish.
            if par_kv {
                self.go_in(
                    KernelId::SwaKvPreparePar,
                    &args,
                    (tokens, NKV, 1),
                    128,
                    arenas.clone(),
                    0,
                )?;
                self.go_in(
                    KernelId::SwaKvCsUpdate,
                    &args,
                    (NKV, 1, 1),
                    128,
                    arenas.clone(),
                    0,
                )?;
            } else {
                self.go_history(
                    [KernelId::SwaKvPrepare, KernelId::SwaKvPreparePrefix],
                    &args,
                    (NKV, 1, 1),
                    128,
                    arenas.clone(),
                )?;
            }
            if tensor {
                self.swa_tensor_attention(&args, arenas.clone())?;
            } else {
                self.go_in(KernelId::SwaAttnChunk, &args, queries, 128, arenas.clone(), 0)?;
            }
            self.go_in(KernelId::SwaKvCommit, &args, (tokens, NKV, 1), 128, arenas, 0)
        } else {
            if !kv_prepared {
                if par_kv {
                    self.go_in(
                        KernelId::FullKvPreparePar,
                        &args,
                        (tokens, NKV, 1),
                        128,
                        arenas.clone(),
                        0,
                    )?;
                    self.go_in(
                        KernelId::FullKvCsUpdate,
                        &args,
                        (NKV, 1, 1),
                        128,
                        arenas.clone(),
                        0,
                    )?;
                } else {
                    self.go_history(
                        [KernelId::FullKvPrepare, KernelId::FullKvPreparePrefix],
                        &args,
                        (NKV, 1, 1),
                        128,
                        arenas.clone(),
                    )?;
                }
            }
            if tensor {
                self.tensor_attention(&args, arenas)
            } else {
                self.go_in(KernelId::FullAttnChunk, &args, queries, 128, arenas, 0)
            }
        }
    }

    fn swa_tensor_attention(
        &mut self,
        args: &SlidingAttentionArgs,
        arenas: Range<usize>,
    ) -> Result<()> {
        debug_assert_eq!(args.chunk.attn.cap as usize, EXT);
        #[cfg(feature = "rocm")]
        let (kernel, grid, block) = (
            KernelId::SwaAttnTensor,
            (((args.chunk.tokens as usize) * (NH / NKV)).div_ceil(128), NKV),
            256,
        );
        #[cfg(not(feature = "rocm"))]
        let (kernel, grid, block) = if cfg!(feature = "cuda")
            && swa_flash_enabled()
            && !self.cache.encoding().is_kv8()
        {
            (
                KernelId::SwaAttnFlash,
                (((args.chunk.tokens as usize) * (NH / NKV)).div_ceil(64), NKV),
                128,
            )
        } else {
            (
                KernelId::SwaAttnTensor,
                ((args.chunk.tokens as usize).div_ceil(TENSOR_QUERY_TILE), NH),
                128,
            )
        };
        self.go_in(
            kernel,
            args,
            (grid.0, grid.1, 1),
            block,
            arenas,
            0,
        )
    }

    fn tensor_attention(&mut self, args: &FullAttentionArgs, arenas: Range<usize>) -> Result<()> {
        #[cfg(feature = "rocm")]
        let (grid, block) = (
            (((args.tokens as usize) * (NH / NKV)).div_ceil(128), NKV),
            256,
        );
        #[cfg(not(feature = "rocm"))]
        let (grid, block) = (
            ((args.tokens as usize).div_ceil(TENSOR_QUERY_TILE), NH),
            128,
        );
        self.go_in(
            KernelId::FullAttnTensor,
            args,
            (grid.0, grid.1, 1),
            block,
            arenas,
            0,
        )
    }

    fn ffn_prep(
        &mut self,
        blocks: &[usize],
        mid: usize,
        use_ctl: bool,
        tokens: usize,
    ) -> Result<u32> {
        let ip = self.weight;
        let l = &self.model.layers[ip];
        let ar = self.ar;
        let mut st = live_states(blocks);
        st.push(mid);
        let norms = [l.ffn_norm as i32];
        let mut jf = self.mix_job(
            &st,
            l.ffn_res_query as i32,
            1,
            &[ar.fin],
            if use_ctl { &[] } else { &norms },
        );
        jf.tstride = self.act_rows(tokens).1;
        if use_ctl {
            jf.ncopy[0][0] = ar.cat[3] as i32;
        }
        #[cfg(feature = "cuda")]
        let pre = if use_ctl { ArrayVec::new() } else { self.mix_prequant(&mut jf, 1, tokens) };
        self.mix_rows(&[jf], tokens)?;
        #[cfg(feature = "cuda")]
        {
            self.prequant = pre;
        }
        if use_ctl {
            let lw = &self.model.loops[ip - LOOP_START];
            let jobs = [CtrlJob {
                u_off: ar.fin,
                m_off: ar.msg[3],
                d_off: lw.down[3],
                out_off: ar.ctrlg[3],
                gain_off: lw.gain[3],
                forget_off: lw.forget[3],
                res_out: ar.finc,
                ss_off: ar.ssp[3],
                norm_w: l.ffn_norm as i32,
                ctr: 11,
            }];
            if self.generation && self.prefill.is_fast() {
                debug_assert_eq!(tokens, 1);
                self.ctrl_apply(&jobs, 3, tokens)?;
            } else {
                self.ctrl(&jobs, 3, tokens)?;
            }
            Ok(ar.finc)
        } else {
            Ok(ar.fin)
        }
    }

    fn router_projection(&mut self, ip: usize, x_off: u32, tokens: usize) -> Result<()> {
        let seg = Self::seg_pb(
            self.model.layers[ip].router,
            NEXP as u32,
            E as u32,
            x_off,
            self.ar.rlog,
        );
        if self.prefill.is_fast() && tokens >= 2 {
            self.mv_q8_projection(&[seg], tokens)
        } else {
            self.mv_rows(&[seg], tokens)
        }
    }

    fn router_topk(&mut self, moe: &MoeArgs, tokens: usize) -> Result<()> {
        let topk = MoeArgs {
            logits_off: moe.logits_off,
            bias_off: moe.bias_off,
            sel_off: moe.sel_off,
            wscale: moe.wscale,
            ..Default::default()
        };
        // Separate dispatch: all workgroups' logits must be visible before selection.
        if tokens == 1 {
            self.go(KernelId::Topk, &topk, (1, 1, 1), 32)?;
        } else {
            let (arenas, arena_stride) = self.act_rows(tokens);
            let args = MoeBatchArgs {
                moe: topk,
                arena_stride,
                ..Default::default()
            };
            self.go_in(KernelId::TopkBatch, &args, (1, tokens, 1), 32, arenas, 0)?;
        }
        Ok(())
    }

    fn route(
        &mut self,
        visit: Visit,
        blocks: &[usize],
        mid: usize,
        x_off: u32,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> Result<(usize, MoeArgs)> {
        // `INK_EXPERT_TRACE_X=1`: the FFN input before its norm, read before the router runs.
        #[cfg(feature = "iq3")]
        let traced_x = if self.generation && crate::experts::trace::inputs_enabled() {
            let start = self.act_range().start + x_off as usize;
            let fused = self.prefill.is_fast() && x_off == self.ar.finc;
            Some((fused, self.device.stream.clone_dtoh(&self.device.act.slice(start..start + E))?))
        } else {
            None
        };
        let x_off = if self.generation && self.prefill.is_fast() && x_off == self.ar.finc {
            let l = &self.model.layers[visit.layer];
            let args = FfnRouterArgs {
                router: Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, self.ar.rlog),
                ss_off: self.ar.ssp[3],
                norm_w: l.ffn_norm,
                expert_x_off: self.ar.fin,
            };
            #[cfg(feature = "cuda")]
            if cuda_dp4a_enabled() {
                self.go(KernelId::FfnNormRouterDp4a, &args, (NEXP, 1, 1), 128)?;
            } else {
                self.go(KernelId::FfnNormRouter, &args, (NEXP / 8, 1, 1), 128)?;
            }
            #[cfg(not(feature = "cuda"))]
            self.go(KernelId::FfnNormRouter, &args, (NEXP / 8, 1, 1), 128)?;
            args.expert_x_off
        } else {
            self.router_projection(visit.layer, x_off, 1)?;
            x_off
        };
        let (out, ma) = self.route_args(visit, blocks, mid, x_off, va, pinned);
        self.router_topk(&ma, 1)?;
        // A cold decode visit ranks the next cold layer's experts from its own normed input,
        // so their copies can start while it computes. Its logits are free after its top-k.
        #[cfg(feature = "iq3")]
        if self.generation && self.recording.is_none() {
            if let Some(next) = self.device.expert_prefetch_target(visit.slot, visit.layer) {
                let l = &self.model.layers[next];
                let seg = Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, self.ar.rlog);
                self.mv_rows(&[seg], 1)?;
                let sel_off = self.ar.sel_log + PREDICTED_SEL;
                let topk = MoeArgs {
                    logits_off: self.ar.rlog,
                    bias_off: l.exp_bias,
                    sel_off,
                    wscale: self.model.wscale,
                    ..Default::default()
                };
                self.router_topk(&topk, 1)?;
                let at = self.act_range().start + sel_off as usize;
                self.device.experts_predicted(visit.layer, next, at);
            }
        }
        #[cfg(feature = "iq3")]
        if let Some((fused, x)) = traced_x {
            let sel = self.act_range().start + ma.sel_off as usize;
            let ids = self.device.stream.clone_dtoh(&self.device.act.slice(sel..sel + TOPK))?;
            let mut words = vec![
                crate::experts::trace::ROUTE_TAG,
                visit.slot as u32,
                visit.layer as u32,
                fused.into(),
            ];
            words.extend(ids.iter().map(|&id| id as u32));
            words.extend(x.iter().map(|v| v.to_bits()));
            crate::experts::trace::write(&words);
        }
        Ok((out, ma))
    }

    fn route_args(
        &mut self,
        Visit { layer: ip, slot }: Visit,
        blocks: &[usize],
        mid: usize,
        x_off: u32,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> (usize, MoeArgs) {
        let model = self.model;
        let l = &model.layers[ip];
        let ar = self.ar;
        let cs_slot = (slot * NCH * 3) as u32;
        let sel = ar.sel_log + ((self.visit - 1) * 16) as u32;
        let mut live = Live::default();
        live.keep(mid);
        for &vector in blocks.iter().chain(pinned) {
            live.keep(vector);
        }
        let out = va.alloc(live);
        let mut ma = MoeArgs {
            logits_off: ar.rlog,
            bias_off: l.exp_bias,
            sel_off: sel,
            x_off,
            norm_off: -1,
            ss_off: -1,
            eps: model.eps,
            act_off: ar.act,
            wscale: model.wscale,
            beta: model.situ.beta,
            lbeta: model.situ.linear_beta,
            out_off: Arena::vec(out),
            res_off: Arena::vec(mid) as i32,
            cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv,
            ..Default::default()
        };
        if let Some(experts) = l.experts.q4() {
            ma.gu_lo = experts.gu.off as u32;
            ma.gu_hi = (experts.gu.off >> 32) as u32;
            ma.gu_expert_bytes = experts.gu.expert_bytes as u32;
            ma.gu_row_bytes = experts.gu.row_bytes;
            ma.dn_lo = experts.dn.off as u32;
            ma.dn_hi = (experts.dn.off >> 32) as u32;
            ma.dn_expert_bytes = experts.dn.expert_bytes as u32;
            ma.dn_row_bytes = experts.dn.row_bytes;
            ma.dn_type = experts.dn.ty;
        }
        (out, ma)
    }

    fn experts(&mut self, _slot: usize, moe: &MoeArgs) -> Result<()> {
        #[cfg(feature = "iq3")]
        if self.model.uses_packed_iq() {
            return self.iq3_experts(_slot, Routed::Uniform(moe), 1, 1);
        }
        let route = self.act_range().start + moe.sel_off as usize;
        let q4_sensor = self.generation && self.device.moe_hook_active(self.weight, _slot, true);
        let act_off = self.act_range().start + moe.act_off as usize;
        if let Some(hot) = self.device.stage_experts(
            self.model,
            self.weight,
            route,
            self.reuse_experts,
            self.generation,
        )? {
            let args = super::abi::HotArgs { hot, moe: *moe };
            self.go(KernelId::MoeGuHot, &args, (FF / 4, TOPK, 1), 128)?;
            if q4_sensor {
                self.device.run_q4_moe_sensors_decode(
                    self.weight,
                    _slot,
                    route as u32,
                    act_off as u32,
                )?;
            }
            return self.go(KernelId::MoeDownHot, &args, (E / 4, 1, 1), 64);
        }
        self.go(KernelId::MoeGu, moe, (FF / 4, TOPK, 1), 128)?;
        if q4_sensor {
            self.device.run_q4_moe_sensors_decode(
                self.weight,
                _slot,
                route as u32,
                act_off as u32,
            )?;
        }
        self.go(KernelId::MoeDown, moe, (E / 4, 1, 1), 64)
    }

    fn grouped_experts(
        &mut self,
        _slot: usize,
        routed: Routed<'_>,
        count: usize,
        post_rows: usize,
    ) -> Result<()> {
        #[cfg(feature = "iq3")]
        if self.model.uses_packed_iq() {
            return self.iq3_experts(_slot, routed, count, post_rows);
        }
        debug_assert_eq!(post_rows, count);
        let stride = self.ar.stride;
        let mut args = MoeBatchArgs {
            moe: *routed.at(0),
            arena_base: (count as u32 - 1) * stride,
            arena_stride: stride,
            token_count: count as u32,
            // The attention combine was the last reader of this token-local scratch.
            sum_off: self.ar.part,
        };
        let arenas = 0..count * stride as usize;
        if self.prefill.is_fast() {
            let hot =
                self.device
                    .stage_expert_batch(self.model, self.weight, args, self.ar.logits)?;
            let integer = self.ms_strict_width.is_none()
                && self.device.q4_integer_gu(self.weight, args, hot)?;
            if let Some(hot) = hot {
                let hot = super::abi::HotArgs { hot, moe: args };
                if !integer {
                    self.go_in(
                        KernelId::MoeGuBatchHot,
                        &hot,
                        (FF / 4, TOPK, count),
                        128,
                        arenas.clone(),
                        0,
                    )?;
                }
                self.go_in(
                    KernelId::MoeDownBatchHot,
                    &hot,
                    (E / 4, 1, count),
                    64,
                    arenas,
                    0,
                )?;
                return self.post_expert_rows(&args);
            }
            if !integer {
                self.go_in(
                    KernelId::MoeGuBatch,
                    &args,
                    (FF / 4, TOPK, count),
                    128,
                    arenas.clone(),
                    0,
                )?;
            }
        } else {
            for arena in (0..count).rev() {
                let route = arena * stride as usize + args.moe.sel_off as usize;
                self.device
                    .stage_experts(self.model, self.weight, route, true, false)?;
            }
            self.go_in(
                KernelId::MoeGuBatch,
                &args,
                (FF / 4, TOPK, count),
                128,
                arenas.clone(),
                0,
            )?;
        }
        self.go_in(KernelId::MoeDownBatch, &args, (E / 4, 1, count), 64, arenas, 0)?;

        if self.prefill.is_fast() {
            return self.post_expert_rows(&args);
        }
        // Only the post-convolution touches the shared FFN history; advance it in token order.
        args.arena_base = 0;
        args.token_count = 1;
        for i in 0..count {
            self.arena_index = count - 1 - i;
            args.moe = *routed.at(i);
            self.go(KernelId::MoePostBatch, &args, (E / 128, 1, 1), 128)?;
        }
        Ok(())
    }

    #[cfg(feature = "iq3")]
    fn iq3_experts(
        &mut self,
        slot: usize,
        routed: Routed<'_>,
        count: usize,
        post_rows: usize,
    ) -> Result<()> {
        let experts = self.model.layers[self.weight]
            .experts
            .iq3()
            .expect("IQ3 dispatch requires IQ3 operands");
        let stride = self.ar.stride as usize;
        let first_arena = if count == 1 {
            self.arena_index
        } else {
            count - 1
        };
        let oldest = first_arena * stride;
        let first = *routed.at(0);
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let trial = self.patch_trial();
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let trial = false;
        // A grouped persona MoE down needs the unbundled post so its delta lands
        // on the reduced row before the post convolution reads it.
        let wsp_active = self.device.moe_hook_active(self.weight, slot, self.generation)
            || (trial && self.device.has_persona_moe(self.weight));
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let wsp_active = if trial && self.device.implants.trial_writers_active(self.weight, slot) {
            // A firing trial writer needs the unbundled post-MoE path so its staging
            // runs; sensor-only visits keep the established grouped post arithmetic.
            true
        } else {
            wsp_active
        };
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let verifier_prefix = self.verifier_prefix;
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let verifier_prefix = [0u32; 3];
        let bundle_multi = count >= 2
            && count <= 8
            && count == post_rows
            && self.prefill.is_fast()
            && self.device.uses_native_experts(self.generation, count)
            && {
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                {
                    !self.device.prefill_graph_active()
                }
                #[cfg(not(all(feature = "rocm", feature = "iq3")))]
                {
                    true
                }
            }
            && {
                #[cfg(any(feature = "rocm", all(test, all(feature = "cuda", feature = "iq3"))))]
                {
                    self.ms_rows.is_none()
                }
                #[cfg(not(any(feature = "rocm", all(test, all(feature = "cuda", feature = "iq3")))))]
                {
                    true
                }
            };
        let post = (!wsp_active
            && (controller::iq3_bundle(self.prefill, self.generation, count, true) || bundle_multi))
        .then_some((
            PostOffsets {
                history: first.cs_off,
                convw: first.convw_off,
                residual: oldest as u32 + first.res_off as u32,
                out: oldest as u32 + first.out_off,
            },
            verifier_prefix,
        ));
        // A group ends in arena zero; a singleton stays on its active row.
        debug_assert!((0..count)
            .all(|i| routed.at(i).x_off == first.x_off && routed.at(i).sel_off == first.sel_off));
        self.device.iq3_experts(
            self.model,
            self.weight,
            slot,
            experts,
            ExpertRows {
                x: oldest + first.x_off as usize,
                routes: oldest + first.sel_off as usize,
                y: oldest + self.ar.part as usize,
                stride: -(stride as i32),
                tokens: count,
                sibling_independent: self.ms_strict_width.is_some(),
            },
            post,
            self.generation,
            trial,
            post_rows,
        )?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if trial {
            self.device.stage_verify_sensors(
                self.weight, slot, oldest + first.sel_off as usize, -(stride as i32), count,
            )?;
        }
        if post.is_some() {
            return Ok(());
        }
        let mut args = MoeBatchArgs {
            moe: first,
            arena_base: if count > 1 && self.prefill.is_fast() {
                (post_rows as u32 - 1) * self.ar.stride
            } else {
                0
            },
            arena_stride: self.ar.stride,
            token_count: post_rows as u32,
            sum_off: self.ar.part,
        };
        #[cfg(any(feature = "rocm", all(test, all(feature = "cuda", feature = "iq3"))))]
        if self.ms_rows.is_some() {
            return self.post_expert_rows(&args);
        }
        if count > 1 && self.prefill.is_fast() {
            return self.post_expert_rows(&args);
        }
        args.token_count = 1;
        for index in 0..count {
            let moe = *routed.at(index);
            self.arena_index = first_arena - index;
            args.moe = moe;
            self.go(KernelId::MoePostBatch, &args, (E / 128, 1, 1), 128)?;
        }
        Ok(())
    }
    fn post_expert_rows(&mut self, args: &MoeBatchArgs) -> Result<()> {
        #[cfg(any(feature = "rocm", all(test, all(feature = "cuda", feature = "iq3"))))]
        if let Some(rows) = self.ms_rows {
            for (i, row) in rows.iter().enumerate() {
                self.arena_index = rows.len() - i - 1;
                let mut local = *args;
                local.arena_base = 0;
                local.token_count = 1;
                local.moe.cs_off += Self::ms_channel_cs(row.channel);
                self.go(KernelId::MoePostBatch, &local, (E / 128, 1, 1), 128)?;
            }
            return Ok(());
        }
        self.arena_index = 0;
        let arenas = self.act_rows(args.token_count as usize).0;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let no_prefix = self.verifier_prefix == [0; 3];
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let no_prefix = true;
        if self.prefill.is_fast() && args.token_count >= 16 && no_prefix {
            self.go_in(
                KernelId::MoePostPar,
                args,
                (E / 64, (args.token_count as usize).div_ceil(8), 1),
                64,
                arenas.clone(),
                0,
            )?;
            return self.go_in(KernelId::MoePostCs, args, (E / 64, 1, 1), 64, arenas, 0);
        }
        self.go_history(
            [KernelId::MoePostChunk, KernelId::MoePostChunkPrefix],
            args,
            (E / 32, 1, 1),
            32,
            arenas,
        )
    }
}

#[cfg(all(feature = "cuda", feature = "iq3"))]
#[repr(C)]
#[derive(Clone, Copy)]
struct VerifyIq4ArgmaxArgs {
    weight: [u32; 2],
    row_bytes: u32,
    nrows: u32,
    k: u32,
    input: u32,
    stride: u32,
    q8_off: u32,
    part_off: u32,
    width: u32,
}
#[cfg(all(feature = "cuda", feature = "iq3"))]
const _: () = assert!(std::mem::size_of::<VerifyIq4ArgmaxArgs>() == 40);
#[cfg(all(feature = "cuda", feature = "iq3"))]
unsafe impl Argument for VerifyIq4ArgmaxArgs {}

fn full_tau(model: &RuntimeModel, pos: usize) -> f32 {
    1.0 + model.log_alpha * (((pos + 1) as f32 / model.log_floor).max(1.0)).ln()
}

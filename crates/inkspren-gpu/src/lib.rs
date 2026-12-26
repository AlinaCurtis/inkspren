pub mod cache;
#[cfg(feature = "cartridge")]
pub mod cartridge;
pub mod chat;
mod device;
#[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
mod draft;
mod driver;
pub mod error;
#[cfg(feature = "iq3")]
mod experts;
pub mod implant;
mod model;
#[cfg(any(feature = "rocm", feature = "cuda"))]
mod multistream;
mod pin;
mod schedule;
#[cfg(feature = "serve")]
mod serve;

pub use error::{
    CacheError, CartridgeGpuError, DraftError, Error, GpuError, GpuErrorKind, ImplantGpuError,
    ModelError, MultistreamGpuError, Result, ScheduleError, ServeGpuError,
};
pub use inkspren_core::{GpuProfile as Profile, Kv4Selection, Scheduling};

#[cfg(all(feature = "serve", feature = "rocm", feature = "iq3"))]
pub use chat::fork as local_fork;
pub use implant::policy_head;

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub mod bench_api {
    use super::*;
    use std::time::{Duration, Instant};

    /// Owns one loaded ROCm `Engine` + `Tokenizer` for multi-sample Criterion benchmarks
    /// without reloading weights between iterations. Always drop one `BenchSession` before
    /// opening another on a 16 GiB GPU.
    pub struct BenchSession {
        engine: Engine,
        tk: Tokenizer,
    }

    impl BenchSession {
        pub fn open(options: &Opts) -> Result<Self> {
            let (engine, tk) = load_command_engine("run", options)?;
            Ok(Self { engine, tk })
        }

        pub fn close(self) -> Result<()> {
            reload::retire(self.engine)
        }

        pub fn encode_turn(&self, opts: &Opts, prompt: &str) -> Vec<u32> {
            let framed = inkspren_core::first_turn(opts, prompt);
            self.tk.encode(&framed, true)
        }

        pub fn prefill_timed(&mut self, tokens: &[u32]) -> inkspren_core::Result<Duration> {
            let mut session = fresh_session(&mut self.engine, self.tk.eos);
            session.reset()?;
            session.prepare(tokens.len())?;
            session.engine.device.stream.synchronize().map_err(GpuError::from)?;
            let started = Instant::now();
            let _ = session.prefill(tokens, true)?;
            session.engine.device.stream.synchronize().map_err(GpuError::from)?;
            Ok(started.elapsed())
        }

        pub fn decode_timed(
            &mut self,
            prompt: &[u32],
            max_tokens: usize,
            temp: f32,
            seed: u64,
        ) -> inkspren_core::Result<(usize, Duration)> {
            let softcap = self.engine.model.softcap;
            let mut session = fresh_session(&mut self.engine, self.tk.eos);
            session.reset()?;
            session.prepare(prompt.len() + max_tokens + 16)?;
            let first = session.prefill(prompt, temp <= 0.0)?;
            session.engine.device.stream.synchronize().map_err(GpuError::from)?;
            let mut sampler = Sampler::new(temp, 64, 0.95, softcap, seed);
            let started = Instant::now();
            let mut count = 0usize;
            session.generate(first, max_tokens, &mut sampler, |_| {
                count += 1;
                true
            })?;
            session.engine.device.stream.synchronize().map_err(GpuError::from)?;
            Ok((count, started.elapsed()))
        }
    }
}

pub fn available_vram_bytes() -> Option<u64> {
    driver::available_vram_bytes()
}

#[cfg(feature = "rocm")]
pub fn run_multistream(args: inkspren_core::MultistreamRun, options: &Opts) -> Result<()> {
    multistream::runner::run(args, options)
}

// Private sibling aliases so internal submodules keep short paths.
use cache::paged_attention;
#[cfg(feature = "serve")]
use cache::paged_prefix;
use chat::{local as local_chat, private as private_chat, reload, slots as local_slots};
#[cfg(feature = "serve")]
use chat::prompt_prefix;
#[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
use draft::{self as draft_runtime, native as native_draft};
#[cfg(all(feature = "rocm", feature = "iq3"))]
use experts::bridge as iq3_bridge;
#[cfg(feature = "iq3")]
use experts::{self as native_experts, dispatch as iq3_dispatch, routed_mmvq, spill as expert_spill};
use model::{abi, arena, embedding, kernel};
use model::kernel::KernelId;
#[cfg(all(feature = "rocm", feature = "iq3"))]
use schedule::prefill_graph;
use schedule::{decode_graph, prefill};
#[cfg(feature = "serve")]
use serve::concurrent_state;

use self::arena::Arena;
use self::cache::{Geometry, Layout};
use self::device::Device;
use self::model::{RuntimeModel, E, NCH, N_SLOT};
use self::prefill::PrefillPolicy;
use self::schedule::Step;
const MAX_SPLIT: usize = 256;
use inkspren_core::runtime::{self as cli_runtime, InferenceSession, Stats};
use inkspren_core::guidance::Guidance;
use inkspren_core::sampler::Sampler;
use inkspren_core::{softcap, Opts, Tokenizer};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::time::Instant;

const BASE_PREFILL_WIDTH: usize = 16;

// Keep positional device arithmetic, including short lookahead, inside signed 32-bit range.
const MAX_POSITION_ROWS: usize = i32::MAX as usize - 4096;

/// `INK_RESIDENT_NEEDS_WIDE=0`: take a fully resident KV4 prefill reservation whenever the pages
/// seem to fit, as before 2026-12-04, even if no wide arena fits beside it (B256 prefill).
fn resident_needs_wide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INK_RESIDENT_NEEDS_WIDE").map_or(true, |v| v != "0"))
}

/// `INK_EXPERT_ANNEX_MIB`: the most VRAM the expert annex may take in decode (`device::annex`);
/// 0 or `off` turns it off.
fn annex_limit() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let default = if cfg!(feature = "cuda") { 1024 } else { 0 };
        let mib = match std::env::var("INK_EXPERT_ANNEX_MIB") {
            Ok(value) if value.trim() == "off" => 0,
            Ok(value) => value.trim().parse().unwrap_or_else(|_| {
                eprintln!("[experts] INK_EXPERT_ANNEX_MIB={value:?} is no number; using {default}");
                default
            }),
            Err(_) => default,
        };
        mib << 20
    })
}

fn validate_context_cap(cap: Option<usize>) -> Result<Option<usize>> {
    if cap.is_some_and(|n| !(64..=MAX_POSITION_ROWS).contains(&n)) {
        return Err(ScheduleError::ContextCapOutOfRange {
            backend: driver::BACKEND_NAME,
            min: 64,
            max: MAX_POSITION_ROWS,
        }
        .into());
    }
    Ok(cap)
}

fn position_limit(cap: Option<usize>) -> usize {
    cap.unwrap_or(MAX_POSITION_ROWS)
}

#[cfg(test)]
#[test]
fn context_policy_does_not_use_advertised_training_context() {
    let unconfigured = validate_context_cap(None).unwrap();
    let cap = validate_context_cap(Some(65)).unwrap();
    let long_span = validate_context_cap(Some(1_099_999)).unwrap();
    assert_eq!(cap, Some(65));
    assert_eq!(long_span, Some(1_099_999));
    for tokens in [1_048_575, 1_048_576, 1_048_577, 1_099_999] {
        assert!(tokens <= position_limit(unconfigured));
    }
    assert!(position_limit(long_span) < 1_100_000);
    assert!(validate_context_cap(Some(63)).is_err());
    assert!(validate_context_cap(Some(usize::MAX)).is_err());
}

#[derive(Clone, Copy)]
enum SessionKind {
    Command,
    PrivateChat,
    Messages,
}

impl SessionKind {
    fn plan(self, context_cap: Option<usize>, profile: Profile) -> (Layout, PrefillPolicy) {
        let layout = Layout::select(context_cap, matches!(self, Self::PrivateChat));
        let reference_wide = matches!((self, layout), (Self::Command, Layout::Exact64k));
        (layout, prefill::resolve_profile(profile, reference_wide))
    }
}

struct Engine {
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    draft: Option<draft_runtime::DraftRuntime>,
    #[cfg(all(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"), feature = "serve"))]
    draft_source: Option<draft_runtime::DraftSource>,
    model: RuntimeModel,
    device: Device,
    arena: Arena,
    cache: Geometry,
    pager: Option<cache::pager::Pager>,
    pager_policy: PagerPolicy,
    context_cap: Option<usize>,
    prefill_width: usize,
    prefill: PrefillPolicy,
    /// Optional one-shot token ban for the next `Session::choose` (used by tool-aware answer forcing).
    #[cfg(feature = "serve")]
    next_ban: Option<u32>,
    /// The next decode step installs an expert annex (`device::annex`), if there is room.
    annex_due: bool,
    /// The row up to which the installed annex leaves room for the KV cache.
    annex_until: usize,
    /// VRAM lent by cold KV caches when the annex was sized last; `None` after a prefill.
    annex_lent: Option<usize>,
}

#[derive(Clone, Copy, Default)]
struct PagerPolicy {
    contiguous_cap: Option<usize>,
    page_device_cap: Option<usize>,
    contiguous_only: bool,
    v8_on_spill: bool,
    kv4: Option<Kv4Selection>,
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    auto_sparse: bool,
    #[cfg(all(test, any(feature = "rocm", feature = "cuda")))]
    migration_ram_cap: Option<u64>,
    #[cfg(all(test, any(feature = "rocm", feature = "cuda")))]
    migration_file_cap: Option<u64>,
}

/// An image projection that has not run yet: see [`ImageValues::deferred`].
pub(crate) type ProjectionJob =
    Box<dyn FnOnce() -> std::result::Result<Vec<f32>, smol_str::SmolStr> + Send>;

/// Projected image rows, `E` f32 per row, row-major. A projection can still be running on a
/// vision worker thread: the prompt is laid out from the image header alone, and prefill
/// waits for the values only when it reaches the image's first row.
pub(crate) struct ImageValues {
    rows: usize,
    values: std::sync::OnceLock<std::result::Result<std::sync::Arc<Vec<f32>>, smol_str::SmolStr>>,
    /// A deferred projection until [`Self::start`] or [`Self::wait`] takes it.
    job: std::sync::Mutex<Option<ProjectionJob>>,
}

impl ImageValues {
    /// Values already at hand.
    #[cfg(test)]
    pub(crate) fn ready(values: Vec<f32>) -> std::sync::Arc<Self> {
        assert!(values.len().is_multiple_of(E));
        let image = Self::pending(values.len() / E);
        image.fill(Ok(values));
        image
    }

    /// `rows` rows that a later [`Self::fill`] provides.
    pub(crate) fn pending(rows: usize) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            rows,
            values: std::sync::OnceLock::new(),
            job: std::sync::Mutex::new(None),
        })
    }

    /// `rows` rows that `job` projects once [`Self::start`] or [`Self::wait`] runs it. An image
    /// inside a restored prefix is never read, so its projection never runs.
    pub(crate) fn deferred(rows: usize, job: ProjectionJob) -> std::sync::Arc<Self> {
        let image = Self::pending(rows);
        *image.job.lock().unwrap() = Some(job);
        image
    }

    /// Run a deferred projection on a vision worker thread, unless it has started already.
    pub(crate) fn start(self: &std::sync::Arc<Self>) {
        let Some(job) = self.take_job() else {
            return;
        };
        let image = self.clone();
        let spawned = std::thread::Builder::new()
            .name("inkling-vision".into())
            .spawn(move || image.run(job));
        if let Err(error) = spawned {
            // The job went down with the closure: record why there are no values.
            self.fill(Err(smol_str::format_smolstr!("vision worker: {error}")));
        }
    }

    fn take_job(&self) -> Option<ProjectionJob> {
        self.job.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
    }

    fn run(&self, job: ProjectionJob) {
        // Prefill waits on these values: give it an error if the projection panics.
        let values = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job))
            .unwrap_or_else(|_| Err("vision worker stopped before projecting the image".into()));
        self.fill(values);
    }

    /// Provide the values, or why there are none. A second call is ignored.
    pub(crate) fn fill(&self, values: std::result::Result<Vec<f32>, smol_str::SmolStr>) {
        let values = values.and_then(|values| {
            if values.len() == self.rows * E {
                Ok(std::sync::Arc::new(values))
            } else {
                Err(smol_str::format_smolstr!(
                    "projector returned {} values for {} rows",
                    values.len(),
                    self.rows
                ))
            }
        });
        let _ = self.values.set(values);
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Whether a projection finished with an error, without waiting.
    pub(crate) fn failed(&self) -> bool {
        matches!(self.values.get(), Some(Err(_)))
    }

    /// The values, waiting for a projection that is still running. A deferred projection that
    /// nothing started (an image in a prefix that was not restored after all) runs here.
    pub(crate) fn wait(&self) -> std::result::Result<&std::sync::Arc<Vec<f32>>, &smol_str::SmolStr> {
        if let Some(job) = self.take_job() {
            self.run(job);
        }
        self.values.wait().as_ref()
    }
}

/// Prompt rows whose first-layer residual comes from a vision projector instead of the
/// token-embedding table. `start` is the absolute prompt index of the first row.
pub(crate) struct ImageRows {
    pub start: usize,
    values: std::sync::Arc<ImageValues>,
    uploaded: std::cell::OnceCell<(usize, driver::Buffer<f32>)>,
}

impl ImageRows {
    fn new(start: usize, values: std::sync::Arc<ImageValues>) -> Self {
        Self { start, values, uploaded: std::cell::OnceCell::new() }
    }

    fn bytes(&self) -> usize {
        self.values.rows * E * size_of::<f32>()
    }

    fn rows(&self) -> usize {
        self.values.rows
    }

    /// Start the projections of the images that have rows at or after `pos`, the first prompt
    /// position prefill computes; the images before it lie in a restored prefix.
    #[cfg(feature = "vision")]
    pub(crate) fn start_from(images: &[Self], pos: usize) {
        for image in images.iter().filter(|image| image.start + image.rows() > pos) {
            image.start_projection();
        }
    }

    /// Start this image's projection on a worker thread, unless it has started already.
    #[cfg(feature = "vision")]
    pub(crate) fn start_projection(&self) {
        self.values.start();
    }

    /// Whether any row of this entry falls in `start..stop`.
    fn covers(&self, start: usize, stop: usize) -> bool {
        self.start < stop && start < self.start + self.rows()
    }

    fn row(&self, pos: usize) -> Option<usize> {
        let row = pos.checked_sub(self.start)?;
        (row < self.rows()).then_some(row)
    }

    #[cfg(test)]
    fn at(&self, pos: usize) -> Option<&[f32]> {
        let at = self.row(pos)? * E;
        Some(&self.values.wait().unwrap()[at..at + E])
    }
}

#[cfg(test)]
mod media_rows {
    use super::{ImageRows, E};

    fn rows(start: usize, count: usize) -> ImageRows {
        let values = (0..count * E).map(|value| value as f32).collect();
        ImageRows::new(start, super::ImageValues::ready(values))
    }

    #[test]
    fn pending_rows_count_before_their_values_arrive() {
        let values = super::ImageValues::pending(2);
        let image = ImageRows::new(3, values.clone());
        assert_eq!((image.rows(), image.bytes()), (2, 2 * E * 4));
        let filler = std::thread::spawn(move || values.fill(Ok(vec![1.0; 2 * E])));
        assert_eq!(image.at(4).map(|row| row[0]), Some(1.0));
        filler.join().unwrap();
        let short = super::ImageValues::pending(2);
        short.fill(Ok(vec![0.0; E]));
        assert!(short.failed() && short.wait().is_err());
    }

    fn counted_job(
        runs: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
        rows: usize,
    ) -> super::ProjectionJob {
        let runs = runs.clone();
        Box::new(move || {
            runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(vec![2.0; rows * E])
        })
    }

    #[test]
    fn deferred_projections_run_once_and_only_when_needed() {
        use std::sync::{atomic::{AtomicUsize, Ordering}, Arc};
        let runs = Arc::new(AtomicUsize::new(0));
        // Never started or read (an image inside a restored prefix): never projected, and
        // dropping it frees the job (no cycle through the values).
        let skipped = super::ImageValues::deferred(1, counted_job(&runs, 1));
        let weak = Arc::downgrade(&skipped);
        drop(skipped);
        assert!(weak.upgrade().is_none());
        assert_eq!(runs.load(Ordering::SeqCst), 0);
        // Read without a start: projected in the reader's thread.
        let read = super::ImageValues::deferred(2, counted_job(&runs, 2));
        assert_eq!(read.wait().unwrap()[0], 2.0);
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        // Started on a worker, then read, then started again: projected once.
        let started = super::ImageValues::deferred(2, counted_job(&runs, 2));
        started.start();
        assert_eq!(started.wait().unwrap().len(), 2 * E);
        started.start();
        assert_eq!(runs.load(Ordering::SeqCst), 2);
        // A projection that fails or panics leaves an error, not a reader waiting forever.
        let wrong = super::ImageValues::deferred(2, counted_job(&runs, 1));
        wrong.start();
        assert!(wrong.wait().is_err() && wrong.failed());
        let panics = super::ImageValues::deferred(1, Box::new(|| panic!("projector bug")));
        assert!(panics.wait().is_err());
    }

    #[cfg(feature = "vision")]
    #[test]
    fn start_from_starts_only_images_past_the_restored_prefix() {
        use std::sync::{atomic::{AtomicUsize, Ordering}, Arc};
        let runs = Arc::new(AtomicUsize::new(0));
        let images: Vec<ImageRows> = [(10, 4), (20, 4), (30, 4)]
            .into_iter()
            .map(|(start, rows)| ImageRows::new(start, super::ImageValues::deferred(rows, counted_job(&runs, rows))))
            .collect();
        // Restored up to 22: the first image is inside the prefix, the second straddles it.
        ImageRows::start_from(&images, 22);
        for image in &images[1..] {
            image.values.wait().unwrap();
        }
        assert_eq!(runs.load(Ordering::SeqCst), 2);
        assert!(images[0].values.job.lock().unwrap().is_some());
    }

    #[test]
    fn addresses_rows_by_absolute_prompt_index() {
        let image = rows(5, 3);
        assert_eq!(image.at(5).map(|row| row[0]), Some(0.0));
        assert_eq!(image.at(6).map(|row| row[E - 1]), Some((2 * E - 1) as f32));
        assert_eq!(image.at(7).map(|row| row[1]), Some((2 * E + 1) as f32));
        assert!(image.at(4).is_none());
        assert!(image.at(8).is_none());
    }

    #[test]
    fn spans_only_the_prompt_rows_it_holds() {
        let image = rows(5, 3);
        assert!(image.covers(0, 8));
        assert!(image.covers(7, 9));
        assert!(!image.covers(0, 5));
        assert!(!image.covers(8, 12));
    }
}

impl Engine {
    #[cfg(test)]
    fn load(
        path: &str,
        max_ctx: usize,
        ordinal: usize,
        kind: SessionKind,
        guidance: Guidance,
    ) -> Result<Self> {
        Self::load_with_prefill(
            path,
            max_ctx,
            ordinal,
            kind,
            guidance,
            Profile::Reference,
            reload::Placement::Untracked,
        )
    }

    #[cfg(test)]
    fn load_with_prefill(
        path: &str,
        context_cap: impl Into<Option<usize>>,
        ordinal: usize,
        kind: SessionKind,
        guidance: Guidance,
        profile: Profile,
        placement: reload::Placement<'_>,
    ) -> Result<Self> {
        Self::load_encoded(
            path,
            context_cap,
            ordinal,
            kind,
            guidance,
            profile,
            placement,
            cache::Encoding::Fp16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_encoded(
        path: &str,
        context_cap: impl Into<Option<usize>>,
        ordinal: usize,
        kind: SessionKind,
        guidance: Guidance,
        profile: Profile,
        placement: reload::Placement<'_>,
        encoding: cache::Encoding,
    ) -> Result<Self> {
        let started = Instant::now();
        let context_cap = validate_context_cap(context_cap.into())?;
        let model = RuntimeModel::load_runtime(path)?;
        let (_, prefill) = kind.plan(context_cap, profile);
        let prefill_width = prefill.width();
        let arena = Arena::new(
            if prefill.is_fast() { 8 } else { MAX_SPLIT },
            model.output.rows as usize,
            prefill_width,
            guidance,
        );
        let cache = Geometry::new(&model, encoding);
        let device = Device::new(
            &model,
            ordinal,
            arena,
            N_SLOT * NCH * 3,
            cache.allocation(),
            cache.encoding(),
            cache.allocation().iter().sum::<usize>() * size_of::<u16>()
                + Self::pager_workspace(prefill_width, encoding),
            prefill,
            placement,
        )?;
        device.stream.synchronize()?;
        eprintln!(
            "[inkspren] {} load: {:.3} s",
            driver::BACKEND_NAME,
            started.elapsed().as_secs_f64()
        );
        Ok(Self {
            model,
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            draft: None,
            #[cfg(all(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"), feature = "serve"))]
            draft_source: None,
            device,
            arena,
            cache,
            pager: None,
            pager_policy: PagerPolicy::default(),
            context_cap,
            prefill_width,
            prefill,
            #[cfg(feature = "serve")]
            next_ban: None,
            annex_due: false,
            annex_until: 0,
            annex_lent: None,
        })
    }

    fn guidance(&self) -> Guidance {
        if self.arena.loopcd_reference.is_some() {
            Guidance::Hidden
        } else {
            Guidance::Off
        }
    }

    fn pager_workspace(width: usize, encoding: cache::Encoding) -> usize {
        // One pack buffer and a bounded pair of host-spill device stages.
        cache::pager::Pager::device_workspace_bytes(width, encoding)
    }

    fn position_limit(&self) -> usize {
        position_limit(self.context_cap)
    }

    fn check_position(&self, n: usize) -> Result<()> {
        if n > self.position_limit() {
            return Err(match self.context_cap {
                Some(cap) => ScheduleError::ContextFull { cap },
                None => ScheduleError::PositionLimitExceeded {
                    backend: driver::BACKEND_NAME,
                    max: MAX_POSITION_ROWS,
                },
            }
            .into());
        }
        Ok(())
    }

    fn reserve(&mut self, n: usize) -> Result<()> {
        self.check_position(n)?;
        if self.pager_policy.kv4.is_some() {
            return self.cache.reserve_swa(n, &mut self.device);
        }
        if self.pager.is_none() {
            let _ = self.cache.reserve_dense(
                n,
                self.position_limit(),
                &mut self.device,
                self.pager_policy.contiguous_cap,
                Self::pager_workspace(self.prefill_width, self.cache.encoding()),
                false,
            )?;
        }
        Ok(())
    }

    fn dense_covers(&self, end: usize) -> bool {
        let [swa, full] = self.cache.capacities_now();
        self.pager.is_none() && end <= full && end.min(self::model::EXT) <= swa
    }

    fn prepare_range(&mut self, start: usize, end: usize) -> Result<()> {
        self.check_position(end)?;
        if self.pager.is_none() && self.pager_policy.kv4.is_some() {
            assert_eq!(start, 0);
            self.pager = Some(self.start_pager(0)?);
        }
        if self.pager.is_some() {
            return self.cache.reserve_swa(end, &mut self.device);
        }
        #[allow(unused_mut)]
        let mut attempt_dense = true;
        #[cfg(all(test, any(feature = "rocm", feature = "cuda")))]
        if self.pager_policy.auto_sparse && self.pager_policy.contiguous_cap == Some(0) {
            attempt_dense = false;
        }
        if attempt_dense && self.cache.reserve_dense(
            end,
            self.position_limit(),
            &mut self.device,
            self.pager_policy.contiguous_cap,
            Self::pager_workspace(self.prefill_width, self.cache.encoding()),
            false,
        )? {
            return Ok(());
        }
        if self.pager_policy.contiguous_only {
            return Err(ScheduleError::ContiguousArmCannotGrow.into());
        }
        assert!(start <= self.cache.capacities_now()[1]);
        self.cache.reserve_swa(end, &mut self.device)?;
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        if self.pager_policy.auto_sparse && start >= cache::pager::wht::RECENT_ROWS {
            return self.migrate_sparse(start);
        }
        let mut pager = self.start_pager(start)?;
        if self.pager_policy.v8_on_spill {
            pager.enable_v8();
        }
        self.pager = Some(pager);
        Ok(())
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    fn migrate_sparse(&mut self, pos: usize) -> Result<()> {
        use cache::pager::wht::{far_pages, Mode, Pool, Selection, PAGE_ROWS, RECENT_ROWS};
        let started = Instant::now();
        self.device.stream.synchronize()?;
        self.device.release_hot_pairs()?;
        let encoding = self.cache.encoding();
        self.device.load_paged(encoding, false)?;
        self.device.load_wht()?;
        let full = |slot| self.cache.is_full(slot);
        let visits = (0..N_SLOT).filter(|&slot| full(slot));
        let overhead = cache::pager::Pager::base_workspace_bytes(self.prefill_width, encoding);
        self.device.check_required_kv(0, overhead)?;
        self.device.check_live_packed_growth(0, 0, overhead)?;
        let mut pager = cache::pager::Pager::new(&self.device, 0, self.position_limit(),
            self.prefill_width, encoding, full, self.pager_policy.page_device_cap)?;
        let mut pool = Pool::new(Mode::Kv4, self.position_limit(), visits.clone().count(),
                                 self.pager_policy.page_device_cap)?;
        #[cfg(test)]
        pool.restrict_backing(self.pager_policy.migration_ram_cap, self.pager_policy.migration_file_cap);
        pool.selection = Some(Selection::new(&self.device, Some(cache::pager::wht::kv4_top()),
                                             self.position_limit(), &[])?);
        let overhead = pager.allocated_workspace().0;
        pool.enable_recent(&self.device, overhead + pool.allocation())?;
        for slot in visits {
            let shape = self.cache.slot(slot);
            pool.import_until(&self.device, overhead, slot,
                              [shape.0 as usize, shape.1 as usize, shape.2 as usize], pos, encoding, true)?;
        }
        let first = far_pages(pos) * PAGE_ROWS;
        let recent_bytes = (0..N_SLOT).filter(|&slot| full(slot)).count()
            * RECENT_ROWS * encoding.row_words() * size_of::<u16>();
        self.device.check_live_packed_growth(
            overhead + pool.allocation(), pool.serving_backing_bytes(), recent_bytes,
        )?;
        let recent = self.cache.recent_candidate(&self.device, first, pos, RECENT_ROWS,
                                                 overhead + pool.allocation())?;
        self.device.stream.synchronize()?;
        // No source owners are retired until every imported page and the tail are ready.
        let [ram, file] = pool.backing_bytes();
        let recent_label = if encoding.is_kv8() { "KV8" } else { "FP16" };
        eprintln!("[inkspren] Full KV migrated at row {pos}: sparse before {first}, {recent_label} recent from {first}, {ram} RAM + {file} file B, {:.3} s", started.elapsed().as_secs_f64());
        log_kv4_v2();
        pager.wht = Some(pool);
        self.cache.install_recent(&mut self.device, recent, RECENT_ROWS);
        self.pager = Some(pager);
        Ok(())
    }

    fn start_pager(&mut self, start: usize) -> Result<cache::pager::Pager> {
        let encoding = self.cache.encoding();
        self.device.release_hot_pairs()?;
        self.device
            .load_paged(encoding, self.pager_policy.v8_on_spill)?;
        let pager = cache::pager::Pager::new(
            &self.device,
            start,
            self.position_limit(),
            self.prefill_width,
            encoding,
            |slot| self.cache.is_full(slot),
            self.pager_policy.page_device_cap,
        )?;
        if let Some(selection) = self.pager_policy.kv4 {
            assert_eq!(start, 0);
            use cache::pager::wht::{Mode, Pool, Selection};
            self.device.load_wht()?;
            let mut pager = pager;
            let mut pool = Pool::new(
                Mode::Kv4,
                self.position_limit(),
                (0..N_SLOT).filter(|&slot| self.cache.is_full(slot)).count(),
                self.pager_policy.page_device_cap,
            )?;
            if selection == Kv4Selection::Sparse {
                pool.selection = Some(Selection::new(
                    &self.device,
                    Some(cache::pager::wht::kv4_top()),
                    self.position_limit(),
                    &[],
                )?);
            }
            pager.wht = Some(pool);
            return Ok(pager);
        }
        eprintln!(
            "[inkspren] {} paging from logical row {start}, immutable dense stride {}",
            if encoding.is_kv8() { "KV8" } else { "FP16" },
            self.cache.capacities_now()[1]
        );
        Ok(pager)
    }

    fn reset_target(&mut self) -> Result<()> {
        // Retire every asynchronous page reader before dropping its allocation owner.
        #[cfg(feature = "serve")]
        {
            self.next_ban = None;
        }
        if self.pager.is_some() {
            self.device.stream.synchronize()?;
            self.pager = None;
        }
        self.device.reset_implants()?;
        self.device.reset()
    }

    fn reset(&mut self) -> Result<()> {
        self.reset_target()?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        self.reset_drafting()?;
        Ok(())
    }

    pub(crate) fn attach_patches(
        &mut self,
        cmd: &str,
        explicit: &[String],
        no_patch: bool,
        loop_break: u8,
        quiet: bool,
        // A policy circuit reads the tokenizer. Callers that already loaded one pass it;
        // `None` parses it only when such a circuit is actually active.
        tk: Option<&Tokenizer>,
    ) -> Result<()> {
        let effective_no_patch = no_patch || (loop_break == 0 && explicit.is_empty());
        let fp = inkspren_core::implant::ModelFingerprint::from_gguf(&self.model.g);
        let plan = inkspren_core::implant::PatchPlan::resolve_for_cli(cmd, explicit, effective_no_patch, &fp)
            .map_err(|detail| ImplantGpuError::PatchPlan {
                detail: detail.into(),
            })?;
        if !quiet {
            for (name, reason) in &plan.skipped {
                eprintln!("[implant] skipped {name:?} (incompatible): {reason}");
            }
            if !plan.is_empty() {
                eprintln!(
                    "[implant] active: {} (cache_key=0x{:016x})",
                    plan.summary(),
                    plan.cache_key()
                );
            }
        }
        // Attach compiled policy state-machine circuit if requested in the PatchPlan.
        let policy_path = plan.patches().find_map(|p| match p {
            inkspren_core::implant::PatchSpec::PolicyCircuit { path, .. } => Some(path.clone()),
            _ => None,
        });
        if let Some(path) = policy_path {
            let parsed;
            let tk = match tk {
                Some(tk) => tk,
                None => {
                    parsed = Tokenizer::load(&self.model.g);
                    &parsed
                }
            };
            let head = policy_head::Head::attach_from_json(
                &self.device.stream,
                &self.model,
                tk,
                &path,
            )?;
            self.device.policy_head = Some(head);
        }
        self.device.set_patch_plan(&self.model, plan)?;
        self.device.set_loop_break_strength(loop_break);
        Ok(())
    }

    #[cfg(feature = "serve")]
    fn release_idle_kv(&mut self) -> Result<()> {
        let started = Instant::now();
        self.device.stream.synchronize()?;
        let before = self.device.cache_headroom(0)?;
        let pager_bytes = self
            .pager
            .take()
            .map_or(0, |pager| pager.allocated_device_bytes());
        let dense_bytes = self.cache.release_dense(&mut self.device)?;
        // Dense resize can retire asynchronous allocations; measure only after
        // the stream has processed the frees. A pool may still reserve memory.
        self.device.stream.synchronize()?;
        let after = self.device.cache_headroom(0)?;
        eprintln!("[inkspren] Messages idle KV: retired_dense_bytes={dense_bytes} retired_pager_bytes={pager_bytes} hip_free_before={} hip_free_after={} pci_free_before={} pci_free_after={} elapsed_ms={:.3}",
            before.hip_free, after.hip_free, before.pci_free, after.pci_free,
            started.elapsed().as_secs_f64() * 1000.);
        Ok(())
    }

    fn set_tokens(&mut self, pos: usize, tokens: &[u32]) -> Result<()> {
        if let Some(&id) = tokens
            .iter()
            .find(|&&token| token as usize >= self.model.n_vocab)
        {
            return Err(ScheduleError::TokenOutOfVocab {
                id,
                vocab: self.model.n_vocab,
            }
            .into());
        }
        let end = pos
            .checked_add(tokens.len())
            .ok_or(ScheduleError::PositionOverflow)?;
        self.reserve_token_tape(end)?;
        // The sampled decode path feeds exactly one id at a time.
        let [token] = tokens else {
            let signed: Vec<_> = tokens.iter().map(|&token| token as i32).collect();
            return self
                .device
                .stream
                .memcpy_htod(&signed, &mut self.device.toks.slice_mut(pos..end))
                .map_err(Into::into);
        };
        self.device
            .stream
            .memcpy_htod(&[*token as i32], &mut self.device.toks.slice_mut(pos..pos + 1))?;
        Ok(())
    }

    fn reserve_token_tape(&mut self, occupied: usize) -> Result<()> {
        self.check_position(occupied)?;
        self.device
            .reserve_tokens(occupied + 1, self.position_limit() + 1)
    }

    #[allow(dead_code)]
    fn step(&mut self, pos: usize, token: u32, logits: bool, argmax: bool) -> Result<()> {
        self.step_inner(pos, token, logits, argmax, false)
    }

    fn step_inner(
        &mut self,
        pos: usize,
        token: u32,
        logits: bool,
        argmax: bool,
        generation: bool,
    ) -> Result<()> {
        self.step_with_taps(pos, token, logits, argmax, generation, false)
    }

    fn step_with_taps(
        &mut self,
        pos: usize,
        token: u32,
        logits: bool,
        argmax: bool,
        generation: bool,
        _tap: bool,
    ) -> Result<()> {
        let end = pos.checked_add(1).ok_or(ScheduleError::PositionOverflow)?;
        self.reserve_token_tape(end)?;
        self.prepare_range(pos, end)?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let tapped = _tap && self.device.draft_capacity().is_some();
        let arena = self
            .device
            .prefill_geometry(self.arena, self.prefill_width)
            .0;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let _tap = _tap && self.device.draft_capacity().is_some();
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            &self.cache,
            arena,
            self.prefill,
        );
        step.use_pager(self.pager.as_mut());
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if tapped {
            step.enable_draft_taps(1);
        }
        step.decode(pos, token, logits, argmax, generation)
    }

    /// Greedy choice after the forward at `pos`: one wait for the id and the expert receipt.
    fn next_token(&mut self, pos: usize) -> Result<u32> {
        let device::Selected::Token(token) = self.device.select(device::SelectionInput::Token(pos))? else {
            unreachable!()
        };
        Ok(token)
    }

    /// Sampled choice: the valid logits row lands in the device's pinned area and is
    /// scanned there, so no owned copy is made per token.
    fn sample(&mut self, sampler: &mut Sampler) -> Result<u32> {
        self.sample_at(sampler, self.arena.logits)
    }

    fn sample_at(&mut self, sampler: &mut Sampler, offset: u32) -> Result<u32> {
        if sampler.temp > 0.0 {
            let input = device::SelectionInput::SampleCands {
                offset,
                count: self.model.n_vocab,
                softcap: sampler.softcap,
                temp: sampler.temp,
            };
            let device::Selected::SampleCands(cands) = self.device.select(input)? else {
                unreachable!()
            };
            if let Some(tok) = sampler.sample_candidates(cands) {
                return Ok(tok);
            }
        }
        let input = device::SelectionInput::Logits { offset, count: self.model.n_vocab };
        let device::Selected::Logits(logits) = self.device.select(input)? else {
            unreachable!()
        };
        Ok(sampler.sample(logits))
    }

    fn sample_excluding(&mut self, sampler: &mut Sampler, banned: u32) -> Result<u32> {
        let input = device::SelectionInput::Logits {
            offset: self.arena.logits,
            count: self.model.n_vocab,
        };
        let device::Selected::Logits(logits) = self.device.select(input)? else {
            unreachable!()
        };
        Ok(sampler.sample_excluding(logits, banned))
    }

    /// Owned logits for tests and witnesses; the sampled hot path reads the pinned row.
    #[cfg(any(test, feature = "cartridge"))]
    fn logits(&self) -> Result<Vec<f32>> {
        self.device.read_logits(self.arena, self.model.n_vocab)
    }

    #[cfg(feature = "serve")]
    pub(crate) fn uses_wht_pager(&self) -> bool {
        self.pager_policy.kv4.is_some() || self.pager.as_ref().is_some_and(|p| p.wht.is_some())
    }

    /// VRAM a restore leaves free for the next prefill (lever 26 fix (c)). Before a long prefill
    /// (`new` >= 4096 rows) all far pages go to host, as a fresh prefill would have spilled them
    /// by then; otherwise the arena of the pinned width, or of the width `new` rows can use (up
    /// to 1024), at one split.
    pub(crate) fn restore_arena_bytes(&self, new: usize) -> usize {
        let unit = prefill::ATTENTION_PREFILL_WIDTH;
        let pinned = pin::prefill_width().ok().flatten();
        if pinned.is_none() && new >= 4096 {
            return usize::MAX;
        }
        let width = pinned.unwrap_or_else(|| new.div_ceil(unit).clamp(1, 1024 / unit) * unit);
        let arena = Arena::new(1, self.model.output.rows as usize, width, self.guidance());
        Device::wide_prefill_bytes(
            arena,
            width,
            self.model.tok_embd.row_bytes as usize,
            self.model.uses_packed_iq(),
            self.device.q4_integer_prefill(),
        )
    }

    /// Fills spare VRAM with expert cache slots for decode from row `pos`.
    fn renew_annex(&mut self, pos: usize) -> Result<()> {
        // Rows to leave room for. The annex is sized again when decode has written them.
        const ROWS: usize = cache::pager::wht::ANNEX_ROWS;
        self.annex_due = false;
        self.device.release_annex()?;
        let limit = annex_limit();
        self.annex_until = pos + ROWS;
        self.annex_lent = Some(self.device.lent_bytes());
        // Draft steps don't ask for a renewal, so with a drafter nothing is lent.
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        {
            self.device.lends = self.draft.is_none();
        }
        if self.pager.is_some() && limit != 0 {
            // After a prompt under `EXT` rows the next step grows the sliding rings. That comes
            // first (as in `prepare_range`), or the annex takes their room.
            self.cache.reserve_swa(pos + 1, &mut self.device)?;
        }
        let end = (pos + ROWS).min(self.position_limit());
        let Some(pager) = self.pager.as_mut().filter(|_| limit != 0 && end > pos) else {
            return Ok(());
        };
        let overhead = pager.allocated_workspace().0;
        let Some(pool) = pager.wht.as_mut() else {
            return Ok(());
        };
        let slots = (0..N_SLOT).filter(|&slot| self.cache.is_full(slot));
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        let keep = pool.lent_spare(&self.device, slots.clone(), end)?;
        #[cfg(not(any(feature = "rocm", feature = "cuda")))]
        let keep = None;
        let spare = match (pool.decode_spare(&self.device, overhead, slots, end)?, keep) {
            (Some(spare), _) => spare,
            // Spilled: only the loan is spare, and only as much as nobody else has taken.
            (None, Some(keep)) => self.device.lent_unused()?.saturating_sub(keep),
            (None, None) => 0,
        };
        self.annex_until = end;
        self.annex_lent = Some(self.device.lent_bytes());
        if spare != 0 {
            self.device.install_annex(spare.min(limit), pos)?;
        }
        Ok(())
    }

    /// Whether another program has taken VRAM that KV needs while the annex holds some. Only asked
    /// where the step at row `pos` allocates KV pages: the driver query is slow for every token.
    fn annex_squeezed(&self, pos: usize) -> Result<bool> {
        // An annex leaves `LIVE_HEADROOM` (192 MiB) free after everything decode allocates until
        // its next renewal, so less than this means that somebody else took it.
        const LOW: usize = 128 << 20;
        if !pos.is_multiple_of(cache::pager::wht::PAGE_ROWS) || self.device.annex_bytes() == 0 {
            return Ok(false);
        }
        Ok(self.device.unused_vram()? < LOW)
    }

    /// Prefill needs the annex's VRAM; the next decode step installs a new one.
    fn yield_annex(&mut self) -> Result<()> {
        if self.annex_lent.take().is_some() || self.device.annex_bytes() != 0 {
            self.annex_due = true;
            self.device.release_annex()?;
        }
        Ok(())
    }

    /// No annex and no new loans while several requests are active. The next turn or the next
    /// step alone (`quantum::decode`) starts them again.
    #[cfg(feature = "serve")]
    fn stop_annex(&mut self) -> Result<()> {
        self.yield_annex()?;
        self.annex_due = false;
        self.device.lends = false;
        Ok(())
    }

    fn try_wide_prefill(&mut self, end: usize, new_ids: usize, _text_only: bool) -> Result<bool> {
        self.yield_annex()?;
        let iq3 = self.model.uses_packed_iq();
        if !prefill::wide_prefill_eligible(self.prefill, new_ids)
            || (iq3 && !self.device.supports_wide_iq3())
        {
            return Ok(false);
        }
        let wht_active =
            self.pager_policy.kv4.is_some() || self.pager.as_ref().is_some_and(|p| p.wht.is_some());
        let row_bytes = self.model.tok_embd.row_bytes as usize;
        let vocab_pad = self.model.output.rows as usize;
        let guidance = self.guidance();
        let pure_kv4 = cfg!(any(feature = "rocm", feature = "cuda"))
            && self.pager_policy.kv4.is_some()
            && !self
                .pager
                .as_ref()
                .is_some_and(|p| p.wht.as_ref().is_some_and(|w| w.recent.is_some()));
        // On ROCm, pure KV4 always uses 1 split. On CUDA, `max_split = 1` changes SwaAttnChunk's
        // split reduction whenever SWA runs the non-flash path (notably prompts under `EXT` rows
        // in serve mode where SWA cap < EXT). Keep 8 splits whenever it fits the same width so
        // identical setups remain bit-identical, and drop to 1 split when it unlocks a wider width
        // (or rescues a fragmented allocation) for prompts at or above `EXT` rows.
        let cuda_can_slim = cfg!(feature = "cuda")
            && pure_kv4
            && end >= self::model::EXT
            && !self.cache.encoding().is_kv8();
        let split_policy = match (pure_kv4, std::env::var("INK_WIDE_SPLITS").ok().as_deref()) {
            (_, Some("8")) => WideSplitPolicy::Always8,
            (true, Some("1")) => WideSplitPolicy::Always1,
            (true, _) if cfg!(feature = "rocm") => WideSplitPolicy::Always1,
            (true, _) if cuda_can_slim => WideSplitPolicy::SlimWhenNeeded,
            _ => WideSplitPolicy::Always8,
        };
        let arena = |splits, width| Arena::new(splits, vocab_pad, width, guidance);
        let start = end - new_ids;
        // A pinned width replaces the planner's choice, capped only by the prompt's length.
        let pinned = match pin::prefill_width()? {
            Some(0) => return Ok(false),
            Some(width) => {
                let rows = new_ids.min(if iq3 { prefill::MAX_IQ3_WIDE } else { 4096 });
                let unit = prefill::ATTENTION_PREFILL_WIDTH;
                Some(width.min(rows.div_ceil(unit) * unit))
            }
            None => None,
        };
        // Narrowest arena the plan must leave room for: the pinned one when pinned.
        let first_width = pinned.unwrap_or(prefill::MIN_WIDE);
        let q4_integer = self.device.q4_integer_prefill();
        let need_for = |splits, width| {
            Device::wide_prefill_bytes(arena(splits, width), width, row_bytes, iq3, q4_integer)
        };
        let min_wide_bytes = need_for(split_policy.min_splits(), first_width);
        static NARROW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let base_width = self.prefill_width;
        let narrow = |why: &str| {
            if let Some(width) = pinned {
                pin::not_held(&NARROW, || {
                    format!("{}: width {width} at row {} prefills at {base_width} ({why})",
                        pin::PREFILL_WIDTH, start)
                });
            }
        };
        let (pager_bytes, wht_plan) = if wht_active {
            let Some((bytes, reserve, half_cap)) =
                self.prepare_wht_prefill(start, end, min_wide_bytes)?
            else {
                narrow("a KV4 trial is open");
                return Ok(false);
            };
            (bytes, Some((reserve, half_cap)))
        } else if self.dense_covers(end) {
            (0, None)
        } else {
            narrow("the KV no longer fits the dense cache");
            return Ok(false);
        };
        let headroom = |device: &Device| -> Result<cache::Headroom> {
            match wht_plan {
                Some((reserve, _)) => device.physical_headroom(reserve),
                None => device.pager_headroom(pager_bytes, 0),
            }
        };
        // A spilling KV4 prompt keeps half the free VRAM for KV pages. On an 8 GiB card that
        // half cannot hold even the narrowest wide arena, so the whole prompt fell back to
        // B256. Take the full spare instead: the reserve already holds KV metadata growth,
        // cold staging and cache, and a 128-page working window, and later pages spill anyway.
        let cap_spare = |avail: usize| -> usize {
            match wht_plan {
                Some((_, true)) if avail / 2 >= min_wide_bytes => avail / 2,
                _ => avail,
            }
        };
        let mut live = headroom(&self.device)?;
        let new_ids = if iq3 {
            new_ids.min(prefill::MAX_IQ3_WIDE)
        } else {
            new_ids
        };
        let widths_for = |splits: usize, spare: usize| -> Vec<usize> {
            match pinned {
                // Pinned: the whole spare may hold the arena, and only that width is tried.
                Some(width) => vec![width],
                None => prefill::transient_widths(new_ids, cap_spare(spare), |w| need_for(splits, w))
                    .collect(),
            }
        };
        let plan_for = |spare: usize| -> (usize, Vec<usize>) {
            let splits = match split_policy {
                WideSplitPolicy::Always8 => 8,
                WideSplitPolicy::Always1 => 1,
                WideSplitPolicy::SlimWhenNeeded => choose_wide_splits(
                    pinned,
                    spare,
                    widths_for(8, spare).first().copied(),
                    widths_for(1, spare).first().copied(),
                    |w| need_for(8, w),
                ),
            };
            (splits, widths_for(splits, spare))
        };
        let reclaim = self.device.hot_pair_bytes();
        let pinned_short = |spare: usize| {
            let (splits, _) = plan_for(spare);
            pinned.is_some_and(|width| need_for(splits, width) > spare)
        };
        if reclaim != 0
            && (plan_for(live.available()).1.first()
                != plan_for(live.with_reclaim(reclaim).available()).1.first()
                || pinned_short(live.available()))
        {
            self.device.release_hot_pairs()?;
            live = headroom(&self.device)?;
        }
        let (wide_splits, candidate_widths) = plan_for(live.available());
        let need = |width| need_for(wide_splits, width);
        if std::env::var_os("INKSPREN_TRACE_PREFILL").is_some() {
            let mib = |bytes: usize| bytes as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[prefill] wide end={end} new={new_ids} kv={} reserve={:.0}MiB available={:.0}MiB spare={:.0}MiB \
                 need(512)={:.0}MiB need(1024)={:.0}MiB widths={:?}{} splits={wide_splits}",
                match wht_plan { None => "dense", Some((_, false)) => "kv4-resident", Some((_, true)) => "kv4-spilling" },
                mib(wht_plan.map_or(0, |(reserve, _)| reserve)),
                mib(live.available()),
                mib(cap_spare(live.available())),
                mib(need(512)),
                mib(need(1024)),
                candidate_widths,
                if pinned.is_some() { " pinned" } else { "" },
            );
        }
        if let Some(width) = pinned.filter(|&width| need(width) > live.available()) {
            return Err(self.width_not_held(width, start, need(width), live.available()));
        }
        for width in candidate_widths {
            let mut allocated = self
                .device
                .try_wide_prefill(arena(wide_splits, width), width, row_bytes)?;
            if !allocated
                && wide_splits == 8
                && matches!(split_policy, WideSplitPolicy::SlimWhenNeeded)
            {
                allocated = self
                    .device
                    .try_wide_prefill(arena(1, width), width, row_bytes)?;
            }
            if allocated {
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                if _text_only && self.pager.is_none() {
                    if let Err(error) = self.device.start_prefill_graphs(new_ids, pager_bytes, self.cache.encoding()) {
                        driver::before_cleanup(&error);
                        self.device.finish_wide_prefill(self.arena, false)?;
                        return Err(error);
                    }
                }
                return Ok(true);
            }
            if self.device.hot_pair_bytes() != 0 {
                // An actual allocation failure can reveal pressure not captured in the estimate.
                self.device.release_hot_pairs()?;
                return self.try_wide_prefill(end, new_ids, _text_only);
            }
            if pinned.is_some() {
                let free = headroom(&self.device)?.available();
                return Err(self.width_not_held(width, start, need(width), free));
            }
        }
        Ok(false)
    }

    fn width_not_held(&self, width: usize, row: usize, need: usize, free: usize) -> GpuError {
        let mib = |bytes: usize| bytes as f64 / 1048576.0;
        ScheduleError::PinNotHeld {
            detail: smol_str::format_smolstr!(
                "{}: the width-{width} arena at row {row} needs {:.0} MiB, {:.0} MiB is free; \
                 pin a narrower width, fewer {} or more {}",
                pin::PREFILL_WIDTH, mib(need), mib(free), pin::KV4_GPU_PAGES, pin::COLD_BANKS,
            ),
        }
        .into()
    }

    /// Returns `(pager_bytes, extra_physical_reserve, cap_wide_to_half_free)` for WHT wide prefill.
    /// `min_wide_bytes` is the narrowest wide arena: a fully resident reservation is taken only
    /// when that arena still fits beside it; otherwise the prompt prefills wide and spills.
    fn prepare_wht_prefill(
        &mut self,
        start: usize,
        end: usize,
        min_wide_bytes: usize,
    ) -> Result<Option<(usize, usize, bool)>> {
        self.prepare_range(start, end)?;
        self.reserve_token_tape(end)?;
        let next = (end + 1).min(self.position_limit());
        let pager = self.pager.as_mut().unwrap();
        let overhead = pager.allocated_workspace().0;
        let pool = pager.wht.as_mut().unwrap();
        let slots = (0..N_SLOT).filter(|&slot| self.cache.is_full(slot));
        let scratch = if resident_needs_wide() { Some(min_wide_bytes) } else { None };
        if pool.recent.is_none()
            && pool.can_reserve_prefill(&self.device, overhead, slots.clone(), end, next, scratch)?
        {
            // Admit pages, tables, summaries and the anticipated decode workspace
            // before optional prefill scratch competes for the remaining VRAM.
            let mut all_reserved = true;
            for slot in slots.clone() {
                if !pool.reserve_prefill(&self.device, overhead, slot, end)? {
                    all_reserved = false;
                    break;
                }
            }
            if all_reserved {
                if next > end {
                    pool.reserve_decode_partial(&self.device, overhead, next)?;
                }
                self.device.stream.synchronize()?;
                return Ok(Some((pager.allocated_device_bytes(), 0, false)));
            }
        }
        // Spilling KV4 prefill: allow wide activation scratch as long as physical VRAM
        // retains room for KV metadata growth, cold staging/cache, and any remaining KV cap.
        let Some(mut kv_reserve) = pool.spilling_prefill_reserve_bytes(slots, end, next)? else {
            return Ok(None);
        };
        let pager_bytes = pager.allocated_device_bytes();
        let remaining = self.device.remaining_device_budget(pager_bytes);
        let pool = pager.wht.as_mut().unwrap();
        if remaining.is_none() && pool.cold.can_lower_cache_reserve() {
            if let Some((tier, cand_reserve)) = choose_prefill_cache_tier(
                pool.cold.cache_reserve_pages(),
                pool.mode.page_bytes(),
                kv_reserve,
                min_wide_bytes,
                |reserve| Ok(self.device.physical_headroom(reserve)?.available()),
            )? {
                pool.cold.set_cache_reserve(tier);
                kv_reserve = cand_reserve;
                eprintln!(
                    "[prefill] lowered initial cold-cache tier to {tier} pages ({:.1} MiB) to fit wide prefill",
                    (tier * pool.mode.page_bytes()) as f64 / (1024.0 * 1024.0)
                );
            }
        }
        let (extra_reserve, cap_half) = match remaining {
            Some(rem) => (rem.max(kv_reserve), false),
            None => (kv_reserve, true),
        };
        Ok(Some((pager_bytes, extra_reserve, cap_half)))
    }

    fn prefill_with_lease(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
    ) -> Result<bool> {
        if cancelled.is_some_and(|check| check()) {
            return Ok(false);
        }
        if !self.try_wide_prefill(pos + tokens.len(), tokens.len(), true)? {
            return self.prefill_range(pos, tokens, emit_last, cancelled, None);
        }
        let result = self.prefill_range(pos, tokens, emit_last, cancelled, None);
        if let Err(error) = &result {
            driver::before_cleanup(&error);
        }
        let cleanup = self
            .device
            .finish_wide_prefill(self.arena, emit_last && matches!(result, Ok(true)));
        let completed = result?;
        cleanup?;
        Ok(completed && !cancelled.is_some_and(|check| check()))
    }

    fn prefill_range(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
        readout: Option<LogitReadout<'_>>,
    ) -> Result<bool> {
        self.prefill_range_media(pos, tokens, emit_last, cancelled, readout, &[])
    }

    /// Prefill with the first-layer residual of the image rows a vision projector supplied;
    /// `prefill_range` is this call without any. Text rows embed exactly as before. A chunk
    /// holding an image row skips the single-token shortcut, so its residual lands after the
    /// embedding stage and before layer 0, in place of the placeholder id's lookup. Rows are
    /// absolute prompt indices, so a chunked caller can pass the whole prompt's set: whatever
    /// falls outside this call's span waits for the call that covers it. Wide-scratch
    /// admission stays with the caller, exactly as it does around `prefill_range`.
    fn prefill_range_media(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
        readout: Option<LogitReadout<'_>>,
        images: &[ImageRows],
    ) -> Result<bool> {
        // `ImageValues` holds whole rows by construction (`fill` refuses anything else).
        self.prefill_span(pos, tokens, emit_last, cancelled, readout, images)
    }

    fn prefill_span(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
        mut readout: Option<LogitReadout<'_>>,
        images: &[ImageRows],
    ) -> Result<bool> {
        self.yield_annex()?;
        let end = pos
            .checked_add(tokens.len())
            .ok_or(ScheduleError::PositionOverflow)?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        self.device.check_draft_frontier(pos)?;
        self.set_tokens(pos, tokens)?;
        let (arena, width) = self.device.prefill_geometry(self.arena, self.prefill_width);
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let tap_capacity = self.device.draft_capacity();
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let step_width = tap_capacity.map_or(width, |cap| width.min(cap));
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let step_width = width;
        let checkpoint = cancelled
            .filter(|_| width > self.prefill_width)
            .map(|check| check as &dyn Fn() -> bool);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let mut cursor = pos;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let cursor = pos;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        match self.try_prefill_wavefront(
            pos,
            tokens,
            arena,
            step_width,
            emit_last,
            readout.is_some(),
            images,
            checkpoint,
        ) {
            Err(error) if error.is_cancelled() => return Ok(false),
            Err(error) => return Err(error),
            Ok(Some(consumed)) => {
                cursor += consumed;
                if cursor == end {
                    return Ok(true);
                }
            }
            Ok(None) => {}
        }
        for start in (cursor..end).step_by(step_width) {
            if cancelled.is_some_and(|check| check()) {
                return Ok(false);
            }
            let stop = (start + step_width).min(end);
            let emit = emit_last && stop == end;
            let ids = &tokens[start - pos..stop - pos];
            // A media row's residual replaces the embedding stage's write, so its chunk
            // runs the ordinary multi-row path where that write can be placed.
            let media = images.iter().any(|rows| rows.covers(start, stop));
            let single = match ids {
                [id] if !media => Some(*id),
                _ => None,
            };
            if let Some(id) = single {
                let readout = readout.as_mut().filter(|r| start >= r.first);
                #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
                self.step_with_taps(start, id, emit || readout.is_some(), emit, false, tap_capacity.is_some())?;
                #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
                self.step(start, id, emit || readout.is_some(), emit)?;
                if let Some(readout) = readout {
                    readout.read(&self.device, arena, start)?;
                }
            } else {
                self.prepare_range(start, stop)?;
                #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
                let tapped = self.device.draft_capacity().is_some();
                let mut step = Step::new(
                    &self.model,
                    &mut self.device,
                    &self.cache,
                    arena,
                    self.prefill,
                );
                step.use_pager(self.pager.as_mut());
                #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
                if tapped {
                    step.enable_draft_taps(ids.len());
                }
                match step.prefill_chunk(start, ids, emit, readout.as_mut(), checkpoint, images) {
                    Err(error) if error.is_cancelled() => return Ok(false),
                    result => result?,
                }
            }
            // Narrow paths with no interior fences drain each intermediate chunk.
            // The final chunk is drained by the host readback.
            if cancelled.is_some() && checkpoint.is_none() && !emit {
                self.device.stream.synchronize()?;
            }
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            if self.device.draft_capacity().is_some() {
                if cancelled.is_some_and(|check| check()) {
                    return Ok(false);
                }
                self.device.publish_draft(start, ids)?;
            }
        }
        Ok(true)
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    #[allow(clippy::too_many_arguments)]
    fn try_prefill_wavefront(
        &mut self,
        pos: usize,
        tokens: &[u32],
        arena: Arena,
        step_width: usize,
        emit_last: bool,
        has_readout: bool,
        images: &[ImageRows],
        checkpoint: Option<&dyn Fn() -> bool>,
    ) -> Result<Option<usize>> {
        // When the wide arena already holds >= 2048 tokens sequentially, or holds the
        // entire prompt in one sequential chunk, sequential reads all 48 layers at full
        // width (beating wf_chunk = width/3 on prelude/coda). Wavefront activates via
        // INK_WAVEFRONT=1 or when sequential must split across chunks with step_width < 2048.
        let wf_env = std::env::var_os("INK_WAVEFRONT");
        if wf_env.as_deref() == Some(std::ffi::OsStr::new("0")) {
            return Ok(None);
        }
        let force_wf = wf_env.as_deref() == Some(std::ffi::OsStr::new("1"));
        if !force_wf && (step_width >= 2048 || tokens.len() <= step_width) {
            return Ok(None);
        }
        if !self.prefill.is_fast()
            || !self.model.uses_packed_iq()
            || !self.device.uses_native_iq3_prefill()
            || self.pager.is_some()
            || has_readout
            || !images.is_empty()
            || self.device.implants.has_persona()
            || self.device.implants.has_imsa()
        {
            return Ok(None);
        }
        // Choose largest wf_chunk in {1024, 512, 256} where 3 * wf_chunk fits inside
        // the leased wide arena (step_width) and we have at least 2 chunks to overlap.
        let max_wf = (step_width / 3).min(model::EXT);
        let mut wf_chunk = if max_wf >= 1024 && tokens.len() >= 2048 {
            1024
        } else if max_wf >= 512 && tokens.len() >= 1024 {
            512
        } else if max_wf >= 256 && tokens.len() >= 512 {
            256
        } else {
            return Ok(None);
        };
        let end = pos + tokens.len();
        self.prepare_range(pos, end)?;
        if self.pager.is_some() {
            return Ok(None);
        }
        let has_loopcd = arena.loopcd_reference.is_some();
        let mut ring = None;
        while wf_chunk >= 256 {
            if tokens.len() >= 2 * wf_chunk {
                let words = schedule::wavefront::ring_words(wf_chunk, has_loopcd);
                if let Some(buf) = cache::DedicatedBuffer::allocate_words(&self.device.stream, words)? {
                    ring = Some(buf);
                    break;
                }
            }
            wf_chunk /= 2;
        }
        let Some(ring) = ring else {
            return Ok(None);
        };
        // Keep every wavefront chunk >= 16 tokens so tensor attention always engages.
        let rem = tokens.len() % wf_chunk;
        let wf_len = if rem > 0 && rem < 16 {
            tokens.len() - rem
        } else {
            tokens.len()
        };
        let wf_emit = emit_last && wf_len == tokens.len();
        let tapped = self.device.draft_capacity().is_some();
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            &self.cache,
            arena,
            self.prefill,
        );
        step.prefill_wavefront(
            pos,
            &tokens[..wf_len],
            wf_chunk,
            &ring,
            wf_emit,
            tapped,
            checkpoint,
        )?;
        Ok(Some(wf_len))
    }
}

type ConsumeLogits<'a> = dyn FnMut(usize, &mut [f32]) -> Result<()> + 'a;

struct LogitReadout<'a> {
    first: usize,
    logits: Vec<f32>,
    consume: &'a mut ConsumeLogits<'a>,
}

impl LogitReadout<'_> {
    fn read(&mut self, device: &Device, arena: Arena, pos: usize) -> Result<()> {
        device.copy_logits(arena, &mut self.logits)?;
        (self.consume)(pos, &mut self.logits)
    }
}

struct Session<'a> {
    engine: &'a mut Engine,
    eos: u32,
    pos: usize,
    pending: Option<u32>,
    stats: Stats,
}

impl Session<'_> {
    fn generate_turn(
        &mut self,
        first: Option<u32>,
        max: usize,
        sampler: &mut Sampler,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<()> {
        if max == 0 || self.pos >= self.engine.position_limit() {
            return Ok(());
        }
        self.pending = Some(match first {
            Some(token) => token,
            None => self.choose(sampler)?,
        });
        let maximum = self.stats.gen_tokens + max;
        self.engine.annex_due = true;
        let mut first = true;
        while !self.advance_decode(maximum, first, true, sampler, &mut on_token)? {
            first = false;
        }
        Ok(())
    }

    fn advance_decode(
        &mut self,
        maximum: usize,
        first: bool,
        hot_pairs: bool,
        sampler: &mut Sampler,
        on_token: &mut impl FnMut(u32) -> bool,
    ) -> Result<bool> {
        let started = Instant::now();
        let result = self.advance_body(maximum, first, hot_pairs, sampler, on_token);
        self.stats.gen_time += started.elapsed();
        result
    }

    fn advance_body(
        &mut self,
        maximum: usize,
        first: bool,
        hot_pairs: bool,
        sampler: &mut Sampler,
        on_token: &mut impl FnMut(u32) -> bool,
    ) -> Result<bool> {
        let remaining = maximum.saturating_sub(self.stats.gen_tokens);
        if remaining == 0 {
            return Ok(true);
        }
        let token = self.pending.expect("prefill or previous decode selected a token");
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if self.engine.draft.is_some() {
            match self.draft_group(token, remaining, sampler, on_token)? {
                draft_runtime::Group::Progress { consumed, next } => {
                    debug_assert!(consumed > 0);
                    self.pending = Some(next);
                    return Ok(false);
                }
                draft_runtime::Group::Stopped => return Ok(true),
                draft_runtime::Group::Scalar => {}
            }
        }
        if !self.offer_token(token, remaining, on_token) {
            return Ok(true);
        }
        let _ = self.engine.device.flush_cycle_escape()?;
        self.decode_forward(first, hot_pairs, sampler)?;
        Ok(false)
    }

    fn offer_token(&mut self, token: u32, remaining: usize, on_token: &mut impl FnMut(u32) -> bool) -> bool {
        self.stats.gen_tokens += 1;
        self.pending = Some(token);
        self.engine.device.observe_committed_token(token);
        token != self.eos && on_token(token) && remaining > 1 && self.ctx_left() != 0
    }

    /// Draws the id that follows the forward at the current position from what is still
    /// live on the device: one wait either way.
    fn choose(&mut self, sampler: &mut Sampler) -> Result<u32> {
        #[cfg(feature = "serve")]
        let explicit_ban = self.engine.next_ban.take();
        #[cfg(not(feature = "serve"))]
        let explicit_ban: Option<u32> = None;
        if let Some(banned) = explicit_ban.or_else(|| self.engine.device.take_cycle_ban_token()) {
            let tok = self.engine.sample_excluding(sampler, banned)?;
            if sampler.greedy() {
                self.engine.set_tokens(self.pos, &[tok])?;
            }
            return Ok(tok);
        }
        if sampler.greedy() {
            self.engine.next_token(self.pos)
        } else {
            self.engine.sample(sampler)
        }
    }

    /// Feeds the pending id through one decode forward and leaves the next id in `pending`.
    /// `first` promotes a packed pager once per turn; `hot_pairs` installs the solo decode
    /// staging a turn needs, which a paged session does not use.
    fn decode_forward(&mut self, first: bool, hot_pairs: bool, sampler: &mut Sampler) -> Result<()> {
        let token = self.pending.expect("prefill or previous decode selected a token");
        if first && hot_pairs && self.engine.pager.is_none() {
            let reserve = Engine::pager_workspace(self.engine.prefill_width, self.engine.cache.encoding());
            self.engine
                .device
                .install_hot_pairs(&self.engine.model, reserve)?;
        }
        #[cfg(feature = "iq3")]
        if first && self.engine.model.uses_packed_iq() {
            if let Some(pager) = &mut self.engine.pager {
                pager.promote_for_decode(&self.engine.device)?;
            }
        }
        let lent = self.engine.device.lent_bytes();
        let expired = self.pos >= self.engine.annex_until
            && (self.engine.device.annex_bytes() != 0 || self.engine.annex_lent.is_some_and(|l| l != 0));
        // The cold KV cache decides about its growth inside a step, so the loan shows at the next.
        let loan = self.engine.annex_lent.is_some_and(|l| l != lent);
        if self.engine.annex_due || expired || loan || self.engine.annex_squeezed(self.pos)? {
            self.engine.renew_annex(self.pos)?;
        }
        let greedy = sampler.greedy();
        if !greedy {
            self.engine.set_tokens(self.pos, &[token])?;
        }
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let tapped = self.engine.device.draft_capacity().is_some();
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        self.engine.device.check_draft_frontier(self.pos)?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        self.engine.step_with_taps(self.pos, token, true, greedy, true, tapped)?;
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        self.engine.step_inner(self.pos, token, true, greedy, true)?;
        self.pos += 1;
        self.pending = Some(self.choose(sampler)?);
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if self.engine.device.draft_capacity().is_some() {
            self.engine.device.publish_draft(self.pos - 1, &[token])?;
        }
        Ok(())
    }

    fn prefill_inner(
        &mut self,
        tokens: &[u32],
        cancelled: Option<impl Fn() -> bool>,
        greedy: bool,
    ) -> Result<Option<Option<u32>>> {
        let is_cancelled = || cancelled.as_ref().is_some_and(|check| check());
        if is_cancelled() {
            return Ok(None);
        }
        let started = Instant::now();
        let input: Vec<_> = self
            .pending
            .into_iter()
            .chain(tokens.iter().copied())
            .collect();
        if input.is_empty() {
            return Err(ScheduleError::EmptyPrompt.into());
        }
        let end = self
            .pos
            .checked_add(input.len())
            .ok_or(ScheduleError::PositionOverflow)?;
        self.engine.yield_annex()?;
        self.engine.reserve(end)?;
        // If this retained turn will require migration, do it while no writes from
        // the turn exist. The pending token remains outside the committed rows.
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        if self.engine.pager_policy.auto_sparse && self.pos >= cache::pager::wht::RECENT_ROWS {
            self.engine.prepare_range(self.pos, end)?;
        }
        if !self
            .engine
            .prefill_with_lease(self.pos, &input, true, cancelled.as_ref())?
        {
            return Ok(None);
        }
        // A sampled turn draws from the logits that are still live, so the argmax id
        // is only read back when it is the id to emit. Still synchronize before
        // stopping the prefill clock so GPU prefill work does not leak into decode_ms.
        let first = if greedy {
            Some(self.engine.next_token(end)?)
        } else {
            self.engine.device.stream.synchronize()?;
            None
        };
        if is_cancelled() {
            return Ok(None);
        }
        self.commit_prefill(end, input.len(), started);
        Ok(Some(first))
    }

    fn prefill_range(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
    ) -> Result<bool> {
        if cancelled.is_some() {
            self.engine
                .prefill_with_lease(pos, tokens, emit_last, cancelled)
        } else {
            self.engine
                .prefill_range(pos, tokens, emit_last, cancelled, None)
        }
    }

    fn commit_prefill(&mut self, end: usize, prompt_tokens: usize, started: Instant) {
        self.pos = end;
        self.pending = None;
        self.stats.prompt_tokens += prompt_tokens;
        self.stats.prompt_time += started.elapsed();
    }
}

impl Session<'_> {
    fn clear_turn(&mut self) {
        self.stats = Stats::default();
        self.pos = 0;
        self.pending = None;
    }

    #[cfg(feature = "serve")]
    fn reset_messages(&mut self) -> Result<()> {
        // Prefix lookup requires a clean target but may have the exact live producer.
        self.engine.reset_target()?;
        self.clear_turn();
        Ok(())
    }
}

impl InferenceSession for Session<'_> {
    fn reset(&mut self) -> inkspren_core::Result<()> {
        self.engine.reset()?;
        self.clear_turn();
        Ok(())
    }
    fn ctx_left(&self) -> usize {
        self.engine.position_limit().saturating_sub(self.pos + 1)
    }
    fn position(&self) -> usize {
        self.pos
    }
    fn context_cap(&self) -> Option<usize> {
        self.engine.context_cap
    }
    fn softcap(&self) -> f32 {
        self.engine.model.softcap
    }
    fn prepare(&mut self, tokens: usize) -> inkspren_core::Result<()> {
        let target = self
            .pos
            .checked_add(tokens)
            .ok_or_else(|| GpuError::from(ScheduleError::PositionOverflow))?;
        self.engine.reserve(target)?;
        Ok(())
    }

    fn prefill(&mut self, tokens: &[u32], greedy: bool) -> inkspren_core::Result<Option<u32>> {
        Ok(self
            .prefill_inner(tokens, None::<fn() -> bool>, greedy)?
            .expect("prefill cannot stop without a cancellation check"))
    }

    fn generate(
        &mut self,
        first: Option<u32>,
        max: usize,
        sampler: &mut Sampler,
        on_token: impl FnMut(u32) -> bool,
    ) -> inkspren_core::Result<()> {
        if max == 0 {
            return Ok(());
        }
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let started = Instant::now();
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let before_graph = self.engine.device.whole_decode.replays;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let before_draft = self.engine.draft_counts();
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let before_pos = self.pos;
        // Pre-reserve dense KV + token tape once for the decode turn (capped at +512 rows)
        // so captured HIP/CUDA decode/verify graphs are not repeatedly wiped every 64 tokens.
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        if self.engine.pager.is_none()
            && self.engine.pager_policy.kv4.is_none()
            && self.engine.device.can_capture_whole_decode()
        {
            let width_pad = schedule::verify_graph::WIDTH;
            let target = self
                .pos
                .saturating_add(max.min(512).saturating_add(width_pad))
                .min(self.engine.position_limit());
            if target > self.pos {
                let _ = self.engine.reserve(target);
                let _ = self.engine.reserve_token_tape(target);
            }
        }
        self.engine.device.begin_hot_turn();
        let result = self.generate_turn(first, max, sampler, on_token);
        self.engine
            .device
            .finish_hot_turn(result.is_ok() && self.pending == Some(self.eos));
        result?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let elapsed = started.elapsed();
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        {
            let graph = self.engine.device.whole_decode.replays - before_graph;
            let draft = before_draft.zip(self.engine.draft_counts());
            if self.engine.device.whole_decode.enabled || graph != 0 || draft.is_some() {
                let (mode, windows, accepted) = draft.map_or(("off", 0, 0), |((_, w0, a0), (mode, w1, a1))| (mode, w1-w0, a1-a0));
                let widths = self.engine.draft_width_hist();
                if let Some(hist) = widths.as_deref() {
                    eprintln!("[inkspren] decode: drafter={mode} windows={windows} kept={accepted} widths={hist} whole_B1={graph} committed={} retained_input_end={before_pos} pending={} decode_ms={:.3}", self.pos-before_pos, self.pending.map_or(0, |id| id), elapsed.as_secs_f64()*1000.);
                } else if draft.is_some() || std::env::var_os("INKSPREN_TRACE_GRAPHS").is_some() {
                    eprintln!("[inkspren] decode: drafter={mode} W4_windows={windows} W4_kept={accepted} whole_B1={graph} committed={} retained_input_end={before_pos} pending={} decode_ms={:.3}", self.pos-before_pos, self.pending.map_or(0, |id| id), elapsed.as_secs_f64()*1000.);
                }
            }
        }
        if !self.engine.device.implants.plan().is_empty() {
            let trace = self.engine.device.read_implant_trace()?;
            if trace.any_fired() {
                eprintln!("[implant] fired: {trace}");
            }
        }
        Ok(())
    }

    fn stats(&self) -> Stats {
        self.stats
    }

    fn memory_note(&self, bench: bool) -> String {
        let mib = |bytes| bytes as f64 / 1048576.0;
        let bytes = self.engine.device.swa.buffer().num_bytes()
            + self.engine.device.full.buffer().num_bytes();
        let encoding = if self.engine.cache.encoding().is_kv8() {
            " KV8"
        } else {
            ""
        };
        let mut note = format!("K/V cache{encoding} {:.1} MiB dense", mib(bytes));
        if let Some(pager) = &self.engine.pager {
            if let Some(pool) = &pager.wht {
                let [ram, disk] = pool.backing_bytes();
                return format!(
                    "{note} | KV4 {:.1} MiB GPU, {:.1} MiB RAM, {:.1} MiB file payload; {:.1} MiB GPU pager total",
                    mib(pool.bytes()),
                    ram as f64 / 1048576.0,
                    disk as f64 / 1048576.0,
                    mib(pager.allocated_device_bytes())
                );
            }
            let t = &pager.traffic;
            note.push_str(&format!(
                " | paged origin {}: {} GPU, {} RAM, {} disk tiles",
                pager.resident_rows, t.gpu_pages, t.ram_pages, t.disk_pages
            ));
        }
        if bench {
            note.push_str(&format!(
                " | activation scratch {:.1} MiB; {} profile, persistent width {} tokens",
                mib(self.engine.device.act.len() * size_of::<f32>()),
                self.engine.prefill.label(),
                self.engine.prefill_width
            ));
        }
        note
    }
}

fn check(engine: &mut Engine, prefix: &str) -> Result<()> {
    if prefix.is_empty() {
        return Err(ScheduleError::MissingReferencePrefix.into());
    }
    let tokens: Vec<u32> = fs::read_to_string(format!("{prefix}.tokens"))?
        .lines()
        .map(|line| line.trim().parse())
        .collect::<std::result::Result<_, _>>()?;
    let mut reference = BufReader::new(File::open(format!("{prefix}.logits"))?);
    let mut raw = vec![0u8; engine.model.n_vocab * 4];
    let size = reference.get_ref().metadata()?.len();
    let rows = (size / raw.len() as u64) as usize;
    if rows == 0 || rows > tokens.len() || size % raw.len() as u64 != 0 {
        return Err(ScheduleError::ReferenceLengthMismatch.into());
    }
    let from = tokens.len() - rows;
    engine.reserve(tokens.len())?;
    let mut passed = true;
    let softcap_value = engine.model.softcap;
    let mut consume = |pos: usize, logits: &mut [f32]| -> Result<()> {
        let token = tokens[pos];
        reference.read_exact(&mut raw)?;
        let expected: Vec<f32> = raw
            .as_chunks::<4>().0.iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        for value in logits.iter_mut() {
            *value = softcap(*value, softcap_value);
        }
        let scores = compare(&expected, logits)?;
        let ok = (scores.expected == scores.actual || scores.margin <= 0.02)
            && scores.max_error <= 0.15
            && scores.kl <= 0.01;
        println!(
            "pos {pos:3} tok {token:6} oracle {} actual {} margin {:.6} maxdiff {:.6} KL {:.8} {}",
            scores.expected,
            scores.actual,
            scores.margin,
            scores.max_error,
            scores.kl,
            if ok { "OK" } else { "FAIL" }
        );
        passed &= ok;
        Ok(())
    };
    engine.prefill_range(
        0,
        &tokens,
        false,
        None::<&fn() -> bool>,
        Some(LogitReadout {
            first: from,
            logits: vec![0.; engine.model.n_vocab],
            consume: &mut consume,
        }),
    )?;
    if !passed {
        return Err(ScheduleError::ReferenceLogitGateFailed.into());
    }
    Ok(())
}

struct Scores {
    expected: usize,
    actual: usize,
    margin: f32,
    max_error: f32,
    kl: f64,
}

fn compare(expected: &[f32], actual: &[f32]) -> Result<Scores> {
    if !expected.iter().chain(actual).all(|x| x.is_finite()) {
        return Err(ScheduleError::NonFiniteLogits.into());
    }
    fn peak(xs: &[f32]) -> (usize, f32) {
        xs.iter()
            .copied()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, value)| {
                if value > best.1 {
                    (i, value)
                } else {
                    best
                }
            })
    }
    let (a, pa) = peak(expected);
    let (b, pb) = peak(actual);
    let runner_up = expected
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != a)
        .map(|(_, &v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let lse = |xs: &[f32], p: f32| {
        f64::from(p)
            + xs.iter()
                .map(|&v| (f64::from(v) - f64::from(p)).exp())
                .sum::<f64>()
                .ln()
    };
    let (la, lb) = (lse(expected, pa), lse(actual, pb));
    let mut kl = 0.0;
    let mut max_error: f32 = 0.0;
    for (&x, &y) in expected.iter().zip(actual) {
        let (p, q) = (f64::from(x) - la, f64::from(y) - lb);
        kl += p.exp() * (p - q);
        max_error = max_error.max((x - y).abs());
    }
    Ok(Scores {
        expected: a,
        actual: b,
        margin: pa - runner_up,
        max_error,
        kl,
    })
}

pub(crate) struct SessionSnapshot {
    target: device::PrefixState,
    wht: Option<cache::pager::wht::WhtSnapshot>,
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    draft: Option<(native_draft::Checkpoint, usize)>,
}

impl SessionSnapshot {
    pub(crate) fn bytes(&self) -> usize {
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let draft_bytes = self.draft.as_ref().map_or(0, |(_, b)| *b);
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let draft_bytes = 0usize;
        self.target.bytes()
            + self.wht.as_ref().map_or(0, |w| w.bytes())
            + draft_bytes
    }
}

impl Engine {
    fn snapshot_dense_rows(&self, pos: usize) -> Option<usize> {
        let [swa, full] = self.cache.capacities_now();
        if pos.min(self::model::EXT) > swa {
            return None;
        }
        match &self.pager {
            None => (pos <= full).then_some(pos),
            Some(pager) => {
                let pool = pager.wht.as_ref()?;
                if pool.recent.is_some() {
                    Some(pos.min(full))
                } else {
                    Some(0)
                }
            }
        }
    }

    pub(crate) fn can_snapshot_prefix(&self, tokens: usize) -> bool {
        self.dense_covers(tokens) || self.pager_policy.kv4.is_some()
    }

    pub(crate) fn estimated_snapshot_bytes(&self, pos: usize) -> usize {
        if pos == 0 {
            return 0;
        }
        let target_bytes = if self.pager_policy.kv4.is_some() {
            let shape = self.device.prefix_shape_at(&self.cache, pos, 0);
            let full_slots = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
            let pages = pos.div_ceil(cache::pager::wht::PAGE_ROWS);
            let wht_bytes = full_slots * pages * cache::pager::wht::Mode::Kv4.page_bytes();
            let summary_bytes = if self.pager_policy.kv4 == Some(Kv4Selection::Sparse) {
                full_slots * (pos / cache::pager::wht::PAGE_ROWS) * self::model::NKV * 416
            } else {
                0
            };
            self.device.prefix_state_bytes_at(&self.cache, shape) + wht_bytes + summary_bytes
        } else {
            self.device.prefix_state_bytes(&self.cache, pos)
        };
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let draft_bytes = self.draft_checkpoint_bytes(pos).unwrap_or(0) as usize;
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let draft_bytes = 0usize;
        target_bytes + draft_bytes
    }

    pub(crate) fn snapshot_bytes(&self, pos: usize) -> Option<usize> {
        if pos == 0 {
            return Some(0);
        }
        let dense_rows = self.snapshot_dense_rows(pos)?;
        let shape = self.device.prefix_shape_at(&self.cache, pos, dense_rows);
        let target_bytes = self.device.prefix_state_bytes_at(&self.cache, shape);
        let wht_bytes = self
            .pager
            .as_ref()
            .and_then(|p| p.wht.as_ref())
            .map_or(0, |w| w.snapshot_bytes());
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let draft_bytes = self.draft_checkpoint_bytes(pos).unwrap_or(0) as usize;
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let draft_bytes = 0usize;
        Some(target_bytes + wht_bytes + draft_bytes)
    }

    pub(crate) fn snapshot_fits(&self, snap: &SessionSnapshot) -> bool {
        if snap.wht.is_some() {
            snap.target.pos() <= self.position_limit()
        } else if self.pager.is_none() {
            self.device.prefix_state_fits(&self.cache, &snap.target)
        } else {
            snap.target.pos() <= self.position_limit()
        }
    }

    pub(crate) fn capture_session_snapshot(&mut self, pos: usize) -> Result<SessionSnapshot> {
        let dense_rows = self
            .snapshot_dense_rows(pos)
            .ok_or(CacheError::SnapshotUnsupportedLayout)?;
        let shape = self.device.prefix_shape_at(&self.cache, pos, dense_rows);
        let target = self.device.capture_prefix_at(&self.cache, shape)?;
        let wht = match self.pager.as_ref().and_then(|p| p.wht.as_ref()) {
            Some(pool) => Some(pool.capture_snapshot(&self.device)?),
            None => None,
        };
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        let draft = if let Some(bytes) = self.draft_checkpoint_bytes(pos) {
            Some((self.capture_draft_checkpoint(pos)?, bytes as usize))
        } else {
            None
        };
        Ok(SessionSnapshot {
            target,
            wht,
            #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
            draft,
        })
    }

    pub(crate) fn restore_session_snapshot(
        &mut self,
        snap: &SessionSnapshot,
        bypass_reason: &str,
    ) -> Result<()> {
        let pos = snap.target.pos();
        self.check_position(pos)?;
        self.device.stream.synchronize()?;
        if self.pager.is_some() {
            self.pager = None;
        }
        self.reserve_token_tape(pos)?;
        self.cache.reserve_swa(pos, &mut self.device)?;
        if let Some(wht_snap) = &snap.wht {
            use cache::pager::wht::{Pool, Selection};
            let encoding = self.cache.encoding();
            self.device.release_hot_pairs()?;
            self.device.load_paged(encoding, false)?;
            self.device.load_wht()?;
            if wht_snap.has_recent {
                #[cfg(any(feature = "rocm", feature = "cuda"))]
                {
                    let recent_rows = cache::pager::wht::RECENT_ROWS;
                    let [swa, full] = self.cache.capacities_now();
                    if full != recent_rows {
                        let target_swa = swa.max(pos.min(self::model::EXT));
                        if !self.cache.resize(&mut self.device, [target_swa, recent_rows])? {
                            return Err(CacheError::AllocationFailed {
                                buffer: "recent KV ring for snapshot restore",
                            }
                            .into());
                        }
                    }
                }
            }
            let full_count = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
            let mut pager = cache::pager::Pager::new(
                &self.device,
                0,
                self.position_limit(),
                self.prefill_width,
                encoding,
                |slot| self.cache.is_full(slot),
                self.pager_policy.page_device_cap,
            )?;
            let mut pool = Pool::new(
                wht_snap.mode,
                self.position_limit(),
                full_count,
                self.pager_policy.page_device_cap,
            )?;
            if wht_snap.has_selection {
                let top = (wht_snap.top != 0).then_some(wht_snap.top);
                pool.selection = Some(Selection::new(
                    &self.device,
                    top,
                    self.position_limit(),
                    &[],
                )?);
            }
            let overhead = pager.allocated_workspace().0;
            #[cfg(any(feature = "rocm", feature = "cuda"))]
            if wht_snap.has_recent {
                pool.enable_recent(&self.device, overhead + pool.allocation())?;
            }
            self.device.restore_prefix_state(&self.cache, &snap.target)?;
            pool.restore_snapshot(&self.device, overhead, wht_snap)?;
            pager.wht = Some(pool);
            self.pager = Some(pager);
        } else {
            if !self.dense_covers(pos) {
                let ok = self.cache.reserve_dense(
                    pos,
                    self.position_limit(),
                    &mut self.device,
                    self.pager_policy.contiguous_cap,
                    Self::pager_workspace(self.prefill_width, self.cache.encoding()),
                    false,
                )?;
                if !ok {
                    return Err(CacheError::AllocationFailed {
                        buffer: "dense KV cache for snapshot restore",
                    }
                    .into());
                }
            }
            self.device.restore_prefix_state(&self.cache, &snap.target)?;
        }
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        self.restore_draft_or_bypass(
            pos,
            snap.draft.as_ref().map(|(c, _)| c),
            bypass_reason,
        )?;
        #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
        let _ = bypass_reason;
        Ok(())
    }
}

#[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
impl Engine {
    fn configure_sparse_migration(&mut self, cmd: &str, options: &Opts) {
        self.pager_policy.auto_sparse = matches!(cmd, "run" | "chat" | "serve")
            && self.prefill.is_fast()
            && self.guidance() == Guidance::Hidden
            && !options.kv_exact && !options.kv8 && !options.kv_v8_on_spill
            && options.kv4.is_none()
            && self.model.uses_packed_iq()
            && self.device.uses_native_iq3_prefill();
    }
}

fn load_command_engine(cmd: &str, options: &Opts) -> Result<(Engine, Tokenizer)> {
    if options.kv_disk {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv-disk",
            requirement: "Metal-only option",
        }
        .into());
    }
    let profile = Profile::select(cmd, options.gpu_profile);
    let encoding = cache_encoding(cmd, options, profile)?;
    validate_kv4_options(cmd, options, profile)?;
    let device = driver::device_ordinal()?;
    let kind = match cmd {
        "serve" => SessionKind::Messages,
        "chat" if options.reuse_prefix_tokens.is_some() => SessionKind::PrivateChat,
        _ => SessionKind::Command,
    };
    let mut engine = Engine::load_encoded(
        &options.model,
        options.ctx,
        device,
        kind,
        options.guidance,
        profile,
        reload::Placement::Untracked,
        encoding,
    )?;
    engine.pager_policy.v8_on_spill = options.kv_v8_on_spill;
    let tk = Tokenizer::load(&engine.model.g);
    engine.attach_patches(cmd, &options.patches, options.no_patch, options.loop_break, options.quiet, Some(&tk))?;
    if options.kv4.is_some() {
        if engine.model.uses_packed_iq() && !engine.device.uses_native_iq3_prefill() {
            return Err(ScheduleError::UnsupportedOption {
                option: "--kv4",
                requirement: "requires the native IQ3 backend",
            }
            .into());
        }
        engine.pager_policy.kv4 = options.kv4;
    }
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    {
        #[cfg(feature = "serve")]
        let exclusive = cmd != "serve" || options.concurrency.active_requests == 1;
        #[cfg(not(feature = "serve"))]
        let exclusive = true;
        engine.configure_decode(options, cmd, exclusive)?;
        #[cfg(feature = "cuda")]
        if std::env::var("INK_CUDA_GRAPH").as_deref() == Ok("0") {
            engine.device.whole_decode.enabled = false;
        }
    }
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    engine.configure_sparse_migration(cmd, options);
    report_policy(&engine);
    Ok((engine, tk))
}

pub fn command(cmd: &str, options: &Opts) -> Result<()> {
    match cmd {
        "run" | "chat" | "bench" | "check" => {}
        #[cfg(feature = "serve")]
        "serve" => {}
        _ => {
            return Err(ScheduleError::UnsupportedOption {
                option: "command",
                requirement: "not available on this GPU backend",
            }
            .into())
        }
    }
    if cmd == "chat" && options.reuse_prefix_tokens.is_none() && !options.local_slots {
        if options.kv_disk {
            return Err(ScheduleError::UnsupportedOption {
                option: "--kv-disk",
                requirement: "Metal-only option",
            }
            .into());
        }
        let profile = Profile::select(cmd, options.gpu_profile);
        let encoding = cache_encoding(cmd, options, profile)?;
        validate_kv4_options(cmd, options, profile)?;
        return ordinary_chat(options, driver::device_ordinal()?, profile, encoding);
    }
    let (mut engine, tk) = load_command_engine(cmd, options)?;
    if cmd == "check" {
        return check(&mut engine, &options.reference);
    }
    let mut session = fresh_session(&mut engine, tk.eos);
    if options.local_slots {
        let mut slots = local_slots::LocalSlots::new(session, options.seed);
        return cli_runtime::command(cmd, options, &tk, &mut slots).map_err(Into::into);
    }
    if cmd == "chat" {
        if let Some(tokens) = options.reuse_prefix_tokens {
            let mut chat = private_chat::PrivateChat::new(session, tokens)?;
            return cli_runtime::command(cmd, options, &tk, &mut chat).map_err(Into::into);
        }
    }
    #[cfg(feature = "serve")]
    if cmd == "serve" {
        return serve::run(options, &tk, &mut session);
    }
    cli_runtime::command(cmd, options, &tk, &mut session).map_err(Into::into)
}

fn validate_kv4_options(cmd: &str, options: &Opts, profile: Profile) -> Result<()> {
    if options.kv4.is_none() {
        return Ok(());
    }
    if !matches!(cmd, "run" | "chat" | "serve") {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv4",
            requirement: "available for native GPU run, chat, and serve",
        }
        .into());
    }
    if options.kv8 || options.kv_v8_on_spill {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv4",
            requirement: "mutually exclusive with --kv8 and --kv-v8-on-spill",
        }
        .into());
    }
    if profile != Profile::Fast {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv4",
            requirement: "requires --profile fast",
        }
        .into());
    }
    Ok(())
}

fn default_auto_sparse_kv8(cmd: &str, options: &Opts, profile: Profile) -> bool {
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    {
        matches!(cmd, "run" | "chat" | "serve")
            && profile == Profile::Fast
            && options.guidance == Guidance::Hidden
            && !options.kv_exact
            && !options.kv8
            && !options.kv_v8_on_spill
            && options.kv4.is_none()
    }
    #[cfg(not(all(any(feature = "rocm", feature = "cuda"), feature = "iq3")))]
    {
        let _ = (cmd, options, profile);
        false
    }
}

fn cache_encoding(cmd: &str, options: &Opts, profile: Profile) -> Result<cache::Encoding> {
    if options.kv8 && options.kv_v8_on_spill {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv8",
            requirement: "mutually exclusive with --kv-v8-on-spill",
        }
        .into());
    }
    if options.kv8 && !matches!(cmd, "run" | "chat" | "serve") {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv8",
            requirement: "available for native GPU run, chat, and serve",
        }
        .into());
    }
    Ok(if options.kv8 || default_auto_sparse_kv8(cmd, options, profile) {
        cache::Encoding::Kv8
    } else {
        cache::Encoding::Fp16
    })
}

fn ordinary_chat(
    options: &Opts,
    ordinal: usize,
    profile: Profile,
    encoding: cache::Encoding,
) -> Result<()> {
    let mut previous = None;
    loop {
        // Options are fixed for the lifetime of the loop. The model file and PCI
        // device are reidentified by the loader, not inferred from the ordinal.
        let mut engine = Engine::load_encoded(
            &options.model,
            options.ctx,
            ordinal,
            SessionKind::Command,
            options.guidance,
            profile,
            reload::Placement::Chat(previous.as_ref()),
            encoding,
        )?;
        if previous.take().is_some() {
            eprintln!("[model reloaded; context cleared]");
        }
        engine.pager_policy.v8_on_spill = options.kv_v8_on_spill;
        let tk = Tokenizer::load(&engine.model.g);
        engine.attach_patches("chat", &options.patches, options.no_patch, options.loop_break, options.quiet, Some(&tk))?;
        #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
        {
            engine.configure_decode(options, "chat", true)?;
            #[cfg(feature = "cuda")]
            if std::env::var("INK_CUDA_GRAPH").as_deref() == Ok("0") {
                engine.device.whole_decode.enabled = false;
            }
            engine.configure_sparse_migration("chat", options);
        }
        report_policy(&engine);
        let allow_reload = !engine.model.uses_packed_iq();
        let session = fresh_session(&mut engine, tk.eos);
        let mut chat = local_chat::LocalChat::new(session);
        eprintln!("[inkspren] /new starts a chat keeping input checkpoints; /reset forgets them");
        if cli_runtime::chat(options, &tk, &mut chat, allow_reload)? == cli_runtime::ChatExit::Done
        {
            return Ok(());
        }
        previous = engine.device.take_reload_hint();
        reload::retire(engine)?;
    }
}

fn fresh_session(engine: &mut Engine, eos: u32) -> Session<'_> {
    Session {
        engine,
        eos,
        pos: 0,
        pending: None,
        stats: Stats::default(),
    }
}

/// Logs the KV4 page format when `INK_KV4_V2` changes it (lever 22).
/// Page-selection switches (levers 18 and 19, `PAGE_SELECT.md`; lever 28, `PAGE_SCORER.md`),
/// when set.
fn log_page_select() {
    use cache::pager::wht::{kv4_share_select, kv4_top, ShareSelect};
    let share = match kv4_share_select() {
        ShareSelect::Off => None,
        ShareSelect::All => Some("passes 2 and 3 of layers 11 and 17 reuse pass 1's selection"),
        ShareSelect::Pass3 => Some("pass 3 of layers 11 and 17 reuses pass 2's selection"),
    };
    if std::env::var_os("INK_KV4_TOP").is_some() {
        eprintln!("[inkspren] cache: INK_KV4_TOP={}: far pages per head and query group", kv4_top());
    }
    if let Some(share) = share {
        eprintln!("[inkspren] cache: INK_KV4_SHARE_SELECT: {share}");
    }
    match cache::pager::wht::kv4_scorer() {
        0 => {}
        cache::pager::wht::V2_KMEANS => eprintln!(
            "[inkspren] cache: INK_KV4_SCORER=kmeans: far pages scored by 8 k-means cluster sketches (lever 28)"),
        _ => eprintln!(
            "[inkspren] cache: INK_KV4_SCORER=lse: far pages scored by log-sum-exp over the WHT2 sketch (lever 28)"),
    }
}

fn log_kv4_v2() {
    log_page_select();
    use cache::pager::wht::{kv4_v2, V2_CENTER, V2_GRID};
    let v2 = kv4_v2();
    if v2 != 0 {
        eprintln!(
            "[inkspren] cache: KV4 v2 (INK_KV4_V2): {}{}",
            if v2 & V2_GRID != 0 { "16-level clipped grid" } else { "v1 grid" },
            if v2 & V2_CENTER != 0 { ", keys centred on fixed mean keys" } else { "" }
        );
    }
}

fn report_policy(engine: &Engine) {
    let [swa, full] = engine.cache.capacities_now();
    let tape = engine.device.toks.len();
    let cap = match engine.context_cap {
        Some(cap) => format!("configured context cap {cap} tokens"),
        None => "no configured context cap".into(),
    };
    eprintln!("[inkspren] {cap}; initial KV rows SWA={swa}, full={full}; token tape {tape} entries");
    eprintln!(
        "[inkspren] native prefill: {} B{}",
        engine.prefill.label(),
        engine.prefill_width
    );
    if engine.cache.encoding().is_kv8() {
        eprintln!("[inkspren] cache: KV8 (keys and values)");
    }
    if let Some(mode) = engine.pager_policy.kv4 {
        let selection = match mode {
            Kv4Selection::Full => "full scan".to_string(),
            Kv4Selection::Sparse => format!(
                "WHT2 ({} far pages per head and query group)", cache::pager::wht::kv4_top()),
        };
        eprintln!("[inkspren] cache: KV4 full-attention K/V, FP16 sliding; selection: {selection}");
        log_kv4_v2();
    }
    if engine.guidance() == Guidance::Hidden {
        eprintln!("[inkspren] generation: LoopCD-Hidden (alpha=0.30, passes=3)");
    }
    schedule::log_swa_switches(engine.cache.encoding());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WideSplitPolicy {
    Always8,
    Always1,
    SlimWhenNeeded,
}

impl WideSplitPolicy {
    fn min_splits(self) -> usize {
        match self {
            Self::Always8 => 8,
            Self::Always1 | Self::SlimWhenNeeded => 1,
        }
    }
}

fn choose_wide_splits(
    pinned: Option<usize>,
    available: usize,
    best_width_8: Option<usize>,
    best_width_1: Option<usize>,
    need_8: impl FnOnce(usize) -> usize,
) -> usize {
    if let Some(width) = pinned {
        return if need_8(width) <= available { 8 } else { 1 };
    }
    if best_width_1 > best_width_8 {
        1
    } else {
        8
    }
}

fn choose_prefill_cache_tier(
    current_pages: usize,
    page_bytes: usize,
    base_reserve: usize,
    min_wide_bytes: usize,
    mut available_for_reserve: impl FnMut(usize) -> Result<usize>,
) -> Result<Option<(usize, usize)>> {
    if available_for_reserve(base_reserve)? >= min_wide_bytes {
        return Ok(None);
    }
    let current_cache_bytes = current_pages * page_bytes;
    for &tier in &[1536usize, 1024] {
        if tier >= current_pages {
            continue;
        }
        let cand_reserve = base_reserve
            .saturating_sub(current_cache_bytes)
            .saturating_add(tier * page_bytes);
        if available_for_reserve(cand_reserve)? >= min_wide_bytes {
            return Ok(Some((tier, cand_reserve)));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests;

use super::parking::{Parking, Payload, Residence};
use super::store::{Record, Store, WriteOutcome};
use inkspren_core::guidance::Guidance;
use inkspren_serve::cache_control::Ttl;
use inkspren_serve::parking::Limits;
use inkspren_serve::prefix::{PrefixAccess, PrefixScope};
use std::time::{Duration, Instant};

use super::super::prompt_prefix::{boundary, strict_match};
use super::super::{
    cache::backing::PageBacking,
    paged_prefix::{Checkpoint, CheckpointShape, Restore, Restored},
    Engine, Result, Sampler, Session,
};

#[derive(Clone, Copy)]
pub(super) struct Bound {
    pub tokens: usize,
    pub ttl: Ttl,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ImageIdentity {
    pub start: usize,
    pub digest: [u8; 32],
}

fn image_prefix(images: &[ImageIdentity], end: usize) -> &[ImageIdentity] {
    &images[..images.partition_point(|image| image.start < end)]
}

pub(super) struct Boundaries {
    pub marks: Vec<Bound>,
    pub turns: Vec<usize>,
    pub tool_bodies: Vec<super::tool_prefix::Body>,
    pub images: Vec<ImageIdentity>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Outcome {
    Disabled,
    Miss,
    ShapeMismatch,
    Ram,
    Disk,
    Store,
    Unreadable,
}

impl Outcome {
    fn label(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Miss => "miss",
            Self::ShapeMismatch => "shape_mismatch",
            Self::Ram => "ram",
            Self::Disk => "disk",
            Self::Store => "store",
            Self::Unreadable => "unreadable",
        }
    }
}

/// A checkpoint read from the store (`--parking-store`): its payload CRC and file.
pub(super) struct StoredRef {
    crc: u32,
    path: std::path::PathBuf,
    name: String,
}

pub(super) struct Metadata {
    tokens: Box<[u32]>,
    images: Box<[ImageIdentity]>,
    mode: Guidance,
    patch_cache_key: u64,
    shape: CheckpointShape,
    ttl: Option<Ttl>,
    anchor: bool,
    tool_start: Option<usize>,
    stored: Option<StoredRef>,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    draft: Option<(super::super::native_draft::Checkpoint, u64)>,
}

impl Payload for Checkpoint {
    fn bytes(&self) -> u64 {
        self.bytes() as u64
    }
    fn disk_bytes(&self) -> u64 {
        self.disk_bytes() as u64
    }
    fn write_disk(&self, out: &mut PageBacking) -> std::io::Result<()> {
        self.write_parked(out)
    }
}

type Parked = Parking<Option<PrefixScope>, Metadata, Checkpoint>;
pub(super) type ReplySlot = super::parking::ReplySlot<Option<PrefixScope>>;

/// Parked checkpoints, plus the opt-in store that keeps them across restarts (lever 26).
pub(super) struct Cache {
    parking: Parked,
    store: Option<Store>,
    min_free: u64,
    origin: Instant,
}

impl std::ops::Deref for Cache {
    type Target = Parked;
    fn deref(&self) -> &Parked {
        &self.parking
    }
}

impl std::ops::DerefMut for Cache {
    fn deref_mut(&mut self) -> &mut Parked {
        &mut self.parking
    }
}

impl Cache {
    /// Capture planning: with the store on, a KV4 run is sized with the KV4 estimate
    /// (`planned_checkpoint_size`, lever 26 fix (a)); otherwise as before.
    fn planned_size(&self, engine: &Engine, pos: usize) -> usize {
        if self.store.is_some() {
            engine.planned_checkpoint_size(pos)
        } else {
            engine.checkpoint_size(pos)
        }
    }
}

pub(super) fn cache(limits: Limits) -> Cache {
    let store = limits.store.as_ref().map(Store::new);
    let min_free = limits.min_free_bytes;
    Cache {
        parking: Parking::new(limits),
        store,
        min_free,
        origin: Instant::now(),
    }
}

pub(super) fn maintain(cache: &mut Cache, now: Duration) {
    cache.expire(now, |m| m.ttl.map(|ttl| ttl.duration()));
    cache.parking.maintain(now);
    persist(cache, now);
}

pub(super) fn next_deadline(cache: &Cache) -> Option<Duration> {
    let persist = cache
        .store
        .as_ref()
        .filter(|store| store.loaded() && cache.live_claims() == 0)
        .and_then(|store| cache.next_persist(store.after()));
    cache
        .next_deadline()
        .into_iter()
        .chain(cache.next_expiry(|m| m.ttl.map(|ttl| ttl.duration())))
        .chain(persist)
        .min()
}

fn mem_available() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
    Some(line.split_whitespace().nth(1)?.parse::<u64>().ok()? * 1024)
}

fn scope_id(scope: &Option<PrefixScope>) -> u64 {
    use std::hash::{Hash, Hasher};
    scope.as_ref().map_or(0, |scope| {
        let mut h = rustc_hash::FxHasher::default();
        scope.hash(&mut h);
        h.finish().max(1)
    })
}

fn store_record(key: &Option<PrefixScope>, meta: &Metadata, anchor: bool) -> Option<Record> {
    if meta.tool_start.is_some() || meta.stored.is_some() {
        return None;
    }
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    if meta.draft.is_some() {
        return None;
    }
    let (pos, dense_rows, packed, has_wht) = meta.shape.parts();
    if pos != meta.tokens.len() {
        return None;
    }
    Some(Record {
        tokens: meta.tokens.clone(),
        images: meta.images.iter().map(|i| (i.start as u64, i.digest)).collect(),
        pos: pos as u64,
        dense_rows: dense_rows as u64,
        has_wht,
        packed_pages: packed.to_vec(),
        ttl: match meta.ttl {
            None => 0,
            Some(Ttl::FiveMinutes) => 1,
            Some(Ttl::OneHour) => 2,
        },
        // Parking's own anchor (a kept branch point), not `meta.anchor` (eligible to be one).
        anchor,
        scope: scope_id(key),
    })
}

fn human_bytes(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * KIB;
    const GIB: u64 = 1024 * MIB;
    if bytes >= GIB {
        format!("{:.1} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.0} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.0} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} B")
    }
}

/// Writes parked checkpoints to the store while no request is in flight (lever 26).
fn persist(cache: &mut Cache, now: Duration) {
    let Cache { parking, store: Some(store), .. } = cache else {
        return;
    };
    if !store.loaded() || parking.live_claims() != 0 {
        return;
    }
    let after = store.after();
    let _ = parking.persist_pending(now, after, |key, meta, anchor, payload| {
        let Some(record) = store_record(key, meta, anchor) else {
            return Ok::<_, ()>(true);
        };
        // A failed write is logged by the store and not retried.
        let _ = store.write(&record, Payload::disk_bytes(payload), |out| payload.write_parked(out));
        Ok(true)
    });
}

/// Flushes every pending published checkpoint to the store on stop, ignoring `--parking-store-after`.
pub(super) fn flush(cache: &mut Cache, engine: &Engine) {
    let Cache { parking, store: Some(store), .. } = cache else {
        return;
    };
    let mut pending = 0usize;
    let mut pending_bytes = 0u64;
    parking.pending_ram(|key, meta, anchor, payload| {
        if store_record(key, meta, anchor).is_some() {
            pending += 1;
            pending_bytes += Payload::disk_bytes(payload);
        }
    });
    if pending > 0 {
        let noun = if pending == 1 { "conversation" } else { "conversations" };
        eprintln!(
            "saving {pending} {noun} ({}) to the store; press Ctrl+C again to quit without saving",
            human_bytes(pending_bytes)
        );
    } else {
        eprintln!("stopping; no pending conversations to save to the store");
    }
    eprintln!("[store] event=flush_start pending={pending} bytes={pending_bytes}");
    let started = Instant::now();
    let mut written = 0usize;
    let mut written_bytes = 0u64;
    if pending > 0 {
        if !store.loaded() {
            store.load(|| engine.store_compat());
        }
        let _ = parking.flush_pending(|key, meta, anchor, payload| {
            let Some(record) = store_record(key, meta, anchor) else {
                return Ok::<_, ()>(true);
            };
            if let Ok(WriteOutcome::Written(bytes)) =
                store.write_entry(&record, Payload::disk_bytes(payload), |out| payload.write_parked(out))
            {
                written += 1;
                written_bytes += bytes;
            }
            Ok(true)
        });
    }
    eprintln!(
        "[store] event=flush_done written={written} bytes={written_bytes} elapsed_ms={:.1}",
        started.elapsed().as_secs_f64() * 1000.
    );
}

/// Puts the store's longest usable prefix of `tokens` into parking when nothing parked
/// matches as far (lever 26).
fn import(cache: &mut Cache, tokens: &[u32], bounds: &Boundaries, engine: &Engine, cap: usize) {
    let Some(store) = cache.store.as_mut() else {
        return;
    };
    if !engine.can_capture_checkpoint() {
        return;
    }
    store.load(|| engine.store_compat());
    let mode = engine.guidance();
    let patch_cache_key = engine.device.patch_cache_key();
    let parked = cache
        .parking
        .best(|_, meta| {
            (mode == meta.mode
                && patch_cache_key == meta.patch_cache_key
                && meta.tokens.len() <= cap
                && meta.tool_start.is_none()
                && *meta.images == *image_prefix(&bounds.images, meta.tokens.len())
                && engine.checkpoint_compatible(&meta.shape)
                && strict_match(&meta.tokens, tokens))
            .then_some(meta.tokens.len())
        })
        .unwrap_or(0);
    let Some(i) = store.best(tokens, |saved| saved.len() <= cap && saved.len() > parked) else {
        return;
    };
    let Some(opened) = store.open(i) else {
        return;
    };
    let record = &opened.record;
    let images: Vec<ImageIdentity> = record
        .images
        .iter()
        .map(|&(start, digest)| ImageIdentity { start: start as usize, digest })
        .collect();
    let shape = engine.stored_shape(
        record.pos as usize,
        record.dense_rows as usize,
        &record.packed_pages,
        record.has_wht,
    );
    let usable = *images == *image_prefix(&bounds.images, record.tokens.len());
    let Some(shape) = shape.filter(|shape| usable && engine.checkpoint_compatible(shape)) else {
        eprintln!("[store] event=refuse reason=shape file={} tokens={}", opened.name, record.tokens.len());
        return;
    };
    let metadata_bytes = (size_of_val(&*record.tokens) + size_of_val(images.as_slice())) as u64;
    let path = cache.store.as_ref().map(|s| s.path(&opened.name)).unwrap();
    let metadata = Metadata {
        tokens: record.tokens.clone(),
        images: images.into(),
        mode,
        patch_cache_key,
        shape,
        ttl: match record.ttl {
            1 => Some(Ttl::FiveMinutes),
            2 => Some(Ttl::OneHour),
            _ => None,
        },
        anchor: record.anchor,
        tool_start: None,
        stored: Some(StoredRef { crc: opened.crc, path, name: opened.name }),
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        draft: None,
    };
    let at = cache.origin.elapsed();
    cache.parking.insert_disk(None, metadata, metadata_bytes, opened.payload, at);
}

/// The RAM guard (`--parking-min-free-mib`): whether a capture of `bytes` leaves enough RAM.
fn ram_allows(cache: &Cache, bytes: u64, request_id: &str) -> bool {
    if cache.min_free == 0 {
        return true;
    }
    let available = mem_available().unwrap_or(u64::MAX);
    let allowed = available.saturating_sub(bytes) >= cache.min_free;
    if !allowed {
        eprintln!("[parking] event=capture_skipped reason=ram request={request_id} bytes={bytes} mem_available={available} min_free={}", cache.min_free);
    }
    allowed
}

fn capture_boundary(
    tokens: usize,
    bounds: &[Bound],
    width: usize,
    budget: u64,
    state_bytes: impl Fn(usize) -> usize,
) -> (usize, Option<inkspren_serve::cache_control::Ttl>) {
    if bounds.is_empty() {
        return (boundary(tokens, width, budget, state_bytes), None);
    }
    let mut best = (0, None);
    for bound in bounds {
        let cap = bound.tokens.min(tokens.saturating_sub(1));
        let pos = boundary(cap + 1, width, budget, &state_bytes);
        if pos > best.0 {
            best = (pos, Some(bound.ttl));
        }
    }
    best
}

fn plan_capture(
    tokens: usize,
    bounds: &Boundaries,
    width: usize,
    budget: u64,
    state_bytes: impl Fn(usize) -> usize,
) -> Capture {
    let (at, ttl) = capture_boundary(tokens, &bounds.marks, width, budget, &state_bytes);
    if !bounds.marks.is_empty() {
        return Capture {
            at,
            ttl,
            anchor: ttl.is_some(),
            tool_start: None,
        };
    }
    // Exact message ends may be ragged, including the last input row. A lookup
    // still requires a strict extension; we never restore a whole prompt.
    let cost = |pos| (state_bytes(pos) + pos * size_of::<u32>()) as u64;
    let count = bounds.turns.partition_point(|&pos| cost(pos) <= budget);
    if let Some(end) = count
        .checked_sub(1)
        .map(|i| bounds.turns[i])
        .filter(|&pos| pos >= 512)
    {
        return Capture {
            at: end,
            ttl: None,
            anchor: true,
            tool_start: None,
        };
    }
    Capture {
        at,
        ttl: None,
        anchor: false,
        tool_start: None,
    }
}

/// Like [`plan_capture`], but aware of how much of the prompt was just restored.
///
/// One request captures one checkpoint, and [`plan_capture`] picks the furthest marker.
/// A client that marks nested prefixes (system prompt and tools, then an append-only
/// history such as an agent's memory, then the end of the conversation) needs each level
/// cached to share it: a new conversation reuses only the levels it has in common. So
/// with several markers, capture the earliest one that extends what was just restored
/// (`reused`). A new conversation then refreshes the shared levels one at a time, and a
/// continuation, which restored everything up to its previous turn, follows the
/// conversation to its end. The per-scope anchor keeps the earlier level alive.
fn plan_capture_after(
    reused: usize,
    tokens: usize,
    bounds: &Boundaries,
    width: usize,
    budget: u64,
    state_bytes: impl Fn(usize) -> usize,
) -> Capture {
    if bounds.marks.len() > 1 {
        for mark in &bounds.marks {
            let (at, ttl) =
                capture_boundary(tokens, std::slice::from_ref(mark), width, budget, &state_bytes);
            if at > reused {
                return Capture {
                    at,
                    ttl,
                    anchor: ttl.is_some(),
                    tool_start: None,
                };
            }
        }
    }
    plan_capture(tokens, bounds, width, budget, state_bytes)
}

/// Whether `reused` sits exactly at one of the request's inner cache marks (any mark but
/// the last). See [`super::parking::Claim::keep_source_as_level`].
fn restored_inner_level(
    reused: usize,
    tokens: usize,
    bounds: &Boundaries,
    width: usize,
    budget: u64,
    state_bytes: impl Fn(usize) -> usize,
) -> bool {
    let Some((_, inner)) = bounds.marks.split_last() else {
        return false;
    };
    reused != 0
        && inner.iter().any(|mark| {
            capture_boundary(tokens, std::slice::from_ref(mark), width, budget, &state_bytes).0 == reused
        })
}

fn matches_anchor(saved: &Metadata, tip: &Metadata) -> bool {
    saved.anchor
        && saved.mode == tip.mode
        && saved.patch_cache_key == tip.patch_cache_key
        && *saved.images == *image_prefix(&tip.images, saved.tokens.len())
        && strict_match(&saved.tokens, &tip.tokens)
}

pub(super) fn complete_claim(claim: RequestClaim, cache: &mut Cache, at: Duration) -> bool {
    claim.complete_with_anchor(cache, at, matches_anchor)
}

pub(super) fn turn(
    cache: &mut Cache,
    access: PrefixAccess,
    tokens: &[u32],
    bounds: &Boundaries,
    engine: &Engine,
    now: Duration,
) -> Option<RequestClaim> {
    cache.expire(now, |m| m.ttl.map(|ttl| ttl.duration()));
    let cap = bounds.marks.last().map_or(tokens.len(), |b| b.tokens);
    let hint = match access {
        PrefixAccess::Headerless => None,
        PrefixAccess::Scoped(hint) => Some(hint),
        PrefixAccess::Cold => return None,
    };
    import(cache, tokens, bounds, engine, cap);
    let mode = engine.guidance();
    let patch_cache_key = engine.device.patch_cache_key();
    let hint_bytes = hint.as_ref().map_or(0, PrefixScope::bytes);
    let score = |saved_hint: &Option<PrefixScope>, meta: &Metadata| {
        let compatible = mode == meta.mode
            && patch_cache_key == meta.patch_cache_key
            && meta.tokens.len() <= cap
            && meta.tool_start.is_none()
            && *meta.images == *image_prefix(&bounds.images, meta.tokens.len())
            && engine.checkpoint_compatible(&meta.shape);
        match_score(
            &meta.tokens,
            tokens,
            compatible,
            hint.is_some() && hint == *saved_hint,
        )
    };
    Some(if hint.is_some() {
        cache.claim_by(hint.clone(), hint_bytes, score)
    } else {
        cache.claim_distinct(None, hint_bytes, score)
    })
}

pub(super) fn match_score(
    saved: &[u32],
    tokens: &[u32],
    compatible: bool,
    exact_hint: bool,
) -> Option<(usize, bool)> {
    (compatible && strict_match(saved, tokens)).then_some((saved.len(), exact_hint))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prefill(
    session: &mut Session<'_>,
    mut claim: Option<&mut RequestClaim>,
    cache: &mut Cache,
    tokens: &[u32],
    images: &[super::super::ImageRows],
    bounds: &Boundaries,
    request_id: &str,
    sampler: &mut Sampler,
    cancelled: impl Fn() -> bool,
) -> Result<()> {
    assert!(session.pos == 0 && session.pending.is_none());
    let started = Instant::now();
    if cancelled() {
        return Ok(());
    }
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    if !images.is_empty() {
        session.engine.bypass_drafting("image input", false)?;
    }
    let before = session.engine.cache.full_cap();
    let mode = session.engine.guidance();
    let time = Instant::now();
    let Some((outcome, reused, bytes, restored_page_rows)) = (match claim.as_deref_mut() {
        None => Some((Outcome::Disabled, 0, 0, 0)),
        Some(claim) => restore(session, claim, cache.store.is_some().then_some(tokens.len()), &cancelled)?,
    }) else {
        return Ok(());
    };
    let restore = if reused == 0 { Duration::ZERO } else { time.elapsed() };
    if cancelled() {
        return Ok(());
    }
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    let (outcome, reused, bytes, restored_page_rows) = if reused == 0 {
        session.engine.reset_drafting()?;
        (outcome, reused, bytes, restored_page_rows)
    } else {
        let paired = claim.as_ref().and_then(|claim| claim.checkpoint())
            .and_then(|(meta, _)| meta.draft.as_ref());
        if resume_draft(session.engine, reused, paired, request_id)? {
            (outcome, reused, bytes, restored_page_rows)
        } else {
            session.engine.reset()?;
            (Outcome::Miss, 0, 0, 0)
        }
    };
    super::super::ImageRows::start_from(images, reused);
    let mut bytes = bytes;
    let restored_bytes = bytes - size_of_val(&tokens[..reused]) as u64;
    let reserve_started = Instant::now();
    session.engine.reserve(tokens.len())?;
    let reserve_ms = reserve_started.elapsed().as_secs_f64() * 1000.;
    let advance = |session: &mut Session<'_>, start, end, emit| {
        if images.is_empty() {
            session.prefill_range(start, &tokens[start..end], emit, Some(&cancelled))
        } else {
            session.engine.prefill_range_media(start, &tokens[start..end], emit, Some(&cancelled), None, images)
        }
    };
    let mut snapshot_page_rows = 0;
    let mut capture = Duration::ZERO;
    let mut captured = 0;
    let mut captured_bytes = 0;
    let mut pos = reused;
    let source_revision = claim
        .as_ref()
        .and_then(|claim| claim.source_revision())
        .filter(|_| reused != 0)
        .unwrap_or(0);
    if let Some(claim) = claim.as_mut().filter(|_| session.engine.can_capture_checkpoint()) {
        let budget = claim.payload_budget(cache);
        let plan = plan_capture_after(
            reused,
            tokens.len(),
            bounds,
            session.engine.prefill_width,
            budget,
            |pos| cache.planned_size(session.engine, pos),
        );
        if restored_inner_level(reused, tokens.len(), bounds, session.engine.prefill_width, budget, |pos| {
            cache.planned_size(session.engine, pos)
        }) {
            claim.keep_source_as_level();
        }
        let end = plan.at;
        log_plan(request_id, reused, tokens.len(), end, budget, cache.planned_size(session.engine, end));
        if end > pos {
            if !advance(session, pos, end, end == tokens.len())? || cancelled()
            {
                return Ok(());
            }
            let time = Instant::now();
            let saved_images = image_prefix(&bounds.images, end);
            let token_bytes = (size_of_val(&tokens[..end]) + size_of_val(saved_images)) as u64;
            let payload = session.engine.checkpoint_size(end) as u64;
            if session.engine.can_capture_checkpoint()
                && ram_allows(cache, payload, request_id)
                && claim.capture(cache, token_bytes, payload, || -> Result<_> {
                let Some((shape, state)) = session.engine.capture_checkpoint(end, &cancelled)?
                else {
                    return Ok(None);
                };
                snapshot_page_rows = shape.dense.pos - shape.dense.dense_rows;
                let metadata = Metadata {
                    tokens: tokens[..end].into(),
                    images: saved_images.into(),
                    mode,
                    patch_cache_key: session.engine.device.patch_cache_key(),
                    shape,
                    ttl: plan.ttl,
                    anchor: plan.anchor,
                    tool_start: None,
                    stored: None,
                    #[cfg(all(feature = "rocm", feature = "iq3"))]
                    draft: None,
                };
                Ok(Some((metadata, state)))
            })? {
                captured = end;
                captured_bytes = payload;
                bytes = token_bytes + payload;
                log_capture(request_id, end, payload, time.elapsed());
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                if !cancelled() {
                    if let Some(charged) =
                        capture_draft(session.engine, claim, cache, end, request_id)?
                    {
                        captured_bytes += charged;
                        bytes += charged;
                    }
                }
            }
            if cancelled() {
                return Ok(());
            }
            capture = time.elapsed();
            pos = end;
        }
    }
    if pos < tokens.len() && !advance(session, pos, tokens.len(), true)? {
        return Ok(());
    }
    if cancelled() {
        return Ok(());
    }
    session.commit_prefill(tokens.len(), tokens.len(), started);
    // Left in `pending` for the caller's `generate`: a sampled turn never waits for an
    // argmax id it would throw away.
    session.pending = Some(session.choose(sampler)?);
    let after = session.engine.cache.full_cap();
    eprintln!("[inkspren] Messages prefix: outcome={} logical={} processed={} request={request_id} restored_page_rows={restored_page_rows} snapshot_page_rows={snapshot_page_rows} snapshot_bytes={bytes} capture_ms={:.3} restore_ms={:.3} source_revision={source_revision} restored={reused} restored_bytes={restored_bytes} captured={captured} captured_bytes={captured_bytes} full_cap_before={before} full_cap_after={after} reserve_ms={reserve_ms:.3} prefill_ms={:.3}",
        outcome.label(), tokens.len(), tokens.len() - reused,
        capture.as_secs_f64() * 1000., restore.as_secs_f64() * 1000., started.elapsed().as_secs_f64() * 1000.);
    Ok(())
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
fn capture_draft(
    engine: &mut Engine,
    claim: &mut RequestClaim,
    cache: &Cache,
    pos: usize,
    request_id: &str,
) -> Result<Option<u64>> {
    let Some(bytes) = engine.draft_checkpoint_bytes(pos) else {
        return Ok(None);
    };
    let started = Instant::now();
    let saved = claim.attach(cache, bytes, |meta| -> Result<bool> {
        match engine.capture_draft_checkpoint(pos) {
            Ok(state) => {
                meta.draft = Some((state, bytes));
                Ok(true)
            }
            Err(error) => {
                super::quantum::fail_if_context_lost(&error);
                super::super::reload::drain(&engine.device.stream)?;
                eprintln!(
                    "[inkspren] Messages draft capture skipped: request={request_id} error={error}"
                );
                Ok(false)
            }
        }
    })?;
    eprintln!(
        "[inkspren] Messages draft capture: request={request_id} rows={} bytes={} elapsed_ms={:.3}",
        if saved { pos } else { 0 },
        if saved { bytes } else { 0 },
        started.elapsed().as_secs_f64() * 1000.
    );
    Ok(saved.then_some(bytes))
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
fn resume_draft(
    engine: &mut Engine,
    pos: usize,
    paired: Option<&(super::super::native_draft::Checkpoint, u64)>,
    request_id: &str,
) -> Result<bool> {
    if engine.device.draft_capacity().is_none() {
        return Ok(true);
    }
    let started = Instant::now();
    if let Some((state, bytes)) = paired {
        match engine.resume_draft_checkpoint(pos, state) {
            Ok(Some(live)) => {
                let mode = if live { "live" } else { "restore" };
                let copied = if live { 0 } else { *bytes };
                eprintln!("[inkspren] Messages draft resume: request={request_id} mode={mode} rows={pos} image_bytes={bytes} imported_image_bytes={copied} elapsed_ms={:.3}",
                    started.elapsed().as_secs_f64() * 1000.);
                return Ok(true);
            }
            Ok(None) => {}
            Err(error) => {
                super::quantum::fail_if_context_lost(&error);
                super::super::reload::drain(&engine.device.stream)?;
                eprintln!(
                    "[inkspren] Messages draft restore skipped: request={request_id} error={error}"
                );
            }
        }
    }
    if engine.seek_draft_empty(pos)? {
        eprintln!(
            "[inkspren] Messages draft resume: request={request_id} mode=seek-empty rows={pos} image_bytes=0 imported_image_bytes=0 elapsed_ms={:.3}",
            started.elapsed().as_secs_f64() * 1000.
        );
        return Ok(true);
    }
    // The target can be restored without taps, but a drafter that needs contiguous
    // full history (DSpark) cannot. Leave the draft owner attached; the caller resets
    // both and prefills cold.
    Ok(false)
}

fn restore(
    session: &mut Session<'_>,
    claim: &mut RequestClaim,
    keep_arena: Option<usize>,
    cancelled: &impl Fn() -> bool,
) -> Result<Option<(Outcome, usize, u64, usize)>> {
    let Some((meta, snapshot)) = claim.checkpoint() else {
        return Ok(Some((Outcome::Miss, 0, 0, 0)));
    };
    let (read, status) = read_snapshot(session, meta, snapshot, keep_arena, cancelled)?;
    match status {
        Restored::Ready => claim.used(),
        Restored::Unreadable => claim.discard(),
        _ => {}
    }
    Ok(read)
}

type Readout = Option<(Outcome, usize, u64, usize)>;

fn read_snapshot(
    session: &mut Session<'_>,
    meta: &Metadata,
    snapshot: &Residence<Checkpoint>,
    request_tokens: Option<usize>,
    cancelled: &impl Fn() -> bool,
) -> Result<(Readout, Restored)> {
    let keep_arena = request_tokens.map(|n| n.saturating_sub(meta.tokens.len()));
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    if session.engine.device.draft_capacity().is_some()
        && meta.draft.is_none()
        && !session.engine.draft_supports_seek_empty()
    {
        return Ok((Some((Outcome::Miss, 0, 0, 0)), Restored::Incompatible));
    }
    let (source, outcome, bytes) = match snapshot {
        Residence::Ram(state) => (Restore::Ram(state), Outcome::Ram, state.bytes() as u64),
        Residence::Disk(file) if meta.stored.is_some() => (Restore::Disk(file), Outcome::Store, file.len_bytes()),
        Residence::Disk(file) => (Restore::Disk(file), Outcome::Disk, file.len_bytes()),
    };
    let started = Instant::now();
    if let (Some(stored), Residence::Disk(file)) = (&meta.stored, snapshot) {
        // A store file is checked whole before anything reaches the device.
        let crc = file.read_checksum();
        if crc.as_ref().ok() != Some(&stored.crc) {
            eprintln!("[store] event=refuse reason=payload_crc file={} error={:?}", stored.name, crc.err());
            let _ = std::fs::remove_file(&stored.path);
            return Ok((Some((Outcome::Unreadable, 0, 0, 0)), Restored::Unreadable));
        }
    }
    let restored = session
        .engine
        .restore_checkpoint(&meta.shape, source, keep_arena, cancelled)?;
    eprintln!("[parking] event=restore source={} rows={} bytes={bytes} result={restored:?} elapsed_ms={:.1}",
        outcome.label(), meta.tokens.len(), started.elapsed().as_secs_f64() * 1000.);
    let read = match restored {
        Restored::Ready => Some((
            outcome,
            meta.tokens.len(),
            bytes + size_of_val(meta.tokens.as_ref()) as u64,
            meta.shape.dense.pos - meta.shape.dense.dense_rows,
        )),
        Restored::NoRoom | Restored::Incompatible => Some((Outcome::ShapeMismatch, 0, 0, 0)),
        Restored::Unreadable => {
            // The device may have received only part of the image.
            session.engine.reset()?;
            Some((Outcome::Unreadable, 0, 0, 0))
        }
        Restored::Cancelled => None,
    };
    Ok((read, restored))
}

pub(super) type RequestClaim = super::parking::Claim<Option<PrefixScope>, Metadata, Checkpoint>;

/// With `--reply-checkpoint`: how far a conversation may grow before a turn saves its prompt end again.
///
/// A turn that continues from a reply's checkpoint normally leaves one of its own, which replaces
/// its prompt end as the place to continue from. The prompt end is then only the fallback for a
/// reply that isn't kept or that the client changes, yet it costs ~0.1 s to save, and stopping
/// the prefill there adds a piece, ~0.3 s however short. So such turns run in one piece, and the
/// fallback is at most this many tokens behind. A turn that reads more than half of it saves its
/// prompt end too: then the piece hardly matters, or earlier replies weren't kept.
fn prompt_end_every() -> usize {
    static EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("INK_PROMPT_END_EVERY").ok().and_then(|value| value.parse().ok()).unwrap_or(8192)
    })
}

/// Whether a turn may leave out its prompt-end checkpoint: it continues from a reply, everything
/// its inner cache marks share is already saved, and one of its `prompt_ends` is near enough.
fn may_skip_prompt_end(
    reused: usize,
    tokens: &[u32],
    bounds: &Boundaries,
    every: usize,
    mut prompt_ends: impl Iterator<Item = usize>,
) -> bool {
    let inner = bounds.marks.split_last().map_or(&[][..], |(_, inner)| inner);
    tokens.len() - reused <= every / 2
        && inner.iter().all(|mark| mark.tokens <= reused)
        && prompt_ends.any(|end| tokens.len() - end <= every)
}

pub(super) struct PlannedPrefix {
    pub reused: usize,
    pub tool_reused: usize,
    pub restored_bytes: u64,
    pub capture: Option<Capture>,
}

#[derive(Clone, Copy)]
pub(super) struct Capture {
    pub at: usize,
    ttl: Option<Ttl>,
    anchor: bool,
    tool_start: Option<usize>,
}

pub(super) fn prepare_claim(
    session: &mut Session<'_>,
    parking: &Cache,
    mut claim: Option<&mut RequestClaim>,
    tokens: &[u32],
    bounds: &Boundaries,
    request_id: &str,
    tool_request: bool,
    cancelled: &impl Fn() -> bool,
) -> Result<Option<PlannedPrefix>> {
    if cancelled() {
        return Ok(None);
    }
    let mut reused = 0;
    let mut tool_reused = 0;
    let mut restored_bytes = 0;
    if let Some(claim) = claim.as_deref_mut() {
        if let Some((meta, snapshot)) = claim.checkpoint() {
            let tool_start = meta.tool_start;
            let (read, status) = read_snapshot(session, meta, snapshot, parking.store.is_some().then_some(tokens.len()), cancelled)?;
            let Some((_, n, bytes, _)) = read else {
                return Ok(None);
            };
            match status {
                Restored::Ready => claim.used(),
                Restored::Unreadable => claim.discard(),
                _ => {}
            }
            reused = n;
            if n != 0 {
                tool_reused = tool_start.map_or(0, |start| n - start);
            }
            restored_bytes = bytes - size_of_val(&tokens[..n]) as u64;
        }
    }
    if cancelled() {
        return Ok(None);
    }
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    if reused != 0 {
        let paired = claim.as_ref().and_then(|claim| claim.checkpoint())
            .and_then(|(meta, _)| meta.draft.as_ref());
        if !resume_draft(session.engine, reused, paired, request_id)? {
            session.engine.reset()?;
            reused = 0;
            tool_reused = 0;
            restored_bytes = 0;
        }
    }
    session.engine.reserve(tokens.len())?;
    let capture = claim.filter(|_| {
        !tool_request && tool_reused == 0 && session.engine.can_capture_checkpoint()
    }).and_then(|claim| {
        let budget = claim.payload_budget(parking);
        let plan = plan_capture_after(
            reused,
            tokens.len(),
            bounds,
            session.engine.prefill_width,
            budget,
            |pos| parking.planned_size(session.engine, pos),
        );
        if restored_inner_level(reused, tokens.len(), bounds, session.engine.prefill_width, budget, |pos| {
            parking.planned_size(session.engine, pos)
        }) {
            claim.keep_source_as_level();
        }
        let skip = plan.at > reused
            && claim.restored_reply(parking)
            && may_skip_prompt_end(
                reused,
                tokens,
                bounds,
                prompt_end_every(),
                claim.prompt_ends(parking).filter(|meta| strict_match(&meta.tokens, tokens)).map(|meta| meta.tokens.len()),
            );
        log_plan(request_id, reused, tokens.len(), if skip { 0 } else { plan.at }, budget, parking.planned_size(session.engine, plan.at));
        (plan.at > reused && !skip).then_some(plan)
    });
    session.pos = reused;
    Ok(Some(PlannedPrefix {
        reused,
        tool_reused,
        restored_bytes,
        capture,
    }))
}

pub(super) fn capture_claim(
    session: &mut Session<'_>,
    parking: &mut Cache,
    claim: &mut RequestClaim,
    tokens: &[u32],
    images: &[ImageIdentity],
    capture: Capture,
    request_id: &str,
    cancelled: &impl Fn() -> bool,
) -> Result<bool> {
    if !session.engine.can_capture_checkpoint() {
        return Ok(false);
    }
    let end = capture.at;
    let saved_images = image_prefix(images, end);
    let token_bytes = (size_of_val(&tokens[..end]) + size_of_val(saved_images)) as u64;
    let payload = session.engine.checkpoint_size(end) as u64;
    let mode = session.engine.guidance();
    let patch_cache_key = session.engine.device.patch_cache_key();
    if !ram_allows(parking, payload, request_id) {
        return Ok(false);
    }
    let started = Instant::now();
    let captured = claim.capture(parking, token_bytes, payload, || -> Result<_> {
        let Some((shape, state)) = session.engine.capture_checkpoint(end, cancelled)? else {
            return Ok(None);
        };
        Ok(Some((
            Metadata {
                tokens: tokens[..end].into(),
                images: saved_images.into(),
                mode,
                patch_cache_key,
                shape,
                ttl: capture.ttl,
                anchor: capture.anchor,
                tool_start: capture.tool_start,
                stored: None,
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                draft: None,
            },
            state,
        )))
    })?;
    if captured {
        log_capture(request_id, end, payload, started.elapsed());
    } else {
        eprintln!("[parking] event=capture_skipped reason=budget request={request_id} at={end} bytes={payload} budget={}", claim.payload_budget(parking));
    }
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    if captured && !cancelled() {
        let with_draft = session.engine.device.draft_capacity().is_some();
        let draft = capture_draft(session.engine, claim, parking, end, request_id)?;
        if capture.tool_start.is_some() && with_draft && draft.is_none() {
            return Ok(false);
        }
    }
    Ok(captured)
}

/// Loads the store before the first prompt is rendered, so that conversations saved by an
/// earlier run keep the tokens of their replies (`--reply-checkpoint`).
pub(super) fn learn_replies(
    cache: &mut Cache,
    engine: &Engine,
    mut learn: impl FnMut(&[u32]),
) {
    let Some(store) = cache.store.as_mut().filter(|store| !store.loaded()) else {
        return;
    };
    store.load(|| engine.store_compat());
    store.prompts().for_each(&mut learn);
}

/// Saves the state after a finished reply (`--reply-checkpoint`): `tokens` is the prompt and
/// every generated token the state holds.
pub(super) fn capture_reply(
    session: &mut Session<'_>,
    cache: &mut Cache,
    slot: ReplySlot,
    tokens: &[u32],
    bounds: &Boundaries,
    request_id: &str,
    at: Duration,
) -> Result<bool> {
    let end = tokens.len();
    if session.pos != end || !session.engine.can_capture_checkpoint() {
        return Ok(false);
    }
    let payload = session.engine.checkpoint_size(end) as u64;
    if !ram_allows(cache, payload, request_id) {
        return Ok(false);
    }
    let mode = session.engine.guidance();
    let patch_cache_key = session.engine.device.patch_cache_key();
    let metadata_bytes = (size_of_val(tokens) + size_of_val(&*bounds.images)) as u64;
    let started = Instant::now();
    let saved = cache.parking.publish_reply(slot, metadata_bytes, payload, at, || -> Result<_> {
        let Some((shape, state)) = session.engine.capture_checkpoint(end, &|| false)? else {
            return Ok(None);
        };
        Ok(Some((
            Metadata {
                tokens: tokens.into(),
                images: (&*bounds.images).into(),
                mode,
                patch_cache_key,
                shape,
                ttl: bounds.marks.last().map(|mark| mark.ttl),
                anchor: false,
                tool_start: None,
                stored: None,
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                draft: None,
            },
            state,
        )))
    })?;
    if saved {
        log_capture(request_id, end, payload, started.elapsed());
    }
    Ok(saved)
}

fn log_plan(request_id: &str, reused: usize, tokens: usize, at: usize, budget: u64, bytes: usize) {
    eprintln!("[parking] event=plan request={request_id} reused={reused} tokens={tokens} at={at} estimate_bytes={bytes} budget={budget}");
}

fn log_capture(request_id: &str, at: usize, bytes: u64, elapsed: Duration) {
    eprintln!("[parking] event=capture request={request_id} at={at} bytes={bytes} elapsed_ms={:.1} mem_available={}",
        elapsed.as_secs_f64() * 1000., mem_available().unwrap_or(0));
}

pub(super) fn claim(
    cache: &mut Cache,
    access: PrefixAccess,
    tokens: &[u32],
    bounds: &Boundaries,
    engine: &Engine,
    tool_lookup: bool,
) -> Option<RequestClaim> {
    let hint = match access {
        PrefixAccess::Headerless => None,
        PrefixAccess::Scoped(hint) => Some(hint),
        PrefixAccess::Cold => return None,
    };
    let hint_bytes = hint.as_ref().map_or(0, PrefixScope::bytes);
    let mode = engine.guidance();
    let patch_cache_key = engine.device.patch_cache_key();
    let cap = bounds.marks.last().map_or(tokens.len(), |b| b.tokens);
    import(cache, tokens, bounds, engine, cap);
    let score = |saved_hint: &Option<PrefixScope>, meta: &Metadata| {
        match_score(
            &meta.tokens,
            tokens,
            mode == meta.mode
                && patch_cache_key == meta.patch_cache_key
                && meta.tokens.len() <= cap
                && meta.tool_start.is_none_or(|start| tool_lookup && bounds.tool_bodies.iter()
                    .any(|body| body.contains_cut(start, meta.tokens.len())))
                && *meta.images == *image_prefix(&bounds.images, meta.tokens.len())
                && engine.checkpoint_compatible(&meta.shape),
            hint.is_some() && hint == *saved_hint,
        )
    };
    Some(if hint.is_some() {
        cache.claim_by(hint.clone(), hint_bytes, score)
    } else {
        cache.claim_distinct(None, hint_bytes, score)
    })
}

pub(super) fn has_tool_cut(cache: &Cache, tokens: &[u32], start: usize, patch_cache_key: u64) -> bool {
    cache.any(|meta| {
        meta.tool_start == Some(start)
            && meta.patch_cache_key == patch_cache_key
            && meta.tokens.as_ref() == tokens
    })
}

pub(super) fn pack_cut(
    session: &mut Session<'_>,
    cache: &mut Cache,
    tokens: &[u32],
    start: usize,
    ttl: Option<Ttl>,
    at: Duration,
) -> Result<bool> {
    let patch_cache_key = session.engine.device.patch_cache_key();
    let mut claim = cache.claim_distinct(None, 0, |_, meta| {
        (meta.tool_start == Some(start)
            && meta.patch_cache_key == patch_cache_key
            && meta.tokens.as_ref() == tokens)
            .then_some(())
    });
    if claim.checkpoint().is_some() {
        return Ok(false);
    }
    let capture = Capture { at: tokens.len(), ttl, anchor: false, tool_start: Some(start) };
    if !capture_claim(session, cache, &mut claim, tokens, &[], capture, "tool-pack", &|| false)? {
        return Ok(false);
    }
    Ok(claim.complete(cache, at))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prefix_through_an_image_binds_its_position_and_payload() {
        let a = [ImageIdentity { start: 3, digest: [1; 32] }];
        let b = [ImageIdentity { start: 3, digest: [2; 32] }];
        assert_eq!(image_prefix(&a, 3), image_prefix(&b, 3));
        assert_ne!(image_prefix(&a, 4), image_prefix(&b, 4));
        assert_ne!(image_prefix(&a, 4), image_prefix(&[], 4));
    }

    #[test]
    fn a_hit_requires_strict_canonical_extension_and_compatibility() {
        let saved = [1, 127, 13];
        assert_eq!(match_score(&saved, &[1, 127, 13, 6], false, true), None);
        assert_eq!(match_score(&saved, &saved, true, true), None);
        assert_eq!(match_score(&saved, &[1, 127, 14, 6], true, true), None);
        assert_eq!(match_score(&saved, &[0, 1, 127, 13, 6], true, true), None);
        assert_eq!(
            match_score(&saved, &[1, 127, 13, 6], true, false),
            Some((3, false))
        );
    }

    #[test]
    fn marked_capture_aligns_down_and_never_overruns_the_last_mark() {
        use inkspren_serve::cache_control::Ttl;
        let bounds = [
            Bound {
                tokens: 530,
                ttl: Ttl::OneHour,
            },
            Bound {
                tokens: 790,
                ttl: Ttl::FiveMinutes,
            },
        ];
        assert_eq!(
            capture_boundary(1000, &bounds, 128, 9000, |_| 0),
            (768, Some(Ttl::FiveMinutes))
        );
        assert_eq!(
            capture_boundary(1000, &bounds, 128, 2400, |_| 0),
            (512, Some(Ttl::OneHour))
        );
        assert_eq!(
            capture_boundary(790, &bounds, 128, 9000, |_| 0),
            (768, Some(Ttl::FiveMinutes))
        );
        assert_eq!(
            capture_boundary(1000, &bounds[..1], 128, 9000, |_| 0),
            (512, Some(Ttl::OneHour))
        );
        assert_eq!(
            capture_boundary(
                1000,
                &[Bound {
                    tokens: 0,
                    ttl: Ttl::FiveMinutes
                }],
                128,
                9000,
                |_| 0
            ),
            (0, None)
        );
    }

    #[test]
    fn checkpoint_plan_prefers_complete_turns_and_keeps_marker_bounds() {
        let mut bounds = Boundaries {
            marks: vec![],
            turns: vec![531, 793, 1049],
            tool_bodies: vec![],
            images: Vec::new(),
        };
        let full = plan_capture(1049, &bounds, 128, 8192, |_| 0);
        assert_eq!((full.at, full.anchor, full.ttl), (1049, true, None));
        let earlier = plan_capture(1049, &bounds, 128, 3500, |_| 0);
        assert_eq!((earlier.at, earlier.anchor), (793, true));
        bounds.turns[0] = 400;
        let partial = plan_capture(1049, &bounds, 128, 2120, |_| 0);
        assert_eq!((partial.at, partial.anchor), (512, false));
        bounds.marks.push(Bound {
            tokens: 800,
            ttl: Ttl::OneHour,
        });
        let marked = plan_capture(1049, &bounds, 128, 8192, |_| 0);
        assert_eq!(
            (marked.at, marked.anchor, marked.ttl),
            (768, true, Some(Ttl::OneHour))
        );
    }

    #[test]
    fn checkpoint_plan_seeds_the_shared_marker_before_following_the_conversation() {
        // System/tools marker, an append-only history marker, and the conversation end.
        let bounds = Boundaries {
            marks: vec![
                Bound { tokens: 700, ttl: Ttl::OneHour },
                Bound { tokens: 2000, ttl: Ttl::OneHour },
                Bound { tokens: 3000, ttl: Ttl::FiveMinutes },
            ],
            turns: vec![],
            tool_bodies: vec![],
            images: Vec::new(),
        };
        let plan = |reused| {
            let p = plan_capture_after(reused, 3100, &bounds, 128, 1 << 20, |_| 0);
            (p.at, p.anchor, p.ttl)
        };
        // Nothing restored: checkpoint the shared system prefix first.
        assert_eq!(plan(0), (640, true, Some(Ttl::OneHour)));
        // System prefix restored (or an older, shorter history): extend to this history.
        assert_eq!(plan(640), (1920, true, Some(Ttl::OneHour)));
        assert_eq!(plan(1792), (1920, true, Some(Ttl::OneHour)));
        // History already restored (a continuation, or no new history): follow to the end.
        assert_eq!(plan(1920), (2944, true, Some(Ttl::FiveMinutes)));
        // Restores at an inner marker are levels; the conversation end and other points are not.
        let level = |reused| restored_inner_level(reused, 3100, &bounds, 128, 1 << 20, |_| 0);
        assert!(level(640) && level(1920));
        assert!(!level(0) && !level(1792) && !level(2944));
        // A single marker behaves exactly like plan_capture.
        let single = Boundaries { marks: bounds.marks[..1].to_vec(), ..bounds };
        assert_eq!(plan_capture_after(0, 3100, &single, 128, 1 << 20, |_| 0).at, 640);
        assert!(!restored_inner_level(640, 3100, &single, 128, 1 << 20, |_| 0));
    }

    #[test]
    #[ignore = "requires the canonical GGUF; uses CPU tokenizer, no engine or GPU"]
    fn real_tokenizer_canonical_fork_turns() -> std::result::Result<(), Box<dyn std::error::Error>> {
        use super::super::{encode_request, Protocol, Request, Tokenizer, Turn};
        let g = inkspren_core::gguf::Gguf::open(&std::env::var("INK_TEST_MODEL")?)?;
        let tk = Tokenizer::load(&g);
        let protocol = Protocol::load(&tk)?;
        let user = "Read the sealed record: Indigo-39, transfer at Rowan Annex. ".repeat(80);
        let request = |prompt: &str, branch: Option<&str>| {
            let mut request = Request {
                effort: None,
                sampling: inkspren_serve::Sampling::default(),
                system: Some("Use the recorded value.".into()),
                messages: vec![Turn::User(prompt.into())],
                tools: vec![],
                max_tokens: 32,
                prefix_access: Default::default(),
                cache_marks: vec![],
            };
            if let Some(branch) = branch {
                request.messages.extend([
                    Turn::Assistant {
                        thinking: String::new(),
                        text: "The record is Indigo-39.".into(),
                        calls: vec![],
                    },
                    Turn::User(branch.into()),
                ]);
            }
            request
        };
        let encode = |request: &Request| -> std::result::Result<_, Box<dyn std::error::Error>> {
            let (ids, bounds) = encode_request(&protocol, &tk, request, "none")
                .map_err(|_| "prompt encoding failed")?;
            let rendered = super::super::vision::Vision::default().prompt(
                &protocol, &tk, request, "none", None,
            ).map_err(|_| "text-only prompt unexpectedly needed a projector")?;
            assert_eq!(rendered.tokens, ids);
            assert_eq!(rendered.bounds.turns, bounds.turns);
            assert!(rendered.images.is_empty() && rendered.bounds.images.is_empty());
            Ok((ids, bounds))
        };
        let (root, root_bounds) = encode(&request(&user, None))?;
        let (parent, parent_bounds) = encode(&request(&user, Some("Use Rowan Annex.")))?;
        let (child, child_bounds) = encode(&request(&user, Some("Use Larch Quay instead.")))?;
        let (other, _) = encode(&request(
            &user.replacen("sealed", "open", 1),
            Some("Use Rowan Annex."),
        ))?;
        assert!(root.len() > 512);
        assert_eq!(root_bounds.turns, vec![root.len()]);
        assert_eq!(parent_bounds.turns[0], root.len());
        assert_eq!(parent_bounds.turns[..2], child_bounds.turns[..2]);
        assert_eq!(parent[parent_bounds.turns[1] - 1], protocol.eos);
        assert_eq!(parent.last(), Some(&protocol.end_message));
        assert!(strict_match(&root, &parent) && strict_match(&root, &child));
        assert!(!strict_match(&parent, &child) && !strict_match(&root, &other));
        assert_eq!(
            plan_capture(root.len(), &root_bounds, 256, 512 << 20, |_| 0).at,
            root.len()
        );
        Ok(())
    }

    #[test]
    fn a_turn_after_a_reply_skips_its_prompt_end_while_an_earlier_one_is_near() {
        let marks = |ends: &[usize]| Boundaries {
            marks: ends.iter().map(|&tokens| Bound { tokens, ttl: Ttl::OneHour }).collect(),
            turns: Vec::new(),
            tool_bodies: Vec::new(),
            images: Vec::new(),
        };
        let tokens = vec![0; 10_000];
        let skip = |reused, ends: &[usize], every, saved: &[usize]| {
            may_skip_prompt_end(reused, &tokens, &marks(ends), every, saved.iter().copied())
        };
        assert!(skip(9_000, &[1_000, 9_990], 8192, &[1_000, 2_000]));
        assert!(!skip(9_000, &[1_000, 9_990], 8192, &[1_000])); // the fallback is too far behind
        assert!(!skip(9_000, &[1_000, 9_990], 8192, &[])); // or missing
        assert!(!skip(5_000, &[1_000, 9_990], 8192, &[4_000])); // a long read
        assert!(!skip(9_000, &[9_500, 9_990], 8192, &[8_000])); // a shared level isn't saved yet
        assert!(!skip(9_000, &[1_000, 9_990], 0, &[8_000])); // switched off
    }

    #[test]
    fn aligned_boundary_leaves_suffix_and_counts_token_key() {
        let budget = 512 << 20;
        assert_eq!(boundary(512, 16, budget, |_| 0), 0);
        assert_eq!(boundary(513, 16, budget, |_| 0), 512);
        assert_eq!(boundary(1024, 16, budget, |_| 0), 1008);
        assert_eq!(
            boundary(4096, 16, budget, |n| budget as usize - 4096 + n * 4),
            512
        );
        assert_eq!(boundary(4096, 16, budget, |_| budget as usize), 0);
    }
}

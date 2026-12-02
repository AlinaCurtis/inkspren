use super::parking::{Parking, Payload, Residence};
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
            Self::Unreadable => "unreadable",
        }
    }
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
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    draft: Option<(super::super::native_draft::Checkpoint, u64)>,
}

impl Payload for Checkpoint {
    fn bytes(&self) -> u64 {
        self.bytes() as u64
    }
    fn write_disk(&self, out: &mut PageBacking) -> std::io::Result<()> {
        self.write_parked(out)
    }
}

pub(super) type Cache = Parking<Option<PrefixScope>, Metadata, Checkpoint>;

pub(super) fn cache(limits: Limits) -> Cache {
    Parking::new(limits)
}

pub(super) fn maintain(cache: &mut Cache, now: Duration) {
    cache.expire(now, |m| m.ttl.map(|ttl| ttl.duration()));
    cache.maintain(now);
}

pub(super) fn next_deadline(cache: &Cache) -> Option<Duration> {
    cache
        .next_deadline()
        .into_iter()
        .chain(cache.next_expiry(|m| m.ttl.map(|ttl| ttl.duration())))
        .min()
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
        Some(claim) => restore(session, claim, &cancelled)?,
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
        let plan = plan_capture_after(
            reused,
            tokens.len(),
            bounds,
            session.engine.prefill_width,
            claim.payload_budget(cache),
            |pos| session.engine.checkpoint_size(pos),
        );
        let end = plan.at;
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
                    #[cfg(all(feature = "rocm", feature = "iq3"))]
                    draft: None,
                };
                Ok(Some((metadata, state)))
            })? {
                captured = end;
                captured_bytes = payload;
                bytes = token_bytes + payload;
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
    cancelled: &impl Fn() -> bool,
) -> Result<Option<(Outcome, usize, u64, usize)>> {
    let Some((meta, snapshot)) = claim.checkpoint() else {
        return Ok(Some((Outcome::Miss, 0, 0, 0)));
    };
    let (read, status) = read_snapshot(session, meta, snapshot, cancelled)?;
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
    cancelled: &impl Fn() -> bool,
) -> Result<(Readout, Restored)> {
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    if session.engine.device.draft_capacity().is_some()
        && meta.draft.is_none()
        && !session.engine.draft_supports_seek_empty()
    {
        return Ok((Some((Outcome::Miss, 0, 0, 0)), Restored::Incompatible));
    }
    let (source, outcome, bytes) = match snapshot {
        Residence::Ram(state) => (Restore::Ram(state), Outcome::Ram, state.bytes() as u64),
        Residence::Disk(file) => (Restore::Disk(file), Outcome::Disk, file.len_bytes()),
    };
    let restored = session
        .engine
        .restore_checkpoint(&meta.shape, source, cancelled)?;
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
            let (read, status) = read_snapshot(session, meta, snapshot, cancelled)?;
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
    #[cfg(not(all(feature = "rocm", feature = "iq3")))]
    let _ = request_id;
    session.engine.reserve(tokens.len())?;
    let capture = claim.filter(|_| {
        !tool_request && tool_reused == 0 && session.engine.can_capture_checkpoint()
    }).and_then(|claim| {
        let plan = plan_capture_after(
            reused,
            tokens.len(),
            bounds,
            session.engine.prefill_width,
            claim.payload_budget(parking),
            |pos| session.engine.checkpoint_size(pos),
        );
        (plan.at > reused).then_some(plan)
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
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                draft: None,
            },
            state,
        )))
    })?;
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    if captured && !cancelled() {
        let with_draft = session.engine.device.draft_capacity().is_some();
        let draft = capture_draft(session.engine, claim, parking, end, request_id)?;
        if capture.tool_start.is_some() && with_draft && draft.is_none() {
            return Ok(false);
        }
    }
    #[cfg(not(all(feature = "rocm", feature = "iq3")))]
    let _ = request_id;
    Ok(captured)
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
        // A single marker behaves exactly like plan_capture.
        let single = Boundaries { marks: bounds.marks[..1].to_vec(), ..bounds };
        assert_eq!(plan_capture_after(0, 3100, &single, 128, 1 << 20, |_| 0).at, 640);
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
                &protocol, &tk, request, "none",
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

use super::Session;
use inkspren_core::runtime::{InferenceSession, Stats};
use inkspren_core::sampler::Sampler;
use inkspren_serve::media::Part;
use inkspren_serve::tools::Turn;
use inkspren_serve::{Failure, Outcome, Output, Reply, Request, Serialized};
use crate::Result;
use inkspren_core::{effort_str, Opts, Tokenizer};

#[cfg(feature = "cartridge")]
mod cartridge_store;
mod concurrent;
pub(crate) mod concurrent_state;
mod parking;
mod store;
mod prefix;
mod quantum;
mod replies;
mod runaway;
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) mod sharing;
mod signal;
mod tool_codec;
mod tool_prefix;
mod vision;

struct Protocol {
    system: u32,
    user: u32,
    model: u32,
    tool: u32,
    tool_error: u32,
    text: u32,
    thinking: u32,
    xml: u32,
    invoke: u32,
    end_message: u32,
    eos: u32,
}

impl Protocol {
    fn load(tk: &Tokenizer) -> Result<Self> {
        let special = |name: &'static str| -> Result<u32> {
            match tk.encode(name, true).as_slice() {
                &[id] if tk.is_special(id) => Ok(id),
                _ => Err(crate::ServeGpuError::MissingSpecialToken { name }.into()),
            }
        };
        let eos = special("<|content_model_end_sampling|>")?;
        if eos != tk.eos {
            return Err(crate::ServeGpuError::EosTokenMismatch.into());
        }
        Ok(Self {
            system: special("<|message_system|>")?,
            user: special("<|message_user|>")?,
            model: special("<|message_model|>")?,
            tool: special("<|message_tool|>")?,
            tool_error: special("<|content_tool_error|>")?,
            text: special("<|content_text|>")?,
            thinking: special("<|content_thinking|>")?,
            xml: special("<|content_xml|>")?,
            invoke: special("<|content_invoke_tool_json|>")?,
            end_message: special("<|end_message|>")?,
            eos,
        })
    }

    // The model supplies its own role and content headers at generation time.
    #[cfg(test)]
    fn prompt_with_marks(
        &self,
        request: &Request,
        effort: &str,
        encode_text: impl FnMut(&str) -> std::result::Result<Vec<u32>, Failure>,
        measure: impl FnMut(&str, &[u32], usize) -> usize,
    ) -> std::result::Result<(Vec<u32>, prefix::Boundaries), Failure> {
        self.render_prompt(request, effort, encode_text, measure, |_, _| {
            Err(Failure::Invalid("image input requires a vision backend".into()))
        }, None)
    }

    fn render_prompt(
        &self,
        request: &Request,
        effort: &str,
        mut encode_text: impl FnMut(&str) -> std::result::Result<Vec<u32>, Failure>,
        mut measure: impl FnMut(&str, &[u32], usize) -> usize,
        mut stage_image: impl FnMut(&mut Vec<u32>, &inkspren_serve::media::Image) -> std::result::Result<(), Failure>,
        replies: Option<&replies::Replies>,
    ) -> std::result::Result<(Vec<u32>, prefix::Boundaries), Failure> {
        use inkspren_serve::cache_control::Site;
        let mut tokens = Vec::new();
        let mut bounds: Vec<_> = request
            .cache_marks
            .iter()
            .filter(|mark| mark.site == Site::NoContent)
            .map(|mark| prefix::Bound {
                tokens: 0,
                ttl: mark.ttl,
            })
            .collect();
        let mut tool_ends = Vec::new();
        let declarations = (!request.tools.is_empty()).then(|| {
            tool_codec::declarations(&request.tools, |i, end| {
                if request.cache_marks.iter().any(|m| m.site == Site::Tool(i)) {
                    tool_ends.push((i, end));
                }
            })
        });
        let mut tool_bodies = Vec::new();
        let mut message = |tokens: &mut Vec<u32>,
                           bounds: &mut Vec<prefix::Bound>,
                           role,
                           name: Option<&str>,
                           kind,
                           content: &str,
                           site: Option<Site>,
                           image: Option<&inkspren_serve::media::Image>|
         -> std::result::Result<(), Failure> {
            tokens.push(role);
            if let Some(name) = name {
                tokens.extend(encode_text(name)?);
            }
            if let Some(image) = image {
                stage_image(tokens, image)?;
                tokens.push(self.end_message);
                return Ok(());
            }
            tokens.push(kind);
            let encoded = encode_text(content)?;
            for mark in &request.cache_marks {
                let end = match (mark.site, site, kind) {
                    (Site::Tool(i), None, k) if k == self.xml => {
                        tool_ends.iter().find(|(j, _)| *j == i).map(|(_, end)| *end)
                    }
                    (Site::Call(..), Some(site), _) if site == mark.site => Some(content.len()),
                    (s, Some(site), _) if s == site => Some(mark.end),
                    _ => None,
                };
                if let Some(end) = end {
                    bounds.push(prefix::Bound {
                        tokens: tokens.len() + measure(content, &encoded, end),
                        ttl: mark.ttl,
                    });
                }
            }
            if role == self.tool && kind == self.text {
                if let Some(Site::Text(turn)) = site {
                    tool_bodies.push(tool_prefix::Body {
                        turn,
                        start: tokens.len(),
                        end: tokens.len() + encoded.len(),
                    });
                }
            }
            tokens.extend(encoded);
            tokens.push(self.end_message);
            Ok(())
        };
        if let Some(text) = &declarations {
            message(
                &mut tokens,
                &mut bounds,
                self.system,
                Some("tool_declare"),
                self.xml,
                text,
                None,
                None,
            )?;
        }
        if let Some(system) = &request.system {
            message(
                &mut tokens,
                &mut bounds,
                self.system,
                None,
                self.text,
                system,
                Some(Site::System),
                None,
            )?;
        }
        let request_effort = request.effort.as_deref().map(effort_str);
        let effort = request_effort.as_deref().unwrap_or(effort);
        let effort_message = format!("Thinking effort level: {effort}");
        message(
            &mut tokens,
            &mut bounds,
            self.system,
            None,
            self.text,
            &effort_message,
            None,
            None,
        )?;
        let mut turns = Vec::new();
        let mut hashed = replies::Cursor::default();
        for (i, turn) in request.messages.iter().enumerate() {
            let site = Some(Site::Text(i));
            match turn {
                Turn::User(text) => message(
                    &mut tokens,
                    &mut bounds,
                    self.user,
                    None,
                    self.text,
                    text,
                    site,
                    None,
                )?,
                Turn::UserMedia(parts) | Turn::ResultMedia { parts, .. } => {
                    let (role, name, kind) = match turn {
                        Turn::ResultMedia { name, is_error, .. } => (
                            self.tool, Some(name.as_str()),
                            if *is_error { self.tool_error } else { self.text },
                        ),
                        _ => (self.user, None, self.text),
                    };
                    for (j, part) in parts.iter().enumerate() {
                        let (text, image) = match part {
                            Part::Text(text) => (text.as_str(), None),
                            Part::Image(image) => ("", Some(image)),
                        };
                        message(&mut tokens, &mut bounds, role, name, kind, text, None, image)?;
                        bounds.extend(request.cache_marks.iter().filter_map(|mark| {
                            (mark.site == Site::MediaPart(i, j)).then_some(prefix::Bound {
                                tokens: tokens.len(),
                                ttl: mark.ttl,
                            })
                        }));
                    }
                }
                Turn::Assistant {
                    thinking,
                    text,
                    calls,
                } => {
                    let (start, marked) = (tokens.len(), bounds.len());
                    if !thinking.is_empty() {
                        message(
                            &mut tokens,
                            &mut bounds,
                            self.model,
                            None,
                            self.thinking,
                            thinking,
                            None,
                            None,
                        )?;
                    }
                    if !text.is_empty() || (calls.is_empty() && thinking.is_empty()) {
                        message(
                            &mut tokens,
                            &mut bounds,
                            self.model,
                            None,
                            self.text,
                            text,
                            site,
                            None,
                        )?;
                    } else {
                        for mark in request
                            .cache_marks
                            .iter()
                            .filter(|mark| Some(mark.site) == site)
                        {
                            bounds.push(prefix::Bound {
                                tokens: tokens.len(),
                                ttl: mark.ttl,
                            });
                        }
                    }
                    for (j, call) in calls.iter().enumerate() {
                        message(
                            &mut tokens,
                            &mut bounds,
                            self.model,
                            Some(&call.name),
                            self.invoke,
                            &tool_codec::invocation(call),
                            Some(Site::Call(i, j)),
                            None,
                        )?;
                    }
                    tokens.push(self.eos);
                    // `--reply-checkpoint`: a reply this server generated keeps its own tokens.
                    if let Some(reply) = replies.and_then(|r| r.recall(&mut hashed, &tokens, start)) {
                        tokens.truncate(start);
                        tokens.extend_from_slice(reply);
                        for bound in &mut bounds[marked..] {
                            bound.tokens = tokens.len() - 1;
                        }
                    }
                }
                Turn::Result { name, text, is_error } => {
                    message(
                        &mut tokens,
                        &mut bounds,
                        self.tool,
                        Some(name),
                        if *is_error { self.tool_error } else { self.text },
                        text,
                        site,
                        None,
                    )?;
                }
            }
            turns.push(tokens.len());
        }
        Ok((
            tokens,
            prefix::Boundaries {
                marks: bounds,
                turns,
                tool_bodies,
                images: Vec::new(),
            },
        ))
    }

    #[cfg(test)]
    fn prompt(
        &self,
        request: &Request,
        effort: &str,
        encode_text: impl FnMut(&str) -> std::result::Result<Vec<u32>, Failure>,
    ) -> std::result::Result<Vec<u32>, Failure> {
        self.prompt_with_marks(request, effort, encode_text, |_, _, _| unreachable!())
            .map(|(tokens, _)| tokens)
    }

    fn reply(
        &self,
        mut decoder: tool_codec::Decoder<'_>,
        stats: Stats,
        pending: Option<u32>,
        emit: impl FnMut(tool_codec::EmitKind, &str) -> bool,
    ) -> std::result::Result<Reply, Failure> {
        // `--tool-recovery`: a call cut off at the cap goes back as a call, not `max_tokens`.
        let capped = pending != Some(self.eos) && !decoder.recover_cut_call();
        let (text, calls) = decoder.finish(capped, emit)?;
        Ok(Reply {
            text,
            calls,
            input_tokens: stats.prompt_tokens,
            output_tokens: stats.gen_tokens,
            capped,
            serialized: Serialized::default(),
        })
    }
}

// Only complete tokens in the canonical encoding may lie before the mark.
fn token_prefix<'t>(
    text: &str,
    ids: &[u32],
    limit: usize,
    mut decode: impl FnMut(u32) -> &'t [u8],
) -> usize {
    if limit == text.len() {
        return ids.len();
    }
    let mut remaining = &text.as_bytes()[..limit];
    ids.iter()
        .take_while(|&&id| {
            let bytes = decode(id);
            if let Some(rest) = remaining.strip_prefix(bytes) {
                remaining = rest;
                true
            } else {
                false
            }
        })
        .count()
}

#[derive(Default)]
struct ThinkingStream {
    active: bool,
    carry: Vec<u8>,
    scratch: String,
}

impl ThinkingStream {
    fn boundary(&mut self, active: bool, emit: impl FnOnce(&str) -> bool) -> bool {
        self.active = active;
        if self.carry.is_empty() {
            return true;
        }
        self.carry.clear();
        emit("\u{fffd}")
    }

    fn push<'t>(&mut self, decode: impl FnOnce() -> &'t [u8], emit: impl FnOnce(&str) -> bool) -> bool {
        if !self.active {
            return true;
        }
        if self.carry.is_empty() {
            return self.chunks(decode(), emit);
        }
        self.carry.extend_from_slice(decode());
        let repaired = std::mem::take(&mut self.carry);
        self.chunks(&repaired, emit)
    }

    fn chunks(&mut self, bytes: &[u8], emit: impl FnOnce(&str) -> bool) -> bool {
        self.scratch.clear();
        let mut chunks = bytes.utf8_chunks().peekable();
        while let Some(chunk) = chunks.next() {
            self.scratch.push_str(chunk.valid());
            let invalid = chunk.invalid();
            if invalid.is_empty() {
                continue;
            }
            if chunks.peek().is_none()
                && std::str::from_utf8(invalid).is_err_and(|err| err.error_len().is_none())
            {
                self.carry.extend_from_slice(invalid);
            } else {
                self.scratch.push('\u{fffd}');
            }
        }
        self.scratch.is_empty() || emit(&self.scratch)
    }
}

#[derive(Default)]
struct VisibleText {
    active: bool,
    // A trailing incomplete UTF-8 scalar is at most three bytes.
    carry: Vec<u8>,
    text: String,
}

impl VisibleText {
    fn boundary(&mut self, active: bool, emit: impl FnOnce(&str) -> bool) -> bool {
        self.active = active;
        if self.carry.is_empty() {
            return true;
        }
        self.carry.clear();
        self.text.push('�');
        emit("�")
    }

    fn push_text(&mut self, text: &str, emit: impl FnOnce(&str) -> bool) -> bool {
        if text.is_empty() {
            return true;
        }
        self.text.push_str(text);
        emit(text)
    }

    fn push<'t>(&mut self, decode: impl FnOnce() -> &'t [u8], emit: impl FnOnce(&str) -> bool) -> bool {
        if !self.active {
            return true;
        }
        if self.carry.is_empty() {
            return self.chunks(decode(), emit);
        }
        self.carry.extend_from_slice(decode());
        let repaired = std::mem::take(&mut self.carry);
        self.chunks(&repaired, emit)
    }

    fn chunks(&mut self, bytes: &[u8], emit: impl FnOnce(&str) -> bool) -> bool {
        let start = self.text.len();
        let mut chunks = bytes.utf8_chunks().peekable();
        while let Some(chunk) = chunks.next() {
            self.text.push_str(chunk.valid());
            let invalid = chunk.invalid();
            if invalid.is_empty() {
                continue;
            }
            // Only an incomplete suffix can be repaired by a later token.
            if chunks.peek().is_none()
                && std::str::from_utf8(invalid).is_err_and(|err| err.error_len().is_none())
            {
                self.carry.extend_from_slice(invalid);
            } else {
                self.text.push('\u{fffd}');
            }
        }
        start == self.text.len() || emit(&self.text[start..])
    }
}

#[cfg(test)]
fn encode_request(
    protocol: &Protocol,
    tk: &Tokenizer,
    request: &Request,
    effort: &str,
) -> std::result::Result<(Vec<u32>, prefix::Boundaries), Failure> {
    protocol.prompt_with_marks(
        request,
        effort,
        |text| encode_text(tk, text),
        |text, ids, end| token_prefix(text, ids, end, |id| tk.decode_bytes(id)),
    )
}

fn encode_text(tk: &Tokenizer, text: &str) -> std::result::Result<Vec<u32>, Failure> {
    let tokens = tk.encode(text, false);
    if tokens.iter().any(|&id| tk.is_special(id)) {
        return Err(Failure::Invalid("text contains a reserved model token".into()));
    }
    Ok(tokens)
}

fn check_budget(
    input: usize,
    output: usize,
    configured_output_cap: Option<usize>,
    ctx: usize,
) -> std::result::Result<(), Failure> {
    if let Some(cap) = configured_output_cap.filter(|&cap| output > cap) {
        return Err(Failure::Invalid(format!(
            "max_tokens exceeds server limit of {cap}"
        )));
    }
    if input >= ctx {
        return Err(Failure::Invalid(format!(
            "input ({input} tokens) leaves no output room in context limit of {ctx}"
        )));
    }
    Ok(())
}

pub(super) fn request_seed(opts: &Opts, request_id: &str) -> u64 {
    request_seed_from(opts.seed, opts.seed_set, request_id)
}

fn request_seed_from(seed: u64, seed_set: bool, request_id: &str) -> u64 {
    if seed_set {
        return seed;
    }
    let mut h = seed ^ 0xcbf29ce484222325;
    for &b in request_id.as_bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    h
}

pub(super) fn runaway_version(stop: inkspren_core::RunawayStop) -> Option<runaway::Version> {
    match stop {
        inkspren_core::RunawayStop::Off => None,
        inkspren_core::RunawayStop::V2 => Some(runaway::Version::V2),
        inkspren_core::RunawayStop::V3 => Some(runaway::Version::V3),
        inkspren_core::RunawayStop::V4 => Some(runaway::Version::V4),
    }
}

/// One log line for a request refused before admission (the client gets the reason as a 400
/// or 500): a refusal leaves no other trace in the log.
pub(super) fn log_refusal(request_id: &str, error: &Failure) {
    if !matches!(error, Failure::Cancelled) {
        eprintln!("[serve] event=refuse request={request_id} reason={:?}", error.to_string());
    }
}

pub(super) fn user_turn_count(messages: &[Turn]) -> usize {
    messages
        .iter()
        .filter(|t| matches!(t, Turn::User(_) | Turn::UserMedia(_)))
        .count()
}

pub(super) fn prompt_text_from_tokens(tokens: &[u32], tk: &Tokenizer, end_message: u32) -> String {
    let mut prompt = Vec::with_capacity(tokens.len() * 4);
    for &t in tokens {
        if t == end_message {
            prompt.push(b'\n');
        } else if !tk.is_special(t) {
            prompt.extend_from_slice(tk.decode_bytes(t));
        }
    }
    String::from_utf8_lossy(&prompt).into_owned()
}

pub(super) fn run(options: &Opts, tk: &Tokenizer, session: &mut Session<'_>) -> Result<()> {
    let protocol = Protocol::load(tk)?;
    let effort = effort_str(&options.effort);
    if options.concurrency.active_requests > 1 {
        return concurrent::run(options, tk, &protocol, &effort, session.engine);
    }
    if !options.tool_prefix_files.is_empty() {
        return Err(crate::ServeGpuError::ToolPrefixRequiresConcurrent.into());
    }
    if options.concurrency.reply_checkpoint {
        eprintln!("[inkspren] --reply-checkpoint needs --active-requests above 1; it is off");
    }
    let parking_limits = options.parking.limits()?;
    let with_store = parking_limits.store.is_some();
    let stop = inkspren_serve::Stop::new();
    let _signals = with_store
        .then(|| signal::StopGuard::install(stop.clone()))
        .transpose()?;
    let serial = Serial::new(options, tk, &protocol, &effort, stop.clone());
    Ok(inkspren_serve::run_on_stoppable(
        std::net::SocketAddr::from((options.host, options.port)),
        inkspren_serve::Sampling::of(options),
        stop,
        (
            &mut *session,
            prefix::cache(parking_limits),
            DeviceIdle::new(options.parking.device_idle_after()?),
        ),
        |state, request, output, request_id| serial.infer(state, request, output, request_id),
        |state| serial.idle(state).map_err(Into::into),
        |state| {
            prefix::flush(&mut state.1, state.0.engine);
            Ok(())
        },
    )?)
}

/// The state beside the session in the serial job loop.
type SerialState<'a, 'b> = (&'a mut Session<'b>, prefix::Cache, DeviceIdle);

/// The single-active inference callbacks of `run`.
struct Serial<'a> {
    options: &'a Opts,
    tk: &'a Tokenizer,
    protocol: &'a Protocol,
    effort: &'a str,
    origin: std::time::Instant,
    vision: std::cell::RefCell<vision::Vision>,
    stop: inkspren_serve::Stop,
}

impl<'a> Serial<'a> {
    fn new(
        options: &'a Opts,
        tk: &'a Tokenizer,
        protocol: &'a Protocol,
        effort: &'a str,
        stop: inkspren_serve::Stop,
    ) -> Self {
        Self {
            options,
            tk,
            protocol,
            effort,
            origin: std::time::Instant::now(),
            vision: Default::default(),
            stop,
        }
    }

    fn infer(
        &self,
        state: &mut SerialState<'_, '_>,
        request: Request,
        output: &mut Output,
        request_id: &str,
    ) -> Outcome {
        let internal = quantum::internal;
        let (session, cache, device_idle) = state;
        let prompt = self
            .vision
            .borrow_mut()
            .prompt(self.protocol, self.tk, &request, self.effort, None)
            .inspect_err(|error| log_refusal(request_id, error))?;
        check_budget(
            prompt.tokens.len(),
            request.max_tokens,
            self.options.n_set.then_some(self.options.n),
            session.engine.position_limit(),
        )
        .inspect_err(|error| log_refusal(request_id, error))?;
        prompt.start_newest();
        let vision::Prompt { tokens, bounds, images, .. } = prompt;
        let access = request.prefix_access;
        if !output.start(tokens.len()) {
            return Err(Failure::Cancelled);
        }
        let cap = self.options.concurrency.active_device_kv_mib.map(|mib| mib * 1024 * 1024);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let fixed = session.engine.draft.as_ref().map_or(0, |draft| draft.live_bytes(session.engine));
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let fixed = 0;
        session.engine.device.set_live_device_capacity(cap, fixed);
        let result = (|| {
            // Always reset before reuse, including after an interrupted prefill or decode.
            session.reset_messages().map_err(internal)?;
            let mut parked = prefix::turn(
                cache,
                access,
                &tokens,
                &bounds,
                session.engine,
                self.origin.elapsed(),
            );
            let mut sampler = Sampler::new(
                request.sampling.temp,
                request.sampling.top_k,
                request.sampling.top_p,
                session.softcap(),
                request_seed(self.options, request_id),
            );
            prefix::prefill(
                session,
                parked.as_mut(),
                cache,
                &tokens,
                &images,
                &bounds,
                request_id,
                &mut sampler,
                || output.cancelled() || self.stop.requested(),
            )
            .map_err(internal)?;
            let Some(first) = session.pending.take() else {
                if self.stop.requested() {
                    if let Some(parked) = parked.take().filter(|c| c.has_candidate()) {
                        prefix::complete_claim(parked, cache, self.origin.elapsed());
                    }
                }
                return Err(Failure::Cancelled);
            };
            let mut decoder =
                tool_codec::Decoder::new(&request.tools, self.options.concurrency.strict_tool_json)
                    .with_call_recovery(self.options.concurrency.tool_recovery);
            let mut status = Ok(());
            let user_turns = user_turn_count(&request.messages);
            let mut detector = runaway_version(self.options.concurrency.runaway_stop).map(|version| {
                eprintln!(
                    "[runaway] event=armed request={request_id} rules={} prompt_tokens={} user_turns={}",
                    version.as_str(), tokens.len(), user_turns
                );
                runaway::LazyDetector::new(version)
            });
            let answer_forcing = self.options.concurrency.answer_forcing;
            let answer_budget = self.options.concurrency.answer_budget;
            let answer_forcing_cue = self.options.concurrency.answer_forcing_cue;
            let cue_tokens = if answer_forcing && answer_forcing_cue {
                self.tk.encode(runaway::FORCING_CUE, false)
            } else {
                Vec::new()
            };
            let mut forcer = runaway::AnswerForcer::new(
                answer_forcing,
                answer_budget,
                decoder.has_tools(),
                request.max_tokens,
                cue_tokens,
                runaway::ProtocolTokens {
                    end_message: self.protocol.end_message,
                    model: self.protocol.model,
                    text: self.protocol.text,
                    thinking: self.protocol.thinking,
                    eos: self.tk.eos,
                    invoke: self.protocol.invoke,
                },
            )
            .with_tool_recovery(self.options.concurrency.tool_recovery);
            let mut stopped = None;
            if request.max_tokens > 0 && session.pos < session.engine.position_limit() {
                session.pending = Some(first);
                let mut effective_max = request.max_tokens;
                let mut is_first = true;
                loop {
                    let mut force_reason: Option<&'static str> = None;
                    let mut indexed_info = None;
                    session.engine.next_ban = forcer.take_next_ban();
                    let decode_res = session.advance_decode(
                        effective_max,
                        is_first,
                        true,
                        &mut sampler,
                        &mut |token| {
                            status = if output.cancelled() || self.stop.requested() {
                                Err(Failure::Cancelled)
                            } else {
                                decoder
                                    .push(
                                        self.protocol,
                                        token,
                                        self.tk.is_special(token),
                                        || self.tk.decode_bytes(token),
                                        |kind, delta| match kind {
                                            tool_codec::EmitKind::Text => output.delta(delta),
                                            tool_codec::EmitKind::Thinking => {
                                                output.thinking_delta(delta)
                                            }
                                        },
                                    )
                                    .and_then(|keep_going| {
                                        keep_going.then_some(()).ok_or(Failure::Cancelled)
                                    })
                            };
                            if status.is_ok()
                                && !self.tk.is_special(token)
                                && matches!(
                                    decoder.section(),
                                    tool_codec::Section::Thinking | tool_codec::Section::Text
                                )
                            {
                                if let Some(det) = detector.as_mut() {
                                    det.on_section(
                                        decoder.section() == tool_codec::Section::Thinking,
                                    );
                                    let (hit, timing) = det.feed_bytes(
                                        self.tk.decode_bytes(token),
                                        || {
                                            let prompt = prompt_text_from_tokens(
                                                &tokens,
                                                self.tk,
                                                self.protocol.end_message,
                                            );
                                            runaway::PromptIndex::new(&prompt, user_turns)
                                        },
                                    );
                                    if let Some(timing) = timing {
                                        indexed_info = Some(timing);
                                    }
                                    if let Some(hit) = hit {
                                        stopped = Some(hit.clone());
                                        if forcer.can_trigger(
                                            decoder.section() == tool_codec::Section::Thinking,
                                            decoder.has_calls(),
                                        ) {
                                            force_reason = Some("stop");
                                            return true;
                                        }
                                        if forcer.can_open_call(
                                            decoder.section() == tool_codec::Section::Text,
                                            decoder.has_calls(),
                                        ) {
                                            force_reason = Some("call");
                                            return true;
                                        }
                                        return false;
                                    }
                                }
                            }
                            status.is_ok()
                        },
                    );
                    session.engine.next_ban = None;
                    let done = decode_res.map_err(internal)?;
                    if let Some(timing) = indexed_info {
                        eprintln!(
                            "[runaway] event=indexed request={request_id} units={} index_ms={:.1}",
                            timing.units, timing.index_ms
                        );
                    }
                    if done || status.is_err() {
                        break;
                    }
                    if output.cancelled() || self.stop.requested() {
                        status = Err(Failure::Cancelled);
                        break;
                    }
                    if let Some(next) = forcer.pop_pending() {
                        session.pending = Some(next);
                        session
                            .engine
                            .set_tokens(session.pos, &[next])
                            .map_err(internal)?;
                    } else {
                        if force_reason.is_none()
                            && forcer.should_cap(
                                session.stats.gen_tokens,
                                decoder.section() == tool_codec::Section::Thinking,
                                decoder.has_calls(),
                                session.pending,
                            )
                        {
                            force_reason = Some("cap");
                        }
                        if let Some(reason) = force_reason {
                            let gen = session.stats.gen_tokens;
                            let plan = if reason == "call" {
                                forcer.open_call(
                                    gen,
                                    session.pos,
                                    session.engine.position_limit(),
                                    request.max_tokens,
                                    session.pending,
                                )
                            } else {
                                forcer.trigger(
                                    gen,
                                    session.pos,
                                    session.engine.position_limit(),
                                    request.max_tokens,
                                    session.pending,
                                )
                            };
                            if let Some(plan) = plan {
                                if let Some(next) = plan.next_pending {
                                    session.pending = Some(next);
                                    session
                                        .engine
                                        .set_tokens(session.pos, &[next])
                                        .map_err(internal)?;
                                }
                                // With --tool-recovery a forced answer is watched by a fresh detector.
                                detector = if reason != "call" && forcer.keeps_detector() {
                                    runaway_version(self.options.concurrency.runaway_stop)
                                        .map(runaway::LazyDetector::new)
                                } else {
                                    None
                                };
                                effective_max = plan.new_max;
                                if let Some(hit) = stopped.take() {
                                    eprintln!(
                                        "[runaway] event=stop request={request_id} rule={} gen={} pos={} chars={} words={} detail={:?}",
                                        hit.rule, gen, session.pos, hit.chars, hit.words, hit.detail
                                    );
                                }
                                eprintln!(
                                    "[runaway] event=answer_forced request={request_id} reason={reason} gen={gen} budget={}",
                                    plan.budget
                                );
                            } else if reason != "cap" && session.pending != Some(self.tk.eos) {
                                break;
                            }
                        }
                    }
                    is_first = false;
                }
            }
            if let Some(hit) = stopped {
                eprintln!(
                    "[runaway] event=stop request={request_id} rule={} gen={} pos={} chars={} words={} detail={:?}",
                    hit.rule, session.stats().gen_tokens, session.pos, hit.chars, hit.words, hit.detail
                );
            }
            if let Err(err) = status {
                if self.stop.requested() {
                    if let Some(parked) = parked.take().filter(|c| c.has_candidate()) {
                        prefix::complete_claim(parked, cache, self.origin.elapsed());
                    }
                }
                return Err(err);
            }
            if output.cancelled() || self.stop.requested() {
                if self.stop.requested() {
                    if let Some(parked) = parked.take().filter(|c| c.has_candidate()) {
                        prefix::complete_claim(parked, cache, self.origin.elapsed());
                    }
                }
                return Err(Failure::Cancelled);
            }
            let reply = self.protocol.reply(
                decoder,
                session.stats(),
                session.pending,
                |kind, delta| match kind {
                    tool_codec::EmitKind::Text => output.delta(delta),
                    tool_codec::EmitKind::Thinking => output.thinking_delta(delta),
                },
            )?;
            if output.cancelled() || self.stop.requested() {
                if self.stop.requested() {
                    if let Some(parked) = parked.take().filter(|c| c.has_candidate()) {
                        prefix::complete_claim(parked, cache, self.origin.elapsed());
                    }
                }
                return Err(Failure::Cancelled);
            }
            if let Some(parked) = parked {
                prefix::complete_claim(parked, cache, self.origin.elapsed());
            }
            Ok(reply)
        })();
        session.engine.device.set_live_device_capacity(None, 0);
        // Even an interrupted engine request held the workspace until this point.
        device_idle.finish(self.origin.elapsed());
        result
    }

    fn idle(&self, state: &mut SerialState<'_, '_>) -> Result<Option<std::time::Instant>> {
        let (session, cache, device_idle) = state;
        let now = self.origin.elapsed();
        if device_idle.take_due(now) {
            session.engine.release_idle_kv()?;
        }
        prefix::maintain(cache, now);
        Ok(prefix::next_deadline(cache)
            .into_iter()
            .chain(device_idle.deadline)
            .min()
            .and_then(|deadline| self.origin.checked_add(deadline)))
    }
}

struct DeviceIdle {
    after: Option<std::time::Duration>,
    deadline: Option<std::time::Duration>,
}

impl DeviceIdle {
    fn new(after: Option<std::time::Duration>) -> Self {
        Self {
            after,
            deadline: after,
        }
    }

    fn finish(&mut self, now: std::time::Duration) {
        self.deadline = self.after.map(|after| now.saturating_add(after));
    }

    fn take_due(&mut self, now: std::time::Duration) -> bool {
        if self.deadline.is_some_and(|at| now >= at) {
            self.deadline = None;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkspren_serve::Sampling;

    #[test]
    fn device_idle_release_is_once_until_the_next_request_finishes() {
        let sec = std::time::Duration::from_secs;
        let mut idle = DeviceIdle::new(Some(sec(5)));
        assert!(!idle.take_due(sec(4)));
        idle.finish(sec(4));
        assert!(!idle.take_due(sec(5)));
        assert!(idle.take_due(sec(9)));
        assert!(!idle.take_due(sec(10)));
        idle.finish(sec(31));
        assert_eq!(idle.deadline, Some(sec(36)));
        assert!(!DeviceIdle::new(None).take_due(sec(100)));
    }

    const SYSTEM: u32 = 1;
    const USER: u32 = 2;
    pub(super) const MODEL: u32 = 3;
    pub(super) const TEXT: u32 = 4;
    pub(super) const END: u32 = 5;
    pub(super) const EOS: u32 = 6;
    const TOOL: u32 = 7;
    pub(super) const THINKING: u32 = 8;
    const XML: u32 = 9;
    pub(super) const INVOKE: u32 = 10;
    const TOOL_ERROR: u32 = 11;
    pub(super) const PROTOCOL: Protocol = Protocol {
        system: SYSTEM,
        user: USER,
        model: MODEL,
        text: TEXT,
        end_message: END,
        eos: EOS,
        tool: TOOL,
        tool_error: TOOL_ERROR,
        thinking: THINKING,
        xml: XML,
        invoke: INVOKE,
    };

    #[test]
    fn text_only_template_preserves_completed_assistant_turns() {
        let request = Request {
            effort: None,
            prefix_access: Default::default(),
            cache_marks: Vec::new(),
            system: Some(" stance ".into()),
            messages: vec![
                Turn::User("first".into()),
                Turn::Assistant {
                    thinking: String::new(),
                    text: " prior answer\n".into(),
                    calls: vec![],
                },
                Turn::User("follow-up".into()),
            ],
            tools: vec![],
            max_tokens: 20,
            sampling: Sampling { temp: 1.0, top_k: 64, top_p: 0.95 },
        };
        let literal = |text: &str| text.bytes().map(u32::from).collect::<Vec<_>>();
        let Ok(prompt) = PROTOCOL.prompt(&request, "0.2", |text| Ok(literal(text))) else {
            panic!("prompt assembly failed");
        };
        let mut expected = vec![SYSTEM, TEXT];
        expected.extend(literal(" stance "));
        expected.extend([END, SYSTEM, TEXT]);
        expected.extend(literal("Thinking effort level: 0.2"));
        expected.extend([END, USER, TEXT]);
        expected.extend(literal("first"));
        expected.extend([END, MODEL, TEXT]);
        expected.extend(literal(" prior answer\n"));
        expected.extend([END, EOS, USER, TEXT]);
        expected.extend(literal("follow-up"));
        expected.push(END);
        assert_eq!(prompt, expected);
    }

    #[test]
    fn tool_prompt_matches_the_gguf_template() {
        use inkspren_serve::tools::{Call, Tool};
        use serde_json::json;

        let args = json!({
            "z": {"ω": 1e-5, "a": "<>&' é 😺 \x01\x7f\n"},
            "A": [1e16, -0.0, 1e-4, true, null]
        });
        let lookup = Call {
            name: "lookup".into(),
            input: args.clone(),
        };
        let next = Call {
            name: "next".into(),
            input: json!({}),
        };
        let request = Request {
            effort: None,
            prefix_access: Default::default(),
            cache_marks: Vec::new(),
            system: Some("rules".into()),
            messages: vec![
                Turn::User("ask".into()),
                Turn::Assistant {
                    thinking: String::new(),
                    text: "checking".into(),
                    calls: vec![lookup, next.clone()],
                },
                Turn::Result {
                    name: "lookup".into(),
                    text: "done 😺".into(),
                    is_error: false,
                },
                Turn::Assistant {
                    thinking: String::new(),
                    text: String::new(),
                    calls: vec![next],
                },
            ],
            tools: vec![
                Tool {
                    name: "lookup".into(),
                    description: "<b>café 😺 & '\"</b>".into(),
                    input_schema: json!({"z": args, "a": {"type": "object"}}),
                },
                Tool {
                    name: "next".into(),
                    description: String::new(),
                    input_schema: json!({}),
                },
            ],
            max_tokens: 20,
            sampling: Sampling { temp: 1.0, top_k: 64, top_p: 0.95 },
        };
        let Ok(prompt) = PROTOCOL.prompt(&request, "0.2", |text| {
            Ok(text.bytes().map(|b| 256 + u32::from(b)).collect())
        }) else {
            panic!("prompt assembly failed");
        };
        let mut formatted = Vec::new();
        for token in prompt {
            let special = match token {
                SYSTEM => "<|message_system|>",
                USER => "<|message_user|>",
                MODEL => "<|message_model|>",
                TOOL => "<|message_tool|>",
                TEXT => "<|content_text|>",
                XML => "<|content_xml|>",
                INVOKE => "<|content_invoke_tool_json|>",
                END => "<|end_message|>",
                EOS => "<|content_model_end_sampling|>",
                byte => {
                    formatted.push((byte - 256) as u8);
                    continue;
                }
            };
            formatted.extend_from_slice(special.as_bytes());
        }
        // Rendered with the GGUF Jinja template, Python json.dumps and Jinja HTML-safe escaping.
        let expected = concat!(
            r#"<|message_system|>tool_declare<|content_xml|>[{"description":"\u003cb\u003ecaf\u00e9 \ud83d\ude3a \u0026 \u0027\"\u003c/b\u003e","name":"lookup","parameters":{"a":{"type":"object"},"z":{"A":[1e+16,-0.0,0.0001,true,null],"z":{"a":"\u003c\u003e\u0026\u0027 \u00e9 \ud83d\ude3a \u0001\u007f\n","\u03c9":1e-05}}},"type":"function"},{"description":"","name":"next","parameters":{},"type":"function"}]<|end_message|>"#,
            r#"<|message_system|><|content_text|>rules<|end_message|>"#,
            r#"<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"#,
            r#"<|message_user|><|content_text|>ask<|end_message|>"#,
            r#"<|message_model|><|content_text|>checking<|end_message|>"#,
            r#"<|message_model|>lookup<|content_invoke_tool_json|>{"name":"lookup","args":{"A":[1e+16,-0.0,0.0001,true,null],"z":{"a":"\u003c\u003e\u0026\u0027 \u00e9 \ud83d\ude3a \u0001\u007f\n","\u03c9":1e-05}}}<|end_message|>"#,
            r#"<|message_model|>next<|content_invoke_tool_json|>{"name":"next","args":{}}<|end_message|>"#,
            r#"<|content_model_end_sampling|>"#,
            r#"<|message_tool|>lookup<|content_text|>done 😺<|end_message|>"#,
            r#"<|message_model|>next<|content_invoke_tool_json|>{"name":"next","args":{}}<|end_message|>"#,
            r#"<|content_model_end_sampling|>"#,
        );
        assert_eq!(String::from_utf8(formatted).unwrap(), expected);
    }

    #[test]
    fn tool_error_marker_preserves_text_and_cache_boundaries() {
        use inkspren_serve::cache_control::{Mark, Site, Ttl};

        let name = "lookup";
        let body = "  lookup failed: café\n";
        let mut request = Request {
            effort: None,
            prefix_access: Default::default(),
            cache_marks: vec![
                Mark {
                    site: Site::Text(0),
                    end: 1,
                    ttl: Ttl::OneHour,
                },
                Mark {
                    site: Site::Text(1),
                    end: body.len() - 1,
                    ttl: Ttl::FiveMinutes,
                },
                Mark {
                    site: Site::Text(1),
                    end: body.len(),
                    ttl: Ttl::FiveMinutes,
                },
            ],
            system: None,
            messages: vec![
                Turn::User("q".into()),
                Turn::Result {
                    name: name.into(),
                    text: body.into(),
                    is_error: true,
                },
                Turn::User("next".into()),
            ],
            tools: vec![],
            max_tokens: 1,
            sampling: inkspren_serve::Sampling::default(),
        };
        fn literal(text: &str) -> impl Iterator<Item = u32> + '_ {
            text.bytes().map(|b| 256 + u32::from(b))
        }
        let encode = |request: &Request| {
            let Ok(rendered) = PROTOCOL.prompt_with_marks(
                request,
                "0",
                |s| Ok(literal(s).collect()),
                |_, _, end| end,
            ) else {
                panic!("prompt assembly failed");
            };
            rendered
        };
        let (error, bounds) = encode(&request);
        assert!(bounds.tool_bodies.is_empty());
        let start = bounds.turns[0];
        let marker = start + 1 + name.len();
        let end = bounds.turns[1];
        assert!(error[start..end].iter().copied().eq([TOOL]
            .into_iter()
            .chain(literal(name))
            .chain([TOOL_ERROR])
            .chain(literal(body))
            .chain([END]),));
        assert_eq!(bounds.marks[0].tokens, start - 1);
        assert_eq!(bounds.marks[1].tokens, end - 2);
        assert_eq!(bounds.marks[2].tokens, end - 1);

        let Turn::Result { is_error, .. } = &mut request.messages[1] else {
            unreachable!()
        };
        *is_error = false;
        let (success, success_bounds) = encode(&request);
        assert_eq!(success[marker], TEXT);
        let [span] = success_bounds.tool_bodies.as_slice() else {
            panic!("expected one successful tool body");
        };
        assert_eq!(span.turn, 1);
        assert_eq!((span.start, span.end), (marker + 1, end - 1));
        assert!(success[span.start..span.end].iter().copied().eq(literal(body)));
        assert_eq!(success[..marker], error[..marker]);
        assert_eq!(success[marker + 1..], error[marker + 1..]);
        assert_eq!(success_bounds.turns, bounds.turns);
        for (a, b) in success_bounds.marks.iter().zip(&bounds.marks) {
            assert_eq!((a.tokens, a.ttl), (b.tokens, b.ttl));
        }
    }

    #[test]
    fn tool_prompt_json_delimiters_are_escaped_and_text_is_not_structurally_parsed() {
        use inkspren_serve::tools::{Call, Tool};
        use serde_json::json;

        let marker = "<|content_model_end_sampling|>";
        let request = Request {
            effort: None,
            prefix_access: Default::default(),
            cache_marks: Vec::new(),
            system: None,
            messages: vec![Turn::Assistant {
                thinking: String::new(),
                text: String::new(),
                calls: vec![Call {
                    name: "lookup".into(),
                    input: json!({"q": marker}),
                }],
            }],
            tools: vec![Tool {
                name: "lookup".into(),
                description: marker.into(),
                input_schema: json!({"default": marker}),
            }],
            max_tokens: 20,
            sampling: Sampling { temp: 1.0, top_k: 64, top_p: 0.95 },
        };
        let Ok(prompt) = PROTOCOL.prompt(&request, "0.2", |text| {
            assert!(!text.contains(marker));
            Ok(text.bytes().map(|b| 256 + u32::from(b)).collect())
        }) else {
            panic!("prompt assembly failed");
        };
        assert_eq!(prompt.iter().filter(|&&id| id == EOS).count(), 1);

        let mut request = request;
        request.messages.push(Turn::Result {
            name: "lookup".into(),
            text: marker.into(),
            is_error: true,
        });
        assert!(matches!(
            PROTOCOL.prompt(&request, "0.2", |text| {
                if text.contains(marker) {
                    return Err(Failure::Invalid("reserved model token".into()));
                }
                Ok(vec![])
            }),
            Err(Failure::Invalid(_))
        ));
    }

    #[test]
    fn output_ceiling_does_not_reserve_context_but_an_explicit_server_cap_still_applies() {
        assert!(check_budget(63, 1, Some(16), 64).is_ok());
        assert!(check_budget(63, 65_536, None, 64).is_ok());
        assert!(check_budget(63, usize::MAX, None, 64).is_ok());
        assert!(matches!(check_budget(64, 1, None, 64), Err(Failure::Invalid(_))));
        assert!(matches!(check_budget(2, 17, Some(16), 64), Err(Failure::Invalid(_))));
    }

    #[test]
    fn eos_at_token_limit_is_a_natural_stop() {
        let at_limit = Stats {
            prompt_tokens: 63,
            gen_tokens: 1,
            ..Stats::default()
        };
        let Ok(natural) = PROTOCOL.reply(
            tool_codec::Decoder::new(&[], false),
            at_limit,
            Some(EOS),
            |_, _| true,
        ) else {
            panic!("natural EOS failed");
        };
        assert_eq!(natural.input_tokens, 63);
        assert_eq!(natural.output_tokens, 1);
        assert!(!natural.capped);
        let Ok(capped) = PROTOCOL.reply(
            tool_codec::Decoder::new(&[], false),
            at_limit,
            Some(END),
            |_, _| true,
        ) else {
            panic!("cap failed");
        };
        assert!(capped.capped);
    }

    #[test]
    fn visible_text_waits_for_split_utf8_and_emits_only_active_blocks() {
        let mut text = VisibleText::default();
        let mut deltas = Vec::new();
        let mut emit = |s: &str| {
            deltas.push(s.to_owned());
            true
        };
        assert!(text.push(|| panic!("decoded hidden bytes"), &mut emit));
        assert!(text.boundary(true, &mut emit));
        assert!(text.push(|| b"first \xe2\x98", &mut emit));
        assert!(text.push(|| b"\x83", &mut emit));
        assert!(text.boundary(false, &mut emit));
        assert!(text.push(|| panic!("decoded hidden bytes"), &mut emit));
        assert!(text.boundary(true, &mut emit));
        assert!(text.push(|| b" then \xc3", &mut emit));
        assert!(text.boundary(true, &mut emit));
        assert!(text.push(|| b"\xa9\xf0\x9f\x92", &mut emit));
        assert!(text.boundary(false, emit));
        assert_eq!(deltas, ["first ", "☃", " then ", "�", "�", "�"]);
        assert_eq!(text.text, "first ☃ then ���");
    }

    #[test]
    fn visible_text_matches_lossy_block_decoding_for_byte_splits() {
        let bytes = b"x\xf0\x9f\x92\x99\xe2\x98x\xed\xa0\x80\xff\xf0\x9f\x92";
        let expected = String::from_utf8_lossy(bytes);
        for first in 0..=bytes.len() {
            for second in first..=bytes.len() {
                let mut text = VisibleText::default();
                let mut streamed = String::new();
                let mut emit = |s: &str| {
                    streamed.push_str(s);
                    true
                };
                assert!(text.boundary(true, &mut emit));
                for piece in [&bytes[..first], &bytes[first..second], &bytes[second..]] {
                    assert!(text.push(|| piece, &mut emit));
                    assert!(text.carry.len() <= 3);
                }
                assert!(text.boundary(false, emit));
                assert_eq!(streamed, expected, "splits {first}, {second}");
                assert_eq!(text.text, expected, "splits {first}, {second}");
            }
        }
    }

    #[test]
    fn visible_text_propagates_a_stopped_sink_from_delta_and_final_flush() {
        let mut text = VisibleText::default();
        assert!(text.boundary(true, |_| panic!("empty delta")));
        assert!(!text.push(|| b"visible", |_| false));

        let mut text = VisibleText::default();
        assert!(text.boundary(true, |_| panic!("empty delta")));
        assert!(text.push(|| b"\xc3", |_| panic!("incomplete delta")));
        assert!(!text.boundary(false, |_| false));
    }
}

#[cfg(test)]
mod cache_marker_tests {
    use super::*;
    use inkspren_serve::cache_control::{Mark, Site, Ttl};

    #[test]
    #[ignore = "requires the canonical Q4 GGUF; tokenizer metadata only, no GPU"]
    fn merged_block_boundary_with_real_tokenizer() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let g = inkspren_core::gguf::Gguf::open(&std::env::var("INK_TEST_MODEL")?)?;
        let tk = Tokenizer::load(&g);
        let a = "A stable prefix. ".repeat(400);
        let text = format!("{a}hello world");
        let mark = a.len() + "hel".len();
        let ids = tk.encode(&text, false);
        let before = token_prefix(&text, &ids, mark, |id| tk.decode_bytes(id));
        let bytes: Vec<u8> = ids[..before]
            .iter()
            .flat_map(|&id| tk.decode_bytes(id))
            .copied()
            .collect();
        assert_eq!(bytes, text.as_bytes()[..bytes.len()]);
        assert!(before > 512 && bytes.len() < mark);
        let next = tk.decode_bytes(ids[before]);
        assert!(bytes.len() + next.len() > mark);
        let changed = format!("{a}hello moon");
        let changed_ids = tk.encode(&changed, false);
        assert!(changed_ids.starts_with(&ids[..before]));
        Ok(())
    }

    #[test]
    fn mark_never_includes_a_canonical_token_crossing_the_block_end() {
        let mut request = Request {
            effort: None,
            prefix_access: Default::default(),
            cache_marks: vec![Mark {
                site: Site::Text(0),
                end: 4,
                ttl: Ttl::OneHour,
            }],
            system: None,
            tools: vec![],
            messages: vec![Turn::User("abcde".into())],
            max_tokens: 1,
            sampling: inkspren_serve::Sampling::default(),
        };
        let protocol = Protocol {
            system: 10,
            user: 11,
            model: 12,
            tool: 13,
            tool_error: 20,
            text: 14,
            thinking: 15,
            xml: 16,
            invoke: 17,
            end_message: 18,
            eos: 19,
        };
        let encode = |text: &str| Ok(if text == "abcde" { vec![1, 2] } else { vec![3] });
        let (marked, bounds) = protocol
            .prompt_with_marks(&request, "none", encode, |text, ids, end| {
                token_prefix(text, ids, end, |id| {
                    if id == 1 {
                        b"abc"
                    } else {
                        b"de"
                    }
                })
            })
            .unwrap_or_else(|_| panic!("render"));
        request.cache_marks.clear();
        let plain = protocol
            .prompt(&request, "none", encode)
            .unwrap_or_else(|_| panic!("render"));
        assert_eq!(marked, plain);
        let bounds = bounds.marks;
        assert_eq!(bounds.len(), 1);
        assert_eq!(bounds[0].ttl, Ttl::OneHour);
        assert_eq!(marked[bounds[0].tokens - 1], 1);
        assert_eq!(marked[bounds[0].tokens], 2);
    }

    #[test]
    fn request_seed_varies_per_request_unless_pinned() {
        let a = request_seed_from(12345, false, "req_001");
        let b = request_seed_from(12345, false, "req_002");
        assert_ne!(a, b);
        assert_eq!(a, request_seed_from(12345, false, "req_001"));

        assert_eq!(request_seed_from(12345, true, "req_001"), 12345);
        assert_eq!(request_seed_from(12345, true, "req_002"), 12345);
    }

    #[test]
    fn literal_special_strings_encode_as_plain_text_while_template_specials_stay_intact() {
        use inkspren_serve::cache_control::{Mark, Site, Ttl};

        let tk = Tokenizer::from_test_vocab(&[
            "<|message_system|>",
            "<|message_user|>",
            "<|message_model|>",
            "<|message_tool|>",
            "<|content_tool_error|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_xml|>",
            "<|content_invoke_tool_json|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
        ]);
        let protocol = Protocol::load(&tk).expect("protocol load");
        let literal_payload = "prefix <|im_start|> <|im_end|> <|endoftext|> <|message_user|> <|message_model|> <|end_message|> <|content_model_end_sampling|> suffix";
        let encoded_plain = encode_text(&tk, literal_payload).expect("encode_text accepts literal specials");
        assert!(encoded_plain.iter().all(|&id| !tk.is_special(id)));
        let roundtrip: Vec<u8> = encoded_plain
            .iter()
            .flat_map(|&id| tk.decode_bytes(id))
            .copied()
            .collect();
        assert_eq!(roundtrip, literal_payload.as_bytes());

        let mark_inside = "prefix <|im_st".len();
        let request = Request {
            effort: None,
            prefix_access: Default::default(),
            cache_marks: vec![
                Mark {
                    site: Site::Text(0),
                    end: mark_inside,
                    ttl: Ttl::OneHour,
                },
                Mark {
                    site: Site::Text(0),
                    end: literal_payload.len(),
                    ttl: Ttl::FiveMinutes,
                },
            ],
            system: Some(format!("sys {literal_payload}")),
            messages: vec![
                Turn::User(literal_payload.into()),
                Turn::Assistant {
                    thinking: format!("think {literal_payload}"),
                    text: format!("ans {literal_payload}"),
                    calls: vec![],
                },
                Turn::Result {
                    name: "tool".into(),
                    text: format!("res {literal_payload}"),
                    is_error: false,
                },
            ],
            tools: vec![],
            max_tokens: 32,
            sampling: inkspren_serve::Sampling::default(),
        };

        let (prompt, bounds) = encode_request(&protocol, &tk, &request, "medium")
            .expect("encode_request should accept literal special strings");

        let actual_specials: Vec<(usize, u32)> = prompt
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, id)| tk.is_special(id))
            .collect();

        // Exact expected structural template tokens:
        // system, effort, user, assistant thinking, assistant text, eos, tool result
        let expected_special_ids = [
            protocol.system, protocol.text, protocol.end_message,
            protocol.system, protocol.text, protocol.end_message,
            protocol.user, protocol.text, protocol.end_message,
            protocol.model, protocol.thinking, protocol.end_message,
            protocol.model, protocol.text, protocol.end_message,
            protocol.eos,
            protocol.tool, protocol.text, protocol.end_message,
        ];
        assert_eq!(
            actual_specials.iter().map(|&(_, id)| id).collect::<Vec<_>>(),
            expected_special_ids
        );
        assert_eq!(bounds.marks.len(), 2);
        assert_eq!(bounds.marks[0].tokens + (literal_payload.len() - mark_inside), bounds.marks[1].tokens);
    }

    #[test]
    #[ignore = "requires the canonical GGUF; uses CPU tokenizer, no engine or GPU"]
    fn real_tokenizer_accepts_literal_special_strings_in_request() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let g = inkspren_core::gguf::Gguf::open(&std::env::var("INK_TEST_MODEL")?)?;
        let tk = Tokenizer::load(&g);
        let protocol = Protocol::load(&tk)?;
        let payload = "code: <|im_start|>system\n<|endoftext|><|im_end|> <|message_user|><|end_message|><|content_model_end_sampling|>";
        let plain = encode_text(&tk, payload).map_err(|_| "encode_text rejected literal specials")?;
        assert!(plain.iter().all(|&id| !tk.is_special(id)));
        let bytes: Vec<u8> = plain.iter().flat_map(|&id| tk.decode_bytes(id)).copied().collect();
        assert_eq!(bytes, payload.as_bytes());

        let request = Request {
            effort: None,
            prefix_access: Default::default(),
            cache_marks: vec![],
            system: Some(payload.into()),
            messages: vec![Turn::User(payload.into())],
            tools: vec![],
            max_tokens: 16,
            sampling: inkspren_serve::Sampling::default(),
        };
        let (tokens, _) = encode_request(&protocol, &tk, &request, "medium")
            .map_err(|_| "encode_request rejected literal specials")?;
        let specials: Vec<u32> = tokens.into_iter().filter(|&id| tk.is_special(id)).collect();
        assert_eq!(
            specials,
            vec![
                protocol.system, protocol.text, protocol.end_message,
                protocol.system, protocol.text, protocol.end_message,
                protocol.user, protocol.text, protocol.end_message,
            ]
        );
        Ok(())
    }
}

//! Backend-neutral runtime configuration, session trait, and shared `run`/`chat`/`bench` loops.

use crate::error::Result;
use crate::guidance::Guidance;
use crate::renderer::Renderer;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Duration;

pub fn effort_str(e: &str) -> String {
    let v = match e.trim() {
        "none" => 0.0,
        "minimal" => 0.1,
        "low" => 0.2,
        "medium" => 0.7,
        "high" => 0.9,
        "xhigh" | "max" => 0.99,
        x => x.parse::<f64>().unwrap_or(0.9).clamp(0.0, 0.99),
    };
    if v == 0.0 {
        "0".into()
    } else {
        format!("{v}")
    }
}

pub fn first_turn(o: &Opts, user: &str) -> String {
    let mut s = String::new();
    if !o.system.is_empty() {
        s += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system);
    }
    s += &format!(
        "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>",
        effort_str(&o.effort)
    );
    s += &format!("<|message_user|><|content_text|>{user}<|end_message|>");
    s
}

pub fn encode_user_turn(tk: &Tokenizer, user: &str) -> Vec<u32> {
    let mut out = tk.encode("<|message_user|><|content_text|>", true);
    out.extend(tk.encode(user, false));
    out.extend(tk.encode("<|end_message|>", true));
    out
}

pub fn encode_first_turn(tk: &Tokenizer, o: &Opts, user: &str) -> Vec<u32> {
    let mut out = Vec::new();
    if !o.system.is_empty() {
        out.extend(tk.encode("<|message_system|><|content_text|>", true));
        out.extend(tk.encode(&o.system, false));
        out.extend(tk.encode("<|end_message|>", true));
    }
    let effort = format!(
        "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>",
        effort_str(&o.effort)
    );
    out.extend(tk.encode(&effort, true));
    out.extend(encode_user_turn(tk, user));
    out
}

fn encode_prompt(tk: &Tokenizer, o: &Opts) -> Vec<u32> {
    if o.raw {
        tk.encode(&o.prompt, true)
    } else {
        encode_first_turn(tk, o, &o.prompt)
    }
}

pub fn softcap(x: f32, c: f32) -> f32 {
    if c > 0.0 {
        c * (x / c).tanh()
    } else {
        x
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DrafterChoice {
    #[default]
    Auto,
    DSpark,
    DFlash2,
    Off,
}

impl DrafterChoice {
    pub fn explicit(self) -> bool {
        matches!(self, Self::DSpark | Self::DFlash2)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DSpark => "dspark",
            Self::DFlash2 => "dflash2",
            Self::Off => "off",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kv4Selection {
    Full,
    Sparse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuProfile {
    Fast,
    Reference,
}

impl GpuProfile {
    pub fn selectable(command: &str) -> bool {
        matches!(command, "run" | "chat" | "serve" | "bench" | "check")
    }

    pub fn select(command: &str, requested: Option<Self>) -> Self {
        if Self::selectable(command) {
            requested.unwrap_or(Self::Fast)
        } else {
            Self::Reference
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scheduling {
    #[default]
    Adaptive,
    Strict,
}

#[derive(Clone, Debug, Default)]
pub struct MultistreamRun {
    pub tick_script: Option<PathBuf>,
    pub base: bool,
    pub layout: Option<PathBuf>,
    pub scheduling: Option<Scheduling>,
    pub device: Option<usize>,
    pub webui: bool,
}

#[derive(Clone, Debug)]
pub struct ForkExactConfig {
    pub model: PathBuf,
    pub plan: PathBuf,
    pub kv_exact: bool,
}

/// Serve-side runaway stop rule set (`--runaway-stop off|v2|v3|v4`, off by default).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RunawayStop {
    #[default]
    Off,
    V2,
    V3,
    V4,
}

#[derive(Clone, Debug)]
pub struct ConcurrencyOptions {
    pub active_requests: usize,
    pub active_kv_mib: usize,
    pub active_device_kv_mib: Option<usize>,
    pub admitted_requests: usize,
    pub output_buffer_kib: usize,
    pub serve_progress_secs: u64,
    pub serve_log_tokens: bool,
    pub serve_trace: bool,
    pub strict_tool_json: bool,
    /// Stop a request whose output runs away (template lines, counting, long copies of the prompt);
    /// the reply ends as if `max_tokens` were reached (unless `--answer-forcing` is on). Off by default.
    pub runaway_stop: RunawayStop,
    /// When a runaway stop fires or thinking approaches `max_tokens - answer_budget`,
    /// close thinking and let the model write its answer. Off by default.
    pub answer_forcing: bool,
    /// Tokens reserved for the answer when `--answer-forcing` is enabled (default 1024).
    pub answer_budget: usize,
    /// Prepend a short wrap-up sentence before switching out of thinking when `--answer-forcing` fires. Off by default.
    pub answer_forcing_cue: bool,
    /// For requests with tools, keep agent runs going (off by default): a runaway stop in the
    /// visible text opens a tool call instead of ending the reply, and a tool call whose JSON
    /// can't be parsed, or that was cut off at the token limit, goes back to the client as a call
    /// carrying the error, so the client reports it to the model instead of ending its run on a
    /// text or `max_tokens` reply.
    pub tool_recovery: bool,
    /// Also checkpoint the state at the end of each reply, and keep the generated tokens of a
    /// reply when the client sends it back, so the next turn prefills only what is new. Off by
    /// default: it changes later tokens (decoded state and tokens instead of prefilled ones).
    pub reply_checkpoint: bool,
}

impl Default for ConcurrencyOptions {
    fn default() -> Self {
        Self {
            active_requests: 3,
            active_kv_mib: 2048,
            active_device_kv_mib: None,
            admitted_requests: 8,
            output_buffer_kib: 64,
            serve_progress_secs: 5,
            serve_log_tokens: false,
            serve_trace: false,
            strict_tool_json: false,
            runaway_stop: RunawayStop::Off,
            answer_forcing: false,
            answer_budget: 1024,
            answer_forcing_cue: false,
            tool_recovery: false,
            reply_checkpoint: false,
        }
    }
}

pub mod parking {
    use std::{path::PathBuf, time::Duration};

    const MIB: u64 = 1 << 20;

    #[derive(Clone, Debug)]
    pub struct Limits {
        pub ram_bytes: u64,
        pub sessions: usize,
        pub disk: Option<Disk>,
        /// A checkpoint store that survives restarts (`--parking-store`).
        pub store: Option<Store>,
        /// Skip a capture that would leave less than this many bytes of RAM available; 0 is off.
        pub min_free_bytes: u64,
    }

    #[derive(Clone, Debug)]
    pub struct Store {
        pub dir: PathBuf,
        pub bytes: u64,
        pub after: Duration,
    }

    #[derive(Clone, Debug)]
    pub struct Disk {
        pub dir: PathBuf,
        pub bytes: u64,
        pub after: Duration,
    }

    #[derive(Clone, Debug)]
    pub struct Options {
        pub ram_mib: u64,
        pub sessions: usize,
        pub device_after_s: u64,
        pub disk_dir: Option<PathBuf>,
        pub disk_mib: u64,
        pub disk_after_s: u64,
        pub store_dir: Option<PathBuf>,
        pub store_mib: u64,
        pub store_after_s: u64,
        pub min_free_mib: u64,
    }

    impl Default for Options {
        fn default() -> Self {
            Self {
                ram_mib: 512,
                sessions: 8,
                device_after_s: 60,
                disk_dir: None,
                disk_mib: 2048,
                disk_after_s: 900,
                store_dir: None,
                store_mib: 16384,
                store_after_s: 0,
                min_free_mib: 0,
            }
        }
    }

    impl Options {
        pub fn device_idle_after(&self) -> crate::Result<Option<Duration>> {
            if self.device_after_s > 365 * 24 * 60 * 60 {
                return Err(crate::ConfigError::ParkingDeviceIdleTooLarge.into());
            }
            Ok((self.device_after_s != 0).then(|| Duration::from_secs(self.device_after_s)))
        }

        pub fn limits(&self) -> crate::Result<Limits> {
            let ram_bytes = self
                .ram_mib
                .checked_mul(MIB)
                .ok_or(crate::ConfigError::ParkingRamOverflow)?;
            let disk = match &self.disk_dir {
                None => None,
                Some(dir) => {
                    if self.disk_after_s > 365 * 24 * 60 * 60 {
                        return Err(crate::ConfigError::ParkingDiskIdleTooLarge.into());
                    }
                    let bytes = self
                        .disk_mib
                        .checked_mul(MIB)
                        .ok_or(crate::ConfigError::ParkingDiskOverflow)?;
                    Some(Disk {
                        dir: dir.clone(),
                        bytes,
                        after: Duration::from_secs(self.disk_after_s),
                    })
                }
            };
            let store = match &self.store_dir {
                None => None,
                Some(dir) => {
                    if self.store_after_s > 365 * 24 * 60 * 60 {
                        return Err(crate::ConfigError::ParkingDiskIdleTooLarge.into());
                    }
                    let bytes = self
                        .store_mib
                        .checked_mul(MIB)
                        .ok_or(crate::ConfigError::ParkingDiskOverflow)?;
                    Some(Store {
                        dir: dir.clone(),
                        bytes,
                        after: Duration::from_secs(self.store_after_s),
                    })
                }
            };
            let min_free_bytes = self
                .min_free_mib
                .checked_mul(MIB)
                .ok_or(crate::ConfigError::ParkingRamOverflow)?;
            Ok(Limits {
                ram_bytes,
                sessions: self.sessions,
                disk,
                store,
                min_free_bytes,
            })
        }
    }
}

/// The runtime's view of the startup configuration: backend code reads this, never the layers.
#[derive(Clone, Debug)]
pub struct Opts {
    /// serve bind address; omitted defaults to 127.0.0.1
    pub host: std::net::IpAddr,
    /// serve / Multi-Stream WebUI port; omitted means 8899 for Messages, 8765 for a WebUI
    pub port: u16,
    /// whether --port was set by any layer (on Linux multistream it implies the WebUI)
    pub port_configured: bool,
    /// Metal diagnostics step stop (kept for the diagnostics handlers)
    pub stop: usize,
    pub parking: parking::Options,
    pub tool_prefix_files: Vec<PathBuf>,
    pub cartridge_dirs: Vec<PathBuf>,
    pub cartridge_min_tokens: usize,
    pub cartridge_warm_tail: usize,
    pub concurrency: ConcurrencyOptions,
    pub kv8: bool,
    pub kv_disk: bool,
    pub kv_v8_on_spill: bool,
    pub kv4: Option<Kv4Selection>,
    pub kv_exact: bool,
    pub reuse_prefix_tokens: Option<usize>,
    pub local_slots: bool,
    pub guidance: Guidance,
    pub gpu_profile: Option<GpuProfile>,
    pub patches: Vec<String>,
    pub no_patch: bool,
    /// Closed-loop loop-break strength: 0=off, 1=L17 sensor only, 2=default (+CycleEscape-512->TOP16), 3=opt-in (+2nd-trigger cycle-token ban).
    pub loop_break: u8,
    pub drafter: DrafterChoice,
    pub registered_iq3: bool,
    pub model: String,
    pub prompt: String,
    pub n: usize,
    pub ctx: Option<usize>,
    pub raw: bool,
    pub effort: String,
    pub reference: String,
    pub quiet: bool,
    pub system: String,
    pub temp: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub seed_set: bool,
    pub hide_thinking: bool,
    pub n_set: bool,
    /// Multi-Stream: adapter, shared KV capacity in keys, tick limit, WebUI silence penalty
    pub adapter: Option<PathBuf>,
    pub max_kv: usize,
    pub max_ticks: Option<u32>,
    pub silence_penalty: f32,
}

/// What a backend reports after a prefill/generate. The arithmetic over it (per-turn deltas, tok/s) is backend-neutral.
#[derive(Default, Copy, Clone)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub prompt_time: Duration,
    pub gen_tokens: usize,
    pub gen_time: Duration,
}

/// The part of a backend's session that the shared commands use.
pub trait InferenceSession {
    fn reset(&mut self) -> Result<()>;
    fn rewind_prefix(&mut self) -> Result<()> {
        self.reset()
    }
    fn chat_command(&mut self, _line: &str) -> Result<bool> {
        Ok(false)
    }
    fn ctx_left(&self) -> usize;
    fn position(&self) -> usize;
    fn context_cap(&self) -> Option<usize>;
    fn softcap(&self) -> f32;
    fn prepare(&mut self, tokens: usize) -> Result<()>;
    fn prefill(&mut self, toks: &[u32], greedy: bool) -> Result<Option<u32>>;
    fn generate(
        &mut self,
        first: Option<u32>,
        max: usize,
        sampler: &mut Sampler,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<()>;
    fn stats(&self) -> Stats;
    fn memory_note(&self, bench: bool) -> String;
}

/// Dispatch the commands every backend shares. Any other command belongs to the backend.
pub fn command<S: InferenceSession>(
    cmd: &str,
    o: &Opts,
    tk: &Tokenizer,
    s: &mut S,
) -> Result<()> {
    match cmd {
        "run" => run(o, tk, s),
        "chat" => chat(o, tk, s, false).map(|_| ()),
        "bench" => bench(o, tk, s),
        _ => Ok(()),
    }
}

fn run<S: InferenceSession>(o: &Opts, tk: &Tokenizer, s: &mut S) -> Result<()> {
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, s.softcap(), o.seed);
    let toks = encode_prompt(tk, o);
    s.prepare(toks.len())?;
    let first = s.prefill(&toks, sampler.greedy())?;
    let mut out = std::io::stdout();
    let mut r = Renderer::new(!o.hide_thinking, o.raw);
    s.generate(first, o.n, &mut sampler, |t| {
        if !o.quiet {
            r.push(tk, t, &mut out);
        }
        true
    })?;
    r.end(&mut out);
    let st = s.stats();
    eprintln!(
        "\n[inkspren] prompt {} tok @ {:.1} tok/s | generated {} tok @ {:.2} tok/s{} | {} at {} tokens",
        st.prompt_tokens,
        rate(st.prompt_tokens, st.prompt_time),
        st.gen_tokens,
        rate(st.gen_tokens, st.gen_time),
        if sampler.greedy() { " (greedy)" } else { "" },
        s.memory_note(false),
        s.position()
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatExit {
    Done,
    Reload,
}

fn is_reload(line: &str, enabled: bool) -> bool {
    enabled && line.trim() == "/reload"
}

#[cfg(test)]
#[test]
fn reload_is_an_exact_command_and_only_enabled_by_the_owner() {
    assert!(is_reload(" /reload\r\n", true));
    assert!(!is_reload("/reload", false));
    assert!(!is_reload("/reload another.gguf", true));
    assert!(!is_reload("/reuse", true));
}

pub fn chat<S: InferenceSession>(
    o: &Opts,
    tk: &Tokenizer,
    s: &mut S,
    reload: bool,
) -> Result<ChatExit> {
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, s.softcap(), o.seed);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    let reuse_enabled = o.reuse_prefix_tokens.is_some();
    let reuse_help = if reuse_enabled {
        " /reuse to clear the context but keep the prefix checkpoint."
    } else {
        ""
    };
    let reload_help = if reload {
        " /reload to reopen the model and clear the context."
    } else {
        ""
    };
    let slots_help = if o.local_slots {
        " /slot NAME to switch, /slots to list, /drop NAME to remove a parked conversation."
    } else {
        ""
    };
    eprintln!(
        "[inkspren] chat ready (effort {}, {}). empty line or Ctrl-D to quit, /reset to clear the context.{reuse_help}{reload_help}{slots_help}",
        o.effort,
        if sampler.greedy() {
            "greedy".to_string()
        } else {
            format!("temp {}", o.temp)
        }
    );
    loop {
        print!("\n\x1b[1m> \x1b[0m");
        out.flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        if reuse_enabled && matches!(line.as_str(), "/reuse" | "/reuse\n" | "/reuse\r\n") {
            s.rewind_prefix()?;
            eprintln!("[context cleared; prefix checkpoint retained if present]");
            continue;
        }
        let line = line.trim_end_matches(['\n', '\r']);
        if line.trim().is_empty() {
            break;
        }
        if is_reload(line, reload) {
            return Ok(ChatExit::Reload);
        }
        if line.trim() == "/reset" {
            s.reset()?;
            eprintln!("[context cleared]");
            continue;
        }
        if s.chat_command(line)? {
            continue;
        }
        let before = s.stats();
        let toks = if s.position() == 0 {
            encode_first_turn(tk, o, line)
        } else {
            encode_user_turn(tk, line)
        };
        if s.ctx_left().saturating_sub(64) < toks.len() {
            eprintln!("[context full: /reset]");
            continue;
        }
        let first = s.prefill(&toks, sampler.greedy())?;
        let mut r = Renderer::new(!o.hide_thinking, o.raw);
        let max = o.n.min(s.ctx_left().saturating_sub(4));
        s.generate(first, max, &mut sampler, |t| {
            r.push(tk, t, &mut out);
            true
        })?;
        r.end(&mut out);
        let st = s.stats();
        let (pt, gt) = (
            st.prompt_tokens - before.prompt_tokens,
            st.gen_tokens - before.gen_tokens,
        );
        let ctx = context_usage(s.position(), s.context_cap());
        eprintln!(
            "\n\x1b[2m[{pt} prompt tok @ {:.0} tok/s · {gt} tok @ {:.1} tok/s · {ctx} · {}]\x1b[0m",
            rate(pt, st.prompt_time - before.prompt_time),
            rate(gt, st.gen_time - before.gen_time),
            s.memory_note(false)
        );
    }
    Ok(ChatExit::Done)
}

fn bench<S: InferenceSession>(o: &Opts, tk: &Tokenizer, s: &mut S) -> Result<()> {
    let n = if o.n_set { o.n } else { 128 };
    let toks = encode_prompt(tk, o);
    let mut sampler = Sampler::new(0.0, 1, 1.0, s.softcap(), 0);
    let first = s.prefill(&toks[..toks.len().min(64)], true)?;
    s.generate(first, 8, &mut sampler, |_| true)?;
    s.reset()?;
    s.prepare(toks.len())?;
    let first = s.prefill(&toks, true)?;
    s.generate(first, n, &mut sampler, |_| true)?;
    let st = s.stats();
    println!(
        "prompt {:5} tok: {:8.1} ms  {:7.1} tok/s | decode {:4} tok: {:8.1} ms  {:6.2} tok/s",
        st.prompt_tokens,
        st.prompt_time.as_secs_f64() * 1e3,
        rate(st.prompt_tokens, st.prompt_time),
        st.gen_tokens,
        st.gen_time.as_secs_f64() * 1e3,
        rate(st.gen_tokens, st.gen_time)
    );
    println!("memory besides the weights: {}", s.memory_note(true));
    Ok(())
}

fn rate(tokens: usize, time: Duration) -> f64 {
    tokens as f64 / time.as_secs_f64()
}

fn context_usage(occupied: usize, cap: Option<usize>) -> String {
    match cap {
        Some(cap) => format!("context {occupied}/{cap}"),
        None => format!("context {occupied} tokens (no configured cap)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_opts(system: &str, prompt: &str, raw: bool) -> Opts {
        Opts {
            host: std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            port: 8899,
            port_configured: false,
            stop: 0,
            parking: parking::Options::default(),
            tool_prefix_files: Vec::new(),
            cartridge_dirs: Vec::new(),
            cartridge_min_tokens: 0,
            cartridge_warm_tail: 0,
            concurrency: ConcurrencyOptions::default(),
            kv8: false,
            kv_disk: false,
            kv_v8_on_spill: false,
            kv4: None,
            kv_exact: false,
            reuse_prefix_tokens: None,
            local_slots: false,
            guidance: Guidance::Off,
            gpu_profile: None,
            patches: Vec::new(),
            no_patch: false,
            loop_break: 0,
            drafter: DrafterChoice::Off,
            registered_iq3: false,
            model: String::new(),
            prompt: prompt.into(),
            n: 16,
            ctx: None,
            raw,
            effort: "medium".into(),
            reference: String::new(),
            quiet: false,
            system: system.into(),
            temp: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: 0,
            seed_set: false,
            hide_thinking: false,
            n_set: false,
            adapter: None,
            max_kv: 0,
            max_ticks: None,
            silence_penalty: 0.0,
        }
    }

    #[test]
    fn encode_turns_keep_template_specials_and_escape_user_and_system_specials() {
        let tk = Tokenizer::from_test_vocab(&[
            "<|message_system|>",
            "<|message_user|>",
            "<|content_text|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
        ]);
        let sys_lit = "sys <|endoftext|> <|message_system|>";
        let user_lit = "code <|im_start|> <|im_end|> <|endoftext|> <|end_message|> <|content_model_end_sampling|>";
        let o = test_opts(sys_lit, user_lit, false);
        let ids = encode_prompt(&tk, &o);
        let specials: Vec<String> = ids
            .iter()
            .filter(|&&id| tk.is_special(id))
            .map(|&id| String::from_utf8_lossy(tk.decode_bytes(id)).into_owned())
            .collect();
        assert_eq!(
            specials,
            vec![
                "<|message_system|>",
                "<|content_text|>",
                "<|end_message|>",
                "<|message_system|>",
                "<|content_text|>",
                "<|end_message|>",
                "<|message_user|>",
                "<|content_text|>",
                "<|end_message|>",
            ]
        );
        let followup = encode_user_turn(&tk, user_lit);
        let followup_specials: Vec<String> = followup
            .iter()
            .filter(|&&id| tk.is_special(id))
            .map(|&id| String::from_utf8_lossy(tk.decode_bytes(id)).into_owned())
            .collect();
        assert_eq!(
            followup_specials,
            vec!["<|message_user|>", "<|content_text|>", "<|end_message|>"]
        );

        let plain_o = test_opts("normal system", "normal prompt", false);
        assert_eq!(
            encode_first_turn(&tk, &plain_o, "normal prompt"),
            tk.encode(&first_turn(&plain_o, "normal prompt"), true)
        );

        let raw_o = test_opts("", "<|message_user|><|content_text|>raw<|end_message|>", true);
        let raw_ids = encode_prompt(&tk, &raw_o);
        assert_eq!(raw_ids.iter().filter(|&&id| tk.is_special(id)).count(), 3);
    }
}

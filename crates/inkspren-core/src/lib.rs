//! Portable, zero-GPU core for Inkling 2 Mini: GGUF reader, tokenizer, sampler,
//! renderer, guidance, traversal, IKV1 cartridge codec, implants, typed policies,
//! multistream formats & WebUI, asset registry, and shared runtime traits.

pub mod assets;
pub mod context;
pub mod error;
pub mod gguf;
pub mod guidance;
pub mod ikv;
pub mod implant;
pub mod multistream;
pub mod policy;
pub mod renderer;
pub mod runtime;
pub mod sampler;
pub mod tokenizer;
pub mod traversal;

pub use error::{BackendError, ConfigError, CoreError, CoreErrorKind, Error, IkvError, Result};
pub use multistream::{imsa as multistream_imsa, tick as multistream_tick, webui};
pub use runtime::{
    effort_str, first_turn, softcap, ChatExit, ConcurrencyOptions, DrafterChoice, ForkExactConfig,
    GpuProfile, InferenceSession, Kv4Selection, MultistreamRun, Opts, RunawayStop, Scheduling,
    Stats,
};
pub use tokenizer::Tokenizer;

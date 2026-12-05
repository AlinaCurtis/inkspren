//! `INK_EXPERT_TRACE=<path>`: a routing trace for expert-cache and prefetch studies.
//!
//! Records are little-endian `u32` words, each starting with a tag word:
//! - `XST1`, then `layer, tokens, cached, want[4], hits, misses`: one per `Spill::stage` call
//!   of a cold layer. `cached` is 1 when the decode LRU cache served the call (bank mode
//!   otherwise); `want` is the 128-bit expert mask, low word first.
//! - `XRT1`, then `slot, layer, fused`, `TOPK` selected expert ids, and `E` f32 bit patterns
//!   of the router input: one per batch-1 MoE visit. With `fused` = 1 that is the FFN input
//!   before its norm (the router kernel applies `ffn_norm`), otherwise the normed input. Only with `INK_EXPERT_TRACE_X=1`,
//!   which needs eager decode (`INK_CUDA_GRAPH=0`); each record waits for the stream.
//!
//! The trace only reads; output is unchanged.
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{Mutex, OnceLock};

pub(crate) const STAGE_TAG: u32 = u32::from_le_bytes(*b"XST1");
pub(crate) const ROUTE_TAG: u32 = u32::from_le_bytes(*b"XRT1");

fn writer() -> Option<&'static Mutex<BufWriter<File>>> {
    static TRACE: OnceLock<Option<Mutex<BufWriter<File>>>> = OnceLock::new();
    TRACE
        .get_or_init(|| {
            let path = std::env::var_os("INK_EXPERT_TRACE")?;
            let file = File::create(&path)
                .unwrap_or_else(|e| panic!("INK_EXPERT_TRACE={}: {e}", path.to_string_lossy()));
            Some(Mutex::new(BufWriter::new(file)))
        })
        .as_ref()
}

pub(crate) fn enabled() -> bool {
    writer().is_some()
}

/// Router inputs are traced too (`INK_EXPERT_TRACE_X=1`).
pub(crate) fn inputs_enabled() -> bool {
    static INPUTS: OnceLock<bool> = OnceLock::new();
    *INPUTS.get_or_init(|| {
        if !enabled() || std::env::var("INK_EXPERT_TRACE_X").as_deref() != Ok("1") {
            return false;
        }
        let eager = std::env::var("INK_CUDA_GRAPH").as_deref() == Ok("0");
        if !eager {
            eprintln!("[inkspren] INK_EXPERT_TRACE_X=1 needs INK_CUDA_GRAPH=0; router inputs not traced");
        }
        eager
    })
}

pub(crate) fn write(words: &[u32]) {
    let Some(trace) = writer() else {
        return;
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut out = trace.lock().unwrap();
    // Flushed per record: the process may exit without dropping statics.
    out.write_all(&bytes)
        .and_then(|()| out.flush())
        .expect("write INK_EXPERT_TRACE");
}

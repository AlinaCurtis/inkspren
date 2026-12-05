//! Setup pins: environment knobs that fix the choices the engine otherwise makes from the
//! VRAM it finds free. Each of them changes the arithmetic, and so the tokens:
//!
//! - `INK_PREFILL_WIDTH=<rows>`: the wide-prefill width. `256` (or `0`) never widens; a
//!   multiple of 128 from 512 to 4096 widens every eligible prompt to that width, capped
//!   only by the prompt's own length. A width that does not fit is an error, never a
//!   narrower width.
//! - `INK_COLD_BANKS=<layers>|none`: the physical layers whose expert banks stay in host RAM,
//!   e.g. `18,19,20,21,22,23` or `18-23`. A set whose resident banks do not fit is an error
//!   at load time.
//! - `INK_KV4_GPU_PAGES=<pages>`: the KV4 pages (all full-attention slots together) kept in
//!   VRAM. Older pages spill as usual; when KV metadata needs room, the cold cache shrinks
//!   before a pinned page spills. A run that cannot hold the count logs it once.
//!
//! Unset, the engine plans from free VRAM exactly as before.

use crate::model::N_PHYS;
use crate::Result;
use smol_str::{format_smolstr, SmolStr};
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const PREFILL_WIDTH: &str = "INK_PREFILL_WIDTH";
pub(crate) const COLD_BANKS: &str = "INK_COLD_BANKS";
pub(crate) const KV4_GPU_PAGES: &str = "INK_KV4_GPU_PAGES";

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.trim().is_empty())
}

fn invalid(name: &'static str, value: &str, reason: &str) -> crate::GpuError {
    crate::ScheduleError::PinNotHeld {
        detail: format_smolstr!("{name}={value}: {reason}"),
    }
    .into()
}

/// The pinned wide-prefill width; `Some(0)` pins narrow (B256) prefill.
pub(crate) fn prefill_width() -> Result<Option<usize>> {
    env(PREFILL_WIDTH).map(|value| parse_width(&value)).transpose()
}

fn parse_width(value: &str) -> Result<usize> {
    use crate::prefill::{ATTENTION_PREFILL_WIDTH, FAST_PREFILL_WIDTH, MIN_WIDE};
    let width: usize = value
        .trim()
        .parse()
        .map_err(|_| invalid(PREFILL_WIDTH, value, "not a row count"))?;
    match width {
        0 => Ok(0),
        w if w == FAST_PREFILL_WIDTH => Ok(0),
        w if (MIN_WIDE..=4096).contains(&w) && w % ATTENTION_PREFILL_WIDTH == 0 => Ok(w),
        _ => Err(invalid(PREFILL_WIDTH, value, "use 256 (narrow) or a multiple of 128 from 512 to 4096")),
    }
}

/// The pinned cold expert banks, by physical layer.
pub(crate) fn cold_banks() -> Result<Option<[bool; N_PHYS]>> {
    env(COLD_BANKS).map(|value| parse_banks(&value)).transpose()
}

fn parse_banks(value: &str) -> Result<[bool; N_PHYS]> {
    let mut cold = [false; N_PHYS];
    if value.trim() == "none" {
        return Ok(cold);
    }
    let layer = |text: &str| -> Result<usize> {
        text.trim()
            .parse::<usize>()
            .ok()
            .filter(|&layer| layer < N_PHYS)
            .ok_or_else(|| invalid(COLD_BANKS, value, "layers are 0..23, as `18,19` or `18-23`, or `none`"))
    };
    for part in value.split(',') {
        let (first, last) = match part.split_once('-') {
            Some((first, last)) => (layer(first)?, layer(last)?),
            None => (layer(part)?, layer(part)?),
        };
        if first > last {
            return Err(invalid(COLD_BANKS, value, "a range runs from low to high"));
        }
        cold[first..=last].fill(true);
    }
    Ok(cold)
}

pub(crate) fn describe_banks(cold: &[bool]) -> SmolStr {
    let layers: Vec<_> = (0..cold.len()).filter(|&i| cold[i]).map(|i| i.to_string()).collect();
    if layers.is_empty() {
        SmolStr::new_static("none")
    } else {
        SmolStr::from(layers.join(","))
    }
}

/// The pinned count of KV4 pages kept in VRAM.
pub(crate) fn kv4_gpu_pages() -> Result<Option<usize>> {
    env(KV4_GPU_PAGES)
        .map(|value| {
            value
                .trim()
                .parse::<usize>()
                .map_err(|_| invalid(KV4_GPU_PAGES, &value, "not a page count"))
        })
        .transpose()
}

/// Logs a pinned value the engine could not hold, once per process and knob: the tokens of
/// such a run can differ from a run that held it.
pub(crate) fn not_held(flag: &'static AtomicBool, message: impl FnOnce() -> String) {
    if !flag.swap(true, Ordering::Relaxed) {
        eprintln!("[inkspren] pinned setup not held: {}", message());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widths_parse_to_narrow_or_a_wide_multiple() {
        assert_eq!(parse_width("256").unwrap(), 0);
        assert_eq!(parse_width("0").unwrap(), 0);
        assert_eq!(parse_width("640").unwrap(), 640);
        assert_eq!(parse_width(" 1024 ").unwrap(), 1024);
        for bad in ["384", "600", "8192", "wide", "-1"] {
            assert!(parse_width(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn banks_parse_lists_ranges_and_none() {
        let cold = parse_banks("18-23").unwrap();
        assert_eq!(describe_banks(&cold), "18,19,20,21,22,23");
        assert_eq!(parse_banks("19,20, 21-23").unwrap(), parse_banks("19-23").unwrap());
        assert_eq!(describe_banks(&parse_banks("none").unwrap()), "none");
        for bad in ["24", "23-18", "x", "18,"] {
            assert!(parse_banks(bad).is_err(), "{bad}");
        }
    }
}

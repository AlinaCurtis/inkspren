use crate::model::{E, NEXP, QW, TOPK};
use crate::Result;
use inkspren_core::gguf::type_block;
use std::ops::Range;

const GUARD_WIDTH: usize = 512;

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum GuFormat {
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq1S,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum DownFormat {
    Nvfp4,
    Iq4Nl,
    Q2_0,
    /// Trellis code, kernels in `routed_tcq.hip` (CUDA only).
    Tcq9,
}

impl GuFormat {
    pub(crate) const ALL: [Self; 5] = [
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq2S,
        Self::Iq3Xxs,
        Self::Iq1S,
    ];

    pub(crate) fn suffix(self) -> &'static str {
        match self {
            Self::Iq2Xxs => "iq2_xxs",
            Self::Iq2Xs => "iq2_xs",
            Self::Iq2S => "iq2_s",
            Self::Iq3Xxs => "iq3_xxs",
            Self::Iq1S => "iq1_s",
        }
    }

    pub(crate) fn bound(ty: u32) -> Self {
        use inkspren_core::gguf::*;
        match ty {
            T_IQ2_XXS => Self::Iq2Xxs,
            T_IQ2_XS => Self::Iq2Xs,
            T_IQ2_S => Self::Iq2S,
            T_IQ3_XXS => Self::Iq3Xxs,
            T_IQ1_S => Self::Iq1S,
            _ => unreachable!("bound routed gate/up format {ty}"),
        }
    }
}

impl DownFormat {
    pub(crate) const ALL: [Self; 4] = [Self::Nvfp4, Self::Iq4Nl, Self::Q2_0, Self::Tcq9];

    pub(crate) fn suffix(self) -> &'static str {
        match self {
            Self::Nvfp4 => "nvfp4",
            Self::Iq4Nl => "iq4_nl",
            Self::Q2_0 => "q2_0",
            Self::Tcq9 => "tcq9",
        }
    }

    pub(crate) fn bound(ty: u32) -> Self {
        use inkspren_core::gguf::*;
        match ty {
            T_NVFP4 => Self::Nvfp4,
            T_IQ4_NL => Self::Iq4Nl,
            T_Q2_0 => Self::Q2_0,
            T_TCQ9 => Self::Tcq9,
            _ => unreachable!("bound routed down format {ty}"),
        }
    }
}

pub(crate) fn load_formats<F: Copy, T, const N: usize>(
    formats: [F; N],
    load: impl FnMut(F) -> Result<T>,
) -> Result<[T; N]> {
    let values = formats.into_iter().map(load).collect::<Result<Vec<_>>>()?;
    Ok(values.try_into().ok().unwrap())
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PostOffsets {
    pub history: u32,
    pub convw: u32,
    pub residual: u32,
    pub out: u32,
}

// Matches the 16-byte kernel parameter in routed_gu.hip.
unsafe impl crate::driver::DeviceRepr for PostOffsets {}

/// F32 element offsets for the oldest token in the native arena.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExpertRows {
    pub x: usize,
    pub routes: usize,
    pub y: usize,
    pub stride: i32,
    pub tokens: usize,
    pub sibling_independent: bool,
}

impl ExpertRows {
    pub(crate) fn validate(self, len: usize, capacity: usize) -> Result<()> {
        if !(1..=capacity).contains(&self.tokens) {
            return Err(crate::ModelError::InvalidExpertDispatch.into());
        }
        let mut spans = [
            self.x
                ..self
                    .x
                    .checked_add(E)
                    .ok_or(crate::ModelError::InvalidExpertDispatch)?,
            self.routes
                ..self
                    .routes
                    .checked_add(2 * TOPK)
                    .ok_or(crate::ModelError::InvalidExpertDispatch)?,
            self.y
                ..self
                    .y
                    .checked_add(E)
                    .ok_or(crate::ModelError::InvalidExpertDispatch)?,
        ];
        spans.sort_unstable_by_key(|r| r.start);
        let first = spans[0].start;
        let end = spans[2].end;
        let stride = self.stride as isize;
        let last = stride * (self.tokens as isize - 1);
        if spans.windows(2).any(|pair| pair[0].end > pair[1].start)
            || (self.tokens > 1 && end - first > stride.unsigned_abs())
            || first.checked_add_signed(last.min(0)).is_none()
            || !end
                .checked_add_signed(last.max(0))
                .is_some_and(|e| e <= len)
        {
            return Err(crate::ModelError::InvalidExpertDispatch.into());
        }
        Ok(())
    }
}

pub(crate) fn stack_span(w: QW, k: usize, len: usize) -> Result<Range<usize>> {
    let start = usize::try_from(w.off)?;
    let (bytes, block) = type_block(w.ty);
    let row = k / block * bytes;
    let expert = row * E;
    let guard = (GUARD_WIDTH - k % GUARD_WIDTH) / block * bytes;
    let end = start
        .checked_add(expert * NEXP + guard)
        .ok_or(crate::ModelError::InvalidExpertDispatch)?;
    if w.k as usize != k
        || w.rows as usize != E
        || w.row_bytes as usize != row
        || w.expert_bytes != expert as u64
        || start % 128 != 0
        || end != stack_range(w, k).end
        || end > len
    {
        return Err(crate::ModelError::InvalidExpertDispatch.into());
    }
    Ok(start..end)
}

/// Address range of one guarded expert stack. `stack_span` is the checked form;
/// the per-visit launch only forms the range for a stack checked at load.
pub(crate) fn stack_range(w: QW, k: usize) -> Range<usize> {
    let (bytes, block) = type_block(w.ty);
    let row = k / block * bytes;
    let guard = (GUARD_WIDTH - k % GUARD_WIDTH) / block * bytes;
    let start = w.off as usize;
    start..start + row * E * NEXP + guard
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::arena::Arena;
    use crate::schedule::prefill::PrefillPolicy;

    #[test]
    fn reversed_fast_rows_fit_the_native_arena() {
        let count = PrefillPolicy::Fast.width();
        for guidance in [
            inkspren_core::guidance::Guidance::Off,
            inkspren_core::guidance::Guidance::Hidden,
        ] {
            let arena = Arena::new(8, 200_064, count, guidance);
            let stride = arena.stride as usize;
            let oldest = (count - 1) * stride;
            let rows = ExpertRows {
                x: oldest + arena.finc as usize,
                routes: oldest + arena.sel_log as usize + 47 * 2 * TOPK,
                y: oldest + arena.part as usize,
                stride: -(stride as i32),
                tokens: count,
                sibling_independent: false,
            };
            assert!(rows.validate(count * stride, count).is_ok());
            assert!(rows.validate(count * stride, 32).is_err());
            assert!(rows.validate((count - 1) * stride, count).is_err());
            assert!(ExpertRows {
                stride: 2 * rows.stride,
                ..rows
            }
            .validate(count * stride, count)
            .is_err());
            assert!(ExpertRows {
                y: rows.x + E - 1,
                ..rows
            }
            .validate(count * stride, count)
            .is_err());
        }
    }
}

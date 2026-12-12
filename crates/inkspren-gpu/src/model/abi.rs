#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct EmbedArgs {
    pub(crate) emb_lo: u32,
    pub(crate) emb_hi: u32,
    pub(crate) row_bytes: u32,
    pub(crate) norm_off: u32,
    pub(crate) out0: u32,
    pub(crate) out1: u32,
    pub(crate) tok_index: u32,
    pub(crate) eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MixJob {
    pub(crate) n_s: u32,
    pub(crate) n_q: u32,
    pub(crate) s_off: [u32; 6],
    pub(crate) q_off: i32,
    pub(crate) out_off: [u32; 4],
    pub(crate) norm_off: [i32; 4],
    pub(crate) eps: f32,
    pub(crate) tstride: u32,
    pub(crate) ncopy: [[i32; 3]; 4],
    /// The CUDA B1 mix kernels also write output q pre-quantized for the dp4a matvecs
    /// (k_quant_x_q8_b1's layout) if bit q is set; output q's slot is at arena offset
    /// `(q8_out & !63) + q * E / 32 * 10` (lever 8 item 5, DECODE_ITEMS.md). Was `ntok`, which
    /// nothing read; it sits in a parameter line the kernels read anyway.
    pub(crate) q8_out: u32,
    pub(crate) hcopy: [[i32; 3]; 4],
    pub(crate) hout: [i32; 4],
    pub(crate) hstride: u32,
    pub(crate) nof32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Seg {
    pub(crate) w_lo: u32,
    pub(crate) w_hi: u32,
    pub(crate) row_bytes: u32,
    pub(crate) wtype: u32,
    pub(crate) nrows: u32,
    pub(crate) k: u32,
    pub(crate) tg_start: u32,
    pub(crate) in_off: u32,
    pub(crate) in2_off: i32,
    pub(crate) norm_off: i32,
    pub(crate) ss_off: i32,
    pub(crate) ss_n: i32,
    pub(crate) out_off: u32,
    pub(crate) epi: u32,
    pub(crate) res_off: i32,
    pub(crate) cs_off: u32,
    pub(crate) convw_off: u32,
    pub(crate) weight_src: u32,
    pub(crate) pad: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct EmbedBatchArgs {
    pub(crate) row_bytes: u32,
    pub(crate) norm_off: u32,
    pub(crate) out0: u32,
    pub(crate) arena_stride: u32,
    pub(crate) tokens: u32,
    pub(crate) eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AttnPostArgs {
    pub(crate) out_off: u32,
    pub(crate) res_off: i32,
    pub(crate) cs_off: u32,
    pub(crate) convw_off: u32,
    pub(crate) arena_stride: u32,
    pub(crate) tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AttnPostParArgs {
    pub(crate) in_off: u32,
    pub(crate) out_off: u32,
    pub(crate) res_off: i32,
    pub(crate) cs_off: u32,
    pub(crate) convw_off: u32,
    pub(crate) arena_stride: u32,
    pub(crate) tokens: u32,
}
pub(crate) const MV_WEIGHT_PB: u32 = 1;
const _: () = assert!(std::mem::offset_of!(Seg, weight_src) == 68);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MvArgs {
    pub(crate) nseg: u32,
    /// Every segment's `tg_start` as 12 little-endian u16, two per word; entry 0 is 0 when the
    /// table is valid (`MvArgs::set_seg_starts`). Matvec kernels pick their segment from it
    /// (lever 8 item 7, DECODE_ITEMS.md). The six words once held the dropped fused top-k's
    /// eps/post/ctr/bias_off/sel_off/wscale, which no kernel read.
    pub(crate) seg_starts: [u32; 6],
    pub(crate) tstride: u32,
    pub(crate) seg: [Seg; 12],
}

impl MvArgs {
    /// Fills `seg_starts` from the segments' `tg_start`. If one does not fit in u16, entry 0 is
    /// 0xFFFF and the kernels fall back to reading each segment's `tg_start`.
    pub(crate) fn set_seg_starts(&mut self) {
        let n = (self.nseg as usize).min(12);
        let fits = self.seg[..n].iter().all(|s| s.tg_start <= 0xFFFF);
        let mut starts = [0u16; 12];
        if fits {
            for (dst, s) in starts.iter_mut().zip(&self.seg[..n]) {
                *dst = s.tg_start as u16;
            }
            starts[0] = 0;
        } else {
            starts[0] = 0xFFFF;
        }
        for (i, word) in self.seg_starts.iter_mut().enumerate() {
            *word = u32::from(starts[2 * i]) | (u32::from(starts[2 * i + 1]) << 16);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct FfnRouterArgs {
    pub(crate) router: Seg,
    pub(crate) ss_off: u32,
    pub(crate) norm_w: u32,
    pub(crate) expert_x_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MvQ8Args {
    pub(crate) mv: MvArgs,
    pub(crate) tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtrlJob {
    pub(crate) u_off: u32,
    pub(crate) m_off: u32,
    pub(crate) d_off: u32,
    pub(crate) out_off: u32,
    pub(crate) gain_off: u32,
    pub(crate) forget_off: u32,
    pub(crate) res_out: u32,
    pub(crate) ss_off: u32,
    pub(crate) norm_w: i32,
    pub(crate) ctr: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtrlArgs {
    pub(crate) n_c: u32,
    pub(crate) tstride: u32,
    pub(crate) pad: [u32; 2],
    pub(crate) job: [CtrlJob; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct AttnArgs {
    pub(crate) pos: u32,
    pub(crate) nkeys: u32,
    pub(crate) first_pos: u32,
    pub(crate) ring: u32,
    pub(crate) cap: u32,
    pub(crate) k_base: u32,
    pub(crate) v_base: u32,
    pub(crate) cs_off: u32,
    pub(crate) q_off: u32,
    pub(crate) k_off: u32,
    pub(crate) v_off: u32,
    pub(crate) r_off: u32,
    pub(crate) sink_off: u32,
    pub(crate) kdyn_off: i32,
    pub(crate) vdyn_off: i32,
    pub(crate) part_off: u32,
    pub(crate) kconv_w: u32,
    pub(crate) vconv_w: u32,
    pub(crate) qclip_w: u32,
    pub(crate) relclip_w: u32,
    pub(crate) relbias_w: u32,
    pub(crate) tau: f32,
    pub(crate) kps: u32,
    pub(crate) nsplit: u32,
    pub(crate) ctr: u32,
    pub(crate) gate_off: u32,
    pub(crate) out_off: u32,
    pub(crate) pad: u32,
    pub(crate) sp0: u32,
    pub(crate) noown: u32,
    pub(crate) gstr: u32,
    pub(crate) istr: u32,
    pub(crate) idx0: u32,
    pub(crate) lastbias: f32,
}
#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SharedAttentionArgs {
    pub private_tail: AttnArgs,
    pub seam: u32,
    pub master_k_base: u32,
    pub master_v_base: u32,
    pub master_cap: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CombineArgs {
    pub(crate) part_off: u32,
    pub(crate) nsplit: u32,
    pub(crate) gate_off: u32,
    pub(crate) out_off: u32,
}

// Grouped partitions store kps (a multiple of 32) and nsplit in one word.
pub(crate) const PARTITION_SPLIT_MASK: u16 = 0xf;

pub(crate) fn pack_partition(kps: u32, nsplit: u32) -> u16 {
    debug_assert!(kps <= u16::MAX as u32 && kps & PARTITION_SPLIT_MASK as u32 == 0);
    debug_assert!(nsplit <= PARTITION_SPLIT_MASK as u32);
    kps as u16 | nsplit as u16
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct FullAttentionArgs {
    pub(crate) attn: AttnArgs,
    pub(crate) arena_base: u32,
    pub(crate) arena_stride: u32,
    pub(crate) tokens: u32,
    pub(crate) tau: [f32; crate::schedule::prefill::ATTENTION_PREFILL_WIDTH],
    pub(crate) partition: [u16; crate::schedule::prefill::ATTENTION_PREFILL_WIDTH],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SlidingAttentionArgs {
    pub(crate) chunk: FullAttentionArgs,
    pub(crate) kv_stage_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CombineChunkArgs {
    pub(crate) part_off: u32,
    pub(crate) gate_off: u32,
    pub(crate) out_off: u32,
    pub(crate) arena_base: u32,
    pub(crate) arena_stride: u32,
    pub(crate) nsplit: [u32; crate::schedule::prefill::ATTENTION_PREFILL_WIDTH],
}

const _: () = {
    assert!(std::mem::offset_of!(FullAttentionArgs, tau) == 148);
    assert!(std::mem::offset_of!(FullAttentionArgs, partition) == 660);
    assert!(std::mem::offset_of!(SlidingAttentionArgs, kv_stage_off) == 916);
    assert!(std::mem::offset_of!(CombineChunkArgs, nsplit) == 20);
    assert!(size_of::<SlidingAttentionArgs>() <= size_of::<ArgPack>());
    assert!(size_of::<CombineChunkArgs>() <= size_of::<ArgPack>());
};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MoeArgs {
    pub(crate) logits_off: u32,
    pub(crate) bias_off: u32,
    pub(crate) sel_off: u32,
    pub(crate) x_off: u32,
    pub(crate) norm_off: i32,
    pub(crate) ss_off: i32,
    pub(crate) ss_n: i32,
    pub(crate) eps: f32,
    pub(crate) gu_lo: u32,
    pub(crate) gu_hi: u32,
    pub(crate) gu_expert_bytes: u32,
    pub(crate) gu_row_bytes: u32,
    pub(crate) act_off: u32,
    pub(crate) wscale: f32,
    pub(crate) beta: f32,
    pub(crate) lbeta: f32,
    pub(crate) dn_lo: u32,
    pub(crate) dn_hi: u32,
    pub(crate) dn_expert_bytes: u32,
    pub(crate) dn_row_bytes: u32,
    pub(crate) dn_type: u32,
    pub(crate) out_off: u32,
    pub(crate) res_off: i32,
    pub(crate) cs_off: u32,
    pub(crate) convw_off: u32,
    pub(crate) pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MoeBatchArgs {
    pub(crate) moe: MoeArgs,
    // f32 offsets: chronological token t lives at arena_base - t * arena_stride.
    pub(crate) arena_base: u32,
    pub(crate) arena_stride: u32,
    pub(crate) token_count: u32,
    pub(crate) sum_off: u32,
}

// Matches the by-value 128-byte MoeBatchArgs in decode_common.h.
unsafe impl crate::driver::DeviceRepr for MoeBatchArgs {}
unsafe impl crate::driver::DeviceRepr for HotArgs<MoeBatchArgs> {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct NormJob {
    pub(crate) in_off: u32,
    pub(crate) out_off: u32,
    pub(crate) w_off: u32,
    pub(crate) ss_off: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct NormArgs {
    pub(crate) n: u32,
    pub(crate) nparts: u32,
    pub(crate) eps: f32,
    pub(crate) tstride: u32,
    pub(crate) job: [NormJob; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct ArgmaxArgs {
    pub(crate) logits_off: u32,
    pub(crate) n: u32,
    pub(crate) part_off: u32,
    pub(crate) nparts: u32,
    pub(crate) out_index: u32,
    pub(crate) pad: [u32; 3],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ArgPack([u8; 1024]);
// The ABI is an array of initialized bytes, aligned like the C++ ArgPack.
unsafe impl crate::driver::DeviceRepr for ArgPack {}
// ArgPack contains only bytes, so zero is a valid initialized value.
#[cfg(all(feature = "rocm", feature = "iq3"))]
unsafe impl rocmrc::ValidAsZeroBits for ArgPack {}
#[cfg(all(feature = "cuda", feature = "iq3"))]
unsafe impl crate::driver::ValidAsZeroBits for ArgPack {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct HotArgs<T> {
    pub(crate) hot: [u32; 8],
    pub(crate) moe: T,
}

/// # Safety
///
/// POD argument layouts contain no padding or pointers.
pub(crate) unsafe trait Argument: Copy {}
macro_rules! arguments {
    ($($ty:ty : $size:literal),+ $(,)?) => {$ (
        const _: () = assert!(size_of::<$ty>() == $size && align_of::<$ty>() == 4);
        unsafe impl Argument for $ty {}
    )+};
}
arguments!(EmbedArgs:32, MixJob:200, MvArgs:992, MvQ8Args:996, FfnRouterArgs:92, CtrlArgs:176,
           AttnArgs:136, CombineArgs:16, MoeArgs:112, MoeBatchArgs:128, NormArgs:80, ArgmaxArgs:32);

arguments!(EmbedBatchArgs:24, AttnPostArgs:24, AttnPostParArgs:28, CombineChunkArgs:532,
           FullAttentionArgs:916, SlidingAttentionArgs:920,
           HotArgs<MoeArgs>:144, HotArgs<MoeBatchArgs>:160);

#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
arguments!(SharedAttentionArgs:152);

impl ArgPack {
    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(crate) fn with_prefix<T: Argument>(arg: &T, prefix: [u32; 3]) -> Self {
        assert!(size_of::<T>() <= 1008);
        let mut pack = Self::new(std::slice::from_ref(arg));
        for (slot, word) in pack.0[1008..1020].chunks_exact_mut(4).zip(prefix) {
            slot.copy_from_slice(&word.to_ne_bytes());
        }
        pack
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(crate) fn with_verify<T: Argument>(arg: &T, meta: [u32; 2], ring: bool, prefix: [u32; 3]) -> Self {
        assert!(size_of::<T>() <= 984);
        let mut pack = Self::with_prefix(arg, prefix);
        for (slot, word) in pack.0[984..996].chunks_exact_mut(4).zip(meta.into_iter().chain([u32::from(ring)])) {
            slot.copy_from_slice(&word.to_ne_bytes());
        }
        pack
    }

    pub(crate) fn new<T: Argument>(values: &[T]) -> Self {
        let len = std::mem::size_of_val(values);
        let mut packed = Self([0; 1024]);
        assert!(len <= packed.0.len());
        // Argument's contract ensures every byte is initialized and pointer-free.
        let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), len) };
        packed.0[..len].copy_from_slice(bytes);
        packed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_the_last_wide_swa_row_with_stage_offset_and_zero_tail() {
        const WIDTH: usize = crate::prefill::ATTENTION_PREFILL_WIDTH;
        let mut tau = [0.; WIDTH];
        let mut partition = [0; WIDTH];
        tau[WIDTH - 1] = 0.125;
        partition[WIDTH - 1] = pack_partition(64, 7);
        let args = SlidingAttentionArgs {
            chunk: FullAttentionArgs {
                attn: AttnArgs::default(),
                arena_base: 127 * 1000,
                arena_stride: 1000,
                tokens: WIDTH as u32,
                tau,
                partition,
            },
            kv_stage_off: 0x1122_3344,
        };
        let packed = ArgPack::new(&[args]);
        assert_eq!(packed.0[656..660], 0.125f32.to_le_bytes());
        assert_eq!(packed.0[914..916], 71u16.to_le_bytes());
        assert_eq!(packed.0[916..920], 0x1122_3344u32.to_le_bytes());
        assert!(packed.0[920..].iter().all(|&b| b == 0));
    }

    #[test]
    fn packs_distinct_jobs_at_the_device_stride() {
        let first = MixJob {
            n_s: 1,
            ..Default::default()
        };
        let second = MixJob {
            n_s: 3,
            ..Default::default()
        };
        let packed = ArgPack::new(&[first, second]);
        let stride = size_of::<MixJob>();
        assert_eq!(&packed.0[..4], &1u32.to_le_bytes());
        assert_eq!(&packed.0[stride..stride + 4], &3u32.to_le_bytes());
        assert!(packed.0[2 * stride..].iter().all(|&b| b == 0));
    }
}

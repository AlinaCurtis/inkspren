//! The kernels the device binds by name. One list defines every id and the symbol it is
//! loaded by; the module tables, the launch sites and the optional-backend slots all
//! name these ids, so a kernel cannot be spelled one way at load and another at launch.

use crate::driver::Function;

macro_rules! kernels {
    ($($variant:ident => $name:literal),* $(,)?) => {
        #[repr(usize)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum KernelId {
            $($variant,)*
        }

        impl KernelId {
            /// Every kernel, whether or not this backend binds it.
            pub(crate) const ALL: &'static [Self] = &[$(Self::$variant),*];
            pub(crate) const COUNT: usize = Self::ALL.len();

            /// The exported symbol.
            pub(crate) const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)*
                }
            }
        }
    };
}

kernels! {
    // `state.module`
    Embed => "k_embed",
    EmbedIq4Xs => "k_embed_iq4_xs",
    EmbedBatch => "k_embed_batch",
    EmbedIq4XsBatch => "k_embed_iq4_xs_batch",
    Mix => "k_mix",
    CtrlApply => "k_ctrl_apply",
    Norm => "k_norm",
    Topk => "k_topk",
    TopkBatch => "k_topk_batch",
    GatherRoutes => "k_gather_routes",
    Argmax1 => "k_argmax1",
    Argmax2 => "k_argmax2",
    SampleCands1 => "k_sample_cands_stage1",
    SampleCands2 => "k_sample_cands_stage2",
    WholeArgmax2 => "k_whole_argmax2",
    DraftTap => "k_draft_tap",
    RingXfer => "k_ring_xfer",
    VerifyEmbed => "k_verify_embed",
    VerifyPack => "k_verify_pack",
    VerifyCollect => "k_verify_collect",

    // `matvec.module`
    Mv => "k_mv",
    MvQ8Dp4a => "k_mv_q8_dp4a",
    MvQ8Dp4aPreq => "k_mv_q8_dp4a_preq",
    MvQ8Dp4aPreq1r => "k_mv_q8_dp4a_preq_1r",
    MvBf161r => "k_mv_bf16_1r",
    MvIq3XxsLf => "k_mv_iq3_xxs_lf",
    MvQ6kDp4aPreqLf2 => "k_mv_q6k_dp4a_preq_lf2",
    MvQ6kDp4aPreqLf3 => "k_mv_q6k_dp4a_preq_lf3",
    MvQ5kDp4aPreqLf2 => "k_mv_q5k_dp4a_preq_lf2",
    MvQ5kDp4aPreqLf3 => "k_mv_q5k_dp4a_preq_lf3",
    MvQ4kDp4aPreqLf2 => "k_mv_q4k_dp4a_preq_lf2",
    MvQ4kDp4aPreqLf3 => "k_mv_q4k_dp4a_preq_lf3",
    MvIq4XsDp4a => "k_mv_iq4_xs_dp4a",
    MvIq4XsDp4aPreq => "k_mv_iq4_xs_dp4a_preq",
    QuantX8B1 => "k_quant_x_q8_b1",
    QuantX8Batch => "k_quant_x_q8_batch",
    VerifyIq4XsArgmax => "k_verify_iq4_xs_argmax",
    MvQ6kDp4a => "k_mv_q6k_dp4a",
    MvQ6kDp4aPreq => "k_mv_q6k_dp4a_preq",
    MvQ5kDp4a => "k_mv_q5k_dp4a",
    MvQ5kDp4aPreq => "k_mv_q5k_dp4a_preq",
    MvQ4kDp4a => "k_mv_q4k_dp4a",
    MvQ4kDp4aPreq => "k_mv_q4k_dp4a_preq",
    FfnNormRouter => "k_ffn_norm_router",
    FfnNormRouterDp4a => "k_ffn_norm_router_dp4a",
    MvFfnCtrl => "k_mv_ffn_ctrl",
    MvQ8Proj => "k_mv_q8_proj",
    MvQ8Proj1r => "k_mv_q8_proj_1r",
    MvQkProj => "k_mv_qk_proj",
    VerifyQ5Head => "k_verify_q5_head",
    VerifyQ5HeadWide => "k_verify_q5_head_wide",
    MoePostChunk => "k_moe_post_chunk",
    MoePostPar => "k_moe_post_par",
    MoePostCs => "k_moe_post_cs",
    MoeGu => "k_moe_gu",
    MoeDown => "k_moe_down",
    MoeGuBatch => "k_moe_gu_batch",
    Q4RouteSparse => "k_q4_route_sparse",
    MoeDownBatch => "k_moe_down_batch",
    MoePostBatch => "k_moe_post_batch",

    // `attention.module`
    Attn => "k_attn",
    AttnCombine => "k_attn_combine",
    WholeAttn => "k_whole_attn",
    WholeAttnCombine => "k_whole_attn_combine",
    AttnShared => "k_attn_shared",
    MsAttn => "k_ms_attn",

    // Fast generation modules
    CtrlNormB1 => "k_ctrl_norm_b1",
    CtrlNormRow => "k_ctrl_norm_row",
    CtrlPostNorm => "k_ctrl_post_norm",
    AttnPostChunk => "k_attn_post_chunk",
    AttnPostPar => "k_attn_post_par",
    AttnPostCs => "k_attn_post_cs",
    AttnCombineChunk => "k_attn_combine_chunk",
    FullKvPrepare => "k_full_kv_prepare",
    FullKvPreparePar => "k_full_kv_prepare_par",
    FullKvCsUpdate => "k_full_kv_cs_update",
    FullAttnChunk => "k_full_attn_chunk",
    SwaKvPrepare => "k_swa_kv_prepare",
    SwaKvPreparePar => "k_swa_kv_prepare_par",
    SwaKvCsUpdate => "k_swa_kv_cs_update",
    SwaAttnChunk => "k_swa_attn_chunk",
    SwaKvCommit => "k_swa_kv_commit",
    FullAttnTensor => "k_full_attn_tensor",
    SwaAttnTensor => "k_swa_attn_tensor",
    SwaAttnFlash => "k_swa_attn_flash",
    MvQ8Wmma => "k_mv_q8_wmma",
    QuantX8 => "k_quant_x_q8",
    QuantX8Split => "k_quant_x_q8_split",
    MvQ8WmmaStaged => "k_mv_q8_wmma_staged",
    MvQ8Wmma16 => "k_mv_q8_wmma16",
    MvQ8WmmaSplit128 => "k_mv_q8_wmma_split128",
    MvQ8WmmaSplit64 => "k_mv_q8_wmma_split64",
    MvQ8WmmaSplit32 => "k_mv_q8_wmma_split32",
    MvQ8WmmaSplit16 => "k_mv_q8_wmma_split16",
    MvQkWmma => "k_mv_qk_wmma",
    MvQkWmma64 => "k_mv_qk_wmma64",
    QuantXF16 => "k_quant_x_f16",
    MvQkStaged => "k_mv_qk_staged",
    MvQkStaged64V2 => "k_mv_qk_staged64_v2",
    MvQkStaged128 => "k_mv_qk_staged128",
    MixB1Attn => "k_mix_b1_attn",
    LoopcdReference => "k_loopcd_reference",
    LoopcdHidden => "k_loopcd_hidden",

    // Hot expert staging (`matvec.module`, Fast Q4 only)
    MoeGuHot => "k_moe_gu_hot",
    MoeDownHot => "k_moe_down_hot",
    MoeGuBatchHot => "k_moe_gu_batch_hot",
    MoeDownBatchHot => "k_moe_down_batch_hot",

    // `wht_attention.module`
    WhtQuery => "k_wht_query",
    WhtImportPage => "k_wht_import_page",
    WhtImportSummary => "k_wht_import_summary",
    WhtRecentSave => "k_wht_recent_save",
    WhtRecentFinish => "k_wht_recent_finish",
    WhtAppendChunk => "k_wht_append_chunk",
    WhtFoldPages => "k_wht_fold_pages",
    WhtFoldPagesKv4 => "k_wht_fold_pages_kv4",
    WhtFoldPagesKv4Independent => "k_wht_fold_pages_kv4_independent",
    WhtFoldPagesKv4Kb1 => "k_wht_fold_pages_kv4_kb1",
    WhtFoldPagesKv4Kb2 => "k_wht_fold_pages_kv4_kb2",
    WhtFoldPagesKv4Tc => "k_wht_fold_pages_kv4_tc",
    WhtFetchUnion => "k_wht_fetch_union",
    WhtFetchUnionIndependent => "k_wht_fetch_union_independent",
    WhtGatherHeads => "k_wht_gather_heads",
    WhtCacheLookup => "k_wht_cache_lookup",
    WhtGatherHeadsIndirect => "k_wht_gather_heads_indirect",
    WhtMergePages => "k_wht_merge_pages",
    WhtSealChunk => "k_wht_seal_chunk",
    WhtSelect => "k_wht_select",
    WhtSelectIndependent => "k_wht_select_independent",
    WhtSelectScore => "k_wht_select_score",
    WhtSelectScoreIndependent => "k_wht_select_score_independent",
    WhtSelectTopk => "k_wht_select_topk",
    WhtSelectTopkIndependent => "k_wht_select_topk_independent",

    // Paged attention, FP16 and KV8
    PagedKvPrepare => "k_paged_kv_prepare",
    PagedKvPreparePrefix => "k_paged_kv_prepare_prefix",
    PagedAttnHistory => "k_paged_attn_history",
    PagedAttnCurrent => "k_paged_attn_current",
    PagedAttnFinish => "k_paged_attn_finish",
    PagedKvPack => "k_paged_kv_pack",
    PagedKvCommitRecent => "k_paged_kv_commit_recent",
    PagedPublish => "k_paged_publish",
    PagedAttnPages => "k_paged_attn_pages",
    PagedAttnMerge => "k_paged_attn_merge",
    PagedTensorHistory => "k_paged_tensor_history",
    PagedTensorCurrent => "k_paged_tensor_current",
    PagedAttnHistoryV8 => "k_paged_attn_history_v8",
    PagedAttnPagesV8 => "k_paged_attn_pages_v8",
    PagedSealV8 => "k_paged_seal_v8",
    PagedPublishV8 => "k_paged_publish_v8",
    PagedTensorHistoryV8 => "k_paged_tensor_history_v8",

    // Dense W4 verifier prefix modules
    AttnPostChunkPrefix => "k_attn_post_chunk_prefix",
    CommitConvPrefix => "k_commit_conv_prefix",
    Copy2dU16 => "k_copy_2d_u16",
    SwaKvPreparePrefix => "k_swa_kv_prepare_prefix",
    FullKvPreparePrefix => "k_full_kv_prepare_prefix",
    VerifyFullKvPrepare => "k_verify_full_kv_prepare",
    VerifyFullAttn => "k_verify_full_attn",
    VerifySwaKvPrepare => "k_verify_swa_kv_prepare",
    VerifySwaAttn => "k_verify_swa_attn",
    VerifySwaKvCommit => "k_verify_swa_kv_commit",
    VerifyAttnCombine => "k_verify_attn_combine",
    MoePostChunkPrefix => "k_moe_post_chunk_prefix",
}

impl KernelId {
    /// Paged-attention launches, which the scheduler's conformance tests count by shape.
    #[cfg(test)]
    pub(crate) const fn paged(self) -> bool {
        matches!(
            self,
            Self::PagedKvPrepare
                | Self::PagedAttnHistory
                | Self::PagedAttnCurrent
                | Self::PagedAttnFinish
                | Self::PagedKvPack
                | Self::PagedPublish
                | Self::PagedAttnPages
                | Self::PagedAttnMerge
                | Self::PagedTensorHistory
                | Self::PagedTensorCurrent
                | Self::PagedAttnHistoryV8
                | Self::PagedAttnPagesV8
                | Self::PagedSealV8
                | Self::PagedPublishV8
                | Self::PagedTensorHistoryV8
        )
    }
}

/// Bound kernel handles. A slot stays empty while its backend, module or encoding is
/// not loaded: `get` reports that, and `require` refuses to launch without it.
pub(crate) struct Kernels(Box<[Option<Function>; KernelId::COUNT]>);

impl Kernels {
    pub(crate) fn new() -> Self {
        Self(Box::new(std::array::from_fn(|_| None)))
    }

    pub(crate) fn get(&self, id: KernelId) -> Option<&Function> {
        self.0[id as usize].as_ref()
    }

    pub(crate) fn require(&self, id: KernelId) -> &Function {
        self.get(id)
            .unwrap_or_else(|| panic!("kernel {} is not loaded", id.name()))
    }

    pub(crate) fn bind(&mut self, id: KernelId, function: Function) {
        self.0[id as usize] = Some(function);
    }
}

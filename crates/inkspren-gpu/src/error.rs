//! Structured domain errors for `inkspren-gpu`, powered by `facet` + `facet-error`.
//!
//! Every variant is a concrete, typed failure mode (no string-bag catch-alls, no
//! `From<String>` / `From<&str>`), `Send + Sync + 'static`, and preserves causal chains
//! via `#[facet(error::source)]` / `#[facet(error::from)]`.

use crate::cache::placement::PlacementError;
use crate::driver;
use facet::Facet;
use facet_error as error;
use smol_str::SmolStr;

/// Compact boxed error type for ROCm/CUDA GPU operations (`size_of == size_of::<usize>()`).
///
/// Follows the `serde_json::Error` pattern so `Result<T, GpuError>` carries only a single
/// pointer on the stack (with niche optimization: `size_of::<Result<()>>() == size_of::<usize>()`).
#[derive(Debug)]
pub struct GpuError {
    kind: Box<GpuErrorKind>,
}

const _: () = assert!(std::mem::size_of::<GpuError>() == std::mem::size_of::<usize>());
const _: () = assert!(std::mem::size_of::<Result<()>>() == std::mem::size_of::<usize>());

impl GpuError {
    #[cold]
    #[inline(never)]
    pub fn new(kind: GpuErrorKind) -> Self {
        Self {
            kind: Box::new(kind),
        }
    }

    pub fn kind(&self) -> &GpuErrorKind {
        &self.kind
    }

    pub fn into_kind(self) -> GpuErrorKind {
        *self.kind
    }

    /// True if this error represents a device or host out-of-memory condition.
    pub fn is_oom(&self) -> bool {
        match &*self.kind {
            GpuErrorKind::Driver(err) => err.0 == driver::OOM_STATUS,
            GpuErrorKind::Cache(
                CacheError::AllocationFailed { .. }
                | CacheError::WhtDeviceFull
                | CacheError::LiveKvBudgetExceeded { .. }
                | CacheError::DeviceBudgetExceeded { .. },
            ) => true,
            GpuErrorKind::Io(err) => err.kind() == std::io::ErrorKind::OutOfMemory,
            GpuErrorKind::Core(err) => matches!(
                err.kind(),
                inkspren_core::CoreErrorKind::Io(io)
                    if io.kind() == std::io::ErrorKind::OutOfMemory
            ),
            GpuErrorKind::Schedule(ScheduleError::ReloadFailed { source, .. }) => source.is_oom(),
            _ => false,
        }
    }

    /// True if the underlying GPU context was lost/poisoned (illegal address, launch timeout, etc.).
    #[cfg(feature = "serve")]
    pub fn is_context_lost(&self) -> bool {
        match &*self.kind {
            GpuErrorKind::Driver(err) => driver::context_lost(err),
            GpuErrorKind::Schedule(ScheduleError::ReloadFailed { source, .. }) => {
                source.is_context_lost()
            }
            _ => false,
        }
    }

    /// True if W4 verify graph capture/instantiation was unavailable before launch.
    pub fn is_verify_graph_unavailable(&self) -> bool {
        matches!(
            &*self.kind,
            GpuErrorKind::Schedule(ScheduleError::VerifyGraphUnavailable { .. })
        )
    }

    /// True if prefill/execution was cancelled cleanly by the caller.
    pub fn is_cancelled(&self) -> bool {
        matches!(
            &*self.kind,
            GpuErrorKind::Schedule(ScheduleError::Cancelled)
        )
    }

    /// Safe diagnostic string that avoids calling back into a potentially poisoned vendor driver.
    #[cfg(feature = "serve")]
    pub fn safe_diagnostic(&self) -> String {
        match &*self.kind {
            GpuErrorKind::Driver(err) => {
                format!("{} driver status {:?}", driver::BACKEND_NAME, err.0)
            }
            _ => self.to_string(),
        }
    }
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &*self.kind {
            GpuErrorKind::Driver(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Model(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Cache(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Schedule(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Draft(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Implant(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Multistream(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Serve(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Cartridge(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Core(e) => std::fmt::Display::fmt(e, f),
            #[cfg(feature = "vision")]
            GpuErrorKind::Vision(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Io(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Json(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Utf8(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::ParseInt(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::ParseFloat(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::TryFromInt(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::Nul(e) => std::fmt::Display::fmt(e, f),
            GpuErrorKind::TryReserve(e) => std::fmt::Display::fmt(e, f),
            other => std::fmt::Display::fmt(other, f),
        }
    }
}

impl std::error::Error for GpuError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &*self.kind {
            GpuErrorKind::Driver(e) => e.source(),
            GpuErrorKind::Model(e) => e.source(),
            GpuErrorKind::Cache(e) => e.source(),
            GpuErrorKind::Schedule(e) => e.source(),
            GpuErrorKind::Draft(e) => e.source(),
            GpuErrorKind::Implant(e) => e.source(),
            GpuErrorKind::Multistream(e) => e.source(),
            GpuErrorKind::Serve(e) => e.source(),
            GpuErrorKind::Cartridge(e) => e.source(),
            GpuErrorKind::Core(e) => e.source(),
            #[cfg(feature = "vision")]
            GpuErrorKind::Vision(e) => e.source(),
            GpuErrorKind::Io(e) => e.source(),
            GpuErrorKind::Json(e) => e.source(),
            GpuErrorKind::Utf8(e) => e.source(),
            GpuErrorKind::ParseInt(e) => e.source(),
            GpuErrorKind::ParseFloat(e) => e.source(),
            GpuErrorKind::TryFromInt(e) => e.source(),
            GpuErrorKind::Nul(e) => e.source(),
            GpuErrorKind::TryReserve(e) => e.source(),
            other => other.source(),
        }
    }
}

macro_rules! impl_from_gpu_kind {
    ($($ty:ty),* $(,)?) => {
        $(
            impl From<$ty> for GpuError {
                #[cold]
                #[inline(never)]
                fn from(err: $ty) -> Self {
                    Self::new(GpuErrorKind::from(err))
                }
            }
        )*
    };
}

impl_from_gpu_kind!(
    GpuErrorKind,
    driver::Error,
    ModelError,
    CacheError,
    ScheduleError,
    DraftError,
    ImplantGpuError,
    MultistreamGpuError,
    ServeGpuError,
    CartridgeGpuError,
    inkspren_core::CoreError,
    std::io::Error,
    serde_json::Error,
    std::str::Utf8Error,
    std::num::ParseIntError,
    std::num::ParseFloatError,
    std::num::TryFromIntError,
    std::ffi::NulError,
    std::collections::TryReserveError,
);

#[cfg(feature = "vision")]
impl From<inkspren_vision::VisionError> for GpuError {
    #[cold]
    #[inline(never)]
    fn from(err: inkspren_vision::VisionError) -> Self {
        Self::new(GpuErrorKind::Vision(err))
    }
}

impl From<PlacementError> for GpuError {
    #[cold]
    #[inline(never)]
    fn from(err: PlacementError) -> Self {
        Self::new(GpuErrorKind::Cache(CacheError::Placement(err)))
    }
}

impl From<GpuError> for inkspren_core::CoreError {
    #[cold]
    #[inline(never)]
    fn from(err: GpuError) -> Self {
        inkspren_core::CoreError::backend(err)
    }
}

/// Structured error categories for ROCm/CUDA GPU operations.
#[derive(Debug, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum GpuErrorKind {
    /// GPU driver failure
    Driver(
        #[facet(opaque)]
        #[facet(error::from)]
        driver::Error,
    ),

    /// unsupported GPU architecture `{arch}` (wave {warp_size}; requires {required})
    UnsupportedDevice {
        arch: SmolStr,
        warp_size: i32,
        required: &'static str,
    },

    /// runtime GPU kernel compilation failed: {detail}
    KernelCompile { detail: SmolStr },

    /// model loading or weight binding error
    Model(#[facet(error::from)] ModelError),

    /// KV cache or pager error
    Cache(#[facet(error::from)] CacheError),

    /// execution schedule or runtime control error
    Schedule(#[facet(error::from)] ScheduleError),

    /// speculative drafter error
    Draft(#[facet(error::from)] DraftError),

    /// GPU implant or policy-head error
    Implant(#[facet(error::from)] ImplantGpuError),

    /// Multi-Stream GPU error
    Multistream(#[facet(error::from)] MultistreamGpuError),

    /// Messages server / prefix-sharing GPU error
    Serve(#[facet(error::from)] ServeGpuError),

    /// IKV cartridge GPU error
    Cartridge(#[facet(error::from)] CartridgeGpuError),

    /// core error
    Core(
        #[facet(opaque)]
        #[facet(error::from)]
        inkspren_core::CoreError,
    ),

    #[cfg(feature = "vision")]
    /// vision projector error
    Vision(
        #[facet(opaque)]
        #[facet(error::from)]
        inkspren_vision::VisionError,
    ),

    /// I/O failure
    Io(
        #[facet(opaque)]
        #[facet(error::from)]
        std::io::Error,
    ),

    /// JSON parse or serialization failure
    Json(
        #[facet(opaque)]
        #[facet(error::from)]
        serde_json::Error,
    ),

    /// invalid UTF-8 sequence
    Utf8(
        #[facet(opaque)]
        #[facet(error::from)]
        std::str::Utf8Error,
    ),

    /// invalid integer literal
    ParseInt(
        #[facet(opaque)]
        #[facet(error::from)]
        std::num::ParseIntError,
    ),

    /// invalid floating-point literal
    ParseFloat(
        #[facet(opaque)]
        #[facet(error::from)]
        std::num::ParseFloatError,
    ),

    /// integer conversion out of range
    TryFromInt(
        #[facet(opaque)]
        #[facet(error::from)]
        std::num::TryFromIntError,
    ),

    /// path contains an interior NUL byte
    Nul(
        #[facet(opaque)]
        #[facet(error::from)]
        std::ffi::NulError,
    ),

    /// host memory allocation failed
    TryReserve(
        #[facet(opaque)]
        #[facet(error::from)]
        std::collections::TryReserveError,
    ),
}

/// Model metadata, GGUF tensor binding, and quantized expert errors.
#[derive(Debug, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum ModelError {
    /// {format} weights are not enabled in this build ({hint})
    UnsupportedFormat {
        format: &'static str,
        hint: &'static str,
    },

    /// unsupported native embedding/output tensor formats ({embedding_ty}/{output_ty})
    UnsupportedEmbeddingOutput { embedding_ty: u32, output_ty: u32 },

    /// unsupported GGUF architecture `{got}` (expected `inkling2_loop`)
    UnsupportedArchitecture {
        got: SmolStr,
    },

    /// missing GGUF metadata key `{key}`
    MissingMetadata {
        key: SmolStr,
    },

    /// GGUF metadata `{key}` has unexpected type (expected {expected})
    InvalidMetadataType {
        key: SmolStr,
        expected: &'static str,
    },

    /// GGUF metadata `{key}`: expected {expected}, found {got}
    UnexpectedMetadataValue {
        key: SmolStr,
        expected: usize,
        got: u64,
    },

    /// GGUF metadata `{key}` list did not match expected count {expected_len} of {expected_val}
    InvalidMetadataList {
        key: SmolStr,
        expected_len: usize,
        expected_val: usize,
    },

    /// GGUF sliding window pattern must have {expected_len} booleans
    InvalidSlidingWindowPattern { expected_len: usize },

    /// unpadded vocab size {unpadded} exceeds padded vocab size {padded}
    VocabSizeExceedsPadded { unpadded: usize, padded: usize },

    /// missing GGUF tensor `{name}`
    MissingTensor {
        name: SmolStr,
    },

    /// unexpected GGUF tensor `{name}`
    UnexpectedTensor {
        name: SmolStr,
    },

    /// tensor `{name}` has unexpected data type `{got}` (expected `{expected}`)
    UnexpectedTensorType {
        name: SmolStr,
        expected: SmolStr,
        got: &'static str,
    },

    /// tensor `{name}` has unexpected shape {got:?} (expected {expected:?})
    UnexpectedTensorShape {
        name: SmolStr,
        expected: Vec<u64>,
        got: Vec<u64>,
    },

    /// attention residual query `{name}` has invalid type `{got_ty}` or shape {got_shape:?}
    InvalidAttnResQuery {
        name: SmolStr,
        got_ty: &'static str,
        got_shape: Vec<u64>,
    },

    /// tensor `{name}` presence disagrees with attention.sliding_window_pattern
    TensorPresenceMismatch {
        name: SmolStr,
    },

    /// IQ3 binding requires nonvarying loop weights
    VaryingLoopWeights,

    /// layer blk.{layer}: expected SWA={want_swa} and {want_rows} attention-residual queries, found SWA={got_swa} and {got_rows}
    UnexpectedLayerGeometry {
        layer: usize,
        want_swa: bool,
        got_swa: bool,
        want_rows: u32,
        got_rows: u32,
    },

    /// layer blk.{layer}: both expert scale tables must be present or absent
    MismatchedExpertScaleTables { layer: usize },

    /// IQ3 expert stacks must form the tail of their weight set
    ExpertsMustFormTail,

    /// invalid IQ3 route before expert staging
    InvalidExpertRoute,

    /// invalid IQ3 expert dispatch buffers or offsets
    InvalidExpertDispatch,

    /// mixed IQ weights require native experts
    MixedIqRequiresNativeExperts,

    /// INK_IQ3_EXPERTS=ggml or hybrid requires the ROCm-only GGML expert bridge
    ExpertBridgeRequiresRocm,

    /// INK_IQ3_EXPERTS must be ggml, native, or hybrid
    InvalidExpertBackendEnv,

    /// INK_IQ3_MMVQ must be off, gu, or full
    InvalidMmvqEnv,

    /// INK_IQ3_BRIDGE path is not set
    MissingExpertBridgeEnv,

    /// IQ3 expert kernel execution failed
    ExpertKernelFailed,

    /// IQ3 expert bridge `{path}` failed to load: {detail}
    BridgeLoadFailed {
        path: SmolStr,
        detail: SmolStr,
    },

    /// IQ3 expert bridge `{path}` has unsupported ABI
    BridgeUnsupportedAbi {
        path: SmolStr,
    },

    /// IQ3 expert bridge `{op}` failed (status {status}): {message}
    BridgeOperationFailed {
        op: &'static str,
        status: i32,
        message: SmolStr,
    },

    /// invalid IQ3 expert scale table
    BridgeInvalidScaleTable,

    /// IQ3 bridge open returned no handle
    BridgeNullHandle,

    /// IQ3 expert bridge buffers must belong to its native stream
    BridgeStreamMismatch,

    /// unsupported IQ3 expert stack format
    BridgeUnsupportedStackFormat,

    /// overlapping IQ3 expert stacks
    BridgeOverlappingStacks,

    /// invalid IQ3 fused post operands
    BridgeInvalidFusedPost,

    /// failed to upload resident IQ3 weight set {set} ({bytes} bytes)
    ResidentSetUploadFailed {
        set: usize,
        bytes: usize,
        #[facet(opaque)]
        #[facet(error::source)]
        source: driver::Error,
    },

    /// IQ3 weights need {fixed_bytes} resident dense bytes plus {staging_bytes} bytes of staging (budget {budget})
    WeightBudgetTooSmall {
        fixed_bytes: usize,
        staging_bytes: usize,
        budget: usize,
    },
}

/// KV cache, pager, WHT compression, and snapshot errors.
#[derive(Debug, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum CacheError {
    /// KV placement failure
    Placement(#[facet(error::from)] PlacementError),

    /// KV capacity arithmetic overflow
    CapacityOverflow,

    /// GPU allocation failed for {buffer}
    AllocationFailed { buffer: &'static str },

    /// live KV budget exceeded: growth needs {needed} bytes with {owned} of {cap} bytes already owned
    LiveKvBudgetExceeded { needed: usize, owned: usize, cap: usize },

    /// KV plane `{plane}` could not grow
    PlaneGrowthFailed { plane: &'static str },

    /// invalid WHT sparse cap, retrieval budget, or anchor count
    WhtInvalidConfig,

    /// duplicate or out-of-range WHT anchor page
    WhtInvalidAnchor,

    /// WHT cannot fit its recent and new pages on device
    WhtDeviceFull,

    /// WHT private host/file backing limit reached
    WhtBackingLimitReached,

    /// active cache layout does not support prefix snapshots
    SnapshotUnsupportedLayout,

    /// prefix snapshot no longer matches active cache geometry
    SnapshotGeometryMismatch,

    /// paged import attempted during an active trial
    PagedImportDuringTrial,

    /// KV origin exceeds configured context
    OriginExceedsContext,

    /// page table index or capacity overflow
    PageTableOverflow,

    /// a pager trial is already in flight
    TrialAlreadyInFlight,

    /// pager trial rows ({rows}) exceed bound ({limit})
    TrialRowsExceedBound { rows: usize, limit: usize },

    /// pager trial has no full-attention visits to stage
    TrialNoFullVisits,

    /// commit_trial called without a pager trial in flight
    CommitWithoutTrial,

    /// token buffer request exceeds context or byte size overflow
    TokenBufferOverflow,

    /// test capture hook failed
    SlotCaptureFailed,

    /// KV cache discontinuity at slot {slot}: expected {expected}, received {received}
    Discontinuity {
        slot: usize,
        expected: usize,
        received: usize,
    },

    /// trial keep {keep} exceeds staged bound {bound}
    TrialKeepExceedsBound { keep: usize, bound: usize },

    /// pager trial slot {slot} staged {staged} of {bound} rows
    TrialIncompleteSlot {
        slot: usize,
        staged: usize,
        bound: usize,
    },

    /// pager trial staging {staged}+{additional} rows at slot {slot} exceeds bound {bound}
    TrialStagingOverflow {
        slot: usize,
        staged: usize,
        additional: usize,
        bound: usize,
    },

    /// KV cache row offset arithmetic overflow
    RowOffsetOverflow,

    /// KV device budget exceeded: {required} bytes required, {remaining} remaining
    DeviceBudgetExceeded { required: usize, remaining: usize },
}

/// Execution schedule, graph capture, reload, and generation control errors.
#[derive(Debug, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum ScheduleError {
    /// prefill or generation cancelled by caller
    Cancelled,

    /// W4 verify graph unavailable before launch
    VerifyGraphUnavailable {
        #[facet(opaque)]
        #[facet(error::source)]
        source: GpuError,
    },

    /// HIP graph capture returned no graph
    HipGraphCaptureEmpty,

    /// segmented prefill parameter slab exhausted
    PrefillParamSlabExhausted,

    /// reload failed; stream retirement also failed
    ReloadFailed {
        #[facet(opaque)]
        #[facet(error::source)]
        source: GpuError,
        #[facet(opaque)]
        cleanup: GpuError,
    },

    /// token ID {id} is outside model vocabulary ({vocab})
    TokenOutOfVocab { id: u32, vocab: usize },

    /// token position arithmetic overflow
    PositionOverflow,

    /// prompt is empty
    EmptyPrompt,

    /// contiguous-only acceptance arm cannot grow
    ContiguousArmCannotGrow,

    /// non-finite logits produced by model
    NonFiniteLogits,

    /// `check` requires `--reference PREFIX`
    MissingReferencePrefix,

    /// reference logits and token list have incompatible lengths
    ReferenceLengthMismatch,

    /// reference logit verification gate failed
    ReferenceLogitGateFailed,

    /// `--ctx` must be between {min} and {max} tokens on {backend}
    ContextCapOutOfRange {
        backend: &'static str,
        min: usize,
        max: usize,
    },

    /// `{option}` is not supported here: {requirement}
    UnsupportedOption {
        option: &'static str,
        requirement: &'static str,
    },

    /// interrupted before suffix completion
    InterruptedBeforeSuffix,

    /// context full ({cap} tokens)
    ContextFull { cap: usize },

    /// {backend} position encoding limit reached ({max} tokens)
    PositionLimitExceeded { backend: &'static str, max: usize },

    /// image rows from {start} could not be projected: {detail}
    ImageProjectionFailed { start: usize, detail: SmolStr },

    /// image rows from {start} hold {len} f32 values (not a multiple of {embed_dim})
    ImageRowsMisaligned {
        start: usize,
        len: usize,
        embed_dim: usize,
    },

    /// prefix reuse requires a positive multiple of {multiple} below the context limit
    InvalidPrefixReuseGranularity { multiple: usize },

    /// pinned setup not held: {detail}
    PinNotHeld { detail: SmolStr },
}

/// Speculative drafter errors.
#[derive(Debug, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum DraftError {
    /// native draft `{operation}` failed: {detail}
    Native {
        operation: &'static str,
        detail: SmolStr,
    },

    /// invalid drafter tap feature capacity
    InvalidTapCapacity,

    /// drafter needs matching accepted history before target reuse
    MissingAcceptedHistory,

    /// drafter taps are unsupported with swapped sequences
    UnsupportedWithSwappedSequences,

    /// draft position arithmetic overflow
    PositionOverflow,

    /// packaged draft models require the registered Inkling-2-Mini UD-IQ3_XXS target; use --model iq3
    RequiresRegisteredIq3Target,

    /// requested native drafter is unavailable ({reason}); use --drafter off for ordinary decode
    RequestedDrafterUnavailable { reason: &'static str },

    /// native drafter returned a null proposal
    NullProposal,

    /// draft LM head requires resident IQ3 backend weights
    HeadNotResident,

    /// native drafts require the supported IQ3 target embedding, head, and norm
    UnsupportedTargetWeights,

    /// cannot open requested drafter; use --drafter off for ordinary decode
    OpenFailed {
        #[facet(opaque)]
        #[facet(error::source)]
        source: GpuError,
    },
}

/// GPU implant, persona, signal bus, and native policy-head errors.
#[derive(Debug, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum ImplantGpuError {
    /// invalid patch plan: {detail}
    PatchPlan {
        detail: SmolStr,
    },

    /// invalid persona adapter archive: {detail}
    PersonaArchive {
        detail: SmolStr,
    },

    /// SparseMoeSensor `{name}` supports physical layer 16 or 17, got {layer}
    UnsupportedSensorLayer {
        name: SmolStr,
        layer: u8,
    },

    /// implant requires a bound runtime model
    MissingModel,

    /// {kind} rows ({rows}) exceed limit ({limit})
    RowsExceedLimit {
        kind: &'static str,
        rows: usize,
        limit: usize,
    },

    /// sparse MoE writer trial staging requires a bound sidecar
    MissingTrialSidecar,

    /// sparse MoE writers require installed diagnostics
    MissingDiagnostics,

    /// grouped attention scale exceeds the target arena
    AttentionScaleExceedsArena,

    /// SignalBus exceeded {limit} {kind} slots
    SignalBusFull { kind: &'static str, limit: usize },

    /// unsupported native policy output fields
    UnsupportedPolicyFields,

    /// policy requires a Q4_K, Q5_K, or Q6_K output projection
    UnsupportedPolicyOutputQuant,

    /// policy direction layout is not supported
    UnsupportedPolicyDirectionLayout,

    /// policy code is outside the model output projection
    PolicyCodeOutOfVocab,

    /// model policy code row has invalid RMS
    InvalidPolicyCodeRms,

    /// policy vocabulary selector returned an invalid ID
    InvalidPolicySelectorId,

    /// policy vocabulary winner was tied, non-finite, or not maximal
    InvalidPolicyWinner,

    /// policy dimensions are outside native bounds
    PolicyDimensionsOutOfBounds,

    /// policy coefficients do not fit the native workspace
    PolicyWorkspaceOverflow,

    /// native policy supports 1 to 26 categories per field
    PolicyCategoryRangeUnsupported,

    /// policy readout code is not a single token
    PolicyCodeNotSingleToken,

    /// policy readout code is not a distinct ordinary token
    PolicyCodeNotDistinctOrdinary,

    /// native policy requires effective Hidden guidance
    PolicyRequiresHiddenGuidance,

    /// policy readout did not run at the vocabulary projection
    PolicyReadoutNotExecuted,

    /// off-code native winner {winner} for policy field {field}
    PolicyOffCodeWinner { winner: u32, field: usize },

    /// failed to read policy circuit `{path}`
    PolicyReadIo {
        path: SmolStr,
        #[facet(opaque)]
        #[facet(error::source)]
        source: std::io::Error,
    },

    /// failed to parse policy circuit `{path}`
    PolicyParseFailed {
        path: SmolStr,
        #[facet(opaque)]
        #[facet(error::source)]
        source: inkspren_core::policy::Error,
    },
}

/// Multi-Stream GPU engine, adapter binding, and tick-script errors.
#[derive(Debug, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum MultistreamGpuError {
    /// multistream --max-kv must be between {min} and {max}
    MaxKvOutOfRange { min: usize, max: usize },

    /// an IMSA adapter owns its channel layout
    AdapterOwnsLayout,

    /// mixed IQ multistream is not supported
    MixedIqUnsupported,

    /// model lacks the Inkling multistream silence token
    MissingSilenceToken,

    /// multistream requires native IQ3 experts
    RequiresNativeIq3Experts,

    /// missing IMSA adapter on device
    MissingAdapter,

    /// multistream tick axes do not match the channel layout
    TickAxisMismatch,

    /// previous multistream tick failed; reset required
    ResetRequiredAfterFailure,

    /// multistream input token outside vocabulary
    InputTokenOutOfVocab,

    /// multistream tick counter exhausted
    TickCounterExhausted,

    /// non-finite multistream logits
    NonFiniteLogits,

    /// WebUI requires the 7-channel multistream layout (3 inputs, 4 outputs)
    WebuiRequiresSevenChannels,

    /// channel layout file exceeds {max_bytes} bytes
    LayoutFileTooLarge { max_bytes: usize },

    /// failed to open tick script `{path}`
    ScriptOpenFailed {
        path: SmolStr,
        #[facet(opaque)]
        #[facet(error::source)]
        source: std::io::Error,
    },

    /// tick script line {line}: exceeds {max_bytes} bytes
    ScriptLineTooLarge { line: usize, max_bytes: usize },

    /// tick script line {line}: invalid UTF-8
    ScriptLineInvalidUtf8 {
        line: usize,
        #[facet(opaque)]
        #[facet(error::source)]
        source: std::str::Utf8Error,
    },

    /// tick script line {line}: invalid JSON
    ScriptLineInvalidJson {
        line: usize,
        #[facet(opaque)]
        #[facet(error::source)]
        source: serde_json::Error,
    },

    /// tick script line {line}: expected a JSON object
    ScriptLineNotObject { line: usize },

    /// tick script line {line}: invalid or missing `{field}` field
    ScriptLineInvalidField { line: usize, field: &'static str },

    /// tick script line {line}: unknown key `{key}` (expected `inputs` and optional `interrupt`)
    ScriptLineUnknownKey {
        line: usize,
        key: SmolStr,
    },

    /// tick script line {line}: `inputs` needs {expected} entries, got {got}
    ScriptInputsLengthMismatch {
        line: usize,
        expected: usize,
        got: usize,
    },

    /// tick script line {line}: channel {channel}: invalid token entry
    ScriptChannelInvalidEntry { line: usize, channel: usize },

    /// tick script line {line}: channel {channel}: token id {id} outside vocabulary ({vocab})
    ScriptChannelTokenOutOfVocab {
        line: usize,
        channel: usize,
        id: u32,
        vocab: u32,
    },

    /// tick script line {line}: channel {channel}: text is empty
    ScriptChannelEmptyText { line: usize, channel: usize },

    /// channel {channel}: token id {id} queued behind {pending} pending token(s); tick them out or set `"interrupt": true`
    ChannelQueueBlocked {
        channel: usize,
        id: u32,
        pending: usize,
    },

    /// channel {channel}: text encodes to no tokens
    ChannelEmptyEncoding { channel: usize },

    /// tick script line {line}: continues past --max-ticks {max}
    ScriptExceedsMaxTicks { line: usize, max: u32 },

    /// tick script line {line}: step failed
    ScriptStepFailed {
        line: usize,
        #[facet(opaque)]
        #[facet(error::source)]
        source: GpuError,
    },

    /// IMSA control IDs must be distinct
    AdapterControlIdsNotDistinct,

    /// IMSA control id {id} outside model vocabulary ({vocab})
    AdapterControlIdOutOfVocab { id: u32, vocab: usize },

    /// invalid IMSA adapter archive: {detail}
    InvalidAdapterArchive {
        detail: SmolStr,
    },

    /// IMSA tensor `{name}` has unexpected shape {got:?} (expected {expected:?})
    InvalidAdapterTensorShape {
        name: SmolStr,
        expected: Vec<usize>,
        got: Vec<usize>,
    },

    /// IMSA tensor `{name}` runs past parameter buffer
    AdapterTensorPastPb {
        name: SmolStr,
    },

    /// IMSA LoRA `{name}` rank {rank} exceeds native limit {limit}
    AdapterLoraRankTooLarge {
        name: SmolStr,
        rank: u32,
        limit: u32,
    },

    /// IMSA LoRA `{name}` dims {got_in}->{got_out} do not match expected {want_in}->{want_out}
    AdapterLoraDimsMismatch {
        name: SmolStr,
        want_in: u32,
        want_out: u32,
        got_in: u32,
        got_out: u32,
    },

    /// IMSA controller `{prefix}`: gain and forget must have matching rank and presence
    ControllerRankMismatch {
        prefix: SmolStr,
    },

    /// IMSA cross-pass message query tensor has invalid shape
    InvalidCrossPassQueryShape,

    /// IMSA must supply paired cross-pass message query tensors
    MissingPairedCrossPassQueries,

    /// invalid channel layout: {detail}
    InvalidChannelLayout {
        detail: SmolStr,
    },
}

/// Messages server and exact-fork prefix-sharing GPU errors.
#[derive(Debug, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum ServeGpuError {
    /// Inkling tokenizer is missing special token `{name}`
    MissingSpecialToken { name: &'static str },

    /// Inkling tokenizer EOS is not `<|content_model_end_sampling|>`
    EosTokenMismatch,

    /// `--tool-prefix-file` requires the concurrent Messages worker (`--active-requests >= 2`)
    ToolPrefixRequiresConcurrent,

    /// `--tool-prefix-file` requires exact checkpoint support (no `--kv4` WHT pager, no IMSA adapter, and no prefill-mutating signal implants)
    ToolPrefixUnsupportedEngine,

    /// tool prefix preparation requires dense placement
    ToolPrefixRequiresDensePlacement,

    /// too many `--tool-prefix-file` arguments (maximum {max})
    TooManyToolPrefixFiles { max: usize },

    /// tool prefix source `{path}` must be a regular file of at most {max_bytes} bytes
    ToolPrefixSourceInvalid {
        path: SmolStr,
        max_bytes: usize,
    },

    /// tool prefix source `{path}` changed while reading
    ToolPrefixSourceChanged {
        path: SmolStr,
    },

    /// fork-exact prefix and tail exceed the native position limit
    ForkPrefixExceedsLimit,

    /// fork-exact requires a nonempty prefix
    ForkEmptyPrefix,

    /// fork branch has retired
    ForkBranchRetired,

    /// fork branch has not started
    ForkBranchNotStarted,

    /// fork-exact needs {bytes} bytes, exceeding device-state budget ({limit} bytes)
    ForkBudgetExceeded { bytes: usize, limit: usize },

    /// fork branch already started
    ForkBranchAlreadyStarted,

    /// fork branch suffix does not fit its reserved tail
    ForkSuffixExceedsTail,

    /// fork branch suffix has an invalid token ID
    ForkSuffixInvalidToken,

    /// fork branch is at EOS or its reserved tail limit
    ForkBranchEnded,

    /// fork-exact requires native Fast IQ3
    ForkRequiresFastIq3Fp16,

    /// fork-exact exceeds the native row-address limit
    ForkExceedsRowLimit,

    /// fork-exact master tape does not match the canonical prefix
    ForkMasterTapeMismatch,

    /// fork plan file exceeds 512 KiB
    ForkPlanTooLarge,

    /// fork plan path or model path is not valid UTF-8
    ForkNonUtf8Path,

    /// fork plan has invalid `{field}`
    ForkInvalidPlanField { field: &'static str },

    /// fork suffix changes the canonical shared token boundary; move the boundary or add a separator
    ForkSuffixBreaksCanonicalBoundary,

    /// fork suffix and generation do not fit the branch's private tail_rows
    ForkTailOverflow,
}

/// Native GPU IKV1 cartridge mounting and reading errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum CartridgeGpuError {
    /// IQ3 cartridge path requires native experts
    RequiresNativeExperts,

    /// empty or invalid cartridge prefill token IDs
    InvalidPrefillIds,

    /// cartridge position arithmetic overflow
    PositionOverflow,

    /// invalid selected token ID from cartridge generation
    InvalidSelectedToken,

    /// cartridge read range is outside live rows
    ReadOutsideLiveRows,

    /// empty or invalid cartridge mounted token IDs
    InvalidMountedIds,

    /// cartridge EOF tail does not match the mounted range
    EofTailMismatch,

    /// incompatible cartridge KV or convolution geometry
    InvalidKvGeometry,

    /// native cartridge engine did not select the requested guidance and Fast prefill
    GuidanceOrProfileMismatch,

    /// cartridge dense FP16 cache cannot cover {requested} rows (SWA cap {swa_cap}, Full cap {full_cap})
    DenseCacheInsufficient {
        requested: usize,
        swa_cap: usize,
        full_cap: usize,
    },
}

pub type Error = GpuError;
pub type Result<T> = std::result::Result<T, GpuError>;

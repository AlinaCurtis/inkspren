use super::*;
use cudarc::driver::{result, sys};

/// A device pointer as the integer address the launch ABI takes.
pub(crate) fn address(pointer: u64) -> u64 {
    pointer
}
pub(crate) use cudarc::driver::{
    CudaContext as Context, CudaFunction as Function, CudaModule as Module, CudaSlice as Buffer,
    CudaStream as Stream, DevicePtr, DevicePtrMut, DeviceRepr, DriverError as Error, LaunchConfig,
    PushKernelArg, ValidAsZeroBits,
};
pub(crate) use cudarc::driver::{HostSlice, SyncOnDrop};

/// Page-locked host memory whose host borrows wait for the copies that used it.
///
/// cudarc records a `PinnedHostSlice`'s copy event only while the context manages
/// multi-stream synchronization, and `new_context` turns event tracking off, so on CUDA
/// `as_slice` returned while a queued copy could still read or fill the buffer. A spilled
/// KV page then kept the staging buffer's previous bytes, and the second reuse of a staging
/// buffer overwrote pages that had not been uploaded yet. rocmrc always records the event.
///
/// A copy through this buffer marks it busy on its stream. The next host borrow records an
/// event on that stream and waits for it, so it also waits for work queued after the copy.
pub(crate) struct HostBuffer<T> {
    inner: cudarc::driver::PinnedHostSlice<T>,
    fence: sys::CUevent,
    /// The `CUstream` of the last copy not yet waited for, or 0.
    busy: std::sync::atomic::AtomicUsize,
}

// SAFETY: `fence` is a context-owned event handle; the CUDA driver API is thread-safe.
unsafe impl<T: Send> Send for HostBuffer<T> {}
unsafe impl<T: Sync> Sync for HostBuffer<T> {}

impl<T> HostBuffer<T> {
    fn new(inner: cudarc::driver::PinnedHostSlice<T>) -> Result<Self, Error> {
        inner.context().bind_to_thread()?;
        let fence = result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)?;
        Ok(Self { inner, fence, busy: 0.into() })
    }

    /// Waits for the last copy through this buffer, if it has not been waited for yet.
    fn settle(&self) -> Result<(), Error> {
        let stream = self.busy.swap(0, std::sync::atomic::Ordering::AcqRel);
        if stream != 0 {
            self.inner.context().bind_to_thread()?;
            unsafe {
                result::event::record(self.fence, stream as sys::CUstream)?;
                result::event::synchronize(self.fence)?;
            }
        }
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<T: ValidAsZeroBits> HostBuffer<T> {
    pub(crate) fn as_slice(&self) -> Result<&[T], Error> {
        self.settle()?;
        self.inner.as_slice()
    }

    pub(crate) fn as_mut_slice(&mut self) -> Result<&mut [T], Error> {
        self.settle()?;
        self.inner.as_mut_slice()
    }

    pub(crate) fn as_mut_ptr(&mut self) -> Result<*mut T, Error> {
        self.settle()?;
        self.inner.as_mut_ptr()
    }
}

impl<T> Drop for HostBuffer<T> {
    fn drop(&mut self) {
        let ctx = self.inner.context().clone();
        if *self.busy.get_mut() != 0 {
            // The stream may already be gone; the context outlives this buffer.
            ctx.record_err(ctx.synchronize());
        }
        ctx.record_err(ctx.bind_to_thread());
        ctx.record_err(unsafe { result::event::destroy(self.fence) });
    }
}

impl<T> HostSlice<T> for HostBuffer<T> {
    fn len(&self) -> usize {
        self.inner.len()
    }

    unsafe fn stream_synced_slice<'a>(&'a self, stream: &'a Stream) -> (&'a [T], SyncOnDrop<'a>) {
        self.order_after_other_stream(stream);
        unsafe { self.inner.stream_synced_slice(stream) }
    }

    unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        stream: &'a Stream,
    ) -> (&'a mut [T], SyncOnDrop<'a>) {
        self.order_after_other_stream(stream);
        unsafe { self.inner.stream_synced_mut_slice(stream) }
    }
}

impl<T> HostBuffer<T> {
    /// Marks the buffer busy on `stream`; a copy queued on another stream first waits there.
    fn order_after_other_stream(&self, stream: &Stream) {
        let current = stream.cu_stream() as usize;
        let previous = self.busy.swap(current, std::sync::atomic::Ordering::AcqRel);
        if previous != 0 && previous != current {
            let ctx = stream.context();
            ctx.record_err(unsafe { result::event::record(self.fence, previous as sys::CUstream) });
            ctx.record_err(unsafe {
                result::stream::wait_event(
                    current as sys::CUstream,
                    self.fence,
                    sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
                )
            });
        }
    }
}

/// The address kernels use to read `buffer` over the bus (the host address under unified addressing).
pub(crate) fn host_device_address<T: ValidAsZeroBits>(buffer: &HostBuffer<T>) -> Result<u64, Error> {
    buffer.inner.context().bind_to_thread()?;
    // `as_ptr` waits on cudarc's own event, which this context never records.
    let host = buffer.inner.as_ptr()? as *mut std::ffi::c_void;
    let mut device = 0;
    unsafe { sys::cuMemHostGetDevicePointer_v2(&mut device, host, 0).result()? };
    Ok(device)
}

/// Orders the next host borrow of `buffer` after the work queued on `stream` so far, such as
/// a kernel that reads it through [`host_device_address`].
pub(crate) fn mark_host_read<T>(buffer: &HostBuffer<T>, stream: &Stream) {
    buffer.order_after_other_stream(stream);
}

/// CUDA timing event for Phase 1 decode round-trip profiling (`INK_WHT_PROFILE=1`).
pub(crate) struct TimingEvent {
    ctx: Arc<Context>,
    ev: sys::CUevent,
}

// SAFETY: CUevent handle owned by context; CUDA driver API is thread-safe.
unsafe impl Send for TimingEvent {}
unsafe impl Sync for TimingEvent {}

impl TimingEvent {
    pub(crate) fn new(stream: &Stream) -> Result<Self, Error> {
        let ctx = stream.context().clone();
        ctx.bind_to_thread()?;
        let ev = result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT)?;
        Ok(Self { ctx, ev })
    }

    pub(crate) fn record(&self, stream: &Stream) -> Result<(), Error> {
        self.ctx.bind_to_thread()?;
        unsafe { result::event::record(self.ev, stream.cu_stream()) }
    }

    pub(crate) fn elapsed_ms(&self, end: &Self) -> Result<f32, Error> {
        self.ctx.bind_to_thread()?;
        unsafe { result::event::elapsed(self.ev, end.ev) }
    }
}

impl Drop for TimingEvent {
    fn drop(&mut self) {
        self.ctx.record_err(self.ctx.bind_to_thread());
        self.ctx.record_err(unsafe { result::event::destroy(self.ev) });
    }
}

pub(crate) struct ReadBack<T> {
    owner: HostBuffer<T>,
    ptr: *mut T,
}

unsafe impl<T: Send> Send for ReadBack<T> {}

impl<T: cudarc::driver::ValidAsZeroBits> ReadBack<T> {
    /// # Safety
    /// All DMA into this buffer must have completed before borrowing it.
    pub unsafe fn completed_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.owner.len()) }
    }
}

impl<T> AsMut<HostBuffer<T>> for ReadBack<T> {
    fn as_mut(&mut self) -> &mut HostBuffer<T> {
        &mut self.owner
    }
}

pub(crate) const BACKEND_NAME: &str = "CUDA";
type RawStatus = sys::CUresult;
pub(crate) const OOM_STATUS: RawStatus = sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY;
#[cfg(test)]
pub(crate) const INVALID_VALUE_STATUS: RawStatus = sys::CUresult::CUDA_ERROR_INVALID_VALUE;
#[cfg(test)]
pub(crate) const ILLEGAL_ADDRESS_STATUS: RawStatus =
    sys::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS;

#[cfg(feature = "serve")]
pub(crate) fn context_lost(error: &Error) -> bool {
    matches!(
        error.0,
        RawStatus::CUDA_ERROR_ILLEGAL_ADDRESS
            | RawStatus::CUDA_ERROR_LAUNCH_TIMEOUT
            | RawStatus::CUDA_ERROR_CONTEXT_IS_DESTROYED
            | RawStatus::CUDA_ERROR_ASSERT
            | RawStatus::CUDA_ERROR_LAUNCH_FAILED
    )
}

pub(crate) fn check_before_alloc(ctx: &Context) -> Result<(), Error> {
    ctx.check_err()?;
    Ok(())
}

pub(crate) fn acknowledge_oom(ctx: &Context) -> Result<(), Error> {
    ctx.check_err()
}

pub(crate) fn malloc_sync(bytes: usize) -> std::result::Result<u64, Error> {
    unsafe { result::malloc_sync(bytes) }
}

pub(crate) fn free_sync(raw: u64) -> std::result::Result<(), Error> {
    unsafe { result::free_sync(raw) }
}

pub(crate) fn malloc_async(
    stream: &Stream,
    bytes: usize,
) -> std::result::Result<u64, Error> {
    unsafe { result::malloc_async(stream.cu_stream(), bytes) }
}

pub(crate) fn free_async(stream: &Stream, raw: u64) -> std::result::Result<(), Error> {
    unsafe { result::free_async(raw, stream.cu_stream()) }
}

pub(crate) unsafe fn upgrade_ptr<T>(
    stream: &Arc<Stream>,
    raw: u64,
    len: usize,
) -> std::result::Result<Buffer<T>, Error> {
    Ok(unsafe { stream.upgrade_device_ptr(raw, len) })
}

pub(crate) fn leak_slice<T>(slice: Buffer<T>) -> u64 {
    slice.leak()
}

pub(crate) fn bind_stream_device(stream: &Stream) -> std::result::Result<(), Error> {
    let ctx = stream.context().cu_ctx();
    if result::ctx::get_current()? != Some(ctx) {
        unsafe { result::ctx::set_current(ctx)? };
    }
    Ok(())
}

pub(crate) fn sync_raw_stream(stream: &Stream) -> std::result::Result<(), Error> {
    bind_stream_device(stream)?;
    unsafe { result::stream::synchronize(stream.cu_stream()) }
}

pub(crate) fn load_module(
    ctx: &Arc<Context>,
    bytes: &[u8],
) -> std::result::Result<Arc<Module>, Error> {
    ctx.load_module(cudarc::nvrtc::Ptx::from_binary(bytes.to_vec()))
}

#[cfg(test)]
pub(crate) fn compile_module(
    ctx: &Arc<Context>,
    source: &str,
) -> crate::Result<Arc<Module>> {
    let ptx = cudarc::nvrtc::compile_ptx(source).map_err(|err| crate::GpuErrorKind::KernelCompile {
        detail: err.to_string().into(),
    })?;
    Ok(ctx.load_module(ptx)?)
}

pub(crate) unsafe fn alloc_pinned<T: DeviceRepr>(
    ctx: &Arc<Context>,
    len: usize,
) -> std::result::Result<HostBuffer<T>, Error> {
    HostBuffer::new(unsafe { ctx.alloc_pinned_with_flags(len, 0)? })
}

/// Zeroed page-locked rows for a selection; cudarc's flag `0` is the cached mapping.
pub(crate) fn read_back<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
    stream: &Stream,
    len: usize,
) -> std::result::Result<ReadBack<T>, Error> {
    let mut owner: HostBuffer<T> =
        HostBuffer::new(unsafe { stream.context().alloc_pinned_with_flags(len, 0)? })?;
    let ptr = owner.as_mut_ptr()?;
    unsafe { ptr.write_bytes(0, len) };
    Ok(ReadBack { owner, ptr })
}

pub(crate) fn device_ordinal() -> crate::Result<usize> {
    let raw = std::env::var("INK_CUDA_DEVICE").ok();
    Ok(raw.map(|s| s.parse()).transpose()?.unwrap_or(0))
}

pub(crate) fn validate_device(ctx: &Arc<Context>) -> crate::Result<PathBuf> {
    let (major, minor) = ctx.compute_capability()?;
    let warp = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE)?;
    if (major, minor) < (7, 5) || warp != 32 {
        return Err(crate::GpuErrorKind::UnsupportedDevice {
            arch: format!("sm_{major}{minor}").into(),
            warp_size: warp,
            required: "sm_75+ (Turing or newer) warp32",
        }
        .into());
    }
    let domain = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)?;
    let bus = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID)?;
    let dev = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)?;
    Ok(PathBuf::from(format!(
        "cuda:{domain:04x}:{bus:02x}:{dev:02x}.0"
    )))
}

pub(crate) fn device_free(ctx: &Context, _sysfs: &Path) -> crate::Result<(usize, usize)> {
    let (free, _) = ctx.mem_get_info()?;
    Ok((free, free))
}

pub(crate) fn available_vram_bytes() -> Option<u64> {
    let ordinal = device_ordinal().ok()?;
    let ctx = Context::new(ordinal).ok()?;
    let (free, _) = ctx.mem_get_info().ok()?;
    Some(free as u64)
}

#[cfg(test)]
pub(crate) fn event_is_complete(event: &Event) -> std::result::Result<bool, Error> {
    event.try_is_complete()
}

pub(crate) type RawGraph = sys::CUgraph;
pub(crate) type RawGraphExec = sys::CUgraphExec;
pub(crate) type RawGraphNode = sys::CUgraphNode;

#[cfg(feature = "iq3")]
pub(crate) fn without_capture_waits<R>(_stream: &Stream, f: impl FnOnce() -> R) -> R {
    // `new_context` disables cudarc automatic event tracking, so stream operations
    // do not insert cross-stream event waits during graph capture.
    f()
}

#[cfg(feature = "iq3")]
pub(crate) fn begin_graph_capture(stream: &Stream) -> Result<(), Error> {
    unsafe {
        sys::cuStreamBeginCapture_v2(
            stream.cu_stream(),
            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .result()
    }
}

#[cfg(feature = "iq3")]
pub(crate) fn end_graph_capture(stream: &Stream) -> Result<RawGraph, Error> {
    let mut graph = std::ptr::null_mut();
    unsafe { sys::cuStreamEndCapture(stream.cu_stream(), &mut graph).result()? };
    Ok(graph)
}

#[cfg(feature = "iq3")]
pub(crate) fn graph_nodes(graph: RawGraph) -> Result<usize, Error> {
    let mut nodes = 0;
    unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut nodes).result()? };
    Ok(nodes)
}

pub(crate) fn new_graph() -> Result<RawGraph, Error> {
    let mut graph = std::ptr::null_mut();
    unsafe {
        sys::cuGraphCreate(&mut graph, 0).result()?;
    }
    Ok(graph)
}

pub(crate) unsafe fn add_graph_node(
    graph: RawGraph,
    prev: &[RawGraphNode],
    function: &Function,
    config: LaunchConfig,
    params: &mut [*mut c_void],
) -> Result<RawGraphNode, Error> {
    let (gx, gy, gz) = config.grid_dim;
    let (bx, by, bz) = config.block_dim;
    let node = sys::CUDA_KERNEL_NODE_PARAMS {
        func: function.cu_function(),
        gridDimX: gx,
        gridDimY: gy,
        gridDimZ: gz,
        blockDimX: bx,
        blockDimY: by,
        blockDimZ: bz,
        sharedMemBytes: config.shared_mem_bytes,
        kernelParams: params.as_mut_ptr(),
        extra: std::ptr::null_mut(),
        kern: std::ptr::null_mut(),
        ctx: std::ptr::null_mut(),
    };
    let mut out = std::ptr::null_mut();
    unsafe {
        sys::cuGraphAddKernelNode_v2(&mut out, graph, prev.as_ptr(), prev.len(), &node).result()?;
    }
    Ok(out)
}

pub(crate) unsafe fn instantiate_graph(graph: RawGraph) -> Result<RawGraphExec, Error> {
    let mut exec = std::ptr::null_mut();
    unsafe {
        sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0).result()?;
    }
    Ok(exec)
}

pub(crate) unsafe fn launch_graph(
    exec: RawGraphExec,
    stream: &Stream,
) -> Result<(), Error> {
    unsafe { result::graph::launch(exec, stream.cu_stream()) }
}
pub(crate) unsafe fn destroy_graph(graph: RawGraph) -> Result<(), Error> {
    unsafe { result::graph::destroy(graph) }
}
pub(crate) unsafe fn destroy_graph_exec(exec: RawGraphExec) -> Result<(), Error> {
    unsafe { result::graph::exec_destroy(exec) }
}

pub(crate) fn raw_stream_ptr(stream: &Stream) -> *mut std::ffi::c_void {
    stream.cu_stream().cast()
}

pub(crate) fn new_context(ordinal: usize) -> Result<Arc<Context>, Error> {
    let ctx = Context::new(ordinal)?;
    // Inference buffers are used only by their allocating stream. Avoid cudarc's
    // infallible event creation on raw-pointer adoption; explicit events still work.
    unsafe { ctx.disable_event_tracking() };
    Ok(ctx)
}

pub(crate) use cudarc::driver::CudaEvent as Event;

#[allow(dead_code)]
pub(crate) const Q4_FEATURE_ERROR: &str = "Q4_K_M requires a build with --features cuda-q4";
#[allow(dead_code)]
pub(crate) const IQ3_FEATURE_ERROR: &str = "IQ3 requires a build with --features cuda-iq3";

/// `INK_PROFILE_FROM=<pos>[,<steps>][;<pos>[,<steps>]...]` brackets `steps` forward steps
/// (default 8) from the first one at or past each `pos` with cuProfilerStart/Stop, for
/// `ncu --profile-from-start off`. Windows must be listed in increasing order.
pub(crate) fn profile_window(pos: usize) {
    use std::sync::{Mutex, OnceLock};
    static WINDOWS: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    // (next window, steps left in the open window or 0 when closed)
    static STATE: Mutex<(usize, usize)> = Mutex::new((0, 0));
    let windows = WINDOWS.get_or_init(|| {
        let Ok(value) = std::env::var("INK_PROFILE_FROM") else { return Vec::new() };
        value
            .split(';')
            .filter_map(|window| {
                let mut parts = window.split(',');
                let from = parts.next()?.trim().parse().ok()?;
                let steps = parts.next().and_then(|s| s.trim().parse().ok()).unwrap_or(8);
                Some((from, usize::max(steps, 1)))
            })
            .collect()
    });
    if windows.is_empty() {
        return;
    }
    let mut state = STATE.lock().unwrap();
    let (next, left) = &mut *state;
    if *left > 0 {
        *left -= 1;
        if *left == 0 {
            let _ = unsafe { sys::cuProfilerStop() };
            eprintln!("[profile] stop at pos={pos}");
        } else {
            return;
        }
    }
    if let Some(&(from, steps)) = windows.get(*next) {
        if pos >= from {
            let _ = unsafe { sys::cuProfilerStart() };
            *next += 1;
            *left = steps;
            eprintln!("[profile] start at pos={pos} for {steps} steps");
        }
    }
}

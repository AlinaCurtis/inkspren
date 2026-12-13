//! Loopback-only Messages API for `inkling-2-mini`, with JSON or SSE responses.
//! Supports text, base64 PNG/JPEG images, and automatic client tools.
//! No tool execution or beta options.
//! Limits: 8 MiB text and JSON framing, a separate combined body-and-image budget
//! for media requests, bounded admission and output queues.
//! Native clients on this machine are trusted; browser requests are not supported.
//! Local requests can reuse exact canonical prompt prefixes.

use axum::body::{Body, BodyDataStream, Bytes};
use axum::extract::{DefaultBodyLimit, FromRequest, Request as HttpRequest, State};
use axum::http::{
    header::{CONTENT_TYPE, HOST},
    uri::Authority,
    HeaderValue, StatusCode,
};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{
    future::{select, Either},
    Stream,
};
use serde_json::value::RawValue;
use serde_json::{json, Map, Value};
use std::future::IntoFuture;
use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::{pin, Pin};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};

pub mod cache_control;
pub mod media;
pub mod parking;
pub mod prefix;
mod stream;
pub mod tools;

pub use prefix::PrefixAccess;
#[cfg(test)]
use prefix::PrefixScope;

use tools::{Call, Tool, Turn};

const MODEL: &str = "inkling-2-mini";
/// Text and JSON framing, excluding canonical base64 image payloads.
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
/// The strict combined budget for a media request: the body (including base64
/// image text) plus the decoded compressed image bytes. The body alone already
/// carries 4/3 of each image, so this double-counts on purpose.
const MAX_MEDIA_BYTES: usize = 32 * 1024 * 1024;
const BODY_TIMEOUT: Duration = Duration::from_secs(10);
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Sampling {
    pub fn of(opts: &inkspren_core::Opts) -> Self {
        Self { temp: opts.temp, top_k: opts.top_k, top_p: opts.top_p }
    }
}

impl Default for Sampling {
    fn default() -> Self {
        Self { temp: 1.0, top_k: 64, top_p: 0.95 }
    }
}

pub struct Request {
    pub system: Option<String>,
    pub messages: Vec<Turn>,
    pub tools: Vec<Tool>,
    pub max_tokens: usize,
    pub sampling: Sampling,
    pub prefix_access: PrefixAccess,
    pub cache_marks: Vec<cache_control::Mark>,
    /// Per-request thinking effort from `output_config.effort`; `None` uses the server's.
    pub effort: Option<String>,
}

impl std::fmt::Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Request")
            .field("system", &self.system)
            .field("messages", &self.messages)
            .field("tools", &self.tools)
            .field("max_tokens", &self.max_tokens)
            .field("prefix_access", &self.prefix_access)
            .field("cache_marks", &self.cache_marks)
            .field("effort", &self.effort)
            .finish_non_exhaustive()
    }
}

pub struct Reply {
    pub text: String,
    /// Calls are supplied only after the worker has validated the complete output.
    pub calls: Vec<Call>,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub capped: bool,
    /// The worker's one serialization of a non-streaming reply, made while the output
    /// budget is measured. The response embeds these bytes verbatim.
    pub serialized: Serialized,
}

/// JSON of the text and of each actionable call's name and input.
#[derive(Default)]
pub struct Serialized {
    text: Vec<u8>,
    calls: Vec<(Vec<u8>, Vec<u8>)>,
}

fn json_bytes<T: serde_core::Serialize + ?Sized>(value: &T) -> Vec<u8> {
    serde_json::to_vec(value).expect("serializing to memory cannot fail")
}

impl Reply {
    fn tool_calls(&self) -> &[Call] {
        // A capped turn is never actionable, even if an earlier call closed.
        if self.capped {
            &[]
        } else {
            &self.calls
        }
    }

    fn stop_reason(&self) -> &'static str {
        if self.capped {
            "max_tokens"
        } else if !self.calls.is_empty() {
            "tool_use"
        } else {
            "end_turn"
        }
    }
}

#[derive(Debug, facet::Facet)]
#[repr(u8)]
#[facet(derive(Error))]
pub enum Failure {
    /// invalid request: {0}
    Invalid(String),
    /// server capacity exceeded: {0}
    Capacity(&'static str),
    /// internal server error: {0}
    Internal(String),
    /// request cancelled
    Cancelled,
}

pub type Outcome = Result<Reply, Failure>;

/// Serializes a non-streaming reply once. The budget counts the JSON bytes that will be
/// sent for the text and for each actionable call's name and input; the same bytes are
/// kept for the response.
fn bounded_reply(mut reply: Reply, bytes: usize, streaming: bool) -> Outcome {
    let over_budget = || Failure::Internal("Messages reply exceeds configured output budget".into());
    if streaming {
        drop(std::mem::take(&mut reply.text));
        return Ok(reply);
    }
    let text = json_bytes(&reply.text);
    if text.len() > bytes {
        return Err(over_budget());
    }
    let mut used = text.len();
    let mut calls = Vec::with_capacity(reply.tool_calls().len());
    for call in reply.tool_calls() {
        let name = json_bytes(&call.name);
        let input = json_bytes(&call.input);
        used += name.len() + input.len();
        if used > bytes {
            return Err(over_budget());
        }
        calls.push((name, input));
    }
    reply.serialized = Serialized { text, calls };
    Ok(reply)
}

pub use stream::OutputReady;

pub struct Output {
    reply: oneshot::Sender<Outcome>,
    stream: Option<stream::Producer>,
    output_bytes: usize,
    serial: bool,
}

impl Output {
    /// Commit the stream after validation and before prefill. False means stop.
    pub fn start(&mut self, input_tokens: usize) -> bool {
        !self.cancelled()
            && self
                .stream
                .as_mut()
                .is_none_or(|stream| stream.start(input_tokens))
    }

    /// Emit visible UTF-8 text. False means stop, including in JSON mode.
    pub fn delta(&mut self, text: &str) -> bool {
        if self.cancelled() {
            return false;
        }
        if text.is_empty() {
            return true;
        }
        self.stream
            .as_mut()
            .is_none_or(|stream| stream.delta(text) && (!self.serial || stream.drain_serial()))
    }

    /// Emit UTF-8 thinking text as an Anthropic `thinking_delta` SSE event.
    pub fn thinking_delta(&mut self, text: &str) -> bool {
        if self.cancelled() {
            return false;
        }
        if text.is_empty() {
            return true;
        }
        self.stream.as_mut().is_none_or(|stream| {
            stream.thinking_delta(text) && (!self.serial || stream.drain_serial())
        })
    }

    pub fn cancelled(&self) -> bool {
        self.reply.is_closed()
            || self
                .stream
                .as_ref()
                .is_some_and(stream::Producer::cancelled)
    }

    pub fn ready(&mut self, now: Instant) -> OutputReady {
        if self.cancelled() {
            OutputReady::Cancelled
        } else {
            self.stream
                .as_mut()
                .map_or(OutputReady::Ready, |stream| stream.ready(now))
        }
    }

    fn finish(self, outcome: Outcome) {
        let outcome = outcome
            .and_then(|reply| bounded_reply(reply, self.output_bytes, self.stream.is_some()));
        if let Some(stream) = self.stream {
            stream.finish(self.reply, outcome);
        } else {
            let _ = self.reply.send(outcome);
        }
    }
}

#[derive(Clone, Copy)]
pub struct QueueLimits {
    admitted: usize,
    output_bytes: usize,
}

impl QueueLimits {
    pub fn new(admitted: usize, output_bytes: usize) -> inkspren_core::Result<Self> {
        if !(1..=Semaphore::MAX_PERMITS).contains(&admitted) {
            return Err(inkspren_core::ConfigError::QueueAdmittedOutOfRange.into());
        }
        if !(2..=Semaphore::MAX_PERMITS.min(u32::MAX as usize)).contains(&output_bytes) {
            return Err(inkspren_core::ConfigError::QueueOutputBufferOutOfRange.into());
        }
        Ok(Self {
            admitted,
            output_bytes,
        })
    }
}

pub struct Job {
    request: Request,
    output: Output,
    completion: Completion,
}

pub struct Completion {
    request_id: String,
    _permit: Arc<OwnedSemaphorePermit>,
}

impl Completion {
    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    pub fn finish(self, output: Output, outcome: Outcome) {
        output.finish(outcome);
    }
}

impl Job {
    #[cfg(test)]
    pub fn cancelled(&self) -> bool {
        self.output.cancelled()
    }

    pub fn start_parts(self) -> (Request, Output, Completion) {
        (self.request, self.output, self.completion)
    }

    fn execute(self, infer: &mut impl FnMut(Request, &mut Output, &str) -> Outcome) {
        let (request, mut output, completion) = self.start_parts();
        let outcome = if output.cancelled() {
            Err(Failure::Cancelled)
        } else {
            infer(request, &mut output, completion.request_id())
        };
        completion.finish(output, outcome);
    }
}

#[derive(Clone)]
struct App {
    jobs: mpsc::Sender<Job>,
    sampling: Sampling,
    admission: Arc<Semaphore>,
    wake: Arc<Wake>,
    stopping: Arc<AtomicBool>,
    output_bytes: usize,
}

/// Shared stop flag that wakes the worker when triggered.
#[derive(Clone, Default)]
pub struct Stop {
    stopping: Arc<AtomicBool>,
    wake: Arc<Wake>,
}

impl Stop {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn trigger(&self) {
        self.stopping.store(true, Ordering::Release);
        self.wake.notify();
    }

    pub fn requested(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }
}

/// Wake flag for the inference worker's idle wait. HTTP threads only set it and signal.
#[derive(Default)]
pub struct Wake {
    pending: Mutex<bool>,
    signal: Condvar,
}

impl Wake {
    fn pending(&self) -> std::sync::MutexGuard<'_, bool> {
        self.pending.lock().unwrap_or_else(|error| error.into_inner())
    }

    pub fn notify(&self) {
        *self.pending() = true;
        self.signal.notify_all();
    }

    /// Wait only when no sequence is runnable. A notification survives a race with the
    /// scheduler's last readiness check; timer wakes are absolute.
    fn wait(&self, deadline: Option<Instant>) {
        let mut pending = self.pending();
        while !*pending {
            let Some(deadline) = deadline else {
                pending = self.signal.wait(pending).unwrap_or_else(|error| error.into_inner());
                continue;
            };
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            (pending, _) = self
                .signal
                .wait_timeout(pending, left)
                .unwrap_or_else(|error| error.into_inner());
        }
        *pending = false;
    }
}

pub struct Worker {
    jobs: mpsc::Receiver<Job>,
    wake: Arc<Wake>,
    stopping: Arc<AtomicBool>,
}

impl Worker {
    pub fn try_recv(&mut self) -> Result<Job, mpsc::error::TryRecvError> {
        self.jobs.try_recv()
    }

    pub fn wait(&self, deadline: Option<Instant>) {
        self.wake.wait(deadline);
    }

    pub fn stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }

    pub fn close(&mut self) {
        self.jobs.close();
    }
}

/// Exit without dropping GPU owners: a poisoned context may hang in teardown.
/// The managed unit restarts this exit status, not ordinary startup errors.
pub fn worker_failed(error: impl std::fmt::Display) -> ! {
    eprintln!("[inkspren] fatal Messages worker failure: {error}");
    // SAFETY: _exit terminates every thread without running Rust or driver cleanup.
    unsafe { libc::_exit(70) }
}

thread_local! {
    static DRIVING_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn driving_worker() -> bool {
    DRIVING_WORKER.get()
}

pub fn run_worker(
    port: u16,
    limits: QueueLimits,
    sampling: Sampling,
    drive: impl FnOnce(Worker) -> inkspren_core::Result<()>,
) -> inkspren_core::Result<()> {
    run_worker_on(SocketAddr::from((Ipv4Addr::LOCALHOST, port)), limits, sampling, drive)
}

pub fn run_worker_on(
    bind: SocketAddr,
    limits: QueueLimits,
    sampling: Sampling,
    drive: impl FnOnce(Worker) -> inkspren_core::Result<()>,
) -> inkspren_core::Result<()> {
    run_worker_on_stoppable(bind, limits, sampling, Stop::new(), drive)
}

pub fn run_worker_on_stoppable(
    bind: SocketAddr,
    limits: QueueLimits,
    sampling: Sampling,
    stop: Stop,
    drive: impl FnOnce(Worker) -> inkspren_core::Result<()>,
) -> inkspren_core::Result<()> {
    // Binding is startup, not a worker failure (for example, a configured port in use).
    let listener = std::net::TcpListener::bind(bind)?;
    listener.set_nonblocking(true)?;
    let (sender, worker, wake) = channel(limits, &stop);
    let (shutdown, stopped) = oneshot::channel::<()>();
    let http = spawn_http(listener, bind.ip(), limits, sender, wake, stop.stopping, stopped, sampling)?;
    let previous = DRIVING_WORKER.replace(true);
    let result = drive(worker);
    DRIVING_WORKER.set(previous);
    if let Err(error) = result {
        worker_failed(error);
    }
    let _ = shutdown.send(());
    match http.join() {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => worker_failed(error),
        Err(_) => worker_failed("Messages HTTP thread panicked"),
    }
}

/// The queue halves of one worker: the router side and the inference side.
fn channel(limits: QueueLimits, stop: &Stop) -> (mpsc::Sender<Job>, Worker, Arc<Wake>) {
    let (sender, jobs) = mpsc::channel(limits.admitted);
    let wake = stop.wake.clone();
    (
        sender,
        Worker {
            jobs,
            wake: wake.clone(),
            stopping: stop.stopping.clone(),
        },
        wake,
    )
}

/// The listener thread of `run_worker_on`.
fn spawn_http(
    listener: std::net::TcpListener,
    bind_ip: IpAddr,
    limits: QueueLimits,
    sender: mpsc::Sender<Job>,
    wake: Arc<Wake>,
    stopping: Arc<AtomicBool>,
    stopped: oneshot::Receiver<()>,
    sampling: Sampling,
) -> io::Result<thread::JoinHandle<io::Result<()>>> {
    thread::Builder::new()
        .name("inkling-http".into())
        .spawn(move || {
            let exit_wake = wake.clone();
            let result = (|| -> io::Result<()> {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                runtime.block_on(async move {
                    let listener = tokio::net::TcpListener::from_std(listener)?;
                    let addr = listener.local_addr()?;
                    let app = router_with_bind(sender, bind_ip, limits, wake, stopping, sampling);
                    eprintln!("[inkspren] Messages ready at http://{addr}/v1/messages");
                    let serve = axum::serve(listener, app).into_future();
                    match select(pin!(serve), stopped).await {
                        Either::Left((result, _)) => result,
                        Either::Right(_) => Ok(()),
                    }
                })
            })();
            exit_wake.notify();
            result
        })
}

/// The default single-active limits of `run`, shared with the host fixture worker.
fn serial_limits() -> inkspren_core::Result<QueueLimits> {
    QueueLimits::new(1, 64 * 1024)
}

pub fn run<T>(
    port: u16,
    sampling: Sampling,
    state: T,
    infer: impl FnMut(&mut T, Request, &mut Output, &str) -> Outcome,
    idle: impl FnMut(&mut T) -> inkspren_core::Result<Option<Instant>>,
) -> inkspren_core::Result<()> {
    run_on(SocketAddr::from((Ipv4Addr::LOCALHOST, port)), sampling, state, infer, idle)
}

pub fn run_on<T>(
    bind: SocketAddr,
    sampling: Sampling,
    state: T,
    infer: impl FnMut(&mut T, Request, &mut Output, &str) -> Outcome,
    idle: impl FnMut(&mut T) -> inkspren_core::Result<Option<Instant>>,
) -> inkspren_core::Result<()> {
    run_on_stoppable(bind, sampling, Stop::new(), state, infer, idle, |_| Ok(()))
}

pub fn run_on_stoppable<T>(
    bind: SocketAddr,
    sampling: Sampling,
    stop: Stop,
    state: T,
    infer: impl FnMut(&mut T, Request, &mut Output, &str) -> Outcome,
    idle: impl FnMut(&mut T) -> inkspren_core::Result<Option<Instant>>,
    on_stop: impl FnOnce(&mut T) -> inkspren_core::Result<()>,
) -> inkspren_core::Result<()> {
    run_worker_on_stoppable(bind, serial_limits()?, sampling, stop, |worker| {
        drive_serial_stoppable(worker, state, infer, idle, on_stop)
    })
}

pub fn run_serial<T>(
    port: u16,
    limits: QueueLimits,
    sampling: Sampling,
    state: T,
    infer: impl FnMut(&mut T, Request, &mut Output, &str) -> Outcome,
    idle: impl FnMut(&mut T) -> inkspren_core::Result<Option<Instant>>,
) -> inkspren_core::Result<()> {
    run_worker(port, limits, sampling, |worker| drive_serial(worker, state, infer, idle))
}

/// The single-active job loop: execute one job at a time, and when none is queued,
/// sleep on the wake flag bounded by the state's idle deadline.
fn drive_serial<T>(
    worker: Worker,
    state: T,
    infer: impl FnMut(&mut T, Request, &mut Output, &str) -> Outcome,
    idle: impl FnMut(&mut T) -> inkspren_core::Result<Option<Instant>>,
) -> inkspren_core::Result<()> {
    drive_serial_stoppable(worker, state, infer, idle, |_| Ok(()))
}

fn drive_serial_stoppable<T>(
    mut worker: Worker,
    mut state: T,
    mut infer: impl FnMut(&mut T, Request, &mut Output, &str) -> Outcome,
    mut idle: impl FnMut(&mut T) -> inkspren_core::Result<Option<Instant>>,
    on_stop: impl FnOnce(&mut T) -> inkspren_core::Result<()>,
) -> inkspren_core::Result<()> {
    loop {
        use mpsc::error::TryRecvError;
        if worker.stopping() {
            worker.close();
            while let Ok(job) = worker.try_recv() {
                let (_, output, completion) = job.start_parts();
                completion.finish(output, Err(Failure::Capacity("server shutting down")));
            }
            on_stop(&mut state)?;
            return Ok(());
        }
        match worker.try_recv() {
            Ok(mut job) => {
                job.output.serial = true;
                job.execute(&mut |request, output, id| infer(&mut state, request, output, id));
            }
            Err(TryRecvError::Disconnected) => return Ok(()),
            Err(TryRecvError::Empty) => worker.wait(idle(&mut state)?),
        }
    }
}

/// The single-active worker without its listener, for host tests: the real router goes
/// to the caller for in-process `oneshot` requests, and `OfflineSerial::drive` runs the
/// real serial loop on the caller's thread (the engine must not cross threads). The
/// Notify the returned wake flag after dropping the router, just as the listener does on exit.
#[cfg(test)]
pub fn offline_serial<T, I, D>(
    state: T,
    infer: I,
    idle: D,
) -> inkspren_core::Result<(Router, OfflineSerial<T, I, D>, Arc<Wake>)>
where
    I: FnMut(&mut T, Request, &mut Output, &str) -> Outcome,
    D: FnMut(&mut T) -> inkspren_core::Result<Option<Instant>>,
{
    let limits = serial_limits()?;
    let stop = Stop::new();
    let (sender, worker, wake) = channel(limits, &stop);
    let router = router_with_limits(sender, limits, wake.clone(), stop.stopping, Sampling::default());
    Ok((router, OfflineSerial { worker, state, infer, idle }, wake))
}

/// The drive half of `offline_serial`.
#[cfg(test)]
pub struct OfflineSerial<T, I, D> {
    worker: Worker,
    state: T,
    infer: I,
    idle: D,
}

#[cfg(test)]
impl<T, I, D> OfflineSerial<T, I, D>
where
    I: FnMut(&mut T, Request, &mut Output, &str) -> Outcome,
    D: FnMut(&mut T) -> inkspren_core::Result<Option<Instant>>,
{
    pub fn drive(self) -> inkspren_core::Result<()> {
        drive_serial(self.worker, self.state, self.infer, self.idle)
    }
}

#[cfg(test)]
fn router(jobs: mpsc::Sender<Job>) -> Router {
    router_with_limits(
        jobs,
        QueueLimits::new(1, 64 * 1024).unwrap(),
        Arc::new(Wake::default()),
        Arc::new(AtomicBool::new(false)),
        Sampling::default(),
    )
}

#[cfg(test)]
fn router_with_limits(
    jobs: mpsc::Sender<Job>,
    limits: QueueLimits,
    wake: Arc<Wake>,
    stopping: Arc<AtomicBool>,
    sampling: Sampling,
) -> Router {
    router_with_bind(jobs, IpAddr::V4(Ipv4Addr::LOCALHOST), limits, wake, stopping, sampling)
}

fn router_with_bind(
    jobs: mpsc::Sender<Job>,
    bind_ip: IpAddr,
    limits: QueueLimits,
    wake: Arc<Wake>,
    stopping: Arc<AtomicBool>,
    sampling: Sampling,
) -> Router {
    Router::new()
        .route("/v1/messages", post(messages))
        .route("/v1/models", get(models))
        .method_not_allowed_fallback(|| async {
            ApiError::new(
                StatusCode::METHOD_NOT_ALLOWED,
                "invalid_request_error",
                "method not allowed",
            )
        })
        .fallback(|| async {
            ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "unknown route")
        })
        .layer(DefaultBodyLimit::max(MAX_MEDIA_BYTES))
        .layer(middleware::from_fn_with_state(bind_ip, native_host_check))
        .with_state(App {
            jobs,
            admission: Arc::new(Semaphore::new(limits.admitted)),
            wake,
            stopping,
            output_bytes: limits.output_bytes,
            sampling,
        })
}

async fn models(State(app): State<App>) -> Result<Json<Value>, ApiError> {
    if app.jobs.is_closed() || app.stopping.load(Ordering::Acquire) {
        return Err(ApiError::unavailable());
    }
    Ok(Json(json!({
        "data": [{"id": MODEL, "type": "model", "display_name": "Inkling 2 Mini"}],
        "first_id": MODEL,
        "last_id": MODEL,
        "has_more": false,
    })))
}

/// Dropped after the response's receivers; the worker can then observe cancellation.
struct ClientLease {
    _permit: Arc<OwnedSemaphorePermit>,
    wake: Arc<Wake>,
}

impl Drop for ClientLease {
    fn drop(&mut self) {
        self.wake.notify();
    }
}

/// Measures the body while an extractor consumes it, so the media limit sees
/// the exact request size whatever the extractor is.
struct MeasuredBody {
    inner: BodyDataStream,
    measured: Arc<AtomicUsize>,
}

impl Stream for MeasuredBody {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match Pin::new(&mut self.inner).poll_next(cx) {
            Poll::Ready(Some(Ok(bytes))) => {
                self.measured.fetch_add(bytes.len(), Ordering::Relaxed);
                Poll::Ready(Some(Ok(bytes)))
            }
            other => other,
        }
    }
}

struct AdmittedBody {
    body: BodyDataStream,
    lease: Option<ClientLease>,
}

impl Stream for AdmittedBody {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = Pin::new(&mut self.body).poll_next(cx);
        if item.is_ready() && matches!(item, Poll::Ready(None) | Poll::Ready(Some(Err(_)))) {
            self.lease.take();
        }
        item
    }
}

fn admitted_response(response: Response, lease: ClientLease) -> Response {
    response.map(|body| {
        Body::from_stream(AdmittedBody {
            body: body.into_data_stream(),
            lease: Some(lease),
        })
    })
}

fn is_loopback_host(authority: &Authority) -> bool {
    let host = authority.host();
    (host == "127.0.0.1" || host == "[::1]" || host.eq_ignore_ascii_case("localhost"))
        && !authority.as_str().contains('@')
        && (authority.as_str().len() == host.len() || authority.port_u16().is_some())
}

fn is_allowed_host(bind_ip: IpAddr, authority: &Authority) -> bool {
    if authority.as_str().contains('@') {
        return false;
    }
    let host = authority.host();
    if authority.as_str().len() != host.len() && authority.port_u16().is_none() {
        return false;
    }
    if bind_ip.is_loopback() {
        return is_loopback_host(authority);
    }
    if bind_ip.is_unspecified() {
        return !host.is_empty();
    }
    if is_loopback_host(authority) || host.eq_ignore_ascii_case("host.docker.internal") {
        return true;
    }
    let stripped = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    stripped.parse::<IpAddr>().is_ok_and(|ip| ip == bind_ip)
}

async fn native_host_check(
    State(bind_ip): State<IpAddr>,
    req: HttpRequest,
    next: Next,
) -> Result<Response, ApiError> {
    let headers = req.headers();
    let mut hosts = headers.get_all(HOST).iter();
    let allowed = |a: &Authority| is_allowed_host(bind_ip, a);
    if !hosts
        .next()
        .and_then(|h| Authority::try_from(h.as_bytes()).ok())
        .as_ref()
        .is_some_and(allowed)
        || hosts.next().is_some()
        || !req.uri().authority().is_none_or(allowed)
    {
        return Err(ApiError::forbidden(if bind_ip.is_loopback() {
            "a loopback Host is required"
        } else {
            "Host is not allowed for this listener"
        }));
    }
    if headers.contains_key("origin") || headers.contains_key("sec-fetch-site") {
        return Err(ApiError::forbidden("browser requests are not supported"));
    }
    Ok(next.run(req).await)
}

async fn messages(State(app): State<App>, req: HttpRequest) -> Result<Response, ApiError> {
    if app.jobs.is_closed() || app.stopping.load(Ordering::Acquire) {
        return Err(ApiError::unavailable());
    }
    // Standard Anthropic SDK clients (pi, LiteLLM, Claude Code) routinely send
    // `anthropic-beta` (e.g. interleaved-thinking, fine-grained-tool-streaming,
    // prompt-caching); ignore it rather than failing with 400.
    // Borrow the conversation scope before the body; a request without one is cold.
    let prefix_access = PrefixAccess::from_headers(req.headers());
    // Admit before consuming the body so concurrent requests cannot queue or buffer large inputs.
    let permit = Arc::new(app.admission.try_acquire_owned().map_err(|_| {
        ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "inference queue is full",
        )
    })?);
    let lease = ClientLease {
        _permit: permit.clone(),
        wake: app.wake.clone(),
    };
    // The extractor keeps every transport behaviour (content type, JSON, body
    // limit); the wrapping stream measures the exact body size alongside it.
    let measured = Arc::new(AtomicUsize::new(0));
    let (parts, body) = req.into_parts();
    let body = Body::from_stream(MeasuredBody {
        inner: body.into_data_stream(),
        measured: measured.clone(),
    });
    let Json(body) = tokio::time::timeout(
        BODY_TIMEOUT,
        Json::<Value>::from_request(HttpRequest::from_parts(parts, body), &()),
    )
    .await
    .map_err(|_| {
        ApiError::new(
            StatusCode::REQUEST_TIMEOUT,
            "invalid_request_error",
            "request body timed out",
        )
    })?
    .map_err(|err| {
        let kind = if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
            "request_too_large"
        } else {
            "invalid_request_error"
        };
        ApiError::new(err.status(), kind, err.body_text())
    })?;
    let (request, streaming) = decode_request(&body, measured.load(Ordering::Relaxed), prefix_access, app.sampling)?;
    let tools_enabled = !request.tools.is_empty();
    let suffix = id_suffix();
    let request_id = format!("req_{suffix}");
    let (reply, completion) = oneshot::channel();
    let (stream, response) = if streaming {
        let (producer, consumer) = stream::channel(app.output_bytes, app.wake.clone());
        (Some(producer), Some(consumer))
    } else {
        (None, None)
    };
    if app.stopping.load(Ordering::Acquire) {
        return Err(ApiError::unavailable());
    }
    app.jobs
        .try_send(Job {
            request,
            output: Output {
                reply,
                stream,
                output_bytes: app.output_bytes,
                serial: false,
            },
            completion: Completion {
                request_id: request_id.clone(),
                _permit: permit,
            },
        })
        .map_err(|_| ApiError::unavailable())?;
    app.wake.notify();

    let response = if let Some(response) = response {
        response
            .into_response(completion, tools_enabled, suffix)
            .await?
    } else {
        let reply = completion.await.map_err(|_| ApiError::unavailable())??;
        message_response(reply, &suffix, &request_id)
    };
    Ok(admitted_response(response, lease))
}

fn decode_request(
    body: &Value,
    body_len: usize,
    prefix_access: PrefixAccess,
    defaults: Sampling,
) -> Result<(Request, bool), ApiError> {
    let obj = object(body, "request body")?;
    check_fields(
        obj,
        &[
            "model",
            "messages",
            "max_tokens",
            "system",
            "stream",
            "tools",
            "tool_choice",
            "cache_control",
            "temperature",
            "top_k",
            "top_p",
            "thinking",
            "output_config",
            "metadata",
        ],
        "request",
    )?;
    for opt in ["thinking", "output_config", "metadata"] {
        if let Some(value) = obj.get(opt) {
            if !value.is_object() {
                return Err(ApiError::invalid(format!("{opt} must be a JSON object")));
            }
        }
    }
    let streaming = match obj.get("stream") {
        Some(value) => value
            .as_bool()
            .ok_or_else(|| ApiError::invalid("stream must be a boolean"))?,
        None => false,
    };
    match obj.get("model").and_then(Value::as_str) {
        Some(MODEL) => {}
        Some(_) => {
            return Err(ApiError::invalid(format!(
                "only model {MODEL:?} is supported"
            )))
        }
        None => return Err(ApiError::invalid("model must be a string")),
    }
    let max_tokens = obj
        .get("max_tokens")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n != 0)
        .ok_or_else(|| ApiError::invalid("max_tokens must be a positive representable integer"))?;
    let mut marks = cache_control::Builder::default();
    let tools = tools::decode_tools(obj, &mut marks)?;
    let system = obj
        .get("system")
        .map(|v| text(v, "system", cache_control::Site::System, &mut marks))
        .transpose()?;
    let messages = tools::decode_messages(obj, &tools, &mut marks)?;
    let (media_bytes, media_wire_bytes) = tools::media_bytes(&messages);
    if media_bytes > 0 {
        if body_len + media_bytes > MAX_MEDIA_BYTES {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request_too_large",
                format!(
                    "combined request body and image bytes exceed {MAX_MEDIA_BYTES} bytes"
                ),
            ));
        }
    }
    if body_len.saturating_sub(media_wire_bytes) > MAX_BODY_BYTES {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request_too_large",
            format!("request text and framing exceed {MAX_BODY_BYTES} bytes"),
        ));
    }
    let cache_marks = marks.finish(cache_control::ttl(obj, "request")?)?;
    Ok((
        Request {
            system,
            messages,
            tools,
            max_tokens,
            sampling: sampling(obj, defaults)?,
            prefix_access,
            cache_marks,
            effort: request_effort(obj)?,
        },
        streaming,
    ))
}

/// `output_config.effort`: thinking effort for this request, in the Messages API's words
/// (`low`, `medium`, `high`, `xhigh`, `max`), inkspren's (`none`, `minimal`), or a number
/// in `0..1`. It replaces the server's `--effort` in this request's system header.
fn request_effort(obj: &Map<String, Value>) -> Result<Option<String>, ApiError> {
    let Some(effort) = obj.get("output_config").and_then(|config| config.get("effort")) else {
        return Ok(None);
    };
    let in_range = |v: f64| (0.0..1.0).contains(&v);
    match effort {
        Value::String(level)
            if matches!(
                level.as_str(),
                "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
            ) || level.parse::<f64>().is_ok_and(in_range) =>
        {
            Ok(Some(level.clone()))
        }
        Value::Number(n) if n.as_f64().is_some_and(in_range) => Ok(Some(n.to_string())),
        _ => Err(ApiError::invalid(
            "output_config.effort must be none, minimal, low, medium, high, xhigh, max, or a number in 0..1",
        )),
    }
}

fn text(
    value: &Value,
    field: &str,
    site: cache_control::Site,
    marks: &mut cache_control::Builder,
) -> Result<String, ApiError> {
    if let Some(text) = value.as_str() {
        marks.block(site, text.len(), None)?;
        return Ok(text.to_owned());
    }
    let blocks = value.as_array().ok_or_else(|| {
        ApiError::invalid(format!("{field} must be a string or array of text blocks"))
    })?;
    let mut text = String::new();
    for (index, value) in blocks.iter().enumerate() {
        let field = format!("{field}[{index}]");
        let block = object(value, &field)?;
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {}
            Some(_) => {
                return Err(ApiError::invalid(format!(
                    "{field}: non-text blocks are not supported"
                )))
            }
            None => return Err(ApiError::invalid(format!("{field}.type must be a string"))),
        }
        check_fields(block, &["type", "text", "cache_control"], &field)?;
        text.push_str(
            block
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid(format!("{field}.text must be a string")))?,
        );
        marks.block(site, text.len(), cache_control::ttl(block, &field)?)?;
    }
    Ok(text)
}

fn sampling(obj: &Map<String, Value>, defaults: Sampling) -> Result<Sampling, ApiError> {
    let temp = match obj.get("temperature") {
        Some(value) => value
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or_else(|| ApiError::invalid("temperature must be a finite number >= 0"))?
            as f32,
        None => defaults.temp,
    };
    let top_k = match obj.get("top_k") {
        Some(value) => value
            .as_u64()
            .filter(|v| *v > 0 && *v <= usize::MAX as u64)
            .ok_or_else(|| ApiError::invalid("top_k must be a positive integer"))?
            as usize,
        None => defaults.top_k,
    };
    let top_p = match obj.get("top_p") {
        Some(value) => value
            .as_f64()
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .ok_or_else(|| ApiError::invalid("top_p must be a number from 0 to 1"))?
            as f32,
        None => defaults.top_p,
    };
    Ok(Sampling { temp, top_k, top_p })
}

fn object<'a>(value: &'a Value, field: &str) -> Result<&'a Map<String, Value>, ApiError> {
    value
        .as_object()
        .ok_or_else(|| ApiError::invalid(format!("{field} must be an object")))
}

fn check_fields(obj: &Map<String, Value>, allowed: &[&str], field: &str) -> Result<(), ApiError> {
    if let Some(key) = obj.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(ApiError::invalid(format!(
            "{field}: field {key:?} is not supported"
        )));
    }
    Ok(())
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            message: message.into(),
        }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }

    fn forbidden(message: &'static str) -> Self {
        Self::new(StatusCode::FORBIDDEN, "permission_error", message)
    }

    fn unavailable() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "inference worker unavailable",
        )
    }
}

impl From<Failure> for ApiError {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Invalid(message) => Self::invalid(message),
            Failure::Capacity(message) => Self::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                message,
            ),
            Failure::Internal(details) => {
                eprintln!("[inkspren] inference failed: {details}");
                Self::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    "inference failed",
                )
            }
            Failure::Cancelled => Self::new(
                StatusCode::REQUEST_TIMEOUT,
                "api_error",
                "inference cancelled",
            ),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let request_id = format!("req_{}", id_suffix());
        json_response(
            self.status,
            &request_id,
            json!({
                "type": "error",
                "error": { "type": self.kind, "message": self.message },
                "request_id": request_id,
            }),
        )
    }
}

fn id_suffix() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let sequence = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    format!("{:08x}{nanos:032x}{sequence:016x}", std::process::id())
}

fn json_response(status: StatusCode, request_id: &str, body: Value) -> Response {
    with_request_id((status, Json(body)).into_response(), request_id)
}

fn raw_json_response(status: StatusCode, request_id: &str, body: Vec<u8>) -> Response {
    with_request_id(
        (status, [(CONTENT_TYPE, "application/json")], body).into_response(),
        request_id,
    )
}

fn with_request_id(mut response: Response, request_id: &str) -> Response {
    response.headers_mut().insert(
        "request-id",
        HeaderValue::from_str(request_id).expect("hex request ID"),
    );
    response
}

fn message_response(reply: Reply, suffix: &str, request_id: &str) -> Response {
    raw_json_response(StatusCode::OK, request_id, message_body(reply, suffix))
}

/// Assembles the message around the worker's serialized blocks, in the field order of the
/// streaming `message`. The text, names and inputs are embedded as raw JSON values, so
/// they are serialized exactly once.
fn message_body(reply: Reply, suffix: &str) -> Vec<u8> {
    let reply = Message {
        id: format!("msg_{suffix}"),
        stop_reason: reply.stop_reason(),
        input_tokens: reply.input_tokens,
        output_tokens: reply.output_tokens,
        content: content_blocks(reply.serialized, suffix),
    };
    serde_json::to_vec(&reply).expect("serializing to memory cannot fail")
}

fn content_blocks(serialized: Serialized, suffix: &str) -> Vec<Block> {
    let Serialized { text, calls } = serialized;
    let mut blocks = Vec::new();
    // `""` is the serialization of an empty text, which is omitted before tool blocks.
    if text != b"\"\"" || calls.is_empty() {
        blocks.push(Block::Text(raw(text)));
    }
    let first_tool = blocks.len();
    blocks.extend(calls.into_iter().enumerate().map(|(index, (name, input))| Block::ToolUse {
        id: format!("toolu_{suffix}_{}", first_tool + index),
        name: raw(name),
        input: raw(input),
    }));
    blocks
}

/// JSON the worker serialized, kept verbatim as one raw value.
fn raw(bytes: Vec<u8>) -> Box<RawValue> {
    RawValue::from_string(String::from_utf8(bytes).expect("JSON is UTF-8"))
        .expect("serialized JSON is valid")
}

enum Block {
    Text(Box<RawValue>),
    ToolUse {
        id: String,
        name: Box<RawValue>,
        input: Box<RawValue>,
    },
}

impl serde_core::Serialize for Block {
    fn serialize<S: serde_core::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde_core::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        match self {
            Self::Text(text) => {
                map.serialize_entry("type", "text")?;
                map.serialize_entry("text", text)
            }
            Self::ToolUse { id, name, input } => {
                map.serialize_entry("type", "tool_use")?;
                map.serialize_entry("id", id)?;
                map.serialize_entry("name", name)?;
                map.serialize_entry("input", input)
            }
        }?;
        map.end()
    }
}

struct Message {
    id: String,
    content: Vec<Block>,
    stop_reason: &'static str,
    input_tokens: usize,
    output_tokens: usize,
}

impl serde_core::Serialize for Message {
    fn serialize<S: serde_core::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde_core::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(8))?;
        map.serialize_entry("id", &self.id)?;
        map.serialize_entry("type", "message")?;
        map.serialize_entry("role", "assistant")?;
        map.serialize_entry("model", MODEL)?;
        map.serialize_entry("content", &self.content)?;
        map.serialize_entry("stop_reason", self.stop_reason)?;
        map.serialize_entry("stop_sequence", &Option::<()>::None)?;
        map.serialize_entry("usage", &Usage(self.input_tokens, self.output_tokens))?;
        map.end()
    }
}

struct Usage(usize, usize);

impl serde_core::Serialize for Usage {
    fn serialize<S: serde_core::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde_core::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("input_tokens", &self.0)?;
        map.serialize_entry("output_tokens", &self.1)?;
        map.end()
    }
}

/// Streaming events carry one message envelope or content block each.
fn message(
    suffix: &str,
    content: Value,
    stop_reason: Option<&str>,
    input_tokens: usize,
    output_tokens: usize,
) -> Value {
    json!({
        "id": format!("msg_{suffix}"),
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": null,
        "usage": { "input_tokens": input_tokens, "output_tokens": output_tokens },
    })
}

fn tool_block(suffix: &str, index: usize, name: &str, input: &Value) -> Value {
    json!({
        "type": "tool_use",
        "id": format!("toolu_{suffix}_{index}"),
        "name": name,
        "input": input,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body, Bytes};
    use axum::http::header::CONTENT_TYPE;
    use futures_util::{FutureExt, Stream, StreamExt};
    use std::collections::HashSet;
    use std::future::Future;
    use std::sync::mpsc as sync_mpsc;
    use tower::ServiceExt;

    const TEST_TIMEOUT: Duration = Duration::from_secs(5);

    async fn within<F: Future>(future: F) -> F::Output {
        tokio::time::timeout(TEST_TIMEOUT, future)
            .await
            .expect("fake worker stalled")
    }

    fn valid_body() -> Value {
        json!({
            "model": MODEL,
            "max_tokens": 12,
            "system": [{"type": "text", "text": "a"}, {"type": "text", "text": " b"}],
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": [{"type": "text", "text": "second"}]},
                {"role": "user", "content": "third"}
            ],
            "stream": false
        })
    }

    fn tools_body(streaming: bool) -> Value {
        let mut body = valid_body();
        body["stream"] = json!(streaming);
        body["tools"] = json!([{
            "name": "lookup",
            "description": "Look up a place by name",
            "input_schema": {"type": "object", "properties": {"place": {"type": "string"}}},
        }]);
        body["tool_choice"] = json!({"type": "auto"});
        body
    }

    fn tool_reply(text: &str, capped: bool) -> Reply {
        Reply {
            text: text.into(),
            calls: ["雪", "café\n\""]
                .into_iter()
                .map(|place| Call {
                    name: "lookup".into(),
                    input: json!({"place": place}),
                })
                .collect(),
            input_tokens: 91,
            output_tokens: 12,
            capped,
            serialized: Serialized::default(),
        }
    }

    fn assert_tool_block(block: &Value, name: &str, input: &Value, ids: &mut HashSet<String>) {
        assert_eq!(block["type"], "tool_use");
        assert_eq!(block["name"], name);
        assert_eq!(&block["input"], input);
        let id = block["id"].as_str().unwrap();
        assert!(id.starts_with("toolu_"));
        assert!(ids.insert(id.to_owned()), "reused tool ID {id}");
    }

    fn post_request(body: Value) -> HttpRequest {
        axum::http::Request::post("/v1/messages")
            .header(HOST, "localhost:43127")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    fn scope_headers(mut request: HttpRequest, values: &[(&'static str, &[u8])]) -> HttpRequest {
        for (name, value) in values {
            request
                .headers_mut()
                .append(*name, HeaderValue::from_bytes(value).unwrap());
        }
        request
    }

    fn scope_request(request: HttpRequest, session: &str, conversation: &str) -> HttpRequest {
        scope_headers(
            request,
            &[
                (prefix::SESSION_HEADER, session.as_bytes()),
                (prefix::CONVERSATION_HEADER, conversation.as_bytes()),
            ],
        )
    }

    fn header_names(response: &Response) -> Vec<String> {
        let mut names: Vec<String> = response
            .headers()
            .keys()
            .map(|name| name.as_str().to_owned())
            .collect();
        names.sort_unstable();
        names
    }

    fn reply(text: &str) -> Reply {
        Reply {
            text: text.into(),
            calls: Vec::new(),
            input_tokens: 56,
            output_tokens: 1,
            capped: false,
            serialized: Serialized::default(),
        }
    }

    #[test]
    fn message_body_is_the_envelope_around_the_serialized_blocks() {
        let mut tooled = tool_reply("snowman 雪", false);
        tooled.serialized = Serialized {
            text: serde_json::to_vec(&tooled.text).unwrap(),
            calls: tooled
                .tool_calls()
                .iter()
                .map(|call| {
                    (
                        serde_json::to_vec(&call.name).unwrap(),
                        serde_json::to_vec(&call.input).unwrap(),
                    )
                })
                .collect(),
        };
        let body = message_body(tooled, "0123456789abcdef");
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap(),
            json!({
                "id": "msg_0123456789abcdef",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [
                    {"type": "text", "text": "snowman 雪"},
                    {"type": "tool_use", "id": "toolu_0123456789abcdef_1", "name": "lookup", "input": {"place": "雪"}},
                    {"type": "tool_use", "id": "toolu_0123456789abcdef_2", "name": "lookup", "input": {"place": "café\n\""}},
                ],
                "stop_reason": "tool_use",
                "stop_sequence": null,
                "usage": {"input_tokens": 91, "output_tokens": 12},
            })
        );
    }

    async fn json_body(response: Response) -> Value {
        let bytes = to_bytes(response.into_body(), MAX_BODY_BYTES)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    async fn assert_error(response: Response, status: StatusCode, kind: &str) -> Value {
        assert_eq!(response.status(), status);
        let request_id = response.headers()["request-id"]
            .to_str()
            .unwrap()
            .to_owned();
        let response = json_body(response).await;
        assert!(request_id.starts_with("req_"));
        assert_eq!(response["request_id"], request_id);
        assert_eq!(response["type"], "error");
        assert_eq!(response["error"]["type"], kind);
        assert!(!response["error"]["message"].as_str().unwrap().is_empty());
        response
    }

    #[tokio::test]
    async fn text_messages_round_trip() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let mut last_request_id = None;
        let mut last_message_id = Value::Null;
        for (capped, reason) in [(false, "end_turn"), (true, "max_tokens")] {
            let mut body = valid_body();
            let history = "x".repeat(512 * 1024);
            body["messages"][2]["content"] = json!(&history);
            let answer = tokio::spawn(app.clone().oneshot(post_request(body)));
            let job = within(worker.recv()).await.unwrap();
            assert_eq!(job.request.system.as_deref(), Some("a b"));
            assert_eq!(
                job.request.messages,
                [
                    Turn::User("first".into()),
                    Turn::Assistant {
                        thinking: String::new(),
                        text: "second".into(),
                        calls: Vec::new()
                    },
                    Turn::User(history),
                ]
            );
            assert_eq!(job.request.max_tokens, 12);
            assert!(job.request.tools.is_empty());
            job.execute(&mut |_, output, _| {
                assert!(output.start(56));
                assert!(output.delta("not the JSON reply"));
                Ok(Reply {
                    text: "answer".into(),
                    calls: Vec::new(),
                    input_tokens: 56,
                    output_tokens: 12,
                    capped,
                    serialized: Serialized::default(),
                })
            });
            let response = answer.await.unwrap().unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let request_id = Some(response.headers()["request-id"].clone());
            assert_ne!(request_id, last_request_id);
            last_request_id = request_id;
            let answer = json_body(response).await;
            assert!(answer["id"].as_str().unwrap().starts_with("msg_"));
            assert_ne!(answer["id"], last_message_id);
            last_message_id = answer["id"].clone();
            assert_eq!(answer["model"], MODEL);
            assert_eq!(answer["type"], "message");
            assert_eq!(answer["role"], "assistant");
            assert_eq!(answer["content"], json!([{"type":"text", "text":"answer"}]));
            assert_eq!(answer["stop_reason"], reason);
            assert_eq!(answer["stop_sequence"], Value::Null);
            assert_eq!(
                answer["usage"],
                json!({"input_tokens":56, "output_tokens":12})
            );
        }
    }

    #[tokio::test]
    async fn json_tool_replies_include_only_actionable_calls() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let mut ids = HashSet::new();
        for (text, capped) in [("", false), ("Checking", false), ("Checking", true)] {
            let request = tools_body(false);
            let schema = request["tools"][0]["input_schema"].clone();
            let answer = tokio::spawn(app.clone().oneshot(post_request(request)));
            let job = within(worker.recv()).await.unwrap();
            assert_eq!(
                job.request.tools,
                [Tool {
                    name: "lookup".into(),
                    description: "Look up a place by name".into(),
                    input_schema: schema,
                }]
            );
            let expected = tool_reply(text, capped).calls;
            job.execute(&mut |_, _, _| Ok(tool_reply(text, capped)));
            let response = within(answer).await.unwrap().unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let answer = json_body(response).await;
            assert_eq!(
                answer["usage"],
                json!({"input_tokens":91, "output_tokens":12})
            );
            assert_eq!(
                answer["stop_reason"],
                if capped { "max_tokens" } else { "tool_use" }
            );
            let content = answer["content"].as_array().unwrap();
            let text_blocks = usize::from(!text.is_empty());
            assert_eq!(
                content.len(),
                text_blocks + if capped { 0 } else { expected.len() }
            );
            if text_blocks > 0 {
                assert_eq!(content[0], json!({"type":"text", "text":text}));
            }
            for (block, call) in content[text_blocks..].iter().zip(expected) {
                assert_tool_block(block, &call.name, &call.input, &mut ids);
            }
        }
    }

    #[tokio::test]
    async fn failed_tool_result_and_next_turn_round_trip() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        // Work208's retained request, reconstructed from the sealed client transcript.
        let mut history: Value =
            serde_json::from_str(include_str!("fixtures/work208-harbour-denial.json"))
                .unwrap();
        let last = history["messages"].as_array().unwrap().len() - 1;
        let denied = &history["messages"][last]["content"][0];
        assert_eq!(denied["is_error"], true);
        assert_eq!(
            denied["tool_use_id"],
            history["messages"][last - 1]["content"][0]["id"]
        );
        const ERROR: &str = "error: only 'cuecut.py' is editable, got 'tests/test_cuecut.py'";

        let mut malformed = history.clone();
        malformed["messages"][last]["content"][0]["is_error"] = json!("true");
        let invalid = within(app.clone().oneshot(post_request(malformed)))
            .await
            .unwrap();
        let parsed = assert_error(invalid, StatusCode::BAD_REQUEST, "invalid_request_error").await;
        assert!(parsed["error"]["message"]
            .as_str()
            .unwrap()
            .contains(".is_error must be a boolean"));
        assert!(matches!(
            worker.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));

        let response = tokio::spawn(app.clone().oneshot(post_request(history.clone())));
        let job = within(worker.recv()).await.unwrap();
        assert_eq!(
            job.request.messages.last(),
            Some(&Turn::Result {
                name: "replace_text".into(),
                text: ERROR.into(),
                is_error: true,
            })
        );
        job.execute(&mut |_, _, _| Ok(reply("The edit was denied.")));
        let response = within(response).await.unwrap().unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let assistant = json_body(response).await;
        assert_eq!(assistant["role"], "assistant");
        assert_eq!(
            assistant["content"],
            json!([{"type":"text", "text":"The edit was denied."}])
        );

        history["messages"].as_array_mut().unwrap().extend([
            json!({"role":"assistant", "content":assistant["content"]}),
            json!({"role":"user", "content":"Continue without it."}),
        ]);
        let follow = tokio::spawn(app.oneshot(post_request(history)));
        let job = within(worker.recv()).await.unwrap();
        let [Turn::Result {
            text,
            is_error: true,
            ..
        }, Turn::Assistant { .. }, Turn::User(user)] =
            &job.request.messages[job.request.messages.len() - 3..]
        else {
            panic!("expected the denial followed by an assistant and user turn");
        };
        assert_eq!(text, ERROR);
        assert_eq!(user, "Continue without it.");
        job.execute(&mut |_, _, _| Ok(reply("Continuing.")));
        let follow = within(follow).await.unwrap().unwrap();
        assert_eq!(follow.status(), StatusCode::OK);
        assert_eq!(
            json_body(follow).await["content"],
            json!([{"type":"text", "text":"Continuing."}])
        );
    }

    #[tokio::test]
    async fn sampling_is_per_request_with_configured_defaults() {
        let (sender, mut worker) = mpsc::channel(4);
        let app = router(sender);
        for (fields, expected) in [
            (json!({"temperature": 0.0, "top_k": 1, "top_p": 0.0}),
             Sampling { temp: 0.0, top_k: 1, top_p: 0.0 }),
            (json!({"temperature": 0.7, "top_k": 12, "top_p": 0.3}),
             Sampling { temp: 0.7, top_k: 12, top_p: 0.3 }),
            (json!({}), Sampling { temp: 1.0, top_k: 64, top_p: 0.95 }),
        ] {
            let mut body = valid_body();
            body.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
            let response = tokio::spawn(app.clone().oneshot(post_request(body)));
            let job = within(worker.recv()).await.unwrap();
            assert_eq!(job.request.sampling, expected);
            job.execute(&mut |_, _, _| Ok(reply("answer")));
            assert_eq!(within(response).await.unwrap().unwrap().status(), StatusCode::OK);
        }
        for (field, value, diagnostic) in [
            ("temperature", json!(-0.01), "temperature"),
            ("temperature", json!("hot"), "temperature"),
            ("top_k", json!(0), "top_k"),
            ("top_k", json!(-1), "top_k"),
            ("top_k", json!(1.5), "top_k"),
            ("top_p", json!(-0.1), "top_p"),
            ("top_p", json!(1.1), "top_p"),
        ] {
            let mut body = valid_body();
            body[field] = value;
            let response = app.clone().oneshot(post_request(body)).await.unwrap();
            let error = assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
            assert!(error["error"]["message"].as_str().unwrap().contains(diagnostic));
            assert!(matches!(worker.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
        }
    }

    #[tokio::test]
    async fn rejects_bad_and_unsupported_requests() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        for (key, value, diagnostic) in [
            ("model", json!("different-model"), "only model"),
            ("max_tokens", json!(0), "max_tokens"),
            ("max_tokens", json!(-1), "max_tokens"),
            ("max_tokens", json!(1.5), "max_tokens"),
            ("max_tokens", json!("3"), "max_tokens"),
            ("system", json!(null), "system"),
            ("messages", json!([]), "messages"),
            (
                "messages",
                json!([{"role":"system","content":"hi"}]),
                "role",
            ),
            (
                "messages",
                json!([{"role":"user","content":[{"type":"image"}]}]),
                ".source is required",
            ),
            (
                "messages",
                json!([{"role":"user","content":[{"type":"text","text":42}]}]),
                ".text",
            ),
            (
                "tools",
                json!([{"type":"web_search_20250305", "name":"web_search"}]),
                "only custom tools",
            ),
            (
                "tool_choice",
                json!({"type":"tool", "name":"lookup"}),
                "only automatic tool choice",
            ),
            ("stop_sequences", json!(["END"]), "not supported"),
            ("stream", json!("false"), "boolean"),
        ] {
            let mut body = valid_body();
            body[key] = value;
            let response = within(app.clone().oneshot(post_request(body)))
                .await
                .unwrap();
            let err =
                assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
            assert!(
                err["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(diagnostic),
                "{err}"
            );
        }
        let mut request = post_request(valid_body());
        let mut oversized = valid_body();
        oversized["messages"][0]["content"] = json!("x".repeat(MAX_BODY_BYTES));
        *request.body_mut() = Body::from(oversized.to_string());
        let response = app.clone().oneshot(request).await.unwrap();
        assert_error(response, StatusCode::PAYLOAD_TOO_LARGE, "request_too_large").await;

        let mut request = post_request(valid_body());
        *request.body_mut() = Body::from("{");
        let response = app.clone().oneshot(request).await.unwrap();
        assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;

        let mut request = post_request(valid_body());
        request
            .headers_mut()
            .insert(CONTENT_TYPE, HeaderValue::from_static("text/plain"));
        let response = app.oneshot(request).await.unwrap();
        assert_error(
            response,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
        )
        .await;
        assert!(worker.try_recv().is_err());
    }

    #[test]
    fn media_does_not_raise_the_text_budget() {
        let mut body = valid_body();
        body["messages"][0]["content"] = json!([
            {"type":"text", "text":"question"},
            {"type":"image", "source":{"type":"base64", "media_type":"image/png", "data":"iVBORw0KGgo="}},
        ]);
        assert!(decode_request(&body, MAX_BODY_BYTES + 12, PrefixAccess::Cold, Sampling::default()).is_ok());
        let error = decode_request(&body, MAX_BODY_BYTES + 13, PrefixAccess::Cold, Sampling::default()).unwrap_err();
        assert_eq!(error.status, StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[test]
    fn output_config_effort_overrides_the_server_effort_per_request() {
        let body = |effort: Value| json!({
            "model": MODEL, "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"effort": effort},
        });
        let decode = |body: &Value| decode_request(body, 0, PrefixAccess::Cold, Sampling::default());
        assert_eq!(decode(&body(json!("low"))).unwrap().0.effort.as_deref(), Some("low"));
        assert_eq!(decode(&body(json!(0.35))).unwrap().0.effort.as_deref(), Some("0.35"));
        assert!(decode(&body(json!("bogus"))).is_err());
        assert!(decode(&body(json!(1.5))).is_err());
        let plain = json!({"model": MODEL, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]});
        assert_eq!(decode(&plain).unwrap().0.effort, None);
    }

    #[tokio::test]
    async fn stopped_worker_cannot_serve_readiness_or_messages() {
        let (sender, worker) = mpsc::channel(1);
        let app = router(sender);
        drop(worker);
        let models = HttpRequest::builder()
            .uri("/v1/models")
            .header(HOST, "127.0.0.1:8899")
            .body(Body::empty())
            .unwrap();
        for request in [models, post_request(valid_body())] {
            let response = app.clone().oneshot(request).await.unwrap();
            assert_error(response, StatusCode::SERVICE_UNAVAILABLE, "api_error").await;
        }
    }

    #[tokio::test]
    async fn models_lists_only_the_served_model_without_admitting_inference() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let request = || {
            HttpRequest::builder()
                .uri("/v1/models")
                .header(HOST, "127.0.0.1:8899")
        };
        let response = app
            .clone()
            .oneshot(request().body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let inventory = json_body(response).await;
        let data = inventory["data"].as_array().unwrap();
        assert_eq!(data.len(), 1);
        assert_eq!(data[0]["id"], valid_body()["model"]);
        assert_eq!(inventory["has_more"], false);

        let response = app
            .clone()
            .oneshot(request().method("POST").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_error(
            response,
            StatusCode::METHOD_NOT_ALLOWED,
            "invalid_request_error",
        )
        .await;
        let response = app
            .oneshot(
                request()
                    .header("origin", "http://localhost:8899")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_error(response, StatusCode::FORBIDDEN, "permission_error").await;
        assert!(worker.try_recv().is_err());
    }

    #[tokio::test]
    async fn non_loopback_bind_allows_bound_ip_and_rejects_browsers() {
        let (sender, _worker) = mpsc::channel(1);
        let bridge: IpAddr = "172.17.0.1".parse().unwrap();
        let app = router_with_bind(
            sender.clone(),
            bridge,
            QueueLimits::new(1, 64 * 1024).unwrap(),
            Arc::new(Wake::default()),
            Arc::new(AtomicBool::new(false)),
            Sampling::default(),
        );
        let ok_req = HttpRequest::builder()
            .uri("/v1/models")
            .header(HOST, "172.17.0.1:8899")
            .body(Body::empty())
            .unwrap();
        assert_eq!(app.clone().oneshot(ok_req).await.unwrap().status(), StatusCode::OK);

        let docker_host_req = HttpRequest::builder()
            .uri("/v1/models")
            .header(HOST, "host.docker.internal:8899")
            .body(Body::empty())
            .unwrap();
        assert_eq!(app.clone().oneshot(docker_host_req).await.unwrap().status(), StatusCode::OK);

        let foreign_req = HttpRequest::builder()
            .uri("/v1/models")
            .header(HOST, "evil.example:8899")
            .body(Body::empty())
            .unwrap();
        assert_error(app.clone().oneshot(foreign_req).await.unwrap(), StatusCode::FORBIDDEN, "permission_error").await;

        let browser_req = HttpRequest::builder()
            .uri("/v1/models")
            .header(HOST, "172.17.0.1:8899")
            .header("origin", "http://172.17.0.1:8899")
            .body(Body::empty())
            .unwrap();
        assert_error(app.oneshot(browser_req).await.unwrap(), StatusCode::FORBIDDEN, "permission_error").await;

        let any_app = router_with_bind(
            sender,
            IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            QueueLimits::new(1, 64 * 1024).unwrap(),
            Arc::new(Wake::default()),
            Arc::new(AtomicBool::new(false)),
            Sampling::default(),
        );
        let any_req = HttpRequest::builder()
            .uri("/v1/models")
            .header(HOST, "192.168.1.50:8899")
            .body(Body::empty())
            .unwrap();
        assert_eq!(any_app.oneshot(any_req).await.unwrap().status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn rejects_non_loopback_authorities_and_browser_requests() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        for (name, value) in [
            ("host", "example.test:43127"),
            ("origin", "null"),
            ("origin", "http://localhost:43127"),
            ("sec-fetch-site", "cross-site"),
        ] {
            let mut request = post_request(valid_body());
            request
                .headers_mut()
                .insert(name, HeaderValue::from_static(value));
            let response = app.clone().oneshot(request).await.unwrap();
            assert!(!response
                .headers()
                .contains_key("access-control-allow-origin"));
            assert_error(response, StatusCode::FORBIDDEN, "permission_error").await;
        }
        let mut request = post_request(valid_body());
        *request.uri_mut() = "http://example.test/v1/messages".parse().unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_error(response, StatusCode::FORBIDDEN, "permission_error").await;
        assert!(worker.try_recv().is_err());
    }

    #[tokio::test]
    async fn cancelled_client_does_not_release_worker_slot() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let client = tokio::spawn(app.clone().oneshot(post_request(valid_body())));
        let job = worker.recv().await.unwrap();
        client.abort();
        assert!(client.await.unwrap_err().is_cancelled());
        assert!(job.output.cancelled());

        let busy = app
            .clone()
            .oneshot(post_request(valid_body()))
            .await
            .unwrap();
        assert_error(busy, StatusCode::TOO_MANY_REQUESTS, "rate_limit_error").await;
        assert!(worker.try_recv().is_err());
        drop(job);

        let client = tokio::spawn(app.oneshot(post_request(valid_body())));
        let job = worker.recv().await.unwrap();
        job.execute(&mut |_, _, _| Err(Failure::Invalid("context cannot fit request".into())));
        let response = client.await.unwrap().unwrap();
        let err = assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
        assert_eq!(err["error"]["message"], "context cannot fit request");
    }

    #[tokio::test]
    async fn polytoken_headers_name_a_conversation_scope() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        // Headerless requests are eligible without a scope; the response says nothing about reuse.
        let answer = tokio::spawn(app.clone().oneshot(post_request(valid_body())));
        let job = within(worker.recv()).await.unwrap();
        assert_eq!(job.request.prefix_access, PrefixAccess::Headerless);
        job.execute(&mut |_, _, _| Ok(reply("plain")));
        let cold = within(answer).await.unwrap().unwrap();
        assert_eq!(cold.status(), StatusCode::OK);
        let cold_json = header_names(&cold);
        drop(cold);

        let answer = tokio::spawn(app.clone().oneshot(stream_request()));
        let job = within(worker.recv()).await.unwrap();
        job.execute(&mut |_, output, _| {
            assert!(output.start(56));
            Ok(reply("plain"))
        });
        let cold_sse = header_names(&within(answer).await.unwrap().unwrap());

        // Both headers: the worker gets the scope and the response keeps its exact header set.
        let answer = tokio::spawn(app.clone().oneshot(scope_request(
            post_request(valid_body()),
            "s-1",
            "c-1",
        )));
        let job = within(worker.recv()).await.unwrap();
        let scope = job
            .request
            .prefix_access
            .scope()
            .cloned()
            .expect("conversation scope");
        job.execute(&mut |_, _, _| Ok(reply("warm")));
        let warm = within(answer).await.unwrap().unwrap();
        assert_eq!(header_names(&warm), cold_json);
        drop(warm);

        // The same pair is the same scope, and streaming responses are unchanged too.
        let answer = tokio::spawn(app.clone().oneshot(scope_request(
            stream_request(),
            "s-1",
            "c-1",
        )));
        let job = within(worker.recv()).await.unwrap();
        assert_eq!(job.request.prefix_access.scope(), Some(&scope));
        job.execute(&mut |_, output, _| {
            assert!(output.start(56));
            Ok(reply("streamed"))
        });
        let streamed = within(answer).await.unwrap().unwrap();
        assert_eq!(header_names(&streamed), cold_sse);
        drop(streamed);

        // A different conversation is a different scope.
        let answer = tokio::spawn(app.clone().oneshot(scope_request(
            post_request(valid_body()),
            "s-1",
            "c-2",
        )));
        let job = within(worker.recv()).await.unwrap();
        assert_ne!(job.request.prefix_access.scope(), Some(&scope));
        job.execute(&mut |_, _, _| Ok(reply("other")));
        within(answer).await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn arbitrary_clients_can_reuse_an_explicit_conversation_id() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let mut scopes = Vec::new();
        for id in ["c-1", "c-1", "c-2"] {
            let req = scope_headers(
                post_request(valid_body()),
                &[(prefix::CONVERSATION_ID, id.as_bytes())],
            );
            let answer = tokio::spawn(app.clone().oneshot(req));
            let job = within(worker.recv()).await.unwrap();
            scopes.push(
                job.request
                    .prefix_access
                    .scope()
                    .cloned()
                    .expect("explicit conversation ID"),
            );
            job.execute(&mut |_, _, _| Ok(reply("ok")));
            assert_eq!(
                within(answer).await.unwrap().unwrap().status(),
                StatusCode::OK
            );
        }
        assert_eq!(scopes[0], scopes[1]);
        assert_ne!(scopes[0], scopes[2]);
        let legacy = scope_request(post_request(valid_body()), "s-1", "c-1");
        assert_ne!(
            Some(&scopes[0]),
            PrefixScope::from_headers(legacy.headers()).as_ref()
        );
    }

    #[tokio::test]
    async fn harness_session_ids_name_independent_scopes() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let id = b"same-id".as_slice();
        let neutral = [(prefix::CONVERSATION_ID, id)];
        let claude = [
            (prefix::CLAUDE_CODE_SESSION, id),
            ("x-client-request-id", b"req-1"),
            ("x-claude-remote-session-id", b"remote-1"),
        ];
        let opencode = [
            (prefix::OPENCODE_SESSION, id),
            ("x-session-id", id),
            ("x-session-affinity", id),
            ("x-opencode-parent-session-id", b"parent-1"),
            ("x-parent-session-id", b"parent-1"),
        ];
        let opencode_service = [
            (prefix::OPENCODE_SESSION, id),
            ("x-opencode-session", id),
            ("x-opencode-request", b"msg-1"),
        ];
        let polytoken = [
            (prefix::SESSION_HEADER, id),
            (prefix::CONVERSATION_HEADER, id),
        ];
        let mut scopes = Vec::new();
        for (stream, values) in [
            (false, neutral.as_slice()),
            (false, claude.as_slice()),
            (false, opencode.as_slice()),
            (false, polytoken.as_slice()),
            (true, opencode_service.as_slice()),
            (true, claude.as_slice()),
        ] {
            let request = if stream {
                stream_request()
            } else {
                post_request(valid_body())
            };
            let answer = tokio::spawn(app.clone().oneshot(scope_headers(request, values)));
            let job = within(worker.recv()).await.unwrap();
            scopes.push(job.request.prefix_access.scope().cloned().expect("scope"));
            job.execute(&mut |_, output, _| {
                if stream {
                    assert!(output.start(56));
                }
                Ok(reply("ok"))
            });
            let response = within(answer).await.unwrap().unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert!(values
                .iter()
                .all(|(name, _)| !response.headers().contains_key(*name)));
        }
        assert_eq!(scopes[0], PrefixScope::Conversation("same-id".into()));
        assert_eq!(scopes[1], PrefixScope::ClaudeCode("same-id".into()));
        assert_eq!(scopes[2], PrefixScope::OpenCode("same-id".into()));
        assert_ne!(scopes[0], scopes[3]);
        assert_ne!(scopes[1], scopes[3]);
        assert_ne!(scopes[2], scopes[3]);
        assert_eq!(scopes[2], scopes[4]);
        assert_eq!(scopes[1], scopes[5]);
    }

    #[tokio::test]
    async fn ambiguous_or_invalid_known_identity_is_cold() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let too_long = "x".repeat(129);
        let same = b"same-id".as_slice();
        let mut cold = vec![
            vec![
                ("x-session-id", same),
                ("x-session-affinity", same),
                ("x-opencode-session", same),
                ("x-client-request-id", same),
                ("x-opencode-request", same),
                ("x-parent-session-id", same),
                ("x-opencode-parent-session-id", same),
                ("x-claude-remote-session-id", same),
                ("session-id", same),
                ("thread-id", same),
            ],
            vec![
                (prefix::CLAUDE_CODE_SESSION, same),
                (prefix::OPENCODE_SESSION, same),
            ],
            vec![
                (prefix::CLAUDE_CODE_SESSION, same),
                (prefix::CONVERSATION_ID, same),
            ],
            vec![
                (prefix::OPENCODE_SESSION, same),
                (prefix::CONVERSATION_ID, b"".as_slice()),
            ],
            vec![
                (prefix::CLAUDE_CODE_SESSION, same),
                (prefix::SESSION_HEADER, same),
            ],
            vec![
                (prefix::OPENCODE_SESSION, same),
                (prefix::CONVERSATION_HEADER, same),
            ],
            vec![
                (prefix::OPENCODE_SESSION, same),
                ("x-session-id", b"other".as_slice()),
            ],
            vec![
                (prefix::OPENCODE_SESSION, same),
                ("x-session-affinity", b"a,b".as_slice()),
            ],
            vec![
                (prefix::OPENCODE_SESSION, same),
                ("x-opencode-session", same),
                ("x-opencode-session", same),
            ],
            vec![(prefix::CONVERSATION_ID, b"".as_slice())],
            vec![(prefix::CONVERSATION_ID, b"c-1,c-2".as_slice())],
            vec![(prefix::CONVERSATION_ID, too_long.as_bytes())],
            vec![(prefix::CONVERSATION_ID, b"c".as_slice()); 2],
            vec![
                (prefix::CONVERSATION_ID, b"c".as_slice()),
                (prefix::SESSION_HEADER, b"s".as_slice()),
            ],
            vec![(prefix::SESSION_HEADER, b"s-1".as_slice())],
            vec![(prefix::CONVERSATION_HEADER, b"c-1".as_slice())],
            vec![
                (prefix::SESSION_HEADER, b"s-1".as_slice()),
                (prefix::SESSION_HEADER, b"s-1".as_slice()),
                (prefix::CONVERSATION_HEADER, b"c-1".as_slice()),
            ],
            vec![
                (prefix::SESSION_HEADER, b"s-1".as_slice()),
                (prefix::CONVERSATION_HEADER, b"c-1".as_slice()),
                (prefix::CONVERSATION_HEADER, b"c-1".as_slice()),
            ],
            vec![
                (prefix::SESSION_HEADER, b"".as_slice()),
                (prefix::CONVERSATION_HEADER, b"c-1".as_slice()),
            ],
            vec![
                (prefix::SESSION_HEADER, b"s-1".as_slice()),
                (prefix::CONVERSATION_HEADER, too_long.as_bytes()),
            ],
            vec![
                (prefix::SESSION_HEADER, b"s-1".as_slice()),
                (prefix::CONVERSATION_HEADER, b"c,1".as_slice()),
            ],
            // Not ASCII: the provider's ids are opaque text, never raw bytes.
            vec![
                (prefix::SESSION_HEADER, b"\xff".as_slice()),
                (prefix::CONVERSATION_HEADER, b"c-1".as_slice()),
            ],
        ];
        for name in [prefix::OPENCODE_SESSION, prefix::CLAUDE_CODE_SESSION] {
            cold.push(vec![(name, same); 2]);
            for value in [b"".as_slice(), b"a b", b"a,b", b"\xff", too_long.as_bytes()] {
                cold.push(vec![(name, value)]);
            }
        }
        for values in cold {
            let request = scope_headers(post_request(valid_body()), &values);
            let answer = tokio::spawn(app.clone().oneshot(request));
            let job = within(worker.recv()).await.unwrap();
            assert_eq!(
                job.request.prefix_access,
                PrefixAccess::Cold,
                "accepted {values:?}"
            );
            job.execute(&mut |_, _, _| Ok(reply("cold")));
            // A missing or ambiguous scope is cold, never a request error.
            let response = within(answer).await.unwrap().unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }
        assert!(worker.try_recv().is_err());
    }

    #[test]
    fn request_debug_redacts_the_conversation_scope() {
        let mut headers = axum::http::HeaderMap::new();
        for (name, value) in [
            (prefix::SESSION_HEADER, "secret-session"),
            (prefix::CONVERSATION_HEADER, "secret-conversation"),
        ] {
            headers.insert(name, HeaderValue::from_static(value));
        }
        let scope = prefix::PrefixScope::from_headers(&headers).expect("scope");
        assert_eq!(format!("{scope:?}"), "PrefixScope(<opaque>)");
        let request = Request {
            system: None,
            messages: Vec::new(),
            tools: Vec::new(),
            max_tokens: 1,
            sampling: Sampling { temp: 1.0, top_k: 64, top_p: 0.95 },
            prefix_access: PrefixAccess::Scoped(scope),
            cache_marks: Vec::new(),
            effort: None,
        };
        let debug = format!("{request:?}");
        assert!(debug.contains("PrefixScope(<opaque>)"), "{debug}");
        assert!(!debug.contains("secret-session"), "{debug}");
        assert!(!debug.contains("secret-conversation"), "{debug}");
    }

    fn stream_request() -> HttpRequest {
        let mut body = valid_body();
        body["stream"] = json!(true);
        post_request(body)
    }

    fn sse_body(response: Response) -> impl Stream<Item = Result<Bytes, axum::Error>> + Unpin {
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[CONTENT_TYPE], "text/event-stream");
        assert_eq!(response.headers()["cache-control"], "no-cache");
        assert!(response.headers()["request-id"]
            .to_str()
            .unwrap()
            .starts_with("req_"));
        response.into_body().into_data_stream()
    }

    async fn next_event(
        body: &mut (impl Stream<Item = Result<Bytes, axum::Error>> + Unpin),
        expected: &str,
    ) -> Value {
        let frame = within(body.next()).await.unwrap().unwrap();
        let frame = std::str::from_utf8(&frame).unwrap();
        assert!(frame.ends_with("\n\n"));
        let mut lines = frame.lines();
        assert_eq!(
            lines.next().unwrap().strip_prefix("event: "),
            Some(expected)
        );
        let data: Value =
            serde_json::from_str(lines.next().unwrap().strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(data["type"], expected);
        data
    }

    #[tokio::test]
    async fn stream_starts_and_delivers_deltas_before_inference_finishes() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let answer = tokio::spawn(app.oneshot(stream_request()));
        let job = within(worker.recv()).await.unwrap();
        let (prefill, prefill_gate) = sync_mpsc::channel();
        let (finish, finish_gate) = sync_mpsc::channel();
        let fake = tokio::task::spawn_blocking(move || {
            job.execute(&mut |_, output, _| {
                assert!(output.start(56));
                prefill_gate.recv_timeout(TEST_TIMEOUT).unwrap();
                assert!(output.delta("café\n"));
                finish_gate.recv_timeout(TEST_TIMEOUT).unwrap();
                assert!(output.delta("雪"));
                Ok(Reply {
                    text: "café\n雪".into(),
                    calls: Vec::new(),
                    input_tokens: 56,
                    output_tokens: 12,
                    capped: true,
                    serialized: Serialized::default(),
                })
            })
        });

        let response = within(answer).await.unwrap().unwrap();
        let mut body = sse_body(response);
        let start = next_event(&mut body, "message_start").await;
        let message = &start["message"];
        assert!(message["id"].as_str().unwrap().starts_with("msg_"));
        assert_eq!(message["type"], "message");
        assert_eq!(message["model"], MODEL);
        assert_eq!(message["role"], "assistant");
        assert_eq!(message["content"], json!([]));
        assert_eq!(message["stop_reason"], Value::Null);
        assert_eq!(message["stop_sequence"], Value::Null);
        assert_eq!(
            message["usage"],
            json!({"input_tokens": 56, "output_tokens": 0})
        );
        prefill.send(()).unwrap();
        let block = next_event(&mut body, "content_block_start").await;
        assert_eq!(block["index"], 0);
        assert_eq!(block["content_block"], json!({"type": "text", "text": ""}));

        let first = next_event(&mut body, "content_block_delta").await;
        assert_eq!(first["index"], 0);
        assert_eq!(
            first["delta"],
            json!({"type":"text_delta", "text":"café\n"})
        );
        finish.send(()).unwrap();
        let second = next_event(&mut body, "content_block_delta").await;
        assert_eq!(second["delta"]["text"], "雪");
        assert_eq!(
            next_event(&mut body, "content_block_stop").await["index"],
            0
        );
        let final_delta = next_event(&mut body, "message_delta").await;
        assert_eq!(
            final_delta["delta"],
            json!({"stop_reason": "max_tokens", "stop_sequence": null})
        );
        assert_eq!(final_delta["usage"], json!({"output_tokens": 12}));
        next_event(&mut body, "message_stop").await;
        assert!(within(body.next()).await.is_none());
        within(fake).await.unwrap();
    }

    #[tokio::test]
    async fn stream_emits_thinking_deltas_before_text_and_tool_blocks() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let answer = tokio::spawn(app.oneshot(post_request(tools_body(true))));
        let job = within(worker.recv()).await.unwrap();
        job.execute(&mut |_, output, _| {
            assert!(output.start(42));
            assert!(output.thinking_delta("step 1"));
            assert!(output.thinking_delta(" -> step 2"));
            assert!(output.delta("Answer"));
            Ok(tool_reply("Answer", false))
        });

        let mut body = sse_body(within(answer).await.unwrap().unwrap());
        next_event(&mut body, "message_start").await;
        let t_start = next_event(&mut body, "content_block_start").await;
        assert_eq!(t_start["index"], 0);
        assert_eq!(
            t_start["content_block"],
            json!({"type": "thinking", "thinking": ""})
        );
        let t_d1 = next_event(&mut body, "content_block_delta").await;
        assert_eq!(t_d1["index"], 0);
        assert_eq!(
            t_d1["delta"],
            json!({"type": "thinking_delta", "thinking": "step 1"})
        );
        let t_d2 = next_event(&mut body, "content_block_delta").await;
        assert_eq!(t_d2["index"], 0);
        assert_eq!(
            t_d2["delta"],
            json!({"type": "thinking_delta", "thinking": " -> step 2"})
        );
        assert_eq!(
            next_event(&mut body, "content_block_stop").await["index"],
            0
        );

        let x_start = next_event(&mut body, "content_block_start").await;
        assert_eq!(x_start["index"], 1);
        assert_eq!(x_start["content_block"], json!({"type": "text", "text": ""}));
        let x_d1 = next_event(&mut body, "content_block_delta").await;
        assert_eq!(x_d1["index"], 1);
        assert_eq!(
            x_d1["delta"],
            json!({"type": "text_delta", "text": "Answer"})
        );
        assert_eq!(
            next_event(&mut body, "content_block_stop").await["index"],
            1
        );

        let tool_start = next_event(&mut body, "content_block_start").await;
        assert_eq!(tool_start["index"], 2);
        assert_eq!(tool_start["content_block"]["type"], "tool_use");
        next_event(&mut body, "content_block_delta").await;
        assert_eq!(
            next_event(&mut body, "content_block_stop").await["index"],
            2
        );
        // Drain second tool block from tool_reply + closing events
        let tool2 = next_event(&mut body, "content_block_start").await;
        assert_eq!(tool2["index"], 3);
        next_event(&mut body, "content_block_delta").await;
        assert_eq!(
            next_event(&mut body, "content_block_stop").await["index"],
            3
        );
        next_event(&mut body, "message_delta").await;
        next_event(&mut body, "message_stop").await;
        assert!(within(body.next()).await.is_none());
    }

    #[tokio::test]
    async fn stream_tool_blocks_follow_visible_text_and_finish_before_message_stop() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let mut ids = HashSet::new();
        for text in ["", "Checking"] {
            let answer = tokio::spawn(app.clone().oneshot(post_request(tools_body(true))));
            let mut job = within(worker.recv()).await.unwrap();
            assert!(job.output.start(91));
            let mut body = sse_body(within(answer).await.unwrap().unwrap());
            let start = next_event(&mut body, "message_start").await;
            assert_eq!(
                start["message"]["usage"],
                json!({"input_tokens":91, "output_tokens":0})
            );
            assert!(body.next().now_or_never().is_none());
            let first_tool = usize::from(!text.is_empty());
            if first_tool > 0 {
                assert!(job.output.delta(text));
                let start = next_event(&mut body, "content_block_start").await;
                assert_eq!(start["index"], 0);
                assert_eq!(start["content_block"], json!({"type":"text", "text":""}));
                let delta = next_event(&mut body, "content_block_delta").await;
                assert_eq!(delta["index"], 0);
                assert_eq!(delta["delta"], json!({"type":"text_delta", "text":text}));
                assert!(body.next().now_or_never().is_none());
            }
            job.execute(&mut |_, _, _| Ok(tool_reply(text, false)));
            if first_tool > 0 {
                assert_eq!(
                    next_event(&mut body, "content_block_stop").await["index"],
                    0
                );
            }
            for (n, call) in tool_reply(text, false).calls.into_iter().enumerate() {
                let index = first_tool + n;
                let start = next_event(&mut body, "content_block_start").await;
                assert_eq!(start["index"], index);
                assert_tool_block(&start["content_block"], &call.name, &json!({}), &mut ids);
                let delta = next_event(&mut body, "content_block_delta").await;
                assert_eq!(delta["index"], index);
                assert_eq!(delta["delta"]["type"], "input_json_delta");
                let input: Value =
                    serde_json::from_str(delta["delta"]["partial_json"].as_str().unwrap()).unwrap();
                assert_eq!(input, call.input);
                assert_eq!(
                    next_event(&mut body, "content_block_stop").await["index"],
                    index
                );
            }
            let delta = next_event(&mut body, "message_delta").await;
            assert_eq!(
                delta["delta"],
                json!({"stop_reason":"tool_use", "stop_sequence":null})
            );
            assert_eq!(delta["usage"], json!({"output_tokens":12}));
            next_event(&mut body, "message_stop").await;
            assert!(within(body.next()).await.is_none());
        }
    }

    #[tokio::test]
    async fn stream_cap_or_malformed_call_never_publishes_tool_blocks() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        for capped in [true, false] {
            let answer = tokio::spawn(app.clone().oneshot(post_request(tools_body(true))));
            let job = within(worker.recv()).await.unwrap();
            job.execute(&mut |_, output, _| {
                assert!(output.start(91));
                if capped {
                    // Even a previously closed call in a capped reply must be discarded.
                    let mut reply = tool_reply("", true);
                    reply.calls.truncate(1);
                    Ok(reply)
                } else {
                    // Malformed call at natural EOS is reported as a worker failure.
                    Err(Failure::Internal("malformed tool payload".into()))
                }
            });
            let mut body = sse_body(within(answer).await.unwrap().unwrap());
            next_event(&mut body, "message_start").await;
            if capped {
                let start = next_event(&mut body, "content_block_start").await;
                assert_eq!(start["index"], 0);
                assert_eq!(start["content_block"], json!({"type":"text", "text":""}));
                assert_eq!(
                    next_event(&mut body, "content_block_stop").await["index"],
                    0
                );
                let delta = next_event(&mut body, "message_delta").await;
                assert_eq!(delta["delta"]["stop_reason"], "max_tokens");
                next_event(&mut body, "message_stop").await;
            } else {
                let error = next_event(&mut body, "error").await;
                assert_eq!(
                    error["error"],
                    json!({"type": "api_error", "message": "inference failed"})
                );
            }
            assert!(within(body.next()).await.is_none());
        }
    }

    #[tokio::test]
    async fn empty_stream_still_has_one_text_block_and_final_usage() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        for (ceiling, capped, output_tokens, reason) in [
            (65_536, false, 2, "end_turn"),
            (usize::MAX, false, 2, "end_turn"),
            (1, true, 1, "max_tokens"),
        ] {
            let mut request = valid_body();
            request["stream"] = json!(true);
            request["max_tokens"] = json!(ceiling);
            let answer = tokio::spawn(app.clone().oneshot(post_request(request)));
            let job = within(worker.recv()).await.unwrap();
            assert_eq!(job.request.max_tokens, ceiling);
            job.execute(&mut |_, output, _| {
                assert!(output.start(56));
                assert!(output.delta(""));
                Ok(Reply {
                    text: String::new(),
                    calls: Vec::new(),
                    input_tokens: 56,
                    output_tokens,
                    capped,
                    serialized: Serialized::default(),
                })
            });
            let mut body = sse_body(within(answer).await.unwrap().unwrap());
            next_event(&mut body, "message_start").await;
            let block = next_event(&mut body, "content_block_start").await;
            assert_eq!(block["index"], 0);
            assert_eq!(block["content_block"], json!({"type":"text", "text":""}));
            assert_eq!(
                next_event(&mut body, "content_block_stop").await["index"],
                0
            );
            let final_delta = next_event(&mut body, "message_delta").await;
            assert_eq!(final_delta["delta"]["stop_reason"], reason);
            assert_eq!(final_delta["usage"]["output_tokens"], output_tokens);
            next_event(&mut body, "message_stop").await;
            assert!(within(body.next()).await.is_none());
        }
    }

    #[tokio::test]
    async fn stream_failure_is_json_before_start_and_sse_after_start() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let answer = tokio::spawn(app.clone().oneshot(stream_request()));
        let job = within(worker.recv()).await.unwrap();
        job.execute(&mut |_, _, _| Err(Failure::Invalid("context cannot fit request".into())));
        let response = within(answer).await.unwrap().unwrap();
        assert_eq!(response.headers()[CONTENT_TYPE], "application/json");
        let error = assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
        assert_eq!(error["error"]["message"], "context cannot fit request");

        let answer = tokio::spawn(app.clone().oneshot(stream_request()));
        let job = within(worker.recv()).await.unwrap();
        job.execute(&mut |_, output, _| {
            assert!(output.start(56));
            assert!(output.delta("partial"));
            Err(Failure::Internal("private inference diagnostics".into()))
        });
        let mut body = sse_body(within(answer).await.unwrap().unwrap());
        next_event(&mut body, "message_start").await;
        next_event(&mut body, "content_block_start").await;
        assert_eq!(
            next_event(&mut body, "content_block_delta").await["delta"]["text"],
            "partial"
        );
        let error = next_event(&mut body, "error").await;
        assert_eq!(
            error["error"],
            json!({"type": "api_error", "message": "inference failed"})
        );
        assert!(within(body.next()).await.is_none());
        drop(body);

        let answer = tokio::spawn(app.oneshot(post_request(valid_body())));
        let job = within(worker.recv()).await.unwrap();
        job.execute(&mut |_, _, _| Ok(reply("next request")));
        assert_eq!(within(answer).await.unwrap().unwrap().status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn vanished_stream_reader_cancels_without_releasing_slot_during_cleanup() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let answer = tokio::spawn(app.clone().oneshot(stream_request()));
        let job = within(worker.recv()).await.unwrap();
        let (disconnect, disconnect_gate) = sync_mpsc::channel();
        let (cleanup, cleanup_gate) = sync_mpsc::channel();
        let (cancelled, confirmed) = oneshot::channel();
        let mut cancelled = Some(cancelled);
        let fake = tokio::task::spawn_blocking(move || {
            job.execute(&mut |_, output, _| {
                assert!(output.start(56));
                disconnect_gate.recv_timeout(TEST_TIMEOUT).unwrap();
                // No visible tokens are required to observe the dropped body.
                assert!(output.cancelled());
                assert!(!output.delta(""));
                cancelled.take().unwrap().send(()).unwrap();
                cleanup_gate.recv_timeout(TEST_TIMEOUT).unwrap();
                Err(Failure::Cancelled)
            })
        });
        let mut body = sse_body(within(answer).await.unwrap().unwrap());
        next_event(&mut body, "message_start").await;
        drop(body);
        disconnect.send(()).unwrap();
        within(confirmed).await.unwrap();
        let busy = within(app.clone().oneshot(stream_request())).await.unwrap();
        assert_error(busy, StatusCode::TOO_MANY_REQUESTS, "rate_limit_error").await;
        assert!(worker.try_recv().is_err());
        cleanup.send(()).unwrap();
        within(fake).await.unwrap();

        let next = tokio::spawn(app.oneshot(post_request(valid_body())));
        let job = within(worker.recv()).await.unwrap();
        job.execute(&mut |_, output, _| {
            assert!(output.start(56));
            Ok(Reply {
                text: "next".into(),
                calls: Vec::new(),
                input_tokens: 56,
                output_tokens: 1,
                capped: false,
                serialized: Serialized::default(),
            })
        });
        let response = within(next).await.unwrap().unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            json_body(response).await["content"],
            json!([{"type": "text", "text": "next"}])
        );
    }

    #[tokio::test]
    async fn admitted_requests_include_unread_json_and_cancelled_queued_jobs() {
        let (sender, mut worker) = mpsc::channel(3);
        let app = router_with_limits(
            sender,
            QueueLimits::new(3, 4096).unwrap(),
            Arc::new(Wake::default()),
            Arc::new(AtomicBool::new(false)),
            Sampling::default(),
        );
        let a = tokio::spawn(app.clone().oneshot(post_request(valid_body())));
        let first = within(worker.recv()).await.unwrap();
        let b = tokio::spawn(app.clone().oneshot(stream_request()));
        let dropped = within(worker.recv()).await.unwrap();
        let c = tokio::spawn(app.clone().oneshot(post_request(valid_body())));
        let third = within(worker.recv()).await.unwrap();
        assert_error(
            within(app.clone().oneshot(stream_request())).await.unwrap(),
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
        )
        .await;
        b.abort();
        assert!(within(b).await.unwrap_err().is_cancelled());
        assert!(dropped.cancelled());
        dropped.execute(&mut |_, _, _| panic!("disconnected queued job touched inference"));
        let (request, output, completion) = first.start_parts();
        assert_eq!(request.max_tokens, 12);
        let request_id = completion.request_id().to_owned();
        completion.finish(output, Ok(reply("first")));
        let pending = within(a).await.unwrap().unwrap();
        assert_eq!(pending.headers()["request-id"], request_id);
        let d = tokio::spawn(app.clone().oneshot(post_request(valid_body())));
        let fourth = within(worker.recv()).await.unwrap();
        assert_error(
            within(app.oneshot(stream_request())).await.unwrap(),
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
        )
        .await;
        assert_eq!(json_body(pending).await["content"][0]["text"], "first");
        third.execute(&mut |_, _, _| Ok(reply("third")));
        fourth.execute(&mut |_, _, _| Ok(reply("fourth")));
        assert_eq!(
            json_body(within(c).await.unwrap().unwrap()).await["content"][0]["text"],
            "third"
        );
        assert_eq!(
            json_body(within(d).await.unwrap().unwrap()).await["content"][0]["text"],
            "fourth"
        );
    }

    #[tokio::test]
    async fn stalled_stream_yields_to_an_unrelated_stream_and_timeout_releases_admission() {
        let (sender, mut worker) = mpsc::channel(2);
        let app = router_with_limits(
            sender,
            QueueLimits::new(2, 24).unwrap(),
            Arc::new(Wake::default()),
            Arc::new(AtomicBool::new(false)),
            Sampling::default(),
        );
        let a = tokio::spawn(app.clone().oneshot(stream_request()));
        let (_, mut stalled, permit) = within(worker.recv()).await.unwrap().start_parts();
        assert!(stalled.start(50));
        let mut unread = sse_body(within(a).await.unwrap().unwrap());
        assert!(stalled.delta("unread1234"));
        assert!(stalled.delta("pending"));
        let OutputReady::Blocked(deadline) = stalled.ready(Instant::now()) else {
            panic!("stream must be parked")
        };
        let b = tokio::spawn(app.clone().oneshot(stream_request()));
        within(worker.recv())
            .await
            .unwrap()
            .execute(&mut |_, output, _| {
                assert!(output.start(56));
                assert!(output.delta("other"));
                Ok(reply("other"))
            });
        let mut other = sse_body(within(b).await.unwrap().unwrap());
        next_event(&mut other, "message_start").await;
        next_event(&mut other, "content_block_start").await;
        assert_eq!(
            next_event(&mut other, "content_block_delta").await["delta"]["text"],
            "other"
        );
        next_event(&mut other, "content_block_stop").await;
        next_event(&mut other, "message_delta").await;
        next_event(&mut other, "message_stop").await;
        assert!(within(other.next()).await.is_none());
        assert_eq!(stalled.ready(deadline), OutputReady::Cancelled);
        permit.finish(stalled, Err(Failure::Cancelled));
        next_event(&mut unread, "message_start").await;
        next_event(&mut unread, "content_block_start").await;
        assert_eq!(
            next_event(&mut unread, "content_block_delta").await["delta"]["text"],
            "unread1234"
        );
        next_event(&mut unread, "error").await;
        assert!(within(unread.next()).await.is_none());
        let (c, d) = (
            tokio::spawn(app.clone().oneshot(post_request(valid_body()))),
            tokio::spawn(app.oneshot(post_request(valid_body()))),
        );
        for _ in 0..2 {
            within(worker.recv())
                .await
                .unwrap()
                .execute(&mut |_, _, _| Ok(reply("next")));
        }
        assert!(within(c).await.unwrap().unwrap().status().is_success());
        assert!(within(d).await.unwrap().unwrap().status().is_success());
    }

    #[tokio::test]
    async fn held_delta_survives_successful_finalization_in_order() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router_with_limits(
            sender,
            QueueLimits::new(1, 20).unwrap(),
            Arc::new(Wake::default()),
            Arc::new(AtomicBool::new(false)),
            Sampling::default(),
        );
        let response = tokio::spawn(app.oneshot(stream_request()));
        within(worker.recv())
            .await
            .unwrap()
            .execute(&mut |_, output, _| {
                assert!(output.start(56));
                assert!(output.delta("123456789"));
                assert!(output.delta("XYZ"));
                Ok(reply("123456789XYZ"))
            });
        let mut body = sse_body(within(response).await.unwrap().unwrap());
        next_event(&mut body, "message_start").await;
        next_event(&mut body, "content_block_start").await;
        assert_eq!(
            next_event(&mut body, "content_block_delta").await["delta"]["text"],
            "123456789"
        );
        assert_eq!(
            next_event(&mut body, "content_block_delta").await["delta"]["text"],
            "XYZ"
        );
        next_event(&mut body, "content_block_stop").await;
        next_event(&mut body, "message_delta").await;
        next_event(&mut body, "message_stop").await;
        assert!(within(body.next()).await.is_none());
    }

    #[tokio::test]
    async fn worker_shutdown_releases_queued_permits_and_waiters() {
        let (sender, mut worker) = mpsc::channel(1);
        let app = router(sender);
        let a = tokio::spawn(app.clone().oneshot(post_request(valid_body())));
        let job = within(worker.recv()).await.unwrap();
        drop(job);
        drop(worker);
        for response in [
            within(a).await.unwrap().unwrap(),
            within(app.oneshot(stream_request())).await.unwrap(),
        ] {
            assert_error(response, StatusCode::SERVICE_UNAVAILABLE, "api_error").await;
        }
    }
}

#[cfg(test)]
mod cache_control_tests {
    use super::*;
    use cache_control::{Site, Ttl};

    #[test]
    fn marks_validate_in_template_order_without_changing_content() {
        let request = json!({
            "model": MODEL, "max_tokens": 10, "cache_control": {"type": "ephemeral"},
            "tools":[{"name":"lookup","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral","ttl":"1h"}}],
            "system":[{"type":"text","text":"é","cache_control":{"type":"ephemeral"}},{"type":"text","text":"rest"}],
            "messages":[{"role":"user","content":[{"type":"text","text":"prefix","cache_control":{"type":"ephemeral"}},{"type":"text","text":" suffix","cache_control":{"type":"ephemeral"}}]}]
        });
        let (marked, _) = decode_request(&request, 0, PrefixAccess::Headerless, Sampling::default()).unwrap();
        let sites: Vec<_> = marked
            .cache_marks
            .iter()
            .map(|m| (m.site, m.end, m.ttl))
            .collect();
        assert_eq!(
            sites,
            [
                (Site::Tool(0), 0, Ttl::OneHour),
                (Site::System, 2, Ttl::FiveMinutes),
                (Site::Text(0), 6, Ttl::FiveMinutes),
                (Site::Text(0), 13, Ttl::FiveMinutes)
            ]
        );
        let mut plain = request.clone();
        for x in [
            "",
            "/tools/0",
            "/system/0",
            "/messages/0/content/0",
            "/messages/0/content/1",
        ] {
            plain
                .pointer_mut(x)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove("cache_control");
        }
        let (plain, _) = decode_request(&plain, 0, PrefixAccess::Headerless, Sampling::default()).unwrap();
        assert_eq!(marked.tools, plain.tools);
        assert_eq!(marked.system, plain.system);
        assert_eq!(marked.messages, plain.messages);
        assert!(plain.cache_marks.is_empty());
        for (path, value) in [
            ("/cache_control/ttl", json!("1h")),
            ("/system/0/cache_control/ttl", json!("never")),
            (
                "/messages/0/content/1/cache_control/type",
                json!("persistent"),
            ),
        ] {
            let mut bad = request.clone();
            let (obj, key) = path.rsplit_once('/').unwrap();
            bad.pointer_mut(obj).unwrap()[key] = value;
            assert!(decode_request(&bad, 0, PrefixAccess::Headerless, Sampling::default()).is_err());
        }
        let mut fifth = request;
        fifth["messages"][0]["content"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"text","text":" tail"}));
        assert!(decode_request(&fifth, 0, PrefixAccess::Headerless, Sampling::default()).is_err());
    }

    #[test]
    fn explicit_reordered_results_are_rejected_but_original_rendering_is_allowed() {
        let mut request = json!({
            "model": MODEL, "max_tokens": 1,
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
            "messages":[{"role":"user","content":"q"},
                {"role":"assistant","content":[
                    {"type":"tool_use","id":"a","name":"lookup","input":{}},
                    {"type":"tool_use","id":"b","name":"lookup","input":{}}]},
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"b","content":"second"},
                    {"type":"tool_result","tool_use_id":"a","content":"first"}]}]
        });
        let (plain, _) = decode_request(&request, 0, PrefixAccess::Headerless, Sampling::default()).unwrap();
        assert!(matches!(&plain.messages[2], Turn::Result {text,..} if text == "first"));
        request["messages"][2]["content"][0]["cache_control"] = json!({"type":"ephemeral"});
        assert!(decode_request(&request, 0, PrefixAccess::Headerless, Sampling::default()).is_err());
        request["messages"][2]["content"]
            .as_array_mut()
            .unwrap()
            .swap(0, 1);
        assert!(decode_request(&request, 0, PrefixAccess::Headerless, Sampling::default()).is_ok());
    }

    #[test]
    fn image_tool_result_accepts_its_outer_cache_breakpoint() {
        let body = json!({
            "model": MODEL, "max_tokens": 1,
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
            "messages":[{"role":"user","content":"q"},
                {"role":"assistant","content":[{"type":"tool_use","id":"lookup1","name":"lookup","input":{}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"lookup1",
                    "cache_control":{"type":"ephemeral"},"content":[
                        {"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}
                    ]}]}]
        });
        let (decoded, _) = decode_request(&body, body.to_string().len(), PrefixAccess::Headerless, Sampling::default()).unwrap();
        assert!(matches!(&decoded.messages[2], Turn::ResultMedia { parts, .. } if parts.len() == 1));
        assert_eq!(decoded.cache_marks.len(), 1);
        assert_eq!(decoded.cache_marks[0].site, Site::MediaPart(2, 0));
        assert_eq!(decoded.cache_marks[0].ttl, Ttl::FiveMinutes);
    }

    #[test]
    fn automatic_last_text_and_explicit_tool_content() {
        let request = json!({
            "model": MODEL, "max_tokens": 1, "cache_control": {"type":"ephemeral"},
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
            "messages":[{"role":"user","content":"q"},
                {"role":"assistant","content":[{"type":"tool_use","id":"lookup1","name":"lookup","input":{},"cache_control":{"type":"ephemeral","ttl":"1h"}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"lookup1","content":[
                    {"type":"text","text":"one","cache_control":{"type":"ephemeral"}},
                    {"type":"text","text":"two"}]}]}]
        });
        let (decoded, _) = decode_request(&request, 0, PrefixAccess::Headerless, Sampling::default()).unwrap();
        assert_eq!(
            decoded
                .cache_marks
                .iter()
                .map(|m| (m.site, m.end, m.ttl))
                .collect::<Vec<_>>(),
            [
                (Site::Call(1, 0), 0, Ttl::OneHour),
                (Site::Text(2), 3, Ttl::FiveMinutes),
                (Site::Text(2), 6, Ttl::FiveMinutes)
            ]
        );
    }
}

#[cfg(test)]
#[test]
fn offline_serial_drains_when_router_closes() {
    use std::sync::mpsc::channel;
    let (ready, idle) = channel();
    let (router, worker, wake) = offline_serial(
        (),
        |_, _, _, _| unreachable!(),
        |_| {
            let _ = ready.send(());
            Ok(Some(Instant::now() + Duration::from_millis(200)))
        },
    ).unwrap();
    let client = std::thread::spawn(move || {
        idle.recv().unwrap();
        drop(router);
        wake.notify();
    });
    worker.drive().unwrap();
    client.join().unwrap();
}

#[cfg(test)]
#[tokio::test]
async fn stop_trigger_returns_503_and_wakes_idle_worker() {
    let stop = Stop::new();
    let limits = serial_limits().unwrap();
    let (sender, worker, wake) = channel(limits, &stop);
    let app = router_with_limits(sender, limits, wake, stop.stopping.clone(), Sampling::default());

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let worker_thread = thread::spawn(move || {
        drive_serial_stoppable(
            worker,
            0usize,
            |_, _, _, _| unreachable!(),
            |_| {
                let _ = ready_tx.send(());
                Ok(Some(Instant::now() + Duration::from_secs(30)))
            },
            |flushed| {
                *flushed += 1;
                let _ = done_tx.send(*flushed);
                Ok(())
            },
        )
    });

    ready_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    stop.trigger();
    assert_eq!(done_rx.recv_timeout(Duration::from_secs(2)).unwrap(), 1);
    worker_thread.join().unwrap().unwrap();

    let models_req = axum::http::Request::get("/v1/models")
        .header(HOST, "localhost:43127")
        .body(Body::empty())
        .unwrap();
    let models_resp = tower::ServiceExt::oneshot(app.clone(), models_req).await.unwrap();
    assert_eq!(models_resp.status(), StatusCode::SERVICE_UNAVAILABLE);

    let msg_req = axum::http::Request::post("/v1/messages")
        .header(HOST, "localhost:43127")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(r#"{"model":"inkling-2-mini","max_tokens":1,"messages":[{"role":"user","content":"hi"}]}"#))
        .unwrap();
    let msg_resp = tower::ServiceExt::oneshot(app, msg_req).await.unwrap();
    assert_eq!(msg_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

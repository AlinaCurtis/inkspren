use super::{message, tool_block, with_request_id, ApiError, Failure, Outcome, Reply};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::{stream, StreamExt};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};
use super::Wake;
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};

const DELTA_CAPACITY: usize = 8;
const STALL_TIMEOUT: Duration = Duration::from_secs(5);
/// A tool call goes out in one piece when it is complete, so a long one leaves the stream silent for
/// minutes. Node's fetch, which Pi uses, hangs up after five.
const PING_EVERY: Duration = Duration::from_secs(30);

type Startup = Result<usize, Failure>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputReady {
    Ready,
    Blocked(Instant),
    Cancelled,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DeltaKind {
    Text,
    Thinking,
}

struct Delta {
    kind: DeltaKind,
    text: String,
    _bytes: OwnedSemaphorePermit,
}

pub(super) struct Producer {
    startup: Option<oneshot::Sender<Startup>>,
    deltas: mpsc::Sender<Delta>,
    trailing: oneshot::Sender<Option<(DeltaKind, String)>>,
    available: Arc<Semaphore>,
    max_delta: usize,
    pending: Option<(DeltaKind, String, Instant)>,
    stalled: bool,
}

pub(super) struct Consumer {
    startup: oneshot::Receiver<Startup>,
    deltas: mpsc::Receiver<Delta>,
    trailing: oneshot::Receiver<Option<(DeltaKind, String)>>,
    wake: Arc<Wake>,
}

pub(super) fn channel(bytes: usize, wake: Arc<Wake>) -> (Producer, Consumer) {
    let (startup, started) = oneshot::channel();
    let (deltas, events) = mpsc::channel(DELTA_CAPACITY);
    let (trailing, last) = oneshot::channel();
    // Reserve half the byte budget for one delta from the in-flight step.
    // The ready queue plus that delta never exceed the configured byte limit.
    let max_delta = bytes / 2;
    (
        Producer {
            startup: Some(startup),
            deltas,
            trailing,
            available: Arc::new(Semaphore::new(max_delta)),
            max_delta,
            pending: None,
            stalled: false,
        },
        Consumer {
            startup: started,
            deltas: events,
            trailing: last,
            wake,
        },
    )
}

impl Producer {
    pub(super) fn start(&mut self, input_tokens: usize) -> bool {
        self.startup
            .take()
            .expect("inference starts once")
            .send(Ok(input_tokens))
            .is_ok()
    }

    pub(super) fn finish(self, completion: oneshot::Sender<Outcome>, outcome: Outcome) {
        let _ = self
            .trailing
            .send(self.pending.map(|(kind, text, _)| (kind, text)));
        drop(self.deltas);
        if let Some(startup) = self.startup {
            let failure = outcome.err().unwrap_or_else(|| {
                Failure::Internal("stream did not start before inference finished".into())
            });
            let _ = startup.send(Err(failure));
        } else {
            let _ = completion.send(outcome);
        }
    }

    pub(super) fn cancelled(&self) -> bool {
        self.stalled || self.deltas.is_closed()
    }

    pub(super) fn delta(&mut self, text: &str) -> bool {
        self.push_delta(DeltaKind::Text, text)
    }

    pub(super) fn thinking_delta(&mut self, text: &str) -> bool {
        self.push_delta(DeltaKind::Thinking, text)
    }

    fn push_delta(&mut self, kind: DeltaKind, text: &str) -> bool {
        debug_assert!(self.startup.is_none(), "start before emitting text");
        if text.len() > self.max_delta || self.cancelled() || self.pending.is_some() {
            self.stalled = true;
            return false;
        }
        if let Err(text) = self.send(kind, text.to_owned()) {
            self.pending = Some((kind, text, Instant::now() + STALL_TIMEOUT));
        }
        !self.cancelled()
    }

    pub(super) fn ready(&mut self, now: Instant) -> OutputReady {
        if self.cancelled() {
            return OutputReady::Cancelled;
        }
        if let Some((kind, text, deadline)) = self.pending.take() {
            if now >= deadline {
                self.stalled = true;
                return OutputReady::Cancelled;
            }
            if let Err(text) = self.send(kind, text) {
                if self.cancelled() {
                    return OutputReady::Cancelled;
                }
                self.pending = Some((kind, text, deadline));
                return OutputReady::Blocked(deadline);
            }
        }
        OutputReady::Ready
    }

    /// The legacy serial engine cannot yield in the middle of inference. Keep
    /// its bounded wait; the resumable worker instead calls `ready` between steps.
    pub(super) fn drain_serial(&mut self) -> bool {
        loop {
            let now = Instant::now();
            match self.ready(now) {
                OutputReady::Ready => return true,
                OutputReady::Cancelled => return false,
                OutputReady::Blocked(deadline) => std::thread::sleep(
                    deadline
                        .saturating_duration_since(now)
                        .min(Duration::from_millis(2)),
                ),
            }
        }
    }

    fn send(&self, kind: DeltaKind, text: String) -> Result<(), String> {
        let bytes = match self
            .available
            .clone()
            .try_acquire_many_owned(text.len() as u32)
        {
            Ok(bytes) => bytes,
            Err(_) => return Err(text),
        };
        self.deltas
            .try_send(Delta {
                kind,
                text,
                _bytes: bytes,
            })
            .map_err(|error| error.into_inner().text)
    }
}

struct StreamState {
    deltas: mpsc::Receiver<Delta>,
    trailing: Option<oneshot::Receiver<Option<(DeltaKind, String)>>>,
    completion: Option<oneshot::Receiver<Outcome>>,
    wake: Arc<Wake>,
    suffix: String,
    open: Option<(DeltaKind, usize)>,
    next_index: usize,
    done: bool,
}

fn push_delta_events(
    events: &mut Vec<Event>,
    open: &mut Option<(DeltaKind, usize)>,
    next_index: &mut usize,
    kind: DeltaKind,
    text: String,
) {
    let index = match *open {
        Some((active, idx)) if active == kind => idx,
        Some((_, prev_idx)) => {
            events.push(block_stop(prev_idx));
            let idx = *next_index;
            *next_index += 1;
            events.push(block_start(kind, idx));
            *open = Some((kind, idx));
            idx
        }
        None => {
            let idx = *next_index;
            *next_index += 1;
            events.push(block_start(kind, idx));
            *open = Some((kind, idx));
            idx
        }
    };
    events.push(block_delta(kind, index, text));
}

impl Consumer {
    pub(super) async fn into_response(
        self,
        completion: oneshot::Receiver<Outcome>,
        _tools_enabled: bool,
        suffix: String,
    ) -> Result<Response, ApiError> {
        let input_tokens = self.startup.await.map_err(|_| ApiError::unavailable())??;
        let request_id = format!("req_{suffix}");
        let start = event(
            "message_start",
            json!({ "message": message(&suffix, json!([]), None, input_tokens, 0) }),
        );
        let state = StreamState {
            deltas: self.deltas,
            trailing: Some(self.trailing),
            completion: Some(completion),
            wake: self.wake,
            suffix,
            open: None,
            next_index: 0,
            done: false,
        };
        let content = stream::unfold(state, |mut st| async move {
            if st.done {
                return None;
            }
            if let Some(Delta { kind, text, _bytes }) = st.deltas.recv().await {
                drop(_bytes);
                st.wake.notify();
                let mut events = Vec::with_capacity(3);
                push_delta_events(&mut events, &mut st.open, &mut st.next_index, kind, text);
                return Some((stream::iter(events), st));
            }
            if let Some(trailing) = st.trailing.take() {
                if let Ok(Some((kind, text))) = trailing.await {
                    let mut events = Vec::with_capacity(3);
                    push_delta_events(&mut events, &mut st.open, &mut st.next_index, kind, text);
                    return Some((stream::iter(events), st));
                }
            }
            st.done = true;
            let outcome = st
                .completion
                .take()
                .expect("completion consumed once")
                .await
                .map_err(|_| ApiError::unavailable())
                .and_then(|outcome| outcome.map_err(ApiError::from));
            let events = closing_events(outcome, &st.suffix, st.open, st.next_index);
            Some((stream::iter(events), st))
        })
        .flatten();
        let events = stream::iter([start])
            .chain(content)
            .map(Ok::<_, Infallible>);
        Ok(with_request_id(
            Sse::new(events).keep_alive(pings(PING_EVERY)).into_response(),
            &request_id,
        ))
    }
}

fn closing_events(
    outcome: Result<Reply, ApiError>,
    suffix: &str,
    open: Option<(DeltaKind, usize)>,
    mut next_index: usize,
) -> Vec<Event> {
    let reply = match outcome {
        Ok(reply) => reply,
        Err(error) => {
            return vec![event(
                "error",
                json!({ "error": { "type": error.kind, "message": error.message } }),
            )];
        }
    };

    let calls = reply.tool_calls();
    let mut events = Vec::new();
    if let Some((_, idx)) = open {
        events.push(block_stop(idx));
    } else if calls.is_empty() {
        events.push(block_start(DeltaKind::Text, 0));
        events.push(block_stop(0));
        next_index = 1;
    }
    let first_tool = next_index;
    for (index, call) in calls.iter().enumerate() {
        let index = first_tool + index;
        let content_block = tool_block(suffix, index, &call.name, &json!({}));
        let partial_json = call.input.to_string();
        events.extend([
            event(
                "content_block_start",
                json!({ "index": index, "content_block": content_block }),
            ),
            event(
                "content_block_delta",
                json!({
                    "index": index,
                    "delta": { "type": "input_json_delta", "partial_json": partial_json },
                }),
            ),
            block_stop(index),
        ]);
    }
    events.extend([
        event(
            "message_delta",
            json!({
                "delta": { "stop_reason": reply.stop_reason(), "stop_sequence": null },
                "usage": { "output_tokens": reply.output_tokens },
            }),
        ),
        event("message_stop", json!({})),
    ]);
    events
}

fn block_start(kind: DeltaKind, index: usize) -> Event {
    let content_block = match kind {
        DeltaKind::Text => json!({ "type": "text", "text": "" }),
        DeltaKind::Thinking => json!({ "type": "thinking", "thinking": "" }),
    };
    event(
        "content_block_start",
        json!({ "index": index, "content_block": content_block }),
    )
}

fn block_delta(kind: DeltaKind, index: usize, text: String) -> Event {
    let delta = match kind {
        DeltaKind::Text => json!({ "type": "text_delta", "text": text }),
        DeltaKind::Thinking => json!({ "type": "thinking_delta", "thinking": text }),
    };
    event(
        "content_block_delta",
        json!({ "index": index, "delta": delta }),
    )
}

fn block_stop(index: usize) -> Event {
    event("content_block_stop", json!({ "index": index }))
}

/// The Messages API's `ping`, whenever nothing else was sent for `every`.
fn pings(every: Duration) -> KeepAlive {
    KeepAlive::new().interval(every).event(event("ping", json!({})))
}

fn event(kind: &'static str, mut fields: Value) -> Event {
    fields["type"] = Value::from(kind);
    Event::default().event(kind).data(fields.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn producer_parks_and_times_out_without_waiting_on_the_consumer() {
        let (mut producer, _consumer) = channel(1024, Arc::new(Wake::default()));
        assert!(producer.start(56));
        for _ in 0..=DELTA_CAPACITY {
            assert!(producer.delta("unread"));
        }
        let OutputReady::Blocked(deadline) = producer.ready(Instant::now()) else {
            panic!("expected pressure")
        };
        assert_eq!(producer.ready(deadline), OutputReady::Cancelled);
        assert!(producer.cancelled());
    }

    #[tokio::test]
    async fn a_silent_stream_sends_pings_until_the_next_event() {
        let (sender, receiver) = oneshot::channel::<()>();
        let events = stream::once(async move {
            receiver.await.unwrap();
            Ok::<_, Infallible>(event("message_stop", json!({})))
        });
        let response = Sse::new(events).keep_alive(pings(Duration::from_millis(5))).into_response();
        let mut body = response.into_body().into_data_stream();
        for _ in 0..2 {
            let frame = body.next().await.unwrap().unwrap();
            assert_eq!(&frame[..], b"event: ping\ndata: {\"type\":\"ping\"}\n\n");
        }
        sender.send(()).unwrap();
        loop {
            let frame = body.next().await.unwrap().unwrap();
            if !frame.starts_with(b"event: ping") {
                assert!(frame.starts_with(b"event: message_stop"));
                break;
            }
        }
        assert!(body.next().await.is_none());
    }

    #[test]
    fn byte_credit_is_bounded_independently_of_frame_capacity() {
        let (mut producer, mut consumer) = channel(12, Arc::new(Wake::default()));
        assert!(producer.start(56));
        assert!(producer.delta("1234"));
        assert!(producer.delta("next"));
        assert!(matches!(
            producer.ready(Instant::now()),
            OutputReady::Blocked(_)
        ));
        let delta = consumer.deltas.try_recv().unwrap();
        assert_eq!(delta.text, "1234");
        drop(delta);
        assert_eq!(producer.ready(Instant::now()), OutputReady::Ready);
        assert_eq!(consumer.deltas.try_recv().unwrap().text, "next");
        assert!(!producer.delta("too large"));
    }
}

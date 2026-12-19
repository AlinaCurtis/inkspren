use super::{Protocol, ThinkingStream, VisibleText};
use inkspren_serve::tools::{Call, Tool};
use inkspren_serve::Failure;
use serde_json::Value;
use std::{borrow::Cow, fmt::Write};

pub(super) fn declarations(tools: &[Tool], mut tool_end: impl FnMut(usize, usize)) -> String {
    let mut json = String::from("[");
    for (i, tool) in tools.iter().enumerate() {
        if i != 0 {
            json.push(',');
        }
        json.push_str("{\"description\":");
        json_string(&mut json, &tool.description);
        json.push_str(",\"name\":");
        json_string(&mut json, &tool.name);
        json.push_str(",\"parameters\":");
        json_value(&mut json, &tool.input_schema);
        json.push_str(",\"type\":\"function\"}");
        tool_end(i, json.len());
    }
    json.push(']');
    json
}

pub(super) fn invocation(call: &Call) -> String {
    // The template writes the outer name before args, independent of JSON key sorting.
    let mut json = String::from("{\"name\":");
    json_string(&mut json, &call.name);
    json.push_str(",\"args\":");
    json_value(&mut json, &call.input);
    json.push('}');
    json
}

fn json_string(out: &mut String, text: &str) {
    for ch in serde_json::to_string(text)
        .expect("a string always serializes")
        .chars()
    {
        let mut units = [0; 2];
        match ch {
            // Jinja's HTML-safe tojson plus Python json.dumps(ensure_ascii=True).
            '<' | '>' | '&' | '\'' | '\u{7f}'..='\u{10ffff}' => {
                for unit in ch.encode_utf16(&mut units) {
                    write!(out, "\\u{unit:04x}").unwrap();
                }
            }
            _ => out.push(ch),
        }
    }
}

fn json_value(out: &mut String, value: &Value) {
    match value {
        Value::String(text) => json_string(out, text),
        Value::Array(elements) => {
            out.push('[');
            for (i, element) in elements.iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                json_value(out, element);
            }
            out.push(']');
        }
        Value::Object(fields) => {
            let mut fields: Vec<_> = fields.iter().collect();
            fields.sort_unstable_by_key(|(key, _)| *key);
            out.push('{');
            for (i, (key, field)) in fields.into_iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                json_string(out, key);
                out.push(':');
                json_value(out, field);
            }
            out.push('}');
        }
        Value::Number(number) if number.is_f64() => {
            // Debug uses shortest round-trip digits and Python's fixed/exponent cutoffs,
            // but its exponent omits the + and leading zeroes required by json.dumps.
            let float = format!("{:?}", number.as_f64().expect("float number"));
            if let Some((mantissa, exponent)) = float.split_once('e') {
                let exponent: i16 = exponent.parse().expect("float exponent");
                write!(out, "{mantissa}e{exponent:+03}").unwrap();
            } else {
                out.push_str(&float);
            }
        }
        _ => write!(out, "{value}").unwrap(),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum EmitKind {
    Text,
    Thinking,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Section {
    Thinking,
    Text,
    Other,
}

#[derive(Default)]
enum Frame {
    #[default]
    Between,
    Header {
        explicit: bool,
        name: Vec<u8>,
    },
    Text,
    Thinking,
    Call {
        header: Vec<u8>,
        json: Vec<u8>,
    },
}

pub(super) struct Decoder<'a> {
    tools: Cow<'a, [Tool]>,
    frame: Frame,
    visible: VisibleText,
    thinking: ThinkingStream,
    calls: Vec<Call>,
    strict: bool,
    recover_calls: bool,
}

impl<'a> Decoder<'a> {
    pub(super) fn new(tools: &'a [Tool], strict: bool) -> Self {
        Self::with_tools(Cow::Borrowed(tools), strict)
    }

    pub(super) fn owned(tools: Vec<Tool>, strict: bool) -> Decoder<'static> {
        Decoder::with_tools(Cow::Owned(tools), strict)
    }

    fn with_tools(tools: Cow<'a, [Tool]>, strict: bool) -> Self {
        Self {
            tools,
            frame: Frame::default(),
            visible: VisibleText::default(),
            thinking: ThinkingStream::default(),
            calls: Vec::new(),
            strict,
            recover_calls: false,
        }
    }

    /// `--tool-recovery`: a call that can't be parsed goes back as a call (see `error_call`)
    /// instead of as text. Only when not strict.
    pub(super) fn with_call_recovery(mut self, on: bool) -> Self {
        self.recover_calls = on;
        self
    }

    pub(super) fn section(&self) -> Section {
        match self.frame {
            Frame::Thinking => Section::Thinking,
            Frame::Text => Section::Text,
            Frame::Between | Frame::Header { .. } | Frame::Call { .. } => Section::Other,
        }
    }

    pub(super) fn has_calls(&self) -> bool {
        !self.calls.is_empty()
    }

    pub(super) fn has_tools(&self) -> bool {
        !self.tools.is_empty()
    }

    pub(super) fn push<'t>(
        &mut self,
        protocol: &Protocol,
        token: u32,
        special: bool,
        decode: impl FnOnce() -> &'t [u8],
        mut emit: impl FnMut(EmitKind, &str) -> bool,
    ) -> Result<bool, Failure> {
        if !special {
            match &mut self.frame {
                Frame::Text => {
                    return Ok(self.visible.push(decode, |s| emit(EmitKind::Text, s)));
                }
                Frame::Thinking => {
                    return Ok(self.thinking.push(decode, |s| emit(EmitKind::Thinking, s)));
                }
                Frame::Between if !self.tools.is_empty() => {
                    self.frame = Frame::Header {
                        explicit: false,
                        name: decode().to_vec(),
                    };
                }
                Frame::Header { name, .. } => name.extend(decode()),
                Frame::Call { json, .. } => json.extend(decode()),
                _ => {}
            }
            return Ok(true);
        }

        let frame = std::mem::take(&mut self.frame);
        self.frame = match frame {
            Frame::Call { header, json } => {
                if token != protocol.end_message {
                    return Err(invalid_call("unexpected control token in arguments"));
                }
                match self.parse_call(&header, &json) {
                    Ok(call) => self.calls.push(call),
                    Err(err) if !self.strict && self.recover_calls && error_call(&header, &json, &err).is_some() => {
                        let call = error_call(&header, &json, &err).expect("checked above");
                        eprintln!(
                            "[tool-codec] returning unparseable tool call as a `{}` call with an error ({} bytes; pass --strict-tool-json to fail): {err:?}",
                            call.name,
                            json.len()
                        );
                        self.calls.push(call);
                    }
                    Err(err) if !self.strict => {
                        eprintln!(
                            "[tool-codec] recovering unparseable tool call as text ({} bytes; pass --strict-tool-json to fail): {err:?}",
                            json.len()
                        );
                        let fallback = String::from_utf8_lossy(&json);
                        if !self.visible.push_text(&fallback, |s| emit(EmitKind::Text, s)) {
                            return Ok(false);
                        }
                    }
                    Err(err) => return Err(err),
                }
                Frame::Between
            }
            Frame::Between | Frame::Header { .. } if token == protocol.invoke => {
                if self.tools.is_empty() {
                    return Err(invalid_call("no tools were declared"));
                }
                // A bare name is only allowed between content blocks. It is never text.
                let header = match frame {
                    Frame::Header { name, .. } => name,
                    _ => Vec::new(),
                };
                Frame::Call {
                    header,
                    json: Vec::new(),
                }
            }
            // Low-bit models sometimes open a call without first closing the text or
            // thinking block they were in. Close that block as `end_message` would have
            // and parse the call, instead of failing the whole turn.
            Frame::Text | Frame::Thinking
                if token == protocol.invoke && !self.strict && !self.tools.is_empty() =>
            {
                eprintln!(
                    "[tool-codec] recovering tool call opened inside a content block (pass --strict-tool-json to fail)"
                );
                Frame::Call {
                    header: Vec::new(),
                    json: Vec::new(),
                }
            }
            _ if token == protocol.invoke => {
                return Err(invalid_call("invocation inside a content block"));
            }
            Frame::Header {
                explicit: true,
                name,
            } if !name.is_empty() && token != protocol.text && token != protocol.thinking => {
                return Err(invalid_call("invalid content marker after named assistant header"));
            }
            _ if token == protocol.model => Frame::Header {
                explicit: true,
                name: Vec::new(),
            },
            _ if token == protocol.text => {
                if !self.calls.is_empty() {
                    return Err(invalid_call("text after a tool call"));
                }
                Frame::Text
            }
            _ if token == protocol.thinking => Frame::Thinking,
            _ => Frame::Between,
        };
        let ok_text = self
            .visible
            .boundary(matches!(self.frame, Frame::Text), |s| emit(EmitKind::Text, s));
        let ok_thinking = self
            .thinking
            .boundary(matches!(self.frame, Frame::Thinking), |s| {
                emit(EmitKind::Thinking, s)
            });
        Ok(ok_text && ok_thinking)
    }

    fn parse_call(&self, header: &[u8], json: &[u8]) -> Result<Call, Failure> {
        let parsed = serde_json::from_slice::<Value>(json).or_else(|_| {
            if self.strict {
                return Err(());
            }
            repair_json_strings(json)
                .ok_or(())
                .and_then(|repaired| {
                    let v = serde_json::from_slice::<Value>(&repaired).map_err(|_| ())?;
                    eprintln!(
                        "[tool-codec] repaired malformed tool JSON ({} -> {} bytes; pass --strict-tool-json to disable)",
                        json.len(),
                        repaired.len()
                    );
                    Ok(v)
                })
        });
        let Ok(Value::Object(mut object)) = parsed else {
            return Err(invalid_call("invalid JSON object"));
        };
        let (Some(Value::String(name)), Some(input @ Value::Object(_))) =
            (object.remove("name"), object.remove("args"))
        else {
            return Err(invalid_call("expected a name and an args object"));
        };
        if !object.is_empty() {
            return Err(invalid_call("unexpected JSON fields"));
        }
        if !header.is_empty() && name.as_bytes() != header {
            return Err(invalid_call("header and JSON names differ"));
        }
        // Allow well-formed calls even if the model hallucinated an undeclared
        // tool name, so the caller can return `tool_result(is_error=true)` and
        // let the agent recover instead of failing the turn with HTTP 500.
        if name.is_empty() {
            return Err(invalid_call("empty tool name"));
        }
        Ok(Call { name, input })
    }

    /// `--tool-recovery`: when the reply hit its token limit inside a call, close that call as
    /// a call to the same tool with an error (see `cut_call`), so the reply can end as a tool
    /// call instead of `max_tokens` (which drops every call and, in Pi, ends the run after one
    /// compact-and-retry). Calls closed before it stay. Returns whether it did; the caller then
    /// finishes the reply as not capped. Seen in Terminal-Bench: the model carried a loop into
    /// the call the runaway stop opened and wrote it until the answer budget ran out.
    pub(super) fn recover_cut_call(&mut self) -> bool {
        if self.strict || !self.recover_calls {
            return false;
        }
        let Frame::Call { header, json } = &self.frame else {
            return false;
        };
        let Some(call) = cut_call(header, json) else {
            return false;
        };
        eprintln!(
            "[tool-codec] returning a tool call cut off at the token limit as a `{}` call with an error ({} bytes)",
            call.name,
            json.len()
        );
        self.calls.push(call);
        self.frame = Frame::Between;
        true
    }

    pub(super) fn finish(
        mut self,
        capped: bool,
        mut emit: impl FnMut(EmitKind, &str) -> bool,
    ) -> Result<(String, Vec<Call>), Failure> {
        if capped {
            self.calls.clear();
        } else if matches!(self.frame, Frame::Call { .. })
            || matches!(self.frame, Frame::Header { explicit: true, ref name } if !name.is_empty())
        {
            return Err(invalid_call("incomplete tool call"));
        }
        if !self.visible.boundary(false, |s| emit(EmitKind::Text, s))
            || !self
                .thinking
                .boundary(false, |s| emit(EmitKind::Thinking, s))
        {
            return Err(Failure::Cancelled);
        }
        Ok((self.visible.text, self.calls))
    }
}

fn invalid_call(reason: &str) -> Failure {
    Failure::Internal(format!("invalid Inkling tool framing: {reason}"))
}

/// `--tool-recovery`: a call the decoder can't use, returned as a call to the same tool whose
/// arguments carry the reason and the model's raw text. An agent then reports it to the model
/// as a failed call (Pi: "Validation failed for tool ...", with the arguments) and the model
/// can send it again; as text, the reply would end the agent's run. Needs the tool's name,
/// from the header or the start of the JSON; `None` without one.
fn error_call(header: &[u8], json: &[u8], err: &Failure) -> Option<Call> {
    let name = call_name(header, json)?;
    let reason = match serde_json::from_slice::<Value>(json) {
        Err(error) => format!("not valid JSON: {error}"),
        Ok(_) => match err {
            Failure::Internal(message) => message
                .trim_start_matches("invalid Inkling tool framing: ")
                .to_string(),
            _ => "unusable arguments".to_string(),
        },
    };
    Some(error_input(
        name,
        format!(
            "This tool call could not be read ({reason}), so nothing was run. Send the call again with valid JSON arguments."
        ),
        String::from_utf8_lossy(json).into_owned(),
    ))
}

/// Characters of a cut-off call kept in its error call: enough to show which call it was,
/// without putting the whole runaway back into the agent's context.
const CUT_CALL_TEXT_CHARS: usize = 1000;

/// `--tool-recovery`: a call cut off at the token limit, as a call to the same tool with the
/// reason and the start of the model's text. `None` without a name, as for `error_call`.
fn cut_call(header: &[u8], json: &[u8]) -> Option<Call> {
    let name = call_name(header, json)?;
    let raw = String::from_utf8_lossy(json);
    let total = raw.chars().count();
    let mut text: String = raw.chars().take(CUT_CALL_TEXT_CHARS).collect();
    if total > CUT_CALL_TEXT_CHARS {
        text.push_str(&format!(" [... {} more characters not shown]", total - CUT_CALL_TEXT_CHARS));
    }
    Some(error_input(
        name,
        format!(
            "This tool call was cut off after {total} characters, at the reply's token limit, so nothing was run. Send a shorter call; write a long file in several parts."
        ),
        text,
    ))
}

/// The tool's name for an error call: the call header, or the start of the JSON.
fn call_name(header: &[u8], json: &[u8]) -> Option<String> {
    let name = if header.is_empty() {
        leading_name(json)?
    } else {
        String::from_utf8(header.to_vec()).ok()?
    };
    (!name.is_empty() && name.len() <= 128 && !name.contains(char::is_whitespace)).then_some(name)
}

fn error_input(name: String, error: String, text: String) -> Call {
    let mut input = serde_json::Map::new();
    input.insert("error".into(), Value::String(error));
    input.insert("text".into(), Value::String(text));
    Call { name, input: Value::Object(input) }
}

/// The name at the start of a call's JSON, `{"name":"bash",...`, read without parsing the rest.
fn leading_name(json: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(json);
    let rest = text
        .trim_start()
        .strip_prefix('{')?
        .trim_start()
        .strip_prefix("\"name\"")?
        .trim_start()
        .strip_prefix(':')?
        .trim_start()
        .strip_prefix('"')?;
    let end = rest.find(['"', '\\'])?;
    (rest.as_bytes()[end] == b'"').then(|| rest[..end].to_string())
}

/// Lenient fallback repair for common LLM JSON-in-tool-call slips:
/// - raw unescaped control characters (`\n`, `\r`, `\t`, `< 0x20`) inside string literals
/// - invalid backslash escapes (e.g. bash `\'`, `\$`, `\.`) inside string literals
fn repair_json_strings(src: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(src.len() + 32);
    let mut in_string = false;
    let mut changed = false;
    let mut i = 0;
    while i < src.len() {
        let b = src[i];
        if !in_string {
            if b == b'"' {
                in_string = true;
            }
            out.push(b);
            i += 1;
            continue;
        }
        match b {
            b'"' => {
                in_string = false;
                out.push(b'"');
                i += 1;
            }
            b'\\' => {
                if i + 1 < src.len() {
                    let next = src[i + 1];
                    let valid = match next {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => true,
                        b'u' => {
                            i + 5 < src.len()
                                && src[i + 2..i + 6].iter().all(u8::is_ascii_hexdigit)
                        }
                        _ => false,
                    };
                    if valid {
                        out.push(b'\\');
                        out.push(next);
                    } else {
                        out.extend_from_slice(b"\\\\");
                        out.push(next);
                        changed = true;
                    }
                    i += 2;
                } else {
                    out.extend_from_slice(b"\\\\");
                    changed = true;
                    i += 1;
                }
            }
            b'\n' => {
                out.extend_from_slice(b"\\n");
                changed = true;
                i += 1;
            }
            b'\r' => {
                out.extend_from_slice(b"\\r");
                changed = true;
                i += 1;
            }
            b'\t' => {
                out.extend_from_slice(b"\\t");
                changed = true;
                i += 1;
            }
            0x00..=0x1f => {
                let hex = format!("\\u{:04x}", b);
                out.extend_from_slice(hex.as_bytes());
                changed = true;
                i += 1;
            }
            _ => {
                out.push(b);
                i += 1;
            }
        }
    }
    changed.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{END, EOS, INVOKE, MODEL, PROTOCOL, TEXT, THINKING};
    use serde_json::json;

    enum Event<'a> {
        Id(u32),
        Bytes(&'a [u8]),
    }
    use Event::{Bytes, Id};

    fn generated_with_decoder(
        mut decoder: Decoder<'_>,
        events: &[Event<'_>],
        streamed: &mut String,
        thinking: &mut String,
    ) -> Result<(String, Vec<Call>), Failure> {
        let mut emit = |kind: EmitKind, text: &str| {
            match kind {
                EmitKind::Text => streamed.push_str(text),
                EmitKind::Thinking => thinking.push_str(text),
            }
            true
        };
        // ROCm counts EOS but does not pass it to the token callback.
        for event in events {
            match event {
                Id(EOS) => return decoder.finish(false, emit),
                Id(id) => assert!(decoder.push(
                    &PROTOCOL,
                    *id,
                    true,
                    || panic!("decoded marker"),
                    &mut emit,
                )?),
                Bytes(bytes) => assert!(decoder.push(
                    &PROTOCOL,
                    0,
                    false,
                    || &bytes[..],
                    &mut emit,
                )?),
            }
        }
        // As `Protocol::reply`: a call cut off at the cap may be recovered (`--tool-recovery`).
        let capped = !decoder.recover_cut_call();
        decoder.finish(capped, emit)
    }

    fn generated_with_thinking(
        events: &[Event<'_>],
        streamed: &mut String,
        thinking: &mut String,
    ) -> Result<(String, Vec<Call>), Failure> {
        let tools = ["lookup", "next"].map(|name| Tool {
            name: name.into(),
            description: String::new(),
            input_schema: json!({}),
        });
        generated_with_decoder(Decoder::new(&tools, false), events, streamed, thinking)
    }

    fn generated_strict(
        events: &[Event<'_>],
        streamed: &mut String,
    ) -> Result<(String, Vec<Call>), Failure> {
        let tools = ["lookup", "next"].map(|name| Tool {
            name: name.into(),
            description: String::new(),
            input_schema: json!({}),
        });
        let mut thinking = String::new();
        generated_with_decoder(Decoder::new(&tools, true), events, streamed, &mut thinking)
    }

    fn generated(
        events: &[Event<'_>],
        streamed: &mut String,
    ) -> Result<(String, Vec<Call>), Failure> {
        let mut thinking = String::new();
        generated_with_thinking(events, streamed, &mut thinking)
    }

    #[test]
    fn model_ids_stream_thinking_separately_from_visible_text() {
        let mut streamed = String::new();
        let mut thinking = String::new();
        let (text, calls) = generated_with_thinking(
            &[
                Id(MODEL),
                Id(THINKING),
                Bytes(b"step 1 \xc3"),
                Bytes(b"\xa9"),
                Id(END),
                Id(MODEL),
                Id(TEXT),
                Bytes(b"done"),
                Id(END),
                Id(EOS),
            ],
            &mut streamed,
            &mut thinking,
        )
        .unwrap();
        assert_eq!(thinking, "step 1 é");
        assert_eq!(text, "done");
        assert_eq!(streamed, "done");
        assert!(calls.is_empty());
    }

    #[test]
    fn model_ids_stream_visible_text_and_buffer_multiple_calls() {
        let mut streamed = String::new();
        let Ok((text, calls)) = generated(
            &[
                Id(MODEL),
                Id(THINKING),
                Bytes(b"hidden deliberation"),
                Id(END),
                Id(MODEL),
                Id(TEXT),
                Bytes(b"Check \xe2\x98"),
                Bytes(b"\x83"),
                Id(END),
                Id(MODEL),
                Bytes(b"look"),
                Bytes(b"up"),
                Id(INVOKE),
                Bytes(br#"{"name":"lookup","args":{"search":"\u003c>\u00e9\ud83d\ude3a "#),
                Bytes(b"\xe2\x98"),
                Bytes(b"\x83"),
                Bytes(br#""}}"#),
                Id(END),
                Bytes(b"next"),
                Id(INVOKE),
                Bytes(br#"{"name":"next","args":{}}"#),
                Id(END),
                Id(EOS),
            ],
            &mut streamed,
        ) else {
            panic!("valid generation failed");
        };
        assert_eq!(streamed, "Check ☃");
        assert_eq!(text, streamed);
        assert_eq!(
            calls,
            [
                Call {
                    name: "lookup".into(),
                    input: json!({"search":"<>é😺 ☃"})
                },
                Call {
                    name: "next".into(),
                    input: json!({})
                }
            ]
        );
    }

    #[test]
    fn capped_generation_drops_closed_and_unfinished_calls_but_keeps_text() {
        let mut streamed = String::new();
        let events = [
            Id(TEXT),
            Bytes(b"visible"),
            Id(END),
            Id(MODEL),
            Bytes(b"lookup"),
            Id(INVOKE),
            Bytes(br#"{"name":"lookup","args":{}}"#),
            Id(END),
            Id(MODEL),
            Bytes(b"next"),
            Id(INVOKE),
            Bytes(br#"{"name":"next","args":{"q":"secret"#),
        ];
        let Ok((text, calls)) = generated(&events, &mut streamed) else {
            panic!("capped generation failed");
        };
        assert_eq!(streamed, "visible");
        assert_eq!(text, streamed);
        assert!(calls.is_empty());
        let Ok((_, calls)) = generated(&events[..8], &mut String::new()) else {
            panic!("cap immediately after a closed call failed");
        };
        assert!(calls.is_empty());
    }

    #[test]
    fn natural_stop_does_not_accept_malformed_or_incomplete_calls() {
        for events in [
            &[Id(MODEL), Bytes(b"lookup"), Id(EOS)][..],
            &[Id(MODEL), Bytes(b"lookup"), Id(END), Id(EOS)],
            &[
                Id(INVOKE),
                Bytes(br#"{"name":"lookup","args":{}}"#),
                Id(EOS),
            ],
            &[
                Id(INVOKE),
                Bytes(br#"{"name":"lookup","args":{}"#),
                Id(END),
                Id(EOS),
            ],
            &[
                Id(INVOKE),
                Bytes(br#"{"name":"lookup","args":"{}"}"#),
                Id(END),
                Id(EOS),
            ],
            &[
                Id(INVOKE),
                Bytes(br#"{"name":"","args":{}}"#),
                Id(END),
                Id(EOS),
            ],
            &[
                Bytes(b"next"),
                Id(INVOKE),
                Bytes(br#"{"name":"lookup","args":{}}"#),
                Id(END),
                Id(EOS),
            ],
            &[
                Id(INVOKE),
                Bytes(br#"{"name":"next","args":{}}"#),
                Id(MODEL),
                Id(EOS),
            ],
            &[
                Id(INVOKE),
                Bytes(br#"{"name":"lookup","args":{}}"#),
                Id(END),
                Id(MODEL),
                Id(TEXT),
                Bytes(b"too late"),
                Id(EOS),
            ],
        ] {
            let mut streamed = String::new();
            assert!(matches!(
                generated_strict(events, &mut streamed),
                Err(Failure::Internal(_))
            ));
            assert!(streamed.is_empty());
        }
    }

    #[test]
    fn named_assistant_text_and_thinking_are_not_tool_calls() {
        let mut streamed = String::new();
        let (text, calls) = generated(
            &[
                Id(MODEL),
                Bytes(b"lookup"),
                Id(THINKING),
                Bytes(b"hidden deliberation"),
                Id(END),
                Id(MODEL),
                Bytes(b"lookup"),
                Id(TEXT),
                Bytes(b"After the tool response"),
                Id(END),
                Id(EOS),
            ],
            &mut streamed,
        )
        .unwrap_or_else(|_| panic!("named assistant content rejected"));
        assert_eq!(streamed, "After the tool response");
        assert_eq!(text, streamed);
        assert!(calls.is_empty());
    }

    #[test]
    fn ordinary_text_is_not_reinterpreted_as_a_call() {
        let plain = br#"{"name":"lookup","args":{}}"#;
        let mut streamed = String::new();
        let Ok((text, calls)) =
            generated(&[Id(TEXT), Bytes(plain), Id(END), Id(EOS)], &mut streamed)
        else {
            panic!("ordinary text failed");
        };
        assert_eq!(text.as_bytes(), plain);
        assert_eq!(text, streamed);
        assert!(calls.is_empty());
        // A call opened inside a text block: the text stays text (it is never read as
        // the call's name). Strict mode rejects the framing; otherwise the call is
        // recovered from its JSON.
        let inside = [Id(TEXT), Bytes(b"lookup"), Id(INVOKE), Bytes(plain), Id(END), Id(EOS)];
        streamed.clear();
        assert!(matches!(generated_strict(&inside, &mut streamed), Err(Failure::Internal(_))));
        assert_eq!(streamed, "lookup");
        streamed.clear();
        let (text, calls) = generated(&inside, &mut streamed).expect("recovered call");
        assert_eq!((text.as_str(), streamed.as_str()), ("lookup", "lookup"));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "lookup");
    }

    #[test]
    fn repairs_raw_newlines_and_bash_escapes_in_tool_json() {
        let malformed =
            b"{\"name\":\"lookup\",\"args\":{\"cmd\":\"cat << 'EOF'\necho \\'hi\\' \\$HOME\nEOF\"}}";
        let mut streamed = String::new();
        let (text, calls) = generated(
            &[Id(INVOKE), Bytes(malformed), Id(END), Id(EOS)],
            &mut streamed,
        )
        .expect("recoverable raw newlines and bash escapes should repair cleanly");
        assert!(text.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "lookup");
        assert_eq!(
            calls[0].input["cmd"].as_str().unwrap(),
            "cat << 'EOF'\necho \\'hi\\' \\$HOME\nEOF"
        );
    }

    #[test]
    fn repairs_truncated_unicode_escape_in_tool_json() {
        let malformed =
            br#"{"name":"lookup","args":{"command":"grep foo bar 2\u002\u003e/dev/null"}}"#;
        let mut streamed = String::new();
        let (text, calls) = generated(
            &[Id(INVOKE), Bytes(malformed), Id(END), Id(EOS)],
            &mut streamed,
        )
        .expect("truncated \\u escape should repair cleanly");
        assert!(text.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].input["command"].as_str().unwrap(),
            r"grep foo bar 2\u002>/dev/null"
        );
    }

    #[test]
    fn recovers_a_call_opened_inside_a_content_block_when_not_strict() {
        let call = br#"{"name":"lookup","args":{"q":1}}"#;
        for (block, before) in [(TEXT, "I'll look it up."), (THINKING, "")] {
            let events = [
                Id(MODEL),
                Id(block),
                Bytes(b"I'll look it up."),
                Id(INVOKE),
                Bytes(call),
                Id(END),
                Id(EOS),
            ];
            let (mut streamed, mut thinking) = (String::new(), String::new());
            let (text, calls) = generated_with_thinking(&events, &mut streamed, &mut thinking)
                .expect("a call inside a content block should be recovered");
            assert_eq!(text, before);
            assert_eq!(streamed, before);
            assert_eq!(thinking, if block == THINKING { "I'll look it up." } else { "" });
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].name, "lookup");
            assert_eq!(calls[0].input, json!({"q": 1}));

            let mut streamed = String::new();
            assert!(matches!(generated_strict(&events, &mut streamed), Err(Failure::Internal(_))));
        }
        // Without declared tools the marker is still an error.
        let mut sink = (String::new(), String::new());
        let no_tools = generated_with_decoder(
            Decoder::new(&[], false),
            &[Id(MODEL), Id(TEXT), Bytes(b"x"), Id(INVOKE), Bytes(call), Id(END), Id(EOS)],
            &mut sink.0,
            &mut sink.1,
        );
        assert!(matches!(no_tools, Err(Failure::Internal(_))));
    }

    #[test]
    fn recovers_unparseable_tool_json_as_text_when_not_strict() {
        let unclosed = br#"{"name":"bash","args":{"command":"cd /testbed && python - << 'EOF\"}}"#;
        let mut streamed = String::new();
        let (text, calls) = generated(
            &[Id(INVOKE), Bytes(unclosed), Id(END), Id(EOS)],
            &mut streamed,
        )
        .expect("unparseable tool JSON should fall back to assistant text instead of 500");
        assert!(calls.is_empty());
        assert_eq!(text, std::str::from_utf8(unclosed).unwrap());
        assert_eq!(streamed, text);
    }

    #[test]
    fn tool_recovery_returns_unparseable_tool_json_as_a_call_with_the_error() {
        let tools = ["bash", "read"].map(|name| Tool {
            name: name.into(),
            description: String::new(),
            input_schema: json!({}),
        });
        // The baseline's semver miss: the closing quote escaped one level too many.
        let unclosed = br#"{"name":"bash","args":{"command":"sed -n '40,50p' semver.py\"}}"#;
        let mut streamed = String::new();
        let mut thinking = String::new();
        let (text, calls) = generated_with_decoder(
            Decoder::new(&tools, false).with_call_recovery(true),
            &[Id(MODEL), Id(TEXT), Bytes(b"Fixing it."), Id(END), Id(MODEL), Id(INVOKE), Bytes(unclosed), Id(END), Id(EOS)],
            &mut streamed,
            &mut thinking,
        )
        .expect("an unparseable call should come back as a call");
        assert_eq!(text, "Fixing it.");
        assert_eq!(streamed, text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[0].input["text"], std::str::from_utf8(unclosed).unwrap());
        let error = calls[0].input["error"].as_str().unwrap();
        assert!(error.starts_with("This tool call could not be read (not valid JSON: "), "{error}");
        assert!(calls[0].input.get("command").is_none());

        // Valid JSON with the wrong shape: the decoder's reason. The header names the tool.
        let mut sink = (String::new(), String::new());
        let (_, calls) = generated_with_decoder(
            Decoder::new(&tools, false).with_call_recovery(true),
            &[Id(MODEL), Bytes(b"read"), Id(INVOKE), Bytes(br#"{"name":"read","arguments":{"path":"a"}}"#), Id(END), Id(EOS)],
            &mut sink.0,
            &mut sink.1,
        )
        .unwrap();
        assert_eq!(calls[0].name, "read");
        assert!(calls[0].input["error"].as_str().unwrap().contains("expected a name and an args object"));

        // No name anywhere: text, as without recovery.
        let mut sink = (String::new(), String::new());
        let (text, calls) = generated_with_decoder(
            Decoder::new(&tools, false).with_call_recovery(true),
            &[Id(INVOKE), Bytes(br#"{"args":{"command":"ls"#), Id(END), Id(EOS)],
            &mut sink.0,
            &mut sink.1,
        )
        .unwrap();
        assert!(calls.is_empty());
        assert_eq!(text, r#"{"args":{"command":"ls"#);

        // Strict mode still fails the request.
        let mut sink = (String::new(), String::new());
        let strict = generated_with_decoder(
            Decoder::new(&tools, true).with_call_recovery(true),
            &[Id(INVOKE), Bytes(unclosed), Id(END), Id(EOS)],
            &mut sink.0,
            &mut sink.1,
        );
        assert!(matches!(strict, Err(Failure::Internal(_))));

        assert_eq!(leading_name(br#" { "name" : "write", "args": "#).as_deref(), Some("write"));
        assert_eq!(leading_name(br#"{"name":"wr\"ite"}"#), None);
        assert_eq!(leading_name(br#"{"args":{},"name":"x"}"#), None);
    }

    #[test]
    fn tool_recovery_returns_a_call_cut_off_at_the_cap_as_a_call_with_the_error() {
        let tools = ["bash"].map(|name| Tool {
            name: name.into(),
            description: String::new(),
            input_schema: json!({}),
        });
        // circuit-fibsqrt (Terminal-Bench, Q28b): a heredoc that kept going until the budget ran out.
        let long = format!(
            r#"{{"name":"bash","args":{{"command":"cat > plan.txt << 'EOF'\n{}"#,
            "Let me reconsider the ordering once more.\n".repeat(60)
        );
        let mut sink = (String::new(), String::new());
        let (text, calls) = generated_with_decoder(
            Decoder::new(&tools, false).with_call_recovery(true),
            &[Id(MODEL), Id(TEXT), Bytes(b"Writing the plan."), Id(END), Id(MODEL), Id(INVOKE), Bytes(long.as_bytes())],
            &mut sink.0,
            &mut sink.1,
        )
        .expect("a cut-off call should come back as a call");
        assert_eq!(text, "Writing the plan.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        let error = calls[0].input["error"].as_str().unwrap();
        assert!(error.starts_with(&format!("This tool call was cut off after {} characters", long.len())), "{error}");
        let shown = calls[0].input["text"].as_str().unwrap();
        assert!(shown.starts_with(&long[..CUT_CALL_TEXT_CHARS]));
        assert!(shown.ends_with(&format!("[... {} more characters not shown]", long.len() - CUT_CALL_TEXT_CHARS)));

        // A call closed before the cut one stays; a short cut call is shown whole.
        let mut sink = (String::new(), String::new());
        let (_, calls) = generated_with_decoder(
            Decoder::new(&tools, false).with_call_recovery(true),
            &[
                Id(MODEL), Id(INVOKE), Bytes(br#"{"name":"bash","args":{"command":"ls"}}"#), Id(END),
                Id(MODEL), Bytes(b"bash"), Id(INVOKE), Bytes(br#"{"args":{"command":"echo"#),
            ],
            &mut sink.0,
            &mut sink.1,
        )
        .unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].input, json!({"command": "ls"}));
        assert_eq!(calls[1].name, "bash");
        assert_eq!(calls[1].input["text"], r#"{"args":{"command":"echo"#);

        // Without recovery, in strict mode, or without a name: dropped, as before.
        for (decoder, events) in [
            (Decoder::new(&tools, false), &[Id(INVOKE), Bytes(long.as_bytes())][..]),
            (Decoder::new(&tools, true).with_call_recovery(true), &[Id(INVOKE), Bytes(long.as_bytes())][..]),
            (Decoder::new(&tools, false).with_call_recovery(true), &[Id(INVOKE), Bytes(br#"{"args":{"command":"ls"#)][..]),
        ] {
            let mut sink = (String::new(), String::new());
            let (_, calls) = generated_with_decoder(decoder, events, &mut sink.0, &mut sink.1).unwrap();
            assert!(calls.is_empty());
        }
    }

    #[test]
    fn forced_text_token_switches_directly_from_thinking_to_text() {
        let mut text = String::new();
        let mut thinking = String::new();
        let events = [
            Id(MODEL),
            Id(THINKING),
            Bytes(b"looping thought"),
            Id(TEXT),
            Bytes(b"final answer"),
            Id(EOS),
        ];
        let (final_text, calls) = generated_with_thinking(&events, &mut text, &mut thinking)
            .expect("direct thinking -> text transition should succeed");
        assert_eq!(thinking, "looping thought");
        assert_eq!(text, "final answer");
        assert_eq!(final_text, "final answer");
        assert!(calls.is_empty());
    }

    #[test]
    fn protocol_boundary_and_tool_aware_forcing_decode_cleanly() {
        let mut text = String::new();
        let mut thinking = String::new();
        let events = [
            Id(MODEL),
            Id(THINKING),
            Bytes(b"looping thought"),
            Id(END),
            Id(MODEL),
            Id(TEXT),
            Bytes(b"final answer"),
            Id(END),
            Id(EOS),
        ];
        let (final_text, calls) = generated_with_thinking(&events, &mut text, &mut thinking)
            .expect("3-token thinking -> text transition should succeed");
        assert_eq!(thinking, "looping thought");
        assert_eq!(text, "final answer");
        assert_eq!(final_text, "final answer");
        assert!(calls.is_empty());

        let mut text = String::new();
        let mut thinking = String::new();
        let tool_events = [
            Id(MODEL),
            Id(THINKING),
            Bytes(b"thinking before tool"),
            Id(END),
            Id(MODEL),
            Bytes(b"lookup"),
            Id(INVOKE),
            Bytes(br#"{"name":"lookup","args":{"q":1}}"#),
            Id(END),
            Id(EOS),
        ];
        let (final_text, calls) = generated_with_thinking(&tool_events, &mut text, &mut thinking)
            .expect("tool-aware forcing transition should parse tool call");
        assert_eq!(thinking, "thinking before tool");
        assert!(final_text.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "lookup");

        // After a tool call, injecting TEXT is forbidden by protocol and rejected by Decoder.
        let mut text = String::new();
        let mut thinking = String::new();
        let bad_after_call = [
            Id(MODEL),
            Bytes(b"lookup"),
            Id(INVOKE),
            Bytes(br#"{"name":"lookup","args":{"q":1}}"#),
            Id(END),
            Id(MODEL),
            Id(THINKING),
            Bytes(b"second thought"),
            Id(END),
            Id(MODEL),
            Id(TEXT),
            Id(EOS),
        ];
        assert!(matches!(
            generated_with_thinking(&bad_after_call, &mut text, &mut thinking),
            Err(Failure::Internal(_))
        ));
    }
}

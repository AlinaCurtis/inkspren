//! `--reply-checkpoint` (lever 31): the tokens the model generated for each finished reply.
//!
//! A client sends a reply back as text and JSON, and rendering that again often gives other
//! tokens than the model wrote: the prompt escapes `<`, `>`, `&` and `'` in tool calls, and a
//! sampled token split need not be the tokenizer's own. A checkpoint of the state after the reply
//! is only usable if the next prompt starts with exactly its tokens, so this memory maps the
//! rendered form of a reply, at the place in the conversation where it was generated, back to
//! the generated tokens. The text is the same either way.
use super::{encode_text, tool_codec, Protocol, Tokenizer};
use inkspren_serve::tools::{Call, Tool, Turn};
use rustc_hash::FxHashMap;
use std::collections::VecDeque;

/// Tokens kept (rendered and generated together), oldest reply out first: 32 MiB of ids.
const MAX_TOKENS: usize = 8 << 20;

const SEED: u64 = 0xcbf29ce484222325;

fn hash(mut h: u64, tokens: &[u32]) -> u64 {
    for &token in tokens {
        h = (h ^ u64::from(token)).wrapping_mul(0x100000001b3);
        h ^= h >> 29;
    }
    h
}

struct Reply {
    rendered: Box<[u32]>,
    generated: Box<[u32]>,
}

/// Where a reply starts (hash of every token before it) and how it renders.
type Key = (u64, u64);

pub(super) struct Replies {
    map: FxHashMap<Key, Reply>,
    order: VecDeque<Key>,
    tokens: usize,
    limit: usize,
}

/// Hashes a growing prompt once, however many replies it holds.
#[derive(Clone, Copy)]
pub(super) struct Cursor {
    at: usize,
    hash: u64,
}

impl Default for Cursor {
    fn default() -> Self {
        Self { at: 0, hash: SEED }
    }
}

impl Cursor {
    fn advance(&mut self, tokens: &[u32]) -> u64 {
        self.hash = hash(self.hash, &tokens[self.at..]);
        self.at = tokens.len();
        self.hash
    }
}

impl Replies {
    pub(super) fn new() -> Self {
        Self::with_limit(MAX_TOKENS)
    }

    fn with_limit(limit: usize) -> Self {
        Self { map: FxHashMap::default(), order: VecDeque::new(), tokens: 0, limit }
    }

    fn insert_at(&mut self, prefix: u64, rendered: Vec<u32>, generated: Vec<u32>) {
        let key = (prefix, hash(SEED, &rendered));
        let size = rendered.len() + generated.len();
        // Rendering gives the generated tokens anyway, unless an older reply says otherwise.
        if (rendered == generated && !self.map.contains_key(&key)) || size > self.limit {
            return;
        }
        let reply = Reply { rendered: rendered.into(), generated: generated.into() };
        if let Some(old) = self.map.insert(key, reply) {
            self.tokens -= old.rendered.len() + old.generated.len();
            self.order.retain(|other| *other != key);
        }
        self.order.push_back(key);
        self.tokens += size;
        while self.tokens > self.limit {
            let oldest = self.order.pop_front().expect("tokens are charged to an entry");
            let old = self.map.remove(&oldest).expect("ordered keys are present");
            self.tokens -= old.rendered.len() + old.generated.len();
        }
    }

    /// Remembers that `generated` (ending in the end-of-sampling token) followed `prompt` and
    /// that a client's copy of it renders as `rendered`.
    pub(super) fn insert(&mut self, prompt: &[u32], rendered: Vec<u32>, generated: Vec<u32>) {
        self.insert_at(hash(SEED, prompt), rendered, generated);
    }

    /// The generated tokens of the assistant turn rendered at `tokens[start..]`, if they differ.
    pub(super) fn recall(&self, cursor: &mut Cursor, tokens: &[u32], start: usize) -> Option<&[u32]> {
        if self.map.is_empty() {
            return None;
        }
        let rendered = &tokens[start..];
        let key = (cursor.advance(&tokens[..start]), hash(SEED, rendered));
        let reply = self.map.get(&key)?;
        (*reply.rendered == *rendered).then_some(&*reply.generated)
    }

    /// Learns the replies inside a saved prompt (one read from the checkpoint store), so that a
    /// restarted server renders its conversation to the same tokens again.
    pub(super) fn learn(&mut self, protocol: &Protocol, tk: &Tokenizer, tokens: &[u32]) {
        let mut cursor = Cursor::default();
        for range in assistant_turns(protocol, tokens) {
            let mut generated = tokens[range.clone()].to_vec();
            if generated.last() != Some(&protocol.eos) {
                generated.push(protocol.eos);
            }
            if let Some(rendered) = rendered(protocol, tk, &generated) {
                self.insert_at(cursor.advance(&tokens[..range.start]), rendered, generated);
            }
        }
    }

    pub(super) fn len(&self) -> usize {
        self.map.len()
    }
}

/// The assistant turns of a prompt, each up to and including its end-of-sampling token (the last
/// one may lack it: a reply checkpoint stops before it).
fn assistant_turns(protocol: &Protocol, tokens: &[u32]) -> Vec<std::ops::Range<usize>> {
    let input_role = |token| [protocol.system, protocol.user, protocol.tool].contains(&token);
    let mut turns = Vec::new();
    let mut at = 0;
    while at < tokens.len() {
        let end = if input_role(tokens[at]) {
            protocol.end_message
        } else {
            protocol.eos
        };
        let stop = tokens[at..].iter().position(|&t| t == end).map_or(tokens.len(), |n| at + n + 1);
        if end == protocol.eos {
            turns.push(at..stop);
        }
        at = stop;
    }
    turns
}

/// How a client's copy of a generated reply renders in the next prompt, or `None` for a reply
/// the strict decoder refuses: a client gets those in a repaired form (`--tool-recovery`), which
/// must stay what the model reads back.
pub(super) fn rendered(protocol: &Protocol, tk: &Tokenizer, generated: &[u32]) -> Option<Vec<u32>> {
    let (&eos, body) = generated.split_last()?;
    if eos != protocol.eos {
        return None;
    }
    // Only whether any tool is declared matters to the decoder.
    let tools = [Tool { name: String::new(), description: String::new(), input_schema: serde_json::Value::Null }];
    let mut decoder = tool_codec::Decoder::new(&tools, true);
    let (mut thinking, mut said) = (String::new(), false);
    let mut late_thinking = false;
    let mut emit = |kind, text: &str| {
        match kind {
            tool_codec::EmitKind::Text => said = true,
            tool_codec::EmitKind::Thinking => {
                late_thinking |= said;
                thinking.push_str(text);
            }
        }
        true
    };
    for &token in body {
        decoder.push(protocol, token, tk.is_special(token), || tk.decode_bytes(token), &mut emit).ok()?;
    }
    let (text, calls) = decoder.finish(false, &mut emit).ok()?;
    if late_thinking {
        return None;
    }
    protocol.assistant_tokens(&Turn::Assistant { thinking, text, calls }, |text| encode_text(tk, text)).ok()
}

impl Protocol {
    /// One assistant turn, as `render_prompt` writes it.
    fn assistant_tokens(
        &self,
        turn: &Turn,
        mut encode_text: impl FnMut(&str) -> Result<Vec<u32>, super::Failure>,
    ) -> Result<Vec<u32>, super::Failure> {
        let Turn::Assistant { thinking, text, calls } = turn else {
            unreachable!("only assistant turns are generated");
        };
        let mut tokens = Vec::new();
        let mut message = |name: Option<&str>, kind: u32, content: &str| -> Result<(), super::Failure> {
            tokens.push(self.model);
            if let Some(name) = name {
                tokens.extend(encode_text(name)?);
            }
            tokens.push(kind);
            tokens.extend(encode_text(content)?);
            tokens.push(self.end_message);
            Ok(())
        };
        if !thinking.is_empty() {
            message(None, self.thinking, thinking)?;
        }
        if !text.is_empty() || (calls.is_empty() && thinking.is_empty()) {
            message(None, self.text, text)?;
        }
        for call in calls {
            message(Some(&call.name), self.invoke, &tool_codec::invocation(call))?;
        }
        tokens.push(self.eos);
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tokenizer() -> (Tokenizer, Protocol) {
        let tk = Tokenizer::from_test_vocab(&[
            "<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>",
            "<|content_tool_error|>", "<|content_text|>", "<|content_thinking|>", "<|content_xml|>",
            "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>",
        ]);
        let protocol = Protocol::load(&tk).unwrap();
        (tk, protocol)
    }

    fn request(messages: Vec<Turn>) -> inkspren_serve::Request {
        inkspren_serve::Request {
            system: None,
            messages,
            tools: vec![],
            max_tokens: 20,
            sampling: inkspren_serve::Sampling { temp: 0., top_k: 0, top_p: 1. },
            prefix_access: Default::default(),
            cache_marks: vec![],
            effort: None,
        }
    }

    fn render(p: &Protocol, tk: &Tokenizer, replies: &Replies, messages: Vec<Turn>) -> Vec<u32> {
        p.render_prompt(&request(messages), "0.2", |text| encode_text(tk, text), |_, _, _| unreachable!(),
            |_, _| unreachable!(), Some(replies)).unwrap().0
    }

    fn call(command: &str) -> Turn {
        Turn::Assistant {
            thinking: "a & b".into(),
            text: String::new(),
            calls: vec![Call { name: "bash".into(), input: json!({ "command": command }) }],
        }
    }

    fn raw(tk: &Tokenizer, text: &str) -> Vec<u32> {
        tk.encode(text, true)
    }

    #[test]
    fn a_reply_comes_back_as_its_generated_tokens_only_where_it_was_generated() {
        let (tk, p) = tokenizer();
        let user = || Turn::User("hi".into());
        let prompt = render(&p, &tk, &Replies::new(), vec![user()]);
        let generated = raw(&tk, "<|message_model|><|content_thinking|>a & b<|end_message|><|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls && cat <x>\"}}<|end_message|><|content_model_end_sampling|>");
        let shown = rendered(&p, &tk, &generated).unwrap();
        assert_ne!(shown, generated, "the prompt escapes & and <");
        let mut replies = Replies::new();
        replies.insert(&prompt, shown, generated.clone());

        let result = || Turn::Result { name: "bash".into(), text: "ok".into(), is_error: false };
        let next = render(&p, &tk, &replies, vec![user(), call("ls && cat <x>"), result()]);
        assert!(next.starts_with(&[prompt.clone(), generated.clone()].concat()));
        // Another command, or the same reply after another prompt, renders as before.
        for messages in [
            vec![user(), call("ls && cat <y>"), result()],
            vec![Turn::User("ho".into()), call("ls && cat <x>"), result()],
        ] {
            let plain = render(&p, &tk, &Replies::new(), messages.clone());
            assert_eq!(render(&p, &tk, &replies, messages), plain);
        }

        // A restarted server learns the same replies from a saved prompt, whole or cut before
        // the end-of-sampling token.
        for saved in [&next[..], &next[..prompt.len() + generated.len() - 1]] {
            let mut learned = Replies::new();
            learned.learn(&p, &tk, saved);
            assert_eq!(learned.len(), 1);
            assert_eq!(render(&p, &tk, &learned, vec![user(), call("ls && cat <x>"), result()]), next);
        }
    }

    #[test]
    fn rendering_one_turn_agrees_with_the_whole_prompt() {
        let (tk, p) = tokenizer();
        let text = |thinking: &str, text: &str| Turn::Assistant { thinking: thinking.into(), text: text.into(), calls: vec![] };
        let mut both = call("x");
        if let Turn::Assistant { text, .. } = &mut both { *text = "now".into(); }
        for turn in [text("", ""), text("t", ""), text("", "a"), text("t", "a"), call("a<b"), both] {
            let before = render(&p, &tk, &Replies::new(), vec![Turn::User("q".into())]);
            let whole = render(&p, &tk, &Replies::new(), vec![Turn::User("q".into()), turn.clone()]);
            assert_eq!(whole[before.len()..], p.assistant_tokens(&turn, |s| encode_text(&tk, s)).unwrap());
        }
    }

    #[test]
    fn repaired_and_unfinished_replies_are_not_remembered() {
        let (tk, p) = tokenizer();
        for reply in [
            "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"a\nb\"}}<|end_message|><|content_model_end_sampling|>",
            "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",<|end_message|><|content_model_end_sampling|>",
            "<|message_model|><|content_thinking|>x<|content_invoke_tool_json|>{\"name\":\"a\",\"args\":{}}<|end_message|><|content_model_end_sampling|>",
            "<|message_model|><|content_text|>a<|end_message|><|message_model|><|content_thinking|>b<|end_message|><|content_model_end_sampling|>",
            "<|message_model|><|content_text|>cut",
        ] {
            assert_eq!(rendered(&p, &tk, &raw(&tk, reply)), None, "{reply}");
        }
        // Two thinking blocks reach the client as one.
        let split = raw(&tk, "<|message_model|><|content_thinking|>a<|end_message|><|message_model|><|content_thinking|>b<|end_message|><|message_model|><|content_text|>c<|end_message|><|content_model_end_sampling|>");
        let joined = raw(&tk, "<|message_model|><|content_thinking|>ab<|end_message|><|message_model|><|content_text|>c<|end_message|><|content_model_end_sampling|>");
        assert_eq!(rendered(&p, &tk, &split), Some(joined));
    }

    #[test]
    fn the_oldest_replies_go_first_and_a_newer_one_replaces_its_place() {
        let mut replies = Replies::with_limit(12);
        for i in 0..3u32 {
            replies.insert(&[i], vec![1, 2], vec![3, 4 + i]);
        }
        assert_eq!((replies.len(), replies.tokens), (3, 12));
        replies.insert(&[0], vec![1, 2], vec![9, 9]);
        replies.insert(&[7], vec![1, 2], vec![3, 3]);
        assert_eq!((replies.len(), replies.tokens), (3, 12));
        let at = |p: u32| replies.recall(&mut Cursor::default(), &[p, 1, 2], 1).map(<[u32]>::to_vec);
        assert_eq!((at(0), at(1), at(2), at(7)), (Some(vec![9, 9]), None, Some(vec![3, 6]), Some(vec![3, 3])));
        // The same tokens as rendered need no entry, but do replace an older reply.
        replies.insert(&[8], vec![1, 2], vec![1, 2]);
        assert_eq!(replies.len(), 3);
        replies.insert(&[7], vec![1, 2], vec![1, 2]);
        assert_eq!(replies.recall(&mut Cursor::default(), &[7, 1, 2], 1), Some(&[1, 2][..]));
    }
}

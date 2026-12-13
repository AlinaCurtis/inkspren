//! Byte-level BPE tokenizer for Inkling 2 (GPT-4o / o200k style pre-tokenizer), built from GGUF vocab + merges.

mod unicode_tables;
use crate::gguf::{Gguf, Value};
use unicode_tables::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use smol_str::SmolStr;

#[derive(Clone)]
pub struct Tokenizer {
    /// Decoded bytes of every token, concatenated; token `i` is `bytes[offsets[i]..offsets[i + 1]]`.
    bytes: Vec<u8>,
    offsets: Vec<u32>,
    special: Vec<bool>,
    /// Token text (GPT-2 byte-to-unicode form) -> id. Most tokens fit `SmolStr`'s inline buffer.
    tok_to_id: FxHashMap<SmolStr, u32>,
    /// (left id, right id) -> (rank, merged id)
    merges: FxHashMap<(u32, u32), (u32, u32)>,
    specials: Vec<(SmolStr, u32)>,
    /// Every special starts with `<|`, so a `<` not followed by `|` can be skipped.
    specials_pipe: bool,
    byte_to_id: [u32; 256],
    /// GPT-2 byte-to-unicode char for each byte.
    byte_char: [char; 256],
    ascii_flags: [u8; 128],
    pub eos: u32,
}

fn uflags(c: u32) -> u8 {
    let i = RUN_START.partition_point(|&s| s <= c);
    RUN_FLAGS[i - 1]
}
#[inline] fn is_l(f: u8) -> bool { f & (U_LU | U_LL | U_LT | U_LM | U_LO) != 0 }
#[inline] fn is_n(f: u8) -> bool { f & U_N != 0 }
#[inline] fn is_ws(f: u8) -> bool { f & U_WS != 0 }
#[inline] fn is_ucls(f: u8) -> bool { f & (U_LU | U_LT | U_LM | U_LO | U_M) != 0 }
#[inline] fn is_lcls(f: u8) -> bool { f & (U_LL | U_LM | U_LO | U_M) != 0 }

/// Scratch reused across the pieces of one `encode` call.
#[derive(Default)]
struct Scratch {
    cps: Vec<char>,
    byte_at: Vec<usize>,
    flags: Vec<u8>,
    spans: Vec<(usize, usize)>,
    mapped: String,
}

fn byte_unicode_maps() -> ([char; 256], [u16; 324]) {
    let mut byte_char = ['\0'; 256];
    let mut uni_to_byte = [u16::MAX; 324];
    let mut n = 0u32;
    for b in 0..256u32 {
        let keep = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let cp = if keep { b } else { n += 1; 255 + n };
        byte_char[b as usize] = char::from_u32(cp).unwrap();
        uni_to_byte[cp as usize] = b as u16;
    }
    (byte_char, uni_to_byte)
}

impl Tokenizer {
    pub fn load(g: &Gguf) -> Tokenizer {
        let tokens = match &g.kv["tokenizer.ggml.tokens"] { Value::AS(v) => v, _ => panic!("no tokens") };
        let tok_type = match &g.kv["tokenizer.ggml.token_type"] { Value::AI(v) => v, _ => panic!("no token types") };
        let merges_s = match &g.kv["tokenizer.ggml.merges"] { Value::AS(v) => v, _ => panic!("no merges") };

        let (byte_char, uni_to_byte) = byte_unicode_maps();

        let mut tok_to_id = FxHashMap::with_capacity_and_hasher(tokens.len(), Default::default());
        let mut special = Vec::with_capacity(tokens.len());
        let mut offsets = Vec::with_capacity(tokens.len() + 1);
        let mut bytes = Vec::with_capacity(tokens.len() * 6);
        offsets.push(0u32);
        for (i, t) in tokens.iter().enumerate() {
            let is_special = tok_type[i] == 3;
            special.push(is_special);
            if is_special {
                bytes.extend_from_slice(t.as_bytes());
            } else {
                tok_to_id.insert(t.clone(), i as u32);
                for ch in t.chars() {
                    match uni_to_byte.get(ch as usize).copied().filter(|&b| b != u16::MAX) {
                        Some(b) => bytes.push(b as u8),
                        None => { let mut buf = [0u8; 4]; bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes()); }
                    }
                }
            }
            offsets.push(u32::try_from(bytes.len()).expect("vocabulary bytes exceed u32"));
        }

        let mut merges = FxHashMap::with_capacity_and_hasher(merges_s.len(), Default::default());
        let mut joined = String::new();
        for (rank, m) in merges_s.iter().enumerate() {
            let (a, b) = m.split_once(' ').expect("bad merge");
            joined.clear();
            joined.push_str(a);
            joined.push_str(b);
            if let (Some(&ia), Some(&ib), Some(&im)) = (tok_to_id.get(a), tok_to_id.get(b), tok_to_id.get(joined.as_str())) {
                merges.insert((ia, ib), (rank as u32, im));
            }
        }

        let mut specials: Vec<(SmolStr, u32)> = tokens.iter().enumerate()
            .filter(|(i, _)| special[*i]).map(|(i, t)| (t.clone(), i as u32)).collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        let specials_pipe = specials.iter().all(|(s, _)| s.starts_with("<|"));

        let mut byte_to_id = [0u32; 256];
        for (b, ch) in byte_char.iter().enumerate() {
            let mut buf = [0u8; 4];
            byte_to_id[b] = *tok_to_id.get(&*ch.encode_utf8(&mut buf)).expect("byte token missing");
        }
        let ascii_flags = std::array::from_fn(|c| uflags(c as u32));
        let eos = g.u("tokenizer.ggml.eos_token_id") as u32;
        Tokenizer { bytes, offsets, special, tok_to_id, merges, specials, specials_pipe, byte_to_id, byte_char, ascii_flags, eos }
    }

    pub fn is_special(&self, id: u32) -> bool { self.special.get(id as usize).copied().unwrap_or(false) }

    /// Raw bytes of one token (special tokens rendered literally).
    #[inline]
    pub fn decode_bytes(&self, id: u32) -> &[u8] {
        let i = id as usize;
        &self.bytes[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    #[inline]
    fn flags(&self, c: char) -> u8 {
        let c = c as u32;
        if c < 128 { self.ascii_flags[c as usize] } else { uflags(c) }
    }

    /// GPT-4o pre-tokenizer regex, hand-matched:
    ///  [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    /// |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    /// |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
    fn split(s: &[char], f: &[u8], spans: &mut Vec<(usize, usize)>) {
        let n = s.len();
        let lower = |c: char| c.to_ascii_lowercase();
        let contraction = |e: usize| -> usize {
            if e < n && s[e] == '\'' && e + 1 < n {
                let a = lower(s[e + 1]);
                let b = if e + 2 < n { lower(s[e + 2]) } else { '\0' };
                if (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') { return e + 3; }
                if matches!(a, 's' | 't' | 'm' | 'd') { return e + 2; }
            }
            e
        };
        let is_p = |i: usize| i < n && s[i] != '\r' && s[i] != '\n' && !is_l(f[i]) && !is_n(f[i]);
        let body1 = |k: usize| -> Option<usize> {
            let mut u = k;
            while u < n && is_ucls(f[u]) { u += 1; }
            let mut t = u + 1;
            while t > k {
                t -= 1;
                if t < n && is_lcls(f[t]) {
                    let mut e = t;
                    while e < n && is_lcls(f[e]) { e += 1; }
                    return Some(e);
                }
            }
            None
        };
        let body2 = |k: usize| -> Option<usize> {
            let mut u = k;
            while u < n && is_ucls(f[u]) { u += 1; }
            if u == k { return None; }
            let mut e = u;
            while e < n && is_lcls(f[e]) { e += 1; }
            Some(e)
        };
        let mut i = 0;
        while i < n {
            let mut end: Option<usize> = None;
            for alt in 0..2 {
                let body = |k: usize| if alt == 0 { body1(k) } else { body2(k) };
                if is_p(i) {
                    if let Some(e) = body(i + 1) { end = Some(contraction(e)); break; }
                }
                if let Some(e) = body(i) { end = Some(contraction(e)); break; }
            }
            if end.is_none() && is_n(f[i]) {
                let mut e = i;
                while e < n && e < i + 3 && is_n(f[e]) { e += 1; }
                end = Some(e);
            }
            if end.is_none() {
                let cls = |j: usize| j < n && !is_ws(f[j]) && !is_l(f[j]) && !is_n(f[j]);
                let mut k = i;
                if s[k] == ' ' && cls(k + 1) { k += 1; }
                if cls(k) {
                    let mut e = k;
                    while cls(e) { e += 1; }
                    while e < n && matches!(s[e], '\r' | '\n' | '/') { e += 1; }
                    end = Some(e);
                }
            }
            if end.is_none() && is_ws(f[i]) {
                let mut w = i;
                while w < n && is_ws(f[w]) { w += 1; }
                let last = (i..w).rev().find(|&j| s[j] == '\r' || s[j] == '\n');
                end = Some(if let Some(l) = last { l + 1 } else if w == n { w } else if w - i >= 2 { w - 1 } else { w });
            }
            let e = match end { Some(e) if e > i => e, _ => i + 1 };
            spans.push((i, e));
            i = e;
        }
    }

    fn bpe(&self, piece: &str, mapped: &mut String, out: &mut Vec<u32>) {
        // fast path: whole piece is a token
        mapped.clear();
        mapped.extend(piece.bytes().map(|b| self.byte_char[b as usize]));
        if let Some(&id) = self.tok_to_id.get(mapped.as_str()) { out.push(id); return; }
        let mut sym: SmallVec<[u32; 32]> = piece.bytes().map(|b| self.byte_to_id[b as usize]).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for j in 0..sym.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(sym[j], sym[j + 1])) {
                    if best.is_none_or(|b| rank < b.0) { best = Some((rank, j, merged)); }
                }
            }
            match best {
                Some((_, j, m)) => { sym[j] = m; sym.remove(j + 1); }
                None => break,
            }
        }
        out.extend_from_slice(&sym);
    }

    fn encode_plain(&self, text: &str, scratch: &mut Scratch, out: &mut Vec<u32>) {
        if text.is_empty() { return; }
        let Scratch { cps, byte_at, flags, spans, mapped } = scratch;
        cps.clear();
        byte_at.clear();
        flags.clear();
        spans.clear();
        for (at, c) in text.char_indices() {
            cps.push(c);
            byte_at.push(at);
            flags.push(self.flags(c));
        }
        byte_at.push(text.len());
        Self::split(cps, flags, spans);
        for &(a, b) in spans.iter() {
            self.bpe(&text[byte_at[a]..byte_at[b]], mapped, out);
        }
    }

    /// Encode text; when `parse_special`, literal `<|...|>` control tokens become their ids.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        let mut scratch = Scratch::default();
        let mut plain_start = 0;
        if parse_special {
            let bytes = text.as_bytes();
            let mut pos = 0;
            while let Some(found) = memchr::memchr(b'<', &bytes[pos..]) {
                pos += found;
                if self.specials_pipe && bytes.get(pos + 1) != Some(&b'|') {
                    pos += 1;
                    continue;
                }
                if let Some((s, id)) = self.specials.iter().find(|(s, _)| text[pos..].starts_with(s.as_str())) {
                    self.encode_plain(&text[plain_start..pos], &mut scratch, &mut out);
                    out.push(*id);
                    pos += s.len();
                    plain_start = pos;
                } else {
                    pos += 1;
                }
            }
        }
        self.encode_plain(&text[plain_start..], &mut scratch, &mut out);
        out
    }

    /// Build a minimal byte-level tokenizer for CPU unit tests without a GGUF file.
    #[doc(hidden)]
    pub fn from_test_vocab(special_tokens: &[&str]) -> Tokenizer {
        let (byte_char, _) = byte_unicode_maps();
        let mut tok_to_id = FxHashMap::with_capacity_and_hasher(256, Default::default());
        let mut special = Vec::with_capacity(256 + special_tokens.len());
        let mut offsets = Vec::with_capacity(256 + special_tokens.len() + 1);
        let mut bytes = Vec::with_capacity(256 + special_tokens.len() * 24);
        let mut byte_to_id = [0u32; 256];
        offsets.push(0u32);
        for b in 0..256u32 {
            let mut buf = [0u8; 4];
            let s = byte_char[b as usize].encode_utf8(&mut buf);
            tok_to_id.insert(SmolStr::new(s), b);
            byte_to_id[b as usize] = b;
            special.push(false);
            bytes.push(b as u8);
            offsets.push(bytes.len() as u32);
        }
        let mut specials = Vec::with_capacity(special_tokens.len());
        let mut eos = 256u32;
        for (idx, &t) in special_tokens.iter().enumerate() {
            let id = 256 + idx as u32;
            special.push(true);
            bytes.extend_from_slice(t.as_bytes());
            offsets.push(bytes.len() as u32);
            specials.push((SmolStr::new(t), id));
            if t == "<|content_model_end_sampling|>" {
                eos = id;
            }
        }
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        let specials_pipe = specials.iter().all(|(s, _)| s.starts_with("<|"));
        let ascii_flags = std::array::from_fn(|c| uflags(c as u32));
        Tokenizer {
            bytes,
            offsets,
            special,
            tok_to_id,
            merges: FxHashMap::default(),
            specials,
            specials_pipe,
            byte_to_id,
            byte_char,
            ascii_flags,
            eos,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_plain_never_emits_special_tokens_and_round_trips_bytes() {
        let tk = Tokenizer::from_test_vocab(&[
            "<||>",
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|message_user|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        ]);
        let samples = [
            "<|endoftext|>",
            "<|im_start|>user\nhi<|im_end|>",
            "before <|message_user|> middle <|end_message|> after <|content_model_end_sampling|>",
            "<||>",
        ];
        for text in samples {
            let plain = tk.encode(text, false);
            assert!(plain.iter().all(|&id| !tk.is_special(id)), "plain emitted special for {text:?}");
            let decoded: Vec<u8> = plain.iter().flat_map(|&id| tk.decode_bytes(id)).copied().collect();
            assert_eq!(decoded, text.as_bytes());

            let parsed = tk.encode(text, true);
            assert!(parsed.iter().any(|&id| tk.is_special(id)), "parsed missed special for {text:?}");
        }
        let normal = "hello world! 123\nfoo_bar()";
        assert_eq!(tk.encode(normal, false), tk.encode(normal, true));
    }
}

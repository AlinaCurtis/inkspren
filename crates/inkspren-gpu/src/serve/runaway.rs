//! Runaway stop (`serve --runaway-stop v2|v3|v4`) and answer forcing (`--answer-forcing`), both off by default.
//!
//! A port of the workspace's `bench/runaway.py` (rules `runaway-v2`, `runaway-v3`, and `runaway-v4`); keep the two in step.
//! It stops a generation that repeats itself *structurally*, which a verbatim loop check misses:
//!   - `loop`:    a unit repeated back to back (upstream's `_detect_verbatim_loop` in `run_eval_suites.py`);
//!   - `count`:   the tail, every digit run folded to `0`, is periodic over >= `COUNT_MIN_SPAN` characters
//!                (`Chapter 3368 ... Chapter 3369 ...`, `1973,1974,1975,...`);
//!   - `lines`:   the lines of the last `LINES_WORDS` words are many, nearly all copied (from the prompt or earlier
//!                output), partly copied from earlier output, and nearly all share a template (a 6-character prefix
//!                or suffix of >= `LINES_SHARE` distinct lines): `- User: "write a X about Y" -> ...`;
//!                v3 adds prompt progress (only fires on third-pass quotes or ungrounded lists; v4 lowers the
//!                third-pass threshold from `0.75` to `0.55`);
//!   - `copy`:    nearly every word of the last `COPY_WORDS` words lies in a 3-word run found in the prompt or in
//!                earlier output (a long copy of the document, often telegraphic);
//!                v3 adds prompt progress (fires on a single-region document dump or third-pass copying; v4 uses `0.55`);
//!   - `ordinal`: (v3+) a consecutively numbered list running past `max(50, 1.5 * units + 20)`;
//!   - `requote`: (v4) low-novelty (`<= 0.10`) third-pass re-quoting (`>= 200` and `>= 0.75 * tot`) over `1,200` words.
//!
//! Words are runs of letters and digits, case- and width-folded, with curly quotes and dashes straightened; each
//! CJK character is one word, and a short list of function words is dropped. The thresholds come from replaying
//! the saved eval streams (`RUNAWAY.md` in the workspace).
//!
//! Unless `--answer-forcing` is enabled, the serve loop ends a stopped request as if it had reached `max_tokens`
//! (`stop_reason: "max_tokens"`, which every client already handles) and logs `[runaway] event=stop ...` to stderr.

use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Version {
    V2,
    V3,
    V4,
}

impl Version {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::V2 => "runaway-v2",
            Self::V3 => "runaway-v3",
            Self::V4 => "runaway-v4",
        }
    }
}

const N: usize = 3;
const COPY_WORDS: usize = 2_000;
const COPY_NOVELTY: f64 = 0.06;
const LINES_WORDS: usize = 1_200;
const LINES_MIN: usize = 40;
const LINES_COVERED: f64 = 0.75;
const LINES_COPIED: f64 = 0.90;
const LINES_TEMPLATE: f64 = 0.85;
const LINES_SHARE: usize = 5;
const LINES_SELF: f64 = 0.05;
const PREFIX: usize = 6;
const SUFFIX: usize = 6;
const COUNT_MIN_SPAN: usize = 4_000;
const CHECK_EVERY: usize = 96;
const TAIL: usize = 8_000;
const LINE_CAP: usize = 4_096;

// --- v3: prompt progress ----------------------------------------------------------------------------------------
const QUOTE_MAXOCC: usize = 8;
const QUOTE_RECENT: usize = 64;
const LOOP_THIRD: f64 = 0.75;
const LINES_QUOTES_MIN: usize = 40;
const COPY_NEW: f64 = 0.8;
const COPY_CONC: f64 = 0.9;
const COPY_MERGE: usize = 60;
const RUN_GAP: usize = 8;
const RUN_JUMP: usize = 40;
const ORD_MIN: f64 = 50.0;
const ORD_FACTOR: f64 = 1.5;
const ORD_SLACK: f64 = 20.0;
const ORD_STREAK: usize = 10;
const RAWLINE_CAP: usize = 48;
// --- v4: faster third-pass stop + low-novelty requote rule ---
const V4_LOOP_THIRD: f64 = 0.55;
const REQUOTE_WORDS: usize = 1_200;
const REQUOTE_NOVELTY: f64 = 0.10;
const REQUOTE_MIN: usize = 200;
const REQUOTE_QUOTES_MIN: usize = 40;
const REQUOTE_THIRD: f64 = 0.75;

const ORD_KEYWORDS: &[&str] = &[
    "turn", "chapter", "row", "item", "request", "message", "entry", "line", "step", "no", "number",
];

/// Sorted for `binary_search`.
const STOPWORDS: &[&str] = &[
    "a", "am", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "did", "do", "does", "done",
    "for", "from", "had", "has", "have", "he", "her", "here", "hers", "him", "his", "i", "if", "in", "is", "it",
    "its", "me", "mine", "my", "no", "not", "of", "on", "or", "our", "ours", "she", "so", "than", "that", "the",
    "their", "theirs", "them", "then", "there", "these", "they", "this", "those", "to", "us", "was", "we", "were",
    "with", "you", "your", "yours",
];

fn is_stopword(w: &str) -> bool {
    STOPWORDS.binary_search(&w).is_ok()
}

/// Case fold, fullwidth ASCII to ASCII, curly quotes and dashes straightened; one character in, one out.
fn fold_char(c: char) -> char {
    if c.is_ascii() {
        return c.to_ascii_lowercase();
    }
    match c {
        '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{2032}' | '\u{02BC}' | '\u{00B4}' => '\'',
        '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' | '\u{2033}' | '\u{00AB}' | '\u{00BB}' | '\u{300C}'
        | '\u{300D}' => '"',
        '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
        '\u{3000}' => ' ',
        '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).map_or(c, |a| a.to_ascii_lowercase()),
        _ => {
            let mut low = c.to_lowercase();
            match (low.next(), low.next()) {
                (Some(l), None) => l,
                _ => c,
            }
        }
    }
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() && !is_cjk(c)
}

/// Python regex `\w` (`c.is_alphanumeric() || c == '_'`).
fn is_re_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Matches Python `_ORD`:
/// `[^\w\n]{0,4}(?:(?:turn|chapter|row|item|request|message|entry|line|step|no|number)\s*(\d{1,6})\b|(\d{1,6})\s*[.:)\]])`
fn match_ord(s: &str) -> Option<usize> {
    let mut skipped = 0usize;
    let mut start = s.len();
    for (idx, ch) in s.char_indices() {
        if ch == '\n' || is_re_word(ch) {
            start = idx;
            break;
        }
        skipped += 1;
        if skipped > 4 {
            return None;
        }
    }
    let rest = &s[start..];
    if rest.is_empty() {
        return None;
    }
    fn take_digits(tail: &str) -> Option<(usize, &str)> {
        let mut end = 0usize;
        let mut count = 0usize;
        for (idx, ch) in tail.char_indices() {
            if ch.is_ascii_digit() {
                count += 1;
                if count > 6 {
                    break;
                }
                end = idx + ch.len_utf8();
            } else {
                break;
            }
        }
        if count == 0 {
            return None;
        }
        let val = tail[..end].parse::<usize>().ok()?;
        Some((val, &tail[end..]))
    }
    for kw in ORD_KEYWORDS {
        if rest.len() >= kw.len()
            && rest.is_char_boundary(kw.len())
            && rest[..kw.len()].eq_ignore_ascii_case(kw)
        {
            let after_kw = rest[kw.len()..].trim_start_matches(char::is_whitespace);
            let (val, after_digits) = take_digits(after_kw)?;
            if after_digits.chars().next().is_none_or(|c| !is_re_word(c)) {
                return Some(val);
            }
            return None;
        }
    }
    let (val, after_digits) = take_digits(rest)?;
    let after_ws = after_digits.trim_start_matches(char::is_whitespace);
    if matches!(after_ws.as_bytes().first(), Some(b'.' | b':' | b')' | b']')) {
        return Some(val);
    }
    None
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Hash of a word and of its digit-folded form (every run of ASCII digits becomes one `0`), and whether it holds
/// a digit.
fn word_hashes(w: &str) -> (u64, u64, bool) {
    let mut raw = 0xcbf2_9ce4_8422_2325u64;
    let mut fold = raw;
    let mut digit = false;
    let mut in_run = false;
    for &b in w.as_bytes() {
        raw = (raw ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        if b.is_ascii_digit() {
            digit = true;
            if !in_run {
                fold = (fold ^ u64::from(b'0')).wrapping_mul(0x0000_0100_0000_01b3);
            }
            in_run = true;
        } else {
            fold = (fold ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            in_run = false;
        }
    }
    (mix(raw), mix(fold), digit)
}

fn trigram(a: u64, b: u64, c: u64) -> u64 {
    mix(a.rotate_left(1) ^ mix(b.rotate_left(17) ^ mix(c ^ 0x9e37_79b9_7f4a_7c15)))
}

/// Splits text into content words, exactly as the streaming detector does.
#[derive(Default)]
struct Words {
    cur: String,
}

impl Words {
    /// Feeds one folded character; calls `out` with each finished content word.
    fn push(&mut self, c: char, out: &mut impl FnMut(&str)) {
        if is_word_char(c) {
            self.cur.push(c);
            return;
        }
        self.flush(out);
        if is_cjk(c) {
            let mut buf = [0u8; 4];
            out(c.encode_utf8(&mut buf));
        }
    }

    fn flush(&mut self, out: &mut impl FnMut(&str)) {
        if !self.cur.is_empty() {
            if !is_stopword(&self.cur) {
                out(&self.cur);
            }
            self.cur.clear();
        }
    }
}

/// Decodes literal `\uXXXX` escapes (some long documents arrive JSON-escaped inside the prompt).
fn unescape(text: &str) -> std::borrow::Cow<'_, str> {
    if !text.contains("\\u") {
        return text.into();
    }
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut last = 0;
    while i + 6 <= b.len() {
        if b[i] == b'\\' && b[i + 1] == b'u' && b[i + 2..i + 6].iter().all(u8::is_ascii_hexdigit) {
            out.push_str(&text[last..i]);
            let code = u32::from_str_radix(&text[i + 2..i + 6], 16).unwrap_or(0xFFFD);
            out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
            i += 6;
            last = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&text[last..]);
    out.into()
}

enum Occurrences {
    One(u32),
    Many(Box<Vec<u32>>),
    /// Occurs more than `QUOTE_MAXOCC` times (boilerplate): still counts for `in_prompt`, not for quotes.
    Overflow,
}

impl Occurrences {
    fn positions(&self) -> Option<&[u32]> {
        match self {
            Self::One(pos) => Some(std::slice::from_ref(pos)),
            Self::Many(list) => Some(list.as_slice()),
            Self::Overflow => None,
        }
    }
}

/// Hashes of the prompt's word trigrams: `raw` (digits kept, every trigram with up to `QUOTE_MAXOCC`
/// positions) and `fold` (digit runs folded, only the trigrams that hold a digit; the others are in `raw`).
#[derive(Default)]
pub(crate) struct PromptIndex {
    raw: FxHashMap<u64, Occurrences>,
    fold: FxHashSet<u64>,
    units: usize,
}

impl PromptIndex {
    pub(crate) fn new(prompt: &str, user_turns: usize) -> Self {
        let text = unescape(prompt);
        let mut index = Self::default();
        index.raw.reserve(text.len() / 8);
        let mut nwords = 0usize;
        let mut w0 = (0u64, 0u64, false);
        let mut w1 = (0u64, 0u64, false);
        let mut split = Words::default();
        let mut out = |w: &str| {
            let cur = word_hashes(w);
            if nwords >= 2 {
                let i = (nwords - 2) as u32;
                let h = trigram(w0.0, w1.0, cur.0);
                match index.raw.get_mut(&h) {
                    None => {
                        index.raw.insert(h, Occurrences::One(i));
                    }
                    Some(entry) => match entry {
                        Occurrences::One(first) => {
                            *entry = Occurrences::Many(Box::new(vec![*first, i]));
                        }
                        Occurrences::Many(list) if list.len() < QUOTE_MAXOCC => {
                            list.push(i);
                        }
                        Occurrences::Many(_) => *entry = Occurrences::Overflow,
                        Occurrences::Overflow => {}
                    },
                }
                if w0.2 || w1.2 || cur.2 {
                    index.fold.insert(trigram(w0.1, w1.1, cur.1));
                }
            }
            w0 = w1;
            w1 = cur;
            nwords += 1;
        };
        for ch in text.chars() {
            split.push(fold_char(ch), &mut out);
        }
        split.flush(&mut out);
        let mut units = user_turns;
        if let Some(v) = match_ord(&text) {
            units = units.max(v);
        }
        for (idx, _) in text.match_indices('\n') {
            if let Some(v) = match_ord(&text[idx + 1..]) {
                units = units.max(v);
            }
        }
        index.units = units;
        index
    }

    pub(crate) fn units(&self) -> usize {
        self.units
    }
}

/// Coverage of one word stream: per word, bit 1 = inside a trigram found in the prompt, bit 2 = inside one found
/// only in earlier output (a trigram counts as earlier output once the next trigram no longer overlaps it).
#[derive(Default)]
struct Track {
    seen: FxHashSet<u64>,
    pending: VecDeque<(usize, u64)>,
    w1: u64,
    w2: u64,
    n: usize,
    cov: Vec<u8>,
    /// Prefix sums of uncovered words, final up to `n - N + 1`.
    unc: Vec<u32>,
}

impl Track {
    fn new() -> Self {
        Self { unc: vec![0], ..Self::default() }
    }

    fn push(&mut self, w: u64, in_prompt: impl Fn(u64) -> bool) {
        let i = self.n;
        self.n += 1;
        self.cov.push(0);
        if i + 1 >= N {
            let h = trigram(self.w1, self.w2, w);
            let src = if in_prompt(h) {
                1
            } else if self.seen.contains(&h) {
                2
            } else {
                0
            };
            if src != 0 {
                for c in &mut self.cov[i + 1 - N..=i] {
                    *c |= src;
                }
            }
            self.pending.push_back((i, h));
        }
        self.w1 = self.w2;
        self.w2 = w;
        while let Some(&(j, h)) = self.pending.front() {
            if j + N > i {
                break;
            }
            self.seen.insert(h);
            self.pending.pop_front();
        }
        if i + 1 >= N {
            let fin = i + 1 - N;
            while self.unc.len() <= fin {
                let k = self.unc.len() - 1;
                self.unc.push(self.unc[k] + u32::from(self.cov[k] == 0));
            }
        }
    }

    fn novelty(&self, span: usize) -> Option<f64> {
        let n = self.unc.len() - 1;
        (n >= span).then(|| f64::from(self.unc[n] - self.unc[n - span]) / span as f64)
    }
}

/// `t[t.len() - need..]` has period `p` (so it equals its last `p` characters tiled).
fn periodic(t: &[char], need: usize, p: usize) -> bool {
    let start = t.len() - need;
    (start..t.len() - p).all(|i| t[i] == t[i + p])
}

/// Upstream's verbatim loop check (periods 1..1500 characters).
fn verbatim_loop(t: &[char]) -> Option<usize> {
    let n = t.len();
    if n < 160 {
        return None;
    }
    let blank = |p: usize| t[n - p..].iter().all(|c| c.is_whitespace());
    for p in 1..25 {
        let need = (p * 16).max(160);
        if n < need || blank(p) {
            continue;
        }
        if periodic(t, need, p) {
            return Some(p);
        }
    }
    for (lo, hi, reps) in [(25, 241, 6), (241, 1501, 4)] {
        for p in lo..hi {
            let need = p * reps;
            if n < need {
                break;
            }
            if t[n - 1] != t[n - 1 - p] || (reps == 4 && t[n - 8] != t[n - 8 - p]) || blank(p) {
                continue;
            }
            if periodic(t, need, p) {
                return Some(p);
            }
        }
    }
    None
}

/// `t` has every digit run folded to `0`. A period `p` repeated over the last max(min_span, p * reps) characters
/// (reps 16 up to 24, 6 up to 240, 4 up to 1500); the unit must hold a number and something else.
fn count_loop(t: &[char], min_span: usize) -> Option<usize> {
    let n = t.len();
    if n < min_span {
        return None;
    }
    for p in 1..1501 {
        let reps = if p <= 24 { 16 } else if p <= 240 { 6 } else { 4 };
        let need = min_span.max(p * reps);
        if n < need {
            return None;
        }
        if t[n - 1] != t[n - 1 - p] || t[n - 2] != t[n - 2 - p] {
            continue;
        }
        let unit = &t[n - p..];
        if !unit.contains(&'0') || unit.iter().all(|&c| c == ' ' || c == '0') {
            continue;
        }
        if periodic(t, need, p) {
            return Some(p);
        }
    }
    None
}

struct Line {
    prefix: String,
    suffix: String,
    first: usize,
    end: usize,
    hash: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Hit {
    pub rule: &'static str,
    pub detail: String,
    /// Characters and content words fed when the rule fired.
    pub chars: usize,
    pub words: usize,
}

/// Feed the generated text in order (thinking, then visible text); a rule that fires ends the request.
pub(crate) struct Detector {
    version: Version,
    index: PromptIndex,
    raw: Track,
    fold: Track,
    split: Words,
    chars: usize,
    raw_tail: Vec<char>,
    cnt_tail: Vec<char>,
    cnt_space: bool,
    cnt_digit: bool,
    line: String,
    line_len: usize,
    line_word0: usize,
    lines: VecDeque<Line>,
    since_check: usize,
    utf8: Vec<u8>,
    hit: Option<Hit>,
    // v3: prompt progress & ordinal
    qlast: FxHashMap<u64, usize>,
    qtimes: FxHashMap<u64, usize>,
    qnew: Vec<u32>,
    qrep: Vec<u32>,
    q3: Vec<u32>,
    run: Option<(usize, usize)>,
    qpos: VecDeque<(usize, u32)>,
    rawline: String,
    rawline_len: usize,
    ord_prev: Option<usize>,
    ord_streak: usize,
    ord_tripped: bool,
    /// When true (warmup before lazy prompt indexing), only `loop`/`count`, word counting, and
    /// ordinal streak tracking run; `lines`/`copy`/ordinal firing wait for the full index.
    fast_only: bool,
}

impl Detector {
    pub(crate) fn new(index: PromptIndex, version: Version) -> Self {
        Self::with_mode(index, version, false)
    }

    fn new_fast(version: Version) -> Self {
        Self::with_mode(PromptIndex::default(), version, true)
    }

    pub(crate) fn reset_output(&mut self) {
        let index = std::mem::take(&mut self.index);
        *self = Self::with_mode(index, self.version, self.fast_only);
    }

    fn with_mode(index: PromptIndex, version: Version, fast_only: bool) -> Self {
        Self {
            version,
            index,
            raw: Track::new(),
            fold: Track::new(),
            split: Words::default(),
            chars: 0,
            raw_tail: Vec::new(),
            cnt_tail: Vec::new(),
            cnt_space: true,
            cnt_digit: false,
            line: String::new(),
            line_len: 0,
            line_word0: 0,
            lines: VecDeque::new(),
            since_check: 0,
            utf8: Vec::new(),
            hit: None,
            qlast: FxHashMap::default(),
            qtimes: FxHashMap::default(),
            qnew: vec![0],
            qrep: vec![0],
            q3: vec![0],
            run: None,
            qpos: VecDeque::new(),
            rawline: String::new(),
            rawline_len: 0,
            ord_prev: None,
            ord_streak: 0,
            ord_tripped: false,
            fast_only,
        }
    }

    fn ordinal_needs_units(&self) -> bool {
        self.version != Version::V2 && self.ord_tripped
    }

    fn words(&self) -> usize {
        self.raw.n
    }

    fn quote(&mut self, raw_word: u64) {
        let i = self.raw.n;
        let mut kind = 0u8;
        if i + 1 >= N {
            let h = trigram(self.raw.w1, self.raw.w2, raw_word);
            if let Some(pos) = self.index.raw.get(&h).and_then(Occurrences::positions) {
                if self.qlast.get(&h).is_none_or(|&last| i - last > QUOTE_RECENT) {
                    let times = self.qtimes.get(&h).copied().unwrap_or(0);
                    self.qtimes.insert(h, times + 1);
                    self.qlast.insert(h, i);
                    let npass = times / pos.len();
                    kind = match npass {
                        0 => 1,
                        1 => 2,
                        _ => 3,
                    };
                }
                let nxt = if pos.len() > 1 {
                    self.run
                        .filter(|&(rw, _)| i - rw <= RUN_GAP)
                        .and_then(|(_, rp)| {
                            pos.iter()
                                .copied()
                                .find(|&x| (x as usize) > rp && (x as usize) - rp <= RUN_JUMP)
                        })
                } else {
                    None
                };
                let chosen = nxt.unwrap_or(pos[0]);
                self.run = Some((i, chosen as usize));
                self.qpos.push_back((i, chosen));
            }
        }
        let last_new = *self.qnew.last().unwrap();
        let last_rep = *self.qrep.last().unwrap();
        let last_3 = *self.q3.last().unwrap();
        self.qnew.push(last_new + u32::from(kind == 1));
        self.qrep.push(last_rep + u32::from(kind >= 2));
        self.q3.push(last_3 + u32::from(kind == 3));
    }

    fn word(&mut self, w: &str) {
        if self.fast_only {
            self.raw.n += 1;
            return;
        }
        let (raw, fold, digit) = word_hashes(w);
        if self.version != Version::V2 {
            self.quote(raw);
        }
        let index = &self.index;
        self.raw.push(raw, |h| index.raw.contains_key(&h));
        let fold = if digit { fold } else { raw };
        self.fold.push(fold, |h| index.fold.contains(&h) || index.raw.contains_key(&h));
    }

    /// Feeds raw token bytes; a character split across tokens waits for its last byte.
    pub(crate) fn feed_bytes(&mut self, bytes: &[u8]) -> Option<&Hit> {
        if self.hit.is_some() || bytes.is_empty() {
            return self.hit.as_ref();
        }
        self.utf8.extend_from_slice(bytes);
        let mut text = String::new();
        let mut rest: &[u8] = &self.utf8;
        loop {
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    text.push_str(s);
                    rest = &[];
                    break;
                }
                Err(e) => {
                    let (ok, bad) = rest.split_at(e.valid_up_to());
                    text.push_str(std::str::from_utf8(ok).unwrap_or_default());
                    match e.error_len() {
                        Some(len) => {
                            text.push('\u{FFFD}');
                            rest = &bad[len..];
                        }
                        None => {
                            rest = bad;
                            break;
                        }
                    }
                }
            }
        }
        let keep = rest.len();
        let drop = self.utf8.len() - keep;
        self.utf8.drain(..drop);
        self.feed(&text)
    }

    pub(crate) fn feed(&mut self, piece: &str) -> Option<&Hit> {
        if self.hit.is_some() || piece.is_empty() {
            return self.hit.as_ref();
        }
        // Counted first: a `lines` hit inside the piece records the whole piece, as the Python does.
        let count = piece.chars().count();
        self.chars += count;
        for ch in piece.chars() {
            self.raw_tail.push(ch);
            let c = fold_char(ch);
            if c.is_whitespace() {
                self.cnt_digit = false;
                if !self.cnt_space {
                    self.cnt_tail.push(' ');
                    self.cnt_space = true;
                    if ch != '\n' && self.line_len < LINE_CAP {
                        self.line.push(' ');
                        self.line_len += 1;
                    }
                }
            } else if c.is_ascii_digit() {
                self.cnt_space = false;
                if !self.cnt_digit {
                    self.cnt_tail.push('0');
                    self.cnt_digit = true;
                    if self.line_len < LINE_CAP {
                        self.line.push('0');
                        self.line_len += 1;
                    }
                }
            } else {
                self.cnt_space = false;
                self.cnt_digit = false;
                self.cnt_tail.push(c);
                if self.line_len < LINE_CAP {
                    self.line.push(c);
                    self.line_len += 1;
                }
            }
            let mut split = std::mem::take(&mut self.split);
            split.push(c, &mut |w| self.word(w));
            self.split = split;
            if ch == '\n' {
                self.end_line();
            } else if self.version != Version::V2 && self.rawline_len < RAWLINE_CAP {
                self.rawline.push(c);
                self.rawline_len += 1;
            }
        }
        for tail in [&mut self.raw_tail, &mut self.cnt_tail] {
            if tail.len() > 2 * TAIL {
                tail.drain(..tail.len() - TAIL);
            }
        }
        self.since_check += count;
        if self.hit.is_none() && self.since_check >= CHECK_EVERY {
            self.since_check = 0;
            self.check();
        }
        self.hit.as_ref()
    }

    fn fire(&mut self, rule: &'static str, mut detail: String) {
        if let Some((cut, _)) = detail.char_indices().nth(200) {
            detail.truncate(cut);
        }
        self.hit = Some(Hit { rule, detail, chars: self.chars, words: self.words() });
    }

    fn check(&mut self) {
        let tail = |t: &[char]| -> String { t.iter().collect() };
        let raw = &self.raw_tail[self.raw_tail.len().saturating_sub(TAIL)..];
        if let Some(p) = verbatim_loop(raw) {
            let unit = tail(&raw[raw.len() - p..]);
            return self.fire("loop", unit);
        }
        let cnt = &self.cnt_tail[self.cnt_tail.len().saturating_sub(TAIL)..];
        if let Some(p) = count_loop(cnt, COUNT_MIN_SPAN) {
            let unit = tail(&cnt[cnt.len() - p..]);
            return self.fire("count", unit);
        }
        if self.fast_only {
            return;
        }
        if self.version != Version::V2 {
            let cutoff = self.words().saturating_sub(COPY_WORDS);
            while self.qpos.front().is_some_and(|&(w, _)| w < cutoff) {
                self.qpos.pop_front();
            }
        }
        let third_limit = if self.version == Version::V4 { V4_LOOP_THIRD } else { LOOP_THIRD };
        if let Some(novelty) = self.raw.novelty(COPY_WORDS) {
            if novelty <= COPY_NOVELTY {
                if self.version == Version::V2 {
                    self.fire("copy", format!("novelty {novelty:.3} over the last {COPY_WORDS} words"));
                    return;
                }
                let b = self.words();
                let a = b - COPY_WORDS;
                let new = self.qnew[b] - self.qnew[a];
                let req = self.qrep[b] - self.qrep[a];
                let third = self.q3[b] - self.q3[a];
                let tot = (new + req).max(1) as f64;
                let mut ps: Vec<u32> = self.qpos.iter().map(|&(_, p)| p).collect();
                ps.sort_unstable();
                let mut best = usize::from(!ps.is_empty());
                let mut cur = best;
                for w in ps.windows(2) {
                    if w[1] - w[0] <= COPY_MERGE as u32 {
                        cur += 1;
                    } else {
                        cur = 1;
                    }
                    best = best.max(cur);
                }
                let conc = best as f64 / ps.len().max(1) as f64;
                let what = format!(
                    "novelty {novelty:.3} over the last {COPY_WORDS} words; quotes {new} new / {req} again ({third} third-pass), {conc:.2} in one prompt region"
                );
                if new as f64 >= COPY_NEW * tot && conc >= COPY_CONC {
                    return self.fire("copy", format!("document dump: {what}"));
                }
                if third as f64 >= third_limit * tot {
                    return self.fire("copy", format!("copying again: {what}"));
                }
            }
        }
        if self.version == Version::V4 {
            if let Some(novelty) = self.raw.novelty(REQUOTE_WORDS) {
                if novelty <= REQUOTE_NOVELTY {
                    let b = self.words();
                    let a = b - REQUOTE_WORDS;
                    let new = self.qnew[b] - self.qnew[a];
                    let req = self.qrep[b] - self.qrep[a];
                    let third = self.q3[b] - self.q3[a];
                    let tot = new + req;
                    if third as usize >= REQUOTE_MIN
                        && tot as usize >= REQUOTE_QUOTES_MIN
                        && (third as f64) >= REQUOTE_THIRD * (tot as f64)
                    {
                        return self.fire(
                            "requote",
                            format!(
                                "novelty {novelty:.3} over the last {REQUOTE_WORDS} words; quotes {new} new / {req} again ({third} third-pass)"
                            ),
                        );
                    }
                }
            }
        }
    }

    fn end_line(&mut self) {
        let text = self.line.trim_matches(' ').to_owned();
        self.line.clear();
        self.line_len = 0;
        if self.version != Version::V2 {
            let head = std::mem::take(&mut self.rawline);
            self.rawline_len = 0;
            if self.hit.is_none() {
                self.check_ordinal(&head);
            }
        }
        if self.fast_only {
            self.line_word0 = self.words();
            return;
        }
        let (a, b) = (self.line_word0, self.words());
        self.line_word0 = b;
        let len = text.chars().count();
        if b > a && len >= 4 {
            let prefix = text.chars().take(PREFIX).collect();
            let suffix = text.chars().skip(len.saturating_sub(SUFFIX)).collect();
            let (hash, _, _) = word_hashes(&text);
            self.lines.push_back(Line { prefix, suffix, first: a, end: b, hash });
        }
        while self.lines.front().is_some_and(|l| l.first + LINES_WORDS < self.words()) {
            self.lines.pop_front();
        }
        if self.hit.is_none() && b > a {
            self.check_lines();
        }
    }

    /// v3: a consecutively numbered list running past the prompt's units (turns, chapters, rows).
    fn check_ordinal(&mut self, head: &str) {
        let Some(v) = match_ord(head) else { return };
        if let Some(prev) = self.ord_prev {
            if v > prev && v - prev <= 2 {
                self.ord_streak += 1;
            } else if v != prev {
                self.ord_streak = 0;
            }
        }
        self.ord_prev = Some(v);
        if self.fast_only {
            if self.ord_streak >= ORD_STREAK && (v as f64) > ORD_MIN {
                self.ord_tripped = true;
            }
            return;
        }
        let limit = ORD_MIN.max(ORD_FACTOR * (self.index.units as f64) + ORD_SLACK);
        if self.ord_streak >= ORD_STREAK && (v as f64) > limit {
            let preview: String = head.trim().chars().take(40).collect();
            self.fire(
                "ordinal",
                format!(
                    "line numbered {v} after {} numbered lines; the prompt holds {} units (limit {limit:.0}): {preview:?}",
                    self.ord_streak, self.index.units
                ),
            );
        }
    }

    /// Fractions are weighted by words, so a few long paragraphs between list lines count for their length.
    fn check_lines(&mut self) {
        let lines = &self.lines;
        let n = lines.len();
        let Some(first) = lines.front() else { return };
        if n < LINES_MIN || ((self.words() - first.first) as f64) < LINES_WORDS as f64 * 0.9 {
            return;
        }
        let cov = &self.fold.cov;
        let total: usize = lines.iter().map(|l| l.end - l.first).sum();
        let copied: usize = lines
            .iter()
            .filter(|l| {
                let covered = cov[l.first..l.end].iter().filter(|&&c| c != 0).count();
                covered as f64 >= LINES_COVERED * (l.end - l.first) as f64
            })
            .map(|l| l.end - l.first)
            .sum();
        if (copied as f64) < LINES_COPIED * total as f64 {
            return;
        }
        let span = &cov[first.first..lines.back().map_or(first.end, |l| l.end)];
        let self_only = span.iter().filter(|&&c| c == 2).count() as f64 / span.len().max(1) as f64;
        if self_only < LINES_SELF {
            return;
        }
        // A template is a prefix or suffix shared by >= LINES_SHARE *different* lines: a block of lines repeated
        // verbatim (a poem drafted three times) is not a template.
        let mut pre: FxHashMap<&str, FxHashSet<u64>> = FxHashMap::default();
        let mut suf: FxHashMap<&str, FxHashSet<u64>> = FxHashMap::default();
        for l in lines {
            pre.entry(&l.prefix).or_default().insert(l.hash);
            suf.entry(&l.suffix).or_default().insert(l.hash);
        }
        let templated: usize = lines
            .iter()
            .filter(|l| pre[l.prefix.as_str()].len() >= LINES_SHARE || suf[l.suffix.as_str()].len() >= LINES_SHARE)
            .map(|l| l.end - l.first)
            .sum();
        if (templated as f64) < LINES_TEMPLATE * total as f64 {
            return;
        }
        let quotes = if self.version != Version::V2 {
            let a = first.first;
            let b = self.words();
            let new = self.qnew[b] - self.qnew[a];
            let req = self.qrep[b] - self.qrep[a];
            let third = self.q3[b] - self.q3[a];
            let total_q = new + req;
            let third_limit = if self.version == Version::V4 { V4_LOOP_THIRD } else { LOOP_THIRD };
            if (total_q as usize) >= LINES_QUOTES_MIN && (third as f64) < third_limit * (total_q as f64) {
                return;
            }
            format!("; quotes {new} new / {req} again ({third} third-pass)")
        } else {
            String::new()
        };
        let top = |m: &FxHashMap<&str, FxHashSet<u64>>| {
            m.iter().max_by_key(|(k, v)| (v.len(), std::cmp::Reverse(*k))).map(|(k, v)| (k.to_string(), v.len()))
        };
        let (tp, np) = top(&pre).unwrap_or_default();
        let (ts, ns) = top(&suf).unwrap_or_default();
        let detail = format!(
            "{n} lines: {:.2} copied, {self_only:.2} self only, {:.2} templated{quotes}; e.g. prefix {tp:?} x{np}, suffix {ts:?} x{ns}",
            copied as f64 / total as f64,
            templated as f64 / total as f64,
        );
        self.fire("lines", detail);
    }
}

const LAZY_INDEX_WORDS: usize = 400;

pub(crate) struct IndexTiming {
    pub units: usize,
    pub index_ms: f64,
}

enum LazyState {
    Warmup {
        version: Version,
        fast: Box<Detector>,
        buf: Vec<u8>,
        lens: Vec<usize>,
    },
    Full(Box<Detector>),
}

/// Defers `PromptIndex` construction until generation reaches `LAZY_INDEX_WORDS` or an ordinal
/// streak exceeds `ORD_MIN`. Short turns pay zero prompt-indexing CPU/RAM while `loop` and `count`
/// still run from token zero and all hits match eager `Detector` identically.
pub(crate) struct LazyDetector {
    state: LazyState,
    saw_thinking: bool,
    reset_for_text: bool,
}

impl LazyDetector {
    pub(crate) fn new(version: Version) -> Self {
        Self {
            state: LazyState::Warmup {
                version,
                fast: Box::new(Detector::new_fast(version)),
                buf: Vec::new(),
                lens: Vec::new(),
            },
            saw_thinking: false,
            reset_for_text: false,
        }
    }

    /// Resets output tracking once when transitioning from `<|content_thinking|>` into visible
    /// `<|content_text|>` (keeping any already-built `PromptIndex`), so quoting a passage twice in
    /// thinking and once in the visible answer never falsely trips third-pass rules mid-answer.
    pub(crate) fn on_section(&mut self, in_thinking: bool) {
        if in_thinking {
            self.saw_thinking = true;
        } else if self.saw_thinking && !self.reset_for_text {
            self.reset_for_text = true;
            match &mut self.state {
                LazyState::Warmup { fast, buf, lens, .. } => {
                    fast.reset_output();
                    buf.clear();
                    lens.clear();
                }
                LazyState::Full(det) => det.reset_output(),
            }
        }
    }

    pub(crate) fn feed_bytes(
        &mut self,
        bytes: &[u8],
        build_index: impl FnOnce() -> PromptIndex,
    ) -> (Option<&Hit>, Option<IndexTiming>) {
        if bytes.is_empty() {
            return (self.hit(), None);
        }
        let mut timing = None;
        let (hit, upgrade) = match &mut self.state {
            LazyState::Full(det) => (det.feed_bytes(bytes).is_some(), false),
            LazyState::Warmup { fast, buf, lens, .. } => {
                buf.extend_from_slice(bytes);
                lens.push(bytes.len());
                if fast.feed_bytes(bytes).is_some() {
                    (true, false)
                } else {
                    (false, fast.words() >= LAZY_INDEX_WORDS || fast.ordinal_needs_units())
                }
            }
        };
        if !hit && upgrade {
            let dummy = LazyState::Full(Box::new(Detector::new_fast(Version::V2)));
            let LazyState::Warmup { version, buf, lens, .. } = std::mem::replace(&mut self.state, dummy) else {
                unreachable!();
            };
            let started = std::time::Instant::now();
            let index = build_index();
            let units = index.units();
            let index_ms = started.elapsed().as_secs_f64() * 1e3;
            let mut full = Box::new(Detector::new(index, version));
            let mut off = 0;
            for len in lens {
                let end = off + len;
                if full.feed_bytes(&buf[off..end]).is_some() {
                    break;
                }
                off = end;
            }
            self.state = LazyState::Full(full);
            timing = Some(IndexTiming { units, index_ms });
        }
        (self.hit(), timing)
    }

    fn hit(&self) -> Option<&Hit> {
        match &self.state {
            LazyState::Warmup { fast, .. } => fast.hit.as_ref(),
            LazyState::Full(det) => det.hit.as_ref(),
        }
    }
}

pub(crate) const FORCING_CUE: &str =
    "\n\nI have spent enough time thinking and must stop here to give my final answer directly.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProtocolTokens {
    pub end_message: u32,
    pub model: u32,
    pub text: u32,
    pub thinking: u32,
    pub eos: u32,
    /// `<|content_invoke_tool_json|>`: opens a tool call's JSON (used by `--tool-recovery`).
    pub invoke: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ForcedPlan {
    pub next_pending: Option<u32>,
    pub new_max: usize,
    pub budget: usize,
}

/// Shared state machine for `--answer-forcing` in both concurrent and serial serve loops.
/// Transitions cleanly out of `<|content_thinking|>` via `<|end_message|><|message_model|>`
/// followed by `<|content_text|>` (no tools) or a one-step ban on `<|content_thinking|>` (tools).
pub(crate) struct AnswerForcer {
    enabled: bool,
    budget: usize,
    has_tools: bool,
    cue_tokens: Vec<u32>,
    forced: bool,
    queue: VecDeque<u32>,
    ban_thinking_pending: bool,
    think_cap: Option<usize>,
    protocol: ProtocolTokens,
    tool_recovery: bool,
    call_opened: bool,
}

impl AnswerForcer {
    pub(crate) fn new(
        enabled: bool,
        budget: usize,
        has_tools: bool,
        max_tokens: usize,
        cue_tokens: Vec<u32>,
        protocol: ProtocolTokens,
    ) -> Self {
        let transition_len = cue_tokens.len() + if has_tools { 2 } else { 3 };
        let think_cap = enabled
            .then(|| max_tokens.checked_sub(budget + transition_len).filter(|&c| c > 0))
            .flatten();
        Self {
            enabled,
            budget,
            has_tools,
            cue_tokens,
            forced: false,
            queue: VecDeque::new(),
            ban_thinking_pending: false,
            think_cap,
            protocol,
            tool_recovery: false,
            call_opened: false,
        }
    }

    /// `--tool-recovery`: with tools declared, a runaway stop in the visible text opens a tool
    /// call (`open_call`) instead of ending the reply, also in the answer that forcing started
    /// (`keeps_detector`). Works without `--answer-forcing`.
    pub(crate) fn with_tool_recovery(mut self, on: bool) -> Self {
        self.tool_recovery = on;
        self
    }

    pub(crate) fn can_open_call(&self, section_is_text: bool, has_calls: bool) -> bool {
        self.tool_recovery && self.has_tools && !self.call_opened && section_is_text && !has_calls
    }

    /// After forcing out of thinking: watch the answer with a fresh detector, so a loop in it
    /// can still open a call. Otherwise the detector stops for the rest of the turn.
    pub(crate) fn keeps_detector(&self) -> bool {
        self.tool_recovery && self.has_tools && !self.call_opened
    }

    /// Closes the text and opens a tool call: `<|end_message|><|message_model|><|content_invoke_tool_json|>`,
    /// so the model's next tokens are a call's JSON. An agent ends its run on a reply without a
    /// call, and treats a `max_tokens` reply as an overflow (Pi compacts, retries once, then stops).
    /// The call gets the answer budget. `None` when the model is ending the turn anyway or there
    /// is no room; the caller then ends the reply as before.
    pub(crate) fn open_call(
        &mut self,
        gen_tokens: usize,
        pos: usize,
        pos_limit: usize,
        max_tokens: usize,
        pending: Option<u32>,
    ) -> Option<ForcedPlan> {
        if self.call_opened || pending == Some(self.protocol.eos) {
            return None;
        }
        let p = self.protocol;
        // The model already ends the text or opens the call itself: keep its token.
        let keep = pending == Some(p.end_message) || pending == Some(p.invoke);
        let queue: &[u32] = if pending == Some(p.invoke) {
            &[]
        } else if pending == Some(p.end_message) {
            &[p.model, p.invoke]
        } else {
            &[p.end_message, p.model, p.invoke]
        };
        let total_transition = queue.len() + usize::from(keep);
        if pos + total_transition >= pos_limit || gen_tokens + total_transition >= max_tokens {
            return None;
        }
        self.queue.extend(queue.iter().copied());
        self.forced = true;
        self.call_opened = true;
        self.ban_thinking_pending = false;
        let next_pending = if keep { None } else { self.queue.pop_front() };
        let new_max = (gen_tokens + total_transition + self.budget).min(max_tokens);
        let budget = new_max.saturating_sub(gen_tokens + total_transition);
        Some(ForcedPlan { next_pending, new_max, budget })
    }

    pub(crate) fn can_trigger(&self, section_is_thinking: bool, has_calls: bool) -> bool {
        self.enabled && !self.forced && section_is_thinking && !has_calls
    }

    pub(crate) fn should_cap(
        &self,
        gen_tokens: usize,
        section_is_thinking: bool,
        has_calls: bool,
        pending: Option<u32>,
    ) -> bool {
        self.can_trigger(section_is_thinking, has_calls)
            && pending != Some(self.protocol.eos)
            && pending != Some(self.protocol.text)
            && self.think_cap.is_some_and(|cap| gen_tokens >= cap)
    }

    pub(crate) fn trigger(
        &mut self,
        gen_tokens: usize,
        pos: usize,
        pos_limit: usize,
        max_tokens: usize,
        pending: Option<u32>,
    ) -> Option<ForcedPlan> {
        if self.forced || pending == Some(self.protocol.eos) {
            return None;
        }
        if pending == Some(self.protocol.text) {
            if pos + 1 >= pos_limit || gen_tokens + 1 >= max_tokens {
                return None;
            }
            self.forced = true;
            let new_max = (gen_tokens + 1 + self.budget).min(max_tokens);
            let budget = new_max.saturating_sub(gen_tokens + 1);
            return Some(ForcedPlan { next_pending: None, new_max, budget });
        }
        if self.cue_tokens.is_empty() && pending == Some(self.protocol.end_message) {
            self.queue.push_back(self.protocol.model);
            if !self.has_tools {
                self.queue.push_back(self.protocol.text);
            }
            let total_transition = 1 + self.queue.len();
            if pos + total_transition >= pos_limit || gen_tokens + total_transition >= max_tokens {
                self.queue.clear();
                return None;
            }
            self.forced = true;
            self.ban_thinking_pending = self.has_tools;
            let new_max = (gen_tokens + total_transition + self.budget).min(max_tokens);
            let budget = new_max.saturating_sub(gen_tokens + total_transition);
            return Some(ForcedPlan { next_pending: None, new_max, budget });
        }
        self.queue.extend(self.cue_tokens.iter().copied());
        self.queue.push_back(self.protocol.end_message);
        self.queue.push_back(self.protocol.model);
        if !self.has_tools {
            self.queue.push_back(self.protocol.text);
        }
        let total_transition = self.queue.len();
        if pos + total_transition >= pos_limit || gen_tokens + total_transition >= max_tokens {
            self.queue.clear();
            return None;
        }
        self.forced = true;
        self.ban_thinking_pending = self.has_tools;
        let next_pending = self.queue.pop_front();
        let new_max = (gen_tokens + total_transition + self.budget).min(max_tokens);
        let budget = new_max.saturating_sub(gen_tokens + total_transition);
        Some(ForcedPlan { next_pending, new_max, budget })
    }

    pub(crate) fn pop_pending(&mut self) -> Option<u32> {
        self.queue.pop_front()
    }

    pub(crate) fn take_next_ban(&mut self) -> Option<u32> {
        if self.queue.is_empty() && self.ban_thinking_pending {
            self.ban_thinking_pending = false;
            Some(self.protocol.thinking)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_v(version: Version, prompt: &str, user_turns: usize, out: &str, piece: usize) -> Option<Hit> {
        let mut d = Detector::new(PromptIndex::new(prompt, user_turns), version);
        let chars: Vec<char> = out.chars().collect();
        for chunk in chars.chunks(piece) {
            let s: String = chunk.iter().collect();
            if let Some(hit) = d.feed(&s) {
                return Some(hit.clone());
            }
        }
        None
    }

    fn run(prompt: &str, out: &str, piece: usize) -> Option<Hit> {
        run_v(Version::V2, prompt, 0, out, piece)
    }

    #[test]
    fn stopwords_are_sorted() {
        assert!(STOPWORDS.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn folds_quotes_width_and_case() {
        assert_eq!(fold_char('\u{201C}'), '"');
        assert_eq!(fold_char('\u{2014}'), '-');
        assert_eq!(fold_char('\u{FF21}'), 'a');
        assert_eq!(fold_char('\u{0130}'), '\u{0130}');
        assert_eq!(fold_char('Ä'), 'ä');
        assert_eq!(unescape(r"café 中"), "café 中");
    }

    #[test]
    fn verbatim_loop_fires() {
        let hit = run("", &"I will check again. ".repeat(40), 16).unwrap();
        assert_eq!(hit.rule, "loop");
    }

    #[test]
    fn counting_fires_only_past_the_span() {
        let text: String = (1000..3000).map(|i| format!("Chapter {i} The Game. ")).collect();
        let hit = run("", &text, 16).unwrap();
        assert_eq!(hit.rule, "count");
        assert!(hit.chars >= COUNT_MIN_SPAN);
        let short: String = (1..60).map(|i| format!("Chapter {i} The Game. ")).collect();
        assert_eq!(run("", &short, 16), None);
    }

    /// Pseudo-random prose: words of 2-4 syllables, sentences of 8-19 words, a paragraph break now and then.
    fn prose(seed: u64, words: usize) -> String {
        const SYL: &[&str] = &["ka", "lo", "mi", "ter", "zu", "an", "pre", "vo", "shi", "ral", "den", "qu", "or", "bel", "tis", "ny"];
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut out = String::new();
        let mut left = 0;
        for _ in 0..words {
            if left == 0 {
                out.push_str(if next() % 5 == 0 { ".\n" } else { ". " });
                left = 8 + next() % 12;
            }
            left -= 1;
            for _ in 0..2 + next() % 3 {
                out.push_str(SYL[(next() % SYL.len() as u64) as usize]);
            }
            out.push(' ');
        }
        out
    }

    #[test]
    fn copying_the_prompt_fires_and_new_text_does_not() {
        let doc = prose(1, 8_000);
        let hit = run(&doc, &doc[..doc.len() / 2], 16).unwrap();
        assert_eq!(hit.rule, "copy");
        assert!(hit.words >= COPY_WORDS && hit.words < COPY_WORDS + 50, "{hit:?}");
        assert_eq!(run(&doc, &prose(2, 6_000), 16), None);
    }

    #[test]
    fn templated_copied_lines_fire() {
        let topics: Vec<String> = (0..300).map(|i| prose(100 + i, 6).trim_start_matches(". ").to_owned()).collect();
        let prompt: String = topics.iter().map(|t| format!("User: write a poem about {t}\nAssistant: here it is.\n")).collect();
        let out: String = topics.iter().enumerate().map(|(i, t)| format!("- Request {i}: write a poem about {t} -> poem.\n")).collect();
        let hit = run(&prompt, &out, 16).unwrap();
        assert!(matches!(hit.rule, "lines" | "copy"), "{hit:?}");
    }

    #[test]
    fn split_utf8_waits_for_the_last_byte() {
        let mut d = Detector::new(PromptIndex::default(), Version::V2);
        let bytes = "é中".as_bytes();
        for b in bytes {
            d.feed_bytes(std::slice::from_ref(b));
        }
        assert_eq!(d.chars, 2);
        d.feed_bytes(&[0xff, b'a']);
        assert_eq!(d.chars, 4);
    }

    #[test]
    fn v3_ord_matcher_handles_keywords_prefixes_and_bounds() {
        assert_eq!(match_ord("12. write"), Some(12));
        assert_eq!(match_ord("- 42: hello"), Some(42));
        assert_eq!(match_ord("  **Chapter 100?"), Some(100));
        assert_eq!(match_ord("Row 27: foo"), Some(27));
        assert_eq!(match_ord("  item\t99"), Some(99));
        assert_eq!(match_ord("1234567."), None);
        assert_eq!(match_ord("word 12."), None);
        assert_eq!(match_ord("----- 12."), None);
        assert_eq!(match_ord("no5"), Some(5));
        assert_eq!(match_ord("number 15"), Some(15));
        assert_eq!(match_ord("2026 is a year"), None);
    }

    #[test]
    fn v3_ordinal_fires_past_unit_limit_only_after_streak() {
        let prompt = (1..=10).map(|i| format!("{i}. item\n")).collect::<String>();
        let short_ok: String = (1..=45).map(|i| format!("{i}. write a line\n")).collect();
        assert_eq!(run_v(Version::V3, &prompt, 10, &short_ok, 16), None);
        let runaway: String = (1..=60).map(|i| format!("{i}. write a line\n")).collect();
        let hit = run_v(Version::V3, &prompt, 10, &runaway, 16).unwrap();
        assert_eq!(hit.rule, "ordinal");
    }

    #[test]
    fn v3_lines_allows_first_and_second_pass_and_stops_third_pass() {
        let topics: Vec<String> = (0..180).map(|i| prose(200 + i, 6).trim_start_matches(". ").to_owned()).collect();
        let prompt: String = topics.iter().map(|t| format!("User: write a poem about {t}\nAssistant: ok.\n")).collect();
        let one_pass: String = topics.iter().enumerate().map(|(i, t)| format!("- Request {i}: write a poem about {t} -> poem.\n")).collect();
        assert_eq!(run_v(Version::V3, &prompt, 180, &one_pass, 16), None);
        let three_passes = format!("{one_pass}{one_pass}{one_pass}");
        let hit = run_v(Version::V3, &prompt, 180, &three_passes, 16).unwrap();
        assert_eq!(hit.rule, "lines");
        assert!(hit.detail.contains("third-pass"), "{hit:?}");
    }

    #[test]
    fn v3_copy_stops_single_region_dump_and_allows_dispersed_quotes() {
        let doc = prose(1, 12_000);
        // Dispersed quotes across far-apart regions (below 0.90 concentration) should not trip v3 copy.
        let chunks: Vec<&str> = doc.split('\n').collect();
        let mut dispersed = String::new();
        for pass in 0..2 {
            let mut idx = pass;
            while idx < chunks.len() && dispersed.len() < 30_000 {
                dispersed.push_str(chunks[idx]);
                dispersed.push('\n');
                idx += 13;
            }
        }
        assert_eq!(run_v(Version::V3, &doc, 0, &dispersed, 16), None);
        // Single-region dump stops in v3.
        let hit = run_v(Version::V3, &doc, 0, &doc[..doc.len() / 2], 16).unwrap();
        assert_eq!(hit.rule, "copy");
        assert!(hit.detail.starts_with("document dump:"), "{hit:?}");
    }

    /// Cross-check against `bench/runaway.py`: `INK_TEST_RUNAWAY_CASES` names a JSON file of
    /// `{"prompt": path, "stream": path, "piece": n, "version"?: "runaway-v2"|"runaway-v3", "user_turns"?: n, "hit": {"rule", "chars", "words"} | null}` cases.
    #[test]
    #[ignore]
    fn matches_python_replay() {
        let path = std::env::var("INK_TEST_RUNAWAY_CASES").expect("INK_TEST_RUNAWAY_CASES");
        let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut bad = Vec::new();
        for case in &cases {
            let prompt = case["prompt"].as_str().map_or(String::new(), |p| std::fs::read_to_string(p).unwrap());
            let stream = std::fs::read_to_string(case["stream"].as_str().unwrap()).unwrap();
            let piece = case["piece"].as_u64().unwrap_or(16) as usize;
            let user_turns = case["user_turns"].as_u64().unwrap_or(0) as usize;
            let version = match case["version"].as_str().unwrap_or("runaway-v2") {
                "v4" | "runaway-v4" => Version::V4,
                "v3" | "runaway-v3" => Version::V3,
                _ => Version::V2,
            };
            let got = run_v(version, &prompt, user_turns, &stream, piece)
                .map(|h| (h.rule.to_owned(), h.chars as u64, h.words as u64));
            let mut lazy = LazyDetector::new(version);
            let mut lazy_hit = None;
            let chars: Vec<char> = stream.chars().collect();
            for chunk in chars.chunks(piece) {
                let s: String = chunk.iter().collect();
                let (h, _) = lazy.feed_bytes(s.as_bytes(), || PromptIndex::new(&prompt, user_turns));
                if let Some(h) = h {
                    lazy_hit = Some((h.rule.to_owned(), h.chars as u64, h.words as u64));
                    break;
                }
            }
            if lazy_hit != got {
                bad.push(format!("{}: lazy {lazy_hit:?} eager {got:?}", case["name"]));
            }
            let want = case["hit"].as_object().map(|h| {
                (h["rule"].as_str().unwrap().to_owned(), h["chars"].as_u64().unwrap(), h["words"].as_u64().unwrap())
            });
            if got != want {
                bad.push(format!("{}: rust {got:?} python {want:?}", case["name"]));
            }
        }
        eprintln!("{} cases, {} differ", cases.len(), bad.len());
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn lazy_detector_matches_eager_for_short_and_long_hits() {
        // Short loop hit before 400 words must never call build_index.
        let mut lazy = LazyDetector::new(Version::V3);
        let loop_text = "I will check again. ".repeat(40);
        let mut built = 0usize;
        let mut got = None;
        for chunk in loop_text.as_bytes().chunks(7) {
            let (hit, timing) = lazy.feed_bytes(chunk, || {
                built += 1;
                PromptIndex::default()
            });
            assert!(timing.is_none());
            if let Some(h) = hit {
                got = Some(h.clone());
                break;
            }
        }
        assert_eq!(built, 0);
        assert_eq!(got.unwrap().rule, "loop");

        // Early ordinal hit before 400 words triggers lazy index exactly once and matches eager.
        let prompt = (1..=10).map(|i| format!("{i}. item\n")).collect::<String>();
        let ord_text: String = (1..=60).map(|i| format!("{i}. write a line\n")).collect();
        let eager = run_v(Version::V3, &prompt, 10, &ord_text, 5).unwrap();
        let mut lazy = LazyDetector::new(Version::V3);
        let mut built = 0usize;
        let mut lazy_hit = None;
        for chunk in ord_text.as_bytes().chunks(5) {
            let (hit, _) = lazy.feed_bytes(chunk, || {
                built += 1;
                PromptIndex::new(&prompt, 10)
            });
            if let Some(h) = hit {
                lazy_hit = Some(h.clone());
                break;
            }
        }
        assert_eq!(built, 1);
        let lazy_hit = lazy_hit.unwrap();
        assert_eq!((lazy_hit.rule, lazy_hit.chars, lazy_hit.words), (eager.rule, eager.chars, eager.words));
    }

    #[test]
    fn answer_forcer_state_machine_handles_tools_cues_and_pending_edges() {
        let p = ProtocolTokens { end_message: 10, model: 11, text: 12, thinking: 13, eos: 14, invoke: 15 };

        // Normal no-tools transition: queues [end_message, model, text], pops end_message immediately.
        let mut f = AnswerForcer::new(true, 512, false, 2048, vec![], p);
        assert!(!f.should_cap(1532, true, false, Some(99)));
        assert!(f.should_cap(1533, true, false, Some(99)));
        let plan = f.trigger(1533, 2000, 8192, 2048, Some(99)).unwrap();
        assert_eq!(plan.next_pending, Some(p.end_message));
        assert_eq!(plan.new_max, 2048);
        assert_eq!(plan.budget, 512);
        assert_eq!(f.take_next_ban(), None);
        assert_eq!(f.pop_pending(), Some(p.model));
        assert_eq!(f.take_next_ban(), None);
        assert_eq!(f.pop_pending(), Some(p.text));
        assert_eq!(f.pop_pending(), None);
        assert_eq!(f.take_next_ban(), None);

        // Tool-aware transition with cue: queues [cue1, cue2, end_message, model], bans thinking when model is about to forward.
        let mut f = AnswerForcer::new(true, 512, true, 2048, vec![101, 102], p);
        let plan = f.trigger(1532, 2000, 8192, 2048, Some(99)).unwrap();
        assert_eq!(plan.next_pending, Some(101));
        assert_eq!(plan.new_max, 2048);
        assert_eq!(plan.budget, 512);
        assert_eq!(f.pop_pending(), Some(102));
        assert_eq!(f.pop_pending(), Some(p.end_message));
        assert_eq!(f.pop_pending(), Some(p.model));
        assert_eq!(f.take_next_ban(), Some(p.thinking));
        assert_eq!(f.take_next_ban(), None);

        // Pending == end_message with no cue preserves pending end_message and pops model next.
        let mut f = AnswerForcer::new(true, 512, true, 2048, vec![], p);
        let plan = f.trigger(1534, 2000, 8192, 2048, Some(p.end_message)).unwrap();
        assert_eq!(plan.next_pending, None);
        assert_eq!(f.take_next_ban(), None);
        assert_eq!(f.pop_pending(), Some(p.model));
        assert_eq!(f.take_next_ban(), Some(p.thinking));

        // Pending == eos or text, or no room, or prior tool call.
        let mut f = AnswerForcer::new(true, 512, false, 2048, vec![], p);
        assert!(!f.can_trigger(true, true));
        assert_eq!(f.trigger(100, 200, 8192, 2048, Some(p.eos)), None);
        assert_eq!(f.trigger(2045, 200, 8192, 2048, Some(99)), None);
        assert_eq!(f.trigger(100, 8190, 8192, 2048, Some(99)), None);
        let plan = f.trigger(100, 200, 8192, 2048, Some(p.text)).unwrap();
        assert_eq!(plan.next_pending, None);
        assert_eq!(plan.new_max, 613);
        assert_eq!(plan.budget, 512);
    }

    #[test]
    fn tool_recovery_opens_a_call_after_a_stop_in_text() {
        let p = ProtocolTokens { end_message: 10, model: 11, text: 12, thinking: 13, eos: 14, invoke: 15 };

        // Off, no tools, in thinking or after a call: no call is opened.
        let f = AnswerForcer::new(true, 512, true, 32768, vec![], p);
        assert!(!f.can_open_call(true, false));
        let f = AnswerForcer::new(true, 512, false, 32768, vec![], p).with_tool_recovery(true);
        assert!(!f.can_open_call(true, false));
        let f = AnswerForcer::new(true, 512, true, 32768, vec![], p).with_tool_recovery(true);
        assert!(f.can_open_call(true, false));
        assert!(!f.can_open_call(false, false));
        assert!(!f.can_open_call(true, true));

        // Mid-text: [end_message, model, invoke], no thinking ban, the answer budget after the transition.
        let mut f = AnswerForcer::new(false, 8192, true, 32768, vec![], p).with_tool_recovery(true);
        assert!(f.can_open_call(true, false));
        let plan = f.open_call(5000, 60_000, 1 << 20, 32768, Some(99)).unwrap();
        assert_eq!(plan.next_pending, Some(p.end_message));
        assert_eq!(plan.new_max, 5000 + 3 + 8192);
        assert_eq!(plan.budget, 8192);
        assert_eq!(f.take_next_ban(), None);
        assert_eq!(f.pop_pending(), Some(p.model));
        assert_eq!(f.pop_pending(), Some(p.invoke));
        assert_eq!(f.pop_pending(), None);
        assert_eq!(f.take_next_ban(), None);
        assert!(!f.can_open_call(true, false));
        assert!(!f.keeps_detector());
        assert_eq!(f.open_call(6000, 60_000, 1 << 20, 32768, Some(99)), None);

        // Forced out of thinking first: the answer is still watched, and a loop in it opens a call.
        let mut f = AnswerForcer::new(true, 1024, true, 32768, vec![], p).with_tool_recovery(true);
        assert!(f.trigger(9000, 60_000, 1 << 20, 32768, Some(99)).is_some());
        assert!(f.keeps_detector());
        assert!(f.can_open_call(true, false));
        assert!(!f.can_trigger(true, false));
        assert_eq!(f.pop_pending(), Some(p.model));
        assert_eq!(f.take_next_ban(), Some(p.thinking));
        let plan = f.open_call(9500, 60_000, 1 << 20, 32768, Some(99)).unwrap();
        assert_eq!((plan.next_pending, plan.budget), (Some(p.end_message), 1024));
        assert!(!f.keeps_detector());
        // Without recovery the detector stops after forcing, as before.
        let mut f = AnswerForcer::new(true, 1024, true, 32768, vec![], p);
        assert!(f.trigger(9000, 60_000, 1 << 20, 32768, Some(99)).is_some());
        assert!(!f.keeps_detector());

        // The model is ending the text itself: keep its end_message, then [model, invoke].
        let mut f = AnswerForcer::new(true, 512, true, 32768, vec![], p).with_tool_recovery(true);
        let plan = f.open_call(5000, 60_000, 1 << 20, 32768, Some(p.end_message)).unwrap();
        assert_eq!(plan.next_pending, None);
        assert_eq!((plan.new_max, plan.budget), (5000 + 3 + 512, 512));
        assert_eq!(f.pop_pending(), Some(p.model));
        assert_eq!(f.pop_pending(), Some(p.invoke));
        assert_eq!(f.pop_pending(), None);

        // It is opening a call already: nothing to inject, only the budget.
        let mut f = AnswerForcer::new(true, 512, true, 32768, vec![], p).with_tool_recovery(true);
        let plan = f.open_call(5000, 60_000, 1 << 20, 32768, Some(p.invoke)).unwrap();
        assert_eq!((plan.next_pending, plan.new_max), (None, 5000 + 1 + 512));
        assert_eq!(f.pop_pending(), None);

        // Ending the turn anyway, or no room: the caller ends the reply as before.
        let mut f = AnswerForcer::new(true, 512, true, 32768, vec![], p).with_tool_recovery(true);
        assert_eq!(f.open_call(5000, 60_000, 1 << 20, 32768, Some(p.eos)), None);
        assert_eq!(f.open_call(32766, 60_000, 1 << 20, 32768, Some(99)), None);
        assert_eq!(f.open_call(5000, 60_000, 60_002, 32768, Some(99)), None);
        // Near max_tokens the budget shrinks to what is left.
        let plan = f.open_call(32500, 60_000, 1 << 20, 32768, Some(99)).unwrap();
        assert_eq!((plan.new_max, plan.budget), (32768, 265));
    }

    #[test]
    fn v4_requote_fires_on_varied_third_pass_copies() {
        let doc = prose(11, 2_000);
        let chunk = &doc[..doc.len() / 2];
        // Repeating a passage with slightly varied glue text (keeps novelty around ~0.07, avoiding v3's 0.06 copy cutoff).
        let mut varied = String::new();
        for pass in 0..5 {
            varied.push_str(&format!("Re-reading attempt {pass} carefully now. "));
            varied.push_str(chunk);
            varied.push('\n');
        }
        let hit = run_v(Version::V4, &doc, 0, &varied, 16).unwrap();
        assert_eq!(hit.rule, "requote", "{hit:?}");
    }

    #[test]
    fn reset_output_on_thinking_to_text_preserves_legitimate_visible_quote() {
        let doc = prose(23, 2_500);
        let essay = &doc[..doc.len() / 2]; // ~1,250 content words (< COPY_WORDS = 2,000 per single pass)
        let novel_reasoning = prose(91, 220); // keeps 2,000-word thinking novelty > 0.06 across 2 passes
        let thinking = format!("{novel_reasoning}\n{essay}\n{novel_reasoning}\n{essay}\n");

        // Without section reset, quoting the essay once more in visible text hits 3rd-pass requote.
        let mut no_reset = LazyDetector::new(Version::V4);
        let mut build_calls = 0usize;
        for chunk in thinking.as_bytes().chunks(32) {
            no_reset.on_section(true);
            let (hit, _) = no_reset.feed_bytes(chunk, || {
                build_calls += 1;
                PromptIndex::new(&doc, 0)
            });
            assert!(hit.is_none(), "unexpected thinking hit: {hit:?}");
        }
        assert_eq!(build_calls, 1);
        let mut tripped_without_reset = false;
        for chunk in essay.as_bytes().chunks(32) {
            let (hit, _) = no_reset.feed_bytes(chunk, || PromptIndex::new(&doc, 0));
            if hit.is_some() {
                tripped_without_reset = true;
                break;
            }
        }
        assert!(tripped_without_reset, "expected requote without thinking->text reset");

        // With on_section(false) on the transition to visible text, PromptIndex is reused (0 extra builds)
        // and the visible quote completes cleanly without a false stop.
        let mut with_reset = LazyDetector::new(Version::V4);
        let mut build_calls = 0usize;
        for chunk in thinking.as_bytes().chunks(32) {
            with_reset.on_section(true);
            let (hit, _) = with_reset.feed_bytes(chunk, || {
                build_calls += 1;
                PromptIndex::new(&doc, 0)
            });
            assert!(hit.is_none());
        }
        for chunk in essay.as_bytes().chunks(32) {
            with_reset.on_section(false);
            let (hit, _) = with_reset.feed_bytes(chunk, || {
                build_calls += 1;
                PromptIndex::new(&doc, 0)
            });
            assert!(hit.is_none(), "unexpected false stop in visible text: {hit:?}");
        }
        assert_eq!(build_calls, 1, "PromptIndex must be built at most once across reset");
    }

    #[test]
    #[ignore]
    fn bench_prompt_index_13k_128k() {
        for (label, words) in [("13K", 8_000usize), ("128K", 80_000usize)] {
            let prompt = prose(77, words);
            let t0 = std::time::Instant::now();
            let idx = PromptIndex::new(&prompt, 12);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!("[bench] prompt_index {label} chars={} units={} index_ms={ms:.2}", prompt.len(), idx.units());
        }
        let mut lazy = LazyDetector::new(Version::V4);
        let t0 = std::time::Instant::now();
        let short_reply = prose(99, 150);
        for chunk in short_reply.as_bytes().chunks(4) {
            let (_, timing) = lazy.feed_bytes(chunk, || panic!("lazy should not index short reply"));
            assert!(timing.is_none());
        }
        let lazy_us = t0.elapsed().as_secs_f64() * 1e6;
        eprintln!("[bench] lazy_detector 150_words (~250 tok) total_us={lazy_us:.1}");
    }
}

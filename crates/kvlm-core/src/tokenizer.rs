//! Tokenizers read from GGUF metadata: byte-level BPE, and SentencePiece as Gemma and the older
//! Llama and Mistral models use it.

use crate::chat::{ChatFormat, Thinks};
use crate::gguf::{Gguf, Value};
use anyhow::{Context, Result, bail, ensure};
use fancy_regex::Regex;
use std::{cmp::Reverse, collections::{BinaryHeap, HashMap}};

/// How a BPE tokenizer cuts text into words before it merges bytes.
const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*((?=[\p{L}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))+((?=[\p{L}])([^A-Z]))*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const O200K: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*((?=[\p{L}])([^A-Z]))+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))+((?=[\p{L}])([^A-Z]))*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pattern for a `tokenizer.ggml.pre`, and whether a word that is a token as a whole skips
/// the merges (`ignore_merges` in Hugging Face terms).
fn word_pattern(pre: &str) -> Option<(&'static str, bool)> {
    Some(match pre {
        "lfm2" | "llama3" | "llama-v3" | "llama-bpe" => (LLAMA3, true),
        "tekken" => (TEKKEN, true),
        "inkling2" => (O200K, true),
        "qwen2" | "deepseek-r1-qwen" => (QWEN2, false),
        "qwen35" => (QWEN35, false),
        _ => return None,
    })
}

/// How words become tokens.
enum Method {
    /// Merge neighbours in the order of a list of pairs.
    Bpe {
        split: Regex,
        /// `(left, right) -> (rank, merged)`.
        merges: HashMap<(u32, u32), (u32, u32)>,
        byte_token: [u32; 256],
    },
    /// Merge neighbours into the token with the highest score. Text is not cut into words.
    Spm {
        scores: Vec<f32>,
        byte_token: [u32; 256],
        /// Text starts with an extra space.
        space_first: bool,
    },
}

pub struct Tokenizer {
    /// Raw bytes of each token.
    pieces: Vec<Vec<u8>>,
    /// Control and user-defined tokens, longest first, matched before BPE runs.
    special: Vec<(String, u32)>,
    is_control: Vec<bool>,
    method: Method,
    /// Ordinary tokens by their bytes. For BPE only where whole words skip the merges: some of
    /// those tokens have no merge path at all.
    whole: HashMap<Vec<u8>, u32>,
    /// Starts every text, if the model wants one.
    pub bos: Option<u32>,
    /// Tokens that end a reply.
    ends: Vec<u32>,
    /// How this model marks the turns of a conversation, if KVLM knows it.
    pub format: Option<ChatFormat>,
}

/// GPT-2's printable stand-in for each byte.
fn byte_chars() -> [char; 256] {
    let mut next = 256u32;
    std::array::from_fn(|b| {
        let b = b as u32;
        let printable = matches!(b, 33..=126 | 161..=172 | 174..=255);
        char::from_u32(if printable { b } else { next += 1; next - 1 }).unwrap()
    })
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let strings = |k: &str| -> Result<Vec<&str>> {
            let a = g.get(k)?.as_array().with_context(|| format!("{k} is not a list"))?;
            Ok(a.iter().map(|v| v.as_str().unwrap_or_default()).collect())
        };
        let text = |k: &str| g.meta.get(k).and_then(Value::as_str).unwrap_or_default();
        let arch = text("general.architecture");
        let spm = match text("tokenizer.ggml.model") {
            "gpt2" => false,
            "llama" => true,
            other => bail!("KVLM cannot read tokenizers of type '{other}' yet"),
        };
        let tokens = strings("tokenizer.ggml.tokens")?;
        let types = g.get("tokenizer.ggml.token_type")?.as_array().context("token_type is not a list")?;
        ensure!(types.len() == tokens.len(), "token type list does not match the vocabulary");

        let chars = byte_chars();
        let to_byte: HashMap<char, u8> = chars.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let ids: HashMap<&str, u32> = tokens.iter().enumerate().map(|(i, &t)| (t, i as u32)).collect();

        let mut pieces = Vec::with_capacity(tokens.len());
        let mut special = Vec::new();
        let mut is_control = vec![false; tokens.len()];
        for (i, &t) in tokens.iter().enumerate() {
            // 3 = control, 4 = user defined, both are literal text rather than byte-encoded.
            let ty = types[i].as_usize().unwrap_or(1);
            if matches!(ty, 3 | 4) {
                is_control[i] = ty == 3;
                special.push((t.to_owned(), i as u32));
                pieces.push(t.as_bytes().to_vec());
            } else if spm {
                // 6 = a single byte, written `<0x0A>`. The low line stands for a space.
                let byte = (ty == 6).then(|| u8::from_str_radix(t.get(3..5)?, 16).ok()).flatten();
                pieces.push(byte.map_or_else(|| t.replace('\u{2581}', " ").into_bytes(), |b| vec![b]));
            } else {
                pieces.push(t.chars().filter_map(|c| to_byte.get(&c).copied()).collect());
            }
        }
        special.retain(|(t, _)| !t.is_empty());
        special.sort_by_key(|(t, _)| Reverse(t.len()));

        let mut whole: HashMap<Vec<u8>, u32> = (pieces.iter().zip(types).enumerate())
            .filter(|(_, (_, ty))| ty.as_usize() == Some(1))
            .map(|(i, (p, _))| (p.clone(), i as u32))
            .collect();
        let mut byte_token = [0; 256];
        for (b, c) in chars.iter().enumerate() {
            let s = if spm { format!("<0x{b:02X}>") } else { c.to_string() };
            byte_token[b] = *ids.get(s.as_str()).with_context(|| format!("vocabulary lacks byte {b}"))?;
        }
        let flag = |k: &str| g.meta.get(&format!("tokenizer.ggml.{k}")).and_then(Value::as_bool);
        let method = if spm {
            let scores = g.get("tokenizer.ggml.scores")?.as_array().context("scores is not a list")?;
            ensure!(scores.len() == tokens.len(), "token score list does not match the vocabulary");
            Method::Spm {
                scores: scores.iter().map(|s| s.as_f32().unwrap_or(f32::MIN)).collect(),
                byte_token,
                space_first: flag("add_space_prefix").unwrap_or(arch != "gemma3"),
            }
        } else {
            let pre = text("tokenizer.ggml.pre");
            let (pattern, skip) = word_pattern(pre).with_context(|| format!("unsupported pre-tokenizer '{pre}'"))?;
            if !skip {
                whole.clear();
            }
            let mut merges = HashMap::new();
            for (rank, m) in strings("tokenizer.ggml.merges")?.into_iter().enumerate() {
                let Some((a, b)) = m.split_once(' ') else { continue };
                if let (Some(&l), Some(&r), Some(&id)) = (ids.get(a), ids.get(b), ids.get(format!("{a}{b}").as_str())) {
                    merges.entry((l, r)).or_insert((rank as u32, id));
                }
            }
            Method::Bpe { split: Regex::new(pattern)?, merges, byte_token }
        };

        let id = |k: &str| g.usize(&format!("tokenizer.ggml.{k}")).ok().map(|id| id as u32);
        // LFM3 files leave the first token to the chat template.
        let bos = id("bos_token_id").filter(|_| arch == "lfm3" || flag("add_bos_token").unwrap_or(true));
        let mut ends: Vec<u32> = ["eos_token_id", "eot_token_id", "eom_token_id"].iter().filter_map(|k| id(k)).collect();
        const ENDS: [&str; 6] =
            ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<end_of_turn>"];
        ends.extend(special.iter().filter(|(t, _)| ENDS.contains(&t.as_str())).map(|s| s.1));
        ensure!(!ends.is_empty(), "the file does not say which token ends a reply");
        let format = ChatFormat::detect(arch, text("tokenizer.chat_template"), |t| special.iter().any(|(s, _)| s == t));
        Ok(Self { pieces, special, is_control, method, whole, bos, ends, format })
    }

    /// Whether the model can reason in `<think>` tags before it answers.
    pub fn thinks(&self) -> Thinks {
        self.format.map_or(Thinks::Never, ChatFormat::thinks)
    }

    /// Whether a reply will start with reasoning if the user would like that or not.
    pub fn reasons(&self, wanted: bool) -> bool {
        match self.thinks() {
            Thinks::Never => false,
            Thinks::OnRequest => wanted,
            Thinks::Always => true,
        }
    }

    /// Whether a token ends the reply.
    pub fn is_end(&self, id: u32) -> bool {
        self.ends.contains(&id)
    }

    pub fn vocab(&self) -> usize {
        self.pieces.len()
    }

    /// Id of a special token such as `<|im_end|>`.
    pub fn special(&self, text: &str) -> Option<u32> {
        self.special.iter().find(|(t, _)| t == text).map(|&(_, id)| id)
    }

    /// Encode text. With `allow_special`, control tokens written in `text` become single ids;
    /// leave it off for user input so that nobody can type a fake turn boundary.
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !allow_special {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut rest = text;
        while !rest.is_empty() {
            // Earliest special token; `special` is longest-first, so ties take the longest.
            let hit = self
                .special
                .iter()
                .filter_map(|(t, id)| rest.find(t.as_str()).map(|p| (p, t.len(), *id)))
                .min_by_key(|&(p, len, _)| (p, Reverse(len)));
            let Some((p, len, id)) = hit else { break };
            self.encode_plain(&rest[..p], &mut out);
            out.push(id);
            rest = &rest[p + len..];
        }
        self.encode_plain(rest, &mut out);
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        match &self.method {
            Method::Bpe { split, merges, byte_token } => {
                let mut done = 0;
                for m in split.find_iter(text).flatten() {
                    self.bpe(&text.as_bytes()[done..m.end()], merges, byte_token, out);
                    done = m.end();
                }
                // Normally empty: the pattern covers every character.
                self.bpe(&text.as_bytes()[done..], merges, byte_token, out);
            }
            Method::Spm { scores, byte_token, space_first } => {
                let spaced = (*space_first && !text.is_empty()).then(|| format!(" {text}"));
                self.spm(spaced.as_deref().unwrap_or(text), scores, byte_token, out);
            }
        }
    }

    /// SentencePiece: start from single characters and join the two neighbours that make the
    /// token with the highest score, the leftmost first. What is no token becomes bytes.
    fn spm(&self, text: &str, scores: &[f32], byte_token: &[u32; 256], out: &mut Vec<u32>) {
        let bytes = text.as_bytes();
        // Piece `i` covers `start[i]..end[i]`. An empty one was joined to its left neighbour.
        let start: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        let n = start.len();
        let mut end: Vec<usize> = start.iter().copied().skip(1).chain([bytes.len()]).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, end: &[usize], l: usize, r: usize| {
            if let Some(&id) = self.whole.get(&bytes[start[l]..end[r]]) {
                // Turns the order of floats into that of integers.
                let bits = scores[id as usize].to_bits() as i32;
                heap.push((bits ^ ((bits >> 31) as u32 >> 1) as i32, Reverse(l), r, end[r]));
            }
        };
        for r in 1..n {
            push(&mut heap, &end, r - 1, r);
        }
        while let Some((_, Reverse(l), r, to)) = heap.pop() {
            // Skip entries whose pieces have changed in the meantime.
            if end[l] == start[l] || next[l] != r || end[r] != to {
                continue;
            }
            end[l] = to;
            end[r] = start[r];
            next[l] = next[r];
            if next[l] < n {
                prev[next[l]] = l;
                push(&mut heap, &end, l, next[l]);
            }
            if l > 0 {
                push(&mut heap, &end, prev[l], l);
            }
        }
        for piece in (0..n).map(|i| &bytes[start[i]..end[i]]).filter(|p| !p.is_empty()) {
            match self.whole.get(piece) {
                Some(&id) => out.push(id),
                None => out.extend(piece.iter().map(|&b| byte_token[b as usize])),
            }
        }
    }

    /// Greedy lowest-rank merging with a heap, `O(n log n)` in the word length.
    fn bpe(&self, word: &[u8], merges: &HashMap<(u32, u32), (u32, u32)>, byte_token: &[u32; 256], out: &mut Vec<u32>) {
        if let Some(&id) = self.whole.get(word) {
            out.push(id);
            return;
        }
        if word.is_empty() {
            return;
        }
        const DEAD: u32 = u32::MAX;
        let n = word.len();
        let mut tok: Vec<u32> = word.iter().map(|&b| byte_token[b as usize]).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, tok: &[u32], l: usize, r: usize| {
            if let Some(&(rank, _)) = merges.get(&(tok[l], tok[r])) {
                heap.push(Reverse((rank, l, r, tok[l], tok[r])));
            }
        };
        for i in 1..n {
            push(&mut heap, &tok, i - 1, i);
        }
        while let Some(Reverse((_, l, r, tl, tr))) = heap.pop() {
            // Skip entries whose tokens were merged away in the meantime.
            if tok[l] != tl || tok[r] != tr || next[l] != r {
                continue;
            }
            tok[l] = merges[&(tl, tr)].1;
            tok[r] = DEAD;
            next[l] = next[r];
            if next[l] < n {
                prev[next[l]] = l;
                push(&mut heap, &tok, l, next[l]);
            }
            if l > 0 {
                push(&mut heap, &tok, prev[l], l);
            }
        }
        out.extend(tok.into_iter().filter(|&t| t != DEAD));
    }

    /// Bytes of one token. Control tokens print as nothing.
    pub fn piece(&self, id: u32) -> &[u8] {
        match self.pieces.get(id as usize) {
            Some(p) if !self.is_control[id as usize] => p,
            _ => &[],
        }
    }

    /// Like [`Self::decode`], but with control tokens such as `<|im_end|>` written out.
    pub fn decode_all(&self, ids: &[u32]) -> String {
        let name = |id: u32| self.special.iter().find(|s| s.1 == id).map(|s| s.0.as_bytes());
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| name(i).unwrap_or(self.piece(i))).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.piece(i)).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Turns the tokens of a reply into text.
///
/// Muse Glimmer addresses its messages: `to=self` is reasoning, `to=user` the answer. The headers
/// between them become the `<think>` tags that all other models use.
pub struct Reader {
    tok: std::sync::Arc<Tokenizer>,
    decoder: StreamDecoder,
    /// Tokens that start and end a header, for such models.
    header: Option<(u32, u32)>,
    /// The header so far, while inside of one.
    open: Option<String>,
    thinking: bool,
}

impl Reader {
    /// `thinking` tells whether the prompt left the reasoning open.
    pub fn new(tok: std::sync::Arc<Tokenizer>, thinking: bool) -> Self {
        let addressed = tok.format == Some(ChatFormat::Muse);
        let header = addressed.then(|| Some((tok.special("<|start|>")?, tok.special("<|message|>")?))).flatten();
        Self { tok, decoder: StreamDecoder::default(), header, open: None, thinking }
    }

    pub fn push(&mut self, id: u32) -> String {
        if let Some((start, end)) = self.header {
            if id == start {
                self.open = Some(String::new());
                return String::new();
            }
            if let Some(header) = self.open.as_mut().filter(|_| id != end) {
                *header += &String::from_utf8_lossy(self.tok.piece(id));
                return String::new();
            }
            if let Some(header) = self.open.take() {
                let thinking = header.trim_end().ends_with("to=self");
                let before = std::mem::replace(&mut self.thinking, thinking);
                return match (before, thinking) {
                    (true, false) => "</think>".into(),
                    (false, true) => "<think>".into(),
                    _ => "\n\n".into(),
                };
            }
        }
        self.decoder.push(self.tok.piece(id))
    }
}

/// Incremental UTF-8 decoder: holds back bytes until a character is complete.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let ok = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..ok]).unwrap());
                    match e.error_len() {
                        // Invalid sequence: replace it and carry on.
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..ok + bad);
                        }
                        // Truncated sequence: wait for more bytes.
                        None => {
                            self.pending.drain(..ok);
                            return out;
                        }
                    }
                }
            }
        }
    }
}

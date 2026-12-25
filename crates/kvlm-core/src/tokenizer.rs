//! Byte-level BPE tokenizer read from GGUF metadata.

use crate::gguf::Gguf;
use anyhow::{Context, Result, ensure};
use fancy_regex::Regex;
use std::{cmp::Reverse, collections::{BinaryHeap, HashMap}};

/// Llama-3 style pre-tokenizer split, which the LFM2/LFM3 vocabularies use.
const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    /// Raw bytes of each token.
    pieces: Vec<Vec<u8>>,
    /// Control and user-defined tokens, longest first, matched before BPE runs.
    special: Vec<(String, u32)>,
    is_control: Vec<bool>,
    /// `(left, right) -> (rank, merged)`.
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_token: [u32; 256],
    /// Every ordinary token by its bytes. A word that is a token as a whole is never merged
    /// from parts (`ignore_merges` in Hugging Face terms): some have no merge path at all.
    whole: HashMap<Vec<u8>, u32>,
    split: Regex,
    pub bos: u32,
    pub eos: u32,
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
        let pre = g.get("tokenizer.ggml.pre")?.as_str().unwrap_or_default();
        ensure!(matches!(pre, "lfm2" | "llama3" | "llama-bpe"), "unsupported pre-tokenizer '{pre}'");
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
            } else {
                pieces.push(t.chars().filter_map(|c| to_byte.get(&c).copied()).collect());
            }
        }
        special.retain(|(t, _)| !t.is_empty());
        special.sort_by_key(|(t, _)| Reverse(t.len()));

        let mut merges = HashMap::new();
        for (rank, m) in strings("tokenizer.ggml.merges")?.into_iter().enumerate() {
            let Some((a, b)) = m.split_once(' ') else { continue };
            if let (Some(&l), Some(&r), Some(&id)) = (ids.get(a), ids.get(b), ids.get(format!("{a}{b}").as_str())) {
                merges.entry((l, r)).or_insert((rank as u32, id));
            }
        }
        let whole = (pieces.iter().zip(types).enumerate())
            .filter(|(_, (_, ty))| ty.as_usize() == Some(1))
            .map(|(i, (p, _))| (p.clone(), i as u32))
            .collect();
        let mut byte_token = [0; 256];
        for (b, c) in chars.iter().enumerate() {
            let s = c.to_string();
            byte_token[b] = *ids.get(s.as_str()).with_context(|| format!("vocabulary lacks byte {b}"))?;
        }
        Ok(Self {
            pieces,
            special,
            is_control,
            merges,
            byte_token,
            whole,
            split: Regex::new(SPLIT)?,
            bos: g.usize("tokenizer.ggml.bos_token_id")? as u32,
            eos: g.usize("tokenizer.ggml.eos_token_id")? as u32,
        })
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
        let mut done = 0;
        for m in self.split.find_iter(text).flatten() {
            self.bpe(&text.as_bytes()[done..m.end()], out);
            done = m.end();
        }
        // Normally empty: the pattern covers every character.
        self.bpe(&text.as_bytes()[done..], out);
    }

    /// Greedy lowest-rank merging with a heap, `O(n log n)` in the word length.
    fn bpe(&self, word: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.whole.get(word) {
            out.push(id);
            return;
        }
        if word.is_empty() {
            return;
        }
        const DEAD: u32 = u32::MAX;
        let n = word.len();
        let mut tok: Vec<u32> = word.iter().map(|&b| self.byte_token[b as usize]).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, tok: &[u32], l: usize, r: usize| {
            if let Some(&(rank, _)) = self.merges.get(&(tok[l], tok[r])) {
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
            tok[l] = self.merges[&(tl, tr)].1;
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

//! Research tool: how small can one code per token, shared by all layers, get?
//!
//! `kvlab dump model.gguf text-folder out.bin tokens`   cache contents and statistics to fit a codec
//! `kvlab eval model.gguf text-folder docs codec...`    quality of each codec against the f16 cache
//!
//! A codec replaces the keys and values of the layers with a full-length cache. The first 4 and
//! the last 128 tokens stay exact, as in "The 2KB Token" (arXiv 2612.40502). Codecs are fitted by
//! `bench/kvlab.py`.
use half::f16;
use kvlm_core::{config::*, gguf::*, gpu::*, reference::rope_freqs, tokenizer::Tokenizer};
use rayon::prelude::*;
use std::io::Write;

const CONTEXT: usize = 3000;
const SCORED: usize = 48;
const CUE: usize = 16;
const EXACT_HEAD: usize = 4;
const EXACT_TAIL: usize = 128;

struct Lab {
    m: GpuModel,
    full: Vec<usize>,
    /// Values per layer and token, for keys or values.
    half: usize,
    freqs: Vec<f32>,
}

impl Lab {
    fn new(path: &str, kv: KvPrecision) -> anyhow::Result<(Self, Gguf, Tokenizer)> {
        let g = Gguf::open(path)?;
        let m = GpuModel::load(Gpu::new(None)?, &g, None, kv, |_| {})?;
        let c = &m.cfg;
        let full = (0..c.layers.len()).filter(|&i| c.layers[i] == LayerKind::Full).collect();
        let freqs = rope_freqs(c.rope_base, 128, Some(&g.tensor_f32("rope_freqs.weight")?));
        let half = c.attn.kv_heads * 128;
        let mut lab = Self { m, full, half, freqs };
        lab.m.reserve(4096)?;
        let tok = Tokenizer::from_gguf(&g)?;
        Ok((lab, g, tok))
    }

    fn run(&self, ids: &[u32], past: usize, sample: bool) {
        for (i, c) in ids.chunks(256).enumerate() {
            let past = (past + i * 256) as u32;
            self.m.write_state(StateHead { past, n: c.len() as u32, penalty: 1.0, ..Default::default() }, c);
            let mut e = self.m.gpu.device.create_command_encoder(&Default::default());
            self.m.record(&mut e, Pass::Prompt { n: c.len(), sample });
            self.m.gpu.queue.submit([e.finish()]);
        }
    }

    /// `[token][layer][keys | values]`
    fn read(&self, from: usize, n: usize) -> anyhow::Result<Vec<f16>> {
        let (h, w) = (self.half, self.full.len() * self.half * 2);
        let mut out = vec![f16::ZERO; n * w];
        for (l, &il) in self.full.iter().enumerate() {
            let (k, v) = self.m.cache_buffers(il).unwrap();
            for (part, b) in [k, v].into_iter().enumerate() {
                let raw = self.m.read(b, (from * h * 2) as u64, (n * h * 2) as u64)?;
                let raw: &[f16] = bytemuck::cast_slice(&raw);
                for t in 0..n {
                    out[t * w + (2 * l + part) * h..][..h].copy_from_slice(&raw[t * h..][..h]);
                }
            }
        }
        Ok(out)
    }

    fn write(&self, from: usize, n: usize, data: &[f16]) {
        let (h, w) = (self.half, self.full.len() * self.half * 2);
        for (l, &il) in self.full.iter().enumerate() {
            let (k, v) = self.m.cache_buffers(il).unwrap();
            for (part, b) in [k, v].into_iter().enumerate() {
                let rows: Vec<f16> =
                    (0..n).flat_map(|t| data[t * w + (2 * l + part) * h..][..h].iter().copied()).collect();
                self.m.gpu.queue.write_buffer(b, (from * h * 2) as u64, bytemuck::cast_slice(&rows));
            }
        }
    }
}

struct Codec {
    bits: Vec<f32>,
    key_mean: Vec<f32>,
    mean: Vec<f32>,
    enc: Vec<f32>,
    dec: Vec<f32>,
}

impl Codec {
    fn open(path: &str, width: usize) -> anyhow::Result<Self> {
        let raw = std::fs::read(path)?;
        let all: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let m = all[0] as usize;
        let mut at = 1;
        let mut take = |n: usize| {
            at += n;
            all[at - n..at].to_vec()
        };
        Ok(Self { bits: take(m), key_mean: take(width), mean: take(width), enc: take(m * width), dec: take(width * m) })
    }

    /// What a token looks like after a trip through its code.
    fn round_trip(&self, x: &mut [f16], pos: usize, freqs: &[f32]) {
        let (w, m) = (x.len(), self.bits.len());
        // The mean of the keys turns with the position.
        let mut mean = self.mean.clone();
        for (d, s) in mean.chunks_exact_mut(128).zip(self.key_mean.chunks_exact(128)) {
            for i in 0..64 {
                let (sin, cos) = (pos as f32 * freqs[i]).sin_cos();
                d[i] += s[i] * cos - s[i + 64] * sin;
                d[i + 64] += s[i] * sin + s[i + 64] * cos;
            }
        }
        let r: Vec<f32> = x.iter().zip(&mean).map(|(a, b)| a.to_f32() - b).collect();
        let mut y = mean;
        for j in 0..m {
            let c: f32 = dot(&self.enc[j * w..][..w], &r);
            let top = ((1u32 << self.bits[j] as u32) - 1) as f32 / 2.0;
            let q = ((c - 0.5).round() + 0.5).clamp(-top, top);
            // `dec` is stored transposed, one row per code element.
            y.iter_mut().zip(&self.dec[j * w..][..w]).for_each(|(y, d)| *y += q * d);
        }
        x.iter_mut().zip(&y).for_each(|(a, b)| *a = f16::from_f32(*b));
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            acc[i] += a[i] * b[i];
        }
    }
    acc.iter().sum()
}

/// Text files of a folder, tokenized, cut into pieces of `len` tokens.
fn pieces(tok: &Tokenizer, dir: &str, len: usize) -> anyhow::Result<Vec<Vec<u32>>> {
    let mut files: Vec<_> = std::fs::read_dir(dir)?.map(|e| e.unwrap().path()).collect();
    files.sort();
    let mut out = vec![];
    for f in files {
        let ids = tok.encode(&String::from_utf8_lossy(&std::fs::read(f)?), false);
        let start = tok.encode("<|startoftext|>", true);
        out.extend(ids.chunks_exact(len - 1).map(|c| [&start[..1], c].concat()));
    }
    Ok(out)
}

fn dump(a: &[String]) -> anyhow::Result<()> {
    let (lab, g, tok) = Lab::new(&a[0], KvPrecision::F16)?;
    let want: usize = a[3].parse()?;
    let docs = pieces(&tok, &a[1], CONTEXT + SCORED)?;
    // Spread the documents over all files.
    let n_docs = (want / docs[0].len()).min(docs.len());
    let (layers, len) = (lab.full.len(), docs[0].len());
    let (heads, kvh) = (lab.m.cfg.attn.heads, lab.m.cfg.attn.kv_heads);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[2])?);
    let mut grams = vec![vec![0f64; 128 * 128]; layers * kvh];
    for v in [n_docs as u32, len as u32, layers as u32, kvh as u32] {
        f.write_all(&v.to_le_bytes())?;
    }
    f.write_all(bytemuck::cast_slice(&lab.freqs))?;
    for d in 0..n_docs {
        let ids = &docs[d * docs.len() / n_docs];
        for (i, c) in ids.chunks(256).enumerate() {
            // Queries of every fourth batch give the weighting of the keys.
            if (i + d) % 4 == 0 {
                lab.m.write_state(StateHead { past: i as u32 * 256, n: c.len() as u32, penalty: 1.0, ..Default::default() }, c);
                for (l, &il) in lab.full.iter().enumerate() {
                    let q = lab.m.queries(il, c.len())?;
                    grams[l * kvh..][..kvh].par_iter_mut().enumerate().for_each(|(k, gram)| {
                        for (h, q) in q.chunks_exact(128).enumerate() {
                            if h % heads * kvh / heads == k {
                                for i in 0..128 {
                                    for j in 0..128 {
                                        gram[i * 128 + j] += (q[i] * q[j]) as f64;
                                    }
                                }
                            }
                        }
                    });
                }
            }
            lab.run(c, i * 256, false);
        }
        f.write_all(bytemuck::cast_slice(&lab.read(0, len)?))?;
    }
    for gram in &grams {
        f.write_all(bytemuck::cast_slice(&gram.iter().map(|v| *v as f32).collect::<Vec<_>>()))?;
    }
    // Weighting of the values: how strongly the output projection passes each direction on.
    for &il in &lab.full {
        let w = g.tensor_f32(&format!("blk.{il}.attn_output.weight"))?;
        let post = g.tensor_f32(&format!("blk.{il}.post_attention_norm.weight"))?;
        for k in 0..kvh {
            let mut gram = vec![0f32; 128 * 128];
            for (r, row) in w.chunks_exact(heads * 128).enumerate() {
                for h in (0..heads).filter(|h| h * kvh / heads == k) {
                    let o = &row[h * 128..][..128];
                    for i in 0..128 {
                        let s = o[i] * post[r] * post[r];
                        for j in 0..128 {
                            gram[i * 128 + j] += s * o[j];
                        }
                    }
                }
            }
            f.write_all(bytemuck::cast_slice(&gram))?;
        }
    }
    println!("{} documents of {len} tokens from {} candidates", n_docs, docs.len());
    Ok(())
}

/// `(tokens, first scored position)`: plain continuations, and passages repeated from far back.
fn tests(tok: &Tokenizer, dir: &str, docs: usize) -> anyhow::Result<Vec<Vec<u32>>> {
    let all = pieces(tok, dir, CONTEXT + SCORED)?;
    Ok((0..docs)
        .map(|i| {
            let mut ids = all[i * all.len() / docs].clone();
            if i % 2 == 1 {
                let from = 100 + (i * 7919) % (CONTEXT - 700);
                let passage = ids[from..from + CUE + SCORED].to_vec();
                ids[CONTEXT - CUE..].copy_from_slice(&passage);
            }
            ids
        })
        .collect())
}

fn eval(a: &[String]) -> anyhow::Result<()> {
    let docs: usize = a[2].parse()?;
    let mut base: Vec<Vec<f32>> = vec![];
    println!("{:<26}{:>9}{:>9}{:>8} |{:>9}{:>9}{:>9}{:>9}", "cache", "text KL", "ppl", "top-1", "copy KL", "correct", "prefix", "perfect");
    // Without codecs, score the engine's own cache formats.
    let formats = [KvPrecision::F16, KvPrecision::Q8, KvPrecision::Q4];
    for kv in formats.into_iter().take(if a.len() > 3 { 1 } else { 3 }) {
        let (lab, _g, tok) = Lab::new(&a[0], kv)?;
        let set = tests(&tok, &a[1], docs)?;
        let mut runs: Vec<(String, Option<Codec>)> = vec![(format!("{kv:?}"), None)];
        if kv == KvPrecision::F16 {
            for c in &a[3..] {
                let name = std::path::Path::new(c).file_stem().unwrap().to_string_lossy().into_owned();
                runs.push((name, Some(Codec::open(c, lab.half * 2 * lab.full.len())?)));
            }
        }
        for (name, codec) in runs {
            let (mut kl, mut nll, mut top, mut n) = ([0f64; 2], 0f64, 0, [0usize; 2]);
            let (mut right, mut prefix, mut perfect) = (0, 0, 0);
            for (d, ids) in set.iter().enumerate() {
                let copy = d % 2;
                lab.run(&ids[..CONTEXT], 0, true);
                if let Some(c) = &codec {
                    let n = CONTEXT - EXACT_TAIL - EXACT_HEAD;
                    let mut x = lab.read(EXACT_HEAD, n)?;
                    let w = x.len() / n;
                    x.par_chunks_exact_mut(w).enumerate().for_each(|(t, x)| c.round_trip(x, t + EXACT_HEAD, &lab.freqs));
                    lab.write(EXACT_HEAD, n, &x);
                }
                let mut clean = true;
                // The first prediction was made with the exact cache, so scoring starts after it.
                for i in 1..SCORED {
                    lab.run(&ids[CONTEXT + i - 1..CONTEXT + i], CONTEXT + i - 1, true);
                    let l = lab.m.read_logits()?;
                    let max = l.iter().copied().fold(f32::MIN, f32::max);
                    let lse = max + (l.par_iter().map(|v| ((v - max) as f64).exp()).sum::<f64>().ln()) as f32;
                    let lp: Vec<f32> = l.iter().map(|v| v - lse).collect();
                    let at = d * (SCORED - 1) + i - 1;
                    if base.len() == at {
                        base.push(lp.clone());
                    }
                    let b = &base[at];
                    kl[copy] += b.par_iter().zip(&lp).map(|(p, q)| ((*p).exp() * (p - q)) as f64).sum::<f64>();
                    n[copy] += 1;
                    let arg = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
                    let next = ids[CONTEXT + i] as usize;
                    if copy == 0 {
                        nll -= lp[next] as f64;
                        top += (arg(b) == arg(&lp)) as usize;
                    } else {
                        let ok = arg(&lp) == next;
                        right += ok as usize;
                        clean &= ok;
                        prefix += clean as usize;
                    }
                }
                perfect += (copy == 1 && clean) as usize;
            }
            let pct = |a: usize, b: usize| 100.0 * a as f64 / b as f64;
            println!(
                "{name:<26}{:>9.4}{:>9.3}{:>7.1}% |{:>9.4}{:>8.1}%{:>9.1}{:>6}/{}",
                kl[0] / n[0] as f64, (nll / n[0] as f64).exp(), pct(top, n[0]),
                kl[1] / n[1] as f64, pct(right, n[1]), prefix as f64 / (docs / 2) as f64, perfect, docs / 2
            );
        }
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("dump") => dump(&a[1..]),
        Some("eval") => eval(&a[1..]),
        _ => anyhow::bail!("kvlab dump|eval ..."),
    }
}

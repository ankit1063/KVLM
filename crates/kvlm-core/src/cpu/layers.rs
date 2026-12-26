//! Whole layers on the processor, with their caches.

use super::{math, matrix::{Input, Matrix, Shared}, pool::Pool};
use crate::config::{Activation, Gate, LayerKind, ModelConfig};
use crate::gguf::{DType, Gguf};
use anyhow::{Result, ensure};
use half::f16;
use half::slice::HalfFloatSliceExt;

/// Values per piece when one token's list is shared among threads.
const PIECE: usize = 2048;

pub struct Layer {
    pub kind: LayerKind,
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub attn_gate: Option<Matrix>,
    pub output: Matrix,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
    pub attn_norm: Vec<f32>,
    /// The norms of queries, then of keys.
    pub qk_norm: Option<Vec<f32>>,
    pub post_attn: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub post_ffn: Option<Vec<f32>>,
}

/// Keys and values as floats, `[kv head][slot][value]`. Position `p` is in slot `p % slots`.
#[derive(Clone, Default)]
pub struct Cache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub slots: usize,
}

/// The first layers of a model.
pub struct Layers {
    pub cfg: ModelConfig,
    pub pool: Pool,
    pub layers: Vec<Layer>,
    pub caches: Vec<Cache>,
    saved: Vec<Cache>,
    s: Scratch,
}

#[derive(Default)]
struct Scratch {
    x: Vec<f32>,
    input: Input,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    y: Vec<f32>,
}

/// Whether the layers of a file can run here.
pub fn supported(g: &Gguf, c: &ModelConfig) -> bool {
    let plain = c.layers.iter().all(|&k| k != LayerKind::Conv) && c.activation == Activation::Silu;
    plain && c.looped.is_none()
        && c.gate != Gate::Head
        && g.tensors.iter().filter(|(n, t)| n.starts_with("blk.") && t.rows > 1).all(|(_, t)| t.dtype == DType::Q4K && t.rows % 32 == 0)
}

impl Layer {
    fn load(g: &Gguf, c: &ModelConfig, il: usize) -> Result<Self> {
        let m = |n: &str| Matrix::load(g, &format!("blk.{il}.{n}.weight"), |r| r);
        let paired = |n: &str| Matrix::load(g, &format!("blk.{il}.{n}.weight"), |r| c.paired_row(r));
        let f = |n: &str| g.tensor_f32(&format!("blk.{il}.{n}.weight"));
        Ok(Self {
            kind: c.layers[il],
            q: paired("attn_q")?,
            k: paired("attn_k")?,
            v: m("attn_v")?,
            attn_gate: (c.gate == Gate::Value).then(|| m("attn_gate")).transpose()?,
            output: m("attn_output")?,
            gate: m("ffn_gate")?,
            up: m("ffn_up")?,
            down: m("ffn_down")?,
            attn_norm: f("attn_norm")?,
            qk_norm: c.qk_norm.then(|| Ok::<_, anyhow::Error>([f("attn_q_norm")?, f("attn_k_norm")?].concat())).transpose()?,
            post_attn: c.post_norm.then(|| f("post_attention_norm")).transpose()?,
            ffn_norm: f("ffn_norm")?,
            post_ffn: c.post_norm.then(|| f("post_ffw_norm")).transpose()?,
        })
    }

    pub fn bytes(&self) -> usize {
        let all = [&self.q, &self.k, &self.v, &self.output, &self.gate, &self.up, &self.down];
        all.into_iter().chain(&self.attn_gate).map(Matrix::bytes).sum()
    }
}

fn sized(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    &mut v[..n]
}

/// Run `f` on pieces of lists of the same length.
fn pieces(pool: &Pool, out: &mut [f32], size: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let len = out.len();
    let out = Shared::new(out);
    pool.run(len.div_ceil(size), |i| {
        // SAFETY: the pieces do not overlap.
        f(i * size, unsafe { out.part(i * size, size.min(len - i * size)) })
    });
}

impl Layers {
    /// The first `n` layers of the file.
    pub fn load(g: &Gguf, cfg: &ModelConfig, n: usize, mut progress: impl FnMut(usize)) -> Result<Self> {
        ensure!(supported(g, cfg), "this model is too large for the graphics card, and only plain Q4_K models can be shared with the processor so far");
        let layers = (0..n)
            .map(|il| {
                progress(il);
                Layer::load(g, cfg, il)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            cfg: cfg.clone(),
            pool: Pool::for_this_computer(),
            caches: vec![Cache::default(); n],
            saved: vec![],
            layers,
            s: Scratch::default(),
        })
    }

    pub fn bytes(&self) -> usize {
        self.layers.iter().map(Layer::bytes).sum::<usize>()
            + self.caches.iter().chain(&self.saved).map(|c| (c.k.len() + c.v.len()) * 4).sum::<usize>()
    }

    /// Give every cache room, and keep what is in the ones addressed by position.
    pub fn reserve(&mut self, full: usize, sliding: usize) {
        let (d, kvh) = (self.cfg.attn.head_dim, self.cfg.attn.kv_heads);
        for (l, c) in self.layers.iter().zip(&mut self.caches) {
            let slots = if l.kind == LayerKind::Full { full } else { sliding };
            if c.slots >= slots {
                continue;
            }
            let grow = |old: &[f32]| {
                let mut new = vec![0.0; slots * kvh * d];
                if c.slots > 0 {
                    for (new, old) in new.chunks_exact_mut(slots * d).zip(old.chunks_exact(c.slots * d)) {
                        new[..old.len()].copy_from_slice(old);
                    }
                }
                new
            };
            *c = Cache { k: grow(&c.k), v: grow(&c.v), slots };
        }
    }

    /// Some slots of a cache in the formats of the graphics card, see kv.wgsl: keys, then values.
    pub fn export_cache(&self, il: usize, slots: std::ops::Range<usize>, bits: [u32; 2]) -> [Vec<u8>; 2] {
        let (c, d, kvh) = (&self.caches[il], self.cfg.attn.head_dim, self.cfg.attn.kv_heads);
        std::array::from_fn(|which| {
            let from = if which == 0 { &c.k } else { &c.v };
            let size = entry_bytes(bits[which], d);
            let mut out = vec![0u8; slots.len() * kvh * size];
            let shared = Shared::new(&mut out);
            self.pool.run(slots.len().div_ceil(SLOTS), |piece| {
                for i in piece * SLOTS..slots.len().min((piece + 1) * SLOTS) {
                    for kv in 0..kvh {
                        // SAFETY: every entry is written once.
                        let to = unsafe { shared.part((i * kvh + kv) * size, size) };
                        encode(&from[(kv * c.slots + slots.start + i) * d..][..d], bits[which], to);
                    }
                }
            });
            out
        })
    }

    /// The reverse of [`Self::export_cache`].
    pub fn import_cache(&mut self, il: usize, slots: std::ops::Range<usize>, bits: [u32; 2], k: &[u8], v: &[u8]) {
        let (d, kvh) = (self.cfg.attn.head_dim, self.cfg.attn.kv_heads);
        let c = &mut self.caches[il];
        assert!(slots.end <= c.slots);
        for (which, (to, data)) in [(&mut c.k, k), (&mut c.v, v)].into_iter().enumerate() {
            let size = entry_bytes(bits[which], d);
            let to = Shared::new(to);
            self.pool.run(slots.len().div_ceil(SLOTS), |piece| {
                for i in piece * SLOTS..slots.len().min((piece + 1) * SLOTS) {
                    for kv in 0..kvh {
                        // SAFETY: as above.
                        let to = unsafe { to.part((kv * c.slots + slots.start + i) * d, d) };
                        decode(&data[(i * kvh + kv) * size..][..size], bits[which], to);
                    }
                }
            });
        }
    }

    /// Remember the caches that get overwritten as the text moves on.
    pub fn save(&mut self) {
        let sliding = self.layers.iter().zip(&self.caches).filter(|(l, _)| l.kind == LayerKind::Sliding);
        self.saved = sliding.map(|(_, c)| c.clone()).collect();
    }

    pub fn restore(&mut self) {
        let sliding = self.layers.iter().zip(&mut self.caches).filter(|(l, _)| l.kind == LayerKind::Sliding);
        for ((_, c), saved) in sliding.zip(&self.saved) {
            c.clone_from(saved);
        }
    }

    /// Take the tokens at positions `past..` through the first `n` layers. `h` holds their residuals,
    /// one after the other. `before` sees the residuals before every layer, and those after the last.
    pub fn run(&mut self, n: usize, h: &mut [f32], past: usize, mut before: impl FnMut(&Pool, usize, &[f32])) {
        let width = self.cfg.hidden;
        let tokens = h.len() / width;
        let turns: Vec<[Vec<f32>; 2]> = [&self.cfg.rope, &self.cfg.rope_sliding].map(|freqs| turns(freqs, past, tokens)).into();
        for il in 0..n {
            before(&self.pool, il, h);
            let kind = (self.layers[il].kind != LayerKind::Full) as usize;
            self.layer(il, h, past, &turns[kind]);
        }
        before(&self.pool, n, h);
    }

    fn layer(&mut self, il: usize, h: &mut [f32], past: usize, turns: &[Vec<f32>; 2]) {
        let (c, pool, l, cache, s) = (&self.cfg, &self.pool, &self.layers[il], &mut self.caches[il], &mut self.s);
        let (width, d, heads, kvh) = (c.hidden, c.attn.head_dim, c.attn.heads, c.attn.kv_heads);
        let n = h.len() / width;

        // --- attention ----------------------------------------------------------------
        normed(pool, sized(&mut s.x, n * width), h, &l.attn_norm, c.norm_eps);
        s.input.set(pool, &s.x[..n * width], width);
        l.q.mul(pool, &s.input, sized(&mut s.q, n * heads * d));
        l.k.mul(pool, &s.input, sized(&mut s.k, n * kvh * d));
        l.v.mul(pool, &s.input, sized(&mut s.v, n * kvh * d));
        if let Some(gate) = &l.attn_gate {
            gate.mul(pool, &s.input, sized(&mut s.gate, n * heads * d));
        }
        for (x, heads, which) in [(&mut s.q, heads, 0), (&mut s.k, kvh, 1)] {
            for (t, row) in x[..n * heads * d].chunks_exact_mut(heads * d).enumerate() {
                let turn = |i: usize| &turns[i][t * d / 2..][..d / 2];
                for v in row.chunks_exact_mut(d) {
                    if let Some(norms) = &l.qk_norm {
                        math::rms_norm(v, &norms[which * d..][..d], c.norm_eps);
                    }
                    math::rotate(v, turn(0), turn(1));
                }
            }
        }
        for t in 0..n {
            for kv in 0..kvh {
                let (from, to) = ((t * kvh + kv) * d, (kv * cache.slots + (past + t) % cache.slots) * d);
                cache.k[to..][..d].copy_from_slice(&s.k[from..][..d]);
                cache.v[to..][..d].copy_from_slice(&s.v[from..][..d]);
            }
        }
        let window = if l.kind == LayerKind::Full { usize::MAX } else { c.sliding_window };
        let scale = (1.0 / (d as f64).sqrt()) as f32;
        let out = Shared::new(sized(&mut s.a, n * heads * d));
        let (q, gates, cache) = (&s.q, &s.gate, &*cache);
        pool.run(heads, |head| {
            let kv = head * kvh / heads;
            let (keys, values) = (&cache.k[kv * cache.slots * d..][..cache.slots * d], &cache.v[kv * cache.slots * d..][..cache.slots * d]);
            let mut weights = vec![];
            for t in 0..n {
                let end = past + t + 1;
                let start = end - end.min(window);
                // The positions as one or two runs of slots.
                let first = start % cache.slots;
                let one = (end - start).min(cache.slots - first);
                let runs = [first..first + one, 0..end - start - one];
                weights.resize(end - start, 0.0);
                let at = (t * heads + head) * d;
                let (a, b) = weights.split_at_mut(one);
                math::scores(a, &q[at..][..d], &keys[runs[0].start * d..runs[0].end * d], scale);
                math::scores(b, &q[at..][..d], &keys[..runs[1].end * d], scale);
                math::softmax(&mut weights);
                // SAFETY: every head of every token has its own part.
                let out = unsafe { out.part(at, d) };
                out.fill(0.0);
                math::mix(out, &weights[..one], &values[runs[0].start * d..runs[0].end * d]);
                math::mix(out, &weights[one..], &values[..runs[1].end * d]);
                if l.attn_gate.is_some() {
                    math::gate(out, &gates[at..][..d]);
                }
            }
        });
        s.input.set(pool, &s.a[..n * heads * d], heads * d);
        l.output.mul(pool, &s.input, sized(&mut s.y, n * width));
        add_normed(pool, h, &mut s.y[..n * width], l.post_attn.as_deref(), width, c.post_norm_eps);

        // --- feed-forward -------------------------------------------------------------
        normed(pool, sized(&mut s.x, n * width), h, &l.ffn_norm, c.norm_eps);
        s.input.set(pool, &s.x[..n * width], width);
        l.gate.mul(pool, &s.input, sized(&mut s.a, n * c.ffn));
        l.up.mul(pool, &s.input, sized(&mut s.b, n * c.ffn));
        let (a, b) = (&s.a, &s.b);
        pieces(pool, sized(&mut s.y, n * c.ffn), PIECE, |at, out| math::swiglu(out, &a[at..][..out.len()], &b[at..][..out.len()]));
        s.input.set(pool, &s.y[..n * c.ffn], c.ffn);
        l.down.mul(pool, &s.input, sized(&mut s.a, n * width));
        add_normed(pool, h, &mut s.a[..n * width], l.post_ffn.as_deref(), width, c.post_norm_eps);
    }
}

/// Slots of a cache that one thread converts at a time.
const SLOTS: usize = 32;

fn entry_bytes(bits: u32, d: usize) -> usize {
    d * bits as usize / 8 + if bits == 16 { 0 } else { d.div_ceil(64) * 4 }
}

/// The rotation that 4-bit entries get before rounding. It undoes itself.
fn hadamard(v: &mut [f32]) {
    let mut half = 1;
    while half < v.len() {
        for pair in v.chunks_exact_mut(half * 2) {
            let (a, b) = pair.split_at_mut(half);
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = ((*a + *b) * std::f32::consts::FRAC_1_SQRT_2, (*a - *b) * std::f32::consts::FRAC_1_SQRT_2);
            }
        }
        half *= 2;
    }
}

fn encode(v: &[f32], bits: u32, out: &mut [u8]) {
    if bits == 16 {
        let mut half = [f16::ZERO; 256];
        half[..v.len()].convert_from_f32_slice(v);
        out.copy_from_slice(bytemuck::cast_slice(&half[..v.len()]));
        return;
    }
    let mut turned = [0f32; 256];
    let turned = &mut turned[..v.len()];
    turned.copy_from_slice(v);
    if bits == 4 {
        hadamard(turned);
    }
    let levels = if bits == 4 { 7.0 } else { 127.0 };
    let (codes, scales) = out.split_at_mut(v.len() * bits as usize / 8);
    codes.fill(0);
    for (b, v) in turned.chunks_exact(32).enumerate() {
        let scale = f16::from_f32(v.iter().fold(0f32, |m, v| m.max(v.abs())) / levels);
        scales[b * 2..][..2].copy_from_slice(&scale.to_le_bytes());
        let back = if scale.to_f32() > 0.0 { 1.0 / scale.to_f32() } else { 0.0 };
        for (i, v) in v.iter().enumerate() {
            let code = (v * back).round_ties_even().clamp(-levels, levels) as i8 as u8;
            let i = b * 32 + i;
            if bits == 4 { codes[i / 2] |= (code & 15) << (i % 2 * 4) } else { codes[i] = code }
        }
    }
}

fn decode(data: &[u8], bits: u32, v: &mut [f32]) {
    if bits == 16 {
        for (v, b) in v.iter_mut().zip(data.chunks_exact(2)) {
            *v = f16::from_le_bytes([b[0], b[1]]).to_f32();
        }
        return;
    }
    let (codes, scales) = data.split_at(v.len() * bits as usize / 8);
    for (b, v) in v.chunks_exact_mut(32).enumerate() {
        let scale = f16::from_le_bytes([scales[b * 2], scales[b * 2 + 1]]).to_f32();
        for (i, v) in v.iter_mut().enumerate() {
            let i = b * 32 + i;
            let code = if bits == 4 { ((codes[i / 2] >> (i % 2 * 4)) << 4) as i8 >> 4 } else { codes[i] as i8 };
            *v = code as f32 * scale;
        }
    }
    if bits == 4 {
        hadamard(v);
    }
}

/// Cosines and sines for the rotary embedding of some positions.
fn turns(freqs: &[f32], past: usize, tokens: usize) -> [Vec<f32>; 2] {
    let angles = (past..past + tokens).flat_map(|p| freqs.iter().map(move |&f| (p as f64 * f as f64).sin_cos()));
    let (sin, cos): (Vec<f32>, Vec<f32>) = angles.map(|(s, c)| (s as f32, c as f32)).unzip();
    [cos, sin]
}

fn normed(pool: &Pool, out: &mut [f32], h: &[f32], weight: &[f32], eps: f32) {
    pieces(pool, out, weight.len(), |at, out| {
        out.copy_from_slice(&h[at..][..out.len()]);
        math::rms_norm(out, weight, eps);
    });
}

fn add_normed(pool: &Pool, h: &mut [f32], y: &mut [f32], weight: Option<&[f32]>, width: usize, eps: f32) {
    let y = Shared::new(y);
    pieces(pool, h, width, |at, h| {
        // SAFETY: the same piece as that of `h`.
        let y = unsafe { y.part(at, width) };
        if let Some(w) = weight {
            math::rms_norm(y, w, eps);
        }
        math::add(h, y);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_entries_survive_the_trip() {
        let v: Vec<f32> = (0..128).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03).collect();
        for bits in [16, 8, 4] {
            let mut data = vec![0; entry_bytes(bits, 128)];
            let mut back = vec![0.0; 128];
            encode(&v, bits, &mut data);
            decode(&data, bits, &mut back);
            // Rounding is off by at most half a step in every value, and turning the entry keeps the
            // sum of the squares.
            let mut turned = v.clone();
            if bits == 4 {
                hadamard(&mut turned);
            }
            let step = |v: &[f32]| v.iter().fold(0f32, |m, v| m.max(v.abs())) / if bits == 4 { 7.0 } else { 127.0 };
            let most: f32 = turned.chunks(32).map(|v| 32.0 * (step(v) * 0.51).powi(2)).sum();
            let off: f32 = v.iter().zip(&back).map(|(a, b)| (a - b).powi(2)).sum();
            assert!(off < most, "{bits} bits: {off} of at most {most}");
        }
    }
}

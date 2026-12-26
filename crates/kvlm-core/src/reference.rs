//! A deliberately plain CPU forward pass.
//!
//! This is the correctness oracle: no cache, no quantised arithmetic, one function per
//! equation. The GPU kernels are tested against it. It is far too slow for chatting.

use crate::config::{Activation, AttnShape, DraftConfig, Gate, LayerKind, Mixing, ModelConfig, rope_freqs};
use crate::gguf::{Gguf, dequantize};
use anyhow::Result;
use rayon::prelude::*;

/// Row-major `[tokens, width]` matrix.
#[derive(Clone)]
pub struct Mat {
    pub w: usize,
    pub d: Vec<f32>,
}

impl Mat {
    fn zeros(rows: usize, w: usize) -> Self {
        Self { w, d: vec![0.0; rows * w] }
    }
    pub fn rows(&self) -> usize {
        self.d.len() / self.w
    }
    pub fn row(&self, i: usize) -> &[f32] {
        &self.d[i * self.w..][..self.w]
    }
    fn row_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.d[i * self.w..][..self.w]
    }
    fn add(mut self, o: &Mat) -> Self {
        self.d.iter_mut().zip(&o.d).for_each(|(a, b)| *a += b);
        self
    }
}

/// `x @ W^T` for a tensor stored in any supported encoding.
fn matmul(g: &Gguf, name: &str, x: &Mat) -> Result<Mat> {
    let (t, data) = g.tensor(name)?;
    assert_eq!(t.cols, x.w, "{name}");
    let stride = t.dtype.row_bytes(t.cols);
    let cols: Vec<Vec<f32>> = data
        .par_chunks_exact(stride)
        .map_init(
            || vec![0.0f32; t.cols],
            |w, src| {
                dequantize(t.dtype, src, w);
                (0..x.rows()).map(|i| dot(w, x.row(i))).collect()
            },
        )
        .collect();
    let mut out = Mat::zeros(x.rows(), t.rows);
    for (r, c) in cols.iter().enumerate() {
        for (i, v) in c.iter().enumerate() {
            out.d[i * t.rows + r] = *v;
        }
    }
    Ok(out)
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

/// RMS-normalise consecutive chunks of `weight.len()` values.
fn rms_norm(x: &mut Mat, weight: &[f32], eps: f32) {
    x.d.par_chunks_exact_mut(weight.len()).for_each(|c| {
        let ms = c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32;
        let s = 1.0 / (ms + eps).sqrt();
        c.iter_mut().zip(weight).for_each(|(v, w)| *v *= s * w);
    });
}

fn normed(g: &Gguf, name: &str, x: &Mat, eps: f32) -> Result<Mat> {
    let mut y = x.clone();
    rms_norm(&mut y, &g.tensor_f32(name)?, eps);
    Ok(y)
}

/// Rotate `(v[i], v[i + d/2])` pairs (the "NeoX" layout), or `(v[2i], v[2i + 1])` for `neighbours`.
fn rope(x: &mut Mat, head_dim: usize, positions: &[usize], freqs: &[f32], neighbours: bool) {
    for (t, &pos) in positions.iter().enumerate() {
        for head in x.row_mut(t).chunks_exact_mut(head_dim) {
            for (i, f) in freqs.iter().enumerate() {
                let (a, b) = if neighbours { (2 * i, 2 * i + 1) } else { (i, i + head_dim / 2) };
                let (s, c) = (pos as f32 * f).sin_cos();
                (head[a], head[b]) = (head[a] * c - head[b] * s, head[a] * s + head[b] * c);
            }
        }
    }
}

/// Grouped-query attention. `visible(q, k)` says whether query row `q` may read key row `k`.
fn attention(s: AttnShape, q: &Mat, k: &Mat, v: &Mat, visible: impl Fn(usize, usize) -> bool + Sync) -> Mat {
    let d = s.head_dim;
    let mut out = Mat::zeros(q.rows(), s.heads * d);
    out.d.par_chunks_exact_mut(d).enumerate().for_each(|(i, dst)| {
        let (t, h) = (i / s.heads, i % s.heads);
        let kv = h * s.kv_heads / s.heads;
        let qv = &q.row(t)[h * d..][..d];
        let scale = 1.0 / (d as f32).sqrt();
        let scores: Vec<(usize, f32)> = (0..k.rows())
            .filter(|&p| visible(t, p))
            .map(|p| (p, dot(qv, &k.row(p)[kv * d..][..d]) * scale))
            .collect();
        let max = scores.iter().fold(f32::MIN, |m, s| m.max(s.1));
        let total: f32 = scores.iter().map(|s| (s.1 - max).exp()).sum();
        for (p, s) in scores {
            let w = (s - max).exp() / total;
            dst.iter_mut().zip(&v.row(p)[kv * d..][..d]).for_each(|(o, x)| *o += w * x);
        }
    });
    out
}

fn swiglu(g: &Gguf, p: &str, x: &Mat, curve: Activation) -> Result<Mat> {
    let mut a = matmul(g, &format!("{p}.ffn_gate.weight"), x)?;
    let b = matmul(g, &format!("{p}.ffn_up.weight"), x)?;
    let part = |v: f32| match curve {
        Activation::Silu => 1.0 / (1.0 + (-v).exp()),
        Activation::Gelu => 0.5 + 0.5 * ((2.0 / std::f32::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh(),
    };
    a.d.iter_mut().zip(&b.d).for_each(|(a, b)| *a = *a * part(*a) * b);
    matmul(g, &format!("{p}.ffn_down.weight"), &a)
}

fn embed(g: &Gguf, tokens: &[u32]) -> Result<Mat> {
    let (t, data) = g.tensor("token_embd.weight")?;
    let stride = t.dtype.row_bytes(t.cols);
    let mut out = Mat::zeros(tokens.len(), t.cols);
    for (i, &id) in tokens.iter().enumerate() {
        dequantize(t.dtype, &data[id as usize * stride..][..stride], out.row_mut(i));
    }
    Ok(out)
}

/// Target model output: logits for every position plus each layer's input.
pub struct TargetOutput {
    pub logits: Mat,
    pub layer_inputs: Vec<Mat>,
}

/// Run the target on a whole sequence starting at position 0.
pub fn forward(g: &Gguf, c: &ModelConfig, tokens: &[u32]) -> Result<TargetOutput> {
    let pos: Vec<usize> = (0..tokens.len()).collect();
    let d = c.attn.head_dim;
    let mut h = embed(g, tokens)?;
    h.d.iter_mut().for_each(|v| *v *= c.embed_scale);
    if c.embed_norm {
        rms_norm(&mut h, &vec![1.0; c.hidden], c.norm_eps);
    }
    let mut layer_inputs = Vec::new();
    for (il, kind) in c.layers.iter().enumerate() {
        layer_inputs.push(h.clone());
        let p = format!("blk.{il}");
        let x = normed(g, &format!("{p}.attn_norm.weight"), &h, c.norm_eps)?;
        let mut y = if *kind == LayerKind::Conv {
            short_conv(g, c, &p, &x)?
        } else {
            let freqs = if *kind == LayerKind::Full { &c.rope } else { &c.rope_sliding };
            let window = if *kind == LayerKind::Full { usize::MAX } else { c.sliding_window };
            let mut q = matmul(g, &format!("{p}.attn_q.weight"), &x)?;
            let mut k = matmul(g, &format!("{p}.attn_k.weight"), &x)?;
            let v = matmul(g, &format!("{p}.attn_v.weight"), &x)?;
            if c.qk_norm {
                rms_norm(&mut q, &g.tensor_f32(&format!("{p}.attn_q_norm.weight"))?, c.norm_eps);
                rms_norm(&mut k, &g.tensor_f32(&format!("{p}.attn_k_norm.weight"))?, c.norm_eps);
            }
            rope(&mut q, d, &pos, freqs, c.rope_neighbours);
            rope(&mut k, d, &pos, freqs, c.rope_neighbours);
            let mut a = attention(c.attn, &q, &k, &v, |t, p| p <= t && t - p < window);
            if c.gate != Gate::None {
                let gate = matmul(g, &format!("{p}.attn_gate.weight"), &x)?;
                for (o, g) in a.d.chunks_exact_mut(if c.gate == Gate::Head { d } else { 1 }).zip(&gate.d) {
                    o.iter_mut().for_each(|v| *v /= 1.0 + (-g).exp());
                }
            }
            matmul(g, &format!("{p}.attn_output.weight"), &a)?
        };
        if c.post_norm {
            rms_norm(&mut y, &g.tensor_f32(&format!("{p}.post_attention_norm.weight"))?, c.post_norm_eps);
        }
        h = h.add(&y);
        let x = normed(g, &format!("{p}.ffn_norm.weight"), &h, c.norm_eps)?;
        let mut y = swiglu(g, &p, &x, c.activation)?;
        if c.post_norm {
            rms_norm(&mut y, &g.tensor_f32(&format!("{p}.post_ffw_norm.weight"))?, c.post_norm_eps);
        }
        h = h.add(&y);
    }
    let h = normed(g, "output_norm.weight", &h, c.norm_eps)?;
    let mut logits = matmul(g, c.head, &h)?;
    logits.d.iter_mut().for_each(|v| *v = shape_logit(c, *v));
    Ok(TargetOutput { logits, layer_inputs })
}

/// What some models do to their output at the very end.
fn shape_logit(c: &ModelConfig, v: f32) -> f32 {
    let v = v * c.logit_scale;
    if c.logit_cap > 0.0 { (v / c.logit_cap).tanh() * c.logit_cap } else { v }
}

/// `y = out(C * conv(B * x))`, a gated causal depthwise convolution.
fn short_conv(g: &Gguf, c: &ModelConfig, p: &str, x: &Mat) -> Result<Mat> {
    let n = c.hidden;
    let bcx = matmul(g, &format!("{p}.shortconv.in_proj.weight"), x)?;
    let kernel = g.tensor_f32(&format!("{p}.shortconv.conv.weight"))?;
    let k = c.conv_kernel;
    let mut y = Mat::zeros(x.rows(), n);
    for t in 0..x.rows() {
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..k {
                // Kernel tap `j` reads the input `k - 1 - j` steps back.
                if let Some(src) = (t + j + 1).checked_sub(k) {
                    let r = bcx.row(src);
                    s += kernel[i * k + j] * r[i] * r[2 * n + i];
                }
            }
            y.row_mut(t)[i] = s * bcx.row(t)[n + i];
        }
    }
    matmul(g, &format!("{p}.shortconv.out_proj.weight"), &y)
}

/// Drafter output for one block: top candidates and pairwise scores per drafted position.
pub struct Lattice {
    /// `candidates[pos][k]`
    pub candidates: Vec<Vec<u32>>,
    /// `scores[pos][previous * top_k + k]`
    pub scores: Vec<Vec<f32>>,
}

impl Lattice {
    /// Greedy walk from the anchor.
    pub fn best_path(&self) -> Vec<u32> {
        let mut prev = 0;
        self.candidates
            .iter()
            .zip(&self.scores)
            .map(|(c, s)| {
                let row = &s[prev * c.len()..][..c.len()];
                prev = (0..c.len()).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
                c[prev]
            })
            .collect()
    }
}

/// Block-local dynamic convolution; `side` 0 runs before the layer, 1 after it.
fn dynamic_conv(c: &DraftConfig, x: &Mat, dynamic: &Mat, base: &[f32], side: usize) -> Mat {
    let (n, groups) = (c.hidden, c.hidden / c.conv_group);
    let mut y = Mat::zeros(x.rows(), n);
    for t in 0..x.rows() {
        for tap in 0..c.conv_kernel.min(t + 1) {
            for i in 0..n {
                let w = dynamic.row(t)[(side * c.conv_kernel + tap) * groups + i / c.conv_group]
                    + base[(side * c.conv_kernel + tap) * n + i];
                y.d[t * n + i] += w * x.d[(t - tap) * n + i];
            }
        }
    }
    y
}

fn table_row(g: &Gguf, name: &str, id: u32) -> Result<Vec<f32>> {
    let (t, data) = g.tensor(name)?;
    let stride = t.dtype.row_bytes(t.cols);
    let mut out = vec![0.0; t.cols];
    dequantize(t.dtype, &data[id as usize * stride..][..stride], &mut out);
    Ok(out)
}

/// What the last pass over DSpine's bridge leaves for the choice of tokens.
struct Bridged {
    own: Mat,
    messages: Mat,
    rms: Vec<f32>,
    bias: Vec<f32>,
}

/// `before` holds the gate and the value of the place before.
fn message(own: &[f32], before: &[f32], bias: &[f32]) -> Vec<f32> {
    let (gate, value) = before.split_at(own.len());
    (0..own.len()).map(|i| value[i] / (1.0 + (-(own[i] + gate[i] + bias[i])).exp())).collect()
}

/// DSpine: every place of the block sends a message to the next one.
fn bridge(g: &Gguf, p: &str, h: &mut Mat, anchor: u32) -> Result<Bridged> {
    let bias = g.tensor_f32("bridge_gate.bias")?;
    let rms: Vec<f32> = (0..h.rows()).map(|t| (dot(h.row(t), h.row(t)) / h.w as f32).sqrt()).collect();
    let mut x = h.clone();
    x.d.chunks_exact_mut(h.w).zip(&rms).for_each(|(x, r)| x.iter_mut().for_each(|v| *v /= r + 1e-6));
    let mut codes = matmul(g, &format!("{p}.bridge_read.weight"), &x)?;
    let width = codes.w;
    codes.d.chunks_exact_mut(width).for_each(|c| {
        let scale = (width as f32).sqrt() / (dot(c, c).sqrt() + 1e-6);
        c.iter_mut().for_each(|v| *v *= scale);
    });
    let packed = matmul(g, "bridge_message.weight", &codes)?;
    let rank = bias.len();
    let mut own = Mat::zeros(h.rows(), rank);
    let mut messages = Mat::zeros(h.rows(), rank);
    for t in 1..h.rows() {
        own.row_mut(t).copy_from_slice(&packed.row(t)[..rank]);
        let before = if t == 1 { table_row(g, "bridge_tokens.weight", anchor)? } else { packed.row(t - 1)[rank..].to_vec() };
        messages.row_mut(t).copy_from_slice(&message(own.row(t), &before, &bias));
    }
    let delta = matmul(g, &format!("{p}.bridge_write.weight"), &messages)?;
    for t in 1..h.rows() {
        h.row_mut(t).iter_mut().zip(delta.row(t)).for_each(|(h, d)| *h += rms[t] * d);
    }
    Ok(Bridged { own, messages, rms, bias })
}

/// Draft one block after `context` verified tokens whose layer inputs are `layer_inputs`.
pub fn draft(target: &Gguf, t: &ModelConfig, g: &Gguf, c: &DraftConfig, layer_inputs: &[Mat], anchor: u32) -> Result<Lattice> {
    let n_ctx = layer_inputs[0].rows();
    let d = c.attn.head_dim;
    // Fuse the target's hidden states into one conditioning vector per context token.
    let mut feats = Mat::zeros(n_ctx, c.hidden * c.target_layers.len());
    for t in 0..n_ctx {
        for (i, &l) in c.target_layers.iter().enumerate() {
            feats.row_mut(t)[i * c.hidden..][..c.hidden].copy_from_slice(layer_inputs[l].row(t));
        }
    }
    let mut ctx = matmul(g, "fc.weight", &feats)?;
    rms_norm(&mut ctx, &g.tensor_f32("enc.output_norm.weight")?, c.norm_eps);

    let freqs = rope_freqs(c.rope_base, d, None);
    let mut tokens = vec![c.mask_token; c.block];
    tokens[0] = anchor;
    let block_pos: Vec<usize> = (n_ctx..n_ctx + c.block).collect();
    let all_pos: Vec<usize> = (0..n_ctx + c.block).collect();
    let mut h = embed(target, &tokens)?;
    let mut last = None;
    for il in 0..c.layers {
        let p = format!("blk.{il}");
        let x = normed(g, &format!("{p}.attn_norm.weight"), &h, c.norm_eps)?;
        // The convolutions before and after a half of the layer.
        let around = |part: &str, x: &Mat| -> Result<(Mat, Option<(Mat, Vec<f32>)>)> {
            if c.mixing == Mixing::Bridge {
                return Ok((x.clone(), None));
            }
            let dynamic = matmul(g, &format!("{p}.{part}_conv_proj.weight"), x)?;
            let base = g.tensor_f32(&format!("{p}.{part}_conv_base"))?;
            Ok((dynamic_conv(c, x, &dynamic, &base, 0), Some((dynamic, base))))
        };
        let after = |y: Mat, conv: Option<(Mat, Vec<f32>)>| match conv {
            Some((dynamic, base)) => dynamic_conv(c, &y, &dynamic, &base, 1),
            None => y,
        };
        let (x, conv) = around("attn", &x)?;
        let mut q = matmul(g, &format!("{p}.attn_q.weight"), &x)?;
        // Keys and values come from the context features first, then the block itself.
        let kv = Mat { w: c.hidden, d: [ctx.d.as_slice(), &x.d].concat() };
        let mut k = matmul(g, &format!("{p}.attn_k.weight"), &kv)?;
        let v = matmul(g, &format!("{p}.attn_v.weight"), &kv)?;
        rms_norm(&mut q, &g.tensor_f32(&format!("{p}.attn_q_norm.weight"))?, c.norm_eps);
        rms_norm(&mut k, &g.tensor_f32(&format!("{p}.attn_k_norm.weight"))?, c.norm_eps);
        rope(&mut q, d, &block_pos, &freqs, false);
        rope(&mut k, d, &all_pos, &freqs, false);
        let causal = c.mixing == Mixing::Bridge;
        let a = attention(c.attn, &q, &k, &v, |t, p| !causal || p <= n_ctx + t);
        let y = matmul(g, &format!("{p}.attn_output.weight"), &a)?;
        h = h.add(&after(y, conv));

        let x = normed(g, &format!("{p}.ffn_norm.weight"), &h, c.norm_eps)?;
        let (x, conv) = around("ffn", &x)?;
        let y = swiglu(g, &p, &x, Activation::Silu)?;
        h = h.add(&after(y, conv));
        if c.mixing == Mixing::Bridge {
            last = Some(bridge(g, &p, &mut h, anchor)?);
        }
    }
    let size = |t: usize| 1.0 / (dot(h.row(t), h.row(t)) / c.hidden as f32 + c.norm_eps).sqrt();
    let sizes: Vec<f32> = (0..c.block).map(size).collect();
    let h = normed(g, "output_norm.weight", &h, c.norm_eps)?;
    let mut logits = matmul(target, t.head, &h)?;
    logits.d.iter_mut().for_each(|v| *v = shape_logit(t, *v));
    let gate = if last.is_none() { Some(matmul(g, "selector_hidden.weight", &h)?) } else { None };

    // Score every (previous candidate, candidate) pair.
    let table = |name: &str, id: u32| table_row(g, name, id);
    let mut out = Lattice { candidates: vec![], scores: vec![] };
    let mut previous = vec![anchor; c.top_k];
    for t in 1..c.block {
        let row = logits.row(t);
        let mut ids: Vec<u32> = (0..row.len() as u32).collect();
        ids.select_nth_unstable_by(c.top_k, |&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        ids.truncate(c.top_k);
        ids.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        let next = if last.is_none() { "selector_successor.weight" } else { "bridge_words.weight" };
        let next: Vec<_> = ids.iter().map(|&i| table(next, i)).collect::<Result<_>>()?;
        let mut scores = Vec::with_capacity(c.top_k * c.top_k);
        for &p in &previous {
            let cond = match (&last, &gate) {
                // The last message as it is if the token before is this one.
                (Some(l), _) => {
                    let new = message(l.own.row(t), &table("bridge_tokens.weight", p)?, &l.bias);
                    let size = sizes[t] * l.rms[t];
                    new.iter().zip(l.messages.row(t)).map(|(a, b)| (a - b) * size).collect()
                }
                (None, Some(gate)) => {
                    let mut cond = table("selector_predecessor.weight", p)?;
                    cond.iter_mut().zip(gate.row(t)).for_each(|(a, b)| *a *= b);
                    cond
                }
                _ => unreachable!("a drafter has one or the other"),
            };
            scores.extend(next.iter().zip(&ids).map(|(n, &i)| dot(n, &cond) + row[i as usize]));
        }
        previous.clone_from(&ids);
        out.candidates.push(ids);
        out.scores.push(scores);
    }
    Ok(out)
}

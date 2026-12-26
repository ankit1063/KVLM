//! Developer tool: how much quality does a smaller cache format cost, before it is written for the GPU?
//! `cachelab model.gguf text-file [context] [predictions]`
//!
//! Reads a text with half-float caches, squeezes the caches of the first `context` tokens through
//! a format on the CPU, reads on, and compares the predictions with those of the untouched caches.
use kvlm_core::{gguf::Gguf, gpu::*, tokenizer::Tokenizer};

#[derive(Clone, Copy, PartialEq)]
struct Format { bits: u32, mean: Mean, block: Block }

#[derive(Clone, Copy, PartialEq)]
enum Mean { Keep, All, Pairs(usize), Early }

/// Values per scale, a lowest value per block as well as a scale, and rotation first.
#[derive(Clone, Copy, PartialEq)]
struct Block { size: usize, affine: bool, rotate: bool }
const USUAL: Block = Block { size: 32, affine: false, rotate: true };

const Q8: Format = Format { bits: 8, mean: Mean::Keep, block: USUAL };
const Q4: Format = Format { bits: 4, mean: Mean::Keep, block: USUAL };
const M4: Format = Format { bits: 4, mean: Mean::All, block: USUAL };
const F16: Format = Format { bits: 16, mean: Mean::Keep, block: USUAL };

fn hadamard(v: &mut [f32]) {
    let mut s = 1;
    while s < v.len() {
        for i in (0..v.len()).filter(|i| i & s == 0) {
            let (a, b) = (v[i], v[i + s]);
            (v[i], v[i + s]) = ((a + b) * 0.5f32.sqrt(), (a - b) * 0.5f32.sqrt());
        }
        s *= 2;
    }
}

fn squeeze(v: &mut [f32], bits: u32, block: Block) {
    let levels = if bits == 8 { 127.0 } else { ((1 << (bits - 1)) - 1) as f32 };
    let rotate = bits < 8 && block.rotate;
    if rotate { hadamard(v); }
    for b in v.chunks_mut(block.size) {
        if block.affine {
            let low = b.iter().copied().fold(f32::MAX, f32::min);
            let s = (b.iter().copied().fold(f32::MIN, f32::max) - low) / (levels * 2.0 + 1.0);
            if s > 0.0 { for x in b { *x = ((*x - low) / s).round() * s + low; } }
        } else {
            let s = b.iter().fold(0f32, |m, x| m.max(x.abs())) / levels;
            if s > 0.0 { for x in b { *x = (*x / s).round().clamp(-levels, levels) * s; } }
        }
    }
    if rotate { hadamard(v); }
}

/// Turn the pairs (i, i + half) by the angle of `pos`, backwards with `sign` -1.
fn turn(v: &mut [f32], freqs: &[f32], pos: usize, sign: f64) {
    let half = v.len() / 2;
    for i in 0..half {
        let (s, c) = (sign * pos as f64 * freqs[i] as f64).sin_cos();
        let (a, b) = (v[i] as f64, v[i + half] as f64);
        (v[i], v[i + half]) = ((a * c - b * s) as f32, (a * s + b * c) as f32);
    }
}

/// `freqs` is empty for values, which are not turned.
fn apply(data: &mut [f32], f: Format, kv: usize, d: usize, freqs: &[f32]) {
    if f.bits == 16 { return; }
    let n = data.len() / kv / d;
    for h in 0..kv {
        let mut mean = vec![0f32; d];
        if f.mean != Mean::Keep {
            let until = if f.mean == Mean::Early { 256.min(n) } else { n };
            let mut sum = vec![0f64; d];
            for p in 1..until {
                let mut x = data[(p * kv + h) * d..][..d].to_vec();
                if !freqs.is_empty() { turn(&mut x, freqs, p, -1.0); }
                for (s, x) in sum.iter_mut().zip(x) { *s += x as f64; }
            }
            mean = sum.iter().map(|s| (s / (until - 1) as f64) as f32).collect();
            if let Mean::Pairs(k) = f.mean {
                let size = |i: usize| mean[i].hypot(mean[(i + d / 2) % d]);
                let mut order: Vec<usize> = (0..d / 2).collect();
                order.sort_by(|&a, &b| size(b).total_cmp(&size(a)));
                for &i in &order[k..] { mean[i] = 0.0; mean[i + d / 2] = 0.0; }
            }
        }
        for p in 0..n {
            let mut m = mean.clone();
            if !freqs.is_empty() { turn(&mut m, freqs, p, 1.0); }
            let x = &mut data[(p * kv + h) * d..][..d];
            for (x, m) in x.iter_mut().zip(&m) { *x -= m; }
            squeeze(x, f.bits, f.block);
            for (x, m) in x.iter_mut().zip(&m) { *x += m; }
        }
    }
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&a[0])?;
    let ids = Tokenizer::from_gguf(&g)?.encode(&std::fs::read_to_string(&a[1])?, false);
    let context: usize = a.get(2).map_or(2048, |s| s.parse().unwrap());
    let count: usize = a.get(3).map_or(200, |s| s.parse().unwrap());
    let step = 8;
    anyhow::ensure!(ids.len() > context + count * step, "the text has only {} tokens", ids.len());
    let gpu = Gpu::new(None)?;
    let mut m = GpuModel::load(gpu.clone(), &g, None, KvPrecision::F16, |_| {})?;
    m.reserve(ids.len() + 64)?;
    m.write_seen(&vec![0; m.cfg.vocab.div_ceil(32)]);
    let feed = |m: &GpuModel, past: usize, n: usize, sample: bool| {
        m.write_state(StateHead { past: past as u32, n: n as u32, penalty: 1.0, ..Default::default() }, &ids[past..past + n]);
        let mut e = gpu.device.create_command_encoder(&Default::default());
        m.record(&mut e, Pass::Prompt { n, sample });
        gpu.queue.submit([e.finish()]);
    };
    for past in (0..context).step_by(256) { feed(&m, past, 256.min(context - past), false); }
    let (kv, d) = (m.cfg.attn.kv_heads, m.cfg.attn.head_dim);
    let bytes = (context * kv * d * 2) as u64;
    let layers: Vec<usize> = (0..64).filter(|&i| i < m.cfg.layers.len() && m.cache_buffers(i).is_some()).collect();
    let floats = |b: Vec<u8>| -> Vec<f32> { b.chunks(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect() };
    let mut clean = vec![];
    for &i in &layers {
        let (k, v) = m.cache_buffers(i).unwrap();
        clean.push((floats(m.read(k, 0, bytes)?), floats(m.read(v, 0, bytes)?)));
    }
    let freqs = m.cfg.rope.clone();
    let k = |bits, mean, size, affine, rotate| Format { bits, mean, block: Block { size, affine, rotate } };
    let list = [("f16", F16, F16), ("k8 v4", Q8, Q4), ("k4 now", Q4, Q4),
        ("k4 affine 32", k(4, Mean::Keep, 32, true, true), Q4), ("k4 affine 16", k(4, Mean::Keep, 16, true, true), Q4),
        ("k4 affine 32, not rotated", k(4, Mean::Keep, 32, true, false), Q4), ("k4 affine 16, not rotated", k(4, Mean::Keep, 16, true, false), Q4),
        ("k4 mean, affine 32", k(4, Mean::All, 32, true, true), Q4), ("k4 v4, means removed", M4, M4), ("k4 mean of 4 pairs", k(4, Mean::Pairs(4), 32, false, true), Q4),
        ("k4 early mean", k(4, Mean::Early, 32, false, true), Q4), ("k5", k(5, Mean::Keep, 32, false, true), Q4), ("k6", k(6, Mean::Keep, 32, false, true), Q4)];
    let mut base: Vec<Vec<f32>> = vec![];
    println!("{:<32} perplexity   KL       same top token", "format");
    for (name, fk, fv) in list {
        for (&i, (k, v)) in layers.iter().zip(&clean) {
            let (bk, bv) = m.cache_buffers(i).unwrap();
            let (mut k, mut v) = (k.clone(), v.clone());
            std::thread::scope(|s| { s.spawn(|| apply(&mut k, fk, kv, d, &freqs)); apply(&mut v, fv, kv, d, &[]); });
            for (b, x) in [(bk, k), (bv, v)] {
                let x: Vec<u8> = x.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect();
                gpu.queue.write_buffer(b, 0, &x);
            }
        }
        let (mut nll, mut kl, mut same) = (0.0, 0.0, 0);
        for n in 0..count {
            feed(&m, context + n * step, step, true);
            let l = m.read_logits()?;
            let max = l.iter().copied().fold(f32::MIN, f32::max) as f64;
            let sum = max + l.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln();
            let l: Vec<f32> = l.iter().map(|v| (*v as f64 - sum) as f32).collect();
            nll -= l[ids[context + (n + 1) * step] as usize] as f64;
            if base.len() == n { base.push(l.clone()); }
            kl += base[n].iter().zip(&l).map(|(p, q)| (*p as f64).exp() * (*p - *q) as f64).sum::<f64>();
            let best = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]));
            same += (best(&base[n]) == best(&l)) as usize;
        }
        println!("{name:<32} {:>8.3}  {:>8.5}  {:>5.1}%", (nll / count as f64).exp(), kl / count as f64, 100.0 * same as f64 / count as f64);
    }
    Ok(())
}

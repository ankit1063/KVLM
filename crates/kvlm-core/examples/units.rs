//! Developer tool: do the matrix units change what the model predicts?
//! `units model.gguf text-file [batch] [f16|q8|q4]`
//!
//! Reads a text with and without them and compares the predictions after every batch. For scale
//! it also compares two batch sizes without them, which only differ in how sums are rounded.
use kvlm_core::{gguf::Gguf, gpu::*, tokenizer::Tokenizer};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&a[0])?;
    let ids = Tokenizer::from_gguf(&g)?.encode(&std::fs::read_to_string(&a[1])?, false);
    let batch: usize = a.get(2).map_or(128, |s| s.parse().unwrap());
    let kv = match a.get(3).map(String::as_str) {
        Some("f16") => KvPrecision::F16,
        Some("q4") => KvPrecision::Q4,
        Some("mixed") => KvPrecision::Mixed,
        _ => KvPrecision::Q8,
    };
    // Up to 16 tokens, and a divisor of `batch`.
    let small = 1 << batch.trailing_zeros().min(4);
    let rows = ids.len().saturating_sub(1) / batch;
    // Log-probabilities after every `batch` tokens.
    let run = |units: bool, step: usize| -> anyhow::Result<Vec<Vec<f64>>> {
        // SAFETY: nothing else runs yet.
        unsafe { std::env::set_var("KVLM_MATRIX_UNITS", if units { "1" } else { "0" }) };
        let gpu = Gpu::new(None)?;
        anyhow::ensure!(gpu.matrix_units == units, "this GPU has no matrix units KVLM can use");
        let mut m = GpuModel::load(gpu.clone(), &g, None, kv, |_| {})?;
        m.reserve(ids.len() + 64)?;
        m.write_seen(&vec![0; m.cfg.vocab.div_ceil(32)]);
        let mut out = vec![];
        let start = std::time::Instant::now();
        for (i, c) in ids[..rows * batch].chunks(step).enumerate() {
            m.write_state(StateHead { past: (i * step) as u32, n: c.len() as u32, penalty: 1.0, ..Default::default() }, c);
            let mut e = gpu.device.create_command_encoder(&Default::default());
            m.record(&mut e, Pass::Prompt { n: c.len(), sample: true });
            gpu.queue.submit([e.finish()]);
            if (i * step + c.len()) % batch == 0 {
                let l = m.read_logits()?;
                let max = l.iter().copied().fold(f32::MIN, f32::max) as f64;
                let sum = max + l.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln();
                out.push(l.iter().map(|v| *v as f64 - sum).collect());
            }
        }
        println!("units {units}, batches of {step}: {} tokens in {:.2} s", rows * batch, start.elapsed().as_secs_f64());
        Ok(out)
    };
    let (off, on, other) = (run(false, batch)?, run(true, batch)?, run(false, small)?);
    let best = |r: &[f64]| (0..r.len()).max_by(|&a, &b| r[a].total_cmp(&r[b]));
    let loss = |x: &[Vec<f64>]| -x.iter().enumerate().map(|(i, r)| r[ids[(i + 1) * batch] as usize]).sum::<f64>() / rows as f64;
    println!("{rows} predictions. Loss: integer kernels {:.4}, matrix units {:.4}, batches of {small} {:.4}", loss(&off), loss(&on), loss(&other));
    for (name, x) in [("matrix units", &on), ("small batches", &other)] {
        let kl: Vec<f64> = off.iter().zip(x).map(|(p, q)| p.iter().zip(q).map(|(p, q)| p.exp() * (p - q)).sum()).collect();
        let same = off.iter().zip(x).filter(|(p, q)| best(p) == best(q)).count();
        println!(
            "{name:<14} against integer kernels: KL {:.5} on average, {:.4} at most, same top token {:.1}%",
            kl.iter().sum::<f64>() / rows as f64, kl.iter().copied().fold(0.0, f64::max), 100.0 * same as f64 / rows as f64
        );
    }
    Ok(())
}

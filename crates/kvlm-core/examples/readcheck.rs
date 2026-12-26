//! Developer tool: does another way to read prompts change what the model predicts?
//! `readcheck model.gguf text-file context predictions reference-file`
//!
//! Reads a text and stores the predictions along the rest of it. If the file exists already, it
//! compares with that instead. Switch kernels with the environment between the two runs.
use kvlm_core::{gguf::Gguf, gpu::*, tokenizer::Tokenizer};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&a[0])?;
    let ids = Tokenizer::from_gguf(&g)?.encode(&std::fs::read_to_string(&a[1])?, false);
    let (context, count): (usize, usize) = (a[2].parse()?, a[3].parse()?);
    let step = 8;
    anyhow::ensure!(ids.len() > context + count * step, "the text has only {} tokens", ids.len());
    let gpu = Gpu::new(None)?;
    let mut m = GpuModel::load(gpu.clone(), &g, None, KvPrecision::Q8, |_| {})?;
    m.reserve(context + count * step + 320)?;
    m.write_seen(&vec![0; m.cfg.vocab.div_ceil(32)]);
    let feed = |past: usize, n: usize, sample: bool| {
        m.write_state(StateHead { past: past as u32, n: n as u32, penalty: 1.0, ..Default::default() }, &ids[past..past + n]);
        let mut e = gpu.device.create_command_encoder(&Default::default());
        m.record(&mut e, Pass::Prompt { n, sample });
        gpu.queue.submit([e.finish()]);
    };
    for past in (0..context).step_by(256) { feed(past, 256.min(context - past), false); }
    let old = std::fs::read(&a[4]).ok();
    let mut all = vec![];
    let (mut nll, mut kl, mut same) = (0.0, 0.0, 0);
    for n in 0..count {
        feed(context + n * step, step, true);
        let l = m.read_logits()?;
        let max = l.iter().copied().fold(f32::MIN, f32::max) as f64;
        let sum = max + l.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln();
        let l: Vec<f32> = l.iter().map(|v| (*v as f64 - sum) as f32).collect();
        nll -= l[ids[context + (n + 1) * step] as usize] as f64;
        if let Some(old) = &old {
            let old: Vec<f32> = old[n * l.len() * 4..][..l.len() * 4].chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            kl += old.iter().zip(&l).map(|(p, q)| (*p as f64).exp() * (*p - *q) as f64).sum::<f64>();
            let best = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]));
            same += (best(&old) == best(&l)) as usize;
        } else {
            all.extend(l.iter().flat_map(|v| v.to_le_bytes()));
        }
    }
    let count = count as f64;
    print!("perplexity {:.4}", (nll / count).exp());
    match old {
        Some(_) => println!("  KL {:.6}  same top token {:.1}%", kl / count, 100.0 * same as f64 / count),
        None => { std::fs::write(&a[4], all)?; println!("  stored") }
    }
    Ok(())
}

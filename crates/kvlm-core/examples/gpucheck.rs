//! Developer tool: compare the GPU's logits with the CPU reference, then profile the kernels.
//! `cargo run --release --example gpucheck -- model.gguf [draft.gguf|-] [gpu index] [f16|q8|q4] [context length]`
use kvlm_core::{config::{DraftConfig, ModelConfig}, gguf::Gguf, gpu::*, reference, tokenizer::Tokenizer};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    for d in list_devices() {
        println!("{} {} ({})", d.index, d.name, d.backend);
    }
    let gpu = Gpu::new(a.get(2).map(|s| s.parse().unwrap()))?;
    println!("using {} ({}), subgroups {}..{}", gpu.info.name, gpu.info.backend, gpu.info.subgroup_min_size, gpu.info.subgroup_max_size);
    let kv = match a.get(3).map(String::as_str) {
        Some("q8") => KvPrecision::Q8,
        Some("q4") => KvPrecision::Q4,
        Some("mixed") => KvPrecision::Mixed,
        _ => KvPrecision::F16,
    };
    let past: usize = a.get(4).map_or(0, |s| s.parse().unwrap());
    let g = Gguf::open(&a[0])?;
    let d = a.get(1).filter(|p| *p != "-").map(Gguf::open).transpose()?;
    let t = std::time::Instant::now();
    let mut m = GpuModel::load(gpu.clone(), &g, d.as_ref(), kv, |_| {})?;
    gpu.wait()?;
    println!("loaded in {:.1}s, {:?}", t.elapsed().as_secs_f32(), gpu.memory());
    let tok = Tokenizer::from_gguf(&g)?;
    let ids: Vec<u32> = tok.bos.into_iter().chain(tok.encode("The capital of France is", false)).collect();
    let cfg = ModelConfig::from_gguf(&g)?;
    // The reference does not know loops. Their numbers were compared with a separate program.
    let want = match cfg.looped {
        Some(_) => vec![f32::NAN; tok.vocab()],
        None => reference::forward(&g, &cfg, &ids)?.logits.row(ids.len() - 1).to_vec(),
    };
    let step = |m: &GpuModel, p| {
        let mut e = gpu.device.create_command_encoder(&Default::default());
        m.record(&mut e, p);
        gpu.queue.submit([e.finish()]);
    };
    m.write_state(StateHead { n: ids.len() as u32, penalty: 1.0, ..Default::default() }, &ids);
    step(&m, Pass::Prompt { n: ids.len(), sample: true });
    let raw = m.read_candidates(1)?;
    for (id, logit) in raw[0].iter().take(8) {
        println!("{id:>7} gpu {logit:>8.4} cpu {:>8.4} {:?}", want[*id as usize], tok.decode(&[*id]));
    }
    if let Some(d) = &d {
        // What the drafter proposes, given the same start.
        let dc = DraftConfig::from_gguf(d, &cfg)?;
        let out = reference::forward(&g, &cfg, &ids)?;
        let first = raw[0][0].0;
        let l = reference::draft(&g, &cfg, d, &dc, &out.layer_inputs, first)?;
        m.write_state(StateHead { past: ids.len() as u32, n: 1, penalty: 1.0, ..Default::default() }, &[first]);
        step(&m, Pass::Draft);
        let raw = m.read_candidates(dc.block.div_ceil(4))?.concat();
        // Pairs that both have, by their difference from the best one of the place.
        let scores = m.read_pair_scores()?;
        let (mut worst, mut sum, mut pairs, mut spread) = (0f32, 0f32, 0, 0f32);
        for t in 2..dc.block {
            let find = |t: usize, id: u32| l.candidates[t - 1].iter().position(|&c| c == id);
            for (i, a) in raw[(t - 1) * 16..][..16].iter().enumerate() {
                for (j, b) in raw[t * 16..][..16].iter().enumerate() {
                    if let (Some(x), Some(y)) = (find(t - 1, a.0), find(t, b.0)) {
                        let (gpu, cpu) = (scores[t * 256 + i * 16 + j], l.scores[t - 1][x * 16 + y]);
                        worst = worst.max((gpu - cpu).abs());
                        sum += (gpu - cpu).abs();
                        spread += (cpu - l.scores[t - 1][y]).abs();
                        pairs += 1;
                    }
                }
            }
        }
        println!("  {pairs} pair scores: differ by {:.4} on average, {worst:.4} at most; the token before moves them by {:.4}", sum / pairs as f32, spread / pairs as f32);
        for t in 1..dc.block {
            let g: Vec<_> = raw[t * 16..][..16].iter().collect();
            let same = g.iter().filter(|c| l.candidates[t - 1].contains(&c.0)).count();
            println!("  place {t}: {same} of 16 candidates agree, best gpu {:?} cpu {}", g[0], l.candidates[t - 1][0]);
        }
        println!("draft gpu {:?}\ndraft cpu {:?}", m.read_draft()?, l.best_path());
    }
    m.reserve(past + 256)?;
    for p in [Pass::Decode, Pass::Draft, Pass::Speculate, Pass::Prompt { n: 2, sample: true }, Pass::Prompt { n: 4, sample: true }, Pass::Prompt { n: 8, sample: true }, Pass::Prompt { n: 16, sample: true }, Pass::Prompt { n: 256, sample: false }] {
        if p == Pass::Draft && !m.has_draft() { continue; }
        let n = if let Pass::Prompt { n, .. } = p { n } else { 1 };
        m.write_state(StateHead { past: past as u32, n: n as u32, penalty: 1.0, ..Default::default() }, &vec![5; n]);
        m.profile(p)?;
        let prof = m.profile(p)?;
        println!("\n{p:?}: {:.2} ms on the GPU", prof.iter().map(|x| x.1).sum::<f64>() / 1000.0);
        for (l, us, n) in prof.iter().take(12) {
            println!("  {l:<12} {us:>8.0} us  x{n}");
        }
        let t = std::time::Instant::now();
        let reps = 20;
        for _ in 0..reps {
            m.write_state(StateHead { past: past as u32, n: n as u32, penalty: 1.0, ..Default::default() }, &vec![5; n]);
            step(&m, p);
        }
        gpu.wait()?;
        println!("  wall {:.2} ms per step", t.elapsed().as_secs_f64() * 1000.0 / reps as f64);
    }
    Ok(())
}

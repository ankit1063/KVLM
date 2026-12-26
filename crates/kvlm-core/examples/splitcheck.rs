//! Compare a model that is split between card and processor with the same one on the card alone:
//! `splitcheck model.gguf draft.gguf|- layers-on-the-card [lengths...]`

use kvlm_core::*;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let lengths: Vec<usize> = a[3..].iter().map(|n| n.parse().unwrap()).collect();
    let load = |layers: Option<&str>, visits: &str| {
        // SAFETY: no other thread runs yet or any more.
        unsafe {
            match layers {
                Some(n) => std::env::set_var("KVLM_GPU_LAYERS", n),
                None => std::env::remove_var("KVLM_GPU_LAYERS"),
            }
            std::env::set_var("KVLM_VISITS", visits);
        }
        let draft = (a[1] != "-").then(|| a[1].clone().into());
        let kv = match std::env::var("KV").as_deref() {
            Ok("f16") => KvPrecision::F16,
            Ok("mixed") => KvPrecision::Mixed,
            Ok("q4") => KvPrecision::Q4,
            _ => KvPrecision::Q8,
        };
        Engine::load(&EngineOptions { model: a[0].clone().into(), draft, kv, ..Default::default() }, |_| {})
    };
    let mut all: Vec<Vec<Vec<(u32, f32)>>> = vec![];
    for (name, layers, visits) in [("card", None, "1"), ("split", Some(&a[2][..]), "0"), ("split, visits", Some(&a[2][..]), "1")] {
        let mut e = load(layers, visits)?;
        let mut rows = vec![];
        for &n in &lengths {
            // Two turns, so that the second one starts in the middle.
            for part in [n / 3, n] {
                let ids: Vec<u32> = (0..part as u32).map(|i| (i * 7919 + i / 50) % 250).collect();
                if part < n { e.reset(); }
                let p = GenParams { max_tokens: 1, sampling: SamplingParams::greedy(), ..Default::default() };
                let s = e.generate(&ids, &p, |_| true)?;
                println!("{name}: {part} tokens, {} reused, {:.0} tokens/s", s.cached_tokens, s.prompt_speed());
                rows.push(e.model().read_candidates(1)?.swap_remove(0));
            }
        }
        all.push(rows);
        // A turn that goes on after a reply, against the same text read at once.
        let mut ids: Vec<u32> = (0..500).map(|i| (i * 7919 + i / 50) % 250).collect();
        let mut p = GenParams { max_tokens: 100, sampling: SamplingParams::greedy(), ignore_eos: true, ..Default::default() };
        let mut out = vec![];
        e.reset();
        e.generate(&ids, &p, |ev| { if let Event::Tokens { ids, .. } = ev { out.extend_from_slice(ids) } true })?;
        ids.extend(out.iter().copied().chain((0..70).map(|i| i * 31 % 250)));
        p.max_tokens = 1;
        let s = e.generate(&ids, &p, |_| true)?;
        let warm = e.model().read_candidates(1)?.swap_remove(0);
        e.reset();
        e.generate(&ids, &p, |_| true)?;
        let cold = e.model().read_candidates(1)?.swap_remove(0);
        let gaps: Vec<f32> = warm.iter().filter_map(|c| cold.iter().find(|w| w.0 == c.0).map(|w| (w.1 - c.1).abs())).collect();
        println!("{name}: second turn reused {} of {}: {} of 64 candidates, largest difference {:.4}", s.cached_tokens, ids.len(), gaps.len(), gaps.iter().fold(0f32, |m, v| m.max(*v)));
    }
    for (name, rows) in ["split", "split, visits"].iter().zip(&all[1..]) {
        for (i, (row, want)) in rows.iter().zip(&all[0]).enumerate() {
            let found: Vec<f32> = row.iter().filter_map(|c| want.iter().find(|w| w.0 == c.0).map(|w| (w.1 - c.1).abs())).collect();
            let worst = found.iter().fold(0f32, |m, v| m.max(*v));
            println!("{name}, prompt {i}: {} of {} candidates, largest difference {worst:.4}, spread {:.2}", found.len(), want.len(), want[0].1 - want[63].1);
        }
    }
    Ok(())
}

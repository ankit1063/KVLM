//! Developer tool: end-to-end checks on a real model.
//! `cargo run --release --example selftest -- model.gguf draft.gguf|- text-file [gpu]`
//!
//! 1. Speculative and plain greedy decoding produce the same tokens.
//! 2. A second turn that reuses the cache matches one computed from scratch.
//! 3. What the smaller KV formats cost in quality, on a long text.
use kvlm_core::{chat::*, gpu::*, *};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let text = std::fs::read_to_string(&a[2])?;
    let load = |kv| {
        Engine::load(
            &EngineOptions { model: a[0].clone().into(), draft: (a[1] != "-").then(|| a[1].clone().into()), device: a.get(3).map(|s| s.parse().unwrap()), kv, prompts: None },
            |_| {},
        )
    };
    let run = |e: &mut Engine, ids: &[u32], speculation, max_tokens| -> anyhow::Result<(Vec<u32>, GenStats)> {
        let mut out = vec![];
        let p = GenParams { max_tokens, speculation, sampling: SamplingParams::greedy(), skim: false, ignore_eos: false, copy_drafts: true };
        let s = e.generate(ids, &p, |ev| { if let Event::Tokens { ids, .. } = ev { out.extend_from_slice(ids) } true })?;
        Ok((out, s))
    };
    let long: String = text.chars().take(9000).collect();
    let prompts = [
        "What is the capital of Japan?".to_string(),
        "Write a SQL query for the ten best customers by revenue.".into(),
        "Explain how a transformer's KV cache works, step by step.".into(),
        "Erzähle eine kurze Geschichte über einen Fuchs.".into(),
        "If 3x + 7 = 31, what is x squared?".into(),
        format!("Repeat this text word for word:\n\n{}", text.chars().take(600).collect::<String>()),
        format!("Summarise this document in five bullet points:\n\n{long}"),
    ];
    let mut kls: Vec<(KvPrecision, f64, f64, f64)> = vec![];
    let mut base: Vec<Vec<f32>> = vec![];
    for kv in [KvPrecision::F16, KvPrecision::Q8, KvPrecision::Mixed, KvPrecision::Q4] {
        let mut e = load(kv)?;
        let mut same = 0;
        // Large models take long.
        let most = if e.model().first_layer() > 0 { 60 } else { 250 };
        let (mut tok, mut sec, mut rounds, mut acc) = (0, 0.0, 0, 0);
        for p in &prompts {
            let ids = build_prompt(&e.tokenizer, &[Message::new(Role::User, p.as_str())], true)?;
            e.reset();
            let (plain, _) = run(&mut e, &ids, Speculation::Off, most)?;
            e.reset();
            let (spec, s) = run(&mut e, &ids, Speculation::Always, most)?;
            let agree = plain.iter().zip(&spec).take_while(|(a, b)| a == b).count();
            if plain == spec { same += 1 } else { println!("  {kv:?} differs after {agree} of {} tokens: {:.40}", plain.len(), p); }
            tok += s.generated; sec += s.decode_seconds; rounds += s.rounds; acc += s.accepted;
            // Second turn, reusing the cache and then from scratch.
            let reply = e.tokenizer.decode(&spec);
            let reply = reply.rsplit("</think>").next().unwrap().trim().to_owned();
            let turn = [Message::new(Role::User, p.as_str()), Message::new(Role::Assistant, reply), Message::new(Role::User, "Say that again in one sentence.")];
            let ids = build_prompt(&e.tokenizer, &turn, true)?;
            let (warm, s) = run(&mut e, &ids, Speculation::Adaptive, 60)?;
            e.reset();
            let (cold, _) = run(&mut e, &ids, Speculation::Adaptive, 60)?;
            if warm != cold {
                let at = warm.iter().zip(&cold).take_while(|(a, b)| a == b).count();
                println!("  {kv:?} second turn: reused {} of {}, differs after {at} of {}", s.cached_tokens, s.prompt_tokens, cold.len());
            } else { println!("  {kv:?} second turn ok, reused {} of {}", s.cached_tokens, s.prompt_tokens); }
        }
        println!("{kv:?}: {same}/{} prompts identical with speculation, {:.0} tok/s, {:.2} tokens per round, KV {} MB",
            prompts.len(), tok as f64 / sec, 1.0 + acc as f64 / rounds.max(1) as f64, e.gpu().memory().kv_cache >> 20);

        if e.model().first_layer() > 0 {
            continue; // Scoring talks to the card alone.
        }
        // Quality: next-token loss on the document, and KL divergence from the f16 cache.
        let ids: Vec<u32> = e.tokenizer.encode(&text, false).into_iter().take(1400).collect();
        let m = e.model();
        m.write_seen(&vec![0; m.cfg.vocab.div_ceil(32)]);
        let (mut nll, mut kl, mut top1, mut n) = (0.0f64, 0.0f64, 0, 0);
        let mut done = 0;
        while done < ids.len() - 1 {
            // Score every 4th position once there is a long context to look at.
            let step = if done < 400 { 200 } else { 4.min(ids.len() - 1 - done) };
            m.write_state(StateHead { past: done as u32, n: step as u32, penalty: 1.0, ..Default::default() }, &ids[done..done + step]);
            let mut enc = m.gpu.device.create_command_encoder(&Default::default());
            m.record(&mut enc, Pass::Prompt { n: step, sample: true });
            m.gpu.queue.submit([enc.finish()]);
            done += step;
            if done < 400 { continue; }
            let l = m.read_logits()?;
            let max = l.iter().copied().fold(f32::MIN, f32::max);
            let lse = max as f64 + l.iter().map(|v| ((v - max) as f64).exp()).sum::<f64>().ln();
            nll += lse - l[ids[done] as usize] as f64;
            let lp: Vec<f32> = l.iter().map(|v| (*v as f64 - lse) as f32).collect();
            if kv == KvPrecision::F16 { base.push(lp.clone()); }
            let b = &base[n];
            kl += b.iter().zip(&lp).map(|(p, q)| (*p as f64).exp() * (*p - *q) as f64).sum::<f64>();
            let arg = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]));
            top1 += (arg(b) == arg(&lp)) as usize;
            n += 1;
        }
        kls.push((kv, (nll / n as f64).exp(), kl / n as f64, top1 as f64 / n as f64));
    }
    println!("\nformat  perplexity  KL from f16  same top token");
    for (kv, ppl, kl, t) in kls { println!("{kv:?}  {ppl:>9.4}  {kl:>10.5}  {:>6.1}%", t * 100.0); }
    Ok(())
}

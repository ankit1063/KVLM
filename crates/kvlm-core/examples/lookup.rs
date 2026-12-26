//! Research tool: what would copying drafts from earlier text save, next to DFlash 2?
//! `lookup model.gguf draft.gguf text-file`
//!
//! First measures both, then replays real greedy replies. A round that copies costs only the check; a DFlash 2 round also
//! pays for the drafter. Where the replay reaches a position no real round started at, the DFlash 2
//! round is assumed to end where the real one did, which understates the gain from copying.
use kvlm_core::{chat::*, gpu::*, *};

const CHECK_MS: f64 = 6.4;
const ROUND_MS: f64 = 8.9;

/// Longest earlier occurrence of the end of `h`; returns its length and where it continues.
fn find(h: &[u32], least: usize) -> Option<(usize, usize)> {
    let n = h.len();
    let mut best = None;
    for e in (1..n).rev() {
        let len = (0..e.min(32)).take_while(|&i| h[e - 1 - i] == h[n - 1 - i]).count();
        if len >= least && best.is_none_or(|(l, _)| len > l) {
            best = Some((len, e));
        }
    }
    best
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let text = std::fs::read_to_string(&a[2])?;
    let mut e = Engine::load(
        &EngineOptions { model: a[0].clone().into(), draft: Some(a[1].clone().into()), device: None, kv: KvPrecision::Q8, prompts: None },
        |_| {},
    )?;
    let code: String = include_str!("../src/sampler.rs").chars().take(3000).collect();
    let part: String = text.chars().take(2500).collect();
    let prompts = [
        ("edit code", format!("Rename the struct field `temperature` to `heat` everywhere and return the whole file, nothing else.\n\n```rust\n{code}\n```")),
        ("fix text", format!("Correct any spelling mistakes and return the full text, nothing else.\n\n{part}")),
        ("quote", format!("Quote the three most important sentences word for word.\n\n{part}")),
        ("summarise", format!("Summarise this in five bullet points.\n\n{part}")),
        ("json", "Give me 12 planets and moons as a JSON array of objects with name, type, radius_km and has_atmosphere.".into()),
        ("write code", "Write a Python class for a bank account with deposit, withdraw, transfer and history.".into()),
        ("explain", "Explain how rainbows form.".into()),
        ("story", "Write a short story about a fox who learns to sail.".into()),
    ];
    println!("{:<12}{:>7}{:>10}{:>10}{:>8}{:>8}  same text", "task", "tokens", "DFlash 2", "+ copies", "gain", "copied");
    let greedy = |copy_drafts, speculation| GenParams { max_tokens: 500, speculation, sampling: SamplingParams::greedy(), skim: false, ignore_eos: false, copy_drafts };
    for (name, p) in &prompts {
        let ids = build_prompt(&e.tokenizer, &[Message::new(Role::User, p.as_str())], false)?;
        let mut best = [0f64; 2];
        let mut texts: [Vec<u32>; 2] = Default::default();
        let mut share = 0.0;
        for i in 0..6 {
            let copy = i % 2;
            e.reset();
            let mut out = vec![];
            let s = e.generate(&ids, &greedy(copy == 1, Speculation::Adaptive), |ev| {
                if let Event::Tokens { ids, .. } = ev { out.extend_from_slice(ids) }
                true
            })?;
            best[copy] = best[copy].max(s.decode_speed());
            if copy == 1 { share = s.copied as f64 / s.rounds.max(1) as f64 }
            texts[copy] = out;
        }
        println!("{name:<12}{:>7}{:>10.0}{:>10.0}{:>7.0}%{:>7.0}%  {}", texts[0].len(), best[0], best[1], (best[1] / best[0] - 1.0) * 100.0, share * 100.0, texts[0] == texts[1]);
    }
    println!();
    println!("{:<12}{:>7}{:>9} | ms per token with copies from matches of at least 8-8, 12-12, 8-32, 4-16, 4-32 tokens", "task", "tokens", "DFlash 2");
    for (name, p) in &prompts {
        let ids = build_prompt(&e.tokenizer, &[Message::new(Role::User, p.as_str())], false)?;
        e.reset();
        let (mut out, mut ends) = (vec![], vec![]);
        let g = greedy(false, Speculation::Always);
        e.generate(&ids, &g, |ev| {
            if let Event::Tokens { ids, .. } = ev {
                out.extend_from_slice(ids);
                ends.push(out.len());
            }
            true
        })?;
        let n = out.len();
        let rounds = ends.len() - 1;
        print!("{name:<12}{n:>7}{:>9.2} |", rounds as f64 * ROUND_MS / n as f64);
        let all = [ids.as_slice(), &out].concat();
        for (low, high) in [(8, 8), (12, 12), (8, 32), (4, 16), (4, 32)] {
            let mut least = low;
            let (mut at, mut ms, mut copies, mut copied) = (1, 0.0, 0, 0);
            while at < n {
                let h = &all[..ids.len() + at];
                if let Some((_, from)) = find(h, least) {
                    // The copy may run into tokens it is itself producing.
                    let ok = (0..15).take_while(|&i| from + i < h.len() && at + i < n && all[from + i] == out[at + i]).count();
                    at += ok + 1;
                    ms += CHECK_MS;
                    // After a poor copy, ask for a longer match until one works out.
                    least = if ok < 5 { high } else { low };
                    copies += 1;
                    copied += ok;
                } else {
                    at = *ends.iter().find(|&&e| e > at).unwrap();
                    ms += ROUND_MS;
                }
            }
            print!("{:>7.2} ({copies:>3} x {:>4.1})", ms / n as f64, copied as f64 / copies.max(1) as f64);
        }
        println!();
    }
    Ok(())
}

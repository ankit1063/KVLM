//! Developer tool: `cargo run --release --example rounds -- model.gguf draft.gguf|- prompts.txt line [runs] [max]`
//!
//! Answers one prompt several times and shows how the times of the rounds scatter.
use kvlm_core::{chat::*, *};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, or: usize| a.get(i).map_or(or, |s| s.parse().unwrap());
    let draft = (a[1] != "-").then(|| a[1].clone().into());
    let options = EngineOptions { model: a[0].clone().into(), draft, device: None, kv: KvPrecision::Q8, prompts: None };
    let mut e = Engine::load(&options, |_| {})?;
    let file = std::fs::read_to_string(&a[2])?;
    let text = file.lines().filter(|l| !l.trim().is_empty()).nth(number(3, 0)).unwrap().replace("\\n", "\n");
    let prompt = build_prompt(&e.tokenizer, &[Message::new(Role::User, text)], true)?;
    for _ in 0..number(4, 10) {
        e.reset();
        let params = GenParams { max_tokens: number(5, 384), sampling: SamplingParams::greedy(), ..Default::default() };
        let (mut mark, mut times) = (None::<Instant>, vec![]);
        let stats = e.generate(&prompt, &params, |ev| {
            if let Event::Tokens { .. } = ev {
                times.extend(mark.replace(Instant::now()).map(|m| m.elapsed().as_secs_f64() * 1e3));
            }
            true
        })?;
        times.sort_by(f64::total_cmp);
        let at = |share: f64| times[((times.len() - 1) as f64 * share) as usize];
        println!(
            "{:5.0} tok/s, {} rounds x {:.2}, {} plain; ms per step: 5% {:.2}, 25% {:.2}, 50% {:.2}, 75% {:.2}, 95% {:.2}, most {:.1}",
            stats.decode_speed(), stats.rounds, stats.tokens_per_round(), stats.plain_steps,
            at(0.05), at(0.25), at(0.5), at(0.75), at(0.95), at(1.0)
        );
    }
    Ok(())
}

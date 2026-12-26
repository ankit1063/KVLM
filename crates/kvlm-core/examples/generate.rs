//! Developer tool: `cargo run --release --example generate -- model.gguf draft.gguf|- "prompt" [off|always|adaptive] [max] [f16|q8|mixed|q4] [greedy|sample] [gpu] [skim]`
use kvlm_core::{chat::*, tokenizer::StreamDecoder, *};
use std::io::Write;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize| a.get(i).map(String::as_str).unwrap_or("");
    let mut e = Engine::load(
        &EngineOptions {
            model: a[0].clone().into(),
            draft: (a[1] != "-").then(|| a[1].clone().into()),
            device: a.get(7).map(|s| s.parse().unwrap()),
            kv: match arg(5) { "f16" => KvPrecision::F16, "q4" => KvPrecision::Q4, "mixed" => KvPrecision::Mixed, _ => KvPrecision::Q8 },
            prompts: None,
        },
        |_| {},
    )?;
    // `@file` reads the prompt from a file.
    let text = a[2].strip_prefix('@').map_or(Ok(a[2].clone()), std::fs::read_to_string)?;
    let prompt = build_prompt(&e.tokenizer, &[Message::new(Role::User, text)], true)?;
    let params = GenParams {
        max_tokens: arg(4).parse().unwrap_or(256),
        speculation: match arg(3) { "off" => Speculation::Off, "always" => Speculation::Always, _ => Speculation::Adaptive },
        sampling: if arg(6) == "sample" { SamplingParams::default() } else { SamplingParams::greedy() },
        ignore_eos: false,
        skim: arg(8) == "skim",
        copy_drafts: true,
    };
    let mut all = vec![];
    let stats = e.generate(&prompt, &params, |ev| {
        if let Event::Tokens { ids, .. } = ev { all.extend_from_slice(ids); }
        true
    })?;
    let mut dec = StreamDecoder::default();
    let text: String = all.iter().map(|&t| dec.push(e.tokenizer.piece(t))).collect();
    std::io::stdout().write_all(text.as_bytes())?;
    println!("\n---\ncache {:?}, {} MB on the GPU", e.kv_precision(), stats.memory.total() >> 20);
    println!("{} prompt tok ({:?} skimmed) at {:.0}/s, {} tok at {:.1}/s, {} rounds x {:.2}, {} plain, {:?} {:?}",
        stats.prompt_tokens, stats.skimmed_to, stats.prompt_speed(), stats.generated, stats.decode_speed(), stats.rounds,
        stats.tokens_per_round(), stats.plain_steps, stats.stop, stats.histogram);
    Ok(())
}

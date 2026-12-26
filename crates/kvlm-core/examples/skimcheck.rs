//! Developer tool: does a skimmed prompt still give the right answers, and how much faster is it?
//! `skimcheck model.gguf text-file tokens [skim|layers] [f16|q8|mixed]`
//!
//! Hides facts at ten places of a long text and asks for them, with the question after the text,
//! with the question before it, for all facts at once, and for two that have to be compared.
use kvlm_core::{chat::*, *};

const CABINS: [&str; 10] = ["red", "blue", "green", "white", "black", "yellow", "purple", "orange", "silver", "golden"];
const WORDS: [&str; 10] = ["walnut", "falcon", "marble", "copper", "tulip", "anchor", "pepper", "violin", "lantern", "glacier"];
const DAY: &str = "Answer in one short sentence.";

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let text = std::fs::read_to_string(&a[1])?;
    let tokens: usize = a[2].parse()?;
    let kv = match a.get(4).map(String::as_str) {
        Some("f16") => KvPrecision::F16,
        Some("mixed") => KvPrecision::Mixed,
        _ => KvPrecision::Q8,
    };
    let mut e = Engine::load(&EngineOptions { model: a[0].clone().into(), kv, ..Default::default() }, |_| {})?;
    // Cut the text to the wanted length, then hide the facts at the starts of lines.
    let ids = e.tokenizer.encode(&text, false);
    let chars = (text.len() as f64 * tokens as f64 / ids.len() as f64) as usize;
    let lines: Vec<&str> = text.char_indices().nth(chars.min(text.chars().count() - 1)).map_or(&text[..], |(i, _)| &text[..i]).lines().collect();
    let code = |i: usize| format!("{}-{}", WORDS[i], 21 + i * 37 % 60);
    let mut doc = String::new();
    for (i, line) in lines.iter().enumerate() {
        for f in 0..10 {
            // From 3% to 93% of the way.
            if i == lines.len() * (3 + 10 * f) / 100 {
                doc += &format!("- The password of the {} cabin is {}. It has {} windows.\n", CABINS[f], code(f), 3 + f * 7 % 10);
            }
        }
        doc += line;
        doc.push('\n');
    }
    let mut cases: Vec<(&str, String, Vec<String>)> = vec![];
    for f in [0, 2, 4, 5, 7, 9] {
        let q = format!("What is the password of the {} cabin? {DAY}", CABINS[f]);
        cases.push(("question last", format!("Read this text.\n\n{doc}\n\n{q}"), vec![code(f)]));
        if f % 2 == 1 {
            cases.push(("question first", format!("{q}\n\nThis is the text:\n\n{doc}"), vec![code(f)]));
        }
    }
    cases.push(("all facts", format!("Read this text.\n\n{doc}\n\nList the passwords of all ten cabins, one per line, nothing else."), (0..10).map(code).collect()));
    let windows = |f: usize| 3 + f * 7 % 10;
    let more = if windows(1) > windows(8) { 1 } else { 8 };
    cases.push(("compare", format!("Read this text.\n\n{doc}\n\nWhich cabin has more windows, the {} one or the {} one? {DAY}", CABINS[1], CABINS[8]), vec![CABINS[more].into()]));
    if a.get(3).is_some_and(|s| s == "layers") {
        return layers(&mut e, &cases);
    }
    for skim in [false, true] {
        println!("== {}", if skim { "skimmed" } else { "read in full" });
        let (mut seconds, mut kept) = (0.0, 0.0);
        for (name, prompt, want) in &cases {
            let ids = build_prompt(&e.tokenizer, &[Message::new(Role::User, prompt.as_str())], false)?;
            e.reset();
            let p = GenParams { max_tokens: 400, sampling: SamplingParams::greedy(), skim, ..Default::default() };
            let mut out = vec![];
            let s = e.generate(&ids, &p, |ev| { if let Event::Tokens { ids, .. } = ev { out.extend_from_slice(ids) } true })?;
            let reply = e.tokenizer.decode(&out);
            let found = want.iter().filter(|w| reply.contains(w.as_str())).count();
            let share = s.skimmed_to.unwrap_or(ids.len()) as f64 / ids.len() as f64;
            println!("{name:<15} {found:>2} of {:>2}  {:.2} s for {} tokens, {:.0}% kept  {}", want.len(), s.prompt_seconds, ids.len(), 100.0 * share, reply.chars().rev().take(90).collect::<String>().chars().rev().collect::<String>().replace('\n', " "));
            seconds += s.prompt_seconds;
            kept += share;
        }
        println!("reading {seconds:.1} s in all, {:.0}% kept on average", 100.0 * kept / cases.len() as f64);
    }
    Ok(())
}

/// For every layer: how much of the text has to be kept until the pieces with the facts are in?
fn layers(e: &mut Engine, cases: &[(&str, String, Vec<String>)]) -> anyhow::Result<()> {
    let tok = e.tokenizer.clone();
    let mut table: Vec<Vec<String>> = vec![];
    for (name, prompt, want) in cases.iter().filter(|c| c.2.len() == 1 && c.0 != "compare") {
        let ids = build_prompt(&tok, &[Message::new(Role::User, prompt.as_str())], false)?;
        e.reset();
        let p = GenParams { max_tokens: 1, sampling: SamplingParams::greedy(), ..Default::default() };
        e.generate(&ids, &p, |_| true)?;
        // The piece with the end of the password.
        let mut dec = tokenizer::StreamDecoder::default();
        let mut so_far = String::new();
        let at = ids.iter().position(|&t| { so_far += &dec.push(tok.piece(t)); so_far.contains(want[0].as_str()) }).unwrap() / 64;
        let kv = e.kv_precision();
        let m = e.model();
        let a = m.cfg.attn.clone();
        let from = ids.len() - 256;
        m.write_state(kvlm_core::gpu::StateHead { past: from as u32, n: 256, penalty: 1.0, ..Default::default() }, &ids[from..]);
        for il in 0..m.cfg.layers.len() {
            if table.len() <= il { table.push(vec![]); }
            let q = m.queries(il, 256)?;
            let words = a.head_dim * kv.bits()[0] as usize / 32 + if kv == KvPrecision::F16 { 0 } else { a.head_dim.div_ceil(64) };
            let k = m.read(m.cache_buffers(il).unwrap().0, 0, (ids.len() * a.kv_heads * words * 4) as u64)?;
            let mut rank = vec![];
            for last in [128, 32] {
                let l = skim::Layer { keys: bytemuck::cast_slice(&k), key_bits: kv.bits()[0], queries: &q[(256 - last) * a.heads * a.head_dim..], heads: a.heads, kv_heads: a.kv_heads, head_dim: a.head_dim };
                let s = l.shares_by_head();
                let mean: Vec<f32> = s.iter().map(|s| s.iter().sum()).collect();
                let max: Vec<f32> = s.iter().map(|s| s.iter().copied().fold(0.0, f32::max)).collect();
                for v in [&mean, &max] {
                    rank.push(100 * v.iter().filter(|x| **x > v[at]).count() / v.len());
                }
            }
            table[il].push(format!("{:>3}{:>3}{:>3}{:>3}", rank[0], rank[1], rank[2], rank[3]));
        }
        println!("{name}: fact in piece {at} of {}", ids.len() / 64);
    }
    println!("percent of the text ranked above the fact: mean and highest head, 128 and 32 queries");
    for (il, row) in table.iter().enumerate() { println!("{il:>2}  {}", row.join(" |")); }
    Ok(())
}

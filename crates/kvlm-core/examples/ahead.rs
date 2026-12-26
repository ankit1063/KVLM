//! Developer tool: does a prompt that was read ahead continue like one read at once, and how
//! much sooner does the reply start? `ahead model.gguf draft.gguf|- text-file`
use kvlm_core::{chat::*, *};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let text: String = std::fs::read_to_string(&a[2])?.chars().take(12000).collect();
    let draft = (a[1] != "-").then(|| a[1].clone().into());
    let mut e = Engine::load(&EngineOptions { model: a[0].clone().into(), draft, ..Default::default() }, |_| {})?;
    e.model().reserve(16000)?;
    let tok = e.tokenizer.clone();
    let chat = |s: &str| [Message::new(Role::User, s)];
    let params = GenParams { sampling: SamplingParams::greedy(), max_tokens: 100, ..Default::default() };
    let ask = |e: &mut Engine, question: &str| -> anyhow::Result<(Vec<u32>, GenStats)> {
        let mut out = vec![];
        let stats = e.generate(&build_prompt(&tok, &chat(question), false)?, &params, |ev| {
            if let Event::Tokens { ids, .. } = ev {
                out.extend_from_slice(ids);
            }
            true
        })?;
        Ok((out, stats))
    };
    let question = format!("{text}\n\nWhat is this text about? Answer in three sentences.");
    // Compiles everything first.
    ask(&mut e, &question)?;
    e.reset();
    let (plain, cold) = ask(&mut e, &question)?;
    let report = |name: &str, out: &[u32], s: &GenStats| {
        let same = plain.iter().zip(out).take_while(|(a, b)| a == b).count();
        println!(
            "{name:<34} {:>5} of {} tokens read ahead, {} reused, first token after {:>4.0} ms, {same} of {} tokens agree",
            s.ahead_tokens, s.prompt_tokens, s.cached_tokens, s.prompt_seconds * 1e3, plain.len()
        );
    };
    report("at once", &plain, &cold);

    // Paste, then type the question a few letters at a time.
    e.reset();
    let mut end = text.len();
    while end < question.len() {
        e.read_ahead(&settled_prompt(&tok, &chat(&question[..end]), false)?, || true)?;
        end += 7;
    }
    let (out, s) = ask(&mut e, &question)?;
    report("read while typing", &out, &s);

    // The question comes after the first three blocks.
    e.reset();
    let mut blocks = 0;
    e.read_ahead(&settled_prompt(&tok, &chat(&text), false)?, || { blocks += 1; blocks <= 3 })?;
    let (out, s) = ask(&mut e, &question)?;
    report("interrupted", &out, &s);

    // Another text was pasted first, and replaced.
    e.reset();
    let other: String = text.chars().rev().collect();
    e.read_ahead(&settled_prompt(&tok, &chat(&other), false)?, || true)?;
    let (out, s) = ask(&mut e, &question)?;
    report("after a different text", &out, &s);
    // Half of it was deleted again.
    e.reset();
    e.read_ahead(&settled_prompt(&tok, &chat(&question), false)?, || true)?;
    let half: String = text.chars().take(6000).collect();
    let half = format!("{half}\n\nWhat is this text about?");
    let (out, s) = ask(&mut e, &half)?;
    e.reset();
    let (fresh, _) = ask(&mut e, &half)?;
    let same = fresh.iter().zip(&out).take_while(|(a, b)| a == b).count();
    println!("{:<34} {:>5} of {} tokens read ahead, {same} of {} tokens agree", "after deleting half", s.ahead_tokens, s.prompt_tokens, fresh.len());
    Ok(())
}

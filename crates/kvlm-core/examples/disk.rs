//! Developer tool: does a prompt loaded from disk continue exactly like one still in memory?
//! `disk model.gguf draft.gguf|- text-file [f16|q8|q4]`
//!
//! Asks two questions about the text, each once with the caches in memory and once in a new
//! engine that finds them on disk. Both start from the same position, so every token has to agree.
use kvlm_core::{chat::*, *};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let text: String = std::fs::read_to_string(&a[2])?.chars().take(12000).collect();
    let dir = std::env::temp_dir().join(format!("kvlm-disk-{}", std::process::id()));
    let kv = match a.get(3).map(String::as_str) {
        Some("f16") => KvPrecision::F16,
        Some("q4") => KvPrecision::Q4,
        Some("mixed") => KvPrecision::Mixed,
        _ => KvPrecision::Q8,
    };
    let open = |prompts| {
        let draft = (a[1] != "-").then(|| a[1].clone().into());
        Engine::load(&EngineOptions { model: a[0].clone().into(), draft, device: None, kv, prompts }, |_| {})
    };
    let ask = |e: &mut Engine, question: &str| -> anyhow::Result<(Vec<u32>, GenStats)> {
        let ids = build_prompt(&e.tokenizer, &[Message::new(Role::User, format!("{text}\n\n{question}"))], false)?;
        let params = GenParams { sampling: SamplingParams::greedy(), max_tokens: 100, ..Default::default() };
        let mut out = vec![];
        let stats = e.generate(&ids, &params, |ev| {
            if let Event::Tokens { ids, .. } = ev {
                out.extend_from_slice(ids);
            }
            true
        })?;
        Ok((out, stats))
    };
    let result = (|| -> anyhow::Result<()> {
        let mut e = open(Some(dir.clone()))?;
        // Long enough that models with rolling caches cannot step back over it, and have to use
        // the state saved before the end.
        let rules = "Use plain words, keep to the facts of the text, and leave out what you are not sure of. ".repeat(14);
        let questions = ["Summary, please.", "One word, please."].map(|q| format!("{q} {rules}{q}"));
        let question = questions[0].as_str();
        let (_, cold) = ask(&mut e, question)?;
        let (memory, s) = ask(&mut e, question)?;
        println!("in memory: {} of {} tokens reused, first token after {:.0} ms instead of {:.0}", s.cached_tokens, s.prompt_tokens, s.prompt_seconds * 1e3, cold.prompt_seconds * 1e3);
        drop(e);
        for question in &questions {
            let mut e = open(Some(dir.clone()))?;
            let (disk, s) = ask(&mut e, question)?;
            println!("from disk: {} of {} tokens reused, first token after {:.0} ms", s.cached_tokens, s.prompt_tokens, s.prompt_seconds * 1e3);
            if s.cached_tokens == s.prompt_tokens - 1 {
                anyhow::ensure!(disk == memory, "the replies differ");
                println!("  the same reply as from memory");
            } else {
                // The reference reads the text in the same pieces, without the disk.
                let mut e = open(None)?;
                let (plain, _) = ask(&mut e, question)?;
                let same = plain.iter().zip(&disk).take_while(|(a, b)| a == b).count();
                println!("  agrees with a fresh reading for {same} of {} tokens", plain.len());
            }
        }
        Ok(())
    })();
    std::fs::remove_dir_all(&dir)?;
    result
}

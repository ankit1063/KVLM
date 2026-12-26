//! Developer tool: which facts does a model note from the lines of a file, and which of them come
//! back for the questions of another? `cargo run --release --example memlab -- model.gguf told.txt asked.txt`
use kvlm_core::{Engine, EngineOptions, KvPrecision, memory};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = EngineOptions { model: a[0].clone().into(), draft: None, device: None, kv: KvPrecision::Q8, prompts: None };
    let mut e = Engine::load(&opt, |_| {})?;
    let path = std::env::temp_dir().join("kvlm-memlab.json");
    let _ = std::fs::remove_file(&path);
    let mut m = memory::Memory::open(&path)?;
    for text in std::fs::read_to_string(&a[1])?.lines().filter(|l| !l.trim().is_empty()) {
        let start = std::time::Instant::now();
        let facts = memory::notice(&mut e, text, || true)?;
        println!("{text}   ({:.2} s)", start.elapsed().as_secs_f64());
        for f in &facts {
            println!("    {} | {} | {}", f.subject, f.text, f.topics);
        }
        m.learn(facts)?;
    }
    for q in std::fs::read_to_string(&a[2])?.lines() {
        println!("{q:50} {}", m.find(q).iter().map(|f| format!("{}: {}", f.subject, f.text)).collect::<Vec<_>>().join(" ; "));
    }
    Ok(())
}

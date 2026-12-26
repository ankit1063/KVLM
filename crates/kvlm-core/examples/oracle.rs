//! Developer tool: print the CPU reference's top logits for a prompt.
//! `cargo run --release --example oracle -- model.gguf "text" [draft.gguf]`
use kvlm_core::{config::*, gguf::Gguf, reference, tokenizer::Tokenizer};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&a[0])?;
    let c = ModelConfig::from_gguf(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let ids = tok.encode(&a[1], true);
    println!("tokens {ids:?}");
    let t = std::time::Instant::now();
    let out = reference::forward(&g, &c, &ids)?;
    let row = out.logits.row(ids.len() - 1);
    let mut top: Vec<usize> = (0..row.len()).collect();
    top.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    // log-softmax so the numbers compare directly with other engines' logprobs
    let max = row[top[0]];
    let lse = max + row.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
    for &i in &top[..8] {
        println!("{i:>7} {:>9.4} {:?}", row[i] - lse, tok.decode(&[i as u32]));
    }
    println!("{:.1}s", t.elapsed().as_secs_f32());
    if let Some(p) = a.get(2) {
        let d = Gguf::open(p)?;
        let dc = DraftConfig::from_gguf(&d, &c)?;
        let l = reference::draft(&g, &c, &d, &dc, &out.layer_inputs, top[0] as u32)?;
        println!("draft after {:?}: {:?}", tok.decode(&[top[0] as u32]), tok.decode(&l.best_path()));
    }
    Ok(())
}

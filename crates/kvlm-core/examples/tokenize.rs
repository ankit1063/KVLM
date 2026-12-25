//! Developer tool: print the token ids of a UTF-8 file, one JSON array per input line.
//! `cargo run --release --example tokenize -- model.gguf lines.txt`
use kvlm_core::{gguf::Gguf, tokenizer::Tokenizer};
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let tok = Tokenizer::from_gguf(&Gguf::open(&a[0])?)?;
    for line in std::fs::read_to_string(&a[1])?.split('\n') {
        let ids = tok.encode(&line.replace("\\n", "\n").replace("\\t", "\t"), false);
        assert_eq!(tok.decode(&ids), line.replace("\\n", "\n").replace("\\t", "\t"), "round trip");
        println!("{ids:?}");
    }
    Ok(())
}

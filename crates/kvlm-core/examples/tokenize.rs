//! Developer tool: print the token ids of a UTF-8 file, one JSON array per input line.
//! `cargo run --release --example tokenize -- model.gguf lines.txt [chat]`
//! With `chat` every line becomes a question in the model's own format.
use kvlm_core::{chat::*, gguf::Gguf, tokenizer::Tokenizer};
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let tok = Tokenizer::from_gguf(&Gguf::open(&a[0])?)?;
    for line in std::fs::read_to_string(&a[1])?.split('\n') {
        if a.get(2).is_some_and(|s| s == "chat") {
            println!("{:?}", build_prompt(&tok, &[Message::new(Role::User, line.replace("\\n", "\n"))], true)?);
            continue;
        }
        let ids = tok.encode(&line.replace("\\n", "\n").replace("\\t", "\t"), false);
        assert_eq!(tok.decode(&ids), line.replace("\\n", "\n").replace("\\t", "\t"), "round trip");
        println!("{ids:?}");
    }
    Ok(())
}

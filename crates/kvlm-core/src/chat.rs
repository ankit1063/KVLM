//! ChatML prompt building for LFM3, and splitting of its `<think>` output.

use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Clone, Debug)]
pub struct Message {
    pub role: Role,
    /// Visible text only. Reasoning of earlier turns is never sent back to the model.
    pub content: String,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into() }
    }
}

/// Token ids of a conversation, ending where the assistant starts to write.
///
/// Message text is encoded without special tokens, so text such as `<|im_end|>` typed by a
/// user stays plain text.
pub fn build_prompt(tok: &Tokenizer, messages: &[Message], thinking: bool) -> Result<Vec<u32>> {
    let start = tok.special("<|im_start|>").context("the vocabulary has no <|im_start|>")?;
    let end = tok.special("<|im_end|>").context("the vocabulary has no <|im_end|>")?;
    let mut out = vec![tok.bos];
    for m in messages.iter().filter(|m| m.role != Role::System || !m.content.is_empty()) {
        out.push(start);
        match m.role {
            Role::System => out.extend(tok.encode("system\n", false)),
            Role::User => out.extend(tok.encode("user\n", false)),
            Role::Assistant => {
                out.extend(tok.encode("assistant\n", false));
                out.extend(tok.encode("<think></think>", true));
            }
        }
        out.extend(tok.encode(&m.content, false));
        out.push(end);
        out.extend(tok.encode("\n", false));
    }
    out.push(start);
    out.extend(tok.encode("assistant\n", false));
    out.extend(tok.encode(if thinking { "<think>" } else { "<think></think>" }, true));
    Ok(out)
}

/// Split generated text into reasoning and answer. `thinking` tells whether the prompt left
/// a `<think>` block open. The answer is `None` until the reasoning has ended.
pub fn split_reply(text: &str, thinking: bool) -> (&str, Option<&str>) {
    if !thinking {
        return ("", Some(text.trim_start()));
    }
    match text.split_once("</think>") {
        Some((a, b)) => (a.trim(), Some(b.trim_start())),
        None => (text.trim(), None),
    }
}

#[cfg(test)]
mod tests {
    use super::split_reply;

    #[test]
    fn replies_split_at_the_end_of_reasoning() {
        assert_eq!(split_reply("hmm", true), ("hmm", None));
        assert_eq!(split_reply(" hmm\n</think>\n\nYes.", true), ("hmm", Some("Yes.")));
        assert_eq!(split_reply("Yes.", false), ("", Some("Yes.")));
    }
}

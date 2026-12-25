//! ChatML prompt building for LFM3, and splitting of its `<think>` output.

use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    /// The result of a tool that the assistant called.
    Tool,
}

#[derive(Clone, Debug)]
pub struct Message {
    pub role: Role,
    /// Visible text only.
    pub content: String,
    /// The model sees its reasoning again only until the next message of the user, which
    /// matters when it waits for the result of a tool.
    pub thinking: String,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), thinking: String::new() }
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
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    for (i, m) in messages.iter().enumerate().filter(|(_, m)| m.role != Role::System || !m.content.is_empty()) {
        out.push(start);
        match m.role {
            Role::System => out.extend(tok.encode("system\n", false)),
            Role::User => out.extend(tok.encode("user\n", false)),
            Role::Tool => out.extend(tok.encode("tool\n", false)),
            Role::Assistant => {
                out.extend(tok.encode("assistant\n", false));
                out.extend(tok.encode("<think>", true));
                if last_user.is_none_or(|u| i > u) {
                    out.extend(tok.encode(&m.thinking, false));
                }
                out.extend(tok.encode("</think>", true));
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
        // Asked not to reason, the model sometimes does so anyway, or writes its answer, a stray
        // `</think>` and the answer again.
        return match text.trim_start().strip_prefix("<think>") {
            Some(t) => split_reply(t, true),
            None => ("", Some(text.split("</think>").find(|t| !t.trim().is_empty()).unwrap_or("").trim_start())),
        };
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
        assert_eq!(split_reply("Yes.</think>Yes.", false), ("", Some("Yes.")));
        assert_eq!(split_reply("<think>hmm</think>Yes.", false), ("hmm", Some("Yes.")));
    }
}

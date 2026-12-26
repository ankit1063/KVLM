//! Prompts in the format each family of models was trained on, and splitting of `<think>` output.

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

/// How a family of models marks the turns of a conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatFormat {
    /// `<|im_start|>role ... <|im_end|>`, with the reasoning of every reply in `<think>` tags.
    Lfm,
    /// The same turns as Qwen writes them.
    ChatMl { thinks: Thinks },
    /// `<|start_header_id|>role<|end_header_id|> ... <|eot_id|>`
    Llama3,
    /// `<start_of_turn>role ... <end_of_turn>`
    Gemma,
    /// `[INST] ... [/INST] reply</s>`. `system` tells whether system messages have tags too.
    Mistral { system: bool },
}

/// Whether a model reasons in `<think>` tags before it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thinks {
    Never,
    /// Only if asked to.
    OnRequest,
    Always,
}

impl ChatFormat {
    /// Recognise the format by the special tokens in the vocabulary. The model's own Jinja
    /// template is not run, only searched for how it starts a reply.
    pub(crate) fn detect(arch: &str, template: &str, has: impl Fn(&str) -> bool) -> Option<Self> {
        let thinks = if !has("<think>") {
            Thinks::Never
        } else if template.contains("enable_thinking") {
            Thinks::OnRequest
        } else if template.contains("assistant\\n<think>") || template.contains("assistant\n<think>") {
            Thinks::Always
        } else {
            Thinks::Never
        };
        Some(if arch == "lfm3" {
            Self::Lfm
        } else if has("<|im_start|>") {
            Self::ChatMl { thinks }
        } else if has("<|start_header_id|>") {
            Self::Llama3
        } else if has("<start_of_turn>") {
            Self::Gemma
        } else if has("[INST]") {
            Self::Mistral { system: has("[SYSTEM_PROMPT]") }
        } else {
            return None;
        })
    }

    pub fn thinks(self) -> Thinks {
        match self {
            Self::Lfm => Thinks::OnRequest,
            Self::ChatMl { thinks } => thinks,
            _ => Thinks::Never,
        }
    }
}

/// Text and control tokens on their way to a prompt.
struct Prompt<'a> {
    tok: &'a Tokenizer,
    ids: Vec<u32>,
}

impl Prompt<'_> {
    /// Text of ours, in which control tokens count.
    fn marks(&mut self, text: &str) -> &mut Self {
        self.ids.extend(self.tok.encode(text, true));
        self
    }
    /// Someone else's text. It is encoded without control tokens, so `<|im_end|>` typed by a user
    /// stays plain text.
    fn text(&mut self, text: &str) -> &mut Self {
        self.ids.extend(self.tok.encode(text, false));
        self
    }
}

/// The start of the prompt that stays the same however the last message goes on, for
/// [`crate::Engine::read_ahead`]. More text can change how its last word splits into tokens.
pub fn settled_prompt(tok: &Tokenizer, messages: &[Message], thinking: bool) -> Result<Vec<u32>> {
    let mut settled = build_prompt(tok, messages, thinking)?;
    for more in ["a", "1", " a", "\n", "."] {
        let mut longer = messages.to_vec();
        if let Some(m) = longer.last_mut() {
            m.content.push_str(more);
        }
        let longer = build_prompt(tok, &longer, thinking)?;
        settled.truncate(settled.iter().zip(&longer).take_while(|(a, b)| a == b).count());
    }
    Ok(settled)
}

/// Token ids of a conversation, ending where the assistant starts to write. `thinking` leaves a
/// `<think>` block open. Ask [`Tokenizer::reasons`] what the model can do.
pub fn build_prompt(tok: &Tokenizer, messages: &[Message], thinking: bool) -> Result<Vec<u32>> {
    let format = tok.format.context("KVLM does not know how this model marks the turns of a conversation")?;
    let mut p = Prompt { tok, ids: tok.bos.into_iter().collect() };
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    // Reasoning is shown to the model again only until the user speaks.
    let recent = |i: usize| last_user.is_none_or(|u| i > u);
    let messages: Vec<_> = messages.iter().enumerate().filter(|(_, m)| m.role != Role::System || !m.content.is_empty()).collect();
    // Where a format has no place for the system message, it goes in front of the first question.
    let system = messages.iter().find(|(_, m)| m.role == Role::System).map(|(_, m)| m.content.trim());
    let mut lead = system.map_or(String::new(), |s| format!("{s}\n\n"));

    for (i, m) in messages {
        match format {
            ChatFormat::Lfm => {
                p.marks("<|im_start|>");
                match m.role {
                    Role::System => p.text("system\n"),
                    Role::User => p.text("user\n"),
                    Role::Tool => p.text("tool\n"),
                    Role::Assistant => {
                        p.text("assistant\n").marks("<think>");
                        p.text(if recent(i) { &m.thinking } else { "" }).marks("</think>")
                    }
                };
                match m.role {
                    Role::Tool => p.text(&format!("<tool_response>\n{}\n</tool_response>", m.content)),
                    _ => p.text(&m.content),
                };
                p.marks("<|im_end|>").text("\n");
            }
            ChatFormat::ChatMl { .. } => {
                match m.role {
                    Role::System => p.marks("<|im_start|>system\n").text(&m.content),
                    Role::User => p.marks("<|im_start|>user\n").text(&m.content),
                    Role::Tool => {
                        p.marks("<|im_start|>user\n<tool_response>\n").text(&m.content).marks("\n</tool_response>")
                    }
                    Role::Assistant => {
                        p.marks("<|im_start|>assistant\n");
                        if recent(i) && !m.thinking.is_empty() {
                            p.marks("<think>\n").text(m.thinking.trim()).marks("\n</think>\n\n");
                        }
                        p.text(&m.content)
                    }
                };
                p.marks("<|im_end|>\n");
            }
            ChatFormat::Llama3 => {
                let role = match m.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "ipython",
                };
                p.marks(&format!("<|start_header_id|>{role}<|end_header_id|>\n\n")).text(m.content.trim());
                p.marks("<|eot_id|>");
            }
            ChatFormat::Gemma => {
                let role = match m.role {
                    Role::System => continue,
                    Role::Assistant => "model",
                    Role::User | Role::Tool => "user",
                };
                p.marks(&format!("<start_of_turn>{role}\n"));
                let lead = if role == "user" { std::mem::take(&mut lead) } else { String::new() };
                p.text(&(lead + m.content.trim())).marks("<end_of_turn>\n");
            }
            ChatFormat::Mistral { system } => match m.role {
                Role::System if system => {
                    p.marks("[SYSTEM_PROMPT]").text(&m.content).marks("[/SYSTEM_PROMPT]");
                }
                Role::System => {}
                Role::Assistant => {
                    p.text(&m.content).marks("</s>");
                }
                Role::User | Role::Tool => {
                    let lead = if system { String::new() } else { std::mem::take(&mut lead) };
                    p.marks("[INST]").text(&(lead + &m.content)).marks("[/INST]");
                }
            },
        }
    }
    match format {
        ChatFormat::Lfm => {
            p.marks("<|im_start|>").text("assistant\n");
            p.marks(if thinking { "<think>" } else { "<think></think>" });
        }
        ChatFormat::ChatMl { thinks } => {
            p.marks("<|im_start|>assistant\n");
            p.marks(match (thinks, thinking) {
                (Thinks::Never, _) => "",
                (_, true) | (Thinks::Always, _) => "<think>\n",
                (Thinks::OnRequest, false) => "<think>\n\n</think>\n\n",
            });
        }
        ChatFormat::Llama3 => _ = p.marks("<|start_header_id|>assistant<|end_header_id|>\n\n"),
        ChatFormat::Gemma => _ = p.marks("<start_of_turn>model\n"),
        ChatFormat::Mistral { .. } => {}
    }
    Ok(p.ids)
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

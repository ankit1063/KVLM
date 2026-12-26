//! Tool calls, written the way the chat templates of LFM3 and Qwen3 write them.
//!
//! The model sees the tools as JSON at the end of the system message. LFM3 calls one with
//!
//! ```text
//! <tool_call>
//! <function=name>
//! <parameter=city>
//! Paris
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! and Qwen3 with
//!
//! ```text
//! <tool_call>
//! {"name": "name", "arguments": {"city": "Paris"}}
//! </tool_call>
//! ```

use anyhow::{Context, Result};
use kvlm_core::chat::{ChatFormat, Message, Role};
use serde_json::{Map, Value, json};

pub const START: &str = "<tool_call>";
pub const END: &str = "</tool_call>";

/// How a model calls tools.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Style {
    Tags,
    Json,
}

impl Style {
    /// `None` for models that were not trained on a format KVLM knows.
    pub fn of(format: Option<ChatFormat>) -> Option<Self> {
        match format? {
            ChatFormat::Lfm => Some(Self::Tags),
            ChatFormat::ChatMl { .. } => Some(Self::Json),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// The tools a program offers in its request.
#[derive(Default)]
pub struct Tools(Vec<Value>);

impl Tools {
    pub fn parse(v: &Value) -> Result<Self> {
        let list = v.as_array().map(Vec::as_slice).unwrap_or_default();
        let function = |t: &Value| {
            let f = if t["function"].is_object() { &t["function"] } else { t };
            f["name"].as_str().context("a tool has no name")?;
            Ok(f.clone())
        };
        Ok(Self(list.iter().map(function).collect::<Result<_>>()?))
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Add the list of tools to the system message, or make one.
    pub fn announce(&self, messages: &mut Vec<Message>, style: Style) {
        if self.is_empty() {
            return;
        }
        if messages.first().is_none_or(|m| m.role != Role::System) {
            messages.insert(0, Message::new(Role::System, ""));
        }
        let text = &mut messages[0].content;
        if !text.is_empty() {
            *text += "\n\n";
        }
        let wrap = |f: &Value| python_json(&json!({ "type": "function", "function": f }));
        let lines: Vec<String> = match style {
            Style::Tags => self.0.iter().map(python_json).collect(),
            Style::Json => self.0.iter().map(wrap).collect(),
        };
        let list = format!("<tools>\n{}\n</tools>", lines.join("\n"));
        *text += &match style {
            Style::Tags => list,
            Style::Json => format!(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                 You are provided with function signatures within <tools></tools> XML tags:\n{list}\n\n\
                 For each function call, return a json object with function name and arguments within \
                 <tool_call></tool_call> XML tags:\n<tool_call>\n\
                 {{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>"
            ),
        };
    }

    /// Read what stands between [`START`] and [`END`].
    pub fn read_call(&self, text: &str) -> Option<Call> {
        if text.trim_start().starts_with('{') {
            let v: Value = serde_json::from_str(text.trim()).ok()?;
            let arguments = v["arguments"].as_object().cloned().unwrap_or_default();
            return Some(Call { name: v["name"].as_str()?.to_owned(), arguments });
        }
        let (name, mut rest) = text.trim().strip_prefix("<function=")?.split_once('>')?;
        let name = name.trim();
        let tool = self.0.iter().find(|t| t["name"] == name);
        let mut arguments = Map::new();
        while let Some((_, after)) = rest.split_once("<parameter=") {
            let (key, after) = after.split_once('>')?;
            let (value, after) = after.split_once("</parameter>")?;
            let value = value.strip_prefix('\n').unwrap_or(value);
            let value = value.strip_suffix('\n').unwrap_or(value);
            let kind = tool.map_or(&Value::Null, |t| &t["parameters"]["properties"][key]["type"]);
            arguments.insert(key.to_owned(), typed(value, kind));
            rest = after;
        }
        Some(Call { name: name.to_owned(), arguments })
    }
}

/// Arguments arrive as text. The tool's description says which of them are not.
fn typed(text: &str, kind: &Value) -> Value {
    let allows = |k: &str| kind == k || kind.as_array().is_some_and(|a| a.iter().any(|x| x == k));
    if allows("string") && !(text == "null" && allows("null")) {
        return json!(text);
    }
    serde_json::from_str(text.trim()).unwrap_or_else(|_| json!(text))
}

/// Calls of an earlier turn, as the model wrote them.
pub fn render_calls(calls: &Value, style: Style) -> Result<String> {
    let mut parts = vec![];
    for c in calls.as_array().into_iter().flatten() {
        let f = if c["function"].is_object() { &c["function"] } else { c };
        let name = f["name"].as_str().context("a tool call has no name")?;
        // OpenAI sends the arguments as JSON inside a string.
        let arguments = match &f["arguments"] {
            Value::String(t) if t.trim().is_empty() => Value::Null,
            Value::String(t) => serde_json::from_str(t).context("the arguments of a tool call are not JSON")?,
            v => v.clone(),
        };
        if style == Style::Json {
            let arguments = if arguments.is_object() { python_json(&arguments) } else { "{}".into() };
            parts.push(format!("{START}\n{{\"name\": {}, \"arguments\": {arguments}}}\n{END}", json!(name)));
            continue;
        }
        let mut s = format!("{START}\n<function={name}>\n");
        for (k, v) in arguments.as_object().into_iter().flatten() {
            let v = v.as_str().map_or_else(|| python_json(v), str::to_owned);
            s += &format!("<parameter={k}>\n{v}\n</parameter>\n");
        }
        parts.push(s + "</function>\n" + END);
    }
    Ok(parts.join(if style == Style::Json { "\n" } else { "\n\n" }))
}

/// JSON with the spaces that Python puts in, which is what the model was trained on.
fn python_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(python_json).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => {
            let pairs: Vec<String> = m.iter().map(|(k, v)| format!("{}: {}", json!(k), python_json(v))).collect();
            format!("{{{}}}", pairs.join(", "))
        }
        v => v.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_survive_the_round_trip() {
        let tools = Tools::parse(&json!([{ "type": "function", "function": { "name": "f", "parameters": { "properties": {
            "s": { "type": "string" }, "n": { "type": "integer" }, "o": { "type": ["string", "null"] }, "l": { "type": "array" }
        } } } }]))
        .unwrap();
        let args = json!({ "s": "12\nlines <b>", "n": 3, "o": null, "l": [1, "a"], "other": true });
        for style in [Style::Tags, Style::Json] {
            let text = render_calls(&json!([{ "function": { "name": "f", "arguments": args } }]), style).unwrap();
            let inner = text.strip_prefix(START).unwrap().strip_suffix(END).unwrap();
            assert_eq!(tools.read_call(inner), Some(Call { name: "f".into(), arguments: args.as_object().unwrap().clone() }));
        }
        assert_eq!(tools.read_call("\n{\"name\": \"f\", \"argum"), None);
        assert_eq!(tools.read_call("\n<function=f>\n</function>\n").unwrap().arguments.len(), 0);
        assert_eq!(tools.read_call("\n<function=f>\n<parameter=s>\ncut"), None);
        assert_eq!(tools.read_call("nonsense"), None);
    }
}

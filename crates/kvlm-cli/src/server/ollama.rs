//! Ollama's own API (`/api/...`), after `docs/api.md` and `api/types.go` of
//! <https://github.com/ollama/ollama> (MIT). Field names and error texts follow Ollama, because
//! programs look for them.

use super::{Ask, MODEL, Prompt, Server, http::Reply, is_model, parse_messages, sampling, stop_strings, tools::{Call, Tools}};
use anyhow::{Context, Result, bail, ensure};
use kvlm_core::{GenStats, chat::{Message, Role}, fetch};
use serde_json::{Map, Value, json};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// The Ollama release whose API this follows. Programs use it to see what they can ask for.
pub const VERSION: &str = "0.40.24";
const LINES: &str = "application/x-ndjson";

pub fn error(r: &mut Reply, status: u16, message: &str) -> Result<()> {
    r.json(status, &json!({ "error": message }))
}

pub fn not_found(name: &str) -> String {
    format!("model '{name}' not found")
}

/// Which of the two endpoints that write text was called.
#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Chat,
    Generate,
}

pub fn write(s: &Server, r: &mut Reply, b: &Value, kind: Kind) -> Result<()> {
    let start = Instant::now();
    let name = b["model"].as_str().unwrap_or("");
    if name.is_empty() {
        return error(r, 400, "model is required");
    }
    if !is_model(name) {
        return error(r, 404, &not_found(name));
    }
    let empty = match kind {
        Kind::Chat => b["messages"].as_array().is_none_or(Vec::is_empty),
        Kind::Generate => b["prompt"].as_str().unwrap_or("").is_empty(),
    };
    let line = |text: &str, thinking: &str| {
        let mut v = json!({ "model": name, "created_at": timestamp(SystemTime::now()), "done": false });
        match kind {
            Kind::Chat => {
                v["message"] = json!({ "role": "assistant", "content": text });
                if !thinking.is_empty() {
                    v["message"]["thinking"] = json!(thinking);
                }
            }
            Kind::Generate => {
                v["response"] = json!(text);
                if !thinking.is_empty() {
                    v["thinking"] = json!(thinking);
                }
            }
        }
        v
    };
    if empty {
        // Ollama loads the model on such a request, or unloads it. KVLM's is always loaded.
        if is_zero(&b["keep_alive"]) {
            return error(r, 400, "KVLM keeps its model loaded; stop the server to free the memory");
        }
        let mut v = line("", "");
        v["done"] = json!(true);
        v["done_reason"] = json!("load");
        return r.json(200, &v);
    }
    let ask = match parse(b, name, kind, s) {
        Ok(a) => a,
        Err(e) => return error(r, 400, &e.to_string()),
    };
    if b["_debug_render_only"] == true {
        let tok = &s.tokenizer;
        let text = tok.decode_all(&ask.prompt.tokens(tok, ask.thinking)?);
        let mut v = line("", "");
        v["_debug_info"] = json!({ "rendered_template": text });
        return r.json(200, &v);
    }
    let stream = b["stream"].as_bool().unwrap_or(true);
    let mut called = 0;
    let result = s.write(&ask, |p| {
        // Ollama never puts two kinds in one line.
        for (t, a) in [(p.reasoning.as_str(), ""), ("", p.answer.as_str())] {
            if stream && !(t.is_empty() && a.is_empty()) {
                r.piece(LINES, &format!("{}\n", line(a, t)))?;
            }
        }
        if stream && !p.calls.is_empty() {
            let mut v = line("", "");
            v["message"]["tool_calls"] = calls(&p.calls, called);
            called += p.calls.len();
            r.piece(LINES, &format!("{v}\n"))?;
        }
        Ok(())
    });
    let w = match result {
        Ok(w) => w,
        Err(e) if r.status == 0 => return error(r, 400, &e.to_string()),
        Err(e) => return r.piece(LINES, &format!("{}\n", json!({ "error": e.to_string() }))),
    };
    let mut last = if stream { line("", "") } else { line(&w.answer, &w.reasoning) };
    if !stream && !w.calls.is_empty() {
        last["message"]["tool_calls"] = calls(&w.calls, 0);
    }
    last["done"] = json!(true);
    last["done_reason"] = json!(w.finish);
    let total = start.elapsed().as_nanos() as u64;
    last.as_object_mut().unwrap().append(&mut metrics(&w.stats, total));
    if stream { r.piece(LINES, &format!("{last}\n")) } else { r.json(200, &last) }
}

fn calls(list: &[Call], first: usize) -> Value {
    let one = |(i, c): (usize, &Call)| {
        json!({ "id": super::call_id(first + i), "function": { "index": first + i, "name": c.name, "arguments": c.arguments } })
    };
    list.iter().enumerate().map(one).collect()
}

/// Durations are in nanoseconds.
fn metrics(s: &GenStats, total: u64) -> Map<String, Value> {
    let nanos = |seconds: f64| (seconds * 1e9) as u64;
    let v = json!({
        "total_duration": total,
        // The model is already loaded. What is left is waiting for other requests.
        "load_duration": total.saturating_sub(nanos(s.prompt_seconds + s.decode_seconds)),
        "prompt_eval_count": s.prompt_tokens,
        "prompt_eval_cached_count": s.cached_tokens,
        "prompt_eval_duration": nanos(s.prompt_seconds),
        "eval_count": s.generated,
        "eval_duration": nanos(s.decode_seconds),
    });
    let Value::Object(m) = v else { unreachable!() };
    m
}

fn parse(b: &Value, name: &str, kind: Kind, s: &Server) -> Result<Ask> {
    // Saying no is better than ignoring something the program counts on.
    let tools = if kind == Kind::Chat { Tools::parse(&b["tools"])? } else { Tools::default() };
    ensure!(is_blank(&b["format"]), "KVLM cannot enforce an output format");
    ensure!(is_blank(&b["images"]), "KVLM reads text only");
    let thinking = match &b["think"] {
        Value::Null => true,
        Value::Bool(t) => *t,
        Value::String(t) if ["low", "medium", "high", "max"].contains(&t.as_str()) => true,
        v => bail!("invalid think value: {v} (must be \"high\", \"medium\", \"low\", \"max\", true, or false)"),
    };
    let raw = b["raw"].as_bool().unwrap_or(false);
    let prompt = match kind {
        Kind::Chat => {
            let mut messages = parse_messages(&b["messages"])?;
            tools.announce(&mut messages);
            Prompt::Chat(messages)
        }
        Kind::Generate => {
            ensure!(is_blank(&b["suffix"]), "{name} does not support insert");
            ensure!(is_blank(&b["template"]), "KVLM cannot use another template");
            ensure!(is_blank(&b["context"]), "KVLM does not take `context`; send the conversation to /api/chat");
            let prompt = b["prompt"].as_str().unwrap_or("").to_owned();
            let system = b["system"].as_str().unwrap_or("");
            if raw {
                ensure!(system.is_empty(), "raw mode does not support template, system, or context");
                Prompt::Raw(prompt)
            } else {
                Prompt::Chat(vec![Message::new(Role::System, system), Message::new(Role::User, prompt)])
            }
        }
    };
    let o = &b["options"];
    let known = ["temperature", "top_k", "top_p", "repeat_penalty", "seed", "num_predict", "stop", "num_ctx"];
    let ignored: Vec<&str> = o.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).filter(|k| !known.contains(k)).collect();
    if !ignored.is_empty() {
        eprintln!("  ignored options: {}", ignored.join(", "));
    }
    // Ollama writes -1 for "until the model is done".
    let max = o["num_predict"].as_i64().filter(|&n| n > 0).map(|n| n as usize);
    let params = s.params(sampling(o, "repeat_penalty")?, max);
    Ok(Ask { prompt, params, thinking: thinking && !raw, stop: stop_strings(&o["stop"]), tools })
}

/// Not set, or set to nothing.
fn is_blank(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        _ => false,
    }
}

/// A `keep_alive` of zero, as a number or as text such as `0s`.
fn is_zero(v: &Value) -> bool {
    v.as_f64() == Some(0.0) || v.as_str().is_some_and(|s| s.trim_end_matches(char::is_alphabetic) == "0")
}

fn details(s: &Server) -> Value {
    json!({
        "parent_model": "", "format": "gguf", "family": "lfm3", "families": ["lfm3"],
        "parameter_size": "1.7B", "quantization_level": "Q4_0",
        "context_length": s.context, "embedding_length": s.hidden,
    })
}

fn modified() -> String {
    let file = fetch::models_dir().join(fetch::TARGET.name);
    timestamp(std::fs::metadata(file).and_then(|m| m.modified()).unwrap_or(UNIX_EPOCH))
}

pub fn tags(s: &Server) -> Value {
    json!({ "models": [{
        "name": MODEL, "model": MODEL, "modified_at": modified(), "size": fetch::TARGET.bytes,
        "digest": fetch::TARGET.sha256, "details": details(s), "capabilities": ["completion", "tools", "thinking"],
    }] })
}

/// The loaded models. KVLM's never expires, which Ollama shows as a date far away.
pub fn ps(s: &Server) -> Value {
    let memory = s.gpu.memory().total();
    json!({ "models": [{
        "name": MODEL, "model": MODEL, "size": memory, "digest": fetch::TARGET.sha256, "details": details(s),
        "expires_at": "2318-01-01T00:00:00Z", "size_vram": memory, "context_length": s.context,
    }] })
}

/// Older programs, and `ollama` itself, put the name in `name` and may leave `model` empty.
fn model_name(b: &Value) -> &str {
    [&b["model"], &b["name"]].into_iter().filter_map(Value::as_str).find(|n| !n.is_empty()).unwrap_or("")
}

pub fn show(s: &Server, r: &mut Reply, b: &Value) -> Result<()> {
    let name = model_name(b);
    if !is_model(name) {
        return error(r, 404, &not_found(name));
    }
    r.json(200, &json!({
        "license": format!("LFM Open License v1.0, {}", fetch::LICENSE_URL),
        "modelfile": "# This model is built into KVLM and has no Modelfile.",
        "parameters": "temperature    0.1\ntop_k          50\nrepeat_penalty 1.1",
        "template": "{{ .Prompt }}",
        "details": details(s),
        "model_info": {
            "general.architecture": "lfm3",
            "lfm3.context_length": s.context,
            "lfm3.embedding_length": s.hidden,
        },
        "capabilities": ["completion", "tools", "thinking"],
        "modified_at": modified(),
    }))
}

/// The one model is there already. Others cannot be fetched.
pub fn pull(r: &mut Reply, b: &Value) -> Result<()> {
    let name = model_name(b);
    if is_model(name) {
        return r.piece(LINES, &format!("{}\n", json!({ "status": "success" })));
    }
    error(r, 400, &format!("KVLM runs only {MODEL} and cannot fetch '{name}'"))
}

pub fn body(bytes: &[u8]) -> Result<Value> {
    ensure!(!bytes.is_empty(), "missing request body");
    let v: Value = serde_json::from_slice(bytes).context("the body is not JSON")?;
    ensure!(v.is_object(), "the body is not a JSON object");
    Ok(v)
}

/// RFC 3339 in UTC, such as `2026-12-25T19:25:02.123456789Z`.
pub fn timestamp(t: SystemTime) -> String {
    let t = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let (days, s) = (t.as_secs() / 86400, t.as_secs() % 86400);
    // Counting years from March puts the leap day at the end. An era has 400 years.
    let z = days + 719_468;
    let (era, doe) = (z / 146_097, z % 146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = era * 400 + yoe + u64::from(month <= 2);
    let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
    format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}.{:09}Z", t.subsec_nanos())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn dates_are_right() {
        let at = |s| timestamp(UNIX_EPOCH + Duration::from_secs(s));
        assert_eq!(at(0), "1970-01-01T00:00:00.000000000Z");
        assert_eq!(at(951_782_400), "2000-02-29T00:00:00.000000000Z");
        assert_eq!(at(1_798_226_702), "2026-12-25T19:25:02.000000000Z");
    }

    #[test]
    fn zero_means_unload() {
        assert!(is_zero(&json!(0)) && is_zero(&json!("0")) && is_zero(&json!("0s")));
        assert!(!is_zero(&json!(null)) && !is_zero(&json!("5m")) && !is_zero(&json!(-1)));
    }
}

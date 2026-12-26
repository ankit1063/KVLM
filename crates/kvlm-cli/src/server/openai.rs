//! The chat part of the OpenAI API (`/v1/...`), as Ollama offers it.

use super::{Ask, Prompt, Server, http::Reply, ollama::not_found, parse_messages, sampling, stop_strings, style, thinking, tools::{Call, Tools}};
use anyhow::{Context, Result, ensure};
use kvlm_core::{GenStats, Model, SamplingParams};
use serde_json::{Value, json};
use std::time::{SystemTime, UNIX_EPOCH};

const EVENTS: &str = "text/event-stream";

pub fn error(r: &mut Reply, status: u16, message: &str) -> Result<()> {
    let kind = match status {
        400 | 403 => "invalid_request_error",
        404 => "not_found_error",
        _ => "api_error",
    };
    r.json(status, &json!({ "error": { "message": message, "type": kind, "param": null, "code": null } }))
}

fn model(m: &Model) -> Value {
    let created = m.modified.duration_since(UNIX_EPOCH).map_or(0, |t| t.as_secs());
    json!({ "id": m.name, "object": "model", "created": created, "owned_by": "library" })
}

pub fn models(s: &Server, r: &mut Reply) -> Result<()> {
    let all: Vec<Value> = s.models().iter().map(|(m, _)| model(m)).collect();
    r.json(200, &json!({ "object": "list", "data": all }))
}

pub fn one_model(s: &Server, r: &mut Reply, name: &str) -> Result<()> {
    match s.find(name) {
        Some((m, _)) => r.json(200, &model(&m)),
        None => error(r, 404, &not_found(name)),
    }
}

pub fn chat(s: &Server, r: &mut Reply, b: &Value) -> Result<()> {
    let name = b["model"].as_str().unwrap_or("");
    if name.is_empty() {
        return error(r, 400, "model is required");
    }
    if s.find(name).is_none() {
        return error(r, 404, &not_found(name));
    }
    let ask = match parse(b, s) {
        Ok(a) => a,
        Err(e) => return error(r, 400, &e.to_string()),
    };
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let (id, created) = (format!("chatcmpl-{:x}", now.as_nanos()), now.as_secs());
    let chunk = |delta: Value, finish: Value| {
        let choice = json!({ "index": 0, "delta": delta, "finish_reason": finish });
        json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": name, "choices": [choice] })
    };
    let stream = b["stream"].as_bool().unwrap_or(false);
    let mut called = 0;
    let result = s.write(&ask, |p| {
        for (field, t) in [("reasoning", &p.reasoning), ("content", &p.answer)] {
            if stream && !t.is_empty() {
                let mut delta = json!({ "role": "assistant", "content": "" });
                delta[field] = json!(t);
                r.piece(EVENTS, &format!("data: {}\n\n", chunk(delta, Value::Null)))?;
            }
        }
        if stream && !p.calls.is_empty() {
            let delta = json!({ "role": "assistant", "content": null, "tool_calls": calls(&p.calls, called) });
            called += p.calls.len();
            r.piece(EVENTS, &format!("data: {}\n\n", chunk(delta, Value::Null)))?;
        }
        Ok(())
    });
    let w = match result {
        Ok(w) => w,
        Err(e) if r.status == 0 => return error(r, 400, &e.to_string()),
        Err(e) => return r.piece(EVENTS, &format!("data: {}\n\n", json!({ "error": { "message": e.to_string() } }))),
    };
    let finish = if w.calls.is_empty() { w.finish } else { "tool_calls" };
    if stream {
        r.piece(EVENTS, &format!("data: {}\n\n", chunk(json!({}), json!(finish))))?;
        if b["stream_options"]["include_usage"].as_bool().unwrap_or(false) {
            let mut last = chunk(json!({}), Value::Null);
            last["choices"] = json!([]);
            last["usage"] = usage(&w.stats);
            r.piece(EVENTS, &format!("data: {last}\n\n"))?;
        }
        return r.piece(EVENTS, "data: [DONE]\n\n");
    }
    let mut message = json!({ "role": "assistant", "content": w.answer });
    if !w.reasoning.is_empty() {
        message["reasoning"] = json!(w.reasoning);
    }
    if !w.calls.is_empty() {
        message["tool_calls"] = calls(&w.calls, 0);
    }
    let choice = json!({ "index": 0, "message": message, "finish_reason": finish });
    r.json(200, &json!({
        "id": id, "object": "chat.completion", "created": created, "model": name, "choices": [choice], "usage": usage(&w.stats),
    }))
}

/// Unlike in Ollama's own API, the arguments are JSON inside a string.
fn calls(list: &[Call], first: usize) -> Value {
    let one = |(i, c): (usize, &Call)| {
        let function = json!({ "name": c.name, "arguments": Value::Object(c.arguments.clone()).to_string() });
        json!({ "id": super::call_id(first + i), "index": first + i, "type": "function", "function": function })
    };
    list.iter().enumerate().map(one).collect()
}

fn usage(s: &GenStats) -> Value {
    json!({
        "prompt_tokens": s.prompt_tokens,
        "completion_tokens": s.generated,
        "total_tokens": s.prompt_tokens + s.generated,
        "prompt_tokens_details": { "cached_tokens": s.cached_tokens },
    })
}

fn parse(b: &Value, s: &Server) -> Result<Ask> {
    // Saying no is better than ignoring something the program counts on.
    let tools = if b["tool_choice"] == "none" { Tools::default() } else { Tools::parse(&b["tools"])? };
    let name = b["model"].as_str().unwrap_or("");
    let (model, facts) = s.find(name).with_context(|| not_found(name))?;
    let style = style(name, &facts, &tools)?;
    let mut messages = parse_messages(&b["messages"], style)?;
    tools.announce(&mut messages, style);
    ensure!(b["n"].as_u64().unwrap_or(1) == 1, "KVLM writes one reply per request");
    let format = b["response_format"]["type"].as_str().unwrap_or("text");
    ensure!(format == "text", "KVLM cannot enforce the response format {format}");
    let effort = b["reasoning_effort"].as_str().or(b["reasoning"]["effort"].as_str());
    let max = b["max_completion_tokens"].as_u64().or(b["max_tokens"].as_u64()).map(|n| n.max(1) as usize);
    let thinking = thinking(&facts, effort.map(|e| e != "none"));
    let own = SamplingParams::recommended(&facts.arch, thinking);
    Ok(Ask {
        model,
        prompt: Prompt::Chat(messages),
        params: s.params(sampling(b, "", own)?, max),
        thinking,
        stop: stop_strings(&b["stop"]),
        tools,
    })
}

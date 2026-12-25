//! `kvlm-cli serve`: the chat part of the OpenAI HTTP API, for other programs on this computer.
//!
//! Only this computer can connect, and web pages cannot use the server behind your back: requests
//! must name a local host, and a browser's `Origin` must be local too. Replies are written one at
//! a time; further requests wait.

use anyhow::{Context, Result};
use kvlm_core::{
    Engine, Event, GenParams, GenStats, SamplingParams, Speculation, StopReason,
    chat::{Message, Role, build_prompt},
    tokenizer::StreamDecoder,
};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream},
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const MODEL: &str = "lfm3-1.7b";
const MAX_HEAD: u64 = 64 << 10;
const MAX_BODY: usize = 16 << 20;

pub fn serve(engine: Engine, port: u16, draft: Speculation) -> Result<()> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).with_context(|| format!("cannot use port {port}"))?;
    eprintln!("KVLM answers at http://127.0.0.1:{port}/v1 as model {MODEL}. Press Ctrl+C to stop.");
    let engine = Arc::new(Mutex::new(engine));
    for stream in listener.incoming().flatten() {
        let engine = engine.clone();
        std::thread::spawn(move || {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
            // An error here means the client went away.
            let _ = handle(stream, &engine, draft);
        });
    }
    Ok(())
}

struct Http {
    method: String,
    path: String,
    host: String,
    origin: Option<String>,
    body: Vec<u8>,
}

fn read_request(stream: &TcpStream) -> Result<Http> {
    let mut r = BufReader::new(stream);
    let mut head = r.by_ref().take(MAX_HEAD);
    let mut line = String::new();
    head.read_line(&mut line)?;
    let mut words = line.split_whitespace();
    let (method, path) = (words.next().unwrap_or("").to_owned(), words.next().unwrap_or("").to_owned());
    let (mut host, mut origin, mut length) = (String::new(), None, 0usize);
    loop {
        line.clear();
        anyhow::ensure!(head.read_line(&mut line)? > 0, "the request headers are incomplete");
        let Some((name, value)) = line.trim_end().split_once(':') else {
            break;
        };
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "host" => host = value.to_owned(),
            "origin" => origin = Some(value.to_owned()),
            "content-length" => length = value.parse()?,
            "transfer-encoding" => anyhow::bail!("send the request with a Content-Length"),
            _ => {}
        }
    }
    anyhow::ensure!(length <= MAX_BODY, "the request is too large");
    let mut body = vec![0; length];
    r.read_exact(&mut body)?;
    Ok(Http { method, path, host, origin, body })
}

/// `localhost`, `127.0.0.1` or `[::1]`, with or without a port.
fn is_local(host: &str) -> bool {
    let name = match host.rsplit_once(':') {
        Some((name, port)) if port.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => host,
    };
    matches!(name, "localhost" | "127.0.0.1" | "[::1]")
}

fn handle(mut stream: TcpStream, engine: &Mutex<Engine>, draft: Speculation) -> Result<()> {
    let http = match read_request(&stream) {
        Ok(h) => h,
        Err(e) => return error(&mut stream, "", 400, &e.to_string()),
    };
    let cors = match &http.origin {
        None => String::new(),
        Some(o) if o.strip_prefix("http://").or(o.strip_prefix("https://")).is_some_and(is_local) => format!(
            "Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\nAccess-Control-Allow-Headers: content-type, authorization\r\n"
        ),
        Some(_) => return error(&mut stream, "", 403, "only pages on this computer may use KVLM"),
    };
    if !is_local(&http.host) {
        return error(&mut stream, "", 403, "only this computer may use KVLM");
    }
    let path = http.path.split('?').next().unwrap_or("");
    match (http.method.as_str(), path) {
        ("OPTIONS", _) => respond(&mut stream, &cors, 204, &Value::Null),
        ("GET", "/v1/models") => {
            let model = json!({ "id": MODEL, "object": "model", "created": 0, "owned_by": "LiquidAI" });
            respond(&mut stream, &cors, 200, &json!({ "object": "list", "data": [model] }))
        }
        ("POST", "/v1/chat/completions") => {
            let wanted = serde_json::from_slice(&http.body).context("the body is not JSON").and_then(|b| Chat::parse(&b, draft));
            match wanted {
                Ok(c) => chat(&mut stream, &cors, engine, &c),
                Err(e) => error(&mut stream, &cors, 400, &e.to_string()),
            }
        }
        _ => error(&mut stream, &cors, 404, "KVLM has /v1/models and /v1/chat/completions"),
    }
}

fn respond(stream: &mut TcpStream, extra: &str, status: u16, body: &Value) -> Result<()> {
    let text = if body.is_null() { String::new() } else { body.to_string() };
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\n{extra}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    )?;
    Ok(())
}

fn error(stream: &mut TcpStream, extra: &str, status: u16, message: &str) -> Result<()> {
    respond(stream, extra, status, &json!({ "error": { "message": message, "type": "invalid_request_error" } }))
}

/// A checked chat request.
struct Chat {
    messages: Vec<Message>,
    params: GenParams,
    thinking: bool,
    stop: Vec<String>,
    stream: bool,
    usage: bool,
}

impl Chat {
    fn parse(b: &Value, draft: Speculation) -> Result<Self> {
        // Saying no is better than ignoring something the client counts on.
        anyhow::ensure!(b["tools"].as_array().is_none_or(Vec::is_empty), "KVLM cannot call tools");
        anyhow::ensure!(b["n"].as_u64().unwrap_or(1) == 1, "KVLM writes one reply per request");
        let format = b["response_format"]["type"].as_str().unwrap_or("text");
        anyhow::ensure!(format == "text", "KVLM cannot enforce the response format {format}");
        let list = b["messages"].as_array().filter(|m| !m.is_empty()).context("`messages` is missing or empty")?;
        let mut messages = vec![];
        for m in list {
            let role = match m["role"].as_str().unwrap_or("") {
                "system" | "developer" => Role::System,
                "user" => Role::User,
                "assistant" => Role::Assistant,
                r => anyhow::bail!("KVLM does not know the role `{r}`"),
            };
            let content = match &m["content"] {
                Value::String(s) => s.clone(),
                Value::Array(parts) => parts
                    .iter()
                    .map(|p| p["text"].as_str().context("KVLM reads text only"))
                    .collect::<Result<Vec<_>>>()?
                    .join("\n"),
                _ => anyhow::bail!("a message has no text"),
            };
            messages.push(Message::new(role, content));
        }
        let mut sampling = SamplingParams::default();
        let number = |name: &str, low: f64, high: f64| -> Result<Option<f32>> {
            let v = &b[name];
            if v.is_null() {
                return Ok(None);
            }
            let x = v.as_f64().filter(|x| (low..=high).contains(x));
            Ok(Some(x.with_context(|| format!("`{name}` has to be a number from {low} to {high}"))? as f32))
        };
        if let Some(t) = number("temperature", 0.0, 2.0)? {
            sampling.temperature = t;
            if t == 0.0 {
                sampling = SamplingParams::greedy();
            }
        }
        sampling.top_p = number("top_p", 0.0, 1.0)?.unwrap_or(sampling.top_p);
        sampling.seed = b["seed"].as_u64().unwrap_or(0);
        let max = b["max_completion_tokens"].as_u64().or(b["max_tokens"].as_u64()).unwrap_or(4096).max(1) as usize;
        let stop = match &b["stop"] {
            Value::String(s) => vec![s.clone()],
            Value::Array(a) => a.iter().filter_map(|s| s.as_str().map(str::to_owned)).collect(),
            _ => vec![],
        };
        Ok(Self {
            messages,
            params: GenParams { max_tokens: max, sampling, speculation: draft, ..Default::default() },
            thinking: b["reasoning_effort"].as_str() != Some("none"),
            stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
            stream: b["stream"].as_bool().unwrap_or(false),
            usage: b["stream_options"]["include_usage"].as_bool().unwrap_or(false),
        })
    }
}

/// Splits streamed text into reasoning and answer, and ends the answer at a stop string.
struct Splitter<'a> {
    thinking: bool,
    started: bool,
    stopped: bool,
    stop: &'a [String],
    held: String,
}

impl<'a> Splitter<'a> {
    fn new(thinking: bool, stop: &'a [String]) -> Self {
        Self { thinking, started: false, stopped: false, stop, held: String::new() }
    }

    /// Returns new reasoning and new answer text. Text that may be the beginning of a marker is
    /// held back until more arrives, or until `last`.
    fn push(&mut self, text: &str, last: bool) -> (String, String) {
        const END: &str = "</think>";
        self.held.push_str(text);
        let (mut reasoning, mut answer) = (String::new(), String::new());
        if self.thinking {
            if let Some(at) = self.held.find(END) {
                reasoning = self.held[..at].to_owned();
                self.held.drain(..at + END.len());
                self.thinking = false;
            } else {
                let keep = if last { 0 } else { partial(&self.held, END) };
                reasoning = self.held.drain(..self.held.len() - keep).collect();
            }
        }
        if !self.thinking && !self.stopped {
            if !self.started {
                self.held = self.held.trim_start().to_owned();
                self.started = !self.held.is_empty();
            }
            if let Some(at) = self.stop.iter().filter_map(|s| self.held.find(s.as_str())).min() {
                answer = self.held[..at].to_owned();
                self.held.clear();
                self.stopped = true;
            } else {
                let keep = if last { 0 } else { self.stop.iter().map(|s| partial(&self.held, s)).max().unwrap_or(0) };
                answer = self.held.drain(..self.held.len() - keep).collect();
            }
        }
        (reasoning, answer)
    }
}

/// How many bytes at the end of `text` could be the start of `marker`.
fn partial(text: &str, marker: &str) -> usize {
    (1..marker.len()).rev().filter(|&n| marker.is_char_boundary(n)).find(|&n| text.ends_with(&marker[..n])).unwrap_or(0)
}

fn usage(s: &GenStats) -> Value {
    json!({
        "prompt_tokens": s.prompt_tokens,
        "completion_tokens": s.generated,
        "total_tokens": s.prompt_tokens + s.generated,
        "prompt_tokens_details": { "cached_tokens": s.cached_tokens },
    })
}

fn chat(stream: &mut TcpStream, cors: &str, engine: &Mutex<Engine>, c: &Chat) -> Result<()> {
    let mut e = engine.lock().unwrap_or_else(|p| p.into_inner());
    let created = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let id = format!("chatcmpl-{:x}", SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos());
    let prompt = match build_prompt(&e.tokenizer, &c.messages, c.thinking) {
        Ok(p) => p,
        Err(e) => return error(stream, cors, 500, &e.to_string()),
    };
    let tok = e.tokenizer.clone();
    let chunk = |delta: Value, finish: Value| {
        let choice = json!({ "index": 0, "delta": delta, "finish_reason": finish });
        json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": MODEL, "choices": [choice] })
    };
    let mut decoder = StreamDecoder::default();
    let mut split = Splitter::new(c.thinking, &c.stop);
    let (mut reasoning, mut answer) = (String::new(), String::new());
    let mut opened = false;
    let mut lost = false;
    // The headers wait for the first token, so that an early failure is still a plain error.
    let mut send = |stream: &mut TcpStream, r: String, a: String| -> Result<()> {
        if c.stream {
            if !opened {
                write!(stream, "HTTP/1.1 200 OK\r\n{cors}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
                write!(stream, "data: {}\n\n", chunk(json!({ "role": "assistant", "content": "" }), Value::Null))?;
                opened = true;
            }
            for (name, text) in [("reasoning_content", &r), ("content", &a)] {
                if !text.is_empty() {
                    write!(stream, "data: {}\n\n", chunk(json!({ name: text }), Value::Null))?;
                }
            }
        }
        reasoning += &r;
        answer += &a;
        Ok(())
    };
    let result = e.generate(&prompt, &c.params, |ev| {
        let Event::Tokens { ids, .. } = ev else { return true };
        let text: String = ids.iter().filter(|&&t| t != tok.eos).map(|&t| decoder.push(tok.piece(t))).collect();
        let (r, a) = split.push(&text, false);
        lost = send(stream, r, a).is_err();
        !lost && !split.stopped
    });
    drop(e);
    anyhow::ensure!(!lost, "the client went away");
    let stats = match result {
        Ok(s) => s,
        // The context limit is the usual cause.
        Err(e) => return error(stream, cors, 400, &e.to_string()),
    };
    let (r, a) = split.push("", true);
    send(stream, r, a)?;
    let ended = split.stopped || stats.stop == StopReason::EndOfTurn;
    let finish = if ended { "stop" } else { "length" };
    if c.stream {
        write!(stream, "data: {}\n\n", chunk(json!({}), json!(finish)))?;
        if c.usage {
            let mut last = chunk(json!({}), Value::Null);
            last["choices"] = json!([]);
            last["usage"] = usage(&stats);
            write!(stream, "data: {last}\n\n")?;
        }
        write!(stream, "data: [DONE]\n\n")?;
        return Ok(());
    }
    let mut message = json!({ "role": "assistant", "content": answer });
    if c.thinking {
        message["reasoning_content"] = json!(reasoning.trim());
    }
    let choice = json!({ "index": 0, "message": message, "finish_reason": finish });
    let body = json!({
        "id": id, "object": "chat.completion", "created": created, "model": MODEL, "choices": [choice], "usage": usage(&stats),
    });
    respond(stream, cors, 200, &body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(thinking: bool, stop: &[&str], pieces: &[&str]) -> (String, String, bool) {
        let stop: Vec<String> = stop.iter().map(|s| s.to_string()).collect();
        let mut s = Splitter::new(thinking, &stop);
        let mut out = (String::new(), String::new(), false);
        for (i, p) in pieces.iter().chain(&[""]).enumerate() {
            let (r, a) = s.push(p, i == pieces.len());
            out.0 += &r;
            out.1 += &a;
        }
        out.2 = s.stopped;
        out
    }

    #[test]
    fn markers_split_over_pieces_are_found() {
        assert_eq!(run(true, &[], &["hm", "m</th", "ink>\n\nYe", "s"]), ("hmm".into(), "Yes".into(), false));
        assert_eq!(run(false, &["END"], &["one E", "N", "D two"]), ("".into(), "one ".into(), true));
        assert_eq!(run(false, &["END"], &["one E", "N"]), ("".into(), "one EN".into(), false));
        assert_eq!(run(true, &["b"], &["abc</think>abc"]), ("abc".into(), "a".into(), true));
        assert_eq!(run(true, &[], &["cut </thi"]), ("cut </thi".into(), "".into(), false));
    }

    #[test]
    fn only_local_names_pass() {
        for ok in ["localhost", "localhost:8080", "127.0.0.1:1", "[::1]:8080", "[::1]"] {
            assert!(is_local(ok), "{ok}");
        }
        for bad in ["", "example.com", "localhost.example.com:80", "127.0.0.1.example.com", "192.168.1.5:8080"] {
            assert!(!is_local(bad), "{bad}");
        }
    }
}

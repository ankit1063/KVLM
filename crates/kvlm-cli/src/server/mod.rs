//! `kvlm-cli serve`: lets other programs on this computer use the model.
//!
//! The server speaks Ollama's API on Ollama's port, and the chat part of the OpenAI API that
//! Ollama also offers, so programs made for Ollama work unchanged. Only this computer can
//! connect, and websites are turned away. Replies are written one at a time; further requests
//! wait. One model is loaded at a time, and another one takes its place when a program asks for it.

mod http;
mod ollama;
mod openai;
mod tools;

use anyhow::{Context, Result, bail, ensure};
use http::{Reply, Request};
use kvlm_core::{
    Engine, EngineOptions, Event, GenParams, GenStats, Model, SamplingParams, Speculation, StopReason,
    chat::{Message, Role, Thinks, build_prompt},
    gpu::Gpu,
    library::{self, Facts},
    tokenizer::{Reader, Tokenizer},
};
use serde_json::Value;
use std::{
    collections::HashMap,
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    path::PathBuf,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tools::{Call, Style, Tools};

/// Where programs expect Ollama.
const OLLAMA_PORT: u16 = 11434;
/// Used when a real Ollama already has its port.
const SPARE_PORT: u16 = 11435;

/// What `serve` was started with.
pub struct Settings {
    pub model: Model,
    /// The drafter, GPU and cache format. The model file is filled in for every load.
    pub engine: EngineOptions,
    pub draft: Speculation,
    pub copy: bool,
}

struct Server {
    engine: Mutex<Option<(PathBuf, Engine)>>,
    /// How many requests want the engine now.
    waiting: AtomicUsize,
    /// The loaded model and its GPU, readable while the engine is busy.
    loaded: Mutex<Option<(Model, Arc<Gpu>)>>,
    /// What is known about each file. `None` for those that KVLM cannot run.
    facts: Mutex<HashMap<PathBuf, Option<Arc<Facts>>>>,
    settings: Settings,
}

/// A mutex stays usable after a panic in another request.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Opens the port. Without a choice it is Ollama's, or the next one if Ollama is running.
pub fn listen(port: Option<u16>) -> Result<TcpListener> {
    // Windows can let two programs share a port when one of them listens on all addresses,
    // so ask whether anybody answers there first.
    let open = |p: u16| {
        let at = SocketAddr::from((Ipv4Addr::LOCALHOST, p));
        ensure!(p == 0 || TcpStream::connect_timeout(&at, Duration::from_millis(300)).is_err(), "port {p} is in use");
        TcpListener::bind(at).with_context(|| format!("cannot use port {p}"))
    };
    if let Some(p) = port {
        return open(p);
    }
    open(OLLAMA_PORT).or_else(|_| {
        eprintln!("Port {OLLAMA_PORT} is taken, probably by Ollama. Using {SPARE_PORT} instead.");
        open(SPARE_PORT)
    })
}

pub fn serve(listener: TcpListener, settings: Settings) -> Result<()> {
    let at = listener.local_addr()?;
    let first = settings.model.clone();
    let server = Arc::new(Server {
        engine: Mutex::new(None),
        waiting: AtomicUsize::new(0),
        loaded: Mutex::new(None),
        facts: Mutex::default(),
        settings,
    });
    drop(server.engine(&first)?);
    eprintln!("KVLM answers like Ollama at http://{at}. {} is loaded. Press Ctrl+C to stop.", first.name);
    let free = server.clone();
    std::thread::spawn(move || {
        if let Some((_, e)) = lock(&free.engine).as_mut() {
            // Only for speed, so a failure here does not matter.
            let _ = e.warm_up(|| free.waiting.load(Ordering::Relaxed) == 0);
        }
    });
    for stream in listener.incoming().flatten() {
        let server = server.clone();
        std::thread::spawn(move || {
            let start = Instant::now();
            let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
            let _ = stream.set_nodelay(true);
            let request = Request::read(&stream);
            let mut reply = Reply::new(stream);
            let request = match request {
                Ok(q) => q,
                Err(e) => {
                    let _ = ollama::error(&mut reply, 400, &e.to_string());
                    return;
                }
            };
            // An error here means that the program went away.
            let gone = server.answer(&request, &mut reply).is_err();
            // Like Ollama's log: no text of any conversation, only what was called.
            eprintln!(
                "{}  {}  {:>9.3} s  {:<7} {}{}",
                &ollama::timestamp(SystemTime::now())[11..19],
                reply.status,
                start.elapsed().as_secs_f64(),
                request.method.escape_debug(),
                request.path.escape_debug(),
                if gone { "  (disconnected)" } else { "" }
            );
        });
    }
    Ok(())
}

/// What to continue.
enum Prompt {
    Chat(Vec<Message>),
    /// Text for the model as it is, without the chat format.
    Raw(String),
}

/// A checked request for text.
struct Ask {
    model: Model,
    prompt: Prompt,
    params: GenParams,
    thinking: bool,
    stop: Vec<String>,
    tools: Tools,
}

/// A finished reply.
struct Written {
    reasoning: String,
    answer: String,
    calls: Vec<Call>,
    /// `stop` or `length`.
    finish: &'static str,
    stats: GenStats,
}

impl Server {
    fn answer(&self, q: &Request, r: &mut Reply) -> Result<()> {
        let openai = q.path.starts_with("/v1/");
        let fail = if openai { openai::error } else { ollama::error };
        r.head_only = q.method == "HEAD";
        match q.check_local() {
            Ok(headers) => r.headers = headers,
            Err(e) => return fail(r, 403, &e.to_string()),
        }
        match (q.method.as_str(), q.path.as_str()) {
            ("OPTIONS", _) => return r.text(204, "text/plain", ""),
            ("GET" | "HEAD", "/") => return r.text(200, "text/plain; charset=utf-8", "KVLM is running"),
            ("GET" | "HEAD", "/api/version") => return r.json(200, &serde_json::json!({ "version": ollama::VERSION })),
            ("GET" | "HEAD", "/api/tags") => return r.json(200, &ollama::tags(self)),
            ("GET", "/api/ps") => return r.json(200, &ollama::ps(self)),
            ("GET", "/v1/models") => return openai::models(self, r),
            ("GET", p) if p.starts_with("/v1/models/") => return openai::one_model(self, r, &p["/v1/models/".len()..]),
            ("POST", _) => {}
            _ => return fail(r, 404, "KVLM does not have this address"),
        }
        let known = ["/api/chat", "/api/generate", "/api/show", "/api/pull", "/v1/chat/completions"];
        if !known.contains(&q.path.as_str()) {
            return fail(r, 404, &format!("KVLM does not have {}", q.path));
        }
        let b = match ollama::body(&q.body) {
            Ok(b) => b,
            Err(e) => return fail(r, 400, &e.to_string()),
        };
        match q.path.as_str() {
            "/api/chat" => ollama::write(self, r, &b, ollama::Kind::Chat),
            "/api/generate" => ollama::write(self, r, &b, ollama::Kind::Generate),
            "/api/show" => ollama::show(self, r, &b),
            "/api/pull" => ollama::pull(self, r, &b),
            _ => openai::chat(self, r, &b),
        }
    }

    /// What the file says, or `None` if KVLM cannot run it.
    fn facts(&self, m: &Model) -> Option<Arc<Facts>> {
        let mut known = lock(&self.facts);
        known.entry(m.path.clone()).or_insert_with(|| m.facts().ok().map(Arc::new)).clone()
    }

    /// The models that KVLM can run.
    fn models(&self) -> Vec<(Model, Arc<Facts>)> {
        library::list().into_iter().filter_map(|m| self.facts(&m).map(|f| (m, f))).collect()
    }

    /// A model by the name that a program used.
    fn find(&self, name: &str) -> Option<(Model, Arc<Facts>)> {
        let own = &self.settings.model;
        let m = if own.is(name) { own.clone() } else { library::list().into_iter().find(|m| m.is(name))? };
        let facts = self.facts(&m)?;
        Some((m, facts))
    }

    /// The engine with this model in it, once it is free.
    fn engine(&self, m: &Model) -> Result<MutexGuard<'_, Option<(PathBuf, Engine)>>> {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let mut e = lock(&self.engine);
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        if e.as_ref().is_none_or(|(path, _)| *path != m.path) {
            // Free the old model first: both may not fit in GPU memory together.
            self.unload(&mut e);
            let draft = m.draft.clone().filter(|_| self.settings.draft != Speculation::Off);
            let options = EngineOptions { model: m.path.clone(), draft, ..self.settings.engine.clone() };
            let new = Engine::load(&options, |_| {})?;
            *lock(&self.loaded) = Some((m.clone(), new.gpu().clone()));
            *e = Some((m.path.clone(), new));
        }
        Ok(e)
    }

    fn unload(&self, engine: &mut Option<(PathBuf, Engine)>) {
        *engine = None;
        *lock(&self.loaded) = None;
    }

    fn params(&self, sampling: SamplingParams, max: Option<usize>) -> GenParams {
        GenParams {
            max_tokens: max.unwrap_or(4096),
            sampling,
            speculation: self.settings.draft,
            copy_drafts: self.settings.copy,
            ..Default::default()
        }
    }

    /// Write a reply. `send` gets the new parts; an error from it means that nobody is listening
    /// any more, and ends the reply.
    fn write(&self, ask: &Ask, mut send: impl FnMut(&Piece) -> Result<()>) -> Result<Written> {
        let mut guard = self.engine(&ask.model)?;
        let (_, e) = guard.as_mut().context("the model is not loaded")?;
        let tok = e.tokenizer.clone();
        let prompt = ask.prompt.tokens(&tok, ask.thinking)?;
        let mut reader = Reader::new(tok.clone(), ask.thinking);
        let mut split = Splitter::new(ask.thinking, &ask.stop, &ask.tools);
        let raw = matches!(ask.prompt, Prompt::Raw(_));
        // Spaces at the start belong to the text there.
        split.started = raw;
        let (open, close) = (tok.special("<think>"), tok.special("</think>"));
        let mut all = Piece::default();
        let mut lost = None;
        let stats = e.generate(&prompt, &ask.params, |ev| {
            let Event::Tokens { ids, .. } = ev else { return true };
            let mut new = Piece::default();
            for &t in ids.iter().filter(|&&t| !tok.is_end(t)) {
                if !raw && !split.thinking && (Some(t) == open || Some(t) == close) {
                    // Asked not to reason, the model sometimes does so anyway, or writes its
                    // answer, a stray `</think>` and the answer again.
                    split.thinking = Some(t) == open && !split.started;
                    split.stopped |= Some(t) == close && split.started && split.tools.is_empty();
                } else {
                    split.push(&reader.push(t), false, &mut new);
                }
                if split.stopped {
                    break;
                }
            }
            lost = send(&new).err();
            all.add(new);
            lost.is_none() && !split.stopped
        })?;
        drop(guard);
        if let Some(e) = lost {
            return Err(e);
        }
        let mut new = Piece::default();
        split.push("", true, &mut new);
        send(&new)?;
        all.add(new);
        let ended = split.stopped || stats.stop == StopReason::EndOfTurn;
        Ok(Written {
            reasoning: all.reasoning.trim().to_owned(),
            answer: all.answer,
            calls: all.calls,
            finish: if ended { "stop" } else { "length" },
            stats,
        })
    }
}

impl Prompt {
    fn tokens(&self, tok: &Tokenizer, thinking: bool) -> Result<Vec<u32>> {
        match self {
            Prompt::Chat(m) => build_prompt(tok, m, thinking),
            Prompt::Raw(text) => Ok(tok.bos.into_iter().chain(tok.encode(text, true)).collect()),
        }
    }
}

impl Piece {
    fn add(&mut self, more: Piece) {
        self.reasoning += &more.reasoning;
        self.answer += &more.answer;
        self.calls.extend(more.calls);
    }
}

fn parse_messages(v: &Value, style: Style) -> Result<Vec<Message>> {
    let list = v.as_array().filter(|m| !m.is_empty()).context("`messages` is missing or empty")?;
    list.iter()
        .map(|m| {
            let role = match m["role"].as_str().unwrap_or("") {
                "system" | "developer" => Role::System,
                "user" => Role::User,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                r => bail!("KVLM does not know the role `{r}`"),
            };
            ensure!(m["images"].as_array().is_none_or(Vec::is_empty), "KVLM reads text only");
            let mut content = match &m["content"] {
                Value::String(s) => s.clone(),
                Value::Array(parts) => parts
                    .iter()
                    .map(|p| p["text"].as_str().context("KVLM reads text only"))
                    .collect::<Result<Vec<_>>>()?
                    .join("\n"),
                Value::Null if role == Role::Assistant => String::new(),
                _ => bail!("a message has no text"),
            };
            content += &tools::render_calls(&m["tool_calls"], style)?;
            let mut message = Message::new(role, content);
            // Ollama's name for it, and the one Ollama uses in the OpenAI API.
            let thinking = m["thinking"].as_str().or(m["reasoning"].as_str());
            message.thinking = thinking.unwrap_or("").to_owned();
            Ok(message)
        })
        .collect()
}

/// Whether the model will reason, given what the program asked for.
fn thinking(f: &Facts, wanted: Option<bool>) -> bool {
    match f.thinks {
        Thinks::Never => false,
        Thinks::OnRequest => wanted.unwrap_or(true),
        Thinks::Always => true,
    }
}

/// The way this model calls tools, and an error if a program needs one and there is none.
fn style(name: &str, f: &Facts, tools: &Tools) -> Result<Style> {
    let known = Style::of(f.format);
    ensure!(known.is_some() || tools.is_empty(), "\"{name}\" does not support tools");
    Ok(known.unwrap_or(Style::Json))
}

/// Sampling settings, which have the same names in both APIs. `p` has the model's defaults. `penalty` names the field for the
/// repetition penalty, which only Ollama has.
fn sampling(o: &Value, penalty: &str, mut p: SamplingParams) -> Result<SamplingParams> {
    let number = |name: &str, low: f64, high: f64| -> Result<Option<f32>> {
        let v = &o[name];
        if v.is_null() {
            return Ok(None);
        }
        let x = v.as_f64().filter(|x| (low..=high).contains(x));
        Ok(Some(x.with_context(|| format!("`{name}` has to be a number from {low} to {high}"))? as f32))
    };
    if let Some(t) = number("temperature", 0.0, 2.0)? {
        p.temperature = t;
        if t == 0.0 {
            p = SamplingParams::greedy();
        }
    }
    p.top_p = number("top_p", 0.0, 1.0)?.unwrap_or(p.top_p);
    if let Some(k) = o["top_k"].as_u64() {
        p.top_k = k as usize;
    }
    if !penalty.is_empty() {
        p.repeat_penalty = number(penalty, 0.1, 10.0)?.unwrap_or(p.repeat_penalty);
    }
    // Without a seed, asking again gives another reply. Ollama writes -1 for that.
    p.seed = match o["seed"].as_i64() {
        Some(s) if s >= 0 => s as u64,
        _ => SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_nanos() as u64),
    };
    Ok(p)
}

/// A name for a tool call, by which its result refers to it.
fn call_id(index: usize) -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_nanos() as u64);
    format!("call_{:08x}{index}", now as u32 ^ (now >> 32) as u32)
}

fn stop_strings(v: &Value) -> Vec<String> {
    let list = match v {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().filter_map(|s| s.as_str().map(str::to_owned)).collect(),
        _ => vec![],
    };
    list.into_iter().filter(|s| !s.is_empty()).collect()
}

/// New parts of a reply.
#[derive(Default)]
struct Piece {
    reasoning: String,
    answer: String,
    calls: Vec<Call>,
}

/// Splits streamed text into reasoning, answer and tool calls, and ends the answer at a stop
/// string.
struct Splitter<'a> {
    thinking: bool,
    started: bool,
    stopped: bool,
    stop: &'a [String],
    tools: &'a Tools,
    held: String,
}

impl<'a> Splitter<'a> {
    fn new(thinking: bool, stop: &'a [String], tools: &'a Tools) -> Self {
        Self { thinking, started: false, stopped: false, stop, tools, held: String::new() }
    }

    /// Text that may be the beginning of a marker is held back until more arrives, or until
    /// `last`.
    fn push(&mut self, text: &str, last: bool, out: &mut Piece) {
        const END: &str = "</think>";
        self.held.push_str(text);
        if self.thinking {
            if let Some(at) = self.held.find(END) {
                out.reasoning += &self.held[..at];
                self.held.drain(..at + END.len());
                self.thinking = false;
            } else {
                let keep = if last { 0 } else { partial(&self.held, END) };
                out.reasoning.extend(self.held.drain(..self.held.len() - keep));
            }
        }
        while !self.thinking && !self.stopped {
            if !self.started {
                self.held = self.held.trim_start().to_owned();
                self.started = !self.held.is_empty();
            }
            let call = if self.tools.is_empty() { None } else { self.held.find(tools::START) };
            let plain = &self.held[..call.unwrap_or(self.held.len())];
            if let Some(at) = self.stop.iter().filter_map(|s| plain.find(s.as_str())).min() {
                out.answer += &plain[..at];
                self.held.clear();
                self.stopped = true;
            } else if let Some(at) = call {
                // The empty lines before a call belong to the call.
                out.answer += plain.trim_end();
                self.held.drain(..at);
                if let Some(end) = self.held.find(tools::END) {
                    let block: String = self.held.drain(..end + tools::END.len()).collect();
                    match self.tools.read_call(&block[tools::START.len()..end]) {
                        Some(c) => out.calls.push(c),
                        None => out.answer += &block,
                    }
                    // Another call may follow after empty lines.
                    self.started = false;
                    continue;
                }
                if last {
                    out.answer += &std::mem::take(&mut self.held);
                }
            } else {
                let mut keep = self.stop.iter().map(|s| partial(plain, s)).max().unwrap_or(0);
                if !self.tools.is_empty() {
                    keep = keep.max(partial(plain, tools::START));
                    keep = plain.len() - plain[..plain.len() - keep].trim_end().len();
                }
                let keep = if last { 0 } else { keep };
                out.answer.extend(self.held.drain(..self.held.len() - keep));
            }
            break;
        }
    }
}

/// How many bytes at the end of `text` could be the start of `marker`.
fn partial(text: &str, marker: &str) -> usize {
    (1..marker.len()).rev().filter(|&n| marker.is_char_boundary(n)).find(|&n| text.ends_with(&marker[..n])).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(thinking: bool, stop: &[&str], tools: &Tools, pieces: &[&str]) -> (Piece, bool) {
        let stop: Vec<String> = stop.iter().map(|s| s.to_string()).collect();
        let mut s = Splitter::new(thinking, &stop, tools);
        let mut out = Piece::default();
        for (i, p) in pieces.iter().chain(&[""]).enumerate() {
            s.push(p, i == pieces.len(), &mut out);
        }
        (out, s.stopped)
    }

    #[test]
    fn markers_split_over_pieces_are_found() {
        let check = |thinking, stop: &[&str], pieces: &[&str], reasoning: &str, answer: &str, stopped| {
            let (p, s) = run(thinking, stop, &Tools::default(), pieces);
            assert_eq!((p.reasoning.as_str(), p.answer.as_str(), s), (reasoning, answer, stopped));
        };
        check(true, &[], &["hm", "m</th", "ink>\n\nYe", "s"], "hmm", "Yes", false);
        check(false, &["END"], &["one E", "N", "D two"], "", "one ", true);
        check(false, &["END"], &["one E", "N"], "", "one EN", false);
        check(true, &["b"], &["abc</think>abc"], "abc", "a", true);
        check(true, &[], &["cut </thi"], "cut </thi", "", false);
        check(false, &[], &["<tool_call>x</tool_call>"], "", "<tool_call>x</tool_call>", false);
    }

    #[test]
    fn tool_calls_are_taken_out_of_the_text() {
        let tools = Tools::parse(&serde_json::json!([{ "name": "f" }])).unwrap();
        let call = "<tool_call>\n<function=f>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>";
        let text = format!("On it.\n\n{call}\n\n{call}\n");
        // Whole, and one character at a time.
        let letters: Vec<String> = text.chars().map(String::from).collect();
        for pieces in [vec![text.as_str()], letters.iter().map(String::as_str).collect()] {
            let (p, _) = run(false, &["1"], &tools, &pieces);
            assert_eq!(p.answer, "On it.");
            assert_eq!(p.calls.len(), 2);
            assert_eq!(p.calls[1].arguments["n"], 1);
        }
        let (p, _) = run(false, &[], &tools, &["a <b> \n", "c <tool_call>\n<func"]);
        assert_eq!((p.answer.as_str(), p.calls.len()), ("a <b> \nc<tool_call>\n<func", 0));
    }

}

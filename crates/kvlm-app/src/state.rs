//! Everything the window shows, and how engine updates change it.

use crate::worker::{self, Command, Link, Update};
use kvlm_core::{
    GenParams, GenStats, KvPrecision, Model, SamplingParams, Speculation, StopReason,
    chat::{Message, Role, Thinks, split_reply},
    fetch,
    library::{self, Facts},
    memory::{self, Memory},
};
use rune::{TextEdit, Waker};
use rune_kit::SelectState;
use std::{collections::VecDeque, time::Instant};

/// From this many bytes of typed or pasted text on, the model starts to read before it is sent.
const READ_AHEAD: usize = 600;
/// Rounds kept for the strip in the engine panel.
pub const STRIP: usize = 46;

#[derive(Clone, Copy)]
pub struct Round {
    pub gained: usize,
    pub drafted: bool,
}

pub enum Stage {
    /// The model files are missing.
    NeedsModel { error: Option<String> },
    Downloading { done: u64, total: u64, per_second: f64 },
    Loading(f32),
    Broken(String),
    Ready,
}

pub struct Turn {
    pub user: String,
    /// Facts from earlier chats that went to the model with it.
    pub recalled: String,
    /// Raw output, reasoning included.
    pub raw: String,
    pub thinking: bool,
    pub thought_tokens: usize,
    pub thought_seconds: f64,
    /// `None` follows the default: open while the model is still thinking.
    pub show_thoughts: Option<bool>,
    pub stats: GenStats,
    pub done: bool,
    pub error: Option<String>,
    /// Set when a looped network answered in place of the model.
    pub solved: Option<Solved>,
}

pub struct Solved {
    pub title: &'static str,
    pub loops: usize,
    pub seconds: f64,
}

impl Turn {
    pub fn parts(&self) -> (&str, Option<&str>) {
        split_reply(&self.raw, self.thinking)
    }
}

pub struct App {
    pub link: Option<Link>,
    pub stage: Stage,
    /// The models to choose from. Empty until the disk has been searched.
    pub models: Vec<(Model, Facts)>,
    /// The loaded model, or the one being loaded.
    pub model: Option<Model>,
    pub picker: SelectState,
    pub device: String,
    arch: String,
    pub thinks: Thinks,
    pub drafter: bool,
    pub turns: Vec<Turn>,
    pub draft: TextEdit,
    /// The draft that the engine was last given to read ahead.
    offered: String,
    pub thinking: bool,
    pub temperature: f32,
    pub speculation: Speculation,
    pub kv: KvPrecision,
    /// Let looped networks answer puzzles.
    pub solvers: bool,
    /// What KVLM knows about the user. `None` if the file cannot be read.
    pub memory: Option<Memory>,
    /// Use the memory, and add to it.
    pub remember: bool,
    pub busy: bool,
    /// A looped network is at work.
    pub solving: bool,
    /// Prompt progress until the first token arrives.
    pub prompt: Option<(usize, usize)>,
    pub rounds: VecDeque<Round>,
    pub stats: GenStats,
    started: Option<Instant>,
    pub dark: Option<bool>,
}

impl App {
    pub fn new() -> Self {
        let model = library::default_model();
        let stage = if model.is_some() { Stage::Loading(0.0) } else { Stage::NeedsModel { error: None } };
        let mut draft = TextEdit::new("");
        draft.focused = true;
        Self {
            link: None,
            stage,
            models: vec![],
            model,
            picker: SelectState::default(),
            device: String::new(),
            arch: String::new(),
            thinks: Thinks::OnRequest,
            drafter: false,
            turns: vec![],
            draft,
            offered: String::new(),
            thinking: true,
            temperature: SamplingParams::default().temperature,
            speculation: Speculation::Adaptive,
            kv: KvPrecision::default(),
            solvers: true,
            memory: Memory::open(&memory::default_path()).ok(),
            remember: true,
            busy: false,
            solving: false,
            prompt: None,
            rounds: VecDeque::new(),
            stats: GenStats::default(),
            started: None,
            dark: None,
        }
    }

    pub fn start(&mut self, wake: Waker) {
        // A screenshot scene has started the engine already.
        if self.link.is_some() {
            return;
        }
        let link = worker::spawn(wake);
        self.link = Some(link);
        if matches!(self.stage, Stage::Loading(_)) {
            self.load();
        }
    }

    fn send(&self, c: Command) {
        if let Some(l) = &self.link {
            l.send(c);
        }
    }

    pub fn ready(&self) -> bool {
        matches!(self.stage, Stage::Ready)
    }

    // ---- actions -------------------------------------------------------------------------

    pub fn download(&mut self) {
        self.stage = Stage::Downloading { done: 0, total: fetch::TARGET.bytes + fetch::DRAFT.bytes, per_second: 0.0 };
        self.send(Command::Download);
    }

    fn load(&mut self) {
        if let Some(m) = self.model.clone() {
            self.stage = Stage::Loading(0.0);
            self.send(Command::Load(m, self.kv));
        }
    }

    pub fn reload(&mut self, kv: KvPrecision) {
        if !self.busy {
            self.kv = kv;
            self.load();
        }
    }

    /// Switch to another model. The conversation stays, and the new model reads it.
    pub fn pick(&mut self, name: &str) {
        let Some((m, _)) = self.models.iter().find(|(m, _)| m.name == name) else { return };
        let same = self.ready() && self.model.as_ref() == Some(m);
        if !self.busy && !same {
            self.model = Some(m.clone());
            self.load();
        }
    }

    pub fn stop(&mut self) {
        if let Some(l) = &self.link {
            l.stop();
        }
    }

    pub fn new_chat(&mut self) {
        if self.busy {
            return;
        }
        self.turns.clear();
        self.offered.clear();
        self.rounds.clear();
        self.stats = GenStats { memory: self.stats.memory, ..GenStats::default() };
        self.send(Command::Reset);
    }

    pub fn submit(&mut self) {
        // Keep leading spaces: in a maze they are open cells.
        let text = self.draft.text.trim_end().trim_start_matches(['\r', '\n']).to_owned();
        if text.trim().is_empty() || self.busy || !self.ready() {
            return;
        }
        self.draft.clear();
        self.ask(text);
    }

    /// The conversation with `text` as its last message, and whether the model is to think.
    fn messages(&self, text: &str) -> (Vec<Message>, bool) {
        let mut messages = vec![];
        for t in self.turns.iter().filter(|t| t.error.is_none()) {
            messages.push(Message::new(Role::User, format!("{}{}", t.user, t.recalled)));
            messages.push(Message::new(Role::Assistant, t.parts().1.unwrap_or_default().trim_end()));
        }
        messages.push(Message::new(Role::User, text));
        let thinking = match self.thinks {
            Thinks::Never => false,
            Thinks::OnRequest => self.thinking,
            Thinks::Always => true,
        };
        (messages, thinking)
    }

    /// Let the engine read a long text while the question about it is still being typed.
    fn read_ahead(&mut self) {
        if self.busy || !self.ready() || self.draft.text.len() < READ_AHEAD || self.draft.text == self.offered {
            return;
        }
        self.offered.clone_from(&self.draft.text);
        let (messages, thinking) = self.messages(self.offered.trim_start_matches(['\r', '\n']));
        self.send(Command::ReadAhead { messages, thinking });
    }

    pub fn ask(&mut self, text: String) {
        let memory = self.memory.as_mut().filter(|_| self.remember);
        let recalled = memory.and_then(|m| m.recall(&text)).unwrap_or_default();
        let (messages, thinking) = self.messages(&format!("{text}{recalled}"));
        self.turns.push(Turn {
            user: text,
            recalled,
            raw: String::new(),
            thinking,
            thought_tokens: 0,
            thought_seconds: 0.0,
            show_thoughts: None,
            stats: GenStats::default(),
            done: false,
            error: None,
            solved: None,
        });
        self.offered.clear();
        self.busy = true;
        self.prompt = Some((0, 0));
        self.rounds.clear();
        self.started = Some(Instant::now());
        let sampling = if self.temperature < 0.01 {
            SamplingParams::greedy()
        } else {
            let seed = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos() as u64);
            SamplingParams { temperature: self.temperature, seed, ..SamplingParams::recommended(&self.arch, thinking) }
        };
        let params = GenParams { sampling, speculation: self.speculation, ..GenParams::default() };
        self.send(Command::Generate { messages, thinking, solvers: self.solvers, params });
    }

    // ---- engine updates ------------------------------------------------------------------

    /// Apply whatever arrived since the last frame. Returns whether anything did.
    pub fn poll(&mut self) -> bool {
        let Some(link) = &self.link else { return false };
        let updates: Vec<Update> = link.updates.try_iter().collect();
        let any = !updates.is_empty();
        updates.into_iter().for_each(|u| self.apply(u));
        self.read_ahead();
        any
    }

    pub fn apply(&mut self, u: Update) {
        match u {
            Update::Downloading { done, total, per_second } => {
                self.stage = Stage::Downloading { done, total, per_second };
            }
            Update::DownloadFailed(e) => self.stage = Stage::NeedsModel { error: Some(e) },
            Update::Downloaded => {
                self.model = library::default_model();
                self.load();
            }
            Update::Models(m) => self.models = m,
            Update::Loading(p) => self.stage = Stage::Loading(p),
            Update::Ready { device, arch, thinks, drafter, memory } => {
                if arch != self.arch {
                    self.temperature = SamplingParams::recommended(&arch, thinks != Thinks::Never).temperature;
                }
                (self.device, self.drafter, self.stage) = (device, drafter, Stage::Ready);
                self.offered.clear();
                (self.arch, self.thinks) = (arch, thinks);
                self.stats.memory = memory;
            }
            Update::LoadFailed(e) => {
                if self.busy {
                    self.finish();
                }
                self.stage = Stage::Broken(e);
            }
            Update::Solving => self.solving = true,
            Update::Solved(s) => {
                self.finish();
                self.stats = GenStats { memory: self.stats.memory, ..GenStats::default() };
                if let Some(t) = self.turns.last_mut() {
                    (t.raw, t.thinking) = (s.markdown, false);
                    t.solved = Some(Solved { title: s.title, loops: s.loops, seconds: s.seconds });
                }
            }
            Update::Prompt { done, total } => (self.prompt, self.solving) = (Some((done, total)), false),
            Update::Tokens { text, gained, drafted, stats } => {
                self.prompt = None;
                if self.rounds.len() == STRIP {
                    self.rounds.pop_front();
                }
                self.rounds.push_back(Round { gained, drafted });
                let elapsed = self.started.map_or(0.0, |s| s.elapsed().as_secs_f64());
                if let Some(t) = self.turns.last_mut() {
                    t.raw.push_str(&text);
                    if t.thinking && t.parts().1.is_none() {
                        (t.thought_tokens, t.thought_seconds) = (stats.generated, elapsed);
                    }
                    t.stats = stats.clone();
                }
                self.stats = stats;
            }
            Update::Done(stats) => {
                self.finish();
                let whole = stats.stop != StopReason::Cancelled;
                if let Some(t) = self.turns.last_mut() {
                    t.stats = stats.clone();
                    let text = t.user.clone();
                    if whole && self.remember && self.memory.is_some() && !memory::told(&text).is_empty() {
                        let (messages, thinking) = self.messages("");
                        self.send(Command::Remember { text, messages, thinking });
                    }
                }
                self.stats = stats;
            }
            Update::Learned(facts) => {
                if let Some(m) = self.memory.as_mut().filter(|_| self.remember) {
                    // If the disk is full, the facts last until the app closes.
                    let _ = m.learn(facts);
                }
            }
            Update::Failed(e) => {
                self.finish();
                if let Some(t) = self.turns.last_mut() {
                    t.error = Some(e);
                }
            }
        }
    }

    fn finish(&mut self) {
        (self.busy, self.solving, self.prompt) = (false, false, None);
        if let Some(t) = self.turns.last_mut() {
            t.done = true;
        }
    }
}

/// Why a reply ended early, if it did.
pub fn stop_note(r: StopReason) -> Option<&'static str> {
    match r {
        StopReason::EndOfTurn => None,
        StopReason::MaxTokens => Some("Stopped at the length limit"),
        StopReason::ContextFull => Some("Stopped: the conversation fills the model's memory. Start a new chat."),
        StopReason::Cancelled => Some("You stopped this reply"),
    }
}

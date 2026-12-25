//! Everything the window shows, and how engine updates change it.

use crate::worker::{self, Command, Link, Update};
use kvlm_core::{
    GenParams, GenStats, KvPrecision, SamplingParams, Speculation, StopReason,
    chat::{Message, Role, split_reply},
    fetch,
};
use rune::{TextEdit, Waker};
use std::{collections::VecDeque, time::Instant};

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
    pub device: String,
    pub drafter: bool,
    pub turns: Vec<Turn>,
    pub draft: TextEdit,
    pub thinking: bool,
    pub temperature: f32,
    pub speculation: Speculation,
    pub kv: KvPrecision,
    /// Let looped networks answer puzzles.
    pub solvers: bool,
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
        let dir = fetch::models_dir();
        let stage =
            if fetch::TARGET.present(&dir) { Stage::Loading(0.0) } else { Stage::NeedsModel { error: None } };
        let mut draft = TextEdit::new("");
        draft.focused = true;
        Self {
            link: None,
            stage,
            device: String::new(),
            drafter: false,
            turns: vec![],
            draft,
            thinking: true,
            temperature: SamplingParams::default().temperature,
            speculation: Speculation::Adaptive,
            kv: KvPrecision::default(),
            solvers: true,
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
        if matches!(self.stage, Stage::Loading(_)) {
            link.send(Command::Load(self.kv));
        }
        self.link = Some(link);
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

    pub fn reload(&mut self, kv: KvPrecision) {
        if self.busy {
            return;
        }
        self.kv = kv;
        self.stage = Stage::Loading(0.0);
        self.send(Command::Load(kv));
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

    pub fn ask(&mut self, text: String) {
        let mut messages = vec![];
        for t in self.turns.iter().filter(|t| t.error.is_none()) {
            messages.push(Message::new(Role::User, t.user.as_str()));
            messages.push(Message::new(Role::Assistant, t.parts().1.unwrap_or_default().trim_end()));
        }
        messages.push(Message::new(Role::User, text.as_str()));
        self.turns.push(Turn {
            user: text,
            raw: String::new(),
            thinking: self.thinking,
            thought_tokens: 0,
            thought_seconds: 0.0,
            show_thoughts: None,
            stats: GenStats::default(),
            done: false,
            error: None,
            solved: None,
        });
        self.busy = true;
        self.prompt = Some((0, 0));
        self.rounds.clear();
        self.started = Some(Instant::now());
        let sampling = if self.temperature < 0.01 {
            SamplingParams::greedy()
        } else {
            let seed = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos() as u64);
            SamplingParams { temperature: self.temperature, seed, ..SamplingParams::default() }
        };
        let params = GenParams { sampling, speculation: self.speculation, ..GenParams::default() };
        self.send(Command::Generate { messages, thinking: self.thinking, solvers: self.solvers, params });
    }

    // ---- engine updates ------------------------------------------------------------------

    /// Apply whatever arrived since the last frame. Returns whether anything did.
    pub fn poll(&mut self) -> bool {
        let Some(link) = &self.link else { return false };
        let updates: Vec<Update> = link.updates.try_iter().collect();
        let any = !updates.is_empty();
        updates.into_iter().for_each(|u| self.apply(u));
        any
    }

    pub fn apply(&mut self, u: Update) {
        match u {
            Update::Downloading { done, total, per_second } => {
                self.stage = Stage::Downloading { done, total, per_second };
            }
            Update::DownloadFailed(e) => self.stage = Stage::NeedsModel { error: Some(e) },
            Update::Downloaded => {
                self.stage = Stage::Loading(0.0);
                self.send(Command::Load(self.kv));
            }
            Update::Loading(p) => self.stage = Stage::Loading(p),
            Update::Ready { device, drafter, memory } => {
                (self.device, self.drafter, self.stage) = (device, drafter, Stage::Ready);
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
                if let Some(t) = self.turns.last_mut() {
                    t.stats = stats.clone();
                }
                self.stats = stats;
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

//! The engine lives on its own thread. The UI sends [`Command`]s and drains [`Update`]s.

use kvlm_core::{
    Engine, EngineOptions, Event, GenParams, GenStats, KvPrecision, Model, StopReason,
    chat::{Message, Thinks, build_prompt, settled_prompt},
    fetch,
    gpu::MemoryUse,
    library::{self, Facts},
    looped::{Puzzle, Solution},
    memory::{self, Fact},
    tokenizer::Reader,
};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    time::Instant,
};

pub enum Command {
    Download,
    Load(Model, KvPrecision),
    /// `solvers` lets a looped network answer when the last message is a puzzle.
    Generate { messages: Vec<Message>, thinking: bool, solvers: bool, params: GenParams },
    /// Read a conversation whose last message is still being typed.
    ReadAhead { messages: Vec<Message>, thinking: bool },
    /// Note what the user said about themselves in `text`, then read the conversation again, so
    /// that the next reply starts as fast as ever.
    Remember { text: String, messages: Vec<Message>, thinking: bool },
    Reset,
}

pub enum Update {
    /// The models on this computer that KVLM can run.
    Models(Vec<(Model, Facts)>),
    Downloading { done: u64, total: u64, per_second: f64 },
    DownloadFailed(String),
    Downloaded,
    Loading(f32),
    Ready { device: String, arch: String, thinks: Thinks, drafter: bool, memory: MemoryUse },
    LoadFailed(String),
    /// A looped network is working on the message.
    Solving,
    Solved(Solution),
    Prompt { done: usize, total: usize },
    Tokens { text: String, gained: usize, drafted: bool, stats: GenStats },
    Done(GenStats),
    Failed(String),
    Learned(Vec<Fact>),
}

/// The UI's end of the engine thread.
pub struct Link {
    pub commands: Sender<Command>,
    pub updates: Receiver<Update>,
    pub cancel: Arc<AtomicBool>,
    /// Commands that the engine has not taken up yet.
    waiting: Arc<AtomicUsize>,
}

impl Link {
    pub fn send(&self, c: Command) {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        // Fails only when the thread is gone, which it has reported already.
        let _ = self.commands.send(c);
    }
    pub fn stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

pub fn spawn(wake: Arc<dyn Fn() + Send + Sync>) -> Link {
    let (commands, inbox) = channel();
    let (outbox, updates) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let stop = cancel.clone();
    let waiting = Arc::new(AtomicUsize::new(0));
    let more = waiting.clone();
    look_for_models(outbox.clone(), wake.clone());
    std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            let send = |u| {
                let _ = outbox.send(u);
                wake();
            };
            let mut engine = None;
            for c in inbox {
                more.fetch_sub(1, Ordering::Relaxed);
                // A driver error panics deep inside wgpu. Report it and drop the engine, so that
                // the window can offer to load it again.
                let done = catch_unwind(AssertUnwindSafe(|| run(c, &mut engine, &stop, &more, &send)));
                if let Err(e) = done {
                    let text = e.downcast_ref::<String>().map(String::as_str).or(e.downcast_ref::<&str>().copied());
                    let first = text.and_then(|t| t.lines().find(|l| !l.trim().is_empty())).unwrap_or("unknown error");
                    engine = None;
                    send(Update::LoadFailed(format!("The engine stopped unexpectedly: {first}")));
                }
            }
        })
        .expect("the system can start a thread");
    Link { commands, updates, cancel, waiting }
}

/// Reading the heads of all model files takes a second, so it does not hold up the engine.
fn look_for_models(outbox: Sender<Update>, wake: Arc<dyn Fn() + Send + Sync>) {
    let look = move || {
        let known = library::list().into_iter().filter_map(|m| m.facts().ok().map(|f| (m, f))).collect();
        let _ = outbox.send(Update::Models(known));
        wake();
    };
    // Without the list, the app still runs the model it has.
    let _ = std::thread::Builder::new().name("models".into()).spawn(look);
}

fn run(c: Command, engine: &mut Option<Engine>, stop: &AtomicBool, waiting: &AtomicUsize, send: &dyn Fn(Update)) {
    let dir = fetch::models_dir();
    match c {
        Command::Download => {
            stop.store(false, Ordering::Relaxed);
            let (start, mut first, mut shown) = (Instant::now(), None, Instant::now());
            let r = fetch::download(&dir, |done, total| {
                let first = *first.get_or_insert(done);
                if shown.elapsed().as_millis() > 100 {
                    shown = Instant::now();
                    let per_second = (done - first) as f64 / start.elapsed().as_secs_f64();
                    send(Update::Downloading { done, total, per_second });
                }
                !stop.load(Ordering::Relaxed)
            });
            send(match r {
                Ok(()) => Update::Downloaded,
                Err(e) => Update::DownloadFailed(format!("{e:#}")),
            });
        }
        Command::Load(model, kv) => {
            // Free the old model first: both may not fit in GPU memory together.
            *engine = None;
            let opt = EngineOptions { model: model.path, draft: model.draft, device: None, kv, prompts: Some(kvlm_core::prompts::default_dir()) };
            match Engine::load(&opt, |p| send(Update::Loading(p))) {
                Ok(e) => {
                    let info = &e.gpu().info;
                    send(Update::Ready {
                        device: format!("{} ({})", info.name, info.backend),
                        arch: e.config().arch.clone(),
                        thinks: e.tokenizer.thinks(),
                        drafter: e.has_draft(),
                        memory: e.gpu().memory(),
                    });
                    // Only for speed, so a failure here does not matter.
                    let _ = engine.insert(e).warm_up(|| waiting.load(Ordering::Relaxed) == 0);
                }
                Err(e) => send(Update::LoadFailed(format!("{e:#}"))),
            }
        }
        Command::Generate { messages, thinking, solvers, params } => {
            stop.store(false, Ordering::Relaxed);
            let Some(e) = engine else { return send(Update::Failed("the model is not loaded".into())) };
            let puzzle = messages.last().filter(|_| solvers).and_then(|m| Puzzle::find(&m.content));
            if let Some(p) = puzzle {
                send(Update::Solving);
                match p.solve(&|| !stop.load(Ordering::Relaxed)) {
                    Ok(s) => return send(Update::Solved(s)),
                    Err(_) if stop.load(Ordering::Relaxed) => {
                        let memory = e.gpu().memory();
                        return send(Update::Done(GenStats { stop: StopReason::Cancelled, memory, ..Default::default() }));
                    }
                    // No answer, or one that failed its check: the model replies instead.
                    Err(_) => {}
                }
            }
            send(match generate(e, &messages, thinking, &params, stop, send) {
                Ok(s) => Update::Done(s),
                Err(e) => Update::Failed(format!("{e:#}")),
            });
        }
        Command::ReadAhead { messages, thinking } => {
            // Newer text or a question makes this one out of date.
            let alone = || waiting.load(Ordering::Relaxed) == 0;
            if let Some(e) = engine.as_mut().filter(|_| alone()) {
                // Nothing depends on it: if it fails, the question reports why.
                let _ = settled_prompt(&e.tokenizer, &messages, thinking).and_then(|text| e.read_ahead(&text, alone));
            }
        }
        Command::Remember { text, messages, thinking } => {
            let alone = || waiting.load(Ordering::Relaxed) == 0;
            // With layers on the processor this would keep the computer busy for long.
            if let Some(e) = engine.as_mut().filter(|e| alone() && !e.is_split()) {
                // Nothing depends on it, so a failure does not matter.
                if let Ok(facts) = memory::notice(e, &text, alone) {
                    if !facts.is_empty() {
                        send(Update::Learned(facts));
                    }
                    let _ = settled_prompt(&e.tokenizer, &messages, thinking).and_then(|text| e.read_ahead(&text, alone));
                }
            }
        }
        Command::Reset => {
            if let Some(e) = engine {
                e.reset();
            }
        }
    }
}

fn generate(
    e: &mut Engine,
    messages: &[Message],
    thinking: bool,
    params: &GenParams,
    stop: &AtomicBool,
    send: &dyn Fn(Update),
) -> anyhow::Result<GenStats> {
    let prompt = build_prompt(&e.tokenizer, messages, thinking)?;
    // The callback cannot borrow the engine's own tokenizer while it generates.
    let tok = e.tokenizer.clone();
    let mut reader = Reader::new(tok.clone(), e.tokenizer.reasons(thinking));
    let mut rounds = 0;
    e.generate(&prompt, params, |ev| {
        send(match ev {
            Event::Prompt { done, total } => Update::Prompt { done, total },
            Event::Tokens { ids, stats } => {
                let text = ids.iter().filter(|&&t| !tok.is_end(t)).map(|&t| reader.push(t)).collect();
                let drafted = stats.rounds > rounds;
                rounds = stats.rounds;
                Update::Tokens { text, gained: ids.len(), drafted, stats: stats.clone() }
            }
        });
        !stop.load(Ordering::Relaxed)
    })
}

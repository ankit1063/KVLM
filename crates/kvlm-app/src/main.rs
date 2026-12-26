//! KVLM desktop app: chat on the left, what the engine is doing on the right.

#![forbid(unsafe_code)]
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod chat;
mod panel;
mod setup;
mod state;
mod theme;
mod worker;

use kvlm_core::library;
use rune::{AppSpec, Cx, El, col, row};
use rune_kit::{Button, ButtonVariant};
use state::{App, Stage};
use theme::{HEADING, LABEL, Theme};

fn view(s: &App, cx: &mut Cx<App>) -> El {
    let t = Theme::new(s.dark.unwrap_or(cx.system_dark()));
    let k = &t.kit;
    let page = col().w_full().h_full().fill(k.c.page);
    let setting_up = matches!(s.stage, Stage::NeedsModel { .. } | Stage::Downloading { .. } | Stage::Broken(_));
    // Menus open above everything else.
    let mut layer = vec![];
    if setting_up {
        let content = setup::view(s, &t, &mut layer);
        return rune_kit::root(page.child(content), layer);
    }
    let left = col()
        .grow(1.0)
        .h_full()
        .min_w(0.0)
        .child(header(s, &t, &mut layer))
        .child(chat::transcript(s, &t))
        .child(chat::composer(s, &t));
    rune_kit::root(page.child(row().grow(1.0).min_h(0.0).child(left).child(panel::view(s, &t))), layer)
}

fn header(s: &App, t: &Theme, layer: &mut Vec<El>) -> El {
    let k = &t.kit;
    let status = match s.stage {
        Stage::Loading(p) => format!("Loading, {:.0}%", p * 100.0),
        _ => format!("on {}", s.device),
    };
    row()
        .h(52.0)
        .px(28.0)
        .gap(12.0)
        .items_center()
        .child(rune::text("KVLM").font(HEADING).color(k.c.text_base))
        .child(setup::picker(s, t, layer))
        .child(rune::text(status).key("status").font(LABEL).color(k.c.text_muted).truncate().grow(1.0))
        .child(
            Button::new("New chat")
                .variant(ButtonVariant::Ghost)
                .disabled(s.busy || s.turns.is_empty())
                .on_press(|s: &mut App| s.new_chat())
                .build(k)
                .key("new-chat"),
        )
}

fn main() {
    rune::run(AppSpec::<App> {
        min_size: Some((820.0, 560.0)),
        setup: Some(|s, wake| s.start(wake)),
        poll: Some(|s, _, _| s.poll()),
        scenes: scenes::ALL,
        ..AppSpec::new("KVLM", (1160.0, 780.0), App::new, view)
    });
}

/// States for headless screenshots. They run the real engine, so every figure shown is real.
mod scenes {
    use super::*;
    use std::sync::Arc;

    pub const ALL: &[(&str, fn(&mut App))] = &[
        ("setup", |s| s.stage = Stage::NeedsModel { error: None }),
        ("setup-error", |s| {
            s.stage = Stage::NeedsModel { error: Some("cannot download LFM3-1.7B-QAD-Q4_0.gguf: no connection".into()) }
        }),
        ("downloading", |s| {
            s.stage = Stage::Downloading { done: 512_000_000, total: 1_281_563_680, per_second: 38.0e6 }
        }),
        ("empty", ready),
        ("empty-dark", |s| {
            s.dark = Some(true);
            ready(s)
        }),
        ("chat", |s| chat(s, usize::MAX)),
        ("chat-dark", |s| {
            s.dark = Some(true);
            chat(s, usize::MAX)
        }),
        ("thinking", |s| chat(s, 40)),
        ("memory", |s| {
            // The model notes two facts itself, into a file that only this picture uses.
            let path = std::env::temp_dir().join("kvlm-memory-scene.json");
            let _ = std::fs::remove_file(&path);
            ready(s);
            s.memory = kvlm_core::memory::Memory::open(&path).ok();
            for text in ["My dog is called Biscuit, and I work as a nurse in Pune.", "I am a vegetarian. What could I cook tonight?"] {
                s.ask(text.into());
                follow(s, usize::MAX);
                // What it learned comes after the reply.
                if let Some(Ok(u)) = s.link.as_ref().map(|l| l.updates.recv_timeout(std::time::Duration::from_secs(20))) {
                    s.apply(u);
                }
            }
        }),
        ("pasted", |s| {
            // A long text goes in, the model reads it, and the question follows.
            ready(s);
            let text = include_str!("../../../bench/long.txt");
            s.draft = rune::TextEdit::new(text);
            s.poll();
            std::thread::sleep(std::time::Duration::from_secs(3));
            s.draft = rune::TextEdit::new(&format!("{text}\n\nWhat is this text about? Answer in three sentences."));
            s.poll();
            s.submit();
            follow(s, usize::MAX);
        }),
        ("other-model", |s| {
            // The first one after LFM3, with the list open.
            s.model = library::list().into_iter().find(|m| m.name != library::DEFAULT && m.facts().is_ok());
            chat(s, usize::MAX);
            s.picker = rune_kit::SelectState::with_open(true);
        }),
    ];

    fn ready(s: &mut App) {
        s.start(Arc::new(|| {}));
        while (!s.ready() || s.models.is_empty()) && !matches!(s.stage, Stage::Broken(_)) {
            s.poll();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Ask one question and apply up to `updates` engine updates.
    fn chat(s: &mut App, updates: usize) {
        ready(s);
        s.ask("Write a Python function that returns the n-th Fibonacci number, and explain it in two sentences.".into());
        follow(s, updates);
    }

    /// Apply up to `updates` engine updates of a reply.
    fn follow(s: &mut App, updates: usize) {
        for _ in 0..updates {
            let Some(Ok(u)) = s.link.as_ref().map(|l| l.updates.recv()) else { break };
            s.apply(u);
            if !s.busy {
                break;
            }
        }
    }
}

//! The engine panel: rounds, speed, tokens, memory and the settings that change them.

use crate::{
    state::{App, STRIP},
    theme::{FIGURE, HEADING, LABEL, Theme},
};
use kvlm_core::{KvPrecision, Speculation};
use rune::{Color, El, ScrollSpec, Tx, col, row, text};
use rune_kit::{Button, ButtonVariant, ControlSize, ScrollBar, SegmentedControl, Slider};

const WIDTH: f32 = 340.0;
const INNER: f32 = WIDTH - 48.0;
/// A round can gain at most this many tokens: 15 drafted and one of the model's own.
const BLOCK: usize = 16;

pub fn view(s: &App, t: &Theme) -> El {
    let body = col()
        .key("panel")
        .w_full()
        .h_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .child(
            col()
                .w_full()
                .px(24.0).py(24.0)
                .gap(28.0)
                .child(rounds(s, t))
                .child(speed(s, t))
                .child(tokens(s, t))
                .child(memory(s, t))
                .child(remembered(s, t))
                .child(settings(s, t)),
        )
        .scroll_bar(&t.kit);
    // The scroll bar wraps its viewport, so the background goes on the outside.
    col().w(WIDTH).h_full().fill(t.panel).child(body)
}

fn section(title: &str, t: &Theme) -> El {
    col().w_full().gap(10.0).child(text(title).font(HEADING).color(t.kit.c.text_base))
}

/// The signature of this engine: each column is one round, as tall as the tokens it gained.
fn rounds(s: &App, t: &Theme) -> El {
    const CELL: f32 = 6.0;
    let k = &t.kit;
    let pitch = INNER / STRIP as f32;
    let mut strip = row().w_full().h(BLOCK as f32 * CELL).items_end().role("img").label("Tokens gained in each recent round");
    for i in 0..STRIP {
        let bar = match s.rounds.get(i) {
            // Older rounds leave on the left; the strip fills from there.
            Some(r) => {
                let kept = if r.drafted { r.gained.saturating_sub(1) } else { 0 };
                let mut c = col().w(pitch - 1.5).gap(1.0).child(col().h(CELL - 1.0).fill(t.model));
                if kept > 0 {
                    c = c.child(col().h(kept as f32 * CELL - 1.0).fill(t.drafted));
                }
                c
            }
            None => col().w(pitch - 1.5).h(1.0).fill(t.line),
        };
        strip = strip.child(col().w(pitch).child(bar));
    }
    let key = |c: Color, label: &str| {
        row().gap(6.0).items_center().child(col().size(8.0, 8.0).fill(c)).child(text(label).font(LABEL).color(k.c.text_muted))
    };
    let caption = if s.stats.rounds > 0 {
        let copied = match s.stats.copied {
            0 => String::new(),
            n => format!(". {n} of {} drafts were copied from earlier text", s.stats.rounds),
        };
        format!("{:.1} tokens per round on average{copied}", s.stats.tokens_per_round())
    } else if s.drafter {
        "A small model drafts 15 tokens at a time. The large model checks them all in one pass and keeps the ones it agrees with.".into()
    } else {
        "This model has no drafter. When text repeats, KVLM copies up to 15 tokens from earlier and the model checks them.".into()
    };
    section("Rounds", t)
        .child(strip)
        .child(row().gap(16.0).child(key(t.drafted, "Drafted and kept")).child(key(t.model, "Written by the model")))
        .child(text(caption).key("rounds-note").font(LABEL).color(k.c.text_muted).wrap())
}

fn figure(label: &str, value: String, t: &Theme) -> El {
    row()
        .w_full()
        .child(text(label).font(LABEL).color(t.kit.c.text_muted).grow(1.0))
        .child(text(value).key(format!("figure-{label}")).font(FIGURE).color(t.kit.c.text_base))
}

fn speed(s: &App, t: &Theme) -> El {
    let st = &s.stats;
    let or_dash = |ok: bool, v: String| if ok { v } else { "–".into() };
    section("Speed", t)
        .child(figure("Writing", or_dash(st.generated > 1, format!("{:.0} tokens/s", st.decode_speed())), t))
        .child(figure("Reading the prompt", or_dash(st.prompt_seconds > 0.0, format!("{:.0} tokens/s", st.prompt_speed())), t))
        .child(figure("First token after", or_dash(st.prompt_seconds > 0.0, format!("{:.0} ms", st.prompt_seconds * 1e3)), t))
}

/// A bar split into labelled parts, with a legend that carries the numbers.
fn stacked(parts: &[(&str, f64, String)], full: f64, t: &Theme) -> El {
    let mut bar = row().w_full().h(10.0).gap(1.0).radius(3.0).fill(t.line).clip_rounded(3.0);
    let mut legend = col().w_full().gap(4.0);
    for (i, (label, value, shown)) in parts.iter().enumerate().filter(|(_, p)| p.1 > 0.0) {
        bar = bar.child(col().h_full().w((value / full.max(1e-9)) as f32 * INNER).fill(t.parts[i]));
        legend = legend.child(
            row()
                .w_full()
                .gap(8.0)
                .items_center()
                .child(col().size(8.0, 8.0).fill(t.parts[i]))
                .child(figure(label, shown.clone(), t).grow(1.0)),
        );
    }
    col().w_full().gap(10.0).child(bar).child(legend)
}

fn tokens(s: &App, t: &Theme) -> El {
    let st = &s.stats;
    let thought = s.turns.last().map_or(0, |t| t.thought_tokens);
    let n = |label, v: usize| (label, v as f64, v.to_string());
    let parts = [
        n("Prompt, reused from before", st.cached_tokens - st.ahead_tokens),
        n("Prompt, read while you typed", st.ahead_tokens),
        n("Prompt, newly read", st.prompt_tokens - st.cached_tokens),
        n("Thinking", thought),
        n("Answer", st.generated.saturating_sub(thought)),
    ];
    let total: f64 = parts.iter().map(|p| p.1).sum();
    let c = section("Tokens in this reply", t);
    if total == 0.0 {
        return c.child(text("Nothing yet").font(LABEL).color(t.kit.c.text_muted));
    }
    c.child(stacked(&parts, total, t)).child(figure("Conversation length", format!("{} tokens", st.context_used), t))
}

fn memory(s: &App, t: &Theme) -> El {
    let m = s.stats.memory;
    let mb = |label, v: u64| (label, v as f64, format!("{:.0} MB", v as f64 / 1e6));
    let parts = [
        mb("Model", m.weights),
        mb("Drafter", m.draft_weights),
        mb("Conversation (KV cache)", m.kv_cache),
        mb("Short-term state", m.conv_state),
        mb("Working space", m.scratch),
    ];
    section("Graphics memory", t)
        .child(stacked(&parts, m.total() as f64, t))
        .child(figure("Total", format!("{:.2} GB", m.total() as f64 / 1e9), t))
}

/// What KVLM knows about the user from earlier chats, with a way to delete each fact.
fn remembered(s: &App, t: &Theme) -> El {
    let k = &t.kit;
    let small = |label: &str| Button::new(label).variant(ButtonVariant::GhostMuted).control_size(ControlSize::Small);
    let switch = SegmentedControl::new(&["On", "Off"], Some(!s.remember as usize))
        .key("remember")
        .label("Memory between chats")
        .width(Some(INNER))
        .on_pick(|s: &mut App, i, _: &mut Tx| s.remember = i == 0)
        .build(k);
    let note = |v: &str| text(v).font(LABEL).color(k.c.text_muted).wrap();
    let c = section("Memory between chats", t).child(switch);
    let Some(m) = &s.memory else {
        return c.child(note("The file with the memory is damaged, so KVLM leaves it alone."));
    };
    let c = c.child(note(if m.facts().is_empty() {
        "When you say something lasting about yourself, KVLM notes it here, on this computer only, and uses it where it fits."
    } else {
        "KVLM uses these where they fit. They stay on this computer."
    }));
    if m.facts().is_empty() {
        return c;
    }
    let mut list = col().w_full().gap(2.0);
    for f in m.facts().iter().rev() {
        let subject = f.subject.clone();
        list = list.child(
            row()
                .key(format!("fact-{subject}"))
                .w_full()
                .gap(8.0)
                .items_center()
                .child(
                    text(format!("{}: {}", f.subject, f.text)).font(LABEL).color(k.c.text_base).wrap().grow(1.0).min_w(0.0),
                )
                .child(
                    small("Delete")
                        .on_press(move |s: &mut App| {
                            if let Some(m) = &mut s.memory {
                                let _ = m.forget(&subject);
                            }
                        })
                        .build(k),
                ),
        );
    }
    c.child(list).child(row().child(
        small("Delete all")
            .on_press(|s: &mut App| {
                if let Some(m) = &mut s.memory {
                    let _ = m.forget_all();
                }
            })
            .build(k)
            .key("forget-all"),
    ))
}

fn settings(s: &App, t: &Theme) -> El {
    let k = &t.kit;
    let row_of = |label: &str, note: &str, control: El| {
        col()
            .w_full()
            .gap(6.0)
            .child(text(label).font(LABEL).color(k.c.text_base))
            .child(control)
            .child(text(note).font(LABEL).color(k.c.text_muted).wrap())
    };
    const SPEC: [Speculation; 3] = [Speculation::Adaptive, Speculation::Always, Speculation::Off];
    const KV: [KvPrecision; 4] = [KvPrecision::F16, KvPrecision::Q8, KvPrecision::Mixed, KvPrecision::Q4];
    let spec = SegmentedControl::new(&["Automatic", "Always", "Off"], SPEC.iter().position(|v| *v == s.speculation))
        .key("speculation")
        .label("Drafting")
        .width(Some(INNER))
        .on_pick(|s: &mut App, i, _: &mut Tx| s.speculation = SPEC[i])
        .build(k);
    let kv = SegmentedControl::new(&["16-bit", "8-bit", "8 + 4", "4-bit"], KV.iter().position(|v| *v == s.kv))
        .key("kv")
        .label("Conversation memory")
        .width(Some(INNER))
        .on_pick(|s: &mut App, i, _: &mut Tx| {
            if KV[i] != s.kv {
                s.reload(KV[i]);
            }
        })
        .build(k);
    let temperature = Slider::new("temperature", s.temperature)
        .range(0.0..=1.5)
        .step(0.05)
        .label("Temperature")
        .hide_label()
        .fill()
        .value_text(format!("{:.2}", s.temperature))
        .on_change(|s: &mut App, v, _| s.temperature = v)
        .build(k);
    let solvers = SegmentedControl::new(&["On", "Off"], Some(!s.solvers as usize))
        .key("solvers")
        .label("Puzzle networks")
        .width(Some(INNER))
        .on_pick(|s: &mut App, i, _: &mut Tx| s.solvers = i == 0)
        .build(k);
    section("Settings", t)
        .gap(16.0)
        .child(row_of("Drafting", "Never changes what the model would write, only how fast.", spec))
        .child(row_of(
            "Puzzle networks",
            "Small exact networks answer mazes, Sudoku, Tower of Hanoi and similar puzzles. Every answer is checked.",
            solvers,
        ))
        .child(row_of("Conversation memory", "Fewer bits use less memory. When a long text does not fit with 8 bits, KVLM uses 8 + 4 for it. Changing this reloads the model.", kv))
        .child(row_of(
            &format!("Temperature {:.2}", s.temperature),
            "0 always picks the likeliest word. Higher is more varied.",
            temperature,
        ))
}

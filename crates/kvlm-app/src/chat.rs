//! The conversation and the message box.

use crate::{
    state::{App, Turn, stop_note},
    theme::{BODY, FIGURE, LABEL, TITLE, Theme},
};
use kvlm_core::{chat::Thinks, looped::Puzzle};
use rune::{El, ScrollSpec, Tx, col, row, text};
use rune_kit::{Button, ButtonVariant, Callout, Collapsible, ControlSize, Markdown, ScrollBar, Switch, TextArea};

const WIDTH: f32 = 680.0;

const STARTERS: [&str; 4] = [
    "Explain what a KV cache does, for someone who writes web apps",
    "Write a Rust function that merges two sorted lists",
    "Plan a quiet weekend in Lisbon with two museums",
    "Solve the Tower of Hanoi with 4 disks",
];

pub fn transcript(s: &App, t: &Theme) -> El {
    let list = col().w_full().max_w(WIDTH).px(28.0).py(20.0).gap(32.0);
    if s.turns.is_empty() {
        return col().grow(1.0).min_h(0.0).w_full().items_center().child(list.child(empty(s, t)));
    }
    let list = s.turns.iter().enumerate().fold(list, |l, (i, turn)| l.child(turn_view(s, i, turn, t)));
    col()
        .key("transcript")
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec::stick_bottom())
        .scroll_edge_fade(20.0)
        .child(col().w_full().items_center().child(list))
        .scroll_bar(&t.kit)
}

fn empty(s: &App, t: &Theme) -> El {
    let k = &t.kit;
    let mut c = col()
        .pt(72.0)
        .gap(8.0)
        .child(text("Ask something").font(TITLE).color(k.c.text_base))
        .child(text("The answer is written on your own GPU. Watch how on the right.").font(BODY).color(k.c.text_muted).wrap())
        .child(col().h(8.0));
    for q in STARTERS {
        c = c.child(
            row().child(
                Button::new(q)
                    .variant(ButtonVariant::Outline)
                    .control_size(ControlSize::Large)
                    .disabled(!s.ready())
                    .on_press(move |s: &mut App| s.ask(q.into()))
                    .build(k),
            ),
        );
    }
    c
}

fn turn_view(s: &App, i: usize, turn: &Turn, t: &Theme) -> El {
    let k = &t.kit;
    let (thoughts, answer) = turn.parts();
    // Mazes and grids only line up in a fixed-width font.
    let font = if Puzzle::find(&turn.user).is_some() { LABEL.mono() } else { BODY };
    let question = row().w_full().justify_end().child(
        col().max_w(520.0).shrink().px(16.0).py(10.0).radius(14.0).fill(t.panel).child(
            text(turn.user.as_str()).font(font).color(k.c.text_base).wrap().wrap_anywhere().selectable(true),
        ),
    );
    let mut c = col().key(format!("turn-{i}")).w_full().gap(14.0).child(question);

    if s.solving && !turn.done {
        c = c.child(text("Solving the puzzle with a looped network").font(LABEL).color(k.c.text_muted));
    } else if turn.thinking && (!thoughts.is_empty() || !turn.done) {
        let open = turn.show_thoughts.unwrap_or(answer.is_none() && !turn.done);
        let title = match (answer, s.prompt.filter(|_| !turn.done)) {
            (_, Some((done, total))) if total > 512 => format!("Reading {done} of {total} tokens"),
            (_, Some(_)) => "Reading your message".into(),
            (None, _) if !turn.done => format!("Thinking, {} tokens so far", turn.thought_tokens),
            _ => format!("Thought for {:.1} s, {} tokens", turn.thought_seconds, turn.thought_tokens),
        };
        c = c.child(
            Collapsible::new(title, open)
                .key(format!("thoughts-{i}"))
                .ghost()
                .arrow_always()
                .on_toggle(move |s: &mut App| s.turns[i].show_thoughts = Some(!open))
                .child(
                    row()
                        .gap(14.0)
                        .py(6.0)
                        .child(col().w(2.0).radius(1.0).fill(t.line))
                        .child(text(thoughts).font(LABEL.lh(20.0)).color(k.c.text_muted).wrap().selectable(true).grow(1.0).min_w(0.0)),
                )
                .build(k),
        );
    }
    if let Some(a) = answer.filter(|a| !a.is_empty()) {
        c = c.child(
            Markdown::new(a).key(format!("answer-{i}")).streaming(!turn.done).selectable(true).build(k).w_full(),
        );
    }
    if let Some(e) = &turn.error {
        c = c.child(Callout::danger().title("The reply failed").description(e.as_str()).build(k));
    }
    if turn.done && turn.error.is_none() {
        c = c.child(footer(i, turn, t));
    }
    c
}

fn footer(i: usize, turn: &Turn, t: &Theme) -> El {
    let k = &t.kit;
    let st = &turn.stats;
    let mut r = row()
        .gap(12.0)
        .items_center()
        .child(
            text(match &turn.solved {
                Some(v) => format!(
                    "{}: checked answer from a looped network, {} loops in {:.2} s",
                    v.title, v.loops, v.seconds
                ),
                None => format!("{} tokens at {:.0} per second", st.generated, st.decode_speed()),
            })
                .font(FIGURE.lh(18.0))
                .color(k.c.text_muted),
        )
        .child(
            Button::new("Copy")
                .variant(ButtonVariant::GhostMuted)
                .control_size(ControlSize::Small)
                .on_press(move |s: &mut App, tx: &mut Tx| {
                    tx.copy(s.turns[i].parts().1.unwrap_or_default());
                })
                .build(k)
                .key(format!("copy-{i}")),
        );
    if let Some(note) = stop_note(st.stop) {
        r = r.child(text(note).font(LABEL).color(k.c.text_muted).truncate());
    }
    r
}

pub fn composer(s: &App, t: &Theme) -> El {
    const THINK: &str = "Think before answering";
    let k = &t.kit;
    let thinks = match s.thinks {
        Thinks::Never => "",
        Thinks::OnRequest => THINK,
        Thinks::Always => "This model always thinks before answering",
    };
    let action = if s.busy {
        Button::new("Stop").on_press(|s: &mut App| s.stop()).build(k).key("stop")
    } else {
        Button::new("Send")
            .variant(ButtonVariant::Submit)
            .disabled(!s.ready() || s.draft.text.trim().is_empty())
            .on_press(|s: &mut App| s.submit())
            .build(k)
            .key("send")
    };
    let input = TextArea::new(&s.draft)
        .plain()
        .label("Message")
        .placeholder("Message the model")
        .width(None)
        .auto_grow(1, 8)
        .on_edit(|s: &mut App| &mut s.draft)
        .on_submit(|s: &mut App, _| s.submit())
        .build(k);
    col().w_full().items_center().px(28.0).pb(22.0).pt(4.0).child(
        col()
            .w_full()
            .max_w(WIDTH - 56.0)
            .px(12.0).py(12.0)
            .gap(8.0)
            .radius(16.0)
            .fill(k.c.bg_base)
            .border(1.0, t.line)
            .child(input)
            .child(
                row()
                    .gap(8.0)
                    .items_center()
                    .children((s.thinks == Thinks::OnRequest).then(|| {
                        Switch::new(s.thinking)
                            .key("thinking")
                            .hide_label()
                            .flat()
                            .label(THINK)
                            .on_toggle(|s: &mut App| s.thinking = !s.thinking)
                            .build(k)
                    }))
                    .child(text(thinks).font(LABEL).color(k.c.text_muted))
                    .child(row().grow(1.0))
                    .child(action),
            ),
    )
}

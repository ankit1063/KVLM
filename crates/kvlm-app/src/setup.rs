//! Getting a model onto the computer, and choosing between those that are there.

use crate::{
    state::{App, Stage},
    theme::{BODY, LABEL, TITLE, Theme},
};
use kvlm_core::fetch::{DRAFT, LICENSE_URL, TARGET, models_dir};
use rune::{El, Tx, col, row, text};
use rune_kit::{Button, ButtonVariant, Callout, ControlSize, Progress, Select, SelectOption};

fn gb(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1e9)
}

/// The menu of models. Ollama's are among them.
pub fn picker(s: &App, t: &Theme, layer: &mut Vec<El>) -> El {
    let mut options: Vec<SelectOption> = s
        .models
        .iter()
        .map(|(m, f)| SelectOption::new(&m.name, &m.name).detail(format!("{}, {}", f.size(), gb(m.bytes))))
        .collect();
    let current = s.model.as_ref().map(|m| m.name.as_str());
    // Until the list arrives, there is the model itself.
    if let Some(c) = current.filter(|c| options.iter().all(|o| o.id() != *c)) {
        options.push(SelectOption::new(c, c));
    }
    Select::options("model", &options)
        .label("Model")
        .placeholder("Choose a model")
        .current(current)
        .disabled(s.busy || matches!(s.stage, Stage::Loading(_)))
        .open_state(&s.picker, |s: &mut App| &mut s.picker)
        .on_choose(|s: &mut App, name, _| s.pick(name))
        .build(&t.kit, layer)
}

pub fn view(s: &App, t: &Theme, layer: &mut Vec<El>) -> El {
    let k = &t.kit;
    let body = |s: &str| text(s).font(BODY).color(k.c.text_muted).wrap();
    let column = col().w(460.0).gap(16.0);
    let column = match &s.stage {
        Stage::NeedsModel { error } => {
            let mut c = column
                .child(text("Get the model").font(TITLE).color(k.c.text_base))
                .child(body(
                    "KVLM runs LFM3 1.7B by LiquidAI on your own GPU. It downloads once from Hugging Face, \
                     and after that nothing you type leaves this computer.",
                ))
                .child(body(&format!("It will be stored in {}.", models_dir().display())));
            if let Some(e) = error {
                c = c.child(
                    Callout::danger()
                        .title("The download did not finish")
                        .description(format!("{e}. What arrived so far is kept, so you can continue."))
                        .build(k),
                );
            }
            let label = if error.is_some() { "Continue download".into() } else { format!("Download {}", gb(TARGET.bytes + DRAFT.bytes)) };
            c.child(
                row()
                    .gap(8.0)
                    .items_center()
                    .child(
                        Button::new(label)
                            .variant(ButtonVariant::Submit)
                            .control_size(ControlSize::Large)
                            .on_press(|s: &mut App| s.download())
                            .build(k)
                            .key("download"),
                    )
                    .child(
                        Button::new("Read the model licence")
                            .variant(ButtonVariant::Ghost)
                            .control_size(ControlSize::Large)
                            .on_press(|_: &mut App, tx: &mut Tx| {
                                let _ = tx.open_url(LICENSE_URL);
                            })
                            .build(k),
                    ),
            )
            .child(
                text("The licence allows free use, with a revenue limit for companies.").font(LABEL).color(k.c.text_muted).wrap(),
            )
            .children((!s.models.is_empty()).then(|| {
                row()
                    .gap(4.0)
                    .items_center()
                    .child(text("Or use one that is already on this computer:").font(LABEL).color(k.c.text_muted))
                    .child(picker(s, t, layer))
            }))
        }
        Stage::Downloading { done, total, per_second } => {
            let left = (total - done) as f64 / per_second.max(1.0);
            let note = if *per_second > 0.0 {
                let time = if left > 90.0 { format!("{:.0} min", left / 60.0) } else { format!("{left:.0} s") };
                format!("{} of {}, {:.0} MB/s, about {time} left", gb(*done), gb(*total), per_second / 1e6)
            } else {
                "Connecting to Hugging Face".into()
            };
            column
                .child(text("Downloading the model").font(TITLE).color(k.c.text_base))
                .child(
                    Progress::new(Some(*done as f32 / (*total).max(1) as f32))
                        .label("Download progress")
                        .height(6.0)
                        .color(t.drafted)
                        .track_color(t.line)
                        .build(k),
                )
                .child(text(note).key("note").font(LABEL.features("'tnum' 1")).color(k.c.text_muted))
                .child(row().child(Button::new("Stop").on_press(|s: &mut App| s.stop()).build(k)))
        }
        Stage::Broken(e) => column
            .child(text("The model could not be loaded").font(TITLE).color(k.c.text_base))
            .child(body(e))
            .child(body(
                "KVLM needs a GPU with a current driver, and a little more free graphics memory than the model's size. \
                 Close other GPU programs and try again, or choose a smaller model.",
            ))
            .child(
                row()
                    .gap(8.0)
                    .items_center()
                    .child(
                        Button::new("Try again")
                            .variant(ButtonVariant::Submit)
                            .on_press(|s: &mut App| s.reload(s.kv))
                            .build(k),
                    )
                    .child(picker(s, t, layer)),
            ),
        _ => column,
    };
    col().w_full().h_full().center().child(column)
}

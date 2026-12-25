//! Colours and type. Cool paper and ink; cobalt means "drafted", amber means "the model itself".

use rune::{Color, TextStyle, hex};
use rune_kit::{Kit, PaletteSeed};

pub struct Theme {
    pub kit: Kit,
    /// The engine panel, one step away from the page.
    pub panel: Color,
    pub line: Color,
    pub drafted: Color,
    pub model: Color,
    /// Parts of a stacked bar, from most to least prominent.
    pub parts: [Color; 5],
}

fn c(s: &str) -> Color {
    hex(s).expect("theme colours are valid")
}

impl Theme {
    pub fn new(dark: bool) -> Self {
        let seed = if dark {
            PaletteSeed { bg: c("#171B26"), fg: c("#E4E8F2"), accent: c("#8FA2FF") }
        } else {
            PaletteSeed { bg: c("#FCFCFD"), fg: c("#1B2233"), accent: c("#2F4BDE") }
        };
        let pick = |light: &str, d: &str| c(if dark { d } else { light });
        let mut kit = Kit::from_palette(seed);
        // The derived knob is dark on a light page; a white one reads as "on" in both.
        (kit.c.knob, kit.c.knob_on) = (c("#FFFFFF"), c("#FFFFFF"));
        Self {
            kit,
            panel: pick("#EDF0F6", "#1F2533"),
            line: pick("#D9DEE9", "#2E3547"),
            drafted: pick("#2F4BDE", "#8FA2FF"),
            model: pick("#D98A00", "#F2B441"),
            parts: [
                pick("#2F4BDE", "#8FA2FF"),
                pick("#7E92F0", "#5D70CC"),
                pick("#3D8F86", "#62B8AD"),
                pick("#B0567F", "#D987AC"),
                pick("#A3ACC0", "#66708A"),
            ],
        }
    }
}

pub const TITLE: TextStyle = TextStyle::new(26.0, 600.0).lh(32.0).tracking(-0.4);
pub const HEADING: TextStyle = TextStyle::new(14.0, 600.0).lh(20.0);
pub const BODY: TextStyle = TextStyle::new(15.0, 400.0).lh(24.0);
pub const LABEL: TextStyle = TextStyle::new(13.0, 400.0).lh(18.0);
/// Figures that change while you watch keep their width.
pub const FIGURE: TextStyle = TextStyle::new(13.0, 500.0).lh(18.0).features("'tnum' 1");

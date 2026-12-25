//! Looped transformers: tiny networks with hand-written weights that solve puzzles exactly.
//!
//! The networks come from LoopedWSP (<https://github.com/mbzuai-oryx/LoopedWSP>, MIT). Each is one
//! transformer block that runs over and over, so a harder puzzle takes more loops and not more
//! weights. A small language model fails at such puzzles, so the app passes them on:
//!
//! 1. [`Puzzle::find`] recognises a puzzle in a message.
//! 2. [`net`] runs the network on the CPU.
//! 3. [`Puzzle::solve`] checks the answer with ordinary code. A wrong answer is an error, and the
//!    caller lets the language model reply instead.

mod net;
mod puzzle;

pub use net::{NAMES, Run, run};
pub use puzzle::{Puzzle, Solution};

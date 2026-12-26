//! KVLM: a small, fast, local LLM inference engine.
//!
//! The crate is layered bottom-up:
//!
//! * [`gguf`]      memory-mapped GGUF reader (weights, metadata, quant formats)
//! * [`tokenizer`] byte-level BPE and SentencePiece with special tokens, plus streaming decode
//! * [`config`]    typed hyper-parameters for the target model and its drafter
//! * [`reference`] slow, simple CPU forward pass: the correctness oracle for the GPU
//! * [`convert`]   makes small GGUF files of published drafters
//! * [`cpu`]       matrix products and whole layers on the processor, for models that exceed the GPU
//! * [`gpu`]       wgpu device, WGSL kernels and the GPU model graph
//! * [`sampler`]   temperature / top-k / top-p / repetition penalty
//! * [`engine`]    prefill, decode and DFlash 2 speculative loops, with statistics
//! * [`chat`]      prompts in every family's own chat format, and `<think>` splitting
//! * [`looped`]    tiny hand-written transformers that solve puzzles exactly
//! * [`fetch`]     downloads LFM3 and its drafter
//! * [`prompts`]   keeps the caches of long prompts on disk
//! * [`library`]   finds the models on this computer, Ollama's included

pub mod fetch;
pub mod chat;
pub mod config;
pub mod convert;
pub mod cpu;
pub mod engine;
pub mod gguf;
pub mod gpu;
pub mod library;
pub mod looped;
pub mod memory;
pub mod prompts;
pub mod reference;
pub mod sampler;
#[doc(hidden)]
pub mod skim;
mod split;
pub mod tokenizer;

pub use engine::{Engine, EngineOptions, Event, GenParams, GenStats, Speculation, StopReason};
pub use gpu::KvPrecision;
pub use library::Model;
pub use sampler::SamplingParams;

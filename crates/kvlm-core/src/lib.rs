//! KVLM: a small, fast, local LLM inference engine.
//!
//! The crate is layered bottom-up:
//!
//! * [`gguf`]      memory-mapped GGUF reader (weights, metadata, quant formats)
//! * [`tokenizer`] byte-level BPE with special tokens, plus streaming decode
//! * [`config`]    typed hyper-parameters for the target model and its drafter
//! * [`reference`] slow, simple CPU forward pass: the correctness oracle for the GPU
//! * [`gpu`]       wgpu device, WGSL kernels and the GPU model graph
//! * [`sampler`]   temperature / top-k / top-p / repetition penalty
//! * [`engine`]    prefill, decode and DFlash 2 speculative loops, with statistics
//! * [`chat`]      ChatML prompt building and `<think>` splitting
//! * [`looped`]    tiny hand-written transformers that solve puzzles exactly
//! * [`fetch`]     downloads the model files

pub mod fetch;
pub mod chat;
pub mod config;
pub mod engine;
pub mod gguf;
pub mod gpu;
pub mod looped;
pub mod reference;
pub mod sampler;
pub mod tokenizer;

pub use engine::{Engine, EngineOptions, Event, GenParams, GenStats, Speculation, StopReason};
pub use gpu::KvPrecision;
pub use sampler::SamplingParams;

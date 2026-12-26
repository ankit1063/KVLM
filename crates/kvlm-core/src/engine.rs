//! Text generation: prompt processing, decoding and DFlash 2 speculation.

use crate::config::ModelConfig;
use crate::gguf::Gguf;
use crate::prompts::{Store, WORTHWHILE};
use crate::gpu::{Gpu, GpuModel, KvPrecision, MAX_BATCH, MemoryUse, OUT_RING, Pass, SHORTEST_COPY, SHORTEST_COPY_ALONE, StateHead};
use crate::skim;
use crate::split::Split;
use crate::sampler::{Sampler, SamplingParams};
use crate::tokenizer::Tokenizer;
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::{collections::{HashMap, VecDeque}, path::PathBuf, sync::Arc, time::Instant};

/// Decode steps queued on the GPU before the first result is read back.
const IN_FLIGHT: usize = 3;
/// Reading ahead waits until this many tokens are new, or every key press would start it.
const LEAST_AHEAD: usize = 128;
/// Tokens of a reply to make room for along with its prompt.
const REPLY: usize = 2048;
/// Rolling caches keep enough history to step back this far without a checkpoint.
const MAX_REWIND: usize = 240;

#[derive(Clone, Debug, Default)]
pub struct EngineOptions {
    pub model: PathBuf,
    /// DFlash 2 drafter. Without it the engine only drafts by copying from earlier text.
    pub draft: Option<PathBuf>,
    /// Index from [`crate::gpu::list_devices`]; `None` picks the fastest GPU.
    pub device: Option<usize>,
    pub kv: KvPrecision,
    /// Keep the caches of long prompts in this folder. See [`crate::prompts`].
    pub prompts: Option<PathBuf>,
}

/// When to use the drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Speculation {
    Off,
    /// Always draft.
    Always,
    /// Draft while it pays, fall back to plain decoding on text the drafter cannot predict.
    #[default]
    Adaptive,
}

#[derive(Clone, Copy, Debug)]
pub struct GenParams {
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub speculation: Speculation,
    /// Copy drafts from earlier text when the reply repeats it.
    pub copy_drafts: bool,
    /// Keep going after the end-of-turn token. For benchmarks.
    pub ignore_eos: bool,
    /// Read very long prompts faster but less thoroughly: most layers read only the parts that
    /// matter for the question. See skim.rs.
    pub skim: bool,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 4096,
            sampling: SamplingParams::default(),
            speculation: Speculation::default(),
            copy_drafts: true,
            ignore_eos: false,
            skim: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum StopReason {
    #[default]
    EndOfTurn,
    MaxTokens,
    ContextFull,
    Cancelled,
}

/// Measurements of one generation, updated live.
#[derive(Clone, Debug, Default)]
pub struct GenStats {
    pub prompt_tokens: usize,
    /// Prompt tokens found in the cache, from an earlier turn or from reading ahead.
    pub cached_tokens: usize,
    /// Those of them that [`Engine::read_ahead`] had read.
    pub ahead_tokens: usize,
    /// Prompt tokens that the last layers read, if the prompt was skimmed.
    pub skimmed_to: Option<usize>,
    pub prompt_seconds: f64,
    pub generated: usize,
    /// Time from the first generated token to the latest one.
    pub decode_seconds: f64,
    /// Draft-and-verify rounds, and the drafted tokens that were kept.
    pub rounds: usize,
    pub accepted: usize,
    /// Rounds whose draft was copied from earlier text.
    pub copied: usize,
    /// `histogram[n]` counts the rounds that gained `n` tokens.
    pub histogram: Vec<usize>,
    pub plain_steps: usize,
    pub stop: StopReason,
    pub context_used: usize,
    pub memory: MemoryUse,
}

impl GenStats {
    pub fn prompt_speed(&self) -> f64 {
        (self.prompt_tokens - self.cached_tokens) as f64 / self.prompt_seconds.max(1e-9)
    }
    /// Tokens per second after the first token.
    pub fn decode_speed(&self) -> f64 {
        self.generated.saturating_sub(1) as f64 / self.decode_seconds.max(1e-9)
    }
    /// Tokens gained per draft-and-verify round, the corrected token included.
    pub fn tokens_per_round(&self) -> f64 {
        if self.rounds == 0 { 0.0 } else { 1.0 + self.accepted as f64 / self.rounds as f64 }
    }
}

/// Progress reported while generating.
pub enum Event<'a> {
    Prompt { done: usize, total: usize },
    Tokens { ids: &'a [u32], stats: &'a GenStats },
}

pub struct Engine {
    pub tokenizer: Arc<Tokenizer>,
    model: GpuModel,
    /// The layers that did not fit on the graphics card.
    split: Option<Split>,
    /// Tokens whose cache entries are valid, and the furthest position ever written.
    cached: Vec<u32>,
    written: usize,
    /// Prefix length covered by the saved rolling state.
    checkpoint: usize,
    /// Prefix length of the rolling state kept for the disk, or 0.
    early: usize,
    /// Tokens at the end of `cached` that were read ahead of a question.
    ahead: usize,
    /// Length of the skimmed prompt that `cached` starts with, or 0. It cannot be shortened.
    skimmed: usize,
    saved: Option<Store>,
    options: EngineOptions,
    readbacks: Vec<wgpu::Buffer>,
    /// Observed seconds per plain step and per speculative round.
    cost_plain: f64,
    cost_round: f64,
}

impl Engine {
    pub fn load(opt: &EngineOptions, mut progress: impl FnMut(f32)) -> Result<Self> {
        let g = Gguf::open(&opt.model)?;
        let d = opt.draft.as_ref().map(Gguf::open).transpose()?;
        let tokenizer = Arc::new(Tokenizer::from_gguf(&g)?);
        let gpu = Gpu::new(opt.device)?;
        let model = GpuModel::load(gpu, &g, d.as_ref(), opt.kv, &mut progress)?;
        model.gpu.wait()?;
        let split = match model.first_layer() {
            0 => None,
            n => Some(Split::load(g, &model, |il| progress(il as f32 / n as f32))?),
        };
        if split.is_some() {
            progress(1.0);
        }
        Ok(Self {
            tokenizer,
            model,
            cached: vec![],
            written: 0,
            checkpoint: 0,
            early: 0,
            ahead: 0,
            skimmed: 0,
            // Without a usable folder the engine works as before.
            saved: opt.prompts.as_ref().filter(|_| split.is_none()).and_then(|dir| Store::open(dir, opt).ok()),
            split,
            options: opt.clone(),
            readbacks: vec![],
            cost_plain: 0.0,
            cost_round: 0.0,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.model.cfg
    }
    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.model.gpu
    }
    pub fn model(&mut self) -> &mut GpuModel {
        &mut self.model
    }
    pub fn has_draft(&self) -> bool {
        self.model.has_draft()
    }
    pub fn kv_precision(&self) -> KvPrecision {
        self.model.kv_precision()
    }
    /// The longest conversation this model and engine can hold.
    pub fn context_limit(&self) -> usize {
        self.model.context_limit()
    }
    pub fn context_capacity(&self) -> usize {
        self.model.capacity()
    }

    /// Forget all cached text.
    pub fn reset(&mut self) {
        self.cached.clear();
        self.written = 0;
        self.checkpoint = 0;
        self.early = 0;
        self.ahead = 0;
        self.skimmed = 0;
        self.model.set_skipped([0; 4]);
    }

    /// Make room for a text. If it does not fit in the GPU's memory with the default cache format,
    /// go on with a smaller one, which costs a little quality.
    fn make_room(&mut self, tokens: usize) -> Result<()> {
        self.make_room_on_card(tokens)?;
        self.follow();
        Ok(())
    }

    /// Give the processor's layers as much room as those on the card have.
    fn follow(&mut self) {
        if let Some(s) = &mut self.split {
            s.reserve(self.model.capacity() + 64);
        }
    }

    fn make_room_on_card(&mut self, tokens: usize) -> Result<()> {
        let least = tokens + self.model.block();
        // Rather with some room for the reply.
        let tokens = (least + REPLY).min(self.context_limit()).max(least);
        let full = self.model.reserve(tokens);
        if full.is_ok() || least > self.context_limit() {
            return full;
        }
        if self.kv_precision() == KvPrecision::Q8 {
            self.reset();
            self.options.kv = KvPrecision::Mixed;
            self.model.set_kv_precision(self.options.kv)?;
            // Caches on disk have the other format.
            self.saved = self.options.prompts.as_ref().and_then(|dir| Store::open(dir, &self.options).ok());
            if self.model.reserve(tokens).is_ok() {
                return Ok(());
            }
        }
        self.model.reserve(least)
    }

    fn submit(&self, pass: Pass) {
        let mut enc = self.model.gpu.device.create_command_encoder(&Default::default());
        self.model.record(&mut enc, pass);
        self.model.gpu.queue.submit([enc.finish()]);
    }

    /// Set the next batch, for a pass of `submit`.
    fn start(&mut self, past: usize, tokens: &[u32], penalty: f32) -> Result<()> {
        match &mut self.split {
            Some(s) => s.start(&self.model, past, tokens, penalty),
            None => {
                let head = StateHead { past: past as u32, n: tokens.len() as u32, penalty, ..Default::default() };
                self.model.write_state(head, tokens);
                Ok(())
            }
        }
    }

    /// How much of `prompt` can be reused, restoring the checkpoint if that helps.
    fn reuse_prefix(&mut self, prompt: &[u32]) -> usize {
        // The last prompt token always runs again: its logits are needed.
        let common = self.cached.iter().zip(&prompt[..prompt.len() - 1]).take_while(|(a, b)| a == b).count();
        if self.written.saturating_sub(common) <= MAX_REWIND || !self.model.rolls() {
            return common;
        }
        if self.checkpoint > 0 && self.checkpoint <= common {
            self.model.restore_checkpoint();
            if let Some(s) = &mut self.split {
                s.layers.restore();
            }
            self.written = self.checkpoint;
            return self.checkpoint;
        }
        0
    }

    /// Load the caches of a prompt on disk that starts like this one, if that saves enough.
    fn load_saved(&mut self, prompt: &[u32]) {
        let Some(store) = &mut self.saved else { return };
        let common = self.cached.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let rolls = self.model.rolls();
        let Some(f) = store.find(prompt, rolls, MAX_REWIND).filter(|f| f.at >= common + WORTHWHILE) else { return };
        // Whatever happens, the old caches are gone.
        self.cached.clear();
        (self.written, self.checkpoint, self.early, self.ahead, self.skimmed) = (0, 0, 0, 0, 0);
        self.model.set_skipped([0; 4]);
        let model = &self.model;
        let loaded = store.load(&f, |n| model.export_sizes(n, f.early), |i, data| model.import(i, data, f.early));
        if let Ok(mut tokens) = loaded {
            tokens.truncate(if f.early { f.at } else { tokens.len() });
            self.written = tokens.len();
            self.cached = tokens;
        }
    }

    /// Find the start of `text` in the caches or on disk, and forget what does not belong to it.
    fn resume(&mut self, text: &[u32]) -> usize {
        self.load_saved(text);
        if self.skimmed > self.cached.iter().zip(text).take_while(|(a, b)| a == b).count() {
            self.reset();
        }
        let before = self.cached.len();
        let done = self.reuse_prefix(text);
        self.cached.truncate(done);
        self.ahead = self.ahead.saturating_sub(before - done);
        if self.early > done {
            self.early = 0;
        }
        done
    }

    /// Whether later turns may need the rolling state from before the end of a text.
    fn keeps_early(&self) -> bool {
        self.saved.is_some() && self.model.rolls() && self.early == 0
    }

    /// Call this in free time after loading, until `go_on` says that there is something to do.
    ///
    /// Once per start, after about two seconds of reading, NVIDIA's driver makes the busiest
    /// kernels run 5 to 20 times slower for a while; a fresh copy of the same kernels is fast at
    /// once. So this reads a made-up text until that has happened. Returns whether it has.
    pub fn warm_up(&mut self, mut go_on: impl FnMut() -> bool) -> Result<bool> {
        if !self.model.gpu.wide_matrices || self.split.is_some() || !self.cached.is_empty() {
            return Ok(false);
        }
        let begin = Instant::now();
        let places = (self.model.capacity() / MAX_BATCH - 1).max(1);
        let (mut best, mut slow, mut normal) = (f64::MAX, false, 0);
        for i in 0.. {
            // It usually takes 2 to 5 seconds of work.
            let enough = begin.elapsed().as_secs_f64() > if slow { 15.0 } else { 6.0 };
            if enough || normal == 12 || !go_on() {
                break;
            }
            let t = Instant::now();
            self.start(i % places * MAX_BATCH, &[0; MAX_BATCH], 1.0)?;
            self.submit(Pass::Prompt { n: MAX_BATCH, sample: false });
            self.model.gpu.wait()?;
            let t = t.elapsed().as_secs_f64();
            best = best.min(t);
            slow |= t > 2.5 * best;
            normal = if slow && t < 1.4 * best { normal + 1 } else { 0 };
        }
        self.reset();
        Ok(normal == 12)
    }

    /// Read a text whose question is still being typed, so that [`Engine::generate`] finds it in
    /// the caches. `go_on` is asked before every block; whatever was read by then stays.
    /// Returns the number of tokens read.
    pub fn read_ahead(&mut self, text: &[u32], mut go_on: impl FnMut() -> bool) -> Result<usize> {
        ensure!(text.iter().all(|&t| (t as usize) < self.model.cfg.vocab), "token id outside the vocabulary");
        let common = self.cached.iter().zip(text).take_while(|(a, b)| a == b).count();
        if text.len() < common + LEAST_AHEAD {
            return Ok(0);
        }
        self.make_room(text.len())?;
        let start = self.resume(text);
        while self.cached.len() < text.len() && go_on() {
            let past = self.cached.len();
            if let Some(split) = &mut self.split
                && let Some(size) = split.visit_size(&self.model, text.len() - past)
            {
                let batch = &text[past..past + size];
                let done = split.read(&mut self.model, past, batch, 1.0, false, |_| go_on())?;
                self.written = self.written.max(past + size);
                if !done {
                    break;
                }
                self.cached.extend_from_slice(batch);
                self.ahead += size;
                self.model.gpu.wait()?;
                continue;
            }
            let batch = &text[past..text.len().min(past + MAX_BATCH)];
            self.start(past, batch, 1.0)?;
            self.submit(Pass::Prompt { n: batch.len(), sample: false });
            self.cached.extend_from_slice(batch);
            self.written = self.cached.len();
            self.ahead += batch.len();
            // One block at a time: a question that arrives now should not wait for more.
            self.model.gpu.wait()?;
        }
        if self.cached.len() == text.len() && text.len() >= WORTHWHILE && self.keeps_early() {
            self.model.save_early();
            self.early = text.len();
        }
        Ok(self.cached.len() - start)
    }

    /// Generate a reply to `prompt`. `on_event` returns `false` to cancel.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        mut on_event: impl FnMut(Event) -> bool,
    ) -> Result<GenStats> {
        ensure!(!prompt.is_empty(), "the prompt is empty");
        ensure!(prompt.iter().all(|&t| (t as usize) < self.model.cfg.vocab), "token id outside the vocabulary");
        let start = Instant::now();
        self.model.copying = params.copy_drafts;
        let mut stats = GenStats { prompt_tokens: prompt.len(), ..Default::default() };
        self.make_room(prompt.len())?;

        let mut seen = vec![0u32; self.model.cfg.vocab.div_ceil(32)];
        let penalty = params.sampling.repeat_penalty;
        if penalty != 1.0 {
            prompt.iter().for_each(|&t| seen[t as usize / 32] |= 1 << (t % 32));
        }
        self.model.write_seen(&seen);

        // --- prompt ---------------------------------------------------------------------
        let mut done = self.resume(prompt);
        stats.cached_tokens = done;
        stats.ahead_tokens = std::mem::take(&mut self.ahead).min(done);
        if params.skim
            && prompt.len() - done >= skim::WORTHWHILE
            && self.model.can_skim()
        {
            // It starts over: the late layers have to be read in one go.
            self.reset();
            stats.cached_tokens = 0;
            stats.ahead_tokens = 0;
            let Some(kept) = self.skim(prompt, penalty, &mut on_event)? else {
                self.reset();
                stats.stop = StopReason::Cancelled;
                stats.prompt_seconds = start.elapsed().as_secs_f64();
                return Ok(stats);
            };
            stats.skimmed_to = Some(kept);
            done = prompt.len();
        }
        while done < prompt.len() {
            if let Some(split) = &mut self.split
                && let Some(size) = split.visit_size(&self.model, prompt.len() - done)
            {
                let total = prompt.len();
                let last = done + size == total;
                let ok = split.read(&mut self.model, done, &prompt[done..done + size], penalty, last, |part| {
                    on_event(Event::Prompt { done: done + (size as f32 * part) as usize, total })
                })?;
                self.written = self.written.max(done + size);
                if ok {
                    self.cached.extend_from_slice(&prompt[done..done + size]);
                    done += size;
                }
                if !ok || !on_event(Event::Prompt { done, total }) {
                    stats.stop = StopReason::Cancelled;
                    stats.prompt_seconds = start.elapsed().as_secs_f64();
                    return Ok(stats);
                }
                continue;
            }
            let batch = &prompt[done..(done + MAX_BATCH).min(prompt.len())];
            let last = done + batch.len() == prompt.len();
            // Far enough from the end for another question, and only once.
            let left = prompt.len() - done;
            if self.keeps_early() && done >= WORTHWHILE && left <= 2 * MAX_BATCH && left > MAX_BATCH {
                self.model.save_early();
                self.early = done;
            }
            self.start(done, batch, penalty)?;
            self.submit(Pass::Prompt { n: batch.len(), sample: last });
            done += batch.len();
            self.cached.extend_from_slice(batch);
            self.written = done;
            if !on_event(Event::Prompt { done, total: prompt.len() }) {
                stats.stop = StopReason::Cancelled;
                stats.prompt_seconds = start.elapsed().as_secs_f64();
                return Ok(stats);
            }
        }
        let mut sampler = Sampler::new(params.sampling);
        let first = sampler.pick(&mut self.model.read_candidates(1)?.swap_remove(0), &[]);
        stats.prompt_seconds = start.elapsed().as_secs_f64();
        // Rolling caches past this point get overwritten by the reply; the next turn, whose
        // prompt drops the reasoning, resumes from here.
        self.model.save_checkpoint();
        if let Some(s) = &mut self.split {
            s.layers.save();
        }
        self.checkpoint = prompt.len();

        // --- decode ---------------------------------------------------------------------
        let mut run = Run { params, stats, on_event: &mut on_event, tok: self.tokenizer.clone(), t0: Instant::now() };
        if run.push(self, &[first]) {
            if self.split.is_some() {
                self.decode_split(first, &mut run, &mut sampler, &mut seen)?;
            } else if params.sampling.is_pure_greedy() {
                self.decode_greedy(first, &mut run)?;
            } else {
                self.decode_sampled(first, &mut run, &mut sampler, &mut seen)?;
            }
        }
        let early = std::mem::take(&mut self.early);
        if let Some(store) = &mut self.saved
            && prompt.len() - run.stats.cached_tokens + run.stats.ahead_tokens >= WORTHWHILE
            && self.skimmed == 0
            && !store.has(prompt)
        {
            let parts = self.model.export(prompt.len(), early > 0)?;
            store.save(prompt, early, parts);
        }
        // `cached` ends with the last token, which was emitted but never fed to the model.
        self.cached.pop();
        self.model.gpu.wait()?;
        Ok(run.stats)
    }

    /// Read a whole prompt, but only its important parts with most layers. Returns how many
    /// tokens the last ones got, or `None` when cancelled.
    fn skim(&mut self, prompt: &[u32], penalty: f32, on_event: &mut dyn FnMut(Event) -> bool) -> Result<Option<usize>> {
        let width = self.model.cfg.hidden * 4;
        let n = prompt.len();
        let mut places: Vec<u32> = (0..n as u32).collect();
        // What the sections so far have made of the tokens at `places`.
        let mut residuals: Vec<u8> = vec![];
        let mut skipped = [0; 4];
        let sections = skim::STEPS.len() + 1;
        for index in 0..sections {
            skipped[index] = (n - places.len()) as u32;
            let more = index + 1 < sections;
            let mut out: Vec<u8> = Vec::with_capacity(if more { places.len() * width } else { 0 });
            let mut waiting: VecDeque<(wgpu::Buffer, usize)> = VecDeque::new();
            // The last batch picks, so the first one is the short one.
            let short = places.len() % MAX_BATCH;
            let mut done = 0;
            while done < places.len() {
                let size = if done == 0 && short > 0 { short } else { MAX_BATCH };
                let range = done..done + size;
                if index == 0 {
                    let head = StateHead { past: done as u32, n: size as u32, penalty, ..Default::default() };
                    self.model.write_state(head, &prompt[range.clone()]);
                } else {
                    let bytes = range.start * width..range.end * width;
                    self.model.write_picked(done, &places[range.clone()], &residuals[bytes], penalty);
                }
                done = range.end;
                let pass = Pass::Section { index, n: size, sample: !more && done == places.len() };
                if !more {
                    self.submit(pass);
                    continue;
                }
                let gpu = &self.model.gpu;
                let rb = if waiting.len() < IN_FLIGHT {
                    gpu.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("residuals"),
                        size: (MAX_BATCH * width) as u64,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    })
                } else {
                    self.collect(&mut waiting, &mut out)?
                };
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                self.model.record(&mut enc, pass);
                enc.copy_buffer_to_buffer(self.model.residuals().raw(), 0, &rb, 0, (size * width) as u64);
                enc.map_buffer_on_submit(&rb, wgpu::MapMode::Read, .., |_| {});
                gpu.queue.submit([enc.finish()]);
                waiting.push_back((rb, size * width));
                // Nearly all of the time goes into the first section.
                if index == 0 && !on_event(Event::Prompt { done, total: n }) {
                    gpu.wait()?;
                    return Ok(None);
                }
            }
            if more {
                while !waiting.is_empty() {
                    self.collect(&mut waiting, &mut out)?;
                }
                let kept = self.model.pick(index, places.len(), places.len().min(MAX_BATCH))?;
                residuals = kept.par_iter().flat_map_iter(|&i| &out[i as usize * width..][..width]).copied().collect();
                places = kept.iter().map(|&i| places[i as usize]).collect();
            }
        }
        self.cached = prompt.to_vec();
        (self.written, self.skimmed) = (n, n);
        self.model.set_skipped(skipped);
        Ok(Some(places.len()))
    }

    /// Wait for the oldest batch of residuals and append it to `out`.
    fn collect(&self, waiting: &mut VecDeque<(wgpu::Buffer, usize)>, out: &mut Vec<u8>) -> Result<wgpu::Buffer> {
        let (rb, bytes) = waiting.pop_front().expect("a batch on its way");
        let view = self.mapped(&rb)?;
        out.extend_from_slice(&view[..bytes]);
        drop(view);
        rb.unmap();
        Ok(rb)
    }

    /// Greedy decoding with several steps queued ahead. The GPU accepts tokens by itself.
    fn decode_greedy(&mut self, first: u32, run: &mut Run) -> Result<()> {
        self.model.write_state(
            StateHead { past: self.cached.len() as u32 - 1, n: 1, penalty: 1.0, ..Default::default() },
            &[first],
        );
        let mut policy = Policy::new(run.params, self);
        let mut queue: VecDeque<(wgpu::Buffer, Pass)> = VecDeque::new();
        let (mut read_len, mut read_cycles) = (0u32, 0u32);
        let mut mark = Instant::now();
        loop {
            while queue.len() < IN_FLIGHT {
                let pass = if policy.draft(&self.cached) { Pass::Speculate } else { Pass::Decode };
                // Worst case: everything queued is accepted in full.
                let ahead = (queue.len() + 2) * self.model.block();
                if self.model.reserve(self.cached.len() + ahead).is_err() {
                    break;
                }
                let rb = self.queue_step(pass);
                queue.push_back((rb, pass));
            }
            let Some((rb, pass)) = queue.pop_front() else {
                run.stats.stop = StopReason::ContextFull;
                return Ok(());
            };
            let (head, out, steps) = self.finish_step(&rb)?;
            self.readbacks.push(rb);
            let ids: Vec<u32> = (read_len..head.out_len).map(|i| out[i as usize % OUT_RING]).collect();
            debug_assert_eq!(head.cycles, read_cycles + 1);
            let step = steps[read_cycles as usize % OUT_RING] as usize;
            let gained = step % 256;
            run.stats.copied += step / 256;
            (read_len, read_cycles) = (head.out_len, head.cycles);
            self.written = self.written.max(head.past as usize + self.model.block());

            policy.observe(pass, gained, mark.elapsed().as_secs_f64());
            mark = Instant::now();
            run.count(pass, gained);
            if !run.push(self, &ids) {
                // Steps still in flight only touch positions past the end of the reply.
                self.written += queue.len() * self.model.block();
                for (rb, _) in queue {
                    self.finish_step(&rb)?;
                    self.readbacks.push(rb);
                }
                policy.store(self);
                return Ok(());
            }
        }
    }

    /// Submit one step plus a copy of its results.
    fn queue_step(&mut self, pass: Pass) -> wgpu::Buffer {
        let gpu = &self.model.gpu;
        let ring = OUT_RING as u64 * 4;
        let rb = self.readbacks.pop().unwrap_or_else(|| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("step results"),
                size: 32 + 2 * ring,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.model.record(&mut enc, pass);
        enc.copy_buffer_to_buffer(self.model.state().raw(), 0, &rb, 0, 32);
        enc.copy_buffer_to_buffer(self.model.out().raw(), 0, &rb, 32, ring);
        enc.copy_buffer_to_buffer(self.model.steps().raw(), 0, &rb, 32 + ring, ring);
        // Map as part of the submission, so waiting for one step does not wait for the rest.
        enc.map_buffer_on_submit(&rb, wgpu::MapMode::Read, .., |_| {});
        gpu.queue.submit([enc.finish()]);
        rb
    }

    /// Steps finish in order: poll until this buffer is mapped.
    fn mapped(&self, rb: &wgpu::Buffer) -> Result<wgpu::BufferView> {
        loop {
            if let Ok(v) = rb.get_mapped_range(..) {
                return Ok(v);
            }
            self.model.gpu.device.poll(wgpu::PollType::Poll)?;
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
    }

    fn finish_step(&self, rb: &wgpu::Buffer) -> Result<(StateHead, Vec<u32>, Vec<u32>)> {
        let view = self.mapped(rb)?;
        let words: &[u32] = bytemuck::cast_slice(&view);
        let head = *bytemuck::from_bytes(bytemuck::cast_slice(&words[..8]));
        let out = words[8..8 + OUT_RING].to_vec();
        let steps = words[8 + OUT_RING..].to_vec();
        drop(view);
        rb.unmap();
        Ok((head, out, steps))
    }

    /// Decoding with sampling or a repetition penalty: the CPU picks each token.
    ///
    /// Every position is sampled from the target's own distribution and a drafted token only
    /// survives if it equals that sample, so speculation does not change what is generated.
    fn decode_sampled(&mut self, first: u32, run: &mut Run, sampler: &mut Sampler, seen: &mut [u32]) -> Result<()> {
        let penalty = run.params.sampling.repeat_penalty;
        let mut policy = Policy::new(run.params, self);
        let mut next = first;
        let mut copy_failed = 0;
        let mut mark = Instant::now();
        loop {
            if self.model.reserve(self.cached.len() + 2 * self.model.block()).is_err() {
                run.stats.stop = StopReason::ContextFull;
                return Ok(());
            }
            let past = self.cached.len() - 1;
            if penalty != 1.0 {
                seen[next as usize / 32] |= 1 << (next % 32);
                self.model.write_seen(seen);
            }
            self.model.write_state(StateHead { past: past as u32, n: 1, penalty, copy_failed, ..Default::default() }, &[next]);
            let drafting = policy.draft(&self.cached);
            let (pass, rows) =
                if drafting { (Pass::SpeculateSample, self.model.block()) } else { (Pass::DecodeSample, 1) };
            self.submit(pass);
            let (head, tokens, cands) = self.model.read_step(rows)?;
            self.written = self.written.max(past + rows);

            let mut ids = Vec::with_capacity(rows);
            for (i, mut c) in cands.into_iter().enumerate() {
                let id = sampler.pick(&mut c, &ids);
                ids.push(id);
                if penalty != 1.0 {
                    seen[id as usize / 32] |= 1 << (id % 32);
                }
                // Row i assumed drafted token i + 1 came next; stop at the first miss.
                if i + 1 < rows && tokens[i + 1] != id {
                    break;
                }
            }
            if drafting && head.copied == 1 {
                run.stats.copied += 1;
                copy_failed = (ids.len() <= 5) as u32;
            }
            self.model.write_history(past + 1, &ids);
            policy.observe(pass, ids.len(), mark.elapsed().as_secs_f64());
            mark = Instant::now();
            run.count(pass, ids.len());
            next = *ids.last().unwrap();
            if !run.push(self, &ids) {
                policy.store(self);
                return Ok(());
            }
        }
    }
}

impl Engine {
    /// Decoding while the first layers run on the processor. Drafts are known before they are
    /// checked, because the processor needs them.
    fn decode_split(&mut self, first: u32, run: &mut Run, sampler: &mut Sampler, seen: &mut [u32]) -> Result<()> {
        let penalty = run.params.sampling.repeat_penalty;
        let mut policy = Policy::new(run.params, self);
        let mut earlier = Repeats::default();
        let mut next = first;
        let mut trusted = SHORTEST_COPY as usize;
        let mut mark = Instant::now();
        loop {
            let block = self.model.block();
            if self.model.reserve(self.cached.len() + 2 * block).is_err() {
                run.stats.stop = StopReason::ContextFull;
                return Ok(());
            }
            self.follow();
            let past = self.cached.len() - 1;
            if penalty != 1.0 {
                seen[next as usize / 32] |= 1 << (next % 32);
                self.model.write_seen(seen);
            }
            let split = self.split.as_mut().expect("only called for split models");
            let drafting = policy.draft(&self.cached);
            let mut copied = false;
            let mut sure = vec![];
            let begin = Instant::now();
            let tokens = if drafting {
                let (len, end) = if run.params.copy_drafts { earlier.latest(&self.cached) } else { (0, 0) };
                copied = len >= if self.model.has_draft() { trusted } else { 1 };
                if copied {
                    // A copy that catches up with the end of the text goes round again.
                    let after = &self.cached[end..];
                    std::iter::once(next).chain(after.iter().copied().cycle()).take(block).collect()
                } else if self.model.has_draft() {
                    let (mut tokens, likely) = split.draft(&self.model, past, next)?;
                    tokens.truncate(split.lengths.choose(&likely));
                    sure = likely;
                    tokens
                } else {
                    vec![next]
                }
            } else {
                vec![next]
            };
            let drafted = Instant::now();
            split.start(&self.model, past, &tokens, penalty)?;
            crate::split::submit(&self.model, Pass::Verify { n: tokens.len() });
            let cands = self.model.read_candidates(tokens.len())?;
            let seconds = drafted.elapsed().as_secs_f64();
            self.written = self.written.max(past + tokens.len());

            let mut ids = Vec::with_capacity(tokens.len());
            for (i, mut c) in cands.into_iter().enumerate() {
                let id = sampler.pick(&mut c, &ids);
                ids.push(id);
                if penalty != 1.0 {
                    seen[id as usize / 32] |= 1 << (id % 32);
                }
                if tokens.get(i + 1) != Some(&id) {
                    break;
                }
            }
            split.lengths.observe(tokens.len(), seconds, (drafted - begin).as_secs_f64(), &sure, ids.len() - 1);
            if copied {
                run.stats.copied += 1;
                // After a poor copy only a long match is trusted, until one works out again.
                trusted = if ids.len() <= 5 { 32 } else { SHORTEST_COPY as usize };
            }
            let pass = if drafting { Pass::SpeculateSample } else { Pass::DecodeSample };
            policy.observe(pass, ids.len(), mark.elapsed().as_secs_f64());
            mark = Instant::now();
            run.count(pass, ids.len());
            next = *ids.last().unwrap();
            if !run.push(self, &ids) {
                policy.store(self);
                return Ok(());
            }
        }
    }
}

/// Bookkeeping of one `generate` call.
struct Run<'a> {
    params: &'a GenParams,
    stats: GenStats,
    on_event: &'a mut dyn FnMut(Event) -> bool,
    tok: Arc<Tokenizer>,
    t0: Instant,
}

impl Run<'_> {
    fn count(&mut self, pass: Pass, gained: usize) {
        let s = &mut self.stats;
        if matches!(pass, Pass::Speculate | Pass::SpeculateSample) {
            s.rounds += 1;
            s.accepted += gained - 1;
            if s.histogram.len() <= gained {
                s.histogram.resize(gained + 1, 0);
            }
            s.histogram[gained] += 1;
        } else {
            s.plain_steps += 1;
        }
    }

    /// Commit new tokens and report them. Returns `false` when generation should end.
    fn push(&mut self, engine: &mut Engine, ids: &[u32]) -> bool {
        let room = self.params.max_tokens - self.stats.generated;
        let mut take = ids.len().min(room);
        let mut stop = (take == room).then_some(StopReason::MaxTokens);
        if !self.params.ignore_eos
            && let Some(p) = ids[..take].iter().position(|&t| self.tok.is_end(t))
        {
            (take, stop) = (p + 1, Some(StopReason::EndOfTurn));
        }
        engine.cached.extend_from_slice(&ids[..take]);
        self.stats.generated += take;
        self.stats.decode_seconds = self.t0.elapsed().as_secs_f64();
        self.stats.context_used = engine.cached.len();
        self.stats.memory = engine.model.gpu.memory();
        let go_on = (self.on_event)(Event::Tokens { ids: &ids[..take], stats: &self.stats });
        self.stats.stop = stop.unwrap_or(if go_on { self.stats.stop } else { StopReason::Cancelled });
        stop.is_none() && go_on
    }
}

/// Decides, step by step, whether drafting pays.
///
/// A round costs more than a plain step but can gain several tokens. The policy compares the
/// measured tokens per second of both. When drafting loses, it decodes plainly for a while,
/// then tries again, waiting longer after every failed attempt.
struct Policy {
    mode: Speculation,
    cost_plain: f64,
    cost_round: f64,
    /// Moving average of tokens gained per round.
    gain: f64,
    plain_left: usize,
    backoff: usize,
    /// Rounds since drafting was (re)started.
    rounds: usize,
    last: Option<Pass>,
    /// For models without a drafter.
    repeats: Option<Repeats>,
}

impl Policy {
    fn new(params: &GenParams, e: &Engine) -> Self {
        let alone = !e.has_draft();
        let mode = if alone && !params.copy_drafts { Speculation::Off } else { params.speculation };
        Self {
            mode,
            repeats: (alone && mode != Speculation::Off).then(Repeats::default),
            cost_plain: e.cost_plain,
            cost_round: e.cost_round,
            gain: 4.0,
            plain_left: 0,
            backoff: 16,
            rounds: 0,
            last: None,
        }
    }

    /// `text` is what has been read back so far. The GPU can be some steps ahead of it.
    fn draft(&mut self, text: &[u32]) -> bool {
        if let Some(r) = &mut self.repeats {
            let price = if self.cost_plain * self.cost_round > 0.0 { self.cost_round / self.cost_plain } else { 1.5 };
            return r.draft(text, price, self.mode == Speculation::Always);
        }
        match self.mode {
            Speculation::Off => false,
            Speculation::Always => true,
            Speculation::Adaptive => {
                if self.plain_left > 0 {
                    self.plain_left -= 1;
                    return false;
                }
                true
            }
        }
    }

    fn observe(&mut self, pass: Pass, gained: usize, seconds: f64) {
        let ema = |old: &mut f64, new: f64, k: f64| *old = if *old == 0.0 { new } else { *old + k * (new - *old) };
        let round = matches!(pass, Pass::Speculate | Pass::SpeculateSample);
        // With queued steps, the time between two results only means something when both
        // steps were of the same kind.
        let same = self.last.replace(pass) == Some(pass);
        if same || self.repeats.is_some() {
            ema(if round { &mut self.cost_round } else { &mut self.cost_plain }, seconds, 0.1);
        }
        if !round {
            return;
        }
        if let Some(r) = &mut self.repeats {
            r.observe(gained);
            return;
        }
        self.rounds += 1;
        ema(&mut self.gain, gained as f64, 0.08);
        if self.mode != Speculation::Adaptive || self.rounds < 16 || self.cost_round == 0.0 {
            return;
        }
        // Until a plain step has been timed, assume a round costs twice as much.
        let plain = if self.cost_plain > 0.0 { self.cost_plain } else { self.cost_round / 2.0 };
        // Gains per round scatter widely, so ask for a clear loss before giving up on drafting.
        if self.gain / self.cost_round < 0.9 / plain {
            self.plain_left = self.backoff;
            self.backoff = (self.backoff * 2).min(256);
            self.rounds = 0;
            self.gain = 4.0;
        } else if self.rounds > 32 {
            self.backoff = 16;
        }
    }

    fn store(&self, e: &mut Engine) {
        e.cost_plain = self.cost_plain;
        e.cost_round = self.cost_round;
    }
}

/// Shortest repeats, in tokens, of the four classes that [`Repeats`] keeps apart.
const CLASSES: [usize; 4] = [SHORTEST_COPY_ALONE as usize, 5, 8, 16];

/// Speculation for models without a drafter: when the end of the text has appeared before, try
/// what followed it then.
///
/// Whether that pays depends on the text and on the GPU. In the manner of NeuralSplice's Neural
/// Reflex (Apache-2.0, see README; no code taken), it learns the gain of a round for short and
/// long repeats separately, compares it with the measured price of a round, and leaves a class
/// alone for a while when it loses.
#[derive(Default)]
struct Repeats {
    /// Where every run of three tokens last ended, and how much of the text is in there.
    ends: HashMap<[u32; CLASSES[0]], usize>,
    known: usize,
    classes: [Class; CLASSES.len()],
    /// Classes of the rounds that have not been observed yet.
    pending: VecDeque<usize>,
}

struct Class {
    /// Moving average of the tokens gained per round.
    gain: f64,
    /// Chances to let pass before the next try, and how many the last loss cost.
    skip: usize,
    backoff: usize,
}

impl Default for Class {
    fn default() -> Self {
        Self { gain: 3.0, skip: 0, backoff: 4 }
    }
}

impl Repeats {
    /// How much of the end of the text is repeated from its latest earlier occurrence.
    fn repeated(&mut self, text: &[u32]) -> usize {
        self.latest(text).0
    }

    /// The same, and where that occurrence ends.
    fn latest(&mut self, text: &[u32]) -> (usize, usize) {
        let run = |end: usize| -> [u32; CLASSES[0]] { text[end - CLASSES[0]..end].try_into().unwrap() };
        // The run at the very end is only looked up, or it would find itself.
        for end in (self.known + 1).max(CLASSES[0])..text.len() {
            self.ends.insert(run(end), end);
            self.known = end;
        }
        let Some(&end) = (text.len() > CLASSES[0]).then(|| self.ends.get(&run(text.len()))).flatten() else { return (0, 0) };
        (text[..end].iter().rev().zip(text.iter().rev()).take(32).take_while(|(a, b)| a == b).count(), end)
    }

    /// `price` is the cost of a round in plain steps.
    fn draft(&mut self, text: &[u32], price: f64, always: bool) -> bool {
        let n = self.repeated(text);
        let Some(class) = CLASSES.iter().rposition(|&least| n >= least) else { return false };
        let c = &mut self.classes[class];
        if !always {
            if c.skip > 0 {
                c.skip -= 1;
                return false;
            }
            if c.gain < price {
                (c.skip, c.backoff) = (c.backoff, (c.backoff * 2).min(256));
                // The next try decides again.
                c.gain = price;
                return false;
            }
        }
        self.pending.push_back(class);
        true
    }

    fn observe(&mut self, gained: usize) {
        let Some(class) = self.pending.pop_front() else { return };
        let c = &mut self.classes[class];
        c.gain += 0.2 * (gained as f64 - c.gain);
        if gained > 4 {
            c.backoff = 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeats_are_measured_from_the_end() {
        let mut r = Repeats::default();
        assert_eq!(r.repeated(&[1, 2, 3]), 0);
        assert_eq!(r.repeated(&[1, 2, 3, 4, 9, 2, 3, 4]), 3);
        assert_eq!(r.repeated(&[1, 2, 3, 4, 9, 2, 3, 4, 9]), 4);
        assert_eq!(r.repeated(&[1, 2, 3, 4, 9, 2, 3, 4, 9, 7]), 0);
        // A loop repeats itself.
        assert_eq!(Repeats::default().repeated(&[5; 20]), 19);
    }

    #[test]
    fn losing_classes_pause() {
        let text = [1, 2, 3, 4, 9, 2, 3, 4];
        let mut r = Repeats::default();
        let mut tries = 0;
        for _ in 0..200 {
            if r.draft(&text, 1.5, false) {
                tries += 1;
                r.observe(1);
            }
        }
        assert!((5..40).contains(&tries), "{tries}");
        let mut r = Repeats::default();
        assert!((0..200).all(|_| r.draft(&text, 1.5, false) && { r.observe(10); true }));
    }
}

//! Models that are larger than the graphics card's memory.
//!
//! The first layers stay in main memory and run on the processor, the last ones, the output and the
//! drafter on the card. So every step crosses from one to the other only once, with the residuals
//! of its tokens, which are small.
//!
//! The processor reads all of its weights for every step, and main memory limits how fast. That
//! takes hardly twice as long for 16 tokens as for one, which makes drafting worth even more here
//! than on the card alone.

use crate::config::ModelConfig;
use crate::cpu::{layers::Layers, matrix::{Input, Shared}, pool::Pool};
use crate::gguf::{Gguf, dequantize};
use crate::gpu::{GpuModel, MAX_BATCH, Pass, StateHead, VISIT_TOKENS};
use anyhow::Result;

/// Fewer new tokens than this are read by the processor. More are worth sending its layers to the
/// card, see `gpu/model/visit.rs`.
const WORTH_A_VISIT: usize = 48;

pub(crate) struct Split {
    /// The embeddings are read from the file.
    g: Gguf,
    pub layers: Layers,
    first: usize,
    h: Vec<f32>,
    features: Features,
    pub lengths: Lengths,
}

/// Chooses how much of a draft gets checked.
///
/// Every token more takes the processor longer, and is lost if one before it was wrong. So this
/// learns the time of a step by its length, and how often the drafter is right when it is so and so
/// sure of itself, and takes the length with the most tokens per second. The idea of paying for a
/// check only what it is worth is from chonk.cpp (MIT).
pub(crate) struct Lengths {
    /// Tokens seen and kept, by the drafter's own estimate of being right.
    tried: [[f64; 2]; 10],
    /// Sums for a straight line through the times: weight, n, n * n, t, n * t.
    sums: [f64; 5],
    /// Seconds for a draft.
    draft: f64,
}

/// The time for `n` tokens compared with that for one, where memory is the limit.
fn usual(n: f64) -> f64 {
    0.93 + 0.07 * n
}

impl Default for Lengths {
    fn default() -> Self {
        Self { tried: [[0.0; 2]; 10], sums: [0.0; 5], draft: 0.0 }
    }
}

impl Lengths {
    fn class(sure: f32) -> usize {
        ((sure * 10.0) as usize).min(9)
    }

    /// How often a token like this one is right. Starts with what the drafter thinks.
    fn right(&self, sure: f32) -> f64 {
        let [seen, kept] = self.tried[Self::class(sure)];
        (kept + 4.0 * sure as f64) / (seen + 4.0)
    }

    fn seconds(&self, n: f64) -> f64 {
        let [w, x, xx, t, xt] = self.sums;
        if w == 0.0 {
            return usual(n);
        }
        let slope = ((w * xt - x * t) / (w * xx - x * x)).max(0.0);
        (t - slope * x) / w + slope * n
    }

    /// How many tokens to check: the last one that is certain and some of the draft.
    pub fn choose(&self, sure: &[f32]) -> usize {
        let (mut all_right, mut gain) = (1.0, 1.0);
        let mut best = (1, 0.0);
        for (i, &s) in sure.iter().enumerate() {
            all_right *= self.right(s);
            gain += all_right;
            let speed = gain / (self.draft + self.seconds(i as f64 + 2.0));
            if speed > best.1 {
                best = (i + 2, speed);
            }
        }
        best.0
    }

    /// The step with `n` tokens took `seconds`, and `kept` of its drafted tokens were right.
    /// `sure` is empty if they were not from the drafter.
    pub fn observe(&mut self, n: usize, seconds: f64, draft: f64, sure: &[f32], kept: usize) {
        if n > 1 && !sure.is_empty() {
            self.draft = if self.draft == 0.0 { draft } else { self.draft + 0.1 * (draft - self.draft) };
            for (i, &s) in sure.iter().take(n - 1).enumerate().take_while(|(i, _)| *i <= kept) {
                let class = &mut self.tried[Self::class(s)];
                *class = class.map(|v| v * 0.99);
                class[0] += 1.0;
                class[1] += (i < kept) as usize as f64;
            }
        }
        // If all steps were equally long there would be no line. So a little of what is usual is
        // always mixed in.
        self.sums = self.sums.map(|s| s * 0.95);
        let scale = seconds / usual(n as f64);
        for (w, n, t) in [(1.0, n as f64, seconds), (0.05, 1.0, scale * usual(1.0)), (0.05, 16.0, scale * usual(16.0))] {
            for (sum, v) in self.sums.iter_mut().zip([1.0, n, n * n, t, n * t]) {
                *sum += w * v;
            }
        }
    }
}

/// What the drafter gets to see of a batch: the inputs of some layers, rounded to 8 bits.
struct Features {
    targets: Vec<usize>,
    /// Blocks of 32 values per token.
    blocks: usize,
    values: Vec<u8>,
    scales: Vec<f32>,
    input: Input,
}

impl Features {
    /// Keep the residuals `h` if they are the input of a layer that the drafter looks at.
    fn take(&mut self, pool: &Pool, il: usize, h: &[f32], width: usize) {
        let Some(slot) = self.targets.iter().position(|&t| t == il) else { return };
        self.input.set(pool, h, width);
        let per = width / 32;
        let tokens = h.len() / width;
        if self.scales.len() < tokens * self.blocks {
            self.scales.resize(tokens * self.blocks, 0.0);
            self.values.resize(tokens * self.blocks * 32, 0);
        }
        for t in 0..tokens {
            let (values, scales) = self.input.row(t);
            let at = t * self.blocks + slot * per;
            self.values[at * 32..][..width].copy_from_slice(values);
            self.scales[at..][..per].copy_from_slice(scales);
        }
    }
}

impl Split {
    pub fn load(g: Gguf, model: &GpuModel, progress: impl FnMut(usize)) -> Result<Self> {
        let first = model.first_layer();
        let blocks = model.feature_blocks();
        Ok(Self {
            // The one after them too: it makes room for visitors.
            layers: Layers::load(&g, &model.cfg, first + 1, progress)?,
            g,
            first,
            lengths: Lengths::default(),
            h: vec![],
            features: Features {
                targets: model.draft_config().map_or(vec![], |d| d.target_layers.clone()),
                blocks,
                values: vec![0; MAX_BATCH * blocks * 32],
                scales: vec![0.0; MAX_BATCH * blocks],
                input: Input::default(),
            },
        })
    }

    pub fn reserve(&mut self, tokens: usize) {
        self.layers.reserve(tokens, self.layers.cfg.sliding_window + MAX_BATCH);
    }

    /// Residuals at the start of the model, or what the drafter starts with.
    fn embed(&mut self, tokens: &[u32], drafter: bool) -> Result<()> {
        let c: &ModelConfig = &self.layers.cfg;
        let (t, data) = self.g.tensor("token_embd.weight")?;
        let stride = t.dtype.row_bytes(t.cols);
        self.h.resize(tokens.len() * c.hidden, 0.0);
        let shared = Shared::new(&mut self.h);
        self.layers.pool.run(tokens.len(), |i| {
            // SAFETY: every token has its own part.
            let (h, id) = (unsafe { shared.part(i * c.hidden, c.hidden) }, tokens[i]);
            dequantize(t.dtype, &data[id as usize * stride..][..stride], h);
            let mut scale = c.embed_scale;
            if c.embed_norm && !drafter {
                scale *= 1.0 / (h.iter().map(|v| v * v).sum::<f32>() / c.hidden as f32 + c.norm_eps).sqrt();
            }
            h.iter_mut().for_each(|v| *v *= scale);
        });
        Ok(())
    }

    /// Let the drafter guess what follows `last`, the token at position `past`. Also says how sure
    /// it is of each guess.
    pub fn draft(&mut self, model: &GpuModel, past: usize, last: u32) -> Result<(Vec<u32>, Vec<f32>)> {
        let mask = model.draft_config().map_or(0, |d| d.mask_token);
        let mut tokens = vec![mask; model.block()];
        tokens[0] = last;
        self.embed(&tokens, true)?;
        model.write_state(StateHead { past: past as u32, n: 1, penalty: 1.0, ..Default::default() }, &[last]);
        model.write_residuals(&self.h);
        submit(model, Pass::Draft);
        model.read_sure_draft()
    }

    /// Run the layers of the processor on `tokens`, and hand over to the card. The next pass of
    /// `model` goes on from there.
    pub fn start(&mut self, model: &GpuModel, past: usize, tokens: &[u32], penalty: f32) -> Result<()> {
        self.embed(tokens, false)?;
        let Self { layers, features, h, first, .. } = self;
        let width = layers.cfg.hidden;
        layers.run(*first, h, past, |pool, il, h| features.take(pool, il, h, width));
        model.write_state(StateHead { past: past as u32, n: tokens.len() as u32, penalty, ..Default::default() }, tokens);
        model.write_residuals(h);
        let n = tokens.len() * features.blocks;
        model.write_features(&features.values[..n * 32], &features.scales[..n]);
        Ok(())
    }
}

impl Split {
    /// How many of the next `left` tokens [`Self::read`] should get, if any.
    pub fn visit_size(&self, model: &GpuModel, left: usize) -> Option<usize> {
        (model.can_visit() && left >= WORTH_A_VISIT).then(|| left.min(VISIT_TOKENS))
    }

    /// Read a part of a prompt with all layers on the card. With `sample` the candidates for the
    /// next token can be read afterwards. `go_on` gets the share that is done; when it says no, the
    /// caches are left half done and this returns `false`.
    pub fn read(
        &mut self,
        model: &mut GpuModel,
        past: usize,
        tokens: &[u32],
        penalty: f32,
        sample: bool,
        mut go_on: impl FnMut(f32) -> bool,
    ) -> Result<bool> {
        self.embed(tokens, false)?;
        let Self { layers, features, h, first, .. } = self;
        let width = layers.cfg.hidden;
        features.take(&layers.pool, 0, h, width);
        let all = layers.cfg.layers.len() as f32;
        let targets = features.targets.clone();
        let show = |l: &Layers, il: usize, h: &[f32]| features.take(&l.pool, il, h, width);
        if !model.visit(layers, past, h, &targets, show, |il| go_on(il as f32 / all))? {
            return Ok(false);
        }
        for start in (0..tokens.len()).step_by(MAX_BATCH) {
            let batch = &tokens[start..tokens.len().min(start + MAX_BATCH)];
            let head = StateHead { past: (past + start) as u32, n: batch.len() as u32, penalty, ..Default::default() };
            model.write_state(head, batch);
            let (at, n) = (start * features.blocks, batch.len() * features.blocks);
            if *first > 0 && n > 0 && features.scales.len() >= at + n {
                model.write_features(&features.values[at * 32..][..n * 32], &features.scales[at..][..n]);
            }
            model.continue_visit(start, batch.len(), sample && start + batch.len() == tokens.len());
        }
        Ok(true)
    }
}

pub(crate) fn submit(model: &GpuModel, pass: Pass) {
    let mut enc = model.gpu.device.create_command_encoder(&Default::default());
    model.record(&mut enc, pass);
    model.gpu.queue.submit([enc.finish()]);
}

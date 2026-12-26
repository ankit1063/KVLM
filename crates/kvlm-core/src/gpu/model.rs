//! The target and drafter as fixed lists of compute dispatches.
//!
//! The lists are built once. A step replays them for a given batch size, so the CPU does no
//! per-token graph work. All mutable position state lives in a GPU buffer ([`StateHead`]),
//! which allows several decode steps to be queued without reading anything back.

use super::shader::Kernel;
use super::upload::Upload;
use super::weights::{self, Matrix, Stack};
use super::{Buf, Gpu, MemKind};
use crate::{cpu, sampler::Sampler, skim};
use crate::config::{Activation, DraftConfig, Gate, LayerKind, Mixing, ModelConfig, rope_freqs};
use crate::gguf::Gguf;
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

mod visit;

/// Largest number of tokens in one prefill batch.
pub const MAX_BATCH: usize = 256;
/// Capacity of the ring that collects accepted tokens on the GPU.
pub const OUT_RING: usize = 4096;
/// Candidates returned per position when sampling.
pub const TOP_K: usize = 64;
/// Tokens that share one weight unpack in batched products.
const TILE: u32 = 16;
/// Slots of the convolution ring: one full batch plus the kernel's history.
const CONV_SLOTS: usize = MAX_BATCH + 32;

/// Positions the rotary table covers, less one batch.
pub(crate) const CONTEXT_LIMIT: usize = 1280 * 256 - 256 * 256;
/// Tokens that all layers read before the next ones follow, while layers visit the card.
pub(crate) const VISIT_TOKENS: usize = 4096;
/// Room for the sizes of all dispatches of the drafter.
const MAX_DRAFT_STEPS: usize = 128;
/// The longest context that attention_units.wgsl reads, because of its attention weights. Longer
/// ones are read by attention_wide.wgsl, which stores none, or else by attention.wgsl.
const TILED_CONTEXT: usize = 32768;
/// Long caches grow by this many positions at a time, short ones by doubling.
const GROWTH: usize = 4096;
/// Bytes sent to the GPU at a time while caches are loaded from disk.
const UPLOAD: usize = 32 << 20;
/// Memory that has to stay free next to the caches, for data on its way to and from the GPU.
const SPARE: u64 = 224 << 20;
/// attention_units.wgsl handles as many heads at a time as have weights of this many bytes in
/// all, so that they stay in the GPU's cache between its passes, but at least
/// `LEAST_HEADS`, or most of the GPU would be idle.
const WEIGHTS_AT_ONCE: u64 = 20 << 20;
const LEAST_HEADS: u32 = 8;
/// The number of heads taken at a time is a multiple of this.
const HEAD_STEP: u32 = 4;
/// The most positions that attention_wide.wgsl takes at a time.
const SPAN: usize = 64;
/// Tiles of 16 tokens and pieces of 16 values per workgroup of its last pass.
const MIX_TILES: u32 = 2;
const MIX_PIECES: u32 = 4;
/// The shortest repeat worth copying from, with a drafter as the alternative and without one.
pub(crate) const SHORTEST_COPY: u32 = 8;
pub(crate) const SHORTEST_COPY_ALONE: u32 = 3;
/// Tokens per block, the last verified one included, for models without a drafter.
const COPY_BLOCK: usize = TILE as usize;
/// The same while copies hold. Such a round takes a third longer than one of `COPY_BLOCK`.
const LONG_COPY: usize = 2 * COPY_BLOCK;

/// Element format of the attention cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvPrecision {
    /// Half floats. Reference quality.
    F16,
    /// 8-bit, one scale per 32 values. 1.9x smaller.
    #[default]
    Q8,
    /// Keys as in `Q8`, values as in `Q4`. 2.5x smaller, and much closer to `Q8` than to `Q4`.
    Mixed,
    /// 4-bit, one scale per 32 values. 3.6x smaller.
    Q4,
}

impl KvPrecision {
    /// Bits per element of keys and of values.
    pub fn bits(self) -> [u32; 2] {
        match self {
            Self::F16 => [16, 16],
            Self::Q8 => [8, 8],
            Self::Mixed => [8, 4],
            Self::Q4 => [4, 4],
        }
    }
    /// 32-bit words per head and position, for keys and for values. See kv.wgsl.
    fn words(self, head_dim: usize) -> [usize; 2] {
        let scales = if self == Self::F16 { 0 } else { head_dim.div_ceil(64) };
        self.bits().map(|bits| head_dim * bits as usize / 32 + scales)
    }
}

/// CPU mirror of the fixed part of the WGSL `State`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct StateHead {
    pub past: u32,
    pub n: u32,
    pub out_len: u32,
    pub cycles: u32,
    pub penalty: f32,
    pub copied: u32,
    pub copy_failed: u32,
    pub picked: u32,
}

/// How many workgroups an op needs for a batch of `t` tokens.
#[derive(Clone, Copy)]
enum Dims {
    /// `(groups, ceil(t / tile))`
    Groups(u32),
    /// `(ceil(t / tile), groups)`
    Across(u32),
    /// `(t, n)`
    TokensBy(u32),
    /// `(n, t)`
    ByTokens(u32),
    Fixed(u32),
    /// One workgroup for every so many positions of the context.
    Reach(u32),
}

struct Stage {
    pipeline: Arc<wgpu::ComputePipeline>,
    bind: wgpu::BindGroup,
}

/// One compiled variant of an op: used for batches of up to `max_batch` tokens.
struct Shape {
    max_batch: u32,
    /// Tokens and row groups handled by one workgroup.
    tile: u32,
    shared: u32,
    stage: Stage,
    /// Runs first, with one workgroup per token and so many per row of values.
    before: Option<(Stage, u32)>,
}

fn single(stage: Stage) -> Vec<Shape> {
    vec![Shape { max_batch: u32::MAX, tile: 1, shared: 1, stage, before: None }]
}

struct Op {
    label: &'static str,
    dims: Dims,
    /// Matrix products come in several shapes, chosen by batch size.
    shapes: Vec<Shape>,
    /// Set for attention only, which then has no `shapes`.
    scan: Option<Scan>,
}

/// The shapes of an attention op. See attention.wgsl.
struct Scan {
    /// One token, split into stretches.
    one: Stage,
    /// Up to `TILE` tokens, split into stretches.
    few: Stage,
    /// `TILE` tokens per workgroup, each reading the whole context.
    many: Stage,
    combine_split: Stage,
    combine_whole: Stage,
    /// Replaces `many` on the matrix units.
    units: Option<Units>,
    heads: u32,
    kv_heads: u32,
    /// Heads or positions that one workgroup of attention_tiles.wgsl takes.
    per_group: u32,
    window: u32,
    slots: u32,
}

/// Attention on the matrix units. See attention_tiles.wgsl and attention_units.wgsl.
struct Units {
    cache: Stage,
    queries: Stage,
    /// All in one pass, with the tokens per workgroup, on GPUs that can. Replaces `passes`.
    wide: Option<(Stage, u32)>,
    /// Score, weigh and mix, for the heads from every `HEAD_STEP`-th on.
    passes: Vec<[Stage; 3]>,
    /// Tiles of 16 tokens per workgroup of the first pass.
    score_tiles: u32,
    /// Workgroups that share the values of a head in the last pass.
    mix_shares: u32,
}

/// Bytes of attention weights per head for `t` tokens that see `seen` positions.
fn weight_bytes(t: u32, seen: u32) -> u64 {
    t.next_multiple_of(16) as u64 * position_pairs(seen) as u64 * 64
}

/// Pairs of position tiles that cover `seen` positions, wherever the first one starts.
fn position_pairs(seen: u32) -> u32 {
    (seen + 16).div_ceil(32)
}

impl Scan {
    fn steps(&self, t: u32, reach: u32, exact: bool, mut run: impl FnMut(&Stage, [u32; 3])) {
        let many = t > TILE && !exact;
        if let Some(u) = &self.units
            && many
            && (u.wide.is_some() || reach <= TILED_CONTEXT as u32)
        {
            let seen = reach.min(self.window.saturating_add(MAX_BATCH as u32 + 16));
            run(&u.cache, [seen.div_ceil(self.per_group), self.kv_heads, 1]);
            run(&u.queries, [t, self.heads.div_ceil(self.per_group), 1]);
            if let Some((stage, tokens)) = &u.wide {
                run(stage, [t.div_ceil(*tokens), self.heads, 1]);
                run(&self.combine_whole, [t, self.heads, 1]);
                return;
            }
            let fit = (WEIGHTS_AT_ONCE / weight_bytes(t, seen)) as u32;
            let n = (fit / HEAD_STEP * HEAD_STEP).max(LEAST_HEADS);
            for first in (0..self.heads).step_by(n as usize) {
                let n = n.min(self.heads - first);
                let [score, weigh, mix] = &u.passes[(first / HEAD_STEP) as usize];
                run(score, [t.div_ceil(u.score_tiles * 16), n, position_pairs(seen)]);
                run(weigh, [t.div_ceil(16), n, 1]);
                run(mix, [t.div_ceil(MIX_TILES * 16), n, u.mix_shares]);
            }
            return run(&self.combine_whole, [t, self.heads, 1]);
        }
        let (scan, combine, n) = if many {
            (&self.many, &self.combine_whole, 1)
        } else {
            let n = parts(reach, self.window, self.slots, self.heads);
            (if t == 1 { &self.one } else { &self.few }, &self.combine_split, n)
        };
        run(scan, [t.div_ceil(TILE), self.heads, n]);
        run(combine, [t, self.heads, 1]);
    }
}

/// The most stretches a split scan has.
const MAX_PARTS: u32 = 32;

/// Positions in the shortest stretch. Few heads leave most of the GPU idle, so they are split
/// further: one token of Gemma 3 1B, which has 4, then takes less than half the time.
fn least_stretch(heads: u32) -> u32 {
    if heads <= 8 { 64 } else { 256 }
}

/// How many stretches cover what a token may look at. `reach` is an upper bound for the length
/// of the context. Has to agree with `stretch` and `origin` in attention.wgsl.
fn parts(reach: u32, window: u32, slots: u32, heads: u32) -> u32 {
    let stretch = (slots.div_ceil(2048) * 64).max(least_stretch(heads));
    let n = if reach <= window { reach.div_ceil(stretch) } else { (window + TILE).div_ceil(stretch) + 1 };
    n.clamp(1, MAX_PARTS)
}

impl Op {
    /// `reach` is an upper bound for the context length, this batch included. With `exact` the
    /// result has the same bits as with one token at a time, whatever `t` is.
    fn record(&self, pass: &mut wgpu::ComputePass, t: u32, reach: u32, exact: bool) {
        self.steps(t, reach, exact, |stage, size| stage.dispatch(pass, size));
    }

    /// Every dispatch of the op with its size in workgroups.
    fn steps(&self, t: u32, reach: u32, exact: bool, mut run: impl FnMut(&Stage, [u32; 3])) {
        if let Some(scan) = &self.scan {
            return scan.steps(t, reach, exact, run);
        }
        // Shapes for up to `TILE` tokens agree to the bit, and take more in several workgroups.
        let like = if exact { t.min(TILE) } else { t };
        let v = self.shapes.iter().find(|v| like <= v.max_batch).expect("the last shape takes any batch");
        let (x, y) = match self.dims {
            Dims::Groups(g) => (g.div_ceil(v.shared), t.div_ceil(v.tile)),
            Dims::Across(g) => (t.div_ceil(v.tile), g),
            Dims::TokensBy(n) => (t, n),
            Dims::ByTokens(n) => (n, t),
            Dims::Fixed(n) => (n, 1),
            Dims::Reach(n) => (reach.div_ceil(n), 1),
        };
        if let Some((stage, n)) = &v.before {
            run(stage, [t, *n, 1]);
        }
        run(&v.stage, [x, y, 1]);
    }
}

impl Stage {
    fn dispatch(&self, pass: &mut wgpu::ComputePass, [x, y, z]: [u32; 3]) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(x, y, z);
    }

    /// Take the size from entry `i` of a buffer.
    fn dispatch_sized(&self, pass: &mut wgpu::ComputePass, sizes: &Buf, i: usize) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups_indirect(sizes.raw(), i as u64 * 12);
    }
}

/// Buffers shared by all layers.
struct Scratch {
    state: Buf,
    /// Residual stream.
    h: Buf,
    /// Raw output of the latest matrix product.
    y: Buf,
    /// Quantised input of the next matrix product, and its block scales.
    xq: Buf,
    xs: Buf,
    /// The same input regrouped for the matrix units: as half-float tiles, or by lanes with the scales
    /// in a buffer of their own.
    tiles: Buf,
    tile_scales: Buf,
    q: Buf,
    logits: Buf,
    best: Buf,
    /// Bitmask of tokens subject to the repetition penalty.
    seen: Buf,
    no_seen: Buf,
    /// How to draw a token.
    choice: Buf,
    out: Buf,
    steps: Buf,
    /// The token at every position of the context.
    history: Buf,
    /// Best match of the copy search, the sizes of the drafter's dispatches when it runs, and
    /// the sizes for this step.
    found: Buf,
    plan: Buf,
    sizes: Buf,
    cand: Buf,
    /// Partial sums of split attention scans.
    parts: Buf,
    /// Queries, keys and values as half-float tiles, for the matrix units.
    query_tiles: Buf,
    key_tiles: Buf,
    value_tiles: Buf,
    /// Attention weights of a few heads, and the highest score of each token and tile.
    weights: Buf,
    peaks: Buf,
    rope: Buf,
}

#[derive(Clone)]
struct LayerWeights {
    kind: LayerKind,
    /// Conv: in_proj. Attention: [q | k | v | gate].
    input: Stack,
    output: Stack,
    gate_up: Stack,
    down: Stack,
    attn_norm: Buf,
    post_attn: Option<Buf>,
    ffn_norm: Buf,
    post_ffn: Option<Buf>,
    /// Conv kernel as [tap][width], or the q and k norms if the model has any.
    extra: Option<Buf>,
}

struct DraftLayer {
    qkv: Matrix,
    output: Matrix,
    gate_up: Matrix,
    down: Matrix,
    attn_norm: Buf,
    ffn_norm: Buf,
    qk_norm: Buf,
    mix: LayerMix,
}

/// What a layer of the drafter has for [`Mixing`].
enum LayerMix {
    /// For each half of the layer the matrix that predicts the kernels, and what is added to them.
    Convolutions { attn: Matrix, attn_base: Buf, ffn: Matrix, ffn_base: Buf },
    Bridge { read: Matrix, write: Matrix },
}

/// What all layers share for it, and scratch.
enum Mix {
    /// The selector with its tables, then float layer input, conv weights and selector gate.
    Convolutions { gate: Matrix, pred: Buf, succ: Buf, xf: Buf, dynamic: Buf, sel_gate: Buf },
    /// See bridge.wgsl and chain.wgsl.
    Bridge { message: Matrix, bias: Buf, tokens: Buf, words: Buf, ones: Buf, kept: Buf },
}

struct DraftWeights {
    cfg: DraftConfig,
    layers: Vec<DraftLayer>,
    fc: Matrix,
    fc_norm: Buf,
    out_norm: Buf,
    mix: Mix,
    /// Extra scratch: captured features and pair scores.
    feat_q: Buf,
    feat_s: Buf,
    score: Buf,
}

/// Keys and values of one attention layer.
struct Cache {
    k: Buf,
    v: Buf,
    slots: usize,
}

#[derive(Default)]
struct Graph {
    /// Target layers, embeddings included.
    target: Vec<Op>,
    /// How much of `target` a prompt batch needs when nothing is predicted from it: up to the last
    /// write to a cache.
    lasting: usize,
    /// Where the later sections start in `target`, and the op that prepares their input again
    /// from the residual.
    sections: Vec<(usize, Op)>,
    /// Indices in `target` before which a layer input is captured for the drafter.
    captures: Vec<(usize, Op)>,
    /// Final norm, head and acceptance for one output row, and for a whole drafted block.
    head_one: Vec<Op>,
    head_block: Vec<Op>,
    /// The same for every token of the batch.
    head_all: Vec<Op>,
    accept_one: Vec<Op>,
    accept_block: Vec<Op>,
    /// For `LONG_COPY` tokens: the last part of the search, then accepting greedily or by choice.
    long: Option<[Vec<Op>; 3]>,
    /// The same, but they draw a token at random.
    choose_one: Vec<Op>,
    choose_block: Vec<Op>,
    sample_topk: Vec<Op>,
    inject: Vec<Op>,
    draft: Vec<Op>,
    /// Look for a draft to copy, then size the drafter's dispatches.
    copy: Vec<Op>,
    /// A visiting layer with each of the `guests` caches.
    visits: Vec<Vec<Op>>,
}

pub struct GpuModel {
    pub gpu: Arc<Gpu>,
    pub cfg: ModelConfig,
    kv: KvPrecision,
    /// The first layer in `layers`. Those before it run on the processor, see split.rs, and so do
    /// the embeddings then.
    first: usize,
    visits: Option<visit::Visits>,
    /// Caches for visiting layers: for all of the text, and for the sliding window.
    guests: Vec<Result<Cache, Buf>>,
    embed: Option<Matrix>,
    /// Factors that bring every embedding to a root mean square of 1, for models that want it.
    embed_norms: Option<Buf>,
    head: Matrix,
    out_norm: Buf,
    layers: Vec<LayerWeights>,
    /// For a looped model: the sums of its blocks, and what its averages need.
    looped: Option<[Buf; 3]>,
    draft: Option<DraftWeights>,
    s: Scratch,
    /// One per target layer: attention keys/values (`Err` holds a conv ring).
    caches: Vec<Result<Cache, Buf>>,
    draft_caches: Vec<Cache>,
    capacity: usize,
    /// The most tokens the cache can hold when the next step has run; see `reserve`.
    reach: usize,
    graph: Graph,
    checkpoint: Vec<(Buf, Buf)>,
    /// The rolling state shortly before the end of the prompt, for the copy on disk.
    early: Vec<Buf>,
    ts: Option<Profiler>,
    /// Copy drafts from earlier text where possible, instead of running the drafter.
    pub copying: bool,
    /// Whether `Decode` and `Speculate` draw tokens at random. See `set_choice`.
    choosing: bool,
    /// What `plan` holds.
    planned: std::sync::Mutex<Vec<[u32; 3]>>,
    /// Tokens of a skimmed prompt that the layers of each section never saw.
    skipped: [u32; 4],
}

/// Which parts of a step to record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// Process `n` prompt tokens. `sample` also produces a prediction for the last one.
    Prompt { n: usize, sample: bool },
    /// Only one section of the layers. See skim.rs.
    Section { index: usize, n: usize, sample: bool },
    /// One plain decode step.
    Decode,
    /// Draft a block, verify it with the target and commit what matches.
    Speculate,
    /// The same with a copied draft of twice the length, for models without a drafter.
    SpeculateLong,
    /// Only the drafting part of `Speculate`, for profiling.
    Draft,
    /// Draft and verify, but leave acceptance to the CPU (used when sampling).
    SpeculateSample,
    /// One decode step whose candidates are read by the CPU.
    DecodeSample,
    /// Predict what follows each of `n` tokens, up to a drafted block, for the CPU to compare.
    Verify { n: usize },
}

impl GpuModel {
    pub fn load(
        gpu: Arc<Gpu>,
        g: &Gguf,
        draft: Option<&Gguf>,
        kv: KvPrecision,
        mut progress: impl FnMut(f32),
    ) -> Result<Self> {
        let first = Self::split(&gpu, g, draft)?;
        // The split is an estimate, and other programs use the card too. So be ready to take less.
        let mut more = 0;
        loop {
            let made = gpu.fitting(|| Self::load_unchecked(gpu.clone(), g, draft, kv, first + more, &mut progress));
            match made.and_then(|m| m) {
                Err(_) if first > 0 && more < 4 => more += 2,
                made => return made,
            }
            gpu.wait()?;
        }
    }

    /// How many of the first layers have to run on the processor, because not all fit on the card.
    /// `KVLM_GPU_LAYERS` sets how many run on the card.
    fn split(gpu: &Arc<Gpu>, g: &Gguf, draft: Option<&Gguf>) -> Result<usize> {
        let cfg = ModelConfig::from_gguf(g)?;
        let n = cfg.layers.len();
        if let Some(wanted) = std::env::var("KVLM_GPU_LAYERS").ok().and_then(|n| n.parse::<usize>().ok()) {
            return Ok(if wanted < n && cpu::layers::supported(g, &cfg) { n - wanted.max(1) } else { 0 });
        }
        let size = |g: &Gguf, part: &str| -> u64 {
            let part = g.tensors.iter().filter(|(name, _)| name.starts_with(part));
            part.map(|(_, t)| (t.rows * t.dtype.row_bytes(t.cols)) as u64).sum()
        };
        let drafter = draft.map_or(0, |d| size(d, ""));
        let all = size(g, "") + drafter;
        // Asking takes a moment, and small models always fit.
        if all < 2 << 30 || all < gpu.free_memory()? || !cpu::layers::supported(g, &cfg) {
            return Ok(0);
        }
        // Everything that is not a layer: scratch as in `load_unchecked`, caches, and room for the
        // caches to grow.
        let (b, h) = (MAX_BATCH as u64, cfg.hidden as u64);
        let y = (cfg.attn.heads.max(cfg.attn.kv_heads) * cfg.attn.head_dim * 3).max(cfg.ffn * 2) as u64;
        let scratch = b * (h * 8 + y * 4 + cfg.ffn as u64 * 3 + h * 5 * 2 + 20_000) + cfg.vocab as u64 * 16 * 5;
        let long = VISIT_TOKENS as u64 * h * 4;
        let fixed = size(g, cfg.head) + drafter + scratch + long + SPARE + (192 << 20);
        // On the card a layer takes a little more than in the file.
        let layer = (size(g, "blk.0.") * 105 / 100).max(1);
        // The buffers for visiting layers, if there is no way to keep them off the card.
        let visitors = if gpu.lanes && Upload::new(gpu, 1 << 20).on_card { 2 * layer } else { 0 };
        let free = gpu.free_memory()?;
        let fit = (free.saturating_sub(fixed + visitors) / layer) as usize;
        ensure!(fit > 0, "this model leaves no room for a single layer on the {}", gpu.info.name);
        Ok(n - fit.min(n))
    }

    pub(super) fn load_unchecked(
        gpu: Arc<Gpu>,
        g: &Gguf,
        draft: Option<&Gguf>,
        kv: KvPrecision,
        first: usize,
        mut progress: impl FnMut(f32),
    ) -> Result<Self> {
        let cfg = ModelConfig::from_gguf(g)?;
        ensure!(
            cfg.conv_kernel <= 16 && (cfg.conv_kernel == 0 || cfg.hidden == 2048),
            "KVLM's convolution kernel is built for a width of 2048 and up to 16 taps"
        );
        let w = MemKind::Weights;
        let one = |n: String| weights::floats(&gpu, w, g, &[n]);
        let total = (cfg.layers.len() + 1 + if draft.is_some() { 6 } else { 0 }) as f32;

        let table = |name: &str| weights::stack(&gpu, w, g, &[name.into()])?.single();
        let embed = (first == 0).then(|| table("token_embd.weight")).transpose()?;
        let head = match cfg.head {
            "token_embd.weight" if embed.is_some() => embed.clone().unwrap(),
            own => table(own)?,
        };
        let d = cfg.attn.head_dim;
        let paired = |tensor: usize, r: usize| if tensor < 2 { cfg.paired_row(r) } else { r };
        progress(1.0 / total);
        let mut layers = Vec::new();
        for (il, &kind) in cfg.layers.iter().enumerate().skip(first) {
            // Another pass through a layer that is there already.
            if let Some(known) = cfg.looped.and_then(|_| (first..il).find(|&i| cfg.stored(i) == cfg.stored(il))) {
                layers.push(LayerWeights::clone(&layers[known - first]));
                continue;
            }
            let il = cfg.stored(il);
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            let (input, output, extra) = if kind == LayerKind::Conv {
                // [width][tap] -> [tap][width], so one vec4 covers four channels.
                let src = g.tensor_f32(&n("shortconv.conv"))?;
                let k = cfg.conv_kernel;
                let t: Vec<f32> = (0..src.len()).map(|i| src[(i % cfg.hidden) * k + i / cfg.hidden]).collect();
                (
                    weights::stack(&gpu, w, g, &[n("shortconv.in_proj")])?,
                    weights::stack(&gpu, w, g, &[n("shortconv.out_proj")])?,
                    Some(gpu.upload(w, "conv kernel", bytemuck::cast_slice(&t))),
                )
            } else {
                let mut input = vec![n("attn_q"), n("attn_k"), n("attn_v")];
                input.extend((cfg.gate != Gate::None).then(|| n("attn_gate")));
                let norms = [n("attn_q_norm"), n("attn_k_norm")];
                (
                    weights::stack_ordered(&gpu, w, g, &input, paired)?,
                    weights::stack(&gpu, w, g, &[n("attn_output")])?,
                    cfg.qk_norm.then(|| weights::floats(&gpu, w, g, &norms)).transpose()?,
                )
            };
            layers.push(LayerWeights {
                kind,
                input,
                output,
                gate_up: weights::stack(&gpu, w, g, &[n("ffn_gate"), n("ffn_up")])?,
                down: weights::stack(&gpu, w, g, &[n("ffn_down")])?,
                attn_norm: one(n("attn_norm"))?,
                post_attn: cfg.post_norm.then(|| one(n("post_attention_norm"))).transpose()?,
                ffn_norm: one(n("ffn_norm"))?,
                post_ffn: cfg.post_norm.then(|| one(n("post_ffw_norm"))).transpose()?,
                extra,
            });
            progress((il + 2) as f32 / total);
        }

        let draft = match draft {
            Some(d) => Some(DraftWeights::load(&gpu, d, &cfg)?),
            None => None,
        };
        progress(1.0);

        let (b, h) = (MAX_BATCH as u64, cfg.hidden as u64);
        let widest = layers.iter().flat_map(|l: &LayerWeights| [&l.input, &l.output, &l.gate_up, &l.down]);
        let y_width = widest.map(|s| s.rows).max().unwrap_or(0).max(cfg.hidden as u32 * 3) as u64;
        let q_width = (cfg.attn.heads * d) as u64;
        let x_blocks = cfg.ffn.max(cfg.hidden).max(q_width as usize).div_ceil(32).next_multiple_of(64) as u64;
        let most_blocks = x_blocks.max(draft.as_ref().map_or(0, |d| d.fc.blocks as u64));
        // Enough to work without the drafter too, which `drop_draft` may take away.
        let rows = draft.as_ref().map_or(LONG_COPY, |d| d.cfg.block.max(LONG_COPY)) as u64;
        // Batched products round the row count up to a whole tile.
        let rows = rows.next_multiple_of(TILE as u64);
        let vocab = head.groups as u64 * 32;
        let most_heads = cfg.attn.heads.max(draft.as_ref().map_or(0, |d| d.cfg.attn.heads)) as u64;
        let sc = |label: &str, bytes: u64| gpu.storage(MemKind::Scratch, label, bytes);
        let mut rope = Vec::with_capacity(3 * 1280 * 128);
        rope_table(&mut rope, &cfg.rope);
        rope_table(&mut rope, &cfg.rope_sliding);
        rope_table(&mut rope, &rope_freqs(draft.as_ref().map_or(1e6, |d| d.cfg.rope_base), 128, None));
        let s = Scratch {
            state: sc("state", 32 + 512 * 4),
            h: sc("residual", b * h * 4),
            y: sc("product", b * y_width * 4),
            xq: sc("activations", b * x_blocks * 32),
            xs: sc("activation scales", b * x_blocks * 4),
            tiles: sc(
                "activation tiles",
                b * most_blocks * if gpu.lanes { 32 } else if gpu.matrix_units { 64 } else { 0 },
            ),
            tile_scales: sc("tile scales", if gpu.lanes { b * most_blocks * 8 } else { 0 }),
            q: sc("queries", b * q_width.max(h) * 4),
            logits: sc("logits", rows * vocab * 4),
            best: sc("group maxima", rows * vocab / 32 * 8),
            seen: sc("penalty mask", vocab / 8),
            no_seen: sc("empty mask", vocab / 8),
            choice: sc("sampling settings", 16),
            out: sc("output", OUT_RING as u64 * 4),
            steps: sc("step sizes", OUT_RING as u64 * 4),
            history: sc("tokens", (CONTEXT_LIMIT as u64 + 512) * 4),
            found: sc("copy search", 16),
            plan: sc("drafter plan", MAX_DRAFT_STEPS as u64 * 12),
            sizes: sc("drafter sizes", MAX_DRAFT_STEPS as u64 * 12),
            cand: sc("candidates", rows * TOP_K as u64 * 8),
            parts: sc("attention parts", (MAX_PARTS * 72 * 16) as u64 * rows * most_heads),
            query_tiles: sc("query tiles", if gpu.matrix_units { b * q_width * 2 } else { 0 }),
            key_tiles: sc("key tiles", 0),
            value_tiles: sc("value tiles", 0),
            weights: sc("attention weights", 0),
            peaks: sc("attention peaks", 0),
            rope: gpu.upload(MemKind::Scratch, "rotary table", bytemuck::cast_slice(&rope)),
        };
        // `KVLM_VISITS=0` leaves long prompts to the processor, to compare.
        let visits = (first > 0 && std::env::var("KVLM_VISITS").as_deref() != Ok("0") && Self::takes_visitors(&gpu, &layers)).then(|| Self::prepare_visits(&gpu, &cfg, &layers[0]));
        let normed = cfg.embed_norm && first == 0;
        let norms = || weights::row_scales(&gpu, w, g, "token_embd.weight", cfg.norm_eps);
        let looped = match &cfg.looped {
            Some(l) => Some([
                gpu.storage(MemKind::Scratch, "loop sums", (l.blocks * 2 * MAX_BATCH * cfg.hidden * 4) as u64),
                weights::floats(&gpu, w, g, &["loop_query.weight".into()])?,
                weights::floats(&gpu, w, g, &["loop_bias.weight".into()])?,
            ]),
            None => None,
        };
        let mut m = Self {
            looped,
            first,
            visits,
            guests: vec![],
            embed_norms: normed.then(norms).transpose()?,
            out_norm: weights::floats(&gpu, w, g, &["output_norm.weight".into()])?,
            gpu,
            cfg,
            kv,
            embed,
            head,
            layers,
            draft,
            s,
            caches: vec![],
            draft_caches: vec![],
            capacity: 0,
            reach: 0,
            graph: Graph::default(),
            checkpoint: vec![],
            early: vec![],
            ts: None,
            copying: true,
            choosing: false,
            planned: Default::default(),
            skipped: [0; 4],
        };
        m.reserve(2048)?;
        Ok(m)
    }

    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }
    /// Tokens per drafted block, anchor included.
    pub fn block(&self) -> usize {
        self.draft.as_ref().map_or(COPY_BLOCK, |d| d.cfg.block)
    }
    /// The most tokens that one round of decoding can add.
    pub fn longest_block(&self) -> usize {
        if self.has_draft() { self.block() } else { LONG_COPY }
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn kv_precision(&self) -> KvPrecision {
        self.kv
    }

    /// The most positions the cache can grow to.
    pub fn context_limit(&self) -> usize {
        self.cfg.max_context.min(CONTEXT_LIMIT)
    }

    /// Free the drafter's memory. Forgets the caches, like [`Self::set_kv_precision`].
    pub fn drop_draft(&mut self, kv: KvPrecision) -> Result<()> {
        self.draft = None;
        self.set_kv_precision(kv)
    }

    /// Use another cache format from now on. Forgets everything cached.
    pub fn set_kv_precision(&mut self, kv: KvPrecision) -> Result<()> {
        self.graph = Graph::default();
        self.caches.clear();
        self.guests.clear();
        self.draft_caches.clear();
        self.checkpoint.clear();
        self.early.clear();
        self.capacity = 0;
        self.kv = kv;
        // Only now is the memory really free.
        self.gpu.wait()?;
        self.reserve(2048)
    }

    /// Make room for `tokens` positions, and keep the cached content. Without enough memory this
    /// fails and the model works on as before.
    /// Steps recorded after this may not go past `tokens`.
    pub fn reserve(&mut self, tokens: usize) -> Result<()> {
        if tokens <= self.capacity {
            self.reach = tokens;
            return Ok(());
        }
        let limit = self.context_limit();
        ensure!(tokens <= limit, "the context is full: {tokens} tokens, the model supports {limit}");
        let cap = if tokens <= 2 * GROWTH { tokens.next_power_of_two().max(2048) } else { tokens.next_multiple_of(GROWTH) };
        let cap = cap.min(limit);
        // The graph holds on to the old caches.
        self.graph = Graph::default();
        let grown = self.grow(cap);
        if grown.is_ok() {
            self.capacity = cap;
            self.reach = tokens;
        }
        // Without a first cache there is nothing to go back to.
        if self.capacity > 0 {
            self.build();
        }
        grown
    }

    /// Replace the caches by larger ones, one after the other, so that at most one exists twice.
    fn grow(&mut self, cap: usize) -> Result<()> {
        // Room for a rejected draft past the last committed token.
        let slots = cap + 64;
        let gpu = self.gpu.clone();
        let d = self.cfg.attn.head_dim;
        let [k_words, v_words] = self.kv.words(d);
        let make = |kv_heads: usize, slots: usize| {
            gpu.fitting(|| Cache {
                k: gpu.storage(MemKind::KvCache, "keys", (slots * kv_heads * k_words * 4) as u64),
                v: gpu.storage(MemKind::KvCache, "values", (slots * kv_heads * v_words * 4) as u64),
                slots,
            })
        };
        let replace = |old: &mut Cache, kv_heads| -> Result<()> {
            let new = make(kv_heads, slots)?;
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(old.k.raw(), 0, new.k.raw(), 0, old.k.size());
            enc.copy_buffer_to_buffer(old.v.raw(), 0, new.v.raw(), 0, old.v.size());
            gpu.queue.submit([enc.finish()]);
            *old = new;
            // Frees the old one.
            gpu.wait()
        };
        let kvh = self.cfg.attn.kv_heads;
        // The window plus one full batch.
        let sliding_slots = self.cfg.sliding_window + MAX_BATCH;
        // Ask for all of it first, so that a failure changes nothing.
        let size = |slots: usize, kv_heads: usize| (slots * kv_heads * (k_words + v_words) * 4) as u64;
        let caches = self.caches.iter().chain(&self.guests).filter_map(|c| c.as_ref().ok()).chain(&self.draft_caches);
        let old: u64 = caches.map(|c| c.k.size() + c.v.size()).sum::<u64>() + 2 * self.s.key_tiles.size();
        let new = |kind: LayerKind| match kind {
            LayerKind::Full => size(slots, kvh),
            LayerKind::Sliding => size(sliding_slots, kvh),
            LayerKind::Conv => 0,
        };
        let mut need = self.layers.iter().map(|l| new(l.kind)).sum::<u64>() + size(slots, kvh) + SPARE;
        let guests = self.visits.is_some();
        need += if guests { size(slots, kvh) + size(sliding_slots, kvh) } else { 0 };
        need += self.draft.as_ref().map_or(0, |d| d.cfg.layers as u64 * size(d.slots(slots), d.cfg.attn.kv_heads));
        need += if gpu.wide_matrices { (cap.max(sliding_slots) * kvh * d * 4) as u64 } else { 0 };
        gpu.fitting(|| {
            const PART: u64 = 256 << 20;
            let more = need.saturating_sub(old);
            let part = |at| gpu.storage(MemKind::Scratch, "test", PART.min(more - at));
            (0..more).step_by(PART as usize).map(part).collect::<Vec<_>>()
        })?;
        gpu.wait()?;
        let conv = || {
            gpu.storage(MemKind::ConvState, "conv ring", (CONV_SLOTS * self.cfg.hidden * 4) as u64)
        };
        if self.caches.is_empty() {
            let new = self.layers.iter().map(|l| {
                Ok(match l.kind {
                    LayerKind::Full => Ok(make(kvh, slots)?),
                    LayerKind::Sliding => Ok(make(kvh, sliding_slots)?),
                    LayerKind::Conv => Err(gpu.fitting(conv)?),
                })
            });
            self.caches = new.collect::<Result<_>>()?;
            if guests {
                self.guests = vec![Ok(make(kvh, slots)?), Ok(make(kvh, sliding_slots)?)];
            }
            if let Some(d) = &self.draft {
                self.draft_caches =
                    (0..d.cfg.layers).map(|_| make(d.cfg.attn.kv_heads, d.slots(slots))).collect::<Result<_>>()?;
            }
        }
        if gpu.matrix_units {
            // Scores are computed for pairs of tiles, which read past the last position.
            let longest = cap.max(sliding_slots);
            let longest = if gpu.wide_matrices { longest } else { longest.min(TILED_CONTEXT) };
            let tiled = longest + 16 + SPAN;
            let bytes = (tiled * kvh * d * 2) as u64;
            if bytes > self.s.key_tiles.size() {
                // The old ones go first, as nothing in them is needed any more.
                for bytes in [16, bytes] {
                    gpu.wait()?;
                    [self.s.key_tiles, self.s.value_tiles] = gpu.fitting(|| {
                        ["key tiles", "value tiles"].map(|name| gpu.storage(MemKind::Scratch, name, bytes))
                    })?;
                }
            }
            if !gpu.wide_matrices {
                let least = weight_bytes(MAX_BATCH as u32, tiled as u32) * LEAST_HEADS as u64;
                let bytes = least.max(WEIGHTS_AT_ONCE);
                [self.s.weights, self.s.peaks] = gpu.fitting(|| {
                    [("attention weights", bytes), ("attention peaks", bytes / 8)]
                        .map(|(name, bytes)| gpu.storage(MemKind::Scratch, name, bytes))
                })?;
            }
        }
        for (l, c) in self.layers.iter().zip(&mut self.caches) {
            if let (LayerKind::Full, Ok(c)) = (l.kind, c)
                && c.slots < slots
            {
                replace(c, kvh)?;
            }
        }
        if let Some(Ok(c)) = self.guests.first_mut()
            && c.slots < slots
        {
            replace(c, kvh)?;
        }
        if let Some(d) = &self.draft {
            for c in self.draft_caches.iter_mut().filter(|c| c.slots < d.slots(slots)) {
                replace(c, d.cfg.attn.kv_heads)?;
            }
        }
        Ok(())
    }

    // ---- graph construction -------------------------------------------------------------

    fn stage(&self, kernel: Kernel, defs: &[(&str, u32)], params: &[u32], bufs: &[(u32, &Buf)]) -> Stage {
        let pipeline = self.gpu.pipeline(kernel, defs);
        let uniform = self.gpu.uniform(params);
        let mut entries: Vec<_> = bufs
            .iter()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: *i, resource: b.raw().as_entire_binding() })
            .collect();
        if !params.is_empty() {
            entries.push(wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() });
        }
        let bind = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Stage { pipeline, bind }
    }

    /// The products with all parts of a stack: one op for each, writing next to each other.
    fn products(&self, label: &'static str, s: &Stack, x: (&Buf, &Buf), x_stride: u32) -> Vec<Op> {
        let op = |(m, start): &(Matrix, u32)| {
            self.product(label, m, 0..m.groups, x, x_stride, (&self.s.y, s.rows, *start), None)
        };
        s.parts.iter().map(op).collect()
    }

    /// The product with some row groups of one matrix, whose rows are written without gaps.
    #[allow(clippy::too_many_arguments)]
    fn matmul(
        &self,
        label: &'static str,
        m: &Matrix,
        groups: std::ops::Range<u32>,
        x: (&Buf, &Buf),
        x_stride: u32,
        y: &Buf,
        head: Option<&Buf>,
    ) -> Op {
        let n = groups.len() as u32;
        self.product(label, m, groups, x, x_stride, (y, n * 32, 0), head)
    }

    /// A matrix product. `groups` selects a range of row groups, `y` is the output with the
    /// width and the place of a row, and `head` adds best-logit tracking.
    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        label: &'static str,
        m: &Matrix,
        groups: std::ops::Range<u32>,
        x: (&Buf, &Buf),
        x_stride: u32,
        (y, y_stride, y_offset): (&Buf, u32, u32),
        head: Option<&Buf>,
    ) -> Op {
        let n = groups.len() as u32;
        let params = [m.blocks, y_offset, x_stride, y_stride, groups.start, 0, 0, 0];
        let layout = m.layout.defs();
        let weights = m.buffers();
        let mut bufs = [&weights[..], &[(3, x.0), (4, x.1), (5, y)]].concat();
        // The very end of the model may shape the output. The scores for pairs of tokens in a
        // drafter are made for its bare output.
        let shaped = label == "head" && (self.cfg.logit_scale != 1.0 || self.cfg.logit_cap > 0.0);
        let cap = if self.cfg.logit_cap > 0.0 { self.cfg.logit_cap } else { 1e6 };
        let shaping = [("SHAPED", shaped as u32), ("LOGIT_SCALE_F", self.cfg.logit_scale.to_bits()), ("LOGIT_CAP_F", cap.to_bits())];
        let layout: Vec<_> = layout.into_iter().chain(shaping.into_iter().filter(|_| shaped)).collect();
        if let Some(seen) = head {
            bufs.extend([(7, &self.s.state), (8, seen), (9, &self.s.best)]);
        }
        let make = |max_batch, tile, shared, parts| {
            let shape = [("TT", tile), ("GROUPS", shared), ("PARTS", parts), ("HEAD", head.is_some() as u32)];
            let defs = [&shape[..], &layout].concat();
            Shape { max_batch, tile, shared, stage: self.stage(Kernel::MatMul, &defs, &params, &bufs), before: None }
        };
        if m.layout.laned {
            let blocks = ("BLOCKS", m.blocks);
            // As below, small matrices are split to fill the GPU, and up to TILE tokens alike.
            let small = n < 128 && head.is_none();
            let parts = if small { 8 } else { 1 };
            // With many tokens there is enough to do. Six bits take two products, which gain more.
            let parts_many = if small && (n < 64 || m.layout.bits == 6) { 4 } else { 1 };
            let make = |max_batch: u32, tiles: u32, parts: u32| {
                let packed = max_batch > TILE;
                let shape = [
                    ("TT", tiles),
                    ("PARTS", parts),
                    ("PACKED", packed as u32),
                    ("ONE", (max_batch == 1) as u32),
                    ("HEAD", head.is_some() as u32),
                    blocks,
                ];
                let mut bufs = bufs.clone();
                let before = packed.then(|| {
                    let regrouped = [(3, &self.s.tiles), (4, &self.s.tile_scales)];
                    bufs.retain(|b| b.0 != 3 && b.0 != 4);
                    bufs.extend(regrouped);
                    let from = [&[(1, x.0), (2, x.1)][..], &regrouped].concat();
                    (self.stage(Kernel::Retile, &[blocks], &[x_stride, 0, 0, 0], &from), m.blocks.div_ceil(64))
                });
                let stage = self.stage(Kernel::MatMulLanes, &[&shape[..], &layout].concat(), &params, &bufs);
                Shape { max_batch, tile: tiles * 8, shared: 1, stage, before }
            };
            let mut shapes = vec![make(1, 1, parts), make(8, 1, parts), make(TILE, 2, parts)];
            if head.is_none() {
                // Short questions: one workgroup takes all tokens, so the work has to be split by
                // columns to fill the GPU. A quarter faster on an RTX 4070.
                let parts_short = if n < 128 { 4 } else { 2 };
                shapes.extend([make(32, 4, parts_short), make(64, 8, parts_short), make(u32::MAX, 8, parts_many)]);
            }
            return Op { label, dims: Dims::Across(n), shapes, scan: None };
        }
        // Matrices with few rows need their columns split further to fill the GPU.
        let parts = if n >= 256 { 2 } else { 8 };
        // The first two shapes share `parts`, because it fixes the summation order and with it
        // the exact bits of the result: speculative and plain decoding must agree.
        let mut shapes = vec![make(1, 1, 1, parts), make(TILE, TILE, if n >= 256 { 4 } else { 2 }, parts)];
        if self.gpu.matrix_units && head.is_none() {
            shapes.extend([(64, 4), (u32::MAX, 8)].map(|(max_batch, tiles)| {
                let blocks = ("BLOCKS", m.blocks);
                let before = [(1, x.0), (2, x.1), (3, &self.s.tiles)];
                let bufs = [&weights[..], &[(3, &self.s.tiles), (5, y)]].concat();
                let defs = [&[("TILES", tiles), ("PARTS", 2), blocks][..], &layout].concat();
                Shape {
                    max_batch,
                    tile: tiles * 16,
                    shared: 1,
                    before: Some((
                        self.stage(Kernel::Tiles, &[blocks], &[x_stride, 0, 0, 0], &before),
                        m.blocks.div_ceil(64),
                    )),
                    stage: self.stage(Kernel::MatMulUnits, &defs, &params, &bufs),
                }
            }));
        } else {
            shapes.push(make(u32::MAX, TILE, 4, 2));
        }
        Op { label, dims: Dims::Groups(n), shapes, scan: None }
    }

    fn norm(&self, y: Option<(u32, Option<&Buf>)>, h: &Buf, pre: &Buf, xf: Option<&Buf>, eps: f32) -> Op {
        let s = &self.s;
        let post = y.and_then(|y| y.1);
        let defs = [
            ("ADD", y.is_some() as u32),
            ("POST", post.is_some() as u32),
            ("OUTF", xf.is_some() as u32),
            ("LAST", 0),
            ("CHUNKS", self.cfg.hidden.div_ceil(2048) as u32),
            ("EPS_F", eps.to_bits()),
            ("POST_EPS_F", self.cfg.post_norm_eps.to_bits()),
        ];
        let mut bufs = vec![(1, h), (2, &s.xq), (3, &s.xs), (4, pre)];
        if y.is_some() {
            bufs.push((5, &s.y));
        }
        bufs.extend(post.map(|b| (6, b)));
        bufs.extend(xf.map(|b| (7, b)));
        let params = [self.cfg.hidden as u32, y.map_or(0, |y| y.0), self.x_stride(), 0];
        Op {
            label: "norm",
            dims: Dims::TokensBy(1),
            scan: None,
            shapes: single(self.stage(Kernel::Norm, &defs, &params, &bufs)),
        }
    }

    /// Adds an update and makes the input of the attention, or of the feed-forward half (`ffn`), of
    /// pass `il`.
    fn before_product(&self, il: usize, ffn: bool, post: Option<(u32, Option<&Buf>)>, pre: &Buf) -> Op {
        let (s, c) = (&self.s, &self.cfg);
        // The first pass after the loop reads it too, but only before its attention.
        let looped = c.looped.as_ref().zip(self.looped.as_ref()).filter(|(l, _)| {
            l.place(il).is_some() || !ffn && il > 0 && l.place(il - 1).is_some()
        });
        let Some((l, [slots, queries, biases])) = looped else {
            return self.norm(post, &s.h, pre, None, c.norm_eps);
        };
        let n = (il - l.first) * 2 + ffn as usize;
        let read = l.read(n);
        // The sums of the last step but one are not read again.
        let slot = |(step, block): (usize, usize)| ((step % 2) * l.blocks + block) as u32;
        let of = if ffn { l.place(il) } else { l.place(il - 1) };
        let defs = [
            ("TARGET", of.map_or(0, |(step, block, _)| slot((step, block)) + 1)),
            ("START", (ffn && of.is_some_and(|p| p.2)) as u32),
            ("SOURCES", read.sums.len() as u32 + 1),
            ("SLOTS", read.sums.iter().enumerate().fold(0, |all, (i, &s)| all | slot(s) << (4 * i))),
            ("OUT", l.place(il).is_none() as u32),
            ("BATCH", MAX_BATCH as u32),
            ("EPS_F", c.norm_eps.to_bits()),
        ];
        let bufs = [(1, &s.h), (2, &s.xq), (3, &s.xs), (4, pre), (5, &s.y), (6, slots), (7, queries), (8, biases)];
        let params = [c.hidden as u32, post.map_or(0, |y| y.0), self.x_stride(), n as u32];
        Op { label: "loop read", dims: Dims::TokensBy(1), scan: None, shapes: single(self.stage(Kernel::LoopRead, &defs, &params, &bufs)) }
    }

    /// Blocks per token in the normalised input of a layer: whole chunks of norm.wgsl.
    fn x_stride(&self) -> u32 {
        (self.cfg.hidden as u32 / 32).next_multiple_of(64)
    }

    /// `rows` and `up` say how wide `y` is and where the second operand starts.
    fn swiglu(&self, ffn: usize, curve: Activation, rows: u32, up: u32) -> Op {
        let s = &self.s;
        let stride = (ffn as u32 / 32).next_multiple_of(64);
        Op {
            label: "swiglu",
            dims: Dims::ByTokens(ffn.div_ceil(2048) as u32),
            scan: None,
            shapes: single(self.stage(
                Kernel::SwiGlu,
                &[("GELU", (curve == Activation::Gelu) as u32)],
                &[ffn as u32, rows, stride, up],
                &[(1, &s.y), (2, &s.xq), (3, &s.xs)],
            )),
        }
    }

    /// Norms, rotary embedding and cache write. `heads == 0` handles keys and values only.
    /// `y` holds rows of the given width, with keys and values at these places.
    #[allow(clippy::too_many_arguments)]
    fn heads(
        &self,
        c: &Cache,
        norms: Option<&Buf>,
        heads: u32,
        kv_heads: u32,
        (y_stride, k, v): (u32, u32, u32),
        rope: u32,
        eps: f32,
        section: u32,
    ) -> Op {
        let s = &self.s;
        let mut bufs = vec![(1, &s.y), (3, &s.rope), (4, &s.state), (5, &s.q), (6, &c.k), (7, &c.v)];
        bufs.extend(norms.map(|n| (2, n)));
        // The largest code.
        let [k_levels, v_levels] = self.kv.bits().map(|bits| if bits == 4 { 7f32 } else { 127.0 }.to_bits());
        let defs = [("K_LEVELS_F", k_levels), ("V_LEVELS_F", v_levels), ("NORM", norms.is_some() as u32), ("EPS_F", eps.to_bits())];
        Op {
            label: "rope+kv",
            dims: Dims::TokensBy(heads + kv_heads),
            scan: None,
            shapes: single(self.stage(
                Kernel::Heads,
                &[&self.kv_defs()[..], &defs].concat(),
                &[y_stride, heads, kv_heads, c.slots as u32, k, v, rope, section],
                &bufs,
            )),
        }
    }

    /// What kv.wgsl has to know.
    fn kv_defs(&self) -> [(&'static str, u32); 4] {
        let d = self.cfg.attn.head_dim as u32;
        let [k, v] = self.kv.bits();
        [("K_BITS", k), ("V_BITS", v), ("HD", d), ("STAGES", d.trailing_zeros())]
    }

    fn attention(&self, c: &Cache, heads: u32, kv_heads: u32, window: u32, gate: Option<(u32, u32)>, block: u32, section: u32) -> Op {
        let s = &self.s;
        let (y_stride, gate_offset) = gate.unwrap_or_default();
        let kv = self.kv_defs();
        let d = self.cfg.attn.head_dim as u32;
        let head_dim = ("HD", d);
        let scale = ("SCALE_F", ((1.0 / (d as f64).sqrt()) as f32).to_bits());
        let stage = |combine: bool, split: bool, tokens: u32| {
            let mut bufs = vec![(4, &s.state), (8, &s.parts)];
            if combine {
                bufs.extend([(5, &s.xq), (6, &s.xs)]);
                bufs.extend(gate.map(|_| (7, &s.y)));
            } else {
                bufs.extend([(1, &s.q), (2, &c.k), (3, &c.v)]);
            }
            self.stage(
                Kernel::Attention,
                &[
                    &kv[..],
                    &[
                        scale,
                        ("GATE", gate.map_or(0, |_| if self.cfg.gate == Gate::Value { 2 } else { 1 })),
                        ("CAUSAL", (block == 0) as u32),
                        ("BLOCK", block),
                        ("COMBINE", combine as u32),
                        ("SPLIT", split as u32),
                        ("TOKENS", tokens),
                        // Tokens per stretch in `parts`.
                        ("ROOM", self.longest_block().next_multiple_of(TILE as usize) as u32),
                        ("LEAST_STRETCH", least_stretch(heads)),
                    ],
                ]
                .concat(),
                &[heads, kv_heads, c.slots as u32, window, heads * d / 32, y_stride, gate_offset, section],
                &bufs,
            )
        };
        let units = (self.gpu.matrix_units && block == 0).then(|| {
            let params = [heads, kv_heads, c.slots as u32, window, 0, 0, 0, section];
            let (queries, keys, values) = ((5, &s.query_tiles), (6, &s.key_tiles), (7, &s.value_tiles));
            let score_tiles = (512 / d).clamp(2, 8);
            let pass = |first: u32, step: u32, bufs: &[(u32, &Buf)]| {
                let shape = [("STEP", step), ("TILES", score_tiles), ("MIX", MIX_TILES), ("OWN", MIX_PIECES)];
                let params = [heads, kv_heads, c.slots as u32, window, 0, 0, 0, first];
                let bufs = [&[(1, &s.weights), (4, &s.state)], bufs].concat();
                self.stage(Kernel::AttentionUnits, &[&shape[..], &[head_dim, scale]].concat(), &params, &bufs)
            };
            let peaks = (2, &s.peaks);
            let plain = ("PLAIN", self.gpu.wide_matrices as u32);
            let wide = self.gpu.wide_matrices.then(|| {
                // Long heads need more registers, which leaves less for the rest.
                let tokens = if d < 256 { 64 } else { 32 };
                let shape = [("TOKENS", tokens), ("SPAN", tokens), ("LANES", 128), head_dim, scale];
                let bufs = [(4, &s.state), queries, keys, values, (8, &s.parts)];
                (self.stage(Kernel::AttentionWide, &shape, &params, &bufs), tokens)
            });
            Units {
                cache: self.stage(
                    Kernel::AttentionTiles,
                    &[&kv[..], &[("QUERIES", 0), plain]].concat(),
                    &params,
                    &[(2, &c.k), (3, &c.v), (4, &s.state), keys, values],
                ),
                queries: self.stage(
                    Kernel::AttentionTiles,
                    &[&kv[..], &[("QUERIES", 1), plain]].concat(),
                    &params,
                    &[(1, &s.q), queries],
                ),
                passes: (0..if wide.is_some() { 0 } else { heads })
                    .step_by(HEAD_STEP as usize)
                    .map(|first| {
                        [
                            pass(first, 0, &[peaks, queries, keys]),
                            pass(first, 1, &[peaks, (8, &s.parts)]),
                            pass(first, 2, &[values, (8, &s.parts)]),
                        ]
                    })
                    .collect(),
                wide,
                score_tiles,
                mix_shares: d / 16 / MIX_PIECES,
            }
        });
        Op {
            label: "attention",
            dims: Dims::TokensBy(heads),
            shapes: vec![],
            scan: Some(Scan {
                one: stage(false, true, 1),
                few: stage(false, true, TILE),
                many: stage(false, false, TILE),
                combine_split: stage(true, true, 1),
                combine_whole: stage(true, false, 1),
                units,
                heads,
                kv_heads,
                per_group: 1024 / d,
                window,
                slots: c.slots as u32,
            }),
        }
    }

    /// (Re)build every op list. Runs at load and whenever the caches are reallocated.
    /// One layer, from its normalised input to the raw output of its feed-forward part. Also returns
    /// how many of the ops are needed when only its cache matters.
    fn layer(&self, il: usize, l: &LayerWeights, kind: LayerKind, cache: &Result<Cache, Buf>, section: u32) -> (Vec<Op>, usize) {
        let (s, c) = (&self.s, &self.cfg);
        let hidden = c.hidden as u32;
        let x = (&s.xq, &s.xs);
        let hb = self.x_stride();
        let y_stride = l.input.rows;
        let mut out_stride = hb;
        let mut ops = self.products("in proj", &l.input, x, hb);
        let lasting;
        match cache {
            Err(ring) => {
                let kernel = l.extra.as_ref().expect("a convolution has a kernel");
                ops.push(Op {
                    label: "conv",
                    dims: Dims::TokensBy(1),
                    scan: None,
                    shapes: single(self.stage(
                        Kernel::Conv,
                        &[("TAPS", c.conv_kernel as u32)],
                        &[hidden, y_stride, hb, CONV_SLOTS as u32],
                        &[(1, &s.y), (2, &s.xq), (3, &s.xs), (4, ring), (5, kernel), (6, &s.state)],
                    )),
                });
                lasting = ops.len();
            }
            Ok(cache) => {
                let (h, kvh) = (c.attn.heads as u32, c.attn.kv_heads as u32);
                let full = kind == LayerKind::Full;
                let window = if full { u32::MAX } else { c.sliding_window as u32 };
                let at = (y_stride, l.input.starts[1], l.input.starts[2]);
                ops.push(self.heads(cache, l.extra.as_ref(), h, kvh, at, !full as u32, c.norm_eps, section));
                lasting = ops.len();
                let gate = l.input.starts.get(3).map(|&gate| (y_stride, gate));
                out_stride = h * c.attn.head_dim as u32 / 32;
                ops.push(self.attention(cache, h, kvh, window, gate, 0, section));
            }
        }
        ops.extend(self.products("out proj", &l.output, x, out_stride));
        let post = Some((l.output.rows, l.post_attn.as_ref()));
        ops.push(self.before_product(il, true, post, &l.ffn_norm));
        ops.extend(self.products("ffn up", &l.gate_up, x, hb));
        ops.push(self.swiglu(c.ffn, c.activation, l.gate_up.rows, l.gate_up.starts[1]));
        ops.extend(self.products("ffn down", &l.down, x, (c.ffn as u32 / 32).next_multiple_of(64)));
        (ops, lasting)
    }

    fn build(&mut self) {
        let mut g = Graph::default();
        let (s, c) = (&self.s, &self.cfg);
        let hidden = c.hidden as u32;
        let x = (&s.xq, &s.xs);
        let hb = self.x_stride();
        let all = |m: &Matrix| 0..m.groups;
        let ffn_blocks = |ffn: usize| (ffn as u32 / 32).next_multiple_of(64);

        // --- target -------------------------------------------------------------------
        // While split, the processor writes the embeddings into `h`.
        let embed = |draft: Option<u32>| self.embed.as_ref().map(|table| Op {
            label: "embed",
            dims: Dims::TokensBy(table.blocks.div_ceil(64)),
            scan: None,
            shapes: single(self.stage(
                Kernel::Embed,
                &[
                    &[
                        ("DRAFT", draft.is_some() as u32),
                        ("EMBED_SCALE_F", c.embed_scale.to_bits()),
                        ("NORMED", (draft.is_none() && c.embed_norm) as u32),
                    ][..],
                    &table.layout.defs(),
                ]
                .concat(),
                &[table.blocks, draft.unwrap_or(0), 0, 0],
                &[
                    &table.buffers()[..],
                    &self.embed_norms.iter().filter(|_| draft.is_none()).map(|b| (3, b)).collect::<Vec<_>>(),
                    &[(4, &s.state), (5, &s.h)],
                ]
                .concat(),
            )),
        });
        let starts = self.sections();
        g.target.extend(embed(None));
        g.target.push(self.norm(None, &s.h, &self.layers[0].attn_norm, None, c.norm_eps));
        for (i, l) in self.layers.iter().enumerate() {
            let il = self.first + i;
            if starts.contains(&il) {
                g.sections.push((g.target.len(), self.norm(None, &s.h, &l.attn_norm, None, c.norm_eps)));
            }
            let section = g.sections.len() as u32;
            let (ops, lasting) = self.layer(il, l, l.kind, &self.caches[i], section);
            g.lasting = g.target.len() + lasting;
            g.target.extend(ops);
            // The last layer's update is fused with the output norm, which lives in the head lists.
            if let Some(next) = self.layers.get(i + 1) {
                let post = Some((l.down.rows, l.post_ffn.as_ref()));
                g.target.push(self.before_product(il + 1, false, post, &next.attn_norm));
                if let Some(d) = &self.draft
                    && let Some(slot) = d.cfg.target_layers.iter().position(|&t| t == il + 1)
                {
                    let op = Op {
                        label: "capture",
                        dims: Dims::TokensBy(hidden.div_ceil(2048)),
                        scan: None,
                        shapes: single(self.stage(
                            Kernel::Capture,
                            &[],
                            &[hidden, slot as u32 * hidden / 32, d.fc.blocks, 0],
                            &[(1, &s.h), (2, &d.feat_q), (3, &d.feat_s)],
                        )),
                    };
                    g.captures.push((g.target.len(), op));
                }
            }
        }

        // --- output rows --------------------------------------------------------------
        let last = self.layers.last().expect("the model has layers");
        // No `rows` means all of the batch.
        let final_norm = |rows: u32| Op {
            label: "out norm",
            dims: if rows > 0 { Dims::Fixed(rows) } else { Dims::TokensBy(1) },
            scan: None,
            shapes: single(self.stage(
                Kernel::Norm,
                &[
                    ("ADD", 1),
                    ("POST", last.post_ffn.is_some() as u32),
                    ("OUTF", 0),
                    ("LAST", 1),
                    ("CHUNKS", hidden.div_ceil(2048)),
                    ("EPS_F", c.norm_eps.to_bits()),
                    ("POST_EPS_F", c.post_norm_eps.to_bits()),
                ],
                &[hidden, last.down.rows, hb, rows],
                &[
                    &[(1, &s.h), (2, &s.xq), (3, &s.xs), (4, &self.out_norm), (5, &s.y), (8, &s.state)][..],
                    &last.post_ffn.iter().map(|b| (6, b)).collect::<Vec<_>>(),
                ]
                .concat(),
            )),
        };
        let head = |label, seen| self.matmul(label, &self.head, all(&self.head), x, hb, &s.logits, Some(seen));
        let accept = |rows: u32, choose: bool| Op {
            label: "accept",
            dims: Dims::Fixed(1),
            scan: None,
            shapes: single(self.stage(
                Kernel::Accept,
                &[("ROWS", rows), ("OUT_RING", OUT_RING as u32), ("CHOOSE", choose as u32)],
                &[rows, self.head.groups, 0, 0][..if choose { 0 } else { 4 }],
                &if choose {
                    vec![(2, &s.state), (3, &s.out), (4, &s.steps), (5, &s.history), (6, &s.cand), (7, &s.choice), (8, &s.seen)]
                } else {
                    vec![(1, &s.best), (2, &s.state), (3, &s.out), (4, &s.steps), (5, &s.history)]
                },
            )),
        };
        let topk = |k: u32| Op {
            label: "top-k",
            dims: Dims::TokensBy(1),
            scan: None,
            shapes: single(self.stage(
                Kernel::TopK,
                // Groups per lane: 256 lanes have to cover the vocabulary.
                &[("TOPK", k), ("LANE", self.head.groups.div_ceil(256).max(16))],
                &[self.head.groups, c.vocab as u32, 0, 0],
                &[(1, &s.logits), (2, &s.best), (3, &s.cand)],
            )),
        };
        g.head_one = vec![final_norm(1), head("head", &s.seen)];
        g.accept_one = vec![accept(1, false)];
        g.sample_topk = vec![topk(TOP_K as u32)];
        g.choose_one = vec![topk(TOP_K as u32), accept(1, true)];

        // --- drafted blocks -----------------------------------------------------------
        let block = self.block() as u32;
        g.head_block = vec![final_norm(block), head("head", &s.seen)];
        g.accept_block = vec![accept(block, false)];
        g.choose_block = vec![topk(TOP_K as u32), accept(block, true)];
        g.head_all = vec![final_norm(0), head("head", &s.seen)];
        let alone = self.draft.is_none();
        let shortest = if alone { SHORTEST_COPY_ALONE } else { SHORTEST_COPY };
        let copy = |search: u32, block: u32, bufs: &[(u32, &Buf)]| {
            let defs = [("SEARCH", search), ("BLOCK", block), ("SHORTEST", shortest), ("ALONE", alone as u32)];
            Op {
                label: "copy search",
                dims: if search == 1 { Dims::Reach(256) } else { Dims::Fixed(1) },
                scan: None,
                shapes: single(self.stage(Kernel::Copy, &defs, &[], bufs)),
            }
        };
        let find = [(0, &s.state), (1, &s.history), (2, &s.found)];
        let write = [&find[..], &[(3, &s.plan), (4, &s.sizes)]].concat();
        g.copy = vec![copy(1, block, &find), copy(0, block, &write)];
        g.long = alone.then(|| {
            let n = LONG_COPY as u32;
            [vec![copy(1, n, &find), copy(0, n, &write)], vec![accept(n, false)], vec![topk(TOP_K as u32), accept(n, true)]]
        });

        // --- drafter ------------------------------------------------------------------
        if let Some(d) = &self.draft {
            let (h, kvh) = (d.cfg.attn.heads as u32, d.cfg.attn.kv_heads as u32);
            let eps = d.cfg.norm_eps;

            // Verified tokens: fuse the captured layers, then write each layer's keys and values.
            g.inject.push(self.matmul("draft fc", &d.fc, all(&d.fc), (&d.feat_q, &d.feat_s), d.fc.blocks, &s.y, None));
            g.inject.push(self.norm(None, &s.y, &d.fc_norm, None, eps));
            for (l, cache) in d.layers.iter().zip(&self.draft_caches) {
                let kv_groups = h * 4..(h + 2 * kvh) * 4;
                g.inject.push(self.matmul("draft kv", &l.qkv, kv_groups, x, hb, &s.y, None));
                g.inject.push(self.heads(cache, Some(&l.qk_norm), 0, kvh, (2 * kvh * 128, 0, kvh * 128), 2, eps, 0));
            }

            // The block itself.
            g.draft.extend(embed(Some(d.cfg.mask_token)));
            let xf = if let Mix::Convolutions { xf, .. } = &d.mix { Some(xf) } else { None };
            g.draft.push(self.norm(None, &s.h, &d.layers[0].attn_norm, xf, eps));
            for (il, (l, cache)) in d.layers.iter().zip(&self.draft_caches).enumerate() {
                let next = d.layers.get(il + 1).map_or(&d.out_norm, |n| &n.attn_norm);
                let [before_attn, after_attn, before_ffn, after_ffn] = self.draft_mixing(d, l, next, il + 1 == d.layers.len());
                g.draft.extend(before_attn);
                g.draft.push(self.matmul("draft qkv", &l.qkv, all(&l.qkv), x, hb, &s.y, None));
                let at = (l.qkv.groups * 32, h * 128, (h + kvh) * 128);
                g.draft.push(self.heads(cache, Some(&l.qk_norm), h, kvh, at, 2, eps, 0));
                let window = d.cfg.window.map_or(u32::MAX, |w| w as u32);
                // With the block's size, all of it sees all of it.
                let seen = if d.cfg.mixing == Mixing::Bridge { 0 } else { block };
                g.draft.push(self.attention(cache, h, kvh, window, None, seen, 0));
                // As attention leaves it: the width of all heads, which can differ from that of the layer.
                g.draft.push(self.matmul("draft out", &l.output, all(&l.output), x, h * 128 / 32, &s.y, None));
                g.draft.extend(after_attn);
                g.draft.extend(before_ffn);
                g.draft.push(self.matmul("draft up", &l.gate_up, all(&l.gate_up), x, hb, &s.y, None));
                g.draft.push(self.swiglu(d.cfg.ffn, Activation::Silu, l.gate_up.groups * 32, d.cfg.ffn as u32));
                g.draft.push(self.matmul("draft down", &l.down, all(&l.down), x, ffn_blocks(d.cfg.ffn), &s.y, None));
                g.draft.extend(after_ffn);
            }
            g.draft.push(head("draft head", &s.no_seen));
            let pairs = |kernel, groups, bufs: &[(u32, &Buf)]| Op {
                label: "select",
                dims: Dims::Fixed(groups),
                scan: None,
                shapes: single(self.stage(kernel, &[], &[], bufs)),
            };
            match &d.mix {
                Mix::Convolutions { gate, pred, succ, sel_gate, .. } => {
                    g.draft.push(self.matmul("draft gate", gate, all(gate), x, hb, sel_gate, None));
                    g.draft.push(topk(d.cfg.top_k as u32));
                    let bufs = [(0, pred), (1, succ), (2, sel_gate), (3, &s.cand), (4, &s.state), (5, &d.score)];
                    g.draft.push(pairs(Kernel::Select, block - 1, &bufs));
                }
                Mix::Bridge { bias, tokens, words, kept, .. } => {
                    g.draft.push(topk(d.cfg.top_k as u32));
                    let bufs = [(0, tokens), (1, words), (2, kept), (3, &s.cand), (4, &s.state), (5, &d.score), (6, bias)];
                    g.draft.push(pairs(Kernel::Chain, (block - 1) * d.cfg.top_k as u32, &bufs));
                }
            }
            g.draft.push(Op {
                label: "walk",
                dims: Dims::Fixed(1),
                scan: None,
                shapes: single(self.stage(
                    Kernel::Walk,
                    &[("BLOCK", block)],
                    &[],
                    &[(0, &s.cand), (1, &s.state), (2, &d.score)],
                )),
            });
        }
        let kinds = [LayerKind::Full, LayerKind::Sliding];
        g.visits = self.guests.iter().zip(kinds).map(|(c, kind)| self.visit_ops(kind, c)).collect();
        self.graph = g;
    }

    /// What comes before and after both halves of layer `l` of the drafter. The part after a half also
    /// adds its result to the residual and prepares the input of what follows, normalised with `next`
    /// at the end of the layer.
    fn draft_mixing(&self, d: &DraftWeights, l: &DraftLayer, next: &Buf, last: bool) -> [Vec<Op>; 4] {
        let s = &self.s;
        let (hidden, eps) = (d.cfg.hidden as u32, d.cfg.norm_eps);
        let (x, hb) = ((&s.xq, &s.xs), self.x_stride());
        let op = |label, stage| Op { label, dims: Dims::TokensBy(1), scan: None, shapes: single(stage) };
        let chunks = ("CHUNKS", hidden.div_ceil(2048));
        match (&d.mix, &l.mix) {
            (Mix::Convolutions { xf, dynamic, .. }, LayerMix::Convolutions { attn, attn_base, ffn, ffn_base }) => {
                let predict = |m: &Matrix| self.matmul("draft dyn", m, 0..m.groups, x, hb, dynamic, None);
                let conv = |side: u32, base: &Buf, pre: Option<&Buf>| {
                    let mut bufs = vec![(2, dynamic), (3, base), (4, &s.xq), (5, &s.xs)];
                    bufs.push((1, if side == 0 { xf } else { &s.y }));
                    if let Some(pre) = pre {
                        bufs.extend([(6, &s.h), (7, pre), (8, xf)]);
                    }
                    let defs = [("SIDE", side), ("EPS_F", eps.to_bits()), chunks];
                    op("draft conv", self.stage(Kernel::DynConv, &defs, &[hidden, hidden, hb, attn.groups * 32], &bufs))
                };
                [
                    vec![predict(attn), conv(0, attn_base, None)],
                    vec![conv(1, attn_base, Some(&l.ffn_norm))],
                    vec![predict(ffn), conv(0, ffn_base, None)],
                    vec![conv(1, ffn_base, Some(next))],
                ]
            }
            (Mix::Bridge { message, bias, tokens, ones, kept, .. }, LayerMix::Bridge { read, write }) => {
                // Codes and messages have at most 2048 values.
                let narrow = 64;
                let stage = |stage: u32, from: &Matrix, x_stride: u32, bufs: &[(u32, &Buf)]| {
                    let keep = last && stage > 0;
                    let mut bufs = [&[(1, &s.y), (2, &s.xq), (3, &s.xs)][..], bufs].concat();
                    bufs.extend(keep.then_some((7, kept)));
                    let defs = [("STAGE", stage), ("KEEP", keep as u32), ("EPS_F", eps.to_bits()), chunks];
                    op("draft bridge", self.stage(Kernel::Bridge, &defs, &[hidden, from.groups * 32, x_stride, 0], &bufs))
                };
                let product = |m: &Matrix, x_stride| self.matmul("draft bridge", m, 0..m.groups, x, x_stride, &s.y, None);
                [
                    vec![],
                    vec![self.norm(Some((l.output.groups * 32, None)), &s.h, &l.ffn_norm, None, eps)],
                    vec![],
                    vec![
                        self.norm(Some((l.down.groups * 32, None)), &s.h, ones, None, 1e-12),
                        product(read, hb),
                        stage(0, read, narrow, &[]),
                        product(message, narrow),
                        stage(1, message, narrow, &[(4, bias), (5, tokens), (6, &s.state)]),
                        product(write, narrow),
                        stage(2, write, hb, &[(4, &s.h), (5, next)]),
                    ],
                ]
            }
            _ => unreachable!("all parts of a drafter have one design"),
        }
    }

    // ---- execution ----------------------------------------------------------------------

    /// Record one step. Nothing runs until the encoder is submitted.
    pub fn record(&self, enc: &mut wgpu::CommandEncoder, what: Pass) {
        let g = &self.graph;
        let block = self.block() as u32;
        let mut seq: Vec<(&Op, u32)> = Vec::with_capacity(400);
        fn target<'a>(g: &'a Graph, seq: &mut Vec<(&'a Op, u32)>, t: u32, len: usize) {
            let mut caps = g.captures.iter().peekable();
            for (i, op) in g.target[..len].iter().enumerate() {
                while let Some((_, c)) = caps.next_if(|(at, _)| *at == i) {
                    seq.push((c, t));
                }
                seq.push((op, t));
            }
        }
        fn add<'a>(seq: &mut Vec<(&'a Op, u32)>, ops: &'a [Op], t: u32) {
            seq.extend(ops.iter().map(|o| (o, t)));
        }
        match what {
            Pass::Prompt { n, sample } => {
                let n = n as u32;
                target(g, &mut seq, n, if sample { g.target.len() } else { g.lasting });
                if sample {
                    add(&mut seq, &g.head_one, 1);
                }
                // Overwrites x and y, so it has to come after the final norm has read them.
                add(&mut seq, &g.inject, n);
                if sample {
                    add(&mut seq, &g.sample_topk, 1);
                }
            }
            Pass::Section { index, n, sample } => {
                let start = index.checked_sub(1).map_or(0, |i| {
                    seq.push((&g.sections[i].1, n as u32));
                    g.sections[i].0
                });
                let end = g.sections.get(index).map_or(if sample { g.target.len() } else { g.lasting }, |s| s.0);
                add(&mut seq, &g.target[start..end], n as u32);
                if sample {
                    add(&mut seq, &g.head_one, 1);
                    add(&mut seq, &g.sample_topk, 1);
                }
            }
            Pass::Decode | Pass::DecodeSample => {
                target(g, &mut seq, 1, g.target.len());
                add(&mut seq, &g.head_one, 1);
                add(&mut seq, &g.inject, 1);
                add(&mut seq, if what == Pass::DecodeSample { &g.sample_topk } else if self.choosing { &g.choose_one } else { &g.accept_one }, 1);
            }
            Pass::Draft => add(&mut seq, &g.draft, block),
            Pass::Verify { n } => {
                let n = n as u32;
                target(g, &mut seq, n, g.target.len());
                add(&mut seq, &g.head_all, n);
                add(&mut seq, &g.inject, n);
                add(&mut seq, &g.sample_topk, n);
            }
            Pass::SpeculateLong => {
                let [_, accept, choose] = g.long.as_ref().expect("only without a drafter");
                let n = LONG_COPY as u32;
                target(g, &mut seq, n, g.target.len());
                add(&mut seq, &g.head_all, n);
                add(&mut seq, if self.choosing { choose } else { accept }, n);
            }
            Pass::Speculate | Pass::SpeculateSample => {
                if !self.copying {
                    add(&mut seq, &g.draft, block);
                }
                target(g, &mut seq, block, g.target.len());
                add(&mut seq, &g.head_block, block);
                add(&mut seq, &g.inject, block);
                add(&mut seq, if what == Pass::SpeculateSample { &g.sample_topk } else if self.choosing { &g.choose_block } else { &g.accept_block }, block);
            }
        }
        let reach = self.reach as u32;
        let mut marks = 0;
        let mut mark = |pass: &mut wgpu::ComputePass, label| {
            if let Some(ts) = &self.ts {
                ts.mark(pass, marks, label);
            }
            marks += 1;
        };
        let long = what == Pass::SpeculateLong;
        let copying = long || self.copying && matches!(what, Pass::Speculate | Pass::SpeculateSample);
        if copying {
            self.plan_draft(reach);
        }
        let mut pass = enc.begin_compute_pass(&Default::default());
        if copying {
            for op in if long { &g.long.as_ref().unwrap()[0] } else { &g.copy } {
                op.record(&mut pass, 1, reach, false);
                mark(&mut pass, op.label);
            }
            let mut i = 0;
            for op in &g.draft {
                op.steps(block, reach, false, |stage, _| {
                    stage.dispatch_sized(&mut pass, &self.s.sizes, i);
                    i += 1;
                });
                mark(&mut pass, op.label);
            }
        }
        for (op, t) in &seq {
            op.record(&mut pass, *t, reach, long);
            mark(&mut pass, op.label);
        }
    }

    /// Upload the sizes of the drafter's dispatches when they changed. Takes effect with the next
    /// submission, so steps that are already queued keep theirs.
    fn plan_draft(&self, reach: u32) {
        let mut plan: Vec<[u32; 3]> = vec![];
        for op in &self.graph.draft {
            op.steps(self.block() as u32, reach, false, |_, size| plan.push(size));
        }
        assert!(plan.len() <= MAX_DRAFT_STEPS);
        let mut last = self.planned.lock().unwrap();
        if *last != plan {
            self.gpu.write(&self.s.plan, 0, bytemuck::cast_slice(&plan));
            *last = plan;
        }
    }

    /// Research hook: run the target on `n` tokens up to the scan of attention layer `il` and
    /// return that layer's rotated queries, `[token][head][head_dim]`.
    #[doc(hidden)]
    pub fn queries(&self, il: usize, n: usize) -> Result<Vec<f32>> {
        let nth = self.layers[..il].iter().filter(|l| l.kind != LayerKind::Conv).count();
        let mut scans = self.graph.target.iter().enumerate().filter(|(_, o)| o.label == "attention");
        let end = scans.nth(nth).expect("an attention layer").0;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let mut pass = enc.begin_compute_pass(&Default::default());
        for op in &self.graph.target[..end] {
            op.record(&mut pass, n as u32, self.reach as u32, false);
        }
        drop(pass);
        self.gpu.queue.submit([enc.finish()]);
        let raw = self.read(self.s.q.raw(), 0, (n * self.cfg.attn.heads * self.cfg.attn.head_dim * 4) as u64)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// Research hook: the key and value buffers of attention layer `il`.
    #[doc(hidden)]
    pub fn cache_buffers(&self, il: usize) -> Option<(&wgpu::Buffer, &wgpu::Buffer)> {
        self.caches[il].as_ref().ok().map(|c| (c.k.raw(), c.v.raw()))
    }

    /// Set the batch: `tokens` will be processed at position `past`.
    pub fn write_state(&self, head: StateHead, tokens: &[u32]) {
        assert!(tokens.len() <= MAX_BATCH);
        self.gpu.write(&self.s.state, 0, bytemuck::bytes_of(&head));
        self.gpu.write(&self.s.state, 32, bytemuck::cast_slice(tokens));
        self.write_history(head.past as usize, tokens);
    }

    /// Set a batch of picked tokens, given by their places in the text, after `past` others, and
    /// their residuals.
    pub(crate) fn write_picked(&self, past: usize, places: &[u32], residuals: &[u8], penalty: f32) {
        assert!(places.len() <= MAX_BATCH);
        let head = StateHead { past: past as u32, n: places.len() as u32, penalty, picked: 1, ..Default::default() };
        self.gpu.write(&self.s.state, 0, bytemuck::bytes_of(&head));
        self.gpu.write(&self.s.state, 32, bytemuck::cast_slice(places));
        self.gpu.write(&self.s.h, 0, residuals);
    }

    /// Note how many tokens of the text the layers of every section never saw.
    pub(crate) fn set_skipped(&mut self, skipped: [u32; 4]) {
        if self.skipped != skipped {
            self.skipped = skipped;
            self.gpu.write(&self.s.state, 32 + 508 * 4, bytemuck::cast_slice(&skipped));
        }
    }

    /// The first layers of the sections after the first one. See skim.rs.
    fn sections(&self) -> Vec<usize> {
        if self.first > 0 || self.cfg.looped.is_some() {
            return vec![];
        }
        skim::STEPS.iter().map(|s| (self.layers.len() as f32 * s.depth).round() as usize).collect()
    }

    pub(crate) fn residuals(&self) -> &Buf {
        &self.s.h
    }

    /// Whether prompts can be skimmed. Layers with a rolling state would lose the thread, and the
    /// drafter needs what all layers make of every token.
    pub fn can_skim(&self) -> bool {
        self.draft.is_none() && !self.rolls() && self.sections().first().is_some_and(|&s| s > 0) && self.gpu.wide_matrices == self.gpu.matrix_units
    }

    /// After section `index` has read `n` tokens, the last ones in a batch of `batch`: which of
    /// them matter for the end.
    pub(crate) fn pick(&self, index: usize, n: usize, batch: usize) -> Result<Vec<u32>> {
        let a = &self.cfg.attn;
        let cache = self.caches[self.sections()[index] - 1].as_ref().ok().context("a layer with attention")?;
        let keys = self.read(cache.k.raw(), 0, cache.k.size() / cache.slots as u64 * n as u64)?;
        let row = (a.heads * a.head_dim * 4) as u64;
        let judges = skim::JUDGES.min(batch);
        let queries = self.read(self.s.q.raw(), (batch - judges) as u64 * row, judges as u64 * row)?;
        let layer = skim::Layer {
            keys: bytemuck::cast_slice(&keys),
            key_bits: self.kv.bits()[0],
            queries: bytemuck::cast_slice(&queries),
            heads: a.heads,
            kv_heads: a.kv_heads,
            head_dim: a.head_dim,
        };
        Ok(skim::pick(&layer, n, index))
    }

    /// Note which tokens stand at the positions from `at`, for drafts copied from earlier text.
    pub(crate) fn write_history(&self, at: usize, tokens: &[u32]) {
        self.gpu.write(&self.s.history, at as u64 * 4, bytemuck::cast_slice(tokens));
    }

    /// Choose which tokens the repetition penalty applies to.
    /// How the next `Decode` and `Speculate` steps pick tokens. `None` is the best one, without
    /// any penalty.
    pub fn set_choice(&mut self, sampler: Option<&Sampler>) {
        self.choosing = sampler.is_some();
        if let Some(s) = sampler {
            self.gpu.write(&self.s.choice, 0, bytemuck::cast_slice(&s.for_gpu(TOP_K)));
        }
    }

    pub fn write_seen(&self, mask: &[u32]) {
        self.gpu.write(&self.s.seen, 0, bytemuck::cast_slice(mask));
    }

    pub(crate) fn state(&self) -> &Buf {
        &self.s.state
    }
    pub(crate) fn out(&self) -> &Buf {
        &self.s.out
    }
    pub(crate) fn steps(&self) -> &Buf {
        &self.s.steps
    }
    /// Layers that run on the processor.
    pub fn first_layer(&self) -> usize {
        self.first
    }

    /// Set the residuals of the batch, where the layers here start.
    pub(crate) fn write_residuals(&self, h: &[f32]) {
        self.gpu.write(&self.s.h, 0, bytemuck::cast_slice(h));
    }

    /// Set what the drafter gets to see of the batch: rows of [`Self::feature_blocks`] times 32
    /// values, and their scales. The layers here fill in their own part.
    pub(crate) fn write_features(&self, values: &[u8], scales: &[f32]) {
        if let Some(d) = &self.draft {
            self.gpu.write(&d.feat_q, 0, values);
            self.gpu.write(&d.feat_s, 0, bytemuck::cast_slice(scales));
        }
    }

    pub(crate) fn feature_blocks(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.fc.blocks as usize)
    }

    pub(crate) fn draft_config(&self) -> Option<&DraftConfig> {
        self.draft.as_ref().map(|d| &d.cfg)
    }

    /// The drafted tokens, after the one they follow.
    pub fn read_draft(&self) -> Result<Vec<u32>> {
        let raw = self.read(self.s.state.raw(), 32, self.block() as u64 * 4)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// The same, and how likely the drafter finds each of them, given the one before.
    pub(crate) fn read_sure_draft(&self) -> Result<(Vec<u32>, Vec<f32>)> {
        let k = self.draft.as_ref().map_or(0, |d| d.cfg.top_k);
        let (tokens, scores) = (self.read_draft()?, self.read_pair_scores()?);
        let candidates = self.read_candidates((tokens.len() * k).div_ceil(TOP_K))?.concat();
        let place = |t: usize| candidates[t * k..][..k].iter().position(|c| c.0 == tokens[t]).unwrap_or(0);
        let sure = |t: usize| {
            let before = if t == 1 { 0 } else { place(t - 1) };
            let row = &scores[(t * k + before) * k..][..k];
            1.0 / row.iter().map(|s| (s - row[place(t)]).exp()).sum::<f32>()
        };
        let sure = (1..tokens.len()).map(sure).collect();
        Ok((tokens, sure))
    }

    /// Raw logits of the first output row.
    pub fn read_logits(&self) -> Result<Vec<f32>> {
        let raw = self.read(self.s.logits.raw(), 0, self.cfg.vocab as u64 * 4)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// Buffers that are overwritten as the text moves on, unlike the position-addressed caches.
    fn rolling(&self) -> Vec<&Buf> {
        self.layers
            .iter()
            .zip(&self.caches)
            .flat_map(|(l, c)| match c {
                Err(ring) => vec![ring],
                Ok(c) if l.kind == LayerKind::Sliding => vec![&c.k, &c.v],
                Ok(_) => vec![],
            })
            .chain(self.draft_caches.iter().filter(|_| self.drafter_rolls()).flat_map(|c| [&c.k, &c.v]))
            .collect()
    }

    fn drafter_rolls(&self) -> bool {
        self.draft.as_ref().is_some_and(|d| d.cfg.window.is_some())
    }

    /// Whether a rejected or edited text needs a checkpoint to go back far.
    pub fn rolls(&self) -> bool {
        self.layers.iter().any(|l| l.kind != LayerKind::Full) || self.drafter_rolls()
    }

    /// Remember the rolling state, so a later turn can continue from this position.
    pub fn save_checkpoint(&mut self) {
        if self.checkpoint.is_empty() {
            self.checkpoint = self
                .rolling()
                .into_iter()
                .map(|b| (b.clone(), self.gpu.storage(MemKind::ConvState, "checkpoint", b.size())))
                .collect();
        }
        self.copy_checkpoint(false);
    }

    pub fn restore_checkpoint(&self) {
        self.copy_checkpoint(true);
    }

    fn copy_checkpoint(&self, restore: bool) {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for (live, saved) in &self.checkpoint {
            let (from, to) = if restore { (saved, live) } else { (live, saved) };
            enc.copy_buffer_to_buffer(from.raw(), 0, to.raw(), 0, from.size());
        }
        self.gpu.queue.submit([enc.finish()]);
    }

    /// Remember the rolling state for `export`, apart from the checkpoint.
    pub fn save_early(&mut self) {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        if self.early.is_empty() {
            self.early = self.rolling().iter().map(|b| self.gpu.storage(MemKind::ConvState, "early state", b.size())).collect();
        }
        for (live, saved) in self.rolling().iter().zip(&self.early) {
            enc.copy_buffer_to_buffer(live.raw(), 0, saved.raw(), 0, live.size());
        }
        self.gpu.queue.submit([enc.finish()]);
    }

    /// The caches that are addressed by position, the drafter's included, and the bytes that
    /// `n` tokens take in each.
    fn positions(&self, n: usize) -> Vec<(&Buf, u64)> {
        let full = self.layers.iter().zip(&self.caches).filter(|(l, _)| l.kind == LayerKind::Full);
        let drafter = self.draft_caches.iter().filter(|_| !self.drafter_rolls());
        let caches = full.filter_map(|(_, c)| c.as_ref().ok()).chain(drafter);
        caches.flat_map(|c| [&c.k, &c.v].map(|b| (b, b.size() / c.slots as u64 * n as u64))).collect()
    }

    /// Everything needed to continue after the last checkpoint, `n` tokens into the text: the
    /// caches, the rolling state there and, with `early`, that of `save_early`.
    pub fn export(&self, n: usize, early: bool) -> Result<Vec<Vec<u8>>> {
        let mut parts = self.positions(n);
        parts.extend(self.checkpoint.iter().map(|(_, saved)| (saved, saved.size())));
        if early {
            parts.extend(self.early.iter().map(|b| (b, b.size())));
        }
        parts.into_iter().map(|(b, bytes)| self.read(b.raw(), 0, bytes)).collect()
    }

    /// The sizes of the parts of `export` that `import` needs.
    pub fn export_sizes(&self, n: usize, early: bool) -> Vec<u64> {
        let rolling: Vec<u64> = self.rolling().iter().map(|b| b.size()).collect();
        let copies = 1 + early as usize;
        self.positions(n).iter().map(|p| p.1).chain((0..copies).flat_map(|_| rolling.clone())).collect()
    }

    /// Put back part `i` of `export`. With `early`, the rolling state is the early one.
    pub fn import(&self, i: usize, data: &[u8], early: bool) -> Result<()> {
        let fixed = self.positions(0);
        let rolling = self.rolling();
        let to = match i.checked_sub(fixed.len()) {
            None => fixed[i].0,
            Some(r) if early == (r >= rolling.len()) => rolling[r % rolling.len()],
            Some(_) => return Ok(()),
        };
        // Small pieces, each finished before the next one: with a long prompt the memory is
        // nearly full, and the copies on their way take some of it too.
        for (i, piece) in data.chunks(UPLOAD).enumerate() {
            self.gpu.write(to, (i * UPLOAD) as u64, piece);
            self.gpu.queue.submit([]);
            self.gpu.wait()?;
        }
        Ok(())
    }

    /// Blocking read of a buffer. For tests, tools and the sampling path.
    pub fn read(&self, buf: &wgpu::Buffer, offset: u64, bytes: u64) -> Result<Vec<u8>> {
        let d = &self.gpu.device;
        let staging = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, offset, &staging, 0, bytes);
        self.gpu.queue.submit([enc.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |_| {});
        self.gpu.wait()?;
        let out = staging.get_mapped_range(..)?.to_vec();
        Ok(out)
    }

    /// Read the sampling candidates of `rows` positions, best first.
    pub fn read_candidates(&self, rows: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        let raw = self.read(self.s.cand.raw(), 0, (rows * TOP_K * 8) as u64)?;
        let pairs: &[[u32; 2]] = bytemuck::cast_slice(&raw);
        Ok(pairs.chunks_exact(TOP_K).map(|r| r.iter().map(|p| (p[1], f32::from_bits(p[0]))).collect()).collect())
    }

    /// Developer hook: the drafter's scores, `[place][candidate before][candidate]`.
    #[doc(hidden)]
    pub fn read_pair_scores(&self) -> Result<Vec<f32>> {
        let Some(d) = &self.draft else { return Ok(vec![]) };
        let raw = self.read(d.score.raw(), 0, (d.cfg.block * 256 * 4) as u64)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// Read the drafted tokens and the candidates of one step in a single round trip.
    pub fn read_step(&self, rows: usize) -> Result<(StateHead, Vec<u32>, Vec<Vec<(u32, f32)>>)> {
        let d = &self.gpu.device;
        let (t, c) = (rows as u64 * 4, (rows * TOP_K * 8) as u64);
        let staging = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("step"),
            size: 32 + t + c,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(self.s.state.raw(), 0, &staging, 0, 32 + t);
        enc.copy_buffer_to_buffer(self.s.cand.raw(), 0, &staging, 32 + t, c);
        self.gpu.queue.submit([enc.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |_| {});
        self.gpu.wait()?;
        let view = staging.get_mapped_range(..)?;
        let head = bytemuck::pod_read_unaligned(&view[..32]);
        let words: &[u32] = bytemuck::cast_slice(&view[32..]);
        let cands = words[rows..]
            .chunks_exact(TOP_K * 2)
            .map(|r| r.chunks_exact(2).map(|p| (p[1], f32::from_bits(p[0]))).collect())
            .collect();
        Ok((head, words[..rows].to_vec(), cands))
    }

    // ---- profiling ----------------------------------------------------------------------

    /// Time every op of one step on the GPU. Returns `(label, microseconds, count)`, slowest first.
    pub fn profile(&mut self, what: Pass) -> Result<Vec<(&'static str, f64, usize)>> {
        ensure!(self.gpu.timestamps, "this GPU cannot time individual kernels");
        self.ts = Some(Profiler::new(&self.gpu));
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.record(&mut enc, what);
        let ts = self.ts.take().unwrap();
        let labels = ts.labels.lock().unwrap().clone();
        enc.resolve_query_set(&ts.set, 0..labels.len() as u32, &ts.resolve, 0);
        self.gpu.queue.submit([enc.finish()]);
        let raw = self.read(&ts.resolve, 0, labels.len() as u64 * 8)?;
        let t: &[u64] = bytemuck::cast_slice(&raw);
        let period = self.gpu.queue.get_timestamp_period() as f64 / 1000.0;
        let mut out: Vec<(&'static str, f64, usize)> = Vec::new();
        for i in 1..labels.len() {
            let us = t[i].saturating_sub(t[i - 1]) as f64 * period;
            match out.iter_mut().find(|o| o.0 == labels[i]) {
                Some(o) => {
                    o.1 += us;
                    o.2 += 1;
                }
                None => out.push((labels[i], us, 1)),
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(out)
    }
}

struct Profiler {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    labels: std::sync::Mutex<Vec<&'static str>>,
}

impl Profiler {
    fn new(gpu: &Gpu) -> Self {
        let n = 1024;
        Self {
            set: gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count: n,
            }),
            resolve: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamps"),
                size: n as u64 * 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            labels: Default::default(),
        }
    }
    fn mark(&self, pass: &mut wgpu::ComputePass, i: usize, label: &'static str) {
        pass.write_timestamp(&self.set, i as u32);
        self.labels.lock().unwrap().push(label);
    }
}

impl DraftWeights {
    /// Slots of its caches when those of the model have `slots`: the window and one full batch.
    fn slots(&self, slots: usize) -> usize {
        self.cfg.window.map_or(slots, |w| slots.min(w + self.cfg.block + MAX_BATCH))
    }

    fn load(gpu: &Arc<Gpu>, g: &Gguf, target: &ModelConfig) -> Result<Self> {
        let cfg = DraftConfig::from_gguf(g, target)?;
        ensure!(
            cfg.top_k == 16 && (cfg.mixing == Mixing::Bridge || cfg.conv_kernel == 2 && cfg.conv_group == 16 && cfg.rank == 256),
            "this drafter uses a layout KVLM does not know"
        );
        let w = MemKind::DraftWeights;
        let stack = |names: &[String]| weights::stack(gpu, w, g, names)?.single();
        let one = |n: String| weights::floats(gpu, w, g, &[n]);
        let layers = (0..cfg.layers)
            .map(|il| {
                let n = |s: &str| format!("blk.{il}.{s}.weight");
                Ok(DraftLayer {
                    qkv: stack(&[n("attn_q"), n("attn_k"), n("attn_v")])?,
                    output: stack(&[n("attn_output")])?,
                    gate_up: stack(&[n("ffn_gate"), n("ffn_up")])?,
                    down: stack(&[n("ffn_down")])?,
                    attn_norm: one(n("attn_norm"))?,
                    ffn_norm: one(n("ffn_norm"))?,
                    qk_norm: weights::floats(gpu, w, g, &[n("attn_q_norm"), n("attn_k_norm")])?,
                    mix: match cfg.mixing {
                        Mixing::Convolutions => LayerMix::Convolutions {
                            attn: stack(&[n("attn_conv_proj")])?,
                            attn_base: one(format!("blk.{il}.attn_conv_base"))?,
                            ffn: stack(&[n("ffn_conv_proj")])?,
                            ffn_base: one(format!("blk.{il}.ffn_conv_base"))?,
                        },
                        Mixing::Bridge => {
                            LayerMix::Bridge { read: stack(&[n("bridge_read")])?, write: stack(&[n("bridge_write")])? }
                        }
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let fc = stack(&["fc.weight".into()])?;
        let sc = |label: &str, bytes: usize| gpu.storage(MemKind::Scratch, label, bytes as u64);
        let block = cfg.block.next_multiple_of(TILE as usize);
        let table = |name: &str, cols| weights::q8_table(gpu, w, g, name, cols);
        let mix = match &layers[0].mix {
            LayerMix::Convolutions { attn, .. } => Mix::Convolutions {
                gate: stack(&["selector_hidden.weight".into()])?,
                pred: table("selector_predecessor.weight", 256)?,
                succ: table("selector_successor.weight", 256)?,
                xf: sc("draft input", block * cfg.hidden * 4),
                dynamic: sc("conv weights", block * attn.groups as usize * 32 * 4),
                sel_gate: sc("selector gate", block * 256 * 4),
            },
            LayerMix::Bridge { read, write } => {
                let message = stack(&["bridge_message.weight".into()])?;
                ensure!(
                    (read.groups, message.blocks, message.groups, write.blocks) == (32, 32, 48, 16),
                    "this DSpine drafter uses a layout KVLM does not know"
                );
                Mix::Bridge {
                    message,
                    bias: one("bridge_gate.bias".into())?,
                    tokens: table("bridge_tokens.weight", 1024)?,
                    words: table("bridge_words.weight", 512)?,
                    ones: gpu.upload(w, "ones", bytemuck::cast_slice(&vec![1f32; cfg.hidden])),
                    kept: sc("last message", block * 257 * 16),
                }
            }
        };
        Ok(Self {
            fc_norm: one("enc.output_norm.weight".into())?,
            out_norm: one("output_norm.weight".into())?,
            mix,
            feat_q: sc("features", MAX_BATCH * fc.blocks as usize * 32),
            feat_s: sc("feature scales", MAX_BATCH * fc.blocks as usize * 4),
            score: sc("pair scores", block * 256 * 4),
            fc,
            layers,
            cfg,
        })
    }
}

/// Cosines and sines for positions 0..256 and for multiples of 256. The kernel composes the
/// two, which keeps full precision at large positions where `sin(pos * f)` in f32 would not.
fn rope_table(out: &mut Vec<[f32; 2]>, freqs: &[f32]) {
    let rows = (0..256usize).chain((0..1024).map(|i| i * 256));
    for pos in rows {
        out.extend(freqs.iter().map(|&f| {
            let (s, c) = (pos as f64 * f as f64).sin_cos();
            [c as f32, s as f32]
        }));
    }
}


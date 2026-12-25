//! The target and drafter as fixed lists of compute dispatches.
//!
//! The lists are built once. A step replays them for a given batch size, so the CPU does no
//! per-token graph work. All mutable position state lives in a GPU buffer ([`StateHead`]),
//! which allows several decode steps to be queued without reading anything back.

use super::shader::Kernel;
use super::weights::{self, Matrix};
use super::{Buf, Gpu, MemKind};
use crate::config::{DraftConfig, LayerKind, ModelConfig};
use crate::gguf::Gguf;
use crate::reference::rope_freqs;
use anyhow::{Result, ensure};
use std::sync::Arc;

/// Largest number of tokens in one prefill batch.
pub const MAX_BATCH: usize = 256;
/// Capacity of the ring that collects accepted tokens on the GPU.
pub const OUT_RING: usize = 4096;
/// Candidates returned per position when sampling.
pub const TOP_K: usize = 64;
/// Tokens that share one weight unpack in batched products.
const TILE: u32 = 16;
/// Slots of the sliding-window cache: the window plus one full batch.
const SLIDING_SLOTS: usize = 512;
/// Slots of the convolution ring: one full batch plus the kernel's history.
const CONV_SLOTS: usize = MAX_BATCH + 32;

/// Positions the rotary table covers, less one batch.
const CONTEXT_LIMIT: usize = 1280 * 256 - 256 * 256;
/// Room for the sizes of all dispatches of the drafter.
const MAX_DRAFT_STEPS: usize = 128;
/// The longest context whose decoded keys and values are kept as tiles while a prompt is read
/// on the matrix units. Longer ones are read by attention.wgsl.
const TILED_CONTEXT: usize = 32768;
/// Tokens (in tiles of 16) and subgroups per workgroup of attention_units.wgsl.
const ATTENTION_TILES: u32 = 2;
const ATTENTION_PARTS: u32 = 2;
/// The shortest repeat worth copying from.
const SHORTEST_COPY: u32 = 8;

/// Element format of the attention cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvPrecision {
    /// Half floats. Reference quality.
    F16,
    /// 8-bit, one scale per 32 values. 1.9x smaller.
    #[default]
    Q8,
    /// 4-bit, one scale per 32 values. 3.6x smaller.
    Q4,
}

impl KvPrecision {
    pub fn bits(self) -> u32 {
        match self {
            Self::F16 => 16,
            Self::Q8 => 8,
            Self::Q4 => 4,
        }
    }
    /// 32-bit words per head and position, for keys or values.
    fn words(self) -> usize {
        match self {
            Self::F16 => 64,
            Self::Q8 => 34,
            Self::Q4 => 18,
        }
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
    pub pad: u32,
}

/// How many workgroups an op needs for a batch of `t` tokens.
#[derive(Clone, Copy)]
enum Dims {
    /// `(groups, ceil(t / tile))`
    Groups(u32),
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
    /// Replaces `many` on the matrix units: decode the cache, sort the queries, scan.
    units: Option<[Stage; 3]>,
    heads: u32,
    kv_heads: u32,
    window: u32,
    slots: u32,
}

impl Scan {
    fn steps(&self, t: u32, reach: u32, mut run: impl FnMut(&Stage, [u32; 3])) {
        if let Some([cache, queries, scan]) = &self.units
            && t > TILE
            && reach <= TILED_CONTEXT as u32
        {
            let seen = reach.min(self.window.saturating_add(MAX_BATCH as u32 + 16));
            run(cache, [seen.div_ceil(8), self.kv_heads, 1]);
            run(queries, [t, self.heads.div_ceil(8), 1]);
            run(scan, [t.div_ceil(ATTENTION_TILES * 16), self.heads, 1]);
            return run(&self.combine_whole, [t, self.heads, 1]);
        }
        let (scan, combine, n) = if t > TILE {
            (&self.many, &self.combine_whole, 1)
        } else {
            let n = parts(reach, self.window, self.slots);
            (if t == 1 { &self.one } else { &self.few }, &self.combine_split, n)
        };
        run(scan, [t.div_ceil(TILE), self.heads, n]);
        run(combine, [t, self.heads, 1]);
    }
}

/// The most stretches a split scan has.
const MAX_PARTS: u32 = 32;

/// How many stretches cover what a token may look at. `reach` is an upper bound for the length
/// of the context. Has to agree with `stretch` and `origin` in attention.wgsl.
fn parts(reach: u32, window: u32, slots: u32) -> u32 {
    let stretch = (slots.div_ceil(2048) * 64).max(256);
    let n = if reach <= window { reach.div_ceil(stretch) } else { (window + TILE).div_ceil(stretch) + 1 };
    n.clamp(1, MAX_PARTS)
}

impl Op {
    /// `reach` is an upper bound for the context length, this batch included.
    fn record(&self, pass: &mut wgpu::ComputePass, t: u32, reach: u32) {
        self.steps(t, reach, |stage, size| stage.dispatch(pass, size));
    }

    /// Every dispatch of the op with its size in workgroups.
    fn steps(&self, t: u32, reach: u32, mut run: impl FnMut(&Stage, [u32; 3])) {
        if let Some(scan) = &self.scan {
            return scan.steps(t, reach, run);
        }
        let v = self.shapes.iter().find(|v| t <= v.max_batch).expect("the last shape takes any batch");
        let (x, y) = match self.dims {
            Dims::Groups(g) => (g.div_ceil(v.shared), t.div_ceil(v.tile)),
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
    /// The same input as half-float tiles, for the matrix units.
    tiles: Buf,
    q: Buf,
    logits: Buf,
    best: Buf,
    /// Bitmask of tokens subject to the repetition penalty.
    seen: Buf,
    no_seen: Buf,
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
    rope: Buf,
}

struct LayerWeights {
    kind: LayerKind,
    /// Conv: in_proj. Attention: [q | k | v | gate].
    input: Matrix,
    output: Matrix,
    gate_up: Matrix,
    down: Matrix,
    attn_norm: Buf,
    post_attn: Buf,
    ffn_norm: Buf,
    post_ffn: Buf,
    /// Conv kernel as [tap][width], or the q and k norms.
    extra: Buf,
}

struct DraftLayer {
    qkv: Matrix,
    output: Matrix,
    gate_up: Matrix,
    down: Matrix,
    attn_conv: Matrix,
    ffn_conv: Matrix,
    attn_norm: Buf,
    ffn_norm: Buf,
    qk_norm: Buf,
    attn_base: Buf,
    ffn_base: Buf,
}

struct DraftWeights {
    cfg: DraftConfig,
    layers: Vec<DraftLayer>,
    fc: Matrix,
    fc_norm: Buf,
    out_norm: Buf,
    gate: Matrix,
    pred: Buf,
    succ: Buf,
    /// Extra scratch: captured features, float layer input, conv weights, selector gate, scores.
    feat_q: Buf,
    feat_s: Buf,
    xf: Buf,
    dynamic: Buf,
    sel_gate: Buf,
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
    /// Indices in `target` before which a layer input is captured for the drafter.
    captures: Vec<(usize, Op)>,
    /// Final norm, head and acceptance for one output row, and for a whole drafted block.
    head_one: Vec<Op>,
    head_block: Vec<Op>,
    accept_one: Vec<Op>,
    accept_block: Vec<Op>,
    sample_topk: Vec<Op>,
    inject: Vec<Op>,
    draft: Vec<Op>,
    /// Look for a draft to copy, then size the drafter's dispatches.
    copy: Vec<Op>,
}

pub struct GpuModel {
    pub gpu: Arc<Gpu>,
    pub cfg: ModelConfig,
    kv: KvPrecision,
    head: Matrix,
    out_norm: Buf,
    layers: Vec<LayerWeights>,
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
    ts: Option<Profiler>,
    /// Copy drafts from earlier text where possible, instead of running the drafter.
    pub copying: bool,
    /// What `plan` holds.
    planned: std::sync::Mutex<Vec<[u32; 3]>>,
}

/// Which parts of a step to record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// Process `n` prompt tokens. `sample` also produces a prediction for the last one.
    Prompt { n: usize, sample: bool },
    /// One plain decode step.
    Decode,
    /// Draft a block, verify it with the target and commit what matches.
    Speculate,
    /// Only the drafting part of `Speculate`, for profiling.
    Draft,
    /// Draft and verify, but leave acceptance to the CPU (used when sampling).
    SpeculateSample,
    /// One decode step whose candidates are read by the CPU.
    DecodeSample,
}

impl GpuModel {
    pub fn load(
        gpu: Arc<Gpu>,
        g: &Gguf,
        draft: Option<&Gguf>,
        kv: KvPrecision,
        mut progress: impl FnMut(f32),
    ) -> Result<Self> {
        let cfg = ModelConfig::from_gguf(g)?;
        ensure!(cfg.hidden == 2048, "KVLM's kernels are built for a model width of 2048, got {}", cfg.hidden);
        ensure!(cfg.conv_kernel <= 16 && cfg.sliding_window <= SLIDING_SLOTS - MAX_BATCH, "unsupported layer shape");
        let w = MemKind::Weights;
        let one = |n: String| weights::floats(&gpu, w, g, &[n]);
        let total = (cfg.layers.len() + 1 + if draft.is_some() { 6 } else { 0 }) as f32;

        let head = weights::q6(&gpu, w, g, "token_embd.weight")?;
        progress(1.0 / total);
        let mut layers = Vec::new();
        for (il, &kind) in cfg.layers.iter().enumerate() {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            let (input, output, extra) = if kind == LayerKind::Conv {
                // [width][tap] -> [tap][width], so one vec4 covers four channels.
                let src = g.tensor_f32(&n("shortconv.conv"))?;
                let k = cfg.conv_kernel;
                let t: Vec<f32> = (0..src.len()).map(|i| src[(i % cfg.hidden) * k + i / cfg.hidden]).collect();
                (
                    weights::q4_stack(&gpu, w, g, &[n("shortconv.in_proj")])?,
                    weights::q4_stack(&gpu, w, g, &[n("shortconv.out_proj")])?,
                    gpu.upload(w, "conv kernel", bytemuck::cast_slice(&t)),
                )
            } else {
                (
                    weights::q4_stack(&gpu, w, g, &[n("attn_q"), n("attn_k"), n("attn_v"), n("attn_gate")])?,
                    weights::q4_stack(&gpu, w, g, &[n("attn_output")])?,
                    weights::floats(&gpu, w, g, &[n("attn_q_norm"), n("attn_k_norm")])?,
                )
            };
            layers.push(LayerWeights {
                kind,
                input,
                output,
                gate_up: weights::q4_stack(&gpu, w, g, &[n("ffn_gate"), n("ffn_up")])?,
                down: weights::q4_stack(&gpu, w, g, &[n("ffn_down")])?,
                attn_norm: one(n("attn_norm"))?,
                post_attn: one(n("post_attention_norm"))?,
                ffn_norm: one(n("ffn_norm"))?,
                post_ffn: one(n("post_ffw_norm"))?,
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
        let y_width = (cfg.ffn * 2).max(cfg.hidden * 3) as u64;
        let x_blocks = (cfg.ffn / 32).next_multiple_of(64) as u64;
        let most_blocks = x_blocks.max(draft.as_ref().map_or(0, |d| d.fc.blocks as u64));
        let rows = draft.as_ref().map_or(1, |d| d.cfg.block) as u64;
        // Batched products round the row count up to a whole tile.
        let rows = rows.next_multiple_of(TILE as u64);
        let vocab = head.groups as u64 * 32;
        let most_heads = cfg.attn.heads.max(draft.as_ref().map_or(0, |d| d.cfg.attn.heads)) as u64;
        let sc = |label: &str, bytes: u64| gpu.storage(MemKind::Scratch, label, bytes);
        let mut rope = Vec::with_capacity(3 * 1280 * 128);
        let factors = g.tensor_f32("rope_freqs.weight")?;
        rope_table(&mut rope, &rope_freqs(cfg.rope_base, cfg.attn.head_dim, Some(&factors)));
        rope_table(&mut rope, &rope_freqs(cfg.rope_base_sliding, cfg.attn.head_dim, None));
        rope_table(&mut rope, &rope_freqs(draft.as_ref().map_or(1e6, |d| d.cfg.rope_base), 128, None));
        let s = Scratch {
            state: sc("state", 32 + 512 * 4),
            h: sc("residual", b * h * 4),
            y: sc("product", b * y_width * 4),
            xq: sc("activations", b * x_blocks * 32),
            xs: sc("activation scales", b * x_blocks * 4),
            tiles: sc("activation tiles", if gpu.matrix_units { b * most_blocks * 64 } else { 0 }),
            q: sc("queries", b * h * 4),
            logits: sc("logits", rows * vocab * 4),
            best: sc("group maxima", rows * vocab / 32 * 8),
            seen: sc("penalty mask", vocab / 8),
            no_seen: sc("empty mask", vocab / 8),
            out: sc("output", OUT_RING as u64 * 4),
            steps: sc("step sizes", OUT_RING as u64 * 4),
            history: sc("tokens", (CONTEXT_LIMIT as u64 + 512) * 4),
            found: sc("copy search", 16),
            plan: sc("drafter plan", MAX_DRAFT_STEPS as u64 * 12),
            sizes: sc("drafter sizes", MAX_DRAFT_STEPS as u64 * 12),
            cand: sc("candidates", rows * TOP_K as u64 * 8),
            parts: sc("attention parts", (MAX_PARTS * TILE * 66 * 16) as u64 * most_heads),
            query_tiles: sc("query tiles", if gpu.matrix_units { b * h * 2 } else { 0 }),
            key_tiles: sc("key tiles", 0),
            value_tiles: sc("value tiles", 0),
            rope: gpu.upload(MemKind::Scratch, "rotary table", bytemuck::cast_slice(&rope)),
        };
        let mut m = Self {
            out_norm: weights::floats(&gpu, w, g, &["output_norm.weight".into()])?,
            gpu,
            cfg,
            kv,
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
            ts: None,
            copying: true,
            planned: Default::default(),
        };
        m.reserve(2048)?;
        Ok(m)
    }

    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }
    /// Tokens per drafted block, anchor included.
    pub fn block(&self) -> usize {
        self.draft.as_ref().map_or(1, |d| d.cfg.block)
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

    /// Make room for `tokens` positions. Grows by doubling and keeps the cached content.
    /// Steps recorded after this may not go past `tokens`.
    pub fn reserve(&mut self, tokens: usize) -> Result<()> {
        self.reach = tokens;
        if tokens <= self.capacity {
            return Ok(());
        }
        let limit = self.context_limit();
        ensure!(tokens <= limit, "the context is full: {tokens} tokens, the model supports {limit}");
        let cap = tokens.next_power_of_two().clamp(2048, limit);
        // Room for a rejected draft past the last committed token.
        let slots = cap + 64;
        let gpu = self.gpu.clone();
        let words = self.kv.words();
        let make = |kv_heads: usize, slots: usize| Cache {
            k: gpu.storage(MemKind::KvCache, "keys", (slots * kv_heads * words * 4) as u64),
            v: gpu.storage(MemKind::KvCache, "values", (slots * kv_heads * words * 4) as u64),
            slots,
        };
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let mut grow = |old: Option<&Cache>, kv_heads| {
            let new = make(kv_heads, slots);
            if let Some(old) = old {
                enc.copy_buffer_to_buffer(old.k.raw(), 0, new.k.raw(), 0, old.k.size());
                enc.copy_buffer_to_buffer(old.v.raw(), 0, new.v.raw(), 0, old.v.size());
            }
            new
        };
        let kvh = self.cfg.attn.kv_heads;
        if self.caches.is_empty() {
            for l in &self.layers {
                self.caches.push(match l.kind {
                    LayerKind::Full => Ok(grow(None, kvh)),
                    LayerKind::Sliding => Ok(make(kvh, SLIDING_SLOTS)),
                    LayerKind::Conv => Err(gpu.storage(
                        MemKind::ConvState,
                        "conv ring",
                        (CONV_SLOTS * self.cfg.hidden * 4) as u64,
                    )),
                });
            }
        } else {
            for (l, c) in self.layers.iter().zip(&mut self.caches) {
                if let (LayerKind::Full, Ok(c)) = (l.kind, c) {
                    *c = grow(Some(c), kvh);
                }
            }
        }
        if let Some(d) = &self.draft {
            let old = std::mem::take(&mut self.draft_caches);
            self.draft_caches =
                (0..d.cfg.layers).map(|i| grow(old.get(i), d.cfg.attn.kv_heads)).collect();
        }
        gpu.queue.submit([enc.finish()]);
        if gpu.matrix_units {
            // Whole rounds of the scan read past the last position.
            let tiled = cap.max(SLIDING_SLOTS).min(TILED_CONTEXT) + 16 * (ATTENTION_PARTS as usize + 1);
            let bytes = (tiled * kvh * 128 * 2) as u64;
            self.s.key_tiles = gpu.storage(MemKind::Scratch, "key tiles", bytes);
            self.s.value_tiles = gpu.storage(MemKind::Scratch, "value tiles", bytes);
        }
        self.capacity = cap;
        self.build();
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

    /// A matrix product. `groups` selects a range of row groups; `head` adds best-logit tracking.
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
        let params = [m.blocks, 0, x_stride, n * 32, groups.start, 0, 0, 0];
        let mut bufs = vec![(1, &m.codes), (2, &m.scales), (3, x.0), (4, x.1), (5, y)];
        if let Some(h) = &m.high {
            bufs.push((6, h));
        }
        if let Some(seen) = head {
            bufs.extend([(7, &self.s.state), (8, seen), (9, &self.s.best)]);
        }
        let make = |max_batch, tile, shared, parts| {
            let defs =
                [("TT", tile), ("GROUPS", shared), ("PARTS", parts), ("BITS", m.bits), ("HEAD", head.is_some() as u32)];
            Shape { max_batch, tile, shared, stage: self.stage(Kernel::MatMul, &defs, &params, &bufs), before: None }
        };
        // Matrices with few rows need their columns split further to fill the GPU.
        let parts = if n >= 256 { 2 } else { 8 };
        // The first two shapes share `parts`, because it fixes the summation order and with it
        // the exact bits of the result: speculative and plain decoding must agree.
        let mut shapes = vec![make(1, 1, 1, parts), make(TILE, TILE, if n >= 256 { 4 } else { 2 }, parts)];
        if self.gpu.matrix_units && m.bits == 4 && head.is_none() {
            shapes.extend([(64, 4), (u32::MAX, 8)].map(|(max_batch, tiles)| {
                let blocks = ("BLOCKS", m.blocks);
                let before = [(1, x.0), (2, x.1), (3, &self.s.tiles)];
                let bufs = [(1, &m.codes), (2, &m.scales), (3, &self.s.tiles), (5, y)];
                Shape {
                    max_batch,
                    tile: tiles * 16,
                    shared: 1,
                    before: Some((
                        self.stage(Kernel::Tiles, &[blocks], &[x_stride, 0, 0, 0], &before),
                        m.blocks.div_ceil(64),
                    )),
                    stage: self.stage(Kernel::MatMulUnits, &[("TILES", tiles), ("PARTS", 2), blocks], &params, &bufs),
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
            ("EPS_F", eps.to_bits()),
        ];
        let mut bufs = vec![(1, h), (2, &s.xq), (3, &s.xs), (4, pre)];
        if y.is_some() {
            bufs.push((5, &s.y));
        }
        bufs.extend(post.map(|b| (6, b)));
        bufs.extend(xf.map(|b| (7, b)));
        let params = [self.cfg.hidden as u32, y.map_or(0, |y| y.0), self.cfg.hidden as u32 / 32, 0];
        Op {
            label: "norm",
            dims: Dims::TokensBy(1),
            scan: None,
            shapes: single(self.stage(Kernel::Norm, &defs, &params, &bufs)),
        }
    }

    fn swiglu(&self, ffn: usize) -> Op {
        let s = &self.s;
        let stride = (ffn as u32 / 32).next_multiple_of(64);
        Op {
            label: "swiglu",
            dims: Dims::ByTokens(ffn.div_ceil(2048) as u32),
            scan: None,
            shapes: single(self.stage(
                Kernel::SwiGlu,
                &[],
                &[ffn as u32, 2 * ffn as u32, stride, 0],
                &[(1, &s.y), (2, &s.xq), (3, &s.xs)],
            )),
        }
    }

    /// Norms, rotary embedding and cache write. `heads == 0` handles keys and values only.
    #[allow(clippy::too_many_arguments)]
    fn heads(&self, c: &Cache, norms: &Buf, heads: u32, kv_heads: u32, y_stride: u32, rope: u32, eps: f32) -> Op {
        let s = &self.s;
        let levels = if self.kv == KvPrecision::Q4 { 7.0f32 } else { 127.0 };
        Op {
            label: "rope+kv",
            dims: Dims::TokensBy(heads + kv_heads),
            scan: None,
            shapes: single(self.stage(
                Kernel::Heads,
                &[("KV_BITS", self.kv.bits()), ("KV_LEVELS_F", levels.to_bits()), ("EPS_F", eps.to_bits())],
                &[y_stride, heads, kv_heads, c.slots as u32, heads * 128, rope, 0, 0],
                &[(1, &s.y), (2, norms), (3, &s.rope), (4, &s.state), (5, &s.q), (6, &c.k), (7, &c.v)],
            )),
        }
    }

    fn attention(&self, c: &Cache, heads: u32, kv_heads: u32, window: u32, gate: Option<(u32, u32)>, block: u32) -> Op {
        let s = &self.s;
        let (y_stride, gate_offset) = gate.unwrap_or_default();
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
                    ("KV_BITS", self.kv.bits()),
                    ("GATE", gate.is_some() as u32),
                    ("CAUSAL", (block == 0) as u32),
                    ("BLOCK", block),
                    ("COMBINE", combine as u32),
                    ("SPLIT", split as u32),
                    ("TOKENS", tokens),
                ],
                &[heads, kv_heads, c.slots as u32, window, heads * 4, y_stride, gate_offset, 0],
                &bufs,
            )
        };
        let units = (self.gpu.matrix_units && block == 0).then(|| {
            let params = [heads, kv_heads, c.slots as u32, window, 0, 0, 0, 0];
            let kv = ("KV_BITS", self.kv.bits());
            let tiles = [(5, &s.query_tiles), (6, &s.key_tiles), (7, &s.value_tiles)];
            [
                self.stage(
                    Kernel::AttentionTiles,
                    &[kv, ("QUERIES", 0)],
                    &params,
                    &[(2, &c.k), (3, &c.v), (4, &s.state), tiles[1], tiles[2]],
                ),
                self.stage(Kernel::AttentionTiles, &[kv, ("QUERIES", 1)], &params, &[(1, &s.q), tiles[0]]),
                self.stage(
                    Kernel::AttentionUnits,
                    &[("TILES", ATTENTION_TILES), ("PARTS", ATTENTION_PARTS)],
                    &params,
                    &[(4, &s.state), tiles[0], tiles[1], tiles[2], (8, &s.parts)],
                ),
            ]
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
                window,
                slots: c.slots as u32,
            }),
        }
    }

    /// (Re)build every op list. Runs at load and whenever the caches are reallocated.
    fn build(&mut self) {
        let mut g = Graph::default();
        let (s, c) = (&self.s, &self.cfg);
        let hidden = c.hidden as u32;
        let x = (&s.xq, &s.xs);
        let hb = hidden / 32;
        let all = |m: &Matrix| 0..m.groups;
        let ffn_blocks = |ffn: usize| (ffn as u32 / 32).next_multiple_of(64);

        // --- target -------------------------------------------------------------------
        let high = self.head.high.as_ref().expect("the head is 6-bit");
        let embed = |draft: Option<u32>| Op {
            label: "embed",
            dims: Dims::TokensBy(1),
            scan: None,
            shapes: single(self.stage(
                Kernel::Embed,
                &[("DRAFT", draft.is_some() as u32)],
                &[self.head.blocks, draft.unwrap_or(0), 0, 0],
                &[(1, &self.head.codes), (2, &self.head.scales), (3, high), (4, &s.state), (5, &s.h)],
            )),
        };
        g.target.push(embed(None));
        g.target.push(self.norm(None, &s.h, &self.layers[0].attn_norm, None, c.norm_eps));
        for (il, l) in self.layers.iter().enumerate() {
            let y_stride = l.input.groups * 32;
            g.target.push(self.matmul("in proj", &l.input, all(&l.input), x, hb, &s.y, None));
            match &self.caches[il] {
                Err(ring) => {
                    g.target.push(Op {
                        label: "conv",
                        dims: Dims::TokensBy(1),
                        scan: None,
                        shapes: single(self.stage(
                            Kernel::Conv,
                            &[("TAPS", c.conv_kernel as u32)],
                            &[hidden, y_stride, hb, CONV_SLOTS as u32],
                            &[(1, &s.y), (2, &s.xq), (3, &s.xs), (4, ring), (5, &l.extra), (6, &s.state)],
                        )),
                    });
                    g.lasting = g.target.len();
                }
                Ok(cache) => {
                    let (h, kvh) = (c.attn.heads as u32, c.attn.kv_heads as u32);
                    let full = l.kind == LayerKind::Full;
                    let window = if full { u32::MAX } else { c.sliding_window as u32 };
                    g.target.push(self.heads(cache, &l.extra, h, kvh, y_stride, !full as u32, c.norm_eps));
                    g.lasting = g.target.len();
                    let gate = Some((y_stride, (h + 2 * kvh) * 128));
                    g.target.push(self.attention(cache, h, kvh, window, gate, 0));
                }
            }
            g.target.push(self.matmul("out proj", &l.output, all(&l.output), x, hb, &s.y, None));
            g.target.push(self.norm(Some((hidden, Some(&l.post_attn))), &s.h, &l.ffn_norm, None, c.norm_eps));
            g.target.push(self.matmul("ffn up", &l.gate_up, all(&l.gate_up), x, hb, &s.y, None));
            g.target.push(self.swiglu(c.ffn));
            g.target.push(self.matmul("ffn down", &l.down, all(&l.down), x, ffn_blocks(c.ffn), &s.y, None));
            // The last layer's update is fused with the output norm, which lives in the head lists.
            if let Some(next) = self.layers.get(il + 1) {
                let post = Some((hidden, Some(&l.post_ffn)));
                g.target.push(self.norm(post, &s.h, &next.attn_norm, None, c.norm_eps));
                if let Some(d) = &self.draft
                    && let Some(slot) = d.cfg.target_layers.iter().position(|&t| t == il + 1)
                {
                    let op = Op {
                        label: "capture",
                        dims: Dims::TokensBy(1),
                        scan: None,
                        shapes: single(self.stage(
                            Kernel::Capture,
                            &[],
                            &[hidden, slot as u32 * hb, d.fc.blocks, 0],
                            &[(1, &s.h), (2, &d.feat_q), (3, &d.feat_s)],
                        )),
                    };
                    g.captures.push((g.target.len(), op));
                }
            }
        }

        // --- output rows --------------------------------------------------------------
        let last = self.layers.last().expect("the model has layers");
        let final_norm = |rows: u32| Op {
            label: "out norm",
            dims: Dims::Fixed(rows),
            scan: None,
            shapes: single(self.stage(
                Kernel::Norm,
                &[("ADD", 1), ("POST", 1), ("OUTF", 0), ("LAST", 1), ("EPS_F", c.norm_eps.to_bits())],
                &[hidden, hidden, hb, rows],
                &[
                    (1, &s.h), (2, &s.xq), (3, &s.xs), (4, &self.out_norm),
                    (5, &s.y), (6, &last.post_ffn), (8, &s.state),
                ],
            )),
        };
        let head = |seen| self.matmul("head", &self.head, all(&self.head), x, hb, &s.logits, Some(seen));
        let accept = |rows: u32| Op {
            label: "accept",
            dims: Dims::Fixed(1),
            scan: None,
            shapes: single(self.stage(
                Kernel::Accept,
                &[("ROWS", rows), ("OUT_RING", OUT_RING as u32)],
                &[rows, self.head.groups, 0, 0],
                &[(1, &s.best), (2, &s.state), (3, &s.out), (4, &s.steps), (5, &s.history)],
            )),
        };
        let topk = |k: u32| Op {
            label: "top-k",
            dims: Dims::TokensBy(1),
            scan: None,
            shapes: single(self.stage(
                Kernel::TopK,
                &[("TOPK", k)],
                &[self.head.groups, c.vocab as u32, 0, 0],
                &[(1, &s.logits), (2, &s.best), (3, &s.cand)],
            )),
        };
        g.head_one = vec![final_norm(1), head(&s.seen)];
        g.accept_one = vec![accept(1)];
        g.sample_topk = vec![topk(TOP_K as u32)];

        // --- drafter ------------------------------------------------------------------
        if let Some(d) = &self.draft {
            let block = d.cfg.block as u32;
            g.head_block = vec![final_norm(block), head(&s.seen)];
            g.accept_block = vec![accept(block)];
            let (h, kvh) = (d.cfg.attn.heads as u32, d.cfg.attn.kv_heads as u32);
            let eps = d.cfg.norm_eps;

            // Verified tokens: fuse the captured layers, then write each layer's keys and values.
            g.inject.push(self.matmul("draft fc", &d.fc, all(&d.fc), (&d.feat_q, &d.feat_s), d.fc.blocks, &s.y, None));
            g.inject.push(self.norm(None, &s.y, &d.fc_norm, None, eps));
            for (l, cache) in d.layers.iter().zip(&self.draft_caches) {
                let kv_groups = h * 4..(h + 2 * kvh) * 4;
                g.inject.push(self.matmul("draft kv", &l.qkv, kv_groups, x, hb, &s.y, None));
                g.inject.push(self.heads(cache, &l.qk_norm, 0, kvh, 2 * kvh * 128, 2, eps));
            }

            let copy = |search: u32, bufs: &[(u32, &Buf)]| {
                let defs = [("SEARCH", search), ("BLOCK", block), ("SHORTEST", SHORTEST_COPY)];
                Op {
                    label: "copy search",
                    dims: if search == 1 { Dims::Reach(256) } else { Dims::Fixed(1) },
                    scan: None,
                    shapes: single(self.stage(Kernel::Copy, &defs, &[], bufs)),
                }
            };
            let find = [(0, &s.state), (1, &s.history), (2, &s.found)];
            g.copy = vec![copy(1, &find), copy(0, &[&find[..], &[(3, &s.plan), (4, &s.sizes)]].concat())];

            // The block itself.
            let conv = |side: u32, base: &Buf, pre: Option<&Buf>| {
                let mut bufs = vec![(2, &d.dynamic), (3, base), (4, &s.xq), (5, &s.xs)];
                bufs.push((1, if side == 0 { &d.xf } else { &s.y }));
                if let Some(pre) = pre {
                    bufs.extend([(6, &s.h), (7, pre), (8, &d.xf)]);
                }
                Op {
                    label: "draft conv",
                    dims: Dims::TokensBy(1),
                    scan: None,
                    shapes: single(self.stage(
                        Kernel::DynConv,
                        &[("SIDE", side), ("EPS_F", eps.to_bits())],
                        &[hidden, hidden, hb, 512],
                        &bufs,
                    )),
                }
            };
            g.draft.push(embed(Some(d.cfg.mask_token)));
            g.draft.push(self.norm(None, &s.h, &d.layers[0].attn_norm, Some(&d.xf), eps));
            for (il, (l, cache)) in d.layers.iter().zip(&self.draft_caches).enumerate() {
                let dynamic = |m| self.matmul("draft dyn", m, all(m), x, hb, &d.dynamic, None);
                g.draft.push(dynamic(&l.attn_conv));
                g.draft.push(conv(0, &l.attn_base, None));
                g.draft.push(self.matmul("draft qkv", &l.qkv, all(&l.qkv), x, hb, &s.y, None));
                g.draft.push(self.heads(cache, &l.qk_norm, h, kvh, l.qkv.groups * 32, 2, eps));
                g.draft.push(self.attention(cache, h, kvh, u32::MAX, None, block));
                g.draft.push(self.matmul("draft out", &l.output, all(&l.output), x, hb, &s.y, None));
                g.draft.push(conv(1, &l.attn_base, Some(&l.ffn_norm)));
                g.draft.push(dynamic(&l.ffn_conv));
                g.draft.push(conv(0, &l.ffn_base, None));
                g.draft.push(self.matmul("draft up", &l.gate_up, all(&l.gate_up), x, hb, &s.y, None));
                g.draft.push(self.swiglu(d.cfg.ffn));
                g.draft.push(self.matmul("draft down", &l.down, all(&l.down), x, ffn_blocks(d.cfg.ffn), &s.y, None));
                let next = d.layers.get(il + 1).map_or(&d.out_norm, |n| &n.attn_norm);
                g.draft.push(conv(1, &l.ffn_base, Some(next)));
            }
            g.draft.push(head(&s.no_seen));
            g.draft.push(self.matmul("draft gate", &d.gate, all(&d.gate), x, hb, &d.sel_gate, None));
            g.draft.push(topk(d.cfg.top_k as u32));
            g.draft.push(Op {
                label: "select",
                dims: Dims::Fixed(block - 1),
                scan: None,
                shapes: single(self.stage(
                    Kernel::Select,
                    &[],
                    &[],
                    &[(0, &d.pred), (1, &d.succ), (2, &d.sel_gate), (3, &s.cand), (4, &s.state), (5, &d.score)],
                )),
            });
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
        self.graph = g;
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
            Pass::Decode | Pass::DecodeSample => {
                target(g, &mut seq, 1, g.target.len());
                add(&mut seq, &g.head_one, 1);
                add(&mut seq, &g.inject, 1);
                add(&mut seq, if what == Pass::Decode { &g.accept_one } else { &g.sample_topk }, 1);
            }
            Pass::Draft => add(&mut seq, &g.draft, block),
            Pass::Speculate | Pass::SpeculateSample => {
                if !self.copying {
                    add(&mut seq, &g.draft, block);
                }
                target(g, &mut seq, block, g.target.len());
                add(&mut seq, &g.head_block, block);
                add(&mut seq, &g.inject, block);
                add(&mut seq, if what == Pass::Speculate { &g.accept_block } else { &g.sample_topk }, block);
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
        let copying = self.copying && matches!(what, Pass::Speculate | Pass::SpeculateSample);
        if copying {
            self.plan_draft(reach);
        }
        let mut pass = enc.begin_compute_pass(&Default::default());
        if copying {
            for op in &g.copy {
                op.record(&mut pass, 1, reach);
                mark(&mut pass, op.label);
            }
            let mut i = 0;
            for op in &g.draft {
                op.steps(block, reach, |stage, _| {
                    stage.dispatch_sized(&mut pass, &self.s.sizes, i);
                    i += 1;
                });
                mark(&mut pass, op.label);
            }
        }
        for (op, t) in &seq {
            op.record(&mut pass, *t, reach);
            mark(&mut pass, op.label);
        }
    }

    /// Upload the sizes of the drafter's dispatches when they changed. Takes effect with the next
    /// submission, so steps that are already queued keep theirs.
    fn plan_draft(&self, reach: u32) {
        let mut plan: Vec<[u32; 3]> = vec![];
        for op in &self.graph.draft {
            op.steps(self.block() as u32, reach, |_, size| plan.push(size));
        }
        assert!(plan.len() <= MAX_DRAFT_STEPS);
        let mut last = self.planned.lock().unwrap();
        if *last != plan {
            self.gpu.queue.write_buffer(self.s.plan.raw(), 0, bytemuck::cast_slice(&plan));
            *last = plan;
        }
    }

    /// Research hook: run the target on `n` tokens up to the scan of attention layer `il` and
    /// return that layer's rotated queries, `[token][head][128]`.
    #[doc(hidden)]
    pub fn queries(&self, il: usize, n: usize) -> Result<Vec<f32>> {
        let nth = self.layers[..il].iter().filter(|l| l.kind != LayerKind::Conv).count();
        let mut scans = self.graph.target.iter().enumerate().filter(|(_, o)| o.label == "attention");
        let end = scans.nth(nth).expect("an attention layer").0;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let mut pass = enc.begin_compute_pass(&Default::default());
        for op in &self.graph.target[..end] {
            op.record(&mut pass, n as u32, self.reach as u32);
        }
        drop(pass);
        self.gpu.queue.submit([enc.finish()]);
        let raw = self.read(self.s.q.raw(), 0, (n * self.cfg.attn.heads * 128 * 4) as u64)?;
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
        let q = &self.gpu.queue;
        q.write_buffer(self.s.state.raw(), 0, bytemuck::bytes_of(&head));
        q.write_buffer(self.s.state.raw(), 32, bytemuck::cast_slice(tokens));
        self.write_history(head.past as usize, tokens);
    }

    /// Note which tokens stand at the positions from `at`, for drafts copied from earlier text.
    pub(crate) fn write_history(&self, at: usize, tokens: &[u32]) {
        self.gpu.queue.write_buffer(self.s.history.raw(), at as u64 * 4, bytemuck::cast_slice(tokens));
    }

    /// Choose which tokens the repetition penalty applies to.
    pub fn write_seen(&self, mask: &[u32]) {
        self.gpu.queue.write_buffer(self.s.seen.raw(), 0, bytemuck::cast_slice(mask));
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
            .collect()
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
    fn load(gpu: &Arc<Gpu>, g: &Gguf, target: &ModelConfig) -> Result<Self> {
        let cfg = DraftConfig::from_gguf(g, target)?;
        ensure!(
            cfg.conv_kernel == 2 && cfg.conv_group == 16 && cfg.rank == 256 && cfg.top_k == 16,
            "this DFlash 2 drafter uses a layout KVLM does not know"
        );
        let w = MemKind::DraftWeights;
        let stack = |names: &[String]| weights::q4_stack(gpu, w, g, names);
        let one = |n: String| weights::floats(gpu, w, g, &[n]);
        let layers = (0..cfg.layers)
            .map(|il| {
                let n = |s: &str| format!("blk.{il}.{s}.weight");
                Ok(DraftLayer {
                    qkv: stack(&[n("attn_q"), n("attn_k"), n("attn_v")])?,
                    output: stack(&[n("attn_output")])?,
                    gate_up: stack(&[n("ffn_gate"), n("ffn_up")])?,
                    down: stack(&[n("ffn_down")])?,
                    attn_conv: stack(&[n("attn_conv_proj")])?,
                    ffn_conv: stack(&[n("ffn_conv_proj")])?,
                    attn_norm: one(n("attn_norm"))?,
                    ffn_norm: one(n("ffn_norm"))?,
                    qk_norm: weights::floats(gpu, w, g, &[n("attn_q_norm"), n("attn_k_norm")])?,
                    attn_base: one(format!("blk.{il}.attn_conv_base"))?,
                    ffn_base: one(format!("blk.{il}.ffn_conv_base"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let fc = stack(&["fc.weight".into()])?;
        let sc = |label: &str, bytes: usize| gpu.storage(MemKind::Scratch, label, bytes as u64);
        let block = cfg.block.next_multiple_of(TILE as usize);
        Ok(Self {
            fc_norm: one("enc.output_norm.weight".into())?,
            out_norm: one("output_norm.weight".into())?,
            gate: stack(&["selector_hidden.weight".into()])?,
            pred: weights::q8_table(gpu, w, g, "selector_predecessor.weight")?,
            succ: weights::q8_table(gpu, w, g, "selector_successor.weight")?,
            feat_q: sc("features", MAX_BATCH * fc.blocks as usize * 32),
            feat_s: sc("feature scales", MAX_BATCH * fc.blocks as usize * 4),
            xf: sc("draft input", block * cfg.hidden * 4),
            dynamic: sc("conv weights", block * 512 * 4),
            sel_gate: sc("selector gate", block * 256 * 4),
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


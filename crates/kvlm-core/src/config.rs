//! Typed hyper-parameters, validated once at load time.

use crate::gguf::{Gguf, Value};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashSet;

/// What a decoder layer does with its normalised input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated causal depthwise convolution. Its state is the last `kernel - 1` inputs.
    Conv,
    /// Attention over the whole context.
    Full,
    /// Attention over the last `sliding_window` tokens.
    Sliding,
}

/// Shape of an attention block, shared by the target and the drafter.
#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

/// The curve of the gated feed-forward layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    /// The tanh approximation, as Gemma uses it.
    Gelu,
}

/// Sigmoid gates on the output of attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    None,
    /// One for each head.
    Head,
    /// One for each value.
    Value,
}

/// Architectures (`general.architecture`) whose layers KVLM knows.
pub const ARCHITECTURES: [&str; 7] = ["lfm3", "llama", "mistral3", "qwen3", "gemma3", "muse-glimmer", "loopres"];

/// The loop of a LoopRes model (arXiv 2611.31094): Qwen3, but the layers from `first` to before
/// `last` run `steps` times, in `blocks` blocks. Each half of such a layer adds its output to the
/// sum of its block, and its input is a weighted average of the sums so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loop {
    pub first: usize,
    pub last: usize,
    pub steps: usize,
    pub blocks: usize,
}

/// One of those averages. The output of the layers before the loop is always part of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopRead {
    /// Step and block of the other sums it covers.
    pub sums: Vec<(usize, usize)>,
    /// Whether the last of them is the unfinished one of its own block.
    pub unfinished: bool,
}

impl Loop {
    fn core(&self) -> usize {
        self.last - self.first
    }
    /// How many more passes through a layer there are than layers.
    pub fn extra(&self) -> usize {
        self.core() * (self.steps - 1)
    }
    /// Two for each pass through a layer in the loop, and one for the output.
    pub fn reads(&self) -> usize {
        self.core() * self.steps * 2 + 1
    }
    /// The step and the block of a pass, and whether it starts the block. `il` counts passes.
    pub fn place(&self, il: usize) -> Option<(usize, usize, bool)> {
        let n = il.checked_sub(self.first).filter(|&n| n < self.core() * self.steps)?;
        let (i, size) = (n % self.core(), self.core() / self.blocks);
        Some((n / self.core(), i / size, i % size == 0))
    }
    /// Before the attention or the feed-forward half of a pass, or after the last one.
    pub fn read(&self, n: usize) -> LoopRead {
        let (step, block, unfinished) = match self.place(self.first + n / 2) {
            Some((step, block, starts)) => (step, block, !starts || n % 2 == 1),
            None => (self.steps - 1, self.blocks, false),
        };
        let mut sums: Vec<_> = step.checked_sub(1).into_iter().flat_map(|s| (0..self.blocks).map(move |b| (s, b))).collect();
        sums.extend((0..block + unfinished as usize).map(|b| (step, b)));
        LoopRead { sums, unfinished }
    }
}

/// A decoder-only model: attention or convolution, then a gated feed-forward layer.
///
/// The families differ in a few switches. Most are read off the tensors in the file.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub arch: String,
    pub name: String,
    pub hidden: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub norm_eps: f32,
    /// The same for the norms on the output of attention and of the feed-forward layer.
    pub post_norm_eps: f32,
    pub max_context: usize,
    pub attn: AttnShape,
    /// 0 when no layer is [`LayerKind::Sliding`].
    pub sliding_window: usize,
    /// 0 when no layer is [`LayerKind::Conv`].
    pub conv_kernel: usize,
    /// Rotary angle per pair of a head's values, for full and for sliding attention.
    pub rope: Vec<f32>,
    pub rope_sliding: Vec<f32>,
    pub activation: Activation,
    /// Factor on the token embeddings.
    pub embed_scale: f32,
    /// Each embedding is divided by its root mean square.
    pub embed_norm: bool,
    /// Factor on the output, and the height at which a tanh flattens it, or 0.
    pub logit_scale: f32,
    pub logit_cap: f32,
    /// Queries and keys are normalised per head.
    pub qk_norm: bool,
    pub gate: Gate,
    /// The output of each layer is normalised before it is added.
    pub post_norm: bool,
    /// The queries and keys of Llama files pair neighbouring values for the rotary embedding,
    /// everyone else's pair `i` with `i + head_dim / 2`. Rows are put in the second order.
    pub rope_neighbours: bool,
    /// The output matrix: the embedding table, or one of its own.
    pub head: &'static str,
    /// One for each pass, so with a loop more than the file has.
    pub layers: Vec<LayerKind>,
    pub looped: Option<Loop>,
}

impl ModelConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or_default().to_owned();
        ensure!(
            ARCHITECTURES.contains(&arch.as_str()),
            "KVLM cannot run architecture '{arch}' yet. It runs {}",
            ARCHITECTURES.join(", ")
        );
        let key = |k: &str| format!("{arch}.{k}");
        let has = |t: &str| g.tensors.contains_key(t);
        let opt = |k: &str| g.meta.get(&key(k));
        let float = |k: &str| opt(k).and_then(Value::as_f32);
        ensure!(opt("expert_count").and_then(Value::as_usize).unwrap_or(0) == 0, "KVLM cannot run mixtures of experts yet");

        let n_layers = g.usize(&key("block_count"))?;
        let hidden = g.usize(&key("embedding_length"))?;
        let heads = g.usize(&key("attention.head_count"))?;
        // A single number, or one per layer where 0 stands for a convolution.
        let kv: Vec<usize> = match opt("attention.head_count_kv") {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_usize).collect(),
            Some(v) => vec![v.as_usize().context("head_count_kv is not a number")?; n_layers],
            None => vec![heads; n_layers],
        };
        let window = opt("attention.sliding_window").and_then(Value::as_usize).unwrap_or(0);
        let sliding: Vec<bool> = match opt("attention.sliding_window_pattern") {
            _ if window == 0 => vec![false; n_layers],
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_bool).collect(),
            // Every so many layers, one sees the whole context.
            Some(v) => (1..=n_layers).map(|i| i % v.as_usize().unwrap_or(1).max(1) != 0).collect(),
            None if arch == "gemma3" => (1..=n_layers).map(|i| i % 6 != 0).collect(),
            None => vec![true; n_layers],
        };
        ensure!(kv.len() == n_layers && sliding.len() == n_layers, "per-layer lists do not match the layer count");
        let mut layers: Vec<_> = kv
            .iter()
            .zip(&sliding)
            .map(|(&kv, &sliding)| match (kv, sliding) {
                (0, _) => LayerKind::Conv,
                (_, true) => LayerKind::Sliding,
                _ => LayerKind::Full,
            })
            .collect();
        let looped = if arch == "loopres" {
            let number = |k: &str| g.usize(&key(k));
            let l = Loop { first: number("loop.first")?, last: number("loop.last")?, steps: number("loop.steps")?, blocks: number("loop.blocks")? };
            ensure!(
                hidden == 2048 && l.first > 0 && l.first < l.last && l.last < n_layers && l.steps > 0
                    && (1..=4).contains(&l.blocks) && l.core() % l.blocks == 0 && !layers.contains(&LayerKind::Conv),
                "KVLM does not know this kind of loop"
            );
            layers.resize(n_layers + l.extra(), LayerKind::Full);
            Some(l)
        } else {
            None
        };

        let attn = AttnShape {
            heads,
            kv_heads: kv.iter().copied().max().unwrap_or(0),
            head_dim: opt("attention.key_length").and_then(Value::as_usize).unwrap_or(hidden / heads.max(1)),
        };
        attn.validate()?;
        let mut max_context = g.usize(&key("context_length"))?;
        let base = float("rope.freq_base").or(float("rope.global.freq_base")).unwrap_or(10000.0);
        let base_sliding = float("rope.freq_base_swa").or(float("rope.local.freq_base")).unwrap_or(match arch.as_str() {
            "gemma3" => 10000.0,
            _ => base,
        });
        let factors = if has("rope_freqs.weight") {
            Some(g.tensor_f32("rope_freqs.weight")?)
        } else {
            let (factors, limit) = rope_factors(&arch, g, base, attn.head_dim)?;
            max_context = max_context.min(limit);
            factors
        };

        let muse = arch == "muse-glimmer";
        let norm_eps = g.f32(&key("attention.layer_norm_rms_epsilon"))?;
        let gate = match g.tensors.iter().find(|(n, _)| n.starts_with("blk.") && n.ends_with("attn_gate.weight")) {
            None => Gate::None,
            Some((_, t)) if t.rows == heads => Gate::Head,
            Some((_, t)) if t.rows == heads * attn.head_dim => Gate::Value,
            Some((n, t)) => anyhow::bail!("{n} has {} rows, neither one per head nor one per value", t.rows),
        };
        let cfg = Self {
            name: g.meta.get("general.name").and_then(Value::as_str).unwrap_or(&arch).to_owned(),
            hidden,
            ffn: g.usize(&key("feed_forward_length"))?,
            vocab: g.tensor("token_embd.weight")?.0.rows,
            norm_eps,
            post_norm_eps: if muse { 1e-8 } else { norm_eps },
            max_context,
            attn,
            sliding_window: if sliding.contains(&true) { window } else { 0 },
            conv_kernel: if kv.contains(&0) { g.usize(&key("shortconv.l_cache"))? } else { 0 },
            // Muse Glimmer tells positions apart only within the sliding window.
            rope: if muse { vec![0.0; attn.head_dim / 2] } else { rope_freqs(base, attn.head_dim, factors.as_deref()) },
            rope_sliding: rope_freqs(base_sliding, attn.head_dim, None),
            activation: if arch == "gemma3" { Activation::Gelu } else { Activation::Silu },
            embed_scale: if arch == "gemma3" { (hidden as f32).sqrt() } else { 1.0 },
            embed_norm: muse,
            logit_scale: float("logit_scale").filter(|_| muse).unwrap_or(1.0),
            logit_cap: float("final_logit_softcapping").filter(|_| muse).unwrap_or(0.0),
            qk_norm: has_any(g, "attn_q_norm.weight"),
            gate,
            post_norm: has("blk.0.post_ffw_norm.weight"),
            rope_neighbours: matches!(arch.as_str(), "llama" | "mistral3" | "muse-glimmer"),
            head: if has("output.weight") { "output.weight" } else { "token_embd.weight" },
            layers,
            looped,
            arch,
        };
        ensure!(cfg.hidden % 32 == 0 && cfg.ffn % 32 == 0, "layer widths must be multiples of 32");
        cfg.check_tensors(g)?;
        Ok(cfg)
    }

    /// The row in the file that becomes row `r` of the queries or keys. The kernels turn values `i`
    /// and `i + d / 2` of a head together. Where a model pairs neighbours instead, its rows are put
    /// in that order. A norm for queries or keys has the same factor for all of a pair's values.
    pub fn paired_row(&self, r: usize) -> usize {
        let d = self.attn.head_dim;
        match (self.rope_neighbours, r % d) {
            (false, _) => r,
            (true, i) if i < d / 2 => r - i + i * 2,
            (true, i) => r - i + (i - d / 2) * 2 + 1,
        }
    }

    /// The layer in the file that a pass runs.
    pub fn stored(&self, il: usize) -> usize {
        match &self.looped {
            Some(l) if il >= l.first => match l.place(il) {
                Some(_) => l.first + (il - l.first) % l.core(),
                None => il - l.extra(),
            },
            _ => il,
        }
    }

    /// The matrices and vectors a layer consists of.
    pub fn layer_tensors(&self, il: usize) -> Vec<String> {
        let mut names = vec!["attn_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"];
        if self.layers[il] == LayerKind::Conv {
            names.extend(["shortconv.in_proj", "shortconv.out_proj", "shortconv.conv"]);
        } else {
            names.extend(["attn_q", "attn_k", "attn_v", "attn_output"]);
            names.extend(if self.qk_norm { &["attn_q_norm", "attn_k_norm"][..] } else { &[] });
            names.extend(if self.gate != Gate::None { &["attn_gate"][..] } else { &[] });
        }
        names.extend(if self.post_norm { &["post_attention_norm", "post_ffw_norm"][..] } else { &[] });
        names.iter().map(|n| format!("blk.{}.{n}.weight", self.stored(il))).collect()
    }

    /// Refuse a file with tensors KVLM would ignore, such as biases or experts. Running it
    /// anyway would give wrong answers without a word.
    fn check_tensors(&self, g: &Gguf) -> Result<()> {
        let mut known: HashSet<String> = (0..self.layers.len()).flat_map(|il| self.layer_tensors(il)).collect();
        if let Some(missing) = known.iter().find(|n| !g.tensors.contains_key(*n)) {
            anyhow::bail!("this file has no tensor {missing}");
        }
        known.extend(self.looped.iter().flat_map(|_| ["loop_query.weight", "loop_bias.weight"].map(String::from)));
        known.extend(["token_embd.weight", "output.weight", "output_norm.weight", "rope_freqs.weight"].map(String::from));
        // `v.` and `mm.` belong to the image encoder, which text does not need.
        let ignored = |n: &str| n.starts_with("v.") || n.starts_with("mm.");
        match g.tensors.keys().filter(|n| !known.contains(*n) && !ignored(n)).min() {
            Some(n) => anyhow::bail!("KVLM does not know what to do with tensor {n} of this {} model", self.arch),
            None => Ok(()),
        }
    }
}

fn has_any(g: &Gguf, suffix: &str) -> bool {
    g.tensors.keys().any(|n| n.starts_with("blk.") && n.ends_with(suffix))
}

/// Rotary angles per pair: `1 / (base^(2i/d) * factor)`.
pub fn rope_freqs(base: f32, head_dim: usize, factors: Option<&[f32]>) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| {
            let f = factors.map_or(1.0, |f| f[i]);
            1.0 / (base.powf(2.0 * i as f32 / head_dim as f32) * f)
        })
        .collect()
}

/// What stretches the rotary embedding beyond the context a model was first trained on, as one
/// factor per pair of values, and the longest context for which that is all there is to it.
fn rope_factors(arch: &str, g: &Gguf, base: f32, head_dim: usize) -> Result<(Option<Vec<f32>>, usize)> {
    let get = |k: &str| g.meta.get(&format!("{arch}.{k}"));
    let float = |k: &str| get(k).and_then(Value::as_f32);
    let pairs = head_dim / 2;
    let factor = float("rope.scaling.factor").unwrap_or(1.0);
    match get("rope.scaling.type").and_then(Value::as_str) {
        _ if factor == 1.0 => Ok((None, usize::MAX)),
        None | Some("linear") => Ok((Some(vec![factor; pairs]), usize::MAX)),
        // YaRN (arXiv 2309.00071): pairs that turn often within the original context keep their
        // speed, those that hardly turn are slowed down, with a ramp in between.
        Some("yarn") => {
            let original = get("rope.scaling.original_context_length").and_then(Value::as_usize);
            let original = original.context("the file does not say what context YaRN extends")?;
            let pair_with_turns = |turns: f32| {
                let per_turn = original as f32 / (turns * std::f32::consts::TAU);
                head_dim as f32 * per_turn.ln() / (2.0 * base.ln())
            };
            let fast = float("rope.scaling.yarn_beta_fast").unwrap_or(32.0);
            let slow = float("rope.scaling.yarn_beta_slow").unwrap_or(1.0);
            let first = pair_with_turns(fast).floor().max(0.0);
            let last = pair_with_turns(slow).ceil().min(head_dim as f32 - 1.0);
            let factors = (0..pairs).map(|i| {
                let slowed = ((i as f32 - first) / (last - first).max(0.001)).clamp(0.0, 1.0);
                1.0 / (slowed / factor + (1.0 - slowed))
            });
            // Ministral 3 also sharpens attention, but only past the original context.
            let limit = if get("attention.temperature_scale").is_some() { original } else { usize::MAX };
            Ok((Some(factors.collect()), limit))
        }
        Some(other) => anyhow::bail!("KVLM does not know the rotary scaling '{other}'"),
    }
}

impl AttnShape {
    fn validate(&self) -> Result<()> {
        ensure!(self.kv_heads > 0 && self.heads % self.kv_heads == 0, "heads must be a multiple of KV heads");
        ensure!(
            matches!(self.head_dim, 32 | 64 | 96 | 128 | 160 | 192 | 256),
            "KVLM's attention kernels cannot handle heads of {} values",
            self.head_dim
        );
        Ok(())
    }
}

/// How the places of a drafted block learn about each other, besides attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixing {
    /// DFlash 2: convolutions around both halves of a layer, then a score for pairs of tokens.
    Convolutions,
    /// DSpine: each place sends a message to the next after every layer, and attention looks back only.
    Bridge,
}

/// A drafter that proposes a whole block at once.
#[derive(Clone, Debug)]
pub struct DraftConfig {
    pub hidden: usize,
    pub ffn: usize,
    pub layers: usize,
    pub norm_eps: f32,
    pub attn: AttnShape,
    pub rope_base: f32,
    /// How far back the drafter looks.
    pub window: Option<usize>,
    /// Tokens per block, including the already verified anchor.
    pub block: usize,
    pub mixing: Mixing,
    /// Zero without convolutions.
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub rank: usize,
    pub top_k: usize,
    /// Target layers whose *input* conditions the drafter.
    pub target_layers: Vec<usize>,
    pub mask_token: u32,
}

impl DraftConfig {
    pub fn from_gguf(g: &Gguf, target: &ModelConfig) -> Result<Self> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or_default();
        let mixing = match arch {
            "dflash" => Mixing::Convolutions,
            "dspine" => Mixing::Bridge,
            _ => bail!("the draft file has architecture '{arch}', expected 'dflash' or 'dspine'"),
        };
        let convolutions = mixing == Mixing::Convolutions;
        ensure!(
            !convolutions || g.tensors.contains_key("selector_hidden.weight"),
            "this is a DFlash 1 drafter; KVLM needs DFlash 2"
        );
        let u = |k: &str| g.usize(&format!("{arch}.{k}"));
        let only = |k: &str| if convolutions { u(k) } else { Ok(0) };
        let cfg = Self {
            hidden: u("embedding_length")?,
            ffn: u("feed_forward_length")?,
            layers: u("block_count")?,
            norm_eps: g.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))?,
            attn: AttnShape {
                heads: u("attention.head_count")?,
                kv_heads: u("attention.head_count_kv")?,
                head_dim: u("attention.key_length")?,
            },
            rope_base: g.f32(&format!("{arch}.rope.freq_base"))?,
            window: u("attention.sliding_window").ok().filter(|&w| w > 0),
            block: u("block_size")?,
            mixing,
            conv_kernel: only("conv_kernel_size")?,
            conv_group: only("conv_group_size")?,
            rank: only("selector_rank")?,
            top_k: u("selector_top_k")?,
            target_layers: g
                .get(&format!("{arch}.target_layers"))?
                .as_array()
                .context("target_layers is not a list")?
                .iter()
                .filter_map(Value::as_usize)
                .collect(),
            mask_token: g.usize("tokenizer.ggml.mask_token_id")? as u32,
        };
        ensure!(cfg.attn.head_dim == 128 && target.attn.head_dim == 128, "drafting needs heads of 128 values");
        ensure!(cfg.hidden == target.hidden, "drafter width {} does not match the model", cfg.hidden);
        ensure!(cfg.target_layers.iter().all(|&l| l < target.layers.len()), "drafter wants layers the model lacks");
        ensure!((2..=32).contains(&cfg.block), "unsupported draft block size {}", cfg.block);
        Ok(cfg)
    }
}

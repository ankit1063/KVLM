//! Typed hyper-parameters, validated once at load time.

use crate::gguf::{Gguf, Value};
use anyhow::{Context, Result, ensure};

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

/// LFM3 target model.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub name: String,
    pub hidden: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub norm_eps: f32,
    pub max_context: usize,
    pub attn: AttnShape,
    pub sliding_window: usize,
    pub conv_kernel: usize,
    pub rope_base: f32,
    pub rope_base_sliding: f32,
    pub layers: Vec<LayerKind>,
}

impl ModelConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or_default();
        ensure!(arch == "lfm3", "KVLM runs LFM3 models; this file has architecture '{arch}'");
        let key = |k: &str| format!("lfm3.{k}");
        let n_layers = g.usize(&key("block_count"))?;
        let kv = g.get(&key("attention.head_count_kv"))?.as_array().context("head_count_kv is not a list")?;
        let sliding = g.get(&key("attention.sliding_window_pattern"))?.as_array().context("missing window pattern")?;
        ensure!(kv.len() == n_layers && sliding.len() == n_layers, "per-layer lists do not match the layer count");
        let layers: Vec<_> = kv
            .iter()
            .zip(sliding)
            .map(|(kv, sw)| match (kv.as_usize(), sw.as_bool()) {
                (Some(0), _) => LayerKind::Conv,
                (_, Some(true)) => LayerKind::Sliding,
                _ => LayerKind::Full,
            })
            .collect();
        let cfg = Self {
            name: g.meta.get("general.name").and_then(Value::as_str).unwrap_or("LFM3").to_owned(),
            hidden: g.usize(&key("embedding_length"))?,
            ffn: g.usize(&key("feed_forward_length"))?,
            vocab: g.tensor("token_embd.weight")?.0.rows,
            norm_eps: g.f32(&key("attention.layer_norm_rms_epsilon"))?,
            max_context: g.usize(&key("context_length"))?,
            attn: AttnShape {
                heads: g.usize(&key("attention.head_count"))?,
                kv_heads: kv.iter().filter_map(Value::as_usize).max().unwrap_or(0),
                head_dim: g.usize(&key("attention.key_length"))?,
            },
            sliding_window: g.usize(&key("attention.sliding_window"))?,
            conv_kernel: g.usize(&key("shortconv.l_cache"))?,
            rope_base: g.f32(&key("rope.freq_base"))?,
            rope_base_sliding: g.f32(&key("rope.freq_base_swa"))?,
            layers,
        };
        cfg.attn.validate()?;
        ensure!(cfg.hidden % 32 == 0 && cfg.ffn % 32 == 0, "layer widths must be multiples of 32");
        Ok(cfg)
    }
}

impl AttnShape {
    fn validate(&self) -> Result<()> {
        ensure!(self.kv_heads > 0 && self.heads % self.kv_heads == 0, "heads must be a multiple of KV heads");
        ensure!(self.head_dim == 128, "KVLM's attention kernels need head_dim 128, got {}", self.head_dim);
        Ok(())
    }
}

/// DFlash 2 block-diffusion drafter.
#[derive(Clone, Debug)]
pub struct DraftConfig {
    pub hidden: usize,
    pub ffn: usize,
    pub layers: usize,
    pub norm_eps: f32,
    pub attn: AttnShape,
    pub rope_base: f32,
    /// Tokens per block, including the already verified anchor.
    pub block: usize,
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
        ensure!(arch == "dflash", "the draft file has architecture '{arch}', expected 'dflash'");
        ensure!(g.tensors.contains_key("selector_hidden.weight"), "this is a DFlash 1 drafter; KVLM needs DFlash 2");
        let u = |k: &str| g.usize(&format!("dflash.{k}"));
        let cfg = Self {
            hidden: u("embedding_length")?,
            ffn: u("feed_forward_length")?,
            layers: u("block_count")?,
            norm_eps: g.f32("dflash.attention.layer_norm_rms_epsilon")?,
            attn: AttnShape {
                heads: u("attention.head_count")?,
                kv_heads: u("attention.head_count_kv")?,
                head_dim: u("attention.key_length")?,
            },
            rope_base: g.f32("dflash.rope.freq_base")?,
            block: u("block_size")?,
            conv_kernel: u("conv_kernel_size")?,
            conv_group: u("conv_group_size")?,
            rank: u("selector_rank")?,
            top_k: u("selector_top_k")?,
            target_layers: g
                .get("dflash.target_layers")?
                .as_array()
                .context("target_layers is not a list")?
                .iter()
                .filter_map(Value::as_usize)
                .collect(),
            mask_token: g.usize("tokenizer.ggml.mask_token_id")? as u32,
        };
        cfg.attn.validate()?;
        ensure!(cfg.hidden == target.hidden, "drafter width {} does not match the model", cfg.hidden);
        ensure!(cfg.target_layers.iter().all(|&l| l < target.layers.len()), "drafter wants layers the model lacks");
        ensure!((2..=32).contains(&cfg.block), "unsupported draft block size {}", cfg.block);
        Ok(cfg)
    }
}

//! Turns drafters and LoopRes models published as `safetensors` into small GGUF files.
//!
//! Drafters come in half precision, several times as large as they have to be: a draft is only a
//! guess, which the model checks. Matrices go to 4 bits here, and the small ones to 8.

use crate::{
    config::Loop,
    gguf::{DType, Gguf, Value, dequantize},
};
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use serde_json::Value as Json;
use std::{collections::BTreeMap, fs::File, io::Write, path::Path};

/// A `safetensors` file: a JSON list of tensors, then their values.
struct SafeTensors {
    map: Mmap,
    list: Json,
    start: usize,
}

impl SafeTensors {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        // SAFETY: the file is only read, and nobody is expected to change it meanwhile.
        let map = unsafe { Mmap::map(&file)? };
        let size = map.get(..8).context("not a safetensors file")?.try_into().map(u64::from_le_bytes)? as usize;
        let list = map.get(8..8usize.saturating_add(size)).context("the list of tensors is cut off")?;
        let list = serde_json::from_slice(list).context("the list of tensors is damaged")?;
        Ok(Self { map, list, start: 8 + size })
    }

    /// The shape and all values of a tensor.
    fn get(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let t = self.list.get(name).with_context(|| format!("the file has no tensor {name}"))?;
        let number = |v: &Json| v.as_u64().map(|v| v as usize);
        let numbers = |key: &str| t[key].as_array().and_then(|v| v.iter().map(number).collect::<Option<Vec<_>>>());
        let (shape, at) = (numbers("shape").context("a tensor has no shape")?, numbers("data_offsets").context("a tensor has no place")?);
        ensure!(at.len() == 2, "{name}: damaged place");
        let data = self.start.checked_add(at[0]).zip(self.start.checked_add(at[1]));
        let data = data.and_then(|(a, b)| self.map.get(a..b)).with_context(|| format!("{name} is cut off"))?;
        let values: Vec<f32> = match t["dtype"].as_str() {
            Some("BF16") => data.par_chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            Some("F16") => data.par_chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            Some("F32") => data.par_chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            other => bail!("{name} has the type {other:?}, which KVLM does not read"),
        };
        ensure!(values.len() == shape.iter().product::<usize>(), "{name}: size and shape do not match");
        Ok((shape, values))
    }
}

/// The scale and the minimum (as a positive number below zero) that suit 32 weights best, for codes
/// from 0 to 15.
fn fit(v: &[f32]) -> (f32, f32) {
    let low = v.iter().fold(0f32, |m, &v| m.min(v));
    let high = v.iter().fold(0f32, |m, &v| m.max(v));
    if high == low {
        return (0.0, 0.0);
    }
    // Larger weights matter more.
    let mean = v.iter().map(|v| v * v).sum::<f32>() / v.len() as f32;
    let weight = |v: f32| (mean + v * v).sqrt();
    let mut best = ((high - low) / 15.0, -low, f32::MAX);
    for step in 0..24 {
        // Try slightly different scales, and for the codes each gives the best fit of a line.
        let back = (13.0 + step as f32 * 0.15) / (high - low);
        let (mut w, mut c, mut cc, mut x, mut cx) = (0f32, 0f32, 0f32, 0f32, 0f32);
        for &v in v {
            let (k, code) = (weight(v), ((v - low) * back).round().clamp(0.0, 15.0));
            w += k;
            c += k * code;
            cc += k * code * code;
            x += k * v;
            cx += k * code * v;
        }
        let det = w * cc - c * c;
        if det <= 0.0 {
            continue;
        }
        let (mut scale, mut min) = ((w * cx - c * x) / det, (cc * x - c * cx) / det);
        if min > 0.0 {
            (scale, min) = (cx / cc, 0.0);
        }
        if scale <= 0.0 {
            continue;
        }
        let off: f32 = v.iter().map(|&v| {
            let code = ((v - min) / scale).round().clamp(0.0, 15.0);
            weight(v) * (code * scale + min - v).powi(2)
        }).sum();
        if off < best.2 {
            best = (scale, -min, off);
        }
    }
    (best.0, best.1)
}

/// 256 weights as one Q4_K block. See [`DType::Q4K`].
fn q4k(v: &[f32], out: &mut [u8]) {
    let fits: [(f32, f32); 8] = std::array::from_fn(|k| fit(&v[k * 32..][..32]));
    let most = |f: fn(&(f32, f32)) -> f32| f16::from_f32(fits.iter().map(f).fold(0f32, f32::max) / 63.0);
    let (scale, min) = (most(|f| f.0), most(|f| f.1));
    out[..2].copy_from_slice(&scale.to_le_bytes());
    out[2..4].copy_from_slice(&min.to_le_bytes());
    let factor = |v: f32, unit: f16| if unit.to_f32() > 0.0 { (v / unit.to_f32()).round().clamp(0.0, 63.0) as u8 } else { 0 };
    let factors = fits.map(|f| [factor(f.0, scale), factor(f.1, min)]);
    let (p, codes) = out[4..].split_at_mut(12);
    for i in 0..4 {
        let (early, late) = (factors[i], factors[i + 4]);
        p[i] = early[0] | late[0] >> 4 << 6;
        p[i + 4] = early[1] | late[1] >> 4 << 6;
        p[i + 8] = late[0] & 15 | late[1] << 4;
    }
    codes.fill(0);
    for (i, &v) in v.iter().enumerate() {
        let [s, m] = factors[i / 32];
        let (s, m) = (s as f32 * scale.to_f32(), m as f32 * min.to_f32());
        let code = if s > 0.0 { ((v + m) / s).round().clamp(0.0, 15.0) as u8 } else { 0 };
        codes[i / 64 * 32 + i % 32] |= code << (i % 64 / 32 * 4);
    }
}

/// 32 weights as one Q8_0 block.
fn q8(v: &[f32], out: &mut [u8]) {
    let scale = f16::from_f32(v.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0);
    out[..2].copy_from_slice(&scale.to_le_bytes());
    let back = if scale.to_f32() > 0.0 { 1.0 / scale.to_f32() } else { 0.0 };
    for (out, v) in out[2..].iter_mut().zip(v) {
        *out = (v * back).round().clamp(-127.0, 127.0) as i8 as u8;
    }
}

/// Rows of `cols` values that `fill` writes, times a matrix with that many rows.
fn product(rows: usize, cols: usize, fill: impl Fn(usize, &mut [f32]) + Sync, m: &[f32]) -> Vec<f32> {
    const AT_ONCE: usize = 64;
    let width = m.len() / cols;
    let mut out = vec![0.0; rows * width];
    out.par_chunks_mut(AT_ONCE * width).enumerate().for_each(|(n, out)| {
        let count = out.len() / width;
        let mut x = vec![0.0; count * cols];
        x.chunks_exact_mut(cols).enumerate().for_each(|(i, x)| fill(n * AT_ONCE + i, x));
        // All rows with one row of `m` after the other, so that it stays in the cache.
        for (c, m) in m.chunks_exact(width).enumerate() {
            for (i, out) in out.chunks_exact_mut(width).enumerate() {
                let v = x[i * cols + c];
                out.iter_mut().zip(m).for_each(|(o, m)| *o += v * m);
            }
        }
    });
    out
}

/// A GGUF file in the making.
#[derive(Default)]
struct Writer {
    meta: Vec<u8>,
    keys: u64,
    tensors: BTreeMap<String, (Vec<usize>, u32, Vec<u8>)>,
}

impl Writer {
    fn text(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }
    fn key(&mut self, name: &str, kind: u32) {
        Self::text(&mut self.meta, name);
        self.meta.extend(kind.to_le_bytes());
        self.keys += 1;
    }
    fn string(&mut self, name: &str, v: &str) {
        self.key(name, 8);
        Self::text(&mut self.meta, v);
    }
    fn uint(&mut self, name: &str, v: usize) {
        self.key(name, 4);
        self.meta.extend((v as u32).to_le_bytes());
    }
    fn float(&mut self, name: &str, v: f64) {
        self.key(name, 6);
        self.meta.extend((v as f32).to_le_bytes());
    }
    fn uints(&mut self, name: &str, v: &[usize]) {
        self.key(name, 9);
        self.meta.extend(4u32.to_le_bytes());
        self.meta.extend((v.len() as u64).to_le_bytes());
        v.iter().for_each(|&v| self.meta.extend((v as u32).to_le_bytes()));
    }

    /// Copy a value from another file.
    fn copy(&mut self, name: &str, v: &Value) -> Result<()> {
        fn put(v: &Value, meta: &mut Vec<u8>) -> Result<u32> {
            Ok(match v {
                Value::UInt(v) => {
                    meta.extend(u32::try_from(*v)?.to_le_bytes());
                    4
                }
                Value::Int(v) => {
                    meta.extend(i32::try_from(*v)?.to_le_bytes());
                    5
                }
                Value::Float(v) => {
                    meta.extend((*v as f32).to_le_bytes());
                    6
                }
                Value::Bool(v) => {
                    meta.push(*v as u8);
                    7
                }
                Value::Str(s) => {
                    Writer::text(meta, s);
                    8
                }
                Value::Array(a) => {
                    let mut items = vec![];
                    let mut kind = 4;
                    for v in a {
                        kind = put(v, &mut items)?;
                    }
                    meta.extend(kind.to_le_bytes());
                    meta.extend((a.len() as u64).to_le_bytes());
                    meta.extend(items);
                    9
                }
            })
        }
        let mut body = vec![];
        let kind = put(v, &mut body)?;
        self.key(name, kind);
        self.meta.extend(body);
        Ok(())
    }

    /// Add a tensor. `shape` has the length of a row last.
    fn tensor(&mut self, name: impl Into<String>, shape: &[usize], v: &[f32], dtype: DType) -> Result<()> {
        let name = name.into();
        let (block, bytes) = dtype.block();
        let cols = *shape.last().context("a tensor without a shape")?;
        ensure!(cols % block == 0, "{name}: rows of {cols} do not fit {dtype:?}");
        let mut data = vec![0u8; v.len() / block * bytes];
        let id = match dtype {
            DType::F32 => {
                data.copy_from_slice(bytemuck::cast_slice(v));
                0
            }
            DType::Q8_0 => {
                data.par_chunks_exact_mut(bytes).zip(v.par_chunks_exact(block)).for_each(|(out, v)| q8(v, out));
                8
            }
            DType::Q4K => {
                data.par_chunks_exact_mut(bytes).zip(v.par_chunks_exact(block)).for_each(|(out, v)| q4k(v, out));
                12
            }
            other => bail!("KVLM does not write {other:?}"),
        };
        self.tensors.insert(name, (shape.to_vec(), id, data));
        Ok(())
    }

    fn save(&self, path: &Path) -> Result<()> {
        const ALIGN: usize = 32;
        let mut head = b"GGUF".to_vec();
        head.extend(3u32.to_le_bytes());
        head.extend((self.tensors.len() as u64).to_le_bytes());
        head.extend(self.keys.to_le_bytes());
        head.extend(&self.meta);
        let mut at = 0u64;
        for (name, (shape, id, data)) in &self.tensors {
            Self::text(&mut head, name);
            head.extend((shape.len() as u32).to_le_bytes());
            shape.iter().rev().for_each(|&n| head.extend((n as u64).to_le_bytes()));
            head.extend(id.to_le_bytes());
            head.extend(at.to_le_bytes());
            at += data.len().next_multiple_of(ALIGN) as u64;
        }
        head.resize(head.len().next_multiple_of(ALIGN), 0);
        // Under another name first, so that nobody finds half a file.
        let part = path.with_extension("part");
        let mut file = std::io::BufWriter::new(File::create(&part).with_context(|| format!("cannot write {}", part.display()))?);
        file.write_all(&head)?;
        for (_, _, data) in self.tensors.values() {
            file.write_all(data)?;
            file.write_all(&[0; ALIGN][..data.len().next_multiple_of(ALIGN) - data.len()])?;
        }
        file.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        std::fs::rename(&part, path)?;
        Ok(())
    }
}

/// Convert what lies in the folder `from`: a LoopRes model, or a drafter.
pub fn folder(from: &Path, to: &Path, model: &Gguf) -> Result<()> {
    let config = std::fs::read(from.join("config.json")).with_context(|| format!("{} has no config.json", from.display()))?;
    let c: Json = serde_json::from_slice(&config).context("config.json is damaged")?;
    if c["architectures"][0].as_str() == Some("LoopResForCausalLM") { loopres(from, to, &c, model) } else { drafter(from, to, model) }
}

/// Convert a LoopRes model built on a Qwen3. `model` is any Qwen3 with the same vocabulary: its
/// tokenizer goes into the new file.
fn loopres(from: &Path, to: &Path, c: &Json, model: &Gguf) -> Result<()> {
    let st = SafeTensors::open(&from.join("model.safetensors"))?;
    let uint = |key: &str| c[key].as_u64().map(|v| v as usize).with_context(|| format!("config.json lacks {key}"));
    let (layers, hidden) = (uint("num_hidden_layers")?, uint("hidden_size")?);
    let at = |i: usize| c["loop_layers"][i].as_u64().map(|v| v as usize).context("config.json lacks loop_layers");
    let l = Loop { first: at(0)?, last: at(1)?, steps: uint("steps")?, blocks: uint("attn_res_blocks")? };
    ensure!(uint("previous_step")? == 1, "KVLM only knows loops that look back one step");
    ensure!(l.first < l.last && l.last <= layers && l.steps > 0 && (1..=4).contains(&l.blocks), "config.json describes an impossible loop");
    let mut w = Writer::default();
    w.string("general.architecture", "loopres");
    w.string("general.name", "LoopRes Qwen3");
    w.string("general.license", "mit");
    w.uint("general.file_type", 15);
    for (key, v) in [
        ("block_count", layers),
        ("embedding_length", hidden),
        ("feed_forward_length", uint("intermediate_size")?),
        ("context_length", uint("max_position_embeddings")?),
        ("attention.head_count", uint("num_attention_heads")?),
        ("attention.head_count_kv", uint("num_key_value_heads")?),
        ("attention.key_length", uint("head_dim")?),
        ("loop.first", l.first),
        ("loop.last", l.last),
        ("loop.steps", l.steps),
        ("loop.blocks", l.blocks),
    ] {
        w.uint(&format!("loopres.{key}"), v);
    }
    w.float("loopres.attention.layer_norm_rms_epsilon", c["rms_norm_eps"].as_f64().context("config.json lacks rms_norm_eps")?);
    let base = c["rope_parameters"]["rope_theta"].as_f64().or(c["rope_theta"].as_f64());
    w.float("loopres.rope.freq_base", base.context("config.json lacks rope_theta")?);
    let mut tokenizer: Vec<_> = model.meta.iter().filter(|(k, _)| k.starts_with("tokenizer.")).collect();
    tokenizer.sort_by_key(|(k, _)| k.as_str());
    for (k, v) in tokenizer {
        w.copy(k, v)?;
    }

    let mut put = |to: String, from: &str, dtype: DType| -> Result<()> {
        let (shape, v) = st.get(from)?;
        w.tensor(to, &shape, &v, dtype)
    };
    use DType::{F32, Q4K, Q8_0};
    // The table is the output matrix too, where errors show most.
    put("token_embd.weight".into(), "model.embed_tokens.weight", Q8_0)?;
    put("output_norm.weight".into(), "model.norm.weight", F32)?;
    for i in 0..layers {
        for (to, from, dtype) in LAYER {
            put(format!("blk.{i}.{to}"), &format!("model.layers.{i}.{from}"), if dtype == F32 { F32 } else { Q4K })?;
        }
    }

    // Every average needs one vector and one number per source.
    let vector = |name: String| -> Result<Vec<f32>> { Ok(st.get(&format!("model.{name}"))?.1) };
    let (mut queries, mut biases) = (vec![], vec![]);
    for n in 0..l.reads() {
        let (layer, step) = (l.first + n / 2 % (l.last - l.first), n / 2 / (l.last - l.first));
        let half = if n % 2 == 0 { "attn" } else { "mlp" };
        let [own, content, norm] = if n + 1 == l.reads() {
            ["output_loop_query", "output_content_query", "output_content_norm.weight"].map(String::from)
        } else {
            [format!("{half}_loop_query.{step}"), format!("{half}_content_query.{step}"), format!("{half}_content_norm.weight")]
                .map(|name| format!("layers.{layer}.{name}"))
        };
        let (own, content, norm) = (vector(own)?, vector(content)?, vector(norm)?);
        ensure!(content.len() == hidden && norm.len() == hidden && own.len() == hidden, "the loop has an unknown layout");
        queries.extend(content.iter().zip(&norm).map(|(a, b)| a * b));
        let read = l.read(n);
        let mut row = [0f32; 8];
        let keys = std::iter::once("prelude_key".to_owned()).chain(read.sums.iter().enumerate().map(|(i, (step, block))| {
            let kind = if read.unfinished && i + 1 == read.sums.len() { "update_keys" } else { "block_keys" };
            format!("{kind}.{step}.{block}")
        }));
        for (row, key) in row.iter_mut().zip(keys) {
            *row = vector(key)?.iter().zip(&own).map(|(a, b)| a * b).sum();
        }
        biases.extend(row);
    }
    w.tensor("loop_query.weight", &[l.reads(), hidden], &queries, F32)?;
    w.tensor("loop_bias.weight", &[l.reads(), 8], &biases, F32)?;
    w.save(to)
}

/// The names of a layer's tensors in GGUF files and elsewhere.
const LAYER: [(&str, &str, DType); 11] = [
    ("attn_q.weight", "self_attn.q_proj.weight", DType::Q4K),
    ("attn_k.weight", "self_attn.k_proj.weight", DType::Q4K),
    ("attn_v.weight", "self_attn.v_proj.weight", DType::Q4K),
    ("attn_output.weight", "self_attn.o_proj.weight", DType::Q4K),
    ("ffn_gate.weight", "mlp.gate_proj.weight", DType::Q4K),
    ("ffn_up.weight", "mlp.up_proj.weight", DType::Q4K),
    ("ffn_down.weight", "mlp.down_proj.weight", DType::Q4K),
    ("attn_norm.weight", "input_layernorm.weight", DType::F32),
    ("ffn_norm.weight", "post_attention_layernorm.weight", DType::F32),
    ("attn_q_norm.weight", "self_attn.q_norm.weight", DType::F32),
    ("attn_k_norm.weight", "self_attn.k_norm.weight", DType::F32),
];

/// Convert the drafter in the folder `from`, which has a `config.json` and a `model.safetensors`:
/// DFlash 2 as Red Hat's speculators publish it, or Tencent's DSpine. `model` is what it drafts for:
/// DSpine's last step looks at the model's own output matrix.
pub fn drafter(from: &Path, to: &Path, model: &Gguf) -> Result<()> {
    let config = std::fs::read(from.join("config.json")).with_context(|| format!("{} has no config.json", from.display()))?;
    let c: Json = serde_json::from_slice(&config).context("config.json is damaged")?;
    let st = SafeTensors::open(&from.join("model.safetensors"))?;
    let mut w = Writer::default();
    let body;
    let dspine = match c["architectures"][0].as_str() {
        Some("DFlash2DraftModel") => {
            body = &c["transformer_layer_config"];
            false
        }
        Some("DSpineDraftModel") => {
            body = &c;
            true
        }
        other => bail!("KVLM cannot convert drafters of the type {other:?}, only DFlash 2 and DSpine"),
    };
    let own = &c["dflash_config"];
    let uint = |v: &Json, key: &str| v[key].as_u64().map(|v| v as usize).with_context(|| format!("config.json lacks {key}"));
    let arch = if dspine { "dspine" } else { "dflash" };
    let key = |k: &str| format!("{arch}.{k}");
    w.string("general.architecture", arch);
    // So that the library can tell which model it belongs to.
    let target = model.get("general.architecture")?.as_str().unwrap_or_default().to_owned();
    let hidden = model.usize(&format!("{target}.embedding_length"))?;
    ensure!(uint(body, "hidden_size")? == hidden, "this drafter was made for another model");
    w.string("kvlm.target.architecture", &target);
    w.uint("kvlm.target.block_count", model.usize(&format!("{target}.block_count"))?);
    let layers = uint(body, "num_hidden_layers")?;
    w.uint(&key("block_count"), layers);
    w.uint(&key("embedding_length"), uint(body, "hidden_size")?);
    w.uint(&key("feed_forward_length"), uint(body, "intermediate_size")?);
    w.uint(&key("attention.head_count"), uint(body, "num_attention_heads")?);
    w.uint(&key("attention.head_count_kv"), uint(body, "num_key_value_heads")?);
    w.uint(&key("attention.key_length"), uint(body, "head_dim")?);
    w.float(&key("attention.layer_norm_rms_epsilon"), body["rms_norm_eps"].as_f64().context("config.json lacks rms_norm_eps")?);
    let base = body["rope_parameters"]["rope_theta"].as_f64().or(body["rope_theta"].as_f64());
    w.float(&key("rope.freq_base"), base.context("config.json lacks rope_theta")?);
    if let Some(window) = body["sliding_window"].as_u64() {
        w.uint(&key("attention.sliding_window"), window as usize);
    }
    w.uint(&key("block_size"), uint(&c, "block_size")?);
    let ids = if dspine { &own["target_layer_ids"] } else { &c["aux_hidden_state_layer_ids"] };
    let ids = ids.as_array().context("config.json does not say which layers the drafter looks at")?;
    // DSpine counts outputs of layers. The speculators count inputs, like KVLM and GGUF files.
    let ids: Vec<usize> = ids.iter().filter_map(|v| v.as_u64()).map(|v| v as usize + dspine as usize).collect();
    w.uints(&key("target_layers"), &ids);
    w.uint("tokenizer.ggml.mask_token_id", uint(if dspine { own } else { &c }, "mask_token_id")?);

    let mut put = |to: String, from: &str, dtype: DType| -> Result<()> {
        let (shape, v) = st.get(from)?;
        w.tensor(to, &shape, &v, dtype)
    };
    use DType::{F32, Q4K, Q8_0};
    put("fc.weight".into(), "fc.weight", Q4K)?;
    put("enc.output_norm.weight".into(), "hidden_norm.weight", F32)?;
    put("output_norm.weight".into(), "norm.weight", F32)?;
    for i in 0..layers {
        let conv = [
            ("attn_conv_proj.weight", "attention_conv.kernel_projection.weight", Q8_0),
            ("ffn_conv_proj.weight", "mlp_conv.kernel_projection.weight", Q8_0),
            ("attn_conv_base", "attention_conv.base_kernel", F32),
            ("ffn_conv_base", "mlp_conv.base_kernel", F32),
        ];
        for (to, from, dtype) in LAYER.into_iter().chain(conv.into_iter().filter(|_| !dspine)) {
            put(format!("blk.{i}.{to}"), &format!("layers.{i}.{from}"), dtype)?;
        }
    }
    if dspine {
        let b = "selected_prefix_bridge.";
        // What a token takes from the one before it: two gates and a value, one below the other.
        let (shape, mut all) = st.get(&format!("{b}gate.weight"))?;
        for name in ["predecessor_gate", "prev"] {
            all.extend(st.get(&format!("{b}{name}.weight"))?.1);
        }
        let (rank, codes) = (shape[0], shape[1]);
        w.tensor("bridge_message.weight", &[rank * 3, codes], &all, Q8_0)?;
        // The last two for every token. That is all its code is ever used for.
        let (book_shape, mut book) = st.get(&format!("{b}codebook"))?;
        ensure!(book_shape.len() == 2 && book_shape[1] == codes, "the drafter's bridge has an unknown layout");
        book.par_iter_mut().for_each(|v| *v *= (codes as f32).sqrt());
        let mut columns = vec![0.0; rank * 2 * codes];
        for (r, row) in all[rank * codes..].chunks_exact(codes).enumerate() {
            row.iter().enumerate().for_each(|(c, v)| columns[c * rank * 2 + r] = *v);
        }
        let tokens = product(book_shape[0], codes, |i, row| row.copy_from_slice(&book[i * codes..][..codes]), &columns);
        w.tensor("bridge_tokens.weight", &[book_shape[0], rank * 2], &tokens, Q8_0)?;
        let (shape, bias) = st.get(&format!("{b}gate.bias"))?;
        w.tensor("bridge_gate.bias", &shape, &bias, F32)?;
        let (early_shape, early) = st.get(&format!("{b}early_read_weights"))?;
        let (last_shape, last) = st.get(&format!("{b}read_weight"))?;
        ensure!(early_shape == [layers - 1, last_shape[0], last_shape[1]], "the drafter's bridge has an unknown layout");
        let (write_shape, write) = st.get(&format!("{b}feature_write_weights"))?;
        ensure!(write_shape.len() == 3 && write_shape[0] == layers, "the drafter's bridge has an unknown layout");
        for i in 0..layers {
            let read = early.chunks_exact(last.len()).nth(i).unwrap_or(&last);
            w.tensor(format!("blk.{i}.bridge_read.weight"), &last_shape, read, Q8_0)?;
            let size = write_shape[1] * write_shape[2];
            w.tensor(format!("blk.{i}.bridge_write.weight"), &write_shape[1..], &write[i * size..][..size], Q8_0)?;
        }
        // What the last write does to the logit of every token.
        let name = if model.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };
        let (t, head) = model.tensor(name)?;
        ensure!(t.cols == write_shape[1], "this drafter was made for another model");
        let (_, norm) = st.get("norm.weight")?;
        let row = |i: usize, row: &mut [f32]| {
            let size = t.dtype.row_bytes(t.cols);
            dequantize(t.dtype, &head[i * size..][..size], row);
            row.iter_mut().zip(&norm).for_each(|(v, n)| *v *= n);
        };
        let words = product(t.rows, t.cols, row, &write[(layers - 1) * t.cols * rank..]);
        w.tensor("bridge_words.weight", &[t.rows, rank], &words, Q8_0)?;
        w.uint(&key("selector_top_k"), uint(&own["selected_prefix_last_write_refine"], "head_topk")?);
    } else {
        put("selector_hidden.weight".into(), "candidate_selector.hidden_projection.weight", Q8_0)?;
        put("selector_predecessor.weight".into(), "candidate_selector.predecessor_codebook", Q8_0)?;
        put("selector_successor.weight".into(), "candidate_selector.successor_codebook", Q8_0)?;
        for (to, from) in [
            ("conv_kernel_size", "conv_kernel_size"),
            ("conv_group_size", "conv_group_size"),
            ("selector_rank", "selector_rank"),
            ("selector_top_k", "selector_top_k"),
        ] {
            w.uint(&key(to), uint(&c, from)?);
        }
    }
    w.save(to)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::dequantize;

    #[test]
    fn rounded_weights_stay_close() {
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        // Sums of uniform numbers are nearly normal.
        let v: Vec<f32> = (0..256).map(|_| (0..12).map(|_| next()).sum::<f32>() * 0.02 - 0.12).collect();
        let square = |v: &[f32]| v.iter().map(|v| v * v).sum::<f32>();
        for (dtype, most) in [(DType::Q4K, 0.007), (DType::Q8_0, 0.0001)] {
            let mut data = vec![0; dtype.row_bytes(256)];
            match dtype {
                DType::Q4K => q4k(&v, &mut data),
                _ => data.chunks_exact_mut(34).zip(v.chunks_exact(32)).for_each(|(out, v)| q8(v, out)),
            }
            let mut back = vec![0.0; 256];
            dequantize(dtype, &data, &mut back);
            let off: Vec<f32> = v.iter().zip(&back).map(|(a, b)| a - b).collect();
            let share = square(&off) / square(&v);
            assert!(share < most, "{dtype:?}: {share}");
        }
    }
}

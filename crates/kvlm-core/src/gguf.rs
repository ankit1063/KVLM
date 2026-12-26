//! Memory-mapped GGUF v2/v3 reader.
//!
//! Only what the engine needs: metadata values, tensor directory and
//! de-quantisation of single rows (used by the CPU reference and for embeddings).

use anyhow::{Context, Result, bail, ensure};
use half::f16;
use memmap2::Mmap;
use std::{collections::HashMap, fs::File, path::Path};

/// Tensor element encodings used by the supported model files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    /// 32 weights per block: `f16` scale, then 16 bytes of nibbles.
    Q4_0,
    /// 32 weights per block: `f16` scale, 4 bytes of high bits, 16 bytes of nibbles.
    Q5_0,
    /// 32 weights per block: `f16` scale, then 32 signed bytes.
    Q8_0,
    /// 256 weights per block: `f16` scale and `f16` minimum, a 6-bit factor of each for every
    /// 32 weights in 12 bytes, then 128 bytes of nibbles.
    Q4K,
    /// The same with 32 bytes of high bits before the nibbles.
    Q5K,
    /// 256 weights per block: 128 B low nibbles, 64 B high bits, 16 `i8` scales, `f16` scale.
    Q6K,
}

impl DType {
    fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            6 => Self::Q5_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            30 => Self::BF16,
            _ => bail!(
                "unsupported GGUF tensor type {id} (KVLM reads F32, F16, BF16, Q4_0, Q4_K, Q5_0, Q5_K, Q6_K and Q8_0)"
            ),
        })
    }

    /// `(weights per block, bytes per block)`.
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q5_0 => (32, 22),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
        }
    }

    pub fn row_bytes(self, n: usize) -> usize {
        let (w, b) = self.block();
        n / w * b
    }
}

/// A metadata value. Arrays stay typed so that the 128k-entry vocabulary is cheap to load.
#[derive(Clone, Debug)]
pub enum Value {
    UInt(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::UInt(v) => usize::try_from(*v).ok(),
            Self::Int(v) => usize::try_from(*v).ok(),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float(v) => Some(*v as f32),
            _ => self.as_usize().map(|v| v as f32),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Self::Bool(b) = self { Some(*b) } else { None }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        if let Self::Array(a) = self { Some(a) } else { None }
    }
}

/// Directory entry of one tensor.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: DType,
    /// Length of one row (GGUF's first dimension: the input width of a matrix).
    pub cols: usize,
    /// Number of rows (product of the remaining dimensions).
    pub rows: usize,
    offset: usize,
}

/// An opened model file. Tensor data is read lazily from the memory map.
pub struct Gguf {
    map: Mmap,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
}

/// Bounds-checked cursor over the header. A malformed file gives an error, never a panic.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("GGUF length overflow")?;
        let out = self.data.get(self.pos..end).context("GGUF file is truncated")?;
        self.pos = end;
        Ok(out)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = usize::try_from(self.u64()?)?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::UInt(self.take(1)?[0] as u64),
            1 => Value::Int(self.take(1)?[0] as i8 as i64),
            2 => Value::UInt(u16::from_le_bytes(self.take(2)?.try_into()?) as u64),
            3 => Value::Int(i16::from_le_bytes(self.take(2)?.try_into()?) as i64),
            4 => Value::UInt(self.u32()? as u64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_bits(self.u32()?) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                ensure!(depth < 4, "GGUF metadata arrays are nested too deeply");
                let inner = self.u32()?;
                let n = usize::try_from(self.u64()?)?;
                // Every element takes at least one byte, so this also bounds the allocation.
                ensure!(n <= self.data.len() - self.pos, "GGUF array is longer than the file");
                (0..n).map(|_| self.value(inner, depth + 1)).collect::<Result<Vec<_>>>().map(Value::Array)?
            }
            10 => Value::UInt(self.u64()?),
            11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_bits(self.u64()?)),
            _ => bail!("unknown GGUF metadata type {ty}"),
        })
    }
}

impl Gguf {
    /// What a file says about itself before its vocabulary, which takes long to read.
    pub fn peek(path: &Path) -> Result<HashMap<String, Value>> {
        let file = File::open(path)?;
        // SAFETY: as in `open`.
        let map = unsafe { Mmap::map(&file)? };
        let mut c = Cursor { data: &map, pos: 0 };
        ensure!(c.take(4)? == b"GGUF", "{} is not a GGUF file", path.display());
        c.u32()?;
        let (_, n_meta) = (c.u64()?, c.u64()?);
        let mut meta = HashMap::new();
        for _ in 0..n_meta {
            let key = c.string()?;
            if key.starts_with("tokenizer.") {
                break;
            }
            let ty = c.u32()?;
            meta.insert(key, c.value(ty, 0)?);
        }
        Ok(meta)
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        // SAFETY: the map is read-only. Model files are not modified while the engine runs.
        let map = unsafe { Mmap::map(&file)? };
        let mut c = Cursor { data: &map, pos: 0 };
        ensure!(c.take(4)? == b"GGUF", "{} is not a GGUF file", path.display());
        let version = c.u32()?;
        ensure!(version == 2 || version == 3, "unsupported GGUF version {version}");
        let (n_tensors, n_meta) = (c.u64()?, c.u64()?);

        let mut meta = HashMap::new();
        for _ in 0..n_meta {
            let key = c.string()?;
            let ty = c.u32()?;
            meta.insert(key, c.value(ty, 0)?);
        }

        let mut tensors = HashMap::new();
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()?;
            ensure!((1..=4).contains(&n_dims), "tensor {name} has {n_dims} dimensions");
            let dims = (0..n_dims).map(|_| Ok(usize::try_from(c.u64()?)?)).collect::<Result<Vec<_>>>()?;
            let dtype = DType::from_id(c.u32()?).with_context(|| format!("tensor {name}"))?;
            let offset = usize::try_from(c.u64()?)?;
            let rows = dims[1..].iter().try_fold(1usize, |a, &d| a.checked_mul(d)).context("tensor too large")?;
            ensure!(dims[0] % dtype.block().0 == 0, "tensor {name}: row is not a whole number of blocks");
            tensors.insert(name, TensorInfo { dtype, cols: dims[0], rows, offset });
        }

        let align = meta.get("general.alignment").and_then(Value::as_usize).unwrap_or(32).max(1);
        let base = c.pos.div_ceil(align) * align;
        for (name, t) in &mut tensors {
            t.offset = t.offset.checked_add(base).context("tensor offset overflow")?;
            let end = t.dtype.row_bytes(t.cols).checked_mul(t.rows).and_then(|n| n.checked_add(t.offset));
            ensure!(
                end.is_some_and(|e| e <= map.len()),
                "tensor {name} runs past the end of {}: the download is probably incomplete",
                path.display()
            );
        }
        Ok(Self { map, meta, tensors })
    }

    pub fn file_size(&self) -> usize {
        self.map.len()
    }

    pub fn get(&self, key: &str) -> Result<&Value> {
        self.meta.get(key).with_context(|| format!("missing GGUF key {key}"))
    }
    pub fn usize(&self, key: &str) -> Result<usize> {
        self.get(key)?.as_usize().with_context(|| format!("GGUF key {key} is not an integer"))
    }
    pub fn f32(&self, key: &str) -> Result<f32> {
        self.get(key)?.as_f32().with_context(|| format!("GGUF key {key} is not a number"))
    }

    pub fn tensor(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let t = self.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
        Ok((t, &self.map[t.offset..t.offset + t.dtype.row_bytes(t.cols) * t.rows]))
    }

    /// Whole tensor as `f32`. Meant for small tensors (norms, convolution kernels).
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (t, data) = self.tensor(name)?;
        let mut out = vec![0.0; t.cols * t.rows];
        let stride = t.dtype.row_bytes(t.cols);
        for (dst, src) in out.chunks_exact_mut(t.cols).zip(data.chunks_exact(stride)) {
            dequantize(t.dtype, src, dst);
        }
        Ok(out)
    }
}

pub fn read_f16(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// Expand one row of `dtype` data into `dst`.
pub fn dequantize(dtype: DType, src: &[u8], dst: &mut [f32]) {
    match dtype {
        DType::F32 => {
            for (d, s) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *d = f32::from_le_bytes(s.try_into().unwrap());
            }
        }
        DType::F16 => {
            for (d, s) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = read_f16(s);
            }
        }
        DType::BF16 => {
            for (d, s) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = f32::from_bits((u16::from_le_bytes([s[0], s[1]]) as u32) << 16);
            }
        }
        DType::Q5_0 => {
            for (d, s) in dst.chunks_exact_mut(32).zip(src.chunks_exact(22)) {
                let (codes, scale) = (q5_0_codes(s), read_f16(s));
                d.iter_mut().zip(codes).for_each(|(d, c)| *d = (c as f32 - 16.0) * scale);
            }
        }
        DType::Q4K | DType::Q5K => {
            for (d, s) in dst.chunks_exact_mut(256).zip(src.chunks_exact(dtype.block().1)) {
                let (codes, factors) = (qk_codes(dtype, s), qk_factors(s));
                let (scale, min) = (read_f16(s), read_f16(&s[2..]));
                for (j, d) in d.iter_mut().enumerate() {
                    let [fs, fm] = factors[j / 32];
                    *d = codes[j] as f32 * (scale * fs as f32) - min * fm as f32;
                }
            }
        }
        DType::Q4_0 => {
            for (d, s) in dst.chunks_exact_mut(32).zip(src.chunks_exact(18)) {
                let scale = read_f16(s);
                for j in 0..16 {
                    d[j] = ((s[2 + j] & 15) as f32 - 8.0) * scale;
                    d[j + 16] = ((s[2 + j] >> 4) as f32 - 8.0) * scale;
                }
            }
        }
        DType::Q8_0 => {
            for (d, s) in dst.chunks_exact_mut(32).zip(src.chunks_exact(34)) {
                let scale = read_f16(s);
                for j in 0..32 {
                    d[j] = s[2 + j] as i8 as f32 * scale;
                }
            }
        }
        DType::Q6K => {
            for (d, s) in dst.chunks_exact_mut(256).zip(src.chunks_exact(210)) {
                let codes = q6k_codes(s);
                for (j, d) in d.iter_mut().enumerate() {
                    *d = (codes[j] as f32 - 32.0) * q6k_scale(s, j / 16);
                }
            }
        }
    }
}

/// The 32 five-bit codes (0..=31) of one Q5_0 block.
pub fn q5_0_codes(s: &[u8]) -> [u8; 32] {
    let high = u32::from_le_bytes(s[2..6].try_into().unwrap());
    std::array::from_fn(|i| {
        let low = if i < 16 { s[6 + i] & 15 } else { s[6 + i - 16] >> 4 };
        low | ((high >> i & 1) as u8) << 4
    })
}

/// The 256 codes of one Q4_K (0..=15) or Q5_K (0..=31) block, in weight order.
pub fn qk_codes(dtype: DType, s: &[u8]) -> [u8; 256] {
    let (high, low) = if dtype == DType::Q5K { (&s[16..48], &s[48..]) } else { (&s[..0], &s[16..]) };
    std::array::from_fn(|i| {
        // 32 bytes hold 64 weights: first all the lower halves, then all the upper ones.
        let (run, j, upper) = (i / 64, i % 32, i % 64 / 32);
        let low = low[run * 32 + j] >> (4 * upper) & 15;
        low | high.get(j).map_or(0, |h| (h >> (2 * run + upper) & 1) << 4)
    })
}

/// The factors of scale and minimum (0..=63) for each 32 weights of a Q4_K or Q5_K block.
pub fn qk_factors(s: &[u8]) -> [[u8; 2]; 8] {
    let p = &s[4..16];
    std::array::from_fn(|i| match i {
        0..4 => [p[i] & 63, p[i + 4] & 63],
        _ => [p[i + 4] & 15 | p[i - 4] >> 6 << 4, p[i + 4] >> 4 | p[i] >> 6 << 4],
    })
}

/// The 256 six-bit codes (0..=63) of one Q6_K block, in weight order.
pub fn q6k_codes(s: &[u8]) -> [u8; 256] {
    let mut out = [0u8; 256];
    for half in 0..2 {
        let (ql, qh) = (&s[half * 64..], &s[128 + half * 32..]);
        let o = &mut out[half * 128..];
        for l in 0..32 {
            o[l] = (ql[l] & 15) | ((qh[l] & 3) << 4);
            o[l + 32] = (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4);
            o[l + 64] = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            o[l + 96] = (ql[l + 32] >> 4) | ((qh[l] >> 6) << 4);
        }
    }
    out
}

/// Scale of the `group`-th run of 16 weights in a Q6_K block.
pub fn q6k_scale(s: &[u8], group: usize) -> f32 {
    read_f16(&s[208..]) * s[192 + group] as i8 as f32
}

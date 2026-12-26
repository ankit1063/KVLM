//! Re-packing of GGUF matrices for the GPU.
//!
//! A product kernel runs 32 rows per subgroup. Storing block `b` of rows `r..r+32` side by
//! side turns 32 scattered reads into one contiguous 512-byte run, which is what lets the
//! kernels get close to the memory bandwidth of the card.
//!
//! Every tensor type keeps its exact codes and scales, in one of the layouts that weights.wgsl
//! reads. Only half and full floats are rounded, to 8 bits.

use super::{Buf, Gpu, MemKind};
use crate::gguf::{DType, Gguf, dequantize, q5_0_codes, q6k_codes, q6k_scale, qk_codes, qk_factors};
use anyhow::{Context, Result, ensure};
use half::f16;
use rayon::prelude::*;
use std::sync::Arc;

/// Rows interleaved together.
pub const LANES: usize = 32;
/// Matrices are padded so that this many row groups can share a workgroup.
const MAX_SHARED: usize = 4;

/// A quantised matrix on the GPU.
#[derive(Clone)]
pub struct Matrix {
    pub layout: Layout,
    /// Weight blocks (32 columns each) per row.
    pub blocks: u32,
    /// Row groups, including padding rows.
    pub groups: u32,
    /// 4 bits per weight, or 8.
    pub codes: Buf,
    /// Two more bits per weight.
    pub high: Option<Buf>,
    /// Scales of every block, or factors of the scales in `wide`.
    pub scales: Buf,
    /// Scale and minimum of every 8 blocks.
    pub wide: Option<Buf>,
}

impl Matrix {
    /// The buffers with their bindings in weights.wgsl.
    pub fn buffers(&self) -> Vec<(u32, &Buf)> {
        let mut out = vec![(1, &self.codes), (2, &self.scales)];
        out.extend(self.high.iter().map(|b| (6, b)));
        out.extend(self.wide.iter().map(|b| (10, b)));
        out
    }
}

/// How weights.wgsl finds the weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// 4, 6 or 8.
    pub bits: u32,
    /// Codes count up from a minimum instead of around zero.
    pub mins: bool,
    /// Packed for matmul_lanes.wgsl.
    pub laned: bool,
}

impl Layout {
    /// The constants of weights.wgsl.
    pub fn defs(self) -> [(&'static str, u32); 3] {
        [("BITS", self.bits), ("MINS", self.mins as u32), ("LANED", self.laned as u32)]
    }

    fn of(t: DType, laned: bool) -> Self {
        let (bits, mins) = match t {
            DType::Q4_0 => (4, false),
            DType::Q4K => (4, true),
            DType::Q5_0 | DType::Q6K => (6, false),
            DType::Q5K => (6, true),
            DType::Q8_0 | DType::F16 | DType::BF16 | DType::F32 => (8, false),
        };
        Self { bits, mins, laned }
    }
}

/// Tensors of equal width as one tall matrix, so that one product replaces several. Neighbours
/// in different layouts end up in separate parts.
#[derive(Clone)]
pub struct Stack {
    /// Each part with the output row it starts at.
    pub parts: Vec<(Matrix, u32)>,
    /// The output row each tensor starts at.
    pub starts: Vec<u32>,
    /// Output rows, padding included.
    pub rows: u32,
}

impl Stack {
    /// The matrix itself, where the kernels cannot do with more than one.
    pub fn single(mut self) -> Result<Matrix> {
        ensure!(self.parts.len() == 1, "tensors that belong together have different types");
        Ok(self.parts.remove(0).0)
    }
}

/// A row of a tensor, `None` for padding.
type Row<'a> = Option<(DType, &'a [u8])>;

pub fn stack(gpu: &Arc<Gpu>, kind: MemKind, g: &Gguf, names: &[String]) -> Result<Stack> {
    stack_ordered(gpu, kind, g, names, |_, row| row)
}

/// Like [`stack`], but row `r` of tensor `i` is taken from row `order(i, r)` of the file.
pub fn stack_ordered(
    gpu: &Arc<Gpu>,
    kind: MemKind,
    g: &Gguf,
    names: &[String],
    order: impl Fn(usize, usize) -> usize,
) -> Result<Stack> {
    let mut out = Stack { parts: vec![], starts: vec![], rows: 0 };
    let mut rows: Vec<Row> = vec![];
    let cols = g.tensor(&names[0])?.0.cols;
    ensure!(cols % 32 == 0, "{} has rows of {cols} weights, not a multiple of 32", names[0]);
    for (i, name) in names.iter().enumerate() {
        let (t, data) = g.tensor(name)?;
        ensure!(t.cols == cols, "{name} cannot be stacked: width differs");
        let stride = t.dtype.row_bytes(cols);
        out.starts.push(out.rows + rows.len() as u32);
        rows.extend((0..t.rows).map(|r| Some((t.dtype, &data[order(i, r) * stride..][..stride]))));
        rows.resize(rows.len().next_multiple_of(LANES), None);
        let layout = Layout::of(t.dtype, gpu.lanes);
        let next = names.get(i + 1).map(|n| g.tensor(n)).transpose()?;
        if next.is_none_or(|(n, _)| Layout::of(n.dtype, gpu.lanes) != layout) {
            rows.resize(rows.len().next_multiple_of(LANES * MAX_SHARED), None);
            let start = out.rows;
            out.rows += rows.len() as u32;
            out.parts.push((pack(gpu, kind, name, layout, cols / 32, &rows), start));
            rows.clear();
        }
    }
    Ok(out)
}

/// Round 32 floats to 8 bits with one scale.
fn to_bytes(v: &[f32]) -> (f16, [u8; 32]) {
    let scale = f16::from_f32(v.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0);
    let step = if scale.to_f32() > 0.0 { scale.to_f32() } else { 1.0 };
    (scale, std::array::from_fn(|i| (v[i] / step).round().clamp(-127.0, 127.0) as i8 as u8))
}

/// Spread 32 codes of up to 6 bits: 16 bytes of nibbles and 8 bytes with the upper bits.
fn split_codes(c: &[u8], codes: &mut [u8], high: &mut [u8]) {
    for j in 0..16 {
        codes[j] = (c[j] & 15) | ((c[j + 16] & 15) << 4);
        if high.len() == 8 {
            // Byte j%4 of each word holds the high bits of weights j%4 + 4n.
            high[j % 4] |= (c[j] >> 4) << (2 * (j / 4));
            high[4 + j % 4] |= (c[j + 16] >> 4) << (2 * (j / 4));
        }
    }
}

// The next four functions regroup a block of 32 rows and 32 columns, which has one row after the
// other, for matmul_lanes.wgsl. Lane 4 * g + l gets four weights each of the rows g, g + 8, g + 16
// and g + 24, from the columns 4 * l on and from 16 + 4 * l on.

/// Every lane's pieces as (lane, which of its eight, row, whether from the later columns, l).
fn pieces() -> impl Iterator<Item = (usize, usize, usize, usize, usize)> {
    (0..LANES * 8).map(|i| {
        let (lane, piece) = (i / 8, i % 8);
        (lane, piece, lane / 4 + piece / 2 * 8, piece % 2, lane % 4)
    })
}

/// Nibbles: the earlier columns are the low ones of a byte, before and after.
fn deal_nibbles(block: &mut [u8]) {
    let old = block.to_vec();
    for (lane, piece, row, later, l) in pieces().filter(|p| p.3 == 0) {
        block[lane * 16 + piece / 2 * 4..][..4].copy_from_slice(&old[row * 16 + later * 8 + l * 4..][..4]);
    }
}

fn deal_bytes(block: &mut [u8]) {
    let old = block.to_vec();
    for (lane, piece, row, later, l) in pieces() {
        block[lane * 32 + piece * 4..][..4].copy_from_slice(&old[row * 32 + later * 16 + l * 4..][..4]);
    }
}

/// Two bits per weight. Before: byte j of a word has columns j, j + 4, j + 8 and j + 12. After: byte
/// j has weight j of four pieces.
fn deal_high_bits(block: &mut [u8]) {
    let old = block.to_vec();
    block.fill(0);
    for (lane, piece, row, later, l) in pieces() {
        for j in 0..4 {
            let two = old[row * 8 + later * 4 + j] >> (2 * l) & 3;
            block[lane * 8 + piece / 4 * 4 + j] |= two << (2 * (piece % 4));
        }
    }
}

/// Two bytes per row: next to each other for rows g and g + 8.
fn deal_scales(block: &mut [u8]) {
    let old = block.to_vec();
    for row in 0..LANES {
        let to = (row & 16) + (row & 7) * 2 + (row >> 3 & 1);
        block[to * 2..][..2].copy_from_slice(&old[row * 2..][..2]);
    }
}

fn pack(gpu: &Arc<Gpu>, kind: MemKind, name: &str, layout: Layout, blocks: usize, rows: &[Row]) -> Matrix {
    let Layout { bits, mins, laned } = layout;
    // Bytes per block, and per 8 blocks for `wide`.
    let code_size = if bits == 8 { 32 } else { 16 };
    let high_size = if bits == 6 { 8 } else { 0 };
    let scale_size = if bits == 6 && !mins { 4 } else { 2 };
    let wide_size = if mins { 4 } else { 0 };
    let group = blocks * LANES;
    let n = rows.len() / LANES;
    let mut codes = vec![0u8; n * group * code_size];
    let mut scales = vec![0u8; n * group * scale_size];
    // One spare byte per group keeps the four iterators below equally long.
    let mut high = vec![0u8; n * (group * high_size).max(1)];
    let mut wide = vec![0u8; n * (group / 8 * wide_size).max(1)];
    codes
        .par_chunks_exact_mut(group * code_size)
        .zip(scales.par_chunks_exact_mut(group * scale_size))
        .zip(high.par_chunks_exact_mut((group * high_size).max(1)))
        .zip(wide.par_chunks_exact_mut((group / 8 * wide_size).max(1)))
        .zip(rows.par_chunks_exact(LANES))
        .for_each(|((((codes, scales), high), wide), rows)| {
            let mut floats = vec![];
            for (r, row) in rows.iter().enumerate() {
                let Some((dtype, row)) = *row else { continue };
                let mut split = |i: usize, c: &[u8]| {
                    split_codes(c, &mut codes[i * 16..][..16], &mut high[i * high_size..][..high_size])
                };
                let mut scale = |i: usize, b: &[u8]| scales[i * scale_size..][..scale_size].copy_from_slice(b);
                let at = |b: usize| b * LANES + r;
                match dtype {
                    DType::Q4_0 => {
                        for (b, src) in row.chunks_exact(18).enumerate() {
                            scale(at(b), &src[..2]);
                            codes[at(b) * 16..][..16].copy_from_slice(&src[2..]);
                        }
                    }
                    // As 6-bit codes around 32 instead of 5-bit ones around 16.
                    DType::Q5_0 => {
                        for (b, src) in row.chunks_exact(22).enumerate() {
                            split(at(b), &q5_0_codes(src).map(|c| c + 16));
                            scale(at(b), &[src[0], src[1], src[0], src[1]]);
                        }
                    }
                    DType::Q6K => {
                        for (s, src) in row.chunks_exact(210).enumerate() {
                            for (k, c) in q6k_codes(src).chunks_exact(32).enumerate() {
                                split(at(s * 8 + k), c);
                                let [a, b] = [0, 1].map(|h| f16::from_f32(q6k_scale(src, k * 2 + h)).to_le_bytes());
                                scale(at(s * 8 + k), &[a[0], a[1], b[0], b[1]]);
                            }
                        }
                    }
                    DType::Q4K | DType::Q5K => {
                        for (s, src) in row.chunks_exact(dtype.block().1).enumerate() {
                            let (all, factors) = (qk_codes(dtype, src), qk_factors(src));
                            for (k, c) in all.chunks_exact(32).enumerate() {
                                split(at(s * 8 + k), c);
                                scale(at(s * 8 + k), &factors[k]);
                            }
                            wide[at(s) * 4..][..4].copy_from_slice(&src[..4]);
                        }
                    }
                    DType::Q8_0 => {
                        for (b, src) in row.chunks_exact(34).enumerate() {
                            scale(at(b), &src[..2]);
                            codes[at(b) * 32..][..32].copy_from_slice(&src[2..]);
                        }
                    }
                    DType::F16 | DType::BF16 | DType::F32 => {
                        floats.resize(blocks * 32, 0.0);
                        dequantize(dtype, row, &mut floats);
                        for (b, v) in floats.chunks_exact(32).enumerate() {
                            let (step, bytes) = to_bytes(v);
                            scale(at(b), &step.to_le_bytes());
                            codes[at(b) * 32..][..32].copy_from_slice(&bytes);
                        }
                    }
                }
            }
            if laned {
                for block in codes.chunks_exact_mut(LANES * code_size) {
                    if bits == 8 { deal_bytes(block) } else { deal_nibbles(block) }
                }
                high.chunks_exact_mut((LANES * high_size).max(1)).filter(|_| bits == 6).for_each(deal_high_bits);
                if scale_size == 2 {
                    scales.chunks_exact_mut(LANES * 2).for_each(deal_scales);
                }
            }
        });
    Matrix {
        layout,
        blocks: blocks as u32,
        groups: n as u32,
        codes: gpu.upload(kind, name, &codes),
        scales: gpu.upload(kind, "scales", &scales),
        high: (bits == 6).then(|| gpu.upload(kind, "high bits", &high)),
        wide: mins.then(|| gpu.upload(kind, "wide scales", &wide)),
    }
}

/// Upload a lookup table. A row is its values as `i8`, then one `f16` scale for every 32 of them.
pub fn q8_table(gpu: &Arc<Gpu>, kind: MemKind, g: &Gguf, name: &str, cols: usize) -> Result<Buf> {
    let (t, data) = g.tensor(name)?;
    ensure!(t.cols == cols && cols % 64 == 0, "{name}: expected a table with rows of {cols} values");
    let size = cols + cols / 16;
    let mut out = vec![0u8; t.rows * size];
    let stride = t.dtype.row_bytes(t.cols);
    out.par_chunks_exact_mut(size).zip(data.par_chunks_exact(stride)).for_each(|(dst, row)| {
        if t.dtype != DType::Q8_0 {
            let mut v = vec![0.0; cols];
            dequantize(t.dtype, row, &mut v);
            for (b, v) in v.chunks_exact(32).enumerate() {
                let (step, codes) = to_bytes(v);
                dst[cols + b * 2..][..2].copy_from_slice(&step.to_le_bytes());
                dst[b * 32..][..32].copy_from_slice(&codes);
            }
            return;
        }
        for (b, src) in row.chunks_exact(34).enumerate() {
            dst[b * 32..][..32].copy_from_slice(&src[2..]);
            dst[cols + b * 2..][..2].copy_from_slice(&src[..2]);
        }
    });
    Ok(gpu.upload(kind, name, &out))
}

/// Upload `1 / rms` of every row of an embedding table.
pub fn row_scales(gpu: &Arc<Gpu>, kind: MemKind, g: &Gguf, name: &str, eps: f32) -> Result<Buf> {
    let (t, data) = g.tensor(name)?;
    let rows = data.par_chunks_exact(t.dtype.row_bytes(t.cols));
    let scales: Vec<f32> = rows
        .map_init(
            || vec![0f32; t.cols],
            |v, row| {
                dequantize(t.dtype, row, v);
                1.0 / (v.iter().map(|v| v * v).sum::<f32>() / t.cols as f32 + eps).sqrt()
            },
        )
        .collect();
    Ok(gpu.upload(kind, "embedding norms", bytemuck::cast_slice(&scales)))
}

/// Upload small float tensors back to back.
pub fn floats(gpu: &Arc<Gpu>, kind: MemKind, g: &Gguf, names: &[String]) -> Result<Buf> {
    let mut all = Vec::new();
    for n in names {
        all.extend(g.tensor_f32(n)?);
    }
    Ok(gpu.upload(kind, names.first().context("no tensor named")?, bytemuck::cast_slice(&all)))
}

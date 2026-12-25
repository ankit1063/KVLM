//! Re-packing of GGUF matrices for the GPU.
//!
//! A product kernel runs 32 rows per subgroup. Storing block `b` of rows `r..r+32` side by
//! side turns 32 scattered reads into one contiguous 512-byte run, which is what lets the
//! kernels get close to the memory bandwidth of the card.

use super::{Buf, Gpu, MemKind};
use crate::gguf::{DType, Gguf, q6k_codes, q6k_scale};
use anyhow::{Result, ensure};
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
    /// 4 (Q4_0) or 6 (Q6_K).
    pub bits: u32,
    /// Weight blocks (32 columns each) per row.
    pub blocks: u32,
    /// Row groups, including padding rows.
    pub groups: u32,
    pub codes: Buf,
    pub scales: Buf,
    /// Upper two bits of 6-bit codes.
    pub high: Option<Buf>,
}

/// Upload several Q4_0 tensors with equal input width as one matrix with stacked outputs.
/// Each tensor is padded to a multiple of 32 rows. One product then replaces several.
pub fn q4_stack(gpu: &Arc<Gpu>, kind: MemKind, g: &Gguf, names: &[String]) -> Result<Matrix> {
    let mut rows: Vec<Option<&[u8]>> = Vec::new();
    let mut cols = 0;
    for name in names {
        let (t, data) = g.tensor(name)?;
        ensure!(t.dtype == DType::Q4_0, "{name} is {:?}; KVLM's GPU path needs Q4_0 here", t.dtype);
        ensure!(cols == 0 || cols == t.cols, "{name} cannot be stacked: width differs");
        cols = t.cols;
        rows.extend(data.chunks_exact(t.dtype.row_bytes(t.cols)).map(Some));
        rows.resize(rows.len().next_multiple_of(LANES), None);
    }
    rows.resize(rows.len().next_multiple_of(LANES * MAX_SHARED), None);
    let blocks = cols / 32;
    let group = blocks * LANES;
    let mut codes = vec![0u8; rows.len() * blocks * 16];
    let mut scales = vec![0u8; rows.len() * blocks * 2];
    codes
        .par_chunks_exact_mut(group * 16)
        .zip(scales.par_chunks_exact_mut(group * 2))
        .zip(rows.par_chunks_exact(LANES))
        .for_each(|((codes, scales), rows)| {
            for (r, row) in rows.iter().enumerate() {
                let Some(row) = row else { continue };
                for (b, src) in row.chunks_exact(18).enumerate() {
                    let i = b * LANES + r;
                    scales[i * 2..][..2].copy_from_slice(&src[..2]);
                    codes[i * 16..][..16].copy_from_slice(&src[2..]);
                }
            }
        });
    Ok(Matrix {
        bits: 4,
        blocks: blocks as u32,
        groups: (rows.len() / LANES) as u32,
        codes: gpu.upload(kind, &names[0], &codes),
        scales: gpu.upload(kind, "scales", &scales),
        high: None,
    })
}

/// Upload the Q6_K output matrix (which is also the embedding table).
///
/// Every 32 weights become 16 bytes of low nibbles, 8 bytes of high bits and two `f16`
/// scales, arranged so that unpacking matches the 4-bit kernel plus two shifts.
pub fn q6(gpu: &Arc<Gpu>, kind: MemKind, g: &Gguf, name: &str) -> Result<Matrix> {
    let (t, data) = g.tensor(name)?;
    ensure!(t.dtype == DType::Q6K, "{name} is {:?}; KVLM's GPU path needs Q6_K here", t.dtype);
    let stride = t.dtype.row_bytes(t.cols);
    let rows = t.rows.next_multiple_of(LANES);
    let blocks = t.cols / 32;
    let group = blocks * LANES;
    let mut codes = vec![0u8; rows * blocks * 16];
    let mut high = vec![0u8; rows * blocks * 8];
    let mut scales = vec![0u8; rows * blocks * 4];
    codes
        .par_chunks_exact_mut(group * 16)
        .zip(high.par_chunks_exact_mut(group * 8))
        .zip(scales.par_chunks_exact_mut(group * 4))
        .zip(data.par_chunks(stride * LANES))
        .for_each(|(((codes, high), scales), rows)| {
            for (r, row) in rows.chunks_exact(stride).enumerate() {
                for (s, src) in row.chunks_exact(210).enumerate() {
                    let all = q6k_codes(src);
                    for (k, c) in all.chunks_exact(32).enumerate() {
                        let i = (s * 8 + k) * LANES + r;
                        for j in 0..16 {
                            codes[i * 16 + j] = (c[j] & 15) | ((c[j + 16] & 15) << 4);
                            // Byte j%4 of each word holds the high bits of weights j%4 + 4n.
                            high[i * 8 + j % 4] |= (c[j] >> 4) << (2 * (j / 4));
                            high[i * 8 + 4 + j % 4] |= (c[j + 16] >> 4) << (2 * (j / 4));
                        }
                        for half in 0..2 {
                            let v = f16::from_f32(q6k_scale(src, k * 2 + half));
                            scales[i * 4 + half * 2..][..2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
        });
    Ok(Matrix {
        bits: 6,
        blocks: blocks as u32,
        groups: (rows / LANES) as u32,
        codes: gpu.upload(kind, name, &codes),
        scales: gpu.upload(kind, "scales", &scales),
        high: Some(gpu.upload(kind, "high bits", &high)),
    })
}

/// Upload a Q8_0 lookup table: per row, 64 words of `i8` then 8 `f16` scales.
pub fn q8_table(gpu: &Arc<Gpu>, kind: MemKind, g: &Gguf, name: &str) -> Result<Buf> {
    let (t, data) = g.tensor(name)?;
    ensure!(t.dtype == DType::Q8_0 && t.cols == 256, "{name}: expected a 256-wide Q8_0 table");
    let mut out = vec![0u8; t.rows * 272];
    for (dst, row) in out.chunks_exact_mut(272).zip(data.chunks_exact(t.dtype.row_bytes(t.cols))) {
        for (b, src) in row.chunks_exact(34).enumerate() {
            dst[b * 32..][..32].copy_from_slice(&src[2..]);
            dst[256 + b * 2..][..2].copy_from_slice(&src[..2]);
        }
    }
    Ok(gpu.upload(kind, name, &out))
}

/// Upload small float tensors back to back.
pub fn floats(gpu: &Arc<Gpu>, kind: MemKind, g: &Gguf, names: &[String]) -> Result<Buf> {
    let mut all = Vec::new();
    for n in names {
        all.extend(g.tensor_f32(n)?);
    }
    Ok(gpu.upload(kind, &names[0], bytemuck::cast_slice(&all)))
}

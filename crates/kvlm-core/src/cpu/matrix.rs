//! 4-bit matrix products on the processor, for layers that do not fit on the graphics card.
//!
//! Eight rows lie side by side, four columns of each at a time, which is what one AVX2
//! multiply-add takes. Everything one thread needs for 8 rows and 256 columns is a single run of
//! memory, so that a product reads the weights strictly in order.
//!
//! The arithmetic is that of the GPU kernels: inputs are rounded to 8 bits with one scale for
//! every 32 values, and the sums of a block are exact integers. A token's result never depends on
//! which other tokens are computed along with it.

use super::pool::Pool;
use crate::gguf::{DType, Gguf, qk_codes, qk_factors};
use anyhow::{Result, ensure};
use rayon::prelude::*;

/// Rows side by side.
pub const LANES: usize = 8;
/// Columns that share a scale and a minimum in full precision.
const WIDE: usize = 256;
/// Bytes of 8 rows by 256 columns: two half floats per row, then per 32 columns and row a factor
/// of the scale, the same for the minimum, then the nibbles.
const HEAD: usize = LANES * 4 + 2 * 8 * LANES;
const RUN: usize = HEAD + LANES * WIDE / 2;
/// Tokens computed in one go. As many sums as fit in the registers.
const TILE: usize = 8;

/// A Q4_K matrix.
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    data: Vec<u8>,
}

/// Inputs of a product, one token after the other, rounded to 8 bits.
#[derive(Default)]
pub struct Input {
    cols: usize,
    /// Four values each.
    q: Vec<[i8; 4]>,
    /// Per 32 values: the scale, and the sum of the values after scaling.
    scale: Vec<f32>,
    sum: Vec<f32>,
}

impl Input {
    pub fn set(&mut self, pool: &Pool, x: &[f32], cols: usize) {
        self.cols = cols;
        self.q.resize(x.len() / 4, [0; 4]);
        self.scale.resize(x.len() / 32, 0.0);
        self.sum.resize(x.len() / 32, 0.0);
        let (q, scale, sum) = (Shared::new(&mut self.q), Shared::new(&mut self.scale), Shared::new(&mut self.sum));
        pool.run(x.len() / cols, |t| {
            // SAFETY: every token has its own part of the three lists.
            let (q, scale, sum) = unsafe {
                (q.part(t * cols / 4, cols / 4), scale.part(t * cols / 32, cols / 32), sum.part(t * cols / 32, cols / 32))
            };
            for (b, v) in x[t * cols..][..cols].chunks_exact(32).enumerate() {
                let most = v.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let step = most / 127.0;
                let back = if step > 0.0 { 1.0 / step } else { 0.0 };
                let mut total = 0i32;
                for (q, v) in q[b * 8..][..8].iter_mut().zip(v.chunks_exact(4)) {
                    for (q, v) in q.iter_mut().zip(v) {
                        *q = (v * back).round_ties_even() as i8;
                        total += *q as i32;
                    }
                }
                scale[b] = step;
                sum[b] = total as f32 * step;
            }
        });
    }
    /// The rounded values and the scales of one token.
    pub fn row(&self, t: usize) -> (&[u8], &[f32]) {
        let q: &[u8] = bytemuck::cast_slice(&self.q[t * self.cols / 4..][..self.cols / 4]);
        (q, &self.scale[t * self.cols / 32..][..self.cols / 32])
    }
    fn tokens(&self) -> usize {
        self.q.len() * 4 / self.cols.max(1)
    }
}

/// A list that threads write disjoint parts of.
pub struct Shared<T>(*mut T, usize);
unsafe impl<T: Send> Sync for Shared<T> {}
unsafe impl<T: Send> Send for Shared<T> {}
impl<T> Shared<T> {
    pub fn new(list: &mut [T]) -> Self {
        Self(list.as_mut_ptr(), list.len())
    }
    /// # Safety
    /// The memory has to be writable for as long as this is used.
    pub unsafe fn from_raw(start: *mut T, len: usize) -> Self {
        Self(start, len)
    }
    /// # Safety
    /// No two threads may ask for overlapping parts, and the list has to outlive them.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, start: usize, len: usize) -> &mut [T] {
        assert!(start + len <= self.1);
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

impl Matrix {
    /// Row `r` is taken from row `order(r)` of the file.
    pub fn load(g: &Gguf, name: &str, order: impl Fn(usize) -> usize + Sync) -> Result<Self> {
        let (t, src) = g.tensor(name)?;
        ensure!(
            t.dtype == DType::Q4K && t.rows % LANES == 0,
            "{name}: only Q4_K layers can run on the processor so far"
        );
        Ok(Self::pack(src, t.rows, t.cols, order))
    }

    pub fn pack(src: &[u8], rows: usize, cols: usize, order: impl Fn(usize) -> usize + Sync) -> Self {
        let stride = DType::Q4K.row_bytes(cols);
        let runs = cols / WIDE;
        let mut data = vec![0u8; rows / LANES * runs * RUN];
        data.par_chunks_exact_mut(runs * RUN).enumerate().for_each(|(group, dst)| {
            for r in 0..LANES {
                let row = &src[order(group * LANES + r) * stride..][..stride];
                for (dst, s) in dst.chunks_exact_mut(RUN).zip(row.chunks_exact(144)) {
                    dst[r * 2..][..2].copy_from_slice(&s[..2]);
                    dst[16 + r * 2..][..2].copy_from_slice(&s[2..4]);
                    for (k, [scale, min]) in qk_factors(s).into_iter().enumerate() {
                        dst[32 + k * 8 + r] = scale;
                        dst[96 + k * 8 + r] = min;
                    }
                    // Each 32 bytes: columns c..c+4 of the 8 rows in the low halves, columns
                    // c+16..c+20 in the high ones, as the GPU's kernels want them too.
                    for (c, code) in qk_codes(DType::Q4K, s).into_iter().enumerate() {
                        let (k, late, quarter) = (c / 32, c % 32 / 16, c % 16 / 4);
                        dst[HEAD + k * 128 + quarter * 32 + r * 4 + c % 4] |= code << (late * 4);
                    }
                }
            }
        });
        Self { rows, cols, data }
    }

    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// The matrix as [`crate::gpu`] stores it for its matrix units: nibbles, factors, and scales
    /// with minimums. See weights.rs there. The first two lists are written in groups of 32 rows
    /// by 32 columns, the last one in groups of 32 rows by 256 columns.
    pub fn write_laned(&self, pool: &Pool, codes: &Shared<u8>, factors: &Shared<u8>, wide: &Shared<u8>) {
        let runs = self.cols / WIDE;
        assert!(self.rows % 32 == 0);
        pool.run(self.rows / 32, |g| {
            // SAFETY: every group of rows has its own part.
            let (codes, factors, wide) = unsafe {
                let blocks = runs * 8;
                (codes.part(g * blocks * 512, blocks * 512), factors.part(g * blocks * 64, blocks * 64), wide.part(g * runs * 128, runs * 128))
            };
            // Four times eight rows.
            let quarters: [&[u8]; 4] = std::array::from_fn(|q| &self.data[(g * 4 + q) * runs * RUN..][..runs * RUN]);
            for s in 0..runs {
                let run = quarters.map(|q| &q[s * RUN..][..RUN]);
                // The lists may be memory that only takes whole lines quickly, so each piece is
                // put together here first.
                let mut line = [0u8; 128];
                for (q, run) in run.iter().enumerate() {
                    for r in 0..LANES {
                        let to = &mut line[(q * 8 + r) * 4..][..4];
                        to[..2].copy_from_slice(&run[r * 2..][..2]);
                        to[2..].copy_from_slice(&run[16 + r * 2..][..2]);
                    }
                }
                wide[s * 128..][..128].copy_from_slice(&line);
                for k in 0..8 {
                    let mut line = [0u8; 64];
                    let mut block = [0u8; 512];
                    for (q, run) in run.iter().enumerate() {
                        for r in 0..LANES {
                            let to = q / 2 * 32 + (r * 2 + q % 2) * 2;
                            line[to] = run[32 + k * 8 + r];
                            line[to + 1] = run[96 + k * 8 + r];
                        }
                        for (l, from) in run[HEAD + k * 128..][..128].chunks_exact(32).enumerate() {
                            for (r, from) in from.chunks_exact(4).enumerate() {
                                block[(r * 4 + l) * 16 + q * 4..][..4].copy_from_slice(from);
                            }
                        }
                    }
                    factors[(s * 8 + k) * 64..][..64].copy_from_slice(&line);
                    codes[(s * 8 + k) * 512..][..512].copy_from_slice(&block);
                }
            }
        });
    }

    /// `out[token][row] = row * x[token]`
    pub fn mul(&self, pool: &Pool, x: &Input, out: &mut [f32]) {
        let tokens = x.tokens();
        assert!(x.cols == self.cols && out.len() == tokens * self.rows);
        let (run, groups) = (self.cols / WIDE * RUN, self.rows / LANES);
        // Pieces small enough that slow cores do not keep the fast ones waiting.
        let piece = (groups / 128).max(1);
        let out = Shared::new(out);
        let kernel = kernel();
        pool.run(groups.div_ceil(piece), |i| {
            let mut sums = vec![[0f32; LANES]; tokens];
            for g in i * piece..((i + 1) * piece).min(groups) {
                sums.fill([0.0; LANES]);
                // SAFETY: the kernel was picked for this processor, and the lengths fit.
                unsafe { kernel(&self.data[g * run..][..run], x, &mut sums) };
                for (t, s) in sums.iter().enumerate() {
                    // SAFETY: the group's rows belong to this thread alone.
                    unsafe { out.part(t * self.rows + g * LANES, LANES) }.copy_from_slice(s);
                }
            }
        });
    }
}

type Kernel = unsafe fn(&[u8], &Input, &mut [[f32; LANES]]);

fn kernel() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::env::var_os("KVLM_PLAIN_CPU").is_some() {
            return plain;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            return if is_x86_feature_detected!("avxvnni") { x86::vnni } else { x86::avx2 };
        }
    }
    plain
}

/// The product as a formula. The fast kernels below have to give the same bits.
unsafe fn plain(data: &[u8], x: &Input, sums: &mut [[f32; LANES]]) {
    for (s, run) in data.chunks_exact(RUN).enumerate() {
        for (t, sum) in sums.iter_mut().enumerate() {
            let at = t * x.cols + s * WIDE;
            for k in 0..8 {
                for r in 0..LANES {
                    let codes = &run[HEAD + k * 128..][..128];
                    let mut total = 0i32;
                    for (c, q) in x.q[at / 4 + k * 8..][..8].iter().enumerate() {
                        for (j, q) in q.iter().enumerate() {
                            total += (codes[c % 4 * 32 + r * 4 + j] >> (c / 4 * 4) & 15) as i32 * *q as i32;
                        }
                    }
                    let scale = crate::gguf::read_f16(&run[r * 2..]) * run[32 + k * 8 + r] as f32;
                    let min = crate::gguf::read_f16(&run[16 + r * 2..]) * run[96 + k * 8 + r] as f32;
                    let b = at / 32 + k;
                    sum[r] = (total as f32).mul_add(scale * x.scale[b], sum[r]);
                    sum[r] = (-min).mul_add(x.sum[b], sum[r]);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    macro_rules! kernel {
        ($name:ident, $features:literal, |$acc:ident, $w:ident, $q:ident| $add:expr, |$sum:ident| $finish:expr) => {
            #[target_feature(enable = $features)]
            pub unsafe fn $name(data: &[u8], x: &Input, sums: &mut [[f32; LANES]]) {
                #[target_feature(enable = $features)]
                unsafe fn tile<const T: usize>(run: *const u8, x: &Input, at: usize, sums: *mut [f32; LANES]) {
                    unsafe {
                        let nibble = _mm256_set1_epi8(15);
                        let scale = _mm256_cvtph_ps(_mm_loadu_si128(run.cast()));
                        let min = _mm256_cvtph_ps(_mm_loadu_si128(run.add(16).cast()));
                        let factor = |at: usize| _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(run.add(at).cast())));
                        let q = x.q.as_ptr().cast::<i32>().add(at / 4);
                        let (xs, xm) = (x.scale.as_ptr().add(at / 32), x.sum.as_ptr().add(at / 32));
                        for k in 0..8 {
                            let mut acc = [_mm256_setzero_si256(); T];
                            for c in 0..4 {
                                let both = _mm256_loadu_si256(run.add(HEAD + k * 128 + c * 32).cast());
                                let low = _mm256_and_si256(both, nibble);
                                let high = _mm256_and_si256(_mm256_srli_epi16(both, 4), nibble);
                                for (t, acc) in acc.iter_mut().enumerate() {
                                    let q = q.add(t * x.cols / 4 + k * 8 + c);
                                    for ($w, i) in [(low, 0), (high, 4)] {
                                        let $q = _mm256_set1_epi32(*q.add(i));
                                        let $acc = *acc;
                                        *acc = $add;
                                    }
                                }
                            }
                            let (scale, min) = (_mm256_mul_ps(scale, factor(32 + k * 8)), _mm256_mul_ps(min, factor(96 + k * 8)));
                            for (t, $sum) in acc.into_iter().enumerate() {
                                let to = sums.add(t).cast::<f32>();
                                let b = t * x.cols / 32 + k;
                                let scale = _mm256_mul_ps(scale, _mm256_set1_ps(*xs.add(b)));
                                let sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps($finish), scale, _mm256_loadu_ps(to));
                                _mm256_storeu_ps(to, _mm256_fnmadd_ps(min, _mm256_set1_ps(*xm.add(b)), sum));
                            }
                        }
                    }
                }
                for (s, run) in data.chunks_exact(RUN).enumerate() {
                    let n = sums.len();
                    let mut t = 0;
                    while t < n {
                        let (at, to) = (t * x.cols + s * WIDE, unsafe { sums.as_mut_ptr().add(t) });
                        // SAFETY: `at` and `to` stay within the tokens of `x` and `sums`.
                        t += unsafe {
                            match n - t {
                                TILE.. => { tile::<TILE>(run.as_ptr(), x, at, to); TILE }
                                4.. => { tile::<4>(run.as_ptr(), x, at, to); 4 }
                                2.. => { tile::<2>(run.as_ptr(), x, at, to); 2 }
                                _ => { tile::<1>(run.as_ptr(), x, at, to); 1 }
                            }
                        };
                    }
                }
            }
        };
    }

    kernel!(vnni, "avx2,fma,f16c,avxvnni", |acc, w, q| _mm256_dpbusd_avx_epi32(acc, w, q), |sum| sum);
    // Eight products of at most 2 * 15 * 127 fit in 16 bits.
    kernel!(
        avx2,
        "avx2,fma,f16c",
        |acc, w, q| _mm256_add_epi16(acc, _mm256_maddubs_epi16(w, q)),
        |sum| _mm256_madd_epi16(sum, _mm256_set1_epi16(1))
    );

    #[cfg(test)]
    pub const ALL: [(&str, Kernel); 2] = [("vnni", vnni), ("avx2", avx2)];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::dequantize;

    #[test]
    fn kernels_agree_with_the_formula() {
        let (rows, cols, tokens) = (16, 512, 15);
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 16
        };
        let mut src: Vec<u8> = (0..rows * cols / 256 * 144).map(|_| next() as u8).collect();
        for b in src.chunks_exact_mut(144) {
            b[..2].copy_from_slice(&half::f16::from_f32(0.001 + (next() % 100) as f32 * 1e-5).to_le_bytes());
            b[2..4].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
        }
        let m = Matrix::pack(&src, rows, cols, |r| r);
        let x: Vec<f32> = (0..tokens * cols).map(|_| next() as f32 / 32768.0 - 1.0).collect();
        let mut input = Input::default();
        let pool = Pool::new(3);
        input.set(&pool, &x, cols);
        let run = cols / WIDE * RUN;
        let of = |kernel: Kernel, tokens: usize| {
            let mut sums = vec![[0f32; LANES]; tokens];
            unsafe { kernel(&m.data[run..][..run], &input, &mut sums) };
            sums
        };
        let want = of(plain, tokens);
        // Close to the exact product.
        let mut row = vec![0.0; cols];
        dequantize(DType::Q4K, &src[8 * cols / 256 * 144..], &mut row);
        for t in 0..tokens {
            let exact: f32 = row.iter().zip(&x[t * cols..]).map(|(a, b)| a * b).sum();
            assert!((want[t][0] - exact).abs() < 0.05, "{} {exact}", want[t][0]);
        }
        #[cfg(target_arch = "x86_64")]
        for (name, kernel) in x86::ALL {
            if name == "vnni" && !is_x86_feature_detected!("avxvnni") || !is_x86_feature_detected!("avx2") {
                continue;
            }
            for n in [1, 2, 5, tokens] {
                assert_eq!(of(kernel, n), want[..n], "{name} with {n} tokens");
            }
        }
        let mut out = vec![0.0; tokens * rows];
        m.mul(&pool, &input, &mut out);
        for t in 0..tokens {
            assert_eq!(out[t * rows + 8..][..8], want[t]);
        }
    }
}

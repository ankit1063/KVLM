//! Skimming: most layers of a model read only the parts of a very long prompt that matter for its
//! end. The idea is UniPrefill's (arXiv 2605.06221); how the parts are picked is our own.
//!
//! The first section of the layers reads everything. Then the attention of the last tokens, mostly
//! the question, in the last of these layers tells how much each piece of the text matters. The
//! best pieces go on through the next section, which picks again for the last one.
//!
//! This is lossy, and the picked parts depend on the question. So it is off unless asked for.

use rayon::prelude::*;

/// Tokens that are kept or dropped together.
const PIECE: usize = 64;
/// Tokens at both ends of the prompt that are always kept.
const ENDS: usize = 128;
/// The last tokens, mostly the question, do the scoring. With 128 as in the paper, half of them
/// were often still text, and facts from the text ranked far lower.
pub(crate) const JUDGES: usize = 32;

/// Where to pick, and how much to keep.
pub(crate) struct Step {
    /// The share of the layers before it.
    pub depth: f32,
    /// The share of the prompt that is kept.
    keep: f32,
    /// Whether the head that cares most about a piece decides, or the average of all heads. In
    /// the middle of a model a few heads look things up. Before that no single one is reliable.
    by_best_head: bool,
}

/// Found with `skimcheck` on Qwen3 4B: the pieces with a fact that was asked for ranked in the best
/// 22% at the first step and in the best 6% at the second.
pub(crate) const STEPS: [Step; 2] = [
    Step { depth: 0.36, keep: 0.35, by_best_head: false },
    Step { depth: 0.61, keep: 0.12, by_best_head: true },
];
/// Prompts with fewer new tokens are read in full.
pub(crate) const WORTHWHILE: usize = 4096;

/// The keys of all tokens and the queries of the last ones, in one layer.
pub struct Layer<'a> {
    /// Cache entries `[token][kv head]` as described in kv.wgsl.
    pub keys: &'a [u32],
    pub key_bits: u32,
    /// `[token][head][value]`
    pub queries: &'a [f32],
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl Layer<'_> {
    fn decode(&self, entry: &[u32], out: &mut [f32]) {
        let codes = self.head_dim * self.key_bits as usize / 32;
        let half = |w: u32, i: usize| half::f16::from_bits((w >> (16 * (i % 2))) as u16).to_f32();
        for (i, v) in out.iter_mut().enumerate() {
            let scale = || half(entry[codes + i / 64], i / 32);
            *v = match self.key_bits {
                16 => half(entry[i / 2], i),
                8 => (entry[i / 4] >> (8 * (i % 4))) as i8 as f32 * scale(),
                _ => ((entry[i / 8] >> (4 * (i % 8)) << 28) as i32 >> 28) as f32 * scale(),
            };
        }
    }

    /// The share of its attention that every head gives to every piece of the text, on average over
    /// the queries: `[piece][head]`.
    pub fn shares_by_head(&self) -> Vec<Vec<f32>> {
        let (d, kvh) = (self.head_dim, self.kv_heads);
        let words = d * self.key_bits as usize / 32 + if self.key_bits == 16 { 0 } else { d.div_ceil(64) };
        let rows = self.queries.len() / d;
        let scale = 1.0 / (d as f32).sqrt();
        // For every piece and query the logarithm of the summed exponentials of its scores.
        let sums: Vec<Vec<f32>> = self
            .keys
            .par_chunks(PIECE * kvh * words)
            .map(|piece| {
                let mut key = vec![0.0; d];
                let (mut peak, mut sum) = (vec![f32::MIN; rows], vec![0f32; rows]);
                for (i, entry) in piece.chunks(words).enumerate() {
                    self.decode(entry, &mut key);
                    let same = |row: &usize| row % self.heads * kvh / self.heads == i % kvh;
                    for row in (0..rows).filter(same) {
                        let s = dot(&self.queries[row * d..][..d], &key) * scale;
                        if s > peak[row] {
                            sum[row] = sum[row] * (peak[row] - s).exp() + 1.0;
                            peak[row] = s;
                        } else {
                            sum[row] += (s - peak[row]).exp();
                        }
                    }
                }
                peak.iter().zip(&sum).map(|(p, s)| p + s.ln()).collect()
            })
            .collect();
        let mut shares = vec![vec![0f32; self.heads]; sums.len()];
        for row in 0..rows {
            let top = sums.iter().map(|s| s[row]).fold(f32::MIN, f32::max);
            let total: f32 = sums.iter().map(|s| (s[row] - top).exp()).sum();
            for (share, s) in shares.iter_mut().zip(&sums) {
                share[row % self.heads] += (s[row] - top).exp() / total * self.heads as f32 / rows as f32;
            }
        }
        shares
    }

    fn scores(&self, by_best_head: bool) -> Vec<f32> {
        let shares = self.shares_by_head();
        shares.iter().map(|s| s.iter().copied().fold(0.0, if by_best_head { f32::max } else { |a, b| a + b })).collect()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; 16];
    for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum()
}

/// Which of the `n` tokens that a section has read go on after step `index`: both ends, and the
/// best pieces.
pub(crate) fn pick(layer: &Layer, n: usize, index: usize) -> Vec<u32> {
    let step = &STEPS[index];
    // Of what is still there.
    let before = index.checked_sub(1).map_or(1.0, |i| STEPS[i].keep);
    choose(&layer.scores(step.by_best_head), n, step.keep / before)
}

fn choose(scores: &[f32], n: usize, keep: f32) -> Vec<u32> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order.truncate((scores.len() as f32 * keep).ceil() as usize);
    let mut kept = vec![false; scores.len()];
    order.iter().for_each(|&i| kept[i] = true);
    (0..n).filter(|&t| t < ENDS || t + ENDS >= n || kept[t / PIECE]).map(|t| t as u32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_ends_and_the_best_pieces() {
        // 640 tokens in 10 pieces.
        let mut shares = vec![0.01; 10];
        shares[4] = 0.9;
        let kept = choose(&shares, 640, 0.1);
        assert_eq!(kept.len(), 128 + 64 + 128);
        assert!(kept.contains(&256) && kept.contains(&319) && !kept.contains(&320));
        assert_eq!(choose(&shares, 640, 1.0).len(), 640);
    }

    #[test]
    fn finds_the_key_a_query_looks_for() {
        // Half-float keys of 32 values: only token 200 points the same way as the query.
        let (d, n) = (32, 320);
        let one = half::f16::from_f32(4.0).to_bits() as u32;
        let mut keys = vec![0u32; n * d / 2];
        keys[200 * d / 2..][..d / 2].fill(one | one << 16);
        let layer = Layer { keys: &keys, key_bits: 16, queries: &[4.0; 32], heads: 1, kv_heads: 1, head_dim: d };
        let shares = layer.scores(true);
        assert_eq!(shares.len(), 5);
        assert!(shares[3] > 0.999, "{shares:?}");
        assert!((shares.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
}

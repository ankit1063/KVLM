//! Turns the GPU's candidate list into one token.

/// Sampling settings. `Default` is LiquidAI's recommendation for LFM3.
/// [`recommended`](Self::recommended) has those of the other families.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    /// 0 means greedy.
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// Applies to every token already in the context. 1 means off.
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 0.1, top_k: 50, top_p: 1.0, repeat_penalty: 1.1, seed: 0 }
    }
}

impl SamplingParams {
    /// What the makers of a model recommend, by the architecture in its file.
    pub fn recommended(arch: &str, thinking: bool) -> Self {
        let p = |temperature, top_k, top_p| Self { temperature, top_k, top_p, repeat_penalty: 1.0, seed: 0 };
        match arch {
            "loopres" => p(0.6, 20, 0.95),
            "qwen3" if thinking => p(0.6, 20, 0.95),
            "qwen3" => p(0.7, 20, 0.8),
            "gemma3" | "muse-glimmer" => p(1.0, 64, 0.95),
            "llama" => p(0.6, 50, 0.9),
            "mistral3" => p(0.15, 50, 1.0),
            _ => Self::default(),
        }
    }
    pub fn greedy() -> Self {
        Self { temperature: 0.0, repeat_penalty: 1.0, ..Self::default() }
    }
    /// Plain argmax needs no CPU involvement and can be queued ahead on the GPU.
    pub fn is_pure_greedy(&self) -> bool {
        self.temperature <= 0.0 && self.repeat_penalty == 1.0
    }
}

/// Divide positive and multiply negative logits, as in the CTRL paper and Hugging Face.
pub fn penalize(logit: f32, penalty: f32) -> f32 {
    if logit > 0.0 { logit / penalty } else { logit * penalty }
}

/// PCG. The same as in accept.wgsl.
fn hash(x: u32) -> u32 {
    let v = x.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((v >> ((v >> 28) + 4)) ^ v).wrapping_mul(277803737);
    (w >> 22) ^ w
}

/// Its random numbers depend only on the seed and on how many tokens came before.
pub struct Sampler {
    params: SamplingParams,
    key: u32,
    /// Tokens picked so far.
    at: u32,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        Self { params, key: hash(params.seed as u32 ^ hash((params.seed >> 32) as u32)), at: 0 }
    }

    /// The settings as accept.wgsl reads them. There are `cands` candidates.
    pub(crate) fn for_gpu(&self, cands: usize) -> [u32; 4] {
        let p = &self.params;
        let keep = if p.top_k == 0 { cands } else { p.top_k.min(cands) };
        [p.temperature.to_bits(), keep as u32, p.top_p.to_bits(), self.key]
    }

    /// In `[0, 1)`.
    fn uniform(&self) -> f64 {
        (hash(self.at ^ self.key) >> 8) as f64 / (1 << 24) as f64
    }

    /// Pick from `cands`, which are sorted best first. `fresh` are tokens that first
    /// appeared after the GPU computed the logits, so they still have to get their penalty here.
    pub fn pick(&mut self, cands: &mut Vec<(u32, f32)>, fresh: &[u32]) -> u32 {
        let mut u = self.uniform();
        self.at += 1;
        let p = self.params;
        if p.repeat_penalty != 1.0 && !fresh.is_empty() {
            for c in cands.iter_mut().filter(|c| fresh.contains(&c.0)) {
                c.1 = penalize(c.1, p.repeat_penalty);
            }
            cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        let best = cands[0];
        if p.temperature <= 0.0 {
            return best.0;
        }
        let keep = if p.top_k == 0 { cands.len() } else { p.top_k.min(cands.len()) };
        let probs: Vec<f64> =
            cands[..keep].iter().map(|c| (((c.1 - best.1) / p.temperature) as f64).exp()).collect();
        // Nucleus: the smallest prefix that reaches top_p of the mass.
        let total: f64 = probs.iter().sum();
        let mut mass = 0.0;
        let mut n = 0;
        while n < keep && (n == 0 || mass < p.top_p as f64 * total) {
            mass += probs[n];
            n += 1;
        }
        u *= mass;
        for (c, w) in cands.iter().zip(&probs[..n]) {
            u -= w;
            if u < 0.0 {
                return c.0;
            }
        }
        cands[n - 1].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_the_best_after_penalties() {
        let mut s = Sampler::new(SamplingParams { temperature: 0.0, repeat_penalty: 2.0, ..Default::default() });
        assert_eq!(s.pick(&mut vec![(1, 5.0), (2, 4.0)], &[]), 1);
        assert_eq!(s.pick(&mut vec![(1, 5.0), (2, 4.0)], &[1]), 2);
    }

    #[test]
    fn samples_follow_the_distribution() {
        let mut s = Sampler::new(SamplingParams { temperature: 1.0, repeat_penalty: 1.0, ..Default::default() });
        // Odds of 3 : 1.
        let n = (0..20_000).filter(|_| s.pick(&mut vec![(1, 3f32.ln()), (2, 0.0)], &[]) == 1).count();
        assert!((n as f64 / 20_000.0 - 0.75).abs() < 0.02, "{n}");
    }

    #[test]
    fn top_p_and_top_k_cut_the_tail() {
        let mut s = Sampler::new(SamplingParams { temperature: 1.0, top_p: 0.5, ..Default::default() });
        assert!((0..500).all(|_| s.pick(&mut vec![(1, 1.0), (2, 0.0), (3, 0.0)], &[]) == 1));
        let mut s = Sampler::new(SamplingParams { temperature: 5.0, top_k: 2, ..Default::default() });
        assert!((0..500).all(|_| s.pick(&mut vec![(1, 1.0), (2, 0.9), (3, 0.8)], &[]) != 3));
    }
}

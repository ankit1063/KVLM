//! Developer tool: process the same tokens many times and report any run that differs.
use kvlm_core::{gguf::Gguf, gpu::*, tokenizer::Tokenizer};
use std::collections::BTreeMap;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&a[0])?;
    let tok = Tokenizer::from_gguf(&g)?;
    let ids: Vec<u32> = tok.encode(&"The quick brown fox jumps over the lazy dog. It was a cold day in 1987, and nobody knew why. ".repeat(20), false).into_iter().take(321).collect();
    let m = GpuModel::load(Gpu::new(None)?, &g, None, KvPrecision::Q8, |_| {})?;
    for (n, chunk, reps) in [(27usize, 27usize, 150), (32, 32, 150), (32, 16, 100), (256, 256, 40), (24, 1, 25)] {
        let mut seen: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for r in 0..reps {
            for past in (0..n).step_by(chunk) {
                m.write_state(StateHead { past: past as u32, n: chunk as u32, penalty: 1.0, ..Default::default() }, &ids[past..past + chunk]);
                let mut e = m.gpu.device.create_command_encoder(&Default::default());
                m.record(&mut e, Pass::Prompt { n: chunk, sample: past + chunk == n });
                m.gpu.queue.submit([e.finish()]);
            }
            let l = m.read_logits()?;
            let h = l.iter().fold(0xcbf29ce484222325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
            seen.entry(h).or_default().push(r);
        }
        println!("{n} tokens in batches of {chunk}: {} distinct results in {reps} runs: {:?}", seen.len(), seen.values().map(|v| (v.len(), v[0])).collect::<Vec<_>>());
    }
    Ok(())
}

//! Compare layers on the processor with the plain reference: `cpucheck model.gguf [tokens]`.

use kvlm_core::{config::ModelConfig, cpu::layers::Layers, gguf::Gguf, reference};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&a[0])?;
    let c = ModelConfig::from_gguf(&g)?;
    let n: usize = a.get(1).map_or(40, |n| n.parse().unwrap());
    let ids: Vec<u32> = (0..n as u32).map(|i| i * 37 % 250).collect();
    let want = reference::forward(&g, &c, &ids)?.layer_inputs;
    let count = c.layers.len() - 1;
    let mut l = Layers::load(&g, &c, count, |_| {})?;
    let w = c.hidden;
    // Once token by token, once in uneven batches.
    let mut runs = vec![];
    for sizes in [vec![1; n], vec![7, 1, 16, n - 24]] {
        l.caches.iter_mut().for_each(|c| *c = Default::default());
        l.reserve(4096, c.sliding_window + 256);
        let mut got = vec![vec![0f32; 0]; count + 1];
        let mut past = 0;
        for size in sizes {
            let mut h = want[0].d[past * w..(past + size) * w].to_vec();
            l.run(count, &mut h, past, |_, il, h| got[il].extend_from_slice(h));
            past += size;
        }
        runs.push(got);
    }
    println!("same bits in any batch: {}", runs[0] == runs[1]);
    for il in 0..=count {
        let (a, b) = (&runs[0][il], &want[il].d);
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a * b) as f64).sum::<f64>();
        let last = |v: &[f32]| v[(n - 1) * w..].to_vec();
        let cos = |a: &[f32], b: &[f32]| dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        println!("input of layer {il}: similarity {:.6}, last token {:.6}", cos(a, b), cos(&last(a), &last(b)));
    }
    Ok(())
}

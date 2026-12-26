//! Developer tool: does the same step always take the same time?
//! `steady model.gguf [seconds] [context length] [idle] [batch] [f16|q8|mixed|q4]`
//! `idle` seconds pass after the first step.
//!
//! Repeats one prompt batch and splits its time into work on the GPU and everything else. Then it
//! compares every kernel in the slowest steps with the same kernel in a normal step.
use kvlm_core::{gguf::Gguf, gpu::*};
use std::{collections::BTreeMap, time::Instant};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let seconds: f64 = a.get(1).map_or(20.0, |s| s.parse().unwrap());
    let past: usize = a.get(2).map_or(2048, |s| s.parse().unwrap());
    let batch: usize = a.get(4).map_or(256, |s| s.parse().unwrap());
    let g = Gguf::open(&a[0])?;
    let kv = match a.get(5).map(String::as_str) {
        Some("f16") => KvPrecision::F16,
        Some("mixed") => KvPrecision::Mixed,
        Some("q4") => KvPrecision::Q4,
        _ => KvPrecision::Q8,
    };
    let mut m = GpuModel::load(Gpu::new(None)?, &g, None, kv, |_| {})?;
    m.reserve(past + 256)?;
    // `SAMPLE=1` also predicts what follows.
    let pass = Pass::Prompt { n: batch, sample: std::env::var("SAMPLE").is_ok() };
    let mut all = vec![];
    let mut pause = std::env::var("PAUSE").ok().and_then(|p| {
        let (at, rest) = p.split_once(':')?;
        Some((at.parse::<f64>().ok()?, rest.parse::<f64>().ok()?))
    });
    let start = Instant::now();
    let began = std::time::SystemTime::now();
    let idle: f64 = a.get(3).map_or(0.0, |s| s.parse().unwrap());
    while start.elapsed().as_secs_f64() < seconds {
        if all.len() == 1 {
            std::thread::sleep(std::time::Duration::from_secs_f64(idle));
        }
        // `PAUSE=8:10` rests for 10 seconds after 8 seconds.
        if let Some((at, rest)) = pause.filter(|p| start.elapsed().as_secs_f64() > p.0) {
            std::thread::sleep(std::time::Duration::from_secs_f64(rest));
            println!("paused at {at} s for {rest} s");
            pause = None;
        }
        m.write_state(StateHead { past: past as u32, n: batch as u32, penalty: 1.0, ..Default::default() }, &vec![5; batch]);
        let t = Instant::now();
        let kernels = m.profile(pass)?;
        let wall = t.elapsed().as_secs_f64() * 1e3;
        let gpu = kernels.iter().map(|k| k.1).sum::<f64>() / 1e3;
        all.push((start.elapsed().as_secs_f64(), gpu, wall, kernels));
    }
    let mut order: Vec<f64> = all.iter().map(|x| x.1).collect();
    order.sort_by(f64::total_cmp);
    let normal = order[order.len() / 2];
    println!("{} steps: GPU time {:.1} ms at best, {normal:.1} median, {:.1} at worst", all.len(), order[0], order[order.len() - 1]);
    // Every change between normal and slow, so that the pattern over time is visible.
    let mut last = 0;
    for (i, (at, gpu, wall, _)) in all.iter().enumerate() {
        let level = (gpu / order[0]).round() as i32;
        if level != last {
            println!("{} {at:7.2} s, step {i:5}  {gpu:7.1} ms on the GPU, {wall:7.1} in all, {level}x", clock(began, *at));
            last = level;
        }
    }
    // One digit per layer: how many times slower than usual.
    if std::env::var("LAYERS").is_ok() {
        let usual = &all.iter().find(|x| x.1 <= normal).unwrap().3;
        for (at, gpu, _, ks) in all.iter().filter(|x| x.1 > 1.3 * normal).take(12) {
            println!("{at:.2} s, {gpu:.0} ms");
            let mut rows: BTreeMap<String, String> = BTreeMap::new();
            for (k, u) in ks.iter().zip(usual) {
                let times = (k.1 / u.1.max(1.0)).round().min(9.0) as u32;
                *rows.entry(k.0.to_string()).or_default() += &times.to_string();
            }
            rows.iter().for_each(|(l, r)| println!("  {l:<14} {r}"));
        }
    }
    let mean = |slow: bool| {
        let mut sum: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        for (_, gpu, _, ks) in all.iter().filter(|x| (x.1 > 1.6 * order[0]) == slow) {
            for (l, us, _) in ks {
                let e = sum.entry(l.to_string()).or_default();
                *e = (e.0 + us, e.1 + 1);
            }
            let _ = gpu;
        }
        sum
    };
    let (ok, slow) = (mean(false), mean(true));
    for (l, (us, n)) in &ok {
        let was = us / *n as f64;
        let now = slow.get(l).map_or(0.0, |s| s.0 / s.1 as f64);
        println!("  {l:<14} normal {was:8.0} us   slow {now:8.0} us   {:.1}x", now / was);
    }
    Ok(())
}

/// Seconds of the current minute, to compare with other logs.
fn clock(began: std::time::SystemTime, at: f64) -> String {
    let t = began.duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64() + at;
    format!("{:06.3}", t % 60.0)
}

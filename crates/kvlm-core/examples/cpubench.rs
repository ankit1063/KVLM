//! Speed of 4-bit products on the processor: `cpubench [gigabytes]`.

use kvlm_core::cpu::{matrix::{Input, Matrix}, pool::Pool};
use std::time::Instant;

fn main() {
    let gb: f64 = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(3.0);
    let (rows, cols) = (19968, 6656);
    let src: Vec<u8> = (0..rows * cols / 256 * 144).map(|i| (i * 7 >> 3) as u8 & 0x3f).collect();
    let n = (gb * 1e9 / src.len() as f64).ceil() as usize;
    let all: Vec<Matrix> = (0..n).map(|_| Matrix::pack(&src, rows, cols, |r| r)).collect();
    let bytes: usize = all.iter().map(Matrix::bytes).sum();
    for threads in [20, 16, 14, 12, 10, 8, 6] {
        let pool = Pool::new(threads);
        print!("{threads:2} threads:");
        for tokens in [1, 2, 4, 8, 16] {
            let x: Vec<f32> = (0..tokens * cols).map(|i| (i as f32).sin()).collect();
            let mut input = Input::default();
            let mut out = vec![0.0; tokens * rows];
            let mut best = f64::MAX;
            for _ in 0..3 {
                let start = Instant::now();
                for m in &all {
                    input.set(&pool, &x, cols);
                    m.mul(&pool, &input, &mut out);
                }
                best = best.min(start.elapsed().as_secs_f64());
            }
            print!("  {tokens} tok {:5.1} GB/s {:5.2} TMAC/s", bytes as f64 / best / 1e9, (n * rows * cols * tokens) as f64 / best / 1e12);
        }
        println!();
    }
}

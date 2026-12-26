//! Loops over floats that the compiler turns into vector instructions.
//!
//! Each function is compiled twice, once for processors with AVX2 and FMA. Both versions do the
//! same operations in the same order, so they give the same bits.

macro_rules! vectorized {
    ($($(#[$doc:meta])* pub fn $name:ident($($arg:ident: $ty:ty),*) $(-> $out:ty)? $body:block)*) => {$(
        $(#[$doc])*
        pub fn $name($($arg: $ty),*) $(-> $out)? {
            #[inline(always)]
            fn body($($arg: $ty),*) $(-> $out)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn fast($($arg: $ty),*) $(-> $out)? {
                    body($($arg),*)
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: the processor has both.
                    return unsafe { fast($($arg),*) };
                }
            }
            body($($arg),*)
        }
    )*};
}

/// `e^x` to about 1e-7, without a table or a branch.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    // ln 2 in two parts, so that nothing is lost.
    let r = n.mul_add(2.121_944_4e-4, n.mul_add(-0.693_359_4, x));
    let p = r.mul_add(1.987_569_1e-4, 1.398_199_9e-3);
    let p = p.mul_add(r, 8.333_452e-3).mul_add(r, 4.166_579_6e-2).mul_add(r, 0.166_666_66).mul_add(r, 0.5);
    let y = (p * r).mul_add(r, r) + 1.0;
    // SAFETY: `n` is between -126 and 127.
    y * f32::from_bits(((unsafe { n.to_int_unchecked::<i32>() } + 127) << 23) as u32)
}

/// Sums of eight interleaved shares, added up in a fixed order.
#[inline(always)]
fn total(a: [f32; 8]) -> f32 {
    ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
}

/// Lengths have to be multiples of 32, here and below.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [[0f32; 8]; 4];
    for (a, b) in a.chunks_exact(32).zip(b.chunks_exact(32)) {
        for (k, acc) in acc.iter_mut().enumerate() {
            for i in 0..8 {
                acc[i] = a[k * 8 + i].mul_add(b[k * 8 + i], acc[i]);
            }
        }
    }
    let mut sum = [0f32; 8];
    for i in 0..8 {
        sum[i] = (acc[0][i] + acc[1][i]) + (acc[2][i] + acc[3][i]);
    }
    total(sum)
}

vectorized! {
    /// `x * weight / rms(x)`, for every run of `weight.len()` values.
    pub fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
        for x in x.chunks_exact_mut(weight.len()) {
            let scale = 1.0 / (dot(x, x) / weight.len() as f32 + eps).sqrt();
            for (x, w) in x.iter_mut().zip(weight) {
                *x *= scale * w;
            }
        }
    }

    pub fn add(to: &mut [f32], x: &[f32]) {
        for (to, x) in to.iter_mut().zip(x) {
            *to += x;
        }
    }

    /// `x * sigmoid(gate)`
    pub fn gate(x: &mut [f32], gate: &[f32]) {
        for (x, g) in x.iter_mut().zip(gate) {
            *x *= 1.0 / (1.0 + exp(-g));
        }
    }

    /// `out = silu(a) * b`
    pub fn swiglu(out: &mut [f32], a: &[f32], b: &[f32]) {
        for ((out, a), b) in out.iter_mut().zip(a).zip(b) {
            *out = a * b * (1.0 / (1.0 + exp(-a)));
        }
    }

    /// Scores of one query with a row of keys, times `scale`.
    pub fn scores(out: &mut [f32], q: &[f32], keys: &[f32], scale: f32) {
        for (out, k) in out.iter_mut().zip(keys.chunks_exact(q.len())) {
            *out = dot(q, k) * scale;
        }
    }

    /// Turn scores into weights that sum up to 1.
    pub fn softmax(s: &mut [f32]) {
        let peak = s.iter().fold(f32::MIN, |m, v| if *v > m { *v } else { m });
        let mut sum = 0.0;
        for v in s.iter_mut() {
            *v = exp(*v - peak);
        }
        for v in s.iter() {
            sum += v;
        }
        let scale = 1.0 / sum;
        for v in s.iter_mut() {
            *v *= scale;
        }
    }

    /// `out += weights * values`
    pub fn mix(out: &mut [f32], weights: &[f32], values: &[f32]) {
        for (w, v) in weights.iter().zip(values.chunks_exact(out.len())) {
            for (out, v) in out.iter_mut().zip(v) {
                *out = w.mul_add(*v, *out);
            }
        }
    }

    /// Rotate pairs `(i, i + n / 2)` by the angles given as cosines and sines.
    pub fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
        let (a, b) = x.split_at_mut(cos.len());
        for i in 0..cos.len() {
            (a[i], b[i]) = (a[i].mul_add(cos[i], -(b[i] * sin[i])), a[i].mul_add(sin[i], b[i] * cos[i]));
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn exp_is_close() {
        for i in -8000..8000 {
            let x = i as f32 * 0.01;
            assert!((super::exp(x) / x.exp() - 1.0).abs() < 3e-7, "{x}");
        }
    }
}

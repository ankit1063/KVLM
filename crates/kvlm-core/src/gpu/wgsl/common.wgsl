// Shared declarations, prepended to every kernel.
//
// Activations that feed a matrix product are stored as signed bytes, in blocks of 32
// that line up with the weight blocks:
//   xq[token][block]  two vec4<u32>, i.e. 32 packed i8
//   xs[token][block]  one f32 scale

// Rounding must not depend on the compiler. `x / d * u` may become `x * (1 / d) * u` or
// `x * u / d`, and `a * b + c` may or may not be fused. NVIDIA's driver even swaps between two
// builds of one shader while it runs: with `x / d * u` in swiglu.wgsl that changed the last bit
// of an activation and, now and then, a word of the reply. So on the path to the target
// model's logits, reciprocals and fused multiply-adds are written out.
fn dot_add(a: vec4<f32>, b: vec4<f32>, acc: f32) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, acc))));
}

struct State {
    past: u32,       // tokens already committed to the caches
    n: u32,          // tokens in the current batch
    out_len: u32,    // tokens written to `out` by the accept kernel
    cycles: u32,     // accept steps run since the last reset
    penalty: f32,    // repetition penalty, 1 = off
    copied: u32,     // 1 if the current draft was copied from earlier text
    copy_failed: u32, // 1 if the last copied draft was mostly wrong
    picked: u32,     // 1 while layers read the picked tokens of a skimmed prompt, see skim.rs
    // The tokens of the batch. For picked tokens their places in the text, and `past` counts only
    // picked ones.
    tokens: array<u32, 508>,
    skipped: array<u32, 4>, // tokens that the layers of each section never saw
}

// How many tokens are in the cache of a layer that misses `skipped`.
fn cached(past: u32, skipped: u32, picked: u32) -> u32 { return past - select(skipped, 0u, picked == 1u); }

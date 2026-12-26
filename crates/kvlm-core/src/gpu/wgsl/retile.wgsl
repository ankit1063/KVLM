// Regroup activations for matmul_lanes.wgsl, so that for many tokens, too, every lane finds what it
// holds in one place:
//   x[token / 8][block][lane]     the two words of token `lane / 4`
//   xs[token / 8][block][l]       scales and sums of the values of tokens 2 * l and 2 * l + 1
//
// Constants from Rust: BLOCKS (blocks of 32 values per token).

struct Params { x_stride: u32, pad0: u32, pad1: u32, pad2: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> xq: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> xs: array<f32>;
@group(0) @binding(3) var<storage, read_write> x: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> info: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let b = wg.y * 64u + li;
    if (b >= BLOCKS) { return; }
    let src = wg.x * p.x_stride + b;
    let lo = xq[src * 2u];
    let hi = xq[src * 2u + 1u];
    let to = (wg.x >> 3u) * BLOCKS + b;
    let t = wg.x & 7u;
    let ones = 0x01010101u;
    var total = 0;
    for (var l = 0u; l < 4u; l++) {
        x[(to * 8u + t) * 4u + l] = vec2<u32>(lo[l], hi[l]);
        total += dot4I8Packed(lo[l], ones) + dot4I8Packed(hi[l], ones);
    }
    let at = (to * 4u + (t >> 1u)) * 4u + (t & 1u);
    info[at] = xs[src];
    info[at + 2u] = f32(total);
}

// Turn quantised activations into the half-float tiles that matmul_units.wgsl reads.
//
// A tile holds 16 values of 16 tokens and is one contiguous run of 512 bytes, one token after
// the other: x[token / 16][column / 16][token % 16][column % 16].
//
// Constants from Rust: BLOCKS (blocks of 32 values per token).

struct Params { x_stride: u32, pad0: u32, pad1: u32, pad2: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> xq: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> xs: array<f32>;
@group(0) @binding(3) var<storage, read_write> x: array<vec4<f16>>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    let half_block = wg.y * 128u + li;
    if (half_block >= BLOCKS * 2u) { return; }
    let src = t * p.x_stride * 2u + half_block;
    let to = ((t >> 4u) * BLOCKS * 2u + half_block) * 64u + (t & 15u) * 4u;
    let q = xq[src];
    let s = f16(xs[src >> 1u]);
    for (var i = 0u; i < 4u; i++) { x[to + i] = vec4<f16>(unpack4xI8(q[i])) * s; }
}

// x = silu(gate) * up, quantised for the down projection. y holds [gate | up].

struct Params { width: u32, y_stride: u32, x_stride: u32, pad: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> xq: array<u32>;
@group(0) @binding(3) var<storage, read_write> xs: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    // Eight 32-wide blocks per workgroup; wg.x walks the width, wg.y the tokens.
    let inside = wg.x * 2048u + li * 8u < p.width;
    let g = wg.y * (p.y_stride / 4u) + wg.x * 512u + li * 2u;
    let u = g + p.width / 4u;
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    if (inside) {
        // The reciprocal is written out on purpose, see the note on rounding in common.wgsl.
        let ra = 1.0 / (1.0 + exp(-y[g]));
        let rb = 1.0 / (1.0 + exp(-y[g + 1u]));
        a = (y[g] * y[u]) * ra;
        b = (y[g + 1u] * y[u + 1u]) * rb;
    }
    // Past the end this writes zeros into padding blocks, never into another token.
    quantize8(li, wg.y * p.x_stride + wg.x * 64u, a, b);
}

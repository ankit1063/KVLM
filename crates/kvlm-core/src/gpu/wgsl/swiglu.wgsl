// x = curve(gate) * up, quantised for the down projection. y holds [gate | up]. The curve is
// SiLU, or with GELU the tanh approximation of that.

struct Params { width: u32, y_stride: u32, x_stride: u32, up_offset: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> xq: array<u32>;
@group(0) @binding(3) var<storage, read_write> xs: array<f32>;

fn curve(v: vec4<f32>) -> vec4<f32> {
//#if GELU
    let z = fma(v * v * v, vec4<f32>(0.044715), v) * 0.7978845608028654;
    return v * fma(tanh(clamp(z, vec4<f32>(-9.0), vec4<f32>(9.0))), vec4<f32>(0.5), vec4<f32>(0.5));
//#else
    // The reciprocal is written out on purpose, see the note on rounding in common.wgsl.
    return 1.0 / (1.0 + exp(-v));
//#endif
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    // Eight 32-wide blocks per workgroup; wg.x walks the width, wg.y the tokens.
    let inside = wg.x * 2048u + li * 8u < p.width;
    let g = wg.y * (p.y_stride / 4u) + wg.x * 512u + li * 2u;
    let u = g + p.up_offset / 4u;
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    if (inside) {
//#if GELU
        a = curve(y[g]) * y[u];
        b = curve(y[g + 1u]) * y[u + 1u];
//#else
        a = (y[g] * y[u]) * curve(y[g]);
        b = (y[g + 1u] * y[u + 1u]) * curve(y[g + 1u]);
//#endif
    }
    // Past the end this writes zeros into padding blocks, never into another token.
    quantize8(li, wg.y * p.x_stride + wg.x * 64u, a, b);
}

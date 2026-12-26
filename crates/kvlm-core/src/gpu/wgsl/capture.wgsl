// Save the residual stream at one layer as part of the drafter's conditioning input.

struct Params { width: u32, offset: u32, x_stride: u32, pad: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> xq: array<u32>;
@group(0) @binding(3) var<storage, read_write> xs: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    // wg.y walks the width in steps of 2048. What follows it belongs to the next layer.
    let first = wg.y * 2048u;
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    if (first + li * 8u < p.width) {
        let i = (wg.x * p.width + first) / 4u + li * 2u;
        a = h[i];
        b = h[i + 1u];
    }
    quantize_some(li, wg.x * p.x_stride + p.offset + wg.y * 64u, a, b, (p.width - first) / 32u);
}

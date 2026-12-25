// Save the residual stream at one layer as part of the drafter's conditioning input.

struct Params { width: u32, offset: u32, x_stride: u32, pad: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> xq: array<u32>;
@group(0) @binding(3) var<storage, read_write> xs: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = wg.x * (p.width / 4u) + li * 2u;
    quantize8(li, wg.x * p.x_stride + p.offset, h[i], h[i + 1u]);
}

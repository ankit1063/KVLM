// Gated causal depthwise convolution: x = C * conv(B * X), y holds [B | C | X].
// The cache is a ring of B * X values indexed by position, so rejecting drafted tokens
// needs no rollback: their slots are simply written again.

struct Params { width: u32, y_stride: u32, x_stride: u32, ring: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> xq: array<u32>;
@group(0) @binding(3) var<storage, read_write> xs: array<f32>;
@group(0) @binding(4) var<storage, read_write> ring: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> kernel: array<vec4<f32>>; // [tap][width]
@group(0) @binding(6) var<storage, read_write> st: State;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    let w4 = p.width / 4u;
    let s4 = p.y_stride / 4u;
    var out: array<vec4<f32>, 2>;
    for (var e = 0u; e < 2u; e++) {
        let i = li * 2u + e;
        var acc = vec4<f32>(0.0);
        for (var tap = 0u; tap < TAPS; tap++) {
            let back = TAPS - 1u - tap;
            var v = vec4<f32>(0.0);
            if (back <= t) {
                let r = (t - back) * s4 + i;
                v = y[r] * y[r + 2u * w4];
            } else if (back <= st.past + t) {
                v = ring[((st.past + t - back) % p.ring) * w4 + i];
            }
            acc = fma(kernel[tap * w4 + i], v, acc);
        }
        let r = t * s4 + i;
        ring[((st.past + t) % p.ring) * w4 + i] = y[r] * y[r + 2u * w4];
        out[e] = acc * y[r + w4];
    }
    quantize8(li, t * p.x_stride, out[0], out[1]);
}

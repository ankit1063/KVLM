// The drafter's block-local dynamic convolution (kernel 2). Weights are a learned base plus
// a per-token, per-group term predicted from the layer input.
// SIDE 0: x = conv(xf) -> i8.   SIDE 1: h += conv(y), then the next pre-norm -> xf and i8.

struct Params { width: u32, y_stride: u32, x_stride: u32, dyn_stride: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dynamic: array<f32>;
@group(0) @binding(3) var<storage, read> conv_base: array<vec4<f32>>; // [side][tap][width]
@group(0) @binding(4) var<storage, read_write> xq: array<u32>;
@group(0) @binding(5) var<storage, read_write> xs: array<f32>;
//#if SIDE == 1
@group(0) @binding(6) var<storage, read_write> h: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> pre: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> xf: array<vec4<f32>>;
var<workgroup> sums: array<f32, 256>;
//#endif

fn conv(t: u32, i: u32) -> vec4<f32> {
    let w4 = p.width / 4u;
    let groups = p.width / 16u;
    var acc = vec4<f32>(0.0);
    for (var tap = 0u; tap < 2u && tap <= t; tap++) {
        let k = SIDE * 2u + tap;
        let weight = dynamic[t * p.dyn_stride + k * groups + i / 4u] + conv_base[k * w4 + i];
        acc = fma(weight, src[(t - tap) * (p.y_stride / 4u) + i], acc);
    }
    return acc;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    var a = conv(wg.x, li * 2u);
    var b = conv(wg.x, li * 2u + 1u);
//#if SIDE == 1
    let i = wg.x * (p.width / 4u) + li * 2u;
    a += h[i];
    b += h[i + 1u];
    h[i] = a;
    h[i + 1u] = b;
    sums[li] = dot(a, a) + dot(b, b);
    workgroupBarrier();
    var s = 0.0;
    for (var k = 0u; k < 256u; k++) { s += sums[k]; }
    let r = inverseSqrt(s / f32(p.width) + EPS);
    a *= r * pre[li * 2u];
    b *= r * pre[li * 2u + 1u];
    xf[i] = a;
    xf[i + 1u] = b;
//#endif
    quantize8(li, wg.x * p.x_stride, a, b);
}

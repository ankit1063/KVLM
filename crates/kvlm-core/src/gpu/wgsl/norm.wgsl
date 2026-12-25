// The glue between two matrix products, fused into one pass per token:
//   ADD:  h += post_norm(y)          residual update (post-norm only if POST)
//   then  x  = pre_norm(h) -> i8     input of the next product
// OUTF also writes x as floats (the drafter's dynamic convolution needs them).

struct Params { width: u32, y_stride: u32, x_stride: u32, out_rows: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> xq: array<u32>;
@group(0) @binding(3) var<storage, read_write> xs: array<f32>;
@group(0) @binding(4) var<storage, read> pre: array<vec4<f32>>;
//#if ADD
@group(0) @binding(5) var<storage, read_write> y: array<vec4<f32>>;
//#endif
//#if POST
@group(0) @binding(6) var<storage, read> post: array<vec4<f32>>;
//#endif
//#if OUTF
@group(0) @binding(7) var<storage, read_write> xf: array<vec4<f32>>;
//#endif
//#if LAST
@group(0) @binding(8) var<storage, read_write> st: State;
//#endif

var<workgroup> sums: array<f32, 256>;

// Mean over the token, summed in a fixed order so every batch size gives the same bits.
fn total(li: u32, v: f32) -> f32 {
    sums[li] = v;
    workgroupBarrier();
    if (li < 16u) {
        var s = 0.0;
        for (var i = 0u; i < 16u; i++) { s += sums[li * 16u + i]; }
        sums[li * 16u] = s;
    }
    workgroupBarrier();
    var s = 0.0;
    for (var i = 0u; i < 16u; i++) { s += sums[i * 16u]; }
    workgroupBarrier();
    return s;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    var src = wg.x;
//#if LAST
    // Only the last `out_rows` tokens of the batch need logits.
    src = st.n - p.out_rows + wg.x;
//#endif
    let i = (src * (p.width / 4u)) + li * 2u;
    var a = h[i];
    var b = h[i + 1u];
//#if ADD
    let j = src * (p.y_stride / 4u) + li * 2u;
    let ya = y[j];
    let yb = y[j + 1u];
//#if POST
    let r = inverseSqrt(fma(total(li, dot_add(yb, yb, dot_add(ya, ya, 0.0))), 1.0 / f32(p.width), EPS));
    a = fma(ya, r * post[li * 2u], a);
    b = fma(yb, r * post[li * 2u + 1u], b);
//#else
    a += ya;
    b += yb;
//#endif
    h[i] = a;
    h[i + 1u] = b;
//#endif
    let q = inverseSqrt(fma(total(li, dot_add(b, b, dot_add(a, a, 0.0))), 1.0 / f32(p.width), EPS));
    a *= q * pre[li * 2u];
    b *= q * pre[li * 2u + 1u];
//#if OUTF
    xf[wg.x * (p.width / 4u) + li * 2u] = a;
    xf[wg.x * (p.width / 4u) + li * 2u + 1u] = b;
//#endif
    quantize8(li, wg.x * p.x_stride, a, b);
}

// The glue between two matrix products, fused into one pass per token:
//   ADD:  h += post_norm(y)          residual update (post-norm only if POST)
//   then  x  = pre_norm(h) -> i8     input of the next product
// OUTF also writes x as floats (the drafter's dynamic convolution needs them).
//
// CHUNKS is the width in units of 2048, rounded up. x_stride has room for whole chunks.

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
    // Only the last `out_rows` tokens of the batch need logits, or with 0 all of them.
    src = select(st.n - p.out_rows, 0u, p.out_rows == 0u) + wg.x;
//#endif
    let from_h = src * (p.width / 4u);
    // Each lane owns eight values of every 2048. Past the end of the width they stay zero.
    var a: array<vec4<f32>, CHUNKS>;
    var b: array<vec4<f32>, CHUNKS>;
    for (var c = 0u; c < CHUNKS; c++) {
        let i = c * 512u + li * 2u;
        if (i * 4u < p.width) {
            a[c] = h[from_h + i];
            b[c] = h[from_h + i + 1u];
        }
    }
//#if ADD
    let from_y = src * (p.y_stride / 4u);
    var r = 1.0;
//#if POST
    var square = 0.0;
    for (var c = 0u; c < CHUNKS; c++) {
        let i = c * 512u + li * 2u;
        if (i * 4u < p.width) {
            let ya = y[from_y + i];
            let yb = y[from_y + i + 1u];
            square = dot_add(yb, yb, dot_add(ya, ya, square));
        }
    }
    r = inverseSqrt(fma(total(li, square), 1.0 / f32(p.width), POST_EPS));
//#endif
    for (var c = 0u; c < CHUNKS; c++) {
        let i = c * 512u + li * 2u;
        if (i * 4u < p.width) {
//#if POST
            a[c] = fma(y[from_y + i], r * post[i], a[c]);
            b[c] = fma(y[from_y + i + 1u], r * post[i + 1u], b[c]);
//#else
            a[c] += y[from_y + i];
            b[c] += y[from_y + i + 1u];
//#endif
            h[from_h + i] = a[c];
            h[from_h + i + 1u] = b[c];
        }
    }
//#endif
    var sum = 0.0;
    for (var c = 0u; c < CHUNKS; c++) { sum = dot_add(b[c], b[c], dot_add(a[c], a[c], sum)); }
    let q = inverseSqrt(fma(total(li, sum), 1.0 / f32(p.width), EPS));
    for (var c = 0u; c < CHUNKS; c++) {
        let i = c * 512u + li * 2u;
        if (i * 4u < p.width) {
            a[c] *= q * pre[i];
            b[c] *= q * pre[i + 1u];
//#if OUTF
            xf[wg.x * (p.width / 4u) + i] = a[c];
            xf[wg.x * (p.width / 4u) + i + 1u] = b[c];
//#endif
        }
        quantize8(li, wg.x * p.x_stride + c * 64u, a[c], b[c]);
    }
}

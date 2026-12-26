// Where a looped model (LoopRes, arXiv 2611.31094) goes from one matrix product to the next:
//   the update y goes into the sum of its block: to h if TARGET is 0, else to slot TARGET - 1
//   r = weighted average of some sources: h, then the slots in SLOTS, four bits each
//   x = pre_norm(r) -> i8     input of the next product
// The weight of a source s is softmax(query * s / rms(s) + bias). With OUT, r also becomes h.
//
// START: the update is the first of its block, so it replaces what lies in the slot.

struct Params { width: u32, y_stride: u32, x_stride: u32, read: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> xq: array<u32>;
@group(0) @binding(3) var<storage, read_write> xs: array<f32>;
@group(0) @binding(4) var<storage, read> pre: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> slots: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> biases: array<f32>;

var<workgroup> sums: array<vec2<f32>, 256>;

// Sums over the token, in a fixed order so that every batch size gives the same bits.
fn total(li: u32, v: vec2<f32>) -> vec2<f32> {
    sums[li] = v;
    workgroupBarrier();
    if (li < 16u) {
        var s = vec2(0.0);
        for (var i = 0u; i < 16u; i++) { s += sums[li * 16u + i]; }
        sums[li * 16u] = s;
    }
    workgroupBarrier();
    var s = vec2(0.0);
    for (var i = 0u; i < 16u; i++) { s += sums[i * 16u]; }
    workgroupBarrier();
    return s;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    // Each lane owns eight of the 2048 values.
    let i = li * 2u;
    let at = wg.x * 512u + i;
    let from_y = wg.x * (p.y_stride / 4u) + i;
    let ya = y[from_y];
    let yb = y[from_y + 1u];
//#if TARGET == 0
    h[at] += ya;
    h[at + 1u] += yb;
//#else
    let own = (TARGET - 1u) * BATCH * 512u + at;
//#if START == 1
    slots[own] = ya;
    slots[own + 1u] = yb;
//#else
    slots[own] += ya;
    slots[own + 1u] += yb;
//#endif
//#endif

    var a: array<vec4<f32>, SOURCES>;
    var b: array<vec4<f32>, SOURCES>;
    var score: array<f32, SOURCES>;
    let qa = queries[p.read * 512u + i];
    let qb = queries[p.read * 512u + i + 1u];
    var top = -1e30;
    for (var s = 0u; s < SOURCES; s++) {
        if (s == 0u) {
            a[s] = h[at];
            b[s] = h[at + 1u];
        } else {
            let place = ((SLOTS >> (4u * (s - 1u))) & 15u) * BATCH * 512u + at;
            a[s] = slots[place];
            b[s] = slots[place + 1u];
        }
        let sum = total(li, vec2(dot_add(b[s], qb, dot_add(a[s], qa, 0.0)), dot_add(b[s], b[s], dot_add(a[s], a[s], 0.0))));
        score[s] = fma(sum.x, inverseSqrt(fma(sum.y, 1.0 / 2048.0, EPS)), biases[p.read * 8u + s]);
        top = max(top, score[s]);
    }
    var all = 0.0;
    for (var s = 0u; s < SOURCES; s++) {
        score[s] = exp(score[s] - top);
        all += score[s];
    }
    var ra = vec4(0.0);
    var rb = vec4(0.0);
    let back = 1.0 / all;
    for (var s = 0u; s < SOURCES; s++) {
        ra = fma(vec4(score[s] * back), a[s], ra);
        rb = fma(vec4(score[s] * back), b[s], rb);
    }
//#if OUT == 1
    h[at] = ra;
    h[at + 1u] = rb;
//#endif
    let q = inverseSqrt(fma(total(li, vec2(dot_add(rb, rb, dot_add(ra, ra, 0.0)), 0.0)).x, 1.0 / 2048.0, EPS));
    quantize8(li, wg.x * p.x_stride, ra * (q * pre[i]), rb * (q * pre[i + 1u]));
}

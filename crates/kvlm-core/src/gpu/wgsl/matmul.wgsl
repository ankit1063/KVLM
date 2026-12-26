// y[t][row] = dot(W[row], x[t]) for every layout of weights.wgsl.
//
// The 32 lanes of a subgroup take one row each. PARTS sub-ranges of the columns run side by side to keep enough reads in
// flight, and are summed at the end. TT tokens share each unpacked weight, and GROUPS row
// groups share each activation, which keeps batched products from being load-bound.
//
// Constants from Rust: TT, GROUPS, PARTS, HEAD (track the best logit per group).

struct Params { blocks: u32, y_offset: u32, x_stride: u32, y_stride: u32, first_group: u32, pad0: u32, pad1: u32, pad2: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(3) var<storage, read_write> xq: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> xs: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
//#if HEAD
@group(0) @binding(7) var<storage, read_write> st: State;
@group(0) @binding(8) var<storage, read> seen: array<u32>;
@group(0) @binding(9) var<storage, read_write> best: array<vec2<f32>>; // (logit, bitcast id)
var<workgroup> top: array<f32, 32 * TT * GROUPS>;
//#endif

var<workgroup> part_sums: array<f32, 32 * PARTS * TT * GROUPS>;

fn dot4(a: vec4<u32>, b: vec4<u32>) -> i32 {
    return dot4I8Packed(a.x, b.x) + dot4I8Packed(a.y, b.y) + dot4I8Packed(a.z, b.z) + dot4I8Packed(a.w, b.w);
}

//#if SHAPED
// What some models do to their output: a factor, then a tanh that flattens it.
fn shape_logits(v: vec4<f32>) -> vec4<f32> { return tanh(v * (LOGIT_SCALE / LOGIT_CAP)) * LOGIT_CAP; }
//#endif

@compute @workgroup_size(32 * PARTS)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row = li & 31u;
    let part = li >> 5u;
    let group = wg.x * GROUPS;
    let t0 = wg.y * TT;
    var acc: array<f32, TT * GROUPS>;
    for (var i = 0u; i < TT * GROUPS; i++) { acc[i] = 0.0; }

    for (var b = part; b < p.blocks; b += PARTS) {
        // Unpack the weights once ...
        var v: array<Weights, GROUPS>;
        for (var g = 0u; g < GROUPS; g++) { v[g] = weights_at(p.first_group + group + g, p.blocks, b, row); }
        // ... and use them for every token. Each activation load serves GROUPS rows.
        // Explicit fma: the compiler may otherwise fuse differently per shape, and then
        // speculative and plain decoding would round differently.
        for (var t = 0u; t < TT; t++) {
            let xi = (t0 + t) * p.x_stride + b;
            let xa = xq[xi * 2u];
            let xb = xq[xi * 2u + 1u];
            let x = xs[xi];
//#if MINS
            let ones = vec4<u32>(0x01010101u);
            let total = f32(dot4(ones, xa) + dot4(ones, xb));
//#endif
            for (var g = 0u; g < GROUPS; g++) {
                let at = g * TT + t;
//#if MINS
                let d = f32(dot4(v[g].lo, xa) + dot4(v[g].hi, xb));
                acc[at] = fma(x, fma(v[g].scale.x, d, -(v[g].low * total)), acc[at]);
//#else
//#if BITS == 6
                let d = fma(v[g].scale.x, f32(dot4(v[g].lo, xa)), v[g].scale.y * f32(dot4(v[g].hi, xb)));
                acc[at] = fma(x, d, acc[at]);
//#else
                let d = f32(dot4(v[g].lo, xa) + dot4(v[g].hi, xb));
                acc[at] = fma(x * v[g].scale.x, d, acc[at]);
//#endif
//#endif
            }
        }
    }
    for (var i = 0u; i < TT * GROUPS; i++) { part_sums[li * TT * GROUPS + i] = acc[i]; }
    workgroupBarrier();
    if (part == 0u) {
        for (var i = 0u; i < TT * GROUPS; i++) {
            let g = group + i / TT;
            let t = t0 + i % TT;
            var sum = 0.0;
            for (var k = 0u; k < PARTS; k++) { sum += part_sums[(k * 32u + row) * TT * GROUPS + i]; }
//#if SHAPED
            sum = shape_logits(vec4<f32>(sum)).x;
//#endif
//#if HEAD
            if (((seen[g] >> row) & 1u) == 1u) {
                sum = select(sum * st.penalty, sum / st.penalty, sum > 0.0);
            }
            top[row * TT * GROUPS + i] = sum;
//#endif
            y[t * p.y_stride + p.y_offset + g * 32u + row] = sum;
        }
    }
//#if HEAD
    workgroupBarrier();
    if (li < TT * GROUPS) {
        var m = top[li];
        var id = 0u;
        for (var r = 1u; r < 32u; r++) {
            let v = top[r * TT * GROUPS + li];
            if (v > m) { m = v; id = r; }
        }
        let g = group + li / TT;
        best[(t0 + li % TT) * (p.y_stride / 32u) + g] = vec2<f32>(m, bitcast<f32>(g * 32u + id));
    }
//#endif
}

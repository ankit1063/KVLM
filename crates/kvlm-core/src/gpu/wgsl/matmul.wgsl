// y[t][row] = dot(W[row], x[t]) for 4-bit (Q4_0) or 6-bit (Q6_K) weights.
//
// Weights are interleaved over 32 rows, so the 32 lanes of a subgroup read one contiguous
// 512-byte run. PARTS sub-ranges of the columns run side by side to keep enough reads in
// flight, and are summed at the end. TT tokens share each unpacked weight, and GROUPS row
// groups share each activation, which keeps batched products from being load-bound.
//
// Constants from Rust: TT, GROUPS, PARTS, BITS (4 or 6), HEAD (track the best logit per group).

struct Params { blocks: u32, pad: u32, x_stride: u32, y_stride: u32, first_group: u32, pad0: u32, pad1: u32, pad2: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> ws: array<u32>;
@group(0) @binding(3) var<storage, read_write> xq: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> xs: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
//#if BITS == 6
@group(0) @binding(6) var<storage, read> wh: array<vec2<u32>>;
//#endif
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

// Turn unsigned codes into signed bytes: (c | 0x80) - zero never borrows from the
// neighbouring byte, and flipping the top bit afterwards gives two's complement.
fn center(c: vec4<u32>, zero: u32) -> vec4<u32> {
    return ((c | vec4<u32>(0x80808080u)) - vec4<u32>(zero)) ^ vec4<u32>(0x80808080u);
}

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
        var lo: array<vec4<u32>, GROUPS>;
        var hi: array<vec4<u32>, GROUPS>;
        var s: array<vec2<f32>, GROUPS>;
        for (var g = 0u; g < GROUPS; g++) {
            let i = ((p.first_group + group + g) * p.blocks + b) * 32u + row;
            let code = w[i];
            let a = code & vec4<u32>(0x0f0f0f0fu);
            let c = (code >> vec4<u32>(4u)) & vec4<u32>(0x0f0f0f0fu);
//#if BITS == 6
            let h = wh[i];
            let ah = (vec4<u32>(h.x) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(0x03030303u);
            let ch = (vec4<u32>(h.y) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(0x03030303u);
            lo[g] = center(a | (ah << vec4<u32>(4u)), 0x20202020u);
            hi[g] = center(c | (ch << vec4<u32>(4u)), 0x20202020u);
            s[g] = unpack2x16float(ws[i]);
//#else
            lo[g] = center(a, 0x08080808u);
            hi[g] = center(c, 0x08080808u);
            s[g].x = unpack2x16float(ws[i >> 1u])[i & 1u];
//#endif
        }
        // ... and use them for every token. Each activation load serves GROUPS rows.
        // Explicit fma: the compiler may otherwise fuse differently per shape, and then
        // speculative and plain decoding would round differently.
        for (var t = 0u; t < TT; t++) {
            let xi = (t0 + t) * p.x_stride + b;
            let xa = xq[xi * 2u];
            let xb = xq[xi * 2u + 1u];
            let x = xs[xi];
            for (var g = 0u; g < GROUPS; g++) {
//#if BITS == 6
                let d = fma(s[g].x, f32(dot4(lo[g], xa)), s[g].y * f32(dot4(hi[g], xb)));
                acc[g * TT + t] = fma(x, d, acc[g * TT + t]);
//#else
                let d = f32(dot4(lo[g], xa) + dot4(hi[g], xb));
                acc[g * TT + t] = fma(x * s[g].x, d, acc[g * TT + t]);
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
//#if HEAD
            if (((seen[g] >> row) & 1u) == 1u) {
                sum = select(sum * st.penalty, sum / st.penalty, sum > 0.0);
            }
            top[row * TT * GROUPS + i] = sum;
//#endif
            y[t * p.y_stride + g * 32u + row] = sum;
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

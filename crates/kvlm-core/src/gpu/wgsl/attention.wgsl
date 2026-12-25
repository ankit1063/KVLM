// Attention for one head of one token, with the softmax folded into the scan: positions are
// read in tiles of 64 and the running sum is rescaled whenever a larger score turns up.
// The score matrix never leaves workgroup memory.

struct Params { heads: u32, kv_heads: u32, slots: u32, window: u32, x_stride: u32, y_stride: u32, gate_offset: u32, pad: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> kc: array<u32>;
@group(0) @binding(3) var<storage, read_write> vc: array<u32>;
@group(0) @binding(4) var<storage, read_write> st: State;
@group(0) @binding(5) var<storage, read_write> xq: array<u32>;
@group(0) @binding(6) var<storage, read_write> xs: array<f32>;
//#if GATE
@group(0) @binding(7) var<storage, read_write> y: array<f32>;
//#endif

var<workgroup> score: array<f32, 64>;
var<workgroup> tile_max: f32;
var<workgroup> tile_sum: f32;
var<workgroup> mags: array<f32, 64>;
var<workgroup> sums: array<i32, 64>;

fn key4(entry: u32, i: u32) -> vec4<f32> {
//#if KV_BITS == 16
    return vec4<f32>(unpack2x16float(kc[entry + i * 2u]), unpack2x16float(kc[entry + i * 2u + 1u]));
//#endif
//#if KV_BITS == 8
    return vec4<f32>(unpack4xI8(kc[entry + i])) * unpack2x16float(kc[entry + 32u + (i >> 4u)])[(i >> 3u) & 1u];
//#endif
//#if KV_BITS == 4
    let w = kc[entry + (i >> 1u)] >> ((i & 1u) * 16u);
    let v = vec4<i32>(vec4<u32>(w << 28u, w << 24u, w << 20u, w << 16u)) >> vec4<u32>(28u);
    return vec4<f32>(v) * unpack2x16float(kc[entry + 16u + (i >> 4u)])[(i >> 3u) & 1u];
//#endif
}

// Values 2i and 2i+1.
fn value2(entry: u32, i: u32) -> vec2<f32> {
//#if KV_BITS == 16
    return unpack2x16float(vc[entry + i]);
//#endif
//#if KV_BITS == 8
    let w = vc[entry + (i >> 1u)] >> ((i & 1u) * 16u);
    let v = vec2<i32>(vec2<u32>(w << 24u, w << 16u)) >> vec2<u32>(24u);
    return vec2<f32>(v) * unpack2x16float(vc[entry + 32u + (i >> 5u)])[(i >> 4u) & 1u];
//#endif
//#if KV_BITS == 4
    let w = vc[entry + (i >> 2u)] >> ((i & 3u) * 8u);
    let v = vec2<i32>(vec2<u32>(w << 28u, w << 24u)) >> vec2<u32>(28u);
    return vec2<f32>(v) * unpack2x16float(vc[entry + 16u + (i >> 5u)])[(i >> 4u) & 1u];
//#endif
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    let head = wg.y;
    let kv = head * p.kv_heads / p.heads;
    let qb = (t * p.heads + head) * 32u;
//#if CAUSAL
    let end = st.past + t + 1u;
//#else
    let end = st.past + BLOCK;
//#endif
    let first = end - min(end, p.window);

    var acc = vec2<f32>(0.0);
    var peak = -1e30;
    var total = 0.0;
    for (var base = first; base < end; base += 64u) {
        let pos = base + li;
        var s = -1e30;
        if (pos < end) {
            let entry = ((pos % p.slots) * p.kv_heads + kv) * KV_WORDS;
            s = 0.0;
            for (var i = 0u; i < 32u; i++) { s = dot_add(q[qb + i], key4(entry, i), s); }
            s *= 0.08838834764831845; // 1 / sqrt(128)
        }
        score[li] = s;
        workgroupBarrier();
        // Every lane folds the same 64 scores, so all agree on the running maximum.
        var m = peak;
        for (var i = 0u; i < 64u; i++) { m = max(m, score[i]); }
        let decay = exp(peak - m);
        acc *= decay;
        total *= decay;
        peak = m;
        let count = min(64u, end - base);
        for (var i = 0u; i < count; i++) {
            let e = exp(score[i] - m);
            total += e;
            acc = fma(vec2<f32>(e), value2((((base + i) % p.slots) * p.kv_heads + kv) * KV_WORDS, li), acc);
        }
        workgroupBarrier();
    }
    let norm = 1.0 / total;
    acc *= norm;
//#if KV_BITS == 4
    tmp[li * 2u] = acc.x;
    tmp[li * 2u + 1u] = acc.y;
    workgroupBarrier();
    rotate(li);
    acc = vec2<f32>(tmp[li * 2u], tmp[li * 2u + 1u]);
//#endif
//#if GATE
    let gate = 1.0 / (1.0 + exp(-y[t * p.y_stride + p.gate_offset + head]));
    acc *= gate;
//#endif

    // Quantise the 128 outputs: 16 lanes share each block of 32.
    mags[li] = max(abs(acc.x), abs(acc.y));
    workgroupBarrier();
    var top = 0.0;
    for (var i = 0u; i < 16u; i++) { top = max(top, mags[(li & 48u) + i]); }
    let inv = select(0.0, 127.0 / top, top > 0.0);
    let c = vec2<i32>(round(acc * inv));
    workgroupBarrier();
    sums[li] = (c.x & 0xffff) | (c.y << 16u);
    workgroupBarrier();
    if (li < 32u) {
        let a = sums[li * 2u];
        let b = sums[li * 2u + 1u];
        let v = vec4<i32>((a << 16u) >> 16u, a >> 16u, (b << 16u) >> 16u, b >> 16u);
        xq[(t * p.x_stride + head * 4u) * 8u + li] = pack4xI8(v);
    }
    if (li < 4u) {
        var bm = 0.0;
        for (var i = 0u; i < 16u; i++) { bm = max(bm, mags[li * 16u + i]); }
        xs[t * p.x_stride + head * 4u + li] = bm / 127.0;
    }
}

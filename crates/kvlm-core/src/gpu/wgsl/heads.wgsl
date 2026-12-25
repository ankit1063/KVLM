// Per-head RMS norm and rotary embedding for queries and keys, and the cache write.
// y holds [Q | K | V | ...]. Workgroup x = token, y = head index: queries first, then KV heads.

struct Params { y_stride: u32, heads: u32, kv_heads: u32, slots: u32, k_offset: u32, rope: u32, pad0: u32, pad1: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> norms: array<f32>;            // [q 128 | k 128]
@group(0) @binding(3) var<storage, read> rope: array<vec2<f32>>;       // cos, sin; see rope_table()
@group(0) @binding(4) var<storage, read_write> st: State;
@group(0) @binding(5) var<storage, read_write> q: array<f32>;
@group(0) @binding(6) var<storage, read_write> kc: array<u32>;
@group(0) @binding(7) var<storage, read_write> vc: array<u32>;

var<workgroup> peak: array<f32, 64>;
var<workgroup> words: array<u32, 32>;

fn store(cache_k: bool, i: u32, v: u32) {
    if (cache_k) { kc[i] = v; } else { vc[i] = v; }
}

// Encode the 128 values in tmp into one cache entry.
fn encode(li: u32, cache_k: bool, entry: u32) {
//#if KV_BITS == 16
    store(cache_k, entry + li, pack2x16float(vec2<f32>(tmp[li * 2u], tmp[li * 2u + 1u])));
//#else
    peak[li] = max(abs(tmp[li * 2u]), abs(tmp[li * 2u + 1u]));
    workgroupBarrier();
    if (li < 4u) {
        var m = 0.0;
        for (var i = 0u; i < 16u; i++) { m = max(m, peak[li * 16u + i]); }
        // Round-trip through f16 so encoder and decoder agree on the scale.
        words[li] = bitcast<u32>(unpack2x16float(pack2x16float(vec2<f32>(m / KV_LEVELS, 0.0))).x);
    }
    workgroupBarrier();
    let per = 32u / KV_BITS;
    if (li < 128u / per) {
        var word = 0u;
        for (var i = 0u; i < per; i++) {
            let j = li * per + i;
            let s = bitcast<f32>(words[j >> 5u]);
            let c = clamp(round(select(0.0, tmp[j] / s, s > 0.0)), -KV_LEVELS, KV_LEVELS);
            word |= (u32(i32(c)) & ((1u << KV_BITS) - 1u)) << (i * KV_BITS);
        }
        store(cache_k, entry + li, word);
    }
    if (li < 2u) {
        store(cache_k, entry + 128u / per + li,
            pack2x16float(vec2<f32>(bitcast<f32>(words[li * 2u]), bitcast<f32>(words[li * 2u + 1u]))));
    }
    workgroupBarrier();
//#endif
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    let pos = st.past + t;
    let is_q = wg.y < p.heads;
    let kv = wg.y - p.heads;
    let src = t * p.y_stride + select(p.k_offset + kv * 128u, wg.y * 128u, is_q);
    let entry = ((pos % p.slots) * p.kv_heads + kv) * KV_WORDS;

    var a = y[src + li];
    var b = y[src + li + 64u];
    peak[li] = fma(a, a, b * b);
    workgroupBarrier();
    var ss = 0.0;
    for (var i = 0u; i < 64u; i++) { ss += peak[i]; }
    let r = inverseSqrt(fma(ss, 1.0 / 128.0, EPS));
    let n = select(128u, 0u, is_q);
    a *= r * norms[n + li];
    b *= r * norms[n + li + 64u];
    // angle(pos) = angle(pos / 256 * 256) + angle(pos % 256), composed as complex numbers.
    let lo = rope[(p.rope * 1280u + (pos & 255u)) * 64u + li];
    let hi = rope[(p.rope * 1280u + 256u + (pos >> 8u)) * 64u + li];
    let c = fma(lo.x, hi.x, -(lo.y * hi.y));
    let s = fma(lo.y, hi.x, lo.x * hi.y);
    let ra = fma(a, c, -(b * s));
    let rb = fma(a, s, b * c);
    workgroupBarrier();
    tmp[li] = ra;
    tmp[li + 64u] = rb;
    workgroupBarrier();
    rotate(li);
    if (is_q) {
        let d = (t * p.heads + wg.y) * 128u;
        q[d + li] = tmp[li];
        q[d + li + 64u] = tmp[li + 64u];
    }
    workgroupBarrier();
    if (!is_q) {
        encode(li, true, entry);
    }
    workgroupBarrier();
    if (!is_q) {
        let v = src + p.kv_heads * 128u;
        tmp[li] = y[v + li];
        tmp[li + 64u] = y[v + li + 64u];
    }
    workgroupBarrier();
    if (!is_q) {
        rotate(li);
        encode(li, false, entry);
    }
}

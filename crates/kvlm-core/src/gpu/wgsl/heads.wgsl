// Per-head RMS norm (with NORM) and rotary embedding for queries and keys, and the cache write.
// y holds Q, K and V. Workgroup x = token, y = head index: queries first, then KV heads.

struct Params { y_stride: u32, heads: u32, kv_heads: u32, slots: u32, k_offset: u32, v_offset: u32, rope: u32, section: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
//#if NORM
@group(0) @binding(2) var<storage, read> norms: array<f32>;            // [q | k]
//#endif
@group(0) @binding(3) var<storage, read> rope: array<vec2<f32>>;       // cos, sin; see rope_table()
@group(0) @binding(4) var<storage, read_write> st: State;
@group(0) @binding(5) var<storage, read_write> q: array<f32>;
@group(0) @binding(6) var<storage, read_write> kc: array<u32>;
@group(0) @binding(7) var<storage, read_write> vc: array<u32>;

const HALF: u32 = HD / 2u;

var<workgroup> peak: array<f32, HALF>;
var<workgroup> words: array<u32, BLOCKS32 + 1u>;

fn store(cache_k: bool, i: u32, v: u32) {
    if (cache_k) { kc[i] = v; } else { vc[i] = v; }
}

// Encode the values in tmp into one cache entry.
fn encode(li: u32, cache_k: bool, at: u32) {
    let entry = at * select(V_WORDS, K_WORDS, cache_k);
//#if V_BITS == 16
    store(cache_k, entry + li, pack2x16float(vec2<f32>(tmp[li * 2u], tmp[li * 2u + 1u])));
//#else
    let bits = select(V_BITS, K_BITS, cache_k);
    let codes = select(V_CODES, K_CODES, cache_k);
    let levels = select(V_LEVELS, K_LEVELS, cache_k);
    peak[li] = max(abs(tmp[li * 2u]), abs(tmp[li * 2u + 1u]));
    workgroupBarrier();
    if (li < BLOCKS32) {
        var m = 0.0;
        for (var i = 0u; i < 16u; i++) { m = max(m, peak[li * 16u + i]); }
        // Round-trip through f16 so encoder and decoder agree on the scale.
        words[li] = bitcast<u32>(unpack2x16float(pack2x16float(vec2<f32>(m / levels, 0.0))).x);
    }
    workgroupBarrier();
    let per = 32u / bits;
    if (li < codes) {
        var word = 0u;
        for (var i = 0u; i < per; i++) {
            let j = li * per + i;
            let s = bitcast<f32>(words[j >> 5u]);
            let c = clamp(round(select(0.0, tmp[j] / s, s > 0.0)), -levels, levels);
            word |= (u32(i32(c)) & ((1u << bits) - 1u)) << (i * bits);
        }
        store(cache_k, entry + li, word);
    }
    if (li < (BLOCKS32 + 1u) / 2u) {
        store(cache_k, entry + codes + li,
            pack2x16float(vec2<f32>(bitcast<f32>(words[li * 2u]), bitcast<f32>(words[li * 2u + 1u]))));
    }
    workgroupBarrier();
//#endif
}

@compute @workgroup_size(HALF)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    // The place in the text, for the rotary embedding, and in the cache.
    let pos = select(st.past + t, st.tokens[t], st.picked == 1u);
    let slot = cached(st.past, st.skipped[p.section], st.picked) + t;
    let is_q = wg.y < p.heads;
    let kv = wg.y - p.heads;
    let src = t * p.y_stride + select(p.k_offset + kv * HD, wg.y * HD, is_q);
    let entry = ((slot % p.slots) * p.kv_heads + kv);

    var a = y[src + li];
    var b = y[src + li + HALF];
//#if NORM
    peak[li] = fma(a, a, b * b);
    workgroupBarrier();
    var ss = 0.0;
    for (var i = 0u; i < HALF; i++) { ss += peak[i]; }
    let r = inverseSqrt(fma(ss, 1.0 / f32(HD), EPS));
    let n = select(HD, 0u, is_q);
    a *= r * norms[n + li];
    b *= r * norms[n + li + HALF];
//#endif
    // angle(pos) = angle(pos / 256 * 256) + angle(pos % 256), composed as complex numbers.
    let lo = rope[(p.rope * 1280u + (pos & 255u)) * HALF + li];
    let hi = rope[(p.rope * 1280u + 256u + (pos >> 8u)) * HALF + li];
    let c = fma(lo.x, hi.x, -(lo.y * hi.y));
    let s = fma(lo.y, hi.x, lo.x * hi.y);
    let ra = fma(a, c, -(b * s));
    let rb = fma(a, s, b * c);
    workgroupBarrier();
    tmp[li] = ra;
    tmp[li + HALF] = rb;
    workgroupBarrier();
//#if K_BITS == 4
    rotate(li);
//#endif
    if (is_q) {
        let d = (t * p.heads + wg.y) * HD;
        q[d + li] = tmp[li];
        q[d + li + HALF] = tmp[li + HALF];
    }
    workgroupBarrier();
    if (!is_q) {
        encode(li, true, entry);
    }
    workgroupBarrier();
    if (!is_q) {
        let v = t * p.y_stride + p.v_offset + kv * HD;
        tmp[li] = y[v + li];
        tmp[li + HALF] = y[v + li + HALF];
    }
    workgroupBarrier();
    if (!is_q) {
        rotate(li);
        encode(li, false, entry);
    }
}

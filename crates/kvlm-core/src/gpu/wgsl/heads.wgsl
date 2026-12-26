// Per-head RMS norm (with NORM) and rotary embedding for queries and keys, and the cache write.
// y holds Q, K and V. Workgroup x = token, y = head index: queries first, then KV heads.

struct Params { y_stride: u32, heads: u32, kv_heads: u32, slots: u32, k_offset: u32, v_offset: u32, rope: u32, pad: u32 }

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
fn encode(li: u32, cache_k: bool, entry: u32) {
//#if KV_BITS == 16
    store(cache_k, entry + li, pack2x16float(vec2<f32>(tmp[li * 2u], tmp[li * 2u + 1u])));
//#else
    peak[li] = max(abs(tmp[li * 2u]), abs(tmp[li * 2u + 1u]));
    workgroupBarrier();
    if (li < BLOCKS32) {
        var m = 0.0;
        for (var i = 0u; i < 16u; i++) { m = max(m, peak[li * 16u + i]); }
        // Round-trip through f16 so encoder and decoder agree on the scale.
        words[li] = bitcast<u32>(unpack2x16float(pack2x16float(vec2<f32>(m / KV_LEVELS, 0.0))).x);
    }
    workgroupBarrier();
    let per = 32u / KV_BITS;
    if (li < CODE_WORDS) {
        var word = 0u;
        for (var i = 0u; i < per; i++) {
            let j = li * per + i;
            let s = bitcast<f32>(words[j >> 5u]);
            let c = clamp(round(select(0.0, tmp[j] / s, s > 0.0)), -KV_LEVELS, KV_LEVELS);
            word |= (u32(i32(c)) & ((1u << KV_BITS) - 1u)) << (i * KV_BITS);
        }
        store(cache_k, entry + li, word);
    }
    if (li < (BLOCKS32 + 1u) / 2u) {
        store(cache_k, entry + CODE_WORDS + li,
            pack2x16float(vec2<f32>(bitcast<f32>(words[li * 2u]), bitcast<f32>(words[li * 2u + 1u]))));
    }
    workgroupBarrier();
//#endif
}

@compute @workgroup_size(HALF)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    let pos = st.past + t;
    let is_q = wg.y < p.heads;
    let kv = wg.y - p.heads;
    let src = t * p.y_stride + select(p.k_offset + kv * HD, wg.y * HD, is_q);
    let entry = ((pos % p.slots) * p.kv_heads + kv) * KV_WORDS;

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
    rotate(li);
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

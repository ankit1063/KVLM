// Attention in two passes, with the softmax folded into the scan: positions are read in tiles
// of 64 and the running sum is rescaled whenever a larger score turns up. The score matrix never
// leaves workgroup memory.
//
// Scan     one workgroup takes one head, TOKENS tokens and a stretch of the context. The tokens
//          share every key and value it reads, which is what limits the speed of large batches.
// COMBINE  one workgroup joins the stretches of one head of one token and quantises the result.
//
// Tiles and stretches start at multiples of their size, and masked positions add exactly zero.
// So a token's sums do not depend on which other tokens are in the batch.

struct Params { heads: u32, kv_heads: u32, slots: u32, window: u32, x_stride: u32, y_stride: u32, gate_offset: u32, pad: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read_write> st: State;
// For each stretch, token and head: 2 x 32 vec4 of weighted values, one set for either half of
// the tiles, then two times (peak, total, 0, 0).
@group(0) @binding(8) var<storage, read_write> parts: array<vec4<f32>>;
//#if COMBINE
@group(0) @binding(5) var<storage, read_write> xq: array<u32>;
@group(0) @binding(6) var<storage, read_write> xs: array<f32>;
//#if GATE
@group(0) @binding(7) var<storage, read_write> y: array<f32>;
//#endif
//#else
@group(0) @binding(1) var<storage, read_write> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> kc: array<u32>;
@group(0) @binding(3) var<storage, read_write> vc: array<u32>;
//#endif

// Positions in one stretch. With SPLIT that is 256, or more once 32 stretches are not enough
// for the whole cache; without it a single stretch covers everything. `parts` in model.rs has
// to agree.
//#if SPLIT
fn stretch() -> u32 { return max(256u, (p.slots + 2047u) / 2048u * 64u); }
//#else
fn stretch() -> u32 { return 0x40000000u; }
//#endif

// First and last + 1 position that token `t` may look at.
fn visible(t: u32) -> vec2<u32> {
//#if CAUSAL
    let end = st.past + t + 1u;
//#else
    let end = st.past + BLOCK;
//#endif
    return vec2<u32>(end - min(end, p.window), end);
}

// Where the first stretch starts for the 16 tokens around `t`.
fn origin(t: u32) -> u32 {
    let start = visible(t & ~15u).x;
//#if SPLIT
    return start - start % stretch();
//#else
    return start - start % 64u;
//#endif
}

fn slot(part: u32, t: u32, head: u32) -> u32 { return ((part * 16u + t) * p.heads + head) * 66u; }

//#if COMBINE
var<workgroup> mags: array<f32, 32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    let head = wg.y;
    let quad = li & 31u;
    let count = (visible(t).y - origin(t) + stretch() - 1u) / stretch();

    var peak = -1e30;
    for (var i = 0u; i < count; i++) { peak = max(peak, parts[slot(i, t, head) + 64u].x); }
    var acc = vec4<f32>(0.0);
    var total = 0.0;
    for (var i = 0u; i < count; i++) {
        let at = slot(i, t, head);
        let a = parts[at + 64u];
        let e = exp(a.x - peak);
        total = fma(e, a.y + parts[at + 65u].y, total);
        acc = fma(vec4<f32>(e), parts[at + quad] + parts[at + 32u + quad], acc);
    }
    acc *= 1.0 / total;
//#if KV_BITS == 4
    if (li < 32u) {
        for (var i = 0u; i < 4u; i++) { tmp[li * 4u + i] = acc[i]; }
    }
    workgroupBarrier();
    rotate(li);
    acc = vec4<f32>(tmp[quad * 4u], tmp[quad * 4u + 1u], tmp[quad * 4u + 2u], tmp[quad * 4u + 3u]);
//#endif
//#if GATE
    let gate = 1.0 / (1.0 + exp(-y[t * p.y_stride + p.gate_offset + head]));
    acc *= gate;
//#endif

    // Quantise the 128 outputs: 8 lanes share each block of 32.
    if (li < 32u) {
        let a = abs(acc);
        mags[li] = max(max(a.x, a.y), max(a.z, a.w));
    }
    workgroupBarrier();
    if (li < 32u) {
        var top = 0.0;
        for (var i = 0u; i < 8u; i++) { top = max(top, mags[(li & 24u) + i]); }
        let inv = select(0.0, 127.0 / top, top > 0.0);
        xq[(t * p.x_stride + head * 4u) * 8u + li] = pack4xI8(vec4<i32>(round(acc * inv)));
        if ((li & 7u) == 0u) { xs[t * p.x_stride + head * 4u + (li >> 3u)] = top / 127.0; }
    }
}
//#else
var<workgroup> score: array<f32, 64u * TOKENS>;
var<workgroup> peaks: array<f32, 8u * TOKENS>;
var<workgroup> tile_peak: array<f32, TOKENS>;

// Four elements of a key before scaling, and the scale of block `b`.
fn key4(entry: u32, i: u32) -> vec4<f32> {
//#if KV_BITS == 16
    return vec4<f32>(unpack2x16float(kc[entry + i * 2u]), unpack2x16float(kc[entry + i * 2u + 1u]));
//#endif
//#if KV_BITS == 8
    return vec4<f32>(unpack4xI8(kc[entry + i]));
//#endif
//#if KV_BITS == 4
    return nibbles(kc[entry + (i >> 1u)] >> ((i & 1u) * 16u));
//#endif
}

fn key_scale(entry: u32, b: u32) -> f32 {
//#if KV_BITS == 16
    return 1.0;
//#else
    return unpack2x16float(kc[entry + KV_WORDS - 2u + (b >> 1u)])[b & 1u];
//#endif
}

// The four values from 4i.
fn value4(entry: u32, i: u32) -> vec4<f32> {
//#if KV_BITS == 16
    return vec4<f32>(unpack2x16float(vc[entry + i * 2u]), unpack2x16float(vc[entry + i * 2u + 1u]));
//#endif
//#if KV_BITS == 8
    return vec4<f32>(unpack4xI8(vc[entry + i])) * unpack2x16float(vc[entry + 32u + (i >> 4u)])[(i >> 3u) & 1u];
//#endif
//#if KV_BITS == 4
    return nibbles(vc[entry + (i >> 1u)] >> ((i & 1u) * 16u)) * unpack2x16float(vc[entry + 16u + (i >> 4u)])[(i >> 3u) & 1u];
//#endif
}

fn nibbles(w: u32) -> vec4<f32> {
    return vec4<f32>(vec4<i32>(vec4<u32>(w << 28u, w << 24u, w << 20u, w << 16u)) >> vec4<u32>(28u));
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t0 = wg.x * TOKENS;
    let head = wg.y;
    let kv = head * p.kv_heads / p.heads;
    let end = visible(t0 + TOKENS - 1u).y;
    let first = origin(t0) + wg.z * stretch();
    let stop = min(end, first + stretch());

    // Each lane sums four of the 128 values over half of every tile.
    let quad = li & 31u;
    let half = li & 32u;
    var acc: array<vec4<f32>, TOKENS>;
    var total: array<f32, TOKENS>;
    var peak: array<f32, TOKENS>;
    for (var t = 0u; t < TOKENS; t++) { peak[t] = -1e30; }

    for (var base = first; base < stop; base += 64u) {
        // Scores of one position for all tokens.
        let pos = base + li;
        var s: array<f32, TOKENS>;
        if (pos < stop) {
            let entry = ((pos % p.slots) * p.kv_heads + kv) * KV_WORDS;
            for (var b = 0u; b < 4u; b++) {
                var part: array<f32, TOKENS>;
                for (var i = b * 8u; i < b * 8u + 8u; i++) {
                    let k = key4(entry, i);
                    for (var t = 0u; t < TOKENS; t++) {
                        part[t] = dot_add(q[((t0 + t) * p.heads + head) * 32u + i], k, part[t]);
                    }
                }
                let scale = key_scale(entry, b);
                for (var t = 0u; t < TOKENS; t++) { s[t] = fma(part[t], scale, s[t]); }
            }
        }
        for (var t = 0u; t < TOKENS; t++) {
            let see = visible(t0 + t);
            // 1 / sqrt(128)
            s[t] = select(-1e30, s[t] * 0.08838834764831845, pos >= see.x && pos < see.y);
            score[t * 64u + li] = s[t];
        }
        workgroupBarrier();

        // The highest score of the tile, for each token.
        for (var t = li >> 3u; t < TOKENS; t += 8u) {
            let row = t * 64u + (li & 7u) * 8u;
            var m = score[row];
            for (var i = 1u; i < 8u; i++) { m = max(m, score[row + i]); }
            peaks[t * 8u + (li & 7u)] = m;
        }
        workgroupBarrier();
        if (li < TOKENS) {
            var m = peaks[li * 8u];
            for (var i = 1u; i < 8u; i++) { m = max(m, peaks[li * 8u + i]); }
            tile_peak[li] = m;
        }
        workgroupBarrier();
        for (var t = 0u; t < TOKENS; t++) {
            let m = max(peak[t], tile_peak[t]);
            let decay = exp(peak[t] - m);
            acc[t] *= decay;
            total[t] *= decay;
            peak[t] = m;
            score[t * 64u + li] = select(exp(s[t] - m), 0.0, s[t] == -1e30);
        }
        workgroupBarrier();

        for (var i = half; i < min(half + 32u, max(stop - base, half)); i++) {
            let v = value4((((base + i) % p.slots) * p.kv_heads + kv) * KV_WORDS, quad);
            for (var t = 0u; t < TOKENS; t++) {
                let e = score[t * 64u + i];
                total[t] += e;
                acc[t] = fma(vec4<f32>(e), v, acc[t]);
            }
        }
        // The next tile overwrites the scores.
        workgroupBarrier();
    }
    for (var t = 0u; t < TOKENS; t++) {
        let at = slot(wg.z, t0 + t, head);
        parts[at + li] = acc[t];
        if (quad == 0u) { parts[at + 64u + (li >> 5u)] = vec4<f32>(peak[t], total[t], 0.0, 0.0); }
    }
}
//#endif

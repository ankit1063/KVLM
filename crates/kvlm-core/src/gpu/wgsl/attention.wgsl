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

struct Params { heads: u32, kv_heads: u32, slots: u32, window: u32, x_stride: u32, y_stride: u32, gate_offset: u32, section: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read_write> st: State;
fn past() -> u32 { return cached(st.past, st.skipped[p.section], st.picked); }
// For each stretch, token and head: COPIES sums of the weighted values, one for each share of the
// tiles, then (peak, total, 0, 0) of each. For heads of 128 values that is two sets of 32 vec4.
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

// Positions in one stretch. With SPLIT that is LEAST_STRETCH, or more once 32 stretches are not enough
// for the whole cache; without it a single stretch covers everything. `parts` in model.rs has
// to agree.
//#if SPLIT
fn stretch() -> u32 { return max(LEAST_STRETCH, (p.slots + 2047u) / 2048u * 64u); }
//#else
fn stretch() -> u32 { return 0x40000000u; }
//#endif

// First and last + 1 position that token `t` may look at.
fn visible(t: u32) -> vec2<u32> {
//#if CAUSAL
    let end = past() + t + 1u;
//#else
    let end = past() + BLOCK;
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

// The 64 lanes of a scan each sum four of the values over one share of every tile.
const COPIES: u32 = 64u / QUADS;

fn slot(part: u32, t: u32, head: u32) -> u32 { return ((part * ROOM + t) * p.heads + head) * 72u; }

//#if COMBINE
var<workgroup> mags: array<f32, QUADS>;

@compute @workgroup_size(max(64u, HD / 2u))
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    let head = wg.y;
    let quad = li % QUADS;
    let count = (visible(t).y - origin(t) + stretch() - 1u) / stretch();

    var peak = -1e30;
    for (var i = 0u; i < count; i++) { peak = max(peak, parts[slot(i, t, head) + 64u].x); }
    var acc = vec4<f32>(0.0);
    var total = 0.0;
    for (var i = 0u; i < count; i++) {
        let at = slot(i, t, head);
        let a = parts[at + 64u];
        let e = exp(a.x - peak);
        var share = a.y;
        var sum = parts[at + quad];
        for (var c = 1u; c < COPIES; c++) {
            share += parts[at + 64u + c].y;
            sum += parts[at + c * QUADS + quad];
        }
        total = fma(e, share, total);
        acc = fma(vec4<f32>(e), sum, acc);
    }
    acc *= 1.0 / total;
//#if V_BITS == 4
    if (li < QUADS) {
        for (var i = 0u; i < 4u; i++) { tmp[li * 4u + i] = acc[i]; }
    }
    workgroupBarrier();
    rotate(li);
    acc = vec4<f32>(tmp[quad * 4u], tmp[quad * 4u + 1u], tmp[quad * 4u + 2u], tmp[quad * 4u + 3u]);
//#endif
//#if GATE == 1
    let gate = 1.0 / (1.0 + exp(-y[t * p.y_stride + p.gate_offset + head]));
    acc *= gate;
//#endif
//#if GATE == 2
    // One gate for every value.
    let own = t * p.y_stride + p.gate_offset + head * HD + quad * 4u;
    acc *= 1.0 / (1.0 + exp(-vec4<f32>(y[own], y[own + 1u], y[own + 2u], y[own + 3u])));
//#endif

    // Quantise the outputs: 8 lanes share each block of 32.
    if (li < QUADS) {
        let a = abs(acc);
        mags[li] = max(max(a.x, a.y), max(a.z, a.w));
    }
    workgroupBarrier();
    if (li < QUADS) {
        var top = 0.0;
        for (var i = 0u; i < 8u; i++) { top = max(top, mags[(li & ~7u) + i]); }
        let inv = select(0.0, 127.0 / top, top > 0.0);
        xq[(t * p.x_stride + head * BLOCKS32) * 8u + li] = pack4xI8(vec4<i32>(round(acc * inv)));
        if ((li & 7u) == 0u) { xs[t * p.x_stride + head * BLOCKS32 + (li >> 3u)] = top / 127.0; }
    }
}
//#else
var<workgroup> score: array<f32, 64u * TOKENS>;
var<workgroup> peaks: array<f32, 8u * TOKENS>;
var<workgroup> tile_peak: array<f32, TOKENS>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t0 = wg.x * TOKENS;
    let head = wg.y;
    let kv = head * p.kv_heads / p.heads;
    let end = visible(t0 + TOKENS - 1u).y;
    let first = origin(t0) + wg.z * stretch();
    let stop = min(end, first + stretch());

    let quad = li % QUADS;
    let share = li / QUADS;
    let mine = share * (64u / COPIES);
    var acc: array<vec4<f32>, TOKENS>;
    var total: array<f32, TOKENS>;
    var peak: array<f32, TOKENS>;
    for (var t = 0u; t < TOKENS; t++) { peak[t] = -1e30; }

    for (var base = first; base < stop; base += 64u) {
        // Scores of one position for all tokens.
        let pos = base + li;
        var s: array<f32, TOKENS>;
        if (pos < stop) {
            let entry = ((pos % p.slots) * p.kv_heads + kv) * K_WORDS;
            for (var b = 0u; b < BLOCKS32; b++) {
                var part: array<f32, TOKENS>;
                for (var i = b * 8u; i < b * 8u + 8u; i++) {
                    let k = key4(entry, i);
                    for (var t = 0u; t < TOKENS; t++) {
                        part[t] = dot_add(q[((t0 + t) * p.heads + head) * QUADS + i], k, part[t]);
                    }
                }
                let scale = key_scale(entry, b);
                for (var t = 0u; t < TOKENS; t++) { s[t] = fma(part[t], scale, s[t]); }
            }
        }
        for (var t = 0u; t < TOKENS; t++) {
            let see = visible(t0 + t);
            s[t] = select(-1e30, s[t] * SCALE, pos >= see.x && pos < see.y);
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

        for (var i = mine; i < min(mine + 64u / COPIES, max(stop - base, mine)); i++) {
            let v = value4((((base + i) % p.slots) * p.kv_heads + kv) * V_WORDS, quad);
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
        if (share < COPIES) { parts[at + li] = acc[t]; }
        if (quad == 0u && share < COPIES) { parts[at + 64u + share] = vec4<f32>(peak[t], total[t], 0.0, 0.0); }
    }
}
//#endif

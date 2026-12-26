// Attention for reading prompts, on the GPU's matrix units, in three passes. Together they write
// what the COMBINE pass of attention.wgsl reads, as a single stretch.
//
// STEP 0  one workgroup scores 32 positions for TILES * 16 tokens of one head. It keeps the
//         peak of every token and tile of 16 positions, and exp(score - peak) as a half float.
// STEP 1  one workgroup per 16 tokens and head: scales those weights to the highest peak of all.
// STEP 2  one workgroup sums the weighted values for MIX * 16 tokens of one head. That is a plain
//         matrix product, so it needs no shared memory until the end.
//
// Scores and sums are 32-bit. Half floats would lose the many small weights of a long context.
//
// Constants from Rust: STEP, TILES, MIX, OWN (pieces of 16 values per workgroup), HD (values per head), SCALE (1 / sqrt(HD)).

struct Params { heads: u32, kv_heads: u32, slots: u32, window: u32, x_stride: u32, y_stride: u32, gate_offset: u32, first_head: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read_write> st: State;
//#if STEP == 0
@group(0) @binding(5) var<storage, read_write> qt: array<f16>;
@group(0) @binding(6) var<storage, read_write> kt: array<f16>;
//#endif
//#if STEP == 2
@group(0) @binding(7) var<storage, read_write> vt: array<f16>;
@group(0) @binding(1) var<storage, read_write> weights: array<f16>; // [head][token / 16][position / 16][token % 16][position % 16]
//#else
@group(0) @binding(1) var<storage, read_write> weights: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> peaks: array<f32>; // [head][token][position / 16]
//#endif
//#if STEP
@group(0) @binding(8) var<storage, read_write> parts: array<vec4<f32>>;
//#endif

const PIECES: u32 = HD / 16u;
const QUADS: u32 = HD / 4u;
const COPIES: u32 = 64u / QUADS;
const NONE: f32 = -1e30;

// The first position of the first tile. Has to agree with attention_tiles.wgsl.
fn origin() -> u32 {
    let near = st.past + 1u - min(st.past + 1u, p.window);
    return near - near % 16u;
}
// Tiles of positions, rounded up to a whole workgroup of step 0.
fn width() -> u32 { return (st.past + st.n - origin() + 31u) / 32u * 2u; }
fn tile_at(head: u32, token_tile: u32, tile: u32) -> u32 {
    return ((head * ((st.n + 15u) / 16u) + token_tile) * width() + tile) * 256u;
}

//#if STEP == 0
var<workgroup> scores: array<f32, 512 * TILES>; // [position tile][token tile][token][position]

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let head = p.first_head + wg.y;
    let kv = head * p.kv_heads / p.heads;
    let first = wg.z * 2u;
    //#for t TILES
    var near_$t: coop_mat16x16<f32, C>;
    var far_$t: coop_mat16x16<f32, C>;
    //#next t
    for (var d = 0u; d < PIECES; d++) {
        let k0 = coopLoadT<coop_mat16x16<f16, A>>(&kt[((first * p.kv_heads + kv) * PIECES + d) * 256u], 16u);
        let k1 = coopLoadT<coop_mat16x16<f16, A>>(&kt[(((first + 1u) * p.kv_heads + kv) * PIECES + d) * 256u], 16u);
        //#for t TILES
        {
            let q = coopLoad<coop_mat16x16<f16, B>>(&qt[(((wg.x * TILES + $tu) * p.heads + head) * PIECES + d) * 256u], 16u);
            near_$t = coopMultiplyAdd(k0, q, near_$t);
            far_$t = coopMultiplyAdd(k1, q, far_$t);
        }
        //#next t
    }
    //#for t TILES
    coopStore(near_$t, &scores[$tu * 256u], 16u);
    coopStore(far_$t, &scores[(TILES + $tu) * 256u], 16u);
    //#next t
    workgroupBarrier();

    // One lane takes all 16 positions of a token.
    for (var i = li; i < 32u * TILES; i += 32u) {
        let tile = first + i / (16u * TILES);
        let token = wg.x * TILES * 16u + i % (16u * TILES);
        if (token >= st.n || tile >= width()) { continue; }
        let to = st.past + token + 1u;
        let since = to - min(to, p.window);
        let base = origin() + tile * 16u;
        var s: array<vec4<f32>, 4>;
        var top = vec4<f32>(NONE);
        for (var c = 0u; c < 4u; c++) {
            let at = i * 16u + c * 4u;
            let pos = vec4<u32>(base + c * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
            let seen = (pos >= vec4<u32>(since)) & (pos < vec4<u32>(to));
            s[c] = select(vec4<f32>(NONE), vec4<f32>(scores[at], scores[at + 1u], scores[at + 2u], scores[at + 3u]) * SCALE, seen);
            top = max(top, s[c]);
        }
        let peak = max(max(top.x, top.y), max(top.z, top.w));
        peaks[(wg.y * st.n + token) * width() + tile] = peak;
        let out = tile_at(wg.y, token >> 4u, tile) / 4u + (token & 15u) * 4u;
        for (var c = 0u; c < 4u; c++) {
            weights[out + c] = vec4<f16>(select(vec4<f32>(0.0), exp(s[c] - peak), s[c] > vec4<f32>(NONE)));
        }
    }
}
//#endif
//#if STEP == 1
var<workgroup> tops: array<f32, 256>; // [share][token]
var<workgroup> best: array<f32, 16>;
var<workgroup> sums: array<f32, 256>; // [tile][token][quad]

// Lanes next to each other read values next to each other: 256 lanes take four tiles at a time.
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let head = p.first_head + wg.y;
    let wide = width();
    let rows = (wg.y * st.n + wg.x * 16u) * wide;
    let live = min(16u, st.n - wg.x * 16u);

    var top = NONE;
    let own = li & 15u;
    if (own < live) {
        for (var i = li >> 4u; i < wide; i += 16u) { top = max(top, peaks[rows + own * wide + i]); }
    }
    tops[li] = top;
    workgroupBarrier();
    if (li < 16u) {
        for (var i = 1u; i < 16u; i++) { top = max(top, tops[i * 16u + li]); }
        best[li] = top;
    }
    workgroupBarrier();

    let token = (li >> 2u) & 15u;
    let peak = best[token];
    let first = tile_at(wg.y, wg.x, 0u) / 4u;
    var sum = 0.0;
    if (token < live) {
        for (var i = li >> 6u; i < wide; i += 4u) {
            let at = first + i * 64u + (li & 63u);
            let w = vec4<f16>(vec4<f32>(weights[at]) * exp(peaks[rows + token * wide + i] - peak));
            weights[at] = w;
            sum += dot(vec4<f32>(w), vec4<f32>(1.0));
        }
    }
    sums[li] = sum;
    workgroupBarrier();
    if (li < live) {
        var all = 0.0;
        for (var i = 0u; i < 16u; i++) { all += sums[(i >> 2u) * 64u + li * 4u + (i & 3u)]; }
        let to = ((wg.x * 16u + li) * p.heads + head) * 72u + 64u;
        parts[to] = vec4<f32>(best[li], all, 0.0, 0.0);
        for (var c = 1u; c < COPIES; c++) { parts[to + c] = vec4<f32>(0.0); }
    }
}
//#endif
//#if STEP == 2
var<workgroup> wide: array<f32, 256 * OWN * MIX>; // [token tile][piece][token][column]

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let head = p.first_head + wg.y;
    let kv = head * p.kv_heads / p.heads;
    let own = wg.z * OWN;
    let count = min(width(), (st.past + min((wg.x + 1u) * MIX * 16u, st.n) - origin() + 15u) / 16u);
    //#for m MIX
    //#for d OWN
    var sum_$m_$d: coop_mat16x16<f32, C>;
    //#next d
    //#next m
    for (var i = 0u; i < count; i++) {
        //#for m MIX
        let w_$m = coopLoad<coop_mat16x16<f16, B>>(&weights[tile_at(wg.y, wg.x * MIX + $mu, i)], 16u);
        //#next m
        //#for d OWN
        {
            let v = coopLoad<coop_mat16x16<f16, A>>(&vt[((i * p.kv_heads + kv) * PIECES + own + $du) * 256u], 16u);
            //#for m MIX
            sum_$m_$d = coopMultiplyAdd(v, w_$m, sum_$m_$d);
            //#next m
        }
        //#next d
    }
    //#for m MIX
    //#for d OWN
    coopStore(sum_$m_$d, &wide[($mu * OWN + $du) * 256u], 16u);
    //#next d
    //#next m
    workgroupBarrier();
    for (var i = li; i < 64u * OWN * MIX; i += 32u) {
        let token = i / (OWN * 4u);
        let quad = i % (OWN * 4u);
        let at = ((token >> 4u) * OWN + (quad >> 2u)) * 256u + (token & 15u) * 16u + (quad & 3u) * 4u;
        let to = ((wg.x * MIX * 16u + token) * p.heads + head) * 72u + own * 4u + quad;
        parts[to] = vec4<f32>(wide[at], wide[at + 1u], wide[at + 2u], wide[at + 3u]);
        for (var c = 1u; c < COPIES; c++) { parts[to + c * QUADS] = vec4<f32>(0.0); }
    }
}
//#endif

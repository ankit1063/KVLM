// Attention for reading prompts, on the GPU's matrix units. Writes what the COMBINE pass of
// attention.wgsl reads, as a single stretch.
//
// One workgroup takes one head and TILES * 16 tokens. Its PARTS subgroups share the context:
// each takes every PARTS-th tile of 16 positions and, for each of them,
//   1. multiplies keys and queries into scores,
//   2. turns the scores into weights relative to the highest score so far,
//   3. multiplies values and weights into the running sums.
// The peak only moves up when a score passes it by more than SLACK, because all sums then have
// to be scaled down. Weights stay below exp(SLACK), which a half float holds easily.
//
// Scores and sums are 32-bit. Half floats would lose the many small weights of a long context.
//
// Constants from Rust: TILES (even), PARTS, HD (values per head), SCALE (1 / sqrt(HD)).

struct Params { heads: u32, kv_heads: u32, slots: u32, window: u32, x_stride: u32, y_stride: u32, gate_offset: u32, pad: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read_write> st: State;
@group(0) @binding(5) var<storage, read_write> qt: array<f16>;
@group(0) @binding(6) var<storage, read_write> kt: array<f16>;
@group(0) @binding(7) var<storage, read_write> vt: array<f16>;
@group(0) @binding(8) var<storage, read_write> parts: array<vec4<f32>>;

// Pieces of 16 values in a head, and vec4s. COPIES has to agree with attention.wgsl.
const PIECES: u32 = HD / 16u;
const QUADS: u32 = HD / 4u;
const COPIES: u32 = 64u / QUADS;

const NONE: f32 = -1e30;
const SLACK: f32 = 6.0;
// Tokens each lane looks after.
const OWN: u32 = TILES / 2u;

var<workgroup> wide: array<f32, 256 * TILES * PARTS>; // [part][tile][token][position or column]
var<workgroup> weight: array<f16, 256 * TILES * PARTS>;
var<workgroup> ends: array<vec2<f32>, 16 * TILES * PARTS>; // peak and total of [part][token]
var<workgroup> moved: atomic<u32>; // 1 if a peak moved in this round

@compute @workgroup_size(32 * PARTS)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let part = li >> 5u;
    let lane = li & 31u;
    let area = part * 256u * TILES;
    let head = wg.y;
    let kv = head * p.kv_heads / p.heads;
    let t0 = wg.x * TILES * 16u;

    // Positions these tokens see, and where the tiles start. Has to agree with attention_tiles.wgsl.
    let near = st.past + 1u - min(st.past + 1u, p.window);
    let origin = near - near % 16u;
    let start = st.past + t0 + 1u - min(st.past + t0 + 1u, p.window);
    let end = st.past + min(t0 + TILES * 16u, st.n);
    let first = (start - origin) >> 4u;
    let rounds = ((end - origin + 15u) / 16u - first + PARTS - 1u) / PARTS;

    var query: array<coop_mat16x16<f16, B>, PIECES * TILES>;
    var sums: array<coop_mat16x16<f32, C>, PIECES * TILES>;
    for (var t = 0u; t < TILES; t++) {
        for (var d = 0u; d < PIECES; d++) {
            query[t * PIECES + d] = coopLoad<coop_mat16x16<f16, B>>(&qt[(((wg.x * TILES + t) * p.heads + head) * PIECES + d) * 256u], 16u);
        }
    }
    var peak: array<f32, OWN>;
    var total: array<f32, OWN>;
    for (var o = 0u; o < OWN; o++) { peak[o] = NONE; }
    if (li == 0u) { atomicStore(&moved, 0u); } // the first round has a barrier before its use

    for (var r = 0u; r < rounds; r++) {
        let tile = first + r * PARTS + part;
        let base = origin + tile * 16u;
        let entry = (tile * p.kv_heads + kv) * PIECES * 256u;

        var score: array<coop_mat16x16<f32, C>, TILES>;
        for (var d = 0u; d < PIECES; d++) {
            let k = coopLoadT<coop_mat16x16<f16, A>>(&kt[entry + d * 256u], 16u);
            for (var t = 0u; t < TILES; t++) { score[t] = coopMultiplyAdd(k, query[t * PIECES + d], score[t]); }
        }
        for (var t = 0u; t < TILES; t++) { coopStore(score[t], &wide[area + t * 256u], 16u); }
        workgroupBarrier();

        var s: array<f32, 16 * OWN>;
        var decay: array<f32, OWN>;
        for (var o = 0u; o < OWN; o++) {
            let token = lane + o * 32u;
            let to = st.past + t0 + token + 1u;
            let since = to - min(to, p.window);
            var top = NONE;
            for (var i = 0u; i < 16u; i++) {
                let pos = base + i;
                let v = select(NONE, wide[area + token * 16u + i] * SCALE, pos >= since && pos < to);
                s[o * 16u + i] = v;
                top = max(top, v);
            }
            decay[o] = 1.0;
            if (top > peak[o] + SLACK) {
                decay[o] = exp(peak[o] - top);
                peak[o] = top;
                total[o] *= decay[o];
                atomicStore(&moved, 1u);
            }
        }
        if (workgroupUniformLoad(&moved) != 0u) { // also a barrier
            if (li == 0u) { atomicStore(&moved, 0u); }
            for (var d = 0u; d < PIECES; d++) {
                for (var t = 0u; t < TILES; t++) { coopStore(sums[t * PIECES + d], &wide[area + t * 256u], 16u); }
                workgroupBarrier();
                for (var o = 0u; o < OWN; o++) {
                    let row = area + (lane + o * 32u) * 16u;
                    for (var i = 0u; i < 16u; i++) { wide[row + i] *= decay[o]; }
                }
                workgroupBarrier();
                for (var t = 0u; t < TILES; t++) { sums[t * PIECES + d] = coopLoad<coop_mat16x16<f32, C>>(&wide[area + t * 256u], 16u); }
                workgroupBarrier();
            }
        }

        for (var o = 0u; o < OWN; o++) {
            let row = area + (lane + o * 32u) * 16u;
            for (var i = 0u; i < 16u; i++) {
                let v = s[o * 16u + i];
                let e = select(exp(v - peak[o]), 0.0, v == NONE);
                total[o] += e;
                weight[row + i] = f16(e);
            }
        }
        workgroupBarrier();
        var w: array<coop_mat16x16<f16, B>, TILES>;
        for (var t = 0u; t < TILES; t++) { w[t] = coopLoad<coop_mat16x16<f16, B>>(&weight[area + t * 256u], 16u); }
        for (var d = 0u; d < PIECES; d++) {
            let v = coopLoad<coop_mat16x16<f16, A>>(&vt[entry + d * 256u], 16u);
            for (var t = 0u; t < TILES; t++) { sums[t * PIECES + d] = coopMultiplyAdd(v, w[t], sums[t * PIECES + d]); }
        }
        workgroupBarrier();
    }

    // Join the parts, relative to the highest peak.
    for (var o = 0u; o < OWN; o++) { ends[part * 16u * TILES + lane + o * 32u] = vec2<f32>(peak[o], total[o]); }
    for (var d = 0u; d < PIECES; d++) {
        for (var t = 0u; t < TILES; t++) { coopStore(sums[t * PIECES + d], &wide[area + t * 256u], 16u); }
        workgroupBarrier();
        for (var x = li; x < 64u * TILES; x += 32u * PARTS) {
            let token = x >> 2u;
            let quad = x & 3u;
            var top = NONE;
            for (var i = 0u; i < PARTS; i++) { top = max(top, ends[i * 16u * TILES + token].x); }
            var sum = vec4<f32>(0.0);
            var all = 0.0;
            for (var i = 0u; i < PARTS; i++) {
                let e = ends[i * 16u * TILES + token];
                let f = exp(e.x - top);
                let row = i * 256u * TILES + token * 16u + quad * 4u;
                sum += f * vec4<f32>(wide[row], wide[row + 1u], wide[row + 2u], wide[row + 3u]);
                all += f * e.y;
            }
            let to = ((t0 + token) * p.heads + head) * 72u;
            parts[to + d * 4u + quad] = sum;
            for (var c = 1u; c < COPIES; c++) { parts[to + c * QUADS + d * 4u + quad] = vec4<f32>(0.0); }
            if (d == 0u && quad == 0u) {
                parts[to + 64u] = vec4<f32>(top, all, 0.0, 0.0);
                for (var c = 1u; c < COPIES; c++) { parts[to + 64u + c] = vec4<f32>(0.0); }
            }
        }
        workgroupBarrier();
    }
}

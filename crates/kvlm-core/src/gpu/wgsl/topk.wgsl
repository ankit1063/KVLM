// The TOPK largest logits of one row, largest first.
//
// Each group of 32 logits already has its maximum in `best`. A token in the top K must sit
// in one of the K groups with the largest maxima, so the search narrows in three rounds:
// 256 lanes of groups -> K lanes -> K groups -> K tokens. Ranking counts larger entries.
//
// The K maxima found in one round are K entries of the next. So what is below the smallest of
// them cannot make it, and only the few others are collected and ranked.

struct Params { groups: u32, vocab: u32, pad0: u32, pad1: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> best: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> cand: array<vec2<f32>>; // (logit, bitcast id)

// Constants from Rust: TOPK, LANE (groups per lane: 256 * LANE * 32 >= vocabulary).
var<workgroup> v: array<vec2<f32>, max(32, LANE) * TOPK>;
var<workgroup> chosen: array<u32, TOPK>;
var<workgroup> least: array<f32, 2>;
var<workgroup> count: array<atomic<u32>, 2>;

fn above(a: vec2<f32>, b: vec2<f32>) -> bool {
    return a.x > b.x || (a.x == b.x && bitcast<u32>(a.y) < bitcast<u32>(b.y));
}

fn rank(i: u32, n: u32) -> u32 {
    let me = v[i];
    var r = 0u;
    for (var j = 0u; j < n; j++) { r += select(0u, 1u, above(v[j], me)); }
    return r;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    // Round 1: rank the lanes by their best group.
    var m = vec2<f32>(-1e30, bitcast<f32>(li));
    for (var g = li * LANE; g < min((li + 1u) * LANE, p.groups); g++) {
        m.x = max(m.x, best[t * p.groups + g].x);
    }
    v[li] = m;
    workgroupBarrier();
    var r = rank(li, 256u);
    if (r < TOPK) { chosen[r] = li; }
    if (r == TOPK - 1u) { least[0] = m.x; }
    if (li < 2u) { atomicStore(&count[li], 0u); }
    workgroupBarrier();
    // Round 2: rank the groups inside the chosen lanes.
    for (var i = li; i < TOPK * LANE; i += 256u) {
        let g = chosen[i / LANE] * LANE + i % LANE;
        if (g >= p.groups) { continue; }
        let x = best[t * p.groups + g].x;
        if (x >= least[0]) { v[atomicAdd(&count[0], 1u)] = vec2<f32>(x, bitcast<f32>(g)); }
    }
    workgroupBarrier();
    var n = atomicLoad(&count[0]);
    for (var i = li; i < n; i += 256u) {
        r = rank(i, n);
        if (r < TOPK) { chosen[r] = bitcast<u32>(v[i].y); }
        if (r == TOPK - 1u) { least[1] = v[i].x; }
    }
    workgroupBarrier();
    // Round 3: rank the tokens inside the chosen groups.
    for (var i = li; i < TOPK * 32u; i += 256u) {
        let id = chosen[i / 32u] * 32u + i % 32u;
        let x = logits[t * p.groups * 32u + id];
        if (x >= least[1]) { v[atomicAdd(&count[1], 1u)] = vec2<f32>(x, bitcast<f32>(id)); }
    }
    workgroupBarrier();
    n = atomicLoad(&count[1]);
    for (var i = li; i < n; i += 256u) {
        r = rank(i, n);
        if (r < TOPK) { cand[t * TOPK + r] = v[i]; }
    }
}

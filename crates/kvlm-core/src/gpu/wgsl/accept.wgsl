// Verification. Picks a token for every row, keeps the drafted tokens that match, and commits
// them. Runs on the GPU so decode steps can be queued without a round trip.
//
// Without CHOOSE it picks the best token. With it, it draws one like `Sampler::pick` in
// sampler.rs. The random number depends only on the seed and the place in the reply, so
// drafting does not change what is written.

struct Params { rows: u32, groups: u32, pad0: u32, pad1: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> best: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> st: State;
@group(0) @binding(3) var<storage, read_write> out: array<u32>; // ring of accepted tokens
@group(0) @binding(4) var<storage, read_write> steps: array<u32>; // tokens gained per cycle, + 256 for a copied draft
@group(0) @binding(5) var<storage, read_write> history: array<u32>; // the token at every position

var<workgroup> lane: array<vec2<f32>, 256>;
var<workgroup> pick: array<u32, 32>;
//#if CHOOSE == 1
struct Choice { temperature: f32, top_k: u32, top_p: f32, key: u32 }
@group(0) @binding(6) var<storage, read_write> cand: array<vec2<f32>>; // 64 for each row, best first
@group(0) @binding(7) var<storage, read_write> choice: Choice;
@group(0) @binding(8) var<storage, read_write> seen: array<atomic<u32>>; // tokens with a penalty

var<workgroup> order: array<u32, 64>;

// PCG. The same as `hash` in sampler.rs.
fn hash(x: u32) -> u32 {
    let v = x * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}

// Draw from the ranked candidates in `lane`. `at` counts the tokens of the reply.
fn draw(at: u32) -> u32 {
    let top = lane[order[0]];
    if (choice.temperature <= 0.0) { return bitcast<u32>(top.y); }
    var total = 0.0;
    for (var i = 0u; i < choice.top_k; i++) { total += exp((lane[order[i]].x - top.x) / choice.temperature); }
    var mass = 0.0;
    var n = 0u;
    while (n < choice.top_k && (n == 0u || mass < choice.top_p * total)) {
        mass += exp((lane[order[n]].x - top.x) / choice.temperature);
        n++;
    }
    var u = f32(hash(at ^ choice.key) >> 8u) / 16777216.0 * mass;
    for (var i = 0u; i < n; i++) {
        let c = lane[order[i]];
        u -= exp((c.x - top.x) / choice.temperature);
        if (u < 0.0) { return bitcast<u32>(c.y); }
    }
    return bitcast<u32>(lane[order[n - 1u]].y);
}
//#endif

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
//#if CHOOSE == 1
    for (var t = 0u; t < ROWS; t++) {
        // The logits already have the penalty, except for tokens that are new in this very step.
        if (li < 64u) {
            var c = cand[t * 64u + li];
            let id = bitcast<u32>(c.y);
            if (st.penalty != 1.0 && (atomicLoad(&seen[id / 32u]) >> (id % 32u) & 1u) == 0u) {
                for (var i = 0u; i < t; i++) {
                    if (pick[i] == id) {
                        c.x = select(c.x * st.penalty, c.x / st.penalty, c.x > 0.0);
                        break;
                    }
                }
            }
            lane[li] = c;
        }
        workgroupBarrier();
        if (li < 64u) {
            var rank = 0u;
            for (var i = 0u; i < 64u; i++) {
                rank += u32(lane[i].x > lane[li].x || (lane[i].x == lane[li].x && i < li));
            }
            order[rank] = li;
        }
        workgroupBarrier();
        // The first token of the reply was picked before the first of these steps.
        if (li == 0u) { pick[t] = draw(st.out_len + t + 1u); }
        workgroupBarrier();
    }
//#else
    for (var t = 0u; t < ROWS; t++) {
        var m = vec2<f32>(-1e30, 0.0);
        for (var g = li; g < p.groups; g += 256u) {
            let c = best[t * p.groups + g];
            if (c.x > m.x) { m = c; }
        }
        lane[li] = m;
        workgroupBarrier();
        if (li < 16u) {
            for (var i = 1u; i < 16u; i++) {
                let c = lane[li + i * 16u];
                if (c.x > m.x || (c.x == m.x && bitcast<u32>(c.y) < bitcast<u32>(m.y))) { m = c; }
            }
            lane[li] = m;
        }
        workgroupBarrier();
        if (li == 0u) {
            for (var i = 1u; i < 16u; i++) {
                let c = lane[i];
                if (c.x > m.x || (c.x == m.x && bitcast<u32>(c.y) < bitcast<u32>(m.y))) { m = c; }
            }
            pick[t] = bitcast<u32>(m.y);
        }
        workgroupBarrier();
    }
//#endif
    if (li == 0u) {
        // Row t predicts the token after tokens[t]. tokens[1..] are the draft.
        var kept = 0u;
//#if ROWS > 1
        while (kept + 1u < ROWS && pick[kept] == st.tokens[kept + 1u]) { kept++; }
//#endif
        for (var i = 0u; i <= kept; i++) {
            out[(st.out_len + i) % OUT_RING] = pick[i];
            history[st.past + 1u + i] = pick[i];
//#if CHOOSE == 1
            atomicOr(&seen[pick[i] / 32u], 1u << (pick[i] % 32u));
//#endif
        }
        st.out_len += kept + 1u;
//#if ROWS > 1
        steps[st.cycles % OUT_RING] = kept + 1u + 256u * st.copied;
        if (st.copied == 1u) { st.copy_failed = u32(kept < 5u); }
//#else
        steps[st.cycles % OUT_RING] = 1u;
//#endif
        st.cycles += 1u;
//#if ROWS > 1
        st.past += kept + 1u;
//#else
        st.past += st.n;
//#endif
        st.tokens[0] = pick[kept];
        st.n = 1u; // a drafted block sets its own size
    }
}

// Greedy verification. Picks the best token of every row, keeps the drafted tokens that
// match, and commits them. Runs on the GPU so decode steps can be queued without a round trip.

struct Params { rows: u32, groups: u32, pad0: u32, pad1: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> best: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> st: State;
@group(0) @binding(3) var<storage, read_write> out: array<u32>; // ring of accepted tokens
@group(0) @binding(4) var<storage, read_write> steps: array<u32>; // tokens gained per cycle, + 256 for a copied draft
@group(0) @binding(5) var<storage, read_write> history: array<u32>; // the token at every position

var<workgroup> lane: array<vec2<f32>, 256>;
var<workgroup> pick: array<u32, 32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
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
    if (li == 0u) {
        // Row t predicts the token after tokens[t]. tokens[1..] are the draft.
        var kept = 0u;
//#if ROWS > 1
        while (kept + 1u < ROWS && pick[kept] == st.tokens[kept + 1u]) { kept++; }
//#endif
        for (var i = 0u; i <= kept; i++) {
            out[(st.out_len + i) % OUT_RING] = pick[i];
            history[st.past + 1u + i] = pick[i];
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

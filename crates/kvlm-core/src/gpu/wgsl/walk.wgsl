// Choose the drafted tokens: one candidate for every place after the anchor.
//
// A drafted token only counts if all before it were right. So what matters is how many tokens a
// path is expected to keep: p1 + p1 * p2 + p1 * p2 * p3 + ... This finds the best of all paths,
// from the end to the start (dynamic programming). Following the best next candidate instead can
// run into a place with nothing good after it. The idea is from chonk.cpp (MIT).

@group(0) @binding(0) var<storage, read_write> cand: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> st: State;
@group(0) @binding(2) var<storage, read_write> score: array<f32>; // [place][candidate before][candidate]

var<workgroup> worth: array<f32, 32>; // Tokens expected after each candidate, for two places.
var<workgroup> choice: array<u32, 16 * BLOCK>;

@compute @workgroup_size(16)
fn main(@builtin(local_invocation_index) before: u32) {
    // Nothing follows the last place.
    worth[(BLOCK & 1u) * 16u + before] = 0.0;
    workgroupBarrier();
    for (var t = BLOCK - 1u; t > 0u; t--) {
        let row = t * 256u + before * 16u;
        var top = score[row];
        for (var k = 1u; k < 16u; k++) { top = max(top, score[row + k]); }
        var total = 0.0;
        var best = -1.0;
        var pick = 0u;
        for (var k = 0u; k < 16u; k++) {
            let p = exp(score[row + k] - top);
            total += p;
            let gain = p * (1.0 + worth[((t + 1u) & 1u) * 16u + k]);
            if (gain > best) { best = gain; pick = k; }
        }
        choice[t * 16u + before] = pick;
        worth[(t & 1u) * 16u + before] = best / total;
        workgroupBarrier();
    }
    if (before == 0u) {
        var k = 0u;
        for (var t = 1u; t < BLOCK; t++) {
            k = choice[t * 16u + k];
            st.tokens[t] = bitcast<u32>(cand[t * 16u + k].y);
        }
        st.n = BLOCK;
    }
}

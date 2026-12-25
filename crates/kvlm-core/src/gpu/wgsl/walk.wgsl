// Follow the best-scoring candidates from the anchor and write them as the drafted tokens.

@group(0) @binding(0) var<storage, read_write> cand: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> st: State;
@group(0) @binding(2) var<storage, read_write> score: array<f32>;

@compute @workgroup_size(1)
fn main() {
    var prev = 0u;
    for (var t = 1u; t < BLOCK; t++) {
        var k = 0u;
        for (var i = 1u; i < 16u; i++) {
            if (score[t * 256u + prev * 16u + i] > score[t * 256u + prev * 16u + k]) { k = i; }
        }
        st.tokens[t] = bitcast<u32>(cand[t * 16u + k].y);
        prev = k;
    }
    st.n = BLOCK;
}

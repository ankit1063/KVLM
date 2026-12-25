// DFlash 2 candidate selector: a low-rank score for every (previous, next) candidate pair.
//   score[prev][k] = logit[k] + sum_r pred[prev][r] * gate[t][r] * succ[k][r]
// Table rows are Q8_0: 64 words of i8, then 4 words with eight f16 scales.

@group(0) @binding(0) var<storage, read> pred: array<u32>;
@group(0) @binding(1) var<storage, read> succ: array<u32>;
@group(0) @binding(2) var<storage, read_write> gate: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> cand: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> st: State;
@group(0) @binding(5) var<storage, read_write> score: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x + 1u;
    let prev = li / 16u;
    let k = li % 16u;
    let next = cand[t * 16u + k];
    var from_id = st.tokens[0];
    if (t > 1u) { from_id = bitcast<u32>(cand[(t - 1u) * 16u + prev].y); }
    let a = from_id * 68u;
    let b = bitcast<u32>(next.y) * 68u;
    var sum = 0.0;
    for (var blk = 0u; blk < 8u; blk++) {
        let sa = unpack2x16float(pred[a + 64u + (blk >> 1u)])[blk & 1u];
        let sb = unpack2x16float(succ[b + 64u + (blk >> 1u)])[blk & 1u];
        var s = 0.0;
        for (var i = blk * 8u; i < blk * 8u + 8u; i++) {
            s += dot(vec4<f32>(unpack4xI8(pred[a + i])) * vec4<f32>(unpack4xI8(succ[b + i])), gate[t * 64u + i]);
        }
        sum += s * sa * sb;
    }
    score[t * 256u + li] = sum + next.x;
}

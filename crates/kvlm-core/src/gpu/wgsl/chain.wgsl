// DSpine's score for every (previous, next) candidate pair. The last message was written before
// anyone knew the previous token. Here it is replaced by the message of each candidate for it:
//   score[prev][k] = logit[k] + size * (message(prev) - message used) . word[k]
// `word` is what the last write does to the logit of a token, worked out when the drafter was
// converted. One workgroup per place and previous candidate.

@group(0) @binding(0) var<storage, read> tokens: array<u32>; // 1024 bytes and 32 scales per token
@group(0) @binding(1) var<storage, read> words: array<u32>; // 512 bytes and 16 scales per token
@group(0) @binding(2) var<storage, read_write> kept: array<vec4<f32>>; // from bridge.wgsl
@group(0) @binding(3) var<storage, read_write> cand: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> st: State;
@group(0) @binding(5) var<storage, read_write> score: array<f32>;
@group(0) @binding(6) var<storage, read> bias: array<vec4<f32>>;

var<workgroup> change: array<vec4<f32>, 128>;
var<workgroup> sums: array<f32, 256>;

fn entry(row: u32, i: u32) -> vec4<f32> {
    return vec4<f32>(unpack4xI8(tokens[row + i])) * unpack2x16float(tokens[row + 256u + (i >> 4u)])[(i >> 3u) & 1u];
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x / 16u + 1u;
    let prev = wg.x % 16u;
    var id = st.tokens[0];
    if (t > 1u) { id = bitcast<u32>(cand[(t - 1u) * 16u + prev].y); }
    if (li < 128u) {
        let sum = kept[t * 257u + li] + entry(id * 272u, li) + bias[li];
        change[li] = entry(id * 272u, 128u + li) / (1.0 + exp(-sum)) - kept[t * 257u + 128u + li];
    }
    workgroupBarrier();
    let part = li % 16u;
    let row = bitcast<u32>(cand[t * 16u + li / 16u].y) * 136u;
    var sum = 0.0;
    for (var i = part * 8u; i < part * 8u + 8u; i++) { sum += dot(change[i], vec4<f32>(unpack4xI8(words[row + i]))); }
    sums[li] = sum * unpack2x16float(words[row + 128u + (part >> 1u)])[part & 1u];
    workgroupBarrier();
    if (li < 16u) {
        sum = 0.0;
        for (var i = 0u; i < 16u; i++) { sum += sums[li * 16u + i]; }
        score[t * 256u + prev * 16u + li] = cand[t * 16u + li].x + kept[t * 257u + 256u].x * sum;
    }
}

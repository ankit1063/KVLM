// h[t] = embedding of tokens[t] * EMBED_SCALE, read from an interleaved matrix. With NORMED every
// token has a scale of its own on top.

struct Params { blocks: u32, mask_token: u32, pad0: u32, pad1: u32 }

@group(0) @binding(0) var<uniform> p: Params;
//#if NORMED
@group(0) @binding(3) var<storage, read> own: array<f32>;
//#endif
@group(0) @binding(4) var<storage, read_write> st: State;
@group(0) @binding(5) var<storage, read_write> h: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let b = wg.y * 64u + li;
    if (b >= p.blocks) { return; }
    var id = st.tokens[wg.x];
//#if DRAFT
    if (wg.x > 0u) { id = p.mask_token; }
//#endif
    var scale = EMBED_SCALE;
//#if NORMED
    scale *= own[id];
//#endif
    let v = weights_at(id >> 5u, p.blocks, b, id & 31u);
    let o = (wg.x * p.blocks + b) * 8u;
    for (var k = 0u; k < 4u; k++) {
        h[o + k] = (vec4<f32>(unpack4xI8(v.lo[k])) * v.scale.x - v.low) * scale;
        h[o + 4u + k] = (vec4<f32>(unpack4xI8(v.hi[k])) * v.scale.y - v.low) * scale;
    }
}

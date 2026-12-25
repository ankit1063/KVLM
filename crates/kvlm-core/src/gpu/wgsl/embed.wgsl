// h[t] = embedding of tokens[t], read from the interleaved Q6_K output matrix.

struct Params { blocks: u32, mask_token: u32, pad0: u32, pad1: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> ws: array<u32>;
@group(0) @binding(3) var<storage, read> wh: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> st: State;
@group(0) @binding(5) var<storage, read_write> h: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) b: u32) {
    if (b >= p.blocks) { return; }
    var id = st.tokens[wg.x];
//#if DRAFT
    if (wg.x > 0u) { id = p.mask_token; }
//#endif
    let i = ((id >> 5u) * p.blocks + b) * 32u + (id & 31u);
    let code = w[i];
    let hb = wh[i];
    let s = unpack2x16float(ws[i]);
    let o = (wg.x * p.blocks + b) * 8u;
    for (var k = 0u; k < 4u; k++) {
        let lo = (code[k] & 0x0f0f0f0fu) | (((hb.x >> (2u * k)) & 0x03030303u) << 4u);
        let hi = ((code[k] >> 4u) & 0x0f0f0f0fu) | (((hb.y >> (2u * k)) & 0x03030303u) << 4u);
        h[o + k] = (vec4<f32>(unpack4xU8(lo)) - 32.0) * s.x;
        h[o + 4u + k] = (vec4<f32>(unpack4xU8(hi)) - 32.0) * s.y;
    }
}

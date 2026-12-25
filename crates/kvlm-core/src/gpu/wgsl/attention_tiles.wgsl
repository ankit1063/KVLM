// Prepare the input of attention_units.wgsl: half-float tiles of 16 x 16.
//
// QUERIES  one workgroup per token and 8 heads:
//            qt[token / 16][head][column / 16][token % 16][column % 16]
// else     one workgroup per 8 positions and key/value head. Every head and token of the batch
//          then reads the same decoded entries, instead of decoding them again:
//            kt, vt[position / 16][kv head][column / 16][position % 16][column % 16]
//          Positions count from the first one the batch can see, rounded down to a tile.

struct Params { heads: u32, kv_heads: u32, slots: u32, window: u32, x_stride: u32, y_stride: u32, gate_offset: u32, pad: u32 }

@group(0) @binding(0) var<uniform> p: Params;
//#if QUERIES
@group(0) @binding(1) var<storage, read_write> q: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> qt: array<vec4<f16>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    let head = wg.y * 8u + (li >> 5u);
    let quad = li & 31u;
    if (head >= p.heads) { return; }
    let to = (((t >> 4u) * p.heads + head) * 8u + (quad >> 2u)) * 64u + (t & 15u) * 4u + (quad & 3u);
    qt[to] = vec4<f16>(q[(t * p.heads + head) * 32u + quad]);
}
//#else
@group(0) @binding(2) var<storage, read_write> kc: array<u32>;
@group(0) @binding(3) var<storage, read_write> vc: array<u32>;
@group(0) @binding(4) var<storage, read_write> st: State;
@group(0) @binding(6) var<storage, read_write> kt: array<vec4<f16>>;
@group(0) @binding(7) var<storage, read_write> vt: array<vec4<f16>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let near = st.past + 1u - min(st.past + 1u, p.window);
    let rel = wg.x * 8u + (li >> 5u);
    let pos = near - near % 16u + rel;
    if (pos >= st.past + st.n) { return; }
    let kv = wg.y;
    let quad = li & 31u;
    let entry = ((pos % p.slots) * p.kv_heads + kv) * KV_WORDS;
    let to = (((rel >> 4u) * p.kv_heads + kv) * 8u + (quad >> 2u)) * 64u + (rel & 15u) * 4u + (quad & 3u);
    kt[to] = vec4<f16>(key4(entry, quad) * key_scale(entry, quad >> 3u));
    vt[to] = vec4<f16>(value4(entry, quad));
}
//#endif

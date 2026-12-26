// Prepare the input of attention_units.wgsl: half-float tiles of 16 x 16.
//
// QUERIES  one workgroup per token and 256 / QUADS heads:
//            qt[token / 16][head][column / 16][token % 16][column % 16]
// else     one workgroup per 256 / QUADS positions and key/value head. Every head and token of the batch
//          then reads the same decoded entries, instead of decoding them again:
//            kt, vt[position / 16][kv head][column / 16][position % 16][column % 16]
//          With PLAIN, for attention_wide.wgsl: qt[token][head][column], kt[position][kv head][column].
//          Positions count from the first one the batch can see, rounded down to a tile.

// Pieces of 16 values in a head, and heads or positions per workgroup.
const PIECES: u32 = HD / 16u;
const PER_GROUP: u32 = 256u / QUADS;

struct Params { heads: u32, kv_heads: u32, slots: u32, window: u32, x_stride: u32, y_stride: u32, gate_offset: u32, section: u32 }

@group(0) @binding(0) var<uniform> p: Params;
//#if QUERIES
@group(0) @binding(1) var<storage, read_write> q: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> qt: array<vec4<f16>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    let head = wg.y * PER_GROUP + li / QUADS;
    let quad = li % QUADS;
    if (head >= p.heads || li >= PER_GROUP * QUADS) { return; }
//#if PLAIN
    let to = (t * p.heads + head) * QUADS + quad;
//#else
    let to = (((t >> 4u) * p.heads + head) * PIECES + (quad >> 2u)) * 64u + (t & 15u) * 4u + (quad & 3u);
//#endif
    qt[to] = vec4<f16>(q[(t * p.heads + head) * QUADS + quad]);
}
//#else
@group(0) @binding(2) var<storage, read_write> kc: array<u32>;
@group(0) @binding(3) var<storage, read_write> vc: array<u32>;
@group(0) @binding(4) var<storage, read_write> st: State;
fn past() -> u32 { return cached(st.past, st.skipped[p.section], st.picked); }
@group(0) @binding(6) var<storage, read_write> kt: array<vec4<f16>>;
@group(0) @binding(7) var<storage, read_write> vt: array<vec4<f16>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let near = past() + 1u - min(past() + 1u, p.window);
    let rel = wg.x * PER_GROUP + li / QUADS;
    let pos = near - near % 16u + rel;
    if (pos >= past() + st.n || li >= PER_GROUP * QUADS) { return; }
    let kv = wg.y;
    let quad = li % QUADS;
    let at = (pos % p.slots) * p.kv_heads + kv;
    let key = at * K_WORDS;
//#if PLAIN
    let to = (rel * p.kv_heads + kv) * QUADS + quad;
//#else
    let to = (((rel >> 4u) * p.kv_heads + kv) * PIECES + (quad >> 2u)) * 64u + (rel & 15u) * 4u + (quad & 3u);
//#endif
    kt[to] = vec4<f16>(key4(key, quad) * key_scale(key, quad >> 3u));
    vt[to] = vec4<f16>(value4(at * V_WORDS, quad));
}
//#endif

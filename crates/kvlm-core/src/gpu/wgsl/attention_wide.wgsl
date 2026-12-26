// Attention for reading prompts in one pass, on matrices that a whole workgroup shares
// (VK_NV_cooperative_matrix2). Writes what the COMBINE pass of attention.wgsl reads, as a single
// stretch, like attention_units.wgsl does in three passes.
//
// One workgroup takes TOKENS tokens of one head and walks along the context, SPAN positions at a
// time. For every token it keeps the highest score so far, the sum of the weights and the sum of
// the weighted values, both relative to that score. When a higher one turns up, the sums shrink
// to match. So no weights are ever stored.
//
// WGSL cannot express such matrices. `start`, `walk` and `finish` are placeholders, and wide.rs
// puts matrix instructions in their place. These call the small functions below, once per element.
//
// Constants from Rust: TOKENS, SPAN, LANES, HD (values per head), SCALE (1 / sqrt(HD)).

struct Params { heads: u32, kv_heads: u32, slots: u32, window: u32, x_stride: u32, y_stride: u32, gate_offset: u32, section: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read_write> st: State;
fn past() -> u32 { return cached(st.past, st.skipped[p.section], st.picked); }
@group(0) @binding(5) var<storage, read_write> qt: array<f16>; // [token][head][column]
@group(0) @binding(6) var<storage, read_write> kt: array<f16>; // [position][kv head][column]
@group(0) @binding(7) var<storage, read_write> vt: array<f16>;
@group(0) @binding(8) var<storage, read_write> parts: array<f32>;

const NONE: f32 = -1e30;
const PART: u32 = 288u; // Values per token and head in `parts`.
// Heads shorter than 256 values are stored several times over, and only the first copy is used:
// the values of the other copies, with the two numbers of their ends.
const OTHERS: u32 = 256u / HD - 1u;
const UNUSED: u32 = max(OTHERS * (HD + 2u), 1u);

// The first position of the first tile. Has to agree with attention_tiles.wgsl.
fn origin() -> u32 {
    let near = past() + 1u - min(past() + 1u, p.window);
    return near - near % 16u;
}

// The score of a token (row) and a position (column), if the token may see it.
fn score(row: u32, column: u32, v: f32, token: u32, position: u32) -> f32 {
    let to = past() + token + row + 1u;
    let since = to - min(to, p.window);
    let pos = position + column;
    return select(NONE, v * SCALE, pos >= since && pos < to);
}
fn highest(a: f32, b: f32) -> f32 { return max(a, b); }
fn raise(row: u32, column: u32, a: f32, b: f32) -> f32 { return max(a, b); }
fn weigh(row: u32, column: u32, s: f32, peak: f32) -> f32 { return select(0.0, exp(s - peak), s > NONE); }
fn decay(row: u32, column: u32, before: f32, peak: f32) -> f32 { return exp(before - peak); }
fn first(a: f32, b: f32) -> f32 { return a; }
// The end of a part: the highest score and the sum of the weights.
fn close(row: u32, column: u32, peak: f32, sum: f32, at: u32) -> f32 {
    if (column == 0u) {
        let to = at + row * p.heads * PART + 256u;
        parts[to] = peak;
        parts[to + 1u] = sum;
    }
    return peak;
}

// Load the queries.
fn start(at: u32, stride: u32) { parts[at] = f32(qt[at]); }
// Take in the SPAN positions from `position` on.
fn walk(at: u32, stride: u32, token: u32, position: u32) { parts[at] = f32(kt[at] + vt[at]); }
// Store the sums.
fn finish(at: u32, stride: u32) { parts[at] = 0.0; }

@compute @workgroup_size(LANES)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let head = wg.y;
    let kv = head * p.kv_heads / p.heads;
    let token = wg.x * TOKENS;
    let at = (token * p.heads + head) * PART;
    for (var i = li; i < TOKENS * OTHERS * (HD + 2u); i += LANES) {
        let copy = i % UNUSED / (HD + 2u) + 1u;
        let column = i % UNUSED % (HD + 2u);
        let to = at + i / UNUSED * p.heads * PART;
        parts[to + select(256u + copy * 4u + column - HD, copy * HD + column, column < HD)] = 0.0;
    }
    start((token * p.heads + head) * HD, p.heads * HD);
    let start_at = origin();
    let count = past() + min(token + TOKENS, st.n) - start_at;
    for (var i = 0u; i < count; i += SPAN) {
        walk((i * p.kv_heads + kv) * HD, p.kv_heads * HD, token, start_at + i);
    }
    finish(at, p.heads * PART);
}

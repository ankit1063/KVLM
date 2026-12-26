// y[t][row] = dot(W[row], x[t]) on the GPU's matrix units, in 8-bit integers.
//
// The 32 lanes of a subgroup share every matrix: each holds a few elements in its registers. The
// weights are packed (LANED in weights.wgsl) so that a lane reads just the elements it holds,
// 16 bytes in a row. Nothing passes through shared memory and no lane waits for another. Reading
// a prompt this is twice as fast as matmul_units.wgsl. For a few tokens only the memory limits
// it: 16 tokens take as long as one.
//
// The unit multiplies 16 rows x 32 columns by 32 columns x 8 tokens. Lane 4 * g + l holds
//   of the weights  rows g and g + 8, columns 4 * l and 16 + 4 * l, four bytes each,
//   of the input    token g, the same columns,
//   of the sums     rows g and g + 8, tokens 2 * l and 2 * l + 1.
// The driver chooses this order, so lanes.rs tests it before it is used.
//
// Integer sums are exact, and every batch size adds the blocks up in the same order. So all of
// them give the same bits, if PARTS is the same.
//
// Constants from Rust: TT (times 8 tokens per workgroup), PARTS (ranges of columns side by side),
// PACKED (input from retile.wgsl), ONE (a single token), HEAD (track the best logit per group).

struct Params { blocks: u32, y_offset: u32, x_stride: u32, y_stride: u32, first_group: u32, pad0: u32, pad1: u32, pad2: u32 }

@group(0) @binding(0) var<uniform> p: Params;
//#if PACKED
@group(0) @binding(3) var<storage, read_write> x: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> xs: array<vec4<f32>>;
//#else
@group(0) @binding(3) var<storage, read_write> xq: array<u32>;
@group(0) @binding(4) var<storage, read_write> xs: array<f32>;
//#endif
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
//#if HEAD
@group(0) @binding(7) var<storage, read_write> st: State;
@group(0) @binding(8) var<storage, read> seen: array<u32>;
@group(0) @binding(9) var<storage, read_write> best: array<vec2<f32>>; // (logit, bitcast id)
var<workgroup> top: array<vec2<f32>, 64 * TT>; // [token][g]
//#endif

//#if PARTS > 1
var<workgroup> part_sums: array<vec4<f32>, 64 * PARTS * TT>;
//#endif

//#if HEAD
// The largest of four logits, whose tokens are 8 apart, with its token.
fn highest(v: vec4<f32>, id: u32) -> vec2<f32> {
    var m = vec2<f32>(v.x, bitcast<f32>(id));
    for (var k = 1u; k < 4u; k++) {
        if (v[k] > m.x) { m = vec2<f32>(v[k], bitcast<f32>(id + k * 8u)); }
    }
    return m;
}
//#endif

// The elements that this lane holds of the product of two matrices. wide.rs puts the matrix
// instructions here.
fn product(a: vec4<u32>, b: vec2<u32>) -> vec4<i32> { return vec4<i32>(a) + vec4<i32>(b.xyxy); }

//#if SHAPED
// What some models do to their output: a factor, then a tanh that flattens it.
fn shape_logits(v: vec4<f32>) -> vec4<f32> { return tanh(v * (LOGIT_SCALE / LOGIT_CAP)) * LOGIT_CAP; }
//#endif

@compute @workgroup_size(32 * PARTS)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let lane = li & 31u;
    let part = li >> 5u;
    let g = lane >> 2u;
    let l = lane & 3u;
    // Workgroups that run at the same time have different tokens, and share the weights they read.
    let first = wg.x * TT;
    let group = wg.y;
    // Of 16 rows each.
    //#for j TT
    var upper_$j = vec4<f32>();
    var lower_$j = vec4<f32>();
    //#next j

    for (var b = part; b < BLOCKS; b += PARTS) {
        let w = lane_weights(p.first_group + group, BLOCKS, b, lane);
        //#for j TT
        {
//#if PACKED
            let i = (first + $ju) * BLOCKS + b;
            let xb = x[i * 32u + lane];
            let info = xs[i * 4u + l];
            let s = info.xyxy;
//#else
            let i = ((first + $ju) * 8u + g) * p.x_stride + b;
            let xb = vec2<u32>(xq[i * 8u + l], xq[i * 8u + l + 4u]);
            let at = ((first + $ju) * 8u + l * 2u) * p.x_stride + b;
            let s = vec2<f32>(xs[at], xs[at + p.x_stride]).xyxy;
//#endif
//#if BITS == 6
//#if MINS
            upper_$j = fma(vec4<f32>(product(w.upper, xb)), w.scale_upper.xxyy * s, upper_$j);
            lower_$j = fma(vec4<f32>(product(w.lower, xb)), w.scale_lower.xxyy * s, lower_$j);
//#else
            // Each half of the columns has its own scale.
            const EVEN = vec4<u32>(0xffffffffu, 0u, 0xffffffffu, 0u);
            upper_$j = fma(vec4<f32>(product(w.upper & EVEN, xb)), w.scale_upper.xxzz * s, upper_$j);
            upper_$j = fma(vec4<f32>(product(w.upper & ~EVEN, xb)), w.scale_upper.yyww * s, upper_$j);
            lower_$j = fma(vec4<f32>(product(w.lower & EVEN, xb)), w.scale_lower.xxzz * s, lower_$j);
            lower_$j = fma(vec4<f32>(product(w.lower & ~EVEN, xb)), w.scale_lower.yyww * s, lower_$j);
//#endif
//#else
            upper_$j = fma(vec4<f32>(product(w.upper, xb)), w.scale_upper.xxyy * s, upper_$j);
            lower_$j = fma(vec4<f32>(product(w.lower, xb)), w.scale_lower.xxyy * s, lower_$j);
//#endif
//#if MINS
//#if PACKED
            let total = info.zwzw * s;
//#else
            let total = vec4<f32>(product(vec4<u32>(0x01010101u), xb)) * s;
//#endif
            upper_$j = fma(total, -w.low_upper.xxyy, upper_$j);
            lower_$j = fma(total, -w.low_lower.xxyy, lower_$j);
//#endif
        }
        //#next j
    }

//#if PARTS > 1
    //#for j TT
    part_sums[(li * TT + $ju) * 2u] = upper_$j;
    part_sums[(li * TT + $ju) * 2u + 1u] = lower_$j;
    //#next j
    workgroupBarrier();
    if (part > 0u) { return; }
    for (var k = 1u; k < PARTS; k++) {
        //#for j TT
        upper_$j += part_sums[((k * 32u + lane) * TT + $ju) * 2u];
        lower_$j += part_sums[((k * 32u + lane) * TT + $ju) * 2u + 1u];
        //#next j
    }
//#endif

    //#for j TT
//#if ONE
    if (l == 0u) {
//#else
    {
//#endif
        let t = (first + $ju) * 8u + l * 2u;
        // Rows g, g + 8, g + 16 and g + 24 of both tokens.
        var a = vec4<f32>(upper_$j.xz, lower_$j.xz);
        var b = vec4<f32>(upper_$j.yw, lower_$j.yw);
//#if SHAPED
        a = shape_logits(a);
        b = shape_logits(b);
//#endif
//#if HEAD
        let marks = vec4<u32>(seen[group]) >> (vec4<u32>(0u, 8u, 16u, 24u) + g);
        let marked = (marks & vec4<u32>(1u)) == vec4<u32>(1u);
        a = select(a, select(a * st.penalty, a / st.penalty, a > vec4<f32>()), marked);
        b = select(b, select(b * st.penalty, b / st.penalty, b > vec4<f32>()), marked);
        top[($ju * 8u + l * 2u) * 8u + g] = highest(a, group * 32u + g);
        top[($ju * 8u + l * 2u + 1u) * 8u + g] = highest(b, group * 32u + g);
//#endif
        let at = t * p.y_stride + p.y_offset + group * 32u + g;
        for (var k = 0u; k < 4u; k++) { y[at + k * 8u] = a[k]; }
//#if ONE == 0
        for (var k = 0u; k < 4u; k++) { y[at + p.y_stride + k * 8u] = b[k]; }
//#endif
    }
    //#next j
//#if HEAD
    workgroupBarrier();
    if (li < 8u * TT) {
        var m = top[li * 8u];
        for (var i = 1u; i < 8u; i++) {
            let v = top[li * 8u + i];
            if (v.x > m.x || (v.x == m.x && bitcast<u32>(v.y) < bitcast<u32>(m.y))) { m = v; }
        }
//#if ONE
        if (li == 0u) { best[group] = m; }
//#else
        best[(first * 8u + li) * (p.y_stride / 32u) + group] = m;
//#endif
    }
//#endif
}

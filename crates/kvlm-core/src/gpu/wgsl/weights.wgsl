// Weight matrices, in the layouts that weights.rs packs. Weights are interleaved over 32 rows,
// so the 32 lanes of a subgroup read one contiguous run.
//
// Constants from Rust:
//   BITS 4  32 weights are 16 bytes of nibbles          (Q4_0, Q4_K)
//   BITS 6  the same, and 8 bytes with two more bits    (Q5_0, Q5_K, Q6_K)
//   BITS 8  32 signed bytes                             (Q8_0, and rounded half floats)
//   MINS    codes start at a minimum, not around zero   (Q4_K, Q5_K)
//   LANED   packed for matmul_lanes.wgsl: each lane reads bytes of four rows, see `lane_weights`

@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> ws: array<u32>;
//#if BITS == 6
@group(0) @binding(6) var<storage, read> wh: array<vec2<u32>>;
//#endif
//#if MINS
@group(0) @binding(10) var<storage, read> wd: array<u32>;
//#endif

// 32 weights of one row: signed byte * scale - low, with one scale for each 16 of them.
struct Weights { lo: vec4<u32>, hi: vec4<u32>, scale: vec2<f32>, low: f32 }

// Turn unsigned codes into signed bytes: (c | 0x80) - zero never borrows from the
// neighbouring byte, and flipping the top bit afterwards gives two's complement.
fn center(c: vec4<u32>, zero: u32) -> vec4<u32> {
    return ((c | vec4<u32>(0x80808080u)) - vec4<u32>(zero)) ^ vec4<u32>(0x80808080u);
}

//#if LANED
// What lane 4 * g + l holds of 32 rows and 32 columns. In every vector:
//   row g, columns 4 * l;  row g, columns 16 + 4 * l;  row g + 8, the same two.
// `upper` has these rows and `lower` the ones 16 further down. The scales are those of the two
// rows, or with 6 bits and no minimum, of each vector component.
struct LaneWeights {
    upper: vec4<u32>, lower: vec4<u32>,
//#if BITS == 6
//#if MINS
    scale_upper: vec2<f32>, scale_lower: vec2<f32>,
//#else
    scale_upper: vec4<f32>, scale_lower: vec4<f32>,
//#endif
//#else
    scale_upper: vec2<f32>, scale_lower: vec2<f32>,
//#endif
    low_upper: vec2<f32>, low_lower: vec2<f32>,
}

fn lane_codes(i: u32, side: u32) -> vec4<u32> {
//#if BITS == 8
    return w[i * 2u + side];
//#else
    let pair = select(w[i].xy, w[i].zw, side == 1u);
    var c = (pair.xxyy >> vec4<u32>(0u, 4u, 0u, 4u)) & vec4<u32>(0x0f0f0f0fu);
//#if BITS == 6
    c |= ((vec4<u32>(wh[i][side]) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(0x03030303u)) << vec4<u32>(4u);
//#endif
    return c;
//#endif
}

fn signed_codes(c: vec4<u32>) -> vec4<u32> {
//#if MINS
    return c;
//#else
//#if BITS == 4
    return center(c, 0x08080808u);
//#else
//#if BITS == 6
    return center(c, 0x20202020u);
//#else
    return c;
//#endif
//#endif
//#endif
}

fn lane_weights(group: u32, blocks: u32, b: u32, lane: u32) -> LaneWeights {
    let at = group * blocks + b;
    let g = lane >> 2u;
    var o: LaneWeights;
    o.upper = signed_codes(lane_codes(at * 32u + lane, 0u));
    o.lower = signed_codes(lane_codes(at * 32u + lane, 1u));
//#if MINS
    let far = (group * (blocks >> 3u) + (b >> 3u)) * 32u + g;
    let a = unpack2x16float(wd[far]);
    let c = unpack2x16float(wd[far + 8u]);
    let d = unpack2x16float(wd[far + 16u]);
    let e = unpack2x16float(wd[far + 24u]);
    // Scale and minimum of row g, then of row g + 8.
    let up = vec4<f32>((vec4<u32>(ws[at * 16u + g]) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u));
    let lo = vec4<f32>((vec4<u32>(ws[at * 16u + g + 8u]) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u));
    o.scale_upper = up.xz * vec2<f32>(a.x, c.x);
    o.low_upper = up.yw * vec2<f32>(a.y, c.y);
    o.scale_lower = lo.xz * vec2<f32>(d.x, e.x);
    o.low_lower = lo.yw * vec2<f32>(d.y, e.y);
//#else
//#if BITS == 6
    o.scale_upper = vec4<f32>(unpack2x16float(ws[at * 32u + g]), unpack2x16float(ws[at * 32u + g + 8u]));
    o.scale_lower = vec4<f32>(unpack2x16float(ws[at * 32u + g + 16u]), unpack2x16float(ws[at * 32u + g + 24u]));
//#else
    o.scale_upper = unpack2x16float(ws[at * 16u + g]);
    o.scale_lower = unpack2x16float(ws[at * 16u + g + 8u]);
//#endif
//#endif
    return o;
}
//#endif

// Block `b` of a row. `group` counts 32 rows, `blocks` is the number of blocks per row.
fn weights_at(group: u32, blocks: u32, b: u32, row: u32) -> Weights {
    let i = (group * blocks + b) * 32u + row;
    var o: Weights;
//#if LANED
    // The row's bytes are spread over four lanes.
    let first = (group * blocks + b) * 32u + (row & 7u) * 4u;
    let pair = (row >> 2u) & 2u;
    for (var l = 0u; l < 4u; l++) {
        let c = lane_codes(first + l, row >> 4u);
        o.lo[l] = c[pair];
        o.hi[l] = c[pair + 1u];
    }
//#else
//#if BITS == 8
    o.lo = w[i * 2u];
    o.hi = w[i * 2u + 1u];
//#else
    let code = w[i];
    o.lo = code & vec4<u32>(0x0f0f0f0fu);
    o.hi = (code >> vec4<u32>(4u)) & vec4<u32>(0x0f0f0f0fu);
//#endif
//#if BITS == 6
    let h = wh[i];
    o.lo |= ((vec4<u32>(h.x) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(0x03030303u)) << vec4<u32>(4u);
    o.hi |= ((vec4<u32>(h.y) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(0x03030303u)) << vec4<u32>(4u);
//#endif
//#endif
//#if LANED
    let half_word = (group * blocks + b) * 32u + (row & 16u) + (row & 7u) * 2u + ((row >> 3u) & 1u);
//#else
    let half_word = i;
//#endif
//#if MINS
    let wide = unpack2x16float(wd[(group * (blocks >> 3u) + (b >> 3u)) * 32u + row]);
    let factors = ws[half_word >> 1u] >> ((half_word & 1u) * 16u);
    o.scale = vec2<f32>(wide.x * f32(factors & 255u));
    o.low = wide.y * f32((factors >> 8u) & 255u);
//#else
//#if BITS == 4
    o.lo = center(o.lo, 0x08080808u);
    o.hi = center(o.hi, 0x08080808u);
//#endif
//#if BITS == 6
    o.lo = center(o.lo, 0x20202020u);
    o.hi = center(o.hi, 0x20202020u);
    o.scale = unpack2x16float(ws[i]);
//#else
    o.scale = vec2<f32>(unpack2x16float(ws[half_word >> 1u])[half_word & 1u]);
//#endif
//#endif
    return o;
}

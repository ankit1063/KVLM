// Weight matrices, in the layouts that weights.rs packs. Weights are interleaved over 32 rows,
// so the 32 lanes of a subgroup read one contiguous run.
//
// Constants from Rust:
//   BITS 4  32 weights are 16 bytes of nibbles          (Q4_0, Q4_K)
//   BITS 6  the same, and 8 bytes with two more bits    (Q5_0, Q5_K, Q6_K)
//   BITS 8  32 signed bytes                             (Q8_0, and rounded half floats)
//   MINS    codes start at a minimum, not around zero   (Q4_K, Q5_K)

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

// Block `b` of a row. `group` counts 32 rows, `blocks` is the number of blocks per row.
fn weights_at(group: u32, blocks: u32, b: u32, row: u32) -> Weights {
    let i = (group * blocks + b) * 32u + row;
    var o: Weights;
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
//#if MINS
    let wide = unpack2x16float(wd[(group * (blocks >> 3u) + (b >> 3u)) * 32u + row]);
    let factors = ws[i >> 1u] >> ((i & 1u) * 16u);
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
    o.scale = vec2<f32>(unpack2x16float(ws[i >> 1u])[i & 1u]);
//#endif
//#endif
    return o;
}

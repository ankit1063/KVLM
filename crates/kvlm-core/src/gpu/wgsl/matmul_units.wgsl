// y[t][row] = dot(W[row], x[t]) for every layout of weights.wgsl and many tokens, on the GPU's matrix units
// (tensor cores), which multiply 16x16 half-float tiles.
//
// One workgroup computes 32 rows for TILES * 16 tokens. Each of its PARTS subgroups takes every
// PARTS-th block of columns: its 32 lanes unpack one row each into shared memory, then all of
// them multiply that 32x32 piece with the tiles from tiles.wgsl. The parts are summed at the end.
//
// Half-float sums round a little more than matmul.wgsl does, so this is for reading prompts
// only. Plain and speculative decoding both use matmul.wgsl and agree to the last bit.
//
// Constants from Rust: TILES, PARTS, BLOCKS (blocks of 32 columns per row).

struct Params { blocks: u32, y_offset: u32, x_stride: u32, y_stride: u32, first_group: u32, pad0: u32, pad1: u32, pad2: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(3) var<storage, read_write> x: array<f16>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

var<workgroup> weights: array<vec4<f16>, 256 * PARTS>; // [part][row][column / 4]
var<workgroup> sums: array<f16, 512 * TILES * PARTS>; // [part][row / 16][tile][token][row % 16]

// Four signed bytes as half floats, without the slow conversion: a number n from 0 to 255 in the
// middle bits of a half float with the exponent of 256 reads as 256 + n.
fn signed(bytes: u32) -> vec4<f16> {
    let n = bytes ^ 0x80808080u;
    let even = bitcast<vec2<f16>>(((n & 0x00ff00ffu) << 2u) | 0x5c005c00u);
    let odd = bitcast<vec2<f16>>((((n >> 8u) & 0x00ff00ffu) << 2u) | 0x5c005c00u);
    return vec4<f16>(even.x, odd.x, even.y, odd.y) - 384.0h;
}

@compute @workgroup_size(32 * PARTS)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let part = li >> 5u;
    let row = li & 31u;
    let mine = part * 256u;
    var acc: array<coop_mat16x16<f16, C>, 2 * TILES>;

    for (var b = part; b < BLOCKS; b += PARTS) {
        let v = weights_at(p.first_group + wg.x, BLOCKS, b, row);
        let low = f16(v.low);
        for (var k = 0u; k < 4u; k++) {
            let lo = signed(v.lo[k]) * f16(v.scale.x) - low;
            let hi = signed(v.hi[k]) * f16(v.scale.y) - low;
            let to = mine + row * 8u + k;
            weights[to] = lo;
            weights[to + 4u] = hi;
        }
        workgroupBarrier();
        for (var side = 0u; side < 2u; side++) {
            let upper = coopLoadT<coop_mat16x16<f16, A>>(&weights[mine + side * 4u], 8u);
            let lower = coopLoadT<coop_mat16x16<f16, A>>(&weights[mine + 128u + side * 4u], 8u);
            for (var t = 0u; t < TILES; t++) {
                let tile = ((wg.y * TILES + t) * BLOCKS * 2u + b * 2u + side) * 256u;
                let xt = coopLoad<coop_mat16x16<f16, B>>(&x[tile], 16u);
                acc[t] = coopMultiplyAdd(upper, xt, acc[t]);
                acc[TILES + t] = coopMultiplyAdd(lower, xt, acc[TILES + t]);
            }
        }
        workgroupBarrier();
    }

    for (var t = 0u; t < 2u * TILES; t++) { coopStore(acc[t], &sums[(part * 2u * TILES + t) * 256u], 16u); }
    workgroupBarrier();
    for (var t = part; t < TILES * 16u; t += PARTS) {
        let at = ((row >> 4u) * TILES + (t >> 4u)) * 256u + (t & 15u) * 16u + (row & 15u);
        var sum = 0.0;
        for (var k = 0u; k < PARTS; k++) { sum += f32(sums[k * 512u * TILES + at]); }
        y[(wg.y * TILES * 16u + t) * p.y_stride + p.y_offset + wg.x * 32u + row] = sum;
    }
}

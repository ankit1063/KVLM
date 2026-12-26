// Quantisation helper for kernels with 256 invocations that each own 8 consecutive values.
// Needs `xq` and `xs` bindings. Call from uniform control flow.

var<workgroup> q_max: array<f32, 256>;

fn quantize8(li: u32, base_block: u32, a: vec4<f32>, b: vec4<f32>) { quantize_some(li, base_block, a, b, 64u); }

// The same, but only the first `blocks` of the 64 blocks are written.
fn quantize_some(li: u32, base_block: u32, a: vec4<f32>, b: vec4<f32>, blocks: u32) {
    let m = max(abs(a), abs(b));
    q_max[li] = max(max(m.x, m.y), max(m.z, m.w));
    workgroupBarrier();
    let o = li & 252u;
    let peak = max(max(q_max[o], q_max[o + 1u]), max(q_max[o + 2u], q_max[o + 3u]));
    let inv = select(0.0, 127.0 / peak, peak > 0.0);
    let qa = vec4<i32>(round(a * inv));
    let qb = vec4<i32>(round(b * inv));
    let block = base_block + (li >> 2u);
    if ((li >> 2u) >= blocks) { return; }
    // Word stores, not vec4 component stores: neighbours write the same 16 bytes.
    xq[base_block * 8u + li * 2u] = pack4xI8(qa);
    xq[base_block * 8u + li * 2u + 1u] = pack4xI8(qb);
    if ((li & 3u) == 0u) { xs[block] = peak / 127.0; }
}

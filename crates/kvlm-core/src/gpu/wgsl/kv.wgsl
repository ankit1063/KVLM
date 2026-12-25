// KV cache element formats. One entry is the 128 values of one head at one position.
//   KV_BITS 16: 64 words of f16 pairs
//   KV_BITS 8:  32 words of i8,     then 2 words with four f16 scales (one per 32 values)
//   KV_BITS 4:  16 words of nibbles, then 2 words with four f16 scales
const KV_WORDS: u32 = select(select(18u, 34u, KV_BITS == 8u), 64u, KV_BITS == 16u);

// 4-bit entries are rotated by a Walsh-Hadamard transform before quantisation (the idea of
// QuaRot, arXiv 2404.00456). It spreads outliers over all 128 values, so 15 levels lose less.
// The transform is orthogonal and its own inverse: scores do not change when queries and keys
// are both rotated, and rotating the attention output once undoes it for the values.
var<workgroup> tmp: array<f32, 128>;

fn rotate(li: u32) {
//#if KV_BITS == 4
    for (var s = 0u; s < 7u; s++) {
        let i = ((li >> s) << (s + 1u)) | (li & ((1u << s) - 1u));
        let j = i + (1u << s);
        let a = tmp[i];
        let b = tmp[j];
        tmp[i] = (a + b) * 0.7071067811865476;
        tmp[j] = (a - b) * 0.7071067811865476;
        workgroupBarrier();
    }
//#endif
}

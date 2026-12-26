// KV cache element formats. One entry is the HD values of one head at one position. Keys have
// K_BITS and values V_BITS bits. HD is a multiple of 32, mostly 128, which gives:
//   16 bits: 64 words of f16 pairs
//   8 bits:  32 words of i8,     then 2 words with four f16 scales (one per 32 values)
//   4 bits:  16 words of nibbles, then 2 words with four f16 scales
// Keys never have fewer bits than values: they need them more.
const QUADS: u32 = HD / 4u;
const BLOCKS32: u32 = HD / 32u;
const K_CODES: u32 = HD * K_BITS / 32u;
const V_CODES: u32 = HD * V_BITS / 32u;
const K_WORDS: u32 = K_CODES + select((BLOCKS32 + 1u) / 2u, 0u, K_BITS == 16u);
const V_WORDS: u32 = V_CODES + select((BLOCKS32 + 1u) / 2u, 0u, V_BITS == 16u);

// 4-bit entries are rotated by a Walsh-Hadamard transform before quantisation (the idea of
// QuaRot, arXiv 2404.00456). It spreads outliers over all 128 values, so 15 levels lose less.
// STAGES is 7 for 128 values. Heads whose size is no power of two are rotated in pieces.
// The transform is orthogonal and its own inverse: scores do not change when queries and keys
// are both rotated, and rotating the attention output once undoes it for the values.
var<workgroup> tmp: array<f32, HD>;

fn rotate(li: u32) {
//#if V_BITS == 4
    for (var s = 0u; s < STAGES; s++) {
        if (li < HD / 2u) {
            let i = ((li >> s) << (s + 1u)) | (li & ((1u << s) - 1u));
            let j = i + (1u << s);
            let a = tmp[i];
            let b = tmp[j];
            tmp[i] = (a + b) * 0.7071067811865476;
            tmp[j] = (a - b) * 0.7071067811865476;
        }
        workgroupBarrier();
    }
//#endif
}

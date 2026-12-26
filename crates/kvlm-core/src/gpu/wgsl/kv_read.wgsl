// Reading cache entries. Needs the bindings `kc` (keys) and `vc` (values).
//#if COMBINE == 0
//#if QUERIES == 0

// Four elements of a key before scaling, and the scale of block `b`.
fn key4(entry: u32, i: u32) -> vec4<f32> {
//#if KV_BITS == 16
    return vec4<f32>(unpack2x16float(kc[entry + i * 2u]), unpack2x16float(kc[entry + i * 2u + 1u]));
//#endif
//#if KV_BITS == 8
    return vec4<f32>(unpack4xI8(kc[entry + i]));
//#endif
//#if KV_BITS == 4
    return nibbles(kc[entry + (i >> 1u)] >> ((i & 1u) * 16u));
//#endif
}

fn key_scale(entry: u32, b: u32) -> f32 {
//#if KV_BITS == 16
    return 1.0;
//#else
    return unpack2x16float(kc[entry + CODE_WORDS + (b >> 1u)])[b & 1u];
//#endif
}

// The four values from 4i.
fn value4(entry: u32, i: u32) -> vec4<f32> {
//#if KV_BITS == 16
    return vec4<f32>(unpack2x16float(vc[entry + i * 2u]), unpack2x16float(vc[entry + i * 2u + 1u]));
//#endif
//#if KV_BITS == 8
    return vec4<f32>(unpack4xI8(vc[entry + i])) * unpack2x16float(vc[entry + CODE_WORDS + (i >> 4u)])[(i >> 3u) & 1u];
//#endif
//#if KV_BITS == 4
    return nibbles(vc[entry + (i >> 1u)] >> ((i & 1u) * 16u)) * unpack2x16float(vc[entry + CODE_WORDS + (i >> 4u)])[(i >> 3u) & 1u];
//#endif
}

fn nibbles(w: u32) -> vec4<f32> {
    return vec4<f32>(vec4<i32>(vec4<u32>(w << 28u, w << 24u, w << 20u, w << 16u)) >> vec4<u32>(28u));
}

//#endif
//#endif

// DSpine's bridge: after each layer of the drafter, every place of the block hears from the one
// before it.
//   code    = 32 * u / |u|,  u = read * normalised(h)                     STAGE 0, 1024 values
//   message = sigmoid(own[t] + gate[t-1] + bias) * value[t-1]             STAGE 1,  512 values
//   h      += rms(h) * (write * message), then the next pre-norm          STAGE 2
// The matrix products `read`, the one that makes own, gate and value out of a code, and `write` run
// in between. The anchor's gate and value come from a table, as its token is known. It gets no
// message itself. The design is Tencent's (Apache-2.0), see README.md.

struct Params { width: u32, y_stride: u32, x_stride: u32, pad0: u32 }

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> xq: array<u32>;
@group(0) @binding(3) var<storage, read_write> xs: array<f32>;
//#if STAGE == 1
@group(0) @binding(4) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> tokens: array<u32>; // 1024 bytes and 32 scales per token
@group(0) @binding(6) var<storage, read_write> st: State;
//#endif
//#if STAGE == 2
@group(0) @binding(4) var<storage, read_write> h: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> pre: array<vec4<f32>>;
//#endif
//#if KEEP
@group(0) @binding(7) var<storage, read_write> kept: array<vec4<f32>>; // for chain.wgsl
//#endif

var<workgroup> sums: array<f32, 256>;

fn total(li: u32, v: f32) -> f32 {
    sums[li] = v;
    workgroupBarrier();
    var s = 0.0;
    for (var i = 0u; i < 256u; i++) { s += sums[i]; }
    workgroupBarrier();
    return s;
}

//#if STAGE == 1
fn entry(i: u32) -> vec4<f32> {
    let row = st.tokens[0] * 272u;
    return vec4<f32>(unpack4xI8(tokens[row + i])) * unpack2x16float(tokens[row + 256u + (i >> 4u)])[(i >> 3u) & 1u];
}

fn message(t: u32, i: u32) -> vec4<f32> {
    if (t == 0u) { return vec4<f32>(0.0); }
    let own = y[t * (p.y_stride / 4u) + i];
    var gate: vec4<f32>;
    var value: vec4<f32>;
    if (t == 1u) {
        gate = entry(i);
        value = entry(128u + i);
    } else {
        let before = (t - 1u) * (p.y_stride / 4u);
        gate = y[before + 128u + i];
        value = y[before + 256u + i];
    }
    let m = value / (1.0 + exp(-(own + gate + bias[i])));
//#if KEEP
    kept[t * 257u + i] = own;
    kept[t * 257u + 128u + i] = m;
//#endif
    return m;
}
//#endif

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
//#if STAGE == 0
    var a = vec4<f32>(0.0);
    var b = a;
    if (li < 128u) {
        a = y[t * (p.y_stride / 4u) + li * 2u];
        b = y[t * (p.y_stride / 4u) + li * 2u + 1u];
    }
    let r = 32.0 / (sqrt(total(li, dot(a, a) + dot(b, b))) + 1e-6);
    quantize8(li, t * p.x_stride, a * r, b * r);
//#endif
//#if STAGE == 1
    var a = vec4<f32>(0.0);
    var b = a;
    if (li < 64u) {
        a = message(t, li * 2u);
        b = message(t, li * 2u + 1u);
    }
    quantize8(li, t * p.x_stride, a, b);
//#endif
//#if STAGE == 2
    // Each lane owns eight values of every 2048. Past the end of the width they stay zero.
    let row = t * (p.width / 4u);
    let y_row = t * (p.y_stride / 4u);
    var a: array<vec4<f32>, CHUNKS>;
    var b: array<vec4<f32>, CHUNKS>;
    var sum = 0.0;
    for (var c = 0u; c < CHUNKS; c++) {
        let i = c * 512u + li * 2u;
        if (i * 4u < p.width) {
            a[c] = h[row + i];
            b[c] = h[row + i + 1u];
            sum += dot(a[c], a[c]) + dot(b[c], b[c]);
        }
    }
    let rms = sqrt(total(li, sum) / f32(p.width));
    sum = 0.0;
    for (var c = 0u; c < CHUNKS; c++) {
        let i = c * 512u + li * 2u;
        if (i * 4u < p.width) {
            if (t > 0u) {
                a[c] += rms * y[y_row + i];
                b[c] += rms * y[y_row + i + 1u];
            }
            h[row + i] = a[c];
            h[row + i + 1u] = b[c];
            sum += dot(a[c], a[c]) + dot(b[c], b[c]);
        }
    }
    let r = inverseSqrt(total(li, sum) / f32(p.width) + EPS);
//#if KEEP
    if (li == 0u) { kept[t * 257u + 256u] = vec4<f32>(r * rms, 0.0, 0.0, 0.0); }
//#endif
    for (var c = 0u; c < CHUNKS; c++) {
        let i = c * 512u + li * 2u;
        if (i * 4u < p.width) {
            a[c] *= r * pre[i];
            b[c] *= r * pre[i + 1u];
        }
        quantize8(li, t * p.x_stride + c * 64u, a[c], b[c]);
    }
//#endif
}

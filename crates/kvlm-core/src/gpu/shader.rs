//! WGSL sources and a tiny `//#if` preprocessor for kernel variants.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    MatMul,
    /// Matrix products on the GPU's matrix units, and the step that prepares their input.
    MatMulUnits,
    Tiles,
    /// The same in 8-bit integers, where every lane loads its own elements. See wide.rs.
    MatMulLanes,
    Retile,
    Embed,
    Norm,
    /// What a looped model has in place of the norms inside its loop.
    LoopRead,
    Capture,
    SwiGlu,
    Conv,
    Heads,
    Attention,
    /// Attention for long batches on the matrix units, and its preparation.
    AttentionTiles,
    AttentionUnits,
    /// The same in one pass, on matrices shared by a workgroup. See wide.rs.
    AttentionWide,
    Accept,
    DynConv,
    TopK,
    Select,
    /// What DSpine has in place of the last two.
    Bridge,
    Chain,
    Walk,
    Copy,
}

/// Assemble a kernel: constants, shared declarations, then the body with `//#if` resolved.
pub fn source(kernel: Kernel, defs: &[(&str, u32)]) -> String {
    // Directives have to come before everything else.
    let mut out = String::from(match kernel {
        Kernel::MatMulUnits | Kernel::AttentionUnits => "enable f16;\nenable wgpu_cooperative_matrix;\n",
        Kernel::Tiles | Kernel::AttentionTiles | Kernel::AttentionWide => "enable f16;\n",
        _ => "",
    });
    for (k, v) in defs {
        // Names ending in _F hold f32 bits; the suffix is dropped in WGSL.
        match k.strip_suffix("_F") {
            Some(name) => out += &format!("const {name}: f32 = {:?};\n", f32::from_bits(*v)),
            None => out += &format!("const {k}: u32 = {v}u;\n"),
        }
    }
    const QUANT: &str = include_str!("wgsl/quant.wgsl");
    const WEIGHTS: &str = include_str!("wgsl/weights.wgsl");
    const KV: &str = include_str!("wgsl/kv.wgsl");
    const KV_READ: &str = include_str!("wgsl/kv_read.wgsl");
    let parts: &[&str] = match kernel {
        Kernel::MatMul => &[WEIGHTS, include_str!("wgsl/matmul.wgsl")],
        Kernel::MatMulUnits => &[WEIGHTS, include_str!("wgsl/matmul_units.wgsl")],
        Kernel::Tiles => &[include_str!("wgsl/tiles.wgsl")],
        Kernel::MatMulLanes => &[WEIGHTS, include_str!("wgsl/matmul_lanes.wgsl")],
        Kernel::Retile => &[include_str!("wgsl/retile.wgsl")],
        Kernel::Embed => &[WEIGHTS, include_str!("wgsl/embed.wgsl")],
        Kernel::Norm => &[QUANT, include_str!("wgsl/norm.wgsl")],
        Kernel::LoopRead => &[QUANT, include_str!("wgsl/loopread.wgsl")],
        Kernel::Capture => &[QUANT, include_str!("wgsl/capture.wgsl")],
        Kernel::SwiGlu => &[QUANT, include_str!("wgsl/swiglu.wgsl")],
        Kernel::Conv => &[QUANT, include_str!("wgsl/conv.wgsl")],
        Kernel::Heads => &[KV, include_str!("wgsl/heads.wgsl")],
        Kernel::Attention => &[KV, KV_READ, include_str!("wgsl/attention.wgsl")],
        Kernel::AttentionTiles => &[KV, KV_READ, include_str!("wgsl/attention_tiles.wgsl")],
        Kernel::AttentionUnits => &[include_str!("wgsl/attention_units.wgsl")],
        Kernel::AttentionWide => &[include_str!("wgsl/attention_wide.wgsl")],
        Kernel::Accept => &[include_str!("wgsl/accept.wgsl")],
        Kernel::DynConv => &[QUANT, include_str!("wgsl/dynconv.wgsl")],
        Kernel::TopK => &[include_str!("wgsl/topk.wgsl")],
        Kernel::Select => &[include_str!("wgsl/select.wgsl")],
        Kernel::Bridge => &[QUANT, include_str!("wgsl/bridge.wgsl")],
        Kernel::Chain => &[include_str!("wgsl/chain.wgsl")],
        Kernel::Walk => &[include_str!("wgsl/walk.wgsl")],
        Kernel::Copy => &[include_str!("wgsl/copy.wgsl")],
    };
    for part in std::iter::once(&include_str!("wgsl/common.wgsl")).chain(parts) {
        preprocess(&unroll(part, defs), defs, &mut out);
    }
    out
}

/// Repeat the lines between `//#for i N` and `//#next i` N times, with `$i` replaced by 0, 1, ...
/// N is a product of numbers and constants. Drivers keep an array in slow memory if they do not
/// unroll every loop that indexes it, and whether they do is hard to predict.
fn unroll(src: &str, defs: &[(&str, u32)]) -> String {
    let mut out = String::new();
    let mut lines = src.lines();
    while let Some(line) = lines.next() {
        let Some((name, count)) = line.trim_start().strip_prefix("//#for ").and_then(|l| l.split_once(' ')) else {
            out += line;
            out.push('\n');
            continue;
        };
        let value = |f: &str| f.parse().ok().or_else(|| defs.iter().find(|d| d.0 == f).map(|d| d.1));
        let count: u32 = count.split('*').map(|f| value(f.trim()).expect("a number or a constant")).product();
        let end = format!("//#next {name}");
        let body: Vec<&str> = lines.by_ref().take_while(|l| l.trim_start() != end).collect();
        for i in 0..count {
            out += &unroll(&body.join("\n").replace(&format!("${name}"), &i.to_string()), defs);
        }
    }
    out
}

fn preprocess(src: &str, defs: &[(&str, u32)], out: &mut String) {
    let lookup = |name: &str| defs.iter().find(|(k, _)| *k == name).map_or(0, |d| d.1);
    let mut stack: Vec<bool> = Vec::new();
    for line in src.lines() {
        if let Some(cond) = line.strip_prefix("//#if ") {
            let on = match cond.split_whitespace().collect::<Vec<_>>()[..] {
                [name] => lookup(name) != 0,
                [name, "==", v] => lookup(name) == v.parse::<u32>().unwrap(),
                [name, "!=", v] => lookup(name) != v.parse::<u32>().unwrap(),
                [name, ">", v] => lookup(name) > v.parse().unwrap(),
                _ => panic!("bad kernel condition: {cond}"),
            };
            stack.push(on);
        } else if line == "//#else" {
            let top = stack.last_mut().expect("#else without #if");
            *top = !*top;
        } else if line == "//#endif" {
            stack.pop().expect("#endif without #if");
        } else if stack.iter().all(|&s| s) {
            out.push_str(line);
            out.push('\n');
        }
    }
    assert!(stack.is_empty(), "unterminated #if");
}

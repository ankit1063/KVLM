//! Loads and runs the networks. Follows `run.py` and `runner/looped.py` of LoopedWSP:
//!
//! ```text
//! h = sum of one embedding per token field
//! repeat R times, for each layer of the block:
//!     h += concat(softmax(q k^T / sqrt(dk) + mask) v) Wo
//!     h += relu(h W1 + b1) W2 + b2
//! next token = argmax(h Wout + bout)
//! ```
//!
//! Everything is f64 on the CPU: scores reach 1e13, which f32 cannot hold exactly.
//! Four shortcuts keep the answer and save most of the time:
//!
//! * weights are sparse, and zero activations are skipped;
//! * without a mask the block is a fixed function, so the loop ends once the state stops changing;
//! * a head whose query weights are all zero is a plain average, kept as a running sum;
//! * a maze cell only looks at its 5x5 surroundings, because every other score is at least 400
//!   lower (the argument is in LoopedWSP's `run_grid.py`).

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde_json::Value;
use std::io::{Cursor, Read};

macro_rules! networks {
    ($($name:literal),*) => {
        /// Every bundled network.
        pub const NAMES: &[&str] = &[$($name),*];
        fn files(name: &str) -> Option<(&'static str, &'static [u8])> {
            match name {
                $($name => Some((
                    include_str!(concat!("networks/", $name, ".json")),
                    include_bytes!(concat!("networks/", $name, ".npz")),
                )),)*
                _ => None,
            }
        }
    };
}
networks!(
    "maze", "sudoku", "hanoi", "checker", "graph", "chains", "parity", "boolean_expressions", "dyck_languages",
    "web_of_lies", "shuffled_objects"
);

/// What one network wrote, in the format of LoopedWSP's own runner.
pub struct Run {
    pub answer: String,
    /// Loops of the block, over all generated tokens.
    pub loops: usize,
    /// Weights that are not zero.
    pub weights: usize,
}

/// Run a network on its own input format. `go_on` is asked between loops; `false` cancels.
pub fn run(name: &str, input: &str, go_on: &dyn Fn() -> bool) -> Result<Run> {
    let net = Net::load(name)?;
    let tokens = net.encode(name, input)?;
    let side = (name == "maze").then(|| tokens.len().isqrt());
    let mut loops = 0;
    let ids = net.generate(tokens, side, &mut loops, go_on)?;
    Ok(Run { answer: net.decode(name, &ids), loops, weights: net.weights })
}

// ---- weights ---------------------------------------------------------------------------------

/// A matrix as its nonzero entries, row by row.
struct Sparse {
    cols: usize,
    starts: Vec<usize>,
    entries: Vec<(u32, f64)>,
}

impl Sparse {
    /// `out += x W`
    fn add(&self, x: &[f64], out: &mut [f64]) {
        for (r, &a) in x.iter().enumerate().filter(|(_, a)| **a != 0.0) {
            for &(c, w) in &self.entries[self.starts[r]..self.starts[r + 1]] {
                out[c as usize] += a * w;
            }
        }
    }
    fn row(&self, r: usize) -> &[(u32, f64)] {
        &self.entries[self.starts[r]..self.starts[r + 1]]
    }
    fn rows(&self) -> usize {
        self.starts.len() - 1
    }
}

struct Head {
    dk: usize,
    dv: usize,
    /// First column in Wq and Wk, and in Wv.
    k0: usize,
    v0: usize,
    /// All scores are zero, so the head averages what it sees.
    uniform: bool,
}

struct Attention {
    heads: Vec<Head>,
    q: Sparse,
    k: Sparse,
    v: Sparse,
    o: Sparse,
}

struct Layer {
    attention: Option<Attention>,
    w1: Sparse,
    b1: Vec<f64>,
    w2: Sparse,
    b2: Vec<f64>,
}

struct Net {
    cfg: Value,
    d: usize,
    emb: Vec<Sparse>,
    layers: Vec<Layer>,
    out: Sparse,
    out_b: Vec<f64>,
    weights: usize,
}

/// Keys and values of earlier tokens for one layer in one loop.
#[derive(Default, Clone)]
struct Cache {
    n: usize,
    k: Vec<f64>,
    v: Vec<f64>,
    /// Running sum of the values, for uniform heads.
    sum: Vec<f64>,
}

type Zip = zip::ZipArchive<Cursor<&'static [u8]>>;

/// One `.npy` file of the archive as f64 values and its shape.
fn array(z: &mut Zip, name: &str) -> Result<Option<(Vec<usize>, Vec<f64>)>> {
    let Ok(mut f) = z.by_name(&format!("{name}.npy")) else { return Ok(None) };
    let mut b = vec![];
    f.read_to_end(&mut b)?;
    ensure!(b.starts_with(b"\x93NUMPY\x01"), "{name}: unsupported array format");
    let end = 10 + u16::from_le_bytes([b[8], b[9]]) as usize;
    let header = std::str::from_utf8(&b[10..end])?;
    ensure!(!header.contains("'fortran_order': True"), "{name}: unsupported array order");
    let part = |a: &str, b: &str| header.split_once(a).and_then(|(_, r)| r.split_once(b)).map(|(v, _)| v);
    let shape = part("'shape': (", ")").context("array without a shape")?;
    let shape = shape.split(',').filter(|s| !s.trim().is_empty()).map(|s| Ok(s.trim().parse()?)).collect::<Result<_>>()?;
    let data = &b[end..];
    let values = match part("'descr': '", "'").context("array without a type")? {
        "<f8" => data.as_chunks().0.iter().map(|c| f64::from_le_bytes(*c)).collect(),
        "<i8" => data.as_chunks().0.iter().map(|c| i64::from_le_bytes(*c) as f64).collect(),
        "<u4" => data.as_chunks().0.iter().map(|c| u32::from_le_bytes(*c) as f64).collect(),
        t => bail!("{name}: unsupported element type {t}"),
    };
    Ok(Some((shape, values)))
}

/// A tensor, stored either whole or as flat indices and values.
fn tensor(z: &mut Zip, name: &str) -> Result<(Vec<usize>, Vec<(usize, f64)>)> {
    let (shape, mut entries): (Vec<usize>, Vec<(usize, f64)>) = if let Some((shape, v)) = array(z, name)? {
        (shape, v.into_iter().enumerate().collect())
    } else {
        let mut get = |part: &str| Ok::<_, anyhow::Error>(array(z, &format!("{name}.{part}"))?.with_context(|| format!("no {name}.{part}"))?.1);
        let shape = get("shape")?.into_iter().map(|v| v as usize).collect();
        (shape, get("idx")?.into_iter().map(|i| i as usize).zip(get("val")?).collect())
    };
    entries.retain(|e| e.1 != 0.0);
    entries.sort_by_key(|e| e.0);
    Ok((shape, entries))
}

fn int(v: &Value) -> usize {
    v.as_i64().unwrap_or(0).max(0) as usize
}

impl Net {
    fn load(name: &str) -> Result<Self> {
        let (json, npz) = files(name).with_context(|| format!("no network called {name}"))?;
        let cfg: Value = serde_json::from_str(json)?;
        let mut z = zip::ZipArchive::new(Cursor::new(npz))?;
        let mut weights = 0;
        let mut matrix = |name: String| -> Result<Sparse> {
            let (shape, e) = tensor(&mut z, &name)?;
            ensure!(shape.len() == 2, "{name} is not a matrix");
            weights += e.len();
            let mut starts = vec![0; shape[0] + 1];
            e.iter().for_each(|(i, _)| starts[i / shape[1] + 1] += 1);
            (0..shape[0]).for_each(|r| starts[r + 1] += starts[r]);
            Ok(Sparse { cols: shape[1], starts, entries: e.iter().map(|(i, v)| ((i % shape[1]) as u32, *v)).collect() })
        };
        let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
        // The Sudoku network numbers its embeddings; the others name them.
        let numbered = cfg["alphabet"].is_array();
        let mut emb = vec![];
        for (i, f) in list(&cfg["fields"]).iter().enumerate() {
            emb.push(matrix(if numbered { format!("emb.{i}") } else { format!("emb.{}", f.as_str().unwrap_or_default()) })?);
        }
        let mut layers = vec![];
        for (l, spec) in list(&cfg["layers"]).iter().enumerate() {
            let (mut heads, mut k0, mut v0) = (vec![], 0, 0);
            for h in list(if numbered { &spec["heads"] } else { spec }) {
                let (dk, dv) = if numbered { (int(&h["dk"]), int(&h["dv"])) } else { (int(&h[0]), int(&h[1])) };
                heads.push(Head { dk, dv, k0, v0, uniform: false });
                (k0, v0) = (k0 + dk, v0 + dv);
            }
            let mut m = |n: &str| matrix(format!("L{l}.{n}"));
            let attention = if heads.is_empty() {
                None
            } else {
                let q = m("Wq")?;
                for h in &mut heads {
                    h.uniform = !q.entries.iter().any(|e| (h.k0..h.k0 + h.dk).contains(&(e.0 as usize)));
                }
                Some(Attention { heads, q, k: m("Wk")?, v: m("Wv")?, o: m("Wo")? })
            };
            layers.push(Layer { attention, w1: m("W1")?, b1: vec![], w2: m("W2")?, b2: vec![] });
        }
        let out = matrix("out.W".into())?;
        let mut vector = |name: String| -> Result<Vec<f64>> {
            let (shape, e) = tensor(&mut z, &name)?;
            weights += e.len();
            let mut v = vec![0.0; shape[0]];
            e.iter().for_each(|(i, x)| v[*i] = *x);
            Ok(v)
        };
        for (l, layer) in layers.iter_mut().enumerate() {
            (layer.b1, layer.b2) = (vector(format!("L{l}.b1"))?, vector(format!("L{l}.b2"))?);
        }
        let out_b = vector("out.b".into())?;
        Ok(Self { d: int(&cfg["d_model"]), emb, layers, out, out_b, weights, cfg })
    }

    // ---- the loop ----------------------------------------------------------------------------

    fn embed(&self, tokens: &[Vec<usize>], first: usize) -> Result<Vec<f64>> {
        let mut h = vec![0.0; tokens.len() * self.d];
        for (i, (t, h)) in tokens.iter().zip(h.chunks_mut(self.d)).enumerate() {
            let position = self.cfg["position_field"].as_bool().unwrap_or(false).then_some(first + i);
            for (table, id) in self.emb.iter().zip(t.iter().copied().chain(position)) {
                ensure!(id < table.rows(), "the input is outside what this network can read");
                table.row(id).iter().for_each(|&(c, v)| h[c as usize] += v);
            }
        }
        Ok(h)
    }

    /// One layer on the new rows `h`. Rows see everything cached plus the new rows, or, with a
    /// causal mask, only the new rows up to themselves.
    fn layer(&self, l: &Layer, h: &mut [f64], cache: Option<&mut Cache>, causal: bool, side: Option<usize>) {
        let d = self.d;
        if let Some(a) = &l.attention {
            let project = |w: &Sparse| {
                let mut out = vec![0.0; h.len() / d * w.cols];
                out.par_chunks_mut(w.cols).with_min_len(256).zip(h.par_chunks(d)).for_each(|(o, x)| w.add(x, o));
                out
            };
            let mut fresh = Cache::default();
            let c = cache.unwrap_or(&mut fresh);
            let (dk, dv) = (a.k.cols, a.v.cols);
            let old = c.n;
            let q = project(&a.q);
            let v = project(&a.v);
            // Averages of what each row sees, for the uniform heads.
            c.sum.resize(dv, 0.0);
            let mut sums = vec![];
            if a.heads.iter().any(|h| h.uniform) {
                for row in v.chunks(dv) {
                    c.sum.iter_mut().zip(row).for_each(|(s, x)| *s += x);
                    if causal {
                        sums.extend_from_slice(&c.sum);
                    }
                }
            }
            if !a.heads.iter().all(|h| h.uniform) {
                c.k.extend(project(&a.k));
                c.v.extend(v);
            }
            c.n += h.len() / d;
            let c = &*c;
            h.par_chunks_mut(d).with_min_len(16).enumerate().for_each(|(i, h)| {
                let end = if causal { old + i + 1 } else { c.n };
                let mut out = vec![0.0; dv];
                let mut seen: Vec<(usize, f64)> = vec![];
                for hd in &a.heads {
                    let o = &mut out[hd.v0..hd.v0 + hd.dv];
                    if hd.uniform {
                        let s = if causal { &sums[i * dv..][..dv] } else { &c.sum[..] };
                        o.iter_mut().zip(&s[hd.v0..]).for_each(|(o, s)| *o = s / end as f64);
                        continue;
                    }
                    let q = &q[i * dk + hd.k0..][..hd.dk];
                    let scale = (hd.dk as f64).sqrt();
                    let score = |j: usize| {
                        let k = &c.k[j * dk + hd.k0..][..hd.dk];
                        (j, q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / scale)
                    };
                    seen.clear();
                    match side {
                        Some(n) => {
                            let near = |x: usize| x.saturating_sub(2)..(x + 3).min(n);
                            near(i / n).for_each(|r| seen.extend(near(i % n).map(|x| score(r * n + x))));
                        }
                        None => seen.extend((0..end).map(score)),
                    }
                    let top = seen.iter().fold(f64::NEG_INFINITY, |m, s| m.max(s.1));
                    let mut total = 0.0;
                    // Below -746 the exponential is exactly zero.
                    for &(j, s) in seen.iter().filter(|s| s.1 - top > -746.0) {
                        let e = (s - top).exp();
                        total += e;
                        o.iter_mut().zip(&c.v[j * dv + hd.v0..]).for_each(|(o, v)| *o += e * v);
                    }
                    o.iter_mut().for_each(|o| *o /= total);
                }
                a.o.add(&out, h);
            });
        }
        h.par_chunks_mut(d).with_min_len(16).for_each(|h| {
            let mut hidden = l.b1.clone();
            l.w1.add(h, &mut hidden);
            hidden.iter_mut().for_each(|x| *x = x.max(0.0));
            l.w2.add(&hidden, h);
            h.iter_mut().zip(&l.b2).for_each(|(h, b)| *h += b);
        });
    }

    fn argmax(&self, h: &[f64]) -> usize {
        let mut y = self.out_b.clone();
        self.out.add(h, &mut y);
        // The first of equal values, as numpy does.
        (1..y.len()).fold(0, |best, i| if y[i] > y[best] { i } else { best })
    }

    /// How often the block runs, from the network's own rule.
    fn loops(&self, input: usize, call: usize) -> usize {
        let r = &self.cfg["loops"];
        let n = if r["n"] == "call" { call } else { input };
        let log = n.max(2).next_power_of_two().ilog2() as i64;
        let of = |k: &str| r[k].as_i64().unwrap_or(0);
        (of("const") + of("lin") * n.div_ceil(of("div").max(1) as usize) as i64 + of("log2") * log).max(0) as usize
    }

    fn generate(
        &self,
        mut tokens: Vec<Vec<usize>>,
        side: Option<usize>,
        count: &mut usize,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Vec<usize>> {
        let c = &self.cfg;
        let input = tokens.len();
        let longest = c["max_tokens"].as_u64().map_or(1024, |v| v as usize);
        ensure!(input > 0 && input <= longest, "the puzzle is too large for this network");
        let every = c["readout"] == "all" || c["alphabet"].is_array();
        let causal = c["mask"] == "causal";
        let most = c["max_new"].as_u64().map_or(usize::MAX, |v| v as usize);
        let cached = !every && most != 1 && (causal || c["mask"] == "prefix");
        let mut caches = vec![vec![Cache::default(); self.layers.len()]; if cached { self.loops(input, input) } else { 0 }];

        let mut forward = |tokens: &[Vec<usize>], first: usize| -> Result<Vec<f64>> {
            let mut h = self.embed(tokens, first)?;
            for r in 0..self.loops(input, tokens.len()) {
                ensure!(go_on(), "cancelled");
                *count += 1;
                if cached {
                    self.layers.iter().zip(&mut caches[r]).for_each(|(l, k)| self.layer(l, &mut h, Some(k), causal, side));
                    continue;
                }
                let before = h.clone();
                self.layers.iter().for_each(|l| self.layer(l, &mut h, None, causal, side));
                if h == before {
                    break;
                }
            }
            Ok(h)
        };

        let mut h = forward(&tokens, 0)?;
        if every {
            return Ok(h.chunks(self.d).map(|h| self.argmax(h)).collect());
        }
        let mut ids = vec![];
        loop {
            let id = self.argmax(&h[h.len() - self.d..]);
            if c["end_id"].as_u64() == Some(id as u64) {
                break;
            }
            ids.push(id);
            if ids.len() == most || tokens.len() >= longest {
                break;
            }
            let o = &c["out_token"];
            let mut t: Vec<usize> = o["template"].as_array().context("no output token")?.iter().map(int).collect();
            t[int(&o["slot"])] = id;
            tokens.push(t);
            h = if cached { forward(&tokens[tokens.len() - 1..], tokens.len() - 1)? } else { forward(&tokens, 0)? };
        }
        Ok(ids)
    }

    // ---- text in and out ---------------------------------------------------------------------

    fn encode(&self, name: &str, text: &str) -> Result<Vec<Vec<usize>>> {
        let io = &self.cfg["io"];
        let words = |key: &str| io[key].as_array().cloned().unwrap_or_default();
        let number = |s: &str| s.trim().parse::<usize>().with_context(|| format!("`{s}` is not a number"));
        Ok(match name {
            "sudoku" => text.bytes().enumerate().map(|(i, b)| vec![b as usize, i.min(1023)]).collect(),
            "hanoi" | "checker" => {
                let n = number(text)?;
                ensure!(n > 0, "the size must be at least 1");
                let state = |tag: &str, s: &str| s.chars().enumerate().map(|(i, c)| format!("{tag}({i},{c})")).collect::<Vec<_>>();
                let mut w = vec![format!("N={n}")];
                if name == "hanoi" {
                    w.extend((1..=n).rev().map(|d| format!("INIT({d},0)")));
                    w.extend((1..=n).rev().map(|d| format!("GOAL({d},2)")));
                } else {
                    let (r, b) = ("R".repeat(n), "B".repeat(n));
                    w.extend(state("INIT", &format!("{r}_{b}")));
                    w.extend(state("GOAL", &format!("{b}_{r}")));
                }
                w.push("SEP".into());
                let vocab = words("vocab");
                let id = |w: &String| vocab.iter().position(|v| v.as_str() == Some(w)).map(|i| vec![i]);
                w.iter().map(id).collect::<Option<_>>().context("the puzzle is too large for this network")?
            }
            "maze" => {
                let rows: Vec<&str> = text.split('\n').collect();
                let set = io["charset"].as_str().unwrap_or_default();
                let mut t = vec![];
                for (r, row) in rows.iter().enumerate() {
                    ensure!(row.chars().count() <= rows.len(), "the maze must be square");
                    for (c, ch) in row.chars().chain(std::iter::repeat(' ')).take(rows.len()).enumerate() {
                        t.push(vec![r, c, set.find(ch).with_context(|| format!("`{ch}` is not part of a maze"))?]);
                    }
                }
                t
            }
            "parity" => {
                ensure!(text.bytes().all(|b| matches!(b, b'0' | b'1')), "only 0 and 1 are allowed");
                std::iter::once(vec![int(&io["bos"])]).chain(text.bytes().map(|b| vec![(b - b'0') as usize])).collect()
            }
            "chains" => {
                let var = |w: &str| number(w.strip_prefix('x').unwrap_or(w));
                let mut t = vec![];
                for part in text.split([';', '\n']).filter(|p| !p.trim().is_empty()) {
                    t.push(match part.split_whitespace().collect::<Vec<_>>()[..] {
                        ["?", x] => vec![int(&io["query"]), var(x)?, 0],
                        [x, "=", v] => vec![var(x)?, int(&io["lit"]), number(v)?],
                        [x, "=", y, op @ ("+" | "-"), v] => {
                            let v = number(v)?;
                            ensure!(v < 100, "numbers must be below 100");
                            vec![var(x)?, var(y)?, v + if op == "-" { 100 } else { 0 }]
                        }
                        _ => bail!("cannot read `{part}`"),
                    });
                }
                t
            }
            "graph" => {
                let (body, ask) = text.split_once('?').context("no question")?;
                let k = |s: &str| int(&io["kind"][s]);
                let (mut t, mut ids, mut listed) = (vec![], std::collections::BTreeSet::new(), vec![]);
                for w in body.split_whitespace() {
                    let (kind, u, v) = match w.split_once('>') {
                        Some((u, v)) => (k("edge"), number(u)?, number(v)?),
                        None => (k("node"), number(w)?, number(w)?),
                    };
                    ids.extend([u, v]);
                    if kind == k("node") {
                        listed.push(u);
                    }
                    t.push(vec![kind, u, v]);
                }
                let ends = ask.split_whitespace().map(number).collect::<Result<Vec<_>>>()?;
                ensure!(ends.len() == 2, "the question needs two nodes");
                ids.extend(&ends);
                let nodes = ids.into_iter().filter(|i| !listed.contains(i)).map(|i| vec![k("node"), i, i]);
                nodes.chain(t).chain([vec![k("query"), ends[0], ends[1]]]).collect()
            }
            "boolean_expressions" | "dyck_languages" => {
                let vocab = words("vocab");
                let id = |c: char| vocab.iter().position(|v| v.as_str().is_some_and(|v| v.chars().eq([c]))).unwrap_or(int(&io["unk"]));
                let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
                let ends = |k: &str| [vec![int(&io[k])]];
                ends("bos").into_iter().chain(text.chars().map(|c| vec![id(c)])).chain(ends("sep")).collect()
            }
            // Word pieces, each with its characters in a fixed number of slots.
            _ => {
                let size = int(&io["piece_len"]);
                let codes = io["codes"].as_str().unwrap_or_default();
                let code = |c: char| match c {
                    '\n' => int(&io["code_newline"]),
                    _ => codes.find(c).map_or(int(&io["code_other"]), |i| i + 1),
                };
                let token = |kind: &str, s: &[char]| {
                    let mut t = vec![int(&io["kind"][kind])];
                    t.extend(s.iter().map(|&c| code(c)));
                    t.resize(size + 2, 0);
                    t
                };
                let mut t = vec![token("bos", &[])];
                let chars: Vec<char> = text.chars().collect();
                for run in chars.chunk_by(|a, b| a.is_ascii_alphanumeric() && b.is_ascii_alphanumeric()) {
                    if run[0] == '\n' || !run[0].is_whitespace() {
                        t.extend(run.chunks(size).map(|p| token("piece", p)));
                    }
                }
                t.push(token("sep", &[]));
                t
            }
        })
    }

    fn decode(&self, name: &str, ids: &[usize]) -> String {
        let io = &self.cfg["io"];
        let list = [&self.cfg["alphabet"], &io["vocab"], &io["out_vocab"]].into_iter().find(|v| v.is_array());
        let word = |i: usize| list.and_then(|l| l[i].as_str()).unwrap_or_default();
        match name {
            "sudoku" => ids.iter().map(|&i| word(i)).collect(),
            "hanoi" | "checker" => format!("moves = [{}]", ids.iter().map(|&i| word(i)).collect::<Vec<_>>().join(", ")),
            "maze" => {
                let set: Vec<char> = io["charset"].as_str().unwrap_or_default().chars().collect();
                let rows = ids.chunks(ids.len().isqrt()).map(|r| r.iter().map(|&i| set[i]).collect::<String>());
                rows.collect::<Vec<_>>().join("\n")
            }
            "parity" | "chains" | "graph" => match ids.first() {
                Some(&i) if io["unreachable"].as_u64() == Some(i as u64) => "unreachable".into(),
                Some(i) => i.to_string(),
                None => String::new(),
            },
            _ => ids.iter().map(|&i| word(i)).filter(|w| w.chars().count() == 1).collect(),
        }
    }
}

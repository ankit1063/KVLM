//! The models on this computer: LFM3, GGUF files in KVLM's folder, and what Ollama has stored.
//!
//! Ollama keeps plain GGUF files under names made of their checksums, and a small manifest for
//! every model that says which is which. KVLM only reads them; Ollama does not have to run.

use crate::{
    chat::{ChatFormat, Thinks},
    config::ModelConfig,
    fetch,
    gguf::{Gguf, Value as Meta},
    gpu::CONTEXT_LIMIT,
    tokenizer::Tokenizer,
};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    /// How people ask for it, such as `qwen3:4b`.
    pub name: String,
    pub path: PathBuf,
    /// A DFlash 2 or DSpine drafter made for it.
    pub draft: Option<PathBuf>,
    pub bytes: u64,
    pub modified: SystemTime,
    /// The checksum, where it is known without reading the whole file.
    pub sha256: Option<String>,
}

pub const DEFAULT: &str = "lfm3:1.7b";

/// What a model file says about itself.
#[derive(Clone, Debug)]
pub struct Facts {
    pub arch: String,
    pub parameters: u64,
    /// Such as `Q4_K_M`.
    pub quant: String,
    pub context: usize,
    pub hidden: usize,
    pub format: Option<ChatFormat>,
    pub thinks: Thinks,
    pub license: String,
}

impl Facts {
    /// `1.7B`, or `270M` for small models.
    pub fn size(&self) -> String {
        let n = self.parameters as f64;
        if n >= 0.95e9 { format!("{:.1}B", n / 1e9) } else { format!("{:.0}M", n / 1e6) }
    }
}

impl Model {
    fn from_file(name: String, path: PathBuf) -> Option<Self> {
        let m = fs::metadata(&path).ok().filter(|m| m.is_file())?;
        let modified = m.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        Some(Self { name, path, draft: None, bytes: m.len(), modified, sha256: None })
    }

    /// Read the head of the file, not the weights. An error means that KVLM cannot run it.
    pub fn facts(&self) -> Result<Facts> {
        let g = Gguf::open(&self.path)?;
        let c = ModelConfig::from_gguf(&g)?;
        let tok = Tokenizer::from_gguf(&g)?;
        // The names llama.cpp gives to its mixtures of formats.
        let quant = match g.usize("general.file_type").unwrap_or(usize::MAX) {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            7 => "Q8_0",
            8 => "Q5_0",
            14 => "Q4_K_S",
            15 => "Q4_K_M",
            16 => "Q5_K_S",
            17 => "Q5_K_M",
            18 => "Q6_K",
            32 => "BF16",
            _ => "unknown",
        };
        Ok(Facts {
            arch: c.arch.clone(),
            parameters: g.tensors.values().map(|t| (t.cols * t.rows) as u64).sum(),
            quant: quant.into(),
            context: c.max_context.min(CONTEXT_LIMIT),
            hidden: c.hidden,
            format: tok.format,
            thinks: tok.thinks(),
            license: g.meta.get("general.license").and_then(Meta::as_str).unwrap_or_default().to_owned(),
        })
    }

    /// Whether `name` means this model. A missing tag means `latest`, as with Ollama.
    pub fn is(&self, name: &str) -> bool {
        let name = name.to_ascii_lowercase();
        let short = name.strip_suffix(":latest").unwrap_or(&name);
        let own = self.name.to_ascii_lowercase();
        own.strip_suffix(":latest").unwrap_or(&own) == short || own == DEFAULT && matches!(short, "lfm3" | "lfm3-1.7b")
    }
}

/// LFM3 1.7B, if it has been downloaded.
pub fn default_model() -> Option<Model> {
    let dir = fetch::models_dir();
    let mut m = Model::from_file(DEFAULT.into(), dir.join(fetch::TARGET.name)).filter(|m| m.bytes == fetch::TARGET.bytes)?;
    m.draft = fetch::DRAFT.present(&dir).then(|| dir.join(fetch::DRAFT.name));
    m.sha256 = Some(fetch::TARGET.sha256.into());
    Some(m)
}

/// What tells whether a drafter was made for a model.
struct Shape {
    drafts: bool,
    /// Of a drafter: those of its model, where the file says so. [`crate::convert`] adds them.
    arch: Option<String>,
    layers: Option<usize>,
    hidden: usize,
}

impl Shape {
    fn of(path: &Path) -> Option<Self> {
        let meta = Gguf::peek(path).ok()?;
        let text = |k: &str| meta.get(k).and_then(Meta::as_str).map(str::to_owned);
        let number = |k: &str| meta.get(k).and_then(Meta::as_usize);
        let own = text("general.architecture")?;
        let hidden = number(&format!("{own}.embedding_length"))?;
        let drafts = matches!(own.as_str(), "dflash" | "dspine");
        let (arch, layers) = if drafts {
            (text("kvlm.target.architecture"), number("kvlm.target.block_count"))
        } else {
            (Some(own.clone()), number(&format!("{own}.block_count")))
        };
        Some(Self { drafts, arch, layers, hidden })
    }

    /// Without a word about its model, a drafter belongs to the models in its own folder.
    fn fits(&self, model: &Shape, together: bool) -> bool {
        let named = self.arch.is_some() && self.arch == model.arch && self.layers == model.layers;
        self.hidden == model.hidden && (named || self.arch.is_none() && together)
    }
}

/// Every model file found, LFM3 first. Not all of them have to work with KVLM.
pub fn list() -> Vec<Model> {
    let mut all: Vec<Model> = default_model().into_iter().collect();
    let inside = |dir: &Path| -> Vec<PathBuf> {
        fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect()
    };
    // The folder and those in it.
    let files = inside(&fetch::models_dir()).into_iter().flat_map(|p| if p.is_dir() { inside(&p) } else { vec![p] });
    let mut own: Vec<Model> = files
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
        .filter(|p| p.file_name().is_none_or(|n| n != fetch::TARGET.name && n != fetch::DRAFT.name))
        .filter_map(|p| Model::from_file(p.file_stem()?.to_string_lossy().into_owned(), p))
        .collect();
    let mut drafters: Vec<(Shape, PathBuf)> = vec![];
    own.retain(|m| match Shape::of(&m.path) {
        Some(s) if s.drafts => {
            drafters.push((s, m.path.clone()));
            false
        }
        _ => true,
    });
    drafters.sort_by(|a, b| a.1.cmp(&b.1));
    own.extend(ollama_dir().into_iter().flat_map(|d| ollama(&d)));
    if !drafters.is_empty() {
        for m in &mut own {
            let Some(shape) = Shape::of(&m.path) else { continue };
            let fitting = drafters.iter().find(|(d, path)| d.fits(&shape, path.parent() == m.path.parent()));
            m.draft = fitting.map(|(_, path)| path.clone());
        }
    }
    own.sort_by(|a, b| a.name.cmp(&b.name));
    all.extend(own);
    all
}

/// A model by the path of its file or by its name in [`list`].
pub fn find(wanted: &str) -> Result<Model> {
    let path = Path::new(wanted);
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let known = list().into_iter().find(|m| m.path == path);
        return known.or_else(|| Model::from_file(name, path.into())).with_context(|| format!("there is no file {wanted}"));
    }
    let all = list();
    if let Some(m) = all.iter().find(|m| m.is(wanted)) {
        return Ok(m.clone());
    }
    let names: Vec<&str> = all.iter().map(|m| m.name.as_str()).collect();
    if names.is_empty() {
        bail!("there is no model '{wanted}' on this computer, and no other");
    }
    bail!("there is no model '{wanted}' on this computer; it has {}", names.join(", "))
}

/// `$OLLAMA_MODELS`, or `.ollama/models` in the user's home folder.
fn ollama_dir() -> Option<PathBuf> {
    let own = std::env::var_os("OLLAMA_MODELS").map(PathBuf::from);
    let home = || std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    own.or_else(|| Some(PathBuf::from(home()?).join(".ollama").join("models"))).filter(|d| d.is_dir())
}

/// Read the manifests, which lie in `manifests/<host>/<owner>/<model>/<tag>`. Newer versions of Ollama
/// write to `manifests-v2` and leave older ones where they are.
fn ollama(dir: &Path) -> Vec<Model> {
    let mut out: Vec<Model> = vec![];
    let entries = |p: &Path| -> Vec<(String, PathBuf)> {
        let all = fs::read_dir(p).into_iter().flatten().flatten();
        all.map(|e| (e.file_name().to_string_lossy().into_owned(), e.path())).collect()
    };
    for (host, p) in ["manifests-v2", "manifests"].iter().flat_map(|d| entries(&dir.join(d))) {
        for (owner, p) in entries(&p) {
            for (model, p) in entries(&p) {
                for (tag, p) in entries(&p) {
                    // Ollama leaves its own host and library out of the names it shows.
                    let front = match (host.as_str(), owner.as_str()) {
                        ("ollama.com" | "registry.ollama.ai", "library") => String::new(),
                        ("ollama.com" | "registry.ollama.ai", o) => format!("{o}/"),
                        (h, o) => format!("{h}/{o}/"),
                    };
                    let name = format!("{front}{model}:{tag}");
                    if out.iter().any(|m| m.name == name) {
                        continue;
                    }
                    let text = fs::read_to_string(&p).unwrap_or_default();
                    out.extend(blob(dir, &text).and_then(|(path, sha)| {
                        Some(Model { sha256: Some(sha), ..Model::from_file(name, path)? })
                    }));
                }
            }
        }
    }
    out
}

/// The model file named by a manifest.
fn blob(dir: &Path, manifest: &str) -> Option<(PathBuf, String)> {
    let v: Value = serde_json::from_str(manifest).ok()?;
    let layer = v["layers"].as_array()?.iter().find(|l| l["mediaType"] == "application/vnd.ollama.image.model")?;
    let sha = layer["digest"].as_str()?.strip_prefix("sha256:")?;
    // The digest becomes part of a path.
    let hex = sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit());
    hex.then(|| (dir.join("blobs").join(format!("sha256-{sha}")), sha.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(name: &str) -> Model {
        let modified = SystemTime::UNIX_EPOCH;
        Model { name: name.into(), path: "x".into(), draft: None, bytes: 0, modified, sha256: None }
    }

    #[test]
    fn names() {
        let m = model(DEFAULT);
        assert!(["lfm3", "lfm3:latest", "lfm3:1.7b", "LFM3-1.7B", "lfm3-1.7b:latest"].iter().all(|n| m.is(n)));
        assert!(["", "lfm3:8b", "llama3.2", "latest"].iter().all(|n| !m.is(n)));
        assert!(model("mistral:latest").is("mistral") && !model("mistral:7b").is("mistral"));
    }

    #[test]
    fn drafters() {
        let shape = |drafts, arch: Option<&str>, layers, hidden| Shape { drafts, arch: arch.map(Into::into), layers, hidden };
        let model = shape(false, Some("qwen3"), Some(36), 2560);
        assert!(shape(true, Some("qwen3"), Some(36), 2560).fits(&model, false));
        assert!(!shape(true, Some("gemma3"), Some(36), 2560).fits(&model, true));
        assert!(!shape(true, Some("qwen3"), Some(28), 2560).fits(&model, true));
        assert!(shape(true, None, None, 2560).fits(&model, true) && !shape(true, None, None, 2560).fits(&model, false));
        assert!(!shape(true, None, None, 4096).fits(&model, true));
    }

    #[test]
    fn both_manifest_folders() {
        let dir = std::env::temp_dir().join(format!("kvlm-manifests-{}", std::process::id()));
        let write = |p: &str, text: &str| {
            let p = dir.join(p);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        let (old, new) = ("0".repeat(64), "1".repeat(64));
        let manifest = |sha: &str| {
            format!(r#"{{"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{sha}"}}]}}"#)
        };
        for sha in [&old, &new] {
            write(&format!("blobs/sha256-{sha}"), "");
        }
        write("manifests/registry.ollama.ai/library/a/1b", &manifest(&old));
        write("manifests/registry.ollama.ai/library/b/1b", &manifest(&old));
        write("manifests-v2/ollama.com/library/b/1b", &manifest(&new));
        write("manifests-v2/ollama.com/someone/c/latest", &manifest(&new));
        let mut found: Vec<_> = ollama(&dir).into_iter().map(|m| (m.name, m.sha256.unwrap())).collect();
        fs::remove_dir_all(&dir).unwrap();
        found.sort();
        let want = [("a:1b", &old), ("b:1b", &new), ("someone/c:latest", &new)];
        assert_eq!(found, want.map(|(n, s)| (n.to_owned(), s.clone())));
    }

    #[test]
    fn manifests() {
        let sha = "0123456789abcdef".repeat(4);
        let text = |d: &str| format!(r#"{{"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"{d}"}}]}}"#);
        assert_eq!(blob(Path::new("m"), &text(&format!("sha256:{sha}"))).unwrap().1, sha);
        assert!(blob(Path::new("m"), &text("sha256:../../secret")).is_none());
        assert!(blob(Path::new("m"), "{}").is_none());
    }
}

//! Downloads the model files from Hugging Face, with resume and checksum.

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub struct ModelFile {
    pub name: &'static str,
    /// Pinned to one revision, so the checksum stays valid.
    pub url: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

/// LFM3-1.7B by LiquidAI, 4-bit.
pub const TARGET: ModelFile = ModelFile {
    name: "LFM3-1.7B-QAD-Q4_0.gguf",
    url: "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-QAD-Q4_0.gguf",
    bytes: 1_049_615_680,
    sha256: "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452",
};

/// Its DFlash 2 drafter.
pub const DRAFT: ModelFile = ModelFile {
    name: "LFM3-1.7B-DFlash2-Q4_0.gguf",
    url: "https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/resolve/d061c25fbbc1c516a1e0ff077e0195bf860d2277/LFM3-1.7B-DFlash2-Q4_0.gguf",
    bytes: 231_948_000,
    sha256: "21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707",
};

pub const LICENSE_URL: &str = "https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE";

impl ModelFile {
    pub fn present(&self, dir: &Path) -> bool {
        fs::metadata(dir.join(self.name)).is_ok_and(|m| m.len() == self.bytes)
    }
}

/// `$KVLM_MODELS`, or `.kvlm/models` in the user's home folder.
pub fn models_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("KVLM_MODELS") {
        return d.into();
    }
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).unwrap_or_default();
    PathBuf::from(home).join(".kvlm").join("models")
}

/// Fetch whatever is missing. `progress(done, total)` returns `false` to stop; a stopped or
/// broken download continues where it left off next time.
pub fn download(dir: &Path, mut progress: impl FnMut(u64, u64) -> bool) -> Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let files: Vec<&ModelFile> = [&TARGET, &DRAFT].into_iter().filter(|f| !f.present(dir)).collect();
    let total = files.iter().map(|f| f.bytes).sum();
    let mut before = 0;
    for f in files {
        fetch(dir, f, &mut |done| progress(before + done, total))?;
        before += f.bytes;
    }
    Ok(())
}

fn fetch(dir: &Path, f: &ModelFile, progress: &mut dyn FnMut(u64) -> bool) -> Result<()> {
    let part = dir.join(format!("{}.part", f.name));
    let mut done = fs::metadata(&part).map_or(0, |m| m.len());
    if done > f.bytes {
        fs::remove_file(&part)?;
        done = 0;
    }
    if done < f.bytes {
        let mut req = ureq::get(f.url);
        if done > 0 {
            req = req.header("Range", format!("bytes={done}-"));
        }
        let res = req.call().with_context(|| format!("cannot download {}", f.name))?;
        // A server that ignores the range sends the whole file again.
        if res.status() != 206 {
            done = 0;
        }
        let mut out = fs::OpenOptions::new().create(true).write(true).append(done > 0).truncate(done == 0).open(&part)?;
        let mut body = res.into_body().into_reader();
        let mut buf = vec![0; 1 << 18];
        while done < f.bytes {
            let n = body.read(&mut buf).with_context(|| format!("the download of {} was interrupted", f.name))?;
            ensure!(n > 0, "the download of {} ended early", f.name);
            out.write_all(&buf[..n]).context("cannot write the model file; is the disk full?")?;
            done += n as u64;
            if !progress(done) {
                bail!("download stopped");
            }
        }
    }
    let mut hash = Sha256::new();
    std::io::copy(&mut fs::File::open(&part)?, &mut hash)?;
    let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if hex != f.sha256 {
        fs::remove_file(&part)?;
        bail!("{} arrived damaged and was removed; download it again", f.name);
    }
    fs::rename(&part, dir.join(f.name))?;
    Ok(())
}

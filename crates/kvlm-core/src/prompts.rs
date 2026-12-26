//! Prompts that were read before, kept on disk.
//!
//! Reading a long prompt is slow, loading its caches from an NVMe drive is not. After a reply
//! the engine writes the caches as they were at the end of the prompt. A later prompt that
//! starts with the same text continues from there, even after a restart.
//!
//! The files hold the text of the prompts as token numbers, unencrypted. Every model, cache
//! format and version of KVLM has a folder of its own. The oldest files go once all of them
//! together exceed [`LIMIT`].

use crate::EngineOptions;
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, sync_channel};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

/// Shorter gains are not worth a file.
pub const WORTHWHILE: usize = 512;
/// Bytes on disk, for all models together.
const LIMIT: u64 = 4 << 30;
const MAGIC: &[u8; 8] = b"KVLMKV01";
const ENDING: &str = "prompt";

/// `prompts` next to the folder of the models.
pub fn default_dir() -> PathBuf {
    let models = crate::fetch::models_dir();
    models.parent().unwrap_or(&models).join("prompts")
}

/// One saved prompt.
struct Entry {
    path: PathBuf,
    tokens: Vec<u32>,
    /// Rolling caches only fit one position. They are saved at the end and, if this is not 0,
    /// also here, for a prompt with the same document but another question.
    early: usize,
}

/// Where a prompt can continue.
pub struct Found {
    pub at: usize,
    pub early: bool,
    index: usize,
}

pub struct Store {
    root: PathBuf,
    dir: PathBuf,
    entries: Vec<Entry>,
    writer: Option<JoinHandle<()>>,
}

impl Store {
    pub fn open(root: &Path, opt: &EngineOptions) -> Result<Self> {
        let mut id = Sha256::new();
        id.update(format!("{} {:?}", env!("CARGO_PKG_VERSION"), opt.kv.bits()));
        for file in std::iter::once(&opt.model).chain(&opt.draft) {
            let m = fs::metadata(file)?;
            let changed = m.modified()?.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
            id.update(format!("|{}|{}|{changed}", file.display(), m.len()));
        }
        let id: String = id.finalize()[..8].iter().map(|b| format!("{b:02x}")).collect();
        let dir = root.join(id);
        fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
        let entries = files(&dir).into_iter().filter_map(|(path, ..)| header(&path).ok().map(|h| h.0)).collect();
        Ok(Self { root: root.into(), dir, entries, writer: None })
    }

    /// The saved prompt that shares the longest beginning with `prompt`. With `rolls`, only the
    /// saved positions count, and up to `rewind` tokens before them.
    pub fn find(&self, prompt: &[u32], rolls: bool, rewind: usize) -> Option<Found> {
        let usable = |(index, e): (usize, &Entry)| {
            let same = e.tokens.iter().zip(&prompt[..prompt.len() - 1]).take_while(|(a, b)| a == b).count();
            let (at, early) = if !rolls || e.tokens.len() - same <= rewind {
                (same, false)
            } else if e.early > 0 && e.early <= same {
                (e.early, true)
            } else {
                (0, false)
            };
            Found { at, early, index }
        };
        self.entries.iter().enumerate().map(usable).max_by_key(|f| f.at)
    }

    /// Read the parts of a saved prompt in the order they were written. `sizes` are their sizes
    /// for a given number of tokens. Returns the tokens.
    pub fn load(
        &mut self,
        found: &Found,
        sizes: impl Fn(usize) -> Vec<u64>,
        mut part: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<Vec<u32>> {
        self.finish();
        let path = self.entries[found.index].path.clone();
        let mut read = || -> Result<Vec<u32>> {
            let (e, mut file, total) = header(&path)?;
            let start = file.stream_position()?;
            drop(file);
            let sizes = sizes(e.tokens.len());
            ensure!(sizes.iter().sum::<u64>() <= total, "the file does not fit the model");
            read_ahead(&path, start, &sizes, &mut part)?;
            // The time of last use decides which files go first.
            let _ = File::options().append(true).open(&path).and_then(|f| f.set_modified(SystemTime::now()));
            Ok(e.tokens)
        };
        let result = read();
        if result.is_err() {
            let _ = fs::remove_file(&path);
            self.entries.remove(found.index);
        }
        result
    }

    /// Whether exactly this prompt is saved already.
    pub fn has(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens == tokens)
    }

    /// Write a prompt in the background.
    pub fn save(&mut self, tokens: &[u32], early: usize, parts: Vec<Vec<u8>>) {
        self.finish();
        let name: String = Sha256::digest(bytemuck::cast_slice(tokens))[..8].iter().map(|b| format!("{b:02x}")).collect();
        let path = self.dir.join(name).with_extension(ENDING);
        let tokens = tokens.to_vec();
        self.entries.push(Entry { path: path.clone(), tokens: tokens.clone(), early });
        let root = self.root.clone();
        self.writer = Some(std::thread::spawn(move || {
            let part = path.with_extension("part");
            if write(&part, &tokens, early, &parts).and_then(|_| Ok(fs::rename(&part, &path)?)).is_err() {
                let _ = fs::remove_file(&part);
            }
            trim(&root);
        }));
    }

    /// Wait for the last file, and forget those that are gone.
    fn finish(&mut self) {
        if let Some(w) = self.writer.take() {
            let _ = w.join();
            self.entries.retain(|e| e.path.exists());
        }
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.finish();
    }
}

fn write(path: &Path, tokens: &[u32], early: usize, parts: &[Vec<u8>]) -> Result<()> {
    let mut f = File::create(path)?;
    let total: u64 = parts.iter().map(|p| p.len() as u64).sum();
    f.write_all(MAGIC)?;
    f.write_all(&total.to_le_bytes())?;
    f.write_all(&(tokens.len() as u32).to_le_bytes())?;
    f.write_all(&(early as u32).to_le_bytes())?;
    f.write_all(bytemuck::cast_slice(tokens))?;
    for p in parts {
        f.write_all(p)?;
    }
    Ok(())
}

/// Hand over the parts of a file in order, while other threads read the next ones. An SSD is much
/// faster with several reads at once, and it goes on while the GPU takes a part. The idea of
/// issuing reads long before their use is from MFlashKV.
fn read_ahead(path: &Path, start: u64, sizes: &[u64], part: &mut impl FnMut(usize, &[u8]) -> Result<()>) -> Result<()> {
    const READERS: usize = 4;
    let places: Vec<u64> = sizes.iter().scan(start, |at, size| Some(std::mem::replace(at, *at + size))).collect();
    std::thread::scope(|s| {
        let readers: Vec<_> = (0..READERS)
            .map(|r| {
                // One part waits while the next is read. Used buffers come back.
                let (full, ready) = sync_channel::<std::io::Result<Vec<u8>>>(1);
                let (used, empty) = channel::<Vec<u8>>();
                let places = &places;
                s.spawn(move || {
                    let mut file = File::open(path);
                    for i in (r..sizes.len()).step_by(READERS) {
                        let mut buffer = empty.try_recv().unwrap_or_default();
                        buffer.resize(sizes[i] as usize, 0);
                        let read = match &mut file {
                            Ok(f) => f.seek(SeekFrom::Start(places[i])).and_then(|_| f.read_exact(&mut buffer)),
                            Err(e) => Err(std::io::Error::from(e.kind())),
                        };
                        // Nobody listens any more after an error.
                        if full.send(read.map(|_| buffer)).is_err() {
                            return;
                        }
                    }
                });
                (ready, used)
            })
            .collect();
        for i in 0..sizes.len() {
            let (ready, used) = &readers[i % READERS];
            let buffer = ready.recv().context("a reader stopped")??;
            part(i, &buffer)?;
            let _ = used.send(buffer);
        }
        Ok(())
    })
}

/// The start of a file, the file from there on, and how many bytes should follow.
fn header(path: &Path) -> Result<(Entry, BufReader<File>, u64)> {
    let mut f = BufReader::new(File::open(path)?);
    let mut start = [0u8; 24];
    f.read_exact(&mut start)?;
    let word = |i: usize| u32::from_le_bytes(start[i..i + 4].try_into().unwrap());
    let total = u64::from_le_bytes(start[8..16].try_into().unwrap());
    let (n, early) = (word(16) as usize, word(20) as usize);
    ensure!(&start[..8] == MAGIC && n <= 1 << 24 && early <= n, "not a saved prompt");
    ensure!(fs::metadata(path)?.len() == 24 + n as u64 * 4 + total, "the file is incomplete");
    let mut tokens = vec![0u32; n];
    f.read_exact(bytemuck::cast_slice_mut(&mut tokens))?;
    Ok((Entry { path: path.into(), tokens, early }, f, total))
}

/// Saved prompts in a folder, with their last use and size.
fn files(dir: &Path) -> Vec<(PathBuf, SystemTime, u64)> {
    let entries = fs::read_dir(dir).into_iter().flatten().flatten();
    entries
        .filter(|e| e.path().extension().is_some_and(|x| x == ENDING))
        .filter_map(|e| e.metadata().ok().and_then(|m| Some((e.path(), m.modified().ok()?, m.len()))))
        .collect()
}

/// Delete the files that were not used for longest until the rest fits.
fn trim(root: &Path) {
    let folders = fs::read_dir(root).into_iter().flatten().flatten();
    let mut all: Vec<_> = folders.flat_map(|d| files(&d.path())).collect();
    all.sort_by_key(|f| std::cmp::Reverse(f.1));
    let mut total = 0;
    for (path, _, size) in all {
        total += size;
        if total > LIMIT {
            let _ = fs::remove_file(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `KVLM_FILE=big.bin cargo test --release -p kvlm-core --lib reads_ahead -- --ignored --nocapture`
    #[test]
    #[ignore = "measures the SSD"]
    #[cfg(windows)]
    fn reads_ahead() {
        use std::os::windows::fs::OpenOptionsExt;
        let path = PathBuf::from(std::env::var("KVLM_FILE").unwrap());
        let sizes = [30u64 << 20; 70];
        for together in [false, true, false, true] {
            // Opening a file without buffering makes Windows drop what it holds of it.
            drop(File::options().read(true).custom_flags(0x2000_0000).open(&path).unwrap());
            let start = std::time::Instant::now();
            let mut sum = 0u64;
            if together {
                read_ahead(&path, 4096, &sizes, &mut |_, b| Ok(sum += b[b.len() / 2] as u64)).unwrap();
            } else {
                let (mut f, mut b) = (File::open(&path).unwrap(), vec![0; sizes[0] as usize]);
                f.seek(SeekFrom::Start(4096)).unwrap();
                sizes.iter().for_each(|_| (f.read_exact(&mut b).unwrap(), sum += b[b.len() / 2] as u64).1);
            }
            let gb = sizes.iter().sum::<u64>() as f64 / 1e9;
            println!("together {together}: {:.2} GB/s (check {sum})", gb / start.elapsed().as_secs_f64());
        }
    }

    #[test]
    fn finds_loads_and_rejects() {
        let root = std::env::temp_dir().join(format!("kvlm-prompts-{}", std::process::id()));
        let model = root.join("model");
        fs::create_dir_all(&root).unwrap();
        fs::write(&model, b"x").unwrap();
        let opt = EngineOptions { model, ..Default::default() };
        let tokens: Vec<u32> = (0..1000).collect();
        let mut s = Store::open(&root, &opt).unwrap();
        s.save(&tokens, 600, vec![vec![1; 10], vec![2; 20]]);
        drop(s);

        let mut s = Store::open(&root, &opt).unwrap();
        // The same document with another ending.
        let mut other = tokens.clone();
        other[700] = 0;
        assert_eq!(s.find(&other, false, 240).unwrap().at, 700);
        let f = s.find(&other, true, 240).unwrap();
        assert_eq!((f.at, f.early), (600, true));
        assert_eq!(s.find(&tokens, true, 240).unwrap().at, 999);
        let mut sum = 0;
        let got = s.load(&f, |_| vec![10, 20], |_, b| { sum += b.iter().map(|&b| b as usize).sum::<usize>(); Ok(()) }).unwrap();
        assert_eq!((got, sum), (tokens, 50));

        // A damaged file is ignored.
        let path = s.entries[0].path.clone();
        drop(s);
        fs::write(&path, &fs::read(&path).unwrap()[..500]).unwrap();
        assert!(Store::open(&root, &opt).unwrap().find(&other, false, 240).is_none());
        fs::remove_dir_all(&root).unwrap();
    }
}

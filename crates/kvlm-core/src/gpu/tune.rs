//! Which kernels are the fastest on this graphics card?
//!
//! KVLM has several versions of its matrix and attention kernels, for different matrix units. The
//! newest is not the best on every card and driver. So the first time a card runs a model, all
//! that work there read and write a little with a few layers of it, and the winner is remembered.
//! The idea of tuning on the user's own card is from Magnitude (Apache-2.0).

use super::{Gpu, GpuModel, KvPrecision, MAX_BATCH, Pass, StateHead};
use crate::gguf::Gguf;
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::{path::PathBuf, time::Instant};

/// The kernels that a [`Gpu`] may use, if it can.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernels {
    /// matmul_units.wgsl and attention_units.wgsl: half-float matrices of a subgroup.
    pub units: bool,
    /// attention_wide.wgsl: matrices of a whole workgroup.
    pub wide: bool,
    /// matmul_lanes.wgsl: 8-bit matrices.
    pub lanes: bool,
}

impl Kernels {
    pub const ALL: Self = Self { units: true, wide: true, lanes: true };

    /// `KVLM_MATRIX_UNITS=0`, `KVLM_WIDE_MATRICES=0` and `KVLM_LANES=0` switch them off, to compare.
    pub(super) fn allowed(self) -> Self {
        let on = |name: &str| std::env::var(name).as_deref() != Ok("0");
        Self {
            units: self.units && on("KVLM_MATRIX_UNITS"),
            wide: self.wide && on("KVLM_WIDE_MATRICES"),
            lanes: self.lanes && on("KVLM_LANES"),
        }
    }
}

/// Raise this when the kernels change enough for another winner.
const VERSION: u32 = 1;

fn file() -> PathBuf {
    let models = crate::fetch::models_dir();
    models.parent().unwrap_or(&models).join("kernels.json")
}

/// A card, its driver and KVLM's kernels.
fn key(info: &wgpu::AdapterInfo) -> String {
    format!("{} | {} | {} | {VERSION}", info.name, info.backend, info.driver_info)
}

fn known() -> Value {
    std::fs::read(file()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| json!({}))
}

/// The winner of an earlier test.
pub(super) fn remembered(info: &wgpu::AdapterInfo) -> Option<Kernels> {
    let found = &known()[key(info)];
    let on = |name: &str| found[name].as_bool();
    Some(Kernels { units: on("units")?, wide: on("wide")?, lanes: on("lanes")? })
}

/// Open the card with its fastest kernels. Tests them with the last layers of `g` if this card is
/// new. That takes a few seconds, once.
pub fn open(index: Option<usize>, g: &Gguf) -> Result<std::sync::Arc<Gpu>> {
    let gpu = Gpu::new(index)?;
    // Without matrix units there is only one version, and a switch in the environment means that
    // somebody is comparing.
    if !gpu.matrix_units || Kernels::ALL.allowed() != Kernels::ALL || remembered(&gpu.info).is_some() {
        return Ok(gpu);
    }
    let mut all = vec![gpu.kernels()];
    for k in [
        Kernels { lanes: false, ..Kernels::ALL },
        Kernels { lanes: false, wide: false, units: true },
        Kernels { lanes: false, wide: false, units: false },
    ] {
        let k = Kernels { units: k.units, wide: k.wide && gpu.wide_matrices, lanes: false };
        if !all.contains(&k) {
            all.push(k);
        }
    }
    let info = gpu.info.clone();
    drop(gpu);
    let mut best: Option<(f64, Kernels)> = None;
    let mut times = vec![];
    for k in all {
        // A version that fails here has lost.
        let Ok([read, write]) = measure(index, k, g) else { continue };
        times.push(json!({ "units": k.units, "wide": k.wide, "lanes": k.lanes, "read_ms": read * 1e3, "write_ms": write * 1e3 }));
        // Ten percent count the same in both.
        let t = read * write;
        if best.is_none_or(|b| t < b.0) {
            best = Some((t, k));
        }
    }
    let (_, k) = best.context("no version of the kernels works on this graphics card")?;
    let mut list = known();
    list[key(&info)] = json!({ "units": k.units, "wide": k.wide, "lanes": k.lanes, "tested": times });
    // Without the file the test runs again next time.
    let _ = std::fs::write(file(), serde_json::to_vec_pretty(&list)?);
    Gpu::with(index, k)
}

/// Seconds for reading 256 tokens and for writing one.
fn measure(index: Option<usize>, k: Kernels, g: &Gguf) -> Result<[f64; 2]> {
    let mut m = GpuModel::last_layers(Gpu::with(index, k)?, g, 4)?;
    m.reserve(1024)?;
    let time = |n: usize, runs: usize| -> Result<f64> {
        let mut best = f64::MAX;
        for run in 0..runs + 3 {
            let start = Instant::now();
            m.write_state(StateHead { past: 512, n: n as u32, penalty: 1.0, ..Default::default() }, &[5; MAX_BATCH][..n]);
            let mut enc = m.gpu.device.create_command_encoder(&Default::default());
            // Longer than one step, so that the way to the card and back matters less.
            for _ in 0..4 {
                m.record(&mut enc, Pass::Prompt { n, sample: false });
            }
            m.gpu.queue.submit([enc.finish()]);
            m.gpu.wait()?;
            // The first runs compile and wake the card up.
            if run >= 3 {
                best = best.min(start.elapsed().as_secs_f64() / 4.0);
            }
        }
        Ok(best)
    };
    Ok([time(MAX_BATCH, 12)?, time(1, 40)?])
}

impl GpuModel {
    /// Only the last `n` layers, to measure kernels. Their input is whatever lies in memory.
    fn last_layers(gpu: std::sync::Arc<Gpu>, g: &Gguf, n: usize) -> Result<Self> {
        let layers = crate::config::ModelConfig::from_gguf(g)?.layers.len();
        gpu.clone().fitting(|| Self::load_unchecked(gpu, g, None, KvPrecision::Q8, layers.saturating_sub(n), |_| {}))?
    }
}

//! GPU backend on wgpu: Vulkan on Windows, Metal on Apple silicon.
//!
//! * [`Gpu`]     device, pipeline cache and memory accounting
//! * [`weights`] re-packing of GGUF blocks into the kernels' interleaved layout
//! * [`model`]   the target and drafter graphs, built once and replayed every step

mod model;
mod shader;
mod weights;

pub(crate) use model::{CONTEXT_LIMIT, SHORTEST_COPY_ALONE};
pub use model::{GpuModel, KvPrecision, MAX_BATCH, OUT_RING, Pass, StateHead, TOP_K};

use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, sync::{Arc, Mutex}};
use wgpu::util::DeviceExt;

/// What a GPU buffer is for. Drives the memory panel in the app.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemKind {
    Weights,
    DraftWeights,
    KvCache,
    ConvState,
    Scratch,
}

/// Bytes of GPU memory per purpose.
#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryUse {
    pub weights: u64,
    pub draft_weights: u64,
    pub kv_cache: u64,
    pub conv_state: u64,
    pub scratch: u64,
}

impl MemoryUse {
    pub fn total(&self) -> u64 {
        self.weights + self.draft_weights + self.kv_cache + self.conv_state + self.scratch
    }
    pub(crate) fn slot(&mut self, kind: MemKind) -> &mut u64 {
        match kind {
            MemKind::Weights => &mut self.weights,
            MemKind::DraftWeights => &mut self.draft_weights,
            MemKind::KvCache => &mut self.kv_cache,
            MemKind::ConvState => &mut self.conv_state,
            MemKind::Scratch => &mut self.scratch,
        }
    }
}

/// An adapter the user can pick.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub discrete: bool,
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub timestamps: bool,
    /// Whether prompts can be read on the GPU's matrix units (tensor cores).
    pub matrix_units: bool,
    pipelines: Mutex<HashMap<String, Arc<wgpu::ComputePipeline>>>,
    memory: Mutex<MemoryUse>,
}

fn adapters() -> Vec<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        // Checks every indirect dispatch with an extra shader. Ours never exceed the limits.
        flags: wgpu::InstanceFlags::from_build_config() - wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let mut all = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    all.retain(|a| a.get_info().device_type != wgpu::DeviceType::Cpu);
    all.sort_by_key(|a| a.get_info().device_type != wgpu::DeviceType::DiscreteGpu);
    all
}

/// GPUs in order of preference, discrete ones first. The default is index 0.
pub fn list_devices() -> Vec<DeviceInfo> {
    adapters()
        .iter()
        .enumerate()
        .map(|(index, a)| {
            let i = a.get_info();
            DeviceInfo {
                index,
                name: i.name,
                backend: i.backend.to_string(),
                discrete: i.device_type == wgpu::DeviceType::DiscreteGpu,
            }
        })
        .collect()
}

/// matmul_units.wgsl multiplies 16x16 half-float tiles in subgroups of exactly 32 lanes.
/// `KVLM_MATRIX_UNITS=0` switches it off, to compare.
fn has_matrix_units(adapter: &wgpu::Adapter) -> bool {
    use wgpu::CooperativeScalarType::F16;
    let info = adapter.get_info();
    let tiles = adapter.cooperative_matrix_properties();
    std::env::var("KVLM_MATRIX_UNITS").as_deref() != Ok("0")
        && (info.subgroup_min_size, info.subgroup_max_size) == (32, 32)
        && adapter.limits().max_compute_workgroup_storage_size >= 32768
        && tiles.iter().any(|m| {
            (m.m_size, m.n_size, m.k_size) == (16, 16, 16) && (m.ab_type, m.cr_type) == (F16, F16)
        })
}

impl Gpu {
    pub fn new(index: Option<usize>) -> Result<Arc<Self>> {
        let adapter = adapters()
            .into_iter()
            .nth(index.unwrap_or(0))
            .context("no usable GPU found (Vulkan or Metal is required)")?;
        let info = adapter.get_info();
        let have = adapter.features();
        let wanted = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        let limits = adapter.limits();
        ensure!(
            limits.max_compute_invocations_per_workgroup >= 256 && limits.max_compute_workgroup_storage_size >= 16384,
            "{} is too limited for KVLM's compute kernels",
            info.name
        );
        let units = wgpu::Features::SHADER_F16 | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        let matrix_units = has_matrix_units(&adapter) && have.contains(units);
        let wanted_units = if matrix_units { units } else { wgpu::Features::empty() };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("kvlm"),
            required_features: (have & wanted) | wanted_units,
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
            // SAFETY: the only experimental feature asked for is cooperative matrices. Their one
            // kernel stays inside its buffers and calls them from uniform control flow.
            experimental_features: if matrix_units {
                unsafe { wgpu::ExperimentalFeatures::enabled() }
            } else {
                wgpu::ExperimentalFeatures::disabled()
            },
            ..Default::default()
        }))
        .with_context(|| format!("cannot open {}", info.name))?;
        Ok(Arc::new(Self {
            device,
            queue,
            info,
            timestamps: have.contains(wanted),
            matrix_units,
            pipelines: Mutex::default(),
            memory: Mutex::default(),
        }))
    }

    pub fn memory(&self) -> MemoryUse {
        *self.memory.lock().unwrap()
    }

    /// Allocate a zeroed storage buffer.
    pub(crate) fn storage(self: &Arc<Self>, kind: MemKind, label: &str, bytes: u64) -> Buf {
        let size = bytes.max(16).next_multiple_of(16);
        let raw = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC
                | if kind == MemKind::Scratch { wgpu::BufferUsages::INDIRECT } else { wgpu::BufferUsages::empty() },
            mapped_at_creation: false,
        });
        *self.memory.lock().unwrap().slot(kind) += size;
        Buf(Arc::new(Tracked { raw, kind, size, gpu: self.clone() }))
    }

    /// Allocate a storage buffer and upload `data`.
    pub(crate) fn upload(self: &Arc<Self>, kind: MemKind, label: &str, data: &[u8]) -> Buf {
        let buf = self.storage(kind, label, data.len() as u64);
        // Bounded pieces keep the staging memory small while a gigabyte of weights streams in.
        for (i, piece) in data.chunks(32 << 20).enumerate() {
            self.queue.write_buffer(buf.raw(), (i as u64) * (32 << 20), piece);
            self.queue.submit([]);
        }
        buf
    }

    pub(crate) fn uniform(&self, words: &[u32]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::cast_slice(words),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    /// Compile (once) a kernel with the given constants.
    pub(crate) fn pipeline(&self, kernel: shader::Kernel, defs: &[(&str, u32)]) -> Arc<wgpu::ComputePipeline> {
        let key = format!("{kernel:?}{defs:?}");
        if let Some(p) = self.pipelines.lock().unwrap().get(&key) {
            return p.clone();
        }
        let source = shader::source(kernel, defs);
        // SAFETY: every index in the kernels is derived from sizes fixed at graph build time and
        // all loops are finite, so the robustness checks (which cost speed) are not needed.
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = unsafe {
            self.device.create_shader_module_trusted(
                wgpu::ShaderModuleDescriptor { label: Some(&key), source: wgpu::ShaderSource::Wgsl(source.into()) },
                wgpu::ShaderRuntimeChecks::unchecked(),
            )
        };
        if pollster::block_on(scope.pop()).is_some() {
            let why = pollster::block_on(module.get_compilation_info());
            panic!("kernel {key} does not compile: {:#?}", why.messages);
        }
        let p = Arc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&key),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        }));
        self.pipelines.lock().unwrap().insert(key, p.clone());
        p
    }

    pub fn wait(&self) -> Result<()> {
        self.device.poll(wgpu::PollType::wait_indefinitely()).context("the GPU stopped responding")?;
        Ok(())
    }
}

struct Tracked {
    raw: wgpu::Buffer,
    kind: MemKind,
    size: u64,
    gpu: Arc<Gpu>,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        if let Ok(mut m) = self.gpu.memory.lock() {
            *m.slot(self.kind) -= self.size;
        }
    }
}

/// Shared handle to a GPU buffer that counts towards [`MemoryUse`] while alive.
#[derive(Clone)]
pub(crate) struct Buf(Arc<Tracked>);

impl Buf {
    pub fn raw(&self) -> &wgpu::Buffer {
        &self.0.raw
    }
    pub fn size(&self) -> u64 {
        self.0.size
    }
}

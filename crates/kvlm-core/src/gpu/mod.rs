//! GPU backend on wgpu: Vulkan on Windows, Metal on Apple silicon.
//!
//! * [`Gpu`]     device, pipeline cache and memory accounting
//! * [`weights`] re-packing of GGUF blocks into the kernels' interleaved layout
//! * [`model`]   the target and drafter graphs, built once and replayed every step

mod lanes;
mod model;
mod shader;
pub mod tune;
mod upload;
mod weights;
mod wide;

pub(crate) use model::{CONTEXT_LIMIT, SHORTEST_COPY, SHORTEST_COPY_ALONE, VISIT_TOKENS};
pub use model::{GpuModel, KvPrecision, MAX_BATCH, OUT_RING, Pass, StateHead, TOP_K};

use crate::cpu::matrix::Shared;
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, sync::{Arc, Mutex}};
use tune::Kernels;
use upload::Upload;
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
    /// Whether a whole workgroup can share one matrix. See wide.rs.
    pub wide_matrices: bool,
    /// Whether all products use matmul_lanes.wgsl, and the weights are packed for it.
    pub lanes: bool,
    pipelines: Mutex<HashMap<String, Arc<wgpu::ComputePipeline>>>,
    /// For small writes, the one used last first.
    writes: Mutex<Vec<Upload>>,
    memory: Mutex<MemoryUse>,
}

/// How much of the memory that the system grants us we use, in percent.
const MEMORY_SHARE: u8 = 97;

fn adapters() -> Vec<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        // Checks every indirect dispatch with an extra shader. Ours never exceed the limits.
        flags: wgpu::InstanceFlags::from_build_config() - wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL,
        // Without this the driver moves what does not fit to main memory, and everything crawls.
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds {
            for_resource_creation: Some(MEMORY_SHARE),
            for_device_loss: None,
        },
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
fn has_matrix_units(adapter: &wgpu::Adapter) -> bool {
    use wgpu::CooperativeScalarType::F16;
    let info = adapter.get_info();
    let tiles = adapter.cooperative_matrix_properties();
    (info.subgroup_min_size, info.subgroup_max_size) == (32, 32)
        && adapter.limits().max_compute_workgroup_storage_size >= 32768
        && tiles.iter().any(|m| {
            (m.m_size, m.n_size, m.k_size) == (16, 16, 16) && (m.ab_type, m.cr_type) == (F16, F16)
        })
}

impl Gpu {
    /// Open a card with the kernels that were the fastest on it, or all it can run.
    pub fn new(index: Option<usize>) -> Result<Arc<Self>> {
        Self::open(index, None)
    }

    pub(crate) fn with(index: Option<usize>, kernels: Kernels) -> Result<Arc<Self>> {
        Self::open(index, Some(kernels))
    }

    pub(crate) fn kernels(&self) -> Kernels {
        Kernels { units: self.matrix_units, wide: self.wide_matrices, lanes: self.lanes }
    }

    fn open(index: Option<usize>, kernels: Option<Kernels>) -> Result<Arc<Self>> {
        let adapter = adapters()
            .into_iter()
            .nth(index.unwrap_or(0))
            .context("no usable GPU found (Vulkan or Metal is required)")?;
        let info = adapter.get_info();
        let kernels = kernels.or_else(|| tune::remembered(&info)).unwrap_or(Kernels::ALL).allowed();
        let have = adapter.features();
        let wanted = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        let limits = adapter.limits();
        ensure!(
            limits.max_compute_invocations_per_workgroup >= 256 && limits.max_compute_workgroup_storage_size >= 16384,
            "{} is too limited for KVLM's compute kernels",
            info.name
        );
        let units = wgpu::Features::SHADER_F16 | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        let matrix_units = kernels.units && has_matrix_units(&adapter) && have.contains(units);
        let wanted_units = if matrix_units { units } else { wgpu::Features::empty() };
        let desc = wgpu::DeviceDescriptor {
            label: Some("kvlm"),
            required_features: (have & wanted) | wanted_units,
            required_limits: limits,
            // Caches of long prompts need nearly all of the memory. With the usual blocks of 64 MB
            // and more, a gigabyte of it was left unused at the ends of the blocks.
            memory_hints: wgpu::MemoryHints::Manual { suballocated_device_memory_block_size: 8 << 20..8 << 20 },
            // SAFETY: the only experimental features asked for are cooperative matrices and, for
            // wide.rs, finished SPIR-V. The kernels stay inside their buffers and use matrices
            // from uniform control flow.
            experimental_features: if matrix_units {
                unsafe { wgpu::ExperimentalFeatures::enabled() }
            } else {
                wgpu::ExperimentalFeatures::disabled()
            },
            ..Default::default()
        };
        let finished = wgpu::Features::PASSTHROUGH_SHADERS;
        let wide = (matrix_units
            && have.contains(finished)
            && desc.required_limits.max_compute_invocations_per_workgroup >= 256
            && kernels.wide)
        .then(|| {
            let desc = wgpu::DeviceDescriptor { required_features: desc.required_features | finished, ..desc.clone() };
            wide::open(&adapter, &desc)
        })
        .flatten();
        let wide_matrices = wide.is_some();
        let (device, queue) = match wide {
            Some(open) => open,
            None => pollster::block_on(adapter.request_device(&desc))
                .with_context(|| format!("cannot open {}", info.name))?,
        };
        let mut gpu = Self {
            device,
            queue,
            info,
            timestamps: have.contains(wanted),
            matrix_units,
            wide_matrices,
            lanes: false,
            pipelines: Mutex::default(),
            writes: Mutex::default(),
            memory: Mutex::default(),
        };
        gpu.lanes = wide_matrices && kernels.lanes && lanes::work(&gpu);
        Ok(Arc::new(gpu))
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

    /// Write to a buffer before the next step runs.
    ///
    /// wgpu allocates graphics memory for every write, which fails when the card is full. So small
    /// writes go through a few buffers in main memory that are used in turn.
    pub(crate) fn write(&self, to: &Buf, at: u64, data: &[u8]) {
        const SIZE: usize = 1 << 20;
        let mut ring = self.writes.lock().unwrap();
        if ring.is_empty() {
            ring.extend((0..8).map(|_| Upload::new(self, SIZE as u64)));
        }
        ring.rotate_left(1);
        let next = &mut ring[0];
        // SAFETY: nothing else writes to this buffer, and the data fits.
        let fill = |place: &Shared<u8>| unsafe { place.part(0, data.len()) }.copy_from_slice(data);
        if next.on_card || data.len() > SIZE || next.write(self, fill).is_err() {
            return self.queue.write_buffer(to.raw(), at, data);
        }
        next.send(self, |enc, from| enc.copy_buffer_to_buffer(from, 0, to.raw(), at, data.len() as u64));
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
        if matches!(kernel, shader::Kernel::AttentionWide | shader::Kernel::MatMulLanes) {
            let p = Arc::new(self.finished_pipeline(kernel, &key, &source, defs));
            self.pipelines.lock().unwrap().insert(key, p.clone());
            return p;
        }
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

    /// Compile a kernel of wide.rs. wgpu cannot see into finished SPIR-V, so the layout is spelled out.
    fn finished_pipeline(&self, kernel: shader::Kernel, key: &str, source: &str, defs: &[(&str, u32)]) -> wgpu::ComputePipeline {
        let get = |name: &str| defs.iter().find(|d| d.0 == name).map_or(0, |d| d.1);
        let product = kernel == shader::Kernel::MatMulLanes;
        let (bindings, read_only, lanes): (Vec<u32>, &[u32], u32) = if product {
            let used = |b: &u32| match b {
                6 => get("BITS") == 6,
                7..=9 => get("HEAD") == 1,
                10 => get("MINS") == 1,
                _ => true,
            };
            ((0..=10).filter(used).collect(), &[1, 2, 6, 8, 10], 32 * get("PARTS"))
        } else {
            (vec![0, 4, 5, 6, 7, 8], &[], get("LANES"))
        };
        let words = if product {
            wide::compile_product(source, &bindings)
        } else {
            wide::compile(source, &bindings, &wide::Shape { tokens: get("TOKENS"), span: get("SPAN"), values: get("HD") })
        };
        let words = words.unwrap_or_else(|e| panic!("kernel {key} does not compile: {e}"));
        // SAFETY: the code comes from wide.rs and stays inside its buffers.
        let module = unsafe {
            self.device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: Some(key),
                entry_points: vec![wgpu::PassthroughShaderEntryPoint {
                    name: "main".into(),
                    workgroup_size: (lanes, 1, 1),
                }]
                .into(),
                spirv: Some(words.into()),
                ..Default::default()
            })
        };
        let entries: Vec<_> = bindings
            .iter()
            .map(|&binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match binding {
                        0 => wgpu::BufferBindingType::Uniform,
                        _ => wgpu::BufferBindingType::Storage { read_only: read_only.contains(&binding) },
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let group = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(key), entries: &entries });
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(key),
            bind_group_layouts: &[Some(&group)],
            ..Default::default()
        });
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(key),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    /// Run `make`, which allocates buffers, and check that all of them fit in the GPU's memory.
    pub(crate) fn fitting<T>(&self, make: impl FnOnce() -> T) -> Result<T> {
        // Whatever touches a buffer that did not fit is reported as invalid.
        let invalid = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let full = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let made = make();
        let (full, invalid) = (pollster::block_on(full.pop()), pollster::block_on(invalid.pop()));
        ensure!(full.is_none(), "not enough free memory on the {} ({:.1} GB used so far)", self.info.name, self.memory().total() as f64 / 1e9);
        if let Some(e) = invalid {
            anyhow::bail!("{e}");
        }
        Ok(made)
    }

    /// How much memory the system would still give us, found by asking for it.
    pub(crate) fn free_memory(self: &Arc<Self>) -> Result<u64> {
        const PART: u64 = 64 << 20;
        const ENOUGH: usize = 1024;
        let mut parts = vec![];
        while parts.len() < ENOUGH
            && let Ok(part) = self.fitting(|| self.storage(MemKind::Scratch, "test", PART))
        {
            parts.push(part);
        }
        let free = parts.len() as u64 * PART;
        drop(parts);
        self.wait()?;
        Ok(free)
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

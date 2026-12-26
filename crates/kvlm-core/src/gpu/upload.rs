//! A buffer that the processor fills again and again, and the card copies from.
//!
//! wgpu places such buffers in the graphics memory that the processor can reach, if there is any.
//! That is quick, but the reason for uploads this large is that graphics memory has run out. So on
//! Vulkan the buffer is made by hand, in main memory.

use super::Gpu;
use crate::cpu::matrix::Shared;
use anyhow::Result;
use std::sync::{Arc, atomic::{AtomicBool, Ordering::*}};

pub(crate) struct Upload {
    buffer: wgpu::Buffer,
    /// Where the processor sees the buffer. `None` leaves that to wgpu.
    place: Option<Shared<u8>>,
    /// The card has its copy.
    free: Arc<AtomicBool>,
    /// Whether the buffer uses graphics memory.
    pub on_card: bool,
}

impl Upload {
    pub fn new(gpu: &Gpu, size: u64) -> Self {
        let free = Arc::new(AtomicBool::new(true));
        #[cfg(not(target_vendor = "apple"))]
        if let Some((buffer, start)) = in_main_memory(&gpu.device, size) {
            // SAFETY: the memory stays mapped until the buffer is gone.
            let place = Some(unsafe { Shared::from_raw(start, size as usize) });
            return Self { buffer, place, free, on_card: false };
        }
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("upload"),
            size,
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        Self { buffer, place: None, free, on_card: true }
    }

    /// Wait until the card is done with the buffer, and let `fill` write to it.
    pub fn write(&mut self, gpu: &Gpu, fill: impl FnOnce(&Shared<u8>)) -> Result<()> {
        while !self.free.load(Acquire) {
            gpu.device.poll(wgpu::PollType::Poll)?;
            std::thread::yield_now();
        }
        match &self.place {
            Some(place) => fill(place),
            None => {
                let mut view = self.buffer.get_mapped_range_mut(..)?;
                let size = self.buffer.size() as usize;
                let mut all = view.slice(..);
                // SAFETY: the view outlives its use.
                fill(&unsafe { Shared::from_raw(all.as_raw_ptr().cast::<u8>().as_ptr(), size) });
                drop(view);
                self.buffer.unmap();
            }
        }
        Ok(())
    }

    /// Submit the copies that `record` makes. After them the buffer can be written again.
    pub fn send(&mut self, gpu: &Gpu, record: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer)) {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        record(&mut enc, &self.buffer);
        self.free.store(false, Release);
        let free = self.free.clone();
        if self.place.is_none() {
            enc.map_buffer_on_submit(&self.buffer, wgpu::MapMode::Write, .., move |_| free.store(true, Release));
            gpu.queue.submit([enc.finish()]);
        } else {
            gpu.queue.submit([enc.finish()]);
            gpu.queue.on_submitted_work_done(move || free.store(true, Release));
        }
    }
}

#[cfg(not(target_vendor = "apple"))]
fn in_main_memory(device: &wgpu::Device, size: u64) -> Option<(wgpu::Buffer, *mut u8)> {
    use ash::vk::{self, MemoryPropertyFlags as Kind};
    // SAFETY: plain use of Vulkan on a device that is alive. What was made is freed on every way
    // out, in the end by wgpu, which then owns it. The card only reads what `write` has written.
    unsafe {
        let hal = device.as_hal::<wgpu::hal::api::Vulkan>()?;
        let raw = hal.raw_device();
        let info = vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_SRC);
        let buffer = raw.create_buffer(&info, None).ok()?;
        let needs = raw.get_buffer_memory_requirements(buffer);
        let have = hal.shared_instance().raw_instance().get_physical_device_memory_properties(hal.raw_physical_device());
        let find = |wanted: Kind| {
            let kinds = have.memory_types[..have.memory_type_count as usize].iter().enumerate();
            let fits = |(i, k): &(usize, &vk::MemoryType)| {
                needs.memory_type_bits >> i & 1 == 1
                    && k.property_flags.contains(wanted | Kind::HOST_VISIBLE | Kind::HOST_COHERENT)
                    && !k.property_flags.contains(Kind::DEVICE_LOCAL)
            };
            kinds.into_iter().find(fits).map(|k| k.0 as u32)
        };
        let made = find(Kind::empty()).and_then(|kind| {
            let info = vk::MemoryAllocateInfo::default().allocation_size(needs.size).memory_type_index(kind);
            let memory = raw.allocate_memory(&info, None).ok()?;
            let start = raw
                .bind_buffer_memory(buffer, memory, 0)
                .and_then(|_| raw.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()));
            match start {
                Ok(start) => Some((memory, start.cast::<u8>())),
                Err(_) => {
                    raw.free_memory(memory, None);
                    None
                }
            }
        });
        let Some((memory, start)) = made else {
            raw.destroy_buffer(buffer, None);
            return None;
        };
        let owned = wgpu::hal::vulkan::Buffer::from_raw_managed(buffer, memory, 0, needs.size);
        drop(hal);
        let desc = wgpu::BufferDescriptor {
            label: Some("upload"),
            size,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        };
        Some((device.create_buffer_from_hal::<wgpu::hal::api::Vulkan>(owned, &desc), start))
    }
}

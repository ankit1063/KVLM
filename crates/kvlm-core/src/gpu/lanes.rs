//! Whether this GPU deals the elements of a matrix to the lanes of a subgroup in the order that
//! matmul_lanes.wgsl expects. The driver may choose it freely, so ask: multiply two small matrices.

use super::{Gpu, shader::Kernel};

const ROWS: usize = 32;
const TOKENS: usize = 8;

/// Any numbers that differ from each other in a way no mix-up of rows, columns or tokens keeps.
fn weight(row: usize, column: usize) -> i32 {
    ((row * 7 + column * 13 + row * column * 5) % 16) as i32 - 8
}
fn input(token: usize, column: usize) -> i32 {
    ((token * 57 + column * 91 + token * column * 11) % 255) as i32 - 127
}

pub fn work(gpu: &Gpu) -> bool {
    // One block of weights: lane 4 * g + l has 16 bytes, see `deal_nibbles` in weights.rs.
    let mut codes = vec![0u32; ROWS * 4];
    for (lane, word) in (0..ROWS * 4).map(|i| (i / 4, i % 4)) {
        for j in 0..4 {
            let at = |later: usize| (weight(lane / 4 + word * 8, later * 16 + lane % 4 * 4 + j) + 8) as u32;
            codes[lane * 4 + word] |= (at(0) | at(1) << 4) << (8 * j);
        }
    }
    let mut x = vec![0u32; TOKENS * 8];
    for (token, column) in (0..TOKENS * 32).map(|i| (i / 32, i % 32)) {
        x[token * 8 + column / 4] |= (input(token, column) as u8 as u32) << (column % 4 * 8);
    }
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let buffer = |data: &[u32]| {
        wgpu::util::DeviceExt::create_buffer_init(
            &gpu.device,
            &wgpu::util::BufferInitDescriptor { label: Some("test"), contents: bytemuck::cast_slice(data), usage },
        )
    };
    // All scales are 1, for the weights as pairs of half floats.
    let bufs = [
        gpu.uniform(&[1, 0, 1, ROWS as u32, 0, 0, 0, 0]),
        buffer(&codes),
        buffer(&[0x3c00_3c00; ROWS]),
        buffer(&x),
        buffer(&[1f32.to_bits(); TOKENS]),
        buffer(&[0; ROWS * TOKENS]),
    ];
    let defs = [("TT", 1), ("PARTS", 1), ("BLOCKS", 1), ("BITS", 4), ("LANED", 1)];
    let pipeline = gpu.pipeline(Kernel::MatMulLanes, &defs);
    let entries: Vec<_> = (0..)
        .zip(&bufs)
        .map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() })
        .collect();
    let layout = pipeline.get_bind_group_layout(0);
    let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries });
    let result = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test result"),
        size: bufs[5].size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&bufs[5], 0, &result, 0, result.size());
    gpu.queue.submit([enc.finish()]);
    result.map_async(wgpu::MapMode::Read, .., |_| {});
    if gpu.wait().is_err() {
        return false;
    }
    let Ok(view) = result.get_mapped_range(..) else { return false };
    let y: &[f32] = bytemuck::cast_slice(&view);
    (0..TOKENS * ROWS).all(|i| {
        let (token, row) = (i / ROWS, i % ROWS);
        y[i] == (0..32).map(|c| weight(row, c) * input(token, c)).sum::<i32>() as f32
    })
}

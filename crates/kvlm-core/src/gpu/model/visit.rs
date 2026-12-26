//! Layers that visit the card.
//!
//! For a long prompt it pays to send the layers of the processor over to the card, one after the
//! other: a layer stays for thousands of tokens and is much faster there, trip included. The
//! visitors use the memory of the first layer that lives on the card. That one has to come back
//! at the end, which costs nothing extra, because it reads the prompt too.
//!
//! Every visitor brings its cache of the text so far, and takes home what the new tokens add.

use super::*;
use crate::cpu::{
    layers::Layers,
    matrix::{Matrix as HostMatrix, Shared},
};

/// How many layers are on their way at the same time: one gets packed while another one computes.
const LANES: usize = 2;

pub(crate) struct Visits {
    /// The residuals of all tokens of a visit.
    long: Buf,
    lanes: Vec<Lane>,
}

/// Memory for the trip of one layer.
struct Lane {
    /// Weights on their way to the card.
    out: wgpu::Buffer,
    /// Keys and values on their way back, and residuals for the drafter.
    back: wgpu::Buffer,
    /// The layer whose results are in `back`, and whether residuals follow the cache.
    waiting: Option<(usize, bool)>,
}

/// One buffer of a layer on the card, and its place in `Lane::out`.
struct Piece<'a> {
    to: &'a Buf,
    at: u64,
}

impl GpuModel {
    /// Whether layers can visit: only in the packing that the processor can write.
    pub(super) fn takes_visitors(gpu: &Gpu, layers: &[LayerWeights]) -> bool {
        let wanted = weights::Layout { bits: 4, mins: true, laned: true };
        let l = &layers[0];
        gpu.lanes && [&l.input, &l.output, &l.gate_up, &l.down].iter().all(|s| s.parts.len() == 1 && s.parts[0].0.layout == wanted)
    }

    pub(super) fn prepare_visits(gpu: &Arc<Gpu>, cfg: &ModelConfig, l: &LayerWeights) -> Visits {
        let host = |label, size, usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | if label == "visitor" { wgpu::BufferUsages::COPY_SRC } else { wgpu::BufferUsages::COPY_DST },
                mapped_at_creation: label == "visitor",
            })
        };
        let long = (VISIT_TOKENS * cfg.hidden * 4) as u64;
        let (_, bytes) = pieces(l);
        // The new part of a cache: at most this many tokens, or the whole window.
        let most = (VISIT_TOKENS.max(cfg.sliding_window + MAX_BATCH) * cfg.attn.kv_heads * cfg.attn.head_dim * 4) as u64;
        Visits {
            long: gpu.storage(MemKind::Scratch, "long residuals", long),
            lanes: (0..LANES)
                .map(|_| Lane {
                    out: host("visitor", bytes, wgpu::BufferUsages::MAP_WRITE),
                    back: host("results", most + long, wgpu::BufferUsages::MAP_READ),
                    waiting: None,
                })
                .collect(),
        }
    }

    /// The ops of a visiting layer, from residual to residual.
    pub(super) fn visit_ops(&self, kind: LayerKind, cache: &Result<Cache, Buf>) -> Vec<Op> {
        let (s, c, l) = (&self.s, &self.cfg, &self.layers[0]);
        let mut ops = vec![self.norm(None, &s.h, &l.attn_norm, None, c.norm_eps)];
        ops.extend(self.layer(l, kind, cache, 0).0);
        // Adds the output of the layer to the residual. The norm that comes with it is not needed.
        ops.push(self.norm(Some((l.down.rows, l.post_ffn.as_ref())), &s.h, &l.attn_norm, None, c.norm_eps));
        ops
    }

    pub(crate) fn can_visit(&self) -> bool {
        self.visits.is_some()
    }

    /// Take `tokens`, whose residuals are in `h`, through the layers of the processor, on the card.
    /// `residuals` gets the inputs of the layers in `wanted`. The residuals stay on the card for
    /// [`Self::continue_visit`]. `go_on` is asked before every layer; without its consent the
    /// caches are left half done, and this returns `false`.
    pub(crate) fn visit(
        &mut self,
        host: &mut Layers,
        past: usize,
        h: &[f32],
        wanted: &[usize],
        mut residuals: impl FnMut(&Layers, usize, &[f32]),
        mut go_on: impl FnMut(usize) -> bool,
    ) -> Result<bool> {
        let mut visits = self.visits.take().expect("checked before");
        let n = h.len() / self.cfg.hidden;
        assert!(n <= VISIT_TOKENS);
        self.gpu.queue.write_buffer(visits.long.raw(), 0, bytemuck::cast_slice(h));
        let mut finished = true;
        for il in 0..self.first {
            finished = go_on(il);
            if !finished {
                break;
            }
            let lane = &mut visits.lanes[il % LANES];
            self.come_home(lane, host, past, n, &mut residuals)?;
            self.send(lane, host, il)?;
            self.bring_cache(host, il, past);
            let guest = (host.layers[il].kind != LayerKind::Full) as usize;
            for start in (0..n).step_by(MAX_BATCH) {
                let size = MAX_BATCH.min(n - start);
                let head = StateHead { past: (past + start) as u32, n: size as u32, penalty: 1.0, ..Default::default() };
                self.gpu.queue.write_buffer(self.s.state.raw(), 0, bytemuck::bytes_of(&head));
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                let (at, bytes) = ((start * self.cfg.hidden * 4) as u64, (size * self.cfg.hidden * 4) as u64);
                enc.copy_buffer_to_buffer(visits.long.raw(), at, self.s.h.raw(), 0, bytes);
                let mut pass = enc.begin_compute_pass(&Default::default());
                for op in &self.graph.visits[guest] {
                    op.record(&mut pass, size as u32, self.reach as u32);
                }
                drop(pass);
                enc.copy_buffer_to_buffer(self.s.h.raw(), 0, visits.long.raw(), at, bytes);
                self.gpu.queue.submit([enc.finish()]);
            }
            // What the next layer gets, if the drafter wants to see it.
            let show = wanted.contains(&(il + 1));
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            let mut to = 0;
            for (buf, at, bytes) in self.guest_news(guest, past, n) {
                enc.copy_buffer_to_buffer(buf.raw(), at, &lane.back, to, bytes);
                to += bytes;
            }
            if show {
                enc.copy_buffer_to_buffer(visits.long.raw(), 0, &lane.back, to, (h.len() * 4) as u64);
            }
            enc.map_buffer_on_submit(&lane.back, wgpu::MapMode::Read, .., |_| {});
            self.gpu.queue.submit([enc.finish()]);
            lane.waiting = Some((il, show));
        }
        for i in 0..LANES {
            // The older one first.
            let lane = &mut visits.lanes[(self.first + i) % LANES];
            self.come_home(lane, host, past, n, &mut residuals)?;
        }
        // The layer that lives here moves back in.
        self.send(&mut visits.lanes[self.first % LANES], host, self.first)?;
        self.visits = Some(visits);
        Ok(finished)
    }

    /// Run the card's own layers on a batch of the tokens of the last visit, from `start` on.
    /// The state and the features have to be set.
    pub(crate) fn continue_visit(&self, start: usize, n: usize, sample: bool) {
        let visits = self.visits.as_ref().expect("a visit");
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let row = self.cfg.hidden as u64 * 4;
        enc.copy_buffer_to_buffer(visits.long.raw(), start as u64 * row, self.s.h.raw(), 0, n as u64 * row);
        self.record(&mut enc, Pass::Prompt { n, sample });
        self.gpu.queue.submit([enc.finish()]);
    }

    /// Pack the weights of a layer and let them replace those of the last visitor.
    fn send(&self, lane: &mut Lane, host: &Layers, il: usize) -> Result<()> {
        let (l, from) = (&self.layers[0], &host.layers[il]);
        let (pieces, bytes) = pieces(l);
        let mut view = loop {
            if let Ok(v) = lane.out.get_mapped_range_mut(..) {
                break v;
            }
            self.gpu.device.poll(wgpu::PollType::Poll)?;
            std::thread::yield_now();
        };
        let mut part = |piece: &Piece, at: usize, size: usize| {
            let start = piece.at as usize + at;
            let mut place = view.slice(start..start + size);
            // SAFETY: the view outlives its use here, and each part is only written once.
            unsafe { Shared::from_raw(place.as_raw_ptr().cast::<u8>().as_ptr(), size) }
        };
        let mut pieces_left = pieces.iter();
        let mut stack = |s: &Stack, matrices: &[&HostMatrix]| {
            let [codes, factors, wide] = std::array::from_fn(|_| pieces_left.next().expect("as listed"));
            for (m, &start) in matrices.iter().zip(&s.starts) {
                let (blocks, groups) = (m.cols / 32, m.rows / 32);
                let (at, n) = (start as usize / 32 * blocks, groups * blocks);
                let lists = [part(codes, at * 512, n * 512), part(factors, at * 64, n * 64), part(wide, at * 16, n * 16)];
                m.write_laned(&host.pool, &lists[0], &lists[1], &lists[2]);
            }
        };
        let attention: Vec<&HostMatrix> = [&from.q, &from.k, &from.v].into_iter().chain(&from.attn_gate).collect();
        stack(&l.input, &attention);
        stack(&l.output, &[&from.output]);
        stack(&l.gate_up, &[&from.gate, &from.up]);
        stack(&l.down, &[&from.down]);
        let norms = [Some(&from.attn_norm), Some(&from.ffn_norm), from.post_attn.as_ref(), from.post_ffn.as_ref(), from.qk_norm.as_ref()];
        for norm in norms.into_iter().flatten() {
            let piece = pieces_left.next().expect("as listed");
            let bytes: &[u8] = bytemuck::cast_slice(norm);
            view.slice(piece.at as usize..piece.at as usize + bytes.len()).copy_from_slice(bytes);
        }
        drop(view);
        lane.out.unmap();
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for (i, p) in pieces.iter().enumerate() {
            let end = pieces.get(i + 1).map_or(bytes, |p| p.at);
            enc.copy_buffer_to_buffer(&lane.out, p.at, p.to.raw(), 0, end - p.at);
        }
        // Free again as soon as the card has its copy.
        enc.map_buffer_on_submit(&lane.out, wgpu::MapMode::Write, .., |_| {});
        self.gpu.queue.submit([enc.finish()]);
        Ok(())
    }

    /// Bytes of keys and of values per position.
    fn entry_bytes(&self) -> [usize; 2] {
        self.kv.words(self.cfg.attn.head_dim).map(|w| w * 4 * self.cfg.attn.kv_heads)
    }

    fn guest(&self, guest: usize) -> &Cache {
        match &self.guests[guest] {
            Ok(c) => c,
            Err(_) => unreachable!("only attention layers visit"),
        }
    }

    /// The slots that `n` tokens after `past` others fill, or all of a cache that they go round in.
    fn news(slots: usize, sliding: bool, past: usize, n: usize) -> std::ops::Range<usize> {
        if sliding { 0..slots } else { past..past + n }
    }

    fn guest_news(&self, guest: usize, past: usize, n: usize) -> [(&Buf, u64, u64); 2] {
        let c = self.guest(guest);
        let slots = Self::news(c.slots, guest == 1, past, n);
        let [k, v] = self.entry_bytes();
        [(&c.k, k), (&c.v, v)].map(|(b, size)| (b, (slots.start * size) as u64, (slots.len() * size) as u64))
    }

    /// Give a visitor its cache of the first `past` tokens.
    fn bring_cache(&self, host: &Layers, il: usize, past: usize) {
        if past == 0 {
            return;
        }
        let guest = (host.layers[il].kind != LayerKind::Full) as usize;
        let c = self.guest(guest);
        let slots = 0..if guest == 1 { c.slots } else { past };
        assert!(guest == 0 || host.caches[il].slots == c.slots);
        let [k, v] = host.export_cache(il, slots, self.kv.bits());
        for (buf, data) in [(&c.k, k), (&c.v, v)] {
            self.gpu.queue.write_buffer(buf.raw(), 0, &data);
        }
    }

    /// Wait for the results of a visit and store them.
    fn come_home(
        &self,
        lane: &mut Lane,
        host: &mut Layers,
        past: usize,
        n: usize,
        residuals: &mut impl FnMut(&Layers, usize, &[f32]),
    ) -> Result<()> {
        let Some((il, show)) = lane.waiting.take() else { return Ok(()) };
        let view = loop {
            if let Ok(v) = lane.back.get_mapped_range(..) {
                break v;
            }
            self.gpu.device.poll(wgpu::PollType::Poll)?;
            std::thread::yield_now();
        };
        let sliding = host.layers[il].kind != LayerKind::Full;
        let slots = Self::news(self.guest(sliding as usize).slots, sliding, past, n);
        let [k, v] = self.entry_bytes().map(|b| b * slots.len());
        host.import_cache(il, slots, self.kv.bits(), &view[..k], &view[k..k + v]);
        if show {
            residuals(host, il + 1, bytemuck::cast_slice(&view[k + v..][..n * self.cfg.hidden * 4]));
        }
        drop(view);
        lane.back.unmap();
        Ok(())
    }
}

/// The buffers of a layer, in the order that [`GpuModel::send`] fills them.
fn pieces(l: &LayerWeights) -> (Vec<Piece<'_>>, u64) {
    let mut bufs = vec![];
    for s in [&l.input, &l.output, &l.gate_up, &l.down] {
        let m = &s.parts[0].0;
        bufs.extend([&m.codes, &m.scales, m.wide.as_ref().expect("weights with a minimum")]);
    }
    bufs.extend([&l.attn_norm, &l.ffn_norm]);
    bufs.extend(l.post_attn.iter().chain(&l.post_ffn).chain(&l.extra));
    let mut at = 0;
    let list = bufs
        .into_iter()
        .map(|to| {
            let piece = Piece { to, at };
            at += to.size();
            piece
        })
        .collect();
    (list, at)
}

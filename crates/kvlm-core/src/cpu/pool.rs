//! Threads that wait for the next piece of work without going to sleep right away.
//!
//! One word takes over a hundred short parallel steps. Waking sleeping threads for each of them
//! would cost more than some of the steps themselves.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

/// How long a thread looks for more work before it sleeps.
const PATIENCE: Duration = Duration::from_millis(3);

type Job = *const (dyn Fn(usize) + Sync);

/// Pieces of one round, packed into a word so that a thread can claim one and know in the same
/// moment that the round is still on: 24 bits for the round, 20 for the pieces, 20 for the next.
const BITS: u32 = 20;
const MASK: u64 = (1 << BITS) - 1;

struct Inner {
    ticket: AtomicU64,
    job: std::cell::UnsafeCell<Option<Job>>,
    /// Pieces of this round that are finished.
    finished: AtomicUsize,
    asleep: AtomicUsize,
    failed: AtomicBool,
    stop: AtomicBool,
}
// SAFETY: `job` is only written between rounds, and only read by a thread that has claimed a piece.
unsafe impl Sync for Inner {}
unsafe impl Send for Inner {}

pub struct Pool {
    inner: Arc<Inner>,
    threads: Vec<(Thread, Option<JoinHandle<()>>)>,
    /// One job at a time.
    lock: Mutex<()>,
}

impl Inner {
    /// Whether there is work left in this state of `ticket`.
    fn open(ticket: u64) -> bool {
        ticket & MASK < ticket >> BITS & MASK
    }

    /// Take pieces until none are left. A thread that comes too late touches nothing, so nobody
    /// has to wait for threads that the system has not let run.
    fn work(&self) {
        let mut ticket = self.ticket.load(Acquire);
        while Self::open(ticket) {
            if let Err(now) = self.ticket.compare_exchange_weak(ticket, ticket + 1, AcqRel, Acquire) {
                ticket = now;
                continue;
            }
            // SAFETY: `run` keeps the job alive until every claimed piece is finished.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                if let Some(job) = *self.job.get() {
                    (*job)((ticket & MASK) as usize);
                }
            }));
            if result.is_err() {
                self.failed.store(true, Relaxed);
            }
            self.finished.fetch_add(1, Release);
            ticket = self.ticket.load(Acquire);
        }
    }

    fn wait_for_work(&self) {
        while !self.stop.load(Relaxed) {
            self.work();
            let start = Instant::now();
            let mut spins = 0u32;
            while !Self::open(self.ticket.load(Acquire)) && !self.stop.load(Relaxed) {
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins % 256 == 0 && start.elapsed() > PATIENCE {
                    self.asleep.fetch_add(1, SeqCst);
                    while !Self::open(self.ticket.load(SeqCst)) && !self.stop.load(SeqCst) {
                        std::thread::park();
                    }
                    self.asleep.fetch_sub(1, SeqCst);
                }
            }
        }
    }
}

impl Pool {
    /// `threads` counts the calling one.
    pub fn new(threads: usize) -> Self {
        ask_for_full_speed();
        let inner = Arc::new(Inner {
            ticket: AtomicU64::new(0),
            job: std::cell::UnsafeCell::new(None),
            finished: AtomicUsize::new(0),
            asleep: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        });
        let threads = (1..threads.max(1))
            .map(|i| {
                let inner = inner.clone();
                let t = std::thread::Builder::new().name(format!("kvlm-cpu-{i}")).spawn(move || inner.wait_for_work());
                let t = t.expect("the system refuses to start a thread");
                (t.thread().clone(), Some(t))
            })
            .collect();
        Self { inner, threads, lock: Mutex::new(()) }
    }

    /// As many threads as the processor has cores. Its second threads per core add nothing to
    /// products that keep the arithmetic units or the memory busy.
    pub fn for_this_computer() -> Self {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let chosen = std::env::var("KVLM_THREADS").ok().and_then(|n| n.parse().ok());
        Self::new(chosen.unwrap_or_else(|| cores().unwrap_or(threads / 2).max(1)))
    }

    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// Call `f` with every number below `count`, spread over the threads.
    pub fn run(&self, count: usize, f: impl Fn(usize) + Sync) {
        if count <= 1 || self.threads.is_empty() {
            return (0..count).for_each(f);
        }
        let _one = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let i = &*self.inner;
        let job: &(dyn Fn(usize) + Sync) = &f;
        assert!(count as u64 <= MASK, "too many pieces");
        // SAFETY: nobody reads `job` now, and this function only returns once all are done with it.
        unsafe { *i.job.get() = Some(std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(job)) };
        i.finished.store(0, Relaxed);
        let round = (i.ticket.load(Relaxed) >> (2 * BITS)).wrapping_add(1);
        i.ticket.store(round << (2 * BITS) | (count as u64) << BITS, SeqCst);
        if i.asleep.load(SeqCst) > 0 {
            self.threads.iter().for_each(|t| t.0.unpark());
        }
        i.work();
        while i.finished.load(Acquire) < count {
            std::hint::spin_loop();
        }
        assert!(!i.failed.swap(false, Relaxed), "a computing thread failed");
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.inner.stop.store(true, SeqCst);
        for (t, handle) in &mut self.threads {
            t.unpark();
            let _ = handle.take().map(JoinHandle::join);
        }
    }
}

/// Windows takes a program without a window in front for background work, and moves it to the slow
/// cores after a few seconds. That makes products four times slower.
#[cfg(windows)]
fn ask_for_full_speed() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn SetProcessInformation(process: isize, class: i32, info: *const u32, size: u32) -> i32;
    }
    // ProcessPowerThrottling, version 1: control the execution speed, and leave it alone.
    // SAFETY: the list is as long as its size says. Older systems just refuse.
    unsafe { SetProcessInformation(GetCurrentProcess(), 4, [1u32, 1, 0].as_ptr(), 12) };
}
#[cfg(not(windows))]
fn ask_for_full_speed() {}

/// The number of processor cores, if the system tells.
#[cfg(windows)]
fn cores() -> Option<usize> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(relation: u32, out: *mut u8, len: *mut u32) -> i32;
    }
    let mut len = 0u32;
    // SAFETY: the first call only asks for the length, the second fills that many bytes.
    let info = unsafe {
        GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut len);
        let mut info = vec![0u8; len as usize];
        (GetLogicalProcessorInformationEx(0, info.as_mut_ptr(), &mut len) != 0).then_some(info)?
    };
    // One record per core. Its length is in the second word.
    let (mut at, mut n) = (0, 0);
    while let Some(size) = info.get(at + 4..at + 8) {
        at += u32::from_le_bytes(size.try_into().ok()?).max(8) as usize;
        n += 1;
    }
    (n > 0).then_some(n)
}
#[cfg(not(windows))]
fn cores() -> Option<usize> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_piece_runs_once() {
        let pool = Pool::new(5);
        for round in 0..300 {
            let hits: Vec<AtomicUsize> = (0..round % 40).map(|_| AtomicUsize::new(0)).collect();
            pool.run(hits.len(), |i| _ = hits[i].fetch_add(1, Relaxed));
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
            if round % 100 == 0 {
                std::thread::sleep(PATIENCE * 3);
            }
        }
    }
}

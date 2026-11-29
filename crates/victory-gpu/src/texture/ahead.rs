//! First uploads of textures picked by index on a copy queue of their own
//! (`VICTORY_UPLOAD_AHEAD`): read, detiled and copied by threads of ours as
//! soon as the texture pass has made them, and the slots that wait for them
//! shown when the copy has run. Recorded into the pass's list, as every other
//! upload is, the copy ran with the frame that needs it, so a slot that shows
//! its texture only after its upload ([`crate::descriptor::host::show_after`])
//! was black or grey in that frame, and in the next.
//!
//! Only a texture that no list has used is taken: made in the last second,
//! in the common state, and never asked for an upload before
//! ([`crate::resource::HostTexture::ahead`]). It stays in the common state
//! (a copy queue's copies leave it there), from which the card's shaders read
//! it as any texture.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Staging;
use crate::object::This;
use crate::resource::HostTexture;

/// [`HostTexture::ahead`]: no upload was asked for yet; one is on its way
/// here; it has run; one was recorded into a list.
pub(crate) const NONE: u8 = 0;
const PENDING: u8 = 1;
pub(crate) const DONE: u8 = 2;
pub(crate) const LISTED: u8 = 3;

/// Bytes of title memory on their way at most: past it uploads go into the
/// lists, as before.
const MOST: u64 = 256 << 20;
/// Bytes and textures of one copy-queue group submission at most (up to 12
/// same-zone textures / 3 MiB per `ExecuteCommandLists` + `Signal` finishes in
/// <0.5 ms on the copy queue so `flip_now()` exposes groups immediately and any
/// synchronous bake wait sees sub-millisecond tail latency).
const BATCH: (u64, usize) = (3 << 20, 12);

/// Whether it is on (`VICTORY_UPLOAD_AHEAD`; off).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_UPLOAD_AHEAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_AHEAD").is_some_and(|v| v != "0"))
}

/// Pooled staging slice carrying `texstore` prefill mips `0..levels` for an
/// async `ahead` copy-queue upload (0 per-texture `CreateCommittedResource`).
struct PrefillStaged {
    _piece: Option<crate::pool::StagingPiece>,
    buffer: ID3D12Resource,
    base: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    levels: u32,
}

// SAFETY: `ID3D12Resource` is free-threaded and `StagingPiece` returns to a
// mutex-guarded pool on drop after GPU copy fence completion.
unsafe impl Send for PrefillStaged {}

/// An upload on its way.
pub(crate) struct Job {
    staging: Arc<Staging>,
    copy: Arc<HostTexture>,
    resource: usize,
    asked: std::time::Instant,
    /// Optional `texstore` mip-0..levels blob to load & copy asynchronously on
    /// the copy queue (eliminates disk reads on `victory-list` and unpooled
    /// upload buffers on `victory-submit`).
    prefill: Mutex<Option<(u32, crate::texstore::BlobRef)>>,
    prefill_staged: Mutex<Option<PrefillStaged>>,
    /// What to do when it has run; `None`: it has.
    then: Mutex<Option<Vec<Box<dyn FnOnce() + Send>>>>,
}

impl Job {
    /// Calls `f` when the copy has run: now if it has.
    pub(crate) fn then(&self, f: impl FnOnce() + Send + 'static) {
        let mut then = self.then.lock().unwrap_or_else(|e| e.into_inner());
        match then.as_mut() {
            Some(then) => then.push(Box::new(f)),
            None => {
                drop(then);
                f();
            }
        }
    }
}

/// What a texture asked for here gets.
pub(crate) enum Taken {
    /// A job of its own, to be [`send`] once what follows it is added.
    New(Arc<Job>),
    /// One already on its way, or that has run.
    Known(Arc<Job>),
}

static QUEUE: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Those on their way, by host copy ([`HostTexture::serial`]).
static ON_THEIR_WAY: Mutex<Vec<(u64, Arc<Job>)>> = Mutex::new(Vec::new());
static LANDED: Condvar = Condvar::new();
static BYTES: AtomicU64 = AtomicU64::new(0);
/// Since the start: uploads, bytes, microseconds from the asking until the
/// copy had run, the longest; askings turned down; waits of lists.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Takes the first upload of `resource`'s levels from `first` on, `there` of
/// whose bytes are mapped (`u64::MAX`: not known). `None`: the list's.
pub(crate) fn take(resource: This, first: u32, there: u64) -> Option<Taken> {
    if on() { claim(resource, first, there) } else { None }
}

fn claim(resource: This, first: u32, there: u64) -> Option<Taken> {
    workers()?;
    let turned_down = || {
        STATS[4].fetch_add(1, Relaxed);
        None
    };
    let copy = crate::resource::host_copy(resource)?;
    if copy.ahead.load(Relaxed) == PENDING {
        let way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        return way.iter().find(|(serial, _)| *serial == copy.serial).map(|(_, job)| Taken::Known(job.clone()));
    }
    // (`VICTORY_RESIDENCY=1`: `ahead` staging pieces are ephemeral and recycle
    // every 250 ms out of `pool::STAGING`. Keep >= 64 MiB unless commit is
    // dangerously low (< 768 MiB) so driving never spirals into synchronous
    // direct-list fallback staging spikes.)
    let most = if crate::residency::available_commit().is_some_and(|c| c < 768 << 20) {
        32 << 20
    } else if crate::residency::critical_commit() {
        64 << 20
    } else if crate::residency::pressured() {
        96 << 20
    } else if crate::residency::limited_host_ram() {
        160 << 20
    } else {
        MOST
    };
    let never_uploaded = copy.uploaded_after.load(Relaxed) == u64::MAX;
    if !crate::residency::admit_texture_pass(false)
        || BYTES.load(Relaxed) >= most
        || copy.flags() & 0x7 != 0
        || copy.state.load(Relaxed) != 0
        || copy.tiled.is_some()
        || copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some()
        || (!crate::pool::fresh(&copy.texture) && !never_uploaded)
        || super::host_wrote(resource as usize)
        || crate::resource::alias_of(resource).is_some()
    {
        return turned_down();
    }
    if copy.ahead.compare_exchange(NONE, PENDING, Relaxed, Relaxed).is_err() {
        return turned_down();
    }
    let _ = crate::residency::take_staging_deferred();
    // Clamp `first` down to `prefill.levels` so `[0..levels)` and `[first..mips)`
    // never leave an unuploaded mip gap full of recycled VRAM.
    let first = copy
        .prefill
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(first, |&(levels, _)| first.min(levels));
    super::PICKING.set(Some(there));
    let staging = super::staging(resource, &copy, first);
    super::PICKING.set(None);
    let _ = crate::residency::take_staging_deferred();
    let Some(staging) = staging else {
        // Transient staging deferral: leave `NONE` so later retries can still
        // take the fast copy-queue path instead of permanently poisoning it.
        copy.ahead.store(NONE, Relaxed);
        return turned_down();
    };
    if staging.on_demand || staging.first < staging.level0 || staging.uploaded.load(Relaxed) || !staging.once.load(Relaxed) {
        copy.ahead.store(LISTED, Relaxed);
        return turned_down();
    }
    if super::no_wait() && super::fill_unlocked() {
        staging.expected.store(if there == u64::MAX { super::mapped_bytes(staging.memory, staging.read) } else { there }, Relaxed);
    }
    let prefill = copy.prefill.lock().unwrap_or_else(|e| e.into_inner()).take();
    let job = Arc::new(Job {
        staging,
        copy,
        resource: resource as usize,
        asked: std::time::Instant::now(),
        prefill: Mutex::new(prefill),
        prefill_staged: Mutex::new(None),
        then: Mutex::new(Some(Vec::new())),
    });
    BYTES.fetch_add(job.staging.read as u64, Relaxed);
    ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner()).push((job.copy.serial, job.clone()));
    Some(Taken::New(job))
}

/// Sends a job of [`take`] on its way.
pub(crate) fn send(job: &Arc<Job>) {
    QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).push_back(job.clone());
    QUEUE.1.notify_one();
}

impl Job {
    /// Title memory `(address, bytes)` covered by this upload job.
    pub(crate) fn memory(&self) -> (usize, usize) {
        self.staging.memory()
    }

    pub(crate) fn last_print(&self) -> u64 {
        self.staging.last_print.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// A list is about to record an upload into `copy`: one on its way here runs
/// first, and no other is taken after it.
pub(crate) fn listed(copy: &HostTexture) {
    if copy.ahead.compare_exchange(NONE, LISTED, Relaxed, Relaxed) != Err(PENDING) {
        return;
    }
    STATS[5].fetch_add(1, Relaxed);
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    while way.iter().any(|(serial, _)| *serial == copy.serial) && started.elapsed().as_millis() < 1000 {
        way = LANDED.wait_timeout(way, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The copy queue and its threads, made on first use.
fn workers() -> Option<&'static ID3D12CommandQueue> {
    /// Free-threaded.
    struct Queue(ID3D12CommandQueue);
    // SAFETY: a command queue is free-threaded.
    unsafe impl Send for Queue {}
    // SAFETY: as above.
    unsafe impl Sync for Queue {}
    static WORKERS: OnceLock<Option<Queue>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain object creation.
            let queue: ID3D12CommandQueue = unsafe {
                host.device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?
            };
            let count = std::env::var("VICTORY_AHEAD_THREADS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(4)
                .clamp(1, 8);
            for n in 0..count {
                let worker = Worker::new(&host.device, queue.clone()).ok()?;
                std::thread::Builder::new()
                    .name(format!("uploads ahead {n}"))
                    .spawn(move || worker.work())
                    .ok()?;
            }
            Some(Queue(queue))
        })
        .as_ref()
        .map(|q| &q.0)
}

struct WorkerSlot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence_value: u64,
    jobs: Vec<Arc<Job>>,
}

struct Worker {
    queue: ID3D12CommandQueue,
    slots: [WorkerSlot; 2],
    fence: ID3D12Fence,
}

// SAFETY: a worker's objects are its thread's own; the queue is free-threaded.
unsafe impl Send for Worker {}

impl Worker {
    fn new(device: &ID3D12Device, queue: ID3D12CommandQueue) -> windows::core::Result<Worker> {
        let make_slot = || -> windows::core::Result<WorkerSlot> {
            // SAFETY: plain object creation.
            unsafe {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.Close()?;
                Ok(WorkerSlot { allocator, list, fence_value: 0, jobs: Vec::new() })
            }
        };
        let slot0 = make_slot()?;
        let slot1 = make_slot()?;
        // SAFETY: plain object creation.
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        Ok(Worker { queue, slots: [slot0, slot1], fence })
    }

    fn drain_slot(&mut self, idx: usize) {
        let fv = self.slots[idx].fence_value;
        if fv != 0 {
            // SAFETY: valid fence handle; wait until this slot's copy completed.
            let _ = unsafe {
                self.fence.SetEventOnCompletion(fv, windows::Win32::Foundation::HANDLE::default())
            };
            self.slots[idx].fence_value = 0;
        }
        let done = std::mem::take(&mut self.slots[idx].jobs);
        if !done.is_empty() {
            finish(done);
        }
    }

    fn work(mut self) {
        let mut value = 0u64;
        let mut cur = 0usize;
        loop {
            // Reclaim any already-finished opposite slot before blocking.
            let other = cur ^ 1;
            if self.slots[other].fence_value != 0 {
                // SAFETY: valid fence query.
                let completed = unsafe { self.fence.GetCompletedValue() };
                if completed >= self.slots[other].fence_value {
                    self.drain_slot(other);
                }
            }
            let mut jobs = Vec::new();
            {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                while queue.is_empty() {
                    // Drain any in-flight batches before sleeping so flips fire immediately.
                    if self.slots[0].fence_value != 0 || self.slots[1].fence_value != 0 {
                        drop(queue);
                        self.drain_slot(other);
                        self.drain_slot(cur);
                        queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                        if !queue.is_empty() {
                            break;
                        }
                    }
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
                // Zone-grouped batching: pop the front job and pull same-zone
                // neighbors (matching 16 MiB title-memory region `memory >> 24`)
                // from the front window so copy-queue submissions upload
                // coherent city-zone texture clusters together.
                let mut bytes = 0u64;
                if let Some(first) = queue.pop_front() {
                    let zone = (first.staging.memory as u64) >> 24;
                    bytes += first.staging.read as u64;
                    jobs.push(first);
                    let scan = queue.len().min(48);
                    let mut idx = 0usize;
                    let mut scanned = 0usize;
                    while scanned < scan && idx < queue.len() && bytes < BATCH.0 && jobs.len() < BATCH.1 {
                        scanned += 1;
                        if ((queue[idx].staging.memory as u64) >> 24) == zone {
                            if let Some(job) = queue.remove(idx) {
                                bytes += job.staging.read as u64;
                                jobs.push(job);
                                continue;
                            }
                        }
                        idx += 1;
                    }
                    while bytes < BATCH.0 && jobs.len() < BATCH.1
                        && let Some(job) = queue.pop_front()
                    {
                        bytes += job.staging.read as u64;
                        jobs.push(job);
                    }
                }
            }
            // Refresh/detile + load any `texstore` mip-0 prefills off-thread
            // while the opposite copy-queue slot executes on the GPU!
            for job in &jobs {
                job.staging.refresh();
                job.prepare_prefill();
            }
            // Re-poll the opposite slot right after CPU detiling (typically 2-8 ms)
            // so completed GPU copies fire `flip_now()` in the SAME frame instead
            // of waiting an extra batch (~1.8 frames).
            if self.slots[other].fence_value != 0 {
                // SAFETY: valid fence query.
                let completed = unsafe { self.fence.GetCompletedValue() };
                if completed >= self.slots[other].fence_value {
                    self.drain_slot(other);
                }
            }
            // Ensure `cur` slot is free before resetting its allocator/list.
            self.drain_slot(cur);
            value += 1;
            if let Err(e) = self.submit_slot(cur, &jobs, value) {
                tracing::warn!(error = %e, "uploads ahead did not run");
                finish(jobs);
            } else {
                self.slots[cur].fence_value = value;
                self.slots[cur].jobs = jobs;
                cur ^= 1;
            }
        }
    }

    fn submit_slot(&self, idx: usize, jobs: &[Arc<Job>], value: u64) -> windows::core::Result<()> {
        let slot = &self.slots[idx];
        // SAFETY: this worker's allocator and list, whose last submission has
        // finished (`drain_slot`); `jobs` stays stored in `slot.jobs` until `drain_slot`.
        unsafe {
            slot.allocator.Reset()?;
            slot.list.Reset(&slot.allocator, None)?;
            for job in jobs {
                job.record(&slot.list);
            }
            slot.list.Close()?;
            if let Some(host) = crate::host::made_host() {
                host.wait_residency_on(&self.queue);
            }
            self.queue.ExecuteCommandLists(&[Some(slot.list.cast()?)]);
            self.queue.Signal(&self.fence, value)?;
        }
        Ok(())
    }
}

impl Job {
    /// Loads any queued `texstore` mip-0..levels blob off-thread (from the
    /// sequential zone pack file) and copies it into a pooled `STAGING` slice.
    fn prepare_prefill(&self) {
        let Some((levels, loc)) = self.prefill.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some((footprints, total)) = super::prefill_footprints(&host.device, &self.copy.texture, levels) else {
            return;
        };
        let Some(bytes) = crate::texstore::load(loc) else {
            return;
        };
        if total as usize > bytes.len() {
            return;
        }
        let (piece, buffer, base, data) = match crate::pool::staging_for(host, total, false) {
            Some((p, b, off, ptr, _)) => (Some(p), b, off, ptr),
            None => match host.upload_buffer(total) {
                Some((b, ptr)) => (None, b, 0, ptr),
                None => return,
            },
        };
        // SAFETY: the staging slice holds at least `total` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, total as usize) };
        *self.prefill_staged.lock().unwrap_or_else(|e| e.into_inner()) = Some(PrefillStaged {
            _piece: piece,
            buffer,
            base,
            footprints,
            levels,
        });
    }

    /// # Safety
    /// `list` is an open copy list, and the job lives until it has run.
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let (s, texture) = (&self.staging, &self.copy.texture);
        if let Some(p) = self.prefill_staged.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            for (i, footprint) in p.footprints.iter().enumerate() {
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    // SAFETY: a borrowed pointer the location never releases.
                    pResource: unsafe { std::mem::transmute_copy(texture) },
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    // SAFETY: as above.
                    pResource: unsafe { std::mem::transmute_copy(&p.buffer) },
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: p.base + footprint.Offset,
                            ..*footprint
                        },
                    },
                };
                // SAFETY: the caller's.
                unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
            }
        }
        for (i, footprint) in s.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: s.first - s.level0 + i as u32 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&s.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: s.base + footprint.Offset, ..*footprint },
                },
            };
            // SAFETY: the caller's.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

/// The jobs' copies have run.
fn finish(jobs: Vec<Arc<Job>>) {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let mut ready_jobs = Vec::with_capacity(jobs.len());
    for job in &jobs {
        let short_zero = job.staging.short_zero.load(Acquire);
        let prefilled_levels = if let Some(prefill) = job.prefill_staged.lock().unwrap_or_else(|e| e.into_inner()).take() {
            if !short_zero {
                job.copy.prefilled.store(prefill.levels, Release);
                crate::texstore::PREFILLED.fetch_add(1, Relaxed);
                crate::texlate::whole(job.resource);
                prefill.levels
            } else {
                0
            }
        } else {
            job.copy.prefilled.load(Acquire)
        };
        BYTES.fetch_sub(job.staging.read as u64, Relaxed);
        if short_zero {
            // Transient `got == 0` remap read: leave neutral/kept view in place
            // and reset `ahead = NONE` so `read_short` retries cleanly instead
            // of flashing solid black onto live slots!
            job.staging.dirty.store(true, Relaxed);
            job.copy.ahead.store(NONE, Release);
            continue;
        }
        job.staging.uploaded.store(true, Relaxed);
        job.staging.dirty.store(false, Relaxed);
        job.staging.note_held();
        let covered = if prefilled_levels >= job.staging.first { 0 } else { job.staging.first };
        job.copy.uploaded_from.fetch_min(covered, Release);
        job.copy.uploaded_after.store(0, Release);
        job.copy.ahead.store(DONE, Release);
        if (job.staging.first == job.staging.level0 || prefilled_levels >= job.staging.first)
            && job.copy.grown.swap(false, Relaxed)
        {
            crate::descriptor::host::levels_changed(job.staging.memory as u64);
        }
        ready_jobs.push(job);
    }
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        way.retain(|(serial, _)| !jobs.iter().any(|job| job.copy.serial == *serial));
        LANDED.notify_all();
    }
    for job in ready_jobs {
        let us = job.asked.elapsed().as_micros() as u64;
        let n = STATS[0].fetch_add(1, Relaxed) + 1;
        let bytes = STATS[1].fetch_add(job.staging.read as u64, Relaxed) + job.staging.read as u64;
        let all = STATS[2].fetch_add(us, Relaxed) + us;
        let most = STATS[3].fetch_max(us, Relaxed).max(us);
        if n == 1 || n.is_multiple_of(5000) {
            tracing::info!(
                "textures uploaded ahead of the lists (VICTORY_UPLOAD_AHEAD=1), since the start: {n}, {} MB, {:.1} ms from the asking until they were there, the longest {:.0}; {} turned down, {} waited for by lists",
                bytes >> 20,
                all as f64 / n as f64 / 1e3,
                most as f64 / 1e3,
                STATS[4].load(Relaxed),
                STATS[5].load(Relaxed)
            );
        }
        let then = job.then.lock().unwrap_or_else(|e| e.into_inner()).take();
        for f in then.into_iter().flatten() {
            f();
        }
    }
    crate::descriptor::host::flip_now();
}

/// Whether `resource`'s host copy was filled here: no list still brings what
/// it shows.
#[cfg(test)]
pub(crate) fn there(resource: This) -> bool {
    crate::resource::made_copy(resource).is_some_and(|copy| copy.ahead.load(Relaxed) == DONE)
}

/// The state of [`HostTexture::ahead`] of a new host copy.
pub(crate) fn fresh() -> AtomicU8 {
    AtomicU8::new(NONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The texels of a placed texture arrive by the copy queue, all levels of
    /// them, and what waits for them is called then; a second asking finds the
    /// first on its way, and a later one is the list's.
    #[test]
    fn a_placed_texture_is_filled_ahead_of_the_lists() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(host) = crate::host::host() else { return };
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 13 + i / 509) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        assert!(!there(texture));
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let (told, heard) = std::sync::mpsc::channel();
        let also = told.clone();
        let Some(Taken::Known(same)) = claim(texture, 0, u64::MAX) else { panic!("not known") };
        assert!(Arc::ptr_eq(&job, &same));
        job.then(move || told.send(1).unwrap());
        same.then(move || also.send(2).unwrap());
        send(&job);
        let wait = std::time::Duration::from_secs(20);
        assert_eq!((heard.recv_timeout(wait), heard.recv_timeout(wait)), (Ok(1), Ok(2)));
        assert!(there(texture) && claim(texture, 0, u64::MAX).is_none());
        // Level 0 as the card has it, and as the layout says.
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (1024usize, 64usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: the memory above.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                Width: 256,
                Height: 256,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list, live resources; the mapping spans the buffer.
        unsafe {
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.close();
            host.execute(&[&list]);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            assert!(seen == expected.as_slice(), "level 0's blocks");
            back.Unmap(0, None);
        }
    }
}

//! A host list's D3D12 list, with barrier calls joined
//! (`VICTORY_JOIN_BARRIERS=1`; off by default; A/B-able with
//! `VICTORY_AB=<s>,VICTORY_JOIN_BARRIERS`).
//!
//! The state changes the host asks for (`crate::list::ensure_state`, the
//! aliasing before a texture's first upload) and the title's own barriers
//! wait here instead of going to the list at once; they go, in the order
//! they were asked for, in one call, at the next use of the list for
//! anything else. Every use goes through [`Rec`]'s `Deref`, so nothing is
//! recorded before a barrier asked for earlier. In a replay of capture
//! replay5 joining the calls that had no work between them saved 2.4 ms of
//! 79.5 (2,490 calls joined, 1,619 of them a texture's state change after
//! its upload followed by the next texture's aliasing).

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether barriers are held now (`VICTORY_JOIN_BARRIERS=1`, or its phase
/// of `VICTORY_AB`).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_BARRIERS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_BARRIERS").is_some_and(|v| v == "1"))
}

/// Barriers held. Their resources are borrowed: the list's states hold the
/// textures (`HostList::transition`), and the title's barriers name what
/// the title keeps alive until the list has run.
struct Held {
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
    keys: BarrierKeys,
    has_global_uav: bool,
    pending_global: Option<D3D12_GLOBAL_BARRIER>,
}

/// Index only the resource identities that the original `named` check
/// considered. A small batch needs no heap allocation for its keys; a long
/// batch avoids repeated scans. Keys never change the recording order.
struct BarrierKeys {
    inline: [usize; 32],
    used: usize,
    indexed: bool,
    large: HashSet<usize>,
}

impl BarrierKeys {
    fn new() -> Self {
        Self { inline: [0; 32], used: 0, indexed: false, large: HashSet::new() }
    }

    fn contains(&self, key: usize) -> bool {
        if self.indexed {
            self.large.contains(&key)
        } else {
            self.inline[..self.used].contains(&key)
        }
    }

    fn add(&mut self, key: usize) {
        if self.indexed {
            self.large.insert(key);
        } else if !self.inline[..self.used].contains(&key) {
            if self.used < self.inline.len() {
                self.inline[self.used] = key;
                self.used += 1;
            } else {
                self.large.extend(self.inline);
                self.large.insert(key);
                self.indexed = true;
            }
        }
    }

    fn clear(&mut self) {
        self.used = 0;
        self.indexed = false;
        self.large.clear();
    }
}

impl Held {
    fn clear(&mut self) {
        self.barriers.clear();
        self.keys.clear();
        self.has_global_uav = false;
        self.pending_global = None;
    }
}

#[inline]
fn merge_sync(a: D3D12_BARRIER_SYNC, b: D3D12_BARRIER_SYNC) -> D3D12_BARRIER_SYNC {
    if a == D3D12_BARRIER_SYNC_ALL || b == D3D12_BARRIER_SYNC_ALL {
        D3D12_BARRIER_SYNC_ALL
    } else {
        D3D12_BARRIER_SYNC(a.0 | b.0)
    }
}

#[inline]
fn merge_access(a: D3D12_BARRIER_ACCESS, b: D3D12_BARRIER_ACCESS) -> D3D12_BARRIER_ACCESS {
    if a == D3D12_BARRIER_ACCESS_NO_ACCESS {
        b
    } else if b == D3D12_BARRIER_ACCESS_NO_ACCESS {
        a
    } else if a == D3D12_BARRIER_ACCESS_COMMON || b == D3D12_BARRIER_ACCESS_COMMON {
        D3D12_BARRIER_ACCESS_COMMON
    } else {
        D3D12_BARRIER_ACCESS(a.0 | b.0)
    }
}

/// Ensures a `D3D12_GLOBAL_BARRIER` satisfies the D3D12 Enhanced Barriers spec:
/// `D3D12_BARRIER_ACCESS_COMMON` is only legal on a global barrier when paired
/// with `SYNC_ALL` + `ACCESS_COMMON` on both sides (otherwise `Close()` fails
/// with `E_INVALIDARG`).
#[inline]
fn sanitize_global(gb: D3D12_GLOBAL_BARRIER) -> D3D12_GLOBAL_BARRIER {
    if gb.AccessBefore == D3D12_BARRIER_ACCESS_COMMON || gb.AccessAfter == D3D12_BARRIER_ACCESS_COMMON {
        D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_ALL,
            SyncAfter: D3D12_BARRIER_SYNC_ALL,
            AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
            AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
        }
    } else {
        gb
    }
}

// SAFETY: borrowed interface pointers of free-threaded objects.
unsafe impl Send for Held {}

/// Since the last frame-rate line: barrier calls asked for while held, and
/// calls made of them.
pub(crate) static STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) struct Rec {
    list: ID3D12GraphicsCommandList,
    /// Cached `ID3D12GraphicsCommandList7` queried once at creation (avoids
    /// per-barrier COM `QueryInterface` + `Release` on RDNA 4 Enhanced Barriers).
    list7: Option<ID3D12GraphicsCommandList7>,
    any: AtomicBool,
    held: Mutex<Held>,
}

impl Rec {
    pub(crate) fn new(list: ID3D12GraphicsCommandList) -> Self {
        use windows::core::Interface;
        let list7 = list.cast::<ID3D12GraphicsCommandList7>().ok();
        Self {
            list,
            list7,
            any: AtomicBool::new(false),
            held: Mutex::new(Held {
                barriers: Vec::new(),
                keys: BarrierKeys::new(),
                has_global_uav: false,
                pending_global: None,
            }),
        }
    }

    /// Raw command list WITHOUT flushing pending barriers: safe ONLY for pure
    /// D3D12 state-setting calls (`Set*Root*`, `SetPipelineState`, `IASet*`,
    /// `OMSet*`, `RSSet*`), allowing consecutive stage/target/depth transitions
    /// to coalesce into one `ResourceBarrier` call before `Draw`/`Dispatch`.
    #[inline(always)]
    pub(crate) fn raw(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// Flushes any held legacy or Enhanced Barriers before executing commands
    /// through cached secondary interfaces (such as `ID3D12GraphicsCommandList6::DispatchMesh`).
    #[inline(always)]
    pub(crate) fn flush_pending(&self) {
        if self.any.load(Relaxed) {
            self.flush();
        }
    }

    /// Records `barriers` now, or holds them for the next use of the list.
    ///
    /// # Safety
    /// As `ResourceBarrier`'s: an open list, live resources.
    pub(crate) unsafe fn barriers(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if barriers.is_empty() {
            return;
        }
        if !on() {
            // (What was held while it was on goes first.)
            if self.any.load(Relaxed) {
                self.flush();
            }
            // SAFETY: the caller's.
            unsafe { self.list.ResourceBarrier(barriers) };
            return;
        }
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        // Preserve strict barrier order: if a pending Enhanced Global barrier
        // was recorded earlier, flush it before queuing new legacy transitions
        // (and likewise if any incoming resource conflicts with held keys).
        if held.pending_global.is_some()
            || barriers
                .iter()
                .flat_map(named)
                .flatten()
                .any(|r| held.keys.contains(r))
        {
            // SAFETY: as in `flush`.
            unsafe { self.emit_held(&mut held) };
        }
        // SAFETY: a plain copy of the descriptions; nothing is released
        // through them (their pointers are borrowed, `ManuallyDrop`).
        for barrier in barriers {
            // Deduplicate consecutive global UAV barriers (NULL resource).
            if barrier.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV
                && unsafe { barrier.Anonymous.UAV.pResource.is_none() }
            {
                if held.has_global_uav {
                    continue;
                }
                held.has_global_uav = true;
            }
            for key in named(barrier).into_iter().flatten() {
                held.keys.add(key);
            }
            held.barriers.push(unsafe { std::ptr::read(barrier) });
        }
        STATS[0].fetch_add(1, Relaxed);
        self.any.store(true, Relaxed);
    }

    /// Records or coalesces an Enhanced `D3D12_GLOBAL_BARRIER`. Consecutive
    /// global barriers with no intervening GPU work coalesce into one
    /// `list7.Barrier` call by widening their Sync/Access scopes, and flush
    /// together with held texture barriers right before GPU execution. Returns
    /// `false` if the host device does not support Enhanced Barriers.
    ///
    /// # Safety
    /// An open command list.
    pub(crate) unsafe fn global_barrier(&self, barrier: D3D12_GLOBAL_BARRIER) -> bool {
        static ENHANCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let supported = *ENHANCED.get_or_init(|| {
            let Some(host) = crate::host::host() else {
                return false;
            };
            let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            // SAFETY: plain feature query on live device.
            let ok = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut o).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                )
            };
            ok.is_ok() && o.EnhancedBarriersSupported.as_bool()
        });
        if !supported {
            return false;
        }
        let Some(list7) = &self.list7 else {
            return false;
        };
        let barrier = sanitize_global(barrier);
        if !on() {
            if self.any.load(Relaxed) {
                self.flush();
            }
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: &barrier,
                },
            };
            // SAFETY: an open list7 and live stack barrier descriptor.
            unsafe { list7.Barrier(&[group]) };
            return true;
        }
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        held.pending_global = Some(match held.pending_global {
            Some(prev) => sanitize_global(D3D12_GLOBAL_BARRIER {
                SyncBefore: merge_sync(prev.SyncBefore, barrier.SyncBefore),
                SyncAfter: merge_sync(prev.SyncAfter, barrier.SyncAfter),
                AccessBefore: merge_access(prev.AccessBefore, barrier.AccessBefore),
                AccessAfter: merge_access(prev.AccessAfter, barrier.AccessAfter),
            }),
            None => barrier,
        });
        STATS[0].fetch_add(1, Relaxed);
        self.any.store(true, Relaxed);
        true
    }

    /// Emits any held legacy and/or Enhanced Global barriers in one batch each.
    ///
    /// # Safety
    /// An open command list with live resources.
    unsafe fn emit_held(&self, held: &mut Held) {
        if !held.barriers.is_empty() {
            // SAFETY: the barriers were asked for on this open list, in order;
            // their resources are alive (`Held`).
            unsafe { self.list.ResourceBarrier(&held.barriers) };
            STATS[1].fetch_add(1, Relaxed);
        }
        if let Some(gb) = held.pending_global.take()
            && let Some(list7) = &self.list7
        {
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: &gb,
                },
            };
            // SAFETY: an open list7 and live stack barrier descriptor.
            unsafe { list7.Barrier(&[group]) };
            STATS[1].fetch_add(1, Relaxed);
        }
        held.clear();
    }

    /// What is held goes to the list, in one call.
    fn flush(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        self.any.store(false, Relaxed);
        if held.barriers.is_empty() && held.pending_global.is_none() {
            return;
        }
        // SAFETY: the barriers were asked for on this open list, in order.
        unsafe { self.emit_held(&mut held) };
    }
}

/// The resources a state change, UAV barrier, or aliasing names (their interface pointers).
fn named(b: &D3D12_RESOURCE_BARRIER) -> [Option<usize>; 2] {
    let raw = |p: Option<&ID3D12Resource>| p.map(|r| windows::core::Interface::as_raw(r) as usize);
    // SAFETY: the union's member is the one `Type` says; pointer reads only.
    unsafe {
        match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => [raw(b.Anonymous.Transition.pResource.as_ref()), None],
            D3D12_RESOURCE_BARRIER_TYPE_UAV => [raw(b.Anonymous.UAV.pResource.as_ref()), None],
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => [
                raw(b.Anonymous.Aliasing.pResourceBefore.as_ref()),
                raw(b.Anonymous.Aliasing.pResourceAfter.as_ref()),
            ],
            _ => [None, None],
        }
    }
}

impl std::ops::Deref for Rec {
    type Target = ID3D12GraphicsCommandList;

    /// The list, with what is held recorded first.
    fn deref(&self) -> &ID3D12GraphicsCommandList {
        if self.any.load(Relaxed) {
            self.flush();
        }
        &self.list
    }
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    if asked > 0.0 {
        tracing::info!(
            "barrier calls per frame (VICTORY_JOIN_BARRIERS): {asked:.0} asked for, {made:.0} made of them"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3d12_global_barrier_validation() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let cases: [(&str, D3D12_GLOBAL_BARRIER); 10] = [
            ("all_common", D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }),
            ("placed_all_gb_common", D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            }),
            ("placed_all_gb_writes", D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_ALL_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0),
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0),
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            }),
            ("placed_all_gb_sync_all_writes", D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0),
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            }),
            ("placed_after_gb", D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COPY,
                SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                AccessAfter: D3D12_BARRIER_ACCESS_CONSTANT_BUFFER,
            }),
            ("merged_placed", D3D12_GLOBAL_BARRIER {
                SyncBefore: merge_sync(D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY),
                SyncAfter: merge_sync(D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_ALL_SHADING),
                AccessBefore: merge_access(D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST),
                AccessAfter: merge_access(D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_CONSTANT_BUFFER),
            }),
            ("merged_uav_and_all", D3D12_GLOBAL_BARRIER {
                SyncBefore: merge_sync(D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_SYNC_ALL),
                SyncAfter: merge_sync(D3D12_BARRIER_SYNC_NON_PIXEL_SHADING, D3D12_BARRIER_SYNC_COPY),
                AccessBefore: merge_access(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COMMON),
                AccessAfter: merge_access(D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_COPY_SOURCE),
            }),
            ("merged_uav_and_vb", D3D12_GLOBAL_BARRIER {
                SyncBefore: merge_sync(D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_SYNC_COPY),
                SyncAfter: merge_sync(
                    D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_VERTEX_SHADING.0 | D3D12_BARRIER_SYNC_ALL_SHADING.0),
                    D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                ),
                AccessBefore: merge_access(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COPY_DEST),
                AccessAfter: merge_access(
                    D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0),
                    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                ),
            }),
            ("write_to_common_narrow", D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(
                    D3D12_BARRIER_SYNC_ALL_SHADING.0
                        | D3D12_BARRIER_SYNC_COPY.0
                        | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
                        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0,
                ),
                SyncAfter: D3D12_BARRIER_SYNC(
                    D3D12_BARRIER_SYNC_VERTEX_SHADING.0
                        | D3D12_BARRIER_SYNC_ALL_SHADING.0
                        | D3D12_BARRIER_SYNC_INDEX_INPUT.0
                        | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0
                        | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
                        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
                        | D3D12_BARRIER_SYNC_COPY.0,
                ),
                AccessBefore: D3D12_BARRIER_ACCESS(
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                        | D3D12_BARRIER_ACCESS_COPY_DEST.0
                        | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0
                        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
                        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0,
                ),
                AccessAfter: D3D12_BARRIER_ACCESS(
                    D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
                        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                        | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
                        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
                        | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
                ),
            }),
            ("buffer_all_write_to_all", D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(
                    D3D12_BARRIER_SYNC_ALL_SHADING.0
                        | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
                        | D3D12_BARRIER_SYNC_COPY.0
                        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0,
                ),
                SyncAfter: D3D12_BARRIER_SYNC(
                    D3D12_BARRIER_SYNC_ALL_SHADING.0
                        | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
                        | D3D12_BARRIER_SYNC_INDEX_INPUT.0
                        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
                        | D3D12_BARRIER_SYNC_COPY.0
                        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0,
                ),
                AccessBefore: D3D12_BARRIER_ACCESS(
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                        | D3D12_BARRIER_ACCESS_COPY_DEST.0
                        | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0
                        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0,
                ),
                AccessAfter: D3D12_BARRIER_ACCESS(
                    D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
                        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                        | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
                        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
                        | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
                        | D3D12_BARRIER_ACCESS_COPY_DEST.0
                        | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0
                        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
                        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0,
                ),
            }),
        ];
        for (label, gb) in cases {
            let list = host.new_list().unwrap();
            let ok = unsafe { list.list.global_barrier(gb) };
            let res = unsafe { list.list.Close() };
            assert!(res.is_ok(), "CASE {label} (ok={ok}) failed Close(): {res:?}");
        }
    }

    /// Reference batching: unnamed barriers never conflict. An incoming call
    /// is compared only with the prior batch, not with itself.
    fn reference(calls: &[Vec<Option<usize>>]) -> Vec<usize> {
        let mut held = Vec::new();
        let mut flushes = Vec::new();
        for (i, call) in calls.iter().enumerate() {
            if call.iter().flatten().any(|key| held.iter().flatten().any(|h| h == key)) {
                flushes.push(i);
                held.clear();
            }
            held.extend_from_slice(call);
        }
        flushes
    }

    fn indexed(calls: &[Vec<Option<usize>>]) -> Vec<usize> {
        let mut keys = BarrierKeys::new();
        let mut flushes = Vec::new();
        for (i, call) in calls.iter().enumerate() {
            if call.iter().flatten().any(|&key| keys.contains(key)) {
                flushes.push(i);
                keys.clear();
            }
            for &key in call.iter().flatten() {
                keys.add(key);
            }
        }
        flushes
    }

    #[test]
    fn barrier_index_preserves_flush_boundaries() {
        let mut seed = 0x4c13_a80du32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize
        };
        for domain in [1, 8, 32, 33, 128, 1024, 8192] {
            for _ in 0..32 {
                let calls: Vec<Vec<_>> = (0..512).map(|_| {
                    (0..(next() % 5)).map(|_| {
                        let n = next();
                        (n % 7 != 0).then_some(n % domain)
                    }).collect()
                }).collect();
                assert_eq!(indexed(&calls), reference(&calls));
            }
        }
        // No intra-call split; promotion, duplicate keys, unnamed entries,
        // clearing, and identical IDs reused after a flush.
        let mut calls: Vec<_> = (0..64).map(|i| vec![Some(i), None]).collect();
        calls.extend([vec![Some(31), Some(31)], vec![None], vec![Some(63)], vec![Some(31)]]);
        assert_eq!(indexed(&calls), reference(&calls));
        assert_eq!(indexed(&calls), [64, 67]);
        let mut keys = BarrierKeys::new();
        for i in 0..32 { keys.add(i); }
        assert!(!keys.indexed);
        keys.add(32);
        assert!(keys.indexed);
        for i in 0..33 { assert!(keys.contains(i)); }
        keys.clear();
        assert!(!keys.indexed);
        assert!(!keys.contains(32));
        keys.add(usize::MAX);
        assert!(keys.contains(usize::MAX));
    }

    #[test]
    #[ignore]
    fn benchmark_barrier_hazard_index() {
        use std::hint::black_box;
        use std::time::Instant;
        for count in [16usize, 128, 1024, 2800] {
            for repeated in [false, true] {
                let calls: Vec<_> = (0..count).map(|i| {
                    vec![Some(if repeated { i % 16 } else { i }), None]
                }).collect();
                assert_eq!(reference(&calls), indexed(&calls));
                let measure = |new: bool| {
                    let t = Instant::now();
                    for _ in 0..8 {
                        let out = if new { indexed(black_box(&calls)) } else { reference(black_box(&calls)) };
                        drop(black_box(out));
                    }
                    t.elapsed().as_secs_f64() * 1e6 / 8.0
                };
                black_box(measure(false));
                black_box(measure(true));
                let (mut old, mut new) = (Vec::new(), Vec::new());
                for i in 0..7 {
                    let (a, b) = if i % 2 == 0 {
                        (measure(false), measure(true))
                    } else {
                        let b = measure(true);
                        (measure(false), b)
                    };
                    old.push(a);
                    new.push(b);
                }
                old.sort_by(f64::total_cmp);
                new.sort_by(f64::total_cmp);
                println!("kind=barrier_hazards_{} blocks={count} reference_us={:.3} worklist_us={:.3} speedup={:.3}",
                    if repeated { "repeated" } else { "unique" }, old[3], new[3], old[3] / new[3]);
            }
        }
    }
}

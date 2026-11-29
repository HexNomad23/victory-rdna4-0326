//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Live texture pool block sizes: 16 MiB for standard streaming textures (>128 KiB)
/// and 8 MiB for tiny persistent/UI/mip-tail textures (<=128 KiB) so one 64 KiB
/// persistent texture can never pin 63.9 MiB of evicted zone holes.
const TEXTURE_BLOCK: u64 = 16 << 20;
const SMALL_TEXTURE_BLOCK: u64 = 8 << 20;
const SMALL_TEXTURE_MAX: u64 = 128 << 10;
/// Upload staging pool block sizes: 32 MiB for ephemeral `once` uploads (`ahead`/
/// bindless) and 8 MiB for long-lived table-sampled textures so persistent UI
/// textures can never pin ephemeral upload blocks.
const STAGING_BLOCK: u64 = 32 << 20;
const STAGING_TABLE_BLOCK: u64 = 8 << 20;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 85 % ([`crate::host::keep_freed`]), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    if !crate::residency::on() {
        SPARES.store(spares(memory, crate::host::keep_freed()), Ordering::Relaxed);
        return;
    }
    // (`VICTORY_RESIDENCY=1`, codec-d/cool_fox c64fc9b4/e94d277a: fewer
    // spares while the system is short of memory, and idle blocks let go now,
    // not at the pool's next allocation.)
    let pressure = crate::residency::pressured();
    let critical = crate::residency::critical_commit();
    let mut limit = spares(memory, crate::host::keep_freed());
    if let Some([budget, _, _, shared_used]) = memory {
        if shared_used >= (9 << 30) {
            limit = SPARE;
        } else if budget >= (1 << 30) && budget <= (18 << 30) {
            let commit = crate::residency::available_commit();
            let cap = if pressure || commit.is_some_and(|c| c < (6 << 30)) {
                SPARE
            } else if commit.is_some_and(|c| c < (10 << 30)) {
                4
            } else {
                6
            };
            limit = limit.min(cap);
        }
    }
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    if let Ok(mut pool) = TEXTURES.try_lock() {
        pool.reclaim(tick, limit, true);
    }
    if let Ok(mut pool) = TEXTURES_SMALL.try_lock() {
        pool.reclaim(tick, limit.min(2), true);
    }
    if let Ok(mut pool) = STAGING.try_lock() {
        let staging_limit = if crate::residency::upload_refused() {
            0
        } else if critical {
            1
        } else if pressure {
            2
        } else if crate::residency::limited_host_ram() {
            4
        } else {
            limit.min(STAGING_KEPT)
        };
        pool.reclaim(tick, staging_limit, true);
    }
    if let Ok(mut pool) = STAGING_TABLE.try_lock() {
        let table_limit = if crate::residency::upload_refused() || critical || pressure { 0 } else { 1 };
        pool.reclaim(tick, table_limit, true);
    }
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => SPARE_KEPT,
        _ => SPARE,
    }
}

/// Milliseconds until a texture heap piece given back is used again. Every
/// dropped `HostTexture` has already waited `bury_lag()` completed GPU
/// submissions after fence completion, so 350 ms keeps a wide safety margin
/// without quarantining 1+ GiB of evicted driving-burst textures.
const REST: u64 = 350;
/// Staging upload pieces are only dropped after their GPU copy fence completes
/// (`HostList::reset` or `ahead::Worker::drain_slot`) and are never sampled by
/// shaders, so an 80 ms rest recycles staging blocks rapidly under driving
/// bursts while keeping a safe margin.
const STAGING_REST: u64 = 80;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.0.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at + len <= start + size).then_some((start, size, at))
        })?;
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }

    fn free_bytes(&self) -> u64 {
        self.0.values().copied().sum()
    }

    fn can_fit(&self, len: u64, align: u64) -> bool {
        self.0.iter().any(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            at + len <= start + size
        })
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
    /// Streaming zone group (`0` = empty/untagged, `1` = persistent boot/core,
    /// `2+` = world zone epochs advancing every 256 MiB so each city district
    /// packs into its own 16 MiB heaps and reclaims whole blocks on exit).
    zone: u32,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    /// Size of each block in bytes.
    block_size: u64,
    /// Optional atomic byte counter kept in sync with live blocks so
    /// `texture_room()` / `memory()` never take the pool mutex.
    tracked: Option<&'static AtomicU64>,
    /// Optional atomic byte counter kept in sync with WHOLE-EMPTY blocks alone
    /// so `resource::room()` and `let_go_idle()` measure truly reclaimable VRAM
    /// headroom instead of fragmented holes pinned inside partial blocks.
    tracked_empty: Option<&'static AtomicU64>,
    /// No new block is asked for before this time after one was refused
    /// ([`Pool::grow`]).
    retry_growth_at: u64,
}

impl<B: Clone> Pool<B> {
    #[cfg_attr(not(test), allow(dead_code))]
    const fn new(most: usize) -> Pool<B> {
        Self::new_sized(most, BLOCK, None, None)
    }

    const fn new_sized(
        most: usize,
        block_size: u64,
        tracked: Option<&'static AtomicU64>,
        tracked_empty: Option<&'static AtomicU64>,
    ) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            block_size,
            tracked,
            tracked_empty,
            retry_growth_at: 0,
        }
    }

    fn take_from_block(&mut self, i: usize, len: u64, align: u64, zone: u32) -> Option<u64> {
        let block = self.blocks[i].as_mut()?;
        let was_whole = block.free.whole(self.block_size);
        let start = block.free.take(len, align)?;
        if was_whole
            && let Some(empty) = self.tracked_empty
        {
            empty.fetch_sub(self.block_size, Ordering::Relaxed);
        }
        if zone != 0 && block.zone == 0 {
            block.zone = zone;
        }
        Some(start)
    }

    /// Picks a ripe block for `(len, align)`:
    /// - When `zone == 0` (staging pools): packs into the fullest ripe partial
    ///   block, falling back to the first ripe empty block.
    /// - When `zone != 0` (zone-grouped texture pools): keeps active and recent
    ///   streaming zones (`dist 1..=2`, last 512 MiB) isolated so pure-district
    ///   heaps drain whole and reclaim like Xbox, while refilling older pinned
    ///   blocks (`dist >= 3`, survived past 768 MiB) tightest-fit BEFORE taking
    ///   a fresh empty block so persistent shared textures never leak gigabytes
    ///   of Swiss-cheese VRAM holes.
    fn pick_ripe_block(&mut self, len: u64, align: u64, ripe: Ripe, zone: u32) -> Option<(usize, u64)> {
        let mut same_zone: Option<(u64, usize)> = None;
        let mut pinned_stream: Option<(u64, usize)> = None;
        let mut recent_stream: Option<(u32, u64, usize)> = None;
        let mut first_empty: Option<usize> = None;
        let mut other_core: Option<(u64, usize)> = None;
        for (i, block) in self.blocks.iter().enumerate() {
            let Some(block) = block else { continue };
            if !ripe.is(block) {
                continue;
            }
            if block.free.whole(self.block_size) {
                if first_empty.is_none() && len <= self.block_size {
                    first_empty = Some(i);
                }
            } else if block.free.can_fit(len, align) {
                let free = block.free.free_bytes();
                if zone == 0 || block.zone == zone {
                    if same_zone.is_none_or(|(best_free, _)| free < best_free) {
                        same_zone = Some((free, i));
                    }
                } else if block.zone > 1 {
                    let dist = zone.saturating_sub(block.zone);
                    if dist >= 3 {
                        if pinned_stream.is_none_or(|(bf, _)| free < bf) {
                            pinned_stream = Some((free, i));
                        }
                    } else if recent_stream.is_none_or(|(bd, bf, _)| (dist, free) < (bd, bf)) {
                        recent_stream = Some((dist, free, i));
                    }
                } else if other_core.is_none_or(|(best_free, _)| free < best_free) {
                    other_core = Some((free, i));
                }
            }
        }
        let frag_high = self.tracked_empty.is_some() && texture_fragmented_bytes() >= (256 << 20);
        let chosen = if zone == 0 {
            same_zone.map(|(_, i)| i).or(first_empty)?
        } else if frag_high {
            same_zone
                .map(|(_, i)| i)
                .or_else(|| pinned_stream.map(|(_, i)| i))
                .or_else(|| recent_stream.map(|(_, _, i)| i))
                .or(first_empty)
                .or_else(|| other_core.map(|(_, i)| i))?
        } else {
            same_zone
                .map(|(_, i)| i)
                .or_else(|| pinned_stream.map(|(_, i)| i))
                .or(first_empty)
                .or_else(|| recent_stream.map(|(_, _, i)| i))
                .or_else(|| other_core.map(|(_, i)| i))?
        };
        let start = self.take_from_block(chosen, len, align, zone)?;
        Some((chosen, start))
    }

    fn ripe_free_bytes(&self, ripe: Ripe) -> u64 {
        self.blocks
            .iter()
            .flatten()
            .filter(|b| ripe.is(b))
            .map(|b| b.free.free_bytes())
            .sum()
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    #[cfg_attr(not(test), allow(dead_code))]
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe_gated(len, align, now, Ripe::ALL, true, make)
    }

    fn take_gated(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        may_grow: bool,
        make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        self.take_ripe_gated(len, align, now, Ripe::ALL, may_grow, make)
    }

    /// Non-blocking variant of [`Pool::take_ripe`]: attempts to cut a piece from
    /// an already-allocated block without creating a new block under the pool
    /// lock. Returns `(piece, need_ahead)` where `need_ahead` is true when fewer
    /// than `ripe.ahead` empty blocks remain and a background pre-allocation
    /// should top them up.
    fn try_take_ripe(&mut self, len: u64, align: u64, now: u64, ripe: Ripe, zone: u32) -> (Option<(Piece, B, bool, u64)>, bool) {
        if len == 0 || len > if ripe.ahead > 0 { self.block_size } else { self.block_size / 2 } {
            return (None, false);
        }
        self.rested(now);
        let mut found = self.pick_ripe_block(len, align, ripe, zone);
        if found.is_none() && ripe.ahead > 0 {
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.take_from_block(i, len, align, zone)?)));
        }
        let Some((i, start)) = found else {
            return (None, false);
        };
        let mut need_ahead = false;
        if ripe.ahead > 0 {
            if !ripe.is(self.blocks[i].as_ref().unwrap()) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(self.block_size)).count();
            let ripe_free = self.ripe_free_bytes(ripe);
            // NEVER call `resource::room_lately()` under the pool lock (it calls
            // `resource::room()` -> `pool::texture_room()`); caller checks room outside.
            need_ahead = empty < ripe.ahead
                && ripe_free < (ripe.ahead as u64) * self.block_size
                && now >= self.retry_growth_at;
        }
        let block = self.blocks[i].as_mut().unwrap();
        let again = start < block.used_to;
        let block_made = block.made;
        block.used_to = block.used_to.max(start + len);
        (Some((Piece { block: i, start, len }, block.memory.clone(), again, block_made)), need_ahead)
    }

    fn can_grow(&self, now: u64) -> bool {
        now >= self.retry_growth_at
    }

    fn note_growth_refused(&mut self, now: u64) {
        self.retry_growth_at = now.saturating_add(500);
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    #[cfg_attr(not(test), allow(dead_code))]
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        self.take_ripe_gated(len, align, now, ripe, true, make)
    }

    fn take_ripe_gated(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        may_grow: bool,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { self.block_size } else { self.block_size / 2 } {
            return None;
        }
        self.rested(now);
        let mut found = self.pick_ripe_block(len, align, ripe, 0);
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.take_from_block(i, len, align, 0)?)));
        }
        let (i, start) = match found {
            Some(found) => found,
            None => {
                if !may_grow {
                    return None;
                }
                let memory = self.grow(now, &mut make)?;
                let i = self.add(memory, ripe.started);
                (i, self.take_from_block(i, len, align, 0)?)
            }
        };
        if ripe.ahead > 0 {
            if !ripe.is(self.blocks[i].as_ref()?) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(self.block_size)).count();
            if empty < ripe.ahead
                && may_grow
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.add(memory, ripe.started);
            }
        }
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    /// A new block from `make`, unless one was refused less than 500 ms ago
    /// (codec-d/cool_fox 08e4574d: a refused 64 MiB block is not asked for
    /// again for each small texture; the blocks there are still used).
    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block {
            memory,
            free: Ranges::new(self.block_size),
            used_to: 0,
            made,
            since: crate::host::now_ms(),
            zone: 0,
        });
        if let Some(tracked) = self.tracked {
            tracked.fetch_add(self.block_size, Ordering::Relaxed);
        }
        if let Some(empty) = self.tracked_empty {
            empty.fetch_add(self.block_size, Ordering::Relaxed);
        }
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.give_after(piece, now, REST);
    }

    fn give_after(&mut self, piece: Piece, now: u64, rest: u64) {
        self.resting.push_back((now + rest, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
    }

    /// [`Pool::rested`] with at most `limit` empty blocks kept; `sweep`: the
    /// empty blocks are looked at even if no piece came back.
    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                let was_whole = block.free.whole(self.block_size);
                block.free.give(piece.start, piece.len);
                if !was_whole && block.free.whole(self.block_size) {
                    block.zone = 0;
                    if let Some(empty) = self.tracked_empty {
                        empty.fetch_add(self.block_size, Ordering::Relaxed);
                    }
                    any = true;
                }
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        if sweep || any || most < self.spare {
            self.spare = most;
            let mut spare = 0;
            let mut dropped_bytes = 0u64;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(self.block_size)) {
                    spare += 1;
                    if spare > most {
                        *block = None;
                        dropped_bytes += self.block_size;
                    }
                }
            }
            if dropped_bytes > 0 {
                if let Some(tracked) = self.tracked {
                    tracked.fetch_sub(dropped_bytes, Ordering::Relaxed);
                }
                if let Some(empty) = self.tracked_empty {
                    empty.fetch_sub(dropped_bytes, Ordering::Relaxed);
                }
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURE_POOL_BYTES: AtomicU64 = AtomicU64::new(0);
static TEXTURE_EMPTY_BYTES: AtomicU64 = AtomicU64::new(0);
static STAGING_POOL_BYTES: AtomicU64 = AtomicU64::new(0);

static TEXTURES: Mutex<Pool<ID3D12Heap>> =
    Mutex::new(Pool::new_sized(SPARE_KEPT, TEXTURE_BLOCK, Some(&TEXTURE_POOL_BYTES), Some(&TEXTURE_EMPTY_BYTES)));
static TEXTURES_SMALL: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new_sized(
    SPARE_KEPT,
    SMALL_TEXTURE_BLOCK,
    Some(&TEXTURE_POOL_BYTES),
    Some(&TEXTURE_EMPTY_BYTES),
));
static STAGING: Mutex<Pool<Upload>> =
    Mutex::new(Pool::new_sized(STAGING_KEPT, STAGING_BLOCK, Some(&STAGING_POOL_BYTES), None));
static STAGING_TABLE: Mutex<Pool<Upload>> =
    Mutex::new(Pool::new_sized(2, STAGING_TABLE_BLOCK, Some(&STAGING_POOL_BYTES), None));

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first. Lock-free so `resource::room()` never
/// contends with or deadlocks against `TEXTURES` / `TEXTURES_SMALL`.
pub(crate) fn texture_room() -> u64 {
    TEXTURE_POOL_BYTES.load(Ordering::Relaxed).saturating_sub(HELD.load(Ordering::Relaxed))
}

/// Bytes of WHOLE-EMPTY (immediately reclaimable) texture pool blocks.
pub(crate) fn texture_empty_bytes() -> u64 {
    TEXTURE_EMPTY_BYTES.load(Ordering::Relaxed)
}

/// Free bytes trapped as fragmented holes inside partially-occupied texture blocks.
pub(crate) fn texture_fragmented_bytes() -> u64 {
    texture_room().saturating_sub(texture_empty_bytes())
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
pub(crate) fn memory() -> [u64; 2] {
    [
        TEXTURE_POOL_BYTES.load(Ordering::Relaxed) >> 20,
        STAGING_POOL_BYTES.load(Ordering::Relaxed) >> 20,
    ]
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece, bool);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        if self.1 {
            lock(&STAGING_TABLE).give_after(self.0, now(), STAGING_REST);
        } else {
            lock(&STAGING).give_after(self.0, now(), STAGING_REST);
        }
    }
}

/// `bytes` of upload memory: the buffer it lies in, where in that buffer, its
/// mapping, and whether the slice was recycled (`again`: the caller must zero
/// it on its worker thread if detiling does not overwrite every subresource).
/// `None`: not pooled.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8, bool)> {
    staging_for(host, bytes, false)
}

/// Like [`staging`], routing persistent table-sampled textures (`table = true`)
/// into their own 8 MiB pool so they never pin 32 MiB ephemeral upload blocks.
pub(crate) fn staging_for(
    host: &crate::host::Host,
    bytes: u64,
    table: bool,
) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8, bool)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
    let may_grow = !(speculative && !crate::residency::allow_staging_growth(false));
    let use_table = table && bytes <= STAGING_TABLE_BLOCK / 2;
    let pool = if use_table { &STAGING_TABLE } else { &STAGING };
    let block_size = if use_table { STAGING_TABLE_BLOCK } else { STAGING_BLOCK };
    let (piece, memory, again) = lock(pool).take_gated(bytes, 512, now(), may_grow, || {
        let (buffer, data) = host.upload_buffer(block_size)?;
        crate::host::name(&buffer, || {
            if use_table {
                "staging of table textures (a block)".into()
            } else {
                "staging of textures (a block)".into()
            }
        });
        Some(Upload(buffer, data))
    })?;
    let owned = StagingPiece(piece, use_table);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    Some((owned, memory.0, piece.start, data, again))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    small: bool,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
            if gone.small {
                lock(&TEXTURES_SMALL).give(gone.piece, now());
            } else {
                lock(&TEXTURES).give(gone.piece, now());
            }
        }
        left
    }
}

/// Whether textures of 64 KiB and less are placed at multiples of 4 KiB in
/// their block, where the host allows it (`VICTORY_POOL_SMALL=1`; otherwise
/// at multiples of 64 KiB, as every other texture).
///
/// The two device losses of the night of 2026-11-25 with the pool in the
/// report (runs steps-ab2 and start-3) faulted in the same kind of texture:
/// 256x256, block-compressed, 7 levels, placed at a 4 KiB multiple that is no
/// 64 KiB one (offsets 0x406000 and 0x3fe6000 of their blocks), never used
/// before, read by the card the moment its slot was made; the descriptor's
/// base of both lies 0xa000 into the piece, on a 64 KiB multiple, and its
/// first level of 32 KiB from there ends 0x2000 past the piece. Why the card
/// faulted there is not proven; textures at 64 KiB multiples have none of
/// that, for some memory (at most 60 KiB a small texture).
fn small_placement() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_POOL_SMALL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL").is_some_and(|v| v != "0"))
}

/// Diagnostics: whether the card reads a pooled texture inside the piece it
/// was placed in. A block's address is taken as the lowest of its textures'
/// descriptor bases less their pieces' starts (a texture's first level may
/// lie past its piece's start, never before it); a texture whose first level
/// the card would read from past its piece's end is said loudly.
#[cfg(feature = "diagnostics")]
fn where_the_card_reads(heap: &ID3D12Heap, texture: &ID3D12Resource, piece: Piece) {
    static BLOCKS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(base) = crate::book::address(texture) else { return };
    let Some(seen) = base.checked_sub(piece.start) else { return };
    let raw = heap.as_raw() as usize;
    let block = {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match blocks.iter_mut().find(|b| b.0 == raw) {
            Some(b) => {
                b.1 = b.1.min(seen);
                b.1
            }
            None => {
                if blocks.len() >= 4096 {
                    blocks.remove(0);
                }
                blocks.push((raw, seen));
                seen
            }
        }
    };
    let into = base - block - piece.start;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    // The first level's bytes, as a copy would have them.
    let mut level = 0u64;
    if let Some(host) = crate::host::made_host() {
        // SAFETY: plain query of a valid description.
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, None, None, None, Some(&raw mut level)) };
    }
    if into + level > piece.len {
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            // (Debug only: it assumes a texture's address is its block's
            // start and its piece's offset, which this driver does not
            // keep: 56 false alarms in run pool-1.)
            tracing::debug!(
                times = n,
                base = format_args!("{base:#x}"),
                piece_start = format_args!("{:#x}", piece.start),
                piece_len = format_args!("{:#x}", piece.len),
                into = format_args!("{into:#x}"),
                first_level_bytes = format_args!("{level:#x}"),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                "POOL: the card reads a pooled texture's first level past the end of the piece it was placed in"
            );
        }
    }
    // Every placement offset and where the first level lies, a few of them.
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if into > 0 && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            into = format_args!("{into:#x}"),
            piece_start = format_args!("{:#x}", piece.start),
            piece_len = format_args!("{:#x}", piece.len),
            width = desc.Width,
            height = desc.Height,
            levels = desc.MipLevels,
            format = desc.Format.0,
            alignment = desc.Alignment,
            "pool: a texture's first level lies past its piece's start"
        );
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: std::sync::RwLock<VecDeque<(usize, u64)>> = std::sync::RwLock::new(VecDeque::new());
static RECENT_LAST_MS: AtomicU64 = AtomicU64::new(0);

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let since = now().saturating_sub(1000);
    if RECENT_LAST_MS.load(Ordering::Relaxed) < since {
        return false;
    }
    let raw = texture.as_raw() as usize;
    RECENT.read().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource, block_made: u64) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.write().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
        RECENT_LAST_MS.store(now, Ordering::Relaxed);
    }
    // `CreatePlacedResource` inside an already-ripe 64 MiB `ID3D12Heap`
    // (`block_made <= finished`) does not allocate or remap GPU page tables;
    // only textures placed inside an unripe heap block (`block_made > finished`)
    // need `UNSEEN` holding so older in-flight submissions never page-fault.
    let finished = crate::host::submissions().1;
    if block_made > finished {
        NEWEST_BEGUN.fetch_max(block_made, Ordering::Relaxed);
        let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
        unseen.retain(|_, b| *b > finished);
        unseen.insert(raw, block_made);
    }
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
pub(crate) fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index ([`crate::descriptor::host::show_new_later`]).
/// Every device loss with the pool in the report (runs n08, n11, n15,
/// steps-ab2, start-3 and the user's play-1125-2107) was a page fault at the
/// first byte of a texture made that very millisecond, its title slot
/// changed "at once" while lists sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// Makes `texture` give `piece` back when the last reference to it goes.
fn give_back_with(texture: &ID3D12Resource, piece: Piece, small: bool) {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let made = Box::into_raw(Box::new(Reclaim {
        methods: &RECLAIM.0,
        references: AtomicU32::new(1),
        piece,
        small,
    }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
        }
    }
}

/// Creates one default-heap block of `block_size` bytes for pooled textures
/// and makes it resident and mapped into the card's address space. Always
/// called OUTSIDE the pool lock so `victory-list` threads never block on
/// kernel D3D12 heap allocation or residency waits.
fn make_texture_block(device: &ID3D12Device, block_size: u64) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: block_size,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, "no block of texture memory");
    }
    if let Some(h) = &heap {
        let ok = if let Some(host) = crate::host::made_host() {
            host.enqueue_resident(h)
        } else {
            crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
        };
        if let Err(e) = ok {
            tracing::warn!(error = %e, "a block of texture memory is not resident");
            return None;
        }
    }
    heap
}

/// Signals a single background worker (`victory-pool-grow`) to pre-allocate
/// empty texture blocks up to `Ripe::now().ahead` off the critical path
/// of `victory-list` threads.
fn grow_texture_ahead(device: &ID3D12Device) {
    struct GrowDevice(ID3D12Device);
    // SAFETY: `ID3D12Device` is free-threaded.
    unsafe impl Send for GrowDevice {}
    unsafe impl Sync for GrowDevice {}

    struct Grower {
        lock: Mutex<Option<GrowDevice>>,
        wake: std::sync::Condvar,
    }
    static GROWER: std::sync::OnceLock<Grower> = std::sync::OnceLock::new();
    let grower = GROWER.get_or_init(|| {
        let g = Grower { lock: Mutex::new(None), wake: std::sync::Condvar::new() };
        let _ = std::thread::Builder::new().name("victory-pool-grow".into()).spawn(|| {
            let grower = GROWER.wait();
            loop {
                let device = {
                    let mut slot = grower.lock.lock().unwrap_or_else(|e| e.into_inner());
                    while slot.is_none() {
                        slot = grower.wake.wait(slot).unwrap_or_else(|e| e.into_inner());
                    }
                    slot.take().unwrap()
                };
                loop {
                    if !crate::resource::room_lately() || texture_fragmented_bytes() >= (256 << 20) {
                        break;
                    }
                    let ripe = Ripe::now();
                    let t = now();
                    let target: Option<(&'static Mutex<Pool<ID3D12Heap>>, u64)> = [
                        (&TEXTURES, ripe.ahead, TEXTURE_BLOCK),
                        (&TEXTURES_SMALL, ripe.ahead.min(2), SMALL_TEXTURE_BLOCK),
                    ]
                    .into_iter()
                    .find_map(|(pool_mutex, want, bsize)| {
                        let pool = lock(pool_mutex);
                        if want == 0 || !pool.can_grow(t) {
                            return None;
                        }
                        let empty = pool.blocks.iter().flatten().filter(|b| b.free.whole(bsize)).count();
                        let ripe_free = pool.ripe_free_bytes(ripe);
                        (empty < want && ripe_free < (want as u64) * bsize).then_some((pool_mutex, bsize))
                    });
                    let Some((pool_mutex, bsize)) = target else {
                        break;
                    };
                    let made_at = crate::host::submissions().0;
                    match make_texture_block(&device.0, bsize) {
                        Some(heap) => {
                            lock(pool_mutex).add(heap, made_at);
                        }
                        None => {
                            lock(pool_mutex).note_growth_refused(now());
                            break;
                        }
                    }
                }
            }
        });
        g
    });
    if let Ok(mut slot) = grower.lock.try_lock()
        && slot.is_none()
    {
        *slot = Some(GrowDevice(device.clone()));
        grower.wake.notify_one();
    }
}

/// Streaming bytes allocated into standard texture pools, advancing the active
/// world zone group every 256 MiB (`>> 28`) after world boot (`frame > 300`).
static ZONE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Zone group ID for a newly placed texture:
/// - `1`: Core/Boot textures (first ~10 s of world, `frame <= 300`: UI, HUD,
///   player, sky, shared vehicles/materials) — isolated in their own heaps so
///   they never pin transient city-district heaps.
/// - `2+`: World streaming zones advancing every 256 MiB of new textures.
fn texture_zone(bytes: u64, small: bool) -> u32 {
    if small || crate::frame::current() <= 300 {
        1
    } else {
        let total = ZONE_BYTES.fetch_add(bytes, Ordering::Relaxed);
        2u32.saturating_add((total >> 28) as u32)
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most) and [`small_placement`] says so: 64 KiB
    // each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = if small_placement() { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    let align = info.Alignment.max(1);
    let small = info.SizeInBytes <= SMALL_TEXTURE_MAX;
    let pool_mutex = if small { &TEXTURES_SMALL } else { &TEXTURES };
    let block_size = if small { SMALL_TEXTURE_BLOCK } else { TEXTURE_BLOCK };
    let mut ripe = Ripe::now();
    if small {
        ripe.ahead = ripe.ahead.min(2);
    }
    let tick = now();
    let zone = texture_zone(info.SizeInBytes, small);
    let (taken, need_ahead) = lock(pool_mutex).try_take_ripe(info.SizeInBytes, align, tick, ripe, zone);
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (piece, heap, again, block_made) = match taken {
        Some(hit) => {
            if need_ahead && crate::resource::room_lately() {
                grow_texture_ahead(device);
            }
            hit
        }
        None => {
            let max_len = if ripe.ahead > 0 { block_size } else { block_size / 2 };
            if info.SizeInBytes == 0 || info.SizeInBytes > max_len || !lock(pool_mutex).can_grow(tick) {
                return None;
            }
            let made_at = crate::host::submissions().0;
            let Some(new_heap) = make_texture_block(device, block_size) else {
                lock(pool_mutex).note_growth_refused(now());
                return None;
            };
            let (hit, need_more) = {
                let mut pool = lock(pool_mutex);
                pool.add(new_heap, made_at);
                let mut r = Ripe::now();
                if small {
                    r.ahead = r.ahead.min(2);
                }
                pool.try_take_ripe(info.SizeInBytes, align, now(), r, zone)
            };
            if need_more && crate::resource::room_lately() {
                grow_texture_ahead(device);
            }
            hit?
        }
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            give_back_with(&made, piece, small);
            made_now(&made, block_made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || "a texture in a block".into());
                where_the_card_reads(&heap, &made, piece);
                crate::book::block(&heap, &made, piece.start, block_size);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(pool_mutex).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(pool_mutex).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zone_grouped_blocks_isolate_core_from_streaming_zones() {
        static TOTAL: AtomicU64 = AtomicU64::new(0);
        static EMPTY: AtomicU64 = AtomicU64::new(0);
        TOTAL.store(0, Ordering::Relaxed);
        EMPTY.store(0, Ordering::Relaxed);
        let mut pool: Pool<u32> = Pool::new_sized(4, 16 << 20, Some(&TOTAL), Some(&EMPTY));
        pool.add(10, 0);
        pool.add(20, 0);
        pool.add(30, 0);
        assert_eq!(TOTAL.load(Ordering::Relaxed), 48 << 20);
        assert_eq!(EMPTY.load(Ordering::Relaxed), 48 << 20);
        // Core texture (zone 1) takes block 0.
        let (core, _) = pool.try_take_ripe(1 << 20, 65536, 0, Ripe::ALL, 1);
        let core = core.unwrap().0;
        assert_eq!(EMPTY.load(Ordering::Relaxed), 32 << 20);
        // District A textures (zone 2) take empty block 1 (NOT mixed into core block 0!).
        let (a1, _) = pool.try_take_ripe(2 << 20, 65536, 0, Ripe::ALL, 2);
        let a1 = a1.unwrap().0;
        let (a2, _) = pool.try_take_ripe(2 << 20, 65536, 0, Ripe::ALL, 2);
        let a2 = a2.unwrap().0;
        assert_ne!(a1.block, core.block);
        assert_eq!(a1.block, a2.block);
        assert_eq!(EMPTY.load(Ordering::Relaxed), 16 << 20);
        // District B texture (zone 3, dist=1) takes empty block 2 (isolated from District A & Core).
        let (b1, _) = pool.try_take_ripe(2 << 20, 65536, 0, Ripe::ALL, 3);
        let b1 = b1.unwrap().0;
        assert_ne!(b1.block, core.block);
        assert_ne!(b1.block, a1.block);
        assert_eq!(EMPTY.load(Ordering::Relaxed), 0);
        // Evicting District A frees its entire 16 MiB block cleanly while Core stays pinned!
        pool.give(a1, 100);
        pool.give(a2, 100);
        pool.reclaim(100 + REST + 1, 0, true);
        assert_eq!(pool.blocks(), 2);
        assert!(pool.blocks[a1.block].is_none());
        assert!(pool.blocks[core.block].is_some());
        assert!(pool.blocks[b1.block].is_some());
        assert_eq!(TOTAL.load(Ordering::Relaxed), 32 << 20);
        assert_eq!(EMPTY.load(Ordering::Relaxed), 0);
        // Add a fresh empty block, then allocate zone 6 (dist=3 from pinned zone 3 block):
        // must reuse the old pinned block's holes BEFORE consuming the empty block!
        pool.add(40, 0);
        assert_eq!(EMPTY.load(Ordering::Relaxed), 16 << 20);
        let (z6, _) = pool.try_take_ripe(2 << 20, 65536, 100 + REST + 2, Ripe::ALL, 6);
        let z6 = z6.unwrap().0;
        assert_eq!(z6.block, b1.block);
        assert_eq!(EMPTY.load(Ordering::Relaxed), 16 << 20);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || {
            calls.set(calls.get() + 1);
            None
        };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// A texture placed in a heap holds no reference to it that its count
    /// shows (this host, 2026-11-25: 1 before placing, 1 with the texture):
    /// the pool must not count on one, and does not (a block goes only with
    /// every piece back and rested, [`Pool::rested`]). Said here, and the
    /// count is the same again once the texture went.
    #[test]
    fn a_placed_texture_holds_its_heap() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: 1 << 20,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe { host.device.CreateHeap(&desc, &mut heap) }.unwrap();
        let heap = heap.unwrap();
        let before = crate::host::references(&heap);
        let texture_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a live heap, a valid description.
        unsafe { host.device.CreatePlacedResource(&heap, 0, &texture_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }.unwrap();
        let made = made.unwrap();
        let held = crate::host::references(&heap);
        println!("heap references: {before} before placing, {held} with a texture in it");
        assert!(held >= before);
        drop(made);
        assert_eq!(crate::host::references(&heap), before);
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data, again1) = staging(host, 4096).unwrap();
            assert!(!again1);
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data, again2) = staging(host, 4096).unwrap();
            assert!(again2);
            if again2 {
                std::ptr::write_bytes(data, 0, 4096);
            }
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }
}

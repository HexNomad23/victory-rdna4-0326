//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if on_card() {
        192 << 20
    } else if crate::residency::upload_refused() {
        0
    } else if crate::residency::critical_commit() {
        128 << 20
    } else if crate::residency::pressured() {
        160 << 20
    } else if crate::residency::limited_host_ram() {
        192 << 20
    } else {
        256 << 20
    }
}

/// Drops oldest idle submission upload buffers down to `keep_bytes` (called by `sweep`).
pub(super) fn trim(keep_bytes: u64) {
    let dropped: Vec<Memory> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.is_empty() {
            return;
        }
        if keep_bytes == 0 {
            std::mem::take(&mut *spare)
        } else {
            let mut total: u64 = spare.iter().map(|m| m.size).sum();
            let mut out = Vec::new();
            while total > keep_bytes && !spare.is_empty() {
                let removed = spare.remove(0);
                total -= removed.size;
                out.push(removed);
            }
            out
        }
    };
    if !dropped.is_empty() {
        super::drop_async(dropped);
    }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
pub(super) fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare
            .iter()
            .enumerate()
            .filter(|(_, m)| m.size >= size)
            .min_by_key(|(_, m)| m.size)
            .map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.remove(i));
        }
    }
    // 2/4 MiB powers of two below 4 MiB, then 4 MiB granularity above 4 MiB so
    // a 17 MiB upload allocates 20 MiB instead of wasting 15 MiB on a 32 MiB bucket.
    let size = if size <= (4 << 20) {
        size.max(2 << 20).next_power_of_two()
    } else {
        size.next_multiple_of(4 << 20)
    };
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run. Evicts FIFO-oldest (LRU) rather than largest-first
/// so the 16-24 MiB buffers used every frame stay hot instead of thrashing,
/// while rare > 64 MiB spikes are released immediately.
pub(super) fn give_back(memory: Memory) {
    if memory.size > (64 << 20) {
        super::drop_async(memory);
        return;
    }
    let limit = kept();
    let dropped: Vec<Memory> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(memory);
        let mut total: u64 = spare.iter().map(|m| m.size).sum();
        let mut out = Vec::new();
        while total > limit && !spare.is_empty() {
            let removed = spare.remove(0);
            total -= removed.size;
            out.push(removed);
        }
        out
    };
    if !dropped.is_empty() {
        super::drop_async(dropped);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    /// Bytes of memory used.
    used: u64,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 1024;

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    for (_, ranges) in dirty {
        let mut runs = Vec::new();
        for &(a, b) in ranges.iter().filter(|r| !short(r)) {
            runs.push((a, at, b - a));
            at += ((b - a) as u64).next_multiple_of(16);
        }
        let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.data + copy.pairs.0 as usize;
        for ranges in ranges.chunks(RUNS_AT_A_TIME) {
            let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words > 0 {
                work.push((from, ranges, to));
                to += words * 8;
            }
        }
    }
    STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    // Chunk large bulk runs (~512 KiB slices) and fuse both pair-packing and
    // bulk memcpy into ONE parallel dispatch so `victory-submit` pays only one
    // thread-pool wakeup/barrier per submission instead of two.
    const BULK_SLICE: usize = 512 << 10;
    let mut bulk_jobs: Vec<(usize, usize, usize)> = Vec::with_capacity(moves.len());
    for (src, dst, len) in moves {
        if len <= BULK_SLICE {
            bulk_jobs.push((src, dst, len));
        } else {
            let mut off = 0;
            while off < len {
                let n = (len - off).min(BULK_SLICE);
                bulk_jobs.push((src + off, dst + off, n));
                off += n;
            }
        }
    }
    let work_n = work.len();
    let total_jobs = work_n + bulk_jobs.len();
    #[cfg(target_arch = "x86_64")]
    let has_avx512 = {
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| std::arch::is_x86_feature_detected!("avx512f"))
    };
    let fused = |i: usize| {
        if i < work_n {
            let (from, ranges, to) = work[i];
            // Batch 8 `[offset, word]` pairs (64 bytes = 1 full Write-Combining
            // cacheline) on the L1 stack before flushing to WC `UPLOAD` memory,
            // eliminating tens of thousands of scalar 8-byte WC writes per frame.
            let mut to = to as *mut u8;
            let mut line = [[0u32; 2]; 8];
            let mut fill = 0usize;
            for &(a, b) in ranges.iter().filter(|r| short(r)) {
                for offset in (a..b).step_by(4) {
                    // SAFETY: inside `Card::staging` CPU side and `send::Memory` upload slice.
                    let word = unsafe { ((from + offset) as *const u32).read_unaligned() };
                    line[fill] = [offset as u32, word];
                    fill += 1;
                    if fill == 8 {
                        // SAFETY: `to` has at least 64 writable bytes in `send::Memory`.
                        unsafe {
                            #[cfg(target_arch = "x86_64")]
                            if has_avx512 {
                                write_line_avx512(to, line.as_ptr().cast());
                            } else {
                                std::ptr::copy_nonoverlapping(line.as_ptr().cast::<u8>(), to, 64);
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            std::ptr::copy_nonoverlapping(line.as_ptr().cast::<u8>(), to, 64);
                            to = to.add(64);
                        }
                        fill = 0;
                    }
                }
            }
            if fill > 0 {
                // SAFETY: `to` has `fill * 8` writable bytes remaining.
                unsafe { std::ptr::copy_nonoverlapping(line.as_ptr().cast::<u8>(), to, fill * 8) };
            }
        } else {
            let (src, dst, n) = bulk_jobs[i - work_n];
            // SAFETY: non-overlapping slices within `Card::staging` and `send::Memory`.
            unsafe {
                #[cfg(target_arch = "x86_64")]
                if has_avx512 && n >= 256 {
                    stream_copy_avx512(dst as *mut u8, src as *const u8, n);
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n);
                }
                #[cfg(not(target_arch = "x86_64"))]
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n);
            }
        }
    };
    if total_jobs <= 2 && at < (128 << 10) {
        (0..total_jobs).for_each(fused);
    } else {
        crate::land::each_under(total_jobs, &fused);
    }
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies, used: at })
}

/// Writes one 64-byte cacheline into Write-Combined `UPLOAD` memory (non-temporal
/// `vmovntdq` when 64-byte aligned, avoiding L1/L2/V-Cache write-allocate traffic).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn write_line_avx512(dst: *mut u8, src: *const u8) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees 64 readable bytes at `src` and 64 writable bytes at `dst`.
    unsafe {
        let v = _mm512_loadu_si512(src.cast());
        if (dst as usize).is_multiple_of(64) {
            _mm512_stream_si512(dst.cast(), v);
        } else {
            _mm512_storeu_si512(dst.cast(), v);
        }
    }
}

/// Non-temporal 64-byte streaming copy into Write-Combined `UPLOAD` memory
/// (`n >= 256`): keeps Zen 5's 96 MB 3D V-Cache clean and saturates WC buffers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn stream_copy_avx512(mut dst: *mut u8, mut src: *const u8, mut n: usize) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees non-overlapping valid `src` and `dst` of `n` bytes.
    unsafe {
        let mis = (dst as usize) & 63;
        if mis != 0 {
            let head = (64 - mis).min(n);
            std::ptr::copy_nonoverlapping(src, dst, head);
            src = src.add(head);
            dst = dst.add(head);
            n -= head;
        }
        while n >= 256 {
            let v0 = _mm512_loadu_si512(src.cast());
            let v1 = _mm512_loadu_si512(src.add(64).cast());
            let v2 = _mm512_loadu_si512(src.add(128).cast());
            let v3 = _mm512_loadu_si512(src.add(192).cast());
            _mm512_stream_si512(dst.cast(), v0);
            _mm512_stream_si512(dst.add(64).cast(), v1);
            _mm512_stream_si512(dst.add(128).cast(), v2);
            _mm512_stream_si512(dst.add(192).cast(), v3);
            src = src.add(256);
            dst = dst.add(256);
            n -= 256;
        }
        while n >= 64 {
            let v = _mm512_loadu_si512(src.cast());
            _mm512_stream_si512(dst.cast(), v);
            src = src.add(64);
            dst = dst.add(64);
            n -= 64;
        }
        if n > 0 {
            std::ptr::copy_nonoverlapping(src, dst, n);
        }
        _mm_sfence();
    }
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        // (With `crate::host::upq`: a copy of the memory in the card's.)
        let source = from.unwrap_or(&self.memory.buffer);
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory and the bytes of it used.
    pub(super) fn source(&self) -> (&ID3D12Resource, u64) {
        (&self.memory.buffer, self.used)
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

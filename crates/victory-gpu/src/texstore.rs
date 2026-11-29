//! A store of the larger levels of textures the title streams
//! (`VICTORY_TEXTURE_STORE=<folder>`; off).
//!
//! The title streams a texture's levels smallest first, and views it from
//! the first level it holds: a new texture is blurred until its larger
//! levels have been read (its streaming, and ours of its files) and shown,
//! seconds later, and again each time it is streamed out and back in.
//! Measured (run light-1, `crate::texlate`): a slot written while its
//! memory was not there waited 8.7 s on average to be shown.
//!
//! Here, once a texture has been uploaded whole (all levels, from level 0),
//! its levels as the host lays them out are kept, in memory and in the
//! folder, under keys made of its shape and of the bytes of its smaller
//! levels: for each level `k` from which on its levels fill at least
//! `MIN_PREFIX` bytes, the digest of the memory those levels take (the
//! title lays a texture's smaller levels out first, so that is the start of
//! its memory). When a texture of that shape is later first viewed from
//! level `k` with those very bytes there, in this run or a later one, its
//! host copy is made whole at once: levels from `k` on from title memory as
//! always, the larger ones from the store, and its views show them all.
//!
//! What it assumes: two textures of one shape whose smaller levels hold the
//! same bytes (at least `MIN_PREFIX` of them) have the same larger levels.
//! A texture shown wrong would be one of two such. Files are never trimmed.

use std::collections::HashMap;
#[cfg(not(windows))]
use std::io::Read as _;
use std::io::{Seek as _, SeekFrom, Write as _};
#[cfg(windows)]
use std::os::windows::fs::FileExt as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

/// Least bytes of the smaller levels a key is made of.
pub(crate) const MIN_PREFIX: u64 = 32 << 10;
/// Maximum bytes per sequential zone pack file (`pack_XXXX.pak`: 256 MiB each)
/// so texture capture writes sequentially without creating thousands of tiny NTFS files.
const PACK_MAX_BYTES: u64 = 256 << 20;
/// Bytes of levels kept in memory at most (the rest is read from the folder
/// when asked): configurable via `VICTORY_TEXTURE_STORE_RAM_MB` (default:
/// 128 MiB on <= 32 GiB hosts so it never blows Windows commit; 4 GiB otherwise).
fn kept_limit() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_STORE_RAM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or_else(
                || if crate::residency::limited_host_ram() { 128 << 20 } else { 4 << 30 },
                |mb| mb << 20,
            )
    })
}

/// Maximum bytes written to disk per session (`VICTORY_TEXTURE_STORE_DISK_MB`,
/// default 4096 MiB = 4 GiB) so the cache cannot grow unbounded on the SSD.
fn disk_limit() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_STORE_DISK_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(4096 << 20, |mb| mb << 20)
    })
}

/// A texture's shape: width, height, format, levels.
pub(crate) type Shape = [u32; 4];

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key {
    shape: Shape,
    level: u32,
    digest: u128,
}

/// Where a cached texture's larger mip levels live on disk:
/// `pack == 0`: legacy standalone `{blob:032x}.lv` file;
/// `pack >= 1`: slice `[offset, offset + len)` inside sequential `pack_{pack:04}.pak`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct BlobRef {
    pub(crate) blob: u128,
    pub(crate) pack: u32,
    pub(crate) offset: u64,
    pub(crate) len: u32,
}

/// Levels `0..levels` of a texture as the host lays them out, by location.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    loc: BlobRef,
    levels: u32,
}

struct Store {
    folder: PathBuf,
    index: Mutex<HashMap<Key, Entry>>,
    kept: Mutex<HashMap<u128, Arc<Vec<u8>>>>,
    kept_bytes: AtomicU64,
    /// Open read-only handles to `pack_XXXX.pak` files for lock-free `seek_read`
    /// across all `uploads ahead` worker threads (zero per-texture `CreateFile`).
    readers: Mutex<HashMap<u32, Arc<std::fs::File>>>,
    jobs: Mutex<mpsc::Sender<Job>>,
    /// Contents given to it this run (digests of whole textures).
    seen: Mutex<std::collections::HashSet<u128>>,
}

/// Since the start: entries found at startup, textures kept, keys asked,
/// found, blobs read from the folder, bytes written.
pub(crate) static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn pack_path(folder: &std::path::Path, pack: u32) -> PathBuf {
    folder.join(format!("pack_{pack:04}.pak"))
}

fn line_of(key: &Key, entry: &Entry) -> String {
    if entry.loc.pack > 0 {
        format!(
            "{} {} {} {} {} {:032x} {:032x} {} {} {} {}",
            key.shape[0],
            key.shape[1],
            key.shape[2],
            key.shape[3],
            key.level,
            key.digest,
            entry.loc.blob,
            entry.levels,
            entry.loc.pack,
            entry.loc.offset,
            entry.loc.len
        )
    } else {
        format!(
            "{} {} {} {} {} {:032x} {:032x} {}",
            key.shape[0],
            key.shape[1],
            key.shape[2],
            key.shape[3],
            key.level,
            key.digest,
            entry.loc.blob,
            entry.levels
        )
    }
}

fn parse_line(line: &str) -> Option<(Key, Entry)> {
    let mut p = line.split_whitespace();
    let mut n = || p.next();
    let shape = [n()?.parse().ok()?, n()?.parse().ok()?, n()?.parse().ok()?, n()?.parse().ok()?];
    let level = n()?.parse().ok()?;
    let digest = u128::from_str_radix(n()?, 16).ok()?;
    let blob = u128::from_str_radix(n()?, 16).ok()?;
    let levels = n()?.parse().ok()?;
    let (pack, offset, len) = match (n(), n(), n()) {
        (Some(pk), Some(off), Some(ln)) => (pk.parse().ok()?, off.parse().ok()?, ln.parse().ok()?),
        (None, None, None) => (0, 0, 0),
        _ => return None,
    };
    Some((Key { shape, level, digest }, Entry { loc: BlobRef { blob, pack, offset, len }, levels }))
}

fn open_writer_pack(folder: &std::path::Path) -> Option<(u32, u64, std::fs::File)> {
    let mut max_pack = 1u32;
    if let Ok(entries) = std::fs::read_dir(folder) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(s) = name.to_str() else { continue };
            if let Some(num) = s.strip_prefix("pack_").and_then(|r| r.strip_suffix(".pak"))
                && let Ok(id) = num.parse::<u32>()
            {
                max_pack = max_pack.max(id);
            }
        }
    }
    let path = pack_path(folder, max_pack);
    let len = std::fs::metadata(&path).map_or(0, |m| m.len());
    let (pack, off) = if len >= PACK_MAX_BYTES { (max_pack + 1, 0) } else { (max_pack, len) };
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(pack_path(folder, pack)).ok()?;
    let _ = file.seek(SeekFrom::End(0));
    Some((pack, off, file))
}

fn store() -> Option<&'static Store> {
    static STORE: OnceLock<Option<Store>> = OnceLock::new();
    STORE
        .get_or_init(|| {
            let folder = PathBuf::from(std::env::var_os("VICTORY_TEXTURE_STORE").filter(|v| !v.is_empty() && v != "0")?);
            std::fs::create_dir_all(&folder).ok()?;
            let mut index: HashMap<Key, Entry> = HashMap::new();
            let mut seen = std::collections::HashSet::new();
            if let Ok(text) = std::fs::read_to_string(folder.join("index.txt")) {
                for (key, entry) in text.lines().filter_map(parse_line) {
                    if entry.loc.blob != 0 {
                        seen.insert(entry.loc.blob);
                    }
                    match index.get_mut(&key) {
                        Some(prev) if prev.loc.blob != entry.loc.blob => {
                            // Two distinct textures shared this mip-tail prefix:
                            // tombstone the key so lookup never serves the wrong mip 0.
                            prev.loc.blob = 0;
                            prev.loc.len = 0;
                        }
                        Some(_) => {}
                        None => {
                            index.insert(key, entry);
                        }
                    }
                }
            }
            STATS[0].store(index.len() as u64, Relaxed);
            tracing::info!(
                folder = %folder.display(),
                keys = index.len(),
                "texture store: larger levels kept from earlier runs (VICTORY_TEXTURE_STORE)"
            );
            let (send, receive) = mpsc::channel::<Job>();
            let to = folder.clone();
            std::thread::Builder::new()
                .name("texture store".into())
                .spawn(move || {
                    let Ok(mut index_file) =
                        std::fs::OpenOptions::new().create(true).append(true).open(to.join("index.txt"))
                    else {
                        return;
                    };
                    let mut active_pack = open_writer_pack(&to);
                    for job in receive {
                        // (The store is made before this thread's first job.)
                        let Some(store) = store() else {
                            continue;
                        };
                        let Some((blob, bytes, made_keys)) = detile_job(store, job) else {
                            continue;
                        };
                        if STATS[5].load(Relaxed) + bytes.len() as u64 > disk_limit() {
                            continue;
                        }
                        if active_pack.as_ref().is_none_or(|(_, off, _)| *off >= PACK_MAX_BYTES) {
                            let next_id = active_pack.as_ref().map_or(1, |(id, _, _)| id + 1);
                            active_pack = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(pack_path(&to, next_id))
                                .ok()
                                .map(|f| (next_id, 0u64, f));
                        }
                        let Some((pack_id, pack_off, pack_file)) = active_pack.as_mut() else {
                            continue;
                        };
                        let offset = *pack_off;
                        let Ok(len) = u32::try_from(bytes.len()) else {
                            continue;
                        };
                        if pack_file.write_all(&bytes[..]).is_err() || pack_file.flush().is_err() {
                            continue;
                        }
                        *pack_off = offset + u64::from(len);
                        STATS[5].fetch_add(u64::from(len), Relaxed);
                        let loc = BlobRef { blob, pack: *pack_id, offset, len };
                        let mut entries: Vec<(Key, Entry)> = Vec::with_capacity(made_keys.len());
                        {
                            let mut index = store.index.lock().unwrap_or_else(|e| e.into_inner());
                            for k in made_keys {
                                let new_entry = Entry { loc, levels: k.level };
                                match index.get_mut(&k) {
                                    Some(prev) if prev.loc.blob != loc.blob => {
                                        if prev.loc.blob != 0 {
                                            prev.loc.blob = 0;
                                            prev.loc.len = 0;
                                            entries.push((k, *prev));
                                        }
                                    }
                                    Some(_) => {}
                                    None => {
                                        index.insert(k, new_entry);
                                        entries.push((k, new_entry));
                                    }
                                }
                            }
                        }
                        if store.kept_bytes.load(Relaxed) + bytes.len() as u64 <= kept_limit() {
                            store.kept_bytes.fetch_add(bytes.len() as u64, Relaxed);
                            store.kept.lock().unwrap_or_else(|e| e.into_inner()).insert(blob, bytes);
                        }
                        STATS[1].fetch_add(1, Relaxed);
                        let text: String = entries.iter().map(|(k, e)| line_of(k, e) + "\n").collect();
                        let _ = index_file.write_all(text.as_bytes());
                        let _ = index_file.flush();
                    }
                })
                .ok()?;
            Some(Store {
                folder,
                index: Mutex::new(index),
                kept: Mutex::new(HashMap::new()),
                kept_bytes: AtomicU64::new(0),
                readers: Mutex::new(HashMap::new()),
                jobs: Mutex::new(send),
                seen: Mutex::new(seen),
            })
        })
        .as_ref()
}

/// Whether the store is on.
pub(crate) fn on() -> bool {
    store().is_some()
}

/// The levels a key can be made from: those from which on the levels fill
/// at least [`MIN_PREFIX`] bytes and are the start of the memory, with
/// those bytes (`level`, bytes). Not level 0: that is the whole texture.
pub(crate) fn key_levels(layout: &victory_formats::texture::Layout, mips: u32) -> Vec<(u32, u64)> {
    if layout.slices != 1 {
        return Vec::new();
    }
    (1..mips)
        .filter(|&k| crate::resource::read_from(layout, k) == k)
        .map(|k| (k, layout.bytes_from(k)))
        .filter(|&(_, bytes)| bytes >= MIN_PREFIX && bytes < layout.size)
        .collect()
}

/// Rejects all-zero and ultra-low-entropy (solid/uniform) texture byte slices
/// so `texstore` never indexes or prefills ambiguous solid/unfilled buffers.
pub(crate) fn is_usable_sample(bytes: &[u8]) -> bool {
    if bytes.len() < 64 {
        return false;
    }
    let blocks = bytes.len() / 16;
    let step = (blocks / 256).max(1);
    let mut distinct = [0u128; 4];
    let mut count = 0usize;
    let mut any_nonzero = false;
    let mut idx = 0usize;
    while idx < blocks {
        let off = idx * 16;
        let block = u128::from_le_bytes(bytes[off..off + 16].try_into().unwrap());
        if block != 0 {
            any_nonzero = true;
        }
        if !distinct[..count].contains(&block) {
            distinct[count] = block;
            count += 1;
            if count == 4 && any_nonzero {
                return true;
            }
        }
        idx += step;
    }
    false
}

/// A texture of `shape` was read whole: `tiled` is its memory (all levels),
/// `parts` where the host lays out each of its levels (offset, row pitch,
/// rows). Detiled and kept on the store's thread, unless that content is
/// known.
pub(crate) fn keep(
    shape: Shape,
    layout: &victory_formats::texture::Layout,
    tiled: &[u8],
    parts: Vec<(u64, u32, u32)>,
    blob: u128,
) {
    let Some(store) = store() else {
        return;
    };
    if STATS[5].load(Relaxed) >= disk_limit() || !is_usable_sample(tiled) {
        return;
    }
    let blob = if blob != 0 { blob } else { crate::texture::digest(tiled).0 };
    if blob == 0 || !store.seen.lock().unwrap_or_else(|e| e.into_inner()).insert(blob) {
        return;
    }
    let job = Job { shape, layout: layout.clone(), tiled: tiled.to_vec(), parts, blob };
    let _ = store.jobs.lock().unwrap_or_else(|e| e.into_inner()).send(job);
}

/// A texture to keep ([`keep`]).
struct Job {
    shape: Shape,
    layout: victory_formats::texture::Layout,
    tiled: Vec<u8>,
    parts: Vec<(u64, u32, u32)>,
    blob: u128,
}

/// [`keep`]'s detile work on the store's thread: returns the blob digest,
/// detiled levels `0..top`, and index keys to publish once persisted.
fn detile_job(store: &Store, job: Job) -> Option<(u128, Arc<Vec<u8>>, Vec<Key>)> {
    let Job { shape, layout, tiled, parts, blob } = job;
    let keys = key_levels(&layout, shape[3]);
    let &(top, _) = keys.iter().max_by_key(|(k, _)| *k)?;
    let end = parts.get(top as usize)?.0 as usize;
    let made: Vec<Key> = keys
        .iter()
        .filter(|&&(_, bytes)| {
            let len = bytes as usize;
            len <= tiled.len() && is_usable_sample(&tiled[..len])
        })
        .map(|&(level, bytes)| Key { shape, level, digest: crate::texture::digest(&tiled[..bytes as usize]).0 })
        .collect();
    if made.is_empty() {
        return None;
    }
    {
        let index = store.index.lock().unwrap_or_else(|e| e.into_inner());
        if made.iter().all(|k| index.get(k).is_some_and(|e| e.loc.blob == blob || e.loc.blob == 0)) {
            return None;
        }
    }
    // Levels `0..top`, the ones a key can stand for.
    let mut levels = vec![0u8; end];
    for (i, &(at, pitch, rows)) in parts.iter().take(top as usize).enumerate() {
        let (at, pitch, rows) = (at as usize, pitch as usize, rows as usize);
        let len = (pitch * rows).min(end.saturating_sub(at));
        layout.detile(&tiled, i as u32, 0, &mut levels[at..at + len], pitch, len).ok()?;
    }
    if !is_usable_sample(&levels) {
        return None;
    }
    Some((blob, Arc::new(levels), made))
}

/// Fast in-memory index lookup for `shape` first viewed from `level` with
/// smaller-level bytes `smaller` (~1 us, zero disk I/O): returns the on-disk
/// [`BlobRef`] so an async `uploads ahead` worker can load and copy it off-thread.
pub(crate) fn lookup(shape: Shape, level: u32, smaller: &[u8]) -> Option<BlobRef> {
    let store = store()?;
    if !is_usable_sample(smaller) {
        return None;
    }
    STATS[2].fetch_add(1, Relaxed);
    let key = Key { shape, level, digest: crate::texture::digest(smaller).0 };
    let entry = *store.index.lock().unwrap_or_else(|e| e.into_inner()).get(&key)?;
    if entry.levels != level || entry.loc.blob == 0 {
        return None;
    }
    STATS[3].fetch_add(1, Relaxed);
    Some(entry.loc)
}

/// Reads the detiled larger levels named by `loc` (from RAM cache if present,
/// else via lock-free `seek_read` on the sequential `pack_XXXX.pak` handle or
/// legacy `{blob:032x}.lv` file). Called off-thread by `uploads ahead` workers.
pub(crate) fn load(loc: BlobRef) -> Option<Arc<Vec<u8>>> {
    let store = store()?;
    if let Some(bytes) = store.kept.lock().unwrap_or_else(|e| e.into_inner()).get(&loc.blob).cloned() {
        return Some(bytes);
    }
    let raw = if loc.pack > 0 {
        let file = {
            let mut readers = store.readers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(f) = readers.get(&loc.pack) {
                f.clone()
            } else {
                let opened = Arc::new(std::fs::File::open(pack_path(&store.folder, loc.pack)).ok()?);
                readers.insert(loc.pack, opened.clone());
                opened
            }
        };
        let mut buf = vec![0u8; loc.len as usize];
        #[cfg(windows)]
        {
            let mut got = 0usize;
            while got < buf.len() {
                let n = file.seek_read(&mut buf[got..], loc.offset + got as u64).ok()?;
                if n == 0 {
                    return None;
                }
                got += n;
            }
        }
        #[cfg(not(windows))]
        {
            let mut f = file.try_clone().ok()?;
            f.seek(SeekFrom::Start(loc.offset)).ok()?;
            f.read_exact(&mut buf).ok()?;
        }
        buf
    } else {
        std::fs::read(store.folder.join(format!("{:032x}.lv", loc.blob))).ok()?
    };
    let bytes = Arc::new(raw);
    STATS[4].fetch_add(1, Relaxed);
    if store.kept_bytes.load(Relaxed) + bytes.len() as u64 <= kept_limit() {
        store.kept_bytes.fetch_add(bytes.len() as u64, Relaxed);
        store.kept.lock().unwrap_or_else(|e| e.into_inner()).insert(loc.blob, bytes.clone());
    }
    Some(bytes)
}

/// The line for the memory lines.
pub(crate) fn line() -> Option<String> {
    let store = store()?;
    let [at_start, kept, asked, found, read, written] = [0, 1, 2, 3, 4, 5].map(|i| STATS[i].load(Relaxed));
    Some(format!(
        "texture store (VICTORY_TEXTURE_STORE), since the start: {at_start} keys from earlier runs, {kept} textures kept \
         ({} MB written, {} MB held in memory), {asked} first views from a smaller level asked, {found} found ({read} read \
         from the folder), {} host copies made whole from it",
        written >> 20,
        store.kept_bytes.load(Relaxed) >> 20,
        PREFILLED.load(Relaxed)
    ))
}

/// Host copies whose larger levels a list copied from the store.
pub(crate) static PREFILLED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_lines_read_back() {
        let key = Key { shape: [1024, 512, 71, 11], level: 3, digest: 0x0123_4567_89ab_cdef_0011_2233_4455_6677 };
        let legacy = Entry {
            loc: BlobRef { blob: 0xffee_ddcc_bbaa_9988_7766_5544_3322_1100, pack: 0, offset: 0, len: 0 },
            levels: 3,
        };
        let (k, e) = parse_line(&line_of(&key, &legacy)).expect("legacy line");
        assert_eq!((k, e), (key, legacy));
        let packed = Entry {
            loc: BlobRef { blob: 0xffee_ddcc_bbaa_9988_7766_5544_3322_1100, pack: 2, offset: 65536, len: 524288 },
            levels: 3,
        };
        let (k2, e2) = parse_line(&line_of(&key, &packed)).expect("packed line");
        assert_eq!((k2, e2), (key, packed));
        assert!(parse_line("1 2 3").is_none());
    }
}

//! isim: mtlvk's startup timeline and its on-disk cache's key.
//!
//! **Timeline** (on stderr, so in the boot's mtlvk.log; MTLVK_TIMES=0 turns it off). Each milestone's first time is one
//! line, `mtlvk startup: <name> +<s> s`, the seconds since main began; `main` also gives the wall clock (to line it up
//! with the boot's t0 and the frame/home times of build.sh) and the time from the process's exec to main. Milestones:
//! `instance` (Vulkan loader + instance), `devices` (physical devices enumerated and described), `device` (the
//! runtime's Device made, its pipeline cache seeded), `listening`, then the first `conn` (metalhostd connected),
//! `hello`, `lib` (first MTLLibrary), `cps` / `rps` (first compute / render pipeline state), `surface` (first texture
//! over a buffer: CoreAnimation's IOSurface-backed layers), `commit` (first command buffer) and `done` (its
//! completion sent back). After `listening`, the runtime's pipeline counters at +1, 2, 5, 10, 20, 30, 60, 120 and
//! 300 s, a line each time they changed: pipelines the driver made and its time in vkCreate*Pipelines, functions the
//! translator lowered and its time, and what came from the cache directory instead (lowerings and render records).
//! With a warm cache the driver's time is the pipeline cache's hits, and `lowered` stays near 0.
//!
//! **Cache key** ([`cache_dir`]): with MTLVK_CACHE_ROOT=<root> (build.sh points it into the device's data dir, so a
//! golden carries it), the runtime's cache directory (its VkPipelineCache blob and its lowerings) is
//! `<root>/<driverUUID>-<driverVersion>-<mtlvk build id>`. The runtime keys its blob by the driver's 32-byte pipeline
//! cache header and its lowerings by the translator's versions on its own; the directory adds the GPU driver and this
//! exact mtlvk build (its GNU build id), so a new driver or a new mtlvk starts from an empty directory instead of
//! trusting the old one's files, and nothing two builds wrote is ever mixed. The newest MTLVK_CACHE_KEEP (default 2)
//! directories of that form are kept, the rest removed on a thread of their own after the device is up.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

static T0: OnceLock<Instant> = OnceLock::new();
static ON: OnceLock<bool> = OnceLock::new();
static SEEN: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy)]
pub enum Mark {
    Instance,
    Devices,
    Device,
    Listening,
    Conn,
    Hello,
    Lib,
    Cps,
    Rps,
    Surface,
    Commit,
    Done,
}

impl Mark {
    fn name(self) -> &'static str {
        match self {
            Mark::Instance => "instance",
            Mark::Devices => "devices",
            Mark::Device => "device",
            Mark::Listening => "listening",
            Mark::Conn => "conn",
            Mark::Hello => "hello",
            Mark::Lib => "lib",
            Mark::Cps => "cps",
            Mark::Rps => "rps",
            Mark::Surface => "surface",
            Mark::Commit => "commit",
            Mark::Done => "done",
        }
    }
}

fn on() -> bool {
    *ON.get_or_init(|| std::env::var("MTLVK_TIMES").map_or(true, |v| v != "0"))
}

fn since() -> f64 {
    T0.get().map_or(0.0, |t| t.elapsed().as_secs_f64())
}

/// main's first step: the timeline's zero, and its first line.
pub fn init() {
    T0.get_or_init(Instant::now);
    if !on() {
        return;
    }
    let wall = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs_f64();
    let exec = exec_to_main().map_or(String::new(), |s| format!(", exec->main {s:.2} s"));
    eprintln!("mtlvk startup: main +0.000 s (wall {wall:.3}{exec})");
}

/// Seconds from this process's start (/proc/self/stat starttime, in clock ticks since boot) to now (/proc/uptime):
/// the exec, the dynamic loader and Rust's start, at the clock tick's resolution (10 ms).
fn exec_to_main() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // the fields after the command's closing parenthesis: state is field 3, starttime field 22
    let rest = &stat[stat.rfind(')')? + 2..];
    let start: f64 = rest.split(' ').nth(19)?.parse().ok()?;
    let uptime: f64 = std::fs::read_to_string("/proc/uptime").ok()?.split(' ').next()?.parse().ok()?;
    // SAFETY: plain libc call.
    let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64;
    (hz > 0.0).then(|| (uptime - start / hz).max(0.0))
}

/// A milestone: its first time is a line, later ones cost one atomic.
pub fn mark(m: Mark) {
    let bit = 1u32 << m as u32;
    if SEEN.load(Relaxed) & bit != 0 || SEEN.fetch_or(bit, Relaxed) & bit != 0 || !on() {
        return;
    }
    eprintln!("mtlvk startup: {} +{:.3} s", m.name(), since());
}

/// The milestone of a request, where it has one.
pub fn op(op: u32) {
    use crate::proto::*;
    let m = match op {
        HELLO => Mark::Hello,
        LIB_NEW => Mark::Lib,
        CPS_NEW => Mark::Cps,
        RPS_NEW => Mark::Rps,
        TEX_NEW_BUF => Mark::Surface,
        CB_COMMIT => Mark::Commit,
        _ => return,
    };
    mark(m);
}

/// The runtime's cache directory, once open_device chose it.
pub static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// After `listening`: the runtime's pipeline counters at fixed times, a line where they changed.
pub fn watch(device: metal2vulkan_runtime::Device) {
    if !on() {
        return;
    }
    let cache = CACHE_DIR.get().cloned();
    let base = since();
    let _ = std::thread::Builder::new().name("startup".into()).spawn(move || {
        let mut last = (u64::MAX, 0, 0, 0, 0);
        for at in [1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0] {
            let wait = base + at - since();
            if wait > 0.0 {
                std::thread::sleep(Duration::from_secs_f64(wait));
            }
            let m = device.counters().metrics();
            let now = (m.pipelines_created, m.translations, m.translations_loaded, m.render_records_read, m.pipeline_creation_nanos);
            if now == last {
                continue;
            }
            last = now;
            line(&m, cache.as_deref());
        }
    });
}

/// The counters line, once more (at a stop).
pub fn report(device: &metal2vulkan_runtime::Device) {
    if on() {
        line(&device.counters().metrics(), CACHE_DIR.get().map(PathBuf::as_path));
    }
}

fn line(m: &metal2vulkan_runtime::Metrics, cache: Option<&Path>) {
    eprintln!(
        "mtlvk startup: +{:.3} s: pipelines {} ({} ms in the driver), lowered {} ({} ms in the translator), from the cache dir: {} lowerings, {} render records{}",
        since(),
        m.pipelines_created,
        m.pipeline_creation_nanos / 1_000_000,
        m.translations,
        m.translation_nanos / 1_000_000,
        m.translations_loaded,
        m.render_records_read,
        cache.map_or(" (no cache dir)".to_string(), |d| format!(", {} KB in {}", dir_kb(d), d.display())),
    );
}

fn dir_kb(d: &Path) -> u64 {
    fn walk(d: &Path) -> u64 {
        std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => walk(&e.path()),
            Ok(_) => e.metadata().map_or(0, |m| m.len()),
            Err(_) => 0,
        }).sum()
    }
    walk(d) >> 10
}

// ------------------------------------------------------------------ the cache directory's key

/// This executable's GNU build id in hex (the linker's note, which build.rs asks for), else its size and mtime.
pub fn build_id() -> String {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        gnu_build_id("/proc/self/exe").unwrap_or_else(|| {
            let m = std::fs::metadata("/proc/self/exe").ok();
            let mtime = m.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
            format!("s{:x}m{mtime:x}", m.map_or(0, |m| m.len()))
        })
    })
    .clone()
}

/// The NT_GNU_BUILD_ID note of an ELF64 little-endian file, read from its PT_NOTE segments.
fn gnu_build_id(path: &str) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let mut eh = [0u8; 64];
    f.read_exact(&mut eh).ok()?;
    if &eh[..4] != b"\x7fELF" || eh[4] != 2 || eh[5] != 1 {
        return None;
    }
    let u16_at = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as u64;
    let u32_at = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as u64;
    let u64_at = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let (phoff, phentsize, phnum) = (u64_at(&eh, 0x20), u16_at(&eh, 0x36), u16_at(&eh, 0x38));
    if phentsize < 56 || phnum > 256 {
        return None;
    }
    let mut ph = vec![0u8; (phentsize * phnum) as usize];
    f.seek(SeekFrom::Start(phoff)).ok()?;
    f.read_exact(&mut ph).ok()?;
    for i in 0..phnum as usize {
        let p = &ph[i * phentsize as usize..];
        if u32_at(p, 0) != 4 {
            continue; // PT_NOTE
        }
        let (off, size) = (u64_at(p, 8), u64_at(p, 0x20));
        if size > 1 << 16 {
            continue;
        }
        let mut n = vec![0u8; size as usize];
        f.seek(SeekFrom::Start(off)).ok()?;
        f.read_exact(&mut n).ok()?;
        let mut o = 0usize;
        while o + 12 <= n.len() {
            let (namesz, descsz, kind) = (u32_at(&n, o) as usize, u32_at(&n, o + 4) as usize, u32_at(&n, o + 8));
            let name = o + 12;
            let desc = name + ((namesz + 3) & !3);
            let end = desc + ((descsz + 3) & !3);
            if end > n.len() {
                break;
            }
            if kind == 3 && namesz == 4 && &n[name..name + 4] == b"GNU\0" && descsz > 0 {
                return Some(n[desc..desc + descsz].iter().map(|b| format!("{b:02x}")).collect());
            }
            o = end;
        }
    }
    None
}

/// `<root>/<driverUUID>-<driverVersion>-<build id>`, made and its mtime set to now, the others of that form past the
/// newest MTLVK_CACHE_KEEP (default 2, this one counted) removed on a thread of their own.
pub fn cache_dir(root: &Path, driver_uuid: &str, driver_version: u32) -> PathBuf {
    let build = build_id();
    let name = format!("{}-{driver_version:08x}-{}", if driver_uuid.is_empty() { "nodriver" } else { driver_uuid }, &build[..build.len().min(16)]);
    let dir = root.join(&name);
    if std::fs::create_dir_all(&dir).is_ok() {
        if let Ok(c) = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(dir.as_os_str())) {
            // SAFETY: a valid path; null times = now.
            unsafe { libc::utimensat(libc::AT_FDCWD, c.as_ptr(), std::ptr::null(), 0) };
        }
    }
    let keep = std::env::var("MTLVK_CACHE_KEEP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).max(1);
    let root = root.to_path_buf();
    let _ = std::thread::Builder::new().name("cache-prune".into()).spawn(move || prune(&root, &name, keep));
    dir
}

/// A directory name cache_dir makes: hex (or "nodriver"), dash, 8 hex digits, dash, the build's key.
fn ours(n: &str) -> bool {
    let mut parts = n.splitn(3, '-');
    let (Some(a), Some(b), Some(c)) = (parts.next(), parts.next(), parts.next()) else { return false };
    let hex = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit());
    (a == "nodriver" || (a.len() == 32 && hex(a))) && b.len() == 8 && hex(b) && !c.is_empty() && c.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn prune(root: &Path, mine: &str, keep: usize) {
    let mut dirs: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(|n| n != mine && ours(n)) && e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| (e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), e.path()))
        .collect();
    dirs.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, d) in dirs.into_iter().skip(keep - 1) {
        match std::fs::remove_dir_all(&d) {
            Ok(()) => eprintln!("mtlvk: cache {} removed (another driver or mtlvk build; MTLVK_CACHE_KEEP {keep})", d.display()),
            Err(e) => eprintln!("mtlvk: cache {}: not removed: {e}", d.display()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names_its_own_dirs() {
        assert!(ours("0123456789abcdef0123456789abcdef-01800003-9a8b7c6d5e4f3a2b"));
        assert!(ours("nodriver-00000000-s1f00m65f0a1b2"));
        assert!(!ours("translations"));
        assert!(!ours("pipelines-0011"));
        assert!(!ours("0123-01800003-x"));
        assert!(!ours("0123456789abcdef0123456789abcdef-0180003-9a8b"));
    }
    #[test]
    fn reads_its_build_id() {
        // the test binary is linked with build.rs's --build-id too
        let id = gnu_build_id("/proc/self/exe").expect("a GNU build id");
        assert_eq!(id.len(), 40);
    }
    #[test]
    fn keeps_the_newest() {
        let root = std::env::temp_dir().join(format!("mtlvk-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let names = ["nodriver-00000000-a1", "nodriver-00000000-a2", "nodriver-00000000-a3", "nodriver-00000000-a4"];
        for (i, n) in names.iter().enumerate() {
            std::fs::create_dir_all(root.join(n).join("translations")).unwrap();
            let c = std::ffi::CString::new(root.join(n).to_str().unwrap()).unwrap();
            let t = [libc::timespec { tv_sec: 1_000_000 + i as i64, tv_nsec: 0 }; 2];
            // SAFETY: valid path and times.
            unsafe { libc::utimensat(libc::AT_FDCWD, c.as_ptr(), t.as_ptr(), 0) };
        }
        std::fs::create_dir_all(root.join("other")).unwrap();
        prune(&root, "nodriver-00000000-a1", 2);
        let mut left: Vec<String> = std::fs::read_dir(&root).unwrap().flatten().map(|e| e.file_name().into_string().unwrap()).collect();
        left.sort();
        assert_eq!(left, ["nodriver-00000000-a1", "nodriver-00000000-a4", "other"]);
        std::fs::remove_dir_all(&root).unwrap();
    }
}

//! On-disk executables for the runtime's frameworks that embed XPC services.
//!
//! iOS 27 ships many frameworks' executables only in the dyld shared cache; their on-disk trees keep the Info.plist,
//! resources and XPCServices/*.xpc. Without the on-disk executable CFBundle / xpc_bundle / launchd_sim cannot always
//! resolve the framework for its embedded services, so lookups of those services fail ("No such process"): Metal's
//! MTLCompilerService (a LaunchDaemon for the label breaks multi-instance create-copy), MobileInstallation's
//! com.apple.MobileInstallationHelperService (#279: launchd_sim "Failed to bootstrap path ... MobileInstallation,
//! error = 2", so installcoordinationd made no staging dir and every install failed with IXErrorDomain code 2).
//! So every such framework's executable is extracted from the cache into the framework (`ipsw dyld extract`),
//! once per runtime: when it is fetched, and when a device on it is set up (mksimdevice, which a boot also runs:
//! there it is one read of the marker). libarm64jit hides every cached image's path from dyld_sim, which keeps the
//! cache's copy (linux/arm64jit/host.cpp); only CFBundle and xpc see the files. runtimes/ is never committed.
use crate::dyldcache::Cache;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use tracing::{info, warn};

/// In RuntimeRoot: the UUID of the cache whose frameworks were all extracted
const MARK: &str = ".x86sim-service-frameworks";

/// The cache's framework images (paths relative to RuntimeRoot) whose framework has XPC services but no executable
/// on disk
pub fn missing(runtime: &Path, cache: &Cache) -> Vec<String> {
    let mut v: Vec<String> = cache
        .images
        .iter()
        .filter_map(|i| {
            let rel = i.path.strip_prefix('/')?;
            let fw = Path::new(rel).parent()?;
            if fw.extension().is_none_or(|e| e != "framework") {
                return None;
            }
            let xpcs = std::fs::read_dir(runtime.join(fw).join("XPCServices")).ok()?;
            let has = xpcs.flatten().any(|e| e.path().extension().is_some_and(|x| x == "xpc"));
            (has && !std::fs::metadata(runtime.join(rel)).is_ok_and(|m| m.len() > 0)).then(|| rel.to_string())
        })
        .collect();
    v.sort();
    v.dedup();
    v
}

/// One `ipsw dyld extract` of a framework holds ~2.4-3.4 GB RSS while it reads the cache (x86sim#264)
const IPSW_JOB_MB: f64 = 3500.0;
/// MemAvailable left for the rest of the host (and the boot that is waiting) while the extracts run
const IPSW_RESERVE_MB: f64 = 2048.0;

/// How many `ipsw dyld extract` run at once: half the CPUs, at most 6, and no more than `avail_mb` (MemAvailable)
/// holds after the reserve, never fewer than 1. Six at once on a 32 GB host with full swap had the kernel kill
/// processes twice in one boot (x86sim#264), and as the marker is written only when every extract succeeds, the
/// next boot ran out of memory again.
fn extract_jobs(cpus: usize, avail_mb: f64) -> usize {
    let by_cpu = (cpus / 2).clamp(1, 6);
    let by_mem = ((avail_mb - IPSW_RESERVE_MB) / IPSW_JOB_MB).floor().max(1.0) as usize;
    by_cpu.min(by_mem)
}

/// What the extracts may use: MemAvailable, or less when this process's cgroup (or one above it) has a memory.max
/// (a container, a systemd unit with MemoryMax) and less room left under it. /proc/meminfo shows the whole host there.
fn mem_for_extracts_mb() -> f64 {
    let host = crate::limits::mem_available_mb();
    let own = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    cgroup_room_mb(&own, Path::new("/sys/fs/cgroup")).map_or(host, |c| c.min(host))
}

/// [`cgroup_room_up_mb`] of the cgroup v2 path in `proc_cgroup` (/proc/self/cgroup). None too without a v2 path.
fn cgroup_room_mb(proc_cgroup: &str, root: &Path) -> Option<f64> {
    let path = proc_cgroup.lines().find_map(|l| l.strip_prefix("0::"))?.trim().trim_start_matches('/');
    cgroup_room_up_mb(&root.join(path), root, &["inactive_file"])
}

/// A cgroup's memory.max in MB, None without a limit
pub(crate) fn cgroup_max_mb(dir: &Path) -> Option<f64> {
    std::fs::read_to_string(dir.join("memory.max")).ok()?.trim().parse::<f64>().ok().map(|b| b / 1048576.0)
}

/// MB in use in a cgroup: memory.current without the page cache that can be dropped, `cache` in memory.stat
pub(crate) fn cgroup_used_mb(dir: &Path, cache: &[&str]) -> Option<f64> {
    let cur = std::fs::read_to_string(dir.join("memory.current")).ok()?.trim().parse::<f64>().ok()?;
    let stat = std::fs::read_to_string(dir.join("memory.stat")).unwrap_or_default();
    let free: f64 = stat.lines().filter_map(|l| l.split_once(' ')).filter(|(k, _)| cache.contains(k)).filter_map(|(_, v)| v.trim().parse::<f64>().ok()).sum();
    Some((cur - free).max(0.0) / 1048576.0)
}

/// The least room under a memory.max of the cgroup `dir` and those above it up to `root`, in MB: memory.max less what
/// is in use. None: no limit anywhere up the tree.
pub(crate) fn cgroup_room_up_mb(dir: &Path, root: &Path, cache: &[&str]) -> Option<f64> {
    let room = |d: &Path| Some((cgroup_max_mb(d)? - cgroup_used_mb(d, cache).unwrap_or(0.0)).max(0.0));
    dir.ancestors().enumerate().take_while(|(n, d)| *n == 0 || d.starts_with(root)).filter_map(|(_, d)| room(d)).reduce(f64::min)
}

/// Holds `RuntimeRoot/.x86sim-service-frameworks.lock` (flock, released on drop): two devices set up on one new
/// runtime at once would each start their own extracts, twice the memory (x86sim#264)
struct ExtractLock(#[allow(dead_code)] Option<std::fs::File>);

impl ExtractLock {
    fn take(runtime: &Path) -> ExtractLock {
        use std::os::fd::AsRawFd;
        let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(runtime.join(format!("{MARK}.lock")));
        // no lock file (a read-only runtime): extract without it, as before
        let Ok(f) = f else { return ExtractLock(None) };
        while unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 {
            if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                return ExtractLock(None);
            }
        }
        ExtractLock(Some(f))
    }
}

/// Extracts what `missing` lists (a few ipsw at a time), then marks the runtime done. Already done for this cache:
/// one file read. `scratch`: ipsw's output (not /tmp).
pub fn ensure(runtime: &Path, scratch: &Path) -> Result<()> {
    let mark = runtime.join(MARK);
    let cache = Cache::open(runtime)?;
    let uuid = cache.uuid_hex();
    if std::fs::read_to_string(&mark).is_ok_and(|s| s.trim() == uuid) {
        return Ok(());
    }
    // another setup on this runtime may be extracting: wait for it, then look again (it may have marked it done)
    let _lock = ExtractLock::take(runtime);
    if std::fs::read_to_string(&mark).is_ok_and(|s| s.trim() == uuid) {
        return Ok(());
    }
    let todo = missing(runtime, &cache);
    drop(cache);
    if !todo.is_empty() {
        info!("extracting {} frameworks with XPC services from the dyld cache (once per runtime)...", todo.len());
        let t0 = std::time::Instant::now();
        let main = Cache::cache_dir(runtime).join(crate::dyldcache::CACHE_NAME);
        let next = AtomicUsize::new(0);
        let failed = Mutex::new(Vec::new());
        let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
        let avail = mem_for_extracts_mb();
        let n = extract_jobs(cpus, avail).min(todo.len());
        info!("{n} ipsw at a time ({cpus} CPUs, {avail:.0} MB available)");
        std::thread::scope(|s| {
            for _ in 0..n {
                s.spawn(|| loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(rel) = todo.get(k) else { break };
                    if let Err(e) = extract(&main, runtime, rel, &scratch.join(format!("cachefw-{}-{k}", std::process::id()))) {
                        failed.lock().unwrap().push(format!("{rel}: {e:#}"));
                    }
                });
            }
        });
        let failed = failed.into_inner().unwrap();
        info!("extracted {} frameworks in {:.0} s", todo.len() - failed.len(), t0.elapsed().as_secs_f64());
        // not marked: the next device setup tries the ones that failed again
        anyhow::ensure!(failed.is_empty(), "{} of {} not extracted, their XPC services will not start: {}", failed.len(), todo.len(), failed.join("; "));
    }
    std::fs::write(&mark, format!("{uuid}\n")).with_context(|| format!("writing {}", mark.display()))
}

/// `ensure` with its failure as a warning (a device without these still boots; their services don't start)
pub fn ensure_or_warn(runtime: &Path, scratch: &Path) {
    if let Err(e) = ensure(runtime, scratch) {
        warn!("framework executables in {}: {e:#}", runtime.display());
    }
}

/// `rel` by its install path (ClockKit, LinkPresentation, ... have the same name in Frameworks and PrivateFrameworks)
fn extract(cache: &Path, runtime: &Path, rel: &str, tmp: &Path) -> Result<()> {
    let out = runtime.join(rel);
    let name = out.file_name().context("no name")?.to_string_lossy().into_owned();
    let _ = std::fs::remove_dir_all(tmp);
    std::fs::create_dir_all(tmp)?;
    let r = (|| {
        let st = std::process::Command::new("ipsw")
            .args(["dyld", "extract"])
            .arg(cache)
            .arg(format!("/{rel}"))
            .arg("-o")
            .arg(tmp)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map_err(|e| anyhow::anyhow!("need ipsw (dyld extract): {e}"))?;
        let got = tmp.join(&name);
        anyhow::ensure!(st.success() && got.is_file(), "ipsw dyld extract gave no {name}");
        // copy + rename: another device being set up on this runtime never sees a partial file
        let part = PathBuf::from(format!("{}.extract.{}", out.display(), std::process::id()));
        std::fs::copy(&got, &part)?;
        std::fs::set_permissions(&part, std::os::unix::fs::PermissionsExt::from_mode(0o755))?;
        std::fs::rename(&part, &out).inspect_err(|_| {
            let _ = std::fs::remove_file(&part);
        })?;
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(tmp);
    r
}

#[cfg(test)]
mod tests {
    use super::extract_jobs;

    #[test]
    fn extract_jobs_follow_cpus_and_memory() {
        // plenty of memory: half the CPUs, at most 6
        assert_eq!(extract_jobs(32, 120_000.0), 6);
        assert_eq!(extract_jobs(8, 120_000.0), 4);
        assert_eq!(extract_jobs(1, 120_000.0), 1);
        // the #264 host: 32 GB, swap full, ~12 GB available: 2 at a time, not 6
        assert_eq!(extract_jobs(32, 12_000.0), 2);
        // little or no memory (or /proc/meminfo unreadable): still one
        assert_eq!(extract_jobs(32, 3_000.0), 1);
        assert_eq!(extract_jobs(32, 0.0), 1);
    }

    #[test]
    fn cgroup_room_is_the_tightest_limit_up_the_tree() {
        let t = std::env::temp_dir().join(format!("cachefw-cg-{}", std::process::id()));
        let leaf = t.join("a.slice/b.scope");
        std::fs::create_dir_all(&leaf).unwrap();
        let mb = |n: u64| (n * 1048576).to_string();
        // the scope: no limit; the slice: 8 GB max, 5 GB in use of which 1 GB droppable cache -> 4 GB room
        std::fs::write(leaf.join("memory.max"), "max\n").unwrap();
        std::fs::write(leaf.join("memory.current"), mb(1024)).unwrap();
        std::fs::write(t.join("a.slice/memory.max"), mb(8192)).unwrap();
        std::fs::write(t.join("a.slice/memory.current"), mb(5120)).unwrap();
        std::fs::write(t.join("a.slice/memory.stat"), format!("anon 1\ninactive_file {}\nactive_file 2\n", mb(1024))).unwrap();
        assert_eq!(super::cgroup_room_mb("0::/a.slice/b.scope\n", &t), Some(4096.0));
        assert_eq!(super::cgroup_used_mb(&t.join("a.slice"), &["inactive_file"]), Some(4096.0));
        assert_eq!(super::cgroup_used_mb(&t.join("a.slice"), &[]), Some(5120.0));
        assert_eq!(super::cgroup_used_mb(&t, &[]), None);
        // a tighter limit lower down wins
        std::fs::write(leaf.join("memory.max"), mb(2048)).unwrap();
        assert_eq!(super::cgroup_room_mb("0::/a.slice/b.scope\n", &t), Some(1024.0));
        // over the limit: no room, not negative
        std::fs::write(leaf.join("memory.current"), mb(4096)).unwrap();
        assert_eq!(super::cgroup_room_mb("0::/a.slice/b.scope\n", &t), Some(0.0));
        // no limit anywhere, or cgroup v1 only
        assert_eq!(super::cgroup_room_mb("0::/elsewhere\n", &t), None);
        assert_eq!(super::cgroup_room_mb("4:memory:/a.slice\n", &t), None);
        std::fs::remove_dir_all(&t).ok();
    }
}

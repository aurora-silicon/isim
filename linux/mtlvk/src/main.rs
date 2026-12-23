//! mtlvk: the native Linux half of x86Sim's Metal stand-in for the iOS simulator.
//!
//! metalhostd (a Darling process running Apple's MTLSimImplementation over our MTLDevice classes) connects
//! here over a Unix socket and forwards Metal objects and command buffers in the VKMTL protocol
//! (host/metalhostd/vkmtl_proto.h). mtlvk executes them on Vulkan through metal2vulkan-runtime. Buffer memory is
//! shared without copying: metalhostd passes the memfd behind each MTLBuffer (Darling syscall 599) and
//! mtlvk maps it and imports the pages into Vulkan (VK_EXT_external_memory_host).
//!
//! Usage: see USAGE

#[macro_use]
mod log; // first: its eprintln! is for the modules after it

mod bufstate;
mod conn;
mod gpus;
mod hang;
mod limits;
mod memstat;
mod offers;
mod prof;
mod proto;
mod startup;
mod udmabuf;

use metal2vulkan_runtime::Device;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixListener;

pub const DEFAULT_SOCKET: &str = "var/run/mtlvk.sock";

const USAGE: &str = "usage: mtlvk [SOCKET]      serve phones on SOCKET (default: var/run/mtlvk.sock, relative to the repo root)
       mtlvk selftest      memfd import, clear, blits on this GPU; no Darling needed
       mtlvk selftest-compute [METALLIB]
                           kernels of METALLIB (default: the probe library in tests/metal/shaders/probe_metallib.h)
       mtlvk --list-gpus   every Vulkan device as JSON: name, type, driver, the id MTLVK_DEVICE_ID takes, and each item
                           of the runtime's floor it lacks (gpus.rs)
       mtlvk --floor       the same devices in words: each item of the floor one lacks, a line each";

extern "C" fn on_usr1(_: libc::c_int) {
    conn::STATS_REQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// isim: the device the stop paths quiesce (`stop`), once it is made.
static DEVICE: std::sync::OnceLock<Device> = std::sync::OnceLock::new();

/// isim: SIGTERM and SIGINT, blocked in main before any other thread starts (so every thread inherits the mask), are
/// taken by this thread with sigwait and end mtlvk through `stop`: the runtime writes the pipeline cache's blob only
/// where it doubled since its last write, at a quiesce or at the device's drop, and a plain kill or exit() did
/// neither, so a boot's stop (build.sh shutdown, the golden's) lost up to half of what that boot compiled.
fn block_term() -> libc::sigset_t {
    // SAFETY: a zeroed sigset filled by sigemptyset/sigaddset, then the calling thread's mask.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGTERM);
        libc::sigaddset(&mut set, libc::SIGINT);
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        set
    }
}

fn start_term(set: libc::sigset_t) {
    let _ = std::thread::Builder::new().name("term".into()).spawn(move || {
        let mut sig = 0;
        // SAFETY: waits for a signal of the set this process blocked.
        while unsafe { libc::sigwait(&set, &mut sig) } != 0 {}
        eprintln!("mtlvk: signal {sig}: stopping");
        stop(0)
    });
}

/// isim: the end of a serving mtlvk: quiesce the device (MTLVK_QUIESCE seconds, default 3: its pipeline cache's blob
/// written where it changed), then _exit, as the runtime's README asks.
pub fn stop(code: i32) -> ! {
    conn::icb_readback_total();
    if let Some(d) = DEVICE.get() {
        startup::report(d);
        let secs = std::env::var("MTLVK_QUIESCE").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(3.0);
        if secs > 0.0 {
            let t = std::time::Instant::now();
            let ok = d.quiesce(std::time::Duration::from_secs_f64(secs));
            eprintln!("mtlvk: quiesced in {:.3} s ({})", t.elapsed().as_secs_f64(), if ok { "caches written" } else { "past the deadline" });
        }
    }
    quit(code)
}

/// The device mtlvk serves every phone on, among the Vulkan devices above metal2vulkan-runtime's floor:
/// MTLVK_DEVICE_ID's (a GPU's "<deviceUUID>,<vendor>:<device>", or "cpu" for lavapipe; gpus.rs), else MTLVK_DEVICE=<n>'s
/// (the n-th, in the loader's order); with neither set (or auto) a discrete GPU, an integrated one, the first, a CPU
/// device last. A choice that is not there is an error, never another device.
///
/// Triangle acceleration structures only in a build with the `ray-tracing-test` feature, the suite and selftest
/// kits': the driver may reserve substantial ray tracing state at device creation, and no simulator client can use
/// ray tracing yet. No environment variable turns them on. HELLO offers acceleration structures to metalhostd
/// (`supportsRaytracing`) only where a kernel can use them: on the native build, and on a plain build only where the
/// translator lowers ray queries (conn/rt.rs `accel_refusal`).
///
/// Dropped with the new runtime (metal2vulkan-runtime 0.2, upstream's rewrite): the old runtime's x86Sim RAM 2 options.
/// - METAL2VULKAN_QUEUES=8: the new runtime takes one VkQueue for its work and a second for presenting, not the
///   family's 16.
/// - The in-memory memo (MTLVK_MEMO_MB): the new runtime keeps the last 1,024 compiled contents by its own rule, and
///   its lowerings on disk in `pipeline_cache_dir` (MTLVK_PIPELINE_CACHE, default $XDG_CACHE_HOME/metal2vulkan-rt;
///   MTLVK_PIPELINE_CACHE_MB caps the lowerings, default the runtime's 128).
/// isim: MTLVK_CACHE_ROOT=<root> (MTLVK_PIPELINE_CACHE unset) keys the directory under root by the GPU driver and this
/// mtlvk build (startup.rs cache_dir); build.sh points it into the device's data dir, so a golden carries it.
pub fn open_device() -> Result<(Device, gpus::Gpu), String> {
    use metal2vulkan_runtime::{DeviceOptions, Instance};
    gpus::prepare_loader(false);
    let instance = Instance::new(&[]).map_err(gpus::no_instance)?;
    startup::mark(startup::Mark::Instance);
    let mut physical = instance.physical_devices().map_err(|e| format!("physical devices: {e}"))?;
    let mut all = gpus::describe(instance.raw().1, &physical);
    startup::mark(startup::Mark::Devices);
    for g in all.iter().filter(|g| !g.usable) {
        eprintln!("mtlvk: a Vulkan device below the runtime's floor: {} ({}): it lacks {}", g.name, g.kind, g.missing.join("; "));
    }
    let want = gpus::want();
    let pick = gpus::pick(&all, &want)?;
    let gpu = all.swap_remove(pick);
    eprintln!("mtlvk: GPU {} ({}, {}, {}) id {} [asked: {want}]", gpu.name, gpu.kind, gpu.driver, gpu.pci(), gpu.uuid);
    let physical = physical.swap_remove(pick);
    if let Ok(c) = physical.check() {
        eprintln!("mtlvk: colour attachment reads ([[color(n)]]): {}", fetch_form(&c));
    }
    let mut o = DeviceOptions::default();
    o.ray_tracing = cfg!(feature = "ray-tracing-test");
    #[cfg(feature = "ray-tracing-test")]
    eprintln!("mtlvk: ray-tracing-test build: ray tracing where the device offers it");
    #[cfg(feature = "offers-test")]
    eprintln!("mtlvk: offers-test build: {:#x} left out of what the GPU offers", offers::off().map_err(|e| format!("MTLVK_TEST_OFFERS_OFF: {e}"))?);
    // As for native kernels, only pass raw handles to a single, explicitly selected ICD without layers.
    if o.ray_tracing && std::env::var("VK_LOADER_LAYERS_DISABLE").as_deref() == Ok("~all~")
        && std::env::var_os("VK_DRIVER_FILES").is_some_and(|files| !files.as_encoded_bytes().contains(&b':'))
    {
        o.acceleration_structure_icd = std::env::var_os("ISIM_AGX_ICD").map(std::path::PathBuf::from);
    }
    let root = std::env::var_os("MTLVK_CACHE_ROOT").filter(|r| !r.is_empty() && std::env::var_os("MTLVK_PIPELINE_CACHE").is_none());
    let dir = std::env::var_os("MTLVK_PIPELINE_CACHE").map(std::path::PathBuf::from).or_else(|| {
        if let Some(r) = &root {
            return Some(startup::cache_dir(std::path::Path::new(r), &gpu.driver_uuid, gpu.driver_version));
        }
        let base = std::env::var_os("XDG_CACHE_HOME").map(std::path::PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join(".cache")))?;
        Some(base.join("metal2vulkan-rt"))
    });
    if dir.as_deref().is_some_and(|d| d.as_os_str() != "0") {
        eprintln!("mtlvk: cache {}", dir.as_deref().unwrap().display());
        let _ = startup::CACHE_DIR.set(dir.clone().unwrap());
        o.pipeline_cache_dir = dir;
    }
    o.pipeline_cache_cap = std::env::var("MTLVK_PIPELINE_CACHE_MB").ok().and_then(|v| v.parse::<u64>().ok()).map(|mb| mb << 20);
    let device = Device::new(&physical, o).map_err(|e| format!("device: {e}"))?;
    startup::mark(startup::Mark::Device);
    conn::grant_indices(&device)?;
    Ok((device, gpu))
}

/// How the runtime reads a fragment function's colour attachment on a device of capabilities `c`, the form its floor
/// chose (metal2vulkan-runtime's README, Attachment reads), and whether it orders the fragments of one draw.
fn fetch_form(c: &metal2vulkan_runtime::floor::Capabilities) -> &'static str {
    match (c.tile_image_color_read, c.local_read, c.local_read_multisampled, c.feedback_loop) {
        (true, ..) => "coherent tile images, ordered within a draw",
        (_, true, true, _) => "local reads, in place; list draws drawn one primitive at a time, ordered",
        (_, true, false, _) => {
            "local reads, in place; list draws drawn one primitive at a time, ordered (multisampled passes: the feedback loop, unordered within a draw)"
        }
        (_, _, _, true) => "the feedback loop, unordered within a draw",
        _ => "render pass objects, in place where the target allows; list draws drawn one primitive at a time, ordered",
    }
}

/// x86Sim RAM 2/8/14: every MTLVK_TRIM_EVERY seconds (default 5; 0 = never), give back what this process holds and
/// does not use: clean file pages (MTLVK_FILETRIM, memstat::FileTrim) and glibc's free arena pages (malloc_trim, after
/// a quiet tick and at least every minute).
///
/// x86Sim RAM 8: compiled contents (compute kernels and render pipelines, with their VkPipelines) no pipeline state's
/// creation looked up for MTLVK_PIPELINE_IDLE seconds (default 300; 0 = never) are forgotten from the device's map
/// (`Device::forget_idle_contents`, x86Sim's addition to the new runtime): the map keeps the last 1,024 for the
/// device's life otherwise, those of every app that ended among them. Each goes once no live state holds it.
///
/// Dropped with the old runtime: Device::trim_idle (spare command pools reset with RELEASE_RESOURCES or destroyed,
/// spare descriptor pools released). The new runtime records into at most 64 idle pools and keeps one descriptor set
/// for every pipeline; after a boot and nine apps NVIDIA's command memory (memstat nvctl-small) stayed at 21 MB, where
/// the old runtime's spares grew it to 126 MB.
fn start_trim(device: Device) {
    let every = std::env::var("MTLVK_TRIM_EVERY").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(5.0);
    if every <= 0.0 {
        return;
    }
    let log = std::env::var_os("MTLVK_MEMSTATS").is_some();
    let file_trim_mb = std::env::var("MTLVK_FILETRIM").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(8);
    let pipeline_idle = std::env::var("MTLVK_PIPELINE_IDLE").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(300.0);
    let pipeline_idle = (pipeline_idle > 0.0).then(|| std::time::Duration::from_secs_f64(pipeline_idle));
    let _ = std::thread::Builder::new().name("trim".into()).spawn(move || {
        let mut last_malloc_trim = std::time::Instant::now();
        let mut ft = memstat::FileTrim::new(file_trim_mb << 10);
        loop {
            std::thread::sleep(std::time::Duration::from_secs_f64(every));
            let mut quiet = false;
            if let Some(idle) = pipeline_idle {
                let forgotten = device.forget_idle_contents(idle);
                if forgotten > 0 {
                    quiet = true;
                    if log {
                        eprintln!("mtlvk trim: {forgotten} idle compiled contents forgotten");
                    }
                }
            }
            if file_trim_mb > 0 {
                if let Some((before, after)) = ft.tick(every) {
                    quiet = true;
                    if log {
                        eprintln!("mtlvk trim: file pages {} -> {} MB", before >> 10, after >> 10);
                    }
                }
            }
            // glibc keeps freed pages of its arenas (an app's pipelines and command logs, gone with it); give back
            // the whole free pages after a quiet trim and at least every minute.
            if quiet || last_malloc_trim.elapsed().as_secs() >= 60 {
                last_malloc_trim = std::time::Instant::now();
                // SAFETY: plain libc call.
                let malloc = unsafe { libc::malloc_trim(0) != 0 };
                if log {
                    eprintln!("mtlvk trim: malloc_trim {malloc}");
                }
            }
        }
    });
}

/// Client connections being served (metalhostd's, one per phone process that renders).
static CONNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct ConnGuard;
impl ConnGuard {
    fn new() -> Self {
        CONNS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        ConnGuard
    }
}
impl Drop for ConnGuard {
    fn drop(&mut self) {
        CONNS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Darlingservers (one per running phone) whose environment names `sock` as their phone's mtlvk.
fn phone_users(sock: &str) -> usize {
    let want = format!("X86SIM_MTLVK_SOCKET={sock}");
    // Load 1: also a path naming the same socket through another root (a symlinked var dir), compared resolved
    let canon = |p: &std::path::Path| -> Option<std::path::PathBuf> { std::fs::canonicalize(p).ok().or_else(|| Some(std::fs::canonicalize(p.parent()?).ok()?.join(p.file_name()?))) };
    let mine = canon(std::path::Path::new(sock));
    let same = |kv: &[u8]| kv == want.as_bytes() || kv.strip_prefix(b"X86SIM_MTLVK_SOCKET=").is_some_and(|v| mine.is_some() && canon(std::path::Path::new(std::ffi::OsStr::from_bytes(v))) == mine);
    let rd = |p: &std::path::Path, f: &str| std::fs::read(p.join(f)).unwrap_or_default();
    std::fs::read_dir("/proc").into_iter().flatten().flatten().filter(|e| rd(&e.path(), "comm") == b"darlingserver\n").filter(|e| rd(&e.path(), "environ").split(|b| *b == 0).any(same)).count()
}

/// x86Sim RAM 5: an mtlvk lives as long as its phones. Every stop path (launcher GUI, x86sim-aot, the boot's
/// stop, a phone that crashed or was restarted onto another mtlvk) used to have to find and end it, and a
/// shared one whose last phone stopped through a path that did not look (or a phone that moved to a new mtlvk) stayed
/// up for good (~250-600 MB). Now mtlvk ends itself once it has had no client connection and no running phone naming
/// its socket (a darlingserver's X86SIM_MTLVK_SOCKET) for MTLVK_IDLE_EXIT seconds (default 30; 0 = never; a boot's
/// darlingserver exists ~1 s after mtlvk, and a restart's new darlingserver names the socket before its old one is
/// gone or within seconds). The socket is unlinked first, so a boot that looks for it starts a fresh mtlvk.
fn start_idle_exit(sock: String) {
    let secs = std::env::var("MTLVK_IDLE_EXIT").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(30.0);
    if secs <= 0.0 {
        return;
    }
    let ino = |p: &str| std::fs::metadata(p).ok().map(|m| std::os::unix::fs::MetadataExt::ino(&m));
    let mine = ino(&sock);
    let _ = std::thread::Builder::new().name("idle-exit".into()).spawn(move || {
        let mut idle_since = std::time::Instant::now();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(2));
            if CONNS.load(std::sync::atomic::Ordering::SeqCst) > 0 || phone_users(&sock) > 0 {
                idle_since = std::time::Instant::now();
                continue;
            }
            if idle_since.elapsed().as_secs_f64() < secs {
                continue;
            }
            // another mtlvk may have taken the path over: leave its socket alone
            if mine.is_some() && ino(&sock) == mine {
                let _ = std::fs::remove_file(&sock);
                // its buffer state too (bufstate.rs): the launcher reads it as this helper's while the file is there
                let _ = std::fs::remove_file(format!("{sock}.state"));
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
            if CONNS.load(std::sync::atomic::Ordering::SeqCst) == 0 {
                eprintln!("mtlvk: no phone and no connection for {secs} s: exiting (MTLVK_IDLE_EXIT)");
                stop(0);
            }
        }
    });
}

/// x86Sim RAM 8: glibc malloc for a long-lived process whose driver compiles. NVIDIA's compiler takes large
/// short-lived blocks on the threads that make pipelines, beside the pipelines' small long-lived objects; glibc
/// raises its mmap threshold to each large block freed (up to 32 MB), so later ones came from the arenas and left
/// them holed around the long-lived objects (after a gate run: 110 MB free in the arenas, malloc_trim returning
/// little). A fixed threshold (MTLVK_MMAP_THRESHOLD KiB, default 256; 0 = glibc's dynamic one) keeps large blocks
/// in their own mappings, returned at free; MTLVK_ARENA_MAX (default 4; 0 = glibc's 8 per core) bounds the arenas
/// the many short-lived threads (one per off-class compile, the pool's) spread over.
fn tune_malloc() {
    let env = |k: &str, d: i32| std::env::var(k).ok().and_then(|v| v.parse::<i32>().ok()).unwrap_or(d);
    let threshold = env("MTLVK_MMAP_THRESHOLD", 256);
    let arenas = env("MTLVK_ARENA_MAX", 4);
    // SAFETY: plain libc calls, before any other thread starts.
    unsafe {
        if threshold > 0 {
            libc::mallopt(libc::M_MMAP_THRESHOLD, threshold << 10);
        }
        if arenas > 0 {
            libc::mallopt(libc::M_ARENA_MAX, arenas);
        }
    }
}

/// x86Sim: the stack of each connection's thread, which builds the client's pipelines in the Vulkan driver and the
/// translator. Rust gives a spawned thread 2 MiB; Mesa's compilers recurse on the 8 MiB a main thread or a pthread of
/// the default ulimit gets, and RealityKit's pipelines overflowed 2 MiB in plain mtlvk (M5 r24: "thread 'conn0' has
/// overflowed its stack"). Reserved, not committed: a connection touches what it uses.
const CONN_STACK: usize = 64 << 20;

/// Ends the process with CODE without running exit handlers: the Vulkan driver's threads still run, and tearing
/// down under them crashed (exit 139 after a selftest's PASS)
fn quit(code: i32) -> ! {
    use std::io::Write;
    prof::finish_samples();
    let _ = std::io::stdout().flush();
    // SAFETY: _exit has no preconditions
    unsafe { libc::_exit(code) }
}

/// A selftest's verdict on stdout and as the exit code.
fn exit_with(what: &str, r: Result<(), String>) -> ! {
    stop(match r {
        Ok(()) => {
            println!("{what}: PASS");
            0
        }
        Err(e) => {
            println!("{what}: FAIL: {e}");
            1
        }
    })
}

fn main() {
    #[cfg(feature = "native-agx")]
    {
        Device::require_native_agx();
        eprintln!("mtlvk: native AGX only, translation disabled");
        if std::env::var_os("ISIM_AGX_ICD").is_none() {
            eprintln!("mtlvk: native AGX requires ISIM_AGX_ICD");
            quit(2);
        }
    }
    #[cfg(not(feature = "native-agx"))]
    if std::env::vars_os().any(|(key, _)| key.as_bytes().starts_with(b"ISIM_AGX_")) {
        eprintln!("mtlvk: native AGX requested from a build without --features native-agx");
        quit(2);
    }
    startup::init();
    tune_malloc();
    prof::start_sampler();
    prof::start_process_line();
    // x86Sim Speed 7: SIGUSR1 -> per-connection object counts on stderr (next request)
    // SAFETY: the handler only bumps an atomic.
    unsafe { libc::signal(libc::SIGUSR1, on_usr1 as extern "C" fn(libc::c_int) as libc::sighandler_t) };
    let arg = std::env::args().nth(1);
    let listing = match arg.as_deref() {
        Some("--list-gpus" | "list-gpus") => Some(gpus::list as fn() -> Result<(), String>),
        Some("--floor" | "floor") => Some(gpus::floor as fn() -> Result<(), String>),
        _ => None,
    };
    if let Some(a) = arg.as_deref().filter(|a| a.starts_with('-') && listing.is_none()) {
        if matches!(a, "-h" | "--help") {
            println!("{USAGE}");
            std::process::exit(0);
        }
        eprintln!("mtlvk: unknown option {a}\n{USAGE}");
        std::process::exit(2);
    }
    if let Some(run) = listing {
        std::process::exit(match run() {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("mtlvk: {e}");
                1
            }
        });
    }
    // isim: MTLVK_EARLY_LISTEN=1 binds the socket before the Vulkan device is opened, so whoever waits for the socket
    // (build.sh's boot) goes on while the loader, the driver and the pipeline cache's seed load; a client that
    // connects meanwhile waits in the listen backlog until the device is up and the accept loop takes it.
    let serving = !matches!(arg.as_deref(), Some("selftest" | "selftest-compute"));
    let path = arg.clone().filter(|_| serving).unwrap_or_else(|| DEFAULT_SOCKET.to_string());
    let bind = |path: &str| {
        let _ = std::fs::remove_file(path);
        if let Some(dir) = std::path::Path::new(path).parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let l = UnixListener::bind(path).unwrap_or_else(|e| {
            eprintln!("mtlvk: bind {path}: {e}");
            std::process::exit(1);
        });
        startup::mark(startup::Mark::Listening);
        eprintln!("mtlvk: listening on {path}");
        l
    };
    let early = (serving && std::env::var("MTLVK_EARLY_LISTEN").is_ok_and(|v| v == "1")).then(|| bind(&path));
    let term = serving.then(block_term);
    if let Some(set) = term {
        start_term(set);
    }
    let (device, gpu) = match open_device() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("mtlvk: no Vulkan device: {e}");
            if early.is_some() {
                let _ = std::fs::remove_file(&path);
            }
            std::process::exit(1);
        }
    };
    let (name, registry) = conn::device_identity(&device);
    let _ = DEVICE.set(device.clone());
    eprintln!("mtlvk: device {name} (registryID {registry:#x})");
    if arg.as_deref() == Some("selftest-compute") {
        // the default: the bytes of the committed C array (probe.metallib itself is a build output)
        let path = std::env::args().nth(2).unwrap_or_else(|| "tests/metal/shaders/probe_metallib.h".into());
        let data = std::fs::read(&path).map(|d| match path.ends_with(".h") {
            true => String::from_utf8_lossy(&d).split([',', ' ', '\n', '{', '}']).filter_map(|t| u8::from_str_radix(t.strip_prefix("0x")?, 16).ok()).collect(),
            false => d,
        });
        let data = data.unwrap_or_else(|e| {
            eprintln!("mtlvk: {path}: {e}");
            quit(1);
        });
        exit_with("mtlvk selftest-compute", conn::selftest_compute(&device, &data));
    }
    if arg.as_deref() == Some("selftest") {
        exit_with("mtlvk selftest", conn::selftest(&device));
    }
    hang::start(device.clone());
    memstat::start(device.clone());
    start_trim(device.clone());
    gpus::record(&path, &gpu);
    let listener = match early {
        Some(l) => l,
        None => bind(&path),
    };
    startup::watch(device.clone());
    bufstate::init(&path, &name);
    start_idle_exit(path.clone());
    for (n, stream) in listener.incoming().enumerate() {
        match stream {
            Ok(s) => {
                startup::mark(startup::Mark::Conn);
                let device = device.clone();
                // counted until the thread ends, a panic included (the guard drops on unwind or if spawn fails)
                let guard = ConnGuard::new();
                std::thread::Builder::new()
                    .name(format!("conn{n}"))
                    .stack_size(CONN_STACK)
                    .spawn(move || {
                        let _g = guard;
                        conn::serve(n, device, s)
                    })
                    .ok();
            }
            Err(e) => eprintln!("mtlvk: accept: {e}"),
        }
    }
}

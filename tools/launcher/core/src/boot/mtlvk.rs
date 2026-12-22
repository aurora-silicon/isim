//! The GPU helper (mtlvk) of a boot: one per GPU choice of a state dir (`<its socket dir>/mtlvk<key>.{sock,pid,log,gpu}`,
//! crate::rundir::sockets), shared by every phone that wants that GPU.
//!
//! Its lifetime is its clients'. Killing an mtlvk another phone renders through crashed that phone's metalhostd ->
//! backboardd -> SpringBoard and every app (a black screen with a spinner for ~30-60 s, open apps lost; software
//! rendering if no mtlvk came back): a CLI boot, a launcher phone with sharing off, and every non-KEEP boot's exit did
//! it. Users are the darlingservers whose environment names the socket (X86SIM_MTLVK_SOCKET) and the boots still
//! starting that were given it (A64_MTLVK_SOCKET: a phone still booting has no darlingserver yet, and stopping the
//! mtlvk's owner in that window took the booting phone's Metal away). Paths compare resolved (RAM 14): a phone booted
//! through another root naming the same state dir (a worktree's mirror of symlinks) has a textually different path.
use super::proc::{self, Proc};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// The helper's key for a GPU choice: MTLVK_DEVICE_ID (the launcher's per-device GPU setting, BootSettings::gpu: auto,
/// cpu, or a GPU's "<deviceUUID>,<vendor>:<device>"; linux/mtlvk/src/gpus.rs), else MTLVK_DEVICE=<n> (the n-th, in the
/// Vulkan loader's order). auto: plain mtlvk.sock. A phone switched to another GPU never reuses (or stops) the helper
/// other phones still render through on the old one; phones share a helper only when they want the same GPU.
pub fn key(device_id: Option<&str>, device_index: Option<&str>) -> String {
    match device_id.unwrap_or("auto") {
        "auto" => device_index.map(str::trim).filter(|n| !n.is_empty() && *n != "auto").map(|n| format!("-i{}", n.replace(|c: char| !c.is_ascii_alphanumeric(), "_"))).unwrap_or_default(),
        "cpu" => "-cpu".into(),
        w => {
            let id: String = w.split(',').next().unwrap_or("").chars().filter(|c| c.is_ascii_hexdigit() || *c == ':').map(|c| if c == ':' { '-' } else { c.to_ascii_lowercase() }).collect();
            format!("-{}", &id[..id.len().min(8)])
        }
    }
}

fn with(base: &Path, ext: &str) -> PathBuf {
    PathBuf::from(format!("{}.{ext}", base.display()))
}

/// The helper of `base` (<state>/mtlvk<key>) runs and has its socket
pub fn live(base: &Path) -> Option<u32> {
    proc::pidfile(&with(base, "pid")).filter(|p| proc::is(*p, "mtlvk") && with(base, "sock").exists())
}

/// Why the helper last started on `base` ended without serving, in its own words (its log: the GPU it was asked for is
/// missing, or there is no usable one)
pub fn refused(base: &Path) -> Option<String> {
    let log = std::fs::read(with(base, "log")).ok()?;
    String::from_utf8_lossy(&log).lines().rev().find_map(|l| l.strip_prefix("mtlvk: no Vulkan device: ").map(String::from))
}

/// How many phones render through `sock`, besides the one in `own_prefix`: their prefixes, from their darlingservers
/// and their boots (a running phone has both, and counts once)
pub fn users(sock: &Path, own_prefix: Option<&Path>) -> usize {
    let mine = |pre: &str| own_prefix.is_some_and(|o| Path::new(pre) == o);
    let on = |p: &Proc, k: &str| p.var(k).is_some_and(|v| proc::same_path(Path::new(&v), sock));
    let prefixes: std::collections::HashSet<PathBuf> = Proc::all()
        .filter_map(|p| match p.comm().as_str() {
            "darlingserver" => p.argv().get(1).cloned().filter(|_| on(&p, "X86SIM_MTLVK_SOCKET")),
            // (a boot without its prefix named counts on its own)
            super::COMM => on(&p, "A64_MTLVK_SOCKET").then(|| p.var("A64_DPREFIX").unwrap_or_else(|| format!("boot {}", p.0))),
            _ => None,
        })
        .filter(|pre| !mine(pre))
        .map(|pre| proc::realpath(Path::new(&pre)))
        .collect();
    prefixes.len()
}

/// Ends the helper of `base` unless another phone uses it; its files go. `own_prefix`: the phone being stopped or
/// rebooted (its own container does not count).
pub fn stop(base: &Path, own_prefix: Option<&Path>) {
    if let Some(pid) = live(base) {
        let n = users(&with(base, "sock"), own_prefix);
        if n > 0 {
            tracing::info!("keeping mtlvk (pid {pid}): {n} other phone(s) render through it");
            return;
        }
    }
    if let Some(pid) = proc::pidfile(&with(base, "pid")).filter(|p| proc::is(*p, "mtlvk")) {
        proc::kill(pid, libc::SIGTERM);
        for _ in 0..20 {
            if !proc::is(pid, "mtlvk") {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        if proc::is(pid, "mtlvk") {
            proc::kill(pid, libc::SIGKILL);
        }
    }
    for ext in ["pid", "sock", "gpu", "sock.state"] {
        let _ = std::fs::remove_file(with(base, ext));
    }
}

/// Every helper a state dir started (one per GPU it was booted on), each unless another phone uses it
pub fn stop_all(state: &Path, own_prefix: Option<&Path>) {
    for pidfile in crate::gpu::pidfiles_in(state) {
        stop(&pidfile.with_extension(""), own_prefix);
    }
}

/// The processes of one phone that its boot moves into its scope carry these (container::join_scope): the helper,
/// which serves every phone, never gets them.
const PHONE_VARS: [&str; 6] = ["A64_DEVICE", "X86SIM_DEVICE", "DPREFIX", "A64_DPREFIX", "__mldr_sockpath", "SIMULATOR_UDID"];

/// Starts a helper on `base`.sock (log appended or new), not as this process's child: a stop that ends an earlier
/// boot's children must not take a helper other phones started sharing. Waits up to 5 s for its socket. It gets the
/// boot's environment without the device's own variables: it belongs to no one phone, and with A64_DEVICE the phone
/// that started it looked booted for as long as any phone rendered through it (devlife::boot_processes, #293).
///
/// Issue #307: it runs in a systemd scope of its own (x86sim-mtlvk<key>-*, under x86sim.slice: counted in
/// X86SIM_TOTAL_MEM_MAX, never in one phone's X86SIM_MEM_MAX). In the scope of the phone that started it, its shared
/// memory (~4.8 GB after hours of drawing for 20 phones) filled that phone's 6 GB cap, and the OOM kill took Metal from
/// every phone on the computer. Without a systemd user manager it runs where the boot runs, as before. Call it with
/// the helper's lock held (`lock`).
pub fn start(bin: &Path, base: &Path, env: &[(String, String)], append_log: bool) -> Option<u32> {
    let shared: Vec<_> = env.iter().filter(|(k, _)| !PHONE_VARS.contains(&k.as_str())).cloned().collect();
    let in_scope = crate::sim::user_systemd();
    let pid = spawn(bin, base, &shared, append_log, in_scope).or_else(|| if in_scope { spawn(bin, base, &shared, true, false) } else { None })?;
    Some(pid)
}

/// One try of `start`: in a scope of its own when `in_scope`. None when it did not come up (a scope systemd refused).
fn spawn(bin: &Path, base: &Path, env: &[(String, String)], append_log: bool, in_scope: bool) -> Option<u32> {
    let log = std::fs::OpenOptions::new().create(true).write(true).append(append_log).truncate(!append_log).open(with(base, "log")).ok()?;
    let mut cmd = if in_scope {
        let mut c = Command::new("systemd-run");
        c.args(["--user", "--scope", "--quiet", "--collect", &format!("--unit={}", unit(base)), "--slice=x86sim.slice", "--"]).arg(bin);
        c
    } else {
        Command::new(bin)
    };
    cmd.arg(with(base, "sock")).env_clear().envs(env.iter().map(|(k, v)| (k, v))).stdin(Stdio::null()).stdout(log.try_clone().ok()?).stderr(log);
    if in_scope {
        // systemd-run --user reaches the user manager through these (an environment without them: no scope)
        for k in ["XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"] {
            if let (false, Some(v)) = (env.iter().any(|(e, _)| e == k), std::env::var_os(k)) {
                cmd.env(k, v);
            }
        }
    }
    let pid = proc::spawn_detached(&mut cmd, true, false).ok()?;
    // pid and start time (kept across systemd-run's exec of mtlvk): a reused pid is not it
    let id = proc::ProcId::of(pid);
    let _ = std::fs::write(with(base, "pid"), format!("{pid}\n"));
    for _ in 0..50 {
        if with(base, "sock").exists() {
            break;
        }
        if !id.is_some_and(proc::ProcId::alive) {
            // mtlvk ran and refused (`refused`), or ended here: another try would end the same way
            if !in_scope || refused(base).is_some() {
                break;
            }
            // systemd-run that could not make the scope exits without running mtlvk
            tracing::warn!("mtlvk: no scope of its own ({} did not start it): running it here", unit(base));
            return None;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Some(pid)
}

/// The helper's scope unit: x86sim-mtlvk<key>-<this pid>-<ms> (unique: an ended helper's scope may still be
/// collected while the next one starts)
fn unit(base: &Path) -> String {
    let name = base.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "mtlvk".into());
    let ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() % 1_000_000).unwrap_or(0);
    let name: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
    format!("x86sim-{name}-{}-{ms}", std::process::id())
}

/// The lock on the helper of `base` (`base`.lock, flock): whoever checks whether it runs and starts one holds it, so
/// phones that see it gone at the same moment start one, not one each. Issue #307: when the helper ended under 20
/// phones, each phone's `watch` started its own on the same socket; 20 ran, only the last to bind was reachable.
pub struct Lock(Option<std::fs::File>);

pub fn lock(base: &Path) -> Lock {
    use std::os::fd::AsRawFd;
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(with(base, "lock")).ok();
    if let Some(f) = &f {
        // SAFETY: flock on a file we own; EINTR retried
        while unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {}
    }
    Lock(f)
}

impl Drop for Lock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        if let Some(f) = &self.0 {
            // SAFETY: as above
            unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_UN) };
        }
    }
}

/// Load 1: the helper comes back if it goes while the phone runs. An mtlvk that ended under a running phone (a stop
/// from another root that did not see the phone using it, a crash, a host OOM) left metalhostd refusing every client
/// for good: backboardd and SpringBoard restarted onto software rendering until the phone was rebooted. While this
/// boot's darlingserver runs and names `base`.sock, a new mtlvk is started on the same socket when none serves it,
/// inside the 5 s metalhostd retries its connect for after a restart. Every stop path ends mtlvk only when no
/// darlingserver uses it, so this never races them; it ends with the darlingserver. The helper watched is the one
/// this phone renders through: its own, or the one it shares (another phone's state dir: a new helper there gets that
/// dir's pidfile, so its owner's stops treat it as before). Log: <state>/mtlvk-watch.log.
pub fn watch(bin: &Path, base: &Path, prefix: &Path, env: &[(String, String)], log: &Path) {
    let ds = (0..180).find_map(|i| {
        if i > 0 {
            std::thread::sleep(Duration::from_secs(1));
        }
        super::container::darlingserver(prefix)
    });
    let Some(ds) = ds else { return };
    let sock = with(base, "sock");
    crate::log::to_file("mtlvk", log, true);
    let _c = crate::log::component("mtlvk");
    while proc::is(ds, "darlingserver") {
        std::thread::sleep(Duration::from_secs(1));
        if live(base).is_some() {
            continue;
        }
        if Proc(ds).var("X86SIM_MTLVK_SOCKET").as_deref() != Some(&*sock.to_string_lossy()) {
            return;
        }
        // a boot of this state dir, or another phone's watch, may be starting one right now: it holds the lock
        let _l = lock(base);
        if live(base).is_some() {
            continue;
        }
        tracing::warn!("mtlvk gone under a running phone (pid {:?}, {}): starting a new one", proc::pidfile(&with(base, "pid")), sock.display());
        let _ = std::fs::remove_file(&sock);
        start(bin, base, env, true);
        match live(base) {
            Some(p) => tracing::info!("mtlvk up (pid {p})"),
            None => tracing::warn!("mtlvk did not start"),
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn keys() {
        use super::key;
        assert_eq!(key(None, None), "");
        assert_eq!(key(Some("auto"), Some("1")), "-i1");
        assert_eq!((key(Some("auto"), Some("auto")), key(Some("auto"), Some(""))), (String::new(), String::new()));
        // not a number: mtlvk refuses it, so it is not auto's helper either
        assert_eq!(key(Some("auto"), Some("x/1")), "-ix_1");
        assert_eq!(key(Some("cpu"), None), "-cpu");
        assert_eq!(key(Some("AB12:CD34-ef,1002:15bf"), None), "-ab12-cd3");
    }

    /// Issue #307: the helper starts without the phone's variables (no phone's join takes it into its scope), in a
    /// systemd scope of its own when there is a user manager
    #[test]
    fn starts_outside_the_phone() {
        use std::os::unix::fs::PermissionsExt;
        let t = std::env::temp_dir().join(format!("x86sim-mtlvk-{}", std::process::id()));
        std::fs::create_dir_all(&t).unwrap();
        // a stand-in named mtlvk: makes its socket file, then waits
        let bin = t.join("mtlvk");
        std::fs::write(&bin, "#!/bin/sh\ntouch \"$1\"\nexec sleep 30\n").unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let base = t.join("mtlvk-i0");
        let env: Vec<(String, String)> = [("PATH", "/usr/bin:/bin"), ("DPREFIX", "/p"), ("A64_DEVICE", "/d"), ("MTLVK_DEVICE", "0")].iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let pid = {
            let _l = super::lock(&base);
            super::start(&bin, &base, &env, false).expect("started")
        };
        let environ = std::fs::read(format!("/proc/{pid}/environ")).unwrap_or_default();
        let environ = String::from_utf8_lossy(&environ);
        let cgroup = std::fs::read_to_string(format!("/proc/{pid}/cgroup")).unwrap_or_default();
        super::proc::kill(pid, libc::SIGKILL);
        let _ = std::fs::remove_dir_all(&t);
        assert!(environ.contains("MTLVK_DEVICE=0"), "{environ}");
        assert!(!environ.contains("DPREFIX=") && !environ.contains("A64_DEVICE="), "{environ}");
        if crate::sim::user_systemd() {
            assert!(cgroup.contains("/x86sim.slice/x86sim-mtlvk-i0-"), "{cgroup}");
        }
    }

    /// A helper that refuses its GPU choice is started once, not waited for, and its reason is the boot's
    #[test]
    fn a_refusal_is_final() {
        use std::os::unix::fs::PermissionsExt;
        let t = std::env::temp_dir().join(format!("x86sim-mtlvk-refused-{}", std::process::id()));
        std::fs::create_dir_all(&t).unwrap();
        let bin = t.join("mtlvk");
        std::fs::write(&bin, "#!/bin/sh\necho run >> \"$1.runs\"\necho 'mtlvk: no Vulkan device: cpu was asked for, and no driver' >&2\nexit 1\n").unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let base = t.join("mtlvk-cpu");
        assert_eq!(super::refused(&base), None);
        let env = [("PATH".to_string(), "/usr/bin:/bin".to_string()), ("MTLVK_DEVICE_ID".into(), "cpu".into())];
        super::start(&bin, &base, &env, false);
        let (live, why) = (super::live(&base), super::refused(&base));
        let runs = std::fs::read_to_string(t.join("mtlvk-cpu.sock.runs")).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&t);
        assert_eq!((live, why.as_deref(), runs.as_str()), (None, Some("cpu was asked for, and no driver"), "run\n"));
    }

    /// Issue #307: phones that find the helper gone together wait for one another's start
    #[test]
    fn lock_serializes() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let t = std::env::temp_dir().join(format!("x86sim-mtlvk-lock-{}", std::process::id()));
        std::fs::create_dir_all(&t).unwrap();
        let base = t.join("mtlvk");
        let (inside, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let ts: Vec<_> = (0..8)
            .map(|_| {
                let (base, inside, most) = (base.clone(), inside.clone(), most.clone());
                std::thread::spawn(move || {
                    let _l = super::lock(&base);
                    let n = inside.fetch_add(1, Ordering::SeqCst) + 1;
                    most.fetch_max(n, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    inside.fetch_sub(1, Ordering::SeqCst);
                })
            })
            .collect();
        for t in ts {
            t.join().unwrap();
        }
        let _ = std::fs::remove_dir_all(&t);
        assert_eq!(most.load(Ordering::SeqCst), 1);
    }
}

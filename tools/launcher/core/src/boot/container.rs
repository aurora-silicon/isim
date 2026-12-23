//! A phone's Darling container: its systemd scope, the start inside it, and its stop.
//!
//! Only this prefix's container is stopped. Its launchers (darling shell, and the `timeout` holding it) are found by
//! their command line (this device's path, this state dir, or tests/arm64/run.sh's a64home in this prefix), so the
//! x86_64 container's and the AOT builders' are never touched. Then darling shutdown, then a sweep of what it misses:
//! darling shutdown SIGKILLs darlingserver and the first entry of /proc/<darlingserver>/task/<main>/children only, and
//! launchd is often not a child of the main thread, so launchd -- pid 1 of the container's pid namespace -- survived,
//! reparented to the session's subreaper, with every daemon and app of the old boot under it. All of these run as the
//! user: plain kill works where sudo is not available.
use super::proc::{self, Proc, ProcId};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

/// The darlingserver of `prefix` (its argv: darlingserver <prefix> ...)
pub fn darlingserver(prefix: &Path) -> Option<u32> {
    recorded_server(prefix).or_else(|| Proc::all().find(|p| is_server(p, prefix)).map(|p| p.0))
}

/// A darlingserver of `prefix`: its argv[1] names the same directory (proc::same_path: the text, else both resolved, so
/// a prefix reached through a symlink -- a worktree's `var` link, a moved home -- matches whichever form the boot gave
/// darling and whichever form the caller holds)
pub(crate) fn is_server(p: &Proc, prefix: &Path) -> bool {
    p.comm() == "darlingserver" && p.argv().get(1).is_some_and(|a| proc::same_path(Path::new(a), prefix))
}

/// The darlingserver <prefix>/.init.pid names, when that pid is still a darlingserver of `prefix` (no /proc scan):
/// the boot's container stop and jetsam's container lookup (crate::services::jetsam) both take it from here
pub(crate) fn recorded_server(prefix: &Path) -> Option<u32> {
    proc::pidfile(&prefix.join(".init.pid")).filter(|pid| is_server(&Proc(*pid), prefix))
}

/// The launchers of a phone's container (darling shell, and the `timeout` holding one): processes whose argv has the
/// darling binary and names this device's or state dir's files, or tests/arm64/run.sh's a64home. The a64home match only
/// for launchers of this prefix (their DPREFIX): the AOT builders run tests/arm64/run.sh in the shared test prefix
/// (a64testprefix) and every phone boot or stop killed them, mid-build, and once while one was starting that
/// container, which left its darlingserver without .init.pid: every AOT build after it refused to start (2026-11-29).
/// A launcher whose environment cannot be read (a setuid one) is matched as before.
pub fn launchers(darling: &Path, dev: &Path, st: &Path, prefix: &Path) -> Vec<u32> {
    let (dev, st, darling) = (format!("{}/", dev.display()), format!("{}/", st.display()), darling.to_string_lossy());
    Proc::all()
        .filter(|p| {
            let argv = p.argv();
            if !argv.iter().any(|a| *a == darling) {
                return false;
            }
            if argv.iter().any(|a| a.contains(&dev) || a.contains(&st)) {
                return true;
            }
            argv.iter().any(|a| a.contains("/a64home")) && p.var("DPREFIX").is_none_or(|d| d.is_empty() || Path::new(&d) == prefix)
        })
        .map(|p| p.0)
        .collect()
}

/// This prefix's darlingserver and the pid-1 launchd of its namespace (Darling processes run under mldr; this
/// prefix's when its mount table has the prefix overlay mounted at exactly the prefix)
fn leftovers(prefix: &Path) -> Vec<u32> {
    // the kernel's mount table names the resolved path: a prefix reached through a symlink matches by that one
    let (pre, real) = (prefix.to_string_lossy(), proc::realpath(prefix));
    let real = real.to_string_lossy();
    Proc::all()
        .filter(|p| match p.comm().as_str() {
            "darlingserver" => is_server(p, prefix),
            "mldr" => p.status("NSpid").is_some_and(|v| v.split_whitespace().last() == Some("1")) && p.mountinfo().lines().any(|l| l.split(' ').nth(4).is_some_and(|m| m == pre || m == real)),
            _ => false,
        })
        .map(|p| p.0)
        .collect()
}

/// Stops the phone's container (its launchers, earlier boots of this device, darling shutdown, the leftovers)
pub fn stop(darling: &Path, dev: &Path, st: &Path, prefix: &Path) {
    let pids = launchers(darling, dev, st, prefix);
    if !pids.is_empty() {
        pids.iter().for_each(|p| proc::kill(*p, libc::SIGKILL));
        // the setuid darling launchers (real uid 0) refuse the user's signal; they exit with their container (a cached
        // sudo only: an unattended password prompt, repeated, trips faillock)
        let _ = Command::new("sudo").args(["-n", "kill", "-9"]).args(pids.iter().map(u32::to_string)).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status();
    }
    // an earlier boot of this device (its 90 s AOT check, its watcher) outlived the stop and the launcher showed the
    // phone "starting" while one ran: those of this device end (not this process), with their children but an mtlvk
    let me = std::process::id();
    for b in super::boots().into_iter().filter(|b| b.pid != me && proc::same_path(&b.device, dev)) {
        for c in Proc::all().filter(|c| c.ppid() == b.pid && c.comm() != "mtlvk") {
            proc::kill(c.0, libc::SIGTERM);
        }
        proc::kill(b.pid, libc::SIGTERM);
    }
    let _ = crate::devlife::run_within(Command::new(darling).arg("shutdown").env("DPREFIX", prefix).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()), Duration::from_secs(30));
    for i in 0..50 {
        let left = leftovers(prefix);
        if left.is_empty() {
            break;
        }
        if i == 0 || i == 19 {
            tracing::info!("ending leftover container processes of {}: {left:?}", prefix.display());
        }
        left.iter().for_each(|p| proc::kill(*p, libc::SIGKILL));
        std::thread::sleep(Duration::from_millis(100));
    }
    // its scope's join loop polls on for up to 3 s: erase / clone right after a stop found the phone still starting
    for p in Proc::all().filter(|p| p.comm() == "x86sim-ctl" && p.argv().get(1..4).is_some_and(|a| a == ["ctl", "boot", "join"]) && p.var("DPREFIX").is_some_and(|d| Path::new(&d) == prefix)) {
        proc::kill(p.0, libc::SIGTERM);
    }
    let init = prefix.join(".init.pid");
    if proc::pidfile(&init).is_none_or(|p| !Proc(p).alive()) {
        let _ = std::fs::remove_file(init);
        let _ = std::fs::remove_file(prefix.join(".darlingserver.sock"));
    }
    if leftovers(prefix).is_empty() {
        socket_links().for_each(|links| drop_socket_links(&links, prefix, unsafe { libc::geteuid() }));
    }
}

/// Where Darling's socket calls keep a short link to the directory of each socket whose path is too long for Linux
/// (libsystem_kernel's duct.c): one more for every boot's com.apple.launchd.* directories, and nothing there removes one.
/// A user's links are in the first of the sixteen numbered folders that is theirs. Up to v15 all users shared the one
/// without a number, and it still has links from then.
fn socket_links() -> impl Iterator<Item = std::path::PathBuf> {
    std::iter::once(SHARED_LINKS.into()).chain((0..16).map(|n| format!("{SHARED_LINKS}-{n}").into()))
}
const SHARED_LINKS: &str = "/tmp/.x86sim-afu";

/// Whether no folder is left for the links of a phone of user `me`: Darling takes the first of the numbered names that is
/// free or this user's own folder. Without one, only sockets with short paths work.
fn no_socket_links(mut folders: impl Iterator<Item = std::path::PathBuf>, me: u32) -> bool {
    use std::os::unix::fs::MetadataExt;
    folders.all(|f| f.symlink_metadata().is_ok_and(|m| !m.is_dir() || m.uid() != me))
}

/// At a boot: says so if there is no folder for the phone's links to sockets
pub(super) fn check_socket_links() {
    if no_socket_links(socket_links().skip(1), unsafe { libc::geteuid() }) {
        tracing::warn!("none of /tmp/.x86sim-afu-0 to -15 can be used, other users have them. This phone's services with long socket paths won't work. Have one removed, then start the phone again");
    }
}

/// Removes the links in `links` to directories of `prefix`, whose container has stopped. Darling makes one again where a
/// later boot needs it. Another prefix's, whose phone may run, stay, and so does what is no link. The shared folder can be
/// another user's: only links of user `me` go. A numbered one of another user's has none of them and is left alone. A link
/// in its place is not followed: it can lead to a folder with links of the phone's own. The open folder is used from then
/// on, whatever takes its name meanwhile.
fn drop_socket_links(links: &Path, prefix: &Path, me: u32) {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    if let Ok(dir) = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY).open(links) {
        if links == Path::new(SHARED_LINKS) || dir.metadata().is_ok_and(|m| m.uid() == me) {
            drop_links_in(&dir, prefix, me);
        }
    }
}

/// drop_socket_links() in the open folder. It doesn't get the path, so that it can't look it up again.
fn drop_links_in(dir: &std::fs::File, prefix: &Path, me: u32) {
    use std::os::unix::fs::MetadataExt;
    let real = proc::realpath(prefix);
    for link in std::fs::read_dir(format!("/proc/self/fd/{}", dir.as_raw_fd())).into_iter().flatten().flatten().map(|e| e.path()) {
        let mine = std::fs::symlink_metadata(&link).is_ok_and(|m| m.uid() == me);
        if mine && std::fs::read_link(&link).is_ok_and(|to| to.starts_with(prefix) || to.starts_with(&real)) {
            let _ = std::fs::remove_file(link);
        }
    }
}

/// `argv` in a systemd user scope with a disk read/write cap and low IO/CPU weight (cli/lib/config.sh's limits: the
/// device's own values, then x86sim.env / limits.env). A cold boot re-reads the runtime from disk whenever the page
/// cache was evicted (~185 MB/s uncapped), which stalls the rest of the desktop; every process the stack spawns stays
/// in the scope. X86SIM_IO_MAX bytes/s (default 40M; 0 = no scope), X86SIM_IO_IOPS (4000), X86SIM_IO_DEV (default:
/// the block device holding the repo), X86SIM_CPU_WEIGHT (40; desktop apps are 100), X86SIM_CPU_QUOTA (e.g. 400%),
/// X86SIM_MEM_MAX. Every scope goes under x86sim.slice, whose MemoryMax is X86SIM_TOTAL_MEM_MAX (set again at each boot,
/// so a change applies to the devices already running). X86SIM_DEVICE_SWAP (auto|on|off): may the devices' memory go
/// to swap (core limits::device_swap: zram yes, a disk no). Delegate=yes: the scope owns its controllers so the
/// cgroup.procs joins below work. Without a systemd user manager the command runs as it is, uncapped.
pub fn scope(var: &dyn Fn(&str) -> String, unit: &str, argv: &[&std::ffi::OsStr]) -> Command {
    let io = Some(var("X86SIM_IO_MAX")).filter(|v| !v.is_empty()).unwrap_or_else(|| "40M".into());
    let plain = || {
        let mut c = Command::new(argv[0]);
        c.args(&argv[1..]);
        c
    };
    if io == "0" {
        return plain();
    }
    if !crate::sim::user_systemd() {
        if ["X86SIM_MEM_MAX", "X86SIM_CPU_QUOTA", "X86SIM_TOTAL_MEM_MAX"].iter().any(|k| !var(k).is_empty()) {
            tracing::warn!("no systemd user manager: X86SIM_MEM_MAX / X86SIM_CPU_QUOTA / X86SIM_TOTAL_MEM_MAX not applied (no disk IO cap either)");
        }
        return plain();
    }
    let swap = if crate::limits::device_swap(&var("X86SIM_DEVICE_SWAP")).0 { "infinity" } else { "0" };
    let ctl = |props: &[String]| {
        let _ = Command::new("systemctl").args(["--user", "set-property", "--runtime", "x86sim.slice"]).args(props).stdout(Stdio::null()).stderr(Stdio::null()).status().map(|s| s.success());
    };
    let total = var("X86SIM_TOTAL_MEM_MAX");
    if !total.is_empty() {
        ctl(&[format!("MemoryMax={total}"), format!("MemorySwapMax={swap}")]);
    } else {
        ctl(&["MemoryMax=infinity".into(), "MemorySwapMax=infinity".into()]);
    }
    let dev = Some(var("X86SIM_IO_DEV")).filter(|v| !v.is_empty()).unwrap_or_else(|| {
        let out = Command::new("df").arg("--output=source").arg(crate::aot::repo_root()).output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
        out.lines().last().unwrap_or("").trim().to_string()
    });
    let iops = Some(var("X86SIM_IO_IOPS")).filter(|v| !v.is_empty()).unwrap_or_else(|| "4000".into());
    let weight = Some(var("X86SIM_CPU_WEIGHT")).filter(|v| !v.is_empty()).unwrap_or_else(|| "40".into());
    let mut c = Command::new("systemd-run");
    c.args(["--user", "--scope", "--quiet", "--collect", &format!("--unit={unit}"), "--slice=x86sim.slice", "-p", "Delegate=yes"]);
    let mut p = |kv: String| {
        c.args(["-p", &kv]);
    };
    if !var("X86SIM_CPU_QUOTA").is_empty() {
        p(format!("CPUQuota={}", var("X86SIM_CPU_QUOTA")));
    }
    p("IOWeight=10".into());
    p(format!("CPUWeight={weight}"));
    p(format!("IOReadBandwidthMax={dev} {io}"));
    p(format!("IOWriteBandwidthMax={dev} {io}"));
    p(format!("IOReadIOPSMax={dev} {iops}"));
    if !var("X86SIM_MEM_MAX").is_empty() {
        p(format!("MemoryMax={}", var("X86SIM_MEM_MAX")));
    }
    p(format!("MemorySwapMax={swap}"));
    c.arg("--").args(argv);
    c
}

/// A stop and restart can reuse the same prefix and UDID between sweeps.
/// The process that created this scope must still own this boot.
fn same_boot(owner: Option<&str>) -> bool {
    owner.is_none_or(|o| o.parse().is_ok_and(ProcId::alive))
}

/// Moves this phone's processes that run outside its scope into it (the one this process runs in), so MemoryMax
/// counts real guest RSS: its darlingserver (a first darling touch from elsewhere), its guests (SIMULATOR_UDID),
/// Darling's loaders (__mldr_sockpath, A64_DPREFIX) and host helpers (DPREFIX). Every phone's processes have
/// X86SIM_A64_*, and taking those pulled the other running phones into this scope (stopping this phone then killed
/// them too). A process that ends during the scan is skipped (issue #122).
pub fn join_scope(prefix: &Path, udid: &str) {
    let Some(cg) = Proc(std::process::id()).cgroup() else { return };
    let scope = Path::new("/sys/fs/cgroup").join(cg.trim_start_matches('/'));
    let procs = scope.join("cgroup.procs");
    let pre = prefix.to_string_lossy();
    let want = [format!("DPREFIX={pre}"), format!("A64_DPREFIX={pre}"), format!("__mldr_sockpath={pre}/.darlingserver.sock"), format!("SIMULATOR_UDID={udid}")];
    let want = if udid.is_empty() { &want[..3] } else { &want[..] };
    // Every 3 s during startup. Moving processes already in this scope
    // locks the cgroup for no benefit. Still check escapees on every pass.
    let joined: std::collections::HashSet<u32> = crate::oom::cgroup_pids(&scope).unwrap_or_default().into_iter().collect();
    let owner = std::env::var("A64_SCOPE_OWNER").ok();
    let server = recorded_server(prefix);
    for p in Proc::all().filter(|p| !joined.contains(&p.0)) {
        let mine = server.map_or_else(|| is_server(&p, prefix), |pid| pid == p.0) || p.has_env(want);
        if !mine {
            continue;
        }
        if !same_boot(owner.as_deref()) || (std::fs::write(&procs, p.0.to_string()).is_err() && std::fs::metadata(&procs).is_err()) {
            return;
        }
    }
}

/// The darlingserver <prefix>/.init.pid names runs (no /proc scan)
pub(crate) fn darlingserver_recorded(prefix: &Path) -> bool {
    recorded_server(prefix).is_some()
}

/// `x86sim ctl boot inner` (in the scope): warm the page cache with the last boot's hot ranges (A64_PREFETCH_HOT,
/// read from inside the scope so they count against its IO cap), join the phone's escapees for 90 s (a child, ending
/// with the darlingserver), then become `timeout A64_TIMEOUT darling shell sh -c <A64_CMDFILE>`.
pub fn inner() -> anyhow::Result<i32> {
    use std::os::unix::process::CommandExt;
    let var = |k: &str| std::env::var(k).unwrap_or_default();
    let me = crate::aot::bin();
    let hot = var("A64_PREFETCH_HOT");
    if !hot.is_empty() {
        let _ = proc::spawn_detached(Command::new(&me).args(["ctl", "prefetch", "apply"]).args(hot.split_whitespace()).stdout(Stdio::null()).stderr(Stdio::null()), false, false);
    }
    let cmd = std::fs::read_to_string(var("A64_CMDFILE"))?;
    let udid = cmd.split("SIMULATOR_UDID=").nth(1).map(|r| r.chars().take_while(|c| c.is_ascii_hexdigit() || *c == '-').collect::<String>()).unwrap_or_default();
    join_scope(Path::new(&var("DPREFIX")), &udid);
    let _ = proc::spawn_detached(Command::new(&me).args(["ctl", "boot", "join"]).env("A64_UDID", &udid).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()), false, false);
    let err = Command::new("timeout").arg(var("A64_TIMEOUT")).arg(var("X86SIM_DARLING")).args(["shell", "sh", "-c", &cmd]).stdin(Stdio::null()).exec();
    Err(err.into())
}

/// `x86sim ctl boot join`: join_scope every 3 s for 90 s, or until the phone's darlingserver is gone
pub fn join_loop() -> anyhow::Result<i32> {
    let prefix = std::path::PathBuf::from(std::env::var("DPREFIX").unwrap_or_default());
    let udid = std::env::var("A64_UDID").unwrap_or_default();
    let owner = std::env::var("A64_SCOPE_OWNER").ok();
    for _ in 0..30 {
        std::thread::sleep(Duration::from_secs(3));
        // a stopped phone's loop ended only after its 90 s: it kept moving the next boot's processes into this
        // (stopped) scope
        if !same_boot(owner.as_deref()) || darlingserver(&prefix).is_none() {
            break;
        }
        join_scope(&prefix, &udid);
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A phone's stop ends only its own container's launchers: never the AOT builders running tests/arm64/run.sh in
    /// the shared test prefix (their command line has a64home too), nor another phone's. Stand-ins: sh processes whose
    /// argv are the darling path and a launcher's arguments.
    #[test]
    fn launchers_of_one_prefix() {
        let t = std::env::temp_dir().join(format!("x86sim-launchers-{}", std::process::id()));
        let (darling, dev, st, phone, test) = (t.join("bin/darling"), t.join("devices/phone"), t.join("run-a64-phone"), t.join("a64prefix-phone"), t.join("a64testprefix"));
        let mut kids = vec![];
        let mut launcher = |dp: Option<&Path>, args: &[String]| -> u32 {
            let mut c = Command::new("sh");
            c.args(["-c", "while :; do sleep 0.2; done"]).arg(&darling).args(args).stdout(Stdio::null());
            match dp {
                Some(d) => c.env("DPREFIX", d),
                None => c.env_remove("DPREFIX"),
            };
            let ch = c.spawn().unwrap();
            let pid = ch.id();
            kids.push(ch);
            pid
        };
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let a64home = s(&["shell", "env", "HOME=/Volumes/SystemRoot/x/a64home", "/bin/true"]);
        let p1 = launcher(Some(&phone), &s(&["shell", "sh", "-c", &format!("cat {}/sim.env", dev.display())]));
        let p2 = launcher(Some(&phone), &s(&["shell", "sh", "-c", &format!("ls {}/simhost.cmd", st.display())]));
        let p3 = launcher(Some(&phone), &a64home);
        let builder = launcher(Some(&test), &s(&["shell", "env", "HOME=/Volumes/SystemRoot/x/a64home", "/x/aotbuilder"]));
        let noenv = launcher(None, &a64home);
        launcher(Some(&t.join("a64prefix-other")), &s(&["shell", "sh", "-c", &format!("cat {}/devices/other/sim.env", t.display())]));
        std::thread::sleep(Duration::from_millis(300));
        let sorted = |mut v: Vec<u32>| {
            v.sort();
            v
        };
        let got = (sorted(launchers(&darling, &dev, &st, &phone)), sorted(launchers(&darling, &t.join("devices/none"), &t.join("run-none"), &test)));
        for mut k in kids {
            let _ = k.kill();
            let _ = k.wait();
        }
        assert_eq!(got.0, sorted(vec![p1, p2, p3, noenv]), "a phone's stop");
        assert_eq!(got.1, sorted(vec![builder, noenv]), "the test prefix");
    }

    /// A stop removes the socket links to its own prefix, whichever way the boot named it, and no other's: not those of a
    /// prefix whose name begins with this one's, nor what is no link.
    #[test]
    fn a_stop_drops_the_socket_links_of_its_prefix() {
        use std::os::unix::fs::symlink;
        let t = std::env::temp_dir().join(format!("x86sim-socket-links-{}", std::process::id()));
        let (links, phone, named) = (t.join("links"), t.join("a64prefix-phone"), t.join("named"));
        for d in [&links, &phone.join("private/var/tmp/com.apple.launchd.a"), &t.join("a64prefix-phone2")] {
            std::fs::create_dir_all(d).unwrap();
        }
        symlink(&phone, &named).unwrap();
        symlink(phone.join("private/var/tmp/com.apple.launchd.a"), links.join("1-1")).unwrap();
        symlink(phone.join("private/var/tmp/com.apple.launchd.gone"), links.join("2-2")).unwrap();
        symlink(named.join("private/var/tmp/com.apple.launchd.a"), links.join("3-3")).unwrap();
        symlink(t.join("a64prefix-phone2"), links.join("4-4")).unwrap();
        std::fs::write(links.join("5-5"), "").unwrap();
        let me = unsafe { libc::geteuid() };
        drop_socket_links(&links, &named, me);
        let mut left: Vec<_> = std::fs::read_dir(&links).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        left.sort();
        drop_socket_links(&t.join("none"), &phone, me);
        let _ = std::fs::remove_dir_all(&t);
        assert_eq!(left, ["4-4", "5-5"]);
    }

    /// The names that duct.c uses, and v15's
    #[test]
    fn socket_link_folders() {
        let all: Vec<_> = socket_links().map(|p| p.into_os_string().into_string().unwrap()).collect();
        assert_eq!((all.len(), &*all[0], &*all[1], &*all[16]), (17, "/tmp/.x86sim-afu", "/tmp/.x86sim-afu-0", "/tmp/.x86sim-afu-15"));
    }

    /// A boot has something to say only if every name is taken: by a link, a file or another user's folder
    #[test]
    fn a_boot_says_when_all_link_folders_are_taken() {
        let t = std::env::temp_dir().join(format!("x86sim-socket-links-taken-{}", std::process::id()));
        let all = || ["folder", "file", "link"].into_iter().map(|n| t.join(n));
        let me = unsafe { libc::geteuid() };
        std::fs::create_dir_all(t.join("folder")).unwrap();
        std::fs::write(t.join("file"), "").unwrap();
        let free = no_socket_links(all(), me + 1);
        std::os::unix::fs::symlink("folder", t.join("link")).unwrap();
        let (taken, own) = (no_socket_links(all(), me + 1), no_socket_links(all(), me));
        let _ = std::fs::remove_dir_all(&t);
        assert_eq!((free, taken, own), (false, true, false));
    }

    /// The folder can be every user's: another user's link stays, even one to this prefix. A link in place of the folder stays,
    /// too, and so do the links where it leads, here in the phone's own files.
    #[test]
    fn a_stop_keeps_other_users_links_and_follows_no_linked_folder() {
        use std::os::unix::fs::symlink;
        let t = std::env::temp_dir().join(format!("x86sim-socket-links-kept-{}", std::process::id()));
        let (links, phone, linked) = (t.join("links"), t.join("a64prefix-phone"), t.join("linked"));
        let inside = phone.join("private/var/tmp");
        for d in [&links, &inside.join("com.apple.launchd.a")] {
            std::fs::create_dir_all(d).unwrap();
        }
        symlink(inside.join("com.apple.launchd.a"), links.join("1-1")).unwrap();
        symlink(inside.join("com.apple.launchd.a"), inside.join("own")).unwrap();
        symlink(&inside, &linked).unwrap();
        let there = |p: &Path| p.symlink_metadata().is_ok();
        let me = unsafe { libc::geteuid() };
        drop_socket_links(&links, &phone, me + 1);
        drop_links_in(&std::fs::File::open(&links).unwrap(), &phone, me + 1);
        let others = there(&links.join("1-1"));
        drop_socket_links(&linked, &phone, me);
        let (folder, own) = (there(&linked), there(&inside.join("own")));
        drop_socket_links(&links, &phone, me);
        let mine = there(&links.join("1-1"));
        let _ = std::fs::remove_dir_all(&t);
        assert_eq!((others, folder, own, mine), (true, true, true, false));
    }

    /// Something else takes the folder's name during the stop: only the folder that was opened loses a link.
    #[test]
    fn a_stop_keeps_to_the_folder_it_opened() {
        use std::os::unix::fs::symlink;
        let t = std::env::temp_dir().join(format!("x86sim-socket-links-swapped-{}", std::process::id()));
        let (links, moved, phone, files) = (t.join("links"), t.join("moved"), t.join("a64prefix-phone"), t.join("files"));
        for d in [&links, &phone, &files] {
            std::fs::create_dir_all(d).unwrap();
        }
        symlink(phone.join("a"), links.join("1-1")).unwrap();
        symlink(phone.join("a"), files.join("1-1")).unwrap();
        let dir = std::fs::File::open(&links).unwrap();
        std::fs::rename(&links, &moved).unwrap();
        symlink(&files, &links).unwrap();
        drop_links_in(&dir, &phone, unsafe { libc::geteuid() });
        let there = |p: &Path| p.symlink_metadata().is_ok();
        let left = (there(&files.join("1-1")), there(&moved.join("1-1")));
        let _ = std::fs::remove_dir_all(&t);
        assert_eq!(left, (true, false));
    }

    /// Issue #122: the scan survives processes that end between listing /proc and reading them
    #[test]
    fn stale_scope_owners_cannot_claim_a_restarted_phone() {
        let ProcId { pid, start } = ProcId::of(std::process::id()).unwrap();
        assert!(same_boot(None));
        assert!(same_boot(Some(&format!("{pid}:{start}"))));
        assert!(!same_boot(Some(&format!("{pid}:{}", start + 1))));
        assert!(!same_boot(Some("0:1")));
        assert!(!same_boot(Some("bad")));
    }

    #[test]
    fn join_survives_churn() {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s = stop.clone();
        let churn = std::thread::spawn(move || {
            while !s.load(std::sync::atomic::Ordering::Relaxed) {
                let _ = Command::new("sh").args(["-c", "sleep 0.003", "darlingserver-churn"]).status();
            }
        });
        for _ in 0..100 {
            join_scope(Path::new("/nonexistent-x86sim-test"), "");
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        churn.join().unwrap();
    }
}

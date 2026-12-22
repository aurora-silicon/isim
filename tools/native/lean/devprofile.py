#!/usr/bin/env python3
"""devprofile.py: one read-only resource profile of a running native isim device (docs/native/LEAN.md "Measuring").

usage: devprofile.py DEVICE [--secs 30] [--out FILE.json] [--label NAME] [--dedup] [--top 15]

Finds the device's processes from its systemd slice (build.sh ISIM_SCOPE=1 boots: isim-<device>.slice, which holds
the Darling container and mtlvk), else from every mldr/darlingserver process plus $ISIM_WORK/run/mtlvk.pid. It
samples twice, SECONDS apart, and reports per process and in total:
  memory   RSS, PSS, USS (private clean + dirty), private dirty, swap (smaps_rollup)
  where    private dirty by kind (smaps): cache-TEXT (patched executable pages of the dyld shared cache: every process
           holds its own copy), cache-DATA (writable cache pages: __DATA/__AUTH COW), cache-RO, memfd:<name>
           (Darling's Mach VM objects, IOSurfaces), anon (malloc, stacks), file (other mapped files)
  cpu      % of one core over the window
  wakeups  context switches per second (voluntary + involuntary, summed over every thread; a thread that sleeps and
           is woken once counts one), and the threads that woke most
  cgroup   the slice's memory.current / memory.stat (anon, file, shmem, swap) when it has one
--dedup also reads every anonymous page of every process (/proc/<pid>/pagemap + /proc/<pid>/mem, in the holder's
user namespace when run through build.sh) and counts identical ones: what kernel samepage merging or a shared
mapping would save. Nothing is signalled or written except --out.
"""
import argparse, collections, glob, hashlib, json, os, re, struct, sys, time

HZ = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


def rd(p, default=""):
    try:
        with open(p) as f:
            return f.read()
    except OSError:
        return default


def cgroup_pids(base, below=True):
    """pids of the cgroup at BASE, and of those below it"""
    dirs = [d for d, _, _ in os.walk(base)] if below else [base]
    return [int(x) for d in dirs for x in rd(os.path.join(d, "cgroup.procs")).split()]


def slice_pids(dev):
    """pids of the device's systemd slice (isim-<escaped device name>.slice), or [] when there is none."""
    import subprocess
    name = os.path.basename(os.path.realpath(dev))
    esc = re.sub(r"[^A-Za-z0-9:_.]", lambda m: "\\x%02x" % ord(m.group()), name)
    uid = os.getuid()
    try:
        cg = subprocess.run(["systemctl", "--user", "show", "-p", "ControlGroup", "--value", "isim-%s.slice" % esc],
                            capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        cg = ""
    if cg and os.path.isdir("/sys/fs/cgroup" + cg):
        pids = cgroup_pids("/sys/fs/cgroup" + cg)
        if pids:
            return "/sys/fs/cgroup" + cg, pids
    for base in glob.glob("/sys/fs/cgroup/user.slice/user-%d.slice/user@%d.service/**/isim-%s.slice" % (uid, uid, esc),
                          recursive=True) + glob.glob("/sys/fs/cgroup/**/isim-%s.slice" % esc, recursive=True):
        pids = cgroup_pids(base)
        if pids:
            return base, pids
    return None, []


def exe_pids(work):
    pids = []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                e = os.readlink("/proc/%s/exe" % d)
            except OSError:
                continue
            if e.endswith("/mldr") or e.endswith("/darlingserver"):
                pids.append(int(d))
    try:
        p = int(rd(os.path.join(work, "run/mtlvk.pid")).split()[0])
        if os.path.exists("/proc/%d" % p):
            pids.append(p)
    except (IndexError, ValueError):
        pass
    return pids


def label(pid):
    try:
        args = [a.decode(errors="replace") for a in open("/proc/%d/cmdline" % pid, "rb").read().split(b"\0") if a]
    except OSError:
        args = []
    comm = rd("/proc/%d/comm" % pid).strip()
    a0 = args[0] if args else comm
    i = a0.find(".app/")
    if i > 0:
        return a0[:i].rsplit("/", 1)[-1]
    i = a0.find(".appex/")
    if i > 0:
        return a0[:i].rsplit("/", 1)[-1] + ".appex"
    b = a0.rsplit("/", 1)[-1]
    return b or comm


def threads(pid):
    out = {}
    for t in glob.glob("/proc/%d/task/*" % pid):
        st = rd(t + "/status")
        v = re.search(r"voluntary_ctxt_switches:\s+(\d+)", st)
        n = re.search(r"nonvoluntary_ctxt_switches:\s+(\d+)", st)
        if v and n:
            out[int(t.rsplit("/", 1)[1])] = (int(v.group(1)) + int(n.group(1)), rd(t + "/comm").strip())
    return out


def cpu_ticks(pid):
    s = rd("/proc/%d/stat" % pid)
    f = s[s.rfind(")") + 2:].split()
    return (int(f[11]) + int(f[12]), int(f[19])) if len(f) > 19 else (0, 0)


def rollup(pid):
    r = {}
    for line in rd("/proc/%d/smaps_rollup" % pid).splitlines():
        p = line.split()
        if len(p) >= 2 and p[0].endswith(":") and p[1].isdigit():
            r[p[0][:-1]] = int(p[1])
    return r


def kinds(pid):
    """private dirty (+ swap) kB by mapping kind, and the anonymous-page ranges for --dedup."""
    g = collections.Counter()
    cur = None
    for line in rd("/proc/%d/smaps" % pid).splitlines():
        first = line.split(None, 1)[0] if line else ""
        if "-" in first and not first.endswith(":"):
            parts = line.split(None, 5)
            perms = parts[1]
            rest = parts[5] if len(parts) > 5 else ""
            if "dyld_sim_shared_cache" in rest or "dyld_shared_cache" in rest:
                cur = "cache-TEXT" if "x" in perms else "cache-DATA" if "w" in perms else "cache-RO"
            elif rest.startswith("/memfd:"):
                cur = "memfd:" + re.sub(r"[0-9a-f]{6,}|\d+", "#", rest[7:].split(" (deleted)")[0])[:32]
            elif rest.startswith("[stack") or rest == "[heap]" or not rest:
                cur = "anon"
            elif rest.startswith("["):
                cur = rest
            else:
                cur = "file:" + os.path.basename(rest)[:32]
        elif first in ("Private_Dirty:", "Swap:"):
            g[cur] += int(line.split()[1])
    return g


def sample(pids):
    res = {}
    for p in pids:
        try:
            t, start = cpu_ticks(p)
            res[p] = dict(cpu=t, start=start, thr=threads(p), mem=rollup(p), label=label(p))
        except (OSError, ValueError):
            pass
    return res


def dedup(pids):
    """Hash every present anonymous page (pagemap bit 63 set, bit 61 clear) of every process. Returns
    (pages, zero pages, pages that duplicate an earlier page, by-kind duplicate counts)."""
    seen = {}
    zero = bytes(PAGE)
    total = zeros = dups = 0
    unread = 0
    for p in pids:
        try:
            pm = open("/proc/%d/pagemap" % p, "rb", buffering=0)
            mem = open("/proc/%d/mem" % p, "rb", buffering=0)
        except OSError:
            unread += 1
            continue
        with pm, mem:
            for line in rd("/proc/%d/maps" % p).splitlines():
                parts = line.split(None, 5)
                a, b = (int(x, 16) for x in parts[0].split("-"))
                if "r" not in parts[1] or (len(parts) > 5 and parts[5].startswith("[v")):
                    continue
                n = (b - a) // PAGE
                try:
                    pm.seek(a // PAGE * 8)
                    ent = pm.read(n * 8)
                except OSError:
                    continue
                for i in range(len(ent) // 8):
                    e = struct.unpack_from("<Q", ent, i * 8)[0]
                    if not (e >> 63) & 1 or (e >> 61) & 1:   # not present, or a file page / shared anon
                        continue
                    try:
                        mem.seek(a + i * PAGE)
                        data = mem.read(PAGE)
                    except OSError:
                        continue
                    total += 1
                    if data == zero:
                        zeros += 1
                        continue
                    h = hashlib.blake2b(data, digest_size=16).digest()
                    if h in seen:
                        dups += 1
                    else:
                        seen[h] = 1
    return dict(anon_pages=total, page_kb=PAGE // 1024, zero_pages=zeros, duplicate_pages=dups,
                mergeable_mb=round((zeros + dups) * PAGE / 1048576, 1), unread_procs=unread)


# aarch64 Linux syscall numbers a waiting thread sits in (asm-generic)
SYSCALLS = {22: "epoll_pwait", 73: "ppoll", 72: "pselect6", 98: "futex", 101: "nanosleep", 115: "clock_nanosleep",
            63: "read", 212: "recvmsg", 207: "recvfrom", 211: "sendmsg", 64: "write", 29: "ioctl", 260: "wait4",
            95: "waitid", 422: "futex_time64", 449: "futex_waitv", 441: "epoll_pwait2", 133: "rt_sigsuspend",
            137: "rt_sigtimedwait", 124: "sched_yield", 168: "getcpu", 278: "getrandom"}
FUTEX, EPOLL = (98, 422), (22, 441)
if os.uname().machine == "x86_64":   # for tests on a build host
    SYSCALLS = {232: "epoll_wait", 281: "epoll_pwait", 202: "futex", 7: "poll", 271: "ppoll", 23: "select",
                35: "nanosleep", 230: "clock_nanosleep", 0: "read", 47: "recvmsg", 45: "recvfrom", 46: "sendmsg",
                1: "write", 16: "ioctl", 61: "wait4", 24: "sched_yield"}
    FUTEX, EPOLL = (202,), (232, 281)


def why(hot, secs=3.0, every=0.002):
    """What the hottest threads wait in: /proc/<pid>/task/<tid>/syscall sampled every EVERY s for SECS s, and how
    often each thread ran (a change of its context-switch count between samples)."""
    tids = [(p, t) for _, p, _, _, t in hot]
    hist = {k: collections.Counter() for k in tids}
    end = time.monotonic() + secs
    while time.monotonic() < end:
        for k in tids:
            s = rd("/proc/%d/task/%d/syscall" % k).split()
            if not s:
                continue
            if s[0] == "running":
                hist[k]["running"] += 1
                continue
            try:
                n = int(s[0])
            except ValueError:
                continue
            name = SYSCALLS.get(n, str(n))
            if n in FUTEX and len(s) > 4:   # futex: op and whether there is a timeout
                name += "(op %d%s)" % (int(s[2], 16) & 0x7f, ", timeout" if int(s[4], 16) else "")
            elif n in EPOLL and len(s) > 4:
                name += "(timeout %d)" % (int(s[4], 16) if int(s[4], 16) < 1 << 31 else -1)
            hist[k][name] += 1
        time.sleep(every)
    return hist


def cgroup_mem(base):
    if not base:
        return None
    st = {}
    for l in rd(os.path.join(base, "memory.stat")).splitlines():
        k, _, v = l.partition(" ")
        if v.isdigit():
            st[k] = int(v)
    mb = lambda v: round(int(v or 0) / 1048576, 1)
    res = dict(current_mb=mb(rd(os.path.join(base, "memory.current")).strip() or 0),
               swap_mb=mb(rd(os.path.join(base, "memory.swap.current")).strip() or 0),
               anon_mb=mb(st.get("anon")), file_mb=mb(st.get("file")), shmem_mb=mb(st.get("shmem")),
               zswap_mb=mb(st.get("zswap")), kernel_mb=mb(st.get("kernel")), unevictable_mb=mb(st.get("unevictable")))
    # per scope of the slice (the container, mtlvk): which one holds the shmem (GPU buffers are shmem-backed GEM
    # objects charged to mtlvk's scope; IOSurfaces are memfds charged to whoever touched them first)
    sc = {}
    for d in sorted(os.listdir(base)):
        q = os.path.join(base, d)
        if not os.path.isdir(q):
            continue
        procs = cgroup_pids(q, below=False)
        who = sorted({rd("/proc/%s/comm" % x).strip() for x in procs[:200]} - {""})
        cst = {}
        for l in rd(os.path.join(q, "memory.stat")).splitlines():
            k, _, v = l.partition(" ")
            if v.isdigit():
                cst[k] = int(v)
        sc[d] = dict(procs=len(procs), who=("mtlvk" if "mtlvk" in who else ",".join(who[:3])),
                     current_mb=mb(rd(os.path.join(q, "memory.current")).strip() or 0), anon_mb=mb(cst.get("anon")),
                     shmem_mb=mb(cst.get("shmem")), file_mb=mb(cst.get("file")),
                     swap_mb=mb(rd(os.path.join(q, "memory.swap.current")).strip() or 0))
    res["scopes"] = sc
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("device")
    ap.add_argument("--secs", type=float, default=30)
    ap.add_argument("--out")
    ap.add_argument("--label", default="")
    ap.add_argument("--dedup", action="store_true")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--why", action="store_true", help="after the window, sample what the 12 threads that woke most "
                    "wait in (their current syscall, every 2 ms for 3 s)")
    ap.add_argument("--starts", type=float, metavar="T0",
                    help="only list when each process started, in s after the wall time T0 (a boot's runs/boot-*.t0)")
    ap.add_argument("--ds", type=int, metavar="PID", help="the device is the processes in this darlingserver's mount "
                    "namespace (when several containers run and the device has no slice)")
    a = ap.parse_args()
    work = os.environ.get("ISIM_WORK", os.path.expanduser("~/isim-native"))
    base, pids = (None, []) if a.ds else slice_pids(a.device)
    if a.ds:
        ns = os.stat("/proc/%d/ns/mnt" % a.ds).st_ino
        for d in os.listdir("/proc"):
            try:
                if d.isdigit() and os.stat("/proc/%s/ns/mnt" % d).st_ino == ns:
                    pids.append(int(d))
            except OSError:
                pass
    if not pids:
        pids = exe_pids(work)
    if not pids:
        sys.exit("devprofile.py: no processes of %s (not booted?)" % a.device)
    if a.starts is not None:
        now_wall, now_boot = time.time(), time.clock_gettime(time.CLOCK_BOOTTIME)
        out = []
        for p in pids:
            try:
                _, st = cpu_ticks(p)
            except (OSError, ValueError):
                continue
            out.append((now_wall - (now_boot - st / HZ) - a.starts, p, label(p)))
        for t, p, n in sorted(out):
            print("%8.2f s  %7d  %s" % (t, p, n))
        return
    mi0 = dict(l.split(":", 1) for l in rd("/proc/meminfo").splitlines() if ":" in l)
    t0 = time.monotonic()
    s0 = sample(pids)
    time.sleep(a.secs)
    if base:
        _, pids = slice_pids(a.device)
    t1 = time.monotonic()
    s1 = sample(pids)
    wall = t1 - t0
    rows, hot = [], []
    for p, v in s1.items():
        b = s0.get(p)
        same = b and b["start"] == v["start"]
        cpu = (v["cpu"] - (b["cpu"] if same else 0)) / HZ / wall * 100
        sw = 0
        for tid, (n, comm) in v["thr"].items():
            d = n - (b["thr"].get(tid, (0, ""))[0] if same else 0)
            sw += d
            if d > 0:
                hot.append((d / wall, p, v["label"], comm, tid))
        m = v["mem"]
        rows.append(dict(pid=p, name=v["label"], new=not same, threads=len(v["thr"]), cpu_pct=round(cpu, 2),
                         wakeups_s=round(sw / wall, 1), rss_kb=m.get("Rss", 0), pss_kb=m.get("Pss", 0),
                         uss_kb=m.get("Private_Clean", 0) + m.get("Private_Dirty", 0),
                         pd_kb=m.get("Private_Dirty", 0), swap_kb=m.get("Swap", 0), kinds=kinds(p)))
    rows.sort(key=lambda r: -(r["uss_kb"] + r["swap_kb"]))
    tot = lambda k: sum(r[k] for r in rows)
    allk = collections.Counter()
    for r in rows:
        allk.update(r["kinds"])
    mb = lambda kb: round(kb / 1024, 1)
    mi = lambda k: round(int(mi0.get(k, "0 kB").split()[0]) / 1024)
    res = dict(label=a.label, device=os.path.realpath(a.device), wall_s=round(wall, 2), procs=len(rows),
               threads=tot("threads"), rss_mb=mb(tot("rss_kb")), pss_mb=mb(tot("pss_kb")), uss_mb=mb(tot("uss_kb")),
               pd_mb=mb(tot("pd_kb")), swap_mb=mb(tot("swap_kb")), cpu_pct=round(tot("cpu_pct"), 2),
               wakeups_s=round(tot("wakeups_s"), 1), exited=[s0[p]["label"] for p in s0 if p not in s1],
               kinds_mb={k: mb(v) for k, v in allk.most_common() if v >= 1024}, cgroup=cgroup_mem(base),
               host=dict(mem_total_mb=mi("MemTotal"), mem_available_mb=mi("MemAvailable"), cached_mb=mi("Cached"),
                         shmem_mb=mi("Shmem")),
               hot_threads=[dict(wakeups_s=round(w, 1), pid=p, tid=t, proc=n, thread=c)
                            for w, p, n, c, t in sorted(hot, reverse=True)[:25]],
               rows=[dict(r, kinds={k: mb(v) for k, v in r["kinds"].most_common(6) if v >= 256}) for r in rows])
    if a.why:
        top = sorted(hot, reverse=True)[:12]
        h = why(top)
        res["why"] = [dict(proc=n, thread=c, pid=p, tid=t, wakeups_s=round(w, 1), waits=dict(h[(p, t)].most_common(4)))
                      for w, p, n, c, t in top]
    if a.dedup:
        res["dedup"] = dedup([r["pid"] for r in rows])
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print("%s procs=%d threads=%d PSS=%.0fMB USS=%.0fMB privdirty=%.0fMB RSS=%.0fMB swap=%.0fMB cpu=%.2f%% wakeups=%.0f/s%s"
          % (a.label + ":" if a.label else "", res["procs"], res["threads"], res["pss_mb"], res["uss_mb"], res["pd_mb"],
             res["rss_mb"], res["swap_mb"], res["cpu_pct"], res["wakeups_s"],
             (" cgroup=%.0fMB (anon %.0f, file %.0f, swapped %.0f)" % (res["cgroup"]["current_mb"], res["cgroup"]["anon_mb"],
              res["cgroup"]["file_mb"], res["cgroup"]["swap_mb"])) if res["cgroup"] else ""))
    print("private dirty by kind: " + ", ".join("%s %.0f" % kv for kv in list(res["kinds_mb"].items())[:10]))
    if res["cgroup"]:
        print("cgroup: shmem %.0f MB, unevictable %.0f MB; " % (res["cgroup"]["shmem_mb"], res["cgroup"]["unevictable_mb"])
              + "; ".join("%s (%d procs: %s) %.0f MB (anon %.0f, shmem %.0f, file %.0f, swapped %.0f)" % (
                  k, v["procs"], v["who"], v["current_mb"], v["anon_mb"], v["shmem_mb"], v["file_mb"], v["swap_mb"])
                  for k, v in res["cgroup"]["scopes"].items()))
    if "dedup" in res:
        d = res["dedup"]
        print("anon pages %d: zero %d, duplicate %d -> %.0f MB mergeable" % (d["anon_pages"], d["zero_pages"],
              d["duplicate_pages"], d["mergeable_mb"]))
    print("%7s %-26s %7s %7s %7s %6s %7s %4s" % ("pid", "process", "USS", "PSS", "pdirty", "cpu%", "wake/s", "thr"))
    for r in rows[:a.top]:
        print("%7d %-26s %7.1f %7.1f %7.1f %6.2f %7.1f %4d%s" % (r["pid"], r["name"][:26], r["uss_kb"] / 1024,
              r["pss_kb"] / 1024, r["pd_kb"] / 1024, r["cpu_pct"], r["wakeups_s"], r["threads"], " new" if r["new"] else ""))
    for w in res.get("why", []):
        tot_s = sum(w["waits"].values()) or 1
        print("waits %-18s %-16s %6.0f/s: %s" % (w["proc"][:18], w["thread"][:16], w["wakeups_s"],
              ", ".join("%s %d%%" % (k, 100 * v // tot_s) for k, v in w["waits"].items())))
    print("most wakeups: " + ", ".join("%s/%s %.0f" % (h["proc"][:18], h["thread"][:14], h["wakeups_s"])
                                       for h in res["hot_threads"][:10]))


if __name__ == "__main__":
    main()

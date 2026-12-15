#!/usr/bin/env python3
"""jetsam-lite.py: a native stand-in for x86sim's jetsam (tools/launcher/core/src/services/jetsam.rs), host side.

The native sim has no memorystatus, so on its own it never reclaims anything. Every on-demand daemon that starts stays
up, and every app that goes to the background stays resident. The native Darling already writes the marks that x86sim's
jetsam reads (private/var/run/x86sim-jetsam/<dpid> holds "<band> <dirty flags: 1 tracked, 2 idle-exit, 4 dirty> ...",
and x86sim-suspended/<dpid> appears while RunningBoard keeps a process suspended). This script applies the same policy
to those marks and reclaims with SIGKILL, as a device's jetsam does. launchd starts a daemon again on its next lookup.
  - daemons that are tracked, idle-exit, clean and CPU-idle (<0.2 s per 10 s): reclaimed after IDLE s (30). HOT daemons
    wait IDLE_HOT s (600) while the phone has been touched or an app was in front lately. RESIDENT ones are never
    reclaimed.
  - apps suspended in the background: reclaimed after APP s (30). The most recent one waits LAST s (90). SpringBoard
    and the other UI shells are never reclaimed.
  - Spotlight / DockFolderViewService while suspended: reclaimed after UISVC s (60), unless ISIM_PARK parks them.
  - a memory warning (a touch of <dev>/data/var/run/memory_warning_simulation) when an app goes to the background, at
    most every WARN_EVERY s (10). libdispatch's SIMULATOR_MEMORY_WARNINGS source turns this into
    UIApplicationDidReceiveMemoryWarning and purges caches (CA, image, URL, malloc zone pressure relief).
Each relaunch within 60 s of a kill doubles that executable's grace (up to MAX s, 1800).

usage: jetsam-lite.py <devdir> [--prefix $DPREFIX (default $ISIM_WORK/dprefix)] [--status] [--once] [-v]
knobs: ISIM_JETSAM_<IDLE|IDLE_HOT|APP|LAST|UISVC|WARN_EVERY|MAX|INPUT>=seconds; ISIM_JETSAM_APPS=0 leaves apps alone;
       ISIM_JETSAM_WARN=0 sends no memory warnings.
Only processes in the container's pid namespace are considered, so other containers' processes are never touched.
"""
import argparse, os, signal, sys, time

POLL, CPU_WIN, CPU_IDLE, RELAUNCH = 2.0, 10.0, 0.2, 60.0
KNOBS = dict(IDLE=30.0, IDLE_HOT=600.0, APP=30.0, LAST=90.0, UISVC=60.0, WARN_EVERY=10.0, MAX=1800.0, INPUT=60.0)
HOT = set("containermanagerd containermanagerd_system trustd securityd iconservicesagent fontservicesd pkd appprotectiond "
          "tccd systemstatusd usernotificationsd sleepd diagnosticd mobilegestalt UserEventAgent nsurlsessiond cloudd".split())
DEMAND = set("passd financed locationd geod accountsd healthd healthappd calaccessd contactsd assetsd "
             "webbookmarksd medialibraryd identityservicesd nanoregistryd navd chronod weatherd newsd biomed "
             "searchd CoreSpotlightService assistant_cdmd ContextService STExtractionService "
             "localspeechrecognition com.apple.datamigrator siriactionsd assetsubscriptiond AppIntentsLiveEntityService".split())
RESIDENT = set("UserFontManager fontservicesd nsurlsessiond axassetsd assistantd".split())
NEVER = ("SpringBoard.app/", "PosterBoard.app/", "InputUI.app/", "Campo.app/", "WidgetRenderer_Default.app/",
         "WidgetRenderer_Activities.app/")
NEVER_EXT = ("MercuryPosterExtension.appex/",)
UISVC = ("Spotlight.app/", "DockFolderViewService.app/")
CLK = os.sysconf("SC_CLK_TCK")
BOOT = time.time() - float(open("/proc/uptime").read().split()[0])


def log(*a):
    print(time.strftime("%H:%M:%S"), "jetsam-lite:", *a, flush=True)


def name_of(exe):
    i = exe.find(".app/")
    if i < 0:
        i = exe.find(".appex/")
    if i < 0:
        i = exe.find(".xpc/")
    return exe[:i].rsplit("/", 1)[-1] if i >= 0 else exe.rsplit("/", 1)[-1]


def marks(d, fields):
    out = {}
    try:
        ents = os.listdir(d)
    except OSError:
        return out
    for e in ents:
        if not e.isdigit():
            continue
        p = os.path.join(d, e)
        try:
            mt = os.stat(p).st_mtime
            nums = [int(x) for x in open(p).read().split()] if fields else []
        except (OSError, ValueError):
            continue
        out[int(e)] = (mt, nums)
    return out


def container_ns(prefix):
    """the pid namespace of the container's launchd: a child of the prefix's darlingserver whose NSpid ends in 1"""
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            cmd = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if len(cmd) > 1 and cmd[0].endswith(b"darlingserver") and cmd[1].decode(errors="replace").rstrip("/") == prefix.rstrip("/"):
            for c in os.listdir("/proc"):
                if not c.isdigit():
                    continue
                try:
                    st = open(f"/proc/{c}/status").read()
                except OSError:
                    continue
                ppid = next((l.split()[1] for l in st.splitlines() if l.startswith("PPid:")), None)
                ns = next((l.split()[1:] for l in st.splitlines() if l.startswith("NSpid:")), [])
                if ppid == p and len(ns) > 1 and ns[-1] == "1":
                    return os.readlink(f"/proc/{c}/ns/pid")
    return None


def procs(ns):
    """Darling pid -> (Linux pid, exe, start epoch, cpu s)"""
    out = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            if os.readlink(f"/proc/{p}/ns/pid") != ns:
                continue
            st = open(f"/proc/{p}/status").read()
            nsp = next((l.split()[1:] for l in st.splitlines() if l.startswith("NSpid:")), [])
            exe = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")[0].decode(errors="replace")
            s = open(f"/proc/{p}/stat").read()
            f = s[s.rindex(")") + 2:].split()
        except (OSError, ValueError):
            continue
        if len(nsp) < 2 or f[0] in "ZX" or not exe:
            continue
        out[int(nsp[-1])] = (int(p), exe, BOOT + int(f[19]) / CLK, (int(f[11]) + int(f[12])) / CLK)
    return out


class Jetsam:
    def __init__(self, dev, prefix, k):
        self.k = k
        self.warnf = os.path.join(dev, "data/var/run/memory_warning_simulation")
        self.jdir = os.path.join(prefix, "private/var/run/x86sim-jetsam")
        self.sdir = os.path.join(prefix, "private/var/run/x86sim-suspended")
        self.input = os.path.join(dev, "data/simhid.sock")    # its atime moves with input (best effort)
        self.cpu, self.clean, self.bg, self.kills, self.killed_at = {}, {}, {}, {}, {}
        self.warned = 0.0
        self.apps = os.environ.get("ISIM_JETSAM_APPS", "1") != "0"
        self.warn = os.environ.get("ISIM_JETSAM_WARN", "1") != "0"
        self.start = time.time()

    def grace(self, exe, base):
        return min(self.k["MAX"], base * 2 ** self.kills.get(exe, 0))

    def idle(self, key, now, cpu):
        h = self.cpu.setdefault(key, [])
        h.append((now, cpu))
        while len(h) > 2 and h[1][0] <= now - CPU_WIN:
            h.pop(0)
        return h[0][0] <= now - CPU_WIN + POLL and cpu - h[0][1] < CPU_IDLE

    def sample(self, ps):
        now = time.time()
        for dpid, (lpid, exe, start, cpu) in ps.items():
            self.idle((dpid, start), now, cpu)

    def memory_warning(self, now):
        if self.warn and now - self.warned >= self.k["WARN_EVERY"]:
            self.warned = now
            try:
                os.utime(self.warnf, None)
                log("memory warning")
            except OSError:
                pass

    def sweep(self, ps, status=False):
        now = time.time()
        js, susp = marks(self.jdir, True), marks(self.sdir, False)
        for dpid, (lpid, exe, start, cpu) in ps.items():   # relaunched soon after a kill: double its grace
            k = self.killed_at.get(exe)
            if k and k < start < k + RELAUNCH:
                del self.killed_at[exe]
                self.kills[exe] = self.kills.get(exe, 0) + 1
                log(f"{name_of(exe)} came back {start - k:.0f} s after its kill; grace x{2 ** self.kills[exe]}")
        try:
            touched = now - os.stat(self.input).st_atime < self.k["INPUT"]
        except OSError:
            touched = False
        apps_bg = []
        fg_app = False
        kill = []
        for dpid, (lpid, exe, start, cpu) in ps.items():
            key = (dpid, start)
            idle = self.idle(key, now, cpu)
            sm = susp.get(dpid)
            sm = sm if sm and sm[0] >= start - 1 else None
            jm = js.get(dpid)
            jm = jm if jm and jm[0] >= start - 1 else None
            name = name_of(exe)
            if ".app/" in exe:
                if any(n in exe for n in NEVER):
                    continue
                if not sm:
                    self.bg.pop(key, None)
                    fg_app = fg_app or not any(u in exe for u in UISVC)
                    continue
                if key not in self.bg:
                    self.bg[key] = sm[0]
                    if not any(u in exe for u in UISVC) and not status:
                        self.memory_warning(now)
                apps_bg.append((self.bg[key], dpid, lpid, exe))
                continue
            if ".appex/" in exe:
                if sm and not any(n in exe for n in NEVER_EXT) and now - sm[0] > self.grace(exe, 10.0):
                    kill.append((lpid, dpid, exe, f"extension suspended {now - sm[0]:.0f} s"))
                continue
            if not jm or len(jm[1]) < 2 or name in RESIDENT:
                continue
            dirty = jm[1][1]
            if not dirty & 1 or not (dirty & 2 or name in DEMAND):
                continue
            if not idle or dirty & 4:
                self.clean.pop(key, None)
                continue
            since = max(jm[0], self.clean.setdefault(key, now))
            base = self.k["IDLE_HOT"] if (name in HOT and (touched or fg_app or now - self.start < self.k["IDLE_HOT"])) else self.k["IDLE"]
            g = self.grace(exe, base)
            if now - since > g:
                kill.append((lpid, dpid, exe, f"daemon clean and idle {now - since:.0f} s"))
            elif status:
                print(f"  daemon {name:40} {now - since:5.0f} s of {g:.0f}")
        if self.apps:
            apps_bg.sort(reverse=True)    # most recent first: it keeps LAST s
            for i, (t, dpid, lpid, exe) in enumerate(apps_bg):
                ui = any(u in exe for u in UISVC)
                base = self.k["UISVC"] if ui else (self.k["LAST"] if i == 0 else self.k["APP"])
                if now - t > self.grace(exe, base):
                    kill.append((lpid, dpid, exe, f"{'UI service' if ui else 'app'} suspended in the background {now - t:.0f} s"))
                elif status:
                    print(f"  app    {name_of(exe):40} {now - t:5.0f} s of {self.grace(exe, base):.0f}")
        if status:
            print(f"  foreground app: {fg_app}; {len(kill)} due")
            for _, dpid, exe, why in kill:
                print(f"  due: {name_of(exe)} (pid {dpid}, {why})")
            return
        for lpid, dpid, exe, why in kill:
            try:
                os.kill(lpid, signal.SIGKILL)
            except OSError:
                continue
            self.killed_at[exe] = now
            log(f"killed {name_of(exe)} (pid {dpid}, {why})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dev")
    ap.add_argument("--prefix", default=os.environ.get("DPREFIX") or os.path.join(os.environ.get("ISIM_WORK", os.path.expanduser("~/isim-native")), "dprefix"))
    ap.add_argument("--status", action="store_true", help="sample CPU for 12 s, print what is due; kill nothing")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    k = {n: float(os.environ.get("ISIM_JETSAM_" + n, d)) for n, d in KNOBS.items()}
    j = Jetsam(os.path.realpath(a.dev), a.prefix, k)
    ns = None
    while True:
        ns = ns or container_ns(a.prefix)
        if ns:
            ps = procs(ns)
            if not ps:
                ns = None    # the container went: find it again
            elif a.status:
                for _ in range(int((CPU_WIN + POLL) / POLL)):
                    j.sample(procs(ns))
                    time.sleep(POLL)
                j.sweep(procs(ns), status=True)
                return
            else:
                j.sweep(ps)
        elif a.status or a.once:
            print("no container for", a.prefix, file=sys.stderr)
            return 1
        if a.once:
            return
        time.sleep(POLL)


if __name__ == "__main__":
    sys.exit(main())

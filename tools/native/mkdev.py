#!/usr/bin/env python3
"""Device generator for native isim (a port of the launcher's mksimdevice.rs make()/prepare_data/runtime_job).

usage: mkdev.py [--runtime RUNTIMEROOT] [--repo ISIM_ROOT] <devdir> [tiny|min|slim|sb|sbp|dev|lean|job,job,...]
       mkdev.py --icons RENDER_ID <devdir>   (keep the icon store only if RENDER_ID drew it; build.sh boot)

Writes <devdir>/{LaunchDaemons,capabilities.plist,sim.env,boot.sh,direct.sh} and <devdir>/data/:
  - LaunchDaemons: the runtime's plists for the chosen jobs (per-job logs in data/var/log), plus isim's own jobs
    (iosurfaced, indigohid) when backboardd is in the set; LaunchAngels go to a directory inside the runtime's
    LaunchAngels (.isim-<hash>-<dev>), which launchd_sim needs inside the runtime root.
  - boot.sh, run inside Darling: simhost -> env <sim env> -> launchd_sim <bootstrap plist>; direct.sh is the same
    without simhost (for a debugger).
The guest pieces come from <repo>/host/<name>/arm64 (committed builds of build/mac-build-arm64-shims.sh) and
simhost from host/simhost/simhost-arm64. Every path handed to Darling is the host path under /Volumes/SystemRoot.

Environment: ISIM_RT (default runtime root), ISIM_METAL=all|<proc,...> (Metal through metalhostd -> mtlvk;
unset: software CoreAnimation), ISIM_MTLVK_SOCKET, ISIM_IOSURFACE=0 / ISIM_HID=0 / ISIM_INSERT=0 to leave those out,
ISIM_SIMENV_<NAME>=<value> to add or override a sim env entry, LOGIPC=1 for launchd_sim IPC logging,
ISIM_PARK=<substr,...> executables simshim parks before their initializers (default: none),
ISIM_MTLC_IDLE=<s> seconds an idle MTLCompilerService lives before it exits (simshim; unset: 30, 0: never).

Lean (docs/native/LEAN.md):
  jobset lean = dev without PosterBoard. SpringBoard shows the wallpaper from the poster's saved snapshot
    (RuntimeSnapshot-*-home, rendered by the MercuryPoster extension it hosts), so the home screen looks the same. A
    device with no snapshot for its screen size (a new device, not from a golden) gets PosterBoard for that one boot so
    it makes one (x86sim's wallpaper_once). syslogd starts on demand, and non-eager on-demand jobs lose their
    LaunchEvents (ISIM_LAUNCHEVENTS=lean, the lean set's default; ISIM_LAUNCHEVENTS_KEEP=job,... keeps them).
  ISIM_QUIET=1: no OS_ACTIVITY_DT_MODE (os_log stays in the firehose buffers instead of being formatted onto every
    job's stderr) and no launchd lifecycle/flat-file log; jobs in ISIM_LOGJOBS (default backboardd, whose "Dismissing
    boot logo" line build.sh home waits for) keep DT mode. ISIM_QUIET=2: also os_log off in every other process
    (OS_ACTIVITY_MODE=disable: no firehose writes, so logd and diagnosticd have nothing to drain).
  ISIM_MALLOC=K=V,...: malloc env for every daemon but SpringBoard and backboardd (e.g. MallocSpaceEfficient=1,
    MallocNanoZone=0, MallocMaxMagazines=1: knobs of the 27.3 runtime's libmalloc). A/B with measure before keeping.
  ISIM_SCALE=2: an 804x1748 @2x main screen instead of 1206x2622 @3x (0.44x the pixels in every CA backing store,
    the simfb ring and the poster snapshot). Experimental.
  ISIM_A11Y_LEAN=1: Reduce Motion + Reduce Transparency (no blur backdrops or zoom animations; changes the look).
"""
import argparse, glob, json, math, os, plistlib, shutil, hashlib

HOSTPFX = "/Volumes/SystemRoot"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RT = None      # RuntimeRoot (set in main)
HOST = None    # <repo>/host
SIMHOST = None

MIN = ["cfprefsd.xpc.daemon", "cfprefsd.xpc.daemon.system", "notifyd", "configd_sim", "runningboardd", "lsd",
       "containermanagerd", "containermanagerd.system", "mobilegestalt.xpc", "UserEventAgent-System", "securityd",
       "trustd", "syslogd", "mobile.installd", "systemstatusd", "distnoted.xpc.daemon", "tccd", "fontservicesd",
       "iconservices.iconservicesagent", "pluginkit.pkd", "cloudd", "diagnosticd", "nsurlsessiond",
       "appprotectiond", "logd", "logd_helper"]
TINY = ["cfprefsd.xpc.daemon", "cfprefsd.xpc.daemon.system", "notifyd", "syslogd", "logd", "logd_helper",
        "diagnosticd", "distnoted.xpc.daemon"]
UI_SLIM = ["backboardd", "SpringBoard", "TextInput.kbd", "FileCoordination", "InputUI", "assistantd", "campo",
           "corespeechd", "sleepd", "eligibilityd"]
SB = ["backboardd", "SpringBoard", "sleepd", "FileCoordination", "TextInput.kbd", "InputUI"]
# Keep Mach services available for apps and Today View. In lean, launchd starts them on request.
APP_ONDEMAND = ["assetsd", "WebBookmarks.webbookmarksd", "accountsd", "financed", "passd", "calaccessd", "contactsd",
                "healthd", "healthappd", "identityservicesd", "medialibraryd", "locationd", "geod", "Maps.mapssyncd",
                "FileProvider", "DesktopServicesHelper", "nanoregistryd", "navd",
                "chronod", "weatherd", "newsd", "biomed", "siriactionsd",
                "searchd", "corespotlightservice", "assistant_cdmd"]
# dev: sbp + app install (installcoordinationd, on demand) + app-backing on-demand daemons + isim openurl host job
DEV = SB + ["PosterBoard", "installcoordinationd"] + APP_ONDEMAND + ["com.x86sim.openurl"]
EAGER = ["SpringBoard", "backboardd", "runningboardd", "configd_sim", "syslogd", "UserEventAgent-System",
         "distnoted.xpc.daemon", "sleepd"]
EAGER = ["com.apple." + j for j in EAGER]
# lean: dev minus PosterBoard (added back for one boot when there is no wallpaper snapshot, see has_snapshot)
LEAN = [j for j in DEV if j != "PosterBoard"]
QUIET = os.environ.get("ISIM_QUIET", "") not in ("", "0")
LOGJOBS = [j if j.startswith("com.") else "com.apple." + j
           for j in os.environ.get("ISIM_LOGJOBS", "backboardd").split(",") if j]
MALLOC = dict(kv.split("=", 1) for kv in os.environ.get("ISIM_MALLOC", "").split(",") if "=" in kv)
SCALE = int(os.environ.get("ISIM_SCALE", "3"))


QUIET2 = os.environ.get("ISIM_QUIET", "") not in ("", "0", "1")


def dt_env(label):
    if QUIET and label not in LOGJOBS:
        return {}
    # ISIM_QUIET=2 turns os_log off everywhere (OS_ACTIVITY_MODE=disable in every process's environment); the
    # ISIM_LOGJOBS keep it, formatted onto their stderr
    return {"OS_ACTIVITY_DT_MODE": "1", "OS_ACTIVITY_MODE": "info"} if QUIET2 else {"OS_ACTIVITY_DT_MODE": "1"}


def bootstrap_env(sim, child):
    """launchd_sim's Bootstrap Child (set on every child, over its job's own environment) and ChildDefaults (only
    where the job sets none: an app's container HOME wins, as CoreSimulator). ISIM_QUIET=2's OS_ACTIVITY_MODE=disable
    is a default, so the ISIM_LOGJOBS' own OS_ACTIVITY_MODE=info (dt_env) wins and backboardd still writes the
    "Dismissing boot logo" line build.sh home waits for."""
    forced = {k: v for k, v in sim.items() if k not in ("HOME", "CFFIXED_USER_HOME", "TMPDIR", "OS_ACTIVITY_MODE")}
    defaults = dict(child)
    if QUIET2:
        defaults["OS_ACTIVITY_MODE"] = "disable"
    return forced, defaults


def has_snapshot(data, w, h):
    """A poster RuntimeSnapshot for the home screen at w x h pixels (x86sim boot/jobs.rs has_snapshot)."""
    import glob
    pat = os.path.join(glob.escape(data), "Library/Application Support/PRBPosterExtensionDataStore",
                       "*/Extensions/*/configurations/*/versions/*/RuntimeSnapshotMetadata-*-home.plist")
    for p in glob.glob(pat):
        try:
            with open(p, "rb") as f:
                md = plistlib.load(f)
            sc = float(md.get("PUIPosterSnapshotBundleInfoKeyScale", 1))
            v = [round(float(x) * sc) for x in str(md.get("PUIPosterSnapshotBundleInfoKeyAssetSize", "")).strip("{}").split(",")
                 if x.strip()]
        except (OSError, ValueError, plistlib.InvalidFileException):
            continue
        if v in ([w, h], [h, w]):
            return True
    return False


SETS = {"min": MIN, "tiny": TINY, "slim": MIN + UI_SLIM, "sb": MIN + SB, "sbp": MIN + SB + ["PosterBoard"], "dev": MIN + DEV,
        "lean": MIN + LEAN}


STABLE_MAP = []   # [(real dir, in-sim dir)] when ISIM_STABLE (set in main)


def dv(p):
    r = os.path.realpath(p)
    for real, sim in STABLE_MAP:
        if r == real or r.startswith(real + "/"):
            return HOSTPFX + sim + r[len(real):]
    return HOSTPFX + r


# Stable in-sim paths (docs/native/GOLDEN.md): the holder bind-mounts the device dir at /opt/isim/dev and the
# RuntimeRoot at /opt/isim/RuntimeRoot before each boot (darling-holder.sh --bind-dev), so every device sees the same paths
# and a reflink copy of a booted device's data/ is a valid new device with no path rewrites. ISIM_STABLE=0: real paths.
STABLE_DEV = "/opt/isim/dev"
# The name must contain "/RuntimeRoot/": Darling csops reports CS_PLATFORM_BINARY only for executables under such a
# path, and RunningBoard strips restricted entitlements (primitiveattribute, ...) of anything else, so SpringBoard
# cannot launch poster extensions and the wallpaper stays black.
# Must end in .simruntime/Contents/Resources/RuntimeRoot: dyld_sim strips the root only when it matches that shape,
# which CFBundle needs to find cache-only bundles (WebKit.framework in WebContent/Networking, accessibility bundles).
STABLE_RT = "/opt/isim/iOS.simruntime/Contents/Resources/RuntimeRoot"
# The icon store: iconservicesagent draws every app icon on the GPU once (RenderBox; its pipelines go to the
# __METAL_CACHE__ inside the store) and keeps the bitmaps in the lsd icons system group container. The store outlives
# boots, goldens and kits, so a store drawn by an older render stack keeps that stack's pixels on every later Home:
# Neo's agxtest device kept a Safari icon drawn as a plain blue circle by an older stack, and every later kit showed
# it in both modes. ICONS_STAMP names the render stack that drew the store (build.sh boot: a hash of the binaries it
# runs, plus the mode); a store drawn by another stack, or with no stamp, goes before the boot.
ICONS_STAMP = "var/isim/icons.render"
ICONS_GLOB = "Containers/Shared/SystemGroup/*/Library/Caches/com.apple.IconsCache"


def icons_fresh(data, rid):
    """Keep data/'s icon store only if the render stack rid drew it (ICONS_STAMP); otherwise drop every store and stamp
    rid, so the next boot draws every icon with that stack. The device must be stopped. Returns (kept, files dropped,
    the stack that drew the dropped store or None)."""
    stamp = os.path.join(data, ICONS_STAMP)
    try:
        with open(stamp) as f:
            old = f.read().strip() or None
    except OSError:
        old = None
    if old == rid:
        return True, 0, old
    n = 0
    for d in sorted(glob.glob(os.path.join(data, ICONS_GLOB))):
        n += sum(len(fs) for _, _, fs in os.walk(d))
        shutil.rmtree(d)
    os.makedirs(os.path.dirname(stamp), exist_ok=True)
    with open(stamp + ".isim-new", "w") as f:
        f.write(rid + "\n")
    os.replace(stamp + ".isim-new", stamp)
    return False, n, old


def icd_library(js):
    """The library a Vulkan ICD json names: as the loader resolves it, relative to the json when it has a slash."""
    with open(js) as f:
        p = json.load(f)["ICD"]["library_path"]
    return p if os.path.isabs(p) or "/" not in p else os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(js)), p))


GOLDEN_STRIP = ["var/log", "tmp", "var/run", "Library/Logs", "var/db/diagnostics", "var/db/uuidtext"]


def golden_key(jobs, rt):
    """What a golden data dir depends on: runtime build, device type, job set, Metal and park settings."""
    try:
        with open(os.path.join(rt, "System/Library/CoreServices/SystemVersion.plist"), "rb") as f:
            build = plistlib.load(f)["ProductBuildVersion"]
    except (OSError, KeyError, plistlib.InvalidFileException):
        build = "?"
    with open(os.path.join(REPO, "cli/lib/devicetype-iphone18,1.json"), "rb") as f:
        dt = hashlib.sha1(f.read()).hexdigest()
    metal = os.environ.get("ISIM_METAL", "")
    s = "|".join(["v2", build, dt, ",".join(sorted(jobs)), "" if metal == "0" else metal,
                  os.environ.get("ISIM_PARK", ""), os.environ.get("ISIM_STABLE", "1")])
    if SCALE != 3:   # the poster snapshot and every backing store are per screen size
        s += "|scale%d" % SCALE
    return build + "-" + hashlib.sha1(s.encode()).hexdigest()[:12]


def seed_from_golden(gold, data, udid):
    """data/ = a reflink copy of gold/data (0 bytes until written on btrfs), with the golden's UDID replaced by
    this device's in the files the golden recorded (same length, so sqlite pages and bplist offsets stay put)."""
    import subprocess
    with open(os.path.join(gold, "meta.json")) as f:
        meta = json.load(f)
    shutil.rmtree(data, ignore_errors=True)
    subprocess.run(["cp", "-a", "--reflink=auto", os.path.join(gold, "data"), data], check=True)
    subprocess.run(["chmod", "-R", "u+w", data], check=True)
    os.utime(data)   # SIMULATOR_BOOT_TIME
    old, new = meta["udid"].encode(), udid.encode()
    for rel in meta.get("udid_files", []) if old != new else []:
        p = os.path.join(data, rel)
        try:
            with open(p, "rb") as f:
                b = f.read()
        except OSError:
            continue
        if old in b:
            with open(p + ".isim-new", "wb") as f:
                f.write(b.replace(old, new))
            shutil.copystat(p, p + ".isim-new")
            os.replace(p + ".isim-new", p)
    return meta


def update_refresh(dev, hz):
    """Update only the display configuration of a stopped native device."""
    from pathlib import Path
    import shlex
    dev = Path(dev)
    caps = dev / "capabilities.plist"
    launch = dev / "data/var/run/launchd_bootstrap.plist"
    config = plistlib.loads(caps.read_bytes())
    boot = plistlib.loads(launch.read_bytes())
    config["capabilities"]["displays"][0]["refreshRate"] = round(float(hz)) or 60
    for key in ("Self", "Child"):
        boot["Bootstrap"][key]["SIMFB_HZ"] = hz
    # The generated env and launch scripts must match launchd's child environment.
    env = dev / "sim.env"
    lines = [s for s in env.read_text().splitlines() if not s.startswith("SIMFB_HZ=")]
    value = "SIMFB_HZ=" + hz
    changes = {caps: plistlib.dumps(config), launch: plistlib.dumps(boot)}
    for name in ("boot.sh", "direct.sh"):
        path = dev / name
        header, sep, args = path.read_text().rpartition("\nexec ")
        if not sep:
            raise ValueError(f"missing exec in {path}")
        cmd = [s for s in shlex.split(args) if not s.startswith("SIMFB_HZ=")]
        cmd.insert(cmd.index("/usr/bin/env") + 1, value)
        changes[path] = (header + sep + shlex.join(cmd) + "\n").encode()
    # Write sim.env last. An interrupted update will be retried at the next boot.
    changes[env] = ("\n".join(lines + [value]) + "\n").encode()
    for path, content in changes.items():
        if path.read_bytes() != content:
            tmp = path.with_name(path.name + ".isim-new")
            tmp.write_bytes(content)
            shutil.copymode(path, tmp)
            tmp.replace(path)


def main():
    global RT, HOST, SIMHOST
    ap = argparse.ArgumentParser(description="make a native isim device")
    ap.add_argument("--runtime", default=os.environ.get("ISIM_RT"), help="the runtime's RuntimeRoot (default $ISIM_RT)")
    ap.add_argument("--repo", default=REPO, help="isim checkout with host/ and cli/lib/ (default: this one)")
    ap.add_argument("--from-golden", metavar="GOLDEN", help="seed data/ from a golden dir (golden/<key>, made by "
                    "build.sh golden) instead of starting empty")
    ap.add_argument("--golden-key", action="store_true", help="print the golden key of the job set (given in place "
                    "of devdir) and the current settings, and exit")
    ap.add_argument("--refresh", action="store_true", help="apply ISIM_HZ to a stopped device")
    ap.add_argument("--icd-library", metavar="ICD_JSON", help="print the library a Vulkan ICD json names and exit")
    ap.add_argument("--icons", metavar="RENDER_ID", help="keep the stopped device's icon store only if the render stack "
                    "RENDER_ID drew it, else drop it so the next boot draws every icon (build.sh boot does this)")
    ap.add_argument("devdir", nargs="?")
    ap.add_argument("jobs", nargs="?", default="min")
    a = ap.parse_args()
    hz = os.environ.get("ISIM_HZ")
    if hz or a.refresh:
        try:
            rate = float(hz or "")
        except ValueError:
            ap.error("ISIM_HZ must be a number")
        if not math.isfinite(rate) or not (rate == 0 or 1 <= rate <= 1000):
            ap.error("ISIM_HZ must be 1–1000 Hz or 0 for immediate presentation")
        hz = str(int(rate)) if rate.is_integer() else str(rate)
    if a.refresh:
        update_refresh(a.devdir, hz)
        return
    if a.icd_library:
        print(icd_library(a.icd_library))
        return
    if not a.devdir:
        ap.error("the following arguments are required: devdir")
    if a.icons:
        kept, n, old = icons_fresh(os.path.join(a.devdir, "data"), a.icons)
        print("   icons: store drawn by %s, kept" % a.icons if kept else
              "   icons: store drawn by %s, not %s: dropped %d files; this boot draws every icon"
              % (old or "an unknown stack (no stamp)", a.icons, n))
        return
    if a.golden_key:
        js = SETS.get(a.devdir) or a.devdir.split(",")
        print(golden_key([j if j.startswith("com.") else "com.apple." + j for j in js], a.runtime))
        return
    if not a.runtime or not os.path.isdir(os.path.join(a.runtime, "System/Library/LaunchDaemons")):
        ap.error("--runtime (or ISIM_RT) must be an iOS simulator RuntimeRoot")
    RT, HOST = a.runtime, os.path.join(a.repo, "host")
    SIMHOST = HOSTPFX + os.path.realpath(os.path.join(HOST, "simhost/simhost-arm64"))
    dev = os.path.realpath(a.devdir)
    which = a.jobs
    jobs = SETS.get(which) or which.split(",")
    os.makedirs(dev, exist_ok=True)
    rtreal = os.path.realpath(RT)
    stable = os.environ.get("ISIM_STABLE", "1") != "0"
    rt = HOSTPFX + (STABLE_RT if stable else rtreal)
    udid = "5D1A0C0E-0000-4000-8000-" + hashlib.sha1(dev.encode()).hexdigest()[:12].upper()
    data = os.path.join(dev, "data")
    if stable:
        # in-sim paths of the device dir and the runtime; host tools keep using the real ones
        STABLE_MAP[:] = [(dev, STABLE_DEV), (rtreal, STABLE_RT)]
        with open(os.path.join(dev, ".isim-stable"), "w") as f:
            f.write("%s\n%s\n" % (dev, rtreal))   # build.sh boot: darling --bind-dev <dev> <rt>
    else:
        try:
            os.unlink(os.path.join(dev, ".isim-stable"))
        except FileNotFoundError:
            pass
    if a.from_golden:
        meta = seed_from_golden(a.from_golden, data, udid)
        print("seeded from golden", a.from_golden, "(made %s, home %s s)" % (meta.get("created"), meta.get("home_s")))
    keyjobs = [j if j.startswith("com.") else "com.apple." + j for j in jobs]
    W, H = 1206 * SCALE // 3, 2622 * SCALE // 3
    if which == "lean" and not has_snapshot(data, W, H):
        print("lean: no wallpaper snapshot for %dx%d yet: PosterBoard runs this boot to make one" % (W, H))
        jobs = jobs + ["PosterBoard"]
    jobs = [j if j.startswith("com.") else "com.apple." + j for j in jobs]
    eager = [j for j in EAGER if not (which == "lean" and j == "com.apple.syslogd")]
    lev = os.environ.get("ISIM_LAUNCHEVENTS", "lean" if which == "lean" else "")
    levkeep = [j if j.startswith("com.") else "com.apple." + j
               for j in os.environ.get("ISIM_LAUNCHEVENTS_KEEP", "").split(",") if j]
    home = dv(data)
    climb = "/.." * len(rt.strip("/").split("/"))

    for d in ["tmp", "var/run", "var/db", "var/log", "Library/Preferences", "Library/Logs",
              "Library/Application Support/Simulator", "Library/LaunchDaemons", "var/db/com.apple.dt.automationmode"]:
        os.makedirs(os.path.join(data, d), exist_ok=True)
    open(os.path.join(data, "var/run/memory_warning_simulation"), "a").close()
    gp = os.path.join(data, "Library/Preferences/.GlobalPreferences.plist")
    if not os.path.exists(gp):
        with open(gp, "wb") as f:
            plistlib.dump({"AppleLanguages": ["en-US"], "AppleLocale": "en_US"}, f, fmt=plistlib.FMT_BINARY)
    ap = os.path.join(data, "Library/Preferences/com.apple.assistant.backedup.plist")
    if not os.path.exists(ap):
        with open(ap, "wb") as f:
            plistlib.dump({"Session Language": "en-US"}, f, fmt=plistlib.FMT_BINARY)

    daemons = os.path.join(dev, "LaunchDaemons")
    # healthappd fatal-errors at startup if System/Library/Health/FeedItemPlugins was pruned away
    try:
        os.makedirs(os.path.join(RT, "System/Library/Health/FeedItemPlugins"), exist_ok=True)
    except OSError:
        pass
    shutil.rmtree(daemons, ignore_errors=True)
    os.makedirs(daemons)
    name = "%08x-%s" % (int(hashlib.sha1(dev.encode()).hexdigest()[:8], 16), os.path.basename(dev))
    angels = os.path.join(os.path.realpath(os.path.join(RT, "System/Library/LaunchAngels")), ".isim-" + name)
    shutil.rmtree(angels, ignore_errors=True)
    os.makedirs(angels)

    ours = [j for j in jobs if j.startswith("com.x86sim.")]
    jobs = [j for j in jobs if j not in ours]
    for job in jobs:
        src = None
        for d in ["System/Library/LaunchDaemons", "Developer/Library/LaunchDaemons"]:
            p = os.path.join(RT, d, job + ".plist")
            if os.path.exists(p):
                src, dst = p, daemons
                break
        if src is None:
            src, dst = os.path.join(RT, "System/Library/LaunchAngels", job + ".plist"), angels
        if not os.path.exists(src):
            print("skip (no plist):", job)
            continue
        with open(src, "rb") as f:
            p = plistlib.load(f)
        if p.get("LimitLoadToSessionType") == "System":
            del p["LimitLoadToSessionType"]
        if job not in eager and p.get("MachServices"):
            p.pop("RunAtLoad", None)
            ka = p.get("KeepAlive")
            if ka is True or (isinstance(ka, dict) and "SuccessfulExit" in ka):
                del p["KeepAlive"]
        log = home + "/var/log/" + job + ".log"
        p["StandardOutPath"] = log
        p["StandardErrorPath"] = log
        # ISIM_LAUNCHEVENTS=lean: an on-demand job (MachServices, not eager) starts at its first lookup instead of being
        # woken at boot by UserEventAgent's xpc activity / notifyd / distnoted matching (fontservicesd, UserFontManager,
        # cloudd, securityd, ...)
        if lev == "lean" and job not in eager and job not in levkeep and p.get("MachServices"):
            p.pop("LaunchEvents", None)
        env = p.setdefault("EnvironmentVariables", {})
        env.update(dt_env(job))
        if MALLOC and job not in ("com.apple.SpringBoard", "com.apple.backboardd"):
            for k, v in MALLOC.items():
                env.setdefault(k, v)
        with open(os.path.join(dst, job + ".plist"), "wb") as f:
            plistlib.dump(p, f)

    # second configd_sim without plugins standing in for the host configd
    if "com.apple.configd_sim" in jobs:
        with open(os.path.join(daemons, "com.isim.host-configd.plist"), "wb") as f:
            plistlib.dump({"Label": "com.isim.host-configd",
                           "ProgramArguments": ["/usr/libexec/configd_sim", "-b"],
                           "MachServices": {"com.apple.SystemConfiguration.configd": True},
                           "EnvironmentVariables": {"SCD_SERVER": "com.apple.SystemConfiguration.configd"},
                           "StandardOutPath": home + "/var/log/com.isim.host-configd.log",
                           "StandardErrorPath": home + "/var/log/com.isim.host-configd.log"}, f)

    def hostp(rel):   # host/<name>/<rest> -> HOST/<name>/arm64/<rest>, if present
        a, rest = rel.split("/", 1)
        p = os.path.join(HOST, a, "arm64", rest)
        return p if os.path.exists(p) else None

    def ourjob(label, prog, mach=(), env=None, keep=False, run=None):
        p = {"Label": label, "ProgramArguments": [climb + dv(prog)], "ThrottleInterval": 10,
             "RunAtLoad": (not mach) if run is None else run, "KeepAlive": keep,
             "EnvironmentVariables": dict(env or {}, **dt_env(label)),
             "StandardOutPath": home + "/var/log/" + label + ".log", "StandardErrorPath": home + "/var/log/" + label + ".log"}
        if mach:
            p["MachServices"] = {m: True for m in mach}
        with open(os.path.join(daemons, label + ".plist"), "wb") as f:
            plistlib.dump(p, f)

    ui = "com.apple.backboardd" in jobs
    iosurfaced = hostp("iosurfaced/iosurfaced") if ui and os.environ.get("ISIM_IOSURFACE", "1") != "0" else None
    if iosurfaced:
        ourjob("com.x86sim.iosurfaced", iosurfaced, ["com.apple.IOSurface.Remote"], keep=True)
    # Metal through metalhostd -> mtlvk (Linux Vulkan). ISIM_METAL=all: every process; a list of process names: those
    # (and iconservicesagent); unset/0: software CoreAnimation. mtlvk itself runs on Linux, outside Darling, listening
    # on <dev>/mtlvk.sock (ISIM_MTLVK_SOCKET overrides); metalhostd reaches it with Linux syscalls, so it is a host path.
    metal = os.environ.get("ISIM_METAL", "")
    mhd = hostp("metalhostd/metalhostd") if ui and metal not in ("", "0") else None
    if mhd:
        procs = [m for m in metal.split(",") if m and m != "all"]
        if "all" not in metal.split(",") and "iconservicesagent" not in procs:
            procs.append("iconservicesagent")
        names = ["com.apple.metal.simulator." + m for m in procs] + (["com.apple.metal.simulator"] if "all" in metal.split(",") else [])
        sock = os.environ.get("ISIM_MTLVK_SOCKET", os.path.join(dev, "mtlvk.sock"))
        ourjob("com.x86sim.metalhostd", mhd, names, env={"X86SIM_METAL_NAMES": ",".join(names), "X86SIM_MTLVK_SOCKET": sock},
               keep=True, run=True)
    hid = hostp("simhid/SimulatorHID.framework") if ui and os.environ.get("ISIM_HID", "1") != "0" else None
    if hid and hostp("indigohid/indigohid"):
        ourjob("com.x86sim.indigohid", hostp("indigohid/indigohid"), ["IndigoHIDRegistrationPort", "com.x86sim.indigohid.port"])
    else:
        hid = None
    # isim's openurl (host/openurl): app install/launch/openurl for the dev loop, through isim's own bridge code
    if "com.x86sim.openurl" in ours and hostp("openurl/openurl"):
        ourjob("com.x86sim.openurl", hostp("openurl/openurl"), env={"X86SIM_BRIDGE": "own"})
    for j in ours:
        if j != "com.x86sim.openurl":
            print("skip (unknown host job):", j)
    # audio settings / devices as Apple's simulator writes them; volume 0 and no host audio (X86SIM_AUDIO_SOCKET unset)
    uids = {"sim_input_device_uid": "__sim__hostUseSystemDefaultDeviceUID", "sim_output_device_uid": "BuiltInSpeakerDevice"}
    audio_devices = os.path.join(data, "var/run/com.apple.coresimulator.audio.plist")
    with open(audio_devices, "wb") as f:
        plistlib.dump(dict(uids, useHostDefaultInputDevice=True, useHostDefaultOutputDevice=True), f)
    audio_settings = os.path.join(data, "var/run/simulatoraudio/audiosettings.plist")
    os.makedirs(os.path.dirname(audio_settings), exist_ok=True)
    with open(audio_settings, "wb") as f:
        plistlib.dump(dict({"sim_ringer_state": 1, "sim_volume": 0}, **uids), f)
    os.makedirs(os.path.join(data, "Media"), exist_ok=True)
    # Keep the initial Home Screen simple. Today View still loads its widgets via chronod.
    sbd = os.path.join(data, "Library/SpringBoard")
    os.makedirs(sbd, exist_ok=True)
    if ui and not os.path.exists(os.path.join(sbd, "IconState.plist")):
        import uuid
        u = lambda: str(uuid.uuid4()).upper()
        with open(os.path.join(sbd, "IconState.plist"), "wb") as f:
            plistlib.dump({"buttonBar": ["com.apple.mobilesafari", "com.apple.MobileSMS"], "defaultDisplayName": "Folder",
                           "displayName": "Folder",
                           "iconLists": [["com.apple.mobilecal", "com.apple.mobileslideshow", "com.apple.Maps", "com.apple.news",
                                          "com.apple.Health", "com.apple.Passbook", "com.apple.SiriApp", "com.apple.Preferences"],
                                         ["com.apple.Fitness", "com.apple.Bridge", "com.apple.reminders", "com.apple.DocumentsApp",
                                          "com.apple.Preview",
                                          {"defaultDisplayName": "Utilities", "displayName": "Utilities", "listType": "folder",
                                           "iconLists": [["com.apple.shortcuts", "com.apple.Passwords"]],
                                           "listUniqueIdentifiers": [u()], "uniqueIdentifier": u()},
                                          "com.apple.MobileAddressBook"]],
                           "ignored": ["com.apple.TVRemoteApp"], "listUniqueIdentifiers": [u(), u()], "today": [],
                           "uniqueIdentifier": u()}, f)

    caps = json.load(open(os.path.join(a.repo, "cli/lib/devicetype-iphone18,1.json")))
    caps["capabilities"]["always-on-time"] = False
    if SCALE != 3:
        sd = caps["capabilities"]["ScreenDimensionsCapability"]
        sd.update({"main-screen-scale": SCALE, "main-screen-width": W, "main-screen-height": H})
        caps["capabilities"]["displays"][0].update({"scale": SCALE, "width": W, "height": H})
    if hz:
        caps["capabilities"]["displays"][0]["refreshRate"] = round(rate) or 60
    if os.environ.get("ISIM_A11Y_LEAN", "") not in ("", "0"):
        axp = os.path.join(data, "Library/Preferences/com.apple.Accessibility.plist")
        ax = {}
        if os.path.exists(axp):
            with open(axp, "rb") as f:
                ax = plistlib.load(f)
        ax.update({"ReduceMotionEnabled": True, "EnhancedBackgroundContrastEnabled": True})
        with open(axp, "wb") as f:
            plistlib.dump(ax, f, fmt=plistlib.FMT_BINARY)
    with open(os.path.join(dev, "capabilities.plist"), "wb") as f:
        plistlib.dump(caps, f)

    fw = rt + "/System/Library/Frameworks"
    child = {"CFFIXED_USER_HOME": home, "HOME": home, "TMPDIR": os.path.join(home, "tmp", ""),
             "DYLD_FALLBACK_FRAMEWORK_PATH": fw, "DYLD_FALLBACK_LIBRARY_PATH": rt + "/usr/lib"}
    insert = [dv(p) for p in [hostp("simshim/compat/libsimshim.dylib"), hostp("simaudio/libsimaudio.dylib")]
              if p and os.environ.get("ISIM_INSERT", "1") != "0"]
    child.update({"SIMULATOR_AUDIO_SETTINGS_PATH": dv(audio_settings), "SIMULATOR_AUDIO_DEVICES_PLIST_PATH": dv(audio_devices)})
    if insert:
        child["DYLD_INSERT_LIBRARIES"] = ":".join(insert)
    sim = dict(child)
    for k in ["DYLD_ROOT_PATH", "IPHONE_SIMULATOR_ROOT", "SIMULATOR_ROOT"]:
        sim[k] = rt
    sim["IPHONE_SHARED_RESOURCES_DIRECTORY"] = home
    sim["SIMULATOR_SHARED_RESOURCES_DIRECTORY"] = home
    sim["DYLD_SHARED_CACHE_DIR"] = rt + "/System/Library/Caches/com.apple.dyld/"
    sim["PATH"] = ":".join(rt + p for p in ["/usr/bin", "/bin", "/usr/sbin", "/sbin"])
    sim["SIMULATOR_ARCHS"] = "arm64"
    boot_time = int(os.stat(data).st_mtime)
    try:
        with open(os.path.join(RT, "System/Library/CoreServices/SystemVersion.plist"), "rb") as f:
            sv = plistlib.load(f)
        ver, build = sv["ProductVersion"], sv["ProductBuildVersion"]
    except (OSError, KeyError, plistlib.InvalidFileException):
        ver, build = "27.3", "24C64"
    sim.update({
        "SIMULATOR_UDID": udid, "SIMULATOR_DEVICE_NAME": "isim",
        "SIMULATOR_RUNTIME_VERSION": ver, "SIMULATOR_RUNTIME_BUILD_VERSION": build,
        "SIMULATOR_MODEL_IDENTIFIER": "iPhone18,1", "SIMULATOR_PRODUCT_CLASS": "V53",
        "SIMULATOR_MAINSCREEN_WIDTH": str(W), "SIMULATOR_MAINSCREEN_HEIGHT": str(H),
        "SIMULATOR_MAINSCREEN_SCALE": "%d.000000" % SCALE, "SIMULATOR_MAINSCREEN_PITCH": "460.000000",
        "SIMULATOR_LEGACY_ASSET_SUFFIX": "iphone", "SIMULATOR_CAPABILITIES": dv(os.path.join(dev, "capabilities.plist")),
        "SIMULATOR_HOST_HOME": home, "SIMULATOR_LOG_ROOT": home + "/Library/Logs",
        "SIMULATOR_MEMORY_WARNINGS": home + "/var/run/memory_warning_simulation",
        "SIMULATOR_BOOT_TIME": str(boot_time),
        "SIMULATOR_VERSION_INFO": "isim - Device: isim (%s) - Runtime: iOS %s (%s)" % (udid, ver, build),
        "XPC_SIMULATOR_LAUNCHD_NAME": "com.apple.CoreSimulator.SimDevice." + udid,
        "LS_ENABLE_BUNDLE_LOCALIZATION_CACHING": "1",
    })
    if not iosurfaced:
        sim["IOSURFACE_REMOTE_EMULATED"] = "1"
    fb = hostp("simfb/SimFramebuffer.framework/SimFramebuffer")
    if fb:
        sim["SIMULATOR_FRAMEBUFFER_FRAMEWORK"] = dv(fb)
        # Darling shadows /dev/shm with a private tmpfs inside the container; XDG_RUNTIME_DIR (/run/user/<uid>) is a
        # host tmpfs that shares the same mount inside and outside Darling, eliminating btrfs ring writeback.
        rdir = os.environ.get("XDG_RUNTIME_DIR") or ("/run/user/%d" % os.getuid())
        ring_shm = os.environ.get("ISIM_RING_SHM", "1") not in ("", "0") and os.path.isdir(rdir) and os.access(rdir, os.W_OK)
        ring_link = os.path.join(dev, "simfb.ring")
        if ring_shm:
            ring_host = os.path.join(rdir, "isim-%s.ring" % udid)
            sim["SIMFB_RING"] = HOSTPFX + ring_host
            if os.path.lexists(ring_link):
                os.unlink(ring_link)
            os.symlink(ring_host, ring_link)
        else:
            if os.path.islink(ring_link):
                os.unlink(ring_link)
            sim["SIMFB_RING"] = dv(dev) + "/simfb.ring"
        sim["SIMFB_DMABUF_SOCK"] = dv(dev) + "/simfb.dmabuf.sock"
        sim["SIMFB_OUT"] = (dv(dev) + "/framebuffer.bgra") if os.environ.get("ISIM_FB_FILE", "") not in ("", "0") else "none"
        if hz:
            sim["SIMFB_HZ"] = hz
    if hid:
        sim["SIMULATOR_HID_SYSTEM_MANAGER"] = dv(hid)
    # Park the wallpaper extension only after a usable snapshot exists.
    park = os.environ.get("ISIM_PARK", "")
    poster = os.environ.get("ISIM_POSTER", "")
    if ui and poster == "static" and has_snapshot(data, W, H):
        sim["SIMULATOR_ISIM_POSTER"] = "static"
        if "MercuryPosterExtension.appex" not in park:
            park = (park + ",MercuryPosterExtension.appex").lstrip(",")
    elif poster:
        sim["SIMULATOR_ISIM_POSTER"] = poster
    if ui and park:
        sim["SIMULATOR_ISIM_PARK"] = park
    # lean: simshim makes an MTLCompilerService (one per Metal client) exit after 30 s idle; ISIM_MTLC_IDLE=0: never
    if os.environ.get("ISIM_MTLC_IDLE"):
        sim["SIMULATOR_ISIM_MTLC_IDLE"] = os.environ["ISIM_MTLC_IDLE"]
    if QUIET2:
        sim["OS_ACTIVITY_MODE"] = "disable"
    for k, v in os.environ.items():
        if k.startswith("ISIM_SIMENV_"):
            sim[k[len("ISIM_SIMENV_"):]] = v
    childenv, childdef = bootstrap_env(sim, child)
    boot = {
        "AbortOnUnknownIPC": True, "CrashOnSIGTERMTimeout": False, "ExtensionWatchdog": 0,
        "LogServiceLifecycle": not QUIET, "LogToFlatFile": not QUIET, "RequireDomainBinding": True,
        "SIGTERMTimeout": 3, "UseGuardMalloc": False,
        "Bootstrap": {
            "BinaryOrderPreference": "arm64", "CheckedAllocationsPosixSpawnFlagsGlobal": False,
            "Child": childenv, "ChildDefaults": childdef, "Self": sim,
            "Paths": [dv(daemons), dv(angels)],
            "SimulatorRuntimeRoot": rt,
        },
    }
    if os.environ.get("LOGIPC"):
        boot["LogIPC"] = True
        boot["LogAllBootstrapErrors"] = True
    with open(os.path.join(data, "var/run/launchd_bootstrap.plist"), "wb") as f:
        plistlib.dump(boot, f)
    with open(os.path.join(dev, "sim.env"), "w") as f:
        for k, v in sim.items():
            f.write("%s=%s\n" % (k, v))
    with open(os.path.join(dev, "golden.key"), "w") as f:
        f.write(golden_key(keyjobs, RT) + "\n")
        f.write(udid + "\n")
    # boot script run inside Darling: simhost -> env -> launchd_sim
    q = lambda s: "'" + s.replace("'", "'\\''") + "'"
    args = " ".join(q("%s=%s" % kv) for kv in sim.items())
    with open(os.path.join(dev, "boot.sh"), "w") as f:
        f.write("#!/bin/sh\n# /var/mobile as x86sim's boot leaves it: Library writable, Media the device's\n"
                "mkdir -p /var/mobile/Library; [ -e /var/mobile/Media ] || ln -s %s /var/mobile/Media\n" % q(home + "/Media"))
        # time zone: ISIM_TZ, else <devdir>/timezone, else the host one (as a Mac simulator does; x86sim boot/mod.rs).
        # Darling's /usr/share/zoneinfo is the host's. Set in boot.sh, not data/, so goldens stay zone-free.
        tz = os.environ.get("ISIM_TZ", "")
        if not tz and os.path.isfile(os.path.join(dev, "timezone")):
            with open(os.path.join(dev, "timezone")) as tf:
                tz = tf.read().strip()
        if not tz:
            tz = os.path.realpath("/etc/localtime").partition("/zoneinfo/")[2]
        if tz and os.path.isfile(os.path.join("/usr/share/zoneinfo", tz)):
            f.write("ln -sf %s /private/etc/localtime\n" % q("/usr/share/zoneinfo/" + tz))
        f.write("exec %s /usr/bin/env %s %s %s\n" % (
            q(SIMHOST), args, q(rt + "/sbin/launchd_sim"), q(home + "/var/run/launchd_bootstrap.plist")))
    os.chmod(os.path.join(dev, "boot.sh"), 0o755)
    with open(os.path.join(dev, "direct.sh"), "w") as f:
        f.write("#!/bin/sh\n# boot.sh without simhost (launchd_sim straight from env), for a debugger\n")
        f.write("exec /usr/bin/env %s %s %s\n" % (args, q(rt + "/sbin/launchd_sim"), q(home + "/var/run/launchd_bootstrap.plist")))
    os.chmod(os.path.join(dev, "direct.sh"), 0o755)
    print("udid", udid)
    print("jobs", len(os.listdir(daemons)), "angels", len(os.listdir(angels)))
    print("angels dir", angels)


if __name__ == "__main__":
    main()

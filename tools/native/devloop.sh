#!/usr/bin/env bash
# isim native dev loop: build an iOS app for the simulator, install it on the running device, launch it, tap it and
# take screenshots, timing each step. Runs on the aarch64 host that runs the device (as the user, not inside Darling).
#
# usage: tools/native/devloop.sh [APP] [options]     build + (boot if needed) + install + launch + shot + tap + shot
#        tools/native/devloop.sh build [APP]         build only
#        tools/native/devloop.sh check               does the device's openurl job answer?
#        tools/native/devloop.sh watch [APP] [opts]  run once, then again on every save under APP (inotify, no polling:
#                                                    ~0% CPU idle): build -> install -> relaunch -> settled screenshot,
#                                                    one line per run (`[time] changed files` / `build .. -> ready S s ->
#                                                    <png>`), compile errors as file:line: error lines; saves within
#                                                    WATCH_QUIET s (default 0.15) are one change, saves during a run make
#                                                    one more run; no tap unless --tap; times from the save; Ctrl-C ends
#   APP            an xtool/SwiftPM app dir (default tools/native/apps/hello: "Tap me" at the screen center, "Count: N"
#                  above it) or an already built .app (no build step)
#   --no-build     use APP's last build (APP/xtool/*.app, or the copy fetched from ISIM_BUILD_HOST)
#   --no-boot      fail if the device is not up instead of booting it
#   --no-tap       no tap and no second screenshot
#   --tap X,Y      where to tap (normalized, origin top left; default 0.5,0.5)
#   --quiet MS     a screen is settled when its frame has not changed for MS ms (default 350; see Waits)
#   --settle S     extra seconds to wait after each settled screen before its screenshot (default 0)
#   --out DIR      where the PNGs go (default $ISIM_WORK/devloop)
#   --uninstall    uninstall the bundle id first (implies a full install)
#   --full         always the xtool build and the full install (no fast rebuild, no delta install)
#
# Build: `xtool dev build --triple arm64-apple-ios-simulator` with the toolchain of tools/native/toolchain.sh,
#   - here, when $ISIM_TC/env.sh exists (ISIM_TC default $ISIM_WORK/toolchain), or
#   - on ISIM_BUILD_HOST over ssh (for a host without a toolchain, e.g. Neo: ISIM_BUILD_HOST=pc). APP is rsynced to
#     ISIM_BUILD_DIR there (default isim-native/devloop/<app>, relative to its home; .build stays for incremental
#     builds), built with ISIM_BUILD_TC/env.sh (default $HOME/isim-native/toolchain there) and the .app is rsynced
#     back to $ISIM_WORK/devloop/build/<app>/.
#   Fast rebuild: SwiftBuild spends ~3 s planning (build description, driver dependency scan) for a 0.3 s compile.
#   When only .swift files changed since the last xtool build (same Package.swift / Package.resolved / xtool.yml, one
#   target with nothing but .swift files, no package dependencies), the executable is rebuilt with one swiftc
#   invocation (the SDK, Xcode resource dir, macro plugins, linker and entitlements xtool uses) and replaces the one
#   in APP/xtool/<name>.app: ~0.5 s (lld signs it ad hoc; _CodeSignature/CodeResources stays the xtool build's, which
#   the simulator's installd does not check). Anything else, or --full, takes the xtool build: a new or removed .swift
#   file (then a delta install: the bundle's files stay the same), any other file under Sources or a changed
#   Package.swift (a new resource bundle: the full install). Asset catalogs need actool, which the Linux xtool toolset
#   does not have (xtool fails: "actool ... is not an executable file").
# Install: the full path is openurl's install (below). When the bundle id is installed and the new .app has the same
#   files and the same Info.plist as the installed copy (a code-only change), the changed files are written into the
#   installed bundle instead (each through a temp file and a rename, so a running copy keeps its inode): as Xcode's
#   incremental install, minus installd. LaunchServices' record (from Info.plist) stays valid; the launch below
#   terminates the old process. A new or removed file or a changed Info.plist takes the full install (and a new app
#   icon needs --full: SpringBoard's icon cache is refreshed by installd's registration only).
# Waits: no fixed sleeps. A frame-ring watcher (want_ns kept bumped, a sparse checksum of each published frame)
#   records the screen from before the launch / tap; the screen is settled once it changed and then stayed the same
#   for --quiet ms (after a launch also: not a blank launch frame). Launch is one openurl round trip that terminates
#   the running copy (terminate:true) and answers at FrontBoard's open completion; the launched app is settled only once
#   the screen also changed after that answer, and after a full install (installd killed the app) the "before" screen is
#   taken once the kill animation is over. DEVLOOP_DEBUG=1 prints each wait's frame timeline (s from the request; b:
#   blank, =: the before screen).
# Animations: the ~1 s from the launch answer to the settled frame is SpringBoard's (the old copy's close, the zoom from
#   the icon, the app's fade in). There is no supported knob to shorten it on the shipped runtime: Reduce Motion (simctl
#   ui reduce_motion) swaps the zoom for a fade of the same length, and UIAnimationDragCoefficient is a UIKit internal
#   preference (_UIAnimationDragCoefficient reads it through _UIInternalPreferenceUsesDefault, which keeps the default
#   unless the OS variant has internal content), so `defaults write` of it is ignored in every domain (measured, 24C64).
# Device: $ISIM_DEVICE (default $ISIM_WORK/devices/iphone). When its openurl job does not answer, the device is booted
#   with tools/native/run.sh --keep: a warm boot (--no-device) when the device already has the dev jobs, otherwise
#   a new device of ISIM_JOBSET=dev (sbp + installcoordinationd + com.x86sim.openurl, from its golden when one exists).
#   run.sh shuts down whatever runs in the holder first.
#   An x86sim device (ISIM_DEVICE=<x86sim data>/var/device-a64-<name>, e.g. on pc's x86_64 reference) works too: its
#   stock job set has openurl, installcoordinationd and installd; it is booted with the x86sim CLI (ISIM_X86SIM,
#   default <data>/x86sim.AppImage; `start` + `wait home`, with X86SIM_DATA defaulting to <data> and X86SIM_CACHE
#   passed through) and its frame ring is the SIMFB_RING of its sim.env.
# Protocol (as x86sim's host CLI: core openurl.rs / apps.rs; host/openurl; docs/protocols/BRIDGE.md, SIMHID.md):
#   - requests: one line staged in a file of its own and renamed to <data>/tmp/x86sim-openurl under <queue>.lock once
#     the queue is empty; host/openurl (the in-device job com.x86sim.openurl, X86SIM_BRIDGE=own) takes it and answers
#     in <data>/var/log/x86sim-openurl.log
#   - install: "install <path relative to data>" -> IXAppInstallCoordinator (developerInstall) -> installcoordinationd
#     -> installd -> LaunchServices; answer "install <path> (<bundle id>): ok"
#   - launch: "req <id> {"cmd":"launch","bundle":..,"terminate":true}" -> FrontBoard; answer "result <id> {"ok":true,..}"
#   - tap: host/indigohid's line protocol on <data>/simhid.sock ("ping" -> "pong hid=1", "touch down|up x y")
#   - screenshot: tools/native/simfb2png.py on <device>/simfb.ring (x86sim: the SIMFB_RING of <device>/sim.env)
# Every run appends its times to $ISIM_WORK/devloop/times.tsv: the steps, how it built and installed (fast / xtool,
# delta / full), ready = start to the launched app's settled frame (edit -> running app) and shot = start to the
# screenshot after the tap (edit -> "Count: 1" for apps/hello).
# (Reconstructed from m3's /var/tmp/isim/work/devloop.sh; its `prep` step is gone: the dev job set has both jobs.)
set -euo pipefail
N=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$N/../.." && pwd)
W=${ISIM_WORK:-$HOME/isim-native}
export ISIM_WORK=$W
DEV=${ISIM_DEVICE:-$W/devices/iphone}
TC=${ISIM_TC:-$W/toolchain}
XDEV=	# an x86sim device: its name
if [ "$(basename "$(dirname "$DEV")")" = var ] && [ -f "$DEV/name" ] && [ -f "$DEV/sim.env" ]; then
	XDEV=$(cat "$DEV/name")
fi
ring() { # the device's frame ring
	local r=
	[ -z "$XDEV" ] || r=$(sed -n 's|^SIMFB_RING=\(/Volumes/SystemRoot\)\{0,1\}||p' "$DEV/sim.env")
	echo "${r:-$DEV/simfb.ring}"
}
TRIPLE=arm64-apple-ios-simulator

die() { echo "devloop: $*" >&2; exit 1; }
now() { date +%s.%N; }
since() { python3 -c "import sys;print('%.1f' % (float(sys.argv[2]) - float(sys.argv[1])))" "$1" "$(now)"; }

# ------------------------------------------------------------------ device protocol (python, shared)
proto() { # proto <cmd> <data> [args...]   (launch / tap watch the frame ring $DEVLOOP_RING, when set)
	python3 - "$@" <<'PY'
import fcntl, json, mmap, os, secrets, socket, struct, sys, threading, time, zlib
cmd, data = sys.argv[1], sys.argv[2]
q = os.path.join(data, "tmp/x86sim-openurl")
logp = os.path.join(data, "var/log/x86sim-openurl.log")

class Watch(threading.Thread):
    """Samples every frame simfb publishes (layout: simfb2png.py, docs/protocols/SIMFB.md): a checksum of every 4th
    row (every 13th byte) and whether the middle of the screen is blank. want_ns is kept a few seconds ahead, or simfb
    stops publishing."""
    def __init__(self, ring):
        super().__init__(daemon=True)
        fd = os.open(ring, os.O_RDWR)
        try:
            self.m = mmap.mmap(fd, os.fstat(fd).st_size)
        finally:
            os.close(fd)
        magic, _, _, self.slot_bytes, _, _, _ = struct.unpack_from("<7I", self.m, 0)
        if magic != 0x52424653:
            raise SystemExit("%s: not a simfb ring" % ring)
        self.frames, self.lock, self.done, self.seq = [], threading.Lock(), False, -1
        self.want()

    def want(self):
        struct.pack_into("<Q", self.m, 48, time.clock_gettime_ns(time.CLOCK_REALTIME) + 4_000_000_000)

    def sample(self):
        for _ in range(10):
            seq, latest = struct.unpack_from("<QI", self.m, 32)
            so = 64 + 32 * latest
            sseq, _, w, h, stride, _ = struct.unpack_from("<QQ4I", self.m, so)
            if not sseq:
                return seq, None, False
            off = 4096 + latest * self.slot_bytes
            rows = [self.m[off + y * stride: off + y * stride + w * 4: 13] for y in range(0, h, 4)]
            if struct.unpack_from("<Q", self.m, so)[0] == sseq:
                mid = b"".join(rows[len(rows) // 8: len(rows) * 7 // 8])
                return seq, zlib.crc32(b"".join(rows)), len(set(mid[::31])) <= 2
        return seq, None, False

    def run(self):
        bumped = time.time()
        while not self.done:
            if time.time() - bumped > 1:
                self.want(); bumped = time.time()
            seq = struct.unpack_from("<Q", self.m, 32)[0]
            if seq != self.seq:
                seq, crc, blank = self.sample()
                self.seq = seq
                if crc is not None:
                    with self.lock:
                        if not self.frames or self.frames[-1][1] != crc:
                            self.frames.append((time.time(), crc, blank))
            time.sleep(0.01)

    def baseline(self, quiet):
        """the screen now (a present simfb held while nobody wanted frames is published first); quiet: once it stopped
        changing for that long (up to 3 s), e.g. after installd killed the app"""
        self.start()
        t0 = time.time()
        while time.time() - t0 < 0.3 and (struct.unpack_from("<Q", self.m, 56)[0] or not self.frames):
            time.sleep(0.01)
        time.sleep(0.03)
        while quiet and time.time() - t0 < 3:
            with self.lock:
                if not self.frames or time.time() - self.frames[-1][0] >= quiet:
                    break
            time.sleep(0.01)
        with self.lock:
            return self.frames[-1][1] if self.frames else None

    def settle(self, base, since, quiet, timeout, content, after):
        """wait for the screen to change from base after since and then stay the same for quiet s (content: and not be
        blank; after: and have changed after that time too, e.g. the launch answer); returns when the final frame
        appeared (relative to since), or None on timeout"""
        end = since + timeout
        while time.time() < end:
            with self.lock:
                new = [f for f in self.frames if f[0] >= since]
                cur = self.frames[-1] if self.frames else None
            if cur and any(f[1] != base for f in new) and time.time() - cur[0] >= quiet and not (content and cur[2]) \
                    and cur[0] >= after:
                return max(cur[0], since) - since
            time.sleep(0.01)
        return None

def quiet():
    return float(os.environ.get("DEVLOOP_QUIET", "350")) / 1000

def watch(calm=False):
    ring = os.environ.get("DEVLOOP_RING")
    if not ring or not os.path.exists(ring):
        return None, None
    w = Watch(ring)
    return w, w.baseline(quiet() if calm else 0)

def settled(w, base, since, content, timeout, after=0):
    if w is None:
        return "-"
    r = w.settle(base, since, quiet(), timeout, content, after)
    w.done = True
    if os.environ.get("DEVLOOP_DEBUG"):
        with w.lock:
            sys.stderr.write("frames: %s\n" % " ".join("%+.2f%s%s" % (f[0] - since, "b" if f[2] else "", "=" if f[1] == base else "")
                                                  for f in w.frames))
    return "-" if r is None else "%.2f" % r

def put(line):
    staging = "%s.new.devloop.%d.%s" % (q, os.getpid(), secrets.token_hex(4))
    with open(staging, "w") as f:
        f.write(line + "\n")
    with open(q + ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for _ in range(100):                 # up to 10 s for an earlier request to be taken
            if not os.path.exists(q):
                break
            time.sleep(0.1)
        os.rename(staging, q)
    return line

def unqueue(line):                           # an unanswered request nobody took: don't leave it for the next boot
    try:
        if open(q).read() == line + "\n":
            os.unlink(q)
    except FileNotFoundError:
        pass

def wait(pos, match, timeout):
    end, buf = time.time() + timeout, b""
    while time.time() < end:
        try:
            with open(logp, "rb") as f:
                f.seek(0, 2)
                if f.tell() < pos:
                    pos = 0
                f.seek(pos)
                b = f.read()
        except FileNotFoundError:
            b = b""
        if b:
            pos += len(b)
            buf += b
            *lines, buf = buf.split(b"\n")
            for l in lines:
                r = match(l.decode("utf-8", "replace").rstrip("\r"))
                if r is not None:
                    return r
        time.sleep(0.05)
    return None

def end_of_log():
    try:
        return os.path.getsize(logp)
    except FileNotFoundError:
        return 0

def request(obj, timeout):
    rid = secrets.token_hex(6)
    pos = end_of_log()
    put("req %s %s" % (rid, json.dumps(obj)))
    key = "result %s " % rid
    r = wait(pos, lambda l: json.loads(l[len(key):]) if l.startswith(key) else None, timeout)
    if r is None:
        unqueue("req %s %s" % (rid, json.dumps(obj)))
    return r

if cmd == "ping":                            # any request answers; an unknown one at once
    r = request({"cmd": "devloop-ping"}, float(sys.argv[3]))
    if r is None:
        sys.exit("no answer from com.x86sim.openurl (see %s)" % logp)
    print("openurl answers")
elif cmd == "install":                       # path relative to data
    rel = sys.argv[3]
    pos = end_of_log()
    put("install " + rel)
    l = wait(pos, lambda l: l if l.startswith("install ") and rel in l else None, 150)
    if l is None:
        unqueue("install " + rel)
        sys.exit("install: no answer in 150 s (see %s)" % logp)
    print(l)
    if not l.endswith(": ok"):
        sys.exit(1)
elif cmd == "uninstall":
    bid = sys.argv[3]
    pos = end_of_log()
    put("uninstall " + bid)
    l = wait(pos, lambda l: l if l.startswith("uninstall %s:" % bid) else None, 60)
    print(l or "uninstall: no answer in 60 s")
elif cmd == "delta":                         # delta <.app> <bundle id>: exit 3 when it takes a full install
    import filecmp, glob, plistlib, shutil
    app, bid = sys.argv[3].rstrip("/"), sys.argv[4]
    def bundle_id(p):
        try:
            with open(os.path.join(p, "Info.plist"), "rb") as f:
                return plistlib.load(f).get("CFBundleIdentifier")
        except Exception:
            return None
    found = [p for p in glob.glob(os.path.join(data, "Containers/Bundle/Application/*", os.path.basename(app)))
             if bundle_id(p) == bid]
    if not found:
        print("delta: %s is not installed" % bid); sys.exit(3)
    inst = max(found, key=os.path.getmtime)
    def tree(root):
        out = {}
        for d, dirs, files in os.walk(root):
            for n in dirs + files:
                p = os.path.join(d, n)
                if os.path.islink(p) or not os.path.isdir(p):
                    out[os.path.relpath(p, root)] = p
        return out
    a, b = tree(app), tree(inst)
    if set(a) != set(b):
        print("delta: the file set changed"); sys.exit(3)
    def plist(p):
        with open(p, "rb") as f:
            return plistlib.load(f)
    if plist(a["Info.plist"]) != plist(b["Info.plist"]):   # parsed: xtool writes its keys in a different order each build
        print("delta: Info.plist changed"); sys.exit(3)
    changed = []
    for rel in sorted(a):
        s, d = a[rel], b[rel]
        if rel == "Info.plist":
            continue
        if os.path.islink(s) or os.path.islink(d):
            if not (os.path.islink(s) and os.path.islink(d) and os.readlink(s) == os.readlink(d)):
                print("delta: link %s changed" % rel); sys.exit(3)
        elif os.path.getsize(s) != os.path.getsize(d) or not filecmp.cmp(s, d, shallow=False):
            changed.append(rel)
    for rel in changed:                      # a new inode each: a running copy keeps the old file
        tmp = b[rel] + ".devloop-new"
        shutil.copy2(a[rel], tmp)
        os.replace(tmp, b[rel])
    print("delta %s: %d file(s) updated in %s (%s)" % (bid, len(changed), inst, ", ".join(changed) or "none"))
elif cmd == "launch":                        # launch <bid> [calm]: prints the answer, then "T <request s> <settled s>"
    w, base = watch(len(sys.argv) > 4)       # calm: the screen may still move (installd killed the app): wait it out
    t0 = time.time()
    r = request({"cmd": "launch", "bundle": sys.argv[3], "terminate": True}, 130)
    if r is None:
        sys.exit("launch: no answer in 130 s (see %s)" % logp)
    print(json.dumps(r))
    if not r.get("ok"):
        sys.exit(1)
    tr = time.time() - t0
    print("T %.2f %s" % (tr, settled(w, base, t0, True, 20, t0 + tr)))
elif cmd == "tap":                           # tap x y (normalized, origin top left); prints "T <sent s> <settled s>"
    x, y = sys.argv[3], sys.argv[4]
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(10)
    s.connect(os.path.join(data, "simhid.sock"))
    f = s.makefile("rw")
    a = ""
    for _ in range(50):                      # "pong hid=1" once SimulatorHID registered and the touch settle passed
        f.write("ping\n"); f.flush()
        a = f.readline().strip()
        if "hid=1" in a:
            break
        time.sleep(0.2)
    else:
        sys.exit("tap: simhid not ready (%s)" % a)
    w, base = watch()
    t0 = time.time()
    f.write("touch down %s %s\n" % (x, y)); f.flush()
    time.sleep(0.08)
    f.write("touch up %s %s\n" % (x, y)); f.flush()
    time.sleep(0.02)
    s.close()
    print("tap %s %s: sent" % (x, y))
    print("T %.2f %s" % (time.time() - t0, settled(w, base, t0, False, 10)))
PY
}

# ------------------------------------------------------------------ build
# The fast rebuild, run in the app dir with the toolchain's env.sh sourced (here or on the build host):
#   stamp: record what the last xtool build was planned from; build: rebuild the executable with one swiftc, exit 3 when
#   the app does not qualify (then the xtool build runs and records a new stamp).
FAST=$(cat <<'SH'
set -eu
st=xtool/.isim-fast
stamp() {
	{ cat Package.swift Package.resolved xtool.yml 2>/dev/null || true; echo "$HOME"
	  find Sources -type f -name '*.swift' | LC_ALL=C sort
	  find Sources -type f ! -name '*.swift' -print0 | LC_ALL=C sort -z | xargs -0r sha256sum; } | sha256sum | cut -d' ' -f1
}
no() { echo "fast: $*" >&2; exit 3; }
if [ "${1:-}" = stamp ]; then mkdir -p "$st" && stamp > "$st/stamp"; exit; fi
[ -f "$st/stamp" ] && [ "$(cat "$st/stamp")" = "$(stamp)" ] || no "not built by xtool since the package, a resource or the file set changed"
[ "$(find Sources -mindepth 1 -maxdepth 1 -type d | wc -l)" = 1 ] || no "not one target"
! grep -q '\.package(' Package.swift || no "package dependencies"
app=$(ls -td xtool/*.app 2>/dev/null | head -1)
[ -n "$app" ] || no "no xtool/*.app"
xc=$(ls -t xtool/.xtool-tmp/DerivedData/Intermediates.noindex/*.build/Debug-iphonesimulator/*-App.build/*.app-Simulated.xcent 2>/dev/null | head -1)
[ -n "$xc" ] && [ -f "$xc.der" ] || no "no entitlements of the last xtool build"
read -r exe minos <<<"$(python3 -c 'import plistlib,sys;p=plistlib.load(open(sys.argv[1],"rb"));print(p["CFBundleExecutable"],p.get("MinimumOSVersion","17.0"))' "$app/Info.plist")"
X=$HOME/.config/xtool/darwin.xtoolsdk TS=$HOME/.config/xtool/darwin.xtoolsdk/toolset
XC=$X/Xcode.app/Contents/Developer
sdk=$(ls -d "$XC"/Platforms/iPhoneSimulator.platform/Developer/SDKs/iPhoneSimulator[0-9]*.sdk | tail -1)
sdkv=${sdk##*/iPhoneSimulator}; sdkv=${sdkv%.sdk}
TCX=$XC/Toolchains/XcodeDefault.xctoolchain/usr/lib
rt=$(ls "$TCX"/clang/*/lib/darwin/libclang_rt.iossim.a | tail -1)
sv=$(sed -n '1s/.*swift-tools-version: *\([0-9]*\).*/\1/p' Package.swift)
[ "${sv:-5}" -ge 6 ] && sv=6 || sv=5
mode=-parse-as-library
[ -z "$(find Sources -name main.swift)" ] || mode=
mkdir -p "$st"
find Sources -type f -name '*.swift' -print0 > "$st/srcs"
xargs -0 swiftc -target "arm64-apple-ios$minos-simulator" -sdk "$sdk" -resource-dir "$TCX/swift" -swift-version $sv \
	-use-ld=lld -Xclang-linker "-B$TS/bin" -Xlinker -platform_version -Xlinker ios-simulator -Xlinker "$minos" -Xlinker "$sdkv" \
	-external-plugin-path "$TS/plugins#$TS/bin/OpenAppleMacrosServer" -module-name "$exe" $mode -Onone -DSWIFT_PACKAGE -DDEBUG \
	-module-cache-path "$st/mc" -j"$(nproc)" "$rt" -o "$st/$exe.new" \
	-Xlinker -rpath -Xlinker @executable_path/Frameworks -Xlinker -rpath -Xlinker @loader_path \
	-Xlinker -sectcreate -Xlinker __TEXT -Xlinker __entitlements -Xlinker "$xc" \
	-Xlinker -sectcreate -Xlinker __TEXT -Xlinker __ents_der -Xlinker "$xc.der" < "$st/srcs" 2> "$st/log" \
	|| { grep -E 'error' "$st/log" | head -20 >&2; echo "fast: swiftc failed ($PWD/$st/log)" >&2; exit 1; }
mv "$st/$exe.new" "$app/$exe"
echo "fast: $app/$exe" >&2
SH
)
# build <app dir>: prints the built .app's path on the last line of stdout, and "how" (fast / xtool) to $W/devloop/.how
build() {
	local src=$1 name app log how=xtool rc
	src=$(realpath "$src")
	name=$(basename "$src")
	[ -f "$src/Package.swift" ] || die "$src: no Package.swift (an xtool app dir)"
	log=$W/devloop/build-$name.log
	mkdir -p "$W/devloop"
	if [ -n "${ISIM_BUILD_HOST:-}" ]; then
		local bh=$ISIM_BUILD_HOST rdir=${ISIM_BUILD_DIR:-isim-native/devloop/$name} tc=${ISIM_BUILD_TC:-\$HOME/isim-native/toolchain}
		local out=$W/devloop/build/$name
		# one ssh connection for the whole loop (kept 10 min): the rsyncs and builds skip the ssh handshake
		local ssh=(ssh -o ControlMaster=auto -o "ControlPath=${XDG_RUNTIME_DIR:-/tmp}/devloop-ssh-%C" -o ControlPersist=600)
		rsync -a --delete -e "${ssh[*]}" --rsync-path="mkdir -p '$rdir' && rsync" --exclude .build --exclude xtool \
			"$src/" "$bh:$rdir/" >&2 || die "cannot reach build host $bh"
		rc=3
		# shellcheck disable=SC2029  # expanded on the build host on purpose
		[ $full = 1 ] || { rc=0; "${ssh[@]}" "$bh" "cd '$rdir' && . \"$tc/env.sh\" && bash -s build" <<<"$FAST" > "$log" 2>&1 || rc=$?; }
		[ $full = 0 ] && [ $rc = 0 ] && how=fast
		if [ $how = xtool ]; then
			[ $full = 1 ] || [ $rc = 3 ] || { cat "$log" >&2; die "fast build on $bh failed (log $log)"; }
			# shellcheck disable=SC2029
			"${ssh[@]}" "$bh" "cd '$rdir' && . \"$tc/env.sh\" && nice -n 19 xtool dev build --triple $TRIPLE && bash -s stamp" <<<"$FAST" >> "$log" 2>&1 \
				|| { tr '\r' '\n' < "$log" | grep -E 'error|failed' | tail -20 >&2; die "build on $bh failed (log $log)"; }
		fi
		mkdir -p "$out"
		rsync -a --delete -e "${ssh[*]}" --exclude .xtool-tmp --exclude .isim-fast "$bh:$rdir/xtool/" "$out/xtool/" >&2
		app=$(ls -td "$out"/xtool/*.app 2>/dev/null | head -1)
	else
		[ -f "$TC/env.sh" ] || die "no toolchain at $TC (tools/native/toolchain.sh), or build elsewhere with ISIM_BUILD_HOST=<host>"
		rc=3
		# shellcheck disable=SC1091
		[ $full = 1 ] || { rc=0; (cd "$src" && . "$TC/env.sh" && bash -s build) <<<"$FAST" > "$log" 2>&1 || rc=$?; }
		[ $full = 0 ] && [ $rc = 0 ] && how=fast
		if [ $how = xtool ]; then
			[ $full = 1 ] || [ $rc = 3 ] || { cat "$log" >&2; die "fast build failed (log $log)"; }
			# shellcheck disable=SC1091
			(cd "$src" && . "$TC/env.sh" && nice -n 19 xtool dev build --triple $TRIPLE && bash -s stamp <<<"$FAST") >> "$log" 2>&1 \
				|| { tr '\r' '\n' < "$log" | grep -E 'error|failed' | tail -20 >&2; die "build failed (log $log)"; }
		fi
		app=$(ls -td "$src"/xtool/*.app 2>/dev/null | head -1)
	fi
	[ -n "$app" ] && [ -f "$app/Info.plist" ] || die "the build left no .app (log $log)"
	echo $how > "$W/devloop/.how"
	echo "$app"
}
last_build() { # the .app of an earlier build of <app dir>
	local src name app
	src=$(realpath "$1")
	name=$(basename "$src")
	if [ -n "${ISIM_BUILD_HOST:-}" ]; then app=$(ls -td "$W/devloop/build/$name"/xtool/*.app 2>/dev/null | head -1)
	else app=$(ls -td "$src"/xtool/*.app 2>/dev/null | head -1); fi
	[ -n "$app" ] || die "no earlier build of $src (drop --no-build)"
	echo "$app"
}

# ------------------------------------------------------------------ watch
# Blocks in read(2) on an inotify fd (no polling: ~0% CPU while idle) and prints one line per batch of source changes:
# "<epoch of the batch's last event> <changed paths>", once WATCH_QUIET s passed without another event (debounce: an
# editor's save is several events, a formatter or a branch switch many). Watches APP minus build outputs and editor temp
# files; directories created later are watched too.
WATCHPY=$(cat <<'PY'
import ctypes, ctypes.util, os, select, signal, struct, sys, time
signal.signal(signal.SIGINT, signal.SIG_DFL)   # Ctrl-C: end quietly with the loop
root, quiet = os.path.realpath(sys.argv[1]), float(sys.argv[2])
libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
IN_MODIFY, IN_CLOSE_WRITE, IN_MOVED_FROM, IN_MOVED_TO, IN_CREATE, IN_DELETE = 0x2, 0x8, 0x40, 0x80, 0x100, 0x200
IN_DELETE_SELF, IN_MOVE_SELF, IN_IGNORED, IN_ISDIR, IN_Q_OVERFLOW = 0x400, 0x800, 0x8000, 0x40000000, 0x4000
MASK = IN_CLOSE_WRITE | IN_MOVED_FROM | IN_MOVED_TO | IN_CREATE | IN_DELETE | IN_DELETE_SELF | IN_MOVE_SELF
SKIP_DIRS = {"xtool", ".build", ".bsp", ".swiftpm", ".git", ".vscode", ".idea", "node_modules"}
fd = libc.inotify_init1(os.O_CLOEXEC)
if fd < 0:
    sys.exit("watch: inotify_init1: %s" % os.strerror(ctypes.get_errno()))
wds = {}
def skipped(name):
    return (name.startswith(".") or name.endswith(("~", ".swp", ".swx", ".tmp")) or name == "4913"
            or (name.startswith("#") and name.endswith("#")))
def add(d):
    for top, dirs, _ in os.walk(d):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith(".")]
        wd = libc.inotify_add_watch(fd, os.fsencode(top), MASK)
        if wd >= 0:
            wds[wd] = top
        elif top == root:
            sys.exit("watch: %s: %s" % (root, os.strerror(ctypes.get_errno())))
add(root)
print("ready %d" % len(wds), flush=True)
changed, last = {}, 0.0                       # path -> "w" written / "d" removed in this batch
while True:
    r, _, _ = select.select([fd], [], [], quiet if last else None)   # None: sleep until an event
    if not r:
        # a file written and removed again within the batch (an editor's or sed's temp file) is not listed
        shown = sorted(p if s == "w" else "-" + p for p, s in changed.items() if s)
        if shown:
            print("%.3f %s" % (last, " ".join(shown)), flush=True)
        changed, last = {}, 0.0
        continue
    buf = os.read(fd, 65536)
    i = 0
    while i < len(buf):
        wd, mask, _, n = struct.unpack_from("iIII", buf, i)
        name = buf[i + 16: i + 16 + n].rstrip(b"\0").decode("utf-8", "replace")
        i += 16 + n
        if mask & IN_Q_OVERFLOW:
            changed["(overflow)"] = "w"; last = time.time(); continue
        if mask & IN_IGNORED:
            wds.pop(wd, None); continue
        top = wds.get(wd)
        if top is None or (name and skipped(name)):
            continue
        p = os.path.join(top, name) if name else top
        if mask & IN_ISDIR:
            if name in SKIP_DIRS:
                continue
            if mask & (IN_CREATE | IN_MOVED_TO):
                add(p)                            # files already in it count as changed through the dir
        elif mask & IN_CREATE:
            continue                              # its IN_CLOSE_WRITE follows
        rel = os.path.relpath(p, root)
        if mask & (IN_DELETE | IN_MOVED_FROM | IN_DELETE_SELF | IN_MOVE_SELF):
            changed[rel] = None if changed.get(rel) == "w" else "d"
        else:
            changed[rel] = "w"
        last = time.time()
PY
)
# watch: rerun the dev loop ("$0 APP --no-boot? ..." with the given options) on each batch of changes; changes that
# land during a run make one more run when it ends (coalesced)
watch_loop() {
	local src=$1; shift
	src=$(realpath "$src")
	[ -f "$src/Package.swift" ] || die "watch: $src: no Package.swift (an xtool app dir)"
	local log=$W/devloop/watch.log fd line t0= files=
	mkdir -p "$W/devloop"
	coproc WATCH { exec python3 -c "$WATCHPY" "$src" "${WATCH_QUIET:-0.15}"; }
	fd=${WATCH[0]}
	# shellcheck disable=SC2064
	trap "kill $WATCH_PID 2>/dev/null; exit 130" INT TERM
	read -r line <&"$fd" || die "watch: the inotify watcher did not start"
	echo "==> watching $src (${line#ready } dirs; Ctrl-C to stop; log $log)"
	cycle() { # cycle <t0> <files> [options]: one run, a one-line result
		local rc=0 out t=$1
		printf '[%s] %s\n' "$(date +%T)" "${2:-initial run}"
		shift 2
		DEVLOOP_T0=$t "$N/$(basename "$0")" "$src" --no-tap "$@" > "$log" 2>&1 || rc=$?
		if [ $rc = 0 ]; then
			out=$(sed -n 's/^==> done in .*(\(build [^;]*\); ready \([^ ]*\) s.*/\1 -> ready \2 s/p' "$log")
			echo "    ${out:-done} -> $(sed -n 's/^==> screenshot //p' "$log" | tail -1)"
		else   # compile errors: their file:line: error lines, relative to APP; another build error: its last error
			# lines (the end of each: xtool's are long); anything else: the log's tail
			local errs
			errs=$(grep -E ':[0-9]+:([0-9]+:)? error:' "$log" | sed "s|$src/||" | awk '!s[$0]++' | head -20) || true
			if [ -n "$errs" ]; then
				sed 's/^/    /' <<<"$errs"
				echo "    build failed (log $log); watching"
			elif grep -qE 'swiftc failed|build( on [^ ]*)? failed' "$log"; then
				{ grep -E 'error|Error|failed' "$log" | grep -v '^devloop: ' | awk '!s[$0]++' | tail -4 |
					awk '{ if (length($0) > 200) $0 = "..." substr($0, length($0) - 196); print "    " $0 }'; } || true
				echo "    build failed (log $log); watching"
			else
				tail -5 "$log" | sed 's/^/    /' || true
				echo "    run failed (rc $rc, log $log); watching"
			fi
		fi
	}
	local opts=("$@")
	cycle "$(now)" "" "${opts[@]}"
	while read -r t0 files <&"$fd"; do
		# coalesce: batches that queued during the last run make one run, timed from the newest
		while read -r -t 0.01 line <&"$fd"; do t0=${line%% *}; files="$files ${line#* }"; done
		cycle "$t0" "$(tr ' ' '\n' <<<"$files" | awk 'NF && !s[$0]++' | paste -sd' ')" "${opts[@]}"
	done
	die "watch: the inotify watcher ended"
}

# ------------------------------------------------------------------ arguments
sub=run
case ${1:-} in build|check|watch) sub=$1; shift ;; esac
src=$N/apps/hello
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then src=$1; shift; fi
wargs=("$@")	# watch: passed on to each run
dobuild=1 doboot=1 tap=0.5,0.5 settle=0 quiet=350 out=$W/devloop/shots uninstall=0 full=0
while [ $# -gt 0 ]; do
	case $1 in
	--no-build) dobuild=0 ;;
	--no-boot) doboot=0 ;;
	--no-tap) tap= ;;
	--tap) tap=${2:?--tap X,Y}; shift ;;
	--quiet) quiet=${2:?--quiet MS}; shift ;;
	--settle) settle=${2:?--settle SECONDS}; shift ;;
	--out) out=${2:?--out DIR}; shift ;;
	--uninstall) uninstall=1 ;;
	--full) full=1 ;;
	*) die "unknown option $1 (see the top of $0)" ;;
	esac
	shift
done

if [ "$sub" = watch ]; then
	watch_loop "$src" "${wargs[@]}"
fi
if [ "$sub" = build ]; then
	t=$(now)
	app=$(build "$src" | tail -1)
	echo "==> built $app ($(cat "$W/devloop/.how"), $(since "$t") s)"
	exit
fi

data=$DEV/data
device_up() { [ -d "$data/tmp" ] && [ -e "$(ring)" ] && proto ping "$data" "${1:-3}" > /dev/null 2>&1; }
if [ "$sub" = check ]; then
	[ -d "$data/tmp" ] || die "$DEV: no device"
	proto ping "$data" 15
	exit
fi

# ------------------------------------------------------------------ run
T0=${DEVLOOP_T0:-$(now)}	# watch: the save that started this run
tb=- tboot=- how=-
mkdir -p "$W/devloop"
if [ "${src%.app}" != "$src" ] || [ "${src%.app/}" != "$src" ]; then
	app=$(realpath "$src")
elif [ $dobuild = 1 ]; then
	t=$(now)
	app=$(build "$src" | tail -1)
	tb=$(since "$t")
	how=$(cat "$W/devloop/.how")
	echo "==> built $(basename "$app") ($how${ISIM_BUILD_HOST:+ on $ISIM_BUILD_HOST}, $tb s)"
else
	app=$(last_build "$src")
fi
[ -f "$app/Info.plist" ] || die "$app: no Info.plist (not an .app)"
bid=$(python3 -c 'import plistlib,sys;print(plistlib.load(open(sys.argv[1],"rb"))["CFBundleIdentifier"])' "$app/Info.plist")

if ! device_up; then
	[ $doboot = 1 ] || die "$DEV is not up (or its openurl job does not answer); drop --no-boot to boot it"
	t=$(now)
	if [ -n "$XDEV" ]; then
		xroot=$(cd "$DEV/../.." && pwd)
		xsim=${ISIM_X86SIM:-$xroot/x86sim.AppImage}
		echo "==> device not up: x86sim start $XDEV ($xsim)"
		X86SIM_DATA=${X86SIM_DATA:-$xroot} "$xsim" start "$XDEV" > /dev/null &&
			X86SIM_DATA=${X86SIM_DATA:-$xroot} "$xsim" --phone "$XDEV" wait home 1200 > /dev/null || die "x86sim boot of $XDEV failed"
	elif ! [ -x "$X/host/openurl/arm64/openurl" ]; then
		die "no host/openurl/arm64/openurl: build.sh shims (build/mac-build-arm64-shims.sh openurl)"
	elif [ -f "$DEV/LaunchDaemons/com.x86sim.openurl.plist" ] && [ -f "$DEV/LaunchDaemons/com.apple.installcoordinationd.plist" ]; then
		echo "==> device not up: warm boot of $DEV (run.sh --keep --no-device)"
		ISIM_MEASURE_SECS=1 "$N/run.sh" --keep --no-device 0
	else
		echo "==> device not up: new dev device $DEV (ISIM_JOBSET=dev run.sh --keep)"
		ISIM_JOBSET=dev ISIM_MEASURE_SECS=1 "$N/run.sh" --keep 0
	fi
	for _ in $(seq 60); do device_up 2 && break; done
	device_up 5 || die "the device booted but com.x86sim.openurl does not answer (see $data/var/log/x86sim-openurl.log)"
	tboot=$(since "$t")
	echo "==> device up ($tboot s)"
fi
DEVLOOP_RING=$(ring) DEVLOOP_QUIET=$quiet
export DEVLOOP_RING DEVLOOP_QUIET

[ $uninstall = 0 ] || { full=1; proto uninstall "$data" "$bid"; }

mkdir -p "$out"
stamp=$(date +%Y%m%d-%H%M%S)
t=$(now)
inst=full rc=3
if [ $full = 0 ]; then
	rc=0
	msg=$(proto delta "$data" "$app" "$bid") || rc=$?
	[ $rc = 3 ] || [ $rc = 0 ] || die "delta install failed: $msg"
	[ $rc = 0 ] && inst=delta
	echo "==> $msg"
fi
if [ $inst = full ]; then
	# stage in the device's data dir (visible inside Darling; installd copies it again), a dir of its own per install
	rel=tmp/devloop-install/$stamp-$$/$(basename "$app")
	mkdir -p "$data/$(dirname "$rel")"
	cp -a --reflink=auto "$app" "$data/$rel"
	rc=0
	proto install "$data" "$rel" || rc=$?
	rm -rf "$data/tmp/devloop-install/$stamp-$$"
	rmdir "$data/tmp/devloop-install" 2>/dev/null || true
	[ $rc = 0 ] || die "install failed (see $data/var/log/x86sim-openurl.log, com.apple.installcoordinationd.log, com.apple.mobile.installd.log)"
fi
ti=$(since "$t")
echo "==> installed $bid ($inst, $ti s)"

# proto launch / tap print "T <answer s> <settled s>": the screen settled (see Waits) that long after the request
ready=-
t=$(now)
calm=() # a full install killed the running app: let its exit animation finish before taking the "before" screen
[ $inst = delta ] || calm=(calm)
r=$(proto launch "$data" "$bid" "${calm[@]}") || die "launch failed (see $data/var/log/x86sim-openurl.log)"
read -r _ tl ls <<<"$(grep '^T ' <<<"$r" | tail -1)"
[ "$ls" = - ] || ready=$(python3 -c "import sys;print('%.1f' % (float(sys.argv[1]) - float(sys.argv[2]) + float(sys.argv[3])))" "$t" "$T0" "$ls")
echo "==> launched $bid (answer $tl s, settled $ls s; edit -> running app $ready s)"

shot() { # shot <name>: prints T0 -> written
	local p=$out/$stamp-$1.png
	python3 "$N/simfb2png.py" "$(ring)" "$p" --wait 5 > /dev/null && echo "==> screenshot $p" >&2 \
		|| echo "==> screenshot $1 failed ($(ring))" >&2
	since "$T0"
}
[ "$settle" = 0 ] || sleep "$settle"
ts=$(shot launch)
tt=-
if [ -n "$tap" ]; then
	r=$(proto tap "$data" "${tap%,*}" "${tap#*,}")
	read -r _ _ tt <<<"$(grep '^T ' <<<"$r" | tail -1)"
	[ "$settle" = 0 ] || sleep "$settle"
	ts=$(shot tap)
fi
total=$(since "$T0")
echo "==> done in $total s (build $tb $how, boot $tboot, install $ti $inst, launch $tl+$ls, tap $tt; ready $ready s, last shot $ts s)"
tsv=$W/devloop/times.tsv
hdr='when\thost\tapp\tbuild\tboot\tinstall\tlaunch\ttap\ttotal\thow\tready\tshot'
if ! [ -s "$tsv" ]; then printf "$hdr\n" > "$tsv"
elif [ "$(head -1 "$tsv" | awk -F'\t' '{print NF}')" = 9 ]; then sed -i "1s/.*/$hdr/" "$tsv"; fi
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$stamp" "$(hostname)" "$bid" "$tb" "$tboot" "$ti" "$tl" "$tt" "$total" \
	"$how/$inst" "$ready" "$ts" >> "$tsv"

#!/usr/bin/env bash
# isim native dev loop: build an iOS app for the simulator, install it on the running device, launch it, tap it and
# take screenshots, timing each step. Runs on the aarch64 host that runs the device (as the user, not inside Darling).
#
# usage: tools/native/devloop.sh [APP] [options]     build + (boot if needed) + install + launch + shot + tap + shot
#        tools/native/devloop.sh build [APP]         build only
#        tools/native/devloop.sh check               does the device's openurl job answer?
#   APP            an xtool/SwiftPM app dir (default tools/native/apps/hello: "Tap me" at the screen center, "Count: N"
#                  above it) or an already built .app (no build step)
#   --no-build     use APP's last build (APP/xtool/*.app, or the copy fetched from ISIM_BUILD_HOST)
#   --no-boot      fail if the device is not up instead of booting it
#   --no-tap       no tap and no second screenshot
#   --tap X,Y      where to tap (normalized, origin top left; default 0.5,0.5)
#   --settle S     seconds to wait after launch / tap before each screenshot (default 2)
#   --out DIR      where the PNGs go (default $ISIM_WORK/devloop)
#   --uninstall    uninstall the bundle id first
#
# Build: `xtool dev build --triple arm64-apple-ios-simulator` with the toolchain of tools/native/toolchain.sh,
#   - here, when $ISIM_TC/env.sh exists (ISIM_TC default $ISIM_WORK/toolchain), or
#   - on ISIM_BUILD_HOST over ssh (for a host without a toolchain, e.g. Neo: ISIM_BUILD_HOST=pc). APP is rsynced to
#     ISIM_BUILD_DIR there (default isim-native/devloop/<app>, relative to its home; .build stays for incremental
#     builds), built with ISIM_BUILD_TC/env.sh (default $HOME/isim-native/toolchain there) and the .app is rsynced
#     back to $ISIM_WORK/devloop/build/<app>/.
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
# Every run appends its times to $ISIM_WORK/devloop/times.tsv.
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
proto() { # proto <cmd> <data> [args...]
	python3 - "$@" <<'PY'
import fcntl, json, os, secrets, socket, sys, time
cmd, data = sys.argv[1], sys.argv[2]
q = os.path.join(data, "tmp/x86sim-openurl")
logp = os.path.join(data, "var/log/x86sim-openurl.log")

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
elif cmd == "launch":
    r = request({"cmd": "launch", "bundle": sys.argv[3], "terminate": True}, 130)
    if r is None:
        sys.exit("launch: no answer in 130 s (see %s)" % logp)
    print(json.dumps(r))
    if not r.get("ok"):
        sys.exit(1)
elif cmd == "tap":                           # tap x y (normalized, origin top left)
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
    f.write("touch down %s %s\n" % (x, y)); f.flush()
    time.sleep(0.08)
    f.write("touch up %s %s\n" % (x, y)); f.flush()
    time.sleep(0.2)
    s.close()
    print("tap %s %s: sent" % (x, y))
PY
}

# ------------------------------------------------------------------ build
# build <app dir>: prints the built .app's path on the last line of stdout
build() {
	local src=$1 name app log
	src=$(realpath "$src")
	name=$(basename "$src")
	[ -f "$src/Package.swift" ] || die "$src: no Package.swift (an xtool app dir)"
	log=$W/devloop/build-$name.log
	mkdir -p "$W/devloop"
	if [ -n "${ISIM_BUILD_HOST:-}" ]; then
		local bh=$ISIM_BUILD_HOST rdir=${ISIM_BUILD_DIR:-isim-native/devloop/$name} tc=${ISIM_BUILD_TC:-\$HOME/isim-native/toolchain}
		local out=$W/devloop/build/$name
		ssh "$bh" "mkdir -p '$rdir'" || die "cannot reach build host $bh"
		rsync -a --delete --exclude .build --exclude xtool "$src/" "$bh:$rdir/" >&2
		# shellcheck disable=SC2029  # expanded on the build host on purpose
		ssh "$bh" "cd '$rdir' && . \"$tc/env.sh\" && nice -n 19 xtool dev build --triple $TRIPLE" > "$log" 2>&1 \
			|| { tr '\r' '\n' < "$log" | grep -E 'error|failed' | tail -20 >&2; die "build on $bh failed (log $log)"; }
		mkdir -p "$out"
		rsync -a --delete "$bh:$rdir/xtool/" "$out/xtool/" >&2
		app=$(ls -td "$out"/xtool/*.app 2>/dev/null | head -1)
	else
		[ -f "$TC/env.sh" ] || die "no toolchain at $TC (tools/native/toolchain.sh), or build elsewhere with ISIM_BUILD_HOST=<host>"
		# shellcheck disable=SC1091
		(cd "$src" && . "$TC/env.sh" && nice -n 19 xtool dev build --triple $TRIPLE) > "$log" 2>&1 \
			|| { tr '\r' '\n' < "$log" | grep -E 'error|failed' | tail -20 >&2; die "build failed (log $log)"; }
		app=$(ls -td "$src"/xtool/*.app 2>/dev/null | head -1)
	fi
	[ -n "$app" ] && [ -f "$app/Info.plist" ] || die "the build left no .app (log $log)"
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

# ------------------------------------------------------------------ arguments
sub=run
case ${1:-} in build|check) sub=$1; shift ;; esac
src=$N/apps/hello
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then src=$1; shift; fi
dobuild=1 doboot=1 tap=0.5,0.5 settle=2 out=$W/devloop/shots uninstall=0
while [ $# -gt 0 ]; do
	case $1 in
	--no-build) dobuild=0 ;;
	--no-boot) doboot=0 ;;
	--no-tap) tap= ;;
	--tap) tap=${2:?--tap X,Y}; shift ;;
	--settle) settle=${2:?--settle SECONDS}; shift ;;
	--out) out=${2:?--out DIR}; shift ;;
	--uninstall) uninstall=1 ;;
	*) die "unknown option $1 (see the top of $0)" ;;
	esac
	shift
done

if [ "$sub" = build ]; then
	t=$(now)
	app=$(build "$src")
	echo "==> built $app ($(since "$t") s)"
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
T0=$(now)
tb=- tboot=-
mkdir -p "$W/devloop"
if [ "${src%.app}" != "$src" ] || [ "${src%.app/}" != "$src" ]; then
	app=$(realpath "$src")
elif [ $dobuild = 1 ]; then
	t=$(now)
	app=$(build "$src" | tail -1)
	tb=$(since "$t")
	echo "==> built $(basename "$app") (${ISIM_BUILD_HOST:+on $ISIM_BUILD_HOST, }$tb s)"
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

[ $uninstall = 0 ] || proto uninstall "$data" "$bid"

# stage in the device's data dir (visible inside Darling; installd copies it again), a dir of its own per install
mkdir -p "$out"
stamp=$(date +%Y%m%d-%H%M%S)
rel=tmp/devloop-install/$stamp-$$/$(basename "$app")
mkdir -p "$data/$(dirname "$rel")"
cp -a --reflink=auto "$app" "$data/$rel"
t=$(now)
rc=0
proto install "$data" "$rel" || rc=$?
rm -rf "$data/tmp/devloop-install/$stamp-$$"
rmdir "$data/tmp/devloop-install" 2>/dev/null || true
[ $rc = 0 ] || die "install failed (see $data/var/log/x86sim-openurl.log, com.apple.installcoordinationd.log, com.apple.mobile.installd.log)"
ti=$(since "$t")
echo "==> installed $bid ($ti s)"

t=$(now)
proto launch "$data" "$bid" > /dev/null || die "launch failed (see $data/var/log/x86sim-openurl.log)"
tl=$(since "$t")
echo "==> launched $bid ($tl s)"

shot() { # shot <name>
	local p=$out/$stamp-$1.png
	python3 "$N/simfb2png.py" "$(ring)" "$p" --wait 5 > /dev/null && echo "==> screenshot $p" \
		|| echo "==> screenshot $1 failed ($(ring))" >&2
}
sleep "$settle"
shot launch
tt=-
if [ -n "$tap" ]; then
	t=$(now)
	proto tap "$data" "${tap%,*}" "${tap#*,}" > /dev/null
	tt=$(since "$t")
	sleep "$settle"
	shot tap
fi
total=$(since "$T0")
echo "==> done in $total s (build $tb, boot $tboot, install $ti, launch $tl, tap $tt, settle ${settle}s per shot)"
[ -f "$W/devloop/times.tsv" ] || printf 'when\thost\tapp\tbuild\tboot\tinstall\tlaunch\ttap\ttotal\n' > "$W/devloop/times.tsv"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$stamp" "$(hostname)" "$bid" "$tb" "$tboot" "$ti" "$tl" "$tt" "$total" >> "$W/devloop/times.tsv"

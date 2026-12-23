#!/bin/bash
# Tests tools/native/isim on any Linux host, without Darling or a runtime: a stand-in Darling install in a temporary
# ISIM_WORK (bin/darling runs view/fakesim.py as the device, with its openurl queue, beside a process that looks like
# the darlingserver of its prefix and marks the device's mount namespace), so the real build.sh, darling-holder.sh and
# openurl.py paths run:
# boot, status, shot, install (an .app; also apps/hello, built, when there is a toolchain), launch, dev check,
# pbcopy / pbpaste, suspend / resume (when the systemd user manager runs), stop, and the times of the no-op commands
# (the target is 50 ms).
#
# usage: tools/native/test-isim.sh [RUNS]     RUNS: samples per timed command (default 20)
set -euo pipefail
N=$(cd "$(dirname "$0")" && pwd)
RUNS=${1:-20}
# the app toolchain (tools/native/toolchain.sh) of the real work dir, for the app-dir install below
export ISIM_TC=${ISIM_TC:-${ISIM_WORK:-$HOME/isim-native}/toolchain}
T=$(mktemp -d "${TMPDIR:-/tmp}/isim-test.XXXXXX")
W=$T/work
DEVN=isimtest$$
export ISIM_WORK=$W ISIM_ANY_ARCH=1 ISIM_DEVICE=$W/devices/$DEVN
export DPREFIX=$W/dprefix
# no session display: build.sh takes the panel's refresh rate only where it is asked to below
unset ISIM_SCOPE ISIM_HZ WAYLAND_DISPLAY DISPLAY
# no login prewarm unit from the boots below (tested on its own, against a stand-in systemctl)
export ISIM_AT_LOGIN=0
I=$N/isim
fails=0
cleanup() {
	"$I" stop > /dev/null 2>&1 || true
	systemctl --user stop "isim-$DEVN.slice" 2> /dev/null || true
	local p
	p=$(cat "$W/run/userns.pid" 2> /dev/null) && [ -n "$p" ] && [ -e "/proc/$p/root/opt/isim/darling/bin/darling" ] && kill "$p" || true
	rm -rf "$T"
}
trap cleanup EXIT
ms() { local d=$(( ${2//[.,]/} - ${1//[.,]/} )); echo "$((d / 1000)).$((d % 1000 / 100))"; } # $EPOCHREALTIME a -> b, in ms
check() { # check NAME CMD...: runs CMD, prints ok/FAIL with its time
	local n=$1 t0 t1 rc=0 out
	shift
	t0=$EPOCHREALTIME
	out=$("$@" 2>&1) || rc=$?
	t1=$EPOCHREALTIME
	if [ $rc = 0 ]; then printf 'ok    %-28s %6s ms\n' "$n" "$(ms "$t0" "$t1")"
	else printf 'FAIL  %-28s rc %s\n%s\n' "$n" "$rc" "$out"; fails=$((fails + 1)); fi
	LAST=$out
}
expect() { # expect NAME PATTERN: the last check's output matches PATTERN
	case $LAST in *$2*) printf 'ok    %s\n' "$1" ;; *) printf 'FAIL  %s: no "%s" in\n%s\n' "$1" "$2" "$LAST"; fails=$((fails + 1)) ;; esac
}
timeit() { # timeit NAME CMD...: median of RUNS runs
	local n=$1 i t0 t1 ts=()
	shift
	for i in $(seq "$RUNS"); do
		t0=$EPOCHREALTIME
		"$@" > /dev/null 2>&1 || true
		t1=$EPOCHREALTIME
		ts+=("$(ms "$t0" "$t1")")
	done
	local med
	med=$(printf '%s\n' "${ts[@]}" | sort -n | sed -n "$(((RUNS + 1) / 2))p")
	local v=ok
	[ "${med%.*}" -lt 50 ] || v=SLOW
	printf '%-5s %-28s median %5s ms (%s runs)\n' "$v" "$n" "$med" "$RUNS"
}

# the stand-in Darling: /opt is $W/dinst/opt in the holder's namespace
D=$W/dinst/opt/isim/darling/bin
mkdir -p "$D" "$ISIM_DEVICE/data" "$ISIM_DEVICE/LaunchDaemons"
# darlingserver has its name and its prefix as its first argument: python, which runs that directory's __main__.py
ln -s "$(python3 -I -c "import sys; print(sys.executable)")" "$D/darlingserver"
mkdir -p "$DPREFIX"
echo "import time; time.sleep(2**31 - 1)" > "$DPREFIX/__main__.py"
cat > "$D/darling" << EOF
#!/bin/bash
# stand-in for Darling's launcher (tools/native/test-isim.sh)
case \$1 in
shell)
	dev=\${2#/Volumes/SystemRoot}; dev=\${dev%/boot.sh}
	exec unshare -m bash -c '(exec -a darlingserver /opt/isim/darling/bin/darlingserver "$DPREFIX") & echo \$! > "\$1/.fake-ds"
		python3 "\$2" "\$1" --openurl --home-log --size 390x844 2> "\$1/fakesim.err" & echo \$! > "\$1/.fake-sim"
		wait' sh "\$dev" "$N/view/fakesim.py" ;;
shutdown)
	for f in "$W"/devices/*/.fake-ds "$W"/devices/*/.fake-sim; do [ ! -f "\$f" ] || { kill "\$(cat "\$f")" 2>/dev/null || true; rm -f "\$f"; }; done ;;
*) echo "stand-in darling: \$*" >&2; exit 2 ;;
esac
EOF
chmod +x "$D/darling"
echo "#!/bin/sh" > "$ISIM_DEVICE/boot.sh"
echo "exec /usr/bin/env 'HOME=/fake path' /fake/launchd_sim" >> "$ISIM_DEVICE/boot.sh"
cp "$ISIM_DEVICE/boot.sh" "$ISIM_DEVICE/direct.sh"
mkdir -p "$ISIM_DEVICE/data/var/run"
python3 -I - "$ISIM_DEVICE" <<'PY'
import pathlib, plistlib, sys
dev = pathlib.Path(sys.argv[1])
(dev / "capabilities.plist").write_bytes(plistlib.dumps({"capabilities": {"displays": [{"refreshRate": 60}]}}))
(dev / "data/var/run/launchd_bootstrap.plist").write_bytes(plistlib.dumps({"Bootstrap": {"Self": {}, "Child": {}}}))
PY
echo "SIMULATOR_ROOT=/Volumes/SystemRoot/fake runtime" > "$ISIM_DEVICE/sim.env"
fw=System/Library/Frameworks/CoreSpotlight.framework
mkdir -p "$DPREFIX/${fw%/*}"
ln -s /old/runtime/"$fw" "$DPREFIX/$fw"
touch "$ISIM_DEVICE/LaunchDaemons/com.x86sim.openurl.plist"
mkdir -p "$T/Hello.app"
python3 -I -c 'import plistlib,sys; plistlib.dump({"CFBundleIdentifier": "org.aurorasilicon.isim.test", "CFBundleExecutable": "Hello"}, open(sys.argv[1], "wb"))' "$T/Hello.app/Info.plist"
# the holder in its own scope when the user manager runs, as isim boots do (systemd-run --scope expands $VARIABLES)
hs=0
[ ! -S "${XDG_RUNTIME_DIR:-/run/user/$UID}/systemd/private" ] || hs=1
ISIM_SCOPE=$hs "$N/build.sh" holder > /dev/null
read -r hp < "$W/run/userns.pid"
case $hp in '' | *[!0-9]*) echo "FAIL  holder pid file: '$hp' ($(cat "$W/run/userns.log"))"; exit 1 ;; esac
ls -l /proc/"$hp"/fd | grep -q userns.lock && { echo "FAIL  the holder keeps userns.lock open"; exit 1; }
echo "ok    holder $hp (scope $hs), lock closed"

echo "== isim against a stand-in device ($ISIM_DEVICE)"
timeit "help" "$I" help
timeit "status (no device running)" "$I" status
check "status: down" "$I" status
expect "status says down" "$DEVN: down"
ISIM_HZ=120 check "boot" "$I" boot
check "120 Hz on an existing device" python3 -I - "$ISIM_DEVICE" <<'PY'
import pathlib, plistlib, shlex, sys
dev = pathlib.Path(sys.argv[1])
boot = plistlib.loads((dev / "data/var/run/launchd_bootstrap.plist").read_bytes())["Bootstrap"]
assert boot["Self"]["SIMFB_HZ"] == boot["Child"]["SIMFB_HZ"] == "120"
assert plistlib.loads((dev / "capabilities.plist").read_bytes())["capabilities"]["displays"][0]["refreshRate"] == 120
for script in ("boot.sh", "direct.sh"):
    assert shlex.split((dev / script).read_text().splitlines()[-1])[2:] == ["SIMFB_HZ=120", "HOME=/fake path", "/fake/launchd_sim"]
PY
check "Spotlight uses this runtime" test "$(readlink "$DPREFIX/$fw")" = "/Volumes/SystemRoot/fake runtime/$fw"
check "status: up" "$I" status
expect "status says up" "$DEVN: up"
expect "status counts the container" "container: 3 processes"
# the native compiler's container runs the same program with a prefix of its own
mkdir "$T/metal-prefix" && cp "$DPREFIX/__main__.py" "$T/metal-prefix/"
(exec -a darlingserver "$D/darlingserver" "$T/metal-prefix") & cp=$!
bash -c '. "$1/cores.sh"; is_server "$2" "$3" && ! is_server "$4" "$3" && ! is_server 0 "$3"' sh "$N" "$(cat "$ISIM_DEVICE/.fake-ds")" "$DPREFIX" "$cp" &&
	echo "ok    the compiler's container is not taken for the phone's" || { echo "FAIL  the compiler's container is taken for the phone's"; fails=$((fails + 1)); }
kill "$cp"
timeit "boot (already up)" "$I" boot
timeit "status (up)" "$I" status
check "shot" "$I" shot "$T/shot.png"
[ -s "$T/shot.png" ] && echo "ok    shot wrote $(wc -c < "$T/shot.png") bytes" || { echo "FAIL  no shot"; fails=$((fails + 1)); }
check "install Hello.app" "$I" install "$T/Hello.app"
expect "installed" "(org.aurorasilicon.isim.test): ok"
check "launch" "$I" launch org.aurorasilicon.isim.test
expect "launched" '"ok": true'
if [ -f "$ISIM_TC/env.sh" ]; then
	check "install apps/hello (builds)" "$I" install "$N/apps/hello"
	expect "hello installed" "(org.aurorasilicon.isim.hello): ok"
	check "launch apps/hello" "$I" launch "$N/apps/hello"
	expect "hello launched" '"bundle": "org.aurorasilicon.isim.hello"'
else
	echo "skip  install of an app dir (no toolchain at $ISIM_TC)"
fi
check "dev check" "$I" dev check
expect "devloop.sh check answers" "openurl answers"
check "pbcopy" "$I" pbcopy "from the host $$"
check "pbpaste" "$I" pbpaste
expect "pasteboard round trip" "from the host $$"
if [ -S "${XDG_RUNTIME_DIR:-/run/user/$UID}/systemd/private" ]; then
	check "suspend" "$I" suspend
	check "status: suspended" "$I" status
	expect "status says suspended" "$DEVN: suspended"
	check "resume" "$I" resume
	check "status: up again" "$I" status
	expect "status says up again" "$DEVN: up"
	# darlingserver in a scope of its own with a higher CPU weight (build.sh ds_scope: the nice -10 a rootless holder
	# cannot set), frozen with the slice when the device parks
	read -r dsp < "$ISIM_DEVICE/.fake-ds"
	dcg=$(systemctl --user show -p ControlGroup --value "isim-ds-$dsp.scope")   # empty: no such scope (it ends with its process)
	case $dcg in
	*/isim-ds-"$dsp".scope) echo "ok    darlingserver $dsp in its own scope, cpu.weight $(cat "/sys/fs/cgroup$dcg/cpu.weight")" ;;
	*) echo "FAIL  darlingserver $dsp has no scope of its own"; fails=$((fails + 1)) ;;
	esac
	check "stop parks" "$I" stop
	expect "stop says parked" "parked at Home"
	grep -q "^frozen 1" "/sys/fs/cgroup$dcg/cgroup.events" && echo "ok    darlingserver's scope is frozen with the slice" || { echo "FAIL  darlingserver's scope is not frozen"; fails=$((fails + 1)); }
	check "status: parked" "$I" status
	expect "status says suspended" "$DEVN: suspended"
	check "shot of the parked device" "$I" shot "$T/shot2.png"
	check "status: parked after the shot" "$I" status
	expect "status says parked after the shot" "$DEVN: suspended"
	check "boot thaws" "$I" boot
	expect "boot thawed" "thawed at Home"
	check "status: up after the thaw" "$I" status
	expect "status says up after the thaw" "$DEVN: up"
	check "prewarm parks" env ISIM_PREWARM_SETTLE=0 "$I" prewarm
	expect "prewarm parked it" "parked at Home"
	expect "prewarm parked it once it was quiet" "prewarm: quiet after"
	check "recent apps" cat "$ISIM_DEVICE/.isim-recent-apps"
	expect "launch recorded the recent app" "org.aurorasilicon.isim"
	n0=$(grep -c "\"bundle\"" "$ISIM_DEVICE/data/var/log/x86sim-openurl.log" || true)
	check "boot thaws for the next prewarm" "$I" boot
	check "prewarm launches the recent apps" env ISIM_PREWARM_SETTLE=0 "$I" prewarm
	n1=$(grep -c "\"bundle\"" "$ISIM_DEVICE/data/var/log/x86sim-openurl.log" || true)
	[ "$n1" -gt "$n0" ] && echo "ok    prewarm launched $((n1 - n0)) recent app(s)" || { echo "FAIL  prewarm launched no recent app"; fails=$((fails + 1)); }
	check "boot thaws again" "$I" boot
	printf '#!/bin/sh\nexit 0\n' > "$T/isim-view" && chmod +x "$T/isim-view"
	check "view: closing the window parks" env ISIM_VIEW_BIN="$T/isim-view" WAYLAND_DISPLAY=test "$I" view
	expect "view parked it" "parked at Home"
	check "view thaws a parked device" env ISIM_VIEW_BIN="$T/isim-view" WAYLAND_DISPLAY=test ISIM_PARK_ON_CLOSE=1 "$I" view
	check "pbpaste thaws a parked device" "$I" pbpaste
	check "status: up after pbpaste" "$I" status
	expect "status says up after pbpaste" "$DEVN: up"
	if [ "${ISIM_TEST_LEAN:-0}" = 1 ]; then   # about a minute: the measured park lifecycle (lean/park.sh)
		check "lean/park.sh" "$N/lean/park.sh" "$T/lean" --park-secs 2
		check "park.sh summary" cat "$T/lean/summary.txt"
		expect "park.sh parked" "park: isim stop"
		expect "park.sh thawed" "thaw: isim boot"
		expect "park.sh prewarmed" "prewarm --apps"
		expect "park.sh fronted the apps" "warm-launch-Preferences first"
		cat "$T/lean/summary.txt"
	fi
else
	echo "skip  suspend / resume (no systemd user manager)"
fi
check "stop --kill" "$I" stop --kill
check "status: down again" "$I" status
expect "status says down again" "$DEVN: down"
if [ -S "${XDG_RUNTIME_DIR:-/run/user/$UID}/systemd/private" ]; then
	# the --at-login unit's boot: a low slice CPU weight while it boots (not nice, which every simulator process
	# would keep after the thaw), reset once the device is parked
	case $DEVN in *[!A-Za-z0-9_]*) sl=isim-$(systemd-escape "$DEVN").slice ;; *) sl=isim-$DEVN.slice ;; esac
	ISIM_PREWARM_WEIGHT=20 ISIM_PREWARM_SETTLE=1 "$I" prewarm > "$T/prewarm.out" 2>&1 &
	pw=$! w=
	while kill -0 "$pw" 2> /dev/null; do
		[ "$(systemctl --user show -p CPUWeight --value "$sl" 2> /dev/null)" != 20 ] || w=20
		sleep 0.2
	done
	rc=0
	wait "$pw" || rc=$?
	LAST=$(cat "$T/prewarm.out")
	[ $rc = 0 ] && echo "ok    weighted prewarm" || { printf 'FAIL  weighted prewarm rc %s\n%s\n' "$rc" "$LAST"; fails=$((fails + 1)); }
	expect "weighted prewarm parked it" "parked at Home"
	[ "$w" = 20 ] && echo "ok    the prewarm boot ran at CPUWeight 20" || { echo "FAIL  no CPUWeight 20 during the prewarm boot"; fails=$((fails + 1)); }
	w=$(systemctl --user show -p CPUWeight --value "$sl")
	case $w in 100 | "" | "[not set]") echo "ok    CPUWeight reset after the park ($w)" ;; *) echo "FAIL  CPUWeight still $w after the park"; fails=$((fails + 1)) ;; esac
	check "stop --kill after the weighted prewarm" "$I" stop --kill
	# the set-property drop-in of the test's slice (runtime only)
	rm -rf "${XDG_RUNTIME_DIR:-/run/user/$UID}/systemd/user.control/$sl.d" && systemctl --user daemon-reload
	# a boot asked for while a prewarm boots or settles the device: the prewarm leaves it up
	ISIM_PREWARM_SETTLE=8 "$I" prewarm > "$T/prewarm2.out" 2>&1 &
	pw=$!
	# (not status | grep -q: under pipefail the status' SIGPIPE fails the pipeline)
	for _ in $(seq 150); do case $("$I" status 2> /dev/null) in "$DEVN: up"*) break ;; esac; sleep 0.2; done
	check "boot during a prewarm" "$I" boot
	rc=0
	wait "$pw" || rc=$?
	LAST=$(cat "$T/prewarm2.out")
	[ $rc = 0 ] && echo "ok    prewarm with a boot meanwhile" || { printf 'FAIL  prewarm with a boot meanwhile rc %s\n%s\n' "$rc" "$LAST"; fails=$((fails + 1)); }
	expect "the prewarm left the wanted device up" "left up"
	check "status: up after the wanted prewarm" "$I" status
	expect "the wanted device is up" "$DEVN: up"
	check "stop --kill after the wanted prewarm" "$I" stop --kill
	# the login prewarm unit: a stand-in systemctl takes enable / disable / daemon-reload / start --no-block, the
	# unit dir is the test's
	FB=$T/fakebin
	mkdir -p "$FB"
	{
		echo '#!/bin/sh'
		echo 'case " $* " in *" enable "* | *" disable "* | *" daemon-reload "* | *" --no-block "*) echo "$*" >> "$SCTL_LOG"; exit 0 ;; esac'
		echo "exec $(command -v systemctl) \"\$@\""
	} > "$FB/systemctl"
	chmod +x "$FB/systemctl"
	un=$T/config/systemd/user/isim-prewarm-$DEVN.service
	lg() { env PATH="$FB:$PATH" XDG_CONFIG_HOME="$T/config" SCTL_LOG="$T/systemctl.log" "$@"; }
	check "a first boot by hand" lg env ISIM_AT_LOGIN=1 "$I" boot
	expect "it adds the login prewarm" "boots and parks at every login"
	grep -q "prewarm$" "$un" 2> /dev/null && grep -q "enable ${un##*/}" "$T/systemctl.log" && echo "ok    login prewarm unit written and enabled" ||
		{ echo "FAIL  no login prewarm unit at $un"; fails=$((fails + 1)); }
	grep -q -- "--no-block" "$T/systemctl.log" && { echo "FAIL  the unit was started with the device up"; fails=$((fails + 1)); } || echo "ok    not started with the device up"
	check "prewarm --no-login" lg "$I" prewarm --no-login
	[ ! -e "$un" ] && [ -e "$ISIM_DEVICE/.isim-no-login" ] && echo "ok    --no-login removed it for good" || { echo "FAIL  --no-login left $un or no marker"; fails=$((fails + 1)); }
	check "stop --kill after the login boot" "$I" stop --kill
	check "a boot by hand after --no-login" lg env ISIM_AT_LOGIN=1 "$I" boot
	[ ! -e "$un" ] && echo "ok    no login prewarm after --no-login" || { echo "FAIL  --no-login did not stick"; fails=$((fails + 1)); }
	check "stop --kill after the --no-login boot" "$I" stop --kill
	check "prewarm --at-login" lg "$I" prewarm --at-login
	expect "--at-login starts it when nothing runs" "prewarming $DEVN now"
	[ -e "$un" ] && [ ! -e "$ISIM_DEVICE/.isim-no-login" ] && grep -q -- "start --no-block ${un##*/}" "$T/systemctl.log" && echo "ok    --at-login wrote, enabled and started it" ||
		{ echo "FAIL  --at-login"; cat "$T/systemctl.log"; fails=$((fails + 1)); }
	rm -rf "$T/config"
fi
# the panel's refresh rate is the guest's when ISIM_HZ is unset (panelhz.py over a stand-in Wayland compositor whose
# output's current mode is 90 Hz, next to a 60 Hz one)
cat > "$T/fakewl.py" << 'PY'
import socket, struct, sys
srv = socket.socket(socket.AF_UNIX)
srv.bind(sys.argv[1])
srv.listen(4)
mhz = int(sys.argv[2])
def msg(obj, op, p=b""): return struct.pack("<II", obj, (8 + len(p)) << 16 | op) + p
def string(t):
    b = t.encode() + b"\0"
    return struct.pack("<I", len(b)) + b + b"\0" * (-len(b) % 4)
while True:
    c, _ = srv.accept()
    buf, reg, told, outs = b"", None, False, []
    with c:
        while d := c.recv(4096):
            buf += d
            while len(buf) >= 8:
                obj, so = struct.unpack_from("<II", buf)
                if len(buf) < so >> 16:
                    break
                op, pl, buf = so & 0xffff, buf[8:so >> 16], buf[so >> 16:]
                if obj == 1 and op == 1:
                    reg = struct.unpack_from("<I", pl)[0]
                elif obj == 1 and op == 0:
                    out = b""
                    if not told:
                        told = True
                        out += msg(reg, 0, struct.pack("<I", 7) + string("wl_seat") + struct.pack("<I", 5))
                        out += msg(reg, 0, struct.pack("<I", 9) + string("wl_output") + struct.pack("<I", 4))
                    for o in outs:
                        out += msg(o, 1, struct.pack("<IiiI", 0, 1280, 720, 60000))
                        out += msg(o, 1, struct.pack("<IiiI", 3, 2560, 1600, mhz)) + msg(o, 2)
                    outs = []
                    c.sendall(out + msg(struct.unpack_from("<I", pl)[0], 0, struct.pack("<I", 0)))
                elif obj == reg and op == 0:
                    n = struct.unpack_from("<I", pl, 4)[0]
                    outs.append(struct.unpack_from("<I", pl, 8 + n + (-n % 4) + 4)[0])
PY
python3 "$T/fakewl.py" "$T/wl.sock" 90000 &
wl=$!
for _ in $(seq 50); do [ -S "$T/wl.sock" ] && break; sleep 0.1; done
check "panelhz.py" env WAYLAND_DISPLAY="$T/wl.sock" python3 "$N/panelhz.py"
expect "panelhz reads the current mode" "90"
check "panelhz.py clamps" env WAYLAND_DISPLAY="$T/wl.sock" python3 "$N/panelhz.py" --max 60
expect "panelhz clamps to the device's range" "60"
env -u WAYLAND_DISPLAY -u DISPLAY python3 "$N/panelhz.py" > /dev/null 2>&1 && { echo "FAIL  panelhz.py answered with no display"; fails=$((fails + 1)); } || echo "ok    panelhz.py: no display, no rate"
# (the stand-in device rewrites sim.env when it starts: launchd's environment says what it runs at)
hz_of() { python3 -I -c 'import plistlib,sys; print(plistlib.load(open(sys.argv[1], "rb"))["Bootstrap"]["Self"]["SIMFB_HZ"])' "$ISIM_DEVICE/data/var/run/launchd_bootstrap.plist"; }
check "boot at the panel's rate" env WAYLAND_DISPLAY="$T/wl.sock" "$I" boot
check "the device's rate" hz_of
expect "the device runs at the panel's 90 Hz" "90"
check "stop --kill after the panel boot" "$I" stop --kill
check "headless boot" "$I" boot
check "the device's rate after a headless boot" hz_of
expect "a headless boot keeps the device's rate" "90"
check "stop --kill after the headless boot" "$I" stop --kill
kill "$wl" 2> /dev/null || true
[ $fails = 0 ] && echo "== all passed" || { echo "== $fails failed"; exit 1; }

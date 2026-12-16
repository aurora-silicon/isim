#!/bin/bash
# Tests tools/native/isim on any Linux host, without Darling or a runtime: a stand-in Darling install in a temporary
# ISIM_WORK (bin/darling runs view/fakesim.py as the device, with its openurl queue; bin/darlingserver is a copy of
# sleep that marks the device's mount namespace), so the real build.sh, darling-holder.sh and openurl.py paths run:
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
unset ISIM_SCOPE ISIM_HZ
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
cp "$(command -v sleep)" "$D/darlingserver"
cat > "$D/darling" << EOF
#!/bin/bash
# stand-in for Darling's launcher (tools/native/test-isim.sh)
case \$1 in
shell)
	dev=\${2#/Volumes/SystemRoot}; dev=\${dev%/boot.sh}
	exec unshare -m bash -c '/opt/isim/darling/bin/darlingserver 2147483647 & echo \$! > "\$1/.fake-ds"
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
python3 - "$ISIM_DEVICE" <<'PY'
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
python3 -c 'import plistlib,sys; plistlib.dump({"CFBundleIdentifier": "org.aurorasilicon.isim.test", "CFBundleExecutable": "Hello"}, open(sys.argv[1], "wb"))' "$T/Hello.app/Info.plist"
"$N/build.sh" holder > /dev/null

echo "== isim against a stand-in device ($ISIM_DEVICE)"
timeit "help" "$I" help
timeit "status (no device running)" "$I" status
check "status: down" "$I" status
expect "status says down" "$DEVN: down"
ISIM_HZ=120 check "boot" "$I" boot
check "120 Hz on an existing device" python3 - "$ISIM_DEVICE" <<'PY'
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
else
	echo "skip  suspend / resume (no systemd user manager)"
fi
check "stop" "$I" stop
check "status: down again" "$I" status
expect "status says down again" "$DEVN: down"
[ $fails = 0 ] && echo "== all passed" || { echo "== $fails failed"; exit 1; }

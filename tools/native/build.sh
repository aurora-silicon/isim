#!/bin/bash
# isim native: the whole arm64 setup, from source to a SpringBoard screenshot (docs/NATIVE.md "Building and running").
# Runs on an Apple-silicon Mac running Linux (aarch64, 16 KiB pages); no root, no JIT, no system-wide install.
#
# usage: tools/native/build.sh [STEP...]       default: fetch darling install holder mtlvk launcher runtime device
#   fetch        external/darling (isim-darling, branch isim) and its submodules, then tools/native/patches/ on top
#   darling      configure (once) and build Darling in $ISIM_WORK/build (prefix /opt/isim/darling)
#   install      DESTDIR install into $ISIM_WORK/dinst (the holder mounts dinst/opt at /opt)
#   holder       $ISIM_WORK/bin/darling: rootless Darling (tools/native/darling-holder.sh)
#   shims        rebuild the guest Mach-Os (host/<name>/arm64, host/simhost/simhost-arm64) with the Linux
#                toolchain; they are committed, so this is only needed after changing host/ (needs sdks/: make sdks)
#   mtlvk        linux/mtlvk (Metal -> Vulkan, Honeykrisp on Apple silicon)
#   launcher     tools/launcher (cli/x86sim; native mode is the default on aarch64), used by `runtime`
#   runtime      the iOS simulator runtime: $ISIM_RT if set, else runtimes/ios-*-$ISIM_RUNTIME_BUILD-arm64, else
#                `cli/x86sim runtime fetch $ISIM_RUNTIME_BUILD` (Apple's CDN, no Apple ID); linked as $ISIM_WORK/rt
#   device       tools/native/mkdev.py $ISIM_DEVICE $ISIM_JOBSET
#   boot         boot the device in Darling (background) and wait for its first frame
#   home         wait for the home screen (backboardd dismissing the boot logo) and print the time since boot
#   screenshot   the latest frame of the device's SimFramebuffer ring as a PNG in $ISIM_WORK/shots/
#   measure      PSS / process count / CPU of the running container
#   shutdown     stop the device's Darling container (the holder stays)
#
# Environment:
#   ISIM_WORK           work dir (default ~/isim-native): build/ dinst/ dprefix/ run/ bin/ ccache/ devices/ runs/ shots/
#   ISIM_JOBS           build jobs (default nproc); builds run under nice -n 19
#   ISIM_RT             a RuntimeRoot to use as is (e.g. one copied from another machine)
#   ISIM_RUNTIME_BUILD  runtime build to fetch (default 24C64: iOS 27.3)
#   ISIM_DEVICE         device dir (default $ISIM_WORK/devices/iphone)
#   ISIM_JOBSET         launchd jobs (default sb: the base set + backboardd, SpringBoard; mkdev.py lists the sets)
#   ISIM_METAL          at `device`: all (or process names) runs Metal through metalhostd and mtlvk on the host GPU
#                       (Honeykrisp), which `boot` then starts; unset: software CoreAnimation, as the first m3 boots
#   ISIM_BOOT_TIMEOUT   seconds before the booted container is stopped (default 1800)
#   ISIM_SHOT_WAIT      seconds `screenshot` waits for a frame (default 300)
#   ISIM_HOME_WAIT      seconds `home` waits for the home screen (default 600)
#   CCACHE_DIR          used for Darling when ccache is installed (default $ISIM_WORK/ccache)
set -euo pipefail
X=$(cd "$(dirname "$0")/../.." && pwd)
N=$X/tools/native
W=${ISIM_WORK:-$HOME/isim-native}
export ISIM_WORK=$W
JOBS=${ISIM_JOBS:-$(nproc)}
RTBUILD=${ISIM_RUNTIME_BUILD:-24C64}
DEV=${ISIM_DEVICE:-$W/devices/iphone}
PREFIX=/opt/isim/darling
NICE=(nice -n 19)
command -v ionice >/dev/null && NICE+=(ionice -c3)
mkdir -p "$W"

t0=$(date +%s)
step() { echo "== $1 ($(( $(date +%s) - t0 )) s)"; }
die() { echo "build.sh: $*" >&2; exit 1; }

case $(uname -m) in aarch64|arm64) ;; *) [ -n "${ISIM_ANY_ARCH:-}" ] || die "native isim runs on aarch64 hosts (ISIM_ANY_ARCH=1 to go on anyway)" ;; esac

# --- fetch -----------------------------------------------------------------------------------------------------
# apply_series <checkout> <patch dir>: git am each patch whose subject is not in the checkout's history yet
apply_series() {
	local repo=$1 dir=$2 p subj
	for p in "$dir"/*.patch; do
		[ -e "$p" ] || continue
		subj=$(git mailinfo /dev/null /dev/null < "$p" | sed -n 's/^Subject: //p')
		if git -C "$repo" log --format=%s -n 200 | grep -qxF -- "$subj"; then
			echo "   $(basename "$p"): already in $(basename "$repo")"
			continue
		fi
		git -C "$repo" -c user.name="${GIT_AUTHOR_NAME:-isim}" -c user.email="${GIT_AUTHOR_EMAIL:-isim@localhost}" \
			am -q --3way --keep-cr "$p" || die "$p does not apply in $repo (git -C $repo am --abort)"
		echo "   $(basename "$p"): applied"
	done
}

do_fetch() {
	step "fetch: external/darling"
	git -C "$X" submodule sync external/darling >/dev/null
	"$X/build/submodules.sh" external/darling
	local D=$X/external/darling
	step "fetch: native patches"
	# Patches only ever stack on a submodule's checked-out commit: the first run leaves each fork detached at
	# isim + series, and a rerun skips what is there. `git submodule update` resets them to the gitlinks.
	# The patches are for one Darling revision (the gitlink of this repo): a short subject match keeps a rerun safe
	# after a submodule moved on, as long as it moved on with them.
	apply_series "$D" "$N/patches/darling"
	apply_series "$D/src/external/darlingserver" "$N/patches/darlingserver"
	apply_series "$D/src/external/xnu" "$N/patches/xnu"
	apply_series "$D/src/external/dyld" "$N/patches/dyld"
}

# --- darling ---------------------------------------------------------------------------------------------------
do_darling() {
	local B=$W/build opts=()
	step "darling: configure"
	while IFS= read -r o; do opts+=("$o"); done < <("$X/build/darling-options.sh" --args)
	local cc=()
	if command -v ccache >/dev/null; then
		export CCACHE_DIR=${CCACHE_DIR:-$W/ccache} CCACHE_BASEDIR=$X CCACHE_MAXSIZE=${CCACHE_MAXSIZE:-30G}
		cc=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
	fi
	# The m3 setup's configure: build/darling-options.sh plus the flags below (no TARGET_i386 on aarch64)
	[ -f "$B/build.ninja" ] || cmake -S "$X/external/darling" -B "$B" -G Ninja \
		-DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
		-DCMAKE_INSTALL_PREFIX=$PREFIX -DENABLE_METAL=OFF \
		-DCMAKE_C_FLAGS=-fno-objc-constant-literals -DCMAKE_CXX_FLAGS=-fno-objc-constant-literals \
		"${cc[@]}" "${opts[@]}" > "$W/dconfigure.log" 2>&1 || { tail -40 "$W/dconfigure.log"; die "configure failed"; }
	"$X/build/darling-options.sh" "$B" >> "$W/dconfigure.log" 2>&1
	step "darling: build (-j$JOBS, log $W/dbuild.log)"
	"${NICE[@]}" ninja -C "$B" -j"$JOBS" > "$W/dbuild.log" 2>&1 \
		|| { grep -E 'FAILED|error:' "$W/dbuild.log" | head -30; tail -20 "$W/dbuild.log"; die "Darling build failed"; }
}

# --- install ---------------------------------------------------------------------------------------------------
do_install() {
	local B=$W/build DEST=$W/dinst
	[ -f "$B/build.ninja" ] || die "no Darling build in $B (step darling)"
	step "install: DESTDIR=$DEST"
	# a running container keeps files of the old install open
	[ ! -x "$W/bin/darling" ] || "$W/bin/darling" shutdown >/dev/null 2>&1 || true
	rm -rf "$DEST.new"
	DESTDIR=$DEST.new "${NICE[@]}" ninja -C "$B" install > "$W/dinstall.log" 2>&1 || { tail -30 "$W/dinstall.log"; die "install failed"; }
	local L=$DEST.new$PREFIX/libexec/darling
	mkdir -p "$L/private/var/tmp" "$L/private/var/log" && chmod 1777 "$L/private/var/tmp"
	[ ! -e "$L/usr/lib/darling/libkqueue_sim.dylib" ] \
		|| python3 -I "$X/tools/debug/set_macho_platform.py" "$L/usr/lib/darling/libkqueue_sim.dylib" >/dev/null
	rm -rf "$DEST.old"
	[ ! -e "$DEST" ] || mv "$DEST" "$DEST.old"
	mv "$DEST.new" "$DEST"
	rm -rf "$DEST.old"
}

# --- holder ----------------------------------------------------------------------------------------------------
do_holder() {
	step "holder: $W/bin/darling"
	mkdir -p "$W/bin"
	cat > "$W/bin/darling.new" <<-EOF
	#!/bin/sh
	# rootless Darling of $W ($N/darling-holder.sh)
	export ISIM_WORK='$W'
	exec '$N/darling-holder.sh' "\$@"
	EOF
	chmod +x "$W/bin/darling.new" && mv "$W/bin/darling.new" "$W/bin/darling"
	# userns + mount namespace for unprivileged users (some distributions turn it off)
	unshare -r -m true 2>/dev/null || die "unprivileged user namespaces are off (sysctl kernel.unprivileged_userns_clone / user.max_user_namespaces)"
	echo "   namespace holder pid $("$W/bin/darling" --pid)"
}

# --- shims -----------------------------------------------------------------------------------------------------
do_shims() {
	step "shims: host/*/arm64 + simhost-arm64 (Linux toolchain, sdks/)"
	[ -d "$X/sdks" ] || die "no sdks/ (make sdks, docs/DEVELOPMENT.md)"
	"${NICE[@]}" "$X/build/mac-build-arm64-shims.sh"
	SIMHOST_ARCH=arm64 "${NICE[@]}" "$X/build/mac-build-simhost.sh"
}

# --- mtlvk / launcher -------------------------------------------------------------------------------------------
do_mtlvk() {
	step "mtlvk: cargo build --release"
	(cd "$X/linux/mtlvk" && "${NICE[@]}" cargo build --release -j"$JOBS")
	command -v vulkaninfo >/dev/null && vulkaninfo --summary 2>/dev/null | grep -m3 -E 'deviceName|driverName' || true
}
do_launcher() {
	step "launcher: cargo build --release"
	(cd "$X/tools/launcher" && "${NICE[@]}" cargo build --release -j"$JOBS")
}

# --- runtime ---------------------------------------------------------------------------------------------------
runtime_root() {
	if [ -n "${ISIM_RT:-}" ]; then echo "$ISIM_RT"; return; fi
	local r
	for r in "$X"/runtimes/ios-*-"$RTBUILD"-arm64/RuntimeRoot; do [ -d "$r" ] && { echo "$r"; return; }; done
	return 1
}
do_runtime() {
	step "runtime: iOS $RTBUILD"
	local r
	if ! r=$(runtime_root); then
		[ -x "$X/cli/x86sim" ] || die "no launcher to fetch with (step launcher), or set ISIM_RT"
		"$X/cli/x86sim" runtime fetch "$RTBUILD"
		r=$(runtime_root) || die "runtime fetch did not leave runtimes/ios-*-$RTBUILD-arm64/RuntimeRoot"
	fi
	[ -d "$r/System/Library/Caches/com.apple.dyld" ] || die "$r: no dyld shared cache"
	ln -sfn "$(realpath "$r")" "$W/rt"
	echo "   $W/rt -> $(readlink "$W/rt")"
}

# --- device ----------------------------------------------------------------------------------------------------
do_device() {
	[ -d "$W/rt" ] || die "no runtime (step runtime)"
	step "device: $DEV (${ISIM_JOBSET:-sb})"
	python3 "$N/mkdev.py" --runtime "$W/rt" "$DEV" "${ISIM_JOBSET:-sb}"
}

# --- boot / screenshot / measure / shutdown --------------------------------------------------------------------
# mtlvk, the Linux side of Metal, for a device made with ISIM_METAL set (mkdev.py adds metalhostd then); it runs
# outside Darling and listens on the socket metalhostd's job names
start_mtlvk() {
	grep -q X86SIM_MTLVK_SOCKET "$DEV/LaunchDaemons/com.x86sim.metalhostd.plist" 2>/dev/null || return 0
	local bin=$X/linux/mtlvk/target/release/mtlvk sock p
	[ -x "$bin" ] || die "the device uses Metal but mtlvk is not built (step mtlvk)"
	sock=$(python3 -c 'import plistlib,sys; print(plistlib.load(open(sys.argv[1],"rb"))["EnvironmentVariables"]["X86SIM_MTLVK_SOCKET"])' \
		"$DEV/LaunchDaemons/com.x86sim.metalhostd.plist")
	stop_mtlvk
	rm -f "$sock"
	setsid "$bin" "$sock" < /dev/null > "$W/runs/mtlvk.log" 2>&1 &
	p=$!
	echo "$p" > "$W/run/mtlvk.pid"
	for _ in $(seq 50); do [ -S "$sock" ] && break; sleep 0.1; done
	[ -S "$sock" ] || die "mtlvk did not listen on $sock (see $W/runs/mtlvk.log)"
	echo "   mtlvk pid $p on $sock"
}
stop_mtlvk() {
	local p
	p=$(cat "$W/run/mtlvk.pid" 2>/dev/null) || return 0
	# only the process this script started: same pid and still our mtlvk binary
	if [ "$(readlink "/proc/$p/exe" 2>/dev/null)" = "$(realpath "$X/linux/mtlvk/target/release/mtlvk")" ]; then
		kill "$p" 2>/dev/null || true
	fi
	rm -f "$W/run/mtlvk.pid"
}

do_boot() {
	[ -x "$W/bin/darling" ] || die "no holder (step holder)"
	[ -f "$DEV/boot.sh" ] || die "no device in $DEV (step device)"
	local T
	T=boot-$(date +%Y%m%d-%H%M%S)
	mkdir -p "$W/runs" "$W/run"
	"$W/bin/darling" shutdown >/dev/null 2>&1 || true
	[ ! -d "$DEV/data/var/log" ] || mv "$DEV/data/var/log" "$W/runs/$T-prevlogs"
	mkdir -p "$DEV/data/var/log"
	rm -f "$DEV/simfb.ring"*
	start_mtlvk
	step "boot: $DEV (log $W/runs/$T.log)"
	local t0b t1b
	t0b=$(date +%s.%N)
	echo "$t0b" > "$W/runs/$T.t0"
	setsid -f sh -c "timeout ${ISIM_BOOT_TIMEOUT:-1800} '$W/bin/darling' shell '/Volumes/SystemRoot$DEV/boot.sh' > '$W/runs/$T.log' 2>&1; echo rc=\$? >> '$W/runs/$T.log'" < /dev/null
	for _ in $(seq 600); do [ -e "$DEV/simfb.ring" ] && break; sleep 0.5; done
	t1b=$(date +%s.%N)
	[ -e "$DEV/simfb.ring" ] || die "no framebuffer after 300 s; see $W/runs/$T.log and $DEV/data/var/log/"
	echo "   first frame after $(python3 -c "print(round($t1b - $t0b, 2))") s; home screen: tools/native/build.sh screenshot"
}
do_home() {
	local log=$DEV/data/var/log/com.apple.backboardd.log t0 th
	t0=$(cat "$(ls -t "$W"/runs/boot-*.t0 2>/dev/null | head -1)" 2>/dev/null) || die "no boot to wait for (step boot)"
	for _ in $(seq $(( ${ISIM_HOME_WAIT:-600} * 4 ))); do grep -q "Dismissing boot logo" "$log" 2>/dev/null && break; sleep 0.25; done
	grep -q "Dismissing boot logo" "$log" 2>/dev/null || die "no home screen after ${ISIM_HOME_WAIT:-600} s; see $log"
	th=$(date +%s.%N)
	echo "$th" > "$W/run/home.t"
	echo "   home after $(python3 -c "print(round($th - $t0, 2))") s"
}
do_screenshot() {
	mkdir -p "$W/shots"
	local out
	out=$W/shots/$(basename "$DEV")-$(date +%Y%m%d-%H%M%S).png
	step "screenshot: $out"
	python3 "$N/simfb2png.py" "$DEV/simfb.ring" "$out" --wait "${ISIM_SHOT_WAIT:-300}" --info
}
do_measure() {
	local p
	p=$("$W/bin/darling" --pid)
	nsenter --preserve-credentials -t "$p" -U -m -- python3 "$N/measure.py" "${ISIM_MEASURE_SECS:-10}"
}
do_shutdown() {
	# nothing running is fine (devloop.sh starts with a shutdown)
	"$W/bin/darling" shutdown || true
	stop_mtlvk
}

STEPS=("$@")
[ ${#STEPS[@]} -gt 0 ] || STEPS=(fetch darling install holder mtlvk launcher runtime device)
for s in "${STEPS[@]}"; do
	case $s in
	fetch|darling|install|holder|shims|mtlvk|launcher|runtime|device|boot|home|screenshot|measure|shutdown) "do_$s" ;;
	*) die "unknown step $s (see the header of $0)" ;;
	esac
done
step "done"

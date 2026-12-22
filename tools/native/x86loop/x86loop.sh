#!/bin/bash
# x86loop: a private iOS-simulator test loop on an x86_64 Linux host with no Apple GPU. The iOS 27.3 arm64 runtime
# runs under x86Sim's a64 translator (the x86Sim AppImage), with this tree's arm64 libsimshim and metalhostd in place of
# the release's, and an x86_64 mtlvk built from this tree without native-agx (plain mode: AIR -> SPIR-V through
# metal2vulkan, on whatever Vulkan GPU the host has). Metal client code (libsimshim: Metal 4, residency sets) is tested
# end to end in apps here without a Mac. Everything lives in its own data root and cache ($X86LOOP), so it never touches
# another x86Sim install's devices, GPU helper or settings.
#
# usage: tools/native/x86loop/x86loop.sh <command> [args]
#   setup                     make $X86LOOP/data (a copy of $X86LOOP_SRC_DATA's x86Sim payload, reflinked) and
#                             $X86LOOP/cache (its pre-translated code), then put the binaries below in place
#   mtlvk                     build the x86_64 plain mtlvk of this tree into $X86LOOP/bin/mtlvk (the launcher
#                             takes a GPU helper only when its process is called mtlvk)
#   simshim [TREE] [OUT]      build an arm64 libsimshim from an isim tree (default this one; it needs TREE/sdks or
#                             X86LOOP_SDKS) into OUT (default $X86LOOP/simshim/libsimshim-<tree head>.dylib); the
#                             tracked host/simshim/arm64/compat/libsimshim.dylib is restored afterwards
#   boot DEVICE [--fresh] [--model M]
#                             create the device if needed (--fresh: anew), cold boot it to the home screen, report the
#                             seconds, the GPU mtlvk renders on and a screenshot's pixel summary
#   app DEVICE APP.app [--simshim DYLIB] [--env K=V]... [--seconds N] [--shots 2,10,30] [--no-install] [--out DIR]
#                             install the app, launch it with the environment (always OS_ACTIVITY_DT_MODE=1: os_log
#                             goes to stderr), follow its stdout/stderr, take screenshots at the given seconds after
#                             the launch, check it stays the front app with the same pid, then terminate it. Writes
#                             DIR (default $X86LOOP/runs/<bundle>-<time>): console.out/.err, shot-<s>s.png,
#                             app-state.txt, mtlvk.log (what mtlvk logged during the run), crash reports, summary.txt;
#                             prints one summary line (with the median fps of the app's GAMESTAT lines, if any).
#                             --simshim: the app loads DYLIB in place of the device's libsimshim (see "libsimshim
#                             swap"; the app's maps are checked for that very file)
#   coverage DEVICE [--only SUBSTR] [--simshim DYLIB] [--env K=V]... [--no-build] [--out DIR]
#                             tests/metal/coverage/run.sh on the device (build, install, every test, crashes charged to
#                             their test; the tree needs sdks/, or X86LOOP_SDKS); prints results.tsv
#   cli DEVICE ARGS...        the x86Sim CLI with this loop's data root on DEVICE (x86sim --phone DEVICE ARGS...)
#   status                    devices of the loop and whether they run, its mtlvk, the host's load and memory
#   shutdown DEVICE           stop the device (and the loop's GPU helper and Darling holder when nothing else runs)
#   cleanup [--all]           stop and delete the loop's devices and its data root; --all also its cache and binaries
#
# Environment (defaults in brackets):
#   X86LOOP           the loop's directory [~/scratch/x86loop]; $X86LOOP/config.env is read first when present
#   X86LOOP_SRC_DATA  the x86Sim data root setup copies (app/<version>, applesim, runtimes) [~/.local/share/x86sim]
#   X86LOOP_SRC_CACHE its cache, for the pre-translated code jc-* [~/.cache/x86sim]
#   X86LOOP_APPIMAGE  the x86Sim AppImage [$X86LOOP_SRC_DATA/x86sim.AppImage]
#   X86LOOP_METALHOSTD, X86LOOP_SIMSHIM, X86LOOP_SIMFB
#                     arm64 metalhostd, libsimshim and SimFramebuffer setup installs [none: keep the release's]
#   X86LOOP_MTLVK     the x86_64 mtlvk the devices render through, a file named mtlvk [$X86LOOP/bin/mtlvk]
#   X86LOOP_SDKS      the iPhoneSimulator.sdk / MacOSX.sdk folder for simshim and coverage builds [TREE/sdks]
#   X86LOOP_APP_SDKS  the sdks folder TREE/sdks links to when missing, for the coverage app: it needs UIKit's headers
#                     and swift-lib/clang/lib/darwin/libclang_rt.iossim.a (Xcode's usr/lib/swift) [X86LOOP_SDKS]
#   X86LOOP_BUILD     a command prefix for the heavy builds (e.g. a build-slot wrapper) [none]
#   X86LOOP_SHIM_SCRATCH  X86SIM_SCRATCH of the simshim build: its lock (build/mac-build-arm64-shims.sh builds in
#                     fixed /tmp dirs, so builds from several trees must share one) [$X86LOOP/scratch]
# libsimshim swap: a launch's DYLD_INSERT_LIBRARIES is added to the device's (launchd_sim's), so an app given another
# libsimshim by environment loads both (two copies of every class and hook). --simshim therefore puts DYLIB in place of
# the device's libsimshim file (by rename) for the length of the run and puts the device's back afterwards (also after an
# interrupted run, at the next app or coverage run). Processes already running keep the file they mapped; any process
# that starts during the run (the app, a daemon started on demand) gets DYLIB.
# Audio stays off: phones get X86SIM_AUDIO=0 (no PipeWire playback) and every process started here PULSE_SINK=null
# SDL_AUDIODRIVER=dummy PULSE_SERVER=/dev/null. The host's own sinks are never touched: it may be someone's desktop.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ISIM=$(cd "$HERE/../../.." && pwd)
X86LOOP=${X86LOOP:-$HOME/scratch/x86loop}
# shellcheck disable=SC1091 # optional, machine-specific settings
[ -f "$X86LOOP/config.env" ] && . "$X86LOOP/config.env"
SRC_DATA=${X86LOOP_SRC_DATA:-$HOME/.local/share/x86sim}
SRC_CACHE=${X86LOOP_SRC_CACHE:-$HOME/.cache/x86sim}
DATA=$X86LOOP/data
CACHE=$X86LOOP/cache
MTLVK=${X86LOOP_MTLVK:-$X86LOOP/bin/mtlvk}
DVIEW=/Volumes/SystemRoot
export PULSE_SINK=null SDL_AUDIODRIVER=dummy PULSE_SERVER=/dev/null

die() { echo "x86loop: $*" >&2; exit 1; }
now() { date +%s.%N; }
secs() { printf '%.1f' "$(echo "$(now) - $1" | bc)"; }
sha16() { sha256sum "$1" | cut -c1-16; }
appimage() {
	local a=${X86LOOP_APPIMAGE:-}
	[ -n "$a" ] || a=$(readlink -f "$SRC_DATA/x86sim.AppImage" 2> /dev/null)
	[ -n "$a" ] && [ -f "$a" ] || die "no x86Sim AppImage (set X86LOOP_APPIMAGE)"
	echo "$a"
}
# the x86Sim CLI on this loop's data root (the AppImage runs the launcher of DATA/app/<version>)
# (mtlvk's pipeline cache: keyed by the GPU driver and the mtlvk build, under the loop's cache, never the user's;
# XS_TIMEOUT=N bounds one call)
xs() {
	X86SIM_DATA=$DATA X86SIM_CACHE=$CACHE X86SIM_MAX_LOAD=0 X86SIM_MTLVK=$MTLVK X86SIM_AUDIO=0 MTLVK_CACHE_ROOT=$CACHE/mtlvk \
		${XS_TIMEOUT:+timeout "$XS_TIMEOUT"} "$(appimage)" "$@"
}
xd() { local d=$1; shift; xs --phone "$d" "$@"; }
need_data() { [ -f "$DATA/setup.json" ] || die "no data root at $DATA (run setup)"; }
devdir() { echo "$DATA/var/device-a64-$1"; }
running() {	# DEVICE: does it run (its darlingserver names the device's prefix in this loop's cache)
	pgrep -u "$(id -u)" -f "^darlingserver $CACHE/a64prefix-$1 " > /dev/null 2>&1
}
devices() { local d; for d in "$DATA"/var/device-a64-*; do [ -d "$d" ] && echo "${d##*/device-a64-}"; done; }
statedir() {	# DEVICE: its run dir on the host (GPU helper socket and log), from its simaudio socket
	local s
	s=$(sed -n 's|^X86SIM_AUDIO_SOCKET=||p' "$(devdir "$1")/sim.env" 2> /dev/null)
	[ -n "$s" ] && dirname "${s#"$DVIEW"}"
}
pngstat() { python3 -I "$HERE/pngstat.py" "$@" 2> /dev/null || echo "(no stats)"; }
bundle_of() { python3 -I -c 'import plistlib, sys; print(plistlib.load(open(sys.argv[1], "rb"))["CFBundleIdentifier"])' "$1/Info.plist"; }

# the device's libsimshim file (every phone of the data root loads it at its start) and the swap around a run
simshim_file() { readlink -f "$DATA/host/simshim/arm64/compat/libsimshim.dylib"; }
simshim_restore() {
	local f; f=$(simshim_file)
	if [ -f "$f.loop-saved" ]; then mv -f "$f.loop-saved" "$f"; fi
}
simshim_swap() {	# DYLIB: in place of the device's until simshim_restore (not in a subshell: it sets the trap and SWAP_INO)
	local f; f=$(simshim_file)
	[ -f "$1" ] || die "no libsimshim at $1"
	simshim_restore
	cp --reflink=auto "$1" "$f.loop-new" && ln -f "$f" "$f.loop-saved" && mv -f "$f.loop-new" "$f" || die "libsimshim swap failed"
	trap simshim_restore EXIT
	SWAP_INO=$(stat -c %i "$f")
}

cmd_setup() {
	local a ver e r
	[ -d "$SRC_DATA/app" ] || die "no x86Sim data root at $SRC_DATA (X86LOOP_SRC_DATA)"
	ver=$(readlink "$SRC_DATA/cli"); ver=${ver#app/}; ver=${ver%/cli}
	[ -d "$SRC_DATA/app/$ver" ] || die "$SRC_DATA/cli names no app/<version>"
	for e in $(devices); do running "$e" && die "device $e runs: shut it down first"; done
	mkdir -p "$DATA/app" "$DATA/runtimes" "$DATA/var" "$CACHE" "$X86LOOP/bin"
	a=$DATA/app/$ver
	if [ ! -d "$a" ]; then
		cp -a --reflink=auto "$SRC_DATA/app/$ver" "$a.tmp" && mv "$a.tmp" "$a" || die "copy of $SRC_DATA/app/$ver failed"
	fi
	for e in cli host linux tools tests; do [ -e "$DATA/$e" ] || ln -s "app/$ver/$e" "$DATA/$e"; done
	[ -e "$DATA/darling-prefix" ] || ln -s "app/$ver/darling-userns" "$DATA/darling-prefix"
	[ -e "$DATA/x86sim.AppImage" ] || ln -s "$(appimage)" "$DATA/x86sim.AppImage"
	for e in applesim setup.json; do [ -e "$DATA/$e" ] || cp -a --reflink=auto "$SRC_DATA/$e" "$DATA/"; done
	for e in "$SRC_DATA"/runtimes/*; do
		r=$DATA/runtimes/${e##*/}
		[ -e "$r" ] && continue
		case ${e##*/} in geo-seed) cp -a --reflink=auto "$e" "$r" ;; *) ln -s "$(readlink -f "$e")" "$r" ;; esac
	done
	for e in "$SRC_CACHE"/jc-*; do [ -e "$e" ] && [ ! -e "$CACHE/${e##*/}" ] && cp -a --reflink=auto "$e" "$CACHE/"; done
	# this tree's arm64 pieces in place of the release's (the release's kept as *.release)
	put() {
		[ -n "$1" ] || return 0
		[ -f "$1" ] || die "no file $1"
		[ -f "$2.release" ] || cp -a "$2" "$2.release"
		cp --reflink=auto -f "$1" "$2" && echo "setup: $(sha16 "$2") $2"
	}
	put "${X86LOOP_METALHOSTD:-}" "$a/host/metalhostd/arm64/metalhostd"
	put "${X86LOOP_SIMSHIM:-}" "$a/host/simshim/arm64/compat/libsimshim.dylib"
	put "${X86LOOP_SIMFB:-}" "$a/host/simfb/arm64/SimFramebuffer.framework/SimFramebuffer"
	[ -x "$MTLVK" ] || echo "setup: no mtlvk at $MTLVK yet: run '$0 mtlvk' (or set X86LOOP_MTLVK)"
	echo "setup: data $DATA (x86Sim $ver), cache $CACHE"
}

cmd_mtlvk() {
	local t=$X86LOOP/target
	mkdir -p "$X86LOOP/bin"
	(cd "$ISIM/linux/mtlvk" && CARGO_TARGET_DIR=$t ${X86LOOP_BUILD:-} cargo build --locked --offline --release --bin mtlvk) ||
		die "mtlvk build failed"
	cp --reflink=auto -f "$t/release/mtlvk" "$X86LOOP/bin/mtlvk.new" && mv -f "$X86LOOP/bin/mtlvk.new" "$X86LOOP/bin/mtlvk"
	echo "mtlvk: $(sha16 "$X86LOOP/bin/mtlvk") $X86LOOP/bin/mtlvk ($(git -C "$ISIM" rev-parse --short=12 HEAD)); a running device takes it at its next boot"
}

cmd_simshim() {
	local tree=${1:-$ISIM} out=${2:-} sdks rc=0 head f=host/simshim/arm64/compat/libsimshim.dylib
	tree=$(cd "$tree" && pwd) || die "no tree $1"
	sdks=${X86LOOP_SDKS:-$tree/sdks}
	[ -d "$sdks/iPhoneSimulator.sdk" ] || die "no iPhoneSimulator.sdk in $sdks (X86LOOP_SDKS)"
	head=$(GIT_NO_LAZY_FETCH=1 git -C "$tree" rev-parse --short=12 HEAD)
	[ -n "$out" ] || out=$X86LOOP/simshim/libsimshim-$head$([ -n "$(git -C "$tree" status --porcelain --untracked-files=no -- host/simshim)" ] && echo -dirty).dylib
	local scr=${X86LOOP_SHIM_SCRATCH:-$X86LOOP/scratch} lock=()
	mkdir -p "$(dirname "$out")" "$scr"
	# the build dirs are fixed /tmp paths shared by every checkout: a tree whose script still locks under its scratch
	# dir gets the machine-wide lock here
	grep -q /tmp/x86sim-macbuild.lock "$tree/build/mac-build-arm64-shims.sh" || lock=(flock /tmp/x86sim-macbuild.lock)
	(cd "$tree" && SDK_IOS=$sdks/iPhoneSimulator.sdk SDK_MAC=$sdks/MacOSX.sdk X86SIM_SCRATCH=$scr \
		"${lock[@]}" build/mac-build-arm64-shims.sh simshim) > "$out.log" 2>&1 || rc=$?
	if [ $rc = 0 ]; then cp "$tree/$f" "$out"; else tail -20 "$out.log" >&2; fi
	git -C "$tree" checkout -- "$f"
	[ $rc = 0 ] || die "simshim build failed ($out.log)"
	echo "simshim: $(sha16 "$out") $out (tree $tree at $head)"
}

cmd_boot() {
	local dev=${1:?boot DEVICE} fresh=0 model="iPhone 17 Pro" t0 rc out st g
	shift
	while [ $# -gt 0 ]; do
		case $1 in --fresh) fresh=1; shift ;; --model) model=$2; shift 2 ;; *) die "boot: unknown option $1" ;; esac
	done
	need_data
	[ -x "$MTLVK" ] || die "no mtlvk at $MTLVK (run mtlvk)"
	[ "${MTLVK##*/}" = mtlvk ] || die "$MTLVK: the launcher uses a GPU helper only when its program is called mtlvk"
	local d
	for d in $(devices); do [ "$d" != "$dev" ] && running "$d" && die "device $d runs: one device at a time (shutdown $d)"; done
	[ $fresh = 1 ] && xs device delete "$dev" --stop > /dev/null 2>&1
	if [ ! -d "$(devdir "$dev")" ]; then xs device create --model "$model" "$dev" > /dev/null || die "device create $dev failed"; fi
	xs gpu "$dev" set auto > /dev/null
	xs stop "$dev" > /dev/null 2>&1
	out=$X86LOOP/runs/boot-$dev-$(date +%Y%m%d-%H%M%S); mkdir -p "$out"
	t0=$(now)
	xs start "$dev" > "$out/start.log" 2>&1 || { cat "$out/start.log"; die "start $dev failed"; }
	xd "$dev" wait home "${BOOT_TIMEOUT:-1800}" > "$out/wait.log" 2>&1; rc=$?
	local took; took=$(secs "$t0")
	[ $rc = 0 ] || die "boot $dev: no home screen (wait home rc=$rc after $took s, $out)"
	sleep "${BOOT_SETTLE:-5}"
	xd "$dev" screenshot "$out/home.png" > /dev/null 2>&1
	st=$(statedir "$dev")
	g=$(grep -h -m1 '^mtlvk: GPU ' "$st"/mtlvk*.log 2> /dev/null | sed 's/^mtlvk: GPU //; s/ id .*//')
	echo "boot $dev: home in $took s (load $(cut -d' ' -f1 /proc/loadavg)); mtlvk $(sha16 "$MTLVK") on ${g:-?}; home.png $(pngstat "$out/home.png"); $out"
}

cmd_app() {
	local dev=${1:?app DEVICE APP.app} app=${2:?app DEVICE APP.app} lib= secs=30 shots=2,10,30 install=1 out= envs=() e
	shift 2
	while [ $# -gt 0 ]; do
		case $1 in
			--simshim) lib=$2; shift 2 ;;
			--env) envs+=("$2"); shift 2 ;;
			--seconds) secs=$2; shift 2 ;;
			--shots) shots=$2; shift 2 ;;
			--no-install) install=0; shift ;;
			--out) out=$2; shift 2 ;;
			*) die "app: unknown option $1" ;;
		esac
	done
	need_data
	running "$dev" || die "device $dev does not run (boot it)"
	app=$(cd "$app" && pwd) || die "no app $app"
	local id; id=$(bundle_of "$app") || die "$app: no CFBundleIdentifier"
	[ -n "$out" ] || out=$X86LOOP/runs/$id-$(date +%Y%m%d-%H%M%S)
	mkdir -p "$out"
	local args=(--env OS_ACTIVITY_DT_MODE=1) simshim ino=
	for e in "${envs[@]}"; do args+=(--env "$e"); done
	simshim_restore
	simshim=$(sha16 "$(simshim_file)")
	if [ -n "$lib" ]; then simshim_swap "$lib"; ino=$SWAP_INO; simshim=$(sha16 "$lib"); fi
	local t_inst=- t0
	if [ $install = 1 ]; then
		t0=$(now)
		xd "$dev" install "$app" > "$out/install.log" 2>&1 || { cat "$out/install.log"; die "install of $app failed"; }
		t_inst=$(secs "$t0")
	fi
	local st mlog mpos=0 marker
	st=$(statedir "$dev"); mlog=$(ls -t "$st"/mtlvk*.log 2> /dev/null | head -1)
	[ -n "$mlog" ] && mpos=$(stat -c %s "$mlog")
	marker=$out/.start; : > "$marker"
	# the console follower (stdout / stderr of exactly this process) runs until the app exits or we stop it. An instance
	# started before the swap (one already running, or one the system started ahead of time) would keep the libsimshim
	# it mapped: the app is stopped first, and launched once more when it still mapped another file than the swapped one
	local fpid pid lpid i attempt t_launch
	for attempt in 1 2; do
		xd "$dev" terminate "$id" > /dev/null 2>&1
		t0=$(now)
		xd "$dev" launch --console --terminate-running-process "${args[@]}" "$id" > "$out/console.out" 2> "$out/console.err" &
		fpid=$! pid=
		for i in $(seq 1 100); do
			pid=$(sed -n "1s/^$id: \([0-9-]*\)$/\1/p" "$out/console.out")
			[ -n "$pid" ] && break
			kill -0 $fpid 2> /dev/null || break
			sleep 0.1
		done
		t_launch=$(secs "$t0")
		# the libsimshim the app mapped (path and inode, from its Linux process), as soon as it runs
		lpid= ; : > "$out/simshim-maps.txt"
		for i in $(seq 1 30); do
			[ -n "$pid" ] || break
			lpid=$(xd "$dev" ps "$id" 2> /dev/null | awk -v p="$pid" '$1 == p { print $2; exit }')
			[ -n "$lpid" ] && awk '$6 ~ /libsimshim/ { print $5, $6 }' "/proc/$lpid/maps" 2> /dev/null | sort -u > "$out/simshim-maps.txt"
			[ -s "$out/simshim-maps.txt" ] && break
			sleep 0.2
		done
		[ -z "$ino" ] || [ ! -s "$out/simshim-maps.txt" ] || awk -v i="$ino" '$1 == i' "$out/simshim-maps.txt" | grep -q . && break
		[ $attempt = 1 ] || break
		echo "x86loop: pid $pid mapped another libsimshim ($(tr '\n' ' ' < "$out/simshim-maps.txt")): launching again" |
			tee "$out/relaunch.txt" >&2
		kill $fpid 2> /dev/null; wait $fpid 2> /dev/null
	done
	# screenshots and app state at each time
	local s list stline front0= front_end=
	IFS=, read -ra list <<< "$shots"
	for s in "${list[@]}"; do
		[ "$(echo "$s > $secs" | bc)" = 1 ] && continue
		while [ "$(echo "$(now) - $t0 < $s" | bc)" = 1 ]; do sleep 0.2; done
		xd "$dev" screenshot "$out/shot-${s}s.png" > /dev/null 2>&1
		stline=$(xd "$dev" app-state "$id" 2>&1 | head -3 | tr '\n' ' ')
		echo "${s}s: $stline" >> "$out/app-state.txt"
		echo "${s}s: $(pngstat "$out/shot-${s}s.png")" >> "$out/shots.txt"
		[ -z "$front0" ] && front0=$stline
	done
	while [ "$(echo "$(now) - $t0 < $secs" | bc)" = 1 ]; do sleep 0.2; done
	stline=$(xd "$dev" app-state "$id" 2>&1 | head -3 | tr '\n' ' ')
	echo "end ${secs}s: $stline" >> "$out/app-state.txt"
	front_end=$stline
	xd "$dev" terminate "$id" > /dev/null 2>&1
	sleep 1; kill $fpid 2> /dev/null; wait $fpid 2> /dev/null
	simshim_restore
	echo "after terminate: $(xd "$dev" app-state "$id" 2>&1 | head -3 | tr '\n' ' ')" >> "$out/app-state.txt"
	# what mtlvk logged during the run, and crash reports since the launch
	[ -n "$mlog" ] && tail -c +$((mpos + 1)) "$mlog" > "$out/mtlvk.log"
	local ips=() f
	while IFS= read -r f; do ips+=("$f"); cp "$f" "$out/"; done < <(find "$(devdir "$dev")/data" -name '*.ips' -newer "$marker" 2> /dev/null)
	# a process that died: the launcher's crash report of its last run (translator log, symbolicated)
	case $front_end in *"running, pid"*) ;; *) XS_TIMEOUT=120 xd "$dev" logs "$id" --lines 0 --translator 0 > "$out/crash.txt" 2>&1 ;; esac
	# the verdicts
	pidof_state() { echo "$1" | sed -n 's/.*running, pid \([0-9]*\).*/\1/p'; }
	local p0 p1 frontok=no sameok=no exitwhy
	p0=$(pidof_state "$front0"); p1=$(pidof_state "$front_end")
	case $front_end in *"pid $p1 foreground"*) [ -n "$p1" ] && frontok=yes ;; esac
	[ -n "$p0" ] && [ "$p0" = "$p1" ] && [ "$p0" = "$pid" ] && sameok=yes
	exitwhy=$(echo "$front_end" | grep -o 'last exit: .*' | cut -c1-80)
	[ -n "$p1" ] && exitwhy="ran until terminated"
	local loaded=?
	if [ -s "$out/simshim-maps.txt" ]; then
		loaded=$(wc -l < "$out/simshim-maps.txt")-mapped
		[ -n "$ino" ] && { awk -v i="$ino" '$1 == i' "$out/simshim-maps.txt" | grep -q . && loaded=yes || loaded=NO; }
		[ "$(wc -l < "$out/simshim-maps.txt")" -gt 1 ] && loaded="$loaded (more than one libsimshim)"
	fi
	local refused failed exc fps
	# apps that print "GAMESTAT ... fps=F ..." once a second (the games corpus): median and minimum fps of those lines
	fps=$(grep -ao 'GAMESTAT.* fps=[0-9.]*' "$out/console.err" "$out/console.out" | sed 's/.* fps=//' | sort -n |
		awk '{ v[NR] = $1 } END { if (NR) printf "%.1f (min %.1f, %d s)", v[int((NR + 1) / 2)], v[1], NR }')
	exc=$(grep -a -m1 'exception reason: ' "$out/console.err" | sed 's/.*exception reason: //' | cut -c1-160)
	refused=$(grep -ac 'refused: ' "$out/console.err" "$out/console.out" | awk -F: '{ n += $NF } END { print n + 0 }')
	failed=$(grep -ac 'Metal 4 commit failed' "$out/console.err" "$out/console.out" | awk -F: '{ n += $NF } END { print n + 0 }')
	{
		echo "app $id pid ${pid:-?} (launch answer $t_launch s, install $t_inst s), simshim $simshim (mapped: $loaded)"
		echo "front at first shot: $front0"
		echo "front at ${secs}s: $front_end"
		echo "front=$frontok same-pid=$sameok exit: ${exitwhy:-?}; crash reports: ${#ips[@]} ${ips[*]##*/}"
		[ -n "$exc" ] && echo "uncaught exception: $exc"
		[ -s "$out/relaunch.txt" ] && cat "$out/relaunch.txt"
		[ -n "$fps" ] && echo "GAMESTAT fps: median $fps"
		echo "refused lines: $refused, 'Metal 4 commit failed' lines: $failed, mtlvk log lines: $(wc -l < "$out/mtlvk.log" 2> /dev/null || echo 0)"
		cat "$out/shots.txt" 2> /dev/null
	} > "$out/summary.txt"
	local sh=; while IFS= read -r s; do sh="$sh ${s%%:*}=$(echo "$s" | grep -o 'mean=([0-9,]*) black=[0-9.]*%')"; done < "$out/shots.txt"
	echo "app $id: pid ${pid:-?} front=$frontok same-pid=$sameok exit=${exitwhy:-?}${exc:+ exception=\"$exc\"} crashes=${#ips[@]} refused=$refused commit-failed=$failed${fps:+ fps=\"$fps\"} simshim=$simshim mapped=$loaded shots:$sh -> $out"
}

cmd_cli() {
	local dev=${1:?cli DEVICE ARGS...}; shift
	# a launch gets the run's extra environment (X86LOOP_LAUNCH_ENV, K=V separated by newlines)
	if [ "${1:-}" = launch ] && [ -n "${X86LOOP_LAUNCH_ENV:-}" ]; then
		shift
		local extra=() kv
		while IFS= read -r kv; do [ -n "$kv" ] && extra+=(--env "$kv"); done <<< "$X86LOOP_LAUNCH_ENV"
		set -- launch "${extra[@]}" "$@"
	fi
	xd "$dev" "$@"
}

cmd_coverage() {
	local dev=${1:?coverage DEVICE}; shift
	local lib= pass=() out= envs=OS_ACTIVITY_DT_MODE=1
	while [ $# -gt 0 ]; do
		case $1 in
			--simshim) lib=$2; shift 2 ;;
			--only) pass+=(--only "$2"); shift 2 ;;
			--no-build) pass+=(--no-build); shift ;;
			--out) out=$2; shift 2 ;;
			--env) envs="$envs"$'\n'"$2"; shift 2 ;;
			*) die "coverage: unknown option $1" ;;
		esac
	done
	need_data
	running "$dev" || die "device $dev does not run (boot it)"
	# tests/metal/coverage/build.sh links against TREE/sdks: an SDK with UIKit's headers and clang's iossim runtime
	local sdks=${X86LOOP_APP_SDKS:-${X86LOOP_SDKS:-}}
	[ -e "$ISIM/sdks" ] || { [ -n "$sdks" ] && ln -s "$sdks" "$ISIM/sdks"; }
	[ -f "$ISIM/sdks/iPhoneSimulator.sdk/System/Library/Frameworks/UIKit.framework/Headers/UIKit.h" ] &&
		[ -f "$ISIM/sdks/swift-lib/clang/lib/darwin/libclang_rt.iossim.a" ] ||
		die "the coverage app needs $ISIM/sdks with iPhoneSimulator.sdk (UIKit headers) and swift-lib/clang/lib/darwin/libclang_rt.iossim.a (X86LOOP_APP_SDKS)"
	[ -n "$out" ] || out=$X86LOOP/runs/mtlcov-$(date +%Y%m%d-%H%M%S)
	mkdir -p "$out" "$X86LOOP/scratch"
	# run.sh drives the CLI it is given: this loop's, on DEVICE
	local w=$out/x86sim
	printf '#!/bin/sh\nexec %q cli %q "$@"\n' "$HERE/x86loop.sh" "$dev" > "$w"; chmod +x "$w"
	simshim_restore
	[ -n "$lib" ] && simshim_swap "$lib"
	echo "coverage: libsimshim $(sha16 "$(simshim_file)")" > "$out/coverage.log"
	X86SIM_CLI=$w X86SIM_SCRATCH=$X86LOOP/scratch X86LOOP_LAUNCH_ENV=$envs \
		"$ISIM/tests/metal/coverage/run.sh" "${pass[@]}" --out "$out" 2>&1 | tee -a "$out/coverage.log" | tail -3
	simshim_restore
	column -t -s $'\t' "$out/results.tsv" 2> /dev/null || cat "$out/results.tsv"
	echo "coverage: $out/results.tsv"
}

cmd_status() {
	local d
	[ -f "$DATA/setup.json" ] || { echo "no data root at $DATA"; return; }
	for d in $(devices); do
		if running "$d"; then echo "$d: running ($(xd "$d" ps 2>&1 | tail -1))"; else echo "$d: off"; fi
	done
	echo "mtlvk: $MTLVK $( [ -x "$MTLVK" ] && sha16 "$MTLVK")"
	echo "host: load $(cut -d' ' -f1-3 /proc/loadavg), $(awk '/MemAvailable/ { printf "%.1f GB", $2 / 1048576 }' /proc/meminfo) available"
}

holder_stop() {	# the Darling user-namespace holder of this cache, once no phone of the loop runs
	local id pid
	id=$(cat "$DATA"/app/*/DARLING_ID 2> /dev/null | head -1) || return 0
	pid=$(cat "$CACHE/userns-$id.pid" 2> /dev/null) || return 0
	[ "$(ps -o comm= -p "$pid" 2> /dev/null)" = sleep ] && kill "$pid"
}

cmd_shutdown() {
	local dev=${1:?shutdown DEVICE} d
	need_data
	xs stop "$dev"
	for d in $(devices); do running "$d" && return 0; done
	holder_stop
}

cmd_cleanup() {
	local d
	if [ -f "$DATA/setup.json" ]; then
		for d in $(devices); do xs device delete "$d" --stop > /dev/null 2>&1 || echo "cleanup: device delete $d failed"; done
		xs device prune > /dev/null 2>&1
		holder_stop
	fi
	rm -rf "$DATA" "$X86LOOP/scratch"
	[ "${1:-}" = --all ] && rm -rf "$CACHE" "$X86LOOP/bin" "$X86LOOP/target" "$X86LOOP/simshim"
	echo "cleanup: removed $DATA$([ "${1:-}" = --all ] && echo ", $CACHE, binaries and builds")"
}

c=${1:-}; [ $# -gt 0 ] && shift
case $c in
	setup | mtlvk | simshim | boot | app | coverage | cli | status | shutdown | cleanup) "cmd_$c" "$@" ;;
	*) sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2 ;;
esac

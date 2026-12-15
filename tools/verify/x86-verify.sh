#!/bin/bash
# tools/verify/x86-verify.sh: x86_64 reference check of this checkout's Darling pin (external/darling) under the stock
# x86sim release. Builds Darling for x86_64 the way x86sim's release does, puts it into a copy of the release's data
# root, cold-boots a fresh iPhone to SpringBoard, runs the 8-app smoke test and the arm64 probes, and compares them
# with stock x86sim 0.15.2 (x86-probes-baseline.tsv). Rootless (Darling's userns mode); run it on an x86_64 build box
# (pc) that has the x86sim AppImage and a stock data root with the iOS runtime and Apple's simulator parts.
#
# Usage: tools/verify/x86-verify.sh [src] [build] [data] [boot] [smoke] [probes]   (no step: all of them, in order)
#   src     check out the pin in DARLING_SRC, update its submodules (build/submodules.sh), fetch LFS objects
#   build   ninja build + DESTDIR install of Darling and arm64host into OUT/destdir (configures BUILD the first time)
#   data    DATA = stock app/<ver> with this Darling, the runtimes, applesim and setup.json; CACHE seeded with jc-*
#   boot    fresh PHONE (FRESH=0 keeps it), cold boot, wait home, screenshot, ps
#   smoke   open 8 stock apps, screenshot each, check app state, scan for new .ips crash reports
#   probes  tests/arm64/*.sim under plain Darling, against .expected and the stock baseline
# The phone is stopped and the userns holder ended at the end unless KEEP=1. Exit status: number of failed checks.
#
# Environment (defaults suit pc):
#   WORK         ~/Developer/AuroraSilicon/isim-work/verify   (state: build dirs, data roots, logs)
#   APPIMAGE     ~/Developer/AuroraSilicon/isim-work/release/x86sim-0.15.2-x86_64.AppImage
#   REF_DATA     ~/.local/share/x86sim   REF_CACHE ~/.cache/x86sim   (stock x86sim roots: app/<ver>, runtimes, jc-*)
#   DARLING_SRC  WORK/darling-merged  (Darling checkout or worktree; must have no uncommitted superproject changes)
#   BUILD        WORK/out-merged/dbuild   (ccache-warm; its CMake cache names DARLING_SRC, so keep the pair together)
#   OUT          WORK/out-native   DATA WORK/data-native   CACHE WORK/cache-native   SHOTS WORK/../shots
#   PIN          the gitlink of external/darling at HEAD     PHONE nat17   MODEL "iPhone 17 Pro"   GPU auto
#   RUNTIME      ios-27.3-24C64-arm64   JOBS nproc   EXTRA_OMIT darling-dmg when fuse2 is missing   WAIT 10 (smoke)
set -u
export GIT_NO_LAZY_FETCH=1
ISIM=$(cd "$(dirname "$0")/../.." && pwd)
W=${WORK:-$HOME/Developer/AuroraSilicon/isim-work/verify}
APPIMAGE=${APPIMAGE:-$HOME/Developer/AuroraSilicon/isim-work/release/x86sim-0.15.2-x86_64.AppImage}
REF_DATA=${REF_DATA:-$HOME/.local/share/x86sim}
REF_CACHE=${REF_CACHE:-$HOME/.cache/x86sim}
SRC=${DARLING_SRC:-$W/darling-merged}
DB=${BUILD:-$W/out-merged/dbuild}
OUT=${OUT:-$W/out-native}
DATA=${DATA:-$W/data-native}
CACHE=${CACHE:-$W/cache-native}
SHOTS=${SHOTS:-$W/../shots}
PIN=${PIN:-$(git -C "$ISIM" rev-parse HEAD:external/darling)}
PHONE=${PHONE:-nat17}
MODEL=${MODEL:-iPhone 17 Pro}
RUNTIME=${RUNTIME:-ios-27.3-24C64-arm64}
JOBS=${JOBS:-$(nproc)}
PREFIX=/opt/x86sim/darling
DEST=$OUT/destdir
LIBEXEC=libexec/darling/usr/libexec/darling
DARLING_REPO=https://github.com/aurora-silicon/isim-darling.git
VER=$(readlink "$REF_DATA/cli"); VER=${VER#app/}; VER=${VER%/cli}
LOG=$W/x86-verify-$(date +%Y%m%d-%H%M%S).log
mkdir -p "$W" "$OUT"
exec > >(tee "$LOG") 2>&1

T0=$(date +%s)
FAILS=0
RESULTS=()
step() { echo "== $* ($(( $(date +%s) - T0 )) s, load $(cut -d' ' -f1 /proc/loadavg))"; }
die() { echo "x86-verify: $*" >&2; exit 100; }
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); RESULTS+=("FAIL $*"); }
ok() { echo "ok: $*"; RESULTS+=("ok   $*"); }
xs() { X86SIM_DATA=$DATA X86SIM_CACHE=$CACHE X86SIM_MAX_LOAD=0 "$APPIMAGE" "$@"; }
[ -n "$VER" ] && [ -d "$REF_DATA/app/$VER" ] || die "no stock data root at $REF_DATA (run the AppImage once)"

# git-lfs pointer files in DARLING_SRC's submodules (ICU data, Swift dylibs): git lfs when present, else fetched from
# the submodule's lfs.url (.lfsconfig; Darling's LFS server otherwise) into WORK/lfs-objects and checked against the oid
lfs_dirs() {
	git -C "$SRC" submodule foreach --recursive --quiet 'grep -qs "filter=lfs" .gitattributes && pwd || :'
}
lfs_files() {	# DIR [ls-files option]: its tracked files with filter=lfs
	git -C "$1" ls-files ${2:+"$2"} | git -C "$1" check-attr --stdin filter | sed -n 's/: filter: lfs$//p'
}
lfs_fetch() {
	local d f url oid o n=0
	if command -v git-lfs > /dev/null; then
		for d in $(lfs_dirs); do git -C "$d" lfs pull || return 1; done
		return 0
	fi
	mkdir -p "$W/lfs-objects"
	for d in $(lfs_dirs); do
		url=$(git -C "$d" config -f .lfsconfig lfs.url 2> /dev/null) ||
			url=https://git-lfs.darlinghq.org/lubos/$(basename "$(git -C "$d" remote get-url origin)" .git | sed 's/^isim-darling-/darling-/')
		while IFS= read -r f; do
			head -c 40 "$d/$f" | grep -q '^version https://git-lfs' || continue
			oid=$(sed -n 's/^oid sha256://p' "$d/$f"); o=$W/lfs-objects/$oid
			if [ ! -f "$o" ]; then
				curl -fsSL -H 'Accept: application/vnd.git-lfs' -o "$o.part" "$url/objects/$oid" || { echo "lfs: $url/objects/$oid failed"; return 1; }
				[ "$(sha256sum < "$o.part" | cut -d' ' -f1)" = "$oid" ] || { echo "lfs: $f: sha256 mismatch"; return 1; }
				mv "$o.part" "$o"
			fi
			cp --reflink=auto "$o" "$d/$f"; n=$((n + 1))
		done < <(lfs_files "$d")
	done
	echo "lfs: $n object(s) put in place"
}

do_src() {
	step "src: $SRC at $PIN"
	[ -d "$SRC" ] || git clone -q "$DARLING_REPO" "$SRC" || die "clone of $DARLING_REPO failed"
	[ -z "$(git -C "$SRC" status --porcelain --untracked-files=no --ignore-submodules=all)" ] || die "$SRC has uncommitted changes"
	git -C "$SRC" rev-parse -q --verify "$PIN^{commit}" > /dev/null || git -C "$SRC" fetch -q "$DARLING_REPO" "$PIN" || die "fetch of $PIN failed"
	git -C "$SRC" checkout -q --detach "$PIN" || die "checkout of $PIN failed"
	# the LFS files fetched by hand count as local changes: put the pointers back where the submodule moves
	local d
	for d in $(git -C "$SRC" submodule status --recursive | sed -n 's/^+[0-9a-f]* \([^ ]*\).*/\1/p'); do
		grep -qs "filter=lfs" "$SRC/$d/.gitattributes" || continue
		lfs_files "$SRC/$d" -m | (cd "$SRC/$d" && xargs -r -d '\n' git checkout --)
	done
	# Darling's nested submodules no build step reads (build/submodules.sh's list; that script works on this checkout)
	local skip=() name
	for name in src/external/dynarmic src/external/xcbuild src/external/swift-foundation src/external/swift-cmark \
		src/external/swift-crypto src/external/swift-log src/external/swift-runtime-headers src/external/OpenSwiftUI \
		src/external/OpenAttributeGraph src/external/OpenCombine src/external/OpenCoreGraphics \
		src/external/OpenObservation src/external/OpenRenderBox overlays/AssetKit/vendor/AssetKit \
		overlays/AssetKit/vendor/swift-png overlays/AssetKit/vendor/h deps/indium third-party/mruby \
		third-party/neverbleed catch biscuit oaknut dependencies/zycore; do
		skip+=(-c "submodule.$name.update=none")
	done
	git -C "$SRC" "${skip[@]}" submodule update --init --recursive > "$OUT/submodules.log" 2>&1 ||
		{ tail -20 "$OUT/submodules.log"; die "submodule update failed"; }
	lfs_fetch || die "LFS fetch failed"
	git -C "$SRC" log -1 --format='darling: %h %s'
}

do_build() {
	step "build: $DB -> $DEST"
	export ZERO_AR_DATE=1 SOURCE_DATE_EPOCH=$(git -C "$SRC" log -1 --format=%ct)
	if [ -f "$DB/build.ninja" ]; then
		local s; s=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$DB/CMakeCache.txt")
		[ "$(realpath "$s")" = "$(realpath "$SRC")" ] || die "$DB was configured from $s, not $SRC"
	else
		local omit=${EXTRA_OMIT-}
		[ -n "${EXTRA_OMIT+x}" ] || pkg-config --exists fuse 2> /dev/null || omit=darling-dmg
		# shellcheck disable=SC2046 # one word per option
		set -- $("$ISIM/build/darling-options.sh" --args | sed "s/^-DDARLING_OMIT_UNITS=.*/&${omit:+;$omit}/")
		cmake -S "$SRC" -B "$DB" -G Ninja \
			-DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
			-DCMAKE_INSTALL_PREFIX="$PREFIX" -DTARGET_i386=OFF -DENABLE_METAL=OFF \
			-DCMAKE_C_FLAGS=-fno-objc-constant-literals -DCMAKE_CXX_FLAGS=-fno-objc-constant-literals \
			-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache "$@" > "$OUT/dconfigure.log" 2>&1 ||
			{ tail -40 "$OUT/dconfigure.log"; die "configure failed"; }
	fi
	nice -n 5 ninja -C "$DB" -j"$JOBS" -k 0 > "$OUT/dbuild.log" 2>&1 ||
		{ grep -E 'FAILED|error:' "$OUT/dbuild.log" | head -40; die "build failed ($OUT/dbuild.log)"; }
	step "install"
	rm -rf "$DEST"
	DESTDIR=$DEST ninja -C "$DB" install > "$OUT/dinstall.log" 2>&1 || { tail -30 "$OUT/dinstall.log"; die "install failed"; }
	mkdir -p "$DEST$PREFIX/libexec/darling/private/var/tmp" "$DEST$PREFIX/libexec/darling/private/var/log"
	chmod 1777 "$DEST$PREFIX/libexec/darling/private/var/tmp"
	python3 -I "$ISIM/tools/debug/set_macho_platform.py" "$DEST$PREFIX/libexec/darling/usr/lib/darling/libkqueue_sim.dylib" > /dev/null
	step "arm64host"
	# the in-tree SDK's usr/lib/system symlinks point into DARLING_SRC/build
	[ -e "$SRC/build" ] || ln -s "$DB" "$SRC/build"
	ARM64HOST_OUT=$DEST$PREFIX/$LIBEXEC/arm64host "$ISIM/host/arm64host/build.sh" "$DB" > "$OUT/arm64host.log" 2>&1 ||
		{ tail -30 "$OUT/arm64host.log"; die "arm64host build failed"; }
	ok "build $(git -C "$SRC" rev-parse --short HEAD)"
}

holder_stop() {	# end CACHE's userns holder (Darling's namespace keeper) when no phone of DATA runs
	local id pid
	id=$(cat "$DATA/app/$VER/DARLING_ID" 2> /dev/null) || return 0
	pid=$(cat "$CACHE/userns-$id.pid" 2> /dev/null) || return 0
	[ "$(ps -o comm= -p "$pid" 2> /dev/null)" = sleep ] && kill "$pid"
}

do_data() {
	step "data: $DATA (app $VER), cache $CACHE"
	[ -d "$DEST$PREFIX" ] || die "no Darling install at $DEST (build first)"
	local a=$DATA/app/$VER r e
	[ -d "$DATA/var" ] && xs stop "$PHONE" > /dev/null 2>&1
	holder_stop
	mkdir -p "$a" "$DATA/runtimes" "$CACHE"
	for e in "$REF_DATA/app/$VER"/* "$REF_DATA/app/$VER"/.[!.]*; do
		[ -e "$e" ] || continue
		case ${e##*/} in darling) ;; *) [ -e "$a/${e##*/}" ] || cp -a --reflink=auto "$e" "$a/" ;; esac
	done
	rm -rf "$a/darling"
	cp -a --reflink=auto "$DEST$PREFIX" "$a/darling"
	cp --reflink=auto "$REF_DATA/app/$VER/darling/$LIBEXEC"/{libarm64jit.so,a64hugecopy} "$a/darling/$LIBEXEC/"
	chmod -R u-s,g-s "$a/darling"
	touch "$a/darling/.x86sim-copied"
	for e in cli darling-prefix host linux tests tools x86sim.AppImage; do
		[ -L "$REF_DATA/$e" ] && [ ! -e "$DATA/$e" ] && cp -P "$REF_DATA/$e" "$DATA/$e"
	done
	for e in applesim setup.json; do [ -e "$DATA/$e" ] || cp -a --reflink=auto "$REF_DATA/$e" "$DATA/"; done
	for e in "$REF_DATA/runtimes"/*; do
		r=$DATA/runtimes/${e##*/}
		[ -e "$r" ] && continue
		case ${e##*/} in geo-seed) cp -a --reflink=auto "$e" "$r" ;; *) ln -s "$(readlink -f "$e")" "$r" ;; esac
	done
	rm -rf "$CACHE"/userns-opt-*
	for e in "$REF_CACHE"/jc-*; do [ -e "$CACHE/${e##*/}" ] || cp -a --reflink=auto "$e" "$CACHE/"; done
	ok "data root"
}

do_boot() {
	step "boot: $PHONE ($MODEL$([ "${FRESH:-1}" = 1 ] && echo ', fresh device'))"
	mkdir -p "$SHOTS"
	[ "${FRESH:-1}" = 1 ] && xs device delete "$PHONE" --stop > /dev/null 2>&1
	if ! xs device path "$PHONE" > /dev/null 2>&1; then
		xs device create --model "$MODEL" "$PHONE" > /dev/null || { fail "device create"; return; }
	fi
	xs gpu "$PHONE" set "${GPU:-auto}" > /dev/null
	xs stop "$PHONE" > /dev/null 2>&1
	local t0 t1 rc
	t0=$(date +%s.%N)
	xs start "$PHONE" || { fail "start $PHONE"; return; }
	xs --phone "$PHONE" wait home "${BOOT_TIMEOUT:-1800}"; rc=$?
	t1=$(date +%s.%N)
	BOOT=$(printf '%.1f' "$(echo "$t1 - $t0" | bc)")
	[ $rc = 0 ] || { fail "home not reached (wait home rc=$rc after $BOOT s)"; return; }
	sleep 30
	xs --phone "$PHONE" screenshot "$SHOTS/$PHONE-springboard-x86verify.png" > /dev/null
	ok "home reached in $BOOT s (load $(cut -d' ' -f1 /proc/loadavg)); $(xs --phone "$PHONE" ps --sort pss 2>&1 | grep 'process(es)')"
	echo "   screenshot: $SHOTS/$PHONE-springboard-x86verify.png"
}

do_smoke() {
	step "smoke: $PHONE"
	local s=$SHOTS/smoke-x86verify id t0 st n=0 ips
	rm -rf "$s"; mkdir -p "$s"
	for id in com.apple.Preferences com.apple.mobilecal com.apple.mobileslideshow com.apple.Maps \
		com.apple.mobilesafari com.apple.MobileSMS com.apple.Health com.apple.news; do
		t0=$(date +%s.%N)
		xs --phone "$PHONE" launch "$id" > /dev/null 2>&1 || echo "launch $id failed"
		sleep "${WAIT:-10}"
		st=$(xs --phone "$PHONE" app-state "$id" 2>&1 | head -3 | tr '\n' ' ')
		xs --phone "$PHONE" screenshot "$s/$id.png" 3 > /dev/null 2>&1
		echo "$id: $(printf '%.1f' "$(echo "$(date +%s.%N) - $t0" | bc)") s, $st"
		case $st in *running* | *foreground*) ;; *) n=$((n + 1)) ;; esac
		xs --phone "$PHONE" home > /dev/null 2>&1; sleep 2
	done
	ips=$(find "$(xs device path "$PHONE")/data" -name '*.ips' -newer "$s" 2> /dev/null | sed 's|.*/||')
	[ -z "$ips" ] || echo "crash reports: $ips"
	if [ $n = 0 ] && [ -z "$ips" ]; then ok "smoke 8/8, no crash reports"; else fail "smoke: $n app(s) not running, crash reports: ${ips:-none}"; fi
}

do_probes() {
	step "probes"
	local o=$OUT/probes b n rc exp
	rm -rf "$o"; mkdir -p "$o"
	export X86SIM_ROOT=$DATA X86SIM_SCRATCH=$CACHE A64_DPREFIX=$CACHE/a64prefix-probes TIMEOUT=${TIMEOUT:-90}
	export A64_RUNTIME
	A64_RUNTIME=$(readlink -f "$DATA/runtimes/$RUNTIME")/RuntimeRoot
	printf 'probe\texit\texpected\n' > "$o/summary.tsv"
	for b in "$DATA"/tests/arm64/*.sim; do
		n=$(basename "$b" .sim)
		case $n in icstress-*) continue ;; esac	# other platforms' runtimes
		"$DATA/tests/arm64/run.sh" "$b" > "$o/$n.out" 2>&1; rc=$?
		exp=-
		if [ -f "$DATA/tests/arm64/$n.expected" ]; then
			if grep -vE '^(arm64host|Warning|darling)' "$o/$n.out" | diff -q - "$DATA/tests/arm64/$n.expected" > /dev/null; then exp=match; else exp=DIFF; fi
		fi
		printf '%s\t%s\t%s\n' "$n" "$rc" "$exp" >> "$o/summary.tsv"
	done
	(. "$DATA/cli/lib/config.sh" && DPREFIX=$A64_DPREFIX "$X86SIM_DARLING" shutdown) > /dev/null 2>&1
	unset X86SIM_ROOT X86SIM_SCRATCH A64_DPREFIX A64_RUNTIME
	if diff -u "$ISIM/tools/verify/x86-probes-baseline.tsv" "$o/summary.tsv" > "$o/baseline.diff"; then
		ok "probes: $(($(wc -l < "$o/summary.tsv") - 1)) as stock 0.15.2"
	else
		cat "$o/baseline.diff"; fail "probes differ from stock 0.15.2 ($o/baseline.diff)"
	fi
}

STEPS=${*:-src build data boot smoke probes}
echo "x86-verify: isim $(git -C "$ISIM" rev-parse --short HEAD), darling pin ${PIN:0:12}, x86sim $VER; steps: $STEPS"
for s in $STEPS; do
	case $s in src | build | data | boot | smoke | probes) "do_$s" ;; *) die "unknown step $s" ;; esac
done
if [ "${KEEP:-0}" != 1 ]; then
	[ -d "$DATA/var" ] && xs stop "$PHONE" > /dev/null 2>&1
	holder_stop
fi
step "summary"
printf '%s\n' "${RESULTS[@]}"
echo "log: $LOG"
exit "$FAILS"

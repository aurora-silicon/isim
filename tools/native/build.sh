#!/bin/bash
# isim native: the whole arm64 setup, from source to a SpringBoard screenshot (docs/NATIVE.md "Building and running").
# Runs on an Apple-silicon Mac running Linux (aarch64, 16 KiB pages); no root, no JIT, no system-wide install.
#
# usage: tools/native/build.sh [--cross aarch64] [--components LIST] [STEP...]
#                                        default: fetch darling install holder mtlvk launcher runtime device
#   --cross aarch64  cross-compile Darling (steps darling, install) on an x86_64 host: the Linux-ELF parts (mldr,
#                darlingserver, hosttools) against an Arch Linux ARM sysroot (tools/native/mksysroot.sh), the build
#                tools for the build machine; dinst/ is the same as a native build's and is copied to the Mac as is
#                (docs/NATIVE.md "Cross-building Darling"). e.g. tools/native/build.sh --cross aarch64 darling install
#   --components LIST  Darling's COMPONENTS instead of build/darling-options.sh's cli,gui_frameworks,gui_stubs, e.g.
#                isim (just what the simulator host loads; with -DDARLING_SWIFT=OFF). Builds in build[-cross]-LIST and
#                installs into dinst-LIST, so it sits next to the full build
#   fetch        external/darling (isim-darling, branch isim-native) and its submodules at the pinned commits
#                external/metal2vulkan as well: mtlvk is built with it
#   darling      configure (once) and build Darling in $ISIM_WORK/build (prefix /opt/isim/darling)
#   install      DESTDIR install into $ISIM_WORK/dinst (the holder mounts dinst/opt at /opt)
#   holder       $ISIM_WORK/bin/darling: rootless Darling (tools/native/darling-holder.sh)
#   shims        rebuild the guest Mach-Os (host/<name>/arm64, host/simhost/simhost-arm64) with the Linux
#                toolchain; they are committed, so this is only needed after changing host/ (needs sdks/: make sdks)
#   mtlvk        linux/mtlvk (Metal -> Vulkan, Honeykrisp on Apple silicon)
#   launcher     tools/launcher (cli/x86sim; native mode is the default on aarch64), used by `runtime`
#   runtime      the iOS simulator runtime: $ISIM_RT if set, else runtimes/ios-*-$ISIM_RUNTIME_BUILD-arm64, else
#                `cli/x86sim runtime fetch $ISIM_RUNTIME_BUILD` (Apple's CDN, no Apple ID); linked as $ISIM_WORK/rt
#   device       tools/native/mkdev.py $ISIM_DEVICE $ISIM_JOBSET (seeded from $ISIM_WORK/golden/<key> when one exists)
#   golden       make $ISIM_WORK/golden/<key> from a settled cold boot of the job set (docs/native/GOLDEN.md)
#   boot         boot the device in Darling (background) and wait for its first frame. mtlvk is started for it, and again
#                whenever it ends while the phone runs (mtlvk-watch.sh)
#   home         wait for the home screen (backboardd dismissing the boot logo) and print the time since boot
#   screenshot   the latest frame of the device's SimFramebuffer ring as a PNG in $ISIM_WORK/shots/
#   measure      PSS / process count / CPU of the running container
#   shutdown     stop the device's Darling container (the holder stays; a suspended device is resumed first)
#   suspend      freeze the device's systemd slice (boots made with ISIM_SCOPE=1); ISIM_RECLAIM=SIZE|all then
#                asks the kernel to reclaim that much of its memory (to zram/swap, or dropping clean cache pages)
#   resume       thaw it again and print how long that took
#   scope        the slice's state and memory (docs/native/RESUME.md)
#   viewer       tools/native/view: isim-view, the device's window (Wayland; with --cross aarch64 the aarch64 binary)
#   view         open the device in a window (isim-view $ISIM_VIEW_ARGS, e.g. --bezel; runs until it is closed;
#                docs/NATIVE.md "The device window")
#
# Environment:
#   ISIM_WORK           work dir (default ~/isim-native): build/ dinst/ dprefix/ run/ bin/ ccache/ devices/ runs/ shots/
#   ISIM_JOBS           build jobs (default nproc); builds run under nice -n 19
#   ISIM_DARLING_SRC    the Darling source tree (default external/darling)
#   ISIM_LFS_FROM       a Darling checkout with the real Git LFS files (ICU data, Swift dylibs) to copy instead of
#                       downloading them from Darling's LFS server
#   ISIM_SYSROOT        --cross: the aarch64 sysroot (default $ISIM_WORK/sysroot-aarch64, made by mksysroot.sh if absent)
#   ISIM_CROSS_OPENSSL  --cross: 3 (default) links darlingserver to libcrypto.so.3 (runs on Fedora and Arch); 4: the
#                       sysroot's default libcrypto.so.4 (Arch only)
#   ISIM_RT             a RuntimeRoot to use as is (e.g. one copied from another machine)
#   ISIM_RUNTIME_BUILD  runtime build to fetch (default 24C64: iOS 27.3)
#   ISIM_DEVICE         device dir (default $ISIM_WORK/devices/iphone)
#   ISIM_JOBSET         launchd jobs (default lean: dev without PosterBoard once the wallpaper snapshot exists; sb, sbp,
#                       dev, min, ...: mkdev.py lists the sets and the lean knobs ISIM_QUIET/MALLOC/SCALE/A11Y_LEAN)
#   ISIM_GOLDEN         0: `device` starts from an empty data dir even when a golden exists
#   ISIM_GOLDEN_WAIT    seconds `golden` waits for the first-boot work to settle after home (default 900)
#   ISIM_GOLDEN_UPTIME_ADD  seconds simshim adds to PosterBoard's uptime in the `golden` boot (default 600; 0: off)
#   ISIM_STABLE         0: real host paths in the device instead of /opt/isim/{dev,rt} (no goldens then)
#   ISIM_METAL          at `device`: all (or process names) runs Metal through metalhostd and mtlvk on the host GPU
#                       (Honeykrisp), which `boot` then starts; unset: software CoreAnimation
#   ISIM_BOOT_TIMEOUT   seconds before the booted container is stopped (default 1800)
#   ISIM_SHOT_WAIT      seconds `screenshot` waits for a frame (default 300)
#   ISIM_HOME_WAIT      seconds `home` waits for the home screen (default 600)
#   CCACHE_DIR          used for Darling when ccache is installed (default $ISIM_WORK/ccache)
#   ISIM_SCOPE          1: `boot` runs the container and mtlvk in transient systemd --user scopes in the slice
#                       isim-<device>.slice (and the holder in isim.slice), so the whole device can be frozen,
#                       thawed and reclaimed as one cgroup (steps suspend/resume/scope; tools/native/check-freeze.sh)
#   ISIM_DS_WEIGHT      ISIM_SCOPE=1: the CPU weight of darlingserver's own scope in the slice (default 1000, the
#                       container's is 100; 0: darlingserver stays in the container's scope)
#   ISIM_RECLAIM        at `suspend`: how much memory.reclaim to ask for (e.g. 512M, all)
#   ISIM_KSM            1: at `boot`, the container's processes opt in to same-page merging (lean/ksm.py; merging
#                       happens while the host's ksmd runs)
#   ISIM_VIEW_BIN       at `view`: the isim-view to run (default tools/native/view/target/release/isim-view)
#   ISIM_HZ             native guest display rate, e.g. 120. Saved at device creation or the next boot. Unset, with a
#                       display in the environment (WAYLAND_DISPLAY / DISPLAY): the panel's rate (panelhz.py, 60-120);
#                       headless, unknown or ISIM_HZ= (empty): the device keeps its rate (a new one: 60)
#   ISIM_VIEW_ARGS      at `view`: more isim-view options (--bezel, --size pixels, --fullscreen, --stats)
#   ISIM_MTLVK_BIN      at `boot`: the mtlvk to run (default linux/mtlvk/target/release/mtlvk). This and the native
#                       compiler's ISIM_AGX_*, when none is set, come from $ISIM_WORK/native.env (native-env.sh)
#   ISIM_MTLVK_CACHE    at `boot`: mtlvk's cache root (default <device>/data/var/isim/mtlvk, which goldens carry;
#                       keyed inside by GPU driver and mtlvk build, plus Mesa's shader cache in mesa/); 0: no
#                       mtlvk on-disk cache (Mesa then uses its default ~/.cache one)
#   ISIM_MTLVK_EARLY    1: mtlvk listens before it opens the Vulkan device, so `boot` does not wait for Vulkan's start
#                       (metalhostd's first connection waits in the backlog instead)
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
. "$N/native-env.sh"
native_env
# shellcheck source=cores.sh
. "$N/cores.sh"

DSRC=${ISIM_DARLING_SRC:-$X/external/darling}
CROSS=
COMPS=
ARGS=()
while [ $# -gt 0 ]; do
	case $1 in
	--cross) [ "${2:-}" = aarch64 ] || die "--cross: only aarch64 is supported"; CROSS=$2; shift 2 ;;
	--cross=*) [ "${1#--cross=}" = aarch64 ] || die "--cross: only aarch64 is supported"; CROSS=aarch64; shift ;;
	--components) COMPS=${2:?--components LIST}; shift 2 ;;
	--components=*) COMPS=${1#--components=}; shift ;;
	*) ARGS+=("$1"); shift ;;
	esac
done
set -- "${ARGS[@]+"${ARGS[@]}"}"
# the Darling build and install dirs of these options
BDIR=$W/build${CROSS:+-$CROSS}${COMPS:+-${COMPS//,/_}}
DINST=$W/dinst${COMPS:+-${COMPS//,/_}}

if [ -n "$CROSS" ]; then
	# only the build steps make sense on the build machine
	for s in "$@"; do case $s in fetch|darling|install|viewer) ;; *) die "--cross: step $s runs on the aarch64 host, not here" ;; esac; done
	[ $# -gt 0 ] || set -- darling install
else
	case $(uname -m) in aarch64|arm64) ;; *) [ -n "${ISIM_ANY_ARCH:-}" ] || die "native isim runs on aarch64 hosts (ISIM_ANY_ARCH=1 to go on anyway; --cross aarch64 builds Darling here)" ;; esac
fi

# --- fetch -----------------------------------------------------------------------------------------------------
# mtlvk is built with this crate. A tree that has it already (another checkout, local work) is left as it is.
do_fetch_m2v() {
	[ -e "$X/external/metal2vulkan/Cargo.toml" ] && return
	step "fetch: external/metal2vulkan"
	git -C "$X" submodule sync external/metal2vulkan >/dev/null
	git -C "$X" submodule update --init external/metal2vulkan
}

# The native fixes are on the forks' isim-native branches; this repo's external/darling gitlink pins an isim-darling
# isim-native commit, which pins dyld, darlingserver and xnu (docs/REPOS.md lists the SHAs). A plain submodule update
# is all it takes.
do_fetch() {
	step "fetch: external/darling (isim-darling isim-native) and its submodules"
	git -C "$X" submodule sync external/darling >/dev/null
	"$X/build/submodules.sh" external/darling
	do_fetch_m2v
	local D=$X/external/darling s
	for s in . src/external/dyld src/external/darlingserver src/external/xnu; do
		echo "   ${s#src/external/}: $(git -C "$D/$s" log -1 --format='%h %s')"
	done
}

# --- darling ---------------------------------------------------------------------------------------------------
# --cross aarch64: compiler wrappers and a CMake toolchain file in $B/xtools. The wrappers send Linux compiles and
# links to clang --target=aarch64-unknown-linux-gnu --sysroot=$ISIM_SYSROOT (lld), and leave every Mach-O compile
# (Darling passes -target <arch>-apple-...) exactly as a native build has it, so the Mach-O output does not change.
# The build tools that run during the build (ld64, cctools, wrapgen, ...) are built for this machine by Darling's
# DARLING_CROSS_BUILD support (src/CMakeLists.txt, host-tools-build/).
cross_setup() {
	local B=$1 S=${ISIM_SYSROOT:-$W/sysroot-aarch64} t c
	for t in clang clang++ ld.lld llvm-ar llvm-ranlib llvm-nm llvm-objcopy llvm-objdump llvm-strip; do
		command -v "$t" >/dev/null || die "--cross: $t not found (clang, lld and llvm are needed)"
	done
	if [ ! -e "$S/usr/lib/libc.so.6" ]; then
		step "darling: aarch64 sysroot $S (tools/native/mksysroot.sh)"
		"$N/mksysroot.sh" "$S"
	fi
	S=$(cd "$S" && pwd)
	mkdir -p "$B/xtools"
	for c in clang clang++; do
		cat > "$B/xtools/$c" <<-EOF
		#!/bin/sh
		# tools/native/build.sh --cross aarch64: Darwin-target (Mach-O) commands go to $c unchanged
		link=1
		for a; do
			case \$a in
			*-apple-*|-arch) exec $(command -v $c) "\$@" ;;
			-c|-S|-E|-M|-MM) link= ;;
			esac
		done
		exec $(command -v $c) --target=aarch64-unknown-linux-gnu --sysroot=$S \${link:+-fuse-ld=lld} "\$@"
		EOF
		chmod +x "$B/xtools/$c"
	done
	cat > "$B/xtools/aarch64-linux.cmake" <<-EOF
	# tools/native/build.sh --cross aarch64
	set(CMAKE_SYSTEM_NAME Linux)
	set(CMAKE_SYSTEM_PROCESSOR aarch64)
	set(CMAKE_C_COMPILER $B/xtools/clang)
	set(CMAKE_CXX_COMPILER $B/xtools/clang++)
	set(CMAKE_ASM_COMPILER $B/xtools/clang)
	set(CMAKE_AR $(command -v llvm-ar) CACHE FILEPATH "")
	set(CMAKE_RANLIB $(command -v llvm-ranlib) CACHE FILEPATH "")
	set(CMAKE_NM $(command -v llvm-nm) CACHE FILEPATH "")
	set(CMAKE_OBJCOPY $(command -v llvm-objcopy) CACHE FILEPATH "")
	set(CMAKE_OBJDUMP $(command -v llvm-objdump) CACHE FILEPATH "")
	set(CMAKE_STRIP $(command -v llvm-strip) CACHE FILEPATH "")
	set(CMAKE_FIND_ROOT_PATH $S)
	set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
	set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
	set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE BOTH)
	set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
	set(ENV{PKG_CONFIG_SYSROOT_DIR} $S)
	set(ENV{PKG_CONFIG_LIBDIR} $S/usr/lib/pkgconfig:$S/usr/share/pkgconfig)
	unset(ENV{PKG_CONFIG_PATH})
	EOF
}

# Git LFS files of the Darling tree that a checkout without git-lfs leaves as pointers: the ICU data and the prebuilt
# Swift dylibs (src/external/{icu,swift}). GitHub's LFS answers 404 for them; Darling's LFS server (the submodule's
# .lfsconfig url) has them. ISIM_LFS_FROM=<another Darling checkout with the real files> copies them from there
# instead (reflinked). Either way the sha256 is checked against the pointer, and git is told to leave the file be.
darling_lfs() {
	local sub url f rel oid n=0
	for sub in "$DSRC"/src/external/*/; do
		[ -f "$sub/.lfsconfig" ] || continue
		url=$(git config -f "$sub/.lfsconfig" lfs.url) || continue
		while IFS= read -r -d '' f; do
			head -c 40 "$f" | grep -q '^version https://git-lfs' || continue
			oid=$(sed -n 's/^oid sha256://p' "$f")
			rel=${f#"$DSRC"/}
			[ $n -gt 0 ] || step "darling: Git LFS files (${ISIM_LFS_FROM:-$url ...})"
			n=$((n + 1))
			if [ -n "${ISIM_LFS_FROM:-}" ] && [ -f "$ISIM_LFS_FROM/$rel" ]; then
				cp --reflink=auto "$ISIM_LFS_FROM/$rel" "$f.lfs"
			else
				curl -fsSL -H 'Accept: application/vnd.git-lfs' -o "$f.lfs" "$url/objects/$oid" || die "LFS download of $rel failed"
			fi
			echo "$oid  $f.lfs" | sha256sum -c --quiet || { rm -f "$f.lfs"; die "LFS file $rel: sha256 mismatch"; }
			chmod --reference="$f" "$f.lfs"
			mv "$f.lfs" "$f"
			git -C "$sub" update-index --assume-unchanged "${f#"$sub"}"
		done < <(find "$sub" -path "$sub.git" -prune -o -type f -size -1024c -print0)
	done
	[ $n -eq 0 ] || echo "   $n files"
}

do_darling() {
	local B=$BDIR opts=() o
	darling_lfs
	step "darling: configure${CROSS:+ (cross $CROSS)}${COMPS:+ (components $COMPS)}"
	while IFS= read -r o; do
		if [ -n "$COMPS" ] && [ "${o%%=*}" = -DCOMPONENTS ]; then o=-DCOMPONENTS=$COMPS; fi
		opts+=("$o")
	done < <("$X/build/darling-options.sh" --args)
	# the isim component set leaves the Swift overlays out
	[ -z "$COMPS" ] || opts+=(-DDARLING_SWIFT=OFF)
	local cc=() tc=(-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++)
	if command -v ccache >/dev/null; then
		export CCACHE_DIR=${CCACHE_DIR:-$W/ccache} CCACHE_BASEDIR=$DSRC CCACHE_MAXSIZE=${CCACHE_MAXSIZE:-30G}
		cc=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
	fi
	if [ -n "$CROSS" ]; then
		cross_setup "$B"
		# HOST_CC/HOST_CXX: the build tools, built for this machine. CMAKE_SYSTEM_PROCESSOR also on the command
		# line: Darling's CMakeLists.txt reads it (DARLING_ARCHS=arm64) before project() loads the toolchain file
		tc=(-DCMAKE_TOOLCHAIN_FILE="$B/xtools/aarch64-linux.cmake" -DCMAKE_SYSTEM_PROCESSOR=aarch64 -DDARLING_CROSS_BUILD=ON
			-DHOST_CC="$(command -v clang)" -DHOST_CXX="$(command -v clang++)")
		# darlingserver links libcrypto. Arch has moved to OpenSSL 4 (libcrypto.so.4), which Fedora does not
		# ship; link the openssl-3 compat package so the binary needs only libcrypto.so.3, present on both.
		# ISIM_CROSS_OPENSSL=4 links the sysroot's default OpenSSL instead.
		local S=${ISIM_SYSROOT:-$W/sysroot-aarch64}
		if [ "${ISIM_CROSS_OPENSSL:-3}" = 3 ]; then
			[ -e "$S/usr/lib/openssl-3/libcrypto.so" ] || die "$S has no openssl-3 (rerun tools/native/mksysroot.sh)"
			tc+=(-DOPENSSL_INCLUDE_DIR="$S/usr/include/openssl-3" -DOPENSSL_CRYPTO_LIBRARY="$S/usr/lib/openssl-3/libcrypto.so"
				-DOPENSSL_SSL_LIBRARY="$S/usr/lib/openssl-3/libssl.so")
		fi
	fi
	# Configure: build/darling-options.sh plus the flags below (no TARGET_i386 on aarch64)
	[ -f "$B/build.ninja" ] || "${NICE[@]}" cmake -S "$DSRC" -B "$B" -G Ninja \
		-DCMAKE_BUILD_TYPE=RelWithDebInfo "${tc[@]}" \
		-DCMAKE_INSTALL_PREFIX=$PREFIX -DENABLE_METAL=OFF \
		-DCMAKE_C_FLAGS=-fno-objc-constant-literals -DCMAKE_CXX_FLAGS=-fno-objc-constant-literals \
		"${cc[@]}" "${opts[@]}" > "$W/dconfigure.log" 2>&1 || { tail -40 "$W/dconfigure.log"; die "configure failed"; }
	# darling-options.sh BUILD-DIR would put its COMPONENTS back
	[ -n "$COMPS" ] || "$X/build/darling-options.sh" "$B" >> "$W/dconfigure.log" 2>&1
	step "darling: build (-j$JOBS, log $W/dbuild.log)"
	"${NICE[@]}" ninja -C "$B" -j"$JOBS" > "$W/dbuild.log" 2>&1 \
		|| { grep -E 'FAILED|error:' "$W/dbuild.log" | head -30; tail -20 "$W/dbuild.log"; die "Darling build failed"; }
}

# --- install ---------------------------------------------------------------------------------------------------
do_install() {
	local B=$BDIR DEST=$DINST
	[ -f "$B/build.ninja" ] || die "no Darling build in $B (step darling)"
	step "install: DESTDIR=$DEST"
	# a running container keeps files of the old install open
	[ -n "$CROSS" ] || [ ! -x "$W/bin/darling" ] || "$W/bin/darling" shutdown >/dev/null 2>&1 || true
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
	do_fetch_m2v
	step "mtlvk: cargo build --release"
	(cd "$X/linux/mtlvk" && "${NICE[@]}" cargo build --release -j"$JOBS")
	command -v vulkaninfo >/dev/null && vulkaninfo --summary 2>/dev/null | grep -m3 -E 'deviceName|driverName' || true
}
do_viewer() {
	if [ -n "$CROSS" ]; then
		step "viewer: cargo build --release --target aarch64-unknown-linux-gnu"
		(cd "$N/view" && CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=${CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER:-aarch64-linux-gnu-gcc} \
			"${NICE[@]}" cargo build --release -j"$JOBS" --target aarch64-unknown-linux-gnu)
		echo "   ${CARGO_TARGET_DIR:-$N/view/target}/aarch64-unknown-linux-gnu/release/isim-view"
	else
		step "viewer: cargo build --release"
		(cd "$N/view" && "${NICE[@]}" cargo build --release -j"$JOBS")
	fi
}
do_view() {
	local bin=${ISIM_VIEW_BIN:-${CARGO_TARGET_DIR:-$N/view/target}/release/isim-view}
	[ -x "$bin" ] || die "no $bin (step viewer builds it)"
	[ -n "${WAYLAND_DISPLAY:-}" ] || [ -S "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/wayland-0" ] || die "no Wayland session (WAYLAND_DISPLAY)"
	step "view: $DEV"
	cores_ask
	# shellcheck disable=SC2086 # ISIM_VIEW_ARGS is a list of options
	"$bin" "$DEV" ${ISIM_VIEW_ARGS:-}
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
# ISIM_HZ unset in a session with a display (where a viewer opens): the guest runs at the panel's refresh rate
# (panelhz.py: the compositor's current mode, clamped to the iPhone's 60-120 Hz), so a ProMotion panel gets the 120 Hz
# guest (CADisplayLink, maximumFramesPerSecond, 8 ms touch moves) without a knob
panel_hz() {
	[ -z "${ISIM_HZ+x}" ] || return 0
	[ -n "${WAYLAND_DISPLAY:-}${DISPLAY:-}" ] || return 0
	local hz
	hz=$(python3 "$N/panelhz.py" 2>/dev/null) && [ -n "$hz" ] && export ISIM_HZ=$hz
	return 0
}
do_device() {
	[ -d "$W/rt" ] || die "no runtime (step runtime)"
	panel_hz
	local set=${ISIM_JOBSET:-lean} key gold=()
	# a golden of this job set and these settings seeds the device (docs/native/GOLDEN.md); ISIM_GOLDEN=0: start empty
	key=$(python3 "$N/mkdev.py" --runtime "$W/rt" --golden-key "$set")
	if [ "${ISIM_GOLDEN:-1}" != 0 ] && [ -f "$W/golden/$key/meta.json" ]; then gold=(--from-golden "$W/golden/$key"); fi
	step "device: $DEV ($set${gold:+, golden $key})"
	python3 "$N/mkdev.py" --runtime "$W/rt" "${gold[@]}" "$DEV" "$set"
}

# --- boot / screenshot / measure / shutdown --------------------------------------------------------------------
# ISIM_SCOPE=1: everything the device starts on the host lives in one systemd --user slice (docs/native/RESUME.md)
SLICE=isim-$(systemd-escape "$(basename "$DEV")" 2>/dev/null || basename "$DEV").slice
scope_words() { # SCOPED: the words that start a program there, none without ISIM_SCOPE=1
	SCOPED=()
	[ "${ISIM_SCOPE:-0}" = 1 ] || return 0
	command -v systemd-run >/dev/null || die "ISIM_SCOPE=1 needs systemd-run"
	# v254+ expands $VARIABLES in the command line (the boot's `sh -c` has $?): not here
	local x=()
	! systemd-run --help 2>/dev/null | grep -q -- --expand-environment || x=(--expand-environment=no)
	SCOPED=(systemd-run --user --scope --quiet --collect "${x[@]}" --slice="$SLICE"
		-p MemoryAccounting=yes -p CPUAccounting=yes --)
}
scoped() { scope_words; exec "${SCOPED[@]}" "$@"; }
# darlingserver answers every Mach call and trap of the device's processes. Upstream it raises itself to nice -10 so a
# call does not queue behind the work of the very processes waiting for it (willi/darlingserver#20); a rootless
# holder cannot lower a nice value, so there it stays at 0 (the boot log's "failed to set darlingserver's nice
# value"). ISIM_SCOPE=1 gets the same through the cgroup, which needs no privilege: darlingserver moves into a scope
# of its own in the device's slice with CPU weight ISIM_DS_WEIGHT (default 1000 against the container's 100; nice -10
# is 9.3 times nice 0). The slice still freezes, thaws and reclaims as one.
ds_scope() {
	[ "${ISIM_SCOPE:-0}" = 1 ] && [ "${ISIM_DS_WEIGHT:-1000}" != 0 ] && command -v busctl > /dev/null || return 0
	local cg p c
	for _ in $(seq 200); do   # darlingserver starts with the container
		if cg=$(scope_cg); then
			for p in $(cat "$cg"/*/cgroup.procs 2> /dev/null); do
				read -r c 2> /dev/null < "/proc/$p/comm" || continue
				[ "$c" = darlingserver ] || continue
				if busctl --user call org.freedesktop.systemd1 /org/freedesktop/systemd1 org.freedesktop.systemd1.Manager \
					StartTransientUnit 'ssa(sv)a(sa(sv))' "isim-ds-$p.scope" fail 5 PIDs au 1 "$p" Slice s "$SLICE" \
					CPUWeight t "${ISIM_DS_WEIGHT:-1000}" CollectMode s inactive-or-failed CPUAccounting b true 0 > /dev/null; then
					step "darlingserver $p: its own scope, CPU weight ${ISIM_DS_WEIGHT:-1000}"
				fi
				return 0
			done
		fi
		sleep 0.05
	done
}
# mtlvk, the Linux side of Metal, for a device made with ISIM_METAL set (mkdev.py adds metalhostd then); it runs
# outside Darling and listens on the socket metalhostd's job names. Its pipeline cache and lowerings go into the
# device's data dir (ISIM_MTLVK_CACHE, keyed there by GPU driver and mtlvk build), so a golden carries them.
mtlvk_bin() { echo "${ISIM_MTLVK_BIN:-$X/linux/mtlvk/target/release/mtlvk}"; }
mtlvk_sock() { # the socket this device's metalhostd connects to
	python3 -I -c 'import plistlib,sys; print(plistlib.load(open(sys.argv[1],"rb"))["EnvironmentVariables"]["X86SIM_MTLVK_SOCKET"])' \
		"$DEV/LaunchDaemons/com.x86sim.metalhostd.plist"
}
# It runs under mtlvk-watch.sh, which starts it again when it ends while the phone runs. Both are in the device's slice,
# each in a scope of its own: a suspended phone gets no new mtlvk, and what ends mtlvk's scope (the kernel is out of
# memory) leaves the watch.
start_mtlvk() {
	stop_mtlvk
	grep -q X86SIM_MTLVK_SOCKET "$DEV/LaunchDaemons/com.x86sim.metalhostd.plist" 2>/dev/null || return 0
	local bin sock p= t0 cache=${ISIM_MTLVK_CACHE:-$DEV/data/var/isim/mtlvk}
	bin=$(mtlvk_bin)
	[ -x "$bin" ] || die "the device uses Metal but mtlvk is not built (step mtlvk, or ISIM_MTLVK_BIN)"
	sock=$(mtlvk_sock)
	mkdir -p "$W/run" "$W/runs"
	rm -f "$sock"
	# Mesa's own shader cache (NIR/ISA, under the pipeline cache) goes next to it, so a golden carries both
	local env=(MTLVK_CACHE_ROOT="$cache" MESA_SHADER_CACHE_DIR="$cache/mesa")
	[ "$cache" != 0 ] || env=(MTLVK_PIPELINE_CACHE=0)
	[ "${ISIM_MTLVK_EARLY:-0}" != 1 ] || env+=(MTLVK_EARLY_LISTEN=1)
	t0=$(date +%s.%N)
	scope_words
	"${SCOPED[@]}" setsid bash "$N/mtlvk-watch.sh" "$(realpath "$W")" "$DEV" "${DPREFIX:-$W/dprefix}" $$ "$bin" "$sock" \
		"${SCOPED[@]}" setsid env "${env[@]}" < /dev/null > "$W/runs/mtlvk.log" 2>&1 &
	echo "$! $sock" > "$W/run/mtlvk-watch.pid"
	for _ in $(seq 300); do [ -S "$sock" ] && break; sleep 0.05; done
	[ -S "$sock" ] || { stop_mtlvk; die "mtlvk did not listen on $sock (see $W/runs/mtlvk.log)"; }
	read -r p _ 2>/dev/null < "$W/run/mtlvk.pid" || true
	# systemd-run, setsid and env exec in turn, so the pid the watch wrote is mtlvk itself (setsid forks only for a
	# group leader)
	[ "$(readlink "/proc/$p/exe" 2>/dev/null)" = "$(realpath "$bin")" ] || echo "   (warning: pid $p is not mtlvk yet)"
	echo "   mtlvk pid $p on $sock, listening after $(python3 -I -c "import sys,time;print('%.2f' % (time.time() - float(sys.argv[1])))" "$t0") s (cache ${cache})"
}
# mtlvk_watch: the pid of this work dir's mtlvk-watch.sh; fails when none runs. The pid may be another process by now,
# such as another phone's watch, so the work dir it was given (the word after the script's name) has to be this one
mtlvk_watch() {
	local p c i
	read -r p _ 2>/dev/null < "$W/run/mtlvk-watch.pid" && mapfile -d '' -t c 2>/dev/null < "/proc/$p/cmdline" || return 1
	for i in "${!c[@]}"; do
		[ "${c[i]##*/}" = mtlvk-watch.sh ] || continue
		[ "${c[i + 1]-}" -ef "$W" ] && echo "$p"
		return
	done
	return 1
}
# the watch ends and mtlvk goes on; fails when there is none. First thing in whatever ends a phone: that is no reason
# for a new mtlvk. A suspended one takes the signal as it thaws, before anything else.
unwatch_mtlvk() { local p; p=$(mtlvk_watch) && kill "$p" 2>/dev/null; }
# is_mtlvk PID PROGRAM SOCKET: whether that is the mtlvk on this socket. They are the last two words of its command, also
# while systemd-run, setsid or env still stands in front, and after an update has replaced the program's file. A program
# given by a relative path, or by a link that leads elsewhere now, is known by what the process runs
is_mtlvk() {
	local c
	mapfile -d '' -t c 2>/dev/null < "/proc/$1/cmdline" && [ ${#c[@]} -ge 2 ] && [ "${c[-1]}" = "$3" ] || return 1
	[ "${c[-2]}" = "$2" ] || [ "${c[-2]}" -ef "$2" ] || [ "$(readlink "/proc/$1/exe" 2>/dev/null)" = "$2" ]
}
# stop the mtlvk this script started, never another phone's that has its pid by now; it quiesces on SIGTERM, writing
# its pipeline cache, so wait for it (at most 5 s)
stop_mtlvk() {
	local p bin sock=
	# not before its watch has ended: run/mtlvk.pid names the last one then
	for _ in $(seq 60); do unwatch_mtlvk || break; sleep 0.05; done
	! p=$(mtlvk_watch) || kill -KILL "$p" 2>/dev/null || true
	read -r _ sock 2>/dev/null < "$W/run/mtlvk-watch.pid" || true
	rm -f "$W/run/mtlvk-watch.pid" "$W/run/mtlvk.watch"
	if [ -f "$W/run/mtlvk.pid" ] && read -r p bin < "$W/run/mtlvk.pid"; then
		bin=${bin:-$(realpath "$(mtlvk_bin)")}
		[ -n "$sock" ] || sock=$(mtlvk_sock 2>/dev/null) || true   # a phone of v15 or before has no watch
		rm -f "$W/run/mtlvk.pid"   # before its end, so that no watch takes that for a crash
		if [ -n "$p" ] && is_mtlvk "$p" "$bin" "$sock"; then
			kill "$p" 2>/dev/null || true
			for _ in $(seq 50); do is_mtlvk "$p" "$bin" "$sock" || break; sleep 0.1; done
			! is_mtlvk "$p" "$bin" "$sock" || kill -KILL "$p" 2>/dev/null || true
		fi
	fi
	[ -z "$sock" ] || rm -f "$sock"   # mtlvk leaves it behind
}

# the render stack that draws this boot's pixels: a hash of the binaries `boot` runs (mtlvk, the Vulkan driver of
# ISIM_AGX_ICD or VK_DRIVER_FILES / VK_ICD_FILENAMES, simshim, metalhostd) plus native/plain. The device's icon store
# (drawn on the GPU by iconservicesagent) is kept only while the same stack boots it (mkdev.py --icons,
# docs/native/GOLDEN.md "Icon store")
render_id() {
	local f=("$(mtlvk_bin)" "$X/host/simshim/arm64/compat/libsimshim.dylib" "$X/host/metalhostd/arm64/metalhostd") j
	local icds=${VK_DRIVER_FILES:-}:${VK_ICD_FILENAMES:-}
	[ -z "${ISIM_AGX_ICD:-}" ] || f+=("$ISIM_AGX_ICD")
	for j in ${icds//:/ }; do
		f+=("$j" "$(python3 "$N/mkdev.py" --icd-library "$j" 2>/dev/null)")
	done
	echo "$(for j in "${f[@]}"; do [ ! -f "$j" ] || sha256sum < "$j"; done | sha256sum | cut -c1-16)-$([ -n "${ISIM_AGX_ICD:-}" ] && echo native || echo plain)"
}

do_boot() {
	[ -x "$W/bin/darling" ] || die "no holder (step holder)"
	[ -f "$DEV/boot.sh" ] || die "no device in $DEV (step device)"
	local T b n=2
	T=boot-$(date +%Y%m%d-%H%M%S)
	# a second boot in the same second (the tests): a name of its own that still sorts after the first (isim's last_boot
	# takes the last runs/boot-*.log), not a mv onto the first's prevlogs
	b=$T
	while [ -e "$W/runs/$T.log" ] || [ -e "$W/runs/$T-prevlogs" ]; do T=${b}x$n; n=$((n + 1)); done
	mkdir -p "$W/runs" "$W/run"
	# one container per holder: a parked (frozen) device of this work dir goes now, and a frozen darlingserver can't
	# answer the shutdown, so thaw it first
	unwatch_mtlvk || true
	thaw_prev
	"$W/bin/darling" shutdown >/dev/null 2>&1 || true
	[ ! -d "$DEV/data/var/log" ] || mv "$DEV/data/var/log" "$W/runs/$T-prevlogs"
	mkdir -p "$DEV/data/var/log"
	# a GPU-drawn icon store from another render stack goes, so this boot draws every icon itself (docs/native/GOLDEN.md)
	python3 "$N/mkdev.py" --icons "$(render_id)" "$DEV"
	panel_hz
	if [ -n "${ISIM_HZ:-}" ] && ! grep -Fqx "SIMFB_HZ=$ISIM_HZ" "$DEV/sim.env"; then
		step "display: $ISIM_HZ Hz (was $(sed -n 's/^SIMFB_HZ=//p' "$DEV/sim.env" | grep . || echo 60))"
		python3 "$N/mkdev.py" --refresh "$DEV"
	fi
	local ring_t= rt fw
	if [ -r "$DEV/sim.env" ]; then
		# CoreSpotlight loads localized strings by absolute host path. Without them the
		# first typed character in Spotlight creates a nil suggestion and aborts.
		rt=$(sed -n 's|^SIMULATOR_ROOT=||p' "$DEV/sim.env")
		fw=${DPREFIX:-$W/dprefix}/System/Library/Frameworks/CoreSpotlight.framework
		if [ -n "$rt" ] && { [ -L "$fw" ] || [ ! -e "$fw" ]; }; then
			mkdir -p "${fw%/*}"
			ln -sfnT "$rt/System/Library/Frameworks/CoreSpotlight.framework" "$fw"
		fi
		ring_t=$(sed -n 's|^SIMFB_RING=||p' "$DEV/sim.env" | head -1)
		ring_t=${ring_t#/Volumes/SystemRoot}
	fi
	rm -f "$DEV/simfb.ring"* "$DEV/simfb.dmabuf.sock"
	if [ -n "$ring_t" ] && [ "${ring_t#/run/user/}" != "$ring_t" -o "${ring_t#/dev/shm/}" != "$ring_t" ]; then
		rm -f "${ring_t}"*
		ln -sfn "$ring_t" "$DEV/simfb.ring"
	fi
	# stable in-sim paths: this device at /opt/isim/dev and its runtime at /opt/isim/RuntimeRoot (mkdev.py ISIM_STABLE)
	if [ -f "$DEV/.isim-stable" ]; then
		"$W/bin/darling" --bind-dev "$(sed -n 1p "$DEV/.isim-stable")" "$(sed -n 2p "$DEV/.isim-stable")" \
			|| die "could not bind the device at /opt/isim/dev"
	fi
	socket_links_check
	local slow
	slow=$(native_helpers) || slow=
	[ -z "$slow" ] || echo "   warning: $slow" >&2 || :   # stderr may be closed
	cores_ask   # mtlvk and every process of the phone inherit it
	start_mtlvk
	step "boot: $DEV (log $W/runs/$T.log)"
	local t0b t1b
	t0b=$(date +%s.%N)
	echo "$t0b" > "$W/runs/$T.t0"
	# with ISIM_SCOPE=1 the container (darlingserver and every sim process descend from this darling shell) goes
	# into $SLICE
	# ISIM_KSM=1: every process of the container may have its identical pages merged (lean/ksm.py; host ksmd)
	local ksm=
	[ "${ISIM_KSM:-0}" != 1 ] || ksm="python3 '$N/lean/ksm.py' exec"
	(scoped setsid -f sh -c "timeout ${ISIM_BOOT_TIMEOUT:-0} $ksm '$W/bin/darling' shell '/Volumes/SystemRoot$DEV/boot.sh' > '$W/runs/$T.log' 2>&1; echo rc=\$? >> '$W/runs/$T.log'") < /dev/null > /dev/null 2>&1
	ds_scope
	realpath "$DEV" > "$W/run/device"
	rm -f "$W/run/frame.t" "$W/run/home.t"
	for _ in $(seq 1200); do [ -e "$DEV/simfb.ring" ] && break; sleep 0.25; done
	t1b=$(date +%s.%N)
	echo "$t1b" > "$W/run/frame.t"
	[ -e "$DEV/simfb.ring" ] || die "no framebuffer after 300 s; see $W/runs/$T.log and $DEV/data/var/log/"
	echo "   first frame after $(python3 -I -c "print(round($t1b - $t0b, 2))") s; home screen: tools/native/build.sh screenshot"
}
do_home() {
	local log=$DEV/data/var/log/com.apple.backboardd.log t0 th
	t0=$(cat "$(ls -t "$W"/runs/boot-*.t0 2>/dev/null | head -1)" 2>/dev/null) || die "no boot to wait for (step boot)"
	for _ in $(seq $(( ${ISIM_HOME_WAIT:-600} * 4 ))); do grep -q "Dismissing boot logo" "$log" 2>/dev/null && break; sleep 0.25; done
	grep -q "Dismissing boot logo" "$log" 2>/dev/null || die "no home screen after ${ISIM_HOME_WAIT:-600} s; see $log"
	th=$(date +%s.%N)
	echo "$th" > "$W/run/home.t"
	echo "   home after $(python3 -I -c "print(round($th - $t0, 2))") s"
	# half a minute on, the start's own work is done. Not when another boot has begun by then: what its phone starts from
	# would go back to 0, and all of that phone with it; its own `home` does this
	(sleep 30; [ "$(cat "$(ls -t "$W"/runs/boot-*.t0 | head -1)")" != "$t0" ] ||
		cores_rest "${DPREFIX:-$W/dprefix}") < /dev/null > /dev/null 2>&1 &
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
# the slice of the device this work dir booted last ($W/run/device), thawed if it is frozen (parked)
thaw_prev() {
	local prev sl
	[ -r "$W/run/device" ] && read -r prev < "$W/run/device" || return 0
	sl=isim-$(systemd-escape "$(basename "$prev")" 2>/dev/null || basename "$prev").slice
	[ "$(systemctl --user show -p FreezerState --value "$sl" 2>/dev/null)" != frozen ] || systemctl --user thaw "$sl" || true
}
# at a boot: says so if no folder is left for the phone's links to sockets (drop_socket_links, below). Darling takes the
# first of these names that is free or the user's own folder; without one, only sockets with short paths work
socket_links_check() {
	local f
	for f in /tmp/.x86sim-afu-{0..15}; do
		if [ ! -L "$f" ] && { [ ! -e "$f" ] || { [ -d "$f" ] && [ -O "$f" ]; }; }; then return 0; fi
	done
	echo "   warning: none of /tmp/.x86sim-afu-0 to -15 can be used, other users have them. This phone's services with long socket paths won't work. Have one removed, then start the phone again" >&2
}
# drop_socket_links PREFIX: Darling reaches a socket whose path is too long for Linux through a short link to its directory
# in /tmp/.x86sim-afu-<0 to 15>, the first of them that is this user's, and removes none (libsystem_kernel's duct.c). So a
# stop removes those to its own prefix, once that container's darlingserver is gone; the next boot makes what it needs.
# Other links stay: those phones may run. Up to v15 all users shared /tmp/.x86sim-afu, and it still has links of theirs.
# Another user may have made a folder of such a name, and can put something else in its place at any time. So each is
# opened once, not through a link, and all the rest goes through the open folder; only the user's own links go. rm and find
# would look its path up again (the launcher's container.rs does the same as here). python3 starts in /, as it takes modules from the folder it starts in.
drop_socket_links() {
	local p=${1%/} real s i
	real=$(realpath -e "$p" 2>/dev/null) || return 0
	for i in {1..50}; do
		for s in /proc/[0-9]*; do ! is_server "${s#/proc/}" "$p" || { sleep 0.1; continue 2; }; done
		(cd / && python3 - "$p" "$real") <<-'EOF' || echo "   python3 failed: the links of this phone in /tmp/.x86sim-afu* stay" >&2
			import os, sys
			ours = tuple(d + "/" for d in sys.argv[1:])
			for n in ("", *(f"-{i}" for i in range(16))):
			    try:
			        folder = os.open("/tmp/.x86sim-afu" + n, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
			    except OSError:
			        continue  # there is none, it is another user's, or something else has its name
			    try:
			        # Darling puts none of this user's links into another user's numbered folder
			        names = os.listdir(folder) if not n or os.fstat(folder).st_uid == os.geteuid() else []
			    except OSError:
			        names = []  # its owner has just removed it
			    for name in names:
			        try:
			            mine = os.lstat(name, dir_fd=folder).st_uid == os.geteuid()
			            if mine and (os.readlink(name, dir_fd=folder) + "/").startswith(ours):
			                os.unlink(name, dir_fd=folder)
			        except OSError:
			            pass  # no link, or gone meanwhile
			    os.close(folder)
		EOF
		return 0
	done
}
do_shutdown() {
	unwatch_mtlvk || true
	# a frozen darlingserver can't answer the shutdown: thaw first
	if [ "$(scope_prop FreezerState)" = frozen ]; then systemctl --user thaw "$SLICE" || true; fi
	thaw_prev
	# nothing running is fine (run.sh starts with a shutdown)
	"$W/bin/darling" shutdown || true
	rm -f "$W/run/device" "$DEV/simfb.dmabuf.sock"
	if [ -L "$DEV/simfb.ring" ]; then
		local rt=$(readlink "$DEV/simfb.ring" 2>/dev/null || true)
		case "$rt" in /run/user/*|/dev/shm/*) rm -f "${rt}"* ;; esac
	fi
	stop_mtlvk
	# last, as it may wait: a phone that is booted again meanwhile keeps its files and its mtlvk
	drop_socket_links "${DPREFIX:-$W/dprefix}"
}

# --- golden ----------------------------------------------------------------------------------------------------
# Make $W/golden/<key> from a cold boot of a fresh device with the current ISIM_JOBSET/ISIM_METAL/ISIM_PARK
# (docs/native/GOLDEN.md): boot, wait for home and for the first-boot work to settle (icon store, RenderBox/Metal
# pipelines, migration), stop, strip logs/runtime state, record the files that hold the UDID. `device` then seeds
# every new device of that key from it.
golden_snapshot() {
	python3 -I -c 'import sys; sys.path.insert(0, sys.argv[1]); import mkdev; s = mkdev.SCALE
sys.exit(0 if mkdev.has_snapshot(sys.argv[2], 1206 * s // 3, 2622 * s // 3) else 1)' "$N" "$1"
}
# total CPU ticks of the MTLCompilerService processes (empty when there are none)
mtlc_cpu() {
	local f t=0 n=0
	for f in /proc/[0-9]*/cmdline; do
		grep -qs MTLCompilerService "$f" || continue
		set -- $(cut -d" " -f14,15 "${f%/cmdline}/stat" 2>/dev/null) && [ $# -eq 2 ] || continue
		t=$((t + $1 + $2)) n=$((n + 1))
	done
	[ $n -eq 0 ] || echo "$n:$t"
}
do_golden() {
	local set=${ISIM_JOBSET:-lean} key G tmp ts last= now same=0 udid cpu lastcpu=
	key=$(python3 "$N/mkdev.py" --runtime "$W/rt" --golden-key "$set")
	G=$W/golden/$key tmp=$W/golden/$key.tmp
	step "golden: $G ($set)"
	mkdir -p "$W/golden"
	rm -rf "$tmp"
	# ISIM_GOLDEN_UPTIME_ADD (default 600; 0: off): simshim adds that much to PosterBoard's systemUptime in this boot
	# only, so its 600 s boot-window deferral cannot hold the wallpaper snapshot back after a recent host reboot
	ISIM_GOLDEN=0 ISIM_DEVICE=$tmp ISIM_SIMENV_SIMULATOR_ISIM_UPTIME_ADD=${ISIM_GOLDEN_UPTIME_ADD:-600} "$0" shutdown device boot home
	# settled: the data dir stopped growing and the MTLCompilerServices stopped compiling (their CPU time is flat) for
	# 10 s, at most ISIM_GOLDEN_WAIT s (each poster extension has its own MTLCompilerService, which only exits after
	# simshim's idle time, ISIM_MTLC_IDLE: settling on none left would add that to every golden);
	# when PosterBoard runs for the wallpaper snapshot (lean's wallpaper_once), also until the snapshot exists:
	# PosterBoard defers its snapshot prewarm while the uptime is within its 600 s boot window, so on a freshly
	# booted host this can take until 10 min of host uptime
	local snap=:
	[ ! -f "$tmp/LaunchDaemons/com.apple.PosterBoard.plist" ] || snap=golden_snapshot
	ts=$(date +%s)
	while [ $(( $(date +%s) - ts )) -lt "${ISIM_GOLDEN_WAIT:-900}" ]; do
		sleep 2
		now=$(du -s --apparent-size "$tmp/data" 2>/dev/null | cut -f1)
		cpu=$(mtlc_cpu)
		if [ "$now" = "$last" ] && [ "$cpu" = "$lastcpu" ] && "$snap" "$tmp/data"; then
			same=$((same + 2)); [ $same -lt 10 ] || break
		else
			same=0
		fi
		last=$now lastcpu=$cpu
	done
	echo "   settled $(( $(date +%s) - ts )) s after home"
	[ "$snap" = : ] || golden_snapshot "$tmp/data" || echo "   (warning: no wallpaper snapshot yet; lean devices seeded from this run PosterBoard again)"
	ISIM_DEVICE=$tmp "$0" shutdown
	sync
	udid=$(sed -n 2p "$tmp/golden.key")
	(cd "$tmp/data" && rm -rf var/log tmp var/run Library/Logs var/db/diagnostics var/db/uuidtext && find . -name '*.lock' -delete)
	python3 -I - "$tmp" "$udid" "$(cat "$W/run/home.t")" "$(cat "$(ls -t "$W"/runs/boot-*.t0 | head -1)")" <<-'EOF'
	import json, os, sys, time
	tmp, udid, th, t0 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
	files, u = [], udid.encode()
	for d, _, fs in os.walk(os.path.join(tmp, "data")):
	    for f in fs:
	        p = os.path.join(d, f)
	        try:
	            if not os.path.islink(p) and u in open(p, "rb").read():
	                files.append(os.path.relpath(p, os.path.join(tmp, "data")))
	        except OSError:
	            pass
	json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "udid": udid, "udid_files": files,
	           "home_s": round(th - t0, 2)}, open(os.path.join(tmp, "meta.json"), "w"), indent=1)
	print("   %d files hold the UDID" % len(files))
	EOF
	rm -rf "$tmp/LaunchDaemons" "$tmp"/simfb.ring* "$tmp/framebuffer.bgra" "$tmp/mtlvk.sock" \
		"$W/rt/System/Library/LaunchAngels/.isim-"*"-$(basename "$tmp")"
	rm -rf "$G"
	mv "$tmp" "$G"
	echo "   golden $G: $(du -sh "$G/data" | cut -f1)"
}

# --- suspend / resume (ISIM_SCOPE=1 boots) -----------------------------------------------------------------------
scope_prop() { systemctl --user show -p "$1" --value "$SLICE" 2>/dev/null || true; }
scope_cg() {
	local cg
	cg=$(scope_prop ControlGroup)
	[ -n "$cg" ] && [ -d "/sys/fs/cgroup$cg" ] || return 1
	echo "/sys/fs/cgroup$cg"
}
scope_mem() {
	python3 -I - "$1" <<-'EOF'
	import os, sys
	cg = sys.argv[1]
	def rd(f):
	    try:
	        return open(os.path.join(cg, f)).read()
	    except OSError:
	        return ""
	st = dict(l.split() for l in rd("memory.stat").splitlines() if l.count(" ") == 1)
	mb = lambda v: "%.0f MB" % (int(v or 0) / 1048576)
	print("   memory %s (anon %s, file %s, shmem %s), swapped %s, zswap %s; %s threads; %s" % (
	    mb(rd("memory.current").strip()), mb(st.get("anon")), mb(st.get("file")), mb(st.get("shmem")),
	    mb(rd("memory.swap.current").strip()), mb(st.get("zswap")),
	    sum(len(open(os.path.join(d, "cgroup.threads")).read().split()) for d, _, _ in os.walk(cg)),
	    " ".join(l for l in rd("cgroup.events").splitlines() if l.startswith("frozen"))))
	EOF
}
do_scope() {
	local cg
	cg=$(scope_cg) || die "no $SLICE (boot with ISIM_SCOPE=1)"
	step "scope: $SLICE ($(scope_prop ActiveState), $(scope_prop FreezerState)) $cg"
	scope_mem "$cg"
}
do_suspend() {
	local cg t a b want
	cg=$(scope_cg) || die "no $SLICE to suspend (boot with ISIM_SCOPE=1)"
	step "suspend: $SLICE"
	scope_mem "$cg"
	a=${EPOCHREALTIME/[.,]/}
	systemctl --user freeze "$SLICE" || die "freeze failed (tools/native/check-freeze.sh)"
	b=${EPOCHREALTIME/[.,]/}
	echo "   frozen in $(((b - a) / 1000)) ms"
	if [ -n "${ISIM_RECLAIM:-}" ]; then
		[ -w "$cg/memory.reclaim" ] || die "no writable $cg/memory.reclaim (kernel >= 5.19 and a delegated memory controller)"
		want=$ISIM_RECLAIM
		case $want in all|max) want=$(cat "$cg/memory.current") ;; esac
		a=$(date +%s.%N)
		# EAGAIN when less than asked could be reclaimed: fine, report what is left
		echo "$want" > "$cg/memory.reclaim" 2>/dev/null || true
		b=$(date +%s.%N)
		echo "   reclaim $ISIM_RECLAIM took $(python3 -I -c "print(round($b - $a, 2))") s"
		scope_mem "$cg"
	fi
}
do_resume() {
	local cg a b
	cg=$(scope_cg) || die "no $SLICE to resume"
	step "resume: $SLICE"
	a=${EPOCHREALTIME/[.,]/}
	systemctl --user thaw "$SLICE" || die "thaw failed"
	while grep -q '^frozen 1' "$cg/cgroup.events" 2>/dev/null; do sleep 0.002; done
	b=${EPOCHREALTIME/[.,]/}
	echo "   thawed in $(((b - a) / 1000)) ms"
	scope_mem "$cg"
}

STEPS=("$@")
[ ${#STEPS[@]} -gt 0 ] || STEPS=(fetch darling install holder mtlvk launcher runtime device)
for s in "${STEPS[@]}"; do
	case $s in
	fetch|darling|install|holder|shims|mtlvk|viewer|launcher|runtime|device|boot|home|screenshot|measure|shutdown|golden|suspend|resume|scope|view) "do_$s" ;;
	*) die "unknown step $s (see the header of $0)" ;;
	esac
done
step "done"

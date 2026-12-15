#!/usr/bin/env bash
# isim native: the iOS developer toolchain, idempotent (safe to re-run), on aarch64 or x86_64 Linux:
#   Swift 6.4.3 (swift.org Ubuntu 26.04 build for this arch, plus the Arch compat fixes below)
#   xtool 2.0.0-beta.2 (AppImage, extracted: no FUSE)
#   the Darwin SDK that xtool builds from Xcode_27.3.xip (iPhoneOS/iPhoneSimulator/MacOSX 27.3)
#   a SwiftPM swift-sdk bundle "darwin" over it, for plain `swift build --swift-sdk arm64-apple-ios-simulator`
# Everything goes under $ISIM_TC (default $ISIM_WORK/toolchain, ISIM_WORK default ~/isim-native). No sudo, no
# package installs. The one write outside it: ~/.config/xtool -> $ISIM_TC/home/.config/xtool (a symlink; xtool finds
# its SDK through the passwd home and ignores $HOME).
#
# usage: tools/native/toolchain.sh            install whatever is missing, write $ISIM_TC/env.sh
#        tools/native/toolchain.sh verify     also build tools/native/apps/hello for the simulator
#        . $ISIM_TC/env.sh                    then: xtool dev build --triple arm64-apple-ios-simulator
# Environment: XIP (default $ISIM_TC/Xcode_27.3.xip, else ~/Downloads/Xcode_27.3.xip), ISIM_TC, ISIM_WORK.
# (Reproduces m3's /var/tmp/isim/toolchain/setup.sh, made arch-generic.)
set -euo pipefail

N=$(cd "$(dirname "$0")" && pwd)
T=${ISIM_TC:-${ISIM_WORK:-$HOME/isim-native}/toolchain}
ARCH=$(uname -m)
SWIFT_VER=6.4.3
SWIFT_TAG=swift-$SWIFT_VER-RELEASE
XTOOL_VER=2.0.0-beta.2
UBUNTU_SUITE=resolute   # 26.04, the distro the Swift tarball is built for
case $ARCH in
aarch64|arm64)
	ARCH=aarch64
	SWIFT_TGZ=$SWIFT_TAG-ubuntu26.04-aarch64.tar.gz
	SWIFT_URL=https://download.swift.org/swift-$SWIFT_VER-release/ubuntu2604-aarch64/$SWIFT_TAG/$SWIFT_TGZ
	UBUNTU=http://ports.ubuntu.com/ubuntu-ports DEBARCH=arm64 MULTIARCH=aarch64-linux-gnu ;;
x86_64)
	SWIFT_TGZ=$SWIFT_TAG-ubuntu26.04.tar.gz
	SWIFT_URL=https://download.swift.org/swift-$SWIFT_VER-release/ubuntu2604/$SWIFT_TAG/$SWIFT_TGZ
	UBUNTU=http://archive.ubuntu.com/ubuntu DEBARCH=amd64 MULTIARCH=x86_64-linux-gnu ;;
*) echo "toolchain.sh: unsupported arch $ARCH" >&2; exit 1 ;;
esac
XTOOL_URL=https://github.com/xtool-org/xtool/releases/download/$XTOOL_VER/xtool-$ARCH.AppImage
ALARM_MIRROR=http://mirror.archlinuxarm.org/aarch64
if [ -z "${XIP:-}" ]; then
	XIP=$T/Xcode_27.3.xip
	[ -s "$XIP" ] || [ ! -s "$HOME/Downloads/Xcode_27.3.xip" ] || XIP=$HOME/Downloads/Xcode_27.3.xip
fi

say() { printf '==> %s\n' "$*"; }
fetch() { # url out: skipped when out exists; resumable via out.part, retried
	local i
	[ -s "$2" ] && return 0
	for i in 1 2 3 4 5 6; do
		curl -fsSL --retry 3 --speed-limit 1024 --speed-time 60 -C - -o "$2.part" "$1" && { mv "$2.part" "$2"; return 0; }
		sleep 3
	done
	return 1
}

mkdir -p "$T"/{dl,bin,home,tmp}
S=$T/swift-$SWIFT_VER

# --- environment -----------------------------------------------------------------------------------------------
cat > "$T/env.sh" <<EOF
# source this: isolated Swift + xtool environment (no writes to the real \$HOME; tools/native/toolchain.sh)
export ISIM_TC=$T
export HOME=\$ISIM_TC/home
export XDG_CACHE_HOME=\$HOME/.cache XDG_CONFIG_HOME=\$HOME/.config XDG_DATA_HOME=\$HOME/.local/share XDG_STATE_HOME=\$HOME/.local/state
export PATH=\$ISIM_TC/bin:\$ISIM_TC/swift-$SWIFT_VER/usr/bin:\$PATH
export SWIFT_BACKTRACE=enable=no   # 16K pages: the runtime cannot mprotect its backtracer config; silences warnings
export APPIMAGE_EXTRACT_AND_RUN=1
export TMPDIR=\$ISIM_TC/tmp
EOF

# --- Swift -----------------------------------------------------------------------------------------------------
if [ ! -x "$S/usr/bin/swift-frontend" ]; then
	say "Swift $SWIFT_VER ($ARCH): download + verify"
	fetch "$SWIFT_URL" "$T/dl/$SWIFT_TGZ"
	fetch "$SWIFT_URL.sig" "$T/dl/$SWIFT_TGZ.sig"
	export GNUPGHOME=$T/gnupg
	mkdir -p -m700 "$GNUPGHOME"
	curl -fsSL https://swift.org/keys/all-keys.asc | gpg -q --import 2>/dev/null || true
	gpg -q --verify "$T/dl/$SWIFT_TGZ.sig" "$T/dl/$SWIFT_TGZ"
	rm -rf "$S.partial"
	mkdir -p "$S.partial"
	nice -n 19 tar -xzf "$T/dl/$SWIFT_TGZ" -C "$S.partial" --strip-components=1
	mv "$S.partial" "$S"
fi

# Arch compat: the Ubuntu build wants Debian's libncurses.so.6 / libtinfo.so.6 / libform / libpanel (versioned
# NCURSES6_* symbols, which Arch's ncursesw lacks) and libedit.so.2 (Arch ships .so.0). Bundle Ubuntu's copies.
C=$S/usr/lib/compat-ubuntu
if [ ! -e "$C/libedit.so.2" ]; then
	say "Swift: bundling Ubuntu ncurses/libedit"
	d=$T/tmp/debs
	rm -rf "$d"
	mkdir -p "$d/x" "$C"
	curl -fsSL "$UBUNTU/dists/$UBUNTU_SUITE/main/binary-$DEBARCH/Packages.xz" | xz -d > "$d/Packages"
	for p in libncurses6 libtinfo6 libedit2; do
		read -r fn sha < <(awk -v p="$p" '/^Package: /{f=($2==p)} f&&/^Filename:/{fn=$2} f&&/^SHA256:/{print fn, $2; exit}' "$d/Packages")
		fetch "$UBUNTU/$fn" "$d/$p.deb"
		echo "$sha  $d/$p.deb" | sha256sum -c --quiet
		bsdtar -xOf "$d/$p.deb" 'data.tar*' | bsdtar -xf - -C "$d/x"
	done
	for l in libncurses.so.6 libform.so.6 libpanel.so.6 libmenu.so.6 libtinfo.so.6 libedit.so.2; do
		cp -L "$d/x/usr/lib/$MULTIARCH/$l" "$C/$l"
	done
	rm -rf "$d"
fi
for l in libncurses.so.6 libform.so.6 libpanel.so.6 libtinfo.so.6 libedit.so.2; do
	ln -sfn "compat-ubuntu/$l" "$S/usr/lib/$l"                       # RUNPATH of clang/lldb: $ORIGIN/../lib
	ln -sfn "../../compat-ubuntu/$l" "$S/usr/lib/swift/linux/$l"     # RUNPATH of swift tools: $ORIGIN/../lib/swift/linux
done
# swift-build-tool (llbuild CLI) has no RUNPATH: wrap it
if [ ! -e "$S/usr/bin/swift-build-tool.ubuntu" ]; then
	mv "$S/usr/bin/swift-build-tool" "$S/usr/bin/swift-build-tool.ubuntu"
	cat > "$S/usr/bin/swift-build-tool" <<'EOF'
#!/bin/sh
# Arch compat: the Ubuntu build has no RUNPATH; load the bundled Ubuntu ncurses/tinfo
d=$(dirname "$(readlink -f "$0")")
LD_LIBRARY_PATH="$d/../lib/compat-ubuntu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec "$d/swift-build-tool.ubuntu" "$@"
EOF
	chmod +x "$S/usr/bin/swift-build-tool"
fi

# --- zip/unzip (xtool --ipa needs zip) -------------------------------------------------------------------------
if ! command -v zip >/dev/null || ! command -v unzip >/dev/null; then
	if [ ! -x "$T/bin/zip" ] || [ ! -x "$T/bin/unzip" ]; then
		[ "$ARCH" = aarch64 ] || { echo "toolchain.sh: install zip and unzip (only xtool --ipa needs them)" >&2; exit 1; }
		say "zip/unzip from the Arch Linux ARM repo (extracted, not installed)"
		d=$T/tmp/alarm
		rm -rf "$d"
		mkdir -p "$d"
		curl -fsSL -o "$d/extra.db" "$ALARM_MIRROR/extra/extra.db"
		for n in zip unzip; do
			p=$(bsdtar -tf "$d/extra.db" | grep -E "^$n-[0-9][^/]*/$" | head -1 | tr -d /)
			fn=$(bsdtar -xOf "$d/extra.db" "$p/desc" | awk '/%FILENAME%/{getline;print}')
			sha=$(bsdtar -xOf "$d/extra.db" "$p/desc" | awk '/%SHA256SUM%/{getline;print}')
			fetch "$ALARM_MIRROR/extra/$fn" "$d/$fn"
			echo "$sha  $d/$fn" | sha256sum -c --quiet
			bsdtar -xf "$d/$fn" -C "$d" "usr/bin/$n"
			install -m755 "$d/usr/bin/$n" "$T/bin/$n"
		done
		rm -rf "$d"
	fi
fi

# --- xtool -----------------------------------------------------------------------------------------------------
X=$T/xtool-$XTOOL_VER
if [ ! -x "$X/usr/bin/xtool" ]; then
	say "xtool $XTOOL_VER ($ARCH)"
	a=$T/dl/xtool-$XTOOL_VER-$ARCH.AppImage
	fetch "$XTOOL_URL" "$a"
	chmod +x "$a"
	rm -rf "$T/tmp/xt"
	mkdir -p "$T/tmp/xt"
	(cd "$T/tmp/xt" && "$a" --appimage-extract > /dev/null)
	rm -rf "$X"
	mv "$T/tmp/xt/squashfs-root" "$X"
	rm -rf "$T/tmp/xt"
fi
ln -sfn "../xtool-$XTOOL_VER/AppRun" "$T/bin/xtool"

# shellcheck disable=SC1091
. "$T/env.sh"

# --- Darwin SDK ------------------------------------------------------------------------------------------------
REALHOME=$(getent passwd "$(id -u)" | cut -d: -f6)
mkdir -p "$HOME/.config/xtool" "$REALHOME/.config"
if [ -L "$REALHOME/.config/xtool" ]; then
	ln -sfn "$HOME/.config/xtool" "$REALHOME/.config/xtool"
elif [ -e "$REALHOME/.config/xtool" ]; then
	echo "toolchain.sh: $REALHOME/.config/xtool exists and is not our symlink; move it aside first" >&2
	exit 1
else
	ln -s "$HOME/.config/xtool" "$REALHOME/.config/xtool"
fi
if ! xtool sdk status 2>/dev/null | grep -q "is installed"; then
	[ -s "$XIP" ] || { echo "toolchain.sh: $XIP missing (Xcode_27.3.xip; set XIP=...)" >&2; exit 1; }
	say "Darwin SDK from $XIP (xtool sdk install; also fetches the darwin-tools toolset and OpenAppleMacros)"
	nice -n 19 xtool sdk install "$XIP" | tr '\r' '\n' | grep -vE '%$' || true
fi
xtool sdk status

# --- SwiftPM swift-sdk bundle over xtool's SDK -----------------------------------------------------------------
XS=$HOME/.config/xtool/darwin.xtoolsdk
B=$XDG_CONFIG_HOME/swiftpm/swift-sdks/isim-darwin.artifactbundle
mkdir -p "$B"
ln -sfn "$XS/Xcode.app/Contents/Developer" "$B/Developer"
ln -sfn "$XS/toolset" "$B/toolset"
cat > "$B/info.json" <<'EOF'
{ "schemaVersion": "1.0",
  "artifacts": { "darwin": { "type": "swiftSDK", "version": "27.3",
    "variants": [ { "path": ".", "supportedTriples": ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] } ] } } }
EOF
cat > "$B/toolset.json" <<'EOF'
{ "schemaVersion": "1.0", "rootPath": "toolset/bin",
  "linker": { "path": "ld64.lld" }, "librarian": { "path": "llvm-lib" },
  "swiftCompiler": { "extraCLIOptions": ["-Xfrontend", "-enable-cross-import-overlays", "-use-ld=lld"] } }
EOF
# XCTest.framework / Testing.framework live in <Platform>/Developer/Library/Frameworks, outside the SDK
for P in iPhoneOS iPhoneSimulator MacOSX; do
	F=$B/Developer/Platforms/$P.platform/Developer/Library/Frameworks
	cat > "$B/toolset-$P.json" <<EOF
{ "schemaVersion": "1.0",
  "swiftCompiler": { "extraCLIOptions": ["-F", "$F"] },
  "cCompiler": { "extraCLIOptions": ["-F", "$F"] },
  "cxxCompiler": { "extraCLIOptions": ["-F", "$F"] },
  "linker": { "extraCLIOptions": ["-F", "$F"] } }
EOF
done
python3 - "$B" <<'PY'
import json, sys
b = sys.argv[1]
def t(p):
    d = f"Developer/Platforms/{p}.platform/Developer"
    return {"sdkRootPath": f"{d}/SDKs/{p}.sdk",
            "includeSearchPaths": [f"{d}/usr/lib"], "librarySearchPaths": [f"{d}/usr/lib"],
            "swiftResourcesPath": "Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift",
            "swiftStaticResourcesPath": "Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift_static",
            "toolsetPaths": ["toolset.json", f"toolset-{p}.json"]}
j = {"schemaVersion": "4.0", "targetTriples": {
    "arm64-apple-ios": t("iPhoneOS"),
    "arm64-apple-ios-simulator": t("iPhoneSimulator"),
    "x86_64-apple-ios-simulator": t("iPhoneSimulator"),
    "arm64-apple-macosx": t("MacOSX"),
    "x86_64-apple-macosx": t("MacOSX")}}
json.dump(j, open(b + "/swift-sdk.json", "w"), indent=2)
PY

swift --version 2>&1 | head -1
xtool --version
echo "toolchain: . $T/env.sh"

# --- verify ----------------------------------------------------------------------------------------------------
if [ "${1:-}" = verify ]; then
	say "verify: tools/native/apps/hello for arm64-apple-ios-simulator"
	cd "$N/apps/hello"
	nice -n 19 xtool dev build --triple arm64-apple-ios-simulator 2>&1 | tr '\r' '\n' | grep -E 'error|warning: |Wrote' | tail -5
	f=xtool/Hello.app/Hello
	[ -f "$f" ] || { echo "toolchain.sh: no $PWD/$f" >&2; exit 1; }
	llvm-objdump --macho --private-headers "$f" | grep -m1 -A4 LC_BUILD_VERSION
	say "verify OK: $PWD/xtool/Hello.app"
fi

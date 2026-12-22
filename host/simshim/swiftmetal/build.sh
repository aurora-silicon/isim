#!/bin/bash
# x86Sim: build libswiftMetal_x86sim.dylib, the part of Swift's Metal overlay (libswiftMetal) that a device SDK has and
# the iOS simulator runtime's lacks (the MTL4 / MTLTensor functions and a few more: mtl4_overlay.swift), for the arm64
# iOS simulator, on Linux with a swift.org toolchain and Xcode's SDKs (tests/metal/native/mtl4.md "Swift overlay").
#   host/simshim/swiftmetal/build.sh <out.dylib>
# The dylib re-exports the runtime's /usr/lib/swift/libswiftMetal.dylib, so an app whose load command for that is
# replaced by this dylib (install name @rpath/libswiftMetal_x86sim.dylib) still finds the rest of the overlay.
# How: the Swift is compiled as the module Metal over the Metal clang module, against iPhoneOS.sdk (the simulator SDK's
# MTL4 headers are empty stubs), for arm64-apple-ios26.0. The objects' LC_BUILD_VERSION is then retagged to the iOS
# simulator (as the launcher's devapp.rs retags device apps; the code is the same arm64 code) and linked against
# iPhoneSimulator.sdk, whose libswiftMetal.tbd is the runtime's (ld64.lld signs the result ad hoc).
# Checks: it exports exactly the overlay symbols iPhoneOS.sdk's libswiftMetal.tbd has and iPhoneSimulator.sdk's lacks;
# it imports no Metal class (MTL4 and MTLTensor classes are libsimshim's, not the runtime Metal's) and nothing from
# libsimshim.
# Env: XCODE_DEVELOPER  Xcode.app/Contents/Developer with both SDKs and XcodeDefault.xctoolchain/usr/lib/swift
#                       (default: xtool's darwin.xtoolsdk, under $ISIM_TC/home or $HOME)
#      ISIM_TC          a toolchain dir whose env.sh puts swiftc on PATH (default ~/isim-native/toolchain; used only
#                       when swiftc is not on PATH)
#      LD64_LLD         ld64.lld, 23 or later (default: xtool's toolset, else the one on PATH; the swift.org
#                       toolchain's own LLD 21 refuses the iOS simulator platform)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build.sh <out.dylib>}
case $out in /*) ;; *) out=$PWD/$out ;; esac
tc=${ISIM_TC:-$HOME/isim-native/toolchain}
xt=.config/xtool/darwin.xtoolsdk/Xcode.app/Contents/Developer
dev=${XCODE_DEVELOPER:-}
if [ -z "$dev" ]; then
	for d in "$tc/home/$xt" "$HOME/$xt"; do [ -d "$d" ] && { dev=$d; break; }; done
fi
[ -n "$dev" ] && [ -d "$dev/Platforms" ] || { echo "swiftmetal: no Xcode Developer dir (XCODE_DEVELOPER)" >&2; exit 2; }
ios=$dev/Platforms/iPhoneOS.platform/Developer/SDKs/iPhoneOS.sdk
sim=$dev/Platforms/iPhoneSimulator.platform/Developer/SDKs/iPhoneSimulator.sdk
res=$dev/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift
for p in "$ios/usr/lib/swift/libswiftMetal.tbd" "$sim/usr/lib/swift/libswiftMetal.tbd" "$res/iphonesimulator"; do
	[ -e "$p" ] || { echo "swiftmetal: missing $p" >&2; exit 2; }
done
lld=${LD64_LLD:-}
[ -n "$lld" ] || { [ -x "$dev/../../../toolset/bin/ld64.lld" ] && lld=$dev/../../../toolset/bin/ld64.lld; } || lld=$(command -v ld64.lld || true)
[ -n "$lld" ] && [ -x "$lld" ] || { echo "swiftmetal: ld64.lld not found (LD64_LLD)" >&2; exit 2; }
if ! command -v swiftc >/dev/null; then
	[ -f "$tc/env.sh" ] || { echo "swiftmetal: no swiftc on PATH and no $tc/env.sh" >&2; exit 2; }
	# shellcheck disable=SC1091
	. "$tc/env.sh"   # (sets HOME to the toolchain's own: every path above is already resolved)
fi
nm=$(command -v llvm-nm) objdump=$(command -v llvm-objdump)
w=$(mktemp -d "$(dirname "$out")/.swiftmetal.XXXXXX"); trap 'rm -rf "$w"' EXIT
export TMPDIR=$w

# 1. the module Metal for the device (its MTL4 headers and Metal.apinotes), one object
swiftc -target arm64-apple-ios26.0 -sdk "$ios" -resource-dir "$res" -module-cache-path "$w/mc" \
	-module-name Metal -parse-as-library -enable-library-evolution -swift-version 5 -O -whole-module-optimization \
	-import-underlying-module -c -o "$w/overlay.o" "$here/mtl4_overlay.swift"
clang -target arm64-apple-ios26.0 -isysroot "$ios" -O1 -Wall -c -o "$w/init.o" "$here/mtl4_overlay_init.c"

# 2. the objects' platform: iOS (2) -> iOS simulator (7)
python3 -I - "$w/overlay.o" "$w/init.o" <<'PY'
import struct, sys
for path in sys.argv[1:]:
    b = bytearray(open(path, "rb").read())
    magic, _, _, _, ncmds = struct.unpack_from("<IiiII", b, 0)
    assert magic == 0xfeedfacf, path
    off, n = 32, 0
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", b, off)
        if cmd == 0x32:  # LC_BUILD_VERSION
            assert struct.unpack_from("<I", b, off + 8)[0] in (2, 7), path
            struct.pack_into("<I", b, off + 8, 7)
            n += 1
        assert cmd not in (0x25, 0x2f), f"{path}: LC_VERSION_MIN_*"
        off += size
    assert n == 1, f"{path}: {n} LC_BUILD_VERSION"
    open(path, "wb").write(b)
PY

# 3. what it exports: the overlay symbols the device's libswiftMetal has and the runtime's (the simulator SDK's) lacks
syms() { grep -o '[_$][$A-Za-z0-9_]*' "$1" | sed 's/^_//' | grep '^\$s' | LC_ALL=C sort -u; }
LC_ALL=C comm -23 <(syms "$ios/usr/lib/swift/libswiftMetal.tbd") <(syms "$sim/usr/lib/swift/libswiftMetal.tbd") | sed 's/^/_/' > "$w/exports.txt"
[ -s "$w/exports.txt" ] || { echo "swiftmetal: no symbols to add (the SDKs' libswiftMetal.tbd agree)" >&2; exit 1; }

# 4. link for the arm64 iOS simulator (no -dead_strip_dylibs: ld64.lld drops the re-exported dylib with it)
swiftc -target arm64-apple-ios26.0-simulator -sdk "$sim" -resource-dir "$res" -emit-library -o "$w/out.dylib" \
	"$w/overlay.o" "$w/init.o" -use-ld=lld -ld-path="$lld" -Xclang-linker -isysroot -Xclang-linker "$sim" \
	-Xlinker -install_name -Xlinker @rpath/libswiftMetal_x86sim.dylib \
	-Xlinker -reexport_library -Xlinker "$sim/usr/lib/swift/libswiftMetal.tbd" \
	-Xlinker -exported_symbols_list -Xlinker "$w/exports.txt" -Xlinker -dead_strip -Xlinker -undefined -Xlinker error

# 5. checks
LC_ALL=C diff <("$nm" -gU "$w/out.dylib" | awk '{print $NF}' | LC_ALL=C sort -u) "$w/exports.txt" >&2 ||
	{ echo "swiftmetal: the exports differ from the SDKs' (< built, > wanted)" >&2; exit 1; }
deps=$("$objdump" --macho --dylibs-used "$w/out.dylib")
echo "$deps" | grep -q '/usr/lib/swift/libswiftMetal.dylib .*reexport' || { echo "swiftmetal: no re-export of libswiftMetal" >&2; exit 1; }
! echo "$deps" | grep -q simshim || { echo "swiftmetal: depends on libsimshim" >&2; exit 1; }
classes=$("$objdump" --macho --dyld-info "$w/out.dylib" | grep -E 'OBJC_(METACLASS|CLASS)_\$_MTL' || true)
[ -z "$classes" ] || { echo "swiftmetal: imports Metal classes: $classes" >&2; exit 1; }
"$objdump" --macho --private-headers "$w/out.dylib" | grep -A3 LC_BUILD_VERSION | grep -q 'platform iossim\|platform 7' ||
	{ echo "swiftmetal: not built for the iOS simulator" >&2; exit 1; }
mv "$w/out.dylib" "$out"
echo "swiftmetal: $out: $(wc -l < "$w/exports.txt") symbols" >&2

#!/bin/bash
# x86Sim: build tests/apps/x86etc2 (ETC2/EAC kept compressed on a native host; main.m says what it checks) as two arm64
# iOS-simulator apps on Linux (clang + ld64.lld), ad-hoc signed, one directory for each:
#   OUT/x86etc2/X86ETC2.app + bundle.txt       (com.x86sim.test.x86etc2: the checks, "ETC2 PASS" / "ETC2 FAIL n")
#   OUT/x86etc2sw/X86ETC2SW.app + bundle.txt   (com.x86sim.test.x86etc2sw: -DX86ETC2_SW, "ETC2 SW ..." lines)
#   tests/apps/x86etc2/build.sh [OUT]   (default $X86SIM_SCRATCH/x86etc2-corpus)
# expected.h (blocks, twins, points and expected values, from tests/metal/native/suite) is generated into the build
# dir and never committed.
# Env: XCODE_DEVELOPER  Xcode.app/Contents/Developer with iPhoneSimulator.sdk (default: xtool's darwin.xtoolsdk, under
#                       $ISIM_TC/home or $HOME)
#      LD64_LLD         ld64.lld (default: the one on PATH)
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
X86SIM_ROOT=$(cd "$H/../../.." && pwd); . "$X86SIM_ROOT/cli/lib/config.sh"
xt=.config/xtool/darwin.xtoolsdk/Xcode.app/Contents/Developer
dev=${XCODE_DEVELOPER:-}
if [ -z "$dev" ]; then
	for d in "${ISIM_TC:-$HOME/isim-native/toolchain}/home/$xt" "$HOME/$xt"; do [ -d "$d" ] && { dev=$d; break; }; done
fi
[ -n "$dev" ] && [ -d "$dev/Platforms" ] || { echo "x86etc2: no Xcode Developer dir (XCODE_DEVELOPER)" >&2; exit 2; }
SDK=$dev/Platforms/iPhoneSimulator.platform/Developer/SDKs/iPhoneSimulator.sdk
[ -f "$SDK/System/Library/Frameworks/UIKit.framework/Headers/UIKit.h" ] || { echo "x86etc2: $SDK has no UIKit" >&2; exit 2; }
LLD=${LD64_LLD:-ld64.lld}
OUT=${1:-$X86SIM_SCRATCH/x86etc2-corpus}
case $OUT in /*) ;; *) OUT=$PWD/$OUT ;; esac
mkdir -p "$OUT"
W=$(mktemp -d "$OUT/.x86etc2.XXXXXX"); trap 'rm -rf "$W"' EXIT
python3 -B "$H/gen_expected.py" "$W/expected.h"
for v in x86etc2 x86etc2sw; do
	exe=$(echo "$v" | tr a-z A-Z) def=
	[ "$v" = x86etc2sw ] && def="-DX86ETC2_SW -Wno-unused-function -Wno-unused-but-set-global"   # the checks are unused there
	clang --target=arm64-apple-ios26.0-simulator -isysroot "$SDK" -fobjc-arc -fmodules -fmodules-cache-path="$W/mc" \
		-O1 -g0 -Wall -Werror -I"$W" $def -c "$H/main.m" -o "$W/$v.o"
	app=$W/$v/$exe.app
	mkdir -p "$app"
	"$LLD" -arch arm64 -platform_version ios-simulator 26.0 27.3 -syslibroot "$SDK" -o "$app/$exe" "$W/$v.o" \
		-lSystem -lobjc -framework Foundation -framework UIKit -framework Metal -framework QuartzCore
	cat > "$app/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.x86sim.test.$v</string>
<key>CFBundleName</key><string>$exe</string><key>CFBundleDisplayName</key><string>$exe</string>
<key>CFBundleExecutable</key><string>$exe</string><key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string><key>CFBundleVersion</key><string>1</string>
<key>CFBundleSupportedPlatforms</key><array><string>iPhoneSimulator</string></array>
<key>DTPlatformName</key><string>iphonesimulator</string><key>MinimumOSVersion</key><string>26.0</string>
<key>UIDeviceFamily</key><array><integer>1</integer><integer>2</integer></array><key>UILaunchScreen</key><dict/>
<key>UIApplicationSceneManifest</key><dict><key>UIApplicationSupportsMultipleScenes</key><false/></dict>
</dict></plist>
PL
	PATH=$X86SIM_ROOT/build/linux-bin:$PATH codesign -f -s - "$app" >/dev/null 2>&1
	echo "com.x86sim.test.$v" > "$W/$v/bundle.txt"
	rm -rf "${OUT:?}/$v"
	mv "$W/$v" "$OUT/$v"
	echo "x86etc2: $OUT/$v/$exe.app" >&2
done

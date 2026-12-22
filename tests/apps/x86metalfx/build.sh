#!/bin/bash
# x86Sim: build tests/apps/x86metalfx as a DEVICE app (iPhoneOS.sdk, arm64-apple-ios27.0) on Linux and package it as
# OUT_DIR/x86metalfx.ipa (default $X86SIM_SCRATCH/apps, else ~/scratch/apps). It links Apple's MetalFX by its SDK
# stub, as any MetalFX app does; installing it (x86sim install, or x86sim devapp convert) puts
# host/metalfx's MetalFX.framework in it (host/metalfx/README.md).
#   tests/apps/x86metalfx/build.sh [OUT_DIR]
# expected.h (the inputs and exact expected outputs, from tests/metal/native/suite) is generated into the build dir and
# never committed.
# Env: XCODE_DEVELOPER  Xcode.app/Contents/Developer with iPhoneOS.sdk (default: xtool's darwin.xtoolsdk)
#      LD64_LLD         ld64.lld (default: xtool's toolset, else the one on PATH)
#      CLANG            clang (default clang); rcodesign on PATH (or ~/scratch/games/tools/bin)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-${X86SIM_SCRATCH:-$HOME/scratch}/apps}
case $out in /*) ;; *) out=$PWD/$out ;; esac
xt=.config/xtool/darwin.xtoolsdk/Xcode.app/Contents/Developer
dev=${XCODE_DEVELOPER:-}
if [ -z "$dev" ]; then
	for d in "${ISIM_TC:-$HOME/isim-native/toolchain}/home/$xt" "$HOME/$xt"; do [ -d "$d" ] && { dev=$d; break; }; done
fi
[ -n "$dev" ] && [ -d "$dev/Platforms" ] || { echo "x86metalfx: no Xcode Developer dir (XCODE_DEVELOPER)" >&2; exit 2; }
sdk=$dev/Platforms/iPhoneOS.platform/Developer/SDKs/iPhoneOS.sdk
[ -e "$sdk/System/Library/Frameworks/MetalFX.framework/MetalFX.tbd" ] || { echo "x86metalfx: $sdk has no MetalFX" >&2; exit 2; }
lld=${LD64_LLD:-}
[ -n "$lld" ] || { [ -x "$dev/../../../toolset/bin/ld64.lld" ] && lld=$dev/../../../toolset/bin/ld64.lld; } || lld=$(command -v ld64.lld || true)
[ -n "$lld" ] && [ -x "$lld" ] || { echo "x86metalfx: ld64.lld not found (LD64_LLD)" >&2; exit 2; }
export PATH=$PATH:$HOME/scratch/games/tools/bin
command -v rcodesign >/dev/null || { echo "x86metalfx: rcodesign not found" >&2; exit 2; }
cc=${CLANG:-clang}
mkdir -p "$out"
w=$(mktemp -d "$out/.x86metalfx.XXXXXX"); trap 'rm -rf "$w"' EXIT
export TMPDIR=$w

python3 -B "$here/gen_expected.py" "$w/expected.h"
app=$w/Payload/x86metalfx.app
mkdir -p "$app"
"$cc" -target arm64-apple-ios27.0 -isysroot "$sdk" -fobjc-arc -O2 -Wall -Werror -I "$w" \
	-fuse-ld=lld --ld-path="$lld" -Wno-unused-command-line-argument \
	-framework Foundation -framework UIKit -framework QuartzCore -framework Metal -framework MetalFX \
	-Wl,-undefined,error -o "$app/x86metalfx" "$here/main.m"
python3 -I - "$app" "$sdk/SDKSettings.json" <<'PY'
import json, plistlib, sys
app, settings = sys.argv[1:]
sdk = json.load(open(settings))["CanonicalName"]
plistlib.dump({
    "CFBundleIdentifier": "com.x86sim.test.x86metalfx", "CFBundleName": "x86metalfx", "CFBundleDisplayName": "x86metalfx",
    "CFBundleExecutable": "x86metalfx", "CFBundlePackageType": "APPL", "CFBundleVersion": "1",
    "CFBundleShortVersionString": "1.0", "CFBundleSupportedPlatforms": ["iPhoneOS"], "MinimumOSVersion": "27.0",
    "DTPlatformName": "iphoneos", "DTSDKName": sdk, "UIDeviceFamily": [1], "UIRequiredDeviceCapabilities": ["arm64"],
    "UILaunchScreen": {}, "UIRequiresFullScreen": True, "UIStatusBarHidden": True,
    "UISupportedInterfaceOrientations": ["UIInterfaceOrientationPortrait"],
    "UIApplicationSceneManifest": {"UIApplicationSupportsMultipleScenes": False},
}, open(app + "/Info.plist", "wb"), fmt=plistlib.FMT_BINARY)
PY
rcodesign sign "$app" > "$w/sign.log" 2>&1 || { cat "$w/sign.log" >&2; exit 1; }
(cd "$w" && zip -qry x86metalfx.ipa Payload)
mv "$w/x86metalfx.ipa" "$out/x86metalfx.ipa"
echo "x86metalfx: $out/x86metalfx.ipa ($(llvm-nm -u "$app/x86metalfx" | grep -c MTLFX) MetalFX imports)" >&2

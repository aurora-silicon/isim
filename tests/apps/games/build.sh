#!/usr/bin/env bash
# On Linux, with a Darwin Swift SDK, rcodesign and (for the custom engines)
# a private x86sim Metal toolchain. Each invocation produces one device IPA.
set -euo pipefail
name=${1:-}
case "$name" in
    spritekit|scenekit|metal3|metal4|realitykit) ;;
    *) echo "usage: $0 spritekit|scenekit|metal3|metal4|realitykit" >&2; exit 2 ;;
esac
src=$(cd "$(dirname "$0")" && pwd)
out=${GAME_SCRATCH:-$HOME/scratch/games}
tc=${ISIM_TC:-$HOME/isim-native/toolchain}
dev=${DEVELOPER_DIR:-$tc/home/.config/xtool/darwin.xtoolsdk/Xcode.app/Contents/Developer}
sdk="$dev/Platforms/iPhoneOS.platform/Developer/SDKs/iPhoneOS.sdk"
res="$dev/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift"
metal=${GAME_METAL_TOOL:-$out/metalc/bin/x86sim}
export PATH="$out/tools/bin:$PATH"
mkdir -p "$out/ipa"
work=$(mktemp -d "$out/build-$name.XXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"
export TMPDIR="$work"
app="Payload/$name.app"
mkdir -p "$app"
version=27.0
if [[ $name == metal4 ]]; then version=26.0; fi

if [[ -e $src/$name/Game.metal ]]; then
    flags=()
    if [[ $name == metal3 ]]; then flags+=(-std=metal3.2); fi
    "$metal" tool metal "${flags[@]}" -target air64-apple-ios26.0 -c "$src/$name/Game.metal" -o Game.air
    "$metal" tool metallib Game.air -o "$app/default.metallib"
    strings "$app/default.metallib" > triples
    grep -E 'air64[^ ]*-apple-ios26\.0' triples
    if grep -q -- '-simulator' triples; then exit 1; fi
fi

(
    # Keep the SDK's private HOME out of signing and Darling.
    source "$tc/env.sh"
    export TMPDIR="$work"
    swiftc -target "arm64-apple-ios$version" -sdk "$sdk" -resource-dir "$res" \
        -Xfrontend -enable-cross-import-overlays -parse-as-library -module-name "$name" \
        -O -whole-module-optimization -use-ld=lld -ld-path="$dev/../../../toolset/bin/ld64.lld" \
        -Xclang-linker -isysroot -Xclang-linker "$sdk" -Xlinker -undefined -Xlinker error \
        -Xlinker -rpath -Xlinker /usr/lib/swift \
        "$src/common/"*.swift "$src/$name/"*.swift -o "$app/$name"
    llvm-lipo "$app/$name" -verify_arch arm64
    llvm-nm -u "$app/$name" > imports
    echo "$name: $(wc -l < imports) imports linked against iPhoneOS"
)
python3 -I - "$app" "$name" "$version" "$sdk/SDKSettings.json" <<'PY'
import json, plistlib, sys
app, name, version, settings = sys.argv[1:]
with open(settings) as f:
    sdk = json.load(f)["CanonicalName"]
info = {
    "CFBundleIdentifier": "org.aurorasilicon.games." + name,
    "CFBundleName": name, "CFBundleDisplayName": name, "CFBundleExecutable": name,
    "CFBundlePackageType": "APPL", "CFBundleVersion": "1", "CFBundleShortVersionString": "1.0",
    "CFBundleSupportedPlatforms": ["iPhoneOS"], "MinimumOSVersion": version,
    "DTPlatformName": "iphoneos", "DTSDKName": sdk, "UIDeviceFamily": [1],
    "UIRequiredDeviceCapabilities": ["arm64"], "UILaunchScreen": {},
    "UIRequiresFullScreen": True, "UIStatusBarHidden": True,
    "UISupportedInterfaceOrientations": ["UIInterfaceOrientationPortrait"],
    "GCSupportsControllerUserInteraction": True,
    "GCSupportedGameControllers": [{"ProfileName": "ExtendedGamepad"}],
    "UIApplicationSceneManifest": {
        "UIApplicationSupportsMultipleScenes": False,
        "UISceneConfigurations": {"UIWindowSceneSessionRoleApplication": [{
            "UISceneConfigurationName": "Default", "UISceneDelegateClassName": name + ".SceneDelegate"
        }]}
    }
}
with open(app + "/Info.plist", "wb") as f:
    plistlib.dump(info, f, fmt=plistlib.FMT_BINARY)
PY
rcodesign sign "$app"
zip -qry game.ipa Payload
mv game.ipa "$out/ipa/$name.ipa"
stat -c '%s bytes' "$out/ipa/$name.ipa"
sha256sum "$out/ipa/$name.ipa"

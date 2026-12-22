#!/usr/bin/env bash
# build.sh NAME: build an open-source SpriteKit/SceneKit/RealityKit/Metal game as an iOS device IPA on Linux.
#
# NAME/port.sh pins the upstream (git URL + commit) and lists its Swift sources and resources. The game is fetched
# at that commit, NAME/patches/*.patch are applied, and swiftc builds it for arm64-apple-ios with ld64.lld against
# the xtool Darwin SDK, together with ../common/GameKitHarness.swift, common/<Framework>Port.swift and NAME/*.swift
# (the glue that hosts the game under the harness). Resources are copied raw (.scn, .sks, .usdz, PNGs), asset
# catalogs go through the SDK's actool, and the .app is signed ad hoc with rcodesign.
# Writes ~/scratch/games/ipa/NAME.ipa; `x86sim devapp convert` makes it a simulator app.
set -euo pipefail
export GIT_NO_LAZY_FETCH=1
here=$(cd "$(dirname "$0")" && pwd)
name=${1:-}
if [[ -z $name || ! -f $here/$name/port.sh ]]; then
    echo "usage: $0 $(cd "$here" && ls -d */port.sh | sed 's,/port.sh,,' | paste -sd'|')" >&2
    exit 2
fi
games=$(cd "$here/.." && pwd)
out=${GAME_SCRATCH:-$HOME/scratch/games}
tc=${ISIM_TC:-$HOME/isim-native/toolchain}
xsdk=$tc/home/.config/xtool/darwin.xtoolsdk
dev=${DEVELOPER_DIR:-$xsdk/Xcode.app/Contents/Developer}
sdk="$dev/Platforms/iPhoneOS.platform/Developer/SDKs/iPhoneOS.sdk"
res="$dev/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift"
actool=${ACTOOL:-$xsdk/toolset/bin/actool}
metal=${GAME_METAL_TOOL:-$out/metalc/bin/x86sim}
x86sim=${X86SIM:-$(cd "$(dirname "$0")/../../../.." && pwd)/tools/launcher/target/release/x86sim}
export PATH="$out/tools/bin:$PATH"

# port.sh sets these (arrays are paths or globs relative to the upstream checkout, no spaces):
UPSTREAM=        # git URL
COMMIT=          # full commit id
ARCHIVE_URL=     # or a public .zip (Apple sample code) ...
ARCHIVE_SHA256=  # ... pinned by its sha256
FRAMEWORK=       # SpriteKit | SceneKit | RealityKit | Metal: picks common/<FRAMEWORK>Port.swift
ORIENTATION=portrait   # portrait | landscape
DISPLAY_NAME=$name
SOURCES=()       # upstream Swift sources
EXCLUDE=()       # sources to leave out (the upstream @main, storyboard view controllers, ...)
RESOURCES=()     # "src" or "src:dst" copied into the .app (dst relative to the bundle root)
ASSETS=()        # .xcassets compiled by actool into Assets.car
APP_ICON=        # the app icon set in ASSETS, if any
SHADERS=()       # .metal sources compiled into default.metallib
SHADER_FLAGS=()  # extra flags for the Metal compiler (-I ...)
NATIVE=()        # C, C++, Objective-C(++) sources, built with the toolchain's clang
NATIVE_FLAGS=()  # their flags (-I ..., -std=c++17, -fno-objc-arc)
BRIDGING_HEADER= # Objective-C header the Swift glue imports
LICENSES=()      # upstream license files copied into the .app as LICENSE-upstream*
prepare() { :; } # runs in the checkout after the patches (e.g. rasterise vector art)
# shellcheck source=/dev/null
source "$here/$name/port.sh"
if [[ -n $ARCHIVE_URL ]]; then
    [[ $ARCHIVE_SHA256 =~ ^[0-9a-f]{64}$ ]] || { echo "$name: ARCHIVE_SHA256 must be a sha256" >&2; exit 2; }
else
    [[ $COMMIT =~ ^[0-9a-f]{40}$ ]] || { echo "$name: COMMIT must be a full commit id" >&2; exit 2; }
fi
mod=${name//-/_}
case $ORIENTATION in
    portrait) orients=UIInterfaceOrientationPortrait ;;
    landscape) orients=UIInterfaceOrientationLandscapeRight,UIInterfaceOrientationLandscapeLeft ;;
    *) echo "$name: ORIENTATION must be portrait or landscape" >&2; exit 2 ;;
esac

mkdir -p "$out/ipa"
work=$(mktemp -d "$out/build-$name.XXXXXX")
trap 'rm -rf "$work"' EXIT
export TMPDIR="$work"
src=$work/src

# The upstream at its pinned commit (a shallow fetch by id) or its pinned archive; nothing is cached.
if [[ -n $ARCHIVE_URL ]]; then
    curl -fsSL --retry 5 --retry-all-errors -o "$work/upstream.zip" "$ARCHIVE_URL"
    echo "$ARCHIVE_SHA256  $work/upstream.zip" | sha256sum -c --quiet -
    mkdir "$src"
    unzip -q "$work/upstream.zip" -d "$src"
    rm -rf "$work/upstream.zip" "$src/.git"
    git -c init.defaultBranch=upstream init -q "$src"   # only so that git apply works relative to the archive
    UPSTREAM=$ARCHIVE_URL COMMIT="sha256:$ARCHIVE_SHA256"
else
    git -c init.defaultBranch=upstream init -q "$src"
    git -C "$src" fetch -q --depth 1 "$UPSTREAM" "$COMMIT"
    git -C "$src" -c advice.detachedHead=false checkout -q FETCH_HEAD
    [[ $(git -C "$src" rev-parse HEAD) == "$COMMIT" ]]
fi
for p in "$here/$name"/patches/*.patch; do
    [[ -e $p ]] || continue
    git -C "$src" apply --whitespace=nowarn "$p"
    echo "$name: applied ${p##*/}"
done
(cd "$src" && prepare)

app="$work/Payload/$mod.app"
mkdir -p "$app"
expand() {   # glob relative to the checkout -> absolute paths; a pattern that matches nothing is an error
    local g f n=0
    for g in "$@"; do
        for f in "$src"/$g; do [[ -e $f ]] || continue; printf '%s\n' "$f"; n=$((n + 1)); done
        [[ $n -gt 0 ]] || { echo "$name: nothing matches $g" >&2; return 1; }
        n=0
    done
}
expand "${SOURCES[@]}" > "$work/sources"
mapfile -t upstream < "$work/sources"
skip=()
if [[ ${#EXCLUDE[@]} -gt 0 ]]; then expand "${EXCLUDE[@]}" > "$work/exclude"; mapfile -t skip < "$work/exclude"; fi
swift=("$games/common/GameKitHarness.swift" "$here/common/${FRAMEWORK}Port.swift")
for f in "${upstream[@]}"; do
    keep=1
    for s in "${skip[@]}"; do [[ $f == "$s" ]] && keep=0; done
    [[ $keep == 1 ]] && swift+=("$f")
done
swift+=("$here/$name/"*.swift)
echo "$name: ${#swift[@]} Swift files"

if [[ ${#SHADERS[@]} -gt 0 ]]; then
    expand "${SHADERS[@]}" > "$work/shaders"
    mapfile -t shaders < "$work/shaders"
    airs=()
    for s in "${shaders[@]}"; do
        a=$work/$(basename "${s%.metal}").air
        "$metal" tool metal -std=metal3.2 "${SHADER_FLAGS[@]/\{src\}/$src}" -target air64-apple-ios26.0 -c "$s" -o "$a"
        airs+=("$a")
    done
    "$metal" tool metallib "${airs[@]}" -o "$app/default.metallib"
    strings "$app/default.metallib" > "$work/triples"
    grep -qE 'air64[^ ]*-apple-ios26\.0' "$work/triples"
    if grep -q -- '-simulator' "$work/triples"; then exit 1; fi
fi

(
    # Keep the SDK's private HOME out of signing and Darling.
    source "$tc/env.sh"
    export TMPDIR="$work"
    extra=()
    if [[ ${#NATIVE[@]} -gt 0 ]]; then
        expand "${NATIVE[@]}" > "$work/native"
        mapfile -t native < "$work/native"
        for c in "${native[@]}"; do
            o=$work/$(basename "$c").o
            clang++ -target arm64-apple-ios27.0 -isysroot "$sdk" -O2 "${NATIVE_FLAGS[@]/\{src\}/$src}" -c "$c" -o "$o"
            extra+=("$o")
        done
        extra+=(-lc++)
        echo "$name: ${#native[@]} native sources"
    fi
    if [[ -n $BRIDGING_HEADER ]]; then extra+=(-import-objc-header "$src/$BRIDGING_HEADER"); fi
    swiftc -target arm64-apple-ios27.0 -sdk "$sdk" -resource-dir "$res" \
        -Xfrontend -enable-cross-import-overlays -parse-as-library -module-name "$mod" \
        -O -whole-module-optimization -use-ld=lld -ld-path="$dev/../../../toolset/bin/ld64.lld" \
        -Xclang-linker -isysroot -Xclang-linker "$sdk" -Xlinker -undefined -Xlinker error \
        -Xlinker -rpath -Xlinker /usr/lib/swift -suppress-warnings \
        "${swift[@]}" "${extra[@]}" -o "$app/$mod"
    llvm-lipo "$app/$mod" -verify_arch arm64
    llvm-nm -u "$app/$mod" > "$work/imports"
    echo "$name: $(wc -l < "$work/imports") imports linked against iPhoneOS"
)

for r in "${RESOURCES[@]}"; do
    from=${r%%:*} to=${r#*:}
    [[ $r == *:* ]] || to=$(basename "$from")
    mkdir -p "$(dirname "$app/$to")"
    cp -r --reflink=always "$src/$from" "$app/$to"
done
i=0
for l in "${LICENSES[@]}"; do
    cp --reflink=always "$src/$l" "$app/LICENSE-upstream$([[ $i -gt 0 ]] && echo "-$i")"
    i=$((i + 1))
done
partial=
if [[ ${#ASSETS[@]} -gt 0 ]]; then
    partial=$work/actool-info.plist
    expand "${ASSETS[@]}" > "$work/catalogs"
    mapfile -t catalogs < "$work/catalogs"
    "$actool" --compile "$app" --platform iphoneos --minimum-deployment-target 27.0 \
        --target-device iphone ${APP_ICON:+--app-icon "$APP_ICON"} --output-partial-info-plist "$partial" "${catalogs[@]}" > "$work/actool.log" 2>&1 \
        || { cat "$work/actool.log" >&2; exit 1; }
    [[ -f $app/Assets.car ]] || { echo "$name: actool wrote no Assets.car" >&2; cat "$work/actool.log" >&2; exit 1; }
    echo "$name: Assets.car $(stat -c %s "$app/Assets.car") bytes"
fi

python3 -I - "$app" "$mod" "${name//-/}" "$DISPLAY_NAME" "$orients" "$sdk/SDKSettings.json" "$partial" <<'PY'
import json, plistlib, sys
app, mod, ident, display, orients, settings, partial = sys.argv[1:]
with open(settings) as f:
    sdk = json.load(f)["CanonicalName"]
info = {
    "CFBundleIdentifier": "org.aurorasilicon.games." + ident,
    "CFBundleName": display, "CFBundleDisplayName": display, "CFBundleExecutable": mod,
    "CFBundlePackageType": "APPL", "CFBundleVersion": "1", "CFBundleShortVersionString": "1.0",
    "CFBundleSupportedPlatforms": ["iPhoneOS"], "MinimumOSVersion": "27.0",
    "DTPlatformName": "iphoneos", "DTSDKName": sdk, "UIDeviceFamily": [1],
    "UIRequiredDeviceCapabilities": ["arm64"], "UILaunchScreen": {},
    "UIRequiresFullScreen": True, "UIStatusBarHidden": True,
    "UISupportedInterfaceOrientations": orients.split(","),
    "GCSupportsControllerUserInteraction": True,
    "GCSupportedGameControllers": [{"ProfileName": "ExtendedGamepad"}],
    "UIApplicationSceneManifest": {
        "UIApplicationSupportsMultipleScenes": False,
        "UISceneConfigurations": {"UIWindowSceneSessionRoleApplication": [{
            "UISceneConfigurationName": "Default", "UISceneDelegateClassName": mod + ".SceneDelegate"
        }]}
    }
}
if partial:
    with open(partial, "rb") as f:
        info.update(plistlib.load(f))
with open(app + "/Info.plist", "wb") as f:
    plistlib.dump(info, f, fmt=plistlib.FMT_BINARY)
PY
chmod -R u+rwX,go+rX "$app"   # the Metal tools write 0600 files
rcodesign sign "$app" > "$work/sign.log" 2>&1 || { cat "$work/sign.log" >&2; exit 1; }
(cd "$work" && zip -qry game.ipa Payload)
"$x86sim" devapp inspect "$work/game.ipa" > "$work/inspect.log" 2>&1 || { cat "$work/inspect.log" >&2; exit 1; }
mv "$work/game.ipa" "$out/ipa/$name.ipa"
echo "$name: $(stat -c %s "$out/ipa/$name.ipa") bytes, upstream $UPSTREAM @ $COMMIT"
sha256sum "$out/ipa/$name.ipa"

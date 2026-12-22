#!/usr/bin/env bash
# Godot 4 demo games as iOS device .ipa files, built on x86_64 Linux (no Mac, no Xcode build): the official Godot
# editor exports each demo as an Xcode project (headless, the official iOS export template), then the app is linked
# here with ld64.lld against the template's libgodot device library and the Darwin SDK, packaged, ad-hoc signed and
# zipped. See README.md.
#
# Usage: build.sh [GAME ...]           (default: every game in GAMES below)
# Environment (defaults in brackets):
#   WORK       downloads, engine, projects, build trees        [~/scratch/games/godot]
#   IPA_DIR    where godot-<game>.ipa goes                     [~/scratch/games/ipa]
#   XTOOLSDK   the darwin.xtoolsdk (Xcode.app + toolset/bin)   [~/isim-native/toolchain/home/.config/xtool/darwin.xtoolsdk]
#   CLANGXX    a clang++ that targets arm64-apple-ios          [~/isim-native/toolchain/swift-6.4.3/usr/bin/clang++, else clang++]
#   RCODESIGN  rcodesign (ad-hoc signing)                      [~/scratch/games/tools/bin/rcodesign, else PATH]
#   X86SIM     x86sim; when set (or found), every IPA is checked with `devapp inspect` and `devapp convert`
#   CONV_DIR   devapp convert work dirs                        [~/scratch/games/conv]
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK=${WORK:-$HOME/scratch/games/godot}
IPA_DIR=${IPA_DIR:-$HOME/scratch/games/ipa}
CONV_DIR=${CONV_DIR:-$HOME/scratch/games/conv}
XTOOLSDK=${XTOOLSDK:-$HOME/isim-native/toolchain/home/.config/xtool/darwin.xtoolsdk}
DEV=$XTOOLSDK/Xcode.app/Contents/Developer
SDK=$DEV/Platforms/iPhoneOS.platform/Developer/SDKs/iPhoneOS.sdk
TC=$DEV/Toolchains/XcodeDefault.xctoolchain
LD=$XTOOLSDK/toolset/bin/ld64.lld
ACTOOL=$XTOOLSDK/toolset/bin/actool
if [[ -z ${CLANGXX:-} ]]; then
    CLANGXX=$HOME/isim-native/toolchain/swift-6.4.3/usr/bin/clang++
    [[ -x $CLANGXX ]] || CLANGXX=clang++
fi
if [[ -z ${RCODESIGN:-} ]]; then
    RCODESIGN=$HOME/scratch/games/tools/bin/rcodesign
    [[ -x $RCODESIGN ]] || RCODESIGN=$(command -v rcodesign)
fi
if [[ -z ${X86SIM:-} ]]; then
    X86SIM=$(cd "$(dirname "$0")/../../../.." && pwd)/tools/launcher/target/release/x86sim
    [[ -x $X86SIM ]] || X86SIM=$(command -v x86sim || true)
fi

# Godot release and the godot-demo-projects commit (both MIT; demo assets: see README.md)
GODOT_VERSION=4.7.2
GODOT_URL=https://github.com/godotengine/godot/releases/download/$GODOT_VERSION-stable
DEMOS_URL=https://github.com/godotengine/godot-demo-projects.git
DEMOS_COMMIT=64e8cd6dd1495acf1dfa1461d632b9b18abeab0e

# game | demo dir | orientation (0 landscape, 1 portrait) | renderer (metal: Mobile on Metal; compat: Compatibility)
#      | extra [gamestats] settings, ';'-separated key=value
GAMES=(
    'trucktown|3d/truck_town|0|metal|autostart=".:_on_mini_van_pressed"'
    'trucktown-compat|3d/truck_town|0|compat|autostart=".:_on_mini_van_pressed"'
    'platformer|3d/platformer|0|metal|'
    'dodge|2d/dodge_the_creeps|1|metal|autostart="HUD:_on_StartButton_pressed";autorestart_visible="HUD/StartButton";touch_dirs="move_left,move_right,move_up,move_down"'
    'lights|3d/lights_and_shadows|0|metal|'
    'particles|3d/particles|0|metal|'
    # 2d/platformer's own touch buttons sit below its 800x480 view, so a held touch steers and jumps and a tap shoots;
    # its d-pad bindings are Godot 3 numbers (d-pad up pauses)
    'platformer2d|2d/platformer|0|metal|touch_dirs="move_left,move_right,jump,";touch_tap="shoot";joy_drop_buttons="11,12,13,14,15";joy_dirs="move_left,move_right,,"'
    'physics2d|2d/physics_platformer|0|metal|joy_drop_buttons="13,15";joy_dirs="move_left,move_right,,"'
    'bullets|2d/bullet_shower|0|metal|'
    'squash|3d/squash_the_creeps|0|metal|autorestart="/root/GameStats:reload_scene";autorestart_visible="UserInterface/Retry";touch_dirs="move_left,move_right,move_forward,move_back";touch_tap="jump";joy_dirs="move_left,move_right,move_forward,move_back"'
    # kinematic_character's Godot 3 "exit" button (11) is d-pad up in Godot 4 and quits the app: dropped with the d-pad
    'kinematic|3d/kinematic_character|0|metal|touch_dirs="move_left,move_right,move_forward,move_back";touch_tap="jump";joy_drop_buttons="11,12,13,14,15";joy_dirs="move_left,move_right,move_forward,move_back"'
)

say() { printf '== %s\n' "$*" >&2; }

ENGINE=$WORK/engine/$GODOT_VERSION
EDITOR=$ENGINE/Godot_v${GODOT_VERSION}-stable_linux.x86_64
TEMPLATES=$ENGINE/editor_data/export_templates/$GODOT_VERSION.stable

fetch_engine() {
    [[ -x $EDITOR && -f $TEMPLATES/ios.zip ]] && return
    local dl=$WORK/dl zip=Godot_v${GODOT_VERSION}-stable_linux.x86_64.zip tpz=Godot_v${GODOT_VERSION}-stable_export_templates.tpz
    mkdir -p "$dl" "$TEMPLATES"
    say "Godot $GODOT_VERSION: editor and export templates (about 1.4 GB) from GitHub releases"
    curl -fsSL --retry 3 -o "$dl/SHA512-SUMS.txt" "$GODOT_URL/SHA512-SUMS.txt"
    for f in "$zip" "$tpz"; do
        if ! (cd "$dl" && grep " $f\$" SHA512-SUMS.txt | sha512sum -c --status -); then
            rm -f "$dl/$f"
            curl -fsSL --retry 3 -o "$dl/$f" "$GODOT_URL/$f"
        fi
        (cd "$dl" && grep " $f\$" SHA512-SUMS.txt | sha512sum -c -)
    done
    unzip -q -o "$dl/$zip" -d "$ENGINE"
    touch "$ENGINE/._sc_"   # self-contained: editor settings and export templates live in $ENGINE/editor_data
    unzip -q -o -j "$dl/$tpz" templates/ios.zip templates/version.txt -d "$TEMPLATES"
}

fetch_demos() {
    local d=$WORK/dl/godot-demo-projects
    if [[ ! -d $d/.git ]]; then
        say "godot-demo-projects @ $DEMOS_COMMIT"
        git clone -q --filter=blob:none --no-checkout "$DEMOS_URL" "$d"
    fi
    if [[ $(git -C "$d" rev-parse HEAD 2>/dev/null) != "$DEMOS_COMMIT" ]]; then
        git -C "$d" fetch -q --depth 1 origin "$DEMOS_COMMIT" 2>/dev/null || git -C "$d" fetch -q origin
        git -C "$d" checkout -q --detach "$DEMOS_COMMIT"
    fi
}

# the private HOME/XDG dirs the editor runs with (it writes its settings and caches there, not to the user's)
editor() {
    local h=$WORK/home
    mkdir -p "$h"
    HOME=$h XDG_CONFIG_HOME=$h/.config XDG_DATA_HOME=$h/.local/share XDG_CACHE_HOME=$h/.cache \
        timeout 1800 "$EDITOR" --headless "$@"
}

prepare_project() {   # game demo orientation renderer extra
    local game=$1 demo=$2 orient=$3 renderer=$4 extra=$5
    local p=$WORK/projects/$game src=$WORK/dl/godot-demo-projects/$demo
    say "$game: project from $demo ($renderer renderer)"
    rm -rf "$p"
    mkdir -p "$p"
    cp -a --reflink=auto "$src/." "$p/"
    cp "$WORK/dl/godot-demo-projects/LICENSE.md" "$p/LICENSE.godot-demo-projects.md"
    cp "$HERE/gamestats.gd" "$p/gamestats.gd"
    local name
    name=$(sed -n 's/^config\/name="\(.*\)"$/\1/p' "$p/project.godot" | head -1)
    [[ $renderer == compat ]] && name="$name Compat"
    local sets=(
        application "config/name=\"$name\""
        autoload 'GameStats="*res://gamestats.gd"'
        audio 'driver/driver="Dummy"'
        display "window/handheld/orientation=$orient"
        display 'window/stretch/aspect="expand"'
        input_devices 'pointing/emulate_mouse_from_touch=true'
        rendering 'textures/vram_compression/import_etc2_astc=true'
        gamestats "name=\"$game\""
    )
    if [[ $renderer == metal ]]; then
        sets+=(rendering 'renderer/rendering_method="mobile"' rendering 'renderer/rendering_method.mobile="mobile"'
            rendering 'rendering_device/driver.ios="metal"' rendering 'rendering_device/fallback_to_opengl3=false')
    else
        sets+=(rendering 'renderer/rendering_method="gl_compatibility"' rendering 'renderer/rendering_method.mobile="gl_compatibility"')
    fi
    local kv
    IFS=';' read -ra kvs <<<"$extra"
    for kv in "${kvs[@]}"; do
        [[ -n $kv ]] && sets+=(gamestats "$kv")
    done
    python3 -I "$HERE/patch_project.py" "$p/project.godot" "${sets[@]}"
    cat >"$p/export_presets.cfg" <<EOF
[preset.0]

name="iOS"
platform="iOS"
runnable=true
dedicated_server=false
custom_features=""
export_filter="all_resources"
include_filter=""
exclude_filter=""
export_path=""

[preset.0.options]

application/app_store_team_id="ABCDE12345"
application/export_project_only=true
application/bundle_identifier="org.aurorasilicon.games.godot$game"
application/signature=""
application/short_version="1.0"
application/version="1"
architectures/arm64=true
EOF
}

build_game() {   # game demo orientation renderer extra
    local game=$1
    prepare_project "$@"
    local p=$WORK/projects/$game o=$WORK/build/$game
    rm -rf "$o"
    mkdir -p "$o/obj"
    say "$game: import and export (Godot $GODOT_VERSION, headless)"
    editor --path "$p" --import >"$o/import.log" 2>&1 || true
    # Godot exits non-zero when only the .ipa step (macOS-only) was skipped: the Xcode project is what counts
    # the Xcode project, target and app are named after the output file: the project name, as Xcode would have it
    local app
    app=$(sed -n 's/^config\/name="\(.*\)"$/\1/p' "$p/project.godot" | head -1 | sed 's/[^A-Za-z0-9_]/_/g')
    editor --path "$p" --export-debug iOS "$o/$app.ipa" >"$o/export.log" 2>&1 || true
    # smoke run on Linux (headless, dummy renderer): the autoload loads, reports and autostarts
    editor --path "$p" --quit-after 400 >"$o/smoke.log" 2>&1 || true
    grep -h '^GAMESTAT' "$o/smoke.log" | sed -n '1,4p' >&2
    if ! grep -q '^GAMESTAT ready' "$o/smoke.log" || grep -q 'gamestats.gd' "$o/smoke.log"; then
        echo "$game: smoke run failed ($o/smoke.log)" >&2
        return 1
    fi
    local xp
    xp=$(find "$o" -maxdepth 1 -name '*.xcodeproj' | head -1)
    [[ -n $xp ]] || { grep -E 'ERROR' "$o/export.log" >&2; echo "$game: the export wrote no Xcode project ($o/export.log)" >&2; return 1; }
    app=$(basename "$xp" .xcodeproj)
    local min_ios sdkver
    min_ios=$(sed -n 's/.*IPHONEOS_DEPLOYMENT_TARGET = \([0-9.]*\);.*/\1/p' "$xp/project.pbxproj" | head -1)
    sdkver=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["Version"])' "$SDK/SDKSettings.json")
    say "$game: link $app (arm64 iOS $min_ios, iPhoneOS $sdkver SDK, ld64.lld)"
    "$CLANGXX" -target "arm64-apple-ios$min_ios" -isysroot "$SDK" -O2 -c "$o/$app/dummy.cpp" -o "$o/obj/dummy.o"
    local rt
    rt=$(ls "$TC"/usr/lib/clang/*/lib/darwin/libclang_rt.ios.a | head -1)
    # system frameworks and the Swift runtime come from the objects' autolink entries
    "$LD" -arch arm64 -platform_version ios "$min_ios" "$sdkver" -syslibroot "$SDK" -o "$o/obj/$app" \
        "$o/obj/dummy.o" "$o/$app.xcframework/ios-arm64/libgodot.a" "$o/MoltenVK.xcframework/ios-arm64/libMoltenVK.a" \
        -L"$SDK/usr/lib/swift" -L"$TC/usr/lib/swift/iphoneos" -rpath /usr/lib/swift -rpath @executable_path/Frameworks \
        -lc++ -lSystem "$rt" -dead_strip -headerpad_max_install_names
    say "$game: package, sign (ad hoc), zip"
    python3 -I "$HERE/package_ipa.py" "$o" "$app" "$o/obj/$app" "$o/pkg" "$sdkver" "$min_ios" "$ACTOOL"
    (cd "$o/pkg" && "$RCODESIGN" sign --entitlements-xml-file "$o/$app/$app.entitlements" "Payload/$app.app" >/dev/null)
    mkdir -p "$IPA_DIR"
    local ipa=$IPA_DIR/godot-$game.ipa
    rm -f "$ipa"
    (cd "$o/pkg" && python3 -I "$HERE/zip_payload.py" "$ipa")
    say "$game: $ipa ($(du -h "$ipa" | cut -f1))"
    if [[ -n $X86SIM ]]; then
        "$X86SIM" devapp inspect "$ipa"
        rm -rf "${CONV_DIR:?}/godot-$game"
        PATH=$(dirname "$RCODESIGN"):$PATH "$X86SIM" devapp convert "$ipa" --work "$CONV_DIR/godot-$game"
    fi
    # the build tree is regenerable: keep only the logs
    rm -rf "$o/obj" "$o/pkg" "$o"/*.xcframework "$o"/*.pck
}

main() {
    fetch_engine
    fetch_demos
    local want=("$@") g
    for g in "${GAMES[@]}"; do
        IFS='|' read -r game demo orient renderer extra <<<"$g"
        if [[ ${#want[@]} -eq 0 || " ${want[*]} " == *" $game "* ]]; then
            build_game "$game" "$demo" "$orient" "$renderer" "$extra"
        fi
    done
}

main "$@"

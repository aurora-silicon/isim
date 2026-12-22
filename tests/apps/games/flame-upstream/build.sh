#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Upstream Flame games as iOS device release IPAs, built on Linux: each game's sources and assets come from
# flame-engine/flame at FLAME_COMMIT, plus this directory's entry point, pubspec and patch. See README.md.
#
# Usage: build.sh [GAME ...]     (default: every game in GAMES below)
# Environment (defaults in brackets):
#   GAME_SCRATCH  the games scratch dir                      [$F/.. when F is set (the Flutter env.sh), else ~/scratch/games]
#   OUT       where flame-<game>.ipa goes                    [GAME_SCRATCH/ipa]
#   WORK      the flame-engine/flame checkout and build trees [GAME_SCRATCH/flame-upstream]
#   FLUTTER   flutter                                        [PATH]
#   X86SIM    x86sim                                         [PATH]
#   RCODESIGN rcodesign (ad hoc signing)                     [GAME_SCRATCH/tools/bin/rcodesign, else PATH]
#   TEST=0    skip each game's widget test (flutter test) before its build
#   CHECK=0   skip `x86sim devapp inspect` of each IPA
#   KEEP=1    keep the build tree (WORK/build-<game>)
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
# The games scratch dir; its flutter/env.sh moves HOME below it and sets F to that flutter/ dir.
games=${GAME_SCRATCH:-${F:+$F/..}}
games=${games:-$HOME/scratch/games}
out=${OUT:-$games/ipa}
work=${WORK:-$games/flame-upstream}
export FLUTTER=${FLUTTER:-$(command -v flutter)}
x86sim=${X86SIM:-x86sim}
if [[ -z ${RCODESIGN:-} ]]; then
  RCODESIGN=$games/tools/bin/rcodesign
  [[ -x $RCODESIGN ]] || RCODESIGN=$(command -v rcodesign)
fi
mkdir -p "$out" "$work"
out=$(cd "$out" && pwd)
work=$(cd "$work" && pwd)

# flame-engine/flame tag flame-v1.38.2 (MIT, Blue Fire; the games' art is the tutorial authors', in the same repo)
FLAME_URL=https://github.com/flame-engine/flame.git
FLAME_COMMIT=03ca24704cdbeb6f81141f1a676e849aeea65d14

# game | path in flame | Dart package | display name | orientation (portrait, landscape) | lib/ subset kept
GAMES=(
  'emberquest|doc/tutorials/platformer/app|ember_quest|Ember Quest|landscape|'
  'klondike|doc/tutorials/klondike/app|klondike|Klondike|landscape|step5'
  'rogueshooter|examples/games/rogue_shooter|rogue_shooter|Rogue Shooter|portrait|'
)

say() { printf '== %s\n' "$*" >&2; }

# One opaque 1024 x 1024 app icon from the game's own art (ImageMagick); without magick, Flutter's template icons stay.
make_icon() {  # game
  local set=ios/Runner/Assets.xcassets/AppIcon.appiconset img=assets/images
  if ! command -v magick >/dev/null; then say "$1: no magick on PATH, keeping Flutter's template icon"; return; fi
  case $1 in
    emberquest) magick "$img/ember.png" -crop 16x16+0+0 +repage -filter point -resize 640x640 \
                  -background '#addff7' -gravity center -extent 1024x1024 -flatten "$set/Icon.png" ;;
    klondike) magick "$img/klondike-sprites.png" -crop 357x501+1367+6 +repage -resize x720 \
                -background '#380c02' -gravity center -extent 1024x1024 -flatten "$set/Icon.png" ;;
    rogueshooter) magick "$img/rogue_shooter/player.png" -crop 32x39+0+0 +repage -filter point -resize 1800% \
                    -background black -gravity center -extent 1024x1024 -flatten "$set/Icon.png" ;;
  esac
  find "$set" -name '*.png' ! -name Icon.png -delete
  echo '{"images":[{"filename":"Icon.png","idiom":"universal","size":"1024x1024","platform":"ios"}],"info":{"author":"xcode","version":1}}' > "$set/Contents.json"
}

fetch_flame() {
  local d=$work/flame
  if [[ $(git -C "$d" rev-parse HEAD 2>/dev/null) == "$FLAME_COMMIT" ]]; then return; fi
  say "flame-engine/flame @ $FLAME_COMMIT"
  rm -rf "$d"
  git init -q "$d"
  git -C "$d" fetch -q --depth 1 "$FLAME_URL" "$FLAME_COMMIT"
  git -C "$d" checkout -q --detach FETCH_HEAD
  [[ $(git -C "$d" rev-parse HEAD) == "$FLAME_COMMIT" ]]
}

build_game() {  # game path package display orientation subset
  local game=$1 path=$2 package=$3 display=$4 orientation=$5 subset=$6
  local up=$work/flame/$path b=$work/build-$game
  say "$game: $display from $path"
  rm -rf "$b"
  mkdir -p "$b"
  cd "$b"
  "$FLUTTER" create --platforms ios --org org.aurorasilicon.games --project-name "$package" --no-pub . >/dev/null
  rm -rf lib test
  if [[ -n $subset ]]; then
    mkdir lib
    cp -R "$up/lib/$subset" lib/
  else
    cp -R "$up/lib" lib
  fi
  cp -R "$up/assets" assets
  cp "$work/flame/LICENSE" LICENSE.flame
  cp "$src/$game/main.dart" lib/main.dart
  cp "$src/gamestats.dart" lib/aurora_gamestats.dart
  cp "$src/$game/pubspec.yaml" "$src/$game/pubspec.lock" .
  mkdir test
  cp "$src/$game/main_test.dart" test/main_test.dart
  cp "$src/harness_test_util.dart" test/harness.dart
  make_icon "$game"
  if [[ -f $src/$game/upstream.patch ]]; then
    patch -p1 --forward --no-backup-if-mismatch -s < "$src/$game/upstream.patch"
  fi
  python3 -I - "$display" "$orientation" <<'PY'
import plistlib, sys
from pathlib import Path

display, orientation = sys.argv[1:]
path = Path("ios/Runner/Info.plist")
info = plistlib.loads(path.read_bytes())
info["CFBundleDisplayName"] = display
info["FLTEnableWideGamut"] = False
info["UIStatusBarHidden"] = True
info["UIViewControllerBasedStatusBarAppearance"] = False
info["UIRequiresFullScreen"] = True
sides = {"portrait": ["UIInterfaceOrientationPortrait"],
         "landscape": ["UIInterfaceOrientationLandscapeLeft", "UIInterfaceOrientationLandscapeRight"]}[orientation]
for suffix in ("", "~ipad"):
    info["UISupportedInterfaceOrientations" + suffix] = sides
path.write_bytes(plistlib.dumps(info))
PY
  if [[ ${TEST:-1} != 0 ]]; then "$FLUTTER" test --reporter expanded; fi
  BUNDLE_ID=org.aurorasilicon.games.flame$game "$x86sim" dev flutter build "$b"
  # Ad hoc signature over the whole bundle (Runner, App.framework, Flutter.framework), then the .ipa again.
  local pkg=$b/pkg
  rm -rf "$pkg"
  mkdir -p "$pkg"
  (cd "$pkg" && unzip -q "$b/build/ios-linux/Runner.ipa")
  "$RCODESIGN" sign "$pkg/Payload/Runner.app" > "$b/sign.log" 2>&1 || { cat "$b/sign.log" >&2; exit 1; }
  rm -f "$out/flame-$game.ipa.tmp"
  (cd "$pkg" && find Payload -exec touch -h -d @315532800 {} + && zip -qry -X "$out/flame-$game.ipa.tmp" Payload)
  mv "$out/flame-$game.ipa.tmp" "$out/flame-$game.ipa"
  if [[ ${CHECK:-1} != 0 ]]; then "$x86sim" devapp inspect "$out/flame-$game.ipa"; fi
  say "$game: $out/flame-$game.ipa $(sha256sum "$out/flame-$game.ipa" | cut -c1-16)"
  cd "$work"
  if [[ ${KEEP:-0} != 1 ]]; then rm -rf "$b"; fi
}

want=("$@")
for w in "${want[@]}"; do
  [[ " ${GAMES[*]} " == *" $w|"* ]] || { echo "usage: $0 [emberquest|klondike|rogueshooter ...]" >&2; exit 2; }
done
fetch_flame
for entry in "${GAMES[@]}"; do
  IFS='|' read -r game path package display orientation subset <<<"$entry"
  if [[ ${#want[@]} -gt 0 && " ${want[*]} " != *" $game "* ]]; then continue; fi
  build_game "$game" "$path" "$package" "$display" "$orientation" "$subset"
done

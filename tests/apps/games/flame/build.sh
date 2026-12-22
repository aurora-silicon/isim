#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-"$PWD"}
mkdir -p "$out"
out=$(cd "$out" && pwd)
work=$(mktemp -d "${TMPDIR:-$HOME/scratch}/flame.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export FLUTTER=${FLUTTER:-$(command -v flutter)}
export BUNDLE_ID=org.aurorasilicon.games.flame
sim=${SIM:-0}
cp -R "$src/lib" "$src/pubspec.yaml" "$work/"
cd "$work"
"$FLUTTER" create --platforms ios --org org.aurorasilicon.games \
  --project-name comet_current --no-pub .
cp "$src/pubspec.lock" .
icon=ios/Runner/Assets.xcassets/AppIcon.appiconset
cp "$src/icon.png" "$icon/Comet.png"
echo '{"images":[{"filename":"Comet.png","idiom":"universal","size":"1024x1024","platform":"ios"}],"info":{"author":"xcode","version":1}}' >"$icon/Contents.json"
python3 - <<'PY'
import plistlib
from pathlib import Path

path = Path("ios/Runner/Info.plist")
info = plistlib.loads(path.read_bytes())
info["CFBundleDisplayName"] = "Comet Current"
info["FLTEnableWideGamut"] = False
for suffix in ("", "~ipad"):
    info["UISupportedInterfaceOrientations" + suffix] = ["UIInterfaceOrientationPortrait"]
path.write_bytes(plistlib.dumps(info))
PY
if [[ $sim == 1 ]]; then
  "${X86SIM:-x86sim}" dev flutter build --simulator "$work"
  (cd build/ios-linux-sim && zip -qry "$work/flame-sim.app.zip" Runner.app)
  cp flame-sim.app.zip "$out/"
else
  "${X86SIM:-x86sim}" dev flutter build "$work"
  cp build/ios-linux/Runner.ipa "$out/flame.ipa"
fi

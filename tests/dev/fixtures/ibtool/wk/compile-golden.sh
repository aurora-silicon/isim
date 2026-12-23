#!/bin/bash
# Run on a Mac with Xcode 27.2: compile-golden.sh DIR — for every DIR/NAME/Interface.storyboard, Apple's ibtool
# compile into NAME/out (the .storyboardc's plists) and its --link into NAME/link (the merged .lproj plists).
# Size classes and controllers come out in an order fixed per ibtoold process (see ib/wk/mod.rs): a golden with
# device variations needs its session's order in NAME/sizes (found with a fit).
set -e
cd "$1"
args=(--errors --warnings --notices --module M_Ext --target-device watch --minimum-deployment-target 9.0 --output-format human-readable-text)
for d in */; do
  n=${d%/}
  [ -f "$n/Interface.storyboard" ] || continue
  tmp=$(mktemp -d)
  mkdir -p "$tmp/Base.lproj" "$tmp/link"
  xcrun ibtool "${args[@]}" --compilation-directory "$tmp/Base.lproj" "$n/Interface.storyboard" > /dev/null
  xcrun ibtool "${args[@]}" --link "$tmp/link" "$tmp/Base.lproj/Interface.storyboardc" > /dev/null
  rm -rf "$n/out" "$n/link"
  mkdir -p "$n/out" "$n/link"
  cp "$tmp/Base.lproj/Interface.storyboardc/"* "$n/out/"
  cp "$tmp/link/Base.lproj/"* "$n/link/"
  rm -rf "$tmp"
  echo "$n"
done

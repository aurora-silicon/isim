#!/bin/bash
# isim native: one development iteration on an already built setup (tools/native/build.sh has run once).
# Stops the device, optionally rebuilds the guest shims and/or mtlvk, recreates the device, boots it, takes a
# screenshot and a measurement, and stops it again. Output goes to $ISIM_WORK/runs/<timestamp>/.
#
# usage: tools/native/devloop.sh [--shims] [--mtlvk] [--keep]
#   --shims   rebuild host/<name>/arm64 first (after changing host/)
#   --mtlvk   rebuild linux/mtlvk first (after changing linux/mtlvk)
#   --keep    leave the device running at the end (default: shut it down)
# Environment: as tools/native/build.sh (ISIM_WORK, ISIM_DEVICE, ISIM_JOBSET, ISIM_METAL, ...).
#
# TODO: reconcile with the devloop.sh used on m3 (/var/tmp/isim) once that Mac is free again; this version only
# chains build.sh steps and records their output.
set -euo pipefail
N=$(cd "$(dirname "$0")" && pwd)
W=${ISIM_WORK:-$HOME/isim-native}
export ISIM_WORK=$W
pre=() keep=
for a in "$@"; do
	case $a in
	--shims) pre+=(shims) ;;
	--mtlvk) pre+=(mtlvk) ;;
	--keep) keep=1 ;;
	*) echo "usage: $0 [--shims] [--mtlvk] [--keep]" >&2; exit 2 ;;
	esac
done
run=$W/runs/$(date +%Y%m%d-%H%M%S)
mkdir -p "$run"
steps=(shutdown "${pre[@]}" device boot screenshot measure)
[ -n "$keep" ] || steps+=(shutdown)
echo "devloop: ${steps[*]} -> $run"
"$N/build.sh" "${steps[@]}" 2>&1 | tee "$run/devloop.log"
st=${PIPESTATUS[0]}
# the newest screenshot belongs to this run
shot=$(ls -t "$W"/shots/*.png 2>/dev/null | head -1 || true)
[ -n "$shot" ] && cp --reflink=auto "$shot" "$run/"
echo "devloop: exit $st, log $run/devloop.log${shot:+, shot $run/$(basename "$shot")}"
exit "$st"

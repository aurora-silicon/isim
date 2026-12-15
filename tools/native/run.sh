#!/bin/bash
# isim native: boot and measure an already built setup (tools/native/build.sh has run once).
# Stops the device, optionally rebuilds the guest shims and/or mtlvk, recreates the device, boots it, prints the
# times to first frame and to the home screen, takes screenshots at home+N s, measures the container and stops it.
# Output (log, screenshots) goes to $ISIM_WORK/runs/<timestamp>/.
#
# usage: tools/native/run.sh [--shims] [--mtlvk] [--no-device] [--make-golden] [--scope] [--bootline] [--keep] [SECONDS...]
#        tools/native/run.sh suspend [--reclaim[=SIZE]] | resume | scope
#   --shims      rebuild host/<name>/arm64 first (after changing host/)
#   --mtlvk      rebuild linux/mtlvk first (after changing linux/mtlvk)
#   --no-device  boot the existing device as it is (a warm boot) instead of recreating it (a first boot)
#   --make-golden  first (re)make the golden of this job set from a settled cold boot (build.sh golden), then
#                measure a first boot of a device seeded from it
#   --scope      boot in the systemd --user slice isim-<device>.slice (ISIM_SCOPE=1), so it can be suspended
#   --bootline   after the screenshots, write the boot's critical path (tools/native/lean/bootline.py) to bootline.txt
#   --keep       leave the device running at the end (default: shut it down; implied by --scope)
#   SECONDS      screenshot offsets after the home screen (default: 0 3 10)
#   suspend      freeze the device's slice (instant: no state is saved, the processes just stop being scheduled);
#                --reclaim[=SIZE] then pushes SIZE (default all) of its memory out through memory.reclaim
#   resume       thaw it (prints the thaw time and memory); scope: its state and memory
# A new device is seeded from $ISIM_WORK/golden/<key> when that exists (ISIM_GOLDEN=0: from scratch).
# Environment: as tools/native/build.sh (ISIM_WORK, ISIM_DEVICE, ISIM_JOBSET, ISIM_METAL, ISIM_PARK, ...).
# (This replaces m3's runboot.sh / bootshots.sh / measure.sh; docs/native/RESUME.md for suspend/resume.)
set -euo pipefail
N=$(cd "$(dirname "$0")" && pwd)
W=${ISIM_WORK:-$HOME/isim-native}
export ISIM_WORK=$W
DEV=${ISIM_DEVICE:-$W/devices/iphone}
case ${1:-} in
suspend)
	shift
	for a in "$@"; do
		case $a in
		--reclaim) export ISIM_RECLAIM=all ;;
		--reclaim=*) export ISIM_RECLAIM=${a#--reclaim=} ;;
		*) echo "usage: $0 suspend [--reclaim[=SIZE]]" >&2; exit 2 ;;
		esac
	done
	exec "$N/build.sh" suspend ;;
resume|scope) exec "$N/build.sh" "$1" ;;
esac
pre=() mk=device keep= shots=() gold= bl=
for a in "$@"; do
	case $a in
	--shims) pre+=(shims) ;;
	--mtlvk) pre+=(mtlvk) ;;
	--no-device) mk= ;;
	--make-golden) gold=golden ;;
	--scope) export ISIM_SCOPE=1; keep=1 ;;
	--bootline) bl=1 ;;
	--keep) keep=1 ;;
	*[!0-9.]* | "") echo "usage: $0 [--shims] [--mtlvk] [--no-device] [--make-golden] [--scope] [--bootline] [--keep] [SECONDS...]" >&2; exit 2 ;;
	*) shots+=("$a") ;;
	esac
done
[ ${#shots[@]} -gt 0 ] || shots=(0 3 10)
run=$W/runs/$(date +%Y%m%d-%H%M%S)
mkdir -p "$run"
exec > >(tee "$run/run.log") 2>&1
echo "run: $run"
"$N/build.sh" shutdown "${pre[@]}" $gold $mk boot home
th=$(cat "$W/run/home.t")
for s in "${shots[@]}"; do
	python3 - "$th" "$s" <<'EOF'
import sys, time
t = float(sys.argv[1]) + float(sys.argv[2]) - time.time()
if t > 0:
    time.sleep(t)
EOF
	out=$run/$(basename "$DEV")-h$s.png
	python3 "$N/simfb2png.py" "$DEV/simfb.ring" "$out" --wait 2 >/dev/null && echo "shot $out (home+$s s)"
done
if [ -n "$bl" ]; then
	python3 "$N/lean/bootline.py" "$DEV" --t0 "$(ls -t "$W"/runs/boot-*.t0 | head -1)" --frame "$W/run/frame.t" \
		--home "$W/run/home.t" > "$run/bootline.txt" 2>&1 && sed -n '1,4p;/^slowest/,/^before home/p' "$run/bootline.txt" \
		|| echo "bootline failed: $run/bootline.txt"
	echo "bootline: $run/bootline.txt"
fi
"$N/build.sh" measure
[ -n "$keep" ] || "$N/build.sh" shutdown
[ "${ISIM_SCOPE:-0}" != 1 ] || "$N/build.sh" scope
echo "run: done, log $run/run.log"

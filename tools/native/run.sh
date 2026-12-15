#!/bin/bash
# isim native: boot and measure an already built setup (tools/native/build.sh has run once).
# Stops the device, optionally rebuilds the guest shims and/or mtlvk, recreates the device, boots it, prints the
# times to first frame and to the home screen, takes screenshots at home+N s, measures the container and stops it.
# Output (log, screenshots) goes to $ISIM_WORK/runs/<timestamp>/.
#
# usage: tools/native/run.sh [--shims] [--mtlvk] [--no-device] [--make-golden] [--keep] [SECONDS...]
#   --shims      rebuild host/<name>/arm64 first (after changing host/)
#   --mtlvk      rebuild linux/mtlvk first (after changing linux/mtlvk)
#   --no-device  boot the existing device as it is (a warm boot) instead of recreating it (a first boot)
#   --make-golden  first (re)make the golden of this job set from a settled cold boot (build.sh golden), then
#                measure a first boot of a device seeded from it
#   --keep       leave the device running at the end (default: shut it down)
#   SECONDS      screenshot offsets after the home screen (default: 0 3 10)
# A new device is seeded from $ISIM_WORK/golden/<key> when that exists (ISIM_GOLDEN=0: from scratch).
# Environment: as tools/native/build.sh (ISIM_WORK, ISIM_DEVICE, ISIM_JOBSET, ISIM_METAL, ISIM_PARK, ...).
# (This replaces m3's runboot.sh / bootshots.sh / measure.sh.)
set -euo pipefail
N=$(cd "$(dirname "$0")" && pwd)
W=${ISIM_WORK:-$HOME/isim-native}
export ISIM_WORK=$W
DEV=${ISIM_DEVICE:-$W/devices/iphone}
pre=() mk=device keep= shots=() gold=
for a in "$@"; do
	case $a in
	--shims) pre+=(shims) ;;
	--mtlvk) pre+=(mtlvk) ;;
	--no-device) mk= ;;
	--make-golden) gold=golden ;;
	--keep) keep=1 ;;
	*[!0-9.]* | "") echo "usage: $0 [--shims] [--mtlvk] [--no-device] [--make-golden] [--keep] [SECONDS...]" >&2; exit 2 ;;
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
"$N/build.sh" measure
[ -n "$keep" ] || "$N/build.sh" shutdown
echo "run: done, log $run/run.log"

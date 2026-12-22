#!/bin/bash
# tools/native/lean/park.sh OUT [--apps BID,...] [--park-secs S]: the park lifecycle of a booted device, through the
# isim CLI (docs/native/RESUME.md "Park and prewarm"). Run it on a device that is up at Home (bench.sh does).
#   1. isim stop: freeze + full reclaim (wall time), host MemAvailable and zram before / after
#   2. parked profile over S s (default 60): CPU, wakeups and memory of the frozen device
#   3. isim boot: the thaw (wall time), then a swipe: thaw -> first frame
#   4. the checklist after the thaw: Home, swipes, Today View, Spotlight, each app once (workload.py)
#   5. isim prewarm --apps: the apps launched in the background, then parked once quiet; isim boot, a swipe; each app
#      to the front (workload.py front-apps), and the idle cost of the prewarmed apps
# Writes OUT/park/ and appends summary lines to OUT/summary.txt. Leaves the device up.
set -uo pipefail
N=$(cd "$(dirname "$0")/.." && pwd)
L=$N/lean
OUT=${1:?usage: park.sh OUT [--apps BID,...] [--park-secs S]}
shift
apps=com.apple.Preferences,com.apple.mobilesafari,com.apple.Maps,com.apple.mobileslideshow
psecs=60
while [ $# -gt 0 ]; do
	case $1 in
	--apps) apps=$2; shift ;;
	--park-secs) psecs=$2; shift ;;
	*) echo "park.sh: unknown $1" >&2; exit 2 ;;
	esac
	shift
done
DEV=${ISIM_DEVICE:?ISIM_DEVICE}
I=$N/isim
P=$OUT/park
mkdir -p "$P"
S=$OUT/summary.txt
sum() { echo "$*" | tee -a "$S"; }
now() { date +%s%N; }
# timed CMD...: runs it into $P/<step>.txt, sets MS (wall ms) and RC
timed() {
	local step=$1 t
	shift
	t=$(now)
	"$@" > "$P/$step.txt" 2>&1
	RC=$?
	MS=$((($(now) - t) / 1000000))
	echo "$step: ${MS} ms rc $RC: $(tail -1 "$P/$step.txt")" >> "$P/park.log"
}
avail() { awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo; }
zram() { [ -r /sys/block/zram0/mm_stat ] && awk '{printf "zram orig %d MB compr %d MB used %d MB", $1/1048576, $2/1048576, $3/1048576}' /sys/block/zram0/mm_stat || echo "no zram"; }

"$I" status > "$P/status-before.txt" 2>&1
a0=$(avail) z0=$(zram)
timed stop "$I" stop
park_ms=$MS park_rc=$RC
sleep 3
a1=$(avail) z1=$(zram)
"$I" status > "$P/status-parked.txt" 2>&1
sum "park: isim stop ${park_ms} ms (rc $park_rc: $(tail -1 "$P/stop.txt")); host MemAvailable ${a0} -> ${a1} MB; $z0 -> $z1"
python3 "$L/devprofile.py" "$DEV" --secs "$psecs" --label parked --out "$P/parked.json" > "$P/parked.txt" 2>&1
sum "parked ${psecs} s: $(head -1 "$P/parked.txt")"
sum "      $(grep -m1 "^cgroup:" "$P/parked.txt")"
timed boot "$I" boot
sum "thaw: isim boot ${MS} ms (rc $RC: $(tail -1 "$P/boot.txt"))"
python3 "$L/workload.py" "$DEV" --out "$P/thaw" --steps swipe1 > "$P/thaw-swipe.txt" 2>&1
sum "      first swipe after the thaw: $(grep '^swipe-left' "$P/thaw-swipe.txt" | tr -s ' ')"
python3 "$L/workload.py" "$DEV" --out "$P/checklist" --steps home,swipes,today,spotlight,apps --repeat 1 --apps "$apps" \
	> "$P/checklist.txt" 2>&1
sum "checklist after the thaw: $(grep -cE '^(launch|today|spotlight|swipe|home)' "$P/checklist.txt") steps; $(grep -E '^launch-' "$P/checklist.txt" | awk '{printf "%s first %s ms; ", $1, $3}')"
# prewarm: the apps in the background, then parked; thaw; each app to the front
timed prewarm env ISIM_PREWARM_SETTLE=10 "$I" prewarm --apps "$apps"
sum "prewarm --apps: ${MS} ms (rc $RC: $(tail -1 "$P/prewarm.txt"))"
sum "      $(grep -m1 '^isim: prewarm: ' "$P/prewarm.txt")"
timed boot2 "$I" boot
sum "thaw after prewarm: isim boot ${MS} ms (rc $RC)"
python3 "$L/workload.py" "$DEV" --out "$P/thaw2" --steps swipe1 > "$P/thaw2-swipe.txt" 2>&1
sum "      first swipe after the prewarm thaw: $(grep '^swipe-left' "$P/thaw2-swipe.txt" | tr -s ' ')"
python3 "$L/devprofile.py" "$DEV" --secs 15 --label prewarmed-idle --out "$P/prewarmed-idle.json" > "$P/prewarmed-idle.txt" 2>&1
sum "idle with prewarmed apps: $(head -1 "$P/prewarmed-idle.txt")"
python3 "$L/workload.py" "$DEV" --out "$P/front" --steps front-apps --apps "$apps" > "$P/front.txt" 2>&1
sum "prewarmed apps to the front: $(grep -E '^warm-launch-' "$P/front.txt" | awk '{printf "%s first %s ms settled %s ms; ", $1, $3, $6}')"
"$I" status > "$P/status-after.txt" 2>&1
exit 0

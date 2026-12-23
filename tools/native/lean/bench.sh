#!/bin/bash
# tools/native/lean/bench.sh OUT [--quick] [--no-workload] [--no-suspend] [--no-park] [--lab]: one measured boot of
# $ISIM_DEVICE (docs/native/LEAN.md "Measuring"). Uses build.sh with its environment (ISIM_WORK, ISIM_DEVICE,
# ISIM_METAL, ...) and ISIM_SCOPE=1, so the device's processes are one systemd slice.
#   1. boot + home (build.sh), then home settled (workload.py settle: the last frame change before 3 quiet s),
#      process start times (devprofile.py --starts), launchd's critical path (bootline.py)
#   2. idle profile, 30 s (devprofile.py --dedup: memory per process and kind, CPU, wakeups, mergeable pages)
#   2b. LEAN_KSM=1 (a device booted with ISIM_KSM=1): same-page merging with the host's ksmd (ksm-bench.sh, sudo -n)
#   3. workload (workload.py: swipes, Today View, Spotlight, Settings/Safari/Maps/Photos twice), then idle again
#   4. drag latency (host/simfb/drag_latency.py, also with --no-workload), suspend + full reclaim, resume, a swipe
#      after the thaw
#   5. the park lifecycle through the isim CLI (park.sh: isim stop, parked profile, isim boot, the checklist after the
#      thaw, isim prewarm --apps and the prewarmed apps to the front)
#   6. disk footprint, logs, shutdown
# LEAN_TOUCHTRACE=1: the touch trace (touchtrace.py) over the drag: where a drag's first changed frame spends its time.
# LEAN_SPAWNPROF=1: after the idle profile, where a process spawn goes (spawnprof.py: a probe spawned through the openurl
# job, with and without the inserted libraries, with dyld's prints; the child's CPU / run-queue / blocked time).
# LEAN_HOSTLOAD=N: N busy loops on the host during the workload and the drag (a build next to the simulator), so the
# device's own scheduling under contention shows; the idle profiles stay unloaded.
# --quick: 1 and a 15 s profile only (a first boot that seeds the device). Everything goes to OUT; a summary line per
# phase is appended to OUT/summary.txt.
# --lab: a rule of our test lab, where nothing may play sound: stops (status 2) before the boot and after it unless every
# sound output is at 0 % and muted. Without it, your sound is not looked at.
set -uo pipefail
N=$(cd "$(dirname "$0")/.." && pwd)
L=$N/lean
X=$(cd "$N/../.." && pwd)
OUT=${1:?usage: bench.sh OUT [--quick] [--no-workload] [--no-suspend] [--no-park] [--lab]}
shift
quick= wl=1 sus=1 park=1 lab=
for a in "$@"; do
	case $a in --quick) quick=1 ;; --no-workload) wl= ;; --no-suspend) sus= ;; --no-park) park= ;; --lab) lab=1 ;; *) echo "bench.sh: unknown $a" >&2; exit 2 ;; esac
done
W=${ISIM_WORK:?ISIM_WORK}
DEV=${ISIM_DEVICE:?ISIM_DEVICE}
export ISIM_SCOPE=${ISIM_SCOPE:-1}
mkdir -p "$OUT"
S=$OUT/summary.txt
# LEAN_TOUCHTRACE=1: libsimshim's touch trace in SpringBoard during this boot (host/simshim/compat/simshim_touchtrace.c:
# on when the directory exists as the process starts); after the drag, touchtrace.py lines it up with drag.csv
TT=$DEV/data/tmp/isim-touchtrace
rm -rf "$TT"
[ "${LEAN_TOUCHTRACE:-0}" = 0 ] || mkdir -p "$TT"
log() { echo "[$(date +%T)] $*" | tee -a "$OUT/bench.log"; }
B() { "$N/build.sh" "$@" >> "$OUT/bench.log" 2>&1; }
sum() { echo "$*" | tee -a "$S"; }
# --lab. Read only. A sink can be an AirPlay link to someone's desktop, so nothing here ever sets one: "audible" names the
# first sink that is not muted at 0 (or whose state cannot be read) and is false when there is none.
audible() {
	local s v
	if command -v pactl >/dev/null && env -u PULSE_SERVER pactl info >/dev/null 2>&1; then
		for s in $(env -u PULSE_SERVER pactl list short sinks 2>/dev/null | cut -f1); do
			v=$(LC_ALL=C env -u PULSE_SERVER pactl get-sink-volume "$s" 2>/dev/null | grep -oE '[0-9]+%' | sort -u | tr '\n' ' ')
			if [ "$v" != '0% ' ] || ! LC_ALL=C env -u PULSE_SERVER pactl get-sink-mute "$s" 2>/dev/null | grep -q 'Mute: yes'; then
				echo "sink $s is not muted at 0"; return 0
			fi
		done
	elif command -v wpctl >/dev/null; then
		s=$(wpctl status 2>/dev/null | sed -n '/Sinks:/,/Sources:/p' | grep 'vol:' | grep -v 'vol: 0\.00 MUTED' | head -1)
		[ -z "$s" ] || { echo "not muted at 0: $s"; return 0; }
	fi
	return 1
}
quiet() { local why; [ -n "$lab" ] || return 0; ! why=$(audible) || { echo "bench: $why: stopped"; exit 2; }; }
HL=()
hostload() { # on | off: LEAN_HOSTLOAD busy loops (killed by pid)
	if [ "$1" = off ]; then
		[ ${#HL[@]} = 0 ] || { kill "${HL[@]}" 2> /dev/null; wait "${HL[@]}" 2> /dev/null; }
		HL=()
		return 0
	fi
	local i
	for i in $(seq "${LEAN_HOSTLOAD:-0}"); do sh -c 'while :; do :; done' & HL+=($!); done
	return 0
}
trap 'hostload off' EXIT
collect() {
	cp "$W/runs/mtlvk.log" "$OUT/" 2>/dev/null
	local b
	b=$(ls -t "$W"/runs/boot-*.log 2>/dev/null | head -1)
	[ -z "$b" ] || cp "$b" "$OUT/boot.log"
	mkdir -p "$OUT/joblogs"
	for f in "$DEV"/data/var/log/*.log; do [ -f "$f" ] && tail -c 400000 "$f" > "$OUT/joblogs/${f##*/}"; done
	ls "$DEV"/data/var/log/ > "$OUT/joblogs.txt" 2>/dev/null
	return 0
}

quiet
log "bench $OUT: device $DEV jobset ${ISIM_JOBSET:-lean} metal ${ISIM_METAL:-} quiet ${ISIM_QUIET:-0}"
timeout 120 "$N/build.sh" shutdown >> "$OUT/bench.log" 2>&1
dmesg_faults() { (sudo -n dmesg 2>/dev/null || dmesg 2>/dev/null) | grep -icE "GPU fault|dart.*fault|iommu.*fault|agx.*fault"; }
f0=$(dmesg_faults)
if ! B boot home; then
	log "BOOT OR HOME FAILED (see bench.log)"
	sum "boot: FAILED"
	collect
	timeout 120 "$N/build.sh" shutdown >> "$OUT/bench.log" 2>&1
	exit 1
fi
quiet
T0F=$(ls -t "$W"/runs/boot-*.t0 | head -1)
T0=$(cat "$T0F")
d() { python3 -I -c "import sys; print('%.2f' % (float(sys.argv[1]) - float(sys.argv[2])))" "$1" "$T0"; }
frame=$(d "$(cat "$W/run/frame.t")")
home=$(d "$(cat "$W/run/home.t")")
python3 "$L/workload.py" "$DEV" --out "$OUT" --steps settle --t0 "$T0" > "$OUT/settle.txt" 2>&1
settled=$(python3 -I -c "import json,sys; s=json.load(open(sys.argv[1]))['steps'][0]; print('%.2f' % (s['settled_ms']/1000) if s.get('settled_ms') else '?')" "$OUT/workload.json" 2>/dev/null)
mv "$OUT/workload.json" "$OUT/settle.json" 2>/dev/null
python3 "$L/devprofile.py" "$DEV" --starts "$T0" > "$OUT/starts.txt" 2>&1
first() { awk -v n="$1" '$4 == n { print $1; exit }' "$OUT/starts.txt"; }
sum "boot: darlingserver $(first darlingserver) s, launchd_sim $(first launchd_sim) s, backboardd $(first backboardd) s, SpringBoard $(first SpringBoard) s, first frame $frame s, home (boot logo dismissed) $home s, home settled ${settled} s"
python3 "$L/bootline.py" "$DEV" --t0 "$T0F" --frame "$W/run/frame.t" --home "$W/run/home.t" > "$OUT/bootline.txt" 2>&1 || true
grep -E "^(mtlvk startup|mtlvk:)" "$W/runs/mtlvk.log" 2>/dev/null | head -40 > "$OUT/mtlvk-startup.txt"
log "idle profile"
sleep 5
secs=30 dd=--dedup
[ -z "$quick" ] || secs=15 dd=
python3 "$L/devprofile.py" "$DEV" --secs "$secs" $dd $([ -z "$quick" ] && echo --why) --label idle --out "$OUT/idle.json" > "$OUT/idle.txt" 2>&1
sum "idle: $(head -1 "$OUT/idle.txt")"
sum "      $(grep -m1 '^cgroup:' "$OUT/idle.txt")"
[ -n "$quick" ] || sum "      $(grep -m1 '^anon pages' "$OUT/idle.txt")"
if [ -z "$quick" ] && [ "${LEAN_SPAWNPROF:-0}" = 1 ]; then
	log "spawn profile"
	python3 "$L/spawnprof.py" "$DEV" "$OUT/spawnprof" -n "${LEAN_SPAWNPROF_N:-8}" > "$OUT/spawnprof.txt" 2>&1
	sed 's/^/spawn: /' "$OUT/spawnprof.txt" | tee -a "$S"
fi
if [ -z "$quick" ] && [ "${LEAN_KSM:-0}" = 1 ]; then
	log "same-page merging"
	"$L/ksm-bench.sh" "$OUT" >> "$OUT/bench.log" 2>&1
fi
if [ -z "$quick" ] && [ -n "$wl" ]; then
	log "workload"
	[ "${LEAN_HOSTLOAD:-0}" = 0 ] || sum "host load: $LEAN_HOSTLOAD busy loops during the workload and the drag ($(nproc) CPUs)"
	hostload on
	python3 "$L/workload.py" "$DEV" --out "$OUT/workload" > "$OUT/workload.txt" 2>&1
	hostload off
	sum "workload: $(tail -1 "$OUT/workload.txt")"
	grep -E "^launch-|^today-view|^spotlight-open|^swipe-left-0" "$OUT/workload.txt" | sed 's/^/   /' | tee -a "$S"
	sleep 10
	python3 "$L/devprofile.py" "$DEV" --secs 30 --label after-workload --out "$OUT/after.json" > "$OUT/after.txt" 2>&1
	sum "after workload: $(head -1 "$OUT/after.txt")"
fi
if [ -z "$quick" ]; then
	# submit_to_publish: from CA's present to simfb's publish (the GPU work and simfb's refresh-slot wait)
	hostload on
	python3 "$X/host/simfb/drag_latency.py" "$DEV" -n 5 > "$OUT/drag.csv" 2> "$OUT/drag.err"
	hostload off
	sum "drag: $(python3 -I - "$OUT/drag.csv" <<-'EOF'
	import csv, statistics, sys
	rows = list(csv.reader(open(sys.argv[1])))
	hdr = rows[0] if rows else []
	out = []
	for col in ("move_to_submit_ms", "submit_to_publish_ms", "move_to_publish_ms", "move_to_changed_publish_ms"):
	    vals = []
	    for r in rows[1:]:
	        try: vals.append(float(r[hdr.index(col)]))
	        except (ValueError, IndexError): pass
	    out.append("%s median %.1f (n=%d)" % (col, statistics.median(vals), len(vals)) if vals else col + " n/a")
	print("; ".join(out))
	EOF
	)"
	if [ -d "$TT" ]; then
		cp -a "$TT" "$OUT/touchtrace" && rm -rf "$TT"
		python3 "$L/touchtrace.py" "$OUT/drag.csv" "$OUT/touchtrace" --json "$OUT/touchtrace.json" > "$OUT/touchtrace.txt" 2>&1
		sum "touchtrace: $(grep -E '^(hops|touchtrace)' "$OUT/touchtrace.txt" | tr '\n' ' ')"
	fi
fi
if [ -z "$quick" ] && [ -n "$sus" ]; then
	log "suspend / resume"
	ISIM_RECLAIM=all "$N/build.sh" suspend > "$OUT/suspend.txt" 2>&1
	sleep 3
	"$N/build.sh" resume > "$OUT/resume.txt" 2>&1
	python3 "$L/workload.py" "$DEV" --out "$OUT/resume-shots" --steps swipe1 > "$OUT/resume-swipe.txt" 2>&1
	sum "suspend: $(grep -E 'frozen in|reclaim .* took' "$OUT/suspend.txt" | tr -s ' ' | tr '\n' ';') $(grep memory "$OUT/suspend.txt" | tail -1 | tr -s ' ')"
	sum "resume: $(grep 'thawed in' "$OUT/resume.txt" | tr -s ' ') first swipe after thaw: $(grep swipe-left "$OUT/resume-swipe.txt" | tr -s ' ')"
fi
if [ -z "$quick" ] && [ -n "$park" ] && [ -n "$sus" ]; then
	log "park lifecycle"
	"$L/park.sh" "$OUT" ${LEAN_PARK_SECS:+--park-secs "$LEAN_PARK_SECS"} >> "$OUT/bench.log" 2>&1
fi
log "disk"
{
	echo "device (apparent / allocated):"; du -s --apparent-size -m "$DEV" "$DEV/data" 2>/dev/null; du -s -m "$DEV" "$DEV/data" 2>/dev/null
	for p in "$W/golden" "${DPREFIX:-$W/dprefix}" "$W/dinst"; do [ -e "$p" ] && du -s -m "$p" 2>/dev/null; done
	command -v btrfs > /dev/null && btrfs filesystem du -s "$DEV" 2>/dev/null
	df -m "$DEV" | tail -1
} > "$OUT/disk.txt" 2>&1
sum "disk: device $(du -s -m "$DEV" 2>/dev/null | cut -f1) MB allocated ($(du -s --apparent-size -m "$DEV" 2>/dev/null | cut -f1) MB apparent)$(command -v btrfs > /dev/null && btrfs filesystem du -s "$DEV" 2>/dev/null | tail -1 | awk '{print ", btrfs exclusive " $2}')"
collect
timeout 120 "$N/build.sh" shutdown >> "$OUT/bench.log" 2>&1
f1=$(dmesg_faults)
sum "gpu faults: before $f0 after $f1"
log "done"

#!/bin/bash
# tools/native/lean/ksm-bench.sh OUT: same-page merging on a device booted with ISIM_KSM=1 (docs/native/LEAN.md "One
# copy of identical pages"). Needs `sudo -n` for /sys/kernel/mm/ksm: it changes the whole computer's
# settings, so that is its owner's decision.
#   1. the device's profile before merging (15 s)
#   2. saves the host's ksm settings (to $KSM_ORIG, default OUT/ksm.orig), starts ksmd (run=1, pages_to_scan
#      $KSM_PAGES (500), sleep_millisecs $KSM_SLEEP (20), use_zero_pages 1), waits until pages_sharing settles
#      (at most $KSM_WAIT s, 180), with ksmd's CPU over that time
#   3. the profile with ksmd running, then ksmd stopped (run=0 keeps what is merged): its profile and wakeups
#   4. unmerges (run=2) and restores every saved setting; the profile after
# Appends to OUT/summary.txt; writes OUT/ksm/. `ksm-bench.sh --restore ORIG` only restores saved settings (a kit's
# cleanup, if a run stopped in the middle).
set -uo pipefail
N=$(cd "$(dirname "$0")/.." && pwd)
L=$N/lean
K=${KSM_SYSFS:-/sys/kernel/mm/ksm}   # KSM_SYSFS / KSM_SUDO: for tests
SUDO=${KSM_SUDO-sudo -n}
if [ "${1:-}" = --restore ]; then
	ORIG=${2:?--restore ORIG} P=$(mktemp -d "${TMPDIR:-/var/tmp}/ksm-restore.XXXXXX")
	OUT=$P DEV=
else
	OUT=${1:?usage: ksm-bench.sh OUT | --restore ORIG}
	DEV=${ISIM_DEVICE:?ISIM_DEVICE}
	P=$OUT/ksm
fi
mkdir -p "$P"
S=$OUT/summary.txt
ORIG=${ORIG:-${KSM_ORIG:-$P/ksm.orig}}
sum() { echo "$*" | tee -a "$S"; }
KNOBS="pages_to_scan sleep_millisecs use_zero_pages smart_scan run"
setk() { echo "$2" | $SUDO tee "$K/$1" > /dev/null 2>> "$P/ksm.err"; }
restore() {
	[ -s "$ORIG" ] || return 0
	setk run 2   # unmerge everything first (run=0 would keep the merged pages)
	for _ in $(seq "${KSM_UNMERGE_WAIT:-60}"); do [ "$(cat "$K/pages_sharing")" = 0 ] && break; sleep 1; done
	local k v
	while read -r k v; do [ "$k" = run ] || setk "$k" "$v"; done < "$ORIG"
	while read -r k v; do [ "$k" != run ] || setk run "$v"; done < "$ORIG"
	echo "restored: $(for k in $KNOBS; do printf '%s=%s ' "$k" "$(cat "$K/$k" 2>/dev/null)"; done)" | tee -a "$P/ksm.log"
	rm -f "$ORIG"
}
prof() { python3 "$L/devprofile.py" "$DEV" --secs 15 --label "$1" --out "$P/$1.json" > "$P/$1.txt" 2>&1; head -1 "$P/$1.txt"; }
ksmstat() { python3 "$L/ksm.py" status "$DEV" > "$P/$1-status.txt" 2>&1; tail -1 "$P/$1-status.txt"; }
ticks() { awk '{print $14 + $15}' "/proc/$(pgrep -x ksmd | head -1)/stat" 2>/dev/null || echo 0; }

if [ "${1:-}" = --restore ]; then
	restore
	cat "$P/ksm.log" 2>/dev/null
	rm -rf "$P"
	exit 0
fi
[ -d "$K" ] || { sum "ksm: no $K"; exit 0; }
$SUDO true 2>/dev/null || { sum "ksm: no sudo -n; skipped (devprofile --dedup gives the projection)"; exit 0; }
sum "ksm opt-in: $(ksmstat optin)"
sum "ksm before: $(prof before)"
[ -s "$ORIG" ] || for k in $KNOBS; do [ -r "$K/$k" ] && echo "$k $(cat "$K/$k")"; done > "$ORIG"
trap restore EXIT
cat "$ORIG" > "$P/ksm.orig.txt"
setk pages_to_scan "${KSM_PAGES:-500}"; setk sleep_millisecs "${KSM_SLEEP:-20}"; setk use_zero_pages 1
t0=$(date +%s.%N) c0=$(ticks)
setk run 1
last=-1 stable=0
for i in $(seq "${KSM_WAIT:-180}"); do
	sleep 1
	cur=$(cat "$K"/pages_sharing)
	echo "$i s: pages_shared $(cat "$K"/pages_shared) pages_sharing $cur full_scans $(cat "$K"/full_scans) zero $(cat "$K"/ksm_zero_pages 2>/dev/null)" >> "$P/ksm.log"
	if [ "$cur" -gt 0 ] && [ $((cur - last)) -le $((cur / 200)) ] && [ "$(cat "$K"/full_scans)" -ge 2 ]; then
		stable=$((stable + 1)); [ "$stable" -ge 5 ] && break
	else stable=0; fi
	last=$cur
done
c1=$(ticks) t1=$(date +%s.%N)
conv=$(python3 -I -c "import sys; print(round(float(sys.argv[2]) - float(sys.argv[1]), 1))" "$t0" "$t1")
hz=$(getconf CLK_TCK)
sum "ksm merging: converged in ${conv} s ($(tail -1 "$P/ksm.log")); ksmd CPU $(python3 -I -c "print(round(($c1 - $c0) / $hz / $conv * 100, 1))")% of a core meanwhile"
sum "ksm merged: $(ksmstat merged); general_profit $(($(cat "$K"/general_profit 2>/dev/null || echo 0) / 1048576)) MB"
sum "ksm running: $(prof running)"
setk run 0
sleep 2
sum "ksm stopped (run=0, merged pages kept): $(prof stopped); $(ksmstat stopped)"
restore
trap - EXIT
sum "ksm restored and unmerged: $(prof unmerged)"

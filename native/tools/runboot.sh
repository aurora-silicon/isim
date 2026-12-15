#!/bin/bash
# runboot.sh <devdir> [tag]: fresh boot of a device in the isim tree; logs to work/runs/<tag>.log, prints time to first frame
I=/var/tmp/isim
D=${1:-$I/work/dev2}
T=${2:-boot-$(date +%H%M%S)}
$I/bin/darling-isim shutdown >/dev/null 2>&1
[ -d "$D/data/var/log" ] && mv "$D/data/var/log" "$I/work/runs/$T-prevlogs"
mkdir -p "$D/data/var/log"
rm -f "$D/simfb.ring"*
t0=$(date +%s.%N)
echo "$t0" > "$I/work/runs/$T.t0"
cd $I && setsid -f sh -c "timeout ${ISIM_BOOT_TIMEOUT:-1800} bin/darling-isim shell /Volumes/SystemRoot$D/boot.sh > work/runs/$T.log 2>&1; echo rc=\$? >> work/runs/$T.log" < /dev/null
for i in $(seq 300); do
	[ -e "$D/simfb.ring" ] && break
	sleep 0.5
done
t1=$(date +%s.%N)
echo "first frame after $(echo "$t1 - $t0" | bc) s ($T)"

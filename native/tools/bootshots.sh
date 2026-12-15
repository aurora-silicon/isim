#!/bin/bash
# bootshots.sh <devdir> <run> [shots...]: runboot, print home time, then take simfb PNGs at home+N s
W=/var/tmp/isim/work; D=$1; T=$2; shift 2
cd $W && tools/runboot.sh $D $T </dev/null >/dev/null 2>&1 || true
cat runs/$T.t0 >/dev/null; t0=$(cat runs/$T.t0)
for i in $(seq 600); do grep -q "Dismissing boot logo" $D/data/var/log/com.apple.backboardd.log 2>/dev/null && break; sleep 0.25; done
th=$(date +%s.%N); echo "home after $(echo "$th - $t0" | bc) s ($T)"
for s in ${@:-0 3 10}; do
	while [ $(echo "$(date +%s.%N) < $th + $s" | bc) = 1 ]; do sleep 0.1; done
	python3 /var/tmp/isim/stage/graphics/linux-aarch64/simfb2png.py $D/simfb.ring runs/$T-h$s.png --wait 2 >/dev/null 2>&1
	echo "shot runs/$T-h$s.png"
done

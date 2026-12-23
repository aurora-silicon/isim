#!/usr/bin/env bash
# isim native: A/B of mtlvk's startup on a Metal device (one made with ISIM_METAL=all), on warm boots of that device
# (run.sh --no-device), so only mtlvk changes between rows:
#   cold    the device's GPU caches emptied before the boot: mtlvk's (pipeline cache blob + lowerings) and Mesa's
#           shader cache, both under ISIM_MTLVK_CACHE
#   coldv   only mtlvk's emptied (Mesa's shader cache kept warm): what mtlvk's own cache saves on top of Mesa's
#   warm    the cache the boot before left (N boots)
#   early   warm, with ISIM_MTLVK_EARLY=1 (mtlvk listens before it opens Vulkan; with --early, N boots)
# Each row: from the boot's t0 (build.sh boot), when mtlvk was listening, the first metalhostd connection, first
# render pipeline, first command buffer and its completion, the first frame simfb presented (the ring's first slot
# time) and the home screen; plus mtlvk's own split (exec->main, Vulkan instance, devices, device incl. the cache's
# seed) and its pipeline counters at its last line (pipelines made / ms in the driver, functions lowered / ms in
# the translator, lowerings and render records read from the cache).
#
# usage: tools/native/mtlvk-ab.sh [--runs N] [--early] [--bin MTLVK] [--out DIR]
#   --runs N     warm (and early) boots per variant (default 2)
#   --bin PATH   the mtlvk to test (ISIM_MTLVK_BIN; default linux/mtlvk/target/release/mtlvk)
#   --out DIR    where logs and the table go (default $ISIM_WORK/runs/mtlvk-ab-<time>)
# Environment as build.sh (ISIM_WORK, ISIM_DEVICE, ...). Shuts down whatever runs in the holder first, and leaves the
# device shut down.
set -euo pipefail
N=$(cd "$(dirname "$0")" && pwd)
W=${ISIM_WORK:-$HOME/isim-native}
export ISIM_WORK=$W
DEV=${ISIM_DEVICE:-$W/devices/iphone}
runs=2 early=0 out=
while [ $# -gt 0 ]; do
	case $1 in
	--runs) runs=${2:?}; shift ;;
	--early) early=1 ;;
	--bin) export ISIM_MTLVK_BIN; ISIM_MTLVK_BIN=$(realpath "${2:?}"); shift ;;
	--out) out=${2:?}; shift ;;
	*) echo "usage: $0 [--runs N] [--early] [--bin MTLVK] [--out DIR]" >&2; exit 2 ;;
	esac
	shift
done
grep -q X86SIM_MTLVK_SOCKET "$DEV/LaunchDaemons/com.x86sim.metalhostd.plist" 2>/dev/null \
	|| { echo "mtlvk-ab: $DEV does not use Metal (make it with ISIM_METAL=all)" >&2; exit 1; }
cache=${ISIM_MTLVK_CACHE:-$DEV/data/var/isim/mtlvk}
[ "$cache" != 0 ] || { echo "mtlvk-ab: ISIM_MTLVK_CACHE=0 leaves nothing to compare" >&2; exit 1; }
out=${out:-$W/runs/mtlvk-ab-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$out"
export ISIM_MEASURE_SECS=${ISIM_MEASURE_SECS:-1}
echo "mtlvk-ab: $out (device $DEV, mtlvk ${ISIM_MTLVK_BIN:-default}, cache $cache)"

# the first frame simfb presents in the boot's new ring: polled every 5 ms (a reader's want_ns kept up, as a viewer's)
ring_watch() { # ring_watch <outfile>
	python3 -I - "$DEV/simfb.ring" "$1" <<-'EOF' &
	import mmap, os, struct, sys, time
	ring, outp = sys.argv[1], sys.argv[2]
	end = time.time() + 900
	while time.time() < end and not os.path.exists(ring):
	    time.sleep(0.005)
	m = None
	while time.time() < end:
	    try:
	        fd = os.open(ring, os.O_RDWR)
	        size = os.fstat(fd).st_size
	        if size >= 4096:
	            m = mmap.mmap(fd, size)
	        os.close(fd)
	    except OSError:
	        pass
	    if m and struct.unpack_from("<I", m, 0)[0] == 0x52424653:
	        break
	    m = None
	    time.sleep(0.005)
	first = None
	while m and time.time() < end:
	    struct.pack_into("<Q", m, 48, time.clock_gettime_ns(time.CLOCK_REALTIME) + 3_000_000_000)
	    seq, latest = struct.unpack_from("<QI", m, 32)
	    if seq:
	        nslots = struct.unpack_from("<I", m, 8)[0]
	        # the oldest slot time present: the first frame's when seq is still within the ring
	        ts = [struct.unpack_from("<QQ", m, 64 + 32 * i) for i in range(min(nslots, 64))]
	        ts = [t for s, t in ts if s]
	        first = (min(ts) / 1e9 if ts and seq <= nslots else time.time(), seq)
	        break
	    time.sleep(0.005)
	open(outp, "w").write("%.3f %d\n" % first if first else "none\n")
	EOF
}

one() { # one <name> [VAR=value...]
	local name=$1 w
	shift
	"$N/build.sh" shutdown > /dev/null 2>&1 || true
	case $name in
	cold) rm -rf "$cache" ;;
	coldv) find "$cache" -mindepth 1 -maxdepth 1 ! -name mesa -exec rm -rf {} + 2> /dev/null || true ;;
	esac
	ring_watch "$out/$name.frame"
	w=$!
	if env "$@" "$N/run.sh" --no-device 0 > "$out/$name.run.log" 2>&1; then :; else echo "   $name: run.sh failed (see $out/$name.run.log)"; fi
	wait "$w" 2> /dev/null || true
	cp "$W/runs/mtlvk.log" "$out/$name.mtlvk.log" 2> /dev/null || true
	cat "$(ls -t "$W"/runs/boot-*.t0 | head -1)" > "$out/$name.t0"
	cp "$W/run/home.t" "$out/$name.home" 2> /dev/null || echo none > "$out/$name.home"
	echo "   $name: done"
}

one cold
for i in $(seq "$runs"); do one "warm$i"; done
one coldv
if [ $early = 1 ]; then for i in $(seq "$runs"); do one "early$i" ISIM_MTLVK_EARLY=1; done; fi
"$N/build.sh" shutdown > /dev/null 2>&1 || true

python3 -I - "$out" <<-'EOF' | tee "$out/table.txt"
import glob, os, re, sys
out = sys.argv[1]
def rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return ""
names = [os.path.basename(p)[:-3] for p in sorted(glob.glob(out + "/*.t0"), key=os.path.getmtime)]  # run order
cols = ["listening", "conn", "rps", "commit", "done", "frame", "home"]
print("times in s after the boot's t0; mtlvk: its own split (s after its main); pipelines at its last counter line")
print("%-8s %s | %-34s | %s" % ("run", " ".join("%8s" % c for c in cols), "mtlvk exec>main inst devs device", "pipes (driver ms) lowered (ms) cache: lowerings records"))
for n in names:
    t0 = float(rd(f"{out}/{n}.t0") or 0)
    log = rd(f"{out}/{n}.mtlvk.log")
    wall = re.search(r"startup: main \+0\.000 s \(wall ([\d.]+)(?:, exec->main ([\d.]+) s)?", log)
    marks = dict(re.findall(r"startup: (\w+) \+([\d.]+) s$", log, re.M))
    base = float(wall.group(1)) if wall else None
    at = lambda k: "%8.2f" % (base + float(marks[k]) - t0) if base and k in marks else "%8s" % "-"
    fr = rd(f"{out}/{n}.frame").split()
    frame = "%8.2f" % (float(fr[0]) - t0) if fr and fr[0] != "none" else "%8s" % "-"
    h = rd(f"{out}/{n}.home")
    home = "%8.2f" % (float(h) - t0) if h and h != "none" else "%8s" % "-"
    split = "%6s %5s %5s %6s" % ((wall.group(2) or "-") if wall else "-", marks.get("instance", "-"), marks.get("devices", "-"), marks.get("device", "-"))
    pl = re.findall(r"startup: \+[\d.]+ s: pipelines (\d+) \((\d+) ms in the driver\), lowered (\d+) \((\d+) ms in the translator\), from the cache dir: (\d+) lowerings, (\d+) render records", log)
    p = "%5s (%5s) %5s (%5s) %5s %5s" % pl[-1] if pl else "-"
    print("%-8s %s | %-34s | %s" % (n, " ".join([at("listening"), at("conn"), at("rps"), at("commit"), at("done"), frame, home]), split, p))
EOF
echo "mtlvk-ab: $out/table.txt"

#!/usr/bin/env python3
"""measure.py [SECONDS]: PSS, RSS, process count and CPU use of the isim Darling container.

Run inside the holder's namespaces (tools/native/build.sh measure does:
nsenter --preserve-credentials -t <holder pid> -U -m -- python3 measure.py). Counts every mldr (Darwin process)
and darlingserver process; CPU is sampled over SECONDS (default 10).
"""
import os
import sys
import time

S = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0


def procs():
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            exe = os.readlink(f"/proc/{p}/exe")
        except OSError:
            continue
        if exe.endswith("/mldr") or exe.endswith("/darlingserver"):
            out.append(int(p))
    return out


def cpu(p):
    try:
        f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
        return int(f[11]) + int(f[12])
    except (OSError, IndexError, ValueError):
        return 0


ps = procs()
c0 = {p: cpu(p) for p in ps}
time.sleep(S)
ps2 = procs()
hz = os.sysconf("SC_CLK_TCK")
tot = sum(cpu(p) - c0[p] for p in ps2 if p in c0)
pss = rss = 0
names = {}
for p in ps2:
    try:
        for line in open(f"/proc/{p}/smaps_rollup"):
            if line.startswith("Pss:"):
                pss += int(line.split()[1])
            elif line.startswith("Rss:"):
                rss += int(line.split()[1])
        a = os.path.basename(open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")[0].decode(errors="replace"))
        names[a] = names.get(a, 0) + 1
    except OSError:
        pass
n = os.cpu_count()
print(f"procs {len(ps2)}  PSS {pss / 1024:.0f} MB  RSS {rss / 1024:.0f} MB  "
      f"CPU {100.0 * tot / hz / S:.1f}% of one core ({100.0 * tot / hz / S / n:.1f}% of {n})")
print(" ".join(f"{k}x{v}" if v > 1 else k for k, v in sorted(names.items())))

#!/bin/bash
# measure.sh [secs]: PSS / process count / CPU of the isim Darling container (mldr + darlingserver processes)
I=/var/tmp/isim
S=${1:-10}
h=$(cat $I/run-isim/userns.pid)
exec nsenter --preserve-credentials -t "$h" -U -m -- python3 - "$S" <<'EOF'
import os, sys, time
S = float(sys.argv[1])
def procs():
    out = []
    for p in os.listdir('/proc'):
        if not p.isdigit(): continue
        try:
            exe = os.readlink(f'/proc/{p}/exe')
        except OSError:
            continue
        if exe.endswith('/mldr') or exe.endswith('/darlingserver'):
            out.append(int(p))
    return out
def cpu(p):
    try:
        f = open(f'/proc/{p}/stat').read().rsplit(')', 1)[1].split()
        return int(f[11]) + int(f[12])
    except Exception:
        return 0
ps = procs()
c0 = {p: cpu(p) for p in ps}
time.sleep(S)
ps2 = procs()
hz = os.sysconf('SC_CLK_TCK')
tot = sum(cpu(p) - c0.get(p, cpu(p)) for p in ps2 if p in c0)
pss = 0; rss = 0
names = {}
for p in ps2:
    try:
        for l in open(f'/proc/{p}/smaps_rollup'):
            if l.startswith('Pss:'): pss += int(l.split()[1])
            if l.startswith('Rss:'): rss += int(l.split()[1])
        a = open(f'/proc/{p}/cmdline', 'rb').read().split(b'\0')[0].decode(errors='replace')
        names[os.path.basename(a)] = names.get(os.path.basename(a), 0) + 1
    except Exception:
        pass
print(f'procs {len(ps2)}  PSS {pss/1024:.0f} MB  RSS {rss/1024:.0f} MB  CPU {100.0*tot/hz/S:.1f}% of one core ({100.0*tot/hz/S/os.cpu_count():.1f}% of {os.cpu_count()})')
print(' '.join(f'{k}x{v}' if v > 1 else k for k, v in sorted(names.items())))
EOF

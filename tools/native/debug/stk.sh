#!/bin/bash
# stk.sh <pgrep -f pattern> [out]: attach gdb to a running Darling process, print every thread's
# pc/lr and its x29 frame chain, then symbolize the addresses against the sim shared cache.
W=${ISIM_WORK:-$HOME/isim-native}
mkdir -p "$W/runs"
P=$(pgrep -u "$(id -u)" -f "$1" | head -1)
[ -n "$P" ] || { echo "no process for $1"; exit 1; }
OUT=${2:-$W/runs/stk-$P.txt}
G=$W/runs/stk.gdb
cat > $G <<'EOF'
set pagination off
set confirm off
python
import gdb
inf = gdb.selected_inferior()
def rd(a):
    try:
        return int.from_bytes(bytes(inf.read_memory(a, 8)), 'little')
    except Exception:
        return None
for t in inf.threads():
    t.switch()
    f = gdb.selected_frame()
    pc = int(f.read_register('pc')); lr = int(f.read_register('x30')); fp = int(f.read_register('x29'))
    chain = [pc, lr]
    for _ in range(40):
        if not fp: break
        n = rd(fp); r = rd(fp + 8)
        if n is None or r is None: break
        chain.append(r & 0x0000ffffffffffff)
        if n <= fp: break
        fp = n
    print('T%d lwp %d: %s' % (t.num, t.ptid[1], ' '.join('%x' % c for c in chain)))
end
detach
quit
EOF
h=$("$W/bin/darling" --pid)
nsenter --preserve-credentials -t "$h" -U -m -- gdb -nx -batch -p "$P" -x "$G" 2>/dev/null | grep '^T' > "$OUT"
echo "pid $P -> $OUT ($(wc -l < "$OUT") threads)"

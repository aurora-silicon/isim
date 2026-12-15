#!/usr/bin/env python3
"""mtlc.py: the device's MTLCompilerService processes (one per Metal client), with their PSS, private dirty and CPU.

usage: tools/native/lean/mtlc.py [--watch SECS] [--every SECS] [--json FILE]
Read-only (never signals anything); runs on the host as the user that booted the device, no nsenter needed. Without
--watch: one table and the totals. With --watch: one line every --every s (default 5) for SECS s with the count, total
PSS and private dirty, and which instances started or went since the last line, so simshim's idle exit
(ISIM_MTLC_IDLE, 30 s by default) and a relaunch on the next compile show up as they happen.
"""
import argparse
import json
import os
import time

HZ = os.sysconf("SC_CLK_TCK")


def uptime():
    with open("/proc/uptime") as f:
        return float(f.read().split()[0])


def procs():
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                # the program (or mldr's first argument) is the service, not a shell line naming it
                if not any(a.rsplit(b"/", 1)[-1] == b"MTLCompilerService" for a in f.read().split(b"\0")[:2]):
                    continue
            with open(f"/proc/{d}/stat") as f:
                fl = f.read().rsplit(")", 1)[1].split()
            r = {}
            with open(f"/proc/{d}/smaps_rollup") as f:
                for line in f:
                    p = line.split()
                    if len(p) >= 2 and p[0].endswith(":") and p[1].isdigit():
                        r[p[0][:-1]] = int(p[1])
        except OSError:
            continue
        out[int(d)] = dict(
            age=uptime() - int(fl[19]) / HZ,
            cpu=(int(fl[11]) + int(fl[12])) / HZ,
            pss=r.get("Pss", 0) / 1024,
            rss=r.get("Rss", 0) / 1024,
            pd=(r.get("Private_Dirty", 0) + r.get("Swap", 0)) / 1024,
        )
    return out


def totals(ps):
    return dict(n=len(ps), pss=sum(p["pss"] for p in ps.values()), rss=sum(p["rss"] for p in ps.values()),
                pd=sum(p["pd"] for p in ps.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=float, default=0)
    ap.add_argument("--every", type=float, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()
    ps = procs()
    if not a.watch:
        print(f"{'pid':>8} {'age s':>7} {'cpu s':>7} {'PSS MB':>7} {'RSS MB':>7} {'pd MB':>7}")
        for pid, p in sorted(ps.items()):
            print(f"{pid:>8} {p['age']:>7.0f} {p['cpu']:>7.1f} {p['pss']:>7.1f} {p['rss']:>7.1f} {p['pd']:>7.1f}")
        t = totals(ps)
        print(f"MTLCompilerService: {t['n']} process(es), PSS {t['pss']:.1f} MB, RSS {t['rss']:.1f} MB, "
              f"private dirty {t['pd']:.1f} MB")
        if a.json:
            json.dump(dict(t, procs=ps), open(a.json, "w"), indent=1)
        return
    t0, rows, prev = time.time(), [], ps
    while True:
        t = totals(ps)
        went, came = sorted(set(prev) - set(ps)), sorted(set(ps) - set(prev))
        rows.append(dict(t, t=round(time.time() - t0, 1), went=went, came=came))
        print(f"t={time.time() - t0:6.1f}s n={t['n']} PSS {t['pss']:7.1f} MB pd {t['pd']:6.1f} MB"
              + (f" went {went}" if went else "") + (f" started {came}" if came else ""), flush=True)
        if time.time() - t0 >= a.watch:
            break
        time.sleep(a.every)
        prev, ps = ps, procs()
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

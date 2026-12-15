#!/usr/bin/env python3
"""Read-only process/memory/CPU census of one running isim device.

usage: census.py <root-pid> [<root-pid> ...] [--extra-pids p,p] [--secs 60] [--out file.json]
Walks every descendant of the root pids, samples smaps_rollup + utime/stime
at t0 and t0+secs, and writes JSON + a sorted text table.  Never signals anything.
"""
import json, os, sys, time, argparse

HZ = os.sysconf("SC_CLK_TCK")


def children_map():
    m = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                s = f.read()
            rp = s.rfind(")")
            ppid = int(s[rp + 2:].split()[1])
            m.setdefault(ppid, []).append(int(d))
        except Exception:
            pass
    return m


def desc(roots):
    cm = children_map()
    out, st = [], list(roots)
    while st:
        p = st.pop()
        if p in out:
            continue
        out.append(p)
        st.extend(cm.get(p, []))
    return out


def stat(pid):
    with open(f"/proc/{pid}/stat") as f:
        s = f.read()
    lp, rp = s.find("("), s.rfind(")")
    comm = s[lp + 1:rp]
    fl = s[rp + 2:].split()
    return dict(comm=comm, ppid=int(fl[1]), utime=int(fl[11]), stime=int(fl[12]),
                threads=int(fl[17]), start=int(fl[19]))


def rollup(pid):
    r = {}
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                p = line.split()
                if len(p) >= 2 and p[0].endswith(":") and p[1].isdigit():
                    r[p[0][:-1]] = int(p[1])
    except Exception:
        pass
    return r


def cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
    except Exception:
        return []


def sample(pids):
    res = {}
    for p in pids:
        try:
            s = stat(p)
            s["cmd"] = cmdline(p)
            s["mem"] = rollup(p)
            res[p] = s
        except Exception:
            pass
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", type=int, nargs="+")
    ap.add_argument("--extra-pids", default="")
    ap.add_argument("--secs", type=float, default=60)
    ap.add_argument("--out", default="census.json")
    a = ap.parse_args()
    extra = [int(x) for x in a.extra_pids.split(",") if x]
    pids = desc(a.roots) + extra
    t0 = time.time()
    s0 = sample(pids)
    time.sleep(a.secs)
    t1 = time.time()
    pids1 = desc(a.roots) + extra
    s1 = sample(pids1)
    wall = t1 - t0
    rows = []
    for p, v in s1.items():
        b = s0.get(p)
        if b and b["start"] == v["start"]:
            ticks = (v["utime"] + v["stime"]) - (b["utime"] + b["stime"])
            cpu = 100.0 * ticks / HZ / wall
            new = False
        else:
            cpu = 100.0 * (v["utime"] + v["stime"]) / HZ / wall
            new = True
        m = v["mem"]
        rows.append(dict(pid=p, ppid=v["ppid"], comm=v["comm"], threads=v["threads"],
                         cpu_pct=round(cpu, 2), new_during_window=new,
                         cpu_total_s=round((v["utime"] + v["stime"]) / HZ, 1),
                         rss_kb=m.get("Rss", 0), pss_kb=m.get("Pss", 0),
                         pss_anon_kb=m.get("Pss_Anon", 0), pss_file_kb=m.get("Pss_File", 0),
                         priv_dirty_kb=m.get("Private_Dirty", 0), swap_kb=m.get("Swap", 0),
                         swap_pss_kb=m.get("SwapPss", 0), cmd=v["cmd"]))
    exited = [dict(pid=p, comm=v["comm"], cmd=v["cmd"]) for p, v in s0.items() if p not in s1]
    rows.sort(key=lambda r: -r["pss_kb"])
    with open(a.out, "w") as f:
        json.dump(dict(wall=wall, t0=t0, rows=rows, exited=exited), f, indent=1)
    tot = lambda k: sum(r[k] for r in rows)
    print(f"procs={len(rows)} wall={wall:.1f}s PSS={tot('pss_kb')/1024:.0f}MB RSS={tot('rss_kb')/1024:.0f}MB "
          f"privdirty={tot('priv_dirty_kb')/1024:.0f}MB swapPSS={tot('swap_pss_kb')/1024:.0f}MB "
          f"cpu={sum(r['cpu_pct'] for r in rows):.1f}% exited={len(exited)}")
    def lab(r):
        c = r.get('cmd') or ''
        if isinstance(c, list):
            c = c[0] if c else ''
        if r['comm'] == 'mldr' and c:
            i = c.find('.app/')
            if i > 0:
                return c[:i].rsplit('/', 1)[-1]
            return c.split(' ')[0].rsplit('/', 1)[-1] or 'mldr'
        return r['comm']
    for r in rows:
        print(f"{r['pid']:>8} {lab(r)[:16]:16} pss={r['pss_kb']/1024:7.1f} anon={r['pss_anon_kb']/1024:7.1f} "
              f"pd={r['priv_dirty_kb']/1024:7.1f} swp={r['swap_pss_kb']/1024:6.1f} cpu={r['cpu_pct']:6.2f}% thr={r['threads']:3}"
              f"{' NEW' if r['new_during_window'] else ''}")


if __name__ == "__main__":
    main()

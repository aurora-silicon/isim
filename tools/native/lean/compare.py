#!/usr/bin/env python3
"""compare.py: before/after tables (markdown) from lean kit outputs (docs/native/LEAN.md "Measuring").

usage: compare.py DIR [DIR...]    each DIR a bench.sh output (e.g. out/A-warm, out/B-warm)

Columns are the DIRs in order. Rows: boot phases, Home settled, idle memory / CPU / wakeups, mergeable pages, the
workload's launches and steps, drag latency, freeze / thaw, the park lifecycle (park.sh), disk; then the top 15
processes of each DIR's idle profile.
"""
import json, os, re, statistics, sys


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def text(p):
    try:
        with open(p) as f:
            return f.read()
    except OSError:
        return ""


def num(pat, s, cast=float):
    m = re.search(pat, s)
    return cast(m.group(1)) if m else None


def fmt(v, unit=""):
    if v is None:
        return "-"
    if isinstance(v, float):
        v = ("%.0f" % v) if abs(v) >= 100 else ("%.1f" % v) if abs(v) >= 10 else ("%.2f" % v)
    return "%s%s" % (v, unit)


def steps(wl):
    return {s["step"]: s for s in (wl or {}).get("steps", [])}


def col(d):
    r = {}
    s = text(os.path.join(d, "summary.txt"))
    for k, pat in (("darlingserver", r"darlingserver ([\d.]+) s"), ("launchd_sim", r"launchd_sim ([\d.]+) s"),
                   ("backboardd", r"backboardd ([\d.]+) s"), ("SpringBoard", r"SpringBoard ([\d.]+) s"),
                   ("first frame", r"first frame ([\d.]+) s"), ("home (logo dismissed)", r"home \(boot logo dismissed\) ([\d.]+) s"),
                   ("home settled", r"home settled ([\d.]+) s")):
        r["boot: " + k + " (s)"] = num(pat, s)
    idle = load(os.path.join(d, "idle.json")) or {}
    for k, lab in (("procs", "idle: processes"), ("threads", "idle: threads"), ("pss_mb", "idle: PSS (MB)"),
                   ("uss_mb", "idle: USS (MB)"), ("pd_mb", "idle: private dirty (MB)"), ("rss_mb", "idle: RSS (MB)"),
                   ("cpu_pct", "idle: CPU (% of a core)"), ("wakeups_s", "idle: wakeups/s")):
        r[lab] = idle.get(k)
    cg = idle.get("cgroup") or {}
    r["idle: slice memory.current (MB)"] = cg.get("current_mb")
    r["idle: slice anon / shmem / file (MB)"] = ("%s / %s / %s" % (fmt(cg.get("anon_mb")), fmt(cg.get("shmem_mb")),
                                                  fmt(cg.get("file_mb")))) if cg else None
    for k, v in (cg.get("scopes") or {}).items():
        if v.get("who") == "mtlvk":
            r["idle: mtlvk scope (MB, shmem)"] = "%s (%s)" % (fmt(v.get("current_mb")), fmt(v.get("shmem_mb")))
    dd = idle.get("dedup") or {}
    r["idle: mergeable anon (MB)"] = dd.get("mergeable_mb")
    r["idle: host MemAvailable (MB)"] = (idle.get("host") or {}).get("mem_available_mb")
    after = load(os.path.join(d, "after.json")) or {}
    r["after workload: PSS (MB)"] = after.get("pss_mb")
    r["after workload: wakeups/s"] = after.get("wakeups_s")
    wl = steps(load(os.path.join(d, "workload/workload.json")))
    for k in sorted(wl):
        if k.startswith(("launch-", "today-view", "spotlight-open", "swipe-left-0", "home")) and not k.startswith("home-from"):
            r["workload: %s first / settled (ms)" % k] = "%s / %s" % (fmt(wl[k].get("first_ms")), fmt(wl[k].get("settled_ms")))
    wj = load(os.path.join(d, "workload/workload.json")) or {}
    r["workload: CPU (% of a core)"] = wj.get("cpu_pct")
    dr = text(os.path.join(d, "drag.csv")).splitlines()
    if len(dr) > 1:
        h = dr[0].split(",")
        for c in ("move_to_submit_ms", "submit_to_publish_ms", "move_to_publish_ms", "move_to_changed_publish_ms"):
            if c in h:
                v = []
                for l in dr[1:]:
                    try:
                        v.append(float(l.split(",")[h.index(c)]))
                    except (ValueError, IndexError):
                        pass
                r["drag: %s median" % c] = statistics.median(v) if v else None
    su = text(os.path.join(d, "suspend.txt")) + text(os.path.join(d, "resume.txt"))
    r["freeze (ms)"] = num(r"frozen in ([\d.]+) ms", su)
    r["thaw (ms)"] = num(r"thawed in ([\d.]+) ms", su)
    rs = steps(load(os.path.join(d, "resume-shots/workload.json")))
    r["thaw -> first swipe frame (ms)"] = (rs.get("swipe-left") or {}).get("first_ms")
    pk = text(os.path.join(d, "park/park.log"))
    r["park: isim stop (ms)"] = num(r"^stop: (\d+) ms", pk if pk else "", int) if pk else None
    if pk:
        r["park: isim stop (ms)"] = num(r"(?m)^stop: (\d+) ms", pk, int)
        r["park: isim boot = thaw (ms)"] = num(r"(?m)^boot: (\d+) ms", pk, int)
        r["park: prewarm --apps (ms)"] = num(r"(?m)^prewarm: (\d+) ms", pk, int)
    parked = load(os.path.join(d, "park/parked.json")) or {}
    if parked:
        pc = parked.get("cgroup") or {}
        r["parked: CPU (%) / wakeups/s"] = "%s / %s" % (fmt(parked.get("cpu_pct")), fmt(parked.get("wakeups_s")))
        r["parked: slice resident / swapped (MB)"] = "%s / %s" % (fmt(pc.get("current_mb")), fmt(pc.get("swap_mb")))
        r["parked: resident anon / shmem / file (MB)"] = "%s / %s / %s" % (fmt(pc.get("anon_mb")), fmt(pc.get("shmem_mb")), fmt(pc.get("file_mb")))
    ts = steps(load(os.path.join(d, "park/thaw/workload.json")))
    r["park: thaw -> first swipe frame (ms)"] = (ts.get("swipe-left") or {}).get("first_ms")
    ck = steps(load(os.path.join(d, "park/checklist/workload.json")))
    if ck:
        ok = sum(1 for s in ck.values() if s.get("first_ms") is not None)
        r["park: checklist after thaw (steps with a frame)"] = "%d / %d" % (ok, len(ck))
    fr = steps(load(os.path.join(d, "park/front/workload.json")))
    for k in sorted(fr):
        if k.startswith("warm-launch-"):
            r["prewarmed %s to front first / settled (ms)" % k[12:]] = "%s / %s" % (fmt(fr[k].get("first_ms")), fmt(fr[k].get("settled_ms")))
    pw = load(os.path.join(d, "park/prewarmed-idle.json")) or {}
    if pw:
        r["idle with prewarmed apps: PSS (MB) / wakeups/s"] = "%s / %s" % (fmt(pw.get("pss_mb")), fmt(pw.get("wakeups_s")))
    dk = text(os.path.join(d, "summary.txt"))
    r["disk: device allocated / apparent (MB)"] = (lambda m: "%s / %s" % m.groups() if m else None)(
        re.search(r"disk: device (\d+) MB allocated \((\d+) MB apparent\)", dk))
    r["disk: btrfs exclusive"] = num(r"btrfs exclusive (\S+)", dk, str)
    r["gpu faults before / after"] = (lambda m: "%s / %s" % m.groups() if m else None)(re.search(r"gpu faults: before (\d+) after (\d+)", dk))
    return r, idle


def main():
    dirs = sys.argv[1:]
    if not dirs:
        sys.exit(__doc__)
    cols = [col(d) for d in dirs]
    keys = []
    for r, _ in cols:
        keys += [k for k in r if k not in keys]
    names = [os.path.basename(os.path.normpath(d)) or d for d in dirs]
    print("| | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(dirs))
    for k in keys:
        vals = [r.get(k) for r, _ in cols]
        if all(v is None for v in vals):
            continue
        print("| %s | %s |" % (k, " | ".join(fmt(v) for v in vals)))
    for n, (_, idle) in zip(names, cols):
        rows = idle.get("rows") or []
        if not rows:
            continue
        print("\n%s: top 15 processes at idle (MB, CPU %% of a core, wakeups/s)\n" % n)
        print("| process | USS | PSS | private dirty | CPU % | wakeups/s |")
        print("|---|---:|---:|---:|---:|---:|")
        for x in rows[:15]:
            print("| %s | %.1f | %.1f | %.1f | %.2f | %.1f |" % (x["name"][:30], x["uss_kb"] / 1024, x["pss_kb"] / 1024,
                                                             x["pd_kb"] / 1024, x["cpu_pct"], x["wakeups_s"]))
        why = idle.get("why") or []
        if why:
            print("\n%s: what the most-woken threads wait in\n" % n)
            for w in why[:12]:
                t = sum(w["waits"].values()) or 1
                print("- %s/%s %.0f/s: %s" % (w["proc"], w["thread"], w["wakeups_s"],
                                             ", ".join("%s %d%%" % (k, 100 * v // t) for k, v in w["waits"].items())))


if __name__ == "__main__":
    main()

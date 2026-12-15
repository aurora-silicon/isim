#!/usr/bin/env python3
"""bootline.py <devdir|launchd.log> [--t0 FILE|EPOCH] [--all]: the boot's critical path from launchd_sim's log.

Prints, relative to t0 (build.sh boot's $ISIM_WORK/runs/boot-*.t0, or launchd's first line), when each job was spawned, why
("system support" = RunAtLoad/KeepAlive, "ipc (mach)" / "ipc (socket)" = on demand, "speculative" = launchd's guess),
when it exited, and the home marker (backboardd's "Dismissing boot logo" line in its per-job log, if timestamped,
else the log file's mtime). Spawns after home are listed separately: those are lazy already; spawns before home that
are not on SpringBoard's path are candidates to defer (make them on demand) or to drop.
Needs LogServiceLifecycle + LogToFlatFile (mkdev's default; ISIM_QUIET turns them off).
"""
import datetime, glob, os, re, sys

TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)")
SPAWN = re.compile(r"\((?:user/\d+|pid/\d+|system)/([^ \)]+)(?: \[(\d+)\])?\) <\w+>: Successfully spawned (\S+) because (.+)")
EXIT = re.compile(r"\((?:user/\d+|pid/\d+|system)/([^ \)]+)(?: \[(\d+)\])?\) <\w+>: exited (.+)")


def ts(s):
    return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f").timestamp()


def main():
    a = sys.argv[1:]
    t0 = None
    show_all = "--all" in a
    a = [x for x in a if x != "--all"]
    if "--t0" in a:
        i = a.index("--t0"); v = a[i + 1]; del a[i:i + 2]
        t0 = float(open(v).read().strip()) if os.path.exists(v) else float(v)
    src = a[0]
    dev = None
    if os.path.isdir(src):
        dev = src
        logs = sorted(glob.glob(os.path.join(src, "data/**/launchd*.log"), recursive=True), key=os.path.getmtime)
        if not logs:
            sys.exit("no launchd log under %s/data (LogToFlatFile off?)" % src)
        src = logs[-1]
    spawns, exits, first = [], {}, None
    for line in open(src, errors="replace"):
        m = TS.match(line)
        if not m:
            continue
        t = ts(m.group(1))
        first = first or t
        s = SPAWN.search(line)
        if s:
            spawns.append((t, s.group(1), s.group(4).strip()))
            continue
        e = EXIT.search(line)
        if e:
            exits.setdefault(e.group(1), []).append((t, e.group(3).strip()))
    base = t0 if t0 is not None else first
    home = None
    if dev:
        bl = glob.glob(os.path.join(dev, "data/var/log/com.apple.backboardd.log"))
        for p in bl:
            for line in open(p, errors="replace"):
                if "Dismissing boot logo" in line:
                    m = TS.match(line)
                    home = ts(m.group(1)) if m else os.path.getmtime(p)
                    break
    print("log %s; t0 %s; launchd first line at +%.2f s" % (src, "file" if t0 else "launchd", first - base))
    if home:
        print("home (Dismissing boot logo) at +%.2f s" % (home - base))
    before = [x for x in spawns if home is None or x[0] <= home]
    after = [x for x in spawns if home is not None and x[0] > home]
    print("\n%d spawns before home:" % len(before))
    for t, lab, why in before:
        ex = exits.get(lab)
        exs = (" exited +%.2f (%s)" % (ex[0][0] - base, ex[0][1][:30])) if ex else ""
        print("  +%6.2f  %-50s %s%s" % (t - base, lab[:50], why[:24], exs))
    if after:
        print("\n%d spawns after home (already lazy)%s" % (len(after), "" if show_all else "; --all lists them"))
        if show_all:
            for t, lab, why in after:
                print("  +%6.2f  %-50s %s" % (t - base, lab[:50], why[:24]))
    churn = {k: len(v) for k, v in exits.items() if len(v) > 1}
    if churn:
        print("\nrespawn churn (exits per job):", ", ".join("%s %d" % kv for kv in sorted(churn.items(), key=lambda x: -x[1])[:12]))


if __name__ == "__main__":
    main()

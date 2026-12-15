#!/usr/bin/env python3
"""bootline.py <devdir|launchd.log> [--t0 F] [--frame F] [--home F] [--all] [--top N]: a boot's critical path.

Reads launchd_sim's flat log (mkdev.py turns on LogServiceLifecycle + LogToFlatFile unless ISIM_QUIET is set) and
prints, relative to t0, every job launched before the home screen with its four lifecycle points:

  sched    launchd decided to start it ("spawn scheduled")
  exec     xpcproxy_sim exec'd the job and its dyld/initializers ran up to launchd's INIT ("Successfully spawned")
  checkin  the job checked in ("job state = running", logged for HideUntilCheckIn jobs such as SpringBoard,
           backboardd, runningboardd; most jobs check in lazily and have none)
  exit     the first exit, if any

and why it was started ("system support" = RunAtLoad/KeepAlive; "ipc (mach)" / "ipc (socket)" = on demand;
"speculative" = launchd's guess). The first frame (the SimFramebuffer ring appearing) and the home screen
(backboardd dismissing the boot logo) are drawn in as marker rows. The summary names the slowest exec and
checkin steps: those, and the gaps between them, are the critical path to shorten. Jobs launched before home that
nothing on SpringBoard's path waits for are candidates to defer (make on demand) or drop.

  --t0 F     boot start, epoch seconds or a file holding them (tools/native/build.sh boot writes runs/boot-*.t0);
             default: launchd's first log line
  --frame F  first-frame time, epoch or file (build.sh boot writes run/frame.t)
  --home F   home-screen time, epoch or file (build.sh home writes run/home.t); default: a timestamped
             "Dismissing boot logo" line in data/var/log/com.apple.backboardd.log, if there is one
  --all      also list the jobs launched after home (they are lazy already)
  --top N    entries in the slowest-steps summary (default 8)
tools/native/run.sh --bootline runs this after a boot (docs/native/RESUME.md); docs/native/LEAN.md uses it to pick\nthe jobs to defer.
"""
import datetime
import glob
import os
import re
import sys

# launchd: "2026-12-15 08:07:07.523993 (...)"; os_log DT mode (backboardd): "... 08:05:46.727419-0500 backboardd"
TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)(?:[+-]\d{4})? ")
WHO = r"\((?:user/\d+|pid/\d+|system|gui/\d+)/([^ )]+)(?: \[(\d+)\])?\) <\w+>: "
SCHED = re.compile(WHO + r"service state: spawn scheduled")
SPAWN = re.compile(WHO + r"Successfully spawned (\S+) because (.+)")
CHECKIN = re.compile(WHO + r"job state = running")
EXIT = re.compile(WHO + r"exited (.+)")


def ts(s):
    return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f").timestamp()


def epoch(v):
    if v is None:
        return None
    if os.path.exists(v):
        v = open(v).read().strip()
    try:
        return float(v) if v else None
    except ValueError:   # a marker file that does not exist (yet): no such marker
        return None


def parse(path, since=None):
    jobs, order, first = {}, [], None
    for line in open(path, errors="replace"):
        m = TS.match(line)
        if not m:
            continue
        t = ts(m.group(1))
        if since is not None and t < since:
            continue
        first = first if first is not None else t
        for kind, rx in (("sched", SCHED), ("exec", SPAWN), ("checkin", CHECKIN), ("exit", EXIT)):
            s = rx.search(line)
            if not s:
                continue
            lab = s.group(1)
            j = jobs.get(lab)
            # a new launch of a job that already exited starts a new record (respawn churn)
            if j is None or (kind == "sched" and "exit" in j):
                j = {"label": lab, "n": (j["n"] + 1) if j else 1}
                jobs[lab] = j
                order.append(j)
            if kind not in j:
                j[kind] = t
                if kind == "exec":
                    j["why"] = s.group(4).strip()
                elif kind == "exit":
                    j["how"] = s.group(3).strip()
            break
    for j in order:
        j.setdefault("sched", j.get("exec", j.get("checkin", j.get("exit"))))
    return order, first


def home_from_log(dev):
    p = os.path.join(dev, "data/var/log/com.apple.backboardd.log")
    if not os.path.exists(p):
        return None
    for line in open(p, errors="replace"):
        if "Dismissing boot logo" in line:
            m = TS.match(line)
            return ts(m.group(1)) if m else None
    return None


def main():
    a = sys.argv[1:]
    opt = {}
    for k in ("--t0", "--frame", "--home", "--top"):
        if k in a:
            i = a.index(k)
            opt[k] = a[i + 1]
            del a[i:i + 2]
    show_all = "--all" in a
    a = [x for x in a if x != "--all"]
    # `--t0 runs/boot-*.t0` with several boots globs into extra arguments: use the newest
    t0s = [x for x in a if x.endswith(".t0") and os.path.isfile(x)]
    a = [x for x in a if x not in t0s]
    if t0s:
        if "--t0" in opt:
            t0s.append(opt["--t0"])
        opt["--t0"] = max(t0s, key=os.path.getmtime)
    if len(a) != 1:
        sys.exit(__doc__.split("\n\n")[0])
    src, dev = a[0], None
    if os.path.isdir(src):
        dev = src
        logs = glob.glob(os.path.join(src, "data/**/launchd*.log"), recursive=True)
        # launchd_sim writes its flat log to $TMPDIR/com.apple.CoreSimulator.SimDevice.<UDID>/launchd.log, which under
        # Darling is /private/var/tmp in the prefix; the UDID is the second line of golden.key (mkdev.py)
        try:
            udid = open(os.path.join(src, "golden.key")).read().split()[1]
            pfx = os.environ.get("DPREFIX") or os.path.join(
                os.environ.get("ISIM_WORK", os.path.expanduser("~/isim-native")), "dprefix")
            logs += glob.glob(os.path.join(pfx, "private/var/tmp/com.apple.CoreSimulator.SimDevice.%s/launchd*.log" % udid))
        except (OSError, IndexError):
            pass
        logs.sort(key=os.path.getmtime)
        if not logs:
            sys.exit("bootline: no launchd log for %s (LogToFlatFile off, ISIM_QUIET? ISIM_WORK/DPREFIX?)" % src)
        src = logs[-1]
    t0 = epoch(opt.get("--t0"))
    # the flat log is appended to across boots: with --t0, only this boot's lines
    jobs, first = parse(src, t0 - 1 if t0 is not None else None)
    if first is None:
        sys.exit("bootline: no timestamped lines in %s" % src)
    frame = epoch(opt.get("--frame"))
    home = epoch(opt.get("--home"))
    if home is None and dev:
        home = home_from_log(dev)
    base = t0 if t0 is not None else first
    top = int(opt.get("--top", 8))

    def r(t):
        return "%7.2f" % (t - base) if t is not None else "      -"

    print("bootline: %s" % src)
    print("t0 = %s; launchd's first line at +%.2f s" % ("boot start" if t0 is not None else "launchd", first - base))
    if frame is not None:
        print("first frame +%.2f s" % (frame - base))
    if home is not None:
        print("home        +%.2f s" % (home - base))
    before = [j for j in jobs if home is None or j["sched"] <= home]
    after = [j for j in jobs if home is not None and j["sched"] > home]
    marks = sorted([(t, n) for t, n in ((frame, "== first frame"), (home, "== home screen")) if t is not None])

    print("\n%d launches before home (times in s since t0; exec/checkin also as +delta from sched)" % len(before))
    print("  %7s %13s %13s %7s  %-46s %s" % ("sched", "exec", "checkin", "exit", "job", "why"))
    for j in before:
        while marks and marks[0][0] <= j["sched"]:
            print("  %s  %s" % (r(marks[0][0]), marks.pop(0)[1]))
        ex = ("%s(+%.2f)" % (r(j["exec"]).strip(), j["exec"] - j["sched"])) if "exec" in j else "-"
        ci = ("%s(+%.2f)" % (r(j["checkin"]).strip(), j["checkin"] - j["sched"])) if "checkin" in j else "-"
        lab = j["label"] + (" #%d" % j["n"] if j["n"] > 1 else "")
        print("  %s %13s %13s %s  %-46s %s%s" % (r(j["sched"]), ex, ci, r(j.get("exit")), lab[:46], j.get("why", "")[:22],
                                                 (" [%s]" % j["how"][:28]) if "how" in j else ""))
    for t, n in marks:
        print("  %s  %s" % (r(t), n))

    ex = sorted((j["exec"] - j["sched"], j["label"]) for j in before if "exec" in j)[::-1][:top]
    ci = sorted((j["checkin"] - j["sched"], j["label"]) for j in before if "checkin" in j)[::-1][:top]
    if ex:
        print("\nslowest sched->exec (spawn, dyld, initializers): " + ", ".join("%s %.2f" % (l, d) for d, l in ex))
    if ci:
        print("slowest sched->checkin: " + ", ".join("%s %.2f" % (l, d) for d, l in ci))
    if home is not None:
        print("before home: %d launches (%d system support, %d ipc, %d events, %d speculative), %d still in xpcproxy at home"
              % (len(before), sum("system support" in j.get("why", "") for j in before),
                 sum("ipc" in j.get("why", "") for j in before), sum("event" in j.get("why", "") for j in before),
                 sum("speculative" in j.get("why", "") for j in before),
                 sum("exec" not in j or j["exec"] > home for j in before)))
    if after:
        print("\n%d launches after home (already lazy)%s" % (len(after), "" if show_all else "; --all lists them"))
        if show_all:
            for j in after:
                print("  %s  %-46s %s" % (r(j["sched"]), j["label"][:46], j.get("why", "")[:22]))
    churn = {}
    for j in jobs:
        churn[j["label"]] = max(churn.get(j["label"], 0), j["n"])
    churn = {k: v for k, v in churn.items() if v > 1}
    if churn:
        print("\nrespawn churn (launches per job): " + ", ".join(
            "%s %d" % kv for kv in sorted(churn.items(), key=lambda x: -x[1])[:12]))


if __name__ == "__main__":
    main()

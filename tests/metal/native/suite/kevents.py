#!/usr/bin/env python3
"""Attribute GPU kernel-log events of a suite run to the case that was running, and add them to results.tsv.

    python3 -B kevents.py OUT_DIR [--events FILE] [--window T0 T1]

OUT_DIR is a run's out-<mode>/ with results.tsv and logs/<case>.log. run.sh runs one case at a time and its log
is written until the case ends, so a case runs from the previous case's log mtime (or the run's start) to its
own log mtime. Events come from OUT_DIR/kernel-events.txt (written beside the run with ISO timestamps: journalctl
-o short-iso-precise or dmesg --time-format iso), or --events for a capture made by hand.

An event is a GPU driver line (drm_aurora, asahi, agx, gpu) that reports a fault, a firmware event, a recovery,
a crash or a timeout. A recovered firmware event (drm_aurora "fw event tag=4 ..." then "GPU recovery gen=N")
leaves both fault registers zero, so a fault-only grep misses it.

Appends two columns to every results.tsv row: recoveries (firmware events, recoveries and timeouts) and faults
(fault, crash and panic lines), counting a burst of lines less than 2 s apart as one event, and writes OUT_DIR/kernel-by-case.tsv (case, time, line). Run it again and it
recomputes them. Prints one line per case with events.
"""
import argparse
from datetime import datetime
from pathlib import Path
import re
import sys

GPU = re.compile(r"aurora|asahi|agx|\bgpu\b", re.I)
# "mapped firmware crash storage" is a boot line, not a crash
FAULT = re.compile(r"gpu fault|fault_addr=0x(?!0\b)[0-9a-f]+|firmware (crash|panic)(?! storage)|\bpanic\b", re.I)
RECOVERY = re.compile(r"gpu recovery|fw event tag=|timed out|timeout|\breset\b|recover", re.I)
STAMP = re.compile(r"^\s*(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:[.,]\d+)?(?:[+-]\d\d:?\d\d|Z)?)")


def stamp(line):
    m = STAMP.match(line)
    if not m:
        return None
    s = m.group(1).replace(",", ".").replace("Z", "+00:00")
    if re.search(r"[+-]\d{4}$", s):
        s = s[:-2] + ":" + s[-2:]
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def kind(line):
    if not GPU.search(line):
        return None
    if FAULT.search(line):
        return "fault"
    if RECOVERY.search(line):
        return "recovery"
    return None


ROW = "(whole row)"


def windows(out, window=None):
    """(case, start, end) in run order, from the case logs' mtimes."""
    logs = sorted((p.stat().st_mtime, p.stem) for p in (out / "logs").glob("*.log"))
    if not logs and window:
        # a kit with its own runner (compute's run.sh) writes no per-case logs: the whole row is one span
        return [(ROW, window[0], window[1])]
    t0 = window[0] if window else None
    spans, prev = [], t0
    for end, case in logs:
        spans.append((case, prev if prev is not None else end - 240, end))
        prev = end
    return spans


def attribute(out, events, window=None):
    spans = windows(out, window)
    hits = {case: {"recovery": 0, "fault": 0} for case, _, _ in spans}
    rows, last_event = [], {}
    for t, k, line in sorted((stamp(l), kind(l), l) for l in events if kind(l) and stamp(l) is not None):
        if window and not (window[0] - 1 <= t <= window[1] + 1):
            continue
        # the case whose span holds t; one second of slack at the end for a log written before the event
        owner = next((c for c, a, b in spans if a < t <= b + 1), None)
        if owner is None:
            continue
        rows.append((owner, t, line.rstrip("\n")))
        # one recovery is a burst of lines (firmware event, statistics, fault scan, the client's EIO, "GPU recovery
        # ... resumed") within about a second: lines less than 2 s after the previous one of the case are that one
        if t - last_event.get((owner, k), -1e9) > 2:
            hits[owner][k] += 1
        last_event[owner, k] = t
    return hits, rows


def annotate(out, hits, rows):
    res = out / "results.tsv"
    if res.exists():
        lines = []
        for line in res.read_text().splitlines():
            f = line.split("\t")[:5]
            f += [""] * (5 - len(f))
            h = hits.get(f[0], {"recovery": 0, "fault": 0})
            lines.append("\t".join(f + [str(h["recovery"]), str(h["fault"])]))
        res.write_text("".join(l + "\n" for l in lines))
    (out / "kernel-by-case.tsv").write_text("".join(f"{c}\t{t:.6f}\t{l}\n" for c, t, l in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--events", type=Path)
    p.add_argument("--window", nargs=2, type=float)
    a = p.parse_args()
    src = a.events or a.out / "kernel-events.txt"
    window = tuple(a.window) if a.window else None
    if not a.window and (a.out / "run-window").exists():
        window = tuple(float(x) for x in (a.out / "run-window").read_text().split()[:2])
    if not src.exists():
        print(f"kevents: {a.out}: no kernel log captured ({src.name})")
        return 0
    hits, rows = attribute(a.out, src.read_text(errors="replace").splitlines(), window)
    annotate(a.out, hits, rows)
    verdict = {}
    if (a.out / "results.tsv").exists():
        verdict = {f[0]: f[1] for f in (l.split("\t") for l in (a.out / "results.tsv").read_text().splitlines())}
    for case, h in hits.items():
        if h["recovery"] or h["fault"]:
            flag = "  <- PASS with GPU events" if verdict.get(case) == "PASS" else ""
            print(f"kevents: {case}: {h['recovery']} recoveries/timeouts, {h['fault']} faults "
                  f"({verdict.get(case, '?')}){flag}")
    total = sum(h["recovery"] + h["fault"] for h in hits.values())
    print(f"kevents: {a.out.name}: {total} GPU kernel events attributed to cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())

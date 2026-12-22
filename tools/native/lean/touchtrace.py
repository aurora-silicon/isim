#!/usr/bin/env python3
"""Per-hop timeline of a drag's start: host touch -> HID event -> SpringBoard -> pan -> scroll -> changed frame.

    touchtrace.py DRAG_CSV TRACE_DIR [--json OUT]

DRAG_CSV is host/simfb/drag_latency.py's output (bench.sh's drag.csv). TRACE_DIR holds the touch trace that
libsimshim writes when the device's data/tmp/isim-touchtrace directory exists at boot (bench.sh LEAN_TOUCHTRACE=1;
host/simshim/compat/simshim_touchtrace.c). Every time is the host's CLOCK_MONOTONIC in ns (Darling's mach time).

Per drag (from the first move's host time t0; down was first_delay_ms before it):
  down host->hid      the down's HID timestamp (indigohid stamps the Indigo message when it sends it) - its host time
  down hid->uikit     SpringBoard's UIWindow sendEvent: of the down - its HID timestamp (indigohid -> backboardd ->
                      SpringBoard, the run loops and darlingserver between them)
  move host->hid      the first move's HID timestamp - t0 (indigohid's move pacing holds a move up to a frame)
  move hid->uikit     the same for the first move
  t0->pan began       the first gesture recognizer that reached began (state 1) after t0
  t0->scroll          the first UIScrollView content offset change after t0
  scroll->frame       drag.csv's move_to_changed_publish_ms - (t0->scroll): the commit, the render server, the GPU and
                      simfb's publish of the first changed frame
  scroll->submit      ... of which up to the render server's SwapSubmit of that frame (its ring age gives the submit)
  submit->publish     ... and from SwapSubmit to simfb's publish (the GPU, simfb's refresh slot)
  uikit lag p50/max   sendEvent: - HID timestamp over every touch event of the drag until the scroll moved
The summary gives the medians per first-move size (1% and 6% of the width) and names the biggest hop.
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys

LINE = re.compile(r"^(\d+) (\S+)(.*)$")


def load_trace(d):
    ev = []
    for p in sorted(glob.glob(os.path.join(d, "SpringBoard.*.log"))):
        with open(p, errors="replace") as f:
            for line in f:
                m = LINE.match(line.strip())
                if not m:
                    continue
                t, tag, rest = int(m.group(1)), m.group(2), m.group(3).strip()
                kv = dict(x.split("=", 1) for x in rest.split() if "=" in x)
                ev.append({"t": t, "tag": tag, "rest": rest, "kv": kv})
    ev.sort(key=lambda e: e["t"])
    return ev


def ms(a, b):
    return None if a is None or b is None else round((a - b) / 1e6, 2)


def analyse(row, ev, t_end):
    t0 = int(row["move_mono_ns"])
    first_delay = float(row.get("first_delay_ms") or 1000 / 120)
    t_down_host = t0 - int(first_delay * 1e6)
    win = [e for e in ev if t_down_host - 30e6 <= e["t"] < t_end]
    touches = [e for e in win if e["tag"] == "win" and "ph" in e["kv"]]
    down = next((e for e in touches if e["kv"]["ph"] == "0" and int(e["kv"]["hid"]) >= t_down_host - 5e6), None)
    move = next((e for e in touches if e["kv"]["ph"] == "1" and int(e["kv"]["hid"]) >= t0 - 1e6), None)
    began = next((e for e in win if e["tag"] == "gr" and e["t"] >= t_down_host and re.search(r"->1 ", e["rest"] + " ")), None)
    scroll = next((e for e in win if e["tag"] == "off" and e["t"] >= t0), None)
    drag_begin = next((e for e in win if e["tag"] == "drag-begin" and e["t"] >= t_down_host), None)
    t_scroll = scroll["t"] if scroll else None
    lags = [(e["t"] - int(e["kv"]["hid"])) / 1e6 for e in touches
            if int(e["kv"]["hid"]) >= t_down_host - 5e6 and (t_scroll is None or e["t"] <= t_scroll)]
    def num(k):
        try:
            return float(row.get(k) or "")
        except ValueError:
            return None
    changed, age = num("move_to_changed_publish_ms"), num("ring_age_ms")
    r = {
        "pair": row.get("pair"), "pct": row.get("first_move_pct"),
        "down host->hid": ms(int(down["kv"]["hid"]), t_down_host) if down else None,
        "down hid->uikit": ms(down["t"], int(down["kv"]["hid"])) if down else None,
        "move host->hid": ms(int(move["kv"]["hid"]), t0) if move else None,
        "move hid->uikit": ms(move["t"], int(move["kv"]["hid"])) if move else None,
        "t0->pan began": ms(began["t"], t0) if began else None,
        "pan class": began["rest"].split()[0] if began else None,
        "t0->drag begin": ms(drag_begin["t"], t0) if drag_begin else None,
        "t0->scroll": ms(t_scroll, t0),
        "scroll->frame": round(changed - (t_scroll - t0) / 1e6, 2) if changed is not None and t_scroll else None,
        "scroll->submit": round(changed - age - (t_scroll - t0) / 1e6, 2) if changed is not None and age is not None and t_scroll else None,
        "submit->publish": age,
        "t0->frame": changed,
        "move->submit": float(row["move_to_submit_ms"]) if row.get("move_to_submit_ms") not in (None, "") else None,
        "uikit lag p50": round(statistics.median(lags), 2) if lags else None,
        "uikit lag max": round(max(lags), 2) if lags else None,
        "touch events": len(lags),
        "commits": sum(1 for e in win if e["tag"].startswith("tx-") and t_down_host <= e["t"] <= (t_scroll or t_end)),
    }
    return r


KEYS = ["down host->hid", "down hid->uikit", "move host->hid", "move hid->uikit", "t0->pan began", "t0->drag begin",
        "t0->scroll", "scroll->frame", "scroll->submit", "submit->publish", "t0->frame", "move->submit", "uikit lag p50", "uikit lag max", "touch events", "commits"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("drag_csv")
    ap.add_argument("trace_dir")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.drag_csv)))
    rows = [r for r in rows if r.get("move_mono_ns", "").isdigit()]
    ev = load_trace(a.trace_dir)
    hooked = sorted({e["rest"] for e in ev if e["tag"] == "hooked"})
    if not ev:
        print("touchtrace: no SpringBoard trace in %s" % a.trace_dir)
        return 1
    if not rows:
        print("touchtrace: no drags in %s" % a.drag_csv)
        return 1
    res = []
    for i, row in enumerate(rows):
        t_end = int(rows[i + 1]["move_mono_ns"]) - int(40e6) if i + 1 < len(rows) else int(row["move_mono_ns"]) + int(2e9)
        res.append(analyse(row, ev, t_end))
    print("hooks: " + "; ".join(hooked))
    print("%-4s %-3s " % ("pair", "pct") + " ".join("%14s" % k for k in KEYS) + "  pan class")
    for r in res:
        print("%-4s %-3s " % (r["pair"], r["pct"]) + " ".join("%14s" % ("-" if r[k] is None else r[k]) for k in KEYS)
              + "  " + str(r["pan class"]))
    summary = {}
    for pct in sorted({r["pct"] for r in res}):
        sel = [r for r in res if r["pct"] == pct]
        med = {}
        for k in KEYS:
            v = [r[k] for r in sel if r[k] is not None]
            med[k] = round(statistics.median(v), 2) if v else None
        summary[pct] = med
        print("median %s%%: " % pct + "; ".join("%s %s" % (k, med[k]) for k in KEYS))
        hops = {
            "host->HID (indigohid pacing, socket)": med["move host->hid"],
            "HID->SpringBoard (backboardd delivery)": med["move hid->uikit"],
            "first move->scroll (UIKit recognition and gesture start)":
                None if med["t0->scroll"] is None or med["move host->hid"] is None or med["move hid->uikit"] is None
                else round(med["t0->scroll"] - med["move host->hid"] - med["move hid->uikit"], 2),
            "scroll->changed frame (commit, render server, GPU, publish)": med["scroll->frame"],
        }
        known = {k: v for k, v in hops.items() if v is not None}
        if known:
            big = max(known, key=known.get)
            print("hops %s%%: " % pct + "; ".join("%s %s ms" % (k, v) for k, v in hops.items())
                  + " -> biggest: %s (%s ms of %s)" % (big, known[big], med["t0->frame"]))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"drags": res, "median": summary, "hooks": hooked}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""latreport: per-stage touch-to-frame latency from latprobe.py's gestures and mtlvk's MTLVK_TIMING=2 log.

usage: latreport.py PROBE.jsonl MTLVK.log [--viewer ISIM-VIEW.log] [--json]

For each gesture, the first frame whose pixels changed after the first move, and the screen command buffer
behind it (mtlvk's last screen-sized command buffer received after the first move and completed before the frame's
publish: simfb publishes a present only once every command buffer committed before its SwapSubmit completed, and
backboardd's next frame waits for that), split into:
  input->cb    first move sent -> mtlvk receives the frame's command buffer (simhid, the event system, the app,
               Core Animation's commit and the render server's encode)
  encode       received -> committed (mtlvk decode, runtime and Borealis recording)
  queue        committed -> GPU start
  gpu          GPU start -> end
  done         GPU end -> mtlvk's completed handler
  present      completed handler -> simfb publishes the frame (completion back to the simulator, simfb's wait
               for it, the refresh slot and the copy)
  seen         publish -> the probe sees it (its polling)
and, from the frame alone (no mtlvk log needed, so also for a probe that read the dma-buf socket):
  in->swap     first move sent -> the frame's SwapSubmit (everything up to the render server's present: input,
               the app, Core Animation and the render server's encode and commit)
  swap->pub    SwapSubmit -> publish (the frame's age: the GPU path, its completion back to simfb, pacing, copy)
  swap->cb     SwapSubmit -> mtlvk receives the frame's command buffer (backboardd commits it just before its
               SwapSubmit: this is the trip through metalhostd to mtlvk; negative where it came first)
and the medians over gestures. A gesture without a changed frame is listed and left out of the medians; one
without a matching command buffer keeps only the frame's stages.

The first changed frame includes iOS's own gesture rules (a scroll view moves only once the finger passed its
slop), so the drag lag is measured as well, from the strips latprobe keeps: how far the content moved in each
frame published during the drag (its shift against the frame before the touch), fitted as
shift(t) = a * finger(t - lag) + b over the frames from the first that moved to 50 ms after the touch ended (the
finger's path, linear between its events, out and back, so the turn fixes the lag). `lag` is that lag to the
publish (the frame in the ring), `lag_seen` to when the probe saw it.

--viewer joins isim-view's `--trace-present` log of the same run (a probe that read the dma-buf socket: its frame
seqs are the viewer's) for the compositor's stages: pub->vcommit (simfb's notification -> the viewer commits the
frame), vcommit->photon (commit -> wp_presentation's presented time) and total_photon (first move -> presented),
for the first presented frame at or after the first changed one, and the drag lag to the presentation (lag_photon).
Cadence uses the first move through release, excluding release itself. It reports actual presentation
feedback, including long gaps, and counts intervals over 1.5 periods at 120 Hz. It cannot establish
that each submitted frame contains new content. The viewer's times are the compositor's presentation clock, which must be CLOCK_MONOTONIC (1).
"""
import argparse
import base64
import json
import re
import statistics
import sys

from latprobe import first_changed

SCREEN_PIXELS = 1_000_000
CB = re.compile(r"mtlvk cb (0x[0-9a-f]+): at (\d+) (\d+) (\d+) (\d+) (\d+) \|.*\[largest (\d+)x(\d+)\]")
STAGES = ("input->cb", "encode", "queue", "gpu", "done", "present", "seen", "total", "in->swap", "swap->pub", "swap->cb")
CB_STAGES = STAGES[:6] + ("swap->cb",)
LAG = ("lag", "lag_seen", "lag_photon")
VIEW_STAGES = ("pub->vcommit", "vcommit->photon", "total_photon")
VIEWER = re.compile(r"isim-view: presented (\w+) (\d+) (\d+) (\d+) (\d+)")


def viewer_presents(lines, source="dmabuf"):
    """{frame seq: (viewer commit, presented)} from isim-view --trace-present lines (CLOCK_MONOTONIC ns)."""
    out = {}
    for line in lines:
        m = VIEWER.search(line)
        if m and m.group(1) == source:
            if int(m.group(3)) != 1:
                sys.exit(f"latreport: the viewer's presentation clock is {m.group(3)}, not CLOCK_MONOTONIC")
            seq, commit, shown = map(int, m.group(2, 4, 5))
            if seq in out or not 0 < commit <= shown:
                sys.exit(f"latreport: ambiguous or invalid presentation of {source} frame {seq}")
            out[seq] = (commit, shown)
    return out


def strip_rows(b64, w):
    """The rows of a latprobe strip: lists of `w` green values."""
    raw = base64.b64decode(b64)
    return [list(raw[i:i + w]) for i in range(0, len(raw) - w + 1, w)]


def _score(base, cur, s, step=1):
    """Mean absolute difference of cur[x] and base[x + s] over the columns both have (step: every step-th)."""
    w = len(base[0])
    lo, hi = max(0, -s), min(w, w - s)
    if hi - lo < w // 2:
        return float("inf")
    tot = n = 0
    for b, c in zip(base, cur):
        tot += sum(map(abs, map(int.__sub__, c[lo:hi:step], b[lo + s:hi + s:step])))
        n += len(range(lo, hi, step))
    return tot / n


def shift(base, cur, guess=0, window=96):
    """How far the content moved left (px) from `base` to `cur`: the s where cur[x] = base[x + s] fits best,
    searched around `guess`, every 4th column first, then each column near the best of those."""
    coarse = min(range(guess - window, guess + window + 1), key=lambda s: _score(base, cur, s, 4))
    return min(range(coarse - 2, coarse + 3), key=lambda s: _score(base, cur, s))


def finger_at(events, width, t):
    """How far (px) the finger had moved left of where it went down at time t, linear between its events."""
    x0 = events[0][1]
    pts = [(ev[2], (x0 - ev[1]) * width) for ev in events]
    if t <= pts[0][0]:
        return 0.0
    for (ta, ua), (tb, ub) in zip(pts, pts[1:]):
        if t <= tb:
            return ua + (ub - ua) * (t - ta) / (tb - ta) if tb > ta else ub
    return pts[-1][1]


def _fit(xs, ys):
    """Least squares y = a x + b: (a, b, residual sum of squares)."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, my, sum((y - my) ** 2 for y in ys)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    b = my - a * mx
    return a, b, sum((y - a * x - b) ** 2 for x, y in zip(xs, ys))


def drag_lag(g, width, max_lag_ms=250.0, step_ms=0.5):
    """{lag, lag_seen, slope, rms_px, frames} for one gesture, or a string saying why there is none."""
    if not g.get("base_strip"):
        return "no strips (an older latprobe)"
    events = g["events"]
    down = events[0][2]
    up = next((t for kind, _, t in events if kind == "up"), events[-1][2])
    base = strip_rows(g["base_strip"], width)
    pts, s = [], 0
    for f in g["frames"]:
        if f["published"] < down or f["published"] > up + 50_000_000 or not f.get("strip"):
            continue
        s = shift(base, strip_rows(f["strip"], width), s)
        if pts or abs(s) >= 2:
            pts.append((f["published"], f["seen"], s, f.get("photon")))
    if len(pts) < 6:
        return f"{len(pts)} frames moved"
    out = {"frames": len(pts)}
    for key, col in (("lag", 0), ("lag_seen", 1), ("lag_photon", 3)):
        use = [p for p in pts if p[col] is not None]
        if key == "lag_photon":
            if len(use) < 6:
                continue
            pts = use
        best = None
        for k in range(int(max_lag_ms / step_ms) + 1):
            lag = k * step_ms * 1e6
            a, b, ssr = _fit([finger_at(events, width, p[col] - lag) for p in pts], [p[2] for p in pts])
            if a > 0.25 and (best is None or ssr < best[0] - 1e-9):
                best = (ssr, lag / 1e6, a)
        if best is None:
            return "the content did not follow the finger"
        rms = (best[0] / len(pts)) ** 0.5
        spread = max(p[2] for p in pts) - min(p[2] for p in pts)
        if best[1] >= max_lag_ms or rms > 0.2 * max(spread, 1):
            if key == "lag_photon":
                continue
            return f"no fit (best lag {best[1]:.1f} ms, rms {rms:.1f} px of a {spread} px drag)"
        out[key] = best[1]
        if key == "lag":
            out["slope"], out["rms_px"] = best[2], rms
    return out


def screen_cbs(lines):
    """[(received, committed, gpu start, gpu end, done)] of the screen-sized command buffers, by receipt."""
    cbs = []
    for line in lines:
        m = CB.search(line)
        if m and int(m.group(7)) * int(m.group(8)) >= SCREEN_PIXELS:
            cbs.append(tuple(int(m.group(i)) for i in range(2, 7)))
    return sorted(cbs)


def gesture_stages(g, cbs):
    """{stage: ms} for one gesture, or a string saying why there is none."""
    events = g["events"]
    moved = next(t for kind, _, t in events if kind == "move")
    frame = first_changed(g["frames"], moved)
    if frame is None:
        return "no changed frame"
    submit = frame["published"] - frame["age_us"] * 1000
    ms = lambda a, b: (b - a) / 1e6
    out = {s: None for s in CB_STAGES}
    out.update({
        "seen": ms(frame["published"], frame["seen"]),
        "total": ms(moved, frame["seen"]),
        "in->swap": ms(moved, submit),
        "swap->pub": frame["age_us"] / 1000,
    })
    shown = next((f for f in g["frames"] if f["changed"] and f["seq"] >= frame["seq"] and f.get("photon")), None)
    if shown:
        out.update({
            "pub->vcommit": ms(shown["published"], shown["vcommit"]),
            "vcommit->photon": ms(shown["vcommit"], shown["photon"]),
            "total_photon": ms(moved, shown["photon"]),
        })
    behind = [cb for cb in cbs if cb[0] >= moved and cb[4] <= frame["published"]]
    if behind:
        recv, committed, start, end, done = max(behind, key=lambda cb: cb[4])
        out.update({
            "swap->cb": ms(submit, recv),
            "input->cb": ms(moved, recv),
            "encode": ms(recv, committed),
            "queue": ms(committed, start),
            "gpu": ms(start, end),
            "done": ms(end, done),
            "present": ms(done, frame["published"]),
        })
    return out


def cadence(g, presents):
    """Compositor feedback during continuous input, including long gaps and idle edges."""
    start = next(t for kind, _, t in g["events"] if kind == "move")
    stop = next((t for kind, _, t in g["events"] if kind == "up"), None)
    if stop is None or stop <= start:
        return None
    # Use all viewer feedback. A polling probe may have coalesced some of these frames.
    # Multiple callbacks can identify the same presentation instant. Counting
    # each as a refresh inflates the rate and adds zeroes to the gap distribution.
    feedback = [t for _, t in presents.values() if start <= t < stop]
    stamps = sorted(set(feedback))
    gaps = sorted(b - a for a, b in zip(stamps, stamps[1:]))
    span = stop - start
    result = {"duration_ms": span / 1e6, "presentations": len(stamps),
              "feedback_count": len(feedback), "coincident_feedback": len(feedback) - len(stamps),
              "fps": len(stamps) * 1e9 / span,
              "longest_gap_ms": max([stamps[0] - start, stop - stamps[-1]] + gaps) / 1e6 if stamps else span / 1e6}
    if gaps:
        result["p95_interval_ms"] = gaps[(95 * len(gaps) - 1) // 100] / 1e6
        result["intervals_over_12_5ms"] = sum(dt > 12_500_000 for dt in gaps)
    return result


def report(probe_lines, log_lines, viewer_lines=()):
    head, gestures = {}, []
    for line in probe_lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        if "probe" in rec:
            head = rec["probe"]
        else:
            gestures.append(rec)
    # Ring and dma-buf sequence numbers have independent origins.
    source = {"ring": "shm", "dmabuf": "dmabuf"}[head.get("source", "dmabuf")]
    presents = viewer_presents(viewer_lines, source)
    for g in gestures:
        for f in g["frames"]:
            if f["seq"] in presents:
                f["vcommit"], f["photon"] = presents[f["seq"]]
                if f["vcommit"] < f["published"]:
                    sys.exit(f"latreport: viewer commit precedes publication of {source} frame {f['seq']}")
    cbs = screen_cbs(log_lines)
    rows = [(g["gesture"], gesture_stages(g, cbs)) for g in gestures]
    good = [r for _, r in rows if isinstance(r, dict)]
    medians = {}
    if presents:
        medians["cadence"] = [(g["gesture"], c) for g in gestures if (c := cadence(g, presents)) is not None]
    for s in STAGES + VIEW_STAGES:
        vals = [r[s] for r in good if r.get(s) is not None]
        if vals:
            medians[s] = statistics.median(vals)
    width = head.get("ring", {}).get("w")
    lags = [(g["gesture"], drag_lag(g, width)) for g in gestures] if width and head.get("strip_rows") else []
    lag_good = [r for _, r in lags if isinstance(r, dict)]
    for s in LAG:
        vals = [r[s] for r in lag_good if s in r]
        if vals:
            medians[s] = statistics.median(vals)
    if lags:
        medians["lags"] = lags
    # simfb over all gestures: presents, superseded, copies, mean submit -> GPU-complete wait and copy per copy
    fb = {}
    for g in gestures:
        for k, v in g.get("simfb", {}).items():
            fb[k] = max(fb.get(k, 0), v) if k.endswith("_max_ns") else fb.get(k, 0) + v
    if fb.get("copied"):
        fb["wait_ms_per_copy"] = fb["wait_ns"] / fb["copied"] / 1e6
        fb["copy_ms_per_copy"] = fb["copy_ns"] / fb["copied"] / 1e6
    if fb:
        medians["simfb"] = fb
    return head, rows, medians


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe")
    ap.add_argument("log")
    ap.add_argument("--viewer")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    viewer = open(a.viewer, errors="replace").readlines() if a.viewer else []
    with open(a.probe) as p, open(a.log, errors="replace") as l:
        head, rows, medians = report(p, l, viewer)
    if a.json:
        print(json.dumps({"head": head, "rows": rows, "medians": medians}))
        return
    print(f"simfb Hz {head.get('sim_env_hz')}; ring {head.get('ring')}")
    print("gesture " + " ".join(f"{s:>9}" for s in STAGES) + "   (ms)")
    for g, r in rows:
        if isinstance(r, dict):
            print(f"{g:7} " + " ".join(f"{r[s]:9.2f}" if r[s] is not None else f"{'-':>9}" for s in STAGES))
        else:
            print(f"{g:7} {r}")
    if any(s in medians for s in STAGES):
        print("median  " + " ".join(f"{medians[s]:9.2f}" if s in medians else f"{'-':>9}" for s in STAGES))
    for g, r in medians.get("lags", []):
        print(f"drag {g:3}: " + (f"lag {r['lag']:6.1f} ms to publish, {r['lag_seen']:6.1f} to seen; slope {r['slope']:.2f}, "
                                 f"rms {r['rms_px']:.1f} px over {r['frames']} frames" if isinstance(r, dict) else r))
    if any(s in medians for s in VIEW_STAGES):
        print("viewer: median " + ", ".join(f"{s} {medians[s]:.2f} ms" for s in VIEW_STAGES if s in medians))
    if "lag" in medians:
        print(f"median drag lag: {medians['lag']:.1f} ms to publish, {medians['lag_seen']:.1f} ms to seen" +
              (f", {medians['lag_photon']:.1f} ms to photon" if "lag_photon" in medians else ""))
    for gesture, c in medians.get("cadence", []):
        print(f"drag {gesture} compositor feedback {c['presentations']} over {c['duration_ms']:.2f} ms, "
              f"{c['fps']:.2f} fps, longest gap {c['longest_gap_ms']:.2f} ms" +
              (f", p95 interval {c['p95_interval_ms']:.2f} ms, {c['intervals_over_12_5ms']} over 12.5 ms"
               if "p95_interval_ms" in c else ""))
    fb = medians.get("simfb")
    if fb:
        print(f"simfb over the gestures: {fb.get('submits', 0)} presents, {fb.get('superseded', 0)} superseded, "
              f"{fb.get('copied', 0)} copied; per copy: GPU wait {fb.get('wait_ms_per_copy', 0):.2f} ms, "
              f"copy {fb.get('copy_ms_per_copy', 0):.2f} ms (max {fb.get('copy_max_ns', 0) / 1e6:.2f})")


if __name__ == "__main__":
    main()

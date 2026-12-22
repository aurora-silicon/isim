#!/usr/bin/env python3
"""touchlat.py: touch to screen latency and frame pacing of a booted isim device in its window, over a minute.

  touchlat.py DEVICE OUT --viewer ISIM-VIEW [--virtual-output BIN] [--seconds 60] [--taps 40] [--app-log FILE] [--view-arg ARG ...]
  touchlat.py --report OUT            the numbers again, from OUT/raw.json

touchlat.app (main.m) must be in front: each of its frames spells the newest touch it answers and the refresh it was
drawn for. This starts isim-view on the device in the running Wayland session and
  - drags one finger over a path of places never repeated within 50 s, a move every 1.001 refreshes, so that moves
    meet the refresh at every phase (17 s for one sweep at 60 Hz, 8 s at 120), for --seconds and one second before,
  - then taps --taps times at random times,
while it reads the spelled bits of every frame simfb publishes, from the surface isim-view shows. It is a viewer of
simfb as isim-view is, and releases each surface as soon as it has read the 64 cells.

A move's latency is from just before it is written to the simulator's input socket (simhid.sock) to the compositor's
wp_presentation time of the first frame that contains it or a later one. That includes isim's input job, the
simulator's event system, the app, Core Animation, the render server, the GPU, simfb, isim-view and the compositor. It
leaves out what comes before the socket (the touch panel or mouse, evdev, the compositor's delivery and isim-view's
reading of it) and after the compositor's time (scan-out down the panel and its pixels' response: a frame's middle is
lit about half a refresh later). The app is UIKit and Core Animation: a game's own Metal queue is not measured here.

--virtual-output: no desktop; isim-view runs in a private compositor (virtual-output/) that draws on the GPU for an
output that has no display behind it. "To screen" then ends at that output's next refresh after the GPU was done: a real
display's own refresh and its engine are left out. Where the output did not keep its rate (more than HELD of the
refreshes woke late or drew too long) the result says so, and only the figures to isim-view's commit count.

How the frames reach the compositor is in isim-view's log and in the result. Normally as dma-bufs of the simulator's
own surfaces, which the GPU reads where they are. Without access to /dev/udmabuf (or with --view-arg=--no-dmabuf) the
same surfaces go as shared memory: the compositor copies each frame to the GPU before it draws. Everything to
isim-view's commit is the same; "commit to screen" also has that copy, whose time a virtual output says.

Pacing: the intervals between those presentation times over the drag, whose app draws at every refresh; a missed
refresh is one more refresh than one between two of them. Each is put where the frame was lost: "drawn late or never"
(the app's tick never reached simfb's viewers: the app, Core Animation, the render server, the GPU or simfb's pacing),
"not shown" (published, but no presentation), or "late" (all frames shown, one of them a refresh late).
Exit status: 0 done, 3 no result (the reason is printed)."""
import argparse
import bisect
import gc
import json
import mmap
import os
from pathlib import Path
import random
import re
import select
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zlib

COLUMNS, ROWS = 16, 4
MSG = struct.Struct("<IIQQ8I")  # simfb.c's dmabuf_msg: op, surface, f0, f1, width, height, stride, f2, damage
SURFACE, FRAME, HELLO, RELEASE = 1, 2, 3, 4
HELD = 0.005  # of a virtual output's refreshes may be late before its times count for nothing
NEAR = 3  # 1/1024 of the screen: a touch place after SimulatorHID's and UIKit's rounding
PRESENTED = re.compile(r"isim-view: presented (?:dmabuf|memfd) (\d+) (\d+) (\d+) (\d+)")
SHOWN = re.compile(r"isim-view: shown (?:dmabuf|memfd) (\d+) (\d+) (\d+) (\d+)")
WAY = re.compile(r"isim-view: presented (dmabuf|memfd) ")
DROPPED = re.compile(r"isim-view: never shown (?:dmabuf|memfd) (\d+)")
mono = time.monotonic_ns


class NoResult(Exception):
    pass


def crc8(value):
    crc = 0
    for byte in value.to_bytes(7, "big"):
        crc ^= byte
        for _ in range(8):
            crc = (crc << 1 ^ 7 if crc & 0x80 else crc << 1) & 0xff
    return crc


def spell(tick, x, y, down, touches):
    """The app's 64 bits (main.m draw)."""
    v = 0xb2 << 44 | (tick & 0xffff) << 28 | x << 18 | y << 8 | down << 7 | touches & 0x7f
    return v << 12 | crc8(v) << 4


def read_bits(v):
    """(tick, x, y, down, touches) of 64 bits, or None where they are not the app's (or half of two frames')."""
    body = v >> 12
    if body >> 44 != 0xb2 or v & 15 or crc8(body) != v >> 4 & 0xff:
        return None
    return body >> 28 & 0xffff, body >> 18 & 0x3ff, body >> 8 & 0x3ff, body >> 7 & 1, body & 0x7f


def cells(width, height, stride):
    """The offset of the green byte in the middle of each cell (main.m layoutSubviews)."""
    return [int((4 + i // COLUMNS + 0.5) * height / 40) * stride + int((1 + i % COLUMNS + 0.5) * width / 18) * 4 + 1
            for i in range(COLUMNS * ROWS)]


def place(k):
    """Move K's place, in 1/1024: along a row, down 8, back along the next; the same place again after 6144 moves."""
    row, col = k // 96 % 64, k % 96
    return 128 + 8 * (95 - col if row % 2 else col), 320 + 8 * row


def sim_env(device):
    try:
        lines = (device / "sim.env").read_text().splitlines()
    except OSError:
        return {}
    return {k: v.strip('"') for k, _, v in (line.partition("=") for line in lines) if k}


def wall_offset():
    """CLOCK_REALTIME less CLOCK_MONOTONIC: a pause between the two reads makes it smaller, so the largest is the best."""
    return max(time.clock_gettime_ns(time.CLOCK_REALTIME) - mono() for _ in range(200))


class Frames:
    """simfb's published frames, read as a viewer that releases each at once."""

    def __init__(self, path):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect(str(path))
        self.sock.sendall(MSG.pack(HELLO, 0, 1, *[0] * 9))
        self.sock.setblocking(False)
        self.offset = wall_offset()
        self.buffer, self.fds, self.surfaces, self.seen = b"", [], {}, []

    def read(self, timeout):
        """Take what comes within TIMEOUT s of now."""
        if not select.select([self.sock], [], [], max(0, timeout))[0]:
            return
        while True:
            try:
                data, fds, _, _ = socket.recv_fds(self.sock, MSG.size - len(self.buffer), 4)
            except BlockingIOError:
                return
            if not data:
                raise NoResult("simfb closed its viewer socket (the simulator ended?)")
            self.buffer += data
            self.fds += fds
            if len(self.buffer) < MSG.size:
                continue
            op, surface, f0, f1, width, height, stride, f2, *_ = MSG.unpack(self.buffer)
            self.buffer = b""
            if op == SURFACE:
                fd = self.fds.pop(0)
                start = f0 - f0 % mmap.ALLOCATIONGRANULARITY
                memory = mmap.mmap(fd, f1 + f0 - start, mmap.MAP_SHARED, mmap.PROT_READ, offset=start)
                os.close(fd)
                self.surfaces[surface] = memory, [f0 - start + at for at in cells(width, height, stride)]
            elif op == FRAME:
                memory, spots = self.surfaces[surface]
                bits = 0
                for at in spots:
                    bits = bits << 1 | memory[at] >> 7
                try:
                    self.sock.sendall(MSG.pack(RELEASE, surface, f0, *[0] * 9))
                except OSError as why:  # full: simfb has read none of thousands
                    raise NoResult(f"simfb takes no releases ({why.strerror})") from None
                # sequence, published and submitted (monotonic), read, what it spells
                published = f1 - self.offset
                self.seen.append((f0, published, published - f2 * 1000, mono(), bits))

    def until(self, when):
        """Read frames until WHEN, the last 0.2 ms without sleeping."""
        while (left := when - mono()) > 0:
            self.read((left - 200_000) / 1e9)


def drag_and_tap(frames, hid, hz, seconds, taps, seed=1):
    """The touches: [kind, x, y, sent]."""
    events, step, rng = [], int(1.001e9 / hz), random.Random(seed)

    def touch(kind, x, y):
        line = f"touch {kind} {(x + .5) / 1024:.6f} {(y + .5) / 1024:.6f}\n".encode()
        events.append((kind, x, y, mono()))
        hid.sendall(line)
    begin, moves = mono() + 50_000_000, int((seconds + 1) * hz / 1.001)
    for k in range(moves + 1):
        frames.until(begin + k * step)
        touch("move" if k else "down", *place(k))
    frames.until(mono() + 100_000_000)
    touch("up", *place(moves))
    frames.until(mono() + 500_000_000)
    for k in range(taps):
        where = rng.randrange(200, 800), rng.randrange(350, 800)
        touch("down", *where)
        frames.until(mono() + rng.randrange(80_000_000, 120_000_000))
        touch("up", *where)
        frames.until(mono() + rng.randrange(180_000_000, 260_000_000))
    frames.until(mono() + 300_000_000)
    return events


def viewer_lines(text):
    """{sequence: [viewer's commit, presented]}, {sequence: [refresh count, refresh ns, flags]}, [discarded]."""
    shown = {}
    for m in PRESENTED.finditer(text):
        if m[2] != "1":
            raise NoResult(f"the compositor's presentation clock is {m[2]}, not CLOCK_MONOTONIC")
        shown[int(m[1])] = [int(m[3]), int(m[4])]
    how = {int(m[1]): [int(m[2]), int(m[3]), int(m[4])] for m in SHOWN.finditer(text)}
    return shown, how, [int(m[1]) for m in DROPPED.finditer(text)]


def percentiles(values):
    """ms from ns, or None."""
    if not values:
        return None
    v = sorted(values)
    at = lambda p: v[min(len(v) - 1, max(0, -(-len(v) * p // 100) - 1))] / 1e6
    return {"n": len(v), "min": v[0] / 1e6, "p50": at(50), "p90": at(90), "p95": at(95), "p99": at(99), "max": v[-1] / 1e6,
            "mean": statistics.mean(v) / 1e6}


def newest_touches(frames, events, times):
    """The index of the newest event in each frame, or -1: the last one sent before it was published at its place."""
    out, last = [], -1
    for f in frames:
        if f["down"] is None:
            out.append(-1)
            continue
        found, k = -1, bisect.bisect_right(times, f["published"]) - 1
        while k >= max(0, last):
            kind, x, y, _ = events[k]
            if abs(x - f["x"]) <= NEAR and abs(y - f["y"]) <= NEAR and (kind != "up") == bool(f["down"]):
                found = k
                break
            k -= 1
        out.append(found)
        last = max(last, found)
    return out


def analyse(raw):
    hz, events = raw["hz"], [tuple(e) for e in raw["events"]]
    shown = {int(k): v for k, v in raw["shown"].items()}
    how = {int(k): v for k, v in raw["how"].items()}
    period = 1e9 / hz
    frames = []
    for seq, published, submitted, seen, bits in raw["frames"]:
        said = read_bits(bits)
        tick, x, y, down, touches = said or (None,) * 5
        commit, at = shown.get(seq, (None, None))
        frames.append(dict(seq=seq, published=published, submitted=submitted, seen=seen, tick=tick, x=x, y=y, down=down,
                           touches=touches, commit=commit, at=at))
    if not any(f["at"] for f in frames):
        raise NoResult("the compositor presented no frame (session locked, display off or window hidden?)")
    if not any(f["tick"] is not None for f in frames):
        raise NoResult("no frame spells touchlat.app's bits (is the app in front?)")
    times = [e[3] for e in events]
    newest = newest_touches(frames, events, times)
    lift = next(i for i, e in enumerate(events) if e[0] == "up")
    result = {"hz": hz, "way": raw.get("way", "dmabuf"), "frames": len(frames), "unreadable": sum(f["tick"] is None for f in frames)}

    # latency: each event against the first frame that has it or a later one. The first second settles.
    settled = times[0] + 1_000_000_000
    got = {int(k): v for k, v in enumerate(app_times(events, raw.get("app", [])))} if raw.get("app") else {}

    def latencies(clock, wanted):
        """{event index: (latency, frame)}; CLOCK: the frame's time to measure to."""
        order = sorted((i for i, f in enumerate(frames) if f[clock] and newest[i] >= 0), key=lambda i: frames[i][clock])
        out, k = {}, 0
        for i in order:
            for e in range(k, newest[i] + 1):
                if e in wanted:
                    out[e] = frames[i][clock] - times[e], i
            k = max(k, newest[i] + 1)
        return out
    moves = {i for i in range(1, lift) if times[i] >= settled}
    final = latencies("at", moves)
    result["moves sent"] = len(moves)
    result["moves on screen"] = len(final)
    result["move to screen"] = percentiles([v for v, _ in final.values()])
    result["move to viewer's commit"] = percentiles([v for v, _ in latencies("commit", moves).values()])
    result["move to published"] = percentiles([v for v, _ in latencies("published", moves).values()])
    downs = {i for i in range(lift + 1, len(events)) if events[i][0] == "down"}
    ups = {i for i in range(lift + 1, len(events)) if events[i][0] == "up"}
    result["taps sent"] = len(downs)
    result["finger down to screen"] = percentiles([v for v, _ in latencies("at", downs).values()])
    result["finger up to screen"] = percentiles([v for v, _ in latencies("at", ups).values()])
    # the stages of each frame that shows a newer move, from its newest move
    stages = {k: [] for k in ("move to app", "app to render server's submit", "move to submit", "submit to published",
                              "published to viewer's commit", "commit to screen")}
    for i, f in enumerate(frames):
        e = newest[i]
        if not f["at"] or e not in moves or final.get(e, (0, -1))[1] != i:
            continue
        if got.get(e):
            stages["move to app"].append(got[e] - times[e])
            stages["app to render server's submit"].append(f["submitted"] - got[e])
        stages["move to submit"].append(f["submitted"] - times[e])
        stages["submit to published"].append(f["published"] - f["submitted"])
        stages["published to viewer's commit"].append(f["commit"] - f["published"])
        stages["commit to screen"].append(f["at"] - f["commit"])
    result["stages"] = {k: percentiles(v) for k, v in stages.items() if v}

    # pacing over the drag, from the settled second to the lift
    window = [f for f in frames if f["at"] and settled <= f["at"] < times[lift]]
    window.sort(key=lambda f: f["at"])
    once = [f for i, f in enumerate(window) if not i or f["at"] != window[i - 1]["at"]]
    span = times[lift] - settled
    if len(once) < 2:
        raise NoResult(f"{len(once)} frames on screen during the drag")
    gaps = [b["at"] - a["at"] for a, b in zip(once, once[1:])]
    published = {f["tick"] for f in frames if f["tick"] is not None}
    missed = {"drawn late or never": 0, "not shown": 0, "late": 0}
    for a, b in zip(once, once[1:]):
        lost = max(0, round((b["at"] - a["at"]) / period) - 1)
        if not lost:
            continue
        between = (b["tick"] - a["tick"]) % 65536 - 1 if None not in (a["tick"], b["tick"]) else 0
        ticks = [(a["tick"] + 1 + i) % 65536 for i in range(between)] if 0 < between < 1000 else []
        hidden = min(lost, sum(t in published for t in ticks))
        never = min(lost - hidden, sum(t not in published for t in ticks))
        missed["not shown"] += hidden
        missed["drawn late or never"] += never
        missed["late"] += lost - hidden - never
    # the edges: a drag that begins or ends in a pause counts it
    edge = max(0, round((once[0]["at"] - settled) / period) - 1) + max(0, round((times[lift] - once[-1]["at"]) / period) - 1)
    result["pacing"] = {
        "seconds": span / 1e9, "refreshes": round(span / period), "presented": len(once), "fps": len(once) * 1e9 / span,
        "interval": percentiles(gaps), "missed": sum(missed.values()) + edge, "missed where": {**missed, "at the ends": edge},
        "missed %": 100 * (sum(missed.values()) + edge) / max(1, round(span / period)),
        "over 1.5 refreshes": sum(g > 1.5 * period for g in gaps), "under half a refresh": sum(g < .5 * period for g in gaps),
        "same picture again": sum(a["tick"] == b["tick"] for a, b in zip(once, once[1:])),
        "discarded by the compositor": len(raw["discarded"]),
        "published interval": percentiles([b - a for a, b in zip(*(lambda p: (p, p[1:]))(
            [f["published"] for f in frames if settled <= f["published"] < times[lift]]))]),
        "committed interval": percentiles([b - a for a, b in zip(*(lambda p: (p, p[1:]))(
            sorted(f["commit"] for f in frames if f["commit"] and settled <= f["commit"] < times[lift])))])}
    if raw.get("virtual"):
        result["virtual"] = held(raw, settled, times[lift], period)
    known = [how[f["seq"]] for f in once if f["seq"] in how]
    if known:
        result["panel"] = {"refresh ns": statistics.median(k[1] for k in known), "zero-copy %": 100 * sum(bool(k[2] & 8) for k in known) / len(known),
                           "vsync %": 100 * sum(bool(k[2] & 1) for k in known) / len(known)}
    return result


def held(raw, begin, end, period):
    """How a virtual output kept its refreshes from BEGIN to END: each late wake and each picture not ready by the next."""
    ticks = [t for t in raw["ticks"] if begin <= t[0] < end]
    drawn = [t for t in ticks if t[4]]
    late = sum(t[1] > 1_000_000 for t in ticks)
    slow = sum(t[1] + t[2] > period for t in drawn)
    share = (late + slow) / max(1, (end - begin) / period)
    return {"output": raw["virtual"], "driver": raw.get("driver"), "drawn": len(drawn), "woke over 1 ms late": late, "drew into the next refresh": slow,
            "wake": percentiles([t[1] for t in drawn]), "draw": percentiles([t[2] for t in drawn]),
            "copy": percentiles([t[3] for t in drawn if t[3]]), "held": bool(drawn) and share <= HELD}


def app_times(events, app):
    """When the app got each event of the drag (ns), or None: its own record of the same places, in order."""
    out, at = [None] * len(events), 0
    for t, x, y in app:
        for k in range(at, len(events)):
            if abs(events[k][1] - x) <= NEAR and abs(events[k][2] - y) <= NEAR:
                delay = t * 1e9 - events[k][3]
                if 0 <= delay < 1e9:  # another clock or another touch: not said
                    out[k] = int(t * 1e9)
                at = k + 1
                break
    return out


def show(r):
    def line(name, p, extra=""):
        if p:
            print(f"  {name:32}" + "".join(f"{p[k]:8.1f}" for k in ("min", "p50", "p90", "p95", "p99", "max")) + f"  n={p['n']}{extra}")
    p = r["pacing"]
    panel, virtual = r.get("panel"), r.get("virtual")
    if virtual:
        print(f"{virtual['output']}: times on screen leave out a real display's refresh")
        if virtual["driver"]:
            print(f"  its driver: {virtual['driver']}")
        print(f"  its refreshes: {virtual['woke over 1 ms late']} woke over 1 ms late and {virtual['drew into the next refresh']} drew into the "
              f"next, of {p['refreshes']}; ms: " + ", ".join(f"{k} p50 {virtual[k]['p50']:.2f} p99 {virtual[k]['p99']:.2f} max "
                                                             f"{virtual[k]['max']:.2f}" for k in ("wake", "draw") if virtual[k]))
        if not virtual["held"]:
            print(f"  THE OUTPUT DID NOT KEEP {r['hz']:g} Hz: only the figures to the viewer's commit count, not those on screen")
    if r["way"] == "memfd":
        copy = (virtual or {}).get("copy")
        print("frames reached the compositor as shared memory, not as the usual dma-bufs: it copied each to the GPU, which is in "
              "the times on screen" + (f" (ms: p50 {copy['p50']:.2f} p99 {copy['p99']:.2f} max {copy['max']:.2f})" if copy else "")
              + ", and not in those to the viewer's commit")
    else:
        print("frames reached the compositor as dma-bufs of the simulator's surfaces, without a copy")
    print(f"device at {r['hz']:g} Hz" + (f", panel refresh {panel['refresh ns'] / 1e6:.2f} ms, shown without a copy "
                                         f"{panel['zero-copy %']:.0f}%, at vsync {panel['vsync %']:.0f}%" if panel and not virtual else ""))
    print(f"  {'ms':32}" + "".join(f"{k:>8}" for k in ("min", "p50", "p90", "p95", "p99", "max")))
    line("move to screen", r["move to screen"], f" of {r['moves sent']}")
    line("move to viewer's commit", r["move to viewer's commit"])
    line("finger down to screen", r["finger down to screen"], f" of {r['taps sent']}")
    line("finger up to screen", r["finger up to screen"], f" of {r['taps sent']}")
    for name, stage in r["stages"].items():
        line("  " + name, stage)
    line("interval on screen", p["interval"])
    line("interval of viewer's commits", p["committed interval"])
    line("interval published", p["published interval"])
    print(f"  {p['presented']} frames in {p['seconds']:.1f} s, {p['fps']:.2f} a second; {p['missed']} of {p['refreshes']} refreshes "
          f"missed ({p['missed %']:.2f}%): " + ", ".join(f"{k} {v}" for k, v in p["missed where"].items()))
    print(f"  {p['over 1.5 refreshes']} intervals over 1.5 refreshes, {p['under half a refresh']} under half, "
          f"{p['same picture again']} showed the same picture again, {p['discarded by the compositor']} discarded; "
          f"{r['unreadable']} of {r['frames']} frames unreadable", flush=True)


def app_log(path):
    out = []
    try:
        for line in Path(path).read_text(errors="replace").splitlines():
            if m := re.fullmatch(r"touch ([\d.]+) (\d+) (\d+)", line):
                out.append((float(m[1]), int(m[2]), int(m[3])))
    except OSError:
        pass
    return out


class Output:
    """The virtual output isim-view runs in; None in its place: the session's own."""

    def __init__(self, binary, hz, out, options):
        self.out, self.directory = out, Path(tempfile.mkdtemp(prefix="touchlat-", dir="/var/tmp"))  # 0700, a short path
        self.ticks, self.ppm, self.log = self.directory / "ticks", self.directory / "ppm", out / "output.log"
        self.socket = self.directory / "wayland"
        with self.log.open("w") as f:
            self.process = subprocess.Popen([str(binary), str(self.socket), "--hz", f"{hz:g}", "--ticks", str(self.ticks), "--picture",
                                             str(self.ppm), *options], stdin=subprocess.DEVNULL, stdout=f, stderr=f)
        try:
            end = mono() + 10_000_000_000
            while not (said := re.search(r"^virtual-output: (.+?);", self.log.read_text(errors="replace"), re.M)):
                if self.process.poll() is not None or mono() > end:
                    raise NoResult("no virtual output: " + self.log.read_text(errors="replace").strip()[-300:])
                time.sleep(0.05)
        except BaseException:
            self.close()
            raise
        self.said = "virtual output " + said[1]
        driver = re.search(r"^virtual-output: driver (.+)$", self.log.read_text(errors="replace"), re.M)
        self.driver = driver[1] if driver else None

    def close(self):
        """End it; its refreshes. The last picture goes to OUT/screen.png."""
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        ticks = [[int(v) for v in line.split()] for line in self.ticks.read_text().splitlines()] if self.ticks.exists() else []
        if self.ppm.exists():
            png(self.ppm, self.out / "screen.png")
        shutil.rmtree(self.directory, ignore_errors=True)
        return ticks


def png(ppm, to):
    data = ppm.read_bytes()
    head, _, data = data.partition(b"\n")
    w, h = int(head.split()[1]), int(head.split()[2])
    packer, packed = zlib.compressobj(1), []
    for y in range(h):
        packed.append(packer.compress(b"\0" + data[y * w * 3:(y + 1) * w * 3]))
    chunk = lambda kind, body: struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    to.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                   chunk(b"IDAT", b"".join(packed) + packer.flush()) + chunk(b"IEND", b""))


def measure(args):
    hz = float(sim_env(args.device).get("SIMFB_HZ") or 60)
    output = Output(args.virtual_output, hz, args.out, args.output_arg) if args.virtual_output else None
    ticks = []
    try:
        raw = touch_and_watch(args, hz, output)
        said, driver = (output.said, output.driver) if output else (None, None)
    finally:
        if output:
            ticks = output.close()
    if output and output.process.returncode:
        raise NoResult("the virtual output failed: " + output.log.read_text(errors="replace").strip()[-300:])
    raw.update(virtual=said, driver=driver, ticks=ticks)
    (args.out / "raw.json").write_text(json.dumps(raw))
    return raw


def touch_and_watch(args, hz, output):
    log = args.out / "viewer.log"
    env = dict(os.environ, WAYLAND_DISPLAY=str(output.socket)) if output else None
    with log.open("w") as f:
        viewer = subprocess.Popen([str(args.viewer), str(args.device), "--trace-present", *args.view_arg], stdin=subprocess.DEVNULL,
                                  stdout=f, stderr=f, env=env)
    try:
        deadline = mono() + 10_000_000_000
        while not PRESENTED.search(log.read_text(errors="replace")):
            if viewer.poll() is not None or mono() > deadline:
                raise NoResult("isim-view shows none of the simulator's surfaces (no session, locked, display off?): " +
                               " | ".join(log.read_text(errors="replace").splitlines()[-3:]))
            time.sleep(0.1)
        time.sleep(1)
        frames = Frames(args.device / "simfb.dmabuf.sock")
        hid = socket.socket(socket.AF_UNIX)
        hid.connect(str(args.device / "data/simhid.sock"))
        gc.collect()
        gc.disable()
        events = drag_and_tap(frames, hid, hz, args.seconds, args.taps)
        gc.enable()
        if viewer.poll() is not None:
            raise NoResult("isim-view ended during the run")
        time.sleep(0.5)
    finally:
        viewer.terminate()
        try:
            viewer.wait(5)
        except subprocess.TimeoutExpired:
            viewer.kill()
            viewer.wait()
    shown, how, discarded = viewer_lines(log.read_text(errors="replace"))
    ways = set(WAY.findall(log.read_text(errors="replace")))
    if len(ways) != 1:
        raise NoResult(f"isim-view changed how it shows frames during the run ({', '.join(sorted(ways))})")
    return dict(hz=hz, way=ways.pop(), events=events, frames=frames.seen, shown=shown, how=how, discarded=discarded,
                app=app_log(args.app_log) if args.app_log else [])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("device", type=Path, nargs="?")
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--viewer", type=Path)
    p.add_argument("--view-arg", action="append", default=[])
    p.add_argument("--virtual-output", type=Path, help="virtual-output/'s binary: no desktop is used")
    p.add_argument("--output-arg", action="append", default=[], help="for it: --output-arg=--scale --output-arg=1")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--taps", type=int, default=40)
    p.add_argument("--app-log", type=Path, help="touchlat.app's standard output")
    p.add_argument("--report", type=Path, metavar="OUT")
    args = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        if args.report:
            args.out, raw = args.report, json.loads((args.report / "raw.json").read_text())
        elif None in (args.device, args.out, args.viewer):
            p.error("DEVICE, OUT and --viewer, or --report OUT")
        else:
            args.out.mkdir(parents=True, exist_ok=True)
            raw = json.loads(json.dumps(measure(args)))
        result = analyse(raw)
    except NoResult as why:
        print(f"touchlat: no result: {why}", file=sys.stderr)
        return 3
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    show(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

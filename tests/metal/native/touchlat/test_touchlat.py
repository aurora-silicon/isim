"""touchlat.py against a stand-in simulator of known latency: python3 -B test_touchlat.py"""
import bisect
import fcntl
import json
import mmap
import os
from pathlib import Path
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import touchlat as t

W, H, STRIDE = 360, 800, 1472
XRGB = 0x34325258
FAKE_VIEWER = """#!/usr/bin/env python3
import socket, struct, sys, time
m = struct.Struct("<IIQQ8I")
s = socket.socket(socket.AF_UNIX); s.connect(sys.argv[1] + "/simfb.dmabuf.sock")
s.sendall(m.pack(3, 0, 1, *[0] * 9))
offset = max(time.time_ns() - time.monotonic_ns() for _ in range(200))
while True:
    b = b""
    while len(b) < m.size:
        d, fds, _, _ = socket.recv_fds(s, m.size - len(b), 1)
        if not d: sys.exit()
        b += d
    op, sid, seq, at, *_ = m.unpack(b)
    if op != 2: continue
    now = at - offset  # the frame's own time: a busy machine changes nothing
    s.sendall(m.pack(4, sid, seq, *[0] * 9))
    print(f"isim-view: presented dmabuf {seq} 1 {now} {now + 5000000}", flush=True)
    print(f"isim-view: shown dmabuf {seq} {seq} 16666666 9", flush=True)
"""


class Fake(threading.Thread):
    """simhid and simfb: a frame every refresh with the newest touch that is DELAY old."""

    def __init__(self, device, hz, delay):
        super().__init__(daemon=True)
        self.hz, self.delay, self.touches, self.clients, self.stop = hz, delay, [], {}, False
        (device / "data").mkdir()
        (device / "sim.env").write_text(f"SIMFB_HZ={hz}\n")
        self.hid, self.fb = socket.socket(socket.AF_UNIX), socket.socket(socket.AF_UNIX)
        self.hid.bind(str(device / "data/simhid.sock"))
        self.fb.bind(str(device / "simfb.dmabuf.sock"))
        self.hid.listen()
        self.fb.listen()
        self.fds, self.lost, self.offset = [], [], t.wall_offset()
        for _ in range(8):  # enough that a busy machine's late reader costs no frame
            fd = os.memfd_create("surface", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
            os.truncate(fd, -(-STRIDE * H // 16384) * 16384)
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_SHRINK)  # as simfb's, for /dev/udmabuf
            self.fds.append((fd, mmap.mmap(fd, STRIDE * H)))
        threading.Thread(target=self.read_touches, daemon=True).start()
        threading.Thread(target=self.accept, daemon=True).start()

    def read_touches(self):
        for line in self.hid.accept()[0].makefile():
            _, kind, x, y = line.split()
            self.touches.append((time.monotonic_ns(), kind, float(x), float(y)))

    def accept(self):
        while True:
            c = self.fb.accept()[0]
            for sid, (fd, _) in enumerate(self.fds):
                socket.send_fds(c, [t.MSG.pack(t.SURFACE, sid, 0, STRIDE * H, W, H, STRIDE, XRGB, 0, 0, 0, 0)], [fd])
            self.clients[c] = set()
            threading.Thread(target=self.drain, args=(c,), daemon=True).start()

    def drain(self, client):
        """The HELLO and RELEASEs: a surface is written again when every client has given it back, as simfb's."""
        try:
            while b := client.recv(t.MSG.size, socket.MSG_WAITALL):
                op, sid, *_ = t.MSG.unpack(b)
                if op == t.RELEASE:
                    self.clients[client].discard(sid)
        except (OSError, struct.error, KeyError):
            pass

    def run(self):
        period, n = 1e9 / self.hz, 0
        spots = t.cells(W, H, STRIDE)
        start = time.monotonic_ns()
        while not self.stop:
            n += 1
            due = int(start + n * period)  # what a frame holds and says is of this time, however late the thread runs
            time.sleep(max(0, (due - time.monotonic_ns()) / 1e9))
            if n % 100 == 50:  # one refresh in a hundred is lost
                self.lost.append(due)
                continue
            old = [e for e in list(self.touches) if e[0] <= due - self.delay]
            x, y, down = (int(old[-1][2] * 1024), int(old[-1][3] * 1024), old[-1][1] != "up") if old else (0, 0, 0)
            bits = t.spell(n, x, y, int(down), sum(e[1] == "down" for e in old))
            held = set().union(*list(self.clients.values()))
            sid = next((i for k in range(len(self.fds)) if (i := (n + k) % len(self.fds)) not in held), None)
            if sid is None:
                self.lost.append(due)
                continue
            memory = self.fds[sid][1]
            for i, at in enumerate(spots):
                memory[at] = 255 if bits >> (63 - i) & 1 else 0
            message = t.MSG.pack(t.FRAME, sid, n, self.offset + due, W, H, STRIDE, 2000, 0, 0, 0, 0)
            for c in list(self.clients):
                try:
                    self.clients[c].add(sid)
                    c.sendall(message)
                except OSError:
                    del self.clients[c]


class Bits(unittest.TestCase):
    def test_round_trip_and_damage(self):
        for want in ((0, 0, 0, 0, 0), (65535, 1023, 1023, 1, 127), (1234, 567, 89, 1, 5)):
            v = t.spell(*want)
            self.assertEqual(t.read_bits(v), want)
            for bit in range(64):
                self.assertIsNone(t.read_bits(v ^ 1 << bit), bit)

    def test_the_c_crc(self):
        source = Path(__file__).with_name("main.m").read_text()
        c = source[source.index("static uint8_t crc8("):source.index("@interface CodeView")]
        with tempfile.TemporaryDirectory() as d:
            Path(d, "c.c").write_text("#include <stdint.h>\n#include <stdio.h>\n" + c +
                                      "int main(void) { for (uint64_t v = 1; v >> 52 == 0; v = v * 3 + 1) printf(\"%u\\n\", crc8(v)); }")
            subprocess.run(["cc", "-o", d + "/c", d + "/c.c"], check=True)
            v, got = 1, subprocess.check_output([d + "/c"], text=True).split()
            for line in got:
                self.assertEqual(int(line), t.crc8(v))
                v = v * 3 + 1

    def test_places_do_not_repeat_soon(self):
        self.assertEqual(len({t.place(k) for k in range(6144)}), 6144)


class Run(unittest.TestCase):
    def go(self, hz, delay):
        with tempfile.TemporaryDirectory() as d:
            device = Path(d)
            fake = Fake(device, hz, delay)
            fake.start()
            viewer = device / "viewer"
            viewer.write_text(FAKE_VIEWER)
            viewer.chmod(0o755)
            p = subprocess.run([sys.executable, "-B", t.__file__, str(device), str(device / "out"), "--viewer", str(viewer),
                                "--seconds", "4", "--taps", "4"], capture_output=True, text=True)
            fake.stop = True
            self.assertEqual(p.returncode, 0, p.stderr)
            return [json.loads((device / f"out/{name}.json").read_text()) for name in ("result", "raw")] + [fake]

    def test_known_latency(self):
        for hz in (60, 120):
            with self.subTest(hz=hz):
                (r, raw, fake), period = self.go(hz, 20_000_000), 1e3 / hz
                # a touch waits 20 ms, then for the next frame (up to a refresh), then 5 ms to its presentation
                moves = r["move to screen"]
                self.assertGreater(moves["min"], 24.5)
                # the moves of 4 s meet a part of the phases only: the median is that of the frames there were
                published, at = sorted(f[1] for f in raw["frames"]), [(e[3], g[0]) for e, g in zip(raw["events"], fake.touches) if e[0] == "move"]
                begin, end = raw["events"][0][3] + 1_000_000_000, next(e[3] for e in raw["events"] if e[0] == "up")
                # (and are read from the socket when the machine gets to it)
                due = t.percentiles([published[bisect.bisect_left(published, read + 20_000_000)] + 5_000_000 - sent for sent, read in at if sent >= begin])
                self.assertAlmostEqual(moves["p50"], due["p50"], delta=1)
                self.assertAlmostEqual(moves["p95"], due["p95"], delta=2)
                self.assertGreater(r["moves on screen"], .98 * r["moves sent"])
                self.assertEqual((r["taps sent"], r["finger down to screen"]["n"], r["finger up to screen"]["n"]), (4, 4, 4))
                self.assertAlmostEqual(r["stages"]["submit to published"]["p50"], 2, delta=.1)
                self.assertAlmostEqual(r["stages"]["commit to screen"]["p50"], 5, delta=.1)
                pacing = r["pacing"]
                self.assertAlmostEqual(pacing["interval"]["p50"], period, delta=.5)
                # the lost ones, each an app tick that never came
                self.assertAlmostEqual(pacing["missed"], sum(begin <= at + 5_000_000 < end for at in fake.lost), delta=2)
                self.assertGreaterEqual(pacing["missed where"]["drawn late or never"], pacing["missed"] - 2)
                self.assertEqual((r["unreadable"], r["way"]), (0, "dmabuf"))
                self.assertEqual(r["panel"], {"refresh ns": 16666666, "zero-copy %": 100, "vsync %": 100})


class Analysis(unittest.TestCase):
    def raw(self):
        """2 s at 100 Hz: a move every 10 ms, on screen 30 ms later; frame K spells move K."""
        ms = 1_000_000
        events = [("move" if k else "down", *t.place(k), k * 10 * ms + ms) for k in range(301)] + [("up", *t.place(300), 3100 * ms)]
        frames, shown = [], {}
        for k in range(301):
            at = events[k][3]
            frames.append([k + 1, at + 20 * ms, at + 15 * ms, at + 21 * ms, t.spell(k, *t.place(k), 1, 1)])
            shown[k + 1] = [at + 22 * ms, at + 30 * ms]
        return dict(hz=100, events=events, frames=frames, shown=shown, how={}, discarded=[], app=[])

    def test_where_a_refresh_is_lost(self):
        raw = self.raw()
        r = t.analyse(json.loads(json.dumps(raw)))
        self.assertEqual({r["move to screen"][k] for k in ("min", "p50", "p99")}, {30})
        self.assertEqual(sum(v for k, v in r["pacing"]["missed where"].items() if k != "at the ends"), 0)
        del raw["shown"][151]                       # published, never shown
        del raw["frames"][200], raw["shown"][201]   # never published
        r = t.analyse(json.loads(json.dumps(raw)))
        where = r["pacing"]["missed where"]
        self.assertEqual((where["not shown"], where["drawn late or never"], where["late"]), (1, 1, 0))
        self.assertEqual(r["move to screen"]["max"], 40)   # the move of a lost frame is in the next
        self.assertEqual(r["moves on screen"], r["moves sent"])
        for k in range(251, 302):                   # everything a refresh later from here on
            if k in raw["shown"]:
                raw["shown"][k][1] += 10_000_000
        self.assertEqual(t.analyse(json.loads(json.dumps(raw)))["pacing"]["missed where"]["late"], 1)

    def test_virtual_output_that_does_not_keep_its_rate(self):
        ms = 1_000_000
        for late, draw, held in ((0, 3, True), (2, 3, False), (0, 11, False)):
            raw = self.raw()
            # a refresh every 10 ms; three of them wake LATE ms late and draw for DRAW
            raw["ticks"] = [[k * 10 * ms, late * ms if k in (150, 160, 170) else 0, (draw if k in (150, 160, 170) else 3) * ms, k % 2 * ms, k * 10 * ms + 1]
                            for k in range(320)]
            raw.update(virtual="virtual output", way="memfd")
            r = t.analyse(json.loads(json.dumps(raw)))["virtual"]
            self.assertEqual(r["held"], held)
            self.assertEqual((r["copy"]["n"], r["copy"]["max"]), ((r["drawn"] + 1) // 2, 1))
            self.assertEqual((r["woke over 1 ms late"], r["drew into the next refresh"]), (3 * (late > 1), 3 * (draw > 10)))
        raw["ticks"] = []  # nothing drawn: nothing held
        self.assertFalse(t.analyse(json.loads(json.dumps(raw)))["virtual"]["held"])

    def test_virtual_output_that_fails(self):
        with tempfile.TemporaryDirectory() as d:
            binary = Path(d, "output")
            binary.write_text("#!/bin/sh\necho no EGL >&2; exit 2\n")
            binary.chmod(0o755)
            private = Path(d, "private")
            private.mkdir()
            with unittest.mock.patch.object(t.tempfile, "mkdtemp", return_value=str(private)):
                with self.assertRaisesRegex(t.NoResult, "no virtual output: no EGL"):
                    t.Output(binary, 120, Path(d), [])
            self.assertFalse(private.exists())

    def test_app_times(self):
        raw = self.raw()
        raw["app"] = [(e[3] / 1e9 + .004, e[1] + 1, e[2]) for e in raw["events"][::2]]
        r = t.analyse(json.loads(json.dumps(raw)))
        self.assertAlmostEqual(r["stages"]["move to app"]["p50"], 4, delta=.01)
        self.assertAlmostEqual(r["stages"]["app to render server's submit"]["p50"], 11, delta=.01)
        raw["app"] = [(t_ + 5000, x, y) for t_, x, y in raw["app"]]  # another clock: said nothing of
        self.assertNotIn("move to app", t.analyse(json.loads(json.dumps(raw)))["stages"])

    def test_no_result(self):
        raw = self.raw()
        raw["shown"] = {}
        with self.assertRaisesRegex(t.NoResult, "presented no frame"):
            t.analyse(raw)
        raw = self.raw()
        for f in raw["frames"]:
            f[4] = 0
        with self.assertRaisesRegex(t.NoResult, "in front"):
            t.analyse(raw)
        with self.assertRaisesRegex(t.NoResult, "MONOTONIC"):
            t.viewer_lines("isim-view: presented dmabuf 1 0 5 6")


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""latprobe: touch-to-frame latency of a booted isim device, headless, per gesture.

usage: latprobe.py DEVICE_DIR OUT.jsonl [--gestures 12] [--idle-ms 1000] [--step-ms 8.33] [--steps 20]
                   [--x 0.82] [--y 0.485] [--dx 0.01] [--ring PATH] [--hid PATH] [--dmabuf [SOCK]]

--dmabuf reads the frames as isim-view does instead: a client of simfb's zero-copy socket (sim.env's SIMFB_DMABUF_SOCK,
found as isim-view finds it, or SOCK), which hands over each swapchain surface's memory once, then names the surface of each frame. The
probe then never stamps the ring, so simfb copies nothing into it (the viewer's path), and a frame's publish time
is when simfb notified its dma-buf clients.

Sends the drag of the 15 December KWin trial through the device's simhid socket (`touch down`, STEPS moves
of DX left STEP_MS apart, STEPS back, `touch up`), after IDLE_MS with no new frame, and watches the device's
SimFramebuffer ring (docs/protocols/SIMFB.md), keeping its reader stamp (want_ns) fresh so simfb publishes
every frame. Each frame also keeps a strip of the screen (the green channel of STRIP_ROWS rows), from which
latreport.py measures how far the content moved, so the drag lag (finger -> content) can be fitted. Each gesture
also records simfb's statistics over it (presents, superseded ones, copies, the
submit -> GPU-complete wait and the copy time). Each published frame is recorded with the time the probe saw it, its slot's publish time and
age (publish - SwapSubmit), and whether its pixels differ from the frame before the gesture (sampled rows).
With --dmabuf each frame also counts `early`: FRAMEs at which the previous newest frame's surface no longer held the
pixels it had at its own FRAME, i.e. the render server drew into a surface a viewer could still be showing (zero-copy
has no fences; simfb must not hand such a surface out).

Writes one JSON line per gesture, every time CLOCK_MONOTONIC ns: the touch events' send times and the frames
seen until 1.5 s after the last event. `latreport.py` joins them with mtlvk's MTLVK_TIMING=2 lines.
The ring's times are CLOCK_REALTIME; `realtime_minus_mono` (measured at start) converts them.
"""
import argparse
import base64
import hashlib
import json
import mmap
import os
import select
import socket
import struct
import sys
import time

MAGIC = 0x52424653
STRIP_ROWS = (0.13, 0.15, 0.25, 0.27)  # rows through the Home screen's two icon rows (fractions of the height)


def mono():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def real():
    return time.clock_gettime_ns(time.CLOCK_REALTIME)


def clock_offset():
    """CLOCK_REALTIME - CLOCK_MONOTONIC, from the tightest of 200 bracketed reads."""
    best = None
    for _ in range(200):
        a = mono()
        r = real()
        b = mono()
        if best is None or b - a < best[0]:
            best = (b - a, r - (a + b) // 2)
    return best[1]


def sim_env(dev):
    env = {}
    try:
        for line in open(os.path.join(dev, "sim.env")):
            k, _, v = line.strip().partition("=")
            if k:
                env[k] = v.strip('"')
    except OSError:
        pass
    return env


def find_ring(dev):
    name = os.path.basename(sim_env(dev).get("SIMFB_RING", "x86sim-a64-simfb.ring"))
    for p in (os.path.join("/dev/shm", name), os.path.join(dev, "data", name), os.path.join(dev, "simfb.ring")):
        if os.path.exists(p):
            return p
    sys.exit(f"latprobe: no ring {name} in /dev/shm (pass --ring)")


def guest_path(dev, v):
    """A sim.env path on the host, as isim-view maps it: Darling's /Volumes/SystemRoot is /, /opt/isim/dev the device."""
    if v.startswith("/Volumes/SystemRoot"):
        v = v[len("/Volumes/SystemRoot"):]
    if v == "/opt/isim/dev" or v.startswith("/opt/isim/dev/"):
        return os.path.join(dev, v[len("/opt/isim/dev/"):])
    return v


def find_dmabuf(dev):
    """simfb's zero-copy socket: sim.env's SIMFB_DMABUF_SOCK, else <dev>/simfb.dmabuf.sock (isim-view's rule)."""
    v = sim_env(dev).get("SIMFB_DMABUF_SOCK")
    p = guest_path(dev, v) if v else os.path.join(dev, "simfb.dmabuf.sock")
    if not os.path.exists(p):
        sys.exit(f"latprobe: no dma-buf socket {p} (pass --dmabuf SOCK)")
    return p


def find_hid(dev):
    for p in (os.path.join(dev, "data", "simhid.sock"), os.path.join(dev, "simhid.sock")):
        if os.path.exists(p):
            return p
    for root, _, files in os.walk(dev):
        if "simhid.sock" in files:
            return os.path.join(root, "simhid.sock")
    sys.exit("latprobe: no simhid.sock under the device (pass --hid)")


def pixels_strip(m, base, w, h, stride):
    """The green channel of the STRIP_ROWS rows of a BGRA image at `base` in `m`, base64 (rows x width bytes)."""
    rows = b"".join(m[base + int(f * h) * stride: base + int(f * h) * stride + w * 4][1::4] for f in STRIP_ROWS)
    return base64.b64encode(rows).decode()


def pixels_digest(m, base, w, h, stride, rows=96):
    """A hash of `rows` evenly spaced rows of a BGRA image (enough to see a drag move the Home screen)."""
    d = hashlib.blake2b(digest_size=16)
    for k in range(rows):
        y = (k * h) // rows
        d.update(m[base + y * stride: base + y * stride + w * 4])
    return d.hexdigest()


class Ring:
    def __init__(self, path):
        fd = os.open(path, os.O_RDWR)
        try:
            self.m = mmap.mmap(fd, os.fstat(fd).st_size)
        finally:
            os.close(fd)
        magic, self.version, self.nslots, self.slot_bytes, self.w, self.h, self.stride = struct.unpack_from("<7I", self.m, 0)
        if magic != MAGIC:
            sys.exit(f"latprobe: {path} is not a simfb ring")
        self.stamped = 0

    def want(self):
        """Moves the reader stamp 3 s ahead, at most every 0.5 s."""
        now = real()
        if now - self.stamped > 500_000_000:
            struct.pack_into("<Q", self.m, 48, now + 3_000_000_000)
            self.stamped = now

    def seq(self):
        return struct.unpack_from("<QI", self.m, 32)

    def slot(self, i):
        seq, time_ns, w, h, stride, age_us = struct.unpack_from("<QQIIII", self.m, 64 + 32 * i)
        return seq, time_ns, age_us

    STATS = ("submits", "superseded", "watchdog", "copied", "ready_at_submit", "wait_ns", "wait_max_ns", "copy_ns",
             "copy_max_ns")

    def stats(self):
        """simfb's statistics at 192 (SIMFB.md), since its process started."""
        return dict(zip(self.STATS, struct.unpack_from("<9Q", self.m, 192)))

    def strip(self, i):
        return pixels_strip(self.m, 4096 + i * self.slot_bytes, self.w, self.h, self.stride)

    def digest(self, i):
        return pixels_digest(self.m, 4096 + i * self.slot_bytes, self.w, self.h, self.stride)


class RingFrames:
    """Frames as the ring publishes them, the reader stamp kept fresh."""

    def __init__(self, ring, offset):
        self.ring, self.offset = ring, offset
        self.last = ring.seq()[0]

    def seq(self):
        self.ring.want()
        return self.ring.seq()[0]

    def current(self):
        latest = self.ring.seq()[1]
        return self.ring.digest(latest), self.ring.strip(latest)

    def poll(self, timeout_s):
        """The newest frame published since the last poll ({seq, seen, published, age_us, digest, strip}), or None."""
        time.sleep(timeout_s)
        self.ring.want()
        seq, latest = self.ring.seq()
        if seq == self.last:
            return None
        self.last = seq
        seen = mono()
        sseq, t_pub, age = self.ring.slot(latest)
        d, strip = self.ring.digest(latest), self.ring.strip(latest)
        if self.ring.slot(latest)[0] != sseq:  # rewritten while read
            return None
        return {"seq": seq, "seen": seen, "published": t_pub - self.offset, "age_us": age, "digest": d, "strip": strip}


class DmabufFrames:
    """Frames as simfb hands them to isim-view (host/simfb/simfb.c dmabuf_msg: 56-byte messages, a SURFACE with
    its memfd once per surface, then a FRAME naming the surface of each present)."""
    MSG = struct.Struct("<IIQQIIIIIIII")

    def __init__(self, path, offset, release=False):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.connect(path)
        self.s.setblocking(False)
        self.offset, self.buf, self.surfaces, self.latest, self.n = offset, b"", {}, None, 0
        self.newest = None  # (sid, digest when its FRAME came, seq) of the newest frame
        # release: a viewer of simfb's release protocol (op 3 HELLO, op 4 RELEASE, docs/protocols/SIMFB.md), which
        # shows the newest frame and releases its surface when a newer one comes
        self.release = release
        if release:
            self._send(3, 0, 1)
        deadline = mono() + 2_000_000_000
        while self.latest is None and mono() < deadline:  # simfb sends the screen's surface at once
            self._read(0.05)

    def _read(self, timeout_s):
        """Reads what came (waiting at most timeout_s for the first byte): [(frame message, time read)]."""
        out = []
        if not select.select([self.s], [], [], timeout_s)[0]:
            return out
        while True:
            try:
                data, fds, _, _ = socket.recv_fds(self.s, self.MSG.size - len(self.buf), 1)
            except BlockingIOError:
                return out
            if not data:
                sys.exit("latprobe: simfb closed the dma-buf socket")
            self.buf += data
            for fd in fds:
                self.pending_fd = fd
            if len(self.buf) < self.MSG.size:
                continue
            op, sid, f0, f1, w, h, stride, f2, *_ = self.MSG.unpack(self.buf)
            self.buf = b""
            if op == 1:  # SURFACE: f0 offset in the memfd, f1 its allocation
                fd = self.pending_fd
                page = mmap.ALLOCATIONGRANULARITY
                start = f0 - f0 % page
                m = mmap.mmap(fd, f1 + f0 - start, mmap.MAP_SHARED, mmap.PROT_READ, offset=start)
                os.close(fd)
                self.surfaces[sid] = (m, f0 - start, w, h, stride)
            elif op == 2:  # FRAME: f0 seq, f1 CLOCK_REALTIME at the notification, f2 age_us
                # Until this FRAME the newest frame's surface was the one on screen: if its pixels changed since
                # its own FRAME, the render server drew into it while a viewer could still be showing it (early).
                early = 0
                if self.newest is not None and self.newest[0] in self.surfaces:
                    early = int(self._digest(self.newest[0]) != self.newest[1])
                if self.release and self.newest is not None:
                    self._send(4, self.newest[0], self.newest[2])
                digest = self._digest(sid)
                self.newest = (sid, digest, f0)
                self.latest = sid
                out.append(((sid, f0, f1, f2), mono(), digest, early))

    def _digest(self, sid):
        m, base, w, h, stride = self.surfaces[sid]
        return pixels_digest(m, base, w, h, stride)

    def _send(self, op, sid, f0):
        # Losing a RELEASE can stall the producer. Never continue timing
        # with a missing or partially written record.
        data = self.MSG.pack(op, sid, f0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        try:
            if self.s.send(data) != len(data):
                raise OSError("short write")
        except OSError as exc:
            self.s.close()
            sys.exit(f"latprobe: incomplete dma-buf message {op} ({exc}), invalid run")

    def close(self):
        self.s.close()
        for m, *_ in self.surfaces.values():
            m.close()

    def seq(self):
        for _ in self._read(0):
            self.n += 1
        return self.n

    def current(self):
        m, base, w, h, stride = self.surfaces[self.latest]
        return pixels_digest(m, base, w, h, stride), pixels_strip(m, base, w, h, stride)

    def poll(self, timeout_s):
        msgs = self._read(timeout_s)
        if not msgs:
            return None
        self.n += len(msgs)
        (sid, seq, t_wall, age), seen, digest, _ = msgs[-1]  # the newest, as isim-view shows only that
        m, base, w, h, stride = self.surfaces[sid]
        return {"seq": seq, "seen": seen, "published": t_wall - self.offset, "age_us": age,
                "digest": digest, "strip": pixels_strip(m, base, w, h, stride),
                "skipped": len(msgs) - 1, "early": sum(e for *_, e in msgs)}


def first_changed(frames, moved):
    """Exclude work already submitted when the gesture first moved."""
    return next((f for f in frames if f["changed"] and f["published"] - 1000 * f["age_us"] >= moved), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("device")
    ap.add_argument("out")
    ap.add_argument("--gestures", type=int, default=12)
    ap.add_argument("--idle-ms", type=float, default=1000)
    ap.add_argument("--step-ms", type=float, default=8.33)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--x", type=float, default=0.82)
    ap.add_argument("--y", type=float, default=0.485)
    ap.add_argument("--dx", type=float, default=0.01)
    ap.add_argument("--ring")
    ap.add_argument("--hid")
    ap.add_argument("--dmabuf", nargs="?", const="", default=None)
    ap.add_argument("--release", action="store_true",
                    help="with --dmabuf: say HELLO and release each frame's surface once a newer frame comes, as "
                         "isim-view does, so simfb's release gate counts this reader as a viewer")
    a = ap.parse_args()
    ring = Ring(a.ring or find_ring(a.device))
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(10)
    s.connect(a.hid or find_hid(a.device))
    f = s.makefile("rw")
    for _ in range(50):
        f.write("ping\n")
        f.flush()
        if "hid=1" in f.readline():
            break
        time.sleep(0.2)
    else:
        sys.exit("latprobe: simhid not ready")
    offset = clock_offset()
    if a.dmabuf is not None:
        src = DmabufFrames(a.dmabuf or find_dmabuf(a.device), offset, a.release)
    else:
        src = RingFrames(ring, offset)
    out = open(a.out, "w")
    head = {"ring": {"version": ring.version, "w": ring.w, "h": ring.h, "nslots": ring.nslots},
            "source": "dmabuf" if a.dmabuf is not None else "ring",
            "realtime_minus_mono": offset, "args": vars(a), "sim_env_hz": sim_env(a.device).get("SIMFB_HZ"),
            "strip_rows": STRIP_ROWS}
    out.write(json.dumps({"probe": head}) + "\n")

    def watch(until, frames, base_digest):
        """Records the frames published until `until` (mono ns)."""
        while mono() < until:
            fr = src.poll(min(0.0005, max(0, until - mono()) / 1e9))
            if fr:
                fr["changed"] = fr.pop("digest") != base_digest
                frames.append(fr)

    for g in range(a.gestures):
        # idle: no new frame for idle_ms (at most 5 s)
        last, quiet_from, t0 = src.seq(), mono(), mono()
        while mono() - quiet_from < a.idle_ms * 1e6 and mono() - t0 < 5e9:
            seq = src.seq()
            if seq != last:
                last, quiet_from = seq, mono()
            time.sleep(0.002)
        seq = last
        base_digest, base_strip = src.current()
        events, frames = [], []
        before = ring.stats()
        x = a.x
        t_start = mono()
        plan = [("down", x)] + [("move", a.x - a.dx * k) for k in range(1, a.steps + 1)] + \
               [("move", a.x - a.dx * (a.steps - k)) for k in range(1, a.steps + 1)] + [("up", a.x)]
        for k, (kind, x) in enumerate(plan):
            at = t_start + int(k * a.step_ms * 1e6)
            watch(at, frames, base_digest)
            f.write(f"touch {kind} {x:.4f} {a.y:.4f}\n")
            f.flush()
            events.append((kind, round(x, 4), mono()))
        watch(mono() + 1_500_000_000, frames, base_digest)
        after = ring.stats()
        simfb = {k: after[k] - before[k] for k in Ring.STATS if not k.endswith("_max_ns")}
        simfb.update({k: after[k] for k in Ring.STATS if k.endswith("_max_ns")})
        out.write(json.dumps({"gesture": g, "idle_seq": seq, "events": events, "frames": frames, "simfb": simfb,
                              "base_strip": base_strip}) + "\n")
        out.flush()
        moved = next(t for k, _, t in events if k == "move")
        first = first_changed(frames, moved)
        early = sum(fr.get("early", 0) for fr in frames)
        print(f"gesture {g}: first changed frame seen {((first['seen'] - moved) / 1e6) if first else float('nan'):.1f} ms "
              f"after the first move ({len(frames)} frames" + (f", {early} drawn into while newest" if early else "") + ")",
              flush=True)
    s.close()


if __name__ == "__main__":
    main()

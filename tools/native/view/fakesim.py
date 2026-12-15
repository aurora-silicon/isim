#!/usr/bin/env python3
"""A stand-in simulator for testing isim-view without a booted device.

Creates <dev>/simfb.ring (a version-2 simfb ring, docs/protocols/SIMFB.md) and serves <dev>/data/simhid.sock
(docs/protocols/SIMHID.md) the way the real pair does, closely enough to measure the viewer:

  * every simhid line is logged to <dev>/fakesim.log with its CLOCK_REALTIME arrival time;
  * `touch down` paints the whole screen a new colour into a slot other than the latest and publishes it
    (slot seq, latest, header seq, FUTEX_WAKE), so tap -> frame can be timed end to end;
  * `rotate left|right` / `orientation <name>` write <dev>/data/orientation as simhid does;
  * a static screen republishes its latest slot (header seq and slot time only) at most once a second, and only
    while a reader keeps want_ns ahead, like simfb;
  * --animate HZ publishes a new frame HZ times a second (a moving bar) for a busy-screen measurement.

Usage: fakesim.py DEV [--size WxH] [--scale S] [--animate HZ]
"""
import argparse, ctypes, mmap, os, platform, select, socket, struct, sys, time

MAGIC = 0x52424653  # 'SFBR' little-endian
HDR = 4096
SYS_FUTEX = {"x86_64": 202, "aarch64": 98}[platform.machine()]
libc = ctypes.CDLL(None, use_errno=True)

COLORS = [0xFF2D6CDF, 0xFF27AE60, 0xFFE67E22, 0xFF8E44AD, 0xFFC0392B, 0xFF16A085]


def now_rt():
    return time.clock_gettime_ns(time.CLOCK_REALTIME)


class Ring:
    def __init__(self, path, w, h, nslots=3):
        self.w, self.h, self.stride, self.n = w, h, w * 4, nslots
        page = 16384
        self.slot_bytes = (self.stride * h + page - 1) // page * page
        size = HDR + nslots * self.slot_bytes
        tmp = path + ".new"
        fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(fd, size)
        self.mm = mmap.mmap(fd, size)
        os.close(fd)
        struct.pack_into("<IIIIIII", self.mm, 0, MAGIC, 2, nslots, self.slot_bytes, w, h, self.stride)
        os.rename(tmp, path)
        self.seq_addr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm, 32))
        self.seq = 0
        self.latest = None
        self.slot_seq = [0] * nslots
        self.rows = {}
        self.frames = {}

    def want(self):
        return struct.unpack_from("<Q", self.mm, 48)[0] > now_rt()

    def _row(self, color):
        r = self.rows.get(color)
        if r is None:
            r = struct.pack("<I", color) * self.w
            self.rows[color] = r
        return r

    def frame(self, color):
        """A full frame: a dark status band on top and a white square under its left end (so rotation and
        mirroring show in a screenshot), the rest `color`"""
        f = self.frames.get(color)
        if f is None:
            bh, sq = self.h // 24, self.w // 5
            sq_row = struct.pack("<I", 0xFFFFFFFF) * sq + struct.pack("<I", color) * (self.w - sq)
            f = self._row(0xFF101010) * bh + sq_row * sq + self._row(color) * (self.h - bh - sq)
            self.frames[color] = f
        return f

    def paint(self, slot, color, bar=None):
        base = HDR + slot * self.slot_bytes
        n = self.stride * self.h
        self.mm[base:base + n] = self.frame(color)
        if bar is not None:  # a 1/8-height white bar at row `bar`
            bh = self.h // 8
            y0 = bar % (self.h - bh)
            self.mm[base + y0 * self.stride:base + (y0 + bh) * self.stride] = self._row(0xFFFFFFFF) * bh

    def free_slot(self):
        return 0 if self.latest is None else (self.latest + 1) % self.n

    def publish(self, slot):
        self.seq += 1
        rec = 64 + 32 * slot
        struct.pack_into("<Q", self.mm, rec, 0)
        struct.pack_into("<QIIII", self.mm, rec + 8, now_rt(), self.w, self.h, self.stride, 0)
        struct.pack_into("<Q", self.mm, rec, self.seq)
        self.slot_seq[slot] = self.seq
        struct.pack_into("<I", self.mm, 40, slot)
        struct.pack_into("<Q", self.mm, 32, self.seq)
        self.latest = slot
        self.wake()

    def republish(self):
        if self.latest is None:
            return
        self.seq += 1
        struct.pack_into("<Q", self.mm, 64 + 32 * self.latest + 8, now_rt())
        struct.pack_into("<Q", self.mm, 32, self.seq)
        self.wake()

    def wake(self):
        libc.syscall(ctypes.c_long(SYS_FUTEX), ctypes.c_void_p(self.seq_addr), ctypes.c_int(1),
                     ctypes.c_int(0x7FFFFFFF), None, None, ctypes.c_int(0))


ROT = ["portrait", "landscapeLeft", "portraitUpsideDown", "landscapeRight"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dev")
    ap.add_argument("--size", default="1206x2622")
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--animate", type=float, default=0.0)
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    data = os.path.join(a.dev, "data")
    os.makedirs(data, exist_ok=True)
    with open(os.path.join(a.dev, "sim.env"), "w") as f:
        f.write(f"SIMULATOR_MAINSCREEN_WIDTH={w}\nSIMULATOR_MAINSCREEN_HEIGHT={h}\nSIMULATOR_MAINSCREEN_SCALE={a.scale:g}\n")
    with open(os.path.join(data, "orientation"), "w") as f:
        f.write("portrait\n")
    ring = Ring(os.path.join(a.dev, "simfb.ring"), w, h)
    ci = 0
    ring.paint(0, COLORS[0])
    ring.publish(0)
    log = open(os.path.join(a.dev, "fakesim.log"), "a", buffering=1)
    sp = os.path.join(data, "simhid.sock")
    try:
        os.unlink(sp)
    except FileNotFoundError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sp)
    srv.listen(8)
    clients = {}
    rot = 0
    last_pub = time.monotonic()
    period = 1.0 / a.animate if a.animate > 0 else None
    next_anim = time.monotonic()
    frame = 0
    print(f"fakesim: {a.dev} {w}x{h} ring {ring.n}x{ring.slot_bytes}", file=sys.stderr, flush=True)
    while True:
        now = time.monotonic()
        if period:
            timeout = max(0.0, next_anim - now)
        else:
            timeout = max(0.0, last_pub + 1.0 - now)
        r, _, _ = select.select([srv] + list(clients), [], [], timeout)
        for s in r:
            if s is srv:
                c, _ = srv.accept()
                clients[c] = b""
                continue
            d = s.recv(65536)
            if not d:
                del clients[s]
                s.close()
                continue
            buf = clients[s] + d
            *lines, clients[s] = buf.split(b"\n")
            for ln in lines:
                t = now_rt()
                line = ln.decode(errors="replace").strip()
                log.write(f"{t} {line}\n")
                parts = line.split()
                if not parts:
                    continue
                if parts[0] == "ping":
                    s.sendall(b"pong hid=1\n")
                elif parts[0] in ("touch", "touch2") and parts[1] == "down" and not period:
                    ci = (ci + 1) % len(COLORS)
                    slot = ring.free_slot()
                    ring.paint(slot, COLORS[ci])
                    ring.publish(slot)
                    log.write(f"{now_rt()} published seq {ring.seq} slot {slot} for touch at {t}\n")
                    last_pub = time.monotonic()
                elif parts[0] == "rotate" and len(parts) > 1:
                    rot = (rot + (1 if parts[1] == "left" else 3)) % 4
                    open(os.path.join(data, "orientation"), "w").write(ROT[rot] + "\n")
                elif parts[0] == "orientation" and len(parts) > 1 and parts[1] in ROT:
                    rot = ROT.index(parts[1])
                    open(os.path.join(data, "orientation"), "w").write(ROT[rot] + "\n")
        now = time.monotonic()
        if period and now >= next_anim:
            frame += 1
            slot = ring.free_slot()
            ring.paint(slot, COLORS[ci], bar=frame * 24)
            ring.publish(slot)
            next_anim += period
            if next_anim < now:
                next_anim = now + period
        elif not period and now - last_pub >= 1.0:
            if ring.want():
                ring.republish()
            last_pub = now


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""workload.py: a scripted, timed use of a booted native isim device (docs/native/LEAN.md "Measuring").

usage: workload.py DEVICE --out DIR [--steps home,swipes,today,spotlight,apps] [--apps BID,...] [--repeat 2]

Drives the device through its own input (DEVICE/data/simhid.sock: touches, the home button, keys) and openurl job
(tools/native/openurl.py launch), and times what it sees in the SimFramebuffer ring (DEVICE/simfb.ring), stamping
the ring's want_ns so simfb publishes every frame while it watches:
  input -> first frame   wall time from the touch down (or the request) to the publish of the first frame
                         that differs from the one before it (a 96 x 192 sample grid)
  settled               the last change before SETTLE seconds without one (default 1.5 s; at most 25 s)
  frames / fps          ring publishes during the step
  cpu                   CPU % of one core of the device's processes over the whole run (devprofile.py's discovery)
Steps: settle (--t0: boot start -> last change before 3 quiet s, home-settled.png); swipe1 (one page swipe
and back); home (button, settle, home.png); swipes (3 x Home page left and back); today (swipe right to Today View and
its widgets, today.png); spotlight (pull down, type "set", spotlight.png); apps (launch each of --apps, default
Settings, Safari, Maps, Photos, --repeat times: first frame and settled times, <app>-<n>.png, home in between);
warm-apps (each app launched in the background first, then brought to the front: warm-<app>.png); front-apps (the
bring-to-front half of warm-apps alone, for apps an `isim prewarm --apps` launched).
Writes DIR/workload.json and the PNGs (half size); prints a table. Read-only apart from the input it sends.
"""
import argparse, json, os, socket, struct, subprocess, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import devprofile as prof   # noqa: E402  (tools/native/lean/devprofile.py)

APPS = ["com.apple.Preferences", "com.apple.mobilesafari", "com.apple.Maps", "com.apple.mobileslideshow"]
MAGIC = 0x52424653


def wall_ns():
    return time.clock_gettime_ns(time.CLOCK_REALTIME)


class Ring:
    def __init__(self, path):
        import mmap
        fd = os.open(path, os.O_RDWR)
        try:
            self.m = mmap.mmap(fd, os.fstat(fd).st_size)
        finally:
            os.close(fd)
        magic, self.ver, self.nslots, self.slot_bytes, self.w, self.h, self.stride = struct.unpack_from("<7I", self.m, 0)
        if magic != MAGIC:
            raise SystemExit("%s: not a simfb ring" % path)

    def stamp(self):
        struct.pack_into("<Q", self.m, 48, wall_ns() + 3_000_000_000)

    def seq(self):
        return struct.unpack_from("<Q", self.m, 32)[0]

    def frame(self):
        """(seq, publish wall ns, signature) of the latest slot, or None while it is being rewritten."""
        for _ in range(10):
            seq, latest = struct.unpack_from("<QI", self.m, 32)
            so = 64 + 32 * latest
            sseq, tns, sw, sh, sstride, _ = struct.unpack_from("<QQ4I", self.m, so)
            if not sseq:
                return None
            sw, sh, sstride = sw or self.w, sh or self.h, sstride or self.stride
            off = 4096 + latest * self.slot_bytes
            sig = bytearray()
            for gy in range(192):
                row = off + (gy * sh // 192) * sstride
                for gx in range(96):
                    p = row + (gx * sw // 96) * 4
                    sig += self.m[p:p + 3]
            if struct.unpack_from("<Q", self.m, so)[0] == sseq:
                return sseq, tns, bytes(sig)
        return None

    def png(self, out):
        for _ in range(20):
            seq, latest = struct.unpack_from("<QI", self.m, 32)
            so = 64 + 32 * latest
            sseq, tns, sw, sh, sstride, _ = struct.unpack_from("<QQ4I", self.m, so)
            sw, sh, sstride = sw or self.w, sh or self.h, sstride or self.stride
            off = 4096 + latest * self.slot_bytes
            raw = bytearray()
            sw &= ~1
            for y in range(0, sh, 2):
                src = self.m[off + y * sstride: off + y * sstride + sw * 4]
                r = bytearray(len(src) // 2)
                r[0::4], r[1::4], r[2::4], r[3::4] = src[2::8], src[1::8], src[0::8], src[3::8]
                raw += b"\0" + r
            if struct.unpack_from("<Q", self.m, so)[0] == sseq:
                break
        w, h = sw // 2, (sh + 1) // 2
        def chunk(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
        with open(out, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                    + chunk(b"IDAT", zlib.compress(bytes(raw), 3)) + chunk(b"IEND", b""))
        return out


class Dev:
    def __init__(self, dev, out, settle):
        self.dev, self.out, self.settle = dev, out, settle
        self.ring = Ring(os.path.join(dev, "simfb.ring"))
        self.hid = socket.socket(socket.AF_UNIX)
        self.hid.connect(os.path.realpath(os.path.join(dev, "data/simhid.sock")))
        self.hid.settimeout(5)
        self.send("ping")
        self.ring.stamp()
        time.sleep(0.2)

    def send(self, *lines):
        self.hid.sendall(("\n".join(lines) + "\n").encode())

    def base(self):
        self.ring.stamp()
        f = None
        for _ in range(50):
            f = self.ring.frame()
            if f:
                break
            time.sleep(0.01)
        return f

    def watch(self, base, t_req_ns, timeout=25.0, settle=None):
        """Wait for the first frame after t_req_ns that differs from base, then for SETTLE s without a change."""
        settle = self.settle if settle is None else settle
        first = last = None
        seq0 = self.ring.seq()
        prev = base[2] if base else None
        end = time.monotonic() + timeout
        quiet_since = time.monotonic()
        changes = 0
        while time.monotonic() < end:
            self.ring.stamp()
            f = self.ring.frame()
            now = time.monotonic()
            if f and f[2] != prev:
                prev = f[2]
                changes += 1
                if first is None and f[1] >= t_req_ns:
                    first = f[1]
                last = f[1]
                quiet_since = now
            elif first is not None and now - quiet_since >= settle:
                break
            elif first is None and now - quiet_since >= max(settle, 8.0):
                break   # nothing happened at all
            time.sleep(0.004)
        frames = self.ring.seq() - seq0
        ms = lambda t: round((t - t_req_ns) / 1e6, 1) if t else None
        span = ((last - first) / 1e9) if first and last and last > first else 0
        return dict(first_ms=ms(first), settled_ms=ms(last), frames=frames, changes=changes,
                    fps=round(changes / span, 1) if span > 0.2 else None)

    def swipe(self, x0, y0, x1, y1, ms=250, edge=""):
        n = max(2, int(ms / 8.33))
        e = (" " + edge) if edge else ""
        t_down = wall_ns()
        self.send("touch down %.4f %.4f%s" % (x0, y0, e))
        t0 = time.monotonic()
        for i in range(1, n + 1):
            k = i / n
            while time.monotonic() < t0 + i * 0.00833:
                time.sleep(0.001)
            self.send("touch move %.4f %.4f%s" % (x0 + (x1 - x0) * k, y0 + (y1 - y0) * k, e))
        self.send("touch up %.4f %.4f%s" % (x1, y1, e))
        return t_down

    def home(self):
        b = self.base()
        t = wall_ns()
        self.send("button home down", "button home up")
        return self.watch(b, t, timeout=10)

    def shot(self, name):
        return self.ring.png(os.path.join(self.out, name + ".png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("device")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default="home,swipes,today,spotlight,apps")
    ap.add_argument("--apps", default=",".join(APPS))
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--settle", type=float, default=1.5)
    ap.add_argument("--t0", type=float, help="settle step: wall time (s) the boot started; reports home settled from it")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = os.path.realpath(a.device)
    work = os.environ.get("ISIM_WORK", os.path.expanduser("~/isim-native"))
    d = Dev(dev, a.out, a.settle)
    _, pids = prof.slice_pids(dev)
    pids = pids or prof.exe_pids(work)
    c0 = sum(prof.cpu_ticks(p)[0] for p in pids)
    T0 = time.monotonic()
    res = dict(device=dev, steps=[])

    def rec(step, r, **kw):
        r = dict(step=step, **kw, **r)
        res["steps"].append(r)
        print("%-24s first %7s ms  settled %7s ms  frames %4s  fps %5s" % (
            step, r.get("first_ms"), r.get("settled_ms"), r.get("frames"), r.get("fps")), flush=True)

    steps = a.steps.split(",")
    if "settle" in steps:
        # the boot's home screen settling: from the boot's start to the last change before 3 s without one
        t = int((a.t0 or time.time()) * 1e9)
        rec("home-settled", d.watch(None, t, timeout=180, settle=3.0))
        d.shot("home-settled")
    if "swipe1" in steps:
        b = d.base()
        t = d.swipe(0.85, 0.5, 0.15, 0.5)
        rec("swipe-left", d.watch(b, t))
        b = d.base()
        t = d.swipe(0.15, 0.5, 0.85, 0.5)
        rec("swipe-right", d.watch(b, t))
    if "home" in steps:
        rec("home", d.home())
        d.shot("home")
    if "swipes" in steps:
        for i in range(3):
            b = d.base()
            t = d.swipe(0.85, 0.5, 0.15, 0.5)
            rec("swipe-left-%d" % i, d.watch(b, t))
            b = d.base()
            t = d.swipe(0.15, 0.5, 0.85, 0.5)
            rec("swipe-right-%d" % i, d.watch(b, t))
        d.shot("home-after-swipes")
    if "today" in steps:
        b = d.base()
        t = d.swipe(0.15, 0.5, 0.9, 0.5)
        rec("today-view", d.watch(b, t, settle=2.5))
        d.shot("today")
        b = d.base()
        t = d.swipe(0.85, 0.5, 0.1, 0.5)
        rec("today-back", d.watch(b, t))
    if "spotlight" in steps:
        b = d.base()
        t = d.swipe(0.5, 0.3, 0.5, 0.6, ms=300)
        rec("spotlight-open", d.watch(b, t, settle=2.0))
        b = d.base()
        t = wall_ns()
        for u in (22, 8, 23):   # s e t (HID usages)
            d.send("key down %d" % u, "key up %d" % u)
            time.sleep(0.08)
        rec("spotlight-type", d.watch(b, t, settle=2.0))
        d.shot("spotlight")
        rec("spotlight-home", d.home())
        rec("home-again", d.home())
    if "apps" in steps:
        data = os.path.join(dev, "data")
        for n in range(a.repeat):
            for bid in [x for x in a.apps.split(",") if x]:
                b = d.base()
                t = wall_ns()
                p = subprocess.Popen([sys.executable, os.path.join(NATIVE, "openurl.py"), data, "launch", bid],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                r = d.watch(b, t, timeout=30, settle=2.0)
                try:
                    o, _ = p.communicate(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
                    o, _ = p.communicate()
                r["answer"] = (o or "").strip()[-200:]
                r["rc"] = p.returncode
                name = bid.rsplit(".", 1)[-1]
                rec("launch-%s-%d" % (name, n + 1), r, bid=bid)
                d.shot("%s-%d" % (name, n + 1))
                rec("home-from-%s-%d" % (name, n + 1), d.home())
    data = os.path.join(dev, "data")
    ou = os.path.join(NATIVE, "openurl.py")
    if "warm-apps" in steps:
        # pre-launched apps: each launched in the background (suspended) first, then brought to the front
        for bid in [x for x in a.apps.split(",") if x]:
            name = bid.rsplit(".", 1)[-1]
            t = time.monotonic()
            r = subprocess.run([sys.executable, ou, data, "launch", bid, "--keep", "--suspended"], capture_output=True,
                               text=True, timeout=130)
            res["steps"].append(dict(step="prelaunch-%s" % name, answer_ms=round((time.monotonic() - t) * 1000),
                                     rc=r.returncode, answer=(r.stdout + r.stderr).strip()[-200:]))
            print("prelaunch-%-14s answered in %d ms (rc %d)" % (name, res["steps"][-1]["answer_ms"], r.returncode))
        time.sleep(5)
    if "warm-apps" in steps or "front-apps" in steps:
        # bring each (pre-launched: warm-apps above, or isim prewarm --apps) app to the front
        for bid in [x for x in a.apps.split(",") if x]:
            name = bid.rsplit(".", 1)[-1]
            b = d.base()
            t = wall_ns()
            p = subprocess.Popen([sys.executable, ou, data, "launch", bid, "--keep"], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
            r = d.watch(b, t, timeout=30, settle=2.0)
            try:
                o, _ = p.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                o, _ = p.communicate()
            r["answer"], r["rc"] = (o or "").strip()[-200:], p.returncode
            rec("warm-launch-%s" % name, r, bid=bid)
            d.shot("warm-%s" % name)
            rec("home-from-warm-%s" % name, d.home())
    wall = time.monotonic() - T0
    _, pids2 = prof.slice_pids(dev)
    pids2 = pids2 or prof.exe_pids(work)
    c1 = sum(prof.cpu_ticks(p)[0] for p in pids2)
    res.update(wall_s=round(wall, 1), cpu_pct=round((c1 - c0) / prof.HZ / wall * 100, 1))
    with open(os.path.join(a.out, "workload.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("workload %.0f s, device cpu %.1f%% of one core (approx: processes that exited are not counted)"
          % (wall, res["cpu_pct"]))


if __name__ == "__main__":
    main()

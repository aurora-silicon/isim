#!/usr/bin/env python3
"""simfb2png: read the latest frame of an x86Sim/isim SimFramebuffer ring and write a PNG (stdlib only).

The ring is written by SimFramebuffer.framework (host/simfb) inside backboardd; layout in
docs/protocols/SIMFB.md. Use it on the Linux host (aarch64 or x86_64) when the x86sim launcher binary
(`x86sim ctl fb2png` / `x86sim screenshot`) is not available.

  simfb2png.py [RING] [OUT.png] [--wait SECONDS] [--info]

RING defaults to $SIMFB_RING_LINUX, else /dev/shm/x86sim-a64-simfb.ring. The legacy framebuffer.bgra file
({u32 w, h, stride, seq} + BGRA rows) is also accepted. The reader bumps the header's want_ns so simfb
keeps publishing every frame for 3 s (as the launcher's reader does).
"""
import mmap, os, struct, sys, time, zlib

MAGIC = 0x52424653  # 'SFBR' little-endian
HDR = 4096


def png_bytes(w, h, rows_rgba):
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + r for r in rows_rgba)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def bgra_rows(buf, off, w, h, stride):
    rows = []
    for y in range(h):
        r = bytearray(buf[off + y * stride: off + y * stride + w * 4])
        r[0::4], r[2::4] = r[2::4], r[0::4]  # BGRA -> RGBA
        rows.append(bytes(r))
    return rows


def read_ring(path, wait_s, info):
    fd = os.open(path, os.O_RDWR)
    try:
        size = os.fstat(fd).st_size
        m = mmap.mmap(fd, size)
    finally:
        os.close(fd)
    magic, ver, nslots, slot_bytes, w, h, stride = struct.unpack_from("<7I", m, 0)
    if magic != MAGIC:
        raise SystemExit(f"{path}: not a simfb ring (magic {magic:#x})")
    now = time.clock_gettime_ns(time.CLOCK_REALTIME)
    struct.pack_into("<Q", m, 48, now + 400_000_000)  # want_ns: wake lazy_tick (25 ms) without forcing 3 s of ring copies
    deadline = time.time() + wait_s
    while True:
        seq, latest = struct.unpack_from("<QI", m, 32)
        if seq or time.time() >= deadline:
            break
        time.sleep(0.05)
    if not seq:
        raise SystemExit(f"{path}: no frame published yet (version {ver}, {w}x{h})")
    held, = struct.unpack_from("<Q", m, 56)
    if held:  # simfb holds a newer present for a reader: give it a moment to publish
        t0 = time.time()
        while time.time() - t0 < 0.25 and struct.unpack_from("<Q", m, 32)[0] == seq:
            time.sleep(0.01)
        seq, latest = struct.unpack_from("<QI", m, 32)
    for _ in range(20):
        so = 64 + 32 * latest
        sseq, tns, sw, sh, sstride, age = struct.unpack_from("<QQ4I", m, so)
        off = HDR + latest * slot_bytes
        rows = bgra_rows(m, off, sw or w, sh or h, sstride or stride)
        if struct.unpack_from("<Q", m, so)[0] == sseq and sseq:
            if info:
                st = struct.unpack_from("<10Q", m, 192)
                print(f"ring v{ver} {sw}x{sh} stride {sstride} slots {nslots} seq {seq} slot {latest} "
                      f"age {(now - tns) / 1e6:.0f} ms; submits {st[0]} copied {st[3]} watchdog {st[2]} pid {st[9]}",
                      file=sys.stderr)
            return sw or w, sh or h, rows
        seq, latest = struct.unpack_from("<QI", m, 32)
    raise SystemExit(f"{path}: the frame kept changing while read")


def read_legacy(path):
    d = open(path, "rb").read()
    w, h, stride, seq = struct.unpack_from("<4I", d, 0)
    return w, h, bgra_rows(d, 16, w, h, stride)


def main():
    a = [x for x in sys.argv[1:]]
    wait_s, info = 0.0, False
    if "--wait" in a:
        i = a.index("--wait"); wait_s = float(a[i + 1]); del a[i:i + 2]
    if "--info" in a:
        a.remove("--info"); info = True
    ring = a[0] if a else os.environ.get("SIMFB_RING_LINUX", "/dev/shm/x86sim-a64-simfb.ring")
    out = a[1] if len(a) > 1 else "screenshot.png"
    with open(ring, "rb") as f:
        head = f.read(4)
    if len(head) == 4 and struct.unpack("<I", head)[0] == MAGIC:
        w, h, rows = read_ring(ring, wait_s, info)
    else:
        w, h, rows = read_legacy(ring)
    with open(out + ".tmp", "wb") as f:
        f.write(png_bytes(w, h, rows))
    os.replace(out + ".tmp", out)
    print(f"{out}: {w}x{h}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""panelhz.py [--min HZ] [--max HZ]: the refresh rate of the host's panel, for a native device's ISIM_HZ.

Prints the highest current refresh rate among the outputs of the session's Wayland compositor (wl_output's current
mode), else of its X server (xrandr --current), rounded to whole Hz and clamped to [--min, --max] (default 60 and
120, an iPhone's ProMotion range). Prints nothing and exits 1 when no display is set in the environment
(WAYLAND_DISPLAY / DISPLAY: a headless session) or the rate is unknown, so a caller keeps its default. Only the
Wayland wire protocol over the compositor's socket, no toolkit.
"""
import argparse
import os
import re
import select
import socket
import struct
import subprocess
import sys
import time


def wayland_rates(timeout=2.0):
    name = os.environ.get("WAYLAND_DISPLAY")
    if not name:
        return []
    path = name if name.startswith("/") else os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid()), name)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(path)
    buf = bytearray()
    deadline = time.monotonic() + timeout

    def send(obj, op, payload=b""):
        s.sendall(struct.pack("<II", obj, (8 + len(payload)) << 16 | op) + payload)

    def string(t):
        b = t.encode() + b"\0"
        return struct.pack("<I", len(b)) + b + b"\0" * (-len(b) % 4)

    def events(until_callback):
        # (object, opcode, payload) until the wl_callback `until_callback` is done
        while True:
            while len(buf) >= 8:
                obj, so = struct.unpack_from("<II", buf)
                size, op = so >> 16, so & 0xffff
                if size < 8 or len(buf) < size:
                    break
                payload = bytes(buf[8:size])
                del buf[:size]
                if obj == 1 and op == 0:   # wl_display.error
                    raise OSError("wayland error %r" % (struct.unpack_from("<II", payload),))
                if obj == until_callback and op == 0:
                    return
                yield obj, op, payload
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([s], [], [], left)[0]:
                raise TimeoutError("no answer from the compositor")
            data = s.recv(65536)
            if not data:
                raise OSError("compositor closed the connection")
            buf.extend(data)

    send(1, 1, struct.pack("<I", 2))   # wl_display.get_registry -> 2
    send(1, 0, struct.pack("<I", 3))   # wl_display.sync -> 3
    outputs = []
    for obj, op, p in events(3):
        if obj == 2 and op == 0:   # wl_registry.global(name, interface, version)
            gname, n = struct.unpack_from("<II", p)
            iface = p[8:8 + n - 1].decode(errors="replace")
            version = struct.unpack_from("<I", p, 8 + n + (-n % 4))[0]
            if iface == "wl_output":
                outputs.append((gname, min(version, 2)))
    oid = 4
    ids = []
    for gname, version in outputs:   # wl_registry.bind(name, interface, version, new_id)
        send(2, 0, struct.pack("<I", gname) + string("wl_output") + struct.pack("<II", version, oid))
        ids.append(oid)
        oid += 1
    send(1, 0, struct.pack("<I", oid))
    rates = []
    for obj, op, p in events(oid):
        if obj in ids and op == 1:   # wl_output.mode(flags, width, height, refresh mHz)
            flags, _w, _h, refresh = struct.unpack_from("<IiiI", p)
            if flags & 1 and refresh > 0:   # WL_OUTPUT_MODE_CURRENT
                rates.append(refresh / 1000.0)
    s.close()
    return rates


def x11_rates():
    if not os.environ.get("DISPLAY"):
        return []
    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [float(m) for m in re.findall(r"\s([0-9]+(?:\.[0-9]+)?)\*", out)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--min", type=float, default=60)
    ap.add_argument("--max", type=float, default=120)
    a = ap.parse_args()
    rates = []
    try:
        rates = wayland_rates()
    except (OSError, TimeoutError, struct.error) as e:
        print("panelhz: %s" % e, file=sys.stderr)
    rates = rates or x11_rates()
    if not rates:
        return 1
    print(int(round(min(max(max(rates), a.min), a.max))))
    return 0


if __name__ == "__main__":
    sys.exit(main())

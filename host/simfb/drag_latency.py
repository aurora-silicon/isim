#!/usr/bin/env python3
"""Run on a native iPhone simulator at Home. Alternates slow and brisk out-and-back drags.

The first moves cover 1% and 6% of screen width (4 and 24 pt on iPhone 17 Pro).
Both reach 20% after 20 steps, then return. Compare time to the next SwapSubmit
to see how much gesture recognition contributes. Ping follows the first move on
the same stream, bounding indigohid command processing, including a filtered move.
It cannot tell when UIKit consumed that move. Frame age includes GPU completion
and simfb pacing. The next submitted frame may be unrelated to the gesture.
This does not measure display presentation or changed pixels.
"""
import argparse
import csv
import select
import socket
import struct
import sys
import time
from pathlib import Path

# dmabuf_msg in simfb.c. Plain recv discards the SURFACE descriptor on Linux.
MSG = struct.Struct("<IIQQ8I")


def drag(hid, fb, messages, initial):
    reply, frames = bytearray(), []
    ack = None

    def collect(until):
        nonlocal ack
        while (left := until - time.monotonic()) > 0:
            ready, _, _ = select.select([hid, fb], [], [], left)
            for sock in ready:
                data = sock.recv(4096)
                if not data:
                    raise SystemExit("Simulator disconnected")
                if sock is hid:
                    reply.extend(data)
                    if reply.endswith(b"\n"):
                        ack = time.time_ns()
                        if reply != b"pong hid=1\n":
                            raise SystemExit("SimulatorHID is not ready")
                else:
                    messages.extend(data)
                    while len(messages) >= MSG.size:
                        op, _, seq, publish, _, _, _, age, *_ = MSG.unpack_from(messages)
                        del messages[:MSG.size]
                        if op == 2:
                            frames.append((seq, publish, age * 1000))

    start = time.monotonic()
    hid.sendall(b"touch down 0.82 0.485\n")
    try:
        for i in range(1, 40):
            collect(start + i / 120)
            dx = initial + (.2 - initial) * (i - 1) / 19 if i <= 20 else .01 * (40 - i)
            line = f"touch move {.82 - dx:.5f} 0.485\n".encode()
            if i == 1:
                line += b"ping\n"
                move = time.time_ns()
            hid.sendall(line)
        collect(start + 40 / 120)
    finally:
        hid.sendall(b"touch up 0.82 0.485\n")
    collect(time.monotonic() + 1.68)
    if ack is None:
        raise SystemExit("Missing simhid ping reply")
    for seq, publish, age in frames:
        submit = publish - age
        if age and submit >= move:
            return [move, seq, *(round(t / 1e6, 3) for t in (ack - move, submit - move, age, publish - move))]
    return [move, "", round((ack - move) / 1e6, 3), "", "", ""]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", type=Path)
    parser.add_argument("-n", type=int, default=6, help="number of pairs")
    args = parser.parse_args()
    write = csv.writer(sys.stdout, lineterminator="\n").writerow
    with socket.socket(socket.AF_UNIX) as hid, socket.socket(socket.AF_UNIX) as fb:
        hid.connect(str((args.device / "data/simhid.sock").resolve()))
        fb.connect(str(args.device / "simfb.dmabuf.sock"))
        hid.settimeout(1)
        hid.sendall(b"ping\n")
        with hid.makefile("rb") as responses:
            if responses.readline(32) != b"pong hid=1\n":
                raise SystemExit("SimulatorHID is not ready")
        messages = bytearray()  # partial frames may span two sampling windows
        write(["pair", "first_move_pct", "move_wall_ns", "seq", "hid_rtt_ms",
               "move_to_submit_ms", "submit_to_publish_ms", "move_to_publish_ms"])
        for pair in range(1, args.n + 1):
            for pct in (1, 6):
                write([pair, pct, *drag(hid, fb, messages, pct / 100)])
                sys.stdout.flush()


if __name__ == "__main__":
    main()

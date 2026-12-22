#!/usr/bin/env python3
"""Run on a native iPhone simulator at Home. Alternates slow and brisk out-and-back drags.

The first moves cover 1% and 6% of screen width (4 and 24 pt on iPhone 17 Pro).
Both reach 20% after 20 steps, then return. Ping follows the first move on
the same stream, bounding indigohid command processing, including a filtered move.
It cannot tell when UIKit consumed that move. Frame age includes GPU completion
and simfb pacing. The next DMA-BUF submission may be unrelated to the gesture.

During the drag, compare eight interior rows, starting just before the first move.
Report the first observed change at ring publication, excluding older submissions
when age is known. A blank ring age means the submission time is unknown.
Sampling can miss changes or pick up unrelated animations.
Ring and DMA-BUF sequences are independent. For actual presentation feedback run
isim-view DEVICE --shm --trace-present 2>view.log and pass --present-log view.log
here. Only exact sequence matches in CLOCK_MONOTONIC count. A missing or dropped
frame gives a blank. The measurement starts at the injected move, after the
physical input device, and ends at compositor presentation.
Use --no-pixels for a zero-copy control. Requesting ring frames can add CPU copies.
"""
import argparse
import csv
import os
import select
import socket
import struct
import sys
import time
from contextlib import ExitStack
from pathlib import Path

# dmabuf_msg in simfb.c. Plain recv discards the SURFACE descriptor on Linux.
MSG = struct.Struct("<IIQQ8I")


def request_ring(fd):
    # See docs/protocols/SIMFB.md. Ask for copies only during the drag. Don't
    # shorten an existing viewer's request. Let any held frame drain before down.
    header = os.pread(fd, 64, 0)
    if len(header) != 64:
        return False
    magic, version, slots, size = struct.unpack_from("<4sIII", header)
    if (magic != b"SFBR" or version not in (2, 3) or not 1 <= slots <= 4
            or not size or 4096 + slots * size > os.fstat(fd).st_size):
        return False
    if version == 3:
        until = time.time_ns() + 700_000_000
        if struct.unpack_from("<Q", header, 48)[0] < until:
            os.pwrite(fd, struct.pack("<Q", until), 48)
        deadline = time.monotonic() + .25
        while os.pread(fd, 8, 56) != bytes(8):
            if time.monotonic() >= deadline:
                return False
            time.sleep(.005)
    return True


def sample(fd, after=0):
    # Separate reads so a rewritten or trimmed slot can't pass the final check.
    header = os.pread(fd, 192, 0)
    if len(header) != 192:
        return None
    slots, size, seq, index = struct.unpack_from("<II16xQI", header, 8)
    if seq <= after or index >= min(slots, 4):
        return None
    rec = 64 + 32 * index
    stamp, publish, w, h, stride, age = struct.unpack_from("<QQIIII", header, rec)
    if stamp != seq or not (0 < w <= 16384 and h and w * 4 <= stride and stride * h <= size):
        return None
    base = 4096 + index * size
    rows = tuple(os.pread(fd, w * 4, base + (k * h // 10) * stride) for k in range(1, 9))
    if any(len(row) != w * 4 for row in rows) or os.pread(fd, 32, rec) != header[rec:rec + 32]:
        return None
    return seq, publish, age * 1000, (w, h, rows)


def drag(hid, fb, messages, initial, first_delay, ring):
    reply, frames = bytearray(), []
    ack = baseline = changed = None
    readers = [hid, fb] if fb else [hid]

    def collect(until):
        nonlocal ack
        while (left := until - time.monotonic()) > 0:
            ready, _, _ = select.select(readers, [], [], left)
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

    if ring is not None and not request_ring(ring):
        ring = None
        print("Ring unavailable or still held, skipping pixel samples", file=sys.stderr)
    start = time.monotonic()
    hid.sendall(b"touch down 0.82 0.485\n")
    try:
        for i in range(1, 41):
            collect(start + (first_delay if i == 1 else i / 120))
            if baseline and not changed:
                frame = sample(ring, baseline[0])
                if frame:
                    seq, publish, age, pixels = frame
                    if pixels[:2] == baseline[3][:2] and publish - age >= move and pixels != baseline[3]:
                        changed = [seq, round((publish - move) / 1e6, 3), round(age / 1e6, 3) if age else ""]
                    baseline = frame
            if i == 40:
                break
            dx = initial + (.2 - initial) * (i - 1) / 19 if i <= 20 else .01 * (40 - i)
            line = f"touch move {.82 - dx:.5f} 0.485\n".encode()
            if i == 1:
                if ring is not None:
                    baseline = sample(ring)
                line += b"ping\n"
                move_mono = time.monotonic_ns()
                move = time.time_ns()
            hid.sendall(line)
    finally:
        hid.sendall(b"touch up 0.82 0.485\n")
    collect(time.monotonic() + 1.68)
    if ack is None:
        raise SystemExit("Missing simhid ping reply")
    result = [move, "", round((ack - move) / 1e6, 3), "", "", ""]
    for seq, publish, age in frames:
        submit = publish - age
        if age and submit >= move:
            result[1] = seq
            result[3:] = [round(t / 1e6, 3) for t in (submit - move, age, publish - move)]
            break
    return [*result, move_mono, round((move_mono / 1e9 - start) * 1000, 3), *(changed or [""] * 3)]


def presentation(log, row):
    # Drain only new lines from the viewer. A later presentation of another
    # sequence cannot tell us whether the sampled frame was ever displayed.
    move, seq = row[6], row[8]
    result = ["", ""]
    if log:
        for line in log:
            fields = line.split()
            if len(fields) != 7 or fields[:3] != ["isim-view:", "presented", "shm"]:
                continue
            if fields[3] != str(seq) or int(fields[4]) != time.CLOCK_MONOTONIC:
                continue
            commit, shown = map(int, fields[5:])
            if move <= commit <= shown:
                result = [round((commit - move) / 1e6, 3), round((shown - move) / 1e6, 3)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", type=Path)
    parser.add_argument("-n", type=int, default=6, help="number of pairs")
    parser.add_argument("--first-delay-ms", type=float, default=1000 / 120,
                        help="first move after down (default 8.33 ms, try 2). Second stays at 16.67 ms")
    parser.add_argument("--no-pixels", action="store_true", help="do not request or sample ring frames")
    parser.add_argument("--present-log", type=Path, help="stderr file from the running viewer with --shm --trace-present")
    args = parser.parse_args()
    if args.no_pixels and args.present_log:
        parser.error("matching a presentation requires sampled ring frames")
    if not 0 <= args.first_delay_ms < 2000 / 120:
        parser.error("first move must be at or after down and before the second move")
    write = csv.writer(sys.stdout, lineterminator="\n").writerow
    with ExitStack() as stack:
        log = stack.enter_context(args.present_log.open(errors="replace")) if args.present_log else None
        if log:
            log.seek(0, os.SEEK_END)
        hid = stack.enter_context(socket.socket(socket.AF_UNIX))
        hid.connect(str((args.device / "data/simhid.sock").resolve()))
        ring = fb = None
        if not args.no_pixels and (args.device / "simfb.ring").exists():
            try:
                ring = stack.enter_context((args.device / "simfb.ring").open("r+b")).fileno()
            except OSError as exc:
                print(f"Skipping pixel samples: {exc}", file=sys.stderr)
        if (args.device / "simfb.dmabuf.sock").exists() or ring is None:
            fb = stack.enter_context(socket.socket(socket.AF_UNIX))
            fb.connect(str(args.device / "simfb.dmabuf.sock"))
        hid.settimeout(1)
        hid.sendall(b"ping\n")
        with hid.makefile("rb") as responses:
            if responses.readline(32) != b"pong hid=1\n":
                raise SystemExit("SimulatorHID is not ready")
        messages = bytearray()  # partial frames may span two sampling windows
        write(["pair", "first_move_pct", "move_wall_ns", "seq", "hid_rtt_ms",
               "move_to_submit_ms", "submit_to_publish_ms", "move_to_publish_ms",
               "move_mono_ns", "first_delay_ms", "ring_seq", "move_to_changed_publish_ms", "ring_age_ms",
               "move_to_changed_commit_ms", "move_to_changed_present_ms"])
        for pair in range(1, args.n + 1):
            for pct in (1, 6):
                row = drag(hid, fb, messages, pct / 100, args.first_delay_ms / 1000, ring)
                write([pair, pct, *row, *presentation(log, row)])
                sys.stdout.flush()


if __name__ == "__main__":
    main()

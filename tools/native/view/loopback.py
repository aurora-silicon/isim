#!/usr/bin/env python3
"""Run the viewer against generated input and a private shared-memory display.

No desktop, simulator, GPU or presentation feedback. Each contact produces a
new ring frame. Time the round trip to wl_surface.commit, never to scanout.
"""
import argparse
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from fakesim import COLORS, HDR, Ring

W, H = 1206, 2622
GLOBALS = {'wl_compositor': 4, 'wl_subcompositor': 1, 'wl_shm': 1,
           'xdg_wm_base': 1, 'wp_viewporter': 1, 'wl_seat': 5}
now = time.monotonic_ns


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def words(*values):
    return struct.pack(f'={len(values)}I', *values)


class Display:
    """The subset of Wayland needed by --shm --no-bezel. No physical objects."""

    def __init__(self, sock):
        self.sock = sock
        self.objects = {1: 'wl_display'}
        self.offsets = {}
        self.surface = self.touch = self.callback = self.attached = None
        self.buf = b''

    def send(self, obj, opcode, body=b''):
        self.sock.sendall(words(obj, (len(body) + 8) << 16 | opcode) + body)

    def done(self, obj):
        self.send(obj, 0, words(now() // 1_000_000 & 0xffffffff))
        self.send(1, 1, words(obj))

    def next_request(self):
        while True:
            if len(self.buf) >= 8:
                obj, header = struct.unpack_from('=II', self.buf)
                length = header >> 16
                require(length >= 8 and not length % 4, 'bad request length')
                if len(self.buf) >= length:
                    body, self.buf = self.buf[8:length], self.buf[length:]
                    return obj, header & 0xffff, struct.unpack(f'={len(body)//4}I', body)
            # recv discards ancillary descriptors, including the shm pool fds.
            chunk = self.sock.recv(65536)
            require(chunk, 'viewer disconnected')
            self.buf += chunk

    def frame(self, expected_offset):
        """Accept a new buffer at the expected slot and complete its frame callback."""
        deadline = now() + 2_000_000_000
        while now() < deadline:
            obj, op, args = self.next_request()
            kind = self.objects.get(obj)
            if kind == 'wl_display' and op == 1:
                self.objects[args[0]] = 'wl_registry'
                for i, (name, version) in enumerate(GLOBALS.items(), 1):
                    data = name.encode() + b'\0'
                    self.send(args[0], 0, words(i, len(data)) + data + bytes(-len(data) % 4) + words(version))
            elif kind == 'wl_display' and op == 0:
                self.done(args[0])
            elif kind == 'wl_registry' and op == 0:
                iface = list(GLOBALS)[args[0] - 1]
                self.objects[args[-1]] = iface
                if iface == 'wl_seat':
                    self.send(args[-1], 0, words(4))  # touch only
            elif kind == 'wl_seat' and op == 2:
                self.touch = args[0]
            elif kind == 'wl_shm' and op == 0:
                self.objects[args[0]] = 'wl_shm_pool'
            elif kind == 'wl_shm_pool' and op == 0:
                self.offsets[args[0]] = args[1]
            elif kind == 'xdg_wm_base' and op == 2:
                self.objects[args[0]] = 'xdg_surface'
            elif kind == 'xdg_surface' and op == 1:
                self.send(args[0], 0, words(W, H, 0))
                self.send(obj, 0, words(1))
            elif kind == 'wl_subcompositor' and op == 1:
                self.surface = args[1]
            elif obj == self.surface and op == 1:
                self.attached = args[0]
            elif obj == self.surface and op == 3:
                self.callback = args[0]
            elif obj == self.surface and op == 6 and self.callback:
                received = now()
                require(self.offsets[self.attached] == expected_offset, 'wrong ring slot')
                self.send(self.attached, 0)  # wl_buffer.release
                self.done(self.callback)
                self.callback = self.attached = None
                return received
        raise TimeoutError('no frame commit')

    def event(self, i, last):
        t = now() // 1_000_000 & 0xffffffff
        x = 64 + i % 128
        if i == 0:
            self.send(self.touch, 0, words(2, t, self.surface, 1, x * W, H * 128))
        elif i == last:
            self.send(self.touch, 1, words(3, t, 1))
        else:
            self.send(self.touch, 2, words(t, 1, x * W, H * 128))
        self.send(self.touch, 3)


def exercise(display, listener, ring, count):
    display.frame(HDR)
    require(display.touch is not None, 'touch capability missing')
    start = now()
    timings = []
    for i in range(count):
        target = start + i * 1_000_000_000 // 120
        time.sleep(max(0, target - now()) / 1e9)
        sent = now()
        display.event(i, count - 1)
        if not i:
            hid, _ = listener.accept()
            hid.settimeout(2)
            lines = hid.makefile('rb')
        line = lines.readline(128)
        received = now()
        phase = 'down' if i == 0 else 'up' if i == count - 1 else 'move'
        x = (64 + min(i, count - 2) % 128) / 256
        require(line == f'touch {phase} {x:.5f} 0.50000\n'.encode(), f'incorrect input at event {i}')
        slot = ring.free_slot()
        ring.paint(slot, COLORS[(i + 1) % 2])
        ring.publish(slot)
        committed = display.frame(HDR + slot * ring.slot_bytes)
        timings.append((received - sent, committed - sent, committed - target))
    # Leave simhid unread while sending more events than the socket can normally
    # hold. A write that blocks the event loop prevents the following frame.
    burst = 600
    for i in range(burst):
        display.event(i, burst - 1)
    slot = ring.free_slot()
    ring.paint(slot, COLORS[2])
    ring.publish(slot)
    display.frame(HDR + slot * ring.slot_bytes)
    for i in range(burst):
        phase = 'down' if not i else 'up' if i == burst - 1 else 'move'
        x = (64 + min(i, burst - 2) % 128) / 256
        require(lines.readline(128) == f'touch {phase} {x:.5f} 0.50000\n'.encode(), f'burst at {i}')
    print(f'Frame committed with input reader paused, {burst} ordered events recovered')
    lines.close()
    hid.close()
    print(f'Synthetic touch and shm commits {count}/{count}, {W}x{H}, desktop and GPU unused')
    for name, values in zip(('touch to HID', 'touch to commit', 'scheduled to commit'), zip(*timings)):
        values = sorted(values)
        print(f'{name} p50 {values[count//2]/1e6:.3f} ms p95 {values[(95*count-1)//100]/1e6:.3f} ms '
              f'max {values[-1]/1e6:.3f} ms over 1/120 s {sum(v*120 > 1e9 for v in values)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('viewer', type=Path)
    parser.add_argument('--frames', type=int, default=600)
    args = parser.parse_args()
    require(3 <= args.frames <= 7200, 'expected 3 to 7200 events')
    with tempfile.TemporaryDirectory(prefix='view-') as tmp:
        root = Path(tmp)
        (root / 'data').mkdir()
        (root / 'sim.env').write_text(f'SIMULATOR_MAINSCREEN_WIDTH={W}\nSIMULATOR_MAINSCREEN_HEIGHT={H}\n')
        ring = Ring(str(root / 'simfb.ring'), W, H)
        ring.paint(0, COLORS[0])
        ring.publish(0)
        server, client = socket.socketpair()
        with server, client, socket.socket(socket.AF_UNIX) as listener:
            server.settimeout(2)
            listener.bind(str(root / 'data/simhid.sock'))
            listener.listen(2)
            listener.settimeout(2)
            fd = client.fileno()
            proc = subprocess.Popen([args.viewer.resolve(), root, '--no-bezel', '--shm', '--size', 'pixels',
                                     '--exit-after', str(10 + args.frames / 120)],
                                    env={'WAYLAND_SOCKET': str(fd), 'HOME': tmp, 'XDG_RUNTIME_DIR': tmp},
                                    stdin=subprocess.DEVNULL, pass_fds=(fd,))
            client.close()
            try:
                exercise(Display(server), listener, ring, args.frames)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                ring.mm.close()
            require(proc.returncode == 0, 'viewer exit')


if __name__ == '__main__':
    main()

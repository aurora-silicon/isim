import os
import socket
import struct
import tempfile
import threading
import time
import unittest

import latprobe

MSG = struct.Struct("<IIQQIIIIIIII")
W, H = 64, 32


def surface(color):
    fd = os.memfd_create("latprobe-test")
    os.ftruncate(fd, W * H * 4)
    paint(fd, color)
    return fd


def paint(fd, color):
    os.pwrite(fd, struct.pack("<I", color) * (W * H), 0)


def frame(sid, seq):
    return MSG.pack(2, sid, seq, 0, W, H, W * 4, 0, 0, 0, 0, 0)


class DmabufEarlyWrites(unittest.TestCase):
    release = False

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        path = os.path.join(self.dir.name, "simfb.dmabuf.sock")
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(path)
        listener.listen(1)
        self.fds = [surface(0xFF000000 | k) for k in (1, 2, 3)]
        conn = []

        def simfb():
            c, _ = listener.accept()
            for sid, fd in enumerate(self.fds, 1):
                socket.send_fds(c, [MSG.pack(1, sid, 0, W * H * 4, W, H, W * 4, 0, 0, 0, 0, 0)], [fd])
            c.sendall(frame(1, 1))
            conn.append(c)

        t = threading.Thread(target=simfb)
        t.start()
        self.frames = latprobe.DmabufFrames(path, 0, self.release)
        t.join()
        listener.close()
        self.simfb = conn[0]

    def tearDown(self):
        self.frames.close()
        self.simfb.close()
        for fd in self.fds:
            os.close(fd)
        self.dir.cleanup()

    def next_frame(self):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            fr = self.frames.poll(0.05)
            if fr:
                return fr
        self.fail("no frame")

    def test_rotating_surfaces_are_not_early(self):
        for seq, sid in ((2, 2), (3, 3)):
            paint(self.fds[sid - 1], 0xFF00FF00 | seq)
            self.simfb.sendall(frame(sid, seq))
            fr = self.next_frame()
            self.assertEqual((fr["seq"], fr["early"]), (seq, 0))
        # surface 1 was two frames old: drawing into it again is not early
        paint(self.fds[0], 0xFF0000FF)
        self.simfb.sendall(frame(1, 4))
        self.assertEqual(self.next_frame()["early"], 0)

    def test_drawing_into_the_newest_surface_is_early(self):
        self.simfb.sendall(frame(2, 2))
        self.assertEqual(self.next_frame()["early"], 0)
        # frame 3 is drawn into surface 2 while frame 2 (surface 2) is still the newest
        paint(self.fds[1], 0xFFABCDEF)
        self.simfb.sendall(frame(3, 3))
        fr = self.next_frame()
        self.assertEqual((fr["seq"], fr["early"]), (3, 1))

    def test_early_frames_skipped_in_one_read_still_count(self):
        paint(self.fds[1], 0xFF123456)
        self.simfb.sendall(frame(2, 2))
        time.sleep(0.05)
        self.assertEqual(self.next_frame()["early"], 0)
        paint(self.fds[1], 0xFF654321)  # surface 2 redrawn while newest ...
        self.simfb.sendall(frame(3, 3) + frame(1, 4))  # ... and two frames read at once
        time.sleep(0.05)
        fr = self.next_frame()
        self.assertEqual((fr["seq"], fr["skipped"], fr["early"]), (4, 1, 1))


class DmabufReleases(DmabufEarlyWrites):
    release = True

    def read(self, n):
        self.simfb.settimeout(2)
        got = b""
        while len(got) < n * MSG.size:
            got += self.simfb.recv(n * MSG.size - len(got))
        return [MSG.unpack(got[k:k + MSG.size])[:3] for k in range(0, len(got), MSG.size)]

    def test_lost_release_invalidates_run(self):
        from unittest.mock import Mock
        for result in (3, BlockingIOError()):
            with self.subTest(result=result):
                client = latprobe.DmabufFrames.__new__(latprobe.DmabufFrames)
                client.s = Mock()
                client.s.send.side_effect = [result]
                with self.assertRaisesRegex(SystemExit, "invalid run"):
                    client._send(4, 2, 17)
                client.s.close.assert_called_once()

    def test_hello_then_each_frame_released_when_a_newer_one_comes(self):
        self.assertEqual(self.read(1), [(3, 0, 1)])
        self.simfb.sendall(frame(2, 2) + frame(3, 3))
        self.next_frame()
        self.assertEqual(self.read(2), [(4, 1, 1), (4, 2, 2)])


if __name__ == "__main__":
    unittest.main()

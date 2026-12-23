"""A TestCase with an mtlvk of its own and a connection to it. $MTLVK, or the tree's debug build. It renders on the CPU unless
the caller names a device (MTLVK_DEVICE_ID, MTLVK_DEVICE) or a native driver (ISIM_AGX_ICD)."""
import os
from pathlib import Path
import socket
from struct import pack, unpack
import subprocess
import sys
import tempfile
import time
import unittest

NATIVE = Path(__file__).resolve().parent
SUITE = NATIVE / "suite"
if str(SUITE) not in sys.path:
    sys.path.append(str(SUITE))

import wire  # noqa: E402

MTLVK = Path(os.environ.get("MTLVK") or NATIVE.parents[2] / "linux/mtlvk/target/debug/mtlvk")
REPLY = 0x80000000
NO_REPLY = (wire.QUEUE_NEW, wire.BUF_WRITE, wire.TEX_REPLACE, wire.EVENT_NEW, wire.OBJ_DEL)


class MtlvkCase(unittest.TestCase):
    def env(self):
        """What a test adds to mtlvk's environment; self.dir is there."""
        return {}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = self.dir = Path(tmp.name)
        self.log = d / "log"
        self.failed = d / "failed"
        self.failed.mkdir()
        env = dict(os.environ, XDG_CACHE_HOME=str(d / "cache"), MTLVK_CACHE_ROOT=str(d / "cache"),
                   MTLVK_FAILED_DIR=str(self.failed), **self.env())
        if not {"MTLVK_DEVICE_ID", "MTLVK_DEVICE", "ISIM_AGX_ICD"} & env.keys():
            env["MTLVK_DEVICE_ID"] = "cpu"
        with open(self.log, "wb") as out:
            p = self.process = subprocess.Popen([MTLVK, d / "s"], env=env, stdout=out, stderr=out)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.sock = socket.socket(socket.AF_UNIX)
        self.addCleanup(self.sock.close)
        self.sock.settimeout(60)
        end = time.monotonic() + 30
        while True:
            try:
                self.sock.connect(str(d / "s"))
                break
            except OSError:
                self.assertTrue(p.poll() is None and time.monotonic() < end, self.log.read_text(errors="replace"))
                time.sleep(0.05)
        self.seq = 0
        self.ask(wire.HELLO, pack("<I", 2))

    def exactly(self, n):
        data = b""
        while len(data) < n:
            more = self.sock.recv(n - len(data))
            self.assertTrue(more, "mtlvk closed the connection: " + self.log.read_text(errors="replace")[-2000:])
            data += more
        return data

    def send(self, op, body, seq=0):
        self.sock.sendall(pack("<IIQ", op, len(body), seq) + body)

    def ask(self, op, body, until=None):
        """Sends a request; its reply, or the first message `until` takes."""
        self.seq += 1
        self.send(op, body, self.seq)
        return self.receive(until or (lambda o, seq: o & REPLY and seq == self.seq))

    def receive(self, until):
        while True:
            o, n, seq = unpack("<IIQ", self.exactly(16))
            body = self.exactly(n)
            if until(o, seq):
                return body

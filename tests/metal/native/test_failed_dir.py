"""A render pipeline is written to MTLVK_FAILED_DIR once it has failed for good, not while its compile runs on: those files
are read as the list of what a build refuses. A stand-in compiler keeps the pipeline waiting, then refuses it. $MTLVK must be
a native build and $ISIM_AGX_ICD its driver (VK_DRIVER_FILES names it too), else the test is skipped. Nothing is drawn."""
import contextlib
import os
import socketserver
from struct import unpack_from
import threading
import unittest

from mtlvk_case import MTLVK, NO_REPLY, REPLY, MtlvkCase
import wire
from cases import raster

WHY = b"the stand-in compiler refuses everything"


def native():
    return "ISIM_AGX_ICD" in os.environ and MTLVK.is_file() and b"native AGX only, translation disabled" in MTLVK.read_bytes()


@unittest.skipUnless(native(), "no native mtlvk with its driver")
class FailedDir(MtlvkCase):
    def env(self):
        asked, answer = self.asked, self.answer = threading.Event(), threading.Event()

        class Compiler(socketserver.StreamRequestHandler):
            def handle(self):
                if self.rfile.read()[:4] != b"PFT1":  # a prefetch wants no answer
                    asked.set()
                    answer.wait(60)
                    with contextlib.suppress(BrokenPipeError):  # the test failed, and mtlvk is gone
                        self.wfile.write(b"AGXR" + WHY)

        server = socketserver.ThreadingUnixStreamServer(str(self.dir / "compiler"), Compiler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(answer.set)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return dict(ISIM_AGX_SOCKET=str(self.dir / "compiler"), ISIM_AGX_CACHE=str(self.dir))

    def test_a_pipeline_is_there_once_it_failed_for_good(self):
        case = raster.baseline()
        case.depth_stencil()
        records = {}
        for op, body in case.records:
            if op in (wire.RPS_NEW, wire.DSS_NEW):
                records.setdefault(op, body)
            elif op in NO_REPLY:
                self.send(op, body)
            elif op < wire.P_WAIT and op != wire.CB_COMMIT:
                self.ask(op, body)
        self.seq += 1
        pipeline = self.seq
        self.send(wire.RPS_NEW, records[wire.RPS_NEW], pipeline)
        self.assertTrue(self.asked.wait(60), self.log.read_text(errors="replace"))
        # The connection serves on, so the request was handled once: its first attempt is over.
        self.assertEqual(unpack_from("<i", self.ask(wire.DSS_NEW, records[wire.DSS_NEW]))[0], 0)
        self.assertEqual(sorted(f.name for f in self.failed.iterdir()), [], "its compile runs on")

        self.answer.set()
        reply = self.receive(lambda op, seq: op & REPLY and seq == pipeline)
        self.assertEqual(unpack_from("<i", reply)[0], -1)
        self.assertIn(WHY, reply)
        name = f"{unpack_from('<Q', records[wire.RPS_NEW])[0]:x}"
        self.assertEqual(sorted(f.name for f in self.failed.iterdir()),
                         [f"{name}-frag.metallib", f"{name}-vert.metallib", f"{name}.txt"])
        self.assertIn(WHY.decode(), (self.failed / f"{name}.txt").read_text())


if __name__ == "__main__":
    unittest.main()

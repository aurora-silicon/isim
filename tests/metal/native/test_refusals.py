"""refusals.py: the phone's answers are untouched, the native mtlvk gets every message in an order that holds, and each
refusal is reported with its test and its smallest shader. Both mtlvks are stand-ins; nothing of Apple's is needed."""
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import refusals as R

HERE = Path(__file__).resolve().parent
# A native mtlvk that takes 0.3 s for a pipeline, refuses the function "bad", and says in which order things came.
NATIVE = '''#!{python}
import os, signal, socket, struct, sys, threading, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1] + ".pid", "w").write(str(os.getpid()))
sys.path.insert(0, {here!r})
import refusals as R
s = socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(8)
print("mtlvk: listening on", sys.argv[1], flush=True)
def one(c):
    names, late = {{}}, []
    def pipeline(op, seq, func):
        time.sleep(0.3)
        why = b"the compiler refused it: ValueError: multiple symbols (0x12)" if names[func] == b"bad" else b""
        print("pipeline", names[func].decode(), flush=True)
        R.send_message(c, op | R.REPLY, seq, struct.pack("<iI", -1 if why else 0, 0) + struct.pack("<I", len(why)) + why)
    while True:
        op, seq, p, fds = R.read_message(c)
        if op == R.HELLO: R.send_message(c, op | R.REPLY, seq, b"native hello")
        elif op == R.FUNC_NEW:
            f, lib, n, k = struct.unpack_from("<QQII", p); names[f] = p[24:24 + n]
            R.send_message(c, op | R.REPLY, seq, struct.pack("<iII", 0, 3, 0))
        elif op == R.RPS_NEW: threading.Thread(target=pipeline, args=(op, seq, struct.unpack_from("<Q", p, 8)[0])).start()
        elif op == R.BUF_NEW: print("buffer", os.fstat(fds[0]).st_size, flush=True); R.send_message(c, op | R.REPLY, seq, struct.pack("<iIQ", 0, 0, 0))
        elif op == R.CB_COMMIT:
            print("commit", flush=True)
            print("mtlvk: NATIVE REFUSAL: native command buffer 0x7 refused: a tile of 16x16", flush=True)
            R.send_message(c, R.EV_CB_DONE, 0, struct.pack("<QIIdd", 7, 5, 1, 0, 0))
        elif seq: R.send_message(c, op | R.REPLY, seq, struct.pack("<iII", 0, 0, 0))
while True:
    c, _ = s.accept(); threading.Thread(target=one, args=(c,), daemon=True).start()
'''


def drawn(path, got):
    """The phone's mtlvk: answers at once, and fails the function `only native`."""
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(path))
    s.listen(8)

    def one(c):
        names = {}
        try:
            while True:
                op, seq, p, fds = R.read_message(c)
                got.append((op, seq, p, len(fds)))
                status = 0
                if op == R.FUNC_NEW:
                    f, _, n, _ = struct.unpack_from("<QQII", p)
                    names[f] = p[24:24 + n]
                if op == R.RPS_NEW and names[struct.unpack_from("<Q", p, 8)[0]] == b"only native":
                    status = -1
                if seq:
                    R.send_message(c, op | R.REPLY, seq, b"drawn hello" if op == R.HELLO else struct.pack("<iII", status, 0, 0))
        except (EOFError, OSError):
            pass

    def accept():
        while True:
            c, _ = s.accept()
            threading.Thread(target=one, args=(c,), daemon=True).start()
    threading.Thread(target=accept, daemon=True).start()


class Refusals(unittest.TestCase):
    def run_watch(self, *more):
        tmp = tempfile.TemporaryDirectory(prefix="refusals-")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        native = root / "native-mtlvk"
        native.write_text(NATIVE.format(python=sys.executable, here=str(HERE)))
        native.chmod(0o755)
        got, sock, out = [], root / "mtlvk.sock", root / "out"
        drawn(sock, got)
        watch = subprocess.Popen([sys.executable, "-B", str(HERE / "refusals.py"), "watch", str(out), "--socket", str(sock), "--mtlvk", str(native),
                                  "--icd", "/dev/null", "--shim", "", "--payload", str(root), *more], stdout=subprocess.PIPE, text=True)
        self.addCleanup(watch.stdout.close)
        self.addCleanup(watch.kill)
        self.assertIn("watching", watch.stdout.readline())
        (out / "console.tsv").write_text(f"{time.time():.3f}\tMTLCOV BEGIN 3 render/bad_one\n")
        c = socket.socket(socket.AF_UNIX)
        self.addCleanup(c.close)
        c.connect(str(sock))
        answers = []

        def ask(op, seq, payload, fds=()):
            R.send_message(c, op, seq, payload, fds)
            if seq:
                answers.append(R.read_message(c)[:3])
        ask(R.HELLO, 1, struct.pack("<II", 2, 1))
        fd = os.memfd_create("t")
        os.ftruncate(fd, 4096)
        ask(R.BUF_NEW, 2, struct.pack("<QQQQII", 9, 4096, 0, 0, 1, 1), [fd])
        os.close(fd)
        ask(R.LIB_NEW, 3, struct.pack("<QQ", 1, 7) + b"MTLBlib")
        for n, name in enumerate((b"good", b"bad", b"only native")):
            ask(R.FUNC_NEW, 10 + n, struct.pack("<QQII", 20 + n, 1, len(name), 0) + name)
            ask(R.RPS_NEW, 20 + n, struct.pack("<QQQ", 30 + n, 20 + n, 0) + bytes(400))
        ask(R.CB_COMMIT, 0, struct.pack("<QQII", 1, 7, 0, 0))
        time.sleep(0.2)
        c.close()
        deadline = time.time() + 20
        while time.time() < deadline and "ommand buffer 0x7" not in (out / "native.log").read_text():
            time.sleep(0.05)
        time.sleep(0.2)
        watch.terminate()
        watch.wait(20)
        self.assertFalse(Path(f"/proc/{(out / 'native.sock.pid').read_text()}").exists(), "the native mtlvk outlived the run")
        self.assertTrue(sock.exists() and not sock.with_name("mtlvk.sock.drawn").exists(), "the socket is not back")
        return out, got, answers

    def test_phone_is_untouched_and_refusals_are_found(self):
        out, got, answers = self.run_watch()
        self.assertEqual(answers[0][2], b"drawn hello")
        self.assertEqual([a[1] for a in answers], [1, 2, 3, 10, 20, 11, 21, 12, 22])
        self.assertEqual([struct.unpack_from("<i", a[2])[0] for a in answers[1:]], [0] * 7 + [-1])   # what the phone's mtlvk said
        self.assertEqual([g[0] for g in got].count(R.CB_COMMIT), 1)
        self.assertEqual(got[1][3], 1, "the buffer's memory did not reach the phone's mtlvk")
        log = (out / "native.log").read_text()
        self.assertIn("buffer 4096", log)
        self.assertLess(max(log.index(f"pipeline {n}") for n in ("good", "bad", "only native")), log.index("commit"),
                        "a command buffer overtook the pipelines it may name")
        r = R.collect(out)
        why = next(k for k in r["refusals"] if "multiple symbols" in k)
        self.assertEqual(why, "worker: multiple symbols (#)")
        e = r["refusals"][why]
        self.assertEqual((e["count"], dict(e["places"]), e["smallest"][0], e["smallest"][1][0][0]), (1, {"render/bad_one": 1}, 7, "bad"))
        tile = r["refusals"]["a tile of 16x16"]
        self.assertEqual(dict(tile["places"]), {"render/bad_one": 1})
        self.assertEqual(r["made"], {"RPS_NEW": 2})

    def test_device_answers(self):
        out, _, answers = self.run_watch("--device-answers")
        self.assertEqual(answers[0][2], b"native hello")
        self.assertEqual([struct.unpack_from("<i", a[2])[0] for a in answers[1:]], [0] * 8)   # the native one makes what the phone's cannot
        events = [json.loads(l) for l in (out / "events.jsonl").read_text().splitlines()]
        self.assertIn(("RPS_NEW", "answered"), [(e["op"], e["native"]) for e in events if e["what"] == "drawn mtlvk failed"])

    def test_messages_come_back(self):
        out, got, _ = self.run_watch()
        back = [(op, seq, p, len(sizes)) for _, _, op, seq, p, sizes in R.messages(out / "messages.bin")]
        self.assertEqual(back, got)

    def test_a_refusal_without_a_reason_says_how_far_it_got(self):
        with tempfile.TemporaryDirectory(prefix="refusals-") as tmp:
            out = Path(tmp)
            made = dict(what="made", op="MESH_RPS_NEW", t=0, at=0, functions=[dict(name=n, lib="ab" * 32) for n in "oab"])
            (out / "libs").mkdir()
            (out / "libs" / f"{'ab' * 32}.metallib").write_bytes(b"MTLB")
            (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [made] + [dict(what="commit", cb=n, at=n, t=n * 10) for n in (1, 2, 3)]))
            no = "a/b: native mesh state for threads [[1, 1, 1], [3, 1, 1]]: isim_import_render failed: Requested feature is not available on this device"
            log = ["5 mtlvk: native AOT miss 12: live compiler answered in 9 ms", f"11 mtlvk: NATIVE REFUSAL: native command buffer 0x1 refused: {no}",
                   "21 mtlvk: native AOT miss 34: live compiler answered in 9 ms", f"22 mtlvk: NATIVE REFUSAL: native command buffer 0x2 refused: {no}",
                   "31 mtlvk: import mesh failed ERROR_X", f"32 mtlvk: NATIVE REFUSAL: native command buffer 0x3 refused: {no}"]
            (out / "native.log").write_text("\n".join(log))
            self.assertEqual([k.split(" <- ")[1] for k in R.collect(out)["refusals"]],
                             ["no compiler request, no driver message", "after a compiler reply, no driver message", "mtlvk: import mesh failed ERROR_X"])
            self.assertEqual(next(iter(R.collect(out)["refusals"].values()))["smallest"], (4, [(n, "ab" * 6) for n in "oab"]))

    def test_a_late_console_names_the_right_test(self):
        with tempfile.TemporaryDirectory(prefix="refusals-") as tmp:
            # b began at 10.05 and refused at 10.1; its lines came with the batch of 10.2, c's result at 10.4
            (Path(tmp) / "console.tsv").write_text("".join(f"{t}\t{l}\n" for t, l in (
                (10.0, "MTLCOV BEGIN 0 r/a"), (10.2, "MTLCOV RESULT 0 r/a PASS 40 claimed=1"), (10.2, "MTLCOV BEGIN 1 r/b"),
                (10.2, "MTLCOV RESULT 1 r/b FAIL 100 claimed=1"), (10.2, "MTLCOV BEGIN 2 r/c"), (10.4, "MTLCOV RESULT 2 r/c PASS 250 claimed=1"))))
            begun, _ = R.console_tests(Path(tmp))
            self.assertEqual([(round(t, 2), n) for t, n in begun], [(10.0, "r/a"), (10.05, "r/b"), (10.15, "r/c")])

    def test_reasons(self):
        self.assertEqual(R.general("native AGX: x failed: the compiler refused it: ValueError: unaudited instruction fseli16 at 0x18 in a kernel"),
                         "worker: unaudited instruction fseli16 at # in a kernel")
        self.assertEqual(R.error_text(struct.pack("<iII", -1, 0, 3) + b"why"), "why")
        self.assertEqual(R.error_text(struct.pack("<iII", -1, 0, 0)), "")


class LastCommandBuffer(unittest.TestCase):
    """A command buffer has no reply, only its EV_CB_DONE. A replay that stopped mtlvk without waiting for the last one
    now and then had it refused ("the device is quiesced"), which no phone ever sees."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="refusals-")
        self.addCleanup(tmp.cleanup)
        self.out = R.Out(tmp.name)
        self.addCleanup(self.out.messages.close)
        ours, self.mtlvk = socket.socketpair()
        self.addCleanup(ours.close)
        self.addCleanup(self.mtlvk.close)
        self.mtlvk.settimeout(20)
        self.connect = lambda: ours
        self.asked = R.Asked(self, self.out, 0)

    def send(self, *cbs):
        """The client commits CBS and is gone; mtlvk has read them."""
        for cb in cbs:
            self.asked.put(R.CB_COMMIT, 0, struct.pack("<QQII", 1, cb, 0, 0), [])
        self.asked.close()
        for cb in cbs:
            op, _, payload, _ = R.read_message(self.mtlvk)
            self.assertEqual((op, struct.unpack_from("<QQ", payload)[1]), (R.CB_COMMIT, cb))

    def done(self, cb, status=4, error=0):
        R.send_message(self.mtlvk, R.EV_CB_DONE, 0, struct.pack("<QIIdd", cb, status, error, 0, 0))

    def ended(self, seconds=20):
        self.asked.threads[0].join(seconds)
        return not self.asked.threads[0].is_alive()

    def events(self, what):
        path = self.out.root / "events.jsonl"
        return [e for e in map(json.loads, path.read_text().splitlines()) if e["what"] == what] if path.exists() else []

    def test_waits_for_every_command_buffer(self):
        self.send(7, 8)
        self.assertFalse(self.ended(0.3))
        self.done(8)
        self.assertFalse(self.ended(0.3))
        self.done(7)
        self.assertTrue(self.ended())
        self.assertRaises(EOFError, R.read_message, self.mtlvk)
        self.assertEqual(self.events("unfinished"), [])

    def test_a_failed_command_buffer_is_finished(self):
        self.send(7)
        self.assertFalse(self.ended(0.3))
        self.done(7, status=5, error=1)
        self.assertTrue(self.ended())
        self.assertEqual([(e["cb"], e["error"]) for e in self.events("command buffer")], [(7, 1)])

    def test_waits_for_replies_too(self):
        self.asked.put(R.TEX_NEW, 3, bytes(64), [])
        self.assertEqual(R.read_message(self.mtlvk)[:2], (R.TEX_NEW, 3))
        self.send(7)
        self.done(7)
        self.assertFalse(self.ended(0.3))
        R.send_message(self.mtlvk, R.TEX_NEW | R.REPLY, 3, bytes(4))
        self.assertTrue(self.ended())

    def test_a_dead_mtlvk_ends_the_wait(self):
        self.send(7)
        self.mtlvk.shutdown(socket.SHUT_RDWR)
        self.assertTrue(self.ended())

    def test_says_what_never_finished(self):
        self.asked.patience = 0.2
        self.send(7)
        self.assertTrue(self.ended())
        self.assertEqual([(e["requests"], e["cbs"]) for e in self.events("unfinished")], [(0, [7])])


if __name__ == "__main__":
    unittest.main()

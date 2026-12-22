#!/usr/bin/env python3
"""tools/native/phonequeue.py: several clients at once lose no request, and what a dead or impatient client leaves.
  tests/ci/test_phonequeue.py       (tests/ci/fit.sh runs it; about 4 s)"""
import ctypes, os, signal, struct, subprocess, sys, tempfile, threading, time, unittest

NATIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools/native")
sys.dont_write_bytecode = True
sys.path.insert(0, NATIVE)
import phonequeue


class Phone(threading.Thread):
    """Takes requests as host/openurl does: reads the file, a little later removes whatever has its name, then is busy
    with each for a while and answers"""
    def __init__(self, data, busy):
        super().__init__(daemon=True)
        self.queue, self.busy, self.took, self.stop = phonequeue.Queue(data), busy, [], False

    def run(self):
        while not self.stop:
            time.sleep(0.005)
            try:
                with open(self.queue.q) as f:
                    text = f.read()
            except FileNotFoundError:
                continue
            time.sleep(0.05)
            os.unlink(self.queue.q)
            for l in filter(None, map(str.strip, text.split("\n"))):
                self.took.append(l)
                time.sleep(self.busy)
                w = l.split(" ")
                with open(self.queue.logp, "a") as f:
                    f.write('result %s {"ok": true}\n' % w[1] if w[0] == "req" else "%s (x): ok\n" % l)


class PhoneQueue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = self.tmp.name
        os.makedirs(os.path.join(self.data, "tmp"))
        os.makedirs(os.path.join(self.data, "var/log"))
        self.queue = phonequeue.Queue(self.data)

    def tearDown(self):
        left = [n for n in os.listdir(os.path.join(self.data, "tmp")) if ".new." in n]
        self.tmp.cleanup()
        self.assertEqual(left, [])

    def client(self, *a):
        return subprocess.Popen([sys.executable, "-B", os.path.join(NATIVE, "openurl.py"), self.data, *a],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def queued(self):
        for _ in range(1000):
            try:
                with open(self.queue.q) as f:
                    text = f.read()
                if text:
                    return text
            except FileNotFoundError:
                pass
            time.sleep(0.01)
        self.fail("no request in the queue")

    def test_clients_at_once(self):
        lines = ["install tmp/%d" % i for i in range(4)]
        clients = [self.client(*l.split(" ")) for l in lines] + [self.client("req", '{"cmd": "x"}')]
        self.queued()
        time.sleep(0.3)                          # they wait in line while the phone takes nothing
        phone = Phone(self.data, 0.2)
        phone.start()
        for l, c in zip(lines + ['{"ok": true}'], clients):
            out = c.communicate(timeout=30)[0]
            self.assertEqual((c.returncode, l in out), (0, True), out)
        phone.stop = True
        phone.join()
        self.assertEqual(sorted(l for l in phone.took if l.startswith("install")), lines)
        self.assertEqual(len(phone.took), 5)

    def test_a_killed_client(self):
        dead = self.client("install", "tmp/dead")
        self.assertIn("tmp/dead", self.queued())
        second = self.client("install", "tmp/second")
        time.sleep(0.3)
        self.assertIn("tmp/dead", self.queued())  # its client lives
        dead.send_signal(signal.SIGKILL)
        dead.communicate()
        for _ in range(500):
            if os.path.getsize(self.queue.q) == 0:
                break
            time.sleep(0.01)
        self.assertEqual(os.path.getsize(self.queue.q), 0)
        phone = Phone(self.data, 0)
        phone.start()
        self.assertEqual((second.communicate(timeout=30)[0], second.returncode), ("install tmp/second (x): ok\n", 0))
        phone.stop = True
        phone.join()
        self.assertEqual(phone.took, ["install tmp/second"])

    def test_a_waiting_client_leaves_the_phone_alone(self):
        first = self.queue.put("install tmp/a", 0.2, "install")
        libc = ctypes.CDLL(None)                 # the phone's watch: IN_MOVED_TO | IN_CLOSE_WRITE on its tmp
        fd = libc.inotify_init1(os.O_NONBLOCK)
        self.assertGreaterEqual(libc.inotify_add_watch(fd, os.path.join(self.data, "tmp").encode(), 0x88), 0)
        with self.assertRaises(SystemExit):
            self.queue.put("install tmp/b", 0.5, "install")
        n, at = os.read(fd, 65536), 0
        events = 0
        while at < len(n):
            at += 16 + struct.unpack_from("I", n, at + 12)[0]
            events += 1
        os.close(fd)
        first.f.close()
        self.assertLessEqual(events, 3)          # its staged file and the lock, closed at the end

    def test_a_terminated_client_withdraws(self):
        c = self.client("install", "tmp/a")
        self.assertIn("tmp/a", self.queued())
        dead = self.client("install", "tmp/staged")
        time.sleep(0.3)
        dead.kill()                              # its staged file is left for the next client that gets the lock
        dead.communicate()
        time.sleep(0.1)
        c.terminate()
        c.communicate(timeout=10)
        self.assertEqual((c.returncode, os.path.getsize(self.queue.q)), (143, 0))
        with self.assertRaises(SystemExit):
            self.queue.put("install tmp/b", 0.2, "install")

    def test_taken_at_the_last_moment(self):
        r = self.queue.put("install tmp/a", 0.2, "install")
        withdraw = r.withdraw
        def late():                              # the phone takes it just before
            if os.path.exists(self.queue.q):
                os.unlink(self.queue.q)
                with open(self.queue.logp, "a") as f:
                    f.write("install tmp/a (x): ok\n")
            return withdraw()
        r.withdraw = late
        self.assertEqual(self.queue.wait(r, lambda l: l if "tmp/a" in l else None, 0.2, "install", True), "install tmp/a (x): ok")
        r.f.close()

    def test_nobody_takes_it(self):
        first = self.queue.put("install tmp/a", 0.2, "install")
        with self.assertRaisesRegex(SystemExit, "has not taken an earlier request"):
            self.queue.put("install tmp/b", 0.2, "install")
        self.assertIn("tmp/a", self.queued())
        first.withdraw()
        self.assertEqual((os.path.getsize(self.queue.q), first.taken()), (0, False))
        os.unlink(self.queue.q)
        self.assertTrue(first.taken())
        # one that waits for no answer stays, though nobody holds it
        self.queue.put("https://example.com", 0.2, "line", owned=False).f.close()
        with self.assertRaises(SystemExit):
            self.queue.put("install tmp/b", 0.2, "install")
        self.assertEqual(self.queued(), "https://example.com\n")
        # withdrawing a request that is gone does not touch the one there now
        first.withdraw()
        self.assertEqual(self.queued(), "https://example.com\n")
        first.f.close()


if __name__ == "__main__":
    unittest.main()

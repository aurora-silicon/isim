"""prepare.py against a stand-in phone: its input socket, its request queue and the compiler's folder. python3 -B -m unittest test_prepare"""
import contextlib, io, json, os, re, signal, socket, struct, subprocess, sys, tempfile, threading, time, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare


class Phone:
    """Answers launches as host/openurl does and, for each app it opens and each finger it sees lift, adds pipelines."""

    def __init__(self, root, refuse=(), each=2):
        self.data, self.cache = root / "device/data", root / "cache"
        for d in (self.data / "tmp", self.data / "var/log", self.cache / "history/p"):
            d.mkdir(parents=True)
        self.log, self.queue = self.data / "var/log/x86sim-openurl.log", self.data / "tmp/x86sim-openurl"
        self.log.touch()
        self.opened, self.touches, self.refuse, self.each, self.made, self.alive = [], [], refuse, each, 0, True
        self.listener = socket.socket(socket.AF_UNIX)
        self.listener.bind(str(self.data / "simhid.sock"))
        self.listener.listen()
        for work in self.hid, self.requests:
            threading.Thread(target=work, daemon=True).start()

    def compile(self):
        for _ in range(self.each):
            self.made += 1
            (self.cache / f"history/p/{self.made}").touch()

    def hid(self):
        while self.alive:
            conn, _ = self.listener.accept()
            with conn, conn.makefile() as lines:
                for line in lines:
                    self.touches.append(line.split())
                    if line.startswith("touch up"):
                        self.compile()

    def last(self):
        """The last touch, once this end has read all that was sent."""
        for _ in range(400):
            if self.touches[-1][1] == "up":
                break
            time.sleep(.01)
        return self.touches[-1]

    def requests(self):
        while self.alive:
            time.sleep(.005)
            try:
                text = self.queue.read_text()
            except FileNotFoundError:
                continue
            if m := re.match(r"req (\w+) (.*)", text):
                os.unlink(self.queue)
                bundle = json.loads(m[2])["bundle"]
                self.opened.append(bundle)
                self.compile()
                with self.log.open("a") as log:
                    log.write(f"result {m[1]} {json.dumps({'ok': bundle not in self.refuse})}\n")


class PrepareTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name, value in (("LEAST", .02), ("OPEN", .02), ("QUIET", .02), ("STEPS", [
                ("home", "Home", None, [prepare.LEFT]), ("maps", "Maps", "com.apple.Maps", [prepare.UP]),
                ("photos", "Photos", "com.apple.mobileslideshow", [])])):
            old = getattr(prepare, name)
            setattr(prepare, name, value)
            self.addCleanup(setattr, prepare, name, old)

    def run_it(self, phone, *args):
        said = io.StringIO()
        old = sys.argv, signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
        sys.argv = ["prepare.py", str(phone.data.parent), str(phone.cache), *map(str, args)]
        try:
            with contextlib.redirect_stdout(said):
                return prepare.main(), said.getvalue()
        finally:
            sys.argv = old[0]
            signal.signal(signal.SIGINT, old[1])
            signal.signal(signal.SIGTERM, old[2])

    def test_every_step_is_walked_once(self):
        phone = Phone(self.root)
        status, said = self.run_it(phone)
        self.assertEqual((status, phone.opened), (0, ["com.apple.Maps", "com.apple.mobileslideshow"]))
        self.assertIn("Preparing Maps (2 of 3)", said)
        self.assertRegex(said, r"prepare: \d+ shaders in")
        self.assertEqual((phone.cache / "prepared").read_text().split(), ["home", "maps", "photos"])
        self.assertEqual(phone.last()[1], "up")
        kinds = [t[1] for t in phone.touches]
        self.assertEqual((kinds.count("down"), kinds.count("up"), kinds[-1]), (6, 6, "up"))
        self.assertEqual(phone.touches[-1][3], f"{prepare.HOME[3]:.4f}")  # it ends at Home
        self.assertEqual(self.run_it(phone), (0, ""))  # the next phone of the user: nothing to do
        self.assertEqual(len(phone.opened), 2)

    def test_it_stops_for_the_user_and_goes_on_later(self):
        phone, wanted = Phone(self.root, each=0), self.root / "wanted"
        prepare.QUIET = prepare.LEAST = .3
        threading.Timer(.9, lambda: wanted.write_text("now")).start()
        started = time.monotonic()
        status, said = self.run_it(phone, "--wanted", wanted)
        self.assertEqual(status, 3)
        self.assertLess(time.monotonic() - started, 5)
        self.assertIn("cut short", said)
        self.assertEqual(phone.last()[1], "up")  # no finger is left on the screen
        done = (phone.cache / "prepared").read_text().split() if (phone.cache / "prepared").exists() else []
        self.assertNotIn("photos", done)
        prepare.QUIET = prepare.LEAST = .02
        status, said = self.run_it(phone, "--wanted", wanted)  # asked for before this walk: it goes on
        self.assertEqual(status, 0)
        self.assertIn(f"of {3 - len(done)})", said)

    def test_a_step_waits_while_the_phone_still_draws(self):
        phone, ring = Phone(self.root, each=0), self.root / "device/simfb.ring"
        begun, shown = time.monotonic(), []

        def draw():  # new frames for 1.5 s, and no pipeline: an app that is still opening
            while time.monotonic() - begun < 1.5:
                shown.append(1)
                ring.write_bytes(bytes(192) + struct.pack("<Q", len(shown)))
                time.sleep(.01)

        threading.Thread(target=draw).start()
        prepare.QUIET = .1
        self.assertEqual(self.run_it(phone, "--steps", "home")[0], 0)
        first = time.monotonic() - begun
        self.assertGreater(first, 1.6)
        begun = time.monotonic()
        self.assertEqual(self.run_it(phone, "--steps", "home")[0], 0)  # a still picture: no waiting
        self.assertLess(time.monotonic() - begun, first - .7)

    def test_an_app_that_does_not_open_is_tried_again_next_time(self):
        phone = Phone(self.root, refuse=["com.apple.Maps"])
        status, said = self.run_it(phone)
        self.assertEqual(status, 0)
        self.assertIn("it did not open", said)
        self.assertEqual((phone.cache / "prepared").read_text().split(), ["home", "photos"])

    def test_a_phone_that_goes_away_ends_the_walk(self):
        phone, left = Phone(self.root), []
        real = prepare.Walk.swipe

        def swipe(walk, *gesture):
            left.append(1)
            if len(left) == 3:
                walk.hid.shutdown(socket.SHUT_RDWR)
            real(walk, *gesture)

        prepare.Walk.swipe = swipe
        self.addCleanup(setattr, prepare.Walk, "swipe", real)
        with contextlib.redirect_stderr(io.StringIO()) as said:
            self.assertEqual(self.run_it(phone)[0], 1)
        self.assertIn("the phone went away", said.getvalue())
        done = phone.cache / "prepared"
        self.assertNotIn("photos", done.read_text() if done.exists() else "")

    def isim(self, body, **env):
        """BODY in a shell with isim's prepare_shaders and a stand-in prepare.py, which writes its arguments and waits."""
        text = (Path(prepare.__file__).parent / "isim").read_text()
        function = re.search(r"^prepare_shaders\(\) \{\n.*?^\}\n", text, re.M | re.S)[0]
        (self.root / "prepare.py").write_text(
            "import signal, sys, time\nsignal.signal(signal.SIGINT, lambda *_: sys.exit(3))\n"
            "print(*sys.argv[1:], flush=True)\ntime.sleep(float(sys.argv[-1]))\n")
        return subprocess.Popen(["bash", "-euc", f"XDEV= N={self.root} DEV={self.root}/phone\n{function}{body}"], text=True,
                                stdout=subprocess.PIPE, env={"PATH": os.environ["PATH"], **env}, start_new_session=True)

    def test_isim_walks_only_a_phone_with_a_native_compiler(self):
        self.assertEqual(self.isim("prepare_shaders 0; echo on").communicate(timeout=20)[0], "on\n")
        socket_ = str(self.root / "oncc.sock")
        self.assertEqual(self.isim("prepare_shaders 0 || echo no cache", ISIM_AGX_SOCKET=socket_).communicate(timeout=20)[0], "no cache\n")
        os.symlink("/the/cache", socket_ + ".cache")
        self.assertEqual(self.isim("prepare_shaders 0; echo on", ISIM_AGX_SOCKET=socket_).communicate(timeout=20)[0],
                         f"{self.root}/phone /the/cache --wanted {self.root}/phone/.isim-wanted --since 0\non\n")

    def test_ctrl_c_ends_the_walk_and_not_isim(self):
        os.symlink("/the/cache", self.root / "oncc.sock.cache")
        shell = self.isim("prepare_shaders 60; echo on", ISIM_AGX_SOCKET=str(self.root / "oncc.sock"))
        self.assertIn("--since 60", shell.stdout.readline())
        started = time.monotonic()
        os.killpg(shell.pid, signal.SIGINT)
        self.assertEqual(shell.communicate(timeout=20)[0], "on\n")
        self.assertEqual(shell.returncode, 0)
        self.assertLess(time.monotonic() - started, 15)

    def test_without_a_phone_it_says_so(self):
        (self.root / "cache/history/p").mkdir(parents=True)
        out = subprocess.run([sys.executable, "-B", prepare.__file__, str(self.root / "none"), str(self.root / "cache")],
                             capture_output=True, text=True, timeout=20)
        self.assertEqual(out.returncode, 1)
        self.assertIn("prepare:", out.stderr)


if __name__ == "__main__":
    unittest.main()

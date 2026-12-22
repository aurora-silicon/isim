"""The committed host/indigohid binaries themselves, run offline: each is started unchanged under Darling (the iOS
runtime, no phone) with hidrun.c in SimulatorHID's place, gets simhid.sock's lines as from a client, and the Indigo
messages it sends must be SimulatorKit's bytes (goldens.txt). At 60 and 120 Hz the last sample of a fast drag must
arrive, on time, with no more input. test_indigo.py checks the same source built for Linux; this checks the binaries.
The tvOS, watchOS and visionOS ones run as scratch copies whose Mach-O platform says iOS simulator (the iOS runtime's
dyld takes no other), as an iPhone's: the code is what is checked.
    python3 tests/indigo/test_hid_binary.py             host/indigohid/arm64*/indigohid
    python3 tests/indigo/test_hid_binary.py BINARY...   these
Env: X86SIM_PREFIX or X86SIM_DARLING_BIN (Darling), A64_RUNTIME (the iOS runtime's RuntimeRoot), X86SIM_SCRATCH."""
import glob, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SCRATCH = os.environ.get("X86SIM_SCRATCH") or os.path.expanduser("~/scratch/x86sim")
DARLING = os.environ.get("X86SIM_DARLING_BIN") or os.path.join(os.environ.get("X86SIM_PREFIX") or os.path.join(ROOT, "darling-prefix"), "bin/darling")
RUNTIME = os.environ.get("A64_RUNTIME") or os.path.join(ROOT, "runtimes/ios-27.2-24B8117-arm64/RuntimeRoot")
BINARIES = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "host/indigohid/arm64*/indigohid")))
MAC = "/Volumes/SystemRoot"

# a line of simhid.sock and the golden message it must become
LINES = [("button home down", "button_home_down"), ("button home up", "button_home_up"),
         ("button lock down", "button_lock_down"), ("button volup up", "button_volup_up"),
         ("key down 4", "key_a_down"), ("key up 4", "key_a_up"), ("key down 0xe1", "key_lshift_down"),
         ("usage 0xc 0xcf down", "hid_siri_down"), ("usage 0xc 0xcf up", "hid_siri_up"),
         ("touch down 0.25 0.75", "touch_down"), ("touch move 0.3 0.7", "touch_drag"), ("touch up 0.3 0.7", "touch_up")]
for i, edge in enumerate(("top", "left", "bottom", "right"), 1):
    LINES += [("touch down 0.5 0.99 " + edge, "touch_down_edge%d" % i), ("touch up 0.5 0.5", "touch_up_edge%d" % i)]
LINES += [("touch2 down 0.4 0.6 0.6 0.4", "touch2_down"), ("touch2 move 0.35 0.65 0.65 0.35", "touch2_drag"),
          ("touch2 up 0.35 0.65 0.65 0.35", None),
          ("touch2 down 0.4 0.6 0.6 0.4", "touch2b_down"), ("touch2 up 0.4 0.6 0.6 0.4", "touch2b_up")]


def as_ios(src, dst):
    """A copy whose LC_BUILD_VERSION says iOS simulator."""
    with open(src, "rb") as f:
        b = bytearray(f.read())
    off = 32
    for _ in range(struct.unpack_from("<I", b, 16)[0]):
        cmd, size = struct.unpack_from("<II", b, off)
        if cmd == 0x32 and struct.unpack_from("<I", b, off + 8)[0] != 7:
            struct.pack_into("<II", b, off + 8, 7, 17 << 16)
        off += size
    with open(dst, "wb") as f:
        f.write(b)
    os.chmod(dst, 0o755)


def finger(message):
    """(x, y, touching) of a touch message's hand."""
    b = bytes(0x18) + bytes.fromhex(message)
    return struct.unpack_from("<dd", b, 0x3c) + (struct.unpack_from("<I", b, 0x64)[0],)


def with_argument(arg):
    """The pids of the processes with exactly ARG among their arguments (here a path in a directory of this run's own):
    Darling's launcher answers no pid for what it starts."""
    pids = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                if os.fsencode(arg) in f.read().split(b"\0"):
                    pids.append(int(pid))
        except OSError:
            pass
    return pids


class Hid:
    """One indigohid under Darling, and a client on its socket."""
    def __init__(self, d, binary, hz):
        self.dir = tempfile.mkdtemp(prefix="hid", dir=d)
        for sub in ("tmp", "var/log"):
            os.makedirs(os.path.join(self.dir, sub))
        exe, self.out, sock = (os.path.join(self.dir, n) for n in ("indigohid", "messages", "s"))
        as_ios(binary, exe)
        root = MAC + os.path.realpath(RUNTIME)
        env = {"DYLD_ROOT_PATH": root, "SIMULATOR_ROOT": root, "IPHONE_SIMULATOR_ROOT": root, "HOME": MAC + self.dir,
               "SIMULATOR_SHARED_RESOURCES_DIRECTORY": MAC + self.dir, "SIMULATOR_MODEL_IDENTIFIER": "iPhone17,1",
               "SIMHID_TOUCH_SETTLE_MS": "0", "SIMFB_HZ": str(hz), "SIMHID_SOCKET": MAC + sock,
               "DYLD_INSERT_LIBRARIES": MAC + os.path.join(d, "hidrun.dylib"), "HIDRUN_OUT": MAC + self.out}
        self.log = open(os.path.join(self.dir, "log"), "w+")
        self.proc = subprocess.Popen([DARLING, "shell", "env"] + ["%s=%s" % kv for kv in env.items()] + [MAC + exe],
                                     env=dict(os.environ, DPREFIX=os.environ.get("A64_DPREFIX") or os.path.join(SCRATCH, "a64prefix")),
                                     stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log, start_new_session=True)
        end = time.monotonic() + 90
        while True:
            try:
                self.sock = socket.socket(socket.AF_UNIX)
                self.sock.settimeout(10)
                self.sock.connect(sock)
                self.sock.sendall(b"ping\n")
                if self.sock.recv(64) == b"pong hid=1\n":
                    return
            except OSError:
                pass
            self.sock.close()
            if self.proc.poll() is not None or time.monotonic() > end:
                self.log.seek(0)
                text = self.log.read()[-3000:]
                self.close()
                raise RuntimeError("indigohid did not come up:\n" + text)
            time.sleep(0.2)

    def messages(self):
        with open(self.out) as f:
            return [(int(t), m) for t, m in (l.split() for l in f.read().splitlines(True) if l.endswith("\n"))]

    def send(self, *lines, wait=0.15):
        """What came for LINES, sent in one write."""
        before = len(self.messages())
        self.sock.sendall("".join(l + "\n" for l in lines).encode())
        time.sleep(wait)
        return self.messages()[before:]

    def close(self):
        self.sock.close()
        for pid in with_argument(MAC + self.dir + "/indigohid"):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        self.log.close()


@unittest.skipUnless(os.path.exists(DARLING) and os.path.isdir(RUNTIME), "no Darling or no iOS runtime")
class Binaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(SCRATCH, exist_ok=True)
        cls.dir = tempfile.mkdtemp(prefix="hid-", dir=SCRATCH)
        cls.addClassCleanup(shutil.rmtree, cls.dir, ignore_errors=True)
        subprocess.run(["bash", "-c", '. build/linux-env.sh && $SIMCC_ARM64 -O1 -Wall -dynamiclib -o "$0" tests/indigo/hidrun.c',
                        os.path.join(cls.dir, "hidrun.dylib")], cwd=ROOT, env=dict(os.environ, X86SIM_ROOT=ROOT), check=True)
        with open(os.path.join(HERE, "goldens.txt")) as f:
            cls.goldens = dict(l.split() for l in f.read().splitlines() if not l.startswith("keyboard_type"))

    def each(self, hz, check):
        for binary in BINARIES:
            with self.subTest(binary=os.path.relpath(binary, ROOT), hz=hz):
                hid = Hid(self.dir, binary, hz)
                try:
                    check(hid)
                finally:
                    hid.close()

    def test_same_bytes_as_simulatorkit(self):
        def check(hid):
            for line, golden in LINES:
                got = [m for _, m in hid.send(line)]
                if golden:
                    self.assertEqual(got, [self.goldens[golden]], line)
        self.each(60, check)

    def drag(self, hz, interval, messages):
        def check(hid):
            for i in range(6):
                # three lines in one write: handled well within the interval, once the first round warmed the code up
                got = hid.send("touch down 0.5 0.5", "touch move 0.4 0.6", "touch move 0.3 0.7")
                points = [finger(m) for _, m in got]
                self.assertEqual(points[0], (0.5, 0.5, 1))
                self.assertEqual(points[-1], (0.3, 0.7, 1), "the drag's end did not arrive")
                self.assertGreaterEqual(got[-1][0] - got[-2][0], interval, "sent too early")
                self.assertEqual([finger(m) for _, m in hid.send("touch up 0.3 0.7")], [(0.3, 0.7, 0)])
                if i:
                    self.assertEqual(len(points), messages, points)
            print("%d Hz: the held sample %.1f ms after the message before it" % (hz, (got[-1][0] - got[-2][0]) / 1e6))
        self.each(hz, check)

    def test_the_last_sample_of_a_fast_drag_arrives_60(self):
        self.drag(60, 16000000, 2)

    def test_the_last_sample_of_a_fast_drag_arrives_120(self):
        self.drag(120, 8000000, 3)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1], verbosity=2)

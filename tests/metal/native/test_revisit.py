"""revisit.py against test_prepare's stand-in phone, and its arithmetic. python3 -B -m unittest test_revisit"""
import contextlib, io, struct, sys, tempfile, threading, time, unittest
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[3] / "tools/native")]
import prepare, revisit
from test_prepare import Phone


class Missed(unittest.TestCase):
    def at(self, *refreshes):
        return [r / 60 for r in refreshes]

    def test_a_pause_without_a_compile_costs_nothing(self):
        self.assertEqual(revisit.missed(self.at(0, 1, 2, 40, 41), [], 60), 0)
        self.assertEqual(revisit.missed(self.at(0, 1, 2, 40, 41), [(50 / 60, 60 / 60)], 60), 0)

    def test_a_compile_costs_the_refreshes_it_covers(self):
        self.assertEqual(revisit.missed(self.at(0, 1, 5, 6), [(1 / 60, 5 / 60)], 60), 3)  # 2, 3 and 4
        self.assertEqual(revisit.missed(self.at(0, 1, 41, 42), [(31 / 60, 41 / 60)], 60), 10)  # idle before it

    def test_frames_on_time_miss_none_while_something_compiles(self):
        self.assertEqual(revisit.missed(self.at(*range(20)), [(0, 1)], 60), 0)

    def test_two_compiles_at_once_count_once(self):
        self.assertEqual(revisit.missed(self.at(0, 10), [(2 / 60, 6 / 60), (0, 4 / 60)], 60), 6)


class Visits(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name, value in (("LEAST", .02), ("OPEN", .02), ("QUIET", .02), ("MOST", 1), ("STEPS", [
                ("home", "Home", None, [prepare.LEFT]), ("maps", "Maps", "com.apple.Maps", [prepare.UP])])):
            self.addCleanup(setattr, prepare, name, getattr(prepare, name))
            setattr(prepare, name, value)

    def run_it(self, phone, *args):
        old, sys.argv = sys.argv, ["revisit.py", str(phone.data.parent), str(phone.cache), *map(str, args)]
        try:
            with contextlib.redirect_stdout(io.StringIO()) as said:
                return revisit.main(), said.getvalue()
        finally:
            sys.argv = old

    def test_a_phone_that_knows_its_screens_passes(self):
        phone = Phone(self.root)
        seen, compile_ = [], phone.compile
        # the first visit: a finger to go Home, two for the first step, two and an app for the second
        phone.compile = lambda: seen.append(1) or (len(seen) <= 6 and compile_())
        status, said = self.run_it(phone)
        self.assertEqual(status, 0, said)
        self.assertIn("on the first visit, 0 on the second", said)

    def test_a_pipeline_on_a_second_visit_fails(self):
        status, said = self.run_it(Phone(self.root))
        self.assertEqual(status, 1)
        self.assertRegex(said, r"maps +first visit +\d+ pipelines, second +\d+  FAILED")

    def test_an_app_that_does_not_open_fails(self):
        phone = Phone(self.root, refuse=("com.apple.Maps",), each=0)
        status, said = self.run_it(phone)
        self.assertEqual(status, 1)
        self.assertIn("maps: the app did not open", said)

    def test_it_counts_what_the_compiles_cost(self):
        phone, log, over = Phone(self.root), self.root / "oncc.log", threading.Event()
        log.write_text("oncc: 00 compiled 9.000 s (before the test)\n")
        ring = phone.data.parent / "simfb.ring"
        ring.write_bytes(bytes(4096))

        def draw():  # 60 frames a second, and every tenth a compile holds up the next for 100 ms
            with open(ring, "r+b") as out, log.open("a") as said:
                k = 0
                while not over.is_set():
                    k += 1
                    if k % 10 == 0:
                        time.sleep(.1)
                        said.write("oncc: aa compiled 0.100 s (applegpu-nt 0.090)\n")
                        said.flush()
                    out.seek(192)
                    out.write(struct.pack("<Q", k))
                    out.flush()
                    time.sleep(1 / 60)

        drawer = threading.Thread(target=draw)
        drawer.start()
        try:
            _, said = self.run_it(phone, log)
        finally:
            over.set()
            drawer.join()
        self.assertRegex(said, r"first visit: [1-9]\d* \(")
        cost, compiles = int(said.split("first visit: ")[1].split()[0]), int(said.split(" frames, ")[1].split()[0])
        self.assertGreater(compiles, 2)
        self.assertLess(abs(cost - 6 * compiles), 3 * compiles, said)


if __name__ == "__main__":
    unittest.main()

"""suite/contract.py: the seal-time check of a kit's drivers against its worker's compute contract. Accept strings,
driver files and the workers from before compute.CONTRACT are synthetic; the current worker is this tree's."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "suite")]
import contract  # noqa: E402

HERE = Path(__file__).resolve().parent
RENDER = "ISR1 ISR2 01 03 10 11 12 13 20 21 30 31 38 39 L2 FZ FW FD RC UL LD VA PO SW"
# mesa 78de2801 (int-3.5-c2's drivers): no BW, no T1. ee45a6a8 adds BW, and takes 1024 threads at any register count
# without saying so. T1 says so.
OCCUPANCY_DRIVER = RENDER + " ISC1 CH CB CS CA CR RT CF CI CU CT TS CL"
UNNAMED_DRIVER = OCCUPANCY_DRIVER + " BW"
THREADS_DRIVER = UNNAMED_DRIVER + " T1"
# mesa isim/compute-large-literals: literal storage sized from the recipe (LS), past the 1024 bytes the others hold.
LITERALS_DRIVER = THREADS_DRIVER + " LS"
# mesa isim/compute-heap-index-data: ImageHeapIndex words as data (HD), a kernel storing textures' handles.
HANDLES_DRIVER = LITERALS_DRIVER + " HD"
INSTANCE_DRIVER = HANDLES_DRIVER + " RI92"
QUERY_DRIVER = HANDLES_DRIVER + " RQ3"
RQ_DRIVER = INSTANCE_DRIVER + " RQ3"
ALL_DRIVER = RQ_DRIVER + " IF3 IB3 IF3H IB3G CP"
# compute.py of int-3.5-c2's worker (cf2cd30d): 1024 threads at any register count, whatever the driver.
OCCUPANCY_WORKER = '''MAX_THREADS = 1024
ACCEPT_FORMS = (("CH", "the texture heap", None), ("CL", "the literal address range", None))
'''
# compute.py from before cf2cd30d: the occupancy bound for every driver.
BOUNDED_WORKER = OCCUPANCY_WORKER + '''
def max_threads(gprs):
    return 1024
'''


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = contract.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


class ContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def worker(self, source, name="w"):
        d = self.tmp / name / "tests/metal/native"
        d.mkdir(parents=True)
        (d / "compute.py").write_text(source)
        return self.tmp / name

    def driver(self, chip, accept):
        """A driver file with `accept` as its isim_recipe_accept string (None: a driver without one)."""
        data = b"\x7fELF" + bytes(60) + (b"isim-accept " + accept.encode() + b"\0" if accept is not None else b"")
        (self.tmp / f"libvulkan_aurora-{chip}.so").write_bytes(data + b"\0rodata\0")
        return str(self.tmp / "libvulkan_aurora-%s.so")

    def test_this_worker(self):
        source, rows = contract.worker_contract(HERE)
        self.assertEqual(source, "compute.CONTRACT")
        self.assertIn(("T1", "1024 threads per threadgroup at any register count", "occupancy bound"), rows)
        self.assertEqual(contract.native_dir(HERE.parents[2]), HERE)
        self.assertIn(("LS", "literal ranges past 1024 bytes", "refused"), rows)
        self.assertIn(("HD", "image heap indices as data", "refused"), rows)
        self.assertEqual(contract.missing(rows, ALL_DRIVER), [])
        self.assertEqual(run(HERE, "g17s", "--accept", INSTANCE_DRIVER)[0], 1)
        self.assertEqual(run(HERE, "g17s", "--accept", QUERY_DRIVER)[0], 0)
        self.assertEqual(run(HERE, "g15s", "--accept", QUERY_DRIVER)[0], 1)
        self.assertEqual([r[0] for r in contract.missing(rows, HANDLES_DRIVER)], ["RQ3", "IF3", "IF3H", "IB3", "IB3G", "CP", "RI92"])
        self.assertEqual(run(HERE, "g15s", "--accept", HANDLES_DRIVER)[0], 1)
        self.assertEqual(run(HERE, "g16g", "--accept", HANDLES_DRIVER)[0], 0)
        self.assertEqual([r[0] for r in contract.missing(rows, LITERALS_DRIVER)], ["RQ3", "IF3", "IF3H", "IB3", "IB3G", "HD", "CP", "RI92"])
        self.assertEqual(sorted(r[0] for r in contract.missing(rows, THREADS_DRIVER)), ["CP", "HD", "IB3", "IB3G", "IF3", "IF3H", "LS", "RI92", "RQ3"])
        self.assertEqual(sorted(r[0] for r in contract.missing(rows, UNNAMED_DRIVER)), ["CP", "HD", "IB3", "IB3G", "IF3", "IF3H", "LS", "RI92", "RQ3", "T1"])
        self.assertEqual(sorted(r[0] for r in contract.missing(rows, OCCUPANCY_DRIVER)), ["CP", "HD", "IB3", "IB3G", "IF3", "IF3H", "LS", "RI92", "RQ3", "T1"])
        # Linked intersection functions: named where a driver lacks them, by the word of the chip, and required of
        # none while they are a trial. The two of G17P and the M4 say nothing about the other two, nor they about them.
        self.assertEqual([r for r in rows if r[0] == "IF3"], [("IF3", "linked intersection functions", "trial")])
        for chip, driver, lacks in (("g15s", INSTANCE_DRIVER, True), ("g17s", QUERY_DRIVER, True),
                                    ("g15s", ALL_DRIVER, False), ("g16g", HANDLES_DRIVER, True),
                                    ("g17p", ALL_DRIVER, False)):
            code, out, _ = run(HERE, chip, "--accept", driver)
            self.assertEqual(code, 0, out)
            word, what = (("IF3H", "linked intersection functions on G16G and G17P") if chip in ("g16g", "g17p") else
                          ("IF3", "linked intersection functions"))
            self.assertEqual(f"lacks {word} ({what}): a trial form" in out, lacks)
            self.assertEqual("behind an instance" in out, lacks)
            self.assertNotIn(f"lacks {'IF3 ' if word == 'IF3H' else 'IF3H '}", out)
        # A driver without an accept string takes ISR1 alone: every compute token is missing.
        self.assertEqual(len(contract.missing(rows, None)), len(rows))
        code, out, _ = run(HERE, "--accept", ALL_DRIVER)
        self.assertEqual(code, 0, out)
        self.assertIn("accept: OK: the driver takes all", out)
        code, out, _ = run(HERE, "--accept", LITERALS_DRIVER)
        self.assertEqual(code, 1)
        self.assertIn("accept: lacks HD (image heap indices as data): the worker refuses those kernels by name", out)
        code, out, _ = run(HERE, "--accept", THREADS_DRIVER)
        self.assertEqual(code, 1)
        self.assertIn("accept: lacks LS (literal ranges past 1024 bytes): the worker refuses those kernels by name", out)
        code, out, _ = run(HERE, "g16g", "--accept", UNNAMED_DRIVER)
        self.assertEqual(code, 1)
        self.assertIn("g16g: lacks T1 (1024 threads per threadgroup at any register count): the worker keeps the "
                      "occupancy bound", out)
        self.assertIn("g16g: FAIL: the driver lacks 3 of the worker's", out)
        code, out, _ = run(HERE, "--accept", HANDLES_DRIVER.replace(" CL", ""))
        self.assertEqual(code, 1)
        self.assertIn("accept: lacks CL (the literal address range): the worker refuses those kernels by name", out)
        self.assertNotIn("lacks T1", out)

    def test_c2_pairing(self):
        # int-3.5-c2: the occupancy worker and a driver at 78de2801, which refuses those recipes at import.
        w = self.worker(OCCUPANCY_WORKER)
        source, rows = contract.worker_contract(w)
        self.assertEqual(source, "its shape (no compute.CONTRACT)")
        self.assertEqual([r[0] for r in rows], ["ISC1", "CH", "CL", "CF", "T1"])
        drivers = self.driver("g16g", OCCUPANCY_DRIVER)
        self.driver("g17s", OCCUPANCY_DRIVER)
        code, out, _ = run(w, "g16g", "g17s", "--driver", drivers)
        self.assertEqual(code, 1)
        for chip in ("g16g", "g17s"):
            self.assertIn(f"{chip}: lacks T1 (1024 threads per threadgroup at any register count): the worker sends "
                          "it to every driver whatever its accept record, and a driver that cannot take it refuses "
                          "those kernels at import", out)
            self.assertIn(f"{chip}: FAIL: the driver lacks 1 of the worker's 5 compute tokens (T1)", out)
        # A driver at ee45a6a8 takes them but does not say so: the check goes by the accept string.
        self.driver("g16g", UNNAMED_DRIVER)
        self.assertEqual(run(w, "g16g", "--driver", drivers)[0], 1)
        # The same worker with a driver that names T1, and the worker from before cf2cd30d with the c2 driver.
        self.driver("g16g", THREADS_DRIVER)
        self.assertEqual(run(w, "g16g", "--driver", drivers)[0], 0)
        bounded = self.worker(BOUNDED_WORKER, "bounded")
        code, out, _ = run(bounded, "g16g", "g17s", "--driver", drivers)
        self.assertEqual(code, 0, out)
        self.assertEqual([r[0] for r in contract.worker_contract(bounded)[1]], ["ISC1", "CH", "CL", "CF"])

    def test_one_chip_fails(self):
        drivers = self.driver("g15s", INSTANCE_DRIVER + " IF3 IB3G CP")
        self.driver("g17p", UNNAMED_DRIVER)
        code, out, _ = run(HERE, "g15s", "g17p", "--driver", drivers)
        self.assertEqual(code, 1)
        self.assertIn("g15s: OK", out)
        self.assertIn("g17p: lacks T1", out)
        self.assertNotIn("g15s: lacks", out)

    def test_driver_without_accept(self):
        drivers = self.driver("g16g", None)
        code, out, _ = run(HERE, "g16g", "--driver", drivers)
        self.assertEqual(code, 1)
        self.assertIn("g16g: no accept string", out)
        self.assertIn("g16g: lacks ISC1 (the compute recipe container): the worker refuses those kernels by name",
                      out)

    def test_unreadable(self):
        code, _, err = run(self.tmp, "--accept", THREADS_DRIVER)
        self.assertEqual(code, 2)
        self.assertIn("no native compiler worker", err)
        code, _, err = run(self.worker("X = 1\n"), "--accept", THREADS_DRIVER)
        self.assertEqual(code, 2)
        self.assertIn("predates the accept record", err)
        code, _, err = run(HERE, "g16g", "--driver", str(self.tmp / "missing-%s.so"))
        self.assertEqual(code, 2)
        self.assertIn("missing-g16g.so", err)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            contract.main([str(HERE), "--driver", "x-%s.so"])


if __name__ == "__main__":
    unittest.main()

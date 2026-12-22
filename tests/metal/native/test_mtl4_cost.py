"""The Metal 4 replay cost case (suite/cases/modern_mtl4_cost.py): its variants' wire, its timed waits and its
expected values. No Metal toolchain needed: libraries are stubbed."""
from pathlib import Path
from struct import unpack_from
import sys
import unittest
from unittest import mock

SUITE = Path(__file__).resolve().parent / "suite"
if str(SUITE) not in sys.path:
    sys.path.append(str(SUITE))

import case  # noqa: E402
import precheck  # noqa: E402
import wire  # noqa: E402
from test_residency import commands  # noqa: E402


class Mtl4Cost(unittest.TestCase):
    def setUp(self):
        stub = mock.patch.object(case, "compile_metal", lambda source, extra=(): b"MTLB stub")
        stub.start()
        self.addCleanup(stub.stop)
        from cases import modern_mtl4_cost
        self.m = modern_mtl4_cost
        self.c = self.m.mtl4_replay_cost()

    def test_every_commit_is_timed_under_its_variant(self):
        labels = []
        for _, op, body in precheck.records(self.c.encode()):
            if op == wire.P_WAIT:
                n, ms, length = unpack_from("<III", body)
                self.assertEqual((n, ms, len(body)), (1, 20000, 12 + length))
                labels.append(body[12:].decode())
        variants = ["serial_shared", "concurrent_shared", "concurrent_barrier", "serial_own"]
        want = [f"{size}.{v}.r{rep}" for rep in range(self.m.REPLAY_REPS) for size, *_ in self.m.REPLAY_SIZES
                for v in variants]
        self.assertEqual(labels, want)

    def test_variants_differ_only_in_encoder_kind_barriers_and_buffers(self):
        W = wire
        cbs = commands(self.c)
        per_rep = 4 * len(self.m.REPLAY_SIZES)
        self.assertEqual(len(cbs), per_rep * self.m.REPLAY_REPS)
        for i, (size, k, threads, iters) in enumerate(self.m.REPLAY_SIZES):
            serial_shared, concurrent_shared, concurrent_barrier, serial_own = cbs[4 * i:4 * i + 4]
            body = [W.C_CS_BUFFER, W.C_CS_BYTES, W.C_CS_DISPATCH] * k
            self.assertEqual(serial_shared, [W.C_CS_BEGIN, W.C_CS_PIPELINE] + body + [W.C_CS_END])
            self.assertEqual(concurrent_shared, serial_shared)
            self.assertEqual(serial_own, serial_shared)
            self.assertEqual(concurrent_barrier.count(W.C_CS_BARRIER), k - 1)
            self.assertEqual([x for x in concurrent_barrier if x != W.C_CS_BARRIER], serial_shared)

    def test_spin_matches_the_kernel_loop(self):
        for i, seed, iters in [(0, 0, 0), (5, 7, 1), (63, 0x10000, 16), (1023, 0x13ff00ff, 37)]:
            x = (i * 2654435761 + seed) & 0xFFFFFFFF
            for _ in range(iters):
                x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
            self.assertEqual(self.m.spin(i, seed, iters), x)

    def test_each_variant_writes_its_own_values(self):
        seeds = {self.m.seed(s, v, r, j) for s in range(2) for v in range(4) for r in range(self.m.REPLAY_REPS)
                 for j in range(256)}
        self.assertEqual(len(seeds), 2 * 4 * self.m.REPLAY_REPS * 256)


if __name__ == "__main__":
    unittest.main()

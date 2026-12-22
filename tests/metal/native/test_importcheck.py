"""suite/importcheck.py: the mesh threadgroup sizes a case draws each mesh pipeline with (one driver import per
size, as mtlvk's render/agx/mesh.rs), and the chip tag that ties an x86 driver build to the kit's driver."""
import os
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch
import sys
import tempfile
import unittest
from pathlib import Path
from struct import pack

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "suite")]
import importcheck  # noqa: E402
import wire  # noqa: E402


def case_file(name, records):
    data = b"S3D1" + pack("<II", 0, len(name)) + name.encode()
    return data + b"".join(pack("<II", op, len(body)) + body for op, body in records)


def mesh_rps(pid, object_function=0):
    return wire.MESH_RPS_NEW, pack("<QQQQ", pid, object_function, 1, 2)


def commit(*cmds):
    return wire.CB_COMMIT, pack("<QQII", 1, 2, len(cmds), 0) + b"".join(cmds)


class MeshDraws(unittest.TestCase):
    def draws(self, *records):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.s3d"
            path.write_bytes(case_file("c", records))
            return importcheck.mesh_draws(path)

    def test_each_distinct_size_per_pipeline(self):
        got = self.draws(
            mesh_rps(7), mesh_rps(9),
            commit(wire.cmd(wire.C_RE_PIPELINE, pack("<Q", 7)),
                   wire.cmd(wire.C_RE_DRAW_MESH_THREADGROUPS, pack("<9I", 4, 1, 1, 0, 0, 0, 8, 1, 1)),
                   wire.cmd(wire.C_RE_DRAW_MESH_THREADS, pack("<9I", 64, 1, 1, 0, 0, 0, 8, 1, 1)),
                   wire.cmd(wire.C_RE_DRAW_MESH_INDIRECT, pack("<QQ6I", 5, 16, 4, 1, 1, 4, 4, 1)),
                   wire.cmd(wire.C_RE_END)))
        # Without an object function the draw's object threads do not reach the import.
        self.assertEqual(got, {7: [((4, 4, 1), (0, 0, 0)), ((8, 1, 1), (0, 0, 0))], 9: []})

    def test_object_threads_of_an_object_pipeline(self):
        got = self.draws(
            mesh_rps(7, object_function=5),
            commit(wire.cmd(wire.C_RE_PIPELINE, pack("<Q", 7)),
                   wire.cmd(wire.C_RE_DRAW_MESH_THREADGROUPS, pack("<9I", 4, 1, 1, 32, 1, 1, 8, 1, 1))))
        self.assertEqual(got, {7: [((8, 1, 1), (32, 1, 1))]})

    def test_draws_follow_the_bound_pipeline(self):
        got = self.draws(
            mesh_rps(3),
            commit(wire.cmd(wire.C_RE_PIPELINE, pack("<Q", 11)),
                   wire.cmd(wire.C_RE_DRAW_MESH_THREADGROUPS, pack("<9I", 1, 1, 1, 0, 0, 0, 2, 2, 1)),
                   wire.cmd(wire.C_RE_PIPELINE, pack("<Q", 3)),
                   wire.cmd(wire.C_RE_DRAW_MESH_THREADGROUPS, pack("<9I", 1, 1, 1, 0, 0, 0, 32, 1, 1))))
        self.assertEqual(got, {3: [((32, 1, 1), (0, 0, 0))]})


class ReplyIdentity(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = SimpleNamespace(replies=self.path, tool="tool", icd="lib", shim="shim")
        self.run_import = self.enterContext(patch.object(importcheck, "run_import", return_value=(True, "ok")))

    def check(self, index, single=False, accept=b"OBJ1"):
        item = ("depth", "mesh", "frag", bytes([index]), "mesh", [((4, 1, 1), (0, 0, 0))])
        row, = importcheck.check(item, "g15s", self.args, accept, index, single)
        self.assertEqual(index, row["pipeline"])
        return row["ok"]

    @staticmethod
    def reply(index):
        return b"AGX1" + sha256(bytes([index]) + pack("<I", 4) + b"OBJ1").digest() + b"body"

    def test_distinct_pipelines_and_mismatched_replies(self):
        for i in range(2):
            (self.path / f"depth.{i}.reply").write_bytes(self.reply(i))
            self.assertTrue(self.check(i))
            self.assertEqual(self.run_import.call_args.args[4], self.reply(i))
        (self.path / "depth.1.reply").write_bytes(self.reply(0))
        self.assertFalse(self.check(1))
        self.assertFalse(self.check(0, accept=b"MCP"))
        self.assertEqual(self.run_import.call_count, 2)

    def test_unindexed_reply_only_for_single_pipeline(self):
        (self.path / "depth.reply").write_bytes(self.reply(0))
        self.assertFalse(self.check(0))
        self.assertTrue(self.check(0, single=True))
        self.run_import.assert_called_once()


class DriverTag(unittest.TestCase):
    def test_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "lib.so"
            lib.write_bytes(b"\0junk\0isim-chip AGX_CHIP_G16G\0isim-accept ISR1 MSH2\0")
            self.assertEqual(importcheck.driver_tag(lib), "AGX_CHIP_G16G")
            lib.write_bytes(b"\0no tag here\0")
            self.assertIsNone(importcheck.driver_tag(lib))


if __name__ == "__main__":
    unittest.main()

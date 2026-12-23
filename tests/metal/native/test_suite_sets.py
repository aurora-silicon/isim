"""The suite's two sets: the default one, and the extended one that every release build must pass as well."""
from concurrent.futures import ProcessPoolExecutor
import contextlib
import io
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SUITE = Path(__file__).resolve().parent / "suite"
sys.path[:0] = [str(SUITE)]
import build  # noqa: E402
import case  # noqa: E402

LINE = "native AGX dispatch refused: "
# What a refusal's line starts with.
LINES = (LINE, "dispatchThreadsPerTile: ", "unsupported vertex writable pointer (", "unsupported mesh ", "mesh outputs that are not imported: ",
         "a draw with Viewport ", "a draw under vertex amplification ", "an explicit imageblock of ", "draw: ",
         "a stage-in region set on the CPU, ",
         "unsupported fragment writable pointer (", "unsupported fragment cube texture write ", "a draw replayed for each view ", "object function that stores to memory",
         "the pass keeps its colours in memory, not in the tile", "isim_cmd_dispatch_tile (")


def built(at):
    """The name, check count and refusal line of case AT = (family, index), encoded without the toolchain."""
    family = build.load(at[0])
    with patch.object(case, "compile_metal", return_value=b"MTLB-fake"), patch.object(family, "made", return_value=b"MTLB-fake", create=True):
        c = family.CASES[at[1]]()
        c.encode()
    return c.name, len(c.checks), c.refused


class SetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.default = build.names(build.FAMILIES)
        cls.extended = build.names(build.EXTENDED)

    def test_no_name_is_in_both_sets(self):
        rows = self.default + self.extended
        self.assertEqual([f"{family}.{make.__name__}" for family, make, name in rows if name is None], [])
        names = [name for _, _, name in rows]
        self.assertEqual(sorted({name for name in names if names.count(name) > 1}), [])
        self.assertFalse(set(build.FAMILIES) & set(build.EXTENDED))

    def test_every_extended_case_has_checks(self):
        at = [(family, k) for family in build.EXTENDED for k in range(len(build.load(family).CASES))]
        with ProcessPoolExecutor(3) as pool:
            rows = list(pool.map(built, at))
        self.assertEqual([name for name, _, _ in rows], [name for _, _, name in self.extended])
        self.assertEqual([name for name, checks, _ in rows if not checks], [])
        self.assertTrue(all(line.startswith(LINES) and not line.endswith(": ") for _, _, line in rows if line))
        refused = [name for name, _, line in rows if line]
        self.assertEqual(refused, ["tile_refused_layers_struct", "tile_refused_layers_draw",
                                   "tile_refused_depth_barrier", "tile_refused_depth_draw", "tile_refused_stencil_barrier",
                                   "tile_refused_stencil_draw", "rt_box_nonopaque", "mesh_refused_point",
                                   "mesh_refused_layers", "mesh_refused_layer_clip",
                                   "mesh_refused_viewport_range", "viewport_refused_range",
                                   "amplify_refused_vertex_count", "amplify_refused_fragment_count", "amplify_refused_patch_id",
                                   "amplify_refused_mesh_id", "amplify_refused_mesh_count",
                                   "amplify_refused_mesh_fragment_id", "amplify_refused_mesh_fragment_count",
                                   "stores_texture_argument", "vertex_writes_discard", "vertex_writes_object_refused",
                                   *(f"replay_refused_{name}" for name in ("vertex", "argument", "patch", "mesh", "object",
                                                                           "zones_vertex", "zones_mesh")),
                                   "image_writes_cube", "image_writes_cube_array",
                                   "tile_samples_wait_resolve_refused_2x", "tile_samples_wait_resolve_refused_4x",
                                   "tile_samples_part_refused_4x", "tile_samples_whole_refused_4x",
                                   "tile_samples_partial_refused_2x", "tile_samples_partial_refused_4x",
                                   "tile_samples_sides_refused_2x", "tile_samples_three_refused_2x",
                                   "tile_area_near_refused_1x", "tile_area_size_refused_1x"])

    def test_the_sets_are_what_their_files_pin(self):
        for name, rows in (("default", self.default), ("extended", self.extended)):
            with self.subTest(name):
                pins = build.pinned(name)
                self.assertEqual([case for case, _ in pins], sorted(case for _, _, case in rows))
                words = {word for _, note in pins for word in note.split()}
                self.assertEqual({w for w in words if not re.fullmatch(r"unrun|(not|only)-g1[567][gps]", w)}, set())
                self.assertTrue(name == "extended" or not words)

    def test_the_cases_of_one_chip(self):
        # An M5 must refuse what the other chips draw (mesh.check_runs_once).
        # And only an M5 keeps more than 8 bytes a sample in tile memory when a multisampled pass goes on (tile.md); the
        # A18 Pro does not with two samples either. Nor do the others offer eight samples.
        resolve = "tile_samples_wait_resolve_"
        eight = {name for name, _ in build.pinned("extended") if name.endswith("_8x")}
        self.assertEqual(len(eight), 17)
        for chip in ("g15s", "g16g", "g17p"):
            two = {resolve + "2x", "tile_samples_wait_three_2x", "tile_samples_wait_three_open_2x"} if chip == "g17p" else {resolve + "refused_2x"}
            self.assertEqual(build.others(chip) - eight, {"vertex_writes_object_refused", resolve + "4x", *two})
            self.assertLess(eight, build.others(chip))
        self.assertEqual(build.others("g17s"), {"vertex_writes_object", "replay_refused_object", "rt_pairs_query", resolve + "refused_2x",
                                                resolve + "refused_4x"})
        self.assertEqual(build.others(), build.others("g17s") | build.others("g16g") | build.others("g17p"))
        self.assertEqual(len(self.default), 633)   # what M5 rows are compared by

    def main(self, *args):
        out = io.StringIO()
        with patch.object(sys, "argv", ["build.py", *args]), contextlib.redirect_stdout(out):
            self.assertEqual(build.main(), 0)
        return out.getvalue()

    def test_list(self):
        lines = self.main("--list", "--set", "extended").splitlines()
        self.assertEqual([line.split()[0] for line in lines], [name for _, _, name in self.extended])
        self.assertEqual({line.split()[0] for line in lines if "not yet run" in line}, build.UNRUN)

    def test_a_scene_to_refuse_is_no_case(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(case, "compile_metal", return_value=b"MTLB-fake"):
            self.main(tmp, "--family", "rt_box_instances", "--family", "rt_box_refused", "--only", "^rt_box_(nonopaque|nearest)$")
            files = {str(p.relative_to(tmp)) for p in Path(tmp).rglob("*") if p.is_file() and "apple" not in p.parts}
            self.assertEqual(files, {"cases/rt_box_nearest.s3d", "refused/rt_box_nonopaque.s3d", "refused/rt_box_nonopaque.txt",
                                     "manifest.json", "run.sh", "refused.sh"})
            self.assertNotIn("nonopaque", (Path(tmp) / "manifest.json").read_text())


class RefusedRunner(unittest.TestCase):
    def run_kit(self, script, scenes=1):
        """refused.sh's exit code over SCENES scenes, with SCRIPT for mtlvk."""
        with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX) as sock:
            kit = Path(tmp)
            sock.bind(str(kit / "s"))
            (kit / "refused").mkdir()
            for k in range(scenes):
                (kit / f"refused/a{k}.s3d").write_bytes(b"S3D1")
                (kit / f"refused/a{k}.txt").write_text(LINE + "why (a.b)\n")
            (kit / "mtlvk").write_text("#!/bin/bash\n" + script)
            (kit / "mtlvk").chmod(0o755)
            (kit / "refused.sh").write_bytes((SUITE / "refused.sh").read_bytes())
            sums = subprocess.run("sha256sum mtlvk refused.sh $(ls -d refused/*)", shell=True, cwd=kit, capture_output=True, check=True)
            (kit / "SHA256SUMS").write_bytes(sums.stdout)
            r = subprocess.run(["bash", "refused.sh", "g17s"], cwd=kit, capture_output=True, text=True,
                               env={"PATH": "/usr/bin:/bin", "ISIM_AGX_SOCKET": str(kit / "s")})
            return r.returncode

    def test_only_a_refusal_by_name_passes(self):
        kernel, line = "echo 'mtlvk: direct AGX kernel k'\n", f"echo 'metal2vulkan: {LINE}why (a.b)'\n"
        tile = "echo 'mtlvk: NATIVE REFUSAL: native AGX required, TILE_RPS_NEW 0x1 tile t failed: isim_import_render failed: "
        for what, script, want in (
                ("refused by name", kernel + line + "exit 1", 0),
                ("a tile function drawn", "echo 'mtlvk: direct AGX t/t (tile)'\n" + line + "exit 1", 0),
                ("a tile pipeline not imported", tile + "not imported: " + LINE + "why (a.b)'\nexit 1", 0),
                ("a tile pipeline the worker refused", tile + "the compiler refused it: " + LINE + "why (a.b)'\nexit 1", 0),
                ("a tile pipeline that failed", tile + "the compiler refused it: Exhausted: crashed'\nexit 1", 1),
                ("a render pipeline alone", "echo 'mtlvk: direct AGX v/f'\n" + line + "exit 1", 1),
                ("another reason", kernel + f"echo '{LINE}why (axb)'\nexit 1", 1),
                ("an answer", kernel + "echo 'mtlvk selftest: PASS'\nexit 0", 1),
                ("named, but answered", kernel + line + "echo 'mtlvk selftest: PASS'\nexit 0", 1),
                ("wrong output", kernel + "exit 1", 1),
                ("no kernel", line + "exit 1", 1),
                ("a time limit", kernel + line + "exit 124", 1),
                ("the second of two", kernel + line + "case $MTLVK_TEST_SUITE in *a1.s3d) exit 0;; esac\nexit 1", 1)):
            with self.subTest(what):
                self.assertEqual(self.run_kit(script, 2 if "second" in what else 1), want)
        self.assertEqual(self.run_kit("exit 1", scenes=0), 2)


if __name__ == "__main__":
    unittest.main()

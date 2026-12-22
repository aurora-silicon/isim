"""Tests for the 3D Metal pixel suite tooling in suite/ (no GPU, no Apple toolchain)."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction as Fr
import json
from pathlib import Path
import shutil
from struct import iter_unpack, pack, unpack_from
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SUITE = Path(__file__).resolve().parent / "suite"
if str(SUITE) not in sys.path:
    sys.path.append(str(SUITE))

import case  # noqa: E402
import formats  # noqa: E402
import precheck  # noqa: E402
import ref  # noqa: E402
import report  # noqa: E402
import wire  # noqa: E402


class Wire(unittest.TestCase):
    def test_render_pass_record_matches_mtlvk_layout(self):
        # 10 attachment records of 80 bytes (8 colour, depth, stencil) then w, h, layers, samples.
        c = wire.render_pass([wire.Attachment(tex=5)], 64, 32)
        kind, ln = unpack_from("<II", c)
        self.assertEqual((kind, ln), (wire.C_RENDER_PASS, 832))
        self.assertEqual(unpack_from("<Q", c, 8)[0], 5)
        self.assertEqual(unpack_from("<4Q", c, 8 + 800), (64, 32, 1, 1))

    def test_tile_pass_has_its_own_command_and_preserves_the_legacy_prefix(self):
        root = Path(__file__).resolve().parents[3]
        self.assertIn(f"VKMTL_C_RENDER_PASS_TILE = {wire.C_RENDER_PASS_TILE},",
                      (root / "host/metalhostd/vkmtl_proto.h").read_text())
        self.assertIn(f"pub const C_RENDER_PASS_TILE: u32 = {wire.C_RENDER_PASS_TILE};",
                      (root / "linux/mtlvk/src/proto.rs").read_text())
        colors = [wire.Attachment(tex=9)]
        old = wire.render_pass(colors, 80, 48)
        tile = wire.render_pass(colors, 80, 48, tile_size=(32, 16), imageblock_sample_length=8,
                                threadgroup_memory_length=1024)
        self.assertEqual(tile, pack("<II", wire.C_RENDER_PASS_TILE, 864) + old[8:] + pack("<4Q", 32, 16, 8, 1024))
        with self.assertRaises(ValueError):
            wire.render_pass(colors, 80, 48, tile_size=(0, 16))

    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_explicit_passes_encode_the_actual_draws_bindings_and_dispatch(self, _compile):
        from cases import modern_render as r, modern_tile_dispatch as t
        for make, dims, sample, memory, grid, output in (
                (r.imageblock_fragment, 16, 8, 0, 0, False),
                (r.tile_average, 16, 0, 4096, 16, False),
                (r.tile_imageblock_sum, 16, 8, 1024, 16, True),
                (t.tile_reduce_tgmem, 0, 0, 4096, 32, False),
                (t.tile_imageblock_explicit, 0, 4, 0, 32, True)):
            with self.subTest(case=make.__name__):
                c = make()
                self.assertFalse(c.requires_)
                cmds = ComputeImageblock.commands(c)
                self.assertEqual(cmds[0][0], wire.C_RENDER_PASS_TILE)
                self.assertEqual(unpack_from("<4Q", cmds[0][1], 832), (dims, dims, sample, memory))
                self.assertEqual(cmds[-1], (wire.C_RE_END, b""))
                self.assertIn(wire.C_RE_DRAW, [k for k, _ in cmds])
                self.assertEqual([b for k, b in cmds if k == wire.C_RE_TGMEM],
                                 [pack("<4I", wire.TILE_STAGE, 0, memory, 0)] if memory else [])
                self.assertEqual([b for k, b in cmds if k == wire.C_RE_DISPATCH_TILE],
                                 [pack("<2I", grid, grid)] if grid else [])
                if grid:
                    self.assertEqual(cmds[-2][0], wire.C_RE_DISPATCH_TILE)
                if output:
                    buf, = [unpack_from("<QQII", b) for k, b in cmds
                            if k == wire.C_RE_BUFFER and unpack_from("<I", b, 16)[0] == wire.TILE_STAGE]
                    check, = [b for _, op, b in precheck.records(c.encode()) if op == wire.P_CHECK_BUF]
                    self.assertEqual(buf, (unpack_from("<Q", check, 4 + unpack_from("<I", check)[0])[0], 0, wire.TILE_STAGE, 0))

    def test_rate_map_records_match_raster_rs(self):
        # modern-raster: RRM_NEW {u64 id, w, h, u32 layers 1, pad, u32 nh, nv, f32 rates} and C_RE_RATE_MAP {u64 id}
        b = wire.rate_map_new(7, 256, 64, [1.0, 0.25], [1.0])
        self.assertEqual(unpack_from("<3Q4I", b), (7, 256, 64, 1, 0, 2, 1))
        self.assertEqual(unpack_from("<3f", b, 40), (1.0, 0.25, 1.0))
        self.assertEqual(len(b), 52)
        self.assertEqual(unpack_from("<IIQ", wire.rate_map(7)), (wire.C_RE_RATE_MAP, 8, 7))
        self.assertEqual((wire.RRM_NEW, wire.C_RE_RATE_MAP), (90, 110))

    def test_spec_is_64_bytes(self):
        self.assertEqual(len(wire.spec(wire.UNSIGNED, 1, 4, 64)), 64)
        self.assertEqual(len(wire.spec(wire.FIELDS, 0, 4, 64, 0.0, [(0, 10), (10, 10), (20, 10), (30, 2)])), 64)


class TileEdges(unittest.TestCase):
    @patch.object(case, "compile_metal", return_value=b"metal")
    def test_tile_barrier_exchange(self, _compile):
        from cases.tile_barrier import exchange
        c = exchange()
        self.assertEqual((c.w, c.h), (64, 48))
        self.assertEqual(c.checks, ["written", "exchanged", "color"])
        records = [r for op, r in c.records if op == wire.P_CHECK_BUF]
        self.assertEqual(len(records), 2)
        for plane, record in enumerate(records):
            start = len(wire.text(c.checks[plane]))
            self.assertEqual(record[start + 8:start + 24], pack("<QQ", plane * 96 * 96 * 4, 96 * 96 * 4))
            grid = [word for word, in iter_unpack("<I", record[start + 24 + 64:])]
            self.assertEqual(len(grid), 96 * 96)
            self.assertEqual(grid.count(0xa5a5a5a5), 5120)
            for y in range(96):
                for x in range(96):
                    expected = 0xa5a5a5a5
                    if x < 64 and y < 64:
                        # Reverse both axes within this tile, never across a tile boundary.
                        px, py = (x, y) if not plane else (x + 31 - 2 * (x % 32), y + 31 - 2 * (y % 32))
                        expected = 1 + px + (py << 16)
                    self.assertEqual(grid[y * 96 + x], expected)
        # A visible lane consumes the last padded word lost by triangle clipping.
        self.assertEqual(grid[32 * 96 + 32], 64 + (63 << 16))

    @patch.object(case, "compile_metal", return_value=b"metal")
    def test_tile_local_probes(self, _compile):
        from cases import tile_local
        words = {}
        for make in tile_local.CASES:
            c = make()
            for name, record in zip(c.checks, (r for op, r in c.records if op == wire.P_CHECK_BUF)):
                words[c.name, name] = [w for w, in iter_unpack("<I", record[len(wire.text(name)) + 24 + 64:])]
        self.assertEqual(len(words), 10)
        for (name, check), grid in words.items():
            with self.subTest(case=name, check=check):
                self.assertEqual(len(grid), 4096)
                self.assertNotIn(tile_local.GUARD, grid)
                self.assertNotIn(0, grid)
                # Each word names one thread of one tile; the drawn colours name one 8x8 block.
                self.assertEqual(len(set(grid)), 64 if check == "before" else 4096)
        # Thread 0 of the last tile gets the last thread's word, never another tile's.
        self.assertEqual(words["tile_local_exchange", "exchanged"][48 * 64 + 48], 0x10000 + (0x303 << 20) % 2**32 + 255)
        self.assertEqual(words["tile_local_full", "exchanged"][32 * 64 + 32], 0x10000 + (0x101 << 20) + 1023)
        self.assertEqual(words["tile_local_partial", "exchanged"], words["tile_local_full", "exchanged"])
        self.assertEqual(words["tile_local_barrier", "exchanged"][0], 0x10000 + 31 * 64 + 31)

    @patch.object(case, "compile_metal", return_value=b"metal")
    def test_tile_load_probes(self, _compile):
        # A pass that takes another's pixels or words must be wrong, so no two passes expect the same.
        from cases import tile_load
        images = dict(tile_load_steps=1, tile_load_back=2, tile_load_chain=5)
        for make in tile_load.CASES:
            c = make()
            with self.subTest(case=c.name):
                colors = [r[-4 * tile_load.SIDE ** 2:] for op, r in c.records if op == wire.P_CHECK_TEX]
                self.assertEqual(len(colors), images.get(c.name, tile_load.PASSES))
                if c.name != "tile_load_sum":       # five coverages, and its words tell the passes apart
                    self.assertEqual(len(set(colors)), len(colors))
                chunks = []
                for name in (n for n in c.checks if not n.startswith("color")):
                    record, = (r for op, r in c.records if op == wire.P_CHECK_BUF and r.startswith(wire.text(name)))
                    size, = unpack_from("<Q", record, len(wire.text(name)) + 16)
                    data = record[-size:]
                    self.assertNotIn(tile_load.GUARD, {w for w, in iter_unpack("<I", data)})
                    n = {"tile_load_inflight": 5, "tile_load_back": 12}.get(c.name, tile_load.PASSES)
                    chunks += [data[i:i + size // n] for i in range(0, size, size // n)]
                if c.name == "tile_load_back":      # each pass finds its threadgroup memory zero
                    self.assertEqual([i for i, d in enumerate(chunks) if not any(d)], [0, 6])
                    del chunks[6]
                self.assertEqual(len(set(chunks)), len(chunks))
                commits = [1 if op == wire.CB_COMMIT else -unpack_from("<I", r)[0] for op, r in c.records
                           if op in (wire.CB_COMMIT, wire.P_WAIT)]
                self.assertEqual(commits, [1, 1, -2] * 2 if c.cbs == 4 else [1, -1])

    @patch.object(case, "compile_metal", return_value=b"metal")
    def test_tile_load_alpha_is_the_shaders(self, _compile):
        # No round leaves p.x, below 2 in two columns; any round leaves a fraction. Block (0, 0) of pass 0 runs none,
        # as do 16 of every pass's 512, one of them in the first column.
        from cases import tile_load
        self.assertEqual([tile_load.spun(x, 0, 0) for x in range(10)], [1.0] * 2 + [0.0] * 6 + [1.0] * 2)
        self.assertEqual(sum(1 - tile_load.spun(x, y, 7) for x in range(128) for y in range(128)), 16 * 32 - 8)

    @patch.object(case, "compile_metal", return_value=b"metal")
    def test_tile_end_probes(self, _compile):
        from cases import tile_end
        with patch.object(tile_end, "PASSES", 3):
            made = [make() for make in tile_end.CASES]
        self.assertEqual(len({c.name for c in made}), 14)
        for c in made:
            with self.subTest(case=c.name):
                self.assertEqual(c.cbs, 2)
                colors = [r[-4 * tile_end.SIDE ** 2:] for op, r in c.records if op == wire.P_CHECK_TEX]
                self.assertEqual(len(colors), 8 if c.name == "tile_end_load_store" else 4)
                # A pass that ends with another's colours, or with none, is wrong.
                self.assertEqual(len(set(colors)), len(colors))
                self.assertNotIn(bytes(len(colors[0])), colors)
                if c.name not in ("tile_end_load_store", "tile_end_turn", "tile_end_mark"):
                    self.assertEqual(sum(op == wire.P_CHECK_BUF for op, _ in c.records),
                                     4 if c.name.startswith("tile_end_word_") else 2)

    def test_a_check_before_the_first_command_buffer_is_refused(self):
        def checked(c, kind):
            if kind == "texture":
                c.check("color", c.texture("BGRA8Unorm"), "BGRA8Unorm", ref.Image(64, 64, (0.0, 0.0, 0.0, 0.0)))
            else:
                c.check_buffer("words", c.buffer(bytes(4)), 0, bytes(4), wire.spec(wire.UNSIGNED, 4, 4, 4))
        for kind in ("texture", "buffer"):
            with self.subTest(kind=kind):
                early, late, none = (case.Case("early", "modern", "") for _ in range(3))
                checked(early, kind)
                early.commit(wire.end())
                with self.assertRaisesRegex(ValueError, "before the case's first command buffer"):
                    early.encode()
                late.commit(wire.end())
                checked(late, kind)
                late.encode()
                checked(none, kind)         # it has no command buffer: what an upload left
                none.encode()

    @patch.object(case, "compile_metal", return_value=b"metal")
    def test_partial_grid_reference(self, _compile):
        from cases.tile_edges import CASES
        for make in CASES[:3]:
            c = make()
            self.assertEqual(c.checks, ["grid", "color"])
            [(op, record)] = [r for r in c.records if r[0] == wire.P_CHECK_BUF]
            start = len(wire.text("grid")) + 24 + 64
            grid = list(i for i, in iter_unpack("<I", record[start:]))
            self.assertEqual(len(grid), 96 * 96)
            self.assertEqual(grid[48 * 96], 1 + (48 << 16))
            self.assertEqual(grid[63 * 96 + 63], 64 + (63 << 16))
            self.assertEqual(sum(w != 0xa5a5a5a5 for w in grid), 4096)
            self.assertEqual(grid[64], 0xa5a5a5a5)
            self.assertEqual(grid[64 * 96], 0xa5a5a5a5)


class Reference(unittest.TestCase):
    def test_inside_marks_centres_on_edges_ambiguous(self):
        tri = [(0, 0), (4, 0), (0, 4)]
        self.assertEqual(ref.inside(tri, (Fr(1, 2), Fr(1, 2))), 1)
        self.assertIsNone(ref.inside(tri, (Fr(2), Fr(2))))
        self.assertEqual(ref.inside(tri, (Fr(7, 2), Fr(7, 2))), 0)
        self.assertEqual(ref.inside(list(reversed(tri)), (Fr(1, 2), Fr(1, 2))), 1)

    def test_clockwise_on_screen_is_front(self):
        self.assertTrue(ref.front_facing([(0, 0), (4, 0), (0, 4)]))
        self.assertFalse(ref.front_facing([(0, 0), (0, 4), (4, 0)]))

    def test_sample_positions_lie_inside_the_pixel(self):
        for n, pos in ref.SAMPLES.items():
            self.assertEqual(len(pos), n)
            self.assertTrue(all(0 < x < 1 and 0 < y < 1 for x, y in pos))


class Formats(unittest.TestCase):
    def test_bgra8_byte_order(self):
        self.assertEqual(formats.store(formats.FORMATS["BGRA8Unorm"], (1, 0.2, 0, 1)), bytes([0, 51, 255, 255]))

    def test_packed_formats_are_lsb_first(self):
        self.assertEqual(formats.store(formats.FORMATS["B5G6R5Unorm"], (1, 0, 0, 1)), pack("<H", 0x1f << 11))
        self.assertEqual(formats.store(formats.FORMATS["RGB10A2Unorm"], (1, 0, 0, 0)), pack("<I", 0x3ff))
        self.assertEqual(formats.store(formats.FORMATS["BGR10A2Unorm"], (0, 0, 1, 0)), pack("<I", 0x3ff))

    def test_srgb_endpoints(self):
        self.assertEqual(formats.srgb_encode(0.0), 0.0)
        self.assertAlmostEqual(formats.srgb_encode(1.0), 1.0)
        self.assertAlmostEqual(formats.srgb_encode(0.5), 0.735357, places=5)


class Stream(unittest.TestCase):
    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_static_instance_builds_and_bindings(self, _compile):
        from cases.modern_geometry import rt_instances
        from cases.modern_rt import intersect_instances

        for make, expected in ((rt_instances, (3, 0, 64, 0, 2)), (intersect_instances, (2, 64, 80, 1, 1))):
            with self.subTest(case=make.__name__):
                blases, tlas, bindings = [], [], []
                for _, op, body in precheck.records(make().encode()):
                    self.assertNotEqual(op, wire.P_REQUIRE)
                    if op != wire.CB_COMMIT:
                        continue
                    pos = 24
                    while pos < len(body):
                        cmd, size = unpack_from("<2I", body, pos)
                        pos += 8
                        payload = body[pos:pos + size]
                        pos += size
                        if cmd == wire.C_CS_AS:
                            bindings.append(unpack_from("<QI", payload))
                        elif cmd == wire.C_AS_BUILD:
                            dst, = unpack_from("<Q", payload)
                            kind, _, count, reserved = unpack_from("<4I", payload, 24)
                            if kind == 1:
                                blases.append(dst)
                                continue
                            self.assertEqual((kind, reserved), (3, 0))
                            offset, stride, ty, n = unpack_from("<2Q2I", payload, 48)
                            self.assertEqual((count, offset, stride, ty, n), expected)
                            self.assertEqual(payload[72:], pack(f"<{n}Q", *blases))
                            tlas.append(dst)
                    self.assertEqual(pos, len(body))
                self.assertEqual(len(tlas), 1)
                self.assertEqual(bindings, [(tlas[0], 0)])

    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_intersection_tables_use_linked_pipeline_handles(self, _compile):
        from cases.modern_geometry import rt_custom_intersection, rt_opaque_anyhit_mask
        from cases.modern_rt import intersect_boxes

        for make, count, buffers, kinds in ((intersect_boxes, 1, [0], [2]),
                                             (rt_custom_intersection, 2, [0, 1, 2], [2]),
                                             (rt_opaque_anyhit_mask, 1, [], [1, 1, 3])):
            with self.subTest(case=make.__name__):
                c = make()
                functions = [i for i, (_, stage, _, _) in c.functions.items() if stage == "intersection"]
                kernel, = [i for i, (_, stage, _, _) in c.functions.items() if stage == "kernel"]
                self.assertEqual(len(functions), count)
                requests = {}
                commands = []
                for _, op, body in precheck.records(c.encode()):
                    self.assertNotIn(op, (wire.P_REQUIRE, wire.CPS_NEW))
                    requests.setdefault(op, []).append(body)
                    if op == wire.CB_COMMIT:
                        pos = 24
                        while pos < len(body):
                            cmd, size = unpack_from("<II", body, pos)
                            pos += 8
                            commands.append((cmd, body[pos:pos + size]))
                            pos += size
                        self.assertEqual(pos, len(body))
                pipeline, = requests[wire.CPS_NEW_LINKED]
                pso, = unpack_from("<Q", pipeline)
                self.assertEqual(pipeline, pack(f"<QQIII{count}Q", pso, kernel, 0, 0, count, *functions))
                new, = requests[wire.IFT_NEW]
                table, = unpack_from("<Q", new)
                self.assertEqual(new, pack("<QQII", table, pso, count, 0))
                self.assertEqual(requests[wire.IFT_SET], [pack(f"<QII{count}Q", table, 0, count, *functions)])
                slots = []
                for binding in requests.get(wire.IFT_SET_BUFFER, []):
                    tid, buf, off, index, pad = unpack_from("<QQQII", binding)
                    self.assertTrue(buf)
                    self.assertEqual((tid, off, pad), (table, 0, 0))
                    slots.append(index)
                self.assertEqual(slots, buffers)
                self.assertEqual([unpack_from("<I", b, 24)[0] for op, b in commands if op == wire.C_AS_BUILD],
                                 kinds)
                self.assertEqual([b for op, b in commands if op == wire.C_CS_IFT], [pack("<QI", table, 1)])
                self.assertEqual([b for op, b in commands if op == wire.C_CS_PIPELINE], [pack("<Q", pso)])
                self.assertEqual(sum(op == wire.C_CS_DISPATCH for op, _ in commands), 1)

    def test_case_encodes_and_parses_back(self):
        c = case.Case("unit_stream", "unit", "encode/parse round trip", 4, 2)
        t = c.texture("BGRA8Unorm")
        img = ref.Image(4, 2, (0, 0, 0, 1))
        img[1, 1] = None
        c.check("color", t, "BGRA8Unorm", img)
        recs = list(precheck.records(c.encode()))
        self.assertTrue(all(name == "unit_stream" for name, _, _ in recs))
        ops = [op for _, op, _ in recs]
        self.assertEqual(ops, [wire.QUEUE_NEW, wire.TEX_NEW, wire.P_CHECK_TEX])
        body = recs[-1][2]
        self.assertEqual(body[-8:], bytes([1, 1, 1, 1, 1, 0, 1, 1]))   # care mask: pixel (1,1) ignored

    def test_check_labels_are_wire_labels(self):
        c = case.Case("unit_label", "unit", "mtlvk reads check labels as [A-Za-z0-9_.-]+", 2, 2)
        t = c.texture("BGRA8Unorm")
        with self.assertRaisesRegex(ValueError, "letters, digits"):
            c.check("two words", t, "BGRA8Unorm", ref.Image(2, 2, (0, 0, 0, 1)))
        with self.assertRaisesRegex(ValueError, "letters, digits"):
            c.check_buffer("bfloat bits", 7, 0, b"\0\0", b"")
        c.check("color0.rgb", t, "BGRA8Unorm", ref.Image(2, 2, (0, 0, 0, 1)))

    def test_native_refusal_lines_count_as_refusals(self):
        log = ("mtlvk: NATIVE REFUSAL: render pipeline s3d_mrt_count_8_vs0/s3d_mrt_count_8_fs0: unsupported native MRT"
               " layout\nsuite: mrt_count_8 color0 (0,0): expected [1.0] got [0.0]\n"
               "suite: mrt_count_8 color0: MISMATCH 4 of 4 pixels within (0,0)..(1,1) tolerance 0\n")
        stage, reason, details = report.parse_log(log, [])
        self.assertEqual(stage, "runtime")
        self.assertIn("unsupported native MRT layout", reason)
        self.assertNotIn("s3d_", reason)
        self.assertTrue(any(d.startswith("native refusal (1)") for d in details))
        self.assertFalse(report.native_pass(log + "suite: mrt_count_8: 1 render pipelines\nmtlvk selftest: PASS\n"
                                            "lowered 0 \n"))

    def test_precheck_per_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp, "pre-old"), Path(tmp, "pre-new")
            for d, why in ((old, "old reason"), (new, "new reason")):
                d.mkdir()
                for chip in ("g15s", "g17p"):
                    (d / f"precheck-{chip}.json").write_text(json.dumps([dict(
                        case="c", kind="render", vertex="v", fragment="f", ok=False, header="", reason=why)]))
            default, rows = report.load_prechecks([str(new), f"g15s={old}"])
            self.assertEqual(default, new)
            self.assertEqual(rows["c"]["g15s"][0]["reason"], "old reason")
            self.assertEqual(rows["c"]["g15s"][0]["_src"], "pre-old")
            self.assertEqual(rows["c"]["g17p"][0]["reason"], "new reason")

    def test_precheck_sends_the_driver_accept_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp, "libvulkan_aurora-g17p.so")
            lib.write_bytes(b"\x7fELF\0hk fs sample variant v2\0isim-accept ISR1 ISR2 01 10 11 12 20\0d44d")
            self.assertEqual(precheck.driver_accept(lib), b"ISR1 ISR2 01 10 11 12 20")
            lib.write_bytes(b"\x7fELF\0no record\0")
            self.assertIsNone(precheck.driver_accept(lib))

    def test_case_logs_lose_their_control_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp, "modern_rt_intersect_boxes.log")
            log.write_bytes(b"mtlvk selftest: FAIL: modern_rt_intersect_boxes: step 6 op 0x32: refused \0\0\0\x07name\n\tok\n")
            self.assertEqual(report.read_log(log),
                             "mtlvk selftest: FAIL: modern_rt_intersect_boxes: step 6 op 0x32: refused name\n\tok\n")
            self.assertEqual(report.read_log(Path(tmp, "missing.log")), "")

    def test_plain_failures_get_a_cause_and_an_owner(self):
        self.assertEqual(report.owner("modern_rog_buffer_ordered"), "modern-tile")
        self.assertEqual(report.owner("msaa_sample_mask_2x"), "render, child (i) plain path")
        self.assertEqual(report.owner("msaa_resolve_2x"), "render")
        self.assertEqual(report.owner("modern_vft_kernel"), "modern-ftab")
        self.assertEqual(report.owner("modern_rt_instances"), "modern-rt")
        self.assertEqual(report.owner("modern_object_payload_amplify"), "modern-mesh")
        self.assertEqual(report.owner("modern_dylib_kernel"), "compute")
        self.assertEqual(report.owner("msaa_a2c_4x"), "render, child (d)")
        self.assertEqual(report.owner("modern_tess_triangle"), "modern-tess")
        self.assertEqual(report.owner("modern_address_two_hops"), "modern-mtl4")
        self.assertEqual(report.owner("scenes_shadow_map"), "render, child (d)")
        self.assertIn("vertex amplification", report.expected_plain_gap("modern_amplification_layers"))
        self.assertIn("ray-query", report.expected_plain_gap("modern_rt_intersect_closest"))
        self.assertIsNone(report.expected_plain_gap("msaa_sample_mask_2x"))
        # GPU-encoded indirect command buffers run on the plain build too (metal2vulkan's records, icbm2v.rs)
        self.assertIsNone(report.expected_plain_gap("modern_icb_render_gpu"))
        self.assertIsNone(report.expected_plain_gap("modern_icb_compute_gpu_threads"))
        self.assertIsNone(report.expected_plain_gap("modern_icb_render_cpu"))
        self.assertEqual(report.plain_cause("compiler", "op 0x11: compute pipeline failed", "modern_rt_instances"),
                         report.PLAIN_CAUSES[1])
        self.assertEqual(report.plain_cause("wire", "requires x (no wire op yet)"), report.PLAIN_CAUSES[0])
        self.assertEqual(report.plain_cause("runtime", "x: step 9 op 0x13: no render pipeline state 0x109"),
                         report.PLAIN_CAUSES[2])
        self.assertEqual(report.plain_cause("pixels", "pixel mismatch in resolve_partial"), report.PLAIN_CAUSES[3])
        self.assertEqual(report.plain_cause("runtime", "no render pipeline state 0x107", "modern_imageblock_fragment"),
                         report.PLAIN_CAUSES[1])
        # raster order groups run on the translation build at one sample (Borealis' sample interlock)
        for name in ("modern_rog_buffer_ordered", "modern_rog_texture_ordered"):
            self.assertIsNone(report.expected_plain_gap(name), name)
        self.assertEqual(report.plain_cause("runtime", "no render pipeline state 0x107", "modern_rog_buffer_ordered"),
                         report.PLAIN_CAUSES[2])

    def test_check_refuses_an_all_dont_care_image(self):
        c = case.Case("unit_empty", "unit", "nothing to check", 2, 2)
        t = c.texture("BGRA8Unorm")
        with self.assertRaises(ValueError):
            c.check("color", t, "BGRA8Unorm", ref.Image(2, 2, None))

    def test_compute_precheck_request_matches_cps_new(self):
        lib = b"MTLB-fake"
        name = b"k0"
        func = pack("<QQII", 2, 1, len(name), 2) + name
        func += pack("<4I", 3, wire.DT["UInt"], 4, 0) + pack("<I", 7)
        func += pack("<4I", 0xffffffff, wire.DT["Bool"], 1, 4) + b"flag" + b"\x01"
        recs = [(wire.LIB_NEW, pack("<QQ", 1, len(lib)) + lib), (wire.FUNC_NEW, func),
                (wire.CPS_NEW, pack("<QQII", 9, 2, 256, 1))]
        data = b"S3D1" + pack("<I", 1) + wire.text("unit_cs") + b"".join(pack("<II", op, len(b)) + b for op, b in recs)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "unit_cs.s3d"
            path.write_bytes(data)
            (item,) = precheck.requests(path)
        case_name, kernel, frag, req, header = item
        self.assertEqual((case_name, kernel, frag), ("unit_cs", "k0", None))
        self.assertEqual(header, "compute 256 multiple true constants 2")
        n = unpack_from("<I", req)[0]
        self.assertTrue(req[4:4 + n].decode().endswith(
            "constants FunctionConstantValues { by_index: {3: FunctionConstantValue { ty: UInt, bytes: [7, 0, 0, 0] }}, "
            'by_name: {"flag": FunctionConstantValue { ty: Bool, bytes: [1] }} }\ncompute: k0\n'))
        m = unpack_from("<I", req, 4 + n)[0]
        state = req[8 + n:8 + n + m].decode()
        self.assertEqual(state, '{"constants":[{"index":3,"type":%d,"value":"07000000"},'
                                '{"name":"flag","type":%d,"value":"01"}]}' % (wire.DT["UInt"], wire.DT["Bool"]))
        self.assertEqual(req[8 + n + m:], pack("<I", len(lib)) + lib + pack("<I", 0))

    def test_render_precheck_request_carries_fragment_linked_functions(self):
        # ftab.rs fragment_linked_request: a frag_linked: line after frag:, and the linked functions' libraries
        # other than the fragment's, each once in first use order, after the fragment library in its record.
        libs = {1: b"MTLB-vert", 2: b"MTLB-frag", 3: b"MTLB-vis-a", 4: b"MTLB-vis-b"}
        funcs = {11: (1, b"v0"), 12: (2, b"f0"), 13: (3, b"a0"), 14: (2, b"own0"), 15: (4, b"b0"), 16: (3, b"a1")}
        recs = [(wire.LIB_NEW, pack("<QQ", lid, len(lb)) + lb) for lid, lb in libs.items()]
        recs += [(wire.FUNC_NEW, pack("<QQII", fid, lid, len(nm), 0) + nm) for fid, (lid, nm) in funcs.items()]
        rps = pack("<QQQ", 9, 11, 12) + bytes(40 * 8) + pack("<10I", 0, 0, 1, 0, 0, 1, 0, 0, 0, 0)
        recs += [(wire.RPS_LINKED, pack("<II", wire.FRAGMENT, 4) + pack("<4Q", 13, 14, 15, 16)), (wire.RPS_NEW, rps),
                 (wire.RPS_NEW, pack("<QQQ", 10, 11, 12) + rps[24:])]
        data = b"S3D1" + pack("<I", 1) + wire.text("unit_rs") + b"".join(pack("<II", op, len(b)) + b for op, b in recs)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "unit_rs.s3d"
            path.write_bytes(data)
            linked, plain = precheck.requests(path)
        n = unpack_from("<I", linked[3])[0]
        self.assertTrue(linked[3][4:4 + n].decode().endswith("\nvert: v0\nfrag: f0\nfrag_linked: a0 own0 b0 a1\n"))
        m = unpack_from("<I", linked[3], 4 + n)[0]
        stages = linked[3][8 + n + m:]
        frag = libs[2] + libs[3] + libs[4]
        self.assertEqual(stages, pack("<I", len(libs[1])) + libs[1] + pack("<I", len(frag)) + frag)
        # RPS_NEW takes the functions: the next pipeline has none
        n = unpack_from("<I", plain[3])[0]
        self.assertTrue(plain[3][4:4 + n].decode().endswith("\nfrag: f0\n"))
        self.assertTrue(plain[3].endswith(pack("<I", len(libs[2])) + libs[2]))

    def test_case_records_fragment_function_tables(self):
        c = case.Case("unit_ftab", "unit", "fragment linked functions and their table", 4, 4)
        for fid, (nm, stage) in {1: ("v0", "vertex"), 2: ("f0", "fragment"), 3: ("a0", "visible"),
                                 4: ("b0", "visible")}.items():
            c.functions[fid] = (nm, stage, "", ())
        pid = c.pipeline(1, 2, ["BGRA8Unorm"], fragment_linked=[3, 4])
        tid = c.function_table(pid, [3, 4], stage=wire.FRAGMENT)
        ops = [op for op, _ in c.records]
        self.assertEqual(ops[-4:], [wire.RPS_LINKED, wire.RPS_NEW, wire.VFT_NEW_RENDER, wire.VFT_SET])
        self.assertEqual(c.records[-4][1], pack("<IIQQ", wire.FRAGMENT, 2, 3, 4))
        self.assertEqual(c.records[-2][1], pack("<QQII", tid, pid, wire.FRAGMENT, 2))
        self.assertEqual(c.records[-1][1], pack("<QIIQQ", tid, 0, 2, 3, 4))
        self.assertEqual(wire.re_vft(1, tid), pack("<IIQII", wire.C_RE_VFT, 16, tid, wire.FRAGMENT, 1))
        with self.assertRaises(ValueError):
            c.pipeline(1, 0, ["BGRA8Unorm"], fragment_linked=[3])

    def test_mesh_precheck_request_matches_mesh_rps_new(self):
        """An object pipeline's request as conn/mesh.rs mesh_rps_new sends it: the object name and limits after
        the fragment function, its constants in the state, the mesh then the object library in record 3."""
        libs = {1: b"MTLB-mesh", 2: b"MTLB-frag", 3: b"MTLB-object"}
        recs = [(wire.LIB_NEW, pack("<QQ", lid, len(lib)) + lib) for lid, lib in libs.items()]
        for fid, lib, fname in ((11, 1, b"ms"), (12, 2, b"fs"), (13, 3, b"os")):
            recs.append((wire.FUNC_NEW, pack("<QQII", fid, lib, len(fname), 0) + fname))
        color = pack("<10I", 80, 0, 1, 0, 0, 1, 0, 0, 15, 0)
        head = color + bytes(40 * 7) + pack("<6I", 0, 0, 1, 0, 0, 1)
        recs.append((wire.MESH_RPS_NEW, pack("<QQQQ", 9, 13, 11, 12) + head + pack("<4I", 4, 8, 16, 80)))
        recs.append((wire.MESH_RPS_NEW, pack("<QQQQ", 10, 0, 11, 12) + head + pack("<4I", 0, 8, 0, 0)))
        data = b"S3D1" + pack("<I", 1) + wire.text("unit_ms") + b"".join(pack("<II", op, len(b)) + b for op, b in recs)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "unit_ms.s3d"
            path.write_bytes(data)
            obj, plain = precheck.requests(path)
        reqs = []
        for item in (obj, plain):
            self.assertEqual(item[:3], ("unit_ms", "ms", "fs"))
            req, parts = item[3], []
            while req:
                n = unpack_from("<I", req)[0]
                parts.append(req[4:4 + n])
                req = req[4 + n:]
            reqs.append(parts)
        (text, state, mesh_lib, frag_lib), (text0, state0, mesh_lib0, frag_lib0) = reqs
        self.assertTrue(text.decode().endswith("mesh: ms\nfrag: fs\nobj: os\nobject threads 4 payload 80 grid 16\n"))
        self.assertEqual(text.decode(), text0.decode() + "obj: os\nobject threads 4 payload 80 grid 16\n")
        self.assertEqual(state.decode(), state0.decode() + precheck.EMPTY + "\n")
        self.assertEqual(mesh_lib, b"MOL1" + pack("<I", len(libs[1])) + libs[1] + libs[3])
        self.assertEqual((mesh_lib0, frag_lib, frag_lib0), (libs[1], libs[2], libs[2]))

    def test_precheck_writes_function_constants_like_mtlvk(self):
        # conn.rs rps_new writes the stages' FunctionConstantValues with the derived Debug (two BTreeMaps), and the
        # worker specialises each stage with those values: an elided form makes it refuse function-constant cases.
        self.assertEqual(precheck.constants_debug([]), precheck.EMPTY)
        dbg = precheck.constants_debug([(2, "", wire.DT["Int"], pack("<i", -1)), (0, "", wire.DT["Float"], pack("<f", 1)),
                                        (0xffffffff, "zeta", wire.DT["Bool"], b"\x00"),
                                        (0xffffffff, "alpha", wire.DT["UShort"], pack("<H", 5))])
        self.assertEqual(dbg, "FunctionConstantValues { by_index: {"
                              "0: FunctionConstantValue { ty: Float, bytes: [0, 0, 128, 63] }, "
                              "2: FunctionConstantValue { ty: Int, bytes: [255, 255, 255, 255] }}, by_name: {"
                              '"alpha": FunctionConstantValue { ty: UShort, bytes: [5, 0] }, '
                              '"zeta": FunctionConstantValue { ty: Bool, bytes: [0] }} }')

    def test_repro_decodes_api_samplers(self):
        import repro
        c = case.Case("unit_sampler", "unit", "sampler decode", 2, 2)
        c.sampler(address="ClampToBorderColor", border="OpaqueBlack", normalized=False, compare="LessEqual")
        c.check("color", c.texture("BGRA8Unorm"), "BGRA8Unorm", ref.Image(2, 2, (0, 0, 0, 1)))
        (line,) = repro.samplers(c.encode())
        self.assertIn("address ClampToBorderColor/ClampToBorderColor/ClampToBorderColor border OpaqueBlack", line)
        self.assertIn("normalizedCoordinates NO", line)
        self.assertTrue(line.endswith("compareFunction LessEqual"))

    def test_flatten(self):
        self.assertEqual(list(case.flatten([b"a", [b"b", [b"c"]], b"d"])), [b"a", b"b", b"c", b"d"])


class CubeArrays(unittest.TestCase):
    """textures_cube_array_*: the copy record and a few expected pixels, worked out by hand from the texel codes."""

    @staticmethod
    def checks(make):
        """{label: (x, y, w, h, level, slice, tolerance, pixel bytes)} of a case's CHECK_TEX records."""
        with patch.object(case, "compile_metal", return_value=b"MTLB-fake"):
            data = make().encode()
        out = {}
        for _, op, body in precheck.records(data):
            if op != wire.P_CHECK_TEX:
                continue
            n = unpack_from("<I", body)[0]
            label, pos = body[4:4 + n].decode(), 4 + n + 8
            x, y, _, w, h, _ = unpack_from("<6Q", body, pos)
            level, slc = unpack_from("<2I", body, pos + 48)
            bpr, _, ln = unpack_from("<3Q", body, pos + 56)
            spec = body[pos + 80:pos + 144]
            tol = unpack_from("<d", spec, 48)[0]
            px = body[pos + 144:pos + 144 + ln]
            out[label] = (x, y, w, h, level, slc, tol,
                          lambda px_x, px_y, px=px, bpr=bpr: px[px_y * bpr + 4 * px_x:][:4])
        return out

    def test_copy_texture_to_texture_matches_mtlvk_layout(self):
        # conn.rs blit_command C_COPY_TT: u64 src, u32 slice, level, u64 origin[3], size[3], u64 dst, u32 slice, level,
        # u64 origin[3]
        c = wire.copy_texture_to_texture(5, 7, 1, (1, 2, 0), (3, 4, 1), 9, 10, 0, (4, 5, 0))
        self.assertEqual(unpack_from("<II", c), (wire.C_COPY_TT, 104))
        self.assertEqual(unpack_from("<Q2I6QQ2I3Q", c, 8), (5, 7, 1, 1, 2, 0, 3, 4, 1, 9, 10, 0, 4, 5, 0))

    def test_cube_array_expected_pixels(self):
        from cases import textures_cube_array as T

        # BGRA8Unorm target pixels: bytes (b, g, r, a)
        (*_, px), = self.checks(T.upload_replace).values()
        self.assertEqual(px(18, 14), bytes([220, 95, 165, 255]))   # cube 1 +Y texel (1, 3): slice 8
        (*_, px), = self.checks(T.gather).values()
        self.assertEqual(px(8, 2), bytes([146, 150, 149, 145]))    # cube 1 -X at (0.5, 0.75): reds 149 150 146 145
        lod = self.checks(T.lod)
        x, y, w, h, *_, tol, px = lod["trilinear"]
        self.assertEqual((x, y, w, h, tol), (0, 32, 24, 32, 1.0))
        self.assertEqual(px(12, 4), bytes([204, 153, 51, 204]))     # cube 1 -Y at LOD 0.5: halfway of levels 0, 1
        self.assertEqual(lod["nearest"][6], 0.0)
        self.assertEqual(lod["nearest"][7](20, 28), bytes([204, 255, 204, 51]))   # cube 1 -Z at LOD 3: level 2
        q = self.checks(T.query_read)["color"][7]
        self.assertEqual(q(1, 42), bytes([3, 4, 4, 3]))              # width 4, height 4, 3 cubes, 3 levels
        self.assertEqual(q(13, 30), bytes([96, 114, 70, 255]))       # level 1, cube 1 -Y texel (1, 2): slice 9
        # RGBA8Unorm read-backs: bytes (r, g, b, a)
        rtt = self.checks(T.rtt_slice)
        self.assertEqual(rtt["slice10_level1"][4:6], (1, 10))
        blit = self.checks(T.blit_slice)
        *_, slc, _, px = blit["dst_slice4"]
        self.assertEqual(slc, 4)
        self.assertEqual(px(2, 1), bytes([137, 55, 220, 204]))       # slice 7 texel (1, 0)
        self.assertEqual(px(0, 0), bytes([0, 255, 255, 255]))        # untouched: PALETTE[4]
        self.assertEqual(blit["dst_slice8"][7](3, 3), bytes([87, 135, 100, 153]))   # slice 3 texel (3, 3)
        region = self.checks(T.blit_to_2d)["region"][7]
        self.assertEqual(region(6, 6), bytes([183, 135, 220, 153]))  # slice 9 texel (3, 3)
        self.assertEqual(region(7, 6), bytes([51, 51, 51, 255]))     # outside the copy: PALETTE[11]

    def test_gather_directions_keep_the_footprint_inside_the_face(self):
        """Selects the face from each gather direction by the Metal/Vulkan/D3D table itself (not U.cube_dir's
        inverse): the face is the cell's, and each 2x2 footprint sits half a texel from changing, inside the face."""
        from cases import textures_cube_array as T

        def face_coords(x, y, z):
            ax, ay, az = abs(x), abs(y), abs(z)
            if ax >= ay and ax >= az:
                face, sc, tc, ma = (0, -z, -y, ax) if x > 0 else (1, z, -y, ax)
            elif ay >= az:
                face, sc, tc, ma = (2, x, z, ay) if y > 0 else (3, x, -z, ay)
            else:
                face, sc, tc, ma = (4, x, -y, az) if z > 0 else (5, -x, -y, az)
            return face, (Fr(sc) / Fr(ma) + 1) / 2, (Fr(tc) / Fr(ma) + 1) / 2
        with patch.object(case, "compile_metal", return_value=b"MTLB-fake"):
            data = T.gather().encode()
        cells = [body[24:] for _, op, body in precheck.records(data)
                 if op == wire.BUF_WRITE and len(body) == 24 + 36 * 32]
        self.assertEqual(len(cells), 1)
        for k in range(36):
            x, y, z, _, layer, _, _, _ = unpack_from("<8f", cells[0], 32 * k)
            face, u, v = face_coords(x, y, z)
            row, col = divmod(k, 18)
            self.assertEqual((face, layer), (col // 3, row))
            for t in (4 * u - Fr(1, 2), 4 * v - Fr(1, 2)):
                self.assertEqual(t - int(t), Fr(1, 2))
                self.assertTrue(0 <= int(t) <= 2)


class RayCases(unittest.TestCase):
    """Expected hits of the overlapping-instance, stack, dispatch-ladder and rejecting-box ray cases."""

    @staticmethod
    def built(make):
        """(case, {check label: expected bytes}, [dispatch payloads], [instance count of each instance build],
        {op: other record bodies, "as_build": acceleration-structure build payloads})."""
        with patch.object(case, "compile_metal", return_value=b"MTLB-fake"):
            c = make()
            recs = list(precheck.records(c.encode()))
        checks, dispatches, tlas, other = {}, [], [], {}
        for _, op, body in recs:
            if op == wire.P_CHECK_BUF:
                n = unpack_from("<I", body)[0]
                length = unpack_from("<Q", body, 4 + n + 16)[0]
                checks[body[4:4 + n].decode()] = body[4 + n + 24 + 64:4 + n + 24 + 64 + length]
            elif op == wire.CB_COMMIT:
                pos = 24
                while pos < len(body):
                    cmd, size = unpack_from("<2I", body, pos)
                    payload = body[pos + 8:pos + 8 + size]
                    pos += 8 + size
                    if cmd == wire.C_CS_DISPATCH:
                        dispatches.append(unpack_from("<2I6Q", payload))
                    elif cmd == wire.C_AS_BUILD:
                        other.setdefault("as_build", []).append(payload)
                        if unpack_from("<I", payload, 24)[0] == 3:
                            tlas.append(unpack_from("<I", payload, 32)[0])
            else:
                other.setdefault(op, []).append(body)
        return c, checks, dispatches, tlas, other

    @staticmethod
    def hits(checks):
        """((instance, geometry, primitive), distance) per ray."""
        return list(zip(iter_unpack("<3I", checks["ids"]), (d for d, in iter_unpack("<f", checks["distance"]))))

    def test_overlap_continue_splits_direct_and_onward_rays(self):
        from cases.modern_geometry import rt_overlap_continue
        _, checks, (dispatch,), tlas, _ = self.built(rt_overlap_continue)
        self.assertEqual(tlas, [2])
        self.assertEqual(dispatch[2:], (16, 16, 1, 8, 8, 1))
        hits = self.hits(checks)
        self.assertEqual(Counter((ids[0], d) for ids, d in hits), {(0, 2.0): 128, (1, 4.0): 128})
        # Front prims cover x + 2y < 16 (y < 8) and x + 2y > 32 (y > 8); the back instance, 8 lower, the rest.
        for (i, j), want in {(0, 0): (0, 0, 0), (14, 0): (0, 0, 0), (0, 7): (0, 0, 0), (15, 15): (0, 0, 1),
                             (15, 0): (1, 0, 1), (1, 7): (1, 0, 1), (0, 8): (1, 0, 2), (14, 8): (1, 0, 2),
                             (15, 8): (0, 0, 1)}.items():
            self.assertEqual(hits[16 * j + i], (want, 2.0 if want[0] == 0 else 4.0), (i, j))

    def test_overlap_measured_rays_match_the_g15s_table(self):
        from cases.modern_geometry import MEASURED_EXACT, overlap_rays, RT_BLAS_A, RT_INSTANCES, rt_instances
        from cases.modern_geometry import rt_overlap_measured
        _, checks, _, tlas, _ = self.built(rt_overlap_measured)
        self.assertEqual(tlas, [2])
        hits = self.hits(checks)
        # rays-g15s.txt: (8.5, 2.5..4.5) want ids (1, 0, 0) at 5.0; inside instance 0's box, (1, 1, 0) at 6.0
        for j in (2, 3, 4):
            self.assertEqual(hits[16 * j + 8], ((1, 0, 0), 5.0))
        for i, j in MEASURED_EXACT:
            self.assertEqual(hits[16 * j + i], ((1, 1, 0), 6.0))
        _, onward, outside, _ = overlap_rays([RT_BLAS_A], RT_INSTANCES[:2])
        self.assertEqual(sorted(onward), [16 * j + 8 for j in (2, 3, 4)])
        self.assertTrue({16 * j + i for i, j in MEASURED_EXACT} <= set(outside))
        # Where rt_instances' closest hit is not its instance 2 (absent here), both expect the same hit.
        full = self.hits(self.built(rt_instances)[1])
        same = [k for k, (ids, _) in enumerate(full) if ids[0] != 2]
        self.assertEqual([hits[k] for k in same], [full[k] for k in same])
        self.assertGreater(len(same), 200)

    def test_overlap_stack_hits_only_the_last_instance(self):
        from cases.modern_geometry import RT_OVERLAP_CASES, rt_overlap_continue
        stacks = {m.__name__: m for m in RT_OVERLAP_CASES if "_stack" in m.__name__}
        self.assertEqual(sorted(stacks), [f"rt_overlap_stack{d}" for d in range(3, 9)])
        onward = [k for k, (ids, _) in enumerate(self.hits(self.built(rt_overlap_continue)[1])) if ids[0] == 1]
        for depth in range(3, 9):
            c, checks, _, tlas, _ = self.built(stacks[f"rt_overlap_stack{depth}"])
            self.assertEqual((c.name, tlas), (f"modern_rt_overlap_stack{depth}", [depth]))
            hits = self.hits(checks)
            self.assertEqual(Counter((ids[0], d) for ids, d in hits), {(0, 1.0): 128, (depth - 1, float(depth)): 128})
            self.assertEqual([k for k, (ids, _) in enumerate(hits) if ids[0] == depth - 1], onward)

    def test_instances_ladder_copies_rt_instances_per_threadgroup(self):
        from cases.modern_geometry import RT_OVERLAP_CASES, rt_instances
        ladder = {m.__name__: m for m in RT_OVERLAP_CASES if "_tg" in m.__name__}
        self.assertEqual(sorted(ladder), ["rt_instances_tg1", "rt_instances_tg16", "rt_instances_tg256"])
        _, base, _, base_tlas, _ = self.built(rt_instances)
        for groups in (1, 16, 256):
            c, checks, (dispatch,), tlas, _ = self.built(ladder[f"rt_instances_tg{groups}"])
            kind, _, gx, gy, gz, tx, ty, tz = dispatch
            self.assertEqual((kind, gx, gy, gz, tx, ty, tz), (0, 16, 16, groups, 16, 16, 1))
            self.assertEqual((gx // tx) * (gy // ty) * (gz // tz), groups)
            self.assertEqual(tlas, base_tlas)
            self.assertEqual(checks["ids"], base["ids"] * groups)
            self.assertEqual(checks["distance"], base["distance"] * groups)

    def test_box_reject_all_expects_only_misses(self):
        from cases.modern_rt import box_reject_all, MISS, N
        _, checks, (dispatch,), _, other = self.built(box_reject_all)
        self.assertEqual(checks["hits"], pack("<4I", *MISS) * (N * N))
        self.assertEqual(dispatch[2:], (N, N, 1, N, N, 1))
        # intersect_boxes' layout: one function in the table, its discs at table buffer 0, one box geometry of 3
        # boxes at table offset 0.
        (table,), (buf,) = other[wire.IFT_NEW], other[wire.IFT_SET_BUFFER]
        self.assertEqual(unpack_from("<I", table, 16)[0], 1)
        self.assertEqual(unpack_from("<I", buf, 24)[0], 0)
        (build,) = other["as_build"]
        self.assertEqual(unpack_from("<4I", build, 24)[:3], (2, 0, 1))
        count, _, ift_offset, _ = unpack_from("<4I", build, 40 + 24)
        self.assertEqual((count, ift_offset), (3, 0))


class RogMsaa(unittest.TestCase):
    """modern_rog_buffer_ordered_4x: 4x MSAA at pixel rate, layers whose triangles split every pixel's samples; each
    fragment updates one slot per covered sample, so the expected acc and cnt of a slot are the values of the fragments
    covering that sample in submission order (the order raster order groups guarantee on Apple GPUs)."""

    def test_layers_split_every_pixel_and_cover_each_sample_once(self):
        from cases import modern_render as M
        acc, cnt, split = M._rog4x_expected()  # asserts: no sample on an edge, each sample once per layer
        self.assertEqual(sum(1 for v in split.px if v), 32 * 32)
        self.assertEqual(cnt, [len(M.ROG4X_LAYERS)] * (32 * 32 * 4))
        self.assertEqual(len(acc), 32 * 32 * 4)
        for sw, sh, ox, oy, _ in M.ROG4X_LAYERS:
            self.assertEqual((sw % 4, sh % 8, ox % 2, oy % 2), (2, 4, 1, 1))

    def test_expected_values_are_submission_order_per_sample(self):
        from cases import modern_render as M
        acc, cnt, _ = M._rog4x_expected()
        tris = [tri for _, tri in M._rog4x_triangles()]
        pixel_order = set()
        for x, y in [(0, 0), (5, 7), (16, 16), (31, 31), (30, 2)]:
            a, n, ap = [0] * 4, [0] * 4, 0
            for k, tri in enumerate(tris):
                hit = [ref.inside(tri, (x + sx, y + sy)) for sx, sy in ref.SAMPLES[4]]
                self.assertNotIn(None, hit)
                for s in range(4):
                    if hit[s]:
                        n[s] += 1
                        a[s] = (a[s] * 3 + k + 1) & 0xffffffff
                if any(hit):
                    ap = (ap * 3 + k + 1) & 0xffffffff
            i = (y * 32 + x) * 4
            self.assertEqual((acc[i:i + 4], cnt[i:i + 4]), (a, n))
            pixel_order.add(ap in a)
        self.assertEqual(pixel_order, {False})   # the per-pixel fold of the old expectation matches no sample slot
        for k, tri in enumerate(tris[:400]):  # the integer coverage is ref.coverage on the 1/16 grid
            tri16 = [(int(p[0] * 16), int(p[1] * 16)) for p in tri]
            for x, y in [(0, 0), (1, 3), (2, 1), (7, 5)]:
                self.assertEqual(M._rog4x_coverage(tri16, x, y), ref.coverage(tri, x, y, 4))

    def test_three_passes_check_the_same_values(self):
        from cases import modern_render as M
        c, checks, _, _, other = RayCases.built(M.rog_buffer_ordered_4x)
        spins = M.ROG4X_SPINS
        self.assertEqual(c.checks, [f"{b}_spin{s}" for s in spins for b in ("cnt", "acc")] + ["color"])
        acc, cnt, _ = M._rog4x_expected()
        for s in spins:
            self.assertEqual(checks[f"cnt_spin{s}"], b"".join(pack("<I", v) for v in cnt))
            self.assertEqual(checks[f"acc_spin{s}"], b"".join(pack("<I", v) for v in acc))
            self.assertEqual(len(checks[f"acc_spin{s}"]), 32 * 32 * 4 * 4)
        self.assertEqual(c.cbs, len(spins))
        self.assertEqual(M.FS_ROG_BUFFER_4X.count("(d & u.zero)"), 2)
        self.assertIn("uint mask [[sample_mask]]", M.FS_ROG_BUFFER_4X)


class AttachmentlessMsaa(unittest.TestCase):
    """modern_attachmentless_msaa4: a 4x render pass with no attachment, scissored, written from the fragment stage."""

    @staticmethod
    def _records():
        from cases import modern_render as M
        with patch.object(case, "compile_metal", return_value=b"MTLB-fake"):
            c = M.attachmentless_msaa4()
            return c, list(precheck.records(c.encode()))

    def test_pass_and_pipeline_have_no_attachment_at_4_samples(self):
        from cases import modern_render as M
        c, recs = self._records()
        rps = [body for _, op, body in recs if op == wire.RPS_NEW]
        self.assertEqual(len(rps), 1)
        self.assertEqual(rps[0][24:24 + 8 * 40], bytes(8 * 40))                   # no colour format
        self.assertEqual(unpack_from("<3I", rps[0], 24 + 8 * 40), (0, 0, 4))      # depth, stencil, samples
        cbs = [body for _, op, body in recs if op == wire.CB_COMMIT]
        self.assertEqual(len(cbs), 1)
        cmds, pos = [], 24
        while pos < len(cbs[0]):
            kind, size = unpack_from("<2I", cbs[0], pos)
            cmds.append((kind, cbs[0][pos + 8:pos + 8 + size]))
            pos += 8 + size
        self.assertEqual([k for k, _ in cmds].count(wire.C_RENDER_PASS), 1)
        kind, rp = cmds[0]
        self.assertEqual((kind, len(rp)), (wire.C_RENDER_PASS, 832))
        self.assertEqual([unpack_from("<Q", rp, i * 80)[0] for i in range(10)], [0] * 10)   # 8 colour, depth, stencil
        self.assertEqual(unpack_from("<4Q", rp, 800), (64, 64, 1, 4))
        self.assertIn((wire.C_RE_SCISSOR, wire.scissor(*M.ATTLESS_SCISSOR)[8:]), cmds)
        self.assertEqual([k for k, _ in cmds].count(wire.C_RE_DRAW), 2)
        self.assertEqual(c.checks, ["seen"])

    def test_expected_words_are_the_scissored_4x_coverage(self):
        from cases import modern_render as M
        seen, differ = M._attless_expected()  # asserts: no sample or centre on an edge
        x0, y0, sw, sh = M.ATTLESS_SCISSOR
        tri = [(float(x), float(y)) for x, y in M.ATTLESS_TRI]
        for y in range(64):
            for x in range(64):
                inside = x0 <= x < x0 + sw and y0 <= y < y0 + sh
                any_sample = any(ref.inside(tri, (x + sx, y + sy)) for sx, sy in ref.SAMPLES[4])
                self.assertEqual(seen[x, y], (1 | 2 * any_sample) if inside else 0, (x, y))
        words = Counter(seen.px)
        self.assertEqual(words[0], 64 * 64 - sw * sh)
        self.assertGreater(words[1], 50)        # the quad alone
        self.assertGreater(words[3], 100)       # quad and triangle
        self.assertGreater(differ, 10)          # a 1x (centre-sampled) raster would set bit 1 elsewhere
        # the triangle leaves the scissor on every side, so the scissor (not the triangle) bounds bit 1
        xs, ys = [p[0] for p in tri], [p[1] for p in tri]
        self.assertTrue(min(xs) < x0 and max(xs) > x0 + sw and min(ys) < y0 and max(ys) > y0 + sh)

    def test_check_carries_the_expected_words(self):
        from cases import modern_render as M
        c, checks, *_ = RayCases.built(M.attachmentless_msaa4)
        seen, _ = M._attless_expected()
        self.assertEqual(checks["seen"], b"".join(pack("<I", v) for v in seen.px))
        self.assertIn(" void ", M.FS_ATTLESS)
        self.assertIn("attachmentless_msaa4", [f.__name__ for f in M.MODERN_CASES])


class KernelEvents(unittest.TestCase):
    def test_recoveries_are_attributed_to_the_running_case(self):
        import os
        import kevents
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "logs").mkdir()
            for case, end in (("a", 1000.0), ("b", 1010.0), ("c", 1020.0)):
                (out / "logs" / f"{case}.log").write_text("x")
                os.utime(out / "logs" / f"{case}.log", (end, end))
            (out / "results.tsv").write_text("a\tPASS\t0\t1.0\t\nb\tPASS\t0\t1.0\t\nc\tFAIL\t1\t1.0\tMISMATCH\n")
            iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat().replace("+00:00", "Z")
            events = [f"{iso(1005.5)} host kernel: drm_aurora 302600000.gpu: fw event tag=4 w=[0x0,0x0,0xf,0x0] "
                      "fault_info=0x0 fault_addr=0x0",
                      f"{iso(1005.6)} host kernel: drm_aurora 302600000.gpu: Classic 27.2 GPU recovery gen=1 resumed",
                      f"{iso(1015.0).replace('.', ',')} host kernel: drm_aurora 302600000.gpu: GPU fault at 0x1234",
                      f"{iso(1004.0)} host kernel: usb 1-1: reset high-speed USB device",
                      f"{iso(5000.0)} host kernel: drm_aurora 302600000.gpu: GPU recovery gen=9 resumed"]
            hits, rows = kevents.attribute(out, events, (990.0, 1020.0))
            self.assertEqual(hits["a"], {"recovery": 0, "fault": 0})
            self.assertEqual(hits["b"], {"recovery": 1, "fault": 0})   # fw event + its recovery line
            self.assertEqual(hits["c"], {"recovery": 0, "fault": 1})
            kevents.annotate(out, hits, rows)
            res = [l.split("\t") for l in (out / "results.tsv").read_text().splitlines()]
            self.assertEqual([r[5:] for r in res], [["0", "0"], ["1", "0"], ["0", "1"]])
            kevents.annotate(out, hits, rows)   # idempotent
            self.assertEqual(len((out / "results.tsv").read_text().splitlines()[1].split("\t")), 7)
            self.assertIn("GPU kernel events during the case: 1 recoveries/timeouts",
                          report.kernel_events(res[1]))
            self.assertIsNone(report.kernel_events(res[0]))
            self.assertIsNone(report.kernel_events(["x", "PASS", "0", "1.0", ""]))

    def test_a_kit_without_case_logs_counts_its_whole_row(self):
        """Compute kits run their own run.sh (no logs/<case>.log): events in the run window belong to the row."""
        import kevents
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat().replace("+00:00", "Z")
            events = [f"{iso(1005.0)} host kernel: aurora 206400000.gpu: aurora: G17: GPU recovery: 1 commands were "
                      "in flight", f"{iso(2000.0)} host kernel: aurora 206400000.gpu: GPU recovery (reason Some(0))"]
            hits, rows = kevents.attribute(out, events, (1000.0, 1010.0))
            self.assertEqual(hits, {kevents.ROW: {"recovery": 1, "fault": 0}})
            kevents.annotate(out, hits, rows)
            self.assertFalse((out / "results.tsv").exists())
            self.assertEqual(len((out / "kernel-by-case.tsv").read_text().splitlines()), 1)


class Report(unittest.TestCase):
    ENTRIES = [{"rc": 1, "request": ["colors [] depth 252", "vert: s3d_x_vs0", "frag: s3d_x_fs0"],
                "stderr": "native AGX worker: unsupported render descriptor"}]

    def test_compiler_refusal_takes_the_worker_reason(self):
        log = ("mtlvk: native AGX required, RPS_NEW 0x108 s3d_x_vs0/s3d_x_fs0 failed: new_render_pipeline_state: "
               "isim_import_render (native AGX required) failed: Requested feature is not available on this device\n")
        stage, reason, _ = report.parse_log(log, self.ENTRIES)
        self.assertEqual((stage, reason), ("compiler", "unsupported render descriptor: depth attachment (format 252)"))

    def test_pixel_mismatch_lists_coordinates(self):
        log = ("suite: raster_points color (5,5): expected [0.0, 255.0] got [0.0, 0.0]\n"
               "suite: raster_points color: MISMATCH 75 of 4096 pixels within (5,5)..(50,57) tolerance 0\n")
        stage, reason, details = report.parse_log(log, [])
        self.assertEqual(stage, "pixels")
        self.assertIn("color (5,5): expected [0.0, 255.0] got [0.0, 0.0]", details)
        self.assertIn("color: 75/4096 pixels wrong within (5,5)..(50,57) (tolerance 0)", details)

    def test_requires_marker_is_the_wire_stage(self):
        log = "mtlvk selftest: FAIL: x: step 9 op 0x10006: requires mesh render pipelines (no wire op yet)\n"
        self.assertEqual(report.parse_log(log, [])[:2], ("wire", "requires mesh render pipelines (no wire op yet)"))
        log = "mtlvk: native AGX required, RPS_NEW 0x105 s3d_x_vs0/s3d_x_fs0 failed: native compiler refused request\n"
        rows = [{"vertex": "s3d_x_vs0", "fragment": "s3d_x_fs0", "ok": False, "header": "colors []",
                 "reason": "unsupported native MRT layout"}]
        self.assertEqual(report.parse_log(log, [], (), rows)[:2],
                         ("compiler", "unsupported native MRT layout (offline precheck)"))
        self.assertEqual(report.parse_log(log, [], (), [])[:2], ("compiler", "native compiler refused request"))
        log = ("native compiler refused request\nmtlvk: native AGX required, CPS_NEW 0x106 s3d_k_cs0 failed: "
               "native_compute_pipeline_state: native AGX compute pipeline failed: Requested feature is not available\n")
        rows = [{"vertex": "s3d_k_cs0", "fragment": None, "ok": False, "header": "compute 0",
                 "reason": "unsupported compute metadata fields [40]"}]
        self.assertEqual(report.parse_log(log, [], (), rows)[:2],
                         ("compiler", "unsupported compute metadata fields [40] (offline precheck)"))
        log = "mtlvk selftest: FAIL: x: step 16 op 0x10003: invalid check label\n"
        self.assertEqual(report.parse_log(log, [])[0], "case")
        log = "mtlvk selftest: FAIL: x: step 14 op 0x10006: invalid check label\n"
        self.assertEqual(report.parse_log(log, [], ["indirect command buffers (render, GPU-encoded)"])[:2],
                         ("wire", "requires indirect command buffers (render, GPU-encoded) (no wire op yet)"))

    def test_runtime_and_gpu_stages(self):
        self.assertEqual(report.parse_log("mtlvk: native AGX draw refused: no vertex recipe\n", [])[0], "runtime")
        self.assertEqual(report.parse_log("mtlvk: native command buffer 0x10001 failed on GPU\n", [])[0], "gpu")
        self.assertEqual(report.parse_log("segfault\n", [])[0], "unknown")

    def test_native_pass_counts_reused_pipelines_once(self):
        log = ("mtlvk: direct AGX a_vs0/a_fs0\n"
               "mtlvk: render pipeline 0x109 a_vs0/a_fs0: colors [0:RGBA16Float] depth 0 (849.6 ms)\n"
               "mtlvk: render pipeline 0x10a a_vs0/a_fs0: colors [0:RGBA16Float+blend] depth 0 (0.0 ms)\n"
               "suite: a: 2 render pipelines, 1 checks, 0 mismatched\nmtlvk selftest: PASS\n"
               "mtlvk startup: +1 s: pipelines 1, lowered 0 (0 ms in the translator)\n")
        self.assertTrue(report.native_pass(log))
        other = log.replace("0x10a a_vs0/a_fs0", "0x10a b_vs0/b_fs0")
        self.assertFalse(report.native_pass(other))       # a second pair without its own import
        self.assertFalse(report.native_pass(log.replace("lowered 0 ", "lowered 1 ")))
        self.assertFalse(report.native_pass(log.replace("selftest: PASS", "selftest: FAIL")))

    def test_descriptor_gaps_name_the_rejected_fields(self):
        header = 'colors ["0:BGRA8Unorm"] depth 252 stencil 0 samples 2 topo 1 vd 0 layouts 0 attrs 0 a2c 1 a2o 0 raster 1'
        self.assertEqual(report.descriptor_gaps(header),
                         ["depth attachment (format 252)", "2 samples", "input primitive topology class 1",
                          "alpha to coverage"])
        self.assertEqual(report.descriptor_gaps(header.replace("depth 252", "depth 0").replace("samples 2", "samples 4")
                                                .replace("topo 1", "topo 3").replace("a2c 1", "a2c 0")), [])

    def test_normalize_drops_names_and_addresses(self):
        for root in ("tmp", "Volumes", "home"):
            self.assertEqual(report.normalize(f"RPS 0x1f s3d_depth_bias_d16_vs0 at /{root}/abc"), "RPS 0x… <fn> at <path>")
        self.assertEqual(report.normalize("'RG8Sint'"), report.normalize("'RGBA16Uint'"))



class Etc2Decode(unittest.TestCase):
    """textures_util.etc2_rgb8_decode (the reference of modern_etc2_decode_kernel) on blocks worked out by hand from
    the specification's bit layouts, and the case built on it."""

    def test_individual(self):
        from cases import textures_util as U
        # R1 8 R2 15 G1 2 G2 0 B1 12 B2 5, codewords 0 and 3, no flip; every index 0 (+a): left half (136, 34, 204) + 2,
        # right half (255, 0, 85) + 13 clamped
        mode, tx = U.etc2_rgb8_decode(bytes.fromhex("8f20c50c00000000"))
        self.assertEqual(mode, "individual")
        self.assertEqual((tx[0, 0], tx[1, 3], tx[2, 0], tx[3, 3]),
                         ((138, 36, 206), (138, 36, 206), (255, 13, 98), (255, 13, 98)))

    def test_differential(self):
        from cases import textures_util as U
        # R 31 dR -4, G 0 dG 3, B 16 dB -4: bases (255, 0, 132) and (222, 24, 99); codewords 6 (33, 106) and 7 (47, 183),
        # flip: top half index 1 (+106), bottom half index 3 (-183), clamped both ways
        mode, tx = U.etc2_rgb8_decode(bytes.fromhex("fc0384dfccccffff"))
        self.assertEqual(mode, "differential")
        self.assertEqual((tx[3, 1], tx[0, 2]), ((255, 106, 238), (39, 0, 0)))

    def test_t_mode(self):
        from cases import textures_util as U
        # R 31 + dR 3 > 31: T. R1 15 (bits 60..59, 57..56), G1 0, B1 8; R2 15, G2 15, B2 8; distance index 7 (64).
        # Paint colours (255, 0, 136), (255, 255, 200), (255, 255, 136), (191, 191, 72); columns pick 3, 2, 1, 0.
        mode, tx = U.etc2_rgb8_decode(bytes.fromhex("fb08ff8f00ff0f0f"))
        self.assertEqual(mode, "T")
        self.assertEqual([tx[x, 2] for x in range(4)], [(191, 191, 72), (255, 255, 136), (255, 255, 200), (255, 0, 136)])

    def test_h_mode(self):
        from cases import textures_util as U
        # R 2 + dR 2 in range, G 3 + dG -4 < 0: H. Base 1 (2, 5, 9), base 2 (2, 5, 3): base 1 >= base 2, so the
        # distance index is da 1, db 0, order 1 = 5 (32). Paint colours (66, 117, 185), (2, 53, 121), (66, 117, 83),
        # (2, 53, 19); columns pick 3, 2, 1, 0.
        mode, tx = U.etc2_rgb8_decode(bytes.fromhex("121c929e00ff0f0f"))
        self.assertEqual(mode, "H")
        self.assertEqual([tx[x, 1] for x in range(4)], [(2, 53, 19), (66, 117, 83), (2, 53, 121), (66, 117, 185)])

    def test_planar(self):
        from cases import textures_util as U
        # R 8 + 1, G 0 + 1 in range, B 0 + dB -4 < 0: planar. O = (32, 64, 32) -> (130, 129, 130),
        # H = (63, 127, 63) -> 255, V = 0: R = (125x - 130y + 522) >> 2, G = (126x - 129y + 518) >> 2
        mode, tx = U.etc2_rgb8_decode(bytes.fromhex("4101047ffff80000"))
        self.assertEqual(mode, "planar")
        self.assertEqual((tx[0, 0], tx[3, 0], tx[0, 3], tx[3, 3]),
                         ((130, 129, 130), (224, 224, 224), (33, 32, 33), (126, 127, 126)))

    def test_encoders(self):
        from cases import textures_util as U
        idx = {(x, y): (x + y) % 4 for x in range(4) for y in range(4)}
        # individual and differential blocks of the texture case's encoder decode to its own texels
        for diff, a, b, t1, t2, flip in [(False, (8, 2, 12), (15, 0, 5), 0, 3, 0), (True, (31, 0, 16), (0, 3, -4), 7, 6, 1)]:
            block, want = U.etc2_rgb_block(diff, a, b, t1, t2, flip, idx)
            mode, tx = U.etc2_rgb8_decode(block)
            self.assertEqual(mode, "differential" if diff else "individual")
            self.assertEqual({p: tuple(round(v * 255) for v in c[:3]) for p, c in want.items()}, tx)
        # both ways out of 0..31 (R1 13: 28 + 3 + 1 = 32; R1 3: 0 + 3 - 4 = -1)
        for r in (13, 3):
            mode, tx = U.etc2_rgb8_decode(U.etc2_t_block((r, 1, 2), (4, 5, 6), 2, idx))
            self.assertEqual((mode, tx[0, 0]), ("T", (r * 17, 17, 34)))
        self.assertEqual(U.etc2_rgb8_decode(U.etc2_h_block((15, 15, 15), (0, 0, 0), 7, idx))[1][0, 0], (255, 255, 255))
        self.assertEqual(U.etc2_rgb8_decode(U.etc2_h_block((0, 0, 0), (15, 15, 15), 6, idx))[1][1, 0], (0, 0, 0))
        with self.assertRaises(ValueError):
            U.etc2_h_block((0, 0, 0), (15, 15, 15), 7, idx)   # the order bit says base 1 >= base 2
        self.assertEqual(U.etc2_planar_block((32, 64, 32), (63, 127, 63), (0, 0, 0)), bytes.fromhex("4101047ffff80000"))
        mode, tx = U.etc2_rgb8_decode(U.etc2_planar_block((63, 127, 63), (0, 0, 0), (0, 0, 0)))
        self.assertEqual((mode, tx[1, 0], tx[3, 3]), ("planar", (191, 191, 191), (0, 0, 0)))

    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_kernel_case(self, _compile):
        from cases import modern_compute as mc
        from cases import textures_util as U
        blocks = mc.etc2_kernel_blocks()
        self.assertEqual(Counter(m for m, _ in blocks),
                         {"individual": 8, "differential": 8, "T": 8, "H": 8, "planar": 8})
        # the kernel's tables are the reference's
        self.assertIn("{" + ", ".join(map(str, U.ETC2_DIST)) + "}", mc.KS_ETC2_DECODE)
        self.assertIn("{" + ", ".join(f"{{{a}, {b}}}" for a, b in U.ETC_MOD) + "}", mc.KS_ETC2_DECODE)
        c = mc.etc2_decode_kernel()
        self.assertEqual((c.name, c.checks, c.computes), ("modern_etc2_decode_kernel", ["texels"],
                                                          ["s3d_modern_etc2_decode_kernel_cs0"]))
        texels = mc.etc2_kernel_texels(blocks)
        self.assertEqual(len(texels), 32 * 20)
        # texel (13, 9): block (3, 2), the T row's block 3 (distance 16), pixel (1, 1): index (1 + 2 + 3) % 4 = 2 = base 2
        self.assertEqual(texels[9 * 32 + 13], 238 | 17 << 8 | 85 << 16 | 0xFF << 24)
        records = [(op, body) for _, op, body in precheck.records(c.encode())]
        data = b"".join(b for _, b in blocks)
        self.assertIn((wire.BUF_WRITE, pack("<3Q", 0x102, 0, len(data)) + data), records)
        check, = [body for op, body in records if op == wire.P_CHECK_BUF]
        self.assertTrue(check.endswith(pack(f"<{len(texels)}I", *texels)))
        commit, = [body for op, body in records if op == wire.CB_COMMIT]
        self.assertIn(pack("<6Q", 32, 20, 1, 16, 4, 1), commit)


class ComputeImageblock(unittest.TestCase):
    """cases/modern_imageblock.py: the setImageblockWidth:height: wire op and the cases built on it."""

    def test_imageblock_op_matches_mtlvk(self):
        root = Path(__file__).resolve().parents[3]
        proto = (root / "linux/mtlvk/src/proto.rs").read_text()
        self.assertIn(f"pub const C_CS_IMAGEBLOCK: u32 = {wire.C_CS_IMAGEBLOCK};", proto)
        conn = (root / "linux/mtlvk/src/conn.rs").read_text()
        self.assertIn("C_CS_IMAGEBLOCK => {\n                let (width, height) = (c.u32(), c.u32());", conn)
        self.assertEqual(unpack_from("<4I", wire.cs_imageblock(32, 16)), (wire.C_CS_IMAGEBLOCK, 8, 32, 16))

    @staticmethod
    def commands(c):
        out = []
        for _, op, body in precheck.records(c.encode()):
            if op != wire.CB_COMMIT:
                continue
            pos = 24
            while pos < len(body):
                cmd, size = unpack_from("<2I", body, pos)
                out.append((cmd, body[pos + 8:pos + 8 + size]))
                pos += 8 + size
        return out

    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_block_write_sets_the_imageblock_before_dispatching(self, _compile):
        from cases import modern_imageblock as ib
        make = next(f for f in ib.MODERN_CASES if f.__name__ == "blockwrite_rgba8_bwo_32x16")
        c = make()
        self.assertEqual(c.name, "modern_cs_blockwrite_rgba8_bwo_32x16")
        cmds = self.commands(c)
        kinds = [k for k, _ in cmds]
        self.assertEqual(kinds, [wire.C_CS_BEGIN, wire.C_CS_PIPELINE, wire.C_CS_IMAGEBLOCK, wire.C_CS_TEXTURE,
                                 wire.C_CS_BUFFER, wire.C_CS_DISPATCH, wire.C_CS_END])
        self.assertEqual(unpack_from("<2I", cmds[2][1]), (32, 16))
        self.assertEqual(unpack_from("<6Q", cmds[5][1], 8), (64, 64, 1, 32, 16, 1))
        self.assertEqual(c.checks, ["texels"])
        tex = [body for _, op, body in precheck.records(c.encode()) if op == wire.TEX_NEW]
        self.assertEqual(len(tex), 1)
        self.assertIn(pack("<I", 0x10005), tex[0])

    def test_block_write_texels(self):
        from cases import modern_imageblock as ib
        img = ib.block_write_image(16, 32, Fr(1, 255))
        # texel (17, 40): local (1, 8) of its 16x32 block
        self.assertEqual(formats.store(formats.FORMATS["RGBA8Unorm"], img[17, 40]), bytes([17, 40, 9, 255]))
        self.assertEqual(formats.store(formats.FORMATS["BGRA8Unorm"], img[17, 40]), bytes([9, 40, 17, 255]))
        img = ib.block_write_image(32, 32, 1)
        self.assertEqual(img[63, 63], (63, 63, 62, 1))

    def test_imageblock_words_follow_compute_rs(self):
        from cases import modern_imageblock as ib
        # thread (5, 2) in 16x16 groups reads local (5, 3) (c_ib2), the mirrored (10, 13) (c_ib4)
        self.assertEqual(ib.imageblock_words("ib2", 16, 16)[2 * 64 + 5], 5 + 2 * 3)
        self.assertEqual(ib.imageblock_words("ib4", 16, 16)[2 * 64 + 5], 10 * 100 + 13)
        # c_ib32 writes two words a thread, from its transposed local coordinates
        w = ib.imageblock_words("ib32", 8, 8)
        self.assertEqual(len(w), 2 * 64 * 64)
        self.assertEqual(w[2 * (9 * 64 + 10):2 * (9 * 64 + 10) + 2], [9 | 10 << 8 | 1 << 16 | 2 << 24,
                                                                      90 | 5 << 16 | 6 << 20 | 7 << 24])
        with self.assertRaises(ValueError):
            ib.imageblock_words("ib_tg", 7, 8)

    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_imageblock_beside_threadgroup_memory_sizes_it(self, _compile):
        from cases import modern_imageblock as ib
        make = next(f for f in ib.MODERN_CASES if f.__name__ == "imageblock_ib_tg_32x8")
        cmds = self.commands(make())
        tg = [body for k, body in cmds if k == wire.C_CS_TGMEM]
        self.assertEqual([unpack_from("<2I", b) for b in tg], [(4 * 32 * 8, 0)])
        names = [f.__name__ for f in ib.MODERN_CASES]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 25 + 24)



class MeshCull(unittest.TestCase):
    """cases/modern_mesh_cull.py: culling and mesh-texture shapes, and mesh_case's fragment bindings."""

    @staticmethod
    def render_commands(c):
        out = []
        for _, op, body in precheck.records(c.encode()):
            if op != wire.CB_COMMIT:
                continue
            pos = 24
            while pos < len(body):
                cmd, size = unpack_from("<2I", body, pos)
                out.append((cmd, body[pos + 8:pos + 8 + size]))
                pos += 8 + size
        return out

    def test_cull_images(self):
        from cases import modern_mesh_cull as mc
        with patch.object(case, "compile_metal", return_value=b"MTLB-fake"):
            cases = {f.__name__: f() for f in mc.MODERN_CASES}
        self.assertEqual(sorted(c.name for c in cases.values()),
                         ["modern_mesh_cull_all", "modern_mesh_cull_odd_multi_tg", "modern_mesh_texture_frag_too",
                          "modern_mesh_texture_sampler_only", "modern_object_cull"])
        cols = mc.colours(32)
        self.assertEqual(len(set(formats.store(formats.FORMATS["BGRA8Unorm"], v) for v in cols)), 32)
        for v in cols:
            for ch in v[:3]:
                self.assertAlmostEqual(ch * 255, round(ch * 255), places=9)

    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_cull_masks_and_draws(self, _compile):
        from cases import modern_mesh_cull as mc
        expect = {"mesh_cull_all": (0xF, (1, 1, 1), (8, 1, 1)), "mesh_cull_odd_multi_tg": (0xAA, (4, 1, 1), (16, 1, 1)),
                  "object_cull": (0x2, (3, 1, 1), (4, 1, 1))}
        for make in mc.MODERN_CASES:
            if make.__name__ not in expect:
                continue
            mask, grid, mesh = expect[make.__name__]
            with self.subTest(case=make.__name__):
                c = make()
                writes = [body for _, op, body in precheck.records(c.encode()) if op == wire.BUF_WRITE]
                self.assertIn(pack("<I", mask), [b[24:] for b in writes])
                draws = [b for k, b in self.render_commands(c) if k == wire.C_RE_DRAW_MESH_THREADGROUPS]
                self.assertEqual(len(draws), 1)
                self.assertEqual(unpack_from("<3I", draws[0]), grid)
                self.assertEqual(unpack_from("<3I", draws[0], 24), mesh)

    def test_culled_reference_keeps_top_left_triangles(self):
        from cases import modern_mesh_cull as mc
        with patch.object(case, "compile_metal", return_value=b"MTLB-fake"):
            cases = {f.__name__: f() for f in mc.MODERN_CASES}
        # every pixel of mesh_cull_all is the clear colour; mesh_cull_odd keeps the top-left half of each rectangle
        check = [body for _, op, body in precheck.records(cases["mesh_cull_all"].encode()) if op == wire.P_CHECK_TEX]
        self.assertEqual(len(check), 1)
        from cases.common import CLEAR
        clear = formats.store(formats.FORMATS["BGRA8Unorm"], CLEAR)
        self.assertEqual(check[0][-64 * 64 * 4:], clear * (64 * 64))
        tri = mc.rect_tris(2, 2, 14, 14)
        img = ref.Image(16, 16, None)
        ref.fill_tri(img, tri[0], 1)
        self.assertEqual(img[3, 3], 1)       # top left of the rectangle
        self.assertIsNone(img[12, 12])        # bottom right: the culled odd triangle's

    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_mesh_case_binds_fragment_textures_and_samplers(self, _compile):
        from cases import modern_mesh_cull as mc
        c = next(f for f in mc.MODERN_CASES if f.__name__ == "mesh_texture_frag_too")()
        binds = [(k, unpack_from("<Q2I", b)) for k, b in self.render_commands(c)
                 if k in (wire.C_RE_TEXTURE, wire.C_RE_SAMPLER)]
        self.assertEqual([(k, stage, index) for k, (_, stage, index) in binds],
                         [(wire.C_RE_TEXTURE, wire.MESH_STAGE, 1), (wire.C_RE_SAMPLER, wire.MESH_STAGE, 0),
                          (wire.C_RE_TEXTURE, wire.FRAGMENT, 2), (wire.C_RE_SAMPLER, wire.FRAGMENT, 1)])
        c = next(f for f in mc.MODERN_CASES if f.__name__ == "mesh_texture_sampler_only")()
        binds = [unpack_from("<Q2I", b)[1:] for k, b in self.render_commands(c) if k == wire.C_RE_TEXTURE]
        self.assertEqual(binds, [(wire.MESH_STAGE, 5)])
        self.assertFalse([k for k, _ in self.render_commands(c) if k == wire.C_RE_SAMPLER])


class TensorCases(unittest.TestCase):
    """cases/modern_tensor.py: MTLTensor descriptor tables (256 bytes per tensor, entry 0 unused) and the cases."""

    def test_descriptor_fields(self):
        from cases import modern_tensor as mt
        d = mt.descriptor([3, 4], [1, 6], "float")
        self.assertEqual(len(d), 256)
        self.assertEqual(unpack_from("<Q", d, 0)[0], 0)              # data address, patched in by the table
        self.assertEqual(unpack_from("<2I", d, 16), (3, 4))          # extents
        self.assertEqual(unpack_from("<I", d, 32)[0], 6 * 4)          # byte stride of dimension 1
        self.assertEqual((d[54], unpack_from("<Q", d, 56)[0]), (2, 1))
        h = mt.descriptor([4, 2], [1, 5], "half")
        self.assertEqual((unpack_from("<I", h, 32)[0], unpack_from("<Q", h, 56)[0]), (10, 3))
        # rank 12: dimensions 4.. take the second block of extents (+64) and strides (+112)
        dims = [2, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 2]
        t = mt.descriptor(dims, mt.packed(dims), "float")
        self.assertEqual(unpack_from("<4I", t, 16), (2, 1, 1, 1))
        self.assertEqual(unpack_from("<8I", t, 64), tuple(dims[4:]))
        self.assertEqual(unpack_from("<3I", t, 32), (8, 8, 8))
        self.assertEqual(unpack_from("<8I", t, 112), tuple(4 * s for s in mt.packed(dims)[4:]))
        self.assertEqual(t[54], 12)

    def test_descriptor_fields_never_overlap(self):
        # every rank 1..16 writes disjoint byte ranges, and none of them lands on the address or the type code
        from cases import modern_tensor as mt
        for rank in range(1, 17):
            dims = [2] * rank
            d = mt.descriptor(dims, mt.packed(dims), "int")
            written = {k for k in range(256) if d[k]}
            for k in range(8):
                self.assertNotIn(k, written)
            ext = [16 + 4 * i if i < 4 else 64 + 4 * (i - 4) for i in range(rank)]
            st = [32 + 4 * (i - 1) if i <= 3 else 112 + 4 * (i - 4) for i in range(1, rank)]
            fields = [range(a, a + 4) for a in ext + st] + [range(54, 55), range(56, 64)]
            flat = [b for f in fields for b in f]
            self.assertEqual(len(flat), len(set(flat)), rank)
            self.assertLessEqual(written, set(flat))

    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_cases_tables_and_flags(self, _compile):
        from cases import modern_tensor as mt
        cases = {f.__name__: f() for f in mt.MODERN_CASES}
        self.assertEqual(sorted(c.name for c in cases.values()),
                         ["modern_tensor_copy", "modern_tensor_high_rank", "modern_tensor_index_kinds",
                          "modern_tensor_read_padded", "modern_tensor_types", "modern_tensor_write_packed"])
        patches = {"tensor_read_padded": [(256, 64)], "tensor_write_packed": [(256, 0)],
                   "tensor_types": [(256, 0), (512, 0), (768, 0), (1024, 0)],
                   "tensor_copy": [(256, 0), (512, 0)], "tensor_high_rank": [(256, 0), (512, 0)],
                   "tensor_index_kinds": [(256, 0), (512, 0)]}
        for key, c in cases.items():
            with self.subTest(case=key):
                for name, stage, src, extra in c.functions.values():
                    self.assertEqual((stage, extra), ("kernel", ("-std=metal4.0",)))
                    self.assertIn("#include <metal_tensor>", src)
                recs = [(op, body) for _, op, body in precheck.records(c.encode())]
                got = [unpack_from("<4Q", body)[1::2] for op, body in recs if op == wire.P_PATCH]
                self.assertEqual(got, patches[key])
                self.assertTrue(c.checks)

    def test_bfloat_values_are_exact(self):
        # the bfloat tensor stores the top half of each float: every value must survive that truncation
        vals = [(i - 3) * 0.5 for i in range(8)]
        for v in vals:
            self.assertEqual(unpack_from("<f", b"\0\0" + pack("<f", v)[2:])[0], v)

class TensorOpsCases(unittest.TestCase):
    """cases/modern_tensor_ops.py: matmul2d (Metal Performance Primitives) cases on modern_tensor's tables."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.inc = Path(tmp.name) / "inc"
        (self.inc / "MetalPerformancePrimitives").mkdir(parents=True)
        (self.inc / "MetalPerformancePrimitives" / "MetalPerformancePrimitives.h").write_text("// stand-in\n")

    def sdk(self):
        """A stand-in iPhoneSimulator.sdk holding the framework header; returns its Frameworks directory."""
        fw = Path(self.inc.parent) / "sdk" / "System/Library/Frameworks"
        (fw / "MetalPerformancePrimitives.framework/Headers").mkdir(parents=True)
        (fw / "MetalPerformancePrimitives.framework/Headers/MetalPerformancePrimitives.h").write_text("// stand-in\n")
        return fw

    def test_flags_need_the_headers(self):
        from cases import modern_tensor_ops as mto
        with patch.dict("os.environ", {}, clear=False) as env, patch.object(mto, "checkouts", lambda: iter(())):
            env.pop("S3D_MPP_HEADERS", None)
            env.pop("SDK_IOS", None)
            with self.assertRaisesRegex(FileNotFoundError, "S3D_MPP_HEADERS"):
                mto.flags()
            env["S3D_MPP_HEADERS"] = str(self.inc.parent)   # no MetalPerformancePrimitives/ there: never a default
            with self.assertRaisesRegex(FileNotFoundError, "holds no"):
                mto.flags()
            env["S3D_MPP_HEADERS"] = str(self.inc)
            self.assertEqual(mto.flags(), ("-std=metal4.0", "-I", str(self.inc.resolve())))
            self.assertEqual(case.BUILD_INPUTS["MetalPerformancePrimitives headers"],
                             f"S3D_MPP_HEADERS {self.inc.resolve()}")

    def test_flags_default_to_the_toolchain_sdk(self):
        # without S3D_MPP_HEADERS: $SDK_IOS, else sdks/iPhoneSimulator.sdk of this checkout, then of its main checkout
        from cases import modern_tensor_ops as mto
        fw = self.sdk()
        sdk = fw.parents[2]
        with patch.dict("os.environ", {}, clear=False) as env:
            env.pop("S3D_MPP_HEADERS", None)
            env["SDK_IOS"] = str(sdk)
            self.assertEqual(mto.flags(), ("-std=metal4.0", "-F", str(fw.resolve())))
            self.assertEqual(case.BUILD_INPUTS["MetalPerformancePrimitives headers"], f"SDK {sdk.resolve()}")
            env.pop("SDK_IOS")
            (Path(self.inc.parent) / "main/sdks").mkdir(parents=True)
            (Path(self.inc.parent) / "main/sdks/iPhoneSimulator.sdk").symlink_to(sdk)
            with patch.object(mto, "checkouts", lambda: iter([Path(self.inc.parent) / "wt",
                                                               Path(self.inc.parent) / "main"])):
                self.assertEqual(mto.flags(), ("-std=metal4.0", "-F", str(fw.resolve())))
            with patch.object(mto, "checkouts", lambda: iter([Path(self.inc.parent) / "wt"])):
                with self.assertRaisesRegex(FileNotFoundError, "make sdks"):
                    mto.flags()

    def test_checkouts_finds_the_main_checkout_of_a_worktree(self):
        from cases import modern_tensor_ops as mto
        roots = list(mto.checkouts())
        self.assertEqual(roots[0], Path(mto.__file__).resolve().parents[5])
        self.assertTrue((roots[0] / "tests/metal/native/suite/cases/modern_tensor_ops.py").is_file())
        if (roots[0] / ".git").is_file():
            self.assertEqual(len(roots), 2)
            self.assertTrue((roots[1] / ".git").is_dir())

    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_cases_tables_flags_and_dispatches(self, _compile):
        from cases import modern_tensor_ops as mto
        with patch.dict("os.environ", {"S3D_MPP_HEADERS": str(self.inc)}):
            cases = {f.__name__: f() for f in mto.MODERN_CASES}
        self.assertEqual(sorted(c.name for c in cases.values()),
                         ["modern_tensor_ops_matmul_accumulate", "modern_tensor_ops_matmul_cooperative",
                          "modern_tensor_ops_matmul_float_edges", "modern_tensor_ops_matmul_half_float",
                          "modern_tensor_ops_matmul_inline", "modern_tensor_ops_matmul_transpose_half"])
        # tensors in each case's table (one P_PATCH each); the inline case builds its tensors in the kernel
        tensors = {"tensor_ops_matmul_half_float": 3, "tensor_ops_matmul_float_edges": 3,
                   "tensor_ops_matmul_transpose_half": 3, "tensor_ops_matmul_accumulate": 3,
                   "tensor_ops_matmul_inline": 0, "tensor_ops_matmul_cooperative": 4}
        groups = {"tensor_ops_matmul_half_float": (1, 1, 1), "tensor_ops_matmul_float_edges": (2, 2, 1),
                  "tensor_ops_matmul_transpose_half": (1, 1, 1), "tensor_ops_matmul_accumulate": (1, 1, 1),
                  "tensor_ops_matmul_inline": (1, 1, 1), "tensor_ops_matmul_cooperative": (2, 2, 1)}
        for key, c in cases.items():
            with self.subTest(case=key):
                for name, stage, src, extra in c.functions.values():
                    self.assertEqual((stage, extra), ("kernel", ("-std=metal4.0", "-I", str(self.inc.resolve()))))
                    self.assertIn("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>", src)
                    self.assertIn("matmul2d<desc, execution_simdgroups<4>> op;", src)
                recs = [(op, body) for _, op, body in precheck.records(c.encode())]
                self.assertEqual(sum(op == wire.P_PATCH for op, _ in recs), tensors[key])
                self.assertEqual(c.checks, ["c-and-tail"])
                # wire.dispatch_threadgroups: the grid in threadgroups, then 128 x 1 x 1 threads each
                self.assertTrue(any(pack("<6Q", *groups[key], 128, 1, 1) in body for _, body in recs), groups[key])

    def test_expected_values_are_exact(self):
        # every product and partial sum must be an integer that half carries exactly (|v| <= 2048)
        from cases import modern_tensor_ops as mto
        worst = 0
        for m, n, k in ((64, 32, 16), (96, 40, 20), (64, 32, 24), (64, 32, 8), (48, 24, 16), (128, 64, 16)):
            for y in range(m):
                for x in range(n):
                    s = 0
                    for kk in range(k):
                        s += mto.a_value(kk, y) * mto.b_value(x, kk)
                        worst = max(worst, abs(s))
                    v = 2 * s + mto.c_value(x, y) + x % mto.TILE_N - 2 * (y % mto.TILE_M)   # cooperative epilogue
                    worst = max(worst, abs(s + mto.c_value(x, y)), abs(v))
        self.assertLessEqual(worst, 2048)
        self.assertEqual(mto.product(3, 5, 4), sum(mto.a_value(kk, 5) * mto.b_value(3, kk) for kk in range(4)))

    def test_fill_places_padding_and_strides(self):
        from cases import modern_tensor_ops as mto
        out = mto.fill([2, 3], [1, 4], lambda x, y: 10 * y + x, 1000)
        self.assertEqual(out, [0, 1, 1000, 1000, 10, 11, 1000, 1000, 20, 21])

    def test_missing_headers_are_build_errors(self):
        """Without S3D_MPP_HEADERS every tensor_ops builder is a named build error, never a skipped case."""
        import build
        import io
        from types import SimpleNamespace
        from cases import modern_tensor_ops as mto
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict("os.environ", {}, clear=False) as env, \
                patch.object(build, "load", lambda family: SimpleNamespace(CASES=mto.MODERN_CASES)), \
                patch.object(sys, "argv", ["build.py", tmp, "--family", "modern"]), \
                patch("sys.stdout", new_callable=io.StringIO) as out, \
                patch("sys.stderr", new_callable=io.StringIO) as err:
            env.pop("S3D_MPP_HEADERS", None)
            env.pop("SDK_IOS", None)
            with patch.object(mto, "checkouts", lambda: iter(())):
                self.assertEqual(build.main(), 1)
        self.assertIn("6 build errors", out.getvalue())
        self.assertIn("modern_tensor_ops.tensor_ops_matmul_inline", err.getvalue())
        self.assertIn("make sdks", err.getvalue())
        self.assertIn("S3D_MPP_HEADERS", err.getvalue())


class F16Blend(unittest.TestCase):
    """cases/colorformats.py: the blended RGBA16Float round-toward-zero cases."""

    @staticmethod
    def f32(x):
        return unpack_from("<f", pack("<f", x))[0]

    @staticmethod
    def half_bits(x, rtz):
        # x is in [0.5, 1) in magnitude: the half ulp there is 2^-11
        k = abs(Fr(x)) * 2048
        n = int(k) if rtz else round(k)
        return (0x3800 + n - 1024) | (0x8000 if x < 0 else 0)

    def test_expected_values_are_f32_blend_then_rtz(self):
        from cases import colorformats as cf
        f = self.f32
        add = [f(f(s) + f(d)) for s, d in zip(cf.F16_BLEND_ADD_IN, cf.F16_BLEND_ADD_CLEAR)]
        sa = f(cf.F16_BLEND_OVER_IN[3])
        over = [f(f(f(s) * sa) + f(f(d) * f(1 - sa))) for s, d in zip(cf.F16_BLEND_OVER_IN[:3], cf.F16_BLEND_OVER_CLEAR)]
        over.append(f(f(sa) + f(f(cf.F16_BLEND_OVER_CLEAR[3]) * f(1 - sa))))
        for got, want, rtz_bits, rne_bits in (
                (add, cf.F16_BLEND_ADD_RTZ, [0x38cc, 0x3999, 0xb8cc, 0x3999], [0x38cd, 0x399a, 0xb8cd, 0x399a]),
                (over, cf.F16_BLEND_OVER_RTZ, [0x38cc, 0x3999, 0xb8cc, 0x3a00], [0x38cd, 0x399a, 0xb8cd, 0x3a00])):
            self.assertEqual([self.half_bits(v, True) for v in got], rtz_bits)
            self.assertEqual([self.half_bits(v, False) for v in got], rne_bits)
            self.assertEqual([unpack_from("<H", pack("<e", v))[0] for v in want], rtz_bits)
        # the clear colours are stored exactly
        for v in cf.F16_BLEND_ADD_CLEAR + cf.F16_BLEND_OVER_CLEAR:
            self.assertEqual(unpack_from("<e", pack("<e", v))[0], v)

    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_cases_blend_states(self, _compile):
        from cases import colorformats as cf
        names = [f().name for f in cf.CASES[-4:]]
        self.assertEqual(names, ["formats_rgba16float_float_output_rtz", "formats_rgba16float_half_output_rne",
                                 "formats_rgba16float_float_blend_add_rtz", "formats_rgba16float_float_blend_over_rtz"])
        B, O = wire.BLEND, wire.BLEND_OP
        fmt = formats.FORMATS["RGBA16Float"].raw
        for make, state in ((cf.f16_float_blend_add_rtz, ("One", "One", "Add", "One", "One", "Add")),
                            (cf.f16_float_blend_over_rtz, ("SourceAlpha", "OneMinusSourceAlpha", "Add",
                                                           "One", "OneMinusSourceAlpha", "Add"))):
            c = make()
            rps = [body for _, op, body in precheck.records(c.encode()) if op == wire.RPS_NEW]
            self.assertEqual(len(rps), 1)
            want = pack("<8I", fmt, 1, B[state[0]], B[state[1]], O[state[2]], B[state[3]], B[state[4]], O[state[5]])
            self.assertIn(want, rps[0])


class MeshAllocation(unittest.TestCase):
    """precheck.allocation_check(): a compiled mesh reply's threadgroup total against the worker's layout line, and
    the zero-slack case that exercises it."""
    LINE = "mesh layout: shared 37 object 336 past 32 total 416"

    @staticmethod
    def reply(total, magic=b"MSH1", at=48):
        return b"AGX1" + bytes(40) + magic + pack("<10I", 16, 8, 2, 5, at, total, 16, 128, 1, 1024) + bytes(8)

    def test_covers(self):
        self.assertEqual(precheck.allocation_check(self.reply(416), ["x", self.LINE]), "")
        self.assertEqual(precheck.allocation_check(self.reply(448, b"MSH2"), [self.LINE]), "")

    def test_short_by_field28_at_an_aligned_total(self):
        # kit gen9-4 on G16G: 48 + 336 = 384, field 28 (32) left out; primitives 4 and up drew all-zero records.
        why = precheck.allocation_check(self.reply(384), [self.LINE])
        self.assertIn("384 < 416", why)

    def test_unchecked_without_a_layout_line(self):
        self.assertIsNone(precheck.allocation_check(self.reply(384), ["native AGX worker: cached"]))

    def test_no_trailer_at_the_object_address(self):
        self.assertIn("no MSH1/MSH2 trailer", precheck.allocation_check(self.reply(416, at=64), [self.LINE]))

    @patch.object(case, "compile_metal", return_value=b"MTLB-fake")
    def test_records_aligned_total_case(self, _compile):
        from cases import modern_geometry as mg
        c = mg.mesh_records_aligned_total()
        writes = [b[24:] for _, op, b in precheck.records(c.encode()) if op == wire.BUF_WRITE]
        order = pack("<12I", 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7)
        self.assertIn(order, writes)
        # every one of the 8 triangles is drawn (triangle t in colour 7 - t): the expected image holds all 8 colours
        check = [b for _, op, b in precheck.records(c.encode()) if op == wire.P_CHECK_TEX]
        self.assertEqual(len(check), 1)
        from cases.common import PALETTE
        store = formats.FORMATS["BGRA8Unorm"]
        for v in PALETTE[:8]:
            self.assertIn(formats.store(store, v) * 4, check[0])


class Runner(unittest.TestCase):
    @unittest.skipUnless(shutil.which("bash"), "bash")
    def test_run_sh_parses(self):
        for script in ("run.sh", "refused.sh", "gdb-case.sh"):
            subprocess.run(["bash", "-n", str(SUITE / script)], check=True)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("awk"), "bash, awk")
    def test_native_result_requires_real_native_work(self):
        script = (SUITE / "run.sh").read_text()
        start = script.index("native_result() {")
        fn = script[start:script.index("\n}", start) + 2]
        fixture = ("mtlvk: native AGX only, translation disabled\n"
                   "mtlvk: direct AGX kernel k\n"
                   "suite: test: 0 render pipelines, 1 compute pipelines, 1 checks, 0 mismatched\n"
                   "mtlvk startup: +0.2 s: pipelines 0 (0 ms in the driver), lowered 0 (0 ms in the translator), "
                   "from the cache dir: 0 lowerings, 0 render records, 0 KB\n")
        def passes(log):
            return subprocess.run(["bash", "-c", fn + "\nnative_result test -"], input=log, text=True).returncode == 0
        self.assertTrue(passes(fixture))
        for old, new in (("only", "optional"), ("lowered 0", "lowered 1"), ("0 render records", "1 render records"),
                         ("direct AGX kernel", "compute pipeline"), ("1 checks", "0 checks"),
                         ("0 mismatched", "1 mismatched"), ("test:", "other:")):
            with self.subTest(old=old):
                self.assertFalse(passes(fixture.replace(old, new)))
        for extra in ("mtlvk: draw skipped", "mtlvk: skipping dispatch", "mtlvk: NATIVE REFUSAL", fixture):
            with self.subTest(extra=extra):
                self.assertFalse(passes(fixture + extra))

    def test_every_family_module_exports_cases(self):
        import build
        import importlib
        for path in sorted((SUITE / "cases").glob("*.py")):
            if path.stem.startswith("_"):
                continue
            mod = importlib.import_module(f"cases.{path.stem}")
            if not hasattr(mod, "CASES"):
                continue   # helpers
            self.assertIn(path.stem, build.FAMILIES + build.EXTENDED + build.APART, f"{path.name} defines CASES but build.py does not run it")
            self.assertTrue(mod.CASES and all(callable(f) for f in mod.CASES), path.name)

    def test_build_counts_a_raising_builder_whatever_only_says(self):
        """A builder that raises has no case name yet: --only must not hide it (compute-dylib's NameError)."""
        import build
        import io
        from types import SimpleNamespace
        from unittest import mock

        def dylib_render():
            raise NameError("undefined helper")
        dylib_render.__module__ = "cases.modern_compute"
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(build, "load", lambda family: SimpleNamespace(CASES=[dylib_render])), \
                mock.patch.object(sys, "argv", ["build.py", tmp, "--only", "^modern_dylib_", "--family", "modern"]), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertEqual(build.main(), 1)
        self.assertIn("1 build errors", out.getvalue())
        self.assertIn("modern_compute.dylib_render", err.getvalue())


if __name__ == "__main__":
    unittest.main()

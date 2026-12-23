"""Synthetic tests for native graphics stage linkage, with no Apple binaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bindings import Table
from linkage import (OBJECT_CONSTANT_FRAME, POINT_SIZE, VERTEX_CONSTANT_FRAME, launch, linkage_blob, relocate_vertex,
                     stencil_vertex, varyings)
from test_bindings import flatbuffer


def table(fields):
    return Table(bytes(flatbuffer(fields)))


def interface(slots, point=False, w=False, *, clip=0, layer=0, viewport=0, size=None,
              coord=False, primitive=False, weights=()):
    """Supply user varyings in argument order as (unpacked slot, width, mode[, half]).

    Records carry Apple's unpacked and packed locations in 16-bit units, the
    vertex side its per-class counts (16-bit smooth/flat/linear, then 32-bit).
    """
    slots = [(*s, 0) if len(s) == 3 else s for s in slots]
    n32 = sum(width for _, width, _, half in slots if not half)
    packed, halves = {}, 0
    for i in sorted(range(len(slots)), key=lambda i: slots[i][0]):
        offset, width, _, half = slots[i]
        packed[i] = 2 * n32 + halves if half else 2 * offset
        halves += width if half else 0
    entries = [{4: f"out{i}".encode(), 2: offset * 2, 1: packed[i], 3: mode, 0: half}
               for i, (offset, _, mode, half) in enumerate(slots)]
    counts = [0] * 6
    for _, width, mode, half in slots:
        if mode < 3:
            counts[mode + 3 * (1 - half)] += width
    words = sum(counts[3:]) + sum((h + 1) // 2 for h in counts[:3])
    cf = [{2: 1}] if w else []
    base = int(w)
    if point and coord:
        cf.append({0: 5, 2: 2, 3: base})
        base += 2
    if primitive:
        cf.append({0: 7, 2: 1, 3: base})
        base += 1
    for kind in weights:
        cf.append({0: 8, 1: kind, 2: 2, 3: base})
        base += 2
    for i, (_, width, _, _) in enumerate(slots):
        cf.append({0: 1, 1: i, 2: width, 3: base})
        base += width
    if size is None:
        size = 4 + words + point + bool(layer or viewport) + clip
    vertex = {9: entries, 2: int(point), 3: size, 5: clip, 6: dict(enumerate(counts))}
    return (vertex, {2: list(range(len(entries))), 3: entries}, {0: base, 2: cf},
            {0: viewport, 1: layer})


class LinkageTests(unittest.TestCase):
    def blob(self, data, *, linked_count=None, rooted=False, empty=False):
        vertex, fragment, cf, arch = data
        shader = {0: 4, 26: [{0: b"agc.main.constant_program", 2: 1, 3: []}]}
        # The empty root and the secondary linked coefficient
        # table at byte 32 have independent vtables in GPU_METADATA_2.
        linked = {1: cf[0] if linked_count is None else linked_count, 2: cf[2]}
        if rooted:
            # Or the root references it from field 0, beside the release mask.
            md2 = bytes(flatbuffer({0: linked, 1: 0x2f2}))
        elif empty:
            # RealityKit's PBR: release 0 is the default, so the root is empty (a
            # four-byte vtable) and the linked table's vtable follows it at
            # byte 14, its table at byte 24.
            linked = flatbuffer(linked)
            pos = Table(linked).pos
            vtable = pos - int.from_bytes(linked[pos:pos + 4], "little")
            size = int.from_bytes(linked[vtable:vtable + 2], "little")
            table = bytearray(linked[pos:])
            table[:4] = size.to_bytes(4, "little")
            md2 = bytes.fromhex("08000000" "04000600" "04000000" "0000") + linked[vtable:pos][:size] + table
            self.assertEqual(14 + size, 24)
        else:
            linked = flatbuffer(linked)
            self.assertEqual(Table(linked).pos, 24)
            md2 = bytes.fromhex("0c000000080004000000000008000000") + linked[8:]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "g15s.vertex.GPU_LD_MD").write_bytes(flatbuffer({1: vertex}))
            (directory / "g15s.vertex.GPU_ARCH_LD_MD").write_bytes(flatbuffer({0: arch}))
            (directory / "g15s.fragment.GPU_LD_MD").write_bytes(flatbuffer({5: fragment}))
            (directory / "g15s.vertex.GPU_METADATA").write_bytes(flatbuffer({0: shader}))
            (directory / "g15s.fragment.GPU_METADATA").write_bytes(flatbuffer({0: shader, 2: cf}))
            (directory / "g15s.fragment.GPU_METADATA_2").write_bytes(md2)
            return linkage_blob(directory, "g15s")

    def link(self, data):
        return varyings(*map(table, data))

    def test_dynamic_linkage(self):
        self.assertEqual(self.blob(interface([])), bytes([2, 0, 4, 0, 0, 0, 0]))
        self.assertEqual(self.blob(interface([(2, 2, 2), (0, 2, 2)])),
                         bytes([2, 0, 8, 4, 2, 0, 2, 1, 9, 0, 9]))
        point = interface([(0, 2, 0), (4, 2, 0), (2, 2, 0), (6, 2, 0), (8, 4, 0)],
                          point=True, w=True, coord=True)
        self.assertEqual(self.blob(point),
                         bytes([2, 1, 17, 15, 5, 0, 7, 0xf0, 0, 0xf2, 1,
                                0, 1, 2, 1, 1, 1, 3, 1, 4, 3]))
        mixed = interface([(1, 1, 0), (0, 1, 0), (3, 1, 0), (4, 1, 1), (2, 1, 1)], w=True)
        self.assertEqual(self.blob(mixed),
                         bytes([2, 0, 9, 6, 5, 0, 6, 0xf0, 0, 1, 0, 0, 0, 3, 0, 4, 4, 2, 4]))
        with self.assertRaisesRegex(ValueError, "linked coefficient"):
            self.blob(point, linked_count=14)
        self.assertEqual(self.blob(point, rooted=True), self.blob(point))
        self.assertEqual(self.blob(point, empty=True), self.blob(point))
        with self.assertRaisesRegex(ValueError, "linked coefficient"):
            self.blob(point, linked_count=14, empty=True)
        with self.assertRaisesRegex(ValueError, "linked coefficient"):
            self.blob(point, linked_count=14, rooted=True)

    def test_fragment_input_order(self):
        # Home 0x63a: the vertex writes texcoord0 then texcoord1; the fragment
        # lists texcoord1 first and maps its records to its arguments with
        # the permutation [1, 0]. CF indices name the arguments, so CF base 1
        # (index 1) is texcoord1 in physical slot 1.
        vertex, fragment, cf, arch = interface([(0, 2, 0), (2, 2, 0)], w=True)
        w, first, second = cf[2]
        glass = (vertex, {2: [1, 0], 3: fragment[3][::-1]},
                 {**cf, 2: [w, {**second, 3: 1}, {**first, 3: 3}]}, arch)
        self.assertEqual(self.blob(glass), bytes([2, 0, 8, 5, 2, 0, 3, 0xf0, 0, 1, 1, 0, 1]))
        # Fragment arguments declared in another order than the vertex
        # outputs, identity permutation: Metal links them by name.
        vertex, fragment, cf, arch = interface([(0, 2, 0), (2, 3, 0)], w=True)
        w, a, b = cf[2]
        swapped = (vertex, {2: [0, 1], 3: fragment[3][::-1]},
                   {**cf, 2: [w, {**b, 1: 0, 3: 1}, {**a, 1: 1, 3: 4}]}, arch)
        self.assertEqual(self.blob(swapped), bytes([2, 0, 9, 6, 2, 0, 3, 0xf0, 0, 1, 2, 0, 1]))
        _, fs, _ = self.link(swapped)
        self.assertIn(".cf_base = 1, .count = 3, .slot = VARYING_SLOT_VAR0 + 1", fs)
        self.assertIn(".cf_base = 4, .count = 2, .slot = VARYING_SLOT_VAR0 + 0", fs)
        # Any permutation: argument k (CF index k) reads record ordinals[k]
        # (a video fragment of RealityKit, fam5 0x1579). Here CF index 0 is
        # record 1 in physical slot 1, then record 2, then record 0.
        three = interface([(0, 1, 0), (1, 1, 0), (2, 1, 0)], w=True)
        cycled = (three[0], {**three[1], 2: [1, 2, 0]}, *three[2:])
        self.assertEqual(self.blob(cycled), bytes([2, 0, 7, 4, 3, 0, 4, 0xf0, 0, 1, 0, 2, 0, 0, 0]))
        # Widths that only the inverse reading fits leave the layout non-contiguous.
        mixed = interface([(0, 1, 0), (1, 2, 0), (3, 1, 0)], w=True)
        w, a, b, c = mixed[2][2]
        inverse = (mixed[0], {**mixed[1], 2: [1, 2, 0]},
                   {**mixed[2], 2: [w, {**a, 3: 1}, {**b, 3: 2}, {**c, 3: 4}]}, mixed[3])
        with self.assertRaisesRegex(ValueError, "UVS layout|coefficient"):
            self.blob(inverse)
        for ordinals in ([0, 0, 1], [0, 1]):
            with self.subTest(ordinals=ordinals), \
                    self.assertRaisesRegex(ValueError, "input permutation"):
                self.link((three[0], {**three[1], 2: ordinals}, *three[2:]))
        with self.assertRaisesRegex(ValueError, "non-contiguous UVS"):
            self.blob(interface([(0, 2, 2), (1, 2, 2)]))

    def test_builtin_fragment_inputs(self):
        # a material fragment of SceneKit (M4 fam3 0x229d): the varyings, then an
        # argument with no record (~0), which names no CF index; or only that
        # argument (0x226a, 0x2281: no varyings).
        none = 0xFFFFFFFF
        two = interface([(0, 3, 0), (3, 3, 0)], w=True)
        trailing = (two[0], {**two[1], 2: [0, 1, none]}, *two[2:])
        self.assertEqual(self.blob(trailing), self.blob(two))
        self.assertEqual(self.link(trailing), self.link(two))
        bare = interface([])
        self.assertEqual(self.blob((bare[0], {**bare[1], 2: [none]}, *bare[2:])), self.blob(bare))
        # A built-in before a varying still takes its argument's CF index
        # (the same fragment, fam5 0x157e: its one record is
        # argument 3 of 8 and CF index 3).
        w, first, second = two[2][2]
        shifted = {**two[2], 2: [w, {**first, 1: 1}, {**second, 1: 2}]}
        for ordinals in ([none, 0, 1], [none, 0, 1, none]):
            with self.subTest(ordinals=ordinals):
                inner = (two[0], {**two[1], 2: ordinals}, shifted, two[3])
                self.assertEqual(self.blob(inner), self.blob(two))
                self.assertEqual(self.link(inner), self.link(two))
        gap = (two[0], {**two[1], 2: [0, none, 1]}, {**two[2], 2: [w, first, {**second, 1: 2}]}, two[3])
        self.assertEqual(self.blob(gap), self.blob(two))
        # A CF index that names the built-in reads no record.
        with self.assertRaisesRegex(ValueError, "coefficient"):
            self.link((two[0], {**two[1], 2: [none, 0, 1]}, *two[2:]))

    def test_half_varyings(self):
        # vout-half: h half4, g half2, k half, all smooth.
        data = interface([(2, 4, 0, 1), (0, 2, 0, 1), (6, 1, 0, 1)], w=True)
        self.assertEqual(data[0][3], 8)
        self.assertEqual([e[1] for e in data[0][9]], [2, 0, 6])
        self.assertEqual(self.blob(data),
                         bytes([2, 0, 8, 8, 3, 0, 4, 0xf0, 0, 1, 0x13, 0, 0x11, 2, 0x10]))
        vs, fs, remap = self.link(data)
        self.assertEqual(remap, {})
        self.assertIn("uvs->user_size = 4;", vs)
        self.assertEqual(vs.count("written_16"), 3)
        self.assertIn("uvs->group_offs[UVS_PSIZ] = 8;", vs)
        # Every interpolation class beside 32-bit ones (vout-half-modes): the
        # 16-bit classes are padded to words, so 2 + 2 + 1 + 1 words.
        modes = interface([(2, 1, 0, 1), (6, 1, 1, 1), (7, 1, 2, 1), (3, 3, 0, 1),
                           (1, 1, 2), (0, 1, 1)], w=True)
        self.assertEqual(modes[0][3], 10)
        self.assertEqual([e[1] for e in modes[0][9]], [4, 8, 9, 5, 2, 0])
        self.assertEqual(self.blob(modes)[:7], bytes([2, 0, 10, 9, 6, 0, 7]))
        # Apple's metadata puts a 16-bit varying after the classes it packs.
        for bad in (interface([(0, 1, 1, 1), (1, 1, 0, 1)], w=True),
                    interface([(0, 1, 0, 1), (1, 1, 0)], w=True)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.link(bad)
        wrong = interface([(0, 2, 0, 1)], w=True)
        wrong[0][6][0] = 1
        with self.assertRaisesRegex(ValueError, "class counts"):
            self.link(wrong)
        moved = interface([(0, 2, 0, 1)], w=True)
        moved[0][9][0][1] = 1
        with self.assertRaisesRegex(ValueError, "16-bit varying location"):
            self.link(moved)

    def test_vertex_groups(self):
        # vout-all-groups: f flat 32-bit, h half2, point size, layer, 3 clips.
        data = interface([(1, 2, 0, 1), (0, 1, 1)], point=True, w=True, clip=3, layer=1)
        self.assertEqual(data[0][3], 11)
        self.assertEqual(self.blob(data),
                         bytes([2, 3, 11, 4, 2, 3, 3, 0xf0, 0, 1, 0x11, 0, 4]))
        vs, fs, _ = self.link(data)
        self.assertIn("uvs->group_offs[UVS_PSIZ] = 6;", vs)
        self.assertIn("uvs->group_offs[UVS_LAYER_VIEWPORT] = 7;", vs)
        self.assertIn("uvs->group_offs[UVS_CLIP_DIST] = 8;", vs)
        self.assertIn("cfg.viewport_target = cfg.render_target = 1; cfg.clip_distance_plane_0 = true;"
                      " cfg.clip_distance_plane_1 = true; cfg.clip_distance_plane_2 = true; }", vs)
        self.assertIn("VARYING_BIT_LAYER", vs)
        self.assertNotIn("VARYING_BIT_VIEWPORT", vs)
        self.assertIn("s->info.clip_distance_array_size = 3;", vs)
        # Viewport alone still takes the shared word.
        self.assertEqual(self.blob(interface([], viewport=1)), bytes([2, 4, 5, 0, 0, 0, 0]))
        self.assertEqual(self.blob(interface([], viewport=1, layer=1)), bytes([2, 6, 5, 0, 0, 0, 0]))
        self.assertEqual(self.blob(interface([(0, 2, 2)], clip=8)),
                         bytes([2, 0, 14, 2, 1, 8, 1, 0, 9]))
        for bad in (interface([], clip=1, size=4), interface([], viewport=1, size=4),
                    interface([], clip=9), interface([], layer=2)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.blob(bad)

    def test_generated_sources(self):
        # [[primitive_id]] and [[point_coord]] read without W.
        self.assertEqual(self.blob(interface([], primitive=True)),
                         bytes([2, 0, 4, 1, 0, 0, 1, 0xf3, 4]))
        self.assertEqual(self.blob(interface([], point=True, coord=True)),
                         bytes([2, 1, 5, 2, 0, 0, 1, 0xf2, 1]))
        _, fs, _ = self.link(interface([(0, 1, 1)], primitive=True))
        self.assertIn(".cf_base = 0, .count = 1, .slot = VARYING_SLOT_PRIMITIVE_ID}", fs)
        self.assertIn(".cf_base = 1, .count = 1, .slot = VARYING_SLOT_VAR0 + 0, .smooth = 0", fs)
        vs, fs, cf, arch = interface([], primitive=True)
        cf[2][0][2] = 2
        with self.assertRaisesRegex(ValueError, "unsupported coefficient binding"):
            self.link((vs, fs, cf, arch))

    def test_barycentric_weights(self):
        # Apple reads the weights over w without 1/W where nothing else needs 1/W.
        self.assertEqual(self.blob(interface([], weights=[0])), bytes([2, 0, 4, 2, 0, 0, 1, 0xf4, 1]))
        self.assertEqual(self.blob(interface([], weights=[1])), bytes([2, 0, 4, 2, 0, 0, 1, 0xf5, 9]))
        every = interface([(0, 3, 0)], w=True, primitive=True, weights=[0, 1])
        self.assertEqual(self.blob(every), bytes([2, 0, 7, 9, 1, 0, 5, 0xf0, 0, 0xf3, 4, 0xf4, 1, 0xf5, 9, 0, 2]))
        _, fs, _ = self.link(every)
        self.assertIn(".reads_barycentrics = 1", fs)
        self.assertIn(".cf_base = 2, .count = 2, .slot = AGX_BARYCENTRIC_PERSP_SLOT, .smooth = true, .perspective = 1", fs)
        self.assertIn(".cf_base = 4, .count = 2, .slot = AGX_BARYCENTRIC_LINEAR_SLOT, .smooth = true, .perspective = 0", fs)
        self.assertIn(".reads_barycentrics = 0", self.link(interface([(0, 3, 0)], w=True))[1])
        for weights in ([0, 0], [2]):
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "unsupported coefficient binding"):
                self.link(interface([], weights=weights))
        vs, fs, cf, arch = interface([], weights=[0])
        cf[2][0][2] = cf[0] = 3
        with self.assertRaisesRegex(ValueError, "unsupported coefficient binding"):
            self.link((vs, fs, cf, arch))

    def test_depth_and_reciprocal_w(self):
        vs, fs, cf, arch = interface([], w=True)
        cf[0] = 2
        cf[2].insert(0, {0: 6, 2: 1, 3: 1})
        self.assertEqual(self.blob((vs, fs, cf, arch)), bytes([2, 0, 4, 2, 0, 0, 2, 0xf0, 0, 0xf1, 0]))
        _, init, _ = varyings(*map(table, (vs, fs, cf)))
        self.assertIn(".reads_z = 1", init)
        self.assertLess(init.index(".offset = 3"), init.index(".offset = 2"))
        cf[2][0][3] = 0
        with self.assertRaises(ValueError):
            self.blob((vs, fs, cf, arch))

    def two_runs(self, tested):
        """A fragment made for two runs: 1/W, argument 0 (TESTED: slot, width, mode), Z, and a vec3."""
        slot, width, mode = tested
        data = interface([tested, (0 if slot else width, 3, 0)], w=True)
        data[2][2][1:] = [{0: 1, 1: 0, 2: width, 3: 1}, {0: 6, 2: 1, 3: 1 + width}, {0: 1, 1: 1, 2: 3, 3: 2 + width}]
        data[2][0] = 5 + width
        return data

    def test_depth_behind_what_the_coverage_run_reads(self):
        # Maps' ground: 1/W, the tile coordinate that decides the discard, Z, then the varyings of the shading run.
        ground = self.two_runs((3, 2, 0))
        self.assertEqual(self.blob(ground), bytes([2, 0, 9, 7, 2, 0, 4, 0xf0, 0, 1, 1, 0xf1, 0, 0, 2]))
        _, fs, _ = self.link(ground)
        self.assertIn(".cf_base = 3, .count = 1, .slot = VARYING_SLOT_POS, .offset = 2", fs)
        self.assertIn(".cf_base = 4, .count = 3, .slot = VARYING_SLOT_VAR0 + 0", fs)
        self.assertIn(".reads_z = 1", fs)
        # A flat and a linear one in its place.
        self.assertEqual(self.blob(self.two_runs((3, 1, 1)))[7:], bytes([0xf0, 0, 1, 4, 0xf1, 0, 0, 2]))
        self.assertEqual(self.blob(self.two_runs((3, 2, 2)))[7:], bytes([0xf0, 0, 1, 9, 0xf1, 0, 0, 2]))
        # Z twice, Z of two words, and 1/W behind a binding stay refused.
        for change in (lambda cf: cf[2].append({0: 6, 2: 1, 3: 7}), lambda cf: cf[2][2].update({2: 2}),
                       lambda cf: cf.update({2: [{0: 1, 1: 0, 2: 2}, {2: 1, 3: 2}, *cf[2][2:]]})):
            bad = self.two_runs((3, 2, 0))
            change(bad[2])
            bad[2][0] = sum(c[2] for c in bad[2][2])
            with self.subTest(coefficients=bad[2]), self.assertRaises(ValueError):
                self.link(bad)

    def stencil(self, vertex, arch):
        shader = {0: 4, 26: [{0: b"agc.main.constant_program", 2: 1, 3: []}]}
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "g15s.vertex.GPU_LD_MD").write_bytes(flatbuffer({1: vertex}))
            (directory / "g15s.vertex.GPU_ARCH_LD_MD").write_bytes(flatbuffer({0: arch}))
            (directory / "g15s.vertex.GPU_METADATA").write_bytes(flatbuffer({0: shader}))
            return stencil_vertex(directory, "g15s")

    def test_vertex_only(self):
        # A position-only stencil pass keeps linkage version 1.
        vertex, _, _, arch = interface([])
        info, blob = self.stencil(vertex, arch)
        self.assertEqual(blob, bytes([1, 0, 4, 0, 0]))
        self.assertEqual((info["remap"], info["vs"]["gprs"]), ({}, 8))
        self.assertEqual(self.stencil(*interface([], point=True)[::3])[1], bytes([1, 1, 5, 0, 0]))
        # RealityKit's stencil grid and occlusion query without a fragment
        # (M4 fam5 0x1561, 0x1581): 5 UVS words, position and the
        # layer/viewport word holding the viewport index.
        self.assertEqual(self.stencil(*interface([], viewport=1)[::3])[1],
                         bytes([2, 4, 5, 0, 0, 0, 0]))
        self.assertEqual(self.stencil(*interface([], layer=1, clip=2)[::3])[1],
                         bytes([2, 2, 7, 0, 0, 2, 0]))
        # Apple drops varyings nothing reads; one that is still written has
        # no UVS words the linkage could name.
        with self.assertRaisesRegex(ValueError, "vertex-only stage writes varyings"):
            self.stencil(*interface([(0, 1, 1)])[::3])
        counted = interface([])[0]
        counted[6] = {4: 1}
        with self.assertRaisesRegex(ValueError, "vertex-only stage writes varyings"):
            self.stencil(counted, interface([])[3])
        with self.assertRaisesRegex(ValueError, "vertex size disagrees"):
            self.stencil(*interface([], viewport=1, size=4)[::3])
        for bad in (interface([], layer=2), interface([], clip=9)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid vertex output"):
                self.stencil(*bad[::3])

    def test_units(self):
        shader = {0: 96, 14: 48, 31: 32, 37: 4, 38: 368, 41: 48, 42: 256,
                  26: [{0: b"agc.main.constant_program", 2: 94, 3: [8, 9, 10, 11]}]}
        self.assertEqual(launch(table(shader)), dict(gprs=192, pre_gprs=188, staging=184,
                                                   pre_staging=2, scratch=48, pre_scratch=32))
        for field, value in ((0, 129), (31, 16), (38, 365), (42, 400), (41, 52)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                launch(table({**shader, field: value}))
        # A constant program with branches (".cfg") launches with the same sizes.
        cfg = {**shader, 26: [{**shader[26][0], 0: b"agc.main.constant_program.cfg"}]}
        self.assertEqual(launch(table(cfg)), launch(table(shader)))
        with self.assertRaisesRegex(ValueError, "unexpected constant program"):
            launch(table({**shader, 26: [{**shader[26][0], 0: b"agc.main.thread_invariants"}]}))

    def test_constant_program_spills(self):
        # Four inputs take 32 bytes, and what the program spills lies behind them.
        def sizes(frame, limit=None, live=(8, 9, 10, 11)):
            shader = {0: 96, 31: frame, 26: [{0: b"agc.main.constant_program", 2: 94, 3: list(live)}]}
            return launch(table(shader), *(() if limit is None else (limit,)))["pre_scratch"]
        for frame, limit in ((32, None), (48, None), (4096, None), (352, VERTEX_CONSTANT_FRAME), (32, OBJECT_CONSTANT_FRAME)):
            with self.subTest(frame=frame, limit=limit):
                self.assertEqual(sizes(frame, limit), frame)
        self.assertEqual(sizes(0, OBJECT_CONSTANT_FRAME, ()), 0)
        for frame, limit, live, error in ((4112, None, (8, 9, 10, 11), "spills 4080 bytes behind 32 of inputs.*frame of 4096"),
                                          (368, VERTEX_CONSTANT_FRAME, (8, 9, 10, 11), "frame of 360"),
                                          (48, OBJECT_CONSTANT_FRAME, (8, 9, 10, 11), "spills 16 bytes.*frame of 32"),
                                          (16, None, (), "spills 16 bytes behind 0"),  # no inputs, no frame that the launch knows
                                          (40, None, (8, 9, 10, 11), "invalid launch sizes"),
                                          (16, None, (8, 9, 10, 11), "invalid launch sizes")):
            with self.subTest(frame=frame, limit=limit), self.assertRaisesRegex(ValueError, error):
                sizes(frame, limit, live)

    def test_point_and_reordered_coordinates(self):
        data = interface([(0, 2, 0), (4, 2, 0), (2, 2, 0), (6, 2, 0), (8, 4, 0)],
                         point=True, w=True, coord=True)
        vs, fs, remap = self.link(data)
        self.assertEqual(remap, {})
        self.assertIn("uvs->size = 17;", vs)
        self.assertIn("uvs->group_offs[UVS_PSIZ] = 16;", vs)
        self.assertIn(".nr_cf = 15, .nr_bindings = 7", fs)
        self.assertIn(".cf_base = 0, .count = 1, .slot = VARYING_SLOT_POS, .offset = 3", fs)
        self.assertIn(".cf_base = 1, .count = 2, .slot = VARYING_SLOT_PNTC", fs)
        for base, slot, width in [(3, 0, 2), (5, 2, 2), (7, 1, 2), (9, 3, 2), (11, 4, 4)]:
            self.assertIn(f".cf_base = {base}, .count = {width}, .slot = VARYING_SLOT_VAR0 + {slot}, "
                          ".smooth = 1, .perspective = 1", fs)

    def test_point_size_only(self):
        # suite raster_points: the vertex writes [[position]] and
        # [[point_size]], the fragment reads no input. The point size is UVS
        # word 4, and flag bit 0 is what mtlvk reads to rasterize point lists
        # (metal2vulkan render/agx/dynamic.rs writes_point_size).
        data = interface([], point=True)
        self.assertEqual(self.blob(data), bytes([2, POINT_SIZE, 5, 0, 0, 0, 0]))
        vs, fs, remap = self.link(data)
        self.assertEqual((fs, remap), ("", {}))
        for line in ("uvs->components[VARYING_SLOT_PSIZ] = 1;", "uvs->size = 5;",
                     "uvs->group_offs[UVS_PSIZ] = 4;", "cfg.point_size = 1;"):
            self.assertIn(line, vs)
        self.assertFalse(self.blob(interface([]))[1] & POINT_SIZE)
        # A point size word the vertex size leaves out is refused.
        with self.assertRaisesRegex(ValueError, "vertex size disagrees"):
            self.blob(interface([], point=True, size=4))

    def test_empty_and_linear(self):
        vs, fs, remap = self.link(interface([]))
        self.assertIn("uvs->size = 4;", vs)
        self.assertEqual((fs, remap), ("", {}))
        _, fs, remap = self.link(interface([(2, 2, 2), (0, 2, 2)]))
        self.assertEqual(remap, {})
        self.assertIn(".cf_base = 0, .count = 2, .slot = VARYING_SLOT_VAR0 + 1", fs)
        self.assertEqual(fs.count("interp.linear"), 2)

    def test_partition(self):
        data = interface([(1, 1, 0), (0, 1, 0), (3, 1, 0), (4, 1, 1), (2, 1, 1)], w=True)
        _, fs, remap = self.link(data)
        self.assertEqual(fs.count("interp.flat"), 2)
        self.assertEqual([remap[i] for i in range(9)], [0, 1, 2, 3, 4, 5, 7, 6, 8])
        # 16-bit words after an unpartitioned 32-bit range keep their place.
        data = interface([(1, 1, 0), (0, 1, 1), (2, 2, 0, 1)], w=True)
        _, _, remap = self.link(data)
        self.assertEqual([remap[i] for i in range(7)], [0, 1, 2, 3, 5, 4, 6])
        with self.assertRaises(ValueError):
            relocate_vertex("g15s", b"", remap, None)
        with self.assertRaises(ValueError):
            relocate_vertex("g15s", b"", {0: 0, 1: 0}, None)

    def test_refuse_invalid_interface(self):
        vs, fs, cf, arch = interface([(0, 2, 2), (2, 2, 2)])
        # Records listed in another order, by themselves or through the
        # permutation, are the same names: CF index 0 then reads out1.
        for reordered in ({**fs, 3: fs[3][::-1]}, {**fs, 2: [1, 0]}):
            _, linked, _ = self.link((vs, reordered, cf, arch))
            self.assertIn(".cf_base = 0, .count = 2, .slot = VARYING_SLOT_VAR0 + 1", linked)
        moved = [dict(e) for e in fs[3]]
        moved[1][2] = 6
        invalid = [
            ({**vs, 3: 9}, fs, cf, arch),
            (vs, {**fs, 3: moved}, cf, arch),
            (vs, {**fs, 3: [fs[3][0], fs[3][0]]}, cf, arch),
            interface([(0, 2, 0)]),
            (vs, fs, {**cf, 0: 3}, arch),
            (vs, fs, {**cf, 2: [cf[2][0], {**cf[2][1], 3: 1}]}, arch),
            (vs, fs, {**cf, 2: [cf[2][0], {**cf[2][1], 1: 0}]}, arch),
            interface([(0, 2, 2), (1, 2, 2)]),
            interface([(0, 1, 3)]),
        ]
        for example in invalid:
            with self.subTest(example=example), self.assertRaises(ValueError):
                self.link(example)

    @patch("relocate.isa")
    @patch("relocate.instructions")
    def test_uvsw_round_trip(self, instructions, isa):
        machine = isa.return_value
        isa.return_value = machine, []
        def fields(i):
            return [0] * 15 + [i] + [0] * 7 + [1]
        def stores():
            yield 0, 5, "uvsw", 1, fields(0)
            yield 1, 5, "uvsw", 1, fields(1)
        machine.C.compose.side_effect = lambda form, f: bytes([f[15]])
        machine.decode.side_effect = lambda data, forms: (forms[0], fields(data[0]))
        instructions.side_effect = lambda *args: stores()
        args = "g15s", bytes([0, 1]), {0: 1, 1: 0}, Path(".")
        self.assertEqual(relocate_vertex(*args), bytes([1, 0]))
        machine.decode.side_effect = lambda data, forms: (forms[0], fields(0))
        with self.assertRaises(ValueError):
            relocate_vertex(*args)


if __name__ == "__main__":
    unittest.main()

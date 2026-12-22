"""The four suite cases with linked intersection functions, traced on the CPU from their own request streams.

The model follows the launch rt_layout.md ("Linked intersection functions") gives them: a launch reaches a bounding
box only with flag 32, every candidate of the class runs the kernel's linked leaf, and the leaf of a triangle class
accepts an opaque triangle without asking the user's function. Each case's expected bytes must come out of that model,
and must not come out of the launches the first attempt used, so that a run on hardware tells them apart.
"""
from pathlib import Path
from struct import iter_unpack, pack, unpack_from
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent / "suite")]
import case  # noqa: E402
import wire  # noqa: E402
import intersection  # noqa: E402
from cases import modern_geometry, modern_rt  # noqa: E402

NONE, OPAQUE, NON_OPAQUE = range(3)   # forced_opacity
BOXES_SEEN = 32                       # launch flag: bounding boxes are not culled


class Scene:
    """The buffers, structures, table and checks a case's records build."""

    def __init__(self, c):
        self.data, self.built, self.table, self.checks = {}, {}, {}, []
        self.functions = {i: name for i, (name, *_) in c.functions.items()}
        for op, body in c.records:
            if op == wire.BUF_NEW:
                ident, length = unpack_from("<2Q", body)
                self.data[ident] = bytearray(length)
            elif op == wire.BUF_WRITE:
                ident, offset, length = unpack_from("<3Q", body)
                self.data[ident][offset:offset + length] = body[24:24 + length]
            elif op == wire.IFT_SET:
                _, first, count = unpack_from("<QII", body)
                self.leaves = [self.functions[f] for f in unpack_from(f"<{count}Q", body, 16)]
            elif op == wire.IFT_SET_BUFFER:
                _, buf, offset, index, _ = unpack_from("<3Q2I", body)
                self.table[index] = bytes(self.data[buf][offset:])
            elif op == wire.P_CHECK_BUF:
                self.checks.append(self.check(body))
            elif op == wire.CB_COMMIT:
                self.commands(body[24:])
        root, = {v for k, v in self.bound.items() if k == 0}
        self.root = self.built[root]

    @staticmethod
    def check(body):
        n, = unpack_from("<I", body)
        at = 4 + n
        length = unpack_from("<Q", body, at + 16)[0]
        return body[4:at].decode(), body[len(body) - length:]

    def commands(self, body):
        at = 0
        while at < len(body):
            op, size = unpack_from("<II", body, at)
            args = body[at + 8:at + 8 + size]
            at += 8 + size
            if op == wire.C_AS_BUILD:
                self.build(args)
            elif op == wire.C_CS_BEGIN:
                self.bound = {}
            elif op == wire.C_CS_AS:
                ident, index = unpack_from("<QI", args)
                self.bound[index] = ident

    def build(self, args):
        ident, = unpack_from("<Q", args)
        desc = args[24:]
        kind, _, count, _ = unpack_from("<4I", desc)
        out = []
        for g in range(count if kind != 3 else 0):
            if kind == 2:
                buf, offset, stride, n, flags, slot, _ = unpack_from("<3Q4I", desc, 16 + 40 * g)
                out.append([("box", g, p, slot, bool(flags & 1), unpack_from("<6f", self.data[buf], offset + p * stride))
                            for p in range(n)])
        if kind == 1:
            self.assert_one(count)
            buf, offset, stride = unpack_from("<3Q", desc, 16)
            fmt, _, _, _, n, flags, _, _ = unpack_from("<2I2Q4I", desc, 40)
            assert fmt == 30
            out.append([("triangle", 0, p, 0, bool(flags & 1),
                         [unpack_from("<3f", self.data[buf], offset + (3 * p + v) * stride) for v in range(3)])
                        for p in range(n)])
        if kind == 3:
            buf, offset, stride, _, n = unpack_from("<3Q2I", desc, 16)
            blases = unpack_from(f"<{n}Q", desc, 48)
            for i in range(count):
                m = unpack_from("<12f4I", self.data[buf], offset + i * stride)
                assert m[:9] == (1, 0, 0, 0, 1, 0, 0, 0, 1)   # translations only
                out.append((m[9:12], m[12], m[13], self.built[blases[m[15]]]))
        self.built[ident] = (kind, out)

    @staticmethod
    def assert_one(count):
        assert count == 1


def covers(tri, x, y):
    s = [(b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) for a, b in zip(tri, tri[1:] + tri[:1])]
    assert all(s)
    return all(v > 0 for v in s) or all(v < 0 for v in s)


def trace(scene, leaf, x, y, tmax=100.0, flags=0, mask=0xFF, force=NONE):
    """The nearest accepted (distance, instance, geometry, primitive) of a ray along +z from (x, y, 0), or None."""
    kind, geometry = scene.root
    if kind == 3:
        levels = [(i, move, option, blas) for i, (move, option, m, (_, blas)) in enumerate(geometry) if m & mask]
    else:
        levels = [(0, (0, 0, 0), 0, geometry)]
    best = None
    for i, (dx, dy, dz), option, blas in levels:
        for shape, g, p, slot, opaque, v in (c for candidates in blas for c in candidates):
            if shape == "box":
                if not flags & BOXES_SEEN or not (v[0] <= x <= v[3] and v[1] <= y <= v[4]) or v[2] > tmax:
                    continue
                accept, t = leaf(slot, x, y, tmax, p)
            else:
                if not covers([(a + dx, b + dy) for a, b, _ in v], x, y):
                    continue
                t = v[0][2] + dz
                opaque = force == OPAQUE or force != NON_OPAQUE and (option & 4 != 0 or opaque)
                accept = t <= tmax and leaf(opaque, p, i)
            if accept and (best is None or t < best[0]):
                best = t, i, g, p
    return best


def fresh(make):
    with patch.object(case, "compile_metal", return_value=b"MTLB-fake"):
        return Scene(make())


def grid8(scene, leaf, flags):
    out = b""
    for y in range(8):
        for x in range(8):
            hit = trace(scene, leaf, -1.4375 + 0.375 * x, -1.3125 + 0.375 * y, 3.0 if y & 1 else 100.0, flags)
            out += pack("<4I", 0, 0xFFFFFFFF, 0xFFFFFFFF, 0) if hit is None else pack("<3If", 2, hit[3], hit[2], hit[0])
    return {"hits": out}


def custom(scene, leaf, flags):
    ids = distance = b""
    for y in range(16):
        for x in range(16):
            hit = trace(scene, leaf, x + 0.5, y + 0.5, flags=flags)
            ids += pack("<2I", 0xFFFFFFFF, 0xFFFFFFFF) if hit is None else pack("<2I", hit[2], hit[3])
            distance += pack("<f", -1.0 if hit is None else hit[0])
    return {"ids": ids, "distance": distance}


def anyhit(scene, leaf):
    ids = distance = any_hit = b""
    for mask, force in ((0xFF, NONE), (1, NONE), (0xFF, OPAQUE), (0xFF, NON_OPAQUE), (2, None)):
        for y in range(16):
            for x in range(16):
                hit = trace(scene, leaf, x + 0.5, y + 0.5, mask=mask, force=force or NONE)
                if force is None:
                    any_hit += pack("<I", hit is not None)
                    continue
                ids += pack("<I", 0xFFFFFFFF if hit is None else hit[1] * 16 + hit[3])
                distance += pack("<f", -1.0 if hit is None else hit[0])
    return {"ids": ids, "distance": distance, "any_hit": any_hit}


def disc(data, x, y, tmax, p):
    cx, cy, z, r2 = unpack_from("<4f", data, 16 * p)
    return (x - cx) ** 2 + (y - cy) ** 2 < r2 and z <= tmax, z


def slab(boxes, planes, x, y, tmax, p):
    x0, y0, x1, y1 = unpack_from("<4f", boxes, 16 * p)
    z, = unpack_from("<f", planes, 4 * p)
    return x0 <= x < x1 and y0 <= y < y1 and z <= tmax, z


def alpha(p, instance):
    return not (p == 0 and instance != 1)


class LinkedHitTests(unittest.TestCase):
    def check(self, scene, got):
        self.assertEqual([label for label, _ in scene.checks], list(got))
        return [label for label, want in scene.checks if want != got[label]]

    def test_the_worker_launches_boxes_with_the_flag_that_reaches_them(self):
        self.assertTrue(intersection.QUERY_FLAGS & BOXES_SEEN)
        self.assertFalse(intersection.TRIANGLE_FLAGS & BOXES_SEEN)

    def test_box_functions(self):
        for make in (modern_rt.intersect_boxes, modern_rt.box_reject_all):
            with self.subTest(case=make.__name__):
                scene = fresh(make)
                accept = make is modern_rt.intersect_boxes
                leaf = lambda slot, *ray: (lambda a, t: (a and accept, t))(*disc(scene.table[0], *ray))   # noqa: E731
                self.assertEqual(self.check(scene, grid8(scene, leaf, intersection.QUERY_FLAGS)), [])
                # The first attempt's launch culls every box. Only a case with hits can show that.
                self.assertEqual(self.check(scene, grid8(scene, leaf, 1)), ["hits"] if accept else [])
                # A launch that reaches no function of the application's own is seen by the other case.
                default = lambda *_: (True, 1.0)   # noqa: E731
                self.assertEqual(self.check(scene, grid8(scene, default, intersection.QUERY_FLAGS)), ["hits"])

    def test_two_box_functions(self):
        scene = fresh(modern_geometry.rt_custom_intersection)
        table = scene.table

        def leaf(slot, *ray):
            return slab(table[1], table[2], *ray) if slot else disc(table[0], *ray)
        self.assertEqual(self.check(scene, custom(scene, leaf, intersection.QUERY_FLAGS)), [])
        self.assertEqual(self.check(scene, custom(scene, leaf, 1)), ["ids", "distance"])
        # The first function for both geometries: what a launch without the geometry's selection runs.
        first = custom(scene, lambda slot, *ray: leaf(0, *ray), intersection.QUERY_FLAGS)
        self.assertEqual(self.check(scene, first), ["ids", "distance"])

    def test_opaque_triangles_skip_the_filter(self):
        scene = fresh(modern_geometry.rt_opaque_anyhit_mask)
        launch = lambda opaque, p, i: alpha(p, i) or opaque   # noqa: E731
        self.assertEqual(self.check(scene, anyhit(scene, launch)), [])
        for wrong in (lambda opaque, p, i: alpha(p, i),        # the first attempt: the filter runs on every triangle
                      lambda opaque, p, i: True):              # the runtime's own leaf: it never runs
            got = anyhit(scene, wrong)
            self.assertIn("ids", self.check(scene, got))
        # The first attempt gave every whole-mask query the non-opaque result, as the filter's model does.
        got = anyhit(scene, lambda opaque, p, i: alpha(p, i))["ids"]
        whole = [got[1024 * q:1024 * (q + 1)] for q in (0, 2, 3)]
        self.assertEqual(len(set(whole)), 1)
        self.assertEqual(whole[0], dict(scene.checks)["ids"][3072:])


if __name__ == "__main__":
    unittest.main()

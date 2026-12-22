"""Sparse resources on the wire (requests 76-79, commands 95-96, linux/mtlvk/src/conn/sparse.rs): the suite's records
against mtlvk and metalhostd, the tile and tail rule's twins, and the sparse cases (no GPU, no Apple toolchain)."""
import itertools
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from struct import unpack_from
from unittest.mock import patch

SUITE = Path(__file__).resolve().parent / "suite"
if str(SUITE) not in sys.path:
    sys.path.append(str(SUITE))

import case  # noqa: E402
import precheck  # noqa: E402
import report  # noqa: E402
import sparse_layout  # noqa: E402
import wire  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PROTO_RS = ROOT / "linux/mtlvk/src/proto.rs"
PROTO_H = ROOT / "host/metalhostd/vkmtl_proto.h"
SPARSE_RS = ROOT / "linux/mtlvk/src/conn/sparse.rs"
SUITE_RS = ROOT / "linux/mtlvk/src/conn/suite.rs"
CARRIER_H = ROOT / "host/metalhostd/vkmtl_sparse_carrier.h"


class SparseWire(unittest.TestCase):
    def test_numbers_are_mtlvk_and_metalhostd_numbers(self):
        rs, h = PROTO_RS.read_text(), PROTO_H.read_text()
        for name in ("SPARSE_POOL_NEW", "SPARSE_TEX_NEW", "SPARSE_BUF_NEW", "SPARSE_POOL_USED", "C_SPARSE_TEXTURE",
                     "C_SPARSE_BUFFER"):
            value = getattr(wire, name)
            self.assertIn(f"pub const {name}: u32 = {value};", rs)
            self.assertIn(f"VKMTL_{name} = {value},", h)
        self.assertEqual(wire.FEATURE_SPARSE, 0x100)
        self.assertIn("pub const FEATURE_SPARSE: u32 = 0x100;", rs)
        self.assertIn("#define VKMTL_FEATURE_SPARSE 0x100u", h)
        self.assertIn(f"const P_CHECK_REPLY: u32 = 0x1_{wire.P_CHECK_REPLY & 0xffff:04x};", SUITE_RS.read_text())

    def test_requests_are_what_sparse_rs_reads(self):
        rs = SPARSE_RS.read_text()
        self.assertEqual(unpack_from("<QQII", wire.sparse_pool_new(7, 65536, 16384, 2)), (7, 65536, 16384, 2))
        self.assertIn("let (id, size, page, kind) = (r.u64(), r.u64(), r.u32(), r.u32());", rs)
        desc = wire.texdesc(wire.TEX_2D, 70, 128, 128)
        body = wire.sparse_tex_new(8, 65536, desc)
        self.assertEqual(unpack_from("<QII", body), (8, 65536, 0))
        self.assertEqual(body[16:], desc)
        self.assertIn("let (id, page, _) = (r.u64(), r.u32(), r.u32());", rs)
        self.assertEqual(unpack_from("<QQQII", wire.sparse_buf_new(9, 100, 16384)), (9, 100, wire.PRIVATE, 16384, 0))
        self.assertIn("let (id, length, _options, page, _) = (r.u64(), r.u64(), r.u64(), r.u32(), r.u32());", rs)

    def test_replies_are_what_sparse_rs_answers(self):
        rs = SPARSE_RS.read_text()
        # {i32 status, u32 firstMipmapInTail, u64 gpuResourceID, u64 tailSizeInBytes, u32 tile[3], u32 pad, err}
        self.assertIn("w.i32(0).u32(l.first).u64(rid).u64(l.tail_bytes).u32(l.tile_w).u32(l.tile_h).u32(1).u32(0)", rs)
        self.assertEqual((wire.SPARSE_TEX_FIRST_IN_TAIL, wire.SPARSE_TEX_TAIL_BYTES, wire.SPARSE_TEX_TILE),
                         (4, 16, 24))
        self.assertIn("w.i32(0).u32(0).u64((p.pages - p.free.len() as u64) * p.page)", rs)
        self.assertEqual(wire.SPARSE_POOL_USED_BYTES, 8)
        # suite.rs finds each refusal's text after the reply's fixed fields
        suite = SUITE_RS.read_text()
        for op, at in (("SPARSE_POOL_NEW", 8), ("SPARSE_TEX_NEW", 48), ("SPARSE_BUF_NEW", 16)):
            self.assertIn(f"{op} => {at},", suite)

    def test_texture_command_is_what_sparse_rs_reads(self):
        rec = wire.sparse_texture(wire.SPARSE_COPY, 1, 0x101, 0x102, 0x103, 1, 2, 3, 4, (5, 6, 7, 8, 9, 10),
                                  (11, 12, 13), 14, 15)
        kind, size = unpack_from("<II", rec)
        self.assertEqual((kind, size), (wire.C_SPARSE_TEXTURE, 136))
        self.assertEqual(unpack_from("<IIQQQIIII6Q3QQQ", rec, 8),
                         (2, 1, 0x101, 0x102, 0x103, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))
        rs = SPARSE_RS.read_text()
        for line in ("let (op, mode, tex, pool, source) = (c.u32(), c.u32(), c.u64(), c.u64(), c.u64());",
                     "let (level, slice, src_level, src_slice) = (c.u32(), c.u32(), c.u32(), c.u32());",
                     "let region: [u64; 6] = std::array::from_fn(|_| c.u64());",
                     "let origin: [u64; 3] = std::array::from_fn(|_| c.u64());",
                     "let (page, indirect) = (c.u64(), c.u64());"):
            self.assertIn(line, rs)
        # copy: the destination's level, slice and origin; the source's level, slice and region
        rec = wire.sparse_texture_copy(1, 2, 3, (4, 5, 6), 7, 8, 9, (10, 11, 12, 13, 14, 15))
        self.assertEqual(unpack_from("<IIQQQIIII6Q3Q", rec, 8),
                         (wire.SPARSE_COPY, 0, 1, 0, 7, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5, 6))
        rec = wire.sparse_texture_indirect(1, wire.SPARSE_MAP, 2, 3, 40)
        self.assertEqual(unpack_from("<IIQQQ", rec, 8), (wire.SPARSE_INDIRECT, 0, 1, 2, 3))
        self.assertEqual(unpack_from("<QQ", rec, 8 + 120), (wire.SPARSE_ANY_PAGE, 40))

    def test_buffer_command_is_what_sparse_rs_reads(self):
        rec = wire.sparse_buffer_update(1, wire.SPARSE_UNMAP, 2, 3, 4, 5)
        self.assertEqual(unpack_from("<II", rec), (wire.C_SPARSE_BUFFER, 56))
        self.assertEqual(unpack_from("<IIQQQQQQ", rec, 8), (wire.SPARSE_UPDATE, 1, 1, 2, 0, 3, 4, 5))
        rec = wire.sparse_buffer_copy(1, 2, 3, 4, 5)       # dst tiles [2, 7) take src's [4, 9)
        self.assertEqual(unpack_from("<IIQQQQQQ", rec, 8), (wire.SPARSE_COPY, 0, 1, 0, 3, 4, 5, 2))
        rs = SPARSE_RS.read_text()
        self.assertIn("let (start, count, offset) = (c.u64(), c.u64(), c.u64());", rs)
        self.assertIn("let (st, dt) = (start.saturating_add(i), offset.saturating_add(i));", rs)


# (bytes per block, block w, h, width, height, levels, page, compressed) -> (tile w, h, firstMipmapInTail,
# tailSizeInBytes, device first, device tail): conn/sparse.rs layout_matches_its_twins holds the same rows
TWINS = [
    ((4, 1, 1, 256, 256, 9, 16384, False), (64, 64, 3, 16384, 3, 16384)),
    ((16, 1, 1, 1000, 3, 4, 16384, False), (32, 32, 0, 98304, 0, 98304)),
    ((8, 4, 4, 1024, 1024, 11, 65536, True), (512, 256, 2, 65536, 3, 16384)),
    ((4, 1, 1, 1024, 1024, 11, 262144, False), (256, 256, 3, 262144, 5, 16384)),
]


class SparseLayoutTwins(unittest.TestCase):
    def test_rows_match_the_rust_twin(self):
        rs = SPARSE_RS.read_text()
        for args, want in TWINS:
            got = sparse_layout.layout(*args)
            self.assertEqual((got.tile_w, got.tile_h, got.first_mipmap_in_tail, got.tail_bytes, got.device_first,
                              got.device_tail), want, args)
            b, bw, bh, w, h, levels, page, comp = args
            call = f"layout({b}, {bw}, {bh}, {w}, {h}, {levels}, {page}, {str(comp).lower()}, false)"
            self.assertIn(call, rs)
            self.assertIn(", ".join(str(v) for v in want), rs)
        self.assertEqual(sparse_layout.layout(4, 1, 1, 256, 256, 4, type3d=True), "a 3D texture with a mip tail")

    def test_c_twin_answers_alike(self):
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            self.skipTest("no C compiler")
        rows = []
        sizes = (1, 3, 64, 100, 128, 256, 1000, 1024, 4096)
        for (b, bw, bh, comp), w, h, page, t3 in itertools.product(
                ((1, 1, 1, False), (2, 1, 1, False), (4, 1, 1, False), (8, 1, 1, False), (16, 1, 1, False),
                 (8, 4, 4, True), (16, 4, 4, True), (4, 2, 1, False)),
                sizes, sizes, (16384, 65536, 262144), (False, True)):
            full = max(w, h).bit_length()
            for levels in (1, full):
                rows.append((b, bw, bh, w, h, levels, page, int(comp), int(t3)))
        src = CARRIER_H.read_text()
        prog = ('#include <stdio.h>\n#include <inttypes.h>\n' + src + '''
int main(void) {
    unsigned b, bw, bh, lv, pg; int comp, t3; unsigned long long w, h;
    while (scanf("%u %u %u %llu %llu %u %u %d %d", &b, &bw, &bh, &w, &h, &lv, &pg, &comp, &t3) == 9) {
        vkmtl_sparse_layout l = {0};
        const char *e = vkmtl_sparse_layout_of(b, bw, bh, w, h, lv, pg, comp, t3, &l);
        if (e) printf("E %s\\n", e);
        else printf("%u %u %u %llu %u %llu\\n", l.tileW, l.tileH, l.firstMipmapInTail,
                    (unsigned long long)l.tailBytes, l.deviceFirst, (unsigned long long)l.deviceTail);
    }
    return 0;
}
''')
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "t.c").write_text(prog)
            subprocess.run([cc, "-O1", "-o", "t", "t.c"], cwd=tmp, check=True, capture_output=True)
            out = subprocess.run([str(Path(tmp) / "t")], input="".join(" ".join(map(str, r)) + "\n" for r in rows),
                                 capture_output=True, text=True, check=True).stdout.splitlines()
        self.assertEqual(len(out), len(rows))
        for r, line in zip(rows, out):
            b, bw, bh, w, h, levels, page, comp, t3 = r
            py = sparse_layout.layout(b, bw, bh, w, h, levels, page, bool(comp), bool(t3))
            want = f"E {py}" if isinstance(py, str) else " ".join(
                str(v) for v in (py.tile_w, py.tile_h, py.first_mipmap_in_tail, py.tail_bytes, py.device_first,
                                 py.device_tail))
            self.assertEqual(line, want, r)


@patch.object(case, "compile_metal", return_value=b"MTLB-fake")
class SparseCases(unittest.TestCase):
    @staticmethod
    def built():
        from cases import modern_compute, modern_sparse
        makers = [modern_compute.sparse_kernel, modern_compute.sparse_fragment] + modern_sparse.MODERN_CASES
        return [m() for m in makers]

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

    def test_sparse_cases_run_on_the_wire(self, _compile):
        cases = self.built()
        self.assertEqual([c.name for c in cases[:2]],
                         ["modern_sparse_kernel_residency", "modern_sparse_fragment_residency"])
        for c in cases:
            ops = [op for _, op, _ in precheck.records(c.encode())]
            self.assertNotIn(wire.P_REQUIRE, ops, c.name)
            self.assertEqual(c.requires_, [], c.name)
            self.assertIn(wire.SPARSE_POOL_NEW, ops, c.name)
            self.assertTrue({wire.SPARSE_TEX_NEW, wire.SPARSE_BUF_NEW} & set(ops), c.name)
            kinds = {k for k, _ in self.commands(c)}
            self.assertTrue({wire.C_SPARSE_TEXTURE, wire.C_SPARSE_BUFFER} & kinds, c.name)
            # every check reply follows a sparse request
            last = None
            for op in ops:
                if op == wire.P_CHECK_REPLY:
                    self.assertIn(last, (wire.SPARSE_TEX_NEW, wire.SPARSE_POOL_USED, wire.P_CHECK_REPLY), c.name)
                last = op
            self.assertEqual(report.owner(c.name), "modern-mtl4")

    def test_the_metal3_cases_check_the_heap_and_tile(self, _compile):
        kernel = self.built()[0]
        recs = list(precheck.records(kernel.encode()))
        replies = [body for _, op, body in recs if op == wire.P_CHECK_REPLY]
        # tile 64x64 and no tail for a one-level 128x128 RGBA8Unorm texture; two 16 KiB pages used
        self.assertEqual(replies[0][-4:], wire.u32(1))
        self.assertEqual(replies[1][-20:], wire.u64(0) + wire.u32(64, 64, 1))
        self.assertEqual(replies[2][-8:], wire.u64(2 * 16384))
        maps = [b for k, b in self.commands(kernel) if k == wire.C_SPARSE_TEXTURE]
        regions = [unpack_from("<6Q", b, 48) for b in maps]
        self.assertEqual(regions, [(0, 0, 0, 1, 1, 1), (1, 1, 0, 1, 1, 1)])
        self.assertTrue(all(unpack_from("<Q", b, 120)[0] == wire.SPARSE_ANY_PAGE for b in maps))

    def test_tail_case_names_the_tail_by_a_later_level(self, _compile):
        tail = next(c for c in self.built() if c.name == "modern_sparse_mtl4_texture_tail_64k")
        maps = [unpack_from("<IIQQQII", b) for k, b in self.commands(tail) if k == wire.C_SPARSE_TEXTURE]
        self.assertEqual([(m[0], m[1], m[5]) for m in maps],
                         [(1, wire.SPARSE_MAP, 0), (1, wire.SPARSE_MAP, 2), (1, wire.SPARSE_UNMAP, 5),
                          (1, wire.SPARSE_MAP, 2)])
        layout = sparse_layout.layout(4, 1, 1, 256, 256, 9, 65536)
        self.assertEqual((layout.tile_w, layout.first_mipmap_in_tail, layout.tail_bytes), (128, 2, 65536))
        self.assertEqual(len([n for n in tail.checks if n.startswith("mapped_level")]), 9)


if __name__ == "__main__":
    unittest.main()

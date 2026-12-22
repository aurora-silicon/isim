"""Metal 4 cases (suite/cases/modern_mtl4.py): each commit is the wire libsimshim's MTL4 replay
(host/simshim/compat/simshim_mtl4.m) sends. No Metal toolchain needed: libraries are stubbed."""
import os
from pathlib import Path
import re
from struct import unpack_from
import sys
import unittest
from struct import unpack_from
from unittest import mock

SUITE = Path(__file__).resolve().parent / "suite"
if str(SUITE) not in sys.path:
    sys.path.append(str(SUITE))

import case  # noqa: E402
import wire  # noqa: E402
from test_residency import commands  # noqa: E402
from test_icb_wire import HEADER, PROTO, ROOT, header_consts, rust_consts  # noqa: E402

SIMSHIM = ROOT / "host/simshim/compat/simshim_mtl4.m"
TYPES = ROOT / "host/simshim/compat/simshim_mtl4_types.m"
SDK = Path(os.environ.get("SDK_IOS") or ROOT / "sdks/iPhoneSimulator.sdk")
HEADERS = SDK / "System/Library/Frameworks/Metal.framework/Headers"


def properties(header):
    """(name, getter) of each @property an SDK header declares."""
    out = []
    for line in (HEADERS / header).read_text().splitlines():
        line = line.strip()
        if not line.startswith("@property"):
            continue
        decl = re.split(r"\b(?:API_|NS_|MTL_)\w*", line.split(";")[0])[0]
        name = re.findall(r"(\w+)\s*$", decl.strip())[0]
        getter = re.search(r"getter\s*=\s*(\w+)", line)
        out.append((name, getter[1] if getter else name))
    return out


def body(text, start):
    """The text of the C function or ObjC block that begins at `start` (to its closing brace at column 0)."""
    i = text.index(start)
    return text[i:text.index("\n}\n", i)]


def bodies(c):
    """(kind, body) of each command of each CB_COMMIT of case `c`, in order."""
    from struct import unpack_from as uf
    import precheck
    out = []
    for _, op, body in precheck.records(c.encode()):
        if op != wire.CB_COMMIT:
            continue
        off, cmds = 24, []
        for _ in range(uf("<I", body, 16)[0]):
            kind, size = uf("<II", body, off)
            cmds.append((kind, body[off + 8:off + 8 + size]))
            off += 8 + size
        out.append(cmds)
    return out


class Mtl4(unittest.TestCase):
    def setUp(self):
        stub = mock.patch.object(case, "compile_metal", lambda source, extra=(): b"MTLB stub")
        stub.start()
        self.addCleanup(stub.stop)
        from cases import modern_mtl4
        self.m = modern_mtl4

    def test_each_commit_ends_with_the_residency_encoder(self):
        # modern_mtl4_timestamps commits twice (its second command buffer resolves the first's entries);
        # modern_mtl4_binary_table commits twice: its table is re-filled between them
        two = (self.m.mtl4_timestamps, self.m.mtl4_binary_table)
        for make in self.m.MODERN_CASES:
            cbs = commands(make())
            self.assertEqual(len(cbs), 2 if make in two else 1)
            for kinds in cbs:
                self.assertEqual(kinds[-1], wire.C_CS_END)
                last_begin = len(kinds) - 1 - kinds[::-1].index(wire.C_CS_BEGIN)
                self.assertTrue(all(k == wire.C_CS_USE for k in kinds[last_begin + 1:-1]))

    def test_a_dispatch_barrier_is_a_compute_barrier_and_a_changed_table_resends_its_slots(self):
        W = wire
        kinds = commands(self.m.mtl4_barriers())[0]
        compute = kinds[:kinds.index(W.C_CS_END) + 1]
        self.assertEqual(compute, [W.C_CS_BEGIN, W.C_CS_PIPELINE, W.C_CS_BUFFER, W.C_CS_DISPATCH, W.C_CS_BARRIER,
                                   W.C_CS_PIPELINE, W.C_CS_BUFFER, W.C_CS_BUFFER, W.C_CS_DISPATCH, W.C_CS_END])

    def test_a_barrier_between_draws_is_a_render_barrier(self):
        W = wire
        kinds = commands(self.m.mtl4_render_barrier())[0]
        render = kinds[kinds.index(W.C_RENDER_PASS):kinds.index(W.C_RE_END) + 1]
        self.assertEqual(render, [W.C_RENDER_PASS, W.C_RE_PIPELINE, W.C_RE_BUFFER, W.C_RE_BUFFER, W.C_RE_BUFFER,
                                  W.C_RE_DRAW, W.C_RE_BARRIER, W.C_RE_PIPELINE] + [W.C_RE_BUFFER] * 4
                         + [W.C_RE_DRAW, W.C_RE_END])
        # a queue barrier at the start of a pass (mtl4_barriers' second pass) sends nothing
        self.assertNotIn(W.C_RE_BARRIER, commands(self.m.mtl4_barriers())[0])

    def test_render_barrier_matches_mtlvk(self):
        import re
        root = Path(__file__).resolve().parents[3]
        proto = (root / "linux/mtlvk/src/proto.rs").read_text()
        self.assertEqual(int(re.search(r"pub const C_RE_BARRIER: u32 = (\d+);", proto).group(1)), wire.C_RE_BARRIER)
        header = (root / "host/metalhostd/vkmtl_proto.h").read_text()
        self.assertEqual(int(re.search(r"VKMTL_C_RE_BARRIER = (\d+),", header).group(1)), wire.C_RE_BARRIER)

    def test_timestamps_are_blits_at_encoder_edges(self):
        W = wire
        c = self.m.mtl4_timestamps()
        cb1, cb2 = commands(c)
        dispatch = [W.C_CS_BEGIN, W.C_CS_PIPELINE, W.C_CS_BUFFER, W.C_CS_DISPATCH, W.C_CS_END]
        # a timestamp in a compute encoder ends it (the replay's fillBuffer opens a blit encoder); one before the
        # pass's first draw goes before the pass, one after a draw after the pass
        self.assertEqual(cb1[:cb1.index(W.C_COPY_BB) + 1],
                         [W.C_TIMESTAMP] + dispatch + [W.C_TIMESTAMP] + dispatch + [W.C_TIMESTAMP]
                         + [W.C_RENDER_PASS, W.C_RE_PIPELINE, W.C_RE_BUFFER, W.C_RE_BUFFER, W.C_RE_DRAW, W.C_RE_END]
                         + [W.C_TIMESTAMP, W.C_TIMESTAMP, W.C_COPY_BB])
        self.assertEqual(cb2[:cb2.index(W.C_COPY_BB) + 1], dispatch + [W.C_TIMESTAMP, W.C_COPY_BB])
        heap = None
        got = []
        for cb in bodies(c):
            for kind, body in cb:
                if kind == W.C_TIMESTAMP:
                    buf, offset = unpack_from("<QQ", body)
                    heap = heap or buf
                    self.assertEqual((buf, len(body)), (heap, 16))
                    got.append(offset)
                elif kind == W.C_COPY_BB:
                    got.append(unpack_from("<5Q", body))
        # the MTL4 compute encoders replay concurrent; the residency set's encoder is serial
        begins = [unpack_from("<I", body)[0] for cb in bodies(c) for kind, body in cb if kind == W.C_CS_BEGIN]
        self.assertEqual(begins, [1, 1, 0, 1, 0])
        dst1, dst2 = got[5][2], got[7][2]
        self.assertEqual(got, [128, 136, 144, 152, 160, (heap, 128, dst1, 0, 40), 168, (heap, 128, dst2, 0, 64)])
        self.assertEqual([W.ts_entry(i) for i in (0, 5, 7)], [128, 168, 184])

    def test_timestamp_checks_and_header(self):
        from struct import unpack_from as uf
        import precheck
        W = wire
        h = W.ts_header(8)
        self.assertEqual(len(h), W.TS_HEADER)
        # vkmtl_ts_header: magic[16], u64 count, u64 frequency, u32 state, u32 version, char why[88]
        self.assertEqual((h[:16], uf("<QQII", h, 16), h[40:]), (W.TS_MAGIC, (8, 0, 0, 1), bytes(88)))
        times, same, asked = [], [], 0
        for _, op, body in precheck.records(self.m.mtl4_timestamps().encode()):
            if op == W.TS_INFO:
                asked += 1
                self.assertEqual(body, b"")
            elif op in (W.P_CHECK_TIMES, W.P_CHECK_SAME):
                n = uf("<I", body)[0]
                label, rest = body[4:4 + n].decode(), body[4 + n:]
                if op == W.P_CHECK_TIMES:
                    times.append((label,) + uf("<QQIId", rest)[1:])
                    self.assertEqual(len(rest), 32)
                else:
                    same.append((label,) + uf("<QQQQQ", rest)[1:2] + uf("<QQQQQ", rest)[3:])
                    self.assertEqual(len(rest), 40)
        self.assertEqual(asked, 1)
        self.assertEqual(times, [("cb1", 128, 5, 1, 1000.0), ("both", 128, 6, 2, 1000.0)])
        self.assertEqual(same, [("resolve1", 128, 0, 40), ("resolve2", 128, 0, 48)])

    def test_timestamp_numbers_match_mtlvk_metalhostd_and_simshim(self):
        import re
        root = Path(__file__).resolve().parents[3]

        def find(path, pattern):
            m = re.findall(pattern, (root / path).read_text())
            self.assertEqual(len(m), 1, f"{path}: {pattern}")
            return m[0]
        ts = "linux/mtlvk/src/conn/timestamp.rs"
        self.assertEqual(int(find(ts, r"const TS_INFO: u32 = (\d+);")), wire.TS_INFO)
        self.assertEqual(int(find(ts, r"const C_TIMESTAMP: u32 = (\d+);")), wire.C_TIMESTAMP)
        self.assertEqual(int(find("linux/mtlvk/src/proto.rs", r"pub const FEATURE_TIMESTAMPS: u32 = (0x[0-9a-f]+);"), 16),
                         wire.FEATURE_TIMESTAMPS)
        suite = "linux/mtlvk/src/conn/suite.rs"
        self.assertEqual(int(find(suite, r"const P_CHECK_TIMES: u32 = (0x1_[0-9a-f]+);").replace("_", ""), 16),
                         wire.P_CHECK_TIMES)
        self.assertEqual(int(find(suite, r"const P_CHECK_SAME: u32 = (0x1_[0-9a-f]+);").replace("_", ""), 16),
                         wire.P_CHECK_SAME)
        h = "host/metalhostd/vkmtl_proto.h"
        header = (root / h).read_text()
        self.assertEqual(int(find(h, r"VKMTL_TS_INFO = (\d+),")), wire.TS_INFO)
        self.assertEqual(int(find(h, r"VKMTL_C_TIMESTAMP = (\d+),")), wire.C_TIMESTAMP)
        self.assertEqual(int(find(h, r"#define VKMTL_FEATURE_TIMESTAMPS (0x[0-9a-f]+)u"), 16), wire.FEATURE_TIMESTAMPS)
        self.assertEqual(int(find(h, r"#define VKMTL_TS_HEADER (\d+)u")), wire.TS_HEADER)
        self.assertEqual(int(find(h, r"#define VKMTL_TS_VERSION (\d+)u")), wire.TS_VERSION)
        magic = find(h, r'#define VKMTL_TS_MAGIC "([^"]+)"')
        self.assertEqual(magic.encode().decode("unicode_escape").encode("latin-1"), wire.TS_MAGIC)
        # no other request (VKMTL_*) or command (VKMTL_C_*) of metalhostd's has the numbers
        pairs = [(n, int(v)) for n, v in re.findall(r"VKMTL_(\w+) = (\d+),", header)]
        self.assertEqual([n for n, v in pairs if v == wire.TS_INFO and not n.startswith("C_")], ["TS_INFO"])
        self.assertEqual([n for n, v in pairs if v == wire.C_TIMESTAMP and n.startswith("C_")], ["C_TIMESTAMP"])
        features = [int(v, 16) for v in re.findall(r"#define VKMTL_FEATURE_\w+ (0x[0-9a-f]+)u", header)]
        self.assertEqual(features.count(wire.FEATURE_TIMESTAMPS), 1)
        m = "host/simshim/compat/simshim_mtl4.m"
        self.assertEqual(int(find(m, r"enum \{ TS_HEADER = (\d+),")), wire.TS_HEADER)
        self.assertEqual(int(find(m, r"TS_VERSION = (\d+) \};")), wire.TS_VERSION)
        self.assertEqual(find(m, r'static const char k_ts_magic\[16\] = "([^"]+)";'), magic)

    def test_draws_rebind_only_the_changed_fragment_table(self):
        W = wire
        kinds = commands(self.m.mtl4_compute_render())[0]
        render = kinds[kinds.index(W.C_RENDER_PASS):kinds.index(W.C_RE_END) + 1]
        self.assertEqual(render, [W.C_RENDER_PASS, W.C_RE_PIPELINE, W.C_RE_BUFFER]
                         + [W.C_RE_BUFFER, W.C_RE_DRAW] * 4 + [W.C_RE_END])

    def test_dynamic_stride_binds_carry_their_strides(self):
        from struct import unpack_from
        import precheck
        from cases import vertex
        W = wire
        c = vertex.dynamic_stride()
        kinds = commands(c)[0]
        strided = [k for k in kinds if W.C_CS_BUFFER_STRIDE <= k <= W.C_RE_BYTES_STRIDE]
        self.assertEqual(strided, [W.C_RE_BUFFER_STRIDE, W.C_RE_BUFFER_OFFSET_STRIDE, W.C_RE_BYTES_STRIDE])
        self.assertNotIn(W.C_RE_BUFFER, kinds)
        strides = []
        for _, op, body in precheck.records(c.encode()):
            if op != W.CB_COMMIT:
                continue
            off = 24
            for _ in range(unpack_from("<I", body, 16)[0]):
                kind, size = unpack_from("<II", body, off)
                b = body[off + 8:off + 8 + size]
                if kind == W.C_RE_BUFFER_STRIDE:
                    strides.append(unpack_from("<QQQ", b)[2])
                elif kind == W.C_RE_BUFFER_OFFSET_STRIDE:
                    strides.append(unpack_from("<QQ", b)[1])
                elif kind == W.C_RE_BYTES_STRIDE:
                    stride, index, n = unpack_from("<QII", b)
                    strides.append(stride)
                    self.assertEqual(n, 6 * 12)
                    self.assertEqual(len(b), 16 + n)
                off += 8 + size
        self.assertEqual(strides, [16, 20, 12])

    def test_attribute_stride_tables_resend_whole_with_their_strides(self):
        from struct import unpack_from
        import precheck
        W = wire
        c = self.m.mtl4_attribute_stride()
        kinds = commands(c)[0]
        compute = kinds[:kinds.index(W.C_CS_END) + 1]
        self.assertEqual(compute, [W.C_CS_BEGIN, W.C_CS_PIPELINE, W.C_CS_BUFFER, W.C_CS_BUFFER_STRIDE,
                                   W.C_CS_DISPATCH, W.C_CS_END])
        # the vertex table goes whole at each change and after setRenderPipelineState; the fragment table only when
        # it changed
        vt = [W.C_RE_BUFFER_STRIDE, W.C_RE_BUFFER]
        render = kinds[kinds.index(W.C_RENDER_PASS):kinds.index(W.C_RE_END) + 1]
        self.assertEqual(render, [W.C_RENDER_PASS, W.C_RE_PIPELINE] + vt + [W.C_RE_BUFFER, W.C_RE_DRAW]
                         + vt + [W.C_RE_BUFFER, W.C_RE_DRAW] + [W.C_RE_PIPELINE] + vt + [W.C_RE_DRAW]
                         + vt + [W.C_RE_BUFFER, W.C_RE_DRAW, W.C_RE_END])
        # setAddress:attributeStride: is always the full bind (buffer, offset, stride), never an offset form
        for k in (W.C_RE_BUFFER_OFFSET_STRIDE, W.C_RE_BYTES_STRIDE, W.C_CS_BUFFER_OFFSET_STRIDE, W.C_CS_BYTES_STRIDE):
            self.assertNotIn(k, kinds)
        binds = []
        for _, op, body in precheck.records(c.encode()):
            if op != W.CB_COMMIT:
                continue
            off = 24
            for _ in range(unpack_from("<I", body, 16)[0]):
                kind, size = unpack_from("<II", body, off)
                if kind in (W.C_CS_BUFFER_STRIDE, W.C_RE_BUFFER_STRIDE):
                    _, offset, stride, index = unpack_from("<QQQI", body, off + 8)
                    binds.append((kind, index, offset, stride))
                off += 8 + size
        cs, re_ = W.C_CS_BUFFER_STRIDE, W.C_RE_BUFFER_STRIDE
        self.assertEqual(binds, [(cs, 1, 0, 24), (re_, 0, 0, 24), (re_, 0, 8, 12), (re_, 0, 8, 12), (re_, 0, 0, 24)])

    def test_compiler_pipeline_sends_its_private_function_as_cps_link(self):
        import precheck
        W = wire
        c = self.m.mtl4_compiler()
        recs = [(op, body) for _, op, body in precheck.records(c.encode())]
        self.assertNotIn(W.P_REQUIRE, [op for op, _ in recs])
        links = [body for op, body in recs if op == W.CPS_LINK]
        self.assertEqual(len(links), 1)
        pid, kernel, max_total, multiple = unpack_from("<QQII", links[0])
        block, end = W.read_linked(links[0], 24)
        self.assertEqual(end, len(links[0]))
        names = {fid: f[0] for fid, f in c.functions.items()}
        self.assertEqual(names[kernel], "s3d_modern_mtl4_compiler_cs0")
        self.assertEqual([names[f] for f in block["private"]], ["s3d_modern_mtl4_compiler_vf0"])
        self.assertEqual((block["functions"], block["binary"], block["groups"]), ([], [], {}))
        # the visible function's library is on the wire (the request bundles it)
        funcs = [unpack_from("<QQ", body)[0] for op, body in recs if op == W.FUNC_NEW]
        self.assertIn(block["private"][0], funcs)
        # the commit dispatches it and draws, then the residency encoder
        kinds = commands(c)[0]
        self.assertEqual(kinds[:5], [W.C_CS_BEGIN, W.C_CS_PIPELINE, W.C_CS_BUFFER, W.C_CS_DISPATCH, W.C_CS_END])
        self.assertEqual(kinds[5:11], [W.C_RENDER_PASS, W.C_RE_PIPELINE, W.C_RE_BUFFER, W.C_RE_BUFFER, W.C_RE_DRAW,
                                       W.C_RE_END])
        self.assertEqual(c.apple_items[0]["entry"]["linked_functions"],
                         {"private_functions": ["s3d_modern_mtl4_compiler_vf0"]})

    def test_cps_link_request_has_the_private_line_and_bundle(self):
        import tempfile
        import precheck
        from struct import pack
        c = self.m.mtl4_compiler()
        # the libraries, functions and compute pipeline (render requests need the enum names of a built suite)
        recs = [(op, body) for _, op, body in precheck.records(c.encode())
                if op in (wire.LIB_NEW, wire.FUNC_NEW, wire.CPS_LINK)]
        data = b"S3D1" + pack("<I", 1) + wire.text("unit_link") + b"".join(pack("<II", op, len(b)) + b
                                                                             for op, b in recs)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "case.s3d"
            path.write_bytes(data)
            compute = list(precheck.requests(path))
        self.assertEqual(len(compute), 1)
        _, kernel, _, req, _ = compute[0]
        n = unpack_from("<I", req)[0]
        header = req[4:4 + n].decode()
        self.assertEqual(header.splitlines()[1:], [f"compute: {kernel}", "private: s3d_modern_mtl4_compiler_vf0"])
        # state, kernel library, then the bundle of the private function's other library: none here, as the
        # stubbed libraries are the same bytes (precheck compares bytes; mtlvk library ids)
        at = 4 + n
        at += 4 + unpack_from("<I", req, at)[0]
        lib = unpack_from("<I", req, at)[0]
        self.assertEqual(req[at + 4:at + 4 + lib], b"MTLB stub")
        at += 4 + lib
        self.assertEqual(req[at:], wire.u32(0))

    def test_render_precheck_takes_the_rps_link_of_its_id(self):
        # ftab.rs take_fragment_linked: an RPS_LINK gives the RPS_NEW of its id the table's functions (functions,
        # then binaryFunctions) as the frag_linked: line; another RPS_NEW has none
        import tempfile
        from struct import pack
        import precheck
        libs = {1: b"MTLB-vert", 2: b"MTLB-frag", 3: b"MTLB-vis-a", 4: b"MTLB-vis-b"}
        funcs = {11: (1, b"v0"), 12: (2, b"f0"), 13: (3, b"a0"), 14: (2, b"own0"), 15: (4, b"b0")}
        recs = [(wire.LIB_NEW, pack("<QQ", lid, len(lb)) + lb) for lid, lb in libs.items()]
        recs += [(wire.FUNC_NEW, pack("<QQII", fid, lid, len(nm), 0) + nm) for fid, (lid, nm) in funcs.items()]
        rps = bytes(40 * 8) + pack("<10I", 0, 0, 1, 0, 0, 1, 0, 0, 0, 0)
        recs += [(wire.RPS_LINK, pack("<QII", 10, wire.FRAGMENT, 0) + wire.linked([13, 14], [], [15])),
                 (wire.RPS_NEW, pack("<QQQ", 9, 11, 12) + rps), (wire.RPS_NEW, pack("<QQQ", 10, 11, 12) + rps)]
        data = b"S3D1" + pack("<I", 1) + wire.text("unit_rl") + b"".join(pack("<II", op, len(b)) + b for op, b in recs)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "unit_rl.s3d"
            path.write_bytes(data)
            plain, linked = precheck.requests(path)
        header = lambda req: req[4:4 + unpack_from("<I", req)[0]].decode().splitlines()
        self.assertEqual(header(plain[3])[1:], ["vert: v0", "frag: f0"])
        self.assertEqual(header(linked[3])[1:], ["vert: v0", "frag: f0", "frag_linked: a0 own0 b0"])

    def test_linked_block_round_trips_every_list(self):
        block = wire.linked([3, 4], [5], [6], {"g": [3, 6]})
        out, end = wire.read_linked(b"\0" * 8 + block, 8)
        self.assertEqual(end, 8 + len(block))
        self.assertEqual(out, {"functions": [3, 4], "private": [5], "binary": [6], "groups": {"g": [3, 6]}})

    def names(self, c):
        return {fid: f[0] for fid, f in c.functions.items()}

    def test_binary_linked_functions_go_after_the_functions_and_fill_the_table(self):
        # CPS_LINK carries functions [vf0] and binary [vf1, vf2]; the table's entries are function ids in its order
        # (a handle by name, then two functionHandleWithBinaryFunction:), bound at compute index 2
        W = wire
        c = self.m.mtl4_binary_linked()
        recs = self.records(c)
        names = self.names(c)
        link = [b for op, b in recs if op == W.CPS_LINK]
        self.assertEqual(len(link), 1)
        pid = unpack_from("<Q", link[0])[0]
        block, end = W.read_linked(link[0], 24)
        self.assertEqual(end, len(link[0]))
        self.assertEqual([names[f] for f in block["functions"]], ["s3d_modern_mtl4_binary_linked_vf0"])
        self.assertEqual([names[f] for f in block["binary"]],
                         ["s3d_modern_mtl4_binary_linked_vf1", "s3d_modern_mtl4_binary_linked_vf2"])
        new = [b for op, b in recs if op == W.VFT_NEW]
        self.assertEqual(len(new), 1)
        tid, pso, count = unpack_from("<QQI", new[0])
        self.assertEqual((pso, count), (pid, 3))
        sets = [b for op, b in recs if op == W.VFT_SET]
        self.assertEqual(len(sets), 1)
        t, first, n = unpack_from("<QII", sets[0])
        self.assertEqual((t, first, n), (tid, 0, 3))
        ids = unpack_from("<3Q", sets[0], 16)
        table = block["functions"] + block["binary"]
        self.assertEqual([table.index(f) for f in ids], [0, 2, 1])
        kinds = commands(c)[0]
        self.assertEqual(kinds[:7], [W.C_CS_BEGIN, W.C_CS_PIPELINE, W.C_CS_BUFFER, W.C_CS_BUFFER, W.C_CS_VFT,
                                     W.C_CS_DISPATCH, W.C_CS_END])
        # the worker compiles the binary functions with the table's functions (batch.py linked:)
        self.assertEqual(c.apple_items[0]["entry"]["linked_functions"],
                         {"functions": ["s3d_modern_mtl4_binary_linked_vf%d" % k for k in range(3)]})

    def test_a_refilled_table_is_set_again_before_the_commit_that_binds_it(self):
        W = wire
        c = self.m.mtl4_binary_table()
        ops = [op for op, _ in self.records(c)]
        seq = [op for op in ops if op in (W.CPS_LINK, W.VFT_NEW, W.VFT_SET, W.CB_COMMIT)]
        self.assertEqual(seq, [W.CPS_LINK, W.VFT_NEW, W.VFT_SET, W.CB_COMMIT, W.VFT_SET, W.CB_COMMIT])
        sets = [b for op, b in self.records(c) if op == W.VFT_SET]
        link = [b for op, b in self.records(c) if op == W.CPS_LINK][0]
        block, _ = W.read_linked(link, 24)
        self.assertEqual(block["functions"], [])
        table = block["binary"]
        self.assertEqual([[table.index(f) for f in unpack_from("<3Q", b, 16)] for b in sets], [[2, 0, 1], [1, 2, 0]])

    def test_fragment_binary_functions_go_as_rps_link_of_the_pipeline_then_rps_new(self):
        W = wire
        c = self.m.mtl4_fragment_binary()
        recs = self.records(c)
        ops = [op for op, _ in recs]
        self.assertNotIn(W.RPS_LINKED, ops)
        link = [b for op, b in recs if op == W.RPS_LINK]
        self.assertEqual(len(link), 1)
        pid, stage, pad = unpack_from("<QII", link[0])
        self.assertEqual((stage, pad), (W.FRAGMENT, 0))
        block, end = W.read_linked(link[0], 16)
        self.assertEqual(end, len(link[0]))
        self.assertEqual((block["functions"], block["private"], len(block["binary"])), ([], [], 3))
        rps = [b for op, b in recs if op == W.RPS_NEW]
        self.assertEqual([unpack_from("<Q", b)[0] for b in rps], [pid])
        self.assertLess(ops.index(W.RPS_LINK), ops.index(W.RPS_NEW))
        new = [b for op, b in recs if op == W.VFT_NEW_RENDER]
        self.assertEqual(unpack_from("<QQII", new[0])[1:], (pid, W.FRAGMENT, 3))
        kinds = commands(c)[0]
        draw = [W.C_RE_BUFFER, W.C_RE_VFT, W.C_RE_DRAW]
        self.assertEqual(kinds[:9], [W.C_RENDER_PASS, W.C_RE_PIPELINE, W.C_RE_BUFFER] + draw + draw[:3])
        self.assertEqual(kinds.count(W.C_RE_VFT), 3)

    def test_link_wire_numbers_agree_and_are_the_lanes(self):
        # requests 70-71 of the Metal 4 range (70-89; this lane: 70-72), the ftab lane's table ops
        h, r = header_consts(HEADER), rust_consts(PROTO)
        for name, value in (("CPS_LINK", 70), ("RPS_LINK", 71), ("VFT_NEW", 51), ("VFT_SET", 52),
                            ("VFT_NEW_RENDER", 54), ("C_CS_VFT", 27), ("C_RE_VFT", 28)):
            self.assertEqual(h[name], value, name)
            self.assertEqual(r[name], value, name)
            self.assertEqual(getattr(wire, name), value, name)

    def records(self, c):
        import precheck
        return [(op, body) for _, op, body in precheck.records(c.encode())]

    def test_mesh_tables_bind_fragment_then_mesh_and_resend_changed_tables(self):
        W = wire
        kinds = commands(self.m.mtl4_mesh_tables())[0]
        render = kinds[kinds.index(W.C_RENDER_PASS):kinds.index(W.C_RE_END) + 1]
        draw = [W.C_RE_BUFFER] + [W.C_RE_MESH_BUFFER] * 3 + [W.C_RE_DRAW_MESH_THREADGROUPS]
        self.assertEqual(render, [W.C_RENDER_PASS, W.C_RE_PIPELINE] + draw * 2 + [W.C_RE_END])

    def test_mesh_cases_mirror_a_metal3_case_and_make_mesh_pipelines(self):
        from cases import modern_geometry
        metal3 = {make().name for make in modern_geometry.MODERN_CASES}
        for make in self.m.MODERN_CASES:
            c = make()
            if "mesh" not in c.name and "object" not in c.name:
                continue
            self.assertIn(self.m.MESH_MIRRORS[c.name], metal3)
            ops = [op for op, _ in self.records(c)]
            self.assertIn(wire.MESH_RPS_NEW, ops)
            self.assertNotIn(wire.RPS_NEW, ops)
            self.assertNotIn(wire.P_REQUIRE, ops)

    def test_mesh_depth_rebuilds_the_pipeline_with_the_pass_format(self):
        from struct import unpack_from
        from formats import DEPTH
        c = self.m.mtl4_mesh_depth()
        meshes = [body for op, body in self.records(c) if op == wire.MESH_RPS_NEW]
        self.assertEqual(len(meshes), 2)
        # u64 id, object, mesh, fragment; 8 x 40-byte colours; u32 depth, stencil
        depth = [unpack_from("<II", body, 32 + 8 * 40) for body in meshes]
        self.assertEqual(depth, [(0, 0), (DEPTH["Depth32Float"], 0)])
        bound = []
        for op, body in self.records(c):
            if op != wire.CB_COMMIT:
                continue
            off = 24
            for _ in range(unpack_from("<I", body, 16)[0]):
                kind, size = unpack_from("<II", body, off)
                if kind == wire.C_RE_PIPELINE:
                    bound.append(unpack_from("<Q", body, off + 8)[0])
                off += 8 + size
        self.assertEqual(bound, [unpack_from("<Q", meshes[1])[0]])

    def test_mesh_texture_table_binds_mesh_stage_textures_then_samplers(self):
        W = wire
        kinds = commands(self.m.mtl4_mesh_texture())[0]
        render = kinds[kinds.index(W.C_RE_PIPELINE) + 1:kinds.index(W.C_RE_DRAW_MESH_THREADGROUPS)]
        self.assertEqual(render, [W.C_RE_MESH_BUFFER] * 2 + [W.C_RE_TEXTURE] * 2 + [W.C_RE_SAMPLER])

    def test_object_table_binds_before_the_mesh_table(self):
        W = wire
        c = self.m.mtl4_object_payload()
        stages = []
        from struct import unpack_from
        for op, body in self.records(c):
            if op != W.CB_COMMIT:
                continue
            off = 24
            for _ in range(unpack_from("<I", body, 16)[0]):
                kind, size = unpack_from("<II", body, off)
                if kind == W.C_RE_MESH_BUFFER:
                    stages.append(unpack_from("<QQII", body, off + 8)[2:])
                off += 8 + size
        self.assertEqual(stages, [(W.OBJECT_STAGE, 0), (W.OBJECT_STAGE, 1), (W.MESH_STAGE, 0)])


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HEADER.exists() and PROTO.exists() and SIMSHIM.exists(), "needs the isim tree")
class Pipes(unittest.TestCase):
    """Mesh and tile render pipelines from the MTL4 compiler (lane "pipes": requests 80-82, render commands 98-99)."""

    def test_tile_wire_numbers_agree_and_are_the_lanes(self):
        h, p = header_consts(HEADER), rust_consts(PROTO)
        for name, value in (("C_RE_DISPATCH_TILE", 98), ("C_RE_TGMEM", 99), ("TILE_STAGE", 4)):
            with self.subTest(name):
                self.assertEqual(h[name], value)
                self.assertEqual(p[name], value)
                self.assertEqual(getattr(wire, name), value)
        # the stage numbers of one bind field: vertex 0, fragment 1, object 2, mesh 3, tile 4
        self.assertEqual(sorted([wire.VERTEX, wire.FRAGMENT, p["MESH_STAGE_OBJECT"], p["MESH_STAGE_MESH"], p["TILE_STAGE"]]),
                         list(range(5)))
        others = [n for n, v in p.items() if n.startswith("C_") and v in (98, 99) and n not in ("C_RE_DISPATCH_TILE", "C_RE_TGMEM")]
        self.assertEqual(others, [])

    def test_tile_records(self):
        self.assertEqual(wire.dispatch_tile(16, 8), wire.cmd(98, wire.u32(16, 8)))
        self.assertEqual(wire.threadgroup_memory(wire.TILE_STAGE, 1, 64, 32), wire.cmd(99, wire.u32(4, 1, 64, 32)))

    def _check(self, header, fn, explained, also=""):
        text = SIMSHIM.read_text()
        mapped = body(text, f"static id<MTLRenderPipelineState> {fn}(") + also
        for name, getter in properties(header):
            with self.subTest(name):
                if name in explained:
                    self.assertTrue(explained[name])
                    continue
                self.assertRegex(mapped, rf"\[d {getter}\]", f"{fn} drops {name}")

    @unittest.skipUnless((HEADERS / "MTL4MeshRenderPipeline.h").exists(), "needs the iPhoneSimulator SDK (SDK_IOS)")
    def test_every_mesh_descriptor_property_is_mapped_or_refused(self):
        self._check("MTL4MeshRenderPipeline.h", "m4_mesh_pipeline", {
            "colorAttachmentMappingState": "the encoder refuses any logical-to-physical colour map (setColorAttachmentMap:), "
                                           "so Identity and Inherited draw alike",
        })

    @unittest.skipUnless((HEADERS / "MTL4TileRenderPipeline.h").exists(), "needs the iPhoneSimulator SDK (SDK_IOS)")
    def test_every_tile_descriptor_property_is_mapped_or_wrapped(self):
        # the wrapper keeps these on its Metal 3 descriptor (x86sim_metal3Descriptor), which m4_tile_pipeline copies
        types = TYPES.read_text()
        start = types.index("@implementation MTL4TileRenderPipelineDescriptor")
        wrapper = types[start:types.index("\n@end", start)]
        wrapped = {}
        # (requiredThreadsPerThreadgroup only when the runtime class has it: m4_tile_pipeline reads it to refuse otherwise)
        for name in ("rasterSampleCount", "colorAttachments", "threadgroupSizeMatchesTileSize", "maxTotalThreadsPerThreadgroup"):
            self.assertRegex(types, rf"_m3 set{name[0].upper() + name[1:]}:|\[_m3 {name}\]")
            wrapped[name] = "x86sim_metal3Descriptor"
        self.assertIn("x86sim_metal3Descriptor", wrapper)
        self._check("MTL4TileRenderPipeline.h", "m4_tile_pipeline", wrapped)

    def test_mesh_and_tile_descriptors_are_not_refused_as_a_class(self):
        fn = body(SIMSHIM.read_text(), "static id<MTLRenderPipelineState> m4_render_pipeline(")
        mesh, tile, other = (fn.index(s) for s in ("MTL4MeshRenderPipelineDescriptor", "MTL4TileRenderPipelineDescriptor",
                                                   "are not carried"))
        self.assertLess(mesh, other)
        self.assertLess(tile, other)

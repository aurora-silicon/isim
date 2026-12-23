"""CPU-only tests of ray-tracing compute recipes (compute.py with rtmeta.py). All tables are synthetic."""
from struct import pack, unpack_from
import unittest
from unittest.mock import patch

import batch
import intersection
from test_compute import MODULE, mtlb

import compute
from test_compute import R, W, decode, flatbuffer
from test_rtmeta import pointers


def kernel(dma=None, linker=None):
    """A GEN1 intersector kernel: the runtime words, the AS in buffer 0 and a written buffer 1."""
    m = {
        0: 8, 1: 64,
        2: dma if dma is not None else [{0: 3, 2: 46, 3: 0}, {0: 5, 1: 50, 2: 2, 3: 54},
                                        {0: 5, 1: 62, 2: 1, 3: 56}],
        3: 184, 4: pointers("compute"),
        26: [{0: b"agc.main.constant_program", 2: 4, 3: [0, 1, 108]}],
        31: 48, 38: 12, 40: 1, 42: 12,
    }
    ld = {2: b"compute", 6: 64, 7: b"k", 27: 72, 29: 1, 31: 256, 32: 112}
    ld.update(linker or {})
    return flatbuffer({0: m}), flatbuffer({0: ld})


class RayTracingRecipeTests(unittest.TestCase):
    def test_plan(self):
        plan = compute.inspect(*kernel(), "k")
        self.assertEqual(plan["flags"], compute.FLAG_WRITES | compute.FLAG_RAY_TRACING)
        self.assertEqual((plan["rt_driver_bytes"], plan["rt_ld32"]), (72, 112))
        # The runtime words are the driver's: only the Metal buffers stay pointers.
        self.assertEqual(plan["pointers"], [(0, 168, 0), (1, 176, 1)])
        self.assertEqual(plan["buffers"], [(0, R), (1, R | W)])
        self.assertEqual(plan["ranges"], [(5, compute.RT_REQUEST, 108, 4, 0, b""),
                                          (5, compute.RT_SCALAR, 112, 2, 0, b"")])
        self.assertEqual((plan["table_start"], plan["table_bytes"]), (0, 184))

    def test_static_instance_profile(self):
        ld = {27: 92, 32: 232, 35: 1}
        plan = compute.inspect(*kernel(linker=ld), "k")
        self.assertEqual((plan["rt_driver_bytes"], plan["rt_ld32"]), (92, 232))
        for chip in ("g16g", "g17p"):
            with self.subTest(chip=chip):
                blob = compute.encode(chip, plan, bytes(256), 64, 8, bytes(32))
                self.assertEqual(unpack_from("<H", blob, 82)[0], 92)
                self.assertEqual(decode(blob)["ranges"], plan["ranges"])
        for old in (None, ({"ISC1", "RT"}, set())):
            with self.assertRaisesRegex(ValueError, "on g15s: driver lacks .*RI92"):
                compute.encode("g15s", plan, bytes(256), 64, 8, bytes(32), accept=old)
            with self.assertRaisesRegex(ValueError, "refused on g15g: driver lacks corrected static"):
                compute.encode("g15g", plan, bytes(256), 64, 8, bytes(32), accept=old)
        new = ({"ISC1", "RT", "RI92"}, set())
        compute.encode("g15g", plan, bytes(256), 64, 8, bytes(32), accept=new)
        blob = compute.encode("g15s", plan, bytes(256), 64, 8, bytes(32), accept=new)
        self.assertEqual(unpack_from("<H", blob, 82)[0], 92)
        self.assertEqual(decode(blob)["ranges"], plan["ranges"])
        with self.assertRaisesRegex(ValueError, "on g17s: 92 SCS driver bytes"):
            compute.encode("g17s", plan, bytes(256), 64, 8, bytes(32))
        for change in ({27: 88}, {27: 276}, {29: 0}, {32: 112}, {35: 0}, {35: 2}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "unsupported ray-tracing"):
                compute.inspect(*kernel(linker=ld | change), "k")
        with self.assertRaisesRegex(ValueError, "intersection function table"):
            compute.inspect(*kernel(dma=[{0: 3, 2: 46}, {0: 5, 1: 62, 2: 1, 3: 54}], linker=ld), "k")

    def test_primitive_protocol(self):
        ranges = [(5, 50, 108, 4, 0, b""), (6, 0, 124, 2, 0, bytes([0, 0, 1, 0]))]
        trace = (0, 0, "intersect_ray", 12, {78: 108, 84: 3, 92: 124})
        with patch("relocate.isa", return_value=(None, None)), patch("relocate.instructions") as ops:
            ops.return_value = [trace]
            compute.check_trace(b"", ranges, ".", driver_bytes=72)
            for bad in ({78: 110}, {84: 2}, {92: 125}, {92: 126}):
                ops.return_value = [trace, (*trace[:4], trace[4] | bad)]
                with self.assertRaisesRegex(ValueError, "primitive intersector profile or request"):
                    compute.check_trace(b"", ranges, ".", driver_bytes=72)
            ops.return_value = []
            with self.assertRaisesRegex(ValueError, "missing primitive intersector"):
                compute.check_trace(b"", ranges, ".", driver_bytes=72)

    def test_static_instance_protocol(self):
        ranges = [(5, 50, 108, 4, 0, b""), (6, 0, 116, 2, 0, bytes([1, 0, 5, 0]))]
        trace = (0, 0, "intersect_ray", 12, {78: 108, 84: 3, 92: 116})
        load = (12, 0, "ldscs", 14, {70: 3, 71: 1920})
        store = (26, 0, "stscs", 14, {70: 3, 71: 1920})
        with patch("relocate.isa", return_value=(None, None)), patch("relocate.instructions") as ops:
            ops.return_value = [trace, load, store]
            compute.check_trace(b"", ranges, ".", driver_bytes=92)
            for bad in ({78: 110}, {84: 2}, {92: 117}):
                ops.return_value = [trace, load, store, (*trace[:4], trace[4] | bad)]
                with self.assertRaisesRegex(ValueError, "profile or request"):
                    compute.check_trace(b"", ranges, ".", driver_bytes=92)
            for bad in ({70: 2}, {71: 1792}):
                ops.return_value = [trace, load, (*store[:4], store[4] | bad)]
                with self.assertRaisesRegex(ValueError, "missing instance intersector control"):
                    compute.check_trace(b"", ranges, ".", driver_bytes=92)

    def test_no_request_load(self):
        # Intersection function tables: the constant program builds the request itself.
        dma = [{0: 3, 2: 46, 3: 0}, {0: 5, 1: 62, 2: 1, 3: 54}]
        with self.assertRaisesRegex(ValueError, "intersection function table"):
            compute.inspect(*kernel(dma=dma), "k")

    def test_query(self):
        dma = [{0: 3, 2: 46, 3: 0}, {0: 5, 1: 62, 2: 1, 3: 54}]
        plan = compute.inspect(*kernel(dma=dma, linker={27: 276}), "k")
        self.assertEqual(plan["ranges"], [(5, compute.RT_SCALAR, 108, 2, 0, b"")])
        for chip in ("g15g", "g15s", "g16g", "g17p"):
            with self.subTest(chip=chip):
                blob = compute.encode(chip, plan, bytes(256), 64, 8, bytes(32))
                self.assertEqual(unpack_from("<H", blob, 82)[0], 276)
                self.assertEqual(blob[84], compute.FLAG_WRITES | compute.FLAG_RAY_TRACING)
        with self.assertRaisesRegex(ValueError, "on g17s: 276 SCS driver bytes"):
            compute.encode("g17s", plan, bytes(256), 64, 8, bytes(32))
        for linker in ({27: 276, 35: 1}, {27: 276, 29: 0}, {27: 276, 32: 232},
                       {27: 275}, {27: 277}, {27: 305}):
            with self.subTest(linker=linker), self.assertRaisesRegex(ValueError, "unsupported ray-tracing"):
                compute.inspect(*kernel(dma=dma, linker=linker), "k")

    def test_query_protocol(self):
        # Synthetic decoded fields. The profile can start at an odd halfword.
        ranges = [(6, 0, 116, 2, 0, bytes([0, 4, 5, 0]))]
        trace = (0, 0, "intersect_ray", 12, {84: 2, 92: 117})
        load = (12, 0, "ldscs", 14, {70: 2, 71: 1920})
        store = (26, 0, "stscs", 14, {70: 2, 71: 1920})
        record = (40, 0, "ldscs", 14, {70: 0, 71: 2048})
        with patch("relocate.isa", return_value=(None, None)), patch("relocate.instructions") as ops:
            ops.return_value = [trace, load, store, record]
            compute.check_trace(b"", ranges, ".", driver_bytes=276)
            for bad in ({84: 3, 92: 117}, {84: 2, 92: 116}, {84: 2, 92: 118}):
                ops.return_value = [trace, load, store, record, (*trace[:4], bad)]
                with self.assertRaisesRegex(ValueError, "profile or request"):
                    compute.check_trace(b"", ranges, ".", driver_bytes=276)
            ops.return_value = [trace, load, store]
            with self.assertRaisesRegex(ValueError, "missing intersection query candidate record"):
                compute.check_trace(b"", ranges, ".", driver_bytes=276)
            for partial in ([trace, load, record],
                            [trace, store, record], [load, store, record]):
                ops.return_value = partial
                with self.assertRaisesRegex(ValueError, "missing intersection query control"):
                    compute.check_trace(b"", ranges, ".", driver_bytes=276)

    def test_encode(self):
        plan = compute.inspect(*kernel(), "k")
        code, digest = bytes(256), bytes(range(32))
        for chip in ("g15g", "g15s", "g16g", "g17p"):
            with self.subTest(chip=chip):
                blob = compute.encode(chip, plan, code, 64, 8, digest)
                self.assertEqual(unpack_from("<H", blob, 82)[0], 72)
                self.assertEqual(blob[84], plan["flags"])
                self.assertEqual(decode(blob)["ranges"], plan["ranges"])
                for size in (40, 71, 73, 88, 296, 304):
                    with self.subTest(size=size), self.assertRaisesRegex(ValueError, f"refused on {chip}"):
                        compute.encode(chip, dict(plan, rt_driver_bytes=size), code, 64, 8, digest)
        # 72 bytes is a GEN1 intersector, or an instancing kernel on G17S.
        with self.assertRaisesRegex(ValueError, "on g17s: 72 SCS driver bytes"):
            compute.encode("g17s", plan, code, 64, 8, digest)

    def test_g17s(self):
        # AGX3C: no slot 66 at byte 120, 40 SCS driver bytes (Apple's intersector<>).
        md, ld = kernel(linker={27: 40})
        md = flatbuffer({0: {
            0: 8, 1: 64,
            2: [{0: 3, 2: 46, 3: 0}, {0: 5, 1: 50, 2: 2, 3: 54}, {0: 5, 1: 62, 2: 1, 3: 56}],
            3: 184, 4: pointers("compute", skip=(120,)),
            26: [{0: b"agc.main.constant_program", 2: 4, 3: [0, 1, 108]}],
            31: 48, 38: 20, 40: 1, 42: 20}})
        plan = compute.inspect(md, ld, "k")
        self.assertEqual(plan["rt_driver_bytes"], 40)
        self.assertEqual(plan["pointers"], [(0, 168, 0), (1, 176, 1)])
        blob = compute.encode("g17s", plan, bytes(256), 64, 8, bytes(range(32)))
        self.assertEqual(unpack_from("<H", blob, 82)[0], 40)
        self.assertEqual(blob[84], compute.FLAG_WRITES | compute.FLAG_RAY_TRACING)

        with self.assertRaisesRegex(ValueError, "M5: intersection_query.*244-byte"):
            compute.inspect(md, kernel(linker={27: 244})[1], "k")
        profile = {27: 72, 32: 232, 35: 1}
        _, ld = kernel(linker=profile)
        plan = compute.inspect(md, ld, "k")
        blob = compute.encode("g17s", plan, bytes(256), 64, 8, bytes(32))
        self.assertEqual(unpack_from("<H", blob, 82)[0], 72)
        with self.assertRaisesRegex(ValueError, "on g17p"):
            compute.encode("g17p", plan, bytes(256), 64, 8, bytes(32))
        with self.assertRaisesRegex(ValueError, "unsupported ray-tracing"):
            compute.inspect(*kernel(linker=profile), "k")
        for change in ({27: 71}, {27: 73}, {29: 0}, {32: 112}, {35: 2}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "unsupported ray-tracing"):
                compute.inspect(md, kernel(linker=profile | change)[1], "k")

    def test_ria3_candidate_queue(self):
        md = flatbuffer({0: {
            0: 8, 1: 64, 2: [{0: 3, 2: 46}, {0: 5, 1: 62, 2: 1, 3: 56}],
            3: 184, 4: pointers("compute", skip=(120,)),
            26: [{0: b"agc.main.constant_program", 2: 4, 3: [0, 1, 88]}],
            31: 48, 38: 20, 40: 1, 42: 20}})
        plan = compute.inspect(md, kernel(linker={27: 244})[1], "k")
        self.assertTrue(plan["rt_m5_query"])
        compute.check_accepted(plan, ({"ISC1", "RT", "RQ3"}, set()))
        with self.assertRaisesRegex(ValueError, "244-byte RIA3 candidate queue"):
            compute.check_accepted(plan, ({"ISC1", "RT"}, set()))
        with self.assertRaisesRegex(ValueError, "intersection_query.*244-byte"):
            compute.encode("g17s", plan, bytes(256), 64, 8, bytes(32))
        for missing in ("ISC1", "RT", "RQ3"):
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, "RQ3"):
                compute.encode("g17s", plan, bytes(256), 64, 8, bytes(32),
                               accept=({"ISC1", "RT", "RQ3"} - {missing}, set()))
        blob = compute.encode("g17s", plan, bytes(256), 64, 8, bytes(32),
                              accept=({"ISC1", "RT", "RQ3"}, set()))
        self.assertEqual(unpack_from("<H", blob, 82)[0], 244)
        with self.assertRaisesRegex(ValueError, "RIA3 primitive query"):
            compute.encode("g17p", plan, bytes(256), 64, 8, bytes(32))

        def op(name, fields):
            data = [0] * 100
            for i, value in fields.items():
                data[i] = value
            return 0, 0, name, 0, data

        ops = [op("intersect_ray", {85: 1, 63: 92, 70: 2}), op("ldscs", {67: 1, 71: 51}),
               op("imadd32", {30: 200, 38: 1}), op("stscs", {71: 832, 70: 2}),
               op("ldscs", {71: 832, 70: 2})] + [op("ldscs", {71: n}) for n in (960, 966, 968, 976)]
        with patch("relocate.isa", return_value=()), patch("relocate.instructions", return_value=ops) as decode:
            compute.check_m5_query_trace(b"", ".")
            for i in range(len(ops)):
                decode.return_value = ops[:i] + ops[i + 1:]
                with self.assertRaisesRegex(ValueError, "candidate queue"):
                    compute.check_m5_query_trace(b"", ".")

    def test_g17s_instance_trace(self):
        trace = (0, 0, "intersect_ray", 14, {28: 1})
        ops = [trace, (0, 0, "ldscs", 16, {10: 0, 67: 1, 70: 3, 71: 263})]
        ops += [(0, 0, "stscs", 14, {68: 3, 70: 3, 71: offset}) for offset in (0, 256)]
        ops += [(0, 0, "ldscs", 16, {10: 1, 68: 1, 70: 0, 71: offset}) for offset in (2112, 2114, 2116)]
        with patch("relocate.isa", return_value=(None, None)), patch("relocate.instructions") as decode_ops:
            decode_ops.return_value = ops
            compute.check_m5_instance_trace(b"", ".")
            for i in range(len(ops)):
                decode_ops.return_value = ops[:i] + ops[i + 1:]
                with self.assertRaisesRegex(ValueError, "instance payload"):
                    compute.check_m5_instance_trace(b"", ".")
            decode_ops.return_value = ops + [(*trace[:4], {28: 0})]
            with self.assertRaisesRegex(ValueError, "instance request"):
                compute.check_m5_instance_trace(b"", ".")

    def test_refusals(self):
        for linker, message in (({35: 1}, "unsupported ray-tracing kernel"),
                                ({27: 89}, "unsupported ray-tracing kernel"),
                                ({27: 276}, "unsupported ray-tracing kernel"),
                                ({33: 1}, "unsupported compute linker")):
            with self.subTest(linker=linker), self.assertRaisesRegex(ValueError, message):
                compute.inspect(*kernel(linker=linker), "k")
        dma = [{0: 3, 2: 46, 3: 0}, {0: 5, 1: 50, 2: 2, 3: 54}, {0: 5, 1: 62, 2: 2, 3: 56}]
        with self.assertRaisesRegex(ValueError, "driver buffer load"):
            compute.inspect(*kernel(dma=dma), "k")

    def test_linked_flag_leaves_rt_bytes(self):
        # Bytes 82..84 are only the ray-tracing driver byte count: linked functions are FLAG_LINKED.
        from test_compute import BASE
        blob = compute.encode("g15s", BASE, bytes(16), 0, 0, bytes(32), functions=b"ISF1")
        self.assertEqual(unpack_from("<H", blob, 82)[0], 0)
        self.assertEqual(blob[84], BASE["flags"] | compute.FLAG_LINKED)
        self.assertEqual(compute.FLAG_LINKED, 64)

    def test_flags_distinct(self):
        # Ray tracing has its own recipe flag, apart from the stage-in region (hk_isim_compute_abi.h).
        self.assertEqual(compute.FLAG_RAY_TRACING, 32)
        self.assertFalse(compute.FLAG_RAY_TRACING & (compute.FLAG_STAGE_IN | compute.FLAG_WRITES | compute.FLAG_MATRIX
                                                     | compute.FLAG_WRITES_IMAGES | compute.FLAG_READS_IMAGES))

    def test_calls_refused(self):
        with self.assertRaisesRegex(ValueError, "dynamic library calls"):
            compute.inspect(*kernel(), "k", {"gprs": 4})

    def test_plain_kernel_keeps_rt_fields_refused(self):
        md, ld = kernel()
        plain_ld = flatbuffer({0: {2: b"compute", 6: 64, 7: b"k", 31: 256, 32: 112}})
        with self.assertRaises(ValueError):
            compute.inspect(md, plain_ld, "k")



class IntersectionFunctionTests(unittest.TestCase):
    @staticmethod
    def op(at, name, fields, form=7, size=4):
        f = [0] * 110
        for k, v in fields.items():
            f[k] = v
        return at, form, name, size, f

    def table_load(self):
        """A constant program's table load, its two promotions to u108 and its null test in r6."""
        def promotion(src, dst):
            return self.op(src, "copy", {3: dst, 9: 3, 10: 2, 16: src, 23: 2, 24: 2})
        test = {2: 12, 9: 2, 10: 2, 16: 8, 30: 10, 23: 2, 24: 2, 37: 2, 38: 2}
        return [self.op(0, "lddev", {2: 8, 73: 3}), promotion(8, 108), promotion(10, 110), self.op(12, "bit_or", test)]

    def test_table_test_finds_one_loaded_and_tested_quadword(self):
        pre = self.table_load()
        self.assertEqual(intersection.table_test(pre), (108, 12))
        for bad in (pre[:-1], pre[:2] + pre[3:], pre + [self.op(16, "bit_or", {
                2: 14, 9: 2, 10: 2, 16: 8, 30: 10, 23: 2, 24: 2, 37: 2, 38: 2})], [
                self.op(0, "lddev", {2: 8, 73: 3, 75: 4})] + pre[1:]):
            with self.assertRaisesRegex(ValueError, "promotion"):
                intersection.table_test(bad)

    def test_only_hardware_request_copies_are_cleared(self):
        op = self.op

        def move(pc, reg, uniform):
            return op(pc, "copy", {2: reg, 9: 2, 10: 2, 17: uniform, 23: 3, 24: 2, 28: 3, 29: 35})

        pre = self.table_load()
        ops = [op(0, "clr", {2: 12, 9: 2, 10: 2, 14: 3, 15: 25}), move(4, 40, 108),
               op(8, "bit_or", {17: 108, 31: 110}), move(12, 42, 110), op(16, "intersect_ray", {17: 40})]

        class Decoder:
            class C:
                @staticmethod
                def compose(form, fields):
                    return bytes([fields[2]]) * 4

            def decode(self, data, forms):
                f = ops[0][-1].copy()
                f[2] = data[0]
                return forms[0], f

        def rewrite(p, body):
            with patch.object(intersection, "instructions", side_effect=[p, body]):
                return intersection.bind_default_pool(bytes(36), 16, (Decoder(), None))

        self.assertEqual(rewrite(pre, ops), bytes(20) + bytes([40]) * 4 + bytes(4) + bytes([42]) * 4 + bytes(4))
        with self.assertRaisesRegex(ValueError, "promotion"):
            rewrite(pre[:-1], ops)
        with self.assertRaisesRegex(ValueError, "copy"):
            rewrite(pre, ops[:3] + ops[4:])
        with self.assertRaisesRegex(ValueError, "overwritten"):
            rewrite(pre, ops[:2] + [move(8, 40, 122)] + ops[3:])
        with self.assertRaisesRegex(ValueError, "operands"):
            rewrite(pre, ops + [op(20, "intersect_ray", {17: 42})])

    def test_launch_flags_match_a_launch_without_a_table(self):
        """Only the immediates of the known selects on the null test change, and only for known options."""
        boxes, triangles = ((16, 0), (1, 0)), ((16, 0), (17, 1), (18, 2), (1, 0))
        for chip, target in intersection.TARGETS.items():
            def select(at, null, other, test=12, extra=()):
                fields = target.fields | {3: 4, 10: 2, 11: 1, target.test: test, target.null: null, target.other: other}
                return self.op(at, target.name, fields | dict(extra), target.forms[0], 2)

            class Decoder:
                class C:
                    @staticmethod
                    def compose(form, fields):
                        return bytes([fields[target.null], fields[target.other]])

                def decode(self, data):
                    return target.forms[0], select(0, *data)[-1]

            def rewrite(pairs, triangle, extra=(), **kw):
                pre = self.table_load() + [select(16 + 2 * i, *p, **kw) for i, p in enumerate(pairs)]
                pre += [select(40, *p) for p in extra]
                with patch.object(intersection, "instructions", return_value=pre):
                    out = intersection.set_launch_flags(bytes(range(64)), 48, (Decoder(), None), chip, triangle)
                n = 16 + 2 * len(pairs)
                self.assertEqual((out[:16], out[n:]), (bytes(range(16)), bytes(range(n, 64))))
                return [tuple(out[i:i + 2]) for i in range(16, n, 2)]

            with self.subTest(chip=chip):
                self.assertEqual(rewrite(boxes, False), [(16, 33), (18, 19)])
                self.assertEqual(rewrite(triangles, True), [(16, 17), (17, 17), (18, 17), (22, 23)])
                # A cull mode, a forced opacity or a second option word is no option this launch has.
                for pairs, triangle in ((boxes, True), (triangles, False), (((20, 4), (1, 0)), False),
                                        (((17, 1), (1, 0)), False), (boxes[:1], False), (boxes + boxes[:1], False)):
                    with self.assertRaisesRegex(ValueError, "launch options"):
                        rewrite(pairs, triangle)
                with self.assertRaisesRegex(ValueError, "launch options"):
                    rewrite(boxes, False, extra=((32, 0),))
                with self.assertRaisesRegex(ValueError, "launch options"):
                    rewrite(boxes, False, test=14)

    def test_g15s_reads_the_high_request_dword_only_in_the_null_test(self):
        operands = {7: ({23, 37}, {17, 31}), 8: ((), ())}

        def check(*ops):
            with patch.object(intersection, "instructions", side_effect=[self.table_load(), ops]), \
                    patch.object(compute, "check_trace") as trace, \
                    patch.object(intersection.ftab, "operand_fields", return_value=operands):
                intersection.check_request(bytes(32), 16, {"ranges": [], "rt_driver_bytes": 72}, ".", ())
                self.assertEqual(trace.call_args.kwargs, {"driver_bytes": 72, "request": 108})

        test = self.op(0, "bit_or", {17: 108, 23: 3, 24: 2, 31: 110, 37: 3, 38: 2})
        low = self.op(4, "copy", {17: 108, 23: 3, 24: 2})
        check(test, low, self.op(8, "intersect_ray", {78: 108}, form=8))
        for bad in (self.op(4, "copy", {17: 110, 23: 3, 24: 2}), self.op(4, "copy", {17: 108, 23: 3, 24: 3}),
                    self.op(4, "copy", {17: 111, 23: 3, 24: 1}),
                    self.op(4, "iadd", {17: 108, 23: 3, 24: 2, 31: 110, 37: 3, 38: 2})):
            with self.assertRaisesRegex(ValueError, "intersection table at 0x4"):
                check(test, bad)

    def table_kernel(self, driver, instance, skip=()):
        """Synthetic metadata of a kernel whose constant program loads the request record."""
        md = flatbuffer({0: {
            0: 8, 1: 64, 2: [{0: 3, 2: 46}, {0: 5, 1: 62, 2: 1, 3: 56}],
            3: 184, 4: pointers("compute", skip=skip, users=((0, 168, 0), (1, 176, 0))),
            26: [{0: b"agc.main.constant_program", 2: 4, 3: [24, 88]}],
            31: 64, 38: 20 if skip else 12, 40: 1, 42: 20 if skip else 12}})
        return md, kernel(linker={27: driver, 35: instance, 32: 232 if instance else 112})[1]

    def test_table_profiles_name_their_chips(self):
        gen1, m5 = ("g15g", "g15s", "g16g", "g17p"), ("g17g", "g17s")
        for driver, instance, chips in ((40, 0, m5), (72, 1, m5), (72, 0, gen1), (92, 1, gen1)):
            with self.subTest(driver=driver, instance=instance):
                skip = (120,) if chips == m5 else ()
                md, ld = self.table_kernel(driver, instance, skip)
                plan = compute.inspect(md, ld, "k", ift=True)
                self.assertEqual((plan["pointers"], plan["intersection"]),
                                 ([(0, 168, 0), (1, 176, 0)], (chips, bool(instance))))
                with self.assertRaisesRegex(ValueError, "intersection function table"):
                    compute.inspect(md, ld, "k")
                # The other chip's runtime words with this payload.
                other = self.table_kernel(driver, instance, () if skip else (120,))
                try:
                    named = compute.inspect(*other, "k", ift=True)["intersection"][0]
                except ValueError:
                    named = ()
                self.assertFalse(set(named) & set(chips))
                trailer = b"ISF1" + pack("<BBH", 1, 0, 1)
                accept = {"ISC1", "RT", "CF", "RI92", "IF3", "IF3H"}
                for chip in chips:
                    recipe = compute.encode(chip, plan, bytes(256), 64, 8, bytes(32), trailer, accept=(accept, set()))
                    self.assertEqual((recipe[4:8], recipe[84]), (chip.encode(), plan["flags"] | compute.FLAG_LINKED))
                    word = "IF3H" if chip in ("g16g", "g17p") else "IF3"
                    for missing in ("ISC1", "RT", "CF", word):
                        with self.assertRaisesRegex(ValueError, rf"\({word}\)"):
                            compute.encode(chip, plan, bytes(256), 64, 8, bytes(32), trailer,
                                           accept=(accept - {missing}, set()))
                    with self.assertRaisesRegex(ValueError, rf"\({word}\)"):
                        compute.encode(chip, plan, bytes(256), 64, 8, bytes(32), trailer)
                with self.assertRaisesRegex(ValueError, "without its linked programs"):
                    compute.encode(chip, plan, bytes(256), 64, 8, bytes(32), accept=(accept, set()))
                for wrong in {*gen1, *m5} - {*chips}:
                    with self.assertRaisesRegex(ValueError, "intersection function table on " + wrong):
                        compute.encode(wrong, plan, bytes(256), 64, 8, bytes(32), trailer, accept=(accept, set()))
        for driver, instance in ((40, 1), (92, 0), (276, 0), (244, 0), (88, 0)):
            for skip in ((), (120,)):
                with self.assertRaisesRegex(ValueError, "unsupported"):
                    compute.inspect(*self.table_kernel(driver, instance, skip), "k", ift=True)
        with self.assertRaisesRegex(ValueError, "intersection function table profile"):
            compute.inspect(*kernel(), "k", ift=True)

    def test_leaf_programs_are_numbered_after_their_kernel(self):
        for first in ({}, {1: 0}, {1: 1}, {1: 7}):  # a kernel made first of all has no field 1
            with patch.object(intersection.ftab, "metadata", return_value=flatbuffer({0: {2: b"compute"} | first})):
                self.assertEqual([intersection.numbered(b"kernel", i) for i in (1, 2, 6)],
                                 [first.get(1, 0) + i for i in (1, 2, 6)])

    def test_leaf_launch_resources_and_commit(self):
        md = {0: 32, 1: 5, 2: [{0: 3, 2: 4}, {0: 6, 2: 1, 3: 4}], 3: 16,
              4: [{0: 0, 1: 0x90000a}, {0: 5, 1: 7, 2: 2}], 13: b"data"}
        ld = {1: 1, 2: b"intersection-(user)", 6: 64, 7: b"disc", 29: 1}
        symbols = {0: "_agc.main.constant_program", 64: "_agc.main"}
        for chip, target in intersection.TARGETS.items():
            def decode(fields, stores=target.boxes, final="end", triangle=False, linker=ld, names=symbols, instancing=False):
                ops = [(0, 0, "stscs", 0, {70: s, 71: n}) for s, n in stores]
                ops.append((0, 0, final, 0, {}))
                with patch.object(intersection.ftab, "metadata", side_effect=[
                        flatbuffer({0: fields}), flatbuffer({0: linker})]), \
                        patch.object(intersection.ftab, "text_symbols", return_value=(bytes(80), names, [])), \
                        patch.object(intersection, "check_preamble"), \
                        patch.object(intersection, "instructions", return_value=ops):
                    return intersection.leaf(None, chip, "disc", 1, (), triangle, instancing)

            with self.subTest(chip=chip):
                self.assertEqual(decode(md), (bytes(16), pack("<IHHHBBB", 16, 64, 1, 4, 0, 0, 7) + b"data"))
                self.assertEqual(decode(md, target.triangles, triangle=True)[1][10:12], b"\1\0")
                for bad in ({0: 129}, {9: 1}, {31: 4}, {38: 1}, {13: b""}, {3: 8},
                            {4: [md[4][0], {0: 5, 1: 31, 2: 2}]},
                            {4: [{0: 0, 1: 0x90000b}, md[4][1]]}):
                    with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "uniforms or resources"):
                        decode(md | bad)
                twice = {1: 7, 2: [{0: 3, 2: 6}, {0: 6, 2: 1, 3: 6}], 3: 24, 4: [*md[4], {0: 5, 1: 7, 2: 4}]}
                with self.assertRaisesRegex(ValueError, "uniforms or resources"):
                    decode(md | twice)
                for args in (dict(stores=target.boxes - {(0, 24)}), dict(stores=target.boxes | {(0, 4)}),
                             dict(triangle=True), dict(final="copy")):
                    with self.assertRaisesRegex(ValueError, "leaf result"):
                        decode(md, **args)
                # A box behind an instance stores a pair's fields but stays class 0. G17S has two spellings.
                self.assertEqual(decode(md, target.triangles, instancing=True)[1][10:12], b"\0\0")
                with self.assertRaisesRegex(ValueError, "leaf result"):
                    decode(md, target.boxes, instancing=True)
                swapped = {(1 - s if n in (2112, 2116) else s, n) for s, n in target.triangles}
                if swapped != target.triangles:
                    self.assertEqual(decode(md, swapped, instancing=True)[1][10:12], b"\0\0")
                    for args in (dict(triangle=True), dict(triangle=True, instancing=True)):
                        with self.assertRaisesRegex(ValueError, "leaf result"):
                            decode(md, swapped, **args)
                with self.assertRaisesRegex(ValueError, "leaf instruction"):
                    decode(md, final="stdev")
                for args in (dict(linker=ld | {1: 2}), dict(linker=ld | {7: b"slab"}), dict(linker=ld | {29: 0}),
                             dict(names={0: "_agc.main"})):
                    with self.assertRaisesRegex(ValueError, "leaf identity"):
                        decode(md, **args)

    def test_a_driver_names_what_it_launches_on_the_chip(self):
        plan = {"flags": compute.FLAG_RAY_TRACING, "pointers": [], "ranges": [], "constants": [], "intersection": ((), True)}
        words = {"g15g": ("IF3", "IB3G"), "g15s": ("IF3", "IB3G"), "g16g": ("IF3H", "IB3G"), "g17p": ("IF3H", "IB3G"),
                 "g17g": ("IF3", "IB3"), "g17s": ("IF3", "IB3")}
        for chip, (plain, boxes) in words.items():
            for behind, needed in ((False, {plain}), (True, {plain, boxes})):
                with self.subTest(chip=chip, behind=behind):
                    named = plan | {"chip": chip, "instance_boxes": behind}
                    compute.check_accepted(named, ({"ISC1", "RT"} | needed, set()))
                    for word in needed:
                        others = set(compute.RT_TRIALS) - {word}
                        with self.assertRaisesRegex(ValueError, rf"\({word}\)"):
                            compute.check_accepted(named, ({"ISC1", "RT"} | others, set()))

    def test_duplicate_data_sections_preserve_order(self):
        header = pack("<8I", 0xfeedfacf, 0x1000013, 355, 1, 1, 232, 0, 0)
        cmd = pack("<II56xI4x", 25, 232, 2)
        sections = b"".join(pack("<16s16sQQI28x", b"__data", b"__DATA", 0, 4, pos)
                            for pos in (264, 268))
        data = header + cmd + sections + b"leafmain"
        self.assertEqual(intersection.objects(data, "g17s"), [b"leaf", b"main"])
        with self.assertRaisesRegex(ValueError, "truncated"):
            intersection.objects(data[:-1], "g17s")
        with self.assertRaisesRegex(ValueError, "container"):
            intersection.objects(data, "g17p")

    def test_linked_intersection_function_kind(self):
        library = mtlb([("k", 2, MODULE + b"kernel"), ("is0", 6, MODULE + b"box"), ("f", 4, MODULE + b"visible")])
        self.assertTrue(batch.intersection_function([library], "is0"))
        self.assertFalse(batch.intersection_function([library], "f"))
        self.assertFalse(batch.intersection_function([library], "missing"))
        self.assertEqual(batch.find_air([library], "visible", "f"), MODULE + b"visible")

if __name__ == "__main__":
    unittest.main()

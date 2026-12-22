"""Tensor arguments (tensor.py) and their compute recipes (compute.py)."""
from pathlib import Path
from struct import unpack_from
import tempfile
import unittest

import compute
import tensor
from test_compute import B, CALLS, R, W, add_calls, add_pointer, decode, flatbuffer, kernel

T = compute.ACCESS_TENSOR
WIDTH_TABLE = bytes(tensor.WIDTHS) + bytes(7) + bytes.fromhex("1400000000000000")


def tensor_kernel(slot=2):
    """kernel(): a tensor argument at `slot` (read through the table at source 64), and the
    width table behind a kind-9 range at u40."""
    m, ld = kernel()
    add_pointer(m, compute.TENSORS)
    add_pointer(m, slot)
    m[13] = WIDTH_TABLE
    m[2].append({0: compute.LITERAL_ADDRESS, 2: 2, 3: 20, 4: 0})
    return m, ld


def plan_of(m, ld, tensors, calls=None):
    return compute.inspect(flatbuffer({0: m}), flatbuffer({0: ld}), "k", calls, tensors=tensors)


class DescriptorTests(unittest.TestCase):
    def test_layout(self):
        dims = list(range(3, 19))
        strides = tensor.packed_strides([3, 4, 5, 6] + [1] * 12)
        raw = tensor.descriptor(0x1234_5678_9000, dims, strides, "half")
        self.assertEqual(len(raw), 256)
        self.assertEqual(unpack_from("<Q", raw, 0)[0], 0x1234_5678_9000)
        self.assertEqual(unpack_from("<4I", raw, 16), (3, 4, 5, 6))
        self.assertEqual(unpack_from("<12I", raw, 64), tuple(range(7, 19)))
        # Byte strides of dimensions 1..15; dimension 0's is implicit.
        self.assertEqual(unpack_from("<3I", raw, 32), (6, 24, 120))
        self.assertEqual(unpack_from("<12I", raw, 112), (720,) * 12)
        self.assertEqual((raw[54], unpack_from("<Q", raw, 56)[0]), (16, 3))
        # Everything else is zero: bytes 8..15 and the high stride bits at 48..53.
        listed = set(range(0, 8)) | set(range(16, 48)) | set(range(54, 64)) | set(range(64, 160))
        self.assertFalse(any(raw[i] for i in range(256) if i not in listed))

    def test_cpu_reference(self):
        raw = tensor.descriptor(0, [3, 4], [1, 6], "float")
        self.assertEqual([tensor.get_extent(raw, i) for i in range(2)], [3, 4])
        self.assertEqual([tensor.get_stride(raw, i) for i in range(2)], [1, 6])
        self.assertEqual(tensor.offset((2, 3), [1, 6], "float"), 80)
        for element, (code, size, _) in tensor.CODES.items():
            with self.subTest(element=element):
                self.assertEqual(tensor.WIDTHS[code], 8 * size)
                raw = tensor.descriptor(0, [5, 7], [1, 9], element)
                self.assertEqual(tensor.get_stride(raw, 1), 9)

    def test_refusals(self):
        for dims, strides in (([], []), ([2], [2]), ([2, 3], [1]), ([0], [1]), ([2, 2], [1, 0]),
                              ([1 << 31], [1]), ([2] * 17, [1] * 17)):
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                tensor.descriptor(0, dims, strides, "float")
        with self.assertRaisesRegex(ValueError, "byte stride past 32 bits"):
            tensor.descriptor(0, [2, 2], [1, 1 << 30], "float")


class NameTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(tensor.parse("tensor<half, dextents<int, 2>>"), ("half", "int", 2, None))
        self.assertEqual(tensor.parse("tensor<float, extents<int, 4, 4>>"), ("float", "int", 2, (4, 4)))
        self.assertEqual(tensor.admit("tensor<char, dextents<uint, 3>>"), ("char", "uint", 3, None))
        self.assertEqual(tensor.admit("tensor<float, dextents<long, 4>>"), ("float", "long", 4, None))

    def test_refusals(self):
        for name, message in (
                ("tensor<long, dextents<int, 2>>", "element type long"),
                ("tensor<float, dextents<ulong, 2>>", "index type ulong"),
                ("tensor<float, dextents<long, 5>>", "64-bit tensor index beyond rank 4"),
                ("tensor<float, dextents<int, 17>>", "rank or extents"),
                ("tensor<float, extents<int, 4, 0>>", "rank or extents"),
                ("tensor<float, dextents<int, 2>, tensor_inline>", "unsupported tensor argument"),
                ("buffer<float>", "unsupported tensor argument")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                tensor.admit(name)

    def test_no_reflection(self):
        with tempfile.TemporaryDirectory():
            self.assertEqual(tensor.arguments(b"\xcf\xfa\xed\xfe" + bytes(28)), {})


class TensorPlanTests(unittest.TestCase):
    NAME = {2: "tensor<float, dextents<int, 2>>"}

    def test_plan(self):
        m, ld = tensor_kernel()
        plan = plan_of(m, ld, self.NAME)
        self.assertEqual(plan["buffers"], [(0, R | W), (1, R | B), (2, R | B | T)])
        self.assertEqual(plan["pointers"], [(0, 0, 1), (compute.TENSORS, 8, 0), (2, 16, 0)])
        self.assertIn((compute.LITERAL_ADDRESS, 0, 40, 4, len(WIDTH_TABLE), WIDTH_TABLE), plan["ranges"])
        self.assertTrue(plan["flags"] & compute.FLAG_WRITES)
        # The recipe carries the literal after its range, its byte count in the offset field.
        blob = compute.encode("g17p", plan, b"\0" * 16, 0, 0, bytes(32))
        self.assertEqual(decode(blob)["ranges"], plan["ranges"])
        self.assertEqual(decode(blob)["buffers"], plan["buffers"])
        # From an offset on: 4 * the range's offset.
        m[2][-1][4] = 8
        plan = plan_of(m, ld, self.NAME)
        self.assertIn((compute.LITERAL_ADDRESS, 0, 40, 4, len(WIDTH_TABLE) - 32, WIDTH_TABLE[32:]),
                      plan["ranges"])
        # An unused tensor argument takes no buffer.
        plan = plan_of(m, ld, {**self.NAME, 5: "tensor<half, dextents<int, 1>>"})
        self.assertEqual([b[0] for b in plan["buffers"]], [0, 1, 2])

    def test_literal_capacity_counts_both_kinds(self):
        """Kind 6 literals and the kind-9 table go into the driver's literal storage, one after another in range
        order (hk_isim_compute.h): their sum counts, not each alone. A driver without LS holds 1024 bytes, so a
        recipe past that is refused by name here rather than failing at its decode; an LS driver sizes the
        storage from the recipe and takes it."""
        def plan(table_bytes):
            m, ld = kernel()
            m[13] = bytes(table_bytes)
            m[2].append({0: compute.LITERAL_ADDRESS, 2: 2, 3: 20, 4: 0})  # the table from offset 0, at u40
            m[2].append({0: 6, 2: 1, 3: 22})                               # 4 literal bytes at u44
            return plan_of(m, ld, None)
        fits = plan(compute.MAX_LITERAL_BYTES - 4)
        self.assertEqual(sum(len(r[5]) for r in fits["ranges"]), compute.MAX_LITERAL_BYTES)
        self.assertIn((6, 0, 44, 2, 0, bytes(4)), fits["ranges"])
        compute.check_literals(fits, None)
        past = plan(compute.MAX_LITERAL_BYTES - 3)
        self.assertEqual(compute.literal_bytes(past), compute.MAX_LITERAL_BYTES + 1)
        for accept in (None, ({"ISC1", "CH", "CL"}, set())):  # dynamic.accepted: (forms, ISR2 tags)
            with self.assertRaisesRegex(ValueError, r"^driver lacks literal ranges past 1024 bytes \(LS\)$"):
                compute.check_literals(past, accept)
        compute.check_literals(past, ({"ISC1", "CH", "CL", "LS"}, set()))

    def test_names_tensor_table(self):
        m, ld = tensor_kernel()
        self.assertTrue(compute.names_tensor_table(flatbuffer({0: m})))
        m, ld = kernel()
        self.assertFalse(compute.names_tensor_table(flatbuffer({0: m})))
        add_calls(m)  # a dylib call context names source 64 at byte 80
        self.assertTrue(compute.names_tensor_table(flatbuffer({0: m})))

    def test_refusals(self):
        def plan(change=lambda m: None, names=None, calls=None):
            m, ld = tensor_kernel()
            change(m)
            return plan_of(m, ld, self.NAME if names is None else names, calls)

        cases = {
            "tensor table without a bound tensor argument": dict(names={}),
            "tensor table without a bound tensor argument ": dict(names={3: self.NAME[2]}),
            "uniform load from a tensor argument": dict(names={1: self.NAME[2], 2: self.NAME[2]}),
            "element type long": dict(names={2: "tensor<long, dextents<int, 2>>"}),
            "invalid literal address range": dict(change=lambda m: m[2][-1].update({2: 1})),
            "invalid literal address range ": dict(change=lambda m: m[2][-1].update({4: 10})),
            "invalid literal address range  ": dict(change=lambda m: m[2][-1].update({1: 3})),
            "writable driver pointer": dict(change=lambda m: m[4][1].update({3: 1})),
        }
        for message, args in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message.strip()):
                plan(**args)

        def no_table(m):
            m[4].pop(1)
        with self.assertRaisesRegex(ValueError, "tensor argument without the tensor table"):
            plan(no_table)
        m, ld = kernel()
        add_pointer(m, compute.TENSORS)
        with self.assertRaisesRegex(ValueError, "tensor table without a bound tensor argument"):
            plan_of(m, ld, None)
        # Past 1024 literal bytes, only an LS driver takes the recipe: the plan is built, and
        # check_literals refuses it by name for any other driver.
        m, ld = kernel()
        m[13] = bytes(1100)
        m[2].append({0: compute.LITERAL_ADDRESS, 2: 2, 3: 20, 4: 0})
        big = plan_of(m, ld, None)
        self.assertEqual(compute.literal_bytes(big), 1100)
        refused = r"^driver lacks literal ranges past 1024 bytes \(LS\)$"
        with self.assertRaisesRegex(ValueError, refused):
            compute.check_literals(big, None)
        with tempfile.TemporaryDirectory() as tmp:
            from dynamic import accepted
            record = Path(tmp) / "1.accept"
            record.write_bytes(b"ISR1 ISR2 01 10 ISC1 CH CB CS CA CR RT CI CU CT TS CL BW")
            with self.assertRaisesRegex(ValueError, refused):
                compute.check_literals(big, accepted(record))
            with self.assertRaisesRegex(ValueError, refused):
                compute.check_accepted(big, accepted(record))
            record.write_bytes(b"ISR1 ISR2 01 10 ISC1 CH CB CS CA CR RT CI CU CT TS CL BW LS")
            compute.check_literals(big, accepted(record))
            compute.check_accepted(big, accepted(record))

    def test_call_context_row(self):
        """Byte 80 of the call context carries the tensor table when tensors are bound
        (refused: tensor_ops kernels link their runtime functions instead, runtimelib.py),
        and stays zero otherwise."""
        m, ld = kernel()
        add_calls(m)
        mb, lb = flatbuffer({0: m}), flatbuffer({0: ld})
        self.assertNotIn(compute.TENSORS, [p[0] for p in compute.inspect(mb, lb, "k", CALLS)["pointers"]])
        from bindings import Table
        t = Table(mb).table(0)
        self.assertEqual(compute.call_context(t, 0, 176, True),
                         [(compute.CALL_RECORD, 144, 0), (compute.TENSORS, compute.CALL_TENSORS, 0)])
        self.assertEqual(compute.CALL_CONTEXT[compute.CALL_TENSORS], compute.TENSORS)
        with self.assertRaisesRegex(ValueError, "^tensor arguments with ray tracing, linked functions "
                                                "or dynamic library calls are not carried yet$"):
            compute.inspect(mb, lb, "k", CALLS, tensors={1: self.NAME[2]})

    def test_check_accepted(self):
        from dynamic import accepted
        m, ld = tensor_kernel()
        plan = plan_of(m, ld, self.NAME)
        with tempfile.TemporaryDirectory() as tmp:
            record = Path(tmp) / "1.accept"
            record.write_bytes(b"ISR1 ISR2 01 10 ISC1 CH CB CS CA CR RT CI CU CT")
            with self.assertRaisesRegex(ValueError, r"^driver lacks tensors \(TS\)$"):
                compute.check_accepted(plan, accepted(record))
            record.write_bytes(b"ISR1 ISR2 01 10 ISC1 CH CB CS CA CR RT CI CU CT TS")
            with self.assertRaisesRegex(ValueError, r"^driver lacks the literal address range \(CL\)$"):
                compute.check_accepted(plan, accepted(record))
            record.write_bytes(b"ISR1 ISR2 01 10 ISC1 CH CB CS CA CR RT CI CU CT TS CL")
            compute.check_accepted(plan, accepted(record))


if __name__ == "__main__":
    unittest.main()

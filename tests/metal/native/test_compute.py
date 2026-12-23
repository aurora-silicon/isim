"""CPU-only tests of native compute recipes. All tables and files are synthetic."""
from hashlib import sha256
import json
from pathlib import Path
import struct
from struct import calcsize, pack, pack_into, unpack_from
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import batch
from bindings import Table
import compute
import recipes
import worker

R, W, B = compute.ACCESS_READ, compute.ACCESS_WRITE, compute.ACCESS_BOUNDS
A = compute.ACCESS_HEAP_WRITE
END, NOP = bytes.fromhex("0e000000"), bytes.fromhex("0600")
DEFAULT_LOD = 0x477fe000
HEADER = "compute 0 multiple false stage_input None"
CONSTANTS = "constants FunctionConstantValues { by_index: {0: UInt(1)}, by_name: {} }"


class Words(list):
    """A vector of 64-bit scalars, as GPU_LD_MD field 4 holds the constexpr sampler words."""


def flatbuffer(fields):
    """test_bindings.flatbuffer, plus Words vectors. Dictionaries are tables, lists are offset vectors."""
    data = bytearray(8)

    def emit(value, pos):
        if isinstance(value, int):
            struct.pack_into("<Q" if value > 0xffffffff else "<I", data, pos, value)
            return
        if isinstance(value, dict):
            offsets = [0] * (max(value) + 1)
            for i, key in enumerate(value):
                offsets[key] = 8 * (i + 1)
            start = len(data)
            size = 4 + 2 * len(offsets)
            length = 8 + 8 * len(value)
            data.extend(struct.pack("<HH" + "H" * len(offsets), size, length, *offsets))
            data.extend(bytes(-len(data) % 8))
            table = len(data)
            data.extend(bytes(length))
            struct.pack_into("<I", data, table, table - start)
            for key, val in value.items():
                emit(val, table + offsets[key])
        else:
            table = len(data)
            data.extend(struct.pack("<I", len(value)))
            if isinstance(value, bytes):
                data.extend(value)
            elif isinstance(value, Words):
                data.extend(struct.pack(f"<{len(value)}Q", *value))
            else:
                data.extend(bytes(4 * len(value)))
                for i, val in enumerate(value):
                    emit(val, table + 4 + 4 * i)
            data.extend(bytes(-len(data) % 8))
        struct.pack_into("<I", data, pos, table - pos)

    emit(fields, 0)
    return bytes(data)


def kernel():
    """One written buffer through the pointer table and a bounded uniform load from another."""
    m = {
        0: 8,                                   # 16 GPRs
        1: 32,                                  # 64 uniform halves
        2: [{0: 3, 2: 2},                       # pointer table: 4 halves at u0
            {0: 5, 1: 1, 2: 2, 3: 16, 4: 3}],   # u32..u35 from buffer 1 at byte 12
        3: 8,
        4: [{0: 5, 1: 0, 2: 0, 3: 1}],          # buffer 0 at table byte 0, written
        26: [{0: b"agc.main.constant_program", 2: 4, 3: [32, 0, 1]}],
    }
    ld = {2: b"compute", 6: 64, 7: b"k", 31: 256}
    return m, ld


BASE = dict(gprs=16, pre_gprs=8, staging=0, pre_staging=0, scratch=0, pre_scratch=0, shared=0,
            uniforms=64, live=[0, 1, 32], table_start=0, table_bytes=8, block_bytes=0,
            ranges=[(5, 1, 32, 4, 12, b"")], pointers=[(0, 0, 1)], constants=[], threadgroups=[],
            buffers=[(0, R | W), (1, R | B)], textures=[], samplers=[], words=[],
            flags=compute.FLAG_WRITES, main_offset_bytes=64, max_threads=256)
LITERAL = bytes.fromhex("0080ff43")
# Constexpr sampler words: linear magnify and minify filters, nearest, and linear magnify only.
LINEAR, NEAREST, MIXED = 0x807bff0000084a49, 0x1122334400000041, 0x5566778800000241
IMPLICIT = 0x2049


def add_pointer(m, source, flags=0):
    """Append a pointer table entry. The table may grow up to u31."""
    m[4].append({0: 5, 1: source, 2: m[3] // 4, 3: flags})
    m[3] += 8
    m[2][0][2] = m[3] // 4


def add_block(m):
    """An 8-byte driver constant block at u40 with two threadgroup argument offsets."""
    m[9] = 8
    m[2].append({0: 0, 2: 2, 3: 20, 4: 0})
    m[10] = [{0: 43, 1: 2, 2: 1}, {0: 43, 1: 0, 2: 0}]


def add_layout(m, ld):
    """Every uniform range kind, a grid pointer, the launch sizes and the matrix flag."""
    add_block(m)
    add_pointer(m, compute.GRID_A)
    m[13] = LITERAL
    m[2] += [{0: 6, 2: 1, 3: 18}, {0: 5, 1: compute.GRID_B, 2: 1, 3: 22}]
    m[26][0][3] = [44, 40, 36, 32, 1, 0]
    m.update({14: 16, 31: 32, 28: 1024, 37: 8, 38: 24, 41: 16, 42: 24})
    ld[44] = 0


# Apple's fields 0, 56 and 57 for g17s kernels built on the compiler's 16x16x16 product, beside what the kernel
# holds at once: (accumulators, bytes of live A and B inputs). A thread holds 32 bytes of each accumulator.
MATRIX_KERNELS = {
    "one product, half inputs": ((18, 32, 64), (1, 32)),
    "one product into zero, its inputs dead by then": ((10, 32, 32), (1, 0)),
    "four products": ((72, 128, 256), (4, 128)),
    "seven products": ((126, 224, 448), (7, 224)),
    "four products of one input pair": ((48, 128, 160), (4, 32)),
    "one accumulator, four A, one B": ((30, 32, 112), (1, 80)),
    "two accumulators, four A, two B": ((44, 64, 160), (2, 96)),
    "one product beside 64 live floats": ((98, 32, 64), (1, 32)),
    "one product, int8 inputs": ((14, 32, 48), (1, 16)),
    "one product, one int8 input as A and B": ((12, 32, 40), (1, 8)),
    "sixteen products, three accumulators spilled": ((126, 416, 448), (13, 32)),
}


def add_images(m, ld):
    """Read-only, write-only and read-write textures, two bound samplers and three constexpr ones."""
    for source, flags in ((compute.TEXTURES, 0), (compute.IMAGES, 1), (compute.SAMPLERS, 0)):
        add_pointer(m, source, flags)
    reads = 1 << 1 | 1 << 5 | 1 << 66
    writes = 1 << 3 | 1 << 5 | 1 << 64
    ld.update({9: reads & (1 << 64) - 1, 10: reads >> 64, 11: writes & (1 << 64) - 1,
               12: writes >> 64, 13: 0b1010, 14: writes & 0xffffffff})
    ld[3] = [{3: 1, 4: 1, 10: DEFAULT_LOD, 12: LINEAR & 0xffffffff}, {12: NEAREST & 0xffffffff},
             {3: 1, 12: MIXED & 0xffffffff}, {10: DEFAULT_LOD, 12: IMPLICIT}]
    ld[4] = Words([LINEAR, NEAREST, MIXED])


def add_heap(m, ld, slots, sources=(compute.HEAP_TEXTURES, compute.HEAP_INFO)):
    """Heap tables and one ImageHeapIndex block word per slot, then Apple's 0x400000 word."""
    for source in sources:
        add_pointer(m, source)
    m[9] = 4 * (len(slots) + 1)
    m[2].append({0: 0, 2: len(slots) + 1, 3: 20, 4: 0})
    m[10] = [{0: 93, 1: slot, 2: i} for i, slot in enumerate(slots)]
    m[10].append({0: 93, 1: compute.HEAP_EXTRA, 2: len(slots)})


def add_calls(m, optional=True):
    """Apple's call context: 168 bytes of runtime words before the buffers, and its flag at u96."""
    m[4] = [{0: 5, 1: source, 2: offset // 4} for offset, source in compute.CALL_CONTEXT.items()
            if optional or offset != compute.CALL_OPTIONAL]
    m[4] += [{0: 0, 1: word, 2: offset // 4} for offset, word in compute.CALL_WORDS.items()]
    m[4].append({0: 5, 1: 0, 2: 42, 3: 1})             # buffer 0 at table byte 168, written
    m.update({1: 56, 3: 176})                           # 112 uniform halves, a 176-byte table
    m[2] = [{0: 3, 2: 44},                              # the table: 88 halves at u0
            {0: 5, 1: 1, 2: 2, 3: 50, 4: 3},            # u100..u103 from buffer 1 at byte 12
            {0: 5, 1: compute.CALL_FLAG, 2: 1, 3: 48}]  # the flag at u96
    m[26][0][3] = [72, 73, 100]                         # the record pointer, as Apple's reads it


CALLS = dict(gprs=24, libraries=["libd.metallib"], symbols=["f"], linked_bytes=128)


def inspect(m, ld, function="k", accept=None):
    return compute.inspect(flatbuffer({0: m}), flatbuffer({0: ld}), function, accept=accept)


def accept_record(text):
    """dynamic.accepted's reading of a driver's accept record `text`, as the runtime sends it."""
    from dynamic import accepted
    with tempfile.TemporaryDirectory() as tmp:
        record = Path(tmp) / "1.accept"
        record.write_bytes(text)
        return accepted(record)


# The accept record of mesa 78de2801 (isim_decode_compute bounds max_threads by
# agx_occupancy_for_register_count), and one that names THREADS_ANY_REGISTERS.
OCCUPANCY_DRIVER = b"ISR1 ISR2 01 03 10 11 L2 FZ ISC1 CH CB CS CA CR RT CF CI CU CT TS CL BW"
THREADS_DRIVER = OCCUPANCY_DRIVER + b" T1"


def decode(blob):
    """Read an ISC1 blob the way isim_decode_compute (hk_isim_compute.h) does."""
    pos = calcsize(compute.HEADER)

    def take(fmt, count):
        nonlocal pos
        items = [unpack_from(fmt, blob, pos + i * calcsize(fmt)) for i in range(count)]
        pos += count * calcsize(fmt)
        return items

    nbuf, ntex, nsmp, nword, nlive, nptr, nrange, nconst, ntg = blob[85:94]
    lists = dict(buffers=take("<BB", nbuf), textures=take("<BB", ntex),
                 samplers=[x for x, in take("<B", nsmp)], words=[x for x, in take("<Q", nword)],
                 live=[x for x, in take("<H", nlive)], pointers=take("<BHB", nptr), ranges=[])
    for _ in range(nrange):
        (kind, source, start, count, offset), = take("<BBHHI", 1)
        literal = (blob[pos:pos + 2 * count] if kind == 6 else
                   blob[pos:pos + offset] if kind == compute.LITERAL_ADDRESS else b"")
        pos += len(literal)
        lists["ranges"].append((kind, source, start, count, offset, literal))
    lists["constants"] = take("<BBH", nconst)
    lists["threadgroups"] = [x for x, in take("<B", ntg)]
    if pos != len(blob):
        raise AssertionError("trailing recipe bytes")
    return lists


class ImageblockTests(unittest.TestCase):
    """GPU_METADATA field 19 marks an explicit-layout imageblock; GPU_ARCH_LD_MD field 0 is the
    bytes of one sample, which the recipe carries after the threadgroup list."""

    @staticmethod
    def arch(fields):
        return flatbuffer({0: fields})

    def test_imageblock(self):
        m, ld = kernel()
        m[19] = 1
        meta, link = flatbuffer({0: m}), flatbuffer({0: ld})
        with self.assertRaisesRegex(ValueError, "^unsupported compute imageblock layout$"):
            compute.inspect(meta, link, "k")
        code, digest = bytes(range(64)), bytes(range(32))
        for size in (2, 4, 8, 16, 32):
            plan = compute.inspect(meta, link, "k", arch=self.arch({0: size}))
            self.assertEqual(plan, dict(BASE, flags=compute.FLAG_WRITES | compute.FLAG_IMAGEBLOCK,
                                        imageblock=size))
            blob = compute.encode("g16g", plan, code, 0, 0, digest)
            self.assertEqual((blob[84], blob[-1]), (plan["flags"], size))
            self.assertEqual(blob[:-1], compute.encode("g16g", BASE, code, 0, 0, digest)[:84] + blob[84:85]
                             + compute.encode("g16g", BASE, code, 0, 0, digest)[85:])
        # Without field 19 the architecture record changes nothing.
        plain, _ = kernel()
        self.assertEqual(compute.inspect(flatbuffer({0: plain}), link, "k", arch=self.arch({0: 16})), BASE)

    def test_refusals(self):
        m, ld = kernel()
        m[19] = 1
        link = flatbuffer({0: ld})
        for arch, what in ((self.arch({0: 0}), "of 0-byte samples"), (self.arch({0: 33}), "of 33-byte samples"),
                           (self.arch({0: 64}), "of 64-byte samples"),
                           (self.arch({0: 16, 1: 2}), "layout fields")):
            with self.subTest(what=what), self.assertRaisesRegex(ValueError, what):
                compute.inspect(flatbuffer({0: m}), link, "k", arch=arch)
        with self.assertRaisesRegex(ValueError, "^unsupported compute imageblock layout$"):
            compute.inspect(flatbuffer({0: {**m, 19: 2}}), link, "k", arch=self.arch({0: 4}))
        with self.assertRaisesRegex(ValueError, "dynamic library calls"):
            compute.inspect(flatbuffer({0: m}), link, "k", calls=CALLS, arch=self.arch({0: 4}))

    def test_threadgroup_memory(self):
        """Threadgroup memory beside the block (CT), static or an argument, keeps its usual
        layout: Apple's code addresses it with or without a block alike."""
        m, ld = kernel()
        m[19] = 1
        plan = compute.inspect(flatbuffer({0: {**m, 28: 64}}), flatbuffer({0: ld}), "k", arch=self.arch({0: 4}))
        self.assertEqual((plan["shared"], plan["threadgroups"], plan["imageblock"]), (64, [], 4))
        self.assertTrue(plan["flags"] & compute.FLAG_IMAGEBLOCK)
        tg, tg_ld = kernel()
        add_layout(tg, tg_ld)
        tg[19] = 1
        tg[28] = 0
        plan = compute.inspect(flatbuffer({0: tg}), flatbuffer({0: tg_ld}), "k", arch=self.arch({0: 4}))
        self.assertEqual((plan["shared"], plan["imageblock"]), (0, 4))
        self.assertTrue(plan["threadgroups"])
        self.assertTrue(plan["flags"] & compute.FLAG_IMAGEBLOCK)


class InspectTests(unittest.TestCase):
    def test_minimal_kernel(self):
        m, ld = kernel()
        self.assertEqual(inspect(m, ld), BASE)
        # Empty uniform layout vectors are absent ones.
        m.update({6: [], 8: [], 12: []})
        self.assertEqual(inspect(m, ld), BASE)

    def test_the_number_of_a_kernel_in_its_process_changes_nothing(self):
        m, ld = kernel()
        ld[1] = 1
        self.assertEqual(inspect(m, ld), BASE)

    def test_constant_program_with_control_flow(self):
        # <function>.constant_program.cfg is the same constant program, with branches of its own.
        m, ld = kernel()
        m[26][0][0] = b"agc.main.constant_program.cfg"
        self.assertEqual(inspect(m, ld), BASE)
        m[26][0][0] = b"agc.main.constant_program.cfg2"
        with self.assertRaisesRegex(ValueError, "unexpected constant program"):
            inspect(m, ld)

    def test_max_threads(self):
        # A driver that names T1 takes 1024 threads at any register count (no static register split);
        # one that does not, or no driver named, gets agx_occupancy_for_register_count's bound, which
        # such a driver checks.
        threads, occupancy = accept_record(THREADS_DRIVER), accept_record(OCCUPANCY_DRIVER)
        self.assertEqual(compute.THREADS_ANY_REGISTERS, "T1")
        m, ld = kernel()
        del ld[31]
        for accept in (None, occupancy, threads):
            self.assertEqual(inspect(m, ld, accept=accept)["max_threads"], 1024)
        m[0] = 100  # 200 half registers
        for accept, want in ((None, 512), (occupancy, 512), (threads, 1024)):
            self.assertEqual(inspect(m, ld, accept=accept)["max_threads"], want)
        ld[31] = 2048
        for accept, want in ((None, 512), (occupancy, 512), (threads, 1024)):
            self.assertEqual(inspect(m, ld, accept=accept)["max_threads"], want)
        ld[31] = 64
        for accept in (None, occupancy, threads):
            self.assertEqual(inspect(m, ld, accept=accept)["max_threads"], 64)

    def test_occupancy_bound(self):
        # agx_performance.c occupancies[]: the bound a driver without T1 checks, step by step.
        steps = {2: 1024, 104: 1024, 106: 896, 112: 896, 114: 832, 128: 832, 136: 768, 138: 704,
                 144: 704, 146: 640, 160: 640, 162: 576, 184: 576, 208: 512, 210: 448, 232: 448,
                 234: 384, 256: 384}
        occupancy = accept_record(OCCUPANCY_DRIVER)
        for gprs, threads in steps.items():
            with self.subTest(gprs=gprs):
                self.assertEqual(compute.max_threads(gprs), threads)
                self.assertEqual(compute.group_threads(1024, gprs, occupancy), threads)
                self.assertEqual(compute.group_threads(1024, gprs), threads)
                self.assertEqual(compute.group_threads(1024, gprs, accept_record(THREADS_DRIVER)), 1024)
                self.assertEqual(compute.group_threads(96, gprs, occupancy), min(96, threads))

    def test_full_layout(self):
        m, ld = kernel()
        add_layout(m, ld)
        plan = inspect(m, ld)
        self.assertEqual(plan, dict(
            BASE, scratch=16, pre_scratch=32, shared=1024, staging=12, pre_staging=4,
            live=[0, 1, 32, 36, 40, 44], table_bytes=16, block_bytes=8,
            ranges=[(5, 1, 32, 4, 12, b""), (6, 0, 36, 2, 0, LITERAL), (0, 0, 40, 4, 0, b""),
                    (5, compute.GRID_B, 44, 2, 0, b"")],
            pointers=[(0, 0, 1), (compute.GRID_A, 8, 0)], constants=[(43, 0, 0), (43, 2, 4)],
            threadgroups=[0, 2], flags=compute.FLAG_WRITES | compute.FLAG_MATRIX))
        summary = json.loads(json.dumps(compute.summary(plan)))
        self.assertEqual(summary["ranges"][1], dict(kind=6, source=0, start=36, count=2, offset=0,
                                                    literal=LITERAL.hex()))
        self.assertEqual(plan["ranges"][1][5], LITERAL)

    def test_refusals(self):
        def block_constant(m, ld):
            add_block(m)
            m[10][0][0] = 42

        def block_offset(m, ld):
            add_block(m)
            m[10][0][2] = 2

        def block_duplicate(m, ld):
            add_block(m)
            m[10][1][1] = 2

        def write_mask(m, ld):
            add_pointer(m, compute.IMAGES, 1)
            ld[11] = 1 << 3

        def heap_off_masks(m, ld):
            # A heap-only texture would shift the dense texture table.
            add_heap(m, ld, [0, 1])
            add_pointer(m, compute.TEXTURES)
            ld[9] = 1

        def sampler_bit(m, ld):
            add_pointer(m, compute.SAMPLERS)
            ld[13] = 1 << 16

        cases = [
            ("metadata field", lambda m, ld: m.update({5: 0}), r"compute metadata fields \[5\]"),
            ("linker field", lambda m, ld: ld.update({8: 0}), r"compute linker fields \[8\]"),
            ("stage", lambda m, ld: ld.update({2: b"vertex"}), "unexpected linked kernel"),
            ("function", lambda m, ld: ld.update({7: b"j"}), "unexpected linked kernel"),
            *[(f"field {i}", lambda m, ld, i=i: m.update({i: [0]}), "unsupported uniform layout")
              for i in (6, 8, 12)],
            ("unknown driver table", lambda m, ld: add_pointer(m, 41), "unsupported pointer source 41"),
            ("writable heap", lambda m, ld: add_pointer(m, compute.HEAP_TEXTURES, 1), "writable driver pointer"),
            # Heap indices beside a texture read through the dense table: not data (HD), and no heap.
            ("indices without heap", lambda m, ld: (add_heap(m, ld, [0], (compute.TEXTURES,)), ld.update({9: 1})),
             "disagree with the texture heap"),
            ("heap index", lambda m, ld: add_heap(m, ld, [128]), "invalid image heap index"),
            ("heap slot", lambda m, ld: add_heap(m, ld, [40]), "unsupported texture heap slot"),
            ("atomics without heap", lambda m, ld: ld.update({14: 1}), "inconsistent texture write masks"),
            ("heap off the masks", heap_off_masks, "texture heap disagrees with texture masks"),
            ("masks off the heap", lambda m, ld: (add_heap(m, ld, [0]), ld.update({14: 2})),
             "texture heap disagrees with texture masks"),
            ("duplicate heap index", lambda m, ld: (add_heap(m, ld, [0]), m[10].append({0: 93, 1: 0, 2: 1})),
             "duplicate driver constant"),
            ("constant type", block_constant, "unsupported driver constant 42"),
            ("[41] > [14]", lambda m, ld: m.update({14: 16, 41: 20}), "invalid launch sizes"),
            ("[42] > [38]", lambda m, ld: m.update({38: 8, 42: 10}), "invalid launch sizes"),
            ("table source", lambda m, ld: m[2][0].update({1: 1}), "invalid pointer table range"),
            ("overlap", lambda m, ld: m[2][1].update({3: 1}), "overlapping or invalid uniform range"),
            ("range kind", lambda m, ld: m[2][1].update({0: 7}), "unsupported uniform range kind 7"),
            ("load source", lambda m, ld: m[2][1].update({1: 41}), "unsupported uniform load source 41"),
            ("stage-in range", lambda m, ld: m[2][1].update({1: compute.STAGE_IN, 2: 4, 4: 3}),
             "invalid stage-in region range"),
            ("writable stage-in", lambda m, ld: add_pointer(m, compute.STAGE_IN, 1), "writable driver pointer"),
            ("writable grid", lambda m, ld: add_pointer(m, compute.GRID_A, 1), "writable driver pointer"),
            ("duplicate source", lambda m, ld: add_pointer(m, 0), "missing or duplicate pointer"),
            ("pointer past table", lambda m, ld: m[4][0].update({2: 2}), "invalid pointer table entry"),
            ("pointer flags", lambda m, ld: m[4][0].update({3: 2}), "invalid pointer table entry"),
            ("live input", lambda m, ld: m[26][0].update({3: [10]}), "input outside uniform ranges"),
            ("no GPRs", lambda m, ld: m.update({0: 0}), "invalid launch sizes"),
            ("GPRs", lambda m, ld: m.update({0: 129}), "invalid launch sizes"),
            ("odd staging", lambda m, ld: m.update({38: 3}), "invalid launch sizes"),
            ("unbound block", lambda m, ld: m.update({9: 8}), "unbound driver constant block"),
            ("argument offset", block_offset, "invalid threadgroup argument"),
            ("argument index", block_duplicate, "duplicate driver constant"),
            ("images unwritten", lambda m, ld: add_pointer(m, compute.IMAGES, 1), "image table disagrees"),
            ("write masks", write_mask, "inconsistent texture write masks"),
            ("texture table", lambda m, ld: ld.update({9: 1}), "texture table disagrees"),
            ("sampler mask", sampler_bit, "unsupported sampler layout"),
            ("sampler table", lambda m, ld: ld.update({13: 1}), "sampler table disagrees"),
        ]
        for name, mutate, message in cases:
            with self.subTest(name):
                m, ld = kernel()
                mutate(m, ld)
                with self.assertRaisesRegex(ValueError, message):
                    inspect(m, ld)

    def test_bindless_heaps(self):
        # A bindless kernel: texture and sampler heaps, its own sampler states as heap indices 0..n-1.
        m, ld = kernel()
        add_pointer(m, compute.HEAP_TEXTURES)
        add_pointer(m, compute.HEAP_SAMPLERS)
        ld[4] = Words([0x807bff0000080a92])
        ld[3] = [{0: 4, 1: 4, 2: 4, 3: 1, 4: 1, 12: 0x80a92}]
        plan = inspect(m, ld)
        self.assertEqual(plan["pointers"], [(0, 0, 1), (compute.HEAP_TEXTURES, 8, 0), (compute.HEAP_SAMPLERS, 16, 0)])
        self.assertEqual(plan["words"], [0x807bff0000080a92])
        self.assertEqual(plan["samplers"], [])
        # Bound samplers and the sampler heap together are refused.
        for mutate in (lambda m, ld: ld.update({13: 1}), lambda m, ld: add_pointer(m, compute.SAMPLERS)):
            m, ld = kernel()
            add_pointer(m, compute.HEAP_SAMPLERS)
            mutate(m, ld)
            with self.subTest(), self.assertRaisesRegex(ValueError, "bound samplers in a bindless kernel"):
                inspect(m, ld)

    def test_icb_table(self):
        """A kernel that encodes indirect command buffers: the table is the highest free buffer slot, by pointer, preloaded
        from its head by a range, or both."""
        T, F = compute.ICB_TABLE, compute.FLAG_WRITES
        load = {0: 5, 1: T, 2: 2, 3: 20, 4: 2}          # 8 bytes at byte 8: the pipelines' base

        def one(pointer, *loads):
            m, ld = kernel()
            if pointer:
                add_pointer(m, T)
            m[2].extend(dict(r) for r in loads)
            m[26][0][3] = [0, 1, 32] + [40, 42] * bool(loads)
            return inspect(m, ld)
        table = [(0, 0, 1), (30, 8, 0)]
        loaded = [(5, 1, 32, 4, 12, b""), (5, 30, 40, 4, 8, b"")]
        self.assertEqual(one(True), dict(BASE, table_bytes=16, pointers=table, buffers=[(0, R | W), (1, R | B), (30, R)],
                                         flags=F, icb_table=30))
        self.assertEqual(one(True, load), dict(BASE, live=[0, 1, 32, 40, 42], table_bytes=16, pointers=table, ranges=loaded,
                                               buffers=[(0, R | W), (1, R | B), (30, R | B)], flags=F, icb_table=30))
        self.assertEqual(one(False, load), dict(BASE, live=[0, 1, 32, 40, 42], ranges=loaded,
                                                buffers=[(0, R | W), (1, R | B), (30, R | B)], flags=F, icb_table=30))
        for past in ({**load, 4: 3}, {**load, 2: 4}):
            with self.subTest(past), self.assertRaisesRegex(ValueError, "invalid indirect command buffer table range"):
                one(False, past)
        # A writable table is no table.
        m, ld = kernel()
        add_pointer(m, T, 1)
        with self.assertRaisesRegex(ValueError, "writable driver pointer"):
            inspect(m, ld)
        # In a kernel with a call context, source 49 is the context's byte 40 and not this table.
        m, ld = kernel()
        m[2].append(dict(load))
        m[26][0][3] = [0, 1, 32, 40, 42]
        for calls in (dict(calls=CALLS), dict(context=True)):
            with self.subTest(calls), self.assertRaisesRegex(ValueError, f"unsupported uniform load source {T}"):
                compute.inspect(flatbuffer({0: m}), flatbuffer({0: ld}), "k", **calls)

    def test_icb_table_without_a_free_slot(self):
        """The table takes the one slot a kernel leaves free. One that leaves none has nowhere to put it."""
        for used, slot in ((30, 30), (31, None)):
            m, ld = kernel()                            # uses slots 0 and 1
            for source in (*range(2, used), compute.ICB_TABLE):
                add_pointer(m, source)
            m[1], m[2][1][3], m[26][0][3] = 66, 64, [0, 1, 128]     # the table reaches past u32 now, where the load was
            with self.subTest(used):
                if slot is None:
                    with self.assertRaisesRegex(ValueError, "no free buffer slot for the indirect command buffer table"):
                        inspect(m, ld)
                else:
                    self.assertEqual(inspect(m, ld)["icb_table"], slot)

    def test_stage_in(self):
        """Apple's fetch of a [[stage_in]] kernel: the region's pointer and its origin's words."""
        m, ld = kernel()
        add_pointer(m, compute.STAGE_IN)
        add_pointer(m, 3)
        m[2].append({0: 5, 1: compute.STAGE_IN, 2: 2, 3: 20})
        m[26][0][3] = [0, 1, 32, 40, 42]
        plan = inspect(m, ld)
        self.assertEqual(plan, dict(
            BASE, table_bytes=24, live=[0, 1, 32, 40, 42],
            ranges=[(5, 1, 32, 4, 12, b""), (5, compute.STAGE_IN, 40, 4, 0, b"")],
            pointers=[(0, 0, 1), (compute.STAGE_IN, 8, 0), (3, 16, 0)],
            buffers=[(0, R | W), (1, R | B), (3, R)],
            flags=compute.FLAG_WRITES | compute.FLAG_STAGE_IN))
        # The whole region loads; its pointer alone sets the flag too.
        m[2][-1].update({2: 6})
        self.assertEqual(inspect(m, ld)["ranges"][1], (5, compute.STAGE_IN, 40, 12, 0, b""))
        del m[2][-1]
        m[26][0][3] = [0, 1, 32]
        self.assertTrue(inspect(m, ld)["flags"] & compute.FLAG_STAGE_IN)
        blob = compute.encode("g17p", inspect(m, ld), b"\0" * 64, 0, 0, bytes(32))
        self.assertEqual(blob[84], compute.FLAG_WRITES | compute.FLAG_STAGE_IN)

    def test_attribute_stride(self):
        """Dynamic-stride layouts: an AttributeStride constant per layout buffer, each a push word."""
        m, ld = kernel()
        add_pointer(m, compute.STAGE_IN)
        add_pointer(m, 3)
        add_pointer(m, 5)
        # Apple's two-layout block: buffer 3 at word 0, buffer 5 at word 2.
        m[9] = 12
        m[2].append({0: 0, 2: 3, 3: 20, 4: 0})
        m[10] = [{0: 131, 1: 5, 2: 2}, {0: 131, 1: 3}]
        plan = inspect(m, ld)
        self.assertEqual(plan["constants"], [(131, 3, 0), (131, 5, 8)])
        self.assertEqual(plan["buffers"], [(0, R | W), (1, R | B), (3, R | compute.ACCESS_STRIDE),
                                           (5, R | compute.ACCESS_STRIDE)])
        self.assertEqual(plan["threadgroups"], [])
        blob = compute.encode("g17p", plan, b"\0" * 64, 0, 0, bytes(32))
        self.assertEqual(decode(blob)["constants"], [(131, 3, 0), (131, 5, 8)])
        for name, mutate, message in [
            ("index", lambda: m[10][0].update({1: 31}), "invalid attribute stride"),
            ("offset", lambda: m[10][0].update({2: 3}), "invalid attribute stride"),
            ("no buffer", lambda: m[10][0].update({1: 4}), "without its stage-in buffer"),
            ("no stage in", lambda: m[4].pop(1), "without its stage-in buffer"),
            ("duplicate", lambda: m[10][0].update({1: 3}), "duplicate driver constant"),
        ]:
            with self.subTest(name):
                saved = [dict(e) for e in m[10]], list(m[4])
                mutate()
                with self.assertRaisesRegex(ValueError, message):
                    inspect(m, ld)
                m[10], m[4][:] = saved

    def test_stage_in_push_window(self):
        """The region takes four push words after the resource words."""
        m, ld = kernel()
        add_pointer(m, compute.STAGE_IN)
        add_pointer(m, compute.TEXTURES)
        ld[9] = (1 << 25) - 1  # two buffers, one bounds word, 25 textures and the region
        self.assertEqual(len(inspect(m, ld)["textures"]), 25)
        ld[9] = (1 << 26) - 1
        with self.assertRaisesRegex(ValueError, "33 resource words exceed the push window"):
            inspect(m, ld)
        # A dynamic stride takes one more.
        ld[9] = (1 << 25) - 1
        add_pointer(m, 3)
        m[9] = 4
        m[2].append({0: 0, 2: 1, 3: 20, 4: 0})
        m[10] = [{0: 131, 1: 3}]
        with self.assertRaisesRegex(ValueError, "34 resource words exceed the push window"):
            inspect(m, ld)

    def test_size_bounds(self):
        m, ld = kernel()
        m.update({14: 16, 41: 16, 38: 8, 42: 8})
        self.assertEqual(inspect(m, ld)["scratch"], 16)

    def test_push_window(self):
        m, ld = kernel()
        add_pointer(m, compute.TEXTURES)
        ld[9] = (1 << 29) - 1  # two buffers, one bounds word and 29 textures
        self.assertEqual(len(inspect(m, ld)["textures"]), 29)
        ld[9] = (1 << 30) - 1
        with self.assertRaisesRegex(ValueError, "33 resource words exceed the push window"):
            inspect(m, ld)

    def test_range_limit(self):
        m, ld = kernel()
        m.update({1: 64, 13: LITERAL})
        m[2] += [{0: 6, 2: 1, 3: 20 + i} for i in range(26)]
        self.assertEqual(len(inspect(m, ld)["ranges"]), 27)  # with the table, 28
        m[2].append({0: 6, 2: 1, 3: 46})
        with self.assertRaisesRegex(ValueError, "too many uniform ranges"):
            inspect(m, ld)

    def test_texture_and_sampler_numbering(self):
        m, ld = kernel()
        add_images(m, ld)
        plan = inspect(m, ld)
        # Dense over read | write, in slot order, across both 64-bit halves.
        self.assertEqual(plan["textures"], [(1, R), (3, W), (5, R | W), (64, W), (66, R)])
        self.assertEqual(plan["samplers"], [1, 3])
        self.assertEqual(plan["words"], [LINEAR, NEAREST, MIXED, 0x807bff0000000000 | IMPLICIT])
        self.assertEqual(plan["pointers"], [(0, 0, 1), (compute.TEXTURES, 8, 0), (compute.IMAGES, 16, 1),
                                            (compute.SAMPLERS, 24, 0)])
        self.assertEqual(plan["buffers"], BASE["buffers"])
        self.assertEqual(plan["flags"], compute.FLAG_WRITES | compute.FLAG_WRITES_IMAGES
                         | compute.FLAG_READS_IMAGES)
        # Read-only textures need no image table. The buffers it reads may still hold addresses
        # it stores through (AddressWriteTests).
        m, ld = kernel()
        m[4][0][3] = 0
        add_pointer(m, compute.TEXTURES)
        ld[9] = 1 << 7 | 1 << 2
        plan = inspect(m, ld)
        self.assertEqual(plan["textures"], [(2, R), (7, R)])
        self.assertEqual(plan["buffers"], [(0, R), (1, R | B)])
        self.assertEqual(plan["flags"], compute.FLAG_WRITES | compute.FLAG_READS_IMAGES)


def chase():
    """modern_residency_*: struct Args { device const uint *src; device uint *dst; };
    kernel void k(constant Args &a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a.dst[i] = a.src[i]*3u+1u; }

    Apple's g16g metadata: no pointer table, the two pointers loaded from buffer 0's bytes into u4..u11
    (range kind 5), literal zeros at u12..u15, a copy-only constant program. Nothing marks the store
    through a.dst, which only main's stdev shows."""
    m = {
        0: 2,                                   # 4 GPRs
        1: 8,                                   # 16 uniform halves
        2: [{0: 5, 1: 0, 2: 4, 3: 2, 4: 0},     # u4..u11 from buffer 0 at byte 0
            {0: 6, 2: 2, 3: 6, 4: 0}],          # u12..u15 literal zeros
        13: bytes(8),
        26: [{0: b"agc.main.constant_program", 2: 1}],
    }
    ld = {2: b"compute", 6: 64, 7: b"k"}
    return m, ld


class MatrixUnitTests(unittest.TestCase):
    """g17s kernels on the matrix unit: fields 44, 56 and 57 are explained or the kernel is refused."""

    def kernel(self, registers, results, live, unit=1):
        m, ld = kernel()
        m.update({0: registers, 44: unit, 56: results, 57: live})
        return m, ld

    def refused(self, m, ld, **kwargs):
        with self.assertRaisesRegex(ValueError, "^unsupported matrix-unit kernel"):
            compute.inspect(flatbuffer({0: m}), flatbuffer({0: ld}), "k", **kwargs)

    def test_measured_kernels(self):
        """The fields are the bytes of what a kernel holds, and add only the matrix flag to its launch."""
        for name, ((registers, results, live), (accumulators, inputs)) in MATRIX_KERNELS.items():
            with self.subTest(name):
                self.assertEqual((results, live), (32 * accumulators, 32 * accumulators + inputs))
                self.assertEqual(inspect(*self.kernel(registers, results, live)),
                                 dict(BASE, gprs=2 * registers, flags=compute.FLAG_WRITES | compute.FLAG_MATRIX))

    def test_runtime_matmul_kernels(self):
        """matmul2d as Apple compiles it for the suite's cases, and two products whose lifetimes overlap by half
        an accumulator."""
        for values in ((100, 128, 256), (72, 64, 160), (69, 128, 192), (100, 144, 256)):
            with self.subTest(values):
                self.assertEqual(inspect(*self.kernel(*values))["flags"], compute.FLAG_WRITES | compute.FLAG_MATRIX)

    def test_unknown_values_refused(self):
        for values in ((18, 32, 64, 0), (18, 32, 64, 2), (18, 32, 64, 0x101),      # not the flag we know
                       (18, 0, 64), (18, 0, 0), (18, 8, 64), (18, 40, 64),         # not whole or half accumulators
                       (18, 32, 0), (18, 32, 16), (18, 32, 36), (18, 32, 65),      # not accumulators and inputs
                       (18, 32, 80), (15, 32, 64), (128, 128, 0x10100)):           # past the kernel's registers
            with self.subTest(values):
                self.refused(*self.kernel(*values))

    def test_partial_fields_refused(self):
        for drop in ({44}, {56}, {57}, {44, 56}, {44, 57}, {56, 57}):
            m, ld = self.kernel(18, 32, 64)
            with self.subTest(sorted(drop)):
                self.refused({i: v for i, v in m.items() if i not in drop}, ld)

    def test_calls_refused(self):
        m, ld = self.kernel(18, 32, 64)
        self.refused(m, ld, context=True)

    def test_other_fields_still_refused(self):
        m, ld = self.kernel(18, 32, 64)
        m[58] = 1
        with self.assertRaisesRegex(ValueError, r"^unsupported compute metadata fields \[58\]$"):
            compute.inspect(flatbuffer({0: m}), flatbuffer({0: ld}), "k")


class AddressWriteTests(unittest.TestCase):
    """A store through an address read from memory must never make a kernel look effect free: the
    runtime records no dispatch of a kernel without FLAG_WRITES, which left dst untouched on g15s,
    g16g and g17p with no fault (mtl4-1 hardware rows, modern_residency_*)."""

    def test_pointers_from_buffer_bytes(self):
        plan = inspect(*chase())
        self.assertEqual(plan["pointers"], [])
        self.assertEqual(plan["ranges"], [(5, 0, 4, 8, 0, b""), (6, 0, 12, 4, 0, bytes(8))])
        self.assertEqual(plan["buffers"], [(0, R | B)])
        self.assertEqual(plan["flags"], compute.FLAG_WRITES)
        blob = compute.encode("g16g", plan, b"\0" * 120, 64, 14, bytes(32))
        self.assertEqual(blob[84], compute.FLAG_WRITES)

    def test_pointers_from_read_only_slot(self):
        """device Args *a [[buffer(0)]]: main loads the pointers through a read-only table entry."""
        m, ld = kernel()
        m[4][0][3] = 0
        plan = inspect(m, ld)
        self.assertEqual(plan["buffers"], [(0, R), (1, R | B)])
        self.assertEqual(plan["flags"], compute.FLAG_WRITES)

    def test_no_buffer_no_write(self):
        """Only a kernel that reads no buffer is known not to write: a texture reader."""
        m = {0: 2, 1: 4, 2: [{0: 3, 2: 2}], 3: 8, 4: [{0: 5, 1: compute.TEXTURES, 2: 0}],
             26: [{0: b"agc.main.constant_program"}]}
        ld = {2: b"compute", 6: 64, 7: b"k", 9: 1 << 2}
        plan = inspect(m, ld)
        self.assertEqual(plan["buffers"], [])
        self.assertEqual(plan["flags"], compute.FLAG_READS_IMAGES)


class CallTests(unittest.TestCase):
    def plan(self, m, ld, calls=CALLS):
        return compute.inspect(flatbuffer({0: m}), flatbuffer({0: ld}), "k", calls)

    def test_call_context(self):
        for optional in (True, False):
            with self.subTest(optional=optional):
                m, ld = kernel()
                add_calls(m, optional)
                plan = self.plan(m, ld)
                self.assertEqual(plan["pointers"], [(compute.CALL_RECORD, 144, 0), (0, 168, 1)])
                self.assertEqual(plan["ranges"], [(6, 0, 96, 2, 0, bytes(4)), (5, 1, 100, 4, 12, b"")])
                self.assertEqual(plan["buffers"], [(0, R | W), (1, R | B)])
                self.assertEqual((plan["table_start"], plan["table_bytes"], plan["uniforms"]), (0, 176, 112))
                self.assertEqual((plan["gprs"], plan["live"]), (24, [72, 73, 100]))
                blob = compute.encode("g15s", plan, b"\0" * 16, 0, 0, bytes(32))
                self.assertEqual(decode(blob)["pointers"], plan["pointers"])
        # The kernel's own registers when it needs more than its callees.
        self.assertEqual(self.plan(m, ld, dict(CALLS, gprs=4))["gprs"], 16)

    def test_refusals(self):
        m, ld = kernel()
        add_calls(m)
        with self.assertRaisesRegex(ValueError, "unsupported uniform load source 62"):
            self.plan(m, ld, None)

        def edit(change):
            m, ld = kernel()
            add_calls(m)
            change(m)
            return m, ld

        def short_table(m):
            m.update({3: 160})
            m[2][0][2] = 40
            m[4][-1][2] = 38

        cases = {
            "missing call context flag": lambda m: m[2].pop(),
            "invalid call context flag": lambda m: m[2][2].update({4: 1}),
            "invalid call context flag ": lambda m: m[2][2].update({2: 2}),
            "unsupported call context layout": lambda m: m[4][0].update({1: 57}),
            "unsupported call context layout ": lambda m: m[4].pop(1),
            "invalid call context word": lambda m: m[4][0].update({3: 1}),
            "invalid call context table": short_table,
        }
        for message, change in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message.strip()):
                self.plan(*edit(change))
        for gprs in (3, 258):
            with self.subTest(gprs=gprs), self.assertRaisesRegex(ValueError, "invalid callee registers"):
                self.plan(m, ld, dict(CALLS, gprs=gprs))


class HeapTests(unittest.TestCase):
    """Texture atomics and buffer textures: the shapes of the g15s kernels of explore.metal."""

    def test_atomics(self):
        # a_two: atomics on 0 and 2, a read of 1 through the heap, an implicit sampler.
        m, ld = kernel()
        add_heap(m, ld, [0, 1, 2])
        add_pointer(m, compute.SAMPLERS)
        ld.update({14: 0b101, 3: [{10: DEFAULT_LOD, 12: 0x2000}]})
        plan = inspect(m, ld)
        self.assertEqual(plan["textures"], [(0, W | A), (1, R), (2, W | A)])
        self.assertEqual(plan["constants"], [(93, 0, 0), (93, 1, 4), (93, 2, 8), (93, 255, 12)])
        self.assertEqual(plan["threadgroups"], [])
        self.assertEqual(plan["pointers"][1:3], [(compute.HEAP_TEXTURES, 8, 0), (compute.HEAP_INFO, 16, 0)])
        self.assertEqual(plan["flags"], compute.FLAG_WRITES | compute.FLAG_WRITES_IMAGES
                         | compute.FLAG_READS_IMAGES)
        blob = compute.encode("g15s", plan, b"\0" * 64, 0, 0, bytes(32))
        lists = decode(blob)
        self.assertEqual(lists["textures"], [(0, 6), (1, 1), (2, 6)])
        self.assertEqual(lists["constants"], plan["constants"])

    def test_index_as_data(self):
        # mtlprobe's ab_write (g17s i32arg request 443, g16g mslc7c request 1522): `ab.tex = t;` stores texture
        # 0's handle into an argument buffer. Two ImageHeapIndex words (slot 0 and Apple's extra word), buffers 0
        # and 1 in the pointer table, no heap, no texture table, no texel access: the index is data (HD).
        m, ld = kernel()
        add_heap(m, ld, [0], ())
        plan = inspect(m, ld)
        self.assertEqual(plan["textures"], [(0, R)])
        self.assertEqual(plan["constants"], [(93, 0, 0), (93, 255, 4)])
        self.assertFalse({p[0] for p in plan["pointers"]} & {compute.TEXTURES, compute.IMAGES, compute.HEAP_TEXTURES,
                                                             compute.HEAP_IMAGES, compute.HEAP_INFO})
        lists = decode(compute.encode("g15s", plan, b"\0" * 64, 0, 0, bytes(32)))
        self.assertEqual(lists["textures"], [(0, 1)])
        self.assertEqual(lists["constants"], plan["constants"])
        # gh_store (argbuf-gpu-handles, g16g mslc7c request 156c): the handle store alone. Buffer 0 is its only
        # binding, with the same two ImageHeapIndex words.
        m, ld = kernel()
        del m[2][1]
        m[26][0][3] = [0, 1]
        add_heap(m, ld, [0], ())
        plan = inspect(m, ld)
        self.assertEqual(plan["buffers"], [(0, R | W)])
        self.assertEqual(plan["textures"], [(0, R)])
        self.assertEqual(plan["constants"], [(93, 0, 0), (93, 255, 4)])
        self.assertEqual(decode(compute.encode("g16g", plan, b"\0" * 64, 0, 0, bytes(32)))["textures"], [(0, 1)])
        # Any texel access, or a heap or texture table, makes it a heap kernel again, which needs its heap.
        for change in (lambda: ld.update({14: 1}), lambda: add_pointer(m, compute.TEXTURES)):
            m, ld = kernel()
            add_heap(m, ld, [0], ())
            change()
            with self.assertRaises(ValueError):
                inspect(m, ld)

    def test_heap_writes(self):
        # c_texbuf: with atomics, PBE writes go through the heap's PBE table too.
        m, ld = kernel()
        add_heap(m, ld, [0, 1, 2, 3], (compute.HEAP_TEXTURES, compute.HEAP_INFO))
        add_pointer(m, compute.HEAP_IMAGES, 1)
        ld[14] = 0b1110
        plan = inspect(m, ld)
        self.assertEqual(plan["textures"], [(0, R), (1, W | A), (2, W | A), (3, W | A)])
        self.assertIn((compute.HEAP_IMAGES, 24, 1), plan["pointers"])
        # A bindless kernel writes through the image heap without a write mask.
        ld[14] = 0
        self.assertTrue(inspect(m, ld)["flags"] & compute.FLAG_WRITES_IMAGES)

    def test_buffer_textures(self):
        # b_two: a read buffer texture at 0 and a written one at 3, beside the dense tables.
        m, ld = kernel()
        add_heap(m, ld, [0, 3], (compute.TEXTURES, compute.IMAGES, compute.HEAP_INFO))
        m[4][2][3] = 1  # the image table is writable
        ld.update({9: 1, 11: 1 << 3, 14: 1 << 3})
        plan = inspect(m, ld)
        self.assertEqual(plan["textures"], [(0, R), (3, W)])
        self.assertEqual(plan["constants"], [(93, 0, 0), (93, 3, 4), (93, 255, 8)])
        self.assertEqual(plan["flags"], compute.FLAG_WRITES | compute.FLAG_WRITES_IMAGES
                         | compute.FLAG_READS_IMAGES)
        # Threadgroup argument offsets share the block.
        m[9] = 20
        m[2][-1][2] = 5
        m[10] += [{0: 43, 1: 0, 2: 3}, {0: 43, 1: 2, 2: 4}]
        plan = inspect(m, ld)
        self.assertEqual(plan["threadgroups"], [0, 2])
        self.assertEqual(plan["constants"][-2:], [(43, 0, 12), (43, 2, 16)])


class SamplerWordTests(unittest.TestCase):
    def words(self, states, words=()):
        data = flatbuffer({0: {2: b"compute", 3: states, 4: Words(words), 7: b"k"}})
        return compute.sampler_words(Table(data).table(0), data)

    def test_constexpr_then_implicit(self):
        states = [{3: 1, 4: 1, 10: DEFAULT_LOD, 12: LINEAR & 0xffffffff}, {12: NEAREST & 0xffffffff},
                  {3: 1, 12: MIXED & 0xffffffff}, {10: DEFAULT_LOD, 12: IMPLICIT}]
        self.assertEqual(self.words(states, [LINEAR, NEAREST, MIXED]),
                         [LINEAR, NEAREST, MIXED, 0x807bff0000000000 | IMPLICIT])
        self.assertEqual(self.words([]), [])

    def test_filter_fields_match_word(self):
        for state, word in [({3: 0, 4: 1, 12: LINEAR & 0xffffffff}, LINEAR),
                            ({12: LINEAR & 0xffffffff}, LINEAR),
                            ({3: 1, 4: 1, 12: NEAREST & 0xffffffff}, NEAREST),
                            ({4: 1, 12: MIXED & 0xffffffff}, MIXED)]:
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, "disagrees with its constexpr"):
                self.words([state], [word])

    def test_refusals(self):
        cases = [
            ([], [NEAREST], "sampler states disagree with constexpr samplers"),
            ([{12: 0x42}], [NEAREST], "disagrees with its constexpr word"),
            ([{3: 1, 10: DEFAULT_LOD, 12: IMPLICIT}], [], r"sampler state fields \[3\]"),
            ([{4: 1, 10: DEFAULT_LOD, 12: IMPLICIT}], [], r"sampler state fields \[4\]"),
            ([{9: 0, 12: NEAREST & 0xffffffff}], [NEAREST], r"sampler state fields \[9\]"),
            ([{10: 0x41200000, 12: IMPLICIT}], [], "unsupported implicit sampler"),
            ([{12: IMPLICIT}], [], "unsupported implicit sampler"),
            ([{10: DEFAULT_LOD, 12: 1 << 24 | IMPLICIT}], [], "unsupported implicit sampler"),
        ]
        for states, words, message in cases:
            with self.subTest(states=states), self.assertRaisesRegex(ValueError, message):
                self.words(states, words)


class RecipeTests(unittest.TestCase):
    def test_encode_round_trip(self):
        m, ld = kernel()
        add_layout(m, ld)
        add_images(m, ld)
        plan = inspect(m, ld)
        code = bytes(range(256)) * 2
        digest = bytes(range(100, 132))
        blob = compute.encode("g16g", plan, code, 64, 8, digest)
        self.assertEqual(calcsize(compute.HEADER), 94)
        self.assertEqual(unpack_from("<4s4s32s", blob), (b"ISC1", b"g16g", digest))
        # The fixed offsets isim_decode_compute reads.
        self.assertEqual(unpack_from("<6I", blob, 40), (len(code), 64, 8, 16, 32, 1024))
        self.assertEqual(unpack_from("<10H", blob, 64), (plan["gprs"], 12, 8, 4, 64, 256, 0, 40, 8, 0))
        self.assertEqual(blob[84], plan["flags"])
        keys = ("buffers", "textures", "samplers", "words", "live", "pointers", "ranges", "constants",
                "threadgroups")
        self.assertEqual(list(blob[85:94]), [len(plan[k]) for k in keys])
        self.assertEqual(decode(blob), {k: plan[k] for k in keys})
        dropped = compute.encode("g16g", plan, code, 0, 0, digest)
        self.assertEqual(unpack_from("<6I", dropped, 40), (len(code), 0, 0, 16, 0, 1024))
        self.assertEqual(unpack_from("<5H", dropped, 64), (plan["gprs"], 12, 0, 0, 64))
        self.assertEqual(compute.encode("g15s", BASE, code, 0, 0, digest)[94:],
                         pack("<4B", 0, R | W, 1, R | B) + pack("<3H", 0, 1, 32) + pack("<BHB", 0, 0, 1)
                         + pack("<BBHHI", 5, 1, 32, 4, 12))
        for chip, key in (("g99x", digest), ("g15s", digest[:31])):
            with self.subTest(chip=chip), self.assertRaises(ValueError):
                compute.encode(chip, plan, code, 64, 8, key)

    def test_image(self):
        main = bytes(range(16))
        info = dict(main_offset_bytes=64, live=[], pre_gprs=0)
        empty = END + NOP * 30
        self.assertEqual(compute.image("g15s", empty + main, info, main, empty), (main, 0, 0))
        with self.assertRaisesRegex(ValueError, "empty constant program with live inputs"):
            compute.image("g15s", empty + main, dict(info, live=[0]), main, empty)
        # hk links only the bytes from main on: helpers Apple calls come from the relocated
        # body, main first, and the empty program goes.
        helper = b"\x8f\x02\x54\x00" + NOP * 30
        moved = main + NOP * 24 + helper
        self.assertEqual(compute.image("g15s", empty + helper + main, dict(info, main_offset_bytes=128),
                                       main, empty, moved), (moved, 0, 0))
        self.assertEqual(compute.image("g15s", empty + main + helper, info, main, empty, main + helper),
                         (main + helper, 0, 0))
        for body in (None, helper + main, main, moved + NOP):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, "without a relocated body"):
                compute.image("g15s", empty + helper + main, dict(info, main_offset_bytes=128),
                              main, empty, body)
        program = b"\x11\x22\x33\x44" + END + NOP * 28
        info.update(live=[0], pre_gprs=8)
        self.assertEqual(compute.image("g15s", program + main, info, main, program), (program + main, 64, 8))
        self.assertEqual(compute.image("g15s", program + helper + main, dict(info, main_offset_bytes=128),
                                       main, program, moved), (program + moved, 64, 8))
        for text, change, prefix, message in [
                (program + main, dict(pre_gprs=0), program, "constant program without registers"),
                (b"\x11\x22" * 2 + NOP * 30 + main, {}, b"\x11\x22" * 2 + NOP * 30, "unterminated constant program"),
                (program + main[::-1], {}, program, "inconsistent compute image"),
                (program + main, dict(main_offset_bytes=96), program, "inconsistent compute image"),
                (program + main, {}, program[::-1], "inconsistent compute image"),
                (program + main, {}, program + main[:2], "inconsistent compute image")]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                compute.image("g15s", text, dict(info, **change), main, prefix)

    def test_script(self):
        plain = {"compute_function": "k"}
        self.assertEqual(compute.script(plain), {"pipelines": {"compute_pipelines": [plain]}})
        self.assertEqual(compute.linked_name(plain), "k")
        constants = compute.specialization('{"constants": [{"index": 0, "type": 53, "value": "01"}]}')
        pipeline = dict(plain, max_total_threads=64, constants=constants)
        self.assertEqual(compute.script(pipeline), {
            "pipelines": {"compute_pipelines": [{"compute_function": "alias:S#k__isim_specialized",
                                                 "max_total_threads_per_threadgroup": 64}]},
            "libraries": {"specialized_functions": [{"label": "S", "function": "k",
                                                     "specialized_name": "k__isim_specialized",
                                                     "constant_values": constants}]}})
        self.assertEqual(compute.linked_name(pipeline), "k__isim_specialized")

    def test_reply(self):
        m, ld = kernel()
        program = b"\x11\x22\x33\x44" + END + NOP * 28
        main = bytes(range(16))
        text = program + main
        request = bytes(range(32))

        def blake3(data):
            return sha256(b"blake3" + data).hexdigest()

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "1").mkdir()
            prefix = root / "1" / "g15s.compute"
            files = {"text": text, "agx": main, "pre": program, "GPU_METADATA": flatbuffer({0: m}),
                     "GPU_LD_MD": flatbuffer({0: ld})}
            for key, data in files.items():
                Path(f"{prefix}.{key}").write_bytes(data)
            stage = {"linked": "k", "text_sha256": sha256(text).hexdigest(), "sha256": sha256(main).hexdigest()}
            row = {"id": "1", "stages": {"compute": stage}}
            report = root / "report.json"
            report.write_text(json.dumps({"chip": "g15s", "pipelines": [row]}))
            with patch.object(recipes, "blake3", blake3):
                data = compute.reply("g15s", root, "1", request)
                self.assertEqual(data[:36], b"AGX1" + request)
                size, = unpack_from("<I", data, 36)
                blob = data[40:40 + size]
                self.assertEqual(blob, compute.encode("g15s", BASE, text, 64, 8, bytes.fromhex(blake3(text))))
                self.assertEqual(data[40 + size:], pack("<I", len(text)) + text)
                for args, message in [(("g16g", root, "1", request), "chip mismatch"),
                                      (("g15s", root, "1", request[:31]), "invalid request digest")]:
                    with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                        compute.reply(*args)
                Path(f"{prefix}.text").write_bytes(text + NOP)
                with self.assertRaisesRegex(ValueError, "compiled kernel changed"):
                    compute.reply("g15s", root, "1", request)
                report.write_text(json.dumps({"chip": "g15s", "pipelines": [dict(row, error="refused")]}))
                with self.assertRaisesRegex(ValueError, "refused"):
                    compute.reply("g15s", root, "1", request)

    def test_reply_threads(self):
        # The recipe's max_threads (header byte 74) for a 1024-thread kernel of 200 half registers:
        # 1024 only for a driver whose accept record names T1.
        m, ld = kernel()
        m[0] = 100
        ld[31] = 1024
        program = b"\x11\x22\x33\x44" + END + NOP * 28
        main = bytes(range(16))
        text = program + main
        request = bytes(range(32))

        def blake3(data):
            return sha256(b"blake3" + data).hexdigest()

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "1").mkdir()
            prefix = root / "1" / "g17s.compute"
            files = {"text": text, "agx": main, "pre": program, "GPU_METADATA": flatbuffer({0: m}),
                     "GPU_LD_MD": flatbuffer({0: ld})}
            for key, data in files.items():
                Path(f"{prefix}.{key}").write_bytes(data)
            stage = {"linked": "k", "text_sha256": sha256(text).hexdigest(), "sha256": sha256(main).hexdigest()}
            (root / "report.json").write_text(json.dumps(
                {"chip": "g17s", "pipelines": [{"id": "1", "stages": {"compute": stage}}]}))
            with patch.object(recipes, "blake3", blake3):
                for accept, want in ((None, 512), (accept_record(OCCUPANCY_DRIVER), 512),
                                     (accept_record(THREADS_DRIVER), 1024)):
                    with self.subTest(accept=accept):
                        data = compute.reply("g17s", root, "1", request, None, accept)
                        self.assertEqual(unpack_from("<2H", data, 40 + 64), (200, 0))
                        self.assertEqual(unpack_from("<H", data, 40 + 74)[0], want)

    def test_contract(self):
        # Every token a recipe can need is in the contract, once, with what a driver without it gets.
        tokens = [token for token, _, _ in compute.CONTRACT]
        self.assertEqual(len(tokens), len(set(tokens)))
        self.assertEqual(set(tokens), {"ISC1", "CF", "CP", "T1", "RI92"} | {form for form, _, _ in compute.ACCEPT_FORMS})
        self.assertEqual({without for _, _, without in compute.CONTRACT}, {"refused", "occupancy bound", "trial"})
        self.assertEqual([t for t, _, w in compute.CONTRACT if w == "occupancy bound"], [compute.THREADS_ANY_REGISTERS])
        self.assertEqual([t for t, _, w in compute.CONTRACT if w == "trial"], [*compute.RT_TRIALS,
                                                                                    compute.LINKED_PROGRAM])

    def test_check_accepted(self):
        from dynamic import accepted
        plain = dict(pointers=[(0, 0, 0)], ranges=[], constants=[], flags=compute.FLAG_WRITES)
        needs = (
            (dict(plain, pointers=[(compute.HEAP_TEXTURES, 0, 0)]), "CH"),
            (dict(plain, ranges=[(5, compute.HEAP_INFO, 0, 1, 0, 0)]), "CH"),
            (dict(plain, constants=[(compute.IMAGE_HEAP_INDEX, 1, 0)]), "CH"),
            (dict(plain, flags=compute.FLAG_STAGE_IN), "CS"),
            (dict(plain, constants=[(compute.ATTRIBUTE_STRIDE, 2, 0)]), "CA"),
            (dict(plain, pointers=[(compute.CALL_RECORD, 144, 0)]), "CR"),
            (dict(plain, flags=compute.FLAG_WRITES | compute.FLAG_RAY_TRACING), "RT"),
            (dict(plain, pointers=[(compute.HEAP_SAMPLERS, 0, 0)]), "CB"),
            (dict(plain, flags=compute.FLAG_WRITES | compute.FLAG_IMAGEBLOCK), "CI"),
            # A blur kernel of Maps: 17 ranges and the pointer table.
            (dict(plain, ranges=[(6, 0, 2 * i, 2, 4 * i, bytes(4)) for i in range(17)], table_bytes=8), "CU"),
            # Past the 1024 literal bytes of a driver's fixed storage (MTLSim's "astc" blit kernel).
            (dict(plain, ranges=[(6, 0, 0, 600, 0, bytes(1200))]), "LS"),
        )
        # A kernel storing a texture's handle: an ImageHeapIndex word, no heap, no texture table.
        handle = dict(plain, constants=[(compute.IMAGE_HEAP_INDEX, 0, 0), (compute.IMAGE_HEAP_INDEX, 255, 4)])
        # Bindless use of the heaps needs CB on top of CH. A recipe cannot tell a heap read
        # through a resource ID from one through an ImageHeapIndex word, so every heap does.
        bindless = (
            dict(plain, pointers=[(compute.HEAP_TEXTURES, 0, 0)]),
            dict(plain, pointers=[(compute.HEAP_IMAGES, 0, 1)]),
            dict(plain, ranges=[(5, compute.HEAP_INFO, 0, 1, 0, 0)]),
            dict(plain, pointers=[(compute.HEAP_TEXTURES, 0, 0), (compute.HEAP_INFO, 8, 0)],
                 constants=[(compute.IMAGE_HEAP_INDEX, 1, 0), (compute.IMAGE_HEAP_INDEX, 255, 4)]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            record = Path(tmp) / "1.accept"
            # No record: a driver that takes ISR1 alone.
            with self.assertRaisesRegex(ValueError, "driver accepts ISR1, worker emits ISC1"):
                compute.check_accepted(plain, accepted(record))
            record.write_bytes(b"ISR1 ISR2 01 10 L2 FZ")
            with self.assertRaisesRegex(ValueError, "driver accepts FZ ISR1 ISR2 L2, worker emits ISC1"):
                compute.check_accepted(plain, accepted(record))
            record.write_bytes(b"ISR1 ISR2 01 10 ISC1")
            compute.check_accepted(plain, accepted(record))
            compute.check_accepted(dict(plain, ranges=[(6, 0, 2 * i, 2, 4 * i, bytes(4)) for i in range(15)],
                                        table_bytes=8), accepted(record))
            for plan, form in needs:
                with self.assertRaisesRegex(ValueError, rf"^driver lacks .* \({form}\)$"):
                    compute.check_accepted(plan, accepted(record))
            record.write_bytes(b"ISR1 ISR2 01 10 11 12 20 31 L2 FZ ISC1 CH CS CA CR RT")
            for plan in bindless:
                with self.assertRaisesRegex(ValueError, r"^driver lacks .* \(CB\)$"):
                    compute.check_accepted(plan, accepted(record))
            record.write_bytes(b"ISR1 ISR2 01 10 11 12 20 31 L2 FZ ISC1 CH CB CS CA CR RT CI CU LS")
            with self.assertRaisesRegex(ValueError, r"^driver lacks image heap indices as data \(HD\)$"):
                compute.check_accepted(handle, accepted(record))
            for plan in bindless:
                compute.check_accepted(plan, accepted(record))
            record.write_bytes(b"ISR1 ISR2 01 10 11 12 20 31 L2 FZ ISC1 CH CB CS CA CR RT CI CU LS HD")
            compute.check_accepted(handle, accepted(record))
            for plan, _ in needs:
                compute.check_accepted(plan, accepted(record))
            # An imageblock beside threadgroup memory, static or an argument, needs CT on top of CI.
            beside = (dict(plain, flags=compute.FLAG_WRITES | compute.FLAG_IMAGEBLOCK, shared=64, threadgroups=[]),
                      dict(plain, flags=compute.FLAG_WRITES | compute.FLAG_IMAGEBLOCK, shared=0, threadgroups=[0]))
            for plan in beside:
                with self.assertRaisesRegex(ValueError, r"^driver lacks .* \(CT\)$"):
                    compute.check_accepted(plan, accepted(record))
            compute.check_accepted(dict(plain, shared=64, threadgroups=[0]), accepted(record))
            record.write_bytes(b"ISR1 ISR2 01 10 11 12 20 31 L2 FZ ISC1 CH CB CS CA CR RT CI CU CT")
            for plan in beside:
                compute.check_accepted(plan, accepted(record))
            for plan in bindless:
                compute.check_accepted(plan, accepted(record))

    def test_reply_body(self):
        m, ld = kernel()
        program = b"\x11\x22\x33\x44" + END + NOP * 28
        main = bytes(range(16))
        helper = b"\x8f\x02\x54\x00" + NOP * 30
        text = program + helper + main
        body = main + NOP * 24 + helper
        request = bytes(range(32))

        def blake3(data):
            return sha256(b"blake3" + data).hexdigest()

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "1").mkdir()
            prefix = root / "1" / "g15s.compute"
            ld[6] = 128
            files = {"text": text, "agx": main, "pre": program, "body": body,
                     "GPU_METADATA": flatbuffer({0: m}), "GPU_LD_MD": flatbuffer({0: ld})}
            for key, data in files.items():
                Path(f"{prefix}.{key}").write_bytes(data)
            stage = {"linked": "k", "text_sha256": sha256(text).hexdigest(), "sha256": sha256(main).hexdigest(),
                     "body_sha256": sha256(body).hexdigest()}
            (root / "report.json").write_text(json.dumps({"chip": "g15s", "pipelines": [{"id": "1", "stages": {"compute": stage}}]}))
            with patch.object(recipes, "blake3", blake3), patch.object(compute, "contained") as contained:
                data = compute.reply("g15s", root, "1", request, "mesa")
                contained.assert_called_once_with("g15s", program, "mesa")
                size, = unpack_from("<I", data, 36)
                code = program + body
                self.assertEqual(data[40 + size:], pack("<I", len(code)) + code)
                self.assertEqual(unpack_from("<6I", data, 40 + 40)[:3], (len(code), 64, 8))
                Path(f"{prefix}.body").write_bytes(body + NOP)
                with self.assertRaisesRegex(ValueError, "compiled kernel changed"):
                    compute.reply("g15s", root, "1", request, "mesa")
        with self.assertRaisesRegex(ValueError, "need the instruction tables"):
            compute.contained("g15s", program, None)


class SpecializationTests(unittest.TestCase):
    def values(self, *constants):
        return compute.specialization(json.dumps({"constants": list(constants)}))

    def test_index_and_name(self):
        self.assertEqual(self.values({"index": 7, "type": 33, "value": "2a000000"},
                                     {"name": "scale", "type": 3, "value": pack("<f", 1.5).hex()}), [
            {"id_type": "FunctionConstantIndex", "id": {"data": 7}, "value_type": "ConstantUInt",
             "value": {"data": 42}},
            {"id_type": "FunctionConstantName", "id": "scale", "value_type": "ConstantFloat",
             "value": {"data": 1.5}},
        ])
        self.assertEqual(self.values(), [])
        for ident in ({"index": 0}, {"index": 65535}, {"name": "_"}, {"name": "a" * 255}):
            with self.subTest(ident=ident):
                self.assertEqual(len(self.values(dict(ident, type=53, value="00"))), 1)

    def test_value_types(self):
        for kind, raw, name, value in [
                (30, pack("<2i", -1, 2), "ConstantInt2", [-1, 2]),
                (5, pack("<3f", 1, 2, 3), "ConstantFloat3", [1.0, 2.0, 3.0]),
                (5, pack("<4f", 1, 2, 3, 0), "ConstantFloat3", [1.0, 2.0, 3.0]),
                (6, pack("<4f", 1, 2, 3, 4), "ConstantFloat4", [1.0, 2.0, 3.0, 4.0]),
                (16, pack("<e", 0.5), "ConstantHalf", 0.5),
                (18, pack("<4e", 1, 2, 3, 0), "ConstantHalf3", [1.0, 2.0, 3.0]),
                (53, b"\x01", "ConstantBool", True),
                (54, b"\x01\x00", "ConstantBool2", [True, False]),
                (55, b"\x00\x01\x00\x00", "ConstantBool3", [False, True, False]),
                (45, b"\xff", "ConstantChar", -1),
                (51, b"\x01\x02\x03", "ConstantUChar3", [1, 2, 3]),
                (37, pack("<h", -3), "ConstantShort", -3),
                (81, pack("<q", -5), "ConstantLong", -5),
                (88, pack("<4Q", 1, 2, 3, 1 << 63), "ConstantULong4", [1, 2, 3, 1 << 63])]:
            with self.subTest(name=name, size=len(raw)):
                result, = self.values({"index": 1, "type": kind, "value": raw.hex()})
                self.assertEqual((result["value_type"], result["value"]), (name, {"data": value}))

    def test_refusals(self):
        for state in ("[]", "{}", '{"constants": {}}', '{"constants": [], "names": []}', "not json"):
            with self.subTest(state=state), self.assertRaises(ValueError):
                compute.specialization(state)
        good = {"index": 0, "type": 29, "value": "01000000"}
        inf, nan = float("inf"), float("nan")
        bad = [
            1, {"type": 29, "value": "01000000"}, dict(good, name="n"), dict(good, extra=1),
            dict(good, type=2), dict(good, type=89), dict(good, type="29"), dict(good, type=[29]),
            dict(good, type=29.0), dict(good, value=1), dict(good, value="zz"), dict(good, value="01"),
            dict(good, value="0100000002000000"), dict(good, type=4, value=pack("<3f", 1, 2, 3).hex()),
            dict(good, index=-1), dict(good, index=65536), dict(good, index="0"), dict(good, index=0.0),
            dict(good, index=True), dict(good, index=None),
            *[{"name": name, "type": 29, "value": "01000000"} for name in ("", "1x", "a-b", "a" * 256, 5)],
            *[dict(good, type=3, value=pack("<f", x).hex()) for x in (inf, -inf, nan)],
            dict(good, type=4, value=pack("<2f", 1, inf).hex()),
            *[dict(good, type=16, value=raw) for raw in ("007c", "00fc", "007e")],
        ]
        for constant in bad:
            with self.subTest(constant=constant), self.assertRaises(ValueError):
                self.values(constant)


def stage_state(layouts, attributes, index_type=1, index_buffer=4, constants=()):
    return json.dumps({"constants": list(constants), "stage_input": {
        "index_type": index_type, "index_buffer_index": index_buffer,
        "layouts": layouts, "attributes": attributes}})




class StageInputTests(unittest.TestCase):
    LAYOUTS = [{"index": 1, "stride": 24, "step_function": 5, "step_rate": 1},
               {"index": 3, "stride": 20, "step_function": 8, "step_rate": 2}]
    ATTRIBUTES = [{"index": 0, "format": 31, "offset": 0, "buffer_index": 1},
                  {"index": 2, "format": 9, "offset": 4, "buffer_index": 3},
                  {"index": 3, "format": 27, "offset": 16, "buffer_index": 1}]

    def test_apple_script(self):
        """Raw Metal values become Apple's names, both lists by position with Metal's defaults."""
        self.assertIsNone(compute.stage_input('{"constants": []}'))
        self.assertEqual(compute.stage_input(stage_state(self.LAYOUTS, self.ATTRIBUTES)), {
            "index_type": "UInt32", "index_buffer_index": 4,
            "layouts": [{"stride": 0, "step_rate": 1, "step_function": "PerVertex"},
                        {"stride": 24, "step_rate": 1, "step_function": "ThreadPositionInGridX"},
                        {"stride": 0, "step_rate": 1, "step_function": "PerVertex"},
                        {"stride": 20, "step_rate": 2, "step_function": "ThreadPositionInGridYIndexed"}],
            "attributes": [{"format": "Float4", "offset": 0, "buffer_index": 1},
                           {"format": "Invalid", "offset": 0, "buffer_index": 0},
                           {"format": "UChar4Normalized", "offset": 4, "buffer_index": 3},
                           {"format": "Half4", "offset": 16, "buffer_index": 1}]})
        one = compute.stage_input(stage_state(
            [{"index": 0, "stride": 16, "step_function": 0, "step_rate": 0}],
            [{"index": 0, "format": 30, "offset": 0, "buffer_index": 0}], index_type=0, index_buffer=0))
        self.assertEqual(one["index_type"], "UInt16")
        self.assertEqual(one["layouts"], [{"stride": 16, "step_rate": 0, "step_function": "Constant"}])
        self.assertEqual(one["attributes"], [{"format": "Float3", "offset": 0, "buffer_index": 0}])
        # MTLBufferLayoutStrideDynamic (null) is Apple's u64 maximum.
        dynamic = compute.stage_input(stage_state(
            [dict(self.LAYOUTS[0], stride=None)], self.ATTRIBUTES[:1]))
        self.assertEqual(dynamic["layouts"][1], {"stride": (1 << 64) - 1, "step_rate": 1,
                                                 "step_function": "ThreadPositionInGridX"})
        # Constants still read the same state.
        self.assertEqual(compute.specialization(stage_state(self.LAYOUTS, self.ATTRIBUTES)), [])

    def test_script(self):
        descriptor = compute.stage_input(stage_state(self.LAYOUTS, self.ATTRIBUTES))
        pipeline = {"compute_function": "k", "stage_input": descriptor}
        self.assertEqual(compute.script(pipeline), {"pipelines": {"compute_pipelines": [
            {"compute_function": "k", "stage_input_descriptor": descriptor}]}})

    def test_refusals(self):
        layout, attribute = self.LAYOUTS[0], self.ATTRIBUTES[0]
        cases = [
            ([dict(layout, step_function=1)], [attribute], "step function PerVertex"),
            ([dict(layout, step_function=2)], [attribute], "step function PerInstance"),
            ([dict(layout, step_function=3)], [attribute], "step function PerPatch"),
            ([dict(layout, step_function=4)], [attribute], "step function PerPatchControlPoint"),
            ([dict(layout, step_function=9)], [attribute], "unknown stage input enumeration"),
            ([dict(layout, step_function="5")], [attribute], "unknown stage input enumeration"),
            ([layout], [dict(attribute, format=0)], "invalid stage input attribute"),
            ([layout], [dict(attribute, format=200)], "unknown stage input enumeration"),
            ([layout], [attribute, attribute], "invalid stage input attribute"),
            ([layout, layout], [attribute], "duplicate stage input layout"),
            ([layout], [dict(attribute, buffer_index=2)], "layouts disagree with attributes"),
            ([layout, self.LAYOUTS[1]], [attribute], "layouts disagree with attributes"),
            ([dict(layout, index=31)], [attribute], "invalid stage input value"),
            ([dict(layout, stride=-1)], [attribute], "invalid stage input value"),
            ([dict(layout, stride=True)], [attribute], "invalid stage input value"),
            ([dict(layout, extra=1)], [attribute], "invalid stage input layout"),
            ([layout], [dict(attribute, index=31)], "invalid stage input value"),
            ([layout], [{"index": 0}], "invalid stage input attribute"),
            ([], [], "invalid stage input"),
        ]
        for layouts, attributes, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                compute.stage_input(stage_state(layouts, attributes))
        for index_type, index_buffer in ((2, 4), (1, 31), (None, 4)):
            with self.subTest(index_type=index_type), self.assertRaises(ValueError):
                compute.stage_input(stage_state([layout], [attribute], index_type, index_buffer))
        for state in ('{"constants": [], "stage_input": null}', '{"constants": [], "stage_input": []}',
                      '{"stage_input": {}}', '{"constants": [], "stage_input": {}, "x": 1}'):
            with self.subTest(state=state), self.assertRaises(ValueError):
                compute.stage_input(state)


class DescriptorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "7b.txt"

    def describe(self, *lines, state=None):
        self.path.write_text("".join(line + "\n" for line in lines))
        record = self.path.with_suffix(".state")
        if state is None:
            record.unlink(missing_ok=True)
        else:
            record.write_text(state)
        return batch.descriptor(self.path)

    def test_threadgroup_limit(self):
        self.assertEqual(self.describe(HEADER, "compute: k"), ("compute", {"compute_function": "k"}))
        self.assertEqual(self.describe(HEADER + f" constants {batch.EMPTY_CONSTANTS}", "compute: k"),
                         ("compute", {"compute_function": "k"}))
        header = "compute 1024 multiple true stage_input None"
        self.assertEqual(self.describe(header, "compute: k"),
                         ("compute", {"compute_function": "k", "max_total_threads": 1024}))
        with self.assertRaisesRegex(ValueError, "invalid maximum threadgroup size"):
            self.describe("compute 1025 multiple true stage_input None", "compute: k")
        for header in ("compute 10000 multiple true stage_input None", "compute -1 multiple true stage_input None",
                       "compute 0 multiple maybe stage_input None"):
            with self.subTest(header=header), self.assertRaisesRegex(ValueError, "unsupported compute descriptor"):
                self.describe(header, "compute: k")

    def test_state_record(self):
        state = json.dumps({"constants": [{"name": "taps", "type": 33, "value": "05000000"}]})
        for header in (HEADER, f"{HEADER} {CONSTANTS}"):
            with self.subTest(header=header):
                self.assertEqual(self.describe(header, "compute: k", state=state), ("compute", {
                    "compute_function": "k", "constants": compute.specialization(state)}))
                self.assertEqual(self.describe(header, "compute: k", state='{"constants": []}'),
                                 ("compute", {"compute_function": "k"}))
        for state in ("", "{}", '{"constants": [{"index": 0, "type": 33, "value": "05"}]}'):
            with self.subTest(state=state), self.assertRaises(ValueError):
                self.describe(HEADER, "compute: k", state=state)

    def test_stage_input(self):
        state = stage_state(StageInputTests.LAYOUTS, StageInputTests.ATTRIBUTES)
        header = "compute 0 multiple false stage_input Some"
        for line in (header, f"{header} {CONSTANTS}"):
            with self.subTest(header=line):
                self.assertEqual(self.describe(line, "compute: k", state=state), ("compute", {
                    "compute_function": "k", "stage_input": compute.stage_input(state)}))
        # The header and the state agree on the descriptor.
        for line, record in ((header, '{"constants": []}'), (header, None), (HEADER, state)):
            with self.subTest(header=line, state=record), \
                    self.assertRaisesRegex(ValueError, "unsupported compute descriptor"):
                self.describe(line, "compute: k", state=record)

    def test_refusals(self):
        stage_input = "compute 0 multiple false stage_input Some(StageInputOutputDescriptor { layouts: {} })"
        for lines, message in [
                ((stage_input, "compute: k"), "unsupported compute descriptor"),
                ((f"{HEADER} {CONSTANTS}", "compute: k"), "unsupported function constants"),
                ((f"{HEADER} constants ", "compute: k"), "unsupported function constants"),
                ((HEADER,), "unsupported compute descriptor"),
                ((HEADER, "vertex: k"), "unsupported compute descriptor"),
                ((HEADER, "compute: "), "unsupported compute descriptor"),
                ((HEADER, "compute: k", "compute: j"), "unsupported compute descriptor")]:
            with self.subTest(lines=lines), self.assertRaisesRegex(ValueError, message):
                self.describe(*lines)


MODULE = b"\xde\xc0\x17\x0b"


def mtlb(functions):
    """An MTLB library of (name, MTLFunctionType, AIR module) entries."""
    entries, code = b"", b""
    for name, kind, module in functions:
        tags = b"NAME" + pack("<H", len(name) + 1) + name.encode() + b"\0"
        tags += b"TYPE" + pack("<H", 1) + bytes([kind])
        tags += b"MDSZ" + pack("<H", 8) + pack("<Q", len(module))
        tags += b"OFFT" + pack("<H", 24) + pack("<QQQ", 0, 0, len(code)) + b"ENDT"
        entries += pack("<I", 4 + len(tags)) + tags
        code += module
    library = bytearray(88) + pack("<I", len(functions)) + entries
    at = len(library)
    library += code
    library[:4] = b"MTLB"
    pack_into("<QQQ", library, 16, len(library), 88, len(entries))
    pack_into("<QQ", library, 72, at, len(code))
    return bytes(library)


class FunctionAirTests(unittest.TestCase):
    def test_finds_any_function(self):
        a, b = MODULE + b"first", MODULE + b"second kernel"
        library = mtlb([("v", 0, MODULE + b"vertex"), ("a", 2, a), ("b", 2, b)])
        self.assertEqual(batch.function_air(library, "compute", "a"), a)
        self.assertEqual(batch.function_air(library, "compute", "b"), b)
        self.assertEqual(batch.function_air(library, "vertex", "v"), MODULE + b"vertex")

    def test_refusals(self):
        good = mtlb([("k", 2, MODULE + b"code")])
        cases = [
            (mtlb([("k", 0, MODULE)]), "no compute function k"),
            (mtlb([("j", 2, MODULE)]), "no compute function k"),
            (mtlb([("k", 2, MODULE), ("k", 2, MODULE)]), "duplicate compute function k"),
            (mtlb([("k", 2, b"\0" * 8)]), "invalid compute module for k"),
            (good + b"\0", "invalid compute library"),
            (b"MTLX" + good[4:], "invalid compute library"),
        ]
        broken = bytearray(good)
        pack_into("<Q", broken, 32, len(good))
        cases.append((bytes(broken), "invalid compute library"))
        unterminated = bytearray(good)
        end = good.index(b"ENDT")
        unterminated[end:end + 4] = b"XXXX"
        cases.append((bytes(unterminated), "invalid compute library"))
        for library, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                batch.function_air(library, "compute", "k")


class CompileOneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.path = root / "7b.txt"
        self.path.write_text(f"compute 256 multiple false stage_input None {CONSTANTS}\ncompute: k\n")
        self.path.with_suffix(".state").write_text('{"constants": [{"index": 0, "type": 33, "value": "01000000"}]}')
        self.module = MODULE + b"kernel k"
        self.library = mtlb([("other", 2, MODULE + b"kernel other"), ("k", 2, self.module)])
        self.out = root / "out"
        self.out.mkdir()

    def compile(self, **patches):
        # A kernel without dynamic library calls (dylib.imports finds none).
        patches.setdefault("link_calls", Mock(return_value=None))
        # Nor runtime calls (runtimelib.calls finds none).
        patches.setdefault("runtime_calls", Mock(return_value=[]))
        patches.setdefault("sampler_sites", Mock(return_value=[]))
        with patch.multiple(batch, **patches):
            row = {}
            return batch.compile_one(self.path, "g15s", self.out, row), row

    def test_application_library(self):
        self.path.with_name("7b-compute.metallib").write_bytes(self.library)
        m, ld = kernel()
        ld[7] = b"k__isim_specialized"
        m[38] = 24
        metadata = {"GPU_METADATA": flatbuffer({0: m}), "GPU_LD_MD": flatbuffer({0: ld}),
                    "GPU_ARCH_LD_MD": b"arch"}
        program, main = END + NOP * 30, bytes(range(16))

        def tool(directory, name, *args):
            # A specialized kernel compiles from a library of its own module.
            self.assertEqual(directory, self.out)
            if name == "metallib":
                self.assertEqual(args, ("compute.air", "-o", "pipeline.metallib"))
                self.assertEqual((directory / "compute.air").read_bytes(), self.module)
                (directory / "pipeline.metallib").write_bytes(b"one function")
                return
            self.assertEqual(name, "applegpu-nt")
            self.assertEqual((directory / "pipeline.metallib").read_bytes(), b"one function")
            (directory / "pipeline.gpubin").write_bytes(b"gpubin")

        def extract(data, chip, stage="compute", key=None, *, standalone=False, constant_program=False):
            self.assertEqual((data, chip, stage), (b"gpubin", "g15s", "compute"))
            if standalone:
                raise ValueError("compute requires an unsupported constant program")
            return metadata[key] if key else program if constant_program else main

        pair, row = self.compile(tool=tool, extract=extract,
                                 section=Mock(side_effect=[(b"obj",), (program + main,)]))
        self.assertIsNone(pair)
        script = json.loads((self.out / "pipeline.mtlp-json").read_text())
        constant = {"id_type": "FunctionConstantIndex", "id": {"data": 0}, "value_type": "ConstantUInt",
                    "value": {"data": 1}}
        self.assertEqual(script["pipelines"]["compute_pipelines"],
                         [{"compute_function": "alias:S#k__isim_specialized",
                           "max_total_threads_per_threadgroup": 256}])
        self.assertEqual(script["libraries"]["specialized_functions"][0]["constant_values"], [constant])
        stage = row["stages"]["compute"]
        self.assertEqual((row["linked"], row["compiled"], row["standalone"]), (True, True, False))
        self.assertEqual(stage["function"], "k")
        self.assertEqual(stage["linked"], "k__isim_specialized")
        self.assertEqual(stage["library_sha256"], sha256(self.library).hexdigest())
        self.assertEqual(stage["bindings"], {"main_offset_bytes": 64})
        self.assertEqual(stage["compute"], compute.summary(dict(BASE, staging=12)))
        self.assertEqual(stage["layout"], {"staging_bytes": 24})
        self.assertEqual((stage["text_bytes"], stage["auxiliary_bytes"]), (80, 0))
        self.assertIn("blocked", stage)

    def test_whole_library_without_constants(self):
        self.path.with_suffix(".state").write_text('{"constants": []}')
        self.path.with_name("7b-compute.metallib").write_bytes(self.library)
        m, ld = kernel()
        ld[7] = b"k"
        metadata = {"GPU_METADATA": flatbuffer({0: m}), "GPU_LD_MD": flatbuffer({0: ld}),
                    "GPU_ARCH_LD_MD": b"arch"}
        program, main = END + NOP * 30, bytes(range(16))
        names = []

        def tool(directory, name, *args):
            names.append(name)
            self.assertEqual((directory / "pipeline.metallib").read_bytes(), self.library)
            (directory / "pipeline.gpubin").write_bytes(b"gpubin")

        def extract(data, chip, stage="compute", key=None, *, standalone=False, constant_program=False):
            if standalone:
                raise ValueError("compute requires an unsupported constant program")
            return metadata[key] if key else program if constant_program else main

        _, row = self.compile(tool=tool, extract=extract,
                              section=Mock(side_effect=[(b"obj",), (program + main,)]))
        self.assertEqual(names, ["applegpu-nt"])
        self.assertEqual(row["stages"]["compute"]["linked"], "k")
        script = json.loads((self.out / "pipeline.mtlp-json").read_text())
        self.assertNotIn("libraries", script)

    def test_invalid_library(self):
        short = bytearray(self.library[:80])
        pack_into("<Q", short, 16, len(short))
        for library in (b"MTLX" + self.library[4:], self.library + b"\0", short):
            with self.subTest(size=len(library)):
                self.path.with_name("7b-compute.metallib").write_bytes(library)
                tool = Mock()
                with self.assertRaisesRegex(ValueError, "invalid compute library"):
                    self.compile(tool=tool)
                tool.assert_not_called()


class WorkerComputeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.capture = Path(temp.name) / "capture"
        self.capture.mkdir()
        self.root = self.capture.parent / "compiled"
        (self.capture / "1.txt").write_text(HEADER + "\ncompute: k\n")
        (self.capture / "1.state").write_text('{"constants": []}')
        (self.capture / "1-vert.metallib").write_bytes(b"library")
        self.mesa = Path(temp.name) / "mesa"
        self.digest = bytes(range(32))

    def test_kernel_with_invalid_library_record(self):
        # The fourth record of a kernel request holds only dynamic libraries.
        (self.capture / "1-frag.metallib").write_bytes(b"fragment")
        run = Mock()
        with patch.object(worker.subprocess, "run", run), patch.object(compute, "reply") as reply:
            with self.assertRaisesRegex(ValueError, "invalid dynamic library"):
                worker.compile_pair("g15s", self.capture, self.mesa, self.digest)
        run.assert_not_called()
        reply.assert_not_called()
        self.assertTrue((self.capture / "1-vert.metallib").exists())
        self.assertFalse((self.capture / "1-compute.metallib").exists())

    def test_dynamic_library_record_after_accept(self):
        # A kernel names its dynamic libraries in its fourth record, never in a sixth.
        (self.capture / "1-dylib.metallibs").write_bytes(b"libraries")
        run = Mock()
        with patch.object(worker.subprocess, "run", run):
            with self.assertRaisesRegex(ValueError, "fourth record"):
                worker.compile_pair("g15s", self.capture, self.mesa, self.digest)
            # A render request with an invalid one refuses before compiling.
            (self.capture / "1.txt").write_text("colors []\nvert: v\n")
            with self.assertRaisesRegex(ValueError, "invalid dynamic library"):
                worker.compile_pair("g15s", self.capture, self.mesa, self.digest)
            # A mesh request takes none.
            (self.capture / "1.txt").write_text("mesh colors []\nmesh: m\n")
            with self.assertRaisesRegex(ValueError, "mesh request carries no dynamic libraries"):
                worker.compile_pair("g15s", self.capture, self.mesa, self.digest)
        run.assert_not_called()

    def test_kernel_with_dynamic_libraries(self):
        library = bytearray(b"MTLB" + bytes(92))
        pack_into("<Q", library, 16, len(library))
        record = pack("<I", len(library)) + library
        (self.capture / "1-frag.metallib").write_bytes(record)
        run = Mock(return_value=subprocess.CompletedProcess([], 0))
        with patch.object(worker.subprocess, "run", run), \
                patch.object(compute, "reply", return_value=b"reply"):
            self.assertEqual(worker.compile_pair("g15s", self.capture, self.mesa, self.digest), b"reply")
        run.assert_called_once()
        self.assertEqual((self.capture / "1-dylib.metallibs").read_bytes(), record)
        self.assertEqual((self.capture / "1-compute.metallib").read_bytes(), b"library")
        self.assertFalse((self.capture / "1-frag.metallib").exists())

    def test_kernel_library_is_the_compute_stage(self):
        run = Mock(return_value=subprocess.CompletedProcess([], 0))
        (self.capture / "1.accept").write_bytes(b"ISR1 ISR2 01 ISC1 CH")
        with patch.object(worker.subprocess, "run", run), \
                patch.object(compute, "reply", return_value=b"reply") as reply, \
                patch.object(worker, "dynamic_pair") as pair:
            self.assertEqual(worker.compile_pair("g15s", self.capture, self.mesa, self.digest), b"reply")
        command = run.call_args.args[0]
        self.assertEqual(Path(command[2]).name, "batch.py")
        self.assertEqual(command[3:], ["g15s", self.capture, self.root, "--mesa", self.mesa])
        reply.assert_called_once_with("g15s", self.root, "1", self.digest, self.mesa,
                                      (frozenset({"ISR1", "ISR2", "ISC1", "CH"}), frozenset({1})))
        pair.assert_not_called()
        self.assertEqual((self.capture / "1-compute.metallib").read_bytes(), b"library")
        self.assertFalse((self.capture / "1-vert.metallib").exists())

    def test_kernel_compile_error(self):
        def run(command, **kwargs):
            self.root.mkdir()
            report = {"pipelines": [{"error": "unsupported pointer source 42"}]}
            (self.root / "report.json").write_text(json.dumps(report))
            return subprocess.CompletedProcess(command, 1)

        with patch.object(worker.subprocess, "run", run), patch.object(compute, "reply") as reply:
            with self.assertRaisesRegex(ValueError, "unsupported pointer source 42"):
                worker.compile_pair("g15s", self.capture, self.mesa, self.digest)
        reply.assert_not_called()

    def test_batch_hook_runs_in_the_callers_process(self):
        batch, run = Mock(return_value=0), Mock()
        with patch.object(worker.subprocess, "run", run), \
                patch.object(compute, "reply", return_value=b"reply") as reply:
            self.assertEqual(worker.compile_pair("g15s", self.capture, self.mesa, self.digest, batch=batch), b"reply")
        run.assert_not_called()
        batch.assert_called_once_with(["g15s", str(self.capture), str(self.root), "--mesa", str(self.mesa)])
        reply.assert_called_once_with("g15s", self.root, "1", self.digest, self.mesa,
                                      (frozenset({"ISR1"}), frozenset()))
        (self.capture / "1-compute.metallib").rename(self.capture / "1-vert.metallib")
        with self.assertRaisesRegex(ValueError, "batch.py failed"):
            worker.compile_pair("g15s", self.capture, self.mesa, self.digest, batch=Mock(return_value=2))

    def test_render_pair_keeps_its_records(self):
        (self.capture / "1.txt").write_text("render\n")
        run = Mock(return_value=subprocess.CompletedProcess([], 0))
        with patch.object(worker.subprocess, "run", run), patch.object(compute, "reply") as reply, \
                patch.object(worker, "dynamic_pair", return_value=b"pair") as pair:
            self.assertEqual(worker.compile_pair("g15s", self.capture, self.mesa, self.digest), b"pair")
        pair.assert_called_once_with("g15s", self.root, self.capture, "1", self.mesa)
        reply.assert_not_called()
        self.assertTrue((self.capture / "1-vert.metallib").exists())


class LiteralAddressTests(unittest.TestCase):
    """Constant tables a kernel indexes at run time: Apple's compiler loads their address through a kind-9
    range (LITERAL_ADDRESS) and may load the rest of the literal through kind 6. The shape of the simulator's
    own DecodeETC2_RGB8 (MTLSimBlitCommandEncoder's ETC2 upload; games' godot-kinematic): no tensors, so a
    driver needs CL alone."""
    MODIFIERS = bytes([2, 8, 5, 17, 9, 29, 13, 42, 18, 60, 24, 80, 33, 106, 47, 183])  # ETC1/ETC2 intensity
    DISTANCES = bytes([3, 6, 11, 16, 23, 32, 41, 64])                                  # ETC2 T and H modes
    BLOB = MODIFIERS + DISTANCES + bytes.fromhex("ffff") + bytes(10)

    def plan(self):
        m, ld = kernel()
        m[13] = self.BLOB
        m[2].append({0: compute.LITERAL_ADDRESS, 2: 2, 3: 10, 4: 0})  # the tables' address at u20
        m[2].append({0: 6, 2: 3, 3: 20, 4: 6})                        # the last 12 literal bytes at u40
        return inspect(m, ld)

    def test_plan_and_recipe(self):
        plan = self.plan()
        self.assertEqual(plan["ranges"], [(compute.LITERAL_ADDRESS, 0, 20, 4, len(self.BLOB), self.BLOB),
                                          (5, 1, 32, 4, 12, b""), (6, 0, 40, 6, 0, self.BLOB[24:])])
        self.assertEqual(decode(compute.encode("g16g", plan, b"\0" * 16, 0, 0, bytes(32)))["ranges"],
                         plan["ranges"])

    def test_accept(self):
        from dynamic import accepted
        plan = self.plan()
        with tempfile.TemporaryDirectory() as tmp:
            record = Path(tmp) / "1.accept"
            # int-3.5-c1's driver: refused by name (what aborted godot-kinematic's ETC2 upload)
            record.write_bytes(b"ISR1 ISR2 01 10 ISC1 CH CB CS CA CR RT CF CI CU CT")
            with self.assertRaisesRegex(ValueError, r"^driver lacks the literal address range \(CL\)$"):
                compute.check_accepted(plan, accepted(record))
            record.write_bytes(b"ISR1 ISR2 01 10 ISC1 CH CB CS CA CR RT CF CI CU CT CL")  # no TS needed
            compute.check_accepted(plan, accepted(record))


if __name__ == "__main__":
    unittest.main()

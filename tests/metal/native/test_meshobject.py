"""meshobject.py: an object function made a kernel and the mesh function that reads its task record. The rewritten entry
functions are run here, thread by thread, against a model of the driver's launches; the functions' own bodies are Python."""
from collections.abc import Generator
from itertools import product
import random
import re
import struct
import unittest
from unittest import mock

import meshobject

PAYLOAD = "%struct.P addrspace(6)*"
PROPERTIES = "%struct._mesh_grid_properties_t addrspace(3)*"
MESH = "%struct._mesh_t addrspace(7)*"
BARRIERS = "declare void @air.wg.barrier(i32, i32) local_unnamed_addr #1"


def module(kind, params, body=(), declares=(), extra=(), name="f"):
    """A small AIR module as Apple's front end prints one, with entry function ``name`` of ``kind`` ("object" or "mesh")
    whose parameters are (type, attributes, metadata operands behind the index)."""
    nodes = [f"!{10 + i} = !{{i32 {i}, {ops}}}" for i, (_, _, ops) in enumerate(params)]
    more = [f"!{50 + i} = !{{{ops}}}" for i, ops in enumerate(extra)]
    root = ", ".join([f"void ({', '.join(t for t, _, _ in params)})* @{name}", "!1", "!2", *(f"!{50 + i}" for i in range(len(more)))])
    return "\n".join([
        'source_filename = "f.metal"', 'target triple = "air64_v28-apple-ios26.0.0-simulator"', "",
        "%struct._mesh_grid_properties_t = type opaque", "%struct._mesh_t = type opaque", "%struct.P = type { [4 x i32] }", "",
        f"define void @{name}({', '.join(f'{t} {a} %{i}'.replace('  ', ' ') for i, (t, a, _) in enumerate(params))}) local_unnamed_addr #0 {{",
        *body, "  ret void", "}", "", *declares, "",
        "attributes #0 = { mustprogress nounwind argmemonly noinline }",
        "attributes #1 = { convergent mustprogress nounwind willreturn }", "",
        f"!air.{kind} = !{{!0}}", "", f"!0 = !{{{root}}}", "!1 = !{}",
        f"!2 = !{{{', '.join(f'!{10 + i}' for i in range(len(params)))}}}", *nodes, *more, ""])


def value(type_, what, attributes="noundef"):
    return type_, attributes, f'!"air.{what}", !"air.arg_name", !"v"'


def buffer(index, count=1, space=1, kind="buffer"):
    return f"i32 addrspace({space})*", "noundef", \
        f'!"air.{kind}", !"air.location_index", i32 {index}, i32 {count}, !"air.read", !"air.address_space", i32 {space}'


def payload(size, type_=PAYLOAD):
    return type_, "noundef", f'!"air.payload", !"air.arg_type_size", i32 {size}'


GRID = (PROPERTIES, "", '!"air.mesh_grid_properties"')
OUTPUT = (MESH, "", '!"air.mesh"')
INDEX = value("i32", "thread_index_in_threadgroup")


def pieces(text):
    """The comma-separated items of ``text`` outside every bracket."""
    out, depth, item = [], 0, ""
    for ch in text:
        depth += (ch in "([{<") - (ch in ")]}>")
        if ch == "," and not depth:
            out.append(item.strip())
            item = ""
        else:
            item += ch
    return [*out, item.strip()] if item.strip() else out


class Memory:
    """The device memory at BASE and the threadgroup's 16 bytes at ASKED: loads and stores in their bounds, aligned."""
    BASE, ASKED = 0x3_FFFF_0000, 0x40

    def __init__(self, size=0):
        self.device, self.local = bytearray(size), bytearray(b"\xa5" * 16)

    def at(self, address, size, align):
        data, base = (self.device, self.BASE) if address >= self.BASE else (self.local, self.ASKED)
        offset = address - base
        if address % align or not 0 <= offset <= len(data) - size:
            raise AssertionError(f"access of {size} bytes at {address:#x}")
        return data, offset

    def load(self, form, address, align):
        data, offset = self.at(address, struct.calcsize(form), align)
        return struct.unpack_from(form, data, offset)

    def store(self, form, address, align, *values):
        data, offset = self.at(address, struct.calcsize(form), align)
        struct.pack_into(form, data, offset, *values)


FORMS = {"i32": "<I", "<4 x i32>": "<4I", "<3 x i32>": "<3I"}
WIDTH = {"i1": 1, "i16": 16, "i32": 32, "i64": 64}
OPS = {"add": "+", "sub": "-", "mul": "*", "udiv": "//", "shl": "<<", "lshr": ">>", "and": "&", "or": "|"}
PREDICATES = {"eq": "==", "ne": "!=", "ult": "<", "ule": "<=", "ugt": ">", "uge": ">="}


def translate(text, name="f"):
    """The entry function ``name`` of rewritten module ``text`` as a Python generator function of (memory, its arguments,
    a dict of what its calls do), which yields at each barrier."""
    lines = text.split("\n")
    start = next(i for i, l in enumerate(lines) if re.match(rf"define void @{name}\(", l))
    end = lines.index("}", start)
    params = pieces(lines[start][lines[start].index("(") + 1:lines[start].index(") local_unnamed_addr")])
    names = {}

    def ref(v):
        if v.startswith("%"):
            return names.setdefault(v, f"v{len(names)}")
        if v.startswith("bitcast (") or v == "@__object_asked":
            if "@__object_asked" not in v:
                raise AssertionError(v)
            return str(Memory.ASKED)
        return {"true": "1", "false": "0", "null": "0"}.get(v) or str(int(v))

    def typed(t):
        """(type, value) of an operand."""
        depth = 0
        for i, ch in enumerate(t):
            depth += (ch in "([{<") - (ch in ")]}>")
            if ch == " " and not depth and (t[i + 1:i + 2] in "%@-0123456789" or t[i + 1:].startswith(
                    ("true", "false", "undef", "zeroinit", "bitcast (", "<i32 "))):
                return t[:i], t[i + 1:]
        raise AssertionError(t)

    def lanes(t, v):
        """The Python expressions of the lanes of operand ``v``, one for a scalar."""
        m = re.fullmatch(r"<(\d) x \w+>", t)
        if not m:
            return [ref(v)]
        if v in ("undef", "zeroinitializer"):
            return ["None" if v == "undef" else "0"] * int(m[1])
        return [f"{ref(v)}[{i}]" for i in range(int(m[1]))]

    def pack(t, xs):
        return f"({', '.join(xs)},)" if t.startswith("<") else xs[0]

    def width(t):
        return WIDTH[re.sub(r"<\d x (\w+)>", r"\1", t)]

    code, blocks, label = [], {}, "entry"
    for line in lines[start + 1:end]:
        line = re.sub(r" #\d+$", "", line.strip())
        m = re.fullmatch(r"([\w.]+):", line)
        if m:
            label = m[1]
        if m or not line:
            continue
        out, r, op = blocks.setdefault(label, []), None, line
        m = re.match(r"(%[\w.]+) = (.*)$", line)
        if m:
            r, op = ref(m[1]), m[2]
        word, rest = op.split(" ", 1)
        if word == "extractelement":
            v, k = pieces(rest)
            out.append(f"{r} = {lanes(*typed(v))[int(typed(k)[1])]}")
        elif word == "insertelement":
            v, x, k = pieces(rest)
            t, v = typed(v)
            xs = lanes(t, v)
            xs[int(typed(k)[1])] = ref(typed(x)[1])
            out.append(f"{r} = {pack(t, xs)}")
        elif word == "shufflevector":
            a, b, k = pieces(rest)
            t, v = typed(a)
            assert typed(b)[1] == "undef", line
            picks = [int(x) for x in re.findall(r"i32 (\d+)", typed(k)[1])]
            out.append(f"{r} = {pack('<', [lanes(t, v)[i] for i in picks])}")
        elif word in ("zext", "trunc"):
            t, v = typed(rest.rsplit(" to ", 1)[0])
            to = rest.rsplit(" to ", 1)[1]
            out.append(f"{r} = " + pack(t, [f"{x} & {(1 << width(to)) - 1}" for x in lanes(t, v)]))
        elif word in ("bitcast", "inttoptr"):
            out.append(f"{r} = {ref(typed(rest.rsplit(' to ', 1)[0])[1])}")
        elif word in OPS:
            exact = rest.startswith("nuw ")
            a, b = pieces(rest.removeprefix("nuw "))
            t, a = typed(a)
            mask = (1 << width(t)) - 1
            xs = [f"{x} {OPS[word]} {y}" for x, y in zip(lanes(t, a), lanes(t, b))]
            out.append(f"{r} = " + pack(t, [f"exact({x}, {mask})" if exact else f"({x}) & {mask}" for x in xs]))
        elif word == "icmp":
            predicate, rest = rest.split(" ", 1)
            a, b = pieces(rest)
            out.append(f"{r} = int({ref(typed(a)[1])} {PREDICATES[predicate]} {ref(b)})")
        elif word == "select":
            c, a, b = pieces(rest)
            (t, a), (_, b) = typed(a), typed(b)
            out.append(f"{r} = {pack(t, lanes(t, a))} if {ref(typed(c)[1])} else {pack(t, lanes(t, b))}")
        elif word == "phi":
            t, rest = rest.split(" ", 1)
            pairs = [re.fullmatch(r"\[ (\S+), %([\w.]+) \]", p).groups() for p in pieces(rest)]
            out.append(f"{r} = {{{', '.join(f'{b!r}: lambda: {ref(v)}' for v, b in pairs)}}}[before]()")
        elif word == "load":
            t, p, align = pieces(rest)
            held = f"memory.load({FORMS.get(t, '<Q')!r}, {ref(typed(p)[1])}, {int(align.split()[1])})"
            out.append(f"{r} = {held}" + ("" if t.startswith("<") else "[0]"))
        elif word == "store":
            v, p, align = pieces(rest)
            t, v = typed(v)
            out.append(f"memory.store({FORMS[t]!r}, {ref(typed(p)[1])}, {int(align.split()[1])}, {', '.join(lanes(t, v))})")
        elif word == "getelementptr":
            t, p, i = pieces(rest.removeprefix("inbounds "))
            out.append(f"{r} = {ref(typed(p)[1])} + {ref(typed(i)[1])} * {WIDTH.get(t, 8) // 8}")
        elif word == "call":
            called = re.match(r"\w+ @([\w.]+)\((.*)\)$", rest)
            args = ", ".join(ref(typed(a)[1]) if not a.startswith("<") else pack("<", lanes(*typed(a)))
                             for a in pieces(called[2].replace(" nocapture", "")))
            if called[1] == meshobject.BARRIER:
                assert args == "2, 1", line
                out.append("yield")
            else:
                # The body may be a generator, which yields at its own barriers.
                out.append(f"yield from steps(calls[{called[1]!r}]({args}))" if called[1] == "__object_body"
                           else (f"{r} = " if r else "") + f"calls[{called[1]!r}]({args})")
        elif word == "br":
            m = re.fullmatch(r"label %([\w.]+)|i1 (\S+), label %([\w.]+), label %([\w.]+)", rest)
            to = repr(m[1]) if m[1] else f"{m[3]!r} if {ref(m[2])} else {m[4]!r}"
            out.append(f"before, block = {label!r}, {to}")
        elif op == "ret void":
            out.append("return")
        else:
            raise AssertionError(line)
    code = [f"def run(memory, calls, {', '.join(ref('%' + p.rsplit('%', 1)[1]) for p in params)}):",
            "    before, block = None, 'entry'", "    while True:"]
    for i, (label, body) in enumerate(blocks.items()):
        code += [f"        {'el' if i else ''}if block == {label!r}:", *(f"            {l}" for l in body)]
    code += ["        else:", "            raise AssertionError(block)", "    yield"]

    def exact(x, mask):
        if not 0 <= x <= mask:
            raise AssertionError("nuw overflows")
        return x

    def steps(body):
        return body if isinstance(body, Generator) else ()
    scope = {"exact": exact, "steps": steps}
    exec("\n".join(code), scope)
    return scope["run"]


def threadgroup(run, memory, calls, arguments):
    """Runs threads ``run(memory, calls, *a)`` for a in ``arguments``, each up to its next barrier in turn: the last first,
    and the other way round after each barrier."""
    threads = [run(memory, calls, *a) for a in reversed(arguments)]
    while threads:
        live = [t for t in threads if next(t, "ended") is None]
        if live and len(live) != len(threads):
            raise AssertionError("a barrier that some threads do not reach")
        threads = live[::-1]


def launches(most, tasks, groups, rows, row, count=10):
    """The driver's mesh launches of a task record (hk_shader.c hk_build_task_mesh_object()), from its description: a
    launch whole where it holds everything, else rows of at most ``row`` children, launch after launch of as many equal
    slices as its ``groups`` threadgroups take, each of at most ``rows`` rows. (launch, grid) of each."""
    if most * tasks <= groups and most <= row and tasks <= rows:
        return [(0, (most, tasks, 1))] if most * tasks else []
    x, lines = min(most, row), -(-most // row) * tasks
    per = max(groups // x, 1)
    slices = -(-per // rows)
    y = per // slices
    out = []
    for launch in range(count):
        left = min(lines - launch * y * slices, y * slices)
        if left > 0:
            high = min(left, y)
            out.append((launch, (x, high, -(-left // high))))
    return out


class Record(unittest.TestCase):
    """An object kernel and what it leaves for the mesh function."""
    THREADS, SIZE = 4, 16

    def setUp(self):
        self.object = module("object", [
            payload(self.SIZE), GRID, INDEX, value("<3 x i32>", "threadgroup_position_in_grid"),
            value("<2 x i16>", "threadgroups_per_grid"), buffer(0)])
        self.mesh = module("mesh", [
            OUTPUT, payload(self.SIZE), value("<3 x i32>", "threadgroup_position_in_grid"),
            value("<3 x i16>", "threadgroups_per_grid"), value("<3 x i32>", "thread_position_in_grid"),
            value("<3 x i32>", "threads_per_grid"), value("i32", "thread_index_in_threadgroup")])

    def record(self, grid, asks, held, threads=THREADS):
        """Runs the object kernel for object grid ``grid``, whose threadgroup k asks for the mesh grid asks[k] and leaves the
        payload held(k, its position): (memory, the task record's address)."""
        tasks, size = grid[0] * grid[1] * grid[2], meshobject.stride(self.SIZE)
        memory = Memory(24 + 8 + tasks * size)
        base = memory.BASE
        memory.store("<4IQ", base, 8, 0, tasks, size, 0, base + 32)
        kernel, slot = meshobject.kernel(self.object, "f", self.SIZE)
        self.assertEqual(slot, 30)
        run = translate(kernel)
        groups = list(product(*(range(n) for n in reversed(grid))))
        random.Random(1).shuffle(groups)
        for z, y, x in groups:
            task = x + grid[0] * (y + grid[1] * z)

            def body(payload, asked, tid, at, counts, bound):
                self.assertEqual((payload, at, counts, bound), (base + 32 + task * size + 16, (x, y, z), grid[:2], 7))
                if tid == threads - 1:
                    memory.store("<4I", payload, 16, *held(task, (x, y, z)))
                if tid == threads // 2 and asks[task]:
                    memory.store("<3I", asked, 16, *asks[task])

            def most(record, n, *order):
                self.assertEqual(order, (0, 2, 1))
                memory.store("<I", record, 8, max(n, *memory.load("<I", record, 8)))
            memory.local[:] = b"\xa5" * 16  # threadgroup memory starts with anything
            # The kept arguments, then the uint3 position and grid, then the record.
            threadgroup(run, memory, {"__object_body": body, meshobject.MAX_ATOMIC: most},
                        [(tid, 7, (x, y, z), grid, base) for tid in range(threads)])
        return memory, base


class Runs(Record):
    """Both rewritten functions, run one after the other as the driver runs them."""
    THREADS = Record.THREADS

    def draw(self, grid, asks, threads=THREADS):
        """Draws object grid ``grid`` whose threadgroup k asks for the mesh grid asks[k]: how often the mesh body ran for
        each (object threadgroup, position), and the threadgroups that output nothing."""
        memory, base = self.record(grid, asks, lambda task, at: (task, *(v ^ 0x55 for v in at)), threads)
        run, seen, idle = translate(meshobject.mesh(self.mesh, "f", self.SIZE)), {}, 0
        for launch, shape in launches(*memory.load("<2I", base, 8), meshobject.LAUNCH_GROUPS, meshobject.LAUNCH_ROWS,
                                      meshobject.CHILD_ROW):
            self.assertLessEqual(shape[0] * shape[1] * shape[2], meshobject.LAUNCH_GROUPS)
            for at in product(*(range(n) for n in shape)):
                did = []

                def body(output, held, place, counts, thread, all_threads, tid):
                    task, *position = memory.load("<4I", held, 16)
                    asked = asks[task]
                    self.assertEqual([v ^ 0x55 for v in position],
                                     [task % grid[0], task // grid[0] % grid[1], task // grid[0] // grid[1]])
                    self.assertEqual((output, tid), (99, 3))
                    self.assertEqual(counts, tuple(n & 0xFFFF for n in asked))
                    self.assertEqual(thread, tuple(p * s + l for p, s, l in zip(place, (3, 2, 1), (2, 1, 0))))
                    self.assertEqual(all_threads, tuple(n * s for n, s in zip(asked, (3, 2, 1))))
                    did.append((task, place))
                # The kept arguments (output and index), the thread's place, the size, then the words and the position.
                threadgroup(run, memory, {"__object_body": body, meshobject.SET_COUNT: lambda *a: did.append(a)},
                            [(99, 3, (2, 1, 0), (3, 2, 1), (base & 0xFFFFFFFF, base >> 32, launch), at)])
                self.assertEqual(len(did), 1)
                if did[0] == (99, 0):
                    idle += 1
                else:
                    seen[did[0]] = seen.get(did[0], 0) + 1
        return seen, idle

    def check(self, grid, asks):
        seen, idle = self.draw(grid, asks)
        drawn = [a if a and a[0] * a[1] * a[2] <= meshobject.GRID_TOTAL and max(a) <= meshobject.GRID_AXIS else (0, 0, 0) for a in asks]
        self.assertEqual(seen, {(task, at): 1 for task, a in enumerate(drawn) for at in product(*(range(n) for n in a))})
        return idle

    def test_one_launch(self):
        self.assertEqual(self.check((1, 1, 1), [(5, 1, 1)]), 0)
        # 3 x 2 x 2 threadgroups: one each, none, and grids of every shape. 24 children at most, 12 threadgroups.
        asks = [(1, 1, 1), (0, 0, 0), (2, 3, 4), (7, 1, 1), (1, 7, 1), (1, 1, 7), None, (3, 3, 1), (4, 0, 4), (2, 1, 5), (1, 2, 3), (24, 1, 1)]
        self.assertEqual(self.check((3, 2, 2), asks), 24 * 12 - sum(a[0] * a[1] * a[2] for a in asks if a))

    def test_nothing_asked(self):
        self.assertEqual(self.check((2, 2, 1), [None, (0, 0, 0), (0, 5, 5), None]), 0)

    def test_grids_metal_does_not_draw(self):
        # Past 65,535 along an axis or 1,048,575 in all, also where the 32-bit product is small: such a one draws none, and
        # its neighbours draw theirs.
        asks = [(65536, 1, 1), (3, 1, 1), (1024, 1024, 1), (65536, 65536, 2), (1, 2, 1), (1, 1, 1 << 31), (0xFFFFFFFF,) * 3]
        self.check((7, 1, 1), asks)

    def test_rows(self):
        # The driver's launches in small: 40 threadgroups a launch, 7 rows a slice, rows of 8 children.
        with mock.patch.multiple(meshobject, LAUNCH_GROUPS=40, LAUNCH_ROWS=7, CHILD_ROW=8):
            self.check((1, 1, 1), [(9, 1, 1)])         # more than a row holds
            self.check((3, 1, 1), [(4, 4, 1), None, (1, 1, 1)])  # two rows, both full
            self.check((9, 1, 1), [(1, 1, 1)] * 9)     # more rows than a slice holds: slices
            self.check((5, 3, 3), [(1, 1, 1)] * 45)    # and more than a launch holds, the last slice in part
            self.check((3, 1, 2), [(5, 2, 2), (1, 1, 1), None, (3, 3, 3), (8, 1, 1), (2, 2, 4)])
            self.check((11, 1, 1), [(3, 1, 1), (0, 1, 1), (1, 3, 1)] * 3 + [(1, 1, 2), (3, 1, 1)])
            with mock.patch.object(meshobject, "LAUNCH_GROUPS", 42):  # six full slices
                self.check((5, 3, 3), [(1, 1, 1)] * 45)
            picks = random.Random(7)
            for _ in range(12):
                grid = [picks.randint(1, 3) for _ in range(3)]
                most = picks.randint(1, 3)
                asks = [tuple(picks.randint(0, most) for _ in range(3)) for _ in range(grid[0] * grid[1] * grid[2])]
                lines = -(-max(a[0] * a[1] * a[2] for a in asks) // 8) * len(asks)
                if lines <= 10 * 5:  # what the driver's ten launches hold
                    with self.subTest(grid=grid, asks=asks):
                        self.check(tuple(grid), asks)

    def test_an_object_that_reads_no_grid_and_has_no_payload(self):
        text = module("object", [GRID, INDEX, value("i32", "threadgroup_position_in_grid")])
        run = translate(meshobject.kernel(text, "f", 0)[0])
        memory = Memory(32 + 2 * 16)
        memory.store("<4IQ", memory.BASE, 8, 0, 2, 16, 0, memory.BASE + 32)
        for at in range(2):
            threadgroup(run, memory, {"__object_body": lambda asked, tid, x: tid or memory.store("<3I", asked, 16, x + 1, 2, 1),
                                      meshobject.MAX_ATOMIC: lambda record, n, *_: memory.store("<I", record, 8, n)},
                        [(tid, (at, 0, 0), (2, 1, 1), memory.BASE) for tid in range(2)])
        self.assertEqual(memory.load("<8I", memory.BASE + 32, 16), (1, 2, 1, 0, 2, 2, 1, 0))
        self.assertEqual(memory.load("<I", memory.BASE, 4), (4,))


class Decode(unittest.TestCase):
    """decode() at the driver's own numbers, for a few places of each launch: the threadgroup it names against the row its
    place is by the driver's order."""

    def place(self, most, tasks, launch, at):
        memory = Memory(32 + 16 * 2)
        memory.store("<4IQ", memory.BASE, 8, most, tasks, 16, 0, memory.BASE + 32)
        found = {}
        original = memory.load

        def load(form, address, align):  # every entry asks for all children; the first two are really there
            if address >= memory.BASE + 32:
                found["task"] = (address - memory.BASE - 32) // 16
                return most, 1, 1, 0
            return original(form, address, align)
        memory.load = load
        next(self.run(memory, {"__object_body": lambda *a: found.update(child=a[1][0]), meshobject.SET_COUNT: lambda *a: None},
                      1, (memory.BASE & 0xFFFFFFFF, memory.BASE >> 32, launch), at), None)
        return (found["task"], found["child"]) if "child" in found else None

    def test_the_drivers_launch(self):
        # HK_MESH_LAUNCH_WGS, HK_MESH_LAUNCH_MAX_Y and HK_TASK_CHILD_ROW (hk_nir_lower_mesh.h), which hk_shader.c holds to
        # these too. The other tests take them from here, so they hold for any launch.
        self.assertEqual((meshobject.LAUNCH_GROUPS, meshobject.LAUNCH_ROWS, meshobject.CHILD_ROW), (524287, 65535, 32768))

    def test_big_launches(self):
        text = module("mesh", [OUTPUT, value("<3 x i32>", "threadgroup_position_in_grid")])
        self.run = translate(meshobject.mesh(text, "f", 0))
        groups, rows, row = meshobject.LAUNCH_GROUPS, meshobject.LAUNCH_ROWS, meshobject.CHILD_ROW
        picks = random.Random(3)
        for most, tasks in ((1, 65535), (1, 65536), (1, 1 << 22), (2, 300000), (7, 74898), (7, 74899), (8, 200000), (100, 50000),
                            (32768, 15), (32768, 16), (32769, 15), (65535, 70), (65536, 40), (1048575, 1), (1048575, 4), (524287, 1), (3, 1 << 20)):
            with self.subTest(most=most, tasks=tasks):
                plan = launches(most, tasks, groups, rows, row)
                whole = len(plan) == 1 and plan[0][1] == (most, tasks, 1)
                each, first = -(-most // row), 0
                for launch, (x, y, z) in plan:
                    self.assertTrue(x <= row and y <= rows and x * y * z <= groups)
                    count = min(each * tasks - first, y * z)
                    lines = {0, 1, y - 1, y, count // 2, count - 1, count, y * z - 1, *(picks.randrange(y * z) for _ in range(20))}
                    for line, at in product(sorted(n for n in lines if 0 <= n < y * z), {0, x - 1, x // 2}):
                        got = self.place(most, tasks, launch, (at, line % y, line // y))
                        task, child = (line, at) if whole else ((first + line) // each, (first + line) % each * row + at)
                        self.assertEqual(got, (task, child) if line < count and child < most else None)
                    first += count
                self.assertEqual(first, tasks if whole else each * tasks)


class Rewrite(unittest.TestCase):
    """What becomes of the text, and what is refused by name."""

    def refuse(self, pattern, make, *args, **more):
        with self.assertRaisesRegex(ValueError, pattern):
            make(*args, **more)

    def test_barriers_on_object_data(self):
        body = [f"  tail call void @air.wg.barrier(i32 {n}, i32 1) #1" for n in (16, 19, 2, 1)]
        text = meshobject.kernel(module("object", [payload(16), GRID, INDEX], body, [BARRIERS]), "f", 16)[0]
        old = text[text.index("@__object_body"):text.index("\n}")]
        self.assertEqual(re.findall(r"barrier\(i32 (\d+), i32 1\)", old), ["1", "3", "2", "1"])
        self.assertEqual(text.count("declare void @air.wg.barrier("), 1)
        self.refuse("memory flags are no constant", meshobject.kernel,
                    module("object", [payload(16), GRID, INDEX], ["  call void @air.wg.barrier(i32 %2, i32 1) #1"], [BARRIERS]), "f", 16)

    def test_payload_memory(self):
        copy = "@llvm.memcpy.p6i8.p0i8.i64(i8 addrspace(6)*"
        text = module("object", [payload(16), GRID, INDEX], [f"  call void {copy} %a, i8* %b, i64 16, i1 false)"],
                      [f"declare void {copy}, i8*, i64, i1) #1",
                       "declare void @llvm.memcpy.p1i8.p0i8.i64(i8 addrspace(1)*, i8*, i64, i1) #1"])
        out = meshobject.kernel(text, "f", 16)[0]
        self.assertNotIn("addrspace(6)", out)
        self.assertEqual(out.count("call void @llvm.memcpy.p1i8.p0i8.i64(i8 addrspace(1)*"), 1)
        self.assertEqual(out.count("declare void @llvm.memcpy.p1i8.p0i8.i64("), 1)
        self.assertIn("%struct.P addrspace(2)*", meshobject.mesh(module("mesh", [OUTPUT, payload(16)]), "f", 16))
        self.refuse("AIR intrinsic on object data", meshobject.kernel, module("object", [payload(16), GRID, INDEX], [
            "  call void @air.atomic.x.p6i32(i32 addrspace(6)* %a)"]), "f", 16)

    def test_the_grid_is_stored(self):
        call = f"@air.set_threadgroups_per_grid_mesh_properties({PROPERTIES} nocapture"
        text = module("object", [GRID, INDEX], [f"  tail call void {call} %0, <3 x i32> %g) #1"],
                      [f"declare void {call}, <3 x i32>) local_unnamed_addr #1"])
        out = meshobject.kernel(text, "f", 0)[0]
        self.assertNotIn(meshobject.SET_GRID, out)
        self.assertEqual(out.count(f"@{meshobject.SETTER}("), 2)
        self.refuse("AIR intrinsic on mesh grid properties", meshobject.kernel, module("object", [GRID, INDEX], [
            f"  call void @air.other_mesh_properties({PROPERTIES} nocapture %0, i32 1) #1"]), "f", 0)

    def test_entry_point(self):
        text = module("object", [GRID, INDEX], extra=['!"air.max_work_group_size", i32 64', '!"air.max_mesh_work_groups", i32 8, i32 1, i32 1'])
        out = meshobject.kernel(text, "f", 0)[0]
        self.assertRegex(out, r"(?m)^!air\.kernel = !\{!\d+\}$")
        self.assertNotIn("!air.object", out)
        root = re.search(r"(?m)^!air\.kernel = !\{(!\d+)\}$", out)[1]
        self.assertRegex(out, rf"(?m)^{root} = .*\* @f, !1, !\d+, !50\}}$")
        old, new = (re.search(rf"(?m)^define {how}\(.*#(\d+) \{{$", out)[1] for how in ("internal void @__object_body", "void @f"))
        held = {k: set(v.split()) for k, v in re.findall(r"(?m)^attributes #(\d+) = \{ (.*) \}$", out)}
        self.assertLessEqual({"alwaysinline", "argmemonly"}, held[old])
        self.assertFalse({"noinline", "optnone"} & held[old])
        self.assertIn("convergent", held[new])
        self.assertFalse({"argmemonly", "noinline"} & held[new])
        self.refuse(r"object function attribute .*air\.other", meshobject.kernel, module("object", [GRID, INDEX], extra=['!"air.other"']), "f", 0)

    def test_record_slot(self):
        def slot(*buffers):
            text, slot = meshobject.kernel(module("object", [GRID, INDEX, *buffers]), "f", 0)
            self.assertIn(f'!"air.location_index", i32 {slot}, i32 1, !"air.read_write"', text)
            return slot
        self.assertEqual(slot(), 30)
        self.assertEqual(slot(buffer(30)), 29)
        self.assertEqual(slot(buffer(28, 3)), 27)
        self.assertEqual(slot(buffer(30, kind="indirect_buffer")), 29)
        self.assertEqual(slot(buffer(30, space=3)), 30)  # threadgroup memory has slots of its own
        self.assertEqual(slot(buffer(1, 30)), 0)
        self.refuse("takes all 31 buffers", slot, buffer(0, 31))

    def test_refused_functions(self):
        def kernel(*params, size=0, **more):
            return meshobject.kernel(module("object", [GRID, INDEX, *params], **more), "f", size)
        self.refuse(r"object function argument \[\[amplification_id\]\] is not imported", kernel, value("i32", "amplification_id"))
        self.refuse("more than one air.threadgroups_per_grid argument", kernel, *[value("i32", "threadgroups_per_grid")] * 2)
        self.refuse("unsupported position type", kernel, value("i64", "threadgroup_position_in_grid"))
        self.refuse("payload of 16385 bytes past Metal's 16384", kernel, payload(16385), size=16385)
        self.refuse("names the rewrite uses are taken", kernel, body=["  %ob.x = add i32 1, 1"])
        self.refuse("function not found", meshobject.kernel, module("object", [GRID, INDEX]), "g", 0)
        self.refuse("without its air.object metadata", meshobject.kernel, module("mesh", [OUTPUT]), "f", 0)
        self.refuse("mesh function without a mesh argument", meshobject.mesh, module("mesh", [INDEX]), "f", 0)
        self.refuse("a kernel beside the object function", meshobject.kernel,
                    module("object", [GRID, INDEX]).replace("!air.object = ", "!air.kernel = !{!0}\n!air.object = "), "f", 0)

    def test_what_an_object_function_stores(self):
        # The payload and the grid are not memory of the app's, which a draw that runs again would write again.
        from air_stores import stores
        call = f"@air.set_threadgroups_per_grid_mesh_properties({PROPERTIES} nocapture"
        own = ["  store i32 1, i32 addrspace(6)* %a, align 4", f"  tail call void {call} %0, <3 x i32> %g) #1"]
        add = "@air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %b, i32 1, i32 0, i32 2, i1 true)"
        self.assertFalse(stores(module("object", [payload(16), GRID, INDEX], own)))
        for line in ("  store i32 1, i32 addrspace(1)* %b, align 4", f"  %c = tail call i32 {add} #1"):
            self.assertTrue(stores(module("object", [payload(16), GRID, INDEX], [*own, line])), line)

    def test_payload_bytes_and_stride(self):
        self.assertEqual(meshobject.payload_bytes(module("object", [payload(80), GRID, INDEX]), "f", "air.object"), 80)
        self.assertEqual(meshobject.payload_bytes(module("object", [GRID, INDEX]), "f", "air.object"), 0)
        self.refuse("more than one air.payload", meshobject.payload_bytes, module("object", [payload(4)] * 2), "f", "air.object")
        self.assertEqual([meshobject.stride(n) for n in (0, 1, 16, 17, 16384)], [16, 32, 32, 48, 16400])

    def test_what_a_kernel_may_need(self):
        from compute import ATTRIBUTE_STRIDE, HEAP_EXTRA_SLOT, HEAP_IMAGES, HEAP_INFO, HEAP_SAMPLERS, HEAP_TEXTURES
        from compute import IMAGE_HEAP_INDEX
        plain = {0, 30, 35, 36, 37}

        def check(bound=0, words=0, flags=1, sources=(), constants=()):
            meshobject.check_kernel(bound, words, flags, plain | set(sources), constants)
        check()
        # Argument buffers: the heaps, constexpr samplers with that of the samplers, and the null texture.
        check(flags=9, sources=(HEAP_TEXTURES, HEAP_INFO), constants=[(IMAGE_HEAP_INDEX, HEAP_EXTRA_SLOT, 0)])
        check(flags=9, sources=(HEAP_TEXTURES, HEAP_SAMPLERS), words=2)
        self.refuse("^object textures and samplers are not imported yet, except those of argument buffers", check, bound=1)
        self.refuse("^an object function that writes textures", check, flags=13, sources=(HEAP_TEXTURES, HEAP_IMAGES))
        for more in (dict(words=1), dict(words=1, sources=(HEAP_TEXTURES,)), dict(sources=(HEAP_IMAGES,)), dict(sources=(44,)),
                     dict(sources=(48,), words=1), dict(sources=(61,)), dict(flags=33), dict(flags=129), dict(flags=65),
                     dict(constants=[(ATTRIBUTE_STRIDE, 0, 0)]),
                     dict(constants=[(IMAGE_HEAP_INDEX, 3, 0)], sources=(HEAP_TEXTURES,))):
            with self.subTest(**more):
                self.refuse("^an object function that needs more than buffers, threadgroup memory", check, **more)

    def test_region(self):
        blob = bytes(range(9))
        # Buffers 3, 30 (the record) and 5 of the recipe; the draw's object buffers start at binding 4. Two arguments.
        self.assertEqual(meshobject.region(blob, [3, 30, 5], 30, [0, 2], 4),
                         (b"OBS1" + struct.pack("<I", 9) + blob + bytes([4, 0xFF, 5]) + bytes(8), [3, 5]))
        self.refuse("without its task record", meshobject.region, blob, [3, 5], 30, [], 0)
        self.refuse("too many buffers", meshobject.region, blob, [*range(5), 30], 30, [], 251)


if __name__ == "__main__":
    unittest.main()

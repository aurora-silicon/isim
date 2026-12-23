"""Visible function tables in the shapes Apple's compiler gives them (function_tables.md).

What the compiler makes of a call through a table depends on the number of linked functions, on whether every thread uses
the same index, and on the stage. Each case here is one of those shapes, with exact results:

  ftab_stitched                a function stitched from a graph, which the simulator has linked into its caller already
  ftab_stitched_many           two of them in one library, one calling a private helper; callers with and without them
  ftab_constant_index          two functions, one index for all threads: the constant program holds their addresses
  ftab_constant_six            six functions, one index: they lie before main
  ftab_tables                  three tables in a kernel, their entries in different orders
  ftab_tables_folded           a table left without a word in the pointer table: both of two, or one of two
  ftab_called                  functions that are called, not inlined
  ftab_stack                   functions that call helpers of their own: with six, main does not know their stack
  ftab_instructions            selects, compares, bit counts, 64-bit integers and float functions in linked functions
  ftab_fragment_folded         one function, inlined: a fragment that never reads its table
  ftab_fragment_select         two functions, their colours selected: per pixel, for all pixels, from a buffer
  ftab_fragment_six            six functions, which lie before the fragment's main
  ftab_fragment_stack          the same in a fragment
  ftab_fragment_tables         two and three tables in a fragment
  ftab_fragment_tables_folded  two tables and one function
  ftab_fragment_stores         two and six functions, whose results the fragment also stores to a buffer
  ftab_fragment_discard        two functions, one of which drops every other pixel

A table with two functions swapped gives the other colour or number, so an address that does not match its function cannot
pass."""
import hashlib
import json
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from struct import pack, pack_into, unpack_from

from cases.common import *  # noqa: F401,F403
from cases.modern_compute import check_u32, run_tool

FMT = "RGBA8Unorm"
M32 = 0xffffffff
N = 256


def u32s(values):
    return pack(f"<{len(values)}I", *(v & M32 for v in values))


def made(key, build):
    """build(directory)'s bytes, cached beside case.py's libraries."""
    out = C.CACHE / f"{hashlib.sha256((C.TARGET + chr(0) + key).encode()).hexdigest()}.metallib"
    if not out.exists():
        C.CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=C.CACHE) as tmp:
            data = build(Path(tmp))
        out.with_suffix(".tmp").write_bytes(data)
        out.with_suffix(".tmp").replace(out)
    return out.read_bytes()


@contextmanager
def same_place(source, seconds=120):
    """A directory with the same path for everyone who compiles `source`, one at a time: a module that `metallib` has not
    taken apart names its source file with the full path, and a case must have the same bytes wherever it is built."""
    place = Path("/tmp") / f"isim-suite-{hashlib.sha256(source.encode()).hexdigest()[:16]}"
    until = time.monotonic() + seconds
    while True:
        try:
            place.mkdir(mode=0o700)
            break
        except FileExistsError:
            if time.monotonic() > until:
                raise ValueError(f"{place} is another build's, or left over from one") from None
            time.sleep(0.2)
    try:
        yield place
    finally:
        for f in place.iterdir():
            f.unlink()
        place.rmdir()


def prelinked(kernel, functions):
    """The library of a kernel whose module also defines `functions`, as the simulator sends a kernel it has linked with
    them. Apple's metallib gives each function a module of its own, so the module goes into the library afterwards."""
    alone, whole = C.PRELUDE + kernel, C.PRELUDE + functions + kernel

    def build(_):
        library = bytearray(C.compile_metal(alone))
        with same_place(whole) as place:
            (place / "s.metal").write_text(whole)
            run_tool(place, "metal", "-target", C.TARGET, "-c", "s.metal", "-o", "s.air")
            module = (place / "s.air").read_bytes()
        code, size = unpack_from("<QQ", library, 72)
        if code + size != len(library) or unpack_from("<I", library, unpack_from("<Q", library, 24)[0])[0] != 1:
            raise ValueError("unexpected library layout")
        for tag, value in ((b"HASH", hashlib.sha256(module).digest()), (b"MDSZ", pack("<Q", len(module)))):
            at = library.index(tag, 88) + 6
            if unpack_from("<H", library, at - 2)[0] != len(value):
                raise ValueError(f"unexpected {tag.decode()} of a library")
            library[at:at + len(value)] = value
        library[code:] = module
        pack_into("<Q", library, 16, len(library))
        pack_into("<Q", library, 80, len(module))
        return bytes(library)

    return made(f"prelinked{chr(0)}{alone}{chr(0)}{whole}", build)


def stitched(source, graphs):
    """The library of newLibraryWithStitchedDescriptor: over the [[stitchable]] functions of `source`, made by Apple's
    stitcher. graphs: {function name: [(function, argument nodes)]}; nodes 0 and 1 are the arguments of the graph, the
    calls follow from node 2, and the last one is the result."""
    names = sorted({f for calls in graphs.values() for f, _ in calls})

    def graph(name, calls):
        nodes = [{"node_type": "InputNode", "node": {"index": i}} for i in range(2)]
        nodes += [{"node_type": "FunctionNode", "node": {"name": f, "arguments": [{"id": a} for a in args],
                                                         "control_dependencies": []}} for f, args in calls]
        return {"function_name": name, "attributes": [], "nodes": nodes, "output_node": {"id": len(nodes) - 1}}

    user = """
kernel void st_user(device int *a [[buffer(0)]], visible_function_table<int(int, int)> t [[buffer(1)]]) { a[0] = t[a[1]](a[2], 7); }
"""
    script = {
        "libraries": {"paths": [{"label": "L", "path": "l.metallib"}],
                      "stitched_libraries": [{"label": "S", "functions": [f"alias:L#{n}" for n in names],
                                              "function_graphs": [graph(*g) for g in graphs.items()]}]},
        "pipelines": {"compute_pipelines": [{"compute_function": "alias:L#st_user", "linked_functions": {
            "functions": [f"alias:S#{n}" for n in graphs]}}]}}
    text = json.dumps(script, indent=1)

    def build(tmp):
        (tmp / "l.metallib").write_bytes(C.compile_metal(C.PRELUDE + source + user))
        (tmp / "p.mtlp-json").write_text(text)
        # The compiler leaves the stitched functions among its temporaries and goes on to st_user, which it then refuses: the
        # library `metallib` wrote has no private metadata. Only the first half is wanted.
        tool = subprocess.run([C.x86sim(), "tool", "applegpu-nt", "-arch", "applegpu_g17s", "-platform_version", "macos",
                               "27.3", "27.3", "-save-temps", "-N", "p.mtlp-json", "l.metallib", "-o", "p.gpubin"],
                              cwd=tmp, capture_output=True)
        # A library per function, each naming the temporary file it came from: put the modules in one.
        modules = {}
        for path in tmp.glob("stitch-*.metallib"):
            data = path.read_bytes()
            at = data.index(b"NAME", 88) + 6
            code, size = unpack_from("<QQ", data, 72)
            modules[data[at:data.index(b"\0", at)].decode()] = data[code:code + size]
        if set(modules) != set(graphs):
            said = tool.stderr.decode(errors="replace").strip()[-500:]
            raise ValueError(f"stitched {sorted(modules)}, not {sorted(graphs)}: exit {tool.returncode}, {said!r}")
        for name, module in modules.items():
            (tmp / f"{name}.air").write_bytes(module)
        run_tool(tmp, "metallib", *(f"{name}.air" for name in graphs), "-o", "stitched.metallib")
        return (tmp / "stitched.metallib").read_bytes()

    return made(f"stitched{chr(0)}{source}{chr(0)}{text}", build)


def library(c, data, functions):
    """LIB_NEW of a library made here and FUNC_NEW of each (name, stage, source)."""
    lib, ids = c.new_id(), []
    c.records.append((wire.LIB_NEW, wire.u64(lib, len(data)) + data))
    for name, stage, source in functions:
        fn = c.new_id()
        c.records.append((wire.FUNC_NEW, wire.u64(fn, lib) + u32(len(name), 0) + name.encode()))
        c.functions[fn] = (name, stage, source, ())
        ids.append(fn)
    return ids


# Compute ----------------------------------------------------------------------------------------------------------

VF = "[[visible]] %s uint @FN@(uint x) { return x * %du + %du; }"
TABLE = "visible_function_table<uint(uint)>"


def vf(k):
    return lambda x: x * (2 * k + 3) + k


def sources(count, attribute=""):
    return [VF % (attribute, 2 * k + 3, k) for k in range(count)]


class Kernels:
    """Dispatches of N threads that each write their own N words at buffer 0, as one check. Every kernel takes the words
    `v` at buffer 5 and `k`, a uint per run, at buffer 6."""

    def __init__(self, name, about):
        self.c = Case(name, "function_tables", about)
        self.v = [(i * 2654435761 + 12345) & M32 for i in range(N)]
        self.runs, self.expected = [], []

    def functions(self, texts):
        return [self.c.function(s, "visible", wire_ok=True) for s in texts]

    def pipeline(self, body, tables, linked, scalar="uint"):
        """tables: the buffer index of each table, named t0, t1 and so on in `body`."""
        args = "".join(f"visible_function_table<{scalar}({scalar})> t{j} [[buffer({b})]], " for j, b in enumerate(tables))
        kernel = self.c.function(f"kernel void @FN@(device uint *o [[buffer(0)]], const device uint *v [[buffer(5)]], "
                                 f"constant uint &k [[buffer(6)]], {args}uint i [[thread_position_in_grid]]) {{ {body} }}",
                                 "kernel")
        return self.c.compute_pipeline_linked(kernel, linked), tables

    def run(self, pipeline, entries, expected, k=0):
        """entries: the functions of each table; expected(i, v[i], k)."""
        pid, slots = pipeline
        self.runs.append((pid, [(b, self.c.function_table(pid, e)) for b, e in zip(slots, entries)], k))
        self.expected += [expected(i, v, k) for i, v in enumerate(self.v)]

    def done(self):
        c = self.c
        out = c.buffer(u32s([0xdeadbeef] * len(self.expected)))
        v = c.buffer(u32s(self.v))
        ks = c.buffer(b"".join(u32s([k]).ljust(256, b"\0") for _, _, k in self.runs))
        cmds = [wire.cs_begin()]
        for r, (pid, tables, _) in enumerate(self.runs):
            cmds += [wire.cs_pipeline(pid), wire.cs_buffer(0, out, 4 * N * r), wire.cs_buffer(5, v),
                     wire.cs_buffer(6, ks, 256 * r), *(wire.cs_vft(b, t) for b, t in tables),
                     wire.dispatch_threads((N, 1, 1), (64, 1, 1))]
        c.commit(*cmds, wire.cs_end())
        check_u32(c, "words", out, u32s(self.expected))
        return c


ST_SOURCE = """
[[stitchable]] int st_add(int a, int b) { return a + b; }
[[stitchable]] int st_mul(int a, int b) { return a * b; }
static __attribute__((noinline)) int st_helper(int a, int b) {
    for (int i = 0; i < (b & 3); i++) a = a * 5 + b;
    return a;
}
[[stitchable]] int st_loop(int a, int b) { return st_helper(a, b) - 1; }
"""
ST_COMBO = "[[visible]] int combo(int x, int y) { return (x + y) * y; }\n"
ST_LOOP = """[[visible]] int combo_loop(int x, int y) {
    int a = x * y;
    for (int i = 0; i < (y & 3); i++) a = a * 5 + y;
    return a - 1 + x;
}
"""


def st_kernel(name, index):
    return f"""
kernel void {name}(device int *a [[buffer(0)]], visible_function_table<int(int, int)> t [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {{ a[i] = t[{index}](a[i], 7 + int(i & 3)); }}
"""


def combo(x, y):
    return (x + y) * y


def combo_loop(x, y):
    a = x * y
    for _ in range(y & 3):
        a = a * 5 + y
    return a - 1 + x


def stitched_case(name, about, graphs, kernels):
    """kernels: [(library builder, source, function name, functions linked in order, expected(i, x, y))]."""
    c = Case(name, "function_tables", about)
    fns = library(c, stitched(ST_SOURCE, graphs), [(g, "visible", {"combo": ST_COMBO, "combo_loop": ST_LOOP}[g]) for g in graphs])
    by_name = dict(zip(graphs, fns))
    start = [i * 37 - 1000 for i in range(N)]
    cmds, checks = [wire.cs_begin()], []
    for lib, source, kernel, linked, expected in kernels:
        ks, = library(c, lib(), [(kernel, "kernel", source)])
        linked = [by_name[g] for g in linked]
        pid = c.compute_pipeline_linked(ks, linked)
        table = c.function_table(pid, linked)
        a = c.buffer(u32s(start))
        cmds += [wire.cs_pipeline(pid), wire.cs_buffer(0, a), wire.cs_vft(1, table),
                 wire.dispatch_threads((N, 1, 1), (64, 1, 1))]
        checks.append((kernel, a, u32s([expected(i, x, 7 + (i & 3)) for i, x in enumerate(start)])))
    c.commit(*cmds, wire.cs_end())
    for check in checks:
        check_u32(c, *check)
    return c


COMBO = {"combo": [("st_add", (0, 1)), ("st_mul", (2, 1))]}
MANY = {**COMBO, "combo_loop": [("st_mul", (0, 1)), ("st_loop", (2, 1)), ("st_add", (3, 0))]}


def stitched_one():
    source = st_kernel("st_call", 0)
    return stitched_case("ftab_stitched", "a kernel calls a function stitched from a graph through a table; its own module "
                         "defines the function already, as the simulator links it", COMBO,
                         [(lambda: prelinked(source, ST_COMBO), source, "st_call", ["combo"], lambda i, x, y: combo(x, y))])


def stitched_many():
    either = lambda i, x, y: (combo_loop if i & 1 else combo)(x, y)  # noqa: E731
    inside, apart = st_kernel("st_inside", "i & 1u"), st_kernel("st_apart", "i & 1u")
    swapped = st_kernel("st_swapped", "(i & 1u) ^ 1u")
    return stitched_case("ftab_stitched_many", "two stitched functions of one library, one of them calling a private helper "
                         "with a loop; linked by a kernel whose module defines both, one that defines one, and one that "
                         "defines neither", MANY, [
                             (lambda: prelinked(inside, ST_COMBO + ST_LOOP), inside, "st_inside", ["combo", "combo_loop"], either),
                             (lambda: C.compile_metal(C.PRELUDE + apart), apart, "st_apart", ["combo", "combo_loop"], either),
                             (lambda: prelinked(swapped, ST_LOOP), swapped, "st_swapped", ["combo_loop", "combo"], either)])


def constant_index():
    ks = Kernels("ftab_constant_index", "two functions and one index for every thread, a constant or a buffer's word: the "
                 "constant program compares the entry with the functions' addresses; each table in both orders")
    f = ks.functions(sources(2))
    first = ks.pipeline("o[i] = t0[0](v[i]);", [1], f)
    both = ks.pipeline("o[i] = t0[1](v[i]) ^ t0[0](i);", [3], f)
    word = ks.pipeline("o[i] = t0[k](v[i]);", [2], f)
    for order in ((0, 1), (1, 0)):
        g = [vf(j) for j in order]
        e = [[f[j] for j in order]]
        ks.run(first, e, lambda i, v, k, g=g: g[0](v))
        ks.run(both, e, lambda i, v, k, g=g: (g[1](v) & M32) ^ g[0](i))
        for k in (0, 1):
            ks.run(word, e, lambda i, v, k, g=g: g[k](v), k)
    return ks.done()


def constant_six():
    ks = Kernels("ftab_constant_six", "six functions, which lie before main, called with a constant index, a buffer's "
                 "and each thread's")
    f, order = ks.functions(sources(6)), (3, 5, 0, 2, 4, 1)
    e = [[f[j] for j in order]]
    ks.run(ks.pipeline("o[i] = t0[4](v[i]);", [1], f), e, lambda i, v, k: vf(order[4])(v))
    word = ks.pipeline("o[i] = t0[k](v[i]) + t0[(i + k) % 6](i);", [2], f)
    for k in (1, 5):
        ks.run(word, e, lambda i, v, k: vf(order[k])(v) + vf(order[(i + k) % 6])(i), k)
    return ks.done()


def tables():
    ks = Kernels("ftab_tables", "three tables of three functions in one kernel, indexed by each thread and by constants; "
                 "two tables with constant indices")
    f = ks.functions(sources(3))
    three = ks.pipeline("o[i] = t0[i % 3](v[i]) + t1[1](i) * t2[(i >> 2) % 3](i + 1);", [1, 3, 7], f)
    two = ks.pipeline("o[i] = t0[0](v[i]) + (t1[1](i) ^ v[i]);", [4, 2], f)
    a, b, d = (0, 1, 2), (2, 0, 1), (1, 2, 0)
    ks.run(three, [[f[j] for j in o] for o in (a, b, d)],
           lambda i, v, k: vf(a[i % 3])(v) + vf(b[1])(i) * vf(d[(i >> 2) % 3])(i + 1))
    ks.run(three, [[f[j] for j in o] for o in (d, a, b)],
           lambda i, v, k: vf(d[i % 3])(v) + vf(a[1])(i) * vf(b[(i >> 2) % 3])(i + 1))
    ks.run(two, [[f[j] for j in o] for o in (b, d)], lambda i, v, k: vf(b[0])(v) + ((vf(d[1])(i) & M32) ^ v))
    return ks.done()


def tables_folded():
    ks = Kernels("ftab_tables_folded", "two tables and one function, which the compiler inlines; two tables of two "
                 "functions of which the kernel uses the second")
    f = ks.functions(sources(2))
    ks.run(ks.pipeline("o[i] = t0[0](v[i]) + t1[0](i);", [1, 3], f[:1]), [f[:1], f[:1]], lambda i, v, k: vf(0)(v) + vf(0)(i))
    ks.run(ks.pipeline("o[i] = t1[i & 1](v[i]);", [1, 3], f), [f, f[::-1]], lambda i, v, k: vf(1 - (i & 1))(v))
    return ks.done()


def called():
    ks = Kernels("ftab_called", "functions the compiler may not inline: one, and two with a constant and a thread's index")
    f = ks.functions(sources(2, "__attribute__((noinline))"))
    ks.run(ks.pipeline("o[i] = t0[0](v[i]);", [1], f[:1]), [f[:1]], lambda i, v, k: vf(0)(v))
    ks.run(ks.pipeline("o[i] = t0[0](v[i]);", [1], f), [f[::-1]], lambda i, v, k: vf(1)(v))
    ks.run(ks.pipeline("o[i] = t0[i & 1](v[i]);", [1], f), [f], lambda i, v, k: vf(i & 1)(v))
    return ks.done()


# A function that calls a helper which calls another: each keeps its return state and live registers on the stack.
DEEP = """
static __attribute__((noinline)) uint inner(uint a, uint b) {
    for (uint i = 0; i < (b & 3u); i++) a = a * 5u + b;
    return a;
}
static __attribute__((noinline)) uint outer(uint a, uint b) {
    uint r = a;
    for (uint i = 0; i < (a & 7u); i++) r ^= inner(r + i, b);
    return r;
}
[[visible]] uint @FN@(uint x) { return outer(x, %du) + outer(x + %du, x) * x; }"""


def deep(k):
    def inner(a, b):
        for _ in range(b & 3):
            a = a * 5 + b
        return a & M32

    def outer(a, b):
        a, r = a & M32, a & M32
        for i in range(a & 7):
            r ^= inner(r + i, b)
        return r
    return lambda x: outer(x, k + 1) + outer(x + k, x) * x


def deep_sources(count):
    return [DEEP % (k + 1, k) for k in range(count)]


def stack():
    ks = Kernels("ftab_stack", "functions that call a helper which calls another: one, two and six of them, the six by each "
                 "thread's index and by one")
    f, order = ks.functions(deep_sources(6)), (2, 5, 1, 4, 0, 3)
    ks.run(ks.pipeline("o[i] = t0[0](v[i]);", [1], f[:1]), [f[:1]], lambda i, v, k: deep(0)(v))
    ks.run(ks.pipeline("o[i] = t0[i & 1](v[i]);", [1], f[:2]), [f[1::-1]], lambda i, v, k: deep(1 - (i & 1))(v))
    e = [[f[j] for j in order]]
    ks.run(ks.pipeline("o[i] = t0[i % 6](v[i]);", [1], f), e, lambda i, v, k: deep(order[i % 6])(v))
    ks.run(ks.pipeline("o[i] = t0[k](v[i]) ^ v[i];", [1], f), e, lambda i, v, k: (deep(order[k])(v) & M32) ^ v, 4)
    return ks.done()


INSTRUCTIONS = [
    # selects and compares of float, half, int, short and char
    """[[visible]] uint @FN@(uint x) {
    float f = float(x & 15u); half h = half(f); short s = short(x >> 7); char b = char(x >> 3);
    uint r = uint(f > 7.0f ? f * 2.0f : f + 1.0f);
    r = r * 31u + uint(h < 4.0h ? h : 20.0h - h);
    r = r * 31u + uint(int(s > 100 ? short(s >> 3) : short(-7)) & 0xffff);
    r = r * 31u + uint(int(b < 0 ? b : char(5)) & 0xff);
    return r * 31u + (int(x) < 0 ? x >> 5 : x + 9u);
}""",
    """[[visible]] uint @FN@(uint x) { return popcount(x) + clz(x) * 64u + ctz(x) * 4096u + (reverse_bits(x) & 0xfff00000u); }""",
    # 64-bit products, sums and differences
    """[[visible]] uint @FN@(uint x) {
    ulong a = ulong(x) * 0x100000003ul - 5ul; ulong b = a * ulong(x | 1u) + (a >> 7);
    return uint(b >> 13) ^ uint(a) ^ uint((b - a) >> 32);
}""",
    # float functions, each against its own identity
    """[[visible]] uint @FN@(uint x) {
    float f = float((x & 31u) + 1u);
    uint r = uint(rint(f * 0.5f)) << 4;
    r |= fabs(exp2(log2(f)) - f) < f * 1e-3f ? 1u : 0u;
    r |= fabs(rsqrt(f) * rsqrt(f) * f - 1.0f) < 1e-3f ? 2u : 0u;
    r |= fabs(sin(f) * sin(f) + cos(f) * cos(f) - 1.0f) < 1e-3f ? 4u : 0u;
    return r | (fabs(pow(f, 2.5f) * rsqrt(f) - f * f) < f * f * 1e-3f ? 8u : 0u);
}"""]


def signed(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def instruction_results(j, x):
    if j == 0:
        f, s, b = x & 15, signed(x >> 7, 16), signed(x >> 3, 8)
        r = f * 2 if f > 7 else f + 1
        r = r * 31 + (f if f < 4 else 20 - f)
        r = r * 31 + ((s >> 3 if s > 100 else -7) & 0xffff)
        r = r * 31 + ((b if b < 0 else 5) & 0xff)
        return r * 31 + (x >> 5 if x >> 31 else x + 9)
    if j == 1:
        clz = 32 - x.bit_length()
        ctz = (x & -x).bit_length() - 1 if x else 32
        return x.bit_count() + clz * 64 + ctz * 4096 + (int(f"{x:032b}"[::-1], 2) & 0xfff00000)
    if j == 2:
        m = (1 << 64) - 1
        a = (x * 0x100000003 - 5) & m
        b = (a * (x | 1) + (a >> 7)) & m
        return (b >> 13) ^ a ^ (((b - a) & m) >> 32)
    f = (x & 31) + 1
    return round(f / 2) << 4 | 15  # round() takes a half to even, as rint does


def instructions():
    ks = Kernels("ftab_instructions", "linked functions of selects and compares in every width, bit counts, 64-bit integers "
                 "and float functions, called by each thread's index and by one index")
    f = ks.functions(INSTRUCTIONS)
    ks.run(ks.pipeline("o[i] = t0[i & 3](v[i]);", [1], f), [f], lambda i, v, k: instruction_results(i & 3, v))
    word = ks.pipeline("o[i] = t0[k](v[i]);", [1], f[:3])
    for k in range(3):
        ks.run(word, [f[:3]], lambda i, v, k: instruction_results(k, v), k)
    ks.run(ks.pipeline("o[i] = t0[0](v[i]);", [1], f[3:]), [f[3:]], lambda i, v, k: instruction_results(3, v))
    return ks.done()


# Fragment ---------------------------------------------------------------------------------------------------------

V = "struct V { float4 pos [[position]]; };\n"


class Draws:
    """One pass of rectangles, each with a pipeline, tables and fragment buffers of its own."""

    RECTS = [(2, 2, 30, 30), (34, 2, 62, 30), (2, 34, 30, 62), (34, 34, 62, 62)]

    def __init__(self, name, about):
        self.c = Case(name, "function_tables", about)
        self.vs = self.c.function(C.VS_POS, "vertex")
        self.draws = []

    def functions(self, texts):
        return [self.c.function(s, "visible", wire_ok=True) for s in texts]

    def pipeline(self, body, linked, result="float4", argument="float2", tables=(1,), extra=""):
        args = "".join(f", visible_function_table<{result}({argument})> t{j} [[buffer({b})]]" for j, b in enumerate(tables))
        fs = self.c.function(f"{V}fragment float4 @FN@(V in [[stage_in]]{args}{extra}) {{ {body} }}", "fragment")
        return self.c.pipeline(self.vs, fs, [FMT], fragment_linked=linked), tables

    def draw(self, pipeline, entries, colour, buffers=()):
        """entries: the functions of each table; colour(x, y); buffers: [(index, bytes or the buffer)]."""
        pid, slots = pipeline
        bound = [wire.re_vft(b, self.c.function_table(pid, e, stage=FRAGMENT)) for b, e in zip(slots, entries)]
        bound += [wire.buffer(FRAGMENT, i, data if isinstance(data, int) else self.c.buffer(data)) for i, data in buffers]
        self.draws.append((pid, bound, colour))

    def done(self):
        c, rects = self.c, self.RECTS[:len(self.draws)]
        t = c.texture(FMT)
        vb = c.buffer(clip_positions([p for r in rects for p in ref.rect_tris(*r)], c.w, c.h))
        cmds, img = [], Image(c.w, c.h, CLEAR)
        for i, (pid, bound, colour) in enumerate(self.draws):
            cmds += [wire.pipeline(pid), wire.buffer(VERTEX, 0, vb), *bound, wire.draw(TRIANGLE, 6 * i, 6)]
            ref.fill_rect(img, *rects[i], colour)
        c.commit(target_pass(t, c.w, c.h), cmds, wire.end())
        c.check("color", t, FMT, img)
        return c


FOLDED = "[[visible]] float4 @FN@(uint2 p) { return float4(float(p.x * 4u), float(p.y * 3u), 0.0f, 255.0f) / 255.0f; }"
ON_PIXEL = "uint2 p = uint2(in.pos.xy); "


def fragment_folded():
    d = Draws("ftab_fragment_folded", "a fragment with one linked function, which the compiler inlines: nothing reads the "
              "table; alone, and beside constant and device buffers on both sides of it")
    f = d.functions([FOLDED])
    alone = d.pipeline(ON_PIXEL + "return t0[0](p);", f, argument="uint2", tables=(0,))
    beside = d.pipeline(ON_PIXEL + "return t0[0](p) * c + float4(0, 0, float(w[p.y & 7u]) / 255.0f, 0);", f,
                        argument="uint2", tables=(2,),
                        extra=", constant float4 &c [[buffer(1)]], const device uint *w [[buffer(3)]]")
    d.draw(alone, [f], lambda x, y: (x * 4 / 255, y * 3 / 255, 0.0, 1.0))
    d.draw(beside, [f], lambda x, y: (x * 4 / 255, 0.0, (y & 7) * 30 / 255, 1.0),
           [(1, f32(1.0, 0.0, 1.0, 1.0)), (3, u32s([30 * i for i in range(8)]))])
    return d.done()


RED, BLUE = (1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)
COLOURS = ["[[visible]] float4 @FN@(float2 p) { return float4(1, 0, 0, 1); }",
           "[[visible]] float4 @FN@(float2 p) { return float4(0, 0, 1, 1); }"]


def fragment_select():
    d = Draws("ftab_fragment_select", "a fragment with two linked functions, whose colours it selects: by the pixel, by a "
              "constant and by a buffer's word; each table's entries decide the colour")
    f = d.functions(COLOURS)
    pixel = d.pipeline("return t0[(uint(in.pos.x) & 4u) ? 1 : 0](in.pos.xy);", f)
    constant = d.pipeline("return t0[1](in.pos.xy);", f)
    word = d.pipeline("return t0[k](in.pos.xy);", f, extra=", constant uint &k [[buffer(0)]]")
    d.draw(pixel, [f], lambda x, y: BLUE if x & 4 else RED)
    d.draw(pixel, [f[::-1]], lambda x, y: RED if x & 4 else BLUE)
    d.draw(constant, [f[::-1]], lambda x, y: RED)
    d.draw(word, [f], lambda x, y: BLUE, [(0, u32s([1]))])
    return d.done()


BYTE = "[[visible]] uint @FN@(uint x) { return (x * %du + %du) & 255u; }"


def byte(j):
    return lambda x: x * (2 * j + 3) + 40 * j & 255


def bytes_of(count):
    return [BYTE % (2 * j + 3, 40 * j) for j in range(count)]


def fragment_six():
    d = Draws("ftab_fragment_six", "a fragment with six linked functions, which lie before its main: called by the pixel's "
              "index and by a buffer's")
    f, order = d.functions(bytes_of(6)), (4, 2, 0, 5, 1, 3)
    pixel = d.pipeline(ON_PIXEL + "return float4(float(t0[(p.x + p.y * 2u) % 6u](p.x)), float(t0[p.y % 6u](p.y)), 0.0f, "
                       "255.0f) / 255.0f;", f, "uint", "uint")
    word = d.pipeline(ON_PIXEL + "return float4(0.0f, float(t0[k](p.x + p.y)), float(t0[(k + 1u) % 6u](p.x)), 255.0f) / 255.0f;",
                      f, "uint", "uint", extra=", constant uint &k [[buffer(0)]]")
    e = [[f[j] for j in order]]
    d.draw(pixel, e, lambda x, y: (byte(order[(x + y * 2) % 6])(x) / 255, byte(order[y % 6])(y) / 255, 0.0, 1.0))
    d.draw(word, e, lambda x, y: (0.0, byte(order[2])(x + y) / 255, byte(order[3])(x) / 255, 1.0), [(0, u32s([2]))])
    d.draw(word, e, lambda x, y: (0.0, byte(order[5])(x + y) / 255, byte(order[0])(x) / 255, 1.0), [(0, u32s([5]))])
    return d.done()


def fragment_stack():
    d = Draws("ftab_fragment_stack", "a fragment with functions that call a helper which calls another: one, two and six")
    f, order = d.functions(deep_sources(6)), (2, 5, 1, 4, 0, 3)
    body = ON_PIXEL + "uint r = t0[%s](p.x + p.y * 64u); return float4(uint4(r, r >> 8, r >> 16, 255u) & 255u) / 255.0f;"

    def colour(k, x, y):
        r = deep(k)(x + y * 64) & M32
        return (r & 255) / 255, (r >> 8 & 255) / 255, (r >> 16 & 255) / 255, 1.0

    d.draw(d.pipeline(body % "0", f[:1], "uint", "uint"), [f[:1]], lambda x, y: colour(0, x, y))
    d.draw(d.pipeline(body % "p.x & 1u", f[:2], "uint", "uint"), [f[1::-1]], lambda x, y: colour(1 - (x & 1), x, y))
    d.draw(d.pipeline(body % "(p.x + p.y) % 6u", f, "uint", "uint"), [[f[j] for j in order]],
           lambda x, y: colour(order[(x + y) % 6], x, y))
    return d.done()


def fragment_tables():
    d = Draws("ftab_fragment_tables", "a fragment with two and with three tables, their entries in different orders, beside a "
              "buffer between them; six functions behind two tables")
    f = d.functions(bytes_of(6))
    two = d.pipeline(ON_PIXEL + "return float4(float(t0[(p.x >> 2) & 1u](p.x)), float(t1[(p.y >> 1) & 1u](p.y)), k, 255.0f) / "
                     "255.0f;", f[:2], "uint", "uint", (0, 4), ", constant float &k [[buffer(2)]]")
    three = d.pipeline(ON_PIXEL + "return float4(float(t0[p.x % 3u](p.x)), float(t1[p.y % 3u](p.y)), float(t2[2](p.x + p.y)), "
                       "255.0f) / 255.0f;", f[:3], "uint", "uint", (1, 4, 6))
    many = d.pipeline(ON_PIXEL + "return float4(float(t0[p.x % 6u](p.x)), float(t1[p.y % 6u](p.y)), 0.0f, 255.0f) / 255.0f;",
                      f, "uint", "uint", (3, 1))
    d.draw(two, [f[:2], f[1::-1]], lambda x, y: (byte(x >> 2 & 1)(x) / 255, byte(1 - (y >> 1 & 1))(y) / 255, 77 / 255, 1.0),
           [(2, f32(77.0))])
    a, b, e = (0, 1, 2), (2, 0, 1), (1, 2, 0)
    d.draw(three, [[f[j] for j in o] for o in (a, b, e)],
           lambda x, y: (byte(a[x % 3])(x) / 255, byte(b[y % 3])(y) / 255, byte(e[2])(x + y) / 255, 1.0))
    d.draw(three, [[f[j] for j in o] for o in (e, a, b)],
           lambda x, y: (byte(e[x % 3])(x) / 255, byte(a[y % 3])(y) / 255, byte(b[2])(x + y) / 255, 1.0))
    s, r = (4, 2, 0, 5, 1, 3), (1, 0, 3, 2, 5, 4)
    d.draw(many, [[f[j] for j in o] for o in (s, r)],
           lambda x, y: (byte(s[x % 6])(x) / 255, byte(r[y % 6])(y) / 255, 0.0, 1.0))
    return d.done()


def fragment_tables_folded():
    d = Draws("ftab_fragment_tables_folded", "a fragment with two tables and one linked function, which the compiler inlines "
              "twice; one with two tables of two functions that uses the second alone")
    f = d.functions(bytes_of(2))
    one = d.pipeline(ON_PIXEL + "return float4(float(t0[0](p.x)), float(t1[0](p.y)), 0.0f, 255.0f) / 255.0f;", f[:1], "uint",
                     "uint", (0, 2))
    second = d.pipeline(ON_PIXEL + "return float4(float(t1[p.x & 1u](p.x)), 0.0f, 0.0f, 255.0f) / 255.0f;", f, "uint", "uint", (0, 2))
    d.draw(one, [f[:1], f[:1]], lambda x, y: (byte(0)(x) / 255, byte(0)(y) / 255, 0.0, 1.0))
    d.draw(second, [f, f[::-1]], lambda x, y: (byte(1 - (x & 1))(x) / 255, 0.0, 0.0, 1.0))
    return d.done()


def fragment_stores():
    d = Draws("ftab_fragment_stores", "a fragment stores what its linked functions return to a buffer, a word a pixel, and draws it: "
              "two functions by the pixel's index, six by the pixel's and by a buffer's")
    f, order, out = d.functions(bytes_of(6)), (4, 2, 0, 5, 1, 3), d.c.buffer(bytes(4 * 64 * 64))
    store = "o[p.y * 64u + p.x] = v + 256u; return float4(float(v), 0.0f, 255.0f, 255.0f) / 255.0f;"
    extra = ", device uint *o [[buffer(3)]], constant uint &k [[buffer(0)]]"
    two = d.pipeline(ON_PIXEL + "uint v = t0[(p.x + p.y) & 1u](p.x); " + store, f[:2], "uint", "uint", extra=extra)
    six = d.pipeline(ON_PIXEL + "uint v = t0[(p.x + p.y * 2u) % 6u](p.y); " + store, f, "uint", "uint", extra=extra)
    word = d.pipeline(ON_PIXEL + "uint v = t0[k](p.x + p.y); " + store, f, "uint", "uint", extra=extra)
    entries, words = [[f[j] for j in order]], [0] * 4096
    for pipe, tables, value in ((two, [f[1::-1]], lambda x, y: byte(1 - (x + y & 1))(x)),
                                (six, entries, lambda x, y: byte(order[(x + y * 2) % 6])(y)),
                                (word, entries, lambda x, y: byte(order[3])(x + y))):
        x0, y0, x1, y1 = Draws.RECTS[len(d.draws)]
        for y in range(y0, y1):
            for x in range(x0, x1):
                words[64 * y + x] = value(x, y) + 256
        d.draw(pipe, tables, lambda x, y, value=value: (value(x, y) / 255, 0.0, 1.0, 1.0), [(3, out), (0, u32s([3]))])
    c = d.done()
    check_u32(c, "stored", out, u32s(words))
    return c


DISCARD = ["[[visible]] float4 @FN@(uint2 p) { return float4(float(p.x * 4u), float(p.y * 3u), 0.0f, 255.0f) / 255.0f; }",
           "[[visible]] float4 @FN@(uint2 p) { if ((p.x ^ p.y) & 1u) discard_fragment(); "
           "return float4(0.0f, float(p.x * 4u), float(p.y * 3u), 255.0f) / 255.0f; }"]


def fragment_discard():
    d = Draws("ftab_fragment_discard", "a fragment with two linked functions, one of which drops every other pixel: called by the pixel's index, with "
              "the table's entries in both orders, and by a buffer's word")
    f = d.functions(DISCARD)
    pixel = d.pipeline(ON_PIXEL + "return t0[(p.x >> 2) & 1u](p);", f, argument="uint2")
    word = d.pipeline(ON_PIXEL + "return t0[k](p);", f, argument="uint2", extra=", constant uint &k [[buffer(0)]]")

    def colour(drops, x, y):
        if not drops:
            return x * 4 / 255, y * 3 / 255, 0.0, 1.0
        return CLEAR if (x ^ y) & 1 else (0.0, x * 4 / 255, y * 3 / 255, 1.0)

    d.draw(pixel, [f], lambda x, y: colour(x >> 2 & 1, x, y))
    d.draw(pixel, [f[::-1]], lambda x, y: colour(not x >> 2 & 1, x, y))
    d.draw(word, [f], lambda x, y: colour(1, x, y), [(0, u32s([1]))])
    d.draw(word, [f], lambda x, y: colour(0, x, y), [(0, u32s([0]))])
    return d.done()


CASES = [stitched_one, stitched_many, constant_index, constant_six, tables, tables_folded, called, stack, instructions,
         fragment_folded, fragment_select, fragment_six, fragment_stack, fragment_tables, fragment_tables_folded,
         fragment_stores, fragment_discard]

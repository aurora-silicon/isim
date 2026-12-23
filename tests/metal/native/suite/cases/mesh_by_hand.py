"""What an object stage made of a kernel asks of the hardware, written out in Metal: a compute encoder runs the object
threadgroups and leaves for each an entry in a buffer (the grid it asks for, then its payload), and one mesh draw without an
object function runs (most children, object threadgroups, 1) mesh threadgroups. Each finds its object threadgroup by y and
its place in that one's grid by x; those past the grid draw nothing. The driver does the same for Metal's object functions
on a chip whose kernel offers no object stage, so a case that fails here says which part of it the chip does otherwise.

In neither set: these run by --family mesh_by_hand, before that stage exists or when it fails."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_shapes import mesh_pipe
import wire

UINT = "RGBA8Uint"
HEADER = 16     # an entry: the grid's three counts and a spare word, then the payload
# The record begins with the draw's own grid, as drawMeshThreadgroupsWithIndirectBuffer reads it.
HEAD = """
struct Head { atomic_uint most; uint tasks; uint one; uint spare; };
struct Setup { uint stride; uint words; uint column; uint tag; };
"""
OBJECT = HEAD + """
kernel void @FN@(constant uint4 *counts [[buffer(0)]], device uchar *entries [[buffer(1)]], device Head &head [[buffer(2)]],
                 constant Setup &s [[buffer(3)]], uint t [[thread_index_in_threadgroup]],
                 uint3 n [[threads_per_threadgroup]], uint3 g [[threadgroup_position_in_grid]]%(args)s) {
    device uint *e = (device uint *)(entries + s.stride * g.x);
    uint4 want = counts[g.x];
    %(before)s
    if (t == n.x * n.y * n.z - 1) { e[4] = s.column * g.x; e[5] = s.tag + want.w; }
    for (uint i = t; i < s.words; i += n.x * n.y * n.z) e[6 + i] = 7 * i + g.x;
    if (t == 0) {
        e[0] = want.x; e[1] = want.y; e[2] = want.z; e[3] = 0;
        atomic_fetch_max_explicit(&head.most, want.x * want.y * want.z, memory_order_relaxed);
    }
}
"""
# The mesh function gets the entries' address as two words, as a driver hands it over in uniform registers. It finds its
# object threadgroup's entry, the grid that one asked for and its own position there.
MESH = HEAD + """
struct V { float4 pos [[position]]; };
struct P { uint4 cell [[flat]]; };
using M = mesh<V, P, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, constant uint2 &address [[buffer(0)]], constant Setup &s [[buffer(1)]],
                   uint t [[thread_index_in_threadgroup]], uint3 wg [[threadgroup_position_in_grid]]%(args)s) {
    const device uchar *entries = reinterpret_cast<const device uchar *>(as_type<ulong>(address));
    const device uint *e = (const device uint *)(entries + s.stride * wg.y);
    uint3 of = uint3(e[0], e[1], e[2]);
    if (wg.x >= of.x * of.y * of.z) { if (t == 0) m.set_primitive_count(0); return; }
    uint3 at = uint3(wg.x %% of.x, wg.x / of.x %% of.y, wg.x / (of.x * of.y));
    uint2 low, size; uint4 cell;
    %(place)s
    if (t < 4) {
        float2 p = float2(low + size * uint2(t & 1, t >> 1)) / float2(%(w)d.0, %(h)d.0);
        V v; v.pos = float4(2.0 * p.x - 1.0, 1.0 - 2.0 * p.y, 0.0, 1.0); m.set_vertex(t, v);
    }
    if (t < 2) {
        P p; p.cell = cell; m.set_primitive(t, p);
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
    }
    if (t == 0) m.set_primitive_count(2);
}
"""
FS = """
struct P { uint4 cell [[flat]]; };
struct F { P p; };
fragment uint4 @FN@(F in [[stage_in]]) { return in.p.cell; }
"""
# As mesh_objects: a cell of 8 x 4 pixels for each mesh threadgroup, columns x, rows y + 4 z, in its position's colour.
CELLS = """low = uint2(8 * (at.x + e[4]), 4 * (at.y + 4 * at.z)); size = uint2(8, 4);
    cell = uint4(at + 1, e[5]);"""
# A pixel for each, at (place in the grid, object threadgroup).
PIXELS = "low = wg.xy; size = uint2(1); cell = uint4(wg.x & 255, wg.x >> 8, wg.y & 255, 1 + (wg.y >> 8));"
# A pixel for each, row by row, 8 to an object threadgroup.
ROWS = """uint k = 8 * wg.y + wg.x; low = uint2(k % 1024, k / 1024); size = uint2(1);
    cell = uint4(wg.x + 1, wg.y & 255, wg.y >> 8, 1);"""
GRIDS = [(2, 3, 4), (4, 2, 3)]


class Record:
    """One draw's record and entries, and the kernel dispatch that fills them."""

    def __init__(self, c, kernel, counts, words=0, size=(4, 1, 1), indirect=False, memory=0):
        self.kernel, self.tasks, self.size, self.memory = kernel, len(counts), size, memory
        stride = (HEADER + 8 + 4 * words + 15) & ~15
        self.setup = u32(stride, words, 4, 100)
        self.counts = c.buffer(b"".join(u32(*(tuple(n) + (0,))[:4]) for n in counts))
        # what no object threadgroup wrote must not pass for an entry: these bytes would ask for a grid
        self.entries = c.buffer(b"\xa5" * (stride * self.tasks))
        self.head = c.buffer(u32(0, self.tasks, 1, 0))
        self.grid = c.buffer(u32(self.tasks, 1, 1, 0)) if indirect else None
        self.address = c.buffer(bytes(16))
        c.patch(self.address, 0, self.entries)

    def fill(self):
        ops = [wire.cs_pipeline(self.kernel), wire.cs_buffer(0, self.counts), wire.cs_buffer(1, self.entries),
               wire.cs_buffer(2, self.head), wire.cs_bytes(3, self.setup)]
        if self.memory:
            ops.append(wire.cs_tgmem(0, self.memory))
        return ops + [wire.dispatch_indirect(self.grid, 0, self.size) if self.grid
                      else wire.dispatch_threadgroups((self.tasks, 1, 1), self.size)]

    def draw(self, pipe):
        return [wire.pipeline(pipe), wire.mesh_buffer(wire.MESH_STAGE, 0, self.address),
                wire.mesh_bytes(wire.MESH_STAGE, 1, self.setup),
                wire.draw_mesh_indirect(self.head, 0, (1, 1, 1), (4, 1, 1))]


def kernel(c, args="", before=""):
    return c.compute_pipeline(c.function(OBJECT % dict(args=args, before=before), "kernel"))


def pipe(c, place, w=64, h=64, args=""):
    source = MESH % dict(args=args, place=place, w=w, h=h)
    return mesh_pipe(c, c.function(source, "mesh"), c.function(FS, "fragment"), [UINT], threads=(0, 4))


def draw(c, records, body, w=64, h=64, timed=None):
    """The kernels of `records` in one encoder, then the pass of `body`."""
    t = c.texture(UINT, w, h)
    c.commit(wire.touch(*[r.entries for r in records]), wire.cs_begin(), [r.fill() for r in records], wire.cs_end(),
             target_pass(t, w, h, clear=(0, 0, 0, 0)), body, wire.end(), timed=timed)
    return t


def cells(img, k, n, tag):
    for z in range(n[2]):
        for y in range(n[1]):
            for x in range(n[0]):
                x0, y0 = 8 * (x + 4 * k), 4 * (y + 4 * z)
                ref.fill_rect(img, x0, y0, x0 + 8, y0 + 4, (x + 1, y + 1, z + 1, tag))


def grids(name, about, args="", before="", place=CELLS, **more):
    """Two object threadgroups that ask for the grids of mesh_objects and give each its column and tag."""
    def make():
        c = Case(f"mesh_by_hand_{name}", "modern", about)
        r = Record(c, kernel(c, args, before), [(*n, k) for k, n in enumerate(GRIDS)], **more)
        t = draw(c, [r], r.draw(pipe(c, place)))
        img = Image(64, 64, (0, 0, 0, 0))
        for k, n in enumerate(GRIDS):
            cells(img, k, n, 100 + k)
        c.check("color", t, UINT, img)
        return c
    make.__name__ = name
    return make


def uneven():
    c = Case("mesh_by_hand_uneven", "modern", "twelve object threadgroups ask for 3, 0, 8, 1, 0, 0, 5, 7, 0, 2, 8 and 0 mesh "
             "threadgroups: the ones past a count draw nothing; the colour holds [[threadgroups_per_grid]], which the GPU wrote")
    counts = [3, 0, 8, 1, 0, 0, 5, 7, 0, 2, 8, 0]
    r = Record(c, kernel(c), [(n, 1, 1) for n in counts])
    p = pipe(c, "low = uint2(8 * wg.x, 5 * wg.y); size = uint2(8, 5); cell = uint4(wg.x + 1, wg.y + 1, all_.x, all_.y);",
             args=", uint3 all_ [[threadgroups_per_grid]]")
    t = draw(c, [r], r.draw(p))
    img = Image(64, 64, (0, 0, 0, 0))
    for y, n in enumerate(counts):
        for x in range(n):
            ref.fill_rect(img, 8 * x, 5 * y, 8 * x + 8, 5 * y + 5, (x + 1, y + 1, max(counts), len(counts)))
    c.check("color", t, UINT, img)
    c.check_buffer("record", r.head, 0, u32(max(counts), len(counts), 1), wire.spec(wire.UNSIGNED, 4, 4, 3))
    return c


def none():
    c = Case("mesh_by_hand_none", "modern", "no object threadgroup asks for any: a draw of the grid (0, 4, 1), which draws "
             "nothing, before one that draws")
    k = kernel(c)
    empty, full = Record(c, k, [(0, 0, 0)] * 4), Record(c, k, [(2, 2, 2, 5)])
    p = pipe(c, CELLS)
    t = draw(c, [empty, full], [empty.draw(p), full.draw(p)])
    img = Image(64, 64, (0, 0, 0, 0))
    cells(img, 0, (2, 2, 2), 105)
    c.check("color", t, UINT, img)
    return c


def order():
    c = Case("mesh_by_hand_order", "modern", "a draw of 24 mesh threadgroups, a triangle draw over part of it and a second draw "
             "of 8 over part of that, in one pass: the order of the draws decides each pixel")
    k = kernel(c)
    first, second = Record(c, k, [(2, 3, 4, 1)]), Record(c, k, [(1, 2, 4, 9)])
    p = pipe(c, CELLS)
    vs = c.function("""
struct F { float4 pos [[position]]; };
vertex F @FN@(uint i [[vertex_id]], constant float4 *p [[buffer(0)]]) { return F{p[i]}; }""", "vertex")
    fs = c.function("fragment uint4 @FN@() { return uint4(200, 201, 202, 203); }", "fragment")
    flat = c.pipeline(vs, fs, [UINT])
    corners = c.buffer(C.clip_positions([(0, 0), (12, 0), (0, 32), (12, 0), (12, 32), (0, 32)], 64, 64))
    t = draw(c, [first, second], [first.draw(p), wire.pipeline(flat), wire.buffer(wire.VERTEX, 0, corners),
                                  wire.draw(wire.TRIANGLE, 0, 6), second.draw(p)])
    img = Image(64, 64, (0, 0, 0, 0))
    cells(img, 0, (2, 3, 4), 101)
    ref.fill_rect(img, 0, 0, 12, 32, (200, 201, 202, 203))
    cells(img, 0, (1, 2, 4), 109)
    c.check("color", t, UINT, img)
    return c


def wide():
    c = Case("mesh_by_hand_wide", "modern", "500 object threadgroups that ask for 0 to 1024 mesh threadgroups, 512,000 in the "
             "draw: a pixel each, so that every pixel names the one that drew it; its GPU time is printed")
    counts = [1024 if t == 7 else 37 * t % 1025 for t in range(500)]
    r = Record(c, kernel(c), [(n, 1, 1) for n in counts])
    t = draw(c, [r], r.draw(pipe(c, PIXELS, 1024, 512)), 1024, 512, timed="gpu_time")
    img = Image(1024, 512, (0, 0, 0, 0))
    for y, n in enumerate(counts):
        for x in range(n):
            img.px[1024 * y + x] = (x & 255, x >> 8, y & 255, 1 + (y >> 8))
    c.check("color", t, UINT, img)
    return c


def tall():
    c = Case("mesh_by_hand_tall", "modern", "60,000 object threadgroups that ask for 1 to 8 mesh threadgroups, 480,000 in the "
             "draw: a pixel each; its GPU time is printed")
    r = Record(c, kernel(c), [(t % 8 + 1, 1, 1) for t in range(60000)])
    t = draw(c, [r], r.draw(pipe(c, ROWS, 1024, 512)), 1024, 512, timed="gpu_time")
    img = Image(1024, 512, (0, 0, 0, 0))
    for y in range(60000):
        for x in range(y % 8 + 1):
            img.px[8 * y + x] = (x + 1, y & 255, y >> 8, 1)
    c.check("color", t, UINT, img)
    return c


WORDS = (16384 - 8) // 4
CHECKED = CELLS + """
    uint wrong = 0;
    for (uint i = t; i < s.words; i += 2) wrong += e[6 + i] != 7 * i + wg.y;
    cell.w += min(wrong, 50u);"""
MEMORY = dict(args=", threadgroup uint *a [[threadgroup(0)]]", before="""for (uint i = t; i < 7168; i += n.x) a[i] = 3 * i + 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint bad = 0;
    for (uint i = 0; t == n.x - 1 && i < 7168; i++) bad += a[i] != 3 * i + 1;
    want.w += min(bad, 50u);""")
CASES = [grids("grid", "two object threadgroups of 4 threads launch 2 x 3 x 4 and 4 x 2 x 3 mesh threadgroups"),
         *[grids(f"threads_{n}", f"the same, {n} to an object threadgroup", size=(n, 1, 1)) for n in (1, 2, 3)],
         grids("payload", "the same with a payload of 16,384 bytes, all of whose words the mesh function checks", words=WORDS,
               size=(32, 1, 1), place=CHECKED),
         grids("memory", "the same with 28,672 bytes of threadgroup memory in the object kernel", size=(32, 1, 1), memory=28672,
               **MEMORY),
         grids("indirect", "the same, the grid of the object threadgroups read by the GPU", indirect=True),
         uneven, none, order, wide, tall]

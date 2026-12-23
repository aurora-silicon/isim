"""Stores to device memory a pipeline's recipe has to tell the driver of: through a pointer in an argument buffer, which only the
code of a fragment, vertex or mesh function shows, read by the next pass while the storing one may still run; and to a buffer
nothing but the CPU reads.

Each word is worked out in ROUNDS steps, so a GPU that starts the reading pass without waiting for the stores reads words that are
not there yet. The vertex function of the next pass reads them: its vertex work is all the driver starts early behind a pass that
stores nothing, a kernel would wait in any case. Whether vertex work can overtake vertex or mesh work of the pass before it is not
known, so stores_vertex_* and stores_mesh_* may pass without the wait. A software renderer runs the passes in order and shows the
values alone."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_shapes import mesh_pipe
from formats import DEPTH
import case as C
import wire
from wire import MESH_STAGE, u32

FMT = "BGRA8Unorm"
WORDS = wire.spec(wire.UNSIGNED, 4, 4, 16)
GREEN = (0.0, 1.0, 0.0, 1.0)
ROUNDS, MUL, ADD = 1 << 16, 1664525, 1013904223
READ, WRITE = 1, 2  # MTLResourceUsage

WORK = """
static uint work(uint x, uint rounds) { for (uint i = 0; i < rounds; i++) x = x * 1664525u + 1013904223u; return x; }
struct Args { device uint *out; uint rounds; };
"""
VS_FULL = "\nvertex float4 @FN@(uint vid [[vertex_id]]) { return float4(vid == 1 ? 3 : -1, vid == 2 ? 3 : -1, 0, 1); }\n"
FS_ARGUMENT = WORK + """
fragment float4 @FN@(float4 pos [[position]], constant Args &a [[buffer(0)]]) {
    uint2 p = uint2(pos.xy); uint i = 128 * p.y + p.x;
    a.out[i] = work(i, a.rounds); return float4(0, 1, 0, 1); }
"""
# A cell for each instance, of a colour that needs every one of its 16 words.
VS_CELLS = """
struct V { float4 pos [[position]]; float4 col [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device uint *words [[buffer(0)]]) {
    uint w = 0; for (uint k = 0; k < 16; k++) w ^= words[16 * iid + k];
    float2 at = float2(iid % 32 + ((0x32 >> vid) & 1), iid / 32 + ((0x2c >> vid) & 1)) / 16.0;
    V o; o.pos = float4(at.x - 1.0, 1.0 - at.y, 0, 1); o.col = float4(unpack_unorm4x8_to_float(w).xyz, 1); return o; }
"""
# The same of the texels of a texture 32 wide.
VS_TEXELS = VS_CELLS.replace("const device uint *words [[buffer(0)]]", "texture2d<uint, access::read> words [[texture(0)]]").replace(
    "words[16 * iid + k]", "words.read(uint2((16 * iid + k) % 32, (16 * iid + k) / 32)).x")
FS_COL = """
struct V { float4 pos [[position]]; float4 col [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.col; }
"""
FS_GREEN = "\nfragment float4 @FN@() { return float4(0, 1, 0, 1); }\n"
# The first triangle covers the target; the others are only there to store.
VS_ARGUMENT = WORK + """
vertex float4 @FN@(uint vid [[vertex_id]], constant Args &a [[buffer(0)]]) {
    a.out[vid] = work(vid, a.rounds);
    return vid < 3 ? float4(vid == 1 ? 3 : -1, vid == 2 ? 3 : -1, 0, 1) : float4(2, 2, 0, 1); }
"""
VS_VOID = WORK + "\nvertex void @FN@(uint vid [[vertex_id]], constant Args &a [[buffer(0)]]) { a.out[vid] = work(vid, a.rounds); }\n"
# A depth farther than the triangle's own, the kind [[depth(greater)]] promises.
FS_DEPTH = WORK + """
struct O { float4 col [[color(0)]]; float z [[depth(greater)]]; };
fragment O @FN@(float4 pos [[position]], constant Args &a [[buffer(0)]]) {
    uint2 p = uint2(pos.xy); uint i = 128 * p.y + p.x; a.out[i] = work(i, a.rounds);
    O o; o.col = float4(0, 1, 0, 1); o.z = pos.z + 0.5; return o; }
"""
# Three colours read in raster order groups 0, 1 and 2: the fragment holds every colour class.
FS_EARLY = WORK + """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; float4 c2 [[color(2)]]; };
[[early_fragment_tests]] fragment O @FN@(float4 pos [[position]], float4 d0 [[color(0), raster_order_group(0)]],
        float4 d1 [[color(1), raster_order_group(1)]], float4 d2 [[color(2), raster_order_group(2)]], constant Args &a [[buffer(0)]]) {
    uint2 p = uint2(pos.xy); uint i = 32 * p.y + p.x; a.out[i] = work(i, a.rounds);
    O o; o.c0 = d0.gbra; o.c1 = float4(1.0 - d1.rgb, d1.a); o.c2 = d2.brga; return o; }
"""
FS_TEXTURE = WORK + """
struct Texels { texture2d<uint, access::write> out; uint rounds; };
fragment float4 @FN@(float4 pos [[position]], constant Texels &a [[buffer(0)]]) {
    uint2 p = uint2(pos.xy); a.out.write(uint4(work(32 * p.y + p.x, a.rounds)), p); return float4(0, 1, 0, 1); }
"""
# Each threadgroup draws a cell of 8 x 8 pixels.
MS_ARGUMENT = WORK + """
struct V { float4 pos [[position]]; };
using M = mesh<V, void, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]], constant Args &a [[buffer(0)]]) {
    a.out[64 * g + t] = work(64 * g + t, a.rounds);
    if (t < 4) {
        float2 at = float2(g % 8 + (t & 1), g / 8 + (t >> 1)) / 4.0;
        V v; v.pos = float4(at.x - 1.0, 1.0 - at.y, 0, 1); m.set_vertex(t, v);
    }
    if (t < 2) { m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2); }
    if (t == 0) m.set_primitive_count(2);
}
"""
# One triangle a threadgroup with a record of its own, which the compiler stores itself beside the function's words.
MS_RECORDS = WORK + """
struct Outer { uint first; constant Args *in; };
struct V { float4 pos [[position]]; };
struct P { float4 col [[flat]]; };
using M = mesh<V, P, 3, 1, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                   constant float4 *at [[buffer(0)]], constant float4 *cols [[buffer(1)]], constant %s [[buffer(2)]]%s) {
    V v; v.pos = float4(at[3 * (g & 3) + t].xy, 0, 1); m.set_vertex(t, v); m.set_index(t, t);
    uint i = 3 * g + t;
    %s
    if (t == 0) { P p; p.col = cols[g & 3]; m.set_primitive(0, p); m.set_primitive_count(1); %s }
}
"""
# The words' addresses: the argument buffer's pointer; with an index from another buffer; behind a pointer the threadgroup picks,
# and in the block that stores the record.
RECORDS = {
    "argument": ("Args &a", "", "a.out[i] = work(i, a.rounds);", ""),
    "index": ("Args &a", ", constant uint *where [[buffer(3)]]", "a.out[where[i]] = work(i, a.rounds);", ""),
    "chain": ("Outer *a", "", "", "a[g & 1].in->out[a[g & 1].first + g] = work(g, a[g & 1].in->rounds);"),
}
# It stores nothing itself, but its primitives' records, one of its threads several of them, in a loop it cannot unroll.
MS_LOOP = """
struct V { float4 pos [[position]]; };
struct P { float4 col [[flat]]; };
using M = mesh<V, P, 24, 8, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *at [[buffer(0)]], constant float4 *cols [[buffer(1)]],
                   constant uint &n [[buffer(2)]]) {
    for (uint i = t; i < n; i += 4) {
        P p; p.col = cols[i]; m.set_primitive(i, p);
        for (uint k = 3 * i; k < 3 * i + 3; k++) { V v; v.pos = float4(at[k].xy, 0, 1); m.set_vertex(k, v); m.set_index(k, k); }
    }
    if (t == 0) m.set_primitive_count(n);
}
"""
FS_RECORD = """
struct P { float4 col [[flat]]; };
struct F { P p; };
fragment float4 @FN@(F in [[stage_in]]) { return in.p.col; }
"""
FS_HOST = WORK + """
fragment float4 @FN@(float4 pos [[position]], constant uint2 &a [[buffer(0)]], device uint *out [[buffer(1)]]) {
    uint2 p = uint2(pos.xy); uint i = 128 * p.y + p.x;
    out[i] = work(i + a.x, a.y); return float4(0, 1, 0, 1); }
"""


def worked(count, rounds=ROUNDS, first=0):
    """work(first + i, rounds) for each of `count` words."""
    mul, add, m, a, n = 1, 0, MUL, ADD, rounds
    while n:
        if n & 1:
            mul, add = mul * m & 0xffffffff, (add * m + a) & 0xffffffff
        m, a, n = m * m & 0xffffffff, (a * m + a) & 0xffffffff, n >> 1
    return [((first + i) * mul + add) & 0xffffffff for i in range(count)]


def arguments(c, out):
    """Args, its pointer the address of `out`."""
    args = c.buffer(bytes(8) + u32(ROUNDS, 0))
    c.patch(args, 0, out)
    return args


def reader(c, source, count):
    """A pass whose vertex function reads the `count` words the pass before it stored, and its target: `source` is what gives the
    function the words, a buffer or a texture 32 wide."""
    t, texels = c.texture(FMT), source[0] == wire.texture
    show = c.pipeline(c.function(VS_TEXELS if texels else VS_CELLS, "vertex"), c.function(FS_COL, "fragment"), [FMT],
                      topo=wire.TOPO_TRIANGLE)
    return t, [target_pass(t, 64, 64), wire.pipeline(show), source[0](VERTEX, 0, source[1]), wire.draw(TRIANGLE, 0, 6, count // 16),
               wire.end()]


def cells(words):
    """What reader() draws of `words`."""
    img = Image(64, 64, CLEAR)
    for i in range(len(words) // 16):
        w = 0
        for x in words[16 * i:16 * i + 16]:
            w ^= x
        x, y = 2 * (i % 32), 2 * (i // 32)
        ref.fill_rect(img, x, y, x + 2, y + 2, tuple((w >> 8 * k & 255) / 255 for k in range(3)) + (1.0,))
    return img


def fragment_argument():
    c = Case("stores_fragment_argument", "modern", "a fragment function stores 16384 words through a pointer in a constant argument "
             "buffer; the vertex function of the next pass reads all of them")
    count = 128 * 128
    big, out = c.texture(FMT, 128, 128), c.buffer(bytes(4 * count))
    store = c.pipeline(c.function(VS_FULL, "vertex"), c.function(FS_ARGUMENT, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    seen, read = reader(c, (wire.buffer, out), count)
    c.commit(target_pass(big, 128, 128, store=wire.STORE_DONT_CARE), wire.pipeline(store), wire.buffer(FRAGMENT, 0, arguments(c, out)),
             wire.use(out, READ | WRITE), wire.draw(TRIANGLE, 0, 3), wire.end(), read)
    c.check("seen", seen, FMT, cells(worked(count)))
    c.check_buffer("words", out, 0, u32(*worked(count)), WORDS)
    return c


def fragment_depth():
    c = Case("stores_fragment_depth", "modern", "a fragment function that writes [[depth(greater)]] stores 16384 words through a pointer in "
             "a constant argument buffer; draws behind it show the depth, and the vertex function of the next pass reads the words", w=128, h=128)
    count, raw = 128 * 128, DEPTH["Depth32Float"]
    t, dt, out = c.texture(FMT), c.texture("Depth32Float"), c.buffer(bytes(4 * count))
    store = c.pipeline(c.function(VS_FULL, "vertex"), c.function(FS_DEPTH, "fragment"), [FMT], depth=raw, topo=wire.TOPO_TRIANGLE)
    behind = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT], depth=raw, topo=wire.TOPO_TRIANGLE)
    near, far = (8, 8, 56, 120), (72, 8, 120, 120)
    rects = c.buffer(b"".join(C.clip_positions(ref.rect_tris(*r), 128, 128, z) for r, z in ((near, 0.375), (far, 0.625))))
    seen, read = reader(c, (wire.buffer, out), count)
    c.commit(target_pass(t, 128, 128, depth=Attachment(dt, clear=(1.0, 0, 0, 0), store=wire.STORE_DONT_CARE)),
             wire.dss(c.depth_stencil("Less", True)), wire.pipeline(store), wire.buffer(FRAGMENT, 0, arguments(c, out)),
             wire.use(out, READ | WRITE), wire.draw(TRIANGLE, 0, 3), wire.pipeline(behind), wire.buffer(VERTEX, 0, rects),
             wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[2])), wire.draw(TRIANGLE, 0, 12), wire.end(), read)
    c.check("seen", seen, FMT, cells(worked(count)))
    c.check_buffer("words", out, 0, u32(*worked(count)), WORDS)
    img = Image(128, 128, GREEN)
    ref.fill_rect(img, *near, PALETTE[2])
    c.check("color", t, FMT, img)
    return c


def fragment_early():
    c = Case("stores_fragment_early", "modern", "a fragment function with early tests that reads three attachments in raster order groups 0, "
             "1 and 2 stores a word for each pixel through a pointer in a constant argument buffer: the pixels behind the depth buffer's "
             "stay as they are and store nothing. The vertex function of the next pass reads the words", w=32, h=32)
    raw, order = DEPTH["Depth32Float"], c.function(C.VS_POS, "vertex")
    ts, dt, out = [c.texture(FMT) for _ in range(3)], c.texture("Depth32Float"), c.buffer(bytes(4 * 1024))
    store = c.pipeline(order, c.function(FS_EARLY, "fragment"), [FMT] * 3, depth=raw, topo=wire.TOPO_TRIANGLE)
    near, far = (2, 4, 14, 28), (18, 4, 30, 28)
    rects = c.buffer(b"".join(C.clip_positions(ref.rect_tris(*r), 32, 32, z) for r, z in ((near, 0.25), (far, 0.75))))
    clears = [(0.2, 0.6, 1.0, 1.0), (0.4, 0.0, 0.8, 0.6), (0.0, 0.2, 0.4, 1.0)]
    seen, read = reader(c, (wire.buffer, out), 1024)
    c.commit(wire.render_pass([Attachment(t, clear=k) for t, k in zip(ts, clears)], 32, 32,
                              depth=Attachment(dt, clear=(0.5, 0, 0, 0), store=wire.STORE_DONT_CARE)),
             wire.dss(c.depth_stencil("Less", False)), wire.pipeline(store), wire.buffer(VERTEX, 0, rects),
             wire.buffer(FRAGMENT, 0, arguments(c, out)), wire.use(out, READ | WRITE), wire.draw(TRIANGLE, 0, 12), wire.end(), read)
    x0, y0, x1, y1 = near
    words = [w if x0 <= i % 32 < x1 and y0 <= i // 32 < y1 else 0 for i, w in enumerate(worked(1024))]
    c.check("seen", seen, FMT, cells(words))
    c.check_buffer("words", out, 0, u32(*words), WORDS)
    after = [lambda r, g, b, a: (g, b, r, a), lambda r, g, b, a: (1.0 - r, 1.0 - g, 1.0 - b, a), lambda r, g, b, a: (b, r, g, a)]
    for n, (t, clear, change) in enumerate(zip(ts, clears, after)):
        img = Image(32, 32, clear)
        ref.fill_rect(img, *near, change(*clear))
        c.check(f"color{n}", t, FMT, img)
    return c


def texture_argument():
    """Apple marks such a write in its metadata, and the native path refuses it by that: no recipe leaves it out."""
    c = Case("stores_texture_argument", "modern", "a fragment function writes 1024 texels of an R32Uint texture whose handle is in a constant "
             "argument buffer; the vertex function of the next pass reads all of them: refused, never an answer", w=32, h=32)
    c.refused = "unsupported fragment writable pointer (slot 48 flags 0x1)"
    t, tex = c.texture(FMT), c.texture("R32Uint", usage=wire.READ | wire.WRITE)
    args = c.buffer(bytes(8) + u32(ROUNDS, 0))
    c.patch(args, 0, tex)
    store = c.pipeline(c.function(VS_FULL, "vertex"), c.function(FS_TEXTURE, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    seen, read = reader(c, (wire.texture, tex), 1024)
    c.commit(target_pass(t, 32, 32, store=wire.STORE_DONT_CARE), wire.pipeline(store), wire.buffer(FRAGMENT, 0, args),
             wire.use(tex, READ | WRITE, is_texture=True), wire.draw(TRIANGLE, 0, 3), wire.end(), read)
    c.check("seen", seen, FMT, cells(worked(1024)))
    return c


def geometry_argument(mesh):
    """The words of a vertex or a mesh function."""
    c = Case("stores_mesh_argument" if mesh else "stores_vertex_argument", "modern",
             f"a {'mesh' if mesh else 'vertex'} function stores a word for each {'thread' if mesh else 'vertex'} through a pointer in a "
             "constant argument buffer beside what it draws; the vertex function of the next pass reads them")
    count = 4096 if mesh else 3072
    t, out = c.texture(FMT), c.buffer(bytes(4 * count))
    seen, read = reader(c, (wire.buffer, out), count)
    args, fs = arguments(c, out), c.function(FS_GREEN, "fragment")
    if mesh:
        cmds = [wire.pipeline(mesh_pipe(c, c.function(MS_ARGUMENT, "mesh"), fs, [FMT], threads=(0, 64))),
                wire.mesh_buffer(MESH_STAGE, 0, args), wire.use(out, READ | WRITE),
                wire.draw_mesh_threadgroups((64, 1, 1), (1, 1, 1), (64, 1, 1))]
    else:
        cmds = [wire.pipeline(c.pipeline(c.function(VS_ARGUMENT, "vertex"), fs, [FMT], topo=wire.TOPO_TRIANGLE)),
                wire.buffer(VERTEX, 0, args), wire.use(out, READ | WRITE), wire.draw(TRIANGLE, 0, count)]
    c.commit(target_pass(t, 64, 64), cmds, wire.end(), read)
    c.check("seen", seen, FMT, cells(worked(count)))
    c.check_buffer("words", out, 0, u32(*worked(count)), WORDS)
    c.check("color", t, FMT, Image(64, 64, GREEN))
    return c


def no_raster():
    """A driver that does not know of the stores leaves out a draw that reaches no attachment."""
    c = Case("stores_vertex_no_raster", "modern", "a void vertex function without rasterization or a fragment function stores a word for each "
             "vertex through a pointer in a constant argument buffer; the vertex function of the next pass reads them")
    count = 3072
    t, out = c.texture(FMT), c.buffer(bytes(4 * count))
    store = c.pipeline(c.function(VS_VOID, "vertex"), 0, [FMT], raster=False, topo=wire.TOPO_TRIANGLE, apple={"rasterization_enabled": False})
    seen, read = reader(c, (wire.buffer, out), count)
    c.commit(target_pass(t, 64, 64), wire.pipeline(store), wire.buffer(VERTEX, 0, arguments(c, out)), wire.use(out, READ | WRITE),
             wire.draw(TRIANGLE, 0, count), wire.end(), read)
    c.check("seen", seen, FMT, cells(worked(count)))
    c.check_buffer("words", out, 0, u32(*worked(count)), WORDS)
    c.check("color", t, FMT, Image(64, 64, CLEAR))
    return c


def records(how):
    about = {"argument": "through a pointer in an argument buffer", "index": "at an index it reads from a buffer",
             "chain": "through a pointer behind a pointer"}[how]
    c = Case(f"stores_mesh_records_{how}", "modern", f"a mesh function whose primitive has a record, which Apple's compiler stores by "
             f"itself, stores words of its own {about}; the vertex function of the next pass reads them")
    count, groups = 1024 if how == "chain" else 3072, 1024
    tris = [[(4, 4), (28, 4), (4, 28)], [(36, 4), (60, 4), (60, 28)], [(4, 36), (4, 60), (28, 60)], [(60, 36), (60, 60), (36, 60)]]
    t, out = c.texture(FMT), c.buffer(bytes(4 * count))
    seen, read = reader(c, (wire.buffer, out), count)
    args, words = arguments(c, out), worked(count)
    if how == "chain":
        outer = c.buffer(bytes(32))
        c.patch(outer, 8, args)
        c.patch(outer, 24, args)
    p = mesh_pipe(c, c.function(MS_RECORDS % RECORDS[how], "mesh"), c.function(FS_RECORD, "fragment"), [FMT], threads=(0, 3))
    c.commit(target_pass(t, 64, 64), wire.pipeline(p),
             wire.mesh_buffer(MESH_STAGE, 0, c.buffer(C.clip_positions([q for tri in tris for q in tri], 64, 64))),
             wire.mesh_bytes(MESH_STAGE, 1, C.float4s(PALETTE[:4])), wire.mesh_buffer(MESH_STAGE, 2, outer if how == "chain" else args),
             wire.mesh_buffer(MESH_STAGE, 3, c.buffer(u32(*reversed(range(count))))) if how == "index" else [],
             wire.use(out, READ | WRITE), wire.use(args), wire.draw_mesh_threadgroups((groups, 1, 1), (1, 1, 1), (3, 1, 1)), wire.end(), read)
    if how == "index":
        words.reverse()
    c.check("seen", seen, FMT, cells(words))
    c.check_buffer("words", out, 0, u32(*words), WORDS)
    img = Image(64, 64, CLEAR)
    for tri, col in zip(tris, PALETTE):
        ref.fill_tri(img, tri, col)
    c.check("color", t, FMT, img)
    return c


def mesh_loop():
    c = Case("stores_none_mesh_loop", "modern", "a mesh function of 4 threads that stores nothing itself sets the records of 7 primitives, "
             "of the 8 it may, in a loop whose end it reads from a buffer: no driver has to know of a store")
    t, n = c.texture(FMT), 7
    tris = [[(16 * k + 2, 32 * j + 2), (16 * k + 14, 32 * j + 2), (16 * k + 2, 32 * j + 30)] for j in range(2) for k in range(4)]
    p = mesh_pipe(c, c.function(MS_LOOP, "mesh"), c.function(FS_RECORD, "fragment"), [FMT], threads=(0, 4))
    c.commit(target_pass(t, 64, 64), wire.pipeline(p),
             wire.mesh_buffer(MESH_STAGE, 0, c.buffer(C.clip_positions([q for tri in tris for q in tri], 64, 64))),
             wire.mesh_bytes(MESH_STAGE, 1, C.float4s(PALETTE[:8])), wire.mesh_bytes(MESH_STAGE, 2, u32(n, 0, 0, 0)),
             wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (4, 1, 1)), wire.end())
    img = Image(64, 64, CLEAR)
    for tri, col in zip(tris[:n], PALETTE):
        ref.fill_tri(img, tri, col)
    c.check("color", t, FMT, img)
    return c


def host():
    c = Case("stores_host", "modern", "a pass whose fragment function stores 16384 words to a buffer and whose colour is not kept, twice: "
             "the CPU reads the buffer after each, and nothing else does")
    count = 128 * 128
    t, out = c.texture(FMT, 128, 128), c.buffer(bytes(4 * count))
    store = c.pipeline(c.function(VS_FULL, "vertex"), c.function(FS_HOST, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    for n, first in enumerate((1, 1 << 20)):
        c.commit(target_pass(t, 128, 128, store=wire.STORE_DONT_CARE), wire.pipeline(store), wire.set_bytes(FRAGMENT, 0, u32(first, 64)),
                 wire.buffer(FRAGMENT, 1, out), wire.draw(TRIANGLE, 0, 3), wire.end())
        c.check_buffer(f"words_{n}", out, 0, u32(*worked(count, 64, first)), WORDS)
    return c


CASES = [fragment_argument, fragment_depth, fragment_early, texture_argument, lambda: geometry_argument(False), no_raster,
         lambda: geometry_argument(True), *(lambda how=how: records(how) for how in RECORDS), mesh_loop, host]

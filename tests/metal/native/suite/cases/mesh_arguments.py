"""Mesh and object functions that take textures and samplers from argument buffers, a height map as terrain does it, and beside them
the ones the encoder binds. Each mesh threadgroup draws a column that stands on row 60; a texel's red code is the row of its top."""
from cases.arguments import FS_FLAT, codes
from cases.common import *  # noqa: F401,F403
from cases.mesh_shapes import mesh_pipe
import case as C
import wire
from wire import MESH_STAGE, OBJECT_STAGE

FMT = "BGRA8Unorm"
TOPS = (8, 40, 20, 52)
COLORS = [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0), (1.0, 1.0, 0.0, 1.0)]

# %(body)s sets `top`, the row, and `color`.
COLUMN = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
using M = mesh<V, void, 4, 2, topology::triangle>;
struct Args { texture2d<float> height; sampler smp; const device float4 *colors; };
struct Handle { texture2d<float> tex; };
struct Payload { float tops[4]; };
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]%(args)s) {
    float top; float4 color; uint corner = t;
    %(body)s
    float2 at = float2(16 * g + ((corner & 1) ? 14 : 2), (corner & 2) ? 60.0 : round(top * 255.0));
    V v; v.pos = float4(at.x / 32.0 - 1.0, 1.0 - at.y / 32.0, 0.0, 1.0); v.color = color; m.set_vertex(t, v);
    if (t < 2) { m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2); }
    if (t == 0) m.set_primitive_count(2);
}
"""
GROUPS = ((4, 1, 1), (1, 1, 1), (4, 1, 1))


def column(args, body):
    return COLUMN % dict(args="".join(", " + a for a in args), body=body)


def texels(c, colors, w=None, usage=wire.READ):
    t = c.texture("RGBA8Unorm", w or len(colors), 1, usage=usage, storage=wire.SHARED)
    c.upload(t, b"".join(bytes(x) if isinstance(x, bytes) else codes(x) for x in colors), len(colors), 1)
    return t


def heights(c, tops=TOPS):
    return texels(c, [bytes([y, 0, 0, 255]) for y in tops])


def columns(tops=TOPS, colors=COLORS, img=None):
    img = img or Image(64, 64, CLEAR)
    for g, (y, color) in enumerate(zip(tops, colors)):
        ref.fill_rect(img, 16 * g + 2, y, 16 * g + 14, 60, color)
    return img


def arguments(c, height, smp, colors):
    """struct Args."""
    b = c.buffer(bytes(24))
    for offset, resource in ((0, height), (8, smp), (16, colors)):
        c.patch(b, offset, resource)
    return b


# Behind the texture's right edge: only a sampler that repeats finds the four texels there.
SAMPLED = "top = a.height.sample(a.smp, float2(1.0 + (g + 0.5) / 4.0, 0.5), level(0)).r; color = a.colors[g];"


def height_map():
    c = Case("mesh_arguments_height", "modern", "a mesh function samples a height map with a sampler, both of an argument buffer, and "
             "reads its colours through a pointer there")
    t, height, smp, colors = c.texture(FMT), heights(c), c.sampler(address="Repeat"), c.buffer(C.float4s(COLORS))
    p = mesh_pipe(c, c.function(column(["constant Args &a [[buffer(0)]]"], SAMPLED), "mesh"), c.function(FS_FLAT, "fragment"), [FMT], threads=(0, 4))
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), wire.mesh_buffer(MESH_STAGE, 0, arguments(c, height, smp, colors)),
             wire.use(height, is_texture=True), wire.use(colors), wire.draw_mesh_threadgroups(*GROUPS), wire.end())
    c.check("color", t, FMT, columns())
    return c


def beside():
    """Heap mode: the bound textures and samplers come as indices in the driver's constants, which this case tells apart."""
    c = Case("mesh_arguments_beside", "modern", "a mesh function samples a height map of an argument buffer beside two bound textures, a "
             "bound sampler and a constexpr one: each of them gives one channel of the colour")
    t, height, smp, colors = c.texture(FMT), heights(c), c.sampler(address="Repeat"), c.buffer(C.float4s(COLORS))
    red, green = texels(c, [(v, 0.0, 0.0, 1.0) for v in (0.2, 0.4, 0.6, 0.8)]), texels(c, [(0.0, v, 0.0, 1.0) for v in (1.0, 0.8, 0.2, 0.4)])
    args = ["const device Args &a [[buffer(3)]]", "texture2d<float> r [[texture(3)]]", "texture2d<float> b [[texture(5)]]", "sampler s [[sampler(2)]]"]
    # One texture width further on: the bound sampler clamps to the last texel, the constexpr one mirrors.
    body = """constexpr sampler mirror(address::mirrored_repeat);
    float u = 1.0 + (g + 0.5) / 4.0;
    top = a.height.sample(a.smp, float2(u, 0.5), level(0)).r;
    color = float4(r.sample(s, float2(u, 0.5), level(0)).r, b.sample(mirror, float2(u, 0.5), level(0)).g, r.read(uint2(g, 0)).r, 1.0);"""
    p = mesh_pipe(c, c.function(column(args, body), "mesh"), c.function(FS_FLAT, "fragment"), [FMT], threads=(0, 4))
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), wire.mesh_buffer(MESH_STAGE, 3, arguments(c, height, smp, colors)),
             wire.texture(MESH_STAGE, 3, red), wire.texture(MESH_STAGE, 5, green), wire.sampler(MESH_STAGE, 2, c.sampler()),
             wire.use(height, is_texture=True), wire.use(colors), wire.draw_mesh_threadgroups(*GROUPS), wire.end())
    c.check("color", t, FMT, columns(colors=[(0.8, g, b, 1.0) for g, b in zip((0.4, 0.2, 0.8, 1.0), (0.2, 0.4, 0.6, 0.8))]))
    return c


def handles():
    c = Case("mesh_arguments_handles", "modern", "a mesh function indexes a device buffer of texture handles by threadgroup and, for the "
             "corners of its column, by thread")
    t = c.texture(FMT)
    tops = [texels(c, [bytes([y, i, 0, 255])]) for i, y in enumerate(TOPS)]
    corners = [texels(c, [bytes([0, 0, i, 255])]) for i in (2, 3, 0, 1)]
    table = c.buffer(bytes(64))
    for i, x in enumerate([tops[2], corners[0], tops[0], corners[1], tops[3], corners[2], tops[1], corners[3]]):
        c.patch(table, 8 * i, x)
    order = (6, 4, 0, 2)  # of the threadgroups: the second, last, first and third texture of `tops`
    body = """const uint of[4] = {6, 4, 0, 2};
    float4 h = x[of[g]].tex.read(uint2(0));
    top = h.r; color = colors[uint(round(h.g * 255.0))];
    corner = uint(round(x[2 * t + 1].tex.read(uint2(0)).b * 255.0));"""
    p = mesh_pipe(c, c.function(column(["const device Handle *x [[buffer(0)]]", "constant float4 *colors [[buffer(1)]]"], body), "mesh"),
                  c.function(FS_FLAT, "fragment"), [FMT], threads=(0, 4))
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), wire.mesh_buffer(MESH_STAGE, 0, table), wire.mesh_bytes(MESH_STAGE, 1, C.float4s(COLORS)),
             [wire.use(x, is_texture=True) for x in tops + corners], wire.draw_mesh_threadgroups(*GROUPS), wire.end())
    drawn = [{0: 2, 2: 0, 4: 3, 6: 1}[i] for i in order]
    c.check("color", t, FMT, columns([TOPS[i] for i in drawn], [COLORS[i] for i in drawn]))
    return c


def rendered():
    c = Case("mesh_arguments_rendered", "modern", "a pass draws the height map and the next one's mesh function reads it through an argument "
             "buffer: the mesh waits for the fragments before it")
    t, height, colors = c.texture(FMT), c.texture("RGBA8Unorm", 4, 1, usage=wire.READ | wire.RENDER_TARGET), c.buffer(C.float4s(COLORS))
    fill = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), ["RGBA8Unorm"], topo=wire.TOPO_TRIANGLE)
    p = mesh_pipe(c, c.function(column(["constant Args &a [[buffer(0)]]"], "top = a.height.read(uint2(g, 0)).r; color = a.colors[g];"), "mesh"),
                  c.function(FS_FLAT, "fragment"), [FMT], threads=(0, 4))
    code = lambda y: (y / 255.0, 0.0, 0.0, 1.0)  # noqa: E731
    draws = [(wire.buffer(VERTEX, 0, c.buffer(C.clip_positions(ref.rect_tris(x, 0, x + 1, 1), 4, 1))),
              wire.set_bytes(FRAGMENT, 0, wire.f32(*code(TOPS[x]))), wire.draw(TRIANGLE, 0, 6)) for x in (1, 2, 3)]
    c.commit(target_pass(height, 4, 1, clear=code(TOPS[0])), wire.pipeline(fill), *[w for d in draws for w in d], wire.end(),
             target_pass(t, 64, 64), wire.pipeline(p), wire.mesh_buffer(MESH_STAGE, 0, arguments(c, height, c.sampler(), colors)),
             wire.use(height, is_texture=True), wire.use(colors), wire.draw_mesh_threadgroups(*GROUPS), wire.end())
    c.check("color", t, FMT, columns())
    return c


def null():
    c = Case("mesh_arguments_null", "modern", "is_null_texture() in a mesh function: of a bound texture and one of an argument buffer, each "
             "there in one draw and missing in the other")
    t, tex = c.texture(FMT), heights(c, (1, 1, 1, 1))
    body = "top = (g < 2 ? 10.0 : 30.0) / 255.0; color = float4(is_null_texture(bound), is_null_texture(x[g & 1].tex), 0.0, 1.0);"
    p = mesh_pipe(c, c.function(column(["const device Handle *x [[buffer(0)]]", "texture2d<float> bound [[texture(1)]]"], body), "mesh"),
                  c.function(FS_FLAT, "fragment"), [FMT], threads=(0, 4))
    table = c.buffer(bytes(16))
    c.patch(table, 8, tex)
    one = ((2, 1, 1), *GROUPS[1:])
    a, b = c.texture(FMT), t
    for target, bound in ((a, tex), (b, 0)):
        c.commit(target_pass(target, 64, 64), wire.pipeline(p), wire.mesh_buffer(MESH_STAGE, 0, table), wire.texture(MESH_STAGE, 1, bound),
                 wire.use(tex, is_texture=True), wire.draw_mesh_threadgroups(*one), wire.end())
        r = float(not bound)
        c.check("without" if not bound else "with", target, FMT, columns((10, 10), [(r, 1.0, 0.0, 1.0), (r, 0.0, 0.0, 1.0)]))
    return c


OBJECT = """
struct Args { texture2d<float> height; sampler smp; const device float4 *colors; };
struct Payload { float tops[4]; };
[[object]] void @FN@(object_data Payload &p [[payload]], mesh_grid_properties grid, uint t [[thread_index_in_threadgroup]],
                     constant Args &a [[buffer(0)]]) {
    p.tops[t] = a.height.sample(a.smp, float2(1.0 + (t + 0.5) / 4.0, 0.5), level(0)).r;
    if (t == 0) grid.set_threadgroups_per_grid(uint3(uint(a.height.read(uint2(3, 0)).g * 255.0), 1, 1));
}
"""


def object_():
    """The object function takes the number of columns from the height map too."""
    c = Case("mesh_object_arguments", "modern", "an object function samples a height map with a sampler, both of an argument buffer, and hands "
             "the heights to its mesh threadgroups in the payload; the map says how many there are")
    t, smp, colors = c.texture(FMT), c.sampler(address="Repeat"), c.buffer(C.float4s(COLORS))
    height = texels(c, [bytes([y, 3, 0, 255]) for y in TOPS])
    source = column(["const object_data Payload &p [[payload]]", "constant float4 *colors [[buffer(0)]]"], "top = p.tops[g]; color = colors[g];")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS_FLAT, "fragment"), [FMT], object_=c.function(OBJECT, "object"), threads=(4, 4), payload=16)
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), wire.mesh_buffer(OBJECT_STAGE, 0, arguments(c, height, smp, colors)),
             wire.mesh_bytes(MESH_STAGE, 0, C.float4s(COLORS)), wire.use(height, is_texture=True), wire.use(colors),
             wire.draw_mesh_threadgroups((1, 1, 1), (4, 1, 1), (4, 1, 1)), wire.end())
    c.check("color", t, FMT, columns(TOPS[:3], COLORS[:3]))
    return c


CASES = [height_map, beside, handles, rendered, null, object_]

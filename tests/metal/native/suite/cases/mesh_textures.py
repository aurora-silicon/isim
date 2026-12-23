"""Mesh functions that use a bound texture, by what stands in front of them. Apple's compiler puts a wait there for the first texture and
for the first buffer that the function reads; reading the payload of an object function takes the buffer's place. Where a coordinate,
a slice or a level comes from constants alone, it computes that once a draw instead. The columns are those of mesh_arguments.py."""
from cases.arguments import FS_FLAT
from cases.common import *  # noqa: F401,F403
from cases.mesh_arguments import COLORS, FMT, GROUPS, TOPS, arguments, column, columns, heights, texels
from cases.mesh_shapes import mesh_pipe
import case as C
import wire
from wire import MESH_STAGE, OBJECT_STAGE

TEX, SMP = "texture2d<float> a [[texture(0)]]", "sampler s [[sampler(0)]]"
AT = "float2((g + 0.5) / 4.0, 0.5)"
USES = {"sample": f"a.sample(s, {AT}, level(0)).r", "read": "a.read(uint2(g, 0)).r"}
# Each object threadgroup hands on by how many rows its mesh threadgroups' columns are longer.
SHIFTS = (0, 3, 6, 1)
OBJECT = """
struct Payload { float tops[4]; };
[[object]] void @FN@(object_data Payload &p [[payload]], mesh_grid_properties grid, uint t [[thread_index_in_threadgroup]],
                     const device float *shifts [[buffer(0)]]) {
    p.tops[t] = shifts[t] / 255.0;
    if (t == 0) grid.set_threadgroups_per_grid(uint3(4, 1, 1));
}
"""


def bind(c, tex, smp):
    return [wire.texture(MESH_STAGE, 0, tex), wire.sampler(MESH_STAGE, 0, smp)]


def payload(use):
    c = Case(f"mesh_payload_{use}", "modern", f"a mesh function that gets a payload from its object function {use}s a bound texture")
    t, height = c.texture(FMT), heights(c)
    source = column(["const object_data Payload &p [[payload]]", "constant float4 *colors [[buffer(0)]]", TEX, SMP],
                    f"top = {USES[use]} - p.tops[g]; color = colors[g];")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS_FLAT, "fragment"), [FMT], object_=c.function(OBJECT, "object"), threads=(4, 4), payload=16)
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), bind(c, height, c.sampler()), wire.mesh_buffer(OBJECT_STAGE, 0, c.buffer(f32(*SHIFTS))),
             wire.mesh_bytes(MESH_STAGE, 0, C.float4s(COLORS)), wire.draw_mesh_threadgroups((1, 1, 1), (4, 1, 1), (4, 1, 1)), wire.end())
    c.check("color", t, FMT, columns([y - s for y, s in zip(TOPS, SHIFTS)]))
    return c


def payload_arguments():
    c = Case("mesh_payload_arguments", "modern", "a mesh function that gets a payload from its object function samples a height map with a "
             "sampler, both of an argument buffer, and reads its colours through a pointer there")
    t, height, smp, colors = c.texture(FMT), heights(c), c.sampler(address="Repeat"), c.buffer(C.float4s(COLORS))
    # Behind the texture's right edge: only a sampler that repeats finds the four texels there.
    source = column(["const object_data Payload &p [[payload]]", "constant Args &a [[buffer(0)]]"],
                    "top = a.height.sample(a.smp, float2(1.0 + (g + 0.5) / 4.0, 0.5), level(0)).r - p.tops[g]; color = a.colors[g];")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS_FLAT, "fragment"), [FMT], object_=c.function(OBJECT, "object"), threads=(4, 4), payload=16)
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), wire.mesh_buffer(OBJECT_STAGE, 0, c.buffer(f32(*SHIFTS))),
             wire.mesh_buffer(MESH_STAGE, 0, arguments(c, height, smp, colors)), wire.use(height, is_texture=True), wire.use(colors),
             wire.draw_mesh_threadgroups((1, 1, 1), (4, 1, 1), (4, 1, 1)), wire.end())
    c.check("color", t, FMT, columns([y - s for y, s in zip(TOPS, SHIFTS)]))
    return c


def alone(use):
    c = Case(f"mesh_texture_{use}", "modern", f"a mesh function that {use}s a bound texture and nothing else")
    t, height = c.texture(FMT), heights(c)
    body = f"top = {USES[use]}; color = float4(g & 1, g >> 1, 1.0, 1.0);"
    p = mesh_pipe(c, c.function(column([TEX, SMP], body), "mesh"), c.function(FS_FLAT, "fragment"), [FMT], threads=(0, 4))
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), bind(c, height, c.sampler()), wire.draw_mesh_threadgroups(*GROUPS), wire.end())
    c.check("color", t, FMT, columns(colors=[(float(g & 1), float(g >> 1), 1.0, 1.0) for g in range(4)]))
    return c


# The constants of `where`: buffer 1, and a texel's column in it as a part of a larger vector, off by a half, whole, a slice, a level.
WHERE = "struct Where { float4 part; float2 off; float2 whole; uint slice; float level; };"
LAYERS, LEVELS = "texture2d_array<float> layers [[texture(1)]]", "texture2d<float> levels [[texture(2)]]"
FORMS = {
    "computed": ["a.sample(s, w.part.xy, level(0)).r", "a.sample(s, w.off + 0.5, level(0)).r",
                 "layers.sample(s, float2(0.5), w.slice, level(0)).r", "levels.sample(s, float2(0.5), level(w.level)).r"],
    "plain": ["a.sample(s, w.whole, level(0)).r", "a.sample(s, float2(0.375, 0.5), level(0)).r",
              "layers.sample(s, float2(0.5), 2, level(0)).r", "a.sample(s, w.part.xy + float2(0.02 * float(t), 0.0), level(0)).r"],
}


def lookup(kind):
    """A pipeline for each form: the g-th draws the g-th column, the others of its threadgroups stand on their feet."""
    c = Case(f"mesh_texture_place_{kind}", "modern", "mesh functions look their column's top up in a texture where constants say: "
             + {"computed": "a part of a vector, a sum, a slice, a level", "plain": "a whole vector, numbers, one mixed with the thread"}[kind])
    t, height = c.texture(FMT), heights(c)
    layers = c.texture("RGBA8Unorm", 1, 1, ttype=wire.TEX_2D_ARRAY, array=4, usage=wire.READ, storage=wire.SHARED)
    levels = c.texture("RGBA8Unorm", 4, 4, mips=3, usage=wire.READ, storage=wire.SHARED)
    for i, y in enumerate((50, 45, TOPS[2], 55)):
        c.upload(layers, bytes([y, 0, 0, 255]), 1, 1, slice=i)
    for i, y in enumerate((50, TOPS[3], 45)):
        side = 4 >> i
        c.upload(levels, bytes([y, 0, 0, 255]) * side * side, side, side, level=i)
    where = f32(0.125, 0.5, 9.0, 9.0) + f32(-0.125, 0.0) + f32(0.125, 0.5) + u32(2) + f32(1.0) + bytes(8)
    smp = c.sampler(mip=wire.MIP_NEAREST)
    words, tops = [], list(TOPS) if kind == "computed" else [TOPS[0], TOPS[1], TOPS[2], TOPS[0]]
    for i, form in enumerate(FORMS[kind]):
        body = f"top = g == {i} ? {form} : 60.0 / 255.0; color = colors[g];"
        source = WHERE + column(["constant float4 *colors [[buffer(0)]]", "constant Where &w [[buffer(1)]]", TEX, LAYERS, LEVELS, SMP], body)
        words += [wire.pipeline(mesh_pipe(c, c.function(source, "mesh"), c.function(FS_FLAT, "fragment"), [FMT], threads=(0, 4))),
                  wire.draw_mesh_threadgroups(*GROUPS)]
    c.commit(target_pass(t, 64, 64), words[0], bind(c, height, smp), wire.texture(MESH_STAGE, 1, layers), wire.texture(MESH_STAGE, 2, levels),
             wire.mesh_bytes(MESH_STAGE, 0, C.float4s(COLORS)), wire.mesh_buffer(MESH_STAGE, 1, c.buffer(where)), words[1:], wire.end())
    c.check("color", t, FMT, columns(tops))
    return c


CASES = [lambda f=f, x=x: f(x) for f, xs in ((payload, USES), (alone, USES), (lookup, FORMS)) for x in xs] + [payload_arguments]

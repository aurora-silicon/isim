"""Fragment functions that write textures at a level, a layer, a face or a depth known only at run time, or in a texture that is
not 2D: each checked over every plane of the texture, so a write that lands in another one shows twice.

A plane's texel at (x, y) becomes mark(x, y, k), k a number of the write's own; every other plane keeps KEEP."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_refused import kernel
import wire
from wire import u32

FMT = "RGBA8Unorm"
W = 16
KEEP = (1, 2, 3, 4)
VS_FULL = "\nvertex float4 @FN@(uint vid [[vertex_id]]) { return float4(vid == 1 ? 3 : -1, vid == 2 ? 3 : -1, 0, 1); }\n"
# %(kind)s: the texture's type; %(body)s: the writes at pixel p, with the numbers a.
FS = """
static float4 mark(uint2 p, uint k) { return float4(float(p.x * 8u), float(p.y * 8u), float(k), 255.0f) / 255.0f; }
fragment float4 @FN@(float4 pos [[position]], %(kind)s tex [[texture(0)]], constant uint4 &a [[buffer(0)]]) {
    uint2 p = uint2(pos.xy);
    %(body)s
    return float4(0, 1, 0, 1); }
"""


def planes(shape):
    """(level, slice, z, side) of each plane of a texture of `shape`, the keywords of Case.texture beside its size."""
    faces = 6 if shape.get("ttype") in (wire.TEX_CUBE, wire.TEX_CUBE_ARRAY) else 1
    for level in range(shape.get("mips", 1)):
        for piece in range(faces * shape.get("array", 1)):
            for z in range(max(shape.get("d", 1) >> level, 1)):
                yield level, piece, z, W >> level


def write(name, about, kind, body, numbers, marks, view=None, refused=None, **shape):
    """`marks`: {(level, slice, z): k} of the planes that the function writes, k a number or k(x, y), which is None where it
    writes nothing. `view`: the view of the texture that it writes through. `refused`: the line that refuses the function."""
    c = Case(f"image_writes_{name}", "modern", "a fragment function writes " + about + ": refused, never an answer" * bool(refused), w=W, h=W)
    if refused:
        c.refused = refused
        c.commit(*kernel(c))
    t, tall = c.texture(FMT), 1 if shape.get("ttype") == wire.TEX_1D_ARRAY else W
    tex = c.texture(FMT, W, tall, usage=wire.READ | wire.WRITE, storage=wire.SHARED, **shape)
    for level, piece, z, side in planes(shape):
        c.upload(tex, bytes(KEEP) * (side * min(side, tall)), side, min(side, tall), z=z, level=level, slice=piece)
    pid = c.pipeline(c.function(VS_FULL, "vertex"), c.function(FS % dict(kind=kind, body=body), "fragment"), [FMT],
                     topo=wire.TOPO_TRIANGLE)
    c.commit(target_pass(t, W, W), wire.pipeline(pid), wire.set_bytes(FRAGMENT, 0, u32(*numbers)),
             wire.texture(FRAGMENT, 0, view(c, tex) if view else tex), wire.draw(TRIANGLE, 0, 3), wire.end())
    for level, piece, z, side in planes(shape):
        def texel(x, y, k=marks.get((level, piece, z))):
            k = k(x, y) if callable(k) else k
            return tuple(v / 255 for v in (KEEP if k is None else (8 * x, 8 * y, k, 255)))
        img = Image(side, min(side, tall), None)
        ref.fill_rect(img, 0, 0, side, min(side, tall), texel)
        c.check(f"level{level}_slice{piece}_z{z}", tex, FMT, img, level=level, slice=piece, z=z)
    c.check("color", t, FMT, Image(W, W, (0.0, 1.0, 0.0, 1.0)))
    return c


ARRAY = "texture2d_array<float, access::write>"
# The texels of a write that names a cube did not arrive on an M3 Pro (images.py).
CUBE = "unsupported fragment cube texture write at "
AT = "if (all(p < uint2(16u >> %s))) "


def level():
    return write("level", "level 1 of a 2D texture and, by a number it reads from a buffer, level 3",
                 "texture2d<float, access::write>", AT % 1 + "tex.write(mark(p, 11), p, 1); "
                 + AT % "a.x" + "tex.write(mark(p, 13), p, a.x);", (3, 0, 0, 0), {(1, 0, 0): 11, (3, 0, 0): 13}, mips=5)


def layer():
    return write("layer", "layer 2 of a 2D array and, by a number it reads from a buffer, layer 4", ARRAY,
                 "tex.write(mark(p, 12), p, 2); tex.write(mark(p, 14), p, a.x);", (4, 0, 0, 0),
                 {(0, 2, 0): 12, (0, 4, 0): 14}, ttype=wire.TEX_2D_ARRAY, array=6)


def layer_level():
    return write("layer_level", "a layer and a level of a 2D array, both of which it reads from a buffer", ARRAY,
                 AT % "a.y" + "tex.write(mark(p, 15), p, a.x, a.y);", (2, 1, 0, 0), {(1, 2, 0): 15},
                 ttype=wire.TEX_2D_ARRAY, array=3, mips=3)


def loop():
    return write("loop", "every other layer and level of a 2D array in two loops whose ends it reads from a buffer", ARRAY,
                 "for (uint i = 0; i < a.x; i += 2) for (uint l = 0; l < a.y; l += 2) "
                 + AT % "l" + "tex.write(mark(p, 20 + 4 * i + l), p, i, l);", (4, 3, 0, 0),
                 {(l, i, 0): 20 + 4 * i + l for i in (0, 2) for l in (0, 2)}, ttype=wire.TEX_2D_ARRAY, array=5, mips=4)


def pixel_layer():
    """Neighbours in one group of pixels write different layers, so the layer can't be one number for all of them."""
    return write("pixel_layer", "the layer of a 2D array that each pixel picks by its place", ARRAY,
                 "tex.write(mark(p, 30), p, (p.x + p.y) % 3u);", (0, 0, 0, 0),
                 {(0, i, 0): lambda x, y, i=i: 30 if (x + y) % 3 == i else None for i in range(3)},
                 ttype=wire.TEX_2D_ARRAY, array=3)


def view():
    return write("view", "layer 1, level 1 of a view of levels 1 to 2 and layers 1 to 2 of a 2D array", ARRAY,
                 "if (all(p < 4u)) tex.write(mark(p, 16), p, a.x, a.y);", (1, 1, 0, 0), {(2, 2, 0): 16},
                 view=lambda c, tex: c.view(tex, FMT, ttype=wire.TEX_2D_ARRAY, levels=(1, 2), slices=(1, 2)),
                 ttype=wire.TEX_2D_ARRAY, array=4, mips=4)


def cube():
    return write("cube", "face 1 of a cube and, by a number it reads from a buffer, face 4 of its level 1",
                 "texturecube<float, access::write>", "tex.write(mark(p, 17), p, 1); "
                 + AT % "a.y" + "tex.write(mark(p, 18), p, a.x, a.y);", (4, 1, 0, 0), {(0, 1, 0): 17, (1, 4, 0): 18},
                 refused=CUBE, ttype=wire.TEX_CUBE, mips=2)


def cube_array():
    return write("cube_array", "a face of a cube of a cube array, both of which it reads from a buffer",
                 "texturecube_array<float, access::write>", "tex.write(mark(p, 19), p, a.x, a.y);", (3, 1, 0, 0),
                 {(0, 9, 0): 19}, refused=CUBE, ttype=wire.TEX_CUBE_ARRAY, array=2)


def volume():
    return write("volume", "slice 5 of a 3D texture and slice 1 of its level 1, by numbers it reads from a buffer",
                 "texture3d<float, access::write>", "tex.write(mark(p, 21), uint3(p, a.x)); "
                 + AT % "a.y" + "tex.write(mark(p, 22), uint3(p, a.z), a.y);", (5, 1, 1, 0), {(0, 0, 5): 21, (1, 0, 1): 22},
                 ttype=wire.TEX_3D, d=8, mips=2)


def row():
    return write("row", "a layer of a 1D array that it reads from a buffer", "texture1d_array<float, access::write>",
                 "if (p.y == 0) tex.write(mark(p, 23), p.x, a.x);", (2, 0, 0, 0), {(0, 2, 0): 23},
                 ttype=wire.TEX_1D_ARRAY, array=4)


FS_BOTH = """
fragment float4 @FN@(float4 pos [[position]], texture2d_array<uint, access::read_write> tex [[texture(1)]],
                     texture2d<float> in [[texture(0)]], constant uint4 &a [[buffer(0)]]) {
    uint2 p = uint2(pos.xy);
    tex.write(tex.read(p, a.x) * 3u + 1u, p, a.y);
    return in.read(p); }
"""


def read_write():
    """A texture it only reads stands before the one it writes, so the two have different places in the image table."""
    c = Case("image_writes_read_write", "modern", "a fragment function reads one layer of a 2D array and writes another, the "
             "numbers of both read from a buffer, beside a texture that it only reads", w=W, h=W)
    codes = [(16 * x, 16 * y, 7, 255) for y in range(W) for x in range(W)]
    t = c.texture(FMT)
    tex = c.texture("R32Uint", ttype=wire.TEX_2D_ARRAY, array=3, usage=wire.READ | wire.WRITE, storage=wire.SHARED)
    source = c.texture(FMT, usage=wire.READ, storage=wire.SHARED)
    c.upload(source, b"".join(map(bytes, codes)), W, W)
    words = [[1000 * k + i for i in range(W * W)] for k in range(3)]
    for k in range(3):
        c.upload(tex, u32(*words[k]), W, W, slice=k)
    pid = c.pipeline(c.function(VS_FULL, "vertex"), c.function(FS_BOTH, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    c.commit(target_pass(t, W, W), wire.pipeline(pid), wire.set_bytes(FRAGMENT, 0, u32(1, 2, 0, 0)),
             wire.texture(FRAGMENT, 0, source), wire.texture(FRAGMENT, 1, tex), wire.draw(TRIANGLE, 0, 3), wire.end())
    words[2] = [3 * n + 1 for n in words[1]]
    for k in range(3):
        c.check(f"layer{k}", tex, "R32Uint", [(n, 0, 0, 1) for n in words[k]], w=W, h=W, slice=k)
    c.check("color", t, FMT, [tuple(v / 255 for v in code) for code in codes], w=W, h=W)
    return c


FS_ANGLE = """
struct O { float4 col [[color(0)]]; };
fragment O @FN@(float4 pos [[position]]) { O o; uint2 p = uint2(pos.xy); o.col = float4((p.x / 4) & 1, (p.y / 4) & 1, 1, 1); return o; }
"""
FS_ODD = """
fragment float4 @FN@(float4 pos [[position]], texture2d<float, access::write> tex [[texture(0)]]) {
    uint2 p = uint2(pos.xy); if ((p.x ^ p.y) & 1) tex.write(float4(float(p.x), float(p.y), 0.0f, 255.0f) / 255.0f, p);
    return float4(0, 1, 0, 1); }
"""


def resolved():
    """A resolve may leave the texture compressed, which the writes of the next pass must not leave it."""
    size = 128
    c = Case("image_writes_resolved", "modern", "a fragment function writes every second texel of the texture that the pass before "
             "resolved its samples into", w=size, h=size)
    many = c.texture(FMT, samples=4)
    tex, t = c.texture(FMT, usage=wire.READ | wire.WRITE | wire.RENDER_TARGET), c.texture(FMT)
    vs = c.function(VS_FULL, "vertex")
    first = c.pipeline(vs, c.function(FS_ANGLE, "fragment"), [FMT], samples=4, topo=wire.TOPO_TRIANGLE)
    then = c.pipeline(vs, c.function(FS_ODD, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    c.commit(target_pass(many, size, size, samples=4, resolve=tex, store=wire.RESOLVE), wire.pipeline(first), wire.draw(TRIANGLE, 0, 3),
             wire.end(), target_pass(t, size, size), wire.pipeline(then), wire.texture(FRAGMENT, 0, tex), wire.draw(TRIANGLE, 0, 3), wire.end())
    img = Image(size, size, None)
    ref.fill_rect(img, 0, 0, size, size, lambda x, y: (x / 255, y / 255, 0.0, 1.0) if (x ^ y) & 1 else
                  (float(x // 4 & 1), float(y // 4 & 1), 1.0, 1.0))
    c.check("texture", tex, FMT, img)
    c.check("color", t, FMT, Image(size, size, (0.0, 1.0, 0.0, 1.0)))
    return c


CASES = [level, layer, layer_level, loop, pixel_layer, view, cube, cube_array, volume, row, read_write, resolved]

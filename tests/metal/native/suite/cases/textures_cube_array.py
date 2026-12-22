"""Cube arrays (texturecube_array) on the paths Godot 4's Mobile renderer takes once the device reports cube array
support: create and upload (replaceRegion per slice, a blit from a buffer), explicit LOD (textureLod on a
samplerCubeArray), render into one slice at level 1 then sample it, views (a 2D array as a cube array, a 2D view of
one face, a cube view of one layer), size/layer/level queries and read(), gather, and blit copies (slice to slice,
slice to 2D). One case per shape: native builds stop at the first refusal in a case, so a refusal of one shape does
not hide the others. textures.py runs them (CUBE_ARRAY_CASES); textures_cube_array samples 2 uniform-face cubes.

Slice s of a cube array is face s % 6 (+X, -X, +Y, -Y, +Z, -Z) of cube s // 6 (Metal: slice = layer * 6 + face).
Faces are sampled at texel centres, through the direction U.cube_dir derives from the Metal/Vulkan/D3D face table,
with a nearest sampler, so every expectation is exact; the trilinear rows of the LOD case are the one tolerance (see
its about). Texel colours are exact unorm8 codes that name their slice, texel and level."""
import math

from cases.common import *  # noqa: F401,F403
from cases import textures_util as U
import case as C
import wire

FMT = U.TARGET          # colour target (BGRA8Unorm)
SRC = "RGBA8Unorm"      # the cube arrays' format
FAM = "textures"
H = U.FS_HEAD
ZERO4 = (0.0, 0.0, 0.0, 0.0)
ALPHA = (255, 204, 153, 102)


def code4(s, i, j):
    """RGBA8 codes of texel (i, j) of slice s of a 4x4 cube array of 2 cubes: red alone names the slice and the
    texel (24 + 16 s + 4 j + i, so a gather of red is unique too), green the face, blue the cube."""
    return (24 + 16 * s + 4 * j + i, 15 + 40 * (s % 6), 100 + 120 * (s // 6), ALPHA[(i + j) % 4])


def code8(level, s, i, j):
    """RGBA8 codes of texel (i, j) of slice s at `level` of an 8x8 cube array (up to 21 slices, 3 levels)."""
    return (2 + 4 * (8 * j + i), 6 + 12 * s, 32 + 64 * level, ALPHA[(i + j + s) % 4])


def unorm(codes):
    return tuple(k / 255 for k in codes)


def slice_bytes(n, f):
    """n x n RGBA8 texels f(i, j) (codes), rows first."""
    return bytes(v for j in range(n) for i in range(n) for v in f(i, j))


def _upload4(c, tex, slices=12):
    for s in range(slices):
        c.upload(tex, slice_bytes(4, lambda i, j, s=s: code4(s, i, j)), 4, 4, slice=s)


def _grid(cols, rows, cell, f):
    """Expected image of a cols x rows grid of cell x cell squares: f(col, row)."""
    img = Image(cols * cell, rows * cell, None)
    for y in range(rows * cell):
        for x in range(cols * cell):
            img[x, y] = f(x // cell, y // cell)
    return img


def _scaled(c, rect, tw, th):
    """A rectangle in a tw x th target's pixels -> the case's window coordinates (Quads maps those to NDC)."""
    sx, sy = c.w // tw, c.h // th
    if sx * tw != c.w or sy * th != c.h:
        raise ValueError("target size must divide the case size")
    x0, y0, x1, y1 = rect
    return (x0 * sx, y0 * sy, x1 * sx, y1 * sy)


# One sample per cell: the direction, layer and LOD come from fragment buffer 1 (two float4 per cell).
FS_CELLS = H + """
fragment float4 @FN@(V in [[stage_in]], $T<float> t [[texture(0)]], sampler s [[sampler(0)]],
                     const device float4 *q [[buffer(1)]]) {
    uint2 p = uint2(in.pos.xy) / $CELL;
    uint k = 2 * (p.y * $COLS + p.x);
    return $OP;
}
"""
SAMPLE = "t.sample(s, q[k].xyz, uint(q[k + 1].x), level(q[k + 1].y))"
SAMPLE_CUBE = "t.sample(s, q[k].xyz, level(q[k + 1].y))"
GATHER = "t.gather(s, q[k].xyz, uint(q[k + 1].x))"


def _cells(c, tex, cells, cols, cell, bands, op=SAMPLE, ttype="texturecube_array", before=()):
    """Draw a target that fills the case with `cols` cells per row, each `cell` pixels square: cell k shows `op` for
    cells[k] = (direction, layer, lod). bands: [(first row, sampler)], one draw each. `before`: commands of the same
    command buffer that come first."""
    rows = len(cells) // cols
    w, h = cols * cell, rows * cell
    if rows * cols != len(cells) or (w, h) != (c.w, c.h):
        raise ValueError("cells must fill the case")
    t = c.texture(FMT, w, h)
    src = FS_CELLS.replace("$T", ttype).replace("$OP", op).replace("$CELL", str(cell)).replace("$COLS", str(cols))
    q = Quads(c, [FMT], fs=src)
    edges = [r for r, _ in bands] + [rows]
    hs = [q.rect(0, edges[b] * cell, w, edges[b + 1] * cell, ZERO4) for b in range(len(bands))]
    qb = c.buffer(C.float4s([v for d, layer, lod in cells for v in (d, (layer, lod))]))
    cmds = [target_pass(t, w, h), q.bind(), wire.buffer(FRAGMENT, 1, qb), wire.texture(FRAGMENT, 0, tex)]
    for (_, smp), hd in zip(bands, hs):
        cmds += [wire.sampler(FRAGMENT, 0, smp), q.draw(hd)]
    c.commit(list(before), cmds, wire.end())
    return t


def _faces(c, tex, layers, expect, op=SAMPLE, ttype="texturecube_array", n=4, cell=2):
    """Sample every texel centre of every face of `layers` cubes (column = face * n + i, row = layer * n + j) with a
    nearest sampler at level(0) and check against expect(layer, face, i, j) (codes)."""
    cells = [(U.cube_dir(f, (i + 0.5) / n, (j + 0.5) / n), layer, 0.0)
             for layer in range(layers) for j in range(n) for f in range(6) for i in range(n)]
    t = _cells(c, tex, cells, 6 * n, cell, [(0, c.sampler())], op, ttype)
    c.check("color", t, FMT, _grid(6 * n, layers * n, cell,
                                   lambda col, row: unorm(expect(row // n, col // n, col % n, row % n))))


# Create and upload -----------------------------------------------------------------------------------------------

def upload_replace():
    c = Case("textures_cube_array_upload_replace", FAM, "cube array 4x4, arrayLength 2 (12 slices), RGBA8Unorm, "
             "Shared: each slice uploaded with replaceRegion:mipmapLevel:slice:, then every texel centre of every "
             "face of both cubes sampled (nearest, level(0)) with its layer index: slice = layer * 6 + face, face "
             "orientation, every texel distinct", w=48, h=16)
    tex = U.shared(c, SRC, 4, 4, ttype=wire.TEX_CUBE_ARRAY, array=2)
    _upload4(c, tex)
    _faces(c, tex, 2, lambda layer, f, i, j: code4(6 * layer + f, i, j))
    return c


def upload_blit():
    c = Case("textures_cube_array_upload_blit", FAM, "cube array 4x4, arrayLength 2, RGBA8Unorm, Private: the 12 "
             "slices copied from one buffer (copyFromBuffer:...toTexture:destinationSlice:, bytesPerRow 16, "
             "bytesPerImage 64, source offset 64 * slice) in a blit-only command buffer, then every texel centre of "
             "every face of both cubes sampled (nearest, level(0)) with its layer index", w=48, h=16)
    tex = c.texture(SRC, 4, 4, ttype=wire.TEX_CUBE_ARRAY, array=2, usage=wire.READ, storage=wire.PRIVATE)
    buf = c.buffer(b"".join(slice_bytes(4, lambda i, j, s=s: code4(s, i, j)) for s in range(12)))
    c.commit([wire.copy_buffer_to_texture(buf, 64 * s, 16, 64, (4, 4, 1), tex, s, 0, (0, 0, 0)) for s in range(12)])
    _faces(c, tex, 2, lambda layer, f, i, j: code4(6 * layer + f, i, j))
    return c


# Explicit LOD ----------------------------------------------------------------------------------------------------

# Level colours: red and alpha name the level and step by 0.4, so halfway blends stay unorm8 codes (51, 153 / 204,
# 102); green names the face, blue the cube, both the same at every level.
LOD_R = (0.0, 0.4, 0.8)
LOD_A = (1.0, 0.6, 0.2)
LOD_B = (0.2, 0.8)
LOD_AT = (0.4, 0.55)    # face coordinates: a bilinear footprint stays inside the face at 8x8, 4x4 and 2x2
LOD_NEAREST = (0.0, 1.0, 2.0, 3.0)
LOD_LINEAR = (0.5, 1.5, 1.0, 2.5)


def lod_colour(level, s):
    return (LOD_R[level], U.STEPS[s % 6], LOD_B[s // 6], LOD_A[level])


def lod_value(lod, s, linear):
    """A uniform-face level sampled at explicit `lod` of a 3-level texture: clamped to [0, 2]; mip filter nearest
    takes the nearest level (integer LODs only here), linear blends the two levels around it (halfway only)."""
    lod = min(max(lod, 0.0), 2.0)
    lo = math.floor(lod)
    f = lod - lo
    if f == 0:
        return lod_colour(lo, s)
    if not linear or f != 0.5:
        raise ValueError(f"LOD {lod} is not exact")
    return tuple((a + b) / 2 for a, b in zip(lod_colour(lo, s), lod_colour(lo + 1, s)))


def lod():
    c = Case("textures_cube_array_lod", FAM, "cube array 8x8, 3 levels, arrayLength 2, one colour per level, face and "
             "cube: t.sample(s, dir, layer, level(l)) as Godot's textureLod(samplerCubeArray, vec4(dir, layer), lod). "
             "Top half: mip filter nearest at LOD 0, 1, 2 and 3 (clamped to 2), exact. Bottom half: trilinear at "
             "LOD 0.5 and 1.5 (halfway blends of unorm8 codes), 1 and 2.5 (clamped to 2), checked with tolerance 1 "
             "as Metal leaves the filter arithmetic precision open; every footprint stays inside one uniform face",
             w=24, h=64)
    tex = U.shared(c, SRC, 8, 8, ttype=wire.TEX_CUBE_ARRAY, array=2, mips=3)
    for level in range(3):
        n = 8 >> level
        for s in range(12):
            c.upload(tex, slice_bytes(n, lambda i, j, s=s, level=level: tuple(
                round(v * 255) for v in lod_colour(level, s))), n, n, level=level, slice=s)
    rows = [(lod_, layer) for lod_ in LOD_NEAREST + LOD_LINEAR for layer in range(2)]
    cells = [(U.cube_dir(f, *LOD_AT), layer, lod_) for lod_, layer in rows for f in range(6)]
    nearest = c.sampler(mip=wire.MIP_NEAREST)
    trilinear = c.sampler(wire.LINEAR, wire.LINEAR, wire.MIP_LINEAR)
    half = 2 * len(LOD_NEAREST)
    t = _cells(c, tex, cells, 6, 4, [(0, nearest), (half, trilinear)])

    def val(col, row):
        lod_, layer = rows[row]
        return lod_value(lod_, 6 * layer + col, row >= half)
    img = _grid(6, len(rows), 4, val)
    top = Image(24, 4 * half, None)
    top.px = img.px[:24 * 4 * half]
    bottom = Image(24, 64 - 4 * half, None)
    bottom.px = img.px[24 * 4 * half:]
    c.check("nearest", t, FMT, top)
    c.check("trilinear", t, FMT, bottom, 1.0, y=4 * half)
    return c


# Render into a slice ---------------------------------------------------------------------------------------------

def rtt_slice():
    c = Case("textures_cube_array_rtt_slice", FAM, "cube array 16x16, 2 levels, arrayLength 2 (Private, render "
             "target): three render passes whose colour attachment is the cube array at level 1, slice = layer * 6 "
             "+ face (cube 0 -X, cube 1 +Z, cube 1 +X; clear + an off-centre rectangle each), then each 8x8 face "
             "sampled back at every texel centre (nearest, level(1)) in the same command buffer and read back",
             w=24, h=8)
    arr = c.texture(SRC, 16, 16, ttype=wire.TEX_CUBE_ARRAY, array=2, mips=2)
    q1 = Quads(c, [SRC])
    plan = [(0, 1, PALETTE[6], (1, 2, 6, 7), PALETTE[0]), (1, 4, PALETTE[7], (3, 0, 8, 3), PALETTE[2]),
            (1, 0, PALETTE[8], (0, 5, 5, 8), PALETTE[4])]
    hs = [q1.rect(*_scaled(c, r, 8, 8), col) for *_, r, col in plan]
    cmds, images = [], []
    for (layer, face, clear, r, col), hd in zip(plan, hs):
        cmds += [wire.render_pass([Attachment(arr, level=1, slice=6 * layer + face, clear=clear)], 8, 8), q1.bind(),
                 q1.draw(hd), wire.end()]
        img = Image(8, 8, clear)
        ref.fill_rect(img, *r, col)
        images.append(img)
    cells = [(U.cube_dir(face, (i + 0.5) / 8, (j + 0.5) / 8), layer, 1.0)
             for j in range(8) for layer, face, *_ in plan for i in range(8)]
    t = _cells(c, arr, cells, 24, 1, [(0, c.sampler(mip=wire.MIP_NEAREST))], before=cmds)
    c.check("sampled", t, FMT, _grid(24, 8, 1, lambda col, row: images[col // 8][col % 8, row]))
    for (layer, face, *_), img in zip(plan, images):
        c.check(f"slice{6 * layer + face}_level1", arr, SRC, img, level=1, slice=6 * layer + face)
    return c


# Views -----------------------------------------------------------------------------------------------------------

def view_of_2d_array():
    c = Case("textures_cube_array_view_of_2d_array", FAM, "2D array 4x4 x12 (Shared, replaceRegion per slice) viewed "
             "as a cube array (newTextureViewWithPixelFormat:textureType:CubeArray levels:0+1 slices:0+12): every "
             "texel centre of every face of both cubes sampled through texturecube_array (nearest, level(0))",
             w=48, h=16)
    parent = U.shared(c, SRC, 4, 4, ttype=wire.TEX_2D_ARRAY, array=12)
    _upload4(c, parent)
    view = c.view(parent, SRC, ttype=wire.TEX_CUBE_ARRAY, slices=(0, 12))
    _faces(c, view, 2, lambda layer, f, i, j: code4(6 * layer + f, i, j))
    return c


FS_FACE_2D = H + """
fragment float4 @FN@(V in [[stage_in]], texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]],
                     sampler s [[sampler(0)]]) {
    uint2 p = uint2(in.pos.xy);
    uint2 c = uint2(p.x % 4, p.y);
    float2 uv = (float2(c) + 0.5) / 4.0;
    switch (p.x / 4) {
        case 0: return a.sample(s, uv);
        case 1: return a.read(c);
        case 2: return b.sample(s, uv);
        default: return b.read(c);
    }
}
"""
FACE_VIEWS = (3, 10)    # cube 0 -Y, cube 1 +Z


def view_face_2d():
    c = Case("textures_cube_array_view_face_2d", FAM, "cube array 4x4, arrayLength 2 (Shared): 2D views of one face "
             "each (textureType 2D, slices 3+1 = cube 0 -Y and 10+1 = cube 1 +Z) sampled (nearest, texel centres) "
             "and read() through texture2d", w=16, h=4)
    parent = U.shared(c, SRC, 4, 4, ttype=wire.TEX_CUBE_ARRAY, array=2)
    _upload4(c, parent)
    va, vb = (c.view(parent, SRC, ttype=wire.TEX_2D, slices=(s, 1)) for s in FACE_VIEWS)
    t = c.texture(FMT, 16, 4)
    q = Quads(c, [FMT], fs=FS_FACE_2D)
    hd = q.rect(0, 0, 16, 4, ZERO4)
    c.commit(target_pass(t, 16, 4), q.bind(), wire.texture(FRAGMENT, 0, va), wire.texture(FRAGMENT, 1, vb),
             wire.sampler(FRAGMENT, 0, c.sampler()), q.draw(hd), wire.end())
    c.check("color", t, FMT, _grid(16, 4, 1, lambda x, y: unorm(code4(FACE_VIEWS[x // 8], x % 4, y))))
    return c


def view_cube():
    c = Case("textures_cube_array_view_cube", FAM, "cube array 4x4, arrayLength 2 (Shared): a cube view of cube 1 "
             "(textureType Cube, slices 6+6) with every texel centre of every face sampled through texturecube "
             "(nearest, level(0)): the view starts at slice 6", w=48, h=8)
    parent = U.shared(c, SRC, 4, 4, ttype=wire.TEX_CUBE_ARRAY, array=2)
    _upload4(c, parent)
    view = c.view(parent, SRC, ttype=wire.TEX_CUBE, slices=(6, 6))
    _faces(c, view, 1, lambda layer, f, i, j: code4(6 + f, i, j), SAMPLE_CUBE, "texturecube")
    return c


# Queries and read ------------------------------------------------------------------------------------------------

FS_QUERY_READ = H + """
fragment float4 @FN@(V in [[stage_in]], texturecube_array<float> t [[texture(0)]]) {
    uint2 p = uint2(in.pos.xy);
    if (p.y >= 42) {
        if (p.x >= 3) return float4(0.0, 0.0, 0.0, 1.0);
        return float4(float(t.get_width(p.x)), float(t.get_height(p.x)), float(t.get_array_size()),
                      float(t.get_num_mip_levels())) / 255.0;
    }
    uint l = p.y < 24 ? 0u : (p.y < 36 ? 1u : 2u);
    uint y = p.y - (p.y < 24 ? 0u : (p.y < 36 ? 24u : 36u));
    uint n = 8u >> l;
    if (p.x >= 6u * n) return float4(0.0, 0.0, 0.0, 1.0);
    return t.read(uint2(p.x % n, y % n), p.x / n, y / n, l);
}
"""
QUERY_ROWS = ((0, 0), (1, 24), (2, 36))    # level, first row


def query_read():
    c = Case("textures_cube_array_query_read", FAM, "cube array 8x8, 3 levels, arrayLength 3 (Shared): read(uint2, "
             "face, layer, level) of every texel of every face of every cube at levels 0, 1, 2 (one band per level, "
             "column = face * n + x, row = layer * n + y), and on the last two rows get_width(l), get_height(l) "
             "(l = 0, 1, 2), get_array_size() (MSL has no get_num_layers(): the cube count, 3) and "
             "get_num_mip_levels(), written as k/255", w=48, h=44)
    tex = U.shared(c, SRC, 8, 8, ttype=wire.TEX_CUBE_ARRAY, array=3, mips=3)
    for level in range(3):
        n = 8 >> level
        for s in range(18):
            c.upload(tex, slice_bytes(n, lambda i, j, s=s, level=level: code8(level, s, i, j)), n, n, level=level,
                     slice=s)
    t = c.texture(FMT, 48, 44)
    q = Quads(c, [FMT], fs=FS_QUERY_READ)
    hd = q.rect(0, 0, 48, 44, ZERO4)
    c.commit(target_pass(t, 48, 44), q.bind(), wire.texture(FRAGMENT, 0, tex), q.draw(hd), wire.end())

    def val(x, y):
        if y >= 42:
            return unorm((8 >> x, 8 >> x, 3, 3)) if x < 3 else CLEAR
        level, y0 = [r for r in QUERY_ROWS if y >= r[1]][-1]
        n, yy = 8 >> level, y - y0
        if x >= 6 * n:
            return CLEAR
        return unorm(code8(level, 6 * (yy // n) + x // n, x % n, yy % n))
    c.check("color", t, FMT, _grid(48, 44, 1, val))
    return c


# Gather ----------------------------------------------------------------------------------------------------------

# Face coordinates halfway between texel centres of a 4x4 face: the 2x2 footprint's top-left texel (i0, j0) is
# (0, 0), (1, 2) and (2, 1), half a texel from any footprint change and inside the face.
GATHER_AT = ((0.25, 0.25), (0.5, 0.75), (0.75, 0.5))


def gather_value(s, u, v):
    """Metal's gather (as Vulkan's OpImageGather and D3D's Gather): red of the bilinear footprint's texels
    (i0, j1), (i1, j1), (i1, j0), (i0, j0), i0 = floor(4u - 1/2), j0 = floor(4v - 1/2), j counting rows down."""
    i0, j0 = math.floor(4 * u - 0.5), math.floor(4 * v - 0.5)
    r = lambda i, j: code4(s, i, j)[0] / 255  # noqa: E731
    return (r(i0, j0 + 1), r(i0 + 1, j0 + 1), r(i0 + 1, j0), r(i0, j0))


def gather():
    c = Case("textures_cube_array_gather", FAM, "cube array 4x4, arrayLength 2 (Shared), red unique per texel and "
             "slice: t.gather(s, dir, layer) (component x, linear sampler) at three points per face of both cubes, "
             "each halfway between texel centres with its 2x2 footprint inside the face; the four reds written as "
             "(x, y, z, w) = (i0,j1), (i1,j1), (i1,j0), (i0,j0)", w=36, h=4)
    tex = U.shared(c, SRC, 4, 4, ttype=wire.TEX_CUBE_ARRAY, array=2)
    _upload4(c, tex)
    cells = [(U.cube_dir(f, u, v), layer, 0.0) for layer in range(2) for f in range(6) for u, v in GATHER_AT]
    t = _cells(c, tex, cells, 18, 2, [(0, c.sampler(wire.LINEAR, wire.LINEAR))], GATHER)
    c.check("color", t, FMT, _grid(18, 2, 2, lambda col, row: gather_value(6 * row + col // 3,
                                                                           *GATHER_AT[col % 3])))
    return c


# Blit copies -----------------------------------------------------------------------------------------------------

def _background(c, tex, n, slices, colour):
    for s in range(slices):
        c.upload(tex, slice_bytes(n, lambda i, j, s=s: tuple(round(v * 255) for v in colour(s))), n, n, slice=s)


# (source slice, source origin, size, destination slice, destination origin)
SLICE_COPIES = ((3, (0, 0), (4, 4), 8, (0, 0)), (10, (0, 0), (4, 4), 1, (0, 0)), (7, (1, 0), (2, 3), 4, (2, 1)))


def blit_slice():
    c = Case("textures_cube_array_blit_slice", FAM, "copyFromTexture:sourceSlice:...toTexture:destinationSlice: "
             "between two cube arrays 4x4, arrayLength 2 (Shared): slice 3 -> 8 and 10 -> 1 whole, and a 2x3 region "
             "of slice 7 at (1, 0) -> slice 4 at (2, 1); every destination slice read back (the others keep their "
             "uniform uploaded colour)", w=4, h=4)
    src = U.shared(c, SRC, 4, 4, ttype=wire.TEX_CUBE_ARRAY, array=2)
    _upload4(c, src)
    dst = U.shared(c, SRC, 4, 4, ttype=wire.TEX_CUBE_ARRAY, array=2)
    _background(c, dst, 4, 12, lambda s: PALETTE[s])
    c.commit([wire.copy_texture_to_texture(src, ss, 0, (sx, sy, 0), (w, h, 1), dst, ds, 0, (dx, dy, 0))
              for ss, (sx, sy), (w, h), ds, (dx, dy) in SLICE_COPIES])
    for s in range(12):
        img = Image(4, 4, PALETTE[s])
        for ss, (sx, sy), (w, h), ds, (dx, dy) in SLICE_COPIES:
            if ds == s:
                for y in range(h):
                    for x in range(w):
                        img[dx + x, dy + y] = unorm(code4(ss, sx + x, sy + y))
        c.check(f"dst_slice{s}", dst, SRC, img, slice=s)
    return c


def blit_to_2d():
    c = Case("textures_cube_array_blit_to_2d", FAM, "copyFromTexture from a cube array 4x4, arrayLength 2 (Shared) "
             "to 2D textures: slice 4 (cube 0 +Z) whole into a 4x4, and a 3x2 region of slice 9 (cube 1 -Y) at "
             "(1, 2) into an 8x8 at (4, 5); both read back (the rest of the 8x8 keeps its uploaded colour)",
             w=4, h=4)
    src = U.shared(c, SRC, 4, 4, ttype=wire.TEX_CUBE_ARRAY, array=2)
    _upload4(c, src)
    a = U.shared(c, SRC, 4, 4)
    _background(c, a, 4, 1, lambda s: PALETTE[10])
    b = U.shared(c, SRC, 8, 8)
    _background(c, b, 8, 1, lambda s: PALETTE[11])
    c.commit(wire.copy_texture_to_texture(src, 4, 0, (0, 0, 0), (4, 4, 1), a, 0, 0, (0, 0, 0)),
             wire.copy_texture_to_texture(src, 9, 0, (1, 2, 0), (3, 2, 1), b, 0, 0, (4, 5, 0)))
    c.check("face", a, SRC, _grid(4, 4, 1, lambda x, y: unorm(code4(4, x, y))))
    c.check("region", b, SRC, _grid(8, 8, 1, lambda x, y: unorm(code4(9, x - 3, y - 3)) if 4 <= x < 7 and 5 <= y < 7
                                    else PALETTE[11]))
    return c


CUBE_ARRAY_CASES = [upload_replace, upload_blit, lod, rtt_slice, view_of_2d_array, view_face_2d, view_cube,
                    query_read, gather, blit_slice, blit_to_2d]

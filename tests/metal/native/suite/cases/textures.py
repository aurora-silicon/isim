"""Textures: texture types (1D, 2D, 3D, cube, 2D array, cube array), mip levels chosen by level(), bias(),
gradient2d() and the implicit LOD, generateMipmaps, sampled pixel formats (plain, packed, sRGB, snorm, float,
integer through read()), compressed formats (one case each), texture views (format reinterpretation, sRGB,
level/slice subranges, swizzle, a 2D array as a cube), the descriptor swizzle, render to texture then sample
(a mip level, an array slice, a 3D plane, a cube face) and shadow-map compare sampling. The cube array
shapes Godot's Mobile renderer uses (uploads, explicit LOD, render to a slice, views, queries, gather, blits) are
in textures_cube_array.py (CUBE_ARRAY_CASES).

Sampled textures are made as an iOS app makes them (Shared storage, ShaderRead usage, TEX_REPLACE uploads).
Unless a case says otherwise, samples use a nearest sampler at texel centres, so every expectation is exact."""
from cases.common import *  # noqa: F401,F403
from cases import textures_util as U
from cases.textures_cube_array import CUBE_ARRAY_CASES
import case as C
import formats
from formats import FORMATS, DEPTH
from struct import pack

FMT = U.TARGET          # colour target (BGRA8Unorm)
SRC = "RGBA8Unorm"      # default sampled format
FAM = "textures"
H = U.FS_HEAD
ZERO4 = (0.0, 0.0, 0.0, 0.0)


def _fill(img, f, x0=0, y0=0, w=None, h=None):
    for y in range(y0, y0 + (h or img.h)):
        for x in range(x0, x0 + (w or img.w)):
            img[x, y] = f(x - x0, y - y0)
    return img


def _scaled(c, rect, tw, th):
    """A rectangle in a tw x th target's pixels -> the case's window coordinates (Quads maps those to NDC)."""
    sx, sy = c.w // tw, c.h // th
    if sx * tw != c.w or sy * th != c.h:
        raise ValueError("target size must divide the case size")
    x0, y0, x1, y1 = rect
    return (x0 * sx, y0 * sy, x1 * sx, y1 * sy)


# 2D, 1D, 3D, arrays ----------------------------------------------------------------------------------------------

def read_sample():
    c = Case("textures_2d_read_sample", FAM, "RGBA8Unorm 16x16: nearest sample() at texel centres (left) and "
             "read() (right) of the same texture", w=32, h=16)
    tex = U.shared(c, SRC, 16, 16)
    c.upload(tex, U.image_bytes(16, 16, U.pattern), 16, 16)
    t = U.sample_read(c, tex, 16, 16)
    c.check("color", t, FMT, U.sample_read_image(16, 16, U.pattern))
    return c


FS_1D = H + """
fragment float4 @FN@(V in [[stage_in]], texture1d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    uint x = uint(in.pos.x);
    uint w = t.get_width();
    return x < w ? t.sample(s, (float(x) + 0.5) / float(w)) : t.read(x - w);
}
"""


def tex_1d():
    c = Case("textures_1d", FAM, "1D RGBA8Unorm texture (16 texels): sample() (left) and read() (right)", w=32, h=4)
    tex = U.shared(c, SRC, 16, 1, ttype=wire.TEX_1D)
    f = lambda x, y: U.pattern(x, 0, 3)  # noqa: E731
    c.upload(tex, U.image_bytes(16, 1, f), 16, 1)
    t = c.texture(FMT, 32, 4)
    q = Quads(c, [FMT], fs=FS_1D)
    h = q.rect(0, 0, 32, 4, ZERO4)
    c.commit(target_pass(t, 32, 4), q.bind(), wire.texture(FRAGMENT, 0, tex), wire.sampler(FRAGMENT, 0, c.sampler()),
             q.draw(h), wire.end())
    c.check("color", t, FMT, _fill(Image(32, 4, None), lambda x, y: f(x % 16, 0)))
    return c


FS_LAYERED = H + """
fragment float4 @FN@(V in [[stage_in]], $T<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    uint2 p = uint2(in.pos.xy);
    uint k = p.x / 8, x = p.x % 8, y = p.y % 8;
    float2 uv = (float2(x, y) + 0.5) / 8.0;
    if (p.y < 8) return $SAMPLE;
    return $READ;
}
"""


def layered(kind):
    """8x8 RGBA8Unorm with 4 layers: a 3D texture (4 depth slices) or a 2D array (4 slices). Columns = layer;
    top row of cells samples, bottom row reads."""
    is3d = kind == "3d"
    c = Case(f"textures_{'3d' if is3d else '2d_array'}", FAM,
             f"{'3D 8x8x4' if is3d else '2D array 8x8 x4'} RGBA8Unorm: every layer by sample() (top) and read() "
             "(bottom)", w=32, h=16)
    f = lambda x, y, k: U.pattern(x, y, k + 1)  # noqa: E731
    if is3d:
        tex = U.shared(c, SRC, 8, 8, d=4, ttype=wire.TEX_3D)
        data = b"".join(U.image_bytes(8, 8, lambda x, y, k=k: f(x, y, k)) for k in range(4))
        c.upload(tex, data, 8, 8, d=4)
        src = FS_LAYERED.replace("$T", "texture3d").replace(
            "$SAMPLE", "t.sample(s, float3(uv, (float(k) + 0.5) / 4.0))").replace("$READ", "t.read(uint3(x, y, k))")
    else:
        tex = U.shared(c, SRC, 8, 8, ttype=wire.TEX_2D_ARRAY, array=4)
        for k in range(4):
            c.upload(tex, U.image_bytes(8, 8, lambda x, y, k=k: f(x, y, k)), 8, 8, slice=k)
        src = FS_LAYERED.replace("$T", "texture2d_array").replace("$SAMPLE", "t.sample(s, uv, k)").replace(
            "$READ", "t.read(uint2(x, y), k)")
    t = c.texture(FMT, 32, 16)
    q = Quads(c, [FMT], fs=src)
    h = q.rect(0, 0, 32, 16, ZERO4)
    c.commit(target_pass(t, 32, 16), q.bind(), wire.texture(FRAGMENT, 0, tex), wire.sampler(FRAGMENT, 0, c.sampler()),
             q.draw(h), wire.end())
    c.check("color", t, FMT, _fill(Image(32, 16, None), lambda x, y: f(x % 8, y % 8, x // 8)))
    return c


# Cube maps -------------------------------------------------------------------------------------------------------

FS_CUBE = H + """
fragment float4 @FN@(V in [[stage_in]], $T<float> t [[texture(0)]], sampler s [[sampler(0)]],
                     const device float4 *dirs [[buffer(1)]]) {
    uint2 p = uint2(in.pos.xy) / $CELL;
    return t.sample(s, dirs[p.y * $COLS + p.x].xyz$ARRAY, level(0.0));
}
"""


def _cube_draw(c, tex, dirs, cell, cols, rows, ttype="texturecube", array=""):
    w, h = cell * cols, cell * rows
    t = c.texture(FMT, w, h)
    q = Quads(c, [FMT], fs=FS_CUBE.replace("$T", ttype).replace("$CELL", str(cell)).replace("$COLS", str(cols))
              .replace("$ARRAY", array))
    hd = q.rect(0, 0, w, h, ZERO4)
    db = c.buffer(C.float4s(dirs))
    c.commit(target_pass(t, w, h), q.bind(), wire.buffer(FRAGMENT, 1, db), wire.texture(FRAGMENT, 0, tex),
             wire.sampler(FRAGMENT, 0, c.sampler()), q.draw(hd), wire.end())
    return t


FACE_SEL = [(0.1, 0.2), (0.9, 0.3), (0.35, 0.85), (0.6, 0.55)]


def cube_faces(view=False):
    """Uniform colour per face; four off-centre directions per face. Only face selection matters here."""
    name = "textures_view_array_as_cube" if view else "textures_cube_faces"
    about = ("2D array (4x4 x6) viewed as a cube (TEX_VIEW): face selection" if view else
             "cube 4x4: one colour per face, four off-axis directions per face (face selection only)")
    c = Case(name, FAM, about, w=24, h=16)
    if view:
        parent = U.shared(c, SRC, 4, 4, ttype=wire.TEX_2D_ARRAY, array=6)
    else:
        parent = U.shared(c, SRC, 4, 4, ttype=wire.TEX_CUBE)
    for f in range(6):
        c.upload(parent, U.image_bytes(4, 4, lambda x, y, f=f: PALETTE[f]), 4, 4, slice=f)
    tex = c.view(parent, SRC, ttype=wire.TEX_CUBE, slices=(0, 6)) if view else parent
    dirs = [U.cube_dir(f, *FACE_SEL[r]) for r in range(4) for f in range(6)]
    t = _cube_draw(c, tex, dirs, 4, 6, 4)
    c.check("color", t, FMT, _fill(Image(24, 16, None), lambda x, y: PALETTE[x // 4]))
    return c


def cube_orientation():
    """4x4 faces with a distinct colour per texel, sampled at every texel centre of every face through the
    direction U.cube_dir derives (Metal's face orientation)."""
    c = Case("textures_cube_orientation", FAM, "cube 4x4 with a distinct texel everywhere, sampled at each texel "
             "centre of each face: face orientation (s, t axes) per the Metal/Vulkan/D3D cube table", w=48, h=8)
    tex = U.shared(c, SRC, 4, 4, ttype=wire.TEX_CUBE)
    col = lambda f, i, j: (U.STEPS[f], U.STEPS[i], U.STEPS[j], 1.0)  # noqa: E731
    for f in range(6):
        c.upload(tex, U.image_bytes(4, 4, lambda x, y, f=f: col(f, x, y)), 4, 4, slice=f)
    # column = face * 4 + texel x, row = texel y; one 2x2 pixel cell per sample
    dirs = [U.cube_dir(f, (i + 0.5) / 4, (j + 0.5) / 4) for j in range(4) for f in range(6) for i in range(4)]
    t = _cube_draw(c, tex, dirs, 2, 24, 4)
    c.check("color", t, FMT, _fill(Image(48, 8, None), lambda x, y: col(x // 8, (x // 2) % 4, y // 2)))
    return c


def cube_array():
    c = Case("textures_cube_array", FAM, "cube array (2 cubes of 4x4): one colour per face and cube, sampled along "
             "each face's major axis", w=48, h=16)
    tex = U.shared(c, SRC, 4, 4, ttype=wire.TEX_CUBE_ARRAY, array=2)
    col = lambda cube, f: PALETTE[f] if cube == 0 else PALETTE[6 + f]  # noqa: E731
    for cube in range(2):
        for f in range(6):
            c.upload(tex, U.image_bytes(4, 4, lambda x, y, cube=cube, f=f: col(cube, f)), 4, 4, slice=6 * cube + f)
    dirs = [U.cube_dir(f, 0.3, 0.6) for f in range(6)] * 2   # row = cube index, same directions in both rows
    t = _cube_draw(c, tex, dirs, 8, 6, 2, "texturecube_array", ", p.y")
    c.check("color", t, FMT, _fill(Image(48, 16, None), lambda x, y: col(y // 8, x // 8)))
    return c


# Mipmaps ---------------------------------------------------------------------------------------------------------

FS_MIP_CELL = H + """
fragment float4 @FN@(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],
                     constant float4 &q [[buffer(0)]]) {
    uint lvl = uint(q.x);
    float2 c = floor(in.pos.xy) - float2(q.y, 0.0);
    if (q.z > 0.5) return t.read(uint2(c), lvl);
    return t.sample(s, (c + 0.5) / q.w, level(float(lvl)));
}
"""


def _mip_cells(c, tex, size, levels, w, h, read=True):
    """One cell per level at x offsets 0, size, size + size/2, ...: sample() with level(n) at the level's texel
    centres; with `read`, the same again at x + w/2 through read(coord, n)."""
    t = c.texture(FMT, w, h)
    q = Quads(c, [FMT], fs=FS_MIP_CELL)
    cells, x0 = [], 0
    for lvl in range(levels):
        s = size >> lvl
        for mode, off in ((0, 0), (1, w // 2)) if read else ((0, 0),):
            cells.append((lvl, x0 + off, s, q.rect(x0 + off, 0, x0 + off + s, s, (lvl, x0 + off, mode, s))))
        x0 += s
    smp = c.sampler(mip=wire.MIP_NEAREST)
    c.commit(target_pass(t, w, h), q.bind(), wire.texture(FRAGMENT, 0, tex), wire.sampler(FRAGMENT, 0, smp),
             [q.draw(hd) for *_, hd in cells], wire.end())
    return t, cells


def mip_level():
    c = Case("textures_mip_level", FAM, "16x16 RGBA8Unorm with 5 uploaded levels (distinct patterns): sample() with "
             "level(n) at each level's texel centres (left) and read(coord, n) (right)", w=64, h=16)
    tex = U.shared(c, SRC, 16, 16, mips=5)
    f = lambda lvl, x, y: U.pattern(x, y, 2 * lvl + 1)  # noqa: E731
    for lvl in range(5):
        s = 16 >> lvl
        c.upload(tex, U.image_bytes(s, s, lambda x, y, lvl=lvl: f(lvl, x, y)), s, s, level=lvl)
    t, cells = _mip_cells(c, tex, 16, 5, 64, 16)
    img = Image(64, 16, CLEAR)
    for lvl, x0, s, _ in cells:
        _fill(img, lambda x, y, lvl=lvl: f(lvl, x, y), x0, 0, s, s)
    c.check("color", t, FMT, img)
    return c


FS_LOD = H + """
fragment float4 @FN@(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],
                     constant float4 &q [[buffer(0)]]) {
    float2 uv = in.pos.xy * q.y;
    if (q.x < 0.5) return t.sample(s, uv);
    if (q.x < 1.5) return t.sample(s, uv, bias(q.z));
    return t.sample(s, uv, gradient2d(float2(q.y, 0.0), float2(0.0, q.y)));
}
"""


def mip_lod():
    """uv = position * 2^k / 32 on a 32x32 texture: 2^k texels per pixel, LOD k exactly (powers of two)."""
    c = Case("textures_mip_lod", FAM, "32x32 with 6 uniform levels, mip filter nearest: implicit LOD from "
             "derivatives (row 0), bias() (row 1), gradient2d() (row 2); integer LODs only", w=64, h=48)
    tex = U.uniform_mips(c, SRC, 32, 6)
    rows = [[(0, k, 0) for k in (-1, 0, 1, 2)],
            [(1, 0, 1), (1, 0, 3), (1, 2, -1), (1, 1, 10)],
            [(2, k, 0) for k in (-2, 1, 3, 5)]]
    t = c.texture(FMT, 64, 48)
    q = Quads(c, [FMT], fs=FS_LOD)
    img = Image(64, 48, None)
    hs = []
    for r, row in enumerate(rows):
        for i, (mode, k, b) in enumerate(row):
            hs.append(q.rect(16 * i, 16 * r, 16 * i + 16, 16 * r + 16, (mode, 2.0 ** k / 32, b, 0)))
            ref.fill_rect(img, 16 * i, 16 * r, 16 * i + 16, 16 * r + 16, U.mip_value(k + b, wire.MIP_NEAREST, 6))
    smp = c.sampler(mip=wire.MIP_NEAREST, address="Repeat")
    c.commit(target_pass(t, 64, 48), q.bind(), wire.texture(FRAGMENT, 0, tex), wire.sampler(FRAGMENT, 0, smp),
             [q.draw(hd) for hd in hs], wire.end())
    c.check("color", t, FMT, img)
    return c


def generate_mipmaps():
    c = Case("textures_generate_mipmaps", FAM, "generateMipmaps on uniform textures (RGBA8Unorm 16x16, RGBA16Float "
             "16x8): every level keeps the colour (exact for any box filter); levels read back with getBytes",
             w=16, h=16)
    a_col, b_col = (0.2, 0.4, 0.6, 0.8), (0.5, 0.25, 2.0, 1.0)
    a = U.shared(c, SRC, 16, 16, mips=5)
    b = U.shared(c, "RGBA16Float", 16, 8, mips=5)
    c.upload(a, U.image_bytes(16, 16, lambda x, y: a_col), 16, 16)
    c.upload(b, U.image_bytes(16, 8, lambda x, y: b_col, "RGBA16Float"), 16, 8)
    c.commit(wire.generate_mipmaps(a), wire.generate_mipmaps(b))
    for lvl in range(5):
        c.check(f"rgba8_level{lvl}", a, SRC, Image(16 >> lvl, 16 >> lvl, a_col), level=lvl)
        c.check(f"rgba16f_level{lvl}", b, "RGBA16Float", Image(16 >> lvl, max(8 >> lvl, 1), b_col), level=lvl)
    return c


# Pixel formats ---------------------------------------------------------------------------------------------------

FS_BITS = H + """
fragment float4 @FN@(V in [[stage_in]], texture2d<$S> t [[texture(0)]], sampler s [[sampler(0)]]) {
    uint2 p = uint2(in.pos.xy);
    uint w = t.get_width();
    uint2 c = uint2((p.x / 4) % w, p.y);
    $S4 v = $FETCH;
    uint bits = as_type<uint>(v[p.x % 4]);
    return float4(float(bits & 0xffu), float((bits >> 8) & 0xffu), float((bits >> 16) & 0xffu),
                  float(bits >> 24)) / 255.0;
}
"""
FETCH_FLOAT = ("p.x < 4 * w ? t.sample(s, (float2(c) + 0.5) / float2(float(w), float(t.get_height()))) "
               ": t.read(c)")

FLOAT_KINDS = ("half", "float", "rg11b10f", "rgb9e5")


def fmt_case(fmt):
    F = FORMATS[fmt]
    W = U.widths(fmt)
    pools = {} if F.kind == "rgb9e5" else {ch: U.pool(fmt, ch) for ch in W}
    if F.kind == "rgb9e5":
        def texel(x, y):
            return dict(zip("rgb", U.RGB9E5[(x + 2 * y) % len(U.RGB9E5)]))
    else:
        def texel(x, y):
            return {ch: pools[ch][(x + 2 * y + 3 * "rgba".index(ch)) % len(pools[ch])] for ch in W}
    data = b"".join(U.pack_raw(fmt, texel(x, y)) for y in range(8) for x in range(8))
    name = f"textures_fmt_{fmt.lower()}"
    if F.integer or F.kind in FLOAT_KINDS:
        # Each texel component's 32 bits are written as the 4 bytes of one BGRA8Unorm pixel (exact for any value):
        # 4 pixels per texel. Float formats: sample() (left half) and read() (right half); integer: read() only.
        sampled = not F.integer
        tw = 4 * 8 * (2 if sampled else 1)
        s = {"uint": "uint", "sint": "int"}.get(F.kind, "float")
        c = Case(name, FAM, f"{fmt} 8x8: " + ("nearest sample() (left) and read() (right)" if sampled else "read()")
                 + "; every component's 32-bit value written bit-exactly as the 4 bytes of a BGRA8Unorm pixel; "
                 "missing components read 0, alpha 1" + (", raw extremes included" if F.integer else ""), w=tw, h=8)
        tex = U.shared(c, fmt, 8, 8)
        c.upload(tex, data, 8, 8)
        t = c.texture(FMT, tw, 8)
        q = Quads(c, [FMT], fs=FS_BITS.replace("$S", s).replace("$FETCH", FETCH_FLOAT if sampled else "t.read(c)"))
        hd = q.rect(0, 0, tw, 8, ZERO4)
        c.commit(target_pass(t, tw, 8), q.bind(), wire.texture(FRAGMENT, 0, tex), wire.sampler(FRAGMENT, 0, c.sampler()),
                 q.draw(hd), wire.end())
        c.check("bits", t, FMT, _fill(Image(tw, 8, None), lambda x, y: U.bits_rgba(
            U.value(fmt, texel((x // 4) % 8, y))[x % 4], F.integer)))
        return c
    if F.kind == "srgb":
        target, tol, why = FMT, 1.0, ("tolerance 1: Metal leaves the precision of the sRGB decode open; the "
                                      "decoded linear value is re-quantized to unorm8")
    elif F.kind == "snorm":
        target, tol, why = FMT, 0.0, ("written as v * 0.4 + 0.6 to the unorm target (0 -> 153, -1 -> 51, exact); "
                                      "raw values keep 0.25 of a step from rounding; the most negative value reads "
                                      "-1.0")
    else:
        target, tol, why = FMT, 0.0, "raw values keep 0.25 of an 8-bit step from rounding: exact"
    c = Case(name, FAM, f"{fmt} 8x8: nearest sample() (left) and read() (right); {why}", w=16, h=8)
    tex = U.shared(c, fmt, 8, 8)
    c.upload(tex, data, 8, 8)
    remap = F.kind == "snorm"
    t = U.sample_read(c, tex, 8, 8, target, remap=remap)

    def val(x, y):
        v = U.value(fmt, texel(x, y))
        return tuple(e * 0.4 + 0.6 for e in v) if remap else v
    c.check("color", t, target, U.sample_read_image(8, 8, val), tol)
    return c


FORMAT_CASES = ["R8Unorm", "RG8Unorm", "A8Unorm", "BGRA8Unorm", "R16Unorm", "RG16Unorm", "RGBA16Unorm",
                "RGB10A2Unorm", "BGR10A2Unorm", "B5G6R5Unorm", "A1BGR5Unorm", "ABGR4Unorm", "BGR5A1Unorm",
                "RGBA8Unorm_sRGB", "BGRA8Unorm_sRGB",
                "R8Snorm", "RGBA8Snorm", "RG16Snorm", "RGBA16Snorm",
                "R16Float", "RG16Float", "RGBA16Float", "R32Float", "RG32Float", "RGBA32Float", "RG11B10Float",
                "RGB9E5Float",
                "R8Uint", "RGBA8Uint", "R16Uint", "RGBA16Uint", "R32Uint", "RG32Uint", "RGBA32Uint", "RGB10A2Uint",
                "R8Sint", "RGBA16Sint", "R32Sint", "RGBA32Sint"]


# Compressed formats ----------------------------------------------------------------------------------------------

# MTLPixelFormat raw values
BC1, BC3, BC4, BC5, BC7 = 130, 134, 140, 142, 152
EAC_R11, ETC2_RGB8, ASTC_4X4 = 170, 180, 204


def _blocks_case(name, about, raw, block_bytes, blocks):
    """8x8 texture of 2x2 blocks; blocks[by][bx] = (bytes, texels) with texels[(x, y)] or a 16-list (4y + x)."""
    c = Case(name, FAM, about, w=16, h=8)
    tex = U.shared(c, raw, 8, 8)
    data = b"".join(blocks[by][bx][0] for by in range(2) for bx in range(2))
    c.upload(tex, data, 8, 8, bpr=2 * block_bytes, bpi=len(data))

    def val(x, y):
        tx = blocks[y // 4][x // 4][1]
        k = (x % 4, y % 4)
        return tx[k] if isinstance(tx, dict) else tx[4 * k[1] + k[0]]
    t = U.sample_read(c, tex, 8, 8)
    c.check("color", t, FMT, U.sample_read_image(8, 8, val))
    return c


def bc1():
    p5, p6 = U.endpoint_pool(5), U.endpoint_pool(6)
    blk = [[U.bc1_block((31, 63, 0), (0, 0, 31), [(k * 5 + k // 4) % 2 for k in range(16)]),
            U.bc1_block((p5[9], p6[20], p5[12]), (p5[2], p6[5], p5[14]), [(k + k // 4) % 2 for k in range(16)])],
           [U.bc1_block((0, p6[10], 31), (31, 63, p5[6]), [(0, 1, 3)[(k * 7) % 3] for k in range(16)]),
            U.bc1_block((p5[4], p6[30], p5[8]), (p5[4], p6[30], p5[8]), [(0, 3)[(k // 2) % 2] for k in range(16)])]]
    return _blocks_case("textures_bc1", "BC1_RGBA 8x8 (2x2 blocks): endpoint texels in 4-colour mode, endpoints and "
                        "transparent black (index 3) in 3-colour mode; endpoints exact under any 565 expansion",
                        BC1, 8, blk)


ALPHA_BLOCKS = [(204, 51, (0, 1)), (0, 153, (0, 1, 6, 7)), (255, 255, (0, 6, 7)), (102, 0, (0, 1))]


def _alpha(i, salt=0):
    a0, a1, ids = ALPHA_BLOCKS[i]
    return U.bc_alpha_block(a0, a1, [ids[(k * 3 + k // 4 + salt) % len(ids)] for k in range(16)])


def bc3():
    p5, p6 = U.endpoint_pool(5), U.endpoint_pool(6)
    colors = [((31, 63, 0), (0, 0, 31)), ((p5[9], p6[20], p5[12]), (p5[2], p6[5], p5[14])),
              ((31, 0, 31), (0, 63, 0)), ((p5[13], p6[2], p5[5]), (p5[1], p6[31], p5[10]))]
    blk = [[None, None], [None, None]]
    for i in range(4):
        cb, ct = U.bc1_block(*colors[i], [(k * 3 + i) % 2 for k in range(16)])
        ab, at = _alpha(i)
        blk[i // 2][i % 2] = (ab + cb, [col[:3] + (a,) for col, a in zip(ct, at)])
    return _blocks_case("textures_bc3", "BC3_RGBA 8x8: colour endpoints (indices 0/1) with alpha endpoints and, for "
                        "a0 <= a1, the 0 and 255 alpha codes (indices 6, 7)", BC3, 16, blk)


def bc4():
    blk = [[None, None], [None, None]]
    for i in range(4):
        b, at = _alpha(i)
        blk[i // 2][i % 2] = (b, [(a, 0.0, 0.0, 1.0) for a in at])
    return _blocks_case("textures_bc4", "BC4_RUnorm 8x8: endpoint texels and the 0/255 codes; reads (r, 0, 0, 1)",
                        BC4, 8, blk)


def bc5():
    blk = [[None, None], [None, None]]
    for i in range(4):
        rb, rt = _alpha(i)
        gb, gt = _alpha(3 - i, salt=1)
        blk[i // 2][i % 2] = (rb + gb, [(r, g, 0.0, 1.0) for r, g in zip(rt, gt)])
    return _blocks_case("textures_bc5", "BC5_RGUnorm 8x8: two BC4 blocks per block (red, green); reads (r, g, 0, 1)",
                        BC5, 16, blk)


def bc7():
    ends = [((0, 102, 204, 254), (255, 51, 153, 255)), ((204, 0, 52, 128), (1, 255, 77, 255)),
            ((254, 254, 0, 254), (101, 1, 255, 151)), ((52, 152, 102, 200), (255, 255, 255, 255))]
    blk = [[None, None], [None, None]]
    for i, (e0, e1) in enumerate(ends):
        idx = [0] + [(0, 15)[(k + i + k // 4) % 2] for k in range(1, 16)]
        blk[i // 2][i % 2] = U.bc7_mode6(e0, e1, idx)
    return _blocks_case("textures_bc7", "BC7_RGBAUnorm 8x8: mode 6 blocks (7-bit endpoints + p-bits), endpoint "
                        "texels only (indices 0 and 15)", BC7, 16, blk)


def etc2():
    specs = [(False, (8, 2, 12), (15, 0, 5), 0, 3, 0), (False, (1, 14, 7), (6, 6, 6), 5, 1, 1),
             (True, (20, 10, 3), (-3, 2, 3), 2, 4, 0), (True, (31, 0, 16), (0, 3, -4), 7, 6, 1)]
    blk = [[None, None], [None, None]]
    for i, (diff, a, b, t1, t2, flip) in enumerate(specs):
        idx = {(x, y): (x + 2 * y + i) % 4 for x in range(4) for y in range(4)}
        blk[i // 2][i % 2] = U.etc2_rgb_block(diff, a, b, t1, t2, flip, idx)
    return _blocks_case("textures_etc2_rgb8", "ETC2_RGB8 8x8: individual and differential mode blocks, both flip "
                        "orientations, all four modifiers incl. clamping; integer decode, exact", ETC2_RGB8, 8, blk)


def eac_r11():
    specs = [(128, 1), (255, 15), (0, 15), (60, 3)]
    blk = [[None, None], [None, None]]
    for i, (base, mult) in enumerate(specs):
        good = [j for j in range(8) if U.eac_r11_ok(U.eac_r11_value(base, mult, j))]
        idx = {(x, y): good[(x + 3 * y + i) % len(good)] for x in range(4) for y in range(4)}
        blk[i // 2][i % 2] = U.eac_r11_block(base, mult, idx)
    return _blocks_case("textures_eac_r11", "EAC_R11Unorm 8x8: modifier table 0, multipliers 1..15 incl. clamping; "
                        "11-bit values kept 0.25 of an 8-bit step from rounding; reads (r, 0, 0, 1)",
                        EAC_R11, 8, blk)


def astc():
    cols = [(255, 0, 51, 255), (102, 204, 153, 0), (0, 0, 0, 255), (51, 102, 255, 204)]
    blk = [[None, None], [None, None]]
    for i, col in enumerate(cols):
        b, v = U.astc_void_extent(col)
        blk[i // 2][i % 2] = (b, [v] * 16)
    return _blocks_case("textures_astc_4x4_ldr", "ASTC_4x4_LDR 8x8: one LDR void-extent (constant colour) block per "
                        "4x4 tile", ASTC_4X4, 16, blk)


# Views and swizzles ----------------------------------------------------------------------------------------------

FS_TWO = H + """
fragment $R4 @FN@(V in [[stage_in]], texture2d<$S> a [[texture(0)]], texture2d<$S> b [[texture(1)]],
                  sampler s [[sampler(0)]]) {
    uint2 p = uint2(in.pos.xy);
    uint2 c = uint2(p.x % 8, p.y);
    if (p.x < 8) return $OPA;
    return $OPB;
}
"""


def _two(c, ta, tb, target, sampled=True):
    """16x8 target: the left half shows 8x8 texture `ta`, the right half `tb` (nearest sample() or read())."""
    s = "uint" if target.endswith("Uint") else "float"
    op = "$T.sample(s, (float2(c) + 0.5) / 8.0)" if sampled else "$T.read(c)"
    src = (FS_TWO.replace("$R4", s + "4").replace("$S", s).replace("$OPA", op.replace("$T", "a"))
           .replace("$OPB", op.replace("$T", "b")))
    t = c.texture(target, 16, 8)
    q = Quads(c, [target], fs=src)
    hd = q.rect(0, 0, 16, 8, ZERO4)
    c.commit(target_pass(t, 16, 8), q.bind(), wire.texture(FRAGMENT, 0, ta), wire.texture(FRAGMENT, 1, tb),
             wire.sampler(FRAGMENT, 0, c.sampler()), q.draw(hd), wire.end())
    return t


FS_REINTERPRET = H + """
fragment float4 @FN@(V in [[stage_in]], texture2d<uint> a [[texture(0)]], texture2d<uint> b [[texture(1)]]) {
    uint2 p = uint2(in.pos.xy);
    uint2 c = uint2(p.x % 8, p.y);
    if (p.x < 8) return float4(a.read(c)) / 255.0;
    uint bits = b.read(c).r;
    return float4(float(bits & 0xffu), float((bits >> 8) & 0xffu), float((bits >> 16) & 0xffu),
                  float(bits >> 24)) / 255.0;
}
"""


def view_reinterpret():
    c = Case("textures_view_reinterpret", FAM, "RGBA8Unorm (PixelFormatView usage) viewed as RGBA8Uint (left: each "
             "uint byte written as k/255) and R32Uint (right: the word's 4 bytes, least significant in red): both "
             "reproduce the stored bytes exactly", w=16, h=8)
    parent = U.shared(c, SRC, 8, 8, usage=wire.READ | wire.PIXEL_VIEW)
    c.upload(parent, U.image_bytes(8, 8, U.pattern), 8, 8)
    t = c.texture(FMT, 16, 8)
    q = Quads(c, [FMT], fs=FS_REINTERPRET)
    hd = q.rect(0, 0, 16, 8, ZERO4)
    c.commit(target_pass(t, 16, 8), q.bind(), wire.texture(FRAGMENT, 0, c.view(parent, "RGBA8Uint")),
             wire.texture(FRAGMENT, 1, c.view(parent, "R32Uint")), q.draw(hd), wire.end())
    c.check("bytes", t, FMT, _fill(Image(16, 8, None), lambda x, y: U.pattern(x % 8, y)))
    return c


def view_srgb():
    c = Case("textures_view_srgb", FAM, "RGBA8Unorm sampled directly (left, exact) and through an RGBA8Unorm_sRGB "
             "view (right: decoded to linear; tolerance 1 as the sRGB decode precision is open)", w=16, h=8)
    parent = U.shared(c, SRC, 8, 8, usage=wire.READ | wire.PIXEL_VIEW)
    c.upload(parent, U.image_bytes(8, 8, U.pattern), 8, 8)
    t = _two(c, parent, c.view(parent, "RGBA8Unorm_sRGB"), FMT)
    srgb = lambda v: tuple(formats.srgb_decode(e) for e in v[:3]) + (v[3],)  # noqa: E731
    c.check("linear", t, FMT, _fill(Image(8, 8, None), U.pattern))
    c.check("srgb", t, FMT, _fill(Image(8, 8, None), lambda x, y: srgb(U.pattern(x, y))), 1.0, x=8)
    return c


FS_SUBRANGE = H + """
fragment float4 @FN@(V in [[stage_in]], texture2d<float> a [[texture(0)]], texture2d_array<float> b [[texture(1)]],
                     sampler s [[sampler(0)]]) {
    uint2 p = uint2(in.pos.xy);
    if (p.x < 8) return a.sample(s, (float2(p) + 0.5) / 8.0);
    if (p.x < 16) return b.sample(s, (float2(p.x - 8, p.y) + 0.5) / 8.0, 0, level(0.0));
    if (p.x < 20 && p.y < 4) return b.sample(s, (float2(p.x - 16, p.y) + 0.5) / 4.0, 1, level(1.0));
    if (p.x >= 24) return b.read(uint2(p.x - 24, p.y), 1, 0);
    return float4(0.0, 0.0, 0.0, 1.0);
}
"""


def view_subrange():
    c = Case("textures_view_subrange", FAM, "2D array 16x16, 3 levels x 3 slices: a 2D view of level 1 slice 2, and "
             "a 2D-array view of levels 1..2 x slices 1..2 sampled with level()/slice and read()", w=32, h=8)
    parent = U.shared(c, SRC, 16, 16, ttype=wire.TEX_2D_ARRAY, mips=3, array=3)
    f = lambda lvl, s, x, y: U.pattern(x, y, 1 + 3 * lvl + s)  # noqa: E731
    for lvl in range(3):
        for s in range(3):
            n = 16 >> lvl
            c.upload(parent, U.image_bytes(n, n, lambda x, y, lvl=lvl, s=s: f(lvl, s, x, y)), n, n, level=lvl, slice=s)
    va = c.view(parent, SRC, ttype=wire.TEX_2D, levels=(1, 1), slices=(2, 1))
    vb = c.view(parent, SRC, ttype=wire.TEX_2D_ARRAY, levels=(1, 2), slices=(1, 2))
    t = c.texture(FMT, 32, 8)
    q = Quads(c, [FMT], fs=FS_SUBRANGE)
    hd = q.rect(0, 0, 32, 8, ZERO4)
    c.commit(target_pass(t, 32, 8), q.bind(), wire.texture(FRAGMENT, 0, va), wire.texture(FRAGMENT, 1, vb),
             wire.sampler(FRAGMENT, 0, c.sampler(mip=wire.MIP_NEAREST)), q.draw(hd), wire.end())

    def val(x, y):
        if x < 8:
            return f(1, 2, x, y)
        if x < 16:
            return f(1, 1, x - 8, y)
        if x < 20 and y < 4:
            return f(2, 2, x - 16, y)
        if x >= 24:
            return f(1, 2, x - 24, y)
        return CLEAR
    c.check("color", t, FMT, _fill(Image(32, 8, None), val))
    return c


SWZ_A = wire.swizzle(wire.SW_BLUE, wire.SW_RED, wire.SW_ONE, wire.SW_ZERO)
SWZ_B = wire.swizzle(wire.SW_ALPHA, wire.SW_ALPHA, wire.SW_GREEN, wire.SW_RED)


def view_swizzle():
    c = Case("textures_view_swizzle", FAM, "RGBA8Unorm through two swizzled views (b,r,1,0 left; a,a,g,r right)",
             w=16, h=8)
    parent = U.shared(c, SRC, 8, 8, usage=wire.READ | wire.PIXEL_VIEW)
    c.upload(parent, U.image_bytes(8, 8, U.pattern), 8, 8)
    t = _two(c, c.view(parent, SRC, swz=SWZ_A), c.view(parent, SRC, swz=SWZ_B), FMT)
    c.check("color", t, FMT, _fill(Image(16, 8, None),
                                   lambda x, y: U.swizzled(U.pattern(x % 8, y), SWZ_A if x < 8 else SWZ_B)))
    return c


def desc_swizzle():
    c = Case("textures_desc_swizzle", FAM, "texture descriptor swizzle (ShaderRead-only textures): RGBA8Unorm as "
             "(g,a,1,r) left, R8Unorm as (r,r,r,1) right, through sample()", w=16, h=8)
    swz_a = wire.swizzle(wire.SW_GREEN, wire.SW_ALPHA, wire.SW_ONE, wire.SW_RED)
    swz_b = wire.swizzle(wire.SW_RED, wire.SW_RED, wire.SW_RED, wire.SW_ONE)
    ta = U.shared(c, SRC, 8, 8, swz=swz_a)
    c.upload(ta, U.image_bytes(8, 8, U.pattern), 8, 8)
    tb = U.shared(c, "R8Unorm", 8, 8, swz=swz_b)
    c.upload(tb, U.image_bytes(8, 8, U.pattern, "R8Unorm"), 8, 8)
    t = _two(c, ta, tb, FMT)
    r8 = lambda v: (v[0], 0.0, 0.0, 1.0)  # noqa: E731
    c.check("color", t, FMT, _fill(Image(16, 8, None), lambda x, y: U.swizzled(U.pattern(x, y), swz_a) if x < 8 else
                                   U.swizzled(r8(U.pattern(x - 8, y)), swz_b)))
    return c


# Render to texture -----------------------------------------------------------------------------------------------

FS_SCALE = H + """
fragment float4 @FN@(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    return t.sample(s, in.pos.xy / 64.0);
}
"""


def rtt():
    c = Case("textures_rtt", FAM, "render three rectangles into a 32x32 texture, then sample it (nearest, 2x "
             "magnified) in a second pass of the same command buffer", w=64, h=64)
    a = c.texture(FMT, 32, 32)
    q1 = Quads(c, [FMT])
    rects = [((4, 4, 20, 12), PALETTE[0]), ((10, 8, 30, 28), PALETTE[2]), ((0, 24, 8, 32), PALETTE[6])]
    hs = [q1.rect(*_scaled(c, r, 32, 32), col) for r, col in rects]
    clear = (0.2, 0.4, 0.6, 1.0)
    img_a = Image(32, 32, clear)
    for r, col in rects:
        ref.fill_rect(img_a, *r, col)
    t = c.texture(FMT, 64, 64)
    q2 = Quads(c, [FMT], fs=FS_SCALE)
    hd = q2.rect(0, 0, 64, 64, ZERO4)
    c.commit(target_pass(a, 32, 32, clear=clear), q1.bind(), [q1.draw(h) for h in hs], wire.end(),
             target_pass(t, 64, 64), q2.bind(), wire.texture(FRAGMENT, 0, a), wire.sampler(FRAGMENT, 0, c.sampler()),
             q2.draw(hd), wire.end())
    c.check("color", t, FMT, _fill(Image(64, 64, None), lambda x, y: img_a[x // 2, y // 2]))
    return c


def rtt_mip():
    c = Case("textures_rtt_mip", FAM, "render into levels 0, 1 and 2 of a 32x32 texture (attachment level), then "
             "sample each level with level(n) at its texel centres", w=64, h=32)
    a = c.texture(FMT, 32, 32, mips=3)
    q1 = Quads(c, [FMT])
    plan = [(PALETTE[6], (4, 4, 28, 12), PALETTE[0]), (PALETTE[7], (2, 2, 10, 14), PALETTE[1]),
            (PALETTE[8], (1, 5, 7, 7), PALETTE[2])]
    hs = [q1.rect(*_scaled(c, r, 32 >> lvl, 32 >> lvl), col) for lvl, (_, r, col) in enumerate(plan)]
    cmds, images = [], []
    for lvl, (clear, r, col) in enumerate(plan):
        n = 32 >> lvl
        cmds += [wire.render_pass([Attachment(a, level=lvl, clear=clear)], n, n), q1.bind(), q1.draw(hs[lvl]),
                 wire.end()]
        img = Image(n, n, clear)
        ref.fill_rect(img, *r, col)
        images.append(img)
    c.commit(cmds)
    t, cells = _mip_cells(c, a, 32, 3, 64, 32, read=False)
    img = Image(64, 32, CLEAR)
    for lvl, x0, s, _ in cells:
        _fill(img, lambda x, y, lvl=lvl: images[lvl][x, y], x0, 0, s, s)
    c.check("color", t, FMT, img)
    return c


FS_SLICES = H + """
fragment float4 @FN@(V in [[stage_in]], texture2d_array<float> a [[texture(0)]], texture3d<float> v [[texture(1)]],
                     sampler s [[sampler(0)]]) {
    uint2 p = uint2(in.pos.xy);
    float2 uv = (float2(p.x % 16, p.y) + 0.5) / 16.0;
    if (p.x < 16) return a.sample(s, uv, 1);
    return v.sample(s, float3(uv, 2.5 / 4.0));
}
"""


def rtt_slices():
    c = Case("textures_rtt_slices", FAM, "render into slice 1 of a 2D array, depth plane 2 of a 3D texture and face 4 "
             "(+Z) of a cube (16x16 each); sample the first two, read the cube face back", w=32, h=16)
    arr = c.texture(FMT, 16, 16, ttype=wire.TEX_2D_ARRAY, array=3)
    vol = c.texture(FMT, 16, 16, d=4, ttype=wire.TEX_3D)
    cube = c.texture(FMT, 16, 16, ttype=wire.TEX_CUBE)
    q1 = Quads(c, [FMT])
    plan = [(Attachment(arr, slice=1, clear=PALETTE[9]), (2, 3, 9, 12), PALETTE[3]),
            (Attachment(vol, plane=2, clear=PALETTE[10]), (5, 1, 15, 6), PALETTE[4]),
            (Attachment(cube, slice=4, clear=PALETTE[11]), (0, 8, 7, 16), PALETTE[5])]
    hs = [q1.rect(*_scaled(c, r, 16, 16), col) for _, r, col in plan]
    cmds, images = [], []
    for (att, r, col), hd in zip(plan, hs):
        cmds += [wire.render_pass([att], 16, 16), q1.bind(), q1.draw(hd), wire.end()]
        img = Image(16, 16, att.clear)
        ref.fill_rect(img, *r, col)
        images.append(img)
    t = c.texture(FMT, 32, 16)
    q2 = Quads(c, [FMT], fs=FS_SLICES)
    hd = q2.rect(0, 0, 32, 16, ZERO4)
    cmds += [target_pass(t, 32, 16), q2.bind(), wire.texture(FRAGMENT, 0, arr), wire.texture(FRAGMENT, 1, vol),
             wire.sampler(FRAGMENT, 0, c.sampler()), q2.draw(hd), wire.end()]
    c.commit(cmds)
    c.check("sampled", t, FMT, _fill(Image(32, 16, None), lambda x, y: images[x // 16][x % 16, y]))
    c.check("cube_face4", cube, FMT, images[2], slice=4)
    return c


FS_SHADOW = H + """
fragment float4 @FN@(V in [[stage_in]], depth2d<float> d [[texture(0)]], sampler s [[sampler(0)]]) {
    uint2 p = uint2(in.pos.xy);
    if (p.x < 32) {
        float lit = d.sample_compare(s, (float2(p) + 0.5) / 32.0, 0.5);
        return float4(lit, lit, lit, 1.0);
    }
    uint bits = as_type<uint>(d.read(uint2(p.x - 32, p.y)));
    return float4(float(bits & 0xffu), float((bits >> 8) & 0xffu), float((bits >> 16) & 0xffu),
                  float(bits >> 24)) / 255.0;
}
"""


def shadow_map():
    c = Case("textures_shadow_map", FAM, "Depth32Float shadow map drawn in a first pass, then sample_compare "
             "(LessEqual, reference 0.5) on depth2d (left) and read() of the depth, its float bits written as the "
             "4 bytes of a BGRA8Unorm pixel (right)", w=64, h=32)
    d = c.texture("Depth32Float", 32, 32)
    cmds, depth = U.depth_pass(c, d, 32, 32, [((8, 8, 24, 24), 0.3), ((0, 16, 8, 32), 0.6)])
    t = c.texture(FMT, 64, 32)
    q2 = Quads(c, [FMT], fs=FS_SHADOW)
    hd = q2.rect(0, 0, 64, 32, ZERO4)
    smp = c.sampler(compare="LessEqual")
    c.commit(cmds, target_pass(t, 64, 32), q2.bind(), wire.texture(FRAGMENT, 0, d), wire.sampler(FRAGMENT, 0, smp),
             q2.draw(hd), wire.end())

    def val(x, y):
        z = depth[y][x % 32]
        if x < 32:
            lit = 1.0 if ref.compare("LessEqual", 0.5, z) else 0.0
            return (lit, lit, lit, 1.0)
        return U.bits_rgba(z)
    c.check("color", t, FMT, _fill(Image(64, 32, None), val))
    return c


CASES = [read_sample, tex_1d, lambda: layered("3d"), lambda: layered("array"), cube_faces, cube_orientation,
         cube_array, mip_level, mip_lod, generate_mipmaps,
         *[(lambda f=f: fmt_case(f)) for f in FORMAT_CASES],
         bc1, bc3, bc4, bc5, bc7, etc2, eac_r11, astc,
         view_reinterpret, view_srgb, view_subrange, view_swizzle, lambda: cube_faces(view=True), desc_swizzle,
         rtt, rtt_mip, rtt_slices, shadow_map, *CUBE_ARRAY_CASES]

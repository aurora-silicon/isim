"""ETC2 and EAC textures kept compressed on the host: the wire path a build takes where mtlvk holds the format
(FMT_HOLDS) and simshim lets MTLSimDriver send the app's blocks as they are (host/simshim/compat/simshim_etc.h), for
every ETC2/EAC format.

Two textures per format: 16x16 with 5 levels (level 0 = one hand-made block per block mode: individual,
differential, T, H, planar, punch-through, every EAC multiplier 0..15 and table 0..15; the smaller levels seeded
random blocks) and 10x6 with 4 levels (not a multiple of 4, with 2x1 and 1x1 levels inside one block; seeded random
blocks). Blocks and expected values come from suite/etc2.py, a decoder written from the Khronos specification.

textures_etc2_<format>_sample: the blocks uploaded twice, by a blit from a buffer (copyFromBuffer:toTexture:) and
by TEX_REPLACE (replaceRegion:). A kernel reads them at the same points: read() and nearest sampling of every texel
of every level, then bilinear, and trilinear at LOD fractions 1/4, 1/2, 3/4 between every two levels, at coordinates
whose filter weights are exact (points()).
- ETC2 RGB8/RGB8A1 and EAC RGBA8 (and sRGB): next to a twin holding the decoded texels in the format MTLSimDriver
  decodes to (RGBA8Unorm[_sRGB]), read at the same points. Both uploads bit-identical to the twin at every point, and
  the codes read (rint(255 v), through the sRGB curve for the sRGB forms) equal to the decoder's exactly at read and
  nearest points, within 1 bilinear and 2 trilinear.
- EAC R11/RG11: both uploads identical to each other; values exactly c/2047 (unorm) or c/1023 (snorm) as floats at
  read and nearest points, within 2/2047 filtered. Those are the values an Apple M3 Max reads under macOS 27.0.1:
  the decoder's 11-bit values are checked texel for texel against metal2vulkan's recordings of it
  (tests/metal/native/test_etc2.py). MTLSimDriver's decode path stores R16/RG16 codes, which read k/65535 (k/32767)
  and differ from those for most codes, so no twin is compared for them.
textures_etc2_<format>_copy: the blocks back, byte for byte, through a blit to a buffer and through a
texture-to-texture blit and then a blit to a buffer, for every level (sub-block levels included).

A family of the extended set."""
from fractions import Fraction as Fr
from struct import pack
import math

from cases.common import *  # noqa: F401,F403
import etc2 as E
import formats
import wire

FAM = "textures"
LAYOUTS = ((16, 16, 5), (10, 6, 4))
EIGHT_BIT = (E.EAC_RGBA8, E.EAC_RGBA8_SRGB, E.ETC2_RGB8, E.ETC2_RGB8_SRGB, E.ETC2_RGB8A1, E.ETC2_RGB8A1_SRGB)
ELEVEN = E.ELEVEN_BIT
# the format MTLSimDriver decodes each 8-bit one to (and the twin's)
TWIN = {E.EAC_RGBA8: "RGBA8Unorm", E.EAC_RGBA8_SRGB: "RGBA8Unorm_sRGB", E.ETC2_RGB8: "RGBA8Unorm",
        E.ETC2_RGB8_SRGB: "RGBA8Unorm_sRGB", E.ETC2_RGB8A1: "RGBA8Unorm", E.ETC2_RGB8A1_SRGB: "RGBA8Unorm_sRGB"}
READ, NEAREST, LINEAR, TRILINEAR = 0, 1, 2, 3


def level_size(w, h, lvl):
    return max(w >> lvl, 1), max(h >> lvl, 1)


def level_blocks(fmt, w, h, levels):
    """[bytes of level l]: rows of blocks, no padding."""
    out = []
    for lvl in range(levels):
        lw, lh = level_size(w, h, lvl)
        n = E.blocks_across(lw) * E.blocks_across(lh)
        if lvl == 0 and (w, h) == (16, 16):
            out.append(b"".join(E.mode_blocks(fmt)))
        else:
            seed = 0xE7C21000 + (fmt << 8) + (w << 4) + lvl
            out.append(E.xorshift_blocks(seed, n, E.block_bytes(fmt)))
    return out


def srgb_to_linear(c):
    s = c / 255.0
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


def linear_to_srgb(v):
    v = min(max(v, 0.0), 1.0)
    return v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def value(fmt, t):
    """What a shader reads for decoded texel t (float RGBA)."""
    if fmt in ELEVEN:
        d = 1023 if fmt in (E.EAC_R11_SNORM, E.EAC_RG11_SNORM) else 2047
        v = [max(Fr(c, d), Fr(-1)) for c in t] + [Fr(0)] * (2 - len(t))
        return (v[0], v[1], Fr(0), Fr(1))
    if fmt in E.SRGB:
        return tuple(srgb_to_linear(c) for c in t[:3]) + (Fr(t[3], 255),)
    return tuple(Fr(c, 255) for c in t)


def code(fmt, v):
    """The 8-bit codes the kernel makes of a value read from an 8-bit format."""
    if fmt in E.SRGB:
        return tuple(int(math.floor(255 * linear_to_srgb(float(c)) + 0.5)) for c in v[:3]) + \
            (int(math.floor(255 * float(v[3]) + 0.5)),)
    return tuple(int(math.floor(255 * c + Fr(1, 2))) for c in v)


class Levels:
    """The decoded texels of one texture: texel(l, x, y) with clamp-to-edge."""
    def __init__(self, fmt, w, h, levels, blocks):
        self.fmt, self.w, self.h, self.levels = fmt, w, h, levels
        self.tex = [E.decode(fmt, blocks[lvl], *level_size(w, h, lvl)) for lvl in range(levels)]

    def texel(self, lvl, x, y):
        lw, lh = level_size(self.w, self.h, lvl)
        x, y = min(max(x, 0), lw - 1), min(max(y, 0), lh - 1)
        return value(self.fmt, self.tex[lvl][y * lw + x])

    def bilinear(self, lvl, u, v):
        lw, lh = level_size(self.w, self.h, lvl)
        tu, tv = u * lw - Fr(1, 2), v * lh - Fr(1, 2)
        x0, y0 = math.floor(tu), math.floor(tv)
        a, b = tu - x0, tv - y0
        c = [self.texel(lvl, x0 + i, y0 + j) for j in (0, 1) for i in (0, 1)]
        return tuple((1 - a) * (1 - b) * c[0][k] + a * (1 - b) * c[1][k] + (1 - a) * b * c[2][k] + a * b * c[3][k]
                     for k in range(4))

    def expect(self, p):
        u, v, lod, mode = p
        if mode == READ:
            return self.texel(lod, u, v)
        if mode == NEAREST:
            lw, lh = level_size(self.w, self.h, lod)
            return self.texel(lod, math.floor(u * lw), math.floor(v * lh))
        if mode == LINEAR:
            return self.bilinear(lod, u, v)
        lvl, f = math.floor(lod), lod - math.floor(lod)
        a, b = self.bilinear(lvl, u, v), self.bilinear(lvl + 1, u, v)
        return tuple((1 - f) * x + f * y for x, y in zip(a, b))


GRID = 64   # off-centre coordinates are multiples of 1/GRID: exact in a float, and for every level size here
             # (16, 10, 8, 6, 5, 4, 3, 2, 1) u * size is a multiple of 1/64, so filter weights are exact in 8 bits


def points(w, h, levels):
    """(u, v, lod, mode): read (u, v = texel x, y; lod = level); nearest at every texel centre and at random
    multiples of 1/64 at least 1/16 of a texel from an edge; bilinear at random multiples of 1/64 (clamp-to-edge
    borders included); trilinear at random multiples of 1/64 and LOD fractions 1/4, 1/2, 3/4 between every two
    levels. Coordinates are Fractions (exact in a float, apart from the texel centres of 10-wide levels)."""
    pts, seed = [], [0x2545F491 + 977 * w + 131 * h]

    def rnd(n):
        seed[0] = (seed[0] * 1103515245 + 12345) & 0x7FFFFFFF
        return (seed[0] >> 8) % n

    def inside(size):
        """a multiple of 1/GRID whose texel coordinate is at least 1/16 from an edge"""
        while True:
            u = Fr(rnd(GRID), GRID)
            f = u * size - math.floor(u * size)
            if Fr(1, 16) <= f <= Fr(15, 16):
                return u
    for lvl in range(levels):
        lw, lh = level_size(w, h, lvl)
        pts += [(x, y, lvl, READ) for y in range(lh) for x in range(lw)]
    for lvl in range(levels):
        lw, lh = level_size(w, h, lvl)
        pts += [((x + Fr(1, 2)) / lw, (y + Fr(1, 2)) / lh, lvl, NEAREST) for y in range(lh) for x in range(lw)]
        pts += [(inside(lw), inside(lh), lvl, NEAREST) for _ in range(4 if lvl == 0 else 2)]
    for lvl in range(levels):
        pts += [(Fr(rnd(GRID + 1), GRID), Fr(rnd(GRID + 1), GRID), lvl, LINEAR) for _ in range(24 if lvl == 0 else 8)]
    for lvl in range(levels - 1):
        for f in (Fr(1, 4), Fr(1, 2), Fr(3, 4)):
            pts += [(Fr(rnd(GRID + 1), GRID), Fr(rnd(GRID + 1), GRID), lvl + f, TRILINEAR) for _ in range(4)]
    return pts


def pack_points(pts):
    return b"".join(pack("<fffI", float(u), float(v), float(lod), mode) for u, v, lod, mode in pts)


def twin_bytes(lv, lvl):
    """Level lvl of the twin: the decoded texels in RGBA8, as MTLSimDriver decodes the 8-bit formats."""
    return b"".join(bytes(t) for t in lv.tex[lvl])


def f32bits(x):
    return int.from_bytes(pack("<f", float(x)), "little")


KERNEL = """
struct P { float2 uv; float lod; uint mode; };
static float4 fetch(texture2d<float> t, sampler s0, sampler s1, sampler s2, P p) {
    if (p.mode == 0) return t.read(uint2(p.uv), uint(p.lod));
    if (p.mode == 1) return t.sample(s0, p.uv, level(p.lod));
    if (p.mode == 2) return t.sample(s1, p.uv, level(p.lod));
    return t.sample(s2, p.uv, level(p.lod));
}
static bool same(float4 a, float4 b) { return all(as_type<uint4>(a) == as_type<uint4>(b)); }
static uint code(float4 v) {
    float3 c = v.rgb;
#if @SRGB@
    c = select(1.055f * powr(c, 1.0f / 2.4f) - 0.055f, c * 12.92f, c <= 0.0031308f);
#endif
    uint4 q = uint4(clamp(rint(float4(c, v.a) * 255.0f), 0.0f, 255.0f));
    return q.r | q.g << 8 | q.b << 16 | q.a << 24;
}
kernel void @FN@(texture2d<float> a [[texture(0)]], texture2d<float> a2 [[texture(1)]],
#if !@ELEVEN@
                 texture2d<float> b [[texture(2)]],
#endif
                 sampler s0 [[sampler(0)]], sampler s1 [[sampler(1)]],
                 sampler s2 [[sampler(2)]], device const P* pts [[buffer(0)]], device uint* o [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    const uint n = @N@;
    if (i >= n) return;
    P p = pts[i];
    float4 va = fetch(a, s0, s1, s2, p), va2 = fetch(a2, s0, s1, s2, p);
#if @ELEVEN@
    o[i] = uint(same(va, va2));
    o[n + i] = as_type<uint>(va.r);
    o[2 * n + i] = as_type<uint>(va.g);
#else
    float4 vb = fetch(b, s0, s1, s2, p);
    o[i] = uint(same(va, vb)) | uint(same(va2, vb)) << 1 | uint(same(va, va2)) << 2;
    o[n + i] = code(va);
#endif
}
"""


def _u32s(v):
    return pack(f"<{len(v)}I", *v)


def _name(fmt):
    return E.NAMES[fmt].lower()


def _textures(c, fmt, w, h, levels, blocks):
    """A (blit from a buffer), A2 (TEX_REPLACE), B (the RGBA8 twin of an 8-bit format, else None)."""
    bb = E.block_bytes(fmt)
    offs, data = [], b""
    for blk in blocks:
        offs.append(len(data))
        data += blk + bytes(-len(blk) % 16)
    src = c.buffer(data)
    a = c.texture(fmt, w, h, mips=levels, usage=wire.READ, storage=wire.SHARED)
    a2 = c.texture(fmt, w, h, mips=levels, usage=wire.READ, storage=wire.SHARED)
    twin = formats.FORMATS[TWIN[fmt]] if fmt in TWIN else None
    b = twin and c.texture(twin.raw, w, h, mips=levels, usage=wire.READ, storage=wire.SHARED)
    lv = Levels(fmt, w, h, levels, blocks)
    cmds = []
    for lvl, blk in enumerate(blocks):
        lw, lh = level_size(w, h, lvl)
        bpr = E.blocks_across(lw) * bb
        cmds.append(wire.copy_buffer_to_texture(src, offs[lvl], bpr, len(blk), (lw, lh, 1), a, 0, lvl, (0, 0, 0)))
        c.upload(a2, blk, lw, lh, level=lvl, bpr=bpr, bpi=len(blk))
        if twin:
            tb = twin_bytes(lv, lvl)
            c.upload(b, tb, lw, lh, level=lvl, bpr=lw * twin.pixel, bpi=len(tb))
    c.commit(cmds)
    return a, a2, b, lv


def sample_case(fmt):
    eleven = fmt in ELEVEN
    name = f"textures_etc2_{_name(fmt)}_sample"
    against = "the exact 11-bit values" if eleven else f"the {TWIN[fmt]} twin"
    about = (f"{E.NAMES[fmt]} kept compressed: 16x16x5 (every block mode) and 10x6x4 (sub-block levels), uploaded "
             f"by a blit and by replaceRegion, against {against}; read, nearest, bilinear, trilinear")
    c = Case(name, FAM, about, w=16, h=16)
    # A sampler without a mip filter reads level 0 whatever level the kernel names, so the nearest one has one too.
    smp = [c.sampler(mip=wire.MIP_NEAREST), c.sampler(min_f=wire.LINEAR, mag_f=wire.LINEAR, mip=wire.MIP_NEAREST),
           c.sampler(min_f=wire.LINEAR, mag_f=wire.LINEAR, mip=wire.MIP_LINEAR)]
    for w, h, levels in LAYOUTS:
        a, a2, b, lv = _textures(c, fmt, w, h, levels, level_blocks(fmt, w, h, levels))
        pts = points(w, h, levels)
        n = len(pts)
        src = KERNEL.replace("@N@", str(n)).replace("@SRGB@", str(int(fmt in E.SRGB))).replace(
            "@ELEVEN@", str(int(eleven)))
        pid = c.compute_pipeline(c.function(src, "kernel"))
        pb = c.buffer(pack_points(pts))
        out = c.buffer(_u32s([0xEEEEEEEE] * (4 * n)))
        c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_texture(0, a), wire.cs_texture(1, a2),
                 *([] if eleven else [wire.cs_texture(2, b)]), *[wire.cs_sampler(i, s) for i, s in enumerate(smp)],
                 wire.cs_buffer(0, pb),
                 wire.cs_buffer(1, out), wire.dispatch_threadgroups(((n + 63) // 64, 1, 1), (64, 1, 1)),
                 wire.cs_end())
        exact = [p[3] in (READ, NEAREST) for p in pts]
        want = [lv.expect(p) for p in pts]
        tag = f"{w}x{h}"
        u4 = wire.spec(wire.UNSIGNED, 4, 4, 16)
        if not eleven:
            c.check_buffer(f"{tag}_same_as_twin", out, 0, _u32s([7] * n), u4)
            codes = [code(fmt, v) for v in want]
            data = b"".join(bytes(q) for q in codes)
            for label, mode, tol in (("read_nearest", (READ, NEAREST), 0.0), ("bilinear", (LINEAR,), 1.0),
                                     ("trilinear", (TRILINEAR,), 2.0)):
                care = [p[3] in mode for p in pts]
                if any(care):
                    c.check_buffer(f"{tag}_codes_{label}", out, 4 * n, data,
                                   wire.spec(wire.UNSIGNED, 1, 4, 16, tol=tol, care=True), care)
            continue
        c.check_buffer(f"{tag}_uploads_same", out, 0, _u32s([1] * n), u4)
        for k, ch in ((1, "r"), (2, "g")):
            c.check_buffer(f"{tag}_{ch}_exact", out, 4 * k * n, _u32s([f32bits(v[k - 1]) for v in want]),
                           wire.spec(wire.UNSIGNED, 4, 4, 16, care=True), exact)
            filt = [not e for e in exact]
            c.check_buffer(f"{tag}_{ch}_filtered", out, 4 * k * n, pack(f"<{n}f", *(float(v[k - 1]) for v in want)),
                           wire.spec(wire.FLOAT, 4, 4, 16, tol=2 / 2047, care=True), filt)
    return c


def copy_case(fmt):
    name = f"textures_etc2_{_name(fmt)}_copy"
    about = (f"{E.NAMES[fmt]} kept compressed: 16x16x5 and 10x6x4 uploaded by a blit; every level back byte for "
             f"byte through a blit to a buffer, and through a texture-to-texture blit then a blit to a buffer")
    c = Case(name, FAM, about, w=16, h=16)
    bb = E.block_bytes(fmt)
    for w, h, levels in LAYOUTS:
        blocks = level_blocks(fmt, w, h, levels)
        a, _, _, _ = _textures(c, fmt, w, h, levels, blocks)
        cpy = c.texture(fmt, w, h, mips=levels, usage=wire.READ, storage=wire.SHARED)
        total = sum(len(b) + (-len(b) % 16) for b in blocks)
        back, back2 = c.buffer(length=total), c.buffer(length=total)
        cmds, off, offs = [], 0, []
        for lvl, blk in enumerate(blocks):
            lw, lh = level_size(w, h, lvl)
            bpr = E.blocks_across(lw) * bb
            cmds.append(wire.copy_texture_to_buffer(a, 0, lvl, (0, 0, 0), (lw, lh, 1), back, off, bpr, len(blk)))
            cmds.append(wire.copy_texture_to_texture(a, 0, lvl, (0, 0, 0), (lw, lh, 1), cpy, 0, lvl, (0, 0, 0)))
            offs.append(off)
            off += len(blk) + (-len(blk) % 16)
        c.commit(cmds)
        c.commit([wire.copy_texture_to_buffer(cpy, 0, lvl, (0, 0, 0), (*level_size(w, h, lvl), 1), back2, offs[lvl],
                                              E.blocks_across(level_size(w, h, lvl)[0]) * bb, len(blk))
                  for lvl, blk in enumerate(blocks)])
        for lvl, blk in enumerate(blocks):
            u4 = wire.spec(wire.UNSIGNED, 4, 4, max(len(blk) // 4, 1))
            c.check_buffer(f"{w}x{h}_l{lvl}_blit", back, offs[lvl], blk, u4)
            c.check_buffer(f"{w}x{h}_l{lvl}_tex_blit", back2, offs[lvl], blk, u4)
    return c


CASES = [(lambda f=f, k=k: k(f)) for f in EIGHT_BIT + ELEVEN for k in (sample_case, copy_case)]

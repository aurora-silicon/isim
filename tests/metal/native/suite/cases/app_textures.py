"""The copies, mipmaps, samplers, views and indexed draws that the home screen and Maps use and no other case has:
whole textures copied into others and into a level, parts of a glyph and an icon atlas written from buffers, generated
levels of BGRA8Unorm and R8Unorm, samplers that clamp to zero or compare across levels, float and cube textures read by
vertex functions, a combined depth and stencil texture sampled as a depth, instanced strips and lines."""
from fractions import Fraction as Fr
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases import textures_util as U
from formats import DEPTH, FORMATS

FMT = "BGRA8Unorm"
FAM = "app_textures"
N, L = wire.NEAREST, wire.LINEAR
H = U.FS_HEAD
FS_READ = H + """
fragment float4 @FN@(V in [[stage_in]], texture2d<float> t [[texture(0)]], constant float4 &q [[buffer(0)]]) {
    return t.read(uint2(in.pos.xy - q.xy), uint(q.z)); }
"""


def missing(fmt, v):
    """v as a read of a texture of `fmt` gives it: 0 for the colours it lacks, 1 for the alpha."""
    f = FORMATS[fmt]
    return tuple(x if ch in f.order[:f.chans] else float(ch == "a") for ch, x in zip("rgba", v))


def show(c, label, cells, w, h):
    """Draws [(texture, level, x, y, size, value function)] side by side with read() and checks them."""
    t = c.texture(FMT, w, h)
    q = Quads(c, [FMT], fs=FS_READ)
    hs = [q.rect(x, y, x + s, y + s, (x, y, level, 0)) for _, level, x, y, s, _ in cells]
    img = Image(w, h, CLEAR)
    for _, _, x0, y0, s, f in cells:
        for y in range(s):
            for x in range(s):
                img[x0 + x, y0 + y] = f(x, y)
    c.commit(target_pass(t, w, h), q.bind(), [[wire.texture(FRAGMENT, 0, cell[0]), q.draw(hd)] for cell, hd in zip(cells, hs)],
             wire.end())
    c.check(label, t, FMT, img)


def copies():
    c = Case("app_copies", FAM, "whole-texture blits of BGRA8Unorm, R8Unorm, RG8Unorm and RGBA8Unorm, also into the first "
             "level of a texture with levels and from one into a level, and buffers written into parts of RG8Unorm and RGBA8Unorm", w=64, h=64)
    cells = []
    for row, fmt in enumerate((FMT, "R8Unorm", "RG8Unorm", "RGBA8Unorm")):
        f = lambda x, y, row=row: U.pattern(x, y, row)
        src = c.texture(fmt, 16, 16, usage=wire.READ, storage=wire.SHARED)
        c.upload(src, U.image_bytes(16, 16, f, fmt), 16, 16)
        small = c.texture(fmt, 8, 8, usage=wire.READ, storage=wire.SHARED)
        g = lambda x, y, row=row: U.pattern(x, y, row + 7)
        c.upload(small, U.image_bytes(8, 8, g, fmt), 8, 8)
        plain, levels = c.texture(fmt, 16, 16, usage=wire.READ), c.texture(fmt, 16, 16, mips=3, usage=wire.READ)
        whole = lambda a, level, s, b, l2: wire.copy_texture_to_texture(a, 0, level, (0, 0, 0), (s, s, 1), b, 0, l2, (0, 0, 0))
        c.commit(whole(src, 0, 16, plain, 0), whole(src, 0, 16, levels, 0), whole(small, 0, 8, levels, 1))
        see = lambda f, fmt=fmt: lambda x, y: missing(fmt, f(x, y))
        cells += [(plain, 0, 0, 16 * row, 16, see(f)), (levels, 0, 16, 16 * row, 16, see(f)), (levels, 1, 32, 16 * row, 8, see(g))]
        if row >= 2:
            # An atlas takes a 5x3 glyph from the middle of a buffer whose rows are longer than it.
            pixel, part = FORMATS[fmt].pixel, lambda x, y, row=row: U.pattern(x, y, row + 11)
            line = 64
            data = bytearray(line * 3 + 256)
            for y in range(3):
                data[256 + line * y:256 + line * y + 5 * pixel] = U.image_bytes(5, 1, lambda x, _, y=y: part(x, y), fmt)
            buf = c.buffer(bytes(data))
            c.commit(wire.copy_buffer_to_texture(buf, 256, line, line * 3, (5, 3, 1), plain, 0, 0, (7, 9, 0)))
            cells[-3] = (plain, 0, 0, 16 * row, 16, lambda x, y, fmt=fmt, f=f, part=part: missing(
                fmt, part(x - 7, y - 9) if 7 <= x < 12 and 9 <= y < 12 else f(x, y)))
    show(c, "color", cells, 64, 64)
    return c


def mipmaps():
    c = Case("app_mipmaps", FAM, "generateMipmaps of private BGRA8Unorm and R8Unorm textures whose level 0 a blit wrote: two "
             "colours by halves, exact down to the level of 2x2", w=64, h=32)
    cells = []
    for row, fmt in enumerate((FMT, "R8Unorm")):
        a, b = (0.2, 0.4, 0.6, 1.0), (0.8, 0.0, 0.4, 0.6)
        src = U.shared(c, fmt, 16, 16)
        c.upload(src, U.image_bytes(16, 16, lambda x, y: a if x < 8 else b, fmt), 16, 16)
        t = c.texture(fmt, 16, 16, mips=5, usage=wire.READ | (wire.RENDER_TARGET if not row else 0))
        c.commit(wire.copy_texture_to_texture(src, 0, 0, (0, 0, 0), (16, 16, 1), t, 0, 0, (0, 0, 0)), wire.generate_mipmaps(t))
        for level, x0 in enumerate((0, 16, 24, 28)):
            s = 16 >> level
            cells.append((t, level, x0, 16 * row, s, lambda x, y, s=s, fmt=fmt: missing(fmt, a if x < s // 2 else b)))
    show(c, "color", cells, 64, 32)
    return c


FS_SAMPLE = H + """
fragment float4 @FN@(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],
                     constant float4 &q [[buffer(0)]]) {
    return t.sample(s, (floor(in.pos.xy) - q.xy + 0.5) * q.z - 0.25, level(q.w)); }
"""


def samplers():
    """8x8 texels over 32 pixels less a quarter: coordinates from -0.25 to 0.75 and past, all weights quarters."""
    c = Case("app_samplers", FAM, "clamp to zero in s and t with clamp to edge in r, nearest and linear (coordinates from -0.23 on), and "
             "repeat in s and t with a linear mip filter between two levels", w=64, h=32)
    f = lambda x, y: U.pattern(x, y, 3)
    tex = U.shared(c, "RGBA8Unorm", 8, 8)
    c.upload(tex, U.image_bytes(8, 8, f), 8, 8)
    uniform = U.uniform_mips(c, "RGBA8Unorm", 8, 4)
    zero = [c.sampler(filt, filt, address="ClampToZero", address_r="ClampToEdge") for filt in (N, L)]
    tri = c.sampler(L, L, wire.MIP_LINEAR, address="Repeat", address_r="ClampToEdge")
    t = c.texture(FMT, 64, 32)
    q = Quads(c, [FMT], fs=FS_SAMPLE)
    # One texel is 2 pixels of the first two cells: 16 pixels are the whole texture, 24 go half of it past.
    near, lin = q.rect(0, 0, 24, 24, (0, 0, 1 / 16, 0)), q.rect(24, 0, 48, 24, (24, 0, 1 / 16, 0))
    levels = [q.rect(48, 8 * i, 64, 8 * i + 8, (48, 8 * i, 1 / 16, lod)) for i, lod in enumerate((0.0, 0.5, 1.25, 2.0))]
    c.commit(target_pass(t, 64, 32), q.bind(), wire.texture(FRAGMENT, 0, tex), wire.sampler(FRAGMENT, 0, zero[0]), q.draw(near),
             wire.sampler(FRAGMENT, 0, zero[1]), q.draw(lin), wire.texture(FRAGMENT, 0, uniform), wire.sampler(FRAGMENT, 0, tri),
             [q.draw(r) for r in levels], wire.end())
    a, b = Image(64, 32, None), Image(64, 32, None)
    at = lambda i: Fr(2 * i + 1, 32) - Fr(1, 4)
    for y in range(24):
        for x in range(24):
            a[x, y] = U.sample2d(f, 8, 8, at(x), at(y), N, ("ClampToZero",) * 2)
            b[24 + x, y] = U.sample2d(f, 8, 8, at(x), at(y), L, ("ClampToZero",) * 2)
    for i, lod in enumerate((Fr(0), Fr(1, 2), Fr(5, 4), Fr(2))):
        ref.fill_rect(b, 48, 8 * i, 64, 8 * i + 8, U.mip_value(lod, wire.MIP_LINEAR, 4))
    c.check("nearest", t, FMT, a)
    c.check("linear", t, FMT, b, tol=1)
    return c


VS_TEXTURES = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint i [[instance_id]], texture2d<float> places [[texture(0)]],
              texturecube<float> sky [[texture(1)]], sampler near [[sampler(0)]], sampler smooth [[sampler(1)]]) {
    float4 r = places.sample(near, float2((float(i) + 0.5) / 6.0, 0.25), level(0.0));
    float3 d = places.sample(near, float2((float(i) + 0.5) / 6.0, 0.75), level(0.0)).xyz;
    float2 k = float2(vid & 1u, vid >> 1);
    V o; o.pos = float4(r.xy + k * r.zw, 0.5, 1.0); o.color = sky.sample(smooth, d, level(9.0)); return o; }
"""
FS_COLOR = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.color; }
"""


def vertex_textures():
    c = Case("app_vertex_textures", FAM, "a vertex function samples an RGBA32Float 2D texture for its places and a cube with a "
             "lod clamp for its colours, six instances of an indexed strip", w=48, h=16)
    dirs = [U.cube_dir(face, 0.5, 0.5) for face in range(6)]
    places = U.shared(c, "RGBA32Float", 6, 2)
    row = lambda i: (2.0 * 8 * i / 48 - 1.0, 1.0 - 2.0 * 14 / 16, 2.0 * 6 / 48, 2.0 * 12 / 16)
    c.upload(places, U.image_bytes(6, 2, lambda x, y: tuple(dirs[x]) + (0.0,) if y else row(x), "RGBA32Float"), 6, 2)
    cube = U.shared(c, "RGBA8Unorm", 4, 4, ttype=wire.TEX_CUBE, mips=2)
    for face in range(6):
        c.upload(cube, U.image_bytes(4, 4, lambda x, y: (0.2, 0.2, 0.2, 1.0)), 4, 4, slice=face)
        c.upload(cube, U.image_bytes(2, 2, lambda x, y: PALETTE[face]), 2, 2, slice=face, level=1)
    near, smooth = c.sampler(), c.sampler(L, L, wire.MIP_LINEAR)
    t = c.texture(FMT)
    pid = c.pipeline(c.function(VS_TEXTURES, "vertex"), c.function(FS_COLOR, "fragment"), [FMT])
    ib = c.buffer(pack("<6H", 9, 9, 0, 1, 2, 3))
    c.commit(target_pass(t, 48, 16), wire.pipeline(pid), wire.texture(VERTEX, 0, places), wire.texture(VERTEX, 1, cube),
             wire.sampler(VERTEX, 0, near), wire.sampler(VERTEX, 1, smooth, lod=(0.0, 1.0)),
             wire.draw_indexed(wire.TRIANGLE_STRIP, 4, wire.U16, ib, offset=4, instances=6), wire.end())
    img = Image(48, 16, CLEAR)
    for i in range(6):
        ref.fill_rect(img, 8 * i, 2, 8 * i + 6, 14, PALETTE[i])
    c.check("color", t, FMT, img)
    return c


VS_INDEXED = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint i [[instance_id]], const device float4 *p [[buffer(0)]],
              const device float4 *at [[buffer(1)]]) {
    V o; o.pos = p[vid] + float4(at[2u * i].xy, 0.0, 0.0); o.color = at[2u * i + 1u]; return o; }
"""


def indexed():
    c = Case("app_indexed_draws", FAM, "indexed draws: strips at an index offset, once and instanced, instanced triangles at an "
             "offset, triangles of 32-bit indices, and instanced lines", w=64, h=64)
    t = c.texture(FMT)
    pid = c.pipeline(c.function(VS_INDEXED, "vertex"), c.function(FS_COLOR, "fragment"), [FMT])
    box = [(0, 0), (6, 0), (0, 6), (6, 6)]
    line = [(0, 0.5), (12, 0.5)]
    vb = c.buffer(clip_positions(box + line, 64, 64))
    rows = [(0, 2), (12, 1), (24, 2), (36, 1), (48, 3)]
    at, color, n = b"", [], 0
    starts = []
    for y, count in rows:
        starts.append(n)
        for i in range(count):
            at += pack("<4f", 2.0 * (16 * i + 4) / 64, -2.0 * (y + 2) / 64, 0, 0) + pack("<4f", *PALETTE[n % 12])
            color.append((16 * i + 4, y + 2, PALETTE[n % 12]))
            n += 1
    ab = c.buffer(at)
    strip, tri = pack("<8H", 3, 3, 3, 3, 0, 1, 2, 3), pack("<14H", *[5] * 8, 0, 1, 2, 2, 1, 3)
    wide, lines = pack("<6I", 0, 1, 2, 2, 1, 3), pack("<2H", 4, 5)
    ibs = [c.buffer(x) for x in (strip, tri, wide, lines)]
    T, S = TRIANGLE, wire.TRIANGLE_STRIP
    place = lambda k: wire.buffer_offset(VERTEX, 1, 32 * starts[k])
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb), wire.buffer(VERTEX, 1, ab),
             place(0), wire.draw_indexed(S, 4, wire.U16, ibs[0], offset=8, instances=2),
             place(1), wire.draw_indexed(S, 4, wire.U16, ibs[0], offset=8),
             place(2), wire.draw_indexed(T, 6, wire.U16, ibs[1], offset=16, instances=2),
             place(3), wire.draw_indexed(T, 6, wire.U32, ibs[2]),
             place(4), wire.draw_indexed(wire.LINE, 2, wire.U16, ibs[3], instances=3), wire.end())
    img = Image(64, 64, CLEAR)
    for k, (x, y, value) in enumerate(color):
        if k < starts[4]:
            ref.fill_rect(img, x, y, x + 6, y + 6, value)
        else:
            ref.fill_rect(img, x, y, x + 12, y + 1, value)
            for end in (x - 1, x, x + 11, x + 12):   # the ends are the line rule's, not this case's
                if end < 64:
                    img[end, y] = None
    c.check("color", t, FMT, img)
    return c


FS_DEPTH = H + """
fragment float4 @FN@(V in [[stage_in]], depth2d<float> d [[texture(0)]], sampler s [[sampler(0)]], sampler cmp [[sampler(1)]]) {
    float2 uv = in.pos.xy / 64.0;
    return float4(d.sample(s, uv), d.sample_compare(cmp, uv, 0.5), d.sample_compare(cmp, uv, 0.25, level(0.0)), 1.0); }
"""


def depth_texture():
    c = Case("app_depth_stencil_texture", FAM, "a Depth32Float_Stencil8 texture that a pass wrote, sampled as a depth and compared "
             "with Less by a sampler with linear filters and a linear mip filter")
    raw = DEPTH["Depth32Float_Stencil8"]
    ds, color, t = c.texture("Depth32Float_Stencil8"), c.texture(FMT), c.texture(FMT)
    q = Quads(c, [FMT], raw, raw)
    left, right = q.rect(0, 0, 32, 64, PALETTE[0], z=0.2), q.rect(32, 0, 64, 32, PALETTE[1], z=0.4)
    shown = Quads(c, [FMT], fs=FS_DEPTH)
    whole = shown.rect(0, 0, 64, 64, PALETTE[0])
    plain, compare = c.sampler(), c.sampler(L, L, wire.MIP_LINEAR, compare="Less")
    write = c.depth_stencil("Always", True)
    c.commit(wire.render_pass([Attachment(color, clear=CLEAR)], 64, 64, depth=Attachment(ds, clear=(1.0, 0, 0, 0)),
                              stencil=Attachment(ds, store=wire.STORE_DONT_CARE)), q.bind(), wire.dss(write), q.draw(left), q.draw(right), wire.end())
    c.commit(target_pass(t, 64, 64), shown.bind(), wire.texture(FRAGMENT, 0, ds), wire.sampler(FRAGMENT, 0, plain),
             wire.sampler(FRAGMENT, 1, compare), shown.draw(whole), wire.end())
    img = Image(64, 64, None)
    for y in range(64):
        for x in range(64):
            z = 0.2 if x < 32 else 0.4 if y < 32 else 1.0
            if x not in (31, 32) and (x < 32 or y not in (31, 32)):   # filtered between two depths
                img[x, y] = (z, float(0.5 < z), float(0.25 < z), 1.0)
    c.check("color", t, FMT, img)
    return c


KS_COPY = """
kernel void @FN@(texture2d<float> a [[texture(0)]], texture2d<float, access::write> b [[texture(1)]],
                 uint2 p [[thread_position_in_grid]]) { b.write(a.read(p).bgra, p); }
"""


def views():
    c = Case("app_views", FAM, "an A8Unorm view of an R8Unorm texture, an RGBA8Unorm view of an RGBA8Unorm_sRGB one, a kernel that "
             "reads a BGRA8Unorm_sRGB texture and writes another through a BGRA8Unorm view, and a pass smaller than its attachment", w=48, h=16)
    f = lambda x, y: U.pattern(x, y, 5)
    mask = c.texture("R8Unorm", 16, 16, usage=wire.READ | wire.PIXEL_VIEW, storage=wire.SHARED)
    c.upload(mask, U.image_bytes(16, 16, f, "R8Unorm"), 16, 16)
    icon = c.texture("RGBA8Unorm_sRGB", 16, 16, usage=wire.READ | wire.PIXEL_VIEW, storage=wire.SHARED)
    c.upload(icon, U.image_bytes(16, 16, f), 16, 16)
    alpha, linear = c.view(mask, "A8Unorm"), c.view(icon, "RGBA8Unorm")
    whole = lambda usage: c.texture("BGRA8Unorm_sRGB", 16, 16, usage=usage, storage=wire.SHARED)
    src, dst = whole(wire.READ), whole(wire.READ | wire.WRITE | wire.PIXEL_VIEW)
    ends = lambda x, y: tuple(float(v >= 0.5) for v in f(x, y))
    c.upload(src, U.image_bytes(16, 16, ends, FMT), 16, 16)
    out = c.view(dst, FMT)
    pid = c.compute_pipeline(c.function(KS_COPY, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_texture(0, src), wire.cs_texture(1, out),
             wire.dispatch_threads((16, 16, 1), (8, 8, 1)), wire.cs_end())
    b, g = (lambda x, y: ends(x, y)[2::-1] + ends(x, y)[3:]), lambda x, y: (0.0, 0.0, 0.0, f(x, y)[0])
    show(c, "color", [(alpha, 0, 0, 0, 16, g), (linear, 0, 16, 0, 16, f), (out, 0, 32, 0, 16, b)], 48, 16)
    # A pass of 24x8 on the 48x16 attachment, and a draw of all of it.
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    first, second = q.rect(0, 0, 48, 16, PALETTE[6]), q.rect(0, 0, 48, 16, PALETTE[3])
    c.commit(target_pass(t, 48, 16), q.bind(), q.draw(first), wire.end(),
             wire.render_pass([Attachment(t, load=wire.LOAD)], 24, 8), q.bind(), wire.viewport(0, 0, 48, 16), q.draw(second), wire.end())
    img = Image(48, 16, PALETTE[6])
    ref.fill_rect(img, 0, 0, 24, 8, PALETTE[3])
    c.check("small_pass", t, FMT, img)
    return c


CASES = [copies, mipmaps, samplers, vertex_textures, indexed, depth_texture, views]

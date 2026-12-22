"""Vertex input: [[stage_in]] with vertex descriptors (attribute formats, several layouts, strides and offsets,
step functions), instancing, base vertex and base instance.

Every attribute value reaches the target through a [[flat]] varying that is the same on every vertex of a
quad, so the provoking vertex does not matter. Attribute decodes are checked on RGBA32Float/Sint/Uint
targets; geometry-only cases use BGRA8Unorm with unorm8-exact colours.
"""
from cases.common import *  # noqa: F401,F403
import case as C
import formats
from formats import FORMATS
from struct import pack, unpack

FMT = "BGRA8Unorm"
F32, I32, U32 = "RGBA32Float", "RGBA32Sint", "RGBA32Uint"
L = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def grid(i, cols=8, size=8, margin=1):
    """Window rectangle of cell i of a cols-wide grid of size-pixel cells."""
    x, y = (i % cols) * size, (i // cols) * size
    return x + margin, y + margin, x + size - margin, y + size - margin


def clip2(points, w=64, h=64):
    """float2 clip positions for window points (exact for integer points and power-of-two targets)."""
    return b"".join(f32(2.0 * x / w - 1.0, 1.0 - 2.0 * y / h) for x, y in points)


def f32r(x):
    return unpack("<f", pack("<f", x))[0]


def h16(x):
    return unpack("<e", pack("<e", x))[0]


def unorm8(codes):
    return tuple(k / 255 for k in codes)


# Attribute formats --------------------------------------------------------------------------------------------
# (MTLVertexFormat name, shader component count, bytes of one element, the values the shader sees)

def float_formats():
    out = []

    def fl(name, vals):
        vals = [f32r(v) for v in vals]
        out.append((name, len(vals), pack(f"<{len(vals)}f", *vals), tuple(vals)))

    def hf(name, vals):
        vals = [h16(v) for v in vals]
        out.append((name, len(vals), pack(f"<{len(vals)}e", *vals), tuple(vals)))

    fl("Float", [1.5])
    fl("Float2", [-2.25, 1024.0])
    fl("Float3", [0.1, -7.0, 3e5])
    fl("Float4", [1.0, -0.5, 65504.0, 1e-3])
    hf("Half", [0.5])
    hf("Half2", [-3.25, 1024.0])
    hf("Half3", [0.1, -0.75, 7.5])
    hf("Half4", [2.0, -0.125, 60000.0, 0.3])
    # packed like the pixel formats of the same layout (R in the least significant bits)
    rg = (1.5, 0.25, 3.0)
    out.append(("FloatRG11B10", 3, formats.store(FORMATS["RG11B10Float"], rg), rg))
    e5 = (1.0, 0.5, 0.375)
    out.append(("FloatRGB9E5", 3, formats.store(FORMATS["RGB9E5Float"], e5), e5))
    rg2 = (0.0625, 40.0, 0.5)
    out.append(("FloatRG11B10", 3, formats.store(FORMATS["RG11B10Float"], rg2), rg2))
    e52 = (6.0, 0.0, 2.5)
    out.append(("FloatRGB9E5", 3, formats.store(FORMATS["RGB9E5Float"], e52), e52))
    return out


def _norm(name, ctype, bits, signed, vals):
    m = (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1
    return (name, len(vals), pack(f"<{len(vals)}{ctype}", *vals), tuple(max(v / m, -1.0) for v in vals))


def _packed1010102(name, signed, x, y, z, w):
    word = 0
    for v, shift, bits in ((x, 0, 10), (y, 10, 10), (z, 20, 10), (w, 30, 2)):
        word |= (v & ((1 << bits) - 1)) << shift
    dec = []
    for v, bits in ((x, 10), (y, 10), (z, 10), (w, 2)):
        m = (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1
        dec.append(max(v / m, -1.0))
    return (name, 4, pack("<I", word), tuple(dec))


def norm_formats():
    b = [_norm("UCharNormalized", "B", 8, False, [51]),
         _norm("UChar2Normalized", "B", 8, False, [255, 17]),
         _norm("UChar3Normalized", "B", 8, False, [1, 128, 254]),
         _norm("UChar4Normalized", "B", 8, False, [0, 64, 200, 255]),
         _norm("CharNormalized", "b", 8, True, [-128]),
         _norm("Char2Normalized", "b", 8, True, [-127, 127]),
         _norm("Char3Normalized", "b", 8, True, [-1, 0, 100]),
         _norm("Char4Normalized", "b", 8, True, [-128, -64, 1, 127]),
         _norm("UShortNormalized", "H", 16, False, [65535]),
         _norm("UShort2Normalized", "H", 16, False, [0x3333, 1]),
         _norm("UShort3Normalized", "H", 16, False, [0, 40000, 0xffff]),
         _norm("UShort4Normalized", "H", 16, False, [12345, 0x8000, 0x7fff, 2]),
         _norm("ShortNormalized", "h", 16, True, [-32768]),
         _norm("Short2Normalized", "h", 16, True, [-32767, 32767]),
         _norm("Short3Normalized", "h", 16, True, [16384, -1, 0]),
         _norm("Short4Normalized", "h", 16, True, [-32767, 16384, -1, 32767])]
    # BGRA: memory holds B, G, R, A; the shader sees R, G, B, A
    mem = (10, 20, 30, 40)
    b.append(("UChar4Normalized_BGRA", 4, bytes(mem), unorm8((mem[2], mem[1], mem[0], mem[3]))))
    mem2 = (255, 0, 128, 7)
    b.append(("UChar4Normalized_BGRA", 4, bytes(mem2), unorm8((mem2[2], mem2[1], mem2[0], mem2[3]))))
    b.append(_packed1010102("Int1010102Normalized", True, -511, 256, -512, 1))
    b.append(_packed1010102("Int1010102Normalized", True, 511, -1, 0, -1))
    b.append(_packed1010102("UInt1010102Normalized", False, 1023, 0, 512, 2))
    b.append(_packed1010102("UInt1010102Normalized", False, 1, 1000, 300, 3))
    return b


def _int(name, ctype, vals):
    return (name, len(vals), pack(f"<{len(vals)}{ctype}", *vals), tuple(vals))


def sint_formats():
    return [_int("Char", "b", [-5]), _int("Char2", "b", [-128, 127]), _int("Char3", "b", [1, -2, 3]),
            _int("Char4", "b", [-1, -128, 127, 0]),
            _int("Short", "h", [-32768]), _int("Short2", "h", [12345, -2]), _int("Short3", "h", [-300, 32767, 7]),
            _int("Short4", "h", [1, -1, -32768, 32767]),
            _int("Int", "i", [-2147483648]), _int("Int2", "i", [2147483647, -1]),
            _int("Int3", "i", [100000, -100000, 3]), _int("Int4", "i", [-7, 65536, -65537, 1 << 30])]


def uint_formats():
    return [_int("UChar", "B", [200]), _int("UChar2", "B", [0, 255]), _int("UChar3", "B", [1, 128, 254]),
            _int("UChar4", "B", [255, 7, 64, 1]),
            _int("UShort", "H", [65535]), _int("UShort2", "H", [1, 40000]), _int("UShort3", "H", [0x8000, 3, 65534]),
            _int("UShort4", "H", [9, 0, 65535, 300]),
            _int("UInt", "I", [0xffffffff]), _int("UInt2", "I", [0x80000000, 1]),
            _int("UInt3", "I", [100000, 0, 0xfffffffe]), _int("UInt4", "I", [7, 65536, 0x7fffffff, 0xdeadbeef])]


VS_FMT = """
struct In { float2 pos [[attribute(0)]]; @T@ v [[attribute(1)]]; };
struct V { float4 pos [[position]]; @O@ v [[flat]]; };
vertex V @FN@(In in [[stage_in]]) { V o; o.pos = float4(in.pos, 0.0, 1.0); o.v = @EXPAND@; return o; }
"""
FS_FMT = """
struct V { float4 pos [[position]]; @O@ v [[flat]]; };
fragment @O@ @FN@(V in [[stage_in]]) { return in.v; }
"""


def formats_case(name, about, target, items, tol=0.0):
    """One cell per attribute format: positions from buffer 0 (Float2), the value from buffer 1 (stride 16)."""
    c = Case(name, "vertex", about)
    out_t = {F32: "float4", I32: "int4", U32: "uint4"}[target]
    scalar = out_t[:-1]
    zero, one = ("0.0", "1.0") if scalar == "float" else ("0", "1")
    pad = {1: (0, 0, 1), 2: (0, 1), 3: (1,), 4: ()}
    t = c.texture(target)
    fs = c.function(FS_FMT.replace("@O@", out_t), "fragment")
    vss = {}
    pos, vals = b"", b""
    clear = CLEAR if target == F32 else (0, 0, 0, 0)
    img = Image(64, 64, clear)
    cmds = [target_pass(t, 64, 64, clear=clear)]
    vd_cmds = []
    for i, (fmt, n, data, dec) in enumerate(items):
        x0, y0, x1, y1 = grid(i)
        pos += clip2(ref.rect_tris(x0, y0, x1, y1))
        vals += data.ljust(16, b"\0") * 6
        ty = scalar + (str(n) if n > 1 else "")
        if ty not in vss:
            expand = "in.v" if n == 4 else f"{out_t}(in.v, {', '.join(one if p else zero for p in pad[n])})"
            vss[ty] = c.function(VS_FMT.replace("@T@", ty).replace("@O@", out_t).replace("@EXPAND@", expand), "vertex")
        vd = VertexDescriptor([(0, 8, wire.STEP_VERTEX, 1), (1, 16, wire.STEP_VERTEX, 1)],
                              [(0, "Float2", 0, 0), (1, fmt, 0, 1)])
        pid = c.pipeline(vss[ty], fs, [target], vd=vd)
        vd_cmds += [wire.pipeline(pid), wire.draw(TRIANGLE, 6 * i, 6)]
        ref.fill_rect(img, x0, y0, x1, y1, tuple(dec) + pad[n])
    pb, vb = c.buffer(pos), c.buffer(vals)
    c.commit(cmds, wire.buffer(VERTEX, 0, pb), wire.buffer(VERTEX, 1, vb), vd_cmds, wire.end())
    c.check("color", t, target, img, tol=tol)
    return c


def formats_float():
    return formats_case("vertex_formats_float", "Float/Half 1-4 components, FloatRG11B10, FloatRGB9E5 decoded exactly "
                        "(RGBA32Float target)", F32, float_formats())


def formats_norm():
    return formats_case("vertex_formats_norm", "normalized (U)Char/(U)Short 1-4, UChar4Normalized_BGRA, "
                        "(U)Int1010102Normalized: c/(2^n-1), snorm clamped at -1 (RGBA32Float target; tolerance "
                        "1e-6 because Metal leaves the float rounding of the division open)", F32, norm_formats(),
                        tol=1e-6)


def formats_sint():
    return formats_case("vertex_formats_sint", "Char/Short/Int 1-4 components sign-extended to int (RGBA32Sint)",
                        I32, sint_formats())


def formats_uint():
    return formats_case("vertex_formats_uint", "UChar/UShort/UInt 1-4 components zero-extended to uint (RGBA32Uint)",
                        U32, uint_formats())


VS_EXPAND = """
struct In { float2 pos [[attribute(0)]]; float4 v [[attribute(1)]]; };
struct V { float4 pos [[position]]; float4 v [[flat]]; };
vertex V @FN@(In in [[stage_in]]) { V o; o.pos = float4(in.pos, 0.0, 1.0); o.v = in.v; return o; }
"""


def expand():
    """A float4 shader attribute fed by a narrower format: the missing components read (0, 0, 1)."""
    c = Case("vertex_attr_expand", "vertex", "float4 attribute from Float/Float2/Float3/Half2/UChar2Normalized: "
             "missing y, z read 0 and w reads 1")
    t = c.texture(F32)
    vs = c.function(VS_EXPAND, "vertex")
    fs = c.function(FS_FMT.replace("@O@", "float4"), "fragment")
    items = [("Float", pack("<f", 0.75), (0.75,)), ("Float2", pack("<2f", -1.5, 2.0), (-1.5, 2.0)),
             ("Float3", pack("<3f", 3.0, 0.25, -4.0), (3.0, 0.25, -4.0)), ("Half2", pack("<2e", 0.5, 8.0), (0.5, 8.0)),
             ("UChar2Normalized", bytes((255, 0)), (1.0, 0.0)), ("Half", pack("<e", -2.0), (-2.0,))]
    pos, vals, cmds = b"", b"", []
    img = Image(64, 64, CLEAR)
    for i, (fmt, data, dec) in enumerate(items):
        x0, y0, x1, y1 = grid(i, cols=4, size=16, margin=2)
        pos += clip2(ref.rect_tris(x0, y0, x1, y1))
        vals += data.ljust(16, b"\0") * 6
        vd = VertexDescriptor([(0, 8, wire.STEP_VERTEX, 1), (1, 16, wire.STEP_VERTEX, 1)],
                              [(0, "Float2", 0, 0), (1, fmt, 0, 1)])
        cmds += [wire.pipeline(c.pipeline(vs, fs, [F32], vd=vd)), wire.draw(TRIANGLE, 6 * i, 6)]
        ref.fill_rect(img, x0, y0, x1, y1, tuple(dec) + (0.0, 0.0, 0.0, 1.0)[len(dec):])
    pb, vb = c.buffer(pos), c.buffer(vals)
    c.commit(target_pass(t, 64, 64), wire.buffer(VERTEX, 0, pb), wire.buffer(VERTEX, 1, vb), cmds, wire.end())
    c.check("color", t, F32, img)
    return c


FS_FLAT = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.color; }
"""

VS_LAYOUTS = """
struct In { float2 pos [[attribute(0)]]; float4 c [[attribute(4)]]; float b [[attribute(11)]]; float2 h [[attribute(6)]]; };
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(In in [[stage_in]]) {
    V o; o.pos = float4(in.pos, 0.0, 1.0); o.color = float4(in.c.x, in.c.w, in.b, in.h.x); return o; }
"""


def layouts():
    """Three layouts at buffer indices 3, 7 and 1; non-zero attribute offsets, odd strides, sparse attribute
    indices, and setVertexBuffer offsets that skip leading junk vertices."""
    c = Case("vertex_layouts", "vertex", "attributes 0/4/11/6 from buffers 3 (stride 20, offsets 4 and 12, bound "
             "at +40), 7 (stride 12, offset 8, bound at +12) and 1 (Half2, stride 4)")
    t = c.texture(FMT)
    vs = c.function(VS_LAYOUTS, "vertex")
    fs = c.function(FS_FLAT, "fragment")
    vd = VertexDescriptor([(3, 20, wire.STEP_VERTEX, 1), (7, 12, wire.STEP_VERTEX, 1), (1, 4, wire.STEP_VERTEX, 1)],
                          [(0, "Float2", 4, 3), (4, "UChar4Normalized", 12, 3), (11, "Float", 8, 7), (6, "Half2", 0, 1)])
    pid = c.pipeline(vs, fs, [FMT], vd=vd)
    # (rect, uchar4 codes (x and w are used), blue, half green-alpha)
    quads = [((4, 4, 28, 28), (255, 9, 9, 51), 0.6, 0.2), ((36, 4, 60, 28), (102, 9, 9, 255), 0.0, 0.8),
             ((4, 36, 60, 60), (0, 9, 9, 153), 1.0, 0.4)]
    b3 = b"".join(u32(0xdeadbeef) + clip2([(0, 0)]) + bytes((77, 77, 77, 77)) + u32(0) for _ in range(2))
    b7 = u32(0, 0) + f32(0.2)
    b1 = b""
    img = Image(64, 64, CLEAR)
    for (x0, y0, x1, y1), codes, blue, hval in quads:
        for p in ref.rect_tris(x0, y0, x1, y1):
            b3 += u32(0xdeadbeef) + clip2([p]) + bytes(codes) + u32(0xffffffff)
            b7 += u32(0x7f7f7f7f, 0x12345678) + f32(blue)
            b1 += pack("<2e", hval, 1.0)
        ref.fill_rect(img, x0, y0, x1, y1, (codes[0] / 255, codes[3] / 255, f32r(blue), h16(hval)))
    assert len(b3) == 20 * 20 and len(b7) == 12 * 19
    v3, v7, v1 = c.buffer(b3), c.buffer(b7), c.buffer(b1)
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 3, v3, 40), wire.buffer(VERTEX, 7, v7, 12),
             wire.buffer(VERTEX, 1, v1), wire.draw(TRIANGLE, 0, 18), wire.end())
    c.check("color", t, FMT, img)
    return c



VS_DYN = """
struct In { float2 pos [[attribute(0)]]; float4 c [[attribute(1)]]; };
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(In in [[stage_in]]) { V o; o.pos = float4(in.pos, 0.0, 1.0); o.color = in.c; return o; }
"""


def dynamic_stride():
    """A layout of MTLBufferLayoutStrideDynamic: each bind states the stride (setVertexBuffer:offset:attributeStride:,
    the offset form, the bytes form; Metal 4 argument tables' setAddress:attributeStride: become these). Every quad's
    vertices sit at a different stride with junk between them, so a dropped or stale stride reads junk."""
    c = Case("vertex_dynamic_stride", "vertex", "dynamic-stride layout: quad A bound at stride 16, quad B at +offset "
             "stride 20 (offset form), quad C as bytes at stride 12")
    t = c.texture(FMT)
    vs = c.function(VS_DYN, "vertex")
    fs = c.function(FS_FLAT, "fragment")
    vd = VertexDescriptor([(0, wire.STRIDE_DYNAMIC, wire.STEP_VERTEX, 1)],
                          [(0, "Float2", 0, 0), (1, "UChar4Normalized", 8, 0)])
    pid = c.pipeline(vs, fs, [FMT], vd=vd)
    quads = [((4, 4, 28, 28), (255, 51, 0, 255), 16), ((36, 4, 60, 28), (0, 204, 102, 255), 20),
             ((4, 36, 60, 60), (153, 0, 255, 255), 12)]
    img = Image(64, 64, CLEAR)
    data = []
    for (x0, y0, x1, y1), codes, stride in quads:
        d = b""
        for p in ref.rect_tris(x0, y0, x1, y1):
            d += (clip2([p]) + bytes(codes)).ljust(stride, b"\xee")
        data.append(d)
        ref.fill_rect(img, x0, y0, x1, y1, tuple(v / 255 for v in codes))
    junk = b"\xee" * 24
    vb = c.buffer(data[0] + junk + data[1])
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid),
             wire.vertex_buffer_stride(0, vb, 0, 16), wire.draw(TRIANGLE, 0, 6),
             wire.vertex_buffer_offset_stride(0, len(data[0]) + len(junk), 20), wire.draw(TRIANGLE, 0, 6),
             wire.vertex_bytes_stride(0, data[2], 12), wire.draw(TRIANGLE, 0, 6), wire.end())
    c.check("color", t, FMT, img)
    return c

VS_DYN_MIXED = """
struct In { float2 corner [[attribute(0)]]; float2 origin [[attribute(1)]]; float4 color [[attribute(2)]];
            half2 size [[attribute(3)]]; };
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(In in [[stage_in]]) {
    V o; o.pos = float4(in.origin + in.corner * float2(in.size), 0.0, 1.0); o.color = in.color; return o; }
"""
DYN_CORNERS = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]


def _dyn_mixed_layout():
    """Corners (PerVertex, Float2 at 4), origins (PerInstance rate 1), colours (PerInstance rate 2) of dynamic
    stride at buffers 0, 3 and 5, and a static size layout (PerVertex, Half2, stride 4) at buffer 1."""
    return VertexDescriptor([(0, wire.STRIDE_DYNAMIC, wire.STEP_VERTEX, 1), (1, 4, wire.STEP_VERTEX, 1),
                             (3, wire.STRIDE_DYNAMIC, wire.STEP_INSTANCE, 1),
                             (5, wire.STRIDE_DYNAMIC, wire.STEP_INSTANCE, 2)],
                            [(0, "Float2", 4, 0), (1, "Float2", 0, 3), (2, "UChar4Normalized", 0, 5), (3, "Half2", 0, 1)])


def _spread(items, stride, lead=0):
    """`lead` junk bytes, then each item padded with junk to `stride` bytes."""
    return b"\xee" * lead + b"".join(d.ljust(stride, b"\xee") for d in items)


DYN_SIZE = pack("<2e", 2.0 * 12 / 64, -2.0 * 12 / 64)  # 12-pixel quads


def dynamic_stride_mixed():
    """Three layouts of MTLBufferLayoutStrideDynamic beside a static one: PerVertex corners, PerInstance origins
    (rate 1) and colours (rate 2). Draw 1 (4 instances): corners at stride 20, origins at 12, colours as bytes at 8.
    Draw 2 (indexed, base vertex 6, 4 instances): the corners move to their stride-24 copy (offset form), the
    origins and colours to other buffers at strides 16 and 12; the static layout keeps its stride. Junk between
    every element, so a stride taken from the wrong layout, a stale one or the static one reads junk."""
    c = Case("vertex_dynamic_stride_mixed", "vertex", "dynamic-stride PerVertex, PerInstance rate 1 and rate 2 "
             "layouts beside a static one; a direct draw at strides 20/12/8, then an indexed draw (base vertex 6) "
             "at 24 (offset form)/16/12")
    t = c.texture(FMT)
    pid = c.pipeline(c.function(VS_DYN_MIXED, "vertex"), c.function(FS_FLAT, "fragment"), [FMT],
                     vd=_dyn_mixed_layout())
    corners = [b"\xee" * 4 + f32(*p) for p in DYN_CORNERS]
    origins = [[(2 + 16 * i, 2) for i in range(4)], [(2 + 16 * i, 34 + 8 * (i % 2)) for i in range(4)]]
    colors = [[(255, 0, 51, 255), (0, 153, 255, 255)], [(204, 204, 51, 255), (102, 0, 204, 255)]]
    # draw 2 reads elements 6..11 of the stride-24 copy
    vb = c.buffer(_spread(corners, 20) + b"\xee" * 8 + _spread([b"\xdd" * 12] * 6 + corners, 24))
    at24 = 20 * 6 + 8
    ob = [c.buffer(_spread([_clip_origin(*o) for o in origins[0]], 12)),
          c.buffer(_spread([_clip_origin(*o) for o in origins[1]], 16, lead=16))]
    cb2 = c.buffer(_spread([bytes(k) for k in colors[1]], 12))
    sb = c.buffer(DYN_SIZE * 12)
    idx = c.buffer(pack("<6H", 0, 1, 2, 3, 4, 5))
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 1, sb),
             wire.vertex_buffer_stride(0, vb, 0, 20), wire.vertex_buffer_stride(3, ob[0], 0, 12),
             wire.vertex_bytes_stride(5, _spread([bytes(k) for k in colors[0]], 8), 8),
             wire.draw(TRIANGLE, 0, 6, instances=4),
             wire.vertex_buffer_offset_stride(0, at24, 24), wire.vertex_buffer_stride(3, ob[1], 16, 16),
             wire.vertex_buffer_stride(5, cb2, 0, 12),
             wire.draw_indexed(TRIANGLE, 6, wire.U16, idx, instances=4, base_vertex=6), wire.end())
    img = Image(64, 64, CLEAR)
    for d in range(2):
        for i, (x, y) in enumerate(origins[d]):
            ref.fill_rect(img, x, y, x + 12, y + 12, unorm8(colors[d][i // 2]))
    c.check("color", t, FMT, img)
    return c


def dynamic_stride_indirect():
    """drawPrimitives indirect and drawIndexedPrimitives indirect through a layout of MTLBufferLayoutStrideDynamic:
    the vertex count comes from the GPU, so the bound stride alone sets where each vertex is fetched."""
    c = Case("vertex_dynamic_stride_indirect", "vertex", "indirect and indexed indirect draws through dynamic-stride "
             "layouts (corners at stride 28, origins per instance at 20, colours at 8, each moved on with the offset "
             "form between draws), then the corners at stride 12 from bytes")
    t = c.texture(FMT)
    pid = c.pipeline(c.function(VS_DYN_MIXED, "vertex"), c.function(FS_FLAT, "fragment"), [FMT],
                     vd=_dyn_mixed_layout())
    corners = [b"\xee" * 4 + f32(*p) for p in DYN_CORNERS]
    origins = [(2 + 16 * i, 2 + 20 * j) for j in range(3) for i in range(4)]
    colors = [(255, 0, 51, 255), (0, 153, 255, 255), (204, 204, 51, 255), (102, 0, 204, 255), (51, 255, 102, 255),
              (255, 153, 0, 255)]
    vb = c.buffer(_spread(corners, 28))
    ob = c.buffer(_spread([_clip_origin(*o) for o in origins], 20))
    cb = c.buffer(_spread([bytes(k) for k in colors], 8))
    sb = c.buffer(DYN_SIZE * 6)
    idx = c.buffer(pack("<6H", 0, 1, 2, 3, 4, 5))
    # MTLDrawPrimitivesIndirectArguments {vertexCount, instanceCount, vertexStart, baseInstance} at 0 and 48,
    # MTLDrawIndexedPrimitivesIndirectArguments {indexCount, instanceCount, indexStart, baseVertex, baseInstance}
    # at 16; base instance 0 throughout, the offset form moves the per-instance layouts on by 4 instances.
    ab = c.buffer(u32(6, 4, 0, 0) + u32(6, 4, 0, 0, 0) + bytes(12) + u32(6, 4, 0, 0))
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 1, sb),
             wire.vertex_buffer_stride(0, vb, 0, 28), wire.vertex_buffer_stride(3, ob, 0, 20),
             wire.vertex_buffer_stride(5, cb, 0, 8), wire.draw_indirect(TRIANGLE, ab, 0),
             wire.vertex_buffer_offset_stride(3, 4 * 20, 20), wire.vertex_buffer_offset_stride(5, 2 * 8, 8),
             wire.draw_indexed_indirect(TRIANGLE, wire.U16, idx, 0, ab, 16),
             wire.vertex_bytes_stride(0, _spread(corners, 12), 12),
             wire.vertex_buffer_offset_stride(3, 8 * 20, 20), wire.vertex_buffer_offset_stride(5, 4 * 8, 8),
             wire.draw_indirect(TRIANGLE, ab, 48), wire.end())
    img = Image(64, 64, CLEAR)
    for draw in range(3):
        for i in range(4):
            x, y = origins[4 * draw + i]
            ref.fill_rect(img, x, y, x + 12, y + 12, unorm8(colors[2 * draw + i // 2]))
    c.check("color", t, FMT, img)
    return c


VS_STEP = """
struct In { float2 corner [[attribute(0)]]; float2 origin [[attribute(1)]]; float4 color [[attribute(2)]];
            float2 size [[attribute(3)]]; };
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(In in [[stage_in]]) {
    V o; o.pos = float4(in.origin + in.corner * in.size, 0.0, 1.0); o.color = in.color; return o; }
"""
CORNERS = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]


def _step_layout(origin_rate=1, color_rate=2):
    return VertexDescriptor([(0, 8, wire.STEP_VERTEX, 1), (1, 8, wire.STEP_INSTANCE, origin_rate),
                             (2, 4, wire.STEP_INSTANCE, color_rate), (3, 8, wire.STEP_CONSTANT, 0)],
                            [(0, "Float2", 0, 0), (1, "Float2", 0, 1), (2, "UChar4Normalized", 0, 2), (3, "Float2", 0, 3)])


def _clip_origin(x, y, w=64, h=64):
    return f32(2.0 * x / w - 1.0, 1.0 - 2.0 * y / h)


def step():
    """Per-vertex corners, a per-instance origin (step rate 1), a per-instance colour (step rate 2) and a
    constant size (only element 0 is ever read)."""
    c = Case("vertex_step", "vertex", "step functions: PerVertex, PerInstance rate 1 and 2, Constant")
    t = c.texture(FMT)
    vs = c.function(VS_STEP, "vertex")
    fs = c.function(FS_FLAT, "fragment")
    pid = c.pipeline(vs, fs, [FMT], vd=_step_layout())
    n = 8
    origins = [(2 + 16 * (i % 4), 2 + 16 * (i // 4) + 8 * (i % 2)) for i in range(n)]
    colors = [(255, 0, 0, 255), (0, 153, 255, 255), (204, 204, 51, 255), (102, 0, 204, 255)]
    corners = b"".join(f32(*p) for p in CORNERS)
    ob = c.buffer(b"".join(_clip_origin(x, y) for x, y in origins))
    cb = c.buffer(b"".join(bytes(k) for k in colors))
    # size of 12 pixels; the second element (never read) would make 4-pixel quads
    sb = c.buffer(f32(2.0 * 12 / 64, -2.0 * 12 / 64) + f32(2.0 * 4 / 64, -2.0 * 4 / 64))
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, c.buffer(corners)),
             wire.buffer(VERTEX, 1, ob), wire.buffer(VERTEX, 2, cb), wire.buffer(VERTEX, 3, sb),
             wire.draw(TRIANGLE, 0, 6, instances=n), wire.end())
    img = Image(64, 64, CLEAR)
    for i, (x, y) in enumerate(origins):
        ref.fill_rect(img, x, y, x + 12, y + 12, unorm8(colors[i // 2]))
    c.check("color", t, FMT, img)
    return c


VS_INSTANCE = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *p [[buffer(0)]],
              const device float2 *off [[buffer(1)]], const device float4 *col [[buffer(2)]]) {
    V o; o.pos = p[vid] + float4(off[iid], 0.0, 0.0); o.color = col[iid]; return o; }
"""


def _palette(n, skip_black=True):
    out = []
    for b in L:
        for g in L:
            for r in L:
                if skip_black and r == g == b == 0.0:
                    continue
                out.append((r, g, b, 1.0))
    return out[::5][:n] if n <= len(out) // 5 else out[:n]


def instance_id():
    c = Case("vertex_instance_id", "vertex", "[[instance_id]] selects a per-instance offset and colour (no vertex "
             "descriptor), 9 instances of one quad")
    t = c.texture(FMT)
    vs = c.function(VS_INSTANCE, "vertex")
    fs = c.function(FS_FLAT, "fragment")
    pid = c.pipeline(vs, fs, [FMT])
    n = 9
    cols = _palette(n)
    offs = [(20 * (i % 3), 20 * (i // 3)) for i in range(n)]
    pb = c.buffer(clip_positions(ref.rect_tris(2, 2, 18, 18), 64, 64))
    ob = c.buffer(b"".join(f32(2.0 * dx / 64, -2.0 * dy / 64) for dx, dy in offs))
    cb = c.buffer(float4s(cols))
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, pb), wire.buffer(VERTEX, 1, ob),
             wire.buffer(VERTEX, 2, cb), wire.draw(TRIANGLE, 0, 6, instances=n), wire.end())
    img = Image(64, 64, CLEAR)
    for i, (dx, dy) in enumerate(offs):
        ref.fill_rect(img, 2 + dx, 2 + dy, 18 + dx, 18 + dy, cols[i])
    c.check("color", t, FMT, img)
    return c


VS_BASE_INSTANCE = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], uint base [[base_instance]],
              const device float4 *p [[buffer(0)]], const device float2 *off [[buffer(1)]],
              const device float4 *col [[buffer(2)]]) {
    V o; o.pos = p[vid] + float4(off[iid], 0.0, 0.0); o.color = col[iid - base]; return o; }
"""


def base_instance():
    """[[instance_id]] includes the base instance; [[base_instance]] is the draw's base instance. The position
    comes from off[instance_id], the colour from col[instance_id - base_instance]."""
    c = Case("vertex_base_instance", "vertex", "[[instance_id]] counts from baseInstance; [[base_instance]] reads it")
    t = c.texture(FMT)
    vs = c.function(VS_BASE_INSTANCE, "vertex")
    fs = c.function(FS_FLAT, "fragment")
    pid = c.pipeline(vs, fs, [FMT])
    offs = [(16 * (i % 4), 16 * (i // 4)) for i in range(16)]
    cols = _palette(4)
    pb = c.buffer(clip_positions(ref.rect_tris(2, 2, 14, 14), 64, 64))
    ob = c.buffer(b"".join(f32(2.0 * dx / 64, -2.0 * dy / 64) for dx, dy in offs))
    cb = c.buffer(float4s(cols))
    draws = [(3, 5), (2, 0), (4, 11)]  # (instances, base instance)
    cmds = [target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, pb), wire.buffer(VERTEX, 1, ob),
            wire.buffer(VERTEX, 2, cb)]
    img = Image(64, 64, CLEAR)
    for n, base in draws:
        cmds.append(wire.draw(TRIANGLE, 0, 6, instances=n, base_instance=base))
        for i in range(n):
            dx, dy = offs[base + i]
            ref.fill_rect(img, 2 + dx, 2 + dy, 14 + dx, 14 + dy, cols[i])
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


def base_instance_fetch():
    """Per-instance attributes (step rate 1) are fetched from element baseInstance + i."""
    c = Case("vertex_base_instance_fetch", "vertex", "PerInstance attributes (rate 1) fetched at baseInstance + i")
    t = c.texture(FMT)
    vs = c.function(VS_STEP, "vertex")
    fs = c.function(FS_FLAT, "fragment")
    pid = c.pipeline(vs, fs, [FMT], vd=_step_layout(origin_rate=1, color_rate=1))
    n = 16
    origins = [(2 + 16 * (i % 4), 2 + 16 * (i // 4)) for i in range(n)]
    colors = [(51 * (i % 6), 51 * ((i // 2) % 6), 255 - 51 * (i % 3), 255) for i in range(n)]
    ob = c.buffer(b"".join(_clip_origin(x, y) for x, y in origins))
    cb = c.buffer(b"".join(bytes(k) for k in colors))
    sb = c.buffer(f32(2.0 * 12 / 64, -2.0 * 12 / 64))
    draws = [(3, 2), (1, 0), (4, 9), (2, 14)]
    cmds = [target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, c.buffer(b"".join(f32(*p) for p in CORNERS))),
            wire.buffer(VERTEX, 1, ob), wire.buffer(VERTEX, 2, cb), wire.buffer(VERTEX, 3, sb)]
    img = Image(64, 64, CLEAR)
    for cnt, base in draws:
        cmds.append(wire.draw(TRIANGLE, 0, 6, instances=cnt, base_instance=base))
        for i in range(base, base + cnt):
            x, y = origins[i]
            ref.fill_rect(img, x, y, x + 12, y + 12, unorm8(colors[i]))
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


VS_VID_COLOR = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]], const device float4 *col [[buffer(1)]]) {
    V o; o.pos = p[vid]; o.color = col[vid / 4]; return o; }
"""
VS_VD_COLOR = """
struct In { float2 pos [[attribute(0)]]; float4 color [[attribute(1)]]; };
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(In in [[stage_in]]) { V o; o.pos = float4(in.pos, 0.0, 1.0); o.color = in.color; return o; }
"""


def base_vertex():
    """drawIndexedPrimitives with baseVertex: [[vertex_id]] = index + baseVertex (top half, no vertex descriptor)
    and attributes fetched at index + baseVertex (bottom half, vertex descriptor), including a negative base."""
    c = Case("vertex_base_vertex", "vertex", "baseVertex added to [[vertex_id]] and to the attribute fetch index "
             "(one negative base vertex)")
    t = c.texture(FMT)
    fs = c.function(FS_FLAT, "fragment")
    p_vid = c.pipeline(c.function(VS_VID_COLOR, "vertex"), fs, [FMT])
    vd = VertexDescriptor([(0, 12, wire.STEP_VERTEX, 1)], [(0, "Float2", 0, 0), (1, "UChar4Normalized", 8, 0)])
    p_vd = c.pipeline(c.function(VS_VD_COLOR, "vertex"), fs, [FMT], vd=vd)
    # top: 4 quads (4 corners each) at x = 2 + 16k
    top = [(2 + 16 * k, 2, 14 + 16 * k, 14) for k in range(4)]
    cols = _palette(8)
    pos = b""
    for x0, y0, x1, y1 in top:
        pos += clip_positions([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 64, 64)
    pb, cb = c.buffer(pos), c.buffer(float4s(cols[:4]))
    idx = c.buffer(pack("<6H", 0, 1, 2, 0, 2, 3) + pack("<6H", 100, 101, 102, 100, 102, 103))
    # bottom: vertex-descriptor data, 4 quads, the last one through indices 100.. and a negative base vertex
    bottom = [(2 + 16 * k, 34, 14 + 16 * k, 62) for k in range(4)]
    codes = [(51, 102, 153, 255), (255, 204, 0, 255), (0, 255, 102, 255), (204, 51, 255, 255)]
    vdata = b""
    for (x0, y0, x1, y1), k in zip(bottom, codes):
        for p in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
            vdata += clip2([p]) + bytes(k)
    vb = c.buffer(vdata)
    cmds = [target_pass(t, 64, 64), wire.pipeline(p_vid), wire.buffer(VERTEX, 0, pb), wire.buffer(VERTEX, 1, cb)]
    img = Image(64, 64, CLEAR)
    for k, (bv, quad) in enumerate([(0, 0), (8, 2), (4, 1), (12, 3)]):
        cmds.append(wire.draw_indexed(TRIANGLE, 6, wire.U16, idx, base_vertex=bv))
        ref.fill_rect(img, *top[quad], cols[quad])
    cmds += [wire.pipeline(p_vd), wire.buffer(VERTEX, 0, vb)]
    for bv, off, quad in [(0, 0, 0), (4, 0, 1), (8, 0, 2), (12 - 100, 12, 3)]:
        cmds.append(wire.draw_indexed(TRIANGLE, 6, wire.U16, idx, off, base_vertex=bv))
        ref.fill_rect(img, *bottom[quad], unorm8(codes[quad]))
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


# RealityKit's final composite draw: a 2-layout vertex descriptor
# (buffer 0: Float4 position, stride 16; buffer 5: Float2 uv, stride 8) and drawIndexedPrimitives with 6 uint16
# indices, sampling a texture into a 1x BGRA8Unorm_sRGB target cleared to purple. The variants change one trait of
# RealityKit's draw at a time (and _all combines them) so a failing chip shows which trait loses the draw.
RK_FMT = "BGRA8Unorm_sRGB"
RK_PURPLE = (0.5, 0.0, 0.5, 1.0)
RK_OFF_POS, RK_OFF_UV = 83232, 166464   # RealityKit binds one MTLBuffer at several indices at offsets like these
VS_RK = """
struct In { float4 pos [[attribute(0)]]; float2 uv [[attribute(1)]]; };
struct V { float4 pos [[position]]; float2 uv; };
vertex V @FN@(In in [[stage_in]]) { V o; o.pos = in.pos; o.uv = in.uv; return o; }
"""
VS_RK_ALIAS = """
struct In { float4 pos [[attribute(0)]]; float2 uv [[attribute(1)]]; };
struct V { float4 pos [[position]]; float2 uv; };
vertex V @FN@(In in [[stage_in]], constant float4 *u [[buffer(2)]]) {
    V o; o.pos = float4(in.pos.xy * u[0].w, in.pos.zw); o.uv = in.uv; return o; }
"""
FS_RK_SAMPLE = """
struct V { float4 pos [[position]]; float2 uv; };
fragment float4 @FN@(V in [[stage_in]], texture2d<float> t [[texture(0)]]) {
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
    return t.sample(s, in.uv); }
"""
VS_RK_CLEAR_ALL = """
struct V { float4 pos [[position]]; };
vertex V @FN@(uint vid [[vertex_id]]) {
    V o; o.pos = float4((vid & 1u) ? 1.0 : -1.0, (vid & 2u) ? -1.0 : 1.0, 0.5, 1.0); return o; }
"""
FS_RK_GREEN = """
fragment float4 @FN@() { return float4(0.0, 1.0, 0.0, 1.0); }
"""
RK_CORNERS = [((-1.0, 1.0), (0.0, 0.0)), ((1.0, 1.0), (1.0, 0.0)), ((-1.0, -1.0), (0.0, 1.0)), ((1.0, -1.0), (1.0, 1.0))]
RK_JUNK = ((0.25, 0.25), (0.9, 0.1))     # a vertex fetched from the wrong place draws a visible wrong triangle


def rk_pattern(x, y):
    return (4 * x + 2, 4 * y + 1, ((x ^ y) * 8) & 0xff, 255)


def rk_composite(name, about, interleaved=False, uv_index=5, clear_all=False, offsets=False, alias=False,
                 index32=False, base_vertex=0):
    c = Case(name, "vertex", about)
    rt = c.texture(RK_FMT)
    tex = c.texture("RGBA8Unorm", 64, 64)
    c.upload(tex, bytes(v for y in range(64) for x in range(64) for v in rk_pattern(x, y)), 64, 64)
    vs = c.function(VS_RK_ALIAS if alias else VS_RK, "vertex")
    fs = c.function(FS_RK_SAMPLE, "fragment")
    if interleaved:
        vd = VertexDescriptor([(0, 24, wire.STEP_VERTEX, 1)], [(0, "Float4", 0, 0), (1, "Float2", 16, 0)])
    else:
        vd = VertexDescriptor([(0, 16, wire.STEP_VERTEX, 1), (uv_index, 8, wire.STEP_VERTEX, 1)],
                              [(0, "Float4", 0, 0), (1, "Float2", 0, uv_index)])
    pid = c.pipeline(vs, fs, [RK_FMT], vd=vd)
    verts = [RK_JUNK] * base_vertex + RK_CORNERS
    pos = b"".join(f32(p[0], p[1], 0.5, 1.0) for p, _ in verts)
    uv = b"".join(f32(*t) for _, t in verts)
    cmds = [target_pass(rt, 64, 64, clear=RK_PURPLE)]
    if clear_all:
        p0 = c.pipeline(c.function(VS_RK_CLEAR_ALL, "vertex"), c.function(FS_RK_GREEN, "fragment"), [RK_FMT])
        cmds += [wire.pipeline(p0), wire.draw(wire.TRIANGLE_STRIP, 0, 4)]
    cmds.append(wire.pipeline(pid))
    if interleaved:
        vb = c.buffer(b"".join(f32(p[0], p[1], 0.5, 1.0) + f32(*t) for p, t in verts))
        cmds.append(wire.buffer(VERTEX, 0, vb))
        pbuf, poff = vb, 0
    elif offsets:
        junk = b"\x7f" * (RK_OFF_UV + len(uv) + 64)
        data = bytearray(junk)
        data[RK_OFF_POS:RK_OFF_POS + len(pos)] = pos
        data[RK_OFF_UV:RK_OFF_UV + len(uv)] = uv
        vb = c.buffer(bytes(data))
        cmds += [wire.buffer(VERTEX, 0, vb, RK_OFF_POS), wire.buffer(VERTEX, uv_index, vb, RK_OFF_UV)]
        pbuf, poff = vb, RK_OFF_POS
    else:
        pb, ub = c.buffer(pos), c.buffer(uv)
        cmds += [wire.buffer(VERTEX, 0, pb), wire.buffer(VERTEX, uv_index, ub)]
        pbuf, poff = pb, 0
    if alias:   # the vertex buffer also read as a uniform: u[0].w is the first real vertex's w (1.0)
        cmds.append(wire.buffer(VERTEX, 2, pbuf, poff + 16 * base_vertex))
    idx = [0, 1, 2, 2, 1, 3]
    if index32:
        ioff = 16
        ib = c.buffer(u32(7, 7, 7, 7) + u32(*idx))
        itype = wire.U32
    else:
        ioff, ib, itype = 0, c.buffer(pack("<6H", *idx)), wire.U16
    cmds += [wire.texture(FRAGMENT, 0, tex),
             wire.draw_indexed(TRIANGLE, 6, itype, ib, ioff, base_vertex=base_vertex), wire.end()]
    c.commit(cmds)
    img = Image(64, 64, None)
    for y in range(64):
        for x in range(64):
            r, g, b, a = rk_pattern(x, y)
            img.px[y * 64 + x] = (r / 255, g / 255, b / 255, a / 255)
    # sRGB target: the sampled unorm8 value is sRGB-encoded on store; Metal does not specify that rounding
    c.check("composite", rt, RK_FMT, img, tol=1)
    return c


RK_BASE = ("clear to purple, then a 2-layout descriptor (buffer 0 Float4 stride 16, buffer 5 Float2 stride 8) and "
           "drawIndexed 6 uint16 indices sampling a 64x64 pattern into a 1x BGRA8Unorm_sRGB target")


def rk_cases():
    return [
        lambda: rk_composite("vertex_rk_composite", "RealityKit composite: " + RK_BASE),
        lambda: rk_composite("vertex_rk_composite_interleaved", "control: position and uv interleaved in one "
                             "layout at buffer 0 (stride 24)", interleaved=True),
        lambda: rk_composite("vertex_rk_composite_index1", "uv layout at buffer 1 instead of 5", uv_index=1),
        lambda: rk_composite("vertex_rk_composite_clear_all", "a fullscreen no-stage_in strip (vertexShaderClearAll) "
                             "draws green first", clear_all=True),
        lambda: rk_composite("vertex_rk_composite_offsets", f"one buffer bound at buffer 0 +{RK_OFF_POS} and "
                             f"buffer 5 +{RK_OFF_UV}", offsets=True),
        lambda: rk_composite("vertex_rk_composite_alias", "the position buffer is also read as a uniform at "
                             "[[buffer(2)]]", alias=True),
        lambda: rk_composite("vertex_rk_composite_u32", "uint32 indices at index-buffer offset 16", index32=True),
        lambda: rk_composite("vertex_rk_composite_base_vertex", "baseVertex 3 (three junk vertices first)",
                             base_vertex=3),
        lambda: rk_composite("vertex_rk_composite_all", "offsets, uniform alias, uint32 indices at offset 16 and "
                             "baseVertex 3 together", offsets=True, alias=True, index32=True, base_vertex=3),
    ]


# RealityKit's composite samples an RGBA16Float that a 4x MSAA pass earlier in the same command buffer resolved
# into (colour load DontCare, store MultisampleResolve; Depth32Float_Stencil8 DontCare/DontCare). Pass 1 is the
# composite as logged on g15s: ClearAll strip, then the 2-layout pipeline (blend off) drawIndexed 6 with uniform
# buffers bound at vertex 1-4 and fragment 1-3 from one shared buffer. The variants isolate the resolve path.
RK_PAT_BG = (0.25, 0.5, 0.75, 1.0)
# half-exact colours: a float -> half conversion of the fragment output is exact, whatever its rounding
RK_PAT = [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0), (1.0, 1.0, 0.0, 1.0), (0.0, 1.0, 1.0, 1.0),
          (1.0, 0.0, 1.0, 1.0), (0.1875, 0.375, 0.625, 1.0), (0.8125, 0.625, 0.375, 1.0), (0.375, 0.1875, 0.8125, 1.0),
          (0.625, 0.8125, 0.1875, 1.0)]
RK_QUAD = [((-1.0, 1.0), (0.0, 0.0)), ((-1.0, -1.0), (0.0, 1.0)), ((1.0, -1.0), (1.0, 1.0)), ((1.0, 1.0), (1.0, 0.0))]


def rk_resolved(name, about, view=False, split_cb=False, store_both=False, blit=False, no_ds=False, single=False):
    c = Case(name, "vertex", about)
    ds = formats.DEPTH["Depth32Float_Stencil8"]
    n = 1 if single else 4
    r1 = c.texture("RGBA16Float")
    ms = r1 if single else c.texture("RGBA16Float", samples=n)
    pp = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), ["RGBA16Float"],
                    depth=0 if no_ds else ds, stencil=0 if no_ds else ds, samples=n)
    rects = [((0, 0, 64, 64), RK_PAT_BG)]
    rects += [((3 + 12 * (k % 5), 4 + 30 * (k // 5), 12 + 12 * (k % 5), 26 + 30 * (k // 5)), RK_PAT[k]) for k in range(10)]
    pts, blocks, pat = [], [], Image(64, 64, None)
    for r, colour in rects:
        pts += ref.rect_tris(*r)
        blocks.append(f32(*colour).ljust(256, b"\0"))
        ref.fill_rect(pat, *r, colour)
    vb = c.buffer(clip_positions([(float(p[0]), float(p[1]), 0.0) for p in pts], 64, 64))
    ub = c.buffer(b"".join(blocks))
    if single:
        a = Attachment(r1, load=wire.DONT_CARE, store=wire.STORE)
    else:
        a = Attachment(ms, load=wire.DONT_CARE, store=wire.STORE_AND_RESOLVE if store_both else wire.RESOLVE,
                       resolve=r1)
    d = s = None
    if not no_ds:
        dt = c.texture("Depth32Float_Stencil8", samples=n, usage=wire.RENDER_TARGET)
        d = Attachment(dt, load=wire.DONT_CARE, store=wire.STORE_DONT_CARE)
        s = Attachment(dt, load=wire.DONT_CARE, store=wire.STORE_DONT_CARE)
    pass0 = [wire.render_pass([a], 64, 64, depth=d, stencil=s, samples=n), wire.pipeline(pp),
             wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, ub)]
    for k in range(len(rects)):
        pass0 += [wire.buffer_offset(FRAGMENT, 0, 256 * k), wire.draw(TRIANGLE, 6 * k, 6)]
    pass0.append(wire.end())
    sampled = r1
    if blit:   # copy the resolve through a buffer into a fresh texture and sample the copy
        r2 = c.texture("RGBA16Float")
        tb = c.buffer(length=64 * 64 * 8)
        pass0 += [wire.copy_texture_to_buffer(r1, 0, 0, (0, 0, 0), (64, 64, 1), tb, 0, 512, 512 * 64),
                  wire.copy_buffer_to_texture(tb, 0, 512, 512 * 64, (64, 64, 1), r2, 0, 0, (0, 0, 0))]
        sampled = r2
    elif view:
        sampled = c.view(r1, "RGBA16Float")
    rt = c.texture(RK_FMT)
    vs = c.function(VS_RK, "vertex")
    fs = c.function(FS_RK_SAMPLE, "fragment")
    vd = VertexDescriptor([(0, 16, wire.STEP_VERTEX, 1), (5, 8, wire.STEP_VERTEX, 1)],
                          [(0, "Float4", 0, 0), (1, "Float2", 0, 5)])
    pid = c.pipeline(vs, fs, [RK_FMT], vd=vd)
    p0 = c.pipeline(c.function(VS_RK_CLEAR_ALL, "vertex"), c.function(FS_RK_GREEN, "fragment"), [RK_FMT])
    pb = c.buffer(b"".join(f32(p[0], p[1], 0.0, 1.0) for p, _ in RK_QUAD))
    tcb = c.buffer(b"".join(f32(*t) for _, t in RK_QUAD))
    ib = c.buffer(pack("<6H", 0, 1, 2, 0, 2, 3))
    uni = c.buffer(b"".join(f32(1.0, 0.5, 0.25, 0.125) for _ in range(56 * 1024 // 16)))
    pass1 = [target_pass(rt, 64, 64, clear=RK_PURPLE), wire.pipeline(p0), wire.draw(wire.TRIANGLE_STRIP, 0, 4),
             wire.pipeline(pid), wire.buffer(VERTEX, 0, pb), wire.buffer(VERTEX, 5, tcb)]
    pass1 += [wire.buffer(VERTEX, i, uni, off) for i, off in ((1, 52736), (2, 52992), (3, 53248), (4, 54528))]
    pass1 += [wire.buffer(FRAGMENT, i, uni, off) for i, off in ((1, 0), (2, 51968), (3, 54784))]
    pass1 += [wire.texture(FRAGMENT, 0, sampled), wire.draw_indexed(TRIANGLE, 6, wire.U16, ib), wire.end()]
    if split_cb:
        c.commit(pass0)
        c.commit(pass1)
    else:
        c.commit(pass0, pass1)
    c.check("resolve", r1, "RGBA16Float", pat)
    c.check("composite", rt, RK_FMT, pat, tol=1)
    return c


RK_RESOLVED = ("a 4x RGBA16Float pass (load DontCare, 11 draws, MultisampleResolve; Depth32Float_Stencil8 DontCare) "
               "resolves a pattern, then in the same command buffer the composite (ClearAll strip, 2-layout "
               "drawIndexed 6) samples the resolve into a 1x BGRA8Unorm_sRGB target")


def rk2_cases():
    return [
        lambda: rk_resolved("vertex_rk_composite_resolved", "RealityKit composite of a resolve: " + RK_RESOLVED),
        lambda: rk_resolved("vertex_rk_composite_resolved_view", "samples newTextureViewWithPixelFormat: of the "
                            "resolve target", view=True),
        lambda: rk_resolved("vertex_rk_composite_resolved_split_cb", "pass 1 in a separate command buffer",
                            split_cb=True),
        lambda: rk_resolved("vertex_rk_composite_resolved_store_both", "StoreAndMultisampleResolve",
                            store_both=True),
        lambda: rk_resolved("vertex_rk_composite_resolved_blit_between", "control: the resolve copied by blit into "
                            "a fresh texture, which is sampled", blit=True),
        lambda: rk_resolved("vertex_rk_composite_resolved_no_ds", "pass 0 without its depth/stencil attachment",
                            no_ds=True),
        lambda: rk_resolved("vertex_rk_composite_resolved_1x", "control: pass 0 renders 1x RGBA16Float directly "
                            "(no resolve)", single=True),
    ]


# RealityKit's composite declares texture2d_array<half, sample> and samples slice 0; the texture it binds is a 2D
# array of one layer (or a 2D array view of a 2D texture). The composite draw above, sampling such a texture.
FS_RK_ARRAY = """
struct V { float4 pos [[position]]; float2 uv; };
fragment half4 @FN@(V in [[stage_in]], texture2d_array<half> t [[texture(0)]]) {
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
    return t.sample(s, in.uv, @SLICE@); }
"""

FS_RK_2D = """
struct V { float4 pos [[position]]; float2 uv; };
fragment half4 @FN@(V in [[stage_in]], texture2d<half> t [[texture(0)]]) {
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
    return t.sample(s, in.uv); }
"""

def rk_half_texel(x, y):
    return (x / 64, y / 64, ((x ^ y) & 15) / 16, 1.0)


def rk_unorm_texel(x, y):
    return (4 * x + 2, 4 * y + 1, ((x ^ y) * 8) & 0xff, 255)


def rk_array(name, about, kind, rgba8=False):
    c = Case(name, "textures", about)
    fmt = "RGBA8Unorm" if rgba8 else "RGBA16Float"
    if rgba8:
        texel = rk_unorm_texel
        data = bytes(v for y in range(64) for x in range(64) for v in texel(x, y))
        want = lambda x, y: tuple(v / 255 for v in texel(x, y))  # noqa: E731
    else:
        texel = rk_half_texel
        data = b"".join(pack("<4e", *texel(x, y)) for y in range(64) for x in range(64))
        want = texel
    slice_ = 0
    if kind == "view1":
        base = c.texture(fmt, 64, 64)
        c.upload(base, data, 64, 64)
        tex = c.view(base, fmt, ttype=wire.TEX_2D_ARRAY, levels=(0, 1), slices=(0, 1))
    elif kind == "1slice":
        tex = c.texture(fmt, 64, 64, ttype=wire.TEX_2D_ARRAY, array=1)
        c.upload(tex, data, 64, 64, slice=0)
    elif kind == "plain2d":
        tex = c.texture(fmt, 64, 64)
        c.upload(tex, data, 64, 64)
    else:  # 2slice / view_of_array: slice 0 holds a constant and slice 1 the pattern
        tex = c.texture(fmt, 64, 64, ttype=wire.TEX_2D_ARRAY, array=2)
        other = bytes((255, 0, 0, 255)) * 4096 if rgba8 else pack("<4e", 1.0, 0.0, 0.0, 1.0) * 4096
        c.upload(tex, other, 64, 64, slice=0)
        c.upload(tex, data, 64, 64, slice=1)
        if kind == "view_of_array":   # a 1-slice 2D-array view of slice 1, sampled at its slice 0
            tex = c.view(tex, fmt, ttype=wire.TEX_2D_ARRAY, levels=(0, 1), slices=(1, 1))
        else:
            slice_ = 1
    rt = c.texture(fmt)
    vs = c.function(VS_RK, "vertex")
    fs = c.function(FS_RK_2D if kind == "plain2d" else FS_RK_ARRAY.replace("@SLICE@", str(slice_)), "fragment")
    vd = VertexDescriptor([(0, 16, wire.STEP_VERTEX, 1), (5, 8, wire.STEP_VERTEX, 1)],
                          [(0, "Float4", 0, 0), (1, "Float2", 0, 5)])
    pid = c.pipeline(vs, fs, [fmt], vd=vd)
    pb = c.buffer(b"".join(f32(p[0], p[1], 0.0, 1.0) for p, _ in RK_QUAD))
    tcb = c.buffer(b"".join(f32(*t) for _, t in RK_QUAD))
    ib = c.buffer(pack("<6H", 0, 1, 2, 0, 2, 3))
    c.commit(target_pass(rt, 64, 64, clear=RK_PURPLE), wire.pipeline(pid), wire.buffer(VERTEX, 0, pb),
             wire.buffer(VERTEX, 5, tcb), wire.texture(FRAGMENT, 0, tex),
             wire.draw_indexed(TRIANGLE, 6, wire.U16, ib), wire.end())
    img = Image(64, 64, None)
    for y in range(64):
        for x in range(64):
            img.px[y * 64 + x] = want(x, y)
    c.check("sample", rt, fmt, img)
    return c


def rk4_cases():
    return [
        lambda: rk_array("textures_rk_2darray_view1", "texture2d_array<half> sampled at slice 0 through a 2D-array "
                         "view (levels 0..1, slices 0..1) of a 2D RGBA16Float texture, RealityKit's composite input",
                         "view1"),
        lambda: rk_array("textures_rk_2darray_1slice", "texture2d_array<half> sampled at slice 0 of a 2D-array "
                         "RGBA16Float texture with arrayLength 1", "1slice"),
        lambda: rk_array("textures_rk_2darray_2slice", "control: slice 1 of a 2D-array RGBA16Float texture with "
                         "arrayLength 2", "2slice"),
        lambda: rk_array("textures_rk_2darray_view1_rgba8", "the 2D-array view of a 2D texture, as RGBA8Unorm",
                         "view1", rgba8=True),
        lambda: rk_array("textures_rk_2d_control", "control: texture2d<half> sampling a 2D RGBA16Float texture "
                         "(the path that turning 1-layer arrays into 2D serves)", "plain2d"),
        lambda: rk_array("textures_rk_2darray_view_of_array", "a 1-slice 2D-array view (slice 1) of a 2-slice 2D-array "
                         "RGBA16Float texture, sampled at slice 0", "view_of_array"),
    ]


CASES = [formats_float, formats_norm, formats_sint, formats_uint, expand, layouts, dynamic_stride,
         dynamic_stride_mixed, dynamic_stride_indirect, step, instance_id, base_instance,
         base_instance_fetch, base_vertex]
CASES += rk_cases()
CASES += rk2_cases()
CASES += rk4_cases()

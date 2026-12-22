"""Helpers for the blend, formats and mrt families: geometry shared by several pipelines with per-draw
fragment uniforms, fragment shaders for each output type, exactly representable values per pixel format,
and the host-side blend equation."""
import math
from struct import pack, unpack

from cases.common import *  # noqa: F401,F403
import case as C
import formats
from formats import FORMATS

SLOT = 256  # fragment uniforms of one draw, selected with setFragmentBufferOffset
F16, U8 = "RGBA16Float", "BGRA8Unorm"
# MTLColorWriteMask
RED, GREEN, BLUE, ALPHA, ALL = 8, 4, 2, 1, 15
MASK_BITS = (RED, GREEN, BLUE, ALPHA)

FS_DUAL = """
struct O { float4 c0 [[color(0), index(0)]]; float4 c1 [[color(0), index(1)]]; };
fragment O @FN@(constant float4 *c [[buffer(0)]]) { O o; o.c0 = c[0]; o.c1 = c[1]; return o; }
"""


def fs_typed(shader_type):
    """Constant colour of the given return type from fragment buffer 0."""
    return f"\nfragment {shader_type} @FN@(constant {shader_type} &c [[buffer(0)]]) {{ return c; }}\n"


def fs_mrt(atts):
    """One output per present attachment: atts is a list of formats (or None) indexed by colour index.
    The uniforms hold one 16-byte value per present attachment, in index order."""
    fields, outs, body = [], [], []
    for i, f in enumerate(atts):
        if f is None:
            continue
        t = FORMATS[f].shader_type if isinstance(f, str) else f.shader_type
        fields.append(f"{t} v{i};")
        outs.append(f"{t} c{i} [[color({i})]];")
        body.append(f"o.c{i} = u.v{i};")
    return (f"\nstruct U {{ {' '.join(fields)} }};\nstruct O {{ {' '.join(outs)} }};\n"
            f"fragment O @FN@(constant U &u [[buffer(0)]]) {{ O o; {' '.join(body)} return o; }}\n")


def pad4(v, fill=(0, 0, 0, 1)):
    v = tuple(v)
    return v + tuple(fill)[len(v):]


def f4(*v):
    return pack("<4f", *pad4(v))


def value_bytes(fmt, v):
    """16 bytes of the shader value `v` for a fragment function returning fmt.shader_type."""
    fmt = FORMATS[fmt] if isinstance(fmt, str) else fmt
    v = pad4(v)
    t = fmt.shader_type
    if t == "uint4":
        return pack("<4I", *[int(x) & 0xffffffff for x in v])
    if t == "int4":
        return pack("<4i", *[int(x) for x in v])
    return pack("<4f", *v)


class Scene:
    """Rectangles through VS_POS (positions at vertex buffer 0) drawn by any number of pipelines; each draw
    selects its fragment uniforms (<= 256 bytes) at fragment buffer 0 with setFragmentBufferOffset.
    Commands may be built before the buffers exist: flush() (or commit()) records them first."""

    def __init__(self, case):
        self.case = case
        self.vs = case.function(C.VS_POS, "vertex")
        self.verts, self.rects, self.slots = [], {}, []
        self.vb, self.ub = case.new_id(), case.new_id()
        self.flushed = False

    def rect(self, x0, y0, x1, y1):
        key = (x0, y0, x1, y1)
        if key not in self.rects:
            if self.flushed:
                raise ValueError("geometry added after flush")
            self.rects[key] = (len(self.verts), 6)
            self.verts += ref.rect_tris(x0, y0, x1, y1)
        return self.rects[key]

    def slot(self, data):
        if len(data) > SLOT:
            raise ValueError("uniforms larger than one slot")
        if data not in self.slots:
            if self.flushed:
                raise ValueError("uniforms added after flush")
            self.slots.append(data)
        return self.slots.index(data)

    def bind(self, pid):
        return [wire.pipeline(pid), wire.buffer(VERTEX, 0, self.vb), wire.buffer(FRAGMENT, 0, self.ub)]

    def draw(self, rect, data):
        start, count = rect if isinstance(rect, tuple) and len(rect) == 2 else self.rect(*rect)
        return [wire.buffer_offset(FRAGMENT, 0, SLOT * self.slot(data)), wire.draw(TRIANGLE, start, count)]

    def _emit(self, bid, data):
        # the records Case.buffer() writes, for an id allocated up front
        length = (max(len(data), 16) + 15) & ~15
        self.case.records.append((wire.BUF_NEW, wire.u64(bid, length, 0, 0) + wire.u32(0, 0)))
        self.case.records.append((wire.BUF_WRITE, wire.u64(bid, 0, len(data)) + data))

    def flush(self):
        if not self.flushed:
            self.flushed = True
            self._emit(self.vb, clip_positions(self.verts, self.case.w, self.case.h))
            self._emit(self.ub, b"".join(s.ljust(SLOT, b"\0") for s in self.slots))

    def commit(self, *cmds):
        self.flush()
        self.case.commit(*cmds)


# Exactly representable values ------------------------------------------------------------------------------------

def widths(fmt):
    """Stored bits per channel r, g, b, a (8 for a channel the format lacks)."""
    if fmt.fields is not None:
        d = {c: w for c, _, w in fmt.fields}
        return [d.get(c, 8) for c in "rgba"]
    return [8 * fmt.size] * 4


UNORM_F = [(0, 1, 0.2, 1), (1, 0, 0.6, 0.4), (1 / 3, 2 / 3, 1, 0), (0.8, 0.4, 0, 0.6)]
SNORM_F = [(-1, 1, 0.2, -0.6), (0, -0.2, 1 / 3, 1), (0.6, -1 / 3, -1, 0.4), (-0.8, 0.8, 0, -0.4)]
SRGB_V = [(0.2, 0.5, 0.8, 0.4), (0.0, 1.0, 0.04, 1.0), (0.6, 0.1, 0.3, 0.2), (0.9, 0.7, 0.002, 0.8)]
HALF_V = [(0.25, -1.5, 1024.0, 1.0), (-65504.0, 0.0, 2.0 ** -10, 0.5), (3.0, -0.125, -2048.0, 0.75),
          (1 / 1024, 100.0, -7.5, -1.0)]
FLOAT_V = [(0.25, -1.5, 1024.0, 1.0), (2.0 ** 100, -2.0 ** -100, 3.0, 0.5),
           (unpack("<f", pack("<f", 1 / 3))[0], -7.5, 1e6, 0.0), (-0.75, 123.5, -4096.0, 2.0)]
RG11B10_V = [(0.25, 1.5, 1024.0, 1.0), (0.0, 3.0, 0.75, 1.0), (65024.0, 0.5, 64512.0, 1.0),
             (2.0 ** -14, 10.0, 1.0, 1.0)]
RGB9E5_V = [(1.0, 0.5, 0.25, 1.0), (1024.0, 512.0, 4.0, 1.0), (0.0, 3.0, 0.0, 1.0), (0.0625, 0.03125, 0.0, 1.0)]
UINT_T = [("max", "0", "7", "half"), ("1", "max-1", "100", "max"), ("0", "1", "2", "3"), ("half", "max", "42", "1")]
SINT_T = [("min", "max", "-1", "5"), ("0", "-2", "max-1", "min+1"), ("1", "-100", "100", "0"),
          ("max", "min", "7", "-7")]


def _int(sym, bits, signed):
    lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
    v = {"max": hi, "min": lo, "half": (hi + 1) // 2, "max-1": hi - 1, "min+1": lo + 1}.get(sym)
    v = int(sym) if v is None else v
    return max(lo, min(hi, v))


def format_values(fmt):
    """Four shader values (4 components) that `fmt` stores exactly (sRGB: within the 8-bit encoding)."""
    fmt = FORMATS[fmt] if isinstance(fmt, str) else fmt
    k = fmt.kind
    if k == "unorm":
        ws = widths(fmt)
        return [tuple(round(f * ((1 << w) - 1)) / ((1 << w) - 1) for f, w in zip(row, ws)) for row in UNORM_F]
    if k == "snorm":
        m = (1 << (8 * fmt.size - 1)) - 1
        return [tuple(round(f * m) / m for f in row) for row in SNORM_F]
    if k == "srgb":
        return SRGB_V
    if k == "half":
        return HALF_V
    if k == "float":
        return FLOAT_V
    if k == "rg11b10f":
        return RG11B10_V
    if k == "rgb9e5":
        return RGB9E5_V
    if k in ("uint", "sint"):
        ws = widths(fmt)
        table = UINT_T if k == "uint" else SINT_T
        return [tuple(_int(s, w, k == "sint") for s, w in zip(row, ws)) for row in table]
    raise ValueError(k)


# Blending -------------------------------------------------------------------------------------------------------

def _round_unorm(v, m):
    return math.floor(min(max(v, 0.0), 1.0) * m + 0.5) / m


def quantize(fmt, v):
    """The value a render target of `fmt` keeps for the shader value v, read back as a float (blend input)."""
    fmt = FORMATS[fmt] if isinstance(fmt, str) else fmt
    v = pad4(v)
    if fmt.kind == "unorm" and fmt.fields is None:
        return tuple(_round_unorm(x, (1 << (8 * fmt.size)) - 1) for x in v)
    if fmt.kind == "srgb":
        return tuple(formats.srgb_decode(_round_unorm(formats.srgb_encode(x), 255)) for x in v[:3]) + \
            (_round_unorm(v[3], 255),)
    if fmt.kind == "half":
        return tuple(unpack("<e", pack("<e", x))[0] for x in v)
    if fmt.kind == "float":
        return tuple(unpack("<f", pack("<f", x))[0] for x in v)
    raise ValueError(f"quantize: {fmt}")


def factor(name, ch, s, s1, d, bc):
    """MTLBlendFactor `name` for channel ch (3 = alpha)."""
    a = ch == 3
    return {
        "Zero": 0.0, "One": 1.0,
        "SourceColor": s[ch], "OneMinusSourceColor": 1 - s[ch],
        "SourceAlpha": s[3], "OneMinusSourceAlpha": 1 - s[3],
        "DestinationColor": d[ch], "OneMinusDestinationColor": 1 - d[ch],
        "DestinationAlpha": d[3], "OneMinusDestinationAlpha": 1 - d[3],
        "SourceAlphaSaturated": 1.0 if a else min(s[3], 1 - d[3]),
        "BlendColor": bc[ch], "OneMinusBlendColor": 1 - bc[ch],
        "BlendAlpha": bc[3], "OneMinusBlendAlpha": 1 - bc[3],
        "Source1Color": s1[ch], "OneMinusSource1Color": 1 - s1[ch],
        "Source1Alpha": s1[3], "OneMinusSource1Alpha": 1 - s1[3],
    }[name]


BLEND_COLOR_FACTORS = {"BlendColor", "OneMinusBlendColor", "BlendAlpha", "OneMinusBlendAlpha"}
DUAL_FACTORS = {"Source1Color", "OneMinusSource1Color", "Source1Alpha", "OneMinusSource1Alpha"}


def uses(att, names):
    return att.blend and any(f in names for f in (att.src, att.dst, att.src_a, att.dst_a))


def blend(att, s, d, s1=(0, 0, 0, 0), bc=(0, 0, 0, 0)):
    """Value written to colour attachment `att` (case.Color) for source s over stored destination d (as read
    back, see quantize). Normalized targets: inputs must lie in [0, 1] (no source clamp is relied on) and the
    result is clamped. Min/Max ignore the factors. Masked channels keep d."""
    s, d, s1, bc = pad4(s), pad4(d), pad4(s1), pad4(bc)
    norm = att.fmt.kind in ("unorm", "srgb")
    if norm and att.blend and any(not 0 <= x <= 1 for x in s + d + s1 + bc):
        raise ValueError("normalized blend inputs outside [0, 1]")
    out = []
    for ch in range(4):
        if not att.blend:
            r = s[ch]
        else:
            sf, df, op = (att.src, att.dst, att.op) if ch < 3 else (att.src_a, att.dst_a, att.op_a)
            S = s[ch] * factor(sf, ch, s, s1, d, bc)
            D = d[ch] * factor(df, ch, s, s1, d, bc)
            r = {"Add": S + D, "Subtract": S - D, "ReverseSubtract": D - S,
                 "Min": min(s[ch], d[ch]), "Max": max(s[ch], d[ch])}[op]
            if norm:
                r = min(max(r, 0.0), 1.0)
        out.append(r if att.mask & MASK_BITS[ch] else d[ch])
    return tuple(out)


def exact(fmt, v):
    """Whether the target stores v without rounding (unorm: on a step; half/float: representable)."""
    fmt = FORMATS[fmt] if isinstance(fmt, str) else fmt
    v = pad4(v)
    if fmt.kind == "unorm" and fmt.fields is None:
        m = (1 << (8 * fmt.size)) - 1
        return all(abs(x * m - round(x * m)) < 1e-6 for x in v)
    if fmt.kind == "half":
        return all(unpack("<e", pack("<e", x))[0] == x for x in v)
    if fmt.kind == "float":
        return all(unpack("<f", pack("<f", x))[0] == x for x in v)
    return False


def check_split(c, label, tex, fmt, img, ex, tol=1):
    """Check exactly stored pixels with tolerance 0 and the rest (rounded products, sRGB) within `tol` steps."""
    a, b = img.copy(), img.copy()
    a.px = [p if p is not None and e else None for p, e in zip(img.px, ex.px)]
    b.px = [p if p is not None and not e else None for p, e in zip(img.px, ex.px)]
    if any(p is not None for p in a.px):
        c.check(label, tex, fmt, a)
    if any(p is not None for p in b.px):
        c.check(f"{label}_rounded", tex, fmt, b, tol=tol)


def tile_bytes(fmts):
    """Conservative tile memory per pixel for a set of colour attachments: every attachment rounded up to
    4-byte alignment, sRGB and packed formats counted at twice their size."""
    total = 0
    for f in fmts:
        if f is None:
            continue
        f = FORMATS[f] if isinstance(f, str) else f
        n = f.pixel * (2 if f.kind == "srgb" or f.fields is not None or f.kind in ("rg11b10f", "rgb9e5") else 1)
        total += (n + 3) & ~3
    return total

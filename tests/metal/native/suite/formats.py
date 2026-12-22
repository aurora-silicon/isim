"""Metal pixel formats: raw values, memory layout, how a shader value is stored and how it is compared.

A colour value is what the fragment function returns: floats for float/unorm/snorm/sRGB formats,
integers for Uint/Sint formats. `store(fmt, value)` gives the bytes Metal keeps for it.
"""
import math
from struct import pack

import wire


class Fmt:
    def __init__(self, name, raw, kind, chans, size=None, order="rgba", fields=None, bits=None):
        self.name, self.raw, self.kind, self.chans = name, raw, kind, chans
        self.size, self.order, self.fields, self.bits = size, order, fields, bits

    @property
    def pixel(self):
        if self.fields is not None or self.kind in ("rg11b10f", "rgb9e5"):
            return self.bits // 8
        return self.size * len(self.order)

    @property
    def integer(self):
        return self.kind in ("uint", "sint")

    @property
    def shader_type(self):
        return {"uint": "uint4", "sint": "int4"}.get(self.kind, "float4")

    def __repr__(self):
        return self.name


FORMATS = {}


def _add(*args, **kw):
    f = Fmt(*args, **kw)
    FORMATS[f.name] = f
    return f


for name, raw, kind, n, size in [
        ("R8Unorm", 10, "unorm", 1, 1), ("R8Unorm_sRGB", 11, "srgb", 1, 1), ("R8Snorm", 12, "snorm", 1, 1),
        ("R8Uint", 13, "uint", 1, 1), ("R8Sint", 14, "sint", 1, 1),
        ("R16Unorm", 20, "unorm", 1, 2), ("R16Snorm", 22, "snorm", 1, 2), ("R16Uint", 23, "uint", 1, 2),
        ("R16Sint", 24, "sint", 1, 2), ("R16Float", 25, "half", 1, 2),
        ("RG8Unorm", 30, "unorm", 2, 1), ("RG8Unorm_sRGB", 31, "srgb", 2, 1), ("RG8Snorm", 32, "snorm", 2, 1),
        ("RG8Uint", 33, "uint", 2, 1), ("RG8Sint", 34, "sint", 2, 1),
        ("R32Uint", 53, "uint", 1, 4), ("R32Sint", 54, "sint", 1, 4), ("R32Float", 55, "float", 1, 4),
        ("RG16Unorm", 60, "unorm", 2, 2), ("RG16Snorm", 62, "snorm", 2, 2), ("RG16Uint", 63, "uint", 2, 2),
        ("RG16Sint", 64, "sint", 2, 2), ("RG16Float", 65, "half", 2, 2),
        ("RGBA8Unorm", 70, "unorm", 4, 1), ("RGBA8Unorm_sRGB", 71, "srgb", 4, 1),
        ("RGBA8Snorm", 72, "snorm", 4, 1), ("RGBA8Uint", 73, "uint", 4, 1), ("RGBA8Sint", 74, "sint", 4, 1),
        ("RG32Uint", 103, "uint", 2, 4), ("RG32Sint", 104, "sint", 2, 4), ("RG32Float", 105, "float", 2, 4),
        ("RGBA16Unorm", 110, "unorm", 4, 2), ("RGBA16Snorm", 112, "snorm", 4, 2),
        ("RGBA16Uint", 113, "uint", 4, 2), ("RGBA16Sint", 114, "sint", 4, 2), ("RGBA16Float", 115, "half", 4, 2),
        ("RGBA32Uint", 123, "uint", 4, 4), ("RGBA32Sint", 124, "sint", 4, 4), ("RGBA32Float", 125, "float", 4, 4)]:
    _add(name, raw, kind, n, size, "rgba"[:n])
_add("A8Unorm", 1, "unorm", 1, 1, "a")
_add("BGRA8Unorm", 80, "unorm", 4, 1, "bgra")
_add("BGRA8Unorm_sRGB", 81, "srgb", 4, 1, "bgra")
# Packed formats name their components from the least significant bit.
_add("B5G6R5Unorm", 40, "unorm", 3, fields=[("r", 11, 5), ("g", 5, 6), ("b", 0, 5)], bits=16)
_add("A1BGR5Unorm", 41, "unorm", 4, fields=[("r", 11, 5), ("g", 6, 5), ("b", 1, 5), ("a", 0, 1)], bits=16)
_add("ABGR4Unorm", 42, "unorm", 4, fields=[("r", 12, 4), ("g", 8, 4), ("b", 4, 4), ("a", 0, 4)], bits=16)
_add("BGR5A1Unorm", 43, "unorm", 4, fields=[("r", 10, 5), ("g", 5, 5), ("b", 0, 5), ("a", 15, 1)], bits=16)
_add("RGB10A2Unorm", 90, "unorm", 4, fields=[("r", 0, 10), ("g", 10, 10), ("b", 20, 10), ("a", 30, 2)], bits=32)
_add("RGB10A2Uint", 91, "uint", 4, fields=[("r", 0, 10), ("g", 10, 10), ("b", 20, 10), ("a", 30, 2)], bits=32)
_add("BGR10A2Unorm", 94, "unorm", 4, fields=[("r", 20, 10), ("g", 10, 10), ("b", 0, 10), ("a", 30, 2)], bits=32)
_add("RG11B10Float", 92, "rg11b10f", 3, bits=32)
_add("RGB9E5Float", 93, "rgb9e5", 3, bits=32)

DEPTH = {"Depth16Unorm": 250, "Depth32Float": 252, "Stencil8": 253, "Depth24Unorm_Stencil8": 255,
         "Depth32Float_Stencil8": 260, "X32_Stencil8": 261}
for _name, _raw in DEPTH.items():
    globals()[_name.replace("_", "")] = _raw
DEPTH_NAME = {raw: name for name, raw in DEPTH.items()}

# Every format Apple GPUs render to (MTLPixelFormat capabilities, Apple7+).
RENDERABLE = [n for n in FORMATS if n != "A8Unorm"]


def srgb_encode(v):
    v = min(max(v, 0.0), 1.0)
    return v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def srgb_decode(v):
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _unorm(v, bits):
    m = (1 << bits) - 1
    return int(math.floor(min(max(v, 0.0), 1.0) * m + 0.5))


def _snorm(v, bits):
    m = (1 << (bits - 1)) - 1
    q = int(math.floor(min(max(v, -1.0), 1.0) * m + 0.5)) if v >= 0 else -int(math.floor(-min(max(v, -1.0), 1.0) * m + 0.5))
    return q & ((1 << bits) - 1)


def _small_float(v, man_bits):
    """Unsigned float with a 5-bit exponent (RG11B10Float). Only exactly representable values are used."""
    if v <= 0:
        return 0
    e = math.floor(math.log2(v))
    m = v / 2.0 ** e - 1.0
    q = round(m * (1 << man_bits))
    if q == 1 << man_bits:
        e, q = e + 1, 0
    if not -14 <= e <= 15:
        raise ValueError(f"{v} outside the small float range")
    if abs((1 + q / (1 << man_bits)) * 2.0 ** e - v) > 0:
        raise ValueError(f"{v} is not exact in a {man_bits}-bit mantissa")
    return (e + 15) << man_bits | q


def _rgb9e5(r, g, b):
    top = max(r, g, b)
    if top <= 0:
        return 0
    e = max(-16, math.floor(math.log2(top))) + 1 + 15
    scale = 2.0 ** (e - 15 - 9)
    if round(top / scale) == 512:
        e += 1
        scale *= 2
    q = [round(c / scale) for c in (r, g, b)]
    if any(abs(qq * scale - c) > 0 for qq, c in zip(q, (r, g, b))):
        raise ValueError("RGB9E5 value not exact")
    return q[0] | q[1] << 9 | q[2] << 18 | e << 27


def channel(fmt, value, c):
    """Raw integer for one stored channel `c` (r, g, b or a) of a shader value."""
    v = value["rgba".index(c)]
    if fmt.kind == "unorm":
        return _unorm(v, 8 * fmt.size)
    if fmt.kind == "srgb":
        return _unorm(srgb_encode(v), 8) if c != "a" else _unorm(v, 8)
    if fmt.kind == "snorm":
        return _snorm(v, 8 * fmt.size)
    if fmt.kind in ("uint", "sint"):
        return int(v) & ((1 << (8 * fmt.size)) - 1)
    raise ValueError(fmt.kind)


def store(fmt, value):
    """Bytes of one pixel for the shader output `value` (4 components)."""
    value = tuple(value) + (0, 0, 0, 1)[len(value):]
    if fmt.kind == "rg11b10f":
        return pack("<I", _small_float(value[0], 6) | _small_float(value[1], 6) << 11 | _small_float(value[2], 5) << 22)
    if fmt.kind == "rgb9e5":
        return pack("<I", _rgb9e5(*value[:3]))
    if fmt.fields is not None:
        word = 0
        for c, shift, width in fmt.fields:
            v = value["rgba".index(c)]
            q = int(v) & ((1 << width) - 1) if fmt.kind == "uint" else _unorm(v, width)
            word |= q << shift
        return word.to_bytes(fmt.bits // 8, "little")
    out = b""
    for c in fmt.order:
        if fmt.kind == "half":
            out += pack("<e", value["rgba".index(c)])
        elif fmt.kind == "float":
            out += pack("<f", value["rgba".index(c)])
        else:
            out += channel(fmt, value, c).to_bytes(fmt.size, "little")
    return out


def compare_spec(fmt, row, tol=0.0, care=False):
    """CHECK spec for a readback of `fmt`. Integer tolerances count steps of the stored value."""
    if 0 < tol < 1 and fmt.kind not in ("half", "float", "rg11b10f", "rgb9e5"):
        raise ValueError(f"tolerance {tol} on {fmt.name}, whose tolerance counts whole steps of the stored value")
    if fmt.kind == "rg11b10f":
        return wire.spec(wire.RG11B10F, 4, 4, row, tol, care=care)
    if fmt.kind == "rgb9e5":
        return wire.spec(wire.RGB9E5, 4, 4, row, tol, care=care)
    if fmt.fields is not None:
        fields = [(s, w) for _, s, w in sorted(fmt.fields, key=lambda f: "rgba".index(f[0]))]
        return wire.spec(wire.FIELDS, 0, fmt.bits // 8, row, tol, fields, care)
    kind = {"half": wire.HALF, "float": wire.FLOAT, "snorm": wire.SIGNED, "sint": wire.SIGNED}.get(fmt.kind, wire.UNSIGNED)
    return wire.spec(kind, fmt.size, fmt.pixel, row, tol, care=care)


def depth_value(raw, z):
    """Stored bytes of a depth value in a depth-only readback."""
    if raw == Depth16Unorm:
        return pack("<H", _unorm(z, 16))
    return pack("<f", z)

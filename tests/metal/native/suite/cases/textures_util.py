"""Helpers for the textures and sampling families (build.py loads only FAMILIES, so this is not a family).

Expected values are derived from the raw texel bits a case uploads, with Metal's conversion rules:
unorm k / (2^n - 1); snorm max(k / (2^(n-1) - 1), -1); sRGB colour channels decoded to linear, alpha linear;
components a format lacks read as 0 (r, g, b) and 1 (a); A8Unorm reads (0, 0, 0, a).

Normalized values are written to a BGRA8Unorm target (the iOS default). `pool()` keeps only raw values whose
exact rescale to 8 bits lies at least 0.25 of a step from a rounding boundary, so the stored byte does not depend
on the precision of the GPU's conversion (fp16 at worst: an error below 0.125 of an 8-bit step).

The compressed-block encoders build only blocks whose decoded texels are exact by the format's definition
(endpoint texels, void-extent constant colours, ETC/EAC base + modifier with integer arithmetic); each decoder
refuses anything else, so an expectation never depends on a decoder's interpolation precision.
"""
import math
from fractions import Fraction as Fr
from struct import pack

from cases.common import Quads, target_pass, Image, CLEAR  # noqa: F401
import formats
from formats import FORMATS
import wire
from wire import FRAGMENT

TARGET = "BGRA8Unorm"
STEPS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
DEFAULT = (0, 0, 0, 1)
FS_HEAD = "struct V { float4 pos [[position]]; };\n"


def pattern(i, j, salt=0):
    """A texel colour from STEPS (unorm8-exact); neighbouring texels and different salts differ."""
    return (STEPS[(i + 2 * j + salt) % 6], STEPS[(3 * i + j + 2 * salt + 1) % 6], STEPS[(i * j + salt + 2) % 6],
            STEPS[5 - (i + j + 3 * salt) % 4])


# Uniform colours per mip level (unorm8-exact).
LEVELS = [(0.8, 0.2, 0.4, 1.0), (0.2, 0.6, 1.0, 1.0), (1.0, 1.0, 0.0, 1.0), (0.0, 0.4, 0.8, 1.0),
          (0.6, 0.0, 0.2, 1.0), (0.4, 0.8, 0.6, 1.0), (1.0, 0.2, 0.8, 1.0)]


def image_bytes(w, h, f, fmt="RGBA8Unorm"):
    F = FORMATS[fmt]
    return b"".join(formats.store(F, f(x, y)) for y in range(h) for x in range(w))


def shared(c, fmt, w, h=1, **kw):
    """A host-written, shader-read texture as an iOS app makes it: Shared storage, ShaderRead usage."""
    kw.setdefault("usage", wire.READ)
    return c.texture(fmt, w, h, storage=wire.SHARED, **kw)


def uniform_mips(c, fmt, size, levels):
    """A size x size texture whose level l is filled with LEVELS[l]."""
    tex = shared(c, fmt, size, size, mips=levels)
    for lvl in range(levels):
        s = max(size >> lvl, 1)
        c.upload(tex, image_bytes(s, s, lambda x, y, lvl=lvl: LEVELS[lvl], fmt), s, s, level=lvl)
    return tex


def mip_value(lod, mip, levels):
    """Colour of a uniform-per-level texture (LEVELS) sampled at `lod` with mip filter `mip`."""
    if mip == wire.MIP_NONE:
        return LEVELS[0]
    lod = min(max(Fr(lod), 0), levels - 1)
    if mip == wire.MIP_NEAREST:
        if lod - math.floor(lod) == Fr(1, 2):
            raise ValueError("nearest mip filter at a .5 LOD is ambiguous")
        return LEVELS[round(lod)]
    i = math.floor(lod)
    f = lod - i
    if f == 0:
        return LEVELS[i]
    if f not in (Fr(1, 4), Fr(1, 2), Fr(3, 4)):
        raise ValueError(f"LOD fraction {f} is not exact")
    return tuple(float((1 - f) * Fr(a) + f * Fr(b)) for a, b in zip(LEVELS[i], LEVELS[i + 1]))


def swizzled(value, swz):
    """Apply an MTLTextureSwizzleChannels word (red's source in the low byte) to an rgba value."""
    out = []
    for i in range(4):
        sel = (swz >> (8 * i)) & 0xff
        out.append(0.0 if sel == wire.SW_ZERO else 1.0 if sel == wire.SW_ONE else value[sel - wire.SW_RED])
    return tuple(out)


# Full-target sampling -------------------------------------------------------------------------------------------

FS_SAMPLE_READ = FS_HEAD + """
fragment float4 @FN@(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    uint2 p = uint2(in.pos.xy);
    uint w = t.get_width();
    float4 v = p.x < w ? t.sample(s, (float2(p) + 0.5) / float2(float(w), float(t.get_height())))
                       : t.read(uint2(p.x - w, p.y));
    return v$MAP;
}
"""


def sample_read(c, tex, tw, th, target=TARGET, remap=False):
    """Draw a 2tw x th target: the left half samples `tex` (nearest, texel centres), the right half read()s it.
    remap: write v * 0.4 + 0.6 (snorm sources into a unorm target: 0 -> 0.6, -1 -> 0.2, both unorm8-exact)."""
    t = c.texture(target, 2 * tw, th)
    q = Quads(c, [target], fs=FS_SAMPLE_READ.replace("$MAP", " * 0.4 + 0.6" if remap else ""))
    h = q.rect(0, 0, 2 * tw, th, (0.0, 0.0, 0.0, 0.0))
    c.commit(target_pass(t, 2 * tw, th), q.bind(), wire.texture(FRAGMENT, 0, tex),
             wire.sampler(FRAGMENT, 0, c.sampler()), q.draw(h), wire.end())
    return t


def sample_read_image(tw, th, f):
    img = Image(2 * tw, th, None)
    for y in range(th):
        for x in range(2 * tw):
            img[x, y] = f(x % tw, y)
    return img


def depth_pass(c, tex, tw, th, rects):
    """Commands that clear Depth32Float `tex` (tw x th) to 1.0 and draw `rects` ((x0, y0, x1, y1) in its pixels,
    z) with depth writes (compare Always), and the depth values that leaves, depth[y][x]. The pipeline also has a
    BGRA8Unorm colour attachment (a scratch target): the native compiler refuses colourless pipelines today."""
    scratch = c.texture(TARGET, tw, th)
    q = Quads(c, [TARGET], depth=formats.DEPTH["Depth32Float"])
    sx, sy = c.w // tw, c.h // th
    if sx * tw != c.w or sy * th != c.h:
        raise ValueError("depth texture size must divide the case size")
    hs = [q.rect(x0 * sx, y0 * sy, x1 * sx, y1 * sy, (0.0, 0.0, 0.0, 1.0), z=z) for (x0, y0, x1, y1), z in rects]
    depth = [[1.0] * tw for _ in range(th)]
    for (x0, y0, x1, y1), z in rects:
        for y in range(y0, y1):
            for x in range(x0, x1):
                depth[y][x] = z
    from wire import Attachment
    cmds = [wire.render_pass([Attachment(scratch, clear=CLEAR)], tw, th,
                             depth=Attachment(tex, clear=(1.0, 0, 0, 0))), q.bind(),
            wire.dss(c.depth_stencil("Always", True)), [q.draw(h) for h in hs], wire.end()]
    return cmds, depth


def bits_rgba(v, integer=False):
    """The BGRA8Unorm colour a shader writes for one 32-bit value as its 4 bytes (least significant in red)."""
    b = (int(v) & 0xffffffff).to_bytes(4, "little") if integer else pack("<f", v)
    return tuple(k / 255 for k in b)


# Pixel formats ---------------------------------------------------------------------------------------------------

FLOATS = {"half": [0.0, 1.0, -2.5, 0.125, 1024.0, -0.0625],
          "float": [0.0, 1.0, -2.5, 0.1, 3.0e9, -1.0e-3],
          "rg11b10f": [0.0, 1.0, 0.5, 1.5, 2.0, 3.0, 0.25, 1.75]}
# RGB9E5 triples exact with one shared exponent (formats.store refuses any other)
RGB9E5 = [(1.0, 0.5, 0.25), (0.0, 0.0, 0.0), (3.0, 1.5, 0.0), (0.75, 0.5, 0.125), (2.0, 2.0, 2.0), (0.5, 0.0, 0.25)]


def widths(fmt):
    """{channel: bits} of the channels a format stores."""
    F = FORMATS[fmt]
    if F.fields is not None:
        return {ch: w for ch, _, w in F.fields}
    if F.kind == "rg11b10f":
        return dict(r=11, g=11, b=10)
    if F.kind == "rgb9e5":
        return dict(r=9, g=9, b=9)
    return {ch: 8 * F.size for ch in F.order}


def margin_ok(x, margin=0.25):
    return abs(x - math.floor(x) - 0.5) >= margin


def pool(fmt, ch, n=6):
    """Raw values for one channel of a texture of `fmt` (see the module doc for the margin rule)."""
    F = FORMATS[fmt]
    bits = widths(fmt)[ch]
    if F.kind in FLOATS:
        return FLOATS[F.kind]
    if F.kind == "uint":
        m = (1 << bits) - 1
        return sorted({0, 1, m, max(m - 1, 0), m >> 1, m // 3, 5 % (m + 1)})
    if F.kind == "sint":
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        return sorted({lo, lo + 1, -1, 0, 1, hi, hi // 3})
    if F.kind in ("unorm", "srgb"):
        m = (1 << bits) - 1
        cands = [k for k in range(m + 1) if margin_ok(k * 255 / m)]
    elif F.kind == "snorm":
        m = (1 << (bits - 1)) - 1
        cands = [k for k in range(-m - 1, m + 1) if margin_ok((max(k / m, -1.0) * 0.4 + 0.6) * 255)]
    else:
        raise ValueError(fmt)
    return sorted({cands[round(t * (len(cands) - 1) / (n - 1))] for t in range(n)})


def pack_raw(fmt, raw):
    """Bytes of one texel: raw channel integers (or values for float formats), keyed by channel."""
    F = FORMATS[fmt]
    if F.kind in ("half", "float", "rg11b10f", "rgb9e5"):
        return formats.store(F, tuple(raw.get(ch, d) for ch, d in zip("rgba", DEFAULT)))
    if F.fields is not None:
        word = 0
        for ch, shift, width in F.fields:
            word |= (raw[ch] & ((1 << width) - 1)) << shift
        return word.to_bytes(F.bits // 8, "little")
    return b"".join((raw[ch] & ((1 << 8 * F.size) - 1)).to_bytes(F.size, "little") for ch in F.order)


def value(fmt, raw):
    """What read()/sample() return for one texel of raw channel values."""
    F = FORMATS[fmt]
    out = list(DEFAULT)
    for ch, bits in widths(fmt).items():
        k, i = raw[ch], "rgba".index(ch)
        if F.kind in ("half", "float", "rg11b10f", "rgb9e5", "uint", "sint"):
            out[i] = k
        elif F.kind == "unorm":
            out[i] = k / ((1 << bits) - 1)
        elif F.kind == "srgb":
            out[i] = k / 255 if ch == "a" else formats.srgb_decode(k / 255)
        elif F.kind == "snorm":
            out[i] = max(k / ((1 << (bits - 1)) - 1), -1.0)
    return tuple(out)


# Host reference sampler ------------------------------------------------------------------------------------------

def wrap(i, n, mode):
    """Texel index for integer texel coordinate i under an address mode; None = border / zero."""
    if mode == "ClampToEdge":
        return min(max(i, 0), n - 1)
    if mode == "Repeat":
        return i % n
    if mode == "MirrorRepeat":
        j = i % (2 * n)
        return j if j < n else 2 * n - 1 - j
    if mode == "MirrorClampToEdge":
        return min(-i - 1 if i < 0 else i, n - 1)
    if mode in ("ClampToZero", "ClampToBorderColor"):
        return i if 0 <= i < n else None
    raise ValueError(mode)


def sample2d(texel, w, h, u, v, filt, modes=("ClampToEdge", "ClampToEdge"), border=(0.0, 0.0, 0.0, 0.0)):
    """Metal's sample of a single-level w x h texture at normalized (u, v) (Fractions); texel(x, y) -> rgba.
    Nearest refuses a coordinate on a texel boundary; linear refuses weights other than 0, 1/4, 1/2, 3/4, 1."""
    def fetch(x, y):
        xi, yi = wrap(x, w, modes[0]), wrap(y, h, modes[1])
        return border if xi is None or yi is None else texel(xi, yi)
    if filt == wire.NEAREST:
        su, sv = u * w, v * h
        if su == math.floor(su) or sv == math.floor(sv):
            raise ValueError("nearest sample on a texel boundary")
        return tuple(fetch(math.floor(su), math.floor(sv)))
    tu, tv = u * w - Fr(1, 2), v * h - Fr(1, 2)
    x0, y0 = math.floor(tu), math.floor(tv)
    a, b = tu - x0, tv - y0
    if a not in (0, Fr(1, 4), Fr(1, 2), Fr(3, 4)) or b not in (0, Fr(1, 4), Fr(1, 2), Fr(3, 4)):
        raise ValueError(f"inexact linear weights {a} {b}")
    out = [Fr(0)] * 4
    for dx, dy, wt in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)):
        if wt:
            out = [o + wt * Fr(ci) for o, ci in zip(out, fetch(x0 + dx, y0 + dy))]
    return tuple(float(o) for o in out)


# Cube maps -------------------------------------------------------------------------------------------------------

def cube_dir(face, u, v):
    """Direction that samples cube face `face` (0..5 = +X, -X, +Y, -Y, +Z, -Z) at face coordinates (u, v), with
    the major axis at 1. Inverts the cube face selection table shared by Metal, Vulkan and D3D:
    +X sc=-rz tc=-ry | -X sc=+rz tc=-ry | +Y sc=+rx tc=+rz | -Y sc=+rx tc=-rz | +Z sc=+rx tc=-ry | -Z sc=-rx tc=-ry,
    u = (sc/|ma| + 1)/2, v = (tc/|ma| + 1)/2, v = 0 being the face's first row in memory."""
    sc, tc = 2 * u - 1, 2 * v - 1
    return {0: (1, -tc, -sc), 1: (-1, -tc, sc), 2: (sc, 1, tc), 3: (sc, -1, -tc), 4: (sc, -tc, 1),
            5: (-sc, -tc, -1)}[face]


# Compressed blocks -----------------------------------------------------------------------------------------------

def _rep(v, bits):
    """Bit replication to 8 bits (BC1 endpoints)."""
    return ((v << (8 - bits)) | (v >> (2 * bits - 8))) & 0xff


def endpoint_pool(bits):
    """5/6-bit endpoint values whose bit-replicated byte equals round(v * 255 / max) with margin: the same byte
    whichever way a decoder expands them."""
    m = (1 << bits) - 1
    return [v for v in range(m + 1) if margin_ok(v * 255 / m) and _rep(v, bits) == round(v * 255 / m)]


def bc1_block(c0, c1, idx):
    """c0, c1 = (r5, g6, b5); idx: 16 2-bit indices, texel (x, y) at 4y + x. Returns (bytes, 16 rgba values).
    Only exact texels: the two endpoints (indices 0, 1) and, in 3-colour mode (c0 <= c1), transparent black (3)."""
    w0 = c0[0] << 11 | c0[1] << 5 | c0[2]
    w1 = c1[0] << 11 | c1[1] << 5 | c1[2]
    four = w0 > w1
    pal = {0: tuple(_rep(v, b) / 255 for v, b in zip(c0, (5, 6, 5))) + (1.0,),
           1: tuple(_rep(v, b) / 255 for v, b in zip(c1, (5, 6, 5))) + (1.0,)}
    if not four:
        pal[3] = (0.0, 0.0, 0.0, 0.0)
    if any(i not in pal for i in idx):
        raise ValueError("BC1 index without an exact texel")
    bits = sum(i << (2 * k) for k, i in enumerate(idx))
    return pack("<HHI", w0, w1, bits), [pal[i] for i in idx]


def bc_alpha_block(a0, a1, idx):
    """BC3 alpha / BC4 channel block. Exact texels: indices 0 (a0), 1 (a1) and, when a0 <= a1, 6 (0) and 7 (255)."""
    pal = {0: a0 / 255, 1: a1 / 255}
    if a0 <= a1:
        pal.update({6: 0.0, 7: 1.0})
    if any(i not in pal for i in idx):
        raise ValueError("BC alpha index without an exact texel")
    bits = sum(i << (3 * k) for k, i in enumerate(idx))
    return pack("<BB", a0, a1) + bits.to_bytes(6, "little"), [pal[i] for i in idx]


def bc7_mode6(e0, e1, idx):
    """BC7 mode 6 (one subset, RGBA 7-bit endpoints + one p-bit each, 4-bit indices). e0/e1: 8-bit endpoints;
    every channel of e0 shares its low bit (P0), likewise e1 (P1). Exact texels: indices 0 (e0) and 15 (e1);
    texel 0 is the anchor (3 stored bits), so it must use index 0."""
    p0, p1 = e0[0] & 1, e1[0] & 1
    if any(v & 1 != p0 for v in e0) or any(v & 1 != p1 for v in e1) or idx[0] != 0:
        raise ValueError("BC7 mode 6: p-bit or anchor mismatch")
    if any(i not in (0, 15) for i in idx):
        raise ValueError("BC7 index without an exact texel")
    bits, pos = 1 << 6, 7
    for ch in range(4):
        for e in (e0, e1):
            bits |= (e[ch] >> 1) << pos
            pos += 7
    bits |= p0 << 63 | p1 << 64
    pos = 68
    for i in idx[1:]:
        bits |= i << pos
        pos += 4
    assert pos == 128
    return bits.to_bytes(16, "little"), [tuple(v / 255 for v in (e0 if i == 0 else e1)) for i in idx]


ETC_MOD = [(2, 8), (5, 17), (9, 29), (13, 42), (18, 60), (24, 80), (33, 106), (47, 183)]


def etc2_rgb_block(diff, col1, col2, t1, t2, flip, idx):
    """ETC1-compatible ETC2 RGB8 block. Individual mode (diff False): col1, col2 4-bit colours (x17).
    Differential mode: col1 a 5-bit base, col2 a delta in [-4, 3] (base + delta must stay in 0..31, otherwise
    ETC2 reads the block as T/H/planar). Subblocks: flip 0 = left/right 2x4 halves, flip 1 = top/bottom 4x2.
    idx[(x, y)] in 0..3 = msb:lsb, modifiers +a, +b, -a, -b of codeword table t; texel = clamp(base + modifier)."""
    if diff:
        second = tuple(b + d for b, d in zip(col1, col2))
        if not all(0 <= v <= 31 for v in second) or not all(-4 <= d <= 3 for d in col2):
            raise ValueError("ETC2 differential overflow")
        hi = (col1[0] << 27 | (col2[0] & 7) << 24 | col1[1] << 19 | (col2[1] & 7) << 16 | col1[2] << 11
              | (col2[2] & 7) << 8)
        bases = [tuple((v << 3) | (v >> 2) for v in col1), tuple((v << 3) | (v >> 2) for v in second)]
    else:
        hi = (col1[0] << 28 | col2[0] << 24 | col1[1] << 20 | col2[1] << 16 | col1[2] << 12 | col2[2] << 8)
        bases = [tuple(17 * v for v in col1), tuple(17 * v for v in col2)]
    hi |= t1 << 5 | t2 << 2 | int(diff) << 1 | flip
    lo = 0
    texels = {}
    for x in range(4):
        for y in range(4):
            p = x * 4 + y
            i = idx[x, y]
            lo |= (i >> 1) << (p + 16) | (i & 1) << p
            sub = (y if flip else x) >= 2
            a, b = ETC_MOD[t2 if sub else t1]
            mod = (a, b, -a, -b)[i]
            texels[x, y] = tuple(min(max(v + mod, 0), 255) / 255 for v in bases[sub]) + (1.0,)
    return pack(">II", hi, lo), texels


# ETC2 RGB8, all five modes, as the Khronos Data Format Specification defines them (section "ETC2", RGB ETC2; the
# same text as OpenGL ES 3.0 annex C.1). The 64-bit block is big-endian; bits are numbered 63 (first byte's msb) to 0.
# Bit 33 clear: individual mode. Bit 33 set: R (bits 63..59) + dR (58..56, 3-bit two's complement) outside 0..31 makes
# the block T mode; else G (55..51) + dG (50..48) outside 0..31 makes it H mode; else B (47..43) + dB (42..40) outside
# 0..31 makes it planar; else it is differential. Pixel (x, y) has index k = 4x + y: its index msb is bit 16 + k, its
# lsb bit k. Colours of n bits widen to 8 by bit replication. The decoders and encoders here are integer-exact.
ETC2_DIST = (3, 6, 11, 16, 23, 32, 41, 64)   # T and H mode distance table


def _etc2_ext(v, n):
    """An n-bit colour component (4 <= n <= 8) widened to 8 bits by replicating its top bits."""
    return v << (8 - n) | v >> (2 * n - 8)


def etc2_rgb8_decode(block):
    """One 8-byte ETC2 RGB8 block -> (mode, {(x, y): (r, g, b)}) with 8-bit components; mode is "individual",
    "differential", "T", "H" or "planar"."""
    if len(block) != 8:
        raise ValueError("ETC2 RGB8 blocks are 8 bytes")
    w = int.from_bytes(block, "big")

    def f(hi, lo=None):
        lo = hi if lo is None else lo
        return w >> lo & ((1 << (hi - lo + 1)) - 1)

    def s3(v):
        return v - 8 if v & 4 else v

    def clamp(c):
        return tuple(min(max(v, 0), 255) for v in c)

    def plus(c, d):
        return clamp(v + d for v in c)

    def index(x, y):
        k = 4 * x + y
        return f(16 + k) << 1 | f(k)

    def ext4(c):
        return tuple(_etc2_ext(v, 4) for v in c)

    pixels = [(x, y) for y in range(4) for x in range(4)]
    r, g, b = f(63, 59), f(55, 51), f(47, 43)
    dr, dg, db = s3(f(58, 56)), s3(f(50, 48)), s3(f(42, 40))
    if f(33) and not 0 <= r + dr <= 31:
        # T: base colour 1 = R1 (bits 60..59, 57..56), G1 (55..52), B1 (51..48); base colour 2 = R2 (47..44),
        # G2 (43..40), B2 (39..36); distance index = da (35..34), db (32). Paint colours: base 1, base 2 + d, base 2,
        # base 2 - d; the pixel index picks one.
        c1 = ext4((f(60, 59) << 2 | f(57, 56), f(55, 52), f(51, 48)))
        c2 = ext4((f(47, 44), f(43, 40), f(39, 36)))
        d = ETC2_DIST[f(35, 34) << 1 | f(32)]
        paint = [c1, plus(c2, d), c2, plus(c2, -d)]
        return "T", {p: paint[index(*p)] for p in pixels}
    if f(33) and not 0 <= g + dg <= 31:
        # H: base colour 1 = R1 (62..59), G1 (58..56, 52), B1 (51, 49..47); base colour 2 = R2 (46..43), G2 (42..39),
        # B2 (38..35); distance index = da (34), db (32) and 1 when base 1 >= base 2 as 12-bit RGB444 numbers.
        # Paint colours: base 1 + d, base 1 - d, base 2 + d, base 2 - d.
        c1 = (f(62, 59), f(58, 56) << 1 | f(52), f(51) << 3 | f(49, 47))
        c2 = (f(46, 43), f(42, 39), f(38, 35))
        order = int((c1[0] << 8 | c1[1] << 4 | c1[2]) >= (c2[0] << 8 | c2[1] << 4 | c2[2]))
        d = ETC2_DIST[f(34) << 2 | f(32) << 1 | order]
        c1, c2 = ext4(c1), ext4(c2)
        paint = [plus(c1, d), plus(c1, -d), plus(c2, d), plus(c2, -d)]
        return "H", {p: paint[index(*p)] for p in pixels}
    if f(33) and not 0 <= b + db <= 31:
        # Planar: origin O = RO (62..57), GO (56, 54..49), BO (48, 44..43, 41..39); horizontal H = RH (38..34, 32),
        # GH (31..25), BH (24..19); vertical V = RV (18..13), GV (12..6), BV (5..0); R and B 6 bits, G 7 bits.
        # Texel (x, y) = clamp((x (H - O) + y (V - O) + 4 O + 2) >> 2) per component.
        bits = (6, 7, 6)
        o = (f(62, 57), f(56) << 6 | f(54, 49), f(48) << 5 | f(44, 43) << 3 | f(41, 39))
        h = (f(38, 34) << 1 | f(32), f(31, 25), f(24, 19))
        v = (f(18, 13), f(12, 6), f(5, 0))
        o, h, v = ([_etc2_ext(c, n) for c, n in zip(col, bits)] for col in (o, h, v))
        return "planar", {(x, y): clamp((x * (hc - oc) + y * (vc - oc) + 4 * oc + 2) >> 2
                                        for oc, hc, vc in zip(o, h, v)) for x, y in pixels}
    if f(33):
        # Differential: base colour 1 = R, G, B (5 bits), base colour 2 = base 1 + (dR, dG, dB).
        mode = "differential"
        bases = [tuple(_etc2_ext(v, 5) for v in (r, g, b)), tuple(_etc2_ext(v, 5) for v in (r + dr, g + dg, b + db))]
    else:
        # Individual: base colour 1 = R1 (63..60), G1 (55..52), B1 (47..44); base colour 2 = R2 (59..56),
        # G2 (51..48), B2 (43..40).
        mode = "individual"
        bases = [ext4((f(63, 60), f(55, 52), f(47, 44))), ext4((f(59, 56), f(51, 48), f(43, 40)))]
    # Both: table codewords (39..37 for subblock 1, 36..34 for subblock 2), flip (32): clear = two 2x4 halves
    # side by side, set = two 4x2 halves one above the other. Pixel index 0..3 = modifier +a, +b, -a, -b of the
    # codeword's row (ETC_MOD); texel = clamp(base + modifier).
    tables = (f(39, 37), f(36, 34))
    texels = {}
    for x, y in pixels:
        sub = int((y if f(32) else x) >= 2)
        a, b_ = ETC_MOD[tables[sub]]
        texels[x, y] = plus(bases[sub], (a, b_, -a, -b_)[index(x, y)])
    return mode, texels


def etc2_indices(idx):
    """The low 32 bits of an ETC2 block from pixel indices idx[(x, y)] in 0..3."""
    lo = 0
    for (x, y), i in idx.items():
        if not 0 <= i <= 3:
            raise ValueError("ETC2 pixel index")
        lo |= (i >> 1) << (4 * x + y + 16) | (i & 1) << (4 * x + y)
    return lo


def _etc2_overflow(x, y):
    """The free bits of a mode that must make a 5-bit value plus a 3-bit two's complement delta leave 0..31, when the
    mode keeps the value's low two bits (x) and the delta's low two bits (y): (the value's top three bits, the delta's
    sign). 28 + x + y > 31 when x + y >= 4, else x + (y - 4) < 0."""
    return (7, 0) if x + y >= 4 else (0, 1)


def etc2_t_block(c1, c2, dist, idx):
    """T mode block: c1, c2 4-bit colours, distance index 0..7, idx[(x, y)] = paint colour 0..3."""
    if not (all(0 <= v <= 15 for v in c1 + c2) and 0 <= dist <= 7):
        raise ValueError("ETC2 T mode fields")
    top, sign = _etc2_overflow(c1[0] >> 2, c1[0] & 3)
    w = (top << 61 | (c1[0] >> 2) << 59 | sign << 58 | (c1[0] & 3) << 56 | c1[1] << 52 | c1[2] << 48
         | c2[0] << 44 | c2[1] << 40 | c2[2] << 36 | (dist >> 1) << 34 | 1 << 33 | (dist & 1) << 32)
    return (w | etc2_indices(idx)).to_bytes(8, "big")


def etc2_h_block(c1, c2, dist, idx):
    """H mode block: c1, c2 4-bit colours, distance index 0..7, idx[(x, y)] = paint colour 0..3. The index's low bit
    is not stored: it is 1 when c1 >= c2 (as RGB444 numbers), so it must agree with the colours."""
    if not (all(0 <= v <= 15 for v in c1 + c2) and 0 <= dist <= 7):
        raise ValueError("ETC2 H mode fields")
    if dist & 1 != int((c1[0] << 8 | c1[1] << 4 | c1[2]) >= (c2[0] << 8 | c2[1] << 4 | c2[2])):
        raise ValueError("ETC2 H mode: the distance index's low bit is the order of the two colours")
    g1a, g1b, b1a, b1b = c1[1] >> 1, c1[1] & 1, c1[2] >> 3, c1[2] & 7
    top, sign = _etc2_overflow(g1b << 1 | b1a, b1b >> 1)
    # bit 63 is the sign of dR (= G1a's top bit), so R + dR stays in 0..31: the block is not T mode
    w = ((g1a >> 2) << 63 | c1[0] << 59 | g1a << 56 | top << 53 | g1b << 52 | b1a << 51 | sign << 50 | b1b << 47
         | c2[0] << 43 | c2[1] << 39 | c2[2] << 35 | (dist >> 2) << 34 | 1 << 33 | (dist >> 1 & 1) << 32)
    return (w | etc2_indices(idx)).to_bytes(8, "big")


def etc2_planar_block(o, h, v):
    """Planar mode block: origin, horizontal and vertical colours, each (6-bit R, 7-bit G, 6-bit B)."""
    if not all(0 <= c[0] <= 63 and 0 <= c[1] <= 127 and 0 <= c[2] <= 63 for c in (o, h, v)):
        raise ValueError("ETC2 planar fields")
    (ro, go, bo), (rh, gh, bh), (rv, gv, bv) = o, h, v
    top, sign = _etc2_overflow(bo >> 3 & 3, (bo & 7) >> 1)
    # bits 63 and 55 are the signs of dR and dG, so R + dR and G + dG stay in 0..31: not T or H mode
    w = ((ro >> 1 & 1) << 63 | ro << 57 | (go >> 6) << 56 | (go >> 1 & 1) << 55 | (go & 63) << 49 | (bo >> 5) << 48
         | top << 45 | (bo >> 3 & 3) << 43 | sign << 42 | (bo & 7) << 39 | (rh >> 1) << 34 | 1 << 33 | (rh & 1) << 32
         | gh << 25 | bh << 19 | rv << 13 | gv << 6 | bv)
    return w.to_bytes(8, "big")


EAC_TABLE0 = [-3, -6, -9, -15, 2, 5, 8, 14]


def eac_r11_value(base, mult, i):
    return min(max(base * 8 + 4 + EAC_TABLE0[i] * mult * 8, 0), 2047)


def eac_r11_ok(v):
    """An 11-bit value whose byte is the same for v/2047 and for the 16-bit expansion, with margin."""
    v16 = (v << 5) | (v >> 6)
    return margin_ok(v * 255 / 2047) and round(v * 255 / 2047) == round(v16 * 255 / 65535)


def eac_r11_block(base, mult, idx):
    """EAC R11 unorm block with modifier table 0 and a non-zero multiplier:
    texel = clamp(base * 8 + 4 + modifier * multiplier * 8, 0, 2047) / 2047. Pixel order as ETC (column-major),
    pixel a in bits 47..45."""
    if not 1 <= mult <= 15:
        raise ValueError("EAC multiplier")
    word = base << 56 | mult << 52 | 0 << 48
    texels = {}
    for x in range(4):
        for y in range(4):
            p = x * 4 + y
            word |= idx[x, y] << (45 - 3 * p)
            v = eac_r11_value(base, mult, idx[x, y])
            if not eac_r11_ok(v):
                raise ValueError(f"EAC value {v} too close to a rounding boundary")
            texels[x, y] = (v / 2047, 0.0, 0.0, 1.0)
    return pack(">Q", word), texels


def astc_void_extent(rgba8):
    """ASTC LDR void-extent block (constant colour, no extent): bits 0..8 = 0x1fc, bit 9 = 0 (LDR), bits 10..11 = 1,
    bits 12..63 all ones, then R, G, B, A as UNORM16. Channel k * 257 reads as k / 255 exactly, also when a decoder
    keeps only the top byte."""
    hi = 0
    for i, k in enumerate(rgba8):
        hi |= (k * 257) << (16 * i)
    return pack("<QQ", 0xFFFFFFFFFFFFFDFC, hi), tuple(k / 255 for k in rgba8)

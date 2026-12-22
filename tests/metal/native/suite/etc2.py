"""ETC2 and EAC blocks: an encoder for each block mode and a decoder, written from the Khronos Data Format
Specification (its "ETC2 Compressed Texture Image Formats" chapter, ETC1 and EAC included), for the suite's
ETC2/EAC cases (cases/textures_etc2.py) and the x86etc2 app's expected values.

A block is 64 bits read most significant byte first; bit 63 is the top bit of its first byte. Texels are numbered
down each column: texel (x, y) of a block is index k = 4x + y. ETC2 RGB blocks decode to 8-bit codes; EAC blocks to
8-bit alpha (EAC_RGBA8) or to 11-bit values (R11/RG11: 0..2047 unsigned, -1023..1023 signed).

- Individual mode (ETC2 RGB8 only; bit 33, "diff", clear): two 4-bit base colours.
- Differential mode (diff set, or ETC2 RGB8A1): a 5-bit base and a signed 3-bit delta per channel. A red, green or
  blue sum outside 0..31 selects the T, H or planar mode instead (tested in that order).
- T and H modes: two 4-bit colours and a distance; each texel's 2-bit index picks one of four paint colours.
- Planar mode: three 6/7/6-bit colours O, H, V; texel = clamp((x (H - O) + y (V - O) + 4 O + 2) >> 2).
- ETC2 RGB8A1: bit 33 is the opaque flag and the individual mode does not exist. With the flag clear, index 2 is
  transparent black (all four channels 0) in the differential, T and H modes, and the differential mode's
  modifiers are 0, b, 0, -b; a planar block stays opaque.
- EAC: an 8-bit base, a 4-bit multiplier m, a 4-bit table index and sixteen 3-bit indices. Alpha (EAC_RGBA8) is
  clamp(base + modifier * m, 0, 255). An unsigned 11-bit value is clamp(8 base + 4 + 8 modifier m, 0, 2047) and a
  signed one clamp(8 base + 8 modifier m, -1023, 1023), the base then a signed byte with -128 read as -127; with
  m = 0 both take the modifier itself in place of 8 modifier m.

Python only: no toolchain and no Apple code.
"""

# MTLPixelFormat raw values of the ETC2 and EAC formats
EAC_R11_UNORM, EAC_R11_SNORM, EAC_RG11_UNORM, EAC_RG11_SNORM = 170, 172, 174, 176
EAC_RGBA8, EAC_RGBA8_SRGB = 178, 179
ETC2_RGB8, ETC2_RGB8_SRGB, ETC2_RGB8A1, ETC2_RGB8A1_SRGB = 180, 181, 182, 183

NAMES = {EAC_R11_UNORM: "EAC_R11Unorm", EAC_R11_SNORM: "EAC_R11Snorm", EAC_RG11_UNORM: "EAC_RG11Unorm",
         EAC_RG11_SNORM: "EAC_RG11Snorm", EAC_RGBA8: "EAC_RGBA8", EAC_RGBA8_SRGB: "EAC_RGBA8_sRGB",
         ETC2_RGB8: "ETC2_RGB8", ETC2_RGB8_SRGB: "ETC2_RGB8_sRGB", ETC2_RGB8A1: "ETC2_RGB8A1",
         ETC2_RGB8A1_SRGB: "ETC2_RGB8A1_sRGB"}
SRGB = {EAC_RGBA8_SRGB: EAC_RGBA8, ETC2_RGB8_SRGB: ETC2_RGB8, ETC2_RGB8A1_SRGB: ETC2_RGB8A1}
ELEVEN_BIT = (EAC_R11_UNORM, EAC_R11_SNORM, EAC_RG11_UNORM, EAC_RG11_SNORM)

# The individual and differential modes' modifier pairs (a, b): index 0 is +a, 1 is +b, 2 is -a and 3 is -b
MODIFIERS = [(2, 8), (5, 17), (9, 29), (13, 42), (18, 60), (24, 80), (33, 106), (47, 183)]
# The T and H modes' distances
DISTANCES = [3, 6, 11, 16, 23, 32, 41, 64]
EAC_MODIFIERS = [
    [-3, -6, -9, -15, 2, 5, 8, 14], [-3, -7, -10, -13, 2, 6, 9, 12], [-2, -5, -8, -13, 1, 4, 7, 12],
    [-2, -4, -6, -13, 1, 3, 5, 12], [-3, -6, -8, -12, 2, 5, 7, 11], [-3, -7, -9, -11, 2, 6, 8, 10],
    [-4, -7, -8, -11, 3, 6, 7, 10], [-3, -5, -8, -11, 2, 4, 7, 10], [-2, -6, -8, -10, 1, 5, 7, 9],
    [-2, -5, -8, -10, 1, 4, 7, 9], [-2, -4, -8, -10, 1, 3, 7, 9], [-2, -5, -7, -10, 1, 4, 6, 9],
    [-3, -4, -7, -10, 2, 3, 6, 9], [-1, -2, -3, -10, 0, 1, 2, 9], [-4, -6, -8, -9, 3, 5, 7, 8],
    [-3, -5, -7, -9, 2, 4, 6, 8],
]


def unsrgb(fmt):
    """The unorm form of an sRGB format (itself otherwise)."""
    return SRGB.get(fmt, fmt)


def block_bytes(fmt):
    return 16 if unsrgb(fmt) in (EAC_RGBA8, EAC_RG11_UNORM, EAC_RG11_SNORM) else 8


def channels(fmt):
    """The channels a texel decodes to: 4 codes (r, g, b, a), or 1 or 2 eleven-bit values."""
    return {EAC_R11_UNORM: 1, EAC_R11_SNORM: 1, EAC_RG11_UNORM: 2, EAC_RG11_SNORM: 2}.get(fmt, 4)


def _bits(v, hi, lo):
    return (v >> lo) & ((1 << (hi - lo + 1)) - 1)


def _word(block):
    if len(block) != 8:
        raise ValueError("an ETC2 or EAC block is 8 bytes")
    return int.from_bytes(block, "big")


def _x4(v):
    return (v << 4) | v


def _x5(v):
    return (v << 3) | (v >> 2)


def _x6(v):
    return (v << 2) | (v >> 4)


def _x7(v):
    return (v << 1) | (v >> 6)


def _clamp(v, lo=0, hi=255):
    return min(max(v, lo), hi)


def _signed3(v):
    return v - 8 if v & 4 else v


def _index(w, k):
    """Texel k's 2-bit index: its high bit at bit 16 + k, its low bit at bit k."""
    return (_bits(w, 16 + k, 16 + k) << 1) | _bits(w, k, k)


def rgb_mode(block, punch=False):
    """The mode an ETC2 RGB (or, with punch, RGB8A1) block decodes in: individual, differential, T, H or planar."""
    w = _word(block)
    if not punch and not _bits(w, 33, 33):
        return "individual"
    for name, hi in (("T", 63), ("H", 55), ("planar", 47)):
        if not 0 <= _bits(w, hi, hi - 4) + _signed3(_bits(w, hi - 5, hi - 7)) <= 31:
            return name
    return "differential"


def decode_rgb(block, punch=False):
    """16 texels (r, g, b, a) of 8-bit codes, texel k = 4x + y. punch: ETC2 RGB8A1 (bit 33 is the opaque flag)."""
    w = _word(block)
    mode = rgb_mode(block, punch)
    opaque = not punch or bool(_bits(w, 33, 33))
    out = []
    if mode in ("individual", "differential"):
        if mode == "individual":
            b1 = [_x4(_bits(w, 63, 60)), _x4(_bits(w, 55, 52)), _x4(_bits(w, 47, 44))]
            b2 = [_x4(_bits(w, 59, 56)), _x4(_bits(w, 51, 48)), _x4(_bits(w, 43, 40))]
        else:
            base = [_bits(w, 63, 59), _bits(w, 55, 51), _bits(w, 47, 43)]
            delta = [_signed3(_bits(w, 58, 56)), _signed3(_bits(w, 50, 48)), _signed3(_bits(w, 42, 40))]
            b1 = [_x5(c) for c in base]
            b2 = [_x5(c + d) for c, d in zip(base, delta)]
        tables = (_bits(w, 39, 37), _bits(w, 36, 34))
        flip = _bits(w, 32, 32)
        for k in range(16):
            x, y = k // 4, k % 4
            second = (y >= 2) if flip else (x >= 2)
            base_c, t = (b2, tables[1]) if second else (b1, tables[0])
            a, b = MODIFIERS[t]
            i = _index(w, k)
            if not opaque:
                if i == 2:
                    out.append((0, 0, 0, 0))
                    continue
                mod = (0, b, 0, -b)[i]
            else:
                mod = (a, b, -a, -b)[i]
            out.append(tuple(_clamp(c + mod) for c in base_c) + (255,))
        return out
    if mode == "planar":
        ro, go = _bits(w, 62, 57), (_bits(w, 56, 56) << 6) | _bits(w, 54, 49)
        bo = (_bits(w, 48, 48) << 5) | (_bits(w, 44, 43) << 3) | _bits(w, 41, 39)
        rh, gh, bh = (_bits(w, 38, 34) << 1) | _bits(w, 32, 32), _bits(w, 31, 25), _bits(w, 24, 19)
        rv, gv, bv = _bits(w, 18, 13), _bits(w, 12, 6), _bits(w, 5, 0)
        o = (_x6(ro), _x7(go), _x6(bo))
        h = (_x6(rh), _x7(gh), _x6(bh))
        v = (_x6(rv), _x7(gv), _x6(bv))
        for k in range(16):
            x, y = k // 4, k % 4
            out.append(tuple(_clamp((x * (h[c] - o[c]) + y * (v[c] - o[c]) + 4 * o[c] + 2) >> 2) for c in range(3))
                       + (255,))
        return out
    if mode == "T":
        c1 = [_x4((_bits(w, 60, 59) << 2) | _bits(w, 57, 56)), _x4(_bits(w, 55, 52)), _x4(_bits(w, 51, 48))]
        c2 = [_x4(_bits(w, 47, 44)), _x4(_bits(w, 43, 40)), _x4(_bits(w, 39, 36))]
        d = DISTANCES[(_bits(w, 35, 34) << 1) | _bits(w, 32, 32)]
        paint = [c1, [_clamp(c + d) for c in c2], c2, [_clamp(c - d) for c in c2]]
    else:  # H
        c1 = [_x4(_bits(w, 62, 59)), _x4((_bits(w, 58, 56) << 1) | _bits(w, 52, 52)),
              _x4((_bits(w, 51, 51) << 3) | _bits(w, 49, 47))]
        c2 = [_x4(_bits(w, 46, 43)), _x4(_bits(w, 42, 39)), _x4(_bits(w, 38, 35))]
        order = int((c1[0] << 16 | c1[1] << 8 | c1[2]) >= (c2[0] << 16 | c2[1] << 8 | c2[2]))
        d = DISTANCES[(_bits(w, 34, 34) << 2) | (_bits(w, 32, 32) << 1) | order]
        paint = [[_clamp(c + d) for c in c1], [_clamp(c - d) for c in c1], [_clamp(c + d) for c in c2],
                 [_clamp(c - d) for c in c2]]
    for k in range(16):
        i = _index(w, k)
        out.append((0, 0, 0, 0) if not opaque and i == 2 else tuple(paint[i]) + (255,))
    return out


def eac_fields(block):
    """(base, multiplier, table, [16 indices]) of an EAC block."""
    w = _word(block)
    return (_bits(w, 63, 56), _bits(w, 55, 52), _bits(w, 51, 48),
            [_bits(w, 47 - 3 * k, 45 - 3 * k) for k in range(16)])


def decode_eac_alpha(block):
    base, m, t, idx = eac_fields(block)
    return [_clamp(base + EAC_MODIFIERS[t][i] * m) for i in idx]


def decode_eac11(block, signed):
    base, m, t, idx = eac_fields(block)
    if signed:
        base = base - 256 if base >= 128 else base
        base = max(base, -127)
    out = []
    for i in idx:
        mod = EAC_MODIFIERS[t][i]
        step = mod * m * 8 if m else mod
        out.append(_clamp(base * 8 + step, -1023, 1023) if signed else _clamp(base * 8 + 4 + step, 0, 2047))
    return out


def decode_block(fmt, block):
    """16 texels (texel k = 4x + y) of one block of `fmt`: 4 codes each, or 1 or 2 eleven-bit values."""
    f = unsrgb(fmt)
    if f == ETC2_RGB8:
        return decode_rgb(block)
    if f == ETC2_RGB8A1:
        return decode_rgb(block, punch=True)
    if f == EAC_RGBA8:
        alpha = decode_eac_alpha(block[:8])
        return [c[:3] + (a,) for c, a in zip(decode_rgb(block[8:]), alpha)]
    if f in (EAC_R11_UNORM, EAC_R11_SNORM):
        return [(v,) for v in decode_eac11(block, f == EAC_R11_SNORM)]
    if f in (EAC_RG11_UNORM, EAC_RG11_SNORM):
        s = f == EAC_RG11_SNORM
        return list(zip(decode_eac11(block[:8], s), decode_eac11(block[8:], s)))
    raise ValueError(f"not an ETC2 or EAC format: {fmt}")


def blocks_across(n):
    return max((n + 3) // 4, 1)


def decode(fmt, data, w, h):
    """The texels of a w x h level of `fmt` whose blocks are `data` (rows of blocks, no padding): a row-major list."""
    bb, bw = block_bytes(fmt), blocks_across(w)
    if len(data) != bb * bw * blocks_across(h):
        raise ValueError(f"{len(data)} bytes for a {w}x{h} level of {NAMES.get(fmt, fmt)}")
    out = [None] * (w * h)
    for by in range(blocks_across(h)):
        for bx in range(bw):
            texels = decode_block(fmt, data[(by * bw + bx) * bb:(by * bw + bx + 1) * bb])
            for k, t in enumerate(texels):
                x, y = 4 * bx + k // 4, 4 * by + k % 4
                if x < w and y < h:
                    out[y * w + x] = t
    return out


# Encoders: each builds the block its arguments name and checks that it decodes in that mode. idx: 16 2-bit (RGB) or
# 3-bit (EAC) indices, texel k = 4x + y.

def _pack(fields):
    """A block from (value, hi, lo) fields; unnamed bits are 0."""
    w = 0
    for v, hi, lo in fields:
        if v < 0 or v >= 1 << (hi - lo + 1):
            raise ValueError(f"field {v} does not fit bits {hi}..{lo}")
        w |= v << lo
    return w.to_bytes(8, "big")


def _index_fields(idx):
    if len(idx) != 16 or any(not 0 <= i < 4 for i in idx):
        raise ValueError("16 indices 0..3")
    return [((i >> 1) & 1, 16 + k, 16 + k) for k, i in enumerate(idx)] + [(i & 1, k, k) for k, i in enumerate(idx)]


def _expect(block, mode, punch=False):
    got = rgb_mode(block, punch)
    if got != mode:
        raise ValueError(f"block decodes as {got}, not {mode}")
    return block


def individual(c1, c2, t1, t2, flip, idx):
    """c1, c2: 4-bit (r, g, b) base colours of the two subblocks."""
    return _expect(_pack([(c1[0], 63, 60), (c2[0], 59, 56), (c1[1], 55, 52), (c2[1], 51, 48), (c1[2], 47, 44),
                          (c2[2], 43, 40), (t1, 39, 37), (t2, 36, 34), (0, 33, 33), (flip, 32, 32)]
                         + _index_fields(idx)), "individual")


def differential(base, delta, t1, t2, flip, idx, flag=1, punch=False):
    """base: 5-bit (r, g, b); delta: -4..3 each, base + delta in 0..31. flag: bit 33 (diff, or RGB8A1's opaque)."""
    return _expect(_pack([(base[0], 63, 59), (delta[0] & 7, 58, 56), (base[1], 55, 51), (delta[1] & 7, 50, 48),
                          (base[2], 47, 43), (delta[2] & 7, 42, 40), (t1, 39, 37), (t2, 36, 34), (flag, 33, 33),
                          (flip, 32, 32)] + _index_fields(idx)), "differential", punch)


def _with_free_bits(fields, free, mode, punch):
    """The block of `fields` whose `free` bits (positions the mode leaves unused) make it decode in `mode`: the
    red, green or blue sum the mode is selected by must overflow, and the ones tested before it must not."""
    for v in range(1 << len(free)):
        block = _pack(fields + [((v >> j) & 1, b, b) for j, b in enumerate(free)])
        if rgb_mode(block, punch) == mode:
            return block
    raise ValueError(f"no free bits select the {mode} mode")


def t_mode(c1, c2, dist, idx, flag=1, punch=False):
    """c1, c2: 4-bit (r, g, b); dist: distance index 0..7. Paint colours c1, c2 + d, c2, c2 - d."""
    return _with_free_bits([(c1[0] >> 2, 60, 59), (c1[0] & 3, 57, 56), (c1[1], 55, 52), (c1[2], 51, 48),
                            (c2[0], 47, 44), (c2[1], 43, 40), (c2[2], 39, 36), (dist >> 1, 35, 34), (flag, 33, 33),
                            (dist & 1, 32, 32)] + _index_fields(idx), [63, 62, 61, 58], "T", punch)


def h_mode(c1, c2, dist_hi, idx, flag=1, punch=False):
    """c1, c2: 4-bit (r, g, b); dist_hi: the distance index's top two bits (0..3); its low bit is whether c1 >= c2.
    Paint colours c1 + d, c1 - d, c2 + d, c2 - d."""
    return _with_free_bits([(c1[0], 62, 59), (c1[1] >> 1, 58, 56), (c1[1] & 1, 52, 52), (c1[2] >> 3, 51, 51),
                            (c1[2] & 7, 49, 47), (c2[0], 46, 43), (c2[1], 42, 39), (c2[2], 38, 35),
                            (dist_hi >> 1, 34, 34), (flag, 33, 33), (dist_hi & 1, 32, 32)] + _index_fields(idx),
                           [63, 55, 54, 53, 50], "H", punch)


def planar(o, h, v, flag=1, punch=False):
    """o, h, v: (6-bit r, 7-bit g, 6-bit b) colours at the origin, the right edge and the bottom edge."""
    return _with_free_bits([(o[0], 62, 57), (o[1] >> 6, 56, 56), (o[1] & 63, 54, 49), (o[2] >> 5, 48, 48),
                            ((o[2] >> 3) & 3, 44, 43), (o[2] & 7, 41, 39), (h[0] >> 1, 38, 34), (flag, 33, 33),
                            (h[0] & 1, 32, 32), (h[1], 31, 25), (h[2], 24, 19), (v[0], 18, 13), (v[1], 12, 6),
                            (v[2], 5, 0)], [63, 55, 47, 46, 45, 42], "planar", punch)


def eac(base, mult, table, idx):
    """An EAC block: base 0..255 (a signed format reads it as a signed byte), multiplier 0..15, table 0..15."""
    if len(idx) != 16 or any(not 0 <= i < 8 for i in idx):
        raise ValueError("16 indices 0..7")
    return _pack([(base, 63, 56), (mult, 55, 52), (table, 51, 48)]
                 + [(i, 47 - 3 * k, 45 - 3 * k) for k, i in enumerate(idx)])


def xorshift_blocks(seed, count, size):
    """`count` blocks of `size` bytes from a seeded xorshift64*: random bits, which reach every mode."""
    state, out = seed | 1, b""
    mask = (1 << 64) - 1
    while len(out) < count * size:
        state ^= state >> 12
        state ^= (state << 25) & mask
        state ^= state >> 27
        out += ((state * 0x2545F4914F6CDD1D) & mask).to_bytes(8, "little")
    return out[:count * size]


def mode_blocks(fmt):
    """Hand-made blocks of `fmt` covering every block mode it has, 16 of them (one 16x16 level), in row order:
    ETC2 RGB8: individual (both flips), differential (both flips, clamping at 0 and 255), T (several distances,
    clamping), H (both colour orders), planar (with clamping). RGB8A1: opaque and punch-through differential, T and
    H (index 2 transparent black), planar. EAC_RGBA8: those RGB8 blocks under alpha blocks with every multiplier
    0..15 and tables 0..15, clamping at both ends. R11/RG11: base 0, 127/128, 255 (signed: -128, -127, 127),
    multipliers 0..15, all 16 tables."""
    f = unsrgb(fmt)
    ramp = [(k * 5 + k // 4) % 4 for k in range(16)]
    all4 = [k % 4 for k in range(16)]
    rgb = [
        individual((8, 2, 12), (15, 0, 5), 0, 7, 0, ramp),
        individual((1, 14, 7), (6, 6, 6), 5, 1, 1, all4),
        differential((20, 10, 3), (-3, 2, 3), 2, 4, 0, ramp),
        differential((31, 0, 16), (0, 3, -4), 7, 6, 1, all4),
        t_mode((15, 0, 9), (2, 13, 7), 0, ramp),
        t_mode((3, 12, 1), (14, 1, 15), 7, all4),
        t_mode((9, 9, 9), (0, 15, 8), 4, [(k * 3) % 4 for k in range(16)]),
        h_mode((12, 3, 9), (2, 10, 4), 1, ramp),
        h_mode((2, 10, 4), (12, 3, 9), 3, all4),
        h_mode((15, 15, 0), (0, 0, 15), 2, [(k + 1) % 4 for k in range(16)]),
        planar((10, 100, 50), (63, 0, 20), (0, 127, 63)),
        planar((63, 127, 0), (0, 64, 63), (32, 0, 31)),
        differential((0, 31, 15), (2, -1, 0), 7, 7, 1, [(k * 7) % 4 for k in range(16)]),
        individual((0, 15, 3), (15, 0, 12), 7, 7, 0, [3 - k % 4 for k in range(16)]),
        t_mode((0, 0, 0), (15, 15, 15), 7, [(k // 4) % 4 for k in range(16)]),
        planar((0, 0, 0), (63, 127, 63), (63, 127, 63)),
    ]
    if f == ETC2_RGB8:
        return rgb
    if f == ETC2_RGB8A1:
        punch = [(k * 3 + k // 4) % 4 for k in range(16)]
        return [
            differential((20, 10, 3), (-3, 2, 3), 2, 4, 0, ramp, flag=1, punch=True),
            differential((20, 10, 3), (-3, 2, 3), 2, 4, 0, punch, flag=0, punch=True),
            differential((31, 0, 16), (0, 3, -4), 7, 6, 1, all4, flag=0, punch=True),
            differential((1, 30, 8), (3, -4, 1), 5, 3, 1, all4, flag=1, punch=True),
            t_mode((15, 0, 9), (2, 13, 7), 0, punch, flag=1, punch=True),
            t_mode((15, 0, 9), (2, 13, 7), 3, punch, flag=0, punch=True),
            t_mode((3, 12, 1), (14, 1, 15), 7, all4, flag=0, punch=True),
            h_mode((12, 3, 9), (2, 10, 4), 1, punch, flag=1, punch=True),
            h_mode((12, 3, 9), (2, 10, 4), 1, punch, flag=0, punch=True),
            h_mode((2, 10, 4), (12, 3, 9), 3, all4, flag=0, punch=True),
            planar((10, 100, 50), (63, 0, 20), (0, 127, 63), flag=1, punch=True),
            planar((63, 127, 0), (0, 64, 63), (32, 0, 31), flag=0, punch=True),
            differential((0, 31, 15), (2, -1, 0), 7, 7, 1, [2] * 8 + [1, 3] * 4, flag=0, punch=True),
            differential((0, 0, 0), (0, 0, 0), 0, 0, 0, [2] * 16, flag=0, punch=True),
            t_mode((0, 0, 0), (15, 15, 15), 7, [(k // 4) % 4 for k in range(16)], flag=0, punch=True),
            planar((0, 0, 0), (63, 127, 63), (63, 127, 63), flag=0, punch=True),
        ]
    seq = [(k * 3 + k // 4) % 8 for k in range(16)]
    if f == EAC_RGBA8:
        alphas = [eac(b, m, t, [(k + t) % 8 for k in range(16)] if m % 2 else seq)
                  for b, m, t in [(128, 0, 0), (128, 1, 1), (0, 15, 2), (255, 6, 3), (60, 3, 4), (200, 7, 5),
                                  (10, 2, 6), (250, 4, 7), (128, 8, 8), (100, 9, 9), (30, 10, 10), (220, 11, 11),
                                  (128, 12, 12), (5, 13, 13), (180, 14, 14), (77, 5, 15)]]
        return [a + c for a, c in zip(alphas, rgb)]
    specs = [(128, 0, 0), (0, 1, 1), (255, 15, 2), (127, 14, 3), (0, 13, 4), (129, 3, 5), (200, 7, 6),
             (10, 2, 7), (250, 4, 8), (128, 8, 9), (100, 9, 10), (30, 10, 11), (220, 11, 12), (128, 12, 13),
             (127, 6, 14), (77, 5, 15)]
    singles = [eac(b, m, t, [(k + t) % 8 for k in range(16)] if m % 2 else seq) for b, m, t in specs]
    if f in (EAC_R11_UNORM, EAC_R11_SNORM):
        return singles
    if f in (EAC_RG11_UNORM, EAC_RG11_SNORM):
        return [singles[i] + singles[15 - i] for i in range(16)]
    raise ValueError(f"not an ETC2 or EAC format: {fmt}")


def modes_covered(fmt, blocks):
    """The block modes (and EAC multipliers) a list of blocks of `fmt` reaches."""
    f = unsrgb(fmt)
    out = set()
    for b in blocks:
        if f in (ETC2_RGB8, ETC2_RGB8A1, EAC_RGBA8):
            rgb = b[8:] if f == EAC_RGBA8 else b
            punch = f == ETC2_RGB8A1
            mode = rgb_mode(rgb, punch)
            if punch:
                mode += "+opaque" if _bits(_word(rgb), 33, 33) else "+punch"
            out.add(mode)
        if f in (EAC_RGBA8,) + ELEVEN_BIT:
            for half in range(len(b) // 8 if f != EAC_RGBA8 else 1):
                out.add(f"eac-m{eac_fields(b[8 * half:8 * half + 8])[1]}")
    return out

"""Modern compute and shader features: 64-bit atomics, SIMD-group matrices, bfloat, sparse textures, visible
function tables, dynamic libraries, indirect command buffers, tessellation, 1024-thread groups at a high
register count and constant tables indexed at run time (an ETC2 decode kernel).

Every expected value is computed here exactly. Wire-carried parts (compute pipelines, dispatches, render
pipelines, draws) run for real; an API the wire does not carry yet is recorded with Case.requires() at the point
it belongs, followed by the checks that are the target, and every pipeline is declared for the Apple precheck
(Case.apple()) with the descriptor fields it needs (linked functions, ICB support, tessellation state)."""
from fractions import Fraction as Fr
import hashlib
from pathlib import Path
from struct import pack, unpack
import subprocess
import tempfile

from cases.common import *  # noqa: F401,F403
from cases import textures_util as U
import case as C
import formats
import tess_edges
import wire

FMT = "BGRA8Unorm"
SHADER_ATOMIC = 0x20          # MTLTextureUsageShaderAtomic
MASK64 = (1 << 64) - 1


# helpers ---------------------------------------------------------------------------------------------------------

def u32s(v):
    return pack(f"<{len(v)}I", *v)


def i32s(v):
    return pack(f"<{len(v)}i", *v)


def u64s(v):
    return pack(f"<{len(v)}Q", *v)


def f32s(v):
    return pack(f"<{len(v)}f", *v)


def f16s(v):
    return pack(f"<{len(v)}e", *v)


def u16s(v):
    return pack(f"<{len(v)}H", *v)


def check_u32(c, label, buf, data, offset=0):
    """Bit-exact 32-bit compare (ints, packed values)."""
    c.check_buffer(label, buf, offset, data, wire.spec(wire.UNSIGNED, 4, 4, 4))


def check_u16(c, label, buf, data, offset=0):
    """Bit-exact 16-bit compare (raw bfloat / half bits)."""
    c.check_buffer(label, buf, offset, data, wire.spec(wire.UNSIGNED, 2, 2, 2))


def check_f32(c, label, buf, values, offset=0):
    """Float compare with zero tolerance (so +0 == -0; every expected value is exact)."""
    c.check_buffer(label, buf, offset, f32s(values), wire.spec(wire.FLOAT, 4, 4, 4))


def check_f16(c, label, buf, values, offset=0):
    c.check_buffer(label, buf, offset, f16s(values), wire.spec(wire.HALF, 2, 2, 2))


def mix64(i):
    """Deterministic 64-bit values (splitmix64)."""
    z = (i * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def lcg_ints(n, lo, hi, seed):
    """n small integers in [lo, hi], deterministic."""
    out, s = [], seed
    for _ in range(n):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(lo + (s >> 8) % (hi - lo + 1))
    return out


def matmul(a, b, n, m, k):
    """a: n x k, b: k x m, row-major flat lists."""
    return [sum(a[r * k + j] * b[j * m + col] for j in range(k)) for r in range(n) for col in range(m)]


def transpose(a, n):
    return [a[c * n + r] for r in range(n) for c in range(n)]


def bf16(x):
    """Raw bits of a float that bfloat represents exactly."""
    bits = unpack("<I", pack("<f", x))[0]
    if bits & 0xFFFF:
        raise ValueError(f"{x} is not exact in bfloat")
    return bits >> 16


def bf16_rne(x):
    """float32 -> bfloat with round-to-nearest-even (the assumed MSL conversion rounding)."""
    bits = unpack("<I", pack("<f", x))[0]
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def bf16_value(raw):
    return unpack("<f", pack("<I", raw << 16))[0]


def rgba8(color):
    return formats.store(formats.FORMATS["RGBA8Unorm"], color)


def pack_unorm8(color):
    """The kernels' packing of a float4 unorm8 value: rint(v * 255) per channel, r in the low byte."""
    q = [int(round(v * 255)) for v in color]
    return q[0] | q[1] << 8 | q[2] << 16 | q[3] << 24


def seg_dist2(p, a, b):
    """Squared distance from point p to segment ab (exact fractions)."""
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    ll = dx * dx + dy * dy
    t = 0 if ll == 0 else max(Fr(0), min(Fr(1), ((px - ax) * dx + (py - ay) * dy) / ll))
    qx, qy = ax + t * dx - px, ay + t * dy - py
    return qx * qx + qy * qy


def fill_polygon(img, poly, value, margin=Fr(1, 16)):
    """Even-odd fill of a closed polygon at pixel centres; centres within `margin` px of the boundary are don't
    care (vertex positions come from the tessellator and float math, not exact fractions)."""
    poly = [(Fr(x), Fr(y)) for x, y in poly]
    segs = list(zip(poly, poly[1:] + poly[:1]))
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    for y in range(max(0, int(min(ys)) - 1), min(img.h, int(max(ys)) + 2)):
        for x in range(max(0, int(min(xs)) - 1), min(img.w, int(max(xs)) + 2)):
            p = (Fr(2 * x + 1, 2), Fr(2 * y + 1, 2))
            if any(seg_dist2(p, a, b) < margin * margin for a, b in segs):
                img[x, y] = None
                continue
            inside = False
            for (ax, ay), (bx, by) in segs:
                if (ay > p[1]) != (by > p[1]):
                    if p[0] < ax + (p[1] - ay) * (bx - ax) / (by - ay):
                        inside = not inside
            if inside:
                img[x, y] = value


def run_tool(cwd, *args):
    r = subprocess.run([C.x86sim(), "tool", *args], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f"{' '.join(args[:2])} failed:\n{r.stderr or r.stdout}")


def compile_linked(kernel_src, dylib_src, install_name):
    """(dylib metallib, kernel metallib linked against it): `metal -dynamiclib -install_name` for the library and
    `metal -L. -l<name>` for the kernel, as an app links a library that calls into a Metal dynamic library.
    Case.function() can't express this (it builds every function with `metal -c` + a lone `metallib`, which
    refuses the undefined symbol), so the bytes are built here and cached next to Case's cache."""
    key = hashlib.sha256(("link\0" + C.TARGET + "\0" + install_name + "\0" + dylib_src + "\0" + kernel_src)
                         .encode()).hexdigest()
    dy_out, k_out = C.CACHE / f"{key}.dylib.metallib", C.CACHE / f"{key}.linked.metallib"
    if not (dy_out.exists() and k_out.exists()):
        C.CACHE.mkdir(parents=True, exist_ok=True)
        stem = install_name.removeprefix("lib").removesuffix(".metallib")
        with tempfile.TemporaryDirectory(dir=C.CACHE) as tmp:
            (Path(tmp) / "dy.metal").write_text(dylib_src)
            (Path(tmp) / "k.metal").write_text(kernel_src)
            run_tool(tmp, "metal", "-target", C.TARGET, "-dynamiclib", "-install_name", install_name, "dy.metal",
                     "-o", install_name)
            run_tool(tmp, "metal", "-target", C.TARGET, "k.metal", "-L.", f"-l{stem}", "-o", "k.metallib")
            for src, dst in ((Path(tmp) / install_name, dy_out), (Path(tmp) / "k.metallib", k_out)):
                dst.with_suffix(".tmp").write_bytes(src.read_bytes())
                dst.with_suffix(".tmp").replace(dst)
    return dy_out.read_bytes(), k_out.read_bytes()


def fn_name(c, fn):
    return c.functions[fn][0]


# 1. 64-bit atomics -----------------------------------------------------------------------------------------------

KS_ATOMIC64_CONTENDED = """
kernel void @FN@(device atomic_ulong *mx [[buffer(0)]], device atomic_ulong *mn [[buffer(1)]],
                 const device ulong *v [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint a = (i * 7u) & 15u;
    atomic_max_explicit(&mx[a], v[i], memory_order_relaxed);
    atomic_min_explicit(&mn[a], v[i], memory_order_relaxed);
}
"""


def atomic64_values(n):
    vals = [mix64(i) for i in range(n)]
    # values that a 32-bit split or a signed compare orders wrong, each on its own address (k)
    special = {0: 0x8000000000000000, 1: 0x7FFFFFFFFFFFFFFF, 2: 0xFFFFFFFF00000000, 3: 0x00000000FFFFFFFF,
               4: 0x0000000100000000, 5: 0x00000000FFFFFFFE, 6: 0xFFFFFFFFFFFFFFFF, 7: 0}
    for k, v in special.items():
        vals[_thread_for(k)] = v
    return vals


def _thread_for(addr, nth=3):
    """A thread index i (>= 16*nth) whose address (i*7)&15 is `addr`."""
    i = 16 * nth
    while (i * 7) & 15 != addr:
        i += 1
    return i


def atomic64_contended():
    """4096 threads, 16 addresses (256 threads per address): atomic_max/min on atomic_ulong."""
    c = Case("modern_atomic64_contended", "modern",
             "64-bit atomic_max/atomic_min, 4096 threads on 16 contended addresses; values that only a full "
             "unsigned 64-bit compare orders right; initial values that must win on two addresses")
    n, na = 4096, 16
    vals = atomic64_values(n)
    mx0 = [0] * na
    mn0 = [MASK64] * na
    mx0[9] = MASK64 - 1          # beats every value except an all-ones one (none land on address 9)
    mn0[10] = 1                  # beats every value except 0 (none land on address 10)
    for i, v in enumerate(vals):
        if (i * 7) & 15 in (9, 10) and v in (MASK64, 0):
            vals[i] = 12345
    mx = c.buffer(u64s(mx0))
    mn = c.buffer(u64s(mn0))
    vb = c.buffer(u64s(vals))
    pid = c.compute_pipeline(c.function(KS_ATOMIC64_CONTENDED, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, mx), wire.cs_buffer(1, mn),
             wire.cs_buffer(2, vb), wire.dispatch_threads((n, 1, 1), (256, 1, 1)), wire.cs_end())
    emx, emn = list(mx0), list(mn0)
    for i, v in enumerate(vals):
        a = (i * 7) & 15
        emx[a], emn[a] = max(emx[a], v), min(emn[a], v)
    check_u32(c, "max", mx, u64s(emx))
    check_u32(c, "min", mn, u64s(emn))
    return c


KS_ATOMIC64_TEX = """
kernel void @FN@(texture2d<ulong, access::read_write> t [[texture(0)]], const device ulong *v [[buffer(0)]],
                 uint i [[thread_position_in_grid]]) {
    uint x = (i * 5u) & 7u;
    t.atomic_max(uint2(x, 0), v[i]);
    t.atomic_min(uint2(x, 1), v[i]);
}
"""


def atomic64_texture():
    """texture2d<ulong> atomic_max/atomic_min on an RG32Uint texture (R = low word, G = high word)."""
    c = Case("modern_atomic64_texture_minmax", "modern",
             "64-bit texture atomics: texture2d<ulong, read_write>.atomic_max/atomic_min on an RG32Uint 8x2 "
             "texture (ShaderAtomic usage), 1024 threads on 8 texels per row; ulong = R low word, G high word")
    n = 1024
    vals = [mix64(i + 7777) for i in range(n)]
    for k, v in enumerate([0x8000000000000000, 0x7FFFFFFFFFFFFFFF, 0xFFFFFFFF00000000, 0x00000000FFFFFFFF]):
        vals[40 + k] = v
    tex = c.texture("RG32Uint", 8, 2, usage=wire.READ | wire.WRITE | SHADER_ATOMIC)
    init = [0] * 8 + [MASK64] * 8
    init[3] = 0xFFFFFFFF00000000 | 0xFFFFFFF0     # an initial max that most values do not beat
    c.upload(tex, u64s(init), 8, 2)
    vb = c.buffer(u64s(vals))
    pid = c.compute_pipeline(c.function(KS_ATOMIC64_TEX, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_texture(0, tex), wire.cs_buffer(0, vb),
             wire.dispatch_threads((n, 1, 1), (64, 1, 1)), wire.cs_end())
    exp = list(init)
    for i, v in enumerate(vals):
        x = (i * 5) & 7
        exp[x] = max(exp[x], v)
        exp[8 + x] = min(exp[8 + x], v)
    img = Image(8, 2, None)
    for k, v in enumerate(exp):
        img[k % 8, k // 8] = (v & 0xFFFFFFFF, v >> 32, 0, 0)
    c.check("texels", tex, "RG32Uint", img)
    return c


# 2. SIMD-group matrices -----------------------------------------------------------------------------------------

KS_SG_F8 = """
kernel void @FN@(const device float *a [[buffer(0)]], device float *o [[buffer(1)]]) {
    simdgroup_float8x8 x, y, z, w, xt;
    simdgroup_load(x, a, 8);
    simdgroup_load(y, a + 64, 8);
    simdgroup_load(z, a + 128, 8);
    simdgroup_multiply_accumulate(z, x, y, z);
    simdgroup_store(z, o, 8);
    simdgroup_multiply(w, x, y);
    simdgroup_store(w, o + 64, 8);
    simdgroup_load(xt, a, 8, ulong2(0, 0), true);
    simdgroup_store(xt, o + 128, 8);
    simdgroup_float8x8 d = make_filled_simdgroup_matrix<float, 8, 8>(2.0f);
    simdgroup_multiply_accumulate(d, x, y, d);
    simdgroup_store(d, o + 192, 8);
}
"""
KS_SG_H8 = KS_SG_F8.replace("float", "half").replace("2.0f", "2.0h")


def _sg8(name, src, check, ty):
    c = Case(name, "modern", f"simdgroup_{ty}8x8: load, multiply_accumulate (A*B+C), multiply, transposed load, "
                             f"filled accumulator; one SIMD-group, small-integer inputs so every result is exact")
    a, b, cc = lcg_ints(64, -3, 3, 11), lcg_ints(64, -3, 3, 22), lcg_ints(64, -8, 8, 33)
    ab = matmul(a, b, 8, 8, 8)
    data = (f32s if ty == "float" else f16s)(a + b + cc)
    inp = c.buffer(data)
    out = c.buffer((f32s if ty == "float" else f16s)([-99.0] * 256))
    pid = c.compute_pipeline(c.function(src, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, inp), wire.cs_buffer(1, out),
             wire.dispatch_threadgroups((1, 1, 1), (32, 1, 1)), wire.cs_end())
    exp = [p + q for p, q in zip(ab, cc)] + ab + transpose(a, 8) + [p + 2 for p in ab]
    check(c, "results", out, [float(v) for v in exp])
    return c


def simdgroup_float8x8():
    return _sg8("modern_simdgroup_float8x8", KS_SG_F8, check_f32, "float")


def simdgroup_half8x8():
    return _sg8("modern_simdgroup_half8x8", KS_SG_H8, check_f16, "half")


KS_SG_MATMUL16 = """
kernel void @FN@(const device float *a [[buffer(0)]], const device float *b [[buffer(1)]], device float *c [[buffer(2)]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    const device float *A = a + g * 256;
    const device float *B = b + g * 256;
    device float *Cm = c + g * 256;
    uint tr = sg / 2, tc = sg % 2;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < 2; k++) {
        simdgroup_float8x8 x, y;
        simdgroup_load(x, A + tr * 8 * 16 + k * 8, 16);
        simdgroup_load(y, B + k * 8 * 16 + tc * 8, 16);
        simdgroup_multiply_accumulate(acc, x, y, acc);
    }
    simdgroup_store(acc, Cm + tr * 8 * 16 + tc * 8, 16);
}
"""


def simdgroup_matmul16():
    c = Case("modern_simdgroup_matmul16", "modern",
             "16x16 tiled matmul with simdgroup_float8x8: 4 SIMD-groups per threadgroup each own an 8x8 tile "
             "(2 k-steps, stride-16 loads/stores), 2 threadgroups = 2 independent matrices; exact integers")
    mats = []
    for g in range(2):
        a, b = lcg_ints(256, -3, 3, 100 + g), lcg_ints(256, -3, 3, 200 + g)
        mats.append((a, b, matmul(a, b, 16, 16, 16)))
    ab = c.buffer(f32s(mats[0][0] + mats[1][0]))
    bb = c.buffer(f32s(mats[0][1] + mats[1][1]))
    cb = c.buffer(f32s([-99.0] * 512))
    pid = c.compute_pipeline(c.function(KS_SG_MATMUL16, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, ab), wire.cs_buffer(1, bb),
             wire.cs_buffer(2, cb), wire.dispatch_threadgroups((2, 1, 1), (128, 1, 1)), wire.cs_end())
    check_f32(c, "c", cb, [float(v) for v in mats[0][2] + mats[1][2]])
    return c


# 3. bfloat ------------------------------------------------------------------------------------------------------

KS_BFLOAT = """
kernel void @FN@(const device bfloat *a [[buffer(0)]], const device bfloat *b [[buffer(1)]],
                 const device float *f [[buffer(2)]], device bfloat *ob [[buffer(3)]], device float *of [[buffer(4)]],
                 device int *oi [[buffer(5)]], device half *oh [[buffer(6)]], device bfloat4 *ov [[buffer(7)]],
                 uint i [[thread_position_in_grid]]) {
    bfloat x = a[i], y = b[i];
    ob[i * 4 + 0] = x * y;
    ob[i * 4 + 1] = x + y;
    ob[i * 4 + 2] = bfloat(f[i]);
    ob[i * 4 + 3] = -x;
    of[i] = float(x);
    oi[i] = int(x);
    oh[i] = half(x);
    if (i < 2) {
        bfloat4 v = ((const device bfloat4 *)a)[i];
        bfloat4 w = ((const device bfloat4 *)b)[i];
        ov[i] = v * w + v;
        ov[2 + i] = bfloat4(float4(v) * 2.0f) - bfloat4(1.0bf);
    }
}
"""


def bfloat_ops():
    c = Case("modern_bfloat_ops", "modern",
             "MSL bfloat: scalar *, +, negate, float->bfloat, bfloat->float/int/half, bfloat4 arithmetic and "
             "float4<->bfloat4 conversion; every input and result is exactly representable in bfloat, so no "
             "rounding mode is involved; int() truncates toward zero")
    A = [1.5, -2.0, 0.375, 96.0, -7.5, 3.0, 0.125, 120.0]
    B = [2.0, 3.0, -4.0, 0.5, 2.0, -1.25, 8.0, 1.0]
    F = [3.0, -0.15625, 2.0 ** 100, 65280.0, 1.0 / 1024, -1024.0, 6.5, 40.0]
    ab = c.buffer(u16s([bf16(v) for v in A]))
    bb = c.buffer(u16s([bf16(v) for v in B]))
    fb = c.buffer(f32s(F))
    ob = c.buffer(u16s([0xFFFF] * 32))
    of = c.buffer(f32s([-99.0] * 8))
    oi = c.buffer(i32s([-99] * 8))
    oh = c.buffer(f16s([-99.0] * 8))
    ov = c.buffer(u16s([0xFFFF] * 16))
    pid = c.compute_pipeline(c.function(KS_BFLOAT, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid),
             [wire.cs_buffer(k, b) for k, b in enumerate((ab, bb, fb, ob, of, oi, oh, ov))],
             wire.dispatch_threads((8, 1, 1), (8, 1, 1)), wire.cs_end())
    eb = []
    for x, y, f in zip(A, B, F):
        eb += [bf16(x * y), bf16(x + y), bf16(f), bf16(-x)]
    check_u16(c, "bfloat", ob, u16s(eb))
    check_f32(c, "float", of, A)
    check_u32(c, "int", oi, i32s([int(x) for x in A]))
    check_f16(c, "half", oh, A)
    ev = [bf16(x * y + x) for x, y in zip(A, B)] + [bf16(x * 2 - 1) for x in A]
    check_u16(c, "bfloat4", ov, u16s(ev))
    return c


KS_BFLOAT_ROUND = """
kernel void @FN@(const device float *f [[buffer(0)]], device bfloat *o [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    o[i] = bfloat(f[i]);
}
"""


def bfloat_round():
    c = Case("modern_bfloat_round_rne", "modern",
             "float->bfloat conversion of values between bfloat neighbours: exact ties and near-ties; expected "
             "values assume round-to-nearest-even (a truncating conversion fails the tie-up and above-tie rows)")
    one = 1.0
    F = [one + 2.0 ** -8,                 # tie, even neighbour below -> 1.0
         one + 3 * 2.0 ** -8,             # tie, even neighbour above -> 1 + 2^-6
         one + 2.0 ** -8 + 2.0 ** -20,    # just above the tie -> 1 + 2^-7
         one + 2.0 ** -8 - 2.0 ** -20,    # just below the tie -> 1.0
         -(one + 3 * 2.0 ** -8),          # negative tie -> -(1 + 2^-6)
         255.5,                           # tie between 255 and 256 -> 256 (even)
         254.5,                           # tie between 254 and 255 -> 254 (even)
         1.0 / 3.0]                       # ordinary rounding
    fb = c.buffer(f32s(F))
    ob = c.buffer(u16s([0xFFFF] * 8))
    pid = c.compute_pipeline(c.function(KS_BFLOAT_ROUND, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, fb), wire.cs_buffer(1, ob),
             wire.dispatch_threads((8, 1, 1), (8, 1, 1)), wire.cs_end())
    exp = [bf16_rne(v) for v in F]
    assert bf16_value(exp[0]) == 1.0 and bf16_value(exp[1]) == 1.015625 and bf16_value(exp[5]) == 256.0
    check_u16(c, "bfloat", ob, u16s(exp))
    return c


# 4. Sparse textures ---------------------------------------------------------------------------------------------

SPARSE_N, SPARSE_TILE = 128, 64           # RGBA8Unorm 2D: 16 KiB sparse tile = 64x64 texels
SPARSE_PAGE = 16384                       # MTLHeapDescriptor.sparsePageSize (MTLSparsePageSize16)
SPARSE_MAPPED = {(0, 0), (1, 1)}
SPARSE_COLORS = [0, 1, 2, 3, 4, 6, 7, 8, 9]   # palette entries, none equal to the fragment's fallback colour


def sparse_texel(x, y):
    return PALETTE[SPARSE_COLORS[(x // 8 + 3 * (y // 8)) % len(SPARSE_COLORS)]]


def sparse_mapped(x, y):
    return (x // SPARSE_TILE, y // SPARSE_TILE) in SPARSE_MAPPED


def sparse_setup(c):
    """The sparse texture: a Metal 3 sparse heap (MTLHeapTypeSparse, 4 tiles of 16 KiB) and a 128x128 RGBA8Unorm
    texture from it (heap.newTextureWithDescriptor, ShaderRead, Private): its tile is 64x64 texels
    (sparseTileSizeWithTextureType(2D, RGBA8Unorm, 1)) and it has no mip tail. A resource state encoder's
    updateTextureMapping(Map) of tiles (0,0) and (1,1), level 0, slice 0, takes two of the heap's pages
    (usedSize), then each mapped tile is written with the texels below; tiles (1,0) and (0,1) stay unmapped."""
    heap = c.sparse_pool(4 * SPARSE_PAGE, SPARSE_PAGE, wire.SPARSE_HEAP)
    tex = c.sparse_texture("RGBA8Unorm", SPARSE_N, SPARSE_N, SPARSE_PAGE, usage=wire.READ)
    c.check_sparse_texture("sparse_texture", SPARSE_TILE, SPARSE_TILE, 1, 0)
    c.commit([wire.sparse_texture_update(tex, wire.SPARSE_MAP, heap, 0, 0, (tx, ty, 0, 1, 1, 1))
              for tx, ty in sorted(SPARSE_MAPPED)])
    c.pool_used(heap)
    c.check_reply("heap_used", wire.SPARSE_POOL_USED_BYTES, u64s([len(SPARSE_MAPPED) * SPARSE_PAGE]))
    for tx, ty in sorted(SPARSE_MAPPED):
        data = b"".join(rgba8(sparse_texel(tx * SPARSE_TILE + x, ty * SPARSE_TILE + y))
                        for y in range(SPARSE_TILE) for x in range(SPARSE_TILE))
        c.upload(tex, data, SPARSE_TILE, SPARSE_TILE, x=tx * SPARSE_TILE, y=ty * SPARSE_TILE)
    return tex


KS_SPARSE = """
uint pack8(float4 v) { uint4 q = uint4(rint(v * 255.0f)); return q.r | q.g << 8 | q.b << 16 | q.a << 24; }
kernel void @FN@(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device uint *o [[buffer(0)]],
                 uint2 g [[thread_position_in_grid]]) {
    uint k = g.y * 16 + g.x;
    uint2 coord = g * 8 + 4;
    sparse_color<float4> r = t.sparse_read(coord, 0);
    sparse_color<float4> m = t.sparse_sample(s, (float2(coord) + 0.5f) / 128.0f, level(0));
    o[k] = pack8(r.value());
    o[256 + k] = uint(r.resident());
    o[512 + k] = pack8(m.value());
    o[768 + k] = uint(m.resident());
}
"""


def sparse_kernel():
    c = Case("modern_sparse_kernel_residency", "modern",
             "sparse_read and sparse_sample (nearest, level 0) of a 128x128 RGBA8Unorm sparse texture with tiles "
             "(0,0),(1,1) mapped: mapped texels and resident()=true, unmapped tiles value 0 and resident()=false; "
             "16x16 probes at texel centres")
    tex = sparse_setup(c)
    smp = c.sampler()
    out = c.buffer(u32s([0xDEADBEEF] * 1024))
    pid = c.compute_pipeline(c.function(KS_SPARSE, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_texture(0, tex), wire.cs_sampler(0, smp),
             wire.cs_buffer(0, out), wire.dispatch_threads((16, 16, 1), (16, 16, 1)), wire.cs_end())
    val, res = [], []
    for gy in range(16):
        for gx in range(16):
            x, y = gx * 8 + 4, gy * 8 + 4
            m = sparse_mapped(x, y)
            val.append(pack_unorm8(sparse_texel(x, y)) if m else 0)
            res.append(int(m))
    check_u32(c, "read_value", out, u32s(val), 0)
    check_u32(c, "read_resident", out, u32s(res), 1024)
    check_u32(c, "sample_value", out, u32s(val), 2048)
    check_u32(c, "sample_resident", out, u32s(res), 3072)
    return c


FS_SPARSE = """
struct V { float4 pos [[position]]; };
fragment float4 @FN@(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    sparse_color<float4> c = t.sparse_sample(s, (in.pos.xy - 0.25f) / 64.0f);
    return c.resident() ? c.value() : float4(0.2f, 0.2f, 0.2f, 1.0f);
}
"""


def sparse_fragment():
    c = Case("modern_sparse_fragment_residency", "modern",
             "fragment sparse_sample (nearest) of a 128x128 sparse texture over a 64x64 target, texel (2x,2y) per "
             "pixel: mapped tiles show their texels, unmapped tiles the shader's non-resident colour")
    tex = sparse_setup(c)
    t = c.texture(FMT)
    smp = c.sampler()
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(FS_SPARSE, "fragment")
    pid = c.pipeline(vs, fs, [FMT])
    vb = c.buffer(C.clip_positions(ref.rect_tris(0, 0, 64, 64), c.w, c.h))
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
             wire.texture(FRAGMENT, 0, tex), wire.sampler(FRAGMENT, 0, smp), wire.draw(TRIANGLE, 0, 6), wire.end())
    img = Image(c.w, c.h, None)
    for y in range(64):
        for x in range(64):
            img[x, y] = sparse_texel(2 * x, 2 * y) if sparse_mapped(2 * x, 2 * y) else PALETTE[11]
    c.check("color", t, FMT, img)
    return c


# 5. Function pointers: visible function tables and dynamic libraries ---------------------------------------------

VF_INT = ["[[visible]] int @FN@(int x) { return x * 3 + 1; }",
          "[[visible]] int @FN@(int x) { return x * x - 5; }",
          "[[visible]] int @FN@(int x) { return (x * 16) ^ 0x55; }"]
VF_INT_PY = [lambda x: x * 3 + 1, lambda x: x * x - 5, lambda x: (x * 16) ^ 0x55]
KS_VFT = """
kernel void @FN@(device int *o [[buffer(0)]], const device uint *sel [[buffer(1)]],
                 visible_function_table<int(int)> tab [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    o[i] = tab[sel[i]](int(i) - 100);
}
"""


def vft_kernel():
    c = Case("modern_vft_kernel", "modern",
             "visible_function_table<int(int)> in a kernel: 3 [[visible]] functions, per-thread table index that "
             "diverges inside every SIMD-group, 256 threads")
    n = 256
    sel = [(i * 5 + i // 7) % 3 for i in range(n)]
    vfs = [c.function(s, "visible", wire_ok=True) for s in VF_INT]
    ks = c.function(KS_VFT, "kernel")
    out = c.buffer(i32s([-1] * n))
    sb = c.buffer(u32s(sel))
    pid = c.compute_pipeline_linked(ks, vfs)
    table = c.function_table(pid, vfs)
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, out), wire.cs_buffer(1, sb),
             wire.cs_vft(2, table), wire.dispatch_threads((n, 1, 1), (64, 1, 1)), wire.cs_end())
    check_u32(c, "out", out, i32s([VF_INT_PY[s](i - 100) for i, s in enumerate(sel)]))
    return c


VF_VEC = ["""struct R { float4 v; int tag; };
[[visible]] R @FN@(float4 a, float k) { R r; r.v = a * k + 1.0f; r.tag = 10; return r; }""",
          """struct R { float4 v; int tag; };
[[visible]] R @FN@(float4 a, float k) { R r; r.v = a.wzyx - k; r.tag = 20; return r; }"""]
KS_VFT_VEC = """
struct R { float4 v; int tag; };
kernel void @FN@(device float4 *o [[buffer(0)]], device int *tags [[buffer(1)]],
                 visible_function_table<R(float4, float)> tab [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float4 a = float4(i, i + 1, -float(i), 0.5f);
    R r = tab[(i >> 2) & 1](a, float(i & 3));
    o[i] = r.v;
    tags[i] = r.tag;
}
"""


def vft_struct():
    c = Case("modern_vft_struct_return", "modern",
             "visible functions taking (float4, float) and returning a struct {float4, int} through a "
             "visible_function_table; table index alternates every 4 threads; exact float results")
    n = 64
    vfs = [c.function(s, "visible", wire_ok=True) for s in VF_VEC]
    ks = c.function(KS_VFT_VEC, "kernel")
    out = c.buffer(f32s([-99.0] * 4 * n))
    tags = c.buffer(i32s([-1] * n))
    pid = c.compute_pipeline_linked(ks, vfs)
    table = c.function_table(pid, vfs)
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, out), wire.cs_buffer(1, tags),
             wire.cs_vft(2, table), wire.dispatch_threads((n, 1, 1), (32, 1, 1)), wire.cs_end())
    ev, et = [], []
    for i in range(n):
        a = (float(i), float(i + 1), -float(i), 0.5)
        k = float(i & 3)
        if (i >> 2) & 1 == 0:
            ev += [v * k + 1.0 for v in a]
            et.append(10)
        else:
            ev += [v - k for v in a[::-1]]
            et.append(20)
    check_f32(c, "values", out, ev)
    check_u32(c, "tags", tags, i32s(et))
    return c


VF_COLOR = ["[[visible]] float4 @FN@(uint x) { return float4(0.2f, 0.4f, 0.6f, 1.0f); }",
            "[[visible]] float4 @FN@(uint x) { return (x & 8u) ? float4(1, 0, 0, 1) : float4(0, 1, 0, 1); }",
            "[[visible]] float4 @FN@(uint x) { return float4(float(x & 3u) * 0.2f, 0.4f, 0.8f, 1.0f); }"]
FS_VFT = """
struct V { float4 pos [[position]]; };
fragment float4 @FN@(V in [[stage_in]], constant uint &sel [[buffer(0)]],
                     visible_function_table<float4(uint)> tab [[buffer(1)]]) {
    return tab[sel](uint(in.pos.x));
}
"""


def vft_fragment():
    c = Case("modern_vft_fragment", "modern",
             "visible_function_table<float4(uint)> in a fragment shader: three rectangles select table entries "
             "0..2 (constant, x-stripes, x&3 ramp); fragment_linked_functions on the render pipeline")
    t = c.texture(FMT)
    vfs = [c.function(s, "visible", wire_ok=True) for s in VF_COLOR]
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(FS_VFT, "fragment")
    rects = [(4, 4, 28, 28), (36, 4, 60, 28), (4, 36, 60, 60)]
    vb = c.buffer(C.clip_positions([p for r in rects for p in ref.rect_tris(*r)], c.w, c.h))
    selb = c.buffer(b"".join(u32s([k]).ljust(256, b"\0") for k in range(3)))
    pid = c.pipeline(vs, fs, [FMT], fragment_linked=vfs)
    table = c.function_table(pid, vfs, stage=FRAGMENT)
    draws = []
    for k in range(3):
        draws += [wire.buffer_offset(FRAGMENT, 0, 256 * k), wire.draw(TRIANGLE, 6 * k, 6)]
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, selb),
             wire.re_vft(1, table), draws, wire.end())
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, *rects[0], (0.2, 0.4, 0.6, 1.0))
    ref.fill_rect(img, *rects[1], lambda x, y: (1.0, 0.0, 0.0, 1.0) if x & 8 else (0.0, 1.0, 0.0, 1.0))
    ref.fill_rect(img, *rects[2], lambda x, y: ((x & 3) * 0.2, 0.4, 0.8, 1.0))
    c.check("color", t, FMT, img)
    return c


DY_SRC = """
int @DY@_scale(int x) { return x * 7 - 3; }
float @DY@_mix(float a, float b) { return a * 0.5f + b; }
"""
KS_DYLIB = """
extern int @DY@_scale(int x);
extern float @DY@_mix(float a, float b);
kernel void @FN@(device int *o [[buffer(0)]], device float *f [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    o[i] = @DY@_scale(int(i) - 32);
    f[i] = @DY@_mix(float(i), -4.0f);
}
"""


def dylib_kernel():
    """A kernel calling two functions of a separately compiled Metal dynamic library. The kernel's library is linked
    against the dylib (`metal -L. -l...`); the dylib's bytes follow the requires marker in the stream."""
    name = "modern_dylib_kernel"
    c = Case(name, "modern",
             "Metal dynamic library: a kernel calls int and float functions exported by a dylib built with "
             "`metal -dynamiclib -install_name`; kernel library linked with -L/-l; 64 threads, exact results")
    dy = f"s3d_{name}_dy"
    install = f"lib{dy}.metallib"
    dy_src = C.PRELUDE + DY_SRC.replace("@DY@", dy)
    fname = f"s3d_{name}_cs0"
    k_src = C.PRELUDE + KS_DYLIB.replace("@DY@", dy).replace("@FN@", fname)
    dy_bytes, k_bytes = compile_linked(k_src, dy_src, install)
    # Apple precheck: the dylib source joins the case's one metallib (static resolution of the same symbols)
    c.functions[c.new_id()] = (f"{dy}0", "visible", dy_src, ())
    n = 64
    o = c.buffer(i32s([-1] * n))
    f = c.buffer(f32s([-99.0] * n))
    # The wire carries the dylib as a plain LIB_NEW (mtlvk's dynamic_record sends it with the kernel's CPS_NEW:
    # the kernel library was linked against its install name), so the replay reaches the pipeline.
    c.note(f"dynamic library {install} (sha256 {hashlib.sha256(dy_bytes).hexdigest()[:16]}, exports "
           f"{dy}_scale(int), {dy}_mix(float, float)): next LIB_NEW carries its metallib")
    dlib = c.new_id()
    c.records.append((wire.LIB_NEW, wire.u64(dlib, len(dy_bytes)) + dy_bytes))
    lib, fn = c.new_id(), c.new_id()
    c.records.append((wire.LIB_NEW, wire.u64(lib, len(k_bytes)) + k_bytes))
    c.records.append((wire.FUNC_NEW, wire.u64(fn, lib) + wire.u32(len(fname), 0) + fname.encode()))
    c.functions[fn] = (fname, "kernel", k_src, ())
    pid = c.compute_pipeline(fn)
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, o), wire.cs_buffer(1, f),
             wire.dispatch_threads((n, 1, 1), (64, 1, 1)), wire.cs_end())
    check_u32(c, "int", o, i32s([(i - 32) * 7 - 3 for i in range(n)]))
    check_f32(c, "float", f, [i * 0.5 - 4.0 for i in range(n)])
    return c


DY_RENDER_SRC = """
float @DY@_wave(float x, float k) { return x * k + 0.25f; }
// A loop and a call to the library's other function.
uint @DY@_mix(uint a, uint b) {
    uint h = (a * 2654435761u) ^ b;
    for (uint i = 0; i < (a & 3u); i++)
        h = (h ^ (h >> 15)) * 0x2c1b3c6du;
    return h ^ uint(@DY@_wave(float(b & 7u), 2.0f));
}
"""
VS_DYLIB = """
extern float @DY@_wave(float x, float k);
extern uint @DY@_mix(uint a, uint b);
struct V { float4 pos [[position]]; uint c [[flat]]; };
// A strip of 4 vertices. vid >> 2 is 0 for each, so the flat value doesn't depend on the provoking vertex.
vertex V @FN@(uint vid [[vertex_id]], constant float &k [[buffer(0)]], constant uint &s [[buffer(1)]]) {
    V v;
    v.pos = float4(@DY@_wave(float(vid & 1u) * 2.0f - 1.0f, k), float(vid >> 1) * 2.0f - 1.0f, 0.0f, 1.0f);
    v.c = @DY@_mix(s, vid >> 2);
    return v;
}
"""
FS_DYLIB = """
extern float @DY@_wave(float x, float k);
extern uint @DY@_mix(uint a, uint b);
struct V { float4 pos [[position]]; uint c [[flat]]; };
fragment float4 @FN@(V in [[stage_in]], constant uint &s [[buffer(0)]]) {
    uint x = uint(in.pos.x), y = uint(in.pos.y);
    return float4(float(in.c & 255u), float(@DY@_mix(x, s) & 255u), float(@DY@_mix(y, s + 1u) & 255u),
                  float(255u - uint(@DY@_wave(float(x & 3u), 2.0f)))) / 255.0f;
}
"""


def compile_linked_stages(sources, dylib_src, install_name):
    """(dylib metallib, [one library per source, each linked against it]): compile_linked for several stages
    that share one dynamic library, built once so that every stage links the same library bytes."""
    key = hashlib.sha256(("link-stages\0" + C.TARGET + "\0" + install_name + "\0" + dylib_src + "\0"
                          + "\0".join(sources)).encode()).hexdigest()
    outs = [C.CACHE / f"{key}.dylib.metallib"] + [C.CACHE / f"{key}.{i}.linked.metallib"
                                                   for i in range(len(sources))]
    if not all(o.exists() for o in outs):
        C.CACHE.mkdir(parents=True, exist_ok=True)
        stem = install_name.removeprefix("lib").removesuffix(".metallib")
        with tempfile.TemporaryDirectory(dir=C.CACHE) as tmp:
            (Path(tmp) / "dy.metal").write_text(dylib_src)
            run_tool(tmp, "metal", "-target", C.TARGET, "-dynamiclib", "-install_name", install_name, "dy.metal",
                     "-o", install_name)
            built = [Path(tmp) / install_name]
            for i, src in enumerate(sources):
                (Path(tmp) / f"s{i}.metal").write_text(src)
                run_tool(tmp, "metal", "-target", C.TARGET, f"s{i}.metal", "-L.", f"-l{stem}", "-o", f"s{i}.metallib")
                built.append(Path(tmp) / f"s{i}.metallib")
            for src, dst in zip(built, outs):
                dst.with_suffix(".tmp").write_bytes(src.read_bytes())
                dst.with_suffix(".tmp").replace(dst)
    return outs[0].read_bytes(), [o.read_bytes() for o in outs[1:]]


def dylib_render():
    """A vertex and a fragment function, each in its own library linked against one Metal dynamic library
    (`metal -L. -l...`), call both of its functions; one of them loops and calls the other. mtlvk's RPS_NEW sends
    the dylib once for both stages (conn.rs dynamic_record), after the driver's accept record."""
    name = "modern_dylib_render"
    c = Case(name, "modern",
             "Metal dynamic library from render stages: a vertex and a fragment function, each in its own library "
             "linked with -L/-l, call a dylib's float and integer functions (a loop and a nested call); "
             "64x64 RGBA8, exact pixels")
    dy = f"s3d_{name}_dy"
    install = f"lib{dy}.metallib"
    dy_src = C.PRELUDE + DY_RENDER_SRC.replace("@DY@", dy)
    vname, fname = f"s3d_{name}_vs0", f"s3d_{name}_fs0"
    vs_src = C.PRELUDE + VS_DYLIB.replace("@DY@", dy).replace("@FN@", vname)
    fs_src = C.PRELUDE + FS_DYLIB.replace("@DY@", dy).replace("@FN@", fname)
    dy_bytes, (vs_bytes, fs_bytes) = compile_linked_stages([vs_src, fs_src], dy_src, install)
    # Apple precheck: the dylib source joins the case's one metallib (static resolution of the same symbols)
    c.functions[c.new_id()] = (f"{dy}0", "visible", dy_src, ())
    c.note(f"dynamic library {install} (sha256 {hashlib.sha256(dy_bytes).hexdigest()[:16]}, exports "
           f"{dy}_wave(float, float), {dy}_mix(uint, uint)): next LIB_NEW carries its metallib")
    dlib = c.new_id()
    c.records.append((wire.LIB_NEW, wire.u64(dlib, len(dy_bytes)) + dy_bytes))
    stages = []
    for fn_name, stage, src, data in ((vname, "vertex", vs_src, vs_bytes), (fname, "fragment", fs_src, fs_bytes)):
        lib, fn = c.new_id(), c.new_id()
        c.records.append((wire.LIB_NEW, wire.u64(lib, len(data)) + data))
        c.records.append((wire.FUNC_NEW, wire.u64(fn, lib) + wire.u32(len(fn_name), 0) + fn_name.encode()))
        c.functions[fn] = (fn_name, stage, src, ())
        stages.append(fn)
    k, s = 0.5, 0x9e3779b9
    u = c.buffer(f32s([k]) + bytes(252) + u32s([s]))
    t = c.texture("RGBA8Unorm")
    pid = c.pipeline(*stages, ["RGBA8Unorm"], topo=wire.TOPO_TRIANGLE)
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, u), wire.buffer(VERTEX, 1, u, 256),
             wire.buffer(FRAGMENT, 0, u, 256), wire.draw(wire.TRIANGLE_STRIP, 0, 4), wire.end())

    def mix(a, b):
        h = ((a * 2654435761) & 0xffffffff) ^ b
        for _ in range(a & 3):
            h = ((h ^ (h >> 15)) * 0x2c1b3c6d) & 0xffffffff
        return h ^ 2 * (b & 7)   # uint(wave(float(b & 7), 2)): 2 (b & 7) + 0.25, truncated

    # x = wave(+-1, 0.5) = -0.25 and 0.75: window columns 24 to 56, all rows.
    img = Image(c.w, c.h, CLEAR)
    for y in range(c.h):
        for x in range(24, 56):
            img[x, y] = ((mix(s, 0) & 255) / 255, (mix(x, s) & 255) / 255, (mix(y, s + 1) & 255) / 255,
                         (255 - 2 * (x & 3)) / 255)
    c.check("color", t, "RGBA8Unorm", img)
    return c


# 6. Indirect command buffers ------------------------------------------------------------------------------------

KS_ICB_WORKER = """
kernel void @FN@(device uint *o [[buffer(0)]], uint t [[thread_position_in_threadgroup]],
                 uint n [[threads_per_threadgroup]]) {
    o[t] = n * 100 + t;
}
"""
KS_ICB_ENCODE_COMPUTE = """
struct Arg { command_buffer cmds [[id(0)]]; compute_pipeline_state pso [[id(1)]]; };
kernel void @FN@(device Arg &a [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    compute_command c(a.cmds, i);
    c.set_compute_pipeline_state(a.pso);
    c.set_kernel_buffer(out + 16 * i, 0);
    c.concurrent_dispatch_threadgroups(uint3(1, 1, 1), uint3(i + 1, 1, 1));
}
"""


def icb_compute_gpu():
    c = Case("modern_icb_compute_gpu", "modern",
             "compute ICB encoded on the GPU: a kernel encodes 4 concurrent dispatches (pipeline, buffer, "
             "threadgroup size i+1) into an ICB, then executeCommandsInBuffer runs them; untouched words keep "
             "their sentinel")
    out = c.buffer(u32s([0xDEADBEEF] * 64))
    arg = c.buffer(length=64)
    wk = c.function(KS_ICB_WORKER, "kernel")
    ek = c.function(KS_ICB_ENCODE_COMPUTE, "kernel")
    c.apple("compute", compute_function=wk, support_indirect_command_buffers=True)
    c.apple("compute", compute_function=ek)
    c.requires("indirect command buffers (compute, GPU-encoded)",
               icb={"commandTypes": "ConcurrentDispatch", "inheritPipelineState": False, "inheritBuffers": False,
                    "maxKernelBufferBindCount": 1, "maxCommandCount": 4, "options": "0"},
               pipeline={"computeFunction": fn_name(c, wk), "supportIndirectCommandBuffers": True},
               argument_buffer={"encoder": f"{fn_name(c, ek)}.newArgumentEncoderWithBufferIndex(0)",
                                "setIndirectCommandBuffer": "icb at id 0",
                                "setComputePipelineState": f"pipeline({fn_name(c, wk)}) at id 1",
                                "buffer": arg},
               encode=["encoder 1: setBuffer(arg, 0), setBuffer(out, 1), useResource(icb, Write), "
                       "dispatchThreads (4,1,1) (4,1,1)",
                       "encoder 2: useResource(out, Write), executeCommandsInBuffer(icb, range 0..4)"])
    wpid = c.compute_pipeline(wk)
    epid = c.compute_pipeline(ek)
    c.commit(wire.cs_begin(), wire.cs_pipeline(epid), wire.cs_buffer(0, arg), wire.cs_buffer(1, out),
             wire.dispatch_threads((4, 1, 1), (4, 1, 1)), wire.cs_end(),
             wire.cs_begin(), wire.cs_pipeline(wpid), wire.cs_use(out, 2), wire.cs_end())
    exp = [0xDEADBEEF] * 64
    for i in range(4):
        for t in range(i + 1):
            exp[16 * i + t] = (i + 1) * 100 + t
    check_u32(c, "out", out, u32s(exp))
    return c


KS_ICB_CPU_WORKER = """
kernel void @FN@(device uint *o [[buffer(0)]], constant uint &base [[buffer(1)]], uint g [[thread_position_in_grid]]) {
    o[g] = base + g * 3;
}
"""


def icb_compute_cpu():
    c = Case("modern_icb_compute_cpu", "modern",
             "compute ICB filled on the CPU (MTLIndirectComputeCommand): 3 commands with their own output "
             "offset, constant buffer and non-uniform grid, executed with executeCommandsInBuffer")
    out = c.buffer(u32s([0xDEADBEEF] * 64))
    bases = c.buffer(b"".join(u32s([b]).ljust(256, b"\0") for b in (1000, 2000, 3000)))
    wk = c.function(KS_ICB_CPU_WORKER, "kernel")
    c.apple("compute", compute_function=wk, support_indirect_command_buffers=True)
    cmds = [(0, 7), (16, 5), (32, 13)]        # (out word offset, threads)
    c.requires("indirect command buffers (compute, CPU-encoded)",
               icb={"commandTypes": "ConcurrentDispatchThreads", "inheritPipelineState": False,
                    "inheritBuffers": False, "maxKernelBufferBindCount": 2, "maxCommandCount": 3},
               pipeline={"computeFunction": fn_name(c, wk), "supportIndirectCommandBuffers": True},
               encode=[f"icb.indirectComputeCommandAtIndex({k}): setComputePipelineState(pipeline); "
                       f"setKernelBuffer(out, offset {4 * off}, index 0); setKernelBuffer(bases, offset {256 * k}, "
                       f"index 1); concurrentDispatchThreads(({n},1,1), threadsPerThreadgroup (8,1,1))"
                       for k, (off, n) in enumerate(cmds)]
               + ["compute encoder: useResource(out, Write), useResource(bases, Read), "
                  "executeCommandsInBuffer(icb, range 0..3)"])
    wpid = c.compute_pipeline(wk)
    c.commit(wire.cs_begin(), wire.cs_pipeline(wpid), wire.cs_use(out, 2), wire.cs_use(bases, 1), wire.cs_end())
    exp = [0xDEADBEEF] * 64
    for k, (off, n) in enumerate(cmds):
        for g in range(n):
            exp[off + g] = 1000 * (k + 1) + 3 * g
    check_u32(c, "out", out, u32s(exp))
    return c


KS_ICB_ENCODE_RENDER = """
struct Arg { command_buffer cmds [[id(0)]]; };
kernel void @FN@(device Arg &a [[buffer(0)]], const device float4 *pos [[buffer(1)]],
                 const device float4 *col [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    render_command c(a.cmds, i);
    c.set_vertex_buffer(pos, 0);
    c.set_fragment_buffer(col + 16 * i, 0);
    c.draw_primitives(primitive_type::triangle, i * 6, 6, 1, 0);
}
"""


def icb_render_gpu():
    c = Case("modern_icb_render_gpu", "modern",
             "render ICB encoded on the GPU: a kernel encodes 3 draws (vertex + fragment buffer, 6-vertex "
             "rectangles) into a 4-command ICB (slot 3 reset = no-op), then executeCommandsInBuffer in a render "
             "pass that inherits the pipeline state")
    t = c.texture(FMT)
    rects = [(4, 4, 28, 28), (36, 4, 60, 28), (12, 20, 52, 60)]
    colors = [PALETTE[0], PALETTE[6], PALETTE[9]]
    vb = c.buffer(C.clip_positions([p for r in rects for p in ref.rect_tris(*r)], c.w, c.h))
    cb = c.buffer(C.colors_block(colors))
    arg = c.buffer(length=64)
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    ek = c.function(KS_ICB_ENCODE_RENDER, "kernel")
    c.apple("render", vertex_function=vs, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            support_indirect_command_buffers=True)
    c.requires("indirect command buffers (render, GPU-encoded)",
               icb={"commandTypes": "Draw", "inheritPipelineState": True, "inheritBuffers": False,
                    "maxVertexBufferBindCount": 1, "maxFragmentBufferBindCount": 1, "maxCommandCount": 4},
               pipeline={"vertexFunction": fn_name(c, vs), "fragmentFunction": fn_name(c, fs),
                         "colorAttachments[0].pixelFormat": FMT, "supportIndirectCommandBuffers": True},
               argument_buffer={"encoder": f"{fn_name(c, ek)}.newArgumentEncoderWithBufferIndex(0)",
                                "setIndirectCommandBuffer": "icb at id 0", "buffer": arg},
               encode=["blit: resetCommandsInBuffer(icb, range 0..4)",
                       "compute: setBuffer(arg,0), setBuffer(positions,1), setBuffer(colors,2), useResource(icb, "
                       "Write), dispatchThreads (3,1,1) (3,1,1)",
                       "render pass (clear to (0,0,0,1)): setRenderPipelineState(pipeline), useResource(positions, "
                       "Read, stages Vertex), useResource(colors, Read, stages Fragment), "
                       "executeCommandsInBuffer(icb, range 0..4)"])
    pid = c.pipeline(vs, fs, [FMT])
    epid = c.compute_pipeline(ek)
    c.commit(wire.cs_begin(), wire.cs_pipeline(epid), wire.cs_buffer(0, arg), wire.cs_buffer(1, vb),
             wire.cs_buffer(2, cb), wire.dispatch_threads((3, 1, 1), (3, 1, 1)), wire.cs_end())
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.use(vb, 1), wire.use(cb, 1), wire.end())
    img = Image(c.w, c.h, CLEAR)
    for r, col in zip(rects, colors):
        ref.fill_rect(img, *r, col)
    c.check("color", t, FMT, img)
    return c


# 7. Tessellation ------------------------------------------------------------------------------------------------

KS_TESS_QUAD = """
kernel void @FN@(device MTLQuadTessellationFactorsHalf *f [[buffer(0)]], const device float *lv [[buffer(1)]],
                 uint p [[thread_position_in_grid]]) {
    half l = half(lv[p]);
    for (int e = 0; e < 4; e++) f[p].edgeTessellationFactor[e] = l;
    f[p].insideTessellationFactor[0] = l;
    f[p].insideTessellationFactor[1] = l;
}
"""
KS_TESS_TRI = """
kernel void @FN@(device MTLTriangleTessellationFactorsHalf *f [[buffer(0)]], const device float *lv [[buffer(1)]],
                 uint p [[thread_position_in_grid]]) {
    half l = half(lv[p]);
    for (int e = 0; e < 3; e++) f[p].edgeTessellationFactor[e] = l;
    f[p].insideTessellationFactor = l;
}
"""
VS_TESS_QUAD = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
[[patch(quad, 4)]] vertex V @FN@(uint pid [[patch_id]], float2 uv [[position_in_patch]],
                                 const device float4 *r [[buffer(0)]], const device float4 *col [[buffer(1)]]) {
    float4 b = r[pid];   // x0, y0, width, height in pixels
    float x = b.x + uv.x * b.z;
    float y = b.y + uv.y * b.w + 32.0f * uv.x * (1.0f - uv.x);
    V o; o.pos = float4(x / 32.0f - 1.0f, 1.0f - y / 32.0f, 0.0f, 1.0f); o.color = col[pid]; return o;
}
"""
VS_TESS_TRI = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
[[patch(triangle, 3)]] vertex V @FN@(uint pid [[patch_id]], float3 bc [[position_in_patch]],
                                     const device float4 *r [[buffer(0)]], const device float4 *col [[buffer(1)]]) {
    float4 b = r[pid];   // x0, y0, width, height: P0 = (x0, y0), P1 = (x0 + w, y0), P2 = (x0 + w/2, y0 + h)
    float x = b.x + bc.y * b.z + bc.z * 0.5f * b.z;
    float y = b.y + bc.z * b.w - 16.0f * bc.x * bc.y;
    V o; o.pos = float4(x / 32.0f - 1.0f, 1.0f - y / 32.0f, 0.0f, 1.0f); o.color = col[pid]; return o;
}
"""
FS_TESS = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.color; }
"""
TESS_LEVELS = [1, 2, 3, 4]
TESS_COLORS = [PALETTE[0], PALETTE[6], PALETTE[9], PALETTE[3]]


def tess_quad_poly(x0, y0, w, h, n):
    bump = lambda u: 32 * u * (1 - u)
    us = [Fr(k, n) for k in range(n + 1)]
    top = [(x0 + u * w, y0 + bump(u)) for u in us]
    bottom = [(x0 + u * w, y0 + h + bump(u)) for u in reversed(us)]
    return top + bottom


def tess_tri_poly(x0, y0, w, h, n):
    # edge P0-P1 (bc.z = 0, bc.x = 1 - t, bc.y = t) bulges up by 16 t (1 - t); the other edges are straight
    top = [(x0 + Fr(k, n) * w, y0 - 16 * Fr(k, n) * (1 - Fr(k, n))) for k in range(n + 1)]
    return top + [(x0 + Fr(w, 2), y0 + h)]


def _tess_case(name, domain):
    quad = domain == "quad"
    c = Case(name, "modern",
             f"tessellation, {domain} domain, integer partitioning, per-patch factors {TESS_LEVELS} written by a "
             f"tess-factor kernel on the wire (checked bit-exact); the post-tessellation vertex function bends "
             f"each patch with a bump so the outline is the polyline through the k/N edge vertices; flat colour "
             f"per patch. Pixel centres within 1/16 px of an outline are don't care (tessellator positions)")
    t = c.texture(FMT)
    lv = c.buffer(f32s([float(v) for v in TESS_LEVELS]))
    stride = 12 if quad else 8
    factors = c.buffer(bytes(stride * 4))
    kpid = c.compute_pipeline(c.function(KS_TESS_QUAD if quad else KS_TESS_TRI, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(kpid), wire.cs_buffer(0, factors), wire.cs_buffer(1, lv),
             wire.dispatch_threads((4, 1, 1), (4, 1, 1)), wire.cs_end())
    per = 6 if quad else 4
    check_u16(c, "factors", factors, f16s([float(l) for l in TESS_LEVELS for _ in range(per)]))
    if quad:
        rects = [(4 + 32 * (k % 2), 2 + 32 * (k // 2), 24, 16) for k in range(4)]
    else:
        rects = [(4 + 32 * (k % 2), 5 + 32 * (k // 2), 24, 24) for k in range(4)]
    rb = c.buffer(float4s([tuple(float(v) for v in r) for r in rects]))
    cb = c.buffer(float4s(TESS_COLORS))
    vs = c.function(VS_TESS_QUAD if quad else VS_TESS_TRI, "vertex")
    fs = c.function(FS_TESS, "fragment")
    tess = dict(max_tessellation_factor=16, tessellation_partition_mode="Integer",
                tessellation_factor_step_function="PerPatch", tessellation_output_winding_order="Clockwise",
                tessellation_control_point_index_type="None", tessellation_factor_format="Half",
                tessellation_factor_scale_enabled=False)
    # RPS_NEW's tessellation block (request 19, mtlvk conn/tess.rs) carries the two non-default fields (Metal's
    # defaults are Pow2 partitioning and a Constant factor step); the Apple script entry gets the same fields.
    pid = c.pipeline(vs, fs, [FMT], tess=tess)
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.tess_factor_buffer(factors, 0, 0),
             wire.buffer(VERTEX, 0, rb), wire.buffer(VERTEX, 1, cb),
             wire.draw_patches(4 if quad else 3, 0, 4, 0, 0, 1, 0), wire.end())
    img = Image(c.w, c.h, CLEAR)
    for r, n, col in zip(rects, TESS_LEVELS, TESS_COLORS):
        fill_polygon(img, (tess_quad_poly if quad else tess_tri_poly)(*r, n), col)
    c.check("color", t, FMT, img)
    return c


def tess_quad():
    return _tess_case("modern_tess_quad_integer", "quad")


def tess_triangle():
    return _tess_case("modern_tess_triangle_integer", "triangle")


# Tessellation state variants. Each keeps the bent-patch picture of _tess_case and changes one piece of the
# tessellation state (partitioning, factor scale or clamp, step function, patch range); the outline is the polyline
# through the outer-edge vertices the fixed-function tessellator places (tess_edges, the D3D11 reference algorithm
# in 16.16 fixed point), so a wrong partition, factor, clamp or factor address changes pixels.

VS_TESS_QUAD_INST = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
[[patch(quad, 4)]] vertex V @FN@(uint pid [[patch_id]], uint iid [[instance_id]], float2 uv [[position_in_patch]],
                                 const device float4 *r [[buffer(0)]], const device float4 *col [[buffer(1)]]) {
    uint k = pid + 2 * iid;
    float4 b = r[k];
    float x = b.x + uv.x * b.z;
    float y = b.y + uv.y * b.w + 32.0f * uv.x * (1.0f - uv.x);
    V o; o.pos = float4(x / 32.0f - 1.0f, 1.0f - y / 32.0f, 0.0f, 1.0f); o.color = col[k]; return o;
}
"""


def tess_quad_outline(x0, y0, w, h, us):
    bump = lambda u: 32 * u * (1 - u)
    return [(x0 + u * w, y0 + bump(u)) for u in us] + [(x0 + u * w, y0 + h + bump(u)) for u in reversed(us)]


def tess_tri_outline(x0, y0, w, h, ts):
    return [(x0 + t * w, y0 - 16 * t * (1 - t)) for t in ts] + [(x0 + Fr(w, 2), y0 + h)]


def _tess_variant(name, domain, what, levels, partition="Integer", step="PerPatch", max_factor=16, scale=None,
                  start=0, count=4, instances=1, base_instance=0, drawn=None):
    """`levels` are the factor records in the factor buffer (all edges and insides of a record equal); `drawn`
    maps each of the four picture slots to the factor record the hardware should use for it (None: not drawn).
    With instances == 2 the draw is patches 0..1 twice and the factor buffer's instance stride is two records."""
    quad = domain == "quad"
    c = Case(name, "modern",
             f"tessellation, {domain} domain: {what}. Picture as modern_tess_{domain}_integer: the outline is the "
             f"polyline through the outer-edge vertices of the {partition} partitioning (reference tessellator, "
             f"16.16 fixed point); pixel centres within 1/16 px of an outline are don't care")
    t = c.texture(FMT)
    lv = c.buffer(f32s([float(v) for v in levels]))
    rec = 12 if quad else 8
    factors = c.buffer(bytes(rec * len(levels)))
    kpid = c.compute_pipeline(c.function(KS_TESS_QUAD if quad else KS_TESS_TRI, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(kpid), wire.cs_buffer(0, factors), wire.cs_buffer(1, lv),
             wire.dispatch_threads((len(levels), 1, 1), (len(levels), 1, 1)), wire.cs_end())
    per = 6 if quad else 4
    check_u16(c, "factors", factors, f16s([float(l) for l in levels for _ in range(per)]))
    if quad:
        rects = [(4 + 32 * (k % 2), 2 + 32 * (k // 2), 24, 16) for k in range(4)]
    else:
        rects = [(4 + 32 * (k % 2), 5 + 32 * (k // 2), 24, 24) for k in range(4)]
    rb = c.buffer(float4s([tuple(float(v) for v in r) for r in rects]))
    cb = c.buffer(float4s(TESS_COLORS))
    vs = c.function(VS_TESS_QUAD_INST if instances > 1 or base_instance else (VS_TESS_QUAD if quad else VS_TESS_TRI), "vertex")
    fs = c.function(FS_TESS, "fragment")
    tess = dict(max_tessellation_factor=max_factor, tessellation_partition_mode=partition,
                tessellation_factor_step_function=step, tessellation_output_winding_order="Clockwise",
                tessellation_control_point_index_type="None", tessellation_factor_format="Half",
                tessellation_factor_scale_enabled=scale is not None)
    pid = c.pipeline(vs, fs, [FMT], tess=tess)
    cmds = [target_pass(t, 64, 64), wire.pipeline(pid),
            wire.tess_factor_buffer(factors, 0, 2 * rec if instances > 1 else 0),
            wire.buffer(VERTEX, 0, rb), wire.buffer(VERTEX, 1, cb)]
    if scale is not None:
        cmds.append(wire.tess_factor_scale(float(scale)))
    cmds += [wire.draw_patches(4 if quad else 3, start, count, instances=instances, base_instance=base_instance),
             wire.end()]
    c.commit(*cmds)
    img = Image(c.w, c.h, CLEAR)
    for r, k, col in zip(rects, drawn, TESS_COLORS):
        if k is None:
            continue
        ps = tess_edges.edge_points(Fr(levels[k]), partition, max_factor, 1 if scale is None else Fr(scale))
        fill_polygon(img, (tess_quad_outline if quad else tess_tri_outline)(*r, ps), col)
    c.check("color", t, FMT, img)
    return c


TESS_FRACTIONAL = [1.5, 2.5, 3.25, 4.75]


def tess_quad_pow2():
    return _tess_variant("modern_tess_quad_pow2", "quad", "Pow2 partitioning, factors 1, 3, 5, 6 (rounded up to "
                         "1, 4, 8, 8)", [1, 3, 5, 6], "Pow2", drawn=[0, 1, 2, 3])


def tess_quad_fractional_odd():
    return _tess_variant("modern_tess_quad_fractional_odd", "quad", f"FractionalOdd partitioning, factors "
                         f"{TESS_FRACTIONAL}", TESS_FRACTIONAL, "FractionalOdd", drawn=[0, 1, 2, 3])


def tess_quad_fractional_even():
    return _tess_variant("modern_tess_quad_fractional_even", "quad", f"FractionalEven partitioning, factors "
                         f"{TESS_FRACTIONAL} (1.5 clamps to 2)", TESS_FRACTIONAL, "FractionalEven",
                         drawn=[0, 1, 2, 3])


def tess_triangle_fractional_odd():
    return _tess_variant("modern_tess_triangle_fractional_odd", "triangle", f"FractionalOdd partitioning, factors "
                         f"{TESS_FRACTIONAL}", TESS_FRACTIONAL, "FractionalOdd", drawn=[0, 1, 2, 3])


def tess_triangle_fractional_even():
    return _tess_variant("modern_tess_triangle_fractional_even", "triangle", f"FractionalEven partitioning, "
                         f"factors {TESS_FRACTIONAL} (1.5 clamps to 2)", TESS_FRACTIONAL, "FractionalEven",
                         drawn=[0, 1, 2, 3])


def tess_quad_factor_scale():
    return _tess_variant("modern_tess_quad_factor_scale", "quad", "tessellationFactorScaleEnabled with "
                         "setTessellationFactorScale(2): factors 1, 2, 3, 4 become 2, 4, 6, 8", [1, 2, 3, 4],
                         scale=2, drawn=[0, 1, 2, 3])


def tess_quad_max_factor():
    return _tess_variant("modern_tess_quad_max_factor", "quad", "maxTessellationFactor 4: factors 2, 4, 6, 8 "
                         "clamp to 2, 4, 4, 4", [2, 4, 6, 8], max_factor=4, drawn=[0, 1, 2, 3])


def tess_quad_patch_start():
    return _tess_variant("modern_tess_quad_patch_start", "quad", "drawPatches with patchStart 1 and count 3: "
                         "patch_id and the factor record are the absolute patch index; slot 0 stays clear",
                         [1, 2, 3, 4], start=1, count=3, drawn=[None, 1, 2, 3])


def tess_quad_constant_step():
    return _tess_variant("modern_tess_quad_constant_step", "quad", "MTLTessellationFactorStepFunctionConstant: "
                         "every patch uses factor record 0 (3)", [3, 1, 2, 4], step="Constant",
                         drawn=[0, 0, 0, 0])


def tess_quad_instanced():
    return _tess_variant("modern_tess_quad_instanced", "quad", "two instances of patches 0..1 with "
                         "PerPatchAndPerInstance factors (instance stride two records); the vertex function places "
                         "patch + 2 * instance_id", [1, 2, 3, 4], step="PerPatchAndPerInstance", count=2,
                         instances=2, drawn=[0, 1, 2, 3])


VS_TESS_STAGE_IN = """
struct CP { float2 p [[attribute(0)]]; };
struct In { patch_control_point<CP> cp; float4 color [[attribute(1)]]; };
struct V { float4 pos [[position]]; float4 color [[flat]]; };
[[patch(quad, 4)]] vertex V @FN@(In in [[stage_in]], float2 uv [[position_in_patch]]) {
    float2 a = mix(in.cp[0].p, in.cp[1].p, uv.x);
    float2 b = mix(in.cp[3].p, in.cp[2].p, uv.x);
    float2 q = mix(a, b, uv.y);
    q.y += 32.0f * uv.x * (1.0f - uv.x);
    V o; o.pos = float4(q.x / 32.0f - 1.0f, 1.0f - q.y / 32.0f, 0.0f, 1.0f); o.color = in.color; return o;
}
"""


def tess_quad_stage_in():
    """[[stage_in]] control points (PerPatchControlPoint) and per-patch colour (PerPatch) through a vertex
    descriptor: the picture of modern_tess_quad_integer, with the corners and colours fetched by patch ID."""
    c = Case("modern_tess_quad_stage_in", "modern",
             "tessellation, quad domain: the post-tessellation vertex function reads its four corners as "
             "[[stage_in]] patch_control_point (vertex descriptor layout 0, PerPatchControlPoint, Float2) and "
             "its flat colour per patch (layout 1, PerPatch, Float4); integer factors 1..4 per patch, same "
             "bent outline as modern_tess_quad_integer; pixel centres within 1/16 px of an outline are don't care")
    t = c.texture(FMT)
    levels = [1, 2, 3, 4]
    lv = c.buffer(f32s([float(v) for v in levels]))
    factors = c.buffer(bytes(12 * 4))
    kpid = c.compute_pipeline(c.function(KS_TESS_QUAD, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(kpid), wire.cs_buffer(0, factors), wire.cs_buffer(1, lv),
             wire.dispatch_threads((4, 1, 1), (4, 1, 1)), wire.cs_end())
    check_u16(c, "factors", factors, f16s([float(l) for l in levels for _ in range(6)]))
    rects = [(4 + 32 * (k % 2), 2 + 32 * (k // 2), 24, 16) for k in range(4)]
    corners = []
    for x0, y0, w, h in rects:
        corners += [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
    cpb = c.buffer(f32s([float(v) for p in corners for v in p]))
    cb = c.buffer(float4s(TESS_COLORS))
    vs = c.function(VS_TESS_STAGE_IN, "vertex")
    fs = c.function(FS_TESS, "fragment")
    vd = C.VertexDescriptor([(0, 8, 4, 1), (1, 16, 3, 1)], [(0, "Float2", 0, 0), (1, "Float4", 0, 1)])
    tess = dict(max_tessellation_factor=16, tessellation_partition_mode="Integer",
                tessellation_factor_step_function="PerPatch", tessellation_output_winding_order="Clockwise",
                tessellation_control_point_index_type="None", tessellation_factor_format="Half",
                tessellation_factor_scale_enabled=False)
    pid = c.pipeline(vs, fs, [FMT], vd=vd, tess=tess)
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.tess_factor_buffer(factors, 0, 0),
             wire.buffer(VERTEX, 0, cpb), wire.buffer(VERTEX, 1, cb), wire.draw_patches(4, 0, 4), wire.end())
    img = Image(c.w, c.h, CLEAR)
    for r, n, col in zip(rects, levels, TESS_COLORS):
        fill_polygon(img, tess_quad_outline(*r, tess_edges.edge_points(n, "Integer")), col)
    c.check("color", t, FMT, img)
    return c


KS_STAGE_IN = """
struct In { float a [[attribute(0)]]; uint b [[attribute(1)]]; half2 c [[attribute(2)]]; ushort2 d [[attribute(3)]]; };
kernel void @FN@(In in [[stage_in]], device uint4 *o [[buffer(4)]], uint2 gid [[thread_position_in_grid]],
                 uint2 grid [[threads_per_grid]]) {
    o[gid.y * grid.x + gid.x] = uint4(as_type<uint>(in.a), in.b, as_type<uint>(in.c), uint(in.d.x) | uint(in.d.y) << 16);
}
"""
STAGE_IN_JUNK = 0xEEEEEEEE


def stage_element(pos, origin, size, rate=1):
    """The element a [[stage_in]] kernel fetches at thread position `pos` along its layout's axis under a stage-in
    region at `origin` of `size` (clamped to its last element), as the runtime and an M3 Max fetch it."""
    q = pos // rate
    return origin + (min(q, size - 1) if size else q)


def stage_spread(n, element, stride, lead=0):
    """`lead` junk bytes, then n elements of `element(e)` bytes each padded with junk to `stride`."""
    out = u32(STAGE_IN_JUNK) * (lead // 4)
    for e in range(n):
        data = element(e)
        out += data + u32(STAGE_IN_JUNK) * ((stride - len(data)) // 4)
    return out


def _stage_a(e):  # buffer 1 (along x): Float at 0, UInt at 4
    return f32s([e * 1.5 + 0.25]) + u32(0xABC00000 | e)


def _stage_c(e):  # buffer 2 (along y): junk word, then Half2 at 4
    return u32(STAGE_IN_JUNK) + f16s([e * 0.5, -e * 0.25])


def _stage_d(e):  # buffer 3 (along x, static stride 8): UShort2 at 0
    return pack("<HH", e * 3 + 1, 1000 - e)


def _stage_want(grid, origin, size):
    out = b""
    for y in range(grid[1]):
        for x in range(grid[0]):
            ex, ey = stage_element(x, origin[0], size[0]), stage_element(y, origin[1], size[1])
            a, c, d = _stage_a(ex), _stage_c(ey), _stage_d(ex)
            out += a[:4] + a[4:8] + c[4:8] + d
    return out


def stage_in_dynamic_stride():
    """A [[stage_in]] kernel whose stage input layouts at buffers 1 (ThreadPositionInGridX) and 2
    (ThreadPositionInGridY) are MTLBufferLayoutStrideDynamic beside a static one (buffer 3, stride 8), under a
    stage-in region at (1, 2) of 5 x 3 over a 6 x 4 grid (positions past the region fetch its last element).
    Dispatch 1 binds buffer 1 at stride 12 (setBuffer:offset:attributeStride:) and buffer 2 as bytes at stride 16
    (setBytes:length:attributeStride:); dispatch 2 moves buffer 1 to its stride-20 copy with
    setBufferOffset:attributeStride: and binds buffer 2 at stride 8; junk between elements everywhere."""
    c = Case("modern_stage_in_dynamic_stride", "modern",
             "compute [[stage_in]] of MTLBufferLayoutStrideDynamic: layouts at buffers 1 (x) and 2 (y) of dynamic "
             "stride beside a static one, region (1,2) 5x3 over a 6x4 grid; dispatch 1 at strides 12 (buffer bind) "
             "and 16 (bytes), dispatch 2 at strides 20 (offset form) and 8; junk between elements")
    si = C.StageInput([(1, wire.STRIDE_DYNAMIC, wire.STEP_GRID_X, 1), (2, wire.STRIDE_DYNAMIC, wire.STEP_GRID_Y, 1),
                       (3, 8, wire.STEP_GRID_X, 1)],
                      [(0, "Float", 0, 1), (1, "UInt", 4, 1), (2, "Half2", 4, 2), (3, "UShort2", 0, 3)])
    kp = c.compute_pipeline(c.function(KS_STAGE_IN, "kernel"), stage_input=si)
    grid, origin, size = (6, 4), (1, 2), (5, 3)
    n = 8
    a12 = stage_spread(n, _stage_a, 12)
    a20 = stage_spread(n, _stage_a, 20)
    ab = c.buffer(a12 + u32(STAGE_IN_JUNK) * 3 + a20)
    b2 = c.buffer(stage_spread(n, _stage_c, 8))
    b3 = c.buffer(stage_spread(n, _stage_d, 8))
    threads = grid[0] * grid[1]
    out = c.buffer(u32(0xA5A5A5A5) * (8 * threads + 4))
    c.commit(wire.cs_begin(), wire.cs_pipeline(kp), wire.stage_in_region((*origin, 0), (*size, 1)),
             wire.cs_buffer_stride(1, ab, 0, 12), wire.cs_bytes_stride(2, stage_spread(n, _stage_c, 16), 16),
             wire.cs_buffer(3, b3), wire.cs_buffer(4, out), wire.dispatch_threads((*grid, 1), (3, 2, 1)),
             wire.cs_buffer_offset_stride(1, len(a12) + 12, 20), wire.cs_buffer_stride(2, b2, 0, 8),
             wire.cs_buffer_offset(4, 16 * threads), wire.dispatch_threads((*grid, 1), (2, 4, 1)), wire.cs_end())
    want = _stage_want(grid, origin, size)
    check_u32(c, "dispatch1", out, want)
    check_u32(c, "dispatch2", out, want + u32(0xA5A5A5A5) * 4, 16 * threads)
    return c


def tess_quad_stage_in_dynamic():
    """modern_tess_quad_stage_in with both layouts of MTLBufferLayoutStrideDynamic: the control points bound at
    stride 12 (setVertexBuffer:offset:attributeStride:) and the colours as bytes at stride 32
    (setVertexBytes:length:attributeStride:), junk between elements, so a dropped stride fetches junk."""
    c = Case("modern_tess_quad_stage_in_dynamic", "modern",
             "tessellation, quad domain, [[stage_in]] of dynamic stride: the post-tessellation vertex function reads "
             "its corners (layout 0, PerPatchControlPoint, Float2) bound at stride 12 and its flat colour per patch "
             "(layout 1, PerPatch, Float4) bound as bytes at stride 32, junk between elements; picture of "
             "modern_tess_quad_stage_in")
    t = c.texture(FMT)
    levels = [1, 2, 3, 4]
    lv = c.buffer(f32s([float(v) for v in levels]))
    factors = c.buffer(bytes(12 * 4))
    kpid = c.compute_pipeline(c.function(KS_TESS_QUAD, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(kpid), wire.cs_buffer(0, factors), wire.cs_buffer(1, lv),
             wire.dispatch_threads((4, 1, 1), (4, 1, 1)), wire.cs_end())
    check_u16(c, "factors", factors, f16s([float(l) for l in levels for _ in range(6)]))
    rects = [(4 + 32 * (k % 2), 2 + 32 * (k // 2), 24, 16) for k in range(4)]
    corners = b""
    for x0, y0, w, h in rects:
        for p in [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]:
            corners += f32s([float(v) for v in p]) + b"\xee" * 4
    colors = b"".join(f32s(list(col)) + b"\xee" * 16 for col in TESS_COLORS)
    cpb = c.buffer(corners)
    vs = c.function(VS_TESS_STAGE_IN, "vertex")
    fs = c.function(FS_TESS, "fragment")
    vd = C.VertexDescriptor([(0, wire.STRIDE_DYNAMIC, 4, 1), (1, wire.STRIDE_DYNAMIC, 3, 1)],
                            [(0, "Float2", 0, 0), (1, "Float4", 0, 1)])
    tess = dict(max_tessellation_factor=16, tessellation_partition_mode="Integer",
                tessellation_factor_step_function="PerPatch", tessellation_output_winding_order="Clockwise",
                tessellation_control_point_index_type="None", tessellation_factor_format="Half",
                tessellation_factor_scale_enabled=False)
    pid = c.pipeline(vs, fs, [FMT], vd=vd, tess=tess)
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.tess_factor_buffer(factors, 0, 0),
             wire.vertex_buffer_stride(0, cpb, 0, 12), wire.vertex_bytes_stride(1, colors, 32),
             wire.draw_patches(4, 0, 4), wire.end())
    img = Image(c.w, c.h, CLEAR)
    for r, n, col in zip(rects, levels, TESS_COLORS):
        fill_polygon(img, tess_quad_outline(*r, tess_edges.edge_points(n, "Integer")), col)
    c.check("color", t, FMT, img)
    return c


def tess_quad_base_instance():
    return _tess_variant("modern_tess_quad_base_instance", "quad", "drawPatches of patches 0..1, one instance with "
                         "baseInstance 1: instance_id is 1, so the vertex function places patch + 2 in slots 2 and 3 "
                         "with PerPatch factor records 0 and 1; slots 0 and 1 stay clear", [3, 4, 1, 1], count=2,
                         base_instance=1, drawn=[None, None, 0, 1])


TESS_VARIANTS = [tess_quad_pow2, tess_quad_fractional_odd, tess_quad_fractional_even,
                 tess_triangle_fractional_odd, tess_triangle_fractional_even, tess_quad_factor_scale,
                 tess_quad_max_factor, tess_quad_patch_start, tess_quad_constant_step, tess_quad_instanced,
                 tess_quad_stage_in, tess_quad_base_instance, tess_quad_stage_in_dynamic]


# 8. Occupancy: 1024 threads at a high register count -------------------------------------------------------------

# A kernel that keeps OCC_VALUES values live per thread, far past the 104 half registers at which G13's static split
# of the register file (agx_occupancy_for_register_count) still gives a core 1024 threads. The chips the native path
# takes allocate registers as threads use them, so a group of 1024 runs whatever the register count, but only a
# driver whose accept record names T1 takes such a recipe (compute.group_threads). Every thread of a group swaps its
# value with the thread at the mirrored local index through threadgroup memory after a barrier: a group that does
# not run whole, or registers that do not hold, give wrong words.
OCC_VALUES = 120
KS_OCCUPANCY = """
static uint occ_values(device const uint *src, uint i, uint l) {
    uint v[%d];
#pragma unroll
    for (uint k = 0; k < %d; k++) v[k] = src[(i * 7 + k * 13) & 4095] * (k + 1) + l;
#pragma unroll
    for (uint r = 0; r < 4; r++) {
#pragma unroll
        for (uint k = 0; k < %d; k++) v[k] = v[k] * 1664525u + v[(k + 17) %% %d] + r;
    }
    uint acc = 0;
#pragma unroll
    for (uint k = 0; k < %d; k++) acc ^= v[k] << (k & 15);
    return acc;
}

kernel void @FN@(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                 uint2 g [[thread_position_in_grid]], uint2 n [[threads_per_grid]],
                 uint l [[thread_index_in_threadgroup]]) {
    threadgroup uint tg[1024];
    uint acc = occ_values(src, g.y * n.x + g.x, l);
    tg[l] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dst[g.y * n.x + g.x] = tg[1023 - l] ^ acc;
}
""" % ((OCC_VALUES,) * 5)


def occ_values(src, n, i, l):
    """One thread's occ_values() (KS_OCCUPANCY) at grid index i, local index l, in 32-bit arithmetic."""
    v = [(src[(i * 7 + k * 13) & 4095] * (k + 1) + l) & 0xFFFFFFFF for k in range(n)]
    for r in range(4):
        for k in range(n):
            v[k] = (v[k] * 1664525 + v[(k + 17) % n] + r) & 0xFFFFFFFF
    acc = 0
    for k in range(n):
        acc ^= (v[k] << (k & 15)) & 0xFFFFFFFF
    return acc


def occupancy_high_registers():
    """2x2 groups of 32x32 threads of a kernel past G13's 1024-thread register count, its pipeline asking for 1024
    threads: every group must run whole. A driver without T1 gets the occupancy bound, and the runtime refuses the
    dispatch by name (ThreadgroupSize); it never runs part of a group."""
    c = Case("modern_occupancy_high_registers", "modern",
             f"compute: a kernel that keeps {OCC_VALUES} values live per thread (well past 104 half registers, G13's "
             "last register count with 1024 threads per core), maxTotalThreadsPerThreadgroup 1024, dispatched as 2x2 "
             "threadgroups of 32x32 threads; each thread swaps its value with the mirrored local index through "
             "threadgroup memory after a barrier; every word checked. A driver whose accept record lacks T1 refuses "
             "by name (the worker bounds the pipeline's threads, the runtime refuses the 1024-thread dispatch)")
    side, group = 64, 32
    src = [((i * 2654435761) ^ 0x9E3779B9) & 0xFFFFFFFF for i in range(4096)]
    total = side * side
    sb = c.buffer(u32s(src))
    out = c.buffer(u32s([0xDEADBEEF] * (total + 8)))
    pid = c.compute_pipeline(c.function(KS_OCCUPANCY, "kernel"), max_total=1024)
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, sb), wire.cs_buffer(1, out),
             wire.dispatch_threadgroups((side // group, side // group, 1), (group, group, 1)), wire.cs_end())
    local = [x % group + group * (y % group) for y in range(side) for x in range(side)]
    values = [occ_values(src, OCC_VALUES, i, local[i]) for i in range(total)]
    want = []
    for i in range(total):
        x, y = i % side, i // side
        m = group * group - 1 - local[i]
        partner = (y // group * group + m // group) * side + x // group * group + m % group
        want.append(values[partner] ^ values[i])
    check_u32(c, "dst", out, u32s(want + [0xDEADBEEF] * 8))
    return c


# 9. Constant tables indexed at run time: an ETC2 decode kernel -------------------------------------------------
#
# The iOS simulator decodes an ETC2 upload (MTLSimBlitCommandEncoder copyFromBuffer:...toTexture:) with a compute
# kernel of its own, and its constant tables are indexed by block bits, so Apple's compiler reads their address
# through a literal address uniform range (kind 9). This kernel is written here from the Khronos Data Format
# Specification's ETC2 section (cases/textures_util.py etc2_rgb8_decode is the reference): one thread per texel,
# packed RGBA8 out. Its two tables are byte arrays in constant memory indexed by the codeword, the pixel index and
# the distance bits. Measured (x86 metal-27B47 through oncc, g15s g16g g17p g17s alike): kind 9 at u8, its literal
# the two tables (24 bytes) and 8 bytes that a kind-6 range at u12 also loads.

ETC2_BW = 8   # blocks per row

KS_ETC2_DECODE = """
constant uchar ETC2_MODIFIERS[8][2] = {{2, 8}, {5, 17}, {9, 29}, {13, 42}, {18, 60}, {24, 80}, {33, 106}, {47, 183}};
constant uchar ETC2_DISTANCES[8] = {3, 6, 11, 16, 23, 32, 41, 64};

static int etc2_s3(uint v) { return int(v) - int((v & 4u) << 1); }   // 3-bit two's complement
static int etc2_ext(uint v, uint n) { return int(v << (8u - n) | v >> (2u * n - 8u)); }

kernel void @FN@(const device uchar *blocks [[buffer(0)]], device uint *texels [[buffer(1)]],
                 uint2 t [[thread_position_in_grid]]) {
    const device uchar *s = blocks + 8u * ((t.y / 4u) * $BW + t.x / 4u);
    uint hi = uint(s[0]) << 24 | uint(s[1]) << 16 | uint(s[2]) << 8 | uint(s[3]);   // block bits 63..32
    uint lo = uint(s[4]) << 24 | uint(s[5]) << 16 | uint(s[6]) << 8 | uint(s[7]);   // block bits 31..0
    uint x = t.x % 4u, y = t.y % 4u, k = 4u * x + y;
    uint idx = ((lo >> (k + 16u)) & 1u) << 1 | ((lo >> k) & 1u);
    bool diff = (hi & 2u) != 0u;
    int r = int(hi >> 27), g = int((hi >> 19) & 31u), b = int((hi >> 11) & 31u);
    int dr = etc2_s3((hi >> 24) & 7u), dg = etc2_s3((hi >> 16) & 7u), db = etc2_s3((hi >> 8) & 7u);
    int3 c;
    if (diff && (r + dr < 0 || r + dr > 31)) {
        // T mode: paint colours base 1, base 2 + d, base 2, base 2 - d
        int3 c1 = int3(uint3(((hi >> 25) & 12u) | ((hi >> 24) & 3u), (hi >> 20) & 15u, (hi >> 16) & 15u) * 17u);
        int3 c2 = int3(uint3((hi >> 12) & 15u, (hi >> 8) & 15u, (hi >> 4) & 15u) * 17u);
        int d = int(ETC2_DISTANCES[((hi >> 1) & 6u) | (hi & 1u)]);
        c = idx == 0u ? c1 : c2 + (idx == 1u ? d : idx == 3u ? -d : 0);
    } else if (diff && (g + dg < 0 || g + dg > 31)) {
        // H mode: base 1 + d, base 1 - d, base 2 + d, base 2 - d; the distance index's low bit is base 1 >= base 2
        uint3 c1 = uint3((hi >> 27) & 15u, ((hi >> 23) & 14u) | ((hi >> 20) & 1u), ((hi >> 16) & 8u) | ((hi >> 15) & 7u));
        uint3 c2 = uint3((hi >> 11) & 15u, (hi >> 7) & 15u, (hi >> 3) & 15u);
        uint order = (c1.r << 8 | c1.g << 4 | c1.b) >= (c2.r << 8 | c2.g << 4 | c2.b) ? 1u : 0u;
        int d = int(ETC2_DISTANCES[(hi & 4u) | (hi & 1u) << 1 | order]);
        c = int3((idx < 2u ? c1 : c2) * 17u) + ((idx & 1u) != 0u ? -d : d);
    } else if (diff && (b + db < 0 || b + db > 31)) {
        // planar mode: (x (H - O) + y (V - O) + 4 O + 2) >> 2
        int3 o = int3(etc2_ext((hi >> 25) & 63u, 6u), etc2_ext(((hi >> 18) & 64u) | ((hi >> 17) & 63u), 7u),
                      etc2_ext(((hi >> 11) & 32u) | ((hi >> 8) & 24u) | ((hi >> 7) & 7u), 6u));
        int3 h = int3(etc2_ext(((hi >> 1) & 62u) | (hi & 1u), 6u), etc2_ext(lo >> 25, 7u),
                      etc2_ext((lo >> 19) & 63u, 6u));
        int3 v = int3(etc2_ext((lo >> 13) & 63u, 6u), etc2_ext((lo >> 6) & 127u, 7u), etc2_ext(lo & 63u, 6u));
        c = (int(x) * (h - o) + int(y) * (v - o) + 4 * o + 2) >> 2;
    } else {
        // individual or differential: base colour of the pixel's subblock + modifier of its codeword's row
        bool second = ((hi & 1u) != 0u ? y : x) >= 2u;
        int3 base;
        if (diff) {
            uint3 v = uint3(int3(r, g, b) + (second ? int3(dr, dg, db) : int3(0)));
            base = int3(v << 3 | v >> 2);
        } else {
            uint sh = second ? 24u : 28u;
            base = int3(uint3((hi >> sh) & 15u, (hi >> (sh - 8u)) & 15u, (hi >> (sh - 16u)) & 15u) * 17u);
        }
        int m = int(ETC2_MODIFIERS[(hi >> (second ? 2u : 5u)) & 7u][idx & 1u]);
        c = base + ((idx & 2u) != 0u ? -m : m);
    }
    c = clamp(c, 0, 255);
    texels[t.y * (4u * $BW) + t.x] = uint(c.r) | uint(c.g) << 8 | uint(c.b) << 16 | 0xff000000u;
}
""".replace("$BW", f"{ETC2_BW}u")


def _etc2_idx(i):
    """Pixel indices with every value 0..3 in each 2x4 and each 4x2 half of the block, shifted by i."""
    return {(x, y): (x + 2 * y + i) % 4 for x in range(4) for y in range(4)}


def etc2_kernel_blocks():
    """[(mode, block)] in rows of ETC2_BW: one row per mode. Individual and differential rows use every modifier
    row twice and both flips, the T and H rows every distance index once, all four pixel indices in every block or
    half; colours at 0 and 255 and large modifiers or distances make results clamp both ways. Both ways of leaving
    0..31 select T (R + dR), H (G + dG) and planar (B + dB); differential blocks sit at R + dR = 0, G + dG = 0 and
    31, B + dB = 31; one H block has equal colours (order bit 1); planar blocks clamp high and low."""
    rows = [
        [U.etc2_rgb_block(False, c1, c2, t1, t2, flip, _etc2_idx(i))[0] for i, (c1, c2, t1, t2, flip) in enumerate([
            ((0, 0, 0), (15, 15, 15), 0, 1, 0), ((8, 2, 12), (15, 0, 5), 2, 3, 1),
            ((1, 14, 7), (6, 6, 6), 4, 5, 0), ((3, 9, 13), (10, 4, 1), 6, 7, 1),
            ((15, 7, 0), (0, 8, 15), 7, 6, 0), ((12, 5, 9), (2, 11, 14), 5, 4, 1),
            ((4, 13, 2), (9, 1, 6), 3, 2, 0), ((7, 7, 7), (11, 3, 8), 1, 0, 1)])],
        [U.etc2_rgb_block(True, c1, d, t1, t2, flip, _etc2_idx(i))[0] for i, (c1, d, t1, t2, flip) in enumerate([
            ((0, 0, 0), (3, 3, 3), 0, 1, 0), ((31, 31, 31), (-4, -4, -4), 2, 3, 1),
            ((20, 10, 3), (-3, 2, 3), 4, 5, 0), ((31, 0, 16), (0, 3, -4), 6, 7, 1),
            ((4, 28, 12), (-4, 3, -1), 7, 6, 0), ((27, 4, 31), (3, -4, 0), 5, 4, 1),
            ((15, 16, 17), (1, -1, 2), 3, 2, 0), ((9, 22, 5), (2, 1, -2), 1, 0, 1)])],
        [U.etc2_t_block(c1, c2, i, _etc2_idx(i)) for i, (c1, c2) in enumerate([
            ((15, 0, 8), (15, 15, 15)), ((0, 15, 3), (0, 0, 0)), ((9, 4, 12), (7, 8, 9)), ((6, 11, 1), (14, 1, 5)),
            ((11, 2, 14), (12, 6, 0)), ((13, 7, 7), (2, 13, 10)), ((3, 10, 5), (5, 14, 2)), ((1, 5, 9), (8, 3, 13))])],
        [U.etc2_h_block(c1, c2, i, _etc2_idx(i)) for i, (c1, c2) in enumerate([
            ((0, 0, 0), (15, 15, 15)), ((15, 15, 15), (0, 0, 0)), ((4, 9, 2), (5, 0, 0)), ((7, 7, 7), (7, 7, 7)),
            ((10, 3, 14), (10, 4, 0)), ((12, 8, 6), (12, 8, 5)), ((1, 14, 9), (13, 2, 11)),
            ((14, 6, 13), (3, 12, 1))])],
        [U.etc2_planar_block(o, h, v) for o, h, v in [
            ((0, 0, 0), (63, 127, 63), (63, 127, 63)), ((63, 127, 63), (0, 0, 0), (0, 0, 0)),
            ((32, 64, 32), (32, 64, 32), (32, 64, 32)), ((10, 100, 50), (40, 20, 5), (60, 120, 30)),
            ((55, 3, 17), (7, 90, 62), (25, 44, 1)), ((1, 126, 33), (62, 1, 12), (30, 77, 48)),
            ((21, 42, 63), (63, 85, 0), (0, 127, 21)), ((44, 66, 8), (12, 111, 39), (51, 9, 60))]],
    ]
    out = []
    for mode, row in zip(("individual", "differential", "T", "H", "planar"), rows):
        for block in row:
            if U.etc2_rgb8_decode(block)[0] != mode:
                raise ValueError(f"ETC2 block {block.hex()} is not {mode} mode")
            out.append((mode, block))
    return out


def etc2_kernel_texels(blocks):
    """The kernel's output: packed RGBA8 (r in the low byte, a = 255) of each texel, rows of 4 * ETC2_BW."""
    decoded = [U.etc2_rgb8_decode(b)[1] for _, b in blocks]
    w, h = 4 * ETC2_BW, 4 * len(blocks) // ETC2_BW
    out = []
    for y in range(h):
        for x in range(w):
            r, g, b = decoded[(y // 4) * ETC2_BW + x // 4][x % 4, y % 4]
            out.append(r | g << 8 | b << 16 | 0xFF << 24)
    return out


def etc2_decode_kernel():
    """ETC2_RGB8 decoded by a compute kernel, one thread per texel, checked bit exact."""
    blocks = etc2_kernel_blocks()
    modes = {}
    for mode, _ in blocks:
        modes[mode] = modes.get(mode, 0) + 1
    c = Case("modern_etc2_decode_kernel", "modern",
             f"ETC2_RGB8 decoded by a compute kernel (one thread per texel, packed RGBA8 into a buffer), bit exact: "
             f"{len(blocks)} blocks, " + ", ".join(f"{n} {m}" for m, n in modes.items()) + "; every modifier row "
             "and distance index, both flips, clamping both ways, both ways into T, H and planar. The modifier and "
             "distance tables are constant byte arrays indexed by block bits: Apple's compiler reads their address "
             "through a literal address uniform range (kind 9), as in the simulator's own ETC2 upload kernel")
    data = b"".join(b for _, b in blocks)
    texels = etc2_kernel_texels(blocks)
    w, h = 4 * ETC2_BW, 4 * len(blocks) // ETC2_BW
    src = c.buffer(data)
    out = c.buffer(u32s([0xA5A5A5A5] * len(texels)))
    pid = c.compute_pipeline(c.function(KS_ETC2_DECODE, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, src), wire.cs_buffer(1, out),
             wire.dispatch_threads((w, h, 1), (16, 4, 1)), wire.cs_end())
    check_u32(c, "texels", out, u32s(texels))
    return c


MODERN_CASES = [atomic64_contended, atomic64_texture, simdgroup_float8x8, simdgroup_half8x8, simdgroup_matmul16,
                bfloat_ops, bfloat_round, sparse_kernel, sparse_fragment, vft_kernel, vft_struct, vft_fragment,
                dylib_kernel, dylib_render, icb_compute_gpu, icb_compute_cpu, icb_render_gpu, tess_quad, tess_triangle, *TESS_VARIANTS,
                stage_in_dynamic_stride, occupancy_high_registers, etc2_decode_kernel]

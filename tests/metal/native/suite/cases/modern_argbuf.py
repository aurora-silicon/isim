"""Modern cases for argument buffers tier 2 and bindless resources, resource heaps, SIMD-group matrices and
bfloat (native AGX lane `argbuf`).

Bindless textures and samplers reach Apple's shaders as MTLResourceIDs written into argument buffers: the native
build replies each texture's and sampler's index in Borealis' Metal heaps (hk_isim_heaps.h). Resources placed in
an MTLHeap are separate allocations on this stack (the shim's VKMTLHeap), and useHeap makes each of them resident
(C_RE_USE / C_CS_USE): the wire of a heap-placed resource is the wire of the same resource made alone, which is
what modern_argbuf_heap_resources sends."""
from struct import pack

from cases.common import *  # noqa: F401,F403
import case as C
import wire

FMT = "BGRA8Unorm"
F32 = wire.spec(wire.FLOAT, 4, 4, 4, tol=1e-6)
U32W = wire.spec(wire.UNSIGNED, 4, 4, 4)


def codes(col):
    return bytes(int(round(v * 255)) for v in col)


def _tex(c, cols, w, h):
    tex = c.texture("RGBA8Unorm", w, h, usage=wire.READ, storage=wire.SHARED)
    c.upload(tex, b"".join(codes(col) for col in cols), w, h)
    return tex


FS_FLAT = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.color; }
"""

VS_BINDLESS = """
struct VArgs {
    device const float4 *pos;   // offset 0
    texture2d<float> tex;       // offset 8
    sampler smp;                // offset 16
};
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], constant VArgs &a [[buffer(1)]]) {
    V o;
    uint2 cell = uint2(iid & 1, iid >> 1);
    o.pos = a.pos[vid] + float4(float(cell.x), -float(cell.y), 0.0, 0.0);
    float2 uv = (float2(cell) + 0.5) * 0.5;
    o.color = (iid & 1) ? a.tex.read(cell) : a.tex.sample(a.smp, uv, level(0));
    return o;
}
"""


def bindless_vertex():
    """The vertex stage reads a texture and a sampler from an argument buffer (sample with an explicit level and
    read), one 2x2 texel per instance."""
    c = Case("modern_argbuf_bindless_vertex", "modern", "bindless texture2d + sampler from a vertex-stage argument "
             "buffer: sample(level 0) and read() per instance")
    t = c.texture(FMT)
    pid = c.pipeline(c.function(VS_BINDLESS, "vertex"), c.function(FS_FLAT, "fragment"), [FMT])
    texels = [PALETTE[6], PALETTE[7], PALETTE[8], PALETTE[9]]       # (0,0) (1,0) (0,1) (1,1)
    tex = _tex(c, texels, 2, 2)
    smp = c.sampler()
    pos = c.buffer(C.clip_positions(ref.rect_tris(4, 4, 28, 28), 64, 64))
    args = c.buffer(bytes(32))
    c.patch(args, 0, pos)
    c.patch(args, 8, tex)
    c.patch(args, 16, smp)
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 1, args), wire.use(pos),
             wire.use(tex, is_texture=True), wire.draw(TRIANGLE, 0, 6, instances=4), wire.end())
    img = Image(64, 64, CLEAR)
    for i, col in enumerate(texels):
        x, y = 32 * (i & 1), 32 * (i >> 1)
        ref.fill_rect(img, x + 4, y + 4, x + 28, y + 28, col)
    c.check("color", t, FMT, img)
    return c


KS_BINDLESS = """
struct KArgs {
    texture2d<float> tex;                  // offset 0
    sampler smp;                           // offset 8
    array<texture2d<float>, 3> more;       // offsets 16, 24, 32
    device float4 *out;                    // offset 40
};
kernel void @FN@(constant KArgs &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float4 v;
    if (i < 4) {
        v = a.tex.read(uint2(i & 1, i >> 1));
    } else if (i < 8) {
        uint j = i - 4;
        v = a.tex.sample(a.smp, (float2(j & 1, j >> 1) + 0.5) * 0.5, level(0));
    } else {
        v = a.more[(i - 8) % 3].read(uint2(0, 0));
    }
    a.out[i] = v;
}
"""


def bindless_compute():
    """A kernel reads a texture, a sampler and an array of three textures from an argument buffer and writes
    through a device pointer from the same argument buffer."""
    c = Case("modern_argbuf_bindless_compute", "modern", "bindless kernel: texture2d read/sample, sampler, "
             "array<texture2d, 3> indexed per thread, output through an argument-buffer pointer")
    texels = [PALETTE[0], PALETTE[6], PALETTE[7], PALETTE[9]]
    tex = _tex(c, texels, 2, 2)
    smp = c.sampler()
    singles = [PALETTE[2], PALETTE[8], PALETTE[11]]
    more = [_tex(c, [col], 1, 1) for col in singles]
    out = c.buffer(bytes(16 * 12))
    args = c.buffer(bytes(48))
    c.patch(args, 0, tex)
    c.patch(args, 8, smp)
    for k, m in enumerate(more):
        c.patch(args, 16 + 8 * k, m)
    c.patch(args, 40, out)
    pid = c.compute_pipeline(c.function(KS_BINDLESS, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, args), wire.cs_use(out, usage=3),
             wire.cs_use(tex, is_texture=True), [wire.cs_use(m, is_texture=True) for m in more],
             wire.dispatch_threads((12, 1, 1), (12, 1, 1)), wire.cs_end())
    want = texels + texels + [singles[k % 3] for k in range(4)]
    c.check_buffer("out", out, 0, b"".join(pack("<4f", *col) for col in want), F32)
    return c


KS_WRITE_ARGS = """
struct Args {
    device const float4 *colors;   // offset 0
    texture2d<float> tex;          // offset 8
    sampler smp;                   // offset 16
};
struct Options { Args option[2]; };
kernel void @FN@(constant Options &o [[buffer(0)]], device Args *dst [[buffer(1)]],
                 constant uint &sel [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        dst->colors = o.option[sel].colors + 1;
        dst->tex = o.option[1 - sel].tex;
        dst->smp = o.option[sel].smp;
    }
}
"""
FS_READ_ARGS = """
struct Args {
    device const float4 *colors;
    texture2d<float> tex;
    sampler smp;
};
fragment float4 @FN@(float4 pos [[position]], constant Args &a [[buffer(0)]]) {
    uint cell = uint(pos.x) / 16;
    if (cell == 0) return a.colors[0];
    if (cell == 1) return a.tex.read(uint2(1, 1));
    return a.tex.sample(a.smp, float2(0.25, 0.25));
}
"""


def gpu_written():
    """A kernel writes an argument buffer (a device pointer with an offset, a texture and a sampler copied from a
    second argument buffer); the next command buffer draws with it."""
    c = Case("modern_argbuf_gpu_written", "modern", "argument buffer written by a kernel (pointer + 16, texture and "
             "sampler handles copied from another argument buffer), then read by a fragment shader")
    t = c.texture(FMT)
    colsets = [[PALETTE[0], PALETTE[1]], [PALETTE[2], PALETTE[3]]]
    colors = [c.buffer(float4s(cs)) for cs in colsets]
    texsets = [[PALETTE[4], PALETTE[5], PALETTE[6], PALETTE[7]], [PALETTE[8], PALETTE[9], PALETTE[10], PALETTE[11]]]
    texs = [_tex(c, ts, 2, 2) for ts in texsets]
    smps = [c.sampler(), c.sampler()]
    opts = c.buffer(bytes(48))
    for k in range(2):
        c.patch(opts, 24 * k, colors[k])
        c.patch(opts, 24 * k + 8, texs[k])
        c.patch(opts, 24 * k + 16, smps[k])
    dst = c.buffer(bytes(32))
    sel = 1
    kid = c.compute_pipeline(c.function(KS_WRITE_ARGS, "kernel"))
    pid = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_READ_ARGS, "fragment"), [FMT])
    pos = c.buffer(C.clip_positions(ref.rect_tris(0, 8, 48, 56), 64, 64))
    c.commit(wire.cs_begin(), wire.cs_pipeline(kid), wire.cs_buffer(0, opts), wire.cs_buffer(1, dst),
             wire.cs_bytes(2, u32(sel)), wire.dispatch_threads((1, 1, 1), (1, 1, 1)), wire.cs_end())
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, dst),
             wire.use(colors[sel]), wire.use(texs[1 - sel], is_texture=True), wire.draw(TRIANGLE, 0, 6), wire.end())
    img = Image(64, 64, CLEAR)
    ts = texsets[1 - sel]
    for i, col in enumerate([colsets[sel][1], ts[3], ts[0]]):
        ref.fill_rect(img, 16 * i, 8, 16 * i + 16, 56, col)
    c.check("color", t, FMT, img)
    return c


FS_HEAP = """
struct HeapArgs {
    array<texture2d<float>, 4> texs;   // offsets 0..24
    device const float4 *colors;       // offset 32
};
fragment float4 @FN@(float4 pos [[position]], constant HeapArgs &a [[buffer(0)]]) {
    uint cell = uint(pos.x) / 8;
    if (cell < 4) return a.texs[cell].read(uint2(0, 0));
    return a.colors[cell - 4];
}
"""


def heap_resources():
    """Four textures and a buffer placed in one MTLHeap (what the shim sends: each made alone, all made resident
    by useHeap), reached through an argument buffer."""
    c = Case("modern_argbuf_heap_resources", "modern", "heap-placed textures and buffer through an argument "
             "buffer, resident via useHeap (per-resource use on the wire)", w=64, h=16)
    t = c.texture(FMT, 64, 16)
    pid = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_HEAP, "fragment"), [FMT])
    cols = [PALETTE[i] for i in (0, 3, 5, 7, 9, 10, 2, 11)]
    texs = [_tex(c, [col], 1, 1) for col in cols[:4]]
    colors = c.buffer(float4s(cols[4:]))
    args = c.buffer(bytes(48))
    for k, x in enumerate(texs):
        c.patch(args, 8 * k, x)
    c.patch(args, 32, colors)
    pb = c.buffer(C.clip_positions(ref.rect_tris(0, 0, 64, 16), 64, 16))
    c.commit(target_pass(t, 64, 16), wire.pipeline(pid), wire.buffer(VERTEX, 0, pb), wire.buffer(FRAGMENT, 0, args),
             [wire.use(x, is_texture=True) for x in texs], wire.use(colors), wire.draw(TRIANGLE, 0, 6), wire.end())
    img = Image(64, 16, CLEAR)
    for i, col in enumerate(cols):
        ref.fill_rect(img, 8 * i, 0, 8 * i + 8, 16, col)
    c.check("color", t, FMT, img)
    return c


KS_MATRIX = """
#include <metal_simdgroup_matrix>
kernel void @FN@(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                 device float *out [[buffer(2)]], uint g [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 ma, mb;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(float(g + 1));
    simdgroup_load(ma, a + 64 * g, 8);
    simdgroup_load(mb, b + 64 * g, 8, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    simdgroup_store(mc, out + 64 * g, 8);
}
"""
KS_MATRIX_HALF = """
#include <metal_simdgroup_matrix>
kernel void @FN@(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]],
                 device float *out [[buffer(2)]]) {
    simdgroup_half8x8 ma, mb;
    simdgroup_float8x8 mc;
    simdgroup_load(ma, a, 8);
    simdgroup_load(mb, b, 8);
    simdgroup_multiply(mc, ma, mb);
    simdgroup_store(mc, out, 8);
}
"""


def _mm(a, b, transpose_b=False):
    """Row-major 8x8 A x B, or A x B^T."""
    at = (lambda k, col: b[8 * col + k]) if transpose_b else (lambda k, col: b[8 * k + col])
    return [sum(a[8 * r + k] * at(k, col) for k in range(8)) for r in range(8) for col in range(8)]


def simdgroup_matrix():
    """simdgroup_float8x8 multiply-accumulate (B loaded transposed, C filled per threadgroup) over two
    threadgroups, and simdgroup_half8x8 inputs multiplied into a float matrix; small integers, exact."""
    c = Case("modern_argbuf_simdgroup_matrix", "modern", "simdgroup_float8x8 multiply_accumulate with a transposed "
             "load (2 threadgroups) and simdgroup_half8x8 x half8x8 -> float8x8, exact integer data")
    a = [((7 * i + 3) % 9) - 4 for i in range(128)]
    b = [((5 * i + 1) % 7) - 3 for i in range(128)]
    out = c.buffer(bytes(4 * 128))
    kid = c.compute_pipeline(c.function(KS_MATRIX, "kernel"))
    ha = [((3 * i + 2) % 5) - 2 for i in range(64)]
    hb = [((i * i + 1) % 7) - 3 for i in range(64)]
    hout = c.buffer(bytes(4 * 64))
    hid = c.compute_pipeline(c.function(KS_MATRIX_HALF, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(kid), wire.cs_buffer(0, c.buffer(pack("<128f", *a))),
             wire.cs_buffer(1, c.buffer(pack("<128f", *b))), wire.cs_buffer(2, out),
             wire.dispatch_threadgroups((2, 1, 1), (32, 1, 1)),
             wire.cs_pipeline(hid), wire.cs_buffer(0, c.buffer(pack("<64e", *ha))),
             wire.cs_buffer(1, c.buffer(pack("<64e", *hb))), wire.cs_buffer(2, hout),
             wire.dispatch_threadgroups((1, 1, 1), (32, 1, 1)), wire.cs_end())
    want = []
    for g in range(2):
        prod = _mm(a[64 * g:64 * g + 64], b[64 * g:64 * g + 64], transpose_b=True)
        want += [v + (g + 1) for v in prod]
    c.check_buffer("float8x8", out, 0, pack("<128f", *want), F32)
    c.check_buffer("half8x8", hout, 0, pack("<64f", *_mm(ha, hb)), F32)
    return c


KS_BFLOAT = """
kernel void @FN@(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                 device bfloat *raw [[buffer(2)]], device const bfloat *other [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {
    bfloat x = bfloat(in[i]);
    bfloat y = x * bfloat(2.0) + other[i];
    raw[i] = y;
    out[i] = float(y) + float(other[i] * x);
}
"""


def _bf16(v):
    bits = pack("<f", v)
    assert bits[:2] == b"\0\0", v  # exactly representable: no rounding involved
    return bits[2:]


def bfloat():
    """bfloat conversion, arithmetic, loads and stores (16 values, all exactly representable in bfloat16 at
    every step)."""
    c = Case("modern_argbuf_bfloat", "modern", "bfloat: float->bfloat, multiply/add in bfloat, bfloat loads and "
             "stores, bfloat->float (values exact in bfloat16)")
    xs = [0.0, 1.0, -1.5, 2.25, 100.0, -0.0078125, 3.0, 0.5, -64.0, 12.5, 7.0, -2.0, 0.25, 48.0, -0.75, 1.125]
    os_ = [0.5, -1.0, 4.0, 0.125, -3.0, 2.0, 0.0, 1.5, 8.0, -0.5, 0.25, 6.0, -12.0, 0.5, 1.0, -2.5]
    ys = [2 * x + o for x, o in zip(xs, os_)]
    outs = [y + o * x for x, o, y in zip(xs, os_, ys)]
    raw = b"".join(_bf16(y) for y in ys)
    for o, x in zip(os_, xs):
        _bf16(o * x)
    inp = c.buffer(pack("<16f", *xs))
    other = c.buffer(b"".join(_bf16(o) for o in os_))
    out = c.buffer(bytes(64))
    rb = c.buffer(bytes(32))
    kid = c.compute_pipeline(c.function(KS_BFLOAT, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(kid), wire.cs_buffer(0, inp), wire.cs_buffer(1, out),
             wire.cs_buffer(2, rb), wire.cs_buffer(3, other), wire.dispatch_threads((16, 1, 1), (16, 1, 1)),
             wire.cs_end())
    c.check_buffer("float", out, 0, pack("<16f", *outs), F32)
    c.check_buffer("bfloat_bits", rb, 0, raw, wire.spec(wire.UNSIGNED, 2, 2, 2))
    return c


KS_ATOMIC64_HEAVY = """
kernel void @FN@(device atomic_ulong *out [[buffer(0)]], const device ulong *in [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    ulong v = in[i];
    atomic_max_explicit(&out[i & 3], v, memory_order_relaxed);
    atomic_min_explicit(&out[4 + (i & 3)], v, memory_order_relaxed);
}
"""


def atomic64_slots():
    """64-bit atomic max/min into eight distinct slots from 1024 threads (values differing only in the high word,
    and only in the low word, so a 32-bit split would be caught)."""
    c = Case("modern_argbuf_atomic64_slots", "modern", "atomic_ulong max/min into 8 slots from 1024 threads, values "
             "differing in the high or the low word only")
    vals = []
    for i in range(1024):
        if i % 2:
            vals.append(((i * 2654435761) & 0xFFFFFFFF) << 32 | 0x5A5A5A5A)
        else:
            vals.append(0x00000007 << 32 | ((i * 40503) & 0xFFFFFFFF))
    out = c.buffer(pack("<8Q", *([0] * 4 + [0xFFFFFFFFFFFFFFFF] * 4)))
    kid = c.compute_pipeline(c.function(KS_ATOMIC64_HEAVY, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(kid), wire.cs_buffer(0, out),
             wire.cs_buffer(1, c.buffer(b"".join(pack("<Q", v) for v in vals))),
             wire.dispatch_threads((1024, 1, 1), (256, 1, 1)), wire.cs_end())
    want = [max(vals[k::4]) for k in range(4)] + [min(vals[k::4]) for k in range(4)]
    c.check_buffer("slots", out, 0, pack("<8Q", *want), U32W)
    return c


KS_COMPARE = """
struct CArgs {
    depth2d<float> d;          // offset 0
    sampler less;              // offset 8
    sampler greater;           // offset 16
    sampler plain;             // offset 24
    device float *out;         // offset 32
};
kernel void @FN@(constant CArgs &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const float refs[4] = {0.25, 0.5, 0.6, 1.0};
    float2 uv = float2((float(i % 4) + 0.5) / 4.0, 0.5);
    float r = refs[i / 4];
    a.out[3 * i] = a.d.sample_compare(a.less, uv, r);
    a.out[3 * i + 1] = a.d.sample_compare(a.greater, uv, r);
    a.out[3 * i + 2] = a.d.sample(a.plain, uv);
}
"""
BANDS = [0.25, 0.5, 0.75, 1.0]
REFS = [0.25, 0.5, 0.6, 1.0]


def compare_samplers():
    """Comparison sampler states from an argument buffer: their compare function must reach the texture unit
    (the runtime keeps it only in its comparison sampler array), and a plain sampler beside them samples."""
    c = Case("modern_argbuf_compare_sampler", "modern", "bindless depth2d sample_compare through Less and Greater "
             "sampler states from an argument buffer, plus a plain sample, 4 depth bands x 4 references")
    d = c.texture("Depth32Float", 4, 1, usage=wire.READ)
    src = c.buffer(b"".join(pack("<f", v) for v in BANDS))
    less, greater, plain = c.sampler(compare="Less"), c.sampler(compare="Greater"), c.sampler()
    out = c.buffer(bytes(4 * 48))
    args = c.buffer(bytes(40))
    for off, r in ((0, d), (8, less), (16, greater), (24, plain), (32, out)):
        c.patch(args, off, r)
    pid = c.compute_pipeline(c.function(KS_COMPARE, "kernel"))
    c.commit(wire.copy_buffer_to_texture(src, 0, 16, 16, (4, 1, 1), d, 0, 0, (0, 0, 0)),
             wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, args), wire.cs_use(out, usage=3),
             wire.cs_use(d, is_texture=True), wire.dispatch_threads((16, 1, 1), (16, 1, 1)), wire.cs_end())
    want = []
    for i in range(16):
        band, r = BANDS[i % 4], REFS[i // 4]
        want += [float(ref.compare("Less", r, band)), float(ref.compare("Greater", r, band)), band]
    c.check_buffer("out", out, 0, pack(f"<{len(want)}f", *want), wire.spec(wire.FLOAT, 4, 4, 4))
    return c


KS_TEX_ATOMIC = """
struct TArgs { texture2d<uint, access::read_write> t; };
kernel void @FN@(constant TArgs &a [[buffer(0)]], const device uint *v [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    uint x = (i * 3) & 7;
    a.t.atomic_fetch_add(uint2(x, 0), v[i]);
    a.t.atomic_fetch_max(uint2(x, 1), v[i]);
}
"""
SHADER_ATOMIC = 0x20  # MTLTextureUsageShaderAtomic


def texture_atomic():
    """32-bit atomics on a read_write texture named by an argument buffer: add on row 0, max on row 1."""
    c = Case("modern_argbuf_texture_atomic", "modern", "bindless texture2d<uint, read_write> from an argument "
             "buffer: atomic_fetch_add (row 0) and atomic_fetch_max (row 1) from 512 threads on an R32Uint 8x2 "
             "texture")
    n = 512
    vals = [(i * 2654435761 + 12345) & 0xffffffff for i in range(n)]
    tex = c.texture("R32Uint", 8, 2, usage=wire.READ | wire.WRITE | SHADER_ATOMIC)
    init = [5, 0xfffffff0, 0, 7, 1, 2, 3, 4] + [0, 1, 0x80000000, 9, 0xfffffffe, 3, 2, 1]
    c.upload(tex, pack("<16I", *init), 8, 2)
    vb = c.buffer(pack(f"<{n}I", *vals))
    args = c.buffer(bytes(8))
    c.patch(args, 0, tex)
    pid = c.compute_pipeline(c.function(KS_TEX_ATOMIC, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, args), wire.cs_buffer(1, vb),
             wire.cs_use(tex, usage=3, is_texture=True), wire.dispatch_threads((n, 1, 1), (64, 1, 1)), wire.cs_end())
    exp = list(init)
    for i, v in enumerate(vals):
        x = (i * 3) & 7
        exp[x] = (exp[x] + v) & 0xffffffff
        exp[8 + x] = max(exp[8 + x], v)
    img = Image(8, 2, None)
    for k, v in enumerate(exp):
        img[k % 8, k // 8] = (v, 0, 0, 1)
    c.check("texels", tex, "R32Uint", img)
    return c


MODERN_CASES = [bindless_vertex, bindless_compute, gpu_written, heap_resources, simdgroup_matrix, bfloat,
                atomic64_slots, compare_samplers, texture_atomic]

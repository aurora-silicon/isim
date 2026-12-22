"""Compute imageblocks: explicit-layout imageblocks of 2- to 32-byte samples at sizes other than 32 by 32, an
imageblock beside threadgroup memory, and block-slice stores (Core Animation's variable blur) into ShaderWrite and
BlockWritesOnly render targets at 32x32, 16x16, 32x16 and 16x32.

The kernels are linux/mtlvk/src/conn/compute.metal's c_ib*, c_ib_tg, c_ib_tgs and c_bw, and the expected values are
compute.rs's imageblock_words, imageblock_tg_words and block_write_texels, computed here exactly. Every dispatch is a
64 by 64 grid of threads in threadgroups the size of the imageblock (setImageblockWidth:height:), as compute.rs
dispatches them. A buffer keeps an 8-word guard band of poison after its words; a texture starts as poison, so a
texel the store skips fails."""
from fractions import Fraction as Fr
from struct import pack

from cases.common import *  # noqa: F401,F403
import wire

N = 64                         # the grid is N by N threads; textures are N by N texels
POISON = 0xDEADBEEF            # compute.rs POISON
GUARD = 8                      # words of poison checked after a buffer's words
BLOCK_WRITES_ONLY = 0x10000    # the usage bit of Core Animation's block-write surfaces (compute.rs)
SW = wire.READ | wire.WRITE | wire.RENDER_TARGET          # ShaderRead | ShaderWrite | RenderTarget
BWO = wire.READ | wire.RENDER_TARGET | BLOCK_WRITES_ONLY   # 0x10005, Core Animation's own usage


def words(v):
    return pack(f"<{len(v)}I", *v)


# explicit-layout imageblocks ------------------------------------------------------------------------------------

IB_STRUCTS = {
    "ib2": "struct IbHalf { half v; };",
    "ib4": "struct IbFloat { float v; };",
    "ib8": "struct IbPair { float2 v; };",
    "ib16": "struct IbMix { half4 c; float d; };",
    "ib32": "struct IbWide { float4 a; float4 b; };",
    "ib_tg": "struct IbFloat { float v; };",
    "ib_tgs": "struct IbFloat { float v; };",
}

IB_KERNELS = {
    "ib2": """
kernel void @FN@(imageblock<IbHalf, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                 ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]],
                 uint2 grid [[threads_per_grid]]) {
    ib.data(lid)->v = half(gid.x + 2u * gid.y);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    o[gid.y * grid.x + gid.x] = uint(float(ib.data(lid ^ ushort2(0, 1))->v));
}
""",
    "ib4": """
kernel void @FN@(imageblock<IbFloat, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                 ushort2 lid [[thread_position_in_threadgroup]], ushort2 size [[threads_per_threadgroup]],
                 uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    ib.data(lid)->v = float(gid.x * 100u + gid.y);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    o[gid.y * grid.x + gid.x] = uint(ib.data(size - ushort2(1, 1) - lid)->v);
}
""",
    "ib8": """
kernel void @FN@(imageblock<IbPair, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                 ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]],
                 uint2 grid [[threads_per_grid]]) {
    ib.data(lid)->v = float2(gid);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    float2 v = ib.data(lid ^ ushort2(1, 1))->v;
    o[gid.y * grid.x + gid.x] = uint(v.x) | uint(v.y) << 16;
}
""",
    "ib16": """
kernel void @FN@(imageblock<IbMix, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                 ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]],
                 uint2 grid [[threads_per_grid]]) {
    threadgroup_imageblock IbMix *p = ib.data(lid);
    p->c = half4(half(lid.x), half(lid.y), 3.0h, 1.0h);
    p->d = float(gid.x * 7u + gid.y);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock IbMix *q = ib.data(lid ^ ushort2(1, 0));
    o[gid.y * grid.x + gid.x] = uint(q->d) | uint(q->c.x) << 12 | uint(q->c.y) << 18 | uint(q->c.z) << 24
                                | uint(q->c.w) << 28;
}
""",
    "ib32": """
kernel void @FN@(imageblock<IbWide, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                 ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]],
                 uint2 grid [[threads_per_grid]]) {
    threadgroup_imageblock IbWide *p = ib.data(lid);
    p->a = float4(float(gid.x), float(gid.y), float(lid.x), float(lid.y));
    p->b = float4(float(gid.x * gid.y), 5.0f, 6.0f, 7.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock IbWide *q = ib.data(lid.yx);
    uint i = gid.y * grid.x + gid.x;
    o[2 * i] = uint(q->a.x) | uint(q->a.y) << 8 | uint(q->a.z) << 16 | uint(q->a.w) << 24;
    o[2 * i + 1] = uint(q->b.x) | uint(q->b.y) << 16 | uint(q->b.z) << 20 | uint(q->b.w) << 24;
}
""",
    "ib_tg": """
kernel void @FN@(imageblock<IbFloat, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                 threadgroup float *t [[threadgroup(0)]], ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]],
                 ushort li [[thread_index_in_threadgroup]]) {
    ib.data(lid)->v = float(gid.x);
    t[li] = float(gid.y);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock | mem_flags::mem_threadgroup);
    o[gid.y * grid.x + gid.x] = uint(ib.data(lid ^ ushort2(1, 1))->v + t[li ^ 1]);
}
""",
    "ib_tgs": """
kernel void @FN@(imageblock<IbFloat, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                 ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]],
                 uint2 grid [[threads_per_grid]], ushort li [[thread_index_in_threadgroup]]) {
    threadgroup float t[256];
    ib.data(lid)->v = float(gid.x);
    t[li] = float(gid.y);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock | mem_flags::mem_threadgroup);
    o[gid.y * grid.x + gid.x] = uint(ib.data(lid ^ ushort2(1, 1))->v + t[li ^ 1]);
}
""",
}

IB_ABOUT = {
    "ib2": "2-byte samples (half); each thread reads the sample of local (x, y ^ 1)",
    "ib4": "4-byte samples (float); each thread reads the sample mirrored through the block centre",
    "ib8": "8-byte samples (float2); each thread reads the sample of local (x ^ 1, y ^ 1)",
    "ib16": "16-byte samples (half4 then float); each thread reads the sample of local (x ^ 1, y)",
    "ib32": "32-byte samples (two float4); each thread reads the sample of its transposed local coordinates",
    "ib_tg": "4-byte samples beside a threadgroup memory argument (4 bytes a thread); each thread reads its "
             "neighbour's sample and its neighbour's threadgroup word",
    "ib_tgs": "4-byte samples beside static threadgroup memory (float[256]); each thread reads its neighbour's "
              "sample and its neighbour's threadgroup word",
}

# compute.rs imageblock(): rectangular sizes, square ones for the transposing c_ib32, and sizes of at most 256
# threads beside threadgroup memory (c_ib_tgs keeps a float[256]).
IB_SIZES = {
    "ib2": ((32, 8), (8, 32), (16, 16), (32, 32)),
    "ib4": ((32, 8), (8, 32), (16, 16), (32, 32)),
    "ib8": ((32, 8), (8, 32), (16, 16), (32, 32)),
    "ib16": ((32, 8), (8, 32), (16, 16), (32, 32)),
    "ib32": ((8, 8), (16, 16), (32, 32)),
    "ib_tg": ((8, 8), (16, 16), (32, 8)),
    "ib_tgs": ((8, 8), (16, 16), (32, 8)),
}


def imageblock_words(kind, w, h):
    """compute.rs imageblock_words / imageblock_tg_words: what thread (x, y) of the N by N grid writes."""
    out = []
    for y in range(N):
        for x in range(N):
            lx, ly = x % w, y % h

            def at(ax, ay):
                return x - lx + ax, y - ly + ay
            if kind == "ib2":
                gx, gy = at(lx, ly ^ 1)
                out.append(gx + 2 * gy)
            elif kind == "ib4":
                gx, gy = at(w - 1 - lx, h - 1 - ly)
                out.append(gx * 100 + gy)
            elif kind == "ib8":
                gx, gy = at(lx ^ 1, ly ^ 1)
                out.append(gx | gy << 16)
            elif kind == "ib16":
                ax, ay = lx ^ 1, ly
                gx, gy = at(ax, ay)
                out.append((gx * 7 + gy) | ax << 12 | ay << 18 | 3 << 24 | 1 << 28)
            elif kind == "ib32":
                ax, ay = ly, lx
                gx, gy = at(ax, ay)
                out.append(gx | gy << 8 | ax << 16 | ay << 24)
                out.append(gx * gy | 5 << 16 | 6 << 20 | 7 << 24)
            else:
                # sample x of local (lx ^ 1, ly ^ 1) plus threadgroup word y of index li ^ 1, local (lx ^ 1, ly)
                if w % 2:
                    raise ValueError("ib_tg needs an even width")
                out.append(x - lx + (lx ^ 1) + y)
    return out


def ib_case(kind, w, h):
    def make():
        c = Case(f"modern_cs_imageblock_{kind}_{w}x{h}", "modern",
                 f"explicit-layout compute imageblock {w}x{h} ({w}x{h} threadgroups, a {N}x{N} grid): "
                 f"{IB_ABOUT[kind]} after the imageblock barrier (compute.metal c_{kind})", N, N)
        per = 2 if kind == "ib32" else 1
        want = imageblock_words(kind, w, h)
        out = c.buffer(words([POISON] * (per * N * N + GUARD)))
        pid = c.compute_pipeline(c.function(IB_STRUCTS[kind] + IB_KERNELS[kind], "kernel"))
        cmds = [wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_imageblock(w, h), wire.cs_buffer(0, out)]
        if kind == "ib_tg":
            cmds.append(wire.cs_tgmem(0, 4 * w * h))
        cmds += [wire.dispatch_threads((N, N, 1), (w, h, 1)), wire.cs_end()]
        c.commit(*cmds)
        u32spec = wire.spec(wire.UNSIGNED, 4, 4, 4)
        c.check_buffer("words", out, 0, words(want), u32spec)
        c.check_buffer("guard", out, 4 * len(want), words([POISON] * GUARD), u32spec)
        return c
    make.__name__ = f"imageblock_{kind}_{w}x{h}"
    return make


# block-slice stores -----------------------------------------------------------------------------------------------

KS_BW = """
struct IbTex { half4 c; };

kernel void @FN@(imageblock<IbTex, imageblock_layout_explicit> ib, texture2d<half, access::write> out [[texture(1)]],
                 constant float &scale [[buffer(0)]], ushort2 lid [[thread_position_in_threadgroup]],
                 ushort2 gid [[thread_position_in_grid]]) {
    threadgroup_imageblock IbTex *cell = ib.data(lid);
    cell->c = half4(half3(float3(float(gid.x), float(gid.y), float(lid.x + lid.y)) * scale), 1.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (all(lid == ushort2(0, 0))) {
        out.write(ib.slice(cell->c), gid);
    }
}
"""

# (case tag, format, texel bytes, scale): compute.rs block_writes() without 8-bit sRGB, which no device stores.
BW_FORMATS = (("rgba8", "RGBA8Unorm", 4, Fr(1, 255)), ("bgra8", "BGRA8Unorm", 4, Fr(1, 255)),
              ("rgba16f", "RGBA16Float", 8, Fr(1)))
BW_USAGES = (("sw", SW, "ShaderRead | ShaderWrite | RenderTarget (libsimshim's block-write surfaces)"),
             ("bwo", BWO, "ShaderRead | RenderTarget | BlockWritesOnly (0x10005, Core Animation's own)"))
BW_SIZES = ((32, 32), (16, 16), (32, 16), (16, 32))


def block_write_image(w, h, scale):
    """compute.rs block_write_texels: texel (x, y) is (x, y, x % w + y % h, 1) times scale (alpha 1)."""
    img = Image(N, N, None)
    for y in range(N):
        for x in range(N):
            img[x, y] = (x * scale, y * scale, (x % w + y % h) * scale, 1)
    return img


def bw_case(tag, fmt, texel, scale, utag, usage, uabout, w, h):
    def make():
        c = Case(f"modern_cs_blockwrite_{tag}_{utag}_{w}x{h}", "modern",
                 f"block-slice store (compute.metal c_bw, Core Animation's variable blur): {w}x{h} threadgroups "
                 f"fill a {w}x{h} explicit imageblock of half4, then each threadgroup's first thread writes "
                 f"ib.slice() to a {N}x{N} {fmt} texture of {uabout} at the threadgroup's origin", N, N)
        t = c.texture(fmt, N, N, usage=usage)
        c.upload(t, words([POISON] * (N * N * texel // 4)), N, N)
        sb = c.buffer(pack("<f", float(scale)))
        pid = c.compute_pipeline(c.function(KS_BW, "kernel"))
        c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_imageblock(w, h), wire.cs_texture(1, t),
                 wire.cs_buffer(0, sb), wire.dispatch_threads((N, N, 1), (w, h, 1)), wire.cs_end())
        c.check("texels", t, fmt, block_write_image(w, h, scale))
        return c
    make.__name__ = f"blockwrite_{tag}_{utag}_{w}x{h}"
    return make


MODERN_CASES = ([ib_case(k, w, h) for k, sizes in IB_SIZES.items() for w, h in sizes]
                + [bw_case(tag, fmt, texel, scale, utag, usage, uabout, w, h)
                   for w, h in BW_SIZES for tag, fmt, texel, scale in BW_FORMATS
                   for utag, usage, uabout in BW_USAGES])

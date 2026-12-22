"""Sparse resources' mapping changes: Metal 4's placement sparse buffers and textures, whose tiles the MTL4 queue maps
and unmaps (updateBufferMappings / updateTextureMappings with a placement heap) and copies between resources
(copyBufferMappingsFromBuffer / copyTextureMappingsFromTexture), and a Metal 3 sparse heap's unmap, move and indirect
map through a resource state encoder.

libsimshim sends each mapping operation as the wire's mapping change (C_SPARSE_BUFFER / C_SPARSE_TEXTURE,
linux/mtlvk/src/conn/sparse.rs, regions and origins in tiles, heap offsets in pages): the MTL4 queue's in a command
buffer of the queue's own Metal 3 queue, ordered with its commits; a resource state encoder's between the command
buffer's encoders. Each case is that wire for the Metal calls its steps name.

What Metal defines and the cases check: a tile no page backs reads zero, drops writes and is not resident
(sparse_read); a heap page keeps its bytes while no tile maps it, so a tile mapped to it again, or another tile of the
same texture level, reads what was written through it at the same place in the tile; a copied mapping maps the same
page, and copying an unmapped tile unmaps the destination's; a move leaves a mapped destination tile and its source
tile as they were; a level at or past firstMipmapInTail names the slice's whole mip tail; a sparse heap's usedSize is
its mapped pages. A page the case never wrote is not read for values.
"""
from cases.common import *  # noqa: F401,F403
from cases.modern_compute import check_u32, pack_unorm8, u32s, u64s
import wire

PAGE = 16384
WORDS = PAGE // 4
T1, T2 = 0x10000000, 0x20000000
POISON = 0xDEADBEEF

KS_FILL = """
kernel void @FN@(device uint *b [[buffer(0)]], constant uint2 &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    b[a.x + i] = a.y + a.x + i;
}
"""
# word offsets probed in each 16 KiB tile (bound as bytes: a program-scope table is a constant range the native
# recipe does not carry)
OFF = [0, 1, 2, 513, 1024, 2047, 3333, 4095]
KS_PROBE = """
kernel void @FN@(const device uint *b [[buffer(0)]], device uint *o [[buffer(1)]], constant uint *off [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    o[i] = b[(i / 8) * 4096 + off[i % 8]];
}
"""


def buffer_fill(pid, buf, first_word, words, tag):
    return [wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, buf), wire.cs_bytes(1, u32(first_word, tag)),
            wire.dispatch_threads((words, 1, 1), (256, 1, 1)), wire.cs_end()]


def buffer_probe(pid, buf, tiles, out):
    return [wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, buf), wire.cs_buffer(1, out),
            wire.cs_bytes(2, u32(*OFF)), wire.dispatch_threads((tiles * 8, 1, 1), (8, 1, 1)), wire.cs_end()]


def buffer_expected(tiles):
    """Probe values of tiles, each None (unmapped: zero) or (tag, the word index the page was written at less the
    tile's own first word)."""
    out = []
    for t, page in enumerate(tiles):
        for off in OFF:
            out.append(0 if page is None else (page[0] + page[1] + off) & 0xFFFFFFFF)
    return out


def mtl4_buffer_mappings():
    c = Case("modern_sparse_mtl4_buffer_mappings", "modern",
             "MTL4 placement sparse buffers (newBufferWithLength:options:placementSparsePageSize: 16 KiB) and a "
             "placement heap of 4 pages: updateBufferMappings map, kernel writes, unmap, remap at other heap offsets "
             "and other tiles, copyBufferMappingsFromBuffer; unmapped tiles read zero and drop writes, a page keeps "
             "its bytes across mappings; 8 probes a tile")
    heap = c.sparse_pool(4 * PAGE, PAGE, wire.SPARSE_PLACEMENT)
    a = c.sparse_buffer(4 * PAGE, PAGE)
    b = c.sparse_buffer(3 * PAGE, PAGE)
    fill = c.compute_pipeline(c.function(KS_FILL, "kernel"))
    probe = c.compute_pipeline(c.function(KS_PROBE, "kernel"))
    outs = [c.buffer(u32s([POISON] * 32)) for _ in range(3)]
    # a's tiles 0, 1 take heap pages 1, 2 (heapOffset 1)
    c.commit(wire.sparse_buffer_update(a, wire.SPARSE_MAP, heap, 0, 2, page=1))
    # every word of a written: tiles 2, 3 drop the writes
    c.commit(buffer_fill(fill, a, 0, 4 * WORDS, T1), buffer_probe(probe, a, 4, outs[0]))
    check_u32(c, "map_write", outs[0], u32s(buffer_expected([(T1, 0), (T1, WORDS), None, None])))
    # tile 0 unmapped; tile 3 takes page 1, which tile 0 wrote; tile 2 takes page 0
    c.commit(wire.sparse_buffer_update(a, wire.SPARSE_UNMAP, heap, 0, 1),
             wire.sparse_buffer_update(a, wire.SPARSE_MAP, heap, 3, 1, page=1),
             wire.sparse_buffer_update(a, wire.SPARSE_MAP, heap, 2, 1, page=0))
    c.commit(buffer_fill(fill, a, 2 * WORDS, WORDS, T2), buffer_probe(probe, a, 4, outs[1]))
    check_u32(c, "unmap_remap", outs[1], u32s(buffer_expected([None, (T1, WORDS), (T2, 2 * WORDS), (T1, 0)])))
    # b's tile 0 takes page 3, then b's tiles 0..2 take what a's tiles 0..2 map: tile 0 none (unmapped again)
    c.commit(wire.sparse_buffer_update(b, wire.SPARSE_MAP, heap, 0, 1, page=3),
             wire.sparse_buffer_copy(b, 0, a, 0, 3))
    c.commit(buffer_probe(probe, b, 3, outs[2]))
    check_u32(c, "copy_mappings", outs[2], u32s(buffer_expected([None, (T1, WORDS), (T2, 2 * WORDS)])))
    return c


# textures ---------------------------------------------------------------------------------------------------------

KS_TEX_FILL = """
kernel void @FN@(texture2d<float, access::write> t [[texture(0)]], constant uint4 &a [[buffer(0)]],
                 uint2 g [[thread_position_in_grid]]) {
    uint2 p = g + a.xy;
    t.write(float4(float(p.x & 255u), float(p.y & 255u), float(a.z), 255.0f) / 255.0f, p, a.w);
}
"""
KS_TEX_PROBE = """
uint pack8(float4 v) { uint4 q = uint4(rint(v * 255.0f)); return q.r | q.g << 8 | q.b << 16 | q.a << 24; }
kernel void @FN@(texture2d<float> t [[texture(0)]], device uint *o [[buffer(0)]], constant uint4 &a [[buffer(1)]],
                 uint2 g [[thread_position_in_grid]]) {
    uint k = a.z + g.y * a.w + g.x;
    sparse_color<float4> r = t.sparse_read(g * a.y + a.y / 2, a.x);
    o[2 * k] = pack8(r.value());
    o[2 * k + 1] = uint(r.resident());
}
"""


def texel(x, y, tag):
    return pack_unorm8(((x & 255) / 255.0, (y & 255) / 255.0, tag / 255.0, 1.0))


def tex_fill(pid, tex, x, y, w, h, tag, lod=0):
    return [wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_texture(0, tex), wire.cs_bytes(0, u32(x, y, tag, lod)),
            wire.dispatch_threads((w, h, 1), (min(w, 16), min(h, 16), 1)), wire.cs_end()]


def probes(size, n=None):
    """(n, step): an n x n grid of texel centres over a size x size level."""
    n = n or min(8, size)
    return n, size // n


def tex_probe(pid, tex, out, lod, size, base=0, n=None):
    n, step = probes(size, n)
    return [wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_texture(0, tex), wire.cs_buffer(0, out),
            wire.cs_bytes(1, u32(lod, step, base, n)), wire.dispatch_threads((n, n, 1), (n, n, 1)), wire.cs_end()]


def tex_expected(size, n, at):
    """Value and resident words of the probes; at(x, y) is None (not resident: zero) or the texel's packed value,
    or ... (resident, value not checked). Returns (words, care)."""
    n, step = probes(size, n)
    words, care = [], []
    for gy in range(n):
        for gx in range(n):
            v = at(gx * step + step // 2, gy * step + step // 2)
            words += [0 if v is None or v is ... else v, int(v is not None)]
            care += [v is not ..., True]
    return words, care


def check_probes(c, label, out, size, at, n=None, base=0):
    words, care = tex_expected(size, n, at)
    masked = not all(care)
    c.check_buffer(label, out, 8 * base, u32s(words), wire.spec(wire.UNSIGNED, 4, 4, 4, care=masked),
                   care if masked else None)


TEX_N, TILE = 128, 64


def mtl4_texture_mappings():
    c = Case("modern_sparse_mtl4_texture_mappings", "modern",
             "MTL4 placement sparse textures (128x128 RGBA8Unorm, placementSparsePageSize 16 KiB: 64x64 tiles) and a "
             "placement heap of 4 pages: updateTextureMappings map, kernel writes, unmap, remap to another tile and "
             "another heap offset, copyTextureMappingsFromTexture (a mapped and an unmapped source tile); "
             "sparse_read value and resident() on 16x16 texel centres")
    heap = c.sparse_pool(4 * PAGE, PAGE, wire.SPARSE_PLACEMENT)
    t1 = c.sparse_texture("RGBA8Unorm", TEX_N, TEX_N, PAGE, usage=wire.READ | wire.WRITE)
    c.check_sparse_texture("t1", TILE, TILE, 1, 0)
    t2 = c.sparse_texture("RGBA8Unorm", TEX_N, TEX_N, PAGE, usage=wire.READ | wire.WRITE)
    fill = c.compute_pipeline(c.function(KS_TEX_FILL, "kernel"))
    probe = c.compute_pipeline(c.function(KS_TEX_PROBE, "kernel"))
    outs = [c.buffer(u32s([POISON] * 512)) for _ in range(4)]
    tile = lambda x, y: (x // TILE, y // TILE)
    # t1's tiles (0,0), (1,0) take heap pages 2, 3: the region's tiles in raster order from heapOffset 2
    c.commit(wire.sparse_texture_update(t1, wire.SPARSE_MAP, heap, 0, 0, (0, 0, 0, 2, 1, 1), page=2))
    c.commit(tex_fill(fill, t1, 0, 0, TEX_N, TEX_N, 1), tex_probe(probe, t1, outs[0], 0, TEX_N, n=16))
    check_probes(c, "map_write", outs[0], TEX_N,
                 lambda x, y: texel(x, y, 1) if tile(x, y) in {(0, 0), (1, 0)} else None, n=16)
    # (0,0) unmapped; (0,1) takes page 2, which (0,0) wrote; (1,1) takes page 0, then is written
    c.commit(wire.sparse_texture_update(t1, wire.SPARSE_UNMAP, heap, 0, 0, (0, 0, 0, 1, 1, 1)),
             wire.sparse_texture_update(t1, wire.SPARSE_MAP, heap, 0, 0, (0, 1, 0, 1, 1, 1), page=2),
             wire.sparse_texture_update(t1, wire.SPARSE_MAP, heap, 0, 0, (1, 1, 0, 1, 1, 1), page=0))
    c.commit(tex_fill(fill, t1, TILE, TILE, TILE, TILE, 2), tex_probe(probe, t1, outs[1], 0, TEX_N, n=16))
    after = {(0, 0): lambda x, y: None, (1, 0): lambda x, y: texel(x, y, 1),
             (0, 1): lambda x, y: texel(x, y - TILE, 1), (1, 1): lambda x, y: texel(x, y, 2)}
    check_probes(c, "unmap_remap", outs[1], TEX_N, lambda x, y: after[tile(x, y)](x, y), n=16)
    # t2's tile (0,0) takes what t1's (1,1) maps (page 0), its (1,0) what t1's (1,0) maps (page 3)
    c.commit(wire.sparse_texture_copy(t2, 0, 0, (0, 0, 0), t1, 0, 0, (1, 1, 0, 1, 1, 1)),
             wire.sparse_texture_copy(t2, 0, 0, (1, 0, 0), t1, 0, 0, (1, 0, 0, 1, 1, 1)))
    c.commit(tex_probe(probe, t2, outs[2], 0, TEX_N, n=16))
    copied = {(0, 0): lambda x, y: texel(x + TILE, y + TILE, 2), (1, 0): lambda x, y: texel(x, y, 1),
              (0, 1): lambda x, y: None, (1, 1): lambda x, y: None}
    check_probes(c, "copy_mappings", outs[2], TEX_N, lambda x, y: copied[tile(x, y)](x, y), n=16)
    # t2's (1,0) takes what t1's unmapped (0,0) maps: nothing
    c.commit(wire.sparse_texture_copy(t2, 0, 0, (1, 0, 0), t1, 0, 0, (0, 0, 0, 1, 1, 1)))
    c.commit(tex_probe(probe, t2, outs[3], 0, TEX_N, n=16))
    copied[(1, 0)] = lambda x, y: None
    check_probes(c, "copy_unmapped", outs[3], TEX_N, lambda x, y: copied[tile(x, y)](x, y), n=16)
    return c


TAIL_N, TAIL_LEVELS, BIG_PAGE, BIG_TILE = 256, 9, 65536, 128


def tail_probe_all(pid, tex, out):
    cmds, base = [], 0
    for lod in range(TAIL_LEVELS):
        size = TAIL_N >> lod
        cmds += tex_probe(pid, tex, out, lod, size, base)
        base += probes(size)[0] ** 2
    return cmds, base


def check_tail(c, label, out, at):
    base = 0
    for lod in range(TAIL_LEVELS):
        size = TAIL_N >> lod
        check_probes(c, f"{label}_level{lod}", out, size, lambda x, y: at(lod, x, y), base=base)
        base += probes(size)[0] ** 2


def mtl4_texture_tail_64k():
    c = Case("modern_sparse_mtl4_texture_tail_64k", "modern",
             "MTL4 placement sparse texture 256x256 RGBA8Unorm with 9 levels at 64 KiB pages (128x128 tiles, "
             "firstMipmapInTail 2, tailSizeInBytes 64 KiB): level 0's tile (1,1) and the mip tail mapped, every level "
             "written, then the tail unmapped by naming level 5 and mapped again by naming level 2; sparse_read value "
             "and resident() on up to 8x8 texel centres of every level")
    heap = c.sparse_pool(2 * BIG_PAGE, BIG_PAGE, wire.SPARSE_PLACEMENT)
    t = c.sparse_texture("RGBA8Unorm", TAIL_N, TAIL_N, BIG_PAGE, mips=TAIL_LEVELS, usage=wire.READ | wire.WRITE)
    c.check_sparse_texture("tail", BIG_TILE, BIG_TILE, 2, BIG_PAGE)
    fill = c.compute_pipeline(c.function(KS_TEX_FILL, "kernel"))
    probe = c.compute_pipeline(c.function(KS_TEX_PROBE, "kernel"))
    _, count = tail_probe_all(probe, t, 0)
    outs = [c.buffer(u32s([POISON] * (2 * count))) for _ in range(3)]
    c.commit(wire.sparse_texture_update(t, wire.SPARSE_MAP, heap, 0, 0, (1, 1, 0, 1, 1, 1), page=0),
             wire.sparse_texture_update(t, wire.SPARSE_MAP, heap, 2, 0, (0, 0, 0, 1, 1, 1), page=1))
    c.commit([tex_fill(fill, t, 0, 0, TAIL_N >> lod, TAIL_N >> lod, lod, lod) for lod in range(TAIL_LEVELS)],
             tail_probe_all(probe, t, outs[0])[0])

    def mapped(tail):
        def at(lod, x, y):
            if lod == 0:
                return texel(x, y, 0) if (x // BIG_TILE, y // BIG_TILE) == (1, 1) else None
            if lod >= 2 and tail:
                return texel(x, y, lod)
            return None
        return at
    check_tail(c, "mapped", outs[0], mapped(True))
    # a level past firstMipmapInTail names the whole tail
    c.commit(wire.sparse_texture_update(t, wire.SPARSE_UNMAP, heap, 5, 0, (0, 0, 0, 1, 1, 1)))
    c.commit(tail_probe_all(probe, t, outs[1])[0])
    check_tail(c, "tail_unmapped", outs[1], mapped(False))
    c.commit(wire.sparse_texture_update(t, wire.SPARSE_MAP, heap, 2, 0, (0, 0, 0, 1, 1, 1), page=1))
    c.commit(tail_probe_all(probe, t, outs[2])[0])
    check_tail(c, "tail_remapped", outs[2], mapped(True))
    return c


def heap_unmap_move_indirect():
    c = Case("modern_sparse_heap_unmap_move_indirect", "modern",
             "a Metal 3 sparse heap of 4 pages (16 KiB) and two 128x128 RGBA8Unorm textures from it: a resource state "
             "encoder maps all of the first (usedSize 64 KiB), unmaps a tile (48 KiB), maps the second's tile (0,0) "
             "from MTLMapIndirectArguments in a buffer (64 KiB), moves a tile from the first to the second and onto a "
             "mapped one (64 KiB); sparse_read value and resident() on 16x16 texel centres")
    heap = c.sparse_pool(4 * PAGE, PAGE, wire.SPARSE_HEAP)
    t1 = c.sparse_texture("RGBA8Unorm", TEX_N, TEX_N, PAGE, usage=wire.READ | wire.WRITE)
    t2 = c.sparse_texture("RGBA8Unorm", TEX_N, TEX_N, PAGE, usage=wire.READ | wire.WRITE)
    fill = c.compute_pipeline(c.function(KS_TEX_FILL, "kernel"))
    probe = c.compute_pipeline(c.function(KS_TEX_PROBE, "kernel"))
    outs = [c.buffer(u32s([POISON] * 512)) for _ in range(3)]
    tile = lambda x, y: (x // TILE, y // TILE)
    used = lambda label, pages: (c.pool_used(heap),
                                 c.check_reply(label, wire.SPARSE_POOL_USED_BYTES, u64s([pages * PAGE])))
    c.commit(wire.sparse_texture_update(t1, wire.SPARSE_MAP, heap, 0, 0, (0, 0, 0, 2, 2, 1)))
    used("used_mapped", 4)
    c.commit(tex_fill(fill, t1, 0, 0, TEX_N, TEX_N, 1), tex_probe(probe, t1, outs[0], 0, TEX_N, n=16))
    check_probes(c, "mapped", outs[0], TEX_N, lambda x, y: texel(x, y, 1), n=16)
    c.commit(wire.sparse_texture_update(t1, wire.SPARSE_UNMAP, heap, 0, 0, (1, 1, 0, 1, 1, 1)))
    used("used_unmapped", 3)
    # MTLMapIndirectBufferFormat at offset 16: numMappings 1, MTLMapIndirectArguments {regionOrigin 0,0,0,
    # regionSize 1,1,1, mipMapLevel 0, sliceId 0}
    args = c.buffer(u32s([POISON] * 4 + [1, 0, 0, 0, 1, 1, 1, 0, 0]))
    c.commit(wire.sparse_texture_indirect(t2, wire.SPARSE_MAP, heap, args, 16))
    used("used_indirect", 4)
    # t1's (0,1) moves to t2's (1,0); t1's (0,0) onto t2's mapped (0,0): both keep their own
    c.commit(wire.sparse_texture_move(t2, 0, 0, (1, 0, 0), t1, 0, 0, (0, 1, 0, 1, 1, 1)),
             wire.sparse_texture_move(t2, 0, 0, (0, 0, 0), t1, 0, 0, (0, 0, 0, 1, 1, 1)))
    used("used_moved", 4)
    c.commit(tex_probe(probe, t1, outs[1], 0, TEX_N, n=16), tex_probe(probe, t2, outs[2], 0, TEX_N, n=16))
    first = {(0, 0): lambda x, y: texel(x, y, 1), (1, 0): lambda x, y: texel(x, y, 1),
             (0, 1): lambda x, y: None, (1, 1): lambda x, y: None}
    check_probes(c, "first", outs[1], TEX_N, lambda x, y: first[tile(x, y)](x, y), n=16)
    # t2's (0,0) has a page the heap handed out, never written through t2: resident, its texels not checked
    second = {(0, 0): lambda x, y: ..., (1, 0): lambda x, y: texel(x - TILE, y + TILE, 1),
              (0, 1): lambda x, y: None, (1, 1): lambda x, y: None}
    check_probes(c, "second", outs[2], TEX_N, lambda x, y: second[tile(x, y)](x, y), n=16)
    return c


MODERN_CASES = [mtl4_buffer_mappings, mtl4_texture_mappings, mtl4_texture_tail_64k, heap_unmap_move_indirect]

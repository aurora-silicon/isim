"""Draw calls: vertexStart, indexed draws (16/32-bit, index buffer offsets), indirect and indexed indirect
draws (non-zero indirect offsets, instance counts, base vertex and base instance), zero-count draws, many draws
in one encoder, several passes per command buffer and several command buffers."""
from cases.common import *  # noqa: F401,F403
import case as C
from struct import pack

FMT = "BGRA8Unorm"
L = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def colours(n):
    """n distinct unorm8-exact opaque colours, none of them the clear colour."""
    out = [(r, g, b, 1.0) for b in L for g in L for r in L if (r, g, b) != (0.0, 0.0, 0.0)]
    return out[::3][:n]


def quad_corners(x0, y0, x1, y1):
    """The 4 corners of a rectangle for indexed draws: (0, 1, 2) and (0, 2, 3) are clockwise."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


QUAD_IDX = [0, 1, 2, 0, 2, 3]


def commit_nowait(c, *cmds):
    """A command buffer committed without waiting for it (Case.commit always waits)."""
    cmds = list(C.flatten(cmds))
    c.cbs += 1
    c.records.append((wire.CB_COMMIT, wire.u64(c.queue, 0x10000 + c.cbs) + u32(len(cmds), 0) + b"".join(cmds)))


def wait(c, n):
    c.records.append((wire.P_WAIT, u32(n, 20000)))


# Instanced geometry: positions by [[vertex_id]], a per-instance offset and colour by [[instance_id]].
VS_INST = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *p [[buffer(0)]],
              const device float2 *off [[buffer(1)]], const device float4 *col [[buffer(2)]]) {
    V o; o.pos = p[vid] + float4(off[iid], 0.0, 0.0); o.color = col[iid]; return o; }
"""
FS_FLAT = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.color; }
"""


class Inst:
    """VS_INST + FS_FLAT with per-instance offsets (window pixels) and colours."""

    def __init__(self, c, positions, offsets, cols, w=64, h=64):
        self.c = c
        self.pid = c.pipeline(c.function(VS_INST, "vertex"), c.function(FS_FLAT, "fragment"), [FMT])
        self.offsets, self.cols = offsets, cols
        self.pb = c.buffer(clip_positions(positions, w, h))
        self.ob = c.buffer(b"".join(f32(2.0 * dx / w, -2.0 * dy / h) for dx, dy in offsets))
        self.cb = c.buffer(float4s(cols))

    def bind(self):
        return [wire.pipeline(self.pid), wire.buffer(VERTEX, 0, self.pb), wire.buffer(VERTEX, 1, self.ob),
                wire.buffer(VERTEX, 2, self.cb)]


def vertex_start():
    c = Case("draws_vertex_start", "draws", "drawPrimitives vertexStart: whole quads, single triangles and a "
             "triangle strip taken from the middle of one vertex buffer")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    cols = colours(6)
    rects = [(2, 2, 30, 30), (34, 2, 62, 30), (2, 34, 30, 62)]
    hs = [q.rect(*r, cols[i]) for i, r in enumerate(rects)]
    tri = ref.rect_tris(34, 34, 62, 62)
    ht = q.tris(tri, cols[3])  # 6 vertices; only the second triangle is drawn
    hstrip = q.tris(ref.rect_strip(40, 40, 56, 56), cols[4])
    start_t = ht[0] + 3
    cmds = [target_pass(t, 64, 64), q.bind(), q.draw(hs[2]), q.draw(hs[0]),
            wire.buffer_offset(FRAGMENT, 0, 256 * ht[2]), wire.draw(TRIANGLE, start_t, 3),
            q.draw(hs[1]), q.draw(hstrip, wire.TRIANGLE_STRIP)]
    c.commit(cmds, wire.end())
    img = Image(64, 64, CLEAR)
    for i, r in enumerate(rects):
        ref.fill_rect(img, *r, cols[i])
    ref.fill_tri(img, tri[3:], cols[3])
    ref.fill_rect(img, 40, 40, 56, 56, cols[4])
    c.check("color", t, FMT, img)
    return c


def indexed(bits):
    """Indexed triangles read at several 4-byte aligned index buffer offsets; leading and trailing junk indices
    point at a full-target quad that must never be drawn. The 32-bit case also uses indices above 65535."""
    it, ch, size = (wire.U16, "H", 2) if bits == 16 else (wire.U32, "I", 4)
    c = Case(f"draws_indexed_u{bits}", "draws", f"drawIndexedPrimitives with {bits}-bit indices at index buffer "
             "offsets, including a partial (one triangle) draw" + (" and indices above 65535" if bits == 32 else ""))
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    pid = c.pipeline(vs, fs, [FMT])
    cols = colours(5)
    rects = [(2, 2, 30, 30), (34, 2, 62, 30), (2, 34, 30, 62), (34, 34, 62, 62)]
    junk = 4 * len(rects)  # vertex index of the full-target quad
    corners = []
    for r in rects:
        corners += quad_corners(*r)
    corners += quad_corners(0, 0, 64, 64)
    high = 70000 if bits == 32 else None
    if high:
        vb = c.buffer(length=16 * (high + 4))
        c.write(vb, 0, clip_positions(corners, 64, 64))
        c.write(vb, 16 * high, clip_positions(quad_corners(2, 34, 30, 62), 64, 64))
    else:
        vb = c.buffer(clip_positions(corners, 64, 64))
    # (junk indices before, indices, junk after); each draw reads from the first real index
    segs = [(2, [0 + i for i in QUAD_IDX], 0), (4, [4 + i for i in QUAD_IDX], 0),
            (2, [(high if high else 8) + i for i in QUAD_IDX], 0), (2, [12 + i for i in QUAD_IDX[3:]], 2)]
    data, offsets = b"", []
    for lead, real, trail in segs:
        offsets.append(len(data) + lead * size)
        s = [junk] * lead + real + [junk] * trail
        data += pack(f"<{len(s)}{ch}", *s)
    assert all(o % 4 == 0 for o in offsets)
    ib = c.buffer(data)
    cb = c.buffer(colors_block(cols))
    cmds = [target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, cb)]
    counts = [6, 6, 6, 3]
    img = Image(64, 64, CLEAR)
    for k, (off, n) in enumerate(zip(offsets, counts)):
        cmds += [wire.buffer_offset(FRAGMENT, 0, 256 * k), wire.draw_indexed(TRIANGLE, n, it, ib, off)]
        if n == 6:
            ref.fill_rect(img, *rects[k], cols[k])
        else:
            p = quad_corners(*rects[k])
            ref.fill_tri(img, [p[0], p[2], p[3]], cols[k])
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


def _grid_offsets(n, cols=4, step=16):
    return [(step * (i % cols), step * (i // cols)) for i in range(n)]


def indirect():
    """MTLDrawPrimitivesIndirectArguments {vertexCount, instanceCount, vertexStart, baseInstance} at non-zero
    indirect buffer offsets (16, 52, 96); the rest of the buffer is zero."""
    c = Case("draws_indirect", "draws", "drawPrimitives indirect: vertex/instance counts, vertexStart and baseInstance "
             "at indirect offsets 16, 52 and 96")
    t = c.texture(FMT)
    # vertex buffer: 3 copies of the 12x12 quad at the cell origin (2, 2)
    tris = ref.rect_tris(2, 2, 14, 14)
    offs = _grid_offsets(16)
    cols = colours(16)
    g = Inst(c, tris * 3, offs, cols)
    args = [(16, (6, 1, 0, 0)), (52, (6, 3, 6, 2)), (96, (3, 2, 15, 9)), (112, (6, 1, 12, 15))]
    buf = bytearray(144)
    for off, a in args:
        buf[off:off + 16] = pack("<4I", *a)
    ab = c.buffer(bytes(buf))
    cmds = [target_pass(t, 64, 64), g.bind()] + [wire.draw_indirect(TRIANGLE, ab, off) for off, _ in args]
    img = Image(64, 64, CLEAR)
    for _, (vc, ic, vs, bi) in args:
        for i in range(bi, bi + ic):
            dx, dy = offs[i]
            if vc == 6:
                ref.fill_rect(img, 2 + dx, 2 + dy, 14 + dx, 14 + dy, cols[i])
            else:
                first = vs % 6
                ref.fill_tri(img, [(x + dx, y + dy) for x, y in tris[first:first + 3]], cols[i])
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


def indexed_indirect():
    """MTLDrawIndexedPrimitivesIndirectArguments {indexCount, instanceCount, indexStart, baseVertex (int32),
    baseInstance} at indirect offsets 8, 28 and 60, with index buffer offsets, 16- and 32-bit indices and a
    negative base vertex."""
    c = Case("draws_indexed_indirect", "draws", "drawIndexedPrimitives indirect: indexStart, baseVertex (one negative), "
             "baseInstance, instanceCount, index buffer offsets, 16/32-bit indices")
    t = c.texture(FMT)
    offs = _grid_offsets(16)
    cols = colours(16)
    # 4 copies of the cell quad's corners (vertex 4k..4k+3)
    g = Inst(c, quad_corners(2, 2, 14, 14) * 4, offs, cols)
    i32 = c.buffer(pack("<2I", 3, 3) + pack("<12I", *(QUAD_IDX * 2)))
    i16 = c.buffer(pack("<2H", 3, 3) + pack("<12H", *QUAD_IDX, 100, 101, 102, 100, 102, 103))
    # (indirect offset, index type, index buffer, index buffer offset, args)
    draws = [(8, wire.U32, i32, 8, (6, 1, 0, 0, 0)),
             (28, wire.U32, i32, 8, (6, 2, 6, 4, 1)),
             (60, wire.U16, i16, 4, (3, 1, 3, 8, 4)),
             (80, wire.U16, i16, 4, (6, 3, 6, 12 - 100, 9)),
             (100, wire.U16, i16, 0, (6, 1, 2, 0, 15))]
    buf = bytearray(128)
    for off, _, _, _, a in draws:
        buf[off:off + 20] = pack("<IIIiI", *a)
    ab = c.buffer(bytes(buf))
    cmds = [target_pass(t, 64, 64), g.bind()]
    img = Image(64, 64, CLEAR)
    corners = quad_corners(2, 2, 14, 14)
    for off, it, ib, ioff, (n, ic, start, bv, bi) in draws:
        cmds.append(wire.draw_indexed_indirect(TRIANGLE, it, ib, ioff, ab, off))
        for i in range(bi, bi + ic):
            dx, dy = offs[i]
            if n == 6:
                ref.fill_rect(img, 2 + dx, 2 + dy, 14 + dx, 14 + dy, cols[i])
            else:
                # indices QUAD_IDX[3:6] = (0, 2, 3): the lower-left triangle
                ref.fill_tri(img, [(corners[j][0] + dx, corners[j][1] + dy) for j in QUAD_IDX[3:]], cols[i])
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


def zero_counts():
    """Indirect draws with a zero vertex, index or instance count draw nothing; the draws around them do."""
    c = Case("draws_zero_count", "draws", "indirect and indexed indirect draws with vertexCount, indexCount or "
             "instanceCount 0 (over a full-target quad) between visible draws")
    t = c.texture(FMT)
    offs = [(0, 0), (40, 0), (0, 40), (40, 40), (20, 20)]
    cols = colours(5)
    # vertices 0..5: a small quad at the origin; 6..11: the full target
    g = Inst(c, ref.rect_tris(4, 4, 20, 20) + ref.rect_tris(0, 0, 64, 64), offs, cols)
    ib = c.buffer(pack("<6H", 0, 1, 2, 3, 4, 5) + pack("<6H", 6, 7, 8, 9, 10, 11))
    plain = [(6, 1, 0, 0), (0, 1, 6, 4), (6, 0, 6, 4), (6, 1, 0, 1), (0, 0, 6, 4), (6, 1, 0, 2)]
    idx = [(6, 1, 0, 0, 3), (0, 1, 6, 0, 4), (6, 0, 6, 0, 4), (0, 0, 6, 0, 4)]
    ab = c.buffer(b"".join(pack("<4I", *a) for a in plain))
    xb = c.buffer(b"".join(pack("<IIIiI", *a) for a in idx))
    cmds = [target_pass(t, 64, 64), g.bind()]
    for k in range(len(plain)):
        cmds.append(wire.draw_indirect(TRIANGLE, ab, 16 * k))
        if k < len(idx):
            cmds.append(wire.draw_indexed_indirect(TRIANGLE, wire.U16, ib, 0, xb, 20 * k))
    c.commit(cmds, wire.end())
    img = Image(64, 64, CLEAR)
    for i in (0, 1, 2, 3):
        dx, dy = offs[i]
        ref.fill_rect(img, 4 + dx, 4 + dy, 20 + dx, 20 + dy, cols[i])
    c.check("color", t, FMT, img)
    return c


def many():
    c = Case("draws_many", "draws", "64 draws of 6x6 quads in one encoder, each with its own colour")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    cols = colours(64)
    hs = []
    for i in range(64):
        x, y = 8 * (i % 8) + 1, 8 * (i // 8) + 1
        hs.append(q.rect(x, y, x + 6, y + 6, cols[i]))
    order = [(i * 37) % 64 for i in range(64)]
    c.commit(target_pass(t, 64, 64), q.bind(), [q.draw(hs[i]) for i in order], wire.end())
    img = Image(64, 64, CLEAR)
    for i in range(64):
        x, y = 8 * (i % 8) + 1, 8 * (i // 8) + 1
        ref.fill_rect(img, x, y, x + 6, y + 6, cols[i])
    c.check("color", t, FMT, img)
    return c


def multi_pass():
    """Four render passes in one command buffer (load/store across them, a second target in between), then a
    waited command buffer, then two command buffers committed back to back whose draws overlap."""
    c = Case("draws_multi_pass", "draws", "several render passes per command buffer and several command buffers "
             "(two committed before one wait), loaded across passes in queue order")
    t, t2 = c.texture(FMT), c.texture(FMT)
    q = Quads(c, [FMT])
    cols = colours(8)
    rects = [(2, 2, 30, 30), (34, 2, 62, 30), (8, 8, 56, 56), (20, 20, 44, 44), (2, 34, 30, 62),
             (34, 34, 62, 62), (40, 40, 60, 60)]
    hs = [q.rect(*r, cols[i]) for i, r in enumerate(rects)]
    load = lambda tex: target_pass(tex, 64, 64, load=wire.LOAD)  # noqa: E731
    c.commit(target_pass(t, 64, 64), q.bind(), q.draw(hs[0]), wire.end(),
             load(t), q.bind(), q.draw(hs[1]), wire.end(),
             target_pass(t2, 64, 64, clear=(0.2, 0.4, 0.6, 1.0)), q.bind(), q.draw(hs[2]), wire.end(),
             load(t), q.bind(), q.draw(hs[3]), wire.end())
    c.commit(load(t), q.bind(), q.draw(hs[4]), wire.end())
    commit_nowait(c, load(t), q.bind(), q.draw(hs[5]), wire.end())
    commit_nowait(c, load(t), q.bind(), q.draw(hs[6]), wire.end(), load(t2), q.bind(), q.draw(hs[6]), wire.end())
    wait(c, 2)
    img = Image(64, 64, CLEAR)
    for i in (0, 1, 3, 4, 5, 6):
        ref.fill_rect(img, *rects[i], cols[i])
    c.check("color", t, FMT, img)
    img2 = Image(64, 64, (0.2, 0.4, 0.6, 1.0))
    for i in (2, 6):
        ref.fill_rect(img2, *rects[i], cols[i])
    c.check("second", t2, FMT, img2)
    return c


CASES = [vertex_start, lambda: indexed(16), lambda: indexed(32), indirect, indexed_indirect, zero_counts, many,
         multi_pass]

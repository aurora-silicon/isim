"""Passes in a row over the same attachment, whose fragment functions write memory and read what an earlier one wrote.

A driver may make one pass of the GPU out of several that keep their attachment. What a fragment function writes into a buffer or a
texture must then still be there for the next pass that reads it, and must not overtake one that reads the old contents. Metal orders all
of this between encoders by itself. The first two passes write apart from each other, the third reads both, the fourth writes over the
first one's buffer and texture, and the fifth reads again. The fourth one only adds a colour, and the fifth covers one half of the square
that all of them share, so what the third one read there still shows in the other half: had the fourth pass overtaken it, that would be red.
Nothing can sample the attachment, so its layout doesn't keep the driver from joining passes. The cases don't show whether it does."""
from cases.common import *  # noqa: F401,F403
import case as C
import wire

FMT, PLAIN = "BGRA8Unorm", "RGBA8Unorm"
ADDED = (0.2, 0.2, 0.0, 0.0)
SIDE = 64
FS_STORE = """
struct U { float4 color; uint mark; };
fragment float4 @FN@(float4 at [[position]], device uint *out [[buffer(0)]], texture2d<float, access::write> tex [[texture(0)]],
                     constant U &u [[buffer(1)]]) {
    uint2 p = uint2(at.xy);
    out[p.y * 64u + p.x] = u.mark << 16 | p.y << 8 | p.x;
    tex.write(float4(float(p.x), float(p.y), float(u.mark), 255.0) / 255.0, p);
    return u.color; }
"""
FS_LOAD = """
struct U { float4 color; uint2 marks; };
static bool same(uint2 p, uint mark, uint word, float4 texel) {
    return word == (mark << 16 | p.y << 8 | p.x) && all(uint3(round(texel.xyz * 255.0)) == uint3(p, mark)); }
fragment float4 @FN@(float4 at [[position]], const device uint *a [[buffer(0)]], constant U &u [[buffer(1)]], const device uint *b [[buffer(2)]],
                     texture2d<float> ta [[texture(0)]], texture2d<float> tb [[texture(1)]]) {
    uint2 p = uint2(at.xy); uint i = p.y * 64u + p.x;
    return same(p, u.marks.x, a[i], ta.read(p)) && same(p, u.marks.y, b[i], tb.read(p)) ? u.color : float4(1, 0, 0, 1); }
"""


def scene(n):
    c = Case(f"pass_chain_{n}x", "pass_chain", f"five passes over one attachment of {n} sample(s) in a command buffer: fragment functions "
             "write two buffers and two textures and later ones read them", w=SIDE, h=SIDE)
    out = c.texture(FMT, usage=wire.RENDER_TARGET)   # a texture that can be sampled ends the joining of passes by itself
    t = c.texture(FMT, samples=n, usage=wire.RENDER_TARGET) if n > 1 else out
    vs = c.function(C.VS_POS, "vertex")
    writer = c.function(FS_STORE, "fragment")
    store, load, add = (c.pipeline(vs, f, [C.Color(FMT, **how)], samples=n) for f, how in (
        (writer, {}), (c.function(FS_LOAD, "fragment"), {}), (writer, dict(blend=True, src="One", dst="One"))))
    bufs = [c.buffer(bytes(4 * SIDE * SIDE)) for _ in range(2)]
    texs = [c.texture(PLAIN, usage=wire.READ | wire.WRITE, storage=wire.SHARED) for _ in range(2)]
    for tex in texs:
        c.upload(tex, bytes(4 * SIDE * SIDE), SIDE, SIDE)
    # rectangle, colour, then what it writes (buffer and texture, mark) or the marks it reads
    steps = [((0, 0, 40, 40), PALETTE[2], (0, 1), None), ((24, 24, 64, 64), PALETTE[4], (1, 2), None), ((24, 24, 40, 40), PALETTE[1], None, (1, 2)),
             ((8, 8, 32, 32), ADDED, (0, 3), None), ((24, 24, 32, 28), PALETTE[3], None, (3, 2))]
    verts = c.buffer(clip_positions([p for rect, *_ in steps for p in ref.rect_tris(*rect)], SIDE, SIDE))
    img, marks, ops = Image(SIDE, SIDE, CLEAR), [[0] * SIDE * SIDE for _ in range(2)], []
    for i, (rect, color, writes, reads) in enumerate(steps):
        last = i == len(steps) - 1
        ops += [wire.render_pass([Attachment(t, load=wire.LOAD if i else wire.CLEAR, clear=CLEAR, store=wire.RESOLVE if last and n > 1 else wire.STORE,
                                             resolve=out if last and n > 1 else 0)], SIDE, SIDE, samples=n),
                wire.pipeline(add if color is ADDED else store if writes else load), wire.buffer(VERTEX, 0, verts)]
        if writes:
            k, mark = writes
            ops += [wire.buffer(FRAGMENT, 0, bufs[k]), wire.texture(FRAGMENT, 0, texs[k]), wire.set_bytes(FRAGMENT, 1, f32(*color) + u32(mark, 0, 0, 0))]
            for y in range(rect[1], rect[3]):
                for x in range(rect[0], rect[2]):
                    marks[k][y * SIDE + x] = mark
        else:
            ops += [wire.buffer(FRAGMENT, 0, bufs[0]), wire.buffer(FRAGMENT, 2, bufs[1]), wire.texture(FRAGMENT, 0, texs[0]),
                    wire.texture(FRAGMENT, 1, texs[1]), wire.set_bytes(FRAGMENT, 1, f32(*color) + u32(*reads, 0, 0))]
        ops += [wire.draw(TRIANGLE, 6 * i, 6), wire.end()]
        ref.fill_rect(img, *rect, (lambda x, y: tuple(min(1.0, a + b) for a, b in zip(img[x, y], ADDED))) if color is ADDED else color)
    c.commit(ops)
    c.check("color", out, FMT, img)
    for k, name in enumerate(("first", "second")):
        words = [m and m << 16 | (i // SIDE) << 8 | i % SIDE for i, m in enumerate(marks[k])]
        c.check_buffer(name + "_buffer", bufs[k], 0, u32(*words), wire.spec(wire.UNSIGNED, 4, 4, SIDE))
        texels = Image(SIDE, SIDE, None)
        for i, m in enumerate(marks[k]):
            texels[i % SIDE, i // SIDE] = (i % SIDE / 255, i // SIDE / 255, m / 255, 1.0) if m else BLACK
        c.check(name + "_texture", texs[k], PLAIN, texels)
    return c


CASES = [lambda: scene(1), lambda: scene(4)]

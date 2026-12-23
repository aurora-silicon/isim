"""Functions whose compiler computes so much from their constants alone that its program for that runs out of registers. What it can't
hold goes behind the addresses it finds in its own memory: 640 bytes in all on one chip and 416 on another for the 200 words here. Every
draw has other words, and one lost or mixed up gives another colour."""
from cases.arguments import FS_FLAT
from cases.common import *  # noqa: F401,F403
from cases.mesh_shapes import mesh_pipe
from random import Random
import wire
from wire import MESH_STAGE

FMT = "RGBA8Unorm"
SIDE, CELL = 4, 16   # draws a side, and the pixels of one
# Words, and how far each looks for the one it is multiplied with. A driver holds 360 bytes for a vertex function's program: 118 words
# in this order take 272 and 112.
MANY, FEW = (200, 7), (118, 1)

V = "struct V { float4 pos [[position]]; float4 color [[flat]]; };\n"
CORNER = "float4((at.x + (t & 1 ? 16.0 : 0.0)) / 32.0 - 1.0, 1.0 - (at.y + (t & 2 ? 16.0 : 0.0)) / 32.0, 0.0, 1.0)"
COLOR = "float4(uint4(v, v >> 8, v >> 16, 255) & 255) / 255.0"
VS = V + "%(mix)svertex V @FN@(uint t [[vertex_id]], constant float2 &at [[buffer(0)]], constant uint *k [[buffer(1)]]) {\n" \
     "    uint v = %(value)s; V o; o.pos = " + CORNER + "; o.color = " + COLOR + "; return o; }\n"
FS = V + "%(mix)sfragment float4 @FN@(V in [[stage_in]], constant uint *k [[buffer(1)]]) {\n" \
     "    uint v = mixed(k); return float4((uint4(round(in.color * 255.0)) + uint4(v, v >> 8, v >> 16, 255)) & 255) / 255.0; }\n"
MS = V + "%(mix)susing M = mesh<V, void, 4, 2, topology::triangle>;\n" \
     "[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float2 &at [[buffer(0)]], constant uint *k [[buffer(1)]]) {\n" \
     "    uint v = mixed(k); V o; o.pos = " + CORNER + "; o.color = " + COLOR + "; m.set_vertex(t, o);\n" \
     "    if (t < 2) { m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2); }\n" \
     "    if (t == 0) m.set_primitive_count(2); }\n"


def source(shape):
    """Without loops, which would keep the words in the function's own memory."""
    n, step = shape
    lines = [f"uint a{i} = k[{i}];" for i in range(n)]
    lines += [f"a{i} = a{i} * (a{(i * step + 3) % n} | 1) + r; r = r * 3 + a{(i * 5 + 1) % n};" for _ in range(2) for i in range(n)]
    return "static uint mixed(constant uint *k) {\n    uint r = 1;\n    " + "\n    ".join(lines) + "\n    return r;\n}\n"


def mixed(words, shape):
    n, step = shape
    a, r = list(words), 1
    for _ in range(2):
        for i in range(n):
            a[i] = (a[i] * (a[(i * step + 3) % n] | 1) + r) & 0xffffffff
            r = (r * 3 + a[(i * 5 + 1) % n]) & 0xffffffff
    return r


def rgb(value):
    return [value >> s & 255 for s in (0, 8, 16)]


def case(name, about, vertex, fragment, mesh=False):
    """vertex, fragment: whether each draw's function there computes with its words, by the draw's number."""
    c = Case(name, "modern", about, w=64, h=64)
    t, img, rng = c.texture(FMT), Image(64, 64, CLEAR), Random(name)
    pipes, draws = {}, []
    for d in range(SIDE * SIDE):
        kind = vertex(d), fragment(d)
        if kind not in pipes:
            fs = c.function(FS % dict(mix=source(MANY)) if kind[1] else FS_FLAT, "fragment")
            if mesh:
                pipes[kind] = mesh_pipe(c, c.function(MS % dict(mix=source(MANY)), "mesh"), fs, [FMT], threads=(0, 4))
            else:
                vs = c.function(VS % dict(mix=source(FEW) if kind[0] else "", value="mixed(k)" if kind[0] else "k[0]"), "vertex")
                pipes[kind] = c.pipeline(vs, fs, [FMT], topo=wire.TOPO_TRIANGLE)
        words = [[rng.getrandbits(32) for _ in range(MANY[0])] for _ in range(2)]
        x, y = CELL * (d % SIDE), CELL * (d // SIDE)
        draws.append(wire.pipeline(pipes[kind]))
        first, second = (c.buffer(u32(*w)) for w in words)
        if mesh:
            draws += [wire.mesh_bytes(MESH_STAGE, 0, f32(x, y)), wire.mesh_buffer(MESH_STAGE, 1, first)]
        else:
            draws += [wire.set_bytes(VERTEX, 0, f32(x, y)), wire.buffer(VERTEX, 1, first)]
        color = rgb(mixed(words[0], MANY if mesh else FEW) if mesh or kind[0] else words[0][0])
        if kind[1]:
            draws.append(wire.buffer(FRAGMENT, 1, second))
            color = [(a + b) & 255 for a, b in zip(color, rgb(mixed(words[1], MANY)))]
        draws.append(wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (4, 1, 1)) if mesh else wire.draw(wire.TRIANGLE_STRIP, 0, 4))
        # The fragment's sum also turns alpha round: 255 + 255 is 254 of 256.
        ref.fill_rect(img, x, y, x + CELL, y + CELL, (*(v / 255 for v in color), 254 / 255 if kind[1] else 1.0))
    c.commit(target_pass(t, 64, 64), *draws, wire.end())
    c.check("color", t, FMT, img)
    return c


ALWAYS, NEVER = lambda d: True, lambda d: False
CASES = [
    lambda: case("constants_spill_fragment", "16 draws whose fragment function mixes 200 constant words", NEVER, ALWAYS),
    lambda: case("constants_spill_vertex", "16 draws whose vertex function mixes 118 constant words", ALWAYS, NEVER),
    lambda: case("constants_spill_in_turn", "16 draws whose vertex function, fragment function, both or neither mix constant words",
                 lambda d: d & 1 > 0, lambda d: d & 2 > 0),
    lambda: case("constants_spill_mesh", "16 draws whose mesh function mixes 200 constant words", ALWAYS, NEVER, mesh=True),
]

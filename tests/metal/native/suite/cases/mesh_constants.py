"""Mesh and object functions whose compiler computes with their constants once a draw, before any thread runs: a product of two
matrices is enough for that. Each comes from a buffer of its own, and the buffers' addresses are what the program finds in memory of
its own: two take 32 bytes, three 48, twelve 112, and the 31 that a function can have 272. Every draw has other buffers, so a draw that
finds another's shows."""
from cases.arguments import FS_FLAT
from cases.common import *  # noqa: F401,F403
from cases.mesh_shapes import mesh_pipe
import wire
from wire import MESH_STAGE, OBJECT_STAGE

FMT = "BGRA8Unorm"
# Cells a side, a draw each, and the rectangle in one, in pixels.
FEW, MANY = (8, (1, 2, 7, 6)), (16, (1, 0, 3, 3))

# %(args)s: the constants, %(at)s: a corner's position, %(rect)s: the rectangle. The object function hands the corners on.
SOURCE = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
using M = mesh<V, void, 4, 2, topology::triangle>;
struct Payload { float4 at[4]; };
static float4 corner(uint t) { return float4(t & 1 ? %(x1)d : %(x0)d, t & 2 ? %(y1)d : %(y0)d, 0.0, 1.0); }
"""
MESH = SOURCE + """
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 &color [[buffer(30)]], %(args)s) {
    V v; v.pos = %(at)s; v.color = %(color)s; m.set_vertex(t, v);
    if (t < 2) { m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2); }
    if (t == 0) m.set_primitive_count(2);
}
"""
OBJECT = SOURCE + """
[[object]] void @FN@(object_data Payload &p [[payload]], mesh_grid_properties grid, uint t [[thread_index_in_threadgroup]], %(args)s) {
    p.at[t] = %(at)s;
    if (t == 0) grid.set_threadgroups_per_grid(uint3(1, 1, 1));
}
"""


def constants(n, of_object, cells=FEW, in_turn=False):
    """In turn: k0 * (k1 * v) instead of k0 * k1 * v, which needs no program."""
    (side, rect), cell = cells, 64 // cells[0]
    kind = "object" if of_object else "mesh"
    c = Case(f"mesh_{'object_' * of_object}constants_{'in_turn' if in_turn else n}", "modern",
             f"{side * side} draws whose {kind} function " + ("applies two constant matrices to a corner, one after the other" if in_turn
                                                               else f"computes the place of a rectangle with constants of {n} buffers"))
    t = c.texture(FMT)
    img = Image(64, 64, CLEAR)
    offsets = [f"k{i}" for i in range(2, n)]
    color = "1.0 - color" if n == 30 else "color"  # one address more for the program
    # The thirty are of two components, as the program has no registers for more. The one offset of three buffers has to be of four:
    # one of two is added per thread, and the program needs no more memory than for the two matrices.
    size, moved = ("2", f"float4({' + '.join(offsets)}, 0.0, 0.0)") if n == 30 else ("4", f"({' + '.join(offsets)})")
    args = ", ".join(f"constant float{'4x4' if i < 2 else size} &k{i} [[buffer({i})]]" for i in range(n))
    at = f"(k0 * k1) * {f'(corner(t) + {moved})' if offsets else 'corner(t)'}"
    more = dict(zip(("x0", "y0", "x1", "y1"), rect))
    if in_turn:
        at = "k0 * (k1 * corner(t))"
    if of_object:
        os_ = c.function(OBJECT % dict(more, args=args, at=at), "object")
        ms = c.function(MESH % dict(more, args="const object_data Payload &p [[payload]]", at="p.at[t]", color="color"), "mesh")
        p = mesh_pipe(c, ms, c.function(FS_FLAT, "fragment"), [FMT], object_=os_, threads=(4, 4), payload=64)
    else:
        p = mesh_pipe(c, c.function(MESH % dict(more, args=args, at=at, color=color), "mesh"), c.function(FS_FLAT, "fragment"), [FMT], threads=(0, 4))
    stage = OBJECT_STAGE if of_object else MESH_STAGE
    # The first matrix takes pixels to clip space, the second moves by what the others leave to the draw's cell.
    clip = c.buffer(f32(1 / 32, 0, 0, 0, 0, -1 / 32, 0, 0, 0, 0, 1, 0, -1, 1, 0, 1))
    data, draws = b"", []
    for d in range(side * side):
        x, y = cell * (d % side), cell * (d // side)
        steps = [(3 * i + d, 5 * i - d) for i in range(2, n)]
        x1, y1 = x - sum(s[0] for s in steps), y - sum(s[1] for s in steps)
        rgba = ((d % 4 + 1) / 5, (d // 4 % 4 + 1) / 5, (d // 16 % 4 + 1) / 5, 1.0)
        draws.append((len(data), [1.0 - v for v in rgba] if n == 30 and not of_object else rgba))
        data += f32(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x1, y1, 0, 1) + b"".join(f32(*s, 0, 0) + bytes(48) for s in steps)
        ref.fill_rect(img, x + rect[0], y + rect[1], x + rect[2], y + rect[3], rgba)
    table = c.buffer(data)
    words = [wire.mesh_buffer(stage, 0, clip)]
    for start, given in draws:
        words += [wire.mesh_buffer(stage, i, table, start + 64 * (i - 1)) for i in range(1, n)]
        words += [wire.mesh_bytes(MESH_STAGE, 30, f32(*given)), wire.draw_mesh_threadgroups((1, 1, 1), (4, 1, 1) if of_object else (1, 1, 1), (4, 1, 1))]
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), words, wire.end())
    c.check("color", t, FMT, img)
    return c


FLAG = "(flag != 0 ? to[t] : from[t])"


def flag(of_object):
    """One comparison with a constant is a program already."""
    kind = "object" if of_object else "mesh"
    c = Case(f"mesh_{'object_' if of_object else ''}constants_flag", "modern", f"a {kind} function chooses between two places by a constant flag")
    t, img = c.texture(FMT), Image(64, 64, CLEAR)
    args, more = "constant uint &flag [[buffer(0)]], const device float4 *from [[buffer(1)]], const device float4 *to [[buffer(2)]]", dict(x0=0, y0=0, x1=0, y1=0)
    if of_object:
        ms = c.function(MESH % dict(more, args="const object_data Payload &p [[payload]]", at="p.at[t]", color="color"), "mesh")
        p = mesh_pipe(c, ms, c.function(FS_FLAT, "fragment"), [FMT], object_=c.function(OBJECT % dict(more, args=args, at=FLAG), "object"), threads=(4, 4), payload=64)
    else:
        p = mesh_pipe(c, c.function(MESH % dict(more, args=args, at=FLAG, color="color"), "mesh"), c.function(FS_FLAT, "fragment"), [FMT], threads=(0, 4))
    stage, words = OBJECT_STAGE if of_object else MESH_STAGE, [wire.pipeline(p)]
    for d, on in enumerate((0, 1, 0x100, 0x80000000)):
        x, color = 16 * d, ((d + 1) / 5, 1.0, 0.0, 1.0)
        places = [f32(*(v for i in range(4) for v in ((x + (14 if i & 1 else 2)) / 32 - 1, 1 - (y + (16 if i & 2 else 0)) / 32, 0.0, 1.0))) for y in (4, 40)]
        words += [wire.mesh_bytes(stage, 0, u32(on)), *(wire.mesh_buffer(stage, 1 + i, c.buffer(b)) for i, b in enumerate(places)),
                  wire.mesh_bytes(MESH_STAGE, 30, f32(*color)), wire.draw_mesh_threadgroups((1, 1, 1), (4, 1, 1) if of_object else (1, 1, 1), (4, 1, 1))]
        ref.fill_rect(img, x + 2, 40 if on else 4, x + 14, 56 if on else 20, color)
    c.commit(target_pass(t, 64, 64), words, wire.end())
    c.check("color", t, FMT, img)
    return c


CASES = [lambda n=n, o=o: constants(n, o, MANY if n == 30 else FEW) for o in (False, True) for n in (2, 3, 12, 30)]
CASES += [lambda o=o: flag(o) for o in (False, True)] + [lambda: constants(2, False, in_turn=True)]

"""Render stages and a Metal dynamic library: a fragment function that calls it and writes several colours, and pipelines of which only one
stage calls it, while the other is linked against it all the same or knows nothing of it. The library's function turns the first three
components of a colour round, as often as its second argument says, in a loop."""
from cases.common import *  # noqa: F401,F403
from cases.modern_compute import compile_linked_stages
from wire import Attachment
import case as C
import wire

FMT = "RGBA8Unorm"
TURN = """
uint4 @DY@_turn(uint4 c, uint k);
uint4 @DY@_turn(uint4 c, uint k) { for (uint i = 0; i < (k & 3); i++) c = c.gbra; return c; }
"""
EXTERN = "extern uint4 @DY@_turn(uint4 c, uint k);\n"
# One triangle over the whole target; vid >> 2 is 0, which the compiler doesn't know. A vertex function that calls the library has its
# corner turned back by one call: without that the corners lie on a line and nothing is drawn.
VS = """
vertex float4 @FN@(uint vid [[vertex_id]]) {
    uint4 at = uint4(vid == 1, vid == 2, 0, 1);
    %s
    return float4(at.x ? 3.0 : -1.0, at.y ? 3.0 : -1.0, 0.0, 1.0);
}
"""
FS = """
struct O { %(out)s };
fragment O @FN@(float4 pos [[position]]%(args)s) {
    uint x = uint(pos.x), y = uint(pos.y);
    O o;
    %(body)s
    return o;
}
"""
CALLS, LINKED, PLAIN = "calls", "linked", "plain"


def turn(c, k):
    for _ in range(k & 3):
        c = (c[1], c[2], c[0], c[3])
    return c


def fragment(n, calls=True, read=False, discard=False):
    """Colour i is (4 x, 4 y, 50 i + 9, 255), turned x + i times; or, read, what the attachment holds, turned y + i times."""
    f = "@DY@_turn(%s, %s)" if calls else "%s + (%s & 0)"
    value = (lambda i: f % (f"uint4(round(d{i} * 255.0))", f"y + {i}")) if read else (lambda i: f % (f"uint4(4 * x, 4 * y, {50 * i + 9}, 255)", f"x + {i}"))
    return FS % dict(out=" ".join(f"float4 c{i} [[color({i})]];" for i in range(n)),
                     args="".join(f", float4 d{i} [[color({i})]]" for i in range(n)) if read else "",
                     body=("if ((x ^ y) & 1) discard_fragment(); " if discard else "") + " ".join(f"o.c{i} = float4({value(i)}) / 255.0;" for i in range(n)))


def stages(c, sources):
    """The functions of [(stage, source, how it stands to the library)], after the library's own LIB_NEW."""
    dy = f"s3d_{c.name}_dy"
    install, library = f"lib{dy}.metallib", C.PRELUDE + TURN.replace("@DY@", dy)
    names = [f"s3d_{c.name}_{stage[0]}s{i}" for i, (stage, _, _) in enumerate(sources)]
    full = [C.PRELUDE + ((EXTERN if how == CALLS else "") + s).replace("@DY@", dy).replace("@FN@", n) for n, (_, s, how) in zip(names, sources)]
    data, linked = compile_linked_stages([s for s, (_, _, how) in zip(full, sources) if how != PLAIN], library, install)
    c.functions[c.new_id()] = (f"{dy}0", "visible", library, ())   # Apple precheck: the library's source joins the case's one metallib
    c.records.append((wire.LIB_NEW, wire.u64(c.new_id(), len(data)) + data))
    linked, out = iter(linked), []
    for name, text, (stage, source, how) in zip(names, full, sources):
        if how == PLAIN:
            out.append(c.function(source, stage))
            continue
        lib, fn, binary = c.new_id(), c.new_id(), next(linked)
        c.records.append((wire.LIB_NEW, wire.u64(lib, len(binary)) + binary))
        c.records.append((wire.FUNC_NEW, wire.u64(fn, lib) + wire.u32(len(name), 0) + name.encode()))
        c.functions[fn] = (name, stage, text, ())
        out.append(fn)
    return out


def case(name, about, n, vertex=CALLS, fragments=CALLS, read=False, discard=False):
    c = Case(name, "modern", about, w=64, h=64)
    ts = [c.texture(FMT) for _ in range(n)]
    calls = fragments == CALLS
    sources = [("vertex", VS % ("at = @DY@_turn(at.brga, 1 + (vid & 4));" if vertex == CALLS else ""), vertex), ("fragment", fragment(n, calls, discard=discard), fragments)]
    if read:
        sources.append(("fragment", fragment(n, calls, read=True), fragments))
    v, *fs = stages(c, sources)
    pipes = [c.pipeline(v, f, [FMT] * n, topo=wire.TOPO_TRIANGLE) for f in fs]
    draws = [x for p in pipes for x in (wire.pipeline(p), wire.draw(TRIANGLE, 0, 3))]
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR) for t in ts], 64, 64), *draws, wire.end())
    for i, t in enumerate(ts):
        img = Image(64, 64, CLEAR)
        for y in range(64):
            for x in range(64):
                if discard and (x ^ y) & 1:
                    continue
                color = turn((4 * x, 4 * y, 50 * i + 9, 255), x + i if calls else 0)
                img[x, y] = tuple(v / 255 for v in (turn(color, y + i if calls else 0) if read else color))
        c.check(f"color{i}", t, FMT, img)
    return c


def colors(n):
    return lambda: case(f"dylib_colors_{n}", f"a fragment function writes {n} colours, each through a call into a dynamic library", n)


CASES = [
    *(colors(n) for n in (1, 2, 3, 4)),
    lambda: case("dylib_colors_read", "the second draw reads two colours and writes them back through a call into a dynamic library", 2, read=True),
    lambda: case("dylib_colors_discard", "a fragment function drops every other pixel and writes two colours through calls into a dynamic library", 2, discard=True),
    lambda: case("dylib_vertex_calls", "only the vertex function calls the dynamic library that both functions are linked against", 2, fragments=LINKED),
    lambda: case("dylib_fragment_calls", "only the fragment function calls the dynamic library that both functions are linked against", 1, vertex=LINKED),
    lambda: case("dylib_vertex_only", "the vertex function calls a dynamic library, the fragment function is linked against none", 2, fragments=PLAIN),
    lambda: case("dylib_fragment_only", "the fragment function calls a dynamic library, the vertex function is linked against none", 2, vertex=PLAIN),
]

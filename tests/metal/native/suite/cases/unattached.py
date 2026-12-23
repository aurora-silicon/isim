"""Render pipelines in passes with other colour attachments than they name. Metal draws them all: a colour the pass
has no attachment for is not stored, while the function's discard, its depth and the draw's depth and stencil writes
stay; and an attachment the pipeline does not name keeps what it held. (Metal's API validation, which no app ships
with, warns about both.) Maps' Look Around view draws so: its pipeline names BGRA8Unorm_sRGB and
its pass has a Depth32Float_Stencil8 attachment alone.

What such a pass wrote is shown by a second pass over the stored depth and stencil, which draws a colour where the
depth equals each value written, or the stencil the reference.
"""
from struct import pack

from cases.common import *  # noqa: F401,F403
from formats import DEPTH

FMT = "BGRA8Unorm"
Z, FUNCTION_Z, FAR = 0.5, 0.25, 1.0
RED, GREEN, BLUE = PALETTE[0], PALETTE[1], PALETTE[2]

# Both colours stored, the fragments of every other 8x8 cell discarded.
FS_DISCARD = """
struct V { float4 pos [[position]]; };
struct O { float4 c [[color(0)]]; @SECOND@ };
fragment O @FN@(V in [[stage_in]], constant float4 &c [[buffer(0)]]) {
    uint2 p = uint2(in.pos.xy) / 8u;
    if (((p.x + p.y) & 1u) != 0u) discard_fragment();
    O o; o.c = c; @STORE@ return o; }
"""
# The colour stored, and a depth of the function's own.
FS_DEPTH = """
struct O { float4 c [[color(0)]]; @SECOND@ float d [[depth(any)]]; };
fragment O @FN@(constant float4 &c [[buffer(0)]]) { O o; o.c = c; @STORE@ o.d = 0.25; return o; }
"""
# A triangle over the whole target, and a function that marks each sample it runs for.
VS_WHOLE = """
vertex float4 @FN@(uint v [[vertex_id]]) {
    return float4((v & 1u) != 0u ? 3.0 : -1.0, (v & 2u) != 0u ? 3.0 : -1.0, 0.5, 1.0); }
"""
FS_MARK = """
fragment void @FN@(float4 p [[position]], uint s [[sample_id]], device atomic_uint *seen [[buffer(0)]]) {
    atomic_fetch_or_explicit(&seen[uint(p.y) * 16u + uint(p.x)], 1u << s, memory_order_relaxed); }
"""
# The samples with an odd index discarded.
FS_DISCARD_ODD = """
fragment float4 @FN@(uint s [[sample_id]], constant float4 &c [[buffer(0)]]) {
    if ((s & 1u) != 0u) discard_fragment();
    return c; }
"""


def _source(source, second):
    """`source` with a colour 1 stored too, or without one."""
    return (source.replace("@SECOND@", "float2 e [[color(1)]];" if second else "")
            .replace("@STORE@", "o.e = float2(0.5, 0.25);" if second else ""))


def _cell(x, y):
    """Whether FS_DISCARD keeps the fragment."""
    return ((x // 8 + y // 8) & 1) == 0


class Scene:
    """Two draws, the discarding function's over the left half and the depth-writing one's over the right, at depth Z
    and always passing, through pipelines of `colors`; then what they left in the depth attachment, in colours."""

    def __init__(self, c, colors, depth="Depth32Float", second=False, samples=1):
        self.c, self.samples = c, samples
        raw = DEPTH[depth]
        self.formats = (raw, raw if depth == "Depth32Float_Stencil8" else 0)
        self.ds = c.texture(depth, samples=samples)
        discard = Quads(c, colors, *self.formats, samples=samples, fs=_source(FS_DISCARD, second))
        writes = Quads(c, colors, *self.formats, samples=samples, fs=_source(FS_DEPTH, second))
        self.draws = [(discard, discard.rect(0, 0, 32, 64, RED, z=Z)), (writes, writes.rect(32, 0, 64, 64, RED, z=Z))]

    def attachments(self, load=wire.CLEAR):
        """The depth attachment, cleared to FAR, and the stencil attachment, cleared to 0, stored."""
        at = lambda *clear: Attachment(self.ds, load=load, store=wire.STORE, clear=clear)
        return dict(depth=at(FAR, 0, 0, 0), stencil=at(0, 0, 0, 0) if self.formats[1] else None)

    def draw(self, *states):
        return [[q.bind(), states, q.draw(rect)] for q, rect in self.draws]

    def show(self):
        """The second pass: green where the depth is Z, blue where it is the function's, red where it is the clear."""
        c = self.c
        out = c.texture(FMT)
        q = Quads(c, [FMT], *self.formats, samples=self.samples)
        equal = c.depth_stencil("Equal", False)
        rects = [q.rect(0, 0, 64, 64, color, z=z) for color, z in ((GREEN, Z), (BLUE, FUNCTION_Z), (RED, FAR))]
        ms = c.texture(FMT, samples=self.samples) if self.samples > 1 else 0
        colors = [Attachment(ms or out, clear=CLEAR, resolve=out if ms else 0,
                             store=wire.RESOLVE if ms else wire.STORE)]
        c.commit(wire.render_pass(colors, 64, 64, samples=self.samples, **self.attachments(wire.LOAD)), q.bind(),
                 wire.dss(equal), [q.draw(r) for r in rects], wire.end())
        img = Image(64, 64, BLUE)
        for y in range(64):
            for x in range(32):
                img[x, y] = GREEN if _cell(x, y) else RED
        c.check("depth", out, FMT, img)


def depth_only(samples):
    c = Case("unattached_depth" + (f"_msaa_{samples}x" if samples > 1 else ""), "unattached",
             f"a BGRA8Unorm pipeline in a pass of a Depth32Float attachment alone, {samples} sample(s): its functions' "
             "discard and depth" + (", the discard of odd samples too" if samples > 1 else ""))
    s = Scene(c, [FMT], samples=samples)
    always = c.depth_stencil("Always", True)
    c.commit(wire.render_pass([], 64, 64, samples=samples, **s.attachments()), s.draw(wire.dss(always)), wire.end())
    s.show()
    if samples > 1:
        odd(c, samples)
    return c


def odd(c, samples):
    """The even samples alone hold the draw's depth: a draw that wants it covers half of each pixel."""
    dt, ms, out = c.texture("Depth32Float", samples=samples), c.texture(FMT, samples=samples), c.texture(FMT)
    raw = DEPTH["Depth32Float"]
    q = Quads(c, [FMT], raw, samples=samples, fs=FS_DISCARD_ODD)
    shown = Quads(c, [FMT], raw, samples=samples)
    rect, white = q.rect(0, 0, 64, 64, RED, z=Z), shown.rect(0, 0, 64, 64, (1.0, 1.0, 1.0, 1.0), z=Z)
    always, equal = c.depth_stencil("Always", True), c.depth_stencil("Equal", False)
    at = lambda load: Attachment(dt, load=load, store=wire.STORE, clear=(FAR, 0, 0, 0))
    c.commit(wire.render_pass([], 64, 64, samples=samples, depth=at(wire.CLEAR)), q.bind(), wire.dss(always),
             q.draw(rect), wire.end())
    c.commit(wire.render_pass([Attachment(ms, clear=CLEAR, resolve=out, store=wire.RESOLVE)], 64, 64, samples=samples,
                              depth=at(wire.LOAD)), shown.bind(), wire.dss(equal), shown.draw(white), wire.end())
    # Metal does not say how the resolve rounds the average of 255 and 0.
    c.check("odd_samples", out, FMT, Image(64, 64, (0.5, 0.5, 0.5, 1.0)), tol=1)


def depth_stencil():
    c = Case("unattached_depth_stencil", "unattached", "Maps' Look Around: a BGRA8Unorm_sRGB pipeline, and a blended "
             "one, in a pass of a Depth32Float_Stencil8 attachment alone: discard, the function's depth and the stencil")
    srgb = "BGRA8Unorm_sRGB"
    for at, color in enumerate((srgb, Color(srgb, True, "SourceAlpha", "OneMinusSourceAlpha", "Add", "Zero", "One"))):
        s = Scene(c, [color], "Depth32Float_Stencil8")
        replace = c.depth_stencil("Always", True, Stencil(passed="Replace"))
        c.commit(wire.render_pass([], 64, 64, **s.attachments()), s.draw(wire.dss(replace), wire.stencil_ref(7 + at)),
                 wire.end())
        s.show()
        # Where the stencil is the reference: every fragment that was not discarded.
        out = c.texture(FMT)
        q = Quads(c, [FMT], *s.formats)
        rect = q.rect(0, 0, 64, 64, GREEN)
        same = c.depth_stencil("Always", False, Stencil("Equal"))
        c.commit(wire.render_pass([Attachment(out, clear=CLEAR)], 64, 64, **s.attachments(wire.LOAD)), q.bind(),
                 wire.dss(same), wire.stencil_ref(7 + at), q.draw(rect), wire.end())
        img = Image(64, 64, GREEN)
        for y in range(64):
            for x in range(32):
                if not _cell(x, y):
                    img[x, y] = CLEAR
        c.check("stencil", out, FMT, img)
    return c


def second_color():
    c = Case("unattached_second_color", "unattached", "a pipeline of BGRA8Unorm and RG16Float in a pass of the first "
             "and a Depth32Float attachment: the first colour, the functions' discard and depth")
    s = Scene(c, [FMT, "RG16Float"], second=True)
    t = c.texture(FMT)
    always = c.depth_stencil("Always", True)
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 64, 64, **s.attachments()), s.draw(wire.dss(always)),
             wire.end())
    img = Image(64, 64, RED)
    for y in range(64):
        for x in range(32):
            if not _cell(x, y):
                img[x, y] = CLEAR
    c.check("color", t, FMT, img)
    s.show()
    return c


def unnamed_color():
    c = Case("unattached_pipeline_color", "unattached", "a pipeline of colour 0 alone in a pass of three colours, then "
             "one of colour 2 alone: the attachments a pipeline does not name keep what they held")
    formats = [FMT, "RG16Float", "RGBA8Unorm"]
    # What the three hold before: a clear, then a draw of all three over the left half.
    clears, held = [CLEAR, (0.25, 0.75, 0.0, 1.0), (0.0, 0.2, 0.4, 1.0)], [GREEN, (0.5, 0.125, 0.0, 1.0), PALETTE[6]]
    all_three = """
struct O { float4 a [[color(0)]]; float2 b [[color(1)]]; float4 c [[color(2)]]; };
fragment O @FN@(constant float4 *v [[buffer(0)]]) { O o; o.a = v[0]; o.b = v[1].xy; o.c = v[2]; return o; }
"""
    ts = [c.texture(f) for f in formats]
    first = Quads(c, formats, fs=all_three)
    zero = Quads(c, [FMT])
    two = Quads(c, [None, None, "RGBA8Unorm"], fs="""
struct O { float4 c [[color(2)]]; };
fragment O @FN@(constant float4 &c [[buffer(0)]]) { O o; o.c = c; return o; }
""")
    left = first.rect(0, 0, 32, 64, held[0])
    top = zero.rect(0, 0, 64, 32, RED)
    low = two.rect(0, 48, 64, 64, BLUE)
    c.commit(wire.render_pass([Attachment(t, clear=v) for t, v in zip(ts, clears)], 64, 64), first.bind(),
             wire.set_bytes(FRAGMENT, 0, b"".join(f32(*v) for v in held)), wire.draw(TRIANGLE, *left[:2], 1),
             zero.bind(), zero.draw(top), two.bind(), two.draw(low), wire.end())
    for at, (t, fmt) in enumerate(zip(ts, formats)):
        img = Image(64, 64, clears[at])
        ref.fill_rect(img, 0, 0, 32, 64, held[at])
        if at == 0:
            ref.fill_rect(img, 0, 0, 64, 32, RED)
        if at == 2:
            ref.fill_rect(img, 0, 48, 64, 64, BLUE)
        c.check(f"color{at}", t, fmt, img)
    return c



def none():
    c = Case("unattached_none", "unattached", "passes with no attachment, of 1 and of 4 samples by their "
             "defaultRasterSampleCount: a void fragment function marks each sample it runs for in its pixel's word",
             w=16, h=16)
    vs, fs = c.function(VS_WHOLE, "vertex"), c.function(FS_MARK, "fragment")
    for samples in (1, 4):
        seen = c.buffer(bytes(16 * 16 * 4))
        c.commit(wire.render_pass([], 16, 16, samples=samples), wire.pipeline(c.pipeline(vs, fs, (), samples=samples)),
                 wire.buffer(FRAGMENT, 0, seen), wire.draw(TRIANGLE, 0, 3), wire.end())
        c.check_buffer(f"samples_{samples}x", seen, 0, pack("<I", (1 << samples) - 1) * 256,
                       wire.spec(wire.UNSIGNED, 4, 4, 64))
    return c


CASES = [lambda: depth_only(1), lambda: depth_only(4), depth_stencil, second_color, unnamed_color, none]

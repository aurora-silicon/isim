"""Alpha to coverage in a pass with several samples, where the draw writes depth too.

Metal derives a mask from colour 0's alpha, which holds for all attachments: colour, depth and stencil (Apple's page of
MTLRenderPipelineDescriptor). Alpha 0 leaves out every sample and alpha 1 none; which ones an alpha in between leaves out is up to the
GPU. So no sample is named here. What must hold for every alpha: a sample that got the draw's depth has the draw's colour in every
attachment, and a sample that did not keeps the old colours. With 4 and 8 samples an alpha near a half must leave out some of a
pixel's samples and not all, or the case would see nothing; msaa_a2c_4x asks for the same.

A driver can lose this: mesa#3978 did on an M5, where the samples left out got a blended colour but no depth.

The picture has a column for each alpha, twice: over the cleared attachments, and over an opaque draw of the same colour and depth.
Its rows:

  0  the function writes [[depth]], plain colours
  1  the same, blended
  2  the depth of the triangle itself, plain colours
  3  the same, blended

Behind that draw three more write alpha alone: 0 everywhere, then one value where the depth is the draw's and another where it is the
old one. So a sample's alpha says which depth it has and its other channels which draw's colour, and a last pass compares the two,
sample by sample."""
from cases.common import *  # noqa: F401,F403
from formats import DEPTH
import case as C
import wire

FMT, D32 = "RGBA8Unorm", DEPTH["Depth32Float"]
ALPHAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
COLUMN, ROW = 8, 16
W, H = 2 * COLUMN * len(ALPHAS), 4 * ROW
OLD, NEW = (0.2, 0.2, 0.2), (0.6, 0.0, 0.4)
FAR, NEAR = 0.75, 0.25
DEEP, KEPT = 1.0, 0.6       # the alpha of a sample with the draw's depth, and of one with the old one
STEP = 20                   # of 255, for each sample in the "count" picture
ALPHA = 1                   # of MTLColorWriteMask
ADD = dict(blend=True, src="One", dst="One")

FS_DRAW = """
struct U { float4 c; float z; };
struct O { float4 c [[color(0)]];@SECOND@@DEPTH@ };
fragment O @FN@(constant U &u [[buffer(0)]]) { O o; o.c = u.c;@SET@ return o; }
"""
FS_SHOW = """
struct O { float4 agree [[color(0)]]; float4 count [[color(1)]]; };
static bool is(float3 a, float3 b) { return all(fabs(a - b) < 0.5 / 255.0); }
fragment O @FN@(float4 at [[position]], texture2d_ms<float> first [[texture(0)]], texture2d_ms<float> second [[texture(1)]],
                constant float4 *want [[buffer(0)]]) {
    uint2 p = uint2(at.xy);
    float3 drawn = want[1 + (p.y / @ROW@u & 1u)].rgb;
    uint n = first.get_num_samples(), wrong = 0, got = 0;
    for (uint s = 0; s < n; s++) {
        float4 a = first.read(p, s);
        bool deep = a.a > 0.8, kept = a.a > 0.4 && !deep, is_new = is(a.rgb, drawn), is_old = is(a.rgb, want[0].rgb);
@TWO@
        wrong += !(deep && is_new) && !(kept && is_old);
        got += is_new; }
    O o; o.agree = wrong == 0 ? float4(0, 1, 0, 1) : float4(float(wrong) * @STEP@.0 / 255.0, 0, 0, 1);
    o.count = float4(float3(float(got) * @STEP@.0 / 255.0), 1); return o; }
"""
TWO = """        float4 b = second.read(p, s);
        is_new = is_new && is(b.rgb, want[3 + (p.y / @ROW@u & 1u)].rgb); is_old = is_old && is(b.rgb, want[0].rgb);"""


def fill(source, **words):
    for word, text in words.items():
        source = source.replace(f"@{word}@", text)
    return source.replace("@ROW@", str(ROW)).replace("@STEP@", str(STEP))


def scene(n, two=False):
    """`two`: a second colour, whose alpha says nothing: it is 1 where the first one's leaves samples out. It is blended where the
    first is plain and plain where that is blended."""
    c = Case("a2c_depth_" + "two_" * two + f"{n}x", "a2c_depth", f"alpha to coverage beside a depth write, {n} samples, "
             + ("two colours, one of them blended" if two else "plain and blended") + ", over a clear and over a draw: each sample has "
             "the draw's colour and depth or neither", w=W, h=H)
    ms = [c.texture(FMT, samples=n) for _ in range(1 + two)]
    vs = c.function(C.VS_POS, "vertex")
    functions = [c.function(fill(FS_DRAW, SECOND=" float4 d [[color(1)]];" * two, DEPTH=" float z [[depth(any)]];" * writes,
                                 SET=" o.d = float4(u.c.rgb, 1.0);" * two + " o.z = u.z;" * writes), "fragment") for writes in (True, False)]
    kw = dict(depth=D32, samples=n)
    draws = [c.pipeline(vs, functions[i // 2], [Color(FMT, **(ADD if i % 2 else {}))] + [Color(FMT, **({} if i % 2 else ADD))] * two,
                        a2c=True, **kw) for i in range(4)]
    solid = c.pipeline(vs, functions[1], [FMT] * (1 + two), **kw)
    mark = c.pipeline(vs, c.function(C.FS_CONST, "fragment"), [Color(FMT, mask=ALPHA)] + [Color(FMT, mask=0)] * two, **kw)
    always, less, anywhere, equal = (c.depth_stencil(*state) for state in (("Always", True), ("Less", True), ("Always", False), ("Equal", False)))

    rects, blocks = [], []

    def rect(x0, y0, x1, y1, color, alpha, z, own=0.0):
        rects.extend((x, y, z) for x, y in ref.rect_tris(x0, y0, x1, y1))
        blocks.append(f32(*color, alpha, own).ljust(256, b"\0"))
        return [wire.buffer_offset(FRAGMENT, 0, 256 * (len(blocks) - 1)), wire.draw(TRIANGLE, len(rects) - 6, 6)]

    behind = rect(W // 2, 0, W, H, OLD, 0.0, FAR)
    # The function's own depth is the one that counts; the triangle's, which passes the test too, lies between the two.
    cells = [[rect(COLUMN * k, ROW * i, COLUMN * (k + 1), ROW * (i + 1), NEW, alpha, NEAR if i >= 2 else (NEAR + FAR) / 2, NEAR)
              for k, alpha in enumerate(ALPHAS * 2)] for i in range(4)]
    marks = [rect(0, 0, W, H, BLACK[:3], alpha, z) for alpha, z in ((0.0, FAR), (DEEP, NEAR), (KEPT, FAR))]
    bind = lambda pid: [wire.pipeline(pid), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, ub)]
    vb, ub = c.buffer(clip_positions(rects, W, H)), c.buffer(b"".join(blocks))
    zs = Attachment(c.texture("Depth32Float", samples=n), clear=(FAR, 0, 0, 0), store=wire.STORE_DONT_CARE)
    c.commit(wire.render_pass([Attachment(t, clear=(*OLD, 0.0)) for t in ms], W, H, depth=zs, samples=n),
             bind(solid), wire.dss(always), behind, wire.dss(less), [[bind(p), row] for p, row in zip(draws, cells)],
             bind(mark), wire.dss(anywhere), marks[0], wire.dss(equal), marks[1:], wire.end())

    blended = tuple(a + b for a, b in zip(OLD, NEW))
    want = float4s([OLD, NEW, blended, blended, NEW])
    shown = [c.texture(FMT) for _ in range(2)]
    show = c.pipeline(vs, c.function(fill(FS_SHOW, TWO=fill(TWO) if two else ""), "fragment"), [FMT] * 2, topo=wire.TOPO_TRIANGLE)
    whole = c.buffer(clip_positions(ref.rect_tris(0, 0, W, H), W, H))
    c.commit(wire.render_pass([Attachment(t, clear=PALETTE[5]) for t in shown], W, H), wire.pipeline(show), wire.buffer(VERTEX, 0, whole),
             wire.set_bytes(FRAGMENT, 0, want), [wire.texture(FRAGMENT, i, ms[i % len(ms)]) for i in range(2)],
             wire.draw(TRIANGLE, 0, 6), wire.end())
    c.check("agree", shown[0], FMT, Image(W, H, (0.0, 1.0, 0.0, 1.0)))
    for label, alphas, tol in (("all_or_none", (0.0, 1.0), 0), ("some", (0.4, 0.6), (n // 2 - 1) * STEP)):
        if label == "some" and n < 4:
            continue
        img = Image(W, H, None)
        for k, alpha in enumerate(ALPHAS * 2):
            if alpha in alphas:
                count = n * STEP * (alpha if label == "all_or_none" else 0.5) / 255.0
                ref.fill_rect(img, COLUMN * k, 0, COLUMN * (k + 1), H, (count, count, count, 1.0))
        c.check(label, shown[1], FMT, img, tol=tol)
    return c


def make(n, two):
    def build():
        return scene(n, two)
    build.__name__ = "two_" * two + f"{n}x"
    return build


CASES = [make(n, two) for two in (False, True) for n in (2, 4, 8)]

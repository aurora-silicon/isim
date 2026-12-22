"""What Safari's WebGL (WebKit's ANGLE) asks of a render pipeline and no other family draws.

ANGLE gives every main-pass vertex function a [[point_size]] output, whatever is drawn, one buffer per attribute, its
uniforms at buffers 17 and 19, and every fragment function a [[sample_mask]] output beside the colour. It draws a page
with antialiasing into a 4-sample RGBA8Unorm target with Depth32Float, blends into that target, stores its samples and
averages them in a fragment function (texture2d_ms) for the picture Safari composites. three.js renders its environment
into the faces and levels of RGBA16Float cube maps and reads them back at a level of its choice.

Each case adds one of these to the one before, so the first that fails names the state. Colours and alphas are chosen
so that every blend result is a unorm8 step: a pixel whose samples agree is exact, and so is each single sample the
`split` checks read; the average of samples that differ has msaa.py's tolerance of 1 LSB.
"""
from cases.common import *  # noqa: F401,F403
from cases import blend_util as B
from cases.msaa import MS, X, _q
from formats import DEPTH
from struct import pack

FMT = "RGBA8Unorm"
D32 = DEPTH["Depth32Float"]
W = H = 64
ALL = 0xffffffff
OVER = dict(blend=True, src="SourceAlpha", dst="OneMinusSourceAlpha", src_a="One", dst_a="OneMinusSourceAlpha")

HEAD = """
struct U { float4x4 mvp; float4 rgba; };
struct A { float2 range; uint flip; uint misc; uint coverage; uint pad[11]; };
struct V { float3 a [[user(locn0)]]; float2 uv [[user(locn1)]]; float3 b [[user(locn2)]]; float4 pos [[position]];
           %s };
"""
SIZE = "float size [[point_size]];"
VS = """
struct I { float3 p [[attribute(0)]]; float3 c [[attribute(1)]]; float2 uv [[attribute(2)]]; };
vertex V @FN@(I in [[stage_in]], constant U &u [[buffer(19)]], constant A &a [[buffer(17)]]) {
    V o; o.pos = u.mvp * float4(in.p, 1.0); if (a.misc & 1u) o.pos.z = -o.pos.z;
    o.a = float3(in.c.xy, 0.5); o.b = float3(in.c.z, 0.25, 0.75); o.uv = in.uv; %s return o; }
"""
# A varying that arrives in another's place, or not at all, paints magenta.
BODY = """
    float4 c = float4(in.a.xy, in.b.x, u.rgba.a);
    if (any(fabs(float3(in.a.z, in.b.yz) - float3(0.5, 0.25, 0.75)) > 0.01) ||
        any(fabs(in.uv * 64.0 - in.pos.xy) > 0.51)) c = float4(1.0, 0.0, 1.0, 1.0);
"""
FS = """
fragment float4 @FN@(V in [[stage_in]], constant U &u [[buffer(19)]], constant A &a [[buffer(17)]]) {
""" + BODY + " return c; }"
FS_MASK = """
struct O { float4 c [[color(0)]]; uint mask [[sample_mask]]; };
fragment O @FN@(V in [[stage_in]], constant U &u [[buffer(19)]], constant A &a [[buffer(17)]]) {
""" + BODY + " O o; o.c = c; o.mask = a.coverage; return o; }"

BLIT = """
struct P { float4 src; int level; int layer; bool luminance; uchar pad[7]; };
struct V { float4 pos [[position]]; float2 uv [[user(locn1), center_no_perspective]]; };
"""
VS_BLIT = BLIT + """
vertex V @FN@(uint vid [[vertex_id]], constant P &p [[buffer(0)]]) {
    bool2 far = bool2(uint2(vid) & uint2(2, 1));
    V o; o.pos = float4(select(float2(-1.0), float2(1.0), far), 0.0, 1.0); o.uv = select(p.src.xy, p.src.zw, far);
    return o; }
"""
FS_BLIT = BLIT + """
fragment float4 @FN@(V in [[stage_in]], texture2d_ms<float> t [[texture(0)]], constant P &p [[buffer(0)]]) {
    uint2 at = uint2(in.uv * float2(uint2(t.get_width(), t.get_height())));
    uint n = t.get_num_samples();
    float4 c = 0.0;
    for (uint i = 0; i < n; i++) c += t.read(at, i);
    c /= float(n);
    if (p.luminance) c.gb = c.r;
    return c; }
"""
# Each sample of a pixel on a pixel of its own, 2x2 for the 4.
FS_SPLIT = BLIT + """
fragment float4 @FN@(V in [[stage_in]], texture2d_ms<float> t [[texture(0)]], constant P &p [[buffer(0)]]) {
    uint2 at = uint2(in.pos.xy);
    return t.read(at / 2u, (at.y & 1u) * 2u + (at.x & 1u)); }
"""


class Draws:
    """Rectangles the way ANGLE binds them: positions, colours and texture coordinates in a buffer each, and one
    256-byte block a draw for the uniforms at 19 and 17."""

    def __init__(self, c):
        self.c, self.p, self.col, self.uv, self.blocks, self.bufs = c, [], [], [], [], None

    def rect(self, r, rgba, z=0.0, mask=ALL):
        start, pts = len(self.p), ref.rect_tris(*r)
        self.p += [(2.0 * float(x) / W - 1.0, 1.0 - 2.0 * float(y) / H, z) for x, y in pts]
        self.col += [rgba[:3]] * len(pts)
        self.uv += [(float(x) / W, float(y) / H) for x, y in pts]
        self.blocks.append((rgba, mask))
        return start, len(pts), len(self.blocks) - 1

    def bind(self, pid):
        if self.bufs is None:
            c, eye = self.c, f32(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
            self.bufs = [c.buffer(b"".join(f32(*v) for v in vs)) for vs in (self.p, self.col, self.uv)]
            self.user = c.buffer(b"".join((eye + f32(*rgba)).ljust(256, b"\0") for rgba, _ in self.blocks))
            self.angle = c.buffer(b"".join((f32(0, 1) + u32(0, 0, mask)).ljust(256, b"\0") for _, mask in self.blocks))
        return [wire.pipeline(pid)] + [wire.buffer(VERTEX, k, b) for k, b in enumerate(self.bufs)] + \
               [wire.buffer(s, k, b) for s in (VERTEX, FRAGMENT) for k, b in ((19, self.user), (17, self.angle))]

    def draw(self, h):
        start, count, block = h
        return [wire.buffer_offset(s, k, 256 * block) for s in (VERTEX, FRAGMENT) for k in (19, 17)] + \
               [wire.draw(TRIANGLE, start, count)]


class Model(MS):
    """msaa.py's samples, with a blended draw."""

    def over(self, geom, rgba, mask=ALL, depth=None, z=0.0):
        old, new, att = [list(p) for p in self.s], object(), Color(FMT, **OVER)
        self.draw(geom, new, mask, depth, z)
        for i, samples in enumerate(self.s):
            for s, v in enumerate(samples):
                if v is new:
                    samples[s] = B.blend(att, rgba, old[i][s])
                    if not B.exact(FMT, samples[s]):
                        raise ValueError(f"{rgba} over {old[i][s]} is no unorm8 step")

    def split(self):
        img = Image(2 * self.w, 2 * self.h, None)
        for y in range(img.h):
            for x in range(img.w):
                img[x, y] = self.s[(y // 2) * self.w + x // 2][(y & 1) * 2 + (x & 1)]
        return img


def check_average(c, label, tex, fmt, model):
    same, mixed = model.expect()
    c.check(label, tex, fmt, same)
    if any(p is not None for p in mixed.px):
        c.check(label + "_partial", tex, fmt, mixed, tol=1)


VD = C.VertexDescriptor([(0, 12, wire.STEP_VERTEX, 1), (1, 12, wire.STEP_VERTEX, 1), (2, 8, wire.STEP_VERTEX, 1)],
                        [(0, "Float3", 0, 0), (1, "Float3", 0, 1), (2, "Float2", 0, 2)])
# (rectangle, colour, depth, mask) of the opaque draws, then of the blended ones over them. The edges at odd
# sixteenths cut pixels into samples; every second mask leaves samples out.
OPAQUE = [((0, 0, 64, 64), PALETTE[2], 0.9, ALL), ((4 + 3 * X, 4 + 5 * X, 40 + 7 * X, 36 + 9 * X), PALETTE[0], 0.5, ALL),
          ((24 + 11 * X, 20 + 3 * X, 60 + X, 58 + 13 * X), PALETTE[1], 0.6, 0b0111)]
BLENDED = [((10 + 5 * X, 12 + 7 * X, 30 + 9 * X, 60 + 3 * X), (1.0, 1.0, 0.0, 0.4), 0.55, ALL),
           ((36 + 13 * X, 8 + X, 62 + 5 * X, 52 + 11 * X), (0.0, 1.0, 1.0, 0.6), 0.4, 0b1011)]


def scene(name, about, samples=4, mask=False, depth=False, size=False, blend=True, end="resolve"):
    """OPAQUE, then BLENDED. end: the attachment's own resolve, ANGLE's averaging pass in the same command buffer
    (blit), in the next one (blit_later), or every sample by itself (split)."""
    c = Case("webgl_" + name, "webgl", about, w=W, h=H)
    head = HEAD % (SIZE if size else "")
    vs = c.function(head + VS % ("o.size = 1.0;" if size else ""), "vertex")
    fs = c.function(HEAD % "" + (FS_MASK if mask else FS), "fragment")
    kw = dict(samples=samples, vd=VD, depth=D32 if depth else 0)
    solid = c.pipeline(vs, fs, [FMT], **kw)
    over = c.pipeline(vs, fs, [Color(FMT, **OVER)], **kw) if blend else solid
    d, m = Draws(c), Model(samples, W, H)
    test = c.depth_stencil("LessEqual", True) if depth else 0
    test_only = c.depth_stencil("LessEqual", False) if depth else 0
    solids, overs = [], []
    for r, rgba, z, keep in OPAQUE:
        keep = keep if mask else ALL
        solids.append(d.rect(r, rgba, z, keep))
        m.draw(("rect",) + r, rgba, mask=keep, depth=("LessEqual", True) if depth else None, z=z)
    for r, rgba, z, keep in BLENDED if blend else ():
        keep = keep if mask else ALL
        overs.append(d.rect(r, rgba, z, keep))
        m.over(("rect",) + r, rgba, mask=keep, depth=("LessEqual", False) if depth else None, z=z)
    out = c.texture(FMT)
    ms = c.texture(FMT, samples=samples) if samples > 1 else out
    att = Attachment(ms, clear=CLEAR, store=wire.RESOLVE, resolve=out) if samples > 1 and end == "resolve" else \
        Attachment(ms, clear=CLEAR, store=wire.STORE)
    zs = Attachment(c.texture("Depth32Float", samples=samples), clear=(1.0, 0, 0, 0), store=wire.STORE_DONT_CARE) \
        if depth else None
    draws = [wire.render_pass([att], W, H, depth=zs, samples=samples), d.bind(solid), wire.dss(test) if depth else [],
             [d.draw(h) for h in solids], d.bind(over) if blend else [], wire.dss(test_only) if depth else [],
             [d.draw(h) for h in overs], wire.end()]
    if end == "resolve":
        c.commit(draws)
        check_average(c, "color", out, FMT, m)
        return c
    n, fmt = 2 if end == "split" else 1, "BGRA8Unorm"
    shown = c.texture(fmt, n * W, n * H)
    blit = c.pipeline(c.function(VS_BLIT, "vertex"), c.function(FS_SPLIT if end == "split" else FS_BLIT, "fragment"),
                      [fmt], topo=wire.TOPO_TRIANGLE)
    params = f32(0, 1, 1, 0) + u32(0, 0, 0, 0)
    read = [wire.render_pass([Attachment(shown, clear=PALETTE[5])], n * W, n * H), wire.pipeline(blit),
            wire.set_bytes(VERTEX, 0, params), wire.set_bytes(FRAGMENT, 0, params), wire.texture(FRAGMENT, 0, ms),
            wire.draw(wire.TRIANGLE_STRIP, 0, 4), wire.end()]
    if end == "blit_later":
        c.commit(draws)
        c.commit(read)
    else:
        c.commit(draws, read)
    if end == "split":
        c.check("samples", shown, fmt, m.split())
    else:
        check_average(c, "average", shown, fmt, m)
    return c


def blend_1x():
    return scene("blend_1x", "ANGLE's buffers and varyings, 1 sample: opaque rectangles, then two blended ones", 1)


def point_size_1x():
    return scene("point_size_1x", "blend_1x with a [[point_size]] output on the triangles' vertex function", 1, size=True)


def blend_4x():
    return scene("blend_4x", "blend_1x into 4 samples, resolved by the attachment")


def point_size_4x():
    return scene("point_size_4x", "blend_4x with the [[point_size]] output", size=True)


def mask_4x():
    return scene("mask_4x", "opaque rectangles into 4 samples with a [[sample_mask]] output, Depth32Float", mask=True,
                 depth=True, blend=False)


def blend_mask_4x():
    return scene("blend_mask_4x", "blend_4x with a [[sample_mask]] output, all samples or 3 of the 4", mask=True)


def blend_mask_depth_4x():
    return scene("blend_mask_depth_4x", "blend_mask_4x with a Depth32Float test, off for writes while blending",
                 mask=True, depth=True)


def read_4x():
    return scene("read_4x", "opaque rectangles into 4 samples, averaged by a texture2d_ms read in the next pass of the "
                 "command buffer, over get_num_samples()", blend=False, end="blit")


def read_4x_later():
    return scene("read_4x_later", "read_4x with the averaging pass in a command buffer of its own", blend=False,
                 end="blit_later")


def read_4x_split():
    return scene("read_4x_split", "every sample of blend_4x by itself, exact, through a texture2d_ms read", end="split")


def main_pass():
    return scene("main_pass", "a page's frame: opaque and blended draws with [[point_size]] and [[sample_mask]] outputs "
                 "into 4 samples with Depth32Float, then ANGLE's averaging pass", mask=True, depth=True, size=True,
                 end="blit")


def main_pass_split():
    return scene("main_pass_split", "main_pass with every sample checked by itself, exact", mask=True, depth=True,
                 size=True, end="split")


FS_SAMPLES = """
struct V { float4 pos [[position]]; };
struct O { float4 c [[color(0)]]; uint mask [[sample_mask]]; };
fragment O @FN@(V in [[stage_in]], constant uint &keep [[buffer(0)]]) {
    uint n = get_num_samples(), mask = ALL_SAMPLES;
    float4 c = float4(1.0, 0.0, 1.0, 1.0);
    switch (n) {
    case 1: c = float4(0.0, 1.0, 0.0, 1.0); break;
    case 2: c = float4(0.0, 0.0, 1.0, 1.0); mask &= 3u; break;
    case 4: c = float4(1.0, 1.0, 0.0, 1.0); mask &= 15u; break;
    case 8: c = float4(1.0, 0.0, 0.0, 1.0); break;
    }
    O o; o.c = c; o.mask = keep == 0u ? mask : keep; return o; }
""".replace("ALL_SAMPLES", "0xffffffffu")


def num_samples():
    c = Case("webgl_num_samples", "webgl", "get_num_samples() in a fragment function (ANGLE's coverage code switches on "
             "it), the same function in pipelines of 1, 2 and 4 samples", w=16, h=16)
    vs, fs = c.function(C.VS_POS, "vertex"), c.function(FS_SAMPLES, "fragment")
    vb = c.buffer(clip_positions(ref.rect_tris(2, 3, 13, 12), 16, 16))
    for n, color in ((1, PALETTE[1]), (2, PALETTE[2]), (4, PALETTE[3])):
        out = c.texture(FMT)
        att = Attachment(out, clear=CLEAR) if n == 1 else \
            Attachment(c.texture(FMT, samples=n), clear=CLEAR, store=wire.RESOLVE, resolve=out)
        c.commit(wire.render_pass([att], 16, 16, samples=n), wire.pipeline(c.pipeline(vs, fs, [FMT], samples=n)),
                 wire.buffer(VERTEX, 0, vb), wire.set_bytes(FRAGMENT, 0, u32(0)), wire.draw(TRIANGLE, 0, 6), wire.end())
        img = Image(16, 16, CLEAR)
        ref.fill_rect(img, 2, 3, 13, 12, color)
        c.check(f"samples_{n}", out, FMT, img)
    return c


HALF = "RGBA16Float"
# The direction through a cube face's (u, v), as Metal lays the faces out.
DIRECTION = """
static float3 toward(uint face, float2 uv) {
    float2 s = uv * 2.0 - 1.0;
    switch (face) {
    case 0: return float3(1.0, -s.y, -s.x);
    case 1: return float3(-1.0, -s.y, s.x);
    case 2: return float3(s.x, 1.0, s.y);
    case 3: return float3(s.x, -1.0, -s.y);
    case 4: return float3(s.x, -s.y, 1.0);
    }
    return float3(-s.x, -s.y, -1.0); }
struct V { float4 pos [[position]]; };
"""
FS_CUBE = DIRECTION + """
struct F { uint face; float size; float lod; float add; };
fragment float4 @FN@(V in [[stage_in]], texturecube<float> t [[texture(0)]], sampler s [[sampler(0)]],
                     constant F &f [[buffer(0)]]) {
    return t.sample(s, toward(f.face, in.pos.xy / f.size), level(f.lod)) + float4(f.add, 0.0, 0.0, 0.0); }
"""
# 6 columns of 8x8 cells for the faces, one row for each level read (halves: between two levels).
FS_CUBE_SHOW = DIRECTION + """
fragment float4 @FN@(V in [[stage_in]], texturecube<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    uint2 p = uint2(in.pos.xy);
    return t.sample(s, toward(p.x / 8u, (float2(p % 8u) + 0.5) / 8.0), level(float(p.y / 8u) * 0.5)); }
"""


def cube_levels():
    """PMREM's shape: every face and level of a half-float cube drawn on its own, a second cube filled from the first at
    a chosen level, both read afterwards, all in one command buffer."""
    size, levels = 32, 3
    c = Case("webgl_cube_levels", "webgl", "render into the 6 faces and 3 levels of an RGBA16Float cube, copy it face by "
             "face into a second cube through a sampler with level(), then read both at whole and half levels", w=48, h=40)

    def value(cube, face, lvl):
        return ((face + 1) / 8 + cube / 64, (lvl + 1) / 4, (face * 3 + lvl) / 32, 1.0)
    cubes = [c.texture(HALF, size, size, ttype=wire.TEX_CUBE, mips=levels) for _ in range(2)]
    full = [(-1.0, 1.0), (3.0, 1.0), (-1.0, -3.0)]
    vb = c.buffer(b"".join(f32(x, y, 0.0, 1.0) for x, y in full))
    vs = c.function(C.VS_POS, "vertex")
    fill = c.pipeline(vs, c.function(C.FS_CONST, "fragment"), [HALF])
    copy = c.pipeline(vs, c.function(FS_CUBE, "fragment"), [HALF])
    show = c.pipeline(vs, c.function(FS_CUBE_SHOW, "fragment"), [HALF])
    smp = c.sampler(wire.LINEAR, wire.LINEAR, wire.MIP_LINEAR)
    outs = [c.texture(HALF) for _ in cubes]
    cmds = []
    for lvl in range(levels):
        for face in range(6):
            n = size >> lvl
            cmds += [wire.render_pass([Attachment(cubes[0], level=lvl, slice=face, clear=PALETTE[5])], n, n),
                     wire.pipeline(fill), wire.buffer(VERTEX, 0, vb),
                     wire.set_bytes(FRAGMENT, 0, f32(*value(0, face, lvl))), wire.draw(TRIANGLE, 0, 3), wire.end()]
    for lvl in range(levels):
        for face in range(6):
            n = size >> lvl
            cmds += [wire.render_pass([Attachment(cubes[1], level=lvl, slice=face, clear=PALETTE[5])], n, n),
                     wire.pipeline(copy), wire.buffer(VERTEX, 0, vb), wire.texture(FRAGMENT, 0, cubes[0]),
                     wire.sampler(FRAGMENT, 0, smp),
                     wire.set_bytes(FRAGMENT, 0, u32(face) + f32(n, lvl, 1 / 64)), wire.draw(TRIANGLE, 0, 3), wire.end()]
    for cube, out in zip(cubes, outs):
        cmds += [wire.render_pass([Attachment(out, clear=PALETTE[5])], c.w, c.h), wire.pipeline(show),
                 wire.buffer(VERTEX, 0, vb), wire.texture(FRAGMENT, 0, cube), wire.sampler(FRAGMENT, 0, smp),
                 wire.draw(TRIANGLE, 0, 3), wire.end()]
    c.commit(cmds)
    # The copy filters across a face's edge into its neighbours, so the outermost texels of a face mix; the cells look
    # at the texels inside. A half level is the mean of two levels, exact in half floats.
    for k, out in enumerate(outs):
        img = Image(c.w, c.h, None)
        for y in range(c.h):
            for x in range(c.w):
                if not (2 <= x % 8 < 6 and 2 <= y % 8 < 6):
                    continue
                lo, hi = (y // 8) // 2, (y // 8 + 1) // 2
                img[x, y] = tuple((a + b) / 2 for a, b in zip(value(k, x // 8, lo), value(k, x // 8, hi)))
        c.check(f"cube_{k}", out, HALF, img)
    return c


FS_NOISE = """
struct V { float4 pos [[position]]; };
fragment float4 @FN@(V in [[stage_in]]) { uint2 p = uint2(in.pos.xy) / 8u; return float4(float(p.x + p.y * 8u) / 64.0, 0.0, 0.0, 1.0); }
"""
FS_NOISE_SHOW = """
struct V { float4 pos [[position]]; };
fragment float4 @FN@(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    uint2 p = uint2(in.pos.xy);
    return float4(t.sample(s, (float2(p % 16u) + 0.5) / 8.0, level(float(p.x / 16u) * 0.5)).r, 0.0, 0.0, 1.0); }
"""


def noise_levels():
    """three.js's Sky bakes its cloud noise once on the GPU: an R16Float target, its mipmaps generated, then read
    with a repeating trilinear sampler at a computed level."""
    c = Case("webgl_noise_levels", "webgl", "render an R16Float texture, generate its mipmaps, read levels 0 to 3 and "
             "halfway between them with a repeating trilinear sampler", w=112, h=16)
    fmt = "R16Float"
    noise, out = c.texture(fmt, 64, 64, mips=7), c.texture(HALF)
    vb = c.buffer(b"".join(f32(x, y, 0.0, 1.0) for x, y in [(-1.0, 1.0), (3.0, 1.0), (-1.0, -3.0)]))
    vs = c.function(C.VS_POS, "vertex")
    bake = c.pipeline(vs, c.function(FS_NOISE, "fragment"), [fmt])
    show = c.pipeline(vs, c.function(FS_NOISE_SHOW, "fragment"), [HALF])
    smp = c.sampler(wire.LINEAR, wire.LINEAR, wire.MIP_LINEAR, address="Repeat")
    c.commit(wire.render_pass([Attachment(noise, clear=PALETTE[5])], 64, 64), wire.pipeline(bake), wire.buffer(VERTEX, 0, vb),
             wire.draw(TRIANGLE, 0, 3), wire.end(), wire.generate_mipmaps(noise),
             wire.render_pass([Attachment(out, clear=PALETTE[5])], c.w, c.h), wire.pipeline(show), wire.buffer(VERTEX, 0, vb),
             wire.texture(FRAGMENT, 0, noise), wire.sampler(FRAGMENT, 0, smp), wire.draw(TRIANGLE, 0, 3), wire.end())
    # Levels 0 to 3 have at least a texel for each 8x8 block of one value, and the coordinates are block centres.
    img = Image(c.w, c.h, None)
    for y in range(c.h):
        for x in range(c.w):
            img[x, y] = (((x % 16) % 8 + (y % 8) * 8) / 64, 0.0, 0.0, 1.0)
    c.check("levels", out, HALF, img, tol=1 / 512)
    return c


VS_SKY = """
struct U { float4x4 mvp; float4 rgba; };
struct I { float3 p [[attribute(0)]]; };
struct V { float3 world; float3 a; float3 b; float3 c; float3 d; float3 e; float3 f; float4 pos [[position]]; float size [[point_size]]; };
vertex V @FN@(I in [[stage_in]], constant U &u [[buffer(19)]]) {
    V o; o.pos = u.mvp * float4(in.p, 1.0); if (u.rgba.a > 1.5) o.pos.z = o.pos.w;
    o.world = in.p; o.a = float3(1.0, 2.0, 3.0); o.b = float3(4.0, 5.0, 6.0); o.c = float3(7.0, 8.0, 9.0);
    o.d = float3(10.0, 11.0, 12.0); o.e = float3(13.0, 14.0, 15.0); o.f = float3(16.0, 17.0, 18.0); o.size = 1.0; return o; }
"""
FS_SKY = """
struct U { float4x4 mvp; float4 rgba; };
struct V { float3 world; float3 a; float3 b; float3 c; float3 d; float3 e; float3 f; float4 pos [[position]]; };
struct O { float4 c [[color(0)]]; uint mask [[sample_mask]]; };
fragment O @FN@(V in [[stage_in]], constant U &u [[buffer(19)]]) {
    float3 off = fabs(in.a - float3(1.0, 2.0, 3.0)) + fabs(in.b - float3(4.0, 5.0, 6.0)) + fabs(in.c - float3(7.0, 8.0, 9.0)) +
                 fabs(in.d - float3(10.0, 11.0, 12.0)) + fabs(in.e - float3(13.0, 14.0, 15.0)) + fabs(in.f - float3(16.0, 17.0, 18.0));
    O o; o.c = any(off > 0.02) || any(isnan(in.world)) ? float4(1.0, 0.0, 1.0, 1.0) : float4(u.rgba.rgb, 1.0);
    o.mask = 0xffffffffu; return o; }
"""


def sky():
    """The Sky's box: 10000 units wide around the camera, every vertex moved to the far plane (z = w), triangles that
    cross the near plane, seven float3 varyings, between two opaque draws."""
    c = Case("webgl_sky", "webgl", "a box 10000 units wide around the camera at z = w, LessEqual against a depth cleared "
             "to 1, 21 varying words, after a nearer rectangle and before one behind it; 4 samples, averaged by a shader")
    f = 1 / 0.36397023426620234
    near, far = 1.0, 100.0
    # GL's projection; ANGLE's vertex functions turn its -w..w into Metal's 0..w
    proj = f32(f, 0, 0, 0, 0, f, 0, 0, 0, 0, -far / (far - near), -1, 0, 0, -far * near / (far - near), 0)
    eye = f32(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    corners = [(x, y, z) for x in (-5000.0, 5000.0) for y in (-5000.0, 5000.0) for z in (-5000.0, 5000.0)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    pts = [corners[i] for q in faces for i in (q[0], q[1], q[2], q[0], q[2], q[3])]
    rects = [((6, 8, 30, 40), 0.5, PALETTE[0]), ((20, 30, 50, 60), 0.7, PALETTE[1])]
    for r, z, _ in rects:
        pts += [(2.0 * x / W - 1.0, 1.0 - 2.0 * y / H, z) for x, y in ref.rect_tris(*r)]
    vb = c.buffer(b"".join(f32(*p) for p in pts))
    ub = c.buffer(b"".join((m + f32(*rgba[:3], a)).ljust(256, b"\0") for m, rgba, a in
                           [(proj, PALETTE[2], 2.0), (eye, rects[0][2], 1.0), (eye, rects[1][2], 1.0)]))
    vd = C.VertexDescriptor([(0, 12, wire.STEP_VERTEX, 1)], [(0, "Float3", 0, 0)])
    pid = c.pipeline(c.function(VS_SKY, "vertex"), c.function(FS_SKY, "fragment"), [FMT], depth=D32, samples=4, vd=vd)
    ms, out = c.texture(FMT, samples=4), c.texture("BGRA8Unorm")
    zs = Attachment(c.texture("Depth32Float", samples=4), clear=(1.0, 0, 0, 0), store=wire.STORE_DONT_CARE)
    write, test = c.depth_stencil("LessEqual", True), c.depth_stencil("LessEqual", False)
    blit = c.pipeline(c.function(VS_BLIT, "vertex"), c.function(FS_BLIT, "fragment"), ["BGRA8Unorm"], topo=wire.TOPO_TRIANGLE)
    params = f32(0, 1, 1, 0) + u32(0, 0, 0, 0)

    def draw(k, start, count, dss):
        return [wire.dss(dss)] + [wire.buffer(s, 19, ub, 256 * k) for s in (VERTEX, FRAGMENT)] + [wire.draw(TRIANGLE, start, count)]
    c.commit(wire.render_pass([Attachment(ms, clear=PALETTE[5])], W, H, depth=zs, samples=4), wire.pipeline(pid),
             wire.buffer(VERTEX, 0, vb), draw(1, 36, 6, write), draw(0, 0, 36, test), draw(2, 42, 6, write), wire.end(),
             wire.render_pass([Attachment(out, clear=PALETTE[5])], W, H), wire.pipeline(blit),
             wire.set_bytes(VERTEX, 0, params), wire.set_bytes(FRAGMENT, 0, params), wire.texture(FRAGMENT, 0, ms),
             wire.draw(wire.TRIANGLE_STRIP, 0, 4), wire.end())
    img = Image(W, H, PALETTE[2])
    ref.fill_rect(img, *rects[1][0], rects[1][2])
    ref.fill_rect(img, *rects[0][0], rects[0][2])
    c.check("color", out, "BGRA8Unorm", img)
    return c


VS_SKIN = """
struct I { float3 p [[attribute(0)]]; ushort4 joint [[attribute(4)]]; float4 weight [[attribute(5)]]; };
struct V { float3 color; float4 pos [[position]]; float size [[point_size]]; };
static float4x4 bone(texture2d<float> t, uint i) {
    uint w = t.get_width(), j = i * 4u, x = j % w, y = j / w;
    return float4x4(t.read(uint2(x, y)), t.read(uint2(x + 1u, y)), t.read(uint2(x + 2u, y)), t.read(uint2(x + 3u, y))); }
vertex V @FN@(I in [[stage_in]], texture2d<float> bones [[texture(0)]]) {
    float4 p = float4(in.p, 1.0), o = float4(0.0);
    for (uint i = 0; i < 4u; i++) o += bone(bones, in.joint[i]) * p * in.weight[i];
    V v; v.pos = float4(o.xyz, 1.0); v.color = float3(float(in.joint.x) / 5.0, in.weight.x, 0.0); v.size = 1.0; return v; }
"""
FS_SKIN = """
struct V { float3 color; float4 pos [[position]]; };
fragment float4 @FN@(V in [[stage_in]]) { return float4(in.color, 1.0); }
"""


def skin():
    c = Case("webgl_skin", "webgl", "three.js's skinned mesh: bone matrices read from an RGBA32Float texture in the vertex "
             "function, by a UShort4 attribute with Float4 weights, each attribute in a buffer of its own")
    move = [(-0.5, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5), (0.25, 0.0), (-0.25, 0.0)]
    texels = b"".join(f32(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, 0, 1) for x, y in move)
    bones = c.texture("RGBA32Float", 8, 3, usage=wire.READ, storage=wire.SHARED)
    c.upload(bones, texels, 8, 3)
    quads = [((0, 0, 0, 0), (1.0, 0, 0, 0)), ((1, 0, 0, 0), (1.0, 0, 0, 0)), ((2, 4, 5, 0), (0.6, 0.2, 0.2, 0)),
             ((3, 4, 0, 0), (0.8, 0.1, 0.1, 0))]
    p, joints, weights = b"", b"", b""
    img = Image(W, H, CLEAR)
    for joint, weight in quads:
        x = sum(move[j][0] * k for j, k in zip(joint, weight))
        y = sum(move[j][1] * k for j, k in zip(joint, weight))
        for px, py in ref.rect_tris(-0.25, -0.25, 0.25, 0.25):
            p, joints, weights = p + f32(px, py, 0.5), joints + pack("<4H", *joint), weights + f32(*weight)
        for yy in range(H):
            for xx in range(W):
                cx, cy = (xx + 0.5) / 32 - 1, 1 - (yy + 0.5) / 32
                if abs(cx - x) < 0.25 and abs(cy - y) < 0.25:
                    img[xx, yy] = (joint[0] / 5, weight[0], 0.0, 1.0)
    vd = C.VertexDescriptor([(0, 12, wire.STEP_VERTEX, 1), (4, 8, wire.STEP_VERTEX, 1), (5, 16, wire.STEP_VERTEX, 1)],
                            [(0, "Float3", 0, 0), (4, "UShort4", 0, 4), (5, "Float4", 0, 5)])
    pid = c.pipeline(c.function(VS_SKIN, "vertex"), c.function(FS_SKIN, "fragment"), [FMT], vd=vd)
    out = c.texture(FMT)
    c.commit(target_pass(out, W, H), wire.pipeline(pid), wire.buffer(VERTEX, 0, c.buffer(p)), wire.buffer(VERTEX, 4, c.buffer(joints)),
             wire.buffer(VERTEX, 5, c.buffer(weights)), wire.texture(VERTEX, 0, bones), wire.draw(TRIANGLE, 0, 24), wire.end())
    c.check("color", out, FMT, img, tol=1)
    return c


# Apple's compiler splits a long fragment function that changes its coverage in two: a first run that only decides the
# coverage (depth, stencil, discard, sample mask) and a second one that only shades. Special register 42 tells the runs
# apart. three.js's lit materials, Maps' ground and the glass background are such functions. `shade` is long enough for
# the split and returns the uniform colour: a sum that stays far below its limit, and a varying, decide about magenta.
SPLIT_VS = """
struct V { float4 pos [[position]]; float3 a [[user(locn0)]]; float2 at [[user(locn1)]]; };
vertex V @FN@(uint i [[vertex_id]], constant float4 *p [[buffer(0)]]) {
    V o; o.pos = p[i]; o.at = float2(p[i].x + 1.0, 1.0 - p[i].y) * 32.0; o.a = float3(o.at / 64.0 + 1.0, 1.0); return o; }
"""
SPLIT_HEAD = """
struct V { float4 pos [[position]]; float3 a [[user(locn0)]]; float2 at [[user(locn1)]]; };
struct U { float4 rgba; float4 outside; float4 toward; float2 mid; float2 half_size; float radius; uint mask; };
"""
SPLIT_PLAIN = SPLIT_HEAD + """
struct O { float4 c [[color(0)]];%s };
fragment O @FN@(V in [[stage_in]], constant U &u [[buffer(0)]]) { O o; o.c = u.rgba;%s return o; }
"""
SPLIT_LONG = SPLIT_HEAD + """
static float4 shade(float3 a, float4 rgba, float3 toward) {
    float3 n = normalize(a), k = rgba.rgb;
    for (int i = 0; i < 8; i++) {
        float3 h = normalize(n + toward * float(i));
        k += pow(max(dot(h, n), 0.0), 5.0 + float(i)) * sin(k.gbr); }
    return all(fabs(k) < 100.0) && fabs(a.z - 1.0) < 0.01 ? rgba : float4(1.0, 0.0, 1.0, 1.0); }
struct O { float4 c [[color(0)]];%s };
fragment O @FN@(V in [[stage_in]], constant U &u [[buffer(0)]]) {
    bool outside = length(max(fabs(in.at - u.mid) - u.half_size + u.radius, 0.0)) > u.radius;
    float4 c = shade(in.a, outside ? u.outside : u.rgba, u.toward.xyz);
    O o; o.c = c;%s
    return o; }
"""
SECOND = (" float4 d [[color(1)]];", " o.d = o.c.gbra;")


class SplitScene:
    """Rectangles of an ordinary and of a split fragment function in one pass, and what every sample must hold: colour,
    depth and stencil. The split one keeps only what lies inside `keep` (x0, y0, x1, y1, corner radius); there and
    nowhere else may it write a colour, a depth or a stencil value."""

    def __init__(self, name, about, samples, how, fmt=FMT, ds=None, colors=1):
        self.c = c = Case("webgl_split_" + name, "webgl", about, w=W, h=H)
        self.n, self.fmt, self.ds, self.colors = samples, fmt, ds, colors
        self.m = Model(samples, W, H)
        self.st = [[0] * samples for _ in range(W * H)]
        self.verts, self.blocks, self.ops, self.states = [], [], [], {}
        two = SECOND if colors == 2 else ("", "")
        change = {"discard": ("", " if (outside) discard_fragment();"),
                  "mask": (" uint mask [[sample_mask]];", " o.mask = outside ? 0u : u.mask;")}[how]
        vs, raw = c.function(SPLIT_VS, "vertex"), DEPTH[ds] if ds else 0
        kw = dict(samples=samples, depth=raw, stencil=raw if ds and "Stencil" in ds else 0)
        self.pid = [c.pipeline(vs, c.function(src, "fragment"), [fmt] * colors, **kw)
                    for src in (SPLIT_PLAIN % two, SPLIT_LONG % (two[0] + change[0], two[1] + change[1]))]

    def state(self, compare, write, stencil):
        key = (compare, write, tuple(sorted(stencil.__dict__.items())) if stencil else None)
        if key not in self.states:
            self.states[key] = self.c.depth_stencil(compare, write, stencil)
        return self.states[key]

    def rect(self, r, rgba, z=0.0, keep=None, mask=ALL, compare="LessEqual", write=True, stencil=None, value=0,
             outside=PALETTE[5]):
        """keep: None draws with the ordinary function."""
        split, start, pts = keep is not None, len(self.verts), ref.rect_tris(*r)
        self.verts += [(2.0 * float(x) / W - 1.0, 1.0 - 2.0 * float(y) / H, z, 1.0) for x, y in pts]
        x0, y0, x1, y1, radius = keep or (0, 0, W, H, 0)
        mid, half = ((x0 + x1) / 2, (y0 + y1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2)
        self.blocks.append(f32(*rgba, *outside, 0.3, 0.5, 0.7, 0.0, *mid, *half, radius) + u32(mask))
        did = self.state(compare, write, stencil) if self.ds else 0
        self.ops.append((split, did, value, start, len(pts), len(self.blocks) - 1))
        for y in range(H):
            for x in range(W):
                d = [max(abs(p + 0.5 - m) - h + radius, 0.0) for p, m, h in zip((x, y), mid, half)]
                far = (d[0] * d[0] + d[1] * d[1]) ** 0.5
                if abs(far - radius) < 0.02 and radius:
                    raise ValueError(f"{self.c.name}: the corner passes too close to the centre of pixel {x}, {y}")
                if split and far > radius:
                    continue
                i = y * W + x
                for s, covered in enumerate(self.m.cover(("rect",) + r, x, y)):
                    if covered and (not split or mask >> s & 1):
                        self.sample(i, s, rgba, z, compare, write, stencil, value)

    def sample(self, i, s, rgba, z, compare, write, stencil, value):
        old, op = self.st[i][s], None
        if stencil and not ref.compare(stencil.compare, value & stencil.read, old & stencil.read):
            op = stencil.fail
        elif self.ds and not ref.compare(compare, z, self.m.z[i][s]):
            op = stencil and stencil.depth_fail
        else:
            op = stencil and stencil.passed
            self.m.s[i][s] = rgba
            if self.ds and write:
                self.m.z[i][s] = z
        if op:
            self.st[i][s] = ref.stencil_op(op, old, value, stencil.write)

    def finish(self):
        c, n = self.c, self.n
        vb = c.buffer(b"".join(f32(*v) for v in self.verts))
        ub = c.buffer(b"".join(b.ljust(256, b"\0") for b in self.blocks))
        ts = [c.texture(self.fmt, samples=n) for _ in range(self.colors)]
        zs = Attachment(c.texture(self.ds, samples=n), clear=(1.0, 0, 0, 0), store=wire.STORE_DONT_CARE) if self.ds else None
        cmds = [wire.render_pass([Attachment(t, clear=CLEAR, store=wire.STORE) for t in ts], W, H, depth=zs, samples=n,
                                 stencil=zs if self.ds and "Stencil" in self.ds else None),
                wire.pipeline(self.pid[0]), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, ub)]
        for split, did, value, start, count, block in self.ops:
            cmds += [wire.pipeline(self.pid[split])] + ([wire.dss(did), wire.stencil_ref(value)] if did else []) + \
                    [wire.buffer_offset(FRAGMENT, 0, 256 * block), wire.draw(TRIANGLE, start, count)]
        cmds.append(wire.end())
        out = ts
        if n > 1:
            out = [c.texture(self.fmt, 2 * W, 2 * H) for _ in ts]
            blit = c.pipeline(c.function(VS_BLIT, "vertex"), c.function(FS_SPLIT, "fragment"), [self.fmt],
                              topo=wire.TOPO_TRIANGLE)
            params = f32(0, 1, 1, 0) + u32(0, 0, 0, 0)
            for t, o in zip(ts, out):
                cmds += [wire.render_pass([Attachment(o, clear=PALETTE[5])], 2 * W, 2 * H), wire.pipeline(blit),
                         wire.set_bytes(VERTEX, 0, params), wire.set_bytes(FRAGMENT, 0, params),
                         wire.texture(FRAGMENT, 0, t), wire.draw(wire.TRIANGLE_STRIP, 0, 4), wire.end()]
        c.commit(cmds)
        for k, o in enumerate(out):
            img = self.m.split() if n > 1 else Image(W, H, None)
            if n == 1:
                img.px = [p[0] for p in self.m.s]
            if k:
                img.px = [(p[1], p[2], p[0], p[3]) for p in img.px]
            c.check(("color", "second")[k], o, self.fmt, img)
        return c


def split_depth(s, mask=ALL):
    """Top: the depth test and the depth a split function writes. Middle: what it leaves out lets a later draw behind it
    through. Colours: 0 and 6 to 9 ordinary, 1 to 4 split."""
    everything = (0, 0, W, H, 0)
    s.rect((2, 2, 20 + 3 * X, 20), PALETTE[0], z=0.3)
    s.rect((10 + 5 * X, 5 + 7 * X, 30 + X, 16), PALETTE[1], z=0.6, keep=everything)
    s.rect((24, 3, 42, 18 + 9 * X), PALETTE[6], z=0.8)
    s.rect((36 + 7 * X, 1, 60, 12), PALETTE[2], z=0.5, keep=(0, 0, 54, 64, 0), mask=mask)
    s.rect((2 + 9 * X, 23, 30, 42 + 5 * X), PALETTE[3], z=0.4, keep=(8, 26, 22, 38, 0), mask=mask)
    s.rect((4, 24 + 3 * X, 36, 40), PALETTE[7], z=0.7)
    s.rect((44, 8, 63, 20 + 11 * X), PALETTE[8], z=0.55)


def split_ground():
    s = SplitScene("ground", "Maps' ground: a split fragment function that discards outside its tile, 4 samples, "
                   "Depth32Float_Stencil8: depth test and write, stencil test and write, every sample checked", 4,
                   "discard", "BGRA8Unorm", "Depth32Float_Stencil8")
    split_depth(s)
    put, equal = Stencil("Always", passed="Replace"), Stencil("Equal")
    s.rect((4, 46, 20, 60 + 3 * X), PALETTE[9], z=0.9, stencil=put, value=1)
    s.rect((10 + X, 44, 30, 62), PALETTE[4], z=0.5, keep=(0, 0, W, 56, 0), stencil=equal, value=1)
    s.rect((36, 46 + 5 * X, 52 + 7 * X, 60), PALETTE[1], z=0.5, keep=(40, 48, 50, 58, 0), stencil=put, value=2)
    s.rect((33, 44, 62, 55), PALETTE[10], z=0.45, stencil=equal, value=2)
    return s.finish()


def split_mask():
    s = SplitScene("mask", "a split fragment function with ANGLE's [[sample_mask]] output, none, 3 or all of the 4 samples, "
                   "Depth32Float: depth test and write, every sample checked", 4, "mask", ds="Depth32Float")
    split_depth(s, 0b1011)
    s.rect((34, 26, 60, 60), PALETTE[4], z=0.5, keep=(38, 30, 56, 56, 6.3), mask=0b0110)
    s.rect((30, 40, 50, 63), PALETTE[9], z=0.6)
    return s.finish()


def split_glass():
    s = SplitScene("glass", "the glass background: a split fragment function that discards outside a rounded rectangle "
                   "and would write transparent black there, 1 sample, no depth attachment, no blending", 1, "discard",
                   "BGRA8Unorm")
    s.rect((0, 0, 64, 32), PALETTE[6])
    s.rect((0, 32, 64, 64), PALETTE[7])
    s.rect((3, 5, 40, 44), PALETTE[1], keep=(6, 8, 37, 41, 9.3), outside=BLACK)
    s.rect((28, 24, 62, 62), PALETTE[2], keep=(31, 27, 59, 59, 7.3), outside=BLACK)
    return s.finish()


def split_two_colors():
    s = SplitScene("two_colors", "a split fragment function with two colours and a [[sample_mask]] output, 4 samples, "
                   "Depth32Float with and without depth writes", 4, "mask", ds="Depth32Float", colors=2)
    split_depth(s, 0b1101)
    s.rect((34, 26, 60, 60), PALETTE[4], z=0.5, keep=(38, 30, 56, 56, 6.3), write=False)
    s.rect((30, 40, 50, 63), PALETTE[9], z=0.6)
    return s.finish()


CASES = [blend_1x, point_size_1x, blend_4x, point_size_4x, mask_4x, blend_mask_4x, blend_mask_depth_4x, read_4x,
         read_4x_later, read_4x_split, main_pass, main_pass_split, num_samples, cube_levels,
         noise_levels, sky, skin, split_ground, split_mask, split_glass, split_two_colors]

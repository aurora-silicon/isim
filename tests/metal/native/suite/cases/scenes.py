"""Scenes: small but complete frames the way an iOS app draws them, each one case: a lit textured cube with depth
and 4x MSAA resolve, deferred shading through a 3-target G-buffer, a shadow map sampled with a compare sampler,
instanced particles blended into a half-float target, a UI compositor pass of rounded rectangles, and a
post-process chain (scene -> 3x3 blur -> present).

Expectations are computed from the scene definitions (cases/scenes_util.py). Where the GPU's float32 arithmetic
(lighting, normalize, rsqrt, divisions) or Metal's unspecified rounding decides the last bit of a unorm8 value,
the check allows 1 LSB and says so; everything built from exactly representable values is checked exactly.
"""
from cases.common import *  # noqa: F401,F403
import case as C
from cases import scenes_util as U
from formats import DEPTH
from fractions import Fraction as Fr
import math
from struct import pack

FMT = "BGRA8Unorm"
SAMPLES4 = [(float(x), float(y)) for x, y in ref.SAMPLES[4]]

VS_FULL = """
struct V { float4 pos [[position]]; };
vertex V @FN@(uint vid [[vertex_id]]) {
    float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
    V o; o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0); return o; }
"""


def _rgb(v, scale=1.0):
    return tuple(c * scale for c in v[:3])


# 1. lit textured cube --------------------------------------------------------------------------------------------
CUBE_U = "struct U { float4x4 model; float4x4 view; float4x4 proj; float4 light; float4 params; };\n"
VS_CUBE = CUBE_U + """
struct VIn { float3 pos [[attribute(0)]]; float3 normal [[attribute(1)]]; float2 uv [[attribute(2)]]; };
struct V { float4 pos [[position]]; float3 n [[flat]]; float2 uv; };
vertex V @FN@(VIn in [[stage_in]], constant U &u [[buffer(1)]]) {
    V o;
    o.pos = u.proj * (u.view * (u.model * float4(in.pos, 1.0)));
    o.n = (u.model * float4(in.normal, 0.0)).xyz;
    o.uv = in.uv;
    return o; }
"""
FS_CUBE = CUBE_U + """
struct V { float4 pos [[position]]; float3 n [[flat]]; float2 uv; };
fragment float4 @FN@(V in [[stage_in]], constant U &u [[buffer(0)]], texture2d<float> t [[texture(0)]],
                     sampler s [[sampler(0)]]) {
    float d = max(dot(normalize(in.n), u.light.xyz), 0.0);
    return float4(t.sample(s, in.uv).rgb * (u.params.x + u.params.y * d), 1.0); }
"""
# normal, u direction, v direction; corners n -/+ t1 -/+ t2 carry uv (0,0) (1,0) (1,1) (0,1)
CUBE_FACES = [((1, 0, 0), (0, 0, -1), (0, -1, 0)), ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
              ((0, 1, 0), (1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
              ((0, 0, 1), (1, 0, 0), (0, -1, 0)), ((0, 0, -1), (-1, 0, 0), (0, -1, 0))]
CORNERS = [(-1, -1, (0.0, 0.0)), (1, -1, (1.0, 0.0)), (1, 1, (1.0, 1.0)), (-1, 1, (0.0, 1.0))]


def _texel_margin(a, grad):
    """Pixel distance from a point with face coordinate a (0..1) to the nearest inner texel boundary of a 4-texel
    axis (k/4 for k = 1..3); grad is |d a / d pixel|."""
    return min(abs(4 * a - k) for k in (1, 2, 3)) / (4 * grad)


def lit_cube():
    W = H = 96
    c = Case("scenes_lit_cube_msaa", "scenes",
             "rotated cube (vertex descriptor, MVP uniforms, indexed, no culling so depth hides its back faces) "
             "with a nearest-sampled 4x4 texture and one directional light, then a backdrop drawn behind it; 4x "
             "MSAA + Depth32Float resolved to BGRA8Unorm. Interiors 1.5 px from face edges and 1 px from texel "
             "edges must match within 1 LSB (float32 lighting); silhouette pixels near exactly one edge must be "
             "the average of the covered face and backdrop samples within 1 LSB (resolve rounding)", w=W, h=H)
    tex_colors = [[PALETTE[(i + 3 * j) % 10] for i in range(4)] for j in range(4)]
    model = U.mat_mul(U.rot_x(12 / 13, 5 / 13), U.rot_y(0.8, 0.6))
    view = U.translate(0, 0, -5)
    proj = U.ortho(-2.5, 2.5, -2.5, 2.5, 1, 9)
    light, amb, diff = (0.48, 0.6, 0.64), 0.25, 0.75

    verts, idx = b"", []
    for n, t1, t2 in CUBE_FACES:
        base = len(verts) // 32
        for su, sv, uv in CORNERS:
            p = [n[i] + su * t1[i] + sv * t2[i] for i in range(3)]
            verts += f32(*p, *n, *uv)
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    back_uv = (0.375, 0.375)
    for x, y in [(-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)]:
        verts += f32(x, y, -3.0, 0.0, 0.0, 1.0, *back_uv)
    idx += [24, 25, 26, 24, 26, 27]

    def block(m):
        return (U.pack_mat(m) + U.pack_mat(view) + U.pack_mat(proj) + f32(*light, 0.0)
                + f32(amb, diff, 0.0, 0.0)).ljust(256, b"\0")

    vd = C.VertexDescriptor([(0, 32, wire.STEP_VERTEX, 1)], [(0, "Float3", 0, 0), (1, "Float3", 12, 0),
                                                             (2, "Float2", 24, 0)])
    vs, fs = c.function(VS_CUBE, "vertex"), c.function(FS_CUBE, "fragment")
    pid = c.pipeline(vs, fs, [FMT], depth=DEPTH["Depth32Float"], samples=4, vd=vd)
    less = c.depth_stencil("Less", True)
    tex = c.texture("RGBA8Unorm", 4, 4, usage=wire.READ, storage=wire.SHARED)
    c.upload(tex, b"".join(bytes(round(v * 255) for v in col) for row in tex_colors for col in row), 4, 4)
    smp = c.sampler()
    vb, ib = c.buffer(verts), c.buffer(pack(f"<{len(idx)}H", *idx))
    ub = c.buffer(block(model) + block(U.IDENTITY))
    ms, depth, out = c.texture(FMT, samples=4), c.texture("Depth32Float", samples=4), c.texture(FMT)
    c.commit(wire.render_pass([Attachment(ms, clear=CLEAR, store=wire.RESOLVE, resolve=out)], W, H,
                              depth=Attachment(depth, clear=(1.0, 0, 0, 0), store=wire.DONT_CARE), samples=4),
             wire.pipeline(pid), wire.dss(less), wire.buffer(VERTEX, 0, vb), wire.buffer(VERTEX, 1, ub),
             wire.buffer(FRAGMENT, 0, ub), wire.texture(FRAGMENT, 0, tex), wire.sampler(FRAGMENT, 0, smp),
             wire.draw_indexed(TRIANGLE, 36, wire.U16, ib),
             wire.buffer_offset(VERTEX, 1, 256), wire.buffer_offset(FRAGMENT, 0, 256),
             wire.draw_indexed(TRIANGLE, 6, wire.U16, ib, 72), wire.end())

    # host model: the visible faces as parallelograms in window space with an affine uv map (orthographic)
    mvp = U.mat_mul(proj, U.mat_mul(view, model))

    def shade(color, n):
        return _rgb(color, amb + diff * max(sum(a * b for a, b in zip(n, light)), 0.0)) + (1.0,)

    faces, edges = [], {}
    for n, t1, t2 in CUBE_FACES:
        wn = U.mat_vec(model, list(n) + [0.0])
        if abs(wn[2]) < 0.05:
            raise ValueError("cube face edge-on")
        if wn[2] < 0:
            continue
        pts3 = [tuple(n[i] + su * t1[i] + sv * t2[i] for i in range(3)) for su, sv, _ in CORNERS]
        win = [U.to_window(U.mat_vec(mvp, list(p) + [1.0]), W, H)[:2] for p in pts3]
        ex = (win[1][0] - win[0][0], win[1][1] - win[0][1])
        ey = (win[3][0] - win[0][0], win[3][1] - win[0][1])
        det = ex[0] * ey[1] - ex[1] * ey[0]
        f = dict(win=win, o=win[0], ex=ex, ey=ey, det=det, ga=math.hypot(ey[1], ey[0]) / abs(det),
                 gb=math.hypot(ex[1], ex[0]) / abs(det), colors=[[shade(col, wn) for col in row] for row in tex_colors])
        faces.append(f)
        for k in range(4):
            key = frozenset((pts3[k], pts3[(k + 1) % 4]))
            edges.setdefault(key, [win[k], win[(k + 1) % 4], []])[2].append(f)
    if len(faces) != 3:
        raise ValueError("expected three visible faces")
    backdrop = shade(tex_colors[1][1], (0.0, 0.0, 1.0))

    def face_uv(f, p):
        d = (p[0] - f["o"][0], p[1] - f["o"][1])
        return ((d[0] * f["ey"][1] - d[1] * f["ey"][0]) / f["det"], (f["ex"][0] * d[1] - f["ex"][1] * d[0]) / f["det"])

    def texel(f, a, b):
        return f["colors"][min(max(math.floor(4 * b), 0), 3)][min(max(math.floor(4 * a), 0), 3)]

    inner, edge_img = Image(W, H, None), Image(W, H, None)
    for y in range(H):
        for x in range(W):
            p = (x + 0.5, y + 0.5)
            near = [e for e in edges.values() if U.seg_dist(p, e[0], e[1]) < 2.0]
            for f in faces:
                if U.poly_depth(f["win"], p) >= 1.5:
                    a, b = face_uv(f, p)
                    if _texel_margin(a, f["ga"]) >= 1.0 and _texel_margin(b, f["gb"]) >= 1.0:
                        inner[x, y] = texel(f, a, b)
            if not any(U.poly_depth(f["win"], p) > -1.5 for f in faces) and \
                    min(U.seg_dist(p, e[0], e[1]) for e in edges.values()) >= 1.5:
                inner[x, y] = backdrop
            # silhouette: near exactly one edge, which borders one visible face and the backdrop
            if len(near) != 1 or len(near[0][2]) != 1:
                continue
            a0, a1, (f,) = near[0]
            centre = tuple(sum(q[i] for q in f["win"]) / 4 for i in range(2))
            ds = [U.line_dist((x + sx, y + sy), a0, a1, centre) for sx, sy in SAMPLES4]
            if min(abs(d) for d in ds) < 0.01:
                continue
            k = sum(d > 0 for d in ds)
            a, b = face_uv(f, p)
            # the texel must not change anywhere within the pixel: Metal shades at the centre (center_perspective),
            # which may lie outside the face; this keeps the case independent of centre vs centroid evaluation
            if k and min(_texel_margin(a, f["ga"]), _texel_margin(b, f["gb"])) < 0.75:
                continue
            fc = [U.safe_unorm8(v) for v in texel(f, a, b)[:3]]
            bc = [U.safe_unorm8(v) for v in backdrop[:3]]
            if None in bc:
                raise ValueError("backdrop colour rounds ambiguously")
            if k and None in fc:
                continue
            edge_img[x, y] = tuple((k * (fv or 0) + (4 - k) * bv) / 4 / 255 for fv, bv in zip(fc, bc)) + (1.0,)
    partial = sum(1 for p in edge_img.px if p is not None and p[:3] != backdrop[:3])
    if partial < 40:
        raise ValueError("too few silhouette pixels")
    c.check("interior", out, FMT, inner, tol=1)
    c.check("silhouette", out, FMT, edge_img, tol=1)
    return c


# 2. deferred shading ---------------------------------------------------------------------------------------------
FS_GBUFFER = """
struct Obj { float4 albedo; float4 normal; float4 height; };
struct G { float4 albedo [[color(0)]]; float4 normal [[color(1)]]; float height [[color(2)]]; };
fragment G @FN@(constant Obj &o [[buffer(0)]]) {
    G g; g.albedo = o.albedo; g.normal = o.normal; g.height = o.height.x; return g; }
"""
FS_DEFERRED = """
struct V { float4 pos [[position]]; };
struct L { float4 light; float4 params; };
fragment float4 @FN@(V in [[stage_in]], texture2d<float> ga [[texture(0)]], texture2d<float> gn [[texture(1)]],
                     texture2d<float> gh [[texture(2)]], constant L &u [[buffer(0)]]) {
    uint2 p = uint2(in.pos.xy);
    float4 albedo = ga.read(p);
    float3 n = gn.read(p).xyz;
    float3 pos = float3(in.pos.xy, gh.read(p).r);
    float3 l = u.light.xyz - pos;
    float d2 = dot(l, l);
    float ndl = max(dot(n, l * rsqrt(d2)), 0.0);
    float att = 1.0 / (1.0 + d2 * u.params.y);
    return float4(albedo.rgb * (u.params.x + u.light.w * ndl * att), 1.0); }
"""


def deferred():
    W = H = 64
    c = Case("scenes_deferred", "scenes",
             "G-buffer pass (BGRA8Unorm albedo, RGBA16Float normal, R32Float height, Depth32Float test) of four "
             "overlapping rectangles, then a full-screen point-light pass reading the G-buffer with "
             "texture.read at the fragment position. G-buffer targets exact; lit result within 1 LSB (float32 "
             "rsqrt/division)")
    # rect, depth, albedo, unit normal (rounded to half: the stored value is exact), height
    objs = [((4, 6, 40, 30), 0.5, PALETTE[6], (0.0, 0.0, 1.0), 4.0),
            ((20, 16, 58, 44), 0.25, PALETTE[7], (0.6, 0.0, 0.8), 10.0),
            ((10, 36, 50, 60), 0.75, PALETTE[9], (0.0, -0.6, 0.8), 2.0),
            ((44, 2, 62, 20), 0.4, PALETTE[8], (-0.48, -0.6, 0.64), 6.0)]
    objs = [(r, z, a, tuple(U.f16r(v) for v in n) + (1.0,), h) for r, z, a, n, h in objs]
    light, amb, k = (44.0, 36.0, 24.0, 0.75), 0.25, 1 / 4096

    gfmts = [FMT, "RGBA16Float", "R32Float"]
    vs, fs = c.function(C.VS_POS, "vertex"), c.function(FS_GBUFFER, "fragment")
    gpid = c.pipeline(vs, fs, gfmts, depth=DEPTH["Depth32Float"])
    lvs, lfs = c.function(VS_FULL, "vertex"), c.function(FS_DEFERRED, "fragment")
    lpid = c.pipeline(lvs, lfs, [FMT])
    less = c.depth_stencil("Less", True)
    gtex = [c.texture(f) for f in gfmts]
    dtex, out = c.texture("Depth32Float"), c.texture(FMT)
    pts = []
    for (x0, y0, x1, y1), z, _, _, _ in objs:
        pts += [(x, y, z) for x, y in ref.rect_tris(x0, y0, x1, y1)]
    vb = c.buffer(clip_positions(pts, W, H))
    ob = c.buffer(b"".join((f32(*a) + f32(*n) + f32(h, 0, 0, 0)).ljust(256, b"\0") for _, _, a, n, h in objs))
    gpass = wire.render_pass([Attachment(t, clear=(0, 0, 0, 0)) for t in gtex], W, H,
                             depth=Attachment(dtex, clear=(1.0, 0, 0, 0), store=wire.DONT_CARE))
    draws = [[wire.buffer_offset(FRAGMENT, 0, 256 * i), wire.draw(TRIANGLE, 6 * i, 6)] for i in range(len(objs))]
    c.commit(gpass, wire.pipeline(gpid), wire.dss(less), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, ob),
             draws, wire.end(),
             wire.render_pass([Attachment(out, clear=CLEAR)], W, H), wire.pipeline(lpid),
             [wire.texture(FRAGMENT, i, t) for i, t in enumerate(gtex)],
             wire.set_bytes(FRAGMENT, 0, f32(*light) + f32(amb, k, 0, 0)), wire.draw(TRIANGLE, 0, 3), wire.end())

    zbuf = Image(W, H, 1.0)
    gimg = [Image(W, H, (0.0, 0.0, 0.0, 0.0)), Image(W, H, (0.0, 0.0, 0.0, 0.0)), Image(W, H, (0.0, 0.0, 0.0, 0.0))]
    for (x0, y0, x1, y1), z, a, n, h in objs:
        for y in range(y0, y1):
            for x in range(x0, x1):
                if z < zbuf[x, y]:
                    zbuf[x, y] = z
                    gimg[0][x, y], gimg[1][x, y], gimg[2][x, y] = a, n, (h, 0.0, 0.0, 0.0)
    lit = Image(W, H, None)
    for y in range(H):
        for x in range(W):
            a, n, h = gimg[0][x, y], gimg[1][x, y], gimg[2][x, y][0]
            lv = (light[0] - x - 0.5, light[1] - y - 0.5, light[2] - h)
            d2 = sum(v * v for v in lv)
            ndl = max(sum(nv * v for nv, v in zip(n, lv)) / math.sqrt(d2), 0.0)
            lit[x, y] = _rgb(a, amb + light[3] * ndl / (1 + d2 * k)) + (1.0,)
    for name, t, f, img in zip(("albedo", "normal", "height"), gtex, gfmts, gimg):
        c.check(name, t, f, img)
    c.check("lit", out, FMT, lit, tol=1)
    return c


# 3. shadow map ---------------------------------------------------------------------------------------------------
SHADOW_U = "struct U { float4x4 view_proj; float4x4 light_view_proj; float4 light_dir; float4 params; };\n"
VS_SHADOW = SHADOW_U + """
struct V { float4 pos [[position]]; };
vertex V @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]], constant U &u [[buffer(1)]]) {
    V o; o.pos = u.light_view_proj * p[vid]; return o; }
"""
VS_SHADOW_MAIN = SHADOW_U + """
struct V { float4 pos [[position]]; float3 world; };
vertex V @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]], constant U &u [[buffer(1)]]) {
    V o; o.pos = u.view_proj * p[vid]; o.world = p[vid].xyz; return o; }
"""
FS_SHADOW_MAIN = SHADOW_U + """
struct V { float4 pos [[position]]; float3 world; };
fragment float4 @FN@(V in [[stage_in]], constant float4 &albedo [[buffer(0)]], constant U &u [[buffer(1)]],
                     depth2d<float> shadow [[texture(0)]], sampler ss [[sampler(0)]]) {
    float4 lp = u.light_view_proj * float4(in.world, 1.0);
    float3 l = lp.xyz / lp.w;
    float lit = shadow.sample_compare(ss, float2(l.x * 0.5 + 0.5, 0.5 - l.y * 0.5), l.z - u.params.z);
    float ndl = max(dot(float3(0.0, 1.0, 0.0), u.light_dir.xyz), 0.0);
    return float4(albedo.rgb * (u.params.x + u.params.y * lit * ndl), 1.0); }
"""


def shadow_map():
    W = H = 64
    c = Case("scenes_shadow_map", "scenes",
             "depth-only pass (no colour attachment, no fragment function) into a Depth32Float shadow map from an "
             "oblique orthographic light, then a top-down main pass sampling it with sample_compare (LessEqual "
             "compare sampler, nearest) at texel centres: lit and shadowed horizontal surfaces. Shadow map exact; "
             "colour within 1 LSB (float32 lighting)")
    kx = 0.5  # light rays travel (kx, -1, 0): a point at height y lands kx * y further along x
    # x0, x1, z0, z1 in pixels (1 px = 1/32 world unit, world x, z in [-1, 1]), height, albedo; draw order
    surfaces = [(16, 32, 8, 24, 0.5, PALETTE[0]), (0, 64, 0, 64, 0.0, (0.8, 0.8, 0.6, 1.0)),
                (4, 20, 28, 44, 0.75, PALETTE[2]), (8, 28, 36, 60, 0.25, PALETTE[9])]
    view_proj = [[1, 0, 0, 0], [0, 0, -1, 0], [0, -0.5, 0, 0.75], [0, 0, 0, 1]]
    light_vp = [[1, kx, 0, 0], [0, 0, -1, 0], [0, -0.5, 0, 0.75], [0, 0, 0, 1]]
    ln = math.hypot(kx, 1.0)
    light_dir, amb, diff, bias = (-kx / ln, 1 / ln, 0.0), 0.25, 0.75, 0.01
    sm_size = 64

    pts = b""
    for x0, x1, z0, z1, y, _ in surfaces:
        for px, pz in ref.rect_tris(x0, z0, x1, z1):
            pts += f32(px / 32 - 1, y, pz / 32 - 1, 1.0)
    vb = c.buffer(pts)
    ub = c.buffer(U.pack_mat(view_proj) + U.pack_mat(light_vp) + f32(*light_dir, 0.0) + f32(amb, diff, bias, 0.0))
    cb = c.buffer(C.colors_block([s[5] for s in surfaces]))
    svs = c.function(VS_SHADOW, "vertex")
    spid = c.pipeline(svs, 0, [], depth=DEPTH["Depth32Float"])
    mvs, mfs = c.function(VS_SHADOW_MAIN, "vertex"), c.function(FS_SHADOW_MAIN, "fragment")
    mpid = c.pipeline(mvs, mfs, [FMT], depth=DEPTH["Depth32Float"])
    less = c.depth_stencil("Less", True)
    sm = c.texture("Depth32Float", sm_size, sm_size)
    smp = c.sampler(compare="LessEqual")
    dtex, out = c.texture("Depth32Float"), c.texture(FMT)
    draws = [wire.draw(TRIANGLE, 6 * i, 6) for i in range(len(surfaces))]
    c.commit(wire.render_pass([], sm_size, sm_size, depth=Attachment(sm, clear=(1.0, 0, 0, 0))),
             wire.pipeline(spid), wire.dss(less), wire.buffer(VERTEX, 0, vb), wire.buffer(VERTEX, 1, ub), draws,
             wire.end(),
             wire.render_pass([Attachment(out, clear=CLEAR)], W, H,
                              depth=Attachment(dtex, clear=(1.0, 0, 0, 0), store=wire.DONT_CARE)),
             wire.pipeline(mpid), wire.dss(less), wire.buffer(VERTEX, 0, vb), wire.buffer(VERTEX, 1, ub),
             wire.buffer(FRAGMENT, 0, cb), wire.buffer(FRAGMENT, 1, ub), wire.texture(FRAGMENT, 0, sm),
             wire.sampler(FRAGMENT, 0, smp),
             [[wire.buffer_offset(FRAGMENT, 0, 256 * i), d] for i, d in enumerate(draws)], wire.end())

    # light-space texel (u, v) of a point (px, pz, y) is (px + 32 kx y, pz): every surface edge lands on a texel
    # boundary and every main-pass pixel centre samples a texel centre, so no pixel is ambiguous
    def shift(y):
        s = 32 * kx * y
        if s != int(s):
            raise ValueError("shadow offset off the texel grid")
        return int(s)

    top = [[-1.0] * sm_size for _ in range(sm_size)]
    for x0, x1, z0, z1, y, _ in surfaces:
        for v in range(z0, z1):
            for u in range(max(0, x0 + shift(y)), min(sm_size, x1 + shift(y))):
                top[v][u] = max(top[v][u], y)
    depth = [0.75 - 0.5 * top[v][u] if top[v][u] >= 0 else 1.0 for v in range(sm_size) for u in range(sm_size)]
    ndl = max(light_dir[1], 0.0)
    img = Image(W, H, None)
    seen = set()
    for pz in range(H):
        for px in range(W):
            vis = max((s for s in surfaces if s[0] <= px < s[1] and s[2] <= pz < s[3]), key=lambda s: s[4])
            y = vis[4]
            u = px + shift(y)
            if not 0 <= u < sm_size:
                raise ValueError("shadow lookup outside the map")
            lit = 1.0 if 0.75 - 0.5 * y - bias <= depth[pz * sm_size + u] else 0.0
            img[px, pz] = _rgb(vis[5], amb + diff * lit * ndl) + (1.0,)
            seen.add((y, lit))
    if len(seen) < 6:
        raise ValueError("shadow scene lacks lit/shadowed variety")
    c.check_raw("shadow_map", sm, 4, wire.spec(wire.FLOAT, 4, 4, sm_size, 0.0),
                b"".join(f32(d) for d in depth), [True] * len(depth), sm_size, sm_size)
    c.check("color", out, FMT, img, tol=1)
    return c


# Quad corner (0..1, 0..1) of vertex 0..5 of two triangles (0,1,2) (0,2,3); their shared diagonal runs from corner
# (0,0) to (1,1). Computed rather than read from a program-scope constant array, which the native compiler
# refuses today ("unsupported uniform source"): that belongs in a case of its own, not hidden inside a scene.
QUAD_CORNER = """
static float2 quad_corner(uint vid) {
    uint k = vid < 3u ? vid : (vid == 3u ? 0u : vid - 2u);
    return float2((k == 1u || k == 2u) ? 1.0 : 0.0, k >= 2u ? 1.0 : 0.0); }
"""


# 4. instanced particles ------------------------------------------------------------------------------------------
VS_PARTICLE = QUAD_CORNER + """
struct P { float2 center; float2 half_size; float4 color; };
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device P *ps [[buffer(0)]],
              constant float2 &size [[buffer(1)]]) {
    P p = ps[iid];
    float2 w = p.center + (quad_corner(vid) * 2.0 - 1.0) * p.half_size;
    V o;
    o.pos = float4(w.x / size.x * 2.0 - 1.0, 1.0 - w.y / size.y * 2.0, 0.0, 1.0);
    o.color = float4(p.color.rgb * p.color.a, p.color.a);
    return o; }
"""
FS_FLAT = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.color; }
"""


def _particle_bytes(parts):
    out = b""
    for (x0, y0, x1, y1), rgb, a in parts:
        if not U.diagonal_clear(x0, y0, x1, y1):
            raise ValueError("particle diagonal crosses pixel centres")
        out += f32((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, *rgb, a)
    return out


def particles():
    W = H = 64
    PF = "RGBA16Float"
    c = Case("scenes_particles", "scenes",
             "instanced quads ([[instance_id]] into a per-instance buffer, setVertexBytes viewport) composited "
             "back to front with premultiplied-alpha blending, then additive sparks, into RGBA16Float; every "
             "intermediate value is exact in half, so the result is exact (Metal blends in primitive order)")
    bg = (Fr(1, 8), Fr(1, 8), Fr(1, 4), Fr(1))
    smoke = [((4, 4, 30, 31), (1.0, 0.5, 0.25), 0.5), ((16, 10, 45, 36), (0.25, 0.75, 1.0), 0.75),
             ((24, 20, 54, 51), (0.5, 1.0, 0.5), 0.25), ((8, 34, 33, 60), (1.0, 1.0, 0.0), 0.5),
             ((36, 2, 62, 17), (0.875, 0.125, 0.5), 0.75), ((40, 40, 61, 62), (0.0, 0.5, 1.0), 0.25),
             ((12, 18, 38, 47), (0.75, 0.25, 0.75), 0.5)]
    sparks = [((2, 48, 12, 57), (0.5, 0.25, 0.125), 0.5), ((20, 26, 29, 32), (0.25, 0.5, 1.0), 0.5),
              ((30, 30, 36, 39), (1.0, 1.0, 1.0), 0.25), ((50, 8, 58, 15), (0.125, 0.5, 0.25), 1.0),
              ((26, 28, 31, 34), (0.5, 0.5, 0.5), 0.5)]
    vs, fs = c.function(VS_PARTICLE, "vertex"), c.function(FS_FLAT, "fragment")
    over = c.pipeline(vs, fs, [C.Color(PF, blend=True, src="One", dst="OneMinusSourceAlpha")])
    add = c.pipeline(vs, fs, [C.Color(PF, blend=True, src="One", dst="One")])
    smoke_b = _particle_bytes(smoke)
    pb = c.buffer(smoke_b + _particle_bytes(sparks))
    t = c.texture(PF)
    c.commit(target_pass(t, W, H, clear=tuple(float(v) for v in bg)),
             wire.pipeline(over), wire.buffer(VERTEX, 0, pb), wire.set_bytes(VERTEX, 1, f32(W, H)),
             wire.draw(TRIANGLE, 0, 6, len(smoke)),
             wire.pipeline(add), wire.buffer_offset(VERTEX, 0, len(smoke_b)), wire.draw(TRIANGLE, 0, 6, len(sparks)),
             wire.end())

    img = [[bg] * W for _ in range(H)]

    def need(v):
        if not U.half_exact(v):
            raise ValueError(f"particles: {v} is not exact in half")
        return v

    for parts, additive in ((smoke, False), (sparks, True)):
        for (x0, y0, x1, y1), rgb, a in parts:
            a = Fr(a)
            src = tuple(need(Fr(v) * a) for v in rgb) + (a,)
            for y in range(y0, y1):
                for x in range(x0, x1):
                    d = img[y][x]
                    keep = d if additive else tuple(need(v * (1 - a)) for v in d)
                    img[y][x] = tuple(need(s + k) for s, k in zip(src, keep))
    exp = Image(W, H, None)
    exp.px = [tuple(float(v) for v in img[y][x]) for y in range(H) for x in range(W)]
    if max(len(set(row)) for row in img) < 6:
        raise ValueError("particles: too little overlap")
    c.check("color", t, PF, exp)
    return c


# 5. UI compositor ------------------------------------------------------------------------------------------------
VS_UI = QUAD_CORNER + """
struct E { float4 rect; float4 color; float4 params; };
struct V { float4 pos [[position]]; float4 rect [[flat]]; float4 color [[flat]]; float radius [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device E *es [[buffer(0)]],
              constant float2 &size [[buffer(1)]]) {
    E e = es[iid];
    float2 w = e.rect.xy + (e.rect.zw - e.rect.xy) * quad_corner(vid);
    V o;
    o.pos = float4(w.x / size.x * 2.0 - 1.0, 1.0 - w.y / size.y * 2.0, 0.0, 1.0);
    o.rect = e.rect;
    o.color = float4(e.color.rgb * e.color.a, e.color.a);
    o.radius = e.params.x;
    return o; }
"""
FS_UI = """
struct V { float4 pos [[position]]; float4 rect [[flat]]; float4 color [[flat]]; float radius [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) {
    float2 p = in.pos.xy;
    float r = in.radius;
    float2 d = max(max(in.rect.xy + r - p, p - (in.rect.zw - r)), 0.0);
    if (dot(d, d) > r * r) discard_fragment();
    return in.color; }
"""


def ui():
    W = H = 64
    c = Case("scenes_ui", "scenes",
             "UI compositor frame: instanced rounded rectangles (corners cut with discard_fragment at pixel centres, "
             "never exactly on the arc) blended premultiplied (One, OneMinusSourceAlpha) into BGRA8Unorm, incl. a "
             "full-screen dimming layer. Each layer's exact result is tracked as the unorm8 values a GPU may store "
             "(two where blending in fp16 lands within 0.3 LSB of a rounding boundary); pixels whose range stays "
             "within 2 are checked at its middle with a tolerance of 1, wider ones are ignored")
    bg = (0.8, 0.8, 0.8, 1.0)
    # rect (one side even, the other odd: no pixel centre on the quad diagonal), radius, straight colour, alpha
    elems = [((4, 4, 60, 41), 6, (1.0, 1.0, 1.0), 1.0), ((8, 8, 56, 17), 3, (0.2, 0.4, 0.6), 1.0),
             ((10, 22, 30, 33), 5, (0.0, 0.4, 1.0), 0.8), ((34, 22, 54, 33), 5, (1.0, 0.2, 0.2), 0.6),
             ((26, 18, 36, 27), 4, (1.0, 0.0, 0.0), 1.0), ((0, 0, 64, 65), 0, (0.0, 0.0, 0.0), 0.4),
             ((6, 44, 58, 63), 8, (1.0, 1.0, 1.0), 0.8), ((14, 48, 50, 57), 4, (0.2, 0.2, 0.2), 0.6),
             ((40, 36, 51, 46), 5, (0.4, 0.2, 0.8), 0.8)]
    data = b""
    for (x0, y0, x1, y1), r, rgb, a in elems:
        if not U.diagonal_clear(x0, y0, x1, y1) or 2 * r > min(x1 - x0, y1 - y0):
            raise ValueError("bad UI element")
        data += f32(x0, y0, x1, y1, *rgb, a, r, 0, 0, 0)
    vs, fs = c.function(VS_UI, "vertex"), c.function(FS_UI, "fragment")
    pid = c.pipeline(vs, fs, [C.Color(FMT, blend=True, src="One", dst="OneMinusSourceAlpha")])
    eb = c.buffer(data)
    t = c.texture(FMT)
    c.commit(target_pass(t, W, H, clear=bg), wire.pipeline(pid), wire.buffer(VERTEX, 0, eb),
             wire.set_bytes(VERTEX, 1, f32(W, H)), wire.draw(TRIANGLE, 0, 6, len(elems)), wire.end())

    def covers(e, x, y):
        (x0, y0, x1, y1), r, _, _ = e
        if not (x0 <= x < x1 and y0 <= y < y1):
            return False
        if r == 0:
            return True
        p = (Fr(2 * x + 1, 2), Fr(2 * y + 1, 2))
        d = [max(x0 + r - p[0], p[0] - (x1 - r), 0), max(y0 + r - p[1], p[1] - (y1 - r), 0)]
        if d[0] * d[0] + d[1] * d[1] == r * r:
            raise ValueError("pixel centre on a corner arc")
        return d[0] * d[0] + d[1] * d[1] < r * r

    img = Image(W, H, None)
    for y in range(H):
        for x in range(W):
            rng = [U.unorm8_choices(v, 0.0) for v in bg]
            for e in elems:
                if not covers(e, x, y):
                    continue
                a = Fr(U.f32r(e[3]))
                src = [Fr(U.f32r(v)) * a for v in e[2]] + [a]
                rng = [(U.unorm8_choices(s + Fr(lo, 255) * (1 - a))[0], U.unorm8_choices(s + Fr(hi, 255) * (1 - a))[1])
                       for s, (lo, hi) in zip(src, rng)]
            if all(hi - lo <= 2 for lo, hi in rng):
                img[x, y] = tuple((lo + hi) / 2 / 255 for lo, hi in rng)
    if sum(p is None for p in img.px) > W * H // 20:
        raise ValueError("UI: too many ambiguous pixels")
    c.check("color", t, FMT, img, tol=1)
    return c


# 6. post-process chain -------------------------------------------------------------------------------------------
FS_BLUR = """
struct V { float4 pos [[position]]; };
fragment float4 @FN@(V in [[stage_in]], texture2d<float> src [[texture(0)]], sampler s [[sampler(0)]],
                     constant float2 &inv_size [[buffer(0)]]) {
    float4 acc = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            float w = float((2 - abs(dx)) * (2 - abs(dy)));
            acc += w * src.sample(s, (in.pos.xy + float2(dx, dy)) * inv_size);
        }
    }
    return acc / 16.0; }
"""
FS_PRESENT = """
struct V { float4 pos [[position]]; };
fragment float4 @FN@(V in [[stage_in]], texture2d<float> src [[texture(0)]]) {
    return saturate(src.read(uint2(in.pos.xy))); }
"""


def post_chain():
    W = H = 64
    HF = "RGBA16Float"
    c = Case("scenes_post_chain", "scenes",
             "offscreen RGBA16Float scene (rectangles + a triangle), a full-screen 3x3 [1 2 1] blur sampling it "
             "with a nearest clamp-to-edge sampler at texel centres into RGBA16Float, then a present pass "
             "(texture.read) into BGRA8Unorm. Values are sixteenths, so scene and blur are exact in half; pixels "
             "at a triangle edge (and blur pixels that read one) are ignored; present within 1 LSB (unorm8 "
             "rounding of x.5)")
    bg = (Fr(1, 16), Fr(1, 8), Fr(3, 16), Fr(1))
    scene_t, blur_t, out = c.texture(HF), c.texture(HF), c.texture(FMT)
    q = Quads(c, [HF])
    shapes = [("rect", (6, 6, 30, 22), (1.0, 0.5, 0.25, 1.0)), ("rect", (20, 14, 50, 40), (0.25, 0.75, 1.0, 1.0)),
              ("rect", (40, 44, 41, 60), (1.0, 1.0, 1.0, 1.0)), ("rect", (52, 4, 64, 12), (0.875, 0.0, 0.5, 1.0)),
              ("tri", ((4, 34), (34, 62), (2, 63)), (0.5, 1.0, 0.0, 1.0))]
    hs = [q.rect(*g, col) if kind == "rect" else q.tris(g, col) for kind, g, col in shapes]
    bvs, bfs = c.function(VS_FULL, "vertex"), c.function(FS_BLUR, "fragment")
    bpid = c.pipeline(bvs, bfs, [HF])
    pfs = c.function(FS_PRESENT, "fragment")
    ppid = c.pipeline(bvs, pfs, [FMT])
    smp = c.sampler()
    c.commit(target_pass(scene_t, W, H, clear=tuple(float(v) for v in bg)), q.bind(), [q.draw(h) for h in hs],
             wire.end(),
             target_pass(blur_t, W, H, clear=(0, 0, 0, 0)), wire.pipeline(bpid), wire.texture(FRAGMENT, 0, scene_t),
             wire.sampler(FRAGMENT, 0, smp), wire.set_bytes(FRAGMENT, 0, f32(1 / W, 1 / H)),
             wire.draw(TRIANGLE, 0, 3), wire.end(),
             target_pass(out, W, H), wire.pipeline(ppid), wire.texture(FRAGMENT, 0, blur_t),
             wire.draw(TRIANGLE, 0, 3), wire.end())

    scene = Image(W, H, bg)
    for kind, g, col in shapes:
        val = tuple(Fr(v) for v in col)
        if kind == "rect":
            ref.fill_rect(scene, *g, val)
        else:
            ref.fill_tri(scene, g, val)
    blur = Image(W, H, None)
    for y in range(H):
        for x in range(W):
            taps = [((2 - abs(dx)) * (2 - abs(dy)), scene[min(max(x + dx, 0), W - 1), min(max(y + dy, 0), H - 1)])
                    for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
            if any(v is None for _, v in taps):
                continue
            val = tuple(sum(w * v[i] for w, v in taps) / 16 for i in range(4))
            if not all(U.half_exact(v) for v in val):
                raise ValueError("blur value not exact in half")
            blur[x, y] = val
    c.check("scene", scene_t, HF, scene.map(lambda v: tuple(float(x) for x in v)))
    c.check("blur", blur_t, HF, blur.map(lambda v: tuple(float(x) for x in v)))
    c.check("present", out, FMT, blur.map(lambda v: tuple(min(float(x), 1.0) for x in v)), tol=1)
    return c


CASES = [lit_cube, deferred, shadow_map, particles, ui, post_chain]

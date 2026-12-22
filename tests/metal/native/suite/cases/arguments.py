"""Resource binding: setVertexBytes/setFragmentBytes, buffer offsets, many buffers and textures per stage,
tier-2 argument buffers (Metal 3: GPU addresses and MTLResourceIDs written into the buffer, resources made
resident with useResource), nested argument buffers and texture arrays, and function constants."""
from cases.common import *  # noqa: F401,F403
import case as C
from struct import pack

FMT = "BGRA8Unorm"
U32 = "RGBA32Uint"
L = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def colours(n):
    out = [(r, g, b, 1.0) for b in L for g in L for r in L if (r, g, b) != (0.0, 0.0, 0.0)]
    return out[::7][:n]


def codes(col):
    """unorm8 codes of an exact colour."""
    return bytes(int(round(v * 255)) for v in col)


FS_FLAT = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.color; }
"""


# setBytes --------------------------------------------------------------------------------------------------------

VS_BYTES = """
struct V { float4 pos [[position]]; };
vertex V @FN@(uint vid [[vertex_id]], constant float4 *p [[buffer(0)]], constant float2 &shift [[buffer(3)]]) {
    V o; o.pos = p[vid] + float4(shift, 0.0, 0.0); return o; }
"""
FS_BYTES = """
fragment float4 @FN@(constant float4 &c [[buffer(0)]], constant float4 &d [[buffer(7)]]) {
    return float4(c.r, c.g, d.b, d.a); }
"""


def set_bytes():
    """Vertex positions and a shift from setVertexBytes, colour halves from two setFragmentBytes slots; each
    draw uses whatever was set last, earlier draws keep the bytes they were recorded with."""
    c = Case("arguments_set_bytes", "arguments", "setVertexBytes/setFragmentBytes at indices 0, 3 and 7, rebound "
             "between draws")
    t = c.texture(FMT)
    pid = c.pipeline(c.function(VS_BYTES, "vertex"), c.function(FS_BYTES, "fragment"), [FMT])
    quad = lambda x0, y0, x1, y1: clip_positions(ref.rect_tris(x0, y0, x1, y1), 64, 64)  # noqa: E731
    shift = lambda dx, dy: f32(2.0 * dx / 64, -2.0 * dy / 64)  # noqa: E731
    cols = colours(6)
    # (vertex bytes or None, shift or None, c or None, d or None); every draw lands on its own pixels
    steps = [(quad(2, 2, 14, 14), (0, 0), cols[0], cols[1]),
             (None, (16, 0), None, None),
             (None, (32, 0), cols[2], None),
             (quad(2, 18, 30, 30), (0, 0), None, cols[3]),
             (None, (32, 0), cols[4], cols[5]),
             (quad(2, 34, 62, 46), (0, 16), None, None)]
    cmds = [target_pass(t, 64, 64), wire.pipeline(pid)]
    img = Image(64, 64, CLEAR)
    state = {}
    rect_of = {}
    for i, (vb, sh, cc, dd) in enumerate(steps):
        if vb is not None:
            cmds.append(wire.set_bytes(VERTEX, 0, vb))
            state["rect"] = i
        if sh is not None:
            cmds.append(wire.set_bytes(VERTEX, 3, shift(*sh)))
            state["shift"] = sh
        if cc is not None:
            cmds.append(wire.set_bytes(FRAGMENT, 0, f32(*cc)))
            state["c"] = cc
        if dd is not None:
            cmds.append(wire.set_bytes(FRAGMENT, 7, f32(*dd)))
            state["d"] = dd
        cmds.append(wire.draw(TRIANGLE, 0, 6))
        rect_of[i] = dict(state)
    rects = {0: (2, 2, 14, 14), 3: (2, 18, 30, 30), 5: (2, 34, 62, 46)}
    for i in range(len(steps)):
        s = rect_of[i]
        x0, y0, x1, y1 = rects[s["rect"]]
        dx, dy = s["shift"]
        ref.fill_rect(img, x0 + dx, y0 + dy, x1 + dx, y1 + dy, (s["c"][0], s["c"][1], s["d"][2], s["d"][3]))
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


# buffer offsets ----------------------------------------------------------------------------------------------------

FS_OFFSETS = """
fragment float4 @FN@(const device float4 *a [[buffer(0)]], const device float4 *b [[buffer(2)]]) {
    return float4(a[0].rgb, b[1].a); }
"""


def buffer_offsets():
    """setVertexBuffer/setFragmentBuffer with offsets and setVertexBufferOffset/setFragmentBufferOffset between
    draws (16-byte multiples below 256, device address space)."""
    c = Case("arguments_buffer_offsets", "arguments", "buffer offsets at bind time and changed with "
             "set*BufferOffset between draws, vertex and fragment")
    t = c.texture(FMT)
    pid = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_OFFSETS, "fragment"), [FMT])
    rects = [(2, 2, 30, 30), (34, 2, 62, 30), (2, 34, 30, 62), (34, 34, 62, 62), (12, 12, 52, 52)]
    pos = b"".join(clip_positions(ref.rect_tris(*r), 64, 64) for r in rects)  # 96 bytes per quad
    pb = c.buffer(pos)
    cols = colours(8)
    ab = c.buffer(float4s(cols))                                       # a[0] = cols[off / 16]
    alphas = [0.2, 0.4, 0.6, 0.8, 1.0]
    bb = c.buffer(float4s([(0, 0, 0, a) for a in alphas]))             # b[1] = alphas[off / 16 + 1]
    bb2 = c.buffer(float4s([(0, 0, 0, a) for a in reversed(alphas)]))
    rev = list(reversed(alphas))
    cmds = [target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, pb, 96 * 4),
            wire.buffer(FRAGMENT, 0, ab, 48), wire.buffer(FRAGMENT, 2, bb, 16), wire.draw(TRIANGLE, 0, 6)]
    # (commands before the draw, quad, a[0] colour, b[1] alpha); the centre quad (4) is drawn first
    draws = [([], 4, cols[3], alphas[2]),
             ([wire.buffer_offset(VERTEX, 0, 0), wire.buffer_offset(FRAGMENT, 0, 16)], 0, cols[1], alphas[2]),
             ([wire.buffer_offset(VERTEX, 0, 96), wire.buffer_offset(FRAGMENT, 2, 32)], 1, cols[1], alphas[3]),
             ([wire.buffer_offset(VERTEX, 0, 192), wire.buffer_offset(FRAGMENT, 0, 112), wire.buffer(FRAGMENT, 2, bb2, 0)],
              2, cols[7], rev[1]),
             ([wire.buffer_offset(VERTEX, 0, 288), wire.buffer_offset(FRAGMENT, 0, 0), wire.buffer_offset(FRAGMENT, 2, 48)],
              3, cols[0], rev[4])]
    img = Image(64, 64, CLEAR)
    for k, (pre, q, col, alpha) in enumerate(draws):
        if k:
            cmds += pre + [wire.draw(TRIANGLE, 0, 6)]
        ref.fill_rect(img, *rects[q], (*col[:3], alpha))
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


# many buffers ------------------------------------------------------------------------------------------------------

def _many_buffer_shaders(nfs=31, nvs=30):
    vs = ["struct V { float4 pos [[position]]; uint s [[flat]]; };",
          "vertex V @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]]"]
    vs[1] += "".join(f", constant uint4 &b{i} [[buffer({i})]]" for i in range(1, nvs + 1)) + ") {"
    vs.append("    V o; o.pos = p[vid]; uint s = 0;")
    vs += [f"    s += b{i}.z * {2 * i + 1}u;" for i in range(1, nvs + 1)]
    vs.append("    o.s = s; return o; }")
    fs = ["struct V { float4 pos [[position]]; uint s [[flat]]; };",
          "fragment uint4 @FN@(V in [[stage_in]]" + "".join(f", constant uint4 &b{i} [[buffer({i})]]" for i in range(nfs)) + ") {",
          "    uint m = 0, s = 0;"]
    fs += [f"    m |= b{i}.x; s += b{i}.y * {i + 1}u;" for i in range(nfs)]
    fs.append("    return uint4(m, s, in.s, 0x5a5a5a5au); }")
    return "\n".join(vs) + "\n", "\n".join(fs) + "\n"


def many_buffers():
    """31 fragment buffers (indices 0-30) and 30 vertex buffers (1-30 plus positions at 0), each a distinct
    object with distinct weights; buffer 17 is rebound to another object between the two draws."""
    c = Case("arguments_many_buffers", "arguments", "31 fragment and 31 vertex buffer indices in use, summed with "
             "distinct weights (RGBA32Uint); one rebound between draws", w=32, h=32)
    t = c.texture(U32, 32, 32)
    vsrc, fsrc = _many_buffer_shaders()
    pid = c.pipeline(c.function(vsrc, "vertex"), c.function(fsrc, "fragment"), [U32])
    vals = [(1 << i, i * i + 7, 3 * i + 5, 0) for i in range(31)]
    bufs = [c.buffer(u32(*v)) for v in vals]
    alt = (1 << 17, 1000, 77, 0)
    alt_buf = c.buffer(u32(*alt))
    pb = c.buffer(clip_positions(ref.rect_tris(0, 0, 16, 32) + ref.rect_tris(16, 0, 32, 32), 32, 32))
    cmds = [target_pass(t, 32, 32, clear=(0, 0, 0, 0)), wire.pipeline(pid), wire.buffer(VERTEX, 0, pb)]
    cmds += [wire.buffer(VERTEX, i, bufs[i]) for i in range(1, 31)]
    cmds += [wire.buffer(FRAGMENT, i, bufs[i]) for i in range(31)]
    cmds.append(wire.draw(TRIANGLE, 0, 6))
    cmds += [wire.buffer(VERTEX, 17, alt_buf), wire.buffer(FRAGMENT, 17, alt_buf), wire.draw(TRIANGLE, 6, 6)]
    c.commit(cmds, wire.end())

    def expect(v):
        m = 0
        s = 0
        for i in range(31):
            m |= v[i][0]
            s += v[i][1] * (i + 1)
        vs = sum(v[i][2] * (2 * i + 1) for i in range(1, 31))
        return (m & 0xffffffff, s & 0xffffffff, vs & 0xffffffff, 0x5a5a5a5a)

    img = Image(32, 32, None)
    ref.fill_rect(img, 0, 0, 16, 32, expect(vals))
    vals2 = list(vals)
    vals2[17] = alt
    ref.fill_rect(img, 16, 0, 32, 32, expect(vals2))
    c.check("color", t, U32, img)
    return c


# many textures -----------------------------------------------------------------------------------------------------

TEX_SLOTS = list(range(15)) + [30]


def _tex_args():
    return "".join(f", texture2d<float> t{i} [[texture({s})]]" for i, s in enumerate(TEX_SLOTS))


def _tex_switch(sel):
    body = f"    switch ({sel}) {{\n"
    body += "".join(f"    case {i}: return t{i}.read(uint2(0, 0));\n" for i in range(len(TEX_SLOTS)))
    return body + "    default: return float4(0.5, 0.5, 0.5, 0.5); }\n"


def _textures_src():
    n = len(TEX_SLOTS)
    fs = ("fragment float4 @FN@(float4 pos [[position]]" + _tex_args() + ") {\n"
          + "    uint i = uint(pos.y) / 16 * 4 + uint(pos.x) / 16;\n" + _tex_switch("i") + "}\n")
    vs = ("struct V { float4 pos [[position]]; float4 color [[flat]]; };\n"
          "static float4 pick(uint i" + "".join(f", texture2d<float> t{i}" for i in range(n)) + ") {\n"
          + _tex_switch("i") + "}\n"
          "vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *p [[buffer(0)]]"
          + _tex_args() + ") {\n"
          "    V o; o.pos = p[vid] + float4(0.5 * float(iid % 4), -0.5 * float(iid / 4), 0.0, 0.0);\n"
          "    o.color = pick(iid" + "".join(f", t{i}" for i in range(n)) + "); return o; }\n")
    return vs, fs


def many_textures():
    """16 distinct 1x1 textures at texture indices 0-14 and 30 of each stage, read with read(): the fragment
    stage picks one per 16x16 cell, the vertex stage one per instance."""
    c = Case("arguments_many_textures", "arguments", "16 textures bound per stage (indices 0-14 and 30), each read "
             "with read() in the fragment stage and in the vertex stage")
    t, t2 = c.texture(FMT), c.texture(FMT)
    vsrc, fsrc = _textures_src()
    p_fs = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(fsrc, "fragment"), [FMT])
    p_vs = c.pipeline(c.function(vsrc, "vertex"), c.function(FS_FLAT, "fragment"), [FMT])
    cols = colours(16)
    texs = []
    for col in cols:
        tex = c.texture("RGBA8Unorm", 1, 1, usage=wire.READ, storage=wire.SHARED)
        c.upload(tex, codes(col), 1, 1)
        texs.append(tex)
    full = c.buffer(clip_positions(ref.rect_tris(0, 0, 64, 64), 64, 64))
    cell = c.buffer(clip_positions(ref.rect_tris(2, 2, 14, 14), 64, 64))
    binds = lambda stage: [wire.texture(stage, s, texs[i]) for i, s in enumerate(TEX_SLOTS)]  # noqa: E731
    c.commit(target_pass(t, 64, 64), wire.pipeline(p_fs), wire.buffer(VERTEX, 0, full), binds(FRAGMENT),
             wire.draw(TRIANGLE, 0, 6), wire.end(),
             target_pass(t2, 64, 64), wire.pipeline(p_vs), wire.buffer(VERTEX, 0, cell), binds(VERTEX),
             wire.draw(TRIANGLE, 0, 6, instances=16), wire.end())
    img, img2 = Image(64, 64, None), Image(64, 64, CLEAR)
    for i, col in enumerate(cols):
        x, y = 16 * (i % 4), 16 * (i // 4)
        ref.fill_rect(img, x, y, x + 16, y + 16, col)
        ref.fill_rect(img2, x + 2, y + 2, x + 14, y + 14, col)
    c.check("fragment", t, FMT, img)
    c.check("vertex", t2, FMT, img2)
    return c


# argument buffers --------------------------------------------------------------------------------------------------

AB_SRC_VS = """
struct VArgs { device const float4 *pos; };
struct V { float4 pos [[position]]; };
vertex V @FN@(uint vid [[vertex_id]], constant VArgs &a [[buffer(1)]]) { V o; o.pos = a.pos[vid]; return o; }
"""
AB_SRC_FS = """
struct Args {
    device const float4 *colors;   // offset 0
    texture2d<float> tex;          // offset 8 (MTLResourceID)
    sampler smp;                   // offset 16 (MTLResourceID)
    float4 tint;                   // offset 32
    uint index;                    // offset 48
};
fragment float4 @FN@(float4 pos [[position]], constant Args &a [[buffer(0)]]) {
    uint cell = uint(pos.x) / 16;
    if (cell == 0) return a.colors[a.index];
    if (cell == 1) return a.tex.read(uint2(1, 0));
    if (cell == 2) return a.tex.sample(a.smp, float2(0.25, 0.75));
    return a.tint;
}
"""


def _tex2x2(c, cols):
    tex = c.texture("RGBA8Unorm", 2, 2, usage=wire.READ, storage=wire.SHARED)
    c.upload(tex, b"".join(codes(col) for col in cols), 2, 2)
    return tex


def argument_buffer():
    """Metal 3 tier-2 argument buffer: a device pointer (GPU address + 32), a texture and a sampler
    (gpuResourceID) and plain constants, filled by the host; the vertex stage reads positions through a second
    argument buffer. Referenced resources are made resident with useResource."""
    c = Case("arguments_argument_buffer", "arguments", "tier-2 argument buffers: device pointer, texture2d, sampler, "
             "float4 and uint fields written as gpuAddress/gpuResourceID, resources resident via useResource")
    t = c.texture(FMT)
    pid = c.pipeline(c.function(AB_SRC_VS, "vertex"), c.function(AB_SRC_FS, "fragment"), [FMT])
    cols = colours(13)
    colors_buf = c.buffer(float4s(cols[:6]))
    texels = cols[6:10]                       # (0,0), (1,0), (0,1), (1,1)
    tex = _tex2x2(c, texels)
    smp = c.sampler()
    tint = cols[10]
    pos = c.buffer(clip_positions(ref.rect_tris(0, 4, 64, 60), 64, 64))
    fargs = c.buffer(bytes(32) + f32(*tint) + u32(1, 0, 0, 0), 64)
    c.patch(fargs, 0, colors_buf, add=32)      # colors[i] = cols[2 + i]
    c.patch(fargs, 8, tex)
    c.patch(fargs, 16, smp)
    vargs = c.buffer(bytes(16))
    c.patch(vargs, 0, pos)
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 1, vargs), wire.buffer(FRAGMENT, 0, fargs),
             wire.use(pos), wire.use(colors_buf), wire.use(tex, is_texture=True),
             wire.draw(TRIANGLE, 0, 6), wire.end())
    img = Image(64, 64, CLEAR)
    for i, col in enumerate([cols[2 + 1], texels[1], texels[2], tint]):
        ref.fill_rect(img, 16 * i, 4, 16 * i + 16, 60, col)
    c.check("color", t, FMT, img)
    return c


NESTED_FS = """
struct Inner {
    device const float4 *colors;        // offset 0
    texture2d<float> tex;               // offset 8
};
struct Outer {
    constant Inner *inner;              // offset 0
    array<texture2d<float>, 4> texs;    // offsets 8, 16, 24, 32
    float4 tint;                        // offset 48
};
fragment float4 @FN@(float4 pos [[position]], constant Outer &a [[buffer(0)]]) {
    uint cell = uint(pos.x) / 8;
    if (cell < 4) return a.texs[cell].read(uint2(0, 0));
    if (cell == 4) return a.inner->colors[1];
    if (cell == 5) return a.inner->tex.read(uint2(0, 0));
    return a.tint;
}
"""


def nested():
    """An argument buffer holding a pointer to another argument buffer and an array of four textures indexed
    with a per-pixel cell number."""
    c = Case("arguments_nested", "arguments", "nested argument buffers (constant Inner * in Outer) and "
             "array<texture2d<float>, 4> in an argument buffer, dynamically indexed", w=64, h=16)
    t = c.texture(FMT, 64, 16)
    pid = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(NESTED_FS, "fragment"), [FMT])
    cols = colours(9)
    texs = []
    for col in cols[:5]:
        tex = c.texture("RGBA8Unorm", 1, 1, usage=wire.READ, storage=wire.SHARED)
        c.upload(tex, codes(col), 1, 1)
        texs.append(tex)
    colors_buf = c.buffer(float4s([cols[5], cols[6]]))
    inner = c.buffer(bytes(16))
    c.patch(inner, 0, colors_buf)
    c.patch(inner, 8, texs[4])
    outer = c.buffer(bytes(48) + f32(*cols[7]), 64)
    c.patch(outer, 0, inner)
    for i in range(4):
        c.patch(outer, 8 + 8 * i, texs[i])
    pb = c.buffer(clip_positions(ref.rect_tris(0, 0, 56, 16), 64, 16))
    c.commit(target_pass(t, 64, 16), wire.pipeline(pid), wire.buffer(VERTEX, 0, pb), wire.buffer(FRAGMENT, 0, outer),
             wire.use(inner), wire.use(colors_buf), [wire.use(x, is_texture=True) for x in texs],
             wire.draw(TRIANGLE, 0, 6), wire.end())
    img = Image(64, 16, CLEAR)
    for i, col in enumerate(cols[:4] + [cols[6], cols[4], cols[7]]):
        ref.fill_rect(img, 8 * i, 0, 8 * i + 8, 16, col)
    c.check("color", t, FMT, img)
    return c


# function constants ------------------------------------------------------------------------------------------------

FC_TYPES = """
constant bool kTint [[function_constant(0)]];
constant int kRotate [[function_constant(1)]];
constant float kScale [[function_constant(2)]];
fragment float4 @FN@(constant float4 &base [[buffer(0)]], constant float4 &tint [[buffer(1)]]) {
    float4 c = kTint ? tint : base;
    for (int i = 0; i < kRotate; i++) c = float4(c.g, c.b, c.r, c.a);
    c.r *= kScale;
    return c;
}
"""


def _fc(kind, v):
    if kind == "Bool":
        return pack("<B", int(v))
    return pack("<i", v) if kind == "Int" else pack("<f", v)


def _fc_expect(tint, rot, scale, base, tintc):
    c = list(tintc if tint else base)
    for _ in range(rot):
        c = [c[1], c[2], c[0], c[3]]
    c[0] *= scale
    return tuple(c)


def _fc_types_case(name, about, by_name):
    c = Case(name, "arguments", about)
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    base, tintc = (0.8, 0.4, 1.0, 1.0), (0.2, 1.0, 0.6, 1.0)
    # every red result stays in {0, 0.2, ..., 1}: 0.2*1, 0.4*0.5, 0.8*0.25, 0.2*2, 0.4*2, 0.6*0
    variants = [(True, 0, 1.0), (False, 1, 0.5), (False, 0, 0.25), (True, 0, 2.0), (False, 1, 2.0), (True, 2, 0.0)]
    keys = ["kTint", "kRotate", "kScale"] if by_name else [0, 1, 2]
    rects = [(2 + 21 * (i % 3), 2 + 32 * (i // 3), 20 + 21 * (i % 3), 30 + 32 * (i // 3)) for i in range(6)]
    pos = c.buffer(b"".join(clip_positions(ref.rect_tris(*r), 64, 64) for r in rects))
    cmds = [target_pass(t, 64, 64), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, c.buffer(f32(*base))),
            wire.buffer(FRAGMENT, 1, c.buffer(f32(*tintc)))]
    img = Image(64, 64, CLEAR)
    for i, (tint, rot, scale) in enumerate(variants):
        consts = [(keys[0], "Bool", _fc("Bool", tint)), (keys[1], "Int", _fc("Int", rot)),
                  (keys[2], "Float", _fc("Float", scale))]
        fs = c.function(FC_TYPES, "fragment", constants=consts)
        cmds += [wire.pipeline(c.pipeline(vs, fs, [FMT])), wire.draw(TRIANGLE, 6 * i, 6)]
        out = _fc_expect(tint, rot, scale, base, tintc)
        assert all(round(v * 5) == v * 5 for v in out), out
        ref.fill_rect(img, *rects[i], out)
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


def fc_index():
    return _fc_types_case("arguments_fc_index", "function constants bool/int/float set by index; a bool selects a "
                          "buffer, an int is a loop bound, a float a scale (6 specializations)", False)


def fc_name():
    return _fc_types_case("arguments_fc_name", "the same bool/int/float function constants set by name", True)


FC_DEFINED = """
constant float4 kColor [[function_constant(3)]];
constant int kOpt [[function_constant(4)]];
constant bool kHasOpt = is_function_constant_defined(kOpt);
constant int kGreen = kHasOpt ? kOpt : 4;
fragment float4 @FN@() { float4 c = kColor; c.g = float(kGreen) * 0.2; return c; }
"""


def fc_defined():
    """is_function_constant_defined: an optional int constant falls back to a default when it is not set; a
    float4 constant is set by name in one specialization and by index in another."""
    c = Case("arguments_fc_defined", "arguments", "is_function_constant_defined() fallback for an unset constant; "
             "float4 constant by name and by index")
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    rects = [(2, 2, 30, 30), (34, 2, 62, 30), (2, 34, 30, 62), (34, 34, 62, 62)]
    pos = c.buffer(b"".join(clip_positions(ref.rect_tris(*r), 64, 64) for r in rects))
    variants = [([("kColor", "Float4", f32(1.0, 0.0, 0.2, 1.0))], (1.0, 0.8, 0.2, 1.0)),
                ([(3, "Float4", f32(0.4, 0.0, 0.6, 1.0)), (4, "Int", pack("<i", 1))], (0.4, 0.2, 0.6, 1.0)),
                ([("kColor", "Float4", f32(0.0, 0.0, 1.0, 1.0)), ("kOpt", "Int", pack("<i", 3))], (0.0, 0.6, 1.0, 1.0)),
                ([(3, "Float4", f32(0.6, 0.0, 0.0, 1.0)), ("kOpt", "Int", pack("<i", 0))], (0.6, 0.0, 0.0, 1.0))]
    cmds = [target_pass(t, 64, 64), wire.buffer(VERTEX, 0, pos)]
    img = Image(64, 64, CLEAR)
    for i, (consts, out) in enumerate(variants):
        fs = c.function(FC_DEFINED, "fragment", constants=consts)
        cmds += [wire.pipeline(c.pipeline(vs, fs, [FMT])), wire.draw(TRIANGLE, 6 * i, 6)]
        ref.fill_rect(img, *rects[i], out)
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


FC_GATED_FS = """
constant bool kExtra [[function_constant(0)]];
constant int kCount [[function_constant(1)]];
fragment float4 @FN@(constant float4 &base [[buffer(0)]],
                     constant float4 &extra [[buffer(1), function_constant(kExtra)]],
                     constant float *steps [[buffer(2)]]) {
    float4 c = base;
    for (int i = 0; i < kCount; i++) c.g = steps[i];
    if (kExtra) c.b = extra.b;
    return c;
}
"""
FC_GATED_VS = """
constant bool kShift [[function_constant(5)]];
struct V { float4 pos [[position]]; };
vertex V @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]],
              constant float2 &shift [[buffer(1), function_constant(kShift)]]) {
    V o; o.pos = p[vid]; if (kShift) o.pos.xy += shift; return o; }
"""


def fc_gated():
    """[[function_constant]]-gated arguments: the gated buffer is bound only for the specialization that uses
    it; an int constant bounds a loop; a vertex-stage bool gates a shift argument."""
    c = Case("arguments_fc_gated", "arguments", "function_constant-gated vertex/fragment arguments (left unbound "
             "when off), an int constant as a loop bound")
    t = c.texture(FMT)
    vs_off = c.function(FC_GATED_VS, "vertex", constants=[(5, "Bool", b"\0")])
    vs_on = c.function(FC_GATED_VS, "vertex", constants=[("kShift", "Bool", b"\1")])
    fs_a = c.function(FC_GATED_FS, "fragment", constants=[(0, "Bool", b"\0"), (1, "Int", pack("<i", 1))])
    fs_b = c.function(FC_GATED_FS, "fragment", constants=[(0, "Bool", b"\1"), (1, "Int", pack("<i", 3))])
    steps = [0.4, 0.2, 0.8]
    base, extra = (0.6, 0.0, 0.2, 1.0), (0.0, 0.0, 1.0, 1.0)
    pos = c.buffer(clip_positions(ref.rect_tris(2, 2, 30, 30), 64, 64))
    sb = c.buffer(f32(*steps))
    cmds = [target_pass(t, 64, 64), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, c.buffer(f32(*base))),
            wire.buffer(FRAGMENT, 2, sb)]
    img = Image(64, 64, CLEAR)
    # (vertex fn, fragment fn, shift pixels or None, expected)
    draws = [(vs_off, fs_a, None, (0.6, steps[0], base[2], 1.0)),
             (vs_on, fs_a, (32, 0), (0.6, steps[0], base[2], 1.0)),
             (vs_on, fs_b, (0, 32), (0.6, steps[2], extra[2], 1.0))]
    bound_extra = False
    for vf, ff, sh, out in draws:
        if ff == fs_b and not bound_extra:
            cmds.append(wire.buffer(FRAGMENT, 1, c.buffer(f32(*extra))))
            bound_extra = True
        if sh is not None:
            cmds.append(wire.buffer(VERTEX, 1, c.buffer(f32(2.0 * sh[0] / 64, -2.0 * sh[1] / 64))))
        cmds += [wire.pipeline(c.pipeline(vf, ff, [FMT])), wire.draw(TRIANGLE, 0, 6)]
        dx, dy = sh or (0, 0)
        ref.fill_rect(img, 2 + dx, 2 + dy, 30 + dx, 30 + dy, out)
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


# Program-scope constant arrays ------------------------------------------------------------------------------------
# iOS apps often keep quad corners or palettes in a program-scope `constant` array indexed at run time.

_CA_VS_TABLE = """
constant float2 corners[6] = { float2(0, 0), float2(1, 0), float2(0, 1), float2(1, 0), float2(1, 1), float2(0, 1) };
struct V { float4 pos [[position]]; float4 color [[flat]]; uint idx [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]]) {
    float2 p = float2(4.0 + 15.0 * float(iid), 8.0) + corners[vid] * float2(12.0, 48.0);
    V o; o.pos = float4(p.x / 32.0 - 1.0, 1.0 - p.y / 32.0, 0.0, 1.0);
    o.color = float4(float(iid & 1), float((iid >> 1) & 1), 1.0, 1.0); o.idx = iid; return o; }
"""

_CA_VS_MATH = """
struct V { float4 pos [[position]]; float4 color [[flat]]; uint idx [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]]) {
    float2 corner = float2((vid == 1 || vid == 3 || vid == 4) ? 1.0 : 0.0, (vid == 2 || vid == 4 || vid == 5) ? 1.0 : 0.0);
    float2 p = float2(4.0 + 15.0 * float(iid), 8.0) + corner * float2(12.0, 48.0);
    V o; o.pos = float4(p.x / 32.0 - 1.0, 1.0 - p.y / 32.0, 0.0, 1.0);
    o.color = float4(float(iid & 1), float((iid >> 1) & 1), 1.0, 1.0); o.idx = iid; return o; }
"""

_CA_FS_TABLE = """
constant float4 palette[4] = { float4(1, 0, 0, 1), float4(0, 1, 0, 1), float4(0, 0, 1, 1), float4(1, 1, 0, 1) };
struct V { float4 pos [[position]]; float4 color [[flat]]; uint idx [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return palette[in.idx]; }
"""

_CA_FS_VARYING = """
struct V { float4 pos [[position]]; float4 color [[flat]]; uint idx [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.color; }
"""


def _constant_array(name, about, vs_src, fs_src, table_colours):
    c = Case(name, "arguments", about)
    t = c.texture(FMT)
    pid = c.pipeline(c.function(vs_src, "vertex"), c.function(fs_src, "fragment"), [FMT])
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.draw(TRIANGLE, 0, 6, 4), wire.end())
    img = Image(c.w, c.h, CLEAR)
    for i in range(4):
        col = PALETTE[i] if table_colours else (float(i & 1), float((i >> 1) & 1), 1.0, 1.0)
        ref.fill_rect(img, 4 + 15 * i, 8, 16 + 15 * i, 56, col)
    c.check("color", t, FMT, img)
    return c


def constant_array_vs():
    return _constant_array("arguments_constant_array_vs", "program-scope constant float2[6] quad corners "
                           "indexed by [[vertex_id]] (vertex stage)", _CA_VS_TABLE, _CA_FS_VARYING, False)


def constant_array_fs():
    return _constant_array("arguments_constant_array_fs", "program-scope constant float4[4] palette indexed "
                           "by a flat varying (fragment stage)", _CA_VS_MATH, _CA_FS_TABLE, True)



# constant data past 128 bytes --------------------------------------------------------------------------------------
# A program-scope constant table the shader indexes dynamically reaches the GPU as constant data: a pointer to
# the bytes, which the driver uploads whole (RealityKit's unlit and video pipelines carry 248 to 264 bytes, the
# metal3 cube 180). These tables hold 256 bytes (fragment), 1 KiB (vertex) and 9 KiB (compute) of distinct
# full-width words. 9 KiB is past the 1 KiB a native driver with fixed literal storage holds, the size class of
# MTLSim's own ASTC-decode blit kernel (9120 table bytes), which every buffer-to-texture upload of an ASTC
# texture builds.

def _table(n, seed):
    """n distinct uint4 rows of full-width words."""
    return [tuple((seed * 0x9e3779b1 + (4 * i + k) * 0x85ebca77 + ((i * i + k) << 21)) & 0xffffffff
                  for k in range(4)) for i in range(n)]


def _metal_table(name, rows):
    body = ", ".join(f"uint4({', '.join(f'{v:#010x}u' for v in r)})" for r in rows)
    return f"constant uint4 {name}[{len(rows)}] = {{ {body} }};\n"


_CD_FS_ROWS = _table(16, 1)
_CD_VS_ROWS = _table(64, 2)
_CD_CS_ROWS = _table(576, 3)

_CD_VS_POSITIONS = """
vertex float4 @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]]) { return p[vid]; }
"""
_CD_FS_TABLE = _metal_table("table", _CD_FS_ROWS) + """
fragment uint4 @FN@(float4 pos [[position]]) {
    uint x = uint(pos.x), y = uint(pos.y);
    return table[(x + 3u * y) & 15u] ^ uint4(x, y, x * y, 0x5a5a5a5au); }
"""
_CD_VS_TABLE = _metal_table("table", _CD_VS_ROWS) + """
struct V { float4 pos [[position]]; uint4 color [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]]) {
    float2 corner = float2((vid == 1 || vid == 3 || vid == 4) ? 1.0 : 0.0, (vid == 2 || vid == 4 || vid == 5) ? 1.0 : 0.0);
    float2 px = (float2(iid % 4u, iid / 4u) + corner) * 8.0;
    V o;
    o.pos = float4(px.x / 16.0 - 1.0, 1.0 - px.y / 16.0, 0.0, 1.0);
    uint i = 4u * iid;
    o.color = table[i] + table[i + 1u] * 3u + table[i + 2u] * 5u + table[i + 3u] * 7u;
    return o; }
"""
_CD_CS_TABLE = _metal_table("table", _CD_CS_ROWS) + """
kernel void @FN@(device uint4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = table[(i * 37u + 11u) % 576u] ^ (table[(i * 101u) % 576u] >> 3) ^ uint4(i, i * 3u, ~i, 0xa5a5a5a5u); }
"""
_CD_FS_FLAT = """
struct V { float4 pos [[position]]; uint4 color [[flat]]; };
fragment uint4 @FN@(V in [[stage_in]]) { return in.color; }
"""


def constant_data_256_fs():
    c = Case("arguments_constant_data_256_fs", "arguments", "program-scope constant uint4[16] (256 bytes) indexed "
             "per fragment by its position (RGBA32Uint, exact)", w=32, h=32)
    t = c.texture(U32, 32, 32)
    pid = c.pipeline(c.function(_CD_VS_POSITIONS, "vertex"), c.function(_CD_FS_TABLE, "fragment"), [U32])
    pb = c.buffer(clip_positions(ref.rect_tris(0, 0, 32, 32), 32, 32))
    c.commit([target_pass(t, 32, 32, clear=(0, 0, 0, 0)), wire.pipeline(pid), wire.buffer(VERTEX, 0, pb),
              wire.draw(TRIANGLE, 0, 6)], wire.end())
    img = Image(32, 32, None)
    for y in range(32):
        for x in range(32):
            row = _CD_FS_ROWS[(x + 3 * y) & 15]
            img[x, y] = tuple((a ^ b) & 0xffffffff for a, b in zip(row, (x, y, x * y, 0x5a5a5a5a)))
    c.check("color", t, U32, img)
    return c


def constant_data_1k_vs():
    c = Case("arguments_constant_data_1k_vs", "arguments", "program-scope constant uint4[64] (1 KiB) indexed by "
             "[[instance_id]] in the vertex stage, sixteen 8x8 cells (RGBA32Uint, exact)", w=32, h=32)
    t = c.texture(U32, 32, 32)
    pid = c.pipeline(c.function(_CD_VS_TABLE, "vertex"), c.function(_CD_FS_FLAT, "fragment"), [U32])
    c.commit([target_pass(t, 32, 32, clear=(0, 0, 0, 0)), wire.pipeline(pid), wire.draw(TRIANGLE, 0, 6, 16)],
             wire.end())
    img = Image(32, 32, None)
    for i in range(16):
        rows = _CD_VS_ROWS[4 * i:4 * i + 4]
        value = tuple(sum(m * r[k] for m, r in zip((1, 3, 5, 7), rows)) & 0xffffffff for k in range(4))
        ref.fill_rect(img, 8 * (i % 4), 8 * (i // 4), 8 * (i % 4) + 8, 8 * (i // 4) + 8, value)
    c.check("color", t, U32, img)
    return c


def _cd_cs_expect(n):
    words = []
    for i in range(n):
        a, b = _CD_CS_ROWS[(i * 37 + 11) % 576], _CD_CS_ROWS[(i * 101) % 576]
        x = (i, i * 3, ~i, 0xa5a5a5a5)
        words += [(a[k] ^ (b[k] >> 3) ^ x[k]) & 0xffffffff for k in range(4)]
    return words


def constant_data_9k_cs():
    c = Case("arguments_constant_data_9k_cs", "arguments", "program-scope constant uint4[576] (9 KiB of literal "
             "bytes, past a fixed 1 KiB literal store) indexed per thread in a compute kernel, 1024 threads (exact)")
    n = 1024
    out = c.buffer(bytes(16 * n))
    pid = c.compute_pipeline(c.function(_CD_CS_TABLE, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, out),
             wire.dispatch_threads((n, 1, 1), (64, 1, 1)), wire.cs_end())
    words = _cd_cs_expect(n)
    c.check_buffer("out", out, 0, pack(f"<{len(words)}I", *words), wire.spec(wire.UNSIGNED, 4, 4, 4))
    return c


CASES = [set_bytes, buffer_offsets, many_buffers, many_textures, argument_buffer, nested, fc_index, fc_name,
         fc_defined, fc_gated, constant_array_vs, constant_array_fs, constant_data_256_fs, constant_data_1k_vs,
         constant_data_9k_cs]

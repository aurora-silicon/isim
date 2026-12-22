#!/usr/bin/env python3
"""Synthesize a render-pipeline capture set that sweeps the native import space.

Each case is a Metal source compiled with Apple's toolchain (x86sim on PATH)
into single-function libraries, and written as an mtlvk capture: <id>.txt,
<id>.state, <id>-vert.metallib and <id>-frag.metallib. Replay the directory
with aot.py or batch.py, or encode it for mtlvk selftest. Nothing here is an
Apple artifact until the toolchain runs; keep the output private.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import subprocess

from metalenum import PIXELFORMAT, VERTEXFORMAT

EMPTY = "FunctionConstantValues { by_index: {}, by_name: {} }"
RUST = {m: r for r, (_, m) in PIXELFORMAT.items()}
VALUE = {m: v for _, (v, m) in PIXELFORMAT.items()}
VRUST = {m: r for r, (_, m) in VERTEXFORMAT.items()}
COLOR_FORMATS = (
    "R8Unorm R8Unorm_sRGB R8Snorm R8Uint R8Sint R16Unorm R16Snorm R16Uint R16Sint R16Float "
    "RG8Unorm RG8Unorm_sRGB RG8Snorm RG8Uint RG8Sint B5G6R5Unorm A1BGR5Unorm ABGR4Unorm BGR5A1Unorm "
    "R32Uint R32Sint R32Float RG16Unorm RG16Snorm RG16Uint RG16Sint RG16Float RGBA8Unorm "
    "RGBA8Unorm_sRGB RGBA8Snorm RGBA8Uint RGBA8Sint BGRA8Unorm BGRA8Unorm_sRGB RGB10A2Unorm "
    "RGB10A2Uint RG11B10Float RGB9E5Float BGR10A2Unorm BGR10_XR BGR10_XR_sRGB RG32Uint RG32Sint "
    "RG32Float RGBA16Unorm RGBA16Snorm RGBA16Uint RGBA16Sint RGBA16Float BGRA10_XR BGRA10_XR_sRGB "
    "RGBA32Uint RGBA32Sint RGBA32Float").split()
DEPTH = {"Depth16Unorm": (True, False), "Depth32Float": (True, False), "Stencil8": (False, True),
         "Depth24Unorm_Stencil8": (True, True), "Depth32Float_Stencil8": (True, True)}
MASKS = {"All": 15, "None": 0, "Red": 8, "Green": 4, "Blue": 2, "Alpha": 1}
HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"
FULL = ("struct V { float4 pos [[position]]; float2 uv; };\n",
        """vertex V vs(uint id [[vertex_id]]) {
  float2 p = float2(float((id << 1) & 2), float(id & 2));
  V v; v.pos = float4(p * 2 - 1, 0.5, 1); v.uv = p; return v; }
""")


def kind(fmt):
    return "uint4" if "Uint" in fmt else "int4" if "Sint" in fmt else "float4"


def value(fmt, i=0):
    if "Uint" in fmt:
        return f"uint4({1 + i}, 2, 3, 1)"
    if "Sint" in fmt:
        return f"int4({-1 - i}, 2, -3, 1)"
    return f"float4(0.25, 0.5, {0.125 * (i + 1)}, 0.75)"


def mask_debug(mask):
    if mask == 15:
        return "MTLColorWriteMaskAll"
    if mask == 0:
        return "MTLColorWriteMaskNone"
    names = [n for n, bit in (("Red", 8), ("Green", 4), ("Blue", 2), ("Alpha", 1)) if mask & bit]
    return " | ".join("MTLColorWriteMask" + n for n in names)


def attachment(fmt, mask=15, blend=None):
    blend = blend or ("false", "One", "Zero", "Add", "One", "Zero", "Add")
    fields = ["pixel_format", "blending_enabled", "source_rgb_blend_factor",
              "destination_rgb_blend_factor", "rgb_blend_operation", "source_alpha_blend_factor",
              "destination_alpha_blend_factor", "alpha_blend_operation", "write_mask"]
    values = [RUST[fmt], *blend, mask_debug(mask)]
    return "Some(ColorAttachmentDescriptor { " + ", ".join(f"{k}: {v}" for k, v in zip(fields, values)) + " })"


def fragment(rts, body="", extra_in="", ret=None):
    """A fragment function writing a fixed value to each present target."""
    members = "".join(f"  {kind(f)} c{i} [[color({i})]];\n" for i, f in rts)
    assigns = "".join(f"  o.c{i} = {value(f, i)};\n" for i, f in rts)
    out = f"struct O {{\n{members}{ret or ''}}};\n" if rts or ret else ""
    sig = f"fragment {'O' if out else 'void'} fs(V in [[stage_in]]{extra_in})"
    return out + sig + " {\n" + ("  O o;\n" if out else "") + assigns + body + ("  return o;\n" if out else "") + "}\n"


class Case:
    def __init__(self, name, fs, colors=(), depth=None, stencil=None, samples=1, topo=3,
                 vs=FULL, vd=None, a2c=False, blend=None, vertex_only=False, a2o=False, constants=None):
        self.name, self.fs, self.colors, self.depth, self.stencil = name, fs, list(colors), depth, stencil
        self.samples, self.topo, self.vs, self.vd, self.a2c = samples, topo, vs, vd, a2c
        self.vertex_only, self.a2o = vertex_only, a2o
        # {"vertex"|"fragment": [(index or name, MTLDataType name, bytes)]}
        self.constants = constants or {}

    def files(self):
        slots = ["None"] * 8
        labels = []
        for i, fmt, mask, blend in self.colors:
            slots[i] = attachment(fmt, mask, blend)
            labels.append(f"{i}:{RUST[fmt]}" + ("+blend" if blend and blend[0] == "true" else ""))
        if self.vd:
            layouts, attrs = self.vd
            lay = ", ".join(f"{i}: VertexBufferLayoutDescriptor {{ stride: Some({s}), step_function: {f}, step_rate: {r} }}"
                            for i, (s, f, r) in layouts.items())
            att = ", ".join(f"{i}: VertexAttributeDescriptor {{ format: {VRUST[f]}, offset: {o}, buffer_index: {b} }}"
                            for i, (f, o, b) in attrs.items())
            layout = f"Some(VertexDescriptor {{ layouts: {{{lay}}}, attributes: {{{att}}} }})"
            counts = f"vd 1 layouts {len(layouts)} attrs {len(attrs)}"
        else:
            layout, counts = "None", "vd 0 layouts 0 attrs 0"
        depth = VALUE[self.depth] if self.depth else 0
        stencil = VALUE[self.stencil] if self.stencil else 0
        header = (f"colors {json.dumps(labels, separators=(', ', ': '))} depth {depth} stencil {stencil} "
                  f"samples {self.samples} topo {self.topo} {counts} a2c {int(self.a2c)} a2o {int(self.a2o)} raster 1")
        text = header + "\nvert: vs\n" + ("" if self.vertex_only else "frag: fs\n")
        vc, fc = (debug_constants(self.constants.get(s, ())) for s in ("vertex", "fragment"))
        state = "\n".join(["[" + ", ".join(slots) + "]", layout, vc,
                           "None" if self.vertex_only else f"Some({fc})"]) + "\n"
        return text, state


def debug_constants(values):
    """FunctionConstantValues as mtlvk writes it: Rust Debug of two BTreeMaps."""
    def value(ty, data):
        return f"FunctionConstantValue {{ ty: {ty}, bytes: [{', '.join(map(str, data))}] }}"
    index = sorted((k, ty, data) for k, ty, data in values if isinstance(k, int))
    name = sorted((k, ty, data) for k, ty, data in values if isinstance(k, str))
    by_index = ", ".join(f"{k}: {value(ty, data)}" for k, ty, data in index)
    by_name = ", ".join(f'"{k}": {value(ty, data)}' for k, ty, data in name)
    return f"FunctionConstantValues {{ by_index: {{{by_index}}}, by_name: {{{by_name}}} }}"


def cases():
    out = []
    add = out.append
    for f in COLOR_FORMATS:
        add(Case(f"fmt-{f}", fragment([(0, f)]), [(0, f, 15, None)]))
    mrt = ["BGRA8Unorm", "RGBA16Float", "R8Unorm", "RG16Float", "R32Float", "RGBA8Unorm", "R16Float", "RG8Unorm"]
    for n in range(2, 9):
        rts = list(enumerate(mrt[:n]))
        add(Case(f"mrt-{n}", fragment(rts), [(i, f, 15, None) for i, f in rts]))
    add(Case("mrt-8x-rgba32f", fragment([(i, "RGBA32Float") for i in range(8)]),
             [(i, "RGBA32Float", 15, None) for i in range(8)]))
    add(Case("mrt-4x-rgba32f", fragment([(i, "RGBA32Float") for i in range(4)]),
             [(i, "RGBA32Float", 15, None) for i in range(4)]))
    for gap in ((0, 2), (1,), (0, 3, 7), (2, 5)):
        rts = [(i, mrt[i]) for i in gap]
        add(Case("gap-" + "-".join(map(str, gap)), fragment(rts), [(i, f, 15, None) for i, f in rts]))
    for m in (8, 4, 2, 1, 12, 10, 5, 14, 0):
        add(Case(f"mask-rgba8-{m}", fragment([(0, "RGBA8Unorm")]), [(0, "RGBA8Unorm", m, None)]))
    for m in (8, 4):
        add(Case(f"mask-rg16f-{m}", fragment([(0, "RG16Float")]), [(0, "RG16Float", m, None)]))
    add(Case("mask-mrt-0-15", fragment([(0, "BGRA8Unorm"), (1, "RG16Float")]),
             [(0, "BGRA8Unorm", 0, None), (1, "RG16Float", 15, None)]))
    blends = {
        "over": ("true", "One", "OneMinusSourceAlpha", "Add", "One", "OneMinusSourceAlpha", "Add"),
        "add": ("true", "One", "One", "Add", "One", "One", "Add"),
        "minmax": ("true", "One", "One", "Min", "One", "One", "Max"),
        "sub": ("true", "SourceAlpha", "DestinationColor", "Subtract", "Zero", "One", "ReverseSubtract"),
        "const": ("true", "BlendColor", "OneMinusBlendColor", "Add", "BlendAlpha", "OneMinusBlendAlpha", "Add"),
        "sat": ("true", "SourceAlphaSaturated", "OneMinusDestinationAlpha", "Add", "One", "Zero", "Add"),
    }
    for name, b in blends.items():
        add(Case(f"blend-{name}", fragment([(0, "BGRA8Unorm")]), [(0, "BGRA8Unorm", 15, b)]))
    add(Case("blend-mrt", fragment([(0, "BGRA8Unorm"), (1, "RGBA16Float")]),
             [(0, "BGRA8Unorm", 15, blends["over"]), (1, "RGBA16Float", 15, blends["add"])]))
    dual = """struct O { float4 c [[color(0), index(0)]]; float4 s [[color(0), index(1)]]; };
fragment O fs(V in [[stage_in]]) { O o; o.c = float4(0.5); o.s = float4(0.25); return o; }
"""
    add(Case("blend-dual", dual, [(0, "BGRA8Unorm", 15, ("true", "Source1Color", "OneMinusSource1Color", "Add", "One", "Zero", "Add"))]))
    one = [(0, "BGRA8Unorm", 15, None)]
    for d, (has_d, has_s) in DEPTH.items():
        add(Case(f"ds-{d}", fragment([(0, "BGRA8Unorm")]), one,
                 depth=d if has_d else None, stencil=d if has_s else None))
    zs = ", ".join(["float d [[depth(any)]];\n"])
    add(Case("zwrite-any", fragment([(0, "BGRA8Unorm")], "  o.d = in.uv.x;\n", ret="  float d [[depth(any)]];\n"),
             one, depth="Depth32Float"))
    add(Case("zwrite-greater", fragment([(0, "BGRA8Unorm")], "  o.d = 0.75;\n", ret="  float d [[depth(greater)]];\n"),
             one, depth="Depth32Float"))
    add(Case("zwrite-only", "struct O { float d [[depth(any)]]; };\nfragment O fs(V in [[stage_in]]) { O o; o.d = in.uv.y; return o; }\n",
             [], depth="Depth32Float"))
    add(Case("swrite", fragment([(0, "BGRA8Unorm")], "  o.s = 7;\n", ret="  uint s [[stencil]];\n"),
             one, depth="Depth32Float_Stencil8", stencil="Depth32Float_Stencil8"))
    add(Case("stencil-only-vs", "", [], stencil="Stencil8", vertex_only=True))
    add(Case("depth-only-vs", "", [], depth="Depth32Float", vertex_only=True))
    add(Case("discard", fragment([(0, "BGRA8Unorm")], "  if (in.uv.x > 0.5) discard_fragment();\n"), one))
    for s in (2, 4):
        add(Case(f"msaa-{s}", fragment([(0, "BGRA8Unorm")]), one, samples=s))
        add(Case(f"msaa-{s}-depth", fragment([(0, "BGRA8Unorm")]), one, samples=s, depth="Depth32Float"))
        add(Case(f"msaa-{s}-mrt", fragment([(0, "BGRA8Unorm"), (1, "RGBA16Float")]),
                 [(0, "BGRA8Unorm", 15, None), (1, "RGBA16Float", 15, None)], samples=s))
        add(Case(f"persample-{s}", fragment([(0, "BGRA8Unorm")], "  o.c0.x = float(sid) * 0.25;\n",
                                                   ", uint sid [[sample_id]]"), one, samples=s))
        add(Case(f"samplemask-{s}", fragment([(0, "BGRA8Unorm")], "  o.m = 0x5;\n", ret="  uint m [[sample_mask]];\n"),
                 one, samples=s))
        add(Case(f"a2c-{s}", fragment([(0, "BGRA8Unorm")]), one, samples=s, a2c=True))
    vs_attr = ("""struct V { float4 pos [[position]]; float2 uv; float3 n [[flat]]; float w [[center_no_perspective]];
  float2 c [[centroid_perspective]]; float s [[sample_perspective]]; };
""", """vertex V vs(uint id [[vertex_id]]) {
  float2 p = float2(float((id << 1) & 2), float(id & 2));
  V v; v.pos = float4(p * 2 - 1, 0.5, 1); v.uv = p; v.n = float3(p, 1); v.w = p.x; v.c = p; v.s = p.y; return v; }
""")
    add(Case("interp", fragment([(0, "RGBA16Float")], "  o.c0 = float4(in.n.x + in.w, in.c.x, in.s, in.uv.y);\n"),
             [(0, "RGBA16Float", 15, None)], samples=4, vs=vs_attr))
    add(Case("frontfacing", fragment([(0, "BGRA8Unorm")], "  o.c0.x = ff ? 1.0 : 0.0;\n",
                                            ", bool ff [[front_facing]]"), one))
    add(Case("primid", fragment([(0, "R32Uint")], "  o.c0.x = pid;\n", ", uint pid [[primitive_id]]"),
             [(0, "R32Uint", 15, None)]))
    point_vs = ("struct V { float4 pos [[position]]; float size [[point_size]]; float2 uv; };\n", """vertex V vs(uint id [[vertex_id]]) { V v; v.pos = float4(float(id) * 0.1 - 0.5, 0, 0.5, 1); v.size = 8; v.uv = 0; return v; }
""")
    add(Case("points", fragment([(0, "BGRA8Unorm")], "  o.c0.xy = pc;\n", ", float2 pc [[point_coord]]"),
             one, topo=1, vs=point_vs))
    add(Case("lines", fragment([(0, "BGRA8Unorm")]), one, topo=2))
    layer_vs = ("struct V { float4 pos [[position]]; float2 uv; uint layer [[render_target_array_index]]; };\n", """vertex V vs(uint id [[vertex_id]], uint inst [[instance_id]]) {
  float2 p = float2(float((id << 1) & 2), float(id & 2));
  V v; v.pos = float4(p * 2 - 1, 0.5, 1); v.uv = p; v.layer = inst; return v; }
""")
    add(Case("layered", fragment([(0, "BGRA8Unorm")]), one, topo=3, vs=layer_vs))
    attr_vs = ("struct V { float4 pos [[position]]; float2 uv; };\n",
               """struct A { float4 p [[attribute(0)]]; float2 uv [[attribute(1)]]; half4 c [[attribute(2)]]; float s [[attribute(5)]]; };
vertex V vs(A a [[stage_in]]) { V v; v.pos = a.p * a.s + float4(a.c); v.uv = a.uv; return v; }
""")
    vd1 = ({0: (32, "PerVertex", 1), 2: (4, "PerInstance", 1)},
           {0: ("Float4", 0, 0), 1: ("Float2", 16, 0), 2: ("UChar4Normalized", 24, 0), 5: ("Float", 0, 2)})
    add(Case("vd-mixed", fragment([(0, "BGRA8Unorm")]), one, vs=attr_vs, vd=vd1))
    vd2 = ({1: (12, "PerVertex", 1), 3: (8, "PerInstance", 3), 30: (16, "Constant", 0)},
           {0: ("Float3", 0, 1), 1: ("Half2", 0, 3), 2: ("UInt1010102Normalized", 4, 3), 5: ("Float", 0, 30)})
    add(Case("vd-steps", fragment([(0, "BGRA8Unorm")]), one, vs=attr_vs, vd=vd2))
    vd3 = ({0: (48, "PerVertex", 1)}, {0: ("Float4", 0, 0), 1: ("Float2", 16, 0), 2: ("Half4", 32, 0), 5: ("Float", 40, 0)})
    add(Case("vd-interleaved", fragment([(0, "BGRA8Unorm")]), one, vs=attr_vs, vd=vd3))
    many = ", ".join(f"texture2d<half> t{i} [[texture({i})]]" for i in range(31))
    sampled = " + ".join(f"t{i}.sample(s, in.uv)" for i in range(31))
    add(Case("tex-31", f"fragment half4 fs(V in [[stage_in]], {many}) {{ constexpr sampler s(filter::linear); return {sampled}; }}\n", one))
    smps = ", ".join(f"sampler s{i} [[sampler({i})]]" for i in range(16))
    sampled = " + ".join(f"t.sample(s{i}, in.uv)" for i in range(16))
    add(Case("smp-16", f"fragment half4 fs(V in [[stage_in]], texture2d<half> t [[texture(0)]], {smps}) {{ return {sampled}; }}\n", one))
    add(Case("argbuf", """struct Args { texture2d<half> t [[id(0)]]; sampler s [[id(1)]]; constant float4 *k [[id(2)]]; };
fragment half4 fs(V in [[stage_in]], constant Args &a [[buffer(0)]]) { return a.t.sample(a.s, in.uv) * half4(a.k[0]); }
""", one))
    bufs = ", ".join(f"constant float4 *b{i} [[buffer({i})]]" for i in range(31))
    summed = " + ".join(f"b{i}[0]" for i in range(31))
    add(Case("buf-31", f"fragment float4 fs(V in [[stage_in]], {bufs}) {{ return {summed}; }}\n", one))
    add(Case("fetch", """fragment half4 fs(V in [[stage_in]], half4 d [[color(0)]]) { return d * 0.5h; }
""", one))
    # Vertex outputs beyond position and plain varyings. New cases go last so
    # existing case identifiers stay stable.
    tri = """  float2 p = float2(float((id << 1) & 2), float(id & 2));
  V v; v.pos = float4(p * 2 - 1, 0.5, 1); v.uv = p;
"""
    def vout(name, members, assigns, fs_body="", fs=None, topo=3):
        vs = (f"struct V {{ float4 pos [[position]]; float2 uv; {members} }};\n",
              f"vertex V vs(uint id [[vertex_id]], uint inst [[instance_id]]) {{\n{tri}{assigns} return v; }}\n")
        add(Case(f"vout-{name}", fs or fragment([(0, "RGBA16Float")], fs_body), [(0, "RGBA16Float", 15, None)],
                 topo=topo, vs=vs))
    plain = ("struct F { float4 pos [[position]]; float2 uv; };\n"
             "fragment float4 fs(F in [[stage_in]]) { return float4(in.uv, 0, 1); }\n")
    vout("clip1", "float cd [[clip_distance]] [1];", "  v.cd[0] = p.x - 0.25;\n", fs=plain)
    vout("clip2", "float cd [[clip_distance]] [2];", "  v.cd[0] = p.x - 0.25; v.cd[1] = p.y - 0.25;\n", fs=plain)
    vout("clip8", "float cd [[clip_distance]] [8];", "  for (int i = 0; i < 8; i++) v.cd[i] = p.x - 0.1 * i;\n", fs=plain)
    vout("psize-tri", "float ps [[point_size]];", "  v.ps = 4;\n")
    vout("half", "half4 h; half2 g; half k;", "  v.h = half4(half2(p), 0, 1); v.g = half2(p); v.k = 1;\n",
         "  o.c0 = float4(in.h) + float4(float2(in.g), in.k, 0);\n")
    vout("int", "uint k [[flat]]; int2 j [[flat]];", "  v.k = id; v.j = int2(id, -1);\n",
         "  o.c0.x = float(in.k + uint(in.j.x));\n")
    vout("sizes", "float a; float3 b; half c; float2 d; uchar e [[flat]];",
         "  v.a = p.x; v.b = float3(p, 1); v.c = 1; v.d = p; v.e = 3;\n",
         "  o.c0 = float4(in.a, in.b.y, float(in.c) + in.d.x, float(in.e));\n")
    many = " ".join(f"float4 m{i};" for i in range(28))
    vout("many", many, "".join(f"  v.m{i} = float4(p, {i}, 1);\n" for i in range(28)),
         "  o.c0 = " + " + ".join(f"in.m{i}" for i in range(28)) + ";\n")
    vout("unused", "float4 extra; float3 more;", "  v.extra = float4(p, 0, 1); v.more = float3(p, 1);\n",
         fs=plain)
    vout("viewport", "uint vp [[viewport_array_index]];", "  v.vp = 0;\n")
    vout("layer-vp", "uint layer [[render_target_array_index]]; uint vp [[viewport_array_index]];",
         "  v.layer = 0; v.vp = 0;\n")
    vout("psize-clip-pts", "float ps [[point_size]]; float cd [[clip_distance]] [2];",
         "  v.ps = 6; v.cd[0] = p.x; v.cd[1] = p.y;\n", fs=plain, topo=1)
    # Depth, stencil and sample state beyond the first sweep.
    for s in (2, 4, 8):
        add(Case(f"persample-discard-{s}", fragment([(0, "BGRA8Unorm")], "  if (sid & 1) discard_fragment();\n",
                                                           ", uint sid [[sample_id]]"), one, samples=s))
    for s in (8,):
        add(Case(f"msaa-{s}", fragment([(0, "BGRA8Unorm")]), one, samples=s))
        add(Case(f"msaa-{s}-depth", fragment([(0, "BGRA8Unorm")]), one, samples=s, depth="Depth32Float"))
        add(Case(f"persample-{s}", fragment([(0, "BGRA8Unorm")], "  o.c0.x = float(sid) * 0.125;\n",
                                                   ", uint sid [[sample_id]]"), one, samples=s))
        add(Case(f"samplemask-{s}", fragment([(0, "BGRA8Unorm")], "  o.m = 0x55;\n", ret="  uint m [[sample_mask]];\n"),
                 one, samples=s))
        add(Case(f"a2c-{s}", fragment([(0, "BGRA8Unorm")]), one, samples=s, a2c=True))
    for s in (1, 2, 4):
        add(Case(f"a2o-{s}", fragment([(0, "BGRA8Unorm")]), one, samples=s, a2o=True))
    add(Case("a2c-a2o-4", fragment([(0, "BGRA8Unorm")]), one, samples=4, a2c=True, a2o=True))
    add(Case("ds-vs-color", "", one, depth="Depth32Float_Stencil8", stencil="Depth32Float_Stencil8", vertex_only=True))
    add(Case("ds-only-vs", "", [], depth="Depth32Float_Stencil8", stencil="Depth32Float_Stencil8", vertex_only=True))
    add(Case("depth-only-vs-4", "", [], depth="Depth32Float", samples=4, vertex_only=True))
    add(Case("zwrite-less", fragment([(0, "BGRA8Unorm")], "  o.d = 0.25;\n", ret="  float d [[depth(less)]];\n"),
             one, depth="Depth32Float"))
    add(Case("zwrite-4", fragment([(0, "BGRA8Unorm")], "  o.d = in.uv.x;\n", ret="  float d [[depth(any)]];\n"),
             one, samples=4, depth="Depth32Float"))
    add(Case("zswrite", fragment([(0, "BGRA8Unorm")], "  o.d = in.uv.y; o.s = 3;\n",
                                 ret="  float d [[depth(any)]];\n  uint s [[stencil]];\n"),
             one, depth="Depth32Float_Stencil8", stencil="Depth32Float_Stencil8"))
    add(Case("discard-4-depth", fragment([(0, "BGRA8Unorm")], "  if (in.uv.x > 0.5) discard_fragment();\n"), one,
             samples=4, depth="Depth32Float_Stencil8", stencil="Depth32Float_Stencil8"))
    add(Case("zwrite-discard", fragment([(0, "BGRA8Unorm")], "  if (in.uv.y > 0.5) discard_fragment();\n  o.d = in.uv.x;\n",
                                        ret="  float d [[depth(any)]];\n"), one, depth="Depth32Float"))
    # 16-bit varyings of every interpolation class beside 32-bit ones. With
    # w = 1 everywhere the expected colour is (uv.x, uv.y, 0.25, 0.5).
    vout("half-modes", "half a; half b [[flat]]; half c [[center_no_perspective]]; half3 d; "
         "float e [[center_no_perspective]]; float f [[flat]];",
         "  v.a = half(p.x); v.b = 1; v.c = half(p.y); v.d = half3(half2(p), 0.5h); v.e = p.y; v.f = 0.25;\n",
         "  o.c0 = float4(float(in.a), float(in.c), float(in.b) * in.f, float(in.d.z) + in.e - float(in.d.y));\n")
    # Every UVS group at once: 32- and 16-bit user words, point size,
    # layer/viewport and three clip planes, drawn as triangles. Pixels with
    # uv.x < 0.25 or uv.y < 0.25 are clipped; the rest are (uv.x, uv.y, 0.75, 1).
    vout("all-groups", "float ps [[point_size]]; float cd [[clip_distance]] [3]; half2 h; float f [[flat]]; "
         "uint layer [[render_target_array_index]];",
         "  v.ps = 1; v.cd[0] = p.x - 0.25; v.cd[1] = p.y - 0.25; v.cd[2] = 1; v.h = half2(p); v.f = 0.75;"
         " v.layer = 0;\n",
         fs="struct F { float4 pos [[position]]; half2 h; float f [[flat]]; };\n"
            "fragment float4 fs(F in [[stage_in]]) { return float4(float2(in.h), in.f, 1); }\n")
    # An odd half count, a 16-bit flat integer and a 16-bit linear pair.
    vout("half-odd", "half a; ushort u [[flat]]; half2 l [[center_no_perspective]]; float b;",
         "  v.a = half(p.x); v.u = 3; v.l = half2(p); v.b = p.y;\n",
         "  o.c0 = float4(float(in.a), in.b, float(in.u) * 0.25, float(in.l.x + in.l.y) - in.b);\n")
    # Colour slots: partial Metal write masks where Apple's tile lane order or
    # packing decides the stores (BGRA, sRGB, packed 16- and 32-bit words), a
    # no-op blend that stores nothing and a blend-colour read under a mask.
    for f, m in (("BGRA8Unorm", 8), ("BGRA8Unorm", 2), ("BGRA8Unorm_sRGB", 10), ("RGB10A2Unorm", 8),
                 ("RGB10A2Unorm", 1), ("B5G6R5Unorm", 2), ("A1BGR5Unorm", 8), ("RGBA16Float", 10),
                 ("RG11B10Float", 4), ("RGBA32Uint", 6)):
        add(Case(f"cmask-{f}-{m}", fragment([(0, f)]), [(0, f, m, None)]))
    add(Case("cblend-noop", fragment([(0, "RGBA8Unorm")]),
             [(0, "RGBA8Unorm", 15, ("true", "Zero", "One", "Add", "Zero", "One", "Add"))]))
    add(Case("cblend-const-mask", fragment([(0, "RGBA16Float")]), [(0, "RGBA16Float", 5, blends["const"])]))
    # Depth-only passes whose fragment writes no colour: empty, alpha-tested, stencil-exporting.
    add(Case("depth-fs-void", fragment([]), [], depth="Depth32Float"))
    add(Case("depth-fs-discard", fragment([], "  if (in.uv.x > 0.5) discard_fragment();\n"), [],
             depth="Depth32Float"))
    add(Case("depth-fs-discard-4", fragment([], "  if (in.uv.x > 0.5) discard_fragment();\n"), [],
             samples=4, depth="Depth32Float_Stencil8", stencil="Depth32Float_Stencil8"))
    add(Case("swrite-only", fragment([], "  o.s = 5;\n", ret="  uint s [[stencil]];\n"), [], stencil="Stencil8"))
    # Function constants, set by index and by name, in either stage. A bool gates
    # a buffer argument, an int bounds a loop and a float scales the colour.
    fc_fs = """constant bool kExtra [[function_constant(0)]];
constant int kCount [[function_constant(1)]];
constant float kScale [[function_constant(2)]];
fragment float4 fs(V in [[stage_in]], constant float4 &base [[buffer(0)]],
                   constant float4 &extra [[buffer(1), function_constant(kExtra)]]) {
  float4 c = base;
  for (int i = 0; i < kCount; i++) c.x += 0.125;
  if (kExtra) c += extra;
  return c * kScale; }
"""
    f32 = lambda x: list(struct.pack("<f", x))
    add(Case("fc-index", fc_fs, one, constants={"fragment": [
        (0, "Bool", [1]), (1, "Int", [2, 0, 0, 0]), (2, "Float", f32(0.5))]}))
    add(Case("fc-name", fc_fs, one, constants={"fragment": [
        ("kExtra", "Bool", [0]), ("kCount", "Int", [3, 0, 0, 0]), ("kScale", "Float", f32(1.0))]}))
    gated_vs = (FULL[0], """constant bool kShift [[function_constant(5)]];
vertex V vs(uint id [[vertex_id]], constant float2 &shift [[buffer(1), function_constant(kShift)]]) {
  float2 p = float2(float((id << 1) & 2), float(id & 2));
  V v; v.pos = float4(p * 2 - 1, 0.5, 1); if (kShift) v.pos.xy += shift; v.uv = p; return v; }
""")
    add(Case("fc-gated-vs", fragment([(0, "BGRA8Unorm")]), one, vs=gated_vs,
             constants={"vertex": [(5, "Bool", [1])]}))
    add(Case("fc-both", fc_fs, one, vs=gated_vs, constants={
        "vertex": [("kShift", "Bool", [0])],
        "fragment": [(0, "Bool", [1]), ("kCount", "Int", [1, 0, 0, 0]), (2, "Float", f32(2.0))]}))
    defined_fs = """constant float4 kTint [[function_constant(3)]];
constant bool kHasTint = is_function_constant_defined(kTint);
fragment float4 fs(V in [[stage_in]]) { return kHasTint ? kTint : float4(0.25, 0.5, 0.75, 1); }
"""
    add(Case("fc-defined-unset", defined_fs, one))
    add(Case("fc-defined-set", defined_fs, one, constants={"fragment": [
        ("kTint", "Float4", f32(1.0) + f32(0.0) + f32(0.5) + f32(1.0))]}))
    # Argument buffers (tier 2), program-scope constant tables and per-stage
    # resource limits. New cases go last so existing identifiers stay stable.
    args_fs = ("struct Args { texture2d<half> t [[id(0)]]; sampler s [[id(1)]]; constant float4 *k [[id(2)]]; };\n"
               "fragment half4 fs(V in [[stage_in]], constant Args &a [[buffer(0)]], texture2d<half> b [[texture(1)]],"
               " sampler bs [[sampler(1)]]) {\n"
               "  return a.t.sample(a.s, in.uv) * half4(a.k[0]) + b.sample(bs, in.uv); }\n")
    add(Case("argbuf-mixed", args_fs, one))
    nested_fs = ("struct Inner { texture2d<half> t [[id(0)]]; sampler s [[id(1)]]; };\n"
                 "struct Outer { constant Inner *in [[id(0)]]; array<texture2d<half>, 4> ts [[id(1)]]; uint pick [[id(5)]]; };\n"
                 "fragment half4 fs(V in [[stage_in]], constant Outer &o [[buffer(1)]]) {\n"
                 "  constexpr sampler c(filter::nearest);\n"
                 "  return o.in->t.sample(o.in->s, in.uv) + o.ts[o.pick & 3].sample(c, in.uv); }\n")
    add(Case("argbuf-nested", nested_fs, one))
    vs_args = ("struct V { float4 pos [[position]]; float2 uv; };\n",
               "struct VArgs { texture2d<float> t [[id(0)]]; };\n"
               "vertex V vs(uint id [[vertex_id]], constant VArgs &a [[buffer(2)]]) {\n"
               "  float2 p = float2(float((id << 1) & 2), float(id & 2));\n"
               "  V v; v.pos = float4(p * 2 - 1, 0.5, 1); v.uv = a.t.read(uint2(id, 0)).xy; return v; }\n")
    add(Case("argbuf-vs", fragment([(0, "RGBA16Float")], "  o.c0 = float4(in.uv, 0, 1);\n"),
             [(0, "RGBA16Float", 15, None)], vs=vs_args))
    table_vs = ("struct V { float4 pos [[position]]; float2 uv; };\n",
                "constant float2 corners[6] = { {0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1} };\n"
                "constant float4 tint[3] = { {0.2, 0.4, 0.6, 1}, {0.8, 0.2, 0.4, 1}, {0.4, 0.6, 0.8, 1} };\n"
                "vertex V vs(uint id [[vertex_id]]) {\n"
                "  float2 p = corners[id % 6];\n"
                "  V v; v.pos = float4(p * 2 - 1, 0.5, 1) * tint[id % 3].w; v.uv = p + tint[id % 3].xy; return v; }\n")
    add(Case("cdata-vs", fragment([(0, "RGBA16Float")], "  o.c0 = float4(in.uv, 0, 1);\n"),
             [(0, "RGBA16Float", 15, None)], vs=table_vs))
    many = ", ".join(f"texture2d<half> t{i} [[texture({i})]]" for i in range(31))
    smps = ", ".join(f"sampler s{i} [[sampler({i})]]" for i in range(16))
    sampled = " + ".join(f"t{i}.sample(s{i % 16}, in.uv)" for i in range(31))
    add(Case("texsmp-31-16", f"fragment half4 fs(V in [[stage_in]], {many}, {smps}) {{ return {sampled}; }}\n", one))
    return out


def compile_case(work, out, ident, case):
    text, state = case.files()
    types, vs_fn = case.vs
    sources = {"vert": HEAD + types + vs_fn}
    if not case.vertex_only:
        sources["frag"] = HEAD + types + case.fs
    for stage, src in sources.items():
        name = f"{case.name}-{stage}"
        (work / f"{name}.metal").write_text(src)
        r = subprocess.run(["x86sim", "tool", "metal", "-target", "air64-apple-ios27.0-simulator",
                            "-c", f"{name}.metal", "-o", f"{name}.air"], cwd=work, capture_output=True, text=True)
        if r.returncode == 0:
            r = subprocess.run(["x86sim", "tool", "metallib", f"{name}.air", "-o", f"{name}.metallib"],
                               cwd=work, capture_output=True, text=True)
        if r.returncode:
            return {"case": case.name, "error": (r.stderr or r.stdout)[-400:]}
        (out / f"{ident}-{stage}.metallib").write_bytes((work / f"{name}.metallib").read_bytes())
    (out / f"{ident}.txt").write_text(text)
    (out / f"{ident}.state").write_text(state)
    return {"case": case.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", nargs="*", help="case-name prefixes")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    work = args.out / "src"
    work.mkdir(mode=0o700, exist_ok=True)
    todo = [(f"{0x5000 + n:x}", c) for n, c in enumerate(cases(), 1)
            if not args.only or any(c.name.startswith(p) for p in args.only)]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = pool.map(lambda item: (item[0], compile_case(work, args.out, *item)), todo)
        index = dict(results)
    (args.out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(json.dumps({"cases": len(index), "source_errors": sum("error" in v for v in index.values())}))


if __name__ == "__main__":
    main()

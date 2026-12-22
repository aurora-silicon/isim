"""Colour formats (family "formats"): a draw into every renderable format, clear-only passes, load action Load
of texture contents uploaded with replaceRegion, and store action DontCare.

Values are exactly representable: unorm k/(2^n-1), snorm k/(2^(n-1)-1), half/float values such as 0.25,
-1.5 and 1024, integers including the extremes of each width. sRGB formats are checked with tolerance 1
(encoding precision); the alpha channel of an sRGB format is linear and on a 1/255 step."""
from cases.common import *  # noqa: F401,F403
from cases.blend_util import Scene, fs_typed, value_bytes, format_values
import formats
from formats import FORMATS, RENDERABLE

QUADS = [(0, 0, 16, 16), (16, 0, 32, 16), (0, 16, 16, 32), (16, 16, 32, 32)]


def _tol(fmt):
    return 1 if fmt.kind == "srgb" else 0


def _short(name):
    return name.lower()


def draw_case(name):
    """Four quadrants, one value each, over a load action DontCare: every pixel is written by a draw."""
    fmt = FORMATS[name]
    c = Case(f"formats_{_short(name)}", "formats", f"{name}: four exactly representable {fmt.shader_type} values "
             "drawn over the whole target (load DontCare)" + ("; tolerance 1 for sRGB encoding" if _tol(fmt) else ""),
             w=32, h=32)
    t = c.texture(name, 32, 32)
    sc = Scene(c)
    fs = c.function(fs_typed(fmt.shader_type), "fragment")
    pid = c.pipeline(sc.vs, fs, [Color(fmt)])
    vals = format_values(fmt)
    img = Image(32, 32, None)
    cmds = [wire.render_pass([Attachment(t, load=wire.DONT_CARE)], 32, 32), sc.bind(pid)]
    for q, v in zip(QUADS, vals):
        cmds += sc.draw(q, value_bytes(fmt, v))
        ref.fill_rect(img, *q, v)
    sc.commit(cmds, wire.end())
    c.check("color", t, fmt, img, tol=_tol(fmt))
    return c


CLEAR_GROUPS = {
    "unorm": ["R8Unorm", "RG8Unorm", "RGBA8Unorm", "BGRA8Unorm", "R16Unorm", "RG16Unorm", "RGBA16Unorm"],
    "snorm": ["R8Snorm", "RG8Snorm", "RGBA8Snorm", "R16Snorm", "RG16Snorm", "RGBA16Snorm"],
    "srgb": ["R8Unorm_sRGB", "RG8Unorm_sRGB", "RGBA8Unorm_sRGB", "BGRA8Unorm_sRGB"],
    "float": ["R16Float", "RG16Float", "RGBA16Float", "R32Float", "RG32Float", "RGBA32Float"],
    "uint": ["R8Uint", "RG8Uint", "RGBA8Uint", "R16Uint", "RG16Uint", "RGBA16Uint", "R32Uint", "RG32Uint",
             "RGBA32Uint", "RGB10A2Uint"],
    "sint": ["R8Sint", "RG8Sint", "RGBA8Sint", "R16Sint", "RG16Sint", "RGBA16Sint", "R32Sint", "RG32Sint",
             "RGBA32Sint"],
    "packed": ["B5G6R5Unorm", "A1BGR5Unorm", "ABGR4Unorm", "BGR5A1Unorm", "RGB10A2Unorm", "BGR10A2Unorm",
               "RG11B10Float", "RGB9E5Float"],
}
_grouped = [f for g in CLEAR_GROUPS.values() for f in g]
if sorted(_grouped) != sorted(RENDERABLE) or len(set(_grouped)) != len(_grouped):
    raise ValueError("formats: clear groups do not cover formats.RENDERABLE exactly once")


def clear_case(group, which):
    """One render pass per format with load action Clear and no draw; two clear values per format."""
    names = CLEAR_GROUPS[group]
    c = Case(f"formats_clear_{group}", "formats", f"load action Clear, no draw, one pass per format: "
             f"{', '.join(names)}" + ("; tolerance 1 for sRGB encoding" if group == "srgb" else ""), w=16, h=16)
    cmds, checks = [], []
    for name in names:
        fmt = FORMATS[name]
        for k in which:
            v = format_values(fmt)[k]
            t = c.texture(name, 16, 16)
            cmds += [wire.render_pass([Attachment(t, clear=v)], 16, 16), wire.end()]
            checks.append((f"{_short(name)}_{k}", t, fmt, v))
    c.commit(cmds)
    for label, t, fmt, v in checks:
        c.check(label, t, fmt, Image(16, 16, v), tol=_tol(fmt))
    return c


LOAD_FORMATS = ["BGRA8Unorm", "RGBA8Unorm", "RGBA16Float", "RGBA32Float", "R32Uint", "RG16Sint", "RG8Snorm",
                "RGB10A2Unorm", "B5G6R5Unorm", "RG11B10Float", "RGBA8Unorm_sRGB"]


def load_case(name):
    """Contents uploaded with replaceRegion (shared storage), then a pass with load action Load draws a
    rectangle in the middle: the rest of the texture keeps the uploaded pixels."""
    fmt = FORMATS[name]
    c = Case(f"formats_load_{_short(name)}", "formats", f"{name}: load action Load keeps uploaded contents around "
             "a drawn rectangle" + ("; tolerance 1 for sRGB encoding" if _tol(fmt) else ""), w=32, h=32)
    t = c.texture(name, 32, 32, storage=wire.SHARED)
    vals = format_values(fmt)
    img = Image(32, 32, None)
    for y in range(32):
        for x in range(32):
            img[x, y] = vals[(x + 2 * y) % 4]
    c.upload(t, b"".join(formats.store(fmt, p) for p in img.px), 32, 32)
    sc = Scene(c)
    fs = c.function(fs_typed(fmt.shader_type), "fragment")
    pid = c.pipeline(sc.vs, fs, [Color(fmt)])
    drawn = vals[1]
    sc.commit(wire.render_pass([Attachment(t, load=wire.LOAD)], 32, 32), sc.bind(pid),
              sc.draw((8, 6, 24, 20), value_bytes(fmt, drawn)), wire.end())
    ref.fill_rect(img, 8, 6, 24, 20, drawn)
    c.check("color", t, fmt, img, tol=_tol(fmt))
    return c


def store_dontcare():
    """Pass 2 stores with DontCare (its contents are not checked); pass 3 clears and draws the same texture,
    which fully defines it again."""
    name = "BGRA8Unorm"
    fmt = FORMATS[name]
    c = Case("formats_store_dontcare", "formats", "store action DontCare on one pass; the next pass clears and "
             "draws the texture again (only that result is checked)", w=32, h=32)
    t = c.texture(name, 32, 32)
    sc = Scene(c)
    fs = c.function(fs_typed(fmt.shader_type), "fragment")
    pid = c.pipeline(sc.vs, fs, [Color(fmt)])
    sc.commit(wire.render_pass([Attachment(t, clear=PALETTE[0])], 32, 32), sc.bind(pid),
              sc.draw((0, 0, 16, 32), value_bytes(fmt, PALETTE[1])), wire.end(),
              wire.render_pass([Attachment(t, load=wire.LOAD, store=wire.STORE_DONT_CARE)], 32, 32), sc.bind(pid),
              sc.draw((8, 8, 24, 24), value_bytes(fmt, PALETTE[2])), wire.end(),
              wire.render_pass([Attachment(t, clear=PALETTE[6])], 32, 32), sc.bind(pid),
              sc.draw((4, 20, 28, 30), value_bytes(fmt, PALETTE[7])), wire.end())
    img = Image(32, 32, PALETTE[6])
    ref.fill_rect(img, 4, 20, 28, 30, PALETTE[7])
    c.check("color", t, fmt, img)
    return c



# A float colour written to a half-float target. Apple's compiler narrows it with f32add(x, -0.0) into a half
# register and sets that instruction's field 15; an explicit half4() in the shader compiles to the same narrowing
# with field 15 clear (AGX3b and AGX3c alike, with and without fast math). On the GPU the first rounds toward zero
# (0.6 -> 0x38cc, rk-2 on g17s); the plain path's narrowing leaves field 15 clear and rounds to nearest even (0x38cd).
# Native is the reference. These two cases pin each conversion with values that round differently either way.
F16_IN = (0.6, 0.7, -0.6, -0.7)
F16_RTZ = (0.599609375, 0.69970703125, -0.599609375, -0.69970703125)      # 0x38cc 0x3999 0xb8cc 0xb999
F16_RNE = (0.60009765625, 0.7001953125, -0.60009765625, -0.7001953125)   # 0x38cd 0x399a 0xb8cd 0xb99a
FS_HALF_OUT = """
fragment half4 @FN@(constant float4 &c [[buffer(0)]]) { return half4(c); }
"""


def f16_output(name, about, fs, want, color="RGBA16Float", src=F16_IN, clear=CLEAR):
    c = Case(name, "formats", about, w=16, h=16)
    t = c.texture("RGBA16Float", 16, 16)
    q = Quads(c, colors=(color,), fs=fs)
    quad = q.rect(0, 0, 16, 16, src)
    c.commit([target_pass(t, 16, 16, clear=clear)] + q.bind() + q.draw(quad), wire.end())
    c.check("color", t, "RGBA16Float", Image(16, 16, want))
    return c


def f16_float_output_rtz():
    return f16_output("formats_rgba16float_float_output_rtz", "RGBA16Float target, the fragment returns float4 "
                      "(0.6, 0.7, -0.6, -0.7): the colour output rounds toward zero (0x38cc 0x3999 0xb8cc 0xb999)",
                      C.FS_CONST, F16_RTZ)


def f16_half_output_rne():
    return f16_output("formats_rgba16float_half_output_rne", "RGBA16Float target, the fragment returns "
                      "half4(float4(0.6, 0.7, -0.6, -0.7)): the shader conversion rounds to nearest even "
                      "(0x38cd 0x399a 0xb8cd 0xb99a)", FS_HALF_OUT, F16_RNE)


# The same narrowing after fixed-function blending: a float output blended into a half-float target. The blend
# runs in f32 (each sum below is the f32 result of the f32 source and the exactly stored clear) and the result is
# narrowed toward zero like an unblended float output; the values round differently under RTZ and RNE. Native is
# the reference: if it stores other bits, they say how Apple blends.
F16_BLEND_ADD_CLEAR = (0.25, 0.25, -0.25, 0.25)
F16_BLEND_ADD_IN = (0.35, 0.45, -0.35, 0.45)            # f32 sums 0.6000000238 0.6999999881 -0.6000000238 0.6999999881
F16_BLEND_ADD_RTZ = (0.599609375, 0.69970703125, -0.599609375, 0.69970703125)      # 0x38cc 0x3999 0xb8cc 0x3999
F16_BLEND_OVER_CLEAR = (0.5, 0.5, -0.5, 0.5)
F16_BLEND_OVER_IN = (0.7, 0.9, -0.7, 0.5)               # x 0.5 is exact: 0.6000000238 0.6999999881 -0.6000000238 0.75
F16_BLEND_OVER_RTZ = (0.599609375, 0.69970703125, -0.599609375, 0.75)              # 0x38cc 0x3999 0xb8cc 0x3a00


def f16_float_blend_add_rtz():
    return f16_output("formats_rgba16float_float_blend_add_rtz", "RGBA16Float target cleared to (0.25, 0.25, -0.25, "
                      "0.25), the fragment returns float4 (0.35, 0.45, -0.35, 0.45) with blend One + One: the f32 sums "
                      "round toward zero (0x38cc 0x3999 0xb8cc 0x3999)", C.FS_CONST, F16_BLEND_ADD_RTZ,
                      color=Color("RGBA16Float", blend=True, src="One", dst="One", op="Add"),
                      src=F16_BLEND_ADD_IN, clear=F16_BLEND_ADD_CLEAR)


def f16_float_blend_over_rtz():
    return f16_output("formats_rgba16float_float_blend_over_rtz", "RGBA16Float target cleared to (0.5, 0.5, -0.5, "
                      "0.5), the fragment returns float4 (0.7, 0.9, -0.7, 0.5) with blend SourceAlpha / "
                      "OneMinusSourceAlpha (alpha One / OneMinusSourceAlpha): the f32 results round toward zero "
                      "(0x38cc 0x3999 0xb8cc 0x3a00)", C.FS_CONST, F16_BLEND_OVER_RTZ,
                      color=Color("RGBA16Float", blend=True, src="SourceAlpha", dst="OneMinusSourceAlpha", op="Add",
                                  src_a="One", dst_a="OneMinusSourceAlpha", op_a="Add"),
                      src=F16_BLEND_OVER_IN, clear=F16_BLEND_OVER_CLEAR)


CASES = ([(lambda n=n: draw_case(n)) for n in RENDERABLE]
         + [(lambda g=g: clear_case(g, (1, 3))) for g in CLEAR_GROUPS]
         + [(lambda n=n: load_case(n)) for n in LOAD_FORMATS]
         + [store_dontcare, f16_float_output_rtz, f16_half_output_rne, f16_float_blend_add_rtz,
            f16_float_blend_over_rtz])

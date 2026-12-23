"""A texture that is rendered, then written by a kernel or by a fragment function, then rendered again and sampled.

The first pass clears it and draws four rectangles. The shader writes its own value to each texel of a rectangle that ends inside tiles and
blocks; what lies outside has to stay. The third step loads the texture as an attachment and draws over a part of it, and the last one samples
it at mirrored positions into another texture. A driver that keeps rendered textures compressed must have the shader's texels in the same form
as the rendered ones, for the load and for the sampler. metal2vulkan keeps a texture that shaders may write in one layout all the time, so
this says nothing about a driver that loses track of such a texture when its layout changes."""
from cases.common import *  # noqa: F401,F403
import case as C
import wire

W, H = 160, 96
WRITTEN, AFTER = (22, 10, 131, 77), (90, 40, 150, 90)
STEPS = {"RGBA8Unorm": 255, "RGBA16Float": 128}      # what a value's components are divided by: exact in the format
VALUE = "float4(float(p.x), float(p.y), float((p.x ^ p.y) & 127u), %d.0) / %d.0"
KS = """
kernel void @FN@(texture2d<float, access::write> t [[texture(0)]], constant uint2 &at [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
    uint2 p = id + at; t.write(%s, p); }
"""
FS_WRITE = """
fragment float4 @FN@(float4 pos [[position]], texture2d<float, access::write> t [[texture(0)]]) {
    uint2 p = uint2(pos.xy); t.write(%s, p); return float4(0, 1, 0, 1); }
"""
FS_MIRRORED = f"""
fragment float4 @FN@(float4 at [[position]], texture2d<float> t [[texture(0)]]) {{
    constexpr sampler s(coord::pixel, filter::nearest); return t.sample(s, float2({W}.0 - at.x, {H}.0 - at.y)).bgra; }}
"""


def scene(how, fmt):
    step = STEPS[fmt]
    c = Case(f"shader_written_{how}_{fmt.lower()}", "shader_written", f"a rendered {fmt} texture that a {how} function writes, then rendered and sampled", w=W, h=H)
    t = c.texture(fmt, usage=wire.READ | wire.WRITE | wire.RENDER_TARGET)
    out, beside = c.texture(fmt), c.texture("RGBA8Unorm")
    vs = c.function(C.VS_POS, "vertex")
    quads = Quads(c, colors=(fmt,), vs=C.VS_POS)
    P, parts = PALETTE, [((0, 0, 70, 50), 0), ((70, 0, W, 50), 1), ((0, 50, 70, H), 2), ((70, 50, W, H), 3)]
    drawn = [quads.rect(*r, P[i]) for r, i in parts]
    over, whole, area = quads.rect(*AFTER, P[4]), quads.rect(0, 0, W, H, P[10]), quads.rect(*WRITTEN, P[10])
    mirrored = c.pipeline(vs, c.function(FS_MIRRORED, "fragment"), [fmt])
    value, (x0, y0, x1, y1) = VALUE % (step, step), WRITTEN
    if how == "kernel":
        kernel = c.compute_pipeline(c.function(KS % value, "kernel"))
        write = [wire.cs_begin(), wire.cs_pipeline(kernel), wire.cs_texture(0, t), wire.cs_bytes(0, u32(x0, y0)),
                 wire.dispatch_threads((x1 - x0, y1 - y0, 1), (8, 8, 1)), wire.cs_end()]
    else:
        writer = c.pipeline(vs, c.function(FS_WRITE % value, "fragment"), ["RGBA8Unorm"])
        write = [target_pass(beside, W, H), quads.bind(), wire.pipeline(writer), wire.texture(FRAGMENT, 0, t), wire.draw(TRIANGLE, area[0], area[1]), wire.end()]
    c.commit([target_pass(t, W, H, clear=P[5]), quads.bind(), [quads.draw(d) for d in drawn], wire.end(), write,
              target_pass(t, W, H, load=wire.LOAD), quads.bind(), quads.draw(over), wire.end(),
              target_pass(out, W, H), quads.bind(), wire.pipeline(mirrored), wire.texture(FRAGMENT, 0, t), wire.draw(TRIANGLE, whole[0], whole[1]), wire.end()])
    image = Image(W, H, P[5])
    for r, i in parts:
        ref.fill_rect(image, *r, P[i])
    for y in range(y0, y1):
        for x in range(x0, x1):
            image[x, y] = (x / step, y / step, ((x ^ y) & 127) / step, 1.0)
    ref.fill_rect(image, *AFTER, P[4])
    mirror = Image(W, H, None)
    for y in range(H):
        for x in range(W):
            r, g, b, a = image[W - 1 - x, H - 1 - y]
            mirror[x, y] = b, g, r, a
    c.check("written", t, fmt, image)
    c.check("sampled", out, fmt, mirror)
    return c


CASES = [lambda how=how, fmt=fmt: scene(how, fmt) for how in ("kernel", "fragment") for fmt in STEPS]

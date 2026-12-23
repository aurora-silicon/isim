"""Textures over a buffer (MTLBuffer.newTextureWithDescriptor) whose bytes a draw's function stores to, in one command buffer.

The rows are longer than any GPU's own for so small a texture, so the runtime keeps the texels in an image of its own and copies them
in and back. A native function's stores name no buffer: after them the image takes the buffer's bytes in again, unless the draw wrote the
image itself. The functions' uses before the store are what makes that needed: an image nothing used yet takes the bytes in anyway."""
from cases.common import *  # noqa: F401,F403
import wire
from wire import u32

FMT = "RGBA8Unorm"
W, ROW = 16, 1024                      # texels, bytes from one row to the next
WORDS = wire.spec(wire.UNSIGNED, 4, 4, 16)
GREEN, BLUE = (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)
PAD = 0x5A5A5A5A                       # the bytes between the rows, which nothing may change
VS_FULL = "\nvertex float4 @FN@(uint vid [[vertex_id]]) { return float4(vid == 1 ? 3 : -1, vid == 2 ? 3 : -1, 0, 1); }\n"
MARK = "\nstatic uint mark(uint2 p, uint k) { return p.x * 8u | p.y * 8u << 8 | k << 16 | 255u << 24; }\n"
FS_READ = "\nfragment float4 @FN@(float4 pos [[position]], texture2d<float> t [[texture(0)]]) { return t.read(uint2(pos.xy)); }\n"
FS_STORE = MARK + """
fragment float4 @FN@(float4 pos [[position]], device uint *words [[buffer(0)]]) {
    uint2 p = uint2(pos.xy); words[256 * p.y + p.x] = mark(p, 9); return float4(0, 1, 0, 1); }
"""
# The first triangle covers the target; each vertex stores one texel.
VS_STORE = MARK + """
vertex float4 @FN@(uint vid [[vertex_id]], device uint *words [[buffer(0)]]) {
    uint2 p = uint2(vid % 16, vid / 16); if (vid < 256) words[256 * p.y + p.x] = mark(p, 9);
    return vid < 3 ? float4(vid == 1 ? 3 : -1, vid == 2 ? 3 : -1, 0, 1) : float4(2, 2, 0, 1); }
"""
FS_GREEN = "\nfragment float4 @FN@() { return float4(0, 1, 0, 1); }\n"
FS_WRITE = MARK + """
fragment float4 @FN@(float4 pos [[position]], texture2d<float, access::write> t [[texture(0)]], device uint *other [[buffer(0)]]) {
    uint2 p = uint2(pos.xy); t.write(unpack_unorm4x8_to_float(mark(p, 9)), p); other[16 * p.y + p.x] = mark(p, 5);
    return float4(0, 1, 0, 1); }
"""
FS_OTHER = MARK + """
fragment float4 @FN@(float4 pos [[position]], constant float4 &col [[buffer(1)]], device uint *other [[buffer(0)]]) {
    uint2 p = uint2(pos.xy); other[16 * p.y + p.x] = mark(p, 5); return col; }
"""


def texel(x, y, k):
    return x * 8 | y * 8 << 8 | k << 16 | 255 << 24


def rows(at):
    """The buffer's words: texel (x, y) is ``at(x, y)``."""
    return [at(x, y) if x < W else PAD for y in range(W) for x in range(ROW // 4)]


def picture(at):
    img = Image(W, W, None)
    ref.fill_rect(img, 0, 0, W, W, lambda x, y: tuple((at(x, y) >> s & 255) / 255 for s in (0, 8, 16, 24)))
    return img


def start(name, about, usage):
    c = Case(f"over_buffer_{name}", "modern", "a texture over a buffer, " + about, w=W, h=W)
    buf = c.buffer(u32(*rows(lambda x, y: texel(y, x, 3))))
    tex = c.texture_over(buf, FMT, W, W, ROW, usage=usage)
    read = c.pipeline(c.function(VS_FULL, "vertex"), c.function(FS_READ, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)

    def sample(of=tex):
        """(target, pass) that draws the texture's texels."""
        t = c.texture(FMT)
        return t, [target_pass(t, W, W), wire.pipeline(read), wire.texture(FRAGMENT, 0, of), wire.draw(TRIANGLE, 0, 3), wire.end()]
    return c, buf, tex, sample


def finish(c, buf, before, after, at):
    if before:
        c.check("before", before, FMT, picture(lambda x, y: texel(y, x, 3)))
    c.check("after", after, FMT, picture(at))
    c.check_buffer("bytes", buf, 0, u32(*rows(at)), WORDS)
    return c


def stored(name, stage):
    def make():
        c, buf, tex, sample = start(name, f"sampled before and after a {stage} function stores its texels in the buffer", wire.READ)
        vs, fs = (VS_STORE, FS_GREEN) if stage == "vertex" else (VS_FULL, FS_STORE)
        pid = c.pipeline(c.function(vs, "vertex"), c.function(fs, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
        t, (before, first), (after, second) = c.texture(FMT), sample(), sample()
        c.commit(first, target_pass(t, W, W), wire.pipeline(pid), wire.buffer(VERTEX if stage == "vertex" else FRAGMENT, 0, buf),
                 wire.draw(TRIANGLE, 0, 258 if stage == "vertex" else 3), wire.end(), second)
        return finish(c, buf, before, after, lambda x, y: texel(x, y, 9))
    return make


def written(name, about, usage, apart):
    """The function writes the texture, or with ``apart`` another over the same bytes, and stores to a buffer of its own."""
    def make():
        c, buf, tex, sample = start(name, about, wire.READ if apart else usage)
        pid = c.pipeline(c.function(VS_FULL, "vertex"), c.function(FS_WRITE, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
        to = c.texture_over(buf, FMT, W, W, ROW, usage=usage) if apart else tex
        t, other, (before, first), (after, second) = c.texture(FMT), c.buffer(bytes(4 * W * W)), sample(), sample()
        c.commit(first, target_pass(t, W, W), wire.pipeline(pid), wire.texture(FRAGMENT, 0, to), wire.buffer(FRAGMENT, 0, other),
                 wire.draw(TRIANGLE, 0, 3), wire.end(), second)
        c.check_buffer("other", other, 0, u32(*(texel(x, y, 5) for y in range(W) for x in range(W))), WORDS)
        return finish(c, buf, before, after, lambda x, y: texel(x, y, 9))
    return make


def target():
    """The storing draws are the pass's first and last, so the pass's own image is ahead of its buffer at the second."""
    c, buf, tex, sample = start("target", "rendered into by draws whose fragment function stores to another buffer, then sampled",
                                wire.READ | wire.RENDER_TARGET)
    pid = c.pipeline(c.function(VS_FULL, "vertex"), c.function(FS_OTHER, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    other, (after, second) = c.buffer(bytes(4 * W * W)), sample()

    def draw(col):
        return [wire.set_bytes(FRAGMENT, 1, wire.f32(*col)), wire.draw(TRIANGLE, 0, 3)]
    c.commit(target_pass(tex, W, W, load=wire.LOAD), wire.pipeline(pid), wire.buffer(FRAGMENT, 0, other), wire.scissor(0, 0, 8, W),
             draw(GREEN), wire.scissor(4, 0, 8, W), draw(BLUE), wire.end(), second)
    c.check_buffer("other", other, 0, u32(*(texel(x, y, 5) if x < 12 else 0 for y in range(W) for x in range(W))), WORDS)
    return finish(c, buf, None, after, lambda x, y: 0xFF00FF00 if x < 4 else 0xFFFF0000 if x < 12 else texel(y, x, 3))


CASES = [stored("store", "fragment"), stored("store_vertex", "vertex"),
         written("write", "sampled before and after a fragment function writes it and stores to another buffer", wire.READ | wire.WRITE, False),
         written("write_other", "sampled before and after a fragment function writes another over the same bytes, made to be written alone",
                 wire.WRITE, True), target]

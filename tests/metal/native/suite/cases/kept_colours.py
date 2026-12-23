"""Many blended layers over one of two multisampled colours, where the pipeline leaves the other one as it is.

A draw may blend a colour only once every layer below it is there, sample by sample. The fragment function waits for the colours that it
keeps and releases them; for a colour that it leaves alone, the driver has to see to that. If a sample is given back too early, the next
layer reads what isn't stored yet, and the sum comes out short.

mesa#4035 was such a fault, in programs that Mesa compiles itself: on an A18 Pro most pictures lost layers with 2 samples. These cases
can't show it. A native pipeline has Apple's finished program, blending included, and the driver runs it unchanged. With the driver before
that repair the A18 Pro got every picture right too. So they guard the order of imported programs, and no older driver is known to fail.

Each picture is 128 layers in one pass, and every layer covers all of it. The layers are grids of triangles, 1x1 to 90x90 cells, and the
fragment function takes a different time from place to place, so that the fragments of neighbouring layers overlap in time. Red counts the
layers and green adds the layer's number modulo 4, which half floats hold exactly. A kernel compares every texel of the resolved colours,
so a picture of this size needs no copy in the case.

The same pipeline draws 24 pictures, because the driver uses one program for the first of them and another one later. The cases "alone"
have only the blended colour: if they are right and the others are wrong, the colour that is left alone is what matters."""
from cases.common import *  # noqa: F401,F403
import wire

FMT, SIDE = "RG16Float", 1024
LAYERS, STEP, PICTURES = 128, 8, 24
CELLS = (1, 40, 7, 90)
KEPT = (3.0, 5.0)

VS_GRID = """
struct V { float4 pos [[position]]; uint layer [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], constant uint &cells [[buffer(0)]]) {
    const uint2 corners[6] = {uint2(0, 0), uint2(1, 0), uint2(0, 1), uint2(0, 1), uint2(1, 0), uint2(1, 1)};
    uint cell = vid / 6;
    uint2 at = uint2(cell % cells, cell / cells) + corners[vid % 6];
    return {float4(float2(at) / float(cells) * 2.0f - 1.0f, 0.5f, 1.0f), iid}; }
"""
# `never` is a value that x does not take, but the compiler can't know that, so the loop stays.
FS_LAYER = """
struct V { float4 pos [[position]]; uint layer [[flat]]; };
struct U { uint work; float never; };
fragment float4 @FN@(V in [[stage_in]], constant U &u [[buffer(0)]]) {
    uint2 at = uint2(in.pos.xy) >> 3;
    uint n = ((at.x * 7 + at.y * 13 + in.layer * 11) & 15) * u.work;
    float x = in.pos.x;
    for (uint i = 0; i < n; i++) x = fract(x * 1.37f + 0.11f);
    return float4(x == u.never ? 0.0f : 1.0f, float(in.layer % 4), 0.0f, 1.0f); }
"""
# For each picture: the wrong texels of either colour, the fewest and the most layers in one.
KS_COUNT = """
struct U { float4 sum, kept; uint first; };
kernel void @FN@(texture2d<float> sum [[texture(0)]], texture2d<float> kept [[texture(1)]], device atomic_uint *out [[buffer(0)]],
                 constant U &u [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    float2 a = sum.read(p).xy;
    uint layers = uint(round(clamp(a.x, 0.0f, 65535.0f)));
    if (any(a != u.sum.xy)) atomic_fetch_add_explicit(&out[u.first], 1u, memory_order_relaxed);
    if (any(kept.read(p).xy != u.kept.xy)) atomic_fetch_add_explicit(&out[u.first + 1], 1u, memory_order_relaxed);
    atomic_fetch_min_explicit(&out[u.first + 2], layers, memory_order_relaxed);
    atomic_fetch_max_explicit(&out[u.first + 3], layers, memory_order_relaxed); }
"""


def scene(n, alone):
    c = Case("kept_colours_" + "alone_" * alone + f"{n}x", "kept_colours", f"{LAYERS} blended layers over a colour of {n} samples"
             + (", nothing beside it" if alone else " beside one that the draws leave as it is") + f", {PICTURES} times", w=SIDE, h=SIDE)
    targets = 1 if alone else 2
    ms, out = ([c.texture(FMT, samples=s) for _ in range(targets)] for s in (n, 1))
    pid = c.pipeline(c.function(VS_GRID, "vertex"), c.function(FS_LAYER, "fragment"),
                     [Color(FMT, blend=True, src="One", dst="One"), Color(FMT, mask=0)][:targets], samples=n, topo=wire.TOPO_TRIANGLE)
    count = c.compute_pipeline(c.function(KS_COUNT, "kernel"))
    seen = c.buffer(u32(0, 0, 0xffffffff, 0) * PICTURES)
    want = (float(LAYERS), float(sum(layer % 4 for layer in range(LAYERS))))
    clears = ((0.0, 0.0, 0.0, 0.0), (*KEPT, 0.0, 0.0))
    for k in range(PICTURES):
        draws = []
        for first in range(0, LAYERS, STEP):
            cells = CELLS[(first // STEP + k) % 4]
            draws += [wire.set_bytes(VERTEX, 0, u32(cells)), wire.draw(TRIANGLE, 0, 6 * cells * cells, STEP, first)]
        colours = [Attachment(ms[i], clear=clears[i], resolve=out[i], store=wire.RESOLVE) for i in range(targets)]
        c.commit(wire.render_pass(colours, SIDE, SIDE, samples=n), wire.pipeline(pid), wire.set_bytes(FRAGMENT, 0, u32(1 + k % 3) + f32(-1.0)),
                 draws, wire.end(), wire.cs_begin(), wire.cs_pipeline(count), wire.cs_texture(0, out[0]), wire.cs_texture(1, out[-1]),
                 wire.cs_buffer(0, seen), wire.cs_bytes(1, f32(*want, 0, 0, *(want if alone else KEPT), 0, 0) + u32(4 * k, 0, 0, 0)),
                 wire.dispatch_threads((SIDE, SIDE, 1), (8, 8, 1)), wire.cs_end())
    c.check_buffer("pictures", seen, 0, u32(0, 0, LAYERS, LAYERS) * PICTURES, wire.spec(wire.UNSIGNED, 4, 4, 4))
    return c


def make(n, alone):
    def build():
        return scene(n, alone)
    build.__name__ = "alone_" * alone + f"{n}x"
    return build


CASES = [make(n, alone) for alone in (False, True) for n in (2, 4)]

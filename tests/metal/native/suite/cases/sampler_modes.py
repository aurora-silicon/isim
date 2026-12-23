"""A runtime sampler's lodBias and reductionMode. Metal has both from the Apple10 family on, and there each check holds as
it is written. An older GPU's sampler may have no field for them (a G16's has a bias but no reduction, a G15's neither),
and Metal then makes the sampler and ignores the property (docs/METAL.md, "Sampler LOD bias and reduction"): on such a
GPU a check expects the picture of a sampler that sets none."""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.common import Case, Image, target_pass
import wire

FMT, SIDE = "RGBA8Unorm", 16
VS = """
struct V { float4 p [[position]]; float2 uv; };
vertex V @FN@(uint v [[vertex_id]]) { V o; o.uv = float2(v & 1, v >> 1); o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0.5, 1); return o; }
"""
FS = """
struct V { float4 p [[position]]; float2 uv; };
fragment float4 @FN@(V i [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) { return t.sample(s, WHERE); }
"""


def draw(c, label, where, texture, sampler, want, prop, ignored):
    target = c.texture(FMT, SIDE, SIDE)
    p = c.pipeline(c.function(VS, "vertex"), c.function(FS.replace("WHERE", where), "fragment"), [FMT])
    c.commit(target_pass(target, SIDE, SIDE), wire.pipeline(p), wire.texture(wire.FRAGMENT, 0, texture),
             wire.sampler(wire.FRAGMENT, 0, sampler), wire.draw(wire.TRIANGLE_STRIP, 0, 4), wire.end())
    picture = lambda v: Image(SIDE, SIDE, tuple(x / 255 for x in v))
    c.check(label, target, FMT, picture(want), tol=1, without=(prop, picture(ignored)))


def bias():
    c = Case("sampler_lod_bias", "sampler_modes", "one texel a pixel of a texture whose levels each have a colour, through samplers of "
             "lodBias 0, 1, 2 and, from level 3, -2", SIDE, SIDE)
    t = c.texture(FMT, SIDE, SIDE, mips=5, usage=wire.READ)
    levels = [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255), (255, 255, 0, 255), (255, 255, 255, 255)]
    for k, v in enumerate(levels):
        c.upload(t, bytes(v) * (SIDE >> k) ** 2, SIDE >> k, SIDE >> k, level=k)
    modes = dict(min_f=wire.LINEAR, mag_f=wire.LINEAR, mip=wire.MIP_LINEAR)
    for label, where, by, level, own in (("none", "i.uv", 0.0, 0, 0), ("one", "i.uv", 1.0, 1, 0), ("two", "i.uv", 2.0, 2, 0),
                                         ("less", "i.uv, bias(3)", -2.0, 1, 3)):
        draw(c, label, where, t, c.sampler(lod_bias=by, **modes), levels[level], wire.LOD_BIAS, levels[own])
    return c


def reduction():
    c = Case("sampler_reduction", "sampler_modes", "the point between four texels through linear samplers that average, take the "
             "least and take the greatest of each channel", SIDE, SIDE)
    t = c.texture(FMT, 2, 2, usage=wire.READ)
    a, b = (40, 200, 0, 255), (200, 40, 0, 255)
    c.upload(t, bytes(a + b + a + b), 2, 2)
    modes = dict(min_f=wire.LINEAR, mag_f=wire.LINEAR, mip=wire.MIP_LINEAR)
    average = (120, 120, 0, 255)
    for label, mode, want in (("average", 0, average), ("minimum", 1, (40, 40, 0, 255)), ("maximum", 2, (200, 200, 0, 255))):
        draw(c, label, "float2(0.5), level(0)", t, c.sampler(reduction=mode, **modes), want, wire.REDUCTION, average)
    return c


CASES = [bias, reduction]

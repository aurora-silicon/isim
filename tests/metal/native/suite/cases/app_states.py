"""The render states that the home screen and Maps draw with and no other case has, in the passes they are used in:
two colours over a Stencil8 attachment with write masks and stencil masks (the system's backdrops and glass), a
BGRA8Unorm_sRGB pass with a Depth32Float_Stencil8 attachment (Maps' map, 1 and 4 samples), an R16Float shadow map,
a reversed Depth16Unorm pass of 4 samples, and stencil states in passes without a stencil attachment. The draws are
rectangles, and what each leaves in every attachment is computed pixel by pixel from the state (`Layers`).

app_empty_*: a draw without a fragment function right after one whose fragments take long. It may change no colour,
whichever of the two the long draw writes, and still has its depth, stencil and visibility count.

app_part_cleared_*: a pass smaller than its attachments that clears one colour and loads the other. A driver may have
to draw that clear, and the blends right after it have to see it.

app_no_color_*: a deferred renderer's marks, draws into the depth and stencil of a pass with three to eight colours that
write none of them, without a fragment function and with write masks of 0. Every colour keeps its value."""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.blend_util import blend, check_split, exact, fs_mrt, quantize, value_bytes
import case as C
from formats import DEPTH, FORMATS
from wire import VIS_COUNTING, VIS_OFF

WHOLE = (0, 0, 64, 64)
ALL_BITS = 0xffffffff   # how the system spells an unset stencil mask
OVER = dict(blend=True, src="One", dst="OneMinusSourceAlpha")
MIX = dict(blend=True, src="SourceAlpha", dst="OneMinusSourceAlpha", src_a="One")


STALE = (1.0, 1.0, 1.0, 1.0)
TURNS = 3000            # of a slow draw's loop: tens of microseconds a pixel, where the next draw needs a few


def fs_slow(colors):
    """fs_mrt whose values come after a loop that the compiler cannot leave out. It starts from the pixel's position: a
    loop over uniforms alone runs once for the draw instead of in its fragments."""
    text = fs_mrt(colors)
    head, body = text.split("O o; ")
    head = head.replace(" };\nstruct O", " uint turns; float never; };\nstruct O", 1)
    head = head.replace("[[buffer(0)]])", "[[buffer(0)]], float4 at [[position]])", 1)
    loop = ("float x = at.x + at.y * 0.37; for (uint i = 0; i < u.turns; i++) x = fract(sin(x + 0.5) * 43.25); "
            "float late = x == u.never ? 1.0 : 0.0; ")
    values, _, rest = body.partition(" return")
    return head + "O o; " + loop + values.replace(";", " + late;") + " return" + rest


def stored(fmt, v):
    """What an attachment of `fmt` keeps of the shader value v, as blending reads it back."""
    f = FORMATS[fmt]
    if f.fields is not None:
        bits = {ch: width for ch, _, width in f.fields}
        v = tuple(round(min(max(x, 0.0), 1.0) * ((1 << bits[ch]) - 1)) / ((1 << bits[ch]) - 1) for ch, x in zip("rgba", v))
    else:
        v = quantize(f, v)
    has = bits if f.fields is not None else f.order[:f.chans]
    return tuple(x if ch in has else float(ch == "a") for ch, x in zip("rgba", v))


class Layers:
    """One render pass of rectangles over `colors` (formats) and a depth, stencil or combined attachment `ds`, and the
    values it leaves. Every attachment is cleared, or, with `loaded`, cleared by an earlier pass and loaded. `loaded` can
    also name the colours to load; the earlier pass then leaves STALE in the others. With 4 samples the colours are
    resolved and the depth and stencil dropped; every sample of a pixel holds the same. The attachments are `room` pixels
    wider and higher than the pass."""

    def __init__(self, c, colors, ds=None, samples=1, clears=None, loaded=False, room=0):
        self.c, self.colors, self.samples, self.room = c, colors, samples, room
        self.loaded = range(len(colors)) if loaded is True else loaded or ()
        self.depth = DEPTH[ds] if ds and ds != "Stencil8" else 0
        self.stencil = DEPTH[ds] if ds and "Stencil8" in ds else 0
        self.clears = clears or [CLEAR] * len(colors)
        self.ds = ds
        self.attach()
        self.far = 1.0
        self.held = [Image(c.w, c.h, stored(f, v)) for f, v in zip(colors, self.clears)]
        self.exact = [Image(c.w, c.h, True) for _ in colors]
        self.z, self.s = Image(c.w, c.h, 1.0), Image(c.w, c.h, 0)
        self.vs, self.fs, self.pipelines = c.function(C.VS_POS, "vertex"), c.function(fs_mrt(colors), "fragment"), {}
        self.states, self.verts, self.uniforms, self.draws = {}, [], [], []
        self.slow, self.counts = None, []

    def attach(self):
        size = dict(w=self.c.w + self.room, h=self.c.h + self.room)
        self.out = [self.c.texture(f, **size) for f in self.colors]
        self.ms = [self.c.texture(f, samples=self.samples, **size) for f in self.colors] if self.samples > 1 else self.out
        self.zs = self.c.texture(self.ds, samples=self.samples, **size) if self.ds else 0

    def draw(self, rect, values, roles, test="Always", write=False, stencil=None, ref_=0, z=0.5, slope=0.0, bias=None,
             cull=0, ccw=False, reverse=False, vertex_only=False, state=True, slow=False, count=False):
        """A rectangle with a value for each colour, through a pipeline of `roles` (a dict of case.Color's arguments for
        each colour). z grows by `slope` a pixel along x. `ccw`: the front winding; `reverse`: the rectangle's own is
        counter-clockwise. state=False leaves the encoder's depth-stencil state as it is, which nothing has set yet.
        slow: its fragments run a long loop. count: a visibility count of its own, which commit() checks."""
        c = self.c
        roles = [Color(f, **r) for f, r in zip(self.colors, roles)]
        key = (vertex_only, slow, *(r.encode() for r in roles))
        if slow and not self.slow:
            self.slow = c.function(fs_slow(self.colors), "fragment")
        if key not in self.pipelines:
            self.pipelines[key] = c.pipeline(self.vs, 0 if vertex_only else self.slow if slow else self.fs, roles, self.depth, self.stencil,
                                             self.samples)
        cmds = [wire.pipeline(self.pipelines[key]), wire.cull(cull), wire.winding(int(ccw)), wire.depth_bias(*(bias or (0, 0, 0)))]
        if state:
            at = (test, write, stencil and stencil.encode())
            if at not in self.states:
                self.states[at] = c.depth_stencil(test, write, stencil)
            cmds += [wire.dss(self.states[at]), wire.stencil_ref(ref_)]
        if count:
            cmds.append(wire.visibility(VIS_COUNTING, 8 * len(self.counts)))
        elif self.counts:
            cmds.append(wire.visibility(VIS_OFF))
        self.counts += [0] * count
        points = ref.rect_tris(*rect)
        cmds.append((len(self.verts), len(self.uniforms)))
        self.verts += [(x, y, z + slope * x) for x, y in (points[::-1] if reverse else points)]
        values_ = b"".join(value_bytes(f, v) for f, v in zip(self.colors, values)) + pack("<If", TURNS, 2.0) * slow
        self.uniforms.append(values_.ljust(256, b"\0"))
        self.draws.append(cmds)
        if cull and (cull == 1) == (ccw == reverse):
            return self
        offset = 0.0 if not bias else bias[0] * 2.0 ** -24 + bias[1] * abs(slope)
        for y in range(rect[1], rect[3]):
            for x in range(rect[0], rect[2]):
                old, reach = self.s[x, y], ref_ & 0xff
                if self.stencil and stencil and not ref.compare(stencil.compare, reach & stencil.read, old & stencil.read):
                    self.s[x, y] = ref.stencil_op(stencil.fail, old, reach, stencil.write & 0xff)
                    continue
                depth = min(max(z + slope * (x + 0.5) + offset, 0.0), 1.0)
                if self.depth and not ref.compare(test, depth, self.z[x, y]):
                    if self.stencil and stencil:
                        self.s[x, y] = ref.stencil_op(stencil.depth_fail, old, reach, stencil.write & 0xff)
                    continue
                if write:
                    self.z[x, y] = depth
                if count:
                    self.counts[-1] += self.samples
                if self.stencil and stencil:
                    self.s[x, y] = ref.stencil_op(stencil.passed, old, reach, stencil.write & 0xff)
                for at, (role, value) in enumerate(zip(roles, values)):
                    if vertex_only or not role.mask:
                        continue
                    v = blend(role, value, self.held[at][x, y])
                    self.exact[at][x, y] = self.exact[at][x, y] and exact(role.fmt, v)
                    self.held[at][x, y] = stored(self.colors[at], v)
        return self

    def commit(self, tol=1, stencil="clear", label=""):
        """Records the pass and checks every colour and the stencil. `stencil`: its load, "clear" or "dontcare"."""
        c = self.c
        vb = c.buffer(clip_positions(self.verts, c.w, c.h))
        ub = c.buffer(b"".join(self.uniforms))
        ms = self.samples > 1

        def begin(last):
            store = wire.STORE if not last or not ms else wire.RESOLVE
            colors = [Attachment(t, load=wire.LOAD if last and at in self.loaded else wire.CLEAR, store=store,
                                 clear=v if last or at in self.loaded else STALE, resolve=o if last and ms else 0)
                      for at, (t, o, v) in enumerate(zip(self.ms, self.out, self.clears))]
            keep = wire.STORE_DONT_CARE if ms else wire.STORE
            d = Attachment(self.zs, clear=(self.far, 0, 0, 0), store=keep) if self.depth else None
            s = Attachment(self.zs, load=wire.DONT_CARE if stencil == "dontcare" else wire.CLEAR, store=keep) if self.stencil else None
            return wire.render_pass(colors, c.w, c.h, depth=d, stencil=s, samples=self.samples)
        cmds = [begin(False), wire.end()] if self.loaded else []
        vis = c.buffer(bytes(8 * len(self.counts))) if self.counts else 0
        cmds += [wire.visibility_buffer(vis)] if vis else []
        cmds += [begin(True), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, ub)]
        for *states, (start, uniform) in self.draws:
            cmds += [*states, wire.buffer_offset(FRAGMENT, 0, 256 * uniform), wire.draw(TRIANGLE, start, 6)]
        c.commit(cmds, wire.end())
        for at, (t, f) in enumerate(zip(self.out, self.colors)):
            check_split(c, f"{label}color{at}", t, f, self.held[at], self.exact[at], tol)
        if vis:
            c.check_buffer(f"{label}counts", vis, 0, pack(f"<{len(self.counts)}Q", *self.counts), wire.spec(wire.UNSIGNED, 4, 4, 256))
        if self.stencil and not ms:
            self.show_stencil()

    def show_stencil(self):
        """A second pass shows the stencil: a colour of its own for each value the draws should have left."""
        c, kept = self.c, sorted(set(self.s.px))
        if len(kept) < 2 or len(kept) > len(PALETTE):
            raise ValueError(f"{c.name}: stencil values {kept}")
        out = c.texture("BGRA8Unorm")
        q = Quads(c, ["BGRA8Unorm"], self.depth, self.stencil)
        rects = [q.rect(*WHOLE, PALETTE[at]) for at in range(len(kept))]
        equal = c.depth_stencil("Always", False, Stencil("Equal"))
        d = Attachment(self.zs, load=wire.LOAD) if self.depth else None
        c.commit(wire.render_pass([Attachment(out, clear=CLEAR)], c.w, c.h, depth=d, stencil=Attachment(self.zs, load=wire.LOAD)),
                 q.bind(), wire.dss(equal), [[wire.stencil_ref(v), q.draw(r)] for v, r in zip(kept, rects)], wire.end())
        c.check("stencil", out, "BGRA8Unorm", self.s.map(lambda v: PALETTE[kept.index(v)]))


OFF = dict(mask=0)
RED, GREEN, RED_GREEN = 8, 4, 12


def backdrop(first):
    """The system's backdrop passes: colours for the picture and an RG16Float for its shape, and a Stencil8."""
    c = Case(f"app_backdrop_{first.lower()}", "app_states", f"home screen: {first} and RG16Float over Stencil8, each draw "
             "writing one of them or a channel of it, with stencil read and write masks")
    clear = {"R8Unorm": (0.2, 0.0, 0.0, 1.0), "RGBA16Float": (0.25, 0.5, 0.75, 1.0)}.get(first, (0.2, 0.4, 0.6, 1.0))
    s = Layers(c, [first, "RG16Float"], "Stencil8", clears=[clear, (0.5, 0.25, 0.0, 1.0)], loaded=True)
    add, one, much = dict(blend=True, src="One", dst="One"), dict(blend=True), dict(blend=True, src="One", dst="One", op="Max")
    shape = lambda r, g: [(0.0, 0.0, 0.0, 0.0), (r, g, 0.0, 1.0)]
    paint = lambda *v: [v, (0.0, 0.0, 0.0, 0.0)]
    every = Stencil("Always", passed="Replace", read=ALL_BITS, write=ALL_BITS)
    # The stencil is loaded as "don't care": the first draw writes all of it and no colour.
    s.draw(WHOLE, shape(1, 1), [OFF, OFF], stencil=every, ref_=0)
    s.draw((0, 0, 64, 40), paint(0.8, 0.6, 0.4, 1.0), [{}, OFF], stencil=Stencil(read=ALL_BITS, write=ALL_BITS))
    s.draw((8, 4, 40, 60), shape(0.75, 9.0), [OFF, dict(one, mask=RED)], stencil=Stencil(read=ALL_BITS, write=ALL_BITS))
    s.draw((24, 0, 56, 64), shape(0.5, 9.0), [OFF, dict(blend=True, src="DestinationColor", dst="Zero", src_a="DestinationAlpha", mask=RED)])
    s.draw((0, 8, 64, 24), shape(9.0, 0.5), [OFF, dict(add, mask=GREEN)], stencil=every, ref_=1)
    s.draw((16, 0, 48, 64), shape(9.0, 0.25), [OFF, dict(add, mask=GREEN)], ref_=3,
           stencil=Stencil("Equal", passed="Replace", read=1, write=2))
    s.draw((32, 12, 60, 52), paint(0.4, 0.2, 0.0, 0.4), [OVER, dict(mask=GREEN)], ref_=0,
           stencil=Stencil("NotEqual", passed="Zero", read=ALL_BITS, write=ALL_BITS))
    s.draw((4, 44, 28, 62), paint(0.2, 0.2, 0.4, 0.6), [OVER, OFF], stencil=Stencil(read=ALL_BITS, write=ALL_BITS))
    s.draw((40, 40, 62, 62), shape(9.0, 0.375), [OFF, dict(much, mask=GREEN)])
    s.draw((2, 30, 14, 42), shape(0.125, 0.0625), [OFF, dict(one, mask=RED_GREEN)])
    s.draw((50, 2, 62, 10), paint(0.4, 0.2, 1.0, 0.6), [dict(blend=True, src="One", dst="One", op="Min"), OFF])
    if first == "R8Unorm":
        s.draw((2, 2, 14, 20), paint(0.6, 0.0, 0.0, 0.0), [dict(blend=True, src="One", dst="OneMinusSourceColor", src_a="Zero", dst_a="Zero"), OFF])
    s.draw((56, 48, 64, 64), shape(1, 1), [OFF, OFF], stencil=every, ref_=7, vertex_only=True)
    s.commit(stencil="dontcare")
    return c


def no_state():
    c = Case("app_backdrop_no_state", "app_states", "a RGBA16Float, RG16Float and Stencil8 pass whose first draws come before "
             "any depth-stencil state is set: no test, and the stencil stays")
    s = Layers(c, ["RGBA16Float", "RG16Float"], "Stencil8", clears=[(0.25, 0.5, 0.75, 1.0), (0.5, 0.25, 0.0, 1.0)], loaded=True)
    s.draw((0, 0, 40, 64), [(0.5, 0.25, 0.125, 0.5), (0, 0, 0, 0)], [OVER, OFF], state=False)
    s.draw((20, 0, 64, 32), [(0, 0, 0, 0), (2.0, 4.0, 0.0, 0.0)], [OFF, dict(blend=True, mask=RED)], state=False)
    s.draw((10, 10, 50, 50), [(1.0, 0.0, 0.0, 1.0), (0, 0, 0, 0)], [{}, OFF], stencil=Stencil(passed="Replace"), ref_=5)
    s.commit()
    return c


def map_layers(samples):
    """Maps' map: ground, buildings and roads by depth and stencil, then labels over them. x4 is Look Around's."""
    fmt = "BGRA8Unorm_sRGB"
    c = Case("app_map" + (f"_msaa_{samples}x" if samples > 1 else ""), "app_states", f"Maps: BGRA8Unorm_sRGB and "
             f"Depth32Float_Stencil8 at {samples} sample(s): depth tests with bias and slope, stencil bits written under masks, "
             "blended decals, culling with both windings")
    s = Layers(c, [fmt], "Depth32Float_Stencil8", samples, clears=[(0.2, 0.4, 0.6, 1.0)])
    solid, mix, over = [{}], [MIX], [OVER]
    keep = Stencil(read=0, write=0)
    mark = lambda bits: Stencil("Always", "Replace", "Replace", "Replace", read=0, write=bits)
    front = dict(cull=2, ccw=True, reverse=True)
    v = lambda *x: [x]
    m = 1 / 512
    # The ground is a slope; the things on it write bit 7 of the stencil, whatever the depth test says.
    s.draw(WHOLE, v(0.6, 0.6, 0.4, 1.0), solid, "LessEqual", True, keep, z=0.5, slope=m, **front)
    s.draw((4, 4, 36, 28), v(0.8, 0.2, 0.2, 1.0), solid, "LessEqual", True, mark(0x80), 0x80, z=0.4, **front)
    s.draw((28, 16, 60, 40), v(0.2, 0.8, 0.2, 1.0), solid, "LessEqual", True, mark(0x80), 0xff, z=0.9, **front)
    s.draw((0, 0, 64, 8), v(1.0, 0.0, 1.0, 1.0), solid, "LessEqual", False, keep, z=0.1, cull=2, ccw=True)   # culled
    s.draw((0, 20, 48, 34), v(0.4, 0.4, 1.0, 1.0), solid, "LessEqual", False, Stencil("Equal", read=0x80, write=0), 0, z=0.3, cull=1, ccw=True)
    # Decals behind the slope by less than the bias, then by more.
    s.draw((0, 40, 64, 50), v(1.0, 0.0, 0.0, 0.4), mix, "LessEqual", False, keep, z=0.5 + m, slope=m, bias=(-2.0, -2.0, 0.0), **front)
    s.draw((0, 50, 64, 58), v(0.0, 0.0, 1.0, 0.4), mix, "LessEqual", False, keep, z=0.5 + 4 * m, slope=m, bias=(-2.0, -2.0, 0.0), **front)
    s.draw((8, 46, 30, 54), v(0.0, 1.0, 1.0, 0.6), mix, "LessEqual", False, mark(0x80), 0x80, z=0.45, **front)
    s.draw((2, 10, 20, 62), v(1.0, 1.0, 1.0, 1.0), [OFF], "Always", False, keep, ccw=True)
    s.draw((40, 2, 62, 12), v(0.4, 0.2, 0.0, 0.4), over, "Always", False, keep, ccw=True)
    s.draw((52, 0, 64, 64), v(0.2, 0.2, 0.2, 1.0), solid, "Always", True, mark(0xff), 0x15, z=0.6, ccw=True)
    s.draw((44, 30, 64, 44), v(0.8, 0.8, 0.0, 1.0), solid, "LessEqual", True, Stencil("LessEqual", passed="Replace"), 0x16, z=0.35, ccw=True)
    s.draw((40, 24, 60, 36), v(0.0, 0.4, 0.4, 0.4), over, "Always", False, Stencil("Greater", read=0x7f, write=0), 0x96, ccw=True)
    s.draw((0, 0, 30, 12), v(0.2, 0.2, 0.2, 0.8), over, "Always", False, Stencil("NotEqual", read=0x80, write=0), 0x80, ccw=True)
    s.draw((36, 52, 60, 62), v(1.0, 0.6, 0.2, 0.6), mix, "LessEqual", False, Stencil("NotEqual", passed="Replace", read=0x7f), 0x15, z=0.2, ccw=True)
    s.draw((12, 28, 26, 40), v(0.6, 0.0, 0.6, 0.8), mix, "LessEqual", True, keep, z=0.25, ccw=True)
    s.draw((16, 24, 44, 36), v(0.0, 0.0, 0.0, 1.0), solid, "LessEqual", True, keep, z=0.28, ccw=True)
    s.commit(tol=2 if samples > 1 else 1)
    return c


def shadow(samples):
    c = Case("app_shadow_r16float" + (f"_msaa_{samples}x" if samples > 1 else ""), "app_states", f"Maps' shadow map: R16Float and "
             f"Depth32Float at {samples} sample(s), a positive bias with slope, a colour write mask of red alone")
    s = Layers(c, ["R16Float"], "Depth32Float", samples, clears=[(1.0, 0.0, 0.0, 1.0)])
    keep, m = Stencil(read=0, write=0), 1 / 512
    front = dict(cull=2, ccw=True, reverse=True, bias=(2.0, 2.0, 0.0))
    s.draw((0, 0, 64, 40), [(0.75, 0, 0, 1)], [{}], "LessEqual", True, keep, z=0.5, slope=m, **front)
    s.draw((16, 8, 48, 24), [(0.25, 0, 0, 1)], [{}], "LessEqual", True, keep, z=0.5 - m, slope=m, **front)
    s.draw((16, 24, 48, 56), [(0.125, 0, 0, 1)], [{}], "LessEqual", True, keep, z=0.5 + m, slope=m, **front)
    s.draw((40, 32, 60, 60), [(0.0625, 5, 5, 5)], [dict(mask=RED)], "Always", True, keep, z=0.9, ccw=True)
    s.draw((32, 40, 64, 64), [(2.0, 0, 0, 1)], [{}], "LessEqual", True, keep, z=0.8, **dict(front, bias=None))
    s.commit()
    return c


def reversed_depth16():
    c = Case("app_glass_depth16_msaa_4x", "app_states", "home screen: BGRA8Unorm and Depth16Unorm at 4 samples cleared to 0, "
             "Greater with writes, the depth dropped, and blending into it")
    s = Layers(c, ["BGRA8Unorm"], "Depth16Unorm", 4, clears=[BLACK])
    s.far, s.z = 0.0, Image(c.w, c.h, 0.0)
    write = Stencil(read=ALL_BITS, write=ALL_BITS)
    for rect, value, z in (((4, 4, 44, 44), PALETTE[0], 0.5), ((20, 20, 60, 60), PALETTE[1], 0.25), ((0, 30, 34, 52), PALETTE[2], 0.75),
                           ((30, 0, 64, 26), PALETTE[3], 0.0)):
        s.draw(rect, [value], [{}], "Greater", True, write, z=z, cull=2)
    s.draw((10, 10, 54, 30), [(0.2, 0.2, 0.4, 0.6)], [OVER], "Greater", False, write, z=0.625, cull=2)
    s.commit()
    return c


def without_stencil():
    c = Case("app_stencil_state_alone", "app_states", "Maps and the home screen: depth-stencil states with a stencil side that "
             "always passes and keeps, in passes without a stencil attachment")
    for fmt in ("BGRA8Unorm_sRGB", "RGBA8Unorm"):
        s = Layers(c, [fmt])
        s.draw((0, 0, 40, 40), [PALETTE[6]], [{}], stencil=Stencil(read=0, write=0), ccw=True)
        s.draw((20, 20, 64, 64), [PALETTE[1]], [{}], stencil=Stencil(read=ALL_BITS, write=ALL_BITS), ref_=0x80)
        s.commit(label=fmt.lower() + "_")
    return c


def picture_blends():
    """The system's remaining blends of one colour, at 1 and 4 samples."""
    c = Case("app_blends", "app_states", "blend pairs of the system's compositor on BGRA8Unorm, BGRA8Unorm_sRGB, RGB10A2Unorm and "
             "RGBA8Unorm, at 1 and 4 samples")
    keep_in = dict(blend=True, src="DestinationAlpha", dst="Zero")
    cut = dict(blend=True, src="Zero", dst="SourceAlpha")
    copy = dict(blend=True)
    most = dict(blend=True, src="One", dst="One", op="Max")
    for fmt, samples, roles in (("BGRA8Unorm", 1, (keep_in, cut, most, OVER)), ("BGRA8Unorm", 4, (OVER, keep_in, most, cut)),
                                ("BGRA8Unorm_sRGB", 4, (OVER, MIX, copy, OFF)), ("RGB10A2Unorm", 1, (OVER, MIX, copy, most)),
                                ("RGBA8Unorm", 1, (copy, cut, OVER, keep_in))):
        s = Layers(c, [fmt], samples=samples, clears=[(0.6, 0.2, 0.4, 0.4 if fmt[:3] != "RGB1" else 1 / 3)])
        for at, role in enumerate(roles):
            s.draw((16 * at + 2, 4, 16 * at + 14, 60), [(0.2, 0.4, 0.6, 0.8)], [role], state=False)
        s.commit(1 if fmt[-4:] != "sRGB" else 2, label=f"{fmt.lower()}_{samples}x_")
    return c


def empty(first, late, loaded=True):
    """A slow blend into colour `late`, and over its right half a draw without a fragment function that only sets the
    stencil; then short blends into either colour on top. `late` None: the slow blend goes into colour 1 and the draw
    after it has a function and masks of 0. The colours are loaded, or else cleared, by the pass."""
    name = ("masked" if late is None else f"color{late}") + ("" if loaded else "_cleared")
    c = Case(f"app_empty_{name}_{first.lower()}", "app_states", f"{first} and RG16Float over Stencil8, {'loaded' if loaded else 'cleared'}: a "
             f"slow blend into colour {late or int(late is None)}, a stencil-only draw "
             f"{'with a function and write masks of 0' if late is None else 'without a function'}, and blends into both colours after it")
    clear = {"R8Unorm": (0.2, 0.0, 0.0, 1.0), "RGBA16Float": (0.25, 0.5, 0.75, 1.0), "RG16Float": (0.25, 0.5, 0.0, 1.0)}.get(first, (0.2, 0.4, 0.6, 1.0))
    s = Layers(c, [first, "RG16Float"], "Stencil8", clears=[clear, (0.5, 0.25, 0.0, 1.0)], loaded=loaded)
    every = Stencil("Always", passed="Replace", read=ALL_BITS, write=ALL_BITS)
    most, add = dict(blend=True, src="One", dst="One", op="Max", mask=GREEN), dict(blend=True, src="One", dst="One", mask=RED_GREEN)
    s.draw((0, 0, 64, 48), [(0.4, 0.2, 0.0, 0.4), (9.0, 0.75, 0.0, 1.0)], [OVER, OFF] if late == 0 else [OFF, most], slow=True)
    s.draw((32, 0, 64, 64), [(0.0,) * 4] * 2, [OFF, OFF], stencil=every, ref_=7, vertex_only=late is not None)
    s.draw((48, 0, 60, 24), [(0.2, 0.2, 0.4, 0.6), (0.0,) * 4], [OVER, OFF])
    s.draw((52, 16, 64, 40), [(0.0,) * 4, (0.125, 0.5, 0.0, 1.0)], [OFF, add])
    s.commit()
    return c


def empty_effects(samples, loaded):
    c = Case("app_empty_effects" + (f"_msaa_{samples}x" if samples > 1 else "_loaded" if loaded else ""), "app_states", "draws without a "
             f"fragment function in a pass of two colours at {samples} sample(s): what they write into depth and stencil, seen by later "
             "draws, and their visibility counts, with and without a depth write, right after a slow blend into both colours")
    s = Layers(c, ["BGRA8Unorm", "RG16Float"], "Depth32Float_Stencil8", samples, clears=[(0.2, 0.4, 0.6, 1.0), (0.5, 0.25, 0.0, 1.0)], loaded=loaded)
    none, mark, add = [(0.0,) * 4] * 2, Stencil("Always", passed="Replace"), dict(blend=True, src="One", dst="One")
    s.draw(WHOLE, [(0.4, 0.2, 0.0, 0.4), (0.75, 0.5, 0.0, 1.0)], [OVER, add], "Less", True, mark, 1, z=0.75, slow=True)
    s.draw((16, 16, 48, 48), none, [OFF, OFF], "Less", True, mark, 2, z=0.25, vertex_only=True, count=True)
    s.draw((0, 0, 32, 32), none, [OFF, OFF], "Less", False, mark, 3, z=0.5, vertex_only=True, count=True)
    s.draw((40, 0, 64, 64), none, [OFF, OFF], "Less", False, Stencil("Equal", "Replace", "Zero", "Keep"), 2, z=0.5, vertex_only=True, count=True)
    s.draw((0, 40, 64, 56), [(0.2, 0.6, 0.2, 1.0), (1.0, 2.0, 0.0, 1.0)], [{}, {}], "Less", False, z=0.5)
    s.draw((0, 8, 64, 24), [(0.4, 0.2, 0.0, 0.4), (0.25, 0.25, 0.0, 1.0)], [OVER, add], "Always", False, Stencil("Equal"), 3)
    s.draw((0, 24, 64, 40), [(0.0, 0.2, 0.4, 0.4), (0.5, 0.25, 0.0, 1.0)], [OVER, add], "Always", False, Stencil("Equal"), 2)
    s.commit()
    return c


def part_cleared(first, samples):
    """The cleared colour is the one that comes second in the tile memory of Apple's GPUs: the first beside BGRA8Unorm's
    RG16Float, or RG16Float behind RGBA16Float. The slow draw in the first tiles keeps the shader cores busy."""
    at = int(first == "RGBA16Float")
    c = Case(f"app_part_cleared_{first.lower()}" + (f"_msaa_{samples}x" if samples > 1 else ""), "app_states", f"a 96x96 pass in 128x128 "
             f"textures of {first} and RG16Float, {samples} sample(s), that clears colour {at} and loads the other, and blends over both", w=96, h=96)
    s = Layers(c, [first, "RG16Float"], samples=samples, clears=[(0.2, 0.4, 0.6, 1.0) if at == 0 else (0.25, 0.5, 0.75, 1.0), (0.5, 0.25, 0.0, 1.0)],
               loaded=[1 - at], room=32)
    add = dict(blend=True, src="One", dst="One")
    into = lambda n: [OVER if n == 0 else OFF, add if n == 1 else OFF]
    s.draw((0, 0, 32, 96), [(0.2, 0.2, 0.0, 0.4), (0.25, 0.5, 0.0, 1.0)], into(at), slow=True)
    s.draw((0, 0, 96, 96), [(0.4, 0.2, 0.0, 0.4), (0.75, 0.5, 0.0, 1.0)], into(at))
    s.draw((16, 16, 96, 80), [(0.2, 0.0, 0.4, 0.6), (0.5, 0.125, 0.0, 1.0)], into(1 - at))
    s.draw((0, 48, 96, 96), [(0.0, 0.2, 0.2, 0.2), (0.125, 1.0, 0.0, 1.0)], into(at))
    s.commit()
    return c


def no_color(n, samples):
    """Draws that write depth and stencil and no colour, right after a slow blend into every colour, and then blends that
    show in all colours where they left their depth and stencil."""
    colors = ["BGRA8Unorm", "RG16Float", "RGBA16Float", "R8Unorm", "RGB10A2Unorm", "R16Float", "RG8Unorm", "RGBA8Unorm"][:n]
    c = Case(f"app_no_color_{n}" + (f"_msaa_{samples}x" if samples > 1 else ""), "app_states", f"a pass of {n} colours at {samples} sample(s) with "
             "depth and stencil: draws that write no colour, without a function and with write masks of 0")
    clears = [((i + 1) / 16, (8 - i) / 16, i / 8, 1.0) for i in range(n)]
    s = Layers(c, colors, "Depth32Float_Stencil8", samples, clears=clears, loaded=True)
    mark, add, none = Stencil("Always", passed="Replace"), dict(blend=True, src="One", dst="One"), [(0.0,) * 4] * n
    s.draw((0, 0, 64, 48), [(0.25, 0.125, 0.0, 0.0)] * n, [add] * n, "Less", True, mark, 1, z=0.75, slow=True)
    s.draw((8, 8, 40, 56), none, [OFF] * n, "Less", True, mark, 2, z=0.25, vertex_only=True, count=True)
    s.draw((32, 0, 64, 64), none, [OFF] * n, "Less", True, mark, 3, z=0.125, count=True)
    s.draw((0, 0, 64, 64), [(0.125, 0.25, 0.25, 0.0)] * n, [add] * n, "Less", False, z=0.5)
    s.draw((0, 32, 64, 64), [(0.125, 0.0, 0.125, 0.0)] * n, [add] * n, "Always", False, Stencil("Equal"), 2)
    s.draw((0, 0, 64, 32), [(0.0, 0.125, 0.125, 0.0)] * n, [add] * n, "Always", False, Stencil("Equal"), 3)
    s.commit()
    return c


EMPTY = [lambda f=f: empty(f, 1) for f in ("BGRA8Unorm", "R8Unorm", "RGB10A2Unorm", "RGBA16Float", "RG16Float")]
EMPTY += [lambda f=f: empty(f, 0) for f in ("BGRA8Unorm", "RGBA16Float")]
EMPTY += [lambda f=f: empty(f, 1, False) for f in ("BGRA8Unorm", "RGBA16Float")]
EMPTY += [lambda: empty("RGBA16Float", None), lambda: empty_effects(1, False), lambda: empty_effects(1, True), lambda: empty_effects(4, False)]
CASES = [lambda: backdrop("RGBA16Float"), lambda: backdrop("BGRA8Unorm"), lambda: backdrop("RGB10A2Unorm"),
         lambda: backdrop("R8Unorm"), no_state, lambda: map_layers(1), lambda: map_layers(4), lambda: shadow(1),
         lambda: shadow(4), reversed_depth16, without_stencil, picture_blends, *EMPTY,
         *(lambda f=f, n=n: part_cleared(f, n) for f in ("BGRA8Unorm", "RGBA16Float") for n in (1, 4)),
         *(lambda n=n, m=m: no_color(n, m) for n in (3, 4, 8) for m in (1, 4))]

"""MetalFX temporal scaler on FSR 2 (host/metalfx/mfx_fsr2.metal): every pass of three or four frames, run on fixed
inputs.

Each case makes what MetalFX.m makes for one MTLFXTemporalScaler (FSR 2's own textures in FSR 2's formats, the
reconstructed-depth buffer) and encodes what it encodes: the creation clears, the reset clears, one luminance-pyramid
dispatch per level, reconstruct and dilate, depth clip, lock and accumulate, each kernel compiled alone from the
framework's source with the safe math mode, the parameter block at buffer 0 and the reconstructed depth at buffer 1,
in serial compute encoders. Each frame is two command buffers (split after reconstruct, so the reconstructed depth,
which the lock pass clears, can be read back); MetalFX.m encodes one.

The expected values come from suite/fsr2_ref.py: the same passes in interval arithmetic (suite/fsr2_iv.py), so each
value is an interval sure to hold what the GPU computes, under FMA contraction and the precision the safe math mode
allows. A stored texel whose interval narrows to one value of its format is checked with zero tolerance; any other is
not checked (a don't-care). Each check asserts that at most 1% of its texels are don't-cares, and notes the count.
The lock luma and the luma history are measured, not checked: more than 1% of their texels can store either of two
values. Nor, with auto exposure, is the prepared colour: the exposure comes from a mean of logs, an exp, a log2 and a
pow, each bounded by the precision the safe math mode allows, so it is known to about 3 parts in 10^5, and a quarter
of the exposure-scaled half texels can round either way. Each measured intermediate notes its count, and a case
refuses to build if a count passes its fixed ceiling (MEASURED_CEILING), so a change that widens them shows. The GPU's
auto exposure itself is checked against its interval (a float32 tolerance of the interval's half-width), and the
output divides the exposure out again and is checked. The history colour (RGBA32Float) is not checked: its float32
sums are not pinned to one value. The passes that read these, and the output, are checked.

The scenes: a 32x32 render at 2x (64x64 output); a smooth background drawn at each frame's jittered sample positions,
1-pixel lines and dots (thin features that FSR 2 locks), and an object moving by a fraction of a pixel per frame.

The frame setup repeats MetalFX.m's, which follows FSR 2.2.1's ffx_fsr2.cpp
(https://github.com/GPUOpen-Effects/FidelityFX-FSR2, commit 1680d1edd5c034f88ebbbb793d8b88f8842cf804,
src/ffx-fsr2-api/ffx_fsr2.cpp): the jitter phase count and setupDeviceDepthToViewSpaceDepthParams (d2v below). That
file's notice:

    Copyright (c) 2022-2023 Advanced Micro Devices, Inc. All rights reserved.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:
    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
    THE SOFTWARE.
"""
import math
from pathlib import Path
from struct import pack, unpack

from cases.common import *  # noqa: F401,F403
from cases.modern_metalfx import FLAGS, RW, kernel_source
import fsr2_ref as R
from fsr2_iv import I, f32, unorm_read
import wire

KERNELS = Path(__file__).resolve().parents[5] / "host/metalfx/mfx_fsr2.metal"
MAX_DONT_CARE = 0.01
# The intermediates the cases measure but do not check: the pass that writes each, and the most of its texels that may
# be don't-cares in any frame of any case, the largest count when this was set (lock luma 32/1024, luma history
# 118/4096, the auto-exposed prepared colour 107/1024) and about a tenth more.
MEASURED = {"lock-luma": "reconstruct", "luma-history": "accumulate", "prepared": "depth clip"}
MEASURED_CEILING = {"lock-luma": 0.035, "luma-history": 0.032, "prepared": 0.115}
RENDER, DISPLAY = (32, 32), (64, 64)
DELTA_TIME = f32(1.0 / 60.0)            # MetalFX has no frame time: MetalFX.m assumes 60 Hz
F_REVERSED, F_DISPLAY_MV, F_JITTERED_MV, F_HDR = 1, 2, 4, 8
F_AUTO_EXPOSURE, F_EXPOSURE, F_REACTIVE, F_RESET = 16, 32, 64, 128


def half(v):
    return unpack("<e", pack("<e", v))[0]


def unorm8(v):
    return max(0, min(255, int(math.floor(v * 255.0 + 0.5))))


def params(fr, level=0, size=(0, 0), mips=0, clear=(0.0, 0.0, 0.0, 0.0)):
    """MFXFsr2Params (mfx_fsr2.metal), "<8i12I4i20f": fr is the frame's values (as MetalFX.m sets them)."""
    rw, rh = RENDER
    dw, dh = DISPLAY
    return pack("<8i12I4i20f", rw, rh, rw, rh, dw, dh, rw // 32, rh // 32,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, fr["flags"], 0,
                level, size[0], size[1], mips,
                fr["jitter"][0], fr["jitter"][1], fr["mv_scale"][0], fr["mv_scale"][1], fr["mv_cancel"][0],
                fr["mv_cancel"][1], fr["pre"], fr["prev_pre"], *fr["d2v"], rw / dw, rh / dh, DELTA_TIME,
                fr["phases"], *clear)


def d2v(reversed_):
    """DeviceToViewSpaceTransformFactors of the assumed camera: infinite perspective, near 1, vertical FOV 90 degrees
    (cot = 1), FSR 2's setupDeviceDepthToViewSpaceDepthParams."""
    eps = 2.0 ** -23
    aspect = f32(RENDER[0] / RENDER[1])
    a = f32(1.0 / aspect)
    if reversed_:
        return (f32(-eps), 1.0, f32(1.0 / a), 1.0)
    return (f32(1.0 + eps), f32(-1.0 - eps), f32(1.0 / a), 1.0)


class Inputs:
    """One frame's input textures and what the reference reads from them."""

    def __init__(self, c, color_fmt, color, depth_fmt, depth, motion_res, motion, reactive=None):
        rw, rh = RENDER
        self.copies = []
        # colour
        self.color = c.texture(color_fmt, rw, rh, usage=wire.READ)
        if color_fmt == "RGBA16Float":
            hv = [[tuple(half(v) for v in color(x, y)) + (1.0,) for x in range(rw)] for y in range(rh)]
            data = b"".join(pack("<4e", *t) for row in hv for t in row)
            px = [[tuple(I(v) for v in t) for t in row] for row in hv]
        else:
            assert color_fmt == "RGBA8Unorm"
            codes = [[tuple(unorm8(v) for v in color(x, y)) + (255,) for x in range(rw)] for y in range(rh)]
            data = b"".join(bytes(t) for row in codes for t in row)
            px = [[tuple(unorm_read(k) for k in t) for t in row] for row in codes]
        c.upload(self.color, data, rw, rh)
        self.color_ref = R.Img(rw, rh, px=px)
        # depth
        dv = [[f32(depth(x, y)) for x in range(rw)] for y in range(rh)]
        raw = b"".join(pack("<f", v) for row in dv for v in row)
        self.depth_ref = R.Img(rw, rh, px=[[(I(v),) for v in row] for row in dv])
        if depth_fmt == "Depth32Float":
            self.depth = c.texture("Depth32Float", rw, rh, usage=wire.READ)
            buf = c.buffer(raw)
            self.copies.append(wire.copy_buffer_to_texture(buf, 0, 4 * rw, 4 * rw * rh, (rw, rh, 1), self.depth, 0,
                                                           0, (0, 0, 0)))
        else:
            assert depth_fmt == "R32Float"
            self.depth = c.texture("R32Float", rw, rh, usage=wire.READ)
            c.upload(self.depth, raw, rw, rh)
        # motion (RG16Float, at render or display resolution)
        mw, mh = RENDER if motion_res == "render" else DISPLAY
        mv = [[tuple(half(v) for v in motion(x, y)) for x in range(mw)] for y in range(mh)]
        self.motion = c.texture("RG16Float", mw, mh, usage=wire.READ)
        c.upload(self.motion, b"".join(pack("<2e", *t) for row in mv for t in row), mw, mh)
        self.motion_ref = R.Img(mw, mh, px=[[tuple(I(v) for v in t) for t in row] for row in mv])
        # reactive mask (R8Unorm)
        self.reactive = self.reactive_ref = None
        if reactive is not None:
            codes = [[unorm8(reactive(x, y)) for x in range(rw)] for y in range(rh)]
            self.reactive = c.texture("R8Unorm", rw, rh, usage=wire.READ)
            c.upload(self.reactive, bytes(k for row in codes for k in row), rw, rh)
            self.reactive_ref = R.Img(rw, rh, px=[[(unorm_read(k),) for k in row] for row in codes])


class Scaler:
    """An FSR 2 temporal scaler as MetalFX.m makes and encodes it, with the reference's state beside it."""

    KERNEL_NAMES = ("fsr2_clear", "fsr2_clear_depth", "fsr2_pyramid", "fsr2_reconstruct", "fsr2_reconstruct_cdepth",
                    "fsr2_depth_clip", "fsr2_lock", "fsr2_accumulate")

    def __init__(self, c, color_fmt, depth_fmt, out_fmt, motion_res="render", reversed_=False, jittered=False,
                 auto_exposure=False, exposure=None):
        self.c, self.color_fmt, self.depth_fmt, self.out_fmt = c, color_fmt, depth_fmt, out_fmt
        self.motion_res, self.reversed, self.jittered, self.auto = motion_res, reversed_, jittered, auto_exposure
        self.hdr = color_fmt == "RGBA16Float"
        need = {"fsr2_clear", "fsr2_clear_depth", "fsr2_pyramid", "fsr2_depth_clip", "fsr2_lock", "fsr2_accumulate",
                "fsr2_reconstruct" if depth_fmt == "Depth32Float" else "fsr2_reconstruct_cdepth"}
        self.k = {n: c.compute_pipeline(c.function(kernel_source(n, KERNELS), "kernel", extra=FLAGS))
                  for n in self.KERNEL_NAMES if n in need}
        rw, rh = RENDER
        dw, dh = DISPLAY

        def T(fmt, w, h, clear=(0.0, 0.0, 0.0, 0.0)):
            t = c.texture(fmt, w, h, usage=RW)
            self.internal.append((t, w, h, clear))
            return t

        self.internal = []
        self.lock = [T("RG16Float", dw, dh) for _ in range(2)]
        self.up = [T("RGBA32Float", dw, dh) for _ in range(2)]     # FSR 2: RGBA16Float (see fsr2_ref.py)
        self.dmv = [T("RG16Float", rw, rh) for _ in range(2)]
        self.luma = [T("RGBA8Unorm", dw, dh) for _ in range(2)]
        self.ae = [T("RG32Float", 1, 1) for _ in range(2)]
        self.nl = [T("R8Unorm", dw, dh) for _ in range(2)]
        self.ddepth = T("R32Float", rw, rh)
        self.lluma = T("R16Float", rw, rh)
        self.prep = T("RGBA16Float", rw, rh)
        self.drea = T("RG8Unorm", rw, rh)
        self.shading = T("R16Float", rw // 32, rh // 32)
        geo = R.Params(render=RENDER)
        self.mips = R.mip_count(geo)
        self.levels = [T("R32Float", *R.level_size(geo, k)) for k in range(self.mips)]
        self.recon = c.buffer(length=4 * rw * rh)
        self.out = c.texture(out_fmt, dw, dh, usage=RW)
        self.exposure = None
        if exposure is not None:
            self.exposure = c.texture("R16Float", 1, 1, usage=wire.READ)
            c.upload(self.exposure, pack("<e", exposure), 1, 1)
            self.exposure_value = I(half(exposure))
        c._fsr2 = self
        self.st = None
        self.frames = 0                 # frames encoded (FSR 2's resource ping-pong)
        self.frame_index = 0            # FSR 2's FrameIndex (0 on a reset)
        self.prev_jitter = (0.0, 0.0)
        self.prev_pre = None
        self.dont_care = []

    def _dispatch(self, name, w, h, texs, fr, bufs=(), **kw):
        cmds = [wire.cs_pipeline(self.k[name])]
        cmds += [wire.cs_texture(i, t) for i, t in enumerate(texs)]
        cmds += [wire.cs_buffer(1, b) for b in bufs]
        cmds += [wire.cs_bytes(0, params(fr, **kw)), wire.dispatch_threads((w, h, 1), (8, 8, 1))]
        return cmds

    def frame(self, label, inp, jitter, reset=False, pre=1.0):
        c = self.c
        rw, rh = RENDER
        dw, dh = DISPLAY
        first = self.st is None
        if reset or first:
            self.frame_index = 0
        else:
            self.frame_index += 1
        cur, prv = self.frames & 1, (self.frames + 1) & 1
        jx, jy = jitter
        mres = RENDER if self.motion_res == "render" else DISPLAY
        flags = (F_REVERSED * self.reversed | F_DISPLAY_MV * (self.motion_res == "display") |
                 F_JITTERED_MV * self.jittered | F_HDR * self.hdr | F_AUTO_EXPOSURE * self.auto |
                 F_EXPOSURE * (self.auto or self.exposure is not None) | F_REACTIVE * (inp.reactive is not None) |
                 F_RESET * (self.frame_index == 0))
        prev_pre = pre if self.prev_pre is None else self.prev_pre
        fr = dict(flags=flags, jitter=(f32(-jx), f32(-jy)), mv_scale=(f32(1.0 / mres[0]), f32(1.0 / mres[1])),
                  mv_cancel=(f32((jx - self.prev_jitter[0]) / rw), f32((jy - self.prev_jitter[1]) / rh)),
                  pre=f32(pre), prev_pre=f32(prev_pre), d2v=d2v(self.reversed),
                  phases=float(int(8.0 * (dw / rw) ** 2)))
        p = R.Params(render=RENDER, max_render=RENDER, display=DISPLAY, luma_mip=(rw // 32, rh // 32),
                     jitter=tuple(I(v) for v in fr["jitter"]), mv_scale=tuple(I(v) for v in fr["mv_scale"]),
                     mv_cancel=tuple(I(v) for v in fr["mv_cancel"]), pre_exposure=I(fr["pre"]),
                     prev_pre_exposure=I(fr["prev_pre"]), d2v=tuple(I(v) for v in fr["d2v"]),
                     downscale=(I(rw / dw), I(rh / dh)), delta_time=I(DELTA_TIME),
                     jitter_phase_count=I(fr["phases"]), frame_index=self.frame_index, reversed=self.reversed,
                     display_mvs=self.motion_res == "display", jittered=self.jittered, hdr=self.hdr,
                     auto_exposure=self.auto,
                     exposure=self.exposure_value if self.exposure is not None else None)
        if first:
            self.st = R.State(p)
        exposure = self.ae[cur] if self.auto else self.exposure if self.exposure is not None else self.ae[cur]
        reactive = inp.reactive if inp.reactive is not None else inp.color

        # command buffer 1: creation and reset clears, luminance pyramid, reconstruct and dilate
        cmds = list(inp.copies) + [wire.cs_begin()]
        if first:
            for t, w, h, clear in self.internal:
                cmds += self._dispatch("fsr2_clear", w, h, [t], fr, size=(w, h), clear=clear)
            cmds += self._dispatch("fsr2_clear_depth", rw, rh, [], fr, bufs=[self.recon])
        if self.frame_index == 0:
            cmds += self._dispatch("fsr2_clear", dw, dh, [self.lock[prv]], fr, size=(dw, dh))
            cmds += self._dispatch("fsr2_clear", dw, dh, [self.up[prv]], fr, size=(dw, dh))
            cmds += self._dispatch("fsr2_clear", 1, 1, [self.ae[prv]], fr, size=(1, 1), clear=(-1.0, 1e8, 0.0, 0.0))
        geo = R.Params(render=RENDER)
        for k in range(self.mips):
            w, h = R.level_size(geo, k)
            src = self.levels[k - 1] if k else inp.color
            cmds += self._dispatch("fsr2_pyramid", w, h, [inp.color, src, self.levels[k], self.shading, self.ae[prv],
                                                          self.ae[cur]], fr, level=k, size=(w, h), mips=self.mips)
        rec = "fsr2_reconstruct" if self.depth_fmt == "Depth32Float" else "fsr2_reconstruct_cdepth"
        cmds += self._dispatch(rec, rw, rh, [inp.color, inp.depth, inp.motion, exposure, self.ddepth, self.dmv[cur],
                                             self.lluma], fr, bufs=[self.recon])
        cmds.append(wire.cs_end())
        c.commit(*cmds)

        # command buffer 2: depth clip, lock, accumulate
        cmds = [wire.cs_begin()]
        cmds += self._dispatch("fsr2_depth_clip", rw, rh, [inp.color, inp.motion, reactive, exposure, self.ddepth,
                                                           self.dmv[cur], self.dmv[prv], self.prep, self.drea], fr,
                               bufs=[self.recon])
        cmds += self._dispatch("fsr2_lock", rw, rh, [self.lluma, self.nl[cur]], fr, bufs=[self.recon])
        cmds += self._dispatch("fsr2_accumulate", dw, dh, [inp.motion, exposure, self.prep, self.drea, self.dmv[cur],
                                                           self.shading, self.nl[cur], self.nl[prv], self.lock[prv],
                                                           self.lock[cur], self.up[prv], self.up[cur], self.luma[prv],
                                                           self.luma[cur], self.out], fr)
        cmds.append(wire.cs_end())

        st = self.st
        seen = R.run_frame(p, st, inp.color_ref, inp.depth_ref, inp.motion_ref, inp.reactive_ref)
        # the checks of command buffer 1 go before its successor
        self.check_buffer(f"{label}-recon", seen["recon"])
        self.check(f"{label}-dilated-depth", self.ddepth, "R32Float", seen["dilated_depth"], "f32")
        self.check(f"{label}-dilated-mv", self.dmv[cur], "RG16Float", seen["dilated_mv"], "half")
        self.measure(label, "lock-luma", st.lock_luma, "half")
        self.check(f"{label}-shading", self.shading, "R16Float", st.shading, "half")
        if self.auto:
            self.check_interval(f"{label}-exposure", self.ae[cur], "RG32Float", st.auto_exposure[cur])
        c.commit(*cmds)
        if self.auto:
            self.measure(label, "prepared", st.prepared, "half")
        else:
            self.check(f"{label}-prepared", self.prep, "RGBA16Float", st.prepared, "half")
        self.check(f"{label}-dilated-reactive", self.drea, "RG8Unorm", st.dilated_reactive, "unorm")
        self.check(f"{label}-new-locks", self.nl[cur], "R8Unorm", seen["new_locks"], "unorm")
        self.check(f"{label}-lock-status", self.lock[cur], "RG16Float", st.lock_status[cur], "half")
        self.measure(label, "luma-history", st.luma_history[cur], "codes")
        self.check(f"{label}-output", self.out, self.out_fmt, seen["output"], OUT_KIND[self.out_fmt])
        self.frames += 1
        self.prev_jitter, self.prev_pre = (jx, jy), pre
        return seen

    def check(self, label, tex, fmt, img, kind):
        w, h = img.w, img.h
        want = Image(w, h, None)
        dc = 0
        for y in range(h):
            for x in range(w):
                v = expected(img.px[y][x], kind)
                if v is None:
                    dc += 1
                else:
                    want[x, y] = v
        self._budget(label, dc, w * h)
        self.c.check(label, tex, fmt, want)

    def measure(self, frame, what, img, kind):
        """An intermediate the cases do not check: more than 1% of its texels can store either of two values (the
        lock luma is two pows deep; the luma history holds 8-bit codes of a luma; with auto exposure, the prepared
        colour is scaled by an exposure known only to about 3 parts in 10^5). Its don't-care count is noted, and the
        case refuses to build if the count passes the intermediate's ceiling; the passes that read it, and the output,
        are checked."""
        n = img.w * img.h
        dc = sum(expected(t, kind) is None for row in img.px for t in row)
        ceiling = int(MEASURED_CEILING[what] * n)
        self.dont_care.append((f"{frame}-{what} (not checked)", dc, n))
        if dc > ceiling:
            raise ValueError(f"{self.c.name}/{frame}-{what}: {dc} of {n} texels are don't-cares, over its measured "
                             f"ceiling {ceiling}")
        self.c.note(f"measured {what} ({MEASURED[what]} pass) {frame}: {dc}/{n} don't-care, not checked "
                    f"(ceiling {ceiling})")

    def check_interval(self, label, tex, fmt, img):
        """A float32 texel checked against its intervals: the expected value is each interval's midpoint in float32,
        and the tolerance the largest distance from it to an end of its interval (the check takes one tolerance for
        every channel)."""
        mids, tol = [], 0.0
        for v in img.at(0, 0):
            if not v.bounded:
                raise ValueError(f"{self.c.name}/{label}: unbounded")
            m = f32((v.lo + v.hi) / 2)
            mids.append(m)
            tol = max(tol, m - v.lo, v.hi - m)
        assert img.w == img.h == 1
        want = Image(1, 1, None)
        want[0, 0] = tuple(mids)
        self.c.note(f"{label}: within {tol:.3g} of {', '.join(f'{m:.9g}' for m in mids)} (its interval)")
        self.c.check(label, tex, fmt, want, tol=tol)

    def check_buffer(self, label, img):
        """The reconstructed depth: asuint(depth) per render pixel, row by row."""
        w, h = img.w, img.h
        data, care, dc = b"", [], 0
        for y in range(h):
            for x in range(w):
                d = img.px[y][x][0]
                ok = d.lo == d.hi
                data += pack("<f", d.lo if ok else 0.0)
                care.append(ok)
                dc += not ok
        self._budget(label, dc, w * h)
        self.c.check_buffer(label, self.recon, 0, data, wire.spec(wire.UNSIGNED, 4, 4, w * h, care=dc > 0),
                            care if dc else None)

    def _budget(self, label, dc, n):
        self.dont_care.append((label, dc, n))
        if dc > MAX_DONT_CARE * n:
            raise ValueError(f"{self.c.name}/{label}: {dc} of {n} texels are don't-cares (over 1%); change the scene")
        self.c.note(f"{label}: {n - dc} of {n} texels checked exactly, {dc} don't-care")


OUT_KIND = {"RGBA16Float": "out-half", "RGBA8Unorm": "out-unorm", "BGRA8Unorm": "out-unorm",
            "RGB10A2Unorm": "out-unorm10"}


def expected(t, kind):
    """The one value a texel of reference intervals stores, or None (a don't-care). kind: what the intervals are:
    half / f32 / unorm (values already narrowed by the store), codes (8-bit codes), out-half / out-unorm (values the
    kernel writes, not yet stored)."""
    from fsr2_iv import store_half, unorm_codes
    out = []
    for v in t:
        if kind == "out-half":
            v = store_half(v)
        if kind in ("half", "f32", "out-half"):
            if v.lo != v.hi:
                return None
            out.append(v.lo + 0.0)
        elif kind == "unorm":
            a, b = round(v.lo * 255.0), round(v.hi * 255.0)
            if a != b:
                return None
            out.append(a / 255.0)
        elif kind == "codes":
            if v.lo != v.hi:
                return None
            out.append(v.lo / 255.0)
        elif kind in ("out-unorm", "out-unorm10"):
            n = 1023 if kind == "out-unorm10" and len(out) < 3 else 3 if kind == "out-unorm10" else 255
            a, b = unorm_codes(v, n.bit_length())
            if a != b:
                return None
            out.append(a / n)
        else:
            raise ValueError(kind)
    return tuple(out)


# ---- scenes --------------------------------------------------------------------------------------------------------

def background(sx, sy):
    """Smooth, warm: YCoCg's Co = (r - b) / 2 and Cg = (2g - r - b) / 4 stay at least 0.05 from 0 (a unorm8 colour
    read is known to within a float32 step, and a half store close to 0 is fine-grained)."""
    return (0.62 + 0.008 * sx + 0.03 * math.sin(0.7 * sy), 0.12 + 0.004 * sy + 0.015 * math.cos(0.5 * sx),
            0.15 + 0.004 * (sx + sy))


# thin features, fixed to whole render pixels (a jittered sample of pixel x lies in [x, x + 1)): (x0, x1, y0, y1, rgb)
LINES = ((4, 28, 6, 7, (0.98, 0.45, 0.20)), (25, 26, 3, 29, (0.20, 0.03, 0.02)), (3, 4, 22, 23, (0.99, 0.50, 0.25)),
         (9, 10, 28, 29, (0.97, 0.42, 0.16)), (28, 29, 15, 16, (0.99, 0.55, 0.30)), (6, 20, 25, 26, (0.22, 0.04, 0.03)))


class Scene:
    """A static background with thin features and one moving object (a rectangle with its own pattern and a line),
    sampled at a frame's jittered positions. vel: the object's motion per frame in render pixels."""

    def __init__(self, obj=(9.0, 11.0, 8.0, 7.0), vel=(1.25, 0.75), gain=1.0, obj_gain=1.0, bg=background,
                 lines=LINES, reversed_=False):
        self.obj, self.vel, self.gain, self.obj_gain, self.bg, self.lines = obj, vel, gain, obj_gain, bg, lines
        self.reversed = reversed_

    def at(self, f):
        ox, oy, w, h = self.obj
        return ox + self.vel[0] * f, oy + self.vel[1] * f, w, h

    def inside(self, f, sx, sy):
        ox, oy, w, h = self.at(f)
        return ox <= sx < ox + w and oy <= sy < oy + h

    def color(self, f, jitter):
        def col(x, y):
            sx, sy = x + 0.5 + jitter[0], y + 0.5 + jitter[1]
            if self.inside(f, sx, sy):
                ox, oy, _, _ = self.at(f)
                u, v = sx - ox, sy - oy
                if 3.0 <= v < 4.0:
                    return tuple(self.obj_gain * c for c in (0.99, 0.42, 0.12))
                return tuple(self.obj_gain * c for c in (0.95 - 0.02 * u, 0.25 + 0.02 * v, 0.10 + 0.01 * (u + v)))
            for x0, x1, y0, y1, rgb in self.lines:
                if x0 <= x < x1 and y0 <= y < y1:
                    return tuple(self.gain * c for c in rgb)
            return tuple(self.gain * c for c in self.bg(sx, sy))
        return col

    def depth(self, f, jitter):
        def d(x, y):
            sx, sy = x + 0.5 + jitter[0], y + 0.5 + jitter[1]
            v = 0.35 if self.inside(f, sx, sy) else 0.62 + 0.003 * sx + 0.002 * sy
            return 1.0 - v if self.reversed else v
        return d

    def motion(self, f, jitter, prev_jitter, res, jittered):
        """Motion vectors in pixels of their texture (the previous position minus this one), MetalFX scale 1; with
        jittered vectors, this frame's jitter minus the previous one's is added (a still point moves by it)."""
        s = 1 if res == "render" else DISPLAY[0] // RENDER[0]
        jd = ((jitter[0] - prev_jitter[0]) * s, (jitter[1] - prev_jitter[1]) * s) if jittered else (0.0, 0.0)

        def mv(x, y):
            if res == "render":
                sx, sy = x + 0.5 + jitter[0], y + 0.5 + jitter[1]
            else:
                sx, sy = (x + 0.5) / s, (y + 0.5) / s
            m = (-self.vel[0] * s, -self.vel[1] * s) if f > 0 and self.inside(f, sx, sy) else (0.0, 0.0)
            return (m[0] + jd[0], m[1] + jd[1])
        return mv


def run(c, sc, scaler, jitters, motion_res="render", jittered=False, reset_at=(), pre=None, reactive=None,
        scenes=None):
    prev = (0.0, 0.0)
    for f, j in enumerate(jitters):
        s = scenes[f] if scenes else sc
        inp = Inputs(c, scaler.color_fmt, s.color(f, j), scaler.depth_fmt, s.depth(f, j), motion_res,
                     s.motion(f, j, prev, motion_res, jittered), reactive(s, f, j) if reactive else None)
        scaler.frame(f"frame{f + 1}", inp, j, reset=f in reset_at, pre=pre[f] if pre else 1.0)
        prev = j
    return c


def fsr2_disocclusion():
    c = Case("modern_metalfx_fsr2_disocclusion", "modern", "MetalFX temporal scaler (FSR 2), 32x32 to 64x64, three "
             "frames: an object moving (1.25, 0.75) px a frame over a static background uncovers it, RGBA8Unorm "
             "colour and output, Depth32Float depth, RG16Float motion at render resolution with the jitter in it",
             w=64, h=64)
    s = Scaler(c, "RGBA8Unorm", "Depth32Float", "RGBA8Unorm", jittered=True)
    return run(c, Scene(), s, [(0.1875, -0.3125), (-0.4375, 0.1875), (0.3125, 0.4375)], jittered=True)


def fsr2_fast_motion():
    c = Case("modern_metalfx_fsr2_fast_motion", "modern", "MetalFX temporal scaler (FSR 2), 32x32 to 64x64, three "
             "frames: an object moving (5.75, -3.25) px a frame, RG16Float motion at output resolution with the "
             "jitter in it, RGBA8Unorm colour and output, R32Float depth", w=64, h=64)
    s = Scaler(c, "RGBA8Unorm", "R32Float", "RGBA8Unorm", motion_res="display", jittered=True)
    return run(c, Scene(obj=(4.0, 19.0, 9.0, 8.0), vel=(5.75, -3.25)), s,
               [(-0.125, 0.375), (0.4375, -0.1875), (-0.3125, -0.0625)], motion_res="display", jittered=True)


def fsr2_reactive():
    c = Case("modern_metalfx_fsr2_reactive", "modern", "MetalFX temporal scaler (FSR 2), 32x32 to 64x64, three "
             "frames: R8Unorm reactive mask (1 on the moving object's left half, 1/2 on a band), auto exposure, a dim "
             "scene, RGBA8Unorm colour, Depth32Float depth, BGRA8Unorm output", w=64, h=64)
    s = Scaler(c, "RGBA8Unorm", "Depth32Float", "BGRA8Unorm", auto_exposure=True)

    # the object's right half keeps its history: still pixels reproject to texel centres, where every Lanczos weight
    # is 0 or 1, so only moving content shows which Lanczos the history sample uses
    def reactive(sc, f, j):
        def r(x, y):
            sx, sy = x + 0.5 + j[0], y + 0.5 + j[1]
            if sc.inside(f, sx, sy):
                ox, _, w, _ = sc.at(f)
                return 1.0 if sx - ox < w / 2 else 0.0
            return 0.5 if 17 <= y < 19 else 0.0
        return r
    # dim: a prepared texel that can round either way (see the module notes) widens the output by a fraction of a
    # half step, which is relative, while the output's unorm steps are absolute
    return run(c, Scene(obj=(12.0, 9.0, 7.0, 9.0), vel=(-1.75, 1.25), gain=0.1, obj_gain=0.1), s,
               [(0.0625, 0.3125), (-0.375, -0.4375), (0.1875, 0.125)], reactive=reactive)


def fsr2_reset():
    c = Case("modern_metalfx_fsr2_reset", "modern", "MetalFX temporal scaler (FSR 2), 32x32 to 64x64, four frames, "
             "reset on the fourth (a new scene): R32Float reversed depth, RGBA16Float colour, RGB10A2Unorm output, "
             "RG16Float motion at render resolution with the jitter in it", w=64, h=64)
    s = Scaler(c, "RGBA16Float", "R32Float", "RGB10A2Unorm", reversed_=True, jittered=True)
    # 0.4 brightness: the output's 10-bit steps are absolute. Three frames of history go before the reset: the third
    # is the first whose history holds enough detail to show which Lanczos reprojected it
    a = Scene(obj=(7.0, 8.0, 8.0, 8.0), vel=(1.5, 1.25), gain=0.4, obj_gain=0.4, reversed_=True)

    def cut(sx, sy):
        return (0.20 + 0.004 * sy, 0.70 - 0.006 * sx + 0.02 * math.cos(0.6 * sy), 0.18 + 0.003 * sx)
    b = Scene(obj=(17.0, 5.0, 7.0, 10.0), vel=(-1.25, 0.5), gain=0.4, obj_gain=0.4, bg=cut, reversed_=True,
              lines=((2, 30, 12, 13, (0.45, 0.98, 0.20)), (14, 15, 2, 30, (0.03, 0.20, 0.02))))
    return run(c, a, s, [(0.4375, 0.1875), (-0.1875, -0.375), (0.0625, 0.3125), (0.3125, -0.4375)], jittered=True,
               reset_at=(3,), scenes=[a, a, a, b])


def fsr2_hdr():
    c = Case("modern_metalfx_fsr2_hdr", "modern", "MetalFX temporal scaler (FSR 2), 32x32 to 64x64, three frames: "
             "HDR (RGBA16Float colour: FSR 2's tonemapped accumulation) of a scene up to 6, pre-exposure 1/8, 1/8, "
             "1/16, R16Float exposure 1/2, Depth32Float depth, RG16Float motion at render resolution, RGB10A2Unorm "
             "output (in the pre-exposed range)", w=64, h=64)
    s = Scaler(c, "RGBA16Float", "Depth32Float", "RGB10A2Unorm", exposure=0.5)
    pre = [0.125, 0.125, 0.0625]
    sc = Scene(obj=(14.0, 13.0, 8.0, 6.0), vel=(-1.25, -0.75), gain=2.0, obj_gain=6.0)
    prev = (0.0, 0.0)
    for f, j in enumerate([(-0.4375, 0.3125), (0.1875, -0.0625), (-0.0625, -0.3125)]):
        col = sc.color(f, j)
        inp = Inputs(c, "RGBA16Float", lambda x, y, col=col, k=pre[f]: tuple(v * k for v in col(x, y)),
                     "Depth32Float", sc.depth(f, j), "render", sc.motion(f, j, prev, "render", False))
        s.frame(f"frame{f + 1}", inp, j, pre=pre[f])
        prev = j
    return c


MODERN_CASES = [fsr2_disocclusion, fsr2_fast_motion, fsr2_reactive, fsr2_reset, fsr2_hdr]

"""MetalFX kernels (host/metalfx/mfx_kernels.metal, mfx_fsr2.metal) against their references, on the build host's CPU.

The suite3d cases (suite/cases/modern_metalfx.py) carry pixels computed by the rational reference
(suite/metalfx_ref.py). Here the kernel file itself is compiled as C++ (metalfx_host/: a few lines of MSL in C++)
and every case's wire stream is replayed on the CPU: uploads, buffer blits and dispatches run in float32, then each
CHECK_TEX record is compared byte for byte the way mtlvk compares the GPU's readback. That proves the kernels, the
parameter blocks and the cases agree before any GPU runs them, and that the cases' rounding margins hold for float32.
The FSR 2 cases (suite/cases/modern_metalfx_fsr2.py, reference suite/fsr2_ref.py) are replayed the same way; their
interval bounds are also tested against float32 evaluations, fused and not.
No Metal toolchain needed: libraries are stubbed. Needs a C++ compiler (c++); skipped without one.
"""
import concurrent.futures
import multiprocessing
import random
import math
import os
from fractions import Fraction
from pathlib import Path
import re
import shutil
from struct import pack, unpack, unpack_from
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SUITE = HERE / "suite"
if str(SUITE) not in sys.path:
    sys.path.append(str(SUITE))

import case  # noqa: E402
import formats  # noqa: E402
import precheck  # noqa: E402
import wire  # noqa: E402
import metalfx_ref as R  # noqa: E402

KERNELS = HERE.parents[2] / "host/metalfx/mfx_kernels.metal"
FSR2_KERNELS = HERE.parents[2] / "host/metalfx/mfx_fsr2.metal"
NONE = 0xffffffff


def f32(v):
    return unpack("<f", pack("<f", v))[0]


class Driver:
    """metalfx_host/driver.cpp, built once per test run."""

    def __init__(self, cxx, tmp):
        self.tmp = Path(tmp)
        self.exe = self.tmp / "mfx_driver"
        cmd = [cxx, "-std=c++17", "-O1", "-ffp-contract=off", "-fno-fast-math", "-Wall", "-Werror",
               "-Wno-unused-function", "-I", str(HERE / "metalfx_host"), "-I", str(KERNELS.parent),
               str(HERE / "metalfx_host/driver.cpp"), "-o", str(self.exe)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise AssertionError(f"driver build failed:\n{r.stderr}")
        self.runs = 0

    def run(self, images, name, slots, params, grid, buffers=None, bslots=()):
        """images: {id: (w, h, [float4 rows of texels])}; runs one dispatch, returns the images after it. With
        buffers ({id: bytes}, bound by bslots), a MFX2 job: returns (images, buffers)."""
        ids = sorted(images)
        v2 = buffers is not None
        job = bytearray((b"MFX2" if v2 else b"MFXJ") + pack("<I", len(ids)))
        for i in ids:
            w, h, px = images[i]
            job += pack("<3I", i, w, h)
            for row in px:
                for t in row:
                    job += pack("<4f", *t)
        if v2:
            job += pack("<I", len(buffers))
            for i, data in buffers.items():
                job += pack("<2I", i, len(data)) + bytes(data)
        job += pack("<I", 1) + pack("<I", len(name)) + name.encode()
        job += pack("<I", len(slots)) + pack(f"<{len(slots)}I", *[NONE if s is None else s for s in slots])
        if v2:
            job += pack("<I", len(bslots)) + pack(f"<{len(bslots)}I", *[NONE if s is None else s for s in bslots])
        job += pack("<I", len(params)) + params + pack("<2I", *grid)
        self.runs += 1
        jp, op = self.tmp / f"job{self.runs}", self.tmp / f"out{self.runs}"
        jp.write_bytes(job)
        r = subprocess.run([str(self.exe), str(jp), str(op)], capture_output=True, text=True)
        if r.returncode:
            raise AssertionError(f"{name}: driver failed ({r.returncode}): {r.stderr}")
        out, at = op.read_bytes(), 8
        assert out[:4] == (b"MFXP" if v2 else b"MFXO")
        res = {}
        for _ in range(unpack_from("<I", out, 4)[0]):
            i, w, h = unpack_from("<3I", out, at)
            at += 12
            vals = unpack_from(f"<{w * h * 4}f", out, at)
            at += w * h * 16
            res[i] = (w, h, [[tuple(vals[(y * w + x) * 4:(y * w + x) * 4 + 4]) for x in range(w)] for y in range(h)])
        bufs = {}
        if v2:
            n, = unpack_from("<I", out, at)
            at += 4
            for _ in range(n):
                i, size = unpack_from("<2I", out, at)
                bufs[i] = out[at + 8:at + 8 + size]
                at += 8 + size
        assert at == len(out)
        jp.unlink()
        op.unlink()
        return (res, bufs) if v2 else res


def fmt_of(raw):
    for f in formats.FORMATS.values():
        if f.raw == raw:
            return f
    name = formats.DEPTH_NAME.get(raw)
    if name == "Depth32Float":
        return "Depth32Float"
    raise AssertionError(f"format {raw} not handled by the replay")


def load(fmt, data):
    """The float4 a shader read returns for one texel's bytes."""
    if fmt == "Depth32Float":
        return (unpack("<f", data)[0], 0.0, 0.0, 1.0)
    v = [0.0, 0.0, 0.0, 1.0]
    if fmt.fields is not None and fmt.kind == "unorm":
        word = int.from_bytes(data[:fmt.bits // 8], "little")
        for c, shift, width in fmt.fields:
            v["rgba".index(c)] = f32(((word >> shift) & ((1 << width) - 1)) / ((1 << width) - 1))
        return tuple(v)
    if fmt.kind == "rg11b10f":
        word = unpack("<I", data[:4])[0]
        for i, (shift, man) in enumerate(((0, 6), (11, 6), (22, 5))):
            e, m = (word >> (shift + man)) & 31, (word >> shift) & ((1 << man) - 1)
            assert e != 31, "RG11B10Float infinity or NaN"
            v[i] = m / (1 << man) * 2.0 ** -14 if e == 0 else (1 + m / (1 << man)) * 2.0 ** (e - 15)
        return tuple(v)
    at = 0
    for c in fmt.order:
        if fmt.kind == "half":
            x = unpack_from("<e", data, at)[0]
        elif fmt.kind == "float":
            x = unpack_from("<f", data, at)[0]
        elif fmt.kind == "unorm":
            x = f32(int.from_bytes(data[at:at + fmt.size], "little") / ((1 << (8 * fmt.size)) - 1))
        else:
            raise AssertionError(f"{fmt}: kind {fmt.kind} not handled by the replay")
        v["rgba".index(c)] = x
        at += fmt.size
    return tuple(v)


def pixel_size(fmt):
    return 4 if fmt == "Depth32Float" else fmt.pixel


def half_rtz(x):
    """The half a float32 written to a half-float texture becomes: AGX narrows the store toward zero (as
    metalfx_ref.quantize; struct's "e" rounds to nearest even)."""
    if abs(x) >= 65504.0:
        return math.copysign(65504.0, x)
    b = unpack("<H", pack("<e", x))[0]
    if abs(unpack("<e", pack("<H", b))[0]) > abs(x):
        b = (b & 0x8000) | ((b & 0x7fff) - 1)
    return unpack("<e", pack("<H", b))[0]


def stored(fmt, texel):
    """What a shader write leaves in the texture (store, then read back)."""
    if fmt == "Depth32Float":
        return (f32(texel[0]), 0.0, 0.0, 1.0)
    if fmt.kind == "half":
        texel = tuple(half_rtz(v) for v in texel)
    return load(fmt, formats.store(fmt, texel))


class Replay:
    """The subset of mtlvk's suite reader the MetalFX cases use, on the CPU."""

    def __init__(self, c, driver):
        self.c, self.driver = c, driver
        self.tex, self.fmt, self.buf, self.fn, self.cps = {}, {}, {}, {}, {}
        self.checked, self.failures, self.notes = [], [], []

    def run(self):
        for _, op, body in precheck.records(self.c.encode()):
            getattr(self, f"op_{op}", self.unknown(op))(body)

    def unknown(self, op):
        def fail(body):
            raise AssertionError(f"{self.c.name}: record {op} not handled by the replay")
        return fail

    # requests
    def op_7(self, body):   # QUEUE_NEW
        pass

    def op_2(self, body):   # BUF_NEW
        bid, length = unpack_from("<2Q", body)
        self.buf[bid] = bytearray(length)

    def op_12(self, body):  # BUF_WRITE
        bid, off, n = unpack_from("<3Q", body)
        self.buf[bid][off:off + n] = body[24:24 + n]

    def op_4(self, body):   # TEX_NEW
        tid, = unpack_from("<Q", body)
        ttype, raw = unpack_from("<2I", body, 8)
        w, h, d = unpack_from("<3Q", body, 16)
        assert ttype == wire.TEX_2D and d == 1, (self.c.name, ttype, d)
        self.fmt[tid] = fmt_of(raw)
        self.tex[tid] = [[(0.0, 0.0, 0.0, 0.0)] * w for _ in range(h)]

    def op_5(self, body):   # TEX_REPLACE
        tid, = unpack_from("<Q", body)
        x, y, z, w, h, d = unpack_from("<6Q", body, 8)
        level, sl = unpack_from("<2I", body, 56)
        bpr, bpi, n = unpack_from("<3Q", body, 64)
        data = body[88:88 + n]
        fmt, ps = self.fmt[tid], pixel_size(self.fmt[tid])
        assert (z, d, level, sl) == (0, 1, 0, 0)
        for j in range(h):
            for i in range(w):
                self.tex[tid][y + j][x + i] = load(fmt, data[j * bpr + i * ps:j * bpr + (i + 1) * ps])

    def op_15(self, body):  # LIB_NEW
        pass

    def op_16(self, body):  # FUNC_NEW
        fn, = unpack_from("<Q", body)
        src = self.c.functions[fn][2]
        names = re.findall(r"^// @kernel (\w+)$", src, re.M)
        assert len(names) == 1, names
        self.fn[fn] = names[0]

    def op_17(self, body):  # CPS_NEW
        pid, fn = unpack_from("<2Q", body)
        self.cps[pid] = self.fn[fn]

    def op_65537(self, body):  # P_WAIT
        pass

    def op_65541(self, body):  # P_NOTE
        self.notes.append(body.decode())

    def op_8(self, body):   # CB_COMMIT
        count, = unpack_from("<I", body, 16)
        at = 24
        pipe, slots, bslots, params = None, {}, {}, None
        for _ in range(count):
            kind, size = unpack_from("<II", body, at)
            b = body[at + 8:at + 8 + size]
            at += 8 + size
            if kind == wire.C_COPY_BT:
                bid, off, bpr, bpi = unpack_from("<4Q", b)
                w, h, d = unpack_from("<3Q", b, 32)
                tid, = unpack_from("<Q", b, 56)
                sl, level = unpack_from("<2I", b, 64)
                ox, oy, oz = unpack_from("<3Q", b, 72)
                fmt, ps = self.fmt[tid], pixel_size(self.fmt[tid])
                src = self.buf[bid]
                for j in range(h):
                    for i in range(w):
                        o = off + j * bpr + i * ps
                        self.tex[tid][oy + j][ox + i] = load(fmt, bytes(src[o:o + ps]))
            elif kind == wire.C_CS_BEGIN:
                pipe, slots, bslots, params = None, {}, {}, None
            elif kind == wire.C_CS_PIPELINE:
                pipe = self.cps[unpack_from("<Q", b)[0]]
            elif kind == wire.C_CS_TEXTURE:
                tid, = unpack_from("<Q", b)
                slots[unpack_from("<I", b, 8)[0]] = tid
            elif kind == wire.C_CS_BUFFER:
                bid, off = unpack_from("<2Q", b)
                assert off == 0, off
                bslots[unpack_from("<I", b, 16)[0]] = bid
            elif kind == wire.C_CS_BYTES:
                index, n = unpack_from("<2I", b)
                assert index == 0
                params = bytes(b[8:8 + n])
            elif kind == wire.C_CS_DISPATCH:
                mode, = unpack_from("<I", b)
                grid = unpack_from("<6Q", b, 8)
                self.dispatch(pipe, slots, params, mode, grid, bslots)
            elif kind == wire.C_CS_END:
                pass
            else:
                raise AssertionError(f"{self.c.name}: command {kind} not handled by the replay")
        assert at == len(body)

    def dispatch(self, name, slots, params, mode, grid, bslots=None):
        if name == "mfx_auto_exposure":
            assert mode == 1 and grid == (1, 1, 1, 256, 1, 1), grid
            return self.auto_exposure(slots, params)
        assert mode == 0 and grid[2] == 1, grid
        n = max(slots) + 1 if slots else 0
        ids = [slots.get(i) for i in range(n)]
        images = {t: (len(self.tex[t][0]), len(self.tex[t]), self.tex[t]) for t in ids if t is not None}
        if name.startswith("fsr2_"):
            nb = max(bslots) + 1 if bslots else 0
            bids = [bslots.get(i) for i in range(nb)]
            bufs = {b: self.buf[b] for b in bids if b is not None}
            out, bout = self.driver.run(images, name, ids, params, grid[:2], bufs, bids)
            for b, data in bout.items():
                self.buf[b][:len(data)] = data
        else:
            out = self.driver.run(images, name, ids, params, grid[:2])
        for t, (w, h, px) in out.items():
            self.tex[t] = [[stored(self.fmt[t], v) for v in row] for row in px]

    def auto_exposure(self, slots, params):
        """mfx_auto_exposure in float32, in the kernel's order: 256 strided partial sums, then the tree."""
        inW, inH, cx, cy = unpack_from("<4I", params)
        pre, = unpack_from("<f", params, 16)
        src, n = self.tex[slots[0]], inW * inH
        part = []
        for tid in range(256):
            acc = 0.0
            for k in range(tid, n, 256):
                c = src[cy + k // inW][cx + k % inW]
                luma = f32(f32(f32(f32(c[0] + f32(2.0 * c[1])) + c[2])) * 0.25)
                acc = f32(acc + max(f32(luma / pre), 0.0))
            part.append(acc)
        s = 128
        while s:
            for t in range(s):
                part[t] = f32(part[t] + part[t + s])
            s >>= 1
        e = f32(0.25 / max(f32(part[0] / f32(float(n))), f32(1.0 / 4096.0)))
        t = slots[1]
        self.tex[t][0][0] = stored(self.fmt[t], (e, 0.0, 0.0, 1.0))

    def op_65538(self, body):  # P_CHECK_TEX
        n, = unpack_from("<I", body)
        label = body[4:4 + n].decode()
        at = 4 + n
        tid, = unpack_from("<Q", body, at)
        x, y, z, w, h, d = unpack_from("<6Q", body, at + 8)
        at += 56 + 8
        bpr, bpi, length = unpack_from("<3Q", body, at)
        at += 24
        kind, chan, pixel, nfields = unpack_from("<4I", body, at)
        tol, = unpack_from("<d", body, at + 48)
        row, care = unpack_from("<2I", body, at + 56)
        at += 64
        data = body[at:at + length]
        mask = body[at + length:] if care else b"\x01" * (w * h)
        fmt = self.fmt[tid]
        assert z == 0 and d == 1 and (tol == 0.0 or fmt.kind in ("half", "float")), (label, tol)
        bad = []
        for j in range(h):
            for i in range(w):
                if not mask[j * w + i]:
                    continue
                got = formats.store(fmt, self.tex[tid][y + j][x + i])
                want = data[j * bpr + i * pixel:j * bpr + (i + 1) * pixel]
                # mtlvk compares float formats by value (-0 == 0), each channel within the check's tolerance
                if got != want and not (fmt.kind in ("half", "float") and
                                        all(g == v or abs(g - v) <= tol
                                            for g, v in zip(load(fmt, got), load(fmt, want)))):
                    bad.append((i, j, got.hex(), want.hex()))
        self.checked.append((label, sum(mask), len(bad)))
        if bad:
            self.failures.append(f"{self.c.name}/{label}: {len(bad)} wrong pixels, first {bad[:4]}")


    def op_65539(self, body):  # P_CHECK_BUF
        n, = unpack_from("<I", body)
        label = body[4:4 + n].decode()
        at = 4 + n
        bid, off, length = unpack_from("<3Q", body, at)
        at += 24
        kind, chan, pixel, nfields = unpack_from("<4I", body, at)
        tol, = unpack_from("<d", body, at + 48)
        row, care = unpack_from("<2I", body, at + 56)
        at += 64
        data = body[at:at + length]
        count = length // pixel
        mask = body[at + length:] if care else b"\x01" * count
        assert tol == 0.0 and kind == wire.UNSIGNED and len(mask) == count, (label, tol, kind)
        got = self.buf[bid][off:off + length]
        bad = [(k, got[k * pixel:(k + 1) * pixel].hex(), data[k * pixel:(k + 1) * pixel].hex())
               for k in range(count) if mask[k] and got[k * pixel:(k + 1) * pixel] != data[k * pixel:(k + 1) * pixel]]
        self.checked.append((label, sum(mask), len(bad)))
        if bad:
            self.failures.append(f"{self.c.name}/{label}: {len(bad)} wrong values, first {bad[:4]}")


class HalfStores(unittest.TestCase):
    """A float a kernel writes to a half-float texture rounds toward zero, in the reference and in the replay."""

    STEP = Fraction(1, 1024)        # one half ulp in [1, 2)

    def test_implicit_store_rounds_toward_zero(self):
        # 3/4 of the way from 1 to the next half 1 + 2^-10: nearest even would give 1 + 2^-10
        v = 1 + self.STEP * 3 / 4
        self.assertEqual(R.quantize("half", v), 1)
        self.assertEqual(R.quantize("half", -v), -1)
        self.assertEqual(R._to_half(v), 1 + self.STEP)
        self.assertEqual(half_rtz(float(v)), 1.0)
        self.assertEqual(half_rtz(-float(v)), -1.0)

    def test_a_value_just_below_a_half_is_refused(self):
        # within the band below the half 1 + 2^-10: a float32 result a few ulps low stores 1, one on it stores 1 + 2^-10
        v = 1 + self.STEP - Fraction(1, 1 << 20)
        self.assertIsNone(R.quantize("half", v))
        self.assertEqual(R._to_half(v), 1 + self.STEP)   # nearest even would have checked it
        self.assertIsNone(R.quantize("half", 1 + self.STEP))
        self.assertEqual(R.quantize("half", 1 + self.STEP, exact=True), 1 + self.STEP)
        self.assertIsNone(R.quantize("half", v, exact=True))

    def test_replay_rounds_toward_zero(self):
        # the toward-zero halves of 0.6 and 0.7 (suite/cases/colorformats.py's 0x38cc 0x3999; nearest: 0x38cd 0x399a)
        got = [unpack("<H", pack("<e", half_rtz(f32(x))))[0] for x in (0.6, 0.7, -0.6, -0.7)]
        self.assertEqual(got, [0x38cc, 0x3999, 0xb8cc, 0xb999])
        self.assertEqual(half_rtz(70000.0), 65504.0)


class JitteredMotion(unittest.TestCase):
    """MTLFXTemporalScaler.h: jitterOffsetX is "The horizontal component of the subpixel sampling coordinate you use
    to generate the color texture input" (texel i is sampled at i + 1/2 + jitter), and with jittered motion vectors
    "the scaler internally subtracts the jitter from the motion vectors". A still point at x shows at x - jitter in
    each frame's colour, so its jittered vector is (x - prevJitter) - (x - jitter) = jitter - prevJitter, and the
    scaler must reproject it as no motion."""

    N, OUT = 8, 16
    JIT, PREV = (Fraction(-3, 16), Fraction(5, 16)), (Fraction(1, 8), Fraction(-1, 16))

    def run_temporal(self, flags, mv):
        n, out = self.N, self.OUT
        color = R.Tex(n, n, [[(Fraction(x, 8), Fraction(y, 8), Fraction(x + y, 16), Fraction(1)) for x in range(n)]
                             for y in range(n)])
        depth = R.Tex(n, n, [[Fraction(1, 2)] * n for _ in range(n)])
        motion = R.Tex(n, n, [[(mv[0], mv[1], Fraction(0), Fraction(1))] * n for _ in range(n)])
        hist = R.Tex(out, out, [[(Fraction(x, 16), Fraction(y, 16), Fraction(1, 2), Fraction(1)) for x in range(out)]
                                for y in range(out)])
        dst = R.Tex(out, out, [[None] * out for _ in range(out)])
        p = dict(inW=n, inH=n, outW=out, outH=out, colorX=0, colorY=0, depthX=0, depthY=0, motionX=0, motionY=0,
                 reactX=0, reactY=0, outX=0, outY=0, flags=flags, jitterX=self.JIT[0], jitterY=self.JIT[1],
                 prevJitterX=self.PREV[0], prevJitterY=self.PREV[1], mvScaleX=1, mvScaleY=1, preExposure=1)
        R.temporal(p, color, depth, motion, None, None, hist, dst)
        return dst.px

    def test_a_still_scene_reprojects_as_no_motion(self):
        still = self.run_temporal(0, (Fraction(0), Fraction(0)))
        jittered = (self.JIT[0] - self.PREV[0], self.JIT[1] - self.PREV[1])
        self.assertEqual(self.run_temporal(R.T_JITTERED, jittered), still)
        # the other sign would move the history by twice the jitter difference
        self.assertNotEqual(self.run_temporal(R.T_JITTERED, (-jittered[0], -jittered[1])), still)

    def test_the_kernel_adds_the_jitter_difference_back(self):
        src = KERNELS.read_text()
        self.assertIn("mx = m.x * p.mvScaleX + jdx / sx;", src)
        self.assertIn("mx = (m.x * p.mvScaleX + jdx) / sx;", src)
        self.assertIn("p.prevJitterX - p.jitterX", src)


class MetalFXKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cxx = shutil.which(os.environ.get("CXX", "c++"))
        cls.tmp = tempfile.TemporaryDirectory(prefix="metalfx-")
        cls.driver = Driver(cls.cxx, cls.tmp.name) if cls.cxx else None

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        stub = mock.patch.object(case, "compile_metal", lambda source, extra=(): b"MTLB stub")
        stub.start()
        self.addCleanup(stub.stop)
        from cases import modern_metalfx
        self.m = modern_metalfx

    def test_every_entry_point_is_one_block_compiled_alone(self):
        src = KERNELS.read_text()
        names = re.findall(r"^// @kernel (\w+)$", src, re.M)
        self.assertEqual(len(names), src.count("\n// @end"))
        self.assertEqual(set(names), {"mfx_spatial_upscale", "mfx_spatial_sharpen", "mfx_temporal",
                                      "mfx_temporal_cdepth", "mfx_interpolate", "mfx_interpolate_cdepth",
                                      "mfx_denoise", "mfx_denoise_cdepth", "mfx_auto_exposure"})
        for name in names:
            one = self.m.kernel_source(name)
            self.assertEqual(one.count(" @FN@("), 1)
            self.assertEqual(re.findall(r"^// @kernel (\w+)$", one, re.M), [name])

    def test_no_swizzles_or_fast_math_in_the_kernels(self):
        """metalfx_host.h has .x .y .z .w only; the framework and the cases compile with the safe math mode."""
        src = KERNELS.read_text()
        self.assertEqual(re.findall(r"\.(?:[xyzw]{2,4}|[rgba]{2,4})\b", src), [])
        self.assertNotIn("fast::", src)
        self.assertEqual(self.m.FLAGS, ("-fno-fast-math",))

    def test_cases_replayed_on_the_cpu_match_every_checked_pixel(self):
        if not self.driver:
            self.skipTest("no C++ compiler")
        total = 0
        for make in self.m.MODERN_CASES:
            c = make()
            with self.subTest(case=c.name):
                r = Replay(c, self.driver)
                r.run()
                self.assertTrue(r.checked)
                self.assertEqual(r.failures, [])
                total += sum(n for _, n, _ in r.checked)
        self.assertGreater(total, 2000)


def _replay_fsr2(name, exe):
    """One FSR 2 case built and replayed (in a worker process: the interval reference takes minutes a case)."""
    stub = mock.patch.object(case, "compile_metal", lambda source, extra=(): b"MTLB stub")
    stub.start()
    from cases import modern_metalfx_fsr2 as M
    make = next(f for f in M.MODERN_CASES if f.__name__ == name)
    c = make()
    drv = Driver.__new__(Driver)
    # Its own directory: the processes number their files alike.
    drv.tmp, drv.exe, drv.runs = Path(tempfile.mkdtemp(dir=Path(exe).parent)), Path(exe), 0
    r = Replay(c, drv)
    r.run()
    return c.name, r.checked, r.failures, c._fsr2.dont_care


class Fsr2Kernels(unittest.TestCase):
    NAMES = {"fsr2_clear", "fsr2_clear_depth", "fsr2_pyramid", "fsr2_reconstruct", "fsr2_reconstruct_cdepth",
             "fsr2_depth_clip", "fsr2_lock", "fsr2_accumulate"}

    def test_every_entry_point_is_one_block_compiled_alone(self):
        from cases.modern_metalfx import kernel_source
        src = FSR2_KERNELS.read_text()
        names = re.findall(r"^// @kernel (\w+)$", src, re.M)
        self.assertEqual(len(names), src.count("\n// @end"))
        self.assertEqual(set(names), self.NAMES)
        for name in names:
            one = kernel_source(name, FSR2_KERNELS)
            self.assertEqual(one.count(" @FN@("), 1)
            self.assertEqual(re.findall(r"^// @kernel (\w+)$", one, re.M), [name])

    def test_no_swizzles_or_fast_math(self):
        src = FSR2_KERNELS.read_text()
        self.assertEqual(re.findall(r"\.(?:[xyzw]{2,4}|[rgba]{2,4})\b", src), [])
        self.assertNotIn("fast::", src)

    def test_the_port_carries_fsr2s_notice(self):
        """Every file derived from FSR 2: the port, the reference, the frame setup and its repeat in the cases."""
        files = (FSR2_KERNELS, SUITE / "fsr2_ref.py", FSR2_KERNELS.parent / "MetalFX.m",
                 SUITE / "cases/modern_metalfx_fsr2.py")
        for text in (f.read_text() for f in files):
            self.assertIn("1680d1edd5c034f88ebbbb793d8b88f8842cf804", text)
            self.assertIn("Copyright (c) 2022-2023 Advanced Micro Devices, Inc. All rights reserved.", text)
            self.assertIn("THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR", text)

    def test_cases_replayed_on_the_cpu_match_every_checked_value(self):
        """Every case, built from the interval reference, replayed on the CPU in float32: no wrong value, and at most
        1% don't-cares in any check (the cases refuse to build otherwise)."""
        cxx = shutil.which(os.environ.get("CXX", "c++"))
        if not cxx:
            self.skipTest("no C++ compiler")
        stub = mock.patch.object(case, "compile_metal", lambda source, extra=(): b"MTLB stub")
        stub.start()
        self.addCleanup(stub.stop)
        from cases import modern_metalfx_fsr2 as M
        with tempfile.TemporaryDirectory(prefix="metalfx-fsr2-") as tmp:
            exe = str(Driver(cxx, tmp).exe)
            names = [f.__name__ for f in M.MODERN_CASES]
            ctx = multiprocessing.get_context("fork")
            with concurrent.futures.ProcessPoolExecutor(len(names), mp_context=ctx) as pool:
                results = list(pool.map(_replay_fsr2, names, [exe] * len(names)))
        self.assertEqual(len(results), 5)
        for name, checked, failures, dont_care in results:
            with self.subTest(case=name):
                self.assertEqual(failures, [])
                self.assertEqual(sum(b for _, _, b in checked), 0)
                self.assertGreater(sum(n for _, n, _ in checked), 40000)
                for label, dc, n in dont_care:
                    if "(not checked)" not in label:
                        self.assertLessEqual(dc, M.MAX_DONT_CARE * n, label)


class Fsr2Intervals(unittest.TestCase):
    """The reference's whole-expression bounds hold for float32 evaluations at random points of random boxes, with
    and without fused multiply-adds. (Not a proof: each bound's docstring has the argument; this catches slips.)"""

    @staticmethod
    def pick(rng, v):
        return f32(rng.uniform(v.lo, v.hi)) if rng.random() < 0.8 else rng.choice([v.lo, v.hi])

    @staticmethod
    def box(rng, scale, width):
        from fsr2_iv import I
        c = f32(rng.uniform(-0.2, 1.0) * scale)
        return I(c, f32(c + rng.uniform(0.0, width) * scale))

    def test_weighted_mean(self):
        from fsr2_iv import I, v_wmean
        rng = random.Random(7)
        for _ in range(300):
            n = rng.choice([4, 9, 16])
            ws = []
            for _ in range(n):
                w = f32(rng.uniform(-0.1, 1.0))
                ws.append(I(w, f32(w + rng.choice([0.0, 1e-6, 1e-3]))))
            cs = [self.box(rng, rng.choice([1.0, 0.01]), rng.choice([0.0, 1e-5, 1e-2])) for _ in range(n)]
            b = v_wmean(ws, cs)
            if b is None:
                continue
            for _ in range(20):
                w = [self.pick(rng, v) for v in ws]
                c = [self.pick(rng, v) for v in cs]
                fused = rng.random() < 0.5
                num = den = 0.0
                for wi, ci in zip(w, c):
                    num = f32(wi * ci + num) if fused else f32(f32(wi * ci) + num)
                    den = f32(den + wi)
                m = f32(num / den)
                self.assertTrue(b.lo <= m <= b.hi, (m, b))

    def test_ycocg_round_trips_and_tonemaps(self):
        import fsr2_ref as F
        from fsr2_iv import I
        rng = random.Random(11)
        eps = f32(1.0 / 65504.0)

        def ycc(r, g, b, fused):
            if fused:
                return (f32(f32(0.25 * r + f32(0.5 * g)) + f32(0.25 * b)), f32(f32(0.5 * r) - f32(0.5 * b)),
                        f32(f32(-0.25 * r + f32(0.5 * g)) - f32(0.25 * b)))
            return (f32(f32(f32(0.25 * r) + f32(0.5 * g)) + f32(0.25 * b)), f32(f32(0.5 * r) - f32(0.5 * b)),
                    f32(f32(f32(-0.25 * r) + f32(0.5 * g)) - f32(0.25 * b)))

        def rgb(y, co, cg):
            return f32(f32(y + co) - cg), f32(y + cg), f32(f32(y - co) - cg)

        def tonemap(c, inverse):
            m = max(c[0], max(c[1], c[2]))
            d = max(eps, f32(1.0 - m)) if inverse else f32(max(0.0, m) + 1.0)
            return tuple(f32(v / d) for v in c)

        def lerp(x, y, t, fused):
            d = f32(y - x)
            return f32(d * t + x) if fused else f32(x + f32(d * t))

        for trial in range(1500):
            hdr = trial % 2 == 0
            scale = rng.choice([1.0, 4.0, 0.01])
            width = rng.choice([0.0, 0.0, 1e-7, 1e-6, 1e-4, 1e-2])
            H = tuple(self.box(rng, scale, width) for _ in range(3))
            U = tuple(self.box(rng, scale, width) for _ in range(3))
            t0 = f32(rng.uniform(0.0, 1.0))
            T = I(t0, f32(min(1.0, t0 + rng.uniform(0.0, width))))
            hy, uy = F.ycc_from_rgb(H), F.ycc_from_rgb(U)
            if hdr:
                hy = F.ycc_from_rgb(F.tonemap_rgb(F.ycc_to_rgb(hy)))
                uy = F.ycc_from_rgb(F.tonemap_rgb(F.ycc_to_rgb(uy)))
            out = F.ycc_to_rgb(F.ycc_lerp(hy, uy, T))
            if hdr:
                out = F.tonemap_rgb(out, inverse=True)
            for _ in range(30):
                fused = rng.random() < 0.5
                h = ycc(*[self.pick(rng, v) for v in H], fused)
                u = ycc(*[self.pick(rng, v) for v in U], fused)
                t = self.pick(rng, T)
                if hdr:
                    h = ycc(*tonemap(rgb(*h), False), fused)
                    u = ycc(*tonemap(rgb(*u), False), fused)
                o = rgb(*[lerp(h[k], u[k], t, fused) for k in range(3)])
                if hdr:
                    o = tonemap(o, True)
                for k in range(3):
                    self.assertTrue(out[k].lo <= o[k] <= out[k].hi, (hdr, k, o[k], out[k]))


if __name__ == "__main__":
    unittest.main()

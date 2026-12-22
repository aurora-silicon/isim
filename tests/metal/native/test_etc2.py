"""ETC2/EAC passthrough: the suite's block codec (suite/etc2.py), libsimshim's passthrough rule
(host/simshim/compat/simshim_etc.h), its hook and its ask (simshim.c shim_etc_*), and the FMT_HOLDS request number
on both ends of the wire.

The codec is checked against itself (every encoder decodes in the mode it names; the hand-made blocks reach every
mode) and against Metal on Apple hardware: metal2vulkan's conformance recordings hold what an Apple M3 Max under
macOS 27.0.1 answered for 16x16 textures of seeded blocks in every ETC2 and EAC format (external/metal2vulkan/crates/
metal2vulkan-conformance/recordings/<format>.json, read() of each texel as float4). They are measured behaviour, not
tables: the suite's expected 11-bit values (c / 2047, c / 1023 signed, correctly rounded to float) are the decoder's,
which matches them texel for texel. They also show why a texture the host holds is better kept as blocks than
decoded: MTLSimDriver decodes R11/RG11 into R16/RG16, which no 16-bit code reads back as c / 2047."""
import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(HERE, "suite"))
import etc2  # noqa: E402

REC = os.path.join(ROOT, "external", "metal2vulkan", "crates", "metal2vulkan-conformance", "recordings")
# metal2vulkan's etc_textures case order: a format's seeded round uses seed 0xe7c20000 + 0x10 * place
ORDER = [("etc2-rgb8", etc2.ETC2_RGB8), ("etc2-rgb8-srgb", etc2.ETC2_RGB8_SRGB), ("etc2-rgb8a1", etc2.ETC2_RGB8A1),
         ("etc2-rgb8a1-srgb", etc2.ETC2_RGB8A1_SRGB), ("eac-rgba8", etc2.EAC_RGBA8),
         ("eac-rgba8-srgb", etc2.EAC_RGBA8_SRGB), ("eac-r11-unorm", etc2.EAC_R11_UNORM),
         ("eac-r11-snorm", etc2.EAC_R11_SNORM), ("eac-rg11-unorm", etc2.EAC_RG11_UNORM),
         ("eac-rg11-snorm", etc2.EAC_RG11_SNORM)]


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def recorded(name):
    """{round name: [16 x 16 float4 texels, row-major]} of the M3 Max answer, or None without the recording."""
    path = os.path.join(REC, name + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rec = json.load(f)
    answer = [a for a in rec["answers"] if a["key"]["chip"].startswith("apple-")][0]
    root = answer["outcomes"][0]["transcript"]["root"]
    out = {}
    for child in root["children"]:
        if child["name"] in ("zero-blocks", "seeded-blocks"):
            tex = [c for c in child["children"] if c["name"] == "texels"][0]
            raw = base64.b64decode(tex["observed"]["value"]["bytes"])
            out[child["name"]] = [struct.unpack_from("<4f", raw, 16 * i) for i in range(256)]
    return out


def rounds(place, fmt):
    bb = etc2.block_bytes(fmt)
    return {"zero-blocks": bytes(16 * bb), "seeded-blocks": etc2.xorshift_blocks(0xE7C20000 + 0x10 * place, 16, bb)}


def srgb_to_linear(c):
    v = c / 255
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


class Codec(unittest.TestCase):
    def test_encoders_name_their_mode(self):
        # each encoder raises if its block decodes in another mode; these reach the modes from both sides
        self.assertEqual(etc2.rgb_mode(etc2.t_mode((0, 0, 0), (15, 15, 15), 0, [0] * 16)), "T")
        self.assertEqual(etc2.rgb_mode(etc2.h_mode((15, 15, 15), (0, 0, 0), 3, [0] * 16)), "H")
        self.assertEqual(etc2.rgb_mode(etc2.planar((63, 127, 63), (0, 0, 0), (0, 0, 0))), "planar")
        self.assertEqual(etc2.rgb_mode(etc2.differential((0, 0, 0), (3, 3, 3), 0, 0, 0, [0] * 16)), "differential")

    def test_hand_made_blocks_cover_every_mode(self):
        want = {
            etc2.ETC2_RGB8: {"individual", "differential", "T", "H", "planar"},
            etc2.ETC2_RGB8A1: {"differential+opaque", "differential+punch", "T+opaque", "T+punch", "H+opaque",
                               "H+punch", "planar+opaque", "planar+punch"},
            etc2.EAC_RGBA8: {"individual", "differential", "T", "H", "planar"} | {f"eac-m{m}" for m in range(16)},
            etc2.EAC_R11_UNORM: {f"eac-m{m}" for m in range(16)},
            etc2.EAC_RG11_SNORM: {f"eac-m{m}" for m in range(16)},
        }
        for fmt, modes in want.items():
            blocks = etc2.mode_blocks(fmt)
            self.assertEqual(len(blocks), 16)
            self.assertTrue(modes <= etc2.modes_covered(fmt, blocks), (etc2.NAMES[fmt], modes - etc2.modes_covered(fmt, blocks)))

    def test_punch_through_is_transparent_black(self):
        blk = etc2.differential((20, 10, 3), (-3, 2, 3), 2, 4, 0, [2] * 8 + [1] * 8, flag=0, punch=True)
        tex = etc2.decode_block(etc2.ETC2_RGB8A1, blk)
        self.assertEqual(tex[:8], [(0, 0, 0, 0)] * 8)
        self.assertTrue(all(t[3] == 255 for t in tex[8:]))
        # opaque flag set: index 2 is -a, every texel opaque
        blk = etc2.differential((20, 10, 3), (-3, 2, 3), 2, 4, 0, [2] * 16, flag=1, punch=True)
        self.assertTrue(all(t[3] == 255 for t in etc2.decode_block(etc2.ETC2_RGB8A1, blk)))

    def test_eac_multiplier_zero(self):
        # m = 0: the modifier itself, no x8; alpha: base for every index
        blk = etc2.eac(100, 0, 0, list(range(8)) * 2)
        self.assertEqual(etc2.decode_eac11(blk, False)[:8], [100 * 8 + 4 + m for m in etc2.EAC_MODIFIERS[0]])
        self.assertEqual(etc2.decode_eac_alpha(blk), [100] * 16)
        # signed: base -128 reads as -127
        self.assertEqual(etc2.decode_eac11(etc2.eac(128, 1, 0, [7] * 16), True)[0], -127 * 8 + 14 * 8)

    def test_partial_levels(self):
        data = etc2.xorshift_blocks(7, 6, 8)
        full = etc2.decode(etc2.ETC2_RGB8, data, 12, 8)
        part = etc2.decode(etc2.ETC2_RGB8, data, 10, 6)
        self.assertEqual(part, [full[y * 12 + x] for y in range(6) for x in range(10)])
        self.assertEqual(len(etc2.decode(etc2.ETC2_RGB8, data[:8], 1, 1)), 1)


@unittest.skipUnless(os.path.isdir(REC), "no metal2vulkan recordings")
class AgainstAppleHardware(unittest.TestCase):
    """The decoder against the M3 Max's answers (every texel of both rounds of every format)."""

    def test_recordings_are_an_m3_max_under_macos_27_0_1(self):
        # what the module docstring, simshim_etc.h and the suite's textures_etc2 say they are
        for name, _ in ORDER:
            path = os.path.join(REC, name + ".json")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                keys = [a["key"] for a in json.load(f)["answers"] if a["key"]["chip"].startswith("apple-")]
            self.assertEqual([(k["chip"], k["os_version"]) for k in keys], [("apple-m3-max", "27.0.1")], name)

    def check(self, name, fmt, place):
        rec = recorded(name)
        if rec is None:
            self.skipTest(f"no recording {name}")
        for rnd, data in rounds(place, fmt).items():
            got = rec[rnd]
            want = etc2.decode(fmt, data, 16, 16)
            for i, (t, g) in enumerate(zip(want, got)):
                at = f"{name} {rnd} texel ({i % 16},{i // 16})"
                if fmt in etc2.ELEVEN_BIT:
                    div = 1023 if fmt in (etc2.EAC_R11_SNORM, etc2.EAC_RG11_SNORM) else 2047
                    vals = list(t) + [0] * (2 - len(t))
                    # the hardware reads c / 2047 (c / 1023), correctly rounded to float
                    for ch in range(len(t)):
                        self.assertEqual(g[ch], f32(vals[ch] / div), at)
                    self.assertEqual(g[3], 1.0, at)
                    continue
                srgb = fmt in etc2.SRGB
                for ch in range(4):
                    if srgb and ch < 3:
                        self.assertAlmostEqual(g[ch], srgb_to_linear(t[ch]), delta=2e-3, msg=at)
                    else:
                        self.assertEqual(round(g[ch] * 255), t[ch], at)

    def test_every_format(self):
        for place, (name, fmt) in enumerate(ORDER):
            with self.subTest(name):
                self.check(name, fmt, place)

    def test_eleven_bit_values_are_not_sixteen_bit_codes(self):
        # MTLSimDriver decodes EAC R11/RG11 into R16/RG16 (Unorm or Snorm) textures: a read returns k / 65535
        # (k / 32767) for the stored code k. The hardware's c / 2047 (c / 1023) equals such a value for c = 0 and
        # the extremes only (2047 and 65535 are coprime, as are 1023 and 32767): the decode path cannot read what an
        # Apple GPU reads, and the blocks kept on the host can.
        for div, wide in ((2047, 65535), (1023, 32767)):
            same = [c for c in range(div + 1) if f32(c / div) == f32(round(c * wide / div) / wide)]
            self.assertLess(len(same), div // 4, (div, len(same)))
            self.assertIn(0, same)
            self.assertIn(div, same)


SIMSHIM = os.path.join(ROOT, "host", "simshim", "compat")
METALHOSTD = os.path.join(ROOT, "host", "metalhostd")
MTLVK = os.path.join(ROOT, "linux", "mtlvk", "src")
ETC_EAC = [170, 172, 174, 176, 178, 179, 180, 181, 182, 183]
BC = [130, 131, 132, 133, 134, 135, 140, 141, 142, 143, 150, 151, 152, 153]
DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include "simshim_etc.h"
int main(int argc, char** argv)
{
	if (argv[1][0] == 'u') {   /* the usage each Metal usage is asked and kept under */
		for (int i = 2; i < argc; i++)
			printf("%#llx\n", (unsigned long long) shim_etc_usage(strtoull(argv[i], NULL, 0)));
		return 0;
	}
	if (argv[1][0] == 'k') {   /* keys: format usage type options */
		printf("%#llx\n", (unsigned long long) shim_etc_key(strtoull(argv[2], NULL, 0), strtoull(argv[3], NULL, 0),
			strtoull(argv[4], NULL, 0), strtoull(argv[5], NULL, 0)));
		return 0;
	}
	if (argv[1][0] == 'b') {   /* bytes of a block of each format */
		for (int i = 2; i < argc; i++)
			printf("%llu\n", (unsigned long long) shim_etc_block_bytes(strtoull(argv[i], NULL, 0)));
		return 0;
	}
	if (argv[1][0] == 'r') {   /* what MTLSimDriver's copy takes: bytesPerRow bytesPerImage height depth */
		printf("%llu\n", (unsigned long long) shim_etc_copied_bytes(strtoull(argv[2], NULL, 0), strtoull(argv[3], NULL, 0),
			strtoull(argv[4], NULL, 0), strtoull(argv[5], NULL, 0)));
		return 0;
	}
	if (argv[1][0] == 'c') {   /* the bytes a copy of blocks writes: format bytesPerRow bytesPerImage width height depth */
		uint64_t a[6];
		for (int i = 0; i < 6; i++)
			a[i] = strtoull(argv[i + 2], NULL, 0);
		static uint8_t to[4096], from[4096];
		memset(from, 1, sizeof from);
		shim_etc_copy_blocks(to, from, a[0], a[1], a[2], a[3], a[4], a[5]);
		for (int i = 0; i < 4096; i++)
			if (to[i])
				printf("%d\n", i);
		return 0;
	}
	if (argv[1][0] == 'B') {   /* the BC formats */
		for (uint64_t f = 0; f < 2048; f++)
			if (shim_bc(f))
				printf("%d\n", (int) f);
		return 0;
	}
	int holds = atoi(argv[1]);
	for (uint64_t f = 0; f < 600; f++) {
		uint64_t table = f == 7 ? 7 : f + 1000;   /* a table answer distinct from the format */
		uint64_t r = shim_etc_host_format(f, table, holds);
		if (r != table)
			printf("%llu\n", (unsigned long long) r);
	}
	return 0;
}
"""


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class PassthroughRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        src, cls.exe = os.path.join(cls.dir.name, "t.c"), os.path.join(cls.dir.name, "t")
        with open(src, "w") as f:
            f.write(DRIVER)
        subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", SIMSHIM, "-o", cls.exe, src], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def run_driver(self, *args):
        out = subprocess.run([self.exe, *map(str, args)], check=True, capture_output=True, text=True).stdout
        return [int(x, 0) for x in out.split()]

    def test_held_etc2_and_eac_formats_keep_their_own(self):
        # all ten ETC2 and EAC formats where the host holds the descriptor; every other table answer (PVRTC, ASTC,
        # the XR formats, anything else) stands whatever the host says
        self.assertEqual(self.run_driver(1), ETC_EAC)

    def test_unheld_formats_keep_the_table(self):
        self.assertEqual(self.run_driver(0), [])

    def test_usages_asked(self):
        # read, write, render target, pixel format view and atomics go to the host as they are; unknown (0) is every
        # usage and BlockWritesOnly (0x10000) a write, as metal2vulkan takes them; nothing else changes an answer
        self.assertEqual(self.run_driver("u", 0x1, 0x11, 0x3, 0x5, 0x0, 0x10001, 0x21, 0x101),
                         [0x1, 0x11, 0x3, 0x5, 0x17, 0x3, 0x21, 0x1])

    def test_block_bytes(self):
        # EAC R11, ETC2 RGB8 / RGB8A1, BC1 and BC4 blocks are 8 bytes, EAC RG11, EAC RGBA8 and the other BC ones 16
        self.assertEqual(self.run_driver("b", *ETC_EAC), [8, 8, 16, 16, 16, 16, 8, 8, 8, 8])
        self.assertEqual(self.run_driver("B"), BC)
        self.assertEqual(self.run_driver("b", *BC), [8, 8, 16, 16, 16, 16, 8, 8, 16, 16, 16, 16, 16, 16])

    def test_the_client_copies_a_row_of_bytes_per_row_of_texels(self):
        # what MTLSimDriver's getBytes wrote on x86_64 (bytesPerRow, bytesPerImage, height, depth). ETC2 and EAC, guard bytes
        # after the caller's buffer: 16x16 EAC_RGBA8 levels, 16x16 EAC_R11Unorm level 0, 10x6 EAC_R11Unorm levels and
        # EAC_RG11 level 0: the caller's bytes plus what was written past them
        for bpr, height, written in ((64, 16, 256 + 768), (32, 8, 64 + 192), (16, 4, 16 + 48), (16, 2, 16 + 48),
                                     (16, 1, 16 + 48), (32, 16, 128 + 384), (24, 6, 48 + 144), (16, 3, 16 + 48),
                                     (8, 1, 8 + 24), (48, 6, 96 + 288)):
            self.assertEqual(self.run_driver("r", bpr, 0, height, 1), [written], (bpr, height))
        # BC1, rows of bytesPerRow written into a filled buffer: 32x32, with padding between the rows, its parts of 8x12,
        # 32x4 and 4x4, levels of 16x16 and 2x2, 30x26, a slice of an array and a cube's face (with bytesPerImage and
        # without), a 16x16x4 texture and its part of 8x8x2
        for bpr, bpi, height, depth, rows in ((64, 0, 32, 1, 32), (80, 0, 32, 1, 32), (32, 0, 12, 1, 12), (64, 0, 4, 1, 4),
                                              (8, 0, 4, 1, 4), (32, 0, 16, 1, 16), (8, 0, 2, 1, 4), (64, 0, 26, 1, 28),
                                              (32, 128, 16, 1, 16), (32, 128, 16, 4, 28), (16, 32, 8, 2, 10)):
            self.assertEqual(self.run_driver("r", bpr, bpi, height, depth), [bpr * rows], (bpr, bpi, height, depth))
        # no scratch is made for a size that does not fit
        for shape in ((1 << 62, 0, 16, 1), (64, 1 << 63, 16, 3), (64, 256, 16, 0)):
            self.assertEqual(self.run_driver("r", *shape), [0], shape)

    def test_the_caller_gets_its_blocks_and_nothing_between_them(self):
        # rows of blocks bytesPerRow apart and planes bytesPerImage apart, each only as wide as the region
        for fmt, bpr, bpi, w, h, d, spans in (
                (178, 64, 0, 16, 16, 1, [(0, 256)]), (178, 16, 0, 2, 2, 1, [(0, 16)]), (170, 24, 0, 10, 6, 1, [(0, 48)]),
                (170, 40, 0, 10, 6, 1, [(0, 24), (40, 64)]), (180, 8, 0, 1, 1, 1, [(0, 8)]),
                (130, 32, 0, 8, 12, 1, [(0, 16), (32, 48), (64, 80)]), (134, 64, 0, 8, 8, 1, [(0, 32), (64, 96)]),
                (130, 24, 100, 8, 8, 2, [(0, 16), (24, 40), (100, 116), (124, 140)])):
            self.assertEqual(self.run_driver("c", fmt, bpr, bpi, w, h, d), [i for a, b in spans for i in range(a, b)],
                             (fmt, bpr, bpi, w, h, d))

    def test_one_key_for_one_kind_of_descriptor(self):
        # heapTextureSizeAndAlign and the heap's texture of one descriptor ask under the same key; another usage,
        # type or storage mode is another key (the cpu cache mode and hazard tracking bits are not)
        k = self.run_driver("k", 180, 0x1, 2, 0x20)[0]
        self.assertEqual(self.run_driver("k", 180, 0x101, 2, 0x20 | 0x1 | 0x100)[0], k)
        for other in ((181, 0x1, 2, 0x20), (180, 0x3, 2, 0x20), (180, 0x1, 3, 0x20), (180, 0x1, 2, 0x0)):
            self.assertNotEqual(self.run_driver("k", *other)[0], k, other)


def source(*parts):
    with open(os.path.join(*parts)) as f:
        return f.read()


def hooks_module():
    sys.path.insert(0, HERE)
    import test_simshim_hooks as hooks
    return hooks


class Hook(unittest.TestCase):
    """The hook goes in from dyld's add-image callback and again after each dlopen (test_simshim_hooks checks the
    retry for every MTLSim* hook); it installs once, checks every method's signature first, and goes in last."""

    def setUp(self):
        self.src = {"simshim.c": source(SIMSHIM, "simshim.c")}
        self.hooks = hooks_module()

    def body(self, fn):
        return self.hooks.body(self.src, fn)

    def test_installs_once_with_a_checked_signature(self):
        body = self.body("shim_etc_added")
        self.assertRegex(body, r"__atomic_exchange_n\(&shim_etc_done, ")
        self.assertIn('objc_getClass("MTLSimTexture")', body)
        self.assertIn("shim_etc_added", self.hooks.after_dlopen(self.src))
        self.assertIn('"Q24@0:8Q16"', self.body("shim_etc_install"))

    def test_wrappers_cover_creation_heap_sizing_and_views(self):
        body = self.body("shim_etc_install")
        for sel in ("newTextureWithDescriptor:", "heapTextureSizeAndAlignWithDescriptor:",
                    "newTextureWithDescriptor:offset:", "newTextureViewWithPixelFormat:",
                    "newTextureViewWithPixelFormat:textureType:levels:slices:",
                    "newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:"):
            self.assertIn(f'"{sel}"', body)
        # the hook last, after every wrapper
        self.assertGreater(body.index("method_setImplementation(fmt,"), body.rindex("shim_etc_put("))

    def test_blocks_go_through_a_scratch(self):
        # MTLSimDriver's getBytes and replaceRegion: of a texture whose blocks it copies as they are (every BC one, and an ETC2
        # or EAC one whose decompressedPixelFormat is its pixelFormat) take bytesPerRow for every row of texels, past the
        # caller's bytes (measured on x86_64): the wrappers give it a scratch of that size with guard bytes after it, and
        # copy the region's blocks. The four-argument getBytes reaches its wrapper through shim_getbytes4, whose
        # prototype check the install repeats
        install = self.body("shim_etc_install")
        for sel in ("getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                    "getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:",
                    "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
                    "replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:"):
            self.assertIn(f'"{sel}"', install)
        for fn in ("getbytes", "replace4", "replace6"):
            self.assertLess(install.index(f"shim_etc_{fn}_orig ="), install.index(f"(IMP) shim_etc_{fn})"))
            self.assertIn("free(scratch);", self.body(f"shim_etc_{fn}"))
        self.assertIn("shim_getbytes6_sel", self.body("shim_getbytes4"))
        self.assertIn("shim_bc(pf) || (shim_etc_passes(pf) && shim_etc_u64(self, shim_etc_sel_dpf) == pf)",
                      self.body("shim_etc_blocks"))
        scratch = self.body("shim_etc_scratch")
        self.assertLess(scratch.index("shim_etc_copied_bytes(bpr, bpi, size[1], size[2])"),
                        scratch.index("calloc(1, *n + SHIM_ETC_GUARD)"))
        body = self.body("shim_etc_getbytes")
        order = [body.index(w) for w in (
            "if (!shim_etc_blocks(self, pf))", "shim_etc_scratch(", "if (!scratch)\n\t\treturn;",
            "shim_etc_getbytes_orig(self, sel, scratch, bpr, bpi, region, level, slice)", "!= 0xa5", "if (past)",
            "else\n\t\tshim_etc_copy_blocks(bytes, scratch,", "free(scratch);")]
        self.assertEqual(order, sorted(order))
        helper = self.body("shim_etc_replace_scratch")
        self.assertLess(helper.index("shim_etc_scratch("), helper.index("shim_etc_copy_blocks(scratch, bytes,"))
        for n in ("4", "6"):
            body = self.body(f"shim_etc_replace{n}")
            self.assertLess(body.index("shim_etc_replace_scratch(self, bytes,"), body.index("if (!blocks)"))
            self.assertIn(f"shim_etc_replace{n}_orig(self, sel, region, level,", body[body.index("if (scratch)"):])

    def test_the_host_decides_with_no_identity_test(self):
        # the frontier's rule: passthrough where the device holds the format, decided by the host's Vulkan queries;
        # no native-build, chip, driver or profile test here
        for fn in ("shim_etc_format", "shim_etc_holds", "shim_etc_ask", "shim_etc_deliver", "shim_etc_added", "shim_etc_install",
                   "shim_etc_blocks", "shim_etc_scratch", "shim_etc_getbytes", "shim_etc_replace_scratch",
                   "shim_etc_replace4", "shim_etc_replace6"):
            body = self.body(fn)
            for word in ("shim_bw_native", "profile", "getenv", "chip", "Borealis", "llvmpipe"):
                self.assertNotIn(word, body, (fn, word))
        self.assertIn("shim_etc_holds(format, table, c->desc)", self.body("shim_etc_format"))

    def test_a_view_takes_its_textures_answer(self):
        body = self.body("shim_etc_format")
        self.assertIn("shim_etc_u64(c->texture, shim_etc_sel_dpf) == shim_etc_u64(c->texture, shim_etc_sel_pf)", body)
        self.assertIn("simshim does not wrap", body)   # a caller no wrapper covers: the table, with a line

    def test_asks_metalhostd_by_mtlsimdrivers_names_with_a_bound(self):
        ask, send, deliver = self.body("shim_etc_ask"), self.body("shim_etc_send"), self.body("shim_etc_deliver")
        own, generic = deliver.index('"com.apple.metal.simulator.%s", getprogname()'), deliver.index('"com.apple.metal.simulator" }')
        self.assertLess(own, generic)
        self.assertIn('"x86simFormatHolds"', ask)
        self.assertIn("5 * NSEC_PER_SEC", send)
        self.assertIn("XPC_TYPE_ERROR", send)
        # a reply that comes too late must not answer the next ask
        self.assertIn("shim_etc_late = true;", send)
        self.assertLess(deliver.index("if (shim_etc_late)"), deliver.index("shim_etc_send("))
        # one ask a key, and none after a failed one
        holds = self.body("shim_etc_holds")
        self.assertIn("shim_etc_unanswered ? -1 : shim_etc_ask(", holds)

    def test_only_the_ios_build_asks(self):
        # a gate on where the question can go, set at compile time: metalhostd's guard, which answers it, is measured
        # on iOS only (on tvOS and watchOS MTLSimImplementation is in the shared cache, where the guard's rebind finds
        # nothing, and MTLSimImplementation takes the question for an init); other builds keep the table, with a line
        src = self.src["simshim.c"]
        self.assertIn("#if TARGET_OS_IOS && !TARGET_OS_TV && !TARGET_OS_WATCH && !TARGET_OS_VISION\n"
                      "#define SHIM_ETC_ASKS 1\n#else\n#define SHIM_ETC_ASKS 0\n#endif\n", src)
        for fn in ("static int shim_etc_send(", "static int shim_etc_deliver(", "static int shim_etc_ask(", "static xpc_connection_t shim_etc_conn;"):
            at = src.index(fn)
            opened, closed = src.rindex("#if SHIM_ETC_ASKS\n", 0, at), src.rindex("#endif", 0, at)
            self.assertGreater(opened, closed, fn)
        holds = self.body("shim_etc_holds")
        asks, other, end = holds.index("#if SHIM_ETC_ASKS"), holds.index("#else"), holds.index("#endif")
        self.assertLess(asks, holds.index("shim_etc_ask("))
        self.assertLess(holds.index("shim_etc_ask("), other)
        self.assertIn("not asked on this platform", holds[other:end])
        self.assertIn("!shim_etc_unanswered", holds[other:end])   # one line a process


class Wire(unittest.TestCase):
    """FMT_HOLDS (130) and its HELLO bit (0x10, mtl4ml's in modern's WIRE-NUMBERS) the same at both ends, and
    metalhostd's guard answering the ask before MTLSimImplementation sees it."""

    def test_request_and_feature_numbers_match(self):
        proto = source(MTLVK, "proto.rs")
        self.assertRegex(proto, r"pub const FMT_HOLDS: u32 = 130;")
        self.assertRegex(proto, r"pub const FEATURE_FMT_HOLDS: u32 = 0x10;")
        vk = source(METALHOSTD, "vkmtl_proto.h")
        self.assertRegex(vk, r"VKMTL_FMT_HOLDS = 130,")
        self.assertRegex(vk, r"#define VKMTL_FEATURE_FMT_HOLDS 0x10u")
        self.assertIn("FEATURE_FMT_HOLDS", source(MTLVK, "conn.rs"))

    def test_metalhostd_asks_only_an_mtlvk_that_offered_it(self):
        vkmtl = source(METALHOSTD, "vkmtl.m")
        fn = vkmtl[vkmtl.index("uint32_t VKMTLFormatHolds("):]
        fn = fn[:fn.index("\n}\n")]
        self.assertLess(fn.index("g_vk_fmt_holds"), fn.index("VKMTL_FMT_HOLDS"))

    def test_the_guard_answers_before_the_context_check(self):
        mhd = source(METALHOSTD, "metalhostd.m")
        guard = mhd[mhd.index("static void guarded_set_event_handler("):]
        self.assertLess(guard.index('"x86simFormatHolds"'), guard.index("xpc_connection_get_context"))


if __name__ == "__main__":
    unittest.main()

"""The simulator client's Metal 3 mesh path (host/simshim/compat/simshim_mesh.m -> metalhostd's vkmtl.m): the
commands libsimshim writes into MetalSerializer's render stream (simshim_meshstream.h), how metalhostd finds and
checks them, the simulator compiler's type check it patches (simshim_meshcc.h), the method types libsimshim installs
by, the refusal command (94) both ends agree on, and what apicov reads of the mesh client."""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COMPAT = os.path.join(ROOT, "host", "simshim", "compat")
HDR = os.path.join(COMPAT, "simshim_meshstream.h")
MESH_M = os.path.join(COMPAT, "simshim_mesh.m")


def read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


# One request per stdin line, one answer per stdout line:
#   find OFF HEX   xms_find over the bytes from OFF      ok TYPE HEX   xms_payload_ok of a payload
#   total N        xms_total                             fits W H D    xms_size_fits
#   marker HEX     xms_has_marker                        consts        the types and struct sizes
DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simshim_meshstream.h"
static uint8_t buf[1 << 16];
static uint64_t unhex(const char* s)
{
	uint64_t n = 0;
	for (; s && s[0] && s[1] && n < sizeof buf; s += 2) {
		unsigned v;
		sscanf(s, "%2x", &v);
		buf[n++] = (uint8_t)v;
	}
	return n;
}
int main(void)
{
	static char line[1 << 18];
	while (fgets(line, sizeof line, stdin)) {
		line[strcspn(line, "\n")] = 0;
		char* w = strtok(line, " ");
		if (!w) continue;
		if (!strcmp(w, "find")) {
			uint64_t off = strtoull(strtok(NULL, " "), NULL, 0);
			uint64_t n = unhex(strtok(NULL, " "));
			printf("%llu\n", (unsigned long long)xms_find(buf, off, n));
		} else if (!strcmp(w, "ok")) {
			uint32_t t = (uint32_t)strtoul(strtok(NULL, " "), NULL, 0);
			uint64_t n = unhex(strtok(NULL, " "));
			printf("%d\n", xms_payload_ok(t, buf, n));
		} else if (!strcmp(w, "total")) {
			printf("%llu\n", (unsigned long long)xms_total(strtoull(strtok(NULL, " "), NULL, 0)));
		} else if (!strcmp(w, "fits")) {
			uint64_t a = strtoull(strtok(NULL, " "), NULL, 0), b = strtoull(strtok(NULL, " "), NULL, 0),
				c = strtoull(strtok(NULL, " "), NULL, 0);
			printf("%d\n", xms_size_fits(a, b, c));
		} else if (!strcmp(w, "marker")) {
			uint64_t n = unhex(strtok(NULL, " "));
			printf("%d\n", xms_has_marker(buf, n));
		} else if (!strcmp(w, "consts")) {
			printf("%#x %#x %#x %#x %#x %#x %#x %#x %#x %#x %#x %d %d %d %d\n", XMS_BUFFER, XMS_BUFFER_OFFSET, XMS_BYTES,
				XMS_TEXTURE, XMS_SAMPLER, XMS_DRAW, XMS_DRAW_INDIRECT, XMS_REFUSE, XMS_OBJECT_MEMORY, XMS_LAST, XMS_RESERVED_LAST,
				XMS_STAGE_OBJECT, XMS_STAGE_MESH, XMS_DRAW_THREADGROUPS, XMS_DRAW_THREADS);
			printf("%zu %zu %zu %zu %zu %zu %zu %zu %zu %d %s\n", sizeof(struct xms_buffer), sizeof(struct xms_buffer_offset),
				sizeof(struct xms_bytes), sizeof(struct xms_texture), sizeof(struct xms_sampler), sizeof(struct xms_draw),
				sizeof(struct xms_draw_indirect), sizeof(struct xms_refuse), sizeof(struct xms_object_memory), XMS_MESH_RPD_MARKER_LEN, XMS_MESH_RPD_MARKER);
		}
	}
	return 0;
}
"""

XMS_BUFFER, XMS_BUFFER_OFFSET, XMS_BYTES, XMS_TEXTURE = 0x584d0001, 0x584d0002, 0x584d0003, 0x584d0004
XMS_SAMPLER, XMS_DRAW, XMS_DRAW_INDIRECT, XMS_REFUSE = 0x584d0005, 0x584d0006, 0x584d0007, 0x584d0008
XMS_OBJECT_MEMORY = 0x584d0009
OBJECT, MESH = 2, 3
# MetalSerializer's own render command types end at 0x98 (its decoder's jump table): two of them
APPLE_DRAW, APPLE_BUFFER = 0x10, 0x98


def command(kind, payload=b""):
    """a command as MetalSerializer's getCommandBytes:forCommand: lays it out: {u32 type, u32 total} + payload, the
    total rounded up to 4"""
    total = (len(payload) + 8 + 3) & ~3
    return struct.pack("<II", kind, total) + payload + b"\0" * (total - 8 - len(payload))


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class MeshStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        src, cls.exe = os.path.join(cls.tmp.name, "t.c"), os.path.join(cls.tmp.name, "t")
        with open(src, "w") as f:
            f.write(DRIVER)
        subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", COMPAT, "-o", cls.exe, src], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def ask(self, *lines):
        out = subprocess.run([self.exe], input="\n".join(lines) + "\n", check=True, capture_output=True, text=True)
        return out.stdout.splitlines()

    def find(self, data, off=0):
        return int(self.ask(f"find {off} {data.hex()}")[0])

    def ok(self, kind, payload):
        return self.ask(f"ok {kind} {payload.hex()}")[0] == "1"

    def test_numbers(self):
        types, sizes = self.ask("consts")
        self.assertEqual(types.split(), ["0x584d0001", "0x584d0002", "0x584d0003", "0x584d0004", "0x584d0005",
                                         "0x584d0006", "0x584d0007", "0x584d0008", "0x584d0009", "0x584d0009", "0x584d00ff",
                                         "2", "3", "0", "1"])
        # the payload layouts the header documents, which metalhostd reads with memcpy
        self.assertEqual(sizes.split(), ["24", "16", "16", "16", "24", "40", "40", "4", "8", "16", "x86sim-mesh-rpd"])

    def test_find(self):
        a = command(APPLE_DRAW, b"\1" * 20) + command(APPLE_BUFFER, b"\2" * 12)
        ours = command(XMS_DRAW, b"\0" * 40)
        self.assertEqual(self.find(a), len(a), "a segment of Apple's commands only")
        self.assertEqual(self.find(a + ours), len(a))
        self.assertEqual(self.find(a + ours + a), len(a))
        self.assertEqual(self.find(ours + a), 0)
        # from past the first of ours to the next one
        two = a + ours + a + ours
        self.assertEqual(self.find(two, len(a) + len(ours)), 2 * len(a) + len(ours))
        self.assertEqual(self.find(two, len(two)), len(two))
        # the reserved range is ours, the type past it and Apple's last are not
        self.assertEqual(self.find(a + command(0x584d00ff)), len(a))
        self.assertEqual(self.find(a + command(0x584d0100)), len(a) + 8)
        self.assertEqual(self.find(command(0x98) + command(0x584d0000)), 16)

    def test_find_stops_at_a_bad_stream(self):
        a = command(APPLE_DRAW, b"\1" * 4)
        ours = command(XMS_BUFFER, b"\0" * 24)
        # a header that does not fit, a size under 8, a size past the end: the end (Apple's decoder meets it)
        self.assertEqual(self.find(a + b"\1\2\3\4"), len(a) + 4)
        self.assertEqual(self.find(a + struct.pack("<II", APPLE_DRAW, 4) + ours), len(a) + 8 + len(ours))
        self.assertEqual(self.find(a + struct.pack("<II", APPLE_DRAW, 64) + ours), len(a) + 8 + len(ours))
        self.assertEqual(self.find(struct.pack("<II", XMS_BUFFER, 40) + b"\0" * 24), 32)

    def test_payloads(self):
        self.assertTrue(self.ok(XMS_BUFFER, struct.pack("<IIIIQ", OBJECT, 3, 7, 0, 64)))
        self.assertTrue(self.ok(XMS_BUFFER, struct.pack("<IIIIQ", MESH, 3, 0, 0, 0)))
        self.assertFalse(self.ok(XMS_BUFFER, struct.pack("<IIIIQ", 1, 3, 7, 0, 64)), "the fragment stage is not ours")
        self.assertFalse(self.ok(XMS_BUFFER, struct.pack("<IIII", OBJECT, 3, 7, 0)), "short")
        self.assertTrue(self.ok(XMS_BUFFER_OFFSET, struct.pack("<IIQ", MESH, 0, 16)))
        self.assertTrue(self.ok(XMS_TEXTURE, struct.pack("<IIII", OBJECT, 1, 9, 0)))
        self.assertFalse(self.ok(XMS_TEXTURE, struct.pack("<IIII", 0, 1, 9, 0)))
        self.assertTrue(self.ok(XMS_SAMPLER, struct.pack("<IIIIff", MESH, 0, 4, 1, 0.0, 8.0)))
        self.assertFalse(self.ok(XMS_SAMPLER, struct.pack("<IIII", MESH, 0, 4, 1)))
        self.assertTrue(self.ok(XMS_BYTES, struct.pack("<IIII", OBJECT, 2, 5, 0) + b"abcde"))
        self.assertTrue(self.ok(XMS_BYTES, struct.pack("<IIII", OBJECT, 2, 5, 0) + b"abcde\0\0\0"), "padded")
        self.assertFalse(self.ok(XMS_BYTES, struct.pack("<IIII", OBJECT, 2, 6, 0) + b"abcde"), "past the payload")
        self.assertFalse(self.ok(XMS_BYTES, struct.pack("<IIII", OBJECT, 2, 0xffffffff, 0)))
        draw = struct.pack("<I", 0) + struct.pack("<9I", 4, 1, 1, 1, 1, 1, 32, 1, 1)
        self.assertTrue(self.ok(XMS_DRAW, draw))
        self.assertTrue(self.ok(XMS_DRAW, struct.pack("<I", 1) + draw[4:]))
        self.assertFalse(self.ok(XMS_DRAW, struct.pack("<I", 2) + draw[4:]))
        self.assertFalse(self.ok(XMS_DRAW, draw[:36]))
        self.assertTrue(self.ok(XMS_DRAW_INDIRECT, struct.pack("<IIQ6I", 5, 0, 0, 1, 1, 1, 32, 1, 1)))
        self.assertFalse(self.ok(XMS_DRAW_INDIRECT, struct.pack("<IIQ5I", 5, 0, 0, 1, 1, 1, 32, 1)))
        self.assertTrue(self.ok(XMS_REFUSE, struct.pack("<I", 3) + b"why"))
        self.assertTrue(self.ok(XMS_REFUSE, struct.pack("<I", 0)))
        self.assertFalse(self.ok(XMS_REFUSE, struct.pack("<I", 4) + b"why"))
        self.assertFalse(self.ok(XMS_REFUSE, b""))
        self.assertTrue(self.ok(XMS_OBJECT_MEMORY, struct.pack("<II", 2, 4096)))
        self.assertFalse(self.ok(XMS_OBJECT_MEMORY, struct.pack("<I", 2)))
        # a type a newer libsimshim might write: not read
        self.assertFalse(self.ok(XMS_OBJECT_MEMORY + 1, struct.pack("<I", 0) * 16))
        self.assertFalse(self.ok(APPLE_DRAW, struct.pack("<I", 0) * 16))

    def test_sizes(self):
        self.assertEqual(self.ask("total 0", "total 1", "total 4", "total 5", "total 24", "total 40"),
                         ["8", "12", "12", "16", "32", "48"])
        self.assertEqual(self.ask("fits 4294967295 1 1", "fits 4294967296 1 1", "fits 1 1 4294967296", "fits 0 0 0"),
                         ["1", "0", "0", "1"])

    def test_marker(self):
        m = b"x86sim-mesh-rpd\0"
        self.assertEqual(self.ask(f"marker {(m + b'bplist00').hex()}", f"marker {m.hex()}", f"marker {m[:15].hex()}",
                                  f"marker {(b'X' + m[1:]).hex()}", f"marker {b'bplist00'.hex()}"),
                         ["1", "1", "0", "0", "0"])


# The simulator compiler's function type check as iOS 27.3's MTLCompiler has it (simshim_meshcc.h): six words, "mesh_type_check"
# in airtext/apple_code.json, which is not published
OWN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "airtext", "apple_code.json")
CHECK = []
if os.path.isfile(OWN):
    with open(OWN) as f:
        CHECK = [int(x, 16) for x in json.load(f).get("mesh_type_check", [])]
BL, NOP = 0x94000000, 0xd503201f

CC_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include "simshim_meshcc.h"
int main(int argc, char** argv)
{
	size_t n = (size_t)(argc - 1), at = 0;
	uint32_t* t = calloc(n + 1, 4), w[3] = { 0 };
	for (size_t i = 0; i < n; i++) t[i] = (uint32_t)strtoul(argv[i + 1], NULL, 0);
	int hits = xmc_find(t, n, &at, w);
	printf("%d %zu %#x %#x %#x %#x\n", hits, at, w[0], w[1], w[2], XMC_TYPES);
	return 0;
}
"""


@unittest.skipUnless(CHECK, "no airtext/apple_code.json (Apple's code, not published)")
@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class CompilerCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        src, cls.exe = os.path.join(cls.tmp.name, "c.c"), os.path.join(cls.tmp.name, "c")
        with open(src, "w") as f:
            f.write(CC_DRIVER)
        subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", COMPAT, "-o", cls.exe, src], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def find(self, words):
        out = subprocess.run([self.exe] + [hex(w) for w in words], check=True, capture_output=True, text=True)
        hits, at, *w = out.stdout.split()
        return int(hits), int(at), [int(x, 16) for x in w]

    @staticmethod
    def code(before=16):
        """the check at word `before`, NOPs around it and the call its branch goes to"""
        words = [NOP] * before + CHECK + [NOP] * 0x160
        words[before + 3 + 0x153] = BL | 0x1234
        return words

    def test_patch(self):
        hits, at, (mov, lsr, tbz, types) = self.find(self.code())
        self.assertEqual((hits, at), (1, 17), "the sub after the load")
        self.assertEqual(mov, 0x528031c9, "mov w9, #0x18e")
        self.assertEqual(lsr, 0x1ac82529, "lsr w9, w9, w8")
        self.assertEqual(tbz, 0x36002a69, "to the call when bit 0 is clear")
        # the patched test lets vertex, fragment, kernel, mesh and object through; visible and intersection abort
        self.assertEqual([t for t in range(32) if types >> t & 1], [1, 2, 3, 7, 8])

    def test_load_offset_any(self):
        words = self.code()
        words[16] = 0xb94033e8  # ldr w8, [sp, #0x30]
        self.assertEqual(self.find(words)[0], 1)

    def test_not_patched(self):
        two = self.code() + self.code()
        self.assertEqual(self.find(two)[0], 2, "two places: the caller patches neither")
        words = self.code()
        words[16 + 3 + 0x153] = NOP
        self.assertEqual(self.find(words)[0], 0, "the branch does not go to a call")
        words = self.code()
        words[16 + 2] = 0x71000d1f  # cmp w8, #3
        self.assertEqual(self.find(words)[0], 0, "another check")
        words = self.code()
        words[16] = 0xb9402fe9  # ldr w9
        self.assertEqual(self.find(words)[0], 0)
        far = [NOP] * 16 + CHECK[:3] + [0x54000008 | (0x2000 << 5)] + CHECK[4:] + [NOP] * 0x2010
        far[16 + 3 + 0x2000] = BL
        self.assertEqual(self.find(far)[0], 0, "past a tbz's reach")


# simshim_mesh.m's normalized type encodings (ms_norm: no offsets, no const, anonymous structs) -> argument kinds
TOKEN = re.compile(r"\^?(?:\{=[^}]*\}|@\?|[@:vQIfdc*#])")


def args_of(types):
    toks = TOKEN.findall(types)
    if "".join(toks) != types:
        raise ValueError(f"cannot read {types!r}")
    return toks


class MeshHooks(unittest.TestCase):
    """The tables simshim_mesh.m installs by: each method's type encoding as Metal's headers declare it"""

    def hooks(self, table):
        src = read("host", "simshim", "compat", "simshim_mesh.m")
        stage_hooks = re.search(r"#define STAGE_HOOKS\(S\)(.*?)\n\n", src, re.S).group(1)
        rows = []
        if table == "encoder_hooks":
            for stage in ("Object", "Mesh"):
                for sel, types in re.findall(r'\{ "set" S "([^"]+)", \(IMP\)\w+, "([^"]+)" \}', stage_hooks):
                    rows.append(("set" + stage + sel, types))
        m = re.search(r"%s\[\]\[?2?\]? = \{(.*?)\n\};" % table, src, re.S)
        for sel, types in re.findall(r'\{ "([^"]+)",\s*(?:\(IMP\)\w+,\s*)?"([^"]+)" \}', m.group(1)):
            rows.append((sel, types))
        return rows

    # what each selector's arguments are in MTLRenderCommandEncoder.h / MTLDevice.h (iOS 27 SDK)
    KINDS = {
        "Buffer:offset:atIndex:": ["@", "Q", "Q"],
        "Buffers:offsets:withRange:": ["^@", "^Q", "{=QQ}"],
        "BufferOffset:atIndex:": ["Q", "Q"],
        "Bytes:length:atIndex:": ["^v", "Q", "Q"],
        "Texture:atIndex:": ["@", "Q"],
        "Textures:withRange:": ["^@", "{=QQ}"],
        "SamplerState:atIndex:": ["@", "Q"],
        "SamplerStates:withRange:": ["^@", "{=QQ}"],
        "SamplerState:lodMinClamp:lodMaxClamp:atIndex:": ["@", "f", "f", "Q"],
        "SamplerStates:lodMinClamps:lodMaxClamps:withRange:": ["^@", "^f", "^f", "{=QQ}"],
        "AccelerationStructure:atBufferIndex:": ["@", "Q"],
        "IntersectionFunctionTable:atBufferIndex:": ["@", "Q"],
        "IntersectionFunctionTables:withBufferRange:": ["^@", "{=QQ}"],
        "VisibleFunctionTable:atBufferIndex:": ["@", "Q"],
        "VisibleFunctionTables:withBufferRange:": ["^@", "{=QQ}"],
        "ThreadgroupMemoryLength:atIndex:": ["Q", "Q"],
    }

    def test_encoder_types(self):
        rows = self.hooks("encoder_hooks")
        self.assertEqual(len(rows), 2 * 15 + 4)
        for sel, types in rows:
            toks = args_of(types)
            self.assertEqual(toks[:3], ["v", "@", ":"], sel)
            self.assertEqual(len(toks) - 3, sel.count(":"), f"{sel}: {types}")
            if sel.startswith("draw"):
                size = "{=QQQ}"
                want = [size] * 3 if "Indirect" not in sel else ["@", "Q", size, size]
            else:
                want = self.KINDS[re.sub(r"^set(Object|Mesh)", "", sel)]
            self.assertEqual(toks[3:], want, sel)

    # MTLMeshRenderPipelineDescriptor's properties in MTLRenderPipeline.h (iOS 27 SDK): NSString, BOOL, NSUInteger
    # and the NSUInteger enums MTLPixelFormat / MTLCompareFunction
    MESH_PROPS = {
        "label": "@", "maxTotalThreadsPerObjectThreadgroup": "Q", "maxTotalThreadsPerMeshThreadgroup": "Q",
        "objectThreadgroupSizeIsMultipleOfThreadExecutionWidth": "B",
        "meshThreadgroupSizeIsMultipleOfThreadExecutionWidth": "B", "payloadMemoryLength": "Q",
        "rasterSampleCount": "Q", "alphaToCoverageEnabled": "B", "alphaToOneEnabled": "B",
        "rasterizationEnabled": "B", "maxVertexAmplificationCount": "Q", "depthAttachmentPixelFormat": "Q",
        "stencilAttachmentPixelFormat": "Q", "supportIndirectCommandBuffers": "B",
    }

    def test_descriptor_fields(self):
        """ms_mesh_desc's copy from the render pipeline descriptor: each row's getter, setter and type agree"""
        src = read("host", "simshim", "compat", "simshim_mesh.m")
        body = re.search(r"\} mesh_fields\[\] = \{(.*?)\n\};", src, re.S).group(1)
        rows = re.findall(r'\{ "(\w+)", "(\w+:)", "(.)" \}', body)
        self.assertEqual(len(rows), body.count("{"))
        self.assertGreaterEqual(len(rows), len(self.MESH_PROPS))
        seen = set()
        for get, sett, kind in rows:
            self.assertIn(kind, "@BQ", get)  # the types ms_copy_field writes
            prop = sett[3].lower() + sett[4:-1]
            # a BOOL property's getter is isX; the payload length is pipelineMemoryLength on the render descriptor
            want = {"payloadMemoryLength": "pipelineMemoryLength"}.get(prop, ("is" + sett[3:-1]) if get.startswith("is") else prop)
            self.assertEqual(get, want, sett)
            if prop in self.MESH_PROPS:
                self.assertEqual(kind, self.MESH_PROPS[prop], prop)
            self.assertNotIn(prop, seen)
            seen.add(prop)
        self.assertEqual(set(self.MESH_PROPS) - seen, set())
        # the functions come from the variants, never from the render descriptor
        self.assertFalse({"objectFunction", "meshFunction", "fragmentFunction"} & seen)
        self.assertIn("!ms_desc_fields()", src)

    def test_device_types(self):
        for table in ("entry_points", "device_hooks"):
            for sel, types in self.hooks(table):
                toks = args_of(types)
                self.assertEqual(toks[1:3], ["@", ":"], sel)
                self.assertEqual(len(toks) - 3, sel.count(":"), f"{sel}: {types}")
        sels = [s for s, _ in self.hooks("entry_points")]
        self.assertEqual(sorted(sels), sorted([
            "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:",
            "newRenderPipelineStateWithMeshDescriptor:options:completionHandler:",
            "newRenderPipelineStateWithMeshDescriptor:completionHandler:",
            "newRenderPipelineStateWithMeshDescriptor:error:"]))


class MeshWire(unittest.TestCase):
    def test_refusal_number(self):
        """VKMTL_C_RE_REFUSE: metalhostd, mtlvk and the suite's wire agree, and mtlvk fails the command buffer"""
        self.assertRegex(read("host", "metalhostd", "vkmtl_proto.h"), r"\bVKMTL_C_RE_REFUSE = 94,")
        self.assertRegex(read("linux", "mtlvk", "src", "proto.rs"), r"pub const C_RE_REFUSE: u32 = 94;")
        self.assertRegex(read("tests", "metal", "native", "suite", "wire.py"), r"\nC_RE_REFUSE = 94\n")
        conn = read("linux", "mtlvk", "src", "conn.rs")
        arm = re.search(r"C_RE_REFUSE => \{(.*?)\n\s*\}", conn, re.S)
        self.assertIsNotNone(arm, "conn.rs has no C_RE_REFUSE arm")
        self.assertIn("return Err(", arm.group(1))

    def test_both_ends_share_the_header(self):
        for path in (("host", "simshim", "compat", "simshim_mesh.m"), ("host", "metalhostd", "vkmtl.m")):
            self.assertIn('#include "simshim_meshstream.h"', read(*path), "/".join(path))
        build = read("build", "mac-build-arm64-shims.sh")
        self.assertRegex(build, r"simshim_mesh\.m simshim_meshstream\.h simshim_meshcc\.h")
        self.assertRegex(build, r'-C "\$X/host/simshim/compat" [^|]*\bsimshim_meshstream\.h')
        self.assertIn('"host/simshim/compat/simshim_meshstream.h"', read("tests", "ci", "guest-binaries.toml"))

    def test_a_pipeline_for_more_views_is_refused_when_it_is_made(self):
        """A mesh draw is repeated for a second view and no more: metalhostd refuses a pipeline for more, with a reason,
        before mtlvk sees it. The descriptor's count reaches it (simshim_mesh.m's mesh_fields)."""
        src = read("host", "metalhostd", "vkmtl.m")
        body = src[src.index("- (id<MTLRenderPipelineState>)vkMeshWithDescriptor:(MTLMeshRenderPipelineDescriptor*)d error:(NSError**)error {"):]
        gate = re.search(r"if \(d\.maxVertexAmplificationCount > 2\) \{(.*?)\n\t\}", body, re.S)
        self.assertIsNotNone(gate, "no refusal of more than two views")
        self.assertLess(gate.start(), body.index("vk_call(VKMTL_MESH_RPS_NEW"))
        self.assertRegex(gate[1], r"\*error = vk_error\(MTLLibraryErrorDomain")
        self.assertRegex(gate[1], r"return nil;")
        self.assertIn('{ "maxVertexAmplificationCount", "setMaxVertexAmplificationCount:", "Q" }', read("host", "simshim", "compat", "simshim_mesh.m"))

    def test_a_compile_that_runs_on_defers_the_reply(self):
        """mtlvk answers a mesh pipeline when its compile is done, and serves the app's other requests meanwhile"""
        conn = read("linux", "mtlvk", "src", "conn.rs")
        arm = conn[conn.index("            MESH_RPS_NEW => {"):conn.index("            DSS_NEW => {")]
        self.assertRegex(arm, r"if made\.is_err\(\) && compile_runs_on\(\) \{\s*return None;")
        self.assertLess(arm.index("compile_runs_on()"), arm.index("RpsFailed"))
        self.assertRegex(conn, r"if let \(RPS_NEW \| MESH_RPS_NEW \|[^,]*, true, None, Some")

    def test_stages_match_the_wire(self):
        proto = read("host", "metalhostd", "vkmtl_proto.h")
        self.assertIn("VKMTL_MESH_STAGE_OBJECT = 2, VKMTL_MESH_STAGE_MESH = 3", proto)


class MeshCoverage(unittest.TestCase):
    """What tests/metal/coverage/apicov.py reads of simshim_mesh.m: its tables as methods libsimshim carries (none of
    them a gap line or a hidden stub any more), the pipeline state's two getters as plain adds, and the file built
    without ARC"""

    STAGE = ["Buffer:offset:atIndex:", "BufferOffset:atIndex:", "Buffers:offsets:withRange:", "Bytes:length:atIndex:",
             "SamplerState:atIndex:", "SamplerState:lodMinClamp:lodMaxClamp:atIndex:",
             "SamplerStates:lodMinClamps:lodMaxClamps:withRange:", "SamplerStates:withRange:", "Texture:atIndex:",
             "Textures:withRange:"]
    REFUSED = ["AccelerationStructure:atBufferIndex:", "IntersectionFunctionTable:atBufferIndex:",
               "IntersectionFunctionTables:withBufferRange:", "VisibleFunctionTable:atBufferIndex:",
               "VisibleFunctionTables:withBufferRange:"]
    GETTERS = ["requiredThreadsPerObjectThreadgroup", "requiredThreadsPerMeshThreadgroup"]

    @classmethod
    def setUpClass(cls):
        cov = os.path.join(ROOT, "tests", "metal", "coverage")
        if cov not in sys.path:  # appended: coverage/report.py is not suite/report.py (test_suite3d)
            sys.path.append(cov)
        import apicov
        cls.apicov = apicov
        # simshim_mesh.m's own (simshim_tile.m's are test_apicov's)
        mesh = {c: {s: w for s, w in t.items() if w.startswith("simshim_mesh.m:")}
                for c, t in apicov.simshim_impl_tables().items()}
        cls.tables = {c: t for c, t in mesh.items() if t}

    def test_built_without_arc(self):
        self.assertIn("simshim_mesh.m", self.apicov.no_arc_sources())
        self.assertRegex(read("build", "mac-build-arm64-shims.sh"), r"cc -fno-objc-arc -c -o mesh\.o simshim_mesh\.m")

    def test_tables(self):
        self.assertEqual(sorted(self.tables), ["MTLSimDevice", "MTLSimRenderCommandEncoder"])
        dev, enc = self.tables["MTLSimDevice"], self.tables["MTLSimRenderCommandEncoder"]
        entries = [s for s, w in dev.items() if w == "simshim_mesh.m:entry_points"]
        self.assertEqual(sorted(entries), ["newRenderPipelineStateWithMeshDescriptor:completionHandler:",
                                           "newRenderPipelineStateWithMeshDescriptor:error:",
                                           "newRenderPipelineStateWithMeshDescriptor:options:completionHandler:",
                                           "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:"])
        self.assertEqual(len(dev), 4 + 7)
        self.assertEqual(dev["newRenderPipelineWithDescriptor:objectVariant:meshVariant:fragmentVariant:errorMessage:"],
                         "simshim_mesh.m:device_hooks")
        want = {"set" + st + s for st in ("Object", "Mesh") for s in self.STAGE}
        want |= {"setObjectThreadgroupMemoryLength:atIndex:",
                 "drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
                 "drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
                 "drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:"
                 "threadsPerMeshThreadgroup:"}
        self.assertEqual(set(enc), want)
        self.assertEqual(set(enc.values()), {"simshim_mesh.m:encoder_hooks"})
        # refused by name (enc_not_carried): in the table, not carried
        src = read("host", "simshim", "compat", "simshim_mesh.m")
        for s in self.REFUSED:
            self.assertRegex(src, r'\{ "set" S "%s", \(IMP\)enc_not_carried,' % re.escape(s))
            self.assertNotIn("setMesh" + s, enc)

    def test_no_gap_line_or_hidden_stub_left(self):
        carried = {s for t in self.tables.values() for s in t} | set(self.GETTERS)
        gaps = self.apicov.load_gaps()
        self.assertEqual(sorted(k for k in gaps if k[1] in carried), [])
        self.assertEqual(sorted(k for k in self.apicov.simshim_hidden() if k[1] in carried), [])
        # Metal's own query still answers NO, and nothing known asks it
        self.assertEqual(gaps[("feature:mesh-shaders", "supportsMeshShaders")][0], "later")

    def test_sites(self):
        sites = [(s["func"], s["cls"], s["sel"], s["kind"]) for s in self.apicov.simshim_sites() if s["file"] == "simshim_mesh.m"]
        for sel in self.GETTERS:
            self.assertIn(("ms_install_pso", ["MTLSimRenderPipelineState"], sel, "adds"), sites)
        self.assertEqual(sorted({f for f, _, _, k in sites if k == "implements"}), ["ms_install_device", "ms_install_encoder"])
        self.assertEqual([s for s in sites if s[3] not in ("adds", "implements")], [])
        src = read("host", "simshim", "compat", "simshim_mesh.m")
        self.assertRegex(src, r"return \(MTLSize\)\{ 0, 0, 0 \};")
        self.assertRegex(src, r"\n\tms_install_pso\(pso\);\n")

    def test_tables_are_read_from_source(self):
        apicov = self.apicov
        rows = ('#define ROWS(S) \\\n\t{ "set" S "Thing:", (IMP)f, "v@:@" }, \\\n'
                '\t{ "set" S "Other:", (IMP)no, "v@:{=QQ}" }\n')
        tables = ('static const struct h t_hooks[] = {\n\tROWS("A"),\n\t{ "c", (IMP) g, "{=QQQ}@:" }, // not { one\n};\n'
                  'static const char* const t_points[][2] = { { "p:q:", "@@:@" } };\n')
        go = 'static void go(void)\n{\n\tinstall(t_hooks, t_points);\n}\n'
        saved = apicov.IMPL_TABLES, apicov.IMPL_TABLE_SITES, apicov.IMPL_REFUSALS
        try:
            with tempfile.TemporaryDirectory() as d:
                files = {"x.m": rows + tables + go, "y.m": rows + tables + go.replace("t_hooks, t_points", "t_hooks"),
                         "z.m": rows + tables.replace("(IMP) g", "g") + go}
                for name, text in files.items():
                    with open(os.path.join(d, name), "w") as f:
                        f.write(text)

                def read_tables(name):
                    apicov.IMPL_TABLES = {(name, "t_hooks"): "A", (name, "t_points"): "B"}
                    apicov.IMPL_TABLE_SITES = {(name, "go")}
                    apicov.IMPL_REFUSALS = {(name, "no")}
                    return apicov.simshim_impl_tables(d)
                self.assertEqual(read_tables("x.m"), {"A": {"setAThing:": "x.m:t_hooks", "c": "x.m:t_hooks"},
                                                      "B": {"p:q:": "x.m:t_points"}})
                with self.assertRaisesRegex(ValueError, "t_points is not installed"):
                    read_tables("y.m")
                with self.assertRaisesRegex(ValueError, "an entry of t_hooks apicov cannot read"):
                    read_tables("z.m")
                with self.assertRaisesRegex(ValueError, "no such file"):
                    read_tables("w.m")
        finally:
            apicov.IMPL_TABLES, apicov.IMPL_TABLE_SITES, apicov.IMPL_REFUSALS = saved


if __name__ == "__main__":
    unittest.main()

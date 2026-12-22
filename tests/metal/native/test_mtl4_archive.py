"""MTL4 pipeline data sets (host/simshim/compat/simshim_mtl4_archive.c, mtl4.md "Pipeline data sets"): the pipelines
script MTL4PipelineDataSetSerializer writes, the Air pipeline script each pipeline is keyed by, and the AIR-NT
archives MTL4Archive reads and the serializer writes. m4tool.c runs that C code on the host.

The toolchain tests (Apple's metal, metallib and applegpu-nt through x86sim; skipped without it) check it against
Apple for every chip: applegpu-nt takes our scripts, our Air pipeline scripts are the ones it derives, every pipeline
and binary function of its archives is found from the script it was built from (and changed descriptors are not),
and our archives have its layout, library order and binary function scripts."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COMPAT = ROOT / "host/simshim/compat"
SUITE = HERE / "suite"
if str(SUITE) not in sys.path:
    sys.path.append(str(SUITE))

import case  # noqa: E402

CHIPS = ("g15s", "g16g", "g17p", "g17s")
# The Air.FunctionScript of a binary function (a [[visible]] function): version 0.3.0, generator 1, function_type 5,
# an empty VisibleFunctionDescriptor. AppleToolchain checks it against applegpu-nt's.
AIRF_VISIBLE = bytes.fromhex("14000000414952460c00180008000600070014000c000000000001050000000003000000"
                             "00000000080000000400040004000000")
SANITIZED = {"ASAN_OPTIONS": "exitcode=99:detect_leaks=1", "UBSAN_OPTIONS": "halt_on_error=1:exitcode=98"}

K_SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void addk(device uint* a [[buffer(0)]], constant uint& k [[buffer(1)]], uint i [[thread_position_in_grid]]) { a[i] += k; }
constant uint K [[function_constant(0)]];
kernel void addc(device uint* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += K; }
constant half H [[function_constant(1)]];
constant float2 F2 [[function_constant(2)]];
constant bool B [[function_constant(3)]];
constant int I [[function_constant(4)]];
kernel void addh(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += float(H) + F2.x + F2.y + (B ? float(I) : 0.0f); }
[[visible]] int op(int x);
kernel void ext(device int* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = op(a[i]); }
struct V { float4 p [[position]]; };
struct VI { float4 p [[attribute(0)]]; };
vertex V vs2(VI in [[stage_in]]) { V v; v.p = in.p; return v; }
vertex void vw(device float4* o [[buffer(0)]], uint vid [[vertex_id]]) { o[vid] = float4(vid); }
fragment float4 fs(V in [[stage_in]]) { return float4(0.25, 0.5, 1.0, 1.0); }
struct TV { float4 c [[color(0)]]; };
kernel void tk(imageblock<TV> ib, ushort2 lid [[thread_position_in_threadgroup]]) { }
struct P { float x; };
[[object]] void ok(object_data P& p [[payload]], mesh_grid_properties g, uint t [[thread_index_in_threadgroup]]) { if (t == 0) { p.x = 1; g.set_threadgroups_per_grid(uint3(1, 1, 1)); } }
using M = metal::mesh<V, void, 3, 1, metal::topology::triangle>;
[[mesh]] void mk(M m, const object_data P& p [[payload]], uint t [[thread_index_in_threadgroup]]) { if (t == 0) { m.set_primitive_count(1); m.set_index(0, 0); m.set_index(1, 1); m.set_index(2, 2); } if (t < 3) { V v; v.p = float4(t, p.x, 0, 1); m.set_vertex(t, v); } }
fragment float4 mf(V in [[stage_in]]) { return float4(1); }
"""
B_SOURCE = """#include <metal_stdlib>
using namespace metal;
[[visible]] int op(int x) { return x * 2; }
"""
FUNCTIONS = {"K": ["addk", "addc", "addh", "ext", "vs2", "vw", "fs", "tk", "ok", "mk", "mf"], "B": ["op"]}


def index_constant(i, value_type, data):
    return {"id_type": "FunctionConstantIndex", "id": {"data": i}, "value_type": value_type, "value": {"data": data}}


def script(half_constants=None):
    """Every kind of pipeline: compute (options, binary linking, specialized by index and by name, statically linked
    with a function of another library), render (blending, vertex descriptor; one without rasterization), tile and
    mesh with an object stage. `half_constants`: addh's specialization (constant_values entries), from m4tool."""
    fns = [{"label": n if n not in ("vs2",) else "v2", "name": n, "library": lib} for lib, ns in FUNCTIONS.items()
           for n in ns]
    spec = [{"label": "c7", "function_descriptor": "addc", "specialized_name": "addc7",
             "constant_values": [index_constant(0, "ConstantUInt", 7)]},
            {"label": "cn", "function_descriptor": "addc",
             "constant_values": [{"id_type": "FunctionConstantName", "id": "K", "value_type": "ConstantUInt",
                                  "value": {"data": 9}}]}]
    compute = [{"compute_function_descriptor": "addk", "max_total_threads_per_threadgroup": 64,
                "support_binary_linking": True, "options": {"shader_validation": "Enabled"}},
               {"compute_function_descriptor": "c7"},
               {"compute_function_descriptor": "cn"},
               {"compute_function_descriptor": "ext", "static_linking_descriptor": {"function_descriptors": ["op"]}}]
    if half_constants:
        spec.append({"label": "hc", "function_descriptor": "addh", "specialized_name": "addh_c",
                     "constant_values": half_constants})
        compute.append({"compute_function_descriptor": "hc"})
    return {
        "libraries": [{"label": "K", "path": "k.metallib"}, {"label": "B", "path": "b.metallib"}],
        "function_descriptors": {"library_function_descriptors": fns, "specialized_function_descriptors": spec},
        "binary_function_descriptors": [{"function_descriptor": "op"}],
        "pipeline_descriptors": {
            "compute_pipeline_descriptors": compute,
            "render_pipeline_descriptors": [
                {"vertex_function_descriptor": "v2", "fragment_function_descriptor": "fs", "raster_sample_count": 4,
                 "alpha_to_coverage_state": "Enabled",
                 "color_attachments": [{"pixel_format": "BGRA8Unorm", "blending_state": "Enabled",
                                        "write_mask": "Green Red", "source_rgb_blend_factor": "SourceAlpha"}],
                 "vertex_descriptor": {"attributes": [{"format": "Float4", "offset": 0, "buffer_index": 1}],
                                       "layouts": [{}, {"stride": 16}]}},
                {"vertex_function_descriptor": "vw", "rasterization_enabled": False}],
            "tile_render_pipeline_descriptors": [
                {"tile_function_descriptor": "tk", "color_attachments": [{"pixel_format": "BGRA8Unorm"}],
                 "threadgroup_size_matches_tile_size": True, "max_total_threads_per_threadgroup": 64}],
            "mesh_render_pipeline_descriptors": [
                {"object_function_descriptor": "ok", "mesh_function_descriptor": "mk",
                 "fragment_function_descriptor": "mf", "color_attachments": [{"pixel_format": "BGRA8Unorm"}],
                 "payload_memory_length": 64, "max_total_threads_per_object_threadgroup": 16}]}}


def pipelines(s):
    return sum(len(v) for v in s["pipeline_descriptors"].values())


def changed(s, kind, i, **fields):
    s = json.loads(json.dumps(s))
    s["pipeline_descriptors"][kind][i].update(fields)
    return s


def metallib(functions, salt=b""):
    """A library file the archive code reads: MTLB, the function list offset at 0x18, then per function its NAME
    and HASH tags (the hash: SHA-256 of the name and `salt`, standing in for the bitcode's)."""
    entries = b""
    for name in functions:
        n = name.encode() + b"\0"
        h = hashlib.sha256(name.encode() + salt).digest()
        tags = b"NAME" + struct.pack("<H", len(n)) + n + b"TYPE" + struct.pack("<H", 1) + b"\2"
        tags += b"HASH" + struct.pack("<H", 32) + h + b"ENDT"
        entries += struct.pack("<I", 4 + len(tags)) + tags
    head = bytearray(0x58)
    head[:4] = b"MTLB"
    struct.pack_into("<Q", head, 0x18, len(head))
    return bytes(head) + struct.pack("<I", len(functions)) + entries


def fat(slices):
    """A universal container (0xCAFEBABE) of thin archives, as lipo writes it."""
    out = bytearray(struct.pack(">II", 0xCAFEBABE, len(slices)))
    off = 0x4000
    body = b""
    for data in slices:
        cpu, sub = struct.unpack_from("<II", data, 4)
        out += struct.pack(">IIIII", cpu, sub, off + len(body), len(data), 14)
        body += data + bytes(-len(data) % 0x4000)
    return bytes(out) + bytes(off - len(out)) + body


def table(data, owner):
    """The entries of an archive's LC_NOTE table, as bytes (AIR_PIPELINE: its u32 words)."""
    sizes = {"AIR_METALLIB": 40, "AIR_MODULE": 40, "AIR_DESCRIPTOR": 56, "AIR_OBJECT": 36}
    off, _ = macho(data)[4][owner]
    at, count = struct.unpack_from("<QQ", data, off)
    return [data[at + sizes[owner] * i:at + sizes[owner] * (i + 1)] for i in range(count)]


def descriptors(data):
    """(bytes, alignment) of each AIR_DESCRIPTOR entry."""
    out = []
    for e in table(data, "AIR_DESCRIPTOR"):
        at, size, align = struct.unpack_from("<QQQ", e, 32)
        out.append((data[at:at + size], align))
    return out


def libraries_of_modules(data):
    """{module hash: the MD5 of its library}, and the MD5s of the external libraries (not the specialized ones
    applegpu-nt embeds) in table order."""
    libs = table(data, "AIR_METALLIB")
    md5s = [e[:16] for e in libs]
    external = [e[:16] for e in libs if struct.unpack_from("<Q", e, 32)[0] == 1]
    return {e[:32]: md5s[struct.unpack_from("<Q", e, 32)[0]] for e in table(data, "AIR_MODULE")}, external


def macho(data):
    """(cputype, cpusubtype, filetype, [LC_NOTE owners], {owner: (offset, size)}) of a thin AIR-NT archive."""
    magic, cpu, sub, ftype, ncmds = struct.unpack_from("<IIIII", data)
    assert magic == 0xFEEDFACF, hex(magic)
    at, owners, notes = 32, [], {}
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, at)
        if cmd == 0x31:
            owner = data[at + 8:at + 24].rstrip(b"\0").decode()
            owners.append(owner)
            notes[owner] = struct.unpack_from("<QQ", data, at + 24)
        at += size
    return cpu, sub, ftype, owners, notes


class Tool:
    """m4tool, built once (with the sanitizers when the compiler has them)."""
    path = None
    tmp = None

    @classmethod
    def get(cls):
        if cls.path:
            return cls.path
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        if not cc:
            raise unittest.SkipTest("no C compiler")
        cls.tmp = tempfile.mkdtemp(prefix="m4tool-")
        out = Path(cls.tmp) / "m4tool"
        srcs = [str(COMPAT / "simshim_mtl4_archive.c"), str(HERE / "m4tool.c")]
        base = [cc, "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-Wno-sign-compare", f"-I{COMPAT}",
                "-o", str(out), *srcs, "-lm"]
        for extra in (["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"], []):
            r = subprocess.run(base[:1] + extra + base[1:], capture_output=True, text=True)
            if r.returncode == 0:
                cls.path = str(out)
                return cls.path
            if not extra:
                raise AssertionError(f"m4tool does not build:\n{r.stderr}")
        return cls.path

    @classmethod
    def cleanup(cls):
        if cls.tmp:
            shutil.rmtree(cls.tmp, ignore_errors=True)
            cls.tmp = cls.path = None


def tearDownModule():
    Tool.cleanup()


def m4(*args, cwd=None, ok=(0,)):
    r = subprocess.run([Tool.get(), *map(str, args)], cwd=cwd, capture_output=True, text=True, errors="replace",
                       env=dict(os.environ, **SANITIZED))
    if r.returncode not in ok:
        raise AssertionError(f"m4tool {' '.join(map(str, args))}: exit {r.returncode}\n{r.stderr[-3000:]}")
    return r


def lines(r):
    return [json.loads(x) for x in r.stdout.splitlines() if x.strip()]


class Workdir(unittest.TestCase):
    def setUp(self):
        Tool.get()
        self.dir = Path(tempfile.mkdtemp(prefix="mtl4archive-"))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def write(self, name, data):
        p = self.dir / name
        if isinstance(data, (dict, list)):
            data = json.dumps(data)
        p.write_bytes(data.encode() if isinstance(data, str) else data)
        return p

    def libraries(self, salt=b""):
        self.write("k.metallib", metallib(FUNCTIONS["K"], salt))
        self.write("b.metallib", metallib(FUNCTIONS["B"]))

    def find(self, archive, s):
        return json.loads(m4("find", archive, self.write("q.mtl4-json", s), self.dir).stdout)


class Script(Workdir):
    def test_written_back_as_given_with_enum_names(self):
        s = script()
        out = json.loads(m4("script", self.write("s.mtl4-json", s)).stdout)
        self.assertEqual(out.pop("generator"), "MetalFramework")
        self.assertEqual(out, s)

    def test_enum_numbers_read_as_their_names(self):
        s = script()
        rp = s["pipeline_descriptors"]["render_pipeline_descriptors"][0]
        rp["color_attachments"][0].update(pixel_format=80, write_mask=12, source_rgb_blend_factor=4)
        out = json.loads(m4("script", self.write("s.mtl4-json", s)).stdout)
        ca = out["pipeline_descriptors"]["render_pipeline_descriptors"][0]["color_attachments"][0]
        self.assertEqual((ca["pixel_format"], ca["write_mask"], ca["source_rgb_blend_factor"]),
                         ("BGRA8Unorm", "Green Red", "SourceAlpha"))

    def test_constant_values_by_metal_data_type(self):
        def c(t, data):
            return json.loads(m4("constant", t, data.hex()).stdout)
        self.assertEqual(c(33, struct.pack("<I", 7)), {"value_type": "ConstantUInt", "value": {"data": 7}})
        self.assertEqual(c(16, struct.pack("<e", 1.5)), {"value_type": "ConstantHalf", "value": {"data": 1.5}})
        self.assertEqual(c(4, struct.pack("<2f", 1, 2)), {"value_type": "ConstantFloat2", "value": {"data": [1.0, 2.0]}})
        self.assertEqual(c(29, struct.pack("<i", -2)), {"value_type": "ConstantInt", "value": {"data": -2}})
        self.assertEqual(c(53, b"\1"), {"value_type": "ConstantBool", "value": {"data": True}})
        self.assertEqual(c(39, struct.pack("<3h", -1, 0, 1)), {"value_type": "ConstantShort3", "value": {"data": [-1, 0, 1]}})
        self.assertEqual(c(85, struct.pack("<Q", 1 << 40)), {"value_type": "ConstantULong", "value": {"data": 1 << 40}})
        m4("constant", 60, "00", ok=(1,))   # MTLDataTypeStruct and the like have no constant value type

    def test_binary_functions(self):
        """A binary function descriptor has only its function descriptor (applegpu-nt rejects any other field)."""
        s = script()
        s["binary_function_descriptors"] = [{"function_descriptor": "op"}, {"function_descriptor": "c7"}]
        out = json.loads(m4("script", self.write("s.mtl4-json", s)).stdout)
        self.assertEqual(out["binary_function_descriptors"], s["binary_function_descriptors"])
        del s["binary_function_descriptors"]
        self.assertNotIn("binary_function_descriptors", json.loads(m4("script", self.write("s.mtl4-json", s)).stdout))

    def test_library_labels(self):
        """Libraries get their hint (the file name) or library<n>, made unique; the same library once."""
        a = self.write("a.metallib", metallib(["f"]))
        b = self.write("b.metallib", metallib(["g"]))
        c = self.write("c.metallib", metallib(["h"]))
        out = json.loads(m4("libraries", a, f"x={b}", a, f"x={c}", f"y={a}").stdout)
        self.assertEqual([lib["label"] for lib in out["libraries"]], ["library0", "x", "x_2"])
        self.assertEqual([lib["path"] for lib in out["libraries"]], ["library0.metallib", "x.metallib", "x_2.metallib"])

    def test_malformed_scripts_are_errors(self):
        text = json.dumps(script())
        for n in range(0, len(text), 97):
            m4("script", self.write("t.mtl4-json", text[:n]), ok=(0, 2))
        bad = script()
        bad["pipeline_descriptors"]["compute_pipeline_descriptors"][0]["compute_function_descriptor"] = "nope"
        r = m4("air", self.write("b.mtl4-json", bad), ok=(1,))
        self.assertIn("nope", r.stderr)


class AirPipelineScript(Workdir):
    """What each script pipeline is in the Air pipeline script an archive keys it by (checked against applegpu-nt's
    in AppleToolchain)."""

    def air(self, s=None):
        return lines(m4("air", self.write("s.mtl4-json", s or script())))

    def test_kinds_and_fields(self):
        out = self.air()
        self.assertEqual([o["kind"] for o in out], ["compute"] * 4 + ["render"] * 2 + ["tile_render", "mesh_render"])
        self.assertEqual([o["air"]["pipeline_type"] for o in out], [2, 2, 2, 2, 1, 1, 3, 4])
        for o in out:
            self.assertEqual(o["air"]["generator"], 1)   # NativeTranslator
            self.assertEqual(o["air"]["version"], {"major": 0, "minor": 4, "sub_minor": 0})
        c = out[0]["air"]["pipeline"]["compute"]
        self.assertEqual(c["compute_function"], "addk")
        self.assertEqual(c["compute_descriptor"], {"function_options": {"shader_validation": 2},
                                                   "max_total_threads_per_threadgroup": 64,
                                                   "support_external_binary_functions": True})
        # a specialized function is its specialized name, else its function's
        self.assertEqual(out[1]["air"]["pipeline"]["compute"]["compute_function"], "addc7")
        self.assertEqual(out[2]["air"]["pipeline"]["compute"]["compute_function"], "addc")
        self.assertEqual(out[3]["air"]["pipeline"]["compute"]["compute_descriptor"],
                         {"linked_functions": {"functions": ["op"]}})
        r = out[4]["air"]["pipeline"]["render"]
        self.assertEqual((r["vertex_function"], r["fragment_function"]), ("vs2", "fs"))
        self.assertEqual(r["fragment_descriptor"], {
            "alpha_to_coverage_enabled": True, "raster_sample_count": 4,
            "color_attachments": [{"blending_enabled": True, "pixel_format": 80, "source_rgb_blend_factor": 4,
                                   "write_mask": 12}],
            "depth_attachment_pixel_format": 651, "stencil_attachment_pixel_format": 652})  # AnyDepth, AnyStencil
        self.assertEqual(r["vertex_descriptor"], {"input_descriptor": {
            "attributes": [{"buffer_index": 1, "format": 31, "offset": 0}], "layouts": [{}, {"stride": 16}]}})
        r = out[5]["air"]["pipeline"]["render"]
        self.assertFalse(r["vertex_descriptor"]["rasterization_enabled"])
        self.assertFalse(r["fragment_descriptor"]["rasterization_enabled"])
        self.assertNotIn("fragment_function", r)
        t = out[6]["air"]["pipeline"]["tile_render"]
        self.assertEqual(t, {"tile_function": "tk", "tile_descriptor": {
            "color_attachments": [{"pixel_format": 80}], "max_total_threads_per_threadgroup": 64,
            "threadgroup_size_matches_tile_size": True}})
        m = out[7]["air"]["pipeline"]["mesh_render"]
        self.assertEqual((m["object_function"], m["mesh_function"], m["fragment_function"]), ("ok", "mk", "mf"))
        self.assertEqual(m["object_descriptor"], {"max_total_threads_per_threadgroup": 16, "payload_memory_length": 64})
        self.assertEqual(m["mesh_descriptor"], {"payload_memory_length": 64})

    def test_shader_validation_values(self):
        for name, value in (("Default", None), ("Disabled", 1), ("Enabled", 2)):
            s = script()
            s["pipeline_descriptors"]["compute_pipeline_descriptors"][0]["options"]["shader_validation"] = name
            canon = self.air(s)[0]["canonical"]["compute"]["compute_descriptor"]
            self.assertEqual(canon.get("function_options", {}).get("shader_validation"), value, name)

    def test_canonical_drops_defaults(self):
        s = script()
        cp = s["pipeline_descriptors"]["compute_pipeline_descriptors"]
        cp[1].update(max_total_threads_per_threadgroup=0, support_binary_linking=False)
        out = self.air(s)
        self.assertEqual(out[1]["canonical"], {"compute": {"compute_function": "addc7"}})

    def test_flatbuffer_round_trip(self):
        d = self.dir / "airp"
        d.mkdir()
        want = self.air()
        m4("encode", self.dir / "s.mtl4-json", d)
        files = sorted(d.glob("*.airp"), key=lambda p: int(p.stem))
        self.assertEqual(len(files), len(want))
        for f, w in zip(files, want):
            self.assertEqual(f.read_bytes()[4:8], b"AIRP")
            got = lines(m4("airp", f))[0]
            self.assertEqual(got["canonical"], w["canonical"])   # a flatbuffer has no fields at their defaults


class Archive(Workdir):
    SUB = 355

    def build(self, s=None, sub=None, name="ours.bin"):
        self.libraries()
        out = self.dir / name
        m4("archive", self.write("s.mtl4-json", s or script()), self.dir, out, sub or self.SUB)
        return out

    def test_layout(self):
        data = self.build().read_bytes()
        cpu, sub, ftype, owners, notes = macho(data)
        self.assertEqual((cpu, sub, ftype), (0x01000013, self.SUB, 13))
        self.assertEqual(owners, ["AIR_METALLIB", "AIR_MODULE", "AIR_DESCRIPTOR", "AIR_OBJECT", "AIR_OBJECT_INDEX",
                                  "AIR_PIPELINE", "AIR_HASHES", "AIR_STRTABLE"])
        # the libraries by MD5, as applegpu-nt orders them (not the script's order), each an external file by path
        md5 = {lib: hashlib.md5((self.dir / f"{lib.lower()}.metallib").read_bytes()).digest() for lib in FUNCTIONS}
        libs = table(data, "AIR_METALLIB")
        self.assertEqual([e[:16] for e in libs], sorted(md5.values()))
        self.assertTrue(all(struct.unpack_from("<Q", e, 32)[0] == 1 for e in libs))
        # each module (a function's bitcode hash) names its own library
        modules, _ = libraries_of_modules(data)
        want = {hashlib.sha256(f.encode()).digest(): md5[lib] for lib, fs in FUNCTIONS.items() for f in fs}
        self.assertTrue(modules and all(want[h] == m for h, m in modules.items()), modules)
        off, _ = notes["AIR_PIPELINE"]
        self.assertEqual(struct.unpack_from("<QQ", data, off)[1], pipelines(script()))
        # the binary function: an object of op's module and the visible function script (aligned to 4), no pipeline's
        ds = descriptors(data)
        self.assertEqual([d for d in ds if d[1] == 4], [(AIRF_VISIBLE, 4)])
        self.assertTrue(all(d[0][4:8] == b"AIRP" and d[1] == 16 for d in ds if d[1] != 4))
        airf = [i for i, d in enumerate(ds) if d[1] == 4][0]
        objs = [struct.unpack_from("<II", e) for e in table(data, "AIR_OBJECT")]
        mods = [e[:32] for e in table(data, "AIR_MODULE")]
        self.assertEqual([mods[m] for m, d in objs if d == airf], [hashlib.sha256(b"op").digest()])

    def test_read_and_find(self):
        a = self.build()
        got = json.loads(m4("read", a).stdout)
        self.assertEqual(got["slices"], 1)
        self.assertEqual(len(got["pipelines"]), pipelines(script()))
        found = self.find(a, script())
        self.assertEqual(sorted(found), list(range(pipelines(script()))))

    def test_binary_functions(self):
        a = self.build()
        self.assertEqual(json.loads(m4("read", a).stdout)["functions"], 1)
        q = self.write("q.mtl4-json", script())
        self.assertEqual(json.loads(m4("find-functions", a, q, self.dir).stdout), [0])
        # another build of op (other bitcode) is not found; a specialized function's hash is unknown (-2)
        s = script()
        s["binary_function_descriptors"] = [{"function_descriptor": "op"}, {"function_descriptor": "c7"}]
        self.write("b.metallib", metallib(FUNCTIONS["B"], b"other build"))
        self.assertEqual(json.loads(m4("find-functions", a, self.write("q.mtl4-json", s), self.dir).stdout),
                         [-1, -2])
        # binary functions alone; a specialized one is written without a module (its bitcode is Apple's to make)
        s["pipeline_descriptors"] = {}
        a = self.build(s, name="functions.bin")
        got = json.loads(m4("read", a).stdout)
        self.assertEqual((len(got["pipelines"]), got["functions"]), (0, 1))
        self.assertEqual(json.loads(m4("find-functions", a, self.write("q.mtl4-json", s), self.dir).stdout), [0, -2])
        # nothing at all is an error
        del s["binary_function_descriptors"]
        r = m4("archive", self.write("e.mtl4-json", s), self.dir, self.dir / "e.bin", self.SUB, ok=(1,))
        self.assertIn("no pipelines and no binary functions", r.stderr)

    def test_misses(self):
        a = self.build()
        s = script()
        cases = [
            ("compute_pipeline_descriptors", 0, {"max_total_threads_per_threadgroup": 128}),
            ("compute_pipeline_descriptors", 0, {"support_binary_linking": False}),
            ("compute_pipeline_descriptors", 1, {"compute_function_descriptor": "addk"}),
            ("render_pipeline_descriptors", 0, {"raster_sample_count": 1}),
            ("render_pipeline_descriptors", 0, {"color_attachments": [{"pixel_format": "RGBA8Unorm"}]}),
            ("tile_render_pipeline_descriptors", 0, {"threadgroup_size_matches_tile_size": False}),
            ("mesh_render_pipeline_descriptors", 0, {"payload_memory_length": 32}),
        ]
        order = [k for k, v in s["pipeline_descriptors"].items() for _ in v]
        for kind, i, fields in cases:
            with self.subTest(kind=kind, fields=fields):
                found = self.find(a, changed(s, kind, i, **fields))
                at = order.index(kind) + i
                self.assertEqual(found[at], -1)
                self.assertTrue(all(f >= 0 for j, f in enumerate(found) if j != at))

    def test_function_hash_must_match(self):
        """A library whose functions are other code (same names, other hashes) finds nothing that uses them."""
        a = self.build()
        self.libraries(salt=b"other build")
        # every pipeline has a function of library K; a specialized function is found by its name (its module is
        # the specialized one, whose hash is Apple's compiler's to make), so its pipelines c7 and cn still are
        found = self.find(a, script())
        self.assertEqual([i for i, f in enumerate(found) if f >= 0], [1, 2])

    def test_universal_archive_is_the_union_of_its_slices(self):
        s = script()
        first, second = json.loads(json.dumps(s)), json.loads(json.dumps(s))
        for k in first["pipeline_descriptors"]:
            first["pipeline_descriptors"][k] = s["pipeline_descriptors"][k][:1]
            second["pipeline_descriptors"][k] = s["pipeline_descriptors"][k][1:]
        second["pipeline_descriptors"] = {k: v for k, v in second["pipeline_descriptors"].items() if v}
        a = self.build(first, 419, "a.bin").read_bytes()
        b = self.build(second, 355, "b.bin").read_bytes()
        u = self.write("u.bin", fat([a, b]))
        got = json.loads(m4("read", u).stdout)
        self.assertEqual((got["slices"], len(got["pipelines"])), (2, pipelines(s)))
        self.assertTrue(all(f >= 0 for f in self.find(u, s)))

    def test_malformed_archives_are_errors(self):
        data = self.build().read_bytes()
        rng = random.Random(4)
        variants = [b"", b"not an archive", data[:31], data[:len(data) // 2], data[:-1]]
        variants += [data[:n] for n in range(0, len(data), max(1, len(data) // 64))]
        for _ in range(300):
            v = bytearray(data)
            for _ in range(rng.randint(1, 4)):
                v[rng.randrange(len(v))] = rng.randrange(256)
            variants.append(bytes(v))
        for at in range(0, min(0x300, len(data) - 8), 8):   # load commands and table headers: big values
            v = bytearray(data)
            struct.pack_into("<Q", v, at, 0xFFFFFFFFFFFFFFF0)
            variants.append(bytes(v))
        variants.append(fat([data, b"\xcf\xfa\xed\xfe" + bytes(64)]))
        for v in variants:
            m4("read", self.write("m.bin", v), ok=(0, 1))


def mtlb(functions, mdsz=True):
    """A metallib laid out as Apple writes one (metal2vulkan's container/mtlb.rs): header, function list (NAME, TYPE,
    HASH, MDSZ, OFFT, VERS), an empty public and private metadata record a function, and a 32-byte module a function.
    `mdsz` False: format 2.2's entries, without MDSZ (a module then runs to the next one's start)."""
    mods = [name.encode().ljust(32, b"#") for name in functions]
    entries = b""
    for i, name in enumerate(functions):
        nb = name.encode() + b"\0"
        t = b"NAME" + struct.pack("<H", len(nb)) + nb + b"TYPE" + struct.pack("<HB", 1, 5)
        t += b"HASH" + struct.pack("<H", 32) + hashlib.sha256(mods[i]).digest()
        if mdsz:
            t += b"MDSZ" + struct.pack("<HQ", 8, len(mods[i]))
        t += b"OFFT" + struct.pack("<HQQQ", 24, 8 * i, 8 * i, 32 * i) + b"VERS" + struct.pack("<H4H", 8, 2, 7, 3, 2)
        t += b"ENDT"
        entries += struct.pack("<I", 4 + len(t)) + t
    record = struct.pack("<I", 4) + b"ENDT"
    meta = record * len(functions)
    fo = 0x58
    po = fo + 4 + len(entries)
    bo = po + 2 * len(meta)
    head = bytearray(fo)
    head[:4] = b"MTLB"
    struct.pack_into("<HHHBB", head, 4, 0x8001, 2, 2, 0, 0x87)
    struct.pack_into("<9Q", head, 16, bo + 32 * len(mods), fo, len(entries), po, len(meta), po + len(meta),
                     len(meta), bo, 32 * len(mods))
    return bytes(head) + struct.pack("<I", len(functions)) + entries + meta + meta + b"".join(mods)


def list_entries(data):
    """The function list entries of a metallib, as bytes, in list order."""
    (fo,) = struct.unpack_from("<Q", data, 0x18)
    (count,) = struct.unpack_from("<I", data, fo)
    at, out = fo + 4, []
    for _ in range(count):
        (size,) = struct.unpack_from("<I", data, at)
        out.append(data[at:at + size])
        at += size
    return out


def entry_tags(entry):
    """(fourcc, value) of each tag of a function list entry, ENDT last."""
    p, out = 4, []
    while entry[p:p + 4] != b"ENDT":
        (tl,) = struct.unpack_from("<H", entry, p + 4)
        out.append((entry[p:p + 4].decode(), entry[p + 6:p + 6 + tl]))
        p += 6 + tl
    assert p + 4 == len(entry), "ENDT is not the entry's end"
    return out


class MetallibOne(Workdir):
    """m4_metallib_one: the metallib a linked function is sent to metalhostd in (simshim_link.m lk_send). The host's
    deserializer makes a function of a variant's metallib only when it lists exactly one."""

    NAMES = ["addk", "op3", "op5", "callf"]

    def one(self, data, name, ok=(0,)):
        return m4("one", self.write("l.metallib", data), name, self.dir / "out.metallib", ok=ok)

    def check(self, src, i, mdsz):
        name = self.NAMES[i]
        self.assertEqual(lines(self.one(src, name)), [{"index": i}])
        out = (self.dir / "out.metallib").read_bytes()
        (fo, size) = struct.unpack_from("<QQ", src, 0x18)
        # only the list changed: the header (its offsets and sizes), the sections and their records are as they were
        self.assertEqual(len(out), len(src))
        self.assertEqual(out[:fo], src[:fo])
        self.assertEqual(out[fo + 4 + size:], src[fo + 4 + size:])
        entries = list_entries(out)
        self.assertEqual(len(entries), 1)
        self.assertEqual(len(entries[0]), size)
        tags = entry_tags(entries[0])
        was = entry_tags(list_entries(src)[i])
        self.assertEqual(tags[:len(was)], was)
        rest = tags[len(was):]
        if not mdsz:
            self.assertEqual(rest[0], ("MDSZ", struct.pack("<Q", 32)))
            rest = rest[1:]
        self.assertTrue(all(t == "XPAD" and v == bytes(len(v)) for t, v in rest), rest)

    def test_only_the_function_is_listed(self):
        src = mtlb(self.NAMES)
        for i, name in enumerate(self.NAMES):
            with self.subTest(name=name):
                self.check(src, i, True)

    def test_mdsz_where_there_was_none(self):
        # format 2.2: a module runs to the next one's start, and the next one is no longer listed
        src = mtlb(self.NAMES, mdsz=False)
        for i, name in enumerate(self.NAMES):
            with self.subTest(name=name):
                self.check(src, i, False)

    def test_padding_of_any_size(self):
        names = ["f%d" % i for i in range(2000)]  # a list past one XPAD tag's 65535 bytes
        src = mtlb(names)
        self.assertGreater(struct.unpack_from("<Q", src, 0x20)[0], 3 * 65535)
        for i in (0, 999, 1999):
            self.assertEqual(lines(self.one(src, names[i])), [{"index": i}])
            entries = list_entries((self.dir / "out.metallib").read_bytes())
            self.assertEqual(len(entries), 1)
            self.assertEqual(entry_tags(entries[0])[0], ("NAME", names[i].encode() + b"\0"))

    def test_a_library_of_that_function_alone_is_copied(self):
        src = mtlb(["op3"], mdsz=False)
        self.assertEqual(lines(self.one(src, "op3")), [{"index": 0}])
        self.assertEqual((self.dir / "out.metallib").read_bytes(), src)

    def test_names_match_whole(self):
        src = mtlb(["addk", "add", "ad"])
        self.assertEqual(lines(self.one(src, "add")), [{"index": 1}])
        self.assertEqual(lines(self.one(src, "ad")), [{"index": 2}])
        self.assertIn("its library lists no function addk2", self.one(src, "addk2", ok=(1,)).stderr)

    def test_malformed_libraries_are_errors(self):
        good = mtlb(["a", "b"])
        (fo,) = struct.unpack_from("<Q", good, 0x18)

        def patched(at, fmt, *v):
            b = bytearray(good)
            struct.pack_into(fmt, b, at, *v)
            return bytes(b)

        first = fo + 4
        (size0,) = struct.unpack_from("<I", good, first)
        no_endt = bytearray(good)
        no_endt[first + size0 - 4:first + size0] = b"XXXX"
        no_offt = bytearray(mtlb(["a", "b"], mdsz=False))
        k = no_offt.index(b"OFFT")
        no_offt[k:k + 4] = b"OFFX"
        for why, data, err in (("empty", b"", "not a metallib"), ("not MTLB", b"MTLX" + good[4:], "not a metallib"),
                               ("short header", good[:0x40], "not a metallib"),
                               ("list past the file", patched(0x18, "<Q", len(good)), "starts past the file"),
                               ("entry past the file", patched(first, "<I", 1 << 20), "(entry 0)"),
                               ("entry under 8 bytes", patched(first, "<I", 4), "(entry 0)"),
                               ("entry without ENDT", bytes(no_endt), "(entry 0)"),
                               ("list size", patched(0x20, "<Q", 12), "its entries take"),
                               ("no MDSZ, no OFFT", bytes(no_offt), "no MDSZ and no bitcode offset")):
            with self.subTest(why):
                self.assertIn(err, self.one(data, "a", ok=(1,)).stderr)


class AppleToolchain(Workdir):
    """Apple's applegpu-nt (through x86sim), for every chip."""

    @classmethod
    def setUpClass(cls):
        try:
            case.x86sim()
        except FileNotFoundError:
            raise unittest.SkipTest("no x86sim (Apple's toolchain)")
        cls.k = case.compile_metal(K_SOURCE)
        cls.b = case.compile_metal(B_SOURCE)

    def setUp(self):
        super().setUp()
        self.write("k.metallib", self.k)
        self.write("b.metallib", self.b)
        c = [json.loads(m4("constant", t, data.hex()).stdout) for t, data in
             ((16, struct.pack("<e", 1.0)), (4, struct.pack("<2f", 1, 2)), (53, b"\1"), (29, struct.pack("<i", -2)))]
        for i, e in enumerate(c):
            e.update({"id_type": "FunctionConstantIndex", "id": {"data": i + 1}})
        self.script = script(half_constants=c)

    def applegpu(self, chip, s, *args):
        """Our script (as m4tool writes it back) through applegpu-nt; its output file, or the error."""
        ours = m4("script", self.write("in.mtl4-json", s)).stdout
        self.write("p.mtl4-json", ours)
        out = self.dir / f"apple-{chip}.bin"
        r = subprocess.run([case.x86sim(), "tool", "applegpu-nt", "-arch", f"applegpu_{chip}", "-platform_version",
                            "macos", "27.3", "27.3", *args, "-N", "p.mtl4-json", *([] if args else ["-o", out.name])],
                           cwd=self.dir, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"applegpu-nt {chip}: {r.stderr[-2000:]}")
        return out

    def test_apple_archives(self):
        s, n = self.script, pipelines(self.script)
        slices = []
        for chip in CHIPS:
            with self.subTest(chip=chip):
                a = self.applegpu(chip, s)
                data = a.read_bytes()
                slices.append(data)
                got = json.loads(m4("read", a).stdout)
                self.assertEqual((len(got["pipelines"]), got["functions"]), (n, 1))
                self.assertEqual(sorted(self.find(a, s)), list(range(n)))
                q = self.write("q.mtl4-json", s)
                self.assertEqual(json.loads(m4("find-functions", a, q, self.dir).stdout), [0])
                for kind, i, fields in (("compute_pipeline_descriptors", 0, {"max_total_threads_per_threadgroup": 32}),
                                        ("render_pipeline_descriptors", 0, {"raster_sample_count": 2}),
                                        ("mesh_render_pipeline_descriptors", 0, {"payload_memory_length": 16})):
                    self.assertIn(-1, self.find(a, changed(s, kind, i, **fields)))
                # ours, for the same chip: Apple's layout, and it holds the same pipelines
                cpu, sub, ftype, owners, _ = macho(data)
                ours = self.dir / f"ours-{chip}.bin"
                m4("archive", self.dir / "p.mtl4-json", self.dir, ours, sub)
                self.assertEqual(macho(ours.read_bytes())[:4], (cpu, sub, ftype, owners))
                self.assertEqual(sorted(self.find(ours, s)), list(range(n)))
                self.assertEqual(json.loads(m4("find-functions", ours, q, self.dir).stdout), [0])
                # Apple's library order (by MD5) and the library of each module (Apple's also has the specialized
                # functions' modules, in libraries it embeds)
                mine, theirs = libraries_of_modules(ours.read_bytes()), libraries_of_modules(data)
                self.assertEqual(mine[1], theirs[1])
                self.assertEqual(mine[0], {h: m for h, m in theirs[0].items() if h in mine[0]})
                # the binary function's Air.FunctionScript
                self.assertEqual([d for d in descriptors(data) if d[1] == 4], [(AIRF_VISIBLE, 4)])
                theirs = sorted(json.dumps(p["canonical"], sort_keys=True) for p in got["pipelines"])
                mine = sorted(json.dumps(p["canonical"], sort_keys=True)
                              for p in json.loads(m4("read", ours).stdout)["pipelines"])
                self.assertEqual(mine, theirs)
        u = self.write("universal.bin", fat(slices))
        got = json.loads(m4("read", u).stdout)
        self.assertEqual(got["slices"], len(CHIPS))
        self.assertEqual(sorted(self.find(u, s)), list(range(n)))

    def test_air_pipeline_scripts_are_applegpu_nts(self):
        """applegpu-nt's own Air pipeline scripts (-stop-after metal-script -save-temps) are ours."""
        want = sorted(json.dumps(o["canonical"], sort_keys=True)
                      for o in lines(m4("air", self.write("s.mtl4-json", self.script))))
        for chip in CHIPS:
            with self.subTest(chip=chip):
                for f in [*self.dir.glob("*.airp"), *self.dir.glob("*.airf")]:
                    f.unlink()
                self.applegpu(chip, self.script, "-stop-after", "metal-script", "-save-temps")
                files = sorted(self.dir.glob("*.airp"))
                self.assertEqual(len(files), len(want))
                got = sorted(json.dumps(o["canonical"], sort_keys=True) for o in lines(m4("airp", *files)))
                self.assertEqual(got, want)
                self.assertEqual([f.read_bytes() for f in self.dir.glob("*.airf")], [AIRF_VISIBLE])

    def test_apple_rejects_a_mistyped_constant(self):
        """applegpu-nt checks constant value types, so its taking ours means they are right."""
        s = json.loads(json.dumps(self.script))
        s["function_descriptors"]["specialized_function_descriptors"][-1]["constant_values"][0].update(
            value_type="ConstantUInt", value={"data": 1})
        self.write("p.mtl4-json", m4("script", self.write("in.mtl4-json", s)).stdout)
        r = subprocess.run([case.x86sim(), "tool", "applegpu-nt", "-arch", "applegpu_g17s", "-platform_version",
                            "macos", "27.3", "27.3", "-N", "p.mtl4-json", "-o", "bad.bin"],
                           cwd=self.dir, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("function constant", r.stderr)


if __name__ == "__main__":
    unittest.main()

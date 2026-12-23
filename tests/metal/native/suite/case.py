"""Case builder: records the wire requests of one scene and the checks of its expected pixels."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import formats
from formats import FORMATS
import wire
from wire import u32, u64, f32, text

PRELUDE = "#include <metal_stdlib>\n#include <simd/simd.h>\nusing namespace metal;\n"
CACHE = Path(os.environ.get("S3D_METAL_CACHE", Path.home() / ".cache/isim/suite-metal"))
TARGET = os.environ.get("S3D_METAL_TARGET", "air64-apple-ios26.0-simulator")


def x86sim():
    """Apple's toolchain launcher: $S3D_X86SIM, else PATH."""
    for cand in (os.environ.get("S3D_X86SIM"), shutil.which("x86sim")):
        if cand and Path(cand).exists():
            return cand
    raise FileNotFoundError("x86sim not found (set S3D_X86SIM)")


STAGES = {"vertex": "vs", "fragment": "fs", "kernel": "cs", "mesh": "ms", "object": "os", "tile": "ts",
          "visible": "vf", "intersection": "is"}
WIRE_STAGES = ("vertex", "fragment", "kernel", "mesh", "object", "tile")   # stages the wire's LIB_NEW/FUNC_NEW users consume
APPLE_KINDS = ("render", "compute", "tile_render", "mesh_render")


# Build inputs that are not in git (a case module records each one it used); build.py prints them.
BUILD_INPUTS = {}


def compile_metal(source, extra=()):
    """One-function library, as the simulator sends it. Compiled with Apple's toolchain via x86sim."""
    key = hashlib.sha256((TARGET + "\0" + " ".join(extra) + "\0" + source).encode()).hexdigest()
    out = CACHE / f"{key}.metallib"
    if out.exists():
        return out.read_bytes()
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        (Path(tmp) / "s.metal").write_text(source)
        for args in (["metal", "-target", TARGET, *extra, "-c", "s.metal", "-o", "s.air"],
                     ["metallib", "s.air", "-o", "s.metallib"]):
            r = subprocess.run([x86sim(), "tool", *args], cwd=tmp, capture_output=True, text=True)
            if r.returncode:
                raise ValueError(f"metal compile failed:\n{r.stderr or r.stdout}\n--- source ---\n{source}")
        data = (Path(tmp) / "s.metallib").read_bytes()
    tmp_out = out.with_suffix(".tmp")
    tmp_out.write_bytes(data)
    tmp_out.replace(out)
    return data


def flatten(items):
    for i in items:
        if isinstance(i, (list, tuple)):
            yield from flatten(i)
        else:
            yield i


class Color:
    """One colour attachment of a render pipeline descriptor."""

    def __init__(self, fmt, blend=False, src="One", dst="Zero", op="Add", src_a=None, dst_a=None, op_a=None,
                 mask=15):
        self.fmt = FORMATS[fmt] if isinstance(fmt, str) else fmt
        self.blend, self.src, self.dst, self.op = blend, src, dst, op
        self.src_a, self.dst_a, self.op_a = src_a or src, dst_a or dst, op_a or op
        self.mask = mask

    def encode(self):
        B, O = wire.BLEND, wire.BLEND_OP
        return u32(self.fmt.raw, int(self.blend), B[self.src], B[self.dst], O[self.op], B[self.src_a], B[self.dst_a],
                   O[self.op_a], self.mask, 0)


def _color_script(self):
    """This attachment as an Apple pipeline-script colour attachment."""
    out = {"pixel_format": self.fmt.name}
    if self.blend:
        out.update(blending_enabled=True, source_rgb_blend_factor=self.src, destination_rgb_blend_factor=self.dst,
                   rgb_blend_operation=self.op, source_alpha_blend_factor=self.src_a,
                   destination_alpha_blend_factor=self.dst_a, alpha_blend_operation=self.op_a)
    return out


Color.script = _color_script


class Stencil:
    def __init__(self, compare="Always", fail="Keep", depth_fail="Keep", passed="Keep", read=0xff, write=0xff):
        self.__dict__.update(compare=compare, fail=fail, depth_fail=depth_fail, passed=passed, read=read, write=write)

    def encode(self):
        S = wire.STENCIL_OP
        return u32(1, wire.COMPARE[self.compare], S[self.fail], S[self.depth_fail], S[self.passed], self.read,
                   self.write, 0)


class VertexDescriptor:
    def __init__(self, layouts, attributes):
        """layouts: [(buffer index, stride, step function, step rate)]; attributes: [(index, format, offset, buffer)]"""
        self.layouts, self.attributes = layouts, attributes

    def encode(self):
        body = u32(1, len(self.layouts), len(self.attributes))
        for index, stride, step, rate in self.layouts:
            body += u32(index, stride, step, rate)
        for index, fmt, offset, buf in self.attributes:
            body += u32(index, wire.VF[fmt] if isinstance(fmt, str) else fmt, offset, buf)
        return body


class StageInput:
    """A kernel's stage input descriptor (MTLComputePipelineDescriptor.stageInputDescriptor)."""

    STEPS = {wire.STEP_CONSTANT: "Constant", wire.STEP_GRID_X: "ThreadPositionInGridX",
             wire.STEP_GRID_Y: "ThreadPositionInGridY", wire.STEP_GRID_X_INDEXED: "ThreadPositionInGridXIndexed",
             wire.STEP_GRID_Y_INDEXED: "ThreadPositionInGridYIndexed"}

    def __init__(self, layouts, attributes, index_type=wire.U16, index_buffer=0):
        """layouts: [(buffer index, stride or wire.STRIDE_DYNAMIC, step function, step rate)], one per buffer an
        attribute reads; attributes: [(index, format, offset, buffer)]; index_type: MTLIndexType (Metal's default
        UInt16)."""
        if {a[3] for a in attributes} != {l[0] for l in layouts}:
            raise ValueError("stage input layouts disagree with attributes")
        self.layouts, self.attributes = sorted(layouts), sorted(attributes)
        self.index_type, self.index_buffer = index_type, index_buffer

    @staticmethod
    def _format(fmt):
        return wire.VF[fmt] if isinstance(fmt, str) else fmt

    def encode(self):
        """VKMTL_CPS_NEW's trailing stage input (metalhostd vk_put_stage_input): layouts by buffer index, attributes
        by attribute index; a dynamic stride travels as ~0."""
        body = u32(1, self.index_type, self.index_buffer, len(self.layouts), len(self.attributes), 0)
        for index, stride, step, rate in self.layouts:
            body += u32(index, stride, step, rate)
        for index, fmt, offset, buf in self.attributes:
            body += u32(index, self._format(fmt), offset, buf)
        return body

    def script(self):
        """Apple's stage_input_descriptor (positional; slots in between take Metal's defaults)."""
        formats = {v: k for k, v in wire.VF.items()}
        by_buffer = {l[0]: l for l in self.layouts}
        by_index = {a[0]: a for a in self.attributes}
        layouts = []
        for i in range(max(by_buffer) + 1):
            if i not in by_buffer:
                layouts.append({"stride": 0, "step_rate": 1, "step_function": "PerVertex"})
                continue
            _, stride, step, rate = by_buffer[i]
            layouts.append({"stride": (1 << 64) - 1 if stride == wire.STRIDE_DYNAMIC else stride,
                            "step_rate": rate, "step_function": self.STEPS[step]})
        attributes = []
        for i in range(max(by_index) + 1):
            if i not in by_index:
                attributes.append({"format": "Invalid", "offset": 0, "buffer_index": 0})
                continue
            _, fmt, offset, buf = by_index[i]
            attributes.append({"format": formats[self._format(fmt)], "offset": offset, "buffer_index": buf})
        return {"index_type": ["UInt16", "UInt32"][self.index_type], "layouts": layouts, "attributes": attributes}


class Case:
    def __init__(self, name, family, about, w=64, h=64):
        if not re.fullmatch(r"[a-z0-9_]+", name):
            raise ValueError(f"bad case name {name}")
        self.name, self.family, self.about, self.w, self.h = name, family, about, w, h
        self.records = []
        self.ids = 0x100
        self.queue = self.new_id()
        self.records.append((wire.QUEUE_NEW, u64(self.queue)))
        self.cbs = 0
        self.pipelines = []
        self.computes = []
        self.checks = []
        self.functions = {}
        self.requires_ = []
        self.refused = None      # the log line of a scene that must be refused: build.py keeps it out of the cases
        self.apple_items = []
        self.mtl4_scripts = []   # applegpu-nt .mtl4-json scripts (Metal 4 function/pipeline descriptors)

    # objects
    def new_id(self):
        self.ids += 1
        return self.ids

    def note(self, s):
        self.records.append((wire.P_NOTE, s.encode()))

    def function(self, source, stage, constants=(), extra=(), wire_ok=None):
        """`source` defines exactly one entry point named `@FN@`; returns the function id.
        WIRE_STAGES use the wire by default. Linked visible and intersection functions
        opt in with wire_ok=True. Other entries are for the offline precheck.
        constants: [(index or name, MTLDataType name, bytes)]. extra: extra `metal` front-end flags."""
        tag = STAGES[stage]
        n = sum(1 for v in self.functions.values() if v[1] == stage)
        name = f"s3d_{self.name}_{tag}{n}"
        src = PRELUDE + source.replace("@FN@", name)
        lib, fn = self.new_id(), self.new_id()
        data = compile_metal(src, tuple(extra))
        if wire_ok if wire_ok is not None else stage in WIRE_STAGES:
            self.records.append((wire.LIB_NEW, u64(lib, len(data)) + data))
            body = u64(fn, lib) + u32(len(name), len(constants)) + name.encode()
            for key, ty, value in constants:
                cname = key if isinstance(key, str) else ""
                index = 0xffffffff if isinstance(key, str) else key
                body += u32(index, wire.DT[ty], len(value), len(cname)) + cname.encode() + value
            self.records.append((wire.FUNC_NEW, body))
        self.functions[fn] = (name, stage, src, tuple(extra))
        return fn

    def release_function(self, fn):
        """OBJ_DEL of function `fn` and then of the library function() made it from (the id just before it), as an
        app's ARC releases both once its pipeline is made: the pipeline must still draw."""
        self.records.append((wire.OBJ_DEL, u64(fn)))
        self.records.append((wire.OBJ_DEL, u64(fn - 1)))

    def compute_pipeline(self, fn, max_total=0, multiple=False, apple=None, stage_input=None):
        """CPS_NEW for a kernel function; returns the pipeline id. `stage_input` (a StageInput) appends the
        kernel's stage input descriptor, as metalhostd sends a [[stage_in]] kernel's."""
        pid = self.new_id()
        body = u64(pid, fn) + u32(max_total, int(multiple))
        if stage_input is not None:
            body += stage_input.encode()
            apple = dict(apple or {}, stage_input_descriptor=stage_input.script())
        self.records.append((wire.CPS_NEW, body))
        self.computes.append(self.functions[fn][0])
        if self.family == "modern":
            self.apple("compute", compute_function=fn, **(apple or {}))
        return pid

    def compute_pipeline_linked(self, fn, linked, max_total=0, multiple=False):
        """CPS_NEW_LINKED: a kernel with MTLLinkedFunctions.functions (visible or intersection functions, by id)."""
        pid = self.new_id()
        self.records.append((wire.CPS_NEW_LINKED, u64(pid, fn) + u32(max_total, int(multiple), len(linked))
                             + u64(*linked)))
        self.computes.append(self.functions[fn][0])
        if self.family == "modern":
            self.apple("compute", compute_function=fn, linked_functions={"functions": list(linked)})
        return pid

    def compute_pipeline_link(self, fn, functions=(), private=(), binary=(), groups=None, max_total=0,
                              multiple=False):
        """CPS_LINK (request 70): a kernel with every list of its MTLLinkedFunctions (visible functions, by id):
        functions, privateFunctions, binaryFunctions and groups ({name: ids}), as metalhostd sends a pipeline the app
        made with them (host/metalhostd/vkmtl.m). Its tables hold functions, then binaryFunctions."""
        pid = self.new_id()
        self.records.append((wire.CPS_LINK, u64(pid, fn) + u32(max_total, int(multiple))
                             + wire.linked(functions, private, binary, groups)))
        self.computes.append(self.functions[fn][0])
        if self.family == "modern":
            # the worker's view (batch.py): binary functions are compiled with the table's functions
            entry = {}
            if functions or binary:
                entry["functions"] = list(functions) + list(binary)
            if private:
                entry["private_functions"] = list(private)
            self.apple("compute", compute_function=fn, linked_functions=entry)
        return pid

    def function_table(self, pso, functions, stage=None):
        """newVisibleFunctionTableWithDescriptor (functionCount = len(functions)) on a linked compute
        pipeline, or with `stage` (wire.FRAGMENT) newVisibleFunctionTableWithDescriptor:stage: on a render
        pipeline made with fragment linked functions, then setFunction:atIndex: with functionHandleWithFunction:
        (functionHandleWithFunction:stage:) of each function id."""
        tid = self.new_id()
        if stage is None:
            self.records.append((wire.VFT_NEW, u64(tid, pso) + u32(len(functions))))
        else:
            self.records.append((wire.VFT_NEW_RENDER, u64(tid, pso) + u32(stage, len(functions))))
        self.records.append((wire.VFT_SET, u64(tid) + u32(0, len(functions)) + u64(*functions)))
        return tid

    def function_table_set(self, tid, functions):
        """setFunction:atIndex: again on a table of simshim_link.m: metalhostd sends its entries whole (VFT_SET from
        index 0) at the table's next bind, before the command buffer that binds it."""
        self.records.append((wire.VFT_SET, u64(tid) + u32(0, len(functions)) + u64(*functions)))

    def intersection_table(self, pso, functions, buffers=()):
        """newIntersectionFunctionTableWithDescriptor (functionCount = len(functions)) on a linked compute
        pipeline, setFunction:atIndex: with functionHandleWithFunction: of each function id, then
        setBuffer:offset:atIndex: for each (index, buffer, offset)."""
        tid = self.new_id()
        self.records.append((wire.IFT_NEW, u64(tid, pso) + u32(len(functions), 0)))
        self.records.append((wire.IFT_SET, u64(tid) + u32(0, len(functions)) + u64(*functions)))
        for index, buf, offset in buffers:
            self.records.append((wire.IFT_SET_BUFFER, u64(tid, buf, offset) + u32(index, 0)))
        return tid

    def tile_pipeline(self, fn=None, colors=(), samples=1, matches=True):
        """TILE_RPS_NEW for newRenderPipelineStateWithTileDescriptor: {u64 id, u64 tile function, 8 x u32 colour
        attachment pixel formats (0: none), u32 rasterSampleCount, u32 threadgroupSizeMatchesTileSize}
        (linux/mtlvk/src/conn/tile.rs); returns the pipeline id. A native build compiles the tile function with
        Apple's compiler (tests/metal/native/tile.py) and dispatchThreadsPerTile runs it; a plain build refuses it
        by name. Without `fn`, the request an older client sends (no body), which mtlvk refuses by name."""
        if fn is None:
            self.records.append((wire.TILE_RPS_NEW, b""))
            return 0
        pid = self.new_id()
        raws = [(FORMATS[c] if isinstance(c, str) else c).raw for c in colors]
        self.records.append((wire.TILE_RPS_NEW, u64(pid, fn) + u32(*(raws + [0] * (8 - len(raws))))
                             + u32(samples, int(matches))))
        self.pipelines.append(self.functions[fn][0])
        return pid

    def requires(self, feature, **detail):
        """The next step needs an API the wire does not carry yet: the case fails here, loudly, naming it.
        `detail` spells out the Metal calls (and their arguments) that belong here, as the target."""
        self.records.append((wire.P_REQUIRE, text(feature) + text(json.dumps(detail, sort_keys=True))))
        self.requires_.append(feature)

    def apple(self, kind, **entry):
        """An Apple pipeline-script entry (`<kind>_pipelines` in a .mtlp-json) for the offline backend precheck:
        applegpu-nt compiles it for every chip. Function ids are replaced by their names; lists of ids too."""
        if kind not in APPLE_KINDS:
            raise ValueError(f"apple pipeline kind {kind}")

        def name(v):
            if isinstance(v, int) and v in self.functions:
                return self.functions[v][0]
            if isinstance(v, list):
                return [name(x) for x in v]
            if isinstance(v, dict):
                return {k: name(x) for k, x in v.items()}
            return v
        self.apple_items.append({"kind": kind, "entry": {k: name(v) for k, v in entry.items()}})

    def pipeline(self, vs, fs, colors=(), depth=0, stencil=0, samples=1, a2c=False, a2o=False, raster=True,
                 topo=wire.TOPO_UNSPECIFIED, vd=None, apple=None, tess=None, fragment_linked=(), fragment_link=None):
        """RPS_NEW. `apple` adds fields to the modern family's Apple script entry (e.g.
        max_vertex_amplification_count) that the wire descriptor does not carry. `tess` (a dict of the Apple script's
        tessellation fields, `wire.TESS_FIELDS`) appends RPS_NEW's tessellation block and goes into the Apple entry
        too; without it the message is as before (Metal's defaults). `fragment_linked`: the fragment function's
        MTLLinkedFunctions.functions (visible functions, by id), sent as RPS_LINKED first. `fragment_link`
        ({"functions": ids, "binary": ids}): every list metalhostd carries for the fragment function, sent as RPS_LINK
        (request 71) of the pipeline's id first; its tables hold functions, then binary."""
        if fragment_linked or fragment_link:
            if not fs:
                raise ValueError("fragment linked functions without a fragment function")
            if fragment_linked and fragment_link:
                raise ValueError("RPS_LINKED and RPS_LINK for one pipeline")
        if fragment_linked:
            self.records.append((wire.RPS_LINKED, u32(wire.FRAGMENT, len(fragment_linked)) + u64(*fragment_linked)))
            apple = dict(apple or {}, fragment_linked_functions={"functions": list(fragment_linked)})
        pid = self.new_id()
        if fragment_link:
            table = list(fragment_link.get("functions", ())) + list(fragment_link.get("binary", ()))
            self.records.append((wire.RPS_LINK, u64(pid) + u32(wire.FRAGMENT, 0)
                                 + wire.linked(fragment_link.get("functions", ()), (), fragment_link.get("binary", ()))))
            apple = dict(apple or {}, fragment_linked_functions={"functions": table})
        colors = [c if isinstance(c, Color) or c is None else Color(c) for c in colors]
        body = u64(pid, vs, fs or 0)
        for c in list(colors) + [None] * (8 - len(colors)):
            body += c.encode() if c else bytes(40)
        body += u32(depth, stencil, samples, int(a2c), int(a2o), int(raster), topo)
        body += vd.encode() if vd else u32(0, 0, 0)
        if tess is not None:
            body += wire.tess_block(tess)
        self.records.append((wire.RPS_NEW, body))
        self.pipelines.append([self.functions[vs][0], self.functions[fs][0] if fs else None])
        if self.family == "modern":
            entry = dict(vertex_function=vs, raster_sample_count=samples,
                         color_attachments=[c.script() if c else {"pixel_format": "Invalid"} for c in colors])
            if fs:
                entry["fragment_function"] = fs
            if depth:
                entry["depth_attachment_pixel_format"] = formats.DEPTH_NAME[depth]
            if stencil:
                entry["stencil_attachment_pixel_format"] = formats.DEPTH_NAME[stencil]
            if topo:
                entry["input_primitive_topology"] = ["Unspecified", "Point", "Line", "Triangle"][topo]
            if tess is not None:
                entry.update({k: tess.get(k, default) for k, _, default in wire.TESS_FIELDS})
            self.apple("render", **entry, **(apple or {}))
        return pid

    def mesh_pipeline(self, ms, fs, colors=(), depth=0, stencil=0, samples=1, os_=0, max_object=0, max_mesh=0,
                      max_grid=0, payload=0, a2c=False, a2o=False):
        """MESH_RPS_NEW (linux/mtlvk/src/conn/mesh.rs); the Apple script entry is the case's own c.apple()."""
        pid = self.new_id()
        colors = [c if isinstance(c, Color) or c is None else Color(c) for c in colors]
        body = u64(pid, os_ or 0, ms, fs or 0)
        for c in list(colors) + [None] * (8 - len(colors)):
            body += c.encode() if c else bytes(40)
        body += u32(depth, stencil, samples, int(a2c), int(a2o), 1, max_object, max_mesh, max_grid, payload)
        self.records.append((wire.MESH_RPS_NEW, body))
        self.pipelines.append([self.functions[ms][0], self.functions[fs][0] if fs else None])
        return pid

    def depth_stencil(self, compare="Always", write=False, front=None, back=None):
        did = self.new_id()
        body = u64(did) + u32(wire.COMPARE[compare], int(write))
        for s in (front, back if back is not None else front):
            body += s.encode() if s else bytes(32)
        self.records.append((wire.DSS_NEW, body))
        return did

    def accel(self, size):
        aid = self.new_id()
        self.records.append((wire.AS_NEW, u64(aid, size)))
        return aid

    def buffer(self, data=b"", length=None):
        bid = self.new_id()
        length = length or max(len(data), 16)
        length = (length + 15) & ~15
        self.records.append((wire.BUF_NEW, u64(bid, length, 0, 0) + u32(0, 0)))
        if data:
            self.records.append((wire.BUF_WRITE, u64(bid, 0, len(data)) + data))
        return bid

    def write(self, buf, offset, data):
        self.records.append((wire.BUF_WRITE, u64(buf, offset, len(data)) + data))

    def texture(self, fmt, w=None, h=None, d=1, ttype=wire.TEX_2D, mips=1, samples=1, array=1,
                usage=wire.READ | wire.RENDER_TARGET, storage=wire.PRIVATE, swz=wire.IDENTITY_SWIZZLE):
        tid = self.new_id()
        raw = fmt if isinstance(fmt, int) else (FORMATS[fmt].raw if fmt in FORMATS else formats.DEPTH[fmt])
        if samples > 1 and ttype == wire.TEX_2D:
            ttype = wire.TEX_2D_MS
        desc = wire.texdesc(ttype, raw, w or self.w, h or self.h, d, mips, samples, array, storage, usage, swz)
        self.records.append((wire.TEX_NEW, u64(tid) + desc))
        return tid

    def texture_over(self, buf, fmt, w, h, row, offset=0, usage=wire.READ):
        """A 2D texture over a buffer (MTLBuffer.newTextureWithDescriptor), ``row`` bytes from one row to the next."""
        tid = self.new_id()
        desc = wire.texdesc(wire.TEX_2D, FORMATS[fmt].raw, w, h, storage=wire.SHARED, usage=usage)
        self.records.append((wire.TEX_NEW_BUF, u64(tid, buf) + desc + u64(offset, row) + u32(0, 0)))
        return tid

    # x86Sim Metal 4 sparse (requests 76-79; linux/mtlvk/src/conn/sparse.rs)
    def sparse_pool(self, size, page, kind):
        """A sparse heap's pool (kind wire.SPARSE_HEAP: MTLHeapTypeSparse, which hands out its pages) or a
        placement heap's (wire.SPARSE_PLACEMENT: each update names its pages), of `page`-byte pages."""
        pid = self.new_id()
        self.records.append((wire.SPARSE_POOL_NEW, wire.sparse_pool_new(pid, size, page, kind)))
        return pid

    def sparse_texture(self, fmt, w, h, page, ttype=wire.TEX_2D, mips=1, array=1, d=1, usage=wire.READ):
        """A sparse texture of `page`-byte pages (a sparse heap's or placement sparse), all of it unmapped. Its tile
        and tail answer follow sparse_layout.layout(); check them with check_reply right after."""
        tid = self.new_id()
        raw = fmt if isinstance(fmt, int) else FORMATS[fmt].raw
        desc = wire.texdesc(ttype, raw, w, h, d, mips, 1, array, wire.PRIVATE, usage)
        self.records.append((wire.SPARSE_TEX_NEW, wire.sparse_tex_new(tid, page, desc)))
        return tid

    def sparse_buffer(self, length, page):
        """A placement sparse buffer of `page`-byte tiles, all of it unmapped."""
        bid = self.new_id()
        self.records.append((wire.SPARSE_BUF_NEW, wire.sparse_buf_new(bid, length, page)))
        return bid

    def pool_used(self, pool):
        """SPARSE_POOL_USED: the sparse heap's usedSize, for check_reply (offset wire.SPARSE_POOL_USED_BYTES)."""
        self.records.append((wire.SPARSE_POOL_USED, u64(pool)))

    def check_reply(self, label, offset, data):
        """The last sparse request's reply holds `data` at `offset` (mtlvk suite.rs P_CHECK_REPLY)."""
        self._label(label)
        self.records.append((wire.P_CHECK_REPLY, text(label) + u32(offset, len(data)) + data))
        self.checks.append(label)

    def check_sparse_texture(self, label, tile_w, tile_h, first_mipmap_in_tail, tail_bytes):
        """The last sparse texture's answer: its tile (texels, depth 1), firstMipmapInTail and tailSizeInBytes, as
        Metal answers them for the texture on Apple's GPU."""
        self.check_reply(label + "_first_mipmap_in_tail", wire.SPARSE_TEX_FIRST_IN_TAIL, u32(first_mipmap_in_tail))
        self.check_reply(label + "_tail_and_tile", wire.SPARSE_TEX_TAIL_BYTES, u64(tail_bytes) + u32(tile_w, tile_h, 1))

    def view(self, parent, fmt, ttype=wire.TEX_2D, levels=(0, 1), slices=(0, 1), swz=None):
        vid = self.new_id()
        raw = fmt if isinstance(fmt, int) else (FORMATS[fmt].raw if fmt in FORMATS else formats.DEPTH[fmt])
        body = u64(vid, parent) + u32(raw, ttype) + u64(levels[0], levels[1], slices[0], slices[1])
        body += u32(int(swz is not None), swz or 0)
        self.records.append((wire.TEX_VIEW, body))
        return vid

    def sampler(self, min_f=wire.NEAREST, mag_f=wire.NEAREST, mip=wire.MIP_NONE, address="ClampToEdge",
                address_t=None, address_r=None, border="TransparentBlack", normalized=True, lod_min=0.0,
                lod_max=1000.0, aniso=1, compare=None, reduction=0, lod_bias=0.0):
        sid = self.new_id()
        A = wire.ADDRESS
        body = u64(sid) + u32(min_f, mag_f, mip, A[address], A[address_t or address], A[address_r or address],
                              wire.BORDER[border], int(normalized))
        # MTLCompareFunctionNever (0) is the default: no comparison
        body += f32(lod_min, lod_max) + u32(0, aniso, wire.COMPARE[compare] if compare else 0)
        if reduction or lod_bias:
            body += u32(0, reduction) + f32(lod_bias)
        self.records.append((wire.SAMPLER_NEW, body))
        return sid

    def upload(self, tex, data, w, h, d=1, x=0, y=0, z=0, level=0, slice=0, bpr=None, bpi=None):
        bpr = bpr if bpr is not None else len(data) // (h * d)
        bpi = bpi if bpi is not None else bpr * h
        body = u64(tex) + wire.region(x, y, z, w, h, d) + u32(level, slice) + u64(bpr, bpi, len(data)) + data
        self.records.append((wire.TEX_REPLACE, body))

    def patch(self, buf, offset, obj, add=0, width=8):
        self.records.append((wire.P_PATCH, u64(buf, offset, obj, add) + u32(width, 0)))

    def commit(self, *cmds, timed=None):
        """One command buffer; waits for its completion. With `timed` (a check label), mtlvk prints the command
        buffer's GPU time and the barriers it placed in it under that name (a measurement, never a check)."""
        self.commit_together([cmds], timed)

    def commit_together(self, buffers, timed=None):
        """`commit` of several command buffers, all committed before the first wait."""
        for cmds in buffers:
            cmds = list(flatten(cmds))
            self.cbs += 1
            self.records.append((wire.CB_COMMIT, u64(self.queue, 0x10000 + self.cbs) + u32(len(cmds), 0) + b"".join(cmds)))
        self.records.append((wire.P_WAIT, u32(len(buffers), 20000) + (b"" if timed is None else text(self._label(timed)))))

    # checks
    def check(self, label, tex, fmt, expected, tol=0.0, level=0, slice=0, w=None, h=None, x=0, y=0, z=0, d=1, without=None):
        """expected: ref.Image (or flat list) of shader values; None pixels are ignored. `without` (a sampler property of
        wire.py, an Image): what a GPU whose samplers lack that property gives (mtlvk suite.rs P_INSTEAD)."""
        fmt = FORMATS[fmt] if isinstance(fmt, str) else fmt
        w, h = w or expected.w, h or expected.h
        px = expected.px if hasattr(expected, "px") else expected
        if len(px) != w * h * d:
            raise ValueError(f"{self.name}/{label}: {len(px)} expected pixels for {w}x{h}x{d}")
        care = [p is not None for p in px]
        if not any(care):
            raise ValueError(f"{self.name}/{label}: nothing to check")
        zero = bytes(fmt.pixel)
        data = b"".join(formats.store(fmt, p) if p is not None else zero for p in px)
        if without:
            prop, other = without
            if (other.w, other.h) != (w, h) or d != 1 or not all(care) or None in other.px:
                raise ValueError(f"{self.name}/{label}: the other picture has another size or pixels nobody checks")
            self.records.append((wire.P_INSTEAD, u32(prop, 0) + b"".join(formats.store(fmt, p) for p in other.px)))
        self._check_tex(label, tex, fmt.pixel, w, h, d, x, y, z, level, slice, data,
                        formats.compare_spec(fmt, w, tol, not all(care)), care)

    def check_raw(self, label, tex, pixel, spec, data, care, w, h, level=0, slice=0, d=1):
        self._check_tex(label, tex, pixel, w, h, d, 0, 0, 0, level, slice, data, spec, care)

    def _label(self, label):
        """mtlvk's suite reader (suite.rs label()) takes ASCII letters, digits and -_. only."""
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
            raise ValueError(f"{self.name}: check label {label!r}: use letters, digits and -_. only")
        return label

    def _check_tex(self, label, tex, pixel, w, h, d, x, y, z, level, slice, data, spec, care):
        self._label(label)
        bpr = w * pixel
        body = text(label) + u64(tex) + wire.region(x, y, z, w, h, d) + u32(level, slice) + u64(bpr, bpr * h, len(data))
        body += spec + data
        if not all(care):
            body += bytes(int(c) for c in care)
        self.records.append((wire.P_CHECK_TEX, body))
        self.checks.append(label)

    def check_barriers(self, label, more):
        """The last timed commit placed exactly `more` barriers more than the timed commit before it."""
        self.records.append((wire.P_CHECK_BARRIERS, text(self._label(label)) + u32(more)))
        self.checks.append(label)

    def check_buffer(self, label, buf, offset, data, spec, care=None):
        self._label(label)
        body = text(label) + u64(buf, offset, len(data)) + spec + data
        if care is not None:
            body += bytes(int(c) for c in care)
        self.records.append((wire.P_CHECK_BUF, body))
        self.checks.append(label)

    def ts_info(self):
        """TS_INFO: the GPU's timestamp frequency; mtlvk refusing it fails the case."""
        self.records.append((wire.TS_INFO, b""))

    def check_times(self, label, buf, offset, count, cbs=1, slack_ns=1000.0):
        """`count` GPU timestamps at `offset` (raw ticks): each written, in order, the last past the first, and their
        span within the GPU time of the last `cbs` command buffers waited for plus `slack_ns` (suite.rs P_CHECK_TIMES)."""
        self._label(label)
        if count < 2 or cbs < 1 or cbs > self.cbs:
            raise ValueError(f"{self.name}/{label}: {count} timestamps over {cbs} of {self.cbs} command buffers")
        self.records.append((wire.P_CHECK_TIMES, text(label) + u64(buf, offset) + u32(count, cbs) + wire.f64(slack_ns)))
        self.checks.append(label)

    def check_same(self, label, a, a_offset, b, b_offset, length):
        """The two ranges hold the same bytes once the GPU is done (suite.rs P_CHECK_SAME)."""
        self._label(label)
        self.records.append((wire.P_CHECK_SAME, text(label) + u64(a, a_offset, b, b_offset, length)))
        self.checks.append(label)

    def encode(self):
        if not self.checks:
            raise ValueError(f"{self.name}: no checks")
        # Checks run in the order they are recorded: one before the first command buffer reads what nothing wrote yet.
        ops = [op for op, _ in self.records]
        if wire.CB_COMMIT in ops and {wire.P_CHECK_TEX, wire.P_CHECK_BUF} & set(ops[:ops.index(wire.CB_COMMIT)]):
            raise ValueError(f"{self.name}: a check before the case's first command buffer")
        out = b"S3D1" + u32(1) + text(self.name)
        for op, body in self.records:
            out += u32(op, len(body)) + body
        return out

    def manifest(self):
        return dict(name=self.name, family=self.family, about=self.about, size=[self.w, self.h],
                    pipelines=self.pipelines, computes=self.computes, checks=self.checks, command_buffers=self.cbs,
                    requires=self.requires_, apple=self.apple_items)

    def apple_sources(self):
        """{function name: (Metal source, extra flags)} for the offline Apple backend precheck."""
        return {name: (src, list(extra)) for name, _, src, extra in self.functions.values()}


# Shared shaders --------------------------------------------------------------------------------------------------

# Positions (float4 clip) at buffer 0, indexed by vertex_id; an optional per-vertex colour at buffer 1.
VS_POS = """
struct V { float4 pos [[position]]; };
vertex V @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]]) { V o; o.pos = p[vid]; return o; }
"""
VS_POS_COLOR = """
struct V { float4 pos [[position]]; float4 color; };
vertex V @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]], const device float4 *c [[buffer(1)]]) {
    V o; o.pos = p[vid]; o.color = c[vid]; return o; }
"""
FS_CONST = """
fragment float4 @FN@(constant float4 &c [[buffer(0)]]) { return c; }
"""
FS_VARYING = """
struct V { float4 pos [[position]]; float4 color; };
fragment float4 @FN@(V in [[stage_in]]) { return in.color; }
"""


def clip_positions(points, w, h, z=0.0):
    """float4 clip positions for window points (x, y) or (x, y, z)."""
    out = b""
    for p in points:
        x, y = p[0], p[1]
        zz = p[2] if len(p) > 2 else z
        out += f32(2.0 * x / w - 1.0, 1.0 - 2.0 * y / h, zz, 1.0)
    return out


def float4s(values):
    return b"".join(f32(*(tuple(v) + (0.0, 0.0, 0.0, 1.0)[len(v):])) for v in values)


def colors_block(values, stride=256):
    """Uniform colours at a 256-byte stride, selectable with setFragmentBufferOffset."""
    out = b""
    for v in values:
        out += f32(*(tuple(v) + (0.0, 0.0, 0.0, 1.0)[len(v):])).ljust(stride, b"\0")
    return out

#!/usr/bin/env python3
"""Offline compile check: send every render and compute pipeline of the built cases to the native AGX
compiler worker, exactly as mtlvk's RPS_NEW and CPS_NEW would (linux/mtlvk/src/conn.rs rps_new: descriptor
text, Rust Debug state, both libraries; cps_new: "compute" header, constants JSON, the kernel's library),
and record which pipelines the worker refuses and why.

    python3 -B precheck.py OUT CHIP... [--worker ~/scratch/suite3d/worker-%s] [--jobs 6]
                           [--driver KIT/libvulkan_aurora-%s.so | --accept 'ISR1 ISR2 01 ...']
                           [--view "view 2 layered 1" | --view "layered 0"]

A driver that exports isim_recipe_accept makes mtlvk send its accept record as a fifth request record, and the
worker refuses recipes that driver cannot decode. Give the kit's driver (--driver) or its accept string (--accept)
so the precheck asks exactly as that kit does; without either, the worker assumes an ISR1-only driver.

Writes OUT/precheck-<chip>.json. A compiled compute pipeline's row carries its recipe's register count (gprs) and
max_threads, the threads one threadgroup may hold on that driver; pipelines the recipe bounds below their request are
listed (a dispatch past the bound is refused by the runtime). A compiled mesh reply gets one check: its trailer's
threadgroup total must cover what the program uses (allocation_check()), and the exit status is 1 when one falls
short. importcheck.py runs the mesh replies through the kit driver's own import offline (an x86 build on the no-op
DRM shim). This covers the compiler stage only: the runtime import, the driver and the pixels still need the GPU run.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from struct import unpack_from
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wire  # noqa: E402

NAMES = json.loads((Path.home() / "scratch/suite3d/rust_enum_names.json").read_text()) \
    if (Path.home() / "scratch/suite3d/rust_enum_names.json").exists() else None
ONE_LAYER = " layered 0"     # a mesh pipeline's request in a pass of one layer (conn/mesh.rs one_layer())
EMPTY = "FunctionConstantValues { by_index: {}, by_name: {} }"
DATA_TYPES_RS = HERE.parents[3] / "external/metal2vulkan/crates/metal2vulkan-air/src/metal/generated.rs"
_DATA_TYPES = None


def data_type(raw):
    """The Rust Debug name of an MTLDataType value: metal2vulkan's DataType, as mtlvk prints it."""
    global _DATA_TYPES
    if _DATA_TYPES is None:
        text = DATA_TYPES_RS.read_text()
        block = text[text.index('DataType = "MTLDataType" {'):]
        block = block[:block.index("\n    }")]
        _DATA_TYPES = {int(v): n for n, v in re.findall(r"^\s+(\w+) = (\d+),", block, re.M)}
    return _DATA_TYPES[raw]


def constants_debug(consts):
    """mtlvk's derived Debug of FunctionConstantValues (two BTreeMaps) for FUNC_NEW's (index, name, type, bytes)
    constants: the worker parses it and has Apple's compiler specialise the stage with these values."""
    value = lambda ty, b: f"FunctionConstantValue {{ ty: {data_type(ty)}, bytes: [{', '.join(str(x) for x in b)}] }}"
    by_index = {i: (t, b) for i, n, t, b in consts if not n}
    by_name = {n: (t, b) for i, n, t, b in consts if n}
    idx = ", ".join(f"{i}: {value(*by_index[i])}" for i in sorted(by_index))
    nam = ", ".join(f"{json.dumps(n)}: {value(*by_name[n])}" for n in sorted(by_name))
    return f"FunctionConstantValues {{ by_index: {{{idx}}}, by_name: {{{nam}}} }}"


def name(enum, raw):
    return NAMES[enum][str(raw)]


def color_debug(v):
    """The Rust Debug of one colour attachment (Option<ColorAttachmentDescriptor>) from its wire words {format, blend,
    rgb src, rgb dst, rgb op, alpha src, alpha dst, alpha op, write mask, 0}."""
    if v[0] == 0:
        return "None"
    B, O = "BlendFactor", "BlendOperation"
    return ("Some(ColorAttachmentDescriptor { "
            f"pixel_format: {name('PixelFormat', v[0])}, blending_enabled: {'true' if v[1] else 'false'}, "
            f"source_rgb_blend_factor: {name(B, v[2])}, destination_rgb_blend_factor: {name(B, v[3])}, "
            f"rgb_blend_operation: {name(O, v[4])}, source_alpha_blend_factor: {name(B, v[5])}, "
            f"destination_alpha_blend_factor: {name(B, v[6])}, alpha_blend_operation: {name(O, v[7])}, "
            f"write_mask: {mask_debug(v[8])} }})")


# ColorAttachmentDescriptor::new(format) as wire words: no blending, One / Zero / Add for both, all channels written
BLEND_ONE, BLEND_ZERO, BLEND_ADD = 1, 0, 0


def mask_debug(m):
    if m == 15:
        return "MTLColorWriteMaskAll"
    if m == 0:
        return "MTLColorWriteMaskNone"
    return " | ".join(f"MTLColorWriteMask{n}" for n, b in (("Red", 8), ("Green", 4), ("Blue", 2), ("Alpha", 1)) if m & b)


def records(data):
    assert data[:4] == b"S3D1"
    n = unpack_from("<I", data, 8)[0]
    at = 12 + n
    case = data[12:12 + n].decode()
    while at < len(data):
        op, ln = unpack_from("<II", data, at)
        yield case, op, data[at + 8:at + 8 + ln]
        at += 8 + ln


def requests(path, suffix=""):
    """(case, vertex, mesh or tile name, fragment name, request bytes, header) for each RPS_NEW, MESH_RPS_NEW,
    TILE_RPS_NEW and CPS_NEW of a case file (request: the reason text when mtlvk refuses before asking the
    worker). suffix goes on each render header (mtlvk's per-draw driver words, --view);
    ONE_LAYER goes on the mesh headers alone."""
    one, suffix = (suffix, "") if suffix == ONE_LAYER else ("", suffix)
    libs, funcs = {}, {}
    frag_linked = []  # RPS_LINKED: the next RPS_NEW's fragment linked functions (conn/ftab.rs)
    frag_for = {}  # RPS_LINK: the fragment linked functions of the RPS_NEW of an id, in table order
    for case, op, body in records(path.read_bytes()):
        if op == wire.LIB_NEW:
            lid, ln = unpack_from("<QQ", body)
            libs[lid] = body[16:16 + ln]
        elif op == wire.FUNC_NEW:
            fid, lib, nl, nc = unpack_from("<QQII", body)
            consts, at = [], 24 + nl
            for _ in range(nc):
                index, ty, ln, cn = unpack_from("<4I", body, at)
                cname = body[at + 16:at + 16 + cn].decode()
                consts.append((index, cname, ty, body[at + 16 + cn:at + 16 + cn + ln]))
                at += 16 + cn + ln
            funcs[fid] = (lib, body[24:24 + nl].decode(), nc, consts)
        elif op == wire.RPS_LINKED:
            stage, n = unpack_from("<II", body)
            frag_linked = list(unpack_from(f"<{n}Q", body, 8))
        elif op == wire.RPS_LINK:
            pid = unpack_from("<Q", body)[0]
            block, _ = wire.read_linked(body, 16)
            frag_for[pid] = block["functions"] + block["binary"]
        elif op == wire.RPS_NEW:
            pid, vf, ff = unpack_from("<QQQ", body)
            # ftab.rs take_fragment_linked: an RPS_LINK of the id wins over the last RPS_LINKED
            linked, frag_linked = frag_for.pop(pid, frag_linked), []
            at = 24
            colors, labels = [], []
            for i in range(8):
                v = unpack_from("<10I", body, at)
                at += 40
                colors.append(color_debug(v))
                if v[0]:
                    labels.append(f"{i}:{name('PixelFormat', v[0])}{'+blend' if v[1] else ''}")
            df, sf, samples, a2c, a2o, raster, topo, has_vd, nl, na = unpack_from("<10I", body, at)
            at += 40
            layout = "None"
            if has_vd:
                lays, attrs = {}, {}
                for _ in range(nl):
                    index, stride, step, rate = unpack_from("<4I", body, at)
                    at += 16
                    # mtlvk reads the wire's u32 maximum as MTLBufferLayoutStrideDynamic (None).
                    shown = "None" if stride == wire.STRIDE_DYNAMIC else f"Some({stride})"
                    lays[index] = (f"VertexBufferLayoutDescriptor {{ stride: {shown}, step_function: "
                                   f"{name('VertexStepFunction', step)}, step_rate: {rate} }}")
                for _ in range(na):
                    index, fmt, off, bi = unpack_from("<4I", body, at)
                    at += 16
                    attrs[index] = (f"VertexAttributeDescriptor {{ format: {name('VertexFormat', fmt)}, "
                                    f"offset: {off}, buffer_index: {bi} }}")
                fmt_map = lambda m: "{" + ", ".join(f"{k}: {v}" for k, v in sorted(m.items())) + "}"
                layout = f"Some(VertexDescriptor {{ layouts: {fmt_map(lays)}, attributes: {fmt_map(attrs)} }})"
            # the optional tessellation block (mtlvk conn/tess.rs): its fields join the header only where they are
            # not Metal's defaults
            tess = wire.TESS_DEFAULT
            if at < len(body):
                tag, *tess = unpack_from("<8I", body, at)
                assert tag == wire.TESS_TAG, f"RPS_NEW block {tag:#x}"
            labels_dbg = "[" + ", ".join(f'"{s}"' for s in labels) + "]"
            vl, vn, _, vconsts = funcs[vf]
            text = (f"colors {labels_dbg} depth {df} stencil {sf} samples {samples} topo {topo} vd {has_vd} "
                    f"layouts {nl} attrs {na} a2c {a2c} a2o {a2o} raster {raster}{wire.tess_header(tess)}{suffix}\n"
                    f"vert: {vn}\n")
            frag = None
            if ff:
                fl, fn, _, fconsts = funcs[ff]
                text += f"frag: {fn}\n"
                frag = libs[fl]
                if linked:
                    # ftab.rs fragment_linked_request: a frag_linked: line, and their libraries other than the
                    # fragment's, each once in first use order, after the fragment library in its record
                    text += "frag_linked: " + " ".join(funcs[f][1] for f in linked) + "\n"
                    seen = [fl]
                    for f in linked:
                        if funcs[f][0] not in seen:
                            seen.append(funcs[f][0])
                            frag += libs[funcs[f][0]]
            state = (f"[{', '.join(colors)}]\n{layout}\n{constants_debug(vconsts)}\n"
                     f"{'None' if not ff else 'Some(' + constants_debug(fconsts) + ')'}\n")
            req = wire.text(text) + wire.text(state)
            for lib in (libs[vl], frag):
                req += wire.u32(len(lib)) + lib if lib is not None else wire.u32(0)
            req = Request(req)
            req.dynamic = dynamic_record(libs, libs[vl], frag)
            yield case, vn, funcs[ff][1] if ff else None, req, text.splitlines()[0]
        elif op == wire.MESH_RPS_NEW:
            # mesh.rs mesh_rps_new: non-rasterizing pipelines stop in mtlvk; an object function's name and
            # limits follow the fragment's, its constants the state, and its library the mesh's (MOL1)
            pid, of, mf, ff = unpack_from("<QQQQ", body)
            at, colors, labels = 32, [], []
            for i in range(8):
                v = unpack_from("<10I", body, at)
                at += 40
                colors.append(color_debug(v))
                if v[0]:
                    labels.append(f"{i}:{name('PixelFormat', v[0])}{'+blend' if v[1] else ''}")
            df, sf, samples, a2c, a2o, raster = unpack_from("<6I", body, at)
            max_object, _, max_grid, payload = unpack_from("<4I", body, at + 24)
            ml, mn, _, mconsts = funcs[mf]
            fname = funcs[ff][1] if ff else None
            if not raster:
                yield case, mn, fname, f"{mn}/{fname or '?'}: a mesh pipeline without rasterization is not imported", "mesh refused"
                continue
            labels_dbg = "[" + ", ".join(f'"{s}"' for s in labels) + "]"
            alpha = f" a2c {int(a2c != 0)} a2o {int(a2o != 0)}" if a2c or a2o else ""
            text = f"mesh colors {labels_dbg} depth {df} stencil {sf} samples {samples}{alpha}{one}\nmesh: {mn}\n"
            frag, frag_lib = "None", b""
            if ff:
                text += f"frag: {fname}\n"
                frag, frag_lib = f"Some({constants_debug(funcs[ff][3])})", libs[funcs[ff][0]]
            state = f"[{', '.join(colors)}]\n{constants_debug(mconsts)}\n{frag}\n"
            mesh_lib = libs[ml]
            if of:
                ol, on, _, oconsts = funcs[of]
                text += f"obj: {on}\nobject threads {max_object} payload {payload} grid {max_grid}\n"
                state += f"{constants_debug(oconsts)}\n"
                mesh_lib = b"MOL1" + wire.u32(len(mesh_lib)) + mesh_lib + libs[ol]
            req = wire.text(text) + wire.text(state)
            for lib in (mesh_lib, frag_lib):
                req += wire.u32(len(lib)) + lib
            yield case, mn, fname, req, text.splitlines()[0]
        elif op == wire.TILE_RPS_NEW:
            # conn/tile.rs tile_rps_new / tile_native: the tile function as both stages of a render pipeline
            # descriptor with ColorAttachmentDescriptor::new per format; its library is the request's only one
            if len(body) < 56:
                yield case, None, None, "TILE_RPS_NEW without a tile render pipeline descriptor (an older client)", \
                    "tile refused"
                continue
            pid, tf = unpack_from("<QQ", body)
            formats = unpack_from("<8I", body, 16)
            samples, matches = unpack_from("<II", body, 48)
            tl, tn, _, tconsts = funcs[tf]
            colors = [color_debug((f, 0, BLEND_ONE, BLEND_ZERO, BLEND_ADD, BLEND_ONE, BLEND_ZERO, BLEND_ADD, 15, 0))
                      for f in formats]
            labels = [f"{i}:{name('PixelFormat', f)}" for i, f in enumerate(formats) if f]
            labels_dbg = "[" + ", ".join(f'"{s}"' for s in labels) + "]"
            text = f"tile colors {labels_dbg} samples {samples} matches {1 if matches else 0}\ntile: {tn}\n"
            state = f"[{', '.join(colors)}]\nNone\n{EMPTY}\nSome({constants_debug(tconsts)})\n"
            req = wire.text(text) + wire.text(state) + wire.u32(len(libs[tl])) + libs[tl] + wire.u32(0)
            yield case, tn, None, Request(req), text.splitlines()[0]
        elif op in (wire.CPS_NEW, wire.CPS_NEW_LINKED, wire.CPS_LINK):
            pid, kf, max_total, multiple = unpack_from("<QQII", body)
            kl, kn, kc, consts = funcs[kf]
            linked, private, stage = [], [], None
            if op == wire.CPS_NEW_LINKED:
                n = unpack_from("<I", body, 24)[0]
                linked = [funcs[f] for f in unpack_from(f"<{n}Q", body, 28)]
            elif op == wire.CPS_LINK:
                # ftab.rs cps_link: the table's functions (functions, then binaryFunctions) and the private ones,
                # then CPS_NEW's optional stage input
                block, end = wire.read_linked(body, 24)
                linked = [funcs[f] for f in block["functions"] + block["binary"]]
                private = [funcs[f] for f in block["private"]]
                if len(body) > end:
                    stage = stage_input(body, end)
            elif len(body) > 24:
                stage = stage_input(body, 24)
            yield case, kn, None, compute_request(libs[kl], kn, max_total, multiple, consts, linked, libs,
                                                  dynamic_record(libs, libs[kl]), stage, private), \
                f"compute {max_total} multiple {'true' if multiple else 'false'} constants {len(consts)}" \
                + (" stage_input" if stage else "")


METALLIB_DYNAMIC = 2  # header file_type of MTLLibraryTypeDynamic


def linkage(data):
    """A metallib's (file_type, install name, dependencies): the header's file_type (offset 10; 2 dynamic) and
    the NAME and DYNL tags of the extended header's HDYN region {u64 offset, u64 size}, a tag list ending in
    ENDT (metal2vulkan-air container/mtlb.rs linkage)."""
    if len(data) < 0x58 or not data.startswith(b"MTLB"):
        return None, None, []
    name, deps = None, []
    at = data.find(b"HDYN\x10\x00", 0x58)
    if at >= 0:
        pos, size = unpack_from("<QQ", data, at + 6)
        end = min(pos + size, len(data))
        while pos + 6 <= end and data[pos:pos + 4] != b"ENDT":
            n = unpack_from("<H", data, pos + 4)[0]
            value = data[pos + 6:pos + 6 + n].split(b"\0")[0].decode(errors="replace")
            if data[pos:pos + 4] == b"NAME":
                name = value
            elif data[pos:pos + 4] == b"DYNL":
                deps.append(value)
            pos += 6 + n
    return data[10], name, deps


class Request(bytes):
    """A request's records. A render request's `dynamic` record (dynamic_record over both stages' libraries)
    goes after the driver's accept record, as the runtime frames it (render/agx/dynamic.rs frame), and is
    dropped without one."""
    dynamic = b""


def dynamic_record(libs, *stages):
    """mtlvk's dynamic_record (linux/mtlvk/src/conn.rs): for each library the stages' libraries were linked
    against, in link order and each install name once, the first-created dynamic library of that install name,
    framed u32 length + metallib. A stage library of None has none."""
    record, deps = b"", []
    for lib in stages:
        deps += [d for d in (linkage(lib)[2] if lib is not None else []) if d not in deps]
    for dep in deps:
        for data in (libs[i] for i in sorted(libs)):
            kind, name, _ = linkage(data)
            if kind == METALLIB_DYNAMIC and name == dep:
                record += wire.u32(len(data)) + data
                break
    return record


def stage_input(body, at):
    """CPS_NEW's trailing stage input descriptor (conn.rs stage_input_desc) as compute_state() writes it into the
    request's JSON: layouts by buffer index, attributes by attribute index, raw Metal values, a dynamic stride
    (~0) null. None when the descriptor says it has none."""
    has, index_type, index_buffer, nl, na, _ = unpack_from("<6I", body, at)
    at += 24
    layouts, attributes = [], []
    for _ in range(nl):
        index, stride, step, rate = unpack_from("<4I", body, at)
        at += 16
        layouts.append({"index": index, "stride": None if stride == 0xFFFFFFFF else stride,
                        "step_function": step, "step_rate": rate})
    for _ in range(na):
        index, fmt, offset, buf = unpack_from("<4I", body, at)
        at += 16
        attributes.append({"index": index, "format": fmt, "offset": offset, "buffer_index": buf})
    if not has:
        return None
    return {"index_type": index_type, "index_buffer_index": index_buffer,
            "layouts": sorted(layouts, key=lambda l: l["index"]),
            "attributes": sorted(attributes, key=lambda a: a["index"])}


def compute_request(lib, kernel, max_total, multiple, consts, linked=(), libs=None, dynamic=b"", stage=None,
                    private=()):
    """cps_new's request (conn.rs): header, compute_state() JSON of the constants (and of `stage`, the kernel's
    stage input descriptor, stage_input()), the library, no second stage. The header's constants Debug keys
    caches, the JSON specialises.
    Linked functions (conn/ftab.rs linked_request): a `linked:` line, a `private:` line (CPS_LINK's private
    functions) and, as the second stage, the bundle of their libraries other than the kernel's, each once in first
    use order. Without them the second stage is `dynamic` (dynamic_record: the dynamic libraries the kernel's
    library was linked against)."""
    debug = constants_debug(consts)
    header = (f"compute {max_total} multiple {'true' if multiple else 'false'} "
              f"stage_input {'Some' if stage else 'None'} constants {debug}\ncompute: {kernel}\n")
    bundle, seen = (b"" if linked or private else dynamic), [lib]
    for tag, functions in (("linked:", linked), ("private:", private)):
        if not functions:
            continue
        header += tag + " " + " ".join(f[1] for f in functions) + "\n"
        for fl, *_ in functions:
            if libs[fl] not in seen:
                seen.append(libs[fl])
                bundle += libs[fl]
    items = [{"index": i, "type": ty, "value": v.hex()} if not n else {"name": n, "type": ty, "value": v.hex()}
             for i, n, ty, v in sorted(consts, key=lambda c: (bool(c[1]), c[0], c[1]))]
    state = json.dumps({"constants": items} | ({"stage_input": stage} if stage else {}), separators=(",", ":"))
    return wire.text(header) + wire.text(state) + wire.u32(len(lib)) + lib + wire.u32(len(bundle)) + bundle


ACCEPT_PREFIX = b"isim-accept "


def driver_accept(path):
    """The accept record a driver sends: its isim_recipe_accept string, stored after "isim-accept " in the
    library's read-only data. None for a driver without one (ISR1 only)."""
    data = Path(path).read_bytes()
    at = data.find(ACCEPT_PREFIX)
    if at < 0:
        return None
    return data[at + len(ACCEPT_PREFIX):data.index(b"\0", at)]


def compute_threads(reply):
    """A compute reply's recipe register count and max_threads (ISC1 header: u16 at bytes 64 and 74,
    hk_isim_compute.h), or {} for another reply."""
    size, = unpack_from("<I", reply, 36)
    blob = reply[40:40 + size]
    if len(blob) < 76 or blob[:4] != b"ISC1":
        return {}
    return dict(gprs=unpack_from("<H", blob, 64)[0], max_threads=unpack_from("<H", blob, 74)[0])


def requested_threads(header):
    """The maxTotalThreadsPerThreadgroup a compute request header asks for: Metal's 1024 where it names none (0)."""
    return int(header.split()[1]) or 1024


# The worker's line for each mesh program it compiles (mesh.py): the function's own threadgroup bytes, the mesh
# object (mesh table field 6), mesh table field 28 past the object, and the total its trailer sends.
LAYOUT = re.compile(r"mesh layout: shared (\d+) object (\d+) past (\d+) total (\d+)$")
MESH_TRAILERS = (b"MSH1", b"MSH2")


def allocation_check(reply, stderr):
    """For a compiled mesh reply: "" when its MSH1/MSH2 trailer's threadgroup total covers what the program uses
    (the function's own threadgroup bytes 16-aligned, where the mesh object goes, the object, and mesh table field
    28 past it), else the shortfall. The gen1 chips allocate the total exactly (hk_isim_mesh.h), so rounding slack
    never counts: kit gen9-4 on G16G drew all-zero per-primitive records past primitive 3 at a total 16 bytes
    short. None when the worker sent no layout line (a reply it served from its cache without compiling)."""
    layouts = [m for m in map(LAYOUT.search, stderr) if m]
    if not layouts:
        return None
    shared, objects, past, _ = map(int, layouts[-1].groups())
    at = (shared + 15) & ~15
    need = at + objects + past
    totals = []
    for magic in MESH_TRAILERS:
        i = reply.find(magic)
        while i >= 0:
            if i + 28 <= len(reply):
                words = unpack_from("<6I", reply, i + 4)
                if words[4] == at:
                    totals.append(words[5])
            i = reply.find(magic, i + 1)
    if not totals:
        return f"no MSH1/MSH2 trailer with the mesh object at {at}"
    if min(totals) < need:
        return (f"threadgroup total {min(totals)} < {need} (object at {at}, object {objects}, "
                f"field 28 {past} past it)")
    return ""


def run(worker, item, accept=None):
    case, vn, fn, req, header = item
    kind = next((k for k in ("compute", "mesh", "tile") if header.startswith(k)), "render")
    if isinstance(req, str):  # refused in mtlvk before any worker request
        return dict(case=case, kind=kind, vertex=vn, fragment=fn, ok=False, header=header, reason=req)
    if accept:
        dynamic = getattr(req, "dynamic", b"")
        req = req + wire.u32(len(accept)) + accept
        if dynamic:
            req += wire.u32(len(dynamic)) + dynamic
    r = subprocess.run([worker], input=req, capture_output=True, timeout=300)
    ok = r.returncode == 0 and r.stdout.startswith(b"AGX1")
    lines = r.stderr.decode(errors="replace").strip().splitlines()
    reason = [l for l in lines if "native AGX worker:" in l] or lines[-3:]
    row = dict(case=case, kind=kind,
               vertex=vn, fragment=fn, ok=ok, header=header,
               reason=None if ok else " | ".join(l.replace("native AGX worker: ", "") for l in reason)[:500],
               **(compute_threads(r.stdout) if ok and kind == "compute" else {}))
    if ok and kind == "mesh":
        row["allocation"] = allocation_check(r.stdout, lines)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("chips", nargs="+")
    p.add_argument("--worker", default=str(Path.home() / "scratch/suite3d/worker-%s"))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--only", help="regex on case names")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--driver", help="the kit's driver for each chip (%%s = chip): send its isim_recipe_accept record")
    g.add_argument("--accept", help="the accept string to send (as isim_recipe_accept), for every chip")
    p.add_argument("--view", default="", help="mtlvk's per-draw driver words, e.g. 'view 2 layered 1', or 'layered 0' for mesh "
                   "pipelines in a pass of one layer")
    args = p.parse_args()
    items = []
    for path in sorted((args.out / "cases").glob("*.s3d")):
        if args.only and not re.search(args.only, path.stem):
            continue
        items += list(requests(path, f" {args.view}" if args.view else ""))
    tag = "-" + args.view.replace(" ", "-") if args.view else ""
    status = 0
    for chip in args.chips:
        worker = args.worker % chip
        accept = (driver_accept(args.driver.replace("%s", chip)) if args.driver else
                  args.accept.encode("ascii") if args.accept else None)
        print(f"{chip}: accept record {accept.decode() if accept else '(none: ISR1 only)'}")
        with ThreadPoolExecutor(args.jobs) as ex:
            rows = list(ex.map(lambda i: run(worker, i, accept), items))
        (args.out / f"precheck-{chip}{tag}.json").write_text(json.dumps(rows, indent=1) + "\n")
        bad = [r for r in rows if not r["ok"]]
        counts = {k: (sum(r["ok"] for r in rows if r["kind"] == k), sum(r["kind"] == k for r in rows))
                  for k in ("render", "mesh", "compute", "tile")}
        print(f"{chip}: {len(rows) - len(bad)}/{len(rows)} pipelines compiled ("
              + ", ".join(f"{k} {a}/{b}" for k, (a, b) in counts.items() if b) + ")")
        reasons = {}
        for r in bad:
            reasons.setdefault(r["reason"], []).append(r["case"])
        for reason, cases in sorted(reasons.items(), key=lambda kv: -len(kv[1])):
            print(f"  {len(cases):4} {reason}  [{', '.join(sorted(set(cases))[:6])}{' ...' if len(set(cases)) > 6 else ''}]")
        bounded = [r for r in rows if "max_threads" in r and r["max_threads"] < requested_threads(r["header"])]
        if bounded:
            print(f"{chip}: {len(bounded)} compute pipelines hold fewer threads than they request:")
        for r in bounded:
            print(f"  {r['case']} {r['vertex']}: max_threads {r['max_threads']} of {requested_threads(r['header'])} "
                  f"({r['gprs']} half registers)")
        meshes = [r for r in rows if r["kind"] == "mesh" and r["ok"]]
        short = [r for r in meshes if r["allocation"]]
        unchecked = [r for r in meshes if r["allocation"] is None]
        if meshes:
            print(f"{chip}: mesh threadgroup allocation: {len(meshes) - len(short) - len(unchecked)} cover the "
                  f"program's threadgroup bytes, mesh object and field 28, {len(short)} short, {len(unchecked)} "
                  "unchecked (cached replies)")
        for r in short:
            print(f"  SHORT {r['case']}: {r['allocation']}")
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())

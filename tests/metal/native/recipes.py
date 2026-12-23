#!/usr/bin/env python3
"""Build matching private runtime and driver tables from an inspected capture.

The input is the local batch.py --mesa output for one chip. Only metadata,
hashes and layout choices go into the generated tables. Stage binaries remain
in the chip-specific sidecar directory. Both builds must use the same tables.
"""
import argparse
import ctypes
from collections import namedtuple
from hashlib import sha256
import json
from pathlib import Path
import struct

from batch import channels, compiler_pipeline, descriptor, dylib_script, render_script, shared_name, whole_libraries
from bindings import IMAGE_HEAP_INDEX, NULL_TEXTURE, PATCH_INDEX_BUFFER, SAMPLER_HEAP_INDEX, Table
from dynamic import BLEND_CONSTANT
from extract import CHIPS, check_preamble
# METAL (MTLPixelFormat and Apple tile bytes per colour format) and
# targets_record() live with the rest of record TARGETS in isr2_targets.
from isr2_targets import METAL, apple_tile_offsets, imageblock_sample_length, targets_record  # noqa: F401
from metalenum import PIXELFORMAT

# Colour formats of the static (generated header) rows only. Compiler
# responses name any renderable format in record TARGETS.
FORMATS = {
    "BGRA8Unorm": "B8G8R8A8_UNORM",
    "BGRA8Unorm_sRGB": "B8G8R8A8_SRGB",
    "RGBA16Float": "R16G16B16A16_FLOAT",
    "RG16Float": "R16G16_FLOAT",
    "R8Unorm": "R8_UNORM",
    "R16Float": "R16_FLOAT",
    "RGB10A2Unorm": "R10G10B10A2_UNORM",
}
SLOTS = {"vertex": 0, "fragment": 1}


# Apple's fragment driver slot for the viewport depth-range table, read to
# clamp a written depth (preamble: viewport count at +0; main: {min, max}
# pairs from +4 by viewport index).
DEPTH_RANGE_SLOT = 35
PIXEL_VALUES = {metal: value for value, metal in PIXELFORMAT.values()}
# pixel_scan names -> ISIM_RECIPE_* flags (dynamic.py).
PIXEL_WRITES = {"depth": 1 << 0, "stencil": 1 << 1, "coverage": 1 << 2, "per_sample": 1 << 5}
# PIXEL flag of a fragment that owns every pixel class (release 0; dynamic.OWNS_PIXEL).
PIXEL_OWNED = 1 << 10


def blake3(data):
    # libblake3's public streaming API, with space for the 54-level CV stack.
    lib = ctypes.CDLL("libblake3.so")
    state = ctypes.create_string_buffer(4096)
    digest = ctypes.create_string_buffer(32)
    lib.blake3_hasher_init(state)
    lib.blake3_hasher_update(state, data, ctypes.c_size_t(len(data)))
    lib.blake3_hasher_finalize(state, digest, ctypes.c_size_t(32))
    return digest.raw.hex()


def rust_bytes(digest):
    return "[" + ",".join(map(str, bytes.fromhex(digest))) + "]"


def initializer(values):
    return "{" + ", ".join(f".{k} = {v}" for k, v in values.items()) + "}"


def sequence(values):
    return "{" + ", ".join(map(str, values)) + "}" if values else "{0}"


def uses_info_heap(pointers, linked):
    # The linked fragment ABI has a fixed context including unused slots 47
    # and 51. ftab.render_context rejects reads of either, then emits ZERO
    # for both. Only inspect the pointer table that the driver will bind.
    from dynamic import DEPTH_RANGE, INFO_HEAP
    if linked:
        if any(b not in (DEPTH_RANGE, 255) and not 0 <= b < 31 for b in linked["bindings"]):
            raise ValueError("invalid linked fragment binding")
        return False
    # A dynamic library call's fixed context names slots 47 and 51 as well. stage()
    # writes zero for those words, so they are not reads of the heap either.
    return any(e.get("slot") == INFO_HEAP and "call" not in e for e in pointers)


def check_writable(name, entry, writes):
    """Refuse, by name, a writable pointer (flag 1) that stage NAME may not have. Every stage may store to a device
    buffer (fragment_writes, vertex_writes); a fragment may write its textures (WRITES) too, through its image table.
    Heap-mode image writes (slot 48) stay refused."""
    from images import IMAGE_SLOT
    flags, slot = entry["flags"], entry.get("slot")
    if flags and not (flags == 1 and (entry.get("slot", 31) < 31 or name == "fragment" and slot == IMAGE_SLOT and writes)):
        raise ValueError(f"unsupported {name} writable pointer (slot {slot} flags {flags:#x})")


def stage(directory, chip, name, info, first, resource_first, remap, mesa, pipeline, tiles=False):
    """tiles: keep Apple's colour tile offsets (record TARGETS; the driver
    moves them at link time) instead of the static tables' relocation."""
    prefix = directory / f"{chip}.{name}.text"
    data = prefix.read_bytes()
    if sha256(data).hexdigest() != info["text_sha256"]:
        raise ValueError("shader image changed")
    b = info["bindings"]
    pre = data[:info["constant_bytes"]]
    if info.get("function_pointers"):
        # Linked functions: the image batch.render_linked laid out.
        image = prefix.with_suffix(".linked").read_bytes()
        if sha256(image).hexdigest() != info["image_sha256"]:
            raise ValueError("linked shader changed")
        pre, body = image[:len(pre)], image[len(pre):]
    elif info["auxiliary_bytes"]:
        body = prefix.with_suffix(".body").read_bytes()
        if sha256(body).hexdigest() != info["body_sha256"]:
            raise ValueError("relocated shader changed")
    else:
        body = data[b["main_offset_bytes"]:]
        if sha256(body).hexdigest() != info["sha256"]:
            raise ValueError("entry point changed")
    stored = None
    if name == "fragment":
        from tiles import pixel_protocol_rewrite, relocate_tiles, tile_stores
        size = len(body)
        if tiles:
            # Record TILES: the code keeps Apple's offsets, checked here and moved
            # by the driver when it links the fragment for a pass.
            stored = tile_stores(chip, body, pipeline, mesa)
        else:
            body, stored = relocate_tiles(chip, body, pipeline, mesa)
        from linkage import two_runs
        body = pixel_protocol_rewrite(chip, body, int(info["layout"]["pixel_release_mask"], 16), mesa, pre,
                                      two_runs(directory, chip))
        if info.get("function_pointers") and len(body) != size:
            raise ValueError("linked fragment changed size")
    if name == "vertex" and remap:
        from linkage import relocate_vertex
        body = relocate_vertex(chip, body, remap, mesa)
    try:
        check_preamble(chip, "vertex" if name == "object" else name, pre)
        trivial = True
    except ValueError:
        trivial = False
    if trivial and not info.get("function_pointers"):  # function offsets count from the constant program
        pre = b""
    pre_size = len(pre)
    while pre_size and pre[pre_size - 2:pre_size] == b"\x06\x00":
        pre_size -= 2
    if pre_size and pre[pre_size - 4:pre_size] != b"\x0e\x00\x00\x00":
        raise ValueError("unterminated constant program")
    image = pre + body
    pointers = b["pointers"]
    ranges = b["ranges"]
    slots = sorted({e["slot"] for e in pointers + ranges
                    if "slot" in e and e["slot"] < 31})
    # Dense buffers: the vertex stage's slots, then the fragment's, up to
    # Metal's 31 each. Those past the MAX_BUFFERS vertex bindings are pushed
    # (record BUFFERS), which a pointer reaches and a load does not. A stage
    # with linked functions takes its pointers through record FUNCTIONS.
    from dynamic import MAX_LOADS, MAX_POINTERS, PUSHED_BUFFER, STAGE_BUFFERS, dense_code
    linked = info.get("function_pointers")
    if (len(slots) > STAGE_BUFFERS or first + len(slots) > 2 * STAGE_BUFFERS
            or (len(pointers) > MAX_POINTERS and not linked) or len(ranges) > MAX_LOADS):
        raise ValueError("layout exceeds private binding limits")
    # Texture writes: Apple's slot 50 is the fragment's dense image table, over
    # the positions of its texture table (images.py, record IMAGES).
    writes = int(b["texture_write_mask"], 16)
    from images import IMAGE_SLOT
    from dynamic import INFO_HEAP, TEXTURE_HEAP
    info_heap = uses_info_heap(pointers, linked)
    if info_heap and (name != "fragment" or writes or info.get("calls")
                      or not any(e.get("slot") == TEXTURE_HEAP for e in pointers)):
        raise ValueError("unsupported fragment info heap layout")

    def binding(slot):
        if info_heap and slot == INFO_HEAP:
            return INFO_HEAP
        if slot in (47, 49, 52, 53) or (slot == 45 and name == "vertex"):
            return slot
        if slot == IMAGE_SLOT and name == "fragment" and writes:
            from dynamic import IMAGE_TABLE
            return IMAGE_TABLE
        if slot == PATCH_INDEX_BUFFER and "tessellation" in b:
            return 255  # null: no patch index buffer (bindings.PATCH_ID)
        if slot == DEPTH_RANGE_SLOT and name == "fragment":
            from dynamic import DEPTH_RANGE
            return DEPTH_RANGE
        if slot not in slots:
            raise ValueError(f"unsupported {name} binding slot {slot}")
        return dense_code(first + slots.index(slot))

    base = pointers[0]["start_halfs"] if pointers else 0
    addresses = []
    record = None
    if linked:
        # Record FUNCTIONS carries the pointer table: context words included.
        from ftab import ZERO, render_record
        if name != "fragment" or base != linked["base"]:
            raise ValueError("unexpected linked pointer table")
        if writes:
            raise ValueError("unsupported fragment texture writes with linked functions")
        from dynamic import DEPTH_RANGE
        words = [x if x in (ZERO, DEPTH_RANGE) else binding(x) for x in linked["bindings"]]
        record = True  # encoded below, with the inputs from half 64 on
        pointers, base = [], 0
    for e in pointers:
        delta = e["start_halfs"] - base
        check_writable(name, e, writes)
        if delta % 4 or delta // 4 >= MAX_POINTERS or delta // 4 < len(addresses):
            raise ValueError(f"unexpected graphics pointer (slot {e.get('slot')} at +{delta} halfs)")
        addresses.extend([255] * (delta // 4 - len(addresses)))
        if "call" in e:
            # Dynamic library calls: the zero call record, also behind a pointer to the call
            # flag's source; every other call context word is zero.
            from dynamic import CALL_RECORD
            addresses.append(CALL_RECORD if e["call"] in ("record", "flag") else 255)
        else:
            addresses.append(binding(e["slot"]))
    # Apple numbers the texture table (and the image table) over the textures
    # the stage reads or writes.
    textures = int(b["texture_read_mask"], 16) | writes
    samplers = int(b["sampler_mask"], 16)
    # Heap mode leaves the linker's masks empty: the heap-index constants
    # name the Metal slots whose resource IDs the draw publishes.
    for r in ranges:
        if info_heap:
            # For consecutive ImageHeapIndex words Apple leaves the read
            # mask empty. Load 254 already publishes resource IDs, including
            # zero for the null sentinel. Include the named Metal slots.
            for index in r.get("image_heap_index", ()):
                if 0 <= index < 32:
                    textures |= 1 << index
        for kind, index in filter(None, r.get("heap_index", ())):
            if kind == IMAGE_HEAP_INDEX and index < 32:
                textures |= 1 << index
            elif kind == SAMPLER_HEAP_INDEX and index < 16:
                samplers |= 1 << index
    loads = []
    for r in ranges:
        op = dict(start=r["start_halfs"], count=r["size_halfs"])
        if "literal_hex" in r:
            value = bytes.fromhex(r["literal_hex"])
            if len(value) != 2 * op["count"]:
                raise ValueError("unexpected literal size")
            op.update(binding=255, literal=sequence(value))
        elif "image_heap_index" in r:
            # One byte per 32-bit constant: the texture's position in this
            # stage's dense table, or 255 for the null-texture sentinel.
            codes = []
            for index in r["image_heap_index"]:
                if index == NULL_TEXTURE:
                    codes.append(255)
                elif index < 32 and textures >> index & 1:
                    codes.append((textures & ((1 << index) - 1)).bit_count())
                else:
                    raise ValueError("image heap index for an unbound texture")
            op.update(binding=254, literal=sequence(codes))
        elif r.get("mesh_grid") and name in ("mesh", "object") and r["size_halfs"] == 4:
            from dynamic import LOAD_MESH_GRID
            op.update(binding=LOAD_MESH_GRID)
            if r.get("offset_bytes"):
                op.update(offset=r["offset_bytes"])
        elif "heap_index" in r:
            # Heap mode: one byte per 32-bit word, the dense position of a
            # bound texture, 0x40 plus that of a bound sampler, or 255 for a
            # zero word (the null texture, or a handle's high half).
            codes = []
            for item in r["heap_index"]:
                kind, index = item or (None, None)
                if item is None or (kind == IMAGE_HEAP_INDEX and index == NULL_TEXTURE):
                    codes.append(255)
                elif kind == IMAGE_HEAP_INDEX and index < 32 and textures >> index & 1:
                    codes.append((textures & ((1 << index) - 1)).bit_count())
                elif kind == SAMPLER_HEAP_INDEX and index < 16 and samplers >> index & 1:
                    codes.append(0x40 + (samplers & ((1 << index) - 1)).bit_count())
                else:
                    raise ValueError("heap index for an unbound resource")
            op.update(binding=240, literal=sequence(codes))
        elif "constant_data_hex" in r:
            value = bytes.fromhex(r["constant_data_hex"])
            value += bytes(-len(value) % 4)
            from dynamic import MAX_LOAD_DATA
            if len(value) > MAX_LOAD_DATA:
                raise ValueError(f"constant data larger than {MAX_LOAD_DATA} bytes")
            op.update(binding=241, offset=len(value), literal=sequence(value))
        elif "attribute_stride" in r:
            # Apple's AttributeStride constant (bindings.ATTRIBUTE_STRIDE): one byte per 32-bit word,
            # the dense vertex binding whose bind stride fills the low word, 255 for the zero high word.
            from dynamic import LOAD_ATTRIBUTE_STRIDE, MAX_BUFFERS
            code = binding(r["attribute_stride"])
            if name != "vertex" or code >= MAX_BUFFERS or r["size_halfs"] not in (2, 4):
                raise ValueError(f"unsupported {name} attribute stride (buffer {r['attribute_stride']})")
            op.update(binding=LOAD_ATTRIBUTE_STRIDE, literal=sequence([code, 255][:r["size_halfs"] // 2]))
        elif r.get("blend_constant"):
            # The four blend-colour floats, filled at draw time.
            if name != "fragment" or r["size_halfs"] != 8:
                raise ValueError("unexpected blend constant range")
            op.update(binding=BLEND_CONSTANT)
        elif "threadgroup_offset" in r:
            # The offset of a tile function's threadgroup argument, filled at each dispatch.
            if name != "fragment" or r["size_halfs"] != 2:
                raise ValueError("unexpected threadgroup offset range")
            from dynamic import LOAD_THREADGROUP_OFFSET
            op.update(binding=LOAD_THREADGROUP_OFFSET)
        elif r["slot"] == 45 and name == "vertex" and r["size_halfs"] == 2 and not r["offset_bytes"]:
            op.update(binding=45)
        else:
            op.update(binding=binding(r["slot"]), offset=r["offset_bytes"])
            if op["binding"] >= PUSHED_BUFFER:
                raise ValueError(f"{name} uniform load from buffer {r['slot']} past the vertex bindings")
        loads.append(initializer(op))
    if textures >> 32 or samplers >> 16:
        raise ValueError("unsupported graphics resources")
    if mesa is not None:
        from relocate import device_stores
        info["stores"] = device_stores(chip, name, image, mesa)
        if name in ("mesh", "object") and info["stores"]:
            # The code may not show that a store is the compiler's own, of a primitive's record or the payload. What it
            # compiled does.
            from air_stores import stores
            from tile_air import disassemble
            info["stores"] = stores(disassemble(info["air"].with_name(f"{name}.stores"), info["air"].read_bytes()))
    if writes:
        if name != "fragment":
            raise ValueError(f"unsupported {name} texture writes")
        tables = [e["start_halfs"] for e in b["pointers"] if e.get("slot") == IMAGE_SLOT]
        if len(tables) != 1:
            raise ValueError("fragment texture writes without the image table (slot 50)")
        from images import scan
        image_types = scan(chip, body, tables[0], textures, writes, mesa)
    ld = Table(prefix.with_suffix(".GPU_LD_MD").read_bytes()).table(0)
    constants = [f"UINT64_C({struct.unpack_from('<Q', ld.data, pos)[0]:#x})" for pos in ld.vector(4, 8)]
    live = b["constant_live_in_halfs"]
    if len(constants) > 16 or any(x >= (128 if linked else 512) for x in live) or (live and not pre_size):
        raise ValueError("unexpected constant input")
    if record:
        # Inputs from half 64 on travel in record FUNCTIONS (live_high).
        record = render_record(1, linked["base"], words, info["functions"],
                               [(at, bool(high), index, bits) for at, high, index, bits in info["patches"]],
                               sum(1 << (x - 64) for x in live if x >= 64))
        live = [x for x in live if x < 64]
    sampling = (0, 0, 0)
    if mesa is not None and (textures or samplers or constants):
        from sampling import masks
        sampling = masks(chip, image, textures, samplers, len(constants), mesa)
    spec = dict(digest=json.dumps(blake3(image)), size=len(image), entry=len(pre), pre_size=pre_size,
                uniforms=b["uniform_halfs"], live=f"UINT64_C({sum(1 << i for i in live if i < 64):#x})",
                ptr_base=base, ptr_count=len(addresses), pointers=sequence(addresses),
                load_count=len(loads), loads=sequence(loads) if loads else "{{0}}",
                textures=textures, samplers=samplers, first=resource_first,
                constant_count=len(constants), constants=sequence(constants),
                **dict(zip(("compare", "one_d", "one_d_array"), sampling)))
    if record:
        spec.update(record_pointers=(linked["base"], len(linked["bindings"])), functions=record)
    if writes:
        spec["images"], spec["image_types"] = writes, image_types  # record IMAGES
    if any(i >= 64 for i in live):
        # Record PREAMBLE: inputs past u63 (a dynamic library call record's pointer).
        spec["live_high"] = [sum(1 << i % 64 for i in live if i // 64 == w) for w in range(1, 8)]
    return spec, image, slots, (textures, samplers), stored


# Fragment depth modes (GPU_LD_MD root table 2, field 4), the SECONDARY face
# bits agx_ppp_fragment_depth_mode programs: ANY tests after the fragment,
# UNCHANGED before it. GREATER (1) and LESS (2) are conservative depth.
DEPTH_ANY, DEPTH_UNCHANGED = 0, 3


def unnamed_stores(info):
    """Whether a stage stores to memory only where its code shows it
    (relocate.device_stores), as through a pointer in an argument buffer: no
    buffer or texture that Apple's metadata names is written."""
    return bool(info.get("stores")) and not any(e["flags"] for e in info["bindings"]["pointers"])


def fragment_writes(info, metadata, writes_depth, tiled=False):
    """PIXEL flags for Apple's fragment stores to device buffers (writable
    pointers, or stores the code alone shows: relocate.device_stores) and
    texture writes (writable pointers), from the depth mode its metadata
    (GPU_LD_MD) picks. Mode ANY tests late: WRITES_MEMORY, the driver's own
    mode for a storing fragment. Mode UNCHANGED keeps the tests before the stores
    ([[early_fragment_tests]], or Apple's occlusion-query fragments):
    WRITES_MEMORY | EARLY_TESTS. The
    driver programs no conservative mode for a storing fragment, nor
    UNCHANGED for one that writes depth. Either flag set is good for a depth
    or stencil attachment. A tile program (`tiled`) has no fragment depth
    state (no root table 2; tile.md): its dispatch tests nothing, so a
    storing one is WRITES_MEMORY.

    A store that no writable pointer shows refuses no fragment. One with a
    conservative mode gets the flags that keep the tests the driver gives it
    without any: late over a depth write, early otherwise."""
    from dynamic import EARLY_TESTS, WRITES_MEMORY
    unnamed = unnamed_stores(info)
    if not unnamed and not any(e["flags"] for e in info["bindings"]["pointers"]):
        return 0
    root = Table(metadata)
    if tiled:
        if root.field(2) is not None:
            raise ValueError("tile program with fragment depth state")
        return WRITES_MEMORY
    mode = root.table(2).scalar(4, 1)
    if mode == DEPTH_ANY or writes_depth and unnamed:
        return WRITES_MEMORY
    if mode == DEPTH_UNCHANGED and not writes_depth or unnamed:
        return WRITES_MEMORY | EARLY_TESTS
    raise ValueError(f"unsupported fragment memory writes under depth mode {mode}")


def owned_writes(writes, release, fs, accept):
    """``writes`` of fragment_writes() as a driver with ``accept`` takes them.

    One without OE takes no early tests with a fragment that owns every pixel
    class, and WRITES_MEMORY alone would let hidden fragments store. So it
    refuses the fragment, or draws one whose stores only the code shows without
    a flag: nothing waits for those."""
    from dynamic import EARLY_TESTS
    if release or not writes & EARLY_TESTS or "OE" in accept[0]:
        return writes
    if unnamed_stores(fs):
        return 0
    raise ValueError("driver accepts no early tests before the stores of a fragment that owns every pixel class (OE)")


def vertex_writes(row):
    """PIXEL flags for the stores of a pipeline's vertex, mesh or object function to
    device memory: writable pointers, or stores that only the code or the AIR
    shows (stage).

    A writable pointer of a mesh function says nothing: where the fragment
    reads primitive data, Apple marks every device pointer of the function, one
    it only reads too. What stage() found decides there. An object function that
    runs as a kernel is no stage: mesh.object_kernel() says it."""
    from dynamic import VERTEX_WRITES_MEMORY

    def stores(name):
        info = row["stages"][name]
        marked = any(e["flags"] for e in info["bindings"]["pointers"])
        return info.get("stores", marked) if name == "mesh" else info.get("stores") or marked

    stored = row.get("kernel", {}).get("stores") or any(stores(s) for s in ("vertex", "mesh", "object") if s in row["stages"])
    return VERTEX_WRITES_MEMORY if stored else 0


def check_unrasterized_writes(row, pipeline):
    """Refuse, by name, a pipeline without rasterization whose vertex function has a writable pointer, where the pass has
    a depth or stencil attachment. The driver leaves rasterization on in the vertex program so that the function runs,
    and on an M3 Pro (g15s) such a draw still wrote depth: what the pass drew behind it had holes (suite case
    vertex_writes_discard). Without such an attachment there is nothing for it to change.

    A store through a pointer in an argument buffer shows in no writable pointer. It is imported: the buffer gets its
    words, and where the draw writes depth it can leave the same holes."""
    if pipeline.get("rasterization_enabled", True) or not any(
            pipeline.get(f"{kind}_attachment_pixel_format") for kind in ("depth", "stencil")):
        return
    for entry in row["stages"].get("vertex", {}).get("bindings", {}).get("pointers", ()):
        if entry["flags"]:
            raise ValueError(f"unsupported vertex writable pointer (slot {entry.get('slot')}) without rasterization, beside a depth "
                             "or stencil attachment: the draw would still change it")


def zs_records(pipeline, layout, classes, release, flags=0, tiled=False):
    """Records DEPTH and PIXEL (owner d): attachment formats, sample count and
    what Apple's fragment updates. ``layout`` is None for a vertex-only pass,
    which updates no attachment itself. Record PIXEL is sent only when CORE
    cannot say it. ``flags`` are further PIXEL flags (owner c:
    ISIM_RECIPE_BLEND_CONSTANT). A tile function (``tiled``) may store a colour
    in several places, for different samples or on different paths: that makes
    it no sample-rate fragment."""
    from dynamic import (ALPHA_TO_COVERAGE, ALPHA_TO_ONE, DEPTH, PIXEL, SAMPLES,
                         depth, pixel)
    records = []
    formats = []
    for key in ("depth_attachment_pixel_format", "stencil_attachment_pixel_format"):
        name = pipeline.get(key)
        if name is not None and name not in PIXEL_VALUES:
            raise ValueError(f"unknown {key.split('_')[0]} format {name}")
        formats.append(PIXEL_VALUES[name] if name else 0)
    if any(formats):
        records.append((DEPTH, depth(*formats)))
    samples = pipeline["raster_sample_count"]
    if samples not in SAMPLES:
        raise ValueError(f"unsupported sample count {samples}")
    if layout is not None:
        if "pixel_writes" not in layout:
            raise ValueError("unsupported pixel protocol")
        for name in layout["pixel_writes"]:
            if not (tiled and name == "per_sample"):
                flags |= PIXEL_WRITES.get(name, 0)
        if pipeline.get("alpha_to_coverage_enabled"):
            flags |= ALPHA_TO_COVERAGE
        if pipeline.get("alpha_to_one_enabled"):
            flags |= ALPHA_TO_ONE
        # Apple's fragment takes class 1 for every depth, stencil or coverage
        # update; the loader must leave it to the fragment.
        if flags & 7 and release & 1:
            raise ValueError("depth or coverage update without its pixel class")
        if not release:
            flags |= PIXEL_OWNED
    if flags or samples not in (1, 4):
        records.append((PIXEL, pixel(samples, classes, release, flags)))
    return records


# What a fragment stage does to the attachments (pixel_state()): the physical write mask of each colour slot, Metal's
# imageblock sample length, the pixel classes the loader releases, the colour slots written and the PIXEL flags of
# stores to memory (fragment_writes()).
Pixels = namedtuple("Pixels", "masks size release classes writes")


def pixel_state(directory, chip, row, pipeline, stored, *, dynamic, tiles, block=(0, 0), tiled=False, options=None):
    """What a recipe says of its fragment stage's work on the attachments (Pixels), checked against ``stored``, the lanes
    recipes.stage found it to store per colour slot. Without a fragment function a pipeline writes nothing.

    ``tiles``: the code keeps Apple's tile offsets (record TILES). ``block``: the explicit imageblock
    (tiles.imageblock_struct). ``tiled``, ``options``: a tile function run as the fragment stage (tile.py)."""
    options = options or {}
    stencil = "fragment_function" not in pipeline
    fs = row["stages"].get("fragment")
    targets = pipeline["color_attachments"]
    # A vertex-only pass has no fragment: its colour slots are never written.
    masks = [0 if stencil else channels(a) for a in targets]
    if len(targets) > (8 if tiles else 2):
        raise ValueError("unexpected attachment layout")
    # Metal's imageblock sample length; refuses formats without a native tile.
    from tiles import block_slots
    size = imageblock_sample_length(targets[:len(targets) - len(block_slots(options.get("block", 0)))])
    release = 0 if stencil else int(fs["layout"]["pixel_release_mask"], 16)
    if release:
        from tiles import map_pixel_classes, pixel_pair_map
        release = map_pixel_classes(release, pixel_pair_map(release))
    classes = 0 if stencil else fs["layout"]["color_classes"]
    if not stencil and "loader_pixrel_hex" not in fs["layout"]:
        raise ValueError("unsupported pixel protocol")
    if not stencil and stored is not None:
        # The written slots are those Apple's fragment stores, which leaves
        # out a masked slot whose blend is a no-op. color_classes holds the
        # partitions the fragment orders, which may be more than those of the
        # slots it stores (read-only [[color(n)]], raster order groups).
        from dynamic import colour_partitions
        written = sum(1 << i for i, lanes in enumerate(stored) if lanes)
        # The struct's members are ordered by their raster order groups, not by
        # the private attachments that hold them: only the colour names a partition.
        # A tile function with barriers may also write the word back (slot 1).
        # So may, under form TR, any without.
        alone = tiled and bool({"helper", "plain"} & set(options))
        local = tiled and "tile_local" in row or alone
        private = sum(1 << len(targets) + i for i in range(len(block_slots(block[0]))))
        if block[0] and (written & ~(private if local else 0) or release if tiled else not (release or written)):
            raise ValueError("unsupported imageblock access or pixel order")
        if colour_partitions(written & ~private) & ~classes:
            raise ValueError("colour stores outside the masked slots")
        # Release 0 names no partition (classes holds the masked ones), and
        # a fragment that owns every class still stores colour.
        if not release and not written and not (block[0] and tiled or alone):
            raise ValueError("fragment owns every pixel class but stores no colour")
        classes = written
    writes = 0 if stencil else fragment_writes(
        fs, (directory / f"{chip}.fragment.GPU_LD_MD").read_bytes(),
        "depth" in fs["layout"].get("pixel_writes", ()), tiled)
    if writes and not dynamic:
        raise ValueError("fragment memory writes require the live compiler")
    if block[0] and tiled and "tile_local" in row and not writes:
        raise ValueError("explicit imageblock tile function with barriers stores nothing to memory")
    return Pixels(masks, size, release, classes, writes)


def recipe(chip, accept, row, pipeline, specs, slots, pixels, records, *, tiles, block=(0, 0), tiled=False, options=None):
    """The recipe of a compiled pipeline for a driver with ``accept`` (dynamic.accepted): its two stages (``specs``), the
    ``pixels`` of pixel_state() and the ``records`` its caller already has. Refuses, by name, what that driver does not
    take. Mesh pipelines (mesh.py) take the same recipes as render pipelines."""
    options = options or {}
    stencil = "fragment_function" not in pipeline
    struct_size, struct_at = block
    targets, samples = pipeline["color_attachments"], pipeline["raster_sample_count"]
    masks, _, release, classes, writes = pixels
    alone = tiled and bool({"helper", "plain"} & set(options))
    fs = row["stages"].get("fragment")
    records = list(records)
    from dynamic import (MAX_BUFFERS, RECIPE_BLEND_CONSTANT, SAMPLING, TARGETS, TILES, arguments,
                         buffers_record, check_accepted, encode, isr1_colours)
    from tiles import block_bytes, block_slots
    writes = owned_writes(writes, release, fs, accept)
    # CORE alone (the ISR1 form every deployed driver reads) when it can
    # name the slots; otherwise record TARGETS carries them whole and the
    # CORE colour slots stay empty.
    core = ["PIPE_FORMAT_" + FORMATS[a["pixel_format"]] if a["pixel_format"] in FORMATS else None
            for a in targets]
    core_masks = masks
    if struct_size:
        from dynamic import IMAGEBLOCK
        from tiles import BLOCK_FORMATS
        # The private render pass allocates the slots behind the colours. TILES moves each part
        # of Apple's struct to its slot's actual address.
        private = block_slots(struct_size)
        physical = targets + [{"pixel_format": BLOCK_FORMATS[n]} for n in private]
        records += [(TARGETS, targets_record(physical, masks + [(1 << n // 4) - 1 for n in private],
                                             apple_tile_offsets(targets)
                                             + [struct_at + 16 * i for i in range(len(private))])),
                    (TILES, b""), (IMAGEBLOCK, bytes([block_bytes(struct_size)]))]
        core, core_masks = [], []
    elif tiles and not stencil and (classes or alone or len(targets) > 2):
        # Record TILES: TARGETS holds every slot at Apple's offsets. A fragment that stores
        # no colour needs it only for more slots than a recipe has without it.
        records += [(TARGETS, targets_record(targets, masks)), (TILES, b"")]
        if options.get("block"):
            from dynamic import IMAGEBLOCK
            records.append((IMAGEBLOCK, bytes([options["block"]])))
        core, core_masks = [], []
    elif targets and not isr1_colours(core, masks, classes):
        records.append((TARGETS, targets_record(targets, masks)))
        core, core_masks = [], []
    blend = not stencil and f".binding = {BLEND_CONSTANT}" in specs[1]["loads"]
    stores = vertex_writes(row)
    check_unrasterized_writes(row, pipeline)
    records += zs_records(pipeline, None if stencil else fs["layout"], classes, release,
                          (RECIPE_BLEND_CONSTANT if blend else 0) | writes | stores, tiled)
    from sampling import record as sampling_record
    sampled = sampling_record(((s["compare"], s["one_d"], s["one_d_array"]) for s in specs),
                              "SW" in accept[0])
    if sampled:
        records.append((SAMPLING, sampled))
    records += arguments(specs)
    from dynamic import preamble
    records += preamble(specs)
    records += buffers_record(len(slots))
    if tiled:
        import tile
        # Record DISPATCH: the pair draws only through isim_cmd_dispatch_tile.
        tile.check_dispatch(accept, options.get("strip", False), chip, samples)
        records.append((tile.DISPATCH, tile.dispatch_record(options, row.get("tile_local"))))
    from dynamic import images_record
    records += images_record(specs)
    # Vertex descriptors travel in record VERTEX; CORE.packed stays 0.
    abi = encode(specs, core, core_masks, samples, min(len(slots), MAX_BUFFERS), classes,
                 release, 0, records)
    for spec in specs:
        if spec.get("images"):
            from dynamic import check_texture_writes
            check_texture_writes(accept, spec["image_types"])
    check_accepted(abi, accept)
    if writes:
        from dynamic import check_fragment_writes
        check_fragment_writes(accept, writes,
                              bool(pipeline.get("depth_attachment_pixel_format") or
                                   pipeline.get("stencil_attachment_pixel_format")))
    if stores:
        from dynamic import check_vertex_writes
        check_vertex_writes(accept)
    from dynamic import check_load_data, check_loads
    check_loads(specs, accept)
    check_load_data(specs, accept)
    if any("calls" in s for s in row["stages"].values()):
        from dynamic import check_calls
        check_calls(accept)
    from dynamic import check_attribute_strides
    check_attribute_strides(specs, records, accept)
    if not stencil and not classes and not alone:
        from dynamic import check_colourless
        check_colourless(accept)
    if not stencil and not release:
        from dynamic import check_owned
        check_owned(accept)
    from dynamic import check_kept_classes
    check_kept_classes(accept, release)
    from dynamic import check_table_inputs
    check_table_inputs(accept, records)
    from dynamic import check_constant_spills
    check_constant_spills(accept, specs, records)
    return abi


def generate(chip, root, capture, selected, out, mesa=None, *, dynamic=False):
    from linkage import linkage
    report = json.loads((root / "report.json").read_text())
    if report["chip"] != chip:
        raise ValueError("chip mismatch")
    c, rust, links = [], [], []
    for row in report["pipelines"]:
        ident = row["id"]
        if ident not in selected:
            continue
        directory = root / ident
        kind, pipeline = descriptor(capture / f"{ident}.txt")
        saved = json.loads((directory / "pipeline.mtlp-json").read_text())
        # The compiler took the plain script or, for function constants, the specialized
        # one, or one library per stage: with dynamic libraries, for stages with one name, and for the
        # application's own libraries (whole_libraries).
        scripts = [render_script(compiler_pipeline(pipeline), s) for s in (False, True)]
        if (capture / f"{ident}-dylib.metallibs").exists():
            scripts = [dylib_script(pipeline)]
        elif kind == "render" and (shared_name(pipeline) or whole_libraries(capture / f"{ident}.txt", pipeline)):
            scripts[0] = dylib_script(pipeline)
        # A tile request's render form (tile.py): its two compiles' scripts.
        tiled = (capture / f"{ident}.tile").exists()
        if tiled:
            if not dynamic:
                raise ValueError("tile render pipelines require the live compiler")
            import tile
            tile_options = tile.options(capture / f"{ident}.tile")
            scripts = [tile.scripts(pipeline, tile_options)]
        if kind != "render" or saved not in scripts:
            raise ValueError("pipeline changed")
        stencil = "fragment_function" not in pipeline
        if stencil:
            if not dynamic:
                raise ValueError("vertex-only imports require the live compiler")
            from linkage import stencil_vertex
            linkage_info, marker = stencil_vertex(directory, chip)
        elif tiled:
            from linkage import tile_linkage
            linkage_info, marker = tile_linkage(directory, chip, bool(tile_options.get("layered")))
        else:
            linkage_info = linkage(directory, chip)
        slots, resources, stages = [], [], []
        specs, images, records = [], [], []
        fs_stored = None
        # A driver that accepts record TILES moves Apple's colour tile offsets
        # at link: its fragments keep Apple's code for up to eight slots. Any
        # other driver gets the relocated body of one or two slots.
        if dynamic:
            from dynamic import TILES, accepted
            apple = TILES in accepted(capture / f"{ident}.accept")[1]
        else:
            apple = False
        # Bytes of the explicit imageblock struct the function names; a helper of tile_air.py names its
        # private attachments instead, as colours behind the pass's.
        struct_size, struct_at, block = 0, 0, tile_options.get("block", 0) if tiled else 0
        if apple and not stencil:
            from tiles import imageblock_struct
            struct_size, struct_at = imageblock_struct(directory, chip, pipeline, tiled, accepted(capture / f"{ident}.accept"))
        for name, key in (("vertex", "vs"), ("fragment", "fs")):
            if name == "fragment" and stencil:
                resources.append((0, 0))
                images.append(b"")
                continue
            info = row["stages"][name]
            if sha256((capture / f"{ident}-{name[:4]}.metallib").read_bytes()).hexdigest() != info["library_sha256"]:
                raise ValueError("input library changed")
            spec, image, bindings, masks, stored = stage(
                directory, chip, name, info, len(slots),
                sum(x.bit_count() + y.bit_count() for x, y in resources),
                linkage_info["remap"], mesa, dict(pipeline, explicit_block=(struct_size, struct_at)), tiles=apple)
            if name == "fragment":
                fs_stored = stored
            if name == "vertex" and "tessellation" in info["bindings"]:
                if not dynamic:
                    raise ValueError("post-tessellation vertex functions require the live compiler")
                from batch import TESS_PARTITION, TESS_STEP
                from dynamic import TESS, tess_record
                tess = info["bindings"]["tessellation"]
                # The driver programs the tessellator from the pipeline's own fields; the program must
                # have been compiled for the same ones.
                if (TESS_PARTITION[tess["partition"]] != pipeline.get("tessellation_partition_mode", "Pow2")
                        or TESS_STEP[tess["step"]] != pipeline.get("tessellation_factor_step_function",
                                                                   "Constant")):
                    raise ValueError("post-tessellation vertex function: linker partition or step differs "
                                     "from the pipeline")
                from vertex import patch_layouts, patch_tag
                tag = patch_tag((capture / f"{ident}-vert.metallib").read_bytes(), pipeline["vertex_function"])
                if tag is None or tag[0] != tess["quads"]:
                    raise ValueError("post-tessellation vertex function: metallib patch type differs from the "
                                     "linker's")
                layouts = []
                if "vertex_descriptor" in pipeline:
                    layouts = patch_layouts(pipeline, bindings,
                                            [e["slot"] for e in info["bindings"]["pointers"]], tag[1])
                records.append((TESS, tess_record(tess, layouts)))
            elif name == "vertex" and dynamic and "vertex_descriptor" in pipeline:
                from dynamic import VERTEX
                from vertex import bound
                pointers = [e["slot"] for e in info["bindings"]["pointers"] if "call" not in e]
                records.append((VERTEX, bound(chip, pipeline, spec, image, bindings, pointers, mesa)))
            for field in ("gprs", "staging", "pre_gprs", "pre_staging", "scratch", "pre_scratch"):
                spec[field] = int(linkage_info[key].get(field, 0))
            spec["scratch"] += info.get("stack", 0)  # of the functions a fragment calls through a table
            if "functions" in spec:
                if not dynamic:
                    raise ValueError("linked functions require the live compiler")
                from dynamic import FUNCTIONS
                records.append((FUNCTIONS, spec.pop("functions")))
            if "live_high" in spec and not dynamic:
                raise ValueError("constant program inputs past u63 require the live compiler")
            if not dynamic:
                from dynamic import LEGACY_LOAD_DATA, load_data
                if load_data(spec) > LEGACY_LOAD_DATA:
                    raise ValueError(f"load data past {LEGACY_LOAD_DATA} bytes requires the live compiler")
            if "calls" in info:
                # Linked dynamic library functions run on main's registers.
                if not dynamic:
                    raise ValueError("dynamic library calls require the live compiler")
                spec["gprs"] = max(spec["gprs"], int(info["calls"]["gprs"]))
            stages.append(initializer({k: v for k, v in spec.items() if k not in ("record_pointers", "images", "image_types")}))
            resources.append(masks)
            slots.extend((SLOTS[name], i) for i in bindings)
            specs.append(spec)
            images.append(image)
            if not dynamic:
                (out / f"{chip}-p{ident}.{name}.agx").write_bytes(image)
        form = dict(tiles=apple, block=(struct_size, struct_at), tiled=tiled, options=tile_options if tiled else None)
        pixels = pixel_state(directory, chip, row, pipeline, fs_stored, dynamic=dynamic, **form)
        if dynamic:
            from dynamic import check_linkage
            from linkage import linkage_blob
            accept = accepted(capture / f"{ident}.accept")
            abi = recipe(chip, accept, row, pipeline, specs, slots, pixels, records, **form)
            linkage_data = marker if stencil or tiled else linkage_blob(directory, chip)
            check_linkage(linkage_data, accept)
            driver = chip.encode("ascii") + struct.pack("<I", len(abi)) + abi + linkage_data
            request = bytearray()
            for suffix in (".txt", ".state", "-vert.metallib", "-frag.metallib"):
                data = b"" if stencil and suffix == "-frag.metallib" else (capture / f"{ident}{suffix}").read_bytes()
                request += struct.pack("<I", len(data)) + data
            accept = capture / f"{ident}.accept"
            if accept.exists():
                data = accept.read_bytes()
                request += struct.pack("<I", len(data)) + data
                # The optional sixth record, the dynamic libraries (worker.receive).
                bundle = capture / f"{ident}-dylib.metallibs"
                if bundle.exists():
                    data = bundle.read_bytes()
                    request += struct.pack("<I", len(data)) + data
            payload = bytearray(b"AGX1" + sha256(request).digest())
            for textures, samplers in resources:
                payload += struct.pack("<II", textures, samplers)
            # Values above 128 are rejected by old runtimes. 0x84 marks
            # an explicit imageblock in addition to the four colour bytes.
            # Bit 7 of the count: a tile function's stores that no buffer it names shows. The runtime refuses a dispatch
            # over some partial tiles to the others (tile.md).
            payload += bytes([0x84 if struct_size or block else pixels.size,
                              len(slots) | (0x80 if tiled and unnamed_stores(row["stages"]["fragment"]) else 0)])
            for table, index in slots:
                payload += bytes([table, index])
            for part in [driver, *images]:
                payload += struct.pack("<I", len(part)) + part
            return bytes(payload)
        from dynamic import MAX_BUFFERS
        if len(slots) > MAX_BUFFERS:
            raise ValueError("pushed buffers require the live compiler")
        samples = pipeline["raster_sample_count"]
        formats = ["PIPE_FORMAT_" + FORMATS[a["pixel_format"]] for a in pipeline["color_attachments"]]
        c.append(initializer(dict(stages=sequence(stages), formats=sequence(formats),
                                  masks=sequence(pixels.masks), samples=samples, buffers=len(slots),
                                  classes=row["stages"]["fragment"]["layout"]["color_classes"], release=hex(pixels.release),
                                  packed=int("vertex_descriptor" in pipeline))))
        links.append("case " + str(len(c)) + ": { if (fs) {\n" + linkage_info["fs_init"] +
                     "\n} else {\n" + linkage_info["vs_init"] + "\n} break; }")
        state = (capture / f"{ident}.state").read_text().splitlines()
        vs_hash, fs_hash = [rust_bytes(row["stages"][s]["library_sha256"]) for s in SLOTS]
        rust.append("Recipe {" + f'suffix:"p{ident}", vs:{vs_hash}, fs:{fs_hash}, '
                    + f'vs_name:{json.dumps(pipeline["vertex_function"])}, fs_name:{json.dumps(pipeline["fragment_function"])}, '
                    + f'colors:{json.dumps(state[0])}, layout:{json.dumps(state[1])}, samples:{samples}, '
                    + f'stencil:{str("stencil_attachment_pixel_format" in pipeline).lower()}, '
                    + f'triangle:{str(pipeline["input_primitive_topology"] == "Triangle").lower()}, '
                    + f'buffers:&{slots!r}, masks:{resources!r}, bytes:{pixels.size}' + "}")
    if len(c) != len(selected):
        raise ValueError("requested pipeline missing")
    (out / "recipes.rs").write_text("&[\n" + ",\n".join(rust) + "\n]\n")
    (out / "hk_isim_generated.h").write_text(
        f"#define ISIM_CHIP AGX_CHIP_{chip.upper()}\n"
        "static const struct isim_recipe recipes[] = {\n" + ",\n".join(c) +
        "\n};\nstatic void isim_linkage(struct hk_shader *s, unsigned id, bool fs) {\nswitch (id) {\n" +
        "\n".join(links) + '\ndefault: UNREACHABLE("invalid native recipe");\n}\n}\n')


def dynamic_pair(chip, compiled_root, capture_root, ident, mesa):
    return generate(chip, compiled_root, capture_root, {ident}, None, mesa, dynamic=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--mesa", type=Path, help="Borealis source for mixed-interpolation UVSW relocation")
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    generate(args.chip, args.compiled, args.capture, set(args.ids), args.output, args.mesa)

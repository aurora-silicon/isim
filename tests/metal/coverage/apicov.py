#!/usr/bin/env python3
"""x86Sim apicov: static Metal API coverage. For each public Metal protocol an iOS app gets an object of, the required
instance methods and property accessors the iOS SDK declares that the object's live class in the simulator runtime
does not implement (missing), implements only as -doesNotRecognizeSelector: (raises: Metal's abstract _MTL* methods)
or always ends in MTLReportFailure or an assertion (aborts: "not supported in the simulator"), or that libsimshim
answers only to refuse its feature by name (refuses: still a gap, tagged refuse in apicov-gaps.txt). The live classes are
MTLSimDriver's and MetalSerializer's, Metal.framework's _MTL* bases, QuartzCore's CAMetalDrawable and libsimshim's own
(its classes, the classes it makes at run time and the methods it adds with class_addMethod, read from
host/simshim/compat). Then the features of apicov-features.txt by the GPU families each mode claims: a claimed feature
is a gap when an entry point is one, or when Metal's own query answers NO (read from its code, or from
simshim_features.h's rows for the ones libsimshim answers) with no public query an app asks first. A claimed feature
whose public query answers NO is refused, the API's own way, and needs a "no" line in apicov-features.txt saying why.
A method that raises or aborts is "hidden" when libsimshim's table (host/simshim/compat/simshim_respond.h) has it: in a
user app -respondsToSelector: answers NO for it while the stub is what runs, so an app that asks first takes its
fallback. It is still a gap: an app that calls it without asking (an @available-guarded call, a required method it
trusts) still dies, as it does on a missing one. A raises or aborts that is not hidden answers YES and dies either way.
   apicov.py [--json] [--optional] [--quiet] [--table]   the gaps; exit 1 when apicov-gaps.txt does not list one, a
                                                       line there is no longer a gap, or a check cannot be made
   apicov.py --selectors [<file>]                      the selector list for libsimshim's X86SIM_METAL_COVERAGE
   apicov.py --live <dump> [--live <dump>...]          a live dump of X86SIM_METAL_COVERAGE against the static check
Inputs (each found on its own; an unset one is looked for in this checkout, then the repository's main checkout):
   X86SIM_SDK       iPhoneSimulator.sdk (sdks/iPhoneSimulator.sdk)
   X86SIM_RUNTIME   the RuntimeRoot apicov-gaps.txt was written for (runtimes/ios-27.3-*/RuntimeRoot, then
                    ~/.local/share/x86sim/runtimes); its Metal.framework/Metal is the one x86sim extracts from the cache
   ipsw (PATH or ~/.local/bin) for the cache's Metal and QuartzCore classes; clang for the SDK headers and simshim
   APICOV_CACHE     where ipsw's class dumps are kept, by cache UUID ($X86SIM_SCRATCH/apicov, else ~/scratch/apicov)
Nothing read from Apple's binaries is written to the repository: apicov-gaps.txt and apicov-features.txt are our own."""
import bisect
import glob
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import machobjc  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
GAPS = os.path.join(HERE, "apicov-gaps.txt")
FEATURES = os.path.join(HERE, "apicov-features.txt")
SIMSHIM = os.path.join(ROOT, "host", "simshim", "compat")
DSC_REL = "System/Library/Caches/com.apple.dyld/dyld_sim_shared_cache_arm64"
METAL_REL = "System/Library/Frameworks/Metal.framework/Metal"
IMAGES = {  # on disk, outside the cache
    "MTLSimDriver": "System/Library/PrivateFrameworks/MTLSimDriver.framework/MTLSimDriver",
    "MetalSerializer": "System/Library/PrivateFrameworks/MetalSerializer.framework/MetalSerializer",
}
CACHE_IMAGES = {"Metal": "/" + METAL_REL, "QuartzCore": "/System/Library/Frameworks/QuartzCore.framework/QuartzCore"}

# The class behind each protocol, and the code that makes it: an image's method (or function) whose code refers to
# the class (machobjc.class_refs), or simshim's function or method whose source names it. None: named only.
CHECKS = [
    ("MTLDevice", "MTLSimDevice", None),  # MTLCreateSystemDefaultDevice's: MTLSimDriver's device
    ("MTLCommandQueue", "MTLSimCommandQueue", ("MTLSimDriver", "-[MTLSimDevice newCommandQueueWithDescriptor:]")),
    ("MTLCommandBuffer", "MTLSimCommandBuffer", ("MTLSimDriver", "-[MTLSimCommandQueue commandBuffer]")),
    ("MTLRenderCommandEncoder", "MTLSimRenderCommandEncoder",
     ("MTLSimDriver", "-[MTLSimCommandBuffer renderCommandEncoderWithDescriptor:]")),
    ("MTLComputeCommandEncoder", "MTLSerializerComputeCommandEncoder",
     ("MTLSimDriver", "-[MTLSimCommandBuffer computeCommandEncoder]")),
    ("MTLBlitCommandEncoder", "MTLSimBlitCommandEncoder", ("MTLSimDriver", "-[MTLSimCommandBuffer blitCommandEncoder]")),
    ("MTLParallelRenderCommandEncoder", "MTLSerializerParallelRenderCommandEncoder",
     ("MTLSimDriver", "-[MTLSimCommandBuffer parallelRenderCommandEncoderWithDescriptor:]")),
    # Metal emulates ray tracing here
    ("MTLAccelerationStructureCommandEncoder", "_MTLSWRaytracingAccelerationStructureCommandEncoder",
     ("Metal", "-[_MTLCommandBuffer accelerationStructureCommandEncoder]")),
    ("MTLBuffer", "MTLSimBuffer", ("MTLSimDriver", "-[MTLSimDevice newBufferWithLength:options:pointer:copyBytes:deallocator:]")),
    ("MTLTexture", "MTLSimTexture", ("MTLSimDriver", "-[MTLSimDevice newTextureWithDescriptor:]")),
    ("MTLHeap", "MTLSimHeap", ("MTLSimDriver", "-[MTLSimDevice newHeapWithDescriptor:]")),
    # -[MTLSimDevice newEvent] is newSharedEvent
    ("MTLEvent", "MTLSimSharedEvent", ("MTLSimDriver", "-[MTLSimDevice newSharedEvent]")),
    ("MTLSharedEvent", "MTLSimSharedEvent", ("MTLSimDriver", "-[MTLSimDevice newSharedEvent]")),
    ("MTLFence", "MTLSimFence", ("MTLSimDriver", "-[MTLSimDevice newFence]")),
    ("MTLLibrary", "_MTLLibrary", ("Metal", "__ZN19MTLLibraryContainer10newLibraryEPU19objcproto9MTLDevice11objc_object")),
    ("MTLFunction", "_MTLFunctionInternal",
     ("Metal", "__ZN25MTLLibraryDataWithArchive11newFunctionEP8NSStringPU19objcproto9MTLDevice11objc_object")),
    ("MTLRenderPipelineState", "MTLSimRenderPipelineState",
     ("MTLSimDriver", "-[MTLSimDevice newRenderPipelineWithDescriptor:vertexVariant:fragmentVariant:errorMessage:]")),
    ("MTLComputePipelineState", "MTLSimComputePipelineState",
     ("MTLSimDriver", "-[MTLSimDevice newComputePipelineWithDescriptor:variant:errorMessage:]")),
    ("MTLSamplerState", "MTLSimSamplerState", ("MTLSimDriver", "-[MTLSimDevice newSamplerStateWithDescriptor:]")),
    ("MTLDepthStencilState", "MTLSimDepthStencilState", ("MTLSimDriver", "-[MTLSimDevice newDepthStencilStateWithDescriptor:]")),
    ("MTLArgumentEncoder", "MTLSimArgumentEncoder", ("MTLSimDriver", "-[MTLSimDevice newArgumentEncoderWithLayout:]")),
    ("MTLBinaryArchive", "_MTLBinaryArchive", ("Metal", "-[_MTLDevice newBinaryArchiveWithDescriptor:error:]")),
    ("MTLDynamicLibrary", "_MTLDynamicLibrary", ("Metal", "-[_MTLDevice newDynamicLibraryWithURL:options:error:]")),
    ("MTLLogState", "_MTLLogState", ("Metal", "-[_MTLDevice newLogStateWithDescriptor:error:]")),
    ("MTLCaptureScope", "MTLCaptureScope", ("Metal", "-[MTLCaptureManager newCaptureScopeWithDevice:]")),
    ("MTLResidencySet", "X86SimResidencySet", ("simshim", "make_set_class")),
    # libsimshim's own objects for linked functions (simshim_link.m): the pipeline states make them
    ("MTLFunctionHandle", "X86SimFunctionHandle", ("simshim", "lk_handle")),
    ("MTLVisibleFunctionTable", "X86SimVisibleFunctionTable", ("simshim", "lk_new_table")),
    ("CAMetalDrawable", "CAMetalDrawable", None),  # -[CAMetalLayer nextDrawable]'s (QuartzCore is only in the cache)
    ("MTL4CommandQueue", "X86SimMTL4CommandQueue", ("simshim", "dev_queue_d")),
    ("MTL4CommandAllocator", "X86SimMTL4CommandAllocator", ("simshim", "dev_alloc_d")),
    ("MTL4CommandBuffer", "X86SimMTL4CommandBuffer", ("simshim", "dev_cb")),
    ("MTL4ArgumentTable", "X86SimMTL4ArgumentTable", ("simshim", "dev_table")),
    ("MTL4RenderCommandEncoder", "X86SimMTL4RenderEncoder", ("simshim", "renderCommandEncoderWithDescriptor:options:")),
    ("MTL4ComputeCommandEncoder", "X86SimMTL4ComputeEncoder", ("simshim", "computeCommandEncoder")),
    ("MTL4CommitFeedback", "X86SimMTL4Feedback", ("simshim", "commit:count:options:")),
    ("MTL4Compiler", "X86SimMTL4Compiler", ("simshim", "dev_compiler")),
    ("MTL4CompilerTask", "X86SimMTL4CompilerTask", ("simshim", "task:")),
    ("MTL4PipelineDataSetSerializer", "X86SimMTL4Serializer", ("simshim", "dev_serializer")),
    ("MTL4Archive", "X86SimMTL4Archive", ("simshim", "dev_archive")),
    ("MTLResourceStateCommandEncoder", "X86SimResourceStateEncoder", ("simshim", "sp_state_encoder")),
    ("MTLIndirectCommandBuffer", "X86SimIndirectCommandBuffer", ("simshim", "ic_make_class")),
    ("MTLIndirectRenderCommand", "X86SimIndirectRenderCommand", ("simshim", "icb_render_command")),
    ("MTLIndirectComputeCommand", "X86SimIndirectComputeCommand", ("simshim", "icb_compute_command")),
    ("MTLIOCommandQueue", "X86SimMTLIOCommandQueue", ("simshim", "dev_io_queue")),
    ("MTLIOCommandBuffer", "X86SimMTLIOCommandBuffer", ("simshim", "x86sim_commandBuffer")),
    ("MTLIOFileHandle", "X86SimMTLIOFileHandle", ("simshim", "io_handle")),
]

# Protocols an app can ask for but gets no object of on this runtime, and the call that shows it:
# ("nil", image, symbol): the method only answers nil; ("raises", class, sel): the live class's method only raises;
# ("aborts", class, sel): the live class's method always ends in MTLReportFailure (an assertion: the process aborts);
# ("simshim", function): libsimshim refuses it by name (nil and an NSError naming it).
NO_CLASS = [
    ("MTLAccelerationStructure", ("raises", "MTLSimDevice", "newAccelerationStructureWithSize:")),
    ("MTLIntersectionFunctionTable", ("nil", "MTLSimDriver", "-[MTLSimDevice newIntersectionFunctionTableWithDescriptor:]")),
    ("MTLRasterizationRateMap", ("nil", "MTLSimDriver", "-[MTLSimDevice newRasterizationRateMapWithDescriptor:]")),
    ("MTL4CounterHeap", ("simshim", "dev_counter_heap")),
    ("MTLTensor", ("simshim", "dev_tensor")),
    ("MTL4MachineLearningCommandEncoder", ("simshim", "machineLearningCommandEncoder")),
]

# libsimshim's helpers around class_addMethod: name -> whether a call adds the method when the class lacks it ("adds")
# or only replaces one it has ("hooks": the helper returns when class_getInstanceMethod finds none)
HELPERS = {"put": "adds", "present_add": "adds", "hook_getter": "hooks", "lk_put": "adds", "lk_hook": "hooks",
           "put_dev": "adds"}
# Functions whose class_addMethod takes its class or selector from a variable, each checked by hand to only replace a
# method the class already has (class_getInstanceMethod first) or to add to a class no Metal protocol is checked on
HOOK_SITES = {
    ("simshim.c", "shim_bw_install"),       # MTLSerializer's texture makers, by shim_bw_names
    ("simshim.c", "shim_etc_put"),          # shim_etc_install passes existing instance methods on device, heap and texture
    ("simshim.c", "shim_ib_install"),       # MTLSerializerComputeCommandEncoder's imageblock size and threadgroup memory
    ("simshim.c", "shim_feat_install"),     # _MTLDevice's feature queries, by simshim_features.h's shim_feat_rows
    ("simshim.c", "shim_fam_added"),        # MTLSimDevice: init, initGPUFamilySupport, supportsFamily:, ... it has
    ("simshim.c", "shim_fam_rid_hook"),     # MTLSimTextures and MTLSimSamplerStates -gpuResourceID (own or inherited)
    ("simshim.c", "shim_getbytes_install"),  # MTLSimTexture's four-argument getBytes, which it has
    ("simshim_pipelines.m", "pipelines_install"),  # MTLCompiler's three pipeline methods, MTLSimDevice's -serialQueue (inherited)
    ("simshim_blit.m", "ml_install"),       # MTLSimBlitCommandEncoder's copies with a texture, by ml_calls
    ("simshim_rows.c", "rows_install"),     # MTLSimTexture's six-argument replaceRegion:, which it has
    ("simshim_mtl4.m", "hook_present_of"),  # the drawable's own -present
    ("simshim_mtl4.m", "sp_descriptors"),   # MTLTextureDescriptor and MTLHeapDescriptor: placement sparse page sizes
    ("simshim_arkit.c", "ar_install"),      # ARKit configurations' metaclasses
    ("simshim_nfc.c", "tag_class"),         # X86SimNFTag's metaclass (+resolveInstanceMethod:)
    ("simshim_nfc.c", "tag_resolve"),       # X86SimNFTag's properties, resolved by name
    ("simshim_touchtrace.c", "tt_hook"),    # UIKit and CATransaction, by tt_added's list (X86SIM_TOUCHTRACE)
    # respondsToSelector: and +instancesRespondToSelector: of simshim_respond.h's classes and MTLToolsObject: NSObject's,
    # which no checked protocol lists
    ("simshim_respond.c", "resp_set_method"),
}
# libsimshim's tables of the methods it carries on a class, by (file, table): the class they go to. Entries are
# { "<selector>", [(IMP)<function>,] "<types>" }, and a macro's rows for each use of it in the table. IMPL_TABLE_SITES
# install them (their class_addMethod and method_setImplementation take the class and selector from a table); an entry
# whose function is one of IMPL_REFUSALS refuses its call by name and is not read as carried.
IMPL_TABLES = {
    ("simshim_mesh.m", "entry_points"): "MTLSimDevice",  # its own aborting methods, given _MTLDevice's mesh flow
    ("simshim_mesh.m", "device_hooks"): "MTLSimDevice",
    ("simshim_mesh.m", "encoder_hooks"): "MTLSimRenderCommandEncoder",
    ("simshim_tile.m", "tile_device_hooks"): "MTLSimDevice",  # its own aborting methods
    ("simshim_tile.m", "tile_encoder_hooks"): "MTLSimRenderCommandEncoder",
    ("simshim_tile.m", "tile_pso_hooks"): "MTLSimRenderPipelineState",
}
IMPL_TABLE_SITES = {("simshim_mesh.m", "ms_install_device"), ("simshim_mesh.m", "ms_install_encoder"),
                    ("simshim_tile.m", "xt_install_device"), ("simshim_tile.m", "xt_install_encoder"),
                    ("simshim_tile.m", "tile_added")}
IMPL_REFUSALS = {("simshim_mesh.m", "enc_not_carried")}
TAGS = {
    "refuse": "refused by name on purpose",
    "fixing": "being fixed now (drop the line when the fix lands)",
    "must": "an engine calls it: open, to implement",
    "later": "to implement: nothing known calls it yet",
}
# libsimshim's tables of the methods it gives a class so that a feature it does not carry yet is refused by name
# rather than aborting or raising (entries { "<selector>", (IMP)<function>, "<types>" }), by (file, table): the class
# they go to. Each such method is "refuses": still a gap (apicov-gaps.txt tags it refuse) until the feature is carried.
# TABLE_SITES install them: their class_addMethod takes its class and selector from a table.
TABLES = {
    ("simshim_tile.m", "tile_tgmem_hooks"): "MTLSimRenderCommandEncoder",
}
TABLE_SITES = {("simshim_tile.m", "xt_add_table")}


# ---------------------------------------------------------------------------------------------------------------------
# Inputs

def _checkouts():
    """this checkout, then the repository's main checkout (a worktree's sdks/ and runtimes/ stay there)"""
    out = [ROOT]
    try:
        common = subprocess.run(["git", "-C", ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
        if common and os.path.dirname(common) != ROOT:
            out.append(os.path.dirname(common))
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def runtime_version(rt):
    try:
        with open(os.path.join(rt, "System/Library/CoreServices/SystemVersion.plist"), "rb") as f:
            p = plistlib.load(f)
        return p.get("ProductVersion"), p.get("ProductBuildVersion")
    except (OSError, ValueError):
        return None, None


def gaps_runtime(path=GAPS):
    """the (version, build) apicov-gaps.txt was written for"""
    with open(path) as f:
        for ln in f:
            m = re.match(r"#\s*runtime:\s*(\S+)\s+\((\w+)\)", ln)
            if m:
                return m.group(1), m.group(2)
    raise ValueError(f"{path}: no '# runtime: <version> (<build>)' line")


def find_inputs(sdk_only=False):
    """(inputs, None) or (None, why not): sdk, runtime, ipsw, clang, cache (sdk_only: the SDK and clang alone)"""
    want, build = gaps_runtime()
    sdk = os.environ.get("X86SIM_SDK") or next(
        (p for c in _checkouts() for p in [os.path.join(c, "sdks", "iPhoneSimulator.sdk")] if os.path.isdir(p)), None)
    if not sdk or not os.path.isfile(os.path.join(sdk, "System/Library/Frameworks/Metal.framework/Headers/MTLDevice.h")):
        return None, "no iPhoneSimulator.sdk (X86SIM_SDK, or sdks/ of this or the main checkout)"
    if sdk_only:
        clang = shutil.which("clang")
        return ({"sdk": sdk, "ios": want, "build": build, "clang": clang}, None) if clang else (None, "no clang")
    rt = os.environ.get("X86SIM_RUNTIME")
    if not rt:
        cands = [p for c in _checkouts() for p in sorted(glob.glob(os.path.join(c, "runtimes", f"ios-{want}-{build}-*", "RuntimeRoot")))]
        cands += sorted(glob.glob(os.path.expanduser(f"~/.local/share/x86sim/runtimes/ios-{want}-{build}-*/RuntimeRoot")))
        rt = next((p for p in cands if os.path.isfile(os.path.join(p, DSC_REL))), None)
    if not rt or not os.path.isfile(os.path.join(rt, DSC_REL)):
        return None, f"no iOS {want} ({build}) runtime (X86SIM_RUNTIME, or runtimes/ios-{want}-{build}-*)"
    if runtime_version(rt) != (want, build):
        return None, f"{rt} is iOS {runtime_version(rt)}; apicov-gaps.txt is for {want} ({build})"
    ipsw = shutil.which("ipsw") or next((p for p in [os.path.expanduser("~/.local/bin/ipsw")] if os.access(p, os.X_OK)), None)
    if not ipsw:
        return None, "no ipsw"
    clang = shutil.which("clang")
    if not clang:
        return None, "no clang"
    scratch = os.environ.get("X86SIM_SCRATCH")
    cache = os.environ.get("APICOV_CACHE") or (os.path.join(scratch, "apicov") if scratch else os.path.expanduser("~/scratch/apicov"))
    return {"sdk": sdk, "runtime": rt, "ios": want, "build": build, "ipsw": ipsw, "clang": clang, "cache": cache}, None


# ---------------------------------------------------------------------------------------------------------------------
# The SDK: every public protocol's instance methods, from clang's AST

def _json_docs(text):
    dec, i, n = json.JSONDecoder(), 0, len(text)
    while i < n:
        while i < n and text[i] in " \r\n\t":
            i += 1
        if i >= n:
            break
        o, i = dec.raw_decode(text, i)
        yield o


def clang_ast(clang, sdk, filt, src=None, path=None, lang="objective-c", target="arm64-apple-ios17.0-simulator", extra=()):
    cmd = [clang, "-x", lang, "-fsyntax-only", f"--target={target}", "-isysroot", sdk, "-Wno-everything", *extra,
           "-Xclang", "-ast-dump=json", "-Xclang", f"-ast-dump-filter={filt}", path or "-"]
    r = subprocess.run(cmd, input=src.encode() if src is not None else None, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"clang {path or '<stdin>'}: {r.stderr.decode(errors='replace')[:2000]}")
    return list(_json_docs(r.stdout.decode("utf-8", "replace")))


def _ver(v):
    return tuple(int(x) for x in v.split(".")) if v else ()


def _ios(node, ios):
    """(callable on iOS `ios`, introduced, deprecated) from a declaration's attributes; None: it says nothing"""
    said, ok, intro, dep = False, True, None, None
    for a in node.get("inner", []):
        k = a.get("kind")
        if k == "UnavailableAttr":
            said, ok = True, False
        elif k == "AvailabilityAttr" and a.get("platform") == "ios":
            said = True
            intro, dep = a.get("introduced") or intro, a.get("deprecated") or dep
            if a.get("unavailable") or (intro and _ver(intro) > _ver(ios)) or (a.get("obsoleted") and _ver(a["obsoleted"]) <= _ver(ios)):
                ok = False
    return (ok, intro, dep) if said else None


def _where(loc):
    loc = loc.get("expansionLoc", loc)
    return loc.get("file"), loc.get("offset")


_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def sdk_protocols(clang, sdk, ios):
    """{protocol: {"parents": [...], "ok": callable, "methods": {sel: {"optional", "prop", "deprecated", "header"}}}}"""
    src = "#import <Metal/Metal.h>\n#import <QuartzCore/CAMetalLayer.h>\n"
    docs = clang_ast(clang, sdk, "MTL", src=src, target=f"arm64-apple-ios{ios}-simulator")
    docs += clang_ast(clang, sdk, "CAMetalDrawable", src=src, target=f"arm64-apple-ios{ios}-simulator")
    texts, out = {}, {}
    for d in docs:
        if d.get("kind") != "ObjCProtocolDecl":
            continue
        p = out.setdefault(d["name"], {"parents": [], "ok": True, "methods": {}})
        p["parents"] = p["parents"] or [x["name"] for x in d.get("protocols") or []]
        st = _ios(d, ios)
        if st and not st[0]:
            p["ok"] = False
        members = [m for m in d.get("inner", []) if m.get("kind") == "ObjCMethodDecl" and m.get("instance")]
        if not members:
            continue
        f, _ = _where(d["loc"])
        if f not in texts:
            with open(f, errors="replace") as fh:
                texts[f] = _COMMENT.sub(lambda m: " " * len(m.group(0)), fh.read())
        b, e = d["range"]["begin"].get("offset"), d["range"]["end"].get("offset")
        marks = [(m.start(), m.group(1) == "optional") for m in re.finditer(r"@(optional|required)\b", texts[f][b:e])]
        for m in members:
            st = _ios(m, ios)
            if st and not st[0]:
                continue
            mf, off = _where(m["loc"])
            optional = False
            if mf in (None, f) and off is not None:
                for pos, opt in marks:
                    if b + pos < off:
                        optional = opt
            p["methods"].setdefault(m["name"], {"optional": optional, "prop": bool(m.get("isImplicit")),
                                                "deprecated": st[2] if st else None, "header": os.path.basename(f)})
    return out


def required(protos, name):
    """[(sel, declaring protocol, decl)] of `name` and its ancestors, NSObject's left to the root class"""
    seen, order, out, done = set(), [name], [], set()
    while order:
        p = order.pop(0)
        if p in seen or p == "NSObject" or p not in protos:
            continue
        seen.add(p)
        if not protos[p]["ok"]:
            continue
        for sel, d in protos[p]["methods"].items():
            if sel not in done:
                done.add(sel)
                out.append((sel, p, d))
        order += protos[p]["parents"]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The runtime: classes of MTLSimDriver and MetalSerializer (on disk), Metal and QuartzCore (in the cache, via ipsw)

def cache_uuid(dsc):
    with open(dsc, "rb") as f:
        h = f.read(0x68)
    if not h.startswith(b"dyld_v1"):
        raise ValueError(f"{dsc}: not a dyld shared cache")
    return h[0x58:0x68].hex()


def _cached(cache, name, make):
    path = os.path.join(cache, name)
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    text = make()
    os.makedirs(cache, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=cache, prefix=".part-")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)
    return text


def ipsw_dump(inp, image):
    dsc = os.path.join(inp["runtime"], DSC_REL)

    def make():
        r = subprocess.run([inp["ipsw"], "class-dump", dsc, CACHE_IMAGES[image], "--no-color"], capture_output=True)
        if r.returncode or not r.stdout:
            raise RuntimeError(f"ipsw class-dump {image}: {r.stderr.decode(errors='replace')[:500]}")
        return r.stdout.decode("utf-8", "replace")
    return _cached(inp["cache"], f"{cache_uuid(dsc)}-{image}.h", make)


def _split(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def parse_dump(text):
    """ipsw class-dump's text -> the shape of machobjc.objc_image (methods: {sel: None})"""
    classes, cats, protos, cur = {}, [], {}, None
    for ln in text.splitlines():
        m = re.match(r"@interface (\w+) \((\w*)\)(?:\s*<([^>]*)>)?", ln)
        if m:
            cur = {"class": m.group(1), "name": m.group(2), "protocols": _split(m.group(3)), "methods": {}}
            cats.append(cur)
            continue
        m = re.match(r"@interface (\w+)(?: : (\w+))?(?:\s*<([^>]*)>)?", ln)
        if m:
            cur = classes[m.group(1)] = {"super": m.group(2), "protocols": _split(m.group(3)), "methods": {}}
            continue
        m = re.match(r"@protocol (\w+)(?:\s*<([^>]*)>)?", ln)
        if m:
            protos[m.group(1)] = _split(m.group(2))
            cur = None
            continue
        if ln.startswith("@end"):
            cur = None
            continue
        m = re.match(r"-\[\w+(?:\s*\(\w*\))? ([^\]]+)\];", ln)
        if m and cur is not None:
            cur["methods"][m.group(1)] = None
    return {"classes": classes, "categories": cats, "protocols": protos}


def metal_on_disk(inp):
    """Metal's executable as x86sim extracts it from the cache (its symbols name every method), else extracted here"""
    p = os.path.join(inp["runtime"], METAL_REL)
    uuid = cache_uuid(os.path.join(inp["runtime"], DSC_REL))
    try:
        with open(os.path.join(inp["runtime"], ".x86sim-service-frameworks")) as f:
            marked = f.read().strip()
    except OSError:
        marked = None
    if os.path.isfile(p) and os.path.getsize(p) > 0 and marked in (None, uuid):
        return p
    out = os.path.join(inp["cache"], f"{uuid}-extract")
    got = os.path.join(out, "Metal")
    if not os.path.isfile(got):
        os.makedirs(out, exist_ok=True)
        subprocess.run([inp["ipsw"], "dyld", "extract", os.path.join(inp["runtime"], DSC_REL), "/" + METAL_REL, "-o", out],
                       check=True, capture_output=True)
    return got


# A failure whose message says the feature is not there (rather than that an argument is wrong): a gap where it is
# reached only on some path too
NOT_THERE = re.compile(r"not (?:supported|implemented)|unsupported|simulator|override|derived class|unreachable", re.I)


class Runtime:
    """every class of the four images: {"super", "protocols", "methods": {sel: state}, "image"}; a method's state is
    "impl", "raises" (only -doesNotRecognizeSelector:), "guarded" (that on some path), "aborts" (always ends in
    MTLReportFailure, __assert_rtn or abort), "aborts-if" (on some path, with a not-there message)"""

    def __init__(self, inp, simshim):
        self.classes, self.protos, self.paths, self.imps, self.why, self.machos, self.sels = {}, {}, {}, {}, {}, {}, {}
        rt = inp["runtime"]
        for image, rel in IMAGES.items():
            path = self.paths[image] = os.path.join(rt, rel)
            o = machobjc.objc_image(path)
            imps = {(c, s): a for c, d in o["classes"].items() for s, a in d["methods"].items()}
            self.imps[image] = {f"-[{c} {s}]": a for (c, s), a in imps.items()}
            self._add(image, o, self._states(path, imps))
        path = self.paths["Metal"] = metal_on_disk(inp)
        m = self._macho("Metal")
        self.imps["Metal"] = {n: a for n, a in m.syms.items() if n.startswith("-[")}
        self._add("Metal", parse_dump(ipsw_dump(inp, "Metal")), self._states(path, None))
        self._add("QuartzCore", parse_dump(ipsw_dump(inp, "QuartzCore")), {})
        self.refuses = simshim.get("refuses", {})
        self._add("simshim", {"classes": simshim["classes"], "categories": [], "protocols": {}}, {})
        self.adds = simshim["adds"]
        self.feature_rows = simshim.get("features", [])

    def _macho(self, image):
        if image not in self.machos:
            self.machos[image] = machobjc.MachO(self.paths[image])
            self.sels[image] = machobjc.objc_stub_sels(self.machos[image])
        return self.machos[image]

    def _states(self, path, imps):
        out = dict(machobjc.raising(path, imps))
        for key, (always, msg) in machobjc.failing(path, imps).items():
            if always:
                out[key] = "aborts"
            elif msg and NOT_THERE.search(msg) and out.get(key, "impl") == "impl":
                out[key] = "aborts-if"
            if always or msg and NOT_THERE.search(msg):
                self.why[key] = msg
        return out

    def _add(self, image, o, states):
        for name, c in o["classes"].items():
            self.classes[name] = {"super": c["super"], "protocols": list(c["protocols"]), "image": image,
                                  "methods": {s: states.get((name, s), "impl") for s in c["methods"]}}
        for cat in o["categories"]:
            c = self.classes.get(cat["class"])
            if c:  # a category's method replaces the class's own
                c["protocols"] += cat["protocols"]
                c["methods"].update({s: states.get((cat["class"], s), "impl") for s in cat["methods"]})
        for p, parents in o["protocols"].items():
            self.protos.setdefault(p, parents)

    def validators(self, sels):
        """{sel: {Metal function}}: where Metal's validation sends each of these queries"""
        return machobjc.validators(self._macho("Metal"), set(sels))

    def imp(self, cls, sel):
        """(image, address) of the method a class's instances run for sel, None for libsimshim's or none"""
        state, where = self.lookup(cls, sel)
        if not where or state == "simshim":
            return None
        image = self.classes[where]["image"]
        a = self.imps.get(image, {}).get(f"-[{where} {sel}]")
        return (image, a) if a is not None else None

    def answer(self, cls, sel, fams, dev=None, depth=0, profile=None):
        """what -[cls sel] (a feature query) answers for a process with these GPU families (and this feature profile),
        as far as its code shows: True, False, "simshim" (libsimshim answers it, for no profile given), "missing",
        "aborts"/"raises", or None (not read here: the live probe reads it)"""
        state, where = self.lookup(cls, sel)
        if state == "simshim" and profile is not None and any(r["sel"] == sel for r in self.feature_rows):
            return simshim_feature_answer(self.feature_rows, sel, profile, fams)
        if state in ("missing", "aborts", "raises", "simshim"):
            return state
        hit = self.imp(cls, sel)
        if not hit or depth > 4:
            return None
        image, a = hit
        t = machobjc.thin(self._macho(image), a, self.sels[image])
        if not t:
            c = machobjc.conjunction(self._macho(image), a, self.sels[image])
            if not c:
                return None
            got = [self.answer(cls, s, fams, dev, depth + 1) for s in c[1]]
            if any(g is False or g in QUERY_GAPS for g in got):
                return False if False in got else next(g for g in got if g in QUERY_GAPS)
            return True if all(g is True for g in got) else None
        if t[0] == "const":
            return bool(t[1])
        _, recv, sel2, x2 = t
        if sel2 == "supportsFamily:" and x2 is not None:
            return x2 in fams
        dev = dev or cls
        if recv == "self":
            return self.answer(cls, sel2, fams, dev, depth + 1)
        if cls == dev and sel2.startswith("familySupports") and "_MTLDeviceFeatureQueries" in self.classes:
            return self.answer("_MTLDeviceFeatureQueries", sel2, fams, dev, depth + 1)
        if cls == "_MTLDeviceFeatureQueries":  # its one object ivar is the device
            return self.answer(dev, sel2, fams, dev, depth + 1)
        return None

    def chain(self, cls):
        out = []
        while cls and cls in self.classes and cls not in out:
            out.append(cls)
            cls = self.classes[cls]["super"]
        return out + ([cls] if cls else [])

    def lookup(self, cls, sel):
        """(state, class): impl, raises, guarded, simshim (added by libsimshim), refuses (libsimshim's, refusing its
        feature by name), missing"""
        for c in self.chain(cls):
            if sel in self.refuses.get(c, {}):
                return "refuses", c
            if sel in self.adds.get(c, {}):
                return "simshim", c
            k = self.classes.get(c)
            if k and sel in k["methods"]:
                return k["methods"][sel], c
        return "missing", None

    def conforms(self, cls, proto, sdk_protos):
        todo, seen = [p for c in self.chain(cls) for p in self.classes.get(c, {}).get("protocols", [])], set()
        while todo:
            p = todo.pop()
            if p == proto:
                return True
            if p not in seen:
                seen.add(p)
                todo += self.protos.get(p, []) or sdk_protos.get(p, {}).get("parents", [])
        return False


# ---------------------------------------------------------------------------------------------------------------------
# libsimshim: its own classes (clang's AST) and the methods it adds at run time (its source)

def no_arc_sources(script=os.path.join(ROOT, "build", "mac-build-arm64-shims.sh")):
    """libsimshim's sources the shims build compiles without ARC (cc -fno-objc-arc ... simshim_x.m)"""
    with open(script) as f:
        return set(re.findall(r"-fno-objc-arc\b[^&]*?\s(simshim_\w+\.m)\b", f.read()))


def simshim_classes(clang, sdk, root=SIMSHIM):
    classes = {}
    mrc = no_arc_sources()
    for path in sorted(glob.glob(os.path.join(root, "*.m"))):
        arc = "-fno-objc-arc" if os.path.basename(path) in mrc else "-fobjc-arc"
        # metalhostd's wire headers: the build puts them beside libsimshim's sources
        for d in clang_ast(clang, sdk, "X86Sim", path=path, extra=(arc, "-I" + os.path.join(ROOT, "host", "metalhostd"))):
            k, name = d.get("kind"), d.get("name")
            if k == "ObjCInterfaceDecl" and (d.get("super") or d.get("protocols")):
                c = classes.setdefault(name, {"super": None, "protocols": [], "methods": {}})
                c["super"] = (d.get("super") or {}).get("name") or c["super"]
                c["protocols"] = [p["name"] for p in d.get("protocols") or []] or c["protocols"]
            elif k == "ObjCImplementationDecl":
                c = classes.setdefault(name, {"super": None, "protocols": [], "methods": {}})
                for m in d.get("inner", []):
                    if m.get("kind") == "ObjCMethodDecl" and m.get("instance"):
                        c["methods"][m["name"]] = None
    return classes


def _blank(text):
    """comments and the insides of string and character literals as spaces, at the same offsets"""
    out, i, n = list(text), 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            for k in range(i + 1, min(j, n)):
                out[k] = " " if text[k] != "\n" else "\n"
            i = j + 1
            continue
        else:
            i += 1
            continue
        for k in range(i, j):
            out[k] = " " if text[k] != "\n" else "\n"
        i = j
    return "".join(out)


def _close(code, i):
    """the offset of the parenthesis closing the one at i"""
    depth = 0
    for j in range(i, len(code)):
        if code[j] == "(":
            depth += 1
        elif code[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    return len(code)


def _args(text, code, i, j):
    """the top-level arguments between the parentheses at i and j, from text (split on code)"""
    out, depth, start = [], 0, i + 1
    for k in range(i + 1, j):
        if code[k] in "([{":
            depth += 1
        elif code[k] in ")]}":
            depth -= 1
        elif code[k] == "," and depth == 0:
            out.append(text[start:k].strip())
            start = k + 1
    out.append(text[start:j].strip())
    return out


def functions(text, code):
    """[(name, body start, body end)] of each top-level function or Objective-C method"""
    out, depth, last, start = [], 0, 0, None
    for k, c in enumerate(code):
        if c == "{":
            if depth == 0:
                head = code[last:k]
                m = re.match(r"\s*[-+]\s*\([^)]*\)\s*(.*)", head, re.S)
                if m:  # an Objective-C method: its selector
                    kw = re.findall(r"(\w+)\s*:", m.group(1))
                    name = "".join(w + ":" for w in kw) if kw else m.group(1).split()[0]
                else:
                    names = re.findall(r"(\w+)\s*\(", head)
                    name = names[0] if names else None
                start = (name, k)
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                if start and start[0]:
                    out.append((start[0], start[1], k))
                last, start = k + 1, None
        elif c == ";" and depth == 0:
            last = k + 1
        elif depth == 0 and code.startswith("@end", k) or depth == 0 and code.startswith("@implementation", k):
            last = k
    return out


def _sel_literal(arg):
    m = re.fullmatch(r'(?:SEL_|sel_registerName|sel_getUid)\s*\(\s*"([^"]+)"\s*\)|@selector\s*\(\s*([\w:]+)\s*\)|"([^"]+)"', arg)
    return next((g for g in m.groups() if g), None) if m else None


def _params(code, fstart):
    """the parameter names of the function whose body starts at fstart"""
    j = code.rfind(")", 0, fstart)
    if j < 0 or code[j + 1:fstart].strip():
        return []
    depth, i = 0, j
    while i >= 0:
        depth += code[i] == ")"
        depth -= code[i] == "("
        if depth == 0:
            break
        i -= 1
    out = []
    for a in code[i + 1:j].split(","):
        m = re.search(r"(\w+)\s*(?:\[\s*\])?\s*$", a)
        out.append(m.group(1) if m else None)
    return out


def _class_of(ctx, var, k, at, depth=0):
    """the classes a variable names at a call in function k of a file (ctx: text, code, functions): a literal
    (objc_getClass("X"), CLS(X)), the last assignment to it before the call, or for a parameter of the function, the
    argument each call of the function passes"""
    text, code, funcs = ctx
    m = re.fullmatch(r"CLS\s*\(\s*(\w+)\s*\)", var)
    if m:
        return {m.group(1)}
    m = re.fullmatch(r'\(?\s*(?:\(Class\)\s*)?objc_getClass\s*\(\s*"(\w+)"\s*\)\s*\)?', var)
    if m:
        return {m.group(1)}
    if not re.fullmatch(r"\w+", var) or k < 0:
        return set()
    name, fstart, _ = funcs[k]
    found, assigned = set(), False
    for m in re.finditer(r"(?<![\w.>])" + re.escape(var) + r"\s*=(?!=)", code[fstart:at]):
        assigned = True
        s = fstart + m.end()
        e = s
        d = 0
        while e < at and not (d == 0 and code[e] in ",;"):
            d += code[e] in "([{"
            d -= code[e] in ")]}"
            e += 1
        expr = text[s:e]
        a = re.search(r"objc_allocateClassPair\s*\(", expr)
        if a:
            i = s + a.end() - 1
            args = _args(text, code, i, _close(code, i))
            lit = re.fullmatch(r'"(\w+)"', args[1]) if len(args) > 1 else None
            found = {lit.group(1)} if lit else set()
            continue
        g = re.findall(r'objc_getClass\s*\(\s*"(\w+)"\s*\)|CLS\s*\(\s*(\w+)\s*\)', expr)
        names = {x or y for x, y in g}
        found = names if len(names) == 1 and not re.search(r"object_getClass|class_getSuperclass", expr) else set()
    if assigned or depth > 3:
        return found
    params = _params(code, fstart)
    if var not in params:
        return set()
    idx, out = params.index(var), set()
    for m in re.finditer(r"(?<![\w.>$])" + re.escape(name) + r"\s*\(", code):
        i = m.end() - 1
        j = _close(code, i)
        if re.match(r"\s*\{", code[j + 1:]):  # its definition
            continue
        args = _args(text, code, i, j)
        kk = bisect.bisect_right([f[1] for f in funcs], m.start()) - 1
        if idx < len(args) and kk >= 0 and funcs[kk][1] <= m.start() <= funcs[kk][2]:
            out |= _class_of(ctx, args[idx], kk, m.start(), depth + 1)
    return out


def simshim_sites(root=SIMSHIM):
    """every call that may add a method: [{"file", "func", "line", "call", "cls", "sel", "kind"}]
    kind: "adds" (classes and selector read; also each row of TABLES, on its class), "hooks" (only replaces a method
    the class has), "table" (a TABLE_SITES call: its rows are the "adds" of TABLES), "opaque" (not read)"""
    sites = []
    for path in sorted(glob.glob(os.path.join(root, "*.c")) + glob.glob(os.path.join(root, "*.m"))):
        with open(path, errors="replace") as f:
            text = f.read()
        code = _blank(text)
        funcs = functions(text, code)
        starts = [s for _, s, _ in funcs]
        names = "|".join(["class_addMethod", "class_replaceMethod", *HELPERS])
        for m in re.finditer(r"(?<![\w.>$])(" + names + r")\s*\(", code):
            call, i = m.group(1), m.end() - 1
            j = _close(code, i)
            if re.match(r"\s*\{", code[j + 1:]):  # a helper's definition
                continue
            args = _args(text, code, i, j)
            if len(args) < 2 or re.fullmatch(r"(?:const\s+)?\w+\s*\*?\s*\w+", args[0]) and " " in args[0].strip():
                continue  # a declaration
            k = bisect.bisect_right(starts, m.start()) - 1
            if not (k >= 0 and funcs[k][1] <= m.start() <= funcs[k][2]):
                k = -1
            func = funcs[k][0] if k >= 0 else None
            site = {"file": os.path.basename(path), "func": func, "line": text.count("\n", 0, m.start()) + 1, "call": call}
            if func in HELPERS:  # the helper's own class_addMethod: its callers are the sites
                continue
            sel = _sel_literal(args[1])
            cls = sorted(_class_of((text, code, funcs), args[0], k, m.start()))
            site.update(cls=cls, sel=sel)
            if (site["file"], func) in IMPL_TABLE_SITES:  # "implements": what it adds is simshim_impl_tables'
                site["kind"] = "implements"
                sites.append(site)
                continue
            if HELPERS.get(call) == "hooks":
                site["kind"] = "hooks"
            elif (site["file"], func) in HOOK_SITES:
                site["kind"] = "hooks"
            elif (site["file"], func) in TABLE_SITES:
                site["kind"] = "table"
            else:
                site["kind"] = "adds" if cls and sel else "opaque"
            sites.append(site)
    refuses, _ = simshim_tables(root)
    for cls, sels in sorted(refuses.items()):
        for sel, where in sorted(sels.items()):
            name, table = where.split(":")
            with open(os.path.join(root, name), errors="replace") as f:
                text = f.read()
            at = text.find(f'"{sel}"', text.find(f"{table}[]"))
            sites.append({"file": name, "func": table, "line": text.count("\n", 0, at) + 1, "call": table, "cls": [cls],
                          "sel": sel, "kind": "adds"})
    return sites


def simshim_tables(root=SIMSHIM):
    """({class: {sel: "file:table"}}, problems): the methods of TABLES"""
    out, problems = {}, []
    for (name, table), cls in sorted(TABLES.items()):
        path = os.path.join(root, name)
        if not os.path.exists(path):
            problems.append(f"{name}: no such file for its table {table}")
            continue
        with open(path, errors="replace") as f:
            text = f.read()
        code = _blank(text)
        m = re.search(r"\b" + re.escape(table) + r"\s*\[\s*\]\s*=\s*\{", code)
        end = code.find("};", m.end()) if m else -1
        sels = re.findall(r'\{\s*"([\w:]+)"\s*,\s*\(IMP\)\s*\w+\s*,\s*"[^"]*"\s*\}', text[m.end():end]) if end > 0 else []
        if not sels:
            problems.append(f"{name}: no table {table} of {{ \"<selector>\", (IMP)<function>, \"<types>\" }} entries")
        elif not re.search(r"\b" + re.escape(table) + r"\b", code[end:]):
            problems.append(f"{name}: its table {table} is not installed")
        for sel in sels:
            out.setdefault(cls, {})[sel] = f"{name}:{table}"
    return out, problems


def simshim_made_classes(root=SIMSHIM):
    """the classes libsimshim makes at run time (objc_allocateClassPair): {name: {"super", "protocols"}}"""
    out = {}
    for path in sorted(glob.glob(os.path.join(root, "*.c")) + glob.glob(os.path.join(root, "*.m"))):
        with open(path, errors="replace") as f:
            text = f.read()
        code = _blank(text)
        for fn, s, e in functions(text, code):
            body = text[s:e]
            for m in re.finditer(r'objc_allocateClassPair\s*\(\s*objc_getClass\s*\(\s*"(\w+)"\s*\)\s*,\s*"(\w+)"', body):
                c = out.setdefault(m.group(2), {"super": m.group(1), "protocols": []})
                for p in re.findall(r'objc_getProtocol\s*\(\s*"(\w+)"\s*\)', body):
                    if re.search(r"class_addProtocol\s*\(", body):
                        c["protocols"].append(p)
    return out


def _strings(text):
    """the concatenated C string literals in text"""
    return "".join(bytes(s, "utf-8").decode("unicode_escape") for s in re.findall(r'"((?:[^"\\]|\\.)*)"', text))


def simshim_feature_rows(root=SIMSHIM):
    """simshim_features.h's shim_feat_rows: [{"sel", "feature", "families": {MTLGPUFamily}, "modes": {"native",
    "translation"}, "why", "offers": {the SHIM_OFFERS_* the GPU must have}}], in its order"""
    with open(os.path.join(root, "simshim_features.h")) as f:
        text = f.read()
    code = _blank(text)
    m = re.search(r"shim_feat_rows\s*\[\s*\]\s*=\s*\{", code)
    out, depth, paren, cuts = [], 0, 0, []
    for j in range(m.end() - 1 if m else len(code), len(code)):
        ch = code[j]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
        elif ch == "{":
            depth += 1
            cuts = [j + 1]
        elif ch == "," and depth == 2 and paren == 0:
            cuts.append(j + 1)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
            fields = [text[a:b - 1] for a, b in zip(cuts, cuts[1:] + [j + 1])]
            if len(fields) not in (5, 6):
                raise ValueError(f"simshim_features.h: a row of {len(fields)} fields: {text[cuts[0]:j]!r}")
            fams = {1000 + int(n) for n in re.findall(r"SHIM_FAM_APPLE\((\d+)\)", fields[2])}
            fams |= {FAMILIES["Mac2"]} if "SHIM_FAM_MAC2" in fields[2] else set()
            out.append({"sel": _strings(fields[0]), "feature": _strings(fields[1]), "families": fams,
                        "modes": {w.lower() for w in re.findall(r"SHIM_MODE_(\w+)", fields[3])},
                        "why": _strings(fields[4]), "offers": set(re.findall(r"SHIM_OFFERS_(\w+)", "".join(fields[5:])))})
    return out


def simshim_offers(root=SIMSHIM):
    """simshim_features.h's SHIM_OFFERS_*, what a host's GPU can offer: {name: bit}"""
    with open(os.path.join(root, "simshim_features.h")) as f:
        return {n: int(v) for n, v in re.findall(r"#define SHIM_OFFERS_(\w+) (\d+)u", f.read())}


def simshim_feature_queries(root=SIMSHIM):
    """the queries libsimshim answers on MTLSimDevice (simshim_features.h's shim_feat_rows), in order"""
    return [r["sel"] for r in simshim_feature_rows(root)]


def feature_mode(profile):
    """simshim_features.h's shim_feat_mode: "native", "translation" or None (profile 0 and 1: system processes)"""
    return "translation" if profile >= 10000 else "native" if profile > 1 else None


def simshim_feature_answer(rows, sel, profile, families):
    """what libsimshim answers for sel in a process with this profile and these families (shim_feat_supported), on a GPU
    that offers what the row names"""
    return any(r["sel"] == sel and feature_mode(profile) in r["modes"] and r["families"] & set(families) for r in rows)


RESPOND_KINDS = {"r": "raises", "a": "aborts"}


def simshim_hidden(root=SIMSHIM):
    """libsimshim's respondsToSelector: table (simshim_respond.h's shim_resp_stubs): {(class, sel): {"kind": "raises" or
    "aborts", "why": None (a line of apicov-gaps.txt) or why it is there without one}}, in the table's order"""
    with open(os.path.join(root, "simshim_respond.h")) as f:
        text = f.read()
    code = _blank(text)
    macros = {m.group(1): m.group(2) for m in re.finditer(r'#define\s+(\w+)\s+"([^"]*)"', text)}
    m = re.search(r"shim_resp_stubs\s*\[\s*\]\s*=\s*\{", code)
    if not m:
        raise ValueError("simshim_respond.h: no shim_resp_stubs table")
    end = code.index("};", m.end())
    out = {}
    entry = re.compile(r"""\{\s*"(\w+)"\s*,\s*"([\w:]+)"\s*,\s*'(\w)'\s*,\s*(NULL|\w+|"[^"]*")\s*\}""")
    for e in entry.finditer(text, m.end(), end):
        if code[e.start()] != "{":  # in a comment
            continue
        cls, sel, kind, why = e.groups()
        if kind not in RESPOND_KINDS:
            raise ValueError(f"simshim_respond.h: -[{cls} {sel}]: kind {kind!r} is not r or a")
        if (cls, sel) in out:
            raise ValueError(f"simshim_respond.h: -[{cls} {sel}] twice")
        why = None if why == "NULL" else why[1:-1] if why.startswith('"') else macros.get(why, why)
        out[(cls, sel)] = {"kind": RESPOND_KINDS[kind], "why": why}
    # every entry between the braces was read
    if len(out) != len(re.findall(r"\{", code[m.end():end])):
        raise ValueError("simshim_respond.h: an entry of shim_resp_stubs apicov cannot read")
    return out


def _expand(text, body):
    """body with each use of a one-argument macro of text (NAME("x")) replaced by the macro's text for that argument"""
    for m in re.finditer(r"^[ \t]*#define\s+(\w+)\(\s*(\w+)\s*\)((?:[^\n]*\\\n)*[^\n]*)", text, re.M):
        name, param, mac = m.group(1), m.group(2), m.group(3).replace("\\\n", "\n")

        def use(u, mac=mac, param=param):
            arg = u.group(1)
            return re.sub(r'("(?:[^"\\]|\\.)*")|\b' + re.escape(param) + r"\b", lambda t: t.group(1) or arg, mac)
        body = re.sub(r"\b" + re.escape(name) + r'\s*\(\s*("(?:[^"\\]|\\.)*")\s*\)', use, body)
    return body


def simshim_impl_tables(root=SIMSHIM):
    """the methods of IMPL_TABLES libsimshim carries: {class: {sel: "file:table"}}. ValueError on a table it cannot
    read or that none of IMPL_TABLE_SITES installs"""
    out = {}
    for (name, table), cls in sorted(IMPL_TABLES.items()):
        path = os.path.join(root, name)
        if not os.path.exists(path):
            raise ValueError(f"{name}: no such file for its table {table}")
        with open(path, errors="replace") as f:
            text = f.read()
        code = _blank(text)
        m = re.search(r"\b" + re.escape(table) + r"\s*\[\s*\]\s*(?:\[\s*\d+\s*\]\s*)?=\s*\{", code)
        if not m:
            raise ValueError(f"{name}: no table {table}")
        depth, end = 0, None
        for j in range(m.end() - 1, len(code)):
            depth += code[j] == "{"
            depth -= code[j] == "}"
            if depth == 0:
                end = j
                break
        # its entries, comments dropped and macro rows expanded
        body = re.sub(r'("(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\')|//[^\n]*|/\*.*?\*/', lambda t: t.group(1) or " ",
                      text[m.end():end], flags=re.S)
        body = _expand(text, body)
        bcode = _blank(body)
        entries, depth, start, rest = [], 0, None, []
        for j, c in enumerate(bcode):
            if c == "{":
                depth += 1
                if depth == 1:
                    start = j
            elif c == "}":
                depth -= 1
                if depth == 0:
                    entries.append((start + 1, j))
            elif depth == 0 and not c.isspace() and c != ",":
                rest.append(c)
        if rest or not entries:
            raise ValueError(f"{name}: {table} is not a table of {{ \"<selector>\", [(IMP)<function>,] \"<types>\" }} entries")
        refusals = {fn for f, fn in IMPL_REFUSALS if f == name}
        for s, e in entries:
            fields = _args(body, bcode, s - 1, e)
            ok = len(fields) in (2, 3) and re.fullmatch(r'(?:"[^"]*"\s*)+', fields[0]) and re.fullmatch(r'"[^"]*"', fields[-1])
            fn = re.fullmatch(r"\(IMP\)\s*(\w+)", fields[1]) if ok and len(fields) == 3 else None
            sel = _strings(fields[0]) if ok else ""
            if not ok or len(fields) == 3 and not fn or not re.fullmatch(r"[A-Za-z_][\w:]*", sel):
                raise ValueError(f"{name}: an entry of {table} apicov cannot read: {{{body[s:e].strip()}}}")
            if fn and fn.group(1) in refusals:
                continue
            out.setdefault(cls, {})[sel] = f"{name}:{table}"
        installs = [(fn, s, e) for fn, s, e in functions(text, code) if (name, fn) in IMPL_TABLE_SITES]
        if not any(re.search(r"\b" + re.escape(table) + r"\b", code[s:e]) for _, s, e in installs):
            raise ValueError(f"{name}: its table {table} is not installed (IMPL_TABLE_SITES)")
    return out


def simshim_model(clang, sdk, root=SIMSHIM):
    adds = {}
    for s in simshim_sites(root):
        if s["kind"] == "adds":
            for c in s["cls"]:
                adds.setdefault(c, {})[s["sel"]] = f'{s["file"]}:{s["line"]}'
    for c, sels in simshim_impl_tables(root).items():
        for sel, where in sels.items():
            adds.setdefault(c, {}).setdefault(sel, where)
    rows = simshim_feature_rows(root)
    for r in rows:
        adds.setdefault("MTLSimDevice", {}).setdefault(r["sel"], "simshim.c:shim_feat_install")
    classes = simshim_classes(clang, sdk, root)
    for name, c in simshim_made_classes(root).items():
        classes.setdefault(name, {"super": c["super"], "protocols": c["protocols"], "methods": {}})
    return {"classes": classes, "adds": adds, "features": rows}


def simshim_func_mentions(func, name, root=SIMSHIM):
    """libsimshim's function (or method) `func` names `name` in its body"""
    for path in sorted(glob.glob(os.path.join(root, "*.c")) + glob.glob(os.path.join(root, "*.m"))):
        with open(path, errors="replace") as f:
            text = f.read()
        code = _blank(text)
        for fn, s, e in functions(text, code):
            if fn == func and re.search(r"\b" + re.escape(name) + r"\b", text[s:e]):
                return True
    return False


def simshim_func_refuses(func, root=SIMSHIM):
    """libsimshim's `func` answers by refusing (m4_refuse / a 'refused:' message) and makes no object"""
    for path in sorted(glob.glob(os.path.join(root, "*.c")) + glob.glob(os.path.join(root, "*.m"))):
        with open(path, errors="replace") as f:
            text = f.read()
        for fn, s, e in functions(text, _blank(text)):
            if fn == func:
                body = text[s:e]
                return bool(re.search(r"m4_refuse\s*\(|refused:", body)) and not re.search(r"\b(alloc|new)\]", body)
    return False


# ---------------------------------------------------------------------------------------------------------------------
# The check

def load_gaps(path=GAPS):
    """{(protocol or feature:<name>, sel): (tag, reason)}"""
    out = {}
    with open(path) as f:
        for n, ln in enumerate(f, 1):
            ln = ln.rstrip("\n")
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            parts = ln.split(None, 3)
            if len(parts) < 4:
                raise ValueError(f"{path}:{n}: want '<protocol> <selector> <tag> <reason>'")
            p, sel, tag, reason = parts
            if tag not in TAGS:
                raise ValueError(f"{path}:{n}: tag {tag!r} is not one of {', '.join(TAGS)}")
            if (p, sel) in out:
                raise ValueError(f"{path}:{n}: {p} {sel} twice")
            out[(p, sel)] = (tag, reason)
    return out


FAMILIES = {**{f"Apple{n}": 1000 + n for n in range(1, 11)}, "Mac2": 2002, "Common1": 3001, "Common2": 3002,
            "Common3": 3003, "Metal3": 5001, "Metal4": 5002}


def _families(words, path, n):
    out = set()
    for w in words:
        m = re.fullmatch(r"(Apple)(\d+)-(\d+)", w)
        if m:
            out |= {FAMILIES[f"Apple{k}"] for k in range(int(m.group(2)), int(m.group(3)) + 1)}
        elif w in FAMILIES:
            out.add(FAMILIES[w])
        else:
            raise ValueError(f"{path}:{n}: no GPU family {w!r}")
    return out


def load_features(path=FEATURES):
    """(modes, features): [{"name", "profile", "chips", "families": {MTLGPUFamily}}],
    [{"name", "families": [word], "query", "metal", "calls": [(protocol, sel)], "probe", "no": {mode: why}}]"""
    modes, feats = [], []
    with open(path) as f:
        for n, ln in enumerate(f, 1):
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            w = ln.split()
            if not ln[0].isspace():
                if w[0] == "mode" and len(w) >= 5:
                    modes.append({"name": w[1], "profile": int(w[2]), "chips": w[3].split(","),
                                  "families": _families(w[4:], path, n)})
                elif w[0] == "feature" and len(w) >= 3:
                    _families(w[2:], path, n)
                    feats.append({"name": w[1], "families": w[2:], "query": None, "metal": None, "calls": [],
                                  "probe": None, "no": {}})
                else:
                    raise ValueError(f"{path}:{n}: want 'mode ...' or 'feature ...'")
            elif feats and w[0] in ("query", "metal", "probe") and len(w) == 2:
                feats[-1][w[0]] = w[1]
            elif feats and w[0] == "calls" and len(w) == 3:
                feats[-1]["calls"].append((w[1], w[2]))
            elif feats and w[0] == "no" and len(w) >= 3:
                names = [m["name"] for m in modes] if w[1] == "every" else w[1].split(",")
                for m in names:
                    if m not in [md["name"] for md in modes] or m in feats[-1]["no"]:
                        raise ValueError(f"{path}:{n}: 'no' names mode {m!r}: not a mode, or twice")
                    feats[-1]["no"][m] = " ".join(w[2:])
            else:
                raise ValueError(f"{path}:{n}: want 'query|metal|probe <name>', 'calls <protocol> <selector>' or "
                                 "'no <mode>[,<mode>...]|every <why>'")
    return modes, feats


def claims(feature, families):
    """a process with these families is told it has the feature: AppleN covers AppleN and later Apple families"""
    for w in feature["families"]:
        code = FAMILIES[w]
        if 1001 <= code <= 1099 and any(code <= c <= 1099 for c in families) or code in families:
            return True
    return False


def _returns_nil(path, addr):
    m = machobjc.MachO(path)
    return [m.u32(addr), m.u32(addr + 4)] == [0xD2800000, 0xD65F03C0]  # mov x0, #0; ret


GAP_STATES = ("missing", "raises", "aborts", "refuses")
QUERY_GAPS = ("missing", "raises", "aborts")


def feature_rows(rt, protos, feats, modes, classes):
    """one row per feature: in which modes it is claimed, what its queries answer there, and its entry points' states.
    verdict per mode: "refused" (its public query answers NO: the API's own way to say so), "gap" (claimed, and a
    query is missing or aborts, Metal's own query answers NO with no public query to ask first, or an entry point
    is missing, raises or aborts), "live" (a query answer not read here), "ok"; "-" where it is not claimed.
    A refused mode needs the feature's "no" line for it (why it is narrowed), and a "no" line names only modes that
    claim the feature and do not answer YES: a problem otherwise"""
    none = {p for p, _ in NO_CLASS}
    out, problems = [], []
    checked = rt.validators({f["metal"] for f in feats if f["metal"]})
    for f in feats:
        asked_in = sorted(checked.get(f["metal"], ())) if f["metal"] else []
        calls = []
        for p, sel in f["calls"]:
            if p not in protos or not any(s == sel for s, _, _ in required(protos, p)):
                problems.append(f"feature {f['name']}: the SDK declares no -{sel} in {p} or what it inherits")
            if p in none:
                calls.append({"protocol": p, "sel": sel, "class": None, "state": "no object"})
                continue
            cls = classes.get(p)
            state, where = rt.lookup(cls, sel) if cls else ("no check", None)
            calls.append({"protocol": p, "sel": sel, "class": where or cls, "state": state})
        per = {}
        for md in modes:
            if not claims(f, md["families"]):
                per[md["name"] + "/" + str(md["profile"])] = {"verdict": "-"}
                continue
            q = rt.answer("MTLSimDevice", f["query"], md["families"], profile=md["profile"]) if f["query"] else "none"
            mq = rt.answer("MTLSimDevice", f["metal"], md["families"], profile=md["profile"]) if f["metal"] else "none"
            why = []
            if q in QUERY_GAPS:
                why.append(f"-{f['query']} {q}")
            elif q is False:
                per[md["name"] + "/" + str(md["profile"])] = {"verdict": "refused", "query": q, "metal": mq,
                                                              "no": f["no"].get(md["name"])}
                if md["name"] not in f["no"]:
                    problems.append(f"feature {f['name']}: -{f['query']} answers NO on {md['name']}, which claims it, "
                                    "and apicov-features.txt has no 'no' line for it saying why")
                continue
            if f["metal"] and mq in QUERY_GAPS + (False,) and (q == "none" or q is True):
                why.append(f"Metal's -{f['metal']} answers {'NO' if mq is False else mq}"
                           + (" though -" + f["query"] + " answers YES" if q is True else "")
                           + (f" (Metal's validation asks it in {', '.join(asked_in)})" if asked_in else ""))
            why += [f"-[{c['class']} {c['sel']}] {c['state']}" for c in calls if c["state"] in GAP_STATES + ("no object",)]
            verdict = "gap" if why else ("live" if None in (q, mq) else "ok")
            per[md["name"] + "/" + str(md["profile"])] = {"verdict": verdict, "query": q, "metal": mq, "why": why}
            if md["name"] in f["no"] and verdict == "ok":
                problems.append(f"feature {f['name']}: a 'no' line names {md['name']}, where its queries answer YES")
        for m in f["no"]:
            md = next(md for md in modes if md["name"] == m)
            if not claims(f, md["families"]):
                problems.append(f"feature {f['name']}: a 'no' line names {m}, which does not claim it")
        out.append({**f, "calls": calls, "modes": per, "validated_in": asked_in})
    return out, problems


def check(inp):
    protos = sdk_protocols(inp["clang"], inp["sdk"], inp["ios"])
    sim = simshim_model(inp["clang"], inp["sdk"])
    sim["refuses"], table_problems = simshim_tables()
    rt = Runtime(inp, sim)
    rows, problems = [], table_problems
    for proto, cls, made in CHECKS:
        if proto not in protos:
            problems.append(f"{proto}: the SDK declares no such protocol")
            continue
        if cls not in rt.classes:
            problems.append(f"{proto}: no class {cls} in the runtime or libsimshim")
            continue
        if not rt.conforms(cls, proto, protos):
            problems.append(f"{proto}: {cls} does not conform to it")
        if made and made[0] == "simshim":
            if not simshim_func_mentions(made[1], cls):
                problems.append(f"{proto}: libsimshim's {made[1]} does not make {cls}")
        elif made:
            image, sym = made
            m = machobjc.MachO(rt.paths[image])
            imps = (rt.imps.get(image) if image != "Metal" else None) or {
                n: a for n, a in m.syms.items() if not n.startswith(("_objc_msgSend$", "_OBJC_"))}
            refs = machobjc.class_refs(m, [cls], imps)
            if sym not in refs.get(cls, set()):
                problems.append(f"{proto}: {image}'s {sym} does not refer to {cls}")
        for sel, via, d in required(protos, proto):
            state, where = rt.lookup(cls, sel)
            row = {"protocol": proto, "class": cls, "sel": sel, "via": via, "optional": d["optional"],
                   "prop": d["prop"], "deprecated": d["deprecated"], "state": state, "where": where}
            if where and (where, sel) in rt.why:
                row["message"] = rt.why[(where, sel)]
            rows.append(row)
    none = []
    for proto, ev in NO_CLASS:
        ok = False
        if ev[0] == "nil":
            image, sym = ev[1], ev[2]
            a = rt.imps.get(image, {}).get(sym)
            ok = a is not None and _returns_nil(rt.paths[image], a)
        elif ev[0] in ("raises", "aborts"):
            ok = rt.lookup(ev[1], ev[2])[0] == ev[0]
        elif ev[0] == "simshim":
            ok = simshim_func_refuses(ev[1])
        if not ok:
            problems.append(f"{proto}: no longer shown to have no object ({' '.join(ev)})")
        none.append({"protocol": proto, "evidence": list(ev), "required": len([r for r in required(protos, proto) if not r[2]["optional"]])})
    chains = {proto: rt.chain(cls) for proto, cls, _ in CHECKS if cls in rt.classes}
    hidden = simshim_hidden()
    for r in rows:
        r["hidden"] = r["state"] in RESPOND_STATES and (r["where"], r["sel"]) in hidden
    problems += respond_problems(rt, rows, hidden)
    modes, feats = load_features()
    features, fprob = feature_rows(rt, protos, feats, modes, {p: c for p, c, _ in CHECKS})
    return {"rows": rows, "none": none, "problems": problems + fprob, "sites": simshim_sites(), "chains": chains,
            "features": features, "modes": modes}


RESPOND_STATES = ("raises", "aborts")


def respond_problems(rt, rows, hidden):
    """simshim_respond.h against the runtime: each entry is its class's own method and raises or aborts there as the
    entry says (else the hide would cover an implementation, or nothing), and every method of a checked protocol that
    raises or aborts, required or optional, is in the table (else respondsToSelector: answers YES for it)"""
    out = []
    for (cls, sel), h in hidden.items():
        c = rt.classes.get(cls)
        if not c or c["image"] == "simshim":
            out.append(f"simshim_respond.h: no class {cls} in the runtime")
        elif sel not in c["methods"]:
            out.append(f"simshim_respond.h: -[{cls} {sel}] is not the class's own method in the runtime")
        elif c["methods"][sel] != h["kind"]:
            out.append(f"simshim_respond.h: -[{cls} {sel}] {c['methods'][sel]} in the runtime, not {h['kind']}: "
                       f"{'drop it' if c['methods'][sel] not in RESPOND_STATES else 'fix its kind'}")
    seen = set()
    for r in rows:
        if r["state"] in RESPOND_STATES and not r["hidden"] and (r["where"], r["sel"]) not in seen:
            seen.add((r["where"], r["sel"]))
            out.append(f"-[{r['where']} {r['sel']}] {r['state']} ({r['protocol']}{', optional' if r['optional'] else ''}): "
                       "respondsToSelector: answers YES for it; add it to simshim_respond.h")
    return out


def gap_keys(result):
    """{(protocol or feature:<name>, sel): what it is}: every required method that is missing, raises, aborts or
    refuses, and every feature whose Metal query answers NO where it is claimed with no public query"""
    found = {(r["protocol"], r["sel"]): r["state"] for r in result["rows"] if r["state"] in GAP_STATES and not r["optional"]}
    for f in result["features"]:
        for m, v in f["modes"].items():
            if v["verdict"] == "gap" and f["metal"] and any(w.startswith(f"Metal's -{f['metal']}") for w in v["why"]):
                found[(f"feature:{f['name']}", f["metal"])] = "Metal answers NO"
            if v["verdict"] == "gap" and f["query"] and any(w.startswith(f"-{f['query']} ") for w in v["why"]):
                found[(f"feature:{f['name']}", f["query"])] = v["query"]
    return found


def judge(result, gaps):
    """(unlisted gaps, stale lines): a gap apicov-gaps.txt does not list; a line that is no longer a gap"""
    found = gap_keys(result)
    return sorted(k for k in found if k not in gaps), sorted(k for k in gaps if k not in found)


# ---------------------------------------------------------------------------------------------------------------------
# The live half: libsimshim's X86SIM_METAL_COVERAGE (host/simshim/compat/simshim_coverage.m)

def selector_lines(protos):
    """the list X86SIM_METAL_COVERAGE reads: "<protocol> <selector> required|optional" for each protocol checked here,
    with what it inherits (NSObject's left out)"""
    out = [f"# apicov selectors (tests/metal/coverage/apicov.py --selectors) for X86SIM_METAL_COVERAGE: iOS SDK "
           f"protocols, generated at run time (never committed)"]
    for proto in dict.fromkeys(p for p, _, _ in CHECKS):
        for sel, _, d in required(protos, proto):
            out.append(f"{proto} {sel} {'optional' if d['optional'] else 'required'}")
    return out


def load_live(text):
    """a dump of X86SIM_METAL_COVERAGE: [{"head", "classes": {protocol: class}, "none": {protocol: why},
    "missing": {(protocol, sel): class}, "optional": {(protocol, sel): class}}], one per probe (a process probes after
    its first command queue and after its first present; a dump may hold several processes)"""
    probes = []
    for n, ln in enumerate(text.splitlines(), 1):
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith("# x86Sim apicov live:"):
            probes.append({"head": ln[2:], "classes": {}, "none": {}, "missing": {}, "optional": {}})
            continue
        if not probes:
            raise ValueError(f"line {n}: no '# x86Sim apicov live:' line before it")
        cur = probes[-1]
        if ln.startswith("#"):
            w = ln[1:].split(None, 2)
            if len(w) == 3 and w[0] == "class":
                cur["classes"][w[1]] = w[2]
            elif len(w) >= 2 and w[0] == "none":
                cur["none"][w[1]] = w[2] if len(w) > 2 else ""
            continue
        w = ln.split()
        if len(w) != 4 or w[2] not in ("missing", "optional"):
            raise ValueError(f"line {n}: want '<protocol> <selector> missing|optional <class>'")
        cur[w[2]][(w[0], w[1])] = w[3]
    return probes


def shown_state(row):
    """a row's state as the output shows it: "hidden" for a raises or aborts libsimshim hides from respondsToSelector:"""
    return "hidden" if row.get("hidden") else row["state"]


def diff_live(result, probe):
    """what one live probe shows that the static check does not: {"classes": [(protocol, static class, live class)],
    "live_only": [(protocol, sel, static state)]: required methods the live object does not answer though the static
    check found them, "static_only": [(protocol, sel, static state)]: ones it answers though the static check found
    them missing or hidden (the dump runs in a user app, where libsimshim hides its table's stubs)}"""
    static = {p: c for p, c, _ in CHECKS}
    rows = {}
    for r in result["rows"]:
        if not r["optional"]:
            rows.setdefault(r["protocol"], {})[r["sel"]] = shown_state(r)
    out = {"classes": [], "live_only": [], "static_only": []}
    for proto, cls in sorted(probe["classes"].items()):
        if proto not in rows:
            continue
        if static.get(proto) != cls:
            out["classes"].append((proto, static.get(proto), cls))
        live = {s for (p, s) in probe["missing"] if p == proto}
        for sel, state in sorted(rows[proto].items()):
            if sel in live and state not in ("missing", "hidden"):
                out["live_only"].append((proto, sel, state))
            elif sel not in live and state in ("missing", "hidden"):
                out["static_only"].append((proto, sel, state))
    return out


def _features_of(result):
    """{(protocol, sel): [(feature, families, claimed modes)]}"""
    out = {}
    for f in result["features"]:
        claimed = [m for m, v in f["modes"].items() if v["verdict"] not in ("-", "refused")]
        for c in f["calls"]:
            out.setdefault((c["protocol"], c["sel"]), []).append((f["name"], " ".join(f["families"]), claimed))
    return out


def main(argv):
    as_json, show_opt, quiet = "--json" in argv, "--optional" in argv, "--quiet" in argv
    table = "--table" in argv
    if "--selectors" in argv:  # the list for X86SIM_METAL_COVERAGE: the SDK alone
        inp, why = find_inputs(sdk_only=True)
        if not inp:
            print(f"apicov: {why}", file=sys.stderr)
            return 2
        lines = selector_lines(sdk_protocols(inp["clang"], inp["sdk"], inp["ios"]))
        i = argv.index("--selectors")
        dest = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else None
        if dest:
            with open(dest, "w") as f:
                f.write("\n".join(lines) + "\n")
            print(f"apicov: {len(lines) - 1} selectors in {dest}", file=sys.stderr)
        else:
            print("\n".join(lines))
        return 0
    dumps = [argv[i + 1] for i, a in enumerate(argv) if a == "--live" and i + 1 < len(argv)]
    inp, why = find_inputs()
    if not inp:
        print(f"apicov: {why}", file=sys.stderr)
        return 2
    res = check(inp)
    if dumps:  # compare live dumps with the static check
        bad = 0
        for path in dumps:
            with open(path, errors="replace") as f:
                probes = load_live(f.read())
            for pr in probes:
                d = diff_live(res, pr)
                print(f"{path}: {pr['head']}: {len(pr['classes'])} objects, {len(pr['missing'])} required methods missing, "
                      f"{len(pr['none'])} objects not made")
                for p, why in sorted(pr["none"].items()):
                    print(f"   not made  {p}: {why}")
                for p, sc, lc in d["classes"]:
                    print(f"   class     {p}: live {lc}, static {sc}")
                for p, sel, st in d["live_only"]:
                    print(f"   live-only {p} {sel}: the live object does not answer it (static: {st})")
                for p, sel, st in d["static_only"]:
                    print(f"   static-only {p} {sel}: the live object answers it (static: {st})")
                bad |= bool(d["classes"] or d["live_only"] or d["static_only"])
        return int(bad)
    gaps = load_gaps()
    unlisted, stale = judge(res, gaps)
    bad = 1 if unlisted or stale or res["problems"] else 0
    if as_json:
        json.dump({**res, "modes": [{**m, "families": sorted(m["families"])} for m in res["modes"]],
                   "unlisted": unlisted, "stale": stale, "gaps": {f"{p} {s}": v for (p, s), v in gaps.items()}},
                  sys.stdout, indent=1)
        print()
        return bad
    feats = _features_of(res)
    if table:  # one line per gap: method, class, state, tag, features (families: claimed modes), reason
        for (p, s), what in sorted(gap_keys(res).items()):
            tag, reason = gaps.get((p, s), ("-", ""))
            r = next((r for r in res["rows"] if r["protocol"] == p and r["sel"] == s), None)
            cls = r["where"] or r["class"] if r else "MTLSimDevice"
            if r and r.get("hidden"):
                what = f"hidden ({what})"
            fs = "; ".join(f"{n} ({fam}: {', '.join(c) or 'none'})" for n, fam, c in feats.get((p, s), []))
            if p.startswith("feature:"):
                f = next(f for f in res["features"] if f["name"] == p[8:])
                fs = f"{f['name']} ({' '.join(f['families'])}: " + ", ".join(
                    m for m, v in f["modes"].items() if v["verdict"] == "gap") + ")"
            print(f"{p}\t{s}\t{cls}\t{what}\t{tag}\t{fs}\t{reason}")
        return bad
    by = {}
    for r in res["rows"]:
        by.setdefault((r["protocol"], r["class"]), []).append(r)
    total, kinds = 0, {"missing": 0, "hidden": 0, "raises": 0, "aborts": 0, "refuses": 0}
    for (proto, cls), rows in by.items():
        gap = [r for r in rows if r["state"] in GAP_STATES and not r["optional"]]
        opt = [r for r in rows if r["state"] in GAP_STATES and r["optional"]]
        grd = [r for r in rows if r["state"] in ("guarded", "aborts-if")]
        total += len(gap)
        for r in gap:
            kinds[shown_state(r)] += 1
        if quiet and not gap:
            continue
        print(f"{proto} -> {' : '.join(res['chains'][proto])}: {len(rows)} methods, "
              f"{len(gap)} required gaps ({len([r for r in gap if r['hidden']])} hidden), {len(opt)} optional gaps, "
              f"{len(grd)} raise or abort on some path")
        for r in gap + (opt if show_opt else []) + grd:
            tag = gaps.get((proto, r["sel"]), ("-", ""))[0] if r in gap else ("optional" if r in opt else "-")
            via = f' ({r["via"]})' if r["via"] != proto else ""
            dep = f' deprecated {r["deprecated"]}' if r["deprecated"] else ""
            msg = f' "{r["message"]}"' if r.get("message") else ""
            fs = "".join(f" [{n}: {fam}]" for n, fam, _ in feats.get((proto, r["sel"]), []))
            hid = f' ({r["state"]} on {r["where"]})' if r.get("hidden") else ""
            print(f'   {shown_state(r):9} {tag:8} {r["sel"]}{via}{hid}{dep}{msg}{fs}')
    print(f"\nno object on this runtime: {', '.join(n['protocol'] for n in res['none'])}")
    print("\nfeatures by mode (" + ", ".join(f"{m['name']}/{m['profile']}: {','.join(m['chips'])}" for m in res["modes"]) + ")")
    for f in res["features"]:
        if quiet and not any(v["verdict"] == "gap" for v in f["modes"].values()):
            continue
        cols = "  ".join(f"{m}={v['verdict']}" for m, v in f["modes"].items())
        print(f"  {f['name']:28} {' '.join(f['families']):20} {cols}")
        whys = sorted({w for v in f["modes"].values() for w in v.get("why", [])})
        for w in whys:
            print(f"      {w}")
    for p in res["problems"]:
        print(f"problem: {p}")
    for p, s in unlisted:
        print(f"unlisted gap: {p} {s}")
    for p, s in stale:
        print(f"stale line (no longer a gap): {p} {s}")
    print(f"{total} required gaps, {len(unlisted)} unlisted, {len(stale)} stale, {len(res['problems'])} problems")
    print(f"   called without asking, every one dies; asked first (respondsToSelector:), {kinds['missing']} missing and "
          f"{kinds['hidden']} hidden answer NO in a user app, {kinds['raises'] + kinds['aborts']} raise or abort and "
          f"answer YES, {kinds['refuses']} refuse by name")
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

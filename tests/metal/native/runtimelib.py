"""Link the functions a kernel's AIR leaves to the runtime (Metal Shader ML tensor_ops).

Everything below is the measured behaviour of Apple's toolchain on our build host (metal,
air-lld and applegpu-nt as x86sim runs them) and of the iOS 27.3 simulator runtime, not a
description of Apple's formats.

A kernel that calls a Metal Performance Primitives tensor operation (mpp::tensor_ops, such as
matmul2d) compiles to AIR that declares each implementation function it calls with section
"air.externally_defined" and gives it no body. The runtime ships the bodies as AIR bitcode in BSD
ar archives in its frameworks (`*.framework/Resources/*.rtlib`). applegpu-nt links none of them:
it compiles such a kernel to an object with an undefined call per function and no dynamic library
that could define it, which dylib.imports refuses. A dylib built from those bodies does not
compile on its own (their tile sizes must be compile-time constants of the caller), and linking
them into the kernel's module is not enough either (the backend checks those constants before it
cleans up after its own late folding). link() therefore does at pipeline build what the device's
compiler has to do:

1. The kernel's own AIR module (disassembled by the toolchain) names its externally defined
   functions: calls() (the compiled object's undefined calls) must name the same ones. When
   those functions also size the kernel's thread storage (cooperative tensors), applegpu-nt
   refuses the kernel instead of leaving the calls undefined: declared() then reads the names
   from the AIR alone.
2. resolve() finds each name in the symbol index of one of the runtime's archives. Only that
   index is read, in place: no archive or member is copied.
3. Apple's linker (air-lld, run by `metal` with the archives as inputs) resolves them into the
   kernel's module, transitively, from the archives in place. It leaves a declaration that keeps
   the section undefined, so the section is dropped first. It refuses a module whose AIR version
   is older than the archive's ("used in deployment target ..."), so the module takes the AIR
   version its triple names for the runtime's target (air64_vMN is AIR M.N, as every module we
   measured pairs them); a newer one is refused.
4. The implementations call helpers that are `noinline` until the backend's late inliner
   (attribute "air-late-always-inline") and that size simdgroup-matrix arrays through
   `air.require_constant`, which must be a literal at the backend's instruction selection. The
   backend folds `air.supports_family` and `air.get_simdgroup_size` late and does not clean up
   after them, so: inline those helpers, fold `air.get_simdgroup_size` to the SIMD width (32
   lanes on every AGX), run the frontend's -O2, replace each `air.require_constant` of a literal
   by the literal and run -O2 again. `air.supports_family` stays for the backend to fold for its
   chip. A `require_constant` of anything else is refused.
5. Tensors a kernel builds itself (tensor_inline) take private descriptors whose size the
   backend sets late. Inlining the runtime function before then makes the frontend wrap it in
   `llvm.stacksave`/`llvm.stackrestore`, which the backend cannot select. That pair only
   releases stack early, so it is dropped (drop_stack_saves): the values stay the same.

The result is an ordinary kernel: no calls and no call context. Its constant program may branch
(the compiler then names it agc.main.constant_program.cfg; compute.CONSTANT_PROGRAMS).
"""
import os
import plistlib
import re
from pathlib import Path
from struct import unpack_from

# What the AIR of such a kernel carries (measured): the section of an externally defined function
# and the attribute of a helper the backend inlines late.
SECTION = ' section "air.externally_defined"'
LATE_INLINE = '"air-late-always-inline"'
# Lanes in an AGX SIMD group: what air.get_simdgroup_size answers on every chip we drive.
SIMD_WIDTH = 32
# Where x86sim keeps its runtimes, and the archives a runtime's frameworks carry.
RUNTIMES = Path.home() / ".local/share/x86sim/runtimes"
ARCHIVES = ("System/Library/Frameworks/*.framework/Resources/*.rtlib",
            "System/Library/PrivateFrameworks/*.framework/Resources/*.rtlib")
VERSION_PLIST = "System/Library/CoreServices/SystemVersion.plist"
MAX_INDEX = 64 << 20
MAX_FUNCTIONS = 64

_NAME = r'(?:"([^"]+)"|([-A-Za-z$._][-A-Za-z$._0-9]*))'
_DECLARE = re.compile(r"^declare\b[^@\n]*@" + _NAME + r"\(", re.M)
_TRIPLE = re.compile(r'^target triple = "air64_v(\d)(\d+)-[^"]*"$', re.M)
_VERSION = re.compile(r"^!air\.version = !\{(![0-9]+)(?:, \1)*\}$", re.M)
_CALL = r"(?:(?:tail|musttail|notail) )?call "
_SIMD_SIZE = re.compile(_CALL + r"(i16|i32) @air\.get_simdgroup_size\.\1\(\)(?: #\d+)?")
_FUNCTION = re.compile(r"^define [^\n]*\{$.*?^\}$", re.M | re.S)
_SAVE = re.compile(r"^  (%[-\w.$]+) = " + _CALL + r"i8\* @llvm\.stacksave\(\)(?: #\d+)?$", re.M)
_REQUIRE = re.compile(_CALL + r"(i\d+) @air\.require_constant\.\1\(\1 (-?\d+|true|false)\)(?: #\d+)?")


def _declared(ll):
    """[(name, line)] of the module's function declarations."""
    found = []
    for m in _DECLARE.finditer(ll):
        end = ll.find("\n", m.start())
        found.append((m[1] or m[2], ll[m.start():len(ll) if end < 0 else end]))
    return found


def externals(ll):
    """The externally defined functions an AIR module declares, sorted."""
    names = sorted({name for name, line in _declared(ll) if line.endswith(SECTION) or SECTION + " " in line})
    if len(names) > MAX_FUNCTIONS:
        raise ValueError(f"{len(names)} runtime functions in one kernel")
    return names


def unresolved(ll):
    """Functions a linked module still declares besides LLVM and AIR intrinsics."""
    return sorted({name for name, _ in _declared(ll) if not name.startswith(("llvm.", "air."))})


def expose(ll, names):
    """`ll` with the section dropped from the declarations of `names`, so the linker resolves them."""
    want, out, done = set(names), [], set()
    for line in ll.split("\n"):
        m = _DECLARE.match(line)
        if m and (m[1] or m[2]) in want and SECTION in line:
            line = line.replace(SECTION, "", 1)
            done.add(m[1] or m[2])
        out.append(line)
    if done != want:
        raise ValueError("runtime functions without their declarations")
    return "\n".join(out)


def retarget(ll):
    """`ll` with the AIR version its triple names (air64_vMN: M.N.0) when its own is older."""
    triple, versions = _TRIPLE.findall(ll), _VERSION.findall(ll)
    if len(triple) != 1 or len(versions) != 1:
        raise ValueError("AIR module without one triple and one version")
    want = tuple(int(x) for x in triple[0])
    node = re.compile(r"^" + re.escape(versions[0]) + r" = !\{i32 (\d+), i32 (\d+), i32 (\d+)\}$", re.M)
    found = node.findall(ll)
    if len(found) != 1:
        raise ValueError("unreadable AIR version")
    have = tuple(int(x) for x in found[0])
    if have[:2] > want:
        raise ValueError(f"kernel AIR {'.'.join(map(str, have))} is newer than the runtime's {want[0]}.{want[1]}")
    if have[:2] == want:
        return ll
    return node.sub(f"{versions[0]} = !{{i32 {want[0]}, i32 {want[1]}, i32 0}}", ll)


def inline_late(ll):
    """(`ll`, n): the n attribute groups of "air-late-always-inline" helpers made always-inline."""
    out, n = [], 0
    for line in ll.split("\n"):
        if line.startswith("attributes #") and LATE_INLINE in line:
            line, k = re.subn(r"(?<=[{ ])noinline(?=[ }])", "alwaysinline", line)
            n += k
        out.append(line)
    return "\n".join(out), n


def fold_simd_width(ll):
    """(`ll`, n): the n calls of air.get_simdgroup_size replaced by SIMD_WIDTH."""
    ll, n = _SIMD_SIZE.subn(lambda m: f"add {m[1]} {SIMD_WIDTH}, 0", ll)
    if re.search(_CALL + r"[^\n]*@air\.get_simdgroup_size\.", ll):
        raise ValueError("unsupported air.get_simdgroup_size call")
    return ll, n


def fold_constants(ll):
    """(`ll`, n): the n air.require_constant calls of a literal replaced by the literal. A call
    of anything else is refused: it only folds on the device's compiler, if at all."""
    ll, n = _REQUIRE.subn(lambda m: f"add {m[1]} {m[2]}, 0", ll)
    left = len(re.findall(_CALL + r"[^\n]*@air\.require_constant\.", ll))
    if left:
        raise ValueError(f"tensor_ops kernel needs {left} compile-time constants that only fold on the "
                         "device's compiler (air.require_constant of a non-literal)")
    return ll, n


def drop_stack_saves(ll):
    """(`ll`, n): the n llvm.stacksave calls dropped with the llvm.stackrestore calls of their
    results. A saved stack pointer with any other use is refused."""
    count = 0

    def function(m):
        nonlocal count
        body = m[0]
        for name in _SAVE.findall(body):
            use = re.escape(name) + r"(?![-\w.$])"
            body = re.sub(r"^  " + use + r" = [^\n]*\n", "", body, flags=re.M)
            body = re.sub(r"^  " + _CALL + r"void @llvm\.stackrestore\(i8\* " + use + r"\)(?: #\d+)?\n", "",
                          body, flags=re.M)
            if re.search(use, body):
                raise ValueError("saved stack pointer with uses besides its restores")
            count += 1
        return body

    ll = _FUNCTION.sub(function, ll)
    if re.search(_CALL + r"[^\n]*@llvm\.stack(save|restore)\(", ll):
        raise ValueError("unsupported stack save outside a function body")
    return ll, count


def archive_symbols(path):
    """The names a BSD ar archive's symbol index defines (`__.SYMDEF` or `__.SYMDEF_64`, sorted
    or not). Reads the index only."""
    with open(path, "rb") as f:
        head = f.read(68)
        if len(head) < 68 or head[:8] != b"!<arch>\n" or head[66:68] != b"`\n":
            raise ValueError(f"{path.name} is not an ar archive")
        name, size = head[8:24].decode("ascii", "replace").strip(), int(head[56:66])
        skip = 0
        if name.startswith("#1/"):
            skip = int(name[3:])
            name = f.read(skip).rstrip(b"\0").decode("ascii", "replace")
        if not name.startswith("__.SYMDEF") or not 0 < size - skip <= MAX_INDEX:
            raise ValueError(f"{path.name} has no symbol index")
        index = f.read(size - skip)
    wide = name.startswith("__.SYMDEF_64")
    word, entry = ("<Q", 8) if wide else ("<I", 4)
    if len(index) < entry:
        raise ValueError(f"truncated symbol index in {path.name}")
    count = unpack_from(word, index)[0]
    table = entry + count
    if count % (2 * entry) or table + entry > len(index):
        raise ValueError(f"invalid symbol index in {path.name}")
    strings_size = unpack_from(word, index, table)[0]
    strings = index[table + entry:table + entry + strings_size]
    if len(strings) != strings_size:
        raise ValueError(f"invalid symbol index in {path.name}")
    names = set()
    for k in range(count // (2 * entry)):
        at = unpack_from(word, index, entry + 2 * entry * k)[0]
        end = strings.find(b"\0", at)
        if at >= len(strings) or end < 0:
            raise ValueError(f"invalid symbol index in {path.name}")
        names.add(strings[at:end].decode("ascii", "replace"))
    return names


def runtime_root(explicit=None):
    """The simulator runtime's RuntimeRoot: `explicit`, $ISIM_RUNTIME_ROOT, or the one iOS runtime
    x86sim has."""
    explicit = explicit or os.environ.get("ISIM_RUNTIME_ROOT")
    if explicit:
        root = Path(explicit)
        if not (root / VERSION_PLIST).is_file():
            raise ValueError(f"{root} is not a runtime root")
        return root
    found = sorted(d / "RuntimeRoot" for d in RUNTIMES.glob("ios-*")
                   if (d / "RuntimeRoot" / VERSION_PLIST).is_file())
    if len(found) != 1:
        raise ValueError(f"{len(found)} iOS runtimes for the runtime libraries: set ISIM_RUNTIME_ROOT")
    return found[0]


def target(root):
    """The AIR target of the runtime's own libraries: the iOS simulator at its version."""
    with open(root / VERSION_PLIST, "rb") as f:
        info = plistlib.load(f)
    version = info.get("ProductVersion", "")
    if info.get("ProductName") != "iPhone OS" or not re.fullmatch(r"\d+\.\d+(\.\d+)?", version):
        raise ValueError("runtime is not an iOS runtime")
    return f"air64-apple-ios{version}-simulator"


def archives(root):
    return sorted({p for pattern in ARCHIVES for p in root.glob(pattern) if p.is_file()})


def resolve(names, root):
    """{name: archive} for every name, from the runtime's archive indexes."""
    where = {}
    for path in archives(root):
        for name in archive_symbols(path) & set(names):
            where.setdefault(name, path)
    missing = sorted(set(names) - set(where))
    if missing:
        raise ValueError(f"no runtime library defines {', '.join(missing)}")
    return where


def calls(data, chip, stage="compute"):
    """The undefined functions a compiled stage calls with no dynamic library to define them
    (the Mach-O names less their leading underscore), or []."""
    import dylib
    from extract import CHIPS, section
    inner = section(data, CHIPS[chip], 13, f"__{stage}".encode())[0]
    sections, symbols, loads, _ = dylib.macho(inner, CHIPS[chip], dylib.OBJECT)
    if loads:
        return []
    _, _, _, relocations = dylib._text(sections)
    called = {r[1] for r in relocations if (r[5], r[2], r[3], r[4]) == (dylib.RELOC_BRANCH, 1, 0, 1)}
    names = []
    for i, (name, kind, _, _) in enumerate(symbols):
        if (i in called and not kind & dylib.N_STAB and kind & dylib.N_TYPE == dylib.N_UNDF
                and kind & dylib.N_EXT):
            if not name.startswith(b"_"):
                raise ValueError("unexpected undefined call symbol")
            names.append(name[1:].decode("ascii", "replace"))
    return sorted(names)


def _disassemble(directory, triple, tool, source, out):
    tool(directory, "metal", "-target", triple, "-x", "ir", "-S", "-emit-llvm", "-Xclang", "-disable-llvm-passes",
         source, "-o", out)
    return (directory / out).read_text()


def declared(directory, module, tool, root=None):
    """The externally defined functions `module` (a kernel's own AIR module) declares (externals)."""
    triple = target(runtime_root(root))
    (directory / "rt-declared.air").write_bytes(module)
    try:
        return externals(_disassemble(directory, triple, tool, "rt-declared.air", "rt-declared.ll"))
    finally:
        for leftover in ("rt-declared.air", "rt-declared.ll"):
            (directory / leftover).unlink(missing_ok=True)


def link(directory, module, function, tool, function_air, root=None):
    """Write `directory`/pipeline.metallib: `module` (the kernel's own AIR module, from the
    request's library) with every externally defined function it calls linked from the runtime's
    archives and specialized as the module docstring says. `tool(directory, *args)` runs one
    x86sim tool; `function_air(library, stage, name)` takes one function's module from a library.
    Returns a summary for the report."""
    root = runtime_root(root)
    triple = target(root)
    ir = ("-target", triple, "-x", "ir")
    keep = ("-Xclang", "-disable-llvm-passes")
    (directory / "rt-kernel.air").write_bytes(module)
    ll = _disassemble(directory, triple, tool, "rt-kernel.air", "rt-kernel.ll")
    names = externals(ll)
    if not names:
        raise ValueError("kernel calls undefined functions its AIR does not leave to the runtime")
    where = resolve(names, root)
    (directory / "rt-exposed.ll").write_text(retarget(expose(ll, names)))
    tool(directory, "metal", *ir, "-c", *keep, "rt-exposed.ll", "-o", "rt-exposed.air")
    libraries = sorted({str(p) for p in where.values()})
    tool(directory, "metal", "-target", triple, "rt-exposed.air", *libraries, "-o", "rt-linked.metallib")
    linked = function_air((directory / "rt-linked.metallib").read_bytes(), "compute", function)
    (directory / "rt-linked.air").write_bytes(linked)
    ll = _disassemble(directory, triple, tool, "rt-linked.air", "rt-linked.ll")
    left = unresolved(ll)
    if left:
        raise ValueError(f"runtime link left {', '.join(left)} undefined")
    ll, inlined = inline_late(ll)
    ll, widths = fold_simd_width(ll)
    (directory / "rt-inline.ll").write_text(ll)
    tool(directory, "metal", *ir, "-S", "-emit-llvm", "-O2", "rt-inline.ll", "-o", "rt-opt.ll")
    ll, folded = fold_constants((directory / "rt-opt.ll").read_text())
    ll, saves = drop_stack_saves(ll)
    (directory / "rt-folded.ll").write_text(ll)
    tool(directory, "metal", *ir, "-c", "-O2", "rt-folded.ll", "-o", "rt-final.air")
    tool(directory, "metallib", "rt-final.air", "-o", "pipeline.metallib")
    for leftover in ("rt-kernel.air", "rt-kernel.ll", "rt-exposed.ll", "rt-exposed.air", "rt-linked.metallib",
                     "rt-linked.air", "rt-linked.ll", "rt-inline.ll", "rt-opt.ll", "rt-folded.ll", "rt-final.air"):
        (directory / leftover).unlink(missing_ok=True)
    return dict(functions=names, target=triple,
                libraries=sorted(str(Path(p).relative_to(root)) for p in libraries),
                late_inlined=inlined, simd_width_folded=widths, constants_folded=folded,
                stack_saves_dropped=saves)

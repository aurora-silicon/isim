"""Link the functions a native kernel imports from Metal dynamic libraries.

A kernel that calls a function of an MTLDynamicLibrary (a pipeline's
preloadedLibraries, or a library linked with `metal -L -l`) compiles to an
object with an undefined symbol per imported function and one
AGX3_RELOC_BRANCH relocation per call: a 10-byte BL whose offset is still
unresolved (it targets byte 0). applegpu-nt compiles the dynamic library on
its own (no pipeline script) to an MH_DYLIB whose `__TEXT,__text` section is
an object holding every exported function and, per function, a
`<symbol>@md` metadata table.

link() appends each library's code after the kernel's text, aligned to 64
bytes, and points every call at its function (relocate.retarget). Borealis
then runs the library code as more functions after main, as it runs Apple's
outlined helpers. The launch takes the larger register count.

Apple's calling kernels also set up a call context in the shader call stack
(SCS) for functions that need one: compute.inspect() documents the driver
interface and how a recipe turns it off, and prologue() checks that the kernel
touches the SCS only in the prologue that turning it off skips. Only functions that need no context
are linked: each function a kernel can reach must

- carry metadata naming nothing but its register count and whether it has a
  loop (no uniforms, no scratch, no IPR state),
- have no relocation (constant data, samplers, other libraries),
- use neither the SCS (ldscs/stscs) nor an indirect call (cndcall), and
- branch only inside itself, or call another function of its library.

Everything else is refused, never guessed.
"""
import re
from pathlib import Path
from struct import unpack_from

from bindings import Table
from extract import CHIPS

MAGIC, GPU = 0xFEEDFACF, 0x1000013
OBJECT, DYLIB = 1, 14
LC_SEGMENT_64, LC_SYMTAB, LC_LOAD_DYLIB, LC_ID_DYLIB = 0x19, 0x2, 0xC, 0xD
RELOC_BRANCH = 2
# A bindless stage's constexpr sampler: Apple's linker writes the sampler's
# heap index into the 32-bit immediate of the ldimm at the relocation (kind
# 12, absolute, 4 bytes) against `_agc.const_sampler_heap_index_<word>_<word2>`.
RELOC_SAMPLER_HEAP_INDEX = 12
SAMPLER_HEAP_INDEX = re.compile(rb"_agc\.const_sampler_heap_index_([0-9a-f]{16})_([0-9a-f]{16})")
N_TYPE, N_UNDF, N_SECT, N_EXT, N_STAB = 0x0E, 0x0, 0x0E, 0x01, 0xE0
ALIGN = 64
MAX_LIBRARIES = 8
MAX_LIBRARY = 16 << 20
FUNCTION_SECTIONS = {(b"__TEXT", b"__text"), (b"__TEXT", b"__const"),
                     (b"__GPU_METADATA", b"__helpers"), (b"__GPU_REMARKS_MD", b"__helpers"),
                     (b"__GPU_LD_MD", b"__helpers"), (b"__GPU_ARCH_LD_MD", b"__helpers"),
                     (b"__GPU_STATS_MD", b"__helpers")}
# A function with a loop sets field 33 of its metadata (and 15 of the second
# table) to 1, as a kernel with a loop sets field 33 of its own, which a launch
# does not use (compute.METADATA_FIELDS).
LOOPS, LOOPS_EXTRA = 33, 15
# icmp: the uniform half it reads and its condition (agx3 EQ).
ICMP_SOURCE, ICMP_CONDITION, ICMP_EQ = 3, 42, 4
# Instructions that read or write the call context, or call through a register.
CONTEXT = ("ldscs", "stscs", "cndcall")


def _range(data, offset, size):
    if offset < 0 or size < 0 or offset + size > len(data):
        raise ValueError("truncated Mach-O")
    return data[offset:offset + size]


def _cstring(data, offset):
    end = data.find(b"\0", offset)
    if offset >= len(data) or end < 0:
        raise ValueError("invalid Mach-O string")
    return data[offset:end]


def macho(data, subtype, filetype):
    """Sections (segment, name, address, bytes, relocations), symbols and dylib names."""
    magic, cpu, chip, kind, count, size, _, _ = unpack_from("<8I", data)
    if (magic, cpu, chip, kind) != (MAGIC, GPU, subtype, filetype):
        raise ValueError("wrong GPU or Mach-O type")
    commands = _range(data, 32, size)
    sections, symbols, loads, ident = [], [], [], None
    offset = 0
    for _ in range(count):
        op, length = unpack_from("<II", commands, offset)
        if length < 8 or length % 8 or offset + length > size:
            raise ValueError("invalid load command")
        cmd = commands[offset:offset + length]
        if op == LC_SEGMENT_64:
            for i in range(unpack_from("<I", cmd, 64)[0]):
                name, segment, address, n, pos, _, reloff, nreloc, _ = unpack_from(
                    "<16s16sQQIIIII", cmd, 72 + 80 * i)
                relocations = []
                for r in range(nreloc):
                    at, info = unpack_from("<iI", _range(data, reloff + 8 * r, 8))
                    relocations.append((at, info & 0xFFFFFF, info >> 24 & 1, info >> 25 & 3,
                                        info >> 27 & 1, info >> 28))
                sections.append((segment.rstrip(b"\0"), name.rstrip(b"\0"), address,
                                 _range(data, pos, n), relocations))
        elif op == LC_SYMTAB:
            if symbols:
                raise ValueError("multiple symbol tables")
            pos, n, strings, length_ = unpack_from("<4I", cmd, 8)
            names = _range(data, strings, length_)
            for i in range(n):
                index, kind_, sect, _, value = unpack_from("<IBBHQ", _range(data, pos + 16 * i, 16))
                symbols.append((_cstring(names, index), kind_, sect, value))
        elif op in (LC_LOAD_DYLIB, LC_ID_DYLIB):
            name = _cstring(cmd, unpack_from("<I", cmd, 8)[0])
            if op == LC_LOAD_DYLIB:
                loads.append(name)
            elif ident is not None:
                raise ValueError("multiple dylib identities")
            else:
                ident = name
        offset += length
    if offset != size:
        raise ValueError("invalid load commands")
    return sections, symbols, loads, ident


def _text(sections):
    found = [(i, s) for i, s in enumerate(sections) if s[:2] == (b"__TEXT", b"__text")]
    if len(found) != 1:
        raise ValueError("missing or duplicate __text")
    (index, (_, _, address, code, relocations)), = found
    return index + 1, address, code, relocations


def imports(data, chip, stage="compute", *, sole_library=None, libraries=()):
    """The calls a compiled stage makes into dynamic libraries: [(site, symbol)], or [].

    Each must be a PC-relative AGX3_RELOC_BRANCH to an undefined external
    symbol. The libraries it names are the object's LC_LOAD_DYLIBs.
    """
    from extract import section
    inner = section(data, CHIPS[chip], 13, f"__{stage}".encode())[0]
    sections, symbols, loads, _ = macho(inner, CHIPS[chip], OBJECT)
    if sole_library is not None and loads != [sole_library]:
        raise ValueError(f"{stage} does not load exactly the supplied dynamic library")
    index, _, code, relocations = _text(sections)
    undefined = {i for i, (_, kind, _, _) in enumerate(symbols)
                 if not kind & N_STAB and kind & N_TYPE == N_UNDF and kind & N_EXT}
    if not undefined and not relocations:
        return []
    if any(s[4] for i, s in enumerate(sections) if i + 1 != index):
        raise ValueError("unsupported relocation outside the shader text")
    heap = {i for i in undefined if SAMPLER_HEAP_INDEX.fullmatch(symbols[i][0])}
    relocations = [r for r in relocations if r[1] not in heap or r[5] != RELOC_SAMPLER_HEAP_INDEX]
    undefined -= heap
    if not undefined and not relocations:
        return []
    calls = []
    for at, symbol, pcrel, length, extern, kind in relocations:
        if (kind, pcrel, length, extern) != (RELOC_BRANCH, 1, 0, 1) or symbol not in undefined:
            raise ValueError(f"unsupported {stage} relocation type {kind}")
        if not 0 <= at <= len(code) - 10:
            raise ValueError("relocation outside the shader text")
        calls.append((at, symbols[symbol][0]))
    if len({at for at, _ in calls}) != len(calls) or {s for _, s in calls} != {
            symbols[i][0] for i in undefined}:
        raise ValueError("undefined symbols without calls")
    if not loads:
        raise ValueError("calls without a dynamic library")
    # A matching symbol in another supplied library cannot satisfy this stage.
    for lib in libraries:
        if lib["name"] not in loads and any(symbol in lib["functions"] for _, symbol in calls):
            raise ValueError(f"{stage} imports a function from a library it does not load")
    return sorted(calls)


def sampler_heap_sites(data, chip, stage):
    """A compiled stage's constexpr sampler heap indices: [(site, word)], or [].

    Each is an absolute 4-byte relocation (RELOC_SAMPLER_HEAP_INDEX) in the
    stage's text against an undefined `_agc.const_sampler_heap_index_` symbol
    naming the sampler's 64-bit word (and a second word, always zero here).
    The compiler leaves the immediate zero, which is heap index 0.
    """
    from extract import section
    inner = section(data, CHIPS[chip], 13, f"__{stage}".encode())[0]
    sections, symbols, _, _ = macho(inner, CHIPS[chip], OBJECT)
    _, _, code, relocations = _text(sections)
    sites = []
    for at, symbol, pcrel, length, extern, kind in relocations:
        name = symbols[symbol][0] if symbol < len(symbols) else b""
        match = SAMPLER_HEAP_INDEX.fullmatch(name)
        if kind != RELOC_SAMPLER_HEAP_INDEX or not match:
            continue
        if ((pcrel, length, extern) != (0, 2, 1) or symbols[symbol][1] & N_TYPE != N_UNDF
                or not 0 <= at <= len(code) - 8 or int(match[2], 16)):
            raise ValueError("unsupported sampler heap index relocation")
        sites.append((at, int(match[1], 16)))
    return sorted(sites)


def resolve_sampler_heap(image, sites, words, chip, mesa, start):
    """Write each constexpr sampler's heap index into its ldimm, as Apple's linker does.

    Borealis puts a stage's sampler words at heap indices 0..n-1 in `words`
    order (isim_heap_samplers), so a site's index is its word's position.
    `image` is the stage's __text (the relocation offsets' base) and `start`
    the end of its constant program. Each site must be an 8-byte ldimm whose
    immediate (field 14) is zero or already that index (the compiler writes a
    sampler's position in the stage's list, as Borealis lays them out); the
    image must decode the same after, but for those immediates. Anything else
    is refused.
    """
    targets = {}
    for at, word in sites:
        if word not in words:
            raise ValueError("sampler heap index for a sampler the stage does not list")
        if at < start or targets.setdefault(at, words.index(word)) != words.index(word):
            raise ValueError("invalid sampler heap index site")
    if not any(targets.values()):
        return image  # the compiler's zero is already every index
    if mesa is None:
        raise ValueError("sampler heap index past 0 needs the ISA tables (--mesa)")
    from relocate import instructions, isa
    decoder, buckets = isa(mesa, "agx3c" if chip == "g17s" else "agx3b")
    before = {start + pc: (form, name, size, fields)
              for pc, form, name, size, fields in instructions(image[start:], decoder, buckets)}
    body = bytearray(image)
    for at, index in targets.items():
        form, name, size, fields = before.get(at, (None, None, 0, None))
        # The compiler leaves the sampler's position in the stage's list, or zero.
        if name != "ldimm" or size != 8 or fields[14] not in (0, index):
            raise ValueError("unexpected sampler heap index instruction")
        fields = list(fields)
        fields[14] = index
        encoded = decoder.C.compose(form, fields)
        if not encoded or len(encoded) != size:
            raise ValueError("cannot encode a sampler heap index")
        body[at:at + size] = encoded
    after = {start + pc: (form, name, size, list(fields))
             for pc, form, name, size, fields in instructions(bytes(body[start:]), decoder, buckets)}
    want = {at: (form, name, size, [targets[at] if i == 14 and at in targets else f
                                    for i, f in enumerate(fields)])
            for at, (form, name, size, fields) in before.items()}
    if after != want:
        raise ValueError("sampler heap indices did not round-trip")
    return bytes(body)


def function_gprs(metadata):
    """The 32-bit register count of one function's `@md` table, or ValueError."""
    from compute import only, value
    root = Table(metadata)
    only(root, {0, 4}, "dylib function metadata")
    info, extra = root.table(0), root.table(4)
    only(info, {0, 29, LOOPS}, "dylib function info")
    only(extra, {0, 12, LOOPS_EXTRA}, "dylib function info")
    gprs = value(info, 0)
    if (info.vector(29) or extra.vector(12) or value(extra, 0) != gprs or not 0 < gprs <= 128
            or value(info, LOOPS) > 1 or value(extra, LOOPS_EXTRA) != value(info, LOOPS)):
        raise ValueError("unsupported dylib function metadata")
    return gprs


def library(data, chip):
    """A compiled dynamic library: install name, code, functions and their metadata."""
    outer, _, _, ident = macho(data, CHIPS[chip], DYLIB)
    if not ident:
        raise ValueError("dynamic library without an install name")
    sections, symbols, loads, _ = macho(_text(outer)[2], CHIPS[chip], OBJECT)
    if loads:
        raise ValueError("dynamic library depends on another library")
    for segment, name, _, blob, _ in sections:
        if blob and (segment, name) not in FUNCTION_SECTIONS:
            raise ValueError(f"unsupported dylib section {segment.decode()},{name.decode()}")
    index, address, code, relocations = _text(sections)
    if address:
        raise ValueError("dylib text not at 0")
    metadata = [i + 1 for i, s in enumerate(sections) if s[:2] == (b"__GPU_METADATA", b"__helpers")]
    if len(metadata) != 1:
        raise ValueError("missing dylib function metadata")
    _, _, md_address, md, _ = sections[metadata[0] - 1]
    functions, tables = {}, {}
    for name, kind, sect, value in symbols:
        if kind & N_STAB or kind & N_TYPE != N_SECT:
            continue
        if sect == index and name.endswith(b"@md"):
            raise ValueError("invalid dylib symbol")
        if sect == index:
            if name in functions or value >= len(code) or value % 2:
                raise ValueError("invalid dylib function symbol")
            functions[name] = value
        elif sect == metadata[0] and name.endswith(b"@md"):
            if not md_address <= value < md_address + len(md):
                raise ValueError("invalid dylib metadata symbol")
            tables[name[:-3]] = value - md_address
    if not functions or set(functions) != set(tables):
        raise ValueError("dylib functions and metadata disagree")
    starts = sorted(tables.values()) + [len(md)]
    gprs = {name: function_gprs(md[at:starts[starts.index(at) + 1]])
            for name, at in tables.items()}
    ends = sorted(functions.values()) + [len(code)]
    spans = {name: (at, ends[ends.index(at) + 1]) for name, at in functions.items()}
    if len(set(functions.values())) != len(functions):
        raise ValueError("aliased dylib functions")
    return dict(name=ident, code=code, functions=spans, gprs=gprs,
                relocations=[r[0] for r in relocations])


def bundle(data):
    """Split the request's dynamic library record: u32 length-prefixed metallibs."""
    libraries, pos = [], 0
    while pos < len(data):
        if pos + 4 > len(data):
            raise ValueError("truncated dynamic library record")
        n = unpack_from("<I", data, pos)[0]
        lib = data[pos + 4:pos + 4 + n]
        if (len(lib) != n or n < 88 or n > MAX_LIBRARY or lib[:4] != b"MTLB"
                or unpack_from("<Q", lib, 16)[0] != n):
            raise ValueError("invalid dynamic library")
        libraries.append(lib)
        pos += 4 + n
    if not libraries or len(libraries) > MAX_LIBRARIES:
        raise ValueError("invalid dynamic library count")
    return libraries


def reach(chip, lib, entries, mesa):
    """The functions `entries` can reach, checked; returns their names."""
    from relocate import branches, isa
    decoder, buckets = isa(Path(mesa), "agx3c" if chip == "g17s" else "agx3b")
    starts = {at: name for name, (at, _) in lib["functions"].items()}
    seen, todo = set(), list(entries)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        start, end = lib["functions"][name]
        if any(start <= at < end for at in lib["relocations"]):
            raise ValueError(f"dylib function {name.decode()} needs relocation")
        _, moves, names = branches(lib["code"][start:end], decoder, buckets, start)
        if any(n in CONTEXT for n in names):
            raise ValueError(f"dylib function {name.decode()} uses the call context")
        for _, _, kind, _, target in moves:
            if kind == "bl" and target in starts:
                todo.append(starts[target])
            elif kind == "bl" or not start <= target < end:
                raise ValueError(f"dylib function {name.decode()} branches outside itself")
    return sorted(seen)


class StackRequired(ValueError):
    """A direct call site needs a frame even with the context flag cleared."""


def check_inlined(data, chip, stage, mesa):
    """A stage relinked from AIR must be self-contained, including its constant program."""
    from extract import section
    from relocate import instructions, isa
    inner = section(data, CHIPS[chip], 13, f"__{stage}".encode())[0]
    sections, symbols, _, _ = macho(inner, CHIPS[chip], OBJECT)
    if any(s[4] for s in sections) or any(not kind & N_STAB and kind & N_TYPE == N_UNDF
                                          for _, kind, _, _ in symbols):
        raise ValueError(f"unresolved symbol or relocation in relinked {stage}")
    code = _text(sections)[2]
    decoder, walker = isa(mesa, "agx3c" if chip == "g17s" else "agx3b")
    for _, _, name, _, _ in instructions(code, decoder, walker):
        if name in CONTEXT or name == "bl":
            raise ValueError(f"relinked {stage} still uses {name}")


def prologue(chip, image, program, entry, flag, end, mesa):
    """Check that the kernel uses the call context only where a zero flag skips it.

    Main must start with Apple's `icmp` of the flag (uniform half `flag`) with
    0, and every SCS or indirect-call instruction of the kernel's own code
    (`image[program:end]`, before the linked libraries) must lie between the
    first branch after it, a forward `bn`, and that branch's target.
    """
    from relocate import BRANCHES, instructions, isa
    decoder, buckets = isa(Path(mesa), "agx3c" if chip == "g17s" else "agx3b")
    ops = [(program + pc, name, fields)
           for pc, _, name, _, fields in instructions(image[program:end], decoder, buckets)]
    check = [fields for pc, name, fields in ops if pc == entry and name == "icmp"]
    if not check or check[0][ICMP_SOURCE] != flag or check[0][ICMP_CONDITION] != ICMP_EQ:
        raise ValueError("main does not start by testing the call context flag")
    skip = next(((pc, name, fields) for pc, name, fields in ops if pc > entry and name in BRANCHES), None)
    if skip is None or skip[1] != "bn":
        raise ValueError("main does not skip its call context prologue")
    start, target = skip[0], skip[0] + (skip[2][0] ^ (1 << 47)) - (1 << 47)
    outside = [name for pc, name, _ in ops if name in CONTEXT and not start < pc < target]
    if outside:
        scs = sum(name != "cndcall" for name in outside)
        raise StackRequired(f"kernel uses the call context outside its prologue: {len(outside)} "
                         f"instructions, {scs} of them shader call stack accesses that a zero "
                         "flag does not skip (main's own call frame), and Borealis gives a "
                         "render stage no shader call stack")


def link(chip, text, program, calls, libraries, mesa):
    """(linked text, summary): `text` with every call resolved.

    `calls` is imports(); `libraries` are library() results. Each library a
    call names is appended once, in call order, 64-byte aligned.
    """
    if mesa is None:
        raise ValueError("dylib calls need the instruction tables")
    from relocate import isa, retarget
    decoder, buckets = isa(Path(mesa), "agx3c" if chip == "g17s" else "agx3b")
    exported = {}
    for i, lib in enumerate(libraries):
        for name in lib["functions"]:
            if name in exported:
                raise ValueError(f"{name.decode()} is exported by two libraries")
            exported[name] = i
    image, bases, gprs, used, sites = bytearray(text), {}, 0, {}, []
    for site, symbol in calls:
        if symbol not in exported:
            raise ValueError(f"no dynamic library exports {symbol.decode()}")
        i = exported[symbol]
        lib = libraries[i]
        if i not in bases:
            image += b"\x06\x00" * (-len(image) % ALIGN // 2)
            bases[i] = len(image)
            image += lib["code"]
        used.setdefault(i, set()).add(symbol)
        sites.append((site, 0, bases[i] + lib["functions"][symbol][0]))
    if len(image) % 2 or len(text) % 2:
        raise ValueError("invalid shader image")
    for i, names in used.items():
        for name in reach(chip, libraries[i], names, mesa):
            gprs = max(gprs, libraries[i]["gprs"][name])
    linked = retarget(bytes(image), sites, decoder, buckets, program)
    summary = dict(gprs=2 * gprs, libraries=[libraries[i]["name"].decode() for i in sorted(bases)],
                   symbols=sorted(s.decode() for _, s in calls), kernel_bytes=len(text),
                   linked_bytes=len(linked))
    return linked, summary

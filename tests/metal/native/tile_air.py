"""A tile function with threadgroup barriers as a compute kernel between two render passes (tile.md).

A tile function runs as the fragment program of a draw, and that launch has no threadgroup: a barrier
holds one SIMD group, not the tile. A compute dispatch has one. So a function that waits for its whole
tile, or has [[threadgroup(n)]] arguments, becomes up to three programs that share a private buffer,
the frame:

  save     a tile function without barriers: copies the imageblock members the function reads into it
  kernel   the function itself, one threadgroup per tile, its imageblock accesses made on the frame
  restore  a tile function without barriers, first in the resumed pass: writes back what the kernel wrote

Everything is rewritten as AIR text, whose imageblock accesses are calls by name; what is not known here
is refused by name. The frame holds, for the P pixels of the whole tiles that cover the pass: P values of
each member (largest type first), then P mark bytes for each implicit member the function writes. The
kernel clears the marks before the function runs, so a mark says this dispatch wrote the member there. In a pass with
several samples a pixel each sample has its own values and marks, those of a pixel next to each other. In a layered
pass every layer has a frame of its own, one behind the other, and so it is with the threadgroup memory of its tiles.
The two draws run in each layer, and the kernel's dispatch is as deep as the pass has layers.

The threads past the edge of a pass with partial tiles run too. Tile memory holds the pass's starting value for their
pixels from its start to its end, whatever is written there (tile.md, tile_edges_values), so no program copies them:
the kernel sets them, from the clear values in its parameter words, and the struct to zero. A function that reads what
it may have written in the same dispatch does not run in such a pass: what it gets there is not measured.
"""
from dataclasses import dataclass, field
import json
import re
from struct import pack

VERSION = 1
SAVE_NAME, RESTORE_NAME, BODY = "isim_tile_save", "isim_tile_restore", "__isim_tile_body"
# The words of the parameter buffer; two more (bytes, offset) for each threadgroup argument follow, and with EDGES the
# starting values of eight colours, four words each: what the pass clears it to as floats, or as integers for an
# integer format, and zero where it does not clear.
TILE_W, TILE_H, TILES_X, TILES_Y, PASS_W, PASS_H, GROUP_W, GROUP_H, MEMORY, LOAD, ARGUMENTS = range(11)
# Marker of the reply's part that carries the kernel and the restore program, its flags, "no slot".
MAGIC, READS, RESTORES, MATCHES, COUNTS_THREADS, EDGES, LAYERED, NO_SLOT = b"TILC", 1, 2, 4, 8, 16, 32, 255
MAX_BUFFERS = 31
SIZES = {"f16": 2, "i16": 2, "f32": 4, "i32": 4}
SCALARS = {"f16": "half", "i16": "i16", "f32": "float", "i32": "i32"}
FRONT = {"half": "f16", "short": "i16", "ushort": "i16", "float": "f32", "int": "i32", "uint": "i32"}
IMAGEBLOCK = '%"struct.metal::_imageblock_base"'
FRAME_T, WORDS_T = "i8 addrspace(1)*", "i32 addrspace(2)*"
# The kernel arguments a compute dispatch supplies as a tile dispatch does (positions are made here).
BUILTINS = {"air." + n for n in (
    "thread_position_in_threadgroup", "thread_index_in_threadgroup", "threadgroup_position_in_grid",
    "threadgroups_per_grid", "threads_per_threadgroup", "dispatch_threads_per_threadgroup",
    "simdgroup_index_in_threadgroup", "simdgroups_per_threadgroup", "dispatch_simdgroups_per_threadgroup",
    "thread_index_in_simdgroup", "threads_per_simdgroup", "dispatch_threads_per_simdgroup",
    "quadgroup_index_in_threadgroup", "quadgroups_per_threadgroup", "dispatch_quadgroups_per_threadgroup",
    "thread_index_in_quadgroup")}
RESOURCES = {"air.buffer", "air.indirect_buffer", "air.texture", "air.sampler"}
MADE = {"air.thread_position_in_grid", "air.threads_per_grid"}
LAYER = "air.render_target_array_index"


def refuse(what):
    raise ValueError(f"tile function that runs as a kernel between two passes: {what}")


def split(text):
    """The comma-separated parts of an AIR list, commas inside brackets and strings left alone."""
    out, depth, quoted, at = [], 0, False, 0
    for i, c in enumerate(text):
        if c == '"':
            quoted = not quoted
        elif not quoted:
            depth += (c in "([{<") - (c in ")]}>")
            if c == "," and not depth:
                out.append(text[at:i].strip())
                at = i + 1
    last = text[at:].strip()
    return out + [last] if last else out


@dataclass(frozen=True)
class Struct:
    """The explicit imageblock's data as one frame member: `size` bytes, those its private attachments hold
    (tiles.block_slots), which are what the save and restore programs see of it: colours behind the pass's."""
    size: int
    first: int                  # the first private attachment
    needs: int = 4              # the alignment of the struct itself
    rt = None
    air = "struct"
    align = 4                   # of the attachments' words

    @property
    def parts(self):
        """(colour index, its member, byte offset in the struct)"""
        from tiles import block_slots
        return [(Member(self.first + i, {4: "i32", 8: "v2i32", 16: "v4i32"}[n]), 16 * i)
                for i, n in enumerate(block_slots(self.size))]


@dataclass(frozen=True)
class Member:
    """One implicit imageblock member: its colour index and AIR type."""
    rt: int
    air: str

    @property
    def lanes(self):
        return int(self.air[1]) if self.air[0] == "v" else 1

    @property
    def type(self):
        scalar = SCALARS[self.air[-3:]]
        return scalar if self.lanes == 1 else f"<{self.lanes} x {scalar}>"

    @property
    def align(self):
        return SIZES[self.air[-3:]]

    @property
    def size(self):
        return SIZES[self.air[-3:]] * (4 if self.lanes == 3 else self.lanes)


@dataclass
class Tile:
    """What a tile function does, from its AIR text."""
    text: str
    name: str
    nodes: dict = field(default_factory=dict)
    members: list = field(default_factory=list)     # frame order
    reads: set = field(default_factory=set)         # of rt
    writes: set = field(default_factory=set)
    explicit: bool = False
    formats: dict = field(default_factory=dict)     # the attachment format of each rt read after it is written
    memory: list = field(default_factory=list)      # threadgroup argument slots
    counts_threads: bool = False                    # it has a threads_per_grid argument
    names: dict = field(default_factory=dict)       # the attachment format of each rt of the pass
    edges: bool = False                             # what a pixel past the pass's edge holds is known for all it reads
    samples: int = 1                                # of a pixel of the pass
    layered: bool = False                           # its programs run in every layer of the pass
    by_sample: bool = False                         # its accesses name samples: more than one, or a rate or mask of its own

    def offset(self, member):
        """Frame bytes per sample before a member's values."""
        return sum(m.size for m in self.members[:self.members.index(member)])

    @property
    def marked(self):
        return [m for m in self.members if m.rt is not None and m.rt in self.writes]

    def mark(self, member):
        return sum(m.size for m in self.members) + self.marked.index(member)

    @property
    def pixel_bytes(self):
        # Never empty: a function that reads nothing still has a save program, which writes a byte.
        return max(1, sum(m.size for m in self.members) + len(self.marked)) * self.samples


def needs_threadgroup(text):
    """Whether a tile function waits for its whole tile, or has threadgroup memory."""
    return bool(re.search(r"^\s[^;\n]*call [^\n]*@air\.wg\.barrier\(", text, re.M)
                or re.search(r'!"air\.buffer", !"air\.location_index", i32 \d+, i32 \d+, [^\n]*'
                             r'!"air\.address_space", i32 3\b', text))


# The rate of a load (Metal's imageblock_data_rate) and its sample: a pixel's, a colour's or a sample's. A load at the
# pixel's rate reads sample 0 and a store without a mask writes it (applegpu-nt 27.3 on all four chips, 4 samples).
PIXEL_RATE, COLOUR_RATE, SAMPLE_RATE = range(3)
LOAD_CALL = re.compile(r"call [^@\n]*@air\.load\.implicit_imageblock\.(\w+)\(i32 (\d+), (<2 x i16> [^\n]*?), "
                       r"i32 ([012]), (i16 [^\s,()]+)\)(?: #\d+)?")
STORE_CALL = re.compile(r"call void @air\.store\.implicit_imageblock\.(\w+)\((.*), i32 (\d+), (<2 x i16> [^\n]*?), "
                        r"i32 0, i16 0\)(?: #\d+)?")
MASK_CALL = re.compile(r"call void @air\.store\.implicit_imageblock\.mask\.(\w+)\((.*), i32 (\d+), (<2 x i16> [^\n]*?), "
                       r"(i16 [^\s,()]+)\)(?: #\d+)?")
DATA_CALL = re.compile(r"call i8 addrspace\(4\)\* @air\.imageblock_data\((<2 x i16> [^\n]*?), i32 0, i16 0\)(?: #\d+)?")
BARRIER_CALL = re.compile(r"(call void @air\.(?:wg|simdgroup)\.barrier\(i32 )(\d+)(, i32 \d+\))")


STRUCT_COPY = re.compile(r"@llvm\.mem(?:cpy|move|set)\.")
STRUCT_LOAD = re.compile(r"= load [^\n]*addrspace\(4\)\*|@llvm\.mem(?:cpy|move)\.p\w+\.p4")
STRUCT_STORE = re.compile(r"^\s*store [^\n]*addrspace\(4\)\*|@llvm\.mem\w+\.p4")


def struct_indexed(text):
    """Whether a tile function reaches a place in its explicit imageblock that it computes: Apple's native code
    then takes the tile offset from a register, which no driver can move to another layout."""
    return any("addrspace(4)*" in line and (re.search(r"= (phi|select) ", line) or "= getelementptr" in line and any(
        not re.fullmatch(r"(?:inrange )?i\d+ -?\d+", index) for index in split(line[line.index("addrspace(4)*"):])[1:]))
        for line in re.sub(r", ![^\n]*", "", text).splitlines())


def needs_split(text):
    """Whether a tile function cannot run as the fragment of a draw. One that names both an explicit and an
    implicit imageblock cannot either: Apple's compiler has it read the struct from device memory, through driver
    constants 105 to 107 (applegpu-nt 27.3 on g17s)."""
    kinds = set(re.findall(r'^!\d+ = [^\n]*!"air\.imageblock", !"(explicit|implicit)"', text, re.M))
    return needs_threadgroup(text) or len(kinds) == 2 or struct_indexed(text)


def reads_back(body, rt):
    """Whether a load of a colour, or with None of the struct, may follow a store of it. The attachment's format
    rounds and clamps what is stored in tile memory, so a store to the frame must do that too (stored())."""
    blocks, name = {"": []}, ""
    for line in body.splitlines():
        label = re.match(r"([\w.]+):", line)
        if label:
            name = label[1]
            blocks[name] = []
        blocks[name].append(line)
    of = lambda call, group, line: any(int(m[group]) == rt for m in call.finditer(line))
    if rt is None:
        loads, stores_ = STRUCT_LOAD.search, STRUCT_STORE.search
    else:
        loads, stores_ = (lambda line: of(LOAD_CALL, 2, line)), (lambda line: of(STORE_CALL, 3, line) or of(MASK_CALL, 3, line))
    ahead = []
    for lines in blocks.values():
        stores = [i for i, line in enumerate(lines) if stores_(line)]
        if stores:
            if any(map(loads, lines[stores[0]:])):
                return True
            ahead += re.findall(r"label %([\w.]+)", "\n".join(lines[stores[0]:]))
    seen = set()
    while ahead:
        name = ahead.pop()
        if name not in seen:
            seen.add(name)
            if any(map(loads, blocks[name])):
                return True
            ahead += re.findall(r"label %([\w.]+)", "\n".join(blocks[name]))
    return False


def nodes_of(text):
    return dict(re.findall(r"^!(\d+) = (?:distinct )?!\{(.*)\}$", text, re.M))


def function(text, name):
    """(start, end, parameters, attributes, body) of a function definition."""
    found = list(re.finditer(r"^define (?:[^@\n]*)void @" + re.escape(name) + r"\(([^\n]*)\)([^()\n]*)\{\n(.*?)^\}\n",
                             text, re.M | re.S))
    if len(found) != 1:
        refuse("its definition is not the one known")
    m = found[0]
    return m.start(), m.end(), split(m[1]), m[2].strip(), m[3]


PLAIN = re.compile(r"(R|RG|RGBA|BGRA)(8|16|32)(Unorm|Snorm|Uint|Sint|Float)(_sRGB)?")
# Attachment formats of packed words: channels, Metal's pack and unpack functions, the word they make.
PACKED = {"RGB10A2Unorm": (4, "unorm.rgb10a2", "i32"), "BGR10A2Unorm": (4, "unorm.rgb10a2", "i32")}
# Of these tile memory holds each channel as a half, neither rounded nor clamped (M5 Pro, B5G6R5Unorm, tile_kernel_read_back
# of 22 December), which the attachment cannot keep while the pass is split. RGB10A2Uint is in 16-bit lanes too
# (isr2_targets.py): a value above its 10 or 2 bits is cut (M5 Pro, tile_kernel_range_rgb10a2uint of 22 December).
UNPACKED = {"B5G6R5Unorm", "A1BGR5Unorm", "ABGR4Unorm", "BGR5A1Unorm", "RGB10A2Uint"}


def rounding(member, name):
    """How an attachment of format `name` changes what is stored to it: (channels, (pack function, channels
    a word, word type)), (channels, "half") or (channels, None) for not at all."""
    plain, scalar = PLAIN.fullmatch(name), member.air[-3:]
    if name in PACKED and scalar[0] == "f":
        n, function, word = PACKED[name]
        return n, (function, n, word)
    if plain and not (plain[4] and (plain[2], plain[3]) != ("8", "Unorm")):
        n, bits, kind = len(plain[1]), int(plain[2]), plain[3]
        # Metal's compiler drops a half's store to 32-bit channels.
        if kind == "Float" and (scalar == "f32" and bits >= 16 or (scalar, bits) == ("f16", 16)):
            return n, "half" if bits == 16 and scalar == "f32" else None
        if kind in ("Uint", "Sint") and scalar == f"i{bits}":
            return n, None
        if kind in ("Unorm", "Snorm") and scalar[0] == "f" and bits == 8:
            return n, (kind.lower() + "4x8" + (".srgb" if plain[4] else ""), 4, "i32")
        if kind in ("Unorm", "Snorm") and scalar[0] == "f" and bits == 16:
            return n, (kind.lower() + "2x16", 2, "i32")
    refuse(f"colour {member.rt} read after it is written, as {member.air} in format {name}")


def analyse(text, name, formats=None, colours=1, samples=1, layered=False):
    """`formats`: rt -> Metal name of the attachment's format. `colours`: how many the pass has. `samples`: of a pixel.
    `layered`: the driver draws in every layer of a pass."""
    tile = Tile(text, name, nodes_of(text), names=formats or {}, samples=samples, by_sample=samples > 1, layered=layered)
    start, end, params, _, body = function(text, name)
    others = text[:start] + text[end:].partition("\nattributes ")[0]
    if re.search(r"^!air\.function_constants = ", text, re.M):
        refuse("function constants")
    if re.search(r"^@[^\n]* addrspace\(3\) global ", others, re.M):
        refuse("threadgroup variables of its own")
    # Code of the other functions, not names that only say so (the module's, or a shader's own).
    for m in re.finditer(r"^define [^\n]*\{\n(.*?)^\}\n", others, re.M | re.S):
        if re.search(r"@air\.[\w.]*imageblock|addrspace\(4\)", m[0].replace(IMAGEBLOCK, "")):
            refuse("imageblock accesses in an outlined function")
    called = lambda code: [(line, re.search(r"@([\w.]+)\(|$", line)[1] or "") for line in code.splitlines()
                           if re.search(r"^\s[^;]*call [^\n]*@", line)]
    for line, callee in called(text):
        if ".atomic.fence" in callee:
            refuse("an atomic fence")
        if callee.endswith(".barrier") and not BARRIER_CALL.search(line):
            refuse("a barrier whose flags are not constant")
    types = {}
    for line, callee in called(body):
        if not callee.startswith("air.") or "imageblock" not in callee:
            if "addrspace(4)" in line and not STRUCT_COPY.search(line):
                refuse(f"imageblock memory passed to {callee}")
            continue
        load, mask = LOAD_CALL.search(line), MASK_CALL.search(line)
        store = STORE_CALL.search(line) or mask
        if load or store:
            if load and int(load[4]) == COLOUR_RATE:
                # Which samples share a colour is the hardware's own record of the draws before.
                refuse("a load by the colours of a pixel (imageblock_data_rate::color)")
            tile.by_sample |= bool(mask) or bool(load) and int(load[4]) != PIXEL_RATE
            kind, rt = (load or store)[1], int((load or store)[2 if load else 3])
            if not re.fullmatch(r"(v[234])?(f16|f32|i16|i32)", kind) or types.setdefault(rt, kind) != kind:
                refuse(f"colour {rt} accessed as {types.get(rt)} and {kind}")
            (tile.reads if load else tile.writes).add(rt)
        elif DATA_CALL.search(line):
            if samples > 1:
                refuse(f"an explicit imageblock with {samples} samples a pixel")
            tile.explicit = True
        elif "air.get_imageblock_num_colors" == callee or "air.get_color_coverage_mask" == callee:
            refuse("the colours of a pixel (get_num_colors, get_color_coverage_mask)")
        elif not re.search(r"@air\.get_imageblock_(width|height|samples)\(\)", line):
            refuse(f"imageblock access {callee}")
    if tile.explicit:
        from tiles import block_bytes, check_imageblock, check_room
        size, struct_align = check_imageblock(text, True)
        check_room(colours, size)
        block = Struct(block_bytes(size), colours, struct_align)
        # The struct is kept whole: saved always, written back where the function has any store to it.
        tile.reads.add(None)
        if re.search(r"\b(atomicrmw|cmpxchg)\b[^\n]*addrspace\(4\)", body):
            refuse("atomic access to imageblock memory")
        if any(map(STRUCT_STORE.search, body.splitlines())):
            tile.writes.add(None)
    for rt in sorted((tile.reads & tile.writes) - {None}):
        if reads_back(body, rt):
            tile.formats[rt] = (formats or {}).get(rt) or refuse(f"colour {rt} read after it is written, of unknown format")
            rounding(Member(rt, types[rt]), tile.formats[rt])
    # Whole tiles are 256 pixels or more, so each member's array starts aligned whatever comes before it.
    tile.members = sorted([Member(rt, kind) for rt, kind in types.items()] + ([block] if tile.explicit else []),
                          key=lambda m: (-m.size, -1 if m.rt is None else m.rt))
    try:
        for m in tile.members:
            if m.rt in tile.reads and m.rt is not None:
                starts_as(m, tile.names.get(m.rt, ""))
        # Without it a pass with partial tiles is refused by name.
        tile.edges = not tile.formats and not (None in tile.writes and reads_back(body, None))
    except ValueError:
        pass
    return tile


def kernel_node(tile):
    """(root node, result node, [parameter attributes]) of the function's kernel annotation."""
    roots = re.findall(r"^!air\.kernel = !\{!(\d+)\}$", tile.text, re.M)
    root = tile.nodes.get(roots[0], "") if len(roots) == 1 else ""
    m = re.search(r"\* @" + re.escape(tile.name) + r", !(\d+), !(\d+)$", root)
    if not m:
        refuse("its kernel annotation is not the one known")
    params = [tile.nodes[n] for n in re.findall(r"!(\d+)", tile.nodes[m[2]])]
    if not all(p.startswith(f"i32 {i}, ") for i, p in enumerate(params)):
        refuse("its kernel annotation is not the one known")
    return roots[0], m[1], [p.split(", ", 1)[1] for p in params]


def buffer_node(slot, space, access, size, kind, name):
    return (f'!"air.buffer", !"air.location_index", i32 {slot}, i32 1, !"air.{access}", !"air.address_space", '
            f'i32 {space}, !"air.arg_type_size", i32 {size}, !"air.arg_type_align_size", i32 {size}, '
            f'!"air.arg_type_name", !"{kind}", !"air.arg_name", !"{name}"')


def builtin_node(kind, type_name, name):
    return f'!"air.{kind}", !"air.arg_type_name", !"{type_name}", !"air.arg_name", !"{name}"'


def annotate(text, tile, name, params):
    """The module's metadata with one kernel, `name`, of (type, attributes) parameters."""
    root, result, _ = kernel_node(tile)
    first = 1 + max(map(int, tile.nodes))
    lines = [f"!{first} = !{{" + ", ".join(f"!{first + 1 + i}" for i in range(len(params))) + "}"]
    lines += [f"!{first + 1 + i} = !{{i32 {i}, {a}}}" for i, (_, a) in enumerate(params)]
    node = f"!{root} = !{{void ({', '.join(t for t, _ in params)})* @{name}, !{result}, !{first}}}"
    text, n = re.subn(rf"^!{root} = .*$", lambda _: node, text, flags=re.M)
    if n != 1:
        refuse("its kernel annotation is not the one known")
    return text.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


class Code:
    """Lines of AIR with fresh value and label names. `samples`: of a pixel."""

    def __init__(self, samples=1):
        self.lines, self.count, self.samples = [], 0, samples

    def name(self, stem="v"):
        self.count += 1
        return f"{stem}.{self.count}"

    def put(self, line):
        self.lines.append("  " + line)

    def let(self, line, stem="v"):
        out = "%" + self.name(stem)
        self.put(f"{out} = {line}")
        return out

    def label(self, name):
        self.lines.append(f"{name}:")

    def word(self, i):
        at = self.let(f"getelementptr inbounds i32, {WORDS_T} %words, i64 {i}")
        return self.let(f"load i32, {WORDS_T} {at}, align 4", "word")

    def wide(self, value):
        return self.let(f"zext i32 {value} to i64")

    def pixels(self):
        """(row length, pixel count) of the whole tiles that cover the pass."""
        row = self.let(f"mul i32 {self.word(TILE_W)}, {self.word(TILES_X)}")
        rows = self.let(f"mul i32 {self.word(TILE_H)}, {self.word(TILES_Y)}")
        return row, self.let(f"mul i64 {self.wide(row)}, {self.wide(rows)}")

    def at(self, x, y, sample=0):
        """(sample count, index) of a sample, a number or a word, of a pixel of the pass."""
        row, count = self.pixels()
        line = self.let(f"mul i64 {self.wide(y)}, {self.wide(row)}")
        index = self.let(f"add i64 {line}, {self.wide(x)}")
        if self.samples == 1:
            return count, index
        first = self.let(f"mul i64 {index}, {self.samples}")
        sample = sample if isinstance(sample, int) else self.wide(sample)
        return self.let(f"mul i64 {count}, {self.samples}"), self.let(f"add i64 {first}, {sample}")

    def place(self, where, before, size, base="%frame"):
        """The address of element `where` = (count, index) of the `size`-byte array after `before` bytes per sample."""
        count, index = where
        start = self.let(f"mul i64 {count}, {before}")
        offset = self.let(f"mul i64 {index}, {size}")
        total = self.let(f"add i64 {start}, {offset}")
        return self.let(f"getelementptr inbounds i8, {FRAME_T} {base}, i64 {total}", "at")

    def value(self, tile, member, where):
        at = self.place(where, tile.offset(member), member.size)
        return self.let(f"bitcast {FRAME_T} {at} to {member.type} addrspace(1)*")

    def part(self, tile, member, part, offset, where):
        """The address of what one private attachment holds of a pixel's struct."""
        at = self.place(where, tile.offset(member), member.size)
        at = self.let(f"getelementptr inbounds i8, {FRAME_T} {at}, i64 {offset}")
        return self.let(f"bitcast {FRAME_T} {at} to {part.type} addrspace(1)*")

    def layer(self, name, base, layer, each):
        """%name: `base` past the parts of the layers before `layer` (a word), of `each` bytes (a 64-bit value)."""
        before = self.let(f"mul i64 {self.wide(layer)}, {each}")
        self.put(f"%{name} = getelementptr inbounds i8, {FRAME_T} {base}, i64 {before}")

    def frame(self, tile, base, layer):
        """%frame: the part of `layer` in the frames of all."""
        self.layer("frame", base, layer, self.let(f"mul i64 {self.pixels()[1]}, {tile.pixel_bytes}"))

    def inside(self, x, y):
        a = self.let(f"icmp ult i32 {x}, {self.word(PASS_W)}")
        b = self.let(f"icmp ult i32 {y}, {self.word(PASS_H)}")
        return self.let(f"and i1 {a}, {b}")

    def when(self, condition, then):
        yes, done = self.name("then"), self.name("done")
        self.put(f"br i1 {condition}, label %{yes}, label %{done}")
        self.label(yes)
        then()
        self.put(f"br label %{done}")
        self.label(done)

    def loop(self, first, limit, step, each):
        """for (u32 i = first; i < limit; i += step) each(i). A stack slot, which the compiler removes."""
        slot, test, body, done = "%" + self.name("i"), self.name("test"), self.name("body"), self.name("done")
        self.slots.append(slot)
        self.put(f"store i32 {first}, i32* {slot}, align 4")
        self.put(f"br label %{test}")
        self.label(test)
        i = self.let(f"load i32, i32* {slot}, align 4")
        self.put(f"br i1 {self.let(f'icmp ult i32 {i}, {limit}')}, label %{body}, label %{done}")
        self.label(body)
        each(i)
        self.put(f"store i32 {self.let(f'add i32 {i}, {step}')}, i32* {slot}, align 4")
        self.put(f"br label %{test}")
        self.label(done)

    slots = None

    def function(self, head):
        slots = [f"  {s} = alloca i32, align 4" for s in self.slots or []]
        return "\n".join([head + " {", "entry:", *slots, *self.lines, "}"]) + "\n"


def new_code(samples=1):
    code = Code(samples)
    code.slots = []
    return code


def pair(code, value, kind="i32", lanes=2):
    return tuple(code.let(f"extractelement <{lanes} x {kind}> {value}, i64 {i}") for i in (0, 1))


def toward_zero(code, value):
    """A float as a store to a 16-bit float attachment keeps it: cut to a half, one too large to the largest (M5 Pro,
    tile_kernel_read_back_float of 22 December: all 65536 x 6 values of RGBA16Float and R16Float). fptrunc rounds to
    nearest; where that is further from zero, the half before it."""
    near = code.let(f"fptrunc float {value} to half")
    size = [code.let(f"and i32 {code.let(f'bitcast float {v} to i32')}, 2147483647")
            for v in (code.let(f"fpext half {near} to float"), value)]
    past = code.let(f"zext i1 {code.let(f'icmp ugt i32 {size[0]}, {size[1]}')} to i16")
    bits = code.let(f"sub i16 {code.let(f'bitcast half {near} to i16')}, {past}")
    return code.let(f"fpext half {code.let(f'bitcast i16 {bits} to half')} to float")


def starts_as(member, name):
    """The member as which the clear value of an attachment of format `name` is rounded: floats, or its own type for an
    integer format."""
    plain = PLAIN.fullmatch(name)
    if plain and plain[3] in ("Uint", "Sint"):
        if member.air[-3] != "i":
            refuse(f"colour {member.rt} read as {member.air} in format {name}")
        return Member(member.rt, "v4" + member.air[-3:])
    wide = Member(member.rt, "v4f32")
    rounding(wide, name)
    if member.air[-3] != "f":
        refuse(f"colour {member.rt} read as {member.air} in format {name}")
    return wide


def start_value(code, member, name, first):
    """What a load gives of a pixel no draw reaches: the clear value in words `first` to `first` + 3, as an attachment of
    format `name` keeps it."""
    wide = starts_as(member, name)
    lanes = [code.word(first + i) for i in range(4)]
    if wide.air == "v4f32":
        v = "undef"
        for i, lane in enumerate(lanes):
            v = code.let(f"insertelement {wide.type} {v}, float {code.let(f'bitcast i32 {lane} to float')}, i64 {i}")
        # The driver rounds a clear value to the nearest half.
        v = stored(code, wide, name, v, lambda code, v: code.let(f"fpext half {code.let(f'fptrunc float {v} to half')} to float"))
        lanes = [code.let(f"extractelement {wide.type} {v}, i64 {i}") for i in range(member.lanes)]
        if member.air[-3:] == "f16":
            lanes = [code.let(f"fptrunc float {lane} to half") for lane in lanes]
    else:
        channels = len(PLAIN.fullmatch(name)[1])
        lanes = lanes[:channels] + ["1" if i == 3 else "0" for i in range(channels, 4)]
        if member.air[-3:] == "i16":
            lanes = [lane if lane in "01" else code.let(f"trunc i32 {lane} to i16") for lane in lanes]
    if member.lanes == 1:
        return lanes[0]
    v = "undef"
    for i, lane in enumerate(lanes[:member.lanes]):
        v = code.let(f"insertelement {member.type} {v}, {SCALARS[member.air[-3:]]} {lane}, i64 {i}")
    return v


def stored(code, member, name, value="%value", cut=toward_zero):
    """What a load gives of `value` once it is stored to an attachment of format `name`: rounded and clamped
    by Metal's functions for that format, (0, 0, 0, 1) in the channels the format lacks."""
    channels, how = rounding(member, name)
    if how is None and channels >= member.lanes:
        return value
    scalar = SCALARS[member.air[-3:]]
    zero, one = ("0.0", "1.0") if member.air[-3] == "f" else ("0", "1")
    lanes = [value] if member.lanes == 1 else [
        code.let(f"extractelement {member.type} {value}, i64 {i}") for i in range(member.lanes)]
    lanes = lanes[:channels]
    if how == "half":
        lanes = [cut(code, v) for v in lanes]
    elif how:
        function, width, word = how
        kind = f"<{width} x {scalar}>"
        out = []
        for first in range(0, len(lanes), width):
            v = "zeroinitializer"
            for i, lane in enumerate(lanes[first:first + width]):
                v = code.let(f"insertelement {kind} {v}, {scalar} {lane}, i64 {i}")
            v = code.let(f"call {word} @air.pack.{function}.v{width}{member.air[-3:]}({kind} {v}) nounwind readnone")
            v = code.let(f"call {kind} @air.unpack.{function}.v{width}{member.air[-3:]}({word} {v}) nounwind readnone")
            out += [code.let(f"extractelement {kind} {v}, i64 {i}") for i in range(len(lanes[first:first + width]))]
        lanes = out
    lanes += [one if i == 3 else zero for i in range(len(lanes), member.lanes)]
    if member.lanes == 1:
        return lanes[0]
    v = "undef"
    for i, lane in enumerate(lanes):
        v = code.let(f"insertelement {member.type} {v}, {scalar} {lane}, i64 {i}")
    return v


def declarations(tile):
    """Of the functions stored() calls."""
    out = set()
    rounded = [(m, tile.formats[m.rt]) for m in tile.members if m.rt in tile.formats]
    if tile.edges:
        rounded += [(starts_as(m, tile.names[m.rt]), tile.names[m.rt]) for m in tile.members if m.rt is not None and m.rt in tile.reads]
    for m, name in rounded:
        how = rounding(m, name)[1] if m.air[-3] == "f" else None
        if isinstance(how, tuple):
            function, width, word = how
            kind, name = f"<{width} x {SCALARS[m.air[-3:]]}>", f"{function}.v{width}{m.air[-3:]}"
            out |= {(f"air.pack.{name}", f"declare {word} @air.pack.{name}({kind}) nounwind readnone"),
                    (f"air.unpack.{name}", f"declare {kind} @air.unpack.{name}({word}) nounwind readnone")}
    return [line for name, line in sorted(out) if f"@{name}(" not in tile.text]


def access_helpers(tile):
    """The functions the body's imageblock calls become. A coordinate wraps inside the tile and a sample inside the
    pixel, so no access leaves them."""
    out = []

    def where(code):
        x, y = pair(code, "%coord", "i16")
        gx, gy = pair(code, "%group")
        spot = []
        for v, g, size in ((x, gx, TILE_W), (y, gy, TILE_H)):
            tile_size = code.word(size)
            inner = code.let(f"and i32 {code.let(f'zext i16 {v} to i32')}, {code.let(f'add i32 {tile_size}, -1')}")
            spot.append(code.let(f"add i32 {code.let(f'mul i32 {g}, {tile_size}')}, {inner}"))
        return spot
    context = f"{FRAME_T} %frame, {WORDS_T} %words, <2 x i32> %group"
    for m in tile.members:
        if m.rt is None:
            code = new_code()
            code.put(f"ret {FRAME_T} {code.place(code.at(*where(code)), tile.offset(m), m.size)}")
            out.append(code.function(f"define internal {FRAME_T} @__isim_struct(<2 x i16> %coord, {context}) alwaysinline"))
            continue
        if m.rt in tile.reads:
            code = new_code(tile.samples)
            sample = ()
            if tile.by_sample:
                sample = [code.let(f"and i32 {code.let('zext i16 %sample to i32')}, {tile.samples - 1}")]
            v = code.let(f"load {m.type}, {m.type} addrspace(1)* {code.value(tile, m, code.at(*where(code), *sample))}, "
                         f"align {m.align}")
            code.put(f"ret {m.type} {v}")
            out.append(code.function(f"define internal {m.type} @__isim_load{m.rt}(<2 x i16> %coord, "
                                     f"{'i16 %sample, ' if tile.by_sample else ''}{context}) alwaysinline"))
        if m.rt in tile.writes:
            code = new_code(tile.samples)

            def put(*sample):
                spot = code.at(*place, *sample)
                code.put(f"store {m.type} {value}, {m.type} addrspace(1)* {code.value(tile, m, spot)}, align {m.align}")
                code.put(f"store i8 1, {FRAME_T} {code.place(spot, tile.mark(m), 1)}, align 1")
            place = where(code)
            value = stored(code, m, tile.formats[m.rt]) if m.rt in tile.formats else "%value"
            for s in range(tile.samples) if tile.by_sample else ():
                code.when(code.let(f"icmp ne i16 {code.let(f'and i16 %mask, {1 << s}')}, 0"), lambda: put(s))
            if not tile.by_sample:
                put()
            code.put("ret void")
            out.append(code.function(f"define internal void @__isim_store{m.rt}({m.type} %value, <2 x i16> %coord, "
                                     f"{'i16 %mask, ' if tile.by_sample else ''}{context}) alwaysinline"))
    return out


def rewrite_body(tile, body):
    context = f"{FRAME_T} %__frame, {WORDS_T} %__words, <2 x i32> %__group"
    # At the pixel's rate: sample 0.
    which = lambda sample: f"{sample}, " if tile.by_sample else ""
    body = LOAD_CALL.sub(lambda m: re.sub(r"@air\..*", f"@__isim_load{m[2]}({m[3]}, "
                                          f"{which(m[5] if int(m[4]) == SAMPLE_RATE else 'i16 0')}{context})", m[0]), body)
    body = STORE_CALL.sub(lambda m: f"call void @__isim_store{m[3]}({m[2]}, {m[4]}, {which('i16 1')}{context})", body)
    body = MASK_CALL.sub(lambda m: f"call void @__isim_store{m[3]}({m[2]}, {m[4]}, {which(m[5])}{context})", body)
    body = DATA_CALL.sub(lambda m: f"call {FRAME_T} @__isim_struct({m[1]}, {context})", body)
    for i, name in enumerate(("width", "height")):
        body = re.sub(rf"= (?:tail |musttail )?call i16 @air\.get_imageblock_{name}\(\)(?: #\d+)?",
                      f"= extractelement <2 x i16> %__tile, i64 {i}", body)
    body = re.sub(r"= (?:tail )?call i16 @air\.get_imageblock_samples\(\)(?: #\d+)?", f"= add i16 0, {tile.samples}", body)
    body = body.replace("addrspace(4)", "addrspace(1)")
    body = re.sub(r"@llvm\.mem\w+\.[\w.]+", lambda m: m[0].replace("p4i8", "p1i8"), body)
    left = re.search(r"@air\.[\w.]*imageblock[\w.]*|\.p4", body)
    if left:
        refuse(f"imageblock access {left[0]}")
    return body


def shaped(code, kind, x, y, z):
    """x, y (words) and z as a parameter of AIR type `kind`: i16 or i32, one to three lanes."""
    m = re.fullmatch(r"(?:<([23]) x )?(i16|i32)>?", kind)
    if not m:
        refuse(f"a grid position of type {kind}")
    if m[2] == "i16":
        x, y = (code.let(f"trunc i32 {v} to i16") for v in (x, y))
    if not m[1]:
        return x
    v = "undef"
    for i, lane in enumerate((x, y, z)[:int(m[1])]):
        v = code.let(f"insertelement {kind} {v}, {m[2]} {lane}, i64 {i}")
    return v


def kernel(tile):
    """(AIR text of the kernel, its three added buffer slots, NO_SLOT for no threadgroup memory)."""
    text = tile.text
    start, end, params, attributes, body = function(text, tile.name)
    _, _, nodes = kernel_node(tile)
    root = tile.nodes[kernel_node(tile)[0]]
    types = split(root[root.index("(") + 1:root.rindex(")* @")])
    if len(types) != len(params) or len(nodes) != len(params):
        refuse("its kernel annotation is not the one known")
    used, wrapper, passed = set(), [], []
    code = new_code(tile.samples)
    lid = "%lid"
    if tile.layered:
        # The dispatch has a row of threadgroups for each layer behind the other.
        across, down = pair(code, "%spot", lanes=3)
        row = code.let(f"insertelement <2 x i32> undef, i32 {across}, i64 0")
        code.put(f"%group = insertelement <2 x i32> {row}, i32 {down}, i64 1")
        code.put("%layer = extractelement <3 x i32> %spot, i64 2")
    for i, (kind, param, node) in enumerate(zip(types, params, nodes)):
        tag = re.match(r'!"([\w.]+)"', node)
        tag = tag[1] if tag else ""
        if tag == "air.imageblock":
            passed.append(f"{kind} undef")
            continue
        if tag in MADE:
            tile.counts_threads |= tag == "air.threads_per_grid"
            gx, gy = pair(code, "%group" if tag.endswith("in_grid") else "%groups")
            spot = [code.let(f"mul i32 {g}, {code.word(s)}") for g, s in ((gx, TILE_W), (gy, TILE_H))]
            if tag.endswith("in_grid"):
                spot = [code.let(f"add i32 {a}, {b}") for a, b in zip(spot, pair(code, lid))]
            passed.append(f"{kind} {shaped(code, kind, *spot, '0' if tag.endswith('in_grid') else '1')}")
            continue
        if tag == LAYER and tile.layered:
            passed.append(f"{kind} {shaped(code, kind, '%layer', '0', '0')}")
            continue
        if tag not in BUILTINS | RESOURCES:
            refuse(f"argument {tag}")
        if tag in ("air.buffer", "air.indirect_buffer"):
            m = re.search(r'!"air\.location_index", i32 (\d+), i32 (\d+), .*?!"air\.address_space", i32 (\d+)', node)
            if not m:
                refuse("a buffer argument of unknown slot")
            if m[3] == "3":
                if m[2] != "1" or not kind.endswith(" addrspace(3)*"):
                    refuse("an array of threadgroup arguments")
                tile.memory.append((int(m[1]), kind, f"%a{i}"))
            else:
                used |= set(range(int(m[1]), int(m[1]) + int(m[2])))
        plain = re.fullmatch(r"(.*) %[\w.]+", param)
        if not plain:
            refuse("its definition is not the one known")
        wrapper.append((kind, node, f"{plain[1]} %a{i}"))
        passed.append(f"{kind} %a{i}")
    free = [i for i in reversed(range(MAX_BUFFERS)) if i not in used]
    need = 3 if tile.memory else 2
    if len(free) < need:
        refuse(f"{len(used)} buffer arguments, no room for the {need} it needs beside them")
    slots = free[:need] + [NO_SLOT] * (3 - need)
    own = [(WORDS_T, buffer_node(slots[0], 2, "read", 4, "uint", "isim_words"), f"{WORDS_T} nocapture readonly %words"),
           (FRAME_T, buffer_node(slots[1], 1, "read_write", 1, "uchar", "isim_frame"), f"{FRAME_T} %{'frames' if tile.layered else 'frame'}")]
    if tile.memory:
        own.append((FRAME_T, buffer_node(slots[2], 1, "read_write", 1, "uchar", "isim_memory"),
                    f"{FRAME_T} %{'memories' if tile.layered else 'memory'}"))
    own += [("<2 x i32>", builtin_node("thread_position_in_threadgroup", "uint2", "isim_lid"), "<2 x i32> %lid"),
            ("<3 x i32>", builtin_node("threadgroup_position_in_grid", "uint3", "isim_group"), "<3 x i32> %spot")
            if tile.layered else
            ("<2 x i32>", builtin_node("threadgroup_position_in_grid", "uint2", "isim_group"), "<2 x i32> %group"),
            ("<2 x i32>", builtin_node("threadgroups_per_grid", "uint2", "isim_groups"), "<2 x i32> %groups"),
            ("i32", builtin_node("thread_index_in_threadgroup", "uint", "isim_index"), "i32 %index")]
    wrapper += own
    if tile.layered:
        code.frame(tile, "%frames", "%layer")
        if tile.memory:
            tiles = code.let(f"mul i64 {code.wide(code.word(TILES_X))}, {code.wide(code.word(TILES_Y))}")
            code.layer("memory", "%memories", "%layer", code.let(f"mul i64 {tiles}, {code.wide(code.word(MEMORY))}"))

    lx, ly = pair(code, lid)
    gx, gy = pair(code, "%group")
    tw, th = code.word(TILE_W), code.word(TILE_H)
    ox, oy = code.let(f"mul i32 {gx}, {tw}"), code.let(f"mul i32 {gy}, {th}")
    if tile.members:
        # Each thread prepares its own pixel, and with a threadgroup smaller than the tile those a whole
        # number of threadgroups further: no mark of an earlier dispatch is left, and pixels past the edge
        # of the pass, which no save program ran for, hold what the pass starts with.
        def prepare(x, y):
            px, py = code.let(f"add i32 {ox}, {x}"), code.let(f"add i32 {oy}, {y}")
            places = [code.at(px, py, s) for s in range(tile.samples)]
            for where in places:
                for m in tile.marked:
                    code.put(f"store i8 0, {FRAME_T} {code.place(where, tile.mark(m), 1)}, align 1")

            def clear():
                for m in tile.members:
                    if m.rt is None:
                        for part, at in m.parts:
                            code.put(f"store {part.type} zeroinitializer, {part.type} addrspace(1)* "
                                     f"{code.part(tile, m, part, at, places[0])}, align {m.align}")
                    elif m.rt in tile.reads:
                        value = (start_value(code, m, tile.names[m.rt], ARGUMENTS + 2 * len(tile.memory) + 4 * m.rt)
                                 if tile.edges else "zeroinitializer")
                        for where in places:
                            code.put(f"store {m.type} {value}, {m.type} addrspace(1)* "
                                     f"{code.value(tile, m, where)}, align {m.align}")
            if tile.reads:
                code.when(code.let(f"xor i1 {code.inside(px, py)}, true"), clear)
        gw, gh = code.word(GROUP_W), code.word(GROUP_H)
        code.loop(ly, th, gh, lambda y: code.loop(lx, tw, gw, lambda x: prepare(x, y)))

    def memory(load, zero=False):
        """Threadgroup memory from or to its place in the pass's, or cleared, a share of the words for each thread."""
        threads = code.let(f"mul i32 {code.word(GROUP_W)}, {code.word(GROUP_H)}")
        row = code.let(f"mul i32 {gy}, {code.word(TILES_X)}")
        number = code.wide(code.let(f"add i32 {row}, {gx}"))
        base = code.let(f"mul i64 {number}, {code.wide(code.word(MEMORY))}")
        for i, (_, kind, arg) in enumerate(tile.memory):
            words = code.let(f"lshr i32 {code.word(ARGUMENTS + 2 * i)}, 2")
            offset = code.let(f"add i64 {base}, {code.wide(code.word(ARGUMENTS + 2 * i + 1))}")
            far = code.let(f"getelementptr inbounds i8, {FRAME_T} %memory, i64 {offset}")
            far = code.let(f"bitcast {FRAME_T} {far} to i32 addrspace(1)*")
            near = arg if kind == "i32 addrspace(3)*" else code.let(f"bitcast {kind} {arg} to i32 addrspace(3)*")

            def move(w):
                ends = [code.let(f"getelementptr inbounds i32, i32 addrspace({s})* {p}, i64 {code.wide(w)}")
                        for s, p in ((1, far), (3, near))]
                spaces = [1, 3] if load else [3, 1]
                if not load:
                    ends.reverse()
                v = "0" if zero else code.let(f"load i32, i32 addrspace({spaces[0]})* {ends[0]}, align 4")
                code.put(f"store i32 {v}, i32 addrspace({spaces[1]})* {ends[1]}, align 4")
            code.loop("%index", words, threads, move)
    barrier = "call void @air.wg.barrier(i32 3, i32 1) convergent nounwind"
    if tile.memory:
        # It starts a pass as zero: M5 Pro, tile_arrive_stale, all 81,920 words of 80 tiles (22 December).
        load = code.word(LOAD)
        code.when(code.let(f"icmp ne i32 {load}, 0"), lambda: memory(True))
        code.when(code.let(f"icmp eq i32 {load}, 0"), lambda: memory(True, zero=True))
    code.put(barrier)
    size = code.let(f"insertelement <2 x i16> undef, i16 {code.let(f'trunc i32 {tw} to i16')}, i64 0")
    size = code.let(f"insertelement <2 x i16> {size}, i16 {code.let(f'trunc i32 {th} to i16')}, i64 1")
    passed += [f"{FRAME_T} %frame", f"{WORDS_T} %words", "<2 x i32> %group", f"<2 x i16> {size}"]
    code.put(f"call void @{BODY}({', '.join(passed)})")
    if tile.memory:
        code.put(barrier)
        memory(False)
    code.put("ret void")

    group = re.search(r"#\d+", attributes)
    inner = params + [f"{FRAME_T} %__frame", f"{WORDS_T} %__words", "<2 x i32> %__group", "<2 x i16> %__tile"]
    define = f"define internal void @{BODY}({', '.join(inner)}) {group[0] if group else ''} alwaysinline {{\n"
    outer = code.function(f"define void @{tile.name}({', '.join(p for *_, p in wrapper)}) "
                          f"local_unnamed_addr {group[0] if group else 'convergent nounwind'}")
    text = text[:start] + define + rewrite_body(tile, body) + "}\n\n" + "\n".join([*access_helpers(tile), outer]) + text[end:]
    # Imageblock memory is device memory here, so every barrier orders that too, one in an outlined function as well.
    text = BARRIER_CALL.sub(lambda m: f"{m[1]}{int(m[2]) | 1}{m[3]}", text)
    text = re.sub(r"^declare [^\n]*@air\.[^\n(]*imageblock[^\n]*\n", "", text, flags=re.M)
    # A copy of the whole struct names its address space.
    known = set(re.findall(r"^declare [^\n]*(@llvm\.[\w.]+)\(", text, re.M))
    for line in re.findall(r"^declare [^\n]*@llvm\.mem\w+\.[\w.]*p4i8[^\n]*\n", text, re.M):
        new = line.replace("p4i8", "p1i8").replace("addrspace(4)", "addrspace(1)")
        callee = re.search(r"@llvm\.[\w.]+", new)[0]
        text = text.replace(line, "" if callee in known else new, 1)
        known.add(callee)
    if declarations(tile):
        text = text.replace(outer, outer + "\n" + "\n".join(declarations(tile)) + "\n", 1)
    if not re.search(r"^declare void @air\.wg\.barrier\(", text, re.M):
        text = text.replace(outer, outer + "\ndeclare void @air.wg.barrier(i32, i32) convergent nounwind\n", 1)
    tile.memory = [slot for slot, *_ in tile.memory]
    return annotate(text, tile, tile.name, [(kind, node) for kind, node, _ in wrapper]), slots


def implicit_node(members, first):
    """The attributes of an implicit imageblock argument of `members`, and the layout node they name: !`first`."""
    layout, end = [], 0
    for m in members:
        end = -(-end // m.size) * m.size
        kind = {v: k for k, v in FRONT.items()}[m.air[-3:]] if m.air[-3:] != "i32" else "uint"
        kind += str(m.lanes) if m.lanes > 1 else ""
        layout.append(f'i32 {end}, i32 {m.size}, i32 0, !"{kind}", !"c{m.rt}", !"air.render_target", i32 {m.rt}')
        end += m.size
    return (f'!"air.imageblock", !"implicit", !"air.struct_type_info", !{first}, !"air.arg_type_align_size", i32 '
            f'{max(m.size for m in members)}, !"air.arg_type_name", !"imageblock<IB, layout_implicit>", '
            '!"air.arg_name", !"img"', f"!{first} = !{{{', '.join(layout)}}}\n")


def attachments(members):
    """[(member as a colour, the frame member it is of, byte offset there)] of frame members."""
    return [x for m in members for x in ([(p, m, at) for p, at in m.parts] if m.rt is None else [(m, m, 0)])]


def helper(tile, name, emit, declares, used):
    """A barrier-free tile function over the function's own imageblock, or, of an explicit one, over the
    attachments of the members it uses: emit(code, x, y) for each pixel."""
    imageblock, layout = [n for n in kernel_node(tile)[2] if n.startswith('!"air.imageblock"')], ""
    if tile.explicit:
        node, layout = implicit_node(sorted((c for c, *_ in attachments(used)), key=lambda c: c.rt),
                                     100 + max(map(int, tile.nodes)))
        imageblock = [node]
    code = new_code(tile.samples)
    if tile.layered:
        code.frame(tile, "%frames", code.let("zext i16 %layer to i32"))
    x, y = pair(code, "%at")
    code.when(code.inside(x, y), lambda: emit(code, x, y))
    code.put("ret void")
    params = [(IMAGEBLOCK, n, f"{IMAGEBLOCK} %block") for n in imageblock]
    params += [("<2 x i16>", builtin_node("thread_position_in_threadgroup", "ushort2", "lid"), "<2 x i16> %lid"),
               ("<2 x i32>", builtin_node("thread_position_in_grid", "uint2", "at"), "<2 x i32> %at"),
               (WORDS_T, buffer_node(0, 2, "read", 4, "uint", "words"), f"{WORDS_T} nocapture readonly %words"),
               (FRAME_T, buffer_node(1, 1, "read_write", 1, "uchar", "frame"),
                f"{FRAME_T} %{'frames' if tile.layered else 'frame'}")]
    if tile.layered:
        params.append(("i16", builtin_node(LAYER.removeprefix("air."), "ushort", "layer"), "i16 %layer"))
    text = "\n".join(re.findall(r"^(?:target .*|%.* = type .*)$", tile.text, re.M)) + "\n\n"
    text += code.function(f"define void @{name}({', '.join(p for *_, p in params)}) local_unnamed_addr "
                          "mustprogress nounwind") + "\n"
    text += "".join(d + "\n" for d in sorted(declares)) + "\n"
    # Not what describes the function's own globals (constant samplers): no helper has them.
    gone = {n for n, node in tile.nodes.items() if "@" in re.sub(r'"[^"]*"', "", node) and n != kernel_node(tile)[0]}
    text += "".join(line + "\n" for line in re.findall(r"^!.*$", tile.text, re.M)
                    if not (re.match(r"!(\d+) = ", line) and re.match(r"!(\d+)", line)[1] in gone
                            or re.match(r"![a-z][\w.]* = ", line) and gone & set(re.findall(r"!(\d+)", line))))
    return annotate(text, tile, name, [(kind, node) for kind, node, _ in params]) + layout


def save(tile):
    members = [m for m in tile.members if m.rt in tile.reads]
    colours = attachments(members)
    declares = {f"declare {c.type} @air.load.implicit_imageblock.{c.air}(i32, <2 x i16>, i32, i16) nounwind readonly willreturn"
                for c, *_ in colours}

    def emit(code, x, y):
        for s in range(tile.samples if members else 1):
            where = code.at(x, y, s)
            if not members:
                code.put(f"store i8 0, {FRAME_T} {code.place(where, 0, 1)}, align 1")
            for c, m, at in colours:
                v = code.let(f"call {c.type} @air.load.implicit_imageblock.{c.air}(i32 {c.rt}, <2 x i16> %lid, "
                             f"i32 {SAMPLE_RATE if tile.samples > 1 else PIXEL_RATE}, i16 {s}) nounwind readonly willreturn")
                to = code.part(tile, m, c, at, where) if m.rt is None else code.value(tile, m, where)
                code.put(f"store {c.type} {v}, {c.type} addrspace(1)* {to}, align {m.align}")
    return helper(tile, SAVE_NAME, emit, declares, members)


def restore(tile):
    """None for a function that writes no imageblock member."""
    members = [m for m in tile.members if m.rt in tile.writes]
    if not members:
        return None
    one = tile.samples == 1
    store = "air.store.implicit_imageblock." + ("" if one else "mask.")
    declares = {f"declare void @{store}{c.air}({c.type}, i32, <2 x i16>, {'i32, ' if one else ''}i16) "
                "nounwind willreturn writeonly" for c, *_ in attachments(members)}

    def emit(code, x, y):
        for s in range(tile.samples):
            where = code.at(x, y, s)
            for m in members:
                def write():
                    for c, _, at in attachments([m]):
                        of = code.part(tile, m, c, at, where) if m.rt is None else code.value(tile, m, where)
                        v = code.let(f"load {c.type}, {c.type} addrspace(1)* {of}, align {m.align}")
                        code.put(f"call void @{store}{c.air}({c.type} {v}, i32 {c.rt}, <2 x i16> %lid, "
                                 f"{'i32 0, i16 0' if one else f'i16 {1 << s}'}) nounwind willreturn writeonly")
                if m.rt is None:
                    write()
                else:
                    mark = code.let(f"load i8, {FRAME_T} {code.place(where, tile.mark(m), 1)}, align 1")
                    code.when(code.let(f"icmp ne i8 {mark}, 0"), write)
    return helper(tile, RESTORE_NAME, emit, declares, members)


def programs(text, name, formats=None, colours=1, samples=1, layered=False):
    """(Tile, save, kernel, restore or None, slots) of a tile function's AIR text; analyse() has the last three."""
    tile = analyse(text, name, formats, colours, samples, layered)
    kernel_text, slots = kernel(tile)
    return tile, save(tile), kernel_text, restore(tile), slots


def part(tile, slots, matches):
    """The reply's TILC part: "TILC", u8 version, u8 flags (READS: the save program has members to save;
    RESTORES: a restore program follows; MATCHES: threadgroupSizeMatchesTileSize; COUNTS_THREADS: a
    threads_per_grid argument, only known for a threadgroup of the tile's size; EDGES: the parameter words
    end with the colours' starting values, and a pass may have partial tiles; LAYERED: the programs find the part of
    their layer; worker and runtime come from one build, an older runtime refuses the part), u8 slots of the
    parameter words, the frame and the threadgroup memory (NO_SLOT without), u8 count of threadgroup
    arguments, u16 frame bytes per pixel, then a u8 slot for each threadgroup argument."""
    flags = ((READS if tile.reads else 0) | (RESTORES if tile.writes else 0) | (MATCHES if matches else 0)
             | (COUNTS_THREADS if tile.counts_threads else 0) | (EDGES if tile.edges else 0)
             | (LAYERED if tile.layered else 0))
    return (MAGIC + pack("<BBBBBBH", VERSION, flags, *slots, len(tile.memory), tile.pixel_bytes)
            + bytes(tile.memory))


def disassemble(directory, module):
    from batch import tool
    from meshcull import triple
    directory.mkdir(mode=0o700, exist_ok=True)
    (directory / "tile.air").write_bytes(module)
    tool(directory, "metal", "-target", triple(module), "-Xclang", "-disable-llvm-passes",
         "-x", "ir", "-S", "-emit-llvm", "tile.air", "-o", "tile.ll")
    return (directory / "tile.ll").read_text()


def assemble(directory, label, text, target):
    from batch import tool
    (directory / f"{label}.ll").write_text(text)
    tool(directory, "metal", "-target", target, "-x", "ir", "-c", f"{label}.ll", "-o", f"{label}.air")
    tool(directory, "metallib", f"{label}.air", "-o", f"{label}.metallib")
    return (directory / f"{label}.metallib").read_bytes()


def with_private(head, state, block):
    """A tile request's first line and state with the struct's private attachments behind its colours."""
    from tiles import BLOCK_FORMATS
    names = [BLOCK_FORMATS[c.size] for c, _ in block.parts]
    labels = json.loads(re.search(r"\[.*?\]", head)[0])
    labels += [f"{block.first + i}:{name}" for i, name in enumerate(names)]
    head = re.sub(r"\[.*?\]", lambda _: json.dumps(labels), head, count=1)
    line, rest = state.split("\n", 1)
    slots = split(line[1:-1])
    some = next((s for s in slots if s != "None"), None)
    if not some or len(slots) != 8 or any(s != "None" for s in slots[block.first:]):
        raise ValueError("explicit imageblock without a colour attachment")
    own = [re.sub(r"pixel_format: \w+", f"pixel_format: {name}", some) for name in names]
    return head, "[" + ", ".join([*slots[:block.first], *own, *slots[block.first + len(own):]]) + "]\n" + rest


def reply(chip, capture, mesa, digest, compile_pair):
    """The reply to a received tile request whose function needs a threadgroup, or None for any other.

    It is the save program's reply as an ordinary tile pipeline, then three parts, each a u32 length and
    its bytes: part(), the kernel's reply (compute.reply) and the restore program's, empty without one."""
    from batch import function_air
    from dynamic import SAMPLES, accepted, tile_compute, tile_layers, tile_samples
    from meshcull import triple
    from metalenum import PIXELFORMAT
    from tile import parse
    if (not tile_compute(chip, accepted(capture / "1.accept")) or (capture / "1.helper").exists()
            or (capture / "1-frag.metallib").exists()):
        return None
    labels, samples, matches, name = parse((capture / "1.txt").read_text())
    if samples not in SAMPLES or samples != 1 and not tile_samples(chip, accepted(capture / "1.accept")):
        return None                     # tile.check_dispatch() refuses it by name
    module = function_air((capture / "1-vert.metallib").read_bytes(), "compute", name)
    work = capture.parent / "tile-compute"
    text = disassemble(work, module)
    if not needs_split(text):
        return None
    names = {int(rt): PIXELFORMAT[label][1] for rt, label in (x.split(":", 1) for x in labels)}
    for rt, name_ in names.items():
        if name_ in UNPACKED:
            refuse(f"colour {rt} of format {name_}, of which tile memory holds more than the attachment keeps")
    tile, save_text, kernel_text, restore_text, slots = programs(
        text, name, names,
        1 + max((int(x.split(":", 1)[0]) for x in labels), default=-1), samples,
        tile_layers(chip, accepted(capture / "1.accept")))
    block = next((m for m in tile.members if m.rt is None), None)
    if block and "IB" not in accepted(capture / "1.accept")[0]:
        raise ValueError("tile function with an explicit imageblock as a kernel: this driver takes none (IB)")
    if (block and (list(names.values()) != ["BGRA8Unorm"] or block.first != 1 or block.needs > 8)
            and "IBC" not in accepted(capture / "1.accept")[0]):
        raise ValueError("tile function with an explicit imageblock beside other than one BGRA8 target, or with 16-byte "
                         "aligned members, as a kernel: this driver takes none (IBC)")

    def build(label, source, header, state):
        own = work / label / "capture"
        own.mkdir(mode=0o700, parents=True)
        (own / "1.txt").write_text(header)
        (own / "1.state").write_text(state)
        (own / "1-vert.metallib").write_bytes(assemble(work, label, source, triple(module)))
        (own / "1.accept").write_bytes((capture / "1.accept").read_bytes())
        (own / "1.helper").write_text(str(block.size) if block and label != "kernel" else "")
        return compile_pair(chip, own, mesa, digest)
    state = (capture / "1.state").read_text()
    head = (capture / "1.txt").read_text().splitlines()[0]
    # The two passes over the imageblock cover whole tiles, whatever threadgroup the function runs with.
    head = re.sub(r" matches [01]$", " matches 1", head)
    if block:
        head, state = with_private(head, state, block)
    data = build("save", save_text, f"{head}\ntile: {SAVE_NAME}\n", state)
    # Every tile size fits: 32x32 threads.
    code = build("kernel", kernel_text, f"compute 1024 multiple false stage_input None\ncompute: {name}\n",
                 '{"constants":[]}')
    back = build("restore", restore_text, f"{head}\ntile: {RESTORE_NAME}\n", state) if restore_text else b""
    for p in (part(tile, slots, matches), code, back):
        if len(p) > 1 << 20:
            refuse("its program is over a megabyte")
        data += pack("<I", len(p)) + p
    return data

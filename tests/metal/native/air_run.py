"""Runs the AIR text of tile functions, kernels and fragment functions on the CPU, for test_tile_air.py and
test_tile_draw.py: the few instructions those use.

A threadgroup's threads run one phase at a time, from barrier to barrier. What a thread writes to device or threadgroup
memory stays its own until a barrier whose flags name that memory (or the end of its threadgroup), so a barrier with too
few flags shows as wrong output, and so do two threads that write different bytes to one place in a phase."""
import math
import random
import re
import struct

PRIVATE, DEVICE, CONSTANT, THREADGROUP, IMAGEBLOCK = 0, 1, 2, 3, 4
SPACE_FLAG = {PRIVATE: 0, DEVICE: 1, THREADGROUP: 2, IMAGEBLOCK: 8}


class Unsupported(Exception):
    pass


def split(text):
    out, depth, at, quoted = [], 0, 0, False
    for i, c in enumerate(text):
        if c == '"':
            quoted = not quoted
        elif not quoted:
            depth += (c in "([{<") - (c in ")]}>")
            if c == "," and not depth:
                out.append(text[at:i].strip())
                at = i + 1
    return out + ([text[at:].strip()] if text[at:].strip() else [])


TYPE = re.compile(r'(<\d+ x [\w]+>|\[\d+ x (?:[\w.]+|%[\w.]+|%"[^"]*"|\[\d+ x \w+\])\]|\{[^}]*\}|%"[^"]*"|%[\w.]+|i\d+|half|float|void)((?: addrspace\(\d+\))?\*)*')


def take_type(text):
    """(type, rest) of `type rest`."""
    m = TYPE.match(text)
    if not m:
        raise Unsupported(f"type: {text[:60]}")
    return m[0], text[m.end():].strip()


def lanes(kind):
    m = re.fullmatch(r"<(\d+) x (\w+)>", kind)
    return (int(m[1]), m[2]) if m else (0, kind)


SCALAR = {"i8": "B", "i16": "H", "i32": "I", "i64": "Q", "half": "e", "float": "f", "i1": "B"}


def size_of(kind):
    n, s = lanes(kind)
    return struct.calcsize(SCALAR[s]) * (4 if n == 3 else n or 1)


def fields(kind, types):
    """[(byte offset, type)] of a struct type."""
    out, end = [], 0
    for part in split(types[kind].strip("{} ")):
        size, align = place(part, types)
        end = -(-end // align) * align
        out.append((end, part))
        end += size
    return out


def place(kind, types):
    """(bytes, alignment) of any type; `types` are the module's named ones."""
    array = re.fullmatch(r"\[(\d+) x (.*)\]", kind)
    if array:
        size, align = place(array[2], types)
        return int(array[1]) * size, align
    if kind in types:
        parts = fields(kind, types)
        align = max(place(part, types)[1] for _, part in parts)
        end = parts[-1][0] + place(parts[-1][1], types)[0]
        return -(-end // align) * align, align
    return size_of(kind), size_of(kind)


def fit(kind, v):
    """A scalar as its type holds it."""
    if kind == "float":
        try:
            return struct.unpack("<f", struct.pack("<f", v))[0]
        except OverflowError:
            return math.copysign(math.inf, v)
    if kind == "half":
        try:
            return struct.unpack("<e", struct.pack("<e", v))[0]
        except OverflowError:
            return math.copysign(math.inf, v)
    return int(v) & (1 << int(kind[1:])) - 1


def signed(kind, v):
    bits = int(kind[1:])
    return v - (1 << bits) if v >> bits - 1 else v


def encode(kind, v):
    n, s = lanes(kind)
    return struct.pack(f"<{n or 1}{SCALAR[s]}", *(v if n else (v,)))


def decode(kind, data):
    n, s = lanes(kind)
    v = struct.unpack(f"<{n or 1}{SCALAR[s]}", data)
    return v if n else v[0]


class Memory:
    """One buffer of an address space. `flagged` memory shares a write only after a barrier. `drops`: what is stored there
    goes nowhere, not even to the thread that stored it."""

    def __init__(self, data, space, name="", drops=False):
        self.data, self.space, self.name, self.drops = bytearray(data), space, name, drops
        self.written = {}       # byte -> (thread, value) in this phase

    def __deepcopy__(self, memo):
        raise AssertionError


class Thread:
    """What a thread knows beside its registers: its own writes that no barrier has shared yet."""

    def __init__(self, number, special=None):
        self.number, self.own, self.special = number, {}, special or {}

    def load(self, pointer, size):
        memory, at = pointer
        if at < 0 or at + size > len(memory.data):
            raise AssertionError(f"read outside {memory.name}: {at}+{size} of {len(memory.data)}")
        own = self.own.get(memory)
        if not own:
            return bytes(memory.data[at:at + size])
        return bytes(own.get(i, memory.data[i]) for i in range(at, at + size))

    def store(self, pointer, data):
        memory, at = pointer
        if memory.space == CONSTANT:
            raise AssertionError(f"write to {memory.name}")
        if at < 0 or at + len(data) > len(memory.data):
            raise AssertionError(f"write outside {memory.name}: {at}+{len(data)} of {len(memory.data)}")
        if memory.drops:
            return
        own = self.own.setdefault(memory, {})
        for i, b in enumerate(data):
            before = memory.written.setdefault(at + i, (self.number, b))
            if before[0] != self.number and before[1] != b:
                raise AssertionError(f"threads {before[0]} and {self.number} write different bytes at {memory.name}+{at + i}")
            memory.written[at + i] = (self.number, b)
            own[at + i] = b


def share(threads, flags):
    for thread in threads:
        for memory in list(thread.own):
            if flags & SPACE_FLAG[memory.space]:
                for at, b in thread.own.pop(memory).items():
                    memory.data[at] = b
                memory.written.clear()


class Function:
    def __init__(self, module, params, body):
        self.module = module
        self.params = [re.search(r"(%[\w.]+)$", p)[1] for p in params]
        self.kinds = [take_type(p)[0] for p in params]
        unnamed = sum(p[1:].isdigit() for p in self.params)
        self.blocks, name = {}, None
        for line in body.splitlines():
            m = re.match(r"([\w.]+):", line)
            if m:
                name = m[1]
                self.blocks[name] = []
            elif line.strip() and not line.strip().startswith(";"):
                if name is None:
                    name = str(unnamed)
                    self.blocks[name] = []
                self.blocks[name].append(self.instruction(line.strip()))
        self.first = next(iter(self.blocks))

    def operand(self, kind, text):
        """A function of the registers that gives a value."""
        if text.startswith("%"):
            return lambda r: r[text]
        n, s = lanes(kind)
        zero = 0.0 if s in ("half", "float") else 0
        if text in ("undef", "poison", "zeroinitializer"):
            v = (zero,) * n if n else zero
        elif text.startswith("<"):
            v = tuple(self.operand(*take_type(p))(None) for p in split(text[1:-1]))
        elif text in ("true", "false"):
            v = int(text == "true")
        elif s in ("half", "float"):
            v = (struct.unpack(">d", bytes.fromhex(text[2:].rjust(16, "0")))[0] if text.startswith("0x") and text[2] != "H"
                 else struct.unpack(">e", bytes.fromhex(text[3:]))[0] if text.startswith("0xH") else float(text))
        else:
            v = fit(s, int(text))
        return lambda r: v

    def instruction(self, line):
        line = re.sub(r"(, ![\w.]+ ![\w]+)+$", "", line)
        m = re.match(r"(%[\w.]+) = (.*)", line)
        out, line = (m[1], m[2]) if m else (None, line)
        line = re.sub(r"^(tail|musttail|notail) ", "", line)
        op, _, rest = line.partition(" ")
        if op == "br":
            if rest.startswith("label"):
                to = rest.split("%")[1]
                return ("br", None, to, to)
            c, a, b = split(rest)
            return ("br", self.operand("i1", c[3:]), a.split("%")[1], b.split("%")[1])
        if op == "ret":
            if rest == "void":
                return ("ret", None)
            return ("ret", self.operand(*take_type(rest)))
        if op == "phi":
            rest = re.sub(r"^fast ", "", rest)
            kind, rest = take_type(rest)
            pairs = [p[1:-1].strip() for p in split(rest)]
            return ("phi", out, {(q := split(p))[1][1:]: self.operand(kind, q[0]) for p in pairs})
        if op == "call":
            return self.call(out, rest)
        return ("set", out, self.compute(op, rest)) if op != "store" else ("do", self.store(rest))

    def store(self, rest):
        value, pointer = split(rest)[:2]
        kind, value = take_type(value)
        value, pointer = self.operand(kind, value), self.operand(*take_type(pointer))
        if lanes(kind)[1].endswith("*"):
            raise Unsupported("stored pointer")
        def run(r, thread):
            p = pointer(r)
            if isinstance(p, list):
                p[0] = value(r)
            else:
                thread.store(p, encode(kind, value(r)))
        return run

    def compute(self, op, rest):
        rest = re.sub(r"^((nuw|nsw|exact|inbounds|fast|nnan|ninf|nsz|arcp|contract|afn|reassoc|volatile) )+", "", rest)
        if op == "alloca":
            kind = split(rest)[0]
            if kind[0] in "[%":
                size = place(kind, self.module.types)[0]
                return lambda r, t: (Memory(bytes(size), PRIVATE, "a variable"), 0)
            return lambda r, t: [None]
        if op == "load":
            kind, pointer = split(rest)[:2]
            pointer = self.operand(*take_type(pointer))
            size = size_of(kind) if lanes(kind)[0] != 3 else 3 * size_of(lanes(kind)[1])
            def run(r, t):
                p = pointer(r)
                return p[0] if isinstance(p, list) else decode(kind, t.load(p, size))
            return run
        if op == "getelementptr":
            parts = split(rest)
            types, base = self.module.types, self.operand(*take_type(parts[1]))
            at, steps, fixed = "[0 x " + parts[0] + "]", [], 0
            for part in parts[2:]:
                kind, index = take_type(part)
                if at in types:
                    offset, at = fields(at, types)[int(index)]
                    fixed += offset
                    continue
                at = re.fullmatch(r"\[\d+ x (.*)\]", at)[1]
                steps.append((place(at, types)[0], kind, self.operand(kind, index)))
            return lambda r, t: (lambda p: (p[0], p[1] + fixed + sum(
                step * signed(kind, index(r)) for step, kind, index in steps)))(base(r))
        if op == "inttoptr":        # an address the test gave: its `special` knows the memory there
            address = self.operand("i64", take_type(rest)[1].split(" to ")[0])
            return lambda r, t: t.special["inttoptr"](address(r))
        if op in ("bitcast", "zext", "sext", "trunc", "fptrunc", "fpext", "sitofp", "uitofp", "fptoui", "fptosi"):
            m = re.fullmatch(r"(.*) to (.*)", rest)
            kind, value = take_type(m[1])
            value, to = self.operand(kind, value), m[2]
            if op == "bitcast":
                if to.endswith("*"):
                    return lambda r, t: value(r)
                return lambda r, t: decode(to, encode(kind, value(r)))
            (n, a), (_, b) = lanes(kind), lanes(to)
            one = {"sext": lambda v: fit(b, signed(a, v)), "sitofp": lambda v: fit(b, signed(a, v))}.get(op, lambda v: fit(b, v))
            return lambda r, t: tuple(map(one, value(r))) if n else one(value(r))
        if op == "select":
            (ck, c), (ak, a), (bk, b) = map(take_type, split(rest))
            c, a, b = self.operand(ck, c), self.operand(ak, a), self.operand(bk, b)
            return lambda r, t: a(r) if c(r) else b(r)
        if op in ("extractelement", "insertelement", "shufflevector"):
            args = [take_type(p) for p in split(rest)]
            v = [self.operand(*a) for a in args]
            if op == "extractelement":
                return lambda r, t: v[0](r)[v[1](r)]
            if op == "insertelement":
                def put(r, t):
                    x = list(v[0](r))
                    x[v[2](r)] = v[1](r)
                    return tuple(x)
                return put
            return lambda r, t: (lambda both: tuple(both[i] for i in v[2](r)))(v[0](r) + v[1](r))
        if op in ("icmp", "fcmp"):
            rest = re.sub(r"^((fast|nnan|ninf|nsz|arcp|contract|afn|reassoc) )+", "", rest)
            how, _, rest = rest.partition(" ")
            kind, rest = take_type(rest)
            a, b = (self.operand(kind, x) for x in split(rest))
            n, s = lanes(kind)
            test = {"eq": lambda x, y: x == y, "ne": lambda x, y: x != y, "gt": lambda x, y: x > y, "ge": lambda x, y: x >= y,
                    "lt": lambda x, y: x < y, "le": lambda x, y: x <= y}[how[-2:]]
            fix = (lambda v: signed(s, v)) if op == "icmp" and how[0] == "s" else (lambda v: v)
            one = lambda x, y: int(test(fix(x), fix(y)))
            return lambda r, t: tuple(map(one, a(r), b(r))) if n else one(a(r), b(r))
        ops = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y, "and": lambda x, y: x & y,
               "or": lambda x, y: x | y, "xor": lambda x, y: x ^ y, "shl": lambda x, y: x << y, "lshr": lambda x, y: x >> y,
               "udiv": lambda x, y: x // y, "urem": lambda x, y: x % y,
               "fadd": lambda x, y: x + y, "fsub": lambda x, y: x - y, "fmul": lambda x, y: x * y, "fdiv": lambda x, y: x / y}
        if op not in ops:
            raise Unsupported(f"{op} {rest}")
        kind, rest = take_type(rest)
        a, b = (self.operand(kind, x) for x in split(rest))
        n, s = lanes(kind)
        f = ops[op]
        return lambda r, t: tuple(fit(s, f(x, y)) for x, y in zip(a(r), b(r))) if n else fit(s, f(a(r), b(r)))

    def call(self, out, rest):
        m = re.fullmatch(r"(?:fast )?(.*?) ?@([\w.]+)\((.*)\)[^()]*", rest)
        if not m:
            raise Unsupported(f"call {rest}")
        kind, name, args = m[1], m[2], split(m[3])
        args = [take_type(a) for a in args]
        args = [(k, self.operand(k, a.split()[-1] if a.startswith(("noundef", "nocapture", "nonnull")) else a)) for k, a in args]
        if name in ("air.wg.barrier", "air.simdgroup.barrier"):
            return ("barrier", name, args[0][1](None))
        return ("call", out, name, kind, args)

    def run(self, thread, values):
        """A generator: yields (barrier, flags), returns the function's value."""
        r = dict(zip(self.params, values))
        last, name = None, self.first
        while True:
            phis = {}
            for i in self.blocks[name]:
                op = i[0]
                if op == "phi":
                    phis[i[1]] = i[2][last](r)
                    continue
                if phis:
                    r.update(phis)
                    phis = {}
                if op == "set":
                    r[i[1]] = i[2](r, thread)
                elif op == "do":
                    i[1](r, thread)
                elif op == "barrier":
                    yield i[1], i[2]
                elif op == "call":
                    _, out, callee, kind, args = i
                    given = [a(r) for _, a in args]
                    if callee in self.module.functions:
                        v = yield from self.module.functions[callee].run(thread, given)
                    else:
                        v = AIR(callee, kind, [k for k, _ in args], given, thread)
                    if out:
                        r[out] = v
                elif op == "br":
                    last, name = name, i[2] if i[1] is None or i[1](r) else i[3]
                    break
                else:
                    return i[1](r) if i[1] else None


def rounded(v, top, low):
    """The integer code of a normalised value; NaN gives 0."""
    v = 0.0 if math.isnan(v) else min(max(v, low), 1.0) * top
    return math.floor(v + 0.5) if v >= 0 else math.ceil(v - 0.5)


def to_srgb(v):
    return v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def from_srgb(v):
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


# Metal's pack functions: the bits of each channel, and whether it has a sign.
PACK = {"unorm4x8": ((8,) * 4, 0), "unorm4x8.srgb": ((8,) * 4, 0), "snorm4x8": ((8,) * 4, 1), "unorm2x16": ((16,) * 2, 0),
        "snorm2x16": ((16,) * 2, 1), "unorm.rgb10a2": ((10, 10, 10, 2), 0), "unorm.rgb565": ((5, 6, 5), 0)}


def pack_value(name, v):
    word = at = 0
    for i, (bits, x) in enumerate(zip(PACK[name][0], v)):
        sign = PACK[name][1]
        if name.endswith("srgb") and i < 3:
            x = to_srgb(0.0 if math.isnan(x) else min(max(x, 0.0), 1.0))
        word |= (rounded(x, (1 << bits - sign) - 1, -1.0 if sign else 0.0) & (1 << bits) - 1) << at
        at += bits
    return word


def unpack_value(name, word):
    out = []
    for i, bits in enumerate(PACK[name][0]):
        x, sign = word & (1 << bits) - 1, PACK[name][1]
        word >>= bits
        x = max(signed(f"i{bits}", x) / ((1 << bits - 1) - 1), -1.0) if sign else x / ((1 << bits) - 1)
        out.append(from_srgb(x) if name.endswith("srgb") and i < 3 else x)
    return out


def AIR(name, kind, kinds, args, thread):
    """Apple's functions."""
    if name.startswith("air.convert."):
        (n, to), source = lanes(kind), kinds[0]
        a = lanes(source)[1]
        one = (lambda v: fit(to, signed(a, v))) if ".s." in name.split("convert", 1)[1][2:] and a[0] == "i" else (lambda v: fit(to, v))
        return tuple(map(one, args[0])) if n else one(args[0])
    packing = re.fullmatch(r"air\.(un)?pack\.([\w.]+)\.v\d(f16|f32)", name)
    if packing:
        if not packing[1]:
            return pack_value(packing[2], args[0])
        return tuple(fit(lanes(kind)[1], v) for v in unpack_value(packing[2], args[0]))
    if name.startswith("llvm.lifetime."):
        return None
    if name.startswith("llvm.memcpy."):
        return thread.store(args[0], thread.load(args[1], args[2]))
    if name == "air.fast_fmax.f32":
        return max(args)
    special = thread.special.get(name) or thread.special.get(re.sub(r"\.v?\d?[fi]\d+$", "", name))
    if special is None:
        raise Unsupported(f"@{name}")
    return special(thread, kind, *args)


class Module:
    def __init__(self, text):
        self.functions = {}
        self.types = dict(re.findall(r'^(%"[^"\n]*"|%[\w.]+) = type (\{.*\})$', text, re.M))
        for m in re.finditer(r"^define [^@\n]*@([\w.]+)\(([^\n]*)\)[^()\n]*\{\n(.*?)^\}$", text, re.M | re.S):
            self.functions[m[1]] = Function(self, split(m[2]), m[3])
        nodes = dict(re.findall(r"^!(\d+) = (?:distinct )?!\{(.*)\}$", text, re.M))
        root = re.search(r"^!air\.(?:kernel|fragment) = !\{!(\d+)\}$", text, re.M)[1]
        self.name, attributes = re.search(r"\* @([\w.]+), !\d+, !(\d+)$", nodes[root]).groups()
        self.arguments = []
        for i, n in enumerate(re.findall(r"!(\d+)", nodes[attributes])):
            text = nodes[n]
            slot = re.search(r'!"air\.location_index", i32 (\d+)', text)
            space = re.search(r'!"air\.address_space", i32 (\d+)', text)
            assert text.startswith(f"i32 {i}, "), text
            self.arguments.append((re.search(r'!"([\w.]+)"', text)[1], int(slot[1]) if slot else None,
                                   int(space[1]) if space else None))

    @property
    def main(self):
        return self.functions[self.name]

    def threadgroup(self, threads, seed=0):
        """Runs [(thread, argument values)] as one threadgroup, each phase in another order."""
        order = random.Random(seed)
        running = [(t, self.main.run(t, v)) for t, v in threads]
        everyone = [t for t, _ in threads]
        while running:
            order.shuffle(running)
            met, left = set(), []
            for t, g in running:
                try:
                    met.add(next(g))
                    left.append((t, g))
                except StopIteration:
                    pass
            if left and (len(left) != len(running) or len(met) != 1):
                raise AssertionError(f"a barrier that some threads miss: {met}, {len(left)} of {len(running)}")
            running = left
            if left:
                (what, flags), = met
                if what == "air.simdgroup.barrier":
                    raise Unsupported(what)
                share(everyone, flags)
        share(everyone, ~0)

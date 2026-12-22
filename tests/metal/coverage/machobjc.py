"""x86Sim: the Objective-C classes of one arm64 Mach-O file, and which of its methods only raise.
   objc_image(path) -> {"classes": {name: {"super", "protocols", "methods": {sel: imp}}},
                        "categories": [{"class", "name", "protocols", "methods"}], "protocols": {name: [parents]}}
   raising(path, imps=None) -> {(class, sel): "raises" | "guarded"}
objc_image reads a file that is not in a shared cache: the runtime's MTLSimDriver and MetalSerializer. Pointers go
through LC_DYLD_CHAINED_FIXUPS (DYLD_CHAINED_PTR_64 and _64_OFFSET), so a superclass bound to another image, or a
class bound to its own image's export (which ipsw's class-dump leaves empty), is reported by name.
raising() finds the methods that call -doesNotRecognizeSelector: (Metal's abstract _MTL* methods, which a driver must
override): "raises" when that is the method's only call, "guarded" when it also calls something else (it raises on
some path). Without imps it takes the file's "-[Class sel]" symbols: a framework x86sim extracts from the cache
(tools/launcher/core/src/cachefw.rs) keeps them."""
import struct

LC_SEGMENT_64, LC_SYMTAB, LC_DYLD_CHAINED_FIXUPS = 0x19, 0x2, 0x80000034
CPU_TYPE_ARM64 = 0x0100000C
DNR = "doesNotRecognizeSelector:"


class MachO:
    def __init__(self, path):
        with open(path, "rb") as f:
            data = f.read()
        base = 0
        if struct.unpack_from(">I", data, 0)[0] == 0xCAFEBABE:  # fat: the arm64 slice
            n = struct.unpack_from(">I", data, 4)[0]
            for i in range(n):
                cpu, _, off, _, _ = struct.unpack_from(">iiIII", data, 8 + 20 * i)
                if cpu == CPU_TYPE_ARM64:
                    base = off
                    break
            else:
                raise ValueError(f"{path}: no arm64 slice")
        self.d, self.base = data, base
        magic, cpu, _, _, ncmds, _, _, _ = struct.unpack_from("<IiiIIIII", data, base)
        if magic != 0xFEEDFACF or cpu != CPU_TYPE_ARM64:
            raise ValueError(f"{path}: not an arm64 Mach-O")
        self.segs, self.sects = [], {}
        self.fixups = self.symtab = None
        off = base + 32
        for _ in range(ncmds):
            cmd, size = struct.unpack_from("<II", data, off)
            if cmd == LC_SEGMENT_64:
                segname = data[off + 8:off + 24].split(b"\0")[0].decode()
                vmaddr, vmsize, fileoff, filesize, _, _, nsects, _ = struct.unpack_from("<QQQQiiII", data, off + 24)
                self.segs.append((segname, vmaddr, vmsize, fileoff, filesize))
                for s in range(nsects):
                    so = off + 72 + 80 * s
                    sect = data[so:so + 16].split(b"\0")[0].decode()
                    addr, ssize = struct.unpack_from("<QQ", data, so + 32)
                    self.sects[(segname, sect)] = (addr, ssize)
            elif cmd == LC_DYLD_CHAINED_FIXUPS:
                self.fixups = struct.unpack_from("<II", data, off + 8)
            elif cmd == LC_SYMTAB:
                self.symtab = struct.unpack_from("<IIII", data, off + 8)
            off += size
        self.text_base = next(s[1] for s in self.segs if s[0] == "__TEXT")
        self._imports()
        self._symbols()

    def _imports(self):
        """the chained fixups' pointer format and import names"""
        self.ptr_format, self.imports = None, []
        if not self.fixups:
            return
        d, b = self.d, self.base + self.fixups[0]
        _, starts, imports, symbols, count, ifmt, _ = struct.unpack_from("<IIIIIII", d, b)
        for i in range(struct.unpack_from("<I", d, b + starts)[0]):
            so = struct.unpack_from("<I", d, b + starts + 4 + 4 * i)[0]
            if so:
                self.ptr_format = struct.unpack_from("<H", d, b + starts + so + 6)[0]
                break
        for i in range(count):
            if ifmt in (1, 2):
                name_off = struct.unpack_from("<I", d, b + imports + (4 if ifmt == 1 else 8) * i)[0] >> 9
            elif ifmt == 3:
                name_off = struct.unpack_from("<Q", d, b + imports + 16 * i)[0] >> 32
            else:
                raise ValueError(f"chained import format {ifmt}")
            self.imports.append(self._cstr_at(b + symbols + name_off))

    def _symbols(self):
        """defined section symbols, external and local: name -> address"""
        self.syms = {}
        if not self.symtab:
            return
        symoff, nsyms, stroff, _ = self.symtab
        for i in range(nsyms):
            strx, ntype, _, _, value = struct.unpack_from("<IBBHQ", self.d, self.base + symoff + 16 * i)
            if ntype & 0xE0 == 0 and ntype & 0x0E == 0x0E:  # N_SECT, not a debugging entry
                self.syms[self._cstr_at(self.base + stroff + strx)] = value

    def _cstr_at(self, off):
        return self.d[off:self.d.index(b"\0", off)].decode("utf-8", "replace")

    def fileoff(self, vmaddr):
        for _, va, vs, fo, fs in self.segs:
            if va <= vmaddr < va + vs and vmaddr - va < fs:
                return self.base + fo + (vmaddr - va)
        raise ValueError(f"address {vmaddr:#x} is not in the file")

    def u32(self, a):
        return struct.unpack_from("<I", self.d, self.fileoff(a))[0]

    def i32(self, a):
        return struct.unpack_from("<i", self.d, self.fileoff(a))[0]

    def ptr(self, a):
        """(address, None) for a rebase, (None, symbol) for a bind to another image, (0, None) for null"""
        v = struct.unpack_from("<Q", self.d, self.fileoff(a))[0]
        if v == 0:
            return 0, None
        if self.ptr_format is None:  # no chained fixups: the file holds the unslid address
            return v, None
        if self.ptr_format not in (2, 6):
            raise ValueError(f"chained pointer format {self.ptr_format}")
        if v >> 63:
            sym = self.imports[v & 0xFFFFFF]
            if sym in self.syms:  # a bind to this image's own export
                return self.syms[sym], None
            return None, sym
        target = v & 0xFFFFFFFFF
        if self.ptr_format == 6:
            return self.text_base + target, None
        return target | (((v >> 36) & 0xFF) << 56), None

    def cstr(self, a):
        return self._cstr_at(self.fileoff(a))

    def section(self, sect):
        for seg in ("__DATA_CONST", "__DATA", "__DATA_DIRTY", "__TEXT"):
            if (seg, sect) in self.sects:
                return self.sects[(seg, sect)]
        return None

    def section_ptrs(self, sect):
        s = self.section(sect)
        return [s[0] + 8 * i for i in range(s[1] // 8)] if s else []


def _sym_name(sym, prefix):
    s = sym[1:] if sym.startswith("_") else sym
    return s[len(prefix):] if s.startswith(prefix) else s


class _Reader:
    def __init__(self, m):
        self.m = m

    def methods(self, a):
        """{name: imp} of a method_list_t"""
        m, out = self.m, {}
        if not a:
            return out
        flags, count = m.u32(a), m.u32(a + 4)
        if flags & 0x80000000:  # relative method list: name is an offset to a selector reference
            if flags & 0x40000000:
                raise ValueError("selector offsets (an image in a shared cache)")
            for i in range(count):
                e = a + 8 + 12 * i
                sa, _ = m.ptr(e + m.i32(e))
                out[m.cstr(sa)] = e + 8 + m.i32(e + 8)
        else:
            size = flags & 0xFFFC
            for i in range(count):
                na, _ = m.ptr(a + 8 + size * i)
                ia, _ = m.ptr(a + 8 + size * i + 16)
                out[m.cstr(na)] = ia
        return out

    def protocol(self, a):
        return self.m.cstr(self.m.ptr(a + 8)[0])

    def protocol_list(self, a):
        m = self.m
        if not a:
            return []
        out = []
        for i in range(struct.unpack_from("<Q", m.d, m.fileoff(a))[0]):
            pa, sym = m.ptr(a + 8 + 8 * i)
            out.append(_sym_name(sym, "_OBJC_PROTOCOL_$_") if sym else self.protocol(pa))
        return out

    def ro(self, a):
        return self.m.ptr(a + 32)[0] & ~7  # class_rw_t bits: Swift and fast flags

    def class_name(self, a):
        return self.m.cstr(self.m.ptr(self.ro(a) + 24)[0])

    def cls(self, a):
        m = self.m
        sa, ssym = m.ptr(a + 8)
        sup = _sym_name(ssym, "OBJC_CLASS_$_") if ssym else (self.class_name(sa) if sa else None)
        ro = self.ro(a)
        return self.class_name(a), {"super": sup, "protocols": self.protocol_list(m.ptr(ro + 40)[0]),
                                    "methods": self.methods(m.ptr(ro + 32)[0])}


def objc_image(path):
    m = MachO(path)
    r = _Reader(m)
    classes, cats, protos = {}, [], {}
    for p in m.section_ptrs("__objc_classlist"):
        ca, sym = m.ptr(p)
        if sym:  # defined in another image
            continue
        name, c = r.cls(ca)
        classes[name] = c
    for p in m.section_ptrs("__objc_catlist"):
        ca, _ = m.ptr(p)
        ka, ksym = m.ptr(ca + 8)
        cats.append({"class": _sym_name(ksym, "OBJC_CLASS_$_") if ksym else r.class_name(ka),
                     "name": m.cstr(m.ptr(ca)[0]), "protocols": r.protocol_list(m.ptr(ca + 32)[0]),
                     "methods": r.methods(m.ptr(ca + 16)[0])})
    for p in m.section_ptrs("__objc_protolist"):
        pa, sym = m.ptr(p)
        if not sym:
            protos[r.protocol(pa)] = r.protocol_list(m.ptr(pa + 16)[0])
    return {"classes": classes, "categories": cats, "protocols": protos}


# ---------------------------------------------------------------------------------------------------------------------
# Methods that raise

def _sext(v, bits):
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def _adrp(insn, pc):
    if insn & 0x9F000000 != 0x90000000:
        return None
    imm = _sext((((insn >> 5) & 0x7FFFF) << 2) | ((insn >> 29) & 3), 21) << 12
    return insn & 0x1F, (pc & ~0xFFF) + imm


def _ldr64(insn):
    """ldr xt, [xn, #imm]: (t, n, imm)"""
    if insn & 0xFFC00000 != 0xF9400000:
        return None
    return insn & 0x1F, (insn >> 5) & 0x1F, ((insn >> 10) & 0xFFF) * 8


def _dnr_refs(m):
    """the addresses of objc stubs that send -doesNotRecognizeSelector:, and of its selector references"""
    stubs = {a for n, a in m.syms.items() if n == "_objc_msgSend$" + DNR}
    selrefs = set()
    for p in m.section_ptrs("__objc_selrefs"):
        try:
            sa, _ = m.ptr(p)
            if sa and m.cstr(sa) == DNR:
                selrefs.add(p)
        except ValueError:  # an extracted cache image keeps its selector names in the cache
            break
    s = m.section("__objc_stubs")
    if s and selrefs and not stubs:  # stubs without symbols: adrp x1, ldr x1 of the selector reference
        for a in range(s[0], s[0] + s[1] - 4, 4):
            r = _adrp(m.u32(a), a)
            ld = _ldr64(m.u32(a + 4)) if r and r[0] == 1 else None
            if ld and ld[0] == 1 and ld[1] == 1 and r[1] + ld[2] in selrefs:
                stubs.add(a)
    return stubs, selrefs


def _add_imm(insn):
    """add xd, xn, #imm: (d, n, imm)"""
    if insn & 0xFF800000 != 0x91000000:
        return None
    return insn & 0x1F, (insn >> 5) & 0x1F, ((insn >> 10) & 0xFFF) << (12 if (insn >> 22) & 1 else 0)


def class_refs(m, classes, funcs):
    """{class: {function name}}: the functions of `funcs` ({name: address}) whose code loads one of `classes`
    (adrp + ldr of its GOT slot or class reference, or adrp + add of the class itself)"""
    want = {}
    for c in classes:
        a = m.syms.get("_OBJC_CLASS_$_" + c)
        if a is None:  # a class of this image without a symbol: its address from the class list
            r = _Reader(m)
            for p in m.section_ptrs("__objc_classlist"):
                ca, sym = m.ptr(p)
                if not sym and r.class_name(ca) == c:
                    a = ca
        if a is not None:
            want[a] = c
    for sect in ("__got", "__objc_classrefs"):
        for p in m.section_ptrs(sect):
            v, sym = m.ptr(p)
            if sym:
                c = _sym_name(sym, "OBJC_CLASS_$_")
                if c in classes:
                    want[p] = c
            elif v in want:
                want[p] = want[v]
    import bisect
    starts = sorted(set(funcs.values()))
    names = {}
    for n, a in funcs.items():
        names.setdefault(a, n)
    s = m.section("__text")
    out, regs = {}, {}
    for pc in range(s[0], s[0] + s[1], 4):
        insn = m.u32(pc)
        r = _adrp(insn, pc)
        if r:
            regs[r[0]] = r[1]
            continue
        hit = None
        ld = _ldr64(insn) or _add_imm(insn)
        if ld and ld[1] in regs:
            hit = regs[ld[1]] + ld[2]
        if hit in want:
            i = bisect.bisect_right(starts, pc) - 1
            if i >= 0:
                out.setdefault(want[hit], set()).add(names[starts[i]])
    return out


def objc_stub_sels(m):
    """{address of an objc_msgSend stub: the selector it sends}: from the stubs' symbols, else by decoding
    __objc_stubs (adrp x1; ldr x1, [x1, #selref])"""
    out = {a: n[len("_objc_msgSend$"):] for n, a in m.syms.items() if n.startswith("_objc_msgSend$")}
    s = m.section("__objc_stubs")
    if out or not s:
        return out
    for a in range(s[0], s[0] + s[1] - 4, 4):
        r = _adrp(m.u32(a), a)
        ld = _ldr64(m.u32(a + 4)) if r and r[0] == 1 else None
        if ld and ld[0] == 1 and ld[1] == 1:
            try:
                sa, _ = m.ptr(r[1] + ld[2])
                out[a] = m.cstr(sa)
            except (ValueError, IndexError, TypeError):
                pass
    return out


def thin(m, a, sels, n=8):
    """what a short method body does, if it is one of the simple forms a feature query takes:
    ("const", v): returns v; ("send", recv, sel, x2): tail-sends sel to recv ("self", or ("ivar", offset) with offset
    None when it is read from the ivar offset variable) with x2 as its argument (None: untouched); else None"""
    recv, x2, x0, regs = "self", None, None, {}
    for pc in range(a, a + 4 * n, 4):
        insn = m.u32(pc)
        if insn & 0x7F800000 == 0x52800000:  # movz w/x
            v = ((insn >> 5) & 0xFFFF) << (16 * ((insn >> 21) & 3))
            if insn & 0x1F == 0:
                x0 = v
            elif insn & 0x1F == 2:
                x2 = v
            else:
                return None
            continue
        if insn == 0xD65F03C0:  # ret
            return ("const", x0) if x0 is not None else None
        r = _adrp(insn, pc)
        if r:
            regs[r[0]] = r[1]
            continue
        ld = _ldr64(insn)
        if ld and ld[0] == 0 and ld[1] == 0:  # ldr x0, [x0, #off]
            recv = ("ivar", ld[2])
            continue
        if insn & 0xFFC00000 == 0xB9800000 and (insn >> 5) & 0x1F in regs:  # ldrsw xt, [xn, #off]: an ivar offset
            regs[insn & 0x1F] = None
            continue
        if insn & 0xFFE0FC00 == 0xF8606800 and insn & 0x3FF == 0:  # ldr x0, [x0, xm]
            recv = ("ivar", None)
            continue
        if insn & 0xFC000000 == 0x14000000:  # b
            t = pc + _sext(insn & 0x3FFFFFF, 26) * 4
            return ("send", recv, sels[t], x2) if t in sels else None
        return None
    return None


def conjunction(m, a, sels, n=24):
    """a query that is the conjunction of other queries of self: each sent in turn, NO at once on a zero answer
    (cbz to "mov w0, #0"), the last one tail-sent: ("and", [sel, ...]); else None"""
    parts, pending = [], False
    for pc in range(a, a + 4 * n, 4):
        insn = m.u32(pc)
        if (insn & 0x7FC00000 in (0x29800000, 0x29000000, 0x28C00000, 0x29400000)  # stp/ldp (pre, offset, post)
                or insn & 0xFF8003FF == 0x910003FD  # add x29, sp, #imm
                or insn & 0xFFE0FFE0 == 0xAA0003E0):  # mov xd, xm
            continue
        if insn & 0xFC000000 in (0x94000000, 0x14000000) and not pending:
            t = pc + _sext(insn & 0x3FFFFFF, 26) * 4
            if t not in sels:
                return None
            parts.append(sels[t])
            if insn & 0xFC000000 == 0x14000000:  # the tail send: the last one
                return ("and", parts) if len(parts) > 1 else None
            pending = True
            continue
        if insn & 0x7F00001F == 0x34000000 and pending:  # cbz w0/x0: NO when that answer is zero
            t = pc + _sext((insn >> 5) & 0x7FFFF, 19) * 4
            if m.u32(t) & 0x7FFFFFFF != 0x52800000:  # mov w0, #0 / mov x0, #0
                return None
            pending = False
            continue
        return None
    return None


FAILURES = ("_MTLReportFailure", "___assert_rtn", "_abort")
# Metal's validation: messages pushed on a message context, which ends in an NSError or an abort
VALIDATION = ("__MTLMessageContextPush_",)


def validators(m, want):
    """{sel: {function}}: the functions that send one of the selectors `want` and also push a validation message or
    report a failure (by their symbols: an image with a symbol table)"""
    import bisect
    sels = objc_stub_sels(m)
    stubs = {a: s for a, s in sels.items() if s in want}
    push = {m.syms[n] for n in VALIDATION + FAILURES if n in m.syms}
    starts = sorted(set(m.syms.values()))
    names = {}
    for n, a in m.syms.items():
        names.setdefault(a, n)
    s = m.section("__text")
    sends, pushes = {}, set()
    for pc in range(s[0], s[0] + s[1], 4):
        insn = m.u32(pc)
        if insn & 0xFC000000 in (0x94000000, 0x14000000):
            t = pc + _sext(insn & 0x3FFFFFF, 26) * 4
            if t in stubs or t in push:
                i = bisect.bisect_right(starts, pc) - 1
                f = names[starts[i]] if i >= 0 else None
                if t in push:
                    pushes.add(f)
                else:
                    sends.setdefault(stubs[t], set()).add(f)
    return {sel: {f for f in fs if f in pushes} for sel, fs in sends.items()}


def stub_targets(m):
    """{stub address: imported symbol} of __stubs (adrp x16; ldr x16, [x16, #off]; br x16)"""
    out = {}
    s = m.section("__stubs")
    if not s:
        return out
    for a in range(s[0], s[0] + s[1] - 8, 4):
        r = _adrp(m.u32(a), a)
        ld = _ldr64(m.u32(a + 4)) if r and r[0] == 16 else None
        if ld and ld[0] == 16 and ld[1] == 16 and m.u32(a + 8) == 0xD61F0200:  # br x16
            try:
                _, sym = m.ptr(r[1] + ld[2])
            except ValueError:
                continue
            if sym:
                out[a] = sym
    return out


def string_at(m, a):
    """the C string at a, or the one a constant CFString/NSString at a holds"""
    for seg in ("__DATA_CONST", "__DATA"):
        s = m.sects.get((seg, "__cfstring"))
        if s and s[0] <= a < s[0] + s[1]:
            sa, _ = m.ptr(a + 16)
            return m.cstr(sa) if sa else None
    try:
        return m.cstr(a)
    except (ValueError, IndexError):
        return None


def _imps_of(m, imps):
    if imps is None:
        imps = {}
        for n, a in m.syms.items():
            if n.startswith("-[") and n.endswith("]") and " " in n:
                cls, sel = n[2:-1].split(" ", 1)
                imps[(cls.split("(")[0], sel)] = a
    return imps


def _bounds(m, imps):
    import bisect
    starts = sorted(set(imps.values()) | {a for n, a in m.syms.items() if not n.startswith("_objc_msgSend$")})

    def end(a):
        i = bisect.bisect_right(starts, a)
        return min(starts[i] if i < len(starts) else a + 0x1000, a + 0x1000)
    return end


def failing(path, imps=None):
    """{(class, sel): (always, message)}: the methods that call MTLReportFailure (or __assert_rtn, abort), whether
    they always do (no branch or other call before it) and the failure's message (MTLReportFailure's format)"""
    m = MachO(path)
    imps = _imps_of(m, imps)
    fails = {a for a, s in stub_targets(m).items() if s in FAILURES} | {m.syms[s] for s in FAILURES if s in m.syms}
    if not fails:
        return {}
    end = _bounds(m, imps)
    out = {}
    for key, a in imps.items():
        e, regs, cond, called = end(a), {}, False, False
        for pc in range(a, e, 4):
            try:
                insn = m.u32(pc)
            except ValueError:
                break
            r = _adrp(insn, pc)
            if r:
                regs[r[0]] = r[1]
                continue
            ad = _add_imm(insn)
            if ad and ad[1] in regs:
                regs[ad[0]] = regs[ad[1]] + ad[2]
                continue
            if (insn & 0xFF000010 == 0x54000000 or insn & 0x7E000000 == 0x34000000  # b.cond, cbz/cbnz
                    or insn & 0x7E000000 == 0x36000000):  # tbz/tbnz
                cond = True
                continue
            if insn & 0x7C000000 == 0x14000000:  # b / bl
                t = pc + _sext(insn & 0x3FFFFFF, 26) * 4
                if a <= t < e:
                    cond = True  # a jump within the method: count it as a path
                    continue
                if t in fails:
                    msg = string_at(m, regs[3]) if 3 in regs else None
                    always = not cond and not called
                    prev = out.get(key)
                    if not prev or (always and not prev[0]):
                        out[key] = (always, msg)
                    if always:
                        break
                else:
                    called = True
                    if insn & 0xFC000000 == 0x14000000:  # a tail call: the method ends here unless a branch skipped it
                        if not cond:
                            break
    return out


def raising(path, imps=None):
    m = MachO(path)
    imps = _imps_of(m, imps)
    stubs, selrefs = _dnr_refs(m)
    if not stubs and not selrefs:
        return {}
    starts = sorted(set(imps.values()) | {a for n, a in m.syms.items() if not n.startswith("_objc_msgSend$")})
    import bisect
    out = {}
    for key, a in imps.items():
        i = bisect.bisect_right(starts, a)
        end = min(starts[i] if i < len(starts) else a + 0x1000, a + 0x1000)
        calls, dnr, regs = set(), False, {}
        for pc in range(a, end, 4):
            try:
                insn = m.u32(pc)
            except ValueError:
                break
            if insn & 0x7C000000 == 0x14000000:  # b / bl
                t = pc + _sext(insn & 0x3FFFFFF, 26) * 4
                if a <= t < end:
                    continue
                if t in stubs:
                    dnr = True
                else:
                    calls.add(t)
                continue
            r = _adrp(insn, pc)
            if r:
                regs[r[0]] = r[1]
                continue
            ld = _ldr64(insn)
            if ld and ld[1] in regs and regs[ld[1]] + ld[2] in selrefs:
                dnr = True
        if dnr:
            out[key] = "raises" if not calls or (not stubs and len(calls) == 1) else "guarded"
    return out

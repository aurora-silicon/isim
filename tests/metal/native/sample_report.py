#!/usr/bin/env python3
"""Symbolize and summarize mtlvk's built-in CPU samples (MTLVK_SAMPLE=<file>).

usage: sample_report.py SAMPLES [--bin NAME=PATH ...] [--top N] [--only TEXT ...] [--exclude TEXT ...] [--per-draw NS]

SAMPLES holds `s <tid> <pc> <lr> <return addresses...>` lines (hex) and the process's
/proc/self/maps between `maps-begin` and `maps-end`. Each address is mapped to the file
it was loaded from and to that file's ELF virtual address. Files named with --bin
(by basename, e.g. mtlvk=/path/to/unstripped/mtlvk) are symbolized with llvm-symbolizer
(or addr2line); others are reported by file only.

Prints self time by file, self time by function, and inclusive time by function
(a function counts once per sample however often it is on the stack), and self time by layer: Borealis, the loader,
the metal2vulkan runtime and mtlvk, by the source files of symbolized frames (libc, std and crates count for their
nearest caller among them); --per-draw NS turns those into ns per draw.
--only keeps the samples with a frame whose name contains TEXT, --exclude drops them
(e.g. --only cb_commit --exclude write_fmt: the wire handler without its logging);
percentages are of the samples kept, and the header says how many were dropped.
"""
import argparse
import bisect
import collections
import os
import shutil
import struct
import subprocess
import sys


def parse(lines):
    samples, maps, cur = [], [], None
    for line in lines:
        line = line.rstrip("\n")
        if line == "maps-begin":
            cur = []
            continue
        if line == "maps-end":
            maps = cur or maps
            cur = None
            continue
        if cur is not None:
            cur.append(line)
            continue
        if line.startswith("s "):
            words = line.split()[1:]
            if len(words) >= 3:
                tid = int(words[0], 16)
                pc, lr = int(words[1], 16), int(words[2], 16)
                rets = [int(w, 16) for w in words[3:]]
                samples.append((tid, pc, lr, rets))
    return samples, maps


class Maps:
    def __init__(self, lines):
        regions = []
        for line in lines:
            parts = line.split(None, 5)
            if len(parts) < 6 or not parts[5].startswith("/"):
                continue
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            regions.append((lo, hi, int(parts[2], 16), parts[5].strip()))
        regions.sort()
        self.regions = regions
        self.starts = [r[0] for r in regions]

    def find(self, addr):
        """(path, file offset) for addr, or None."""
        i = bisect.bisect_right(self.starts, addr) - 1
        if i < 0:
            return None
        lo, hi, off, path = self.regions[i]
        if addr >= hi:
            return None
        return path, addr - lo + off


def load_segments(path):
    """PT_LOAD (offset, vaddr, filesz) of a 64-bit little-endian ELF, or [] if unreadable."""
    try:
        with open(path, "rb") as f:
            head = f.read(64)
            if head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
                return []
            phoff, = struct.unpack_from("<Q", head, 32)
            phentsize, phnum = struct.unpack_from("<HH", head, 54)
            f.seek(phoff)
            table = f.read(phentsize * phnum)
    except OSError:
        return []
    segs = []
    for i in range(phnum):
        p_type, _, p_offset, p_vaddr, _, p_filesz = struct.unpack_from("<IIQQQQ", table, i * phentsize)
        if p_type == 1:
            segs.append((p_offset, p_vaddr, p_filesz))
    return segs


def to_vaddr(segs, file_off):
    for off, vaddr, size in segs:
        if off <= file_off < off + size:
            return file_off - off + vaddr
    return file_off


def nm_table(path):
    """Sorted [(vaddr, name)] of the code symbols in path's symbol table (for files without DWARF)."""
    tool = shutil.which("nm")
    if not tool:
        return []
    out = subprocess.run([tool, "-n", "-C", "--defined-only", path], capture_output=True, text=True).stdout
    table = []
    for line in out.split("\n"):
        parts = line.split(None, 2)
        # skip the ARM mapping symbols ($x, $d) that mark code and data, not functions
        if len(parts) == 3 and parts[1] in "tTwWiI" and not parts[2].startswith("$"):
            table.append((int(parts[0], 16), parts[2]))
    return table


def nearest(table, vaddr):
    i = bisect.bisect_right(table, (vaddr, chr(0x10FFFF))) - 1
    return table[i][1] if i >= 0 else None


def symbolize(path, vaddrs, files=None):
    """{vaddr: function name} for one file; `files` gets {vaddr: source file} where line tables give one."""
    vaddrs = sorted(set(vaddrs))
    names = {}
    if not vaddrs:
        return names
    names = symbolize_debug(path, vaddrs, files)
    if any(names.get(a, "??") == "??" for a in vaddrs):
        # no line tables (a driver built without -g): the nearest symbol below the address
        table = nm_table(path)
        for a in vaddrs:
            if names.get(a, "??") == "??":
                names[a] = nearest(table, a) or "??"
    return names


def symbolize_debug(path, vaddrs, files=None):
    names = {}
    tool = shutil.which("llvm-symbolizer")
    if tool:
        cmd = [tool, "--obj=" + path, "--functions=short", "--demangle", "--no-inlines", "--output-style=GNU"]
        out = subprocess.run(cmd, input="\n".join(hex(a) for a in vaddrs), capture_output=True, text=True).stdout.split("\n")
        # GNU style: function line then file:line for each address
        for i, a in enumerate(vaddrs):
            if 2 * i < len(out):
                names[a] = out[2 * i].strip() or "??"
            if files is not None and 2 * i + 1 < len(out) and not out[2 * i + 1].startswith("??"):
                files[a] = out[2 * i + 1].rpartition(":")[0]
        return names
    tool = shutil.which("aarch64-linux-gnu-addr2line") or shutil.which("addr2line")
    if tool:
        out = subprocess.run([tool, "-f", "-C", "-e", path] + [hex(a) for a in vaddrs], capture_output=True, text=True).stdout.split("\n")
        for i, a in enumerate(vaddrs):
            if 2 * i < len(out):
                names[a] = out[2 * i].strip() or "??"
    return names


# The API path's layers, by who owns their code: Borealis (the driver), the Vulkan loader, the metal2vulkan runtime, and
# mtlvk itself (wire decode, object maps). A frame of anything else (libc, the Rust standard library or a crate, an
# unknown file) counts for the nearest caller that is one of them; kernel time shows up at its syscall's caller.
LAYERS = ("borealis", "loader", "runtime", "mtlvk")


def layer_of(base, source):
    """The layer of a frame in file `base` whose source file is `source` (None where unknown), or None."""
    if base == "libvulkan_aurora.so":
        return "borealis"
    if base.startswith("libvulkan.so"):
        return "loader"
    if source:
        if "/metal2vulkan" in source:
            return "runtime"
        if "/mtlvk/" in source:
            return "mtlvk"
    return None


def short(name, width=110):
    return name if len(name) <= width else name[: width - 3] + "..."


def report(samples, maps, bins, top=40, out=sys.stdout, only=(), exclude=(), per_draw=None):
    m = Maps(maps)
    segs = {}
    want = collections.defaultdict(set)
    resolved = {}
    sources = {}

    def place(addr, is_return):
        # a return address points after the call: look up the call itself
        a = addr - 4 if is_return and addr >= 4 else addr
        hit = m.find(a)
        if not hit:
            return ("[unknown]", None)
        path, off = hit
        base = os.path.basename(path)
        if base in bins:
            if base not in segs:
                segs[base] = load_segments(bins[base])
            va = to_vaddr(segs[base], off)
            want[base].add(va)
            return (base, va)
        return (base, None)

    placed = []
    for tid, pc, lr, rets in samples:
        stack = [place(pc, False)] + [place(r, True) for r in rets]
        placed.append(stack)
    for base, vas in want.items():
        files = {}
        names = symbolize(bins[base], vas, files)
        for va, name in names.items():
            resolved[(base, va)] = name
        for va, source in files.items():
            sources[(base, va)] = source

    def name(loc):
        base, va = loc
        if va is None:
            return f"[{base}]"
        return f"{resolved.get((base, va), hex(va))} [{base}]"

    total = len(placed)
    if only or exclude:
        def keep(stack):
            names = [name(loc) for loc in stack]
            if only and not all(any(t in x for x in names) for t in only):
                return False
            return not any(t in x for t in exclude for x in names)

        placed = [stack for stack in placed if keep(stack)]
    n = len(placed)
    if not n:
        print(f"0 of {total} samples kept", file=out)
        return collections.Counter(), collections.Counter(), collections.Counter()
    by_file = collections.Counter(stack[0][0] for stack in placed)

    def layer(stack):
        for base, va in stack:
            found = layer_of(base, sources.get((base, va)))
            if found:
                return found
        return "other"

    by_layer = collections.Counter(layer(stack) for stack in placed)
    by_self = collections.Counter(name(stack[0]) for stack in placed)
    by_incl = collections.Counter()
    for stack in placed:
        by_incl.update(set(name(loc) for loc in stack))
    print(f"{n} samples" + (f" (of {total}; {total - n} dropped by --only/--exclude)" if n != total else ""), file=out)
    print("\nself by layer" + (f" (ns/draw of {per_draw:g})" if per_draw else "") + ":", file=out)
    for k in LAYERS + ("other",):
        v = by_layer[k]
        print(f"  {100 * v / n:6.2f}%  {k:<8}" + (f" {per_draw * v / n:6.0f} ns/draw" if per_draw else ""), file=out)
    print("\nself by file:", file=out)
    for k, v in by_file.most_common(top):
        print(f"  {100 * v / n:6.2f}%  {k}", file=out)
    print("\nself by function:", file=out)
    for k, v in by_self.most_common(top):
        print(f"  {100 * v / n:6.2f}%  {short(k)}", file=out)
    print("\ninclusive by function:", file=out)
    for k, v in by_incl.most_common(top):
        print(f"  {100 * v / n:6.2f}%  {short(k)}", file=out)
    return by_file, by_self, by_incl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples")
    ap.add_argument("--bin", action="append", default=[], help="NAME=PATH of an unstripped file to symbolize")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--only", action="append", default=[], help="keep samples with a frame name containing TEXT (all given must match)")
    ap.add_argument("--exclude", action="append", default=[], help="drop samples with a frame name containing TEXT")
    ap.add_argument("--per-draw", type=float, help="the kept samples' CPU ns per draw, to split by layer")
    args = ap.parse_args()
    bins = {}
    for b in args.bin:
        k, _, v = b.partition("=")
        bins[k] = v
    with open(args.samples) as f:
        samples, maps = parse(f)
    if not maps:
        sys.exit("no maps in the sample file")
    report(samples, maps, bins, args.top, only=args.only, exclude=args.exclude, per_draw=args.per_draw)


if __name__ == "__main__":
    main()

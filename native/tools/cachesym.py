#!/usr/bin/env python3
# cachesym.py <cache_main_file> <addr>... : find the image (and nearest exported/symtab symbol) for unslid cache addresses
import struct, sys, os, glob

def u32(b, o): return struct.unpack_from('<I', b, o)[0]
def u64(b, o): return struct.unpack_from('<Q', b, o)[0]

main = sys.argv[1]
addrs = [int(a, 16) for a in sys.argv[2:]]
files = [main] + sorted(glob.glob(main + '.[0-9]*'))
maps = []  # (addr, size, fileoff, path)
for f in files:
    with open(f, 'rb') as fh:
        h = fh.read(0x1000)
    mo, mc = u32(h, 16), u32(h, 20)
    for i in range(mc):
        a, s, off = struct.unpack_from('<QQQ', h, mo + 32 * i)
        maps.append((a, s, off, f))
fh_main = open(main, 'rb')
h = fh_main.read(0x400)
io, ic = u32(h, 0x1c0), u32(h, 0x1c4)
if ic == 0:
    io, ic = u32(h, 24), u32(h, 28)
fh_main.seek(io)
ib = fh_main.read(32 * ic)
imgs = []
for i in range(ic):
    a, mt, ino, po = struct.unpack_from('<QQQI', ib, 32 * i)
    fh_main.seek(po)
    p = fh_main.read(512).split(b'\0')[0].decode()
    imgs.append((a, p))
imgs.sort()

def read_va(va, n):
    for a, s, off, f in maps:
        if a <= va < a + s:
            with open(f, 'rb') as fh:
                fh.seek(off + va - a)
                return fh.read(n)
    return None

def syms_for(base):
    # parse LC_SYMTAB of the image (cache images keep exported + some local syms in the shared LINKEDIT)
    hdr = read_va(base, 0x8000)
    ncmds = u32(hdr, 16)
    o = 32
    text_va = None; le_va = le_off = None; symoff = nsyms = stroff = None
    for _ in range(ncmds):
        cmd, sz = u32(hdr, o), u32(hdr, o + 4)
        if cmd == 0x19:
            name = hdr[o + 8:o + 24].split(b'\0')[0]
            va, vs, fo = u64(hdr, o + 24), u64(hdr, o + 32), u64(hdr, o + 40)
            if name == b'__TEXT': text_va = va
            if name == b'__LINKEDIT': le_va, le_off = va, fo
        elif cmd == 2:
            symoff, nsyms, stroff = u32(hdr, o + 8), u32(hdr, o + 12), u32(hdr, o + 16)
        o += sz
    out = []
    if symoff is None: return out
    symva = le_va + symoff - le_off
    strva = le_va + stroff - le_off
    st = read_va(symva, nsyms * 16)
    for i in range(nsyms):
        sx, ty, sect, desc, val = struct.unpack_from('<IBBHQ', st, i * 16)
        if ty & 0xe0 or not sect or not val: continue
        out.append((val, sx))
    out.sort()
    return out, strva

for a in addrs:
    img = None
    for b, p in imgs:
        if b <= a: img = (b, p)
        else: break
    if not img:
        print(hex(a), '?'); continue
    res = syms_for(img[0])
    best = None
    if res:
        syms, strva = res
        for v, sx in syms:
            if v <= a: best = (v, sx)
            else: break
    name = '?'
    if best:
        name = read_va(strva + best[1], 256).split(b'\0')[0].decode(errors='replace') + '+0x%x' % (a - best[0])
    print('%s %s+0x%x %s' % (hex(a), os.path.basename(img[1]), a - img[0], name))

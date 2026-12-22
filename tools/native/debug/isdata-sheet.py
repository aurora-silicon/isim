#!/usr/bin/env python3
"""isdata-sheet.py STORE_DIR OUT.png: a contact sheet of an iconservices icon store's bitmaps, to look at what a
device or golden will show without booting it (docs/native/GOLDEN.md "Icon store"). STORE_DIR is
data/Containers/Shared/SystemGroup/*/Library/Caches/com.apple.IconsCache/<uuid>.
An .isdata is a 48-byte header (u32 9, u32 pixel bytes, u32 0, u32 scale, 6 f32 sizes in points, u8 flags[2], u8 bits per
pixel (64: RGBA16F, 32: 8-bit RGBA), ...) then the pixels, rows top first. Needs ImageMagick (magick)."""
import glob, os, shutil, struct, subprocess, sys, tempfile

if len(sys.argv) != 3:
    sys.exit(__doc__)
store, out = sys.argv[1], sys.argv[2]
tmp = tempfile.mkdtemp()
pngs = []
for f in sorted(glob.glob(os.path.join(store, "*.isdata")), key=os.path.getsize, reverse=True):
    b = open(f, "rb").read()
    if len(b) < 48:
        continue
    magic, nbytes, _, scale = struct.unpack_from("<IIII", b, 0)
    pts = struct.unpack_from("<6f", b, 16)
    bpp = b[42]
    if magic != 9 or bpp not in (32, 64) or nbytes != len(b) - 48:
        print("skip", os.path.basename(f), magic, bpp, nbytes, len(b)); continue
    w = int(round(pts[0] * scale))
    h = nbytes // (w * bpp // 8)
    px = b[48:]
    if bpp == 64:
        vals = struct.unpack("<%de" % (len(px) // 2), px)
        px = bytes(max(0, min(255, int(round(v * 255)))) if v == v else 0 for v in vals)
    raw = os.path.join(tmp, os.path.basename(f) + ".rgba")
    open(raw, "wb").write(px)
    png = raw[:-5] + ".png"
    subprocess.run(["magick", "-size", "%dx%d" % (w, h), "-depth", "8", "rgba:" + raw, png], check=True)
    pngs.append((png, "%s %dx%d %dbpp" % (os.path.basename(f)[:8], w, h, bpp)))
args = ["magick", "montage", "-background", "#444", "-fill", "white", "-pointsize", "11", "-geometry", "192x192+6+6", "-tile", "8x"]
for p, label in pngs:
    args += ["-label", label, p]
if not pngs:
    sys.exit("isdata-sheet: no .isdata bitmaps in %s" % store)
subprocess.run(args + [out], check=True)
shutil.rmtree(tmp)
print(out, len(pngs), "bitmaps")

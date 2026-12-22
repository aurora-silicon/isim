"""tools/native/debug/isdata-sheet.py decodes iconservices .isdata bitmaps (RGBA16F and 8-bit) into a contact sheet."""
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[3] / "tools/native/debug/isdata-sheet.py"


def isdata(path, pt, bpp, rgba):
    w = pt * 3
    if bpp == 64:
        px = struct.pack("<%de" % (w * w * 4), *([c / 255 for c in rgba] * (w * w)))
    else:
        px = bytes(rgba) * (w * w)
    hdr = struct.pack("<IIII6f", 9, len(px), 0, 3, pt, pt, pt - 3, pt - 3, pt, pt) + bytes([1, 2, bpp, 0, 0, 0, 0, 0])
    Path(path).write_bytes(hdr + px)


@unittest.skipUnless(shutil.which("magick"), "needs ImageMagick")
class IsdataSheetTests(unittest.TestCase):
    def test_both_formats_decode(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            isdata(tmp / "A.isdata", 64, 64, (0, 122, 255, 255))   # a 192x192 RGBA16F icon, system blue
            isdata(tmp / "B.isdata", 28, 32, (255, 59, 48, 255))   # an 84x84 8-bit one, red
            out = tmp / "sheet.png"
            r = subprocess.run(["python3", "-I", str(TOOL), str(tmp), str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("2 bitmaps", r.stdout)
            # the sheet's first tile is the big blue one: sample its centre (tiles are 192+2*6 wide, 6 px margin)
            px = subprocess.run(["magick", str(out), "-format", "%[pixel:p{102,102}]", "info:"],
                                capture_output=True, text=True, check=True).stdout
            self.assertIn("(0,122,255", px.replace(" ", ""))
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()

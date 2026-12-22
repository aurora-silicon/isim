#!/usr/bin/env python3
"""Link the two single-function iOS 27.3 Home libraries for applegpu-nt."""
import argparse
import hashlib
from pathlib import Path
from struct import unpack_from
import subprocess
import tempfile

# Each of these exact libraries has one AIR module, at offset zero in its bitcode region.
LIBRARIES = {
    "Vfx": "f085abc8e40a05ff0c0af570c2a62127d2346947f44c16aecfcea9f772936c7b",
    "Xc": "f5a95840b69d24b64a246f6dfe89ba673055bc005c803fe3843fd5ce91a6b27d",
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path, help="MTLVK_SAVE_VFX output")
parser.add_argument("output", type=Path, help="new combined metallib")
args = parser.parse_args()
if args.output.exists():
    parser.error("output already exists")
with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
    modules = []
    for name, digest in LIBRARIES.items():
        data = (args.directory / f"{name}.metallib").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            parser.error(f"unsupported {name} library")
        offset, size = unpack_from("<QQ", data, 72)
        module = Path(tmp) / f"{name}.air"
        module.write_bytes(data[offset:offset + size])
        modules.append(module.resolve())
    result = Path(tmp) / "vfx.metallib"
    subprocess.run(["x86sim", "tool", "metallib", *modules, "-o", result.resolve()], check=True)
    result.rename(args.output)

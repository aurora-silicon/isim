#!/usr/bin/env python3
"""Offline Apple backend precheck: compile every pipeline a case declares with Case.apple() (all of the
`modern` family) through Apple's own toolchain for each chip, the way the native compiler worker does:

    metal -c (one .air per function) -> metallib (all of the case's functions) ->
    applegpu-nt -arch applegpu_<chip> -N <k>.mtlp-json (or m4-<k>.mtl4-json) lib.metallib

    python3 -B apple_precheck.py OUT CHIP... [--jobs N] [--only REGEX]

Reads OUT/apple/<case>/ (written by build.py), writes OUT/apple-<chip>.json: one row per pipeline with the
first error line Apple's tools print. This says whether Apple's compiler builds the pipeline for that GPU;
whether the native importer, driver and wire carry it is what the GPU run says.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import case as C  # noqa: E402

AIR_CACHE = C.CACHE / "air"


def tool(cwd, *args):
    r = subprocess.run([C.x86sim(), "tool", *args], cwd=cwd, capture_output=True, text=True, timeout=600)
    return r.returncode, (r.stderr or r.stdout)


def first_error(text):
    """The first error line, followed by the note: lines right after it (Apple often puts the reason there)."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    at = next((i for i, l in enumerate(lines) if re.search(r"error", l, re.I)), None)
    if at is None:
        out = (lines[-2:] or ["failed"])[0]
    else:
        notes = []
        for l in lines[at + 1:]:
            if re.search(r"\bnote:", l):
                notes.append(re.sub(r"^.*?\bnote:\s*", "note: ", l))
            elif re.search(r"\b(error|warning):", l):
                break
        out = " | ".join([lines[at], *notes])
    return re.sub(r"/Volumes/SystemRoot\S*/", "", out)[:600]


def air(src, flags):
    key = hashlib.sha256((C.TARGET + "\0" + flags + "\0" + src).encode()).hexdigest()
    out = AIR_CACHE / f"{key}.air"
    if out.exists():
        return out, None
    AIR_CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=AIR_CACHE) as tmp:
        (Path(tmp) / "s.metal").write_text(src)
        rc, err = tool(tmp, "metal", "-target", C.TARGET, *flags.split(), "-c", "s.metal", "-o", "s.air")
        if rc:
            return None, "front end: " + first_error(err)
        (Path(tmp) / "s.air").replace(out)
    return out, None


def check_case(d, chips):
    rows = []
    with tempfile.TemporaryDirectory(dir=AIR_CACHE.parent) as tmp:
        tmp = Path(tmp)
        airs, err = [], None
        for m in sorted(d.glob("*.metal")):
            flags = m.with_suffix(".flags").read_text().strip() if m.with_suffix(".flags").exists() else ""
            a, e = air(m.read_text(), flags)
            if e:
                err = err or f"{m.stem}: {e}"
                continue
            shutil.copy(a, tmp / f"{m.stem}.air")
            airs.append(f"{m.stem}.air")
        if not err:
            rc, out = tool(tmp, "metallib", *airs, "-o", "lib.metallib")
            if rc:
                err = "metallib: " + first_error(out)
        # applegpu-nt picks the schema from the extension: .mtlp-json (classic pipeline descriptors) or .mtl4-json
        # (Metal 4 function and pipeline descriptors)
        scripts = sorted(d.glob("*.mtlp-json"), key=lambda p: int(p.stem)) + sorted(d.glob("m4-*.mtl4-json"))
        for script in scripts:
            data = json.loads(script.read_text())
            if script.suffix == ".mtl4-json":
                index, kind = script.stem, "mtl4"
            else:
                index, kind = int(script.stem), next(iter(data["pipelines"])).removesuffix("_pipelines")
            for chip in chips:
                row = dict(case=d.name, index=index, kind=kind, chip=chip)
                if err:
                    rows.append(dict(row, ok=False, reason=err))
                    continue
                shutil.copy(script, tmp / f"p{script.suffix}")
                rc, out = tool(tmp, "applegpu-nt", "-arch", f"applegpu_{chip}", "-platform_version", "macos",
                               "27.3", "27.3", "-N", f"p{script.suffix}", "lib.metallib", "-o", "p.gpubin")
                ok = rc == 0 and (tmp / "p.gpubin").exists()
                rows.append(dict(row, ok=ok, reason=None if ok else "applegpu-nt: " + first_error(out)))
                (tmp / "p.gpubin").unlink(missing_ok=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("chips", nargs="+")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--only")
    args = p.parse_args()
    dirs = sorted(d for d in (args.out / "apple").iterdir() if d.is_dir()) if (args.out / "apple").exists() else []
    if args.only:
        dirs = [d for d in dirs if re.search(args.only, d.name)]
    AIR_CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        rows = [r for rs in ex.map(lambda d: check_case(d, args.chips), dirs) for r in rs]
    for chip in args.chips:
        mine = [r for r in rows if r["chip"] == chip]
        (args.out / f"apple-{chip}.json").write_text(json.dumps(mine, indent=1) + "\n")
        bad = [r for r in mine if not r["ok"]]
        print(f"{chip}: {len(mine) - len(bad)}/{len(mine)} pipelines built by Apple's backend")
        for r in bad:
            print(f"    {r['case']} #{r['index']} {r['kind']}: {r['reason']}")


if __name__ == "__main__":
    raise SystemExit(main())

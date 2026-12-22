#!/usr/bin/env python3
"""Minimal repro bundle for failing cases: everything a driver or compiler developer needs without the suite.

    python3 -B repro.py OUTDIR CASE... --run g16g=LOGS/out-g16g [--run ...] [--precheck DIR] [--kit KIT]

OUTDIR/<case>/ gets:
  README.md        what the case does, per-chip verdict, expected vs got, the pipeline descriptors and
                   the one-line command that replays only this case on a Mac
  <case>.s3d       the wire stream (MTLVK_TEST_SUITE=<case>.s3d mtlvk selftest replays it alone)
  <fn>.metal       every function's Metal source (compiled with `metal -target air64-apple-ios26.0-simulator`)
  <chip>.log       the native run's mtlvk log on each chip
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import build  # noqa: E402
import precheck  # noqa: E402
import wire  # noqa: E402

INV = lambda d: {v: k for k, v in d.items()}


def samplers(data):
    """The API samplers (SAMPLER_NEW) of a case stream, as MTLSamplerDescriptor fields."""
    from struct import unpack_from
    out = []
    for _, op, body in precheck.records(data):
        if op != wire.SAMPLER_NEW:
            continue
        sid = unpack_from("<Q", body)[0]
        mn, mg, mip, sa, ta, ra, border, norm = unpack_from("<8I", body, 8)
        lmin, lmax = unpack_from("<2f", body, 40)
        _, aniso, cmp = unpack_from("<3I", body, 48)
        f, m, a = ("Nearest", "Linear"), ("NotMipmapped", "Nearest", "Linear"), INV(wire.ADDRESS)
        out.append(f"sampler {sid:#x}: min {f[mn]} mag {f[mg]} mip {m[mip]} address {a[sa]}/{a[ta]}/{a[ra]} "
                   f"border {INV(wire.BORDER)[border]} normalizedCoordinates {'YES' if norm else 'NO'} "
                   f"lod {lmin:g}..{lmax:g} maxAnisotropy {aniso} compareFunction {INV(wire.COMPARE)[cmp]}")
    return out


def find_cases(names):
    found = {}
    for family in build.FAMILIES + build.EXTENDED:
        mod = build.load(family)
        for make in mod.CASES:
            try:
                c = make()
            except Exception:
                continue
            if c.name in names:
                found[c.name] = c
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("cases", nargs="+")
    p.add_argument("--run", action="append", default=[], help="chip=out-dir of a native run")
    p.add_argument("--precheck", type=Path, help="dir with precheck-<chip>.json (descriptor headers)")
    args = p.parse_args()
    runs = dict(r.split("=", 1) for r in args.run)
    cases = find_cases(set(args.cases))
    headers = {}
    if args.precheck:
        for f in sorted(args.precheck.glob("precheck-*.json")):
            for r in json.loads(f.read_text()):
                headers.setdefault(r["case"], {}).setdefault((r["vertex"], r["fragment"]), r["header"])
    for name in args.cases:
        c = cases.get(name)
        if c is None:
            print(f"repro: no case {name}", file=sys.stderr)
            continue
        d = args.out / name
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        (d / f"{name}.s3d").write_bytes(c.encode())
        for fn, (src, extra) in c.apple_sources().items():
            (d / f"{fn}.metal").write_text(f"// flags: {' '.join(extra) or '(none)'}\n{src.strip()}\n")
        md = [f"# {name}", "", c.about, ""]
        md.append(f"Replay alone on the Mac: `./run.sh <chip> '^{name}$'` in the kit, or "
                  f"`MTLVK_TEST_SUITE=$PWD/{name}.s3d ./mtlvk selftest` with the kit's driver and compiler socket.")
        md.append("")
        sm = samplers(c.encode())
        if sm:
            md.append("API samplers (SAMPLER_NEW; constexpr samplers are in the .metal sources):")
            md.append("")
            md.extend(f"- `{x}`" for x in sm)
            md.append("")
        pipes = headers.get(name, {})
        if pipes:
            md.append("Pipelines (the descriptor mtlvk sends the compiler worker):")
            md.append("")
            for (v, f), h in pipes.items():
                md.append(f"- `{v}` / `{f}`: `{h}`")
            md.append("")
        md.append("Per chip:")
        md.append("")
        for chip, out in runs.items():
            log = Path(out) / "logs" / f"{name}.log"
            if not log.exists():
                continue
            text = log.read_text(errors="replace")
            shutil.copy(log, d / f"{chip}.log")
            verdict = "PASS" if "mtlvk selftest: PASS" in text else "FAIL"
            gpu = re.search(r"mtlvk: GPU (.+?) \(integrated", text)
            md.append(f"- **{chip}** ({gpu.group(1) if gpu else '?'}): {verdict}")
            lines = [l for l in text.splitlines()
                     if re.search(r"MISMATCH|expected .* got|refused|failed|Requested feature|panicked", l)]
            for l in lines[:6]:
                md.append(f"  - `{l.strip()[:220]}`")
        md.append("")
        (d / "README.md").write_text("\n".join(md) + "\n")
        print(f"repro: {d}")


if __name__ == "__main__":
    raise SystemExit(main())

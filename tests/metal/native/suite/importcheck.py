#!/usr/bin/env python3
"""Offline import check: hand each mesh pipeline's worker reply to the kit driver's own import entry point,
as mtlvk does on the Mac, so a reply the driver refuses shows up before a GPU run.

    python3 -B importcheck.py OUT CHIP... --driver KIT/libvulkan_aurora-%s.so
                              --icd X86BUILD-%s/src/aurora/vulkan/libvulkan_aurora.so
                              --shim X86BUILD-%s/src/aurora/drm-shim/libasahi_noop_drm_shim.so
                              [--worker ~/scratch/suite3d/worker-%s] [--replies DIR] [--only REGEX] [--jobs 6]

precheck.py stops at the compiler worker: a reply it counts as compiled can still be refused by the driver's
import (isim_import_mesh and the checks it runs). This tool asks the worker as precheck does (the same request
and the kit driver's accept record), then runs the reply through importcheck.c: an x86 build of the kit
driver's mesa source for that chip (its hk_isim_generated.h and hk_isim_target.h), on the asahi no-op DRM shim
for that chip (ASAHI_SHIM_CHIP), calling isim_import_mesh (isim_import_object_mesh with an object function)
with each threadsPerMeshThreadgroup the case draws with, since that size is part of the import.

The x86 driver must be the same source as the kit's driver: the tool refuses to run when its accept record or
its isim-chip tag differs from the kit driver's. --replies DIR reads <case>.<index>.reply files in mesh
request order starting at zero. A single pipeline can also use <case>.reply. Each AGX1 digest
must match the complete request, including the driver accept record. Writes OUT/importcheck-<chip>.json; exits 1 if any import failed.

Covers mesh render pipelines. Render and compute pipelines import through other entry points
(isim_import_render, the compute import) and are not checked here yet.
"""
import argparse
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from struct import unpack_from
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import precheck  # noqa: E402
import wire  # noqa: E402

MESH_DRAWS = (wire.C_RE_DRAW_MESH_THREADGROUPS, wire.C_RE_DRAW_MESH_THREADS, wire.C_RE_DRAW_MESH_INDIRECT)


def mesh_draws(path):
    """{mesh pipeline id: sorted [(mesh threads, object threads)]} of a case file: each distinct
    threadsPerMeshThreadgroup and threadsPerObjectThreadgroup its draws use with that pipeline (mtlvk imports
    one content per pair: render/agx/mesh.rs). The object threads count only for a pipeline with an object
    function (mtlvk then imports through isim_import_object_mesh); they are (0, 0, 0) for the others. Mesh
    pipelines no draw uses map to []."""
    meshes, objects = {}, {}
    for _, op, body in precheck.records(path.read_bytes()):
        if op == wire.MESH_RPS_NEW:
            pid, of = unpack_from("<QQ", body)
            meshes.setdefault(pid, set())
            objects[pid] = bool(of)
        elif op == wire.CB_COMMIT:
            count = unpack_from("<I", body, 16)[0]
            at, pipeline = 24, None
            for _ in range(count):
                kind, n = unpack_from("<II", body, at)
                cmd = body[at + 8:at + 8 + n]
                at += 8 + n
                if kind == wire.C_RE_PIPELINE:
                    pipeline = unpack_from("<Q", cmd)[0]
                elif kind in MESH_DRAWS and pipeline in meshes:
                    words = unpack_from("<6I", cmd, 16 if kind == wire.C_RE_DRAW_MESH_INDIRECT else 12)
                    meshes[pipeline].add((tuple(words[3:]), tuple(words[:3]) if objects[pipeline] else (0, 0, 0)))
    return {pid: sorted(sizes) for pid, sizes in meshes.items()}


def items(path):
    """(case, mesh name, fragment name, request or refusal text, header, [(mesh, object threads)]) for each
    mesh pipeline of a case file, in record order."""
    draws = mesh_draws(path)
    meshes = [i for i in precheck.requests(path) if i[4].startswith("mesh")]
    if len(meshes) != len(draws):
        raise ValueError(f"{path.name}: {len(meshes)} mesh requests for {len(draws)} mesh pipelines")
    return [(*item, sizes) for item, sizes in zip(meshes, draws.values())]


def driver_tag(path):
    """The isim-chip tag of a driver library (hk_isim_render.h isim_static_rows_chip)."""
    found = re.search(rb"isim-chip (AGX_CHIP_\w+)\0", Path(path).read_bytes())
    return found.group(1).decode() if found else None


def framed(req, accept):
    """The complete request hashed by worker.receive."""
    dynamic = getattr(req, "dynamic", b"")
    if accept:
        req = req + wire.u32(len(accept)) + accept
        if dynamic:
            req += wire.u32(len(dynamic)) + dynamic
    return req


def ask(worker, req, accept):
    r = subprocess.run([worker], input=framed(req, accept), capture_output=True, timeout=300)
    if r.returncode == 0 and r.stdout.startswith(b"AGX1"):
        return r.stdout, None
    reason = r.stderr.decode(errors="replace").strip().splitlines()
    reason = [l for l in reason if "native AGX worker:" in l] or reason[-3:]
    return None, " | ".join(l.replace("native AGX worker: ", "") for l in reason)[:500]


def run_import(tool, icd, shim, chip, reply, mesh, obj):
    """(ok, result line or reason) of importcheck.c on one reply."""
    env = dict(os.environ, ASAHI_SHIM_CHIP=chip, MESA_SHADER_CACHE_DISABLE="true")
    env["LD_PRELOAD"] = shim + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    with tempfile.NamedTemporaryFile(suffix=".reply") as f:
        f.write(reply)
        f.flush()
        args = [tool, icd, "mesh", f.name, *map(str, mesh)] + ([*map(str, obj)] if any(obj) else [])
        r = subprocess.run(args, capture_output=True, timeout=300, env=env)
    out = r.stdout.decode(errors="replace").strip()
    if r.returncode == 2 or not out:
        tail = r.stderr.decode(errors="replace").strip().splitlines()[-3:]
        return False, "importcheck could not run: " + " | ".join(tail)
    return r.returncode == 0, out.splitlines()[-1]


def check(item, chip, args, accept, index=0, single=True):
    case, mn, fn, req, header, sizes = item
    row = dict(case=case, pipeline=index, mesh=mn, fragment=fn, header=header)
    if isinstance(req, str):
        return [dict(row, ok=False, stage="mtlvk", reason=req)]
    if args.replies:
        path = Path(args.replies) / f"{case}.{index}.reply"
        if single and not path.exists():
            path = Path(args.replies) / f"{case}.reply"
        reply, why = (path.read_bytes(), None) if path.exists() else (None, f"no {path}")
    else:
        reply, why = ask(args.worker.replace("%s", chip), req, accept)
    if reply is None:
        return [dict(row, ok=False, stage="worker", reason=why)]
    if reply[:36] != b"AGX1" + sha256(framed(req, accept)).digest():
        return [dict(row, ok=False, stage="worker", reason="mesh reply does not match framed request")]
    if not sizes:
        return [dict(row, ok=True, stage="worker", reason="compiled; no draw uses it")]
    rows = []
    for mesh, obj in sizes:
        ok, line = run_import(args.tool, args.icd.replace("%s", chip), args.shim.replace("%s", chip),
                              chip, reply, mesh, obj)
        rows.append(dict(row, ok=ok, stage="import", mesh_threads=list(mesh), object_threads=list(obj),
                         reason=None if ok else line, result=line))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("chips", nargs="+")
    p.add_argument("--driver", required=True, help="the kit's driver for each chip (%%s = chip)")
    p.add_argument("--icd", required=True, help="x86 build of the same driver source (%%s = chip)")
    p.add_argument("--shim", required=True, help="libasahi_noop_drm_shim.so (%%s = chip)")
    p.add_argument("--tool", default=str(HERE / "importcheck"), help="the built importcheck.c")
    p.add_argument("--worker", default=str(Path.home() / "scratch/suite3d/worker-%s"))
    p.add_argument("--replies", help="read indexed replies from this directory instead of asking the worker")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--only", help="regex on case names")
    args = p.parse_args()
    paths = [path for path in sorted((args.out / "cases").glob("*.s3d"))
             if not args.only or re.search(args.only, path.stem)]
    work = []
    for path in paths:
        requests = items(path)
        work.extend((item, index, len(requests) == 1) for index, item in enumerate(requests))
    if not work:
        p.error("no mesh pipelines selected")
    failed = False
    for chip in args.chips:
        kit, icd = args.driver.replace("%s", chip), args.icd.replace("%s", chip)
        accept = precheck.driver_accept(kit)
        tags = {driver_tag(kit), driver_tag(icd)}
        if precheck.driver_accept(icd) != accept or tags != {f"AGX_CHIP_{chip.upper()}"}:
            print(f"{chip}: {icd} is not a build of {kit}'s source: accept records "
                  f"{precheck.driver_accept(icd)!r} / {accept!r}, chips {sorted(map(str, tags))}")
            return 2
        print(f"{chip}: {tags.pop()}, accept record {accept.decode() if accept else '(none: ISR1 only)'}")
        with ThreadPoolExecutor(args.jobs) as ex:
            rows = [r for rs in ex.map(lambda i: check(i[0], chip, args, accept, i[1], i[2]), work) for r in rs]
        (args.out / f"importcheck-{chip}.json").write_text(json.dumps(rows, indent=1) + "\n")
        bad = [r for r in rows if not r["ok"]]
        imported = sum(r["ok"] and r["stage"] == "import" for r in rows)
        print(f"{chip}: {imported}/{sum(r['stage'] == 'import' for r in rows)} mesh imports, "
              f"{len(bad)} failures of {len(rows)} rows")
        for r in bad:
            sizes = f" threads {r['mesh_threads']}" if "mesh_threads" in r else ""
            print(f"  {r['case']}: {r['mesh']}/{r['fragment']}{sizes}: {r['stage']}: {r['reason']}")
        failed |= bool(bad)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

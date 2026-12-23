#!/usr/bin/env python3
"""Build the 3D Metal suite: compile every case's Metal source with Apple's toolchain (x86sim on the
x86_64 build host), record its wire stream and expectations, and write a run directory.

    python3 -B build.py OUT [--set default|extended] [--only REGEX] [--family NAME] [--chip CHIP]
    python3 -B build.py --list [--set default|extended]      the names alone, without the toolchain

OUT/cases/<name>.s3d   wire stream + expected pixels for `MTLVK_TEST_SUITE=... mtlvk selftest`
OUT/manifest.json      case list (family, pipelines, checks) for report.py
OUT/run.sh             runner for the arm64 target (see README.md)
OUT/refused/           scenes that must be refused, <name>.s3d with the log line that says so in <name>.txt, and
OUT/refused.sh         their runner; neither is written without such a scene
"""
import argparse
import importlib
import json
from pathlib import Path
import re
import shutil
import sys
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

FAMILIES = ["raster", "depth", "stencil", "msaa", "blend", "colorformats", "mrt", "vertex", "draws", "textures",
            "sampling", "arguments", "scenes", "modern"]
# The extended set: every release build passes it too. It is apart from the default set, whose rows stay comparable.
EXTENDED = ["tile_edges", "tile_barrier", "tile_local", "tile_kernel", "tile_block", "tile_struct",
            "tile_partial", "tile_load", "tile_end", "tile_refused", "rt_box_instances", "rt_box_refused", "textures_etc2",
            "sampler_modes", "visibility", "queue_barrier", "tile_size", "mesh_shapes", "mesh_outputs", "mesh_layers",
            "mesh_objects", "mesh_object_layers", "mesh_refused", "function_tables", "unattached", "app_states", "app_textures",
            "webgl", "barycentric", "late_depth", "icb_mixed", "amplify_refused", "amplify_library", "stores", "mesh_arguments",
            "mesh_constants", "mesh_textures", "vertex_writes", "replay_refused", "image_writes", "over_buffer",
            "tile_read", "tile_samples", "tile_layers", "tile_area", "dylib_stages", "constant_spills", "loads",
            "rt_pairs", "rt_updates", "a2c_depth", "viewport_fraction", "pass_chain", "kept_colours", "pass_sampled",
            "colors_untouched", "shader_written"]
SETS = {"default": FAMILIES, "extended": EXTENDED}
# In neither set, only by --family: cases that measure, and a mechanism written out in Metal.
APART = ["tile_measure", "mesh_by_hand", "invocations"]


def pinned(name):
    """[(case, note)] of sets/NAME.txt, which pins a set by name (test_suite_sets.py). The note "unrun": no M5 row has
    passed the case with the bytes this source builds. "not-CHIP" and "only-CHIP": see others()."""
    rows = [line.split() for line in (HERE / "sets" / f"{name}.txt").read_text().splitlines()]
    return [(row[0], " ".join(row[1:])) for row in rows]


UNRUN = {case for case, note in pinned("extended") if "unrun" in note.split()}


def others(chip=None):
    """The extended cases that a kit for CHIP leaves out, by their notes: not-CHIP, or only- another. Without a chip, all with such a note."""
    return {case for case, note in pinned("extended") for word in note.split()
            if word.startswith(("not-", "only-")) and (chip is None or (word == f"not-{chip}" or word.startswith("only-") and word != f"only-{chip}"))}


def load(family):
    return importlib.import_module(f"cases.{family}")


class Named(BaseException):
    """A case's name, thrown by the constructor (no builder catches it)."""


def names(families):
    """[(family, builder, case name)], each builder run no further than the name. The name is None if it fails before."""
    import case

    def stop(self, name, *_, **__):
        raise Named(name)
    init, out = case.Case.__init__, []
    case.Case.__init__ = stop
    try:
        for family in families:
            for make in load(family).CASES:
                try:
                    make()
                    name = None
                except Named as e:
                    name = e.args[0]
                except Exception:
                    name = None
                out.append((family, make, name))
    finally:
        case.Case.__init__ = init
    return out


def show(families, only, without):
    """Print the names but those of WITHOUT; a builder without one is an error."""
    missing = 0
    for family, make, name in names(families):
        if name is None:
            missing += 1
            print(f"{family}.{make.__name__}: no name", file=sys.stderr)
        elif name not in without and (not only or re.search(only, name)):
            print(name + ("  (not yet run on an M5 in this form)" if name in UNRUN else ""))
    return int(bool(missing))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--set", choices=SETS, default="default", help="which cases")
    p.add_argument("--list", action="store_true", help="print the names and build nothing")
    p.add_argument("--only", help="regex on case names")
    p.add_argument("--family", action="append", help=f"case family, in place of a set; the extended set's are {EXTENDED}")
    p.add_argument("--chip", choices=("g15s", "g16g", "g17p", "g17s"), help="leave out the extended cases that are not for this chip")
    args = p.parse_args()
    without = others(args.chip) if args.chip else set()
    families = args.family or SETS[args.set]
    if args.list:
        return show(families, args.only, without)
    if not args.out:
        p.error("OUT is missing")
    (args.out / "cases").mkdir(parents=True, exist_ok=True)
    manifest, errors, refused = [], [], []
    names = set()
    for family in families:
        try:
            mod = load(family)
        except ModuleNotFoundError as e:
            if e.name == f"cases.{family}":
                continue
            raise
        for make in mod.CASES:
            where = f"{make.__module__.rsplit('.', 1)[-1]}.{make.__name__}"
            try:
                case = make()
            except Exception:
                # A builder that raises never names its case, so --only cannot tell whether it was meant: count it
                # whatever the filter (a case name such as modern_dylib_render need not match modern_compute.<fn>).
                errors.append((where, traceback.format_exc()))
                continue
            if case.name in without or args.only and not re.search(args.only, case.name):
                continue
            if case.name in names:
                raise ValueError(f"duplicate case {case.name}")
            names.add(case.name)
            try:
                data = case.encode()
            except Exception:
                errors.append((case.name, traceback.format_exc()))
                continue
            if case.refused:
                (args.out / "refused").mkdir(exist_ok=True)
                (args.out / "refused" / f"{case.name}.s3d").write_bytes(data)
                (args.out / "refused" / f"{case.name}.txt").write_text(case.refused + "\n")
                refused.append(case.name)
                continue
            (args.out / "cases" / f"{case.name}.s3d").write_bytes(data)
            manifest.append(case.manifest())
            if case.apple_items or case.mtl4_scripts:
                d = args.out / "apple" / case.name
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True)
                for name, (src, extra) in case.apple_sources().items():
                    (d / f"{name}.metal").write_text(src)
                    (d / f"{name}.flags").write_text(" ".join(extra))
                for k, item in enumerate(case.apple_items):
                    script = {"pipelines": {f"{item['kind']}_pipelines": [item["entry"]]}}
                    (d / f"{k}.mtlp-json").write_text(json.dumps(script, indent=1) + "\n")
                for k, script in enumerate(case.mtl4_scripts):
                    (d / f"m4-{k}.mtl4-json").write_text(json.dumps(script, indent=1) + "\n")
    manifest.sort(key=lambda m: (FAMILIES.index(m["family"]) if m["family"] in FAMILIES else 99, m["name"]))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for script in ["run.sh"] + ["refused.sh"] * bool(refused):
        shutil.copy(HERE / script, args.out / script)
        (args.out / script).chmod(0o755)
    for name, tb in errors:
        print(f"case {name} failed to build:\n{tb}", file=sys.stderr)
    import case
    for what, where in sorted(case.BUILD_INPUTS.items()):
        print(f"build.py: {what}: {where}")
    if some := sorted(others() & names) if not args.chip else []:
        print(f"build.py: not for every chip, so a kit needs --chip: {' '.join(some)}")
    print(f"{len(manifest)} cases, {sum(len(m['pipelines']) for m in manifest)} pipelines, "
          f"{sum(len(m['checks']) for m in manifest)} checks; " + (f"{len(refused)} to be refused; " if refused else "") +
          f"{len(errors)} build errors")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

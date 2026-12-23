#!/usr/bin/env python3
"""Seal-time contract check: does each chip's driver take every compute recipe feature the kit's native compiler
worker can send it?

    python3 -B contract.py WORKER CHIP... --driver KIT/libvulkan_aurora-%s.so
    python3 -B contract.py WORKER [LABEL...] --accept 'ISR1 ISR2 01 ... ISC1 CH ...'

WORKER is the worker's tests/metal/native directory, or a tree that holds one (a pinned snapshot
~/scratch/modern/live/<key>, an isim checkout). The worker states its side in compute.CONTRACT: every accept token a
recipe can need and what the worker sends a driver that does not name it. A worker from before compute.CONTRACT is
read by its shape: ISC1, its ACCEPT_FORMS and CF, which it refuses by name, and, where it has MAX_THREADS and no
max_threads() (cf2cd30d), T1, which it sends every driver. The driver's side is its isim_recipe_accept string, the
accept record mtlvk sends (precheck.driver_accept); a driver without one takes ISR1 alone.

Each token the worker can need and a driver does not name is printed with what follows: a refused form refuses
those kernels by name, a missing T1 keeps the occupancy bound (the runtime refuses a dispatch past it by name), and
a token the worker sends every driver is a kernel a driver that cannot take it refuses at import (int-3.5-c2: the
worker of cf2cd30d and a driver at mesa 78de2801). A driver that takes it without naming it (mesa ee45a6a8, before
T1) fails too: the check goes by the accept string alone. Exit 1 if any driver lacks a token, 0 if every driver
takes them all but trial forms, 2 if the worker or a driver cannot be read.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from precheck import driver_accept  # noqa: E402

NATIVE = Path("tests/metal/native")
# What a driver without the token gets, by compute.CONTRACT's third field.
CONSEQUENCE = {
    "refused": "the worker refuses those kernels by name",
    "occupancy bound": "the worker keeps the occupancy bound (agx_occupancy_for_register_count), and the runtime "
                       "refuses a dispatch past it by name",
    "trial": "a trial form no hardware run has proven yet: the worker refuses those kernels by name, and a kit may do "
             "without it",
    "every driver": "the worker sends it to every driver whatever its accept record, and a driver that cannot take "
                    "it refuses those kernels at import",
}
TAG = re.compile("[0-9a-f]{2}").fullmatch

# Runs in the worker's own interpreter, with only the worker's directory on its path: (source, contract rows).
PROBE = r"""
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import compute
rows = getattr(compute, "CONTRACT", None)
if rows is not None:
    print(json.dumps(["compute.CONTRACT", [list(r) for r in rows]]))
    raise SystemExit
if not hasattr(compute, "ACCEPT_FORMS"):
    raise SystemExit("worker has neither compute.CONTRACT nor compute.ACCEPT_FORMS: it predates the accept record")
rows = [["ISC1", "the compute recipe container", "refused"]]
rows += [[form, what, "refused"] for form, what, _ in compute.ACCEPT_FORMS]
rows.append(["CF", "linked functions", "refused"])
if hasattr(compute, "MAX_THREADS") and not hasattr(compute, "max_threads"):
    rows.append(["T1", f"{compute.MAX_THREADS} threads per threadgroup at any register count", "every driver"])
print(json.dumps(["its shape (no compute.CONTRACT)", rows]))
"""


def native_dir(worker):
    """The directory that holds the worker's compute.py: WORKER itself, or tests/metal/native under WORKER or under
    WORKER/isim."""
    for d in (worker, worker / NATIVE, worker / "isim" / NATIVE):
        if (d / "compute.py").is_file():
            return d.resolve()
    raise ValueError(f"no native compiler worker (compute.py) in {worker}")


def worker_contract(worker):
    """(how it was read, [(token, feature, without)]) of the worker in `worker`, from its own interpreter."""
    d = native_dir(Path(worker))
    r = subprocess.run([sys.executable, "-I", "-B", "-c", PROBE, str(d)], capture_output=True, text=True,
                       timeout=120)
    if r.returncode:
        raise ValueError(f"{d}: {(r.stderr.strip().splitlines() or ['probe failed'])[-1]}")
    source, rows = json.loads(r.stdout)
    return source, [tuple(row) for row in rows]


def forms(accept):
    """The tokens of an accept string that are not ISR2 record tags, as dynamic.accepted reads them. A driver
    without the string (None) takes ISR1 alone."""
    if accept is None:
        return frozenset({"ISR1"})
    return frozenset(t for t in accept.split() if not TAG(t))


def missing(contract, accept):
    """[(token, feature, without)] of each token in `contract` the driver's accept string does not name."""
    have = forms(accept)
    return [row for row in contract if row[0] not in have]


def describe(row):
    token, feature, without = row
    return f"lacks {token} ({feature}): {CONSEQUENCE.get(without, without)}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("worker", type=Path, help="the worker's tests/metal/native, or a tree that holds it")
    p.add_argument("chips", nargs="*", help="chips (%%s in --driver), or labels for --accept")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--driver", help="each chip's driver (%%s = chip): its isim_recipe_accept string")
    g.add_argument("--accept", help="the accept string to check, as isim_recipe_accept returns it")
    args = p.parse_args(argv)
    if args.driver and not args.chips:
        p.error("--driver needs at least one chip")
    try:
        source, contract = worker_contract(args.worker)
    except (ValueError, OSError, subprocess.SubprocessError) as e:
        print(f"contract: worker {args.worker}: {e}", file=sys.stderr)
        return 2
    print(f"worker {native_dir(args.worker)}: {len(contract)} compute tokens, read from {source}")
    failed = False
    for chip in args.chips or ["accept"]:
        if args.driver:
            path = args.driver.replace("%s", chip)
            try:
                raw = driver_accept(path)
            except OSError as e:
                print(f"contract: {chip}: driver {path}: {e}", file=sys.stderr)
                return 2
            accept, where = (raw.decode("ascii") if raw is not None else None), f" ({path})"
        else:
            accept, where = args.accept, ""
        print(f"{chip}: accept {accept!r}{where}" if accept is not None
              else f"{chip}: no accept string{where}: an ISR1-only driver")
        # Keep unlabelled and unknown targets conservative.
        target = {"RI92": ("g15s",), "RQ3": ("g17s",), "IF3": ("g15s", "g17s"),
                  "IF3H": ("g16g", "g17p"), "IB3": ("g17s",), "IB3G": ("g15s", "g16g", "g17p")}
        required = [row for row in contract if chip not in ("g15s", "g16g", "g17p", "g17s")
                    or chip in target.get(row[0], (chip,))]
        lacks = missing(required, accept)
        for row in lacks:
            print(f"{chip}: {describe(row)}")
        trial = [row for row in lacks if row[2] == "trial"]
        lacks = [row for row in lacks if row not in trial]
        if lacks:
            failed = True
            print(f"{chip}: FAIL: the driver lacks {len(lacks)} of the worker's {len(required)} compute tokens "
                  f"({' '.join(t for t, _, _ in lacks)})")
        else:
            print(f"{chip}: OK: the driver takes all {len(required) - len(trial)} compute tokens the worker can need")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

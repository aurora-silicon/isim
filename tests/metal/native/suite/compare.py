#!/usr/bin/env python3
"""Compare two runs of the suite on one GPU: totals, and every case whose verdict changed.

    python3 -B compare.py OLD/out-g17p NEW/out-g17p [--precheck OUT]

Each argument is an `out-<chip>` directory (results.tsv and logs/). A failure is named by the same rules
report.py uses (the worker's reason from the offline precheck when the run only logs a refusal). Older
kits' native verdicts are rescored with report.native_pass, as report.py does.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report  # noqa: E402


def verdicts(d, chip, prechecked):
    out = {}
    for line in (d / "results.tsv").read_text().splitlines():
        f = line.split("\t")
        log = d / "logs" / f"{f[0]}.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        v = f[1]
        if v == "FAIL" and f[2] == "0" and not chip.startswith("plain") and report.native_pass(text):
            v = "PASS"
        reason = "" if v == "PASS" else report.parse_log(text, [], (), prechecked.get(f[0], {}).get(chip, []))[1]
        out[f[0]] = (v, reason)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--precheck", type=Path)
    args = p.parse_args()
    chip = args.new.name.removeprefix("out-")
    pre = report.load_rows(args.precheck, "precheck") if args.precheck else {}
    a, b = verdicts(args.old, chip, pre), verdicts(args.new, chip, pre)
    both = sorted(set(a) & set(b))
    passed = lambda r: sum(r[n][0] == "PASS" for n in both)
    print(f"{chip}: {passed(a)} -> {passed(b)} of {len(both)} common cases "
          f"(old run {sum(v == 'PASS' for v, _ in a.values())}/{len(a)}, new run {sum(v == 'PASS' for v, _ in b.values())}/{len(b)})")
    for title, pick in (("now PASS", lambda o, n: o != "PASS" and n == "PASS"),
                        ("now FAIL", lambda o, n: o == "PASS" and n != "PASS")):
        names = [n for n in both if pick(a[n][0], b[n][0])]
        print(f"{title} ({len(names)}):")
        for n in names:
            print(f"  {n}" + (f": {b[n][1]}" if b[n][1] else f" (was: {a[n][1]})"))
    changed = [n for n in both if a[n][0] != "PASS" and b[n][0] != "PASS" and a[n][1] != b[n][1]]
    print(f"still failing, for a different reason ({len(changed)}):")
    for n in changed:
        print(f"  {n}: {a[n][1]} -> {b[n][1]}")


if __name__ == "__main__":
    main()

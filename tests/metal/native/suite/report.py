#!/usr/bin/env python3
"""Merge suite runs from several GPUs into a deduplicated failure list (FAILURES.md).

    python3 -B report.py KIT --run g16g=LOGDIR/out-g16g --run plain=LOGDIR/out-plain ... \
        [--compiler-log g16g=compiler-g16g.jsonl] [--precheck OUT] -o FAILURES.md

A case's first failure is classified by stage:
  compiler  the native compiler worker refused the pipeline (reason from its log)
  runtime   mtlvk / the metal2vulkan runtime refused a pipeline, draw or command buffer
  gpu       the command buffer failed or timed out on the GPU
  pixels    the scene ran and a check mismatched (coordinates, expected vs actual)
`plain` is the translation build on the stock driver: a case that fails there points at the case.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

CHIP_GPU = {"g15g": "M3 (g15g)", "g15s": "M3 Pro (g15s)", "g16g": "M4 (g16g)", "g17p": "A18 Pro (g17p)",
            "g17g": "M5 (g17g)", "g17s": "M5 Pro (g17s)", "plain": "translation reference"}
CHIPS = [c for c in CHIP_GPU if c != "plain"]


def read_log(path):
    """A case log as text, without the NULs and other control bytes some refusals print (a padded name)."""
    if not path.exists():
        return ""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", path.read_text(errors="replace"))


def normalize(reason):
    core, sep, tail = reason.partition(" (offline precheck")
    if re.fullmatch(r"'\w+'", core.strip()):
        return "colour format missing from the compiler worker's format table (KeyError)" + sep + tail
    r = re.sub(r"0x[0-9a-f]+", "0x…", reason)
    r = re.sub(r"s3d_[a-z0-9_]+?_(vs|fs|cs)\d+", "<fn>", r)
    r = re.sub(r"/(?:tmp|Volumes|home)/\S+", "<path>", r)
    r = re.sub(r"\btmp\w+\b", "<tmp>", r)
    return r.strip()


def descriptor_gaps(header):
    """Which fields of a render request header the worker's descriptor gate (batch.py descriptor()) rejects."""
    f = dict(re.findall(r"(\w+) (-?\d+)", header))
    gaps = []
    if f.get("depth", "0") != "0":
        gaps.append(f"depth attachment (format {f['depth']})")
    if f.get("stencil", "0") not in ("0", "253"):
        gaps.append(f"stencil attachment format {f['stencil']}")
    if f.get("samples", "1") not in ("1", "4"):
        gaps.append(f"{f['samples']} samples")
    if f.get("topo", "0") not in ("0", "3"):
        gaps.append(f"input primitive topology class {f['topo']}")
    if (f.get("vd"), f.get("layouts"), f.get("attrs")) not in (("0", "0", "0"), ("1", "1", "4"), (None, None, None)):
        gaps.append("vertex descriptor")
    for k, ok, what in (("a2c", "0", "alpha to coverage"), ("a2o", "0", "alpha to one"), ("raster", "1", "rasterization disabled")):
        if f.get(k, ok) != ok:
            gaps.append(what)
    return gaps


def explain(reason, header):
    if reason and header and "unsupported render descriptor" in reason:
        gaps = descriptor_gaps(header)
        if gaps:
            return f"unsupported render descriptor: {', '.join(gaps)}"
    return reason


def compiler_entries(path):
    out = []
    if path and Path(path).exists():
        for line in Path(path).read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def compiler_reason(entries, names):
    """The last logged refusal whose request names these functions."""
    for e in reversed(entries):
        req = "\n".join(e.get("request", []))
        if e.get("rc") and all(n and n in req for n in names):
            lines = [l for l in e.get("stderr", "").splitlines() if l.strip()]
            worker = [l.replace("native AGX worker: ", "") for l in lines if "native AGX worker:" in l]
            return explain(" | ".join(worker or lines[-2:]), (e.get("request") or [""])[0])
    return None


# Who owns a case's feature, for failures that are not the native compiler's: the lane that implements it.
OWNERS = [
    (r"^modern_(tile|imageblock|rog|fbfetch|memoryless)_", "modern-tile"),
    (r"^modern_(amplification|vrr)_", "modern-raster"),
    (r"^modern_icb_", "modern-icb"),
    (r"^modern_(mtl4|residency|address|sparse)_", "modern-mtl4"),
    (r"^(modern_argbuf_|modern_bindless_)", "modern-argbuf"),
    (r"^modern_vft_", "modern-ftab"),
    (r"^modern_rt_", "modern-rt"),
    (r"^modern_tess_", "modern-tess"),
    (r"^modern_(mesh|object)_", "modern-mesh"),
    (r"^modern_(atomic64|simdgroup|bfloat|dylib)_", "compute"),
    (r"^(vertex_formats_float|msaa_sample_mask_\dx)$", "render, child (i) plain path"),
    (r"^(msaa_a2c_\dx|scenes_shadow_map)$", "render, child (d)"),
    (r"", "render"),
]

# Plain failures an owner has declared out of scope for the translation build (metal2vulkan).
EXPECTED_PLAIN_GAPS = {
    "modern_imageblock_fragment": "imageblocks: modern-tile is native only",
    "modern_tile_imageblock_sum": "imageblocks: modern-tile is native only",
    "modern_amplification_layers": "vertex amplification: metal2vulkan has no amplification id",
    "modern_amplification_viewports": "vertex amplification: metal2vulkan has no amplification id",
    r"^modern_rt_": "ray tracing: the plain runtime enables no VK_KHR_ray_query and binds no acceleration "
                    "structure, so the translator's ray-query lowering refuses every intersecting kernel and "
                    "mtlvk-plain offers no supportsRaytracing; intersection queries and linked intersection "
                    "functions are not lowered (rt7)",
    r"^modern_(mtl4_)?tile_": "tile render pipelines: dispatchThreadsPerTile is native only (mtl4n-tile, tile.md)",
}


def kernel_events(row):
    """results.tsv columns 6 and 7 (kevents.py): GPU recoveries/timeouts and faults while the case ran."""
    rec, flt = (int(row[i]) if len(row) > i and row[i].isdigit() else 0 for i in (5, 6))
    if not rec and not flt:
        return None
    return f"GPU kernel events during the case: {rec} recoveries/timeouts, {flt} faults (kernel-by-case.tsv)"


def expected_plain_gap(name):
    """Why the translation build is not expected to run this case (a key is a case name or a ^regex), or None."""
    return next((why for key, why in EXPECTED_PLAIN_GAPS.items()
                 if (re.search(key, name) if key.startswith("^") else key == name)), None)

PLAIN_CAUSES = [
    "API gap: no wire op yet (expected until its lane lands it)",
    "Expected translation gap (no plain-path owner)",
    "Translation build cannot build the pipeline (metal2vulkan gap)",
    "Translation build draws wrong pixels",
    "Case bug",
    "Other",
    "Kit fault: the kit's mtlvk lacks what the case needs",
]


def owner(name):
    return next(o for pat, o in OWNERS if re.search(pat, name))


def plain_cause(stage, reason, name=""):
    if stage == "kit":
        return PLAIN_CAUSES[6]
    if expected_plain_gap(name):
        return PLAIN_CAUSES[1]
    if stage == "wire":
        return PLAIN_CAUSES[0]
    if stage == "case":
        return PLAIN_CAUSES[4]
    if stage == "pixels":
        return PLAIN_CAUSES[3]
    if re.search(r"no render pipeline state|compute pipeline failed|draw refused", reason or ""):
        return PLAIN_CAUSES[2]
    return PLAIN_CAUSES[5]


def precheck_reason(rows, names):
    """The offline precheck's refusal for the pipeline made of these functions (same worker, all pipelines)."""
    for r in rows:
        fns = [f for f in (r.get("vertex"), r.get("fragment")) if f]
        if not r.get("ok") and r.get("reason") and fns and sorted(fns) == sorted(n for n in names if n):
            src = f" {r['_src']}" if r.get("_src") else ""
            return explain(r["reason"], r.get("header", "")) + f" (offline precheck{src})"
    return None


def parse_log(text, entries, requires=(), prechecked=()):
    """(stage, reason, details) of a failed case log."""
    # run.sh's own verdict on the kit (a modern_rt_ case on an mtlvk built without ray-tracing-test) comes first.
    m = re.search(r"(?m)^suite: kit fault: (.*)$", text)
    if m:
        return "kit", f"kit fault: {m[1].strip()}", []
    details = []
    for m in re.finditer(r"suite: \S+ (\S+) \((\d+),(\d+)\): expected (\[.*?\]) got (\[.*?\])", text):
        details.append(f"{m[1]} ({m[2]},{m[3]}): expected {m[4]} got {m[5]}")
    for m in re.finditer(r"suite: \S+ (\S+): MISMATCH (\d+) of (\d+) pixels within (\S+) tolerance (\S+)", text):
        details.append(f"{m[1]}: {m[2]}/{m[3]} pixels wrong within {m[4]} (tolerance {m[5]})")
    m = re.search(r"requires (.+?) \(no wire op yet\)", text)
    if m:
        return "wire", f"requires {m[1]} (no wire op yet)", details
    if re.search(r"op 0x10006: unknown request", text):
        return "wire", "requires marker reached (this mtlvk predates P_REQUIRE)", details
    if re.search(r"op 0x10006: invalid check label", text):
        # older mtlvk parsed the requirement name as a check label and refused its spaces
        want = (requires or [None])[0]
        return "wire", f"requires {want} (no wire op yet)" if want else "requires marker reached", details
    m = re.search(r"native AGX required, (RPS_NEW|CPS_NEW) \S+ (\S+) failed: (.*)", text)
    if m:
        names = m[2].split("/")
        cr = compiler_reason(entries, names)
        # the worker's refusal is logged on its own line, before mtlvk reports the failed import
        refused = "refused request" in m[3] or "native compiler refused request" in text
        if not cr and refused:
            cr = precheck_reason(prechecked, names)
        if cr or refused or "compiler" in m[3]:
            return "compiler", cr or "native compiler refused request", details + [f"pipeline {m[2]}: {cr or m[3]}"]
        return "runtime", f"{m[1]}: " + normalize(m[3]), details
    # from render's k19 a refused pipeline no longer ends the process: mtlvk logs it and the case runs on
    m = re.search(r"mtlvk: NATIVE REFUSAL: (.*)", text)
    if m:
        names = re.findall(r"s3d_\w+", m[1])
        n = len(re.findall(r"mtlvk: NATIVE REFUSAL: ", text))
        cr = compiler_reason(entries, names) if names else None
        refused = bool(re.search(r"refused request|compiler", m[1])) or "native compiler refused request" in text
        if not cr and refused and names:
            cr = precheck_reason(prechecked, names)
        more = [f"native refusal{'s' if n > 1 else ''} ({n}): {m[1][:300]}"]
        if cr or refused:
            return "compiler", cr or "native compiler refused request", details + more
        return "runtime", "native refusal: " + normalize(m[1]), details + more
    m = re.search(r"op 0x1000[23]: invalid check label", text)
    if m:
        return "case", "check label rejected by mtlvk (case bug: letters, digits and -_. only)", details
    for pat, stage in [(r"native AGX draw refused: (.*)", "runtime"),
                       (r"native AGX requires every draw, would skip (.*)", "runtime"),
                       (r"native command buffer \S+ refused: (.*)", "runtime"),
                       (r"native command buffer \S+ failed on GPU", "gpu"),
                       (r"command buffer \S+ status (\d+)", "gpu"),
                       (r"completion \d+ of \d+ timed out", "gpu")]:
        m = re.search(pat, text)
        if m:
            return stage, (m[0] if not m.groups() else m[0].split(": ", 1)[0] + ": " + m[1]), details
    if details:
        checks = sorted({d.split(" ")[0].rstrip(":") for d in details})
        return "pixels", "pixel mismatch in " + ", ".join(checks), details
    m = re.search(r"mtlvk selftest: FAIL: (.*)", text)
    if m:
        return "runtime", m[1], details
    for line in text.splitlines()[::-1]:
        if re.search(r"error|panicked|failed|refused", line, re.I):
            return "runtime", line.strip()[:300], details
    return "unknown", "no PASS line (crash or kill)", details


def native_pass(text):
    """run.sh's native PASS rule, applied again to a log: older kits' run.sh wanted one direct AGX import per
    pipeline, but mtlvk reuses an identical pipeline without a second import."""
    m = re.search(r"suite: \w+: (\d+) render pipelines", text)
    if not m or "mtlvk selftest: PASS" not in text or "lowered 0 " not in text or "NATIVE REFUSAL" in text:
        return False
    made = set(re.findall(r"mtlvk: render pipeline 0x[0-9a-f]+ (\S+?):", text))
    direct = set(re.findall(r"mtlvk: direct AGX (\S+)", text))
    return not (made - direct) and (int(m.group(1)) == 0 or bool(direct))


def chip_cells(per_case, chips):
    """{case: {chip: [rows]}} -> (column labels, {case: [cells]}): n/total per chip, one column if all chips agree."""
    cell = lambda rows: f"{sum(r['ok'] for r in rows)}/{len(rows)}" if rows else "—"
    table = {n: [cell(per.get(c, [])) for c in chips] for n, per in per_case.items()}
    if chips and all(len(set(v)) == 1 for v in table.values()):
        return [", ".join(chips)], {n: v[:1] for n, v in table.items()}
    return chips, table


def load_rows(d, prefix):
    per = {}
    for f in sorted(Path(d).glob(f"{prefix}-*.json")) if d else []:
        for r in json.loads(f.read_text()):
            chip = r.get("chip") or f.stem.split("-", 1)[1]
            per.setdefault(r["case"], {}).setdefault(chip, []).append(r)
    return per


def load_prechecks(specs):
    """--precheck values (DIR, or CHIP=DIR for one GPU) -> (the default dir, {case: {chip: rows}}). Each chip's rows
    come from its own dir when one is named, else from the default; each row records its dir's name (_src)."""
    dirs = {}
    for spec in specs:
        m = re.match(r"^((?:plain-)?g\w+)=(.+)$", str(spec))
        dirs[m[1] if m else None] = Path(m[2] if m else spec)
    rows = defaultdict(dict)
    for d in set(dirs.values()):
        for name, per in load_rows(d, "precheck").items():
            for chip, rs in per.items():
                if dirs.get(chip, dirs.get(None)) == d:
                    for r in rs:
                        r["_src"] = d.name
                    rows[name][chip] = rs
    return dirs.get(None), rows


def modern_section(modern, results, native, apple_dir, worker_dir=None):
    """The modern family: what each case needs from the wire, Apple's backend verdict per chip, the native compiler
    worker's verdict per chip, the GPU result."""
    apple, worker = load_rows(apple_dir, "apple"), load_rows(worker_dir, "precheck")
    order = lambda c: [*CHIPS, c].index(c)
    a_chips = sorted({c for per in apple.values() for c in per}, key=order)
    w_chips = sorted({c for per in worker.values() for c in per}, key=order)
    names = [m["name"] for m in modern]
    a_cols, a_cells = chip_cells({n: apple.get(n, {}) for n in names}, a_chips)
    w_cols, w_cells = chip_cells({n: worker.get(n, {}) for n in names}, w_chips)
    out = ["## Modern Metal features", ""]
    out.append("Each case has exact expected values. `wire` names the API the simulator wire does not carry yet "
               "(the replay fails there by design until it does). `Apple` is Apple's own backend (applegpu-nt) "
               "building every pipeline the case declares (classic and MTL4 scripts) for that GPU; `worker` is the "
               "native compiler worker on the pipelines the wire sends (render and compute); n/total. One column "
               "covers several chips when they agree. The GPU columns are the native run.")
    out.append("")
    out.append("| " + " | ".join(["case", "wire"] + [f"Apple {c}" for c in a_cols] + [f"worker {c}" for c in w_cols]
                                  + list(native)) + " |")
    out.append("|---|---|" + "---|" * (len(a_cols) + len(w_cols) + len(native)))
    errors, refusals = defaultdict(set), defaultdict(set)
    for m in modern:
        n = m["name"]
        wire_need = ", ".join(dict.fromkeys(m.get("requires") or [])) or "runs"
        cells = a_cells[n] + w_cells[n]
        for c in a_chips:
            for r in apple.get(n, {}).get(c, []):
                if not r["ok"]:
                    errors[(r["kind"], normalize(r["reason"] or ""))].add(f"{n} ({c})")
        for c in w_chips:
            for r in worker.get(n, {}).get(c, []):
                if not r["ok"]:
                    refusals[normalize(explain(r["reason"] or "", r.get("header")))].add(n)
        for c in native:
            r = results[n].get(c)
            cells.append("—" if not r else ("pass" if r[0] == "PASS" else r[1]))
        out.append(f"| `{n}` | {wire_need} | " + " | ".join(cells) + " |")
    out.append("")
    if errors:
        out.append("Apple backend errors:")
        out.append("")
        for (kind, reason), where in sorted(errors.items(), key=lambda kv: -len(kv[1])):
            out.append(f"- {kind}: `{reason}` — {', '.join(sorted(where))}")
        out.append("")
    if refusals:
        out.append(f"Native compiler worker refusals ({', '.join(w_chips)}):")
        out.append("")
        for reason, ns in sorted(refusals.items(), key=lambda kv: -len(kv[1])):
            out.append(f"- `{reason}` — {len(ns)} cases: {', '.join(sorted(ns))}")
        out.append("")
    needs = defaultdict(list)
    for m in modern:
        for f in dict.fromkeys(m.get("requires") or []):
            needs[f].append(m["name"])
    if needs:
        out.append("Wire ops the modern cases wait for (cases fail at their `requires` marker until then):")
        out.append("")
        for f, ns in sorted(needs.items(), key=lambda kv: -len(kv[1])):
            out.append(f"- **{f}** — {len(ns)} cases: {', '.join(ns)}")
        out.append("")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kit", type=Path, help="kit or build dir with manifest.json")
    p.add_argument("--run", action="append", default=[],
                   help="chip=out-dir[#regex]; repeat a chip to merge runs (a later run's result for a case wins; "
                        "#regex takes only matching cases from that run)")
    p.add_argument("--compiler-log", action="append", default=[], help="chip=jsonl")
    p.add_argument("--manifest", action="append", default=[], type=Path,
                   help="another kit whose manifest adds the cases the main kit lacks")
    p.add_argument("--precheck", action="append", default=[], metavar="[CHIP=]DIR",
                   help="build dir with precheck-<chip>.json; CHIP=DIR uses another dir for that GPU's runs "
                        "(the precheck of the worker its latest full run used)")
    p.add_argument("--apple", type=Path, help="build dir with apple-<chip>.json (default: --precheck, then the kit)")
    p.add_argument("--modern-precheck", type=Path, help="build dir with the modern cases' precheck-<chip>.json")
    p.add_argument("--title", default="3D Metal suite: native AGX failures")
    p.add_argument("--notes", type=Path, help="Markdown inserted after the table (root-cause pointers)")
    p.add_argument("-o", "--output", type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads((args.kit / "manifest.json").read_text())
    for extra in args.manifest:   # cases only another kit carries (e.g. a branch's new modern cases)
        have = {m["name"] for m in manifest}
        manifest += [m for m in json.loads((extra / "manifest.json").read_text()) if m["name"] not in have]
    cases = {m["name"]: m for m in manifest}
    logs = dict(r.split("=", 1) for r in args.compiler_log)
    runs = defaultdict(list)   # chip -> out dirs; a later dir's result for a case replaces an earlier one's
    for r in args.run:
        chip, d = r.split("=", 1)
        d, _, only = d.partition("#")
        runs[chip].append((Path(d), only))
    results = defaultdict(dict)   # case -> chip -> (verdict, stage, reason, details)
    args.precheck, prechecked = load_prechecks(args.precheck)
    for chip, (d, only) in ((c, x) for c, xs in runs.items() for x in xs):
        entries = compiler_entries(logs.get(chip))
        rows = {}
        if (d / "results.tsv").exists():
            for line in (d / "results.tsv").read_text().splitlines():
                f = line.split("\t")
                rows[f[0]] = f
        for name in cases:
            if name not in rows or (only and not re.search(only, name)):
                continue
            verdict = rows[name][1]
            log = d / "logs" / f"{name}.log"
            text = read_log(log)
            if verdict == "FAIL" and rows[name][2] == "0" and not chip.startswith("plain") and native_pass(text):
                verdict = "PASS"
            events = kernel_events(rows[name])
            if verdict == "PASS" and events:
                # kevents.py: the GPU recovered (or faulted) while this case ran, so its pixels do not count
                results[name][chip] = ("FAIL", "gpu", events, [events])
            elif verdict == "PASS":
                results[name][chip] = ("PASS", None, None, [])
            else:
                stage, reason, details = parse_log(text, entries, cases[name].get("requires", ()),
                                                   prechecked.get(name, {}).get(chip, []))
                if verdict == "TIMEOUT":
                    stage, reason = "gpu", "timeout (240 s) " + reason
                if events:
                    details = details + [events]
                results[name][chip] = (verdict, stage, reason, details)
    known = CHIPS
    native = [c for c in known if c in runs] + sorted(c for c in runs if c not in known and not c.startswith("plain"))
    plains = sorted((c for c in runs if c.startswith("plain")), key=lambda c: (known + [c]).index(c.removeprefix("plain-"))
                    if c.removeprefix("plain-") in known else 9)
    chips = native + plains
    out = [f"# {args.title}", ""]
    out.append(f"Kit: `{args.kit}` — {len(cases)} cases, "
               f"{sum(len(m['pipelines']) for m in manifest)} render pipelines, "
               f"{sum(len(m['checks']) for m in manifest)} pixel checks.")
    out.append("Each case runs in its own `mtlvk selftest` process (`MTLVK_TEST_SUITE`); the first refusal "
               "ends the case, so later features of a refused case are untested.")
    if any(len(xs) > 1 for xs in runs.values()):
        out.append("")
        out.append("Runs merged per GPU (a later run's result for a case wins):")
        for c, xs in runs.items():
            out.append(f"- {c}: " + "; ".join(f"`{d}`" + (f" (cases `{o}`)" if o else "") for d, o in xs))
    out.append("")
    # pass/fail table per family
    fams = []
    for m in manifest:
        if m["family"] not in fams:
            fams.append(m["family"])
    out.append("## Pass/fail per GPU")
    out.append("")
    head = lambda c: CHIP_GPU.get(c) or (f"plain {c.removeprefix('plain-')}" if c.startswith("plain") else c)
    out.append("| family | cases | " + " | ".join(head(c) for c in chips) + " |")
    out.append("|---|---|" + "---|" * len(chips))
    totals = defaultdict(int)
    for fam in fams + ["**total**"]:
        names = [n for n, m in cases.items() if fam == "**total**" or m["family"] == fam]
        cells = []
        for c in chips:
            ran = [n for n in names if c in results[n]]
            ok = sum(results[n][c][0] == "PASS" for n in ran)
            cells.append(f"{ok}/{len(ran)}" if ran else "—")
        out.append(f"| {fam} | {len(names)} | " + " | ".join(cells) + " |")
    out.append("")
    if args.notes:
        out.append(args.notes.read_text().rstrip())
        out.append("")
    # deduplicated failures across native GPUs
    groups = defaultdict(lambda: defaultdict(set))   # (stage, reason) -> chip -> cases
    sources = defaultdict(lambda: defaultdict(set))  # (stage, reason) -> offline precheck dir -> chips
    for name, per in results.items():
        for c in native:
            if c in per and per[c][0] != "PASS":
                core, _, tag = normalize(per[c][2]).partition(" (offline precheck")
                groups[(per[c][1], core.strip())][c].add(name)
                if tag.strip(" )"):
                    sources[(per[c][1], core.strip())][tag.strip(" )")].add(c)
    order = {"case": -2, "wire": -1, "compiler": 0, "runtime": 1, "gpu": 2, "pixels": 3, "unknown": 4}
    out.append("## Deduplicated failures (native AGX)")
    out.append("")
    out.append("Sorted by stage, then by number of cases. `GPUs` lists where it happened.")
    out.append("")
    for i, ((stage, reason), per) in enumerate(sorted(groups.items(), key=lambda kv: (
            order.get(kv[0][0], 9), -len(set().union(*kv[1].values()))))):
        allc = sorted(set().union(*per.values()))
        gpus = ", ".join(f"{c} ({len(per[c])})" for c in native if c in per)
        src = sources.get((stage, reason))
        src = (" (offline precheck " + "; ".join(f"{d} on {', '.join(c for c in native if c in cs)}"
                                                 for d, cs in sorted(src.items())) + ")") if src else ""
        out.append(f"{i + 1}. **[{stage}]** `{reason}`{src} — {len(allc)} cases; GPUs: {gpus}")
        def named(n):   # a missing-format refusal names the format per case
            raw = next((results[n][c][2] for c in native if c in results[n] and results[n][c][2]), "")
            key = re.match(r"'(\w+)'", raw)
            return f"{n} ({key[1]})" if key else n
        out.append(f"   - cases: {', '.join(named(n) for n in allc)}")
    out.append("")
    # pixel details, once per case with the GPUs it shows on
    px = [n for n, per in sorted(results.items()) if any(c in per and per[c][1] == "pixels" for c in native)]
    if px:
        out.append("## Pixel mismatches (native AGX)")
        out.append("")
        for name in px:
            per = results[name]
            on = [c for c in native if c in per and per[c][1] == "pixels"]
            first = per[on[0]][3]
            same = [c for c in on if per[c][3] == first]
            out.append(f"- `{name}` on {', '.join(on)} — {cases[name]['about']}")
            for d in first[:8]:
                out.append(f"  - {d}")
            for c in on:
                if c not in same:
                    out.append(f"  - on {c} instead:")
                    for d in per[c][3][:4]:
                        out.append(f"    - {d}")
        out.append("")
    if plains:
        out.append("## Translation reference (plain) failures")
        out.append("")
        out.append("These cases also fail on the translation build (mtlvk-plain, SPIR-V) on the same driver. Plain is "
                   "the reference, so each cause below has an owner; only the API gaps are expected until their lane "
                   "lands the wire op.")
        out.append("")
        bad = sorted({n for n, per in results.items() for c in plains if c in per and per[c][0] != "PASS"})
        causes = defaultdict(list)
        for n in bad:
            on = [c for c in plains if c in results[n] and results[n][c][0] != "PASS"]
            causes[plain_cause(*results[n][on[0]][1:3], n)].append((n, on))
        for cause in sorted(causes, key=lambda k: PLAIN_CAUSES.index(k) if k in PLAIN_CAUSES else 9):
            out.append(f"### {cause} ({len(causes[cause])})")
            out.append("")
            for n, on in causes[cause]:
                v, stage, reason, details = results[n][on[0]]
                nat = ", ".join(f"{c} {'pass' if results[n].get(c, ('—',))[0] == 'PASS' else results[n].get(c, (None, '—'))[1]}"
                                for c in native if c in results[n])
                who = f"expected: {expected_plain_gap(n)}" if expected_plain_gap(n) else f"owner: {owner(n)}"
                out.append(f"- `{n}` ({who}) on {', '.join(on)}: {reason} (native: {nat or 'not run'})")
                for d in details[:3]:
                    out.append(f"  - {d}")
            out.append("")
        if not bad:
            out.append("None.")
            out.append("")
    if args.precheck:
        out.append("## Offline compiler precheck (all pipelines, not just the first per case)")
        out.append("")
        per_chip = {}
        for f in sorted(args.precheck.glob("precheck-*.json")):
            chip = f.stem.split("-", 1)[1]
            rows = json.loads(f.read_text())
            reasons = defaultdict(set)
            for r in rows:
                if not r["ok"]:
                    reasons[normalize(explain(r["reason"] or "", r.get("header")))].add(r["case"])
            per_chip[chip] = (len(rows), sum(r["ok"] for r in rows), {k: sorted(v) for k, v in reasons.items()})
        groups_ = defaultdict(list)
        for chip, val in per_chip.items():
            groups_[json.dumps(val, sort_keys=True)].append(chip)
        for key, chips_ in groups_.items():
            total, ok, reasons = json.loads(key)
            out.append(f"- {', '.join(chips_)}{' (identical)' if len(chips_) > 1 else ''}: {ok}/{total} pipelines compile")
            for reason, cs in sorted(reasons.items(), key=lambda kv: -len(kv[1])):
                out.append(f"  - `{reason}` — {len(cs)} cases: {', '.join(cs)}")
        out.append("")
    modern = [m for m in manifest if m["family"] == "modern"]
    if modern:
        out.extend(modern_section(modern, results, native, args.apple or args.precheck or args.kit,
                                  args.modern_precheck))
    out.append("## Case index")
    out.append("")
    out.append("| case | about | " + " | ".join(chips) + " |")
    out.append("|---|---|" + "---|" * len(chips))
    for name, m in cases.items():
        cells = []
        for c in chips:
            r = results[name].get(c)
            cells.append("—" if not r else ("pass" if r[0] == "PASS" else f"{r[1]}"))
        out.append(f"| `{name}` | {m['about']} | " + " | ".join(cells) + " |")
    args.output.write_text("\n".join(out) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    raise SystemExit(main())

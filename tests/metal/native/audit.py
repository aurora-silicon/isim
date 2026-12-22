"""Check a complete native mtlvk pass log. Screenshots and kernel logs are separate evidence."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

BUFFER = re.compile(r"mtlvk: native (submitting|completed) (0x[0-9a-f]+) draws (\d+) dispatches (\d+) conn (\d+)")
ERROR = re.compile(r"\b(?:refusal|refused|failed|skipped|skipping|fallback|would skip|device lost|error)\b", re.I)


def check(ok, why):
    if not ok:
        raise ValueError(why)


# Deferred compilation can re-enter the wire handler and hit create_new on
# the first stage. Only accept that exact diagnostic for a verified capture.
REPEAT = re.compile(r"mtlvk: capture (render|compute) 0x([0-9a-f]+): "
                    r"/var/tmp/boot-\d{8}T\d{6}Z/out/native/capture/boot0/"
                    r"\2-(vert|compute)\.metallib: File exists \(os error 17\)")


def load_captures(directory):
    records = {}
    files = set()
    for path in directory.glob("*.txt"):
        pid = path.stem
        # The upper 64 bits encode the connection. Pipeline log lines omit it.
        check(re.fullmatch(r"[0-9a-f]{1,16}", pid), f"invalid connection-zero ID {pid}")
        stages = re.findall(r"^(vert|frag|compute): (.+)$", path.read_text(), re.M)
        kinds = [stage for stage, _ in stages]
        check(kinds in (["vert"], ["vert", "frag"], ["compute"]), f"bad stages for {pid}")
        inputs = [path, path.with_suffix(".state")]
        inputs.extend(directory / f"{pid}-{stage}.metallib" for stage in kinds)
        dynamic = directory / f"{pid}-dylib.metallibs"
        if dynamic.exists():
            inputs.append(dynamic)
        hashes = []
        for source in inputs:
            check(source.stat().st_size, f"empty input {source}")
            with source.open("rb") as f:
                if source.suffix == ".metallib":
                    check(f.read(4) == b"MTLB", f"bad library {source}")
                    f.seek(0)
                hashes.append(hashlib.file_digest(f, "sha256").digest())
        records[pid] = (dict(stages), tuple(hashes))
        files.update(inputs)
    check(files == set(directory.iterdir()), "incomplete or unexpected capture files")
    return records


def audit(lines, capture=None):
    """Require one native import per render state unless captures prove identical reuse.

    Pass the capture directory of a single renderer connection (connection zero).
    The raw log does not identify connections on its render state lines, so
    ambiguous IDs or extra captures make the check fail.
    """
    records = load_captures(capture) if capture is not None else {}
    # With captures, consume each import once and only permit later states with
    # byte-identical inputs. Without captures keep requiring one import per state.
    imported = set()
    awaiting = Counter()
    seen_ids = set()
    reused = request_hashes = 0
    pipeline_total = None
    kernel_names = Counter()
    pending = {}
    direct = Counter()
    created = Counter()
    starts = summaries = completed = draws = dispatches = kernels = 0
    for n, line in enumerate(lines, 1):
        line = line.rstrip("\n")
        if capture is not None and (repeat := REPEAT.fullmatch(line)):
            kind, pid, stage = repeat.groups()
            first = "vert" if kind == "render" else "compute"
            check(pid in records and stage == first and stage in records[pid][0], "wrong capture for retry")
            continue
        if ERROR.search(line):
            raise ValueError(f"line {n}: {line}")
        if line == "mtlvk: native AGX only, translation disabled":
            starts += 1
        if line.startswith("mtlvk startup:") and "lowered " in line:
            if not re.search(r"\blowered 0 \(0 ms in the translator\), from the cache dir: "
                             r"0 lowerings, 0 render records\b", line):
                raise ValueError(f"line {n}: translation or cached shader record")
            summaries += 1
            if match := re.search(r" pipelines (\d+) ", line):
                pipeline_total = int(match[1])
        if line.startswith("mtlvk: direct AGX "):
            name = line.removeprefix("mtlvk: direct AGX ")
            # Current runtimes name the kernel. Older captures logged the local size.
            if re.fullmatch(r"kernel \S.*", name) or re.fullmatch(r"\S+ local \[\d+, \d+, \d+\]", name):
                kernels += 1
                kernel_names[name[7:] if name.startswith("kernel ") else name.split(" local [")[0]] += 1
            else:
                direct[name] += 1
                if capture is not None:
                    awaiting[name] += 1
        if line.startswith("mtlvk: render pipeline "):
            match = re.fullmatch(r"mtlvk: render pipeline 0x([0-9a-f]+) (.+): colors (.*)", line)
            if not match:
                raise ValueError(f"line {n}: malformed pipeline record")
            pid, name, details = match.groups()
            if pid in seen_ids and capture is not None:
                raise ValueError(f"line {n}: ambiguous pipeline ID {pid}")
            created[name] += 1
            if capture is not None:
                seen_ids.add(pid)
                check(pid in records, f"missing capture {pid}")
                stages, hashes = records[pid]
                vertex, fragment = name.split("/", 1)
                expected = {"vert": vertex}
                if fragment:
                    expected["frag"] = fragment
                check(stages == expected, f"capture name mismatch {pid}")
                # Current pass logs also cover linked functions, absent from old captures.
                details, tag, digest = details.partition(" request-sha256=")
                if tag:
                    check(re.fullmatch("[0-9a-f]{64}", digest), f"bad request digest {pid}")
                    request_hashes += 1
                formats = re.sub(r" \([0-9.]+ ms\)(?= framebuffer fetch$|$)", "", details)
                key = (name, formats, hashes, digest)
                if awaiting[name]:
                    awaiting[name] -= 1
                    imported.add(key)
                elif key in imported:
                    reused += 1
                else:
                    raise ValueError(f"line {n}: no prior native inputs for {pid} {name}")
        if not line.startswith(("mtlvk: native submitting", "mtlvk: native completed")):
            continue
        record = BUFFER.fullmatch(line)
        if not record:
            raise ValueError(f"line {n}: incomplete command buffer record")
        op, cb, nd, nc, conn = record.groups()
        if capture is not None and conn != "0":
            raise ValueError("capture audit requires connection zero")
        key = (conn, cb)
        work = (int(nd), int(nc))
        if op == "submitting":
            if key in pending:
                raise ValueError(f"line {n}: duplicate live command buffer {key}")
            pending[key] = work
        else:
            if pending.pop(key, None) != work:
                raise ValueError(f"line {n}: unmatched completion {key}")
            completed += 1
            draws += work[0]
            dispatches += work[1]
    if starts != 1 or summaries == 0:
        raise ValueError("expected one native-only session and translation counters")
    if capture is not None:
        check(request_hashes in (0, len(seen_ids)), "partial request digests")
        captured = Counter()
        for pid, (stages, _) in records.items():
            if pid not in seen_ids:
                check("compute" in stages, f"unmatched render capture {pid}")
                captured[stages["compute"]] += 1
        check(kernel_names == captured, "capture set differs from imported kernels")
        if any(awaiting.values()) or pipeline_total != sum(direct.values()) + kernels:
            raise ValueError("unmatched import or pipeline total")
    if not created or (capture is None and created != direct) or not draws or (dispatches and not kernels):
        raise ValueError("missing direct pipeline or draw evidence")
    if pending:
        raise ValueError(f"{len(pending)} unfinished command buffers")
    totals = dict(render_pipelines=sum(created.values()), compute_pipelines=kernels,
                  completed=completed, draws=draws, dispatches=dispatches)
    if capture is not None:
        totals.update(render_imports=sum(direct.values()), reused=reused, request_hashes=request_hashes)
    return totals


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--capture", type=Path, help="single-connection capture directory, e.g. capture/boot0")
    args = parser.parse_args()
    try:
        with args.log.open() as lines:
            print(json.dumps(audit(lines, args.capture)))
    except (ValueError, OSError) as e:
        parser.error(str(e))

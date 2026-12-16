#!/usr/bin/env python3
"""Move the checked Xgc helper after main for Borealis' single body upload.

Usage: relocate.py g15s 12/g15s.fragment.text body.agx --mesa /path/to/mesa
Reads adjacent GPU_METADATA and GPU_LD_MD. The constant program stays separate.
"""
import argparse
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from hashlib import sha256
from pathlib import Path

from bindings import decode
from extract import CHIPS

# Helper symbol, main entry, SHA-256 of __text and the two metadata sections
# (912 bytes GPU_METADATA followed by GPU_LD_MD) for capture 0x12.
LAYOUTS = {
    "agx3b": (0x1200, 0x3700,
              "e827dc31ca55578109d89d06137fbd7c46d7eeacfc0440db3a92caa9358a83ac",
              "c1e11d349feca4f8d45b22a92d03ffb0fbe5dab01842166c17d9670be309507a"),
    "agx3c": (0x1140, 0x35c0,
              "b115626a885a97d3f2968da52237b3c57b4745d4d2069e6b640709c43e2ee8e8",
              "4234f79e38c363eaee1f4dfc9408aca5c7b3db61d618678273ae08c37b09e9f2"),
}


def forms_by_byte(table):
    """Index candidate forms by the first byte's fixed bits."""
    buckets = [[] for _ in range(256)]
    for i, (name, _, size, root) in enumerate(table["forms"]):
        start, count = table["nodes"][root][:2]
        fixed = table["fixeds"][start:start + count]
        for byte, bucket in enumerate(buckets):
            if all(word or byte & mask == value & 255 for word, mask, value in fixed):
                bucket.append((i, name, size, root))
    return buckets


@lru_cache(maxsize=2)
def isa(mesa, arch):
    source = mesa / "src/aurora/compiler/agx3_compose"
    spec = spec_from_file_location("agx3_table", source / "agx3_table.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    table = module.load(source / f"{arch}_tables.txt")
    return module.Decoder(table), forms_by_byte(table)


def instructions(code, decoder, buckets):
    pc = 0
    while pc < len(code):
        matches = [(form, name, n, result[1]) for form, name, n, root in buckets[code[pc]]
                   if pc + n <= len(code) and decoder.fixed_ok(root, raw := code[pc:pc + n])
                   and (result := decoder.decode(raw, [form]))]
        if len(matches) != 1:
            raise ValueError(f"unknown or ambiguous instruction at {pc:#x}")
        form, name, size, fields = matches[0]
        yield pc, form, name, size, fields
        pc += size


def pixel_protocol(ops, release):
    """The loader and fragment each release their own disjoint classes."""
    waits = released = 0
    gate = final = False
    for name, mask in ops:
        if final or not mask or mask & ~0x2ff:
            raise ValueError("invalid pixel protocol")
        if name == "pixwait":
            if not gate:
                if mask != 0x200:
                    raise ValueError("missing pixel gate")
                gate = True
            elif mask & (0x200 | released):
                raise ValueError("unexpected pixel wait")
            else:
                waits |= mask
        elif name == "pixrel":
            final = bool(mask & 0x200)
            classes = mask & 0xff
            if classes & (released | release) or classes & ~waits:
                raise ValueError("unowned or duplicate pixel release")
            released |= classes
        else:
            raise ValueError("unknown pixel operation")
    if not gate or not final or waits != released or (released | release) != 0x2ff:
        raise ValueError("incomplete pixel release")


def pixel_loader(chip, code, layout, mesa):
    """Encode the complementary loader PIXREL with the fragment's ISA form."""
    arch = "agx3c" if chip == "g17s" else "agx3b"
    decoder, buckets = isa(mesa, arch)
    ops = []
    release_form = None
    for _, form, name, _, fields in instructions(code, decoder, buckets):
        if name in ("pixwait", "pixrel"):
            ops.append((name, fields[14]))
            if name == "pixrel":
                release_form = form
    if release_form is None:
        raise ValueError("missing fragment PIXREL")
    release = int(layout["pixel_release_mask"], 16)
    pixel_protocol(ops, release)
    # Borealis uses an unscheduled release with no scoreboard waits.
    data = (bytes.fromhex("070254") + release.to_bytes(2, "little") + b"\x00"
            if arch == "agx3b" else (7 | release << 3).to_bytes(2, "little") + bytes.fromhex("00040000"))
    result = decoder.decode(data, [release_form])
    if not result or result[1][14] != release or decoder.C.compose(release_form, result[1]) != data:
        raise ValueError("loader PIXREL did not round-trip")
    return data


def walk(code, decoder, buckets, helper=None):
    """Decode exactly one function. Only main may call the outlined helper."""
    starts, targets, calls = set(), set(), []
    last = None
    for pc, form, name, size, fields in instructions(code, decoder, buckets):
        starts.add(pc)
        if name != "nop":
            last = name
        if name in ("b", "bn", "bl"):
            # These images use only signed 48-bit byte offsets from the current PC.
            if size != 10 or fields[11]:
                raise ValueError(f"unexpected branch mode at {pc:#x}")
            target = pc + (fields[0] ^ (1 << 47)) - (1 << 47)
            if name == "bl":
                if target != helper:
                    raise ValueError(f"unexpected call at {pc:#x}")
                calls.append((pc, form, fields))
            else:
                targets.add(target)
    if targets - starts or last != ("cndret" if helper is None else "end"):
        raise ValueError("invalid branch target or function terminator")
    return calls


def relocate(chip, path, mesa):
    if path.name != f"{chip}.fragment.text":
        raise ValueError("expected the batch fragment text for this chip")
    arch = "agx3c" if chip == "g17s" else "agx3b"
    helper, main, text_hash, metadata_hash = LAYOUTS[arch]
    text = path.read_bytes()
    metadata = path.with_suffix(".GPU_METADATA").read_bytes()
    linker = path.with_suffix(".GPU_LD_MD").read_bytes()
    if (sha256(text).hexdigest() != text_hash or len(metadata) != 912
            or sha256(metadata + linker).hexdigest() != metadata_hash
            or decode(metadata, linker, "fragment", "Xgc")["main_offset_bytes"] != main):
        raise ValueError("unrecognized Xgc text or metadata")

    decoder, buckets = isa(mesa, arch)
    body = bytearray(text[main:])
    tail = text[helper:main]
    calls = walk(body, decoder, buckets, helper - main)
    walk(tail, decoder, buckets)
    if len(calls) != 12:
        raise ValueError("expected exactly 12 helper calls")

    body.extend(b"\x06\x00" * ((-len(body) % 64) // 2))
    for pc, form, fields in calls:
        fields[0] = len(body) - pc
        encoded = decoder.C.compose(form, fields)
        if not encoded or len(encoded) != 10:
            raise ValueError(f"cannot re-encode call at {pc:#x}")
        body[pc:pc + 10] = encoded

    # Decode the entire result again, including alignment NOPs. Check all call
    # locations, forms and scheduling fields as well as the new destinations.
    if walk(body, decoder, buckets, len(body)) != calls:
        raise ValueError("relocated calls did not round-trip")
    walk(tail, decoder, buckets)
    return body + tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mesa", type=Path, required=True, help="Borealis Mesa source tree")
    args = parser.parse_args()
    try:
        result = relocate(args.chip, args.input, args.mesa)
        with args.output.open("xb") as output:
            output.write(result)
    except (ImportError, OSError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()

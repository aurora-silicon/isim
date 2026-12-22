#!/usr/bin/env python3
"""Set keys in a Godot project.godot (or export_presets.cfg-style) file.

Usage: patch_project.py FILE section key=value [section key=value ...]
Each triple sets `key=value` in `[section]`: an existing single-line `key=` line in that section is replaced, otherwise
the key is added right after the section header; a missing section is appended. Values are written verbatim (quote
strings yourself: name='"Truck Town"').
"""
import sys


def patch(path, sets):
    lines = open(path, encoding="utf-8").read().split("\n")
    for section, kv in sets:
        key = kv.split("=", 1)[0]
        head = "[%s]" % section
        try:
            start = lines.index(head)
        except ValueError:
            if lines and lines[-1] != "":
                lines.append("")
            lines += [head, "", kv]
            continue
        end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("[") and lines[i].endswith("]")), len(lines))
        hit = next((i for i in range(start + 1, end) if lines[i].startswith(key + "=")), None)
        if hit is not None:
            lines[hit] = kv
        else:
            at = start + 1
            if at < len(lines) and lines[at] == "":
                at += 1
            lines.insert(at, kv)
    open(path, "w", encoding="utf-8").write("\n".join(lines))


if __name__ == "__main__":
    args = sys.argv[2:]
    if not args or len(args) % 2:
        sys.exit(__doc__)
    patch(sys.argv[1], [(args[i], args[i + 1]) for i in range(0, len(args), 2)])

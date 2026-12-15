#!/usr/bin/env python3
"""prune-darling-root.py: delete everything in a Darling install that the iOS simulator host does not use.

usage: prune-darling-root.py [--apply] [--keep-list FILE ...] [--keep-glob GLOB ...] ROOT

ROOT is either a DESTDIR (containing opt/x86sim/darling or opt/isim/darling), an install prefix (containing
libexec/darling) or the Darling root itself (libexec/darling). Keep lists hold paths relative to the Darling root,
one per line, optionally followed by a tab and a reason (work/keep-safe.txt). Directories in a keep list keep only
themselves, not their contents (list the files); a path ending in /** keeps the whole tree.

Dry run by default: prints the totals and the biggest removals. --apply deletes files and symlinks outside the
keep set, then removes directories that became empty (the skeleton directories below always stay).
Outside the Darling root, the prefix's bin/darling, bin/darlingserver and libexec/darling's sibling ELF pieces
(mldr, arm64host, libarm64jit.so) are always kept: everything under the prefix that is not under libexec/darling
is left alone.
"""
import argparse, fnmatch, os, stat, sys
from pathlib import Path

SKELETON = ["dev", "proc", "tmp", "var", "etc", "private", "private/etc", "private/var", "private/var/tmp",
            "private/var/log", "private/var/run", "private/var/db", "private/tmp", "Volumes", "Users",
            "Library", "Library/Preferences", "System", "System/Library", "usr", "usr/lib", "usr/libexec",
            "bin", "sbin"]
# installed by build-darling.sh / prep.rs heal(): never prune these even if a keep list lacks them
ALWAYS = ["usr/lib/darling/libkqueue_sim.dylib", "usr/lib/dyld", "usr/libexec/darling/mldr",
          "usr/libexec/darling/arm64host", "usr/libexec/darling/libarm64jit.so"]

def find_root(p: Path) -> Path:
    for c in [p / "libexec/darling", p / "opt/x86sim/darling/libexec/darling", p / "opt/isim/darling/libexec/darling"]:
        if (c / "usr/lib").is_dir():
            return c
    if (p / "usr/lib").is_dir() and (p / "System").is_dir():
        return p
    sys.exit(f"{p}: no Darling root found")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--keep-list", action="append", default=[])
    ap.add_argument("--keep-glob", action="append", default=[])
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    root = find_root(Path(a.root).resolve())
    if not a.keep_list:
        a.keep_list = [str(Path(__file__).resolve().parent / "keep-safe.txt")]
    keep, trees = set(ALWAYS), []
    for kl in a.keep_list:
        for line in open(kl):
            rel = line.split("\t")[0].strip().strip("/")
            if not rel or rel.startswith("#"):
                continue
            if rel.endswith("/**"):
                trees.append(rel[:-3].rstrip("/") + "/")
            else:
                keep.add(rel)
    # a kept path keeps its parent directories
    dirs_keep = set(SKELETON)
    for k in list(keep):
        parts = k.split("/")
        for i in range(1, len(parts)):
            dirs_keep.add("/".join(parts[:i]))

    def kept(rel):
        return rel in keep or any(rel.startswith(t) for t in trees) or any(fnmatch.fnmatch(rel, g) for g in a.keep_glob)

    rm, kept_n, kept_b, rm_b = [], 0, 0, 0
    for dp, dns, fns in os.walk(root):
        for n in fns + [d for d in dns if os.path.islink(os.path.join(dp, d))]:
            full = os.path.join(dp, n)
            rel = os.path.relpath(full, root)
            st = os.lstat(full)
            if kept(rel):
                kept_n += 1; kept_b += st.st_size
            else:
                rm.append((st.st_size, rel)); rm_b += st.st_size
        dns[:] = [d for d in dns if not os.path.islink(os.path.join(dp, d))]
    print(f"root: {root}")
    print(f"keep: {kept_n} entries, {kept_b/1e6:.1f} MB; remove: {len(rm)} entries, {rm_b/1e6:.1f} MB")
    missing = sorted(k for k in keep if not os.path.lexists(root / k) and k not in ALWAYS)
    if missing:
        print(f"kept paths missing from this root ({len(missing)}):")
        for m in missing[:50]:
            print("  " + m)
    for s, r in sorted(rm, reverse=True)[:a.top]:
        print(f"  rm {s/1e6:8.2f} MB  {r}")
    if not a.apply:
        print("dry run: pass --apply to delete")
        return
    for _, rel in rm:
        os.unlink(root / rel)
    # remove directories that are now empty, deepest first, except kept/skeleton ones
    removed_dirs = 0
    for dp, dns, fns in os.walk(root, topdown=False):
        rel = os.path.relpath(dp, root)
        if rel == "." or rel in dirs_keep or kept(rel):
            continue
        try:
            os.rmdir(dp); removed_dirs += 1
        except OSError:
            pass
    print(f"deleted {len(rm)} files/symlinks and {removed_dirs} empty directories")

if __name__ == "__main__":
    main()

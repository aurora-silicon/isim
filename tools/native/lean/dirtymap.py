#!/usr/bin/env python3
"""dirtymap.py <pid> [<pid>...] [--top N]: where a process's private dirty lives, from /proc/<pid>/smaps.

Groups every mapping's Private_Dirty (+ swap) by what it is, so malloc / CoreAnimation / shared-cache COW tuning
can be aimed and then A/B measured:
  cache-DATA   private dirty inside the dyld shared cache file mappings (COW of __DATA/__AUTH: per-process floor)
  memfd:<name> Darling memfds (Mach VM objects, IOSurfaces, the simfb ring)
  file:<base>  other file-backed COW (dylibs outside the cache, mldr, plists)
  stack        [stack] and thread stacks (anon maps whose VmFlags carry 'gd' guard neighbours are counted as anon)
  anon         anonymous memory (malloc zones, CA backing stores unless IOSurface-backed, Mach VM allocations)
For a native isim run it in the holder namespace as build.sh measure does:
  nsenter --preserve-credentials -t $($ISIM_WORK/bin/darling --pid) -U -m -- python3 dirtymap.py <pid>
"""
import collections, os, sys


def parse(pid):
    groups = collections.Counter()
    sizes = collections.Counter()
    name = None
    cur = None
    with open("/proc/%d/smaps" % pid) as f:
        for line in f:
            first = line.split(None, 1)[0]
            if "-" in first and not first.endswith(":"):
                parts = line.split()
                path = parts[5] if len(parts) > 5 else ""
                rest = " ".join(parts[5:])
                if "dyld_sim_shared_cache" in rest or "dyld_shared_cache" in rest:
                    cur = "cache-DATA"
                elif rest.startswith("/memfd:"):
                    cur = "memfd:" + rest[len("/memfd:"):].split(" (deleted)")[0][:40]
                elif rest == "[stack]":
                    cur = "stack"
                elif rest.startswith("["):
                    cur = rest
                elif path:
                    cur = "file:" + os.path.basename(rest)[:40]
                else:
                    cur = "anon"
                continue
            if first in ("Private_Dirty:", "Swap:"):
                kb = int(line.split()[1])
                groups[cur] += kb
            elif first == "Size:":
                sizes[cur] += int(line.split()[1])
    try:
        name = open("/proc/%d/cmdline" % pid, "rb").read().split(b"\0")[0].decode(errors="replace").rsplit("/", 1)[-1]
    except OSError:
        name = "?"
    return name, groups, sizes


def main():
    top = 12
    pids = []
    a = sys.argv[1:]
    while a:
        x = a.pop(0)
        if x == "--top":
            top = int(a.pop(0))
        else:
            pids.append(int(x))
    for pid in pids:
        name, g, s = parse(pid)
        tot = sum(g.values())
        print("%d %s: private dirty+swap %.1f MB" % (pid, name, tot / 1024))
        for k, v in g.most_common(top):
            if v < 64:
                break
            print("   %8.1f MB  %5.1f%%  %-44s (mapped %.0f MB)" % (v / 1024, 100.0 * v / max(tot, 1), k, s[k] / 1024))


if __name__ == "__main__":
    main()

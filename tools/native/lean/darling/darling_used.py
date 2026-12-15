#!/usr/bin/env python3
"""Which files of a Darling install a running isim/x86sim simulator uses.

Read-only: walks /proc of the descendants of a darlingserver (maps, exe, fds), maps the
paths back into the Darling install, then closes the set over Mach-O load commands
(LC_LOAD_DYLIB & co, LC_LOAD_DYLINKER, @rpath/@loader_path) inside the install root.

  darling_used.py collect --server PID --prefix DIR --install DIR -o used-raw.json
  darling_used.py closure --root DIR [--install DIR] used-raw.json -o used-files.txt
  darling_used.py sizes --root DIR used-files.txt          # breakdown used vs total
"""
import argparse, json, os, plistlib, stat, struct, sys
from collections import defaultdict

# ---------------------------------------------------------------- collect

def children(pid):
    out = []
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            try:
                with open(f"/proc/{pid}/task/{t}/children") as f:
                    out += [int(x) for x in f.read().split()]
            except OSError:
                pass
    except OSError:
        pass
    return out

def tree(root):
    seen, todo = [], [root]
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.append(p)
        todo += children(p)
    return seen

def collect(a):
    install = os.path.realpath(a.install)
    lower = os.path.join(install, "libexec/darling")
    prefix = os.path.realpath(a.prefix)
    alias = [p for p in (a.alias or [])]  # other spellings of the install root (/opt/x86sim/darling)
    procs, used = [], defaultdict(set)

    def classify(path, why):
        path = path.replace(" (deleted)", "")
        if path.startswith("/memfd:"):
            name = path[len("/memfd:"):]
            if name.endswith(".dylib"):
                used["usr/lib/system/" + name].add(why + ":memfd")
            return
        for al in alias:
            if path == al or path.startswith(al + "/"):
                path = install + path[len(al):]
        if path.startswith(prefix + "/"):
            rel = path[len(prefix) + 1:]
            if os.path.lexists(os.path.join(lower, rel)):
                used[rel].add(why)
            else:
                used["@prefix-only/" + rel].add(why)
        elif path.startswith(lower + "/"):
            used[path[len(lower) + 1:]].add(why)
        elif path.startswith(install + "/"):
            used["@install/" + path[len(install) + 1:]].add(why)

    for pid in tree(a.server):
        try:
            exe = os.readlink(f"/proc/{pid}/exe")
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = f.read().split(b"\0")
            argv0 = argv[0].decode(errors="replace").strip()
        except OSError:
            continue
        procs.append({"pid": pid, "exe": exe, "argv0": argv0})
        classify(exe, f"exe")
        # Mach-O programs run under mldr: argv0 is the guest path (/sbin/launchd, /usr/libexec/...)
        if argv0.startswith("/") and not argv0.startswith("/Volumes/"):
            classify(prefix + argv0, "argv0")
        try:
            with open(f"/proc/{pid}/maps") as f:
                for line in f:
                    parts = line.split(None, 5)
                    if len(parts) == 6 and parts[5].startswith("/"):
                        classify(parts[5].rstrip("\n"), "map")
        except OSError:
            pass
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    classify(os.readlink(f"/proc/{pid}/fd/{fd}"), "fd")
                except OSError:
                    pass
        except OSError:
            pass
    json.dump({"install": install, "lower": lower, "prefix": prefix, "procs": procs,
               "used": {k: sorted(v) for k, v in sorted(used.items())}}, open(a.o, "w"), indent=1)
    print(f"{len(procs)} processes, {len(used)} install paths", file=sys.stderr)

# ---------------------------------------------------------------- Mach-O

LC_REQ = 0x80000000
DYLIB_CMDS = {0xc: "load", 0x80000018: "weak", 0x8000001f: "reexport", 0x20: "lazy", 0x80000023: "upward"}
LC_LOAD_DYLINKER, LC_RPATH, LC_ID_DYLIB = 0xe, 0x8000001c, 0xd

def macho_slices(data):
    if len(data) < 8:
        return []
    m = struct.unpack(">I", data[:4])[0]
    if m in (0xcafebabe, 0xcafebabf):
        n = struct.unpack(">I", data[4:8])[0]
        if n > 64:  # java class files share the magic
            return []
        out = []
        for i in range(n):
            if m == 0xcafebabe:
                cpu, sub, off, size, al = struct.unpack(">iiIII", data[8 + i * 20: 28 + i * 20])
            else:
                cpu, sub, off, size, al, _ = struct.unpack(">iiQQII", data[8 + i * 32: 40 + i * 32])
            out.append((cpu, data[off: off + size]))
        return out
    lm = struct.unpack("<I", data[:4])[0]
    if lm in (0xfeedfacf, 0xfeedface):
        return [(struct.unpack("<i", data[4:8])[0], data)]
    return []

CPU = {7: "i386", 0x01000007: "x86_64", 12: "arm", 0x0100000c: "arm64", 0x0200000c: "arm64_32"}

def macho_info(data):
    """-> (archs, deps[(kind,name)], rpaths, dylinker, filetype) or None"""
    sl = macho_slices(data)
    if not sl:
        return None
    archs, deps, rpaths, dyld, ftype = [], [], [], None, None
    for cpu, d in sl:
        archs.append(CPU.get(cpu, hex(cpu)))
        magic = struct.unpack("<I", d[:4])[0]
        if magic not in (0xfeedfacf, 0xfeedface):
            continue
        hdr = 32 if magic == 0xfeedfacf else 28
        _, _, _, ft, ncmds, _, _ = struct.unpack("<IiiIIII", d[:28])
        ftype = ft
        off = hdr
        for _ in range(ncmds):
            if off + 8 > len(d):
                break
            cmd, size = struct.unpack("<II", d[off: off + 8])
            if size < 8:
                break
            def lcstr(o):
                s = d[off + o: off + size]
                return s.split(b"\0", 1)[0].decode(errors="replace")
            if cmd in DYLIB_CMDS:
                deps.append((DYLIB_CMDS[cmd], lcstr(struct.unpack("<I", d[off + 8: off + 12])[0])))
            elif cmd == LC_RPATH:
                rpaths.append(lcstr(struct.unpack("<I", d[off + 8: off + 12])[0]))
            elif cmd == LC_LOAD_DYLINKER:
                dyld = lcstr(struct.unpack("<I", d[off + 8: off + 12])[0])
            off += size
    seen = set()
    deps = [x for x in deps if not (x in seen or seen.add(x))]
    return archs, deps, list(dict.fromkeys(rpaths)), dyld, ftype

# ---------------------------------------------------------------- in-root path resolution

class Root:
    def __init__(self, root):
        self.root = os.path.realpath(root)

    def walk(self, rel, links=None, depth=0):
        """Resolve rel (in-root, no leading /) following symlinks inside the root.
        Returns (resolved_rel or None, set of symlink rels traversed)."""
        links = set() if links is None else links
        parts = [p for p in rel.split("/") if p not in ("", ".")]
        cur = []
        i = 0
        while i < len(parts):
            p = parts[i]
            if p == "..":
                if cur:
                    cur.pop()
                i += 1
                continue
            cand = "/".join(cur + [p])
            full = os.path.join(self.root, cand)
            if os.path.islink(full):
                if depth > 40:
                    return None, links
                links.add(cand)
                t = os.readlink(full)
                if t.startswith("/"):
                    # absolute targets are guest paths; /Volumes/SystemRoot is the Linux host: leave
                    if t.startswith("/Volumes/SystemRoot"):
                        return None, links
                    newrel = t.lstrip("/")
                else:
                    newrel = "/".join(cur + [t])
                rest = "/".join(parts[i + 1:])
                return self.walk(newrel + ("/" + rest if rest else ""), links, depth + 1)
            if not os.path.lexists(full):
                return None, links
            cur.append(p)
            i += 1
        return "/".join(cur), links

    def isfile(self, rel):
        return os.path.isfile(os.path.join(self.root, rel)) and not os.path.islink(os.path.join(self.root, rel))

def framework_dir(rel):
    parts = rel.split("/")
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].endswith((".framework", ".bundle", ".app", ".xpc", ".plugin", ".kext")):
            return "/".join(parts[: i + 1])
    return None

DEV_DIRS = ("Headers", "PrivateHeaders", "Modules")

def closure(a):
    raw = json.load(open(a.raw))
    R = Root(a.root)
    install = os.path.realpath(a.install) if a.install else None
    keep = {}           # rel -> reason
    why = defaultdict(set)
    missing = defaultdict(set)
    todo = []

    def add(rel, reason):
        res, links = R.walk(rel)
        for l in links:
            keep.setdefault(l, "symlink")
        if res is None:
            missing[rel].add(reason)
            return None
        if res not in keep or keep[res] == "symlink":
            keep[res] = reason
            todo.append(res)
        why[res].add(reason)
        return res

    for rel, reasons in raw["used"].items():
        if rel.startswith("@"):
            continue
        add(rel, "runtime:" + ",".join(reasons))
    for extra in (a.extra or []):
        for line in open(extra):
            line = line.split("#", 1)[0].strip()
            if line:
                r = add(line.lstrip("/"), "extra:" + os.path.basename(extra))
                # a directory in an extras list keeps its whole tree
                if r is not None and os.path.isdir(os.path.join(R.root, r)):
                    for dp, dns, fns in os.walk(os.path.join(R.root, r)):
                        for n in fns + [d for d in dns if os.path.islink(os.path.join(dp, d))]:
                            add(os.path.relpath(os.path.join(dp, n), R.root), "extra-tree:" + os.path.basename(extra))

    graph = {}
    while todo:
        rel = todo.pop()
        full = os.path.join(R.root, rel)
        if not os.path.isfile(full):
            continue
        try:
            with open(full, "rb") as f:
                head = f.read(4)
                if struct.unpack(">I", head)[0] not in (0xcafebabe, 0xcafebabf) and struct.unpack("<I", head)[0] not in (0xfeedfacf, 0xfeedface):
                    continue
                f.seek(0)
                data = f.read()
        except (OSError, struct.error):
            continue
        info = macho_info(data)
        if not info:
            continue
        archs, deps, rpaths, dyld, ftype = info
        loader_dir = os.path.dirname(rel)
        exp_rpaths = []
        for rp in rpaths:
            rp = rp.replace("@loader_path", "/" + loader_dir).replace("@executable_path", "/" + loader_dir)
            exp_rpaths.append(rp.lstrip("/"))
        edges = []
        if dyld:
            r = add(dyld.lstrip("/"), "dylinker-of:" + rel)
            edges.append(("dylinker", dyld, r))
        for kind, name in deps:
            cands = []
            if name.startswith("@rpath/"):
                cands = [os.path.join(rp, name[len("@rpath/"):]) for rp in exp_rpaths]
            elif name.startswith("@loader_path/") or name.startswith("@executable_path/"):
                cands = [os.path.join(loader_dir, name.split("/", 1)[1])]
            else:
                cands = [name.lstrip("/")]
            r = None
            for c in cands:
                if R.walk(c)[0] is not None:
                    r = add(c, f"{kind}-dep-of:{rel}")
                    break
            if r is None:
                missing[name].add(f"{kind}-dep-of:{rel}")
            edges.append((kind, name, r))
        graph[rel] = {"archs": archs, "edges": edges}

    # bundle resources of used bundles (Info.plist, Resources/*, version symlinks), not headers/modules
    bundles = set()
    for rel in list(keep):
        b = framework_dir(rel)
        if b:
            bundles.add(b)
    for b in sorted(bundles):
        top = os.path.join(R.root, b)
        for dp, dns, fns in os.walk(top):
            relb = os.path.relpath(dp, R.root)
            dns[:] = [d for d in dns if d not in DEV_DIRS and not os.path.islink(os.path.join(dp, d))]
            for n in fns + [d for d in os.listdir(dp) if os.path.islink(os.path.join(dp, d))]:
                r = os.path.join(relb, n)
                if n in DEV_DIRS or n.endswith(".tbd"):
                    continue
                full = os.path.join(R.root, r)
                if os.path.islink(full):
                    keep.setdefault(r, "symlink")
                elif r not in keep:
                    # nested Mach-O images not on the closure (other plugins/helpers) are not kept
                    try:
                        with open(full, "rb") as f:
                            h = f.read(4)
                        if len(h) == 4 and (struct.unpack("<I", h)[0] in (0xfeedfacf, 0xfeedface) or struct.unpack(">I", h)[0] in (0xcafebabe, 0xcafebabf)):
                            continue
                    except OSError:
                        continue
                    keep[r] = "bundle-resource:" + b
    with open(a.o, "w") as out:
        for rel in sorted(keep):
            out.write(f"{rel}\t{keep[rel]}\n")
    json.dump({"graph": graph, "missing": {k: sorted(v) for k, v in missing.items()}},
              open(a.o + ".graph.json", "w"), indent=1)
    print(f"keep {len(keep)} paths; missing {len(missing)} names", file=sys.stderr)

# ---------------------------------------------------------------- sizes

def area(rel):
    p = rel.split("/")
    if rel.startswith("System/Library/Frameworks/") or rel.startswith("System/Library/PrivateFrameworks/"):
        sub = "/".join(p[:4])
        return sub
    if rel.startswith("usr/lib/system/"):
        return "usr/lib/system"
    for pre in ("usr/lib/python", "usr/lib/ruby", "usr/lib/perl", "System/Library/Perl", "Library/Python",
                "usr/share/man", "usr/include", "usr/lib/swift", "usr/share", "usr/libexec", "usr/lib",
                "usr/bin", "usr/sbin", "bin", "sbin", "System/Library", "Library", "private", "Developer"):
        if rel.startswith(pre + "/") or rel == pre:
            return pre
    return p[0]

def sizes(a):
    R = os.path.realpath(a.root)
    keep = set()
    for line in open(a.list):
        keep.add(line.split("\t", 1)[0])
    tot = defaultdict(lambda: [0, 0]); kept = defaultdict(lambda: [0, 0])
    for dp, dns, fns in os.walk(R):
        for n in fns + [d for d in dns if os.path.islink(os.path.join(dp, d))]:
            full = os.path.join(dp, n)
            rel = os.path.relpath(full, R)
            st = os.lstat(full)
            ar = area(rel)
            sz = st.st_size if stat.S_ISREG(st.st_mode) else 0
            tot[ar][0] += sz; tot[ar][1] += 1
            if rel in keep:
                kept[ar][0] += sz; kept[ar][1] += 1
    rows = sorted(tot.items(), key=lambda kv: -kv[1][0])
    T = [sum(v[0] for v in tot.values()), sum(v[1] for v in tot.values())]
    K = [sum(v[0] for v in kept.values()), sum(v[1] for v in kept.values())]
    print(f"TOTAL\t{T[0]/1e6:.1f} MB\t{T[1]} files\tkept {K[0]/1e6:.1f} MB\t{K[1]} files")
    lim = a.top
    for ar, (s, n) in rows[:lim]:
        k = kept.get(ar, [0, 0])
        print(f"{ar}\t{s/1e6:.2f}\t{n}\t{k[0]/1e6:.2f}\t{k[1]}")
    if a.json:
        json.dump({"total": T, "kept": K, "areas": {k: {"bytes": v[0], "files": v[1], "kept_bytes": kept.get(k, [0, 0])[0], "kept_files": kept.get(k, [0, 0])[1]} for k, v in tot.items()}}, open(a.json, "w"), indent=1)

def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect"); c.add_argument("--server", type=int, required=True); c.add_argument("--prefix", required=True)
    c.add_argument("--install", required=True); c.add_argument("--alias", action="append"); c.add_argument("-o", required=True)
    c.set_defaults(f=collect)
    c = sp.add_parser("closure"); c.add_argument("--root", required=True); c.add_argument("--install")
    c.add_argument("--extra", action="append", help="file of extra in-root paths (boot code, launchd jobs)")
    c.add_argument("raw"); c.add_argument("-o", required=True); c.set_defaults(f=closure)
    c = sp.add_parser("sizes"); c.add_argument("--root", required=True); c.add_argument("list"); c.add_argument("--top", type=int, default=60)
    c.add_argument("--json"); c.set_defaults(f=sizes)
    a = ap.parse_args(); a.f(a)

if __name__ == "__main__":
    main()

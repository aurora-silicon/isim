#!/usr/bin/env python3
"""x86Sim: the committed guest binaries (Mach-O under host/ and tests/) match their sources
(tests/ci/guest-binaries.toml maps each to its sources and build command).

  tests/ci/guest_binaries.py [--base REV]
  tests/ci/guest_binaries.py --built SCRIPT PLATFORM NAME ...   the build scripts: SCRIPT (in build/) just made NAMEs
  tests/ci/guest_binaries.py --record BINARY ...                the build scripts: BINARYs were just made
  tests/ci/guest_binaries.py --accept GROUP WHY                 by hand: GROUP's binaries stand for the sources as they
                                                                are now, though not rebuilt (a comment-only change)

Always (the whole tree, so a merge that brings a source without its binary is found too):
  - tests/ci/guest-binaries.lock has, for each committed Mach-O, its sha256 and the hash of the sources and the build
    commands it was made from. Both are what is in the tree: a source changed since, or another binary, is an error.
    Only the build scripts (and --accept) write the file.
  - a group names every file its sources include by "name"
  - every committed Mach-O is in a group of guest-binaries.toml (or its fixtures)
  - each binary is built for the platform its directory is for (arm64 = iOS simulator, arm64-tvos = tvOS simulator, ...;
    host/simhost/simhost and simhost-arm64 are macOS, x86_64 and arm64)
  - the source hashes committed beside xcrt, simswt and coremlc (*.src, which x86sim compares to decide whether to
    rebuild) are those of the sources
Against REV (the working tree compared with a pull request's base; default: the merge commit's first parent in a
pull_request run, nothing in another Actions run, else the merge base with origin/main):
  - a binary changes only with a source of its group
  - a changed binary carries no builder's home directory (the build scripts build in a fixed directory)

A deliberate exception to the last (a rebuild of unchanged source that fixes an older build) is a line in the pull request's description or a commit message of the change:
  Guest-binaries: <group> <why>
CI cannot rebuild the binaries itself: their SDKs (sdks/) come from each developer's Xcode.xip."""
import fnmatch, hashlib, json, os, re, struct, subprocess, sys, tomllib
from fitlib import ROOT, base_rev, error, git, tracked, warning

CONFIG = "tests/ci/guest-binaries.toml"
LOCK = "tests/ci/guest-binaries.lock"
LOCK_HEAD = """\
# What each committed guest binary was built from (tests/ci/guest_binaries.py): its path, its sha256, the hash of its
# group's sources and build commands. Written by the build scripts, not by hand; after a merge conflict here, rebuild.
# A reason at the end of a line: the binary was not rebuilt for these sources (guest_binaries.py --accept).
"""
SHIMS, DIAG, SIMHOST = "build/mac-build-arm64-shims.sh", "build/mac-build-diag.sh", "build/mac-build-simhost.sh"
INCLUDE = re.compile(r'(?m)^[ \t]*#[ \t]*(?:include|import|embed)[ \t]+"([^"]+)"')
MAGIC = {b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}
CPU = {0x0100000C: "arm64", 0x01000007: "x86_64"}
PLATFORM = {1: "macOS", 2: "iOS", 3: "tvOS", 4: "watchOS", 7: "iOS simulator", 8: "tvOS simulator",
            9: "watchOS simulator", 11: "visionOS", 12: "visionOS simulator"}
VERSION_MIN = {0x24: 1, 0x25: 2, 0x2F: 3, 0x30: 4}  # LC_VERSION_MIN_* -> platform
HOME = re.compile(rb"/(?:home|Users)/[^/\0\s]+/[\x21-\x7e]+")


def is_macho(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return f.read(4) in MAGIC


def macho(path):
    """(cpu, platform) of a thin 64-bit Mach-O, or None for another kind"""
    with open(os.path.join(ROOT, path), "rb") as f:
        data = f.read()
    if data[:4] != b"\xcf\xfa\xed\xfe":
        return None
    cpu, _, _, ncmds = struct.unpack_from("<iiii", data, 4)
    off, platform = 32, None
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, off)
        if cmd == 0x32:  # LC_BUILD_VERSION
            platform = struct.unpack_from("<I", data, off + 8)[0]
        elif cmd in VERSION_MIN:
            platform = VERSION_MIN[cmd]
        off += size
    return CPU.get(cpu & 0xFFFFFFFF, hex(cpu)), platform


def expected(path):
    """the (cpu, platform) a binary's place says it is for"""
    if path == "host/simhost/simhost":
        return "x86_64", 1
    if path == "host/simhost/simhost-arm64":
        return "arm64", 1
    if path.endswith(".mac"):
        return "arm64", 1
    for key, p in (("tvos", 8), ("watchos", 9), ("xros", 12)):
        if re.search(r"(?:arm64-|-)%s\b" % key, path):
            return "arm64", p
    return "arm64", 7


def pattern(glob):
    """a glob of guest-binaries.toml as a regex: * and [..] in one component, {n} a name (the same each time)"""
    out, named = "", False
    for tok in re.findall(r"\{n\}|\*|\[[^]]*\]|[^*[{]+|.", glob):
        if tok == "{n}":
            out += "(?P=n)" if named else "(?P<n>[^/]+?)"
            named = True
        elif tok == "*":
            out += "[^/]*"
        elif tok.startswith("["):
            out += tok
        else:
            out += re.escape(tok)
    return re.compile(out + r"\Z")


def groups(config, files):
    """[(name, build, binaries, sources)] with the {n} groups expanded over the binaries they match"""
    out = []
    for g in config["group"]:
        bins = [pattern(b) for b in g["binaries"]]
        if "{n}" not in g["name"]:
            srcs = [pattern(s) for s in g["sources"]]
            out.append((g["name"], g["build"], [f for f in files if any(b.match(f) for b in bins)],
                        [f for f in files if any(s.match(f) for s in srcs)]))
            continue
        found = {m["n"] for f in files for b in bins if (m := b.match(f))}
        names = sorted(n for n in found if not any(fnmatch.fnmatchcase(n, x) for x in g.get("except", [])))
        for n in names:
            sub = lambda t: pattern(t.replace("{n}", n))
            b2, s2 = [sub(b) for b in g["binaries"]], [sub(s) for s in g["sources"]]
            out.append((g["name"].replace("{n}", n), g["build"].replace("{n}", n),
                        [f for f in files if any(b.match(f) for b in b2)], [f for f in files if any(s.match(f) for s in s2)]))
    return out


def tree_hash(d):
    """build/mac-build-arm64-shims.sh's hash of a directory's files: cat $(LC_ALL=C ls -p | grep -v /) | sha256sum"""
    h = hashlib.sha256()
    for name in sorted(os.listdir(d), key=os.fsencode):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:16]


def stamps():
    """(stamp file, the hash it must hold, source) for the binaries x86sim rebuilds when their sources change"""
    out = []
    for d, stamp in (("host/xcrt", "xcrt.src"), ("host/simswt", "libsimswt.src")):
        h = tree_hash(os.path.join(ROOT, d))
        out += [(os.path.join(d, a, stamp), h, d) for a in sorted(os.listdir(os.path.join(ROOT, d)))
                if a.startswith("arm64") and os.path.isfile(os.path.join(ROOT, d, a, stamp))]
    with open(os.path.join(ROOT, "host/coremlc/coremlc.m"), "rb") as f:
        out.append(("host/coremlc/arm64/coremlc.src", hashlib.sha256(f.read()).hexdigest()[:16], "host/coremlc/coremlc.m"))
    return out


def read(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return f.read()


def recipe(build):
    """the commands of a group's build line, without comments: the target's case in the shims script, or all of a script
    that builds one kind of thing. Empty for the test programs (one script with a line for each)"""
    if m := re.match(re.escape(SHIMS) + r" (\w+)", build):
        text = read(SHIMS).decode()
        case = re.search(r"(?ms)^%s\)$(.*?)^(?:\w+|\*)\)" % m[1], text)
        if not case:
            raise SystemExit(f"{SHIMS} has no case {m[1]}), which {CONFIG} names")
        text = case[1]
    elif m := re.match("|".join(map(re.escape, (DIAG, SIMHOST))), build):
        text = read(m[0]).decode()
    else:
        return b""
    return "\n".join(ln for ln in text.split("\n") if ln.strip() and not ln.lstrip().startswith("#")).encode()


def sources_hash(build, srcs):
    h = hashlib.sha256(recipe(build))
    for f in sorted(srcs):
        h.update(f"\0{f}\0{hashlib.sha256(read(f)).hexdigest()}".encode())
    return h.hexdigest()[:16]


def unlisted(srcs, files):
    """(source, name) of the quoted includes that are a file of the tree, but not one of the group's sources. A name is
    looked for beside its source and, as the build scripts unpack a group's files into one directory, anywhere"""
    have, out = set(srcs), []
    tails = {}
    for f in files:
        tails.setdefault(os.path.basename(f), []).append(f)
    for s in srcs:
        for name in INCLUDE.findall(read(s).decode("utf-8", "replace")):
            beside = os.path.normpath(os.path.join(os.path.dirname(s), name))
            found = [beside] if beside in files else \
                [f for f in tails.get(os.path.basename(name), []) if ("/" + f).endswith("/" + os.path.normpath(name))]
            if found and not have.intersection(found):
                out.append((s, found[0]))
    return out


def lock_read():
    """{binary: (sha256, sources, why)}"""
    out = {}
    if os.path.isfile(os.path.join(ROOT, LOCK)):
        for ln in read(LOCK).decode().split("\n"):
            if ln and not ln.startswith("#"):
                path, sha, src, *why = ln.split(" ", 3)
                out[path] = (sha, src, why[0] if why else "")
    return out


def lock_write(lock):
    with open(os.path.join(ROOT, LOCK), "w") as f:
        f.write(LOCK_HEAD + "".join(" ".join(filter(None, (p, *lock[p]))) + "\n" for p in sorted(lock)))


def record(gs, pick, why=""):
    """writes the lock's lines of the binaries for which pick(group's name, build line, binary); returns them"""
    lock, done = lock_read(), []
    for name, build, bins, srcs in gs:
        for b in bins:
            if pick(name, build, b):
                lock[b] = (hashlib.sha256(read(b)).hexdigest(), sources_hash(build, srcs), why)
                done.append(b)
    known = {b for _, _, bins, _ in gs for b in bins}
    lock_write({b: v for b, v in lock.items() if b in known})
    return done


def writer(argv, config):
    """--built, --record, --accept"""
    # a source or binary that is new and not in the index yet counts too (git add comes after the build)
    files = sorted({*tracked(), *(p for p in git("ls-files", "-oz", "--exclude-standard").split("\0")
                                  if p and not p.startswith("external/"))})
    gs, (what, *args) = groups(config, files), argv
    if what == "--built":
        script, platform, *names = args
        ids = {"ios": 7, "tvos": 8, "watchos": 9, "xros": 12}
        lines = [re.compile(re.escape(f"build/{script} {n}") + r"(?!\w)") for n in names]
        done = record(gs, lambda g, build, b: expected(b)[1] == ids[platform] and any(r.match(build) for r in lines))
    elif what == "--record":
        paths = {os.path.relpath(os.path.abspath(a), ROOT) for a in args}
        done = record(gs, lambda g, build, b: b in paths)
    else:
        if len(args) != 2 or not args[1].strip() or args[0] not in [g[0] for g in gs]:
            raise SystemExit(f"--accept GROUP WHY: a group of {CONFIG} and the reason, in one argument each")
        done = record(gs, lambda g, build, b: g == args[0], " ".join(args[1].split()))
    print(f"{LOCK}: {len(done)} recorded" + "".join(f"\n  {b}" for b in done))
    return 0


def notes(base):
    """Guest-binaries: lines of the change (commit messages since base, the pull request's description) -> groups"""
    text = ""
    try:
        text += git("log", "--format=%B", f"{base}..HEAD")
    except subprocess.CalledProcessError:
        pass
    ev = os.environ.get("GITHUB_EVENT_PATH")
    if ev and os.path.isfile(ev):
        with open(ev) as f:
            text += "\n" + ((json.load(f).get("pull_request") or {}).get("body") or "")
    return {g for line in re.findall(r"(?im)^\s*Guest-binaries:\s*(\S+)", text) for g in line.split(",")}


def main(argv):
    with open(os.path.join(ROOT, CONFIG), "rb") as f:
        config = tomllib.load(f)
    if argv[1:2] and argv[1] in ("--built", "--record", "--accept"):
        return writer(argv[1:], config)
    files = tracked()
    machos = [f for f in files if is_macho(f)]
    gs = groups(config, files)
    fixtures = [pattern(p) for p in config.get("fixtures", [])]
    owner = {}
    bad = 0
    for name, build, bins, srcs in gs:
        for b in bins:
            owner.setdefault(b, []).append(name)
        if not bins:
            bad += 1
            error(CONFIG, None, f"group {name}: no committed binary matches its binaries (moved or renamed?)")
        if not srcs:
            bad += 1
            error(bins[0] if bins else CONFIG, None, f"no committed source for {', '.join(bins) or name} (group {name} of "
                                                   f"{CONFIG}): commit the source it is built from, and its line in "
                                                   f"the build script")
    lock, fileset = lock_read(), set(files)
    for name, build, bins, srcs in gs:
        for s, inc in unlisted(srcs, fileset):
            bad += 1
            error(CONFIG, None, f"group {name}: {s} includes {inc}, which is not among the group's sources: add it")
        want = sources_hash(build, srcs)
        wrong = [b for b in bins if b in lock and lock[b][0] != hashlib.sha256(read(b)).hexdigest()]
        stale = [b for b in bins if b not in lock or lock[b][1] != want]
        for these, why in ((wrong, "not the binary that was recorded when it was built"),
                           ([b for b in stale if b not in wrong], "built from other sources than the ones in the tree")):
            if these:
                bad += 1
                error(these[0], None, f"{', '.join(these)}: {why} ({LOCK}). Rebuild every platform's with {build} and "
                                      f"commit the binaries and {LOCK}. If only comments changed and the binary stays "
                                      f"as it is: tests/ci/guest_binaries.py --accept {name} '<why>'")
    for b in sorted(set(lock) - set(owner)):
        bad += 1
        error(LOCK, None, f"{b} is recorded but not in the tree: remove its line")
    for m in machos:
        if any(p.match(m) for p in fixtures):
            continue
        if m not in owner:
            bad += 1
            error(m, None, f"a committed Mach-O that {CONFIG} does not know: add a group naming its sources and the "
                           f"command that builds it (build/mac-build-arm64-shims.sh / mac-build-arm64-tests.sh)")
        elif len(owner[m]) > 1:
            bad += 1
            error(m, None, f"in more than one group of {CONFIG}: {', '.join(owner[m])}")
        got = macho(m)
        want = expected(m)
        if got and (got[0] != want[0] or got[1] != want[1]):
            bad += 1
            error(m, None, f"built for {got[0]} {PLATFORM.get(got[1], got[1])}, but its directory is for {want[0]} "
                           f"{PLATFORM[want[1]]} (dyld_sim loads only its own platform's Mach-Os): rebuild it with "
                           f"X86SIM_PLATFORM set for that directory")
    for stamp, h, src in stamps():
        with open(os.path.join(ROOT, stamp)) as f:
            have = f.read().strip()
        if have != h:
            bad += 1
            error(stamp, 1, f"records sources {have}, but {src} hashes to {h}: rebuild with "
                            f"build/mac-build-arm64-shims.sh {os.path.basename(src).split('.')[0]} for each X86SIM_PLATFORM")

    base = base_rev(argv)
    if base is None:
        if not os.environ.get("GITHUB_EVENT_NAME"):
            warning(None, "no base to compare with (no origin/main): only the whole-tree checks ran; pass --base REV")
    else:
        # the working tree, not HEAD: a local run sees the change before it is committed (CI's tree is HEAD)
        changed = set(git("diff", "--name-only", "--no-renames", base, "--").split())
        ok = notes(base)
        for name, build, bins, srcs in gs:
            cb, cs = [b for b in bins if b in changed], [s for s in srcs if s in changed]
            noted = name in ok or "all" in ok
            if cb and not cs and srcs and not noted:
                bad += 1
                error(cb[0], None, f"{', '.join(cb)} changed without any of its sources ({', '.join(srcs)}): commit "
                                   f"the source it was built from, or if this rebuilds unchanged source (an older "
                                   f"build fixed), say so in the pull request: 'Guest-binaries: {name} <why>'")
            for b in cb:
                with open(os.path.join(ROOT, b), "rb") as f:
                    home = HOME.search(f.read())
                if home:
                    bad += 1
                    error(b, None, f"carries a builder's path ({home.group().decode(errors='replace')}): build it "
                                   f"with {build}, which builds in a fixed directory so the binary is the same on "
                                   f"every machine")
    if bad:
        print(f"guest binaries: {bad} problem(s). Each committed binary is what its sources build ({CONFIG}).")
        return 1
    print(f"guest binaries: {len(machos)} Mach-Os in {len(gs)} groups match their sources and platforms"
          + (f" (compared with {base})" if base else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

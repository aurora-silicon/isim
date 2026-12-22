#!/usr/bin/env python3
"""x86Sim: architecture rules, "only these files may do X" (tests/ci/arch-rules.toml).

  tests/ci/arch_lint.py [--base REV]  fail on a match outside a rule's allowed files; files allowed since REV are
                                      warnings (a reviewer's call)
  tests/ci/arch_lint.py --sites    every match, allowed or not (to review a rule's allowlist)

Each [[rule]] has a name, a regex (Python syntax, matched per line), the files it applies to (globs; * crosses
directories), the files allowed to match (allow, each with a comment saying why) and what to do instead (fix). A rule
may also have `lookup`, the regex of a command that finds processes: fine by itself, a match where what it found is
signalled (signalled() below)."""
import fnmatch, os, re, sys, tomllib
from fitlib import ROOT, at, base_rev, error, is_shell, text, tracked, warning

RULES = "tests/ci/arch-rules.toml"
# comments: a rule is about what the code does, not what its comments mention (a whole-line comment, or a trailing
# "# ..." / "// ..." after whitespace)
COMMENT = re.compile(r"\s*(?:#(?!!)|//|/\*|\*|--)")
TRAILING = re.compile(r"\s(?:#|//)\s.*$")


# signalled(): a statement's end, a signal sent (kill -0 only asks), a name given a value, a shell function's start
STATEMENT = re.compile(r";|&&|\|\||\bdo\b|\bthen\b")
SIGNAL = re.compile(r"""(?<![\w.-])kill\b(?!\s+(?:-0|-s\s+0)\b)|\bkillpg\b|\b(?:os|process|libc|signal)(?:\.|::)kill\b""")
ASSIGN = re.compile(r"(?<![\w$.-])(\w+)\+?=(?!=)|\bfor\s+(?:await\s+)?(?:\(?\s*(?:const|let|var)\s+)?(\w+)\s+(?:in|of)\b"
                    r"|\b(?:read|mapfile|readarray)\s+(?:-\w+\s+)*(\w+)|\b(?:let|const|var)\s+(?:mut\s+)?(\w+)|^\s*(\w+)\s*=(?!=)")
FUNCTION = re.compile(r"^\s*(?:function\s+)?([\w-]+)\s*\(\)")


def signalled(body, lookup, shell):
    """The lines of BODY that signal what LOOKUP found: in the same statement (kill $(pgrep ...), pgrep ... | xargs kill),
    through a variable it was put in or passed on to, or, in shell, through a function that prints it. The file is read
    once from top to bottom, statement by statement; a name given another value is clean again. What goes through a file,
    an argument or another script is not seen."""
    found, printers, function, lines = set(), set(), None, []
    use = (r"\$\{?%s\b" if shell else r"(?<![\w.])%s\b")
    holds = lambda s: (lookup.search(s) or any(re.search(use % re.escape(v), s) for v in found)
                       or any(re.search(r"(?:\$\(|`)\s*%s(?![\w-])" % re.escape(f), s) for f in printers))
    for n, line in enumerate(body.splitlines(), 1):
        if COMMENT.match(line):
            continue
        line = TRAILING.sub("", line)
        if shell:
            started = FUNCTION.match(line)
            function = started.group(1) if started else function
            if function and lookup.search(line):
                printers.add(function)
            if line.startswith("}") or started and line.rstrip().endswith("}"):
                function = None
        for s in STATEMENT.split(line) if shell else [line]:
            dirty = bool(holds(s))
            if dirty and SIGNAL.search(s):
                lines.append(n)
            for m in ASSIGN.finditer(s):
                name = next(filter(None, m.groups()))
                (found.add if dirty else found.discard)(name)
    return sorted(set(lines))


def applies(path, globs):
    return any(g == "shell" and is_shell(path) or fnmatch.fnmatchcase(path, g) for g in globs)


def main():
    with open(os.path.join(ROOT, RULES), "rb") as f:
        rules = tomllib.load(f)["rule"]
    files = tracked()
    base = base_rev(sys.argv)
    old = at(base, RULES) if base else None
    # the files each rule allowed before the change (None: nothing to compare with)
    allowed_before = {r["name"]: set(r.get("allow", [])) for r in tomllib.loads(old)["rule"]} if old else None
    bad = 0
    for rule in rules:
        if allowed_before is not None:
            for path in sorted(set(rule.get("allow", [])) - allowed_before.get(rule["name"], set())):
                warning(RULES, f"[{rule['name']}] {path} newly allowed: reviewer, check its reason ({rule['fix']})")
        rx = re.compile(rule["pattern"])
        lookup = re.compile(rule["lookup"]) if "lookup" in rule else None
        allow = set(rule.get("allow", []))
        exclude = rule.get("exclude", [])
        seen = set()
        for path in files:
            if not applies(path, rule["files"]) or applies(path, exclude):
                continue
            body = text(path)
            if body is None or not (rx.search(body) or lookup and lookup.search(body)):
                continue
            sent = signalled(body, lookup, is_shell(path, body)) if lookup else ()
            for n, line in enumerate(body.splitlines(), 1):
                if n not in sent and (COMMENT.match(line) or not rx.search(TRAILING.sub("", line))):
                    continue
                seen.add(path)
                if "--sites" in sys.argv:
                    print(f"{rule['name']}: {'allowed ' if path in allow else ''}{path}:{n}: {line.strip()[:140]}")
                elif path not in allow:
                    bad += 1
                    error(path, n, f"[{rule['name']}] {rule['fix']}")
        for path in sorted(allow - seen):
            warning(RULES, f"[{rule['name']}] {path} no longer matches: remove it from the rule's allow list")
    if bad:
        print(f"architecture rules: {bad} match(es) outside the files allowed to do this. Use the shared helper the "
              f"message names; if this file really is a new legitimate site, add it to {RULES} with a comment saying "
              f"why (the reviewer decides).")
        return 1
    print(f"architecture rules: {len(rules)} rules, no new sites")
    return 0


if __name__ == "__main__":
    sys.exit(main())

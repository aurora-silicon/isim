#!/bin/sh
# x86Sim: the change-fit checks CI runs on every pull request (.github/workflows/ci.yml, job fit). Seconds, no phone,
# no SDK; each failure says what to do.
#   tests/ci/fit.sh [--base REV]   (REV: what the change is compared with; default the merge base with origin/main)
#   env_knobs.py      every X86SIM_* / MTLVK_* setting the code reads is documented
#   arch_lint.py      "only these files may do X" (arch-rules.toml): cgroup membership, the Darwin SDK path,
#                     kill by pattern, /tmp in scripts; test_arch_lint.py tries the kill rule
#   guest_binaries.py each committed guest binary was built from the sources in the tree, on every platform
#                     (guest-binaries.toml, guest-binaries.lock); test_guest_binaries.py tries it on a stale one
#   pr_body.py        (warning only) the pull request's description has the template's checklist
# Every check runs; the status is a failure when any failed.
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1
rc=0
for c in "env_knobs.py $*" "arch_lint.py $*" test_arch_lint.py "guest_binaries.py $*" test_guest_binaries.py test_phonequeue.py pr_body.py; do
	# shellcheck disable=SC2086 # $c is a script and its arguments
	python3 $c || rc=1
done
exit $rc

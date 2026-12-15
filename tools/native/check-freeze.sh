#!/bin/bash
# isim native: can this host suspend a device (tools/native/run.sh --scope, then run.sh suspend/resume)?
# Read-only apart from one short-lived test: it starts `sleep` in a transient systemd --user scope in a test slice,
# freezes and thaws the slice, tries memory.reclaim on it, then stops that scope (only the unit it made).
# Exit status 0 when freeze/thaw works; reclaim is reported but optional (suspend works without it).
# usage: tools/native/check-freeze.sh
set -u
ok=0 bad=0 warn=0
pass() { echo "ok    $*"; ok=$((ok + 1)); }
fail() { echo "FAIL  $*"; bad=$((bad + 1)); }
note() { echo "warn  $*"; warn=$((warn + 1)); }

[ "$(stat -fc %T /sys/fs/cgroup 2>/dev/null)" = cgroup2fs ] && pass "cgroup v2 at /sys/fs/cgroup" \
	|| fail "/sys/fs/cgroup is not cgroup2 (the freezer here needs the unified hierarchy)"
command -v systemd-run >/dev/null && command -v systemctl >/dev/null && pass "systemd-run, systemctl present" \
	|| fail "no systemd-run/systemctl"
v=$(systemctl --version 2>/dev/null | sed -n '1s/^systemd \([0-9]*\).*/\1/p')
[ -n "$v" ] && [ "$v" -ge 246 ] && pass "systemd $v (unit freeze/thaw since 246)" || fail "systemd ${v:-?} < 246: no systemctl freeze"
st=$(systemctl --user is-system-running 2>/dev/null)
[ -n "$st" ] && [ "$st" != offline ] && pass "user manager reachable ($st)" \
	|| fail "systemctl --user not reachable (no user manager/D-Bus; XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-unset}; loginctl enable-linger?)"
U=/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service
if [ -d "$U" ]; then
	[ -e "$U/cgroup.freeze" ] && pass "$U has cgroup.freeze" || fail "no cgroup.freeze in $U (kernel without the v2 freezer)"
	ctl=$(cat "$U/cgroup.subtree_control" 2>/dev/null)
	case " $ctl " in *" memory "*) pass "memory controller delegated to the user manager ($ctl)" ;;
	*) note "memory controller not delegated ($ctl): freeze works, no per-device memory numbers or reclaim" ;; esac
	[ -e "$U/memory.reclaim" ] && pass "memory.reclaim available (kernel >= 5.19)" || note "no memory.reclaim (kernel < 5.19): suspend without --reclaim"
else
	fail "no $U"
fi
sw=$(awk 'NR > 1 { n++; s += $3 } END { printf "%d device(s), %.1f GB", n, s / 1048576 }' /proc/swaps)
case $sw in 0\ *) note "no swap or zram: reclaim can only drop clean file pages" ;; *) pass "swap: $sw ($(awk 'NR > 1 { printf "%s ", $1 }' /proc/swaps))" ;; esac

if [ "$bad" -eq 0 ]; then
	unit=isimcheck$$ slice=isimcheck$$.slice
	systemd-run --user --scope --quiet --collect --unit="$unit" --slice="$slice" -p MemoryAccounting=yes \
		sleep 60 </dev/null >/dev/null 2>&1 &
	bgp=$!
	{
		for _ in $(seq 50); do [ "$(systemctl --user show -p ActiveState --value "$unit.scope" 2>/dev/null)" = active ] && break; sleep 0.1; done
		cg=/sys/fs/cgroup$(systemctl --user show -p ControlGroup --value "$slice" 2>/dev/null)
		if [ "$(systemctl --user show -p ActiveState --value "$unit.scope")" != active ] || [ ! -d "$cg" ]; then
			fail "could not start a test scope in $slice"
		else
			a=$(date +%s%N)
			if systemctl --user freeze "$slice" 2>/dev/null && grep -q '^frozen 1' "$cg/cgroup.events"; then
				b=$(date +%s%N)
				pass "froze a test slice in $(( (b - a) / 1000000 )) ms ($(systemctl --user show -p FreezerState --value "$slice"))"
				if [ -w "$cg/memory.reclaim" ]; then
					echo 1M > "$cg/memory.reclaim" 2>/dev/null; r=$?
					# EAGAIN (nothing left to reclaim from an idle sleep) still shows the write is allowed
					[ $r -eq 0 ] && pass "memory.reclaim write on the frozen slice" || pass "memory.reclaim writable (rc $r: little to reclaim)"
				else
					note "memory.reclaim not writable in $cg"
				fi
				a=$(date +%s%N)
				systemctl --user thaw "$slice" 2>/dev/null && grep -q '^frozen 0' "$cg/cgroup.events" \
					&& pass "thawed in $(( ($(date +%s%N) - a) / 1000000 )) ms" || fail "thaw of $slice failed"
			else
				fail "systemctl --user freeze $slice failed"
				systemctl --user thaw "$slice" >/dev/null 2>&1
			fi
		fi
		systemctl --user stop "$unit.scope" "$slice" >/dev/null 2>&1
		kill "$bgp" 2>/dev/null
		wait "$bgp" 2>/dev/null
	}
fi
echo "check-freeze: $ok ok, $warn warnings, $bad failures"
[ "$bad" -eq 0 ]

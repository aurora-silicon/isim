#!/bin/bash
# isim: rootless Darling (docs/NATIVE.md "Rootless Darling").
#
# A holder process owns an unprivileged user + mount namespace in which the DESTDIR install's opt/ is bind-mounted
# at /opt, so /opt/isim/darling is the Darling that was installed with DESTDIR=$ISIM_WORK/dinst. Each call joins it
# with nsenter and runs Darling's own launcher there, so no setuid bit, no root and no system-wide install.
#
#   ISIM_WORK           work dir of tools/native/build.sh (default ~/isim-native)
#   ISIM_DARLING_TREE   the tree mounted at /opt (default $ISIM_WORK/dinst/opt)
#   ISIM_RUN            holder state: userns.pid, userns.lock, userns.log (default $ISIM_WORK/run)
#   DPREFIX             the Darling prefix (default $ISIM_WORK/dprefix)
#   ISIM_SCOPE          1: start a new holder in a transient systemd --user scope in isim.slice
#                       (tools/native/build.sh puts the device's own processes in isim-<device>.slice under it)
#
# usage: darling-holder.sh <darling args...>   e.g. `shell`, `shell /path/in/darwin`, `shutdown`
#        darling-holder.sh --pid                prints the holder pid (starting it if needed), for nsenter
#        darling-holder.sh --bind-dev DEV RT    bind-mounts the device dir at /opt/isim/dev and the RuntimeRoot at
#                                               /opt/isim/RuntimeRoot in the namespace (docs/native/GOLDEN.md "stable paths"),
#                                               so every device sees the same in-sim paths. A container started
#                                               after this sees them; run it between `shutdown` and the boot.
set -e
# the holder itself (started below, in its new namespaces): closes every inherited fd above 2, so it keeps neither
# the caller's pipes nor userns.lock open, binds the install at /opt and waits. It is this script again rather than a
# `bash -c` string because systemd-run --scope (v254+) expands $VARIABLES in its command line.
if [ "${1:-}" = --holder-body ]; then
	for f in /proc/$$/fd/*; do
		f=${f##*/}
		[ "$f" -gt 2 ] 2>/dev/null && eval "exec $f>&-"
	done
	mount --bind "$2" /opt
	echo $$ > "$3"
	# not the caller's cwd: a holder outlives the run that started it and must not pin the run dir it then deletes
	cd /
	exec sleep 2147483647
fi
W=${ISIM_WORK:-$HOME/isim-native}
TREE=${ISIM_DARLING_TREE:-$W/dinst/opt}
C=${ISIM_RUN:-$W/run}
mkdir -p "$C"
PIDF=$C/userns.pid
export DPREFIX=${DPREFIX:-$W/dprefix}
[ -x "$TREE/isim/darling/bin/darling" ] || { echo "isim darling: no Darling install in $TREE (tools/native/build.sh install)" >&2; exit 1; }

holder() {
	local p
	p=$(cat "$PIDF" 2>/dev/null) || return 1
	[ -n "$p" ] && [ -e "/proc/$p/root/opt/isim/darling/bin/darling" ] && echo "$p"
}

exec 9> "$C/userns.lock"
flock 9
if ! p=$(holder); then
	rm -f "$PIDF"
	scope=()
	if [ "${ISIM_SCOPE:-0}" = 1 ]; then
		scope=(systemd-run --user --scope --quiet --collect --slice=isim.slice)
		! systemd-run --help 2>/dev/null | grep -q -- --expand-environment || scope+=(--expand-environment=no)
		scope+=(--)
	fi
	"${scope[@]}" setsid unshare -r -m bash "$(readlink -f "${BASH_SOURCE[0]}")" --holder-body "$TREE" "$PIDF" \
		< /dev/null > "$C/userns.log" 2>&1 9>&- &
	for _ in $(seq 50); do p=$(holder) && break; sleep 0.1; done
	[ -n "$p" ] || { echo "isim darling: no namespace holder, see $C/userns.log" >&2; exit 1; }
fi
exec 9>&-
[ "$1" = --pid ] && { echo "$p"; exit 0; }
if [ "$1" = --bind-dev ]; then
	[ -d "$2" ] && [ -d "$3" ] || { echo "isim darling: --bind-dev DEV RT: need two directories" >&2; exit 2; }
	# joining the holder's user namespace gives full capabilities in it, so this may mount in its mount namespace
	# (plain nsenter -U would fail at setgroups); the mount points live in the install tree bound at /opt
	exec nsenter --preserve-credentials -t "$p" -U -m -- sh -c 'set -e
		RT=/opt/isim/iOS.simruntime/Contents/Resources/RuntimeRoot
		for m in /opt/isim/dev "$RT" /opt/isim/RuntimeRoot; do
			while mountpoint -q "$m" 2>/dev/null; do umount "$m"; done
		done
		mkdir -p /opt/isim/dev "$RT"
		[ -L /opt/isim/RuntimeRoot ] || { rmdir /opt/isim/RuntimeRoot 2>/dev/null || true; ln -sfn iOS.simruntime/Contents/Resources/RuntimeRoot /opt/isim/RuntimeRoot; }
		mount --bind "$1" /opt/isim/dev
		mount --bind "$2" "$RT"' sh "$(realpath "$2")" "$(realpath "$3")"
fi
exec nsenter --preserve-credentials -t "$p" -U -m -- /opt/isim/darling/bin/darling "$@"

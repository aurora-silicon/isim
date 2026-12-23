#!/bin/bash
# Runs mtlvk for one phone (build.sh start_mtlvk) and, when it ends under the running phone (a GPU reset, after which it
# ends by itself, or a crash), runs it again on the same socket with the same settings. It is what the x86sim
# launcher's watch does for its phones (tools/launcher/core/src/boot/mtlvk.rs), with a limit. Work in flight is lost:
# metalhostd ends with its connection and launchd starts the next one, which looks for the socket for 5 s. With a new
# mtlvk within that time, the phone's processes have Metal once they have started again. That they do start again is not
# in this script's hands. One that starts without mtlvk has no Metal, and the screen can stand still (docs/NATIVE.md
# "mtlvk startup and caches").
#
# It only waits, for mtlvk's end or for the next try, so it costs no CPU. It ends when the phone is gone, or on SIGTERM
# (build.sh's unwatch_mtlvk, before a stop); then, and when it is killed, the mtlvk that runs goes on.
#
# usage: mtlvk-watch.sh WORK DEVICE PREFIX BOOT PROGRAM SOCKET WORDS...
#   WORK      the work dir: run/mtlvk.pid names the mtlvk that runs, run/mtlvk.watch has the last thing said here.
#             Whoever ends that mtlvk takes the first file away before (build.sh stop_mtlvk). So once it names another one
#             or none, the phone isn't this watch's any more: it ends without a word and leaves the files and the socket
#   DEVICE    the device dir: what is said also goes to data/var/log/mtlvk-watch.log
#   PREFIX    the phone's Darling prefix, by which its darlingserver is known
#   BOOT      the boot's pid: the phone counts as there while that runs, too
#   PROGRAM, SOCKET   mtlvk and where it listens
#   WORDS     what the command starts with: the scope, setsid, env and its settings
set -u
# shellcheck source=cores.sh
. "${BASH_SOURCE[0]%/*}/cores.sh"

# seconds before the next try, by how many times in a row it has ended. The first ones are as close together as the
# launcher's, so that there are four within metalhostd's 5 s: a driver may need a moment after a reset. No more left:
# it is given up. One that ran for STEADY seconds starts the row again.
PAUSES=(0.5 1 1 1 2 4 8 16 30)
STEADY=60

say() { # to mtlvk's log and the phone's; isim status shows the last one
	printf '%(%F %T)T mtlvk-watch: %s\n' -1 "$1" | tee -a "$DEV/data/var/log/mtlvk-watch.log" >&2
	printf '%(%F %T)T %s\n' -1 "$1" > "$W/run/mtlvk.watch"
}
mine() { # run/mtlvk.pid names the mtlvk started here last
	local q=
	read -r q _ 2> /dev/null < "$W/run/mtlvk.pid"
	[ "$q" = "$p" ]
}
phone() { # it runs or is being started. Descriptor 3 is the boot's folder in /proc, empty once that has ended
	local d
	[ ! -e /proc/self/fd/3/stat ] || return 0
	for d in /proc/[0-9]*; do ! is_server "${d#/proc/}" "$PREFIX" || return 0; done
	return 1
}
gone() { # nothing of it stays
	rm -f "$W/run/mtlvk.pid" "$W/run/mtlvk.watch" "$W/run/mtlvk-watch.pid"
	exit 0
}
main() {
	W=$1 DEV=$2 PREFIX=$3
	local boot=$4 bin=$5 sock=$6 stop= row=0 all=0 f p s t rc how prog
	shift 6
	# it lives as long as the phone, so it keeps nothing of the caller's open, such as a pipe or a lock (255: this script)
	for f in /proc/$$/fd/*; do
		f=${f##*/}
		[ "$f" -le 2 ] || [ "$f" = 255 ] || eval "exec $f>&-"
	done
	exec 3< "/proc/$boot"
	prog=$(realpath "$bin")
	trap 'stop=1' TERM # taken between two commands, so a new mtlvk is always in run/mtlvk.pid before this ends
	while :; do
		t=$SECONDS
		"$@" "$bin" "$sock" 3<&- &
		p=$!
		echo "$p $prog" > "$W/run/mtlvk.pid"
		[ "$all" = 0 ] || say "mtlvk was started again (pid $p), $all time$([ "$all" = 1 ] || echo s) since the phone's start"
		[ -n "$stop" ] || wait "$p"
		rc=$?
		[ -z "$stop" ] && mine || exit 0
		rm -f "$sock"
		phone || gone
		[ $((SECONDS - t)) -lt "$STEADY" ] || row=0
		row=$((row + 1)) all=$((all + 1)) how="status $rc"
		[ "$rc" -le 128 ] || how="signal $(kill -l "$rc")"
		if [ "$row" -gt "${#PAUSES[@]}" ]; then
			rm -f "$W/run/mtlvk.pid" "$W/run/mtlvk-watch.pid"
			say "mtlvk ended $row times in a row (the last with $how) and is not started again: this phone has no Metal until you stop it (isim stop --kill) and boot it again. Why it ended: $W/runs/mtlvk.log"
			exit 1
		fi
		say "mtlvk ended with $how ($row in a row); a new one starts in ${PAUSES[row - 1]} s"
		sleep "${PAUSES[row - 1]}" &
		s=$!
		[ -n "$stop" ] || wait "$s"
		[ -z "$stop" ] || { kill "$s"; exit 0; }
		mine || exit 0
		phone || gone
	done
}
# on one line: bash has read all of it by now, so a change of this file does not reach a running one
main "$@"; exit

# shellcheck shell=bash
# The cores and the clock a phone's frames get, read by build.sh and isim.
#
# A frame is many short tasks in several processes (the app, backboardd, darlingserver, mtlvk, isim-view). Where a
# computer has small and big cores the kernel may run each on a small one at a low clock; Darling passes on no iOS thread
# priority that would say otherwise. On an M3 Pro these processes were on the small cores in 93 to 98 % of a drag's
# samples, at a median of 1044 of 2748 MHz, and 180 to 294 of 7211 refreshes were missed. So a phone asks for a minimum
# utilisation (uclamp), one more than the smallest core can give: the kernel then prefers a bigger core, at the clock for
# at least that much (43 missed, and Home after 24 s instead of 32 to 35). It counts only while such a task runs, so an
# idle phone's cores still rest. It needs no privilege; threads and children inherit it, also in a systemd scope.

# cores_min [DIR]: one more than the smallest core can do by the kernel's cpu_capacity (the biggest does 1024); nothing
# where the kernel says nothing, or where the smallest does three quarters of the biggest: it is good enough then
cores_min() {
	cat "${1:-/sys/devices/system/cpu}"/cpu[0-9]*/cpu_capacity 2> /dev/null | sort -n |
		awk 'NR == 1 { lo = $1 } { hi = $1 } END { if (lo * 4 < hi * 3) print lo + 1 }' || true
}
# cores_ask: this shell, and all it starts or becomes, asks for it. Where the kernel (or util-linux) has no uclamp they
# run as they would have, and one line says so.
cores_ask() {
	local m e
	m=$(cores_min)
	[ -n "$m" ] || return 0
	e=$(uclampset -m "$m" -p $$ 2>&1 > /dev/null) || echo "   no minimum utilisation: frames may run on the small cores (${e##*$'\n'})"
}
# cores_frame PROGRAM: a phone's process that takes part in a frame, by the path it was started with: what brings touches
# in and frames out, every app and extension (SpringBoard and the keyboard too), WebKit's processes, and what starts an
# app opened later, which inherits the minimum (both launchds, xpcproxy)
cores_frame() {
	case $1 in
	*.app/* | *.appex/* | */com.apple.WebKit.*) ;;
	*) case ${1##*/} in darlingserver | launchd | launchd_sim | xpcproxy | backboardd | iosurfaced | indigohid | metalhostd) ;; *) return 1 ;; esac ;;
	esac
}
# is_server PID PREFIX: whether that is the darlingserver of the container with this Darling prefix, its first argument.
# The native compiler has a container of its own that runs the same program.
is_server() {
	local c
	mapfile -d '' -t c 2> /dev/null < "/proc/$1/cmdline" && [ "${c[0]-}" = darlingserver ] && [ "${c[1]-}" -ef "$2" ]
}
# cores_rest PREFIX: the phone in this container is up. Its processes that take no part in a frame (daemons, compilers)
# go back to 0.
cores_rest() {
	local d p a
	[ -n "$(cores_min)" ] && command -v uclampset > /dev/null || return 0
	for d in /proc/[0-9]*; do
		is_server "${d#/proc/}" "$1" || continue
		for p in /proc/[0-9]*; do
			{ [ "$p/ns/mnt" -ef "$d/ns/mnt" ] && IFS= read -r -d '' a < "$p/cmdline"; } 2> /dev/null || continue
			cores_frame "$a" || uclampset -a -m 0 -p "${p#/proc/}" > /dev/null 2>&1 || true
		done
	done
}

#!/bin/bash
# darling-daemons-lean.sh [prefix] [lower]: the native port of x86sim's "RAM 14" (tools/launcher/core/src/boot/prep.rs
# host_daemons). It trims the macOS daemons that Darling's own launchd starts in the container before the simulator.
#
# Measured on an M3 Pro (2026-12-15 04:26): 16 Darling processes hold 132 MB PSS and ~105 MB private dirty. Natively,
# every arm64 Darling daemon carries a 4.5-12 MB private-dirty floor. The x86_64 ones in the JIT reference carry 2-6 MB.
# None of the jobs below is used by the iOS simulator at load. The Mach-service ones still start on demand from a lookup.
#   ondemand: usernoted 6.6, locationd 6.5, launchservicesd 12.1, securityd 7.7, aslmanager 4.2, diskarbitrationd 4.6,
#             mediaremoted 6.5 (MB private dirty)
#   off:      eventmonitor 7.0 (WatchPaths for the container's own jobs), settingsd 6.8 (desktop appearance),
#             kcm-hostsocket (Kerberos), hostcerts (copies host CA certs for macOS apps; the sim's trustd uses the runtime's)
# Expected saving: 9-10 processes and ~55-60 MB private dirty; the container also comes up faster.
# Kept: launchd, shellspawn (darling shell), memberd, opendirectoryd, notifyd, syslogd, iokitd. x86sim keeps these too.
#
# Run with the container down (tools/native/build.sh shutdown). It writes only to the overlay's upper layer, and re-running it
# is safe. To undo: ISIM_DARLING_DAEMONS=restore.
set -euo pipefail
W=${ISIM_WORK:-$HOME/isim-native}
PFX=${1:-${DPREFIX:-$W/dprefix}}
LOWER=${2:-$W/dinst/opt/isim/darling/libexec/darling}
SRC=$LOWER/System/Library/LaunchDaemons
DST=$PFX/System/Library/LaunchDaemons
ONDEMAND="com.apple.usernoted com.apple.locationd com.apple.coreservices.launchservicesd com.apple.securityd
com.apple.aslmanager com.apple.diskarbitrationd com.apple.mediaremoted"
OFF="org.darlinghq.eventmonitor com.darlinghq.settingsd org.darlinghq.kcm-hostsocket org.darlinghq.hostcerts"
[ -d "$SRC" ] || { echo "no $SRC" >&2; exit 1; }
for p in $(pgrep -x darlingserver); do   # its first argument is its prefix
	mapfile -d '' -t a 2>/dev/null < "/proc/$p/cmdline" || continue
	[ "${a[1]:-}" != "$PFX" ] || { echo "the container of $PFX is up: shut it down first" >&2; exit 1; }
done
mkdir -p "$DST"
# launchd skips a job whose plist or a folder above it others can write (x86sim: umask 002 hosts never booted)
chmod go-w "$PFX/System" "$PFX/System/Library" "$DST"
if [ "${ISIM_DARLING_DAEMONS:-}" = restore ]; then
	for n in $ONDEMAND $OFF; do rm -f "$DST/$n.plist"; done
	echo "restored the installed daemon plists"; exit 0
fi
python3 -I - "$SRC" "$DST" "$ONDEMAND" "$OFF" <<'EOF'
import os, plistlib, sys
src, dst, ondemand, off = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4].split()
for n in ondemand + off:
    s = os.path.join(src, n + ".plist")
    if not os.path.exists(s):
        print("skip (not installed):", n); continue
    with open(s, "rb") as f:
        p = plistlib.load(f)
    if n in off:
        p["Disabled"] = True
        how = "off"
    elif p.get("MachServices"):
        p.pop("RunAtLoad", None); p.pop("KeepAlive", None)
        how = "on demand"
    else:
        print("skip (no Mach service to start it):", n); continue
    d = os.path.join(dst, n + ".plist")
    with open(d, "wb") as f:
        plistlib.dump(p, f)
    os.chmod(d, 0o644)
    print("%-45s %s" % (n, how))
EOF

#!/usr/bin/env python3
"""ksm.py: kernel same-page merging for a native isim device (docs/native/LEAN.md "One copy of identical pages").

  ksm.py exec CMD [ARGS...]   prctl(PR_SET_MEMORY_MERGE) on this process, then exec CMD: every process CMD starts
                              (the boot's darling shell -> darlingserver -> launchd_sim -> every sim process) has all
                              its anonymous memory eligible for merging. No privilege is needed for this; the merging
                              itself happens only while the host's ksmd runs (/sys/kernel/mm/ksm/run = 1, root).
                              build.sh boots with it when ISIM_KSM=1.
  ksm.py status [DEVICE]      the host's ksmd state and, for DEVICE (default $ISIM_DEVICE), the pages each process has
                              merged (/proc/<pid>/ksm_stat) and the total saved
"""
import ctypes, os, sys

PR_SET_MEMORY_MERGE, PR_GET_MEMORY_MERGE = 67, 68
K = "/sys/kernel/mm/ksm"


def rd(p, d=""):
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return d


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "exec":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(PR_SET_MEMORY_MERGE, 1, 0, 0, 0) != 0:
            print("ksm.py: PR_SET_MEMORY_MERGE failed (errno %d); running without it" % ctypes.get_errno(), file=sys.stderr)
        os.execvp(sys.argv[2], sys.argv[2:])
    if len(sys.argv) >= 2 and sys.argv[1] == "status":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import devprofile as prof
        page = os.sysconf("SC_PAGE_SIZE")
        st = {k: rd(os.path.join(K, k)) for k in ("run", "pages_shared", "pages_sharing", "pages_unshared",
                                                    "full_scans", "sleep_millisecs", "pages_to_scan", "use_zero_pages",
                                                    "ksm_zero_pages", "general_profit")}
        print("ksmd: " + " ".join("%s=%s" % kv for kv in st.items()))
        dev = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("ISIM_DEVICE", "")
        if not dev:
            return 0
        _, pids = prof.slice_pids(os.path.realpath(dev))
        pids = pids or prof.exe_pids(os.environ.get("ISIM_WORK", os.path.expanduser("~/isim-native")))
        tot = flagged = 0
        rows = []
        for p in pids:
            s = dict(l.split(None, 1) for l in rd("/proc/%d/ksm_stat" % p).splitlines() if " " in l)
            m = int(s.get("ksm_merging_pages", 0) or 0)
            flagged += s.get("ksm_merge_any", "no") == "yes"
            tot += m
            rows.append((m, p, prof.label(p)))
        for m, p, n in sorted(rows, reverse=True)[:15]:
            print("%7d %-28s %7.1f MB merged" % (p, n[:28], m * page / 1048576))
        print("device: %d processes, %d with merge-any, %.0f MB merged" % (len(pids), flagged, tot * page / 1048576))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())

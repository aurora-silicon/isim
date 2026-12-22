#!/usr/bin/env bash
# gdb-case.sh <mode> [case-regex]: backtraces for the cases of out-<mode>/results.tsv that died on a signal.
# Put it next to run.sh and call it after a run. For every crashed case that
# matches the regex it writes out-<mode>/gdb/<case>.txt with
#   1. a rerun under gdb with run.sh's environment for <mode>: bt, info sharedlibrary, x/6i $pc, registers;
#   2. one more plain rerun, then its systemd-coredump record (frames as module + offset) and gdb on that
#      core file (reading a core needs no ptrace, so it works where gdb cannot run or attach to the process).
# Headless; the case is the same offscreen selftest run.sh runs.
set -uo pipefail
cd "$(dirname "$0")"
mode=${1:?mode}
filter=${2:-.}
out=out-$mode
[ -f "$out/results.tsv" ] || { echo "gdb-case: no $out/results.tsv"; exit 0; }
export XDG_CACHE_HOME=$PWD/$out/cache MTLVK_CACHE_ROOT=$PWD/$out/cache MTLVK_FAILED_DIR=$PWD/$out/failed
export PULSE_SERVER=/dev/null PULSE_SINK=null SDL_AUDIODRIVER=dummy MTLVK_SUITE_OUT=$PWD/$out/gdb/dumps
oncc=${ISIM_AGX_SOCKET:-}   # the Mac's own native compiler (oncc); unset = /var/tmp/isim-oncc/<chip>/compiler.sock
unset VK_DRIVER_FILES VK_ICD_FILENAMES ISIM_AGX_ICD ISIM_AGX_PREFIX ISIM_AGX_SOCKET ISIM_AGX_COMPILER
case $mode in
  plain)
    bin=./mtlvk-plain;;
  plain-*)
    bin=./mtlvk-plain chip=${mode#plain-}
    export VK_DRIVER_FILES=$PWD/overlay-$chip.json MESA_SHADER_CACHE_DISABLE=true VK_LOADER_LAYERS_DISABLE='~all~';;
  *)
    bin=./mtlvk chip=$mode
    export ISIM_AGX_ICD=$PWD/libvulkan_aurora-$chip.so ISIM_AGX_PREFIX=$PWD/$chip
    export VK_DRIVER_FILES=$PWD/overlay-$chip.json MESA_SHADER_CACHE_DISABLE=true VK_LOADER_LAYERS_DISABLE='~all~'
    oncc=${oncc:-/var/tmp/isim-oncc/$chip/compiler.sock}
    test -S "$oncc" || { echo "gdb-case: no on-Mac compiler socket $oncc: native refused"; exit 0; }
    client=$PWD/oncc_client.py; [ -f "$client" ] || client=$PWD/bridge.py   # bridge.py: kits before int-3.5 cand4
    export ISIM_AGX_SOCKET=$oncc ISIM_AGX_COMPILER=$client
    if [ -d "aot-$chip" ]; then export ISIM_AGX_CACHE=$PWD/aot-$chip; fi;;
esac
mkdir -p "$out/gdb/dumps"
exe=$(readlink -f "$bin")
gdbcmds=(-nx -batch -ex 'set pagination off' -ex 'set debuginfod enabled off' -ex 'set print thread-events off')
n=0
while IFS=$'\t' read -r name _ rc _; do
  [[ $name =~ $filter ]] || continue
  # timeout(1) passes a signal death on as 128 + signal: SIGILL, SIGTRAP, SIGABRT, SIGBUS, SIGFPE, SIGSEGV
  case $rc in 132|133|134|135|136|139) ;; *) continue;; esac
  n=$((n + 1))
  c=$PWD/cases/$name.s3d
  {
    echo "== $name ($mode): the suite run exited $rc"
    echo "== host $(uname -n) $(uname -r); $bin sha256 $(sha256sum "$bin" | cut -c1-16)"
    echo "\$ MTLVK_TEST_SUITE=$c $bin selftest   (run.sh's $mode environment)"
    echo
    echo "== 1. rerun under gdb"
    if command -v gdb >/dev/null; then
      MTLVK_TEST_SUITE=$c timeout -k 5 180 gdb "${gdbcmds[@]}" -ex 'handle SIGPIPE nostop noprint' -ex run \
        -ex 'thread apply all bt' -ex 'info sharedlibrary' -ex 'x/6i $pc' -ex 'info registers' \
        --args "$bin" selftest 2>&1 | tail -n 600
    else
      echo "gdb is not installed"
    fi
    echo
    echo "== 2. plain rerun, then its core"
    since=$(date '+%Y-%m-%d %H:%M:%S')
    ulimit -c unlimited 2>/dev/null || true
    MTLVK_TEST_SUITE=$c timeout -k 5 120 "$bin" selftest > "$out/gdb/$name.rerun.log" 2>&1
    echo "rerun exit $? (log: gdb/$name.rerun.log, last lines below)"
    tail -n 4 "$out/gdb/$name.rerun.log"
    if command -v coredumpctl >/dev/null; then
      sleep 2   # systemd-coredump writes the record after the process is gone
      coredumpctl info --no-pager --since="$since" "$exe" 2>&1 | tail -n 120
      core=$out/gdb/$name.core
      if coredumpctl dump --no-pager --since="$since" -o "$core" "$exe" >/dev/null 2>&1 && [ -s "$core" ]; then
        if command -v gdb >/dev/null; then
          echo; echo "== gdb on the core"
          timeout -k 5 120 gdb "${gdbcmds[@]}" -ex 'thread apply all bt' -ex 'info sharedlibrary' -ex 'x/6i $pc' \
            -ex 'info registers' "$bin" "$core" 2>&1 | tail -n 600
        fi
      else
        echo "coredumpctl dump: no core for $exe since $since"
      fi
      rm -f "$core"
    else
      echo "coredumpctl is not installed"
    fi
  } > "$out/gdb/$name.txt" 2>&1
  echo "gdb-case: $mode $name -> $out/gdb/$name.txt"
done < "$out/results.tsv"
echo "gdb-case: $mode: $n crashed case(s) traced"

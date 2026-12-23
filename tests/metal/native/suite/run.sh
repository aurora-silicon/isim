#!/usr/bin/env bash
# Run the 3D Metal suite on an arm64 Apple GPU.
#   ./run.sh <chip> [case-regex]         native AGX: mtlvk (--features native-agx) + Borealis for <chip>
#   ./run.sh plain-<chip> [case-regex]   reference: mtlvk-plain (translation build, SPIR-V) + the same
#                                        Borealis driver, no native compiler
#   ./run.sh plain [case-regex]          reference on the system Vulkan driver
# chip: g15g (M3), g15s (M3 Pro and Max), g16g (M4), g17p (A18 Pro), g17g (M5), g17s (M5 Pro and Max).
# g15g and g17g were compiled and imported on a PC only, never run on an M3 or an M5.
# Native runs need libvulkan_aurora-<chip>.so, overlay-<chip>.json and oncc_client.py (the compiler client) here, and
# the Mac's own native compiler (oncc) listening on /var/tmp/isim-oncc/<chip>/compiler.sock, or on $ISIM_AGX_SOCKET
# when that is set. There is no compile bridge: without that socket a native run is refused by name.
# Writes out-<mode>/results.tsv, logs/ and dumps/.
# Each case runs in its own process: a refusal ends only that case. Exit 0 only if every case passes.
set -uo pipefail
cd "$(dirname "$0")"
mode=${1:?mode}
filter=${2:-.}
sha256sum --quiet -c SHA256SUMS || { echo "SHA256SUMS mismatch"; exit 2; }
out=out-$mode
mkdir -p "$out/logs" "$out/dumps" "$out/cache" "$out/failed"
export XDG_CACHE_HOME=$PWD/$out/cache MTLVK_CACHE_ROOT=$PWD/$out/cache MTLVK_FAILED_DIR=$PWD/$out/failed
export PULSE_SERVER=/dev/null PULSE_SINK=null SDL_AUDIODRIVER=dummy MTLVK_SUITE_OUT=$PWD/$out/dumps
oncc=${ISIM_AGX_SOCKET:-}   # the Mac's own native compiler (oncc); unset = /var/tmp/isim-oncc/<chip>/compiler.sock
unset VK_DRIVER_FILES VK_ICD_FILENAMES ISIM_AGX_ICD ISIM_AGX_PREFIX ISIM_AGX_SOCKET ISIM_AGX_COMPILER ISIM_AGX_CACHE
case $mode in
  plain)
    bin=./mtlvk-plain native=0;;
  plain-*)
    bin=./mtlvk-plain native=0 chip=${mode#plain-}
    test -f "overlay-$chip.json" || { echo "no overlay-$chip.json"; exit 2; }
    export VK_DRIVER_FILES=$PWD/overlay-$chip.json MESA_SHADER_CACHE_DISABLE=true VK_LOADER_LAYERS_DISABLE='~all~';;
  *)
    bin=./mtlvk native=1 chip=$mode
    test -f "overlay-$chip.json" || { echo "no overlay-$chip.json"; exit 2; }
    oncc=${oncc:-/var/tmp/isim-oncc/$chip/compiler.sock}
    test -S "$oncc" || { echo "run.sh: no on-Mac compiler socket $oncc: native refused"; exit 2; }
    export ISIM_AGX_ICD=$PWD/libvulkan_aurora-$chip.so ISIM_AGX_PREFIX=$PWD/$chip
    export VK_DRIVER_FILES=$PWD/overlay-$chip.json MESA_SHADER_CACHE_DISABLE=true VK_LOADER_LAYERS_DISABLE='~all~'
    client=$PWD/oncc_client.py
    test -f "$client" || { echo "run.sh: missing on-device compiler client"; exit 2; }
    export ISIM_AGX_SOCKET=$oncc ISIM_AGX_COMPILER=$client;;
esac
# Require a complete result for this case. A compute-only case has no
# render pipelines in the startup counter, so check its kernel import too.
native_result() {
  LC_ALL=C awk -v label="$1:" '
    $0 == "mtlvk: native AGX only, translation disabled" { starts++ }
    /^mtlvk startup: .*lowered / {
      if (!index($0, "lowered 0 (0 ms in the translator), from the cache dir: 0 lowerings, 0 render records,")) bad=1
      counters++
    }
    /^mtlvk: direct AGX kernel / { kernels++ }
    /^mtlvk: direct AGX .* local \[/ { kernels++ }
    /^suite: [a-z0-9_]+: [0-9]+ render pipelines, [0-9]+ compute pipelines, [1-9][0-9]* checks, 0 mismatched$/ {
      if ($2 != label) bad=1
      compute=$6
      results++
    }
    /NATIVE REFUSAL|would skip|draw refused|MISMATCH|mtlvk selftest: FAIL/ { bad=1 }
    /mtlvk: .*([Ss]kipping|skipped) (draw|dispatch)|(draw|dispatch).* skipped/ { bad=1 }
    END { exit (bad || starts != 1 || !counters || results != 1 || (compute && !kernels)) }
  ' "$2"
}

: > "$out/results.tsv"
# The kernel and DRM driver these results came from (ray-tracing support depends on them).
echo "host: kernel $(uname -r), drm driver $(basename "$(readlink -f /sys/class/drm/renderD128/device/driver 2>/dev/null)")" |
  tee "$out/host.txt"
pass=0 fail=0
reason='native AGX required|draw refused|would skip|refused:|failed on GPU|timed out|MISMATCH|FAIL:|panicked|no Vulkan device|error'
for c in cases/*.s3d; do
  n=$(basename "$c" .s3d)
  [[ $n =~ $filter ]] || continue
  log=$out/logs/$n.log
  start=$(date +%s.%N)
  # Ray-tracing cases need an mtlvk built with the ray-tracing-test feature, whose device then has Borealis's
  # ray-query state for every case it runs; a build without it refuses them by name.
  timeout -k 5 240 env MTLVK_TEST_SUITE="$PWD/$c" "$bin" selftest > "$log" 2>&1
  rc=$?
  secs=$(awk "BEGIN{printf \"%.2f\", $(date +%s.%N) - $start}")
  want=$(grep -o 'suite: [a-z0-9_]*: [0-9]* render pipelines' "$log" | awk '{print $3}')
  agx=$(grep -c 'mtlvk: direct AGX' "$log")
  # mtlvk reuses an identical pipeline without a second import, so count function pairs, not pipelines: every
  # vertex/fragment pair a render pipeline was made from needs its own direct AGX import, and nothing was lowered
  made=$(grep -o 'mtlvk: render pipeline 0x[0-9a-f]* [^:]*' "$log" | awk '{print $5}' | sort -u)
  direct=$(grep -o 'mtlvk: direct AGX [^ ]*' "$log" | awk '{print $4}' | sort -u)
  missing=$(comm -23 <(printf '%s\n' $made) <(printf '%s\n' $direct) | grep -c .)
  verdict=FAIL
  if [ $rc = 0 ] && grep -q 'mtlvk selftest: PASS' "$log" && [ -n "$want" ]; then
    if [ $native = 0 ] || { native_result "$n" "$log" && [ "$missing" = 0 ] && { [ "$want" = 0 ] || [ "$agx" -ge 1 ]; }; }; then
      verdict=PASS
    fi
  fi
  case $rc in 124|137) verdict=TIMEOUT;; esac
  # A build without the ray-tracing-test feature (its startup line names it) refuses every modern_rt_ case by name,
  # which would read as the plain path's expected ray tracing gap: it is the kit's fault, so say that instead.
  if [[ $n == modern_rt_* ]] && ! grep -q '^mtlvk: ray-tracing-test build' "$log"; then
    echo "suite: kit fault: this mtlvk was built without the ray-tracing-test feature, which modern_rt_ cases need" >> "$log"
    verdict=FAIL
  fi
  if [ $verdict = PASS ]; then pass=$((pass+1)); else fail=$((fail+1)); fi
  why=$({ grep -m1 '^suite: kit fault: ' "$log" || grep -m1 -E "$reason" "$log"; } | tr '\t' ' ' | cut -c1-300)
  printf '%s\t%s\t%s\t%s\t%s\n' "$n" "$verdict" "$rc" "$secs" "$why" >> "$out/results.tsv"
  printf '%-40s %-7s %s\n' "$n" "$verdict" "$why"
done
if ((pass + fail == 0)); then echo "suite: no cases matched $filter"; exit 2; fi
echo "suite on $mode: $pass passed, $fail failed"
[ $fail = 0 ]

#!/usr/bin/env bash
# ./refused.sh <chip>     the scenes of refused/, each of which must be refused by name, in run.sh's environment.
# A scene passes if mtlvk took its kernel or tile function, or the worker or the runtime refused its tile pipeline, the
# log holds the line of refused/<name>.txt, and no answer was accepted.
# Writes out-refused/. Exit 0 only if every scene passes; 1 if one does not, 2 if the kit or the compiler is not there.
set -uo pipefail
cd "$(dirname "$0")"
chip=${1:?chip}; out=$PWD/out-refused
sha256sum --quiet -c SHA256SUMS || { echo "SHA256SUMS mismatch"; exit 2; }
oncc=${ISIM_AGX_SOCKET:-/var/tmp/isim-oncc/$chip/compiler.sock}
test -S "$oncc" || { echo "refused.sh: no on-Mac compiler socket $oncc"; exit 2; }
shopt -s nullglob; scenes=(refused/*.s3d)
[ ${#scenes[@]} -gt 0 ] || { echo "refused.sh: no scenes"; exit 2; }
mkdir -p "$out"/{cache,failed,dumps}
unset VK_DRIVER_FILES VK_ICD_FILENAMES ISIM_AGX_ICD ISIM_AGX_PREFIX ISIM_AGX_SOCKET ISIM_AGX_COMPILER ISIM_AGX_CACHE
export XDG_CACHE_HOME=$out/cache MTLVK_CACHE_ROOT=$out/cache MTLVK_FAILED_DIR=$out/failed MTLVK_SUITE_OUT=$out/dumps
export PULSE_SERVER=/dev/null PULSE_SINK=null SDL_AUDIODRIVER=dummy
export ISIM_AGX_ICD=$PWD/libvulkan_aurora-$chip.so ISIM_AGX_PREFIX=$PWD/$chip ISIM_AGX_SOCKET=$oncc ISIM_AGX_COMPILER=$PWD/oncc_client.py
export VK_DRIVER_FILES=$PWD/overlay-$chip.json MESA_SHADER_CACHE_DISABLE=true VK_LOADER_LAYERS_DISABLE='~all~'
bad=0
for scene in "${scenes[@]}"; do
  n=$(basename "$scene" .s3d); log=$out/$n.log; line=$(cat "refused/$n.txt")
  [ -n "$line" ] || { echo "refused.sh: refused/$n.txt names no line"; exit 2; }
  timeout -k 5 60 env MTLVK_TEST_SUITE="$PWD/$scene" ./mtlvk selftest > "$log" 2>&1; rc=$?
  named=$(grep -cF -- "$line" "$log"); kernels=$(grep -cE '^mtlvk: (direct AGX (kernel |.* \(tile\)$)|NATIVE REFUSAL: native AGX required, TILE_RPS_NEW .* failed: (not imported|the compiler refused it): )' "$log"); passed=$(grep -c 'mtlvk selftest: PASS' "$log")
  if [ $rc != 0 ] && [ $rc != 124 ] && [ $rc != 137 ] && [ "$named" -ge 1 ] && [ "$kernels" -ge 1 ] && [ "$passed" = 0 ]; then
    echo "$n: refused by name: PASS"
  else
    bad=1; echo "$n: refused by name: FAIL (exit $rc, named $named, kernel imports $kernels, passes $passed)"; tail -20 "$log"
  fi
done
exit $bad

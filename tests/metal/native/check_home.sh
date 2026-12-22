#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
export ISIM_AGX_ICD=$PWD/libvulkan_aurora.so ISIM_AGX_PREFIX=$PWD/$1
export VK_DRIVER_FILES=$PWD/overlay.json MESA_SHADER_CACHE_DISABLE=true VK_LOADER_LAYERS_DISABLE='~all~'
export XDG_CACHE_HOME=$PWD/cache MTLVK_CACHE_ROOT=$PWD/cache MTLVK_FAILED_DIR=$PWD/failed PULSE_SERVER=/dev/null PULSE_SINK=null SDL_AUDIODRIVER=dummy
run_case() {
  env "$2" ./mtlvk selftest >"$1.log" 2>&1 || { tail -25 "$1.log";exit 1; }
  tail -5 "$1.log"
  grep -q 'direct AGX' "$1.log" && grep -q 'lowered 0 ' "$1.log" || exit 1
}
run_case render MTLVK_TEST_RENDER_SET="$PWD/render.bin"
run_case siri MTLVK_TEST_SIRI="$PWD/7b-compute.metallib"
echo PASS-all

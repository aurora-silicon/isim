#!/usr/bin/env bash
# build.sh OUT: vmalign for the arm64 iOS simulator with the tree's Linux cross toolchain (build/mac-env.sh).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
X86SIM_ROOT=$(cd "$here/../../../.." && pwd)
export X86SIM_ROOT
. "$X86SIM_ROOT/build/mac-env.sh"
O=$(mktemp -d "${TMPDIR:-/tmp}/vmalign.XXXX")
trap 'rm -rf "$O"' EXIT
xcrun -sdk iphonesimulator clang -target arm64-apple-ios17.0-simulator -O1 -Wall -o "$O/vmalign" "$here/vmalign.c"
mv "$O/vmalign" "$1"

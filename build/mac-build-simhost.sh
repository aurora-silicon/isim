#!/bin/sh
# Build host/simhost/simhost (macOS, runs inside Darling) on Linux (build/mac-env.sh).
# SIMHOST_ARCH=x86_64 (default) makes host/simhost/simhost for the JIT; SIMHOST_ARCH=arm64 makes
# host/simhost/simhost-arm64 for native arm64 hosts (docs/NATIVE.md), which run it without a JIT.
. "$(dirname "$0")/mac-env.sh"
cd "$X/host/simhost"
case ${SIMHOST_ARCH:-x86_64} in
x86_64) out=simhost; min=10.15 ;;
arm64) out=simhost-arm64; min=11.0 ;;
*) echo "SIMHOST_ARCH: x86_64 or arm64" >&2; exit 1 ;;
esac
mac "mkdir -p /tmp/simhost && cat > /tmp/simhost/simhost.c && cd /tmp/simhost && xcrun clang -arch ${SIMHOST_ARCH:-x86_64} -mmacosx-version-min=$min -O1 -Wall -o simhost simhost.c >&2 && cat simhost" < simhost.c > "$out.new" && mv "$out.new" "$out" && chmod +x "$out" &&
	python3 "$X/tests/ci/guest_binaries.py" --record "$out"

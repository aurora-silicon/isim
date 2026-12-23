#!/bin/bash
# arm64 iOS-simulator builds of the shims loaded into simulator processes (they call
# the guest's frameworks, so they must be guest code): simshim, SimFramebuffer (simfb), the host side of SimulatorHID (indigohid),
# x86Sim's own SimulatorHID (simhid),
# swiftmetal (Swift's Metal overlay, the part the runtime's lacks: libswiftMetal_x86sim.dylib), metalfx (MetalFX.framework,
# which the runtime has none of),
# metalhostd (+vkmtl), iosurfaced, mtlprobe, spawnprobe (tools/native/lean/arm64), openurl, simbridge, netconfig, fpsim2host, nisimhost, bluetoothsim, fseventsd, mmhost, pairsimhost. Output under host/<name>/arm64/ (mksimdevice picks
# them up).
# Usage: build/mac-build-arm64-shims.sh [simshim swiftmetal metalfx simax simnet simmotion simcam simbg simaudio simfb indigohid simhid metalhostd iosurfaced mtlprobe openurl netconfig fpsim2host nisimhost bluetoothsim fseventsd mmhost pairsimhost simswt xcrt ideagent coremlc simbridge]
# metalhostd, simshim: build/lost_texts.py ends the build where the compiler has left out a check with its message.
# Platforms 1: X86SIM_PLATFORM=tvos|watchos builds the same for the tvOS / watchOS simulator (dyld_sim takes only
# Mach-Os of its own platform) into host/<name>/arm64-tvos|arm64-watchos (default ios: host/<name>/arm64).
set -e
. "$(dirname "$0")/mac-env.sh"
case ${X86SIM_PLATFORM:-ios} in
ios) SIMSDK=iphonesimulator; T="-target arm64-apple-ios17.0-simulator"; SUF= ;;
tvos) SIMSDK=appletvsimulator; T="-target arm64-apple-tvos17.0-simulator"; SUF=-tvos ;;
watchos) SIMSDK=watchsimulator; T="-target arm64-apple-watchos10.0-simulator"; SUF=-watchos ;;
# Platforms 2: visionOS
xros) SIMSDK=xrsimulator; T="-target arm64-apple-xros1.0-simulator"; SUF=-xros ;;
*) echo "X86SIM_PLATFORM: ios, tvos, watchos or xros" >&2; exit 1 ;;
esac
W=$(mktemp -d "$X86SIM_SCRATCH/macbuild.XXXXXX"); trap 'rm -rf "$W"' EXIT
# one run at a time: the build dirs below are fixed /tmp paths (#495), shared by every checkout and scratch dir on
# this machine, so the lock is beside them (one under $X86SIM_SCRATCH let two checkouts build into one dir at once)
# (not descriptor 9: a build queue that starts this script may hold its slot with that one)
exec 7>/tmp/x86sim-macbuild.lock; flock 7
CC="xcrun -sdk $SIMSDK clang $T"
# build <dir> <dest> <commands>: stdin (a tar of the sources) is unpacked into /tmp/<dir> by mac() (build/linux-env.sh:
# here, in a fresh sh), <commands> make the file named like <dest> there, and it comes
# back as <dest>. A fixed <dir> per target, the same on every machine: -g records it, so an unchanged source rebuilds
# the same binary (a dir under $X86SIM_SCRATCH would differ per user). It is removed once the file is back.
# build_exe: the same for an executable.
# <commands> compile each source to an object under a fixed name, then link. One clang call for both names its object at
# random, which reaches the debug map and the UUID (no two builds matched), and ccache keeps only compiles.
build() {
	local name; name=$(basename "$2")
	# explicit checks: build_exe calls this inside an && list, where set -e is off, so a failed compile used to move an
	# empty file over the committed binary (devices booting then came up without that shim)
	# (TMPDIR the build dir too: clang's temporary objects are named in the debug map, so a binary built from a
	# home-dir TMPDIR carried that path)
	mac "rm -rf /tmp/$1 && mkdir -p /tmp/$1 && cd /tmp/$1 && TMPDIR=/tmp/$1 && export TMPDIR && tar xf - && { $3; } >&2 && cat $name; r=\$?; rm -rf /tmp/$1; exit \$r" > "$W/$name" &&
		[ -s "$W/$name" ] || { echo "build of $name failed; $2 left as it was" >&2; exit 1; }
	mkdir -p "$(dirname "$2")" && mv "$W/$name" "$2"
}
build_exe() { build "$@" && chmod +x "$2"; }
what=${*:-simshim simfb indigohid}
for w in $what; do case $w in
simshim)
	# MTLIO's LZFSE: Apple's open-source reference lzfse (BSD-3-Clause, its LICENSE beside it), the arm64jit copy
	LZFSE="lzfse_decode lzfse_decode_base lzfse_encode lzfse_encode_base lzfse_fse lzvn_decode_base lzvn_encode_base"
	tar cf - -C "$X/host/simshim/compat" simshim.c simshim_net.c simshim_abort.c simshim_xct.c simshim_haptics.c simshim_arkit.c simshim_ringtone.c simshim_nfc.c simshim_touchtrace.c simshim_residency.c simshim_respond.c simshim_respond.h simshim_sizes.c simshim_pipelines.m simshim_lane.h simshim_rows.c simshim_rows.h simshim_mtl4.m simshim_mtl4_types.m simshim_mtl4_archive.c simshim_mtl4_archive.h simshim_link.m simshim_carry.m simshim_blit.m simshim_reflect.m simshim_reflect.h simshim_present.m simshim_present.h simshim_coverage.m simshim_coverage.h simshim_tile.m simshim_tilestream.h simshim_mesh.m simshim_meshstream.h simshim_meshcc.h simshim_a64.h simshim_real.h simshim_userapp.h simshim_features.h simshim_etc.h simshim_icb.m simshim_icbwire.h simshim_mtlio.m simshim_mtlio_codec.c simshim_mtlio_codec.h -C "$X/host/simshim/diag" oslogdiag.m diagpath.h -C "$X/linux/arm64jit/third_party" lzfse -C "$X/host/metalhostd" vkmtl_copy.h vkmtl_failtime.h vkmtl_fault.h vkmtl_ibcarry.h vkmtl_sparse_carrier.h vkmtl_sparse_shim.h |
	build a64sh "$X/host/simshim/arm64$SUF/compat/libsimshim.dylib" "
		$CC -O1 -Wall -Wno-unused-variable -Wno-deprecated-declarations -fno-objc-arc -c -o tile.o simshim_tile.m &&
		cc() { $CC -O1 -Wall -Wno-unused-variable -Wno-deprecated-declarations \"\$@\"; } &&
		cc -c -o simshim.o simshim.c && cc -c -o simshim_net.o simshim_net.c && cc -c -o abort.o simshim_abort.c && cc -c -o xct.o simshim_xct.c && cc -c -o haptics.o simshim_haptics.c && cc -c -o arkit.o simshim_arkit.c && cc -c -o ringtone.o simshim_ringtone.c && cc -c -o nfc.o simshim_nfc.c && cc -c -o touchtrace.o simshim_touchtrace.c && cc -c -o residency.o simshim_residency.c && cc -c -o respond.o simshim_respond.c && cc -c -o sizes.o simshim_sizes.c && cc -fobjc-arc -c -o pipelines.o simshim_pipelines.m && cc -c -o rows.o simshim_rows.c && cc -c -o mtl4archive.o simshim_mtl4_archive.c && cc -c -DSIMSHIM_OSLOG -o oslog.o oslogdiag.m &&
		cc -fobjc-arc -c -o mtl4types.o simshim_mtl4_types.m && cc -fobjc-arc -Wno-objc-protocol-property-synthesis -c -o mtl4.o simshim_mtl4.m && cc -fobjc-arc -c -o present.o simshim_present.m && cc -fobjc-arc -c -o coverage.o simshim_coverage.m && cc -fno-objc-arc -c -o mesh.o simshim_mesh.m && cc -fno-objc-arc -c -o icb.o simshim_icb.m &&
		cc -fobjc-arc -c -o mtlio.o simshim_mtlio.m && cc -fvisibility=hidden -c -o mtlio_codec.o simshim_mtlio_codec.c &&
		cc -fobjc-arc -Wno-objc-protocol-property-synthesis -c -o link.o simshim_link.m &&
		cc -fobjc-arc -c -o carry.o simshim_carry.m &&
		cc -fno-objc-arc -c -o blit.o simshim_blit.m &&
		cc -fno-objc-arc -c -o reflect.o simshim_reflect.m &&
		$(for f in $LZFSE; do printf 'cc -fvisibility=hidden -DLZFSE_API= -w -c -o %s.o lzfse/%s.c && ' $f $f; done)
		cc -dynamiclib -framework IOKit -framework CoreFoundation -lobjc -lsqlite3 -Wl,-U,_BSPathExistsOnSystemPartition \
			tile.o \
			-Wl,-U,'_OBJC_CLASS_\$_MTLAccelerationStructureDescriptor' -Wl,-U,'_OBJC_METACLASS_\$_MTLAccelerationStructureDescriptor' \
			-Wl,-U,'_OBJC_CLASS_\$_MTLType' -Wl,-U,'_OBJC_METACLASS_\$_MTLType' \
			-o libsimshim.dylib simshim.o simshim_net.o oslog.o abort.o xct.o haptics.o arkit.o ringtone.o nfc.o touchtrace.o residency.o respond.o sizes.o pipelines.o rows.o mtl4archive.o mtl4types.o mtl4.o present.o coverage.o mesh.o icb.o mtlio.o mtlio_codec.o link.o carry.o blit.o reflect.o \
			$(printf '%s.o ' $LZFSE) &&
		(for f in *.c *.m; do
			case \$f in
			oslogdiag.m) a=-DSIMSHIM_OSLOG ;;
			simshim_pipelines.m | simshim_mtl4.m | simshim_mtl4_types.m | simshim_present.m | simshim_coverage.m | simshim_mtlio.m | simshim_link.m | simshim_carry.m) a=-fobjc-arc ;;
			*) a= ;;
			esac
			cc \$a -E -o \${f%.*}.i \$f || exit 1
		done) && python3 $X/build/lost_texts.py libsimshim.dylib *.i" ;;
swiftmetal)
	# the part of Swift's Metal overlay a device SDK's libswiftMetal has and the runtime's lacks (the MTL4 / MTLTensor
	# functions and a few more), for apps the launcher converts: host/simshim/swiftmetal/build.sh, Swift built with the
	# swift.org toolchain against Xcode's iPhoneOS.sdk (its MTL4 headers) and linked against its iPhoneSimulator.sdk
	# (XCODE_DEVELOPER, default xtool's darwin.xtoolsdk; swiftc on PATH or ISIM_TC/env.sh). It re-exports the runtime's
	# /usr/lib/swift/libswiftMetal.dylib; install name @rpath/libswiftMetal_x86sim.dylib (tests/metal/native/mtl4.md
	# "Swift overlay"). iOS only; not committed (a build product)
	[ -z "$SUF" ] || { echo "swiftmetal: iOS only" >&2; exit 1; }
	"$X/host/simshim/swiftmetal/build.sh" "$W/libswiftMetal_x86sim.dylib"
	mkdir -p "$X/host/simshim/arm64/compat" && mv "$W/libswiftMetal_x86sim.dylib" "$X/host/simshim/arm64/compat/" ;;
metalfx)
	# MetalFX.framework (the runtime has no MetalFX) for apps the launcher converts: host/metalfx/build.sh, our own
	# Objective-C and MSL compiled against Xcode's iPhoneOS.sdk (its MetalFX headers) and linked against its
	# iPhoneSimulator.sdk (XCODE_DEVELOPER, default xtool's darwin.xtoolsdk). Writes host/metalfx/arm64/MetalFX.framework
	# (install name @rpath/MetalFX.framework/MetalFX) and MetalFX.tbd (host/metalfx/README.md). iOS only; not committed
	# (a build product)
	[ -z "$SUF" ] || { echo "metalfx: iOS only" >&2; exit 1; }
	"$X/host/metalfx/build.sh" "$X/host/metalfx/arm64" ;;
simnet)
	# network capture for agents (net_capture / net_log / net_mock): libsimshim dlopens it only into third-party apps
	# whose capture is on (docs/protocols/NET.md)
	tar cf - -C "$X/host/simnet" simnet.m | build a64net "$X/host/simnet/arm64$SUF/libsimnet.dylib" "\
		$CC -O1 -Wall -Wno-unused-function -Wno-deprecated-declarations -Wno-unguarded-availability-new -fobjc-arc -c -o simnet.o simnet.m && \
		$CC -fobjc-arc -dynamiclib -framework Foundation -o libsimnet.dylib simnet.o" ;;
simmotion)
	# CoreMotion's sensors for apps (x86sim motion; docs/protocols/MOTION.md): libsimshim dlopens it into a third-party
	# app that has CoreMotion. iOS only: tvOS has no CMMotionManager, and watchOS's is not wired up
	[ -z "$SUF" ] || { echo "simmotion: iOS only" >&2; exit 1; }
	tar cf - -C "$X/host/simmotion" simmotion.m | build a64motion "$X/host/simmotion/arm64/libsimmotion.dylib" "\
		$CC -O1 -Wall -fobjc-arc -c -o simmotion.o simmotion.m && \
		$CC -fobjc-arc -dynamiclib -framework Foundation -framework CoreMotion -o libsimmotion.dylib simmotion.o" ;;
simcam)
	# the virtual camera (x86sim camera; docs/protocols/CAMERA.md): libsimshim dlopens it into a third-party app that
	# loads CMCapture, with the device feature "camera"; frames from the host's x86sim ctl simcam. iOS only, as simmotion
	[ -z "$SUF" ] || { echo "simcam: iOS only" >&2; exit 1; }
	tar cf - -C "$X/host/simcam" simcam.m | build a64cam "$X/host/simcam/arm64/libsimcam.dylib" "\
		$CC -O1 -Wall -fobjc-arc -c -o simcam.o simcam.m && \
		$CC -fobjc-arc -dynamiclib -framework Foundation -framework CoreMedia -framework CoreVideo -framework CoreGraphics -framework IOSurface \
		-framework QuartzCore -framework ImageIO -framework VideoToolbox -o libsimcam.dylib simcam.o" ;;
simbg)
	# background work for apps (x86sim bgtask; x86sim push's content-available; docs/protocols/BGTASK.md): libsimshim
	# dlopens it into third-party apps with UIKit. BackgroundTasks and UIKit are looked up at run time. iOS only
	[ -z "$SUF" ] || { echo "simbg: iOS only" >&2; exit 1; }
	tar cf - -C "$X/host/simbg" simbg.m | build a64bg "$X/host/simbg/arm64/libsimbg.dylib" "\
		$CC -O1 -Wall -fobjc-arc -c -o simbg.o simbg.m && \
		$CC -fobjc-arc -dynamiclib -framework Foundation -o libsimbg.dylib simbg.o" ;;
simax)
	# the accessibility reader for agents (snapshot / type; libsimshim dlopens it in processes with UIKit)
	# WebKit where the platform has it (not tvOS / watchOS); the visionOS / watchOS SDKs with headers are the -xcode ones
	axsdk=; axweb="-framework WebKit"
	case ${X86SIM_PLATFORM:-ios} in tvos) axweb= ;; watchos) axweb=; axsdk="SDK_WATCHOS=$X/sdks/WatchSimulator-xcode.sdk" ;;
		xros) axsdk="SDK_XROS=$X/sdks/XRSimulator-xcode.sdk" ;; esac
	AX="simax simax_engines simax_unity simax_pixels simax_actions simax_controls simax_lists"
	tar cf - -C "$X/host/simax" simax.m simax_engines.m simax_unity.m simax_pixels.m simax_actions.m simax_controls.m simax_lists.m | build a64ax "$X/host/simax/arm64$SUF/libsimax.dylib" "\
		cc() { $axsdk $CC -fobjc-arc \"\$@\"; } &&
		$(for f in $AX; do printf 'cc -O1 -Wall -Wno-unused-function -Wno-deprecated-declarations -Wno-unguarded-availability-new -c -o %s.o %s.m && ' $f $f; done)
		cc -dynamiclib -framework Foundation -framework CoreGraphics -framework QuartzCore -framework UIKit $axweb -o libsimax.dylib $(printf '%s.o ' $AX)" ;;
simaudio)
	# Speed 27: the audio devices (CoreAudio HAL stand-in, host/simaudio) for arm64 processes:
	# flat namespace + dynamic lookup, CoreAudio references weak (inert in processes without CoreAudio)
	tar cf - -C "$X/host/simaudio" simaudio.c | build a64sa "$X/host/simaudio/arm64$SUF/libsimaudio.dylib" "\
		$CC -O2 -Wall -Wno-unused-function -c -o simaudio.o simaudio.c && \
		$CC -dynamiclib -framework CoreFoundation -Wl,-flat_namespace -Wl,-undefined,dynamic_lookup -o libsimaudio.dylib simaudio.o" ;;
simfb)
	# Xcode's WatchSimulator.sdk has no IOSurface (private on watchOS): the iOS simulator SDK's headers and its .tbd with
	# the targets changed, as for simhid's IOKit below
	fw=
	if [ "${X86SIM_PLATFORM:-ios}" = watchos ] && [ ! -d "$(xcrun -sdk $SIMSDK --show-sdk-path)/System/Library/Frameworks/IOSurface.framework" ]; then
		mkdir -p "$W/fw/IOSurface.framework"
		ios=${SDK_IOS:-$X/sdks/iPhoneSimulator.sdk}/System/Library/Frameworks/IOSurface.framework
		cp -rL "$ios/Headers" "$W/fw/IOSurface.framework/"
		sed 's/arm64-ios-simulator/arm64-watchos-simulator/g; s/x86_64-ios-simulator/x86_64-watchos-simulator/g' \
			"$ios/IOSurface.tbd" > "$W/fw/IOSurface.framework/IOSurface.tbd"
		fw="-F $W/fw"
	fi
	tar cf - -C "$X/host/simfb" simfb.c simfb_hold.h simfb_pace.h simfb_glass.h simfb_aim.h -C "$X/host/iosurfaced" surf_work.h | build a64fb "$X/host/simfb/arm64$SUF/SimFramebuffer.framework/SimFramebuffer" "\
		$CC $fw -DWIDTH0=1206 -DHEIGHT0=2622 -O1 -Wall -Wno-unused-parameter -fvisibility=hidden -c -o simfb.o simfb.c && \
		$CC $fw -dynamiclib -install_name /System/Library/PrivateFrameworks/SimFramebuffer.framework/SimFramebuffer -framework CoreFoundation \
		-framework CoreGraphics -framework IOSurface -lobjc -o SimFramebuffer simfb.o" ;;
metalhostd)
	# arm64 sim target. Runs under the A64 JIT; talks to native mtlvk.
	# Each object under a fixed name: one clang call for both sources names its objects at random, and their paths
	# reach the debug map and the UUID, so no two builds were the same.
	tar cf - -C "$X/host/metalhostd" vkmtl.m vkmtl_proto.h vkmtl_reach.h vkmtl_link.h vkmtl_places.h vkmtl_runs.h vkmtl_client.h vkmtl_copy.h vkmtl_carry.h vkmtl_failtime.h vkmtl_fault.h vkmtl_ibcarry.h vkmtl_sparse_carrier.h vkmtl_sparse_shim.h metalhostd.m -C "$X/host/simshim/compat" simshim_icbwire.h simshim_meshstream.h simshim_tilestream.h simshim_features.h -C "$X/host/iosurfaced" surf_work.h | build_exe a64mtl "$X/host/metalhostd/arm64$SUF/metalhostd" "\
		$CC -O1 -g -Wall -Wno-deprecated-declarations -Wno-unguarded-availability-new -fno-objc-arc -c -o metalhostd.o metalhostd.m && \
		$CC -O1 -g -Wall -Wno-deprecated-declarations -Wno-unguarded-availability-new -fno-objc-arc -c -o vkmtl.o vkmtl.m && \
		$CC -framework Foundation -framework Metal -framework IOSurface -lobjc -o metalhostd metalhostd.o vkmtl.o && \
		$CC -O1 -Wno-deprecated-declarations -fno-objc-arc -E -o metalhostd.i metalhostd.m && \
		$CC -O1 -Wno-deprecated-declarations -fno-objc-arc -E -o vkmtl.i vkmtl.m && \
		python3 $X/build/lost_texts.py metalhostd *.i" ;;
iosurfaced)
	# Foundation + IOKit (IOCFSerialize), not IOSurface.framework.
	tar cf - -C "$X/host/iosurfaced" iosurfaced.m surf_work.h | build_exe a64ios "$X/host/iosurfaced/arm64$SUF/iosurfaced" "\
		$CC -O1 -g -Wall -Wno-deprecated-declarations -Wno-unguarded-availability-new -fno-objc-arc -c -o iosurfaced.o iosurfaced.m && \
		$CC -framework Foundation -framework IOKit -lobjc -o iosurfaced iosurfaced.o" ;;
mtlprobe)
	tar cf - -C "$X/tests/metal" mtlprobe.m shaders/probe_metallib.h shaders/probe_source.h -C "$X/host/simshim/compat" simshim_userapp.h simshim_features.h simshim_respond.h \
		-C "$X/host/metalhostd" vkmtl_proto.h |
	# compile, then link: a one-step clang -o names a random temporary object in the debug map, so no two builds matched
	build_exe a64probe "$X/tests/metal/arm64$SUF/mtlprobe" "$CC -O1 -g -Wall -Wno-deprecated-declarations -Wno-unguarded-availability-new \
		-fobjc-arc -c -o mtlprobe.o mtlprobe.m && $CC -fobjc-arc -framework Foundation -framework Metal -framework IOSurface -o mtlprobe mtlprobe.o" ;;
spawnprobe)
	# tools/native/lean/spawnprof.py's probe: libSystem only, and with Foundation (-DPROBE_OBJC)
	tar cf - -C "$X/tools/native/lean" spawnprobe.c | build_exe a64spawnprobe "$X/tools/native/lean/arm64$SUF/spawnprobe" \
		"$CC -O1 -Wall -c -o spawnprobe.o spawnprobe.c && $CC -o spawnprobe spawnprobe.o"
	tar cf - -C "$X/tools/native/lean" spawnprobe.c | build_exe a64spawnprobeo "$X/tools/native/lean/arm64$SUF/spawnprobe-objc" \
		"cp spawnprobe.c spawnprobe.m && $CC -O1 -Wall -DPROBE_OBJC -fobjc-arc -c -o spawnprobe.o spawnprobe.m && \
		$CC -fobjc-arc -framework Foundation -o spawnprobe-objc spawnprobe.o" ;;
openurl)
	# arm64 sim target. Linux inotify via svc #0xfffe.
	# compile, then link, as indigohid
	tar cf - -C "$X/host/openurl" openurl.m devctl.m bridge.m own.m openurl.entitlements | build_exe a64openurl "$X/host/openurl/arm64$SUF/openurl" "\
		$CC -O1 -g -Wall -Wno-deprecated-declarations -fobjc-arc -c -o openurl.o openurl.m && \
		$CC -fobjc-arc -framework Foundation -Wl,-sectcreate,__TEXT,__entitlements,openurl.entitlements -o openurl openurl.o" ;;
simbridge)
	# x86Sim's stand-in for Apple's CoreSimulatorBridge (X86SIM_BRIDGE=standin: the com.apple.CoreSimulator.bridge job,
	# answering host_support; docs/protocols/BRIDGE.md). Frameworks by name at run time: one source for every platform.
	tar cf - -C "$X/host/simbridge" simbridge.m apps.m settings.m hswire.h simbridge.entitlements | build_exe a64simbridge "$X/host/simbridge/arm64$SUF/simbridge" "\
		$CC -O1 -g -Wall -Wno-deprecated-declarations -fobjc-arc -fobjc-arc-exceptions -c -o simbridge.o simbridge.m && \
		$CC -fobjc-arc -framework Foundation -Wl,-sectcreate,__TEXT,__entitlements,simbridge.entitlements -o simbridge simbridge.o" ;;
netconfig)
	# Speed 26: the host network configuration into com.x86sim.host-configd (mksimdevice skips the job when this build
	# is missing: the arm64 phone then had no network state and every request failed "offline", -1009)
	tar cf - -C "$X/host/netconfig" netconfig.m | build_exe a64netcfg "$X/host/netconfig/arm64$SUF/netconfig" "\
		$CC -O1 -g -Wall -Wno-deprecated-declarations -fobjc-arc -c -o netconfig.o netconfig.m && \
		$CC -fobjc-arc -framework Foundation -framework SystemConfiguration -o netconfig netconfig.o" ;;
fpsim2host)
	# Speed 16: the FileProvider sim2host stand-in (job com.x86sim.fpsim2host, started when Files opens)
	tar cf - -C "$X/host/fpsim2host" fpsim2host.m | build_exe a64fpsh "$X/host/fpsim2host/arm64$SUF/fpsim2host" "\
		$CC -O1 -g -Wall -Wno-deprecated-declarations -fobjc-arc -c -o fpsim2host.o fpsim2host.m && \
		$CC -fobjc-arc -framework Foundation -o fpsim2host fpsim2host.o" ;;
ideagent)
	# Xcode's side of testmanagerd's IDE session (x86sim test X86SIM_XCTEST_IDE=1): Apple's DTX and XCTest classes,
	# dlopened in the phone (host/ideagent/DESIGN.md)
	tar cf - -C "$X/host/ideagent" ideagent.m | build_exe a64ideag "$X/host/ideagent/arm64$SUF/ideagent" "\
		$CC -O1 -g -Wall -Wno-deprecated-declarations -fobjc-arc -c -o ideagent.o ideagent.m && \
		$CC -fobjc-arc -framework Foundation -o ideagent ideagent.o" ;;
nisimhost)
	# the Nearby Interaction host-service stand-in (job com.x86sim.nisimhost, started at an NISession's first lookup)
	tar cf - -C "$X/host/nisimhost" nisimhost.c | build_exe a64nish "$X/host/nisimhost/arm64$SUF/nisimhost" "\
		$CC -O1 -g -Wall -c -o nisimhost.o nisimhost.c && $CC -o nisimhost nisimhost.o" ;;
bluetoothsim)
	# Bluetooth LE with virtual peripherals: bluetoothd's com.apple.server.bluetooth.le.att.xpc (job
	# com.x86sim.bluetoothsim, started at a CBManager's first lookup; x86sim bluetooth)
	tar cf - -C "$X/host/bluetoothsim" bluetoothsim.m | build_exe a64btsim "$X/host/bluetoothsim/arm64$SUF/bluetoothsim" "\
		$CC -O1 -g -Wall -Wno-deprecated-declarations -fobjc-arc -c -o bluetoothsim.o bluetoothsim.m && \
		$CC -fobjc-arc -framework Foundation -o bluetoothsim bluetoothsim.o" ;;
fseventsd)
	# the Mac fseventsd stand-in (job com.x86sim.fseventsd, com.apple.FSEvents, started at the first lookup)
	# compile, then link, as indigohid
	tar cf - -C "$X/host/fseventsd" fseventsd.c | build_exe a64fsed "$X/host/fseventsd/arm64$SUF/fseventsd" "\
		$CC -O1 -g -Wall -c -o fseventsd.o fseventsd.c && $CC -o fseventsd fseventsd.o" ;;
mmhost)
	# the FoundationModels host-service stand-in (job com.x86sim.mmhost, com.apple.modelmanager.simulator, only with
	# X86SIM_FM_RELAY; relays to a Mac through x86sim ctl fmrelay)
	tar cf - -C "$X/host/mmhost" mmhost.c xpcwire.h | build_exe a64mmh "$X/host/mmhost/arm64$SUF/mmhost" "\
		$CC -O1 -g -Wall -c -o mmhost.o mmhost.c && $CC -o mmhost mmhost.o" ;;
simhid)
	# x86Sim's own SimulatorHID (backboardd's SIMULATOR_HID_SYSTEM_MANAGER when Apple's from Xcode.xip is not set up):
	# a drop-in for Apple's, fed Indigo messages by host/indigohid as Apple's is (docs/protocols/SIMHID.md). Xcode's
	# WatchSimulator.sdk has no IOKit (private on watchOS): SIMHID_IOKIT_TBD names an IOKit.tbd to link against there
	# (the iOS simulator SDK's one with its targets changed is enough: the symbols are the same, backboardd loads IOKit)
	fw=
	if [ "${X86SIM_PLATFORM:-ios}" = watchos ] && [ ! -d "$(xcrun -sdk $SIMSDK --show-sdk-path)/System/Library/Frameworks/IOKit.framework" ]; then
		mkdir -p "$W/fw/IOKit.framework"
		sed 's/arm64-ios-simulator/arm64-watchos-simulator/g; s/x86_64-ios-simulator/x86_64-watchos-simulator/g' \
			"${SIMHID_IOKIT_TBD:-$SDK_IOS/System/Library/Frameworks/IOKit.framework/IOKit.tbd}" > "$W/fw/IOKit.framework/IOKit.tbd"
		fw="-F $W/fw"
	fi
	tar cf - -C "$X/host/simhid" simhid.m -C "$X/host/indigohid" hinge.h | build a64hid "$X/host/simhid/arm64$SUF/SimulatorHID.framework/SimulatorHID" "\
		$CC $fw -O1 -Wall -Wno-unused-parameter -fno-objc-arc -c -o simhid.o simhid.m && \
		$CC $fw -dynamiclib -install_name /System/Library/PrivateFrameworks/SimulatorHID.framework/SimulatorHID \
		-framework Foundation -framework IOKit -lobjc -o SimulatorHID simhid.o"
	case ${X86SIM_PLATFORM:-ios} in tvos) bp=AppleTVSimulator ;; watchos) bp=WatchSimulator ;; xros) bp=XRSimulator ;; *) bp=iPhoneSimulator ;; esac
	p=$X/host/simhid/arm64$SUF/SimulatorHID.framework/Info.plist
	printf '{"CFBundleExecutable": "SimulatorHID", "CFBundleIdentifier": "com.x86sim.SimulatorHID", "CFBundleInfoDictionaryVersion": "6.0",
		"CFBundleName": "SimulatorHID", "CFBundlePackageType": "FMWK", "CFBundleSupportedPlatforms": ["%s"], "CFBundleVersion": "1",
		"NSPrincipalClass": "SimHIDSystem"}' "$bp" > "$p" && plutil -convert xml1 "$p" ;;
indigohid)
	# the host side of backboardd's SimulatorHID, Apple's or x86Sim's own (job com.x86sim.indigohid, MachServices
	# IndigoHIDRegistrationPort): x86Sim's input (simhid.sock) as the Indigo messages Xcode's SimulatorKit sends
	# (docs/protocols/SIMHID.md)
	# compile, then link: a one-step clang -o names a random temporary object in the debug map, so no two builds matched
	tar cf - -C "$X/host/indigohid" indigohid.c indigo.h wheel.h indigohid.entitlements | build_exe a64ind "$X/host/indigohid/arm64$SUF/indigohid" "\
		$CC -O1 -g -Wall -c -o indigohid.o indigohid.c && \
		$CC -framework CoreFoundation -Wl,-sectcreate,__TEXT,__entitlements,indigohid.entitlements -o indigohid indigohid.o"
	# the iPhone Duo's hinge (iOS only): a bundle that runs Apple's SimulatorHID and adds the hinge services
	if [ "${X86SIM_PLATFORM:-ios}" = ios ]; then
		tar cf - -C "$X/host/indigohid" hinge.m hinge.h | build a64hinge "$X/host/indigohid/arm64/X86SimHinge.framework/X86SimHinge" "\
			$CC -O1 -Wall -fno-objc-arc -c -o hinge.o hinge.m && \
			$CC -dynamiclib -framework Foundation -framework IOKit -lobjc -o X86SimHinge hinge.o"
		p=$X/host/indigohid/arm64/X86SimHinge.framework/Info.plist
		echo '{"CFBundleExecutable": "X86SimHinge", "CFBundleIdentifier": "com.x86sim.X86SimHinge", "CFBundlePackageType": "FMWK",
			"NSPrincipalClass": "X86SimHingeHIDSystem", "CFBundleSupportedPlatforms": ["iPhoneSimulator"]}' > "$p" && plutil -convert xml1 "$p"
	fi ;;
pairsimhost)
	# a paired iPhone + Apple Watch (job com.x86sim.pairsimhost, RunAtLoad on a paired device): the IDS relay between
	# the two devices' ids_simd and CoreSimulatorBridge's pairing calls (iOS and watchOS builds)
	tar cf - -C "$X/host/pairsimhost" pairsimhost.m pairsimhost.entitlements | build_exe a64pair "$X/host/pairsimhost/arm64$SUF/pairsimhost" "\
		$CC -O1 -g -Wall -Wno-deprecated-declarations -Wno-arc-performSelector-leaks -fobjc-arc -c -o pairsimhost.o pairsimhost.m && \
		$CC -fobjc-arc -framework Foundation -Wl,-sectcreate,__TEXT,__entitlements,pairsimhost.entitlements -o pairsimhost pairsimhost.o" ;;
simswt)
	# x86sim test's helper in the test process (Swift Testing's events, XCTest issue stacks): built against Xcode's
	# <Platform>.platform Testing.framework (x86sim dev setup sdk --xip; X86SIM_XCTEST_PLATFORMS = its Platforms dir).
	# Beside it: the Testing symbols it imports (x86sim test uses it only with a Testing that exports them all) and the
	# hash of the sources it was built from (a checkout with other sources builds its own: core xctest/targets.rs simswt())
	declare -A pn=([ios]=iPhoneSimulator [tvos]=AppleTVSimulator [watchos]=WatchSimulator [xros]=XRSimulator)
	pl=${X86SIM_XCTEST_PLATFORMS:-$HOME/.config/swiftpm/swift-sdks/darwin.artifactbundle/Developer/Platforms}/${pn[${X86SIM_PLATFORM:-ios}]}.platform
	D=$X/host/simswt/arm64$SUF
	mkdir -p "$D" && "$X/host/simswt/build.sh" "$pl" "${X86SIM_PLATFORM:-ios}" "$W/libsimswt.dylib"
	nm=$(command -v llvm-nm || echo "$X/sdks/swift-6.4.2/usr/bin/llvm-nm")
	"$nm" -u "$W/libsimswt.dylib" | awk '{print $NF}' | grep '^_\$s7Testing' | LC_ALL=C sort -u > "$D/libsimswt.imports"
	(cd "$X/host/simswt" && cat $(LC_ALL=C ls -p | grep -v /) | sha256sum | cut -c1-16) > "$D/libsimswt.src"
	mv "$W/libsimswt.dylib" "$D/libsimswt.dylib" ;;
xcrt)
	# x86sim's xcresulttool in a simulator (core xctest/xcrt.rs): the shim its patched copy loads and the batch runner,
	# prebuilt (a release has no toolchain, issue #184); xcrt.src is the hash of the sources they were built from
	D=$X/host/xcrt/arm64$SUF; F=
	case ${X86SIM_PLATFORM:-ios} in tvos|watchos) F="-DXCRT_NO_IMPORTANT_USAGE -framework CoreFoundation" ;; esac
	T27=$(echo "$T" | sed 's/[0-9][0-9.]*-simulator$/27.0-simulator/')
	(cd "$X/host/xcrt" && cat $(LC_ALL=C ls -p | grep -v /) | sha256sum | cut -c1-16) > "$W/xcrt.src"
	xcrun -sdk $SIMSDK clang $T27 -O1 $F -c -o "$W/xcrtshim.o" "$X/host/xcrt/xcrtshim.c"
	xcrun -sdk $SIMSDK clang $T27 -O1 -c -o "$W/batch.o" "$X/host/xcrt/batch.c"
	xcrun -sdk $SIMSDK clang $T27 -dynamiclib -install_name /usr/lib/libxcrtshim.dylib $F -o "$W/libxcrtshim.dylib" "$W/xcrtshim.o"
	xcrun -sdk $SIMSDK clang $T27 -o "$W/batch" "$W/batch.o"
	mkdir -p "$D" && mv "$W/libxcrtshim.dylib" "$W/batch" "$W/xcrt.src" "$D/" ;;
coremlc)
	# `x86sim tool coremlc`'s compiler (core dev/coremlc): Core ML's model compiler from the iOS runtime, run without a
	# device; iOS only (it compiles for every platform). coremlc.src: the first 16 hex digits of coremlc.m's sha256
	[ -z "$SUF" ] || { echo "coremlc: iOS only" >&2; exit 1; }
	D=$X/host/coremlc/arm64
	sha256sum "$X/host/coremlc/coremlc.m" | cut -c1-16 > "$W/coremlc.src"
	xcrun -sdk $SIMSDK clang $T -O1 -fobjc-arc -c -o "$W/coremlc.o" "$X/host/coremlc/coremlc.m"
	xcrun -sdk $SIMSDK clang $T -fobjc-arc -framework Foundation -framework CoreML -o "$W/coremlc" "$W/coremlc.o"
	mkdir -p "$D" && mv "$W/coremlc" "$W/coremlc.src" "$D/" ;;
*) echo "unknown target: $w" >&2; exit 1 ;;
esac; done
# what they were built from, for CI (tests/ci/guest-binaries.lock: commit it with the binaries)
python3 "$X/tests/ci/guest_binaries.py" --built mac-build-arm64-shims.sh "${X86SIM_PLATFORM:-ios}" $what
file "$X"/host/sim*/arm64$SUF/*/* "$X"/host/sim*/arm64$SUF/*/*/* \
	"$X"/host/metalhostd/arm64$SUF/metalhostd "$X"/host/iosurfaced/arm64$SUF/iosurfaced \
	"$X"/tests/metal/arm64$SUF/mtlprobe "$X"/host/openurl/arm64$SUF/openurl "$X"/host/netconfig/arm64$SUF/netconfig "$X"/host/fpsim2host/arm64$SUF/fpsim2host 2>/dev/null | grep -i mach || true

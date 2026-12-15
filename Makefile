# x86Sim: build everything that can be built on Linux. Paths come from cli/lib/config.sh (x86sim.env).
# The simulator-side binaries in host/ are Mach-O: make sdks, then make mac builds them here (docs/DEVELOPMENT.md).

ROOT := $(CURDIR)
cfg = $(shell X86SIM_ROOT='$(ROOT)' sh -c '. cli/lib/config.sh; echo "$$$(1)"')
PREFIX := $(call cfg,X86SIM_PREFIX)
DBUILD := $(call cfg,X86SIM_DARLING_BUILD)
# aarch64 hosts run the simulator natively (docs/NATIVE.md): no JIT (dynarmic), no i386 target, an arm64 simhost
HOSTARCH := $(shell uname -m)
ifneq ($(filter aarch64 arm64,$(HOSTARCH)),)
JITSUBS :=
I386 :=
SIMHOST_ARCH := arm64
else
JITSUBS := external/dynarmic
I386 := -DTARGET_i386=OFF
SIMHOST_ARCH := x86_64
endif

.PHONY: all help submodules mtlvk lavapipe dsc-builder darling darling-configure darling-install sdks mac mac-diag clean

all: mtlvk darling

help:
	@echo "make submodules         init external/darling (recursive), external/metal2vulkan and, on x86_64, external/dynarmic"
	@echo "                        (on aarch64 the whole native setup is tools/native/build.sh, docs/NATIVE.md)"
	@echo "make mtlvk              linux/mtlvk (Rust, Vulkan): Metal stand-in, Linux side"
	@echo "make lavapipe           linux/mtlvk/target/lavapipe: Mesa's CPU Vulkan driver for a device's GPU setting \"cpu\""
	@echo "                        (build/lavapipe.sh; needs an LLVM with static libraries, or use your distribution's lavapipe)"
	@echo "make dsc-builder        linux/dsc-builder/target/x86sim-dsc-builder: builds dyld_sim_shared_cache_arm64 on Linux"
	@echo "                        for iOS 26.x runtimes (build/dsc-builder.sh)"
	@echo "make darling            configure (once) and build Darling in $(DBUILD)"
	@echo "make darling-install    build + install Darling into $(PREFIX) (sudo: bin/darling is setuid root;"
	@echo "                        SUDO_PASS from the environment or a sudo prompt)"
	@echo "make sdks               sdks/MacOSX.sdk from Apple's public CDN + a substitute sdks/iPhoneSimulator.sdk built from"
	@echo "                        the runtime in runtimes/ (no Mac, no Apple ID; x86sim dev setup sdks, docs/DEVELOPMENT.md)"
	@echo "make mac                build the simulator-side Mach-O binaries (host/*/arm64, simhost) on Linux with sdks/"
	@echo "make mac-diag           build the optional arm64 diagnostic shims (host/simshim/diag/arm64)"

submodules:
	git submodule sync --recursive
	git submodule update --init external/metal2vulkan
	build/submodules.sh $(JITSUBS) external/darling   # without the nested ones nothing builds

mtlvk:
	cd linux/mtlvk && cargo build --release

lavapipe:
	build/lavapipe.sh

dsc-builder:
	build/dsc-builder.sh

darling-configure:
	@test -f "$(DBUILD)/build.ninja" || cmake -S external/darling -B "$(DBUILD)" -G Ninja \
		-DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
		-DCMAKE_INSTALL_PREFIX="$(PREFIX)" $(I386) -DENABLE_METAL=OFF \
		-DCMAKE_C_FLAGS=-fno-objc-constant-literals -DCMAKE_CXX_FLAGS=-fno-objc-constant-literals \
		$(shell build/darling-options.sh --args | sed "s/.*/'&'/" | tr '\n' ' ')
	@# Darling as x86Sim uses it (build/darling-options.sh): a build dir configured before is switched over too
	@build/darling-options.sh "$(DBUILD)"

darling: darling-configure
	ninja -C "$(DBUILD)"

darling-install: darling-configure
	tools/debug/dinstall.sh

sdks:
	cli/x86sim dev setup sdks

mac:
	SIMHOST_ARCH=$(SIMHOST_ARCH) build/mac-build-simhost.sh
	build/mac-build-arm64-shims.sh simshim simaudio simfb indigohid metalhostd iosurfaced mtlprobe openurl netconfig fpsim2host

mac-diag:
	build/mac-build-diag.sh

clean:
	cd linux/mtlvk && cargo clean

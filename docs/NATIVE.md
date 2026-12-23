# isim native: the iOS simulator runtime on arm64 Linux, without a JIT

isim runs Apple's arm64 iOS simulator runtime (iOS 27.3, 24C64) on Apple-silicon Macs running Linux. The
simulator's code runs **natively** on the CPU. Darling supplies the Darwin side and the Linux GPU supplies Metal.
CPU execution needs no dynarmic, arm64jit, AOT cache or CPU translation.
The x86_64 setup this repo grew out of (x86Sim: the same runtime on x86_64 Linux through a JIT) still builds and
runs unchanged on x86_64 hosts. Everything here is about aarch64 hosts with 16 KiB pages.

SpringBoard boots to Home on M3 Pro with Metal through metalhostd and mtlvk. The default path translates
AIR to SPIR-V. The [native AGX build](#native-agx) runs code from Apple's compiler, which runs
on the same Linux host. On M3 Pro it rendered Home, a swipe to widgets, Settings, a Safari page and Maps
with translation disabled. Unsupported pipelines still fail.

There is no sound yet: the simulated phone runs silently.

**Which Macs:** the native AGX build runs on M3 Pro, M4, A18 Pro and M5 Pro. It should also run on M3 Max, M4 Pro, M4 Max
and M5 Max, but nobody has tested it there yet. The same goes for M3 and M5, the base chips: we have only compiled shaders
for them on a PC. On every Ultra and every M1 and M2 it refuses every shader for now. Use the default build there: it has no
such list of chips, but it has only been started on M3 Pro and M5 Pro so far.
`tools/native/isim doctor` tells you which of these applies to your Mac, in its line `native build`. It needs only a fresh
clone ("Building and running" has the command), nothing built. Its FAILs are then what you haven't built.

Coming from v15 or older? "Updating from v15" says what to build again.

**On an M3, M3 Pro or M3 Max, the native build needs the GPU firmware of macOS 27.2 or newer.** It comes with the small macOS
that the Aurora installer puts next to Linux, not with your own macOS, and an installation from before 16 December 2026 can
have an older one. This shows the version:

```sh
cat /proc/device-tree/chosen/*,os-fw-version | tr '\0' '\n'
```

If it is below 27.2, use the default build or upgrade. To upgrade, first update your own macOS to 27.2 if the Mac's system
firmware is older (the same command with `system-fw-version`), then run `sudo aurora-stub upgrade-stub --version beta` in
Linux. With `--dry-run` added, it only shows what it would do. The upgrade takes at least one visit to Recovery; read [its
guide](https://github.com/aurora-silicon/apfs/blob/main/docs/upgrade-stub.md) before. With older firmware the driver refuses
compute shaders and most drawing shaders; `tools/native/isim doctor` warns about it, too.

## Quick start

After a build (see "Building and running"), on the aarch64 Mac. Before the first `isim view`, run `tools/native/build.sh viewer`.
Before the first `isim dev`, run `tools/native/toolchain.sh` ("App dev loop"). That one needs Apple's `Xcode_27.3.xip` in
`~/Downloads`, and to download it you need a free Apple ID.

```sh
tools/native/isim doctor                    # what is missing: Darling, holder, runtime, Vulkan, disk
tools/native/isim boot                      # warm boot of ~/isim-native/devices/iphone (made from the golden if new)
tools/native/isim view                      # the device in a window: mouse = touch, keyboard, Home/Lock/rotate keys
tools/native/isim dev watch                 # build, install, launch tools/native/apps/hello, again on every save
tools/native/isim stop                      # parks it at Home (frozen, memory reclaimed): the next boot is a thaw
```

The first `isim boot` from a terminal also installs the login prewarm (`ISIM_AT_LOGIN=0`: not), so a device boots
cold once and then only thaws, after a host reboot too (docs/native/RESUME.md). `isim prewarm --at-login` at install
time does it before the first `isim boot`.

With the native compiler ("Native AGX"), a prewarm also opens the system apps and screens once, before it parks the
phone, so their shaders compile then and not under your finger. It stops as soon as you ask for the device, and the next
prewarm does the rest. Each step runs once per compiler cache, not per phone. A login prewarm uses the settings in
`~/isim-native/native.env`, as every start does. If they or the compiler server are missing, it fails and says so in the
journal (`journalctl --user -u isim-prewarm-iphone`) instead of booting a phone that has nothing prepared.

`ln -s "$PWD/tools/native/isim" ~/.local/bin/isim` puts it on the PATH. "The isim command" lists the rest.

## Layout

```
 Linux (aarch64, 16 KiB pages)                     Darling (rootless: user + mount namespace)
 ─────────────────────────────                     ──────────────────────────────────────────
 tools/native/darling-holder.sh ──nsenter──►  /opt/isim/darling (the DESTDIR install, bind-mounted)
                                               mldr ─► Darling's arm64 dyld ─► runtime usr/lib/dyld_sim
                                                      (DYLD_ROOT_PATH = RuntimeRoot)
                                                      ─► dyld_sim_shared_cache_arm64{,.01..} at 0x1C0000000
                                                      the cache's libsystem_sim_*_host link Darling's own
                                                      libsystem_kernel / platform / pthread
 darlingserver (Mach IPC, VM, memfds)        ◄────── every Darwin process (RPC)
 mtlvk (Vulkan: Honeykrisp) ◄── AF_UNIX ──────────── metalhostd (MTLSimDriver host side, launchd_sim job)
 SimFramebuffer ring  <dev>/simfb.ring ◄──────────── backboardd + SimFramebuffer.framework (host/simfb)
 simfb2png.py, isim-view, launcher readers           launchd_sim ◄─ simhost-arm64 ◄─ boot.sh
                                                     every job: DYLD_INSERT_LIBRARIES = libsimshim (+ simaudio)
```

### The launcher on this host

The x86sim launcher (tools/launcher) is meant to run phones natively too, but it can't start one on a Mac yet: our test with
v16 on an M3 Pro ended with "no container launcher after 60 s". Use `tools/native/isim` instead. The launcher has two settings
for this, from the environment or x86sim.env:

- `X86SIM_NATIVE`: whether the phone's code runs on the CPU as it is, with no translator and none of its caches or
  checks. Unset, the launcher's own architecture decides: on in an aarch64 build, off in an x86_64 one. `0` on aarch64
  leaves nothing to run the phone, and `1` on x86_64 still needs the translator: both are only for debugging.
- `X86SIM_DARLING_BIN`: a program to run in place of `$X86SIM_PREFIX/bin/darling`, taking the same arguments, for a host
  without a setuid Darling install (a rootless wrapper that holds a user namespace and enters it).

## Loading: Darling's dyld, then dyld_sim

Darling's arm64 dyld sees `DYLD_ROOT_PATH` and hands each simulator process to the runtime's own `dyld_sim`
(`useSimulatorDyld`). dyld_sim maps the simulator shared cache and runs Apple's code as is. Inside the cache, the
`libsystem_sim_{kernel,platform,pthread}_host` dylibs link Darling's host libsystem, so system calls, Mach traps
and pthreads go through Darling the same way as for a macOS binary under Darling. Apple's arm64 code runs
directly. The x86Sim JIT, with its stub dylibs and signature hooks, is not involved. In mldr, the arm64host
re-exec is `#ifdef __x86_64__`, so it is compiled out.

The environment a simulator process needs (tools/native/mkdev.py writes it into `sim.env`, `boot.sh` and
launchd_sim's bootstrap plist):
- `DYLD_ROOT_PATH`, `DYLD_SHARED_CACHE_DIR=<RuntimeRoot>/System/Library/Caches/com.apple.dyld/`.
- `SIMULATOR_ROOT` and `IPHONE_SIMULATOR_ROOT`. Without `SIMULATOR_ROOT`, libsystem_featureflags traps:
  "BUG IN CLIENT OF LIBFEATUREFLAGS: No SIMULATOR_ROOT", and Swift/Foundation exit with 133.
- The CoreSimulator variables: `SIMULATOR_RUNTIME_VERSION`/`_BUILD_VERSION`, `SIMULATOR_UDID`, `_MODEL_IDENTIFIER`,
  `_MAINSCREEN_*`, `SIMULATOR_CAPABILITIES`, `HOME`/`CFFIXED_USER_HOME`/`TMPDIR`, and so on.

### What native needed, in the order it came up

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | "Library not loaded: /usr/lib/libSystem.B.dylib … incompatible platform" | dyld_sim silently skipped the shared cache. Its `F_ADDFILESIGS_RETURN` / `_FOR_DYLD_SIM` fcntl must report coverage up to the cache's code signature, which darlingserver can't parse | The isim-darling-xnu fork answers `F_ADDFILESIGS*` itself and covers the file up to its signature blob |
| 2 | SIGSEGV in dyld_sim right after it reads the thread register TPIDRRO_EL0 | On Linux that register reads 0, but Darwin keeps its TSD base there | dyld 5a19fd7a: dyld's mmap slot is wrapped by `simMmap`, and dyld_sim's own segments are rewritten. Reads of Darwin's thread-specific data go to a slot of the native thread, lone reads become a UDF trap that is emulated, and CPU-number reads become rseq loads |
| 3 | Every sim process spent 0.5 s starting | 95% of samples were in `simScanSites`, which scanned the 1.5 GB of cache text in every process | dyld 67b222b9: sites are recorded per mapping in `/private/var/db/dyld/isim-tsd/<cacheUUID>-<fileoff>-<size>` and checked, not rescanned. Only pages that hold a site are made writable. The key includes the size because dyld_sim also maps 0x4000-byte probes at offset 0 |
| 4 | dyld_sim TSD reads still trapped | dyld_sim clears the register's low three bits with another mask than the one looked for | dyld 7d37250c accepts every such mask |
| 5 | launchd_sim SIGTRAP: "BUG IN LIBDISPATCH: QoS Maintenance support required" | Upstream Darling's `bsdthread_register` reports no workqueue features. Darling's own libdispatch has that check removed, but Apple's sim libdispatch does not | The forks' `isim` branches: workqueue features plus XNU-style async kevent workqueues for "foreign libSystem" processes (`darling_foreign_libsystem()`), and about 180 other runtime fixes from x86Sim. Their x86_64-only parts build for aarch64 with xnu 5f8563d9 |
| 6 | darlingserver abort after "simhost: sent service port" | `bank.c:1093` asserts `ba_thread_group != NULL`, but Darling has no thread groups | darlingserver ad949be |
| 7 | backboardd showed no frames: "failed to query region 0xffff3c08c000 … Failed to decode shmem" | `dtape_region_lookup` cut user addresses off at the x86 limit 0x800000000000, but arm64 Linux user VAs reach 2^48 | darlingserver 0503cda (`DTAPE_USER_VA_END`, also used for `map->max_offset`) |
| 8 | SpringBoard SIGTRAP every ~23 s | sqlite checks each FTS tokenizer pointer with `mincore(ptr, 8)` and stops the process on failure. A 4 KiB-aligned mincore gets EINVAL on 16 KiB pages | xnu 17610576 aligns to `vm_page_size` and retries at 16K/64K |
| 9 | The boot overlay stayed up for ~2.5 min ("Accessibility ready in 52 s") | libAccessibility checks `geteuid() == 0`, and Darling returns euid 0. That sent backboardd's main thread into an AX IPC to its own blocked AX server, which then timed out | simshim (be2fc96f): a dyld interpose of `geteuid` returns 501 for callers inside libAccessibility's `__TEXT` and for fileproviderd. It replaces the JIT's `h_geteuid` hook |
| 10 | Shims made raw `svc` calls with x86_64 Linux syscall numbers | Under the JIT the host was x86_64 | `host: map Linux syscall numbers to arm64` (8f78e4b3): a runtime probe picks the arm64 numbers (gettid, memfd_create, ftruncate, …) in simfb, openurl, fseventsd, bluetoothsim and simshim_net |

### 16 KiB pages

Darwin arm64 already uses 16 KiB pages, but a few places assumed 4 KiB pages from the x86_64 host:

| Where | Fix |
|---|---|
| darlingserver: guest memfd imports (syscall 599, zero-copy Metal buffers), region compare at 4 KiB offsets, frozen-copy copyout over 4 KiB-multiple destinations | darlingserver ca43a6fe rounds by the host page |
| `hw.pagesize` sysctl was hard-coded to 4096 (getpagesize()/sysconf in guests) | xnu 2f095ad5 answers `vm_page_size` |
| `mincore` alignment | xnu 17610576 |
| mtlvk host-pointer import: Honeykrisp's `minImportedHostPointerAlignment` is 0x4000, so 4 KiB-multiple buffers were mirrored | mtlvk (319a4541) takes the page size from sysconf and maps and imports by max(page, import alignment) when the memfd covers it |
| simfb ring slots: the `MADV_REMOVE` trim got EINVAL | simfb (7abb15af) trims inward to whole host pages, learning the granule on EINVAL |
| 4 KiB-aligned `mprotect` in the simshim, metalhostd and vkmtl code patches | 38bc2244: `shim_patch_bytes` does a host-page mprotect, then write, then R-X, then `sys_icache_invalidate` |

These Darling fixes are on the forks' `isim-native` branches. The isim-darling `isim-native` commit that
`external/darling` pins also pins those branches (docs/REPOS.md lists the SHAs), so a plain submodule update gets
them all. isim-darling 9f29f870 builds `sourcekitdInProc` only when the toolchain has an x86_64 slice, which an
aarch64 configure needs.

## Rootless Darling

Stock Darling installs `bin/darling` setuid root. isim installs nothing system-wide and needs no root:

- Darling is configured with the prefix `/opt/isim/darling` and installed with `DESTDIR=$ISIM_WORK/dinst`.
- `tools/native/darling-holder.sh` starts one holder process with `setsid unshare -r -m`. The holder
  bind-mounts `dinst/opt` at `/opt` inside its new user and mount namespace, writes its pid to
  `$ISIM_RUN/userns.pid`, and sleeps. It closes inherited fds first, so a caller's pipe is never held open.
- Each call joins the holder with `nsenter --preserve-credentials -t <pid> -U -m` and runs
  `/opt/isim/darling/bin/darling "$@"`. That is Darling's own launcher, which now runs as "root" inside the
  namespace. A `flock` serializes holder start-up. `DPREFIX` defaults to `$ISIM_WORK/dprefix`.
- `ISIM_DARLING_TREE`, `ISIM_RUN` and `DPREFIX` select another install, holder and prefix, so two Darling trees
  can run side by side, for example with `darling` and `darling-isim`.
- The host filesystem is at `/Volumes/SystemRoot` inside Darling. Every path that mkdev.py hands to Darling is
  the host path under that prefix.

The host only needs unprivileged user namespaces (`unshare -r -m true` must work).

## Graphics, display and input

```
 iOS sim process (Darling, arm64 Mach-O)                        Linux host (native ELF)
 UIKit/CoreAnimation ──Metal──► MTLSimDriver (Apple's)
                                 │ XPC com.apple.metal.simulator[.<proc>]
                                 ▼
                           metalhostd (host/metalhostd + vkmtl.m)
                                 │ AF_UNIX $X86SIM_MTLVK_SOCKET ─────────► mtlvk (linux/mtlvk, metal2vulkan:
                                                                           AIR→SPIR-V, Vulkan, memfd import of
                                                                           guest memory via syscall 599)
 IOSurfaces across processes: iosurfaced (com.apple.IOSurface.Remote)
 backboardd ── SimFramebuffer.framework (host/simfb): each swap copies BGRA into <dev>/simfb.ring ──► readers
 backboardd ── SimulatorHID (host/simhid, or Apple's + host/indigohid) ◄── taps/keys from the launcher
```

- **Who renders:** CoreAnimation renders in backboardd, and apps render their own layers. With Metal, every
  process gets a device through metalhostd → mtlvk. Without Metal (`ISIM_METAL` unset), CoreAnimation uses its
  CPU renderer.
- **simfb doesn't need the GPU:** it receives the final IOSurface from backboardd's display pipeline. A home
  screen needs only launchd_sim, backboardd, SpringBoard and simfb. Metal improves speed and compatibility.
- **Screenshots:** `tools/native/simfb2png.py <dev>/simfb.ring out.png --wait 60 --info` (stdlib only). The reader
  moves the ring's `want_ns` ahead so simfb keeps publishing. The launcher's ring readers (screenshot, viewer,
  serve) read the same layout (docs/protocols/SIMFB.md).
- **Metal on the device:** `ISIM_METAL=all` at device creation adds the `com.x86sim.metalhostd` job (MachServices
  `com.apple.metal.simulator[.<proc>]`). `build.sh boot` starts mtlvk on `<dev>/mtlvk.sock`. metalhostd reaches it
  with Linux syscalls, so the socket is a host path.

The x86Sim JIT patched some guest code by signature at load time. Natively there is no such hook point, so each
patch is either unnecessary or done in libsimshim, which `DYLD_INSERT_LIBRARIES` brings into every job. The
native patches only switch on when libsimshim detects it is running natively:

| JIT patch | Native |
|---|---|
| BackBoardServices `-[_BKSHIDUISensorOverseer _connectionLock_connectToRemoteServiceIfNeeded]` → nil (a race that aborted SpringBoard with "we must have a remote target") | libsimshim: a masked signature scan when the image loads, a prologue check, then the method answers nil. `X86SIM_A64_UISENSOR=1` turns it off |
| RenderBox ImageProvider GPU wait raised from 2000 to 30000 ms | libsimshim rewrites the {250, 2000, 5000} ms table entry to `X86SIM_A64_RB_TIMEOUT_MS` (default 30000; 0 leaves it alone) |
| `geteuid` → 501 for libAccessibility / fileproviderd | libsimshim dyld interpose (table above, #9) |
| libobjc `_collecting_in_critical` guard (under the JIT, PCs were host PCs) | Not needed if Darling's `thread_get_state` returns real ARM_THREAD_STATE64 PCs. If wrong, the symptom is rare `objc_msgSend` crashes after cache growth |
| ASTC decode / fp16 helpers | Not needed: real NEON and fp16 |

`X86SIM_A64_STATS=1` logs each native patch: the image, the address, and whether it worked.

GPU results: on an M3 Pro (Vulkan 1.4, Mesa 26.3 Honeykrisp), `mtlvk selftest` and `mtlvk selftest-compute`
(AIR→SPIR-V compute) both pass, and buffers are imported as host pointers with no mirroring. `/dev/udmabuf` isn't
needed. M3 Pro, M4, A18 Pro and M5 Pro also pass the Borealis overlay tests for native compute,
graphics, shader-object replay and four native mtlvk pipeline tests. Three of those pipelines occur in the
54-pipeline Home capture. The fourth tests a separate QuartzCore clear. All 54 compiled offline for each
chip. The subsequent M3 Pro session imported 336 render pipelines (including `VfxXg/Xgc`) and
11 compute pipelines (including `SiriBlur`). Another 92 render states matched previously imported inputs.
The [pass log audit](../tests/metal/native/README.md#audit-a-native-session) explains the evidence required
to count a reused pipeline. This session covers those specific UI interactions.

### Native AGX

By default mtlvk translates Metal shaders to SPIR-V. Built with `native-agx`, it runs GPU code that Apple's own Metal
compiler makes on the same Mac, and translates nothing: what cannot be imported is refused by name. Supported: G15S (M3 Pro,
M3 Max), G16G (M4), G17P (A18 Pro, M4 Pro, M4 Max) and G17S (M5 Pro, M5 Max). G15G (M3) and G17G (M5) were compiled and
imported on a PC, and never run on the chip. Not every chip has everything yet; the rest is refused by name. Mesh pipelines
with an object stage run on G17S in the hardware's own stage. There, an object function that writes to a buffer is refused,
because the hardware can run some of its threads twice. On the other chips object functions become a compute kernel in front
of the draw. That way has run on an M3 Pro and an A18 Pro, and all the tests that we ran there were right. An M4 hasn't run it
yet. On an M5 Pro, all the object tests that we ran were right, too. We left out one with 66,000 object threadgroups there,
because it can end in a GPU page fault ([mesh_tess.md](../tests/metal/native/mesh_tess.md) has the details). All chips take tile
functions and explicit imageblocks in a render pass. An app can choose tiles of 16x16 or 32x32 pixels, in anti-aliased passes
32x16 as well, and no other size. Sparse resources need a kernel driver with GPU soft faults, and on G15S and G16G that
driver has to be `aurora-agx`.

**Version 13 of this guide was followed on an M3 Pro on 22 December 2026, from a clean checkout to a complete Home screen,
with nothing refused.** Since then the tags and step 5 have changed. Darling was built on that Mac. No other Mac has been
through these steps yet, and this wasn't part of the test:

- The iOS runtime was already on the Mac, so the 9 GB download wasn't repeated.
- All packages were installed before, so the package lists haven't been tried on an empty system.
- Some steps ran side by side and not in this order, and `build.sh` ran step by step, not as one command.
- The user unit in step 5 and the start at login weren't tried.
- The default build was only booted with a Darling built elsewhere, from the same commits.

With six fast cores at low priority, the commands took about 45 minutes added up: 9 for isim's sources, 21 for Darling, 7 for
the rest of isim, 6 for Mesa and 1 for Apple's compiler. The first native boot, with nothing compiled yet, reached Home after
33 seconds.

**On an M3, M3 Pro or M3 Max, check the GPU firmware before you start:** it has to be 27.2 or newer ("Which Macs" at the top says how).

1. **Build isim** with `tools/native/build.sh` and boot it once ("Building and running").
2. **Borealis with the native import.** It is a tag of its own in aurora-silicon/mesa, for this version of isim: the branch
   `aurora-wip` takes that code in parts and doesn't have all of it yet. Clone it next to the isim checkout, not into it.
   `--depth 1` leaves out Mesa's history: 409 MB instead of 1.2 GB.

   ```sh
   git clone --depth 1 --branch isim-native-16-pre1 https://github.com/aurora-silicon/mesa.git && cd mesa
   meson setup build -Dbuildtype=release -Dcpp_link_args=-fno-use-linker-plugin -Dvulkan-drivers=aurora \
       -Dgallium-drivers= -Dplatforms=x11,wayland -Dmesa-clc=enabled -Dprecomp-compiler=enabled && ninja -C build
   ```

   Don't leave out the first two options, because they make the driver that we test. Without `-Dbuildtype=release`, Mesa
   optimizes less and keeps assertions in the driver, and a failed one ends mtlvk. `-fno-use-linker-plugin` is for GCC, which
   otherwise optimizes the driver once more while linking it: nothing breaks without it, you only get a driver that we've
   tested less.

   With these options the build needs, besides meson and ninja: a C and C++ compiler, pkg-config, glslang, Python with
   mako, PyYAML and packaging, and the development files of LLVM, clang, the SPIR-V LLVM translator (of the same LLVM
   version), SPIRV-Tools, libdrm, Wayland, libX11, libxcb, libXrandr and libxshmfence. It wants wayland-protocols 1.50, and
   meson downloads that if yours is older. The list comes from our own build on Arch Linux and hasn't been tried on other
   distributions. Your distribution's build dependencies for Mesa cover most of it: `dnf builddep mesa` on Fedora, the
   `makedepends` of the `mesa` package on Arch.

   The driver is `build/src/aurora/vulkan/libvulkan_aurora.so` in the Mesa tree. Do not install it system-wide. Point an
   overlay at it, with an absolute path. Still in the Mesa tree:

   ```sh
   printf '{"file_format_version":"1.0.0","ICD":{"library_path":"%s","api_version":"1.4.0"}}\n' \
       "$PWD/build/src/aurora/vulkan/libvulkan_aurora.so" > overlay.json
   ```

   Then go back to the isim checkout. All further steps start there.
3. **mtlvk,** in a target directory of its own, so that it does not replace the default build's:

   ```sh
   (cd linux/mtlvk && cargo build --locked --release --features native-agx --bin mtlvk --target-dir target/native-agx)
   ```

   The program is `linux/mtlvk/target/native-agx/release/mtlvk`. The `ray-tracing-test` feature is for the test suite only.
4. **Apple's compiler.** This needs 7-Zip, clang, lld and llvm-lipo. Both downloads come from Apple and need no Apple ID:

   ```sh
   cli/x86sim dev setup sdks             # sdks/MacOSX.sdk: two small libraries for the compiler are built with it
   cli/x86sim dev setup metal --native   # about 840 MB; the Metal toolchain, this Mac's slice of it
   ```

   `dev setup sdks` looks for the iOS runtime under `runtimes/`, where the `runtime` step puts it, and doesn't know `ISIM_RT`.
   If you gave step 1 a runtime of your own that way, link it there first:

   ```sh
   mkdir -p runtimes/ios-27.3-24C64-arm64
   ln -s "$(realpath ~/isim-native/rt)" runtimes/ios-27.3-24C64-arm64/RuntimeRoot
   ```

   The toolchain is Apple's: never pass it on, nor what it compiles.
5. **Start the compiler server** and wait for `oncc: ready on ...`. It needs Python 3 and `libblake3.so` (some distributions
   have that name only in the development package), and an instruction decoder built from the Mesa tree of step 2. The
   [compiler notes](../tests/metal/native/README.md#compile-on-the-mac-itself) say what the server does.

   The server finds out which chip your Mac has, from the GPU's kernel driver, and names it in its `ready` line
   (`... for g15s`). M3 Max is named `g15s` too, M5 Max `g17s`, and M4 Pro and M4 Max `g17p`. On a chip the native build
   does not support it stops and says so: use the default build there.

   ```sh
   src=$PWD/tests/metal/native private=~/isim-native/agx; mkdir -p -m 700 "$private"
   mesa=/abs/mesa; python3 -B "$src/agx3walk.py" "$mesa" "$private/libagx3walk.so"
   export LD_LIBRARY_PATH="$private" ISIM_RUNTIME_ROOT=~/isim-native/rt
   export ISIM_DARLING_TREE=~/isim-native/dinst/opt ISIM_RUN="$private/run" DPREFIX="$private/dprefix"
   python3 -B "$src/oncc.py" serve "$private/oncc.sock" --toolchain ~/.local/share/omarchy-apple-dev/metal/current \
       --mesa "$mesa" --darling "$PWD/tools/native/darling-holder.sh" --cache user --jobs 4
   ```
   `--cache user` keeps what it compiles in `~/.cache/isim/native/<runtime build>`, for every phone of yours. After an
   update it compiles all of it again in the background when a phone first starts, not when an app first needs it.

   An update can also bring a newer version of the two small libraries that step 4 builds. The old ones go on working, only
   slower. A phone's start and `isim doctor` tell you when yours are old, and give you the command that renews them.

   To have it at every login, as `isim prewarm --at-login` needs it, make it the user unit `isim-oncc.service` instead
   (`~/.config/systemd/user/isim-oncc.service`, absolute paths, then `systemctl --user enable --now isim-oncc`):

   ```ini
   [Unit]
   Description=isim: the native Metal compiler server
   StartLimitIntervalSec=120
   StartLimitBurst=20

   [Service]
   Restart=on-failure
   RestartSec=2
   UMask=0077
   Environment=LD_LIBRARY_PATH=%h/isim-native/agx ISIM_RUNTIME_ROOT=%h/isim-native/rt
   Environment=ISIM_DARLING_TREE=%h/isim-native/dinst/opt ISIM_RUN=%h/isim-native/agx/run DPREFIX=%h/isim-native/agx/dprefix
   ExecStart=/usr/bin/python3 -B /abs/isim/tests/metal/native/oncc.py serve %h/isim-native/agx/oncc.sock \
       --toolchain %h/.local/share/omarchy-apple-dev/metal/current --mesa /abs/mesa \
       --darling /abs/isim/tools/native/darling-holder.sh --cache user --jobs 4

   [Install]
   WantedBy=default.target
   ```

   Its messages, the `ready` line too, are in `journalctl --user -fu isim-oncc`. The restarts help if the server starts
   before the GPU's driver is ready, or before your login has access to the GPU. On a chip that is not supported they end
   after 20 tries, and the messages name the chip.
6. **Boot with it.** Its settings are the lines of `~/isim-native/native.env` (`$ISIM_WORK/native.env`), which `build.sh` and
   `isim` read on every start, from a shell or at login. `/abs/mesa` is the Mesa tree of step 2:

   ```sh
   cat > ~/isim-native/native.env << END
   ISIM_AGX_SOCKET=$HOME/isim-native/agx/oncc.sock
   ISIM_AGX_COMPILER=$PWD/tests/metal/native/oncc_client.py
   ISIM_AGX_ICD=/abs/mesa/build/src/aurora/vulkan/libvulkan_aurora.so
   ISIM_MTLVK_BIN=$PWD/linux/mtlvk/target/native-agx/release/mtlvk
   VK_DRIVER_FILES=/abs/mesa/overlay.json
   VK_LOADER_LAYERS_DISABLE=~all~
   MESA_SHADER_CACHE_DISABLE=true
   END
   ISIM_METAL=all tools/native/build.sh device boot home
   ```

   Use another shell than the server's, so that its `ISIM_RUN` and `DPREFIX` do not reach the phone. A value stands as it
   is, without quotes. A shell that exports an `ISIM_AGX_*` variable or `ISIM_MTLVK_BIN` itself uses only what it exports.

mtlvk's log then says `native AGX only, translation disabled`, and `direct AGX ...` for each pipeline. `NATIVE REFUSAL` names
what it could not run. To go back, move `native.env` away (and unset every `ISIM_AGX_*` variable and `ISIM_MTLVK_BIN`): the default
build refuses to start with them set. Boot once by hand after that, or the next login prewarm reports them as missing.

### Updating from v15

This version comes with a new Darling. The iOS runtime, Apple's Metal toolchain and your phone stay as they are.

With the native build, stop the compiler server first, because it runs in the Darling that is replaced here
(`systemctl --user stop isim-oncc`, or Ctrl-C). Then, in the isim checkout:

```sh
tools/native/build.sh shutdown
git fetch origin tag isim-native-16-pre1 && git checkout isim-native-16-pre1
git submodule update external/metal2vulkan      # `build.sh fetch` would leave the old one there
tools/native/build.sh fetch darling install holder mtlvk launcher viewer
```

If v15's build of Darling is still in `~/isim-native`, `darling` compiles only what has changed. Don't leave Darling out: v15's
keeps the links to a phone's sockets in a folder that all users of the computer share.

For the native build, make the two small libraries for Apple's compiler again. Without this command, the old ones stay, and
shaders compile no faster than before. It downloads nothing if the toolchain is there:

```sh
cli/x86sim dev setup metal --native
```

Then, in the Mesa tree:

```sh
git fetch origin tag isim-native-16-pre1 && git checkout isim-native-16-pre1
meson configure build -Dbuildtype=release -Dcpp_link_args=-fno-use-linker-plugin && ninja -C build
```

These two options weren't in v15's guide. They make the driver that we test; step 2 of "Native AGX" says what each of them does.
Mesa compiles all its files again after this change.

Then build mtlvk as in step 3, and the instruction decoder with the first two lines of step 5: the server doesn't take one
made from another Mesa. Start the server (`systemctl --user start isim-oncc`, or as in step 5), then start the phone
(`tools/native/isim boot`). The server compiles the shaders it knows again, in the background.

From v14 or v13, the steps are the same.

Coming from v13 with an `isim-oncc.service` of your own, you can take `--chip` and the chip's name out of it, because the
server finds the chip itself.

### mtlvk startup and caches

metal2vulkan's runtime already keeps two caches in `DeviceOptions::pipeline_cache_dir`. The first is the
VkPipelineCache blob (`pipelines-<driver header>`, which includes pipelineCacheUUID). The second holds the
AIR→SPIR-V lowerings (`g<N>/translations/<key>`), keyed by the translator's semantics and artifact versions. mtlvk
used to put them in `$XDG_CACHE_HOME`, outside the device, and it exited without quiescing, so SIGTERM and idle exit
dropped the blob. Now:

- **Location:** `build.sh boot` passes `MTLVK_CACHE_ROOT=<dev>/data/var/isim/mtlvk` (`ISIM_MTLVK_CACHE`). Goldens
  copy `data/`, so a seeded device inherits the cache. Inside that root, mtlvk uses
  `<driverUUID>-<driverVersion>-<mtlvk build id>`, so a Mesa update or a new mtlvk build starts with an empty
  directory and never reads stale data. It prunes everything except the newest `MTLVK_CACHE_KEEP` (2) directories of
  its own. Mesa's shader cache goes into `mesa/` next to it (`MESA_SHADER_CACHE_DIR`). `ISIM_MTLVK_CACHE=0` turns
  the mtlvk cache off. `MTLVK_PIPELINE_CACHE=<dir>` still overrides the location.
- **Write-back:** SIGTERM, SIGINT, idle exit and the self-tests all quiesce the device (`MTLVK_QUIESCE`, 3 s by
  default) before `_exit`, which writes the blob. `build.sh shutdown` waits up to 5 s for that.
- **Timeline:** mtlvk logs `mtlvk startup: <mark> +<s> s` (to `$ISIM_WORK/runs/mtlvk.log`; `MTLVK_TIMES=0` turns
  it off). The marks are main (with wall clock and exec→main), instance, devices, device, listening, and the first
  conn, hello, lib, cps, rps, surface, commit and done. Counter lines follow at +1…300 s whenever the counters
  change: pipelines made and ms in the driver, functions lowered and ms in the translator, and lowerings and render
  records read from the cache.
- **Early listen:** `start_mtlvk` blocks the boot until the socket exists, and mtlvk used to bind it only after
  creating the Vulkan instance and device. `ISIM_MTLVK_EARLY=1` (`MTLVK_EARLY_LISTEN`) binds first, and metalhostd
  waits in the backlog. It is opt-in until an A/B run on a MacBook Neo confirms it.
- **A/B:** `tools/native/mtlvk-ab.sh [--runs N] [--early] [--bin MTLVK]` runs warm boots of a Metal device
  (`run.sh --no-device`) in five variants:
  - cold (both caches emptied);
  - warm ×N;
  - coldv (only mtlvk's cache emptied, Mesa's kept);
  - early ×N.

  It tabulates `$ISIM_WORK/runs/mtlvk-ab-*/table.txt`, measured from the boot's t0: listening, first conn, first
  render pipeline, first commit and completion, the first frame in simfb.ring, and home. It also records mtlvk's own
  split and pipeline counters.

**When mtlvk ends under a running phone** (a GPU reset, after which it exits with status 3, or a crash), it is started
again on the same socket with the settings of the boot. `build.sh boot` runs it under `tools/native/mtlvk-watch.sh`, which
does for these phones what the launcher's watch does for x86sim's (docs/METAL.md "Robustness"):

- The next mtlvk starts after 0.5 s. If that one ends too, the pauses are 1, 1, 1, 2, 4, 8, 16 and 30 s, and after ten
  ends in a row it is given up. An mtlvk that ran for a minute starts the row again.
- Work in flight is lost. metalhostd ends with its connection, and launchd starts the next one, which looks for the socket
  for 5 s. If mtlvk is back by then, each process that starts again from there on has Metal. A process that starts without
  mtlvk has no Metal, also after mtlvk is back, and the screen can stand still.
- The watch brings back mtlvk, not the picture. For that, backboardd and the apps have to notice that their metalhostd is
  gone, and start again (docs/METAL.md "Robustness"): then the home screen starts anew and open apps are gone. Where they
  don't, the screen stays as it was, or an app that needs Metal doesn't open. `isim stop --kill` and `isim boot` help then.
- Each end and each start is in `$ISIM_WORK/runs/mtlvk.log` and in the phone's `data/var/log/mtlvk-watch.log`, and
  `isim status` shows the last one. When it was given up, `isim stop --kill` and `isim boot` start anew.
- A stop ends the watch first, and a suspended phone's watch is frozen with it. If the watch itself is killed, the phone
  goes on, only without it.

On an x86_64 PC, with lavapipe on the CPU, `selftest-compute` takes 0.125 s cold and lowers 6 functions.
Warm, it takes 0.040 s and reads all 6 from the cache. The device is ready 0.12 s after main (instance +0.02,
devices +0.05). With early listen, the socket is up at +0.008 s.

### The device window (isim-view)

x86Sim shows a device in a browser: `x86sim serve` encodes the screen as H.264/JPEG over a WebSocket, and a Chromium
`--app` window plays it. Native has its own window instead: `tools/native/view` (`isim-view`), a small Wayland
client. The viewer uses the desktop sans-serif face selected by Fontconfig (`fc-match`), with common
DejaVu and Noto font paths as fallbacks. The Rust renderer draws the frame and antialiased title at the
output scale when the layout changes. The aarch64 cross-build needs no desktop development libraries.

```sh
tools/native/build.sh viewer                      # or build.sh --cross aarch64 viewer
tools/native/isim view                            # floating device, 85% of point size, 20 px padding
tools/native/isim view --size points --pad 12
tools/native/isim view --no-bezel --fullscreen
```

- **Display.** On compatible Wayland hosts, isim-view passes simfb's IOSurface memory to the compositor
  via `/dev/udmabuf` and the Linux dma-buf protocol. Without access to `/dev/udmabuf`, or with
  `--no-dmabuf`, the compositor gets the same surfaces as `wl_shm` memory and copies each frame it shows; the log says so
  once. When import fails or `--shm` is requested, the viewer
  maps the frame ring as a `wl_shm` pool, waits on its futex and compares slots to limit damage. Both paths
  use compositor frame callbacks and present the newest available frame. A new boot's ring and socket are detected automatically.
- **Refresh rate.** A boot in a desktop session (`WAYLAND_DISPLAY` or `DISPLAY` set) runs the guest at the
  panel's refresh rate. `tools/native/panelhz.py` reads the compositor's current mode and clamps it to the
  iPhone's 60–120 Hz, so a ProMotion MacBook Pro panel gets the 120 Hz guest: CADisplayLink,
  `maximumFramesPerSecond` and 8 ms touch moves. A headless boot, or one whose rate is unknown, keeps the device's
  rate; a new device starts at 60 Hz. The rate only changes at a boot. After the window moves to a screen with
  another rate, or the panel's own rate changes, the device needs a restart to follow it; until then the guest keeps
  the rate it booted with, and `isim view` warns when it starts on a panel whose rate differs. `ISIM_HZ=120` (or
  60) with the device stopped sets a fixed rate, and `ISIM_HZ=` (empty) keeps the current one. Changing the rate
  preserves installed apps. iOS drag, pinch and scroll updates follow rates up to 120 Hz. The compositor and
  monitor limit visible frames. Adaptive
  ProMotion inside the guest is unsupported. On the M3 Pro internal ProMotion display, a synthetic
  1206×2622 feed at 120 Hz presented 1,195 frames in 10 seconds under KWin via shared memory.
- **Scaling.** `--size` takes a factor of the phone's point size, `points` (1.0) or `pixels` (one screen
  pixel per output pixel). The screen keeps its aspect ratio and zoom across rotation and bezel toggles.
- **Window.** Drag the titlebar or bezel to move, and the padding to resize. The close button exits the viewer
  and leaves the device running. Home, rotate and the side buttons send device input. Use `--ssd` to request
  desktop decorations, `--no-bezel` to hide the frame, or `--pad PX` to change the outer space.
- **Timing.** `--stats` reports session counts and latency percentiles for the latest 8192 samples per metric.
  With Wayland presentation feedback, input → presented measures the time from the last marked input to
  presentation of a newer frame. The viewer excludes frames submitted before input when simfb reports
  their age. An unrelated animation can still supply the next frame. Presented fps counts compositor
  feedback over the whole session, including idle time, even when the output reports no fixed refresh.
  To compare gesture recognition with rendering delay, start at Home and run
  `python3 host/simfb/drag_latency.py "$ISIM_DEVICE"`. This sends real drags, checks the HID socket
  and times the next submission and publication. It samples eight horizontal rows for the first observed
  change. To include presentation, launch the viewer with `--shm --trace-present 2>view.log` and add
  `--present-log view.log` to the probe. Only matching ring sequences on a monotonic compositor clock
  yield a time. A dropped frame leaves the field empty. Use a fresh log for each run.
  These times start at socket injection. The changed rows can include unrelated animation.
  Use `--first-delay-ms 2` to exercise a move soon after touch-down or `--no-pixels` to leave
  DMA-BUF scanout alone. Requesting ring pixels can add a copy.
- **Rotation.** On `rotate left|right`, simhid writes `<data>/orientation`. The screen subsurface then turns via
  `set_buffer_transform`, so the compositor rotates it without a copy. Input is unrotated the way the launcher does
  it.
- **Input** goes over `<dev>/data/simhid.sock` (docs/protocols/SIMHID.md):
  - The left button is a finger. Edge swipes start within 4% of an edge. Alt+drag pinches about the centre.
  - The wheel and touchpad scroll (`wheel notch|px|end`). A touchscreen's touches pass straight through.
  - The keyboard sends raw evdev codes as HID usages, so the phone applies its own layout and key repeat.
  - Ctrl+Shift chords:
    - H home, L lock, Up/Down volume (held while the keys are held);
    - Left/Right rotate, K software keyboard, Z shake;
    - V pastes the host clipboard (typed as US keys);
    - B bezel, F fullscreen, 0 pixel size, 1 point size, W quit.

    A chord releases the Ctrl and Shift it already sent to the phone.

Measured on an x86_64 PC with this setup:
- headless sway 1.12 (pixman renderer, output 1280x1600 at scale 2);
- the stand-in sim `tools/native/view/fakesim.py` (a v2 ring of 1206x2622 BGRA plus a simhid socket);
- `isim-view-probe`, which clicks through the compositor's virtual pointer and watches the output through
  screencopy.

| Measurement | isim-view |
|---|---|
| Static screen, 60 s | 0 CPU ticks (< 0.02%); about 2 wakeups/s (the want_ns stamp, the skipped 1 Hz republish) |
| 60 fps animation, 22 s | 0.27% CPU, 1263 frames, publish → commit median 8.3 ms (waits for the frame callback) |
| Memory | 3.1 MB RSS, 1.0 MB PSS (only the compositor reads the ring's pixels) |
| Tap → frame committed (simhid line out → fakesim paints 12.6 MB → futex → commit) | median 3.5 ms, p95 6.2 ms |
| Click → changed pixel on the output (12 taps) | median 17.4 ms, max 17.7 ms: one 60 Hz compositor frame |
| Live on a MacBook Neo (A18 Pro, kwin_wayland) | 0 idle ticks (3 s), 0.18% CPU over 11 s / 158 frames, 3.6 MB max RSS, publish → commit median 0.1 ms (p95 0.4 ms) |

To reproduce with the test kit:
1. `python3 tools/native/view/fakesim.py DEV [--animate 60]` starts the stand-in sim.
2. `isim-view DEV --stats` opens the window. On exit it prints a summary: CPU, RSS, publish→commit, commit→presented
   and input→frame.
3. `isim-view-probe --taps 12` measures click → pixel. `isim-view-probe keys 29+42+35 ...` types evdev chords
   through a virtual keyboard.

Limits:
- Ctrl+Shift+V types the host clipboard as US keys, so characters outside US ASCII are left out. `isim pbcopy
  --host` / `isim pbpaste --host` move text through the phone's pasteboard instead (openurl's `pasteboard`
  request, UIPasteboard), in either direction and in full Unicode.
- There is no device artwork beyond the drawn bezel.

## Measurements

M3 Pro, mkdev `sb` job set (34 jobs), software CoreAnimation:

| Run | Boot → first frame | Boot → home (backboardd "Dismissing boot logo") | Procs | PSS | Idle CPU |
|---|---|---|---|---|---|
| x86_64 reference (a desktop PC, JIT, 127 jobs, warm) | – | 52 s | 79 | 1.7 GB | 12% |
| native, cold, before the geteuid fix | 2.5 s | 157 s | 48 | 1496 MB | 5.3% of one core |
| native, warm, with the geteuid fix | 2.0 s | **6.7 s** | 49 | 1495 MB | 3.1% of one core |

- Shared cache: 820 MB PSS, of which 64 MB is private dirty. These are clean file pages shared by every process.
- Anonymous memory: 288 MB. mldr 41 MB (0.8 MB per process), darling memfds 56 MB, simfb ring 36 MB.
- Largest processes: SpringBoard 406 MB, Spotlight 223 MB, backboardd 177 MB.

Single processes (warm container, bash `time`):

| Binary | Before the TSD-site records | After |
|---|---|---|
| C hello | 0.51 s | 0.030 s |
| SwiftHello (Foundation) | 0.63 s | 0.10–0.14 s |
| Darling `/bin/echo` (reference) | 0.010 s | |

A C process uses RSS 21.5 MB, PSS 15.3 MB and 3.0 MB private dirty. Before the records, each process kept the
whole 2.1 GB cache resident.

With the `sbp` set and Metal through mtlvk, a device's first boot takes 42–45 s to reach home, and icons fill in
10–15 s after that. A warm boot of the same device reaches home in 10.0 s with everything drawn by home+1 s.
docs/native/GOLDEN.md describes seeding new devices from a golden device so that a first boot behaves like a warm
one. The `lean` and `dev` sets include the Spotlight index and query services on demand. At boot,
Darling's prefix links CoreSpotlight to the selected runtime so search suggestions can load localized strings.
Setting `ISIM_PARK=Spotlight.app` prevents its initializers from running
and leaves Search unresponsive. The static poster option parks only the wallpaper extension once a snapshot exists.
MTLCompilerService (Metal's compiler: `newLibraryWithSource`, function specialization, one service instance per
Metal client) exits after 30 s idle: this simulator build compiles out Apple's own idle timer, so every poster
extension or app that once compiled a shader kept one alive. libsimshim counts the requests in its connection
handlers and calls `_exit` between them; the next compile relaunches it through Metal's retry path. `ISIM_MTLC_IDLE`
(mkdev, `SIMULATOR_ISIM_MTLC_IDLE` in sim.env) sets the seconds, `0` turns it off; under the JIT it is off unless set.
The default job set is `lean` (no PosterBoard once the device has its wallpaper snapshot, lazy LaunchEvents);
docs/native/LEAN.md lists it, the other memory/CPU knobs and the tools in tools/native/lean/.

## Building and running

On the aarch64 Mac, as a normal user, with git, curl, clang, lld, LLVM, cmake, ninja, cargo, python3, util-linux (`unshare`,
`nsenter`) and, optionally, ccache.

Darling's build needs more packages. If some are missing, its configure step names only the first of them, so install them
all before. On Arch Linux:

```sh
sudo pacman -S --needed bison flex pkgconf xz libcap libbsd dbus fuse2 openssl libxml2 ffmpeg libpulse cairo freetype2 \
    fontconfig libjpeg-turbo libpng libtiff giflib libx11 libxext libxrandr libxi libxcursor libxkbfile libxkbcommon \
    wayland libglvnd glu
```

It has to be FUSE **2** (`libfuse.so`), not FUSE 3, and OpenSSL 3 or newer. For other distributions, Darling's
[build instructions](https://docs.darlinghq.org/build-instructions.html) have the package names and say what to leave out on arm64.

If there's no iOS runtime on the Mac yet, the `runtime` step downloads 9 GB from Apple.
For that it needs [`ipsw`](https://github.com/blacktop/ipsw) and 7-Zip under the name `7z`. Install both first, because the
step looks for them only after the download. 7-Zip's own download for Linux has only `7zz`: make a link to it named `7z`.
The step also needs 45 GB of free disk space, of which about 30 GB stay in use. Sources, builds and, for the native build,
Mesa and Apple's compiler take about 20 GB more. What isim installs or makes goes under `$ISIM_WORK` (default `~/isim-native`).

Clone with git. GitHub's source archives leave out the submodules, so they can't be built. Don't use
`--recurse-submodules`: the `fetch` step gets Darling and metal2vulkan, without the nested parts that the build never uses.

```sh
git clone --branch isim-native-16-pre1 https://github.com/aurora-silicon/isim.git && cd isim
ISIM_METAL=all tools/native/build.sh       # fetch darling install holder mtlvk launcher runtime device
tools/native/build.sh boot home            # boot in the background, wait for Home
sleep 20                                   # until all icons are drawn
tools/native/build.sh screenshot           # PNG in $ISIM_WORK/shots/
tools/native/build.sh measure shutdown
```

`ISIM_METAL=all` counts when the phone is made, in the step `device`. Without it, the phone draws on the CPU and apps get no
Metal. To add it later, stop the phone and make it again: `tools/native/build.sh shutdown`, then
`ISIM_METAL=all tools/native/build.sh device boot home`. A screenshot taken right after `home` can still show the Apple logo.

| Step | What it does |
|---|---|
| `fetch` | `external/darling` (aurora-silicon/isim-darling, branch `isim-native`) and its submodules at the pinned commits, through build/submodules.sh |
| `darling` | configure once with the native flags (build/darling-options.sh, `-DCMAKE_INSTALL_PREFIX=/opt/isim/darling -DENABLE_METAL=OFF -fno-objc-constant-literals`, RelWithDebInfo, clang), then `nice ninja` |
| `install` | `DESTDIR=$ISIM_WORK/dinst ninja install` plus `private/var/{tmp,log}` |
| `holder` | writes `$ISIM_WORK/bin/darling` (darling-holder.sh with this work dir) and starts the holder |
| `shims` | only after changing host/: rebuilds `host/<name>/arm64` and `host/simhost/simhost-arm64` on Linux (needs sdks/). The committed binaries are built by these scripts |
| `mtlvk`, `launcher` | `cargo build --release` of linux/mtlvk and tools/launcher. On aarch64 the launcher defaults to native mode: no AOT, translator or JIT placement |
| `runtime` | `$ISIM_RT` if set, else `runtimes/ios-*-$ISIM_RUNTIME_BUILD-arm64`, else `cli/x86sim runtime fetch 24C64` (Apple's CDN, no Apple ID). The result is linked as `$ISIM_WORK/rt` |
| `device` | `mkdev.py --runtime $ISIM_WORK/rt $ISIM_DEVICE ${ISIM_JOBSET:-lean}` (`ISIM_METAL=all` for Metal) |
| `boot` | `darling shutdown`, rotates the device's logs, then runs `setsid timeout 1800 darling shell <dev>/boot.sh` (logs in `$ISIM_WORK/runs/`). Starts mtlvk if the device uses Metal, and waits for `simfb.ring` |
| `home` | waits for backboardd's "Dismissing boot logo" and prints the time since boot |
| `screenshot`, `measure`, `shutdown` | simfb2png.py on the ring; measure.py inside the holder's namespaces (PSS/RSS/CPU of mldr and darlingserver); stop the container and mtlvk |

To boot and measure an already built setup, use `tools/native/run.sh [--shims] [--mtlvk] [--no-device] [--keep]
[SECONDS...]`. It runs `shutdown`, optional rebuilds, `device` (left out with `--no-device` for a warm boot), `boot`
and `home`, takes screenshots at home+SECONDS (default 0 3 10), then runs `measure` and `shutdown`. The log and
screenshots go to `$ISIM_WORK/runs/<timestamp>/`.

mkdev job sets: `tiny`, `min` (base daemons), `slim`, `sb` (min + backboardd, SpringBoard and what they need), `sbp` (sb +
PosterBoard), `dev` (sbp + installcoordinationd + isim's openurl host job for app install and launch) and `lean`, the
default (dev without PosterBoard: SpringBoard shows a saved picture of the wallpaper). A comma-separated list of labels also
works.

### The isim command

`tools/native/isim` is a thin shell front-end over build.sh, run.sh, devloop.sh and isim-view. It has no daemon and
no state of its own. It works on one device: `~/isim-native/devices/iphone`, or `-d NAME|PATH` / `$ISIM_DEVICE`. An
x86sim device (`<data>/var/device-a64-<name>`) works too, through its x86sim CLI, but not with `isim prewarm`, and not on a Mac
yet, because the launcher can't start it there ("The launcher on this host" above).

| Command | What it does |
|---|---|
| `isim boot [DEVICE] [--jobset SET]` | `build.sh boot home` (`device boot home` for a new device, seeded from its job set's golden). It returns at once if the device is up, waits if it is booting and resumes it if it is suspended. No time limit (`ISIM_BOOT_TIMEOUT=0`), and in the systemd user slice when the manager runs (`ISIM_SCOPE=1`) |
| `isim view [ARGS]` | isim-view on the device. A parked device thaws when the window opens and parks again when its last window closes (`ISIM_PARK_ON_CLOSE=0`: it stays up) |
| `isim shot [OUT.png]` | simfb2png.py on the ring, to `$ISIM_WORK/shots/` by default; prints the path. A parked device thaws for it and parks again |
| `isim install APP` | an app dir (built with `devloop.sh build`) or a built .app, through openurl's `install` (installcoordinationd → installd) |
| `isim launch APP\|BUNDLEID [--keep]` | openurl's `launch`, terminating a running copy (`--keep`: brings a running or prewarmed one to the front) |
| `isim dev [watch\|build\|check] [APP] [OPTIONS]` | devloop.sh with the device; `watch` reruns the loop on every save |
| `isim pbpaste [--host]`, `isim pbcopy [--host\|TEXT]` | the phone's pasteboard, to stdout or the host clipboard, and from TEXT, stdin or the host clipboard (wl-clipboard, xclip or xsel) |
| `isim suspend [--reclaim[=SIZE]]`, `isim resume` | build.sh suspend / resume |
| `isim stop [--kill]` | parks the device: frozen at Home with its memory reclaimed (build.sh suspend, `ISIM_RECLAIM=all`), so the next `isim boot` thaws it in milliseconds (docs/native/RESUME.md "Park and prewarm"). `--kill`, `ISIM_PARK_ON_STOP=0` or a boot outside a systemd slice: build.sh shutdown |
| `isim prewarm [--apps BUNDLEID,...] [--at-login\|--no-login]` | boots the device, launches the apps (default: the last four `isim launch` started) in the background (suspended), and parks it once it is quiet (under 10 % of a core over 3 s); `--at-login` installs a systemd user unit that does it at every login (and starts it now when nothing runs), so the first `isim boot` after a host boot is a thaw too; the first `isim boot` from a terminal installs it by itself (`ISIM_AT_LOGIN=0`: not). A device asked for meanwhile stays up |
| `isim status [--cpu]` | up, booting, suspended or down; the container's processes (everything in darlingserver's mount namespace), PSS and CPU (`--cpu`: a 1 s sample), mtlvk and, once it has ended under this phone, what came of it, the last frame, boot times |
| `isim doctor [--du]` | the Darling install, holder, user namespaces, runtime, goldens, device, guest shims, Vulkan ICDs and devices (the Mac's own GPU, not a software driver), whether the native build supports this GPU and its firmware, render nodes, mtlvk, the native compiler's server and libraries, isim-view, Wayland, free disk, systemd user manager and app toolchain. `--lab` adds a rule of our test lab: every sound output at 0 % and muted; `--lab --fix` mutes them all, and nothing in isim unmutes them. Without `--lab` the doctor neither looks at your sound nor changes it |

The no-op paths are plain bash, with no python and no systemctl. `tools/native/test-isim.sh` runs every command
against a stand-in Darling (fakesim.py as the device, with its openurl queue) through the real build.sh, holder and
openurl paths, on any Linux host. On a busy x86_64 PC it measured these medians over 20 runs:

| Command | Time |
|---|---|
| `isim help` | 1.2 ms |
| `isim status`, nothing running | 1.4 ms |
| `isim boot`, already up | 2.0 ms |
| `isim status`, up | 7.9 ms |
| `isim shot` | 14 ms |
| `isim install` of a built .app | 73 ms |
| `isim launch` | 68 ms |
| `isim pbcopy` / `isim pbpaste` | 37 / 57 ms |
| `isim suspend` / `isim resume` | 25 / 23 ms |
| `isim stop` (park) / `isim boot` (thaw) | 45-87 / 27-38 ms |

Against an x86sim device on an x86_64 PC (84 processes, 1.7 GB PSS), `isim status` took 87 ms and `isim pbpaste` took
0.44 s, which is the real openurl round trip.

### App dev loop

`tools/native/toolchain.sh` sets up the iOS app toolchain on any Linux host (aarch64 or x86_64; idempotent): Swift
6.4.3 (GPG-verified), xtool 2.0.0-beta.2, the iOS 27.3 SDK from Xcode_27.3.xip (`xtool sdk install`) and a SwiftPM
Darwin artifact bundle, in `$ISIM_TC` (default `$ISIM_WORK/toolchain`; source `$ISIM_TC/env.sh`). `toolchain.sh
verify` builds `tools/native/apps/hello` (org.aurorasilicon.isim.hello: a "Tap me" button at the screen center and a
"Count: N" label above it).

`tools/native/devloop.sh [APP] [--no-build] [--no-boot] [--no-tap] [--tap X,Y] [--settle S] [--uninstall]` runs the
loop on the host that runs the device: `xtool dev build --triple arm64-apple-ios-simulator`, then (booting a `dev`
job-set device with run.sh --keep when its openurl job does not answer) install through installcoordinationd
(openurl queue `install`), launch through FrontBoard (openurl `launch`), screenshot from simfb.ring, tap over
simhid.sock and screenshot again. Each step is timed and appended to `$ISIM_WORK/devloop/times.tsv`. A host
without a toolchain builds on another one with `ISIM_BUILD_HOST=<ssh host>`: the app source is rsynced there, built
with `~/isim-native/toolchain` and the .app is rsynced back. `devloop.sh build` only builds, and `devloop.sh check`
pings the openurl job.

Hello build times (xtool dev build, Swift 6.4.3, iOS 27.3 SDK):

| host | clean | no-op | incremental (one-line edit) |
| --- | --- | --- | --- |
| M3 Pro (native) | 6.1 s (8.6 s first) | 1.2 s | 2.9-3.2 s |
| x86_64 PC (24 threads, load average 45-75 from other builds) | 13.1 s | 1.5-2.8 s | 5.3-5.9 s |
| that PC as `ISIM_BUILD_HOST` of another host on the LAN (rsync both ways) | 10.2 s | 3.6 s | |

### Cross-building Darling (x86_64 -> aarch64)

Darling's Linux side (mldr, darlingserver, hosttools and the ELF libraries that wrap_elf() wraps) is the only part
that depends on the host. The Mach-O part is the same clang output on any build machine. So an x86_64 PC
can build the whole install for a Mac, which helps Macs without clang or cmake:

```sh
tools/native/build.sh --cross aarch64 darling install           # dinst/ for /opt/isim/darling
tools/native/build.sh --cross aarch64 --components isim darling install   # just the simulator host's set: dinst-isim/
```

- `tools/native/mksysroot.sh $ISIM_WORK/sysroot-aarch64` (run by the first `--cross` build) sets up an Arch Linux ARM
  sysroot. It runs pacman under fakeroot with a private config, database and cache, and skips scriptlets and hooks,
  so no root is needed. The sysroot holds glibc, gcc (crt files, libstdc++) and the libraries Darling builds
  against or wraps: openssl, libxml2, fmt, dbus, wayland, libxkbcommon, libglvnd/mesa, glu, X11, cairo, fontconfig,
  freetype2, fuse2, giflib, libjpeg, libpng, libtiff, libxkbfile, libpulse and ffmpeg. It takes about 1.4 GB and
  half a minute. The mirror is HTTP only. Set `ISIM_ALARM_KEYRING` to an archlinuxarm keyring directory to have
  pacman check signatures.
- `build.sh` writes clang wrappers and a CMake toolchain file into `build-aarch64/xtools`:
  - Every Darwin-target compile (`-target *-apple-*`, `-arch`) runs clang unchanged, so the Mach-O output matches a
    native build's.
  - Linux compiles get `--target=aarch64-unknown-linux-gnu --sysroot=<sysroot>`, and links also get `-fuse-ld=lld`.
- Darling's `DARLING_CROSS_BUILD` builds the build-time tools for the build machine (`host-tools-build/`), and
  generators use `DARLING_BUILD_CC`. Nothing built for the target runs during the build.
  - If qemu-user binfmt is registered on the build machine, a target program that the build did run would still fail there,
    because there is no aarch64 loader at `/lib`.
- Arch has moved to OpenSSL 4. darlingserver is the only ELF that links libcrypto, and it is linked against the
  sysroot's `openssl-3` compat package. The result needs only `libcrypto.so.3`, which Fedora and Arch both
  have. `ISIM_CROSS_OPENSSL=4` links libcrypto.so.4 instead (Arch only).
- Before configuring, `build.sh` replaces any Git LFS pointer under `src/external/*` with the real file and checks
  its sha256. These are the ICU data and the prebuilt Swift dylibs (about 40 files). GitHub's LFS returns 404 for
  them, so they come from the `.lfsconfig` server (git-lfs.darlinghq.org), or from another checkout given as
  `ISIM_LFS_FROM`. Each replaced file is marked `assume-unchanged`.
- The reference build on an x86_64 PC: full set 380 MB / 11296 entries in `dinst/`. A no-change rebuild plus
  install takes about 95 s.
- To use the result, copy `dinst/` (or `dinst-isim/`) to the Mac as `$ISIM_WORK/dinst`, for example with
  `rsync -aH --delete`. Then run `build.sh holder` and the remaining steps there.
  - `bin/mldr` and `bin/darlingserver` keep the file capabilities that `ninja install` gives them on a native build
    only when the copy preserves xattrs. The rootless holder does not need them.

On aarch64, `make` and build/release/build.sh also leave the JIT out: no external/dynarmic, no arm64jit or
arm64host steps, no `TARGET_i386=OFF`, and an arm64 simhost. The device's audio settings use volume 0, and no
host audio socket is set.

## Debugging

- `direct.sh` in the device dir is boot.sh without simhost, for gdb. Attach gdb from the holder namespace with
  `nsenter --preserve-credentials -t $(bin/darling --pid) -U -m gdb -p <pid>`.
- Per-job logs are in `<dev>/data/var/log/<label>.log`. launchd_sim's own logs are in the same directory.
  `LOGIPC=1` at device creation logs bootstrap IPC.
- `X86SIM_A64_STATS=1` (via `ISIM_SIMENV_X86SIM_A64_STATS=1` when making the device) prints what libsimshim patched.
- tools/native/debug/: stk.sh (all threads' frame chains of a running process), cachesym.py (shared cache address →
  image and symbol), psamp.c (user-space IP sampler) and tsdscan.c (TSD reads in a cache file). The bring-up
  log, with each problem and its fix in order, is in docs/native/NATIVE-NOTES.md.

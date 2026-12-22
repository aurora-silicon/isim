# isim native: iOS simulator runtime on Darling, arm64 Linux (m3)

> Bring-up log from m3. Paths are m3's `/var/tmp/isim` layout. In this repo: `work/mkdev/mkdev.py` is
> tools/native/mkdev.py, `work/tools/*` are tools/native/debug/ and tools/native/run.sh, and docs/NATIVE.md is the summary.

Path: Darling host dyld (`useSimulatorDyld`) → runtime `usr/lib/dyld_sim` → `dyld_sim_shared_cache_arm64{,.01}` at 0x1C0000000.
There is no JIT. The sim cache links the host's (Darling's) libsystem_{kernel,platform,pthread} through `libsystem_sim_*_host`.

## Run recipe
```
cd /var/tmp/isim
bin/darling shell /Volumes/SystemRoot/var/tmp/isim/work/simenv.sh /Volumes/SystemRoot/<path to sim binary>
```
`work/simenv.sh` sets DYLD_ROOT_PATH, DYLD_SHARED_CACHE_DIR and the CoreSimulator env: SIMULATOR_ROOT, IPHONE_SIMULATOR_ROOT, SIMULATOR_SHARED_RESOURCES_DIRECTORY, SIMULATOR_RUNTIME_VERSION/BUILD_VERSION, SIMULATOR_UDID/DEVICE_NAME/MODEL_IDENTIFIER, HOME, CFFIXED_USER_HOME and TMPDIR. The device dir is `work/simdev`.

Rebuild: `cd build-base && nice -n 19 ninja -j12 && DESTDIR=/var/tmp/isim/dinst nice -n 19 ninja install`, then `bin/darling shutdown`.

## Problems and fixes (in order)
1. **"Library not loaded: /usr/lib/libSystem.B.dylib … incompatible platform"**
   - dyld_sim silently skipped the shared cache. Its F_ADDFILESIGS_RETURN / FOR_DYLD_SIM fcntl must report coverage up to the cache's code signature, and darlingserver cannot parse the cache's signature, so it returned an error.
   - Fix: xnu `47b8e6fa`. When the policy is not enforcing, cover the file up to its signature blob offset.
2. **SIGSEGV in dyld_sim after it reads the thread register TPIDRRO_EL0**
   - That register reads 0 on Linux.
   - Fix: dyld `8e040a2`. dyld's sSysCalls mmap slot is wrapped by `simMmap`, and dyld_sim's own segments are rewritten. Reads of Darwin's thread-specific data go to a slot of the native thread, lone reads become a UDF trap, and CPU-number reads become rseq loads.
3. **Swift/Foundation rc=133**
   - Cause: `brk` in libsystem_featureflags, "BUG IN CLIENT OF LIBFEATUREFLAGS: No SIMULATOR_ROOT".
   - Fix: env only (simenv.sh). No code change.
4. **0.5 s startup per sim process**
   - Measured with a perf_event_open sampler (`work/tools/psamp`, attach mode via `runprof.sh`): 95% of samples were in `simScanSites`, scanning the 1.5 GB cache text in every process.
   - Fix: dyld `d76f5ff`. Sites are recorded in `/private/var/db/dyld/isim-tsd/<cacheUUID>-<fileoff>-<size>` and checked rather than rescanned. Only the pages holding a site are made writable.
   - Pitfall: the first version keyed records by UUID and offset only. dyld_sim also maps 0x4000-byte probes at offset 0, which overwrote the record every run, so the key now includes the size.
5. **dyld_sim TSD reads still trapping**
   - dyld_sim masks with `and x8, x8, #0xfffffffffff8` (imms=44), not `#~7`.
   - Fix: dyld `2ff1ed2`, which accepts N=1/immr=61/imms 44..60.

## Measurements (m3, warm container, bash `time`)
| binary | before | after |
|---|---|---|
| C hello | 0.51 s | 0.030 s |
| SwiftHello (Foundation) | 0.63 s | 0.10–0.14 s |
| host Darling /bin/echo (reference) | 0.010 s | |

C sleeper process memory: RSS 21.5 MB, PSS 15.3 MB, Private_Dirty 3.0 MB.
Before the fix, the whole 2.1 GB cache was resident in each process (as Private_Clean file pages).

## Debug tools (work/)
- `dbg.sh` + `dbg.gdb`: gdb attached from the holder userns, following exec.
- `tools/psamp` + `tools/runprof.sh`: user-space IP sampler. It attaches to the Darwin bash before it execs the target.
- `tools/peek.py`: reads patched instructions through /proc/pid/mem.
- `tools/tsdscan`: scans a cache file for TSD/CPU reads.

## Milestone 3: launchd_sim -> SpringBoard home (reached 2026-12-15)
- Device generator: `work/mkdev/mkdev.py <devdir> [tiny|min|job,...]` (port of x86sim mksimdevice.rs `make()`/`prepare_data`/`runtime_job`).
  Writes LaunchDaemons (edited runtime plists, per-job logs in data/var/log), angels dir inside the runtime's real
  LaunchAngels (`.isim-<hash>-<dev>`), capabilities.plist (x86sim devicetype-iphone18,1.json), launchd_bootstrap.plist,
  sim.env, boot.sh (`simhost /usr/bin/env <sim env> launchd_sim <plist>`) and direct.sh (same without simhost, for gdb).
- simhost: `work/simhost/simhost` (x86sim host/simhost/simhost.c built for arm64 macOS).
6. **launchd_sim SIGTRAP at start (upstream Darling)**
   - libdispatch: "BUG IN LIBDISPATCH: QoS Maintenance support required". Upstream `sys_bsdthread_register` reports 0
     workqueue features; Darling's own libdispatch is built with that check removed, Apple's sim libdispatch is not.
   - x86sim's xnu fork already handles this (features + XNU-style async kevent workq for "foreign libSystem"
     processes, `darling_foreign_libsystem()`), plus ~180 other runtime fixes. Decision (approved by lead): move to the
     forks' `isim` branches: tree `/var/tmp/isim/darling-isim` (reflink copy of darling-base + fetched isim refs),
     build `build-isim`, DESTDIR `dinst-isim`, prefix `dprefix-isim`, wrapper `bin/darling-isim`
     (bin/darling now honours ISIM_RUN for a separate namespace holder).
   - Native patches re-applied there on `isim-native`: dyld 5a19fd7/67b222b/7d37250 (= 8e040a2/d76f5ff/2ff1ed2).
     xnu 47b8e6fa dropped: the fork answers F_ADDFILESIGS* itself (covers up to the blob).
   - x86sim's mldr arm64host re-exec is `#ifdef __x86_64__`, so it is compiled out on aarch64.

### Reaching SpringBoard home (dev2, software CoreAnimation, no Metal)
7. **darlingserver abort after "simhost: sent service port"**. Log: `duct-tape panic: bank.c:1093 Assertion failed:
   new_bank_account->ba_thread_group != NULL`. Darling has no thread groups. Fix: darlingserver ad949be wraps the two
   asserts in `#ifndef __DARLING__`.
8. **backboardd: no frames**. Log: "[Render] failed to query region 0xffff3c08c000 ... Failed to decode shmem".
   `dtape_region_lookup` cut user addresses off at the x86 limit 0x800000000000. arm64 Linux user VAs reach 2^48.
   Fix: darlingserver 0503cda (`DTAPE_USER_VA_END` on `__aarch64__`, also used for `map->max_offset`).
9. **SpringBoard SIGTRAP every ~23 s**. Path: AppPredictionClient -> ProactiveSupport -> InternationalTextSearch
   ICU tokenizer -> sqlite `fts3TokenizerFunc`. sqlite checks every tokenizer pointer with `mincore(ptr, 8)` and runs
   a trap on failure. The fork aligned mincore to 4K, which gives EINVAL on 16K pages. Fix: xnu 17610576 aligns to
   `vm_page_size` and retries at 16K/64K.
10. **Boot overlay held ~2.5 min**. backboardd's "Accessibility ready in 52 s". The main thread sat in BackBoard.axbundle
    +initialize -> `_AXSInvertColorsSetEnabled` -> `__copyValuePreferenceApp` -> `[AXBackBoardServer
    accessibilityPreferenceAsMobile:domain:]` -> `AXIPCSendData` (timeout). It sent to its own AX server, which was
    blocked on that same thread. The trigger is libAccessibility's `geteuid() == 0` check, and Darling returns euid 0
    for every process. Fix: x86sim be2fc96f (simshim, pc `isim-work/wt-native/isim`, branch isim-native): a dyld
    interpose of geteuid that returns 501 only for callers inside libAccessibility's __TEXT (range found on first call
    via dladdr) and for fileproviderd. This replaces the JIT's `h_geteuid` hook. After it: Accessibility 0.15 s,
    backboardd startup 1.15 s, home 6.7 s.

### Per-boot numbers (m3, dev2 = mkdev "min" job set, software CA, warm container and page cache)
| run | boot -> first frame | boot -> home (backboardd "Dismissing boot logo") | procs | PSS total | private dirty | idle CPU |
|---|---|---|---|---|---|---|
| x86 ref (pc, JIT, 127 jobs) | - | 52 s | 79 | 1.7 GB | - | 12% |
| dev2-5 (before geteuid fix, cold) | 2.5 s | 157 s | 48 | 1496 MB | - | 5.3% of one core (0.4% of 12) |
| dev2-7 (geteuid fix, warm) | 2.0 s | **6.7 s** | 49 | 1495 MB | ~0.5 GB | 3.1% of one core (0.3% of 12) |
| dev2-8 (Darling rebuilt with the 16K graphics patches; new binaries not yet page-cached) | 2.0 s | 9.8 s | 49 | 1471 MB | - | 3.7% of one core |
| dev3-1 (sb + GPU/mtlvk, first boot of a fresh device) | 2.5 s | 42.6 s (icons filled in ~15 s later) | 48 | - | - | - |
| dev3-2 (sb + GPU, warm) | 2.0 s | 9.0 s | 48 | 1416 MB | - | 3.0% of one core (0.2% of 12) |
| dev4-1 (sbp = sb + PosterBoard, GPU, first boot) | 2.5 s | 44.8 s (icons ~+10 s) | - | - | - | - |
| dev4-2 (sbp + GPU, warm): **visual parity with the ref** | 2.0 s | **10.0 s** (wallpaper + icons at home+1 s) | 51 | 1553 MB | ~0.52 GB | 3.2% of one core (0.3% of 12) |
| mtlvk (Linux process outside the container, during dev4-2) | | | +1 | 60 MB | 39 MB | <1% idle (the 10% from ps was the lifetime average, including boot) |

PSS split for dev2-7:
- Shared cache: 820 MB PSS, of which 64 MB is private dirty. That is the resident working set of clean file pages,
  shared by all processes and counted once.
- Anonymous: 288 MB. mldr: 41 MB (0.8 MB per process). darling memfds: 56 MB. simfb ring: 36 MB.
- Largest processes: SpringBoard 406 MB, Spotlight 223 MB, backboardd 177 MB.

Tools: `work/tools/measure.sh [secs]` (PSS/RSS/procs/CPU of the container's mldr and darlingserver processes) and
`work/tools/stk.sh <pattern>` (gdb from the holder namespace; prints every thread's pc/lr/x29 chain, which you then
symbolize with `tools/cachesym.py` or with llvm-nm on Darling's libsystem_kernel). `work/imp/addr` prints libobjc
entry points, so gdb can call `objc_getClass`/`class_getInstanceMethod` in a live process.

### GPU mode (Metal -> metalhostd -> mtlvk -> Asahi Vulkan)
11. Integrated the graphics engineer's patches into darling-isim on isim-native (git am): darlingserver ca43a6f (16K
    memfd/frozen-copy rounding) and xnu 2f095ad5 (hw.pagesize = host page). Refreshed the host shims from
    stage/graphics sim-arm64/host. The one exception is simshim, which is built locally with the be2fc96f geteuid
    interpose (work/shimbuild).
12. Recipe:
    1. On the host (outside Darling), start `stage/graphics/linux-aarch64/mtlvk <dev>/mtlvk.sock`.
    2. Run `ISIM_METAL=all python3 mkdev/mkdev.py <dev> sbp`. mkdev adds a com.x86sim.metalhostd job (MachServices
       com.apple.metal.simulator, X86SIM_MTLVK_SOCKET=<dev>/mtlvk.sock).

    simfb then waits for MTLSim command buffers to complete before it presents. Software CA dropped the backdrop,
    blur and glass filters; GPU mode brings back the dock's glass platter and the search pill.
13. Wallpaper and Dynamic Island: the sb set has no PosterBoard. The new set "sbp" is sb plus the com.apple.PosterBoard
    angel, taken from the runtime's LaunchAngels and copied into the device's .isim-<hash>-<dev> angels dir.
    PosterBoard starts MercuryPosterExtension on demand.
    - Cost: +3 procs, +137 MB total PSS, about +1 s to home. PosterBoard is 117 MB PSS / 22 MB private dirty;
      MercuryPosterExtension is 116 / 34.
    - A lean static-wallpaper mode would not be free: when I SIGKILLed the extension, PosterBoard respawned it at once.
14. The grey icon placeholders appear only on a device's first boot. In that boot, iconservicesagent builds the icon
    store and MTLCompilerService compiles RenderBox's pipelines, which takes tens of seconds. simshim stretches
    RenderBox's GPU deadline from 2 s to 30 s, so the icons don't stay blank for good. On warm boots, the icons are
    already in the first home frame. Fix to do: seed the icon store and the shader cache when the device is created.

Tool: `work/tools/bootshots.sh <dev> <run> [s...]` boots the device, prints the home time, and saves simfb PNGs at
home+s.

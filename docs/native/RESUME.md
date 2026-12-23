# isim native: instant suspend/resume and the boot critical path

## Suspend and resume (`run.sh --scope`, `run.sh suspend|resume`)

A booted device is the Darling container, which is darlingserver plus every sim process descending from the
`darling shell` that ran the device's `boot.sh`, plus `mtlvk` on the host when the device uses Metal. With
`ISIM_SCOPE=1`, which `run.sh --scope` sets, `tools/native/build.sh boot` starts both in transient systemd
`--user` scopes in a single slice per device:

```
user@UID.service/
  isim.slice/
    run-*.scope              the namespace holder (darling-holder.sh; shared by every device of this ISIM_WORK)
    isim-<device>.slice/
      run-*.scope            darling shell boot.sh -> darlingserver, launchd_sim, SpringBoard, ...
      run-*.scope            mtlvk (Metal -> Vulkan), if ISIM_METAL
```

This adds nothing to the device itself: no daemon, no shim, no code in the sim. systemd only places the processes.

- `run.sh suspend` runs `systemctl --user freeze isim-<device>.slice`, which uses the cgroup v2 freezer. Every
  thread stops being scheduled and nothing is saved, so this takes milliseconds and resuming is just as fast.
  Memory stays where it is.
- `run.sh suspend --reclaim[=SIZE]` then writes SIZE (default: all of `memory.current`) to the slice's
  `memory.reclaim`. Anonymous pages go out to zram/swap and clean file pages (mostly the shared cache) are
  dropped. A frozen device then costs about nothing but its compressed zram pages, and it faults back in on
  resume. The kernel returns EAGAIN when it can't reclaim all of SIZE, which is fine: the step prints what is left.
- `run.sh resume` runs `systemctl --user thaw` and prints the thaw time and memory.
- `run.sh scope` prints the slice state, memory (anon/file/shmem, swapped, zswap), thread count and frozen flag.
- `build.sh shutdown` thaws a frozen device first, since a frozen darlingserver can't answer `darling shutdown`.

`--scope` implies `--keep`, so the device is left running to be suspended. Without `ISIM_SCOPE` nothing changes:
the processes stay in the caller's cgroup, as before.

`tools/native/check-freeze.sh` checks that a host can do this:

- cgroup2;
- systemd >= 246 and a reachable user manager;
- `cgroup.freeze` and a delegated memory controller in `user@UID.service`;
- `memory.reclaim` (kernel >= 5.19) and swap/zram.

It then freezes, reclaims and thaws a test slice running `sleep`, and stops it again. Results so far:

| host | systemd | freeze | thaw | memory.reclaim | swap |
|---|---|---|---|---|---|
| x86_64 mini PC | 262 | 5-7 ms | 5-6 ms | yes (200 MB anon test: 0.36 s, all of it to swap) | swapfile + zram |
| MacBook Neo (kernel 7.3.0) | 259 | 10 ms | 4 ms | yes | zram 7.3 GB |

Measured on a booted GPU device on a MacBook Neo (A18 Pro, `ISIM_METAL=all`, `ISIM_SCOPE=1`, 2026-12-15):

- **Freeze (no reclaim):** 5–11 ms; slice `memory.current` holds steady at ~1871 MB (anon 565 MB, file 1099 MB, shmem 659 MB).
- **Freeze + full `memory.reclaim`:** reclaim takes 0.48 s; slice `memory.current` drops from 1868 MB to **902 MB** (anon 563 → 59 MB, file 1099 → 642 MB, 520 MB swapped to zram; settles around 836–841 MB resident / 702–709 MB in zram across repeated cycles).
- **Thaw:** 10 ms kernel thaw (~50–61 ms `isim resume` wall).
- **Thaw → interactive (first swipe through `simhid.sock` → next `simfb.ring` frame):** 60.5 ms without reclaim; **62.8–68.6 ms** (123.6 ms on cycle 5) after full reclaim (~105 MB faulted back in on the first swipe: 836 → 941 MB).
- **Stability:** 5 consecutive freeze/reclaim/thaw + swipe cycles completed with no crashed daemons (`isim status`: 55 processes, 1047 MB PSS, 2% idle CPU).

## Park and prewarm (`isim stop`, `isim boot`, `isim prewarm`, `isim view`)

Suspend is the default lifecycle of the `isim` command, so a device boots once and then only thaws:

- `isim stop` **parks** a device that was booted in its slice: freeze plus a full `memory.reclaim`. It prints
  "parked at Home". `isim stop --kill` (or `ISIM_PARK_ON_STOP=0`) shuts it down as before.
- `isim boot` on a parked device thaws it ("thawed at Home"); so do `isim view`, `isim pbcopy` / `pbpaste`,
  `isim launch` / `install` / `dev` (through `isim boot`), and `isim shot`, which parks it again afterwards.
- `isim view` parks the device again when its last window closes (`ISIM_PARK_ON_CLOSE=0` keeps it up), so a device
  nobody looks at uses no CPU and has no wakeups.
- `isim prewarm [--apps BUNDLEID,...]` boots the device if needed, launches the apps (default: the last four that
  `isim launch` started on this device, kept in `<device>/.isim-recent-apps`; `--apps ""` for none) in the background
  (FrontBoard `ActivateSuspended`, as `isim launch BUNDLEID --keep` brings them up later without a cold start) and
  parks it once it is quiet. After Home a device still works for 20-60 s (widget and poster extensions, icon caches:
  1.35-1.64 cores and 14-15k wakeups/s on a MacBook Neo), and a device parked in the middle of that finishes it after the
  thaw, under the first swipe. So prewarm waits at least `ISIM_PREWARM_SETTLE` s (default 5), then until the
  slice's `cpu.stat` shows under `ISIM_PREWARM_QUIET` % of one core (default 10) over 3 s, at most
  `ISIM_PREWARM_SETTLE_MAX` s (default 180), and logs "prewarm: quiet after N s". `--at-login` writes and enables
  `~/.config/systemd/user/isim-prewarm-<device>.service` (oneshot), so after a host boot the device is booted and
  parked in the background, and the first `isim boot` is a thaw too; when the work dir runs nothing it also starts
  it now, so the install step leaves a parked Home behind it. The unit holds no native settings: it reads
  `$ISIM_WORK/native.env` as every start does (`tools/native/native-env.sh`), and is not installed from a shell whose own
  settings differ. It starts after `isim-oncc.service`, waits up to 120 s for the compiler server and fails without one, or
  without settings for a phone that last ran with them. `--no-login` removes it for good. The unit's boot yields
  to the login's own work through the device slice's `CPUWeight` (`ISIM_PREWARM_WEIGHT`, default 20, against 100),
  which is reset when the device is parked. It does not use `Nice=`: every simulator process would inherit it and keep
  it after the thaw, since an unprivileged process cannot lower its nice value again, and that would delay
  backboardd, SpringBoard and mtlvk (input and frames) for the whole session.
- **Thaw is the default boot.** The first `isim boot` of a device by hand (from a terminal, with the user manager)
  also installs that login prewarm unit, when no device of this user has one and `prewarm --no-login` was not run
  for it (`ISIM_AT_LOGIN=0`: never; `1`: also without a terminal). Scripts and kits never get one. So a device is
  cold-booted once, and after that `isim boot` thaws it, after a host reboot too.
- **A device asked for during a prewarm stays up.** `isim boot`, `view` and `resume` write `<device>/.isim-wanted`;
  a prewarm that is booting or settling the device sees it (or a window showing the device) and leaves it up
  instead of parking it under the user ("asked for while it prewarmed; left up").
- Booting another device of the same work dir shuts a parked one down (one container per holder); `build.sh
  shutdown` thaws a parked device before it stops it.

`tools/native/lean/park.sh OUT` measures this on a booted device (`bench.sh` runs it): `isim stop`, a parked profile
(CPU, wakeups, the slice's memory per scope), `isim boot`, the first swipe after the thaw, the checklist after the
thaw (Home, swipes, Today View, Spotlight, Settings / Safari / Maps / Photos), `isim prewarm --apps` and each
prewarmed app brought to the front. `ISIM_TEST_LEAN=1 tools/native/test-isim.sh` runs it against the stand-in.

A snapshot that survives a host reboot is not built. `prewarm --at-login` covers that case instead: the cold boot
runs in the background before anyone asks for the device. The next section lists what a snapshot would need.

## Snapshot across host reboots: what it would need

Plan: checkpoint the guest (the Darling container) with CRIU while it is parked, treat mtlvk as rebuildable, and at
restore start a fresh mtlvk and have metalhostd re-create every live Metal object from a journal.

**Guest side (isim):**
1. **A pid namespace per container.** Darling keys processes by Linux pid (darlingserver's registry, the Darwin pid),
   and CRIU can only give the same pids back inside a pid namespace it owns. Today the holder is `unshare -r -m`; it
   would become `unshare -r -m -p --fork`.
2. **CRIU that runs rootless.** `criu --unprivileged` needs `CAP_CHECKPOINT_RESTORE` and `CAP_SYS_PTRACE` as file
   capabilities on the criu binary. That is a root install, so it is the owner's decision.
   `criu check --unprivileged` says what a Mac allows.
3. **Quiesce, then dump.** The park freeze is CRIU's `--freeze-cgroup` on the device slice. Before it, every
   metalhostd queue must be drained (below).
4. **External endpoints, reconnected at restore:** the metalhostd ↔ mtlvk socket (`--ext-unix-sk`), simfb's
   dma-buf socket and the viewer, and the tmpfs ring in `/run/user` (recreated). The simhid listening socket,
   darlingserver's socket, memfds (IOSurfaces from darlingserver's `iosurface.cpp`, Darling memory entries),
   eventfds, timerfds and inotify are all things CRIU restores.
5. **Size and time.** The image is the slice's anonymous and shmem pages, about 1.2 GB on a MacBook Neo at Home (565 MB
   anon, 659 MB shmem). Reading that from NVMe takes about 0.3–1 s; lazy pages through userfaultfd make it less.

**mtlvk / metalhostd side (render and thin owners): a Metal-object replay.** Today metalhostd exits when the mtlvk
connection drops (`vkmtl.m`, "connection to mtlvk lost"), and its clients fall back to software. A replay needs:
1. **A journal in metalhostd of live objects, keyed by the guest's ids.** The guest picks every object id, so a
   replay with the same ids keeps every guest handle valid. Each entry is the creating request: `BUF_NEW` (with
   its memfd and offset), `TEX_NEW`, `TEX_NEW_BUF`, `TEX_VIEW`, `QUEUE_NEW`, `EVENT_NEW` plus the last
   `EVENT_SET` value, `LIB_NEW` (the metallib, or its cache key), `FUNC_NEW` with constants, `CPS_NEW`,
   `RPS_NEW`, `DSS_NEW` and `SAMPLER_NEW`. `OBJ_DEL` drops its entry.
2. **Stable GPU addresses (the hard part).** Shaders read buffer pointers from argument buffers, and those pointers
   are raw GPU virtual addresses written into guest memory. A replayed buffer must come back at the same GPU VA:
   Vulkan `bufferDeviceAddressCaptureReplay` (`VkBufferOpaqueCaptureAddressCreateInfo` plus
   `VkMemoryOpaqueCaptureAddressAllocateInfo`), or a fixed VA range that mtlvk manages. Texture and sampler
   resource ids reachable from argument buffers (descriptor-heap indices) must be replayed identically as well.
3. **A quiesce request:** finish every committed command buffer, deliver its `EV_CB_DONE`, and hold new commits.
4. **GPU-only contents saved before the dump:** Private and Shared textures that no memfd backs are read back
   (`TEX_GETBYTES`) into the journal and uploaded again with `TEX_REPLACE`. Render targets over IOSurface memfds
   that mtlvk keeps a VRAM copy of are flushed back to their memfd. Buffers need nothing: their pages are the
   guest's memfds, which CRIU saves, and the replay re-sends the fds.
5. **Reconnect instead of exit** in metalhostd, replaying the journal before it answers clients again. Pipelines
   compile from the warm cache: `ISIM_MTLVK_CACHE`, which goldens carry, and the native AGX AOT cache.

Estimate: CRIU restore 0.3–1 s, plus a mtlvk start (Vulkan device 0.2–0.5 s), plus the replay (pipelines from the
cache) is about 1–2 s, against 19–66 s for a strict-native cold boot on a MacBook Neo. That is still slower than a thaw
(tens of ms), so park stays the default, and this would only cover the first boot after a host reboot that
`prewarm --at-login` has not reached yet.

## Boot critical path (`run.sh --bootline`, `tools/native/lean/bootline.py`)

`run.sh --bootline` runs `bootline.py <device> --t0 runs/boot-*.t0 --frame run/frame.t --home run/home.t` after
the screenshots. It writes `runs/<ts>/bootline.txt` and prints the summary. `build.sh boot` records the first-frame
time (the SimFramebuffer ring appearing, polled every 0.25 s) in `run/frame.t`. `build.sh home` records the home
screen time (backboardd's "Dismissing boot logo") in `run/home.t`.

From launchd_sim's flat log, which needs LogServiceLifecycle and LogToFlatFile (mkdev's defaults), bootline lists
every job launched before home with four times:

| point | launchd log line | meaning |
|---|---|---|
| sched | `service state: spawn scheduled` | launchd decided to start the job |
| exec | `Successfully spawned X because ...` | xpcproxy_sim exec'd it; dyld and initializers ran to launchd's INIT |
| checkin | `job state = running` | the job checked in (logged for HideUntilCheckIn jobs: SpringBoard, backboardd, runningboardd, ...) |
| exit | `exited ...` | the first exit |

Each line also shows the reason the job was started:

- system support: RunAtLoad/KeepAlive;
- ipc (mach) / ipc (socket): on demand;
- xpc event / event publisher;
- speculative.

The first frame and the home screen are drawn in as marker rows. The summary names:

- the slowest sched→exec steps (launch cost: spawn, dyld, initializers);
- the slowest sched→checkin steps (time to be useful);
- counts by launch reason;
- the jobs still in xpcproxy at home;
- respawn churn.

Jobs launched after home are lazy already; `--all` lists them.

Reading it toward a sub-3 s boot:

- **Shared launch cost.** The RunAtLoad wave's sched→exec times share a common base, which is spawn + dyld_sim
  + cache mapping + initializers, all contending at once. Lowering it lowers every job.
- **Gaps.** A gap between one job's checkin and the next sched is the critical path waiting on IPC.
- **Jobs to defer or drop.** A job launched before home that nothing on SpringBoard's path waits for is a
  candidate to make on demand (the lean set) or drop. Compare a min/lean run with an sbp run.

This extends the leanness work's first `tools/native/lean/bootline.py` (same arguments) with the exec and checkin
phases per job, the first-frame/home marker rows and per-launch respawn records.

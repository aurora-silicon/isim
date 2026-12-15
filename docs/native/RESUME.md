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
| Mini (x86_64) | 262 | 5-7 ms | 5-6 ms | yes (200 MB anon test: 0.36 s, all of it to swap) | swapfile + zram |
| Neo (J700, 7.3.0-neo-stack+) | 259 | 10 ms | 4 ms | yes | zram 7.3 GB |
| m3 (J516s) | not run yet (its lead's benchmark window) | | | | |

Measured on a booted GPU device on Neo (J700, A18 Pro, `neo2`, `ISIM_METAL=all`, `ISIM_SCOPE=1`, 2026-12-15):

- **Freeze (no reclaim):** 5–11 ms; slice `memory.current` holds steady at ~1871 MB (anon 565 MB, file 1099 MB, shmem 659 MB).
- **Freeze + full `memory.reclaim`:** reclaim takes 0.48 s; slice `memory.current` drops from 1868 MB to **902 MB** (anon 563 → 59 MB, file 1099 → 642 MB, 520 MB swapped to zram; settles around 836–841 MB resident / 702–709 MB in zram across repeated cycles).
- **Thaw:** 10 ms kernel thaw (~50–61 ms `isim resume` wall).
- **Thaw → interactive (first swipe through `simhid.sock` → next `simfb.ring` frame):** 60.5 ms without reclaim; **62.8–68.6 ms** (123.6 ms on cycle 5) after full reclaim (~105 MB faulted back in on the first swipe: 836 → 941 MB).
- **Stability:** 5 consecutive freeze/reclaim/thaw + swipe cycles completed with no crashed daemons (`isim status`: 55 processes, 1047 MB PSS, 2% idle CPU).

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

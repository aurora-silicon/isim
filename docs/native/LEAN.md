# Lean profile (native isim)

The goal is a setup as thin, lean and native as possible. This lists what the native setup does to stay small (minimal RAM,
few processes, near-zero idle CPU, fast boot, small install), what each change saves and how to turn it on or off.
Tools: `tools/native/mkdev.py` (job set `lean` and the knobs), `tools/native/build.sh` / `run.sh`, and
`tools/native/lean/`.

## Baseline (M3 Pro, `sbp` + GPU, warm, idle at home)

| | native, M3 Pro, sbp | x86_64 reference (a desktop PC, JIT, 127 jobs) |
|---|---:|---:|
| processes | 51 | 79 |
| PSS | 1553 MB | 1549-1713 MB |
| private dirty | ~520 MB (601 MB in the 60 s census) | 1403 MB |
| idle CPU | 3.2% of one core | 12-20% |
| boot to home, warm | 10.0 s (sb 9.0 s, software min 6.7 s) | 52 s |
| boot to home, first boot | 42.6-44.8 s (no golden) | - |

Rank changes by **private dirty**, not PSS. About 820 MB of native PSS is clean shared-cache file pages, shared and
reclaimable. The JIT numbers are not a target: 47 of the 152 MB private dirty of x86 SpringBoard are JIT state, which
does not exist natively.

Native private dirty by process (MB, `lean/census.py`, 60 s; **D** = Darling's own macOS daemons):

| process | pd | PSS | CPU % | lean action |
|---|---:|---:|---:|---|
| SpringBoard | 104.8 | 385 | 1.20 | keep (ISIM_SCALE=2 shrinks it) |
| backboardd | 40.6 | 107 | 0.13 | keep (the 36 MB simfb ring is 3x1206x2622x4) |
| MercuryPosterExtension | 35.1 | 113 | 0 | keep: SpringBoard hosts it and draws the wallpaper through it |
| darlingserver | 32.9 | 38 | 1.67 | keep (stack leak, see #11) |
| Spotlight | 29.6 | 187 | 0 | parked for this measurement |
| PosterBoard | 22.9 | 118 | 0 | **not started** once the wallpaper snapshot exists (`lean`) |
| InputUI | 17.3 | 59 | 0 | on demand; jetsam-lite reaps it |
| lsd, iconservicesagent, launchd_sim, sleepd, runningboardd, appprotectiond, UserEventAgent, containermanagerd x2 | ~120 | ~290 | 0 | keep (boot, install, launch) |
| MTLCompilerService | 14.7 | 68 | 0 | one per Metal client; exits after 30 s idle (simshim, `ISIM_MTLC_IDLE`) |
| launchservicesd, securityd, eventmonitor, settingsd, usernoted, locationd, mediaremoted, diskarbitrationd, aslmanager (D) | 62 | 81 | 0.15 | **on demand / off** (#4) |
| fontservicesd, UserFontManager, syslogd (sim) | 17.9 | 35 | 0 | **lazy** (#5, `lean`) |

## The `lean` job set (the default of build.sh and run.sh)

`lean` = `min` + `dev` without PosterBoard. With `ISIM_JOBSET` unset, `build.sh device`/`golden` and `run.sh` use it.
`sb`, `sbp`, `dev` and `min` are unchanged (byte-identical devices).

### Wallpaper: why lean looks identical

The home-screen wallpaper does not need PosterBoard. SpringBoard starts MercuryPosterExtension itself ("launch job
demand") and draws the saved poster snapshot
`data/.../PRBPosterExtensionDataStore/*/Extensions/*/configurations/*/versions/*/RuntimeSnapshot-<hw>-home.*`.
Evidence (x86 reference, iPhone 17 Pro 27.3):
- The warm reference boot's launchd log has no PosterBoard job at all, and its home shot shows the full wallpaper.
- A fresh device with no PosterBoard and no poster store has a **black** home. This is what the native
  `sb` default showed.

So mkdev checks for the snapshot (`has_snapshot`, a port of x86sim `boot/jobs.rs`; it checks the snapshot's
AssetSize x Scale against the screen). In `lean`:
- If a matching snapshot exists (a seeded or already booted device), PosterBoard is not started.
- If not (a fresh device), PosterBoard is added for that boot only ("wallpaper once", printed by mkdev). It writes the
  snapshot, so later boots drop it. `build.sh golden` makes its golden from a fresh device, so every golden carries the
  snapshot and every seeded device skips PosterBoard from its first boot.
- The golden key is computed from the job set before this addition, so `--golden-key lean` matches.

**Saving:** PosterBoard only: 22.9 MB private dirty, 118 MB PSS, one process and ~1 s of boot (sb 9.0 s vs sbp
10.0 s). MercuryPosterExtension stays, because it is the wallpaper. **Not yet checked on the M3 Pro:** the first home shot of
a seeded lean device must show the wallpaper. If it is black, use `ISIM_JOBSET=sbp` and report it.

What `lean` also changes (each overridable):
- **LaunchEvents trimmed** (`ISIM_LAUNCHEVENTS=lean` is the default for this set; set it to `all` to keep them, or
  `ISIM_LAUNCHEVENTS_KEEP=job,...` for single jobs). Every non-eager job that has MachServices loses its
  `LaunchEvents` (xpc activities, notifyd/distnoted matching) and starts at its first lookup instead of being woken by
  UserEventAgent at boot. Jobs with no MachServices keep their events (that is their only trigger). Saves
  fontservicesd + UserFontManager (12.6 MB) and spawns that compete with SpringBoard during boot.
  **Check:** app install (installd), an app using fonts and the keychain.
- **syslogd (sim) is not eager** (5.3 MB): it starts on its first lookup.

## Knobs (mkdev environment, any job set)

| knob | effect | default |
|---|---|---|
| `ISIM_QUIET=1` | no `OS_ACTIVITY_DT_MODE` (no per-job formatted log files; logs stay in the firehose for `log stream`/OSLogStore), launchd `LogServiceLifecycle`/`LogToFlatFile` off | off |
| `ISIM_LOGJOBS=a,b` | jobs that keep DT-mode log files under ISIM_QUIET | `backboardd` (`build.sh home` waits for its "Dismissing boot logo") |
| `ISIM_MALLOC="MallocSpaceEfficient=1,MallocNanoZone=0"` | malloc env for every job except SpringBoard and backboardd | unset |
| `ISIM_SCALE=2` | 804x1748 @2x screen instead of 1206x2622 @3x (caps, displays[0], `SIMULATOR_MAINSCREEN_*`); points stay 402x874 | 3 |
| `ISIM_A11Y_LEAN=1` | Reduce Motion + Reduce Transparency (`com.apple.Accessibility`) | off (visible change) |
| `ISIM_PARK` | UI apps that pause forever at start (simshim) | none |
| `ISIM_MTLC_IDLE=<s>` | an MTLCompilerService exits after it has been idle that long (simshim; `0`: never) | 30 |

`ISIM_SCALE` != 3 is part of the golden key (the snapshot is per screen size). The other knobs are not, because they
do not change `data/`.

## Ranked changes and status

| # | change | saving | status |
|---|---|---|---|
| 1 | `lean` set: no PosterBoard once the snapshot exists | 22.9 MB pd, 118 MB PSS, ~1 s boot | default |
| 2 | golden devices (GOLDEN.md, `build.sh golden`, `run.sh --make-golden`) | first boot 43 s -> warm; carries the wallpaper snapshot and the shader caches | on `native` (e54c694f) |
| 3 | park Spotlight | ~26 MB pd, ~180 MB PSS | opt-in with `ISIM_PARK=Spotlight.app`, disables search |
| 4 | Darling daemons on demand / off (`lean/darling-daemons-lean.sh`) | 62 MB pd, 9 processes, 0.15% CPU | opt-in, run once per prefix |
| 5 | LaunchEvents trim, lazy syslogd | ~18 MB pd, 3 processes | default in `lean` |
| 6 | `ISIM_QUIET=1` | CPU and boot time (no os_log formatting) | opt-in, no clear drag latency gain on a MacBook Neo |
| 7 | `ISIM_SCALE=2` | est. 40-60 MB pd (simfb ring 36 -> 16 MB, CA backing stores) | opt-in, experimental |
| 8 | `ISIM_MALLOC` | est. 0.5-1 MB per small daemon | opt-in, A/B pending |
| 9 | `lean/jetsam-lite.py` | 10-30 MB at home; bounds growth in the xtool loop | opt-in |
| 10 | Darling `COMPONENTS=isim` + prune | install 332 -> 154 MB (-> ~60 MB pruned) | isim-darling `isim-native` |
| 11 | darlingserver stack leak | long sessions (one on x86_64 reached 230 MB) | code reading only |
| 12 | MTLCompilerService idle exit (`ISIM_MTLC_IDLE`, 30 s) | 68 MB PSS / 14.7 MB pd per idle instance (8 on a MacBook Neo with PosterBoard) | default, A/B on a MacBook Neo pending |

Expected with #1-#5 on a seeded device: about 40 processes, about 450-470 MB private dirty (from 601), about 1.25 GB
PSS, 3% of one core or less at idle, warm boot about 8-9 s with GPU, no 43 s first boot. #7 and #8 are estimates.

### #4 Darling's macOS daemons

The simulator uses its runtime's own lsd, securityd and locationd, not Darling's macOS daemons. x86sim keeps these off
(`prep.rs host_daemons`) and runs fine. Natively each arm64 Darling daemon carries a 4.5-12 MB private-dirty floor.
- On demand: usernoted, locationd, launchservicesd, securityd, aslmanager, diskarbitrationd, mediaremoted.
- Off: eventmonitor, settingsd, kcm-hostsocket, hostcerts.
- Kept: launchd, shellspawn, memberd, opendirectoryd, notifyd, syslogd, iokitd.

```sh
tools/native/build.sh shutdown
tools/native/lean/darling-daemons-lean.sh                 # $ISIM_WORK/dprefix; writes the overlay upper dir only
ISIM_DARLING_DAEMONS=restore tools/native/lean/darling-daemons-lean.sh   # undo
```

### #9 jetsam-lite

Native has no memorystatus, so nothing is ever reclaimed: 269 runtime jobs declare `EnablePressuredExit` and
launchd_sim never sees pressure. jetsam-lite applies x86sim's policy from outside: idle on-demand daemons
(datamigrator, InputUI after typing, iconservicesagent after 600 s) and suspended apps (after 30 s, the last after
90 s) are killed. It sends no memory warnings: they freed nothing at home (measured on x86), and every process of the
phone answers one at the same moment.

```sh
python3 tools/native/lean/jetsam-lite.py $ISIM_DEVICE --status     # read-only
python3 tools/native/lean/jetsam-lite.py $ISIM_DEVICE &            # after boot
```

### #10 Darling install

| step | Darling root | entries |
|---|---:|---:|
| stock | 332 MB | 9514 |
| `COMPONENTS=isim`, `DARLING_SWIFT=OFF` | 154 MB | 5576 |
| + `lean/darling/prune-darling-root.py --keep-list lean/darling/keep-safe.txt` (dry run) | 58.4 MB | 282 |

`COMPONENTS=isim` is the system component plus iokitd, the coretls CF helpers, libutil, shell/file/text cmds, the
cli_gui_common libraries, the Security private frameworks, locationd and DiskArbitration. Also strip darlingserver
(20.5 MB unstripped, 2.6 MB stripped). The sim maps only ~68 MB of the install, so this saves disk and page cache, not
RSS.

Prune only after checking the keep list natively: keep-safe.txt came from the x86 reference. Boot a lean device on the
unpruned install, run `lean/darling/darling_used.py collect` and `closure` against its darlingserver, and add missing
paths to the list before `--apply`. Keep the unpruned DESTDIR until the pruned one boots to home.

### #11 darlingserver stack leak (long sessions)

On x86 the count of microthread stacks only grows (17201 to 17291 in 10 minutes; ref17 darlingserver reached 230 MB
private dirty after hours). Suspect: in `src/thread.cpp`, a thread that dies while `_suspended` inside a call keeps
`_selfReference` until `_dispose`, and `notifyProcessDead` requires `!_suspended`. Fix to try: release the stack and
self reference of suspended threads too; verify by counting stacks over 10 minutes of app launch/kill churn.

## Boot plan (goal: home in under 3 s)

| stage (M3 Pro) | time |
|---|---|
| container start + launchd_sim + first frame | 2.0 s |
| first frame to home, software, min | +4.7 s (6.7 s) |
| first frame to home, sb + GPU | +7.0 s (9.0 s) |
| first frame to home, sbp + GPU | +8.0 s (10.0 s) |

1. **Measure the critical path:** `python3 tools/native/lean/bootline.py $ISIM_DEVICE --t0 $ISIM_WORK/runs/boot-*.t0`
   (needs ISIM_QUIET off: it reads launchd's flat log). It lists every spawn before "Dismissing boot logo" with its
   reason ("system support" = eager, "ipc (mach)" = on demand, "event publisher" = LaunchEvents) and respawn churn.
2. **Golden devices** remove the 43 s first boot (done).
3. **Fewer boot-time spawns** (#1, #4, #5): expected 9-10 s down to ~8 s with GPU and 6.7 down to ~5.5 s in software.
4. **Keep the container warm:** restart only launchd_sim, not Darling, when only the device changed. Estimated
   0.5-1 s.
5. **GPU start** costs +2.3 s over software: keep mtlvk running across boots, let the golden carry the Metal and
   RenderBox caches, then profile backboardd's first Metal frames.
6. **SpringBoard's serial startup** (runningboardd, lsd, iconservices, backboardd, FrontBoard scenes): profile with
   psamp and count darlingserver round trips per Mach call. Look for busy-retry lookups (x86 found sleepd,
   appprotectiond and diagnosticd; `LOGIPC=1` mkdev, then grep launchd's log for repeated failed lookups). Under 3 s
   on a true cold boot needs this; no knob gets there alone.
7. **Instant "boot":** boot once, then freeze instead of shutting down. Run the container in its own scope
   (`systemd-run --user --scope --unit=isim-dev -p MemoryHigh=2G ...`), `systemctl --user freeze isim-dev.scope` /
   `thaw`. Frozen it uses 0 CPU; `memory.reclaim` pushes its pages to zram (the iOS compressor equivalent). CRIU-style
   snapshots are not worth it (darlingserver Mach state, memfds and the userns make restore fragile).

## Apply order / A/B on an M3 Pro

```sh
tools/native/build.sh shutdown && tools/native/lean/darling-daemons-lean.sh      # #4, once per prefix
ISIM_METAL=all tools/native/run.sh --make-golden                                 # lean golden + seeded first boot
ISIM_METAL=all tools/native/run.sh --no-device 0 3 10                           # warm: home time, shots, measure
python3 tools/native/lean/census.py $($ISIM_WORK/bin/darling --pid) --secs 60 # per-process pd/PSS/CPU (run.sh --keep)
ISIM_METAL=all ISIM_QUIET=1 tools/native/run.sh                                  # #6 A/B
python3 tools/native/lean/jetsam-lite.py $ISIM_DEVICE --status                   # #9
```

Then A/B #7 (`ISIM_SCALE=2`, which makes its own golden) and #8 (`ISIM_MALLOC=...`) one at a time with census and
`lean/dirtymap.py <pid>` (per-mapping private dirty: `anon` is malloc, `cache-DATA` is shared-cache COW; if cache-DATA
dominates a daemon's floor, malloc knobs will not help).

### MTLCompilerService idle exit (#12) A/B

Same binary, `ISIM_MTLC_IDLE=0` (the old behaviour) against the default 30 s, with the job set and Metal mode that
showed the services (e.g. `ISIM_METAL=all ISIM_JOBSET=sbp`, PosterBoard and its poster extensions running):

```sh
export ISIM_METAL=all ISIM_JOBSET=sbp
ISIM_MTLC_IDLE=0 tools/native/build.sh shutdown device boot home   # A: services stay, as before
sleep 120; python3 tools/native/lean/mtlc.py; tools/native/build.sh measure screenshot
tools/native/build.sh shutdown device boot home                    # B: default, exit after 30 s idle
python3 tools/native/lean/mtlc.py --watch 180 --every 5            # count falls as each goes ("went [pid]")
python3 tools/native/lean/mtlc.py; tools/native/build.sh measure screenshot
```

Pass: B ends with fewer (typically no) MTLCompilerServices, `measure`'s PSS drops by about the A total, and B's
screenshot has the wallpaper and every icon like A's. Then use the phone (open an app, Control Center, the App
Library) with `mtlc.py --watch` running: a client that compiles again relaunches its service ("started [pid]"),
which goes again 30 s later, and nothing draws blank or grey.

Must keep working: boot to home, app install/launch (installd, lsd, containermanagerd), the xtool app run, screenshots
(simfb) and input (indigohid).

## Measuring (`lean/bench.sh`, `devprofile.py`, `workload.py`, `park.sh`)

```sh
ISIM_SCOPE=1 tools/native/lean/bench.sh OUT            # one measured warm boot of $ISIM_DEVICE; OUT/summary.txt
python3 tools/native/lean/devprofile.py $ISIM_DEVICE --secs 30 --dedup --why   # read-only profile of a booted device
python3 tools/native/lean/workload.py $ISIM_DEVICE --out OUT [--steps ...]     # scripted, timed use
tools/native/lean/park.sh OUT                          # isim stop / parked / isim boot / checklist / prewarm
```

- **devprofile.py** finds the device's processes through its systemd slice (`isim-<device>.slice`; else the
  darlingserver and mtlvk of $ISIM_WORK), samples them twice over `--secs` and prints per process USS, PSS, private
  dirty, swap, CPU % and wakeups/s (voluntary + involuntary context switches of all threads); private dirty by kind
  (`anon`, `cache-TEXT/DATA/RO` for the shared cache, `memfd:<name>`, `file:<name>`); the slice's memory.stat, split
  per scope (container and mtlvk); and the hottest threads. `--dedup` hashes every present anonymous page of every
  process and counts zero and duplicate pages (what same-page merging would free); `--why` samples
  `/proc/<pid>/task/<tid>/syscall` of the 12 most-woken threads for 3 s (futex with or without timeout, epoll,
  recvmsg, ...); `--starts T0` lists process start times from the boot's start.
- **workload.py** drives the device through `simhid.sock` and openurl and times what the ring shows (it stamps
  `want_ns` so simfb publishes every frame while it watches): input to first changed frame, settled time, frames.
  Steps: `settle` (boot start to Home settled), `swipe1`, `home`, `swipes`, `today`, `spotlight`, `apps` (Settings,
  Safari, Maps, Photos; cold launches), `warm-apps` (each launched in the background first), `front-apps` (only
  the bring-to-front half, for apps `isim prewarm` launched). PNGs of each step at half size.
- **bench.sh** = boot + settle + start times + bootline + 30 s idle profile (`--dedup --why`) + workload + idle
  again + drag latency (`host/simfb/drag_latency.py`) + freeze/reclaim/thaw + `park.sh` + disk footprint, logs.
  `--lab` adds a rule of our test lab: it stops unless every sound output is at 0 % and muted.
- **To compare configurations** give each a reflink copy of an existing install and run `bench.sh` on it for a first boot
  and a warm boot. Nothing else is written.

## One copy of identical pages (KSM, `ISIM_KSM=1`)

Every sim process has its own anonymous copy of data that is the same in all of them (libSystem, objc and CF
state built at startup, zero-filled pages). `devprofile.py --dedup` counts it. Kernel same-page merging folds those
pages into one copy-on-write page: `ISIM_KSM=1 build.sh boot` starts the container through `lean/ksm.py exec`, which
sets `PR_SET_MEMORY_MERGE` (no privilege needed; it is inherited across fork and exec, so darlingserver, launchd_sim
and every app get it). The merging itself runs only while the host's ksmd does:
`echo 1 > /sys/kernel/mm/ksm/run` (root, the owner's decision; `use_zero_pages=1` also folds zero pages). ksmd
costs CPU while it scans, so the lean way is to run it for a while after a boot and park, then stop it
(`run=0` keeps what is merged). `python3 tools/native/lean/ksm.py status $ISIM_DEVICE` shows ksmd's state and what
each process has merged.

## Touch to photon: what isim adds

The path of a drag on a native device:
1. isim-view sends presses and releases to `simhid.sock` immediately. For motion it sends the latest
   position at each Wayland pointer or touch frame. The interactive socket connects and writes
   without blocking the display loop. A full socket queues commands in order and wakes the loop
   when writable. A lost connection or a backlog over 64 KiB discards pending bytes with a warning.
   Shutdown makes a final attempt to send releases with a 300 ms write timeout.
2. indigohid hands it to SimulatorHID (backboardd). Downs and ups go at once. Moves follow SimulatorKit's rule
   (`indigo.h` `ind_touch`).
   - At 120 Hz the first displacement and changes in finger count go immediately. Later moves
     within 8 ms of the last sample share one pending position. The newest position wins.
   - At 60 Hz, such a move is dropped.
3. CA renders and metalhostd sends the work to mtlvk, the GPU runs it, and mtlvk reports completion
   (`gpu_completed` in simfb). This part, and isim-view's Wayland present, belong to the mtlvk/driver side.
4. simfb holds the newest ready frame for the next `SIMFB_HZ` slot, including for dma-buf viewers.
   It sends a 56-byte notice over `simfb.dmabuf.sock` without copying pixels. The viewer commits the
   newest imported frame immediately, even when a previous frame callback is pending. The compositor
   controls when it appears. During Wayland backpressure the viewer keeps the latest frame pending,
   services input and retries its buffered commit on writability. It returns each surface after
   compositor release. If the socket fills, the viewer retries queued releases as soon as the socket can accept them.

The `submit_to_publish_ms` measurement in `drag_latency.py` includes both GPU completion and refresh
pacing. Measure presentation separately with `isim-view --trace-present` on a controlled workload.

Scheduling also affects latency.

- **A login prewarm's priority.** `isim prewarm --at-login` ran with `Nice=10`. Every simulator process
  inherited it and kept it after the thaw, because an unprivileged process cannot lower its nice value again.
  The unit now lowers the slice's `CPUWeight` for the boot only.

- **darlingserver's priority.** Every Mach call and trap of every simulator process waits on darlingserver.
  Upstream raises it to nice -10 so a call does not queue behind the work of the very processes waiting for it.
  A rootless holder cannot lower a nice value, so darlingserver ran at 0, and the boot log warned "failed to set
  darlingserver's nice value". With `ISIM_SCOPE=1` a boot now moves darlingserver into a scope of its own in the
  device's slice, with `CPUWeight` `ISIM_DS_WEIGHT` (default 1000 against the container's 100; nice -10 is 9.3
  times nice 0). This needs no privilege, and the slice still freezes, thaws and reclaims as one.

- **Small cores.** A frame is many short tasks in several processes, and on a Mac with small and big cores the kernel
  ran most of them on the small ones at a low clock: on an M3 Pro at 120 Hz, 93 to 98 % of a drag's samples, at a
  median of 1044 of 2748 MHz. Darling passes on no iOS thread priority that would say otherwise. `boot` and `view` now
  ask for a minimum utilisation (uclamp, `tools/native/cores.sh`), one more than the smallest core can give by
  `/sys/devices/system/cpu/cpu*/cpu_capacity`. mtlvk, the whole phone and the viewer inherit it. Half a minute after
  Home it stays with the processes a frame passes: darlingserver, both launchds and xpcproxy (an app opened later
  inherits it), backboardd, iosurfaced, indigohid, metalhostd, WebKit's processes, and every app and extension,
  SpringBoard and the keyboard among them. The rest goes back to 0; a daemon that starts later keeps what it inherits.
  It counts only while a task runs. With v13 and this script 43 of 7211 refreshes were missed instead of
  180 to 294, and Home came after 24 s instead of 32 to 35. An idle phone took as much power as before
  (median 8.1 to 8.2 W either way). It needs no privilege. Where all cores are equal, or the smallest does three
  quarters of the biggest, nothing is asked; where the kernel or util-linux has no uclamp, one line says so.

Nothing else in isim's boot, scopes or park/thaw changes nice values, weights, utilisation or real-time priorities.

## Tools (`tools/native/lean/`)

| file | what |
|---|---|
| `bench.sh`, `devprofile.py`, `workload.py`, `park.sh` | measured boot, profile, scripted use, park lifecycle ("Measuring") |
| `ksm.py` | same-page merging: `exec` (opt a process tree in), `status` |
| `census.py` | 60 s per-process PSS / private dirty / CPU sampler of the container |
| `dirtymap.py` | per-mapping private-dirty breakdown of one process |
| `bootline.py` | boot critical-path timeline from launchd's flat log |
| `spawnprof.py`, `spawnprobe.c` (`arm64/`) | where one process spawn goes: a probe spawned through the openurl job, fork / exec-to-constructor / exit, the child's CPU vs run-queue vs blocked time, darlingserver's CPU, dyld's library and initializer lines (bench.sh `LEAN_SPAWNPROF=1`; `build/mac-build-arm64-shims.sh spawnprobe`) |
| `touchtrace.py` | per-hop timeline of a drag's first changed frame (bench.sh `LEAN_TOUCHTRACE=1`) |
| `jetsam-lite.py` | native jetsam (idle daemons, suspended apps) |
| `mtlc.py` | the MTLCompilerService processes: PSS / private dirty table, or `--watch S` for their exits and relaunches |
| `darling-daemons-lean.sh` | Darling daemon overrides (on demand / off), undo with `ISIM_DARLING_DAEMONS=restore` |
| `darling/prune-darling-root.py`, `darling/keep-safe.txt`, `darling/darling_used.py` | Darling install prune (dry run by default) and the used-file collector |

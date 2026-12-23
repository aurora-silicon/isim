# simfb: display and frame output

`host/simfb/simfb.c` builds `SimFramebuffer.framework`, a stand-in for CoreSimulator's framework of the same name.
backboardd (CoreAnimation's render server) loads it from `SIMULATOR_FRAMEBUFFER_FRAMEWORK` (set by
`x86sim ctl mksimdevice` (core mksimdevice.rs)). The API it implements is declared in `host/simfb/SimFramebuffer.h` (reconstructed from
the runtime's QuartzCore/backboardd callers). The main display must be named `LCD`: QuartzCore treats any other
name as no main display.

There is no host: simfb reports the device's built-in display (its size and scale from `sim.env`'s
`SIMULATOR_MAINSCREEN_WIDTH` / `HEIGHT` / `SCALE`, which `mksimdevice` sets per model), hands CoreAnimation
IOSurface-backed swapchain buffers and, on every present (`SFBSwapchainSwapSubmit`), copies the frame out once the GPU
work for it has completed (with Metal, simfb waits for the MTLSimCommandBuffer completion; a 1 s watchdog copies
anyway).

- **Several screens.** A device whose capabilities (`$SIMULATOR_CAPABILITIES`) list two or more `integrated` displays
  (the iPhone Duo: the outer `LCD`, 1398x2034, and the inner `LCD-1`, 2007x2853) gets one SFB display per entry, each
  with its own frame ring (the first `$SIMFB_RING`, display N `<ring>-N.ring`), present queue and refresh pacing.
  `SIMFB_DISPLAYS=1` forces one display.
- **Apple TV.** Its screen is the device type's `tvOut` display; simfb reports it as an external display (SFB type 1)
  with an sRGB mode, as Apple's tvOS simulator does (`SIMFB_DISPLAY_TYPE` overrides).
- **Backpressure.** `SFBSwapchainSwapBegin` returns only once fewer than `SIMFB_MAX_INFLIGHT` of the
  display's presents still wait for the GPU, waiting at most `SIMFB_BEGIN_WAIT_MS` (default 1000; 0 in either turns
  the wait off). Apple's render server cannot start a frame before a swapchain surface is free; without this the
  render server queued more frames than a slow GPU could draw. With 100 ms, the default before, that still happened to a
  GPU that needs longer for a frame: newer presents replaced each one before its work was done, and the screen stood still.
  In `present_test.c`, 5 s of frames that take 160 ms each: none shown and 2.3 s of work piled up; now 32 of 34 are
  shown, the other two are the work in flight. The default limit is 1. It rises to 2 for a display
  while the release gate is enabled and every connected dma-buf viewer promises releases. A display with no
  dma-buf viewers stays at 1. An explicit limit always wins.
- **Pacing.** A present whose GPU work is done is published at the next refresh slot after the previous publish
  (`SIMFB_HZ`, default 60; 0 publishes at once); a newer ready present replaces one still waiting (counted as
  superseded). This applies to the ring and to dma-buf viewers alike, so a display never gets more frames a second
  than its refresh rate, even when the render server renders more (it also renders transactions between its refresh
  ticks). The slot grid settles just behind the latest frames. A frame that comes after its slot is published at once
  and moves the grid later, by a quarter of a period at most. When no frame has needed that room for 1 s, the grid goes
  back in one step, to where the tightest of them has 3/16 of a period to spare. No frame waits for longer than a
  refresh. The first frame after a pause (100 ms without one) is published at once and doesn't move the grid. The
  phone's refresh tick doesn't follow what simfb publishes (measured on an M5: 120.003 a second while the grid moved),
  so nothing else has to move. A stream faster than the display by a frame a second or more is held to the slots. An app
  at 30 frames a second on 60 Hz waits for the grid as well, 4 ms on average, and is shown evenly for it: 1.4 % of its
  frames stay too short or too long, instead of 6 % when each leaves at once. The rule is `host/simfb/simfb_pace.h`,
  tested by `host/simfb/tests/pace_test.c`.

  How much room to keep is a matter of missed refreshes against delay. The table is a simulation: the submits of five
  recorded drags (two on an M5 Pro, three on an M3 Pro; one of them at 60 Hz) go through the rule to a display at each
  of 128 places in the refresh. Presents that v14 had replaced are missing in the recordings and were put in where they
  leave a gap. The GPU takes 0.5 to 1 ms and the viewer commits 20 to 70 us after it gets a frame. The columns are
  missed refreshes a minute, added up over the five, and the time from submit to screen, its mean and 99th percentile:

  | Rule | missed | mean ms | 99 % |
  |---|---|---|---|
  | v14's | 380.5 | 18.9 | 24.9 |
  | room kept for 2 s, back by 1 ms a second at most | 26.6 | 19.9 | 24.4 |
  | 0.5 s, 3/16 of a period | 35.1 | 18.9 | 22.8 |
  | 1 s, 1/8 | 34.4 | 19.1 | 23.6 |
  | **1 s, 3/16** | **30.8** | **19.4** | **23.9** |
  | 1 s, 1/4 | 30.3 | 19.5 | 23.8 |
  | 2 s, 3/16 | 26.9 | 19.8 | 24.1 |
  | 4 s, 3/16 | 26.7 | 20.0 | 23.9 |

  None of the rules tried gets below 25 there. A longer memory comes close to that, but lets every frame wait long after
  the slow ones are over: at 60 Hz, after a second of slow frames, the second row's rule lets all wait 8 ms for 2 s
  more, and gets back to its usual 3 ms after some 8 s. The marked one is back at its usual 4 ms after 1 s. In all 19
  recordings, which older versions with less even frames are part of, v14's rule misses 2924, the second row's 943 and
  the marked one 952, at 18.9, 21.2 and 20.8 ms. None of them has a pause of more than 80 ms, so what is said about
  pauses rests on made-up streams.

  On the M3 Pro some of the viewer's commits came up to 3.8 ms late in the drags used here. Most of the late ones in one
  of them fell into the work of the tool that traced the run, and in the drag where the viewer had the minimum
  utilisation that `isim view` gives it, 0.16 % came more than 0.5 ms late.

- **The display's deadline.** A compositor shows in a refresh what a viewer committed some time before it. Slots that lie
  right at that time lose frames: each slip shows one picture twice and the next not at all. From the viewer's SHOWNs
  (below) simfb learns where the deadline lies (`host/simfb/simfb_glass.h`). Once it knows that to an eighth of a refresh,
  the slots no longer count (`host/simfb/simfb_aim.h`): each frame is for one refresh, the one after the last frame's. It
  leaves at once, or a quarter of a refresh after the deadline before its own if that is still to come, and has most of a
  refresh left to get there. A frame that is too late goes to the next refresh, and so do all after it. When none has
  needed that for 10 s they go back by one. So a phone whose frames come now just in time, now just too late, repeats one
  picture, not one after the other. An app that draws fewer frames than the display shows gets the same time from ready to
  shown for each. The slots of the grid count without a viewer or its reports, until the deadline is known, and where the
  phone's rate doesn't divide the display's.

  A display's refreshes are even, but the times a compositor tells of them needn't be. So simfb follows the even ones: each
  time told moves them by a sixteenth of what it is off, at most by a 128th of a refresh, and eight in a row that are off by
  as much move them all the way. Times that are off by more than a fifth of a refresh as a rule say nothing (any times would
  be off by a quarter): then the slots count again.

  The figures are a simulation: ten recorded drags at 120 Hz (seven on an M3 Pro, three on an M5 Pro), with the times each
  frame was submitted and ready and those of late timers and viewers, against a display in each of 64 places of the refresh.
  Refreshes without a new picture, a minute:

  | Rule | mean | worst place | submit to screen, mean ms | 99 % |
  |---|---|---|---|---|
  | v14's slots | 17.6 | 721 | 18.4 | 22.1 |
  | the grid, slots kept 0.75 ms clear of the deadline | 3.4 | 30 | 16.5 | 20.1 |
  | **a refresh for each frame** | **1.4** | **7** | **18.3** | **20.2** |

  The two recordings with the most left, 4 a minute, are those in which the phone submitted nothing for 12 refreshes a
  minute. With 5 or 20 s in place of 10 the mean is 1.8 or 1.3 at 18.1 or 18.5 ms. In the best quarter
  of the places for v14's slots, where they lie far from the deadline, the two are close: this rule misses between 0.6 a
  minute fewer and 1.4 more, depending on the recording.

  The recordings are from a virtual display, which tells even times. With made-up errors in what it tells, the mean and the
  worst place are 1.5 and 30 with times up to 1.5 ms off either way, 1.3 and 7 with one in ten up to 4 ms late, and 6.1 and 253 without
  any reports. Taken as they are told, the first two would give 139 and 611 and 40 and 219.
- **Frame log.** `SIMFB_FRAME_LOG` names a file in the phone that gets a line for every present once its fate is known:
  `published` or `replaced` (by a newer one), display, number, then when it was submitted, ready (its GPU work done), due
  and sent, in ns on the phone's `mach_absolute_time` clock (0: never), and the sequence of the FRAME it became (0: none).
  For measurements only: what a viewer records lacks the presents that were replaced.

## Zero-copy dma-buf scanout

The display socket carries 56-byte little-endian messages in both directions over an AF_UNIX stream.
The first fields are `op` (u32), IOSurface ID `sid` (u32) and `f0` (u64). simfb sends SURFACE (1) with
the memfd via SCM_RIGHTS, then FRAME (2) with a sequence number in `f0` whenever the surface is ready.

A viewer can send HELLO (3) on connect with bit 0 of `f0` set. It then owes a RELEASE (4) with the FRAME's
`sid` and sequence when Wayland releases the buffer, the viewer destroys it or it skips the frame.
This includes the cached frame sent on connect. A release older than the latest FRAME for that surface
on that connection has no effect. Disconnecting clears the viewer's holds.

A viewer whose compositor tells it when a frame was shown (`wp_presentation`) passes that on with SHOWN (5): the
FRAME's `sid` and sequence, then the time from the FRAME (its `f1`) to the refresh that showed it (u64 at 16) and to the
viewer's commit (u32 at 24), and the display's refresh period (u32 at 28), all in ns. They are durations, so no clock has
to be shared. simfb counts them from the frame's slot, so a timer that runs late is part of both. The reports of one
viewer count, the first that sends one, until it disconnects or sends none for 2 s. A single FRAME that is left out between
two SHOWNs counts as replaced by the second before the display took it. An older simfb ignores them.

Before submitting GPU writes, simfb waits for all such readers of the command buffer's render targets.
`SIMFB_RELEASE_WAIT_MS` limits the whole commit's wait to 25 ms by default. A timeout lets that commit
proceed and leaves the holds in place. Set it to 0 to disable the gate. These are guest environment
variables, so native device creation accepts e.g. `ISIM_SIMENV_SIMFB_RELEASE_WAIT_MS=0`.

## Frame ring

One ring per display, written in the user's runtime directory: `sim.env`'s `SIMFB_RING` is
`/Volumes/SystemRoot/run/user/<uid>/x86sim-a64[-<name>]-simfb.ring` for device `device-a64[-<name>]`
(core `rundir.rs`: `$XDG_RUNTIME_DIR`, else `/run/user/<uid>`, else a private `/tmp/x86sim-<uid>`).
The boot links it from `/dev/shm/<same name>`, and `$SIMFB_RING_LINUX` (default
`/dev/shm/x86sim-a64-simfb.ring`, the default device's) names the ring for the command-line readers. The reader is
`tools/launcher/core/src/ring.rs`: the hub and the launcher (which read a booted device's ring path from its
`sim.env`), and `x86sim ctl` `fb2png` (`x86sim screenshot`), `framecheck` (`x86sim wait`), `fpsmeter` (`x86sim fps`)
and `fbring` (the ring's state; `size`, `follow` and `capture` for the measuring tools in tests/: `tests/perf.py`,
`tests/arm64/gate/simrecord.py`, `kblat.py`).

```
Layout (little-endian), written by simfb in SFBSwapchainSwapSubmit's copy:
  header (4096 bytes): magic 'SFBR' u32, version u32, nslots u32, slot_bytes u32, width u32, height u32,
      stride u32, pad u32, seq u64 (frames published), latest u32 (slot of frame seq), pad u32,
      then per slot (at 64 + 32*i): seq u64 (0 while being written), time_ns u64 (CLOCK_REALTIME at publish),
      width u32, height u32, stride u32, age_us u32
  statistics at 192 (u64 each, since simfb's process started): submits, superseded (a newer present came while
      waiting for the GPU), watchdog (copied after 1 s without GPU completion), copied, ready_at_submit, wait_ns
      (sum of submit->GPU-complete waits of copied presents), wait_max_ns, copy_ns (sum of copy times), copy_max_ns, pid
  slot i at 4096 + i*slot_bytes: BGRA rows (stride bytes each).
  want_ns u64 at 48: CLOCK_REALTIME ns until which a reader wants frames; every read moves it 3 s ahead. Past it,
      simfb publishes a changed screen at most once a second (it holds the newest present, published then or as soon
      as a reader comes back) instead of copying frames no one reads. held u64 at 56: 1 while it holds one; a reader
      that finds it set after its stamp waits (<= 0.25 s) for that frame before reading pixels.
simfb writes a slot other than the latest, then sets its slot seq and the header's latest/seq. A reader copies the
latest slot and checks the slot's seq is unchanged afterwards (it only changes once nslots-1 newer frames came, or
when the idle trim gives the slot back); the seq words are read as atomics, the check after an acquire fence.
Fallback: the old framebuffer.bgra file ({w, h, stride, seq} + rows), which simfb still writes every 2 s.
```

(The block above is also `ring.rs`'s header: change both with `simfb.c`.) A slot record's `age_us` is the publish
time minus the present's `SwapSubmit` time in microseconds. `nslots` is 3; the header keeps room for 4 slot records,
so the statistics stay at 192.

**Repeated frames.** A present whose pixels equal the latest frame is not copied into a new slot. The latest slot is
republished at most once a second (its seq and time only), for readers waiting on a newer frame.

**Idle trim.** After `SIMFB_RING_IDLE_MS` (default 1500; 0 = never) without a new frame, the slots other than the
latest are given back to the system (`MADV_REMOVE` on the tmpfs range; a later write takes new zeroed pages). Their
slot records' seq is set to 0 first, so a reader still on one of them sees it rewritten instead of taking zeroed rows.
A still screen costs one frame of shared memory per display.

**Watchdog copies.** A present whose GPU work has not completed after 1 s is copied anyway (statistics: watchdog);
once that work completes, simfb copies the same present again if it is still the display's newest, and sends it to the
viewers again, so neither keeps a frame read before or while the GPU wrote it. The work is given up with that: no later
present waits for it. Otherwise one command buffer that never completes would hold them all, and while the app goes on
drawing, newer ones replace each of them long before its own second is over: the screen stood still. The second copy
waits for what was committed since the display's previous present; if that is nothing (the same surface presented
again), for what that one waits for. Work that was given up is left out only when there is newer work to wait for.
Two limits remain. If every frame needs so much GPU work that a present waits for more than 1 s, viewers get unfinished
frames only: each is copied after its second, and by the time its work completes a newer one has been submitted. That
begins at 0.5 s of work a frame while two presents may wait (every viewer promises releases, as isim-view does), else at
1 s. There is one count of command buffers for all displays: work that is stuck on one of them holds up the others, too,
for that one second.
`tests/metal/native/test_simfb_present.py` runs `simfb.c` itself with such command buffers, on any Linux host with clang.

**Frame age and fresh frames.** A slot's seq and `time_ns` say which frame a reader got and when it was published:
`x86sim screenshot --json` prints them (`seq`, `time_ns`, `age_ms`), the MCP `screenshot` puts them in its caption,
and the hub's `/api/phones/<id>/screenshot.png` sends `X-Frame-Seq` and `X-Frame-Time`. Asked for a fresh frame
(`--fresh[=MS]`, MCP `fresh`, `?fresh[=MS]`), the reader notes the header's seq when asked and, if no newer frame is
published by the time it reads, waits up to MS (default 1000) for one (`Ring::latest_since`); it says whether one
came (`fresh`, `X-Frame-Fresh`). A still screen publishes nothing: then it is the newest frame, not newer.

**Wakeups (version 2).** After each publish simfb calls Linux `futex(FUTEX_WAKE)` on the low 32 bits of the
header's `seq` (offset 32; a shared futex, the page is a `/dev/shm` file; Darling processes make Linux syscalls
directly). Readers wait with `FUTEX_WAIT` on that word (`ring.rs` `Ring::wait(seq, timeout)`, which falls back to 4 ms
polling for a version-1 ring), so nothing wakes while the screen is still.

The ring is recreated by each boot's simfb (a new file per process, renamed into place, so readers of an older ring
see its inode go away); the boot deletes the old file first so a stale frame is never taken for the new boot's.

## framebuffer.bgra (legacy)

`$SIMFB_OUT` (default `$HOME/framebuffer.bgra`, i.e. `<device>/data/framebuffer.bgra` for backboardd): 16-byte header
`{u32 w, h, stride, seq}` + BGRA rows, written at most every 2 s. Kept for tools that predate the ring.

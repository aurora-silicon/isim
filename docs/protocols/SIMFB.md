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
  display's presents still wait for the GPU, waiting at most `SIMFB_BEGIN_WAIT_MS` (default 100; 0 in either turns
  the wait off). Apple's render server cannot start a frame before a swapchain surface is free; without this the
  render server queued more frames than a slow GPU could draw. The default is 1. It rises to 2 for a display
  while the release gate is enabled and every connected dma-buf viewer promises releases. A display with no
  dma-buf viewers stays at 1. An explicit limit always wins.
- **Pacing.** A present whose GPU work is done is published at the next refresh slot after the previous publish
  (`SIMFB_HZ`, default 60; 0 publishes at once); a newer ready present replaces one still waiting (counted as
  superseded). This applies to the ring and to dma-buf viewers alike, so a display never gets more frames a second
  than its refresh rate, even when the render server renders more (it also renders transactions between its refresh
  ticks). The slot grid follows the frames' phase: a present early by under a quarter period moves the grid by up to
  an eighth of a period, so a steady stream at the refresh rate is published as it comes. Those moves come out of a
  budget of a quarter period, refilled at a sixteenth of a period a second (whole again after a pause), so a stream a
  little faster than the display is held to its slots too rather than published at its own rate.

## Zero-copy dma-buf scanout

The display socket carries 56-byte little-endian messages in both directions over an AF_UNIX stream.
The first fields are `op` (u32), IOSurface ID `sid` (u32) and `f0` (u64). simfb sends SURFACE (1) with
the memfd via SCM_RIGHTS, then FRAME (2) with a sequence number in `f0` whenever the surface is ready.

A viewer can send HELLO (3) on connect with bit 0 of `f0` set. It then owes a RELEASE (4) with the FRAME's
`sid` and sequence when Wayland releases the buffer, the viewer destroys it or it skips the frame.
This includes the cached frame sent on connect. A release older than the latest FRAME for that surface
on that connection has no effect. Disconnecting clears the viewer's holds.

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
once that work completes, simfb copies the same present again if it is still the display's newest, so the ring does
not keep a frame read before or while the GPU wrote it.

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

# Comet Current

A silent portrait game for testing Flutter's Impeller renderer on Metal.
Tap or drag the turquoise ship to collect yellow stars (+10) and avoid red
mines (−25, with a floor of zero). The ship flies automatically until the
first touch. No audio, plugins, external sprites or account are needed.

## Build on Linux

Use Flutter 3.50.3 stable (Dart 3.14.3), Flame 1.38.2 and a configured
x86Sim Darwin SDK and Swift toolchain as described in
[Building apps](../../../../docs/BUILDING-APPS.md). Put Flutter, x86sim,
Python 3, LLVM tools, rsync and zip on PATH. Set `FLUTTER` or `X86SIM`
to override either executable. Set `TMPDIR` to a writable scratch directory.
Run from this directory.

```sh
x86sim dev setup flutter  # once per Flutter revision, for release builds
OUT="$HOME/scratch/games/ipa" ./build.sh
OUT="$HOME/scratch/games/ipa" SIM=1 ./build.sh
```

The default output is an unsigned arm64 device release IPA, `flame.ipa`.
The optional simulator build is a debug/JIT `flame-sim.app.zip` containing
`Runner.app`. Both use `org.aurorasilicon.games.flame`. Wide gamut is
disabled to avoid BGRA10_XR drawables. Impeller stays on. The converter
warns that Flutter device builds may show a black screen on x86Sim.
Use the debug/JIT archive if the converted app does not display frames.

Check a release build with the following commands.

```sh
x86sim devapp inspect ~/scratch/games/ipa/flame.ipa
x86sim devapp convert ~/scratch/games/ipa/flame.ipa --work ~/scratch/games/conv/flame
```

## Measurements

After the first rendered frame the game emits `GAMESTAT ready`. Every
second of active play it logs a line like the following to the console and
appends it to `Documents/gamestats.txt` in the app sandbox.

```text
GAMESTAT name=flame t=1 frames=60 fps=60.00 p50_ms=16.67 p99_ms=16.67 max_ms=16.67
```

Intervals come from the Flame ticker before physics limits are applied.
Frame counts and nearest-rank percentiles cover the latest reporting window.
The 64 × 64 logical-pixel square is inset 16 from the safe area's top left.
It turns white while any pointer is pressed and black on release or cancellation.
Each press emits `GAMESTAT touch down`.

Run `flutter test` to check interval reporting, input and rendered marker pixels.
The original game and icon use the [MIT license](LICENSE). Flame is MIT
(Blue Fire), Flutter and Dart are BSD-3-Clause. Flutter bundles dependency
notices with the app.

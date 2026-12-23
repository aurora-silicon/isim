# 3D Metal conformance suite for native AGX

Each case is a small Metal scene: Metal source compiled with Apple's toolchain, the wire requests a
simulator connection would send (`LIB_NEW`, `FUNC_NEW`, `RPS_NEW`, `DSS_NEW`, `TEX_NEW`, `CB_COMMIT`, …)
and the exact pixels Metal must produce, computed on the host. `mtlvk selftest` with
`MTLVK_TEST_SUITE=<case.s3d>` (linux/mtlvk/src/conn/suite.rs) replays the stream through the same
handlers as the simulator, reads every checked texture or buffer back and compares it. A refused
request, a refused or skipped draw, a failed command buffer or any wrong pixel fails the case. Native
builds stop at the first refusal, so each case runs in its own process.

## Build the cases (x86_64 build host with the Metal toolchain)

```sh
# x86sim on PATH (or $S3D_X86SIM), with `x86sim dev setup metal --native` done
python3 -B build.py OUT                     # all families
python3 -B build.py OUT --family depth --only compare
python3 -B precheck.py OUT g15s g16g g17p g17s   # compile every pipeline with the native worker offline
```

There are two sets, with no name in both:

* `default`: the conformance families. The 633 cases M5 rows are compared by. Nothing is added to it or taken from it.
* `extended` (`--set extended`): later cases with exact results, for tile functions, bounding-box functions behind
  instances, the ETC2/EAC formats, occlusion queries, queue barriers, visible function tables, the pipelines of
  Safari's WebGL (`webgl_*`) and the samplers of Apple10 (`sampler_*`: an M5's; the hardware samplers of a G16
  have no reduction and those before it no LOD bias either, docs/METAL.md). **Every release build must pass both sets.** New cases go here.
  `queue_barrier_dispatches` holds an order that metal2vulkan promises and Metal does not (inside one encoder): whoever
  drops that order on purpose changes the case with it. `loads_first_use` holds another promise of metal2vulkan only: a
  new texture that is not from a heap reads 0 until something writes it.

```sh
python3 -B build.py --list --set extended   # the names; marks what no M5 has run in this form yet (build.UNRUN)
python3 -B build.py OUT --set extended
```

`sets/default.txt` and `sets/extended.txt` pin both by name, and test_suite_sets.py fails when a set and its file differ.
So a new extended case needs a line there, with `unrun` after the name until an M5 row has passed it with the bytes
this source builds. Bytes that change make it `unrun` again.

A scene that must be refused has the expected log line in `Case.refused`. build.py puts it in `OUT/refused/`, never in
`cases/`, where a refusal is a failure. So the extended set takes two commands on the Mac, and both must exit 0:
`./run.sh <chip>` and `./refused.sh <chip>`. The second passes a scene only if it was refused with that line and gave no answer.

A few extended cases are not for every chip. Their lines in `sets/extended.txt` say so: `not-g17s`, or `only-g17s`. A kit for a Mac
takes `build.py OUT --set extended --chip <chip>`, which leaves the others out (`--list` too). Without `--chip` all are built, and
build.py names them.

`OUT/cases/*.s3d` are the streams, `OUT/manifest.json` lists them. Compiled libraries are cached in
`~/.cache/isim/suite-metal` (override with `S3D_METAL_CACHE`). Never commit build output.
The tensor_ops cases (`cases/modern_tensor_ops.py`) include `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`,
which the toolchain does not carry. They compile against the iOS simulator SDK the native toolchain setup keeps in
`sdks/` (`make sdks`; this checkout's, else its main checkout's, or `$SDK_IOS`), or `$S3D_MPP_HEADERS` (a directory
holding `MetalPerformancePrimitives/`); build.py prints which. With none, those six builders are build errors.

## Run on an arm64 Apple GPU

Put `mtlvk` (built with `--features native-agx`), `mtlvk-plain` (no features), the per-chip
`libvulkan_aurora-<chip>.so` and `overlay-<chip>.json`, `oncc_client.py` (the compiler client), `run.sh` and
`cases/` in one directory with a `SHA256SUMS` and run `./run.sh <chip>` on a Mac whose
oncc server listens on `/var/tmp/isim-oncc/<chip>/compiler.sock` (or export `ISIM_AGX_SOCKET`). Without that
socket the native run is refused by name. It writes `out-<chip>/results.tsv`, one log per case in `out-<chip>/logs/` and
the read-back bytes in `out-<chip>/dumps/`. A case passes only if every check matches, mtlvk lowered
nothing and every vertex/fragment pair a render pipeline uses was imported direct to AGX (mtlvk reuses an
identical pipeline without a second import).

`./run.sh plain-<chip>` runs the same cases through the translation build (SPIR-V) on the same Borealis
driver, with no native compiler: a reference for the expectations. `./run.sh plain` uses the system
Vulkan driver instead.

`report.py` merges results from several GPUs with the compiler logs into a deduplicated failure list:

    python3 -B report.py KIT --run g16g=LOGS/out-g16g --run plain-g16g=LOGS/out-plain-g16g ... \
        [--run g16g=OTHER/out-g16g#REGEX] [--manifest OTHER_KIT] [--precheck OUT] [--apple OUT] \
        [--modern-precheck OUT] [--notes notes.md] -o FAILURES.md

Repeat `--run` for a GPU to merge runs of different kits (a later run's result for a case wins; `#REGEX`
takes only the matching cases from that run). `--manifest` adds cases that only another kit carries.

Offline checks before any GPU run: `precheck.py OUT CHIP... --worker PATH-%s` sends every render and compute
pipeline to a native compiler worker exactly as mtlvk would (and lists compute pipelines whose recipe holds fewer
threads than they request); `apple_precheck.py OUT CHIP...` builds every pipeline a modern case declares
(`.mtlp-json` and `.mtl4-json` scripts) with Apple's backend for each chip. Before a kit is sealed,
`contract.py WORKER CHIP... --driver KIT/libvulkan_aurora-%s.so` checks each chip's driver against the worker's
compute contract (`compute.CONTRACT`): it names every accept token the worker can need that a driver lacks, and
exits 1 if there is one.

## Writing a case

A family module `cases/<family>.py` exports `CASES`, a list of functions that each return a `case.Case`.

* Names: `<family>_<what>` in lower case. Shader entry points are written as `@FN@` and are renamed
  `s3d_<case>_vsN` / `_fsN`, so compiler logs map back to the case.
* One entry point per `function()` call: the simulator sends single-function libraries.
* Prefer exact cases. Unorm8 colours from {0, 0.2, 0.4, 0.6, 0.8, 1}; avoid values that round at .5.
  Put rectangle corners on integer pixel coordinates; pixel centres that fall exactly on a triangle
  edge are marked "don't care" by `ref.fill_tri`. Give a tolerance only where Metal leaves precision
  open (filtering, blending of non-exact values, sRGB, MSAA edges) and say why in the case's `about`.
* Keep each case to the feature it tests: base geometry is `VS_POS` (positions from buffer 0 by
  `vertex_id`) and `FS_CONST` (colour from fragment buffer 0). Vertex descriptors, setBytes,
  argument buffers, etc. are used only by the cases that test them, so one missing feature does not
  hide the others.
* `Case.check()` reads a whole texture level or slice back; `None` pixels are ignored. Add separate
  checks for parts with different tolerances.

# Apple-compiled shaders through Borealis

This private overlay builds a separate **native-only** `mtlvk`. It stops on
the first unimplemented Metal pipeline or refused draw. A missing, mismatched
or rejected shader cannot trigger a cached translation or a skipped draw.
The regular build refuses `ISIM_AGX_*` settings. Build the native feature only
in the patched checkout.

The iOS 27.3 (24C64) Home boot-and-drag capture has 53 render pipelines and
one compute pipeline. All 54 compiled offline for G15S, G16G, G17P and G17S.
The four private builds created all 53 captured graphics pipelines plus two
live-compiled variants without translation. Both directions of SiriBlur
passed pixel checks on each GPU.
Creation tests do not establish correct pixels for every draw. Later boots
requested more QuartzCore variants. Use the compiler worker below for
descriptors absent from the initial capture.

| Native wire test | What the pixel check exercises |
| --- | --- |
| SiriBlur | Two impulse images, 64×64 grid via dispatchThreadgroups and 63×63 dispatchThreads grid, one-pixel guard |
| QuartzCore `VfxU10/TimgXc_Isrc` | Two indexed draws, a texture-only rebind, transparent pixels and a scissor border |
| Home `Vfx/Xc` | Indexed vertices, half color and a separately rebound transform |
| RenderBox `plane__vertex/fca16feba4` | BGRA8, masked RG16Float and Stencil8 |
| RenderBox `plane__vertex/fca15dheba4` | RGBA16Float, masked RG16Float and Stencil8 |
| QuartzCore `read_surf_vert/attachment_clear_frag_lpf` | RGBA8 scissored clear, separate from the Home capture |

The native loader checks both library digests, function names and the
complete descriptor. Borealis checks the pair of GPU programs and their
device family. It bounds the indexed Vfx fetch and loads its matrix from
the bound GPU buffer at draw time. The plane vertex shader uses Apple's
constant program. The two stages read separate Metal buffer slots, even
when they share an allocation. The BGRA8 shader needs a relocated tile
store because Borealis orders the two attachments by alignment. The driver
checks the actual layout before each launch. Both plane tests verify the
masked target still contains its original clear color.

## Prepare the two builds

Use disposable checkouts. Set `src` to the absolute path of this directory.

* Apply `git apply "$src/borealis.patch"` in aurora-silicon/mesa at
  `2ae07c301d4fb0bcbe6fb9c9c335ead1b4bf4b86`. Build the Aurora Vulkan driver for arm64.
* From the simulator root, run
  `git -C external/metal2vulkan apply "$src/runtime.patch"` at submodule
  `0202d33c69822429e8a249cc6ff04270309cca0c`. Build
  `cargo build --locked --release --features native-agx --bin mtlvk --bin shaderprobe` in
  `linux/mtlvk` for arm64. Only the simulator path needs the runtime patch.

## Compile a local capture

Set `MTLVK_CAPTURE_PIPELINES` to a fresh, private, absolute directory when
collecting the inputs. Each pipeline gets a hex ID, one library per stage,
a text descriptor and, for graphics, a state file. Capture happens before
pipeline creation. A native-only run can only collect through its first
refusal. Use an existing complete capture for the workload. Check for any
capture errors in the log. Keep inputs and generated binaries local.

On the x86_64 Linux build host use the launcher with Darling and the
optional Metal tools. Choose `g15s` for M3 Pro, `g16g` for M4, `g17p` for
Neo or `g17s` for M5 Pro. `RT` points to the simulator runtime root.

```sh
x86sim dev setup metal --native
chip=g15s
ca="$RT/System/Library/Frameworks/QuartzCore.framework/default.metallib"
python3 "$src/sidecar.py" "$chip" "$ca" "$src/readclear.mtlp-json" readclear
python3 "$src/batch.py" "$chip" capture compiled --runtime
```

The legacy standalone export exits nonzero if even one captured pipeline cannot
be exported. For this capture it retains the three test pairs and lists
51 unavailable IDs in `compiled/report.json`. Without `--runtime` the
command only compiles and inspects. Use a new output path for each run.

The report records library digests, entry sizes, constant-program inputs,
uniform ranges, texture and sampler masks. Buffer offsets are bytes.
Uniform positions and lengths count 16-bit halves. The per-stage `.text`
preserves callable code at its original offsets. In particular, `Xgc` has
a helper between the constant program and main. Concatenating just
`.pre` and `.agx` would lose it. The metadata decoder does not authorize
execution. Run `python3 -B -m unittest discover` in this directory
for synthetic metadata and pixel protocol tests.

## Check fragment programs offline

Set `mesa` to the pinned Borealis source tree above. Adding `--mesa` to
`batch.py` uses its ISA tables to check the fragment instructions and
record the loader's complementary PIXREL in the report. This is a static
check of the instruction stream. The runtime still requires an audited
import for the exact pipeline.

```sh
python3 -B "$src/batch.py" "$chip" capture inspected --mesa "$mesa"
```

For the captured `Xgc`, this also writes `<chip>.fragment.body` alongside
the raw code. Borealis copies the main program to the start of its code
block. The tool moves the helper to a 64-byte boundary after main and
retargets all 12 calls. It decodes the result again and checks every
branch destination and each call's scheduling fields. To regenerate just
the body from existing output for pipeline 0x12, use a new output file.

```sh
python3 -B "$src/relocate.py" "$chip" "compiled/12/$chip.fragment.text" xgc.body --mesa "$mesa"
```

Xgc waits on classes 7 and 8 and releases 2, 1 and 12. Its loader releases
`0x2f0`. The shader and driver share a fixed entry offset for the constant
program, a verified stack layout, and separate Metal texture, sampler and
buffer tables. The generator reorders vertex outputs for mixed interpolation
and relocates fragment tile loads and stores for the actual attachment order.

## Generate the matching build inputs

The two patches contain empty tables for a build with no private inputs.
After applying them, generate both tables **before** building either binary.
Use the same capture, chip and compiler report for both. The generator uses
libblake3 and Python 3. Run the following from private scratch with
`sim` and `mesa` set to the absolute source trees. The IDs here belong
to the original 24C64 capture. Its three original imports use their
separate bounded paths, and 7b is SiriBlur. The other 50 use generated rows.

```sh
mkdir -m 700 kit
python3 -B "$src/recipes.py" "$chip" inspected capture kit --mesa "$mesa" \
    $(cd capture && printf '%s\n' *.state | cut -d. -f1 | grep -vxE 'b|136|176')
cp kit/hk_isim_generated.h "$mesa/src/aurora/vulkan/"
cp kit/recipes.rs "$sim/external/metal2vulkan/crates/metal2vulkan-runtime/src/render/agx/"
cp "inspected/7b/$chip.compute.text" "kit/$chip-7b.compute.text"
cp capture/7b-compute.metallib kit/
python3 -B "$src/render_set.py" capture kit/render.bin
```

Use `MTLVK_TEST_RENDER_SET=$PWD/render.bin ./mtlvk selftest` to create the
full graphics set through the wire handlers. Use
`MTLVK_TEST_SIRI=$PWD/7b-compute.metallib ./mtlvk selftest` for compute
dispatch and readback. The helper `check_home.sh` runs both in a kit with
a local SHA256SUMS manifest. Check the actual pixel reports as well as exit status.
For the separate textured draw test, run
`MTLVK_TEST_IMAGE=$PWD/capture ./mtlvk selftest` with the original
`17-vert.metallib` and `17-frag.metallib` in that directory.

## Compile previously unseen render pairs

The private build can synchronously invoke a trusted Apple compiler worker.
Set `ISIM_AGX_COMPILER` to an absolute executable path. It receives four
little-endian length-prefixed records on stdin and returns an AGX1 response
on stdout. Keep this channel private. It contains application libraries.
No executable host code is loaded from the response. The runtime binds the
response to the exact request by SHA-256 and the driver checks the chip,
recipe, both AGX program digests and the linked stage interface.

On an x86_64 build host with the Metal toolchain installed, the worker
command is as follows. Use a separate private cache per toolchain and
generator version. Only native compiler output is cached.

```sh
python3 -B "$src/worker.py" "$chip" --mesa "$mesa" --cache "$private/cache"
```

For a separate build host, run `bridge.py serve "$private/compiler.sock"`
followed by the worker command and its arguments. Forward that private
Unix socket to the arm64 test directory using SSH. Set `ISIM_AGX_SOCKET`
to the target socket and `ISIM_AGX_COMPILER` to the absolute path of the
executable `bridge.py` on the target. Stop the forwarding connection and
the bridge after the test. A missing worker or unsupported request ends
the run. The only admitted compute kernel is the captured SiriBlur.

To add a later capture to the offline set, use
`extend.py previous-capture new-capture delta`. Merge the files from
`delta` into a private copy of the previous capture, compile again with
`batch.py --mesa` and regenerate both tables. Numeric capture IDs can
change across boots. The merge compares full descriptors and library hashes.

## Run on arm64 Linux

In a private scratch directory place the executables, the matching
driver, the exported `compiled/<chip>-*` pairs and `compiled/inputs`
directory. Place the clear stages beside the pairs as
`<chip>-clear.vertex.agx` and `<chip>-clear.fragment.agx`. Set `chip`
and `ca` as above. Do not install this driver system-wide.

```sh
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"./libvulkan_aurora.so","api_version":"1.4.0"}}' > overlay.json
export VK_DRIVER_FILES="$PWD/overlay.json" VK_LOADER_LAYERS_DISABLE='~all~'
export ISIM_AGX_ICD="$PWD/libvulkan_aurora.so" ISIM_MTLVK_BIN="$PWD/mtlvk"
export ISIM_AGX_PREFIX="$PWD/$chip" MESA_SHADER_CACHE_DISABLE=true
export MTLVK_CACHE_ROOT="$PWD/cache" MTLVK_FAILED_DIR="$PWD/failed"
MTLVK_TEST_VFX="$PWD/inputs" ./mtlvk selftest
MTLVK_TEST_READCLEAR="$ca" ./mtlvk selftest
MTLVK_TEST_PLANE="$PWD/inputs" ./mtlvk selftest
MTLVK_TEST_PLANE="$PWD/inputs" MTLVK_PLANE_HALF=1 ./mtlvk selftest
```

Check for `direct AGX`, zero lowerings, and 4,096 correct pixels per
test. Repeat the Vfx test with the prefix set to a missing path. It
must exit nonzero and print `native AGX required`. Run
`tools/native/build.sh boot` from the simulator root with the same
absolute environment paths. Check the native log and shut down the
isolated device if the host refuses a pipeline.

## Standalone probes

Generate these on x86_64 in scratch, then copy the result directories to
the target.

```sh
for p in identity fullscreen color; do
  x86sim tool metal -target air64-apple-ios26.0-simulator -c "$src/$p.metal" -o "$p.air"
  x86sim tool metallib "$p.air" -o "$p.metallib"
  python3 "$src/sidecar.py" "$chip" "$p.metallib" "$src/$p.mtlp-json" "$p"
done
python3 - "$src/../shaders/probe_metallib.h" <<'PY'
from pathlib import Path
import re, sys
data = re.findall(r"0x([0-9a-fA-F]{2})", Path(sys.argv[1]).read_text())
Path("probe.metallib").write_bytes(bytes(int(x, 16) for x in data))
PY
python3 "$src/sidecar.py" "$chip" probe.metallib "$src/quad.mtlp-json" quad
```

In the arm64 overlay environment, run the following. Each replay consumes
the previous driver's export in a fresh process. Replay only your own
binaries on the same GPU and driver.

```sh
set -e
export MESA_SHADER_CACHE_DISABLE=true
./shaderprobe agx "$ISIM_AGX_ICD" "identity/$chip.compute.agx" identity.bin
./shaderprobe identity identity.bin
for p in fullscreen color quad readclear; do
  case $p in fullscreen) suffix=;; readclear) suffix=-clear;; *) suffix=-$p;; esac
  ./shaderprobe render"$suffix" "$ISIM_AGX_ICD" "$p/$chip.vertex.agx" "$p/$chip.fragment.agx"
  ./shaderprobe render-replay"$suffix" vertex.bin fragment.bin
done
```

Compute checks 4,096 indices and each graphics run checks all 12,288 pixels.
For a separate stock Vulkan baseline build `../shaders/native.comp` with
`glslangValidator --target-env vulkan1.2 -V` and run
`shaderprobe compile native.spv device.bin` followed by
`shaderprobe replay device.bin`. Stock shader objects accept the driver's
opaque binary format. The raw Metal import requires the private driver.

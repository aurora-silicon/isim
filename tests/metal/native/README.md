# Apple-compiled shaders through Borealis

This is a private test overlay. Two single-sample, unblended iOS 27.3
(24C64) pipelines can bypass SPIR-V in `mtlvk`. Home's `Vfx/Xc` uses indexed
vertices, a transform and BGRA8. QuartzCore's
`read_surf_vert/attachment_clear_frag_lpf` clears RGBA8. Other descriptors
use metal2vulkan. The standalone compute, solid, push-color and textured
quad probes exercise additional bindings outside the simulator.

The runtime matches both library digests, functions and the complete
descriptor. It tries the primary pipeline before committing to the native
path. Missing sidecars and refused imports fall back to translation.
The private driver checks the exact paired machine code for the GPU family
and provides the corresponding uniform, interpolation and attachment layout.
It bounds Vfx's indexed vertex fetch with an integer select after the vertex
ID read. The loader reads the matrix from the GPU buffer at draw time.
The Gen9 quad uses a single-slice 2D texture descriptor for Metal sampling.

## Prepare the two builds

Use disposable checkouts. Set `src` to the absolute path of this directory.

* Apply `git apply "$src/borealis.patch"` in aurora-silicon/mesa at
  `2ae07c301d4fb0bcbe6fb9c9c335ead1b4bf4b86`. Build the Aurora Vulkan driver for arm64.
* From the simulator root, run
  `git -C external/metal2vulkan apply "$src/runtime.patch"` at submodule
  `0202d33c69822429e8a249cc6ff04270309cca0c`. Build
  `cargo build --locked --release --bin mtlvk --bin shaderprobe` in
  `linux/mtlvk` for arm64. Only the simulator path needs the runtime patch.

## Generate local sidecars

In a private scratch directory, set `RT` to the runtime root.
For Home, first boot a Metal device with the new `mtlvk` and
`MTLVK_SAVE_VFX` set to an empty, absolute private directory. This saves
the two original, separate libraries when Home requests the pipeline.
Copy them into `inputs/` on the x86_64 Linux build host. Keep all
libraries, extracted code and binary exports local.

Use the launcher with Darling and the optional Metal tools. Choose
`g15s` for M3 Pro, `g16g` for M4, `g17p` for Neo or `g17s` for M5 Pro.

```sh
x86sim dev setup metal --native
chip=g16g
ca="$RT/System/Library/Frameworks/QuartzCore.framework/default.metallib"
python3 "$src/vfx.py" inputs vfx.metallib
python3 "$src/sidecar.py" "$chip" vfx.metallib "$src/vfx.mtlp-json" vfx
python3 "$src/sidecar.py" "$chip" "$ca" "$src/readclear.mtlp-json" readclear
```

`vfx.py` verifies and links the AIR from both libraries. The compiler uses
vertex binding 0 for the packed stream. The runtime maps Metal slots 1 and
2 to the stream and matrix. `sidecar.py` runs `applegpu-nt` for one pipeline,
checks the Mach-O sections and entry points, and writes stages and a manifest
into a new directory. Use `--metadata` to keep the raw per-stage metadata.
A shader requiring a nontrivial constant program is rejected.

## Run on arm64 Linux

Place the output directories, inputs, driver and executables together in
scratch. Use only this ICD, without layers or a system install. Use the
same chip and runtime as above.

```sh
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"./libvulkan_aurora.so","api_version":"1.4.0"}}' > overlay.json
export VK_DRIVER_FILES="$PWD/overlay.json" VK_LOADER_LAYERS_DISABLE='~all~'
export ISIM_AGX_ICD="$PWD/libvulkan_aurora.so" ISIM_MTLVK_BIN="$PWD/mtlvk"
export ISIM_AGX_VFX="$PWD/vfx/$chip" ISIM_AGX_READCLEAR="$PWD/readclear/$chip"
MTLVK_TEST_VFX="$PWD/inputs" ./mtlvk selftest
MTLVK_TEST_READCLEAR="$ca" ./mtlvk selftest
```

Check for `direct AGX`, `lowered 0` and 4,096 correct pixels per test.
Repeat with the relevant prefix unset to check translation. Boot with
`tools/native/build.sh boot` from the simulator root in the same environment.
Look for `direct AGX Vfx/Xc` in the mtlvk log. A native hit applies only to
that pipeline. Blending, specialization, different attachments and other
shader pairs still take the regular path.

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

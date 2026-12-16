# Run an Apple-compiled compute kernel through Vulkan

This experiment uses a private Borealis build and a single Metal kernel.
The simulator's normal graphics and compute pipelines are unchanged.

## Compile on x86_64 Linux

Use the launcher with Darling and its SDK setup. The native compiler adds
about 140 MiB to the optional Metal toolchain in build 27B47. Run in a scratch
directory with `src` pointing at this directory. Keep generated files there.

```sh
x86sim dev setup metal --native
chip=g16g
x86sim tool metal -target air64-apple-ios26.0-simulator -c "$src/identity.metal" -o identity.air
x86sim tool metallib identity.air -o identity.metallib
x86sim tool applegpu-nt -arch "applegpu_$chip" -platform_version macos 27.0 27.0 \
  -N "$src/identity.mtlp-json" identity.metallib -o identity.gpubin
python3 "$src/extract.py" "$chip" identity.gpubin "$chip.agx"
```

Use `g15s` for M3 Pro, `g16g` for M4, `g17p` for Neo and `g17s` for M5 Pro.
The extractor checks both Mach-O headers and locates `_agc.main` by symbol.
It omits the empty constant program. Other kernels may require that program,
resource tables, relocations and additional metadata.

## Run on arm64 Linux

Apply `git apply "$src/borealis.patch"` in a disposable aurora-silicon/mesa
checkout at `2ae07c301d4fb0bcbe6fb9c9c335ead1b4bf4b86`. Build the Aurora Vulkan
driver privately. Build `cargo build --locked --release --bin shaderprobe` in
`linux/mtlvk` for the target. Place the probe, the patched `libvulkan_aurora.so`
and the matching `.agx` in one scratch directory on the target. Run without
layers or a system install.

```sh
chip=g16g
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"./libvulkan_aurora.so","api_version":"1.4.0"}}' > overlay.json
export VK_DRIVER_FILES="$PWD/overlay.json" MESA_SHADER_CACHE_DISABLE=true VK_LOADER_LAYERS_DISABLE='~implicit~'
./shaderprobe agx "$PWD/libvulkan_aurora.so" "$chip.agx" identity.bin &&
  ./shaderprobe identity identity.bin
```

The private import accepts only the exact global-X read, 32-bit indexed store
and end sequence checked against Mesa's encoders for the active GPU. It feeds
the first eight push-constant bytes to uniform halves 0–3 and creates a
compute shader object with a 32×1×1 workgroup. Each process dispatches 128
groups and checks all 4,096 results against their indices. Neither needs SPIR-V.

[Vulkan shader object binaries](https://docs.vulkan.org/refpages/latest/refpages/source/VkShaderCodeTypeEXT.html)
are opaque and device-specific. The second process uses the driver's export
from the first. Only replay your own output on the same device and driver.
For a separate baseline on a stock driver with shader objects and buffer
device addresses, compile `../shaders/native.comp` with
`glslangValidator --target-env vulkan1.2 -V ../shaders/native.comp -o native.spv`, then use `shaderprobe compile
native.spv device.bin` and `shaderprobe replay device.bin`. That test uses
a different kernel and changes the seed between runs.

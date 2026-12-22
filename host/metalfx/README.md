# MetalFX for the iOS simulator

The iOS 27.3 simulator runtime has no MetalFX.framework, and Xcode's iPhoneSimulator.sdk has no MetalFX headers or
link stub. An app that uses MetalFX therefore stops at launch ("Library not loaded"). This directory has our own
MetalFX.framework for the arm64 iOS simulator. It is built on Linux and the launcher puts it into the apps that load
MetalFX.

* `MetalFX.m` is the framework: the public API in the iPhoneOS SDK's MetalFX headers.
* `mfx_kernels.metal` holds the compute kernels of the spatial scaler, the frame interpolator and the temporal
  denoised scaler. It is embedded in the framework as a C string and compiled at run time on the app's own device.
* `mfx_fsr2.metal` is the temporal scaler: a port of AMD FidelityFX Super Resolution 2.2.1's upscaler (MIT). It is
  embedded and compiled the same way.
* `build.sh` builds `arm64/MetalFX.framework` and `arm64/MetalFX.tbd`. They are build products and are not committed.
  `build/mac-build-arm64-shims.sh metalfx` runs it too.

No Apple code, network or weights is used: see Provenance below.

## API surface

The framework exports exactly the Objective-C classes and ivars of the iPhoneOS SDK's `MetalFX.tbd`: 18 classes and
7 ivars. `build.sh` compares the built exports with that list and fails if they differ. The two C++ functions in the
tbd, `runStandaloneNetwork*`, are Apple's network runner. We have no such thing, so they are not exported.

* Descriptors: `MTLFXSpatialScalerDescriptor`, `MTLFXTemporalScalerDescriptor`, `MTLFXFrameInterpolatorDescriptor`
  and `MTLFXTemporalDenoisedScalerDescriptor`, plus the `MFX*EffectDescriptor` aliases. Each has every property in
  the headers, with the documented defaults, and `copyWithZone:`.
  * `newSpatialScalerWithDevice:` and the other Metal 3 factories return the private `_MTLFX*` effect classes.
  * `newSpatialScalerWithDevice:compiler:` and the other Metal 4 factories return the `_MTL4FX*` classes.
  * The `supportsDevice:` and `supportsMetal4FX:` class methods are also there. The latter checks for
    `MTLGPUFamilyMetal4`.
  * `supportedInputContentMinScaleForDevice:` returns 1 and `supportedInputContentMaxScaleForDevice:` returns 3.
* The effects implement the `MTLFX*` and `MTL4FX*` protocols. Every property is stored as given.
  * The Metal 3 effects take `encodeToCommandBuffer:`.
  * The Metal 4 effects take `encodeToCommandBuffer:` with an `MTL4CommandBuffer`, and build their pipelines with the
    `MTL4Compiler` they were made with.
  * The Metal 4 classes are libsimshim's (`host/simshim/compat/simshim_mtl4*.m`). The framework looks them up with
    `NSClassFromString`, so it links nothing from libsimshim.

## Effects

Every effect is a few compute dispatches of our kernels.

* Each kernel is compiled alone: one entry point per library.
* Kernels are compiled with `MTLMathModeSafe` (no fast math: no reassociation and no approximate divide or square
  root; the compilers may still fuse a multiply and an add, which the references allow for).
* Each kernel reads and writes the app's textures directly. The effect's own textures are private: RGBA32Float,
  except the temporal scaler's, which use FSR 2's formats (see below).

| Effect | Kernels |
| --- | --- |
| Spatial scaler | `mfx_spatial_upscale` (edge-adaptive Lanczos-2, as in FSR 1.0's EASU) into an intermediate at output size, then `mfx_spatial_sharpen` (FSR 1.0's RCAS lobe, sharpness 0.5). `colorProcessingMode` HDR wraps both in a reversible tone map (Reinhard on the largest channel). Perceptual is treated like linear. |
| Temporal scaler | FSR 2.2.1's upscaler (`mfx_fsr2.metal`, below): the luminance pyramid and auto exposure, reconstruct and dilate, depth clip, lock, and accumulate with Lanczos reprojection. |
| Frame interpolator | `mfx_interpolate`: the frame halfway between the previous and the current one, each sampled along half the motion vector, then the UI composited (premultiplied; un-composited first if `uiTextureComposited`). Supported: jitter, distortion texture, `shouldResetHistory`. With `requiresPrevColorTexture` NO, the framework keeps its own copy of the previous colour. |
| Temporal denoised scaler | `mfx_denoise` at input resolution (albedo demodulation, a normal- and depth-weighted 5x5 filter narrowed by roughness, hit distance and the strength mask, remodulation, the transparency overlay), then `mfx_temporal` (`_cdepth` for a colour-format depth texture): jittered samples reconstructed at the output pixel, history reprojected by the depth-dilated motion vector, clamped to the samples' range and blended in an exposure-scaled tone map. The history is two RGBA32Float textures used in turn. `autoExposureEnabled` runs `mfx_auto_exposure` first (one threadgroup, mean luma). `jitterOffset` is read as for the temporal scaler. |

## Temporal scaler: FSR 2

`MTLFXTemporalScaler` and `MTL4FXTemporalScaler` run AMD FidelityFX Super Resolution 2.2.1's temporal upscaler
(GPUOpen-Effects/FidelityFX-FSR2 at `1680d1ed`). Each frame is FSR 2's passes, in FSR 2's order, in one compute
encoder:

1. `fsr2_pyramid`, once per level: the luminance pyramid. Level 4 (the input at 1/32) is the shading-change luma;
   the last level is the mean log luma, from which `autoExposureEnabled` takes FSR 2's exposure.
2. `fsr2_reconstruct` (`_cdepth` for a colour-format depth texture): the nearest depth and its motion vector,
   dilated, the previous frame's depth reconstructed by an atomic min (max when reversed) into a buffer, and the
   lock luma.
3. `fsr2_depth_clip`: disocclusion from the reconstructed depth, the prepared colour (exposed, YCoCg) and the
   dilated reactive mask.
4. `fsr2_lock`: new locks on thin features.
5. `fsr2_accumulate`: lock status, the 3x3 upsample with its rectification box, Lanczos reprojection of the history,
   luma instability, accumulation (tonemapped for float input), and the output.

The scaler's own textures are FSR 2's resources in FSR 2's formats, two of each history resource used in turn,
except the history colour: RGBA32Float instead of RGBA16Float. AGX narrows a float written to a half texture toward
zero, and in the history's feedback loop that would pull the colour down by up to a half step per frame; a 32-bit
store is exact. `fsr2_clear` clears them when the scaler is made and on a reset.

How MetalFX's inputs map onto FSR 2's:

| MetalFX | FSR 2 |
| --- | --- |
| `jitterOffsetX/Y`: where this frame's colour was sampled in each pixel (texel i at i + 1/2 + jitter) | `Jitter()` is minus that (FSR 2's jitter shifts the image) |
| `jitteredMotionVectorsEnabled` | jitter cancellation, with MetalFX's meaning: a jittered vector holds (x' - previous jitter) - (x - jitter), so the previous jitter minus this one, in input pixels, is added back for vectors at either resolution |
| `motionVectorScaleX/Y` | `MotionVectorScale()` = the MetalFX scale over the motion texture's size (FSR 2 takes UV) |
| `outputResolutionMotionVectorsEnabled` | `FFX_FSR2_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS` |
| `depthReversed` | `FFX_FSR2_ENABLE_DEPTH_INVERTED` |
| `reset` (and the first frame) | `reset`: `FrameIndex` 0, lock status, history and auto exposure cleared |
| `preExposure` | `PreExposure()`; the previous frame's value is `PreviousFramePreExposure()` |
| `exposureTexture` (R channel) | the exposure texture |
| `autoExposureEnabled` | `FFX_FSR2_ENABLE_AUTO_EXPOSURE` |
| `reactiveMaskTexture` (R channel) | the reactive mask |
| colour format RGBA16Float, RGBA32Float or RG11B10Float | `FFX_FSR2_ENABLE_HDR`: the accumulation is tonemapped |
| content sizes and offsets | the render size; reads are offset in each texture |

What FSR 2 needs and MetalFX does not give, and what this port assumes instead. Making a temporal scaler prints a
one-line note that says so (`MetalFX: temporal scaler WxH to WxH is FSR 2.2.1's upscaler; it assumes ...`):

* the camera: an infinite perspective projection, near plane 1, vertical field of view 90 degrees, one view-space
  unit a metre (FSR 2 uses it to turn depth into view-space depth for the disocclusion test);
* the frame time: 1/60 s (FSR 2 uses it to adapt the auto exposure from frame to frame);
* no RCAS: the accumulate pass writes the output unsharpened (`FFX_FSR2_OPTION_APPLY_SHARPENING` 0);
* no transparency-and-composition mask and no generated reactive mask: MetalFX has neither, and their terms drop out.

Where the port differs from FSR 2 (`mfx_fsr2.metal` lists the same):

* the luminance pyramid is one dispatch per level, each texel the mean of its 2x2 children in float32, instead of
  AMD's single-pass downsampler (`ffx_spd.h`, not used);
* bilinear samples are computed in the kernel (texel position uv * size - 0.5, clamped to the texture, then FSR 2's
  own lerps), and a load outside a texture returns 0, as in D3D;
* the history is reprojected with FSR 2's approximate Lanczos (`FFX_FSR2_OPTION_REPROJECT_USE_LANCZOS_TYPE` 2);
* the luma instability test keeps the 8-bit luma history as integer codes (FSR 2 compares k/255 differences in
  float with 1/255, a rounding tie whenever two codes differ by one);
* the history colour is RGBA32Float (above);
* every `ffxPow(x, y)` but `pow(2, x)` is written `exp2(y * log2(x))` (`fsr2_pow`; every call has x >= 0 and
  y > 0, where the two agree). It is kept because the reference bounds it: `fsr2_ref.py` bounds `exp2` and `log2`
  one call at a time, and has no bound for a general `pow`. (Apple's compiler lowers a general `pow` to a routine
  that reads a program-scope constant table; the int-3.5 native compute path takes that table, and older workers
  refused it.)

Accepted when the effect is made. Anything else is refused:

* Colour inputs (and the UI texture): RGBA8Unorm(_sRGB), BGRA8Unorm(_sRGB), RGB10A2Unorm, BGR10A2Unorm,
  RG11B10Float, RGBA16Unorm, RGBA16Float and RGBA32Float.
* Outputs: RGBA8Unorm, BGRA8Unorm, RGB10A2Unorm, RGBA16Float and RGBA32Float.
* Depth: Depth32Float or Depth16Unorm, or R32Float or R16Float holding depth.
* Motion: RG16Float, RG32Float, RGBA16Float or RGBA32Float.
* Masks (reactive, strength, roughness, hit distance): R8Unorm, R16Unorm, R16Float or R32Float.
* Temporal scale (output / input) from 1 to 3 on each axis. The spatial scaler takes any output that is at least as
  large as its input.
* The temporal scaler's input (and input content) is at least 32x32: FSR 2 takes its shading-change luma from the
  input at 1/32.

Accepted and stored, but with no effect on the output:

* `deltaTime`, `nearPlane`, `farPlane`, `fieldOfView` and `aspectRatio`.
* `worldToViewMatrix` and `viewToClipMatrix`.
* The `scaler` / `temporalScaler` of a frame interpolator.
* `requiresSynchronousInitialization`: pipelines are always built when the effect is made.

## Refusals

Whatever is not implemented is refused loudly, never approximated.

* **Making an effect** returns nil and prints `refused: MetalFX: <why>`. Causes:
  * a format outside the lists above, for example Depth32Float_Stencil8 or an sRGB output;
  * a zero size;
  * a temporal scaler input below 32x32 (`temporal scaler input WxH is smaller than 32x32 ...`); `supportsDevice:`
    still answers YES;
  * a scale out of range;
  * a kernel that does not compile;
  * a Metal 4 factory without a compiler.
* **An encode that can't run** prints `refused: MetalFX: <why>` once per reason and encodes nothing. Causes:
  * a missing texture;
  * a texture that is not 2D, has the wrong format, is too small or lacks usage;
  * a missing `prevColorTexture` while `requiresPrevColorTexture` is YES;
  * a temporal scaler's input content below 32x32.

  A Metal 4 command buffer is also refused (`x86sim_refuse:`), so its commit reports the error.

## How apps get it

Apps get it at install. The launcher's app converter does the work (`tools/launcher/core/src/flatmetal.rs`
`relink_metalfx`, called from `devapp.rs`). It handles each Mach-O that loads
`/System/Library/Frameworks/MetalFX.framework/MetalFX`, as follows:

* That load command is rewritten in place to `@rpath/MetalFX.framework/MetalFX`. This is the framework's install
  name. It is 32 characters, so it fits the same command size, and the ordinal is unchanged.
* An `LC_RPATH @loader_path/<path to the app's Frameworks/>` is added unless the Mach-O already has one.
* `MetalFX.framework` is copied into the app's `Frameworks/` before the app is re-signed. The framework comes from
  `host/metalfx/arm64/` or from `X86SIM_METALFX_FRAMEWORK`.

This applies to device builds and to simulator builds alike.

* `x86sim devapp inspect` shows `metalfx: true` for each Mach-O that loads MetalFX.
* With no framework, or with no header room for the rpath, the converter notes why; that app does not launch.
* Nothing in the runtime or on the device changes.

A simulator build needs a link stub. `build.sh` writes `arm64/MetalFX.tbd` (install name
`/System/Library/Frameworks/MetalFX.framework/MetalFX`, as in Apple's SDKs). `build.sh --sdk <iPhoneSimulator.sdk>`
copies the stub into a substitute SDK, which already has MetalFX's headers (`make sdks` links the macOS SDK's).

## Build

```sh
host/metalfx/build.sh [OUT_DIR] [--sdk SIMULATOR_SDK]
```

1. `MetalFX.m` is compiled for `arm64-apple-ios27.0` against Xcode's `iPhoneOS.sdk`. The simulator SDK has no MetalFX
   headers, and its MTL4 headers are empty.
2. The object's `LC_BUILD_VERSION` is retagged to the iOS simulator.
3. It is linked with ld64.lld against `iPhoneSimulator.sdk`, using `-undefined error`, so every import is checked
   against the simulator's own stubs.
4. `build.sh` checks the result:
   * the exports equal the tbd list;
   * there is no libsimshim dependency;
   * no MTL4 class is imported;
   * the platform is the iOS simulator.

Xcode comes from `XCODE_DEVELOPER`, by default xtool's `darwin.xtoolsdk`.

## Tests

* **suite3d cases**: `tests/metal/native/suite/cases/modern_metalfx.py`, in the `modern` family. They run the same
  kernel source, parameter blocks and texture indices as the framework, on each GPU. They are checked against an
  exact rational reference (`tests/metal/native/suite/metalfx_ref.py`). Outputs are quantized; a pixel inside the
  rounding margin of a step is not counted, up to 10% per check. A float the kernels write to a half-float texture
  rounds toward zero on AGX (native and plain alike), so for those stores the steps are the half values themselves;
  a value the GPU holds bit for bit (a texel passed on, a clamp to equal texel bounds) is checked as is.
* **FSR 2 suite3d cases**: `tests/metal/native/suite/cases/modern_metalfx_fsr2.py`, in the `modern` family:
  disocclusion, fast motion (output-resolution motion vectors), reactive mask with auto exposure, reset (reversed
  depth, a new scene on the fourth frame), and HDR (float colour, pre-exposure, an exposure texture). Each runs three
  frames (the reset four) of every pass and checks the reconstructed depth, the dilated depth and motion, the shading-change luma, the prepared
  colour, the dilated reactive mask, the new locks, the lock status and the output. The expected values come from
  `tests/metal/native/suite/fsr2_ref.py`, which follows `mfx_fsr2.metal` operation for operation in interval
  arithmetic (`fsr2_iv.py`): every value is an interval sure to hold what the GPU computes, under any FMA
  contraction and the precision `MTLMathModeSafe` allows (divide, sqrt, exp, exp2, log, log2 and `pow(2, x)` carry
  the larger of Metal's and Vulkan's ulp bounds). A texel whose interval narrows to one stored value is checked exactly; any other is a
  don't-care. A check fails if more than 1% of its texels are don't-cares. The lock luma and the luma history (and,
  with auto exposure, the prepared colour) can store either of two values in more than 1% of texels: they are
  measured, not checked. Each prints a measured line (pass, frame, count of total), and a case refuses to build if
  a count passes its fixed ceiling (`MEASURED_CEILING`: today's largest count and about a tenth more), so a change
  that widens them shows. The passes that read them are checked, and so is the GPU's auto exposure, against its
  interval.
* **CPU replay**: `tests/metal/native/test_metalfx.py` compiles `mfx_kernels.metal` and `mfx_fsr2.metal` as C++
  (`tests/metal/native/metalfx_host/`). It replays every case's commands on the CPU in float32, which checks the
  margins, the FSR 2 reference and the cases themselves without a GPU. It also checks the files' rules: one block per
  entry point, no swizzles, no fast math.
* **App**: `tests/apps/x86metalfx` is a device-built app that uses MetalFX through its public API: every effect,
  for Metal 3 and for Metal 4, on the suite cases' inputs (the temporal scaler: the FSR 2 disocclusion case's three
  frames). It compares each output with the references' expected values (generated at build time, not committed),
  prints `X86TEST x86metalfx ...` lines with checksums, and shows the
  outputs on screen. Its install conversion puts this framework in it. It runs like a game
  (`--games x86metalfx`).

## Provenance

* `MetalFX.m`, `build.sh`, `metalfx_ref.py`, `fsr2_iv.py` and the cases are our own code, but for the FSR 2 frame
  setup in `MetalFX.m` and `modern_metalfx_fsr2.py` (below). The API shape comes from the public SDK headers and the
  tbd export list. Nothing comes from Apple's MetalFX binary.
* `mfx_fsr2.metal` and `tests/metal/native/suite/fsr2_ref.py` are derived from AMD FidelityFX Super Resolution 2.2.1
  (MIT), GPUOpen-Effects/FidelityFX-FSR2 at `1680d1edd5c034f88ebbbb793d8b88f8842cf804`, `src/ffx-fsr2-api/`:
  `shaders/ffx_fsr2_common.h`, `ffx_fsr2_sample.h`, `ffx_fsr2_compute_luminance_pyramid.h`,
  `ffx_fsr2_reconstruct_dilated_velocity_and_previous_depth.h`, `ffx_fsr2_depth_clip.h`, `ffx_fsr2_lock.h`,
  `ffx_fsr2_postprocess_lock_status.h`, `ffx_fsr2_upsample.h`, `ffx_fsr2_reproject.h`, `ffx_fsr2_accumulate.h`, and
  the constants `ffx_fsr2.cpp` computes. Both carry those files' notice, and so does the copy embedded in the
  framework. The temporal scaler's frame setup in `MetalFX.m` (the jitter phase count, the device-to-view-depth
  factors, the frame index and reset, FSR 2's resources) and its repeat in `modern_metalfx_fsr2.py` follow
  `ffx_fsr2.cpp`, and both files carry its notice too (the same text). `ffx_spd.h` is not used. `NOTICE` lists them.
* `mfx_kernels.metal` is our own algorithms, with two published pieces of AMD FidelityFX Super Resolution 1.0 (MIT):
  * the polynomial Lanczos-2 approximation of EASU;
  * the RCAS sharpening lobe and limit.

  The file carries FSR 1.0's notice, and so does the copy embedded in the framework. `NOTICE` lists it.
* The denoiser's temporal pass and the interpolation, denoising and auto-exposure kernels of `mfx_kernels.metal` are
  entirely our own.

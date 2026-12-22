# mtl3-meshlod: Adjusting the level of detail using Metal mesh shaders (Metal 3)

Apple sample code, used as the Metal 3 fallback: we found no OSI-licensed iOS game built on Metal 3 features.

- Upstream: <https://developer.apple.com/documentation/metal/adjusting-the-level-of-detail-using-metal-mesh-shaders>
  (WWDC22 session 10162), the public download
  <https://docs-assets.developer.apple.com/published/d68116010a56/AdjustingTheLevelOfDetailUsingMetalMeshShaders.zip>
  (no sign-in), pinned by sha256 `81abacdb58ef860ca34c1df3ef425db699584797cff6ae81796f5638697ffe64`.
- License: the sample's `LICENSE.txt` (Apple's MIT-text sample code license) and, for metal-cpp, Apache 2.0
  (`ACKNOWLEDGEMENTS.txt`); both are copied into the app as `LICENSE-upstream` and `LICENSE-upstream-1`.
- Bundle id `org.aurorasilicon.games.mtl3meshlod`, display name "Mesh Shader LOD", portrait (upstream allows all
  four orientations).

## What we build

The C++ renderer (`Renderer/AAPLRenderer.cpp`, metal-cpp) and the Objective-C++ adapter
(`Adapter/AAPLRendererAdapter.mm`, no ARC, as upstream), built with the toolchain's clang (gnu++20); the shaders
(`Renderer/AAPLShaders.metal`: an object stage, three mesh stages for points, lines and triangles, a fragment
shader) compiled with the x86sim Metal toolchain (`-std=metal3.2`, air64-apple-ios26.0) into `default.metallib`.
The Objective-C app (`main.m`, app and scene delegates, `AAPLViewController.m`, the storyboard with its segmented
controls and slider) is replaced by `Game.swift`, which drives the adapter through a bridging header.

Patches:

- `0001-touch-marker.patch`: after its render pass the renderer blits the 64x64-point black or white touch marker
  into the drawable (the glue turns `framebufferOnly` off); the adapter gets `setMarkerX:y:size:white:`.
- `0002-depth-format.patch`: upstream mismatch fixed. Upstream gives the view a `Depth32Float_Stencil8`
  depth/stencil attachment while its mesh pipelines use `Depth16Unorm` and no stencil, which is invalid Metal (API
  validation aborts; without it the result is undefined). The view now uses `Depth16Unorm`, so pass and pipelines
  match (color `BGRA8Unorm`, 4x MSAA, as upstream).

## How it starts and plays

- As upstream, it needs `MTLGPUFamilyMac2` or `MTLGPUFamilyApple7`; otherwise the view stays red and it logs
  `GAMESTAT unsupported device=...`.
- It plays the demo sequence of the sample's macOS view controller by itself: rotation at Normal, the level of detail
  (high, medium, low) and topology (triangles, lines, points) step every 2 s, the camera drifts in and out
  (the slider's 0 to 0.9 range).
- A tap or A jumps to the next step; while a finger is down, its place across the screen sets the camera distance.
- Harness: GAMESTAT name `mtl3meshlod`.

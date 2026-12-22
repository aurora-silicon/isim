# Open-source games on Apple's frameworks

Real games written against SpriteKit, SceneKit and Metal by other people, built on Linux as iOS device IPAs and
converted for the simulator, next to our own samples in `../spritekit`, `../scenekit`, `../metal3`. Only our build
glue and small patches live here: each game is fetched at a pinned commit (or, for Apple sample code, a public
download pinned by its sha256) when it is built.

| corpus name | framework | upstream | license | orientation | bundle id | starts playing |
|---|---|---|---|---|---|---|
| `sk-asteroids` | SpriteKit | [Asteroids+](https://github.com/ChoiysApple/Asteroids-Plus) @ `24f40bbb` | MIT | landscape | `org.aurorasilicon.games.skasteroids` | yes: wave 1 at once, autopilot when idle |
| `scn-break3d` | SceneKit | [WSUBreak3D](https://github.com/erikbuck/WSUBreak3D) @ `4d966244` | BSD-3-Clause | landscape | `org.aurorasilicon.games.scnbreak3d` | yes: the ball drops at once, the paddle follows it when idle |
| `mtl3-meshlod` | Metal 3 (mesh shaders) | Apple sample code: [Adjusting the level of detail using Metal mesh shaders](https://developer.apple.com/documentation/metal/adjusting-the-level-of-detail-using-metal-mesh-shaders) | Apple sample license (MIT text) + metal-cpp Apache-2.0 | portrait | `org.aurorasilicon.games.mtl3meshlod` | yes: the sample's demo sequence |

Each title's README gives its pins, patches, controls and how it starts.

## Build

On x86_64 Linux, with the same tools as `../build.sh` (the xtool Darwin SDK in `~/isim-native/toolchain`, rcodesign in
`~/scratch/games/tools/bin`, an x86sim Metal toolchain in `~/scratch/games/metalc` for titles with
shaders, x86sim for `devapp inspect`):

```sh
ports/build.sh sk-asteroids            # -> ~/scratch/games/ipa/sk-asteroids.ipa
x86sim devapp convert ~/scratch/games/ipa/sk-asteroids.ipa   # a simulator app
```

`build.sh NAME` reads `NAME/port.sh`:

- fetches the upstream at its commit (`git fetch --depth 1` by id) or its archive (checked against its sha256),
  then applies `NAME/patches/*.patch`;
- compiles its Swift sources with `swiftc -target arm64-apple-ios27.0` as one module, together with
  `../common/GameKitHarness.swift`, `common/<Framework>Port.swift` and `NAME/*.swift`, and links with ld64.lld; C++
  and Objective-C++ sources go through the toolchain's clang, with an Objective-C bridging header for the glue;
- compiles `.metal` sources with the x86sim Metal toolchain (air64-apple-ios26.0 device triples only);
- copies resources raw (`.scn` scenes keep their folder), runs asset catalogs through the SDK's `actool`, copies the
  upstream license files into the bundle as `LICENSE-upstream*`;
- writes Info.plist (bundle id `org.aurorasilicon.games.<name without dashes>`, the title's orientation, the
  harness scene delegate), signs ad hoc and zips the IPA, then checks it with `x86sim devapp inspect`.

Nothing is cached; the build tree is a `mktemp` directory under `~/scratch/games` that is removed on exit.

## Harness glue

The upstream app entry (SwiftUI `App`, storyboard view controllers, `main.m`) is left out. `GameKitHarness.swift`
supplies the app and scene delegates and `PlayController` (GAMESTAT lines in `Documents/gamestats.txt`, `touch down`,
GameController A and the left stick). `common/` adapts it per framework:

- `SpriteKitPort.swift`: one `SKView`; its `shouldRenderAtTime` callback ticks the harness clock and keeps the 64x64
  marker on top of whatever scene the game presents (in the scene's coordinates, under its camera if it has one);
  touches are forwarded to that scene.
- `SceneKitPort.swift`: one `SCNView`; the glue becomes its renderer delegate and passes every callback on to the
  game's own delegate; the marker lives in the overlay SpriteKit scene; it reports the renderer API like
  `../scenekit`.
- `MetalPort.swift`: one `MTKView`; the port's renderer draws the game and the marker (`markerPixels`).

Each title's `Game.swift` starts the game past its menus, maps touch and the controller onto the game's own
controls and, when nobody touches it, keeps it playing.

## Not found or not buildable

- **RealityKit.** No OSI-licensed non-AR RealityKit game for iOS turned up on GitHub (the RealityKit games there are
  AR, or macOS/visionOS only). Apple's iOS RealityKit game samples, Pyro Panda ("Bringing your SceneKit projects to
  RealityKit", iOS 26) and BOT-anist (iOS 18), keep their scenes in Reality Composer Pro packages (`.rkassets`),
  which only Xcode's `realitytool` compiles, and the SDK has that only as a macOS binary. The remaining iOS
  sample, "Building an immersive experience with RealityKit", is an AR app that needs LiDAR scene understanding.
- **Metal 3 games.** No OSI-licensed iOS game on Metal 3 features exists that we could find; `mtl3-meshlod` is the
  Apple sample-code fallback (a public download, no sign-in).

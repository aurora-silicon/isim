# Godot 4 test titles (iOS device .ipa, built on Linux)

Official Godot demo projects, built as iOS **device** apps on x86_64 Linux and converted for the simulator by
`x86sim devapp convert`. No Mac, no Xcode build and no Apple account: the official Godot editor exports each demo as an
Xcode project, and `build.sh` links it with `ld64.lld` against the template's device `libgodot.a` and the Darwin SDK,
then packages, ad-hoc signs and zips it.

| IPA (`~/scratch/games/ipa/`) | demo | renderer | orientation | bundle id | starts playing |
|---|---|---|---|---|---|
| `godot-trucktown.ipa` | `3d/truck_town` | Mobile on Metal | landscape | `org.aurorasilicon.games.godottrucktown` | yes: autostart picks the mini van |
| `godot-trucktown-compat.ipa` | `3d/truck_town` | Compatibility (GLES3) | landscape | `org.aurorasilicon.games.godottrucktown-compat` | yes, as above |
| `godot-platformer.ipa` | `3d/platformer` | Mobile on Metal | landscape | `org.aurorasilicon.games.godotplatformer` | yes (no menu) |
| `godot-dodge.ipa` | `2d/dodge_the_creeps` | Mobile on Metal | portrait | `org.aurorasilicon.games.godotdodge` | yes: autostart presses Start, and again 2 s after each game over |
| `godot-lights.ipa` | `3d/lights_and_shadows` | Mobile on Metal | landscape | `org.aurorasilicon.games.godotlights` | yes (no menu) |
| `godot-particles.ipa` | `3d/particles` | Mobile on Metal | landscape | `org.aurorasilicon.games.godotparticles` | yes (no menu) |
| `godot-platformer2d.ipa` | `2d/platformer` | Mobile on Metal | landscape | `org.aurorasilicon.games.godotplatformer2d` | yes (no menu) |
| `godot-physics2d.ipa` | `2d/physics_platformer` | Mobile on Metal | landscape | `org.aurorasilicon.games.godotphysics2d` | yes (no menu) |
| `godot-bullets.ipa` | `2d/bullet_shower` | Mobile on Metal | landscape | `org.aurorasilicon.games.godotbullets` | yes (no menu): 500 bullets stream in at once |
| `godot-squash.ipa` | `3d/squash_the_creeps` | Mobile on Metal | landscape | `org.aurorasilicon.games.godotsquash` | yes (no menu); after a death the scene reloads 2 s after Retry shows |
| `godot-kinematic.ipa` | `3d/kinematic_character` | Mobile on Metal | landscape | `org.aurorasilicon.games.godotkinematic` | yes (no menu) |

The Metal builds set `rendering_device/driver.ios="metal"` and `rendering_device/fallback_to_opengl3=false`, so a Metal
failure shows instead of silently running GLES3; `-compat` is the fallback. Every app prints the renderer it actually
runs (`GAMESTAT renderer method=... driver=...`).

## Reproduce

On the build host (`pc`), from a clean state:

```sh
tests/apps/games/godot/build.sh              # every game
tests/apps/games/godot/build.sh trucktown    # one
```

What it does, per game:

1. **Engine** (once): `Godot_v4.7.2-stable_linux.x86_64.zip` and `Godot_v4.7.2-stable_export_templates.tpz` from
   `github.com/godotengine/godot/releases`, both checked against the release's `SHA512-SUMS.txt`; the editor runs
   self-contained (`._sc_`) from `~/scratch/games/godot/engine/4.7.2` with the template's `ios.zip`.
2. **Demos**: `godotengine/godot-demo-projects` at commit `64e8cd6dd1495acf1dfa1461d632b9b18abeab0e`.
3. **Project** (`~/scratch/games/godot/projects/<game>`): a copy of the demo, plus `gamestats.gd` as the autoload
   `GameStats`, `[audio] driver/driver="Dummy"`, the renderer settings, orientation, `window/stretch/aspect="expand"`,
   `emulate_mouse_from_touch`, ETC2/ASTC import, the `[gamestats]` settings (`patch_project.py`) and an iOS export
   preset (`application/export_project_only=true`, the bundle id).
4. **Smoke run** on Linux (headless, dummy renderer, 400 frames): `GAMESTAT ready` must appear and `gamestats.gd` must
   raise no error.
5. **Export**: `--headless --import`, then `--export-debug iOS` (Godot leaves the Xcode project; the .ipa step is
   macOS-only).
6. **Link**: `dummy.cpp` (the plugin hooks) with clang for `arm64-apple-ios15.0`, then `ld64.lld -arch arm64
   -platform_version ios 15.0 27.3` with `<App>.xcframework/ios-arm64/libgodot.a` (the debug template),
   `MoltenVK.xcframework/ios-arm64/libMoltenVK.a`, `-lc++ -lSystem`, `libclang_rt.ios.a` and the Swift library paths
   (`iPhoneOS.sdk/usr/lib/swift`, the toolchain's `usr/lib/swift/iphoneos`); the system frameworks and the Swift
   runtime come from the objects' autolink entries.
7. **Package** (`package_ipa.py`): `Payload/<App>.app` with the export's Info.plist (Xcode's build settings filled in;
   `UILaunchScreen` instead of the launch storyboard, which needs Apple's ibtool), the `.pck`, `PrivacyInfo.xcprivacy`,
   `en.lproj` and `Assets.car` (app icon, via the xtool SDK's actool).
8. **Sign and zip**: `rcodesign sign` (ad hoc, the export's empty entitlements), then `zip_payload.py`.
9. **Check**: `x86sim devapp inspect` and `x86sim devapp convert --work ~/scratch/games/conv/godot-<game>`.

Tools it uses (override with the environment variables at the top of `build.sh`): the Xcode 27.3 SDK and toolset in
`~/isim-native/toolchain/home/.config/xtool/darwin.xtoolsdk` (iPhoneOS.sdk, ld64.lld, actool, the toolchain's
`libclang_rt.ios.a` and Swift libraries), clang (`~/isim-native/toolchain/swift-6.4.3/usr/bin/clang++`), rcodesign
0.29.0 (`~/scratch/games/tools/bin/rcodesign`), x86sim, python3, curl, unzip, git. The editor runs with a private
HOME under `~/scratch/games/godot/home`.

## GameStats autoload (`gamestats.gd`)

- Every second: `GAMESTAT name=<game> t=<sec> frames=<total> fps=<f> p50_ms=<x> p99_ms=<y> max_ms=<z>` from the
  `_process` deltas of that second, printed and appended (flushed) to `user://gamestats.txt` (the app's Documents).
- `GAMESTAT ready` once the first frame is drawn, then `GAMESTAT renderer method=<m> driver=<d> adapter=<a>`.
- Touch-to-photon marker: a 64x64 px square 16 px from the top-left corner (CanvasLayer 128; sized in physical
  pixels through the window's stretch transform), black, white while a touch or joypad button 0 (A) is held; each
  press prints `GAMESTAT touch down`.
- Mutes every audio bus (on top of the Dummy audio driver).
- Settings (`[gamestats]` in project.godot): `name`; `autostart` (`NodePath:method` called after the first frame; an
  absolute path such as `/root/GameStats:reload_scene` works too); `autorestart_visible` (call `autorestart`, which
  defaults to `autostart`, when that control has been visible for 2 s); `touch_dirs` (a held touch presses these
  left,right,up,down actions toward the touch point from the screen center; an empty name leaves a direction unbound);
  `touch_tap` (a tap, released within 250 ms without moving, presses this action for 100 ms); `joy_drop_buttons`
  (joypad button indices removed from every action first); `joy_dirs` and `joy_a` (add the left stick + d-pad, or
  button A, to actions; `joy_dirs` takes empty names like `touch_dirs`).

## Input

- **Touch**: `emulate_mouse_from_touch` is on, so the menus and buttons take taps. truck_town, platformer and
  physics_platformer show their own on-screen controls on touch screens (physics2d: Left, Right, Jump, Fire). dodge
  steers with a held touch (`touch_dirs`: the player moves toward the touch point). lights and particles change test
  scenes with their on-screen Previous/Next buttons; dragging orbits the camera. 2d/platformer's own touch buttons sit
  below its 800x480 view, so platformer2d steers with a held touch (left/right, and jump while above the center) and
  shoots on a tap (`touch_tap`; the demo's mouse-click binding is for device 0 and misses emulated touches).
  bullet_shower's face follows a touch drag (the emulated mouse motion). squash and kinematic steer with a held touch
  (forward is up) and jump on a tap.
- **Game controller** (the standard extended gamepad): truck_town: left stick steers, right trigger accelerates, A
  boosts, B/X brake; platformer: left stick moves, A jumps; dodge: left stick and d-pad move; lights/particles: d-pad
  left/right through Godot's built-in `ui_left`/`ui_right` change the scene; platformer2d and physics2d: left stick and
  d-pad move, A jumps, X shoots (physics2d: Y spawns an enemy); squash: left stick and d-pad move, A jumps; kinematic:
  left stick and d-pad move, A jumps, X resets the cube. bullet_shower has no input actions (touch only).
  2d/platformer, 2d/physics_platformer and 3d/kinematic_character still carry Godot 3 joypad button numbers (Start 11
  and d-pad 12-15, which Godot 4 reads as d-pad up 11, d-pad down/left/right 12-14 and misc 15): `joy_drop_buttons`
  removes them and `joy_dirs` adds the real d-pad, so d-pad up no longer pauses platformer2d or quits kinematic.

## Licenses

- Godot engine and export templates: MIT (godotengine/godot).
- godot-demo-projects code: MIT (`LICENSE.godot-demo-projects.md` is copied into each project).
- Demo assets (credits in each demo's README and license files, kept in the projects): dodge_the_creeps art CC0
  (Kenney), music CC-BY 3.0 (HorrorPen), font SIL OFL 1.1, demo itself MIT (KidsCanCode); truck_town tree and lamp
  models CC-BY 4.0 (Ricardo Sanchez, RitiWox), icons CC0 (Kenney), ambient sounds from freesound.org (credited in its
  README); lights_and_shadows and particles checker texture CC0 (Kenney); platformer and physics_platformer music
  "Pompy" by Hubert Lamontagne (madbr), credited in their READMEs (no separate license; the repository is MIT);
  squash_the_creeps music CC-BY 3.0 (HorrorPen), font Montserrat SIL OFL 1.1 (`fonts/LICENSE.txt`); bullet_shower and
  kinematic_character have no separately credited assets (MIT with the repository). Nothing is audible in any build.

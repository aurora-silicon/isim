# Upstream Flame games

Three open-source Flame games from [flame-engine/flame](https://github.com/flame-engine/flame), built on Linux as
iOS device release IPAs for the games corpus. Flutter's Impeller renders them on Metal, like Comet Current
([../flame](../flame)). `build.sh` fetches each game's sources and art from the Flame repository at a pinned commit.
It adds this directory's entry point, pubspec, lock file and, for Ember Quest, a small patch. Nothing from upstream is
vendored here.

| corpus name | game | bundle id | orientation | starts playing |
|---|---|---|---|---|
| `flame-emberquest` | Ember Quest, a side-scrolling platformer | `org.aurorasilicon.games.flameemberquest` | landscape | The menu closes by itself. An autopilot runs the level. Game Over restarts by itself. |
| `flame-klondike` | Klondike solitaire | `org.aurorasilicon.games.flameklondike` | landscape | The deal starts at launch. An autoplay makes moves. Each deal ends with a new one. |
| `flame-rogueshooter` | Rogue Shooter, a vertical shooter | `org.aurorasilicon.games.flamerogueshooter` | portrait | Enemies spawn from the first frame. An autopilot flies the ship and fires. |

Autoplay drives a game only while nobody touches the screen. It takes over again three seconds after the last finger
lifts. None of the games has audio, plugins, network access or an account.

## Build on Linux

You need the same setup as Comet Current: Flutter 3.50.3 (Dart 3.14.3), Flame 1.38.2, and a configured x86Sim
Darwin SDK and Swift toolchain (see [Building apps](../../../../docs/BUILDING-APPS.md) and
[../flame/README.md](../flame/README.md)). You also need `rcodesign`, `git`, `patch`, `python3`, `unzip` and `zip`.
ImageMagick (`magick`) makes each game's icon from its own art. Without it, Flutter's template icon stays.
With Flutter, x86sim and the tools above on PATH, run the following.

```sh
cd <this checkout>/tests/apps/games/flame-upstream
./build.sh                    # all three: ~/scratch/games/ipa/flame-<game>.ipa
./build.sh klondike           # one game
```

`x86sim devapp convert` then makes a simulator app of an IPA, and `x86sim install` installs it.

For each game, `build.sh` does the following:

1. Fetches `flame-engine/flame` at `03ca24704cdbeb6f81141f1a676e849aeea65d14` (tag `flame-v1.38.2`) into
   `$WORK/flame`. The default `WORK` is `~/scratch/games/flame-upstream`.
2. Creates a Flutter iOS project (`flutter create --platforms ios`). It adds the game's `lib/` and `assets/`, our
   `main.dart`, `gamestats.dart` (as `lib/aurora_gamestats.dart`), `pubspec.yaml` and `pubspec.lock`, and the patch.
3. Sets these Info.plist keys: display name, orientation, `FLTEnableWideGamut` false (no BGRA10_XR drawables),
   status bar hidden and full screen.
4. Runs the game's widget tests (`flutter test`, `test/main_test.dart` with `harness_test_util.dart`).
5. Builds the release device app (`x86sim dev flutter build`, `BUNDLE_ID=org.aurorasilicon.games.flame<game>`).
   It signs the whole bundle ad hoc with `rcodesign`, then zips `flame-<game>.ipa` and checks it with
   `x86sim devapp inspect`.

`TEST=0` skips the tests, `CHECK=0` skips the inspect step and `KEEP=1` keeps `$WORK/build-<game>`.

## Harness hooks (`gamestats.dart`)

These hooks are the same as Comet Current's. They are added from outside each game, which is otherwise unchanged:

- `GAMESTAT ready` after the first frame drawn with the game's world loaded.
- Every second of play, a line like
  `GAMESTAT name=flame-klondike t=1 frames=60 fps=60.00 p50_ms=16.67 p99_ms=16.67 max_ms=16.67`.
  It uses the Flame ticker's intervals. The line is printed and appended to `Documents/gamestats.txt`.
- `GAMESTAT touch down` on every press.
- The 64 x 64 touch-to-photon marker, 16 points in from the safe area's top left. It is black, and white while any
  finger is down. It is a component at the game root with the camera's priority (the highest), added after the
  camera, so it draws last in the game's own frame.

`GameStatsShell` reads the pointers with a translucent `Listener` around the `GameWidget`, so the game still gets
every touch.

## Ember Quest

- Upstream: [`doc/tutorials/platformer/app`](https://github.com/flame-engine/flame/tree/03ca24704cdbeb6f81141f1a676e849aeea65d14/doc/tutorials/platformer/app),
  the Flame platformer tutorial. The tutorial's author drew the art for it (Ember is Flame's mascot).
- License: MIT (Blue Fire). The code and art are both in the Flame repository.
- Orientation: landscape. The tutorial builds its level up from the bottom of a desktop browser window, up to ten
  64 px rows. A phone in landscape is about 400 points tall and would cut off the upper rows. So the game is laid
  out 640 logical pixels tall and scaled to the screen (`GameStatsShell(height: 640)`). The marker stays 64 x 64
  screen points.
- Our patch (`emberquest/upstream.patch`) changes two things:
  - Gravity now applies per 1/60 s instead of per frame, so jumps are as high at 120 Hz as at 60 Hz.
  - The hearts move right, clear of the marker.
- Touch: the tutorial reads only the keyboard. Hold the left third of the screen to run left and the right third to
  run right. A press in the middle third, or a second finger anywhere, jumps. The keyboard still works.
- Start: the main menu closes one second after the first frame. Game Over presses Play Again after two seconds. The
  autopilot runs right. At edges, walls, water enemies and platforms within reach, it picks the jump that lands
  furthest ahead and clear of enemies, including how to steer in the air. It finds that jump by simulating Ember's
  own motion a few seconds ahead. In the host tests, each simulated minute scrolled for 38 to 46 s, with up to
  two Game Overs.

## Klondike

- Upstream: [`doc/tutorials/klondike/app`](https://github.com/flame-engine/flame/tree/03ca24704cdbeb6f81141f1a676e849aeea65d14/doc/tutorials/klondike/app),
  step 5, the finished game of the Flame Klondike tutorial. The tutorial's author drew the card art.
- License: MIT (Blue Fire). The code and art are both in the Flame repository.
- Patch: none. The build keeps `lib/step5` and replaces the tutorial's `main.dart`, which is a web page router over
  the steps. Without that router, the `web` dependency goes too.
- Orientation: landscape. The play area is 1.24:1 and fits the screen's height. This keeps the top-left marker clear
  of the stock pile.
- Touch: the tutorial's own controls. Drag cards between piles, tap a card to send it to its foundation and tap the
  stock to draw. The buttons along the top deal again, replay the deal, switch between draw 1 and draw 3, or play
  the win animation.
- Start: the deal animates at launch. The autoplay then makes one legal move every 0.7 s, in this order:
  - a card to its foundation;
  - a run that uncovers a face-down card, onto another tableau pile;
  - the waste card onto a tableau pile;
  - otherwise, a draw.

  A deal it cannot finish (a full pass through the stock without a move) and a won deal both end with the
  tutorial's win animation (52 cards fly) and a new deal.

## Rogue Shooter

- Upstream: [`examples/games/rogue_shooter`](https://github.com/flame-engine/flame/tree/03ca24704cdbeb6f81141f1a676e849aeea65d14/examples/games/rogue_shooter).
  It is a scrolling shooter that the Flame team uses to test the performance of many components and hitboxes.
  The art is in the same example.
- License: MIT (Blue Fire).
- Patch: none. Only `main.dart` is replaced.
- Orientation: portrait.
- Touch: the game's own controls. Drag anywhere to move the ship. It fires five bullets every 0.05 s while the drag
  lasts.
- Start: enemies arrive from the first frame, five every 0.05 s. The autopilot flies the ship along a figure eight in
  the lower part of the screen and keeps firing. The game draws its own update and render times, score and component
  count. Its batching toggle (key B) stays off, as upstream.

## Licenses

The games' code and art are MIT (Blue Fire, `LICENSE.flame` in each build tree). Flame is MIT, and Flutter and Dart
are BSD-3-Clause. Flutter bundles its dependency notices with each app. This directory's files are MIT.

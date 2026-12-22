# scn-break3d: WSUBreak3D (SceneKit)

- Upstream: <https://github.com/erikbuck/WSUBreak3D>, commit `4d966244e55eb22fddbec61d82ce870d759abb57` (Erik M.
  Buck, a Wright State University CS-3170 class demo of SceneKit, physics and very little code).
- License: BSD-3-Clause (`License.md`, copied into the app as `LICENSE-upstream`).
- Bundle id `org.aurorasilicon.games.scnbreak3d`, display name "WSUBreak3D", landscape (as upstream's Info.plist for
  iPhone).

## What we build

`Model/BreakScene.swift` (the game: an `SCNScene` subclass that is also the renderer and physics contact delegate)
and `art.scnassets/Break.scn`, copied raw: camera, lights, an `MDLSkyCubeTexture` sky, paddle, ball, edges and
bricks with their physics bodies. Upstream's `AppDelegate`, `GameViewController` and `Main.storyboard` (an
`SCNView`, a pan recognizer and a UIKit score label) are replaced by `Game.swift`. The Xcode template's `ship.scn`
and `texture.png`, which Break.scn does not use, are left out. No patches.

## How it starts and plays

- The ball drops as soon as the scene shows; bricks it hits disappear and score; a ball that falls past the
  paddle comes back at its spawn point (upstream rules).
- Upstream steers the paddle with a pan whose translation it clamps to +-180 points. Here the finger's place across
  the screen spans that range; the left stick moves the paddle; A serves a new ball.
- With no input for 2 s the paddle follows the ball, so the game plays by itself.
- The score is drawn in the view's overlay SpriteKit scene (upstream: a UIKit label); upstream's `showsStatistics`
  overlay is off.
- Harness: GAMESTAT name `scnbreak3d`, plus `GAMESTAT renderer api=... device=...` like `../../scenekit`.

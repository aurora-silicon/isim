# sk-asteroids: Asteroids+ (SpriteKit)

- Upstream: <https://github.com/ChoiysApple/Asteroids-Plus>, commit `24f40bbba48057650cc4b9103558df40530153a7`
  (Daegeon Choi, WWDC22 Swift Student Challenge).
- License: MIT (`LICENSE`, copied into the app as `LICENSE-upstream`). The ship, asteroids, bullets and explosions are
  `SKShapeNode`s drawn in code; the only images are the two power-up icons in its asset catalog (SVG).
- Bundle id `org.aurorasilicon.games.skasteroids`, display name "Asteroids+", landscape (as upstream).

## What we build

Upstream is a Swift Playgrounds app (`Asteroid.swiftpm`). We compile its `Data/`, `Helper/` and `Scene/` sources
and its `Assets.xcassets` (actool: the power-up icons and the app icon); `Base/MyApp.swift` and
`Base/ContentView.swift` (the SwiftUI entry) are replaced by `Game.swift`.

Patches:

- `0001-no-sound.patch`: removes the six `SKAction.playSoundFileNamed` calls; the `.wav` files are not bundled, so the
  game is silent.

## How it starts and plays

- It opens straight into wave 1 (`GameScene`, screen-sized, `.fill`, as upstream's `ContentView` sets it up),
  skipping the "Tap Anywhere to Start" title scene.
- Upstream controls: touching aims the ship at the finger, lifting it fires. GameController: the left stick aims,
  A fires where the ship points.
- With no touch or stick for 2 s, the ship aims at the nearest asteroid and fires whenever it is loaded; 3 s after
  a game over a new game starts. So it keeps playing (waves, splits, explosions) by itself.
- Harness: GAMESTAT name `skasteroids`; the 64x64 marker is a sprite on top of the current scene.

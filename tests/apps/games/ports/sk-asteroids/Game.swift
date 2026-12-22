import SpriteKit
import UIKit

// Asteroids+ starts in its first wave, past the title screen (upstream ContentView: a screen-sized scene, .fill).
// Upstream controls: touching aims the ship, lifting the finger fires. A fires where the ship points and the left
// stick aims. With no input for 2 s the ship aims at the nearest asteroid and fires when loaded, and 3 s after a
// game over the next game starts, so the game keeps playing by itself.
final class GameController: SpriteKitPlay {
    private var action = 0
    private var lastInput = 0.0
    private var restarting = false

    override var orientations: UIInterfaceOrientationMask { .landscape }

    override func firstScene(size: CGSize) -> SKScene {
        let scene = GameScene(size: size)
        scene.scaleMode = .fill
        return scene
    }

    override func step(_ input: GameInput, scene: SKScene) {
        guard let scene = scene as? GameScene else { return }
        let now = game.time
        if input.down || simd_length(input.stick) > 0.3 { lastInput = now }
        if scene.isGameOver {
            if !restarting && scene.systemTime - scene.timeOfGameOver > 3 {
                restarting = true
                DispatchQueue.main.async { [self] in
                    skView.presentScene(firstScene(size: scene.size), transition: .fade(withDuration: 0.5))
                    restarting = false
                }
            }
            return
        }
        guard let ship = scene.childNode(withName: kShipName) else { return }
        let pressed = input.action != action
        action = input.action
        if simd_length(input.stick) > 0.3 {
            let aim = CGPoint(x: ship.position.x + CGFloat(input.stick.x) * 200,
                              y: ship.position.y + CGFloat(input.stick.y) * 200)
            scene.orientShip(touchLocation: aim)
        }
        if pressed && input.button && input.finger == nil {
            let heading = ship.zRotation + .pi / 2
            scene.fireBullet(touchLocation: CGPoint(x: ship.position.x + cos(heading) * 100,
                                                   y: ship.position.y + sin(heading) * 100))
        }
        if now - lastInput > 2 {
            var target: CGPoint?
            var best = CGFloat.infinity
            scene.enumerateChildNodes(withName: kAsteroidName) { node, _ in
                let d = hypot(node.position.x - ship.position.x, node.position.y - ship.position.y)
                if d < best { best = d; target = node.position }
            }
            if let target {
                scene.orientShip(touchLocation: target)
                if scene.isLoaded { scene.fireBullet(touchLocation: target) }
            }
        }
    }
}

import SpriteKit
import UIKit

// Hosts an upstream SpriteKit game under GameKitHarness. One SKView shows whatever scene the game presents.
// Its render callback drives the harness clock (GAMESTAT fps, p50/p99) and keeps the 64x64 touch marker on top of
// the current scene. PlayController owns the touches (it logs "touch down") and hands them on to that scene.
class SpriteKitPlay: PlayController, SKViewDelegate {
    let skView = SKView()
    private let marker = SKSpriteNode(color: .black, size: CGSize(width: 64, height: 64))
    private var rendered = 0
    private var forwarding = false
    private var beginning = false

    var orientations: UIInterfaceOrientationMask { .portrait }
    override var supportedInterfaceOrientations: UIInterfaceOrientationMask { orientations }

    /// The scene to start with: the game itself, past any title screen.
    func firstScene(size: CGSize) -> SKScene { fatalError("port must provide a scene") }
    /// Once a frame, before the scene updates: scripted play, controller input.
    func step(_ input: GameInput, scene: SKScene) {}

    override func makeSurface(_ bounds: CGRect) -> UIView {
        skView.frame = bounds
        skView.preferredFramesPerSecond = 60
        skView.ignoresSiblingOrder = false
        skView.delegate = self
        marker.name = "gamekit.marker"
        marker.zPosition = 1_000_000
        marker.colorBlendFactor = 1
        skView.presentScene(firstScene(size: bounds.size))
        return skView
    }

    func view(_ view: SKView, shouldRenderAtTime time: TimeInterval) -> Bool {
        let input = game.frame()
        if let scene = view.scene {
            step(input, scene: scene)
            place(input, in: scene)
        }
        rendered += 1
        if rendered > 1 { game.drawn() }
        return true
    }

    private func place(_ input: GameInput, in scene: SKScene) {
        // The marker is 64x64 view points at the top-left, whatever the scene's scale mode or camera.
        let parent: SKNode = scene.camera ?? scene
        if marker.parent !== parent {
            marker.removeFromParent()
            parent.addChild(marker)
        }
        let r = input.marker
        let a = parent.convert(scene.convertPoint(fromView: CGPoint(x: r.minX, y: r.minY)), from: scene)
        let b = parent.convert(scene.convertPoint(fromView: CGPoint(x: r.maxX, y: r.maxY)), from: scene)
        marker.position = CGPoint(x: (a.x + b.x) / 2, y: (a.y + b.y) / 2)
        marker.size = CGSize(width: abs(b.x - a.x), height: abs(b.y - a.y))
        marker.color = input.down ? .white : .black
    }

    // A scene that does not handle a phase passes it up the responder chain, back to this controller: forward once.
    private func forward(_ send: (SKScene) -> Void) {
        guard !forwarding, let scene = skView.scene, !skView.isPaused else { return }
        forwarding = true
        send(scene)
        forwarding = false
    }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard !forwarding else { return }
        beginning = true   // PlayController.touchesBegan records the finger through touchesMoved
        super.touchesBegan(touches, with: event)
        beginning = false
        forward { $0.touchesBegan(touches, with: event) }
    }
    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard !forwarding else { return }
        super.touchesMoved(touches, with: event)
        if !beginning { forward { $0.touchesMoved(touches, with: event) } }
    }
    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard !forwarding else { return }
        super.touchesEnded(touches, with: event)
        forward { $0.touchesEnded(touches, with: event) }
    }
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard !forwarding else { return }
        super.touchesCancelled(touches, with: event)
        forward { $0.touchesCancelled(touches, with: event) }
    }
}

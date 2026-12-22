import SceneKit
import SpriteKit
import UIKit

// Hosts an upstream SceneKit game under GameKitHarness. One SCNView; this controller becomes its renderer delegate
// and hands every callback on to the delegate the game installed. updateAtTime ticks the harness clock (GAMESTAT
// fps, p50/p99) and runs the port's step; didRenderScene reports the renderer and "ready". The 64x64 touch marker
// lives in the view's overlay SpriteKit scene. SceneKit calls the delegate on its render thread.
class SceneKitPlay: PlayController, SCNSceneRendererDelegate {
    let scnView = SCNView(frame: .zero, options: nil)
    private(set) var hud = SKScene(size: CGSize(width: 64, height: 64))
    private let marker = SKSpriteNode(color: .black, size: CGSize(width: 64, height: 64))
    private var gameDelegate: SCNSceneRendererDelegate?
    private var reported = false

    var orientations: UIInterfaceOrientationMask { .portrait }
    override var supportedInterfaceOrientations: UIInterfaceOrientationMask { orientations }

    /// Give the view its scene (and its delegate, overlay, options) as the upstream view controller does.
    func setUp(_ view: SCNView) { fatalError("port must set up the view") }
    /// Once a frame on the render thread, before the game's own updateAtTime: touch, controller, scripted play.
    func step(_ input: GameInput) {}

    override func makeSurface(_ bounds: CGRect) -> UIView {
        scnView.frame = bounds
        scnView.preferredFramesPerSecond = 60
        hud = SKScene(size: bounds.size)
        hud.scaleMode = .resizeFill
        hud.backgroundColor = .clear
        scnView.overlaySKScene = hud
        setUp(scnView)
        if let overlay = scnView.overlaySKScene { hud = overlay } else { scnView.overlaySKScene = hud }
        marker.name = "gamekit.marker"
        marker.zPosition = 1_000_000
        marker.colorBlendFactor = 1
        hud.addChild(marker)
        gameDelegate = scnView.delegate
        scnView.delegate = self
        scnView.isPlaying = true
        return scnView
    }

    func renderer(_ renderer: SCNSceneRenderer, updateAtTime time: TimeInterval) {
        let input = game.frame()
        step(input)
        // Overlay scenes are not presented in a view: map view points to the overlay's size by hand.
        let sx = hud.size.width / max(1, input.size.width), sy = hud.size.height / max(1, input.size.height)
        let r = input.marker
        marker.position = CGPoint(x: r.midX * sx, y: (input.size.height - r.midY) * sy)
        marker.size = CGSize(width: r.width * sx, height: r.height * sy)
        marker.color = input.down ? .white : .black
        gameDelegate?.renderer?(renderer, updateAtTime: time)
    }

    func renderer(_ renderer: SCNSceneRenderer, didApplyAnimationsAtTime time: TimeInterval) {
        gameDelegate?.renderer?(renderer, didApplyAnimationsAtTime: time)
    }

    func renderer(_ renderer: SCNSceneRenderer, didSimulatePhysicsAtTime time: TimeInterval) {
        gameDelegate?.renderer?(renderer, didSimulatePhysicsAtTime: time)
    }

    func renderer(_ renderer: SCNSceneRenderer, didApplyConstraintsAtTime time: TimeInterval) {
        gameDelegate?.renderer?(renderer, didApplyConstraintsAtTime: time)
    }

    func renderer(_ renderer: SCNSceneRenderer, willRenderScene scene: SCNScene, atTime time: TimeInterval) {
        gameDelegate?.renderer?(renderer, willRenderScene: scene, atTime: time)
    }

    func renderer(_ renderer: SCNSceneRenderer, didRenderScene scene: SCNScene, atTime time: TimeInterval) {
        gameDelegate?.renderer?(renderer, didRenderScene: scene, atTime: time)
        if !reported {
            reported = true
            let api = renderer.renderingAPI == .metal ? "metal" : "opengles2"
            game.note("renderer api=\(api) device=\((renderer.device?.name ?? "none").replacingOccurrences(of: " ", with: "_"))")
        }
        game.drawn()
    }
}

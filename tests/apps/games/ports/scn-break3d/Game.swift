import ModelIO
import SceneKit
import SpriteKit
import UIKit

// WSUBreak3D: the ball drops as soon as the scene shows. Upstream steers the paddle with a pan whose translation it
// clamps to +-180 points; here the finger's place across the screen spans that range, the left stick moves the
// paddle and A serves a new ball. With no input for 2 s the paddle follows the ball, so the game plays by itself.
// The score, a UIKit label upstream, is drawn in the overlay scene.
final class GameController: SceneKitPlay {
    // Break.scn archives its sky as an MDLSkyCubeTexture: link ModelIO and load the class before unarchiving.
    private static let sky: AnyClass = MDLSkyCubeTexture.self
    private let breakout: BreakScene = {
        _ = GameController.sky
        return BreakScene(named: "art.scnassets/Break.scn")!
    }()
    private let score = SKLabelNode(fontNamed: "Menlo-Bold")
    private var pan: Float = 0
    private var action = 0
    private var lastInput = 0.0

    override var orientations: UIInterfaceOrientationMask { .landscape }

    override func setUp(_ view: SCNView) {
        breakout.setup()
        view.scene = breakout
        view.delegate = breakout
        score.fontSize = 20
        score.fontColor = .systemGreen
        score.horizontalAlignmentMode = .right
        score.verticalAlignmentMode = .center
        hud.addChild(score)
    }

    override func step(_ input: GameInput) {
        guard breakout.paddle != nil, let ball = breakout.ball else { return }
        let now = game.time
        if input.down || simd_length(input.stick) > 0.1 { lastInput = now }
        if let finger = input.finger {
            pan = Float(finger.x / max(1, input.size.width) - 0.5) * 360
        } else if simd_length(input.stick) > 0.1 {
            pan += input.stick.x * game.dt * 360
        } else if now - lastInput > 2 {
            pan = ball.presentation.position.x / 0.05
        }
        pan = min(180, max(-180, pan))
        breakout.movePaddle(translation: CGPoint(x: CGFloat(pan), y: 0))
        if input.action != action {
            action = input.action
            if input.button && input.finger == nil {
                ball.position = breakout.ballSpawnPosition
                ball.physicsBody?.velocity = SCNVector3Zero
            }
        }
        score.text = "SCORE \(breakout.score)"
        score.position = CGPoint(x: hud.size.width - 18, y: hud.size.height - input.marker.midY)
    }
}

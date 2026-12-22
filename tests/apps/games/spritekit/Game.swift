import SpriteKit
import UIKit

final class GameController: PlayController {
    override func makeSurface(_ bounds: CGRect) -> UIView {
        let view = SKView(frame: bounds)
        view.preferredFramesPerSecond = 60
        let scene = StarRun(size: bounds.size)
        scene.game = game
        scene.scaleMode = .resizeFill
        view.presentScene(scene)
        return view
    }
}

private func texture(_ rows: [String], _ palette: [UInt32]) -> SKTexture {
    var bytes = [UInt8]()
    for row in rows {
        for c in row {
            let rgba = palette[c.wholeNumberValue!]
            for shift in [24, 16, 8, 0] { bytes.append(UInt8(truncatingIfNeeded: rgba >> shift)) }
        }
    }
    let width = rows[0].count
    let image = CGImage(width: width, height: rows.count, bitsPerComponent: 8, bitsPerPixel: 32,
                        bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                        provider: CGDataProvider(data: Data(bytes) as CFData)!, decode: nil,
                        shouldInterpolate: false, intent: .defaultIntent)!
    let result = SKTexture(cgImage: image)
    result.filteringMode = .nearest
    return result
}

final class StarRun: SKScene, SKPhysicsContactDelegate {
    var game: Harness!
    private let ship = SKSpriteNode()
    private let marker = SKSpriteNode(color: .black, size: CGSize(width: 64, height: 64))
    private let score = SKLabelNode(fontNamed: "Menlo-Bold")
    private var points = 0 { didSet { score.text = String(format: "ORBIT  %06d", points) } }
    private var stars = [(SKSpriteNode, CGFloat, CGFloat)]()
    private var drones = [SKSpriteNode]()
    private var cleared = [Int: Int]()
    private var action = 0
    private var lastShot = -1.0
    private var shieldUntil = 0.0
    private let bolt = texture(["010", "121", "121", "121", "010"], [0, 0x42f5faff, 0xffffffff])

    override func didMove(to view: SKView) {
        backgroundColor = UIColor(red: 0.025, green: 0.043, blue: 0.13, alpha: 1)
        physicsWorld.gravity = .zero
        physicsWorld.contactDelegate = self
        var seed = Seed()
        for i in 0..<128 {
            let r = CGFloat(1 + i % 3)
            let star = SKSpriteNode(color: .cyan, size: CGSize(width: r, height: r * r))
            star.alpha = 0.15 + 0.16 * r
            star.position.x = CGFloat(seed.unit()) * size.width
            stars.append((star, CGFloat(seed.unit()), 24 + r * 33))
            addChild(star)
        }
        let enemy = texture(["00100000100", "00010001000", "00111111100", "01122222110",
                             "11322322311", "11222222211", "10111111101", "00100000100"],
                            [0, 0xf45179ff, 0xffab63ff, 0x241443ff])
        for _ in 0..<30 {
            let node = SKSpriteNode(texture: enemy, size: CGSize(width: 33, height: 24))
            node.zPosition = 2
            node.physicsBody = body(node.size, 2, 1 | 4)
            addChild(node)
            drones.append(node)
        }
        ship.texture = texture(["00000100000", "00001210000", "00001210000", "00012321000",
                                "01012321010", "01112221110", "11222222211", "12011311021",
                                "10030003001"], [0, 0x54efffff, 0xe5fffaff, 0x6776ffff])
        ship.size = CGSize(width: 44, height: 36)
        ship.position.x = size.width / 2
        ship.zPosition = 5
        ship.physicsBody = body(CGSize(width: 28, height: 25), 4, 2)
        addChild(ship)
        let exhaust = SKEmitterNode()
        exhaust.particleTexture = bolt
        exhaust.particleSize = CGSize(width: 7, height: 13)
        exhaust.particleBirthRate = 45
        exhaust.particleLifetime = 0.32
        exhaust.particleSpeed = 112
        exhaust.emissionAngle = -.pi / 2
        exhaust.particleAlphaSpeed = -3
        exhaust.particleBlendMode = .add
        exhaust.position.y = -16
        exhaust.targetNode = self
        ship.addChild(exhaust)
        marker.zPosition = 100
        addChild(marker)
        points = 0
        score.horizontalAlignmentMode = .right
        score.verticalAlignmentMode = .center
        score.fontSize = 20
        score.zPosition = 99
        addChild(score)
    }

    private func body(_ size: CGSize, _ category: UInt32, _ contacts: UInt32) -> SKPhysicsBody {
        let body = SKPhysicsBody(rectangleOf: size)
        body.categoryBitMask = category
        body.contactTestBitMask = contacts
        body.collisionBitMask = 0
        body.isDynamic = category != 2
        body.linearDamping = 0
        return body
    }

    override func update(_ currentTime: TimeInterval) {
        let input = game.frame()
        let t = CGFloat(game.time)
        marker.position = CGPoint(x: input.marker.midX, y: size.height - input.marker.midY)
        marker.color = input.down ? .white : .black
        score.position = CGPoint(x: size.width - 18, y: marker.position.y)
        for (star, phase, speed) in stars {
            star.position.y = size.height - (phase * size.height + t * speed).truncatingRemainder(dividingBy: size.height)
        }
        let top = size.height - input.safe.top - 100
        for (i, drone) in drones.enumerated() {
            let travel = t * 48 + CGFloat(i / 6) * (top + 25) / 5
            let cycle = Int(travel / (top + 25))
            drone.position.y = top - travel.truncatingRemainder(dividingBy: top + 25)
            drone.position.x = (CGFloat(i % 6) + 0.5) * size.width / 6 + 9 * sin(t * 2 + CGFloat(i / 6))
            drone.isHidden = cleared[i] == cycle
            drone.physicsBody?.categoryBitMask = drone.isHidden ? 0 : 2
            drone.userData = ["cycle": cycle]
        }
        let x = input.finger?.x ?? (ship.position.x + CGFloat(input.stick.x * game.dt * 340))
        ship.position = CGPoint(x: min(size.width - 24, max(24, x)), y: input.safe.bottom + 58)
        ship.alpha = game.time < shieldUntil ? 0.45 : 1
        if action != input.action || (input.down && game.time - lastShot > 0.17) {
            action = input.action
            lastShot = game.time
            let shot = SKSpriteNode(texture: bolt, size: CGSize(width: 9, height: 18))
            shot.position = CGPoint(x: ship.position.x, y: ship.position.y + 25)
            shot.zPosition = 3
            shot.physicsBody = body(shot.size, 1, 2)
            shot.physicsBody?.usesPreciseCollisionDetection = true
            addChild(shot)
            shot.physicsBody?.velocity = CGVector(dx: 0, dy: 620)
            shot.run(.sequence([.wait(forDuration: Double(size.height / 620)), .removeFromParent()]))
        }
    }

    func didBegin(_ contact: SKPhysicsContact) {
        let a = contact.bodyA, b = contact.bodyB
        let (enemy, hit) = a.categoryBitMask == 2 ? (a, b) : (b, a)
        guard let node = enemy.node as? SKSpriteNode, !node.isHidden,
              let i = drones.firstIndex(of: node), let other = hit.node, other.parent != nil else { return }
        if other === ship {
            guard game.time >= shieldUntil else { return }
            shieldUntil = game.time + 1
            points = max(0, points - 25)
        } else {
            other.removeFromParent()
            points += 100
        }
        cleared[i] = node.userData?["cycle"] as? Int
        node.isHidden = true
    }

    override func didFinishUpdate() { game.drawn() }
}

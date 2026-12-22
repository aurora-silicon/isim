import UIKit
import SceneKit
import SpriteKit

final class GameController: PlayController {
    private var course: Course?

    override func makeSurface(_ bounds: CGRect) -> UIView {
        let view = SCNView(frame: bounds, options: nil)
        view.antialiasingMode = .multisampling4X
        view.preferredFramesPerSecond = 60
        let course = Course(game, bounds.size)
        self.course = course
        view.scene = course.scene
        view.pointOfView = course.camera
        view.overlaySKScene = course.hud
        view.delegate = course
        view.isPlaying = true
        return view
    }
}

private final class Course: NSObject, SCNSceneRendererDelegate {
    let game: Harness
    let scene = SCNScene()
    let camera = SCNNode()
    let hud: SKScene
    private let marker = SKSpriteNode(color: .black, size: CGSize(width: 64, height: 64))
    private let counter = SKLabelNode(fontNamed: "Menlo-Bold")
    private let player = SCNNode()
    private var rows = [SCNNode]()
    private var rings = [(row: Int, node: SCNNode)]()
    private var steering: Float = 0
    private var distance: Float = 0
    private var score = 0
    private var action = 0
    private var boostEnd = 0.0

    private static func material(_ color: UIColor, metal: CGFloat = 0.2, glow: CGFloat = 0) -> SCNMaterial {
        let m = SCNMaterial()
        m.lightingModel = .physicallyBased
        m.diffuse.contents = color
        m.metalness.contents = metal
        m.roughness.contents = 0.36
        m.emission.contents = color
        m.emission.intensity = glow
        return m
    }

    private static func block(_ w: CGFloat, _ h: CGFloat, _ l: CGFloat, _ material: SCNMaterial) -> SCNBox {
        let box = SCNBox(width: w, height: h, length: l, chamferRadius: 0.045)
        box.chamferSegmentCount = 1
        box.materials = [material]
        return box
    }

    @discardableResult
    private func place(_ geometry: SCNGeometry, on parent: SCNNode, _ x: Float, _ y: Float, _ z: Float) -> SCNNode {
        let n = SCNNode(geometry: geometry)
        n.position = SCNVector3(x, y, z)
        parent.addChildNode(n)
        return n
    }

    init(_ game: Harness, _ size: CGSize) {
        self.game = game
        hud = SKScene(size: size)
        super.init()
        hud.scaleMode = .resizeFill
        hud.backgroundColor = .clear
        hud.addChild(marker)
        counter.horizontalAlignmentMode = .right
        counter.verticalAlignmentMode = .center
        counter.fontSize = 21
        counter.fontColor = UIColor(red: 0.11, green: 0.05, blue: 0.24, alpha: 1)
        hud.addChild(counter)

        let sky = UIColor(red: 0.99, green: 0.69, blue: 0.51, alpha: 1)
        let size = CGSize(width: 8, height: 512)
        scene.background.contents = UIGraphicsImageRenderer(size: size).image { renderer in
            let colors = [UIColor(red: 0.32, green: 0.46, blue: 0.86, alpha: 1).cgColor, sky.cgColor]
            let ramp = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(),
                                  colors: colors as CFArray, locations: nil)!
            renderer.cgContext.drawLinearGradient(ramp, start: .zero, end: CGPoint(x: 0, y: 230),
                                                   options: .drawsAfterEndLocation)
        }
        scene.fogColor = sky
        scene.fogStartDistance = 22
        scene.fogEndDistance = 69

        let root = scene.rootNode
        let sun = SCNNode()
        let light = SCNLight()
        light.type = .directional
        light.intensity = 1550
        light.castsShadow = true
        light.orthographicScale = 24
        light.shadowMapSize = CGSize(width: 1024, height: 1024)
        light.shadowRadius = 3
        light.shadowColor = UIColor(white: 0, alpha: 0.56)
        sun.light = light
        sun.position = SCNVector3(-10, 18, 4)
        sun.look(at: SCNVector3(0, 0, -9))
        root.addChildNode(sun)
        let ambient = SCNNode()
        ambient.light = SCNLight()
        ambient.light!.type = .ambient
        ambient.light!.intensity = 480
        root.addChildNode(ambient)
        camera.camera = SCNCamera()
        camera.camera!.fieldOfView = 68
        camera.camera!.zNear = 0.1
        camera.camera!.zFar = 85
        root.addChildNode(camera)

        let deck = Self.block(7.6, 0.28, 1.99, Self.material(UIColor(red: 0.23, green: 0.21, blue: 0.34, alpha: 1)))
        let rail = Self.block(0.12, 0.22, 2, Self.material(.cyan, glow: 0.55))
        let dash = Self.block(0.09, 0.05, 0.92, Self.material(.white))
        let tower = Self.block(1.7, 1, 1.8, Self.material(UIColor(red: 0.77, green: 0.32, blue: 0.35, alpha: 1)))
        let cap = Self.block(1.85, 0.24, 1.91, Self.material(.orange, glow: 0.25))
        let ring = SCNTorus(ringRadius: 1.06, pipeRadius: 0.12)
        ring.materials = [Self.material(.yellow, metal: 0.45, glow: 0.65)]
        var seed = Seed()
        for i in 0..<40 {
            let row = SCNNode()
            root.addChildNode(row)
            rows.append(row)
            place(deck, on: row, 0, -0.14, 0)
            for side: Float in [-1, 1] {
                place(rail, on: row, 3.73 * side, 0.1, 0)
                place(dash, on: row, 1.23 * side, 0.02, 0)
                let h = seed.unit() * 6 + 0.35
                let x = side * (5 + seed.unit() * 2)
                place(tower, on: row, x, h / 2, 0).scale.y = h
                place(cap, on: row, x, h, 0)
            }
            if i % 5 == 2 {
                let gate = place(ring, on: row, Float((i / 5) % 3 - 1) * 2.32, 1.17, 0)
                gate.eulerAngles.x = .pi / 2
                rings.append((i, gate))
            }
        }

        root.addChildNode(player)
        let hull = SCNSphere(radius: 0.62)
        hull.materials = [Self.material(.systemTeal, metal: 0.45, glow: 0.1)]
        place(hull, on: player, 0, 0, 0).scale = SCNVector3(0.86, 0.63, 1.75)
        let fin = Self.block(0.62, 0.13, 1.12, Self.material(.white))
        let engine = Self.block(0.38, 0.26, 0.31, Self.material(.cyan, glow: 1))
        for side: Float in [-1, 1] {
            place(fin, on: player, side * 0.62, -0.05, 0.24).eulerAngles.y = -side * 0.29
            place(engine, on: player, side * 0.48, 0, 0.82)
        }
    }

    func renderer(_ renderer: SCNSceneRenderer, updateAtTime time: TimeInterval) {
        let input = game.frame()
        let dt = game.dt
        if input.action != action {
            action = input.action
            boostEnd = game.time + 0.72
        }
        let boosted = game.time < boostEnd
        distance += dt * (boosted ? 17 : 9)
        let previous = steering
        if let touch = input.finger {
            steering = Float(touch.x / input.size.width - 0.5) * 6.8
        } else {
            steering += input.stick.x * dt * 6.8
        }
        steering = min(2.84, max(-2.84, steering))
        for (index, row) in rows.enumerated() {
            let z = (distance + Float(index * 2)).truncatingRemainder(dividingBy: 80) - 72
            row.position.z = z
        }
        for (index, ring) in rings {
            let z = rows[index].position.z
            if z < -4 { ring.isHidden = false }
            if abs(z) < 0.58 && !ring.isHidden && abs(ring.position.x - steering) < 0.95 {
                score += boosted ? 2 : 1
                ring.isHidden = true
            }
        }
        player.position = SCNVector3(steering, 1.09 + 0.11 * sin(Float(game.time * 4)), 0)
        player.eulerAngles.z = max(-0.4, min(0.4, (previous - steering) * 3))
        camera.position = SCNVector3(steering * 0.76, 3.4, boosted ? 5.85 : 5.3)
        camera.look(at: SCNVector3(steering * 0.66, 0.82, -4.2))
        marker.position = CGPoint(x: input.marker.midX, y: input.size.height - input.marker.midY)
        marker.color = input.down ? .white : .black
        counter.position = CGPoint(x: input.size.width - 17, y: marker.position.y)
        counter.text = String(format: "GATES  %04d", score)
    }

    private var reported = false

    func renderer(_ renderer: SCNSceneRenderer, didRenderScene scene: SCNScene, atTime time: TimeInterval) {
        if !reported {
            reported = true
            let api = renderer.renderingAPI == .metal ? "metal" : "opengles2"
            game.note("renderer api=\(api) device=\((renderer.device?.name ?? "none").replacingOccurrences(of: " ", with: "_"))")
        }
        game.drawn()
    }
}

import Combine
import RealityKit
import UIKit

// Catch the tumbling gems. Press A or tap to widen the catcher briefly.
final class GameController: PlayController {
    private let world = AnchorEntity(world: .zero)
    private let paddle = ModelEntity()
    private var gems = [(ModelEntity, Float, Float)]()
    private var subscription: Cancellable?
    private var x: Float = 0
    private var action = 0
    private var wideUntil = -1.0
    private let marker = ModelEntity()
    private let black = UnlitMaterial(color: .black, applyPostProcessToneMap: false)
    private let white = UnlitMaterial(color: .white, applyPostProcessToneMap: false)
    private var isWhite = false

    private func material(_ color: UIColor) -> PhysicallyBasedMaterial {
        var m = PhysicallyBasedMaterial()
        m.baseColor.tint = color
        m.roughness = 0.24
        m.metallic = 0.34
        return m
    }

    override func makeSurface(_ bounds: CGRect) -> UIView {
        let view = ARView(frame: bounds, cameraMode: .nonAR, automaticallyConfigureSession: false)
        view.renderOptions.insert([.disableMotionBlur, .disableHDR])
        view.environment.background = .color(UIColor(red: 0.08, green: 0.045, blue: 0.18, alpha: 1))
        let camera = PerspectiveCamera()
        camera.camera = PerspectiveCameraComponent(near: 0.05, far: 40, fieldOfViewInDegrees: 60,
                                                   fieldOfViewOrientation: .vertical)
        camera.position = [0, 0, 8]
        world.addChild(camera)
        let sun = DirectionalLight()
        sun.light.intensity = 2900
        sun.look(at: .zero, from: [-3, 5, 6], relativeTo: nil)
        world.addChild(sun)
        paddle.model = ModelComponent(mesh: .generateBox(size: [1.15, 0.27, 0.54], cornerRadius: 0.12),
                                      materials: [material(.cyan)])
        paddle.position.y = -3.05
        world.addChild(paddle)
        var seed = Seed()
        let colors: [UIColor] = [.systemPink, .systemOrange, .systemMint, .systemPurple]
        for i in 0..<12 {
            let gem = ModelEntity(mesh: .generateBox(size: 0.39, cornerRadius: 0.055),
                                  materials: [material(colors[i % colors.count])])
            world.addChild(gem)
            gems.append((gem, seed.unit() * 2 - 1, Float(i) * 0.75))
        }
        marker.model = ModelComponent(mesh: .generatePlane(width: 1, height: 1), materials: [black])
        camera.addChild(marker)
        view.scene.addAnchor(world)
        subscription = view.scene.subscribe(to: SceneEvents.Update.self) { [weak self] _ in
            self?.step()
        }
        return view
    }

    private func step() {
        let input = game.frame()
        let t = Float(game.time)
        let aspect = Float(input.size.width / input.size.height)
        let halfWidth = 8 * tan(Float.pi / 6) * aspect
        if input.action != action {
            action = input.action
            wideUntil = game.time + 0.55
        }
        let scale: Float = game.time < wideUntil ? 1.75 : 1
        paddle.scale.x = scale
        if let finger = input.finger {
            x = Float(finger.x / input.size.width - 0.5) * 2 * halfWidth
        } else {
            x += input.stick.x * game.dt * 4
        }
        x = min(halfWidth - 0.32, max(0.32 - halfWidth, x))
        paddle.position.x = x
        for (gem, lane, offset) in gems {
            let y = 4.5 - (t * 1.8 + offset).truncatingRemainder(dividingBy: 9)
            let gx = lane * (halfWidth - 0.43) + sin(t + offset) * 0.17
            if y > 3 { gem.isEnabled = true }
            if abs(y + 3.05) < 0.3 && abs(gx - x) < 0.575 * scale + 0.18 { gem.isEnabled = false }
            gem.position = [gx, y, 0]
            gem.orientation = simd_quatf(angle: 1.7 * t + offset, axis: simd_normalize(SIMD3(1, 0.7, 0.4)))
        }

        // Camera-local XY plane at 40 cm. Convert points using the camera's
        // vertical FOV so the unlit marker stays 64 points across at any scale.
        let perPoint = 0.8 * tan(Float.pi / 6) / Float(input.size.height)
        let rect = input.marker
        marker.position = [Float(rect.midX - input.size.width / 2) * perPoint,
                           Float(input.size.height / 2 - rect.midY) * perPoint, -0.4]
        marker.scale = [64 * perPoint, 64 * perPoint, 1]
        if isWhite != input.down {
            isWhite = input.down
            marker.model?.materials = [isWhite ? white : black]
        }
        game.drawn()
    }
}

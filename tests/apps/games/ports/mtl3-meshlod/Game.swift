import MetalKit
import UIKit

// Apple's "Adjusting the level of detail using Metal mesh shaders" (WWDC22 10162): object and mesh shaders draw a
// grid of bicubic Bezier patches at three levels of detail, as points, lines or triangles, with 4x MSAA. The
// upstream iOS app takes these from segmented controls and a slider in its storyboard; here it plays the demo
// sequence of the sample's macOS view controller by itself: rotation at Normal, the level of detail and topology
// change every 2 s and the camera drifts in and out. A tap or A jumps to the next step; while a finger is down,
// its place across the screen sets the camera distance (the slider).
final class GameController: MetalPlay {
    private var renderer: AAPLRendererAdapter!
    private var step = 0
    private var stepStart = 0.0
    private var action = 0
    // (renderer LOD choice: 0 high, 1 medium, 2 low; topology: 0 points, 1 lines, 2 triangles), in the order of the
    // macOS demo mode.
    private let steps: [(Int32, Int32)] = [(0, 2), (0, 1), (0, 0), (1, 0), (2, 0), (1, 0), (0, 0),
                                           (0, 1), (1, 1), (2, 1), (2, 2), (1, 2), (0, 2)]

    override var orientations: UIInterfaceOrientationMask { .portrait }

    override func setUp(_ view: MTKView) -> Bool {
        // As upstream: mesh shaders need MTLGPUFamilyMac2 or MTLGPUFamilyApple7.
        guard let device = view.device, device.supportsFamily(.mac2) || device.supportsFamily(.apple7) else {
            view.backgroundColor = .red
            return false
        }
        view.framebufferOnly = false   // the renderer blits the touch marker into the drawable
        renderer = AAPLRendererAdapter(mtkView: view)
        renderer.drawableSizeWillChange(view.bounds.size)
        return true
    }

    override func resize(_ view: MTKView, to size: CGSize) {
        renderer.drawableSizeWillChange(view.bounds.size)
    }

    override func render(_ input: GameInput, in view: MTKView) {
        let now = game.time
        if input.action != action {
            action = input.action
            step = (step + 1) % steps.count
            stepStart = now
        } else if now - stepStart >= 2 {
            step = (step + 1) % steps.count
            stepStart = now
        }
        let distance: Float
        if let finger = input.finger {
            distance = Float(finger.x / max(1, input.size.width)) * 0.95
        } else {
            distance = 0.45 * (1 - cos(Float(now) * .pi / 13))
        }
        renderer.setTranslation(distance, offsetY: 0)
        renderer.setLODChoice(steps[step].0)
        renderer.setTopologyChoice(steps[step].1)
        renderer.setRotationSpeed(0.25)
        let m = markerPixels(input, in: view)
        renderer.setMarkerX(Int32(m.x), y: Int32(m.y), size: Int32(m.size), white: input.down)
        renderer.draw(in: view)
    }
}

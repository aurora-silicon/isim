import MetalKit
import UIKit

// Hosts an upstream Metal renderer under GameKitHarness: one MTKView whose draw callback ticks the harness clock
// (GAMESTAT fps, p50/p99) and reports "ready" after the first frame. The renderer draws the game and the 64x64 touch
// marker (markerPixels gives its square in drawable pixels).
class MetalPlay: PlayController, MTKViewDelegate {
    let mtkView = MTKView()

    var orientations: UIInterfaceOrientationMask { .portrait }
    override var supportedInterfaceOrientations: UIInterfaceOrientationMask { orientations }

    /// Create the renderer for the view; false when this device cannot run it (the view then stays empty).
    func setUp(_ view: MTKView) -> Bool { fatalError("port must set up the renderer") }
    func resize(_ view: MTKView, to size: CGSize) {}
    /// Draw one frame (and the marker) into the view.
    func render(_ input: GameInput, in view: MTKView) {}

    override func makeSurface(_ bounds: CGRect) -> UIView {
        mtkView.frame = bounds
        mtkView.device = MTLCreateSystemDefaultDevice()
        mtkView.preferredFramesPerSecond = 60
        if mtkView.device != nil && setUp(mtkView) {
            mtkView.delegate = self
        } else {
            game.note("unsupported device=\((mtkView.device?.name ?? "none").replacingOccurrences(of: " ", with: "_"))")
        }
        return mtkView
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) { resize(view, to: size) }

    func draw(in view: MTKView) {
        let input = game.frame()
        render(input, in: view)
        game.drawn()
    }

    /// The marker's top-left corner and side in drawable pixels.
    func markerPixels(_ input: GameInput, in view: MTKView) -> (x: Int, y: Int, size: Int) {
        let scale = view.drawableSize.width / max(1, view.bounds.width)
        let r = input.marker
        return (Int((r.minX * scale).rounded()), Int((r.minY * scale).rounded()), Int((r.width * scale).rounded()))
    }
}

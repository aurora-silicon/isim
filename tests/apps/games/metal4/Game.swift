import MetalKit
import UIKit

final class GameController: PlayController {
    private var renderer: Runner?

    override func makeSurface(_ bounds: CGRect) -> UIView {
        let view = MTKView(frame: bounds, device: MTLCreateSystemDefaultDevice()!)
        view.colorPixelFormat = .bgra8Unorm
        view.preferredFramesPerSecond = 60
        renderer = try! Runner(view, game)
        view.delegate = renderer
        return view
    }
}

// All GPU-writable storage and command memory belong to a single in-flight
// frame. Only the feedback for that submission permits recycling its slot.
private final class Slot {
    let available = DispatchSemaphore(value: 1)
    let allocator: MTL4CommandAllocator
    let buffer: MTL4CommandBuffer
    let table: MTL4ArgumentTable
    let uniforms: MTLBuffer
    let resident: MTLResidencySet
    private(set) var depth: MTLTexture?

    init(_ device: MTLDevice) throws {
        allocator = device.makeCommandAllocator()!
        buffer = device.makeCommandBuffer()!
        uniforms = device.makeBuffer(length: 256, options: .storageModeShared)!
        let layout = MTL4ArgumentTableDescriptor()
        layout.maxBufferBindCount = 1
        table = try device.makeArgumentTable(descriptor: layout)
        table.setAddress(uniforms.gpuAddress, index: 0)
        resident = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        resident.addAllocation(uniforms)
    }

    func depthTarget(for color: MTLTexture) -> MTLTexture {
        if let depth, depth.width == color.width && depth.height == color.height { return depth }
        if let depth { resident.removeAllocation(depth) }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float,
                                                        width: color.width, height: color.height, mipmapped: false)
        d.storageMode = .private
        d.usage = .renderTarget
        let target = color.device.makeTexture(descriptor: d)!
        depth = target
        resident.addAllocation(target)
        resident.commit()
        return target
    }
}

private struct Uniforms {
    var motion: SIMD4<Float>  // scroll, player x, height, aspect
    var gate: SIMD4<Float>    // lane, z, impact, marker brightness
    var marker: SIMD4<Float>
}

private final class Runner: NSObject, MTKViewDelegate {
    let game: Harness
    private let queue: MTL4CommandQueue
    private let pipeline: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private let slots: [Slot]
    private var next = 0
    private var player: Float = 0
    private var jump = -1.0
    private var action = 0
    private var impact = -1.0
    private var lastGate = -1

    init(_ view: MTKView, _ game: Harness) throws {
        self.game = game
        let device = view.device!
        queue = device.makeMTL4CommandQueue()!
        queue.addResidencySet((view.layer as! CAMetalLayer).residencySet)
        slots = try (0..<3).map { _ in try Slot(device) }
        let compiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
        let library = device.makeDefaultLibrary()!
        func shader(_ name: String) -> MTL4LibraryFunctionDescriptor {
            let fn = MTL4LibraryFunctionDescriptor()
            fn.library = library
            fn.name = name
            return fn
        }
        let pipelineDesc = MTL4RenderPipelineDescriptor()
        pipelineDesc.vertexFunctionDescriptor = shader("track")
        pipelineDesc.fragmentFunctionDescriptor = shader("shade")
        pipelineDesc.colorAttachments[0].pixelFormat = view.colorPixelFormat
        pipeline = try compiler.makeRenderPipelineState(descriptor: pipelineDesc)
        let depth = MTLDepthStencilDescriptor()
        depth.depthCompareFunction = .less
        depth.isDepthWriteEnabled = true
        depthState = device.makeDepthStencilState(descriptor: depth)!
        super.init()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    private func update(_ input: GameInput, _ aspect: Float) -> Uniforms {
        if let finger = input.finger {
            player = 5 * (Float(finger.x / input.size.width) - 0.5)
        } else {
            player += input.stick.x * game.dt * 4
        }
        player = max(-1.85, min(1.85, player))
        if action != input.action {
            jump = game.time
            action = input.action
        }
        let height = 1.7 * sin(.pi * min(1, Float(game.time - jump) / 0.72))
        let distance = Float(game.time) * 6
        let gate = Int(distance / 16)
        let lane = Float(gate % 3 - 1) * 1.45
        let z = distance.truncatingRemainder(dividingBy: 16) - 13
        if z >= -0.55 && z <= 0.55 && abs(player - lane) < 1 && height < 0.7 && lastGate != gate {
            impact = game.time
            lastGate = gate
        }
        let flash = max(0, 1 - Float(game.time - impact) * 2)
        return Uniforms(motion: SIMD4(distance, player, height, aspect),
                        gate: SIMD4(lane, z, flash, input.down ? 1 : 0), marker: input.clipRect)
    }

    func draw(in view: MTKView) {
        let input = game.frame()
        guard let drawable = view.currentDrawable else { return }
        let slot = slots[next]
        slot.available.wait()
        next = (next + 1) % slots.count
        let color = drawable.texture
        let u = update(input, Float(color.width) / Float(color.height))
        slot.uniforms.contents().storeBytes(of: u, as: Uniforms.self)
        let pass = MTL4RenderPassDescriptor()
        pass.renderTargetWidth = color.width
        pass.renderTargetHeight = color.height
        let attachment = pass.colorAttachments[0]!
        attachment.texture = color
        attachment.clearColor = MTLClearColor(red: 0.035, green: 0.055, blue: 0.15, alpha: 1)
        attachment.loadAction = .clear
        attachment.storeAction = .store
        pass.depthAttachment.texture = slot.depthTarget(for: color)
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .dontCare

        slot.allocator.reset()
        let cmd = slot.buffer
        cmd.beginCommandBuffer(allocator: slot.allocator)
        cmd.useResidencySet(slot.resident)
        let enc = cmd.makeRenderCommandEncoder(descriptor: pass)!
        enc.setRenderPipelineState(pipeline)
        enc.setDepthStencilState(depthState)
        enc.setArgumentTable(slot.table, stages: .vertex)
        enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 36, instanceCount: 103)
        enc.endEncoding()
        cmd.endCommandBuffer()
        let options = MTL4CommitOptions()
        options.addFeedbackHandler { feedback in
            if let error = feedback.error { NSLog("Metal 4 commit failed %@", error.localizedDescription) }
            slot.available.signal()
        }
        queue.waitForDrawable(drawable)
        queue.commit([cmd], options: options)
        queue.signalDrawable(drawable)
        drawable.present()
        game.drawn()
    }
}

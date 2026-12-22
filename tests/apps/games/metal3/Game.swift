import UIKit
import MetalKit

final class GameController: PlayController {
    private var renderer: PulseField?

    override func makeSurface(_ bounds: CGRect) -> UIView {
        let view = MTKView(frame: bounds, device: MTLCreateSystemDefaultDevice()!)
        view.colorPixelFormat = .bgra8Unorm_srgb
        view.preferredFramesPerSecond = 60
        renderer = try! PulseField(view, game)
        view.delegate = renderer
        return view
    }
}

private struct Uniforms {
    var motion: SIMD4<Float>  // time, camera angle, aspect, pulse age
    var play: SIMD4<Float>    // target angle, hit, charged cells, button
    var marker: SIMD4<Float>
}

private final class Targets {
    let msaa: MTLTexture
    let depth: MTLTexture
    let resolved: MTLTexture

    init(_ drawable: MTLTexture) {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: drawable.pixelFormat,
                                                        width: drawable.width, height: drawable.height,
                                                        mipmapped: false)
        d.storageMode = .private
        d.usage = [.renderTarget, .shaderRead]
        resolved = drawable.device.makeTexture(descriptor: d)!
        d.textureType = .type2DMultisample
        d.sampleCount = 4
        d.usage = .renderTarget
        msaa = drawable.device.makeTexture(descriptor: d)!
        d.pixelFormat = .depth32Float
        depth = drawable.device.makeTexture(descriptor: d)!
    }

    func descriptor() -> MTLRenderPassDescriptor {
        let pass = MTLRenderPassDescriptor()
        let color = pass.colorAttachments[0]!
        color.texture = msaa
        color.resolveTexture = resolved
        color.loadAction = .clear
        color.clearColor = MTLClearColor(red: 0.009, green: 0.015, blue: 0.055, alpha: 1)
        color.storeAction = .multisampleResolve
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .dontCare
        return pass
    }
}

private final class PulseField: NSObject, MTKViewDelegate {
    let game: Harness
    private let queue: MTLCommandQueue
    private let cubes, sparks, post, hud: MTLRenderPipelineState
    private let depth: MTLDepthStencilState
    private let advance: MTLComputePipelineState
    private let particles: MTLBuffer
    private let material: MTLTexture
    private var targets: Targets?
    private var angle: Float = 0
    private var previousX: CGFloat?
    private var pulse = -10.0
    private var action = 0
    private var hit = false
    private var charge = 0

    private static func tile(_ device: MTLDevice) -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm_srgb,
                                                            width: 64, height: 64, mipmapped: false)
        desc.usage = .shaderRead
        desc.storageMode = .shared
        let tile = device.makeTexture(descriptor: desc)!
        var seed = Seed()
        var pixels = [UInt8]()
        for y in 0..<64 {
            for x in 0..<64 {
                let edge = min(x, 63 - x, y, 63 - y)
                let base = edge < 3 ? 255 : edge < 5 ? 92 : 174 + Int(seed.unit() * 33)
                let c = UInt8(base)
                pixels.append(contentsOf: [c, c, c, 255])
            }
        }
        pixels.withUnsafeBytes {
            tile.replace(region: MTLRegionMake2D(0, 0, 64, 64), mipmapLevel: 0,
                         withBytes: $0.baseAddress!, bytesPerRow: 256)
        }
        return tile
    }

    init(_ view: MTKView, _ game: Harness) throws {
        self.game = game
        let device = view.device!
        queue = device.makeCommandQueue()!
        let library = device.makeDefaultLibrary()!
        func pipeline(_ vs: String, _ fs: String, scene: Bool = false, blend: Bool = false) throws -> MTLRenderPipelineState {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = library.makeFunction(name: vs)
            d.fragmentFunction = library.makeFunction(name: fs)
            if scene {
                d.rasterSampleCount = 4
                d.depthAttachmentPixelFormat = .depth32Float
            }
            let color = d.colorAttachments[0]!
            color.pixelFormat = view.colorPixelFormat
            if blend {
                color.isBlendingEnabled = true
                color.sourceRGBBlendFactor = .sourceAlpha
                color.destinationRGBBlendFactor = .oneMinusSourceAlpha
                color.sourceAlphaBlendFactor = .one
                color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            }
            return try device.makeRenderPipelineState(descriptor: d)
        }
        cubes = try pipeline("cube", "lit", scene: true)
        sparks = try pipeline("spark", "solid", scene: true)
        post = try pipeline("screen", "composite")
        hud = try pipeline("indicators", "solid", blend: true)
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .less
        depthDesc.isDepthWriteEnabled = true
        depth = device.makeDepthStencilState(descriptor: depthDesc)!
        advance = try device.makeComputePipelineState(function: library.makeFunction(name: "advance")!)
        particles = device.makeBuffer(length: 1024 * MemoryLayout<SIMD4<Float>>.stride, options: .storageModePrivate)!
        material = Self.tile(device)
        super.init()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    // Steer the mint cube into the path of the orbiting gold cube, then
    // tap/A to send a pulse. Each alignment lights one more HUD cell.
    private func update(_ input: GameInput, _ aspect: Float) -> Uniforms {
        if let x = input.finger?.x, let previousX {
            angle += Float((x - previousX) / input.size.width) * 5
        }
        previousX = input.finger?.x
        angle += input.stick.x * game.dt * 2.8
        let t = Float(game.time)
        let target = t * 0.86
        if input.action != action {
            action = input.action
            pulse = game.time
            hit = cos(target - angle) > 0.94
            if hit { charge = charge % 8 + 1 }
        }
        return Uniforms(motion: SIMD4(t, angle, aspect, Float(game.time - pulse)),
                        play: SIMD4(target, hit ? 1 : 0, Float(charge), input.down ? 1 : 0),
                        marker: input.clipRect)
    }

    func draw(in view: MTKView) {
        let input = game.frame()
        guard let drawable = view.currentDrawable, let cmd = queue.makeCommandBuffer() else { return }
        let color = drawable.texture
        if targets?.resolved.width != color.width || targets?.resolved.height != color.height {
            targets = Targets(color)
        }
        let textures = targets!
        var uniforms = update(input, Float(color.width) / Float(color.height))
        let size = MemoryLayout<Uniforms>.stride
        // The default tracked resources carry compute -> vertex and
        // multisample resolve -> fragment dependencies between encoders.
        let compute = cmd.makeComputeCommandEncoder()!
        compute.setComputePipelineState(advance)
        compute.setBytes(&uniforms, length: size, index: 0)
        compute.setBuffer(particles, offset: 0, index: 1)
        compute.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        compute.endEncoding()

        let scene = cmd.makeRenderCommandEncoder(descriptor: textures.descriptor())!
        scene.setDepthStencilState(depth)
        scene.setVertexBytes(&uniforms, length: size, index: 0)
        scene.setRenderPipelineState(cubes)
        scene.setFragmentTexture(material, index: 0)
        scene.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 36, instanceCount: 363)
        scene.setRenderPipelineState(sparks)
        scene.setVertexBuffer(particles, offset: 0, index: 1)
        scene.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: 1024)
        scene.endEncoding()

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        let screen = cmd.makeRenderCommandEncoder(descriptor: pass)!
        screen.setRenderPipelineState(post)
        screen.setFragmentTexture(textures.resolved, index: 0)
        screen.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        screen.setRenderPipelineState(hud)
        screen.setVertexBytes(&uniforms, length: size, index: 0)
        screen.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: 11)
        screen.endEncoding()
        cmd.present(drawable)
        cmd.commit()
        game.drawn()
    }
}

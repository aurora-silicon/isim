// x86Sim: the Metal 4 part of Swift's Metal overlay (libswiftMetal) for the simulator. A device SDK's libswiftMetal has
// 74 symbols the simulator runtime's lacks (59 MTL4 / MTLTensor ones, and 15 for texture-view ranges, the colour
// attachment map, resource view pools, argument encoders and MTLIO), so an iOS 26+ app that calls one did not launch
// ("symbol not found"). This is a module named Metal over the Metal clang module, as Apple's overlay is, with
// the same declarations (the SDK's Metal.swiftmodule/arm64e-apple-ios.swiftinterface), so the mangled names are the
// ones apps import. Built into libswiftMetal_x86sim.dylib (build/mac-build-arm64-shims.sh swiftmetal), which re-exports
// the runtime's /usr/lib/swift/libswiftMetal.dylib; tests/metal/native/mtl4.md "Swift overlay".
//
// Each function calls the Objective-C method the overlay wraps (the SDK's Metal.apinotes make those SwiftPrivate, __),
// on whatever object the app has (libsimshim's MTL4 objects: host/simshim/compat/simshim_mtl4.m). Arrays go as a
// pointer and a count, Range<Int> as NSRange, errors as the NSError the method gives; the async ones call the
// completionHandler variant. What libsimshim refuses (archives, binary functions, machine learning, counter heaps,
// sparse mappings) comes back as that refusal: a thrown NSError, a nil result, or a logged no-op, never a crash.
//
// No class of the Metal 4 API is named here as a type the compiler needs metadata for (MTLTensorExtents, ...): their
// classes are libsimshim's (simshim_mtl4_types.m), not the runtime Metal's, so a class reference would not bind.

@_exported import Metal
import Foundation

private let x86simDomain = "x86Sim.Metal4"

private func failure(_ what: String) -> NSError {
	NSError(domain: x86simDomain, code: 6, userInfo: [NSLocalizedDescriptionKey: "x86Sim Metal 4: \(what)"])
}

// a refusal on stderr, as libsimshim prints its own
private func refused(_ what: String) {
	FileHandle.standardError.write(Data("x86Sim Metal: refused: \(what)\n".utf8))
}

private func nsRange(_ r: Range<Int>) -> NSRange {
	NSRange(location: r.lowerBound, length: r.count)
}

// [T] as `const T*` + count (objects: an Array's contiguous storage holds the object pointers); never a nil pointer,
// which the C side does not take, even for an empty array
private func withElements<T, R>(_ a: [T], _ body: (UnsafePointer<T>, Int) -> R) -> R {
	a.withUnsafeBufferPointer { b in
		guard let p = b.baseAddress, b.count > 0 else {
			return withUnsafeTemporaryAllocation(of: T.self, capacity: 1) { t in body(UnsafePointer(t.baseAddress!), 0) }
		}
		return body(p, b.count)
	}
}

// One-shot completion handler -> continuation (the handler gives (result, error); a nil result with no error is a refusal)
private func resume<T>(_ c: CheckedContinuation<T, Error>, _ r: T?, _ e: Error?, _ what: String) {
	if let r { c.resume(returning: r) } else { c.resume(throwing: e ?? failure(what)) }
}

// MARK: MTL4CommandQueue

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTL4CommandQueue {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func commit(_ commandBuffers: [any MTL4CommandBuffer], options: MTL4CommitOptions? = nil) {
		withElements(commandBuffers) { p, n in
			if let options { __commit(p, count: n, options: options) } else { __commit(p, count: n) }
		}
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func addResidencySets(_ residencySets: [any MTLResidencySet]) {
		withElements(residencySets) { p, n in __add(p, count: n) }
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func removeResidencySets(_ residencySets: [any MTLResidencySet]) {
		withElements(residencySets) { p, n in __remove(p, count: n) }
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func updateMappings(texture: any MTLTexture, heap: (any MTLHeap)?, operations: [MTL4UpdateSparseTextureMappingOperation]) {
		withElements(operations) { p, n in __updateTextureMappings(texture, heap: heap, operations: p, count: n) }
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func updateMappings(buffer: any MTLBuffer, heap: (any MTLHeap)?, operations: [MTL4UpdateSparseBufferMappingOperation]) {
		withElements(operations) { p, n in __updateBufferMappings(buffer, heap: heap, operations: p, count: n) }
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func copyMappings(sourceTexture: any MTLTexture, destinationTexture: any MTLTexture, operations: [MTL4CopySparseTextureMappingOperation]) {
		withElements(operations) { p, n in __copyTextureMappings(from: sourceTexture, to: destinationTexture, operations: p, count: n) }
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func copyMappings(sourceBuffer: any MTLBuffer, destinationBuffer: any MTLBuffer, operations: [MTL4CopySparseBufferMappingOperation]) {
		withElements(operations) { p, n in __copyBufferMappings(from: sourceBuffer, to: destinationBuffer, operations: p, count: n) }
	}
}

// MARK: MTL4CommandBuffer

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTL4CommandBuffer {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func useResidencySets(_ residencySets: [any MTLResidencySet]) {
		withElements(residencySets) { p, n in __use(p, count: n) }
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func resolveCounterHeap(_ counterHeap: any MTL4CounterHeap, range: Range<Int>, buffer: MTL4BufferRange,
	                               fenceToWait: (any MTLFence)? = nil, fenceToUpdate: (any MTLFence)? = nil) {
		__resolve(counterHeap, with: nsRange(range), intoBuffer: buffer, wait: fenceToWait, update: fenceToUpdate)
	}
}

// MARK: MTL4CommandEncoder

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTL4CommandEncoder {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func barrier(afterQueueStages: MTLStages, beforeStages: MTLStages, visibilityOptions: MTL4VisibilityOptions = [.device]) {
		__barrier(afterQueue: afterQueueStages, before: beforeStages, visibilityOptions: visibilityOptions)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func barrier(afterStages: MTLStages, beforeQueueStages: MTLStages, visibilityOptions: MTL4VisibilityOptions = [.device]) {
		__barrier(after: afterStages, beforeQueue: beforeQueueStages, visibilityOptions: visibilityOptions)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func barrier(afterEncoderStages: MTLStages, beforeEncoderStages: MTLStages, visibilityOptions: MTL4VisibilityOptions = [.device]) {
		__barrier(afterEncoderStages: afterEncoderStages, beforeEncoderStages: beforeEncoderStages, visibilityOptions: visibilityOptions)
	}
}

// MARK: MTL4RenderCommandEncoder

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTL4RenderCommandEncoder {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func setViewports(_ viewports: [MTLViewport]) {
		viewports.withUnsafeBufferPointer { v in if let p = v.baseAddress { __setViewports(p, count: v.count) } }
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func setScissorRects(_ scissorRects: [MTLScissorRect]) {
		scissorRects.withUnsafeBufferPointer { v in if let p = v.baseAddress { __setScissorRects(p, count: v.count) } }
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func setVertexAmplificationCount(_ count: Int) {
		__setVertexAmplificationCount(count, viewMappings: nil)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func setVertexAmplificationCount(_ viewMappings: [MTLVertexAmplificationViewMapping]) {
		viewMappings.withUnsafeBufferPointer { v in __setVertexAmplificationCount(v.count, viewMappings: v.baseAddress) }
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func setDepthTestBounds(_ bounds: ClosedRange<Float>) {
		__setDepthTestMinBound(bounds.lowerBound, maxBound: bounds.upperBound)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func executeCommands(buffer: any MTLIndirectCommandBuffer, range: Range<Int>) {
		__executeCommands(in: buffer, with: nsRange(range))
	}
}

// MARK: MTL4ComputeCommandEncoder

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTL4ComputeCommandEncoder {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func executeCommands(buffer: any MTLIndirectCommandBuffer, range: Range<Int>) {
		__executeCommands(in: buffer, with: nsRange(range))
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func copy(sourceTexture: any MTLTexture, sourceSlice: Int, sourceLevel: Int, sourceOrigin: MTLOrigin, sourceSize: MTLSize,
	                 destinationBuffer: any MTLBuffer, destinationOffset: Int, destinationBytesPerRow: Int,
	                 destinationBytesPerImage: Int, options: MTLBlitOption = []) {
		__copy(from: sourceTexture, sourceSlice: sourceSlice, sourceLevel: sourceLevel, sourceOrigin: sourceOrigin,
		       sourceSize: sourceSize, to: destinationBuffer, destinationOffset: destinationOffset,
		       destinationBytesPerRow: destinationBytesPerRow, destinationBytesPerImage: destinationBytesPerImage, options: options)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func copy(sourceBuffer: any MTLBuffer, sourceOffset: Int, sourceBytesPerRow: Int, sourceBytesPerImage: Int, sourceSize: MTLSize,
	                 destinationTexture: any MTLTexture, destinationSlice: Int, destinationLevel: Int, destinationOrigin: MTLOrigin,
	                 options: MTLBlitOption = []) {
		__copy(from: sourceBuffer, sourceOffset: sourceOffset, sourceBytesPerRow: sourceBytesPerRow,
		       sourceBytesPerImage: sourceBytesPerImage, sourceSize: sourceSize, to: destinationTexture,
		       destinationSlice: destinationSlice, destinationLevel: destinationLevel, destinationOrigin: destinationOrigin,
		       options: options)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func fill(buffer: any MTLBuffer, range: Range<Int>, value: UInt8) {
		__fill(buffer, range: nsRange(range), value: value)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func copyCommands(sourceBuffer: any MTLIndirectCommandBuffer, sourceRange: Range<Int>,
	                         destinationBuffer: any MTLIndirectCommandBuffer, destinationIndex: Int) {
		__copy(sourceBuffer, sourceRange: nsRange(sourceRange), destination: destinationBuffer, destinationIndex: destinationIndex)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func resetCommands(buffer: any MTLIndirectCommandBuffer, range: Range<Int>) {
		__resetCommands(in: buffer, with: nsRange(range))
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func optimizeCommands(buffer: any MTLIndirectCommandBuffer, range: Range<Int>) {
		__optimizeIndirectCommandBuffer(buffer, with: nsRange(range))
	}
}

// MARK: MTL4Compiler

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTL4Compiler {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeComputePipelineState(descriptor: MTL4ComputePipelineDescriptor,
	                                     dynamicLinkingDescriptor: MTL4PipelineStageDynamicLinkingDescriptor? = nil,
	                                     compilerTaskOptions: MTL4CompilerTaskOptions? = nil) throws -> any MTLComputePipelineState {
		try __newComputePipelineState(with: descriptor, dynamicLinkingDescriptor: dynamicLinkingDescriptor,
		                              compilerTaskOptions: compilerTaskOptions)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeComputePipelineState(descriptor: MTL4ComputePipelineDescriptor,
	                                     dynamicLinkingDescriptor: MTL4PipelineStageDynamicLinkingDescriptor? = nil,
	                                     compilerTaskOptions: MTL4CompilerTaskOptions? = nil) async throws -> any MTLComputePipelineState {
		try await withCheckedThrowingContinuation { c in
			_ = __newComputePipelineState(with: descriptor, dynamicLinkingDescriptor: dynamicLinkingDescriptor,
			                              compilerTaskOptions: compilerTaskOptions) { r, e in
				resume(c, r, e, "the compute pipeline did not build")
			}
		}
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeRenderPipelineState(descriptor: MTL4PipelineDescriptor,
	                                    dynamicLinkingDescriptor: MTL4RenderPipelineDynamicLinkingDescriptor? = nil,
	                                    compilerTaskOptions: MTL4CompilerTaskOptions? = nil) throws -> any MTLRenderPipelineState {
		try __newRenderPipelineState(with: descriptor, dynamicLinkingDescriptor: dynamicLinkingDescriptor,
		                             compilerTaskOptions: compilerTaskOptions)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeRenderPipelineState(descriptor: MTL4PipelineDescriptor,
	                                    dynamicLinkingDescriptor: MTL4RenderPipelineDynamicLinkingDescriptor? = nil,
	                                    compilerTaskOptions: MTL4CompilerTaskOptions? = nil) async throws -> any MTLRenderPipelineState {
		try await withCheckedThrowingContinuation { c in
			_ = __newRenderPipelineState(with: descriptor, dynamicLinkingDescriptor: dynamicLinkingDescriptor,
			                             compilerTaskOptions: compilerTaskOptions) { r, e in
				resume(c, r, e, "the render pipeline did not build")
			}
		}
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeRenderPipelineStateBySpecialization(descriptor: MTL4PipelineDescriptor,
	                                                    pipeline: any MTLRenderPipelineState) throws -> any MTLRenderPipelineState {
		try __newRenderPipelineStateBySpecialization(with: descriptor, pipeline: pipeline)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeRenderPipelineStateBySpecialization(descriptor: MTL4PipelineDescriptor,
	                                                    pipeline: any MTLRenderPipelineState) async throws -> any MTLRenderPipelineState {
		try await withCheckedThrowingContinuation { c in
			_ = __newRenderPipelineStateBySpecialization(with: descriptor, pipeline: pipeline) { r, e in
				resume(c, r, e, "the render pipeline did not build")
			}
		}
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeBinaryFunction(descriptor: MTL4BinaryFunctionDescriptor,
	                               compilerTaskOptions: MTL4CompilerTaskOptions? = nil) throws -> any MTL4BinaryFunction {
		try __newBinaryFunction(with: descriptor, compilerTaskOptions: compilerTaskOptions)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeBinaryFunction(descriptor: MTL4BinaryFunctionDescriptor,
	                               compilerTaskOptions: MTL4CompilerTaskOptions? = nil) async throws -> any MTL4BinaryFunction {
		try await withCheckedThrowingContinuation { c in
			_ = __newBinaryFunction(with: descriptor, compilerTaskOptions: compilerTaskOptions) { r, e in
				resume(c, r, e, "MTL4 binary functions are not carried yet")
			}
		}
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeLibrary(descriptor: MTL4LibraryDescriptor) async throws -> any MTLLibrary {
		try await withCheckedThrowingContinuation { c in
			_ = __newLibrary(with: descriptor) { r, e in resume(c, r, e, "the library did not build") }
		}
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeDynamicLibrary(library: any MTLLibrary) async throws -> any MTLDynamicLibrary {
		try await withCheckedThrowingContinuation { c in
			_ = __newDynamicLibrary(library) { r, e in resume(c, r, e, "the dynamic library did not build") }
		}
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeDynamicLibrary(url: URL) async throws -> any MTLDynamicLibrary {
		try await withCheckedThrowingContinuation { c in
			_ = __newDynamicLibrary(with: url) { r, e in resume(c, r, e, "the dynamic library did not load") }
		}
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeMachineLearningPipelineState(descriptor: MTL4MachineLearningPipelineDescriptor) throws
		-> any MTL4MachineLearningPipelineState {
		try __newMachineLearningPipelineState(with: descriptor)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeMachineLearningPipelineState(descriptor: MTL4MachineLearningPipelineDescriptor) async throws
		-> any MTL4MachineLearningPipelineState {
		try await withCheckedThrowingContinuation { c in
			_ = __newMachineLearningPipelineState(with: descriptor) { r, e in
				resume(c, r, e, "machine-learning pipelines are not carried yet")
			}
		}
	}
}

// MARK: MTL4Archive

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTL4Archive {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeComputePipelineState(descriptor: MTL4ComputePipelineDescriptor,
	                                     dynamicLinkingDescriptor: MTL4PipelineStageDynamicLinkingDescriptor? = nil) throws
		-> any MTLComputePipelineState {
		if let dynamicLinkingDescriptor {
			return try __newComputePipelineState(with: descriptor, dynamicLinkingDescriptor: dynamicLinkingDescriptor)
		}
		return try __newComputePipelineState(with: descriptor)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func makeRenderPipelineState(descriptor: MTL4PipelineDescriptor,
	                                    dynamicLinkingDescriptor: MTL4RenderPipelineDynamicLinkingDescriptor? = nil) throws
		-> any MTLRenderPipelineState {
		if let dynamicLinkingDescriptor {
			return try __newRenderPipelineState(with: descriptor, dynamicLinkingDescriptor: dynamicLinkingDescriptor)
		}
		return try __newRenderPipelineState(with: descriptor)
	}
}

// MARK: MTL4CounterHeap

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTL4CounterHeap {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func resolveCounterRange(_ range: Range<Int>) throws -> Data? {
		__resolveCounterRange(nsRange(range))
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func invalidateCounterRange(_ range: Range<Int>) {
		__invalidateCounterRange(nsRange(range))
	}
}

// MARK: MTL4RenderPassDescriptor

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTL4RenderPassDescriptor {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public var samplePositions: [MTLSamplePosition] {
		get {
			let n = __getSamplePositions(nil, count: 0)
			guard n > 0 else { return [] }
			return [MTLSamplePosition](unsafeUninitializedCapacity: n) { b, made in
				made = min(n, __getSamplePositions(b.baseAddress, count: n))
			}
		}
		set(positions) {
			positions.withUnsafeBufferPointer { p in __setSamplePositions(p.baseAddress, count: p.count) }
		}
	}
}

// MARK: MTLTensorExtents

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTLTensorExtents {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public convenience init?(_ values: [Int]) {
		self.init(__rank: values.count, values: values)
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public var extents: [Int] {
		get { (0..<rank).map { __extent(atDimensionIndex: $0) } }
	}
}

// MARK: MTL4MachineLearningPipelineDescriptor

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTL4MachineLearningPipelineDescriptor {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func setInputDimensions(_ dimensions: [MTLTensorExtents], bufferIndex: Int) {
		// as an NSArray of the objects, through a selector of our own: bridging [MTLTensorExtents] would name the class
		let list = NSArray(array: unsafeBitCast(dimensions, to: [AnyObject].self))
		unsafeBitCast(self, to: (any X86SimInputDimensions).self)
			.setInputDimensions(list, withRange: NSRange(location: bufferIndex, length: list.count))
	}
}

@objc private protocol X86SimInputDimensions {
	@objc(setInputDimensions:withRange:) func setInputDimensions(_ dimensions: NSArray, withRange range: NSRange)
}

// MARK: The rest of the device overlay the runtime's lacks (not Metal 4 only: the same gap)

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTLTextureViewDescriptor {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public var levelRange: Range<Int> {
		get { Range(__levelRange)! }
		set(value) { __levelRange = NSRange(value) }
	}

	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public var sliceRange: Range<Int> {
		get { Range(__sliceRange)! }
		set(value) { __sliceRange = NSRange(value) }
	}
}

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTLLogicalToPhysicalColorAttachmentMap {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public subscript(logicalIndex: Int) -> Int {
		get { __getPhysicalIndex(forLogicalIndex: logicalIndex) }
		set(physicalIndex) { __setPhysicalIndex(physicalIndex, forLogicalIndex: logicalIndex) }
	}
}

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
extension MTLResourceViewPool {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func copyResourceViews(sourcePool: any MTLResourceViewPool, sourceRange: Range<Int>, destinationIndex: Int) -> MTLResourceID {
		__copyResourceViews(from: sourcePool, sourceRange: nsRange(sourceRange), destinationIndex: destinationIndex)
	}
}

@available(macOS 10.13, iOS 11.0, tvOS 11.0, *)
extension MTLArgumentEncoder {
	@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)
	public func setDepthStencilStates(_ depthStencilStates: [(any MTLDepthStencilState)?], range: Range<Int>) {
		// the runtime's argument encoders predate this selector: refused (logged), not an unrecognized-selector crash
		guard responds(to: NSSelectorFromString("setDepthStencilStates:withRange:")) else {
			refused("-[MTLArgumentEncoder setDepthStencilStates:withRange:] is not carried")
			return
		}
		depthStencilStates.withUnsafeBufferPointer { p in
			if let base = p.baseAddress { __setDepthStencilStates(base, with: nsRange(range)) }
		}
	}
}

// libsimshim has the function (simshim_mtlio.m); the runtime's Metal does not, so it is looked up when called
@available(macOS 13.0, macCatalyst 16.0, iOS 16.0, tvOS 16.0, *)
public func MTLIOCreateCompressionContext(_ path: String, _ type: MTLIOCompressionMethod, _ chunkSize: Int) -> MTLIOCompressionContext? {
	typealias Create = @convention(c) (UnsafePointer<CChar>, MTLIOCompressionMethod, Int) -> MTLIOCompressionContext?
	guard let f = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "MTLIOCreateCompressionContext") else {
		refused("MTLIOCreateCompressionContext is not carried (no libsimshim)")
		return nil
	}
	return path.withCString { unsafeBitCast(f, to: Create.self)($0, type, chunkSize) }
}

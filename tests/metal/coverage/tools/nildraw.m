// draws once with a nil render pipeline (or dispatches with a nil compute one: argument "compute"; "clean" only clears, for comparison), as an app that ignores
// a refused pipeline's error does. Prints what its command buffer says and the wall clock around it.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
int main(int argc, char** argv) {
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> q = [dev newCommandQueue];
		if (!q) { printf("NILDRAW no device\n"); return 2; }
		id<MTLCommandBuffer> cb = [q commandBuffer];
		printf("NILDRAW at %.3f\n", [NSDate date].timeIntervalSince1970);
		fflush(stdout);
		if (argc > 1 && strcmp(argv[1], "compute") == 0) {
			id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
			id<MTLComputePipelineState> none = nil;
			[e setComputePipelineState:none];
			[e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
			[e endEncoding];
		} else {
			MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
			d.usage = MTLTextureUsageRenderTarget;
			MTLRenderPassDescriptor* p = [MTLRenderPassDescriptor renderPassDescriptor];
			p.colorAttachments[0].texture = [dev newTextureWithDescriptor:d];
			p.colorAttachments[0].loadAction = MTLLoadActionClear;
			id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:p];
			id<MTLRenderPipelineState> none = nil;
			if (argc < 2 || strcmp(argv[1], "clean")) {
				[e setRenderPipelineState:none];
				[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			}
			[e endEncoding];
		}
		[cb commit];
		[cb waitUntilCompleted];
		printf("NILDRAW status %lu error %s at %.3f\n", (unsigned long)cb.status, cb.error.description.UTF8String ?: "none", [NSDate date].timeIntervalSince1970);
	}
	return 0;
}

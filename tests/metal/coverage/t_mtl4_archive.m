// MetalCoverage: Metal 4 pipeline data sets: MTL4PipelineDataSetSerializer (its pipelines script and archive) and
// MTL4Archive (pipelines and binary functions looked up in an archive, built and run). The iOS simulator SDK's MTL4 headers are empty
// stubs and the iOS 27.3 simulator runtime has no MTL4 classes (x86Sim's libsimshim has them, see
// tests/metal/native/mtl4.md), so this file looks the classes up at run time, sets descriptor properties by key and
// declares the few Metal 4 methods it calls.
#import "mtlcov.h"

enum { CAPTURE_DESCRIPTORS = 1 << 0, CAPTURE_BINARIES = 1 << 1 };  // MTL4PipelineDataSetSerializerConfiguration

@protocol MC4Compiler <NSObject>
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(id)d compilerTaskOptions:(id)o error:(NSError**)e;
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(id)d compilerTaskOptions:(id)o error:(NSError**)e;
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(id)d dynamicLinkingDescriptor:(id)l
                                                  compilerTaskOptions:(id)o error:(NSError**)e;
- (id)newBinaryFunctionWithDescriptor:(id)d compilerTaskOptions:(id)o error:(NSError**)e;
@end

@protocol MC4Serializer <NSObject>
- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL*)url error:(NSError**)e;
- (NSData*)serializeAsPipelinesScriptWithError:(NSError**)e;
@end

@protocol MC4Archive <NSObject>
@property (copy, atomic) NSString* label;
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(id)d error:(NSError**)e;
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(id)d dynamicLinkingDescriptor:(id)l error:(NSError**)e;
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(id)d error:(NSError**)e;
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(id)d dynamicLinkingDescriptor:(id)l error:(NSError**)e;
- (id)newBinaryFunctionWithDescriptor:(id)d error:(NSError**)e;
@end

@protocol MC4BinaryFunction <NSObject>
@property (readonly) NSString* name;
@property (readonly) MTLFunctionType functionType;
@end

@protocol MC4PipelineState <NSObject>
- (id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id)f;
@end

@protocol MC4Device <NSObject>
- (id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id)f;
- (id<MC4Serializer>)newPipelineDataSetSerializerWithDescriptor:(id)d;
- (id<MC4Compiler>)newCompilerWithDescriptor:(id)d error:(NSError**)e;
- (id<MC4Archive>)newArchiveWithURL:(NSURL*)url error:(NSError**)e;
@end

#define DEV4(dev) ((id<MC4Device>)(dev))

static NSString* const SRC = MC_MSL
	@"kernel void addk(device uint* a [[buffer(0)]], constant uint& k [[buffer(1)]], uint i [[thread_position_in_grid]]) { a[i] += k; }\n"
	@"kernel void times3(device uint* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] *= 3u; }\n"
	@"constant uint K [[function_constant(0)]];\n"
	@"kernel void addc(device uint* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += K; }\n"
	@"struct V { float4 p [[position]]; };\n"
	@"vertex V vs(uint vid [[vertex_id]]) { float2 q = float2((vid << 1) & 2, vid & 2); V v; v.p = float4(q * 2.0 - 1.0, 0, 1); return v; }\n"
	@"fragment float4 fs(V in [[stage_in]]) { return float4(0.25, 0.5, 1.0, 1.0); }\n";

// a second library: an archive refers to every library its pipelines come from
static NSString* const SRC2 = MC_MSL
	@"kernel void twice(device uint* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] *= 2u; }\n";

// binary functions: [[visible]] functions a kernel calls through a visible function table
static NSString* const SRC_BF = MC_MSL
	@"[[visible]] uint op3(uint x) { return x * 3u; }\n"
	@"[[visible]] uint op5(uint x) { return x + 5u; }\n"
	@"kernel void callf(device uint* a [[buffer(0)]], visible_function_table<uint(uint)> t [[buffer(1)]],\n"
	@"                  uint i [[thread_position_in_grid]]) { a[i] = t[0](a[i]); }\n";

static MCStatus need_mtl4(id<MTLDevice> dev, NSMutableString* detail)
{
	if (![(id)dev respondsToSelector:@selector(newPipelineDataSetSerializerWithDescriptor:)] ||
	    ![(id)dev respondsToSelector:@selector(newArchiveWithURL:error:)] || !NSClassFromString(@"MTL4ComputePipelineDescriptor"))
		MC_SKIPF(@"no Metal 4 (MTL4PipelineDataSetSerializer)");
	return MC_PASS;
}

static id M4(NSString* cls)
{
	return [NSClassFromString(cls) new];
}

static id fn(id<MTLLibrary> l, NSString* name)
{
	id f = M4(@"MTL4LibraryFunctionDescriptor");
	[f setValue:l forKey:@"library"];
	[f setValue:name forKey:@"name"];
	return f;
}

static id compute(id<MTLLibrary> l, NSString* name, NSUInteger threads)
{
	id d = M4(@"MTL4ComputePipelineDescriptor");
	[d setValue:fn(l, name) forKey:@"computeFunctionDescriptor"];
	if (threads) [d setValue:@(threads) forKey:@"maxTotalThreadsPerThreadgroup"];
	return d;
}

static id render(id<MTLLibrary> l, MTLPixelFormat f)
{
	id d = M4(@"MTL4RenderPipelineDescriptor");
	[d setValue:fn(l, @"vs") forKey:@"vertexFunctionDescriptor"];
	[d setValue:fn(l, @"fs") forKey:@"fragmentFunctionDescriptor"];
	[[d valueForKey:@"colorAttachments"][0] setValue:@(f) forKey:@"pixelFormat"];
	return d;
}

static id<MC4Serializer> serializer(id<MTLDevice> dev, NSUInteger configuration)
{
	id sd = M4(@"MTL4PipelineDataSetSerializerDescriptor");
	[sd setValue:@(configuration) forKey:@"configuration"];
	return [DEV4(dev) newPipelineDataSetSerializerWithDescriptor:sd];
}

static id<MC4Compiler> compiler(id<MTLDevice> dev, id<MC4Serializer> s, NSError** err)
{
	id cd = M4(@"MTL4CompilerDescriptor");
	[cd setValue:s forKey:@"pipelineDataSetSerializer"];
	return [DEV4(dev) newCompilerWithDescriptor:cd error:err];
}

// a[i] = i, then the pipeline (addk with k = 5 in buffer 1), checked on the CPU
static NSString* run_compute(id<MTLDevice> dev, id<MTLComputePipelineState> p, uint32_t (^want)(uint32_t))
{
	const int n = 256;
	id<MTLBuffer> a = mc_buf(dev, n * 4);
	for (int i = 0; i < n; i++) ((uint32_t*)a.contents)[i] = i;
	uint32_t k = 5;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:a offset:0 atIndex:0];
	[ce setBytes:&k length:4 atIndex:1];
	[ce dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	if (e) return e;
	for (int i = 0; i < n; i++)
		if (((uint32_t*)a.contents)[i] != want(i))
			return [NSString stringWithFormat:@"a[%d] = %u, want %u", i, ((uint32_t*)a.contents)[i], want(i)];
	return nil;
}

static id binary_fn(id<MTLLibrary> l, NSString* name)
{
	id d = M4(@"MTL4BinaryFunctionDescriptor");
	[d setValue:fn(l, name) forKey:@"functionDescriptor"];
	return d;
}

static id binary_linking(id bf)
{
	id dyn = M4(@"MTL4PipelineStageDynamicLinkingDescriptor");
	[dyn setValue:@[ bf ] forKey:@"binaryLinkedFunctions"];
	return dyn;
}

static id callf(id<MTLLibrary> l)
{
	id d = compute(l, @"callf", 0);
	[d setValue:@YES forKey:@"supportBinaryLinking"];
	return d;
}

// a[i] = i, then callf with a one-entry visible function table holding handle h, checked on the CPU
static NSString* run_handle(id<MTLDevice> dev, id<MTLComputePipelineState> p, id<MTLFunctionHandle> h,
                            uint32_t (^want)(uint32_t))
{
	const int n = 256;
	MTLVisibleFunctionTableDescriptor* vd = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
	vd.functionCount = 1;
	id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:vd];
	if (!t) return @"no visible function table";
	[t setFunction:h atIndex:0];
	id<MTLBuffer> a = mc_buf(dev, n * 4);
	for (int i = 0; i < n; i++) ((uint32_t*)a.contents)[i] = i;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:a offset:0 atIndex:0];
	[ce setVisibleFunctionTable:t atBufferIndex:1];
	[ce dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	if (e) return e;
	for (int i = 0; i < n; i++)
		if (((uint32_t*)a.contents)[i] != want(i))
			return [NSString stringWithFormat:@"a[%d] = %u, want %u", i, ((uint32_t*)a.contents)[i], want(i)];
	return nil;
}

// run_handle with the pipeline state's handle of binary function bf
static NSString* run_table(id<MTLDevice> dev, id<MTLComputePipelineState> p, id bf, uint32_t (^want)(uint32_t))
{
	id<MTLFunctionHandle> h = [(id<MC4PipelineState>)p functionHandleWithBinaryFunction:bf];
	if (!h) return @"no function handle for the binary function";
	return run_handle(dev, p, h, want);
}

static NSURL* tmp_url(NSString* name)
{
	return [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:name]];
}

MC_TEST(mtl4, serializer_script, "MTLDevice newPipelineDataSetSerializerWithDescriptor:;"
        "MTL4PipelineDataSetSerializerDescriptor setConfiguration:;MTL4CompilerDescriptor setPipelineDataSetSerializer:;"
        "MTL4PipelineDataSetSerializer serializeAsPipelinesScriptWithError:") {
	MCStatus st = need_mtl4(dev, detail);
	if (st != MC_PASS) return st;
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	MC_NOTNIL(l, err);
	id<MC4Serializer> s = serializer(dev, CAPTURE_DESCRIPTORS);
	MC_NOTNIL(s, nil);
	id<MC4Compiler> c = compiler(dev, s, &err);
	MC_NOTNIL(c, err);
	MC_NOTNIL([c newComputePipelineStateWithDescriptor:compute(l, @"addk", 64) compilerTaskOptions:nil error:&err], err);
	id sp = M4(@"MTL4SpecializedFunctionDescriptor");
	[sp setValue:fn(l, @"addc") forKey:@"functionDescriptor"];
	MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
	uint32_t seven = 7;
	[cv setConstantValue:&seven type:MTLDataTypeUInt atIndex:0];
	[sp setValue:cv forKey:@"constantValues"];
	id sd = M4(@"MTL4ComputePipelineDescriptor");
	[sd setValue:sp forKey:@"computeFunctionDescriptor"];
	id<MTLComputePipelineState> sps = [c newComputePipelineStateWithDescriptor:sd compilerTaskOptions:nil error:&err];
	MC_NOTNIL(sps, err);
	MC_NOTNIL([c newRenderPipelineStateWithDescriptor:render(l, MTLPixelFormatRGBA8Unorm) compilerTaskOptions:nil error:&err], err);
	// the same pipeline again is one entry
	MC_NOTNIL([c newComputePipelineStateWithDescriptor:compute(l, @"addk", 64) compilerTaskOptions:nil error:&err], err);
	NSData* js = [s serializeAsPipelinesScriptWithError:&err];
	MC_NOTNIL(js, err);
	NSDictionary* j = [NSJSONSerialization JSONObjectWithData:js options:0 error:&err];
	MC_NOTNIL(j, err);
	[detail appendFormat:@"%lu bytes ", (unsigned long)js.length];
	MC_CHECK([j[@"libraries"] count] == 1, @"libraries %@", j[@"libraries"]);
	NSString* lib = j[@"libraries"][0][@"label"];
	NSMutableDictionary* names = [NSMutableDictionary new];
	for (NSDictionary* f in j[@"function_descriptors"][@"library_function_descriptors"]) {
		MC_CHECK([f[@"library"] isEqual:lib], @"function %@", f);
		names[f[@"label"]] = f[@"name"];
	}
	NSArray* cps = j[@"pipeline_descriptors"][@"compute_pipeline_descriptors"];
	NSArray* rps = j[@"pipeline_descriptors"][@"render_pipeline_descriptors"];
	MC_CHECK(cps.count == 2 && rps.count == 1, @"%lu compute, %lu render pipelines", (unsigned long)cps.count, (unsigned long)rps.count);
	MC_CHECK([names[cps[0][@"compute_function_descriptor"]] isEqual:@"addk"], @"%@", cps[0]);
	MC_CHECK([cps[0][@"max_total_threads_per_threadgroup"] intValue] == 64, @"%@", cps[0]);
	NSDictionary* spec = j[@"function_descriptors"][@"specialized_function_descriptors"][0];
	MC_CHECK([spec[@"label"] isEqual:cps[1][@"compute_function_descriptor"]], @"%@ / %@", spec, cps[1]);
	MC_CHECK([names[spec[@"function_descriptor"]] isEqual:@"addc"], @"%@", spec);
	NSDictionary* k = spec[@"constant_values"][0];
	MC_CHECK([k[@"id_type"] isEqual:@"FunctionConstantIndex"] && [k[@"id"][@"data"] intValue] == 0 &&
	             [k[@"value_type"] isEqual:@"ConstantUInt"] && [k[@"value"][@"data"] intValue] == 7, @"%@", k);
	MC_CHECK([names[rps[0][@"vertex_function_descriptor"]] isEqual:@"vs"] &&
	             [names[rps[0][@"fragment_function_descriptor"]] isEqual:@"fs"] &&
	             [rps[0][@"color_attachments"][0][@"pixel_format"] isEqual:@"RGBA8Unorm"], @"%@", rps[0]);
	// no archive from a serializer that captures descriptors only
	MC_CHECK(![s serializeAsArchiveAndFlushToURL:tmp_url(@"mtlcov-descriptors-only.mtl4a") error:&err], @"archived");
	MC_CHECK([err.domain isEqual:MTLBinaryArchiveDomain] && err.code == MTLBinaryArchiveErrorUnexpectedElement, @"%@", err);
	NSString* e = run_compute(dev, sps, ^uint32_t(uint32_t i) { return i + 7; });
	MC_CHECK(!e, @"specialized: %@", e);
	return MC_PASS;
}

MC_TEST(mtl4, archive_compute, "MTL4PipelineDataSetSerializer serializeAsArchiveAndFlushToURL:error:;"
        "MTLDevice newArchiveWithURL:error:;MTL4Archive newComputePipelineStateWithDescriptor:error:;"
        "MTL4Archive newComputePipelineStateWithDescriptor:dynamicLinkingDescriptor:error:") {
	MCStatus st = need_mtl4(dev, detail);
	if (st != MC_PASS) return st;
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	MC_NOTNIL(l, err);
	id<MTLLibrary> l2 = mc_lib(dev, SRC2, &err);
	MC_NOTNIL(l2, err);
	id<MC4Serializer> s = serializer(dev, CAPTURE_BINARIES);
	NSURL* url = tmp_url(@"mtlcov-compute.mtl4a");
	MC_CHECK(![s serializeAsArchiveAndFlushToURL:url error:&err], @"an empty archive was written");
	MC_CHECK([err.domain isEqual:MTLBinaryArchiveDomain] && err.code == MTLBinaryArchiveErrorInvalidFile, @"%@", err);
	id<MC4Compiler> c = compiler(dev, s, &err);
	MC_NOTNIL(c, err);
	MC_NOTNIL([c newComputePipelineStateWithDescriptor:compute(l, @"addk", 128) compilerTaskOptions:nil error:&err], err);
	MC_NOTNIL([c newComputePipelineStateWithDescriptor:compute(l2, @"twice", 0) compilerTaskOptions:nil error:&err], err);
	MC_CHECK([s serializeAsArchiveAndFlushToURL:url error:&err], @"%@", err);
	id<MC4Archive> a = [DEV4(dev) newArchiveWithURL:url error:&err];
	MC_NOTNIL(a, err);
	a.label = @"mtlcov";
	MC_CHECK([a.label isEqual:@"mtlcov"], @"label %@", a.label);
	// the archived pipelines, from new descriptors equal to the archived ones, run
	id<MTLComputePipelineState> p = [a newComputePipelineStateWithDescriptor:compute(l, @"addk", 128) error:&err];
	MC_NOTNIL(p, err);
	NSString* e = run_compute(dev, p, ^uint32_t(uint32_t i) { return i + 5; });
	MC_CHECK(!e, @"addk: %@", e);
	id dyn = M4(@"MTL4PipelineStageDynamicLinkingDescriptor");
	MC_NOTNIL([a newComputePipelineStateWithDescriptor:compute(l, @"addk", 128) dynamicLinkingDescriptor:dyn error:&err], err);
	id<MTLComputePipelineState> p2 = [a newComputePipelineStateWithDescriptor:compute(l2, @"twice", 0) error:&err];
	MC_NOTNIL(p2, err);
	e = run_compute(dev, p2, ^uint32_t(uint32_t i) { return i * 2; });
	MC_CHECK(!e, @"twice: %@", e);
	// pipelines it does not hold: another function, another value
	err = nil;
	MC_CHECK(![a newComputePipelineStateWithDescriptor:compute(l, @"times3", 0) error:&err], @"times3 found");
	MC_CHECK(err && [err.domain isEqual:@"CompilerError"] && err.code == 1, @"miss error %@", err);
	err = nil;
	MC_CHECK(![a newComputePipelineStateWithDescriptor:compute(l, @"addk", 64) error:&err], @"a 64-thread addk found");
	MC_CHECK(err && [err.domain isEqual:@"CompilerError"] && err.code == 1, @"miss error %@", err);
	return MC_PASS;
}

MC_TEST(mtl4, archive_render, "MTL4Archive newRenderPipelineStateWithDescriptor:error:;"
        "MTL4Archive newRenderPipelineStateWithDescriptor:dynamicLinkingDescriptor:error:") {
	MCStatus st = need_mtl4(dev, detail);
	if (st != MC_PASS) return st;
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	MC_NOTNIL(l, err);
	id<MC4Serializer> s = serializer(dev, CAPTURE_DESCRIPTORS | CAPTURE_BINARIES);
	id<MC4Compiler> c = compiler(dev, s, &err);
	MC_NOTNIL(c, err);
	MC_NOTNIL([c newRenderPipelineStateWithDescriptor:render(l, MTLPixelFormatRGBA8Unorm) compilerTaskOptions:nil error:&err], err);
	NSURL* url = tmp_url(@"mtlcov-render.mtl4a");
	MC_CHECK([s serializeAsArchiveAndFlushToURL:url error:&err], @"%@", err);
	MC_NOTNIL([s serializeAsPipelinesScriptWithError:&err], err);
	id<MC4Archive> a = [DEV4(dev) newArchiveWithURL:url error:&err];
	MC_NOTNIL(a, err);
	id<MTLRenderPipelineState> p = [a newRenderPipelineStateWithDescriptor:render(l, MTLPixelFormatRGBA8Unorm) error:&err];
	MC_NOTNIL(p, err);
	id dyn = M4(@"MTL4RenderPipelineDynamicLinkingDescriptor");
	MC_NOTNIL([a newRenderPipelineStateWithDescriptor:render(l, MTLPixelFormatRGBA8Unorm) dynamicLinkingDescriptor:dyn error:&err], err);
	err = nil;
	MC_CHECK(![a newRenderPipelineStateWithDescriptor:render(l, MTLPixelFormatBGRA8Unorm) error:&err], @"a BGRA8 pipeline found");
	MC_CHECK(err && [err.domain isEqual:@"CompilerError"] && err.code == 1, @"%@", err);
	id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget);
	MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = t;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:p];
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	NSUInteger wrong = mc_count_wrong_rgba8(t, 0xffff8040u, 2);  // RGBA (0.25, 0.5, 1, 1) little-endian
	MC_CHECK(wrong == 0, @"%lu of %d texels wrong, (0,0) = %08x", (unsigned long)wrong, 32 * 32, mc_texel_rgba8(t, 0, 0));
	return MC_PASS;
}

MC_TEST(mtl4, archive_binary_function, "MTL4Archive newBinaryFunctionWithDescriptor:error:") {
	MCStatus st = need_mtl4(dev, detail);
	if (st != MC_PASS) return st;
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC_BF, &err);
	MC_NOTNIL(l, err);
	id<MC4Serializer> s = serializer(dev, CAPTURE_DESCRIPTORS | CAPTURE_BINARIES);
	id<MC4Compiler> c = compiler(dev, s, &err);
	MC_NOTNIL(c, err);
	// a binary function alone is an archive's item
	MC_NOTNIL([c newBinaryFunctionWithDescriptor:binary_fn(l, @"op3") compilerTaskOptions:nil error:&err], err);
	NSURL* url = tmp_url(@"mtlcov-binary.mtl4a");
	MC_CHECK([s serializeAsArchiveAndFlushToURL:url error:&err], @"%@", err);
	NSData* js = [s serializeAsPipelinesScriptWithError:&err];
	MC_NOTNIL(js, err);
	NSDictionary* j = [NSJSONSerialization JSONObjectWithData:js options:0 error:&err];
	MC_NOTNIL(j, err);
	NSArray* bfs = j[@"binary_function_descriptors"];
	NSArray* fds = j[@"function_descriptors"][@"library_function_descriptors"];
	MC_CHECK(bfs.count == 1 && [bfs[0] count] == 1, @"binary functions %@", bfs);
	NSUInteger at = [fds indexOfObjectPassingTest:^BOOL(NSDictionary* f, NSUInteger i, BOOL* stop) {
		return [f[@"label"] isEqual:bfs[0][@"function_descriptor"]];
	}];
	MC_CHECK(at != NSNotFound && [fds[at][@"name"] isEqual:@"op3"], @"%@ / %@", bfs, fds);
	// from the archive: the binary function it holds, and the error of one it does not
	id<MC4Archive> a = [DEV4(dev) newArchiveWithURL:url error:&err];
	MC_NOTNIL(a, err);
	id<MC4BinaryFunction> abf = [a newBinaryFunctionWithDescriptor:binary_fn(l, @"op3") error:&err];
	MC_NOTNIL(abf, err);
	MC_CHECK([abf.name isEqual:@"op3"] && abf.functionType == MTLFunctionTypeVisible, @"%@ type %lu", abf.name,
	         (unsigned long)abf.functionType);
	err = nil;
	MC_CHECK(![a newBinaryFunctionWithDescriptor:binary_fn(l, @"op5") error:&err], @"op5 found");
	MC_CHECK(err && [err.domain isEqual:@"CompilerError"] && err.code == 1, @"miss error %@", err);
	return MC_PASS;
}

MC_TEST(mtl4, archive_binary_linked, "MTLComputePipelineState functionHandleWithBinaryFunction:") {
	MCStatus st = need_mtl4(dev, detail);
	if (st != MC_PASS) return st;
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC_BF, &err);
	MC_NOTNIL(l, err);
	id<MC4Serializer> s = serializer(dev, CAPTURE_BINARIES);
	id<MC4Compiler> c = compiler(dev, s, &err);
	MC_NOTNIL(c, err);
	id bf = [c newBinaryFunctionWithDescriptor:binary_fn(l, @"op3") compilerTaskOptions:nil error:&err];
	MC_NOTNIL(bf, err);
	MC_NOTNIL([c newComputePipelineStateWithDescriptor:callf(l) dynamicLinkingDescriptor:binary_linking(bf)
	                                compilerTaskOptions:nil error:&err], err);
	NSURL* url = tmp_url(@"mtlcov-binary-linked.mtl4a");
	MC_CHECK([s serializeAsArchiveAndFlushToURL:url error:&err], @"%@", err);
	// the binary function and the pipeline that links it, both from the archive, run
	id<MC4Archive> a = [DEV4(dev) newArchiveWithURL:url error:&err];
	MC_NOTNIL(a, err);
	id abf = [a newBinaryFunctionWithDescriptor:binary_fn(l, @"op3") error:&err];
	MC_NOTNIL(abf, err);
	id<MTLComputePipelineState> p = [a newComputePipelineStateWithDescriptor:callf(l) dynamicLinkingDescriptor:binary_linking(abf)
	                                                                   error:&err];
	MC_NOTNIL(p, err);
	NSString* e = run_table(dev, p, abf, ^uint32_t(uint32_t i) { return i * 3; });
	MC_CHECK(!e, @"op3: %@", e);
	return MC_PASS;
}

MC_TEST(mtl4, archive_errors, "MTLDevice newArchiveWithURL:error:") {
	MCStatus st = need_mtl4(dev, detail);
	if (st != MC_PASS) return st;
	NSError* err = nil;
	MC_CHECK(![DEV4(dev) newArchiveWithURL:tmp_url(@"mtlcov-no-such-archive.mtl4a") error:&err], @"a missing file opened");
	MC_CHECK([err.domain isEqual:MTLBinaryArchiveDomain] && err.code == MTLBinaryArchiveErrorInvalidFile, @"%@", err);
	NSURL* junk = tmp_url(@"mtlcov-junk.mtl4a");
	[[@"not an archive" dataUsingEncoding:NSUTF8StringEncoding] writeToURL:junk atomically:YES];
	err = nil;
	MC_CHECK(![DEV4(dev) newArchiveWithURL:junk error:&err], @"junk opened");
	MC_CHECK([err.domain isEqual:MTLBinaryArchiveDomain] && err.code == MTLBinaryArchiveErrorInvalidFile, @"%@", err);
	return MC_PASS;
}

// A pipeline-independent binary function: op5, made with MTL4BinaryFunctionOptionPipelineIndependent, has one handle
// from the device that the tables of two pipeline states take (one links only op5, the other op3 first); op3, made
// without the option, has none.
MC_TEST(mtl4, independent_binary_function, "MTLDevice functionHandleWithBinaryFunction:") {
	MCStatus st = need_mtl4(dev, detail);
	if (st != MC_PASS) return st;
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC_BF, &err);
	MC_NOTNIL(l, err);
	id<MC4Compiler> c = compiler(dev, nil, &err);
	MC_NOTNIL(c, err);
	id d5 = binary_fn(l, @"op5");
	[d5 setValue:@(1 << 1) forKey:@"options"];  // MTL4BinaryFunctionOptionPipelineIndependent
	id op5 = [c newBinaryFunctionWithDescriptor:d5 compilerTaskOptions:nil error:&err];
	MC_NOTNIL(op5, err);
	id op3 = [c newBinaryFunctionWithDescriptor:binary_fn(l, @"op3") compilerTaskOptions:nil error:&err];
	MC_NOTNIL(op3, err);
	id<MTLFunctionHandle> h = [DEV4(dev) functionHandleWithBinaryFunction:op5];
	MC_CHECK(h, @"no pipeline-independent handle of op5");
	MC_CHECK(![DEV4(dev) functionHandleWithBinaryFunction:op3], @"a pipeline-independent handle of op3, made without "
	                                                            @"the option");
	NSArray* sets = @[ @[ op5 ], @[ op3, op5 ] ];
	for (NSArray* fs in sets) {
		id dyn = M4(@"MTL4PipelineStageDynamicLinkingDescriptor");
		[dyn setValue:fs forKey:@"binaryLinkedFunctions"];
		id<MTLComputePipelineState> p = [c newComputePipelineStateWithDescriptor:callf(l) dynamicLinkingDescriptor:dyn
		                                                     compilerTaskOptions:nil error:&err];
		MC_NOTNIL(p, err);
		NSString* e = run_handle(dev, p, h, ^uint32_t(uint32_t i) { return i + 5; });
		MC_CHECK(!e, @"op5 linked at %lu: %@", (unsigned long)[fs indexOfObject:op5], e);
	}
	return MC_PASS;
}

// A stitched binary function: st4_combo(x) = st4_twice(st4_add3(x)), an MTL4StitchedFunctionDescriptor over two
// [[stitchable]] functions, linked as callf's binary function and called through its table
static NSString* const SRC_ST4 = MC_MSL
	@"[[stitchable]] uint st4_add3(uint x) { return x + 3u; }\n"
	@"[[stitchable]] uint st4_twice(uint x) { return 2u * x; }\n"
	@"kernel void callf(device uint* a [[buffer(0)]], visible_function_table<uint(uint)> t [[buffer(1)]],\n"
	@"                  uint i [[thread_position_in_grid]]) { a[i] = t[0](a[i]); }\n";

MC_TEST(mtl4, stitched_binary_linked, "MTL4StitchedFunctionDescriptor setFunctionGraph:;"
        "MTL4StitchedFunctionDescriptor setFunctionDescriptors:") {
	MCStatus st = need_mtl4(dev, detail);
	if (st != MC_PASS) return st;
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC_ST4, &err);
	MC_NOTNIL(l, err);
	MTLFunctionStitchingInputNode* x = [[MTLFunctionStitchingInputNode alloc] initWithArgumentIndex:0];
	MTLFunctionStitchingFunctionNode* add = [[MTLFunctionStitchingFunctionNode alloc] initWithName:@"st4_add3"
	                                                                                    arguments:@[ x ]
	                                                                          controlDependencies:@[]];
	MTLFunctionStitchingFunctionNode* twice = [[MTLFunctionStitchingFunctionNode alloc] initWithName:@"st4_twice"
	                                                                                      arguments:@[ add ]
	                                                                            controlDependencies:@[]];
	MTLFunctionStitchingGraph* g = [[MTLFunctionStitchingGraph alloc] initWithFunctionName:@"st4_combo"
	                                                                                  nodes:@[ add ]
	                                                                             outputNode:twice
	                                                                             attributes:@[]];
	id sf = M4(@"MTL4StitchedFunctionDescriptor");
	[sf setValue:g forKey:@"functionGraph"];
	[sf setValue:@[ fn(l, @"st4_add3"), fn(l, @"st4_twice") ] forKey:@"functionDescriptors"];
	id bd = M4(@"MTL4BinaryFunctionDescriptor");
	[bd setValue:sf forKey:@"functionDescriptor"];
	id<MC4Compiler> c = compiler(dev, nil, &err);
	MC_NOTNIL(c, err);
	id bf = [c newBinaryFunctionWithDescriptor:bd compilerTaskOptions:nil error:&err];
	MC_NOTNIL(bf, err);
	id<MTLComputePipelineState> p = [c newComputePipelineStateWithDescriptor:callf(l)
	                                                dynamicLinkingDescriptor:binary_linking(bf)
	                                                     compilerTaskOptions:nil error:&err];
	MC_NOTNIL(p, err);
	NSString* e = run_table(dev, p, bf, ^uint32_t(uint32_t i) { return 2 * (i + 3); });
	MC_CHECK(!e, @"st4_combo: %@", e);
	return MC_PASS;
}

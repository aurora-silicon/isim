// MetalCoverage: shader reflection: what a pipeline or a library says of its functions' buffers, textures, samplers and
// threadgroup memory. The expected values come from the shader source below (names, indices, access) and from the
// Metal Shading Language's size and alignment rules, which static_asserts in the source hold the compiler to; what each
// property means is in the SDK's MTLArgument.h, MTLRenderPipeline.h and MTLLibrary.h.
#import "mtlcov.h"

#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// ---- a list of bindings as text, one line each, by kind and index: the whole answer is compared at once

static NSString* data_type(MTLDataType t) {
	switch ((NSUInteger)t) {
	case MTLDataTypeStruct: return @"struct";
	case MTLDataTypeArray: return @"array";
	case MTLDataTypeFloat: return @"float";
	case MTLDataTypeFloat2: return @"float2";
	case MTLDataTypeFloat3: return @"float3";
	case MTLDataTypeFloat4: return @"float4";
	case MTLDataTypeFloat4x4: return @"float4x4";
	case MTLDataTypeHalf: return @"half";
	case MTLDataTypeHalf4: return @"half4";
	case MTLDataTypeInt: return @"int";
	case MTLDataTypeUInt: return @"uint";
	case MTLDataTypeUInt2: return @"uint2";
	case MTLDataTypeBool: return @"bool";
	case MTLDataTypeTexture: return @"texture";
	case MTLDataTypeSampler: return @"sampler";
	case MTLDataTypePointer: return @"pointer";
	}
	return [NSString stringWithFormat:@"type%lu", (unsigned long)t];
}

static NSString* access_name(NSUInteger a) {
	return a == 0 ? @"read" : a == 1 ? @"readwrite" : a == 2 ? @"write" : [NSString stringWithFormat:@"access%lu", (unsigned long)a];
}

static NSString* texture_name(MTLTextureType t) {
	return t == MTLTextureType2D ? @"2d" : t == MTLTextureTypeCube ? @"cube" : [NSString stringWithFormat:@"dim%lu", (unsigned long)t];
}

static NSString* struct_text(MTLStructType* s);

static NSString* array_text(MTLArrayType* a) {
	NSString* e = a.elementArrayType ? array_text(a.elementArrayType)
		: a.elementStructType ? struct_text(a.elementStructType) : data_type(a.elementType);
	return [NSString stringWithFormat:@"%@[%lu/%lu]", e, (unsigned long)a.arrayLength, (unsigned long)a.stride];
}

// "name@offset type"; a pointer, texture or sampler of an argument buffer: "name#id type" (its offset is the GPU's)
static NSString* struct_text(MTLStructType* s) {
	NSMutableArray* parts = [NSMutableArray new];
	for (MTLStructMember* m in s.members) {
		NSString* t = data_type(m.dataType);
		BOOL ref = m.dataType == MTLDataTypePointer || m.dataType == MTLDataTypeTexture || m.dataType == MTLDataTypeSampler;
		MTLPointerType* p = m.pointerType;
		MTLTextureReferenceType* x = m.textureReferenceType;
		if (m.arrayType) t = array_text(m.arrayType);
		else if (m.structType) t = struct_text(m.structType);
		else if (p) t = [NSString stringWithFormat:@"pointer %@ align %lu size %lu %@", access_name(p.access), (unsigned long)p.alignment,
		                 (unsigned long)p.dataSize, p.elementStructType ? struct_text(p.elementStructType) : data_type(p.elementType)];
		else if (x) t = [NSString stringWithFormat:@"texture %@ %@ %@%@", access_name(x.access), texture_name(x.textureType),
		                 data_type(x.textureDataType), x.isDepthTexture ? @" depth" : @""];
		[parts addObject:ref ? [NSString stringWithFormat:@"%@#%lu %@", m.name, (unsigned long)m.argumentIndex, t]
		                     : [NSString stringWithFormat:@"%@@%lu %@", m.name, (unsigned long)m.offset, t]];
	}
	return [NSString stringWithFormat:@"{%@}", [parts componentsJoinedByString:@", "]];
}

static NSString* line(NSString* kind, NSUInteger index, NSString* name, NSUInteger access, BOOL used, NSString* rest) {
	return [NSString stringWithFormat:@"%@ %lu %@ %@ %@%@", kind, (unsigned long)index, name, access_name(access),
	        used ? @"used" : @"unused", rest];
}

static NSString* sized(NSUInteger align, NSUInteger size) {
	return [NSString stringWithFormat:@" align %lu size %lu", (unsigned long)align, (unsigned long)size];
}

static NSString* textured(MTLTextureType t, MTLDataType d, NSUInteger n, BOOL depth) {
	return [NSString stringWithFormat:@" %@ %@%@%@", texture_name(t), data_type(d),
	        n > 1 ? [NSString stringWithFormat:@"[%lu]", (unsigned long)n] : @"", depth ? @" depth" : @""];
}

static NSString* sorted(NSArray* list, NSString* (^text)(id)) {
	NSArray* s = [list sortedArrayWithOptions:NSSortStable usingComparator:^(id a, id b) {
		NSUInteger x = [(id<MTLBinding>)a type] * 1000 + [(id<MTLBinding>)a index], y = [(id<MTLBinding>)b type] * 1000 + [(id<MTLBinding>)b index];
		return x < y ? NSOrderedAscending : x > y ? NSOrderedDescending : NSOrderedSame;
	}];
	NSMutableArray* l = [NSMutableArray new];
	for (id b in s) [l addObject:text(b)];
	return [l componentsJoinedByString:@"\n"];
}

static NSString* bindings(NSArray<id<MTLBinding>>* list) {
	return sorted(list, ^(id<MTLBinding> b) {
		if (b.type == MTLBindingTypeBuffer) {
			id<MTLBufferBinding> u = (id<MTLBufferBinding>)b;
			return line(@"buffer", b.index, b.name, b.access, b.used, [NSString stringWithFormat:@"%@ %@%@",
			            sized(u.bufferAlignment, u.bufferDataSize), data_type(u.bufferDataType),
			            u.bufferStructType ? struct_text(u.bufferStructType) : @""]);
		}
		if (b.type == MTLBindingTypeThreadgroupMemory) {
			id<MTLThreadgroupBinding> g = (id<MTLThreadgroupBinding>)b;
			return line(@"threadgroup", b.index, b.name, b.access, b.used, sized(g.threadgroupMemoryAlignment, g.threadgroupMemoryDataSize));
		}
		if (b.type == MTLBindingTypeTexture) {
			id<MTLTextureBinding> t = (id<MTLTextureBinding>)b;
			return line(@"texture", b.index, b.name, b.access, b.used,
			            textured(t.textureType, t.textureDataType, t.arrayLength, t.isDepthTexture));
		}
		if (b.type == MTLBindingTypeSampler) return line(@"sampler", b.index, b.name, b.access, b.used, @"");
		if (b.type == MTLBindingTypeObjectPayload) {
			id<MTLObjectPayloadBinding> o = (id<MTLObjectPayloadBinding>)b;	// its index has no meaning
			return line(@"payload", 0, b.name, b.access, b.used, sized(o.objectPayloadAlignment, o.objectPayloadDataSize));
		}
		return line([NSString stringWithFormat:@"kind%ld", (long)b.type], b.index, b.name, b.access, b.used, @"");
	});
}

// the same of the arguments API that bindings replaced
static NSString* arguments(NSArray<MTLArgument*>* list) {
	return sorted(list, ^(MTLArgument* a) {
		if (a.type == MTLArgumentTypeBuffer)
			return line(@"buffer", a.index, a.name, a.access, a.active, [NSString stringWithFormat:@"%@ %@%@",
			            sized(a.bufferAlignment, a.bufferDataSize), data_type(a.bufferDataType),
			            a.bufferStructType ? struct_text(a.bufferStructType) : @""]);
		if (a.type == MTLArgumentTypeThreadgroupMemory)
			return line(@"threadgroup", a.index, a.name, a.access, a.active, sized(a.threadgroupMemoryAlignment, a.threadgroupMemoryDataSize));
		if (a.type == MTLArgumentTypeTexture)
			return line(@"texture", a.index, a.name, a.access, a.active, textured(a.textureType, a.textureDataType, a.arrayLength, a.isDepthTexture));
		if (a.type == MTLArgumentTypeSampler) return line(@"sampler", a.index, a.name, a.access, a.active, @"");
		return line([NSString stringWithFormat:@"kind%lu", (unsigned long)a.type], a.index, a.name, a.access, a.active, @"");
	});
}

// nil when they are the same, else the first line that is not
static NSString* differs(NSString* got, NSString* want) {
	if ([got isEqualToString:want]) return nil;
	NSArray *g = [got componentsSeparatedByString:@"\n"], *w = [want componentsSeparatedByString:@"\n"];
	for (NSUInteger i = 0; i < MAX(g.count, w.count); i++) {
		NSString *a = i < g.count ? g[i] : @"(none)", *b = i < w.count ? w[i] : @"(none)";
		if (![a isEqualToString:b]) return [NSString stringWithFormat:@"line %lu is \"%@\", not \"%@\"", (unsigned long)i, a, b];
	}
	return @"?";
}
#define SAME(got, want, what) do { NSString* d_ = differs(got, want); if (d_) MC_FAILF(@"%@: %@", what, d_); } while (0)

// ---- the shaders

#define PART "{uv@0 float2, n@8 float3}"
static NSString* const STRUCTS = MC_MSL
	"struct Part { float2 uv; packed_float3 n; };\n"
	"static_assert(sizeof(Part) == 24 && alignof(Part) == 8, \"Part\");\n"
	"struct Params { float4x4 m; float3 eye; half4 tint; uint flags; packed_float3 dir; float weights[3]; Part parts[2]; bool on; };\n"
	"static_assert(sizeof(Params) == 176 && alignof(Params) == 16, \"Params\");\n";

static NSString* const KERNEL =
	@"kernel void all(constant Params& params [[buffer(0)]], const device Part* src [[buffer(2)]], device uint* dst [[buffer(3)]],\n"
	"  constant float4& spare [[buffer(5)]], threadgroup float4* tg [[threadgroup(1)]], texture2d<float> tex [[texture(0)]],\n"
	"  texture2d<uint, access::write> out [[texture(1)]], array<texture2d<half>, 4> maps [[texture(2)]],\n"
	"  depth2d<float> shadow [[texture(8)]], texturecube<float> sky [[texture(9)]], sampler smp [[sampler(1)]],\n"
	"  uint i [[thread_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {\n"
	"  tg[l] = params.m * float4(params.eye, 1) + float4(params.tint) + float(params.flags) + params.weights[i % 3]\n"
	"    + float4(float3(params.dir), params.parts[i & 1].uv.x) + (params.on ? 1.0f : 0.0f);\n"
	"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
	"  float2 uv = src[i].uv;\n"
	"  float4 c = tg[l ^ 1] + tex.sample(smp, uv, level(0)) + float4(maps[i & 3].sample(smp, uv, level(0)));\n"
	"  c += shadow.sample(smp, uv, level(0)) + sky.sample(smp, float3(src[i].n), level(0));\n"
	"  dst[i] += uint(c.x);\n"
	"  out.write(uint4(c), uint2(i, 0)); }\n";

static NSString* const KERNEL_WANT =
	@"buffer 0 params read used align 16 size 176 struct{m@0 float4x4, eye@64 float3, tint@80 half4, flags@88 uint, dir@92 float3, "
	"weights@104 float[3/4], parts@120 " PART "[2/24], on@168 bool}\n"
	"buffer 2 src read used align 8 size 24 struct" PART "\n"
	"buffer 3 dst readwrite used align 4 size 4 uint\n"
	"buffer 5 spare read unused align 16 size 16 float4\n"
	"threadgroup 1 tg readwrite used align 16 size 16\n"
	"texture 0 tex read used 2d float\n"
	"texture 1 out write used 2d uint\n"
	"texture 2 maps read used 2d half[4]\n"
	"texture 8 shadow read used 2d float depth\n"
	"texture 9 sky read used cube float\n"
	"sampler 1 smp read used";

static NSString* const DRAW =
	@"struct V { float4 p [[position]]; float2 uv; };\n"
	"vertex V vs(uint id [[vertex_id]], const device Part* verts [[buffer(0)]], constant float4x4& mvp [[buffer(3)]]) {\n"
	"  V v; v.p = mvp * float4(verts[id].uv, verts[id].n.z, 1); v.uv = verts[id].uv; return v; }\n"
	"fragment float4 fs(V in [[stage_in]], constant float4& tint [[buffer(0)]], texture2d<half> img [[texture(3)]],\n"
	"  sampler s [[sampler(2)]]) { return tint * float4(img.sample(s, in.uv)); }\n";
static NSString* const VS_WANT = @"buffer 0 verts read used align 8 size 24 struct" PART "\nbuffer 3 mvp read used align 16 size 64 float4x4";
static NSString* const FS_WANT = @"buffer 0 tint read used align 16 size 16 float4\ntexture 3 img read used 2d half\nsampler 2 s read used";

static const MTLPipelineOption ALL = MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo;

static id<MTLFunction> func(id<MTLDevice> dev, NSString* src, NSString* name, NSError** err) {
	return [mc_lib(dev, [STRUCTS stringByAppendingString:src], err) newFunctionWithName:name];
}

static MTLRenderPipelineDescriptor* draw_desc(id<MTLDevice> dev, NSError** err) {
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = func(dev, DRAW, @"vs", err);
	d.fragmentFunction = func(dev, DRAW, @"fs", err);
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	return d;
}

MC_TEST(reflect, compute, "MTLDevice newComputePipelineStateWithFunction:options:reflection:error:;"
	"MTLDevice newComputePipelineStateWithDescriptor:options:reflection:error:;MTLComputePipelineReflection bindings;"
	"MTLComputePipelineReflection arguments;MTLBinding name;MTLBinding type;MTLBinding access;MTLBinding index;MTLBinding used;"
	"MTLBinding argument;MTLBufferBinding bufferAlignment;MTLBufferBinding bufferDataSize;MTLBufferBinding bufferDataType;"
	"MTLBufferBinding bufferStructType;MTLThreadgroupBinding threadgroupMemoryAlignment;"
	"MTLThreadgroupBinding threadgroupMemoryDataSize;MTLTextureBinding textureType;MTLTextureBinding textureDataType;"
	"MTLTextureBinding depthTexture;MTLTextureBinding arrayLength;MTLStructType members;MTLStructMember name;"
	"MTLStructMember offset;MTLStructMember dataType;MTLStructMember structType;MTLStructMember arrayType;"
	"MTLArrayType elementType;MTLArrayType arrayLength;MTLArrayType stride;MTLArrayType elementStructType") {
	NSError* err = nil;
	id<MTLFunction> f = func(dev, KERNEL, @"all", &err);
	MC_NOTNIL(f, err);
	MTLComputePipelineReflection* r = nil;
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f options:ALL reflection:&r error:&err];
	MC_NOTNIL(p, err);
	MC_CHECK(r, @"no reflection");
	SAME(bindings(r.bindings), KERNEL_WANT, @"bindings");
	SAME(arguments(r.arguments), KERNEL_WANT, @"arguments");
	for (id<MTLBinding> b in r.bindings) MC_CHECK(b.isArgument, @"%@", b.name);
	MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
	d.computeFunction = f;
	r = nil;
	p = [dev newComputePipelineStateWithDescriptor:d options:ALL reflection:&r error:&err];
	MC_NOTNIL(p, err);
	SAME(bindings(r.bindings), KERNEL_WANT, @"from a descriptor");
	MTLStructType* s = nil;
	for (id<MTLBinding> b in r.bindings)
		if (b.type == MTLBindingTypeBuffer && b.index == 0) s = [(id<MTLBufferBinding>)b bufferStructType];
	MC_CHECK([s memberByName:@"flags"].offset == 88, @"%lu", (unsigned long)[s memberByName:@"flags"].offset);
	MC_CHECK(![s memberByName:@"nothing"], @"a member the struct does not have");
	return MC_PASS;
}

// bufferStructType "is nil unless you request buffer type information". Asked first of a function that no other test uses and that has
// another name in each run: Metal may keep, on disk too, what an earlier request for the same function brought. What it says after
// such a request is told in the result, no more.
MC_TEST(reflect, compute_binding_info_only, "MTLBufferBinding bufferStructType") {
	NSError* err = nil;
	NSString* name = [NSString stringWithFormat:@"all_%08x", arc4random()];
	NSString* src = [KERNEL stringByReplacingOccurrencesOfString:@"void all(" withString:[NSString stringWithFormat:@"void %@(", name]];
	id<MTLFunction> f = func(dev, src, name, &err);
	MC_NOTNIL(f, err);
	const MTLPipelineOption ask[] = { MTLPipelineOptionBindingInfo, ALL, MTLPipelineOptionBindingInfo };
	for (int k = 0; k < 3; k++) {
		MTLComputePipelineReflection* r = nil;
		id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f options:ask[k] reflection:&r error:&err];
		MC_NOTNIL(p, err);
		MC_CHECK(r.bindings.count == 11, @"%lu bindings", (unsigned long)r.bindings.count);
		id<MTLBufferBinding> u = nil;
		for (id<MTLBinding> b in r.bindings)
			if (b.type == MTLBindingTypeBuffer && b.index == 0) u = (id<MTLBufferBinding>)b;
		MC_CHECK(u.bufferDataType == MTLDataTypeStruct && u.bufferDataSize == 176 && u.bufferAlignment == 16, @"request %d: %@", k, u ? bindings(@[ u ]) : @"no buffer 0");
		if (k == 0) MC_CHECK(!u.bufferStructType, @"%@", struct_text(u.bufferStructType));
		if (k == 1) MC_CHECK(u.bufferStructType, @"asked for, but nil");
		if (k == 2) [detail appendString:u.bufferStructType ? @"after a request for types too, binding info alone brings the type" : @"nil after a request for types too"];
	}
	return MC_PASS;
}

MC_TEST(reflect, compute_async, "MTLDevice newComputePipelineStateWithFunction:options:completionHandler:;"
	"MTLDevice newComputePipelineStateWithDescriptor:options:completionHandler:") {
	NSError* err = nil;
	id<MTLFunction> f = func(dev, KERNEL, @"all", &err);
	MC_NOTNIL(f, err);
	MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
	d.computeFunction = f;
	for (int i = 0; i < 2; i++) {
		dispatch_semaphore_t done = dispatch_semaphore_create(0);
		__block NSString* got = nil;
		__block NSString* bad = nil;
		void (^h)(id<MTLComputePipelineState>, MTLComputePipelineReflection*, NSError*) =
			^(id<MTLComputePipelineState> p, MTLComputePipelineReflection* r, NSError* e) {
				got = bindings(r.bindings);
				if (!p) bad = e.localizedDescription ?: @"no state and no error";
				dispatch_semaphore_signal(done);
			};
		if (i) [dev newComputePipelineStateWithDescriptor:d options:ALL completionHandler:h];
		else [dev newComputePipelineStateWithFunction:f options:ALL completionHandler:h];
		MC_CHECK(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)), @"no answer within 10 s");
		MC_CHECK(!bad, @"%@", bad);
		SAME(got, KERNEL_WANT, i ? @"from a descriptor" : @"from a function");
	}
	return MC_PASS;
}

MC_TEST(reflect, argument_buffer, "MTLStructMember pointerType;MTLStructMember textureReferenceType;MTLStructMember argumentIndex;"
	"MTLPointerType elementType;MTLPointerType access;MTLPointerType alignment;MTLPointerType dataSize;"
	"MTLPointerType elementStructType;MTLTextureReferenceType textureType;MTLTextureReferenceType textureDataType;"
	"MTLTextureReferenceType access;MTLTextureReferenceType isDepthTexture") {
	NSError* err = nil;
	id<MTLFunction> f = func(dev,
		@"struct Args { device float4* p [[id(0)]]; texture2d<float> t [[id(1)]]; constant Part* q [[id(2)]]; sampler s [[id(3)]]; };\n"
		"kernel void args(constant Args& a [[buffer(6)]], device float4* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
		"  a.p[i] += 1; o[i] = o[i] * a.p[i] + a.t.sample(a.s, a.q[i].uv, level(0)); }\n", @"args", &err);
	MC_NOTNIL(f, err);
	MTLComputePipelineReflection* r = nil;
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f options:ALL reflection:&r error:&err];
	MC_NOTNIL(p, err);
	MTLStructType* s = nil;
	for (id<MTLBinding> b in r.bindings)
		if (b.type == MTLBindingTypeBuffer && b.index == 6) s = [(id<MTLBufferBinding>)b bufferStructType];
	SAME(struct_text(s), @"{p#0 pointer readwrite align 16 size 16 float4, t#1 texture read 2d float, "
	     "q#2 pointer read align 8 size 24 " PART ", s#3 sampler}", @"argument buffer");
	return MC_PASS;
}

MC_TEST(reflect, render, "MTLDevice newRenderPipelineStateWithDescriptor:options:reflection:error:;"
	"MTLRenderPipelineReflection vertexBindings;MTLRenderPipelineReflection fragmentBindings;"
	"MTLRenderPipelineReflection vertexArguments;MTLRenderPipelineReflection fragmentArguments") {
	NSError* err = nil;
	MTLRenderPipelineDescriptor* d = draw_desc(dev, &err);
	MC_NOTNIL(d.vertexFunction, err);
	MTLRenderPipelineReflection* r = nil;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d options:ALL reflection:&r error:&err];
	MC_NOTNIL(p, err);
	MC_CHECK(r, @"no reflection");
	SAME(bindings(r.vertexBindings), VS_WANT, @"vertex bindings");
	SAME(bindings(r.fragmentBindings), FS_WANT, @"fragment bindings");
	SAME(arguments(r.vertexArguments), VS_WANT, @"vertex arguments");
	SAME(arguments(r.fragmentArguments), FS_WANT, @"fragment arguments");
	MC_CHECK(!r.tileBindings.count && !r.objectBindings.count && !r.meshBindings.count, @"bindings of stages the pipeline has not");
	return MC_PASS;
}

MC_TEST(reflect, render_async, "MTLDevice newRenderPipelineStateWithDescriptor:options:completionHandler:") {
	NSError* err = nil;
	MTLRenderPipelineDescriptor* d = draw_desc(dev, &err);
	MC_NOTNIL(d.vertexFunction, err);
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	__block NSString *vs = nil, *fs = nil, *bad = nil;
	[dev newRenderPipelineStateWithDescriptor:d options:ALL completionHandler:^(id<MTLRenderPipelineState> p, MTLRenderPipelineReflection* r, NSError* e) {
		vs = bindings(r.vertexBindings), fs = bindings(r.fragmentBindings);
		if (!p) bad = e.localizedDescription ?: @"no state and no error";
		dispatch_semaphore_signal(done);
	}];
	MC_CHECK(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)), @"no answer within 10 s");
	MC_CHECK(!bad, @"%@", bad);
	SAME(vs, VS_WANT, @"vertex bindings");
	SAME(fs, FS_WANT, @"fragment bindings");
	return MC_PASS;
}

MC_TEST(reflect, mesh, "MTLDevice newRenderPipelineStateWithMeshDescriptor:options:reflection:error:;"
	"MTLRenderPipelineReflection objectBindings;MTLRenderPipelineReflection meshBindings;"
	"MTLObjectPayloadBinding objectPayloadAlignment;MTLObjectPayloadBinding objectPayloadDataSize") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple7] || [dev supportsFamily:MTLGPUFamilyMetal3]);
	NSString* src =
		@"struct P { uint a; float4 b; };\n"
		"static_assert(sizeof(P) == 32 && alignof(P) == 16, \"P\");\n"
		"struct V { float4 p [[position]]; float4 c [[flat]]; };\n"
		"using M = mesh<V, void, 3, 1, topology::triangle>;\n"
		"[[object]] void obj(object_data P& p [[payload]], mesh_grid_properties g, constant float4& seed [[buffer(2)]]) {\n"
		"  p.b = seed; p.a = uint(p.b.x); g.set_threadgroups_per_grid(uint3(1, 1, 1)); }\n"
		"[[mesh]] void msh(M m, const object_data P& p [[payload]], const device Part* v [[buffer(1)]], uint t [[thread_index_in_threadgroup]]) {\n"
		"  V o; o.p = float4(v[t].uv, 0, 1); o.c = p.b + float(p.a); m.set_vertex(t, o); m.set_index(t, t);\n"
		"  if (t == 0) m.set_primitive_count(1); }\n"
		"fragment float4 fs(V in [[stage_in]], constant float4& k [[buffer(4)]]) { return in.c * k; }\n";
	NSError* err = nil;
	MTLMeshRenderPipelineDescriptor* d = [MTLMeshRenderPipelineDescriptor new];
	d.objectFunction = func(dev, src, @"obj", &err);
	MC_NOTNIL(d.objectFunction, err);
	d.meshFunction = func(dev, src, @"msh", &err);
	d.fragmentFunction = func(dev, src, @"fs", &err);
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.maxTotalThreadsPerObjectThreadgroup = 1, d.maxTotalThreadsPerMeshThreadgroup = 3;
	MTLRenderPipelineReflection* r = nil;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithMeshDescriptor:d options:ALL reflection:&r error:&err];
	if (!p) MC_SKIPF(@"no such pipeline here: %@", err.localizedDescription);
	MC_CHECK(r, @"no reflection");
	SAME(bindings(r.objectBindings), @"buffer 2 seed read used align 16 size 16 float4\npayload 0 p readwrite used align 16 size 32", @"object bindings");
	SAME(bindings(r.meshBindings), @"buffer 1 v read used align 8 size 24 struct" PART "\npayload 0 p read used align 16 size 32", @"mesh bindings");
	SAME(bindings(r.fragmentBindings), @"buffer 4 k read used align 16 size 16 float4", @"fragment bindings");
	return MC_PASS;
}

// a tile function's imageblock is a binding too; what it says beside its name is not in the documentation, so only the
// buffer, the texture and the threadgroup memory are compared
static NSString* no_imageblock(NSString* text) {
	NSMutableArray* l = [NSMutableArray new];
	for (NSString* s in [text componentsSeparatedByString:@"\n"]) if (![s hasPrefix:@"kind16 "] && ![s hasPrefix:@"kind17 "]) [l addObject:s];
	return [l componentsJoinedByString:@"\n"];
}

MC_TEST(reflect, tile, "MTLDevice newRenderPipelineStateWithTileDescriptor:options:reflection:error:;"
	"MTLDevice newRenderPipelineStateWithTileDescriptor:options:completionHandler:;"
	"MTLRenderPipelineReflection tileBindings;MTLRenderPipelineReflection tileArguments") {
	NSError* err = nil;
	MTLTileRenderPipelineDescriptor* d = [MTLTileRenderPipelineDescriptor new];
	d.tileFunction = func(dev,
		@"struct COLORS { float4 a [[color(0)]]; };\n"
		"kernel void at(imageblock<COLORS> img, constant Params& params [[buffer(1)]], texture2d<float> tex [[texture(2)]],\n"
		"  ushort2 p [[thread_position_in_threadgroup]]) {\n"
		"  COLORS c = img.read(p); c.a += params.eye.x + tex.read(uint2(p)); img.write(c, p); }\n", @"at", &err);
	MC_NOTNIL(d.tileFunction, err);
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
	d.threadgroupSizeMatchesTileSize = YES;
	NSString* want = [[KERNEL_WANT componentsSeparatedByString:@"\n"][0] stringByReplacingOccurrencesOfString:@"buffer 0" withString:@"buffer 1"];
	want = [want stringByAppendingString:@"\ntexture 2 tex read used 2d float"];
	MTLRenderPipelineReflection* r = nil;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithTileDescriptor:d options:ALL reflection:&r error:&err];
	if (!p) MC_SKIPF(@"no such pipeline here: %@", err.localizedDescription);
	MC_CHECK(r, @"no reflection");
	SAME(no_imageblock(bindings(r.tileBindings)), want, @"tile bindings");
	SAME(no_imageblock(arguments(r.tileArguments)), want, @"tile arguments");
	MC_CHECK(!r.vertexBindings.count && !r.fragmentBindings.count, @"bindings of stages the pipeline has not");
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	__block NSString* got = nil;
	[dev newRenderPipelineStateWithTileDescriptor:d options:ALL completionHandler:^(id<MTLRenderPipelineState> q, MTLRenderPipelineReflection* a, NSError* e) {
		got = q ? bindings(a.tileBindings) : e.localizedDescription;
		dispatch_semaphore_signal(done);
	}];
	MC_CHECK(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)), @"no answer within 10 s");
	SAME(no_imageblock(got), want, @"async tile bindings");
	r = nil;
	p = [dev newRenderPipelineStateWithTileDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
	MC_NOTNIL(p, err);
	return MC_PASS;
}

// ---- what a function says of itself: its inputs, its patch, the constants it is specialized with

static NSString* attributes(NSArray* list) {	// MTLVertexAttribute and MTLAttribute have the same properties
	NSMutableArray* l = [NSMutableArray new];
	for (MTLVertexAttribute* a in [list sortedArrayUsingDescriptors:@[ [NSSortDescriptor sortDescriptorWithKey:@"attributeIndex" ascending:YES] ]])
		[l addObject:[NSString stringWithFormat:@"%lu %@ %@%@%@%@", (unsigned long)a.attributeIndex, a.name, data_type(a.attributeType),
		              a.active ? @"" : @" inactive", a.patchData ? @" patch" : @"", a.patchControlPointData ? @" control point" : @""]];
	return [l componentsJoinedByString:@"\n"];
}

MC_TEST(reflect, function, "MTLFunction vertexAttributes;MTLFunction stageInputAttributes;MTLFunction functionConstantsDictionary;"
        "MTLFunction patchType;MTLFunction patchControlPointCount;MTLVertexAttribute attributeIndex;MTLVertexAttribute attributeType;"
        "MTLVertexAttribute name;MTLVertexAttribute active;MTLAttribute attributeIndex;MTLAttribute attributeType;"
        "MTLFunctionConstant name;MTLFunctionConstant type;MTLFunctionConstant index;MTLFunctionConstant required") {
	NSError* err = nil;
	id<MTLLibrary> lib = mc_lib(dev, MC_MSL
		"struct In { float3 pos [[attribute(0)]]; half4 col [[attribute(3)]]; float2 uv [[attribute(5)]]; };\n"
		"struct Out { float4 p [[position]]; float4 c; };\n"
		"vertex Out fed(In in [[stage_in]]) { Out o; o.p = float4(in.pos, 1); o.c = float4(in.col) + in.uv.xyxy; return o; }\n"
		"vertex float4 bare(uint i [[vertex_id]]) { return float4(float(i)); }\n"
		"struct Point { float4 p [[attribute(1)]]; };\n"
		"struct Patch { patch_control_point<Point> points; float2 size [[attribute(2)]]; };\n"
		"[[patch(quad, 16)]] vertex float4 bent(Patch in [[stage_in]], float2 at [[position_in_patch]]) {\n"
		"  return in.points[0].p * at.x + in.points[15].p * at.y + in.size.xyxy; }\n"
		"struct Cell { float2 v [[attribute(1)]]; };\n"
		"kernel void grid(Cell in [[stage_in]], device float2* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = in.v; }\n"
		"constant float scale [[function_constant(4)]];\n"
		"constant int extra [[function_constant(7)]];\n"
		"constant int more = is_function_constant_defined(extra) ? extra : 3;\n"
		"kernel void made(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = float(i) * scale + more; }\n", &err);
	MC_NOTNIL(lib, err);
	id<MTLFunction> fed = [lib newFunctionWithName:@"fed"], bare = [lib newFunctionWithName:@"bare"], bent = [lib newFunctionWithName:@"bent"],
	                grid = [lib newFunctionWithName:@"grid"], made = [lib newFunctionWithName:@"made"];
	NSString* const FED = @"0 pos float3\n3 col half4\n5 uv float2";
	MC_CHECK(fed && bare && bent && grid && made, @"a function is missing");
	SAME(attributes(fed.vertexAttributes), FED, @"vertexAttributes");
	SAME(attributes(fed.stageInputAttributes), FED, @"stageInputAttributes");
	MC_CHECK(!bare.vertexAttributes.count && !bare.stageInputAttributes.count, @"attributes of a function without inputs");
	MC_CHECK(fed.patchType == MTLPatchTypeNone && fed.patchControlPointCount == -1, @"not a patch function: type %lu, %ld points",
	         (unsigned long)fed.patchType, (long)fed.patchControlPointCount);
	SAME(attributes(bent.vertexAttributes), @"1 p float4 control point\n2 size float2 patch", @"a patch's vertexAttributes");
	MC_CHECK(bent.patchType == MTLPatchTypeQuad && bent.patchControlPointCount == 16, @"a patch function: type %lu, %ld points",
	         (unsigned long)bent.patchType, (long)bent.patchControlPointCount);
	SAME(attributes(grid.stageInputAttributes), @"1 v float2", @"a kernel's stageInputAttributes");
	NSDictionary<NSString*, MTLFunctionConstant*>* k = made.functionConstantsDictionary;
	MC_CHECK(k.count == 2 && k[@"scale"] && k[@"extra"], @"functionConstantsDictionary: %@", k.allKeys);
	MTLFunctionConstant *a = k[@"scale"], *b = k[@"extra"];
	MC_CHECK([a.name isEqualToString:@"scale"] && a.index == 4 && a.type == MTLDataTypeFloat && a.required, @"scale: %@", a);
	MC_CHECK([b.name isEqualToString:@"extra"] && b.index == 7 && b.type == MTLDataTypeInt && !b.required, @"extra: %@", b);
	MC_CHECK(!fed.functionConstantsDictionary.count, @"constants of a function without any");
	return MC_PASS;
}

// ---- iOS 26: what a library says of a function, and what a pipeline state keeps

MC_TEST(reflect, library_function, "MTLLibrary reflectionForFunctionWithName:;MTLFunctionReflection bindings") {
	if (@available(iOS 26.0, *)) {
		NSError* err = nil;
		id<MTLLibrary> lib = mc_lib(dev, [STRUCTS stringByAppendingString:KERNEL], &err);
		MC_NOTNIL(lib, err);
		MC_CHECK([(id)lib respondsToSelector:@selector(reflectionForFunctionWithName:)], @"the library does not answer it");
		MC_CHECK(![lib reflectionForFunctionWithName:@"nothing"], @"a reflection of a function the library does not have");
		MTLFunctionReflection* r = [lib reflectionForFunctionWithName:@"all"];
		MC_CHECK(r, @"no reflection");
		SAME(bindings(r.bindings), KERNEL_WANT, @"bindings");
		MC_CHECK(!r.userAnnotation, @"annotation \"%@\"", r.userAnnotation);
		lib = mc_lib(dev, [STRUCTS stringByAppendingString:DRAW], &err);
		MC_NOTNIL(lib, err);
		SAME(bindings([lib reflectionForFunctionWithName:@"vs"].bindings), VS_WANT, @"vertex function");
		SAME(bindings([lib reflectionForFunctionWithName:@"fs"].bindings), FS_WANT, @"fragment function");
		return MC_PASS;
	}
	MC_SKIPF(@"before iOS 26");
}

MC_TEST(reflect, user_annotation, "MTLFunctionReflection userAnnotation") {
	if (@available(iOS 26.0, *)) {
		NSError* err = nil;
		id<MTLLibrary> lib = mc_lib(dev, MC_MSL
			"[[user_annotation(\"for the editor\")]] kernel void noted(device uint* a [[buffer(0)]]) { a[0] += 1; }\n", &err);
		if (!lib) MC_SKIPF(@"the shader compiler does not take the attribute: %@", err.localizedDescription);
		MC_CHECK([(id)lib respondsToSelector:@selector(reflectionForFunctionWithName:)], @"the library does not answer it");
		MTLFunctionReflection* r = [lib reflectionForFunctionWithName:@"noted"];
		MC_CHECK([r.userAnnotation isEqualToString:@"for the editor"], @"\"%@\"", r.userAnnotation);
		return MC_PASS;
	}
	MC_SKIPF(@"before iOS 26");
}

// "The property is nil when you create a pipeline state from an MTLDevice instance"
MC_TEST(reflect, state_from_device, "MTLComputePipelineState reflection;MTLRenderPipelineState reflection") {
	if (@available(iOS 26.0, *)) {
		NSError* err = nil;
		id<MTLFunction> f = func(dev, KERNEL, @"all", &err);
		MC_NOTNIL(f, err);
		MTLComputePipelineReflection* cr = nil;
		id<MTLComputePipelineState> c = [dev newComputePipelineStateWithFunction:f options:ALL reflection:&cr error:&err];
		MC_NOTNIL(c, err);
		MC_CHECK([(id)c respondsToSelector:@selector(reflection)], @"the compute state does not answer it");
		MC_CHECK(!c.reflection, @"%@", c.reflection);
		MTLRenderPipelineReflection* rr = nil;
		id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:draw_desc(dev, &err) options:ALL reflection:&rr error:&err];
		MC_NOTNIL(p, err);
		MC_CHECK([(id)p respondsToSelector:@selector(reflection)], @"the render state does not answer it");
		MC_CHECK(!p.reflection, @"%@", p.reflection);
		return MC_PASS;
	}
	MC_SKIPF(@"before iOS 26");
}

@protocol MR4Compiler <NSObject>
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(id)d compilerTaskOptions:(id)o error:(NSError**)e;
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(id)d compilerTaskOptions:(id)o error:(NSError**)e;
@end
@protocol MR4Device <NSObject>
- (id<MR4Compiler>)newCompilerWithDescriptor:(id)d error:(NSError**)e;
@end

static id fn4(id<MTLLibrary> l, NSString* name) {
	id f = [NSClassFromString(@"MTL4LibraryFunctionDescriptor") new];
	[f setValue:l forKey:@"library"];
	[f setValue:name forKey:@"name"];
	return f;
}

// "nil by default"; with the descriptor's options.shaderReflection set, a state from an MTL4Compiler keeps it
MC_TEST(reflect, state_from_compiler, "MTL4PipelineOptions shaderReflection;MTL4PipelineDescriptor options;"
	"MTLComputePipelineState reflection;MTLRenderPipelineState reflection") {
	if (@available(iOS 26.0, *)) {
		if (!NSClassFromString(@"MTL4ComputePipelineDescriptor") || ![(id)dev respondsToSelector:@selector(newCompilerWithDescriptor:error:)])
			MC_SKIPF(@"no Metal 4");
		NSError* err = nil;
		id<MR4Compiler> mc = [(id<MR4Device>)dev newCompilerWithDescriptor:[NSClassFromString(@"MTL4CompilerDescriptor") new] error:&err];
		MC_NOTNIL(mc, err);
		id<MTLLibrary> kl = mc_lib(dev, [STRUCTS stringByAppendingString:KERNEL], &err), dl = mc_lib(dev, [STRUCTS stringByAppendingString:DRAW], &err);
		MC_NOTNIL(kl, err);
		MC_NOTNIL(dl, err);
		for (NSUInteger ask = 0; ask <= 3; ask += 3) {	// none; MTL4ShaderReflectionBindingInfo | BufferTypeInfo
			id o = nil;
			if (ask) {
				o = [NSClassFromString(@"MTL4PipelineOptions") new];
				MC_CHECK(o, @"no MTL4PipelineOptions");
				[o setValue:@(ask) forKey:@"shaderReflection"];
			}
			id c = [NSClassFromString(@"MTL4ComputePipelineDescriptor") new];
			[c setValue:fn4(kl, @"all") forKey:@"computeFunctionDescriptor"];
			[c setValue:o forKey:@"options"];
			id<MTLComputePipelineState> cp = [mc newComputePipelineStateWithDescriptor:c compilerTaskOptions:nil error:&err];
			MC_NOTNIL(cp, err);
			id d = [NSClassFromString(@"MTL4RenderPipelineDescriptor") new];
			[d setValue:fn4(dl, @"vs") forKey:@"vertexFunctionDescriptor"];
			[d setValue:fn4(dl, @"fs") forKey:@"fragmentFunctionDescriptor"];
			[[d valueForKey:@"colorAttachments"][0] setValue:@(MTLPixelFormatRGBA8Unorm) forKey:@"pixelFormat"];
			[d setValue:o forKey:@"options"];
			id<MTLRenderPipelineState> rp = [mc newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:&err];
			MC_NOTNIL(rp, err);
			if (!ask) {
				MC_CHECK(!cp.reflection && !rp.reflection, @"a reflection nobody asked for");
				continue;
			}
			MC_CHECK(cp.reflection && rp.reflection, @"no reflection: compute %@, render %@", cp.reflection, rp.reflection);
			SAME(bindings(cp.reflection.bindings), KERNEL_WANT, @"compute");
			SAME(bindings(rp.reflection.vertexBindings), VS_WANT, @"vertex");
			SAME(bindings(rp.reflection.fragmentBindings), FS_WANT, @"fragment");
		}
		return MC_PASS;
	}
	MC_SKIPF(@"before iOS 26");
}

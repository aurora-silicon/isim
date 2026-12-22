// x86Sim: the Metal 4 (and Metal tensor) classes the iOS 27.3 simulator runtime's Metal does not have.
//
// The runtime's Metal.framework (Apple's prebuilt dyld shared cache) exports no MTL4* class and no MTLTensor* class,
// but the SDK headers declare them, so an iOS 26+ app built against that SDK imports e.g.
// _OBJC_CLASS_$_MTL4RenderPassDescriptor from /System/Library/Frameworks/Metal.framework/Metal and dyld aborts the
// launch with "Symbol not found". libsimshim is injected into every simulator process, so it defines those classes
// here, and the launcher (tools/launcher/core/src/flatmetal.rs) retargets the app's imports of them from Metal to a
// flat-namespace lookup, which finds them in libsimshim. This file is only the classes, their documented defaults,
// NSCopying and the methods the headers declare; the objects that do work (MTL4 queue, command buffers, encoders,
// argument tables, compiler, residency) come from MTLSimDevice methods in another file.
//
// The set: every class the SDK's Metal headers declare with @interface that the runtime's Metal does not export
// (llvm-nm -gU of RuntimeRoot/System/Library/Frameworks/Metal.framework/Metal against the @interface lines of
// iPhoneSimulator.sdk/System/Library/Frameworks/Metal.framework/Headers/*.h), 53 classes:
//   MTL4AccelerationStructureDescriptor (: MTLAccelerationStructureDescriptor, a Metal class)
//   MTL4AccelerationStructureGeometryDescriptor
//   MTL4AccelerationStructureTriangleGeometryDescriptor, ...BoundingBoxGeometryDescriptor, ...CurveGeometryDescriptor,
//   ...MotionTriangleGeometryDescriptor, ...MotionBoundingBoxGeometryDescriptor, ...MotionCurveGeometryDescriptor
//   MTL4PrimitiveAccelerationStructureDescriptor, MTL4InstanceAccelerationStructureDescriptor,
//   MTL4IndirectInstanceAccelerationStructureDescriptor
//   MTL4ArgumentTableDescriptor, MTL4BinaryFunctionDescriptor, MTL4CommandAllocatorDescriptor,
//   MTL4CommandBufferOptions, MTL4CommandQueueDescriptor, MTL4CommitOptions, MTL4CompilerDescriptor,
//   MTL4CompilerTaskOptions, MTL4CounterHeapDescriptor
//   MTL4FunctionDescriptor, MTL4LibraryFunctionDescriptor, MTL4SpecializedFunctionDescriptor,
//   MTL4StitchedFunctionDescriptor, MTL4LibraryDescriptor
//   MTL4StaticLinkingDescriptor, MTL4PipelineStageDynamicLinkingDescriptor, MTL4RenderPipelineDynamicLinkingDescriptor
//   MTL4PipelineOptions, MTL4PipelineDescriptor, MTL4ComputePipelineDescriptor, MTL4RenderPipelineDescriptor,
//   MTL4MeshRenderPipelineDescriptor, MTL4TileRenderPipelineDescriptor, MTL4MachineLearningPipelineDescriptor,
//   MTL4MachineLearningPipelineReflection, MTL4PipelineDataSetSerializerDescriptor
//   MTL4RenderPassDescriptor, MTL4RenderPipelineColorAttachmentDescriptor,
//   MTL4RenderPipelineColorAttachmentDescriptorArray, MTL4RenderPipelineBinaryFunctionsDescriptor
//   MTLLogicalToPhysicalColorAttachmentMap, MTLResourceViewPoolDescriptor, MTLTextureViewDescriptor
//   MTLTensorExtents, MTLTensorDescriptor, MTLTensorAuxiliaryPlaneDescriptor, MTLTensorAuxiliaryPlaneDescriptorMap,
//   MTLTensorAuxiliaryPlaneType, MTLTensorBufferAttachments, MTLTensorReferenceType (: MTLType, a Metal class)
//   MTLIOCommandQueueDescriptor, MTLSharedTextureHandle (older API the runtime's Metal does not have either)
// and the exported data and functions the headers declare that it lacks:
//   MTL4CommandQueueErrorDomain, MTLTensorDomain, MTLIOErrorDomain (NSErrorDomain strings: the SDK's Metal.tbd does not
//   list them, so the value is the symbol's own name, as for every Metal error domain the runtime has, e.g.
//   MTLCommandBufferErrorDomain = @"MTLCommandBufferErrorDomain"; except MTLIOErrorDomain, which is "MTLIOError" in
//   macOS Metal, the domain of its file handles' errors)
//   (the MTLIOCompressionContext functions are simshim_mtlio.m's, with the rest of MTLIO)
// The launcher reads this dylib's export trie when it converts an app and retargets the app's imports of exactly
// these (core flatmetal.rs: Objective-C classes, metaclasses and ivars named MTL*, C symbols MTL*, Swift symbols in
// Metal's namespace).
//
// Two classes have a Metal class as superclass. libsimshim links no Metal (it is in every process), so those
// superclass references are weak flat-namespace imports (.weak_reference below, -U at link): a process that has Metal
// at launch binds them to Metal's classes, and in one without Metal the Objective-C runtime drops both classes (and
// the MTL4 acceleration structure subclasses) as having a missing weak superclass.
//
// No Foundation: libsimshim goes into processes that never load it, so this file names no Foundation class and uses
// no @[] / @{} / @N literal (they reference Foundation's classes). Containers are CoreFoundation objects used through
// toll-free bridging; @"..." strings are CoreFoundation constant strings; Metal classes come from objc_getClass.
//
// The x86sim_ accessors (the contract with the execution side; none is public Apple API):
//   -[MTL4RenderPassDescriptor x86sim_metal3Descriptor] -> MTLRenderPassDescriptor *
//       The live Metal 3 descriptor the MTL4 one wraps (not a copy). Every property the two classes share is stored
//       there: colorAttachments, depthAttachment, stencilAttachment, renderTargetWidth/Height/ArrayLength,
//       defaultRasterSampleCount, tileWidth/Height, imageblockSampleLength, threadgroupMemoryLength,
//       rasterizationRateMap, visibilityResultBuffer and the custom sample positions. visibilityResultType and
//       supportColorAttachmentMapping are kept on the MTL4 object and also set on the Metal 3 one when it has them.
//   -[MTL4TileRenderPipelineDescriptor x86sim_metal3Descriptor] -> MTLTileRenderPipelineDescriptor *
//       The same for tile pipelines: colorAttachments, rasterSampleCount, threadgroupSizeMatchesTileSize,
//       maxTotalThreadsPerThreadgroup and label live there (requiredThreadsPerThreadgroup too when the runtime's class
//       has it). tileFunction is not set: tileFunctionDescriptor is an MTL4FunctionDescriptor the compiler resolves.
//   -[MTL4CommitOptions x86sim_feedbackHandlers] -> NSArray<MTL4CommitFeedbackHandler> *
//       The blocks passed to addFeedbackHandler:, in order (a snapshot).
//   +[MTL4MachineLearningPipelineReflection x86sim_reflectionWithBindings:(NSArray<id<MTLBinding>> *)]
//   +[MTLTensorReferenceType x86sim_typeWithTensorDataType:(MTLTensorDataType) indexType:(MTLDataType)
//       dimensions:(MTLTensorExtents *) access:(MTLBindingAccess) auxiliaryPlanes:(NSArray *)]
//   +[MTLTensorAuxiliaryPlaneType x86sim_typeWithDataType:(MTLTensorDataType) blockFactors:(MTLTensorExtents *)
//       planeType:(MTLTensorPlaneType)]
//   +[MTLSharedTextureHandle x86sim_handleWithDevice:(id<MTLDevice>) label:(NSString *)]
//       Factories (ordinary +0 results) for the read-only classes Metal hands out.
//   -[MTLTensorExtents x86sim_values] -> const NSInteger * (rank values, innermost first)
//   -[MTL4MachineLearningPipelineDescriptor x86sim_inputDimensions] -> NSDictionary<NSNumber *, MTLTensorExtents *> *
//
// Defaults: the value the header or Apple's documentation gives; where neither gives one, zero / nil (named in a
// comment where it matters). Copies are deep for the descriptors and attachment arrays these classes own (as Apple's
// are), and share the Metal objects (buffers, libraries, archives, ...) they reference.
#import <Metal/Metal.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdlib.h>
#include <string.h>

#define X86_EXPORT __attribute__((visibility("default")))

// enum values newer than the build's deployment target are only constants here
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

// The two Metal superclasses (see above).
__asm__(".weak_reference _OBJC_CLASS_$_MTLAccelerationStructureDescriptor\n"
	".weak_reference _OBJC_METACLASS_$_MTLAccelerationStructureDescriptor\n"
	".weak_reference _OBJC_CLASS_$_MTLType\n"
	".weak_reference _OBJC_METACLASS_$_MTLType\n");

X86_EXPORT NSErrorDomain const MTL4CommandQueueErrorDomain = @"MTL4CommandQueueErrorDomain";
X86_EXPORT NSErrorDomain const MTLTensorDomain = @"MTLTensorDomain";
X86_EXPORT NSErrorDomain const MTLIOErrorDomain = @"MTLIOError";

// ---------------------------------------------------------------------------------------------------------------------
// Copy, equality and hash from the instance variables

enum { MAX_COLOR_ATTACHMENTS = 8 };

static const char* x86_image(void) {
	static const char* image;
	if (!image) {
		Dl_info i;
		image = dladdr((const void*) x86_image, &i) ? i.dli_fname : "";
	}
	return image;
}

// Whether c is one of this file's classes (they are the only classes in libsimshim's image with ivars to copy).
static bool x86_ours(Class c) {
	const char* n = c ? class_getImageName(c) : NULL;
	return n && strcmp(n, x86_image()) == 0;
}

static id x86_copyval(id v) {
	if (!v) return nil;
	if (x86_ours(object_getClass(v)) || [v conformsToProtocol:@protocol(NSCopying)]) return [v copy];
	return v;
}

static int x86_by_offset(const void* a, const void* b) {
	ptrdiff_t x = ivar_getOffset(*(Ivar const*) a), y = ivar_getOffset(*(Ivar const*) b);
	return x < y ? -1 : x > y;
}

// for each ivar of the classes of this file from cls up: f(ivar, offset, size, is_object)
static void x86_each_ivar(Class cls, void (^f)(Ivar, ptrdiff_t, size_t, bool)) {
	for (Class c = cls; x86_ours(c); c = class_getSuperclass(c)) {
		unsigned n = 0;
		Ivar* iv = class_copyIvarList(c, &n);
		if (!iv) continue;
		qsort(iv, n, sizeof *iv, x86_by_offset);
		size_t end = class_getInstanceSize(c);
		for (unsigned i = 0; i < n; i++) {
			ptrdiff_t off = ivar_getOffset(iv[i]);
			size_t size = (i + 1 < n ? (size_t) ivar_getOffset(iv[i + 1]) : end) - (size_t) off;
			const char* t = ivar_getTypeEncoding(iv[i]);
			f(iv[i], off, size, t && t[0] == '@');
		}
		free(iv);
	}
}

static void x86_copy_ivars(id from, id to) {
	char *src = (__bridge void*) from, *dst = (__bridge void*) to;
	x86_each_ivar(object_getClass(from), ^(Ivar iv, ptrdiff_t off, size_t size, bool obj) {
		if (obj)
			object_setIvarWithStrongDefault(to, iv, x86_copyval(object_getIvar(from, iv)));
		else
			memcpy(dst + off, src + off, size);
	});
}

static id x86_copy(id self, NSZone* zone) {
	id c = [[object_getClass(self) allocWithZone:zone] init];
	x86_copy_ivars(self, c);
	return c;
}

static BOOL x86_equal(id a, id b) {
	if (a == b) return YES;
	if (!b || object_getClass(a) != object_getClass(b)) return NO;
	__block BOOL eq = YES;
	const char *pa = (__bridge void*) a, *pb = (__bridge void*) b;
	x86_each_ivar(object_getClass(a), ^(Ivar iv, ptrdiff_t off, size_t size, bool obj) {
		if (!eq) return;
		if (obj) {
			id x = object_getIvar(a, iv), y = object_getIvar(b, iv);
			eq = x == y || (x && y && [x isEqual:y]);
		} else
			eq = memcmp(pa + off, pb + off, size) == 0;
	});
	return eq;
}

static NSUInteger x86_hash(id a) {
	__block uint64_t h = 1469598103934665603ull ^ (uintptr_t) object_getClass(a);
	const unsigned char* p = (__bridge void*) a;
	x86_each_ivar(object_getClass(a), ^(Ivar iv, ptrdiff_t off, size_t size, bool obj) {
		if (obj) return;
		for (size_t i = 0; i < size; i++) h = (h ^ p[off + i]) * 1099511628211ull;
	});
	return (NSUInteger) h;
}

// NSCopying, isEqual: and hash from the ivars, for a class whose state is all in its (and its superclasses') ivars
#define X86_VALUE_CLASS                                                                                                \
	-(id) copyWithZone : (NSZone*) zone { return x86_copy(self, zone); }                                               \
	-(BOOL) isEqual : (id) o { return x86_equal(self, o); }                                                            \
	-(NSUInteger) hash { return x86_hash(self); }

static NSMutableArray* x86_marray(void) {
	return (__bridge_transfer NSMutableArray*) CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
}
static NSMutableDictionary* x86_mdict(void) {
	return (__bridge_transfer NSMutableDictionary*) CFDictionaryCreateMutable(NULL, 0, &kCFTypeDictionaryKeyCallBacks,
		&kCFTypeDictionaryValueCallBacks);
}
static NSMutableDictionary* x86_mdict_copy(NSDictionary* d) {
	return (__bridge_transfer NSMutableDictionary*) CFDictionaryCreateMutableCopy(NULL, 0, (__bridge CFDictionaryRef) d);
}
static NSArray* x86_array_copy(NSArray* a) {
	return (__bridge_transfer NSArray*) CFArrayCreateCopy(NULL, (__bridge CFArrayRef) a);
}
static id x86_num(NSInteger v) {
	long long l = v;
	return (__bridge_transfer id) CFNumberCreate(NULL, kCFNumberLongLongType, &l);
}
static NSInteger x86_numval(id n) {
	long long l = 0;
	if (n) CFNumberGetValue((__bridge CFNumberRef) n, kCFNumberLongLongType, &l);
	return (NSInteger) l;
}
static id x86_new(const char* cls) { return [[objc_getClass(cls) alloc] init]; }

// ---------------------------------------------------------------------------------------------------------------------
// Tensors

@implementation MTLTensorExtents {
	NSUInteger _rank;
	NSInteger _v[MTL_TENSOR_MAX_RANK];
}
- (instancetype)init { return [self initWithRank:0 values:NULL]; }
- (instancetype)initWithRank:(NSUInteger)rank values:(const NSInteger*)values {
	if (rank > MTL_TENSOR_MAX_RANK || (rank && !values)) return nil;
	if (!(self = [super init])) return nil;
	_rank = rank;
	if (rank) memcpy(_v, values, rank * sizeof *values);
	return self;
}
- (NSUInteger)rank { return _rank; }
- (NSInteger)extentAtDimensionIndex:(NSUInteger)i { return i < _rank ? _v[i] : -1; }
- (const NSInteger*)x86sim_values { return _v; }
X86_VALUE_CLASS
@end

@implementation MTLTensorAuxiliaryPlaneDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_dataType = MTLTensorDataTypeMetalFloat8UE8M0;
	NSInteger b = 32;
	_blockFactors = [[MTLTensorExtents alloc] initWithRank:1 values:&b];
	return self;
}
X86_VALUE_CLASS
@end

@implementation MTLTensorAuxiliaryPlaneDescriptorMap {
	NSMutableDictionary* _planes;  // NSNumber(plane) -> MTLTensorAuxiliaryPlaneDescriptor
}
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_planes = x86_mdict();
	return self;
}
- (void)setDescriptor:(MTLTensorAuxiliaryPlaneDescriptor*)descriptor forPlane:(MTLTensorPlaneType)plane {
	if (descriptor)
		[_planes setObject:[descriptor copy] forKey:x86_num(plane)];
	else
		[_planes removeObjectForKey:x86_num(plane)];
}
- (MTLTensorAuxiliaryPlaneDescriptor*)descriptorForPlane:(MTLTensorPlaneType)plane {
	return [_planes objectForKey:x86_num(plane)];
}
- (void)reset { [_planes removeAllObjects]; }
- (id)copyWithZone:(NSZone*)zone {
	MTLTensorAuxiliaryPlaneDescriptorMap* c = [[MTLTensorAuxiliaryPlaneDescriptorMap allocWithZone:zone] init];
	for (id k in _planes) [c->_planes setObject:[[_planes objectForKey:k] copy] forKey:k];
	return c;
}
- (BOOL)isEqual:(id)o { return x86_equal(self, o); }
- (NSUInteger)hash { return [_planes count]; }
@end

@implementation MTLTensorDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	NSInteger one = 1;
	_dimensions = [[MTLTensorExtents alloc] initWithRank:1 values:&one];
	_dataType = MTLTensorDataTypeFloat32;
	_usage = MTLTensorUsageRender | MTLTensorUsageCompute;
	_cpuCacheMode = MTLCPUCacheModeDefaultCache;
	_storageMode = MTLStorageModeShared;
	_hazardTrackingMode = MTLHazardTrackingModeDefault;
	return self;
}
- (MTLResourceOptions)resourceOptions {
	return (MTLResourceOptions) (((NSUInteger) _cpuCacheMode << MTLResourceCPUCacheModeShift) |
		((NSUInteger) _storageMode << MTLResourceStorageModeShift) |
		((NSUInteger) _hazardTrackingMode << MTLResourceHazardTrackingModeShift));
}
- (void)setResourceOptions:(MTLResourceOptions)o {
	_cpuCacheMode = (MTLCPUCacheMode) ((o & MTLResourceCPUCacheModeMask) >> MTLResourceCPUCacheModeShift);
	_storageMode = (MTLStorageMode) ((o & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift);
	_hazardTrackingMode =
		(MTLHazardTrackingMode) ((o & MTLResourceHazardTrackingModeMask) >> MTLResourceHazardTrackingModeShift);
}
X86_VALUE_CLASS
@end

@implementation MTLTensorBufferAttachments {
	NSMutableDictionary *_buffers, *_offsets;  // NSNumber(plane) -> id<MTLBuffer> / NSNumber
}
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_buffers = x86_mdict();
	_offsets = x86_mdict();
	return self;
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset forPlane:(MTLTensorPlaneType)plane {
	id k = x86_num(plane);
	if (buffer)
		[_buffers setObject:buffer forKey:k];
	else
		[_buffers removeObjectForKey:k];
	[_offsets setObject:x86_num((NSInteger) offset) forKey:k];
}
- (id<MTLBuffer>)bufferForPlane:(MTLTensorPlaneType)plane { return [_buffers objectForKey:x86_num(plane)]; }
- (NSUInteger)offsetForPlane:(MTLTensorPlaneType)plane {
	return (NSUInteger) x86_numval([_offsets objectForKey:x86_num(plane)]);
}
- (void)reset {
	[_buffers removeAllObjects];
	[_offsets removeAllObjects];
}
- (id)copyWithZone:(NSZone*)zone {
	MTLTensorBufferAttachments* c = [[MTLTensorBufferAttachments allocWithZone:zone] init];
	c->_buffers = x86_mdict_copy(_buffers);
	c->_offsets = x86_mdict_copy(_offsets);
	return c;
}
- (BOOL)isEqual:(id)o { return x86_equal(self, o); }
- (NSUInteger)hash { return [_buffers count]; }
@end

@implementation MTLTensorAuxiliaryPlaneType
+ (instancetype)x86sim_typeWithDataType:(MTLTensorDataType)dataType
						   blockFactors:(MTLTensorExtents*)blockFactors
							  planeType:(MTLTensorPlaneType)planeType {
	MTLTensorAuxiliaryPlaneType* o = [[self alloc] init];
	o->_dataType = dataType;
	o->_blockFactors = [blockFactors copy];
	o->_planeType = planeType;
	return o;
}
@end

@implementation MTLTensorReferenceType
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_auxiliaryPlanes = x86_marray();
	return self;
}
+ (instancetype)x86sim_typeWithTensorDataType:(MTLTensorDataType)tensorDataType
									indexType:(MTLDataType)indexType
								   dimensions:(MTLTensorExtents*)dimensions
									   access:(MTLBindingAccess)access
							  auxiliaryPlanes:(NSArray*)auxiliaryPlanes {
	MTLTensorReferenceType* o = [[self alloc] init];
	o->_tensorDataType = tensorDataType;
	o->_indexType = indexType;
	o->_dimensions = [dimensions copy];
	o->_access = access;
	if (auxiliaryPlanes) o->_auxiliaryPlanes = x86_array_copy(auxiliaryPlanes);
	return o;
}
- (MTLDataType)dataType { return MTLDataTypeTensor; }
@end

// ---------------------------------------------------------------------------------------------------------------------
// Older classes the runtime lacks

@implementation MTLIOCommandQueueDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_maxCommandBufferCount = 64;  // not documented: MTLCommandQueue's default
	_priority = MTLIOPriorityNormal;
	_type = MTLIOCommandQueueTypeConcurrent;
	return self;
}
X86_VALUE_CLASS
@end

@implementation MTLSharedTextureHandle
+ (instancetype)x86sim_handleWithDevice:(id<MTLDevice>)device label:(NSString*)label {
	MTLSharedTextureHandle* o = [[self alloc] init];
	o->_device = device;
	o->_label = [label copy];
	return o;
}
+ (BOOL)supportsSecureCoding { return YES; }
- (void)encodeWithCoder:(NSCoder*)coder {}
- (instancetype)initWithCoder:(NSCoder*)coder { return [self init]; }
@end

@implementation MTLTextureViewDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue,
		MTLTextureSwizzleAlpha);
	return self;
}
X86_VALUE_CLASS
@end

@implementation MTLResourceViewPoolDescriptor
X86_VALUE_CLASS
@end

@implementation MTLLogicalToPhysicalColorAttachmentMap {
	NSUInteger _physical[MAX_COLOR_ATTACHMENTS];
}
- (instancetype)init {
	if (!(self = [super init])) return nil;
	[self reset];
	return self;
}
- (void)setPhysicalIndex:(NSUInteger)physicalIndex forLogicalIndex:(NSUInteger)logicalIndex {
	if (logicalIndex < MAX_COLOR_ATTACHMENTS) _physical[logicalIndex] = physicalIndex;
}
- (NSUInteger)getPhysicalIndexForLogicalIndex:(NSUInteger)logicalIndex {
	return logicalIndex < MAX_COLOR_ATTACHMENTS ? _physical[logicalIndex] : logicalIndex;
}
- (void)reset {
	for (NSUInteger i = 0; i < MAX_COLOR_ATTACHMENTS; i++) _physical[i] = i;  // identity
}
X86_VALUE_CLASS
@end

// ---------------------------------------------------------------------------------------------------------------------
// Acceleration structures

@implementation MTL4AccelerationStructureDescriptor
- (id)copyWithZone:(NSZone*)zone {
	MTL4AccelerationStructureDescriptor* c = x86_copy(self, zone);
	c.usage = self.usage;  // the Metal superclass's state
	return c;
}
- (BOOL)isEqual:(id)o { return x86_equal(self, o) && [(MTL4AccelerationStructureDescriptor*) o usage] == self.usage; }
- (NSUInteger)hash { return x86_hash(self) ^ self.usage; }
@end

@implementation MTL4AccelerationStructureGeometryDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_allowDuplicateIntersectionFunctionInvocation = YES;
	return self;
}
X86_VALUE_CLASS
@end

@implementation MTL4PrimitiveAccelerationStructureDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_motionStartBorderMode = MTLMotionBorderModeClamp;
	_motionEndBorderMode = MTLMotionBorderModeClamp;
	_motionEndTime = 1.0f;
	_motionKeyframeCount = 1;
	return self;
}
@end

@implementation MTL4AccelerationStructureTriangleGeometryDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_vertexFormat = MTLAttributeFormatFloat3;
	_transformationMatrixLayout = MTLMatrixLayoutColumnMajor;
	return self;
}
@end

@implementation MTL4AccelerationStructureBoundingBoxGeometryDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_boundingBoxStride = 24;
	return self;
}
@end

@implementation MTL4AccelerationStructureMotionTriangleGeometryDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_vertexFormat = MTLAttributeFormatFloat3;
	_transformationMatrixLayout = MTLMatrixLayoutColumnMajor;
	return self;
}
@end

@implementation MTL4AccelerationStructureMotionBoundingBoxGeometryDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_boundingBoxStride = 24;
	return self;
}
@end

// segmentControlPointCount: no documented default (0 here)
@implementation MTL4AccelerationStructureCurveGeometryDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_controlPointFormat = MTLAttributeFormatFloat3;
	_radiusFormat = MTLAttributeFormatFloat;
	_curveType = MTLCurveTypeRound;
	_curveBasis = MTLCurveBasisBSpline;
	_curveEndCaps = MTLCurveEndCapsNone;
	return self;
}
@end

@implementation MTL4AccelerationStructureMotionCurveGeometryDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_controlPointFormat = MTLAttributeFormatFloat3;
	_radiusFormat = MTLAttributeFormatFloat;
	_curveType = MTLCurveTypeRound;
	_curveBasis = MTLCurveBasisBSpline;
	_curveEndCaps = MTLCurveEndCapsNone;
	return self;
}
@end

@implementation MTL4InstanceAccelerationStructureDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
	_instanceTransformationMatrixLayout = MTLMatrixLayoutColumnMajor;
	_motionTransformType = MTLTransformTypePackedFloat4x3;
	return self;
}
@end

@implementation MTL4IndirectInstanceAccelerationStructureDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
	_instanceTransformationMatrixLayout = MTLMatrixLayoutColumnMajor;
	_motionTransformType = MTLTransformTypePackedFloat4x3;
	return self;
}
@end

// ---------------------------------------------------------------------------------------------------------------------
// Queue, command buffer, allocator, compiler and counter descriptors

// the bind counts have no documented default (0 here)
@implementation MTL4ArgumentTableDescriptor
X86_VALUE_CLASS
@end

@implementation MTL4CommandAllocatorDescriptor
X86_VALUE_CLASS
@end

@implementation MTL4CommandBufferOptions
X86_VALUE_CLASS
@end

@implementation MTL4CommandQueueDescriptor
X86_VALUE_CLASS
@end

@implementation MTL4CommitOptions {
	NSMutableArray* _handlers;
}
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_handlers = x86_marray();
	return self;
}
- (void)addFeedbackHandler:(MTL4CommitFeedbackHandler)block {
	if (block) [_handlers addObject:[block copy]];
}
- (NSArray*)x86sim_feedbackHandlers { return x86_array_copy(_handlers); }
@end

@implementation MTL4CompilerDescriptor
X86_VALUE_CLASS
@end

@implementation MTL4CompilerTaskOptions
X86_VALUE_CLASS
@end

@implementation MTL4CounterHeapDescriptor
X86_VALUE_CLASS
@end

@implementation MTL4PipelineDataSetSerializerDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_configuration = MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors;  // "the default behavior"
	return self;
}
X86_VALUE_CLASS
@end

// ---------------------------------------------------------------------------------------------------------------------
// Functions, libraries and linking

@implementation MTL4FunctionDescriptor
X86_VALUE_CLASS
@end

@implementation MTL4LibraryFunctionDescriptor
@end

@implementation MTL4SpecializedFunctionDescriptor
@end

@implementation MTL4StitchedFunctionDescriptor
@end

@implementation MTL4BinaryFunctionDescriptor
X86_VALUE_CLASS
@end

@implementation MTL4LibraryDescriptor
X86_VALUE_CLASS
@end

@implementation MTL4StaticLinkingDescriptor
X86_VALUE_CLASS
@end

@implementation MTL4PipelineStageDynamicLinkingDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_maxCallStackDepth = 1;  // not documented: MTLComputePipelineDescriptor's maxCallStackDepth default
	_preloadedLibraries = x86_array_copy(x86_marray());
	return self;
}
X86_VALUE_CLASS
@end

@implementation MTL4RenderPipelineDynamicLinkingDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_vertexLinkingDescriptor = [MTL4PipelineStageDynamicLinkingDescriptor new];
	_fragmentLinkingDescriptor = [MTL4PipelineStageDynamicLinkingDescriptor new];
	_tileLinkingDescriptor = [MTL4PipelineStageDynamicLinkingDescriptor new];
	_objectLinkingDescriptor = [MTL4PipelineStageDynamicLinkingDescriptor new];
	_meshLinkingDescriptor = [MTL4PipelineStageDynamicLinkingDescriptor new];
	return self;
}
X86_VALUE_CLASS
@end

// ---------------------------------------------------------------------------------------------------------------------
// Pipelines

@implementation MTL4PipelineOptions
X86_VALUE_CLASS
@end

@implementation MTL4PipelineDescriptor
X86_VALUE_CLASS
@end

@implementation MTL4RenderPipelineColorAttachmentDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	[self reset];
	return self;
}
- (void)reset {
	_pixelFormat = MTLPixelFormatInvalid;
	_blendingState = MTL4BlendStateDisabled;
	_sourceRGBBlendFactor = MTLBlendFactorOne;
	_destinationRGBBlendFactor = MTLBlendFactorZero;
	_rgbBlendOperation = MTLBlendOperationAdd;
	_sourceAlphaBlendFactor = MTLBlendFactorOne;
	_destinationAlphaBlendFactor = MTLBlendFactorZero;
	_alphaBlendOperation = MTLBlendOperationAdd;
	_writeMask = MTLColorWriteMaskAll;
}
X86_VALUE_CLASS
@end

@implementation MTL4RenderPipelineColorAttachmentDescriptorArray {
	NSMutableArray* _items;  // MAX_COLOR_ATTACHMENTS MTL4RenderPipelineColorAttachmentDescriptor
}
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_items = x86_marray();
	for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++) [_items addObject:[MTL4RenderPipelineColorAttachmentDescriptor new]];
	return self;
}
- (MTL4RenderPipelineColorAttachmentDescriptor*)objectAtIndexedSubscript:(NSUInteger)i {
	return i < MAX_COLOR_ATTACHMENTS ? [_items objectAtIndex:i] : nil;
}
- (void)setObject:(MTL4RenderPipelineColorAttachmentDescriptor*)attachment atIndexedSubscript:(NSUInteger)i {
	if (i >= MAX_COLOR_ATTACHMENTS) return;
	[_items replaceObjectAtIndex:i
					  withObject:attachment ? [attachment copy] : [MTL4RenderPipelineColorAttachmentDescriptor new]];
}
- (void)reset {
	for (MTL4RenderPipelineColorAttachmentDescriptor* d in _items) [d reset];
}
- (id)copyWithZone:(NSZone*)zone {
	MTL4RenderPipelineColorAttachmentDescriptorArray* c =
		[[MTL4RenderPipelineColorAttachmentDescriptorArray allocWithZone:zone] init];
	for (NSUInteger i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
		[c->_items replaceObjectAtIndex:i withObject:[[_items objectAtIndex:i] copy]];
	return c;
}
- (BOOL)isEqual:(id)o { return x86_equal(self, o); }
- (NSUInteger)hash { return [[_items objectAtIndex:0] hash]; }
@end

@implementation MTL4RenderPipelineBinaryFunctionsDescriptor
- (void)reset {
	_vertexAdditionalBinaryFunctions = _fragmentAdditionalBinaryFunctions = _tileAdditionalBinaryFunctions = nil;
	_objectAdditionalBinaryFunctions = _meshAdditionalBinaryFunctions = nil;
}
X86_VALUE_CLASS
@end

// null_resettable static linking descriptor properties: nil sets a fresh default one
#define X86_STATIC_LINKING(getter, setter, ivar)                                                                       \
	-(MTL4StaticLinkingDescriptor*) getter { return ivar; }                                                            \
	-(void) setter : (MTL4StaticLinkingDescriptor*) d { ivar = d ? [d copy] : [MTL4StaticLinkingDescriptor new]; }

@implementation MTL4RenderPipelineDescriptor
@synthesize vertexStaticLinkingDescriptor = _vertexStaticLinkingDescriptor;
@synthesize fragmentStaticLinkingDescriptor = _fragmentStaticLinkingDescriptor;
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_colorAttachments = [MTL4RenderPipelineColorAttachmentDescriptorArray new];
	[self reset];
	return self;
}
- (void)reset {
	self.label = nil;
	self.options = nil;
	_vertexFunctionDescriptor = _fragmentFunctionDescriptor = nil;
	_vertexDescriptor = nil;
	_rasterSampleCount = 1;
	_alphaToCoverageState = MTL4AlphaToCoverageStateDisabled;
	_alphaToOneState = MTL4AlphaToOneStateDisabled;
	_rasterizationEnabled = YES;
	_maxVertexAmplificationCount = 1;
	[_colorAttachments reset];
	_inputPrimitiveTopology = MTLPrimitiveTopologyClassUnspecified;
	_vertexStaticLinkingDescriptor = [MTL4StaticLinkingDescriptor new];
	_fragmentStaticLinkingDescriptor = [MTL4StaticLinkingDescriptor new];
	_supportVertexBinaryLinking = _supportFragmentBinaryLinking = NO;
	_colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
	_supportIndirectCommandBuffers = MTL4IndirectCommandBufferSupportStateDisabled;
}
X86_STATIC_LINKING(vertexStaticLinkingDescriptor, setVertexStaticLinkingDescriptor, _vertexStaticLinkingDescriptor)
X86_STATIC_LINKING(fragmentStaticLinkingDescriptor, setFragmentStaticLinkingDescriptor,
	_fragmentStaticLinkingDescriptor)
@end

@implementation MTL4MeshRenderPipelineDescriptor
@synthesize objectStaticLinkingDescriptor = _objectStaticLinkingDescriptor;
@synthesize meshStaticLinkingDescriptor = _meshStaticLinkingDescriptor;
@synthesize fragmentStaticLinkingDescriptor = _fragmentStaticLinkingDescriptor;
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_colorAttachments = [MTL4RenderPipelineColorAttachmentDescriptorArray new];
	[self reset];
	return self;
}
- (void)reset {
	self.label = nil;
	self.options = nil;
	_objectFunctionDescriptor = _meshFunctionDescriptor = _fragmentFunctionDescriptor = nil;
	_maxTotalThreadsPerObjectThreadgroup = _maxTotalThreadsPerMeshThreadgroup = 0;
	_requiredThreadsPerObjectThreadgroup = _requiredThreadsPerMeshThreadgroup = MTLSizeMake(0, 0, 0);
	_objectThreadgroupSizeIsMultipleOfThreadExecutionWidth = NO;
	_meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = NO;
	_payloadMemoryLength = 0;
	_maxTotalThreadgroupsPerMeshGrid = 0;
	_rasterSampleCount = 1;
	_alphaToCoverageState = MTL4AlphaToCoverageStateDisabled;
	_alphaToOneState = MTL4AlphaToOneStateDisabled;
	_rasterizationEnabled = YES;
	_maxVertexAmplificationCount = 1;
	[_colorAttachments reset];
	_objectStaticLinkingDescriptor = [MTL4StaticLinkingDescriptor new];
	_meshStaticLinkingDescriptor = [MTL4StaticLinkingDescriptor new];
	_fragmentStaticLinkingDescriptor = [MTL4StaticLinkingDescriptor new];
	_supportObjectBinaryLinking = _supportMeshBinaryLinking = _supportFragmentBinaryLinking = NO;
	_colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
	_supportIndirectCommandBuffers = MTL4IndirectCommandBufferSupportStateDisabled;
}
X86_STATIC_LINKING(objectStaticLinkingDescriptor, setObjectStaticLinkingDescriptor, _objectStaticLinkingDescriptor)
X86_STATIC_LINKING(meshStaticLinkingDescriptor, setMeshStaticLinkingDescriptor, _meshStaticLinkingDescriptor)
X86_STATIC_LINKING(fragmentStaticLinkingDescriptor, setFragmentStaticLinkingDescriptor,
	_fragmentStaticLinkingDescriptor)
@end

@implementation MTL4ComputePipelineDescriptor
- (instancetype)init {
	if (!(self = [super init])) return nil;
	[self reset];
	return self;
}
- (void)reset {
	self.label = nil;
	self.options = nil;
	_computeFunctionDescriptor = nil;
	_threadGroupSizeIsMultipleOfThreadExecutionWidth = NO;
	_maxTotalThreadsPerThreadgroup = 0;
	_requiredThreadsPerThreadgroup = MTLSizeMake(0, 0, 0);
	_supportBinaryLinking = NO;
	_staticLinkingDescriptor = nil;
	_supportIndirectCommandBuffers = MTL4IndirectCommandBufferSupportStateDisabled;
	_forwardProgressUsage = MTLForwardProgressUsageAutomatic;
	_contentionRelief = MTLContentionReliefAutomatic;
	_optimizeForPersistentKernel = NO;
}
@end

@implementation MTL4MachineLearningPipelineDescriptor {
	NSMutableDictionary* _inputDimensions;  // NSNumber(buffer index) -> MTLTensorExtents
}
@dynamic label;  // MTL4PipelineDescriptor's
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_inputDimensions = x86_mdict();
	return self;
}
- (void)setInputDimensions:(MTLTensorExtents*)dimensions atBufferIndex:(NSInteger)bufferIndex {
	if (dimensions)
		[_inputDimensions setObject:[dimensions copy] forKey:x86_num(bufferIndex)];
	else
		[_inputDimensions removeObjectForKey:x86_num(bufferIndex)];
}
- (void)setInputDimensions:(NSArray<MTLTensorExtents*>*)dimensions withRange:(NSRange)range {
	NSUInteger n = [dimensions count];
	for (NSUInteger i = 0; i < range.length && i < n; i++) {
		id d = [dimensions objectAtIndex:i];
		[self setInputDimensions:d == (__bridge id) kCFNull ? nil : d atBufferIndex:(NSInteger) (range.location + i)];
	}
}
- (MTLTensorExtents*)inputDimensionsAtBufferIndex:(NSInteger)bufferIndex {
	return [_inputDimensions objectForKey:x86_num(bufferIndex)];
}
- (NSDictionary*)x86sim_inputDimensions {
	return (__bridge_transfer NSDictionary*) CFDictionaryCreateCopy(NULL, (__bridge CFDictionaryRef) _inputDimensions);
}
- (void)reset {
	self.label = nil;
	self.options = nil;
	_machineLearningFunctionDescriptor = nil;
	[_inputDimensions removeAllObjects];
}
- (id)copyWithZone:(NSZone*)zone {
	MTL4MachineLearningPipelineDescriptor* c = x86_copy(self, zone);
	c->_inputDimensions = x86_mdict_copy(_inputDimensions);  // x86_copy made an immutable one
	return c;
}
@end

@implementation MTL4MachineLearningPipelineReflection
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_bindings = x86_array_copy(x86_marray());
	return self;
}
+ (instancetype)x86sim_reflectionWithBindings:(NSArray*)bindings {
	MTL4MachineLearningPipelineReflection* o = [[self alloc] init];
	if (bindings) o->_bindings = x86_array_copy(bindings);
	return o;
}
@end

// Wraps an MTLTileRenderPipelineDescriptor (x86sim_metal3Descriptor): the shared properties live there.
@implementation MTL4TileRenderPipelineDescriptor {
	MTLTileRenderPipelineDescriptor* _m3;
}
@synthesize staticLinkingDescriptor = _staticLinkingDescriptor;
@synthesize requiredThreadsPerThreadgroup = _requiredThreadsPerThreadgroup;
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_m3 = x86_new("MTLTileRenderPipelineDescriptor");
	[self reset];
	return self;
}
- (MTLTileRenderPipelineDescriptor*)x86sim_metal3Descriptor { return _m3; }
- (void)reset {
	[_m3 reset];
	self.label = nil;
	self.options = nil;
	_tileFunctionDescriptor = nil;
	_staticLinkingDescriptor = [MTL4StaticLinkingDescriptor new];
	_supportBinaryLinking = NO;
	_requiredThreadsPerThreadgroup = MTLSizeMake(0, 0, 0);
}
- (void)setLabel:(NSString*)label {
	[super setLabel:label];
	// Metal asserts on a nil label ("label must not be nil"), and reset sets nil: the Metal 3 twin keeps its own
	if (label) [_m3 setLabel:label];
}
- (NSUInteger)rasterSampleCount { return [_m3 rasterSampleCount]; }
- (void)setRasterSampleCount:(NSUInteger)v { [_m3 setRasterSampleCount:v]; }
- (MTLTileRenderPipelineColorAttachmentDescriptorArray*)colorAttachments { return [_m3 colorAttachments]; }
- (BOOL)threadgroupSizeMatchesTileSize { return [_m3 threadgroupSizeMatchesTileSize]; }
- (void)setThreadgroupSizeMatchesTileSize:(BOOL)v { [_m3 setThreadgroupSizeMatchesTileSize:v]; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return [_m3 maxTotalThreadsPerThreadgroup]; }
- (void)setMaxTotalThreadsPerThreadgroup:(NSUInteger)v { [_m3 setMaxTotalThreadsPerThreadgroup:v]; }
- (MTLSize)requiredThreadsPerThreadgroup { return _requiredThreadsPerThreadgroup; }
- (void)setRequiredThreadsPerThreadgroup:(MTLSize)v {
	_requiredThreadsPerThreadgroup = v;
	if ([_m3 respondsToSelector:@selector(setRequiredThreadsPerThreadgroup:)])
		((void (*)(id, SEL, MTLSize)) objc_msgSend)(_m3, @selector(setRequiredThreadsPerThreadgroup:), v);
}
X86_STATIC_LINKING(staticLinkingDescriptor, setStaticLinkingDescriptor, _staticLinkingDescriptor)
@end

// ---------------------------------------------------------------------------------------------------------------------
// Render pass: wraps an MTLRenderPassDescriptor (x86sim_metal3Descriptor); the shared properties live there.

@implementation MTL4RenderPassDescriptor {
	MTLRenderPassDescriptor* _m3;
}
- (instancetype)init {
	if (!(self = [super init])) return nil;
	_m3 = [objc_getClass("MTLRenderPassDescriptor") renderPassDescriptor];
	return self;
}
- (MTLRenderPassDescriptor*)x86sim_metal3Descriptor { return _m3; }
- (MTLRenderPassColorAttachmentDescriptorArray*)colorAttachments { return [_m3 colorAttachments]; }
- (MTLRenderPassDepthAttachmentDescriptor*)depthAttachment { return [_m3 depthAttachment]; }
- (void)setDepthAttachment:(MTLRenderPassDepthAttachmentDescriptor*)v { [_m3 setDepthAttachment:v]; }
- (MTLRenderPassStencilAttachmentDescriptor*)stencilAttachment { return [_m3 stencilAttachment]; }
- (void)setStencilAttachment:(MTLRenderPassStencilAttachmentDescriptor*)v { [_m3 setStencilAttachment:v]; }
#define X86_FORWARD(type, getter, setter)                                                                              \
	-(type) getter { return [_m3 getter]; }                                                                            \
	-(void) setter : (type) v { [_m3 setter:v]; }
X86_FORWARD(NSUInteger, renderTargetArrayLength, setRenderTargetArrayLength)
X86_FORWARD(NSUInteger, imageblockSampleLength, setImageblockSampleLength)
X86_FORWARD(NSUInteger, threadgroupMemoryLength, setThreadgroupMemoryLength)
X86_FORWARD(NSUInteger, tileWidth, setTileWidth)
X86_FORWARD(NSUInteger, tileHeight, setTileHeight)
X86_FORWARD(NSUInteger, defaultRasterSampleCount, setDefaultRasterSampleCount)
X86_FORWARD(NSUInteger, renderTargetWidth, setRenderTargetWidth)
X86_FORWARD(NSUInteger, renderTargetHeight, setRenderTargetHeight)
X86_FORWARD(id<MTLRasterizationRateMap>, rasterizationRateMap, setRasterizationRateMap)
X86_FORWARD(id<MTLBuffer>, visibilityResultBuffer, setVisibilityResultBuffer)
#undef X86_FORWARD
- (void)setVisibilityResultType:(MTLVisibilityResultType)v {
	_visibilityResultType = v;
	if ([_m3 respondsToSelector:@selector(setVisibilityResultType:)])
		((void (*)(id, SEL, MTLVisibilityResultType)) objc_msgSend)(_m3, @selector(setVisibilityResultType:), v);
}
- (void)setSupportColorAttachmentMapping:(BOOL)v {
	_supportColorAttachmentMapping = v;
	if ([_m3 respondsToSelector:@selector(setSupportColorAttachmentMapping:)])
		((void (*)(id, SEL, BOOL)) objc_msgSend)(_m3, @selector(setSupportColorAttachmentMapping:), v);
}
- (void)setSamplePositions:(const MTLSamplePosition*)positions count:(NSUInteger)count {
	[_m3 setSamplePositions:positions count:count];
}
- (NSUInteger)getSamplePositions:(MTLSamplePosition*)positions count:(NSUInteger)count {
	return [_m3 getSamplePositions:positions count:count];
}
X86_VALUE_CLASS
@end

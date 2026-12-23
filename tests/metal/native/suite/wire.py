"""VKMTL wire records as mtlvk reads them (linux/mtlvk/src/proto.rs, conn.rs) and the S3D1 case container.

Every request carries the same bytes a simulator connection would send. The pseudo-records
(WAIT, CHECK_TEX, CHECK_BUF, PATCH, NOTE) are interpreted only by `mtlvk selftest` with
MTLVK_TEST_SUITE (linux/mtlvk/src/conn/suite.rs).
"""
from struct import pack, unpack_from

# requests
HELLO, BUF_NEW, OBJ_DEL, TEX_NEW, TEX_REPLACE, TEX_GETBYTES, QUEUE_NEW, CB_COMMIT = 1, 2, 3, 4, 5, 6, 7, 8
EVENT_NEW, EVENT_SET, EVENT_GET, BUF_WRITE, BUF_READ, SYNC, LIB_NEW, FUNC_NEW = 9, 10, 11, 12, 13, 14, 15, 16
CPS_NEW, SAMPLER_NEW, RPS_NEW, DSS_NEW, TEX_NEW_BUF, TEX_VIEW = 17, 18, 19, 20, 21, 22
AS_SIZES, AS_NEW, AS_RESOURCE_ID = 35, 36, 37
# Intersection function tables (linux/mtlvk/src/conn/rt.rs): requests 38-40; C_CS_IFT binds one.
IFT_NEW, IFT_SET, IFT_SET_BUFFER = 38, 39, 40
# command buffer commands
C_COPY_BB, C_COPY_BT, C_COPY_TB, C_COPY_TT, C_FILL, C_MIPMAPS, C_RENDER_PASS = 1, 2, 3, 4, 5, 6, 7
C_SIGNAL, C_WAIT = 8, 9
C_RE_PIPELINE, C_RE_BUFFER, C_RE_BYTES, C_RE_TEXTURE, C_RE_SAMPLER, C_RE_BUFFER_OFFSET = 30, 31, 32, 33, 34, 35
C_RE_VIEWPORT, C_RE_SCISSOR, C_RE_CULL, C_RE_WINDING, C_RE_FILL, C_RE_DEPTH_BIAS = 36, 37, 38, 39, 40, 41
C_RE_STENCIL_REF, C_RE_BLEND_COLOR, C_RE_DSS, C_RE_DEPTH_CLIP, C_RE_DRAW, C_RE_DRAW_INDEXED = 42, 43, 44, 45, 46, 47
C_RE_END, C_RE_USE, C_RE_DRAW_INDIRECT, C_RE_DRAW_INDEXED_INDIRECT, C_RE_VIEWPORTS, C_RE_SCISSORS = 48, 49, 50, 51, 52, 53
C_AS_BEGIN, C_AS_BUILD, C_AS_REFIT, C_AS_COPY, C_AS_END, C_CS_AS, C_CS_IFT = 61, 62, 63, 64, 65, 66, 67
# suite pseudo-records
P_WAIT, P_CHECK_TEX, P_CHECK_BUF, P_PATCH, P_NOTE, P_REQUIRE = 0x10001, 0x10002, 0x10003, 0x10004, 0x10005, 0x10006
# {label, u32 offset, u32 length, expected}: the last sparse request's reply holds expected at offset (suite.rs)
P_CHECK_REPLY = 0x10007
P_INSTEAD = 0x10076     # {u32 sampler property, u32 0, expected}: the next texture check's other picture
LOD_BIAS, REDUCTION = 0, 1    # its sampler properties
C_CS_BEGIN, C_CS_PIPELINE, C_CS_BUFFER, C_CS_BYTES, C_CS_TEXTURE, C_CS_SAMPLER, C_CS_TGMEM = 10, 11, 12, 13, 14, 15, 16
C_CS_DISPATCH, C_CS_BARRIER, C_CS_USE, C_CS_END, C_CS_BUFFER_OFFSET, C_CS_DISPATCH_INDIRECT = 17, 18, 19, 20, 21, 22
# what the command buffer reaches without a command naming it (argument buffers, used heaps); metalhostd sends it last
C_TOUCH = 60
# mesh and tessellation (linux/mtlvk/src/conn/mesh.rs, conn/tess.rs): request 60, render commands 75..84, and
# RPS_NEW's tessellation block
MESH_RPS_NEW = 60
# newRenderPipelineStateWithTileDescriptor: the shim sends request 45 with no body; mtlvk answers a status word
TILE_RPS_NEW = 45
C_RE_MESH_BUFFER, C_RE_MESH_BUFFER_OFFSET, C_RE_MESH_BYTES = 75, 76, 77
C_RE_DRAW_MESH_THREADGROUPS, C_RE_DRAW_MESH_THREADS, C_RE_DRAW_MESH_INDIRECT = 78, 79, 80
C_RE_TESS_FACTOR_BUFFER, C_RE_DRAW_PATCHES, C_RE_DRAW_INDEXED_PATCHES, C_RE_TESS_FACTOR_SCALE = 81, 82, 83, 84
TESS_TAG = 0x53534554  # 'TESS'
# MTLRenderPipelineDescriptor's tessellation properties as the Apple pipeline script spells them (`tess=` of
# Case.pipeline), each with its Metal enum values
TESS_FIELDS = (
    ("tessellation_partition_mode", {"Pow2": 0, "Integer": 1, "FractionalOdd": 2, "FractionalEven": 3}, "Pow2"),
    ("tessellation_factor_step_function",
     {"Constant": 0, "PerPatch": 1, "PerInstance": 2, "PerPatchAndPerInstance": 3}, "Constant"),
    ("tessellation_factor_format", {"Half": 0}, "Half"),
    ("max_tessellation_factor", None, 16),
    ("tessellation_output_winding_order", {"Clockwise": 0, "CounterClockwise": 1}, "Clockwise"),
    ("tessellation_control_point_index_type", {"None": 0, "UInt16": 1, "UInt32": 2}, "None"),
    ("tessellation_factor_scale_enabled", None, False),
)
TESS_DEFAULT = (0, 0, 0, 16, 0, 0, 0)
OBJECT_STAGE, MESH_STAGE = 2, 3
# {u32 len, text}: a render encoder call the simulator client cannot carry (metalhostd's mesh stream,
# host/simshim/compat/simshim_meshstream.h); mtlvk fails the command buffer with the text
C_RE_REFUSE = 94
# binds with an attribute stride (linux/mtlvk/src/conn/stride.rs): compute 85-87, vertex 88-90
C_CS_BUFFER_STRIDE, C_CS_BUFFER_OFFSET_STRIDE, C_CS_BYTES_STRIDE = 85, 86, 87
C_RE_BUFFER_STRIDE, C_RE_BUFFER_OFFSET_STRIDE, C_RE_BYTES_STRIDE = 88, 89, 90
# MTLBufferLayoutStrideDynamic in a vertex descriptor on the wire
STRIDE_DYNAMIC = 0xFFFFFFFF
# the tile stage and object threadgroup memory (Metal 4 lane "pipes", linux/mtlvk/src/conn/tile.rs): render commands
# 98-99; setTile* binds are C_RE_BUFFER / _BUFFER_OFFSET / _BYTES / _TEXTURE / _SAMPLER with stage TILE_STAGE
C_RE_DISPATCH_TILE, C_RE_TGMEM = 98, 99
TILE_STAGE = 4

# Metal enums (MTL*), raw values
VERTEX, FRAGMENT = 0, 1
POINT, LINE, LINE_STRIP, TRIANGLE, TRIANGLE_STRIP = 0, 1, 2, 3, 4
TOPO_UNSPECIFIED, TOPO_POINT, TOPO_LINE, TOPO_TRIANGLE = 0, 1, 2, 3
U16, U32 = 0, 1
CULL_NONE, CULL_FRONT, CULL_BACK = 0, 1, 2
CW, CCW = 0, 1
FILL, LINES = 0, 1
CLIP, CLAMP = 0, 1
DONT_CARE, LOAD, CLEAR = 0, 1, 2
STORE_DONT_CARE, STORE, RESOLVE, STORE_AND_RESOLVE = 0, 1, 2, 3
TEX_1D, TEX_1D_ARRAY, TEX_2D, TEX_2D_ARRAY, TEX_2D_MS, TEX_CUBE, TEX_CUBE_ARRAY, TEX_3D = 0, 1, 2, 3, 4, 5, 6, 7
READ, WRITE, RENDER_TARGET, PIXEL_VIEW = 1, 2, 4, 0x10
SHARED, PRIVATE, MEMORYLESS = 0x00, 0x20, 0x30
COMPARE = dict(Never=0, Less=1, Equal=2, LessEqual=3, Greater=4, NotEqual=5, GreaterEqual=6, Always=7)
STENCIL_OP = dict(Keep=0, Zero=1, Replace=2, IncrementClamp=3, DecrementClamp=4, Invert=5,
                  IncrementWrap=6, DecrementWrap=7)
BLEND = dict(Zero=0, One=1, SourceColor=2, OneMinusSourceColor=3, SourceAlpha=4, OneMinusSourceAlpha=5,
             DestinationColor=6, OneMinusDestinationColor=7, DestinationAlpha=8, OneMinusDestinationAlpha=9,
             SourceAlphaSaturated=10, BlendColor=11, OneMinusBlendColor=12, BlendAlpha=13,
             OneMinusBlendAlpha=14, Source1Color=15, OneMinusSource1Color=16, Source1Alpha=17,
             OneMinusSource1Alpha=18)
BLEND_OP = dict(Add=0, Subtract=1, ReverseSubtract=2, Min=3, Max=4)
NEAREST, LINEAR = 0, 1
MIP_NONE, MIP_NEAREST, MIP_LINEAR = 0, 1, 2
ADDRESS = dict(ClampToEdge=0, MirrorClampToEdge=1, Repeat=2, MirrorRepeat=3, ClampToZero=4, ClampToBorderColor=5)
BORDER = dict(TransparentBlack=0, OpaqueBlack=1, OpaqueWhite=2)
STEP_CONSTANT, STEP_VERTEX, STEP_INSTANCE = 0, 1, 2
# MTLStepFunction of a kernel's [[stage_in]] layout (MTLStageInputOutputDescriptor)
STEP_GRID_X, STEP_GRID_Y, STEP_GRID_X_INDEXED, STEP_GRID_Y_INDEXED = 5, 6, 7, 8
IDENTITY_SWIZZLE = 0x05040302
SW_ZERO, SW_ONE, SW_RED, SW_GREEN, SW_BLUE, SW_ALPHA = 0, 1, 2, 3, 4, 5
# MTLVertexFormat
VF = dict(UChar2=1, UChar3=2, UChar4=3, Char2=4, Char3=5, Char4=6, UChar2Normalized=7, UChar3Normalized=8,
          UChar4Normalized=9, Char2Normalized=10, Char3Normalized=11, Char4Normalized=12, UShort2=13,
          UShort3=14, UShort4=15, Short2=16, Short3=17, Short4=18, UShort2Normalized=19,
          UShort3Normalized=20, UShort4Normalized=21, Short2Normalized=22, Short3Normalized=23,
          Short4Normalized=24, Half2=25, Half3=26, Half4=27, Float=28, Float2=29, Float3=30, Float4=31,
          Int=32, Int2=33, Int3=34, Int4=35, UInt=36, UInt2=37, UInt3=38, UInt4=39,
          Int1010102Normalized=40, UInt1010102Normalized=41, UChar4Normalized_BGRA=42, UChar=45, Char=46,
          UCharNormalized=47, CharNormalized=48, UShort=49, Short=50, UShortNormalized=51,
          ShortNormalized=52, Half=53, FloatRG11B10=54, FloatRGB9E5=55)
# MTLDataType for function constants
DT = dict(Float=3, Float2=4, Float4=6, Half=16, Int=29, Int2=30, Int4=32, UInt=33, UInt2=34, UInt4=36,
          Short=37, UShort=41, Char=45, UChar=49, Bool=53)


def u32(*v):
    return pack(f"<{len(v)}I", *v)


def u64(*v):
    return pack(f"<{len(v)}Q", *v)


def f64(*v):
    return pack(f"<{len(v)}d", *v)


def f32(*v):
    return pack(f"<{len(v)}f", *v)


def text(s):
    b = s.encode()
    return u32(len(b)) + b


def cmd(kind, body=b""):
    return u32(kind, len(body)) + body


def swizzle(r=SW_RED, g=SW_GREEN, b=SW_BLUE, a=SW_ALPHA):
    return r | g << 8 | b << 16 | a << 24


def texdesc(ttype, fmt, w, h=1, d=1, mips=1, samples=1, array=1, storage=PRIVATE, usage=READ | RENDER_TARGET,
            swz=IDENTITY_SWIZZLE):
    return u32(ttype, fmt) + u64(w, h, d) + u32(mips, samples) + u64(array, storage, usage) + u32(swz, 1)


def region(x, y, z, w, h, d):
    return u64(x, y, z, w, h, d)


class Attachment:
    """One C_RENDER_PASS attachment record."""

    def __init__(self, tex=0, level=0, slice=0, plane=0, load=CLEAR, store=STORE, clear=(0, 0, 0, 0),
                 resolve=0, resolve_level=0, resolve_slice=0, resolve_filter=0):
        self.__dict__.update(locals())
        del self.__dict__["self"]

    def encode(self):
        # resolve_filter: a depth attachment's MTLMultisampleDepthResolveFilter (Sample0 0, Min 1, Max 2), a stencil
        # attachment's MTLMultisampleStencilResolveFilter (Sample0 0, DepthResolvedSample 1)
        return (u64(self.tex) + u32(self.level, self.slice, self.plane, self.load, self.store, self.resolve_filter)
                + f64(*[float(c) for c in self.clear]) + u64(self.resolve) + u32(self.resolve_level, self.resolve_slice))


C_RENDER_PASS_TILE = 112


def render_pass(colors, w, h, depth=None, stencil=None, layers=1, samples=1, *,
                tile_size=(0, 0), imageblock_sample_length=0, threadgroup_memory_length=0):
    colors = list(colors) + [None] * (8 - len(colors))
    body = b"".join((a or Attachment()).encode() for a in colors)
    body += (depth or Attachment()).encode() + (stencil or Attachment()).encode()
    body += u64(w, h, layers, samples)
    tw, th = tile_size
    if bool(tw) != bool(th):
        raise ValueError("tile width and height must be set together")
    if tw or imageblock_sample_length or threadgroup_memory_length:
        return cmd(C_RENDER_PASS_TILE, body + u64(tw, th, imageblock_sample_length, threadgroup_memory_length))
    return cmd(C_RENDER_PASS, body)


# render encoder commands
def pipeline(rps):
    return cmd(C_RE_PIPELINE, u64(rps))


def buffer(stage, index, buf, offset=0):
    return cmd(C_RE_BUFFER, u64(buf, offset) + u32(stage, index))


def re_vft(index, table, stage=FRAGMENT):
    """setFragmentVisibleFunctionTable:atBufferIndex: (table 0 unbinds); fragment (1) is the only stage."""
    return cmd(C_RE_VFT, u64(table) + u32(stage, index))


def buffer_offset(stage, index, offset):
    return cmd(C_RE_BUFFER_OFFSET, u64(offset) + u32(stage, index))


def set_bytes(stage, index, data):
    return cmd(C_RE_BYTES, u32(stage, index, len(data), 0) + data)



def vertex_buffer_stride(index, buf, offset, stride):
    """setVertexBuffer:offset:attributeStride:atIndex:"""
    return cmd(C_RE_BUFFER_STRIDE, u64(buf, offset, stride) + u32(index, 0))


def vertex_buffer_offset_stride(index, offset, stride):
    """setVertexBufferOffset:attributeStride:atIndex:"""
    return cmd(C_RE_BUFFER_OFFSET_STRIDE, u64(offset, stride) + u32(index, 0))


def vertex_bytes_stride(index, data, stride):
    """setVertexBytes:length:attributeStride:atIndex:"""
    return cmd(C_RE_BYTES_STRIDE, u64(stride) + u32(index, len(data)) + data)

def texture(stage, index, tex):
    return cmd(C_RE_TEXTURE, u64(tex) + u32(stage, index))


def sampler(stage, index, smp, lod=None):
    lo, hi = lod or (0.0, 0.0)
    return cmd(C_RE_SAMPLER, u64(smp) + u32(stage, index, int(lod is not None)) + f32(lo, hi))


def viewport(x, y, w, h, znear=0.0, zfar=1.0):
    return cmd(C_RE_VIEWPORT, f64(x, y, w, h, znear, zfar))


def scissor(x, y, w, h):
    return cmd(C_RE_SCISSOR, u64(x, y, w, h))


def viewports(vps):
    """setViewports:count: with (x, y, w, h, znear, zfar) per viewport."""
    return cmd(C_RE_VIEWPORTS, u32(len(vps), 0) + b"".join(f64(*v) for v in vps))


def scissors(rects):
    """setScissorRects:count: with (x, y, w, h) per rect."""
    return cmd(C_RE_SCISSORS, u32(len(rects), 0) + b"".join(u64(*r) for r in rects))


def cull(mode):
    return cmd(C_RE_CULL, u32(mode))


def winding(w):
    return cmd(C_RE_WINDING, u32(w))


def fill_mode(m):
    return cmd(C_RE_FILL, u32(m))


def depth_clip(m):
    return cmd(C_RE_DEPTH_CLIP, u32(m))


def depth_bias(bias, slope, clamp):
    return cmd(C_RE_DEPTH_BIAS, f32(bias, slope, clamp))


def stencil_ref(front, back=None):
    return cmd(C_RE_STENCIL_REF, u32(front, front if back is None else back))


def blend_color(r, g, b, a):
    return cmd(C_RE_BLEND_COLOR, f32(r, g, b, a))


def dss(state):
    return cmd(C_RE_DSS, u64(state))


def draw(prim, start, count, instances=1, base_instance=0):
    return cmd(C_RE_DRAW, u32(prim, start, count, instances, base_instance))


def draw_indexed(prim, count, index_type, index_buffer, offset=0, instances=1, base_vertex=0, base_instance=0):
    return cmd(C_RE_DRAW_INDEXED, u32(prim, count, index_type, instances) + u64(index_buffer, offset)
               + pack("<iI", base_vertex, base_instance))


def draw_indirect(prim, buf, offset=0):
    return cmd(C_RE_DRAW_INDIRECT, u32(prim, 0) + u64(buf, offset))


def draw_indexed_indirect(prim, index_type, index_buffer, index_offset, buf, offset=0):
    return cmd(C_RE_DRAW_INDEXED_INDIRECT, u32(prim, index_type) + u64(index_buffer, index_offset, buf, offset))


def mesh_buffer(stage, index, buf, offset=0):
    """setObjectBuffer / setMeshBuffer (stage OBJECT_STAGE or MESH_STAGE)."""
    return cmd(C_RE_MESH_BUFFER, u64(buf, offset) + u32(stage, index))


def mesh_buffer_offset(stage, index, offset):
    return cmd(C_RE_MESH_BUFFER_OFFSET, u64(offset) + u32(stage, index))


def mesh_bytes(stage, index, data):
    return cmd(C_RE_MESH_BYTES, u32(stage, index, len(data), 0) + data)


def dispatch_tile(width, height):
    """dispatchThreadsPerTile: with the bound tile render pipeline."""
    return cmd(C_RE_DISPATCH_TILE, u32(width, height))


def threadgroup_memory(stage, index, length, offset=0):
    """setObjectThreadgroupMemoryLength:atIndex: (OBJECT_STAGE) or setThreadgroupMemoryLength:offset:atIndex: (TILE_STAGE)."""
    return cmd(C_RE_TGMEM, u32(stage, index, length, offset))


def draw_mesh_threadgroups(grid, object_threads, mesh_threads):
    return cmd(C_RE_DRAW_MESH_THREADGROUPS, u32(*grid, *object_threads, *mesh_threads))


def draw_mesh_threads(grid, object_threads, mesh_threads):
    return cmd(C_RE_DRAW_MESH_THREADS, u32(*grid, *object_threads, *mesh_threads))


def draw_mesh_indirect(buf, offset, object_threads, mesh_threads):
    return cmd(C_RE_DRAW_MESH_INDIRECT, u64(buf, offset) + u32(*object_threads, *mesh_threads))


def re_refuse(text):
    """what metalhostd sends for a render encoder call it does not carry: the command buffer fails with text"""
    b = text.encode()
    return cmd(C_RE_REFUSE, u32(len(b)) + b)


def tess_factor_buffer(buf, offset=0, instance_stride=0):
    return cmd(C_RE_TESS_FACTOR_BUFFER, u64(buf, offset) + u32(instance_stride, 0))


def draw_patches(control_points, start, count, patch_index_buffer=0, patch_index_offset=0, instances=1,
                 base_instance=0):
    return cmd(C_RE_DRAW_PATCHES, u32(control_points, start, count, instances, base_instance, 0)
               + u64(patch_index_buffer, patch_index_offset))


def draw_indexed_patches(control_points, start, count, control_point_buffer, control_point_offset=0,
                         patch_index_buffer=0, patch_index_offset=0, instances=1, base_instance=0):
    return cmd(C_RE_DRAW_INDEXED_PATCHES, u32(control_points, start, count, instances, base_instance, 0)
               + u64(patch_index_buffer, patch_index_offset, control_point_buffer, control_point_offset))


def tess_factor_scale(scale):
    return cmd(C_RE_TESS_FACTOR_SCALE, f32(scale) + u32(0))


def tess_values(tess):
    """The wire values of a tessellation dict (Apple script names, `TESS_FIELDS`); unnamed fields are Metal's
    defaults."""
    unknown = set(tess) - {k for k, _, _ in TESS_FIELDS}
    if unknown:
        raise ValueError(f"unknown tessellation fields {sorted(unknown)}")
    out = []
    for key, values, default in TESS_FIELDS:
        v = tess.get(key, default)
        out.append(values[v] if values else int(v))
    return tuple(out)


def tess_block(tess):
    """RPS_NEW's tessellation block after the vertex descriptor: {u32 'TESS', partition, step, format,
    maxFactor, winding, controlPointIndexType, factorScaleEnabled}."""
    return u32(TESS_TAG, *tess_values(tess))


def tess_header(values):
    """The suffix of the native compiler request's header line for tessellation wire values (mtlvk conn/tess.rs
    Tess::header_suffix): empty for Metal's defaults."""
    return "" if tuple(values) == TESS_DEFAULT else " tess " + " ".join(str(v) for v in values)


def use(resource, usage=1, is_texture=False):
    return cmd(C_RE_USE, u64(resource) + u32(usage, int(is_texture)))


def end():
    return cmd(C_RE_END)


# blit commands
def copy_texture_to_buffer(tex, slice, level, origin, size, buf, offset, bpr, bpi):
    return cmd(C_COPY_TB, u64(tex) + u32(slice, level) + u64(*origin) + u64(*size) + u64(buf, offset, bpr, bpi))


def copy_buffer_to_texture(buf, offset, bpr, bpi, size, tex, slice, level, origin):
    return cmd(C_COPY_BT, u64(buf, offset, bpr, bpi) + u64(*size) + u64(tex) + u32(slice, level) + u64(*origin))


def copy_texture_to_texture(src, slice, level, origin, size, dst, dst_slice, dst_level, dst_origin):
    """copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:
    destinationOrigin: (mtlvk conn.rs blit_command C_COPY_TT)."""
    return cmd(C_COPY_TT, u64(src) + u32(slice, level) + u64(*origin) + u64(*size) + u64(dst)
               + u32(dst_slice, dst_level) + u64(*dst_origin))


def generate_mipmaps(tex):
    return cmd(C_MIPMAPS, u64(tex))


# compare specs for CHECK records (linux/mtlvk/src/conn/suite.rs Spec)
UNSIGNED, SIGNED, HALF, FLOAT, FIELDS, RG11B10F, RGB9E5 = 0, 1, 2, 3, 4, 5, 6


def spec(kind, chan, pixel, row, tol=0.0, fields=(), care=False):
    slots = list(fields) + [(0, 0)] * (4 - len(fields))
    body = u32(kind, chan, pixel, len(fields))
    for s, w in slots:
        body += u32(s, w)
    return body + f64(tol) + u32(row, int(care))


# Triangle and instance acceleration structures (linux/mtlvk/src/conn/rt.rs)
def triangle_geometry(vertex_buf, triangle_count, vertex_off=0, vertex_stride=12, vertex_format=30,
                      index_buf=0, index_off=0, index_type=U32, opaque=True, allow_duplicate=False, ift_offset=0):
    flags = int(opaque) | (int(allow_duplicate) << 1)
    return (u64(vertex_buf, vertex_off, vertex_stride) + u32(vertex_format, index_type if index_buf else 0xffffffff)
            + u64(index_buf, index_off) + u32(triangle_count, flags, ift_offset, 0))


def box_geometry(box_buf, box_count, box_off=0, box_stride=24, opaque=True, allow_duplicate=False, ift_offset=0):
    """MTLAccelerationStructureBoundingBoxGeometryDescriptor: MTLAxisAlignedBoundingBox records (min, max)."""
    flags = int(opaque) | (int(allow_duplicate) << 1)
    return u64(box_buf, box_off, box_stride) + u32(box_count, flags, ift_offset, 0)


def desc_boxes(geometries, usage=0):
    """A primitive bounding-box acceleration structure of box_geometry records."""
    return u32(2, usage, len(geometries), 0) + b"".join(geometries)


def desc_triangles(vertex_buf, triangle_count=None, usage=0, **geometry):
    """Pass a vertex buffer and count, or a list of triangle_geometry records for multiple geometries."""
    records = ([triangle_geometry(vertex_buf, triangle_count, **geometry)] if triangle_count is not None
               else list(vertex_buf))
    return u32(1, usage, len(records), 0) + b"".join(records)


def desc_instances(buffer, count, structures, *, offset=0, stride=None, user_id=False, usage=0):
    """Static Metal descriptors and the ordered instancedAccelerationStructures handle array."""
    if stride is None:
        stride = 68 if user_id else 64
    return (u32(3, usage, count, 0) + u64(buffer, offset, stride) + u32(int(user_id), len(structures))
            + u64(*structures))


def as_sizes(desc):
    """Request record for Case.records. The reply contains three byte counts."""
    return AS_SIZES, desc


def as_begin():
    return cmd(C_AS_BEGIN)


def as_build(dst, scratch, off, desc):
    return cmd(C_AS_BUILD, u64(dst, scratch, off) + desc)


def as_refit(src, dst, scratch, off, desc):
    return cmd(C_AS_REFIT, u64(src, dst, scratch, off) + desc)


def as_copy(src, dst):
    return cmd(C_AS_COPY, u64(src, dst))


def as_end():
    return cmd(C_AS_END)


def cs_as(accel, index):
    return cmd(C_CS_AS, u64(accel) + u32(index))


def cs_ift(ift, index):
    return cmd(C_CS_IFT, u64(ift) + u32(index))


# compute encoder commands (linux/mtlvk/src/conn.rs compute_command)
def cs_begin(concurrent=False):
    return cmd(C_CS_BEGIN, u32(int(concurrent)))


def cs_pipeline(cps):
    return cmd(C_CS_PIPELINE, u64(cps))


def cs_buffer(index, buf, offset=0):
    return cmd(C_CS_BUFFER, u64(buf, offset) + u32(index))


def cs_vft(index, table):
    """setVisibleFunctionTable:atBufferIndex: (table 0 unbinds)."""
    return cmd(C_CS_VFT, u64(table) + u32(index))


def cs_buffer_stride(index, buf, offset, stride):
    """setBuffer:offset:attributeStride:atIndex: (and what an MTL4 compute argument table's
    setAddress:attributeStride:atIndex: becomes in the simulator's replay)"""
    return cmd(C_CS_BUFFER_STRIDE, u64(buf, offset, stride) + u32(index, 0))


def cs_buffer_offset_stride(index, offset, stride):
    """setBufferOffset:attributeStride:atIndex:"""
    return cmd(C_CS_BUFFER_OFFSET_STRIDE, u64(offset, stride) + u32(index, 0))


def cs_bytes_stride(index, data, stride):
    """setBytes:length:attributeStride:atIndex:"""
    return cmd(C_CS_BYTES_STRIDE, u64(stride) + u32(index, len(data)) + data)


def stage_in_region(origin, size):
    """setStageInRegion: (MTLRegion origin and size, three each)"""
    return cmd(C_CS_STAGE_IN_REGION, u64(*origin, *size))


def cs_buffer_offset(index, offset):
    return cmd(C_CS_BUFFER_OFFSET, u64(offset) + u32(index))


def cs_bytes(index, data):
    return cmd(C_CS_BYTES, u32(index, len(data)) + data)


def cs_texture(index, tex):
    return cmd(C_CS_TEXTURE, u64(tex) + u32(index))


def cs_sampler(index, smp, lod=None):
    lo, hi = lod or (0.0, 0.0)
    return cmd(C_CS_SAMPLER, u64(smp) + u32(index, int(lod is not None)) + pack("<ff", lo, hi))


def cs_tgmem(index, length):
    return cmd(C_CS_TGMEM, u32(length, index))


# setImageblockWidth:height: (linux/mtlvk/src/proto.rs C_CS_IMAGEBLOCK; conn.rs: {u32 width, u32 height})
C_CS_IMAGEBLOCK = 92


def cs_imageblock(width, height):
    return cmd(C_CS_IMAGEBLOCK, u32(width, height))


# A render encoder's memoryBarrierWithScope:afterStages:beforeStages: (linux/mtlvk/src/proto.rs C_RE_BARRIER;
# {u64 scope, u32 after, u32 before}). MTLBarrierScope: 1 buffers, 2 textures; MTLRenderStages: 1 vertex, 2 fragment,
# 4 tile, 8 object, 16 mesh.
C_RE_BARRIER = 97
RS_VERTEX, RS_FRAGMENT, RS_MESH = 1, 2, 16


def re_barrier(after, before, scope=3):
    return cmd(C_RE_BARRIER, u64(scope) + u32(after, before))


# Occlusion queries (linux/mtlvk/src/conn/visibility.rs): the visibilityResultBuffer of the next render pass
# {u64 buffer, u32 MTLVisibilityResultType, u32 goes on}, and setVisibilityResultMode:offset: in it {u64 offset, u32 mode,
# u32 pad}.
C_VISIBILITY_BUFFER, C_RE_VISIBILITY = 113, 114
VIS_OFF, VIS_BOOLEAN, VIS_COUNTING = 0, 1, 2


def visibility_buffer(buf, accumulate=False, goes_on=False):
    """Before a pass. goes_on: the pass is another encoder of the last pass's parallel encoder."""
    return cmd(C_VISIBILITY_BUFFER, u64(buf) + u32(int(accumulate), int(goes_on)))


def visibility(mode, offset=0):
    return cmd(C_RE_VISIBILITY, u64(offset) + u32(mode, 0))


# Metal 4 counter heaps (linux/mtlvk/src/conn/timestamp.rs; host/metalhostd/vkmtl_proto.h vkmtl_ts_header): request
# TS_INFO answers the GPU's timestamp ticks per second; blit command C_TIMESTAMP {u64 buffer, u64 offset} writes the
# GPU's timestamp (raw ticks) into 8 bytes of a buffer once the work before it has completed. A heap's store is a
# TS_HEADER-byte header, then one 8-byte entry per timestamp. Suite checks P_CHECK_TIMES / P_CHECK_SAME (suite.rs).
TS_INFO, C_TIMESTAMP = 73, 93
FEATURE_TIMESTAMPS = 0x400
TS_HEADER, TS_MAGIC, TS_VERSION = 128, b"x86Sim MTL4 ts\0\1", 1
P_CHECK_TIMES, P_CHECK_SAME = 0x10073, 0x10074
P_CHECK_BARRIERS = 0x10075  # the last timed wait's barriers against the one's before it (suite.rs)


def timestamp(buf, offset):
    return cmd(C_TIMESTAMP, u64(buf, offset))


def ts_entry(index):
    """The offset of a counter heap's entry in its store."""
    return TS_HEADER + 8 * index


def ts_header(count):
    """The header a counter heap's store begins with as the client writes it (vkmtl_ts_header: magic, count, frequency
    and state 0 until metalhostd answers, version, why)."""
    return TS_MAGIC + u64(count, 0) + u32(0, TS_VERSION) + bytes(88)


def copy_buffer(src, src_offset, dst, dst_offset, size):
    """copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size: (mtlvk conn.rs blit_command C_COPY_BB)."""
    return cmd(C_COPY_BB, u64(src, src_offset, dst, dst_offset, size))


def dispatch_threads(grid, group):
    return cmd(C_CS_DISPATCH, u32(0, 0) + u64(*grid, *group))


def dispatch_threadgroups(groups, group):
    return cmd(C_CS_DISPATCH, u32(1, 0) + u64(*groups, *group))


def dispatch_indirect(buf, offset, group):
    return cmd(C_CS_DISPATCH_INDIRECT, u64(buf, offset, *group))


def cs_barrier(scope=1):
    return cmd(C_CS_BARRIER, u64(scope))


# barrierAfterQueueStages:beforeStages: of the open encoder (linux/mtlvk/src/proto.rs C_QUEUE_BARRIER; {u64 after,
# u64 before}, MTLStages)
C_QUEUE_BARRIER = 100


def queue_barrier(after, before):
    return cmd(C_QUEUE_BARRIER, u64(after, before))


def cs_use(resource, usage=1, is_texture=False):
    return cmd(C_CS_USE, u64(resource) + u32(usage, int(is_texture)))


def cs_end():
    return cmd(C_CS_END)


def touch(*ids):
    """C_TOUCH: buffers and textures the command buffer reaches with no command naming them."""
    return cmd(C_TOUCH, u32(len(ids), 0) + u64(*ids))


# indirect command buffers (linux/mtlvk/src/conn/icb.rs; vkmtl_proto.h VKMTL_ICB_*)
ICB_NEW, ICB_ENCODE, ICB_RESET = 23, 24, 25
# GPU-encoded ICBs (conn/icbgpu.rs): {u64 icb} / {u64 pipeline, u32 kind, u32 pad} -> resource ID
ICB_GPU, PSO_RID = 26, 27
C_CS_STAGE_IN_REGION = 23
# Visible function tables (linux/mtlvk/src/conn/ftab.rs): requests 50-54, compute command 27, render command 28.
CPS_NEW_LINKED, VFT_NEW, VFT_SET = 50, 51, 52
RPS_LINKED, VFT_NEW_RENDER = 53, 54
C_CS_VFT = 27
C_RE_VFT = 28
# Metal 4 link (conn/ftab.rs; vkmtl_proto.h VKMTL_CPS_LINK / VKMTL_RPS_LINK): requests 70-71 carry every list of a
# pipeline's MTLLinkedFunctions in one `vkmtl_linked` block (`linked`).
CPS_LINK, RPS_LINK = 70, 71


def linked(functions=(), private=(), binary=(), groups=None):
    """vkmtl_linked: {u32 nFunctions, nPrivate, nBinary, nGroups, (functions, private, binary) function ids,
    nGroups x {u32 count, u32 nameLen, name, count x u64}} (MTLLinkedFunctions functions, privateFunctions,
    binaryFunctions, groups {name: ids})."""
    groups = dict(groups or {})
    out = u32(len(functions), len(private), len(binary), len(groups)) + u64(*functions, *private, *binary)
    for name, members in sorted(groups.items()):  # metalhostd sends them by name
        out += u32(len(members), len(name.encode())) + name.encode() + u64(*members)
    return out


def read_linked(body, at):
    """(the vkmtl_linked block at `at` as {"functions", "private", "binary": ids, "groups": {name: ids}}, its end)."""
    nf, np, nb, ng = unpack_from("<4I", body, at)
    at += 16
    ids = list(unpack_from(f"<{nf + np + nb}Q", body, at))
    at += 8 * len(ids)
    out = {"functions": ids[:nf], "private": ids[nf:nf + np], "binary": ids[nf + np:], "groups": {}}
    for _ in range(ng):
        count, ln = unpack_from("<II", body, at)
        name = body[at + 8:at + 8 + ln].decode()
        at += 8 + ln
        out["groups"][name] = list(unpack_from(f"<{count}Q", body, at))
        at += 8 * count
    return out, at
C_CS_EXECUTE_ICB, C_CS_EXECUTE_ICB_INDIRECT, C_ICB_CLEAR_BARRIER = 24, 25, 26
C_RE_EXECUTE_ICB, C_RE_EXECUTE_ICB_INDIRECT, C_ICB_RESET_CMD, C_ICB_REFUSE, C_ICB_BLIT_RESET, C_ICB_BLIT_COPY = \
    54, 55, 56, 57, 58, 59
# MTLIndirectCommandType
ICB_DRAW, ICB_DRAW_INDEXED, ICB_DRAW_PATCHES, ICB_DRAW_INDEXED_PATCHES = 1, 2, 4, 8
ICB_DISPATCH, ICB_DISPATCH_THREADS, ICB_MESH_THREADGROUPS, ICB_MESH_THREADS = 32, 64, 128, 256
# vkmtl_icbdesc.inherit
INHERIT_PIPELINE, INHERIT_BUFFERS, INHERIT_DEPTH_STENCIL, INHERIT_DEPTH_BIAS = 1, 2, 4, 8
INHERIT_CULL, INHERIT_DEPTH_CLIP, INHERIT_WINDING, INHERIT_FILL = 16, 32, 64, 128
# the newer render-state inherit properties are YES by default in Metal
INHERIT_RENDER_STATE = INHERIT_DEPTH_STENCIL | INHERIT_DEPTH_BIAS | INHERIT_CULL | INHERIT_DEPTH_CLIP | INHERIT_WINDING \
    | INHERIT_FILL


def icb_desc(types, count, inherit=INHERIT_RENDER_STATE, max_vertex=0, max_fragment=0, max_kernel=0, max_tgmem=0,
             flags=0, options=0):
    """vkmtl_icbdesc"""
    return u32(types, inherit, max_vertex, max_fragment, max_kernel, max_tgmem, count, flags) + u64(options)


def icb_entry(icb, index, record):
    """One ICB_ENCODE entry from an encoder command record (cmd(...)): the command's kind and body."""
    kind, n = unpack_from("<II", record)
    assert len(record) == 8 + n
    return u64(icb) + u32(index, kind, n) + record[8:]


def icb_encode(entries):
    return u32(len(entries), 0) + b"".join(entries)


def icb_reset_cmd():
    return cmd(C_ICB_RESET_CMD)


def icb_set_barrier():
    return cmd(C_CS_BARRIER)


def icb_clear_barrier():
    return cmd(C_ICB_CLEAR_BARRIER)


def execute_icb(icb, location, length):
    return cmd(C_RE_EXECUTE_ICB, u64(icb, location, length))


def cs_execute_icb(icb, location, length):
    return cmd(C_CS_EXECUTE_ICB, u64(icb, location, length))


def icb_blit_reset(icb, location, length):
    return cmd(C_ICB_BLIT_RESET, u64(icb, location, length))


def icb_blit_copy(src, location, length, dst, index):
    return cmd(C_ICB_BLIT_COPY, u64(src, location, length, dst, index))


# modern-raster (requests 90-99, render commands 110-119): linux/mtlvk/src/conn/raster.rs ---------------------------
RRM_NEW = 90
C_RE_RATE_MAP = 110


def rate_map_new(rid, screen_w, screen_h, horizontal, vertical):
    """RRM_NEW body: one layer, MTLRasterizationRateLayerDescriptor horizontal / vertical sample rates."""
    return (u64(rid, screen_w, screen_h) + u32(1, 0) + u32(len(horizontal), len(vertical))
            + f32(*horizontal) + f32(*vertical))


def rate_map(rid):
    """MTLRenderPassDescriptor.rasterizationRateMap of the render pass just begun."""
    return cmd(C_RE_RATE_MAP, u64(rid))


# x86Sim modern-raster: vertex amplification (render command 111, mtlvk conn/amplify.rs)
C_RE_AMPLIFY = 111


def amplify(count, mappings=None):
    """setVertexAmplificationCount(count, viewMappings:): mappings is None or count (viewport, render target) offset pairs."""
    mappings = list(mappings or [])
    body = u32(count, len(mappings))
    for vp, rt in mappings:
        body += u32(vp, rt)
    return cmd(C_RE_AMPLIFY, body)


# x86Sim Metal 4 sparse (requests 76-79, commands 95-96; linux/mtlvk/src/conn/sparse.rs, vkmtl_proto.h) -------------
SPARSE_POOL_NEW, SPARSE_TEX_NEW, SPARSE_BUF_NEW, SPARSE_POOL_USED = 76, 77, 78, 79
C_SPARSE_TEXTURE, C_SPARSE_BUFFER = 95, 96
FEATURE_SPARSE = 0x100
# a pool's kind: a Metal 3 sparse heap (MTLHeapTypeSparse) hands out its pages; a placement heap's pages are named
SPARSE_HEAP, SPARSE_PLACEMENT = 1, 2
# MTLSparseTextureMappingMode
SPARSE_MAP, SPARSE_UNMAP = 0, 1
# C_SPARSE_TEXTURE ops
SPARSE_UPDATE, SPARSE_COPY, SPARSE_MOVE, SPARSE_INDIRECT = 1, 2, 3, 4
# a Metal 3 heap's update names no page: the pool hands out its free ones
SPARSE_ANY_PAGE = (1 << 64) - 1
# offsets in SPARSE_TEX_NEW's reply {i32 status, u32 firstMipmapInTail, u64 gpuResourceID, u64 tailSizeInBytes,
# u32 tile[3], u32 pad, err} and SPARSE_POOL_USED's {i32 status, u32 pad, u64 usedBytes}
SPARSE_TEX_FIRST_IN_TAIL, SPARSE_TEX_TAIL_BYTES, SPARSE_TEX_TILE, SPARSE_POOL_USED_BYTES = 4, 16, 24, 8


def sparse_pool_new(pid, size, page, kind):
    """SPARSE_POOL_NEW body: a sparse heap's (kind SPARSE_HEAP) or placement heap's (SPARSE_PLACEMENT) pool."""
    return u64(pid, size) + u32(page, kind)


def sparse_tex_new(tid, page, desc):
    """SPARSE_TEX_NEW body: a sparse texture of `page`-byte pages (texdesc), all of it unmapped."""
    return u64(tid) + u32(page, 0) + desc


def sparse_buf_new(bid, length, page, options=PRIVATE):
    """SPARSE_BUF_NEW body: a placement sparse buffer (newBufferWithLength:options:placementSparsePageSize:)."""
    return u64(bid, length, options) + u32(page, 0)


def sparse_texture(op, mode, tex, pool=0, source=0, level=0, slice=0, src_level=0, src_slice=0,
                   region=(0, 0, 0, 1, 1, 1), origin=(0, 0, 0), page=SPARSE_ANY_PAGE, indirect=0):
    """C_SPARSE_TEXTURE: a texture's mapping change (regions and origins in tiles, page the pool's page of the
    region's first tile, the rest following in raster order)."""
    body = u32(op, mode) + u64(tex, pool, source) + u32(level, slice, src_level, src_slice)
    return cmd(C_SPARSE_TEXTURE, body + u64(*region) + u64(*origin) + u64(page, indirect))


def sparse_texture_update(tex, mode, pool, level, slice, region, page=SPARSE_ANY_PAGE):
    """updateTextureMapping(s) / MTL4UpdateSparseTextureMappingOperation (heapOffset = page)."""
    return sparse_texture(SPARSE_UPDATE, mode, tex, pool, level=level, slice=slice, region=region, page=page)


def sparse_texture_copy(dst, level, slice, origin, src, src_level, src_slice, region):
    """MTL4CopySparseTextureMappingOperation: dst's tiles at origin take what src's region maps."""
    return sparse_texture(SPARSE_COPY, 0, dst, 0, src, level, slice, src_level, src_slice, region, origin)


def sparse_texture_move(dst, level, slice, origin, src, src_level, src_slice, region):
    """moveTextureMappingsFromTexture: each unmapped destination tile takes its source tile's mapping."""
    return sparse_texture(SPARSE_MOVE, 0, dst, 0, src, level, slice, src_level, src_slice, region, origin)


def sparse_texture_indirect(tex, mode, pool, buf, offset):
    """updateTextureMapping:mode:indirectBuffer:indirectBufferOffset: (MTLMapIndirectBufferFormat at offset:
    u32 numMappings, then that many MTLMapIndirectArguments)."""
    return sparse_texture(SPARSE_INDIRECT, mode, tex, pool, buf, indirect=offset)


def sparse_buffer_update(buf, mode, pool, start, count, page=0):
    """MTL4UpdateSparseBufferMappingOperation: tiles [start, start + count) take pages from `page` on."""
    return cmd(C_SPARSE_BUFFER, u32(SPARSE_UPDATE, mode) + u64(buf, pool, 0, start, count, page))


def sparse_buffer_copy(dst, offset, src, start, count):
    """MTL4CopySparseBufferMappingOperation: dst's tiles [offset, offset + count) take src's [start, start + count)."""
    return cmd(C_SPARSE_BUFFER, u32(SPARSE_COPY, 0) + u64(dst, 0, src, start, count, offset))

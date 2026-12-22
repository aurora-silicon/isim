"""Metal 4 (MTL4) cases as the simulator carries them (tests/metal/native/mtl4.md): libsimshim
(host/simshim/compat/simshim_mtl4.m) records each MTL4CommandBuffer in the client and replays a commit's command
buffers into one Metal 3 command buffer of the MTL4 queue's own Metal 3 queue. So each case is the exact wire that
replay sends for the MTL4 calls in its docstring:

* MTL4ArgumentTable setAddress / setTexture are taken at each dispatch or draw and become CS_BUFFER / BUFFER /
  TEXTURE of the buffer whose gpuAddress range holds the address (with the offset into it), for the stages the table
  is set on; a table whose bindings did not change since the last draw on the stage sends nothing; a changed table
  re-sends every slot it holds;
* the unified compute encoder's dispatches go to one concurrent Metal 3 compute encoder (CS_BEGIN 1 at its first
  command), as MTL4 runs them;
* barriers (barrierAfterEncoderStages / barrierAfterQueueStages) send something only inside an encoder: after a
  dispatch, one from dispatch to dispatch becomes CS_BARRIER; after a draw, one from render stages to render stages
  becomes C_RE_BARRIER. Metal 3 orders encoders, which is at least what the other barriers ask for; the cases check
  exactly that the consumer sees the producer's writes;
* the queue's residency set (addResidencySet) is used on the Metal 3 command buffer, which simshim_residency.c ends
  with a compute encoder of useResources: CS_USE of every allocation (buffers read | write, textures read);
* setAddress:attributeStride: (the stride a layout of MTLBufferLayoutStrideDynamic fetches at) becomes RE_BUFFER_STRIDE
  in the vertex stage's table and CS_BUFFER_STRIDE in a compute table (the Metal 3.1 attributeStride binds), never
  their offset forms: a changed table re-sends every slot whole; setRenderPipelineState re-sends the vertex table even
  unchanged (the new pipeline's layouts may read other strides). MTL4 compute has no stage-in (no
  stageInputDescriptor on MTL4ComputePipelineDescriptor, no setStageInRegion), so a compute table's stride reaches no
  fetch: the kernel reads the bind as a plain pointer.
* an MTL4Compiler pipeline is the replay's Metal 3 pipeline: MTL4StaticLinkingDescriptor functionDescriptors /
  privateFunctionDescriptors / groups become its MTLLinkedFunctions, which libsimshim tags on the serialized
  descriptor and metalhostd sends whole as CPS_LINK (request 70; vkmtl.m vk_link_take).

Mesh render pipelines from the MTL4Compiler (MTL4MeshRenderPipelineDescriptor) are Metal 3 mesh render pipelines
(MESH_RPS_NEW); like every MTL4 render pipeline they name no depth or stencil format, so the replay builds the Metal 3
pipeline again with the pass's formats at its first draw there (a second MESH_RPS_NEW). Argument tables at the
object and mesh stages become setObjectBuffer / setMeshBuffer (C_RE_MESH_BUFFER) and setMeshTexture /
setMeshSamplerState (C_RE_TEXTURE / C_RE_SAMPLER of stage 3); per draw the replay binds the changed tables in stage
order vertex, fragment, tile, object, mesh, each table's buffers, then textures, then samplers. Each mesh case mirrors a
Metal 3 case of modern_geometry.py and passes wherever that one does.

modern_mtl4_compiler replaces suite3d's modern_geometry.py case of that name, which stopped at a requires marker.

Binary functions (MTL4Compiler newBinaryFunctionWithDescriptor) are their Metal 3 function: a pipeline's
binaryLinkedFunctions become its MTLLinkedFunctions.binaryFunctions, which go in CPS_LINK / RPS_LINK (requests 70 / 71)
after its functions. Visible function tables are libsimshim's (host/simshim/compat/simshim_link.m): an argument table's
setResource of a table's gpuResourceID binds it on the Metal 3 encoder at each draw or dispatch that re-sends the
argument table, and metalhostd makes mtlvk's table at its first bind (VFT_NEW / VFT_NEW_RENDER), sets its entries
whole when they changed since the last bind (VFT_SET from 0, functions by id) and binds it (C_CS_VFT / C_RE_VFT). The
table in the queue's residency set declares nothing.
"""
from struct import pack, unpack_from

from cases.common import *  # noqa: F401,F403
from cases.modern_geometry import (FS_PRIM, MS_ATTRS, FS_ATTRS, MS_GRID, MS_MULTI_TRI, MS_PAYLOAD_RECT, MS_TEXTURE,
                                   KS_EXTERN, OS_AMPLIFY, VIS_SCALE, clip_rect, fname, mtl4_script)
from cases.modern_compute import FS_VFT, KS_VFT, VF_COLOR, VF_INT, VF_INT_PY, check_u32, i32s
from formats import DEPTH
import case as C
import ref
import wire

FMT = "BGRA8Unorm"
RW = 3  # what simshim_residency.c declares for a buffer
RD = 1  # for a texture without ShaderWrite usage


def u32s(values):
    return b"".join(pack("<I", v) for v in values)


def sentinel(n_words):
    return u32s([0xA5A5A5A5] * n_words)


def residency_tail(buffers, textures):
    """The compute encoder simshim_residency.c appends for the queue's residency set."""
    return [wire.cs_begin()] + [wire.cs_use(b, RW) for b in buffers] + \
        [wire.cs_use(t, RD, is_texture=True) for t in textures] + [wire.cs_end()]


KS_GATHER = """
kernel void @FN@(device float4 *out [[buffer(0)]], constant float4 *pal [[buffer(1)]], constant uint *perm [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) { out[i] = pal[perm[i]]; }
"""


def mtl4_compute_render():
    """MTL4 calls (one MTL4CommandBuffer, one commit):
    residencySet.addAllocation(pos, pal, perm, out, t); commit; queue.addResidencySet
    compute encoder: setComputePipelineState(cp); computeTable.setAddress(out, 0), (pal, 1), (perm, 2);
      setArgumentTable(computeTable); dispatchThreads((4,1,1), (4,1,1)); endEncoding
    render encoder (MTL4RenderPassDescriptor: t, Clear, Store): barrierAfterQueueStages(Dispatch, Vertex|Fragment);
      setRenderPipelineState(rp); vertexTable.setAddress(pos, 0); setArgumentTable(vertexTable, Vertex);
      setArgumentTable(fragmentTable, Fragment); 4 x { fragmentTable.setAddress(out + 16k, 0); draw 6 }; endEncoding
    """
    c = Case("modern_mtl4_compute_render", "modern",
             "one MTL4CommandBuffer: a compute dispatch gathers 4 colours (bindings by MTL4ArgumentTable "
             "setAddress), a queue barrier dispatch -> vertex/fragment, then a render pass draws 4 rectangles whose "
             "fragment colour address is re-set in the argument table between draws; every resource is resident "
             "through a residency set")
    perm = [5, 2, 9, 0]
    rects = [(4, 4, 28, 28), (36, 4, 60, 28), (4, 36, 28, 60), (36, 36, 60, 60)]
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    ks = c.function(KS_GATHER, "kernel")
    rp = c.pipeline(vs, fs, [FMT])
    cp = c.compute_pipeline(ks)
    pos = c.buffer(C.clip_positions([p for r in rects for p in ref.rect_tris(*r)], c.w, c.h))
    pal = c.buffer(C.float4s(PALETTE))
    perm_b = c.buffer(u32s(perm))
    out = c.buffer(sentinel(16))
    draws = []
    for k in range(4):
        draws += [wire.buffer(FRAGMENT, 0, out, 16 * k), wire.draw(TRIANGLE, 6 * k, 6)]
    c.commit(wire.cs_begin(concurrent=True), wire.cs_pipeline(cp), wire.cs_buffer(0, out), wire.cs_buffer(1, pal),
             wire.cs_buffer(2, perm_b), wire.dispatch_threads((4, 1, 1), (4, 1, 1)), wire.cs_end(),
             target_pass(t, c.w, c.h), wire.pipeline(rp), wire.buffer(VERTEX, 0, pos), draws, wire.end(),
             residency_tail([pos, pal, perm_b, out], [t]))
    colors = [PALETTE[p] for p in perm]
    c.check_buffer("gathered", out, 0, C.float4s(colors), wire.spec(wire.FLOAT, 4, 4, 4))
    img = Image(c.w, c.h, CLEAR)
    for r, col in zip(rects, colors):
        ref.fill_rect(img, *r, col)
    c.check("color", t, FMT, img)
    return c


KS_WRITE_A = """
kernel void @FN@(device uint *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = i * 3u + 1u; }
"""
KS_READ_A = """
kernel void @FN@(const device uint *a [[buffer(0)]], device uint *b [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    b[i] = a[63u - i] * 2u;
}
"""
FS_READ_INVERT = """
fragment float4 @FN@(float4 pos [[position]], texture2d<float> src [[texture(0)]]) {
    float4 c = src.read(uint2(pos.xy));
    return float4(1.0 - c.rgb, 1.0);
}
"""


def mtl4_barriers():
    """MTL4 calls (one MTL4CommandBuffer, one commit; residency set of pos, cols, a, b, ta, tb on the queue):
    compute encoder: setComputePipelineState(cpa); table.setAddress(a, 0); setArgumentTable(table);
      dispatchThreads((64,1,1), (16,1,1)); barrierAfterEncoderStages(Dispatch, Dispatch);
      setComputePipelineState(cpb); table.setAddress(b, 1); dispatchThreads((64,1,1), (16,1,1)); endEncoding
    render encoder 1 (ta, Clear, Store): setRenderPipelineState(rp_draw); vertexTable.setAddress(pos, 0);
      fragmentTable.setAddress(cols, 0); draw 0..6; fragmentTable.setAddress(cols + 256, 0); draw 6..12; endEncoding
    render encoder 2 (tb, DontCare, Store): barrierAfterQueueStages(Fragment, Fragment);
      setRenderPipelineState(rp_inv); fragmentTable.setTexture(ta.gpuResourceID, 0); draw 12..18; endEncoding
    """
    c = Case("modern_mtl4_barriers", "modern",
             "MTL4 has no implicit hazard tracking: an intra-encoder barrier (dispatch -> dispatch) orders a "
             "producer and a consumer kernel, and a queue barrier (fragment -> fragment) orders a render pass that "
             "writes texture A before a second pass that reads A and writes 1 - A to texture B")
    rects = [((8, 8, 40, 40), PALETTE[6]), ((24, 24, 56, 56), PALETTE[7])]
    ta = c.texture(FMT)
    tb = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    fs_inv = c.function(FS_READ_INVERT, "fragment")
    ka = c.function(KS_WRITE_A, "kernel")
    kb = c.function(KS_READ_A, "kernel")
    rp_draw = c.pipeline(vs, fs, [FMT])
    rp_inv = c.pipeline(vs, fs_inv, [FMT])
    cpa, cpb = c.compute_pipeline(ka), c.compute_pipeline(kb)
    pos = c.buffer(C.clip_positions([p for r, _ in rects for p in ref.rect_tris(*r)]
                                    + ref.rect_tris(0, 0, c.w, c.h), c.w, c.h))
    cols = c.buffer(C.colors_block([col for _, col in rects]))
    a = c.buffer(sentinel(64))
    b = c.buffer(sentinel(64))
    c.commit(wire.cs_begin(concurrent=True), wire.cs_pipeline(cpa), wire.cs_buffer(0, a), wire.dispatch_threads((64, 1, 1), (16, 1, 1)),
             wire.cs_barrier(3), wire.cs_pipeline(cpb), wire.cs_buffer(0, a), wire.cs_buffer(1, b),
             wire.dispatch_threads((64, 1, 1), (16, 1, 1)), wire.cs_end(),
             target_pass(ta, c.w, c.h), wire.pipeline(rp_draw), wire.buffer(VERTEX, 0, pos),
             wire.buffer(FRAGMENT, 0, cols, 0), wire.draw(TRIANGLE, 0, 6),
             wire.buffer(FRAGMENT, 0, cols, 256), wire.draw(TRIANGLE, 6, 6), wire.end(),
             target_pass(tb, c.w, c.h, load=wire.DONT_CARE), wire.pipeline(rp_inv), wire.buffer(VERTEX, 0, pos),
             wire.buffer(FRAGMENT, 0, cols, 256), wire.texture(FRAGMENT, 0, ta), wire.draw(TRIANGLE, 12, 6), wire.end(),
             residency_tail([pos, cols, a, b], [ta, tb]))
    want = [(3 * (63 - i) + 1) * 2 for i in range(64)]
    c.check_buffer("consumer", b, 0, u32s(want), wire.spec(wire.UNSIGNED, 4, 4, 64))
    img_a = Image(c.w, c.h, CLEAR)
    for r, col in rects:
        ref.fill_rect(img_a, *r, col)
    c.check("pass1", ta, FMT, img_a)
    c.check("pass2", tb, FMT, img_a.map(lambda p: (1.0 - p[0], 1.0 - p[1], 1.0 - p[2], 1.0)))
    return c


FS_WRITE_FLAG = """
fragment float4 @FN@(constant float4 &c [[buffer(0)]], device uint *flag [[buffer(1)]]) {
    flag[0] = 1u;
    return c;
}
"""
VS_FLAG_POS = """
struct V { float4 pos [[position]]; };
vertex V @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]], const device uint *flag [[buffer(1)]]) {
    V o; o.pos = p[vid + (flag[0] == 1u ? 0u : 6u)]; return o;
}
"""


def mtl4_render_barrier():
    """MTL4 calls (one MTL4CommandBuffer, one commit; residency set of pos, cols, flag on the queue):
    render encoder (t, Clear, Store): setRenderPipelineState(rp_write); vertexTable.setAddress(pos, 0);
      fragmentTable.setAddress(cols, 0), (flag, 1); draw 0..6 (its fragments store flag = 1);
      barrierAfterEncoderStages(Fragment, Vertex, Device);
      setRenderPipelineState(rp_read); vertexTable.setAddress(pos + 96, 0), (flag, 1);
      fragmentTable.setAddress(cols + 256, 0); draw 0..6 (its vertex stage places the rectangle by flag); endEncoding
    The barrier between the draws of one pass becomes memoryBarrierWithScope:afterStages:beforeStages: on the Metal 3
    render encoder (C_RE_BARRIER). On a tiler the second draw's vertex stage otherwise runs before the first draw's
    fragments, reads flag = 0 and draws its rectangle in the wrong place.
    """
    c = Case("modern_mtl4_render_barrier", "modern",
             "an MTL4 barrier between two draws of one render pass (fragment -> vertex): the first draw's fragments "
             "store a flag, the second draw's vertex stage reads it and places its rectangle by it")
    a, b_yes, b_no = (8, 8, 24, 24), (32, 32, 56, 56), (32, 4, 56, 28)
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    vs_flag = c.function(VS_FLAG_POS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    fs_write = c.function(FS_WRITE_FLAG, "fragment")
    rp_write = c.pipeline(vs, fs_write, [FMT])
    rp_read = c.pipeline(vs_flag, fs, [FMT])
    pos = c.buffer(C.clip_positions(ref.rect_tris(*a) + ref.rect_tris(*b_yes) + ref.rect_tris(*b_no), c.w, c.h))
    cols = c.buffer(C.colors_block([PALETTE[2], PALETTE[5]]))
    flag = c.buffer(u32s([0, 0, 0, 0]))
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(rp_write), wire.buffer(VERTEX, 0, pos),
             wire.buffer(FRAGMENT, 0, cols, 0), wire.buffer(FRAGMENT, 1, flag), wire.draw(TRIANGLE, 0, 6),
             wire.re_barrier(wire.RS_FRAGMENT, wire.RS_VERTEX),
             wire.pipeline(rp_read), wire.buffer(VERTEX, 0, pos, 96), wire.buffer(VERTEX, 1, flag),
             wire.buffer(FRAGMENT, 0, cols, 256), wire.buffer(FRAGMENT, 1, flag), wire.draw(TRIANGLE, 0, 6), wire.end(),
             residency_tail([pos, cols, flag], [t]))
    c.check_buffer("flag", flag, 0, u32s([1, 0, 0, 0]), wire.spec(wire.UNSIGNED, 4, 4, 4))
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, *a, PALETTE[2])
    ref.fill_rect(img, *b_yes, PALETTE[5])
    c.check("color", t, FMT, img)
    return c


KS_RECORDS = """
kernel void @FN@(constant float2 *src [[buffer(0)]], device float *rec [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    rec[6u * i] = src[i].x; rec[6u * i + 1u] = src[i].y;
    for (uint k = 2u; k < 6u; k++) rec[6u * i + k] = 99.0;
}
"""
VS_STRIDED = """
struct In { float2 pos [[attribute(0)]]; float2 shift [[attribute(1)]]; };
struct V { float4 pos [[position]]; };
vertex V @FN@(In in [[stage_in]]) { V o; o.pos = float4(in.pos + in.shift, 0.0, 1.0); return o; }
"""
FS_CONST_BGR = """
fragment float4 @FN@(constant float4 &c [[buffer(0)]]) { return float4(c.bgr, 1.0); }
"""


def _clip2(points, w=64, h=64):
    return b"".join(pack("<2f", 2.0 * x / w - 1.0, 1.0 - 2.0 * y / h) for x, y in points)


def mtl4_attribute_stride():
    """MTL4 calls (one MTL4CommandBuffer, one commit; residency set of src, recs, packed, shift, cols, t on the queue):
    compute encoder: setComputePipelineState(cp); computeTable.setAddress(src, 0);
      computeTable.setAddress(recs, attributeStride: 24, 1); setArgumentTable(computeTable);
      dispatchThreads((12,1,1), (12,1,1)) (12 records of 24 bytes: a float2 position, then junk); endEncoding
    render encoder (t, Clear, Store): barrierAfterQueueStages(Dispatch, Vertex);
      setRenderPipelineState(rp_a) (layout 0 MTLBufferLayoutStrideDynamic, layout 1 static stride 8 per instance);
      vertexTable.setAddress(recs, attributeStride: 24, 0); vertexTable.setAddress(shift, 1);
      fragmentTable.setAddress(cols, 0); setArgumentTable(vertexTable, Vertex); setArgumentTable(fragmentTable,
      Fragment); draw 0..6;
      vertexTable.setAddress(packed + 8, attributeStride: 12, 0); fragmentTable.setAddress(cols + 256, 0); draw 0..6;
      setRenderPipelineState(rp_b); draw 6..12;
      vertexTable.setAddress(recs, attributeStride: 24, 0); fragmentTable.setAddress(cols + 512, 0); draw 6..12;
      endEncoding
    """
    c = Case("modern_mtl4_attribute_stride", "modern",
             "MTL4ArgumentTable setAddress:attributeStride: on a layout of MTLBufferLayoutStrideDynamic: a compute "
             "table's strided address (no stage-in in MTL4: a plain pointer) receives 24-byte records, then the vertex "
             "table switches the dynamic layout between those records at stride 24 and a packed buffer at +8 stride "
             "12 beside a static layout, and a pipeline change re-sends the unchanged vertex table")
    t = c.texture(FMT)
    shift_px = 2
    rects = [(4, 4, 24, 24), (36, 4, 56, 24), (4, 36, 24, 56), (36, 36, 56, 56)]
    tris = [ref.rect_tris(*r) for r in rects]
    vs = c.function(VS_STRIDED, "vertex")
    vd = C.VertexDescriptor([(0, wire.STRIDE_DYNAMIC, wire.STEP_VERTEX, 1), (1, 8, wire.STEP_INSTANCE, 1)],
                            [(0, "Float2", 0, 0), (1, "Float2", 0, 1)])
    rp_a = c.pipeline(vs, c.function(C.FS_CONST, "fragment"), [FMT], vd=vd)
    rp_b = c.pipeline(vs, c.function(FS_CONST_BGR, "fragment"), [FMT], vd=vd)
    cp = c.compute_pipeline(c.function(KS_RECORDS, "kernel"))
    src = c.buffer(_clip2(tris[0] + tris[3]))
    recs = c.buffer(sentinel(6 * 12))
    packed = c.buffer(b"\xee" * 8 + b"".join(p.ljust(12, b"\xee") for p in
                                            (_clip2([q]) for q in tris[1] + tris[2])))
    shift = c.buffer(pack("<2f", 2.0 * shift_px / c.w, -2.0 * shift_px / c.h) + pack("<2f", 0.5, 0.5))
    cols = c.buffer(C.colors_block([PALETTE[6], PALETTE[7], PALETTE[8]]))

    def vtable(buf, offset, stride):
        return [wire.vertex_buffer_stride(0, buf, offset, stride), wire.buffer(VERTEX, 1, shift)]

    c.commit(wire.cs_begin(), wire.cs_pipeline(cp), wire.cs_buffer(0, src), wire.cs_buffer_stride(1, recs, 0, 24),
             wire.dispatch_threads((12, 1, 1), (12, 1, 1)), wire.cs_end(),
             target_pass(t, c.w, c.h), wire.pipeline(rp_a), vtable(recs, 0, 24), wire.buffer(FRAGMENT, 0, cols, 0),
             wire.draw(TRIANGLE, 0, 6),
             vtable(packed, 8, 12), wire.buffer(FRAGMENT, 0, cols, 256), wire.draw(TRIANGLE, 0, 6),
             wire.pipeline(rp_b), vtable(packed, 8, 12), wire.draw(TRIANGLE, 6, 6),
             vtable(recs, 0, 24), wire.buffer(FRAGMENT, 0, cols, 512), wire.draw(TRIANGLE, 6, 6), wire.end(),
             residency_tail([src, recs, packed, shift, cols], [t]))
    want = b"".join(pack("<6f", x, y, 99.0, 99.0, 99.0, 99.0)
                    for x, y in (unpack_from("<2f", _clip2([p])) for p in tris[0] + tris[3]))
    c.check_buffer("records", recs, 0, want, wire.spec(wire.FLOAT, 4, 4, 6 * 12))
    img = Image(c.w, c.h, CLEAR)
    bgr = lambda p: (p[2], p[1], p[0], 1.0)  # noqa: E731
    for r, col in zip(rects, [PALETTE[6], PALETTE[7], bgr(PALETTE[7]), bgr(PALETTE[8])]):
        ref.fill_rect(img, r[0] + shift_px, r[1] + shift_px, r[2] + shift_px, r[3] + shift_px, col)
    c.check("color", t, FMT, img)
    return c


def mtl4_compiler():
    """MTL4 calls (one MTL4CommandBuffer, one commit; residency set of pos, col, out, t on the queue):
    compiler = device.newCompilerWithDescriptor(MTL4CompilerDescriptor)
    cp = compiler.newComputePipelineStateWithDescriptor(MTL4ComputePipelineDescriptor{computeFunctionDescriptor =
      MTL4LibraryFunctionDescriptor(ks, library), staticLinkingDescriptor.privateFunctionDescriptors =
      [MTL4LibraryFunctionDescriptor(op, library)]}, compilerTaskOptions nil): CPS_LINK with op private
    rp = compiler.newRenderPipelineStateWithDescriptor(MTL4RenderPipelineDescriptor{vertexFunctionDescriptor vs,
      fragmentFunctionDescriptor fs, colorAttachments[0].pixelFormat}, compilerTaskOptions nil)
    compute encoder: setComputePipelineState(cp); table.setAddress(out, 0); setArgumentTable(table);
      dispatchThreads((32,1,1), (32,1,1)); endEncoding
    render encoder (t, Clear, Store): setRenderPipelineState(rp); vertexTable.setAddress(pos, 0);
      fragmentTable.setAddress(col, 0); drawPrimitives(Triangle, 0, 6); endEncoding
    """
    c = Case("modern_mtl4_compiler", "modern",
             "MTL4Compiler with MTL4LibraryFunctionDescriptors: a compute pipeline whose kernel calls an extern "
             "[[visible]] function resolved by staticLinkingDescriptor.privateFunctionDescriptors, and a render "
             "pipeline from vertex/fragment function descriptors; both encoded in an MTL4 command buffer")
    t = c.texture(FMT)
    op = c.function(VIS_SCALE.replace("scale_op", "@FN@"), "visible", wire_ok=True)
    name_op = fname(c, op)          # the kernel declares the visible function by its renamed entry-point name
    ks = c.function(KS_EXTERN.replace("scale_op", name_op), "kernel")
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    cp = c.compute_pipeline_link(ks, private=[op])
    rp = c.pipeline(vs, fs, [FMT])
    mtl4_script(c, {"ks": ks, "op": op, "vs": vs, "fs": fs},
                compute=[{"compute_function_descriptor": "ks",
                          "static_linking_descriptor": {"private_function_descriptors": ["op"]}}],
                render=[{"vertex_function_descriptor": "vs", "fragment_function_descriptor": "fs",
                         "color_attachments": [{"pixel_format": FMT}]}])
    rect = (12, 20, 52, 44)
    pos = c.buffer(C.clip_positions(ref.rect_tris(*rect), c.w, c.h))
    col = c.buffer(C.float4s([PALETTE[8]]))
    out = c.buffer(sentinel(32))
    c.commit(wire.cs_begin(concurrent=True), wire.cs_pipeline(cp), wire.cs_buffer(0, out),
             wire.dispatch_threads((32, 1, 1), (32, 1, 1)), wire.cs_end(),
             target_pass(t, c.w, c.h), wire.pipeline(rp), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, col),
             wire.draw(TRIANGLE, 0, 6), wire.end(),
             residency_tail([pos, col, out], [t]))
    c.check_buffer("linked", out, 0, b"".join(pack("<i", i * 3 - 7) for i in range(32)),
                   wire.spec(wire.SIGNED, 4, 4, 32))
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, *rect, PALETTE[8])
    c.check("color", t, FMT, img)
    return c


# ---------------------------------------------------------------------------------------------------------------
# Mesh render pipelines from the MTL4Compiler

MESH = wire.MESH_STAGE
OBJECT = wire.OBJECT_STAGE
ONE = (1, 1, 1)


def mesh_tables(stage, buf, offsets):
    """An argument table at the object or mesh stage holding setAddress(buf + offset, index) for each index: the
    replay re-sends every slot of a changed table."""
    return [wire.mesh_buffer(stage, i, buf, off) for i, off in enumerate(offsets)]


def blob(c, parts):
    """One buffer holding each part at a 256-byte boundary (what MTL4 binds by address); returns (id, offsets)."""
    data, offsets = b"", []
    for part in parts:
        offsets.append(len(data))
        data += part.ljust((len(part) + 255) & ~255, b"\0")
    return c.buffer(data), offsets


FS_PRIM_TINT = """
struct P { float4 color; };
fragment float4 @FN@(P p [[stage_in]], constant float4 &tint [[buffer(0)]]) { return p.color * tint; }
"""


def mtl4_mesh_tables():
    """MTL4 calls (one commit; residency set of blob, tints and t on the queue):
    compiler: newRenderPipelineStateWithDescriptor(MTL4MeshRenderPipelineDescriptor: mesh ms, fragment fs, colour 0
      BGRA8Unorm, maxTotalThreadsPerMeshThreadgroup 8)
    render encoder (t, Clear, Store): setRenderPipelineState(mp); meshTable.setAddress(blob + top, 0),
      (blob + idx, 1), (blob + cols, 2); setArgumentTable(meshTable, Mesh); fragmentTable.setAddress(tints, 0);
      setArgumentTable(fragmentTable, Fragment); drawMeshThreadgroups((1,1,1), (1,1,1), (8,1,1));
      meshTable.setAddress(blob + bottom, 0); fragmentTable.setAddress(tints + 256, 0);
      drawMeshThreadgroups((1,1,1), (1,1,1), (8,1,1)); endEncoding
    """
    c = Case("modern_mtl4_mesh_tables", "modern",
             "MTL4 mesh pipeline (modern_mesh_multi_tri's mesh function): an object-less mesh table holds three "
             "addresses inside one buffer, a fragment table a tint; between two draws both tables change, so the "
             "replay re-sends the fragment slot then all three mesh slots: the top half takes the plain colours, "
             "the bottom half the colours tinted magenta")
    verts = [(8, 8), (32, 4), (56, 8), (8, 56), (32, 40), (56, 56)]
    top = [(x, y // 2) for x, y in verts]
    bottom = [(x, y // 2 + 32) for x, y in verts]
    idx = [0, 1, 4, 0, 4, 3, 1, 2, 4, 2, 5, 4]
    cols = PALETTE[:4]
    tints = [(1.0, 1.0, 1.0, 1.0), (1.0, 0.0, 1.0, 1.0)]
    t = c.texture(FMT)
    ms = c.function(MS_MULTI_TRI, "mesh")
    fs = c.function(FS_PRIM_TINT, "fragment")
    b, (o_top, o_idx, o_col, o_bot) = blob(c, [C.clip_positions(top, c.w, c.h), bytes(idx), float4s(cols),
                                              C.clip_positions(bottom, c.w, c.h)])
    tb = c.buffer(C.colors_block(tints))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=8)
    mp = c.mesh_pipeline(ms, fs, [FMT], max_mesh=8)
    grid = wire.draw_mesh_threadgroups(ONE, ONE, (8, 1, 1))
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(mp),
             wire.buffer(FRAGMENT, 0, tb, 0), mesh_tables(MESH, b, [o_top, o_idx, o_col]), grid,
             wire.buffer(FRAGMENT, 0, tb, 256), mesh_tables(MESH, b, [o_bot, o_idx, o_col]), grid, wire.end(),
             residency_tail([b, tb], [t]))
    img = Image(c.w, c.h, CLEAR)
    for pos, tint in ((top, tints[0]), (bottom, tints[1])):
        for k in range(4):
            col = tuple(a * w for a, w in zip(cols[k], tint))
            ref.fill_tri(img, [pos[i] for i in idx[3 * k:3 * k + 3]], col)
    c.check("color", t, FMT, img)
    return c


def mtl4_mesh_grid():
    """MTL4 calls (residency set of col and t): compiler: MTL4MeshRenderPipelineDescriptor (mesh ms, fragment fs,
    colour 0 BGRA8Unorm, maxTotalThreadsPerMeshThreadgroup 4); render encoder (t, Clear, Store):
    setRenderPipelineState(mp); meshTable.setAddress(col, 0); setArgumentTable(meshTable, Mesh);
    drawMeshThreadgroups((4,2,1), (1,1,1), (4,1,1)); endEncoding"""
    c = Case("modern_mtl4_mesh_grid", "modern",
             "MTL4 mesh pipeline, modern_mesh_multi_threadgroup through an argument table: a 4 x 2 grid of mesh "
             "threadgroups places rectangles from [[threadgroup_position_in_grid]] and [[threadgroups_per_grid]] "
             "with colour [y * 4 + x] read through the mesh table's address")
    t = c.texture(FMT)
    ms = c.function(MS_GRID, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    col = c.buffer(float4s(PALETTE[:8]))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=4)
    mp = c.mesh_pipeline(ms, fs, [FMT], max_mesh=4)
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(mp), wire.mesh_buffer(MESH, 0, col),
             wire.draw_mesh_threadgroups((4, 2, 1), ONE, (4, 1, 1)), wire.end(), residency_tail([col], [t]))
    img = Image(c.w, c.h, CLEAR)
    for gy in range(2):
        for gx in range(4):
            ref.fill_rect(img, gx * 16 + 2, gy * 32 + 2, gx * 16 + 14, gy * 32 + 30, PALETTE[gy * 4 + gx])
    c.check("color", t, FMT, img)
    return c


def mtl4_mesh_fragment_attrs():
    """MTL4 calls (residency set of blob and t): compiler: MTL4MeshRenderPipelineDescriptor (mesh ms, fragment fs,
    colour 0 BGRA8Unorm, maxTotalThreadsPerMeshThreadgroup 8); render encoder (t, Clear, Store):
    setRenderPipelineState(mp); meshTable.setAddress(blob + pos, 0) ... (blob + idx, 4); setArgumentTable(meshTable,
    Mesh); drawMeshThreadgroups((1,1,1), (1,1,1), (8,1,1)); endEncoding"""
    c = Case("modern_mtl4_mesh_fragment_attrs", "modern",
             "MTL4 mesh pipeline, modern_mesh_fragment_attrs through one buffer and five table addresses: red = "
             "[[flat]] per-vertex value of the provoking vertex, green = smooth per-vertex value, blue/alpha = "
             "per-primitive colour")
    verts = [(4, 4), (60, 4), (4, 30), (60, 34), (60, 60), (8, 60)]
    idx = [2, 0, 1, 3, 4, 5]
    tint = [0.2, 0.4, 0.6, 1.0, 0.2, 0.4]
    shade = [0.8, 0.8, 0.8, 0.2, 0.2, 0.2]
    pcol = [(0.0, 0.0, 0.4, 1.0), (0.0, 0.0, 1.0, 1.0)]
    t = c.texture(FMT)
    ms = c.function(MS_ATTRS, "mesh")
    fs = c.function(FS_ATTRS, "fragment")
    b, offs = blob(c, [C.clip_positions(verts, c.w, c.h), float4s([(v, 0.0, 0.0, 0.0) for v in tint]),
                       float4s([(0.0, v, 0.0, 0.0) for v in shade]), float4s(pcol), bytes(idx)])
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=8)
    mp = c.mesh_pipeline(ms, fs, [FMT], max_mesh=8)
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(mp), mesh_tables(MESH, b, offs),
             wire.draw_mesh_threadgroups(ONE, ONE, (8, 1, 1)), wire.end(), residency_tail([b], [t]))
    img = Image(c.w, c.h, CLEAR)
    for k in range(2):
        tri = idx[3 * k:3 * k + 3]
        ref.fill_tri(img, [verts[i] for i in tri], (tint[tri[0]], shade[tri[0]], pcol[k][2], pcol[k][3]))
    c.check("color", t, FMT, img)
    return c


def mtl4_mesh_depth():
    """MTL4 calls (residency set of near, far, t and dt): compiler: MTL4MeshRenderPipelineDescriptor (mesh ms,
    fragment fs, colour 0 BGRA8Unorm, maxTotalThreadsPerMeshThreadgroup 8; no depth format: MTL4 has none);
    render encoder (t Clear; dt Depth32Float Clear 1.0, Store): setRenderPipelineState(mp) (the replay builds mp
    again with depth Depth32Float: a second MESH_RPS_NEW); setDepthStencilState(Less, write);
    meshTable.setAddress(near, 0), (idx, 1), (colsA, 2); setArgumentTable(meshTable, Mesh); draw;
    meshTable.setAddress(far, 0), (idx, 1), (colsB, 2); draw; endEncoding"""
    c = Case("modern_mtl4_mesh_depth", "modern",
             "an MTL4 mesh pipeline drawn in a pass with a Depth32Float attachment: the replay rebuilds it with the "
             "pass's depth format; a near mesh (z 0.25) then an overlapping far one (z 0.75) under Less + write: "
             "the far triangles show only where the near ones are not")
    verts = [(8, 8), (32, 4), (56, 8), (8, 56), (32, 40), (56, 56)]
    shifted = [(x - 4, y + 4) for x, y in verts]
    idx = [0, 1, 4, 0, 4, 3, 1, 2, 4, 2, 5, 4]
    near_cols, far_cols = PALETTE[:4], PALETTE[4:8]
    t = c.texture(FMT)
    dt = c.texture("Depth32Float")
    ms = c.function(MS_MULTI_TRI, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    b, (o_near, o_far, o_idx, o_na, o_fa) = blob(c, [
        C.clip_positions([(x, y, 0.25) for x, y in verts], c.w, c.h),
        C.clip_positions([(x, y, 0.75) for x, y in shifted], c.w, c.h),
        bytes(idx), float4s(near_cols), float4s(far_cols)])
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            depth_attachment_pixel_format="Depth32Float", max_total_threads_per_mesh_threadgroup=8)
    c.mesh_pipeline(ms, fs, [FMT], max_mesh=8)                          # the MTL4Compiler's build
    less = c.depth_stencil("Less", True)
    mp = c.mesh_pipeline(ms, fs, [FMT], depth=DEPTH["Depth32Float"], max_mesh=8)   # the replay's, at its commit
    grid = wire.draw_mesh_threadgroups(ONE, ONE, (8, 1, 1))
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], c.w, c.h, depth=Attachment(dt, clear=(1.0, 0, 0, 0))),
             wire.pipeline(mp), wire.dss(less), mesh_tables(MESH, b, [o_near, o_idx, o_na]), grid,
             mesh_tables(MESH, b, [o_far, o_idx, o_fa]), grid, wire.end(), residency_tail([b], [t, dt]))
    img = Image(c.w, c.h, CLEAR)
    for k in range(4):
        ref.fill_tri(img, [shifted[i] for i in idx[3 * k:3 * k + 3]], far_cols[k])
    for k in range(4):
        ref.fill_tri(img, [verts[i] for i in idx[3 * k:3 * k + 3]], near_cols[k])
    c.check("color", t, FMT, img)
    return c


def mtl4_object_payload():
    """MTL4 calls (residency set of blob and t): compiler: MTL4MeshRenderPipelineDescriptor (object os, mesh ms,
    fragment fs, colour 0 BGRA8Unorm, maxTotalThreadsPerObjectThreadgroup 4, maxTotalThreadsPerMeshThreadgroup 4,
    payloadMemoryLength 80, maxTotalThreadgroupsPerMeshGrid 4); render encoder (t, Clear, Store):
    setRenderPipelineState(mp); objectTable.setAddress(blob + cfg, 0), (blob + colors, 1);
    setArgumentTable(objectTable, Object); meshTable.setAddress(blob + rects, 0); setArgumentTable(meshTable, Mesh);
    drawMeshThreadgroups((3,1,1), (4,1,1), (4,1,1)); endEncoding"""
    c = Case("modern_mtl4_object_payload", "modern",
             "MTL4 object + mesh pipeline, modern_object_payload_amplify through an object table and a mesh table "
             "(addresses in one buffer): 3 object threadgroups fill an 80-byte payload and launch 3, 0 and 2 mesh "
             "threadgroups, each drawing a rectangle in its payload colour")
    rects = [(4, 4, 20, 20), (24, 4, 40, 20), (44, 4, 60, 20), (4, 24, 60, 40), (4, 44, 28, 60), (36, 44, 60, 60)]
    cfg = [(3, 0, 0, 0), (0, 4, 3, 0), (2, 8, 4, 0)]
    t = c.texture(FMT)
    os_ = c.function(OS_AMPLIFY, "object")
    ms = c.function(MS_PAYLOAD_RECT, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    b, (o_cfg, o_col, o_rect) = blob(c, [b"".join(u32(*x) for x in cfg), float4s(PALETTE),
                                         b"".join(clip_rect(*r) for r in rects)])
    c.apple("mesh_render", object_function=os_, mesh_function=ms, fragment_function=fs,
            color_attachments=[{"pixel_format": FMT}], max_total_threads_per_object_threadgroup=4,
            max_total_threads_per_mesh_threadgroup=4, payload_memory_length=80,
            max_total_threadgroups_per_mesh_grid=4)
    mp = c.mesh_pipeline(ms, fs, [FMT], os_=os_, max_object=4, max_mesh=4, max_grid=4, payload=80)
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(mp), mesh_tables(OBJECT, b, [o_cfg, o_col]),
             mesh_tables(MESH, b, [o_rect]), wire.draw_mesh_threadgroups((3, 1, 1), (4, 1, 1), (4, 1, 1)),
             wire.end(), residency_tail([b], [t]))
    img = Image(c.w, c.h, CLEAR)
    for count, first_color, first_rect, _ in cfg:
        for g in range(count):
            ref.fill_rect(img, *rects[first_rect + g], PALETTE[first_color + g])
    c.check("color", t, FMT, img)
    return c


def mtl4_mesh_indirect():
    """MTL4 calls (residency set of col, args and t): compiler: MTL4MeshRenderPipelineDescriptor (mesh ms, fragment
    fs, maxTotalThreadsPerMeshThreadgroup 4); render encoder (t, Clear, Store): setRenderPipelineState(mp);
    meshTable.setAddress(col, 0); setArgumentTable(meshTable, Mesh);
    drawMeshThreadgroupsWithIndirectBuffer(args.gpuAddress + 16, (1,1,1), (4,1,1));
    drawMeshThreadgroupsWithIndirectBuffer(args.gpuAddress, (1,1,1), (4,1,1)); endEncoding"""
    c = Case("modern_mtl4_mesh_indirect", "modern",
             "MTL4 drawMeshThreadgroupsWithIndirectBuffer by GPU address (the replay finds the buffer and offset): "
             "the 4 x 2 grid of modern_mesh_indirect at address + 16, then the empty grid (0,1,1) at the buffer's "
             "own address, which draws nothing")
    t = c.texture(FMT)
    ms = c.function(MS_GRID, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    col = c.buffer(float4s(PALETTE[:8]))
    args = c.buffer(u32(0, 1, 1, 0xA5A5A5A5) + u32(4, 2, 1, 0xA5A5A5A5))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=4)
    mp = c.mesh_pipeline(ms, fs, [FMT], max_mesh=4)
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(mp), wire.mesh_buffer(MESH, 0, col),
             wire.draw_mesh_indirect(args, 16, ONE, (4, 1, 1)), wire.draw_mesh_indirect(args, 0, ONE, (4, 1, 1)),
             wire.end(), residency_tail([col, args], [t]))
    img = Image(c.w, c.h, CLEAR)
    for gy in range(2):
        for gx in range(4):
            ref.fill_rect(img, gx * 16 + 2, gy * 32 + 2, gx * 16 + 14, gy * 32 + 30, PALETTE[gy * 4 + gx])
    c.check("color", t, FMT, img)
    return c


def mtl4_mesh_texture():
    """MTL4 calls (residency set of blob, a, b and t): compiler: MTL4MeshRenderPipelineDescriptor (mesh ms, fragment
    fs, maxTotalThreadsPerMeshThreadgroup 8); render encoder (t, Clear, Store): setRenderPipelineState(mp);
    meshTable.setAddress(blob + pos, 0), (blob + idx, 1); meshTable.setTexture(a.gpuResourceID, 0),
    (b.gpuResourceID, 3); meshTable.setSamplerState(s.gpuResourceID, 0); setArgumentTable(meshTable, Mesh);
    drawMeshThreadgroups((1,1,1), (1,1,1), (8,1,1)); endEncoding"""
    c = Case("modern_mtl4_mesh_texture", "modern",
             "MTL4 mesh table with textures and a sampler by resource ID (modern_mesh_texture): the replay binds "
             "setMeshTexture 0 and 3 and setMeshSamplerState 0; triangle t takes red/green from texture 0 sampled "
             "at texel t and blue/alpha from texture 3 read at texel t")
    verts = [(8, 8), (32, 4), (56, 8), (8, 56), (32, 40), (56, 56)]
    idx = [0, 1, 4, 0, 4, 3, 1, 2, 4, 2, 5, 4]
    first, second = PALETTE[:4], [PALETTE[4], PALETTE[5], (0.0, 0.0, 1.0, 0.0), PALETTE[7]]
    t = c.texture(FMT)
    ms = c.function(MS_TEXTURE, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    b, offs = blob(c, [C.clip_positions(verts, c.w, c.h), bytes(idx)])
    textures = []
    for texels in (first, second):
        tex = c.texture("RGBA8Unorm", 4, 1, usage=wire.READ, storage=wire.SHARED)
        c.upload(tex, b"".join(bytes(int(round(v * 255)) for v in col) for col in texels), 4, 1)
        textures.append(tex)
    smp = c.sampler()
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=8)
    mp = c.mesh_pipeline(ms, fs, [FMT], max_mesh=8)
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(mp), mesh_tables(MESH, b, offs),
             wire.texture(MESH, 0, textures[0]), wire.texture(MESH, 3, textures[1]), wire.sampler(MESH, 0, smp),
             wire.draw_mesh_threadgroups(ONE, ONE, (8, 1, 1)), wire.end(), residency_tail([b], textures + [t]))
    img = Image(c.w, c.h, CLEAR)
    for k in range(4):
        ref.fill_tri(img, [verts[i] for i in idx[3 * k:3 * k + 3]],
                     (first[k][0], first[k][1], second[k][2], second[k][3]))
    c.check("color", t, FMT, img)
    return c


# Which Metal 3 case each MTL4 mesh case mirrors (it passes on exactly the chips that one passes on)
MESH_MIRRORS = {
    "modern_mtl4_mesh_tables": "modern_mesh_multi_tri",
    "modern_mtl4_mesh_grid": "modern_mesh_multi_threadgroup",
    "modern_mtl4_mesh_fragment_attrs": "modern_mesh_fragment_attrs",
    "modern_mtl4_mesh_depth": "modern_mesh_multi_tri",
    "modern_mtl4_object_payload": "modern_object_payload_amplify",
    "modern_mtl4_mesh_indirect": "modern_mesh_indirect",
    "modern_mtl4_mesh_texture": "modern_mesh_texture",
}


KS_LCG = """
kernel void @FN@(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint x = i;
    for (uint k = 0u; k < 1024u; k++) x = x * 1664525u + 1013904223u;
    out[i] = x;
}
"""
LCG_THREADS = 8192


def lcg(n_threads, steps=1024, a=1664525, c=1013904223):
    """KS_LCG's out[i]: `steps` steps of the LCG from i, as one affine map mod 2^32."""
    mul, add = 1, 0
    for _ in range(steps):
        mul, add = (mul * a) & 0xFFFFFFFF, (add * a + c) & 0xFFFFFFFF
    return [(mul * i + add) & 0xFFFFFFFF for i in range(n_threads)]


def mtl4_timestamps():
    """MTL4 calls (two MTL4CommandBuffers, two commits; residency set of out, out2, out3, pos, cols, dst1, dst2 and t on
    the queue); heap = newCounterHeapWithDescriptor(Timestamp, count 8), whose store (a Shared buffer of the client's:
    vkmtl_ts_header, then 8 entries) still holds an earlier use's bytes (0xA5):
    cb1: writeTimestampIntoHeap(heap, 0)
      compute encoder: setComputePipelineState(cp); table.setAddress(out, 0); setArgumentTable(table);
        dispatchThreads((8192,1,1), (64,1,1)); writeTimestampWithGranularity(Precise, heap, 1);
        table.setAddress(out2, 0); dispatchThreads((8192,1,1), (64,1,1)); endEncoding
      render encoder (t, Clear, Store): writeTimestampWithGranularity(Relaxed, Fragment, heap, 2) (no draw yet);
        setRenderPipelineState(rp); vertexTable.setAddress(pos, 0); fragmentTable.setAddress(cols, 0); draw 0..6;
        writeTimestampWithGranularity(Precise, Fragment, heap, 3); endEncoding
      writeTimestampIntoHeap(heap, 4); resolveCounterHeap(heap, 0..5, MTL4BufferRange(dst1, 40))
    heap.invalidateCounterRange(5..8) (the CPU zeroes entries 5-7)
    cb2: compute encoder: setComputePipelineState(cp); table.setAddress(out3, 0); dispatchThreads; endEncoding
      writeTimestampIntoHeap(heap, 5); resolveCounterHeap(heap, 0..8, MTL4BufferRange(dst2, 64))
    The replay writes each timestamp as an 8-byte fillBuffer of value 0 over the entry, which metalhostd sends as
    C_TIMESTAMP (in a blit encoder of its own: the concurrent compute encoder ends there and the next one sets its
    state again); a render
    encoder's timestamp before any draw goes before the pass begins and one after a draw after the pass ends; a resolve
    is a blit copy of the entries.
    """
    c = Case("modern_mtl4_timestamps", "modern",
             "MTL4 counter heap timestamps around dispatches, a render pass and command buffer edges: each written, in "
             "submission order across two command buffers, spanning no more than their GPU time; the resolves copy the "
             "entries exactly, invalidated entries resolve as 0, and the header and the work's results are untouched")
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    ks = c.function(KS_LCG, "kernel")
    rp = c.pipeline(vs, fs, [FMT])
    cp = c.compute_pipeline(ks)
    rect = (12, 20, 52, 44)
    pos = c.buffer(C.clip_positions(ref.rect_tris(*rect), c.w, c.h))
    cols = c.buffer(C.colors_block([PALETTE[3]]))
    out, out2, out3 = (c.buffer(sentinel(LCG_THREADS)) for _ in range(3))
    header = wire.ts_header(8)
    heap = c.buffer(header + bytes([0xA5]) * 64)
    dst1 = c.buffer(sentinel(10))
    dst2 = c.buffer(sentinel(16))
    c.ts_info()
    grid, group = (LCG_THREADS, 1, 1), (64, 1, 1)
    e = wire.ts_entry
    c.commit(wire.timestamp(heap, e(0)),
             wire.cs_begin(concurrent=True), wire.cs_pipeline(cp), wire.cs_buffer(0, out), wire.dispatch_threads(grid, group), wire.cs_end(),
             wire.timestamp(heap, e(1)),
             wire.cs_begin(concurrent=True), wire.cs_pipeline(cp), wire.cs_buffer(0, out2), wire.dispatch_threads(grid, group), wire.cs_end(),
             wire.timestamp(heap, e(2)),
             target_pass(t, c.w, c.h), wire.pipeline(rp), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, cols, 0),
             wire.draw(TRIANGLE, 0, 6), wire.end(),
             wire.timestamp(heap, e(3)), wire.timestamp(heap, e(4)), wire.copy_buffer(heap, e(0), dst1, 0, 40),
             residency_tail([out, out2, out3, pos, cols, dst1, dst2], [t]))
    c.check_times("cb1", heap, e(0), 5)
    c.check_same("resolve1", heap, e(0), dst1, 0, 40)
    c.write(heap, e(5), bytes(24))  # invalidateCounterRange(5..8)
    c.commit(wire.cs_begin(concurrent=True), wire.cs_pipeline(cp), wire.cs_buffer(0, out3), wire.dispatch_threads(grid, group), wire.cs_end(),
             wire.timestamp(heap, e(5)), wire.copy_buffer(heap, e(0), dst2, 0, 64),
             residency_tail([out, out2, out3, pos, cols, dst1, dst2], [t]))
    c.check_times("both", heap, e(0), 6, cbs=2)
    c.check_same("resolve2", heap, e(0), dst2, 0, 48)
    c.check_buffer("invalidated", dst2, 48, bytes(16), wire.spec(wire.UNSIGNED, 4, 4, 4))
    c.check_buffer("header", heap, 0, header, wire.spec(wire.UNSIGNED, 4, 4, 32))
    want = u32s(lcg(LCG_THREADS))
    for name, b in (("out", out), ("out2", out2), ("out3", out3)):
        c.check_buffer(name, b, 0, want, wire.spec(wire.UNSIGNED, 4, 4, 256))
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, *rect, PALETTE[3])
    c.check("color", t, FMT, img)
    return c


def mtl4_binary_linked():
    """MTL4 calls (one MTL4CommandBuffer, one commit; residency set of out, sel and vft on the queue):
    bf1, bf2 = compiler.newBinaryFunctionWithDescriptor(MTL4BinaryFunctionDescriptor{functionDescriptor =
      MTL4LibraryFunctionDescriptor(vf1 / vf2, library)}, compilerTaskOptions nil, error)
    cp = compiler.newComputePipelineStateWithDescriptor(MTL4ComputePipelineDescriptor{computeFunctionDescriptor ks,
      staticLinkingDescriptor.functionDescriptors = [vf0]}, dynamicLinkingDescriptor:
      MTL4PipelineStageDynamicLinkingDescriptor{binaryLinkedFunctions = [bf1, bf2]}, compilerTaskOptions nil):
      CPS_LINK with functions [vf0] and binary [vf1, vf2]
    vft = cp.newVisibleFunctionTableWithDescriptor(functionCount 3)
    vft.setFunction(cp.functionHandleWithName(vf0), 0); (cp.functionHandleWithBinaryFunction(bf2), 1);
      (cp.functionHandleWithBinaryFunction(bf1), 2)
    compute encoder: setComputePipelineState(cp); table.setAddress(out, 0), (sel, 1); table.setResource(
      vft.gpuResourceID, 2); setArgumentTable(table); dispatchThreads((256,1,1), (64,1,1)); endEncoding
    """
    c = Case("modern_mtl4_binary_linked", "modern",
             "an MTL4Compiler compute pipeline with a statically linked [[visible]] function and two binaryLinkedFunctions "
             "(MTL4BinaryFunction): its visible function table holds a handle by name and two "
             "functionHandleWithBinaryFunction: handles; per-thread table index diverging inside every SIMD-group")
    n = 256
    sel = [(i * 5 + i // 7) % 3 for i in range(n)]
    vfs = [c.function(src, "visible", wire_ok=True) for src in VF_INT]
    ks = c.function(KS_VFT, "kernel")
    out = c.buffer(i32s([-1] * n))
    sb = c.buffer(u32s(sel))
    cp = c.compute_pipeline_link(ks, functions=[vfs[0]], binary=[vfs[1], vfs[2]])
    entries = [0, 2, 1]
    vft = c.function_table(cp, [vfs[k] for k in entries])
    c.commit(wire.cs_begin(concurrent=True), wire.cs_pipeline(cp), wire.cs_buffer(0, out), wire.cs_buffer(1, sb),
             wire.cs_vft(2, vft), wire.dispatch_threads((n, 1, 1), (64, 1, 1)), wire.cs_end(),
             residency_tail([out, sb], []))
    check_u32(c, "out", out, i32s([VF_INT_PY[entries[s]](i - 100) for i, s in enumerate(sel)]))
    return c


def mtl4_binary_table():
    """MTL4 calls (two MTL4CommandBuffers, a commit each; residency set of out_a, out_b, sel and vft on the queue):
    bf0, bf1, bf2 = compiler.newBinaryFunctionWithDescriptor(MTL4BinaryFunctionDescriptor{functionDescriptor =
      MTL4LibraryFunctionDescriptor(vf0 / vf1 / vf2, library)}, compilerTaskOptions nil, error)
    cp = compiler.newComputePipelineStateWithDescriptor(MTL4ComputePipelineDescriptor{computeFunctionDescriptor ks},
      dynamicLinkingDescriptor{binaryLinkedFunctions = [bf0, bf1, bf2]}, compilerTaskOptions nil): CPS_LINK with
      binary [vf0, vf1, vf2]
    vft = cp.newVisibleFunctionTableWithDescriptor(functionCount 3); setFunction(
      cp.functionHandleWithBinaryFunction(bf2), 0), (bf0, 1), (bf1, 2)
    commit 1, compute encoder: setComputePipelineState(cp); table.setAddress(out_a, 0), (sel, 1);
      table.setResource(vft.gpuResourceID, 2); setArgumentTable(table); dispatchThreads((64,1,1), (32,1,1))
    vft.setFunction(functionHandleWithBinaryFunction(bf1), 0), (bf2, 1), (bf0, 2) after commit 1 completed
    commit 2: the same with out_b: metalhostd sets the table's entries again (VFT_SET) at this bind
    """
    c = Case("modern_mtl4_binary_table", "modern",
             "a visible function table of an MTL4Compiler compute pipeline filled only from "
             "functionHandleWithBinaryFunction: (three MTL4BinaryFunctions), dispatched, then re-filled in another "
             "order between two commits: each dispatch sees the entries of its commit")
    n = 64
    sel = [(i * 7 + i // 5) % 3 for i in range(n)]
    vfs = [c.function(src, "visible", wire_ok=True) for src in VF_INT]
    ks = c.function(KS_VFT, "kernel")
    out_a = c.buffer(i32s([-1] * n))
    out_b = c.buffer(i32s([-1] * n))
    sb = c.buffer(u32s(sel))
    cp = c.compute_pipeline_link(ks, binary=vfs)
    first, second = [2, 0, 1], [1, 2, 0]
    vft = c.function_table(cp, [vfs[k] for k in first])
    for out, entries in ((out_a, first), (out_b, second)):
        if entries is second:
            c.function_table_set(vft, [vfs[k] for k in second])
        c.commit(wire.cs_begin(concurrent=True), wire.cs_pipeline(cp), wire.cs_buffer(0, out), wire.cs_buffer(1, sb),
                 wire.cs_vft(2, vft), wire.dispatch_threads((n, 1, 1), (32, 1, 1)), wire.cs_end(),
                 residency_tail([out_a, out_b, sb], []))
    check_u32(c, "first", out_a, i32s([VF_INT_PY[first[s]](i - 100) for i, s in enumerate(sel)]))
    check_u32(c, "second", out_b, i32s([VF_INT_PY[second[s]](i - 100) for i, s in enumerate(sel)]))
    return c


def mtl4_fragment_binary():
    """MTL4 calls (one MTL4CommandBuffer, one commit; residency set of pos, selb, vft and t on the queue):
    bf0, bf1, bf2 = compiler.newBinaryFunctionWithDescriptor(MTL4BinaryFunctionDescriptor{functionDescriptor =
      MTL4LibraryFunctionDescriptor(vf0 / vf1 / vf2, library)}, compilerTaskOptions nil, error)
    rp = compiler.newRenderPipelineStateWithDescriptor(MTL4RenderPipelineDescriptor{vertexFunctionDescriptor vs,
      fragmentFunctionDescriptor fs, colorAttachments[0].pixelFormat}, dynamicLinkingDescriptor:
      MTL4RenderPipelineDynamicLinkingDescriptor{fragmentLinkingDescriptor.binaryLinkedFunctions = [bf0, bf1, bf2]},
      compilerTaskOptions nil): RPS_LINK (fragment, binary [vf0, vf1, vf2]) then RPS_NEW
    vft = rp.newVisibleFunctionTableWithDescriptor(functionCount 3, stage: Fragment); setFunction(
      rp.functionHandleWithBinaryFunction(bf2, stage: Fragment), 0), (bf0, 1), (bf1, 2)
    render encoder (t, Clear, Store): setRenderPipelineState(rp); vertexTable.setAddress(pos, 0);
      fragmentTable.setResource(vft.gpuResourceID, 1); 3 x { fragmentTable.setAddress(selb + 256k, 0); draw 6 };
      endEncoding (each changed fragment table re-sends its slots: the selector, then the table)
    """
    c = Case("modern_mtl4_fragment_binary", "modern",
             "a fragment visible_function_table of an MTL4Compiler render pipeline whose fragment binaryLinkedFunctions "
             "are three MTL4BinaryFunctions, filled from functionHandleWithBinaryFunction:stage: in another order; "
             "three rectangles select entries 0..2")
    t = c.texture(FMT)
    vfs = [c.function(src, "visible", wire_ok=True) for src in VF_COLOR]
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(FS_VFT, "fragment")
    rects = [(4, 4, 28, 28), (36, 4, 60, 28), (4, 36, 60, 60)]
    vb = c.buffer(C.clip_positions([p for r in rects for p in ref.rect_tris(*r)], c.w, c.h))
    selb = c.buffer(b"".join(u32s([k]).ljust(256, b"\0") for k in range(3)))
    rp = c.pipeline(vs, fs, [FMT], fragment_link={"binary": vfs})
    entries = [2, 0, 1]
    vft = c.function_table(rp, [vfs[k] for k in entries], stage=FRAGMENT)
    draws = []
    for k in range(3):
        draws += [wire.buffer(FRAGMENT, 0, selb, 256 * k), wire.re_vft(1, vft), wire.draw(TRIANGLE, 6 * k, 6)]
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(rp), wire.buffer(VERTEX, 0, vb), draws, wire.end(),
             residency_tail([vb, selb], [t]))
    colors = [(0.2, 0.4, 0.6, 1.0),
              lambda x, y: (1.0, 0.0, 0.0, 1.0) if x & 8 else (0.0, 1.0, 0.0, 1.0),
              lambda x, y: ((x & 3) * 0.2, 0.4, 0.8, 1.0)]
    img = Image(c.w, c.h, CLEAR)
    for k, r in enumerate(rects):
        ref.fill_rect(img, *r, colors[entries[k]])
    c.check("color", t, FMT, img)
    return c


MODERN_CASES = [mtl4_compute_render, mtl4_barriers, mtl4_render_barrier, mtl4_mesh_tables, mtl4_mesh_grid,
                mtl4_mesh_fragment_attrs, mtl4_mesh_depth, mtl4_object_payload, mtl4_mesh_indirect, mtl4_mesh_texture,
                mtl4_attribute_stride, mtl4_timestamps, mtl4_compiler, mtl4_binary_linked, mtl4_binary_table,
                mtl4_fragment_binary]

"""Indirect command buffers (MTLIndirectCommandBuffer): CPU-encoded render and compute commands, inheritance,
ranges, resets (per command, resetWithRange:, blit reset), blit copies and GPU-encoded buffers.

The ICB lane's cases (linux/mtlvk/src/conn/icb.rs replays CPU-encoded commands through the ordinary encoder
handlers, so each draw and dispatch takes the native AGX path). modern_icb_compute_cpu, modern_icb_compute_gpu and
modern_icb_render_gpu are the cases from modern_compute.py with the same names and expected values.
All three run on real wire records instead of their `requires` markers; modern.py loads this module last, so
they replace modern_compute.py's copies. The GPU-encoded ones use ICB_GPU / PSO_RID for the resource IDs their
argument buffers hold; mtlvk reads the commands Apple's kernel writes back before the execution
(linux/mtlvk/src/conn/icbgpu.rs, tests/metal/native/icb_layout.md)."""
from struct import pack

from cases.common import *  # noqa: F401,F403
import case as C
import wire
from wire import u64

FMT = "BGRA8Unorm"
QUAD_IDX = [0, 1, 2, 0, 2, 3]


def u32s(v):
    return pack(f"<{len(v)}I", *v)


def check_u32(c, label, buf, data, offset=0):
    """Bit-exact 32-bit compare (ints, packed values)."""
    c.check_buffer(label, buf, offset, data, wire.spec(wire.UNSIGNED, 4, 4, 4))


def fn_name(c, fn):
    return c.functions[fn][0]


def icb_new(c, types, count, **desc):
    """ICB_NEW: newIndirectCommandBufferWithDescriptor:maxCommandCount:options:; returns its id."""
    iid = c.new_id()
    c.records.append((wire.ICB_NEW, u64(iid) + wire.icb_desc(types, count, **desc)))
    return iid


def icb_encode(c, icb, commands):
    """ICB_ENCODE: [(index, encoder command record)] as the shim batches MTLIndirect*Command calls."""
    c.records.append((wire.ICB_ENCODE, wire.icb_encode([wire.icb_entry(icb, i, rec) for i, rec in commands])))


def icb_reset(c, icb, location, length):
    """ICB_RESET: resetWithRange:."""
    c.records.append((wire.ICB_RESET, u64(icb, location, length)))


def quad_corners(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


FS_SWIZZLE = """
fragment float4 @FN@(constant float4 &c [[buffer(0)]]) { return c.gbra; }
"""

# Instanced geometry: positions by [[vertex_id]], a per-instance offset and colour by [[instance_id]] (which counts
# from baseInstance, as [[vertex_id]] counts from baseVertex in an indexed draw).
VS_INST = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *p [[buffer(0)]],
              const device float2 *off [[buffer(1)]], const device float4 *col [[buffer(2)]]) {
    V o; o.pos = p[vid] + float4(off[iid], 0.0, 0.0); o.color = col[iid]; return o; }
"""
FS_FLAT = """
struct V { float4 pos [[position]]; float4 color [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.color; }
"""


def flagged(c, vs, fs, colors=(FMT,)):
    """A render pipeline used from an ICB: declared for the Apple precheck with supportIndirectCommandBuffers too."""
    entry = dict(vertex_function=vs, color_attachments=[{"pixel_format": f} for f in colors],
                 support_indirect_command_buffers=True)
    if fs:
        entry["fragment_function"] = fs
    c.apple("render", **entry)
    return c.pipeline(vs, fs, list(colors))


# render ------------------------------------------------------------------------------------------------------------

def icb_render_cpu():
    c = Case("modern_icb_render_cpu", "modern",
             "render ICB encoded on the CPU that inherits nothing: per command pipeline state (two pipelines), "
             "vertex and fragment buffers with offsets, drawPrimitives (vertexStart) and drawIndexedPrimitives "
             "(index buffer offset, baseVertex); a reset command and a never encoded one draw nothing")
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    pa = flagged(c, vs, c.function(C.FS_CONST, "fragment"))
    pb = flagged(c, vs, c.function(FS_SWIZZLE, "fragment"))
    rects = [(4, 4, 28, 28), (36, 4, 60, 28), (4, 36, 28, 60), (36, 36, 60, 60)]
    cols = [PALETTE[0], PALETTE[6], PALETTE[7], PALETTE[9]]
    verts = []
    for r in rects[:3]:
        verts += ref.rect_tris(*r)
    verts += quad_corners(*rects[3])            # vertices 18..21 for the indexed draw (baseVertex 18)
    verts += ref.rect_tris(0, 0, 64, 64)        # 22..27: the full target, drawn only by the reset command
    vb = c.buffer(C.clip_positions(verts, c.w, c.h))
    cb = c.buffer(C.colors_block(cols + [PALETTE[10]]))
    ib = c.buffer(pack("<8H", 99, 99, *QUAD_IDX))   # two junk indices before the real ones (offset 4)
    icb = icb_new(c, wire.ICB_DRAW | wire.ICB_DRAW_INDEXED, 6, max_vertex=1, max_fragment=1)
    V, F = VERTEX, FRAGMENT
    icb_encode(c, icb, [
        (0, wire.pipeline(pa)), (0, wire.buffer(V, 0, vb)), (0, wire.buffer(F, 0, cb, 0)),
        (0, wire.draw(TRIANGLE, 0, 6)),
        (1, wire.pipeline(pa)), (1, wire.buffer(V, 0, vb)), (1, wire.buffer(F, 0, cb, 256 * 4)),
        (1, wire.draw(TRIANGLE, 22, 6)), (1, wire.icb_reset_cmd()),
        (2, wire.pipeline(pb)), (2, wire.buffer(V, 0, vb)), (2, wire.buffer(F, 0, cb, 256)),
        (2, wire.draw(TRIANGLE, 6, 6)),
        # vertex buffer offset instead of vertexStart: vertices 12..17
        (3, wire.pipeline(pa)), (3, wire.buffer(V, 0, vb, 16 * 12)), (3, wire.buffer(F, 0, cb, 512)),
        (3, wire.draw(TRIANGLE, 0, 6)),
        (4, wire.pipeline(pa)), (4, wire.buffer(V, 0, vb)), (4, wire.buffer(F, 0, cb, 768)),
        (4, wire.draw_indexed(TRIANGLE, 6, wire.U16, ib, 4, base_vertex=18)),
    ])
    c.commit(target_pass(t, 64, 64), wire.use(vb), wire.use(cb), wire.use(ib), wire.execute_icb(icb, 0, 6), wire.end())
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, *rects[0], cols[0])
    ref.fill_rect(img, *rects[1], tuple(cols[1][i] for i in (1, 2, 0, 3)))   # .gbra
    ref.fill_rect(img, *rects[2], cols[2])
    ref.fill_rect(img, *rects[3], cols[3])
    c.check("color", t, FMT, img)
    return c


def icb_render_inherit():
    c = Case("modern_icb_render_inherit", "modern",
             "render ICB that inherits the pipeline state and buffers: the encoder binds them (and a scissor the "
             "commands obey), the commands only draw (plain and indexed); afterwards the encoder draws on with "
             "the same state")
    t = c.texture(FMT)
    pid = flagged(c, c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"))
    a, b, d = (4, 4, 28, 28), (36, 4, 60, 28), (20, 36, 60, 60)
    verts = ref.rect_tris(*a) + quad_corners(*b) + ref.rect_tris(*d)
    vb = c.buffer(C.clip_positions(verts, c.w, c.h))
    cb = c.buffer(C.colors_block([PALETTE[3], PALETTE[8]]))
    ib = c.buffer(pack("<6H", *[6 + i for i in QUAD_IDX]))
    icb = icb_new(c, wire.ICB_DRAW | wire.ICB_DRAW_INDEXED, 2,
                  inherit=wire.INHERIT_RENDER_STATE | wire.INHERIT_PIPELINE | wire.INHERIT_BUFFERS)
    icb_encode(c, icb, [(0, wire.draw(TRIANGLE, 0, 6)), (1, wire.draw_indexed(TRIANGLE, 6, wire.U16, ib))])
    c.commit(target_pass(t, 64, 64), wire.scissor(0, 0, 48, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
             wire.buffer(FRAGMENT, 0, cb), wire.use(ib), wire.execute_icb(icb, 0, 2),
             wire.buffer_offset(FRAGMENT, 0, 256), wire.draw(TRIANGLE, 10, 6), wire.end())
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, 4, 4, 28, 28, PALETTE[3])
    ref.fill_rect(img, 36, 4, 48, 28, PALETTE[3])
    ref.fill_rect(img, 20, 36, 48, 60, PALETTE[8])
    c.check("color", t, FMT, img)
    return c


def icb_render_instanced():
    c = Case("modern_icb_render_instanced", "modern",
             "render ICB commands with instanceCount and baseInstance (drawPrimitives) and with an index buffer "
             "offset, baseVertex, instanceCount and baseInstance (drawIndexedPrimitives); [[instance_id]] counts "
             "from baseInstance and [[vertex_id]] from baseVertex")
    t = c.texture(FMT)
    pid = flagged(c, c.function(VS_INST, "vertex"), c.function(FS_FLAT, "fragment"))
    tri_rect, idx_rect = (2, 2, 14, 14), (2, 34, 14, 46)
    verts = ref.rect_tris(*tri_rect) + quad_corners(*idx_rect)       # 0..5, then corners 6..9 (baseVertex 6)
    offsets = [(40, 40), (0, 0), (24, 0), (0, 16), (24, 16), (40, 0)]  # window pixels, by instance id
    cols = [PALETTE[10], PALETTE[1], PALETTE[2], PALETTE[4], PALETTE[5], PALETTE[11]]
    pb = c.buffer(C.clip_positions(verts, c.w, c.h))
    ob = c.buffer(b"".join(wire.f32(2.0 * dx / c.w, -2.0 * dy / c.h) for dx, dy in offsets))
    colb = c.buffer(C.float4s(cols))
    ib = c.buffer(pack("<8H", 0, 0, *QUAD_IDX))
    icb = icb_new(c, wire.ICB_DRAW | wire.ICB_DRAW_INDEXED, 2, max_vertex=3)
    binds = [wire.pipeline(pid), wire.buffer(VERTEX, 0, pb), wire.buffer(VERTEX, 1, ob), wire.buffer(VERTEX, 2, colb)]
    icb_encode(c, icb, [(0, r) for r in binds] + [(0, wire.draw(TRIANGLE, 0, 6, instances=2, base_instance=1))]
               + [(1, r) for r in binds]
               + [(1, wire.draw_indexed(TRIANGLE, 6, wire.U16, ib, 4, instances=2, base_vertex=6, base_instance=3))])
    c.commit(target_pass(t, 64, 64), wire.use(pb), wire.use(ob), wire.use(colb), wire.use(ib),
             wire.execute_icb(icb, 0, 2), wire.end())
    img = Image(c.w, c.h, CLEAR)
    for inst in (1, 2):
        dx, dy = offsets[inst]
        ref.fill_rect(img, tri_rect[0] + dx, tri_rect[1] + dy, tri_rect[2] + dx, tri_rect[3] + dy, cols[inst])
    for inst in (3, 4):
        dx, dy = offsets[inst]
        ref.fill_rect(img, idx_rect[0] + dx, idx_rect[1] + dy, idx_rect[2] + dx, idx_rect[3] + dy, cols[inst])
    c.check("color", t, FMT, img)
    return c


def icb_render_range():
    c = Case("modern_icb_render_range", "modern",
             "executeCommandsInBuffer with a sub-range (commands outside it never draw), then resetWithRange: and "
             "a re-encoded command between two command buffers: the second execution draws the new contents")
    t = c.texture(FMT)
    pid = flagged(c, c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"))
    rects = [(2, 2, 30, 30), (34, 2, 62, 30), (2, 34, 30, 62), (34, 34, 62, 62)]
    verts = []
    for r in rects:
        verts += ref.rect_tris(*r)
    vb = c.buffer(C.clip_positions(verts, c.w, c.h))
    cols = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3], PALETTE[7]]
    cb = c.buffer(C.colors_block(cols))
    icb = icb_new(c, wire.ICB_DRAW, 4, inherit=wire.INHERIT_RENDER_STATE | wire.INHERIT_PIPELINE, max_vertex=1,
                  max_fragment=1)

    def command(i, colour):
        return [(i, wire.buffer(VERTEX, 0, vb)), (i, wire.buffer(FRAGMENT, 0, cb, 256 * colour)),
                (i, wire.draw(TRIANGLE, 6 * i, 6))]
    icb_encode(c, icb, command(0, 0) + command(1, 1) + command(2, 2) + command(3, 3))
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.use(vb), wire.use(cb), wire.execute_icb(icb, 1, 2),
             wire.end())
    first = Image(c.w, c.h, CLEAR)
    ref.fill_rect(first, *rects[1], cols[1])
    ref.fill_rect(first, *rects[2], cols[2])
    c.check("first", t, FMT, first)
    icb_reset(c, icb, 1, 2)
    icb_encode(c, icb, command(2, 4))
    c.commit(target_pass(t, 64, 64, load=wire.LOAD), wire.pipeline(pid), wire.use(vb), wire.use(cb),
             wire.execute_icb(icb, 0, 4), wire.end())
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, *rects[0], cols[0])
    ref.fill_rect(img, *rects[1], cols[1])      # left from the first pass (command 1 is reset)
    ref.fill_rect(img, *rects[2], cols[4])
    ref.fill_rect(img, *rects[3], cols[3])
    c.check("second", t, FMT, img)
    return c


def icb_blit_copy_reset():
    c = Case("modern_icb_blit_copy_reset", "modern",
             "blit copyIndirectCommandBuffer (3 commands into another ICB at index 1) and resetCommandsInBuffer "
             "(one of the copies), then a render pass executes the destination: its own command 0, the copies, "
             "nothing for the reset one")
    t = c.texture(FMT)
    pid = flagged(c, c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"))
    rects = [(2, 2, 30, 30), (34, 2, 62, 30), (2, 34, 30, 62), (34, 34, 62, 62)]
    verts = []
    for r in rects:
        verts += ref.rect_tris(*r)
    vb = c.buffer(C.clip_positions(verts, c.w, c.h))
    cols = [PALETTE[4], PALETTE[5], PALETTE[8], PALETTE[9]]
    cb = c.buffer(C.colors_block(cols))
    kw = dict(inherit=wire.INHERIT_RENDER_STATE | wire.INHERIT_PIPELINE, max_vertex=1, max_fragment=1)
    src = icb_new(c, wire.ICB_DRAW, 3, **kw)
    dst = icb_new(c, wire.ICB_DRAW, 4, **kw)

    def command(i, rect):
        return [(i, wire.buffer(VERTEX, 0, vb)), (i, wire.buffer(FRAGMENT, 0, cb, 256 * rect)),
                (i, wire.draw(TRIANGLE, 6 * rect, 6))]
    icb_encode(c, src, command(0, 1) + command(1, 2) + command(2, 3))
    icb_encode(c, dst, command(0, 0) + command(3, 2))   # dst 3 is overwritten by the copy
    c.commit(wire.icb_blit_copy(src, 0, 3, dst, 1), wire.icb_blit_reset(dst, 2, 1),
             target_pass(t, 64, 64), wire.pipeline(pid), wire.use(vb), wire.use(cb), wire.execute_icb(dst, 0, 4),
             wire.end())
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, *rects[0], cols[0])
    ref.fill_rect(img, *rects[1], cols[1])
    ref.fill_rect(img, *rects[3], cols[3])
    c.check("color", t, FMT, img)
    return c


# compute -----------------------------------------------------------------------------------------------------------

KS_ICB_CPU_WORKER = """
kernel void @FN@(device uint *o [[buffer(0)]], constant uint &base [[buffer(1)]], uint g [[thread_position_in_grid]]) {
    o[g] = base + g * 3;
}
"""


def icb_compute_cpu():
    c = Case("modern_icb_compute_cpu", "modern",
             "compute ICB filled on the CPU (MTLIndirectComputeCommand): 3 commands with their own output "
             "offset, constant buffer and non-uniform grid, executed with executeCommandsInBuffer")
    out = c.buffer(u32s([0xDEADBEEF] * 64))
    bases = c.buffer(b"".join(u32s([b]).ljust(256, b"\0") for b in (1000, 2000, 3000)))
    wk = c.function(KS_ICB_CPU_WORKER, "kernel")
    c.apple("compute", compute_function=wk, support_indirect_command_buffers=True)
    cmds = [(0, 7), (16, 5), (32, 13)]        # (out word offset, threads)
    wpid = c.compute_pipeline(wk)
    icb = icb_new(c, wire.ICB_DISPATCH_THREADS, 3, inherit=0, max_kernel=2)
    enc = []
    for k, (off, n) in enumerate(cmds):
        enc += [(k, wire.cs_pipeline(wpid)), (k, wire.cs_buffer(0, out, 4 * off)), (k, wire.cs_buffer(1, bases, 256 * k)),
                (k, wire.dispatch_threads((n, 1, 1), (8, 1, 1)))]
    icb_encode(c, icb, enc)
    c.commit(wire.cs_begin(), wire.cs_pipeline(wpid), wire.cs_use(out, 2), wire.cs_use(bases, 1),
             wire.cs_execute_icb(icb, 0, 3), wire.cs_end())
    exp = [0xDEADBEEF] * 64
    for k, (off, n) in enumerate(cmds):
        for g in range(n):
            exp[off + g] = 1000 * (k + 1) + 3 * g
    check_u32(c, "out", out, u32s(exp))
    return c


KS_FILL = """
kernel void @FN@(device uint *a [[buffer(0)]], uint g [[thread_position_in_grid]]) { a[g] = g * 7 + 1; }
"""
KS_REVERSE = """
kernel void @FN@(const device uint *a [[buffer(0)]], device uint *b [[buffer(1)]], threadgroup uint *tg [[threadgroup(0)]],
                 uint g [[thread_position_in_grid]], uint l [[thread_position_in_threadgroup]],
                 uint n [[threads_per_threadgroup]]) {
    tg[l] = a[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    b[g] = tg[n - 1 - l] * 2;
}
"""


def icb_compute_barrier():
    c = Case("modern_icb_compute_barrier", "modern",
             "compute ICB in a concurrent encoder: command 0 fills a buffer, command 1 (setBarrier) reads it "
             "through per-command threadgroup memory (setThreadgroupMemoryLength) and writes it reversed per "
             "threadgroup; command 2 is cleared of its barrier and reset")
    a = c.buffer(u32s([0] * 64))
    b = c.buffer(u32s([0xDEADBEEF] * 64))
    fill = c.function(KS_FILL, "kernel")
    rev = c.function(KS_REVERSE, "kernel")
    for k in (fill, rev):
        c.apple("compute", compute_function=k, support_indirect_command_buffers=True)
    pf, pr = c.compute_pipeline(fill), c.compute_pipeline(rev)
    icb = icb_new(c, wire.ICB_DISPATCH | wire.ICB_DISPATCH_THREADS, 3, inherit=0, max_kernel=2, max_tgmem=1)
    icb_encode(c, icb, [
        (0, wire.cs_pipeline(pf)), (0, wire.cs_buffer(0, a)), (0, wire.dispatch_threads((64, 1, 1), (16, 1, 1))),
        (1, wire.icb_set_barrier()), (1, wire.cs_pipeline(pr)), (1, wire.cs_buffer(0, a)), (1, wire.cs_buffer(1, b)),
        (1, wire.cs_tgmem(0, 64)), (1, wire.dispatch_threadgroups((4, 1, 1), (16, 1, 1))),
        (2, wire.icb_set_barrier()), (2, wire.icb_clear_barrier()), (2, wire.cs_pipeline(pf)),
        (2, wire.cs_buffer(0, b)), (2, wire.dispatch_threads((64, 1, 1), (16, 1, 1))), (2, wire.icb_reset_cmd()),
    ])
    c.commit(wire.cs_begin(concurrent=True), wire.cs_use(a, 3), wire.cs_use(b, 2), wire.cs_execute_icb(icb, 0, 3),
             wire.cs_end())
    av = [g * 7 + 1 for g in range(64)]
    exp = [av[16 * (g // 16) + 15 - g % 16] * 2 for g in range(64)]
    check_u32(c, "a", a, u32s(av))
    check_u32(c, "b", b, u32s(exp))
    return c


KS_TG_WRITE = """
kernel void @FN@(device uint *o [[buffer(0)]], constant uint &base [[buffer(1)]],
                 uint tg [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    o[tg * 16 + t] = base + tg * 100 + t;
}
"""


def icb_compute_inherit():
    c = Case("modern_icb_compute_inherit", "modern",
             "compute ICB that inherits the pipeline state and buffers (a setBytes constant too): its commands only "
             "dispatch (threadgroups of two sizes); afterwards the encoder moves its buffer offset and dispatches "
             "directly with the same state")
    out = c.buffer(u32s([0xDEADBEEF] * 128))
    k = c.function(KS_TG_WRITE, "kernel")
    c.apple("compute", compute_function=k, support_indirect_command_buffers=True)
    pid = c.compute_pipeline(k)
    icb = icb_new(c, wire.ICB_DISPATCH, 2, inherit=wire.INHERIT_PIPELINE | wire.INHERIT_BUFFERS)
    icb_encode(c, icb, [(0, wire.dispatch_threadgroups((2, 1, 1), (4, 1, 1))),
                        (1, wire.icb_set_barrier()), (1, wire.dispatch_threadgroups((3, 1, 1), (6, 1, 1)))])
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, out), wire.cs_bytes(1, u32s([5000])),
             wire.cs_execute_icb(icb, 0, 2), wire.cs_buffer_offset(0, 4 * 64),
             wire.dispatch_threadgroups((1, 1, 1), (3, 1, 1)), wire.cs_end())
    exp = [0xDEADBEEF] * 128
    for groups, size in ((2, 4), (3, 6)):
        for g in range(groups):
            for t in range(size):
                exp[16 * g + t] = 5000 + 100 * g + t
    for t in range(3):
        exp[64 + t] = 5000 + t
    check_u32(c, "out", out, u32s(exp))
    return c


# GPU-encoded (the cases of modern_compute.py, unchanged, used only while modern_compute.py is absent: mtlvk refuses
# kernels that encode a command_buffer) ----------------------------------------------------------------------------

KS_ICB_WORKER = """
kernel void @FN@(device uint *o [[buffer(0)]], uint t [[thread_position_in_threadgroup]],
                 uint n [[threads_per_threadgroup]]) {
    o[t] = n * 100 + t;
}
"""
KS_ICB_ENCODE_COMPUTE = """
struct Arg { command_buffer cmds [[id(0)]]; compute_pipeline_state pso [[id(1)]]; };
kernel void @FN@(device Arg &a [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    compute_command c(a.cmds, i);
    c.set_compute_pipeline_state(a.pso);
    c.set_kernel_buffer(out + 16 * i, 0);
    c.concurrent_dispatch_threadgroups(uint3(1, 1, 1), uint3(i + 1, 1, 1));
}
"""


def icb_compute_gpu():
    c = Case("modern_icb_compute_gpu", "modern",
             "compute ICB encoded on the GPU: a kernel encodes 4 concurrent dispatches (pipeline, buffer, "
             "threadgroup size i+1) into an ICB, then executeCommandsInBuffer runs them; untouched words keep "
             "their sentinel")
    out = c.buffer(u32s([0xDEADBEEF] * 64))
    arg = c.buffer(length=64)
    wk = c.function(KS_ICB_WORKER, "kernel")
    ek = c.function(KS_ICB_ENCODE_COMPUTE, "kernel")
    c.apple("compute", compute_function=wk, support_indirect_command_buffers=True)
    c.apple("compute", compute_function=ek)
    wpid = c.compute_pipeline(wk)
    epid = c.compute_pipeline(ek)
    # newIndirectCommandBufferWithDescriptor (ConcurrentDispatch, no inheritance, 1 kernel buffer, 4 commands)
    icb = icb_new(c, wire.ICB_DISPATCH, 4, inherit=0, max_kernel=1)
    # the argument encoder's setIndirectCommandBuffer / setComputePipelineState: their gpuResourceIDs
    c.records.append((wire.ICB_GPU, u64(icb)))
    c.records.append((wire.PSO_RID, u64(wpid) + pack("<II", 0, 0)))
    c.patch(arg, 0, icb)
    c.patch(arg, 8, wpid)
    # one command buffer: the encoding kernel, then an encoder that executes what it wrote
    c.commit(wire.cs_begin(), wire.cs_pipeline(epid), wire.cs_buffer(0, arg), wire.cs_buffer(1, out),
             wire.dispatch_threads((4, 1, 1), (4, 1, 1)), wire.cs_end(),
             wire.cs_begin(), wire.cs_use(out, 2), wire.cs_execute_icb(icb, 0, 4), wire.cs_end())
    exp = [0xDEADBEEF] * 64
    for i in range(4):
        for t in range(i + 1):
            exp[16 * i + t] = (i + 1) * 100 + t
    check_u32(c, "out", out, u32s(exp))
    return c


KS_ICB_TG_WORKER = """
kernel void @FN@(device uint *o [[buffer(0)]], threadgroup uint *tg [[threadgroup(0)]],
                 uint g [[thread_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    tg[t] = g * 7 + 3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[g] = tg[t] + 1;
}
"""
KS_ICB_ENCODE_THREADS = """
struct Arg { command_buffer cmds [[id(0)]]; compute_pipeline_state pso [[id(1)]]; };
kernel void @FN@(device Arg &a [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    compute_command c(a.cmds, i);
    c.set_compute_pipeline_state(a.pso);
    c.set_kernel_buffer(out + 16 * i, 0);
    c.set_threadgroup_memory_length(64, 0);
    if (i == 2) c.set_barrier();
    c.concurrent_dispatch_threads(uint3(5 + i, 1, 1), uint3(4, 1, 1));
}
"""


def icb_compute_gpu_threads():
    c = Case("modern_icb_compute_gpu_threads", "modern",
             "compute ICB encoded on the GPU with dispatchThreads: a kernel encodes 3 non-uniform dispatches "
             "(5..7 threads, threadgroups of 4) with threadgroup memory and a barrier on the last; untouched "
             "words keep their sentinel")
    out = c.buffer(u32s([0xDEADBEEF] * 64))
    arg = c.buffer(length=64)
    wk = c.function(KS_ICB_TG_WORKER, "kernel")
    ek = c.function(KS_ICB_ENCODE_THREADS, "kernel")
    c.apple("compute", compute_function=wk, support_indirect_command_buffers=True)
    c.apple("compute", compute_function=ek)
    wpid = c.compute_pipeline(wk)
    epid = c.compute_pipeline(ek)
    icb = icb_new(c, wire.ICB_DISPATCH_THREADS, 3, inherit=0, max_kernel=1, max_tgmem=1)
    c.records.append((wire.ICB_GPU, u64(icb)))
    c.records.append((wire.PSO_RID, u64(wpid) + pack("<II", 0, 0)))
    c.patch(arg, 0, icb)
    c.patch(arg, 8, wpid)
    c.commit(wire.cs_begin(), wire.cs_pipeline(epid), wire.cs_buffer(0, arg), wire.cs_buffer(1, out),
             wire.dispatch_threads((3, 1, 1), (3, 1, 1)), wire.cs_end(),
             wire.cs_begin(), wire.cs_use(out, 2), wire.cs_execute_icb(icb, 0, 3), wire.cs_end())
    exp = [0xDEADBEEF] * 64
    for i in range(3):
        for g in range(5 + i):
            exp[16 * i + g] = g * 7 + 4
    check_u32(c, "out", out, u32s(exp))
    return c


KS_ICB_ENCODE_RENDER = """
struct Arg { command_buffer cmds [[id(0)]]; };
kernel void @FN@(device Arg &a [[buffer(0)]], const device float4 *pos [[buffer(1)]],
                 const device float4 *col [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    render_command c(a.cmds, i);
    c.set_vertex_buffer(pos, 0);
    c.set_fragment_buffer(col + 16 * i, 0);
    c.draw_primitives(primitive_type::triangle, i * 6, 6, 1, 0);
}
"""


def icb_render_gpu():
    c = Case("modern_icb_render_gpu", "modern",
             "render ICB encoded on the GPU: a kernel encodes 3 draws (vertex + fragment buffer, 6-vertex "
             "rectangles) into a 4-command ICB (slot 3 reset = no-op), then executeCommandsInBuffer in a render "
             "pass that inherits the pipeline state")
    t = c.texture(FMT)
    rects = [(4, 4, 28, 28), (36, 4, 60, 28), (12, 20, 52, 60)]
    colors = [PALETTE[0], PALETTE[6], PALETTE[9]]
    vb = c.buffer(C.clip_positions([p for r in rects for p in ref.rect_tris(*r)], c.w, c.h))
    cb = c.buffer(C.colors_block(colors))
    arg = c.buffer(length=64)
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    ek = c.function(KS_ICB_ENCODE_RENDER, "kernel")
    c.apple("render", vertex_function=vs, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            support_indirect_command_buffers=True)
    pid = c.pipeline(vs, fs, [FMT])
    epid = c.compute_pipeline(ek)
    icb = icb_new(c, wire.ICB_DRAW, 4, inherit=wire.INHERIT_RENDER_STATE | wire.INHERIT_PIPELINE, max_vertex=1,
                  max_fragment=1)
    c.records.append((wire.ICB_GPU, u64(icb)))
    c.patch(arg, 0, icb)
    c.commit(wire.icb_blit_reset(icb, 0, 4),
             wire.cs_begin(), wire.cs_pipeline(epid), wire.cs_buffer(0, arg), wire.cs_buffer(1, vb),
             wire.cs_buffer(2, cb), wire.dispatch_threads((3, 1, 1), (3, 1, 1)), wire.cs_end())
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.use(vb, 1), wire.use(cb, 1),
             wire.execute_icb(icb, 0, 4), wire.end())
    img = Image(c.w, c.h, CLEAR)
    for r, col in zip(rects, colors):
        ref.fill_rect(img, *r, col)
    c.check("color", t, FMT, img)
    return c


MODERN_CASES = [icb_render_cpu, icb_render_inherit, icb_render_instanced, icb_render_range, icb_blit_copy_reset,
                icb_compute_cpu, icb_compute_barrier, icb_compute_inherit, icb_compute_gpu, icb_render_gpu,
                icb_compute_gpu_threads]

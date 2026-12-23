"""Indirect command buffers that the CPU and a kernel both encode (a command from one side, or parts of it from each), copies
between one the CPU encoded and one a kernel did, and a render command that waits for those before it."""
from cases.common import *  # noqa: F401,F403
from cases.modern_icb import (FMT, FS_SWIZZLE, KS_ICB_ENCODE_COMPUTE, KS_ICB_WORKER, QUAD_IDX, check_u32, flagged, icb_encode,
                              icb_new, icb_reset, quad_corners, u32s)
from cases.modern_compute import stage_element
from struct import pack
from wire import u64


def gpu_ids(c, arg, icb, pso=None):
    """The IDs an argument buffer {command_buffer, compute_pipeline_state} holds: `icb` is encoded on the GPU too."""
    c.records.append((wire.ICB_GPU, u64(icb)))
    c.patch(arg, 0, icb)
    if pso:
        c.records.append((wire.PSO_RID, u64(pso) + pack("<II", 0, 0)))
        c.patch(arg, 8, pso)


def fills(c, encoder):
    """The worker (n threads per group: o[t] = n * 100 + t) and the kernel `encoder`, as pipelines."""
    wk, ek = c.function(KS_ICB_WORKER, "kernel"), c.function(encoder, "kernel")
    c.apple("compute", compute_function=wk, support_indirect_command_buffers=True)
    c.apple("compute", compute_function=ek)
    return c.compute_pipeline(wk), c.compute_pipeline(ek)


def fill(i, pso, out, slot, n):
    """Command i on the CPU: one group of n threads of the worker into words 16 * slot on."""
    return [(i, wire.cs_pipeline(pso)), (i, wire.cs_buffer(0, out, 64 * slot)),
            (i, wire.dispatch_threadgroups((1, 1, 1), (n, 1, 1)))]


def filled(words, groups):
    """What the fills {slot: threads} leave in `words` words of the sentinel."""
    exp = [0xDEADBEEF] * words
    for slot, n in groups.items():
        for t in range(n):
            exp[16 * slot + t] = n * 100 + t
    return u32s(exp)


KS_ICB_ENCODE_PARTS = """
struct Arg { command_buffer cmds [[id(0)]]; compute_pipeline_state pso [[id(1)]]; };
kernel void @FN@(device Arg &a [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    compute_command c(a.cmds, i + 1);
    if (i != 1) {
        c.set_compute_pipeline_state(a.pso);
        c.set_kernel_buffer(out + 16 * (i + 1), 0);
    }
    if (i != 2) c.concurrent_dispatch_threadgroups(uint3(1, 1, 1), uint3(i + 2, 1, 1));
}
"""


def icb_mixed_compute():
    c = Case("icb_mixed_compute", "icb_mixed",
             "compute ICB encoded by the CPU and a kernel: command 0 by the CPU before the gpuResourceID is taken, 4 "
             "after it, 5 after it and reset; 1 by the kernel; 2 has its pipeline state and buffer from the CPU and "
             "its dispatch from the kernel, 3 the other way round")
    out, arg = c.buffer(u32s([0xDEADBEEF] * 96)), c.buffer(length=64)
    wpid, epid = fills(c, KS_ICB_ENCODE_PARTS)
    icb = icb_new(c, wire.ICB_DISPATCH, 6, inherit=0, max_kernel=1)
    icb_encode(c, icb, fill(0, wpid, out, 0, 5) + fill(2, wpid, out, 2, 9)[:2] + fill(3, wpid, out, 0, 4)[2:])
    gpu_ids(c, arg, icb, wpid)
    icb_encode(c, icb, fill(4, wpid, out, 4, 6) + fill(5, wpid, out, 5, 7) + [(5, wire.icb_reset_cmd())])
    c.commit(wire.cs_begin(), wire.cs_pipeline(epid), wire.cs_buffer(0, arg), wire.cs_buffer(1, out),
             wire.dispatch_threads((3, 1, 1), (3, 1, 1)), wire.cs_end(),
             wire.cs_begin(), wire.cs_use(out, 2), wire.cs_execute_icb(icb, 0, 6), wire.cs_end())
    check_u32(c, "out", out, filled(96, {0: 5, 1: 2, 2: 3, 3: 4, 4: 6}))
    return c


def icb_mixed_later():
    c = Case("icb_mixed_later", "icb_mixed",
             "compute ICB a kernel encoded whole, then changed on the CPU: command 1 gets another dispatch, 2 is "
             "reset, 3 another buffer offset; 0 is left. A second command buffer executes it")
    out, arg = c.buffer(u32s([0xDEADBEEF] * 96)), c.buffer(length=64)
    wpid, epid = fills(c, KS_ICB_ENCODE_COMPUTE)
    icb = icb_new(c, wire.ICB_DISPATCH, 4, inherit=0, max_kernel=1)
    gpu_ids(c, arg, icb, wpid)
    c.commit(wire.cs_begin(), wire.cs_pipeline(epid), wire.cs_buffer(0, arg), wire.cs_buffer(1, out),
             wire.dispatch_threads((4, 1, 1), (4, 1, 1)), wire.cs_end())
    icb_encode(c, icb, [fill(1, wpid, out, 1, 8)[2], fill(3, wpid, out, 5, 4)[1]])
    icb_reset(c, icb, 2, 1)
    c.commit(wire.cs_begin(), wire.cs_use(out, 2), wire.cs_execute_icb(icb, 0, 4), wire.cs_end())
    check_u32(c, "out", out, filled(96, {0: 1, 1: 8, 5: 4}))
    return c


def icb_mixed_copy():
    c = Case("icb_mixed_copy", "icb_mixed",
             "blit copyIndirectCommandBuffer between a compute ICB a kernel encoded and one the CPU encoded, both "
             "ways: each executes the commands it got from the other")
    out, arg = c.buffer(u32s([0xDEADBEEF] * 128)), c.buffer(length=64)
    wpid, epid = fills(c, KS_ICB_ENCODE_COMPUTE)
    a = icb_new(c, wire.ICB_DISPATCH, 4, inherit=0, max_kernel=1)
    b = icb_new(c, wire.ICB_DISPATCH, 3, inherit=0, max_kernel=1)
    gpu_ids(c, arg, a, wpid)
    icb_encode(c, b, fill(0, wpid, out, 4, 7) + fill(1, wpid, out, 5, 8) + fill(2, wpid, out, 6, 9))
    c.commit(wire.cs_begin(), wire.cs_pipeline(epid), wire.cs_buffer(0, arg), wire.cs_buffer(1, out),
             wire.dispatch_threads((4, 1, 1), (4, 1, 1)), wire.cs_end(),
             wire.icb_blit_copy(b, 0, 2, a, 1), wire.icb_blit_copy(a, 3, 1, b, 2),
             wire.cs_begin(), wire.cs_use(out, 2), wire.cs_execute_icb(a, 0, 3), wire.cs_execute_icb(b, 2, 1),
             wire.cs_end())
    check_u32(c, "out", out, filled(128, {0: 1, 4: 7, 5: 8, 3: 4}))
    return c


KS_ICB_ENCODE_DRAWS = """
struct Arg { command_buffer cmds [[id(0)]]; };
kernel void @FN@(device Arg &a [[buffer(0)]], const device float4 *pos [[buffer(1)]],
                 const device float4 *col [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    render_command c(a.cmds, i + 1);
    if (i == 0) c.set_vertex_buffer(pos, 0);
    c.set_fragment_buffer(col + 16 * (i + 1), 0);
    c.draw_primitives(primitive_type::triangle, i * 6 + 6, 6, 1, 0);
}
"""


def icb_mixed_render():
    c = Case("icb_mixed_render", "icb_mixed",
             "render ICB encoded by the CPU and a kernel: 0 is an indexed draw of the CPU's, 3 its plain draw, 1 and "
             "2 the kernel's draws with the CPU's pipeline states (and 2 its vertex buffer); 2 replaces an indexed "
             "draw the CPU had there")
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    pa = flagged(c, vs, c.function(C.FS_CONST, "fragment"))
    pb = flagged(c, vs, c.function(FS_SWIZZLE, "fragment"))
    ek = c.function(KS_ICB_ENCODE_DRAWS, "kernel")
    c.apple("compute", compute_function=ek)
    epid = c.compute_pipeline(ek)
    rects = [(2, 2, 30, 30), (34, 2, 62, 30), (2, 34, 30, 62), (34, 34, 62, 62)]
    cols = [PALETTE[0], PALETTE[6], PALETTE[7], PALETTE[9]]
    verts = quad_corners(*rects[0]) + [(0, 0)] * 2          # the indexed draw's corners in a place of six
    for r in rects[1:]:
        verts += ref.rect_tris(*r)
    vb, cb = c.buffer(C.clip_positions(verts, c.w, c.h)), c.buffer(C.colors_block(cols))
    ib, arg = c.buffer(pack("<6H", *QUAD_IDX)), c.buffer(length=64)
    icb = icb_new(c, wire.ICB_DRAW | wire.ICB_DRAW_INDEXED, 4, max_vertex=1, max_fragment=1)
    V, F = VERTEX, FRAGMENT
    icb_encode(c, icb, [
        (0, wire.pipeline(pa)), (0, wire.buffer(V, 0, vb)), (0, wire.buffer(F, 0, cb)),
        (0, wire.draw_indexed(TRIANGLE, 6, wire.U16, ib)),
        (1, wire.pipeline(pa)),
        (2, wire.pipeline(pb)), (2, wire.buffer(V, 0, vb)), (2, wire.draw_indexed(TRIANGLE, 6, wire.U16, ib)),
    ])
    gpu_ids(c, arg, icb)
    icb_encode(c, icb, [
        (3, wire.pipeline(pa)), (3, wire.buffer(V, 0, vb)), (3, wire.buffer(F, 0, cb, 768)), (3, wire.draw(TRIANGLE, 18, 6)),
    ])
    c.commit(wire.cs_begin(), wire.cs_pipeline(epid), wire.cs_buffer(0, arg), wire.cs_buffer(1, vb),
             wire.cs_buffer(2, cb), wire.dispatch_threads((2, 1, 1), (2, 1, 1)), wire.cs_end())
    c.commit(target_pass(t, 64, 64), wire.use(vb), wire.use(cb), wire.use(ib), wire.execute_icb(icb, 0, 4), wire.end())
    img = Image(c.w, c.h, CLEAR)
    for k, r in enumerate(rects):
        ref.fill_rect(img, *r, tuple(cols[k][i] for i in (1, 2, 0, 3)) if k == 2 else cols[k])
    c.check("color", t, FMT, img)
    return c


def icb_render_barrier():
    c = Case("icb_render_barrier", "icb_mixed",
             "setBarrier of a render command: command 1 waits for command 0 and draws over a part of it; command 2 has "
             "its barrier set and cleared, command 3 has one and no draw")
    t = c.texture(FMT)
    p = flagged(c, c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"))
    rects = [(4, 4, 44, 60), (20, 12, 52, 36), (36, 28, 60, 56)]
    vb = c.buffer(C.clip_positions([v for r in rects for v in ref.rect_tris(*r)], c.w, c.h))
    cols = [PALETTE[2], PALETTE[5], PALETTE[9]]
    cb = c.buffer(C.colors_block(cols))
    icb = icb_new(c, wire.ICB_DRAW, 4, max_vertex=1, max_fragment=1)
    barrier = {0: [], 1: [(1, wire.icb_set_barrier())], 2: [(2, wire.icb_set_barrier()), (2, wire.icb_clear_barrier())]}
    commands = [(3, wire.icb_set_barrier())]
    for i in range(3):
        commands += barrier[i] + [(i, wire.pipeline(p)), (i, wire.buffer(VERTEX, 0, vb)), (i, wire.buffer(FRAGMENT, 0, cb, 256 * i)),
                                  (i, wire.draw(TRIANGLE, 6 * i, 6))]
    icb_encode(c, icb, commands)
    c.commit(target_pass(t, 64, 64), wire.use(vb), wire.use(cb), wire.execute_icb(icb, 0, 4), wire.end())
    img = Image(c.w, c.h, CLEAR)
    for r, colour in zip(rects, cols):
        ref.fill_rect(img, *r, colour)
    c.check("color", t, FMT, img)
    return c


KS_ICB_FETCH = """
struct In { uint element [[attribute(0)]]; };
kernel void @FN@(In in [[stage_in]], device uint *out [[buffer(1)]], uint t [[thread_position_in_grid]]) { out[t] = in.element; }
"""
KS_ICB_REGIONS = """
struct Arg { command_buffer cmds [[id(0)]]; compute_pipeline_state pso [[id(1)]]; };
kernel void @FN@(device Arg &a [[buffer(0)]], device uint *out [[buffer(1)]], device uint *elements [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    compute_command c(a.cmds, i);
    if (i == 0) c.set_barrier();
    if (i == 1) c.clear_barrier();
    if (i == 2) c.set_stage_in_region(uint3(5, 0, 0), uint3(2, 1, 1));
    if (i == 3) {
        c.reset();
        c.set_compute_pipeline_state(a.pso);
        c.set_kernel_buffer(elements, 0);
        c.set_kernel_buffer(out + 16 * 3, 1);
        c.concurrent_dispatch_threads(uint3(6, 1, 1), uint3(6, 1, 1));
    }
}
"""
KS_ICB_RESET = """
struct Arg { command_buffer cmds [[id(0)]]; compute_pipeline_state pso [[id(1)]]; };
kernel void @FN@(device Arg &a [[buffer(0)]], device uint *out [[buffer(1)]], device uint *elements [[buffer(2)]]) {
    compute_command c(a.cmds, 0);
    c.reset();
    c.set_barrier();
    c.set_compute_pipeline_state(a.pso);
    c.set_kernel_buffer(elements, 0);
    c.set_kernel_buffer(out, 1);
    c.concurrent_dispatch_threadgroups(uint3(1, 1, 1), uint3(6, 1, 1));
}
"""


def fetches(c, encoder):
    """The worker (o[t] = the element thread t fetches: 1000 + its number) and the kernel `encoder`, as pipelines, and the
    elements."""
    wk, ek = c.function(KS_ICB_FETCH, "kernel"), c.function(encoder, "kernel")
    per_thread = C.StageInput([(0, 4, wire.STEP_GRID_X, 1)], [(0, "UInt", 0, 0)])
    c.apple("compute", compute_function=wk, support_indirect_command_buffers=True, stage_input_descriptor=per_thread.script())
    c.apple("compute", compute_function=ek)
    return c.compute_pipeline(wk, stage_input=per_thread), c.compute_pipeline(ek), c.buffer(u32s([1000 + e for e in range(16)]))


def fetch(i, pso, elements, out, region=None):
    """Command i on the CPU: 6 threads of the worker into words 16 * i on, under a stage-in region (origin, size) on x."""
    at = [] if region is None else [(i, wire.stage_in_region((region[0], 0, 0), (region[1], 1, 1)))]
    return [(i, wire.cs_pipeline(pso)), (i, wire.cs_buffer(0, elements)), (i, wire.cs_buffer(1, out, 64 * i)), *at,
            (i, wire.dispatch_threads((6, 1, 1), (6, 1, 1)))]


def fetched(region=None):
    """The 16 words of a command: what its 6 threads fetch, then the sentinel."""
    origin, size = region or (0, 0)
    return u32s([1000 + stage_element(t, origin, size) for t in range(6)] + [0xDEADBEEF] * 10)


def icb_region():
    c = Case("icb_region", "icb_mixed",
             "the stage-in region of compute commands: 0 and 1 have the CPU's after a kernel's set_barrier and clear_barrier, "
             "2 the one a kernel set over the CPU's, 3 none after a kernel's reset, 4 none though 2 and the encoder have one; "
             "a direct dispatch after them has the encoder's again")
    out, arg = c.buffer(u32s([0xDEADBEEF] * 96)), c.buffer(length=64)
    wpid, epid, elements = fetches(c, KS_ICB_REGIONS)
    icb = icb_new(c, wire.ICB_DISPATCH_THREADS, 5, inherit=0, max_kernel=2)
    icb_encode(c, icb, fetch(0, wpid, elements, out, (2, 3)))
    gpu_ids(c, arg, icb, wpid)
    icb_encode(c, icb, fetch(1, wpid, elements, out, (4, 2)) + fetch(2, wpid, elements, out, (1, 4))
               + fetch(3, wpid, elements, out, (3, 3)) + fetch(4, wpid, elements, out))
    c.commit(wire.cs_begin(), wire.cs_pipeline(epid), wire.cs_buffer(0, arg), wire.cs_buffer(1, out), wire.cs_buffer(2, elements),
             wire.dispatch_threads((4, 1, 1), (4, 1, 1)), wire.cs_end(),
             wire.cs_begin(), wire.stage_in_region((7, 0, 0), (2, 1, 1)), wire.cs_use(out, 2), wire.cs_use(elements),
             wire.cs_execute_icb(icb, 0, 5),
             wire.cs_pipeline(wpid), wire.cs_buffer(0, elements), wire.cs_buffer(1, out, 64 * 5),
             wire.dispatch_threads((6, 1, 1), (6, 1, 1)), wire.cs_end())
    for i, (label, region) in enumerate((("set_barrier", (2, 3)), ("clear_barrier", (4, 2)), ("kernels_own", (5, 2)), ("reset", None),
                                         ("none", None), ("encoders", (7, 2)))):
        check_u32(c, label, out, fetched(region), 64 * i)
    return c


def icb_region_reset():
    c = Case("icb_region_reset", "icb_mixed",
             "a command with a stage-in region of the CPU's that a kernel resets, gives a barrier and encodes whole, in one "
             "straight run of calls: it runs with no region")
    out, arg = c.buffer(u32s([0xDEADBEEF] * 16)), c.buffer(length=64)
    wpid, epid, elements = fetches(c, KS_ICB_RESET)
    icb = icb_new(c, wire.ICB_DISPATCH | wire.ICB_DISPATCH_THREADS, 1, inherit=0, max_kernel=2)
    icb_encode(c, icb, fetch(0, wpid, elements, out, (1, 4)))
    gpu_ids(c, arg, icb, wpid)
    c.commit(wire.cs_begin(), wire.cs_pipeline(epid), wire.cs_buffer(0, arg), wire.cs_buffer(1, out), wire.cs_buffer(2, elements),
             wire.dispatch_threads((1, 1, 1), (1, 1, 1)), wire.cs_end(),
             wire.cs_begin(), wire.cs_use(out, 2), wire.cs_use(elements), wire.cs_execute_icb(icb, 0, 1), wire.cs_end())
    check_u32(c, "out", out, fetched())
    return c


CASES = [icb_mixed_compute, icb_mixed_later, icb_mixed_copy, icb_mixed_render, icb_render_barrier, icb_region,
         icb_region_reset]

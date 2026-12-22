"""Modern geometry cases: mesh and object shaders, ray tracing (intersection queries in compute kernels) and the Metal
4 API (MTL4 command buffers, argument tables, residency sets, barriers and MTL4Compiler).

Primitive (triangle and bounding-box) and static instance acceleration structures, intersection function tables
and their compute binding use the wire ops (wire.as_*, cs_as, IFT_*, cs_ift). Each remaining unsupported mesh draw and
MTL4 object is a Case.requires() marker that names the exact Metal calls and arguments. The expected pixels and values
after it are exact and computed here. Every pipeline is declared with Case.apple() for the offline Apple precheck.
Metal 4 pipelines are also described as MTL4 pipeline scripts (`case.mtl4_scripts`, the `.mtl4-json` schema that
applegpu-nt reads); build.py does not write those yet (see the proposal in the module's report).

Ray-tracing conventions used by every ray case: a 16 x 16 grid of rays, ray (i, j) starts at (i + 0.5, j + 0.5, 0)
and points along +z with min distance 0 and max distance 100; geometry lies in planes of constant integer z, so every
hit distance is an exact integer. A ray whose origin projects exactly onto a triangle edge is "don't care".
"""
from fractions import Fraction as Fr
import re
from struct import pack

from cases.common import *  # noqa: F401,F403
import case as C
import ref
import wire

FMT = "BGRA8Unorm"
MISS = 0xFFFFFFFF
AMBIGUOUS = object()
GRID = 16


# ---------------------------------------------------------------------------------------------------------------
# Shared helpers

def fname(c, fid):
    """The entry-point name a function id was given (s3d_<case>_<stage><n>)."""
    return c.functions[fid][0]


def clip_rect(x0, y0, x1, y1, w=64, h=64):
    """Window rectangle -> clip-space (x0, y0, x1, y1) as one float4."""
    return f32(2.0 * x0 / w - 1.0, 1.0 - 2.0 * y0 / h, 2.0 * x1 / w - 1.0, 1.0 - 2.0 * y1 / h)


def u32s(values):
    return b"".join(pack("<I", v) for v in values)


def f32s(values):
    return b"".join(pack("<f", v) for v in values)


def sentinel(n_words):
    """A buffer pre-filled with a value no check expects, so a skipped write is a mismatch."""
    return u32s([0xA5A5A5A5] * n_words)


def check_words(c, label, buf, values, kind=wire.UNSIGNED, row=GRID):
    """Checks a buffer of 32-bit words (uint or float); None entries are ignored."""
    care = [v is not None for v in values]
    if kind == wire.FLOAT:
        data = f32s([0.0 if v is None else v for v in values])
    else:
        data = u32s([0 if v is None else v for v in values])
    partial = not all(care)
    c.check_buffer(label, buf, 0, data, wire.spec(kind, 4, 4, row, care=partial), care if partial else None)


def mtl4_script(c, functions, compute=(), render=(), mesh=()):
    """Records an MTL4 pipeline script (applegpu-nt `.mtl4-json` schema, verified field names) on the case.
    functions: {label: function id}; pipelines refer to function descriptors by label."""
    script = {"function_descriptors": {"library_function_descriptors": [
        {"label": label, "name": fname(c, fid)} for label, fid in functions.items()]},
        "pipeline_descriptors": {}}
    for key, items in (("compute_pipeline_descriptors", compute), ("render_pipeline_descriptors", render),
                       ("mesh_render_pipeline_descriptors", mesh)):
        if items:
            script["pipeline_descriptors"][key] = list(items)
    if not hasattr(c, "mtl4_scripts"):
        c.mtl4_scripts = []
    c.mtl4_scripts.append(script)
    return script


MESH_SIZE = re.compile(r"(\w+) \((\d+),(\d+),(\d+)\)")


def mesh_case(c, mesh_kw, encode, check_img, about_pipeline):
    """Common tail of a mesh case: the mesh pipeline (MESH_RPS_NEW) from `about_pipeline` and the `encode` steps as
    wire ops into a pass that clears the target, then the exact image check. Buffers are `mesh_kw["buffer_<name>"]`."""
    t = c.texture(FMT)
    ids = {name: fid for fid, (name, *_) in c.functions.items()}
    p = about_pipeline
    pid = c.mesh_pipeline(ids[p["meshFunction"]], ids[p["fragmentFunction"]], [FMT],
                          os_=ids[p["objectFunction"]] if "objectFunction" in p else 0,
                          max_object=p.get("maxTotalThreadsPerObjectThreadgroup", 0),
                          max_mesh=p.get("maxTotalThreadsPerMeshThreadgroup", 0),
                          max_grid=p.get("maxTotalThreadgroupsPerMeshGrid", 0),
                          payload=p.get("payloadMemoryLength", 0))
    ops = []
    for step in encode:
        call, _, args = step.partition("(")
        if call == "setRenderPipelineState":
            ops.append(wire.pipeline(pid))
        elif call in ("setMeshBuffer", "setObjectBuffer"):
            name, offset, index = [a.strip() for a in args.rstrip(")").split(",")]
            stage = wire.MESH_STAGE if call == "setMeshBuffer" else wire.OBJECT_STAGE
            ops.append(wire.mesh_buffer(stage, int(index.split()[1]), mesh_kw["buffer_" + name],
                                        int(offset.split()[1])))
        elif call in ("drawMeshThreadgroups", "drawMeshThreads"):
            sizes = {k: tuple(int(v) for v in vs) for k, *vs in MESH_SIZE.findall(args)}
            grid = sizes["threadgroupsPerGrid" if call == "drawMeshThreadgroups" else "threadsPerGrid"]
            draw = wire.draw_mesh_threadgroups if call == "drawMeshThreadgroups" else wire.draw_mesh_threads
            ops.append(draw(grid, sizes["threadsPerObjectThreadgroup"], sizes["threadsPerMeshThreadgroup"]))
        elif call == "drawMeshThreadgroupsWithIndirectBuffer":
            sizes = {k: tuple(int(v) for v in vs) for k, *vs in MESH_SIZE.findall(args)}
            name, offset = [a.strip() for a in args.split(",")[:2]]
            ops.append(wire.draw_mesh_indirect(mesh_kw["buffer_" + name], int(offset.split()[1]),
                                               sizes["threadsPerObjectThreadgroup"],
                                               sizes["threadsPerMeshThreadgroup"]))
        elif call in ("setMeshTexture", "setMeshSamplerState", "setFragmentTexture", "setFragmentSamplerState"):
            name, index = [a.strip() for a in args.rstrip(")").split(",")]
            bind = wire.texture if call.endswith("Texture") else wire.sampler
            stage = wire.MESH_STAGE if call.startswith("setMesh") else wire.FRAGMENT
            ops.append(bind(stage, int(index.split()[1]), mesh_kw[name]))
        elif call == "endEncoding":
            pass
        else:
            raise ValueError(f"mesh step {step}")
    if not ops or ops[0] != wire.pipeline(pid):
        ops.insert(0, wire.pipeline(pid))
    c.commit(target_pass(t, c.w, c.h), *ops, wire.end())
    c.check("color", t, FMT, check_img)
    return t


# --- ray reference --------------------------------------------------------------------------------------------

def ray_points(n=GRID):
    """(i, j, exact origin xy) of each ray, row-major."""
    for j in range(n):
        for i in range(n):
            yield i, j, (Fr(2 * i + 1, 2), Fr(2 * j + 1, 2))


def closest(cands, p):
    """cands: [(2D triangle or predicate, distance, record)]. The record of the closest hit, MISS, or AMBIGUOUS when
    an edge-on candidate could change the answer. A predicate is a function p -> 1, 0 or None."""
    hits, amb = [], []
    for shape, d, rec in cands:
        cov = shape(p) if callable(shape) else ref.inside(shape, p)
        if cov is None:
            amb.append(d)
        elif cov:
            hits.append((d, rec))
    if not hits:
        return AMBIGUOUS if amb else MISS
    best = min(hits, key=lambda h: h[0])
    if sum(1 for h in hits if h[0] == best[0]) > 1:
        raise ValueError("two hits at the same distance: the closest hit would be ambiguous")
    if amb and min(amb) <= best[0]:
        return AMBIGUOUS
    return best


def front_facing(tri3):
    """ASSUMPTION (see report): with the default winding (clockwise), a triangle is front-facing when its vertices
    appear clockwise seen from the ray origin with x right and y up, looking along the ray (+z), i.e. when
    dot(cross(v1 - v0, v2 - v0), direction) < 0."""
    (x0, y0, _), (x1, y1, _), (x2, y2, _) = tri3
    nz = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    if nz == 0:
        raise ValueError("degenerate triangle")
    return nz < 0


def transform(m, v):
    """m: (basis columns c0, c1, c2, translation c3) as in MTLPackedFloat4x3; v: object-space point."""
    c0, c1, c2, c3 = m
    return tuple(c0[k] * v[0] + c1[k] * v[1] + c2[k] * v[2] + c3[k] for k in range(3))


IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0))


def translate(x, y, z, basis=IDENTITY[:3]):
    return tuple(basis) + ((x, y, z),)


def instance_desc(m, options=0, mask=0xFF, ift_offset=0, as_index=0):
    """MTLAccelerationStructureInstanceDescriptor (64 bytes): MTLPackedFloat4x3 transformationMatrix (4 columns of
    packed_float3), options, mask, intersectionFunctionTableOffset, accelerationStructureIndex."""
    return b"".join(f32(*col) for col in m) + u32(options, mask, ift_offset, as_index)


INSTANCE_OPAQUE = 1 << 2       # MTLAccelerationStructureInstanceOptionOpaque


def packed_float3s(points):
    return b"".join(f32(*p) for p in points)


# ---------------------------------------------------------------------------------------------------------------
# Mesh and object shaders

FS_PRIM = """
struct P { float4 color; };
fragment float4 @FN@(P p [[stage_in]]) { return p.color; }
"""

MS_MULTI_TRI = """
struct V { float4 pos [[position]]; };
struct P { float4 color; };
using M = mesh<V, P, 6, 4, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *pos [[buffer(0)]],
                   constant uchar *idx [[buffer(1)]], constant float4 *col [[buffer(2)]]) {
    if (t < 6) { V v; v.pos = pos[t]; m.set_vertex(t, v); }
    if (t < 4) {
        P p; p.color = col[t]; m.set_primitive(t, p);
        m.set_index(3 * t, idx[3 * t]); m.set_index(3 * t + 1, idx[3 * t + 1]); m.set_index(3 * t + 2, idx[3 * t + 2]);
    }
    if (t == 0) m.set_primitive_count(4);
}
"""


def mesh_multi_tri():
    c = Case("modern_mesh_multi_tri", "modern",
             "mesh-only pipeline: one threadgroup of 8 threads emits 6 shared vertices, 12 indices and 4 triangles "
             "with a per-primitive colour each")
    verts = [(8, 8), (32, 4), (56, 8), (8, 56), (32, 40), (56, 56)]
    idx = [0, 1, 4, 0, 4, 3, 1, 2, 4, 2, 5, 4]
    cols = PALETTE[:4]
    ms = c.function(MS_MULTI_TRI, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    pos = c.buffer(C.clip_positions(verts, c.w, c.h))
    ib = c.buffer(bytes(idx))
    cb = c.buffer(float4s(cols))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=8)
    img = Image(c.w, c.h, CLEAR)
    for k in range(4):
        ref.fill_tri(img, [verts[i] for i in idx[3 * k:3 * k + 3]], cols[k])
    mesh_case(c, dict(buffer_pos=pos, buffer_idx=ib, buffer_col=cb),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(pos, offset 0, index 0)",
               "setMeshBuffer(idx, offset 0, index 1)", "setMeshBuffer(col, offset 0, index 2)",
               "drawMeshThreadgroups(threadgroupsPerGrid (1,1,1), threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (8,1,1))", "endEncoding"],
              img, {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 8})
    return c


PAYLOAD = """
struct Payload { uint first; uint pad0; uint pad1; uint pad2; float4 color[4]; };   // 80 bytes
"""
OS_AMPLIFY = PAYLOAD + """
[[object]] void @FN@(object_data Payload &pl [[payload]], mesh_grid_properties mgp,
                     uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                     constant uint4 *cfg [[buffer(0)]], constant float4 *colors [[buffer(1)]]) {
    uint4 c = cfg[g];          // x: mesh threadgroups to launch, y: first colour, z: first rectangle
    pl.color[t] = colors[c.y + t];
    if (t == 0) { pl.first = c.z; mgp.set_threadgroups_per_grid(uint3(c.x, 1, 1)); }
}
"""
MS_PAYLOAD_RECT = PAYLOAD + """
struct V { float4 pos [[position]]; };
struct P { float4 color; };
using M = mesh<V, P, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, const object_data Payload &pl [[payload]], uint t [[thread_index_in_threadgroup]],
                   uint g [[threadgroup_position_in_grid]], constant float4 *rects [[buffer(0)]]) {
    float4 r = rects[pl.first + g];          // clip-space x0, y0, x1, y1
    if (t < 4) { V v; v.pos = float4((t & 1) ? r.z : r.x, (t & 2) ? r.w : r.y, 0.0, 1.0); m.set_vertex(t, v); }
    if (t < 2) {
        P p; p.color = pl.color[g]; m.set_primitive(t, p);
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
    }
    if (t == 0) m.set_primitive_count(2);
}
"""


def object_payload_amplify():
    c = Case("modern_object_payload_amplify", "modern",
             "object -> mesh: 3 object threadgroups of 4 threads fill an 80-byte payload together and launch 3, 0 "
             "and 2 mesh threadgroups (set_threadgroups_per_grid); each mesh threadgroup draws a rectangle with "
             "payload colour [threadgroup_position_in_grid]; the object threadgroup that launches 0 must draw nothing")
    rects = [(4, 4, 20, 20), (24, 4, 40, 20), (44, 4, 60, 20), (4, 24, 60, 40), (4, 44, 28, 60), (36, 44, 60, 60)]
    cfg = [(3, 0, 0, 0), (0, 4, 3, 0), (2, 8, 4, 0)]
    os_ = c.function(OS_AMPLIFY, "object")
    ms = c.function(MS_PAYLOAD_RECT, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    cfg_b = c.buffer(b"".join(u32(*x) for x in cfg))
    col_b = c.buffer(float4s(PALETTE))
    rect_b = c.buffer(b"".join(clip_rect(*r) for r in rects))
    c.apple("mesh_render", object_function=os_, mesh_function=ms, fragment_function=fs,
            color_attachments=[{"pixel_format": FMT}], max_total_threads_per_object_threadgroup=4,
            max_total_threads_per_mesh_threadgroup=4, payload_memory_length=80,
            max_total_threadgroups_per_mesh_grid=4)
    img = Image(c.w, c.h, CLEAR)
    for count, first_color, first_rect, _ in cfg:
        for g in range(count):
            ref.fill_rect(img, *rects[first_rect + g], PALETTE[first_color + g])
    mesh_case(c, dict(buffer_cfg=cfg_b, buffer_colors=col_b, buffer_rects=rect_b),
              ["setRenderPipelineState(mesh pipeline)", "setObjectBuffer(cfg, offset 0, index 0)",
               "setObjectBuffer(colors, offset 0, index 1)", "setMeshBuffer(rects, offset 0, index 0)",
               "drawMeshThreadgroups(threadgroupsPerGrid (3,1,1), threadsPerObjectThreadgroup (4,1,1), "
               "threadsPerMeshThreadgroup (4,1,1))", "endEncoding"],
              img, {"objectFunction": fname(c, os_), "meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerObjectThreadgroup": 4,
                    "maxTotalThreadsPerMeshThreadgroup": 4, "payloadMemoryLength": 80,
                    "maxTotalThreadgroupsPerMeshGrid": 4})
    return c


MS_CULL = """
struct V { float4 pos [[position]]; };
struct P { float4 color; bool culled [[primitive_culled]]; };
using M = mesh<V, P, 16, 8, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *rects [[buffer(0)]],
                   constant float4 *col [[buffer(1)]]) {
    float4 r = rects[t / 4];
    uint c = t & 3;
    V v; v.pos = float4((c & 1) ? r.z : r.x, (c & 2) ? r.w : r.y, 0.0, 1.0); m.set_vertex(t, v);
    if (t < 8) {
        uint b = (t / 2) * 4;
        uint3 tri = (t & 1) ? uint3(b + 1, b + 3, b + 2) : uint3(b, b + 1, b + 2);
        P p; p.color = col[t]; p.culled = (t == 2); m.set_primitive(t, p);
        m.set_index(3 * t, tri.x); m.set_index(3 * t + 1, tri.y); m.set_index(3 * t + 2, tri.z);
    }
    if (t == 0) m.set_primitive_count(6);   // primitives 6 and 7 are written but not drawn
}
"""


def mesh_primitive_cull():
    c = Case("modern_mesh_primitive_cull", "modern",
             "per-primitive attributes and culling: 4 rectangles of 2 triangles with a colour per triangle; "
             "[[primitive_culled]] drops triangle 2 only, set_primitive_count(6) drops triangles 6 and 7 that the "
             "shader still wrote")
    rects = [(4, 4, 28, 28), (36, 4, 60, 28), (4, 36, 28, 60), (36, 36, 60, 60)]
    ms = c.function(MS_CULL, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    rect_b = c.buffer(b"".join(clip_rect(*r) for r in rects))
    col_b = c.buffer(float4s(PALETTE[:8]))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=16)
    img = Image(c.w, c.h, CLEAR)
    for prim in range(6):
        if prim == 2:
            continue
        x0, y0, x1, y1 = rects[prim // 2]
        corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
        tri = [corners[1], corners[3], corners[2]] if prim & 1 else [corners[0], corners[1], corners[2]]
        ref.fill_tri(img, tri, PALETTE[prim])
    mesh_case(c, dict(buffer_rects=rect_b, buffer_col=col_b),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(rects, offset 0, index 0)",
               "setMeshBuffer(col, offset 0, index 1)",
               "drawMeshThreadgroups(threadgroupsPerGrid (1,1,1), threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (16,1,1))", "endEncoding"],
              img, {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 16})
    return c


# Eight per-primitive records beside the function's own threadgroup memory: 48 threadgroup bytes and the mesh
# object of 16 vertices and 8 primitives make a 64-aligned total before mesh table field 28 past the object, the
# layout of kit gen9-4's rewritten cull meshes on G16G, whose primitives 4 and up drew all-zero records while the
# worker's threadgroup total left field 28 out (mesh.allocation()).
MS_RECORDS_TG = """
struct V { float4 pos [[position]]; };
struct P { float4 color; };
using M = mesh<V, P, 16, 8, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *rects [[buffer(0)]],
                   constant float4 *col [[buffer(1)]], constant uint *order [[buffer(2)]]) {
    threadgroup uint pick[12];
    if (t < 12) pick[t] = order[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 r = rects[t / 4];
    uint c = t & 3;
    V v; v.pos = float4((c & 1) ? r.z : r.x, (c & 2) ? r.w : r.y, 0.0, 1.0); m.set_vertex(t, v);
    if (t < 8) {
        uint b = (t / 2) * 4;
        uint3 tri = (t & 1) ? uint3(b + 1, b + 3, b + 2) : uint3(b, b + 1, b + 2);
        P p; p.color = col[pick[11 - t]]; m.set_primitive(t, p);
        m.set_index(3 * t, tri.x); m.set_index(3 * t + 1, tri.y); m.set_index(3 * t + 2, tri.z);
    }
    if (t == 0) m.set_primitive_count(8);
}
"""


def mesh_records_aligned_total():
    c = Case("modern_mesh_records_aligned_total", "modern",
             "8 per-primitive records beside 48 bytes of the mesh function's own threadgroup memory (no culling): "
             "4 rectangles of 2 triangles, triangle t coloured [7 - t] through a threadgroup array filled from a "
             "buffer; the threadgroup bytes and the 16-vertex, 8-primitive mesh object make a 64-aligned total "
             "before mesh table field 28")
    rects = [(4, 4, 28, 28), (36, 4, 60, 28), (4, 36, 28, 60), (36, 36, 60, 60)]
    ms = c.function(MS_RECORDS_TG, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    rect_b = c.buffer(b"".join(clip_rect(*r) for r in rects))
    col_b = c.buffer(float4s(PALETTE[:8]))
    order_b = c.buffer(u32s([0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7]))  # pick[11 - t] = 7 - t
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=16)
    img = Image(c.w, c.h, CLEAR)
    for prim in range(8):
        x0, y0, x1, y1 = rects[prim // 2]
        corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
        tri = [corners[1], corners[3], corners[2]] if prim & 1 else [corners[0], corners[1], corners[2]]
        ref.fill_tri(img, tri, PALETTE[7 - prim])
    mesh_case(c, dict(buffer_rects=rect_b, buffer_col=col_b, buffer_order=order_b),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(rects, offset 0, index 0)",
               "setMeshBuffer(col, offset 0, index 1)", "setMeshBuffer(order, offset 0, index 2)",
               "drawMeshThreadgroups(threadgroupsPerGrid (1,1,1), threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (16,1,1))", "endEncoding"],
              img, {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 16})
    return c


MS_GRID = """
struct V { float4 pos [[position]]; };
struct P { float4 color; };
using M = mesh<V, P, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]],
                   uint3 n [[threadgroups_per_grid]], constant float4 *col [[buffer(0)]]) {
    uint cw = 64 / n.x, ch = 64 / n.y;                       // cell size in pixels
    float x0 = float(g.x * cw + 2), x1 = float(g.x * cw + cw - 2);
    float y0 = float(g.y * ch + 2), y1 = float(g.y * ch + ch - 2);
    if (t < 4) {
        V v; v.pos = float4(((t & 1) ? x1 : x0) / 32.0 - 1.0, 1.0 - ((t & 2) ? y1 : y0) / 32.0, 0.0, 1.0);
        m.set_vertex(t, v);
    }
    if (t < 2) {
        P p; p.color = col[g.y * n.x + g.x]; m.set_primitive(t, p);
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
    }
    if (t == 0) m.set_primitive_count(2);
}
"""


def mesh_multi_threadgroup():
    c = Case("modern_mesh_multi_threadgroup", "modern",
             "mesh-only grid of 4 x 2 threadgroups: each places its rectangle from [[threadgroup_position_in_grid]] "
             "and [[threadgroups_per_grid]] and takes colour [y * 4 + x]")
    ms = c.function(MS_GRID, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    col_b = c.buffer(float4s(PALETTE[:8]))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=4)
    img = Image(c.w, c.h, CLEAR)
    for gy in range(2):
        for gx in range(4):
            ref.fill_rect(img, gx * 16 + 2, gy * 32 + 2, gx * 16 + 14, gy * 32 + 30, PALETTE[gy * 4 + gx])
    mesh_case(c, dict(buffer_col=col_b),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(col, offset 0, index 0)",
               "drawMeshThreadgroups(threadgroupsPerGrid (4,2,1), threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (4,1,1))", "endEncoding"],
              img, {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 4})
    return c


def mesh_indirect():
    c = Case("modern_mesh_indirect", "modern",
             "drawMeshThreadgroupsWithIndirectBuffer: the 4 x 2 grid of modern_mesh_multi_threadgroup read by the GPU "
             "at offset 16 of the arguments, whose mesh places its rectangles from [[threadgroups_per_grid]]; then an "
             "indirect draw of the grid (0,1,1) at offset 0, which draws nothing")
    ms = c.function(MS_GRID, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    col_b = c.buffer(float4s(PALETTE[:8]))
    args_b = c.buffer(u32(0, 1, 1, 0xA5A5A5A5) + u32(4, 2, 1, 0xA5A5A5A5))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=4)
    img = Image(c.w, c.h, CLEAR)
    for gy in range(2):
        for gx in range(4):
            ref.fill_rect(img, gx * 16 + 2, gy * 32 + 2, gx * 16 + 14, gy * 32 + 30, PALETTE[gy * 4 + gx])
    mesh_case(c, dict(buffer_col=col_b, buffer_args=args_b),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(col, offset 0, index 0)",
               "drawMeshThreadgroupsWithIndirectBuffer(args, offset 16, threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (4,1,1))",
               "drawMeshThreadgroupsWithIndirectBuffer(args, offset 0, threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (4,1,1))", "endEncoding"],
              img, {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 4})
    return c


MS_TEXTURE = """
struct V { float4 pos [[position]]; };
struct P { float4 color; };
using M = mesh<V, P, 6, 4, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *pos [[buffer(0)]],
                   constant uchar *idx [[buffer(1)]], texture2d<float> a [[texture(0)]], sampler s [[sampler(0)]],
                   texture2d<float> b [[texture(3)]]) {
    if (t < 6) { V v; v.pos = pos[t]; m.set_vertex(t, v); }
    if (t < 4) {
        float4 x = a.sample(s, float2((float(t) + 0.5) / 4.0, 0.5), level(0.0));
        float4 y = b.read(uint2(t, 0));
        P p; p.color = float4(x.r, x.g, y.b, y.a); m.set_primitive(t, p);
        m.set_index(3 * t, idx[3 * t]); m.set_index(3 * t + 1, idx[3 * t + 1]); m.set_index(3 * t + 2, idx[3 * t + 2]);
    }
    if (t == 0) m.set_primitive_count(4);
}
"""


def mesh_texture():
    c = Case("modern_mesh_texture", "modern",
             "textures in a mesh function: triangle t takes red and green from texture 0 sampled (sampler 0, nearest, "
             "explicit level 0) at texel t, blue and alpha from texture 3 read at texel t; texture slots 0 and 3 "
             "test the sparse-slot to dense-table mapping")
    verts = [(8, 8), (32, 4), (56, 8), (8, 56), (32, 40), (56, 56)]
    idx = [0, 1, 4, 0, 4, 3, 1, 2, 4, 2, 5, 4]
    first, second = PALETTE[:4], [PALETTE[4], PALETTE[5], (0.0, 0.0, 1.0, 0.0), PALETTE[7]]
    ms = c.function(MS_TEXTURE, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    pos = c.buffer(C.clip_positions(verts, c.w, c.h))
    ib = c.buffer(bytes(idx))
    textures = []
    for texels in (first, second):
        tex = c.texture("RGBA8Unorm", 4, 1, usage=wire.READ, storage=wire.SHARED)
        c.upload(tex, b"".join(bytes(int(round(v * 255)) for v in col) for col in texels), 4, 1)
        textures.append(tex)
    smp = c.sampler()
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=8)
    img = Image(c.w, c.h, CLEAR)
    for k in range(4):
        col = (first[k][0], first[k][1], second[k][2], second[k][3])
        ref.fill_tri(img, [verts[i] for i in idx[3 * k:3 * k + 3]], col)
    mesh_case(c, dict(buffer_pos=pos, buffer_idx=ib, a=textures[0], b=textures[1], s=smp),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(pos, offset 0, index 0)",
               "setMeshBuffer(idx, offset 0, index 1)", "setMeshTexture(a, index 0)", "setMeshTexture(b, index 3)",
               "setMeshSamplerState(s, index 0)",
               "drawMeshThreadgroups(threadgroupsPerGrid (1,1,1), threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (8,1,1))", "endEncoding"],
              img, {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 8})
    return c


LARGE_GRID_ROWS = 8192   # rows of 64 threadgroups before the ones that draw: past 524,287 threadgroups
MS_LARGE_GRID = """
struct V { float4 pos [[position]]; };
struct P { float4 color; };
using M = mesh<V, P, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]],
                   constant float4 *col [[buffer(0)]]) {
    bool draw = g.y >= 8192u && g.z == 0u;
    if (t == 0) m.set_primitive_count(draw ? 2 : 0);
    if (!draw) return;
    uint row = g.y - 8192u;                                  // 0..7: an 8-pixel band each
    float x0 = float(g.x), x1 = float(g.x + 1), y0 = float(row * 8), y1 = float(row * 8 + 8);
    if (t < 4) {
        V v; v.pos = float4(((t & 1) ? x1 : x0) / 32.0 - 1.0, 1.0 - ((t & 2) ? y1 : y0) / 32.0, 0.0, 1.0);
        m.set_vertex(t, v);
    }
    if (t < 2) {
        P p; p.color = col[(g.x + row) % 8]; m.set_primitive(t, p);
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
    }
}
"""


def mesh_large_grid():
    c = Case("modern_mesh_large_grid", "modern",
             "mesh-only grid of 64 x 8200 threadgroups (524,800, past the 524,287 of one G17P launch): only the last 8 "
             "rows draw, threadgroup (x, 8192 + r) a 1 x 8 column at (x, 8r) of colour [(x + r) % 8], so every "
             "pixel names the threadgroup_position_in_grid that drew it")
    ms = c.function(MS_LARGE_GRID, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    col_b = c.buffer(float4s(PALETTE[:8]))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=4)
    img = Image(c.w, c.h, CLEAR)
    for row in range(8):
        for x in range(64):
            ref.fill_rect(img, x, row * 8, x + 1, row * 8 + 8, PALETTE[(x + row) % 8])
    mesh_case(c, dict(buffer_col=col_b),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(col, offset 0, index 0)",
               f"drawMeshThreadgroups(threadgroupsPerGrid (64,{LARGE_GRID_ROWS + 8},1), "
               "threadsPerObjectThreadgroup (1,1,1), threadsPerMeshThreadgroup (4,1,1))", "endEncoding"],
              img, {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 4})
    return c


# The far corner of a grid: threadgroups in its last 64 columns and last 8 rows draw (@X0@ and @Y0@
# are the grid's width - 64 and height - 8).
MS_GRID_EDGE = """
struct V { float4 pos [[position]]; };
struct P { float4 color; };
using M = mesh<V, P, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]],
                   constant float4 *col [[buffer(0)]]) {
    bool draw = g.x >= @X0@u && g.y >= @Y0@u && g.z == 0u;
    if (t == 0) m.set_primitive_count(draw ? 2 : 0);
    if (!draw) return;
    uint cx = g.x - @X0@u, row = g.y - @Y0@u;                // 0..63 and 0..7: a 1 x 8 column each
    float x0 = float(cx), x1 = float(cx + 1), y0 = float(row * 8), y1 = float(row * 8 + 8);
    if (t < 4) {
        V v; v.pos = float4(((t & 1) ? x1 : x0) / 32.0 - 1.0, 1.0 - ((t & 2) ? y1 : y0) / 32.0, 0.0, 1.0);
        m.set_vertex(t, v);
    }
    if (t < 2) {
        P p; p.color = col[(cx + row) % 8]; m.set_primitive(t, p);
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
    }
}
"""


# The most mesh threadgroups of a grid Metal draws without an object function. An M3 Max draws nothing
# of a grid of exactly 2^20 (1024 x 1024 among them), so neither does metal2vulkan
# (bind/mesh_arguments.rs METAL_MESH_GRID_TOTAL: its launcher task stage emits no mesh grid past it).
METAL_MESH_GRID_TOTAL = 1_048_575


def mesh_grid_edge(name, gx, gy, what):
    draws = gx * gy <= METAL_MESH_GRID_TOTAL
    c = Case(name, "modern",
             f"mesh-only grid of {gx} x {gy} threadgroups ({gx * gy:,}, {what}): only the last 64 columns of the "
             f"last 8 rows draw, threadgroup ({gx - 64} + x, {gy - 8} + r) a 1 x 8 column at (x, 8r) of colour "
             "[(x + r) % 8], so every pixel names the threadgroup_position_in_grid that drew it"
             + ("" if draws else f"; past Metal's {METAL_MESH_GRID_TOTAL:,} threadgroups Metal draws none of the "
                "grid, so the target stays clear"))
    ms = c.function(MS_GRID_EDGE.replace("@X0@", str(gx - 64)).replace("@Y0@", str(gy - 8)), "mesh")
    fs = c.function(FS_PRIM, "fragment")
    col_b = c.buffer(float4s(PALETTE[:8]))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=4)
    img = Image(c.w, c.h, CLEAR)
    for row in range(8 if draws else 0):
        for x in range(64):
            ref.fill_rect(img, x, row * 8, x + 1, row * 8 + 8, PALETTE[(x + row) % 8])
    mesh_case(c, dict(buffer_col=col_b),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(col, offset 0, index 0)",
               f"drawMeshThreadgroups(threadgroupsPerGrid ({gx},{gy},1), "
               "threadsPerObjectThreadgroup (1,1,1), threadsPerMeshThreadgroup (4,1,1))", "endEncoding"],
              img, {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 4})
    return c


def mesh_grid_one_launch():
    return mesh_grid_edge("modern_mesh_grid_one_launch", 1023, 1025, "2^20 - 1, the most one G17P launch runs")


def mesh_grid_past_one_launch():
    return mesh_grid_edge("modern_mesh_grid_past_one_launch", 1024, 1024,
                          "2^20, one more than Metal draws")


def mesh_grid_1024x1023():
    return mesh_grid_edge("modern_mesh_grid_1024x1023", 1024, 1023, "1024 wide, below 2^20")


def mesh_grid_1025x1023():
    return mesh_grid_edge("modern_mesh_grid_1025x1023", 1025, 1023, "2^20 - 1, wider than 1024")


MESH_ATTR_TYPES = """
struct V { float4 pos [[position]]; float4 tint [[flat]]; float4 shade; };
struct P { float4 color; };
"""
MS_ATTRS = MESH_ATTR_TYPES + """
using M = mesh<V, P, 6, 2, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *pos [[buffer(0)]],
                   constant float4 *tint [[buffer(1)]], constant float4 *shade [[buffer(2)]],
                   constant float4 *pcol [[buffer(3)]], constant uchar *idx [[buffer(4)]]) {
    if (t < 6) { V v; v.pos = pos[t]; v.tint = tint[t]; v.shade = shade[t]; m.set_vertex(t, v); m.set_index(t, idx[t]); }
    if (t < 2) { P p; p.color = pcol[t]; m.set_primitive(t, p); }
    if (t == 0) m.set_primitive_count(2);
}
"""
FS_ATTRS = MESH_ATTR_TYPES + """
struct F { V v; P p; };
fragment float4 @FN@(F in [[stage_in]]) { return float4(in.v.tint.x, in.v.shade.y, in.p.color.z, in.p.color.w); }
"""


def mesh_fragment_attrs():
    c = Case("modern_mesh_fragment_attrs", "modern",
             "fragment input {per-vertex, per-primitive} from a mesh shader: red = [[flat]] per-vertex value of the "
             "provoking vertex (first index of the primitive, which is not the lowest vertex), green = smooth "
             "per-vertex value (equal on all 3 vertices), blue/alpha = per-primitive colour")
    verts = [(4, 4), (60, 4), (4, 30), (60, 34), (60, 60), (8, 60)]
    idx = [2, 0, 1, 3, 4, 5]
    tint = [0.2, 0.4, 0.6, 1.0, 0.2, 0.4]
    shade = [0.8, 0.8, 0.8, 0.2, 0.2, 0.2]
    pcol = [(0.0, 0.0, 0.4, 1.0), (0.0, 0.0, 1.0, 1.0)]
    ms = c.function(MS_ATTRS, "mesh")
    fs = c.function(FS_ATTRS, "fragment")
    pos = c.buffer(C.clip_positions(verts, c.w, c.h))
    tint_b = c.buffer(float4s([(v, 0.0, 0.0, 0.0) for v in tint]))
    shade_b = c.buffer(float4s([(0.0, v, 0.0, 0.0) for v in shade]))
    pcol_b = c.buffer(float4s(pcol))
    idx_b = c.buffer(bytes(idx))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=8)
    img = Image(c.w, c.h, CLEAR)
    for k in range(2):
        tri_idx = idx[3 * k:3 * k + 3]
        provoking = tri_idx[0]
        ref.fill_tri(img, [verts[i] for i in tri_idx], (tint[provoking], shade[tri_idx[0]], pcol[k][2], pcol[k][3]))
    mesh_case(c, dict(buffer_pos=pos, buffer_tint=tint_b, buffer_shade=shade_b, buffer_pcol=pcol_b, buffer_idx=idx_b),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(pos, offset 0, index 0)",
               "setMeshBuffer(tint, offset 0, index 1)", "setMeshBuffer(shade, offset 0, index 2)",
               "setMeshBuffer(pcol, offset 0, index 3)", "setMeshBuffer(idx, offset 0, index 4)",
               "drawMeshThreadgroups(threadgroupsPerGrid (1,1,1), threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (8,1,1))", "endEncoding"],
              img, {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 8})
    return c


# ---------------------------------------------------------------------------------------------------------------
# Ray tracing

RAY_HEAD = """
using namespace raytracing;
"""
RAY_SETUP = """
    ray r(float3(float(i.x) + 0.5f, float(i.y) + 0.5f, 0.0f), float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
    uint k = i.y * 16 + i.x;
"""

KS_RT_PRIM = RAY_HEAD + """
kernel void @FN@(primitive_acceleration_structure as [[buffer(0)]], device uint *prim [[buffer(1)]],
                 device float *dist [[buffer(2)]], device uint *front [[buffer(3)]],
                 uint2 i [[thread_position_in_grid]]) {""" + RAY_SETUP + """
    intersector<triangle_data> it;
    auto h = it.intersect(r, as);
    bool hit = h.type == intersection_type::triangle;
    prim[k] = hit ? h.primitive_id : 0xffffffffu;
    dist[k] = hit ? h.distance : -1.0f;
    front[k] = hit ? uint(h.triangle_front_facing) : 2u;
}
"""


# Acceleration-structure and scratch sizes for the cases on the wire ops (wire.as_*): ample for a few triangles.
RT_AS_BYTES = 1 << 16
RT_SCRATCH_BYTES = 1 << 16


def rt_primitive_triangles():
    c = Case("modern_rt_primitive_triangles", "modern",
             "intersector<triangle_data> against a primitive acceleration structure of 3 indexed triangles in planes "
             "z = 2, 4, 6 with overlapping footprints: closest primitive_id, exact integer distance, and "
             "triangle_front_facing for both windings")
    # Triangles (x, y, z) as the index buffer orders them; edges of slope 0, +-2 or vertical never pass through a
    # ray origin (i + 0.5, j + 0.5) except where the reference marks them.
    tris = [[(0, 0, 4), (12, 0, 4), (6, 12, 4)],      # prim 0: cross z > 0 -> back under the assumed convention
            [(4, 4, 2), (8, 12, 2), (12, 4, 2)],      # prim 1: reversed winding -> front
            [(2, 8, 6), (16, 8, 6), (16, 15, 6)]]     # prim 2
    # Vertex buffer stores the vertices shuffled; the uint32 index buffer restores the order above.
    flat = [v for t in tris for v in t]
    order = [4, 7, 0, 2, 8, 5, 1, 6, 3]
    vb_points = [None] * 9
    for slot, src in enumerate(order):
        vb_points[slot] = flat[src]
    indices = [order.index(src) for src in range(9)]
    k_fn = c.function(KS_RT_PRIM, "kernel")
    kp = c.compute_pipeline(k_fn)
    vb = c.buffer(packed_float3s(vb_points))
    ib = c.buffer(u32s(indices))
    prim_b = c.buffer(sentinel(GRID * GRID))
    dist_b = c.buffer(sentinel(GRID * GRID))
    front_b = c.buffer(sentinel(GRID * GRID))
    # MTLPrimitiveAccelerationStructureDescriptor: one opaque triangle geometry, Float3 vertices (stride 12) and a
    # uint32 index buffer; built in its own command buffer, then bound at buffer index 0
    # (setAccelerationStructure:atBufferIndex:).
    accel = c.accel(RT_AS_BYTES)
    scratch = c.buffer(length=RT_SCRATCH_BYTES)
    desc = wire.desc_triangles(vb, 3, index_buf=ib, index_type=wire.U32)
    c.commit(wire.as_begin(), wire.as_build(accel, scratch, 0, desc), wire.as_end())
    c.commit(wire.cs_begin(), wire.cs_pipeline(kp), wire.cs_as(accel, 0), wire.cs_buffer(1, prim_b),
             wire.cs_buffer(2, dist_b), wire.cs_buffer(3, front_b),
             wire.dispatch_threads((GRID, GRID, 1), (8, 8, 1)), wire.cs_end())
    cands = [([(v[0], v[1]) for v in t], Fr(t[0][2]), (p, t[0][2], int(front_facing(t)))) for p, t in enumerate(tris)]
    prims, dists, fronts = [], [], []
    for _, _, pt in ray_points():
        h = closest(cands, pt)
        if h is AMBIGUOUS:
            prims.append(None), dists.append(None), fronts.append(None)
        elif h is MISS:
            prims.append(MISS), dists.append(-1.0), fronts.append(2)
        else:
            p, d, f = h[1]
            prims.append(p), dists.append(float(d)), fronts.append(f)
    check_words(c, "primitive_id", prim_b, prims)
    check_words(c, "distance", dist_b, dists, wire.FLOAT)
    check_words(c, "front_facing", front_b, fronts)
    return c


KS_RT_INST = RAY_HEAD + """
kernel void @FN@(instance_acceleration_structure as [[buffer(0)]], device uint *ids [[buffer(1)]],
                 device float *dist [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {""" + RAY_SETUP + """
    intersector<triangle_data, instancing> it;
    auto h = it.intersect(r, as, 0xffu);
    bool hit = h.type == intersection_type::triangle;
    ids[3 * k + 0] = hit ? h.instance_id : 0xffffffffu;
    ids[3 * k + 1] = hit ? h.geometry_id : 0xffffffffu;
    ids[3 * k + 2] = hit ? h.primitive_id : 0xffffffffu;
    dist[k] = hit ? h.distance : -1.0f;
}
"""


# rt_instances' scene. BLAS A: geometry 0 = 2 triangles at z = 0, geometry 1 = 1 triangle at z = 1 (object space).
# BLAS B: one geometry of 2 triangles at z = 0. Instances are (BLAS index, transform).
RT_BLAS_A = [[[(0, 0, 0), (4, 0, 0), (2, 4, 0)], [(4, 0, 0), (6, 4, 0), (8, 0, 0)]],
             [[(0, 4, 1), (4, 4, 1), (2, 8, 1)]]]
RT_BLAS_B = [[[(0, 0, 0), (2, 0, 0), (1, 2, 0)], [(2, 0, 0), (3, 2, 0), (4, 0, 0)]]]
RT_ROT90_S2 = ((0, 2, 0), (-2, 0, 0), (0, 0, 1))          # x -> 2y, y -> -2x
RT_INSTANCES = [(0, translate(1, 1, 3)), (0, translate(7, 2, 5)), (1, translate(15, 6, 2, RT_ROT90_S2))]


def instance_scene(c, kernel, blases, instances, copies=1):
    """The kernel's compute pipeline, one vertex buffer per geometry, the instance descriptors and sentinel-filled
    outputs (3 ids and a distance per ray, `copies` ray grids), then each primitive structure and the instance
    structure built in command buffers of their own. Returns (pipeline, instance structure, ids, distance)."""
    from cases.modern_rt import build
    kp = c.compute_pipeline(c.function(kernel, "kernel"))
    geo_bufs = [[c.buffer(packed_float3s([v for t in geo for v in t])) for geo in blas] for blas in blases]
    inst_b = c.buffer(b"".join(instance_desc(m, as_index=a) for a, m in instances))
    ids_b = c.buffer(sentinel(3 * GRID * GRID * copies))
    dist_b = c.buffer(sentinel(GRID * GRID * copies))
    handles = []
    for bufs, blas in zip(geo_bufs, blases):
        desc = wire.desc_triangles([wire.triangle_geometry(b, len(g)) for b, g in zip(bufs, blas)])
        handles.append(build(c, bufs[0], desc)[0])
    tlas, _ = build(c, inst_b, wire.desc_instances(inst_b, len(instances), handles))
    return kp, tlas, ids_b, dist_b


def instance_candidates(blases, instances):
    """Every world-space triangle of the instances: (xy triangle, distance, (instance, geometry, primitive, z))."""
    cands = []
    for inst, (a, m) in enumerate(instances):
        for gid, geo in enumerate(blases[a]):
            for pid, t in enumerate(geo):
                w = [transform(m, v) for v in t]
                if len({v[2] for v in w}) != 1:
                    raise ValueError("instance triangles must lie in planes of constant z")
                cands.append(([(v[0], v[1]) for v in w], Fr(w[0][2]), (inst, gid, pid, w[0][2])))
    return cands


def instance_hits(blases, instances):
    """KS_RT_INST's expected words: (ids, distances, closest hit record or MISS/AMBIGUOUS per ray), row-major."""
    cands = instance_candidates(blases, instances)
    ids, dists, hits = [], [], []
    for _, _, pt in ray_points():
        h = closest(cands, pt)
        hits.append(h)
        if h is AMBIGUOUS:
            ids += [None] * 3
            dists.append(None)
        elif h is MISS:
            ids += [MISS] * 3
            dists.append(-1.0)
        else:
            inst, gid, pid, d = h[1]
            ids += [inst, gid, pid]
            dists.append(float(d))
    return ids, dists, hits


def rt_instances():
    c = Case("modern_rt_instances", "modern",
             "instance acceleration structure of 3 instances (translation; 90-degree rotation with scale 2) over 2 "
             "primitive structures, one with 2 geometries: instance_id, geometry_id, primitive_id (per geometry) "
             "and exact world-space distance of the closest hit")
    blases = (RT_BLAS_A, RT_BLAS_B)
    kp, tlas, ids_b, dist_b = instance_scene(c, KS_RT_INST, blases, RT_INSTANCES)
    c.commit(wire.cs_begin(), wire.cs_pipeline(kp), wire.cs_as(tlas, 0), wire.cs_buffer(1, ids_b),
             wire.cs_buffer(2, dist_b), wire.dispatch_threads((GRID, GRID, 1), (8, 8, 1)), wire.cs_end())
    cands = instance_candidates(blases, RT_INSTANCES)
    ids, dists, hits = instance_hits(blases, RT_INSTANCES)
    overlap = []
    for (_, _, pt), h in zip(ray_points(), hits):
        under = [rec for shape, d, rec in cands if ref.inside(shape, pt) == 1]
        if len({rec[0] for rec in under}) > 1 and h not in (AMBIGUOUS, MISS):
            overlap.append((len(under), float(h[1][3])))     # a ray that passes through two instances
    if not {2.0, 3.0, 4.0, 5.0, 6.0} <= set(dists) or not overlap:
        raise ValueError("instance layout must hit every plane and overlap two instances")
    check_words(c, "ids", ids_b, ids, row=3 * GRID)
    check_words(c, "distance", dist_b, dists, wire.FLOAT)
    return c


# --- overlapping instances: traversal that leaves an instance without a hit and goes on ------------------------
#
# A ray that enters an instance's box, tests its triangles and misses them all must go on to the next instance whose
# box it is in. On g15s an earlier import returned a miss for exactly those rays of rt_instances (pixels (8, 2..4):
# inside a triangle box of instance 0, hit instance 1), while rays that hit instance 0, or entered its box but no
# triangle box, were exact. The cases below build that shape on purpose.
#
# SAW: one geometry of 3 triangles in 8-unit strips of the plane z = 0. Each covers half its bounding box, so a ray
# inside that box misses it half the time: prim 0 below x + 2y = 16 in [0,16] x [0,8], prim 1 above x + 2y = 32 in
# [0,16] x [8,16], prim 2 below x + 2y = 48 in [0,16] x [16,24]. Edges are horizontal, vertical or of slope -1/2 through
# integer points, so no ray origin (i + 1/2, j + 1/2) lies on one (x + 2y is never an integer there).
SAW = [[[(0, 0, 0), (16, 0, 0), (0, 8, 0)], [(16, 8, 0), (16, 16, 0), (0, 16, 0)],
        [(0, 16, 0), (16, 16, 0), (0, 24, 0)]]]
# Placed at (0, 0, z) ("front"), prims 0 and 1 cover half of the 16 x 16 ray grid (prim 2 lies above it). Placed at
# (0, -8, z) ("back"), prims 1 and 2 cover exactly the other half (prim 0 lies below it). Both instance boxes contain
# the whole grid, and every ray lies inside the bounding box of one front triangle (prim 0 or 1).
SAW_FRONT = (0, 0)
SAW_BACK = (0, -8)


def overlap_rays(blases, instances, front=0):
    """Splits the rays by what traversal meets: (direct, onward, outside, miss) ray indices. direct: the closest hit
    is instance `front`. onward: inside the world box of one of its triangles, but that triangle and every other
    triangle of `front` miss, and another instance is hit. outside: another instance is hit without entering any
    triangle box of `front`. miss: no hit."""
    tris = [tri for tri, _, rec in instance_candidates(blases, instances) if rec[0] == front]
    boxes = [(min(x for x, _ in t), min(y for _, y in t), max(x for x, _ in t), max(y for _, y in t)) for t in tris]
    direct, onward, outside, miss = [], [], [], []
    for k, ((_, _, (x, y)), h) in enumerate(zip(ray_points(), instance_hits(blases, instances)[2])):
        if h is AMBIGUOUS:
            raise ValueError(f"ray {k} on an edge")
        if h is MISS:
            miss.append(k)
        elif h[1][0] == front:
            direct.append(k)
        elif any(ref.inside(t, (x, y)) != 0 for t in tris):
            raise ValueError(f"ray {k} hits instance {front} behind its closest hit")
        elif any(x0 < x < x1 and y0 < y < y1 for x0, y0, x1, y1 in boxes):
            onward.append(k)
        else:
            outside.append(k)
    return direct, onward, outside, miss


def instance_case(c, blases, instances, kernel=KS_RT_INST, copies=1, group=(8, 8, 1)):
    """Traces KS_RT_INST's grid (`copies` grids along z with KS_RT_INST_COPIES) through the instances and checks
    instance_id, geometry_id, primitive_id and distance of every ray against instance_hits()."""
    kp, tlas, ids_b, dist_b = instance_scene(c, kernel, blases, instances, copies)
    c.commit(wire.cs_begin(), wire.cs_pipeline(kp), wire.cs_as(tlas, 0), wire.cs_buffer(1, ids_b),
             wire.cs_buffer(2, dist_b), wire.dispatch_threads((GRID, GRID, copies), group), wire.cs_end())
    ids, dists, _ = instance_hits(blases, instances)
    check_words(c, "ids", ids_b, ids * copies, row=3 * GRID)
    check_words(c, "distance", dist_b, dists * copies, wire.FLOAT)
    return c


def saw_instances(decoys):
    """`decoys` front instances at z = 1, 2, ... then one back instance behind them all."""
    return ([(0, translate(*SAW_FRONT, 1 + k)) for k in range(decoys)]
            + [(0, translate(*SAW_BACK, decoys + 1))])


def rt_overlap_continue():
    c = Case("modern_rt_overlap_continue", "modern",
             "2 instances of one primitive structure (SAW: 3 triangles, each covering half its box) whose instance "
             "boxes both contain every ray: instance 0 at (0, 0, 2), instance 1 at (0, -8, 4). 128 rays hit "
             "instance 0 directly (control); the other 128 enter instance 0's box and one of its triangle boxes, "
             "miss its triangles, and must go on to hit instance 1 at distance 4 (on g15s such rays returned a miss). "
             "Checks instance_id, geometry_id, primitive_id and distance per ray")
    instances = [(0, translate(*SAW_FRONT, 2)), (0, translate(*SAW_BACK, 4))]
    direct, onward, outside, miss = overlap_rays([SAW], instances)
    if (len(direct), len(onward), len(outside), len(miss)) != (128, 128, 0, 0):
        raise ValueError("SAW must split the grid into 128 direct and 128 onward rays")
    return instance_case(c, [SAW], instances)


def rt_overlap_measured():
    c = Case("modern_rt_overlap_measured", "modern",
             "rt_instances' BLAS A with only its instances 0 (at (1, 1, 3)) and 1 (at (7, 2, 5)), same rays: rays "
             "(8, 2), (8, 3) and (8, 4) enter a triangle box of instance 0, miss it and must hit instance 1 (ids "
             "(1, 0, 0), distance 5; g15s returned a miss for them at an earlier import); rays (7, 6), (8, 6), "
             "(8, 7) and (8, 8) enter instance 0's box but none of its triangle boxes and hit instance 1 (exact on "
             "g15s); the rest hit instance 0, hit instance 1 outside instance 0's box, or miss")
    instances = RT_INSTANCES[:2]
    direct, onward, outside, miss = overlap_rays([RT_BLAS_A], instances)
    if (not {16 * j + 8 for j in (2, 3, 4)} <= set(onward) or not {16 * j + i for i, j in MEASURED_EXACT} <= set(outside)
            or not direct or not miss):
        raise ValueError("the measured rays must go on from instance 0 to instance 1")
    return instance_case(c, [RT_BLAS_A], instances)


# Rays of rt_instances that hit instance 1 inside instance 0's box without entering one of its triangle boxes.
MEASURED_EXACT = [(7, 6), (8, 6), (8, 7), (8, 8)]


def rt_overlap_stack(depth):
    """depth - 1 front instances stacked at z = 1 .. depth - 1, the back instance at z = depth."""
    def make():
        c = Case(f"modern_rt_overlap_stack{depth}", "modern",
                 f"{depth} instances of SAW whose boxes all contain every ray: {depth - 1} front instances at "
                 f"z = 1..{depth - 1} and one back instance (id {depth - 1}) at z = {depth}. 128 rays cross all "
                 f"{depth} instance boxes, enter a triangle box of each front instance and miss it, and hit only "
                 f"the last instance at distance {depth}: how far traversal goes on past missed instances (the GEN1 "
                 "stack holds 0x70 entries per lane). The other 128 hit instance 0 at distance 1. Checks "
                 "instance_id, geometry_id, primitive_id and distance per ray")
        instances = saw_instances(depth - 1)
        direct, onward, outside, miss = overlap_rays([SAW], instances)
        if (len(direct), len(onward), len(outside), len(miss)) != (128, 128, 0, 0):
            raise ValueError("SAW must split the grid into 128 direct and 128 onward rays")
        return instance_case(c, [SAW], instances)
    make.__name__ = f"rt_overlap_stack{depth}"
    return make


KS_RT_INST_COPIES = RAY_HEAD + """
// KS_RT_INST over grid z copies of the 16 x 16 ray grid: copy z writes slice z of ids and dist.
kernel void @FN@(instance_acceleration_structure as [[buffer(0)]], device uint *ids [[buffer(1)]],
                 device float *dist [[buffer(2)]], uint3 i [[thread_position_in_grid]]) {
    ray r(float3(float(i.x) + 0.5f, float(i.y) + 0.5f, 0.0f), float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
    uint k = (i.z * 16 + i.y) * 16 + i.x;
    intersector<triangle_data, instancing> it;
    auto h = it.intersect(r, as, 0xffu);
    bool hit = h.type == intersection_type::triangle;
    ids[3 * k + 0] = hit ? h.instance_id : 0xffffffffu;
    ids[3 * k + 1] = hit ? h.geometry_id : 0xffffffffu;
    ids[3 * k + 2] = hit ? h.primitive_id : 0xffffffffu;
    dist[k] = hit ? h.distance : -1.0f;
}
"""


def rt_instances_groups(groups):
    """rt_instances' scene traced by `groups` threadgroups of 16 x 16 threads, each a whole copy of the ray grid."""
    def make():
        c = Case(f"modern_rt_instances_tg{groups}", "modern",
                 f"rt_instances' scene and rays dispatched as {groups} threadgroup{'s' if groups > 1 else ''} of "
                 f"16 x 16 threads (dispatchThreads ({GRID}, {GRID}, {groups}), threadsPerThreadgroup (16, 16, 1)): "
                 "threadgroup z traces the whole 16 x 16 ray grid into slice z, and every slice must match "
                 "rt_instances' hits. Separates a dispatch that ends early (slot exhaustion at many threadgroups) "
                 "from a traversal miss (seen at any size)")
        return instance_case(c, (RT_BLAS_A, RT_BLAS_B), RT_INSTANCES, KS_RT_INST_COPIES, groups, (GRID, GRID, 1))
    make.__name__ = f"rt_instances_tg{groups}"
    return make


RT_OVERLAP_CASES = ([rt_overlap_continue, rt_overlap_measured] + [rt_overlap_stack(d) for d in range(3, 9)]
                    + [rt_instances_groups(n) for n in (1, 16, 256)])


KS_RT_BOX = RAY_HEAD + """
kernel void @FN@(primitive_acceleration_structure as [[buffer(0)]], intersection_function_table<> ift [[buffer(1)]],
                 device uint *ids [[buffer(2)]], device float *dist [[buffer(3)]],
                 uint2 i [[thread_position_in_grid]]) {""" + RAY_SETUP + """
    intersector<> it;
    auto h = it.intersect(r, as, ift);
    bool hit = h.type == intersection_type::bounding_box;
    ids[2 * k + 0] = hit ? h.geometry_id : 0xffffffffu;
    ids[2 * k + 1] = hit ? h.primitive_id : 0xffffffffu;
    dist[k] = hit ? h.distance : -1.0f;
}
"""
IS_HEAD = RAY_HEAD + """
struct BoxHit { bool accept [[accept_intersection]]; float distance [[distance]]; };
"""
IS_DISC = IS_HEAD + """
// Discs (cx, cy, z, r^2) facing -z: accept when the origin lies strictly inside the disc.
[[intersection(bounding_box)]] BoxHit @FN@(float3 o [[origin]], float3 d [[direction]], float tmin [[min_distance]],
                                           float tmax [[max_distance]], uint prim [[primitive_id]],
                                           const device float4 *discs [[buffer(0)]]) {
    float4 s = discs[prim];
    float2 q = o.xy - s.xy;
    float t = (s.z - o.z) / d.z;
    BoxHit h; h.accept = dot(q, q) < s.w && t >= tmin && t <= tmax; h.distance = t; return h;
}
"""
IS_SLAB = IS_HEAD + """
// Boxes (x0, y0, x1, y1) at the plane z = zs[prim]: accept when the origin lies inside [x0, x1) x [y0, y1).
[[intersection(bounding_box)]] BoxHit @FN@(float3 o [[origin]], float3 d [[direction]], float tmin [[min_distance]],
                                           float tmax [[max_distance]], uint prim [[primitive_id]],
                                           const device float4 *boxes [[buffer(1)]],
                                           const device float *zs [[buffer(2)]]) {
    float4 b = boxes[prim];
    float t = (zs[prim] - o.z) / d.z;
    BoxHit h; h.accept = all(o.xy >= b.xy) && all(o.xy < b.zw) && t >= tmin && t <= tmax; h.distance = t; return h;
}
"""


def rt_custom_intersection():
    c = Case("modern_rt_custom_intersection", "modern",
             "bounding-box geometry with custom intersection functions from an intersection function table: geometry "
             "0 (table slot 0) = 3 discs tested exactly in the function, geometry 1 (slot 1) = a slab box behind "
             "and in front of them; checks geometry_id, primitive_id and the distance each function reports")
    discs = [(4, 4, 3, 10), (11, 5, 5, 8), (7, 11, 2, 13)]        # centre x, y, plane z, radius^2 (integers)
    slabs = [((0, 6, 16, 16), 4)]                                  # [x0, x1) x [y0, y1) at plane z
    k_fn = c.function(KS_RT_BOX, "kernel")
    is_disc = c.function(IS_DISC, "intersection", wire_ok=True)
    is_slab = c.function(IS_SLAB, "intersection", wire_ok=True)
    kp = c.compute_pipeline_linked(k_fn, [is_disc, is_slab])

    def aabb(x0, y0, z0, x1, y1, z1):
        return f32(x0, y0, z0, x1, y1, z1)       # MTLAxisAlignedBoundingBox: packed_float3 min, max
    disc_boxes = b"".join(aabb(x - 4, y - 4, z, x + 4, y + 4, z + 1) for x, y, z, _ in discs)
    slab_boxes = b"".join(aabb(x0, y0, z, x1, y1, z + 1) for (x0, y0, x1, y1), z in slabs)
    disc_aabb_b = c.buffer(disc_boxes)
    slab_aabb_b = c.buffer(slab_boxes)
    disc_data = c.buffer(float4s(discs))
    slab_data = c.buffer(float4s([b for b, _ in slabs]))
    slab_z = c.buffer(f32s([z for _, z in slabs]))
    ids_b = c.buffer(sentinel(2 * GRID * GRID))
    dist_b = c.buffer(sentinel(GRID * GRID))
    # newIntersectionFunctionTableWithDescriptor (functionCount 2) on the linked pipeline: slot 0 = the disc function
    # (its discs at table buffer 0), slot 1 = the slab function (boxes at 1, plane z at 2).
    table = c.intersection_table(kp, [is_disc, is_slab], [(0, disc_data, 0), (1, slab_data, 0), (2, slab_z, 0)])
    # MTLPrimitiveAccelerationStructureDescriptor: two opaque bounding-box geometries (MTLAxisAlignedBoundingBox,
    # stride 24) with intersectionFunctionTableOffset 0 and 1, built in their own command buffer.
    accel = c.accel(RT_AS_BYTES)
    scratch = c.buffer(length=RT_SCRATCH_BYTES)
    desc = wire.desc_boxes([wire.box_geometry(disc_aabb_b, len(discs), ift_offset=0),
                            wire.box_geometry(slab_aabb_b, len(slabs), ift_offset=1)])
    c.commit(wire.as_begin(), wire.as_build(accel, scratch, 0, desc), wire.as_end())
    # setAccelerationStructure(atBufferIndex 0), setIntersectionFunctionTable(atBufferIndex 1); the table's buffers
    # are reached only through it: useResource(read) each.
    c.commit(wire.cs_begin(), wire.cs_pipeline(kp), wire.cs_as(accel, 0), wire.cs_ift(table, 1),
             wire.cs_buffer(2, ids_b), wire.cs_buffer(3, dist_b),
             *[wire.cs_use(b) for b in (disc_data, slab_data, slab_z)],
             wire.dispatch_threads((GRID, GRID, 1), (8, 8, 1)), wire.cs_end())

    def disc_pred(cx, cy, r2):
        return lambda p: int((p[0] - cx) ** 2 + (p[1] - cy) ** 2 < r2)   # never equal: lhs has fraction .5

    def slab_pred(x0, y0, x1, y1):
        return lambda p: int(x0 <= p[0] < x1 and y0 <= p[1] < y1)
    cands = [(disc_pred(x, y, r2), Fr(z), (0, p, z)) for p, (x, y, z, r2) in enumerate(discs)]
    cands += [(slab_pred(*b), Fr(z), (1, p, z)) for p, (b, z) in enumerate(slabs)]
    ids, dists = [], []
    for _, _, pt in ray_points():
        h = closest(cands, pt)
        if h is MISS:
            ids += [MISS, MISS]
            dists.append(-1.0)
        else:
            g, p, d = h[1]
            ids += [g, p]
            dists.append(float(d))
    check_words(c, "ids", ids_b, ids, row=2 * GRID)
    check_words(c, "distance", dist_b, dists, wire.FLOAT)
    return c


KS_RT_OPAQUE = RAY_HEAD + """
// Five queries per ray; ids = instance_id * 16 + primitive_id or ~0 on a miss.
kernel void @FN@(instance_acceleration_structure as [[buffer(0)]],
                 intersection_function_table<triangle_data, instancing> ift [[buffer(1)]],
                 device uint *ids [[buffer(2)]], device float *dist [[buffer(3)]], device uint *anyhit [[buffer(4)]],
                 uint2 i [[thread_position_in_grid]]) {""" + RAY_SETUP + """
    intersector<triangle_data, instancing> it;
    const uint masks[4] = {0xffu, 0x1u, 0xffu, 0xffu};
    const forced_opacity force[4] = {forced_opacity::none, forced_opacity::none, forced_opacity::opaque,
                                     forced_opacity::non_opaque};
    for (uint q = 0; q < 4; q++) {
        it.force_opacity(force[q]);
        auto h = it.intersect(r, as, masks[q], ift);
        bool hit = h.type == intersection_type::triangle;
        ids[q * 256 + k] = hit ? h.instance_id * 16 + h.primitive_id : 0xffffffffu;
        dist[q * 256 + k] = hit ? h.distance : -1.0f;
    }
    it.force_opacity(forced_opacity::none);
    it.accept_any_intersection(true);
    anyhit[k] = it.intersect(r, as, 0x2u, ift).type == intersection_type::triangle ? 1u : 0u;
}
"""
IS_ALPHA = RAY_HEAD + """
// Any-hit style filter: rejects primitive 0 of every instance except instance 1.
[[intersection(triangle, triangle_data, instancing)]] bool @FN@(uint prim [[primitive_id]],
                                                                uint inst [[instance_id]]) {
    return !(prim == 0 && inst != 1);
}
"""


def rt_opaque_anyhit_mask():
    c = Case("modern_rt_opaque_anyhit_mask", "modern",
             "triangle intersection function as an any-hit filter on non-opaque geometry: skipped for an opaque "
             "geometry and an Opaque instance, honoured for forced_opacity::non_opaque, ignored for "
             "forced_opacity::opaque; instance masks against ray masks; accept_any_intersection hit/miss")
    # BLAS T (opaque = NO): prim 0 at z = 2, prim 1 at z = 4, same footprint. BLAS O (opaque = YES): prim 0 at z = 1.
    foot = [(0, 0), (8, 0), (4, 8)]      # slopes 0 and +-2: no ray origin lies on an edge
    blas_t = [[(x, y, 2) for x, y in foot], [(x, y, 4) for x, y in foot]]
    blas_o = [[(x, y, 1) for x, y in foot]]
    # (BLAS index, translation, mask, options)
    instances = [(0, (0, 0, 0), 0x1, 0), (0, (8, 0, 0), 0x2, 0), (1, (0, 8, 0), 0x1, 0),
                 (0, (8, 8, 0), 0x4, INSTANCE_OPAQUE)]
    k_fn = c.function(KS_RT_OPAQUE, "kernel")
    is_fn = c.function(IS_ALPHA, "intersection", wire_ok=True)
    kp = c.compute_pipeline_linked(k_fn, [is_fn])
    vb_t = c.buffer(packed_float3s([v for t in blas_t for v in t]))
    vb_o = c.buffer(packed_float3s([v for t in blas_o for v in t]))
    inst_b = c.buffer(b"".join(instance_desc(translate(*tr), opt, mask, 0, a) for a, tr, mask, opt in instances))
    ids_b = c.buffer(sentinel(4 * GRID * GRID))
    dist_b = c.buffer(sentinel(4 * GRID * GRID))
    any_b = c.buffer(sentinel(GRID * GRID))
    from cases.modern_rt import build
    table = c.intersection_table(kp, [is_fn])
    handles = [build(c, buf, wire.desc_triangles(buf, count, opaque=opaque))[0]
               for buf, count, opaque in ((vb_t, 2, False), (vb_o, 1, True))]
    tlas, _ = build(c, inst_b, wire.desc_instances(inst_b, len(instances), handles))
    c.commit(wire.cs_begin(), wire.cs_pipeline(kp), wire.cs_as(tlas, 0), wire.cs_ift(table, 1),
             wire.cs_buffer(2, ids_b), wire.cs_buffer(3, dist_b), wire.cs_buffer(4, any_b),
             wire.dispatch_threads((GRID, GRID, 1), (8, 8, 1)), wire.cs_end())
    blases = (blas_t, blas_o)
    geom_opaque = (False, True)

    def query(ray_mask, force):
        """Closest accepted hit per ray: force is None, 'opaque' or 'non_opaque'."""
        out = []
        for _, _, pt in ray_points():
            cands = []
            for inst, (a, tr, mask, opt) in enumerate(instances):
                if not (mask & ray_mask):
                    continue
                for pid, t in enumerate(blases[a]):
                    if force == "opaque":
                        opaque = True
                    elif force == "non_opaque":
                        opaque = False
                    elif opt & INSTANCE_OPAQUE:
                        opaque = True
                    else:
                        opaque = geom_opaque[a]
                    if not opaque and pid == 0 and inst != 1:
                        continue                    # the intersection function rejects it
                    tri = [(x + tr[0], y + tr[1]) for x, y, _ in t]
                    cands.append((tri, Fr(t[0][2] + tr[2]), (inst * 16 + pid, t[0][2] + tr[2])))
            h = closest(cands, pt)
            if h is AMBIGUOUS:
                raise ValueError("ray on an edge: the footprint should avoid this")
            out.append((MISS, -1.0) if h is MISS else (h[1][0], float(h[1][1])))
        return out
    ids, dists = [], []
    for mask, force in ((0xFF, None), (0x1, None), (0xFF, "opaque"), (0xFF, "non_opaque")):
        res = query(mask, force)
        ids += [r[0] for r in res]
        dists += [r[1] for r in res]
    # accept_any_intersection with ray mask 0x2: only instance 1 (accepts both primitives) can be hit.
    anyhit = [0 if r[0] == MISS else 1 for r in query(0x2, None)]
    check_words(c, "ids", ids_b, ids)
    check_words(c, "distance", dist_b, dists, wire.FLOAT)
    check_words(c, "any_hit", any_b, anyhit)
    return c


# ---------------------------------------------------------------------------------------------------------------
# Metal 4

KS_GATHER = """
kernel void @FN@(device float4 *out [[buffer(0)]], constant float4 *pal [[buffer(1)]], constant uint *perm [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) { out[i] = pal[perm[i]]; }
"""

MTL4_SETUP = ["device.newMTL4CommandQueue", "device.newCommandAllocator", "device.newCommandBuffer",
              "device.newSharedEvent (completion)"]


def mtl4_residency(c, resources):
    c.requires("MTL4 residency sets",
               calls=["device.newResidencySetWithDescriptor(initialCapacity %d)" % len(resources)]
               + [f"residencySet.addAllocation({r})" for r in resources]
               + ["residencySet.commit", "queue.addResidencySet(residencySet)"])


def mtl4_commit(c):
    c.requires("MTL4 command buffers: commit",
               calls=["commandBuffer.endCommandBuffer", "queue.commit(&commandBuffer, count 1)",
                      "queue.signalEvent(event, 1)", "event.waitUntilSignaledValue(1, timeout)"])


def mtl4_compute_render():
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
    pal = c.buffer(float4s(PALETTE))
    perm_b = c.buffer(u32s(perm))
    out = c.buffer(sentinel(16))
    mtl4_script(c, {"vs": vs, "fs": fs, "ks": ks}, compute=[{"compute_function_descriptor": "ks"}],
                render=[{"vertex_function_descriptor": "vs", "fragment_function_descriptor": "fs",
                         "color_attachments": [{"pixel_format": FMT}]}])
    c.requires("MTL4 command queues, allocators and command buffers",
               calls=MTL4_SETUP + ["commandBuffer.beginCommandBufferWithAllocator(allocator)"])
    mtl4_residency(c, [pos, pal, perm_b, out, t])
    c.requires("MTL4 argument tables",
               calls=["device.newArgumentTableWithDescriptor(maxBufferBindCount 3) x3 (compute, vertex, fragment)"])
    c.requires("MTL4 compute encoder",
               calls=["commandBuffer.computeCommandEncoder", f"setComputePipelineState(cps {cp})",
                      f"computeTable.setAddress({out}.gpuAddress, 0)", f"computeTable.setAddress({pal}.gpuAddress, 1)",
                      f"computeTable.setAddress({perm_b}.gpuAddress, 2)", "setArgumentTable(computeTable)",
                      "dispatchThreads((4,1,1), threadsPerThreadgroup (4,1,1))", "endEncoding"])
    c.requires("MTL4 render encoder",
               render_pass={"class": "MTL4RenderPassDescriptor", "colorAttachments[0]": {
                   "texture": t, "loadAction": "Clear", "clearColor": list(CLEAR), "storeAction": "Store"}},
               calls=["commandBuffer.renderCommandEncoderWithDescriptor(rpd)",
                      "barrierAfterQueueStages(MTLStageDispatch, beforeStages MTLStageVertex | MTLStageFragment, "
                      "visibilityOptions MTL4VisibilityOptionDevice)",
                      f"setRenderPipelineState(rps {rp})", f"vertexTable.setAddress({pos}.gpuAddress, 0)",
                      "setArgumentTable(vertexTable, stages MTLRenderStageVertex)",
                      "setArgumentTable(fragmentTable, stages MTLRenderStageFragment)"]
               + [x for k in range(4) for x in (f"fragmentTable.setAddress({out}.gpuAddress + {16 * k}, 0)",
                                                 f"drawPrimitives(Triangle, vertexStart {6 * k}, vertexCount 6)")]
               + ["endEncoding"])
    mtl4_commit(c)
    colors = [PALETTE[p] for p in perm]
    c.check_buffer("gathered", out, 0, float4s(colors), wire.spec(wire.FLOAT, 4, 4, 4))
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
    mtl4_script(c, {"vs": vs, "fs": fs, "fs_inv": fs_inv, "ka": ka, "kb": kb},
                compute=[{"compute_function_descriptor": "ka"}, {"compute_function_descriptor": "kb"}],
                render=[{"vertex_function_descriptor": "vs", "fragment_function_descriptor": f,
                         "color_attachments": [{"pixel_format": FMT}]} for f in ("fs", "fs_inv")])
    c.requires("MTL4 command queues, allocators and command buffers",
               calls=MTL4_SETUP + ["commandBuffer.beginCommandBufferWithAllocator(allocator)"])
    mtl4_residency(c, [pos, cols, a, b, ta, tb])
    c.requires("MTL4 argument tables",
               calls=["device.newArgumentTableWithDescriptor(maxBufferBindCount 2, maxTextureBindCount 1)"])
    c.requires("MTL4 compute encoder",
               calls=["commandBuffer.computeCommandEncoder", f"setComputePipelineState(cps {cpa})",
                      f"table.setAddress({a}.gpuAddress, 0)", "setArgumentTable(table)",
                      "dispatchThreads((64,1,1), threadsPerThreadgroup (16,1,1))",
                      "barrierAfterEncoderStages(MTLStageDispatch, beforeEncoderStages MTLStageDispatch, "
                      "visibilityOptions MTL4VisibilityOptionDevice)",
                      f"setComputePipelineState(cps {cpb})", f"table.setAddress({b}.gpuAddress, 1)",
                      "dispatchThreads((64,1,1), threadsPerThreadgroup (16,1,1))", "endEncoding"])
    c.requires("MTL4 render encoder",
               passes=[{"colorAttachments[0]": {"texture": ta, "loadAction": "Clear", "clearColor": list(CLEAR),
                                                "storeAction": "Store"},
                        "calls": [f"setRenderPipelineState(rps {rp_draw})",
                                  f"vertexTable.setAddress({pos}.gpuAddress, 0)",
                                  f"fragmentTable.setAddress({cols}.gpuAddress, 0)",
                                  "drawPrimitives(Triangle, 0, 6)",
                                  f"fragmentTable.setAddress({cols}.gpuAddress + 256, 0)",
                                  "drawPrimitives(Triangle, 6, 6)", "endEncoding"]},
                       {"colorAttachments[0]": {"texture": tb, "loadAction": "DontCare", "storeAction": "Store"},
                        "calls": ["barrierAfterQueueStages(MTLStageFragment, beforeStages MTLStageFragment, "
                                  "visibilityOptions MTL4VisibilityOptionDevice)",
                                  f"setRenderPipelineState(rps {rp_inv})",
                                  f"fragmentTable.setTexture({ta}.gpuResourceID, 0)",
                                  "drawPrimitives(Triangle, 12, 6)", "endEncoding"]}])
    mtl4_commit(c)
    check_words(c, "consumer", b, [(3 * (63 - i) + 1) * 2 for i in range(64)], row=64)
    img_a = Image(c.w, c.h, CLEAR)
    for r, col in rects:
        ref.fill_rect(img_a, *r, col)
    c.check("pass1", ta, FMT, img_a)
    c.check("pass2", tb, FMT, img_a.map(lambda p: (1.0 - p[0], 1.0 - p[1], 1.0 - p[2], 1.0)))
    return c


KS_EXTERN = """
[[visible]] int scale_op(int x);
kernel void @FN@(device int *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = scale_op(int(i)); }
"""
VIS_SCALE = """
[[visible]] int scale_op(int x) { return x * 3 - 7; }
"""


def mtl4_compiler():
    c = Case("modern_mtl4_compiler", "modern",
             "MTL4Compiler with MTL4LibraryFunctionDescriptors: a compute pipeline whose kernel calls an extern "
             "[[visible]] function resolved by staticLinkingDescriptor.privateFunctionDescriptors, and a render "
             "pipeline from vertex/fragment function descriptors; both encoded in an MTL4 command buffer")
    t = c.texture(FMT)
    op = c.function(VIS_SCALE.replace("scale_op", "@FN@"), "visible")
    name_op = fname(c, op)          # the kernel declares the visible function by its renamed entry-point name
    ks = c.function(KS_EXTERN.replace("scale_op", name_op), "kernel")
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    c.apple("compute", compute_function=ks, linked_functions={"private_functions": [op]})
    c.apple("render", vertex_function=vs, fragment_function=fs, color_attachments=[{"pixel_format": FMT}])
    mtl4_script(c, {"ks": ks, "op": op, "vs": vs, "fs": fs},
                compute=[{"compute_function_descriptor": "ks",
                          "static_linking_descriptor": {"private_function_descriptors": ["op"]}}],
                render=[{"vertex_function_descriptor": "vs", "fragment_function_descriptor": "fs",
                         "color_attachments": [{"pixel_format": FMT}]}])
    rect = (12, 20, 52, 44)
    pos = c.buffer(C.clip_positions(ref.rect_tris(*rect), c.w, c.h))
    col = c.buffer(float4s([PALETTE[8]]))
    out = c.buffer(sentinel(32))
    c.requires("MTL4Compiler pipelines",
               calls=["device.newCompilerWithDescriptor(MTL4CompilerDescriptor)",
                      "compiler.newComputePipelineStateWithDescriptor(MTL4ComputePipelineDescriptor{"
                      f"computeFunctionDescriptor = MTL4LibraryFunctionDescriptor(name {fname(c, ks)}, library), "
                      "staticLinkingDescriptor.privateFunctionDescriptors = [MTL4LibraryFunctionDescriptor(name "
                      f"{name_op}, library)]}}, compilerTaskOptions nil)",
                      "compiler.newRenderPipelineStateWithDescriptor(MTL4RenderPipelineDescriptor{"
                      f"vertexFunctionDescriptor = {fname(c, vs)}, fragmentFunctionDescriptor = {fname(c, fs)}, "
                      f"colorAttachments[0].pixelFormat = {FMT}}}, compilerTaskOptions nil)"])
    c.requires("MTL4 command queues, allocators and command buffers",
               calls=MTL4_SETUP + ["commandBuffer.beginCommandBufferWithAllocator(allocator)"])
    mtl4_residency(c, [pos, col, out, t])
    c.requires("MTL4 compute encoder",
               calls=["commandBuffer.computeCommandEncoder", "setComputePipelineState(mtl4 compute pipeline)",
                      f"table.setAddress({out}.gpuAddress, 0)", "setArgumentTable(table)",
                      "dispatchThreads((32,1,1), threadsPerThreadgroup (32,1,1))", "endEncoding"])
    c.requires("MTL4 render encoder",
               render_pass={"colorAttachments[0]": {"texture": t, "loadAction": "Clear",
                                                    "clearColor": list(CLEAR), "storeAction": "Store"}},
               calls=["setRenderPipelineState(mtl4 render pipeline)", f"vertexTable.setAddress({pos}.gpuAddress, 0)",
                      f"fragmentTable.setAddress({col}.gpuAddress, 0)", "drawPrimitives(Triangle, 0, 6)",
                      "endEncoding"])
    mtl4_commit(c)
    c.check_buffer("linked", out, 0, b"".join(pack("<i", i * 3 - 7) for i in range(32)),
                   wire.spec(wire.SIGNED, 4, 4, 32))
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, *rect, PALETTE[8])
    c.check("color", t, FMT, img)
    return c


MODERN_CASES = [mesh_multi_tri, object_payload_amplify, mesh_primitive_cull, mesh_records_aligned_total,
                mesh_multi_threadgroup,
                mesh_fragment_attrs, mesh_indirect, mesh_large_grid, mesh_grid_one_launch,
                mesh_grid_past_one_launch, mesh_grid_1024x1023, mesh_grid_1025x1023, mesh_texture, rt_primitive_triangles, rt_instances, rt_custom_intersection,
                rt_opaque_anyhit_mask, *RT_OVERLAP_CASES, mtl4_compute_render, mtl4_barriers, mtl4_compiler]

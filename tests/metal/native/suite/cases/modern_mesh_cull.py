"""Mesh shapes: [[primitive_culled]] culling every primitive, culling the odd primitives of each threadgroup in a grid
of mesh threadgroups (the per-threadgroup primitive records with culling), and culling after an object stage; and
textures in mesh functions, sampled through a constexpr sampler (no bound sampler) at a sparse slot, and beside a
fragment function that samples its own texture.

Each cull flag comes from a buffer (a bit per primitive), so the compiler cannot fold the culling away. Every image
is exact (BGRA8Unorm 64x64, pixel centres off every edge or decided by the fill rule as ref.fill_tri decides it)."""
from cases.common import *  # noqa: F401,F403
import case as C
from cases.modern_geometry import FMT, FS_PRIM, OS_AMPLIFY, PAYLOAD, clip_rect, fname, mesh_case
import ref
import wire


def colours(n):
    """n distinct colours whose channels are exact unorm8 values."""
    return [((40 + 6 * i) / 255, (250 - 7 * i) / 255, (i * 53 % 256) / 255, 1.0) for i in range(n)]


def rect_tris(x0, y0, x1, y1):
    """The two triangles a cull mesh makes of a rectangle: even (top left, top right, bottom left) and odd (top right,
    bottom right, bottom left)."""
    return [[(x0, y0), (x1, y0), (x0, y1)], [(x1, y0), (x1, y1), (x0, y1)]]


# 1. every primitive culled ---------------------------------------------------------------------------------------

MS_CULL_ALL = """
struct V { float4 pos [[position]]; };
struct P { float4 color; bool culled [[primitive_culled]]; };
using M = mesh<V, P, 8, 4, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *rects [[buffer(0)]],
                   constant float4 *col [[buffer(1)]], constant uint &cull [[buffer(2)]]) {
    float4 r = rects[t / 4];
    uint c = t & 3;
    V v; v.pos = float4((c & 1) ? r.z : r.x, (c & 2) ? r.w : r.y, 0.0, 1.0); m.set_vertex(t, v);
    if (t < 4) {
        uint b = (t / 2) * 4;
        uint3 tri = (t & 1) ? uint3(b + 1, b + 3, b + 2) : uint3(b, b + 1, b + 2);
        P p; p.color = col[t]; p.culled = ((cull >> t) & 1u) != 0u; m.set_primitive(t, p);
        m.set_index(3 * t, tri.x); m.set_index(3 * t + 1, tri.y); m.set_index(3 * t + 2, tri.z);
    }
    if (t == 0) m.set_primitive_count(4);
}
"""


def mesh_cull_all():
    c = Case("modern_mesh_cull_all", "modern",
             "[[primitive_culled]] on every primitive: one mesh threadgroup of 8 threads emits 2 rectangles of 2 "
             "triangles (set_primitive_count(4)), each culled by its bit of a buffer mask 0xF: only the clear colour")
    rects = [(8, 8, 56, 28), (8, 36, 56, 56)]
    ms = c.function(MS_CULL_ALL, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    rect_b = c.buffer(b"".join(clip_rect(*r) for r in rects))
    col_b = c.buffer(float4s(PALETTE[:4]))
    cull_b = c.buffer(u32(0xF))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=8)
    mesh_case(c, dict(buffer_rects=rect_b, buffer_col=col_b, buffer_cull=cull_b),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(rects, offset 0, index 0)",
               "setMeshBuffer(col, offset 0, index 1)", "setMeshBuffer(cull, offset 0, index 2)",
               "drawMeshThreadgroups(threadgroupsPerGrid (1,1,1), threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (8,1,1))", "endEncoding"],
              Image(c.w, c.h, CLEAR), {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                                       "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 8})
    return c


# 2. odd primitives culled in a grid of mesh threadgroups ---------------------------------------------------------

MS_CULL_GRID = """
struct V { float4 pos [[position]]; };
struct P { float4 color; bool culled [[primitive_culled]]; };
using M = mesh<V, P, 16, 8, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                   constant float4 *col [[buffer(0)]], constant uint &cull [[buffer(1)]]) {
    uint k = t / 4, c = t & 3;                       // corner c of rectangle k in column g
    float x0 = float(g * 16 + 2), x1 = float(g * 16 + 14);
    float y0 = float(k * 16 + 2), y1 = float(k * 16 + 14);
    V v; v.pos = float4(((c & 1) ? x1 : x0) / 32.0 - 1.0, 1.0 - ((c & 2) ? y1 : y0) / 32.0, 0.0, 1.0);
    m.set_vertex(t, v);
    if (t < 8) {
        uint b = (t / 2) * 4;
        uint3 tri = (t & 1) ? uint3(b + 1, b + 3, b + 2) : uint3(b, b + 1, b + 2);
        P p; p.color = col[g * 8 + t]; p.culled = ((cull >> t) & 1u) != 0u; m.set_primitive(t, p);
        m.set_index(3 * t, tri.x); m.set_index(3 * t + 1, tri.y); m.set_index(3 * t + 2, tri.z);
    }
    if (t == 0) m.set_primitive_count(8);
}
"""


def mesh_cull_odd_multi_tg():
    c = Case("modern_mesh_cull_odd_multi_tg", "modern",
             "[[primitive_culled]] across mesh threadgroups: a 4 x 1 grid of 16-thread threadgroups, each a column "
             "of 4 rectangles of 2 triangles (8 primitives a threadgroup) with colour [threadgroup * 8 + t]; a buffer "
             "mask 0xAA culls every odd primitive, so each rectangle keeps its top-left triangle")
    cols = colours(32)
    ms = c.function(MS_CULL_GRID, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    col_b = c.buffer(float4s(cols))
    cull_b = c.buffer(u32(0xAA))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=16)
    img = Image(c.w, c.h, CLEAR)
    for g in range(4):
        for k in range(4):
            tri = rect_tris(g * 16 + 2, k * 16 + 2, g * 16 + 14, k * 16 + 14)[0]
            ref.fill_tri(img, tri, cols[g * 8 + 2 * k])
    mesh_case(c, dict(buffer_col=col_b, buffer_cull=cull_b),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(col, offset 0, index 0)",
               "setMeshBuffer(cull, offset 0, index 1)",
               "drawMeshThreadgroups(threadgroupsPerGrid (4,1,1), threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (16,1,1))", "endEncoding"],
              img, {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 16})
    return c


# 3. culling after an object stage --------------------------------------------------------------------------------

MS_PAYLOAD_RECT_CULL = PAYLOAD + """
struct V { float4 pos [[position]]; };
struct P { float4 color; bool culled [[primitive_culled]]; };
using M = mesh<V, P, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, const object_data Payload &pl [[payload]], uint t [[thread_index_in_threadgroup]],
                   uint g [[threadgroup_position_in_grid]], constant float4 *rects [[buffer(0)]],
                   constant uint &cull [[buffer(1)]]) {
    float4 r = rects[pl.first + g];          // clip-space x0, y0, x1, y1
    if (t < 4) { V v; v.pos = float4((t & 1) ? r.z : r.x, (t & 2) ? r.w : r.y, 0.0, 1.0); m.set_vertex(t, v); }
    if (t < 2) {
        P p; p.color = pl.color[g]; p.culled = ((cull >> t) & 1u) != 0u; m.set_primitive(t, p);
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
    }
    if (t == 0) m.set_primitive_count(2);
}
"""


def object_cull():
    c = Case("modern_object_cull", "modern",
             "[[primitive_culled]] after an object stage: modern_object_payload_amplify's object (3 object "
             "threadgroups launch 3, 0 and 2 mesh threadgroups, colours through the payload) with a mesh that culls "
             "primitive 1 of each rectangle (buffer mask 0x2), so each rectangle keeps triangle (v0, v1, v2)")
    rects = [(4, 4, 20, 20), (24, 4, 40, 20), (44, 4, 60, 20), (4, 24, 60, 40), (4, 44, 28, 60), (36, 44, 60, 60)]
    cfg = [(3, 0, 0, 0), (0, 4, 3, 0), (2, 8, 4, 0)]
    os_ = c.function(OS_AMPLIFY, "object")
    ms = c.function(MS_PAYLOAD_RECT_CULL, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    cfg_b = c.buffer(b"".join(u32(*x) for x in cfg))
    col_b = c.buffer(float4s(PALETTE))
    rect_b = c.buffer(b"".join(clip_rect(*r) for r in rects))
    cull_b = c.buffer(u32(0x2))
    c.apple("mesh_render", object_function=os_, mesh_function=ms, fragment_function=fs,
            color_attachments=[{"pixel_format": FMT}], max_total_threads_per_object_threadgroup=4,
            max_total_threads_per_mesh_threadgroup=4, payload_memory_length=80,
            max_total_threadgroups_per_mesh_grid=4)
    img = Image(c.w, c.h, CLEAR)
    for count, first_color, first_rect, _ in cfg:
        for g in range(count):
            ref.fill_tri(img, rect_tris(*rects[first_rect + g])[0], PALETTE[first_color + g])
    mesh_case(c, dict(buffer_cfg=cfg_b, buffer_colors=col_b, buffer_rects=rect_b, buffer_cull=cull_b),
              ["setRenderPipelineState(mesh pipeline)", "setObjectBuffer(cfg, offset 0, index 0)",
               "setObjectBuffer(colors, offset 0, index 1)", "setMeshBuffer(rects, offset 0, index 0)",
               "setMeshBuffer(cull, offset 0, index 1)",
               "drawMeshThreadgroups(threadgroupsPerGrid (3,1,1), threadsPerObjectThreadgroup (4,1,1), "
               "threadsPerMeshThreadgroup (4,1,1))", "endEncoding"],
              img, {"objectFunction": fname(c, os_), "meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
                    "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerObjectThreadgroup": 4,
                    "maxTotalThreadsPerMeshThreadgroup": 4, "payloadMemoryLength": 80,
                    "maxTotalThreadgroupsPerMeshGrid": 4})
    return c


# 4. textures in mesh functions -----------------------------------------------------------------------------------

VERTS = [(8, 8), (32, 4), (56, 8), (8, 56), (32, 40), (56, 56)]
IDX = [0, 1, 4, 0, 4, 3, 1, 2, 4, 2, 5, 4]
FIRST = PALETTE[:4]
SECOND = PALETTE[6:10]

MS_TEX_CONSTEXPR = """
struct V { float4 pos [[position]]; };
struct P { float4 color; };
using M = mesh<V, P, 6, 4, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *pos [[buffer(0)]],
                   constant uchar *idx [[buffer(1)]], texture2d<float> a [[texture(5)]]) {
    constexpr sampler s(filter::nearest, address::clamp_to_edge, coord::normalized);
    if (t < 6) { V v; v.pos = pos[t]; m.set_vertex(t, v); }
    if (t < 4) {
        P p; p.color = a.sample(s, float2((float(t) + 0.5) / 4.0, 0.5), level(0.0)); m.set_primitive(t, p);
        m.set_index(3 * t, idx[3 * t]); m.set_index(3 * t + 1, idx[3 * t + 1]); m.set_index(3 * t + 2, idx[3 * t + 2]);
    }
    if (t == 0) m.set_primitive_count(4);
}
"""

MS_TEX_MESH = """
struct V { float4 pos [[position]]; };
struct P { float4 color; float k; };
using M = mesh<V, P, 6, 4, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *pos [[buffer(0)]],
                   constant uchar *idx [[buffer(1)]], texture2d<float> a [[texture(1)]], sampler s [[sampler(0)]]) {
    if (t < 6) { V v; v.pos = pos[t]; m.set_vertex(t, v); }
    if (t < 4) {
        P p; p.color = a.sample(s, float2((float(t) + 0.5) / 4.0, 0.5), level(0.0)); p.k = float(t);
        m.set_primitive(t, p);
        m.set_index(3 * t, idx[3 * t]); m.set_index(3 * t + 1, idx[3 * t + 1]); m.set_index(3 * t + 2, idx[3 * t + 2]);
    }
    if (t == 0) m.set_primitive_count(4);
}
"""

FS_TEX = """
struct P { float4 color; float k; };
fragment float4 @FN@(P p [[stage_in]], texture2d<float> b [[texture(2)]], sampler s [[sampler(1)]]) {
    float4 y = b.sample(s, float2((p.k + 0.5) / 4.0, 0.5), level(0.0));
    return float4(p.color.r, p.color.g, y.b, y.a);
}
"""


def texel_row(c, texels):
    tex = c.texture("RGBA8Unorm", 4, 1, usage=wire.READ, storage=wire.SHARED)
    c.upload(tex, b"".join(bytes(int(round(v * 255)) for v in col) for col in texels), 4, 1)
    return tex


def tri_image(c, colour):
    img = Image(c.w, c.h, CLEAR)
    for k in range(4):
        ref.fill_tri(img, [VERTS[i] for i in IDX[3 * k:3 * k + 3]], colour(k))
    return img


def mesh_texture_sampler_only():
    c = Case("modern_mesh_texture_sampler_only", "modern",
             "a texture in a mesh function with no bound sampler: triangle t takes the colour of texel t of a 4x1 "
             "texture at slot 5, sampled through a constexpr nearest sampler at explicit level 0")
    ms = c.function(MS_TEX_CONSTEXPR, "mesh")
    fs = c.function(FS_PRIM, "fragment")
    pos = c.buffer(C.clip_positions(VERTS, c.w, c.h))
    ib = c.buffer(bytes(IDX))
    a = texel_row(c, FIRST)
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=8)
    mesh_case(c, dict(buffer_pos=pos, buffer_idx=ib, a=a),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(pos, offset 0, index 0)",
               "setMeshBuffer(idx, offset 0, index 1)", "setMeshTexture(a, index 5)",
               "drawMeshThreadgroups(threadgroupsPerGrid (1,1,1), threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (8,1,1))", "endEncoding"],
              tri_image(c, lambda k: FIRST[k]),
              {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
               "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 8})
    return c


def mesh_texture_frag_too():
    c = Case("modern_mesh_texture_frag_too", "modern",
             "textures in the mesh and the fragment function: triangle t takes red and green from texel t of the "
             "mesh's texture 1 (mesh sampler 0) and blue and alpha from texel t of the fragment's texture 2 (fragment "
             "sampler 1), t passed as a per-primitive float; both nearest at explicit level 0")
    ms = c.function(MS_TEX_MESH, "mesh")
    fs = c.function(FS_TEX, "fragment")
    pos = c.buffer(C.clip_positions(VERTS, c.w, c.h))
    ib = c.buffer(bytes(IDX))
    a, b = texel_row(c, FIRST), texel_row(c, SECOND)
    smp = c.sampler()
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}],
            max_total_threads_per_mesh_threadgroup=8)
    mesh_case(c, dict(buffer_pos=pos, buffer_idx=ib, a=a, b=b, s=smp),
              ["setRenderPipelineState(mesh pipeline)", "setMeshBuffer(pos, offset 0, index 0)",
               "setMeshBuffer(idx, offset 0, index 1)", "setMeshTexture(a, index 1)", "setMeshSamplerState(s, index 0)",
               "setFragmentTexture(b, index 2)", "setFragmentSamplerState(s, index 1)",
               "drawMeshThreadgroups(threadgroupsPerGrid (1,1,1), threadsPerObjectThreadgroup (1,1,1), "
               "threadsPerMeshThreadgroup (8,1,1))", "endEncoding"],
              tri_image(c, lambda k: (FIRST[k][0], FIRST[k][1], SECOND[k][2], SECOND[k][3])),
              {"meshFunction": fname(c, ms), "fragmentFunction": fname(c, fs),
               "colorAttachments[0].pixelFormat": FMT, "maxTotalThreadsPerMeshThreadgroup": 8})
    return c


MODERN_CASES = [mesh_cull_all, mesh_cull_odd_multi_tg, object_cull, mesh_texture_sampler_only, mesh_texture_frag_too]

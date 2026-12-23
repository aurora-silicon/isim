"""Compiles the functions of test_tile_air.py and test_tile_draw.py to AIR text with Apple's front end: one
airtext/NAME.ll each, its Metal source on top. usage: make_airtext.py [NAME...] (with x86sim on PATH). The tests read
the text and are skipped without it. It is output of Apple's compiler: keep it on your machine (.gitignore)."""
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "suite"), str(HERE.parent)]
from batch import tool  # noqa: E402
from cases.modern_render import TS_AVERAGE, TS_SUM  # noqa: E402
from cases.modern_tile_dispatch import TS_TILE_MAX  # noqa: E402
from cases.tile_read import FS_BARE, FS_COUNT, FS_LIST, source as placed  # noqa: E402

HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"
ONE = "struct IB { half4 a [[color(0)]]; };\n"
WORD = "struct IB { uint n [[raster_order_group(0)]]; };\n"
IMAGE = "imageblock<IB> img, ushort2 lid [[thread_position_in_threadgroup]]"
DATA = "imageblock<IB, imageblock_layout_explicit> img, ushort2 lid [[thread_position_in_threadgroup]]"
# Both imageblocks of a pass with one colour.
BOTH = """struct C { float4 c [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_explicit> img, imageblock<C, imageblock_layout_implicit> col,
                 ushort2 lid [[thread_position_in_threadgroup]], uint2 at [[thread_position_in_grid]]) """
SOURCES = {
    "average": TS_AVERAGE, "sum": TS_SUM, "maximum": TS_TILE_MAX,
    # Three colours: 0 read and written, 1 written alone, 2 read alone. Two of three pixels are written.
    "colours": """struct IB { half4 a [[color(0)]]; uint2 b [[color(1)]]; float c [[color(2)]]; };
kernel void @FN@(imageblock<IB> img, ushort2 lid [[thread_position_in_threadgroup]], ushort2 size [[threads_per_threadgroup]],
                 uint i [[thread_index_in_threadgroup]], uint2 tile [[threadgroup_position_in_grid]],
                 uint2 tiles [[threadgroups_per_grid]], uint2 at [[thread_position_in_grid]],
                 device uint4 *out [[buffer(3)]], threadgroup float *part [[threadgroup(2)]]) {
    half4 a = img.read(lid).a;
    part[i] = img.read(ushort2(size - 1 - lid)).c + a.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint k = at.y * tiles.x * img.get_width() + at.x;
    out[k] = uint4(as_type<uint>(part[i ^ 1]), tile, k);
    if (k % 3 == 0) return;
    IB o; o.a = half4(a.x, half(part[i ^ 1]), 1, 0); o.b = uint2(k, i); o.c = 0;
    if (k % 3 == 1) o.a.w = 1;
    img.write(o, lid);
}""",
    # Neighbours swap, but for the pixels of one diagonal.
    "swap": ONE + "kernel void @FN@(" + IMAGE + """) {
    IB v = img.read(ushort2(lid.x ^ 1, lid.y));
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (lid.x != lid.y) img.write(v, lid);
}""",
    # Threadgroup memory of two arguments, one dispatch after another.
    "leave": ONE + "kernel void @FN@(" + IMAGE + """, uint i [[thread_index_in_threadgroup]],
                 threadgroup uint *p [[threadgroup(0)]], threadgroup float4 *q [[threadgroup(3)]]) {
    p[i] += i + 1;
    if (i < 16) q[i] += float4(img.read(lid).a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    img.write({half4(q[p[i] & 15])}, lid);
}""",
    # Every sample by itself: its neighbours' samples in another order, to those that the pixel's place names; and the
    # colours of the whole tile, sample by sample, on top of what the pixel had.
    "samples_swap": ONE + "kernel void @FN@(" + IMAGE + """, uint2 at [[thread_position_in_grid]], device half4 *v [[buffer(2)]]) {
    ushort n = img.get_num_samples(); v += (at.y * 64 + at.x) * 8;
    for (ushort s = 0; s < n; s++) v[s] = img.read(ushort2(lid.x ^ 1, lid.y), n - 1 - s, imageblock_data_rate::sample).a;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    for (ushort s = 0; s < n; s++) { IB o; o.a = v[s]; if ((lid.x + lid.y + s) % 3) img.write(o, lid, ushort(1u << s)); }
}""",
    "samples_sum": """struct IB { float4 a [[color(0)]]; uint2 b [[color(1)]]; };
kernel void @FN@(imageblock<IB> img, ushort2 lid [[thread_position_in_threadgroup]], uint i [[thread_index_in_threadgroup]],
                 ushort2 size [[threads_per_threadgroup]], uint2 at [[thread_position_in_grid]], device uint *out [[buffer(1)]],
                 threadgroup float *part [[threadgroup(0)]]) {
    ushort n = img.get_num_samples(); float own = 0;
    for (ushort s = 0; s < n; s++) { IB v = img.read(lid, s, imageblock_data_rate::sample); own += v.a.x + float(v.b.y & 7u) * 8; }
    part[i] = own;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float all = 0;
    for (uint k = i % 37; k < uint(size.x) * size.y; k += 37) all += part[k];
    out[at.y * 64 + at.x] = uint(all * 32);
    IB o; o.a = float4(all, own, n, 1); o.b = uint2(i, at.x);
    img.write(o, lid, ushort(at.x * 3 + at.y));
}""",
    # At the pixel's rate, and the colours of a pixel, which only the hardware knows.
    "samples_pixel": ONE + "kernel void @FN@(" + IMAGE + """) {
    IB v = img.read(lid); IB w = img.read(lid, 1, imageblock_data_rate::sample);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    v.a = v.a * 0.5 + w.a * 0.25; img.write(v, ushort2(lid.x ^ 3, lid.y));
}""",
    "samples_back": ONE + "kernel void @FN@(" + IMAGE + """) {
    ushort n = img.get_num_samples(); IB v; v.a = half4(lid.x, lid.y, 3, 4) / 77;
    img.write(v, lid, ushort(1u << (lid.x % n)));
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    half4 sum = 0; for (ushort s = 0; s < n; s++) sum += img.read(ushort2(lid.x ^ 1, lid.y), s, imageblock_data_rate::sample).a;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    v.a = sum / n; img.write(v, lid);
}""",
    "samples_colours": ONE + "kernel void @FN@(" + IMAGE + """) {
    half4 v = 0; for (ushort c = 0; c < img.get_num_colors(lid); c++) v += half4(half(img.get_color_coverage_mask(lid, c)));
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    img.write({v}, lid);
}""",
    "samples_rate": ONE + "kernel void @FN@(" + IMAGE + """) {
    IB v = img.read(lid, 1, imageblock_data_rate::color);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    img.write(v, lid);
}""",
    # A tile's threadgroup memory, from one dispatch to the next, and its pixels, in each layer their own.
    "layers_turn": ONE + "kernel void @FN@(" + IMAGE + """, ushort layer [[render_target_array_index]],
                 uint2 tile [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]], device half4 *out [[buffer(2)]], threadgroup half4 *t [[threadgroup(0)]]) {
    t[i] += img.read(lid).a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    half4 v = t[i ^ 5]; out[(layer * 64 + at.y) * 64 + at.x] = v;
    if ((at.x + layer) % 3) img.write({v * 0.25h + half(layer) / 8 + half(tile.x) / 64}, lid);
}""",
    "layers_samples": ONE + "kernel void @FN@(" + IMAGE + """, uint layer [[render_target_array_index]]) {
    ushort n = img.get_num_samples(); half4 v = img.read(ushort2(lid.x ^ 1, lid.y), layer % n, imageblock_data_rate::sample).a;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    img.write({v + half(layer) / 16}, lid, ushort(1u << ((lid.x + layer) % n)));
}""",
    "find": ONE + "kernel void @FN@(" + IMAGE + """, uint i [[thread_index_in_threadgroup]],
                 uint2 tile [[threadgroup_position_in_grid]], uint2 tiles [[threadgroups_per_grid]],
                 device uint *out [[buffer(30)]], threadgroup uint *p [[threadgroup(1)]]) {
    out[(tile.y * tiles.x + tile.x) * 1024 + i] = p[i ^ 5];
}""",
    # The word: stored by some threads, read by others.
    "word_if": WORD + "kernel void @FN@(" + DATA + """, uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]]) {
    if ((lid.x ^ lid.y) & 1) img.data(lid)->n += 1000;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    out[at.y * 64 + at.x] = img.data(ushort2(lid.y, lid.x))->n;
}""",
    "word_read": WORD + "kernel void @FN@(" + DATA + """, uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]]) {
    threadgroup_barrier(mem_flags::mem_none);
    out[at.y * 64 + at.x] = img.data(ushort2(lid.y, lid.x))->n;
}""",
    "sampler": "constexpr sampler s(filter::linear);\n" + ONE + "kernel void @FN@(" + IMAGE + """, texture2d<float> x [[texture(0)]],
                 threadgroup float4 *p [[threadgroup(0)]]) {
    p[lid.x] = x.sample(s, float2(lid) / 16, level(0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    img.write({half4(p[lid.y])}, lid);
}""",
    # A barrier in a function that is not inlined, around the frame's pixels.
    "outlined": "[[gnu::noinline]] static void meet(threadgroup uint *p, uint i) {\n    p[i] += 1;\n"
                "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_threadgroup_imageblock);\n}\n" + WORD + "kernel void @FN@(" + DATA + """,
                 uint i [[thread_index_in_threadgroup]], uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]],
                 threadgroup uint *p [[threadgroup(0)]]) {
    img.data(lid)->n += i;
    meet(p, i);
    out[at.y * 64 + at.x] = img.data(ushort2(lid.y, lid.x))->n + p[i ^ 1];
}""",
    # What comes back is as the attachment's format keeps it.
    "read_back": ONE + "kernel void @FN@(" + IMAGE + """) {
    img.write({half4(5.0h, 0.3h, -1.0h, 0.5h)}, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    IB v = img.read(ushort2(lid.y, lid.x));
    img.write(v, lid);
}""",
    "read_back_loop": ONE + "kernel void @FN@(" + IMAGE + """, constant uint &n [[buffer(0)]]) {
    for (uint k = 0; k < n; k++) {
        IB v = img.read(ushort2(lid.x ^ 1, lid.y));
        threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
        img.write(v, lid);
        threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    }
}""",
    # No barrier, but split all the same: an explicit and an implicit imageblock.
    "resolve_word": WORD + BOTH + """{
    uint n = img.data(lid)->n;
    C o = col.read(lid);
    o.c = float4(o.c.r, float(n & 255) / 256, 0, 1);
    if (n & 1) img.data(lid)->n = n * 3 + lid.x;
    col.write(o, lid);
}""",
    # Four layers a pixel, sorted by depth and blended: members at places the function computes.
    "resolve_layers": """struct IB { rgba8unorm<half4> c [[raster_order_group(0)]] [4]; half d [[raster_order_group(0)]] [4]; };
""" + BOTH + """{
    threadgroup_imageblock IB *p = img.data(lid);
    ushort order[4] = {0, 1, 2, 3};
    for (ushort i = 1; i < 4; i++)
        for (ushort k = i; k > 0 && p->d[order[k]] > p->d[order[k - 1]]; k--) {
            ushort t = order[k]; order[k] = order[k - 1]; order[k - 1] = t;
        }
    C o = col.read(lid);
    half4 c = half4(o.c);
    for (ushort i = 0; i < 4; i++) { half4 s = p->c[order[i]]; c = s + c * (1 - s.a); }
    p->d[order[0]] = 0.5;
    o.c = float4(c);
    col.write(o, lid);
}""",
    # A G-buffer of 20 bytes in two raster order groups, some of it written, with a barrier.
    "deferred": """struct IB { half4 light [[raster_order_group(0)]]; rgba8unorm<half4> albedo [[raster_order_group(1)]];
    float depth [[raster_order_group(1)]]; uint id [[raster_order_group(1)]]; };
""" + BOTH[:-2] + """, device float *out [[buffer(2)]]) {
    ushort2 q = ushort2(lid.y, lid.x);
    float d = img.data(q)->depth;
    half4 a = img.data(q)->albedo;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (lid.x < 9) img.data(lid)->light = a.wzyx;
    if (lid.y & 1) img.data(lid)->id += lid.x;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    out[at.y * 64 + at.x] = d + float(img.data(q)->id & 255);
    if (at.x != at.y) { C o; o.c = float4(img.data(q)->light); col.write(o, lid); }
}""",
    # The whole struct at once.
    "struct_copy": """struct IB { uint a; float b [6]; };
kernel void @FN@(""" + DATA + """, uint2 at [[thread_position_in_grid]], device IB *out [[buffer(0)]], device IB *in [[buffer(1)]]) {
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    out[at.y * 64 + at.x] = *img.data(ushort2(lid.y, lid.x));
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (lid.x == lid.y) *img.data(lid) = in[lid.x];
}""",
    # Not split: a struct alone, at places the compiler knows.
    "struct_alone": """struct IB { half4 a; float b; };
kernel void @FN@(""" + DATA + """) { IB v = *img.data(lid); v.a.x += 1; img.data(lid)->a = v.a; img.data(lid)->b = v.a.y; }""",
    # Refused by name.
    "constant": "constant int K [[function_constant(0)]];\n" + ONE + "kernel void @FN@(" + IMAGE + """) {
    threadgroup_barrier(mem_flags::mem_none);
    img.write({half4(K)}, lid);
}""",
    "own_memory": ONE + "kernel void @FN@(" + IMAGE + """) {
    threadgroup float q[32];
    q[lid.x] = lid.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    img.write({half4(q[lid.y])}, lid);
}""",
    "fence": ONE + "kernel void @FN@(" + IMAGE + """, threadgroup uint *p [[threadgroup(0)]]) {
    p[lid.x] = 1;
    atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);
    img.write({half4(1)}, lid);
}""",
    # No barrier and no threadgroup memory: not split.
    "plain": ONE + "kernel void @FN@(" + IMAGE + ") { IB v = img.read(lid); v.a = 1 - v.a; img.write(v, lid); }",
    # Fragment functions with threadgroup memory.
    "draw_list": placed(FS_LIST), "draw_bare": placed(FS_BARE), "draw_count": FS_COUNT,
    "draw_helper": """[[gnu::noinline]] static uint next(threadgroup atomic_uint *n) { return atomic_fetch_add_explicit(n, 1u, memory_order_relaxed); }
struct Eight { uint x[8]; };
fragment float4 @FN@(threadgroup atomic_uint *n [[threadgroup(0)]], threadgroup Eight *list [[threadgroup(5)]],
                     threadgroup uint *unused [[threadgroup(7)]], device atomic_uint *all [[buffer(3)]]) {
    uint i = next(n);
    Eight e = list[0]; e.x[i & 7] += 9; list[1] = e;
    uint k = atomic_fetch_add_explicit(all, 2u, memory_order_relaxed);
    return float4(float(i), float(k), float(e.x[3]), float(next(n)));
}""",
    # Refused by name.
    "draw_optional": "constant bool K [[function_constant(0)]];\nfragment float4 @FN@(threadgroup uint *n [[threadgroup(4), function_constant(K)]]) "
                     "{ return K ? float4(float(n[0])) : 0; }",
    "draw_ordered": "fragment float4 @FN@(threadgroup uint *n [[threadgroup(4), raster_order_group(0)]]) { n[0] += 1; return float(n[0]); }",
}


def main():
    for name in sys.argv[1:] or SOURCES:
        source = SOURCES[name]
        source = HEAD + source.strip("\n").replace("@FN@", f"tile_{name}") + "\n"
        with TemporaryDirectory() as tmp:
            (Path(tmp) / f"{name}.metal").write_text(source)
            tool(Path(tmp), "metal", "-target", "air64-apple-ios26.0-simulator", "-S", "-emit-llvm", f"{name}.metal",
                 "-o", f"{name}.ll")
            text = (Path(tmp) / f"{name}.ll").read_text()
        # The path of a temporary directory.
        text = re.sub(r'!"[^"\n]*/' + name + r'\.metal"', f'!"{name}.metal"', text)
        (HERE / f"{name}.ll").write_text("".join(f"; {line}".rstrip() + "\n" for line in source.splitlines()) + "\n" + text)


if __name__ == "__main__":
    main()

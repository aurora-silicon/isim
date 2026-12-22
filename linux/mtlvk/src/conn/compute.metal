// The native compute suite's kernels (`mtlvk selftest`, MTLVK_TEST_COMPUTE, conn/compute.rs).
// Every result is exact: integer arithmetic, or floats and halves of few significant bits, so
// the host computes the same bytes whether or not Apple's compiler fuses or reorders.
#include <metal_stdlib>
using namespace metal;

struct Arith {
    uint n;
    int k;
    float f;
    half h;
    half pad;
    float4 v;
};

kernel void c_arith(device const int *ai [[buffer(0)]], device const float *af [[buffer(1)]],
                    device const half *ah [[buffer(2)]], device int *oi [[buffer(3)]],
                    device float *of [[buffer(4)]], device half *oh [[buffer(5)]],
                    constant Arith &p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    int a = ai[i];
    oi[4 * i + 0] = a * p.k + (a >> 3);
    oi[4 * i + 1] = (a ^ 0x5a5a) - min(a, p.k);
    oi[4 * i + 2] = a / (p.k + int(i & 7) + 1);
    oi[4 * i + 3] = int(popcount(uint(a))) + int(clz(uint(a) | 1u)) + mulhi(a, 0x12345) + int(uint(a) >> (i & 31));
    float x = af[i];
    of[2 * i + 0] = x * p.f + p.v.y;
    of[2 * i + 1] = fabs(x - 3.0f) + floor(x * 0.5f) + p.v.w;
    half y = ah[i];
    oh[2 * i + 0] = y * p.h + 0.5h;
    oh[2 * i + 1] = max(y, -y * 2.0h);
}

kernel void c_atomic(device atomic_uint *count [[buffer(0)]], device atomic_int *lowest [[buffer(1)]],
                     device atomic_uint *highest [[buffer(2)]], device atomic_uint *hist [[buffer(3)]],
                     device uint *order [[buffer(4)]], device const int *in [[buffer(5)]],
                     device uint *sums [[buffer(6)]], device atomic_float *fsum [[buffer(7)]],
                     uint i [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                     uint g [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint local;
    if (lid == 0)
        atomic_store_explicit(&local, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int v = in[i];
    uint old = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
    order[old] = i;
    atomic_fetch_min_explicit(lowest, v, memory_order_relaxed);
    atomic_fetch_max_explicit(highest, uint(v) ^ 0x80000000u, memory_order_relaxed);
    atomic_fetch_add_explicit(&hist[uint(v) & 63u], 1u, memory_order_relaxed);
    uint expected = atomic_load_explicit(&hist[64], memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(&hist[64], &expected, expected ^ uint(v),
                                                  memory_order_relaxed, memory_order_relaxed)) {
    }
    atomic_fetch_or_explicit(&hist[65], 1u << (i & 31u), memory_order_relaxed);
    atomic_fetch_sub_explicit(&hist[66], 3u, memory_order_relaxed);
    atomic_fetch_and_explicit(&hist[67], ~(1u << (i & 31u)) | 0x80000000u, memory_order_relaxed);
    atomic_fetch_xor_explicit(&hist[68], uint(v), memory_order_relaxed);
    atomic_exchange_explicit(&hist[69], i, memory_order_relaxed);
    atomic_fetch_add_explicit(fsum, 0.5f, memory_order_relaxed);
    atomic_fetch_add_explicit(&local, lid + 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0)
        sums[g] = atomic_load_explicit(&local, memory_order_relaxed);
}

kernel void c_reduce_static(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                            uint i [[thread_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                            uint g [[threadgroup_position_in_grid]]) {
    threadgroup uint tmp[256];
    tmp[t] = in[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (t < s)
            tmp[t] += tmp[t + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0)
        out[g] = tmp[0];
}

kernel void c_reduce_dynamic(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                             constant uint &bias [[buffer(2)]], threadgroup uint *a [[threadgroup(0)]],
                             threadgroup uint2 *b [[threadgroup(1)]], uint i [[thread_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]],
                             uint g [[threadgroup_position_in_grid]]) {
    threadgroup uint fixed[32];
    a[t] = in[i];
    b[t] = uint2(in[i] * 3u, t);
    if (t < 32)
        fixed[t] = t * 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = n / 2; s > 0; s >>= 1) {
        if (t < s) {
            a[t] += a[t + s];
            b[t] = b[t].x >= b[t + s].x ? b[t] : b[t + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
        out[4 * g + 0] = a[0];
        out[4 * g + 1] = b[0].x;
        out[4 * g + 2] = b[0].y;
        out[4 * g + 3] = fixed[g & 31u] + bias;
    }
}

kernel void c_bigtg(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]]) {
    threadgroup float big[8192];
    big[t] = float(i);
    big[t + 4096] = float(t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = big[(t * 7) & 255] + big[4096 + ((t + 1) & 255)];
}

kernel void c_simd(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                   uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint w [[threads_per_simdgroup]]) {
    uint v = in[i];
    device uint *o = out + 16 * i;
    o[0] = simd_sum(v);
    o[1] = simd_max(v);
    o[2] = simd_prefix_exclusive_sum(v);
    o[3] = simd_shuffle(v, ushort((lane * 5u + 3u) & 31u));
    o[4] = simd_shuffle_xor(v, ushort(6));
    o[5] = simd_broadcast(v, ushort(17));
    o[6] = uint(static_cast<simd_vote::vote_t>(simd_ballot((v & 1u) != 0u)));
    o[7] = quad_shuffle(v, ushort((lane + 1u) & 3u));
    o[8] = uint(simd_sum(float(v & 255u)));
    o[9] = simd_or(v);
    o[10] = simd_min(v);
    o[11] = simd_prefix_inclusive_sum(v);
    o[12] = simd_and(v | 0xff000000u);
    o[13] = simd_xor(v);
    o[14] = uint(simd_all(v != 7u)) | uint(simd_any(v == in[i & ~31u])) << 1;
    o[15] = w | sg << 8 | lane << 16;
}

kernel void c_matrix(device const float *a [[buffer(0)]], device const half *h [[buffer(1)]],
                     device float *c [[buffer(2)]], device half *d [[buffer(3)]]) {
    simdgroup_float8x8 ma, mb, mc;
    simdgroup_load(ma, a, 8);
    simdgroup_load(mb, a + 64, 8);
    simdgroup_multiply(mc, ma, mb);
    simdgroup_store(mc, c, 8);
    simdgroup_half8x8 ha, hb, hc, hd;
    simdgroup_load(ha, h, 8);
    simdgroup_load(hb, h + 64, 8);
    simdgroup_load(hc, h + 128, 8);
    simdgroup_multiply_accumulate(hd, ha, hb, hc);
    simdgroup_store(hd, d, 8);
}

kernel void c_tex2d(texture2d<float, access::read> src [[texture(0)]],
                    texture2d<uint, access::write> dst [[texture(1)]],
                    texture2d<float, access::read_write> rw [[texture(2)]],
                    texture2d<float, access::write> wf [[texture(5)]],
                    device uint *info [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float4 c = src.read(p);
    dst.write(uint4(uint(c.r * 255.0f + 0.5f), p.x, p.y, uint(c.a * 255.0f + 0.5f)), p);
    rw.write(rw.read(p).bgra, p);
    wf.write(float4(float(p.x) * 0.5f + float(p.y), 0.0f, 0.0f, 1.0f), p);
    if (p.x == 0 && p.y == 0) {
        info[0] = src.get_width();
        info[1] = src.get_height();
        info[2] = rw.get_width();
        info[3] = dst.get_height();
        info[4] = src.get_num_mip_levels();
    }
}

kernel void c_sample(texture2d<float> src [[texture(0)]], sampler bound [[sampler(0)]],
                     device uint4 *out [[buffer(0)]], uint2 p [[thread_position_in_grid]],
                     uint2 n [[threads_per_grid]]) {
    constexpr sampler near(coord::pixel, filter::nearest, address::clamp_to_edge);
    constexpr sampler lin(coord::pixel, filter::linear, address::clamp_to_edge);
    uint o = 4 * (p.y * n.x + p.x);
    float2 size = float2(src.get_width(), src.get_height());
    out[o + 0] = uint4(round(src.sample(near, float2(p) + 0.5f) * 255.0f));
    out[o + 1] = uint4(round(src.sample(bound, (float2(p) + 0.5f) / size + float2(1.0f, -2.0f)) * 255.0f));
    out[o + 2] = uint4(round(src.sample(lin, float2(p) + float2(1.0f, 0.5f)) * 255.0f));
    constexpr sampler mipped(filter::nearest, mip_filter::nearest, address::clamp_to_edge);
    out[o + 3] = uint4(round(src.sample(mipped, (float2(p / 2) + 0.5f) / 8.0f, level(1.0f)) * 255.0f));
}

kernel void c_tex1d(texture1d<float, access::read> a [[texture(0)]], texture1d<uint, access::write> w [[texture(1)]],
                    device uint4 *o [[buffer(0)]], uint x [[thread_position_in_grid]]) {
    o[x] = uint4(round(a.read(x) * 255.0f));
    w.write(uint4(x, 1u, 2u, a.get_width()), x);
}

kernel void c_tex1darray(texture1d_array<float, access::read> a [[texture(0)]],
                         texture1d_array<uint, access::write> w [[texture(1)]], device uint4 *o [[buffer(0)]],
                         uint2 p [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {
    o[p.y * n.x + p.x] = uint4(round(a.read(p.x, p.y) * 255.0f));
    w.write(uint4(p.x, p.y, a.get_width(), a.get_array_size()), p.x, p.y);
}

kernel void c_texarray(texture2d_array<float, access::read> a [[texture(0)]],
                       texture2d_array<uint, access::write> w [[texture(1)]], device uint4 *o [[buffer(0)]],
                       uint3 p [[thread_position_in_grid]], uint3 n [[threads_per_grid]]) {
    o[(p.z * n.y + p.y) * n.x + p.x] = uint4(round(a.read(p.xy, p.z) * 255.0f));
    w.write(uint4(p.x, p.y, p.z, a.get_array_size()), p.xy, p.z);
}

kernel void c_tex3d(texture3d<float, access::read> a [[texture(0)]], texture3d<uint, access::write> w [[texture(1)]],
                    device uint4 *o [[buffer(0)]], uint3 p [[thread_position_in_grid]], uint3 n [[threads_per_grid]]) {
    o[(p.z * n.y + p.y) * n.x + p.x] = uint4(round(a.read(p) * 255.0f));
    w.write(uint4(p.x, p.y, p.z, a.get_depth()), p);
}

kernel void c_cube(texturecube<float> faces [[texture(0)]], texturecube<float> unit [[texture(1)]],
                   device uint4 *o [[buffer(0)]], uint3 p [[thread_position_in_grid]], uint3 n [[threads_per_grid]]) {
    constexpr sampler near(filter::nearest);
    o[(p.z * n.y + p.y) * n.x + p.x] = uint4(round(faces.read(p.xy, p.z) * 255.0f));
    if (p.x == 0 && p.y == 0) {
        const float3 dirs[6] = {float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0),
                                float3(0, -1, 0), float3(0, 0, 1), float3(0, 0, -1)};
        o[n.x * n.y * n.z + p.z] = uint4(round(unit.sample(near, dirs[p.z]) * 255.0f));
    }
}

kernel void c_grid(device uint4 *out [[buffer(0)]], device atomic_uint *hits [[buffer(1)]],
                   uint3 g [[thread_position_in_grid]], uint3 n [[threads_per_grid]],
                   uint3 tg [[threadgroup_position_in_grid]], uint3 ntg [[threadgroups_per_grid]],
                   uint3 l [[thread_position_in_threadgroup]], uint3 tpg [[threads_per_threadgroup]],
                   uint3 dtpg [[dispatch_threads_per_threadgroup]], uint li [[thread_index_in_threadgroup]],
                   uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint idx = (g.z * n.y + g.y) * n.x + g.x;
    atomic_fetch_add_explicit(&hits[idx], 1u, memory_order_relaxed);
    out[4 * idx + 0] = uint4(n, li);
    out[4 * idx + 1] = uint4(tg, ntg.x | ntg.y << 10 | ntg.z << 20);
    out[4 * idx + 2] = uint4(l, tpg.x | tpg.y << 10 | tpg.z << 20);
    out[4 * idx + 3] = uint4(dtpg, sgi << 8 | lane);
}

kernel void c_many(device uint *b0 [[buffer(0)]], device uint *b1 [[buffer(1)]], device uint *b2 [[buffer(2)]],
                   device uint *b3 [[buffer(3)]], device uint *b4 [[buffer(4)]], device uint *b5 [[buffer(5)]],
                   device uint *b6 [[buffer(6)]], device uint *b7 [[buffer(7)]], device uint *b8 [[buffer(8)]],
                   device uint *b9 [[buffer(9)]], device uint *b10 [[buffer(10)]], device uint *b11 [[buffer(11)]],
                   device uint *b12 [[buffer(12)]], device uint *b13 [[buffer(13)]], device uint *b14 [[buffer(14)]],
                   device uint *b15 [[buffer(15)]], device uint *b16 [[buffer(16)]], device uint *b17 [[buffer(17)]],
                   device uint *b18 [[buffer(18)]], device uint *b19 [[buffer(19)]], device uint *b20 [[buffer(20)]],
                   device uint *b21 [[buffer(21)]], device uint *b22 [[buffer(22)]], device uint *b23 [[buffer(23)]],
                   device uint *b24 [[buffer(24)]], device uint *b25 [[buffer(25)]], device uint *b26 [[buffer(26)]],
                   device uint *b27 [[buffer(27)]], device uint *b28 [[buffer(28)]], device uint *b29 [[buffer(29)]],
                   device uint *b30 [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    b30[i] = b0[i] + 2 * b1[i] + 3 * b2[i] + 4 * b3[i] + 5 * b4[i] + 6 * b5[i] + 7 * b6[i] + 8 * b7[i] +
             9 * b8[i] + 10 * b9[i] + 11 * b10[i] + 12 * b11[i] + 13 * b12[i] + 14 * b13[i] + 15 * b14[i] +
             16 * b15[i] + 17 * b16[i] + 18 * b17[i] + 19 * b18[i] + 20 * b19[i] + 21 * b20[i] +
             22 * b21[i] + 23 * b22[i] + 24 * b23[i] + 25 * b24[i] + 26 * b25[i] + 27 * b26[i] +
             28 * b27[i] + 29 * b28[i] + 30 * b29[i];
    b0[i] = i;
}

constant int fc_k [[function_constant(0)]];
constant bool fc_flag [[function_constant(1)]];
constant float fc_f [[function_constant(2)]];
constant half2 fc_h2 [[function_constant(3)]];
constant uint fc_named [[function_constant(4)]];
constant int fc_opt [[function_constant(5)]];
constant bool fc_has_opt = is_function_constant_defined(fc_opt);

kernel void c_fc(device int4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    int base = fc_flag ? fc_k : -fc_k;
    out[i] = int4(base + int(i), int(fc_f * 4.0f), int(float(fc_h2.x + fc_h2.y) * 8.0f) + int(fc_named),
                  fc_has_opt ? fc_opt : 1234);
}

kernel void c_stack(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    uint arr[64];
    for (uint k = 0; k < 64; ++k)
        arr[k] = in[(i + k) & 255] ^ k;
    uint s = 0;
    for (uint k = 0; k < 64; ++k)
        s += arr[(in[k] + i) & 63];
    out[i] = s;
}

struct Uniforms {
    float4 s;
    uint4 u;
    int2 i;
    float2 f;
    uint table[8];
};

kernel void c_uniform(constant Uniforms &u [[buffer(0)]], constant uint4 *tbl [[buffer(1)]],
                      device uint4 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = uint4(u.u.x + u.table[i & 7], uint(u.s.y * 2.0f) + uint(u.i.y), tbl[(i * 3) & 15].z + u.u.w,
                   uint(u.f.x) ^ tbl[i & 15].x);
}

kernel void c_barrier(device uint *a [[buffer(0)]], device uint *b [[buffer(1)]], uint i [[thread_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]],
                      uint g [[threadgroup_position_in_grid]]) {
    a[i] = i * 3u + 1u;
    threadgroup_barrier(mem_flags::mem_device);
    b[i] = a[g * n + (t + 1) % n];
}

// Out-of-line functions: Apple places them beside main and calls them PC-relative.
__attribute__((noinline)) float c_horner(float x, device const float *k, uint n) {
    float s = 0.0f;
    for (uint j = 0; j < n; j++)
        s = s * x + k[j];
    return s;
}

__attribute__((noinline)) uint c_mix(uint a, uint b) {
    return (a * 2654435761u) ^ (b >> 3) ^ (a + b);
}

kernel void c_call(device const float *x [[buffer(0)]], device const float *k [[buffer(1)]],
                   device float *of [[buffer(2)]], device uint *ou [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    of[i] = c_horner(x[i], k, 4) + c_horner(x[i] * 0.5f, k + 4, 3);
    ou[i] = c_mix(i, c_mix(i + 7, 3));
}

// Game-style kernels: a dynamically indexed texture array after another
// texture, an array of samplers, simdgroup and quad builtins, and
// threadgroup min/max/or atomics.
kernel void c_texarr(texture2d<float> first [[texture(0)]], array<texture2d<float>, 4> t [[texture(2)]],
                     sampler s [[sampler(0)]], device uint4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint x = i & 7;
    float4 a = t[(i * 5 + 1) & 3].read(uint2(x, 0)) + first.read(uint2(x, 0));
    float4 b = t[(i >> 3) & 3].sample(s, float2((float(x) + 0.5f) / 8.0f, 0.5f));
    o[2 * i] = uint4(round(a * 255.0f));
    o[2 * i + 1] = uint4(round(b * 255.0f));
}

kernel void c_smparr(texture2d<float> t [[texture(0)]], array<sampler, 3> s [[sampler(1)]],
                     device uint4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float u = (float(i % 8) + 0.5f) / 4.0f - 0.75f;
    o[i] = uint4(round(t.sample(s[i % 3], float2(u, 0.5f)) * 255.0f));
}

kernel void c_lanes(device uint4 *o [[buffer(0)]], uint i [[thread_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint w [[threads_per_simdgroup]],
                    uint dtp [[dispatch_threads_per_threadgroup]], uint q [[thread_index_in_quadgroup]]) {
    o[i] = uint4(sg | nsg << 8, lane | w << 8, dtp, q);
}

kernel void c_tgminmax(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]],
                       uint l [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint hi[4], lo[4], bits[4];
    if (l < 4) {
        atomic_store_explicit(&hi[l], 0u, memory_order_relaxed);
        atomic_store_explicit(&lo[l], ~0u, memory_order_relaxed);
        atomic_store_explicit(&bits[l], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v = (i * 2654435761u) >> 7;
    atomic_fetch_max_explicit(&hi[l & 3], v, memory_order_relaxed);
    atomic_fetch_min_explicit(&lo[(l >> 2) & 3], v, memory_order_relaxed);
    atomic_fetch_or_explicit(&bits[(l >> 4) & 3], 1u << (l & 15), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (l < 4) {
        o[g * 12 + l] = atomic_load_explicit(&hi[l], memory_order_relaxed);
        o[g * 12 + 4 + l] = atomic_load_explicit(&lo[l], memory_order_relaxed);
        o[g * 12 + 8 + l] = atomic_load_explicit(&bits[l], memory_order_relaxed);
    }
}

kernel void c_two(device uint *dst [[buffer(0)]], device const uint *src [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    dst[i] = src[i] * 3u + 1u;
}

// Texture atomics (pointer sources 42 and 46): commutative updates of 8x8 textures from a 32x8 grid.
kernel void c_texatomic(texture2d<uint, access::read_write> a [[texture(0)]],
                        texture2d<int, access::read_write> b [[texture(1)]],
                        texture2d<uint, access::read_write> c [[texture(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint2 t = uint2(gid.x & 7, gid.y);
    a.atomic_fetch_add(t, gid.x + 1);
    b.atomic_fetch_min(t, int(gid.x) - 20 * int(gid.y));
    c.atomic_fetch_or(t, 1u << (gid.x & 31));
}

// One thread per texel: compare-exchange, exchange and max, with the values they return.
kernel void c_texswap(texture2d<uint, access::read_write> d [[texture(0)]], device uint *o [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.y * 8 + gid.x;
    uint4 e = uint4(i * 3);
    uint tries = 0;
    bool ok = false;
    while (!ok && tries < 64 && e.x == i * 3) {
        ok = d.atomic_compare_exchange_weak(gid, &e, uint4(i + 1000));
        tries++;
    }
    uint4 f = uint4(7);
    bool bad = d.atomic_compare_exchange_weak(gid, &f, uint4(5));
    uint old = d.atomic_exchange(gid, uint4(i ^ 0xabc)).x;
    uint mx = d.atomic_fetch_max(gid, uint4(i * 5)).x;
    o[5 * i] = ok;
    o[5 * i + 1] = bad;
    o[5 * i + 2] = f.x;
    o[5 * i + 3] = old;
    o[5 * i + 4] = mx;
}

// Texture atomics past level 0 through a 2D view (on Gen9 the heap word's level offset),
// and on a 1D texture and a 1D view (Metal gives 1D textures one level).
kernel void c_texviews(texture2d<uint, access::read_write> a [[texture(0)]],
                       texture2d<uint, access::read_write> a1 [[texture(1)]],
                       texture1d<uint, access::read_write> b [[texture(2)]],
                       texture1d<uint, access::read_write> b1 [[texture(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint2 t = uint2(gid.x & 7, gid.y);
    uint v = gid.x + 16 * gid.y;
    a.atomic_fetch_add(t, v);
    if (t.x < 4 && t.y < 4)
        a1.atomic_fetch_max(t, v);
    if (gid.y == 0)
        b.atomic_fetch_add(gid.x, v + 1);
    if (gid.y == 1)
        b1.atomic_fetch_or(gid.x, 1u << gid.x);
}

// Texture atomics on arrays and 3D textures, whole and through views past level 0
// and slice 0; c1 views slices 1 and 2 of a one-level 1D array.
kernel void c_texlayers(texture2d_array<uint, access::read_write> a [[texture(0)]],
                        texture2d_array<uint, access::read_write> a1 [[texture(1)]],
                        texture3d<uint, access::read_write> b [[texture(2)]],
                        texture3d<uint, access::read_write> b1 [[texture(3)]],
                        texture1d_array<uint, access::read_write> c1 [[texture(4)]],
                        uint3 gid [[thread_position_in_grid]]) {
    uint3 t = uint3(gid.x & 7, gid.y, gid.z);
    uint v = gid.x + 16 * gid.y + 128 * gid.z;
    if (t.z < 3)
        a.atomic_fetch_add(t.xy, t.z, v);
    b.atomic_fetch_max(t, v);
    if (t.x < 4 && t.y < 4 && t.z < 2) {
        a1.atomic_fetch_or(t.xy, t.z, 1u << gid.x);
        b1.atomic_fetch_add(t, 1u);
    }
    if (gid.y < 2 && gid.z == 0)
        c1.atomic_fetch_add(t.x, gid.y, v);
}

// Array and 3D atomics past one 64x64 tile, and through views of level 1, which starts
// whole pages past level 0's texels (65x65: four 64x64 tiles).
kernel void c_texwide(texture2d_array<uint, access::read_write> a [[texture(0)]],
                      texture2d_array<uint, access::read_write> a1 [[texture(1)]],
                      texture3d<uint, access::read_write> b [[texture(2)]],
                      texture3d<uint, access::read_write> b1 [[texture(3)]],
                      uint3 gid [[thread_position_in_grid]]) {
    uint v = gid.x + 128 * gid.y + 16384 * gid.z;
    if (gid.x < 65 && gid.y < 65) {
        a.atomic_fetch_add(gid.xy, gid.z, v);
        b.atomic_fetch_xor(gid, v);
    }
    if (gid.x < 32 && gid.y < 32) {
        a1.atomic_fetch_max(gid.xy, gid.z, v);
        if (gid.z == 0)
            b1.atomic_fetch_add(gid, 1u);
    }
}

// Buffer textures: the dense texture and image tables, each texture's width in the
// texture heap words (source 46). Threads past the width read zeros and drop their writes.
kernel void c_texbuf(texture_buffer<uint, access::read> a [[texture(0)]],
                     texture_buffer<uint, access::write> b [[texture(1)]],
                     texture_buffer<uint, access::read_write> c [[texture(2)]],
                     device uint *o [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    uint4 v = a.read(gid);
    b.write(v + uint4(1, 2, 3, 4), gid);
    uint w = c.read(gid).x;
    c.write(uint4(w * 3 + gid), gid);
    o[4 + 5 * gid] = v.x;
    o[5 + 5 * gid] = v.y;
    o[6 + 5 * gid] = v.z;
    o[7 + 5 * gid] = v.w;
    o[8 + 5 * gid] = w;
    if (gid == 0) {
        o[0] = a.get_width();
        o[1] = b.get_width();
        o[2] = c.get_width();
        o[3] = 7;
    }
}

// Buffer textures beside an atomic one: all go through the texture heap (sources 42, 43, 46).
kernel void c_texheap(texture_buffer<uint, access::read> a [[texture(0)]],
                     texture_buffer<uint, access::write> b [[texture(1)]],
                     texture_buffer<uint, access::read_write> c [[texture(2)]],
                     texture_buffer<uint, access::read_write> d [[texture(3)]],
                     device uint *o [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    b.write(a.read(gid) + uint4(1, 2, 3, 4), gid);
    c.write(c.read(gid) * 3 + gid, gid);
    d.atomic_fetch_add(gid & 7, gid);
    if (gid == 0) {
        o[0] = a.get_width();
        o[1] = b.get_width();
        o[2] = c.get_width();
        o[3] = d.get_width();
    }
}

// [[stage_in]]: Apple's fetch under the pipeline's stage input descriptor, clamped to the
// encoder's stage-in region (source 40). Every attribute goes out as its exact bits; the
// normalized ones scaled back to their integers, so rounding of the conversion cannot move them.
struct StageFormats {
    float4 f [[attribute(0)]];  // Float4, buffer 1, x
    half4 h [[attribute(1)]];   // Half4, buffer 1, x
    float4 n [[attribute(2)]];  // UChar4Normalized, buffer 2, y
    int2 s [[attribute(3)]];    // Short2, buffer 2, y
    float3 p [[attribute(4)]];  // Float3 packed at 8, buffer 2, y
    float4 q [[attribute(5)]];  // UInt1010102Normalized, buffer 2, y
};

kernel void c_stagein(StageFormats in [[stage_in]], device uint *o [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    device uint *w = o + 16 * (gid.y * grid.x + gid.x);
    uint4 f = as_type<uint4>(in.f);
    uint2 h = as_type<uint2>(in.h);
    uint4 n = uint4(rint(in.n * 255.0f));
    uint3 p = as_type<uint3>(in.p);
    uint4 q = uint4(rint(in.q * float4(1023.0f, 1023.0f, 1023.0f, 3.0f)));
    w[0] = f.x;
    w[1] = f.y;
    w[2] = f.z;
    w[3] = f.w;
    w[4] = h.x;
    w[5] = h.y;
    w[6] = n.x;
    w[7] = n.y;
    w[8] = n.z;
    w[9] = n.w;
    w[10] = uint(in.s.x);
    w[11] = uint(in.s.y);
    w[12] = p.x;
    w[13] = p.y;
    w[14] = p.z;
    w[15] = q.x | q.y << 10 | q.z << 20 | q.w << 30;
}

struct StageWord {
    uint4 a [[attribute(0)]];  // UInt4 of buffer 1, under each step function
};

kernel void c_stagein_step(StageWord in [[stage_in]], device uint4 *o [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    o[gid.y * grid.x + gid.x] = in.a;
}

// Explicit-layout imageblocks ("imageblock"). Borealis lays an Apple-compiled kernel's imageblock
// out 32 by 32 samples of its sample size (GPU_ARCH_LD_MD field 0). Each thread writes its own
// sample, then reads another thread's after the imageblock barrier, so a wrong sample stride,
// layout or in-sample offset reads the wrong bytes.
struct IbHalf { half v; };                  // 2-byte samples
struct IbFloat { float v; };                // 4
struct IbPair { float2 v; };                // 8
struct IbMix { half4 c; float d; };         // 16
struct IbWide { float4 a; float4 b; };      // 32

kernel void c_ib2(imageblock<IbHalf, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                  ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]],
                  uint2 grid [[threads_per_grid]]) {
    ib.data(lid)->v = half(gid.x + 2u * gid.y);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    o[gid.y * grid.x + gid.x] = uint(float(ib.data(lid ^ ushort2(0, 1))->v));
}

kernel void c_ib4(imageblock<IbFloat, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                  ushort2 lid [[thread_position_in_threadgroup]], ushort2 size [[threads_per_threadgroup]],
                  uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    ib.data(lid)->v = float(gid.x * 100u + gid.y);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    o[gid.y * grid.x + gid.x] = uint(ib.data(size - ushort2(1, 1) - lid)->v);
}

kernel void c_ib8(imageblock<IbPair, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                  ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]],
                  uint2 grid [[threads_per_grid]]) {
    ib.data(lid)->v = float2(gid);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    float2 v = ib.data(lid ^ ushort2(1, 1))->v;
    o[gid.y * grid.x + gid.x] = uint(v.x) | uint(v.y) << 16;
}

kernel void c_ib16(imageblock<IbMix, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                   ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]],
                   uint2 grid [[threads_per_grid]]) {
    threadgroup_imageblock IbMix *p = ib.data(lid);
    p->c = half4(half(lid.x), half(lid.y), 3.0h, 1.0h);
    p->d = float(gid.x * 7u + gid.y);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock IbMix *q = ib.data(lid ^ ushort2(1, 0));
    o[gid.y * grid.x + gid.x] = uint(q->d) | uint(q->c.x) << 12 | uint(q->c.y) << 18 | uint(q->c.z) << 24
                                | uint(q->c.w) << 28;
}

// Square threadgroups: each thread reads the sample of its transposed coordinates.
kernel void c_ib32(imageblock<IbWide, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                   ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]],
                   uint2 grid [[threads_per_grid]]) {
    threadgroup_imageblock IbWide *p = ib.data(lid);
    p->a = float4(float(gid.x), float(gid.y), float(lid.x), float(lid.y));
    p->b = float4(float(gid.x * gid.y), 5.0f, 6.0f, 7.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock IbWide *q = ib.data(lid.yx);
    uint i = gid.y * grid.x + gid.x;
    o[2 * i] = uint(q->a.x) | uint(q->a.y) << 8 | uint(q->a.z) << 16 | uint(q->a.w) << 24;
    o[2 * i + 1] = uint(q->b.x) | uint(q->b.y) << 16 | uint(q->b.z) << 20 | uint(q->b.w) << 24;
}

// An imageblock beside a threadgroup memory argument, and beside static threadgroup memory (CT).
kernel void c_ib_tg(imageblock<IbFloat, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                    threadgroup float *t [[threadgroup(0)]], ushort2 lid [[thread_position_in_threadgroup]],
                    uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]],
                    ushort li [[thread_index_in_threadgroup]]) {
    ib.data(lid)->v = float(gid.x);
    t[li] = float(gid.y);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock | mem_flags::mem_threadgroup);
    o[gid.y * grid.x + gid.x] = uint(ib.data(lid ^ ushort2(1, 1))->v + t[li ^ 1]);
}

kernel void c_ib_tgs(imageblock<IbFloat, imageblock_layout_explicit> ib, device uint *o [[buffer(0)]],
                     ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]],
                     uint2 grid [[threads_per_grid]], ushort li [[thread_index_in_threadgroup]]) {
    threadgroup float t[256];
    ib.data(lid)->v = float(gid.x);
    t[li] = float(gid.y);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock | mem_flags::mem_threadgroup);
    o[gid.y * grid.x + gid.x] = uint(ib.data(lid ^ ushort2(1, 1))->v + t[li ^ 1]);
}

// Block-slice stores, as Core Animation's variable blur makes them: once the threadgroup has filled
// its imageblock, its first thread writes the imageblock's field to the texture at the threadgroup's
// origin, one texel per sample (a texture2d::write of an imageblock slice).
struct IbTex { half4 c; };

kernel void c_bw(imageblock<IbTex, imageblock_layout_explicit> ib, texture2d<half, access::write> out [[texture(1)]],
                 constant float &scale [[buffer(0)]], ushort2 lid [[thread_position_in_threadgroup]],
                 ushort2 gid [[thread_position_in_grid]]) {
    threadgroup_imageblock IbTex *cell = ib.data(lid);
    cell->c = half4(half3(float3(float(gid.x), float(gid.y), float(lid.x + lid.y)) * scale), 1.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (all(lid == ushort2(0, 0))) {
        out.write(ib.slice(cell->c), gid);
    }
}

// The same texels by a plain texture write.
kernel void c_bw_plain(texture2d<half, access::write> out [[texture(1)]], constant float &scale [[buffer(0)]],
                       ushort2 gid [[thread_position_in_grid]]) {
    out.write(half4(half3(float3(float(gid.x), float(gid.y), 0.0f) * scale), 1.0h), gid);
}

// Ordering by what a kernel reaches past its bound slots. c_spin_store stores through the address
// its argument buffer holds, after `spin` rounds of a linear congruential step per thread, so a
// later dispatch the encoder did not order after it reads the destination's poison.
struct CAddr { device uint *dst; };

kernel void c_spin_store(constant CAddr &a [[buffer(0)]], constant uint &spin [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    uint v = i;
    for (uint k = 0; k < spin; k++) {
        v = v * 1664525u + 1013904223u;
    }
    a.dst[i] = v;
}

// Copies between the two addresses its argument buffer holds, flipping bits on the way.
struct CPair { device const uint *src; device uint *dst; };

kernel void c_chase_copy(constant CPair &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    a.dst[i] = a.src[i] ^ 0x5a5a5a5au;
}

// Occupancy: 1024-thread groups of kernels that keep many values live per thread. Every chip the
// native path takes allocates registers as threads use them, with no split of its register file by
// register count, so a group of 1024 runs whatever the kernel's register count. The case dispatches
// 32x32 groups, swaps values across each group through threadgroup memory after a barrier, and
// checks every word.
template <uint N>
static uint c_occ_values(device const uint *src, uint i, uint l) {
    uint v[N];
#pragma unroll
    for (uint k = 0; k < N; k++) v[k] = src[(i * 7 + k * 13) & 4095] * (k + 1) + l;
#pragma unroll
    for (uint r = 0; r < 4; r++) {
#pragma unroll
        for (uint k = 0; k < N; k++) v[k] = v[k] * 1664525u + v[(k + 17) % N] + r;
    }
    uint acc = 0;
#pragma unroll
    for (uint k = 0; k < N; k++) acc ^= v[k] << (k & 15);
    return acc;
}

kernel void c_occ64(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                    uint2 g [[thread_position_in_grid]], uint2 n [[threads_per_grid]],
                    uint l [[thread_index_in_threadgroup]]) {
    threadgroup uint tg[1024];
    uint acc = c_occ_values<64>(src, g.y * n.x + g.x, l);
    tg[l] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dst[g.y * n.x + g.x] = tg[1023 - l] ^ acc;
}

kernel void c_occ120(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                     uint2 g [[thread_position_in_grid]], uint2 n [[threads_per_grid]],
                     uint l [[thread_index_in_threadgroup]]) {
    threadgroup uint tg[1024];
    uint acc = c_occ_values<120>(src, g.y * n.x + g.x, l);
    tg[l] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dst[g.y * n.x + g.x] = tg[1023 - l] ^ acc;
}

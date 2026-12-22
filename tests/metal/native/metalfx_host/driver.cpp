// x86Sim: run host/metalfx/mfx_kernels.metal and mfx_fsr2.metal on the CPU (metalfx_host.h) for
// tests/metal/native/test_metalfx.py.
//   driver JOB OUT
// JOB (little endian): "MFXJ", u32 ntex, then per texture u32 id, w, h, float4 texels (w*h*16 bytes); u32 ndispatch,
// then per dispatch u32 namelen, name, u32 nslots, u32 slot texture ids (0xffffffff: none), u32 paramlen, params,
// u32 grid w, h. OUT: "MFXO", u32 ntex, the textures in the JOB's format after every dispatch ran in order.
// A "MFX2" JOB adds u32 nbuf and per buffer u32 id, nbytes and the bytes after the textures, and u32 nbufslots and the slot buffer ids after each dispatch's texture slots (slot 1 is
// [[buffer(1)]]); its OUT is "MFXP": the textures as in "MFXO", then u32 nbuf and per buffer u32 id, nbytes, bytes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace msl {
#include "metalfx_host.h"
#include "mfx_kernels.metal"
#include "mfx_fsr2.metal"
}

using msl::HostDepth;
using msl::HostImage;
using msl::HostTex;
using msl::uint2;

static std::vector<uint8_t> job;
static size_t pos;

static uint32_t u32()
{
    if (pos + 4 > job.size()) { std::fprintf(stderr, "driver: short job\n"); std::exit(2); }
    uint32_t v;
    std::memcpy(&v, &job[pos], 4);
    pos += 4;
    return v;
}

int main(int argc, char** argv)
{
    if (argc != 3) { std::fprintf(stderr, "usage: driver JOB OUT\n"); return 2; }
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) { std::perror(argv[1]); return 2; }
    for (int c; (c = std::fgetc(f)) != EOF;) job.push_back(uint8_t(c));
    std::fclose(f);
    if (job.size() < 4 || (std::memcmp(job.data(), "MFXJ", 4) && std::memcmp(job.data(), "MFX2", 4))) {
        std::fprintf(stderr, "driver: not a job\n");
        return 2;
    }
    bool v2 = !std::memcmp(job.data(), "MFX2", 4);
    pos = 4;
    std::map<uint32_t, HostImage> tex;
    std::vector<uint32_t> order;
    for (uint32_t n = u32(); n--;) {
        uint32_t id = u32();
        HostImage& im = tex[id];
        im.w = u32();
        im.h = u32();
        im.px.resize(size_t(im.w) * im.h);
        size_t bytes = im.px.size() * 16;
        if (pos + bytes > job.size()) { std::fprintf(stderr, "driver: short texture\n"); return 2; }
        std::memcpy(im.px.data(), &job[pos], bytes);
        pos += bytes;
        order.push_back(id);
    }
    std::map<uint32_t, std::vector<uint32_t>> buf;
    std::vector<uint32_t> border;
    if (v2) {
        for (uint32_t n = u32(); n--;) {
            uint32_t id = u32(), bytes = u32();
            if (bytes % 4 || pos + bytes > job.size()) { std::fprintf(stderr, "driver: bad buffer\n"); return 2; }
            std::vector<uint32_t>& b = buf[id];
            b.resize(bytes / 4);
            std::memcpy(b.data(), &job[pos], bytes);
            pos += bytes;
            border.push_back(id);
        }
    }
    for (uint32_t n = u32(); n--;) {
        uint32_t len = u32();
        std::string name(reinterpret_cast<const char*>(&job[pos]), len);
        pos += len;
        std::vector<HostImage*> slot;
        for (uint32_t k = u32(); k--;) {
            uint32_t id = u32();
            slot.push_back(id == 0xffffffffu ? nullptr : &tex.at(id));
        }
        std::vector<uint32_t*> bslot;
        if (v2) {
            for (uint32_t k = u32(); k--;) {
                uint32_t id = u32();
                bslot.push_back(id == 0xffffffffu ? nullptr : buf.at(id).data());
            }
        }
        uint32_t plen = u32();
        std::vector<uint8_t> prm(job.begin() + pos, job.begin() + pos + plen);
        pos += plen;
        uint32_t gw = u32(), gh = u32();
        auto T = [&](size_t i) { return HostTex{slot.at(i)}; };
        auto D = [&](size_t i) { return HostDepth{slot.at(i)}; };
        auto B = [&](size_t i) { return bslot.at(i); };
        auto P = [&](auto* p) {
            if (prm.size() != sizeof(*p)) { std::fprintf(stderr, "driver: %s: %zu-byte params, want %zu\n", name.c_str(), prm.size(), sizeof(*p)); std::exit(2); }
            std::memcpy(p, prm.data(), sizeof(*p));
        };
        msl::MFXSpatialParams sp;
        msl::MFXTemporalParams tp;
        msl::MFXInterpParams ip;
        msl::MFXDenoiseParams dp;
        msl::MFXFsr2Params fp;
        for (uint32_t y = 0; y < gh; y++) {
            for (uint32_t x = 0; x < gw; x++) {
                uint2 g(x, y);
                if (name == "mfx_spatial_upscale") { P(&sp); msl::mfx_spatial_upscale(T(0), T(1), sp, g); }
                else if (name == "mfx_spatial_sharpen") { P(&sp); msl::mfx_spatial_sharpen(T(0), T(1), sp, g); }
                else if (name == "mfx_temporal") { P(&tp); msl::mfx_temporal(T(0), D(1), T(2), T(3), T(4), T(5), T(6), T(7), tp, g); }
                else if (name == "mfx_temporal_cdepth") { P(&tp); msl::mfx_temporal_cdepth(T(0), T(1), T(2), T(3), T(4), T(5), T(6), T(7), tp, g); }
                else if (name == "mfx_interpolate") { P(&ip); msl::mfx_interpolate(T(0), T(1), D(2), T(3), T(4), T(5), T(6), ip, g); }
                else if (name == "mfx_interpolate_cdepth") { P(&ip); msl::mfx_interpolate_cdepth(T(0), T(1), T(2), T(3), T(4), T(5), T(6), ip, g); }
                else if (name == "mfx_denoise") { P(&dp); msl::mfx_denoise(T(0), D(1), T(2), T(3), T(4), T(5), T(6), T(7), T(8), T(9), dp, g); }
                else if (name == "mfx_denoise_cdepth") { P(&dp); msl::mfx_denoise_cdepth(T(0), T(1), T(2), T(3), T(4), T(5), T(6), T(7), T(8), T(9), dp, g); }
                else if (name == "fsr2_clear") { P(&fp); msl::fsr2_clear(T(0), fp, g); }
                else if (name == "fsr2_clear_depth") { P(&fp); msl::fsr2_clear_depth(B(1), fp, g); }
                else if (name == "fsr2_pyramid") { P(&fp); msl::fsr2_pyramid(T(0), T(1), T(2), T(3), T(4), T(5), fp, g); }
                else if (name == "fsr2_reconstruct") { P(&fp); msl::fsr2_reconstruct(T(0), D(1), T(2), T(3), T(4), T(5), T(6), B(1), fp, g); }
                else if (name == "fsr2_reconstruct_cdepth") { P(&fp); msl::fsr2_reconstruct_cdepth(T(0), T(1), T(2), T(3), T(4), T(5), T(6), B(1), fp, g); }
                else if (name == "fsr2_depth_clip") { P(&fp); msl::fsr2_depth_clip(T(0), T(1), T(2), T(3), T(4), T(5), T(6), T(7), T(8), B(1), fp, g); }
                else if (name == "fsr2_lock") { P(&fp); msl::fsr2_lock(T(0), T(1), B(1), fp, g); }
                else if (name == "fsr2_accumulate") { P(&fp); msl::fsr2_accumulate(T(0), T(1), T(2), T(3), T(4), T(5), T(6), T(7), T(8), T(9), T(10), T(11), T(12), T(13), T(14), fp, g); }
                else { std::fprintf(stderr, "driver: unknown kernel %s\n", name.c_str()); return 2; }
            }
        }
    }
    FILE* o = std::fopen(argv[2], "wb");
    if (!o) { std::perror(argv[2]); return 2; }
    uint32_t n = uint32_t(order.size());
    std::fwrite(v2 ? "MFXP" : "MFXO", 1, 4, o);
    std::fwrite(&n, 4, 1, o);
    for (uint32_t id : order) {
        HostImage& im = tex[id];
        std::fwrite(&id, 4, 1, o);
        std::fwrite(&im.w, 4, 1, o);
        std::fwrite(&im.h, 4, 1, o);
        std::fwrite(im.px.data(), 16, im.px.size(), o);
    }
    if (v2) {
        uint32_t nb = uint32_t(border.size());
        std::fwrite(&nb, 4, 1, o);
        for (uint32_t id : border) {
            std::vector<uint32_t>& b = buf[id];
            uint32_t bytes = uint32_t(b.size() * 4);
            std::fwrite(&id, 4, 1, o);
            std::fwrite(&bytes, 4, 1, o);
            std::fwrite(b.data(), 4, b.size(), o);
        }
    }
    return std::fclose(o) ? 2 : 0;
}

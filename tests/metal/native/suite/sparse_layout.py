"""A sparse texture's tiles and mip tail on Apple's GPU: the rule of host/metalhostd/vkmtl_sparse_carrier.h
(vkmtl_sparse_layout_of), which libsimshim reports, metalhostd sends and mtlvk checks against the device."""
from collections import namedtuple

Layout = namedtuple("Layout", "tile_w tile_h first_mipmap_in_tail tail_bytes device_first device_tail")


def _log2_up(v):
    n = 0
    while (1 << n) < v:
        n += 1
    return n


def layout(bytes_per_block, block_w, block_h, width, height, levels, page=16384, compressed=False, type3d=False):
    """A Layout (texels and bytes), or the reason the device cannot hold the texture as Metal maps it (str)."""
    b = bytes_per_block
    if not b or b & (b - 1) or b > 256 or not block_w or not block_h or not levels:
        return "a texel size that is not a power of two up to 256 bytes"
    if page not in (16384, 65536, 262144):
        return "page size not 16, 64 or 256 KiB"
    n = _log2_up(16384 // b)
    tw, th = 1 << ((n + 1) // 2), 1 << (n // 2)
    grow = _log2_up(page // 16384) // 2
    tile_w, tile_h = (tw << grow) * block_w, (th << grow) * block_h
    wel, hel = -(-width // block_w), -(-height // block_h)
    pot = pot_page = mid = 0
    pw, ph = width, height
    while True:
        we, he = -(-pw // block_w), -(-ph // block_h)
        if we < tw or he < th:
            break
        if we >= tw << grow and he >= th << grow and pot_page == pot:
            pot_page += 1
        elif pot < levels:
            mid += -(-we // tw) * -(-he // th) * 16384
        pw, ph = max(pw >> 1, 1), max(ph >> 1, 1)
        pot += 1
    first = min(pot, levels)
    metal_first = min(pot_page, levels)
    if metal_first == levels:
        return Layout(tile_w, tile_h, metal_first, 0, first, 0)
    if type3d:
        return "a 3D texture with a mip tail"
    device_tail = 0
    if first < levels:
        if compressed:
            potw, poth = (1 << _log2_up(wel)) >> first, (1 << _log2_up(hel)) >> first
        else:
            potw, poth = 1 << _log2_up(max(wel >> first, 1)), 1 << _log2_up(max(hel >> first, 1))
        total = 0
        for _ in range(first, levels):
            potw, poth = max(potw, 1), max(poth, 1)
            total = (total + b * potw * poth + 63) & ~63
            potw >>= 1
            poth >>= 1
        device_tail = -(-total // 16384) * 16384
    return Layout(tile_w, tile_h, metal_first, -(-(mid + device_tail) // page) * page, first, device_tail)

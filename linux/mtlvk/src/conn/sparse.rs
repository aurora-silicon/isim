//! x86Sim Metal 4 sparse: Metal 3 sparse heaps and their textures, placement sparse textures and buffers, and the
//! mapping changes of both (resource state encoders, `MTL4CommandQueue`'s mapping updates).
//!
//! Wire (requests 76-79 and commands 95-96 are this module's; host/metalhostd/vkmtl_proto.h states them):
//! * `SPARSE_POOL_NEW` (76) `{u64 id, u64 size, u32 pageSize, u32 kind}` -> `{i32 status, u32 pad, err}`: a heap's
//!   pool, sparse memory of its own (`Device::new_sparse_memory`). Kind 1 is a Metal 3 sparse heap, which hands out
//!   its pages itself; kind 2 a placement heap, whose pages each update names.
//! * `SPARSE_TEX_NEW` (77) `{u64 id, u32 pageSize, u32 pad, vkmtl_texdesc}` -> `{i32 status, u32 firstMipmapInTail,
//!   u64 gpuResourceID, u64 tailSizeInBytes, u32 tileW, u32 tileH, u32 tileD, u32 pad, err}`: a sparse texture,
//!   every tile unmapped (`Device::new_sparse_texture`).
//! * `SPARSE_BUF_NEW` (78) `{u64 id, u64 length, u64 options, u32 pageSize, u32 pad}` -> `{i32 status, u32 pad,
//!   u64 gpuAddress, err}`: a placement sparse buffer (`Device::new_sparse_block`).
//! * `SPARSE_POOL_USED` (79) `{u64 pool}` -> `{i32 status, u32 pad, u64 usedBytes}`: a kind 1 pool's pages in use.
//! * `C_SPARSE_TEXTURE` (95) and `C_SPARSE_BUFFER` (96): mapping changes, between encoders. The work before one is
//!   committed and waited for, the change bound (`Device::bind_sparse`, which waits for the bind), and the command
//!   buffer goes on, so each change lands after every command before it and before every command after it.
//! A refusal is an `err` (u32 length, then the text), empty where the request succeeded.
//!
//! The tile and mip tail rule is `vkmtl_sparse_layout_of` (host/metalhostd/vkmtl_sparse_carrier.h), which libsimshim
//! answers Metal's queries with: a tile is the texels one page holds on Apple's GPU, a 16 KiB hardware tile (2^n
//! blocks, the wider axis taking the odd power of two) grown 2x2 for 64 KiB pages and 4x4 for 256 KiB ones. The device
//! (Borealis) lays a sparse image the same way: its sparse block is 2x2 hardware tiles, and it binds each hardware
//! tile on its own, so a Metal tile binds as its hardware tiles, in raster order from the page's first byte. Metal's
//! mip tail starts at the first level smaller than a tile; the device's at the first level smaller than a hardware
//! tile. A slice's Metal tail is the hardware tiles of the levels between the two, in level then raster order, then
//! the device's own tail of the slice (one per slice, `tailStride` bytes apart), rounded up to whole pages. A texture
//! the device lays out otherwise is refused by name at its make, never mapped by a guess.
//!
//! Refused by name: a device without sparse binding, sparse buffers or the residency strictness Metal's sparse tier 1
//! needs (a tile no memory backs reads zero, writes to it are dropped); a texture whose kind or sample count the
//! device has no sparse residency for; a 3D texture with a mip tail; a texel size that is not a power of two up to 256
//! bytes; a page size other than 16, 64 or 256 KiB; a device layout other than the rule's.
use super::*;
use metal2vulkan_runtime::{SparseBind, SparseLayout, SparseMemory};

/// HELLO also controls the carrier heap used by supportsPlacementSparse. A heap
/// alone can succeed even when every sparse buffer or unmapped read would fail.
pub(super) fn offered(support: Option<metal2vulkan_runtime::SparseSupport>) -> bool {
    support.is_some_and(|s| s.buffer && s.non_resident_strict)
}

/// Bytes of a hardware tile (one GPU page).
const HW: u64 = 16384;
/// The device's sparse block: 2x2 hardware tiles.
const DEVICE_BLOCK: u64 = 65536;

fn log2_up(v: u64) -> u32 {
    let mut n = 0;
    while (1u64 << n) < v {
        n += 1;
    }
    n
}

/// A sparse texture's tiles and tail by `vkmtl_sparse_layout_of`'s rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Layout {
    /// Metal's tile, in texels.
    pub tile_w: u32,
    pub tile_h: u32,
    /// Metal's `firstMipmapInTail`.
    pub first: u32,
    /// One slice's Metal tail, in bytes (`tailSizeInBytes`).
    pub tail_bytes: u64,
    /// The device's first level in its tail (`imageMipTailFirstLod`).
    pub device_first: u32,
    /// One slice's device tail, in bytes (16 KiB aligned): the tail stride.
    pub device_tail: u64,
    /// The hardware tile, in blocks.
    pub hw_w: u32,
    pub hw_h: u32,
    /// Hardware tiles per Metal tile along each axis (1, 2 or 4).
    pub grow: u32,
}

/// `vkmtl_sparse_layout_of`: the layout of a texture of `bpb` bytes per block of `bw` x `bh` texels, `width` x `height`
/// texels and `levels` levels, at `page` bytes a page; or why the device cannot hold it as Metal maps it.
pub(super) fn layout(bpb: u32, bw: u32, bh: u32, width: u64, height: u64, levels: u32, page: u32, compressed: bool, type3d: bool) -> Result<Layout, &'static str> {
    if bpb == 0 || !bpb.is_power_of_two() || bpb > 256 || bw == 0 || bh == 0 || levels == 0 {
        return Err("a texel size that is not a power of two up to 256 bytes");
    }
    if ![16384, 65536, 262144].contains(&page) {
        return Err("page size not 16, 64 or 256 KiB");
    }
    let (bw, bh) = (bw as u64, bh as u64);
    let n = log2_up(HW / bpb as u64);
    let (tw, th) = (1u64 << n.div_ceil(2), 1u64 << (n / 2));
    let grow = log2_up(page as u64 / HW) / 2;
    let (wel, hel) = (width.div_ceil(bw), height.div_ceil(bh));
    let (mut pot, mut pot_page, mut mid) = (0u32, 0u32, 0u64);
    let (mut pw, mut ph) = (width, height);
    loop {
        let (we, he) = (pw.div_ceil(bw), ph.div_ceil(bh));
        if we < tw || he < th {
            break;
        }
        if we >= tw << grow && he >= th << grow && pot_page == pot {
            pot_page += 1;
        } else if pot < levels {
            mid += we.div_ceil(tw) * he.div_ceil(th) * HW;
        }
        pw = (pw >> 1).max(1);
        ph = (ph >> 1).max(1);
        pot += 1;
    }
    let device_first = pot.min(levels);
    let first = pot_page.min(levels);
    let mut out = Layout {
        tile_w: ((tw << grow) * bw) as u32,
        tile_h: ((th << grow) * bh) as u32,
        first,
        tail_bytes: 0,
        device_first,
        device_tail: 0,
        hw_w: tw as u32,
        hw_h: th as u32,
        grow: 1 << grow,
    };
    if first == levels {
        return Ok(out);
    }
    if type3d {
        return Err("a 3D texture with a mip tail");
    }
    if device_first < levels {
        let (mut potw, mut poth) = if compressed {
            ((1u64 << log2_up(wel)) >> device_first, (1u64 << log2_up(hel)) >> device_first)
        } else {
            (1u64 << log2_up((wel >> device_first).max(1)), 1u64 << log2_up((hel >> device_first).max(1)))
        };
        let mut bytes = 0u64;
        for _ in device_first..levels {
            potw = potw.max(1);
            poth = poth.max(1);
            bytes = (bytes + bpb as u64 * potw * poth).next_multiple_of(64);
            potw >>= 1;
            poth >>= 1;
        }
        out.device_tail = bytes.next_multiple_of(HW);
    }
    out.tail_bytes = (mid + out.device_tail).next_multiple_of(page as u64);
    Ok(out)
}

/// What one 16 KiB unit of a resource binds: a hardware tile of a level and layer (texels), a range of the device's
/// tail (its opaque offset), or a buffer's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unit {
    Texels { level: u32, layer: u32, offset: [u32; 3], extent: [u32; 3] },
    Tail { offset: u64, size: u64 },
    Buffer { offset: u64, size: u64 },
}

/// A tile's mapping: a pool's memory at a byte offset. `owned`: a kind 1 pool's page this tile took, which goes back
/// to the pool when the tile lets it go (a mapping copied from one is the source's).
#[derive(Clone)]
struct Map {
    pool: u64,
    memory: SparseMemory,
    offset: u64,
    owned: bool,
}

struct Pool {
    memory: SparseMemory,
    page: u64,
    kind: u32,
    /// Kind 1: the pages no tile holds, the next one last.
    free: Vec<u64>,
    pages: u64,
}

/// A tile key: level, slice, x, y, z (tiles); a tail page is level `TAIL`, x the page.
type Key = (u32, u32, u64, u64, u64);
const TAIL: u32 = u32::MAX;

/// What a sparse texture's tiles bind: its descriptor and layout.
#[derive(Clone, Copy)]
struct Rule {
    desc: TextureDescriptor,
    layout: Layout,
    page: u64,
    slices: u32,
    /// The device's tail's opaque offset; a slice's lies `layout.device_tail` bytes past the one before.
    tail_base: u64,
    /// Block size in texels.
    block: [u32; 2],
}

struct Tex {
    texture: Texture,
    rule: Rule,
    tiles: HashMap<Key, Map>,
}

struct Buf {
    buffer: Buffer,
    page: u64,
    tiles: u64,
    map: HashMap<u64, Map>,
}

#[derive(Default)]
pub(super) struct Sparse {
    pools: HashMap<u64, Pool>,
    textures: HashMap<u64, Tex>,
    buffers: HashMap<u64, Buf>,
}

impl Sparse {
    /// There is no sparse texture or buffer.
    pub(super) fn none(&self) -> bool {
        self.textures.is_empty() && self.buffers.is_empty()
    }
}

impl Rule {
    fn level_extent(&self, level: u32) -> [u64; 3] {
        let d = &self.desc;
        let depth = if d.texture_type == TextureType::Type3D { (d.depth as u64 >> level).max(1) } else { 1 };
        [(d.width as u64 >> level).max(1), (d.height as u64 >> level).max(1), depth]
    }

    /// A level's grid of Metal tiles.
    fn grid(&self, level: u32) -> [u64; 3] {
        let [w, h, d] = self.level_extent(level);
        [w.div_ceil(self.layout.tile_w as u64), h.div_ceil(self.layout.tile_h as u64), d]
    }

    /// One hardware tile's unit: column `hx`, row `hy` of `level`'s hardware tiles, at depth `z` of `slice`; `None` past
    /// the level's edge.
    fn hw_unit(&self, level: u32, slice: u32, hx: u64, hy: u64, z: u64) -> Option<Unit> {
        let [w, h, _] = self.level_extent(level);
        let (tw, th) = (self.layout.hw_w as u64 * self.block[0] as u64, self.layout.hw_h as u64 * self.block[1] as u64);
        let (ox, oy) = (hx * tw, hy * th);
        if ox >= w || oy >= h {
            return None;
        }
        let volume = self.desc.texture_type == TextureType::Type3D;
        Some(Unit::Texels {
            level,
            layer: if volume { 0 } else { slice },
            offset: [ox as u32, oy as u32, if volume { z as u32 } else { 0 }],
            extent: [tw.min(w - ox) as u32, th.min(h - oy) as u32, 1],
        })
    }

    /// The units one tile maps, each with its byte offset in the tile's page.
    fn units(&self, key: Key) -> Vec<(Unit, u64)> {
        let (level, slice, x, y, z) = key;
        let mut out = Vec::new();
        if level == TAIL {
            let per = self.page / HW;
            let all = self.tail_units(slice);
            for (i, unit) in all.into_iter().enumerate().skip((x * per) as usize).take(per as usize) {
                out.push((unit, (i as u64 - x * per) * HW));
            }
            return out;
        }
        let g = self.layout.grow as u64;
        for j in 0..g {
            for i in 0..g {
                if let Some(unit) = self.hw_unit(level, slice, x * g + i, y * g + j, z) {
                    out.push((unit, (j * g + i) * HW));
                }
            }
        }
        out
    }

    /// A slice's Metal tail, unit by unit: the hardware tiles of the levels from Metal's tail to the device's, then the
    /// device's tail of the slice.
    fn tail_units(&self, slice: u32) -> Vec<Unit> {
        let mut out = Vec::new();
        let levels = self.desc.mipmap_level_count;
        for level in self.layout.first..self.layout.device_first.min(levels) {
            let [w, h, _] = self.level_extent(level);
            let (tw, th) = (self.layout.hw_w as u64 * self.block[0] as u64, self.layout.hw_h as u64 * self.block[1] as u64);
            for hy in 0..h.div_ceil(th) {
                for hx in 0..w.div_ceil(tw) {
                    out.extend(self.hw_unit(level, slice, hx, hy, 0));
                }
            }
        }
        let stride = self.layout.device_tail;
        for k in 0..stride / HW {
            out.push(Unit::Tail { offset: self.tail_base + slice as u64 * stride + k * HW, size: HW });
        }
        out
    }

    /// The tiles `region` (tiles: x, y, z, w, h, d) of `level` and `slice` names, in raster order, each with its index
    /// in that order; a level at or past Metal's tail names the slice's tail pages. Clipped to the level's grid; a
    /// level or slice past the texture's names none.
    fn region(&self, level: u32, slice: u32, region: [u64; 6]) -> Vec<(Key, u64)> {
        if slice >= self.slices || level >= self.desc.mipmap_level_count {
            return Vec::new();
        }
        if level >= self.layout.first {
            return (0..self.layout.tail_bytes / self.page).map(|p| ((TAIL, slice, p, 0, 0), p)).collect();
        }
        let grid = self.grid(level);
        let [x0, y0, z0, w, h, d] = region;
        let mut out = Vec::new();
        let mut i = 0u64;
        for z in z0..z0.saturating_add(d) {
            for y in y0..y0.saturating_add(h) {
                for x in x0..x0.saturating_add(w) {
                    if x < grid[0] && y < grid[1] && z < grid[2] {
                        out.push(((level, slice, x, y, z), i));
                    }
                    i += 1;
                }
            }
        }
        out
    }
}

/// The units of a buffer's tile `t`.
fn buffer_units(page: u64, t: u64) -> Vec<(Unit, u64)> {
    vec![(Unit::Buffer { offset: t * page, size: page }, 0)]
}

/// A change of bindings: a resource, a unit and what it binds to.
type Change = (u64, Unit, Option<(SparseMemory, u64)>);

/// The changes that bind `units` of `res` to `map` (or unbind them).
fn changes(res: u64, units: Vec<(Unit, u64)>, map: Option<&Map>, out: &mut Vec<Change>) {
    for (unit, at) in units {
        out.push((res, unit, map.map(|m| (m.memory.clone(), m.offset + at))));
    }
}

fn pixel_block(device: &Device, pf: PixelFormat) -> (u32, u32, u32, bool) {
    let info = device.pixel_format_info(pf.as_raw() as u64);
    if info.flags & 0x400 != 0 {
        (info.words[0] as u32, info.words[1] as u32, info.words[2] as u32, !info.name.contains("422"))
    } else {
        (info.words[0] as u32, 1, 1, false)
    }
}

fn slices(d: &TextureDescriptor) -> u32 {
    match d.texture_type {
        TextureType::Cube => 6,
        TextureType::CubeArray => 6 * d.array_length,
        TextureType::Type2DArray | TextureType::Type2DMultisampleArray => d.array_length,
        _ => 1,
    }
}

/// Where the device lays a sparse texture otherwise than `ours` says: its block, its tail's first level and size.
pub(super) fn device_differs(ours: &Layout, block: [u32; 2], layers: u64, levels: u32, dev: &SparseLayout) -> Option<String> {
    let granule = [2 * ours.hw_w * block[0], 2 * ours.hw_h * block[1], 1];
    if dev.block_bytes != DEVICE_BLOCK || dev.granularity != granule {
        return Some(format!("the device's sparse block is {:?} texels of {} bytes, not {granule:?} of {DEVICE_BLOCK}", dev.granularity, dev.block_bytes));
    }
    if dev.mip_tail_first_lod != ours.device_first {
        return Some(format!("the device's mip tail starts at level {}, not {}", dev.mip_tail_first_lod, ours.device_first));
    }
    let tail = if ours.device_first < levels { (ours.device_tail * layers).next_multiple_of(DEVICE_BLOCK) } else { 0 };
    if dev.mip_tail_size != tail {
        return Some(format!("the device's mip tail is {} bytes, not {tail}", dev.mip_tail_size));
    }
    if ours.device_first < levels && layers > 1 && !dev.single_mip_tail {
        return Some("the device keeps a mip tail per layer".into());
    }
    None
}

impl State {
    /// Requests 76-79.
    pub(super) fn sparse_request(&mut self, op: u32, r: &mut Rd) -> Vec<u8> {
        let mut w = Wr::default();
        match op {
            SPARSE_POOL_NEW => {
                let (id, size, page, kind) = (r.u64(), r.u64(), r.u32(), r.u32());
                match self.sparse_pool_new(id, size, page, kind) {
                    Ok(()) => w.i32(0).u32(0).text(""),
                    Err(e) => self.sparse_refused(w.i32(-1).u32(0), "SPARSE_POOL_NEW", id, &e),
                };
            }
            SPARSE_TEX_NEW => {
                let (id, page, _) = (r.u64(), r.u32(), r.u32());
                match self.sparse_tex_new(id, page, r) {
                    Ok((rid, l)) => {
                        w.i32(0).u32(l.first).u64(rid).u64(l.tail_bytes).u32(l.tile_w).u32(l.tile_h).u32(1).u32(0).text("");
                    }
                    Err(e) => {
                        self.sparse_refused(w.i32(-1).u32(0).u64(0).u64(0).u32(0).u32(0).u32(0).u32(0), "SPARSE_TEX_NEW", id, &e);
                    }
                }
            }
            SPARSE_BUF_NEW => {
                let (id, length, _options, page, _) = (r.u64(), r.u64(), r.u64(), r.u32(), r.u32());
                match self.sparse_buf_new(id, length, page) {
                    Ok(gpu) => w.i32(0).u32(0).u64(gpu).text(""),
                    Err(e) => self.sparse_refused(w.i32(-1).u32(0).u64(0), "SPARSE_BUF_NEW", id, &e),
                };
            }
            SPARSE_POOL_USED => {
                let id = r.u64();
                match self.sparse.pools.get(&id) {
                    Some(p) if p.kind == 1 => w.i32(0).u32(0).u64((p.pages - p.free.len() as u64) * p.page),
                    Some(_) => w.i32(0).u32(0).u64(0),
                    None => w.i32(-1).u32(0).u64(0),
                };
            }
            _ => unreachable!("not a sparse request: {op}"),
        }
        w.0
    }

    fn sparse_refused<'a>(&self, w: &'a mut Wr, what: &str, id: u64, e: &str) -> &'a mut Wr {
        if !crate::hang::is_lost() {
            eprintln!("mtlvk: {}{what} {id:#x} refused: {e}", super::refusal());
        }
        w.text(&format!("sparse: {e}"))
    }

    fn sparse_pool_new(&mut self, id: u64, size: u64, page: u32, kind: u32) -> Res<()> {
        if !matches!(kind, 1 | 2) || ![16384, 65536, 262144].contains(&page) {
            return Err(format!("a pool of kind {kind} and page size {page}"));
        }
        let page = page as u64;
        let len = size.max(page).next_multiple_of(page);
        let memory = self.device.new_sparse_memory(len).map_err(err("sparse memory"))?;
        let pages = len / page;
        let free = if kind == 1 { (0..pages).rev().collect() } else { Vec::new() };
        if self.log {
            eprintln!("mtlvk: sparse pool {id:#x}: kind {kind}, {pages} pages of {page} bytes");
        }
        self.sparse.pools.insert(id, Pool { memory, page, kind, free, pages });
        Ok(())
    }

    fn sparse_tex_new(&mut self, id: u64, page: u32, r: &mut Rd) -> Res<(u64, Layout)> {
        if crate::hang::is_lost() {
            return Err("device lost".into());
        }
        let support = self.device.sparse_support().ok_or("this device binds no sparse memory")?;
        if !support.non_resident_strict {
            return Err("an unmapped tile does not read zero on this device (residencyNonResidentStrict)".into());
        }
        let desc = Self::texdesc(r)?;
        let (bytes, bw, bh, compressed) = pixel_block(&self.device, desc.pixel_format);
        let samples = desc.sample_count.max(1);
        let ours = layout(bytes.saturating_mul(samples), bw, bh, desc.width as u64, desc.height as u64, desc.mipmap_level_count, page, compressed, desc.texture_type == TextureType::Type3D)
            .map_err(|e| format!("{:?} {}x{}: {e}", desc.pixel_format, desc.width, desc.height))?;
        let layers = slices(&desc);
        let (t, dev) = self.indexed(id, desc.pixel_format, desc.usage, |s, i| s.device.new_sparse_texture(&desc, i).map_err(err("new_sparse_texture")))?;
        if let Some(why) = device_differs(&ours, [bw, bh], layers as u64, desc.mipmap_level_count, &dev) {
            self.hold_index(id, IndexClass::Texture, None);
            return Err(format!("{:?} {}x{} levels {}: {why}", desc.pixel_format, desc.width, desc.height, desc.mipmap_level_count));
        }
        if self.log {
            eprintln!(
                "mtlvk: sparse texture {id:#x}: {:?} {}x{}x{} levels {} slices {layers}, page {page}: tile {}x{}, firstMipmapInTail {}, tail {} bytes (device tail from level {}, {} bytes a slice)",
                desc.pixel_format, desc.width, desc.height, desc.depth, desc.mipmap_level_count, ours.tile_w, ours.tile_h, ours.first, ours.tail_bytes, ours.device_first, ours.device_tail
            );
        }
        let rid = t.gpu_resource_id().to_bits();
        self.kinds.insert(id, (Kind::TexPrivate, 0));
        self.objs.insert(id, Obj::Tex(t.clone()));
        let rule = Rule { desc, layout: ours, page: page as u64, slices: layers, tail_base: dev.mip_tail_offset, block: [bw, bh] };
        let tex = Tex { texture: t, rule, tiles: HashMap::new() };
        if let Some(old) = self.sparse.textures.insert(id, tex) {
            self.sparse_release(old.tiles.into_values());
        }
        Ok((rid, ours))
    }

    fn sparse_buf_new(&mut self, id: u64, length: u64, page: u32) -> Res<u64> {
        if crate::hang::is_lost() {
            return Err("device lost".into());
        }
        let support = self.device.sparse_support().ok_or("this device binds no sparse memory")?;
        if !support.buffer {
            return Err("this device has no sparse buffers (sparseResidencyBuffer)".into());
        }
        if !support.non_resident_strict {
            return Err("an unmapped tile does not read zero on this device (residencyNonResidentStrict)".into());
        }
        if ![16384, 65536, 262144].contains(&page) {
            return Err(format!("page size {page}"));
        }
        let page = page as u64;
        let len = length.max(1).next_multiple_of(page);
        let (block, align) = self.device.new_sparse_block(len).map_err(err("new_sparse_block"))?;
        if !page.is_multiple_of(align.max(1)) {
            return Err(format!("the device binds a sparse buffer in {align} bytes, which a page of {page} is not a multiple of"));
        }
        let b = self.device.new_buffer(block.id, 0, length.max(1), None).map_err(err("new_buffer"))?;
        let gpu = b.gpu_address();
        if self.log {
            eprintln!("mtlvk: sparse buffer {id:#x}: {length} bytes, page {page}, at {gpu:#x}");
        }
        self.objs.insert(id, Obj::Buf(b.clone()));
        if let Some(old) = self.sparse.buffers.insert(id, Buf { buffer: b, page, tiles: len / page, map: HashMap::new() }) {
            self.sparse_release(old.map.into_values());
        }
        Ok(gpu)
    }

    /// Gives a kind 1 pool back the pages of `maps` that took one.
    fn sparse_release(&mut self, maps: impl Iterator<Item = Map>) {
        for m in maps {
            self.sparse_give_back(&m);
        }
    }

    fn sparse_give_back(&mut self, m: &Map) {
        if !m.owned {
            return;
        }
        if let Some(p) = self.sparse.pools.get_mut(&m.pool).filter(|p| p.kind == 1 && p.memory.same(&m.memory)) {
            p.free.push(m.offset / p.page);
        }
    }

    /// OBJ_DEL: a pool goes (its mapped tiles keep its memory); a texture or buffer goes with its mappings, a kind 1
    /// pool's pages going back to it.
    pub(super) fn sparse_forget(&mut self, id: u64) {
        self.sparse.pools.remove(&id);
        if let Some(t) = self.sparse.textures.remove(&id) {
            self.sparse_release(t.tiles.into_values());
        }
        if let Some(b) = self.sparse.buffers.remove(&id) {
            self.sparse_release(b.map.into_values());
        }
    }

    /// The mapping a tile takes from `pool`: page `page` (in the resource's pages of `res_page` bytes), or, at
    /// `u64::MAX`, the next page a kind 1 pool hands out; `None` where the pool has no page left.
    fn sparse_take(&mut self, pool: u64, page: u64, res_page: u64) -> Res<Option<Map>> {
        let p = self.sparse.pools.get_mut(&pool).ok_or_else(|| format!("no sparse pool {pool:#x}"))?;
        if page == u64::MAX {
            if p.kind != 1 {
                return Err(format!("pool {pool:#x} is a placement heap's: an update names its pages"));
            }
            if p.page != res_page {
                return Err(format!("a texture of {res_page}-byte pages in a heap of {}-byte pages", p.page));
            }
            return Ok(p.free.pop().map(|n| Map { pool, memory: p.memory.clone(), offset: n * p.page, owned: true }));
        }
        if p.kind != 2 {
            return Err(format!("pool {pool:#x} is a Metal 3 sparse heap's, which hands out its pages itself"));
        }
        let offset = page.checked_mul(res_page).filter(|o| o.checked_add(res_page).is_some_and(|end| end <= p.memory.bytes()));
        let offset = offset.ok_or_else(|| format!("page {page} of {res_page} bytes past pool {pool:#x}'s {} bytes", p.memory.bytes()))?;
        Ok(Some(Map { pool, memory: p.memory.clone(), offset, owned: false }))
    }

    /// Commands 95-96, after the work before them completed.
    pub(super) fn sparse_command(&mut self, kind: u32, c: &mut Rd) -> Res<()> {
        let mut out = Vec::new();
        match kind {
            C_SPARSE_TEXTURE => self.sparse_texture_command(c, &mut out)?,
            C_SPARSE_BUFFER => self.sparse_buffer_command(c, &mut out)?,
            _ => return Err(format!("not a sparse command: {kind}")),
        }
        self.sparse_bind(out)
    }

    fn sparse_bind(&self, out: Vec<Change>) -> Res<()> {
        if out.is_empty() {
            return Ok(());
        }
        let mut binds = Vec::with_capacity(out.len());
        for (res, unit, memory) in &out {
            let memory = memory.as_ref().map(|(m, o)| (m, *o));
            binds.push(match *unit {
                Unit::Texels { level, layer, offset, extent } => {
                    let texture = &self.sparse.textures.get(res).ok_or("a texture gone")?.texture;
                    SparseBind::Texels { texture, level, layer, offset, extent, memory }
                }
                Unit::Tail { offset, size } => {
                    let texture = &self.sparse.textures.get(res).ok_or("a texture gone")?.texture;
                    SparseBind::Tail { texture, offset, size, memory }
                }
                Unit::Buffer { offset, size } => {
                    let buffer = &self.sparse.buffers.get(res).ok_or("a buffer gone")?.buffer;
                    SparseBind::Buffer { buffer, offset, size, memory }
                }
            });
        }
        if self.log {
            eprintln!("mtlvk: sparse bind of {} units", binds.len());
        }
        self.device.bind_sparse(&binds).map_err(err("bind_sparse"))
    }

    fn sparse_texture_command(&mut self, c: &mut Rd, out: &mut Vec<Change>) -> Res<()> {
        let (op, mode, tex, pool, source) = (c.u32(), c.u32(), c.u64(), c.u64(), c.u64());
        let (level, slice, src_level, src_slice) = (c.u32(), c.u32(), c.u32(), c.u32());
        let region: [u64; 6] = std::array::from_fn(|_| c.u64());
        let origin: [u64; 3] = std::array::from_fn(|_| c.u64());
        let (page, indirect) = (c.u64(), c.u64());
        if c.short {
            return Err("truncated sparse texture command".into());
        }
        if !self.sparse.textures.contains_key(&tex) {
            return Err(format!("no sparse texture {tex:#x}"));
        }
        match op {
            1 => self.sparse_texture_update(tex, mode, pool, level, slice, region, page, out),
            4 => {
                // MTLMapIndirectBufferFormat: u32 numMappings, then that many MTLMapIndirectArguments of 8 u32
                let maps: Vec<[u32; 8]> = {
                    let b = self.buf(source)?;
                    let len = b.length();
                    let c = b.contents().ok_or("indirect mapping arguments in a buffer the host does not read")?;
                    // SAFETY: each read lies inside the buffer (checked before it), which the work before this
                    // command finished writing.
                    let word = |at: u64| unsafe { std::ptr::read_unaligned(c.as_ptr().add(at as usize) as *const u32) };
                    if indirect.checked_add(4).is_none_or(|end| end > len) {
                        return Err(format!("indirect mapping count past buffer {source:#x}"));
                    }
                    let count = word(indirect) as u64;
                    if (indirect + 4).checked_add(count * 32).is_none_or(|end| end > len) {
                        return Err(format!("{count} indirect mappings past buffer {source:#x}"));
                    }
                    (0..count).map(|m| std::array::from_fn(|i| word(indirect + 4 + 32 * m + 4 * i as u64))).collect()
                };
                for a in maps {
                    let region = [a[0] as u64, a[1] as u64, a[2] as u64, a[3] as u64, a[4] as u64, a[5] as u64];
                    self.sparse_texture_update(tex, mode, pool, a[6], a[7], region, u64::MAX, out)?;
                }
                Ok(())
            }
            2 | 3 => {
                if !self.sparse.textures.contains_key(&source) {
                    return Err(format!("no sparse texture {source:#x}"));
                }
                self.sparse_texture_copy(op == 3, tex, level, slice, origin, source, src_level, src_slice, region, out)
            }
            _ => Err(format!("sparse texture op {op}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_texture_update(&mut self, tex: u64, mode: u32, pool: u64, level: u32, slice: u32, region: [u64; 6], page: u64, out: &mut Vec<Change>) -> Res<()> {
        let t = &self.sparse.textures[&tex].rule;
        let keys = t.region(level, slice, region);
        let res_page = t.page;
        for (key, i) in keys {
            let units = self.sparse.textures[&tex].rule.units(key);
            if mode == 1 {
                if let Some(old) = self.sparse.textures.get_mut(&tex).and_then(|t| t.tiles.remove(&key)) {
                    self.sparse_give_back(&old);
                    changes(tex, units, None, out);
                }
                continue;
            }
            // A Metal 3 map of a tile already mapped keeps its page.
            if page == u64::MAX && self.sparse.textures[&tex].tiles.contains_key(&key) {
                continue;
            }
            let Some(m) = self.sparse_take(pool, if page == u64::MAX { page } else { page + i }, res_page)? else {
                if self.log {
                    eprintln!("mtlvk: sparse pool {pool:#x} has no page left");
                }
                break;
            };
            changes(tex, units, Some(&m), out);
            if let Some(old) = self.sparse.textures.get_mut(&tex).and_then(|t| t.tiles.insert(key, m)) {
                self.sparse_give_back(&old);
            }
        }
        Ok(())
    }

    /// Op 2 (copy: `dst` takes `src`'s mappings, `src` keeps them) and op 3 (move: each unmapped destination tile takes
    /// its source tile's mapping, which the source lets go).
    #[allow(clippy::too_many_arguments)]
    fn sparse_texture_copy(&mut self, mv: bool, dst: u64, level: u32, slice: u32, origin: [u64; 3], src: u64, src_level: u32, src_slice: u32, region: [u64; 6], out: &mut Vec<Change>) -> Res<()> {
        let (s, d) = (&self.sparse.textures[&src].rule, &self.sparse.textures[&dst].rule);
        if s.page != d.page {
            return Err(format!("mappings between textures of {}- and {}-byte pages", s.page, d.page));
        }
        let src_tail = src_level >= s.layout.first;
        let dst_tail = level >= d.layout.first;
        let pairs: Vec<(Key, Key)> = if src_tail || dst_tail {
            if !(src_tail && dst_tail) || s.layout.tail_bytes != d.layout.tail_bytes {
                return Err("mappings between a mip tail and a tile, or tails of other sizes".into());
            }
            let sk = s.region(src_level, src_slice, region);
            let dk = d.region(level, slice, region);
            sk.into_iter().zip(dk).map(|((a, _), (b, _))| (a, b)).collect()
        } else {
            let [x0, y0, z0, w, h, dd] = region;
            let (sg, dg) = (s.grid(src_level), d.grid(level));
            let mut v = Vec::new();
            if src_slice < s.slices && slice < d.slices && src_level < s.desc.mipmap_level_count && level < d.desc.mipmap_level_count {
                for z in 0..dd {
                    for y in 0..h {
                        for x in 0..w {
                            let (sx, sy, sz) = (x0 + x, y0 + y, z0 + z);
                            let (dx, dy, dz) = (origin[0] + x, origin[1] + y, origin[2] + z);
                            if sx < sg[0] && sy < sg[1] && sz < sg[2] && dx < dg[0] && dy < dg[1] && dz < dg[2] {
                                v.push(((src_level, src_slice, sx, sy, sz), (level, slice, dx, dy, dz)));
                            }
                        }
                    }
                }
            }
            v
        };
        for (sk, dk) in pairs {
            let from = self.sparse.textures[&src].tiles.get(&sk).cloned();
            let units = self.sparse.textures[&dst].rule.units(dk);
            if mv {
                let Some(m) = from else { continue };
                if self.sparse.textures[&dst].tiles.contains_key(&dk) || (src == dst && sk == dk) {
                    continue;
                }
                changes(dst, units, Some(&m), out);
                let src_units = self.sparse.textures[&src].rule.units(sk);
                changes(src, src_units, None, out);
                let t = self.sparse.textures.get_mut(&src).expect("checked");
                t.tiles.remove(&sk);
                self.sparse.textures.get_mut(&dst).expect("checked").tiles.insert(dk, m);
            } else {
                changes(dst, units, from.as_ref(), out);
                let copied = from.map(|m| Map { owned: false, ..m });
                let t = self.sparse.textures.get_mut(&dst).expect("checked");
                let old = match copied {
                    Some(m) => t.tiles.insert(dk, m),
                    None => t.tiles.remove(&dk),
                };
                if let Some(old) = old {
                    self.sparse_give_back(&old);
                }
            }
        }
        Ok(())
    }

    fn sparse_buffer_command(&mut self, c: &mut Rd, out: &mut Vec<Change>) -> Res<()> {
        let (op, mode, buf, pool, source) = (c.u32(), c.u32(), c.u64(), c.u64(), c.u64());
        let (start, count, offset) = (c.u64(), c.u64(), c.u64());
        if c.short {
            return Err("truncated sparse buffer command".into());
        }
        let b = self.sparse.buffers.get(&buf).ok_or_else(|| format!("no sparse buffer {buf:#x}"))?;
        let (page, tiles) = (b.page, b.tiles);
        match op {
            1 => {
                for i in 0..count {
                    let t = start.saturating_add(i);
                    if t >= tiles {
                        break;
                    }
                    if mode == 1 {
                        if let Some(old) = self.sparse.buffers.get_mut(&buf).and_then(|b| b.map.remove(&t)) {
                            self.sparse_give_back(&old);
                            changes(buf, buffer_units(page, t), None, out);
                        }
                        continue;
                    }
                    let Some(m) = self.sparse_take(pool, offset.saturating_add(i), page)? else { break };
                    changes(buf, buffer_units(page, t), Some(&m), out);
                    if let Some(old) = self.sparse.buffers.get_mut(&buf).and_then(|b| b.map.insert(t, m)) {
                        self.sparse_give_back(&old);
                    }
                }
                Ok(())
            }
            2 => {
                let s = self.sparse.buffers.get(&source).ok_or_else(|| format!("no sparse buffer {source:#x}"))?;
                if s.page != page {
                    return Err(format!("mappings between buffers of {}- and {page}-byte pages", s.page));
                }
                let s_tiles = s.tiles;
                for i in 0..count {
                    let (st, dt) = (start.saturating_add(i), offset.saturating_add(i));
                    if st >= s_tiles || dt >= tiles {
                        break;
                    }
                    let from = self.sparse.buffers[&source].map.get(&st).cloned();
                    changes(buf, buffer_units(page, dt), from.as_ref(), out);
                    let b = self.sparse.buffers.get_mut(&buf).expect("checked");
                    let old = match from.map(|m| Map { owned: false, ..m }) {
                        Some(m) => b.map.insert(dt, m),
                        None => b.map.remove(&dt),
                    };
                    if let Some(old) = old {
                        self.sparse_give_back(&old);
                    }
                }
                Ok(())
            }
            _ => Err(format!("sparse buffer op {op}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_requires_sparse_buffers_and_strict_residency() {
        assert!(!offered(None));
        let mut s = metal2vulkan_runtime::SparseSupport {
            buffer: true,
            image_2d: true,
            image_3d: false,
            samples_2: false,
            samples_4: false,
            aliased: false,
            shader_residency: false,
            non_resident_strict: false,
        };
        assert!(!offered(Some(s)));
        s.non_resident_strict = true;
        assert!(offered(Some(s)));
        s.buffer = false;
        assert!(!offered(Some(s)));
    }

    /// The rule's own cases, which the C (vkmtl_sparse_carrier.h) and Python (tests/metal/native/suite/sparse_layout.py)
    /// twins answer alike.
    #[test]
    fn layout_matches_its_twins() {
        let l = layout(4, 1, 1, 256, 256, 9, 16384, false, false).unwrap();
        assert_eq!((l.tile_w, l.tile_h, l.first, l.tail_bytes, l.device_first, l.device_tail), (64, 64, 3, 16384, 3, 16384));
        let l = layout(16, 1, 1, 1000, 3, 4, 16384, false, false).unwrap();
        assert_eq!((l.tile_w, l.tile_h, l.first, l.tail_bytes, l.device_first, l.device_tail), (32, 32, 0, 98304, 0, 98304));
        let l = layout(8, 4, 4, 1024, 1024, 11, 65536, true, false).unwrap();
        assert_eq!((l.tile_w, l.tile_h, l.first, l.tail_bytes, l.device_first, l.device_tail), (512, 256, 2, 65536, 3, 16384));
        let l = layout(4, 1, 1, 1024, 1024, 11, 262144, false, false).unwrap();
        assert_eq!((l.tile_w, l.tile_h, l.first, l.tail_bytes, l.device_first, l.device_tail), (256, 256, 3, 262144, 5, 16384));
        assert_eq!(layout(4, 1, 1, 256, 256, 4, 16384, false, true), Err("a 3D texture with a mip tail"));
        let l = layout(4, 1, 1, 256, 256, 1, 16384, false, true).unwrap();
        assert_eq!((l.tile_w, l.tile_h, l.first, l.tail_bytes, l.device_first, l.device_tail), (64, 64, 1, 0, 1, 0));
        assert!(layout(3, 1, 1, 64, 64, 1, 16384, false, false).is_err());
        assert!(layout(4, 1, 1, 64, 64, 1, 32768, false, false).is_err());
    }

    fn tex(w: u32, h: u32, levels: u32, page: u32) -> (TextureDescriptor, Layout) {
        let mut d = TextureDescriptor::new(TextureType::Type2DArray, PixelFormat::RGBA8Unorm, w, h);
        d.mipmap_level_count = levels;
        d.array_length = 2;
        (d, layout(4, 1, 1, w as u64, h as u64, levels, page, false, false).unwrap())
    }

    fn units_of(d: TextureDescriptor, l: Layout, page: u32, key: Key) -> Vec<(Unit, u64)> {
        Rule { desc: d, layout: l, page: page as u64, slices: 2, tail_base: 0x6d74000000000000, block: [1, 1] }.units(key)
    }

    /// A 16 KiB page is one hardware tile; a 64 KiB page 2x2 of them in raster order, clipped at the level's edge.
    #[test]
    fn a_tile_binds_its_hardware_tiles_in_raster_order() {
        let (d, l) = tex(256, 256, 1, 16384);
        assert_eq!(units_of(d, l, 16384, (0, 1, 1, 2, 0)), vec![(Unit::Texels { level: 0, layer: 1, offset: [64, 128, 0], extent: [64, 64, 1] }, 0)]);
        let (d, l) = tex(200, 128, 1, 65536);
        let u = units_of(d, l, 65536, (0, 0, 1, 0, 0));
        assert_eq!(
            u,
            vec![
                (Unit::Texels { level: 0, layer: 0, offset: [128, 0, 0], extent: [64, 64, 1] }, 0),
                (Unit::Texels { level: 0, layer: 0, offset: [192, 0, 0], extent: [8, 64, 1] }, 16384),
                (Unit::Texels { level: 0, layer: 0, offset: [128, 64, 0], extent: [64, 64, 1] }, 32768),
                (Unit::Texels { level: 0, layer: 0, offset: [192, 64, 0], extent: [8, 64, 1] }, 49152),
            ]
        );
    }

    /// A slice's Metal tail at 64 KiB pages: the levels between Metal's tail and the device's, one hardware tile each
    /// here, then the device's tail of the slice from the slice's stride.
    #[test]
    fn a_tail_page_binds_the_levels_between_then_the_devices_tail() {
        // 256x256 RGBA8, 9 levels, 64 KiB pages: Metal's tail from level 2 (64x64 < 128x128), the device's from 3
        let (d, l) = tex(256, 256, 9, 65536);
        assert_eq!((l.first, l.device_first, l.device_tail, l.tail_bytes), (2, 3, 16384, 65536));
        let u = units_of(d, l, 65536, (TAIL, 1, 0, 0, 0));
        assert_eq!(
            u,
            vec![
                (Unit::Texels { level: 2, layer: 1, offset: [0, 0, 0], extent: [64, 64, 1] }, 0),
                (Unit::Tail { offset: 0x6d74000000000000 + 16384, size: 16384 }, 16384),
            ]
        );
    }

    #[test]
    fn the_device_layout_check_names_what_differs() {
        let (_, l) = tex(256, 256, 9, 16384);
        let dev = SparseLayout {
            granularity: [128, 128, 1],
            single_mip_tail: true,
            aligned_mip_size: false,
            nonstandard: false,
            mip_tail_first_lod: 3,
            mip_tail_size: 65536,
            mip_tail_offset: 0x6d74000000000000,
            mip_tail_stride: 0,
            block_bytes: 65536,
        };
        assert_eq!(device_differs(&l, [1, 1], 2, 9, &dev), None);
        assert!(device_differs(&l, [1, 1], 2, 9, &SparseLayout { mip_tail_first_lod: 2, ..dev }).unwrap().contains("level 2"));
        assert!(device_differs(&l, [1, 1], 2, 9, &SparseLayout { granularity: [64, 64, 1], ..dev }).is_some());
        assert!(device_differs(&l, [1, 1], 5, 9, &SparseLayout { mip_tail_size: 65536, ..dev }).is_some());
    }
}

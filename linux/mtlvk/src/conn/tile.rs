//! Tile memory on the wire.
//!
//! Metal memoryless images have no accessible contents outside their render encoder.
//! Borealis exposes no lazily allocated heap. The runtime keeps a private image
//! across any internal rendering splits and rejects views, blits and shader use.
//!
//! Tile render pipelines (TILE_RPS_NEW, request 45) and the tile stage of render encoders
//! (dispatchThreadsPerTile: as C_RE_DISPATCH_TILE, setTile* as the render binds with stage
//! TILE_STAGE): a native AGX build compiles the tile function with Apple's compiler as a tile
//! pipeline (tests/metal/native/tile.py) and the runtime runs it through the private ICD's tile
//! dispatch (mesa hk_isim_tile.h), the tile function's bindings in the fragment function's place.
//! Tile threadgroup memory (setThreadgroupMemoryLength:offset:atIndex:, C_RE_TGMEM with
//! TILE_STAGE) is the encoder's argument table, for its tile functions and its draws' fragment functions; the pass
//! reserves it (threadgroupMemoryLength), which needs a driver with isim_cmd_begin_tile_pass. A plain build refuses all
//! of it by name (TILE_PIPELINE_ERROR),
//! as does a native one for an older client's TILE_RPS_NEW, which carries no body. C_RE_TGMEM with MESH_STAGE_OBJECT is
//! an object function's threadgroup memory (setObjectThreadgroupMemoryLength:atIndex:, conn/mesh.rs).
use super::*;
use crate::proto::{
    C_RENDER_PASS, C_RENDER_PASS_TILE, C_RE_DISPATCH_TILE, C_RE_END, C_RE_PIPELINE, C_RE_TGMEM, MESH_STAGE_OBJECT, TILE_STAGE,
};

/// A plain (translation) build's tile refusal: only the native build runs tile functions (tests/metal/native/tile.md).
pub(super) const TILE_PIPELINE_ERROR: &str = "tile render pipelines run only on native AGX (mtlvk --features native-agx): \
     the translation build has no mid-pass tile dispatch (dispatchThreadsPerTile)";
/// TILE_RPS_NEW from a client that sends no body (no id or function to name it by).
pub(super) const TILE_BODYLESS_ERROR: &str = "TILE_RPS_NEW without a body (an older client): no tile function to compile";

/// The private render target needs its own granted descriptor like every
/// colour attachment. It has no guest object ID, so tie the index to the
/// actual command buffer, including when recording is abandoned.
#[cfg(all(unix, feature = "native-agx"))]
pub(super) fn imageblock_index(cb: &CommandBuffer) -> Res<u32> {
    struct Index(u32);
    impl Drop for Index {
        fn drop(&mut self) {
            release_index(IndexClass::Texture, self.0);
        }
    }
    let guard = Index(take_index(IndexClass::Texture)?);
    let index = guard.0;
    cb.add_completed_handler(move |_| drop(guard)).map_err(err("imageblock completion"))?;
    Ok(index)
}

/// A pass's explicit tile properties, as far as a native build takes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(all(unix, feature = "native-agx")), allow(dead_code))]
pub(super) struct TilePass {
    /// The tile's width and height in pixels.
    pub size: [u32; 2],
    /// Bytes a pixel of the private attachments that hold an explicit imageblock beside the pass's colours, or 0.
    pub block: u32,
    /// threadgroupMemoryLength.
    pub threadgroup: u32,
}

/// The most threadgroup memory a pass may ask for here, and what its tiles hold with one sample a pixel: the whole tile
/// buffer of the smallest native chip (drm/aurora max_tile_buffer), of which the driver takes the imageblock's part.
const TILE_BUFFER: u64 = 32768;
/// The most samples a tile has where a pixel has several (mesa agx_select_tile_size).
const TILE_SAMPLES: u64 = 2048;

/// Bytes a pixel of the explicit imageblock that the pipelines bound in a render pass name (`imageblock` of each, by
/// id), 0 when none does: `rest` holds the `count` commands behind the pass's own. The pass's imageblockSampleLength
/// does not tell: it is a length to reserve, which may cover the colours alone, or more than the pipelines use. Two
/// pipelines of different sizes do not share a pass (hk_draw_impl refuses the smaller by name).
pub(super) fn pass_block(rest: &[u8], count: u32, imageblock: impl Fn(u64) -> u32) -> u32 {
    let mut r = Rd::new(rest);
    let mut block = 0;
    for _ in 0..count {
        let (kind, size) = (r.u32(), r.u32());
        let mut c = Rd::new(r.bytes(size as usize));
        if r.short || matches!(kind, C_RE_END | C_RENDER_PASS | C_RENDER_PASS_TILE) {
            break;
        }
        if kind == C_RE_PIPELINE {
            block = block.max(imageblock(c.u64()));
        }
    }
    block
}

/// Bytes a pixel of a colour attachment holds in tile memory: its texel's, except the formats kept as halves or as RGBA8
/// there (simshim_tilestream.h `xt_tile_bytes`, the same numbers; tests/metal/native/tile_size.tsv).
fn tile_bytes(format: PixelFormat) -> u32 {
    use PixelFormat as F;
    match format {
        F::Invalid => 0,
        F::B5G6R5Unorm => 6,
        F::A1BGR5Unorm | F::ABGR4Unorm | F::BGR5A1Unorm | F::RGB10A2Uint => 8,
        F::R8UnormSRGB | F::RG8UnormSRGB | F::BGR10XR | F::BGR10XRSRGB => 4,
        f => metal2vulkan::metal::format::imageblock_sample_length(&[Some(f)]).unwrap_or(8),
    }
}

/// The tile a render encoder answers for a pass of `samples` a pixel that names no size, as libsimshim works it out
/// (simshim_tilestream.h `xt_tile_size`): the largest whose pixels fit. With one sample that is 32 KB, a pixel holding its
/// colours or the pass's imageblockSampleLength, whichever is more: the driver begins such a pass with the size it is given.
/// With several samples the driver takes a size of its own, so this is its rule: the colours alone in `memory` bytes
/// (offers.rs `tile_memory`), at most 2048 samples, and 32 x 16 pixels too.
fn tile_size(formats: &[PixelFormat], samples: u32, sample: u64, memory: u32) -> [u32; 2] {
    let (colors, samples) = (u64::from(formats.iter().map(|&f| tile_bytes(f)).sum::<u32>()), u64::from(samples.max(1)));
    if samples == 1 {
        let held = sample.max(colors).div_ceil(8).saturating_mul(8);
        return if held.saturating_mul(32 * 32) <= TILE_BUFFER { [32, 32] } else { [16, 16] };
    }
    let held = samples * colors.max(1).div_ceil(8) * 8;
    let fits = |pixels: u64| held * pixels <= u64::from(memory) && samples * pixels <= TILE_SAMPLES;
    if fits(32 * 32) {
        [32, 32]
    } else if fits(32 * 16) {
        [32, 16]
    } else {
        [16, 16]
    }
}

/// The size that the encoder of a pass answered which names none, and the size that the driver's tiles have. libsimshim names
/// the one it answered where the pass has several samples a pixel, by the tile memory it was told of (HELLO). A pass that
/// names none there comes from an older one, which counted on 32 KB (`older_client`).
fn open_sizes(formats: &[PixelFormat], samples: u32, sample: u64, memory: u32) -> [[u32; 2]; 2] {
    [TILE_BUFFER as u32, memory].map(|memory| tile_size(formats, samples, sample, memory))
}

/// The tiles of a render pass that leaves their size open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Open {
    /// What its encoder answered (`open_sizes`).
    pub size: [u32; 2],
    /// The driver's own.
    pub driver: [u32; 2],
    pub samples: u32,
    /// The bytes a tile holds.
    pub memory: u32,
    /// Its commands go by that size, and the driver, or `pass_requirements`, would not come to it alone: with one sample
    /// a pixel for 16 x 16 pixels, with several always.
    pub needed: bool,
}

/// What a render pass has that leaves its tile size open. Its commands go by the size where the first tile dispatch behind
/// it names it, or it has none and sets threadgroup memory, which its fragment functions share by the tile. `rest` holds
/// the `count` commands behind the pass's own, `sample` its imageblockSampleLength, and `memory` the tile memory of a pass
/// with several samples. Without either nothing sees the size, and the pass keeps the driver's. With several samples a pixel
/// any tile dispatch goes by it: a kernel of one has a threadgroup for each tile, whatever size it names itself.
pub(super) fn open_tile(pass: &RenderPassDescriptor, sample: u64, memory: u32, rest: &[u8], count: u32) -> Open {
    let textures = pass.color_attachments.iter().filter_map(|a| a.texture.as_ref());
    let formats: Vec<_> = textures.map(|t| t.descriptor().pixel_format).collect();
    let samples = pass.samples();
    let [size, driver] = open_sizes(&formats, samples, sample, memory);
    let seen = || tile_seen(rest, count, (size[0], size[1]));
    let needed = match samples {
        1 => size == [16, 16] && seen() == Some((16, 16)),
        _ => seen().is_some(),
    };
    let memory = if samples == 1 { TILE_BUFFER as u32 } else { memory };
    Open { size, driver, samples, memory, needed }
}

/// Whether the pass of `body` (C_RENDER_PASS or C_RENDER_PASS_TILE) comes from a libsimshim that is probably older than this
/// mtlvk: its commands go by the size of its tiles, it has several samples a pixel, and it does not name the size, as
/// simshim_tile.m does (`cb_render_encoder`), unless its hook could not be installed (`xt_install_tile_size`). `open_sizes`
/// works out what such a client answered from the colours alone. An older one also went by an imageblockSampleLength larger
/// than those, for which it may have answered a smaller tile.
pub(super) fn older_client(body: &[u8], open: &Open) -> bool {
    let named = body.get(PASS_BASE..PASS_BASE + 8).is_some_and(|width| width != [0; 8]);
    open.samples > 1 && open.needed && !named
}

/// The tile size a render pass's commands go by (`rest` and `count` as `pass_block`): the one its first
/// dispatchThreadsPerTile: names, else the one its encoder `answered` where it sets the tile stage's threadgroup memory.
fn tile_seen(rest: &[u8], count: u32, answered: (u32, u32)) -> Option<(u32, u32)> {
    let mut r = Rd::new(rest);
    let mut memory = None;
    for _ in 0..count {
        let (kind, size) = (r.u32(), r.u32());
        let mut c = Rd::new(r.bytes(size as usize));
        if r.short || matches!(kind, C_RE_END | C_RENDER_PASS | C_RENDER_PASS_TILE) {
            break;
        }
        if kind == C_RE_DISPATCH_TILE {
            return Some((c.u32(), c.u32()));
        }
        if kind == C_RE_TGMEM && c.u32() == TILE_STAGE {
            memory = Some(answered);
        }
    }
    memory
}

/// The imageblockSampleLength of a C_RENDER_PASS_TILE body (`pass_requirements`), 0 for a plain pass's.
pub(super) fn pass_sample_length(body: &[u8]) -> u64 {
    let at = PASS_BASE + 2 * 8;
    body.get(at..at + 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
}

/// Bytes a pixel of a pass's colours, as Metal lays them out, no less than 4 for each set.
pub(super) fn color_bytes(pass: &RenderPassDescriptor) -> u32 {
    let formats: Vec<_> =
        pass.color_attachments.iter().map(|a| Some(a.texture.as_ref()?.descriptor().pixel_format)).collect();
    let least = 4 * formats.iter().flatten().count() as u32;
    metal2vulkan::metal::format::imageblock_sample_length(&formats).map_or(least, |n| n.max(least))
}

/// The size of a vkmtl_pass, behind which a vkmtl_tile_pass has its four properties.
const PASS_BASE: usize = (MAX_COLOR + 2) * 80 + 4 * 8;

/// A vkmtl_pass followed by the four NSUInteger properties of vkmtl_tile_pass, with `colors` bytes of colour a pixel and
/// an explicit imageblock of `block` (`pass_block`); `open` is what it has where it names no tile size (`open_tile`).
/// Never silently accept a request for a different tile layout or an allocation the driver cannot make.
/// Check before creating the encoder.
pub(super) fn pass_requirements(body: &[u8], native: bool, colors: u32, block: u32, open: &Open) -> Res<TilePass> {
    if body.len() != PASS_BASE + 4 * 8 {
        return Err(format!("invalid C_RENDER_PASS_TILE size {}", body.len()));
    }
    let mut r = Rd::new(&body[PASS_BASE..]);
    let (width, height, sample, memory) = (r.u64(), r.u64(), r.u64(), r.u64());
    if (width == 0) != (height == 0) || (width, height, sample, memory) == (0, 0, 0, 0) {
        return Err(format!("invalid C_RENDER_PASS_TILE dimensions {width}x{height} or empty requirements"));
    }
    let refused = |why: &str| {
        Err(format!(
            "REFUSED: render pass tile {width}x{height}, imageblockSampleLength {sample}, threadgroupMemoryLength {memory}: {why}"
        ))
    };
    // What a pixel takes, in the driver's 8-byte steps: the struct starts at one behind the colours, and the pass may
    // reserve more than that. Without either the driver has the colours' own layout.
    let used = if block == 0 { 0 } else { u64::from(colors).div_ceil(8) * 8 + u64::from(block) };
    let Some(held) = sample.max(used).checked_next_multiple_of(8).filter(|&held| held <= 64) else {
        return refused("an explicit imageblock and colours of more than 64 bytes a pixel");
    };
    let several = open.samples > 1;
    if several && block != 0 {
        return refused("an explicit imageblock with several samples a pixel");
    }
    let size: [u32; 2] = match (width, height) {
        // Metal's choice; the smaller tile where the larger one does not hold the pixels.
        (0, 0) if several => open.size,
        (0, 0) if open.needed || held * 32 * 32 > TILE_BUFFER => [16, 16],
        (0, 0) | (32, 32) => [32, 32],
        (16, 16) => [16, 16],
        (32, 16) if several => [32, 16],
        _ => return refused("explicit tile layout not imported"),
    };
    // The colours alone refuse nothing: the driver lays them out in tiles of its own, also where the smallest holds less. With
    // several samples it reserves nothing beside them, and only a size that no encoder answers is held to what a tile of it
    // holds: the app named that one.
    let own = several && [[16, 16], open.size, open.driver].contains(&size);
    if held * u64::from(size[0] * size[1] * open.samples) > u64::from(open.memory) && !own {
        return refused(&format!("more than the {} KB a tile holds", open.memory >> 10));
    }
    // Metal takes threadgroupMemoryLength in steps of 16 bytes.
    if !native || memory > TILE_BUFFER || memory % 16 != 0 {
        return refused("explicit tile layout not imported");
    }
    Ok(TilePass { size, block, threadgroup: memory as u32 })
}

/// The compiler request of a tile render pipeline (tests/metal/native/tile.py `parse`): its header, the tile
/// function's name line, and the render form's state (the vertex constants empty, the tile function's in the fourth
/// line). `formats` are the "index:Format" labels of its colour attachments.
#[cfg_attr(not(feature = "native-agx"), allow(dead_code))]
pub(super) fn tile_request(
    formats: &[String], samples: u32, matches: bool, name: &str, colors: &str, constants: &FunctionConstantValues,
) -> (String, String) {
    let text = format!("tile colors {formats:?} samples {samples} matches {}\ntile: {name}\n", u32::from(matches));
    let state = format!(
        "{colors}\n{:?}\n{:?}\n{:?}\n",
        None::<VertexDescriptor>,
        FunctionConstantValues::defaults(),
        Some(constants)
    );
    (text, state)
}

/// The size and alignment in bytes of a tile function's explicit imageblock struct, (0, 0) for one with none.
#[cfg(feature = "native-agx")]
fn explicit_struct(abi: &metal2vulkan_air::abi::AirAbi) -> (u32, u32) {
    use metal2vulkan_air::abi::{ImageblockKind, ParamRole};
    let params = abi.entries.iter().flat_map(|e| &e.params);
    let struct_of = |p: &metal2vulkan_air::abi::ParamBinding| match &p.role {
        ParamRole::Imageblock(b) if b.kind == ImageblockKind::Explicit => {
            Some((b.data_size.or(p.ty.size)?, p.ty.align.unwrap_or(0)))
        }
        _ => None,
    };
    params.filter_map(struct_of).next().unwrap_or((0, 0))
}

impl State {
    /// TILE_RPS_NEW {u64 id, u64 tile function, 8 x u32 colour attachment pixel formats (0: none), u32 raster sample
    /// count, u32 threadgroupSizeMatchesTileSize}, the id read by the caller. A native build compiles the tile
    /// function as a tile pipeline (its one library the request's third record, its fourth empty) and imports it as
    /// a render pipeline state that draws only tile dispatches; a plain build refuses it by name. Returns the size and
    /// alignment of the function's explicit imageblock struct ((0, 0): none), part of its imageblockSampleLength.
    pub(super) fn tile_rps_new(&mut self, id: u64, r: &mut Rd) -> Res<(u32, u32)> {
        if crate::hang::is_lost() {
            return Err("device lost".into());
        }
        let tf = r.u64();
        let pixel_formats: Vec<u32> = (0..8).map(|_| r.u32()).collect();
        let (samples, matches) = (r.u32(), r.u32());
        if r.short {
            return Err("truncated TILE_RPS_NEW".into());
        }
        let (lib, name) = self.func_src.get(&tf).cloned().ok_or("missing tile function")?;
        self.pso_names.insert(id, format!("tile {name}"));
        #[cfg(not(feature = "native-agx"))]
        {
            let _ = (pixel_formats, samples, matches, lib);
            Err(TILE_PIPELINE_ERROR.into())
        }
        #[cfg(feature = "native-agx")]
        {
            let p = self.tile_native(tf, &pixel_formats, samples, matches != 0, lib, &name)?;
            self.objs.insert(id, Obj::Rps(p));
            let d = self.func(tf)?;
            let budget = metal2vulkan_air::budget::Budget::standard();
            let mut m = metal2vulkan_air::budget::Meter::new(&budget);
            let decoded = metal2vulkan_air::decode(d.function.bitcode(), &mut m);
            // The compiler took the function: only the length the application reads depends on this.
            Ok(decoded.map(|d| explicit_struct(&d.abi)).unwrap_or_else(|e| {
                eprintln!("mtlvk: tile function {name}: imageblockSampleLength counts the colours only: {e}");
                (0, 0)
            }))
        }
    }

    /// The native tile render pipeline state of TILE_RPS_NEW's tile function `tf` (`name`, of library `lib`).
    #[cfg(feature = "native-agx")]
    fn tile_native(
        &self, tf: u64, pixel_formats: &[u32], samples: u32, matches: bool, lib: u64, name: &str,
    ) -> Res<RenderPipelineState> {
        let f = self.func(tf)?.clone();
        let mut desc = RenderPipelineDescriptor::new(StageSource::Function(f.clone()));
        desc.fragment = Some(StageSource::Function(f.clone()));
        let mut formats = Vec::new();
        for (i, &v) in pixel_formats.iter().enumerate() {
            if v == 0 {
                continue;
            }
            let pf = PixelFormat::try_from(v).map_err(err("color format"))?;
            formats.push(format!("{i}:{pf:?}"));
            desc.color_attachments[i] = Some(ColorAttachmentDescriptor::new(pf));
        }
        desc.raster_sample_count = samples.max(1);
        let compiler = std::env::var_os("ISIM_AGX_COMPILER").is_some() || std::env::var_os("ISIM_AGX_CACHE").is_some();
        if !compiler {
            return Err("tile render pipelines need the native compiler (ISIM_AGX_COMPILER or ISIM_AGX_CACHE)".into());
        }
        let colors = format!("{:?}", desc.color_attachments);
        let (text, state) = tile_request(&formats, samples, matches, name, &colors, &f.constants);
        let bytes = self.lib_bytes.get(&lib).ok_or("missing library")?;
        let mut request = Wr::default();
        request.text(&text).text(&state);
        request.u32(bytes.len() as u32).bytes(bytes);
        request.u32(0);
        let p = (self.device)
            .native_render_pipeline_state(&desc, &request.0, sampler_ids)
            .map_err(|e| format!("new_render_pipeline_state: {e}"))?;
        if self.log || KNOBS.log_passes {
            eprintln!("mtlvk: tile render pipeline {name}: colors [{}] samples {samples}", formats.join(" "));
        }
        Ok(p)
    }

    /// C_RE_DISPATCH_TILE and C_RE_TGMEM: a native build's dispatchThreadsPerTile: runs the bound tile render
    /// pipeline (skipped with the draws of a pipeline that failed), and its tile stage takes threadgroup memory
    /// arguments, as the object stage of either build does; everything else is refused by name (`render_command`).
    pub(super) fn tile_command(&self, enc: &mut RenderCommandEncoder, kind: u32, c: &mut Rd) -> Res<()> {
        self.pipeline_bound(kind)?;
        if let Some((stage, index, length, offset)) =
            memory_argument(kind, c, cfg!(feature = "native-agx"))?
        {
            if stage == MESH_STAGE_OBJECT {
                return self.object_memory(enc, index, length);
            }
            return enc
                .set_tile_threadgroup_memory_length(length, offset, index)
                .map_err(|e| format!("setThreadgroupMemoryLength:{length} offset:{offset} atIndex:{index}: {e}"));
        }
        if kind != C_RE_DISPATCH_TILE || !cfg!(feature = "native-agx") {
            return Err(render_command(kind, c));
        }
        let (w, h) = (c.u32(), c.u32());
        if c.short {
            return Err("truncated dispatchThreadsPerTile".into());
        }
        if KNOBS.log_passes {
            eprintln!("mtlvk:   dispatch tile {w}x{h}{}", if self.skip_draws.get() { " skipped" } else { "" });
        }
        if self.skip_draws.get() {
            return Ok(());
        }
        enc.dispatch_threads_per_tile(w, h).map_err(|e| format!("REFUSED: dispatchThreadsPerTile:{{{w}, {h}}}: {e}"))
    }
}

/// C_RE_TGMEM {u32 stage, index, length, offset} as an argument (stage, index, length, offset) of the object stage, or on
/// a native build of the tile stage; `None`, with nothing read, for another command or stage (`render_command` names
/// those). A plain build has no object function that takes one: its pipeline is refused.
fn memory_argument(kind: u32, c: &mut Rd, native: bool) -> Res<Option<(u32, u32, u32, u32)>> {
    let takes = |stage: u32| stage == MESH_STAGE_OBJECT || native && stage == TILE_STAGE;
    let stage =
        c.b.get(c.at..c.at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    if kind != C_RE_TGMEM || !stage.is_some_and(takes) {
        return Ok(None);
    }
    let (stage, index, length, offset) = (c.u32(), c.u32(), c.u32(), c.u32());
    match (c.short, stage) {
        (false, _) => Ok(Some((stage, index, length, offset))),
        (true, MESH_STAGE_OBJECT) => {
            Err("truncated setObjectThreadgroupMemoryLength:atIndex:".into())
        }
        (true, _) => Err("truncated setThreadgroupMemoryLength:offset:atIndex:".into()),
    }
}

/// The tile stage's encoder commands (dispatchThreadsPerTile:, setThreadgroupMemoryLength:offset:atIndex:), by name: a
/// plain build makes no tile render pipeline (TILE_PIPELINE_ERROR).
pub(super) fn render_command(kind: u32, c: &mut Rd) -> String {
    match kind {
        C_RE_DISPATCH_TILE => {
            let (w, h) = (c.u32(), c.u32());
            format!("REFUSED: dispatchThreadsPerTile:{{{w}, {h}}}: {TILE_PIPELINE_ERROR}")
        }
        C_RE_TGMEM => {
            let (stage, index, length, offset) = (c.u32(), c.u32(), c.u32(), c.u32());
            match stage {
                TILE_STAGE => format!(
                    "REFUSED: setThreadgroupMemoryLength:{length} offset:{offset} atIndex:{index}: {TILE_PIPELINE_ERROR}"
                ),
                s => format!("threadgroup memory length for render stage {s}, which has none"),
            }
        }
        k => format!("render command {k} is not a tile command"),
    }
}

/// The stage of a render encoder bind: the tile stage (setTile*) binds on a native build and is refused by name on a
/// plain one, and a stage the command does not carry (`binds`: buffers vertex and fragment; textures and samplers also
/// object and mesh) is an error rather than the fragment stage.
pub(super) fn bind_stage(stage: u32, binds: &[u32]) -> Res<()> {
    stage_for(cfg!(feature = "native-agx"), stage, binds)
}

fn stage_for(native: bool, stage: u32, binds: &[u32]) -> Res<()> {
    if stage == TILE_STAGE {
        return match native {
            true => Ok(()),
            false => Err(format!("REFUSED: tile stage arguments (setTile*): {TILE_PIPELINE_ERROR}")),
        };
    }
    if !binds.contains(&stage) {
        return Err(format!("render stage {stage} is not bound by this command"));
    }
    Ok(())
}

pub(super) fn descriptor(desc: &mut TextureDescriptor) -> Res<()> {
    // Metal lets a memoryless texture carry other usage bits; the runtime fails the command
    // buffer of any non-attachment use (InvalidResource), as plain Metal does. Unknown usage
    // (0) means render target here: it is the only use Metal gives such a texture.
    if desc.storage_mode == StorageMode::Memoryless {
        if !desc.usage.is_empty() && !desc.usage.contains(TextureUsage::RENDER_TARGET) {
            return Err("memoryless texture without render-target usage".into());
        }
        if desc.usage.is_empty() {
            desc.usage = TextureUsage::RENDER_TARGET;
        }
    }
    Ok(())
}

pub(super) fn persistent(desc: &TextureDescriptor, operation: &str) -> Res<()> {
    if desc.storage_mode == StorageMode::Memoryless {
        return Err(format!("{operation} cannot access a memoryless texture"));
    }
    Ok(())
}

pub(super) fn attachment(desc: &TextureDescriptor, load: u32, store: u32, resolve: bool) -> Res<()> {
    if desc.storage_mode != StorageMode::Memoryless {
        return Ok(());
    }
    if load_action(load)? == LoadAction::Load {
        return Err("cannot Load a memoryless attachment".into());
    }
    match store_action(store)? {
        StoreAction::DontCare => Ok(()),
        StoreAction::MultisampleResolve if desc.sample_count > 1 && resolve => Ok(()),
        StoreAction::MultisampleResolve => Err("memoryless resolve requires MSAA and a resolve texture".into()),
        _ => Err("memoryless attachment requires DontCare or MultisampleResolve store".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conn::{PixelFormat, Rd, State, TextureType};

    #[test]
    fn explicit_pass_preserves_all_four_properties_and_refuses_unsupported_layouts() {
        let tile = |v: [u64; 4]| [vec![0; 832], v.iter().flat_map(|v| v.to_le_bytes()).collect()].concat();
        let pass = |side, block, threadgroup| Ok(TilePass { size: [side; 2], block, threadgroup });
        let large = Open { size: [32, 32], driver: [32, 32], samples: 1, memory: 32768, needed: false };
        let of = |v, colors, block| pass_requirements(&tile(v), true, colors, block, &large);
        let body = tile([16, 16, 8, 4096]);
        let message = pass_requirements(&body, false, 4, 4, &large).unwrap_err();
        assert!(message.contains("16x16, imageblockSampleLength 8, threadgroupMemoryLength 4096"));
        assert_eq!(pass_requirements(&body, true, 4, 4, &large), pass(16, 4, 4096));
        assert!(pass_requirements(&body[..863], true, 4, 4, &large).unwrap_err().contains("size"));
        assert!(pass_requirements(&[&body[..], &[0]].concat(), true, 4, 4, &large).unwrap_err().contains("size"));
        // A pass whose tile dispatches need the smaller tile gets it where it names no size, and only there.
        let open = Open { size: [16, 16], driver: [16, 16], samples: 1, memory: 32768, needed: true };
        let small = |v| pass_requirements(&tile(v), true, 48, 0, &open);
        assert_eq!(small([0, 0, 4, 0]), pass(16, 0, 0));
        assert_eq!(small([0, 0, 0, 4096]), pass(16, 0, 4096));
        assert_eq!(small([32, 32, 4, 0]), pass(32, 0, 0));
        assert_eq!((pass_sample_length(&body), pass_sample_length(&body[..832]), pass_sample_length(&[])), (8, 0, 0));
        assert!(of([0, 16, 8, 0], 4, 0).unwrap_err().contains("dimensions"));
        assert!(of([0; 4], 4, 0).unwrap_err().contains("empty"));
        // Without an explicit imageblock: threadgroup memory, a tile size, or both, and a length for the colours alone.
        for (v, want) in [
            ([0, 0, 0, 4096], pass(32, 0, 4096)), ([16, 16, 0, 32768], pass(16, 0, 32768)), ([32, 32, 0, 0], pass(32, 0, 0)),
            ([16, 16, 0, 0], pass(16, 0, 0)), ([16, 16, 8, 0], pass(16, 0, 0)), ([0, 0, 4, 0], pass(32, 0, 0)),
            ([0, 0, 3, 0], pass(32, 0, 0)), ([0, 0, 40, 0], pass(16, 0, 0)),
        ] {
            assert_eq!(of(v, 4, 0), want, "{v:?}");
        }
        for v in [
            [32, 16, 0, 0], [32, 16, 0, 4096], [8, 8, 0, 4096], [16, 16, 0, 4088], [16, 16, 0, 32784],
            [16, 16, 0, 1 << 32], [1 << 32, 1 << 32, 0, 4096], [0, 0, u64::MAX, 0],
        ] {
            assert!(of(v, 4, 0).unwrap_err().starts_with("REFUSED: render pass tile"), "{v:?}");
        }
        assert!(pass_requirements(&tile([0, 0, 0, 4096]), false, 4, 0, &large).is_err());
        // Structs, whatever length the pass has: Apple's order-independent transparency (24 bytes a pixel) just fits
        // 32x32; a larger one takes 16x16 where the app leaves the tile to us, and is refused where it names the larger.
        for (v, colors, block, want) in [
            ([0, 0, 32, 0], 4, 24, 32), ([32, 32, 32, 0], 4, 24, 32), ([0, 0, 4, 0], 4, 4, 32), ([16, 16, 12, 64], 4, 4, 16),
            ([0, 0, 28, 0], 4, 20, 32), ([0, 0, 36, 0], 4, 32, 16), ([0, 0, 4, 0], 4, 32, 16), ([0, 0, 64, 0], 4, 8, 16),
            ([0, 0, 24, 0], 8, 16, 32), ([0, 0, 32, 0], 13, 16, 32), ([0, 0, 40, 0], 17, 16, 16), ([16, 16, 64, 0], 4, 56, 16),
        ] {
            assert_eq!(of(v, colors, block), pass(want, block, v[3] as u32), "{v:?} {colors} {block}");
        }
        for (v, colors, block, why) in [
            ([32, 32, 40, 0], 4, 32, "more than the 32 KB a tile holds"), ([32, 32, 4, 0], 4, 32, "more than the 32 KB a tile holds"),
            ([16, 16, 72, 0], 4, 64, "more than 64 bytes a pixel"), ([0, 0, 4, 0], 12, 56, "more than 64 bytes a pixel"),
            ([0, 0, 73, 0], 4, 0, "more than 64 bytes a pixel"), ([0, 0, 1 << 40, 0], 4, 4, "more than 64 bytes a pixel"),
        ] {
            assert!(of(v, colors, block).unwrap_err().ends_with(why), "{v:?} {colors} {block}");
        }
    }

    /// Several samples a pixel: the size its encoder answered, or one of three that the app names and the tile memory holds.
    #[test]
    fn a_multisampled_pass_has_tiles_that_need_not_be_square() {
        let within = |v: [u64; 4], samples, [size, driver]: [[u32; 2]; 2], colors, block, memory| {
            let body = [vec![0; PASS_BASE], v.iter().flat_map(|v| v.to_le_bytes()).collect()].concat();
            pass_requirements(&body, true, colors, block, &Open { size, driver, samples, memory, needed: true }).map(|t| (t.size, t.threadgroup))
        };
        let of = |v, samples, size, colors, block| within(v, samples, [size; 2], colors, block, 32 << 10);
        for (v, samples, size, colors, want) in [
            ([0, 0, 0, 4096], 4, [32, 16], 4, ([32, 16], 4096)), ([0, 0, 8, 0], 2, [32, 32], 8, ([32, 32], 0)),
            ([0, 0, 64, 0], 8, [16, 16], 4, ([16, 16], 0)), ([16, 16, 0, 1024], 4, [32, 16], 24, ([16, 16], 1024)),
            ([32, 16, 0, 0], 2, [32, 32], 32, ([32, 16], 0)), ([32, 32, 0, 0], 4, [32, 16], 4, ([32, 32], 0)),
            // more colours than a tile of the named size holds, as with one sample a pixel
            ([32, 32, 0, 0], 4, [32, 16], 16, ([32, 32], 0)), ([32, 16, 0, 0], 4, [16, 16], 20, ([32, 16], 0)),
            // a length to reserve that the driver's own tile does not hold: it keeps the colours alone
            ([0, 0, 40, 0], 4, [32, 16], 4, ([32, 16], 0)), ([0, 0, 24, 512], 2, [32, 32], 4, ([32, 32], 512)),
            // also where the client names that tile, as its encoder answered it
            ([32, 16, 40, 0], 4, [32, 16], 4, ([32, 16], 0)), ([32, 32, 24, 512], 2, [32, 32], 4, ([32, 32], 512)),
        ] {
            assert_eq!(of(v, samples, size, colors, 0), Ok(want), "{v:?} {samples}");
        }
        for (v, samples, colors, block, why) in [
            ([32, 32, 16, 0], 4, 4, 0, "more than the 32 KB a tile holds"), ([32, 32, 12, 0], 4, 4, 0, "more than the 32 KB a tile holds"),
            ([16, 32, 0, 0], 4, 4, 0, "explicit tile layout not imported"), ([8, 8, 0, 0], 2, 4, 0, "explicit tile layout not imported"),
            ([0, 0, 0, 1024], 2, 4, 4, "an explicit imageblock with several samples a pixel"),
        ] {
            assert!(of(v, samples, [32, 16], colors, block).unwrap_err().ends_with(why), "{v:?} {samples}");
        }
        let small = [[32, 16]; 2];
        assert_eq!(within([32, 32, 24, 0], 2, small, 24, 0, 48 << 10), Ok(([32, 32], 0)));
        assert!(within([32, 32, 25, 0], 2, small, 24, 0, 48 << 10).unwrap_err().ends_with("more than the 48 KB a tile holds"));
        assert_eq!(within([32, 32, 25, 0], 2, small, 24, 0, 64 << 10), Ok(([32, 32], 0)));
        // Either answer is a tile that reserves the colours alone: the driver's, and the one of a client that counted on 32 KB.
        let both = [[32, 16], [32, 32]];
        assert_eq!(within([32, 32, 40, 0], 2, both, 24, 0, 48 << 10), Ok(([32, 32], 0)));
        assert_eq!(within([32, 16, 64, 0], 2, both, 24, 0, 48 << 10), Ok(([32, 16], 0)));
        // A pass that names no size has the second one's, whatever the driver has.
        assert_eq!(within([0, 0, 0, 1024], 2, both, 24, 0, 48 << 10), Ok(([32, 16], 1024)));
    }

    /// Three RGBA16Float colours with two samples: an older client told the app 32x16, where the driver has 32x32.
    #[test]
    fn a_pass_that_names_no_tile_counts_on_32_kilobytes() {
        let three = [PixelFormat::RGBA16Float; 3];
        for (memory, driver) in [(32, [32, 16]), (48, [32, 32]), (64, [32, 32])] {
            assert_eq!(open_sizes(&three, 2, 0, memory << 10), [[32, 16], driver], "{memory} KB");
        }
        assert_eq!(open_sizes(&three, 1, 40, 64 << 10), [[16, 16]; 2]);
    }

    #[test]
    fn a_multisampled_pass_that_uses_its_tiles_and_names_none_is_an_older_clients() {
        let open = |samples, needed| Open { size: [32, 16], driver: [32, 16], samples, memory: 32768, needed };
        let tile = |v: [u64; 4]| [vec![0; PASS_BASE], v.iter().flat_map(|v| v.to_le_bytes()).collect()].concat();
        for (body, samples, needed, older) in [
            (vec![0; PASS_BASE], 4, true, true), (tile([0, 0, 64, 0]), 4, true, true), (tile([0, 0, 0, 4096]), 2, true, true),
            (tile([32, 16, 64, 0]), 4, true, false), (tile([16, 16, 0, 0]), 8, true, false),
            // nothing sees the tiles, or they do not depend on what the client knows
            (vec![0; PASS_BASE], 4, false, false), (tile([0, 0, 64, 0]), 1, true, false),
        ] {
            assert_eq!(older_client(&body, &open(samples, needed)), older, "{samples} {needed} {:?}", &body[PASS_BASE..]);
        }
    }

    /// tile_size.tsv, which test_tile_client.py holds libsimshim's side to.
    #[test]
    fn a_pass_with_tile_dispatches_begins_at_the_size_its_encoder_answered() {
        let format = |v: &str| PixelFormat::try_from(v.parse::<u32>().unwrap()).unwrap();
        let (mut formats, mut passes) = (0, 0);
        for line in include_str!("../../../../tests/metal/native/tile_size.tsv").lines() {
            match line.split('\t').collect::<Vec<_>>()[..] {
                ["format", f, bytes] => {
                    assert_eq!(tile_bytes(format(f)).to_string(), bytes, "{line}");
                    formats += 1;
                }
                ["pass", colors, samples, memory, sample, "0x0", size] => {
                    let colors: Vec<_> = colors.split(',').filter(|&f| f != "-").map(format).collect();
                    let memory = memory.parse::<u32>().unwrap() << 10;
                    let [w, h] = tile_size(&colors, samples.parse().unwrap(), sample.parse().unwrap(), memory);
                    assert_eq!(format!("{w}x{h}"), size, "{line}");
                    passes += 1;
                }
                // A size the descriptor names: libsimshim's alone.
                ["pass", _, _, _, _, _, _] => {}
                _ => assert!(line.starts_with('#'), "{line}"),
            }
        }
        assert!(formats > 40 && passes > 40);
    }

    #[test]
    fn a_passes_first_tile_dispatch_is_its_own() {
        let commands = |list: &[(u32, u32)]| {
            list.iter().flat_map(|&(kind, side)| [kind, 8, side, side].map(u32::to_le_bytes).concat()).collect::<Vec<u8>>()
        };
        let of = |list: &[(u32, u32)]| tile_seen(&commands(list), list.len() as u32, (7, 7));
        assert_eq!(of(&[]), None);
        // Threadgroup memory of the tile stage alone: the size the encoder answered. An object function's is no tile's.
        let memory = (C_RE_TGMEM, TILE_STAGE);
        assert_eq!(of(&[memory, (C_RE_PIPELINE, 1)]), Some((7, 7)));
        assert_eq!(of(&[memory, (C_RE_DISPATCH_TILE, 16)]), Some((16, 16)));
        assert_eq!(of(&[(C_RE_TGMEM, MESH_STAGE_OBJECT)]), None);
        assert_eq!(of(&[(C_RE_END, 0), memory]), None);
        assert_eq!(of(&[memory, (C_RE_END, 0), (C_RE_DISPATCH_TILE, 16)]), Some((7, 7)));
        assert_eq!(of(&[(C_RE_PIPELINE, 1), (C_RE_DISPATCH_TILE, 16), (C_RE_DISPATCH_TILE, 32)]), Some((16, 16)));
        for end in [C_RE_END, C_RENDER_PASS, C_RENDER_PASS_TILE] {
            assert_eq!(of(&[(C_RE_PIPELINE, 1), (end, 0), (C_RE_DISPATCH_TILE, 16)]), None);
        }
        let cut = commands(&[(C_RE_PIPELINE, 1), (C_RE_DISPATCH_TILE, 16)]);
        assert_eq!(tile_seen(&cut[..cut.len() - 1], 2, (7, 7)), None);
        assert_eq!(tile_seen(&cut, 1, (7, 7)), None);
    }

    #[test]
    fn a_passes_struct_is_its_pipelines() {
        let commands = |list: &[(u32, u64)]| {
            list.iter().flat_map(|&(kind, id)| [&kind.to_le_bytes()[..], &8u32.to_le_bytes(), &id.to_le_bytes()].concat()).collect::<Vec<u8>>()
        };
        let sizes = |id: u64| [0, 0, 24, 4][id as usize];
        let of = |list: &[(u32, u64)]| pass_block(&commands(list), list.len() as u32, sizes);
        assert_eq!(of(&[]), 0);
        assert_eq!(of(&[(C_RE_PIPELINE, 1), (C_RE_END, 0)]), 0);
        assert_eq!(of(&[(C_RE_PIPELINE, 1), (C_RE_DISPATCH_TILE, 3), (C_RE_PIPELINE, 2), (C_RE_PIPELINE, 0), (C_RE_END, 0)]), 24);
        assert_eq!(of(&[(C_RE_PIPELINE, 3), (C_RE_PIPELINE, 2)]), 24);
        // The next pass's are not this one's.
        for end in [C_RE_END, C_RENDER_PASS, C_RENDER_PASS_TILE] {
            assert_eq!(of(&[(C_RE_PIPELINE, 3), (end, 0), (C_RE_PIPELINE, 2)]), 4);
        }
        let cut = commands(&[(C_RE_PIPELINE, 3), (C_RE_PIPELINE, 2)]);
        assert_eq!(pass_block(&cut[..cut.len() - 1], 2, sizes), 4);
        assert_eq!(pass_block(&cut, 1, sizes), 4);
    }

    #[test]
    fn tile_commands_refuse_by_name_and_threadgroup_arguments_are_read() {
        let m = render_command(C_RE_DISPATCH_TILE, &mut Rd::new(&[16, 0, 0, 0, 16, 0, 0, 0]));
        assert!(m.starts_with("REFUSED: dispatchThreadsPerTile:{16, 16}"), "{m}");
        let w = |s: u32| [s, 1, 64, 32].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let m = render_command(C_RE_TGMEM, &mut Rd::new(&w(TILE_STAGE)));
        assert!(m.starts_with("REFUSED: setThreadgroupMemoryLength:64 offset:32 atIndex:1"), "{m}");
        assert!(m.contains(TILE_PIPELINE_ERROR), "{m}");
        assert!(!render_command(C_RE_TGMEM, &mut Rd::new(&w(0))).starts_with("REFUSED"));
        // A native build's tile stage and any build's object stage take the argument; every other stage keeps its
        // refusal, unread.
        for (stage, native) in [
            (TILE_STAGE, true),
            (MESH_STAGE_OBJECT, true),
            (MESH_STAGE_OBJECT, false),
        ] {
            assert_eq!(
                memory_argument(C_RE_TGMEM, &mut Rd::new(&w(stage)), native),
                Ok(Some((stage, 1, 64, 32)))
            );
            let short = memory_argument(C_RE_TGMEM, &mut Rd::new(&w(stage)[..12]), native);
            assert!(short.unwrap_err().starts_with("truncated set"));
        }
        // A dispatch of TILE_STAGE threads across is a dispatch.
        for (kind, stage, native) in [
            (C_RE_TGMEM, TILE_STAGE, false),
            (C_RE_TGMEM, MESH_STAGE_MESH, true),
            (C_RE_TGMEM, 0, true),
            (C_RE_DISPATCH_TILE, TILE_STAGE, true),
        ] {
            let body = w(stage);
            let mut c = Rd::new(&body);
            assert_eq!(memory_argument(kind, &mut c, native), Ok(None));
            assert_eq!((c.at, c.short), (0, false));
        }
        assert_eq!(
            memory_argument(C_RE_TGMEM, &mut Rd::new(&[]), true),
            Ok(None)
        );
        assert!(stage_for(false, TILE_STAGE, &[0, 1, 2, 3]).unwrap_err().contains("setTile*"));
        assert!(stage_for(true, TILE_STAGE, &[0, 1]).is_ok());
        for native in [false, true] {
            assert!(stage_for(native, 2, &[0, 1]).is_err());
            assert!(stage_for(native, 5, &[0, 1, 2, 3]).is_err());
            assert!(stage_for(native, 1, &[0, 1]).is_ok());
        }
    }

    #[test]
    fn tile_request_is_the_workers() {
        // tests/metal/native/tile.py REQUEST and parse: `tile colors [...] samples S matches M`, then `tile: NAME`.
        let mut c = [None, None, None, None, None, None, None, None];
        c[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::BGRA8Unorm));
        let colors = format!("{c:?}");
        let (text, state) =
            tile_request(&["0:BGRA8Unorm".to_owned()], 1, true, "tile_rewrite", &colors, &FunctionConstantValues::defaults());
        assert_eq!(text, "tile colors [\"0:BGRA8Unorm\"] samples 1 matches 1\ntile: tile_rewrite\n");
        let lines: Vec<&str> = state.lines().collect();
        assert_eq!(lines.len(), 4, "{state}");
        assert!(lines[0].starts_with("[Some(ColorAttachmentDescriptor { pixel_format: BGRA8Unorm,"), "{state}");
        assert!(lines[0].contains("write_mask: MTLColorWriteMaskAll"), "{state}");
        assert_eq!(lines[1], "None");
        assert_eq!(lines[2], "FunctionConstantValues { by_index: {}, by_name: {} }");
        assert_eq!(lines[3], "Some(FunctionConstantValues { by_index: {}, by_name: {} })");
    }

    #[test]
    fn memoryless_wire_and_actions() {
        let mut bytes = [0u8; 72];
        bytes[..4].copy_from_slice(&TextureType::Type2D.as_raw().to_le_bytes());
        bytes[4..8].copy_from_slice(&PixelFormat::BGRA8Unorm.as_raw().to_le_bytes());
        bytes[48] = 0x30;
        let mut d = State::texdesc(&mut Rd::new(&bytes)).unwrap();
        assert_eq!(d.storage_mode, StorageMode::Memoryless);
        assert_eq!(d.usage, TextureUsage::RENDER_TARGET);
        assert!(persistent(&d, "getBytes").is_err());
        for load in [0, 2] {
            assert!(attachment(&d, load, 0, false).is_ok());
        }
        assert!(attachment(&d, 1, 0, false).is_err());
        assert!(attachment(&d, 2, 2, true).is_err());
        d.sample_count = 4;
        assert!(attachment(&d, 2, 2, false).is_err());
        assert!(attachment(&d, 2, 2, true).is_ok());
        for store in [1, 3, 4, 5] {
            assert!(attachment(&d, 2, store, true).is_err());
        }
        d.usage |= TextureUsage::SHADER_READ;
        assert!(descriptor(&mut d).is_ok());
        d.usage = TextureUsage::SHADER_READ;
        assert!(descriptor(&mut d).is_err());
        d.storage_mode = StorageMode::Private;
        assert!(persistent(&d, "getBytes").is_ok());
        assert!(attachment(&d, 1, 3, true).is_ok());
    }
}

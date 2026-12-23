//! One metalhostd connection: object table and the VKMTL request handlers.
use crate::proto::*;
use metal2vulkan::bind::SamplerDescriptor;
use metal2vulkan::library::{DynamicLibrary, FunctionConstantValue, FunctionConstantValues, FunctionStage, Library, LibraryType};
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{
    AttributeFormat, BlendFactor, BlendOperation, ColorWriteMask, CompareFunction, CullMode, DataType, DepthClipMode, IndexType, PixelFormat, PrimitiveTopologyClass, PrimitiveType,
    SamplerAddressMode, SamplerBorderColor, SamplerMinMagFilter, SamplerMipFilter, SamplerReductionMode, StencilOperation, StepFunction, TextureSwizzle, TextureSwizzleChannels, TextureType, TextureUsage, TriangleFillMode,
    VertexFormat, VertexStepFunction, Winding,
};
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, DynamicLibraries, FunctionDescriptor, RenderPipelineDescriptor, StageInputAttributeDescriptor, StageInputDescriptor, StageInputLayoutDescriptor, VertexAttributeDescriptor,
    VertexBufferLayoutDescriptor, VertexDescriptor,
};
use metal2vulkan::pipeline::{ComputePipelineDescriptor, StageSource};
use metal2vulkan_runtime::{
    BlitCommandEncoder, Buffer, BufferLayout, ClearColor, CommandBuffer, CommandBufferStatus, CommandQueue, ComputeCommandEncoder, ComputePipelineState, DepthStencilState, Device, DispatchType,
    HostBytes, IndexBuffer, IndexClass, LoadAction, MemoryClass, MultisampleDepthResolveFilter, MultisampleStencilResolveFilter, NumberedSampler, Region, RenderCommandEncoder,
    RenderPassDescriptor, RenderPipelineState, Resource, ResourceUsage, SamplerReads, SamplerState,
    ScissorRect, SharedEvent, Stages, StorageMode, StoreAction, Texture, TextureDescriptor, TexturePlace, Viewport,
};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

type Res<T> = Result<T, String>;

/// A vertex or stage input buffer layout's wire stride: ~0 is MTLBufferLayoutStrideDynamic (None), which each bind
/// states (setVertexBuffer:offset:attributeStride:atIndex:, conn/stride.rs).
fn layout_stride(stride: u32) -> Option<u32> {
    (stride != u32::MAX).then_some(stride)
}

/// The prefix of a line for a request that native AGX refused. Every such line carries it, so
/// the kits count refusals by it: none is silent.
fn refusal() -> &'static str {
    if cfg!(feature = "native-agx") {
        "NATIVE REFUSAL: native AGX required, "
    } else {
        ""
    }
}

/// Whether the pipeline request being handled only failed because its compile runs on: the serve loop handles it again
/// once the compiler is done, so its failure is not the pipeline's.
fn compile_runs_on() -> bool {
    #[cfg(feature = "native-agx")]
    return metal2vulkan_runtime::agx_deferred();
    #[cfg(not(feature = "native-agx"))]
    false
}

/// What an app's NSError says of a refused pipeline.
fn refused_text(e: &str) -> String {
    if cfg!(feature = "native-agx") {
        format!("native AGX: {e}")
    } else {
        e.to_string()
    }
}

/// x86Sim (plain): pipelines whose translation failed over their dynamic libraries (`State::note_dynamic_refusal`).
static DYNAMIC_REFUSALS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// x86Sim: by install name, the library of `libs` (id, library type, install name, and what the caller keeps of it; in
/// any order) that a dependency on that name finds: the dynamic library (`MTLLibraryTypeDynamic`) of that install
/// name, the lowest id if several. A library of another type, or one without an install name, no name finds.
fn dynamic_by_install_name<'a, T>(libs: impl IntoIterator<Item = (u64, LibraryType, Option<&'a str>, T)>) -> BTreeMap<&'a str, (u64, T)> {
    let mut found: BTreeMap<&str, (u64, T)> = BTreeMap::new();
    for (id, ty, name, lib) in libs {
        let Some(name) = name.filter(|_| ty == LibraryType::Dynamic) else {
            continue;
        };
        if found.get(name).is_none_or(|(held, _)| id < *held) {
            found.insert(name, (id, lib));
        }
    }
    found
}

/// x86Sim: whether this message lets go of a dynamic library, which it takes out of `dylibs` then: no install name finds
/// it any more. The rest of the message waits while a pipeline waits for its compiler: that pipeline's request is handled
/// again when the compiler is done, with the `dylibs` there were when it came, and reads the library only then
/// (`State::dynamic_record`). Nothing of the pipeline holds the library, as its functions hold theirs, and an app may
/// drop it as soon as it has asked for the pipeline.
#[cfg(any(feature = "native-agx", test))]
fn drops_dynamic_library(dylibs: &mut BTreeSet<u64>, op: u32, seq: u64, payload: &[u8]) -> bool {
    op == OBJ_DEL && seq == 0 && payload.first_chunk().is_some_and(|id| dylibs.remove(&u64::from_le_bytes(*id)))
}

/// x86Sim (plain): why a translation refused a pipeline stage over its dynamic libraries, by name; `None` for any
/// other error. Either an install name the stage's search reaches has no dynamic library this connection holds (its
/// LIB_NEW never came, or came after the pipeline's: Metal loads the libraries a stage names when it makes the
/// pipeline, and the creation fails when one cannot be loaded), or no library the stage links exports an import.
fn dynamic_refusal(e: &metal2vulkan_runtime::Error) -> Option<String> {
    use metal2vulkan::error::{Error as Translation, RuntimeInput};
    let metal2vulkan_runtime::Error::Translation { error: Translation::NeedsInput(input), .. } = e else {
        return None;
    };
    match input {
        RuntimeInput::DynamicLibrary { install_name } => {
            Some(format!("dynamic library {install_name} not loaded (no dynamic library of that install name came before the pipeline)"))
        }
        RuntimeInput::DynamicSymbol { symbol } => Some(format!("undefined symbol {symbol} (no dynamic library the stage links exports it)")),
        _ => None,
    }
}

/// x86Sim: VKMTL_CPS_NEW's trailing stage input descriptor (MTLComputePipelineDescriptor.stageInputDescriptor):
/// {u32 has, u32 indexType, u32 indexBufferIndex, u32 nlayouts, u32 nattrs, u32 pad, nlayouts x vkmtl_vlayout,
///  nattrs x vkmtl_vattr}; a layout's stride ~0 is MTLBufferLayoutStrideDynamic.
fn stage_input_desc(r: &mut Rd) -> Res<Option<StageInputDescriptor>> {
    let (has, index_type, index_buffer, nl, na, _) = (r.u32(), r.u32(), r.u32(), r.u32(), r.u32(), r.u32());
    let mut d = StageInputDescriptor::new();
    d.index_type = IndexType::try_from(index_type).map_err(err("stage input index type"))?;
    d.index_buffer_index = index_buffer;
    for _ in 0..nl {
        let (index, stride, step, rate) = (r.u32(), r.u32(), r.u32(), r.u32());
        let mut l = StageInputLayoutDescriptor::new(layout_stride(stride));
        l.step_function = StepFunction::try_from(step).map_err(err("stage input step function"))?;
        l.step_rate = rate;
        d.layouts.insert(index, l);
    }
    for _ in 0..na {
        let (index, format, offset, bi) = (r.u32(), r.u32(), r.u32(), r.u32());
        let f = AttributeFormat::try_from(format).map_err(err("stage input attribute format"))?;
        d.attributes.insert(index, StageInputAttributeDescriptor::new(f, offset, bi));
    }
    if r.short {
        return Err("truncated CPS_NEW stage input".into());
    }
    Ok(if has != 0 { Some(d) } else { None })
}

fn err<E: std::fmt::Display>(what: &str) -> impl FnOnce(E) -> String + '_ {
    move |e| format!("{what}: {e}")
}

/// The new runtime places every texture and sampler state at an index of set 1 that the consumer chooses from its
/// grants (Set 1 and index grants in metal2vulkan-runtime's README); one device serves every connection, so the
/// indices are the process's. A released index is handed out again only after REUSE_DELAY: the runtime leaves a
/// placement at an index that work committed before its release still reads undefined, and nothing here tracks a
/// release's command buffers, so the delay stands in for their retirement. Constexpr samplers keep the index their
/// state words took first, for good (few distinct ones), as the conformance suite's consumer does.
struct IndexPool {
    /// the class's range
    start: u32,
    /// next never-used index of the class's range
    fresh: u32,
    end: u32,
    /// released indices with their release time, oldest first
    released: VecDeque<(u32, std::time::Instant)>,
}

const REUSE_DELAY: std::time::Duration = std::time::Duration::from_secs(5);

/// The first sampler index handed out. An Apple-compiled argument-buffer stage samples its own
/// constexpr samplers through the sampler heap with handles 0 to 15, its constant indices, so the
/// native driver keeps those indices for them (`ISIM_HEAP_FIRST_SAMPLER` in `hk_isim.h`).
const FIRST_SAMPLER: u32 = 16;

impl IndexPool {
    fn new(class: IndexClass) -> IndexPool {
        let r = class.range();
        let start = if class == IndexClass::Sampler { r.start.max(FIRST_SAMPLER) } else { r.start };
        IndexPool { start, fresh: start, end: r.end, released: VecDeque::new() }
    }
    /// (indices held, released ones waiting out REUSE_DELAY counted as free; the class's indices)
    fn usage(&self) -> (u32, u32) {
        (self.fresh - self.start - self.released.len() as u32, self.end - self.start)
    }
    fn take(&mut self) -> Option<u32> {
        if self.released.front().is_some_and(|(_, t)| t.elapsed() >= REUSE_DELAY) {
            return self.released.pop_front().map(|(i, _)| i);
        }
        if self.fresh < self.end {
            self.fresh += 1;
            return Some(self.fresh - 1);
        }
        // every index is live or released moments ago: take the oldest release
        self.released.pop_front().map(|(i, _)| i)
    }
}

struct Indices {
    texture: IndexPool,
    sampler: IndexPool,
    constexprs: HashMap<[u64; 2], u32>,
}

static INDICES: std::sync::LazyLock<Mutex<Indices>> =
    std::sync::LazyLock::new(|| Mutex::new(Indices { texture: IndexPool::new(IndexClass::Texture), sampler: IndexPool::new(IndexClass::Sampler), constexprs: HashMap::new() }));

impl Indices {
    fn pool(&mut self, class: IndexClass) -> &mut IndexPool {
        if class == IndexClass::Texture {
            &mut self.texture
        } else {
            &mut self.sampler
        }
    }
}

fn indices() -> std::sync::MutexGuard<'static, Indices> {
    INDICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Grants the device both classes' whole ranges, once, before any texture or sampler is made.
pub fn grant_indices(device: &Device) -> Res<()> {
    for class in [IndexClass::Texture, IndexClass::Sampler] {
        let r = class.range();
        // the grant lasts as long as the device; nothing needs its handle
        let _: metal2vulkan_runtime::IndexGrant = device.grant_indices(class, r.start, r.end - r.start).map_err(err("grant_indices"))?;
    }
    Ok(())
}

fn take_index(class: IndexClass) -> Res<u32> {
    indices().pool(class).take().ok_or_else(|| format!("no free {class:?} index"))
}

fn release_index(class: IndexClass, index: u32) {
    indices().pool(class).released.push_back((index, std::time::Instant::now()));
}

/// x86Sim (issue #295): a sampler state's descriptor as metalhostd sends it (vkmtl_samplerdesc's words:
/// filters, address modes, border colour, normalized, the LOD clamps' bits, lodAverage, maxAnisotropy, compare, then
/// reductionMode and lodBias's bits).
/// Everything of a sampler state the GPU sees is in it: its label and supportArgumentBuffers stay in metalhostd.
type SamplerKey = [u32; 15];

/// x86Sim (issue #295): sampler states are shared by descriptor across every connection. Each state used to take an
/// index of the sampler arrays of its own (3,999 for the whole process, `IndexClass::Sampler`), and every phone's
/// SpringBoard, UI services and apps make the same few dozen descriptors over and over: at ~31 phones on one mtlvk the
/// indices ran out ("no free Sampler index") and apps aborted ("unable to allocate sampler state"). A state of an
/// equal descriptor is now the same runtime state, at the same index with the same gpuResourceID, which is what the
/// GPU reads of it either way; its LOD-clamp variants are a cache of the state's. The state and its index go once
/// the last Metal sampler object of its descriptor is deleted or its connection ends.
struct SharedSampler {
    state: SamplerState,
    index: u32,
    /// the Metal sampler objects of every connection holding it
    holders: u32,
}

static SAMPLERS: std::sync::LazyLock<Mutex<HashMap<SamplerKey, SharedSampler>>> = std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

fn shared_samplers() -> std::sync::MutexGuard<'static, HashMap<SamplerKey, SharedSampler>> {
    SAMPLERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The shared state of `key` for one more Metal sampler object, made by `make` at a new index where none lives.
fn take_sampler(key: SamplerKey, make: impl FnOnce(u32) -> Result<SamplerState, String>) -> Res<SamplerState> {
    let mut all = shared_samplers();
    if let Some(s) = all.get_mut(&key) {
        s.holders += 1;
        return Ok(s.state.clone());
    }
    let index = take_index(IndexClass::Sampler)?;
    match make(index) {
        Ok(state) => {
            all.insert(key, SharedSampler { state: state.clone(), index, holders: 1 });
            Ok(state)
        }
        Err(e) => {
            drop(all);
            release_index(IndexClass::Sampler, index);
            Err(e)
        }
    }
}

/// One Metal sampler object of `key` fewer: the last one's going drops the state and gives its index back.
fn give_sampler(key: &SamplerKey) {
    let gone = {
        let mut all = shared_samplers();
        let Some(s) = all.get_mut(key) else { return };
        s.holders -= 1;
        if s.holders > 0 {
            return;
        }
        all.remove(key)
    };
    if let Some(s) = gone {
        let index = s.index;
        // the runtime's release of the state (and its device samplers) runs outside the table's lock
        drop(s);
        release_index(IndexClass::Sampler, index);
        crate::bufstate::indices(false);
    }
}

/// x86Sim (issue #295): the set-1 indices in use, for mtlvk.log's connect/close lines and `<socket>.state`
/// (`x86sim limits`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct IndexUse {
    /// sampler indices held (shared sampler states and constexpr samplers) / the class's indices
    pub sampler_used: u32,
    pub sampler_max: u32,
    /// Metal sampler objects alive on every connection, and the distinct states they share
    pub sampler_objects: u32,
    pub sampler_states: u32,
    pub texture_used: u32,
    pub texture_max: u32,
}

pub fn index_use() -> IndexUse {
    let (sampler_objects, sampler_states) = {
        let all = shared_samplers();
        (all.values().map(|s| s.holders).sum(), all.len() as u32)
    };
    let i = indices();
    let ((sampler_used, sampler_max), (texture_used, texture_max)) = (i.sampler.usage(), i.texture.usage());
    IndexUse { sampler_used, sampler_max, sampler_objects, sampler_states, texture_used, texture_max }
}

impl std::fmt::Display for IndexUse {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "sampler indices {}/{} ({} sampler objects share {} states), texture indices {}/{}",
            self.sampler_used, self.sampler_max, self.sampler_objects, self.sampler_states, self.texture_used, self.texture_max
        )
    }
}

/// A pipeline's numbered samplers: a constexpr sampler takes the index its state words took first; a texture read's
/// or write's sampler takes nothing at its index (0).
fn sampler_ids(samplers: &[NumberedSampler]) -> Result<Vec<u32>, metal2vulkan_runtime::Error> {
    let mut i = indices();
    let mut out = Vec::with_capacity(samplers.len());
    for s in samplers {
        out.push(match s {
            NumberedSampler::Constexpr(words) => match i.constexprs.get(words) {
                Some(&x) => x,
                None => {
                    // an exhausted pool answers 0: the runtime refuses the state rather than share an index
                    let x = i.sampler.take().unwrap_or(0);
                    i.constexprs.insert(*words, x);
                    x
                }
            },
            _ => 0,
        });
    }
    Ok(out)
}

/// The index a texture of `pf` and `usage` takes: where shaders reach it (shader read or write, no usage bit,
/// which is every usage, or a colour render target, which a fragment function reads through its attachment).
fn texture_reached(pf: PixelFormat, usage: TextureUsage) -> bool {
    let reached = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
    let color_target = usage.contains(TextureUsage::RENDER_TARGET) && !metal2vulkan::metal::format::is_depth_stencil(pf);
    usage.is_empty() || usage.intersects(reached) || color_target
}

/// MTLTextureSwizzleChannels as metalhostd packs it (vk_swizzle_bits): red's source in the low byte, then green's,
/// blue's and alpha's.
fn swizzle_channels(bits: u32) -> Res<TextureSwizzleChannels> {
    let c = |b: u32| TextureSwizzle::try_from((bits >> b) & 0xff).map_err(err("swizzle"));
    Ok(TextureSwizzleChannels::new(c(0)?, c(8)?, c(16)?, c(24)?))
}

fn origin3(x: u64, y: u64, z: u64) -> [u32; 3] {
    [x as u32, y as u32, z as u32]
}

fn load_action(raw: u32) -> Res<LoadAction> {
    Ok(match raw {
        0 => LoadAction::DontCare,
        1 => LoadAction::Load,
        2 => LoadAction::Clear,
        _ => return Err(format!("load action {raw}")),
    })
}

fn store_action(raw: u32) -> Res<StoreAction> {
    Ok(match raw {
        0 => StoreAction::DontCare,
        1 => StoreAction::Store,
        2 => StoreAction::MultisampleResolve,
        3 => StoreAction::StoreAndMultisampleResolve,
        4 => StoreAction::Unknown,
        5 => StoreAction::CustomSampleDepthStore,
        _ => return Err(format!("store action {raw}")),
    })
}

/// MTLMultisampleDepthResolveFilter, from a depth attachment record's resolveFilter word.
fn depth_resolve_filter(raw: u32) -> Res<MultisampleDepthResolveFilter> {
    Ok(match raw {
        0 => MultisampleDepthResolveFilter::Sample0,
        1 => MultisampleDepthResolveFilter::Min,
        2 => MultisampleDepthResolveFilter::Max,
        _ => return Err(format!("depth resolve filter {raw}")),
    })
}

/// MTLMultisampleStencilResolveFilter, from a stencil attachment record's resolveFilter word.
fn stencil_resolve_filter(raw: u32) -> Res<MultisampleStencilResolveFilter> {
    Ok(match raw {
        0 => MultisampleStencilResolveFilter::Sample0,
        1 => MultisampleStencilResolveFilter::DepthResolvedSample,
        _ => return Err(format!("stencil resolve filter {raw}")),
    })
}

fn viewport(c: &mut Rd) -> Viewport {
    Viewport { origin_x: c.f64(), origin_y: c.f64(), width: c.f64(), height: c.f64(), znear: c.f64(), zfar: c.f64() }
}

/// MTLResourceUsage bits (read 1, write 2, sample 4) as the runtime's.
fn resource_usage(bits: u32) -> ResourceUsage {
    let mut u = ResourceUsage::READ;
    if bits & 2 != 0 {
        u = if bits & 1 != 0 { u | ResourceUsage::WRITE } else { ResourceUsage::WRITE };
    }
    if bits & 4 != 0 {
        u = u | ResourceUsage::SAMPLE;
    }
    u
}

fn place(slice: u64, level: u64, origin: [u32; 3]) -> TexturePlace {
    TexturePlace { slice: slice as u32, level: level as u32, origin }
}

/// The device's name and the `registryID` mtlvk answers for it: Vulkan's vendor and device ids (the old runtime's
/// `Device::name` / `registry_id`, which the new one does not keep).
pub fn device_identity(device: &Device) -> (String, u64) {
    let raw = device.raw();
    // SAFETY: a query of the device's own physical device.
    let p = unsafe { raw.instance.get_physical_device_properties(raw.physical_device) };
    let name = p.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
    (name, ((p.vendor_id as u64) << 32) | p.device_id as u64)
}

/// The MTLDeviceFeatureProfile a real iOS device with this GPU reports, from Borealis' device name ("Apple M3 Pro (G15S
/// B1)", "Apple A18 Pro (G17P B1)"); 0 for any other device. The simulator's Metal derives the GPU families from it
/// (getSupportedFamilies): 8 = Apple7 + Metal3 (G13), 9 = Apple8 (G14), 10 = Apple9 (G15, G16, the A18 Pro's G17P),
/// 12 = Apple10 (the M5's G17). HELLO sends it only from a native AGX build: there Apple's compiled shaders run as on
/// the device, and what it lacks is refused when a pipeline is made.
pub fn gpu_feature_profile(name: &str) -> u32 {
    match gpu_generation(name) {
        Some((13, _)) => 8,
        Some((14, _)) => 9,
        Some((15 | 16, _) | (17, b'P')) => 10,
        Some((17, _)) => 12,
        _ => 0,
    }
}

/// The generation and variant in Borealis' device name: 15 and `S` of "Apple M3 Pro (G15S B1)".
fn gpu_generation(name: &str) -> Option<(u32, u8)> {
    let rest = &name[name.find("(G")? + 2..];
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    Some((rest[..digits].parse().ok()?, *rest.as_bytes().get(digits)?))
}

/// What the samplers of the GPU behind an `MTLDevice` read of a descriptor's iOS 26 properties. A native GPU's hardware
/// sampler has a field for `lodBias` from G16 on and one for `reductionMode` on the M5's G17 (Borealis,
/// `agx_chip_sampler_generation`; the A18's G17P and G17A have G16's sampler), and Apple's compiled shaders read
/// nothing else. A translating build's device has both.
fn sampler_reads(name: &str) -> SamplerReads {
    let all = SamplerReads { lod_bias: true, reduction: true };
    if !cfg!(feature = "native-agx") {
        return all;
    }
    match gpu_generation(name) {
        Some((..=15, _)) => SamplerReads::default(),
        Some((16, _) | (17, b'P' | b'A')) => SamplerReads { reduction: false, ..all },
        _ => all,
    }
}

/// The feature profile HELLO sends: the host's (`name_profile`: [`gpu_feature_profile`]) from a native AGX build, 1
/// from a translating one (Apple1 and Apple2, Apple's own simulator client). metalhostd keeps it as the device's
/// profile and answers it in every client's connect reply (hostFeatureProfile), from which MTLSimDriver also derives
/// the device's limits. libsimshim (shim_process_profile) answers 1 in every process but a user-installed app (an
/// executable under the device's `Containers/Bundle/Application/`); a user app answers a native host's profile, and a
/// translating host's 1 as metalhostd's translation profile 10001 (Mac2, and libsimshim's Apple1 to 7: image cube
/// arrays, which Godot needs). One mtlvk connection serves the whole device (metalhostd's), so the per-process choice
/// can only be made in the client, where simshim reads its own executable path. A translating build keeps 1 so that
/// system UI (backboardd, SpringBoard, daemons, the apps under /Applications) sees profile 1 end to end, the client's
/// _hostFeatureProfile and limits included: with 10001 there backboardd's device had a Mac GPU's limits under
/// simshim's profile-1 answers, and M5's plain Home lost its wallpaper glow (cube1 g17s). Nor does system UI pick
/// CoreAnimation's imageblock paths (a refused kernel aborts backboardd) or, on a translating build, its compute paths
/// (a long glass-luma or variable blur dispatch through the translation starved rendering for 29 s and fail-stopped
/// M3's GPU: boot27b plain, when backboardd had 10001). The rule reads the build and the device name's profile, never
/// a chip or process name list.
pub fn hello_profile(native: bool, name_profile: u32) -> u32 {
    const TRANSLATING: u32 = 1;
    if native {
        name_profile
    } else {
        TRANSLATING
    }
}

/// MTLFunctionType of a library function's stage (0 where Metal names none).
fn function_type(stage: FunctionStage) -> u32 {
    match stage {
        FunctionStage::Vertex => 1,
        FunctionStage::Fragment => 2,
        FunctionStage::Kernel => 3,
        FunctionStage::Extern => 4,
        FunctionStage::Visible => 5,
        FunctionStage::Intersection => 6,
        FunctionStage::Mesh => 7,
        FunctionStage::Object => 8,
        _ => 0,
    }
}

/// A shared buffer of `len` bytes the runtime places in a block of its own (the block goes back with the buffer).
fn own_buffer(device: &Device, len: u64) -> Res<Buffer> {
    let block = device.take_block(MemoryClass::Shared, len.max(1)).map_err(err("take_block"))?;
    device.new_buffer(block.id, 0, len.max(1), Some(0)).map_err(err("new_buffer"))
}

/// A MAP_SHARED mapping of a memfd from metalhostd.
struct Mapping {
    base: *mut u8,
    len: usize,
}
// SAFETY: plain shared memory; the GPU and both processes access it under Metal's rules.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}
thread_local! {
    // x86Sim debug: the color attachment ids of the render pass last decoded (MTLVK_DUMP_IDS)
    static LAST_PASS_IDS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    // x86Sim debug: MTLVK_DUMP_SAMPLED_BY=<fragment function>: the textures its draws sample are dumped with the pass
    static PIPE_NAMES: RefCell<HashMap<u64, String>> = RefCell::new(HashMap::new());
    static SAMPLED_MATCH: Cell<bool> = const { Cell::new(false) };
    static SKIP_PASS: Cell<bool> = const { Cell::new(false) };
    static CUR_PSO: RefCell<String> = const { RefCell::new(String::new()) };
    static SKIP_PASS_RESOLVES: Cell<bool> = const { Cell::new(false) };
    static BOUND: RefCell<HashMap<(u32, u32), (u64, u64)>> = RefCell::new(HashMap::new());
    static SAMPLED: RefCell<Vec<(Texture, u64)>> = const { RefCell::new(Vec::new()) };
}
static DUMP_T0: std::sync::LazyLock<std::time::Instant> = std::sync::LazyLock::new(std::time::Instant::now);

/// x86Sim debug knobs, read once (several are looked at for every command).
struct Knobs {
    /// MTLVK_LOG_PASSES: every pass, binding and draw on stderr (and every compute encoder's dispatch type, and the
    /// compute and render memory barriers)
    log_passes: bool,
    /// MTLVK_DUMP_PASSES=<dir>
    dump_dir: Option<String>,
    /// MTLVK_DUMP_IDS=<hex ids,...>: only passes rendering into one of these textures
    dump_ids: Option<Vec<u64>>,
    /// MTLVK_DUMP_RESOLVES: only passes with a resolve texture
    dump_resolves: bool,
    /// MTLVK_DUMP_PASSES without MTLVK_DUMP_IDS or MTLVK_DUMP_RESOLVES: compute encoders are dumped too
    dump_compute: bool,
    /// MTLVK_DUMP_AFTER=<seconds since mtlvk started> before the pass dump starts
    dump_after: Option<f64>,
    /// MTLVK_DUMP_MAX: command buffers with render passes dumped (default 60)
    dump_max: u32,
    dump_sampled_by: Option<String>,
    /// MTLVK_DUMP_REPLACE=<dir>: every replaceRegion's bytes
    dump_replace: Option<std::ffi::OsString>,
    skip_resolve_draws: bool,
    skip_frag: Option<String>,
    skip_pso: Option<String>,
    draw_stats: bool,
    occlusion_hack: bool,
}

static KNOBS: std::sync::LazyLock<Knobs> = std::sync::LazyLock::new(|| {
    let var = |k: &str| std::env::var(k).ok();
    let set = |k: &str| std::env::var_os(k).is_some();
    let dump_dir = var("MTLVK_DUMP_PASSES");
    Knobs {
        log_passes: set("MTLVK_LOG_PASSES"),
        dump_compute: dump_dir.is_some() && !set("MTLVK_DUMP_IDS") && !set("MTLVK_DUMP_RESOLVES"),
        dump_dir,
        dump_ids: var("MTLVK_DUMP_IDS").map(|l| l.split(',').filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect()),
        dump_resolves: set("MTLVK_DUMP_RESOLVES"),
        dump_after: var("MTLVK_DUMP_AFTER").and_then(|v| v.parse().ok()),
        dump_max: var("MTLVK_DUMP_MAX").and_then(|v| v.parse().ok()).unwrap_or(60),
        dump_sampled_by: var("MTLVK_DUMP_SAMPLED_BY"),
        dump_replace: std::env::var_os("MTLVK_DUMP_REPLACE"),
        skip_resolve_draws: set("MTLVK_SKIP_RESOLVE_DRAWS"),
        skip_frag: var("MTLVK_SKIP_FRAG"),
        skip_pso: var("MTLVK_SKIP_PSO"),
        draw_stats: set("MTLVK_DRAW_STATS"),
        occlusion_hack: set("MTLVK_OCCLUSION_HACK"),
    }
});

impl Knobs {
    /// MTLVK_DUMP_AFTER has passed (or is unset)
    fn dump_started(&self) -> bool {
        self.dump_after.is_none_or(|after| DUMP_T0.elapsed().as_secs_f64() >= after)
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: our own mapping, unmapped once.
        unsafe { libc::munmap(self.base.cast(), self.len) };
    }
}

/// A buffer whose pages could not be imported: the runtime owns the GPU copy, and the shared mapping
/// is synchronised with it around each command buffer (copy before commit, back after completion).
#[derive(Clone)]
struct Mirror {
    buffer: Buffer,
    /// keeps `ptr..ptr + len` mapped
    _map: Arc<Mapping>,
    ptr: usize,
    len: usize,
    /// x86Sim: the bytes last copied to the GPU (MTLVK_MIRROR_CHANGED), which `to_host` compares the GPU copy
    /// against. Empty until the first `to_gpu`.
    sent: Arc<std::sync::Mutex<Vec<u8>>>,
}

/// x86Sim: the unit `Mirror::to_host` compares (a cache line); in one that changed, the 4-byte words that did are stored.
const MIRROR_CHUNK: usize = 64;

impl Mirror {
    fn to_gpu(&self) {
        let Some(c) = self.buffer.contents() else { return };
        if !*MIRROR_CHANGED {
            // SAFETY: both ranges are `len` bytes of live mappings.
            unsafe { std::ptr::copy_nonoverlapping(self.ptr as *const u8, c.as_ptr(), self.len) };
            return;
        }
        // The host pages are shared with guest processes that may write them while this runs: they are read once,
        // into `sent`, and the GPU gets that same copy, so the two agree byte for byte.
        let mut sent = self.sent.lock().unwrap_or_else(|e| e.into_inner());
        sent.resize(self.len, 0);
        // In blocks that stay in the cache, so the second copy reads `sent` from there and not from memory.
        const BLOCK: usize = 64 << 10;
        let mut at = 0;
        while at < self.len {
            let n = BLOCK.min(self.len - at);
            // SAFETY: `at..at + n` lies inside the host mapping, `sent` and the GPU buffer, each `len` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping((self.ptr as *const u8).add(at), sent.as_mut_ptr().add(at), n);
                std::ptr::copy_nonoverlapping(sent.as_ptr().add(at), c.as_ptr().add(at), n);
            }
            at += n;
        }
    }
    /// Copies the GPU's copy back to the host pages. x86Sim: only the chunks the GPU changed since `to_gpu`. A
    /// whole copy put back every byte as it was at `to_gpu`, over whatever a guest process wrote to the pages while
    /// the command buffer ran: with an older metalhostd (every mirror copied around every command buffer) a surface
    /// the CPU was filling (the wallpaper, an icon) lost those writes and showed black or nothing.
    fn to_host(&self) {
        let Some(c) = self.buffer.contents() else { return };
        let sent = if *MIRROR_CHANGED { Some(self.sent.lock().unwrap_or_else(|e| e.into_inner())) } else { None };
        let Some(mut sent) = sent.filter(|s| s.len() == self.len) else {
            // SAFETY: both ranges are `len` bytes of live mappings.
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), self.ptr as *mut u8, self.len) };
            return;
        };
        // SAFETY: the GPU buffer's `len` bytes; the host pages are written only through raw stores below.
        let gpu = unsafe { std::slice::from_raw_parts(c.as_ptr() as *const u8, self.len) };
        let host = self.ptr as *mut u8;
        let mut at = 0;
        while at < self.len {
            let end = (at + MIRROR_CHUNK).min(self.len);
            let (g, s) = (&gpu[at..end], &mut sent[at..end]);
            if g != &*s {
                // Within a changed chunk only the 4-byte words the GPU changed are stored: the guest's CPU may have
                // written the chunk's other bytes while the command buffer ran (shared memory keeps both writers'
                // bytes), and a whole-chunk copy would put the snapshot's back over them. As fast as the copy.
                let mut i = 0;
                while i + 4 <= g.len() {
                    let w = u32::from_ne_bytes(g[i..i + 4].try_into().unwrap());
                    if w != u32::from_ne_bytes(s[i..i + 4].try_into().unwrap()) {
                        // SAFETY: `at + i..at + i + 4` lies inside the host mapping's `len` bytes.
                        unsafe { std::ptr::write_unaligned(host.add(at + i) as *mut u32, w) };
                    }
                    i += 4;
                }
                for j in i..g.len() {
                    if g[j] != s[j] {
                        // SAFETY: `at + j` lies inside the host mapping's `len` bytes.
                        unsafe { *host.add(at + j) = g[j] };
                    }
                }
                s.copy_from_slice(g);
            }
            at = end;
        }
    }
}

enum Obj {
    Accel(metal2vulkan_runtime::AccelerationStructure),
    Buf(Buffer),
    Tex(Texture),
    Queue(CommandQueue),
    Event(SharedEvent),
    Lib(Library),
    /// a library function with the constant values it was made with
    Func(FunctionDescriptor),
    Pso(ComputePipelineState),
    Sampler(SamplerState),
    Rps(RenderPipelineState),
    /// A refused render pipeline. The app gets nil and the reason; a command buffer that names this id fails with it. For
    /// an app that draws with nil, Apple's deserializer in metalhostd raises ("Attempting to draw with nil pipeline
    /// state"), which aborted metalhostd and took the GPU from every app; vkmtl.m (vk_segments) fails that command buffer.
    RpsFailed,
    /// The same for a compute pipeline ("Attempting to dispatch without pipeline set").
    PsoFailed,
    Dss(DepthStencilState),
    /// A mesh render pipeline (conn/mesh.rs).
    MeshRps(Box<mesh::MeshPso>),
}

/// The encoder a command buffer's commands are going into.
enum Enc {
    None,
    Accel,
    // boxed: each encoder is 1-3.5 KB, moved at every encoder change
    Blit(Box<BlitCommandEncoder>),
    Compute(Box<ComputeCommandEncoder>),
    Render(Box<RenderCommandEncoder>),
}

impl Enc {
    fn end(&mut self) -> Res<()> {
        match std::mem::replace(self, Enc::None) {
            Enc::None => {}
            Enc::Accel => return Err("missing AS encoder end".into()),
            Enc::Blit(b) => b.end_encoding(),
            Enc::Compute(c) => c.end_encoding(),
            Enc::Render(r) => r.end_encoding(),
        }
        Ok(())
    }
}

/// x86Sim: where a VRAM render target's texels go back to: the IOSurface's buffer, at the plane's offset and pitch.
struct Proxy {
    buf: Buffer,
    /// the surface's buffer id, for the mirrors a command buffer reaches
    buf_id: u64,
    offset: u64,
    bpr: u64,
    host_written: bool,
    /// Aliases of the same VRAM texture must agree on the last upload.
    refresh: Rc<SurfaceRefresh>,
}

/// x86Sim: a surface a command buffer writes (`State::copied`): the copy back of what it drew in VRAM, or a buffer or
/// texture over the surface itself, which may only be read (its commands do not say). Until that command buffer is
/// complete, and a mirror it wrote is copied to the surface, the surface's bytes are the old ones for the CPU, so their
/// hash says nothing about it.
struct CopiedBack {
    /// the surface's memfd (device, inode) and the bytes of it the command buffer may write
    memfd: (u64, u64),
    span: std::ops::Range<u64>,
    /// the buffer it writes them through, and the memfd offset that buffer starts at
    buf: Buffer,
    at: u64,
    /// set by the command buffer's completed handler, which every committed one runs
    done: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// its queue, and the last work `State::flow` knew as it was committed
    behind: (u64, u64),
    /// the log has it that a read did not wait for its end
    told: Cell<bool>,
}

impl CopiedBack {
    fn pending(&self) -> bool {
        !self.done.load(std::sync::atomic::Ordering::Acquire)
    }

    fn reaches(&self, memfd: (u64, u64), span: &std::ops::Range<u64>) -> bool {
        self.memfd == memfd && self.span.start < span.end && span.start < self.span.end
    }

    /// Whether the buffer it writes through holds `span` of the surface.
    fn holds(&self, span: &std::ops::Range<u64>) -> bool {
        self.at <= span.start && span.end - self.at <= self.buf.length()
    }

    /// Wait for the end of the command buffer, but not for good, and not where it waits for an event nobody has signalled:
    /// the signal may be a request this loop has still to read.
    fn finish(&self, until: std::time::Instant, flow: &hold::Flow) -> bool {
        while self.pending() && std::time::Instant::now() < until && !flow.stands(self.behind.0, self.behind.1) {
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
        !self.pending()
    }
}

#[derive(Default)]
struct SurfaceRefresh {
    hash: Cell<Option<u64>>,
    changes: Cell<u32>,
    volatile: Cell<u32>,
}

impl SurfaceRefresh {
    fn invalidate(&self) {
        self.hash.set(None);
        self.changes.set(0);
    }

    /// Hash only until the surface starts changing every frame. An upload
    /// without a hash invalidates the old comparison, including on the last
    /// volatile frame. A failed batch must invalidate every participating key.
    fn changed(&self, hash: impl FnOnce() -> u64) -> bool {
        if let Some(left) = self.volatile.get().checked_sub(1) {
            self.volatile.set(left);
            self.invalidate();
            return true;
        }
        let hash = hash();
        let changed = self.hash.replace(Some(hash)) != Some(hash);
        self.changes.set(if changed { self.changes.get() + 1 } else { 0 });
        if self.changes.get() == 4 {
            self.volatile.set(120);
            self.changes.set(0);
        }
        changed
    }
}

/// A hash of `bytes`, four lanes of multiply-rotate mixing, on four threads past 4 MB (a 15 MB screen in about a
/// millisecond). Only equality matters: a surface whose hash is unchanged is taken as unchanged.
fn bytes_hash(bytes: &[u8]) -> u64 {
    fn lanes(bytes: &[u8]) -> u64 {
        let mut h = [0x243F6A8885A308D3u64, 0x13198A2E03707344, 0xA4093822299F31D0, 0x082EFA98EC4E6C89];
        let mut words = bytes.chunks_exact(8);
        for (i, w) in (&mut words).enumerate() {
            let x = u64::from_le_bytes(w.try_into().unwrap());
            h[i & 3] = (h[i & 3] ^ x).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(29);
        }
        let tail = words.remainder().iter().fold(0u64, |a, &b| (a << 8) | b as u64);
        h.iter().fold(tail ^ bytes.len() as u64, |a, &v| (a ^ v).wrapping_mul(0xD6E8FEB86659FD93).rotate_left(31))
    }
    const THREADS: usize = 4;
    if bytes.len() < 4 << 20 {
        return lanes(bytes);
    }
    let part = (bytes.len() / THREADS) & !7;
    std::thread::scope(|s| {
        // The submitting thread hashes the tail while the other three run.
        let workers = std::array::from_fn::<_, { THREADS - 1 }, _>(|i| {
            s.spawn(move || lanes(&bytes[i * part..(i + 1) * part]))
        });
        let tail = lanes(&bytes[(THREADS - 1) * part..]);
        workers.into_iter().map(|h| h.join().unwrap()).chain([tail])
            .fold(0u64, |a, h| (a ^ h).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(23))
    })
}

/// A VRAM render target's surface: memfd (dev, inode, offset of the plane), bytes per row, width, height, pixel format.
type VramKey = (u64, u64, u64, u64, u64, u64, u32);

pub type Sink = Arc<dyn Fn(u32, u64, Vec<u8>) + Send + Sync>;

/// The guest's object ids are its own counters: one multiply spreads them for the maps looked up
/// at every command, without SipHash's cost (a guest that picks colliding ids slows only itself).
#[derive(Clone, Copy, Default)]
pub struct IdHash;

#[derive(Default)]
pub struct IdHasher(u64);

impl std::hash::BuildHasher for IdHash {
    type Hasher = IdHasher;
    fn build_hasher(&self) -> IdHasher {
        IdHasher(0)
    }
}

impl std::hash::Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

pub type IdMap<V> = HashMap<u64, V, IdHash>;
pub type IdSet = std::collections::HashSet<u64, IdHash>;

/// A command buffer as far as it is recorded.
struct Recording {
    q: CommandQueue,
    cb: CommandBuffer,
    /// the next command's number, of `count`
    next: u32,
    count: u32,
    /// the commands still to come that need all before them done
    flush_at: std::collections::HashSet<u32>,
    sum: crate::hang::Summary,
    /// a command of the first encoder that used a memoryless texture where Metal allows none: the command buffer runs,
    /// and ends with InvalidResource
    invalid_at: Option<u32>,
    npass: u32,
    dumps: Vec<(String, Buffer)>,
    /// the signals and waits of what `cb` has so far
    points: Vec<hold::Point>,
    t_recv: std::time::Instant,
    recv_mono: u64,
    prof_cpu0: u64,
}

pub struct State {
    device: Device,
    objs: IdMap<Obj>,
    /// A diagnostic knob leaves out the draws of the current encoder's pipeline (`render_skip`)
    skip_draws: Cell<bool>,
    /// The app set a nil pipeline (id 0) on this encoder and none since: its next draw or dispatch fails.
    no_pipeline: Cell<bool>,
    /// The occlusion queries of the pass being recorded (conn/visibility.rs)
    visibility: RefCell<visibility::Results>,
    /// x86Sim modern-raster: rasterization rate maps by id (`raster.rs`)
    rate_maps: HashMap<u64, std::sync::Arc<raster::RateMap>>,
    /// x86Sim Metal 4 sparse: heaps' pools, sparse textures' and buffers' mappings (conn/sparse.rs)
    sparse: sparse::Sparse,
    /// x86Sim modern-raster: amplification facts and per-view pipeline variants (`amplify.rs`)
    amp: amplify::Pipelines,
    mirrors: IdMap<Mirror>,
    /// The buffers the commands of the command buffer being committed looked up, and the buffers behind the
    /// textures they looked up: the mirrors copied to the GPU before it and back after it (`cb_commit`). The GPU
    /// reads and writes no other; copying every mirror at every commit was most of a phone's time on a device
    /// that imports nothing (Dozen).
    touched: RefCell<IdSet>,
    /// x86Sim: the host-written proxies (`Proxy::host_written`) the command buffer's commands read, checked for a
    /// change of their surface's bytes at its commit
    read_proxies: RefCell<IdSet>,
    /// A texture over a buffer (`tex_new_buf`, not a VRAM proxy) and its views: the buffer's id.
    over: IdMap<u64>,
    /// Each mirror's GPU address range (start -> (end, buffer id)): an address in a command's bytes (`setBytes`)
    /// counts as a reach of its mirror (`reach_in_bytes`).
    mirror_spans: std::collections::BTreeMap<u64, (u64, u64)>,
    /// The client reports what its command buffers reach without naming it (HELLO version >= 2: `C_TOUCH` for the
    /// buffers and textures of argument buffers and of `useHeap`'d heaps). Until it says so (an older metalhostd,
    /// or before HELLO) every mirror is copied around every command buffer, as before `touched` existed.
    reach_reported: bool,
    /// MTLVK_NO_IMPORT=1: no guest buffer is imported, every one is mirrored (what a device that imports nothing,
    /// Dozen, does; for tests of the mirror path on any GPU).
    pub no_import: bool,
    helper: CommandQueue,
    out: Sink,
    /// The client's waits for event values (conn/waits.rs).
    waits: waits::Waits,
    /// The committed command buffers that signal events or wait for them, and those put aside in the middle (conn/hold.rs).
    pub flow: hold::Flow,
    held: Vec<hold::Held>,
    pub log: bool,
    /// x86Sim: library bytes (by library id) and (library id, name) by function id, kept so that a refused
    /// render pipeline can be written to var/metal/failed/ and replayed with the metal2vulkan CLI.
    lib_bytes: HashMap<u64, Vec<u8>>,
    func_src: HashMap<u64, (u64, String)>,
    /// x86Sim: the ids of the libraries LIB_NEW made of type dynamic (`MTLLibraryTypeDynamic`), which install names find
    /// (`dynamic_libraries`).
    dylibs: BTreeSet<u64>,
    /// x86Sim: VRAM render targets (default; MTLVK_VRAM_TARGETS=0 turns them off). A render-target texture over an IOSurface's host pages
    /// is drawn through a device-local texture (`proxies`: texture id -> the host texture), and the texels its
    /// command buffer wrote are copied to the host pages once, at the end of that command buffer. Drawing straight
    /// into host pages makes every blended layer cross PCIe twice (8-12 ms of GPU time for a home-screen frame).
    /// Textures over the same surface pages (`buf_keys`: buffer -> memfd dev/inode/offset) share one VRAM texture;
    /// views of a proxied texture count as it (`proxy_views`).
    vram_targets: bool,
    proxies: IdMap<Proxy>,
    /// the set-1 index each texture object holds (given back at OBJ_DEL and when the connection ends)
    idx: IdMap<(IndexClass, u32)>,
    /// the shared state each sampler object holds (`SAMPLERS`; given back at OBJ_DEL and when the connection ends)
    sampler_keys: HashMap<u64, SamplerKey>,
    proxy_views: IdMap<u64>,
    shared_vram: HashMap<VramKey, (Texture, Rc<SurfaceRefresh>)>,
    /// x86Sim RAM 2: the `shared_vram` key of each proxied texture: the VRAM texture goes with the last proxy of its
    /// surface (it was kept for good: 8 full-screen surfaces, ~100 MB of VRAM, after Settings and Maps).
    proxy_keys: HashMap<u64, VramKey>,
    /// x86Sim: the surfaces drawn through a VRAM texture (a render-target proxy was made over them): a host-written
    /// proxy over one shares that texture, which holds what the GPU drew, so its bytes are not checked for a change
    drawn: std::collections::HashSet<VramKey>,
    /// x86Sim: the writes to surfaces with a sampled VRAM texture that may still be pending, in commit order
    copied: Vec<CopiedBack>,
    buf_keys: IdMap<(u64, u64, u64)>,
    written: RefCell<std::collections::BTreeSet<u64>>,
    stats_seen: u32,
    /// x86Sim RAM 2: what each buffer/texture id is and roughly how many bytes of its own memory it holds
    /// ([`Kind`]), for the `mtlvk stats:` line.
    kinds: IdMap<(Kind, u64)>,
    /// x86Sim (issue #37): this connection's number, and the function names of each pipeline state, for the
    /// watchdog's summary of a command buffer not complete in time (`crate::hang`).
    pub conn: usize,
    /// the client process (SO_PEERCRED: host pid and its program) and the command buffers it committed, for the
    /// SIGUSR1 stats: which process keeps the GPU busy
    pub peer: String,
    pub peer_pid: i32,
    commits: u64,
    /// Where `cb_commit` returns an error: the command that failed, by its number in the command buffer, and Metal's code
    /// (failed.rs). The command is the one it is at, except where earlier work failed (`icb_flush`).
    at_command: u32,
    failed_code: u32,
    /// ... and whether that is no refusal: a wait's own limit was over, or its app is gone.
    given_up: bool,
    pso_names: IdMap<String>,
    /// Each RPS_NEW pipeline's tessellation fields (conn/tess.rs).
    tess: HashMap<u64, tess::Tess>,
    /// x86Sim: visible function tables and linked states (conn/ftab.rs)
    ftab: ftab::Tables,
    /// indirect command buffers (conn/icb.rs)
    icbs: HashMap<u64, icb::Icb>,
    /// pipelines with a resource ID for GPU encoding (conn/icbgpu.rs): id -> (resource ID, pipeline object)
    icb_psos: HashMap<u64, (u64, Buffer)>,
    /// pipeline object address (the plain build: the pipeline's ID, its token) -> (render, pipeline id)
    icb_pso_va: HashMap<u64, (bool, u64)>,
    /// nanoseconds waited for the work before a GPU-encoded buffer's read-back since the last one (icbgpu.rs)
    icb_wait_ns: Cell<u64>,
    /// isim: MTLVK_PROF's figures for this connection (`crate::prof`)
    pub prof: Option<Box<crate::prof::Conn>>,
}

/// x86Sim RAM 2: where a buffer's or texture's bytes live.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// a buffer the runtime allocated (no fd): host-visible system memory
    BufOwn,
    /// a guest memfd imported without a copy (VK_EXT_external_memory_host): the guest's pages
    BufImported,
    /// a guest memfd the runtime mirrors in its own memory (import refused)
    BufMirror,
    /// a snapshot copy metalhostd syncs with BUF_WRITE/BUF_READ
    BufCopy,
    /// a texture with memory of its own, Private (VRAM)
    TexPrivate,
    /// a texture with memory of its own, host-visible
    TexShared,
    /// a texture over a buffer's bytes (an IOSurface plane): no memory of its own
    TexOverBuf,
    /// a texture view
    TexView,
    /// a VRAM proxy of an IOSurface render target
    TexProxy,
}

fn tex_bytes(d: &TextureDescriptor) -> u64 {
    let base = d.width as u64 * d.height as u64 * d.depth as u64 * d.array_length as u64 * d.sample_count as u64 * 4;
    if d.mipmap_level_count > 1 {
        base * 4 / 3
    } else {
        base
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.waits.end();
        self.abandon_all();
        self.objs.clear();
        for (_, (class, i)) in self.idx.drain() {
            release_index(class, i);
        }
        for (_, key) in self.sampler_keys.drain() {
            give_sampler(&key);
        }
    }
}

/// x86Sim Speed 7: SIGUSR1 bumps this; each connection prints its object counts on its next request.
pub static STATS_REQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

impl State {
    fn print_stats(&self) {
        let mut n = [0usize; 10];
        let mut buf_bytes = 0u64;
        for o in self.objs.values() {
            let k = match o {
                Obj::Accel(a) => {
                    buf_bytes += a.size();
                    0
                }
                Obj::Buf(b) => {
                    buf_bytes += b.length();
                    0
                }
                Obj::Tex(_) => 1,
                Obj::Queue(_) => 2,
                Obj::Event(_) => 3,
                Obj::Lib(_) => 4,
                Obj::Func(_) => 5,
                Obj::Pso(_) | Obj::PsoFailed => 6,
                Obj::Sampler(_) => 7,
                Obj::Rps(_) | Obj::RpsFailed | Obj::MeshRps(_) => 8,
                Obj::Dss(_) => 9,
            };
            n[k] += 1;
        }
        let lib: usize = self.lib_bytes.values().map(|v| v.len()).sum();
        let mirror: usize = self.mirrors.values().map(|m| m.len).sum();
        let mut by: std::collections::BTreeMap<String, (u64, u64)> = Default::default();
        for (k, b) in self.kinds.values() {
            let e = by.entry(format!("{k:?}")).or_default();
            e.0 += 1;
            e.1 += b;
        }
        let shared_vram: u64 = self.shared_vram.values().map(|(t, _)| t.descriptor().width as u64 * t.descriptor().height as u64 * 4).sum();
        let kinds: Vec<String> = by.iter().map(|(k, (n, b))| format!("{k} {n}/{}MB", b >> 20)).collect();
        eprintln!("mtlvk stats: kinds [{}] shared_vram {} MB", kinds.join(", "), shared_vram >> 20);
        eprintln!(
            "mtlvk stats: buf {} ({} MB) tex {} queue {} event {} lib {} func {} pso {} sampler {} rps {} dss {} | lib_bytes {} ({} MB) func_src {} mirrors {} ({} MB) proxies {} shared_vram {} event waits {}",
            n[0],
            buf_bytes >> 20,
            n[1],
            n[2],
            n[3],
            n[4],
            n[5],
            n[6],
            n[7],
            n[8],
            n[9],
            self.lib_bytes.len(),
            lib >> 20,
            self.func_src.len(),
            self.mirrors.len(),
            mirror >> 20,
            self.proxies.len(),
            self.shared_vram.len(),
            self.waits.len()
        );
        // the runtime's cumulative counts (pipelines made and the waits for them, translations, GPU time, ...): two
        // dumps' difference is what happened between them (SIGUSR1 before and after a lag)
        eprintln!("mtlvk stats: conn{} {}: {} command buffers committed", self.conn, self.peer, self.commits);
        eprintln!("mtlvk metrics: {:?}", self.device.counters().metrics());
    }
}

/// The host's page: 4 KiB on x86_64, 16 KiB on Apple-silicon Linux (Asahi), where mmap only takes offsets that are a
/// multiple of 16 KiB.
fn page() -> u64 {
    static P: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    // SAFETY: sysconf has no preconditions.
    *P.get_or_init(|| match unsafe { libc::sysconf(libc::_SC_PAGESIZE) } {
        p if p > 0 => p as u64,
        _ => 4096,
    })
}

/// The alignment an address import (VK_EXT_external_memory_host) needs: the device's minImportedHostPointerAlignment
/// (the page on NVIDIA and RADV, 16 KiB on Honeykrisp), never less than the page. Without the extension it is the
/// page. Each mtlvk drives one GPU, so the first device's value holds for the whole process.
fn import_align(device: &Device) -> u64 {
    static A: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *A.get_or_init(|| {
        let h = device.raw();
        // SAFETY: read-only queries on the device's own physical device.
        let exts = unsafe { h.instance.enumerate_device_extension_properties(h.physical_device) }.unwrap_or_default();
        let has = exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == c"VK_EXT_external_memory_host"));
        let mut align = 0;
        if has {
            let mut host = ash::vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            {
                let mut props = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut host);
                // SAFETY: as above; the extension is there, so its structure is defined.
                unsafe { h.instance.get_physical_device_properties2(h.physical_device, &mut props) };
            }
            align = host.min_imported_host_pointer_alignment;
        }
        align.max(page()).next_power_of_two()
    })
}
static DUMPED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// x86Sim: smallest render target (in pixels) drawn in VRAM (MTLVK_VRAM_MIN_PIXELS, default 1,000,000: the screen
/// and the compositor's full-size passes). Smaller surfaces stay in their host pages: iconservicesagent's icons
/// (CPU-written surfaces it later draws into) came out gray when proxied, as the proxy missed the CPU's writes.
static VRAM_MIN_PIXELS: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| std::env::var("MTLVK_VRAM_MIN_PIXELS").ok().and_then(|v| v.parse().ok()).unwrap_or(1_000_000));

/// x86Sim: MTLVK_MIRROR_ALL=1: every mirror is copied to the GPU before each command buffer and back after it, not
/// only those it reaches (the behaviour before `touched`; for an app that reaches buffers in ways mtlvk cannot see).
static MIRROR_ALL: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("MTLVK_MIRROR_ALL").is_ok_and(|v| v != "0"));

/// x86Sim: MTLVK_MIRROR_CHANGED=0: a mirror is copied back to its host pages whole after a command buffer, not only
/// the chunks the GPU changed (`Mirror::to_host`).
static MIRROR_CHANGED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("MTLVK_MIRROR_CHANGED").map(|v| v != "0").unwrap_or(true));

/// x86Sim: MTLVK_TIMING=1: per command buffer, the time to encode it (CB_COMMIT received -> committed), from commit
/// to the completed handler, and the GPU's own time; a summary (avg/p50/p95/max in ms) every 300 command buffers.
static TIMING: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("MTLVK_TIMING").is_some());
/// MTLVK_TIMING=2: a line per command buffer too, its stages on the GPU's clock (CLOCK_MONOTONIC, as the runtime's
/// GPU timestamps): encode, commit to GPU start, GPU run, GPU end to its completed handler, and its mirror copies;
/// first the stages' CLOCK_MONOTONIC ns (`at <received> <committed> <GPU start> <GPU end> <completed handler>`), to
/// line up with other processes' clocks (an input's injection, simfb's publish).
static TIMING_CB: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("MTLVK_TIMING").is_ok_and(|v| v == "2"));
fn mono_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a plain clock read into our own timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}
static TIMES: Mutex<Vec<(f64, f64, f64)>> = Mutex::new(Vec::new());
fn timing_add(enc: f64, done: f64, gpu: f64) {
    let mut t = TIMES.lock().unwrap();
    t.push((enc, done, gpu));
    if t.len() < 300 {
        return;
    }
    let col = |f: &dyn Fn(&(f64, f64, f64)) -> f64| {
        let mut v: Vec<f64> = t.iter().map(f).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let avg = v.iter().sum::<f64>() / v.len() as f64;
        format!("avg {:.2} p50 {:.2} p95 {:.2} max {:.2}", avg, v[v.len() / 2], v[v.len() * 95 / 100], v[v.len() - 1])
    };
    eprintln!("mtlvk timing ({} cbs, ms): encode {} | commit->done {} | gpu {}", t.len(), col(&|x| x.0), col(&|x| x.1), col(&|x| x.2));
    t.clear();
}

/// With MTLVK_TIMING: per command buffer, the mirrors copied to the GPU before it and back after it, in MB and ms;
/// a summary every 300 command buffers.
static MIRROR_TIMES: Mutex<Vec<(f64, f64, f64, f64)>> = Mutex::new(Vec::new());
fn mirror_timing_add(up_mb: f64, up_ms: f64, down_mb: f64, down_ms: f64) {
    let mut t = MIRROR_TIMES.lock().unwrap();
    t.push((up_mb, up_ms, down_mb, down_ms));
    if t.len() < 300 {
        return;
    }
    let col = |f: &dyn Fn(&(f64, f64, f64, f64)) -> f64| {
        let mut v: Vec<f64> = t.iter().map(f).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        format!("avg {:.2} p50 {:.2} max {:.2}", v.iter().sum::<f64>() / v.len() as f64, v[v.len() / 2], v[v.len() - 1])
    };
    eprintln!(
        "mtlvk mirrors ({} cbs): up MB {} | up ms {} | down MB {} | down ms {}",
        t.len(),
        col(&|x| x.0),
        col(&|x| x.1),
        col(&|x| x.2),
        col(&|x| x.3)
    );
    t.clear();
}

impl State {
    pub fn new(device: Device, out: Sink) -> Res<State> {
        let helper = device.new_command_queue(64).map_err(err("helper queue"))?;
        let vram_targets = std::env::var("MTLVK_VRAM_TARGETS").map(|v| v != "0").unwrap_or(true);
        if vram_targets {
            eprintln!("mtlvk: render targets over IOSurfaces are drawn in VRAM (MTLVK_VRAM_TARGETS)");
        }
        Ok(State {
            device,
            objs: IdMap::default(),
            skip_draws: Cell::new(false),
            no_pipeline: Cell::new(false),
            visibility: RefCell::default(),
            rate_maps: HashMap::new(),
            sparse: sparse::Sparse::default(),
            amp: Default::default(),
            mirrors: IdMap::default(),
            touched: Default::default(),
            read_proxies: Default::default(),
            over: IdMap::default(),
            mirror_spans: Default::default(),
            reach_reported: false,
            no_import: std::env::var("MTLVK_NO_IMPORT").is_ok_and(|v| v != "0"),
            helper,
            out,
            waits: Default::default(),
            flow: Default::default(),
            held: Vec::new(),
            log: std::env::var_os("MTLVK_LOG").is_some(),
            lib_bytes: HashMap::new(),
            func_src: HashMap::new(),
            dylibs: BTreeSet::new(),
            vram_targets,
            proxies: IdMap::default(),
            idx: IdMap::default(),
            sampler_keys: HashMap::new(),
            proxy_views: IdMap::default(),
            shared_vram: HashMap::new(),
            proxy_keys: HashMap::new(),
            drawn: Default::default(),
            copied: Vec::new(),
            buf_keys: IdMap::default(),
            written: Default::default(),
            stats_seen: 0,
            kinds: IdMap::default(),
            conn: 0,
            peer: String::new(),
            peer_pid: 0,
            commits: 0,
            at_command: failed::NO_COMMAND,
            failed_code: failed::INTERNAL,
            given_up: false,
            pso_names: IdMap::default(),
            tess: HashMap::new(),
            ftab: Default::default(),
            icbs: HashMap::new(),
            icb_psos: HashMap::new(),
            icb_pso_va: HashMap::new(),
            icb_wait_ns: Cell::new(0),
            prof: crate::prof::ON.then(Default::default),
        })
    }

    /// x86Sim: note that a command writes texture `id` (a proxied one is copied back at the end of the command
    /// buffer).
    fn mark(&self, id: u64) {
        let id = *self.proxy_views.get(&id).unwrap_or(&id);
        if self.proxies.contains_key(&id) {
            self.written.borrow_mut().insert(id);
        }
    }

    fn buf(&self, id: u64) -> Res<&Buffer> {
        match self.objs.get(&id) {
            Some(Obj::Buf(b)) => {
                self.touched.borrow_mut().insert(id);
                Ok(b)
            }
            _ => Err(format!("no buffer {id:#x}")),
        }
    }
    fn tex(&self, id: u64) -> Res<&Texture> {
        match self.objs.get(&id) {
            Some(Obj::Tex(t)) => {
                if let Some(&buf) = self.over.get(&id) {
                    self.touched.borrow_mut().insert(buf);
                }
                let root = *self.proxy_views.get(&id).unwrap_or(&id);
                if self.proxies.get(&root).is_some_and(|p| p.host_written) {
                    self.read_proxies.borrow_mut().insert(root);
                }
                Ok(t)
            }
            _ => Err(format!("no texture {id:#x}")),
        }
    }
    /// `C_TOUCH`: a buffer or texture the command buffer's shaders may reach without a command naming it (through
    /// an argument buffer or a heap): looked up as a command naming it would (`buf` / `tex`: its mirror, a texture's
    /// buffer). A VRAM render target a shader can write (ShaderWrite usage) counts as written: it is copied back to
    /// its surface. An id already deleted is no error (the argument buffer may still hold a released resource's
    /// address).
    fn touch(&self, id: u64) {
        match self.objs.get(&id) {
            Some(Obj::Buf(_)) => {
                let _ = self.buf(id);
            }
            Some(Obj::Tex(t)) => {
                if t.descriptor().usage.contains(TextureUsage::SHADER_WRITE) {
                    self.mark(id);
                }
                let _ = self.tex(id);
            }
            _ => {}
        }
    }
    /// A command's bytes (`setBytes`) that hold a mirror's GPU address: the shader can reach that buffer through
    /// it. Metal wants such a buffer declared (`useResource:`, which marks it already); this also covers an app
    /// that leaves it out. Every 8-byte-aligned word is looked up (a handful per call, nothing without mirrors).
    fn reach_in_bytes(&self, bytes: &[u8]) {
        if self.mirror_spans.is_empty() || !self.reach_reported {
            return;
        }
        for w in bytes.chunks_exact(8) {
            let a = u64::from_le_bytes(w.try_into().unwrap());
            if a == 0 {
                continue;
            }
            if let Some((_, &(end, id))) = self.mirror_spans.range(..=a).next_back() {
                if a < end {
                    self.touched.borrow_mut().insert(id);
                }
            }
        }
    }
    /// Whether every mirror is copied around each command buffer: an older client that does not report what is
    /// reached without being named, or MTLVK_MIRROR_ALL=1.
    fn mirror_all(&self) -> bool {
        *MIRROR_ALL || !self.reach_reported
    }
    fn lib(&self, id: u64) -> Res<&Library> {
        match self.objs.get(&id) {
            Some(Obj::Lib(l)) => Ok(l),
            _ => Err(format!("no library {id:#x}")),
        }
    }
    fn func(&self, id: u64) -> Res<&FunctionDescriptor> {
        match self.objs.get(&id) {
            Some(Obj::Func(f)) => Ok(f),
            _ => Err(format!("no function {id:#x}")),
        }
    }
    fn pso(&self, id: u64) -> Res<&ComputePipelineState> {
        match self.objs.get(&id) {
            Some(Obj::Pso(p)) => Ok(p),
            _ => Err(format!("no compute pipeline state {id:#x}")),
        }
    }
    fn sampler(&self, id: u64) -> Res<&SamplerState> {
        match self.objs.get(&id) {
            Some(Obj::Sampler(p)) => Ok(p),
            _ => Err(format!("no sampler {id:#x}")),
        }
    }
    fn rps(&self, id: u64) -> Res<&RenderPipelineState> {
        match self.objs.get(&id) {
            Some(Obj::Rps(p)) => Ok(p),
            _ => Err(format!("no render pipeline state {id:#x}")),
        }
    }
    fn dss(&self, id: u64) -> Res<&DepthStencilState> {
        match self.objs.get(&id) {
            Some(Obj::Dss(p)) => Ok(p),
            _ => Err(format!("no depth-stencil state {id:#x}")),
        }
    }
    fn event(&self, id: u64) -> Res<&SharedEvent> {
        match self.objs.get(&id) {
            Some(Obj::Event(e)) => Ok(e),
            _ => Err(format!("no event {id:#x}")),
        }
    }

    /// Handles one request. Returns the reply payload for requests that have one. `fd` (the SCM_RIGHTS fd that
    /// came with the message) is closed when the request is done with it.
    pub fn handle(&mut self, op: u32, p: &[u8], fd: Option<OwnedFd>) -> Option<Vec<u8>> {
        let stats_req = STATS_REQ.load(std::sync::atomic::Ordering::Relaxed);
        if stats_req != self.stats_seen {
            self.stats_seen = stats_req;
            self.print_stats();
        }
        crate::startup::op(op);
        let mut r = Rd::new(p);
        let mut w = Wr::default();
        match op {
            HELLO => {
                // x86Sim: the client's version (2: it reports what its command buffers reach without naming it,
                // C_TOUCH); the reply ends with what this mtlvk takes (FEATURE_*), which an older client ignores
                let version = r.u32();
                self.reach_reported = version >= 2;
                if self.log {
                    eprintln!("mtlvk: client version {version}: {}", if self.reach_reported { "copies only the mirrors a command buffer reaches" } else { "copies every mirror around each command buffer" });
                }
                let (dev_name, registry) = device_identity(&self.device);
                let name = format!("{dev_name} (Vulkan, x86Sim)");
                w.u64(registry).u64(crate::limits::working_set(&self.device, self.peer_pid));
                w.u64(crate::limits::buffer_length(&self.device));
                w.u32(self.device.has_unified_memory() as u32).u32(name.len() as u32).bytes(name.as_bytes());
                w.u32(
                    FEATURE_TOUCH
                        | FEATURE_ICB
                        | FEATURE_FMT_HOLDS
                        | FEATURE_EVENT_WAIT
                        | FEATURE_RE_BARRIER
                        | FEATURE_TIMESTAMPS
                        | FEATURE_QUEUE_BARRIER
                        | FEATURE_LINK_REACH
                        | FEATURE_VISIBILITY
                        | FEATURE_QUEUE_ABANDON
                        | if rt::accel_refusal(&self.device).is_none() { FEATURE_AS } else { 0 }
                        | if cfg!(feature = "native-agx") { FEATURE_NATIVE_AGX } else { 0 }
                        | if sparse::offered(self.device.sparse_support()) { FEATURE_SPARSE } else { 0 },
                );
                w.u32(hello_profile(cfg!(feature = "native-agx"), gpu_feature_profile(&dev_name)));
                w.u32(crate::offers::word(&self.device));
                Some(w.0)
            }
            AS_SIZES | AS_NEW | AS_RESOURCE_ID => Some(self.accel_request(op, &mut r)),
            IFT_NEW | IFT_SET | IFT_SET_BUFFER => Some(self.ift_request(op, &mut r)),
            SPARSE_POOL_NEW | SPARSE_TEX_NEW | SPARSE_BUF_NEW | SPARSE_POOL_USED => Some(self.sparse_request(op, &mut r)),
            BUF_NEW => {
                let (id, length, options, off, has_fd, shared) = (r.u64(), r.u64(), r.u64(), r.u64(), r.u32(), r.u32());
                let (status, copied) = match self.buf_new(id, length, options, off, if has_fd != 0 { fd } else { None }, shared != 0) {
                    Ok(c) => (0, c as u32),
                    Err(e) => {
                        if !crate::hang::is_lost() { eprintln!("mtlvk: BUF_NEW {id:#x} len {length}: {e}"); }
                        (-1, 0)
                    }
                };
                let gpu = self.buf(id).map(|b| b.gpu_address()).unwrap_or(0);
                w.i32(status).u32(copied).u64(gpu);
                Some(w.0)
            }
            OBJ_DEL => {
                let id = r.u64();
                if let Some(Obj::Event(_)) = self.objs.remove(&id) {
                    self.waits.event_gone(&self.out, id);
                }
                self.rate_maps.remove(&id);
                self.sparse_forget(id);
                self.amp.remove(id);
                self.ftab.remove(id);
                self.icbs.remove(&id);
                self.tess.remove(&id);
                self.icb_forget(id);
                if let Some(m) = self.mirrors.remove(&id) {
                    self.mirror_spans.remove(&m.buffer.gpu_address());
                }
                self.proxies.remove(&id);
                self.over.remove(&id);
                self.proxy_views.remove(&id);
                self.buf_keys.remove(&id);
                // x86Sim Speed 7: these were never dropped (a released library kept its bytes for good)
                self.lib_bytes.remove(&id);
                self.func_src.remove(&id);
                self.dylibs.remove(&id);
                self.kinds.remove(&id);
                let mut held = self.idx.remove(&id);
                if let Some(k) = self.proxy_keys.remove(&id) {
                    match self.proxy_keys.iter().find(|(_, o)| **o == k).map(|(o, _)| *o) {
                        // the shared VRAM texture lives on in another proxy: its index goes with it
                        Some(other) => {
                            if let Some(h) = held.take() {
                                self.hold_index(other, h.0, Some(h.1));
                            }
                        }
                        None => {
                            self.shared_vram.remove(&k);
                            self.drawn.remove(&k);
                        }
                    }
                }
                if let Some((class, i)) = held {
                    release_index(class, i);
                }
                if let Some(key) = self.sampler_keys.remove(&id) {
                    give_sampler(&key);
                }
                None
            }
            TEX_NEW => {
                let id = r.u64();
                let (status, rid) = match self.tex_new(id, &mut r) {
                    Ok(rid) => (0, rid),
                    Err(e) => {
                        if !crate::hang::is_lost() { eprintln!("mtlvk: TEX_NEW {id:#x}: {e}"); }
                        (-1, 0)
                    }
                };
                w.i32(status).u32(0).u64(rid);
                Some(w.0)
            }
            FMT_HOLDS => {
                // The plan TEX_NEW's make takes, with nothing made: whether the texture would hold its pixel format in
                // that format's own Vulkan format. A descriptor that does not decode, or a lost device, answers 0.
                let desc = Self::texdesc(&mut r);
                let holds = !crate::hang::is_lost() && desc.as_ref().is_ok_and(|d| self.device.holds_texture_directly(d));
                if self.log {
                    match &desc {
                        Ok(d) => eprintln!("mtlvk: FMT_HOLDS {:?} {:?} usage {:?}: {}", d.texture_type, d.pixel_format, d.usage, holds as u32),
                        Err(e) => eprintln!("mtlvk: FMT_HOLDS: {e}: 0"),
                    }
                }
                w.u32(holds as u32);
                Some(w.0)
            }
            TEX_REPLACE => {
                if let Err(e) = self.tex_replace(&mut r) {
                        if !crate::hang::is_lost() { eprintln!("mtlvk: TEX_REPLACE: {e}"); }
                }
                None
            }
            TEX_GETBYTES => {
                match self.tex_getbytes(&mut r) {
                    Ok(data) => {
                        w.i32(0).u32(0).u64(data.len() as u64).bytes(&data);
                    }
                    Err(e) => {
                        eprintln!("mtlvk: TEX_GETBYTES: {e}");
                        w.i32(-1).u32(0).u64(0);
                    }
                }
                Some(w.0)
            }
            QUEUE_NEW => {
                let id = r.u64();
                // The maximum of command buffers not done is the app's own: Metal has the app's thread wait for a place.
                // A second one here, where every app of a phone is served in turn, would hold up all of them: a command
                // buffer more than it, behind one that waits for an event, and the event's signal is never read.
                match self.device.new_command_queue(u32::MAX) {
                    Ok(q) => {
                        self.objs.insert(id, Obj::Queue(q));
                    }
                    Err(e) => eprintln!("mtlvk: QUEUE_NEW: {e}"),
                }
                None
            }
            QUEUE_ABANDON => {
                // each ends as every command buffer does, with its completed handler and so its EV_CB_DONE
                let id = r.u64();
                self.drop_held(id);
                if let Some(Obj::Queue(q)) = self.objs.get(&id) {
                    q.abandon();
                }
                None
            }
            CB_COMMIT => {
                self.commits += 1;
                let (queue, cb) = (r.u64(), r.u64());
                self.commit(queue, cb, r.rest());
                None
            }
            EVENT_NEW => {
                let id = r.u64();
                match self.device.new_shared_event() {
                    Ok(e) => {
                        self.objs.insert(id, Obj::Event(e));
                    }
                    Err(e) => eprintln!("mtlvk: EVENT_NEW: {e}"),
                }
                None
            }
            EVENT_SET => {
                let (id, v) = (r.u64(), r.u64());
                match self.event(id) {
                    Ok(e) => e.set_signaled_value(v),
                    Err(e) => eprintln!("mtlvk: EVENT_SET: {e}"),
                }
                None
            }
            EVENT_GET => {
                let id = r.u64();
                w.u64(self.event(id).map(|e| e.signaled_value()).unwrap_or(0));
                Some(w.0)
            }
            EVENT_WAIT => {
                let (wait, id, value) = (r.u64(), r.u64(), r.u64());
                self.waits.begin(&self.out, wait, id, self.event(id).ok(), value);
                None
            }
            EVENT_WAIT_CANCEL => {
                self.waits.cancel(r.u64());
                None
            }
            BUF_WRITE => {
                let (id, off, len) = (r.u64(), r.u64(), r.u64());
                let data = r.rest();
                if let Ok(b) = self.buf(id) {
                    if let (Some(c), true) = (b.contents(), off < b.length()) {
                        let n = (len as usize).min(data.len()).min((b.length() - off) as usize);
                        // SAFETY: n bytes inside the buffer's contents.
                        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), c.as_ptr().add(off as usize), n) };
                    }
                }
                None
            }
            BUF_READ => {
                let (id, off, len) = (r.u64(), r.u64(), r.u64());
                match self.buf(id).ok().and_then(|b| b.contents().map(|c| (c, b.length()))) {
                    Some((c, blen)) if off.checked_add(len).is_some_and(|end| end <= blen) => {
                        w.i32(0).u32(0);
                        // SAFETY: inside the buffer.
                        w.bytes(unsafe { std::slice::from_raw_parts(c.as_ptr().add(off as usize), len as usize) });
                    }
                    _ => {
                        w.i32(-1).u32(0);
                    }
                }
                Some(w.0)
            }
            SYNC => Some(Vec::new()),
            LIB_NEW => {
                let (id, len) = (r.u64(), r.u64());
                let data = r.bytes(len as usize);
                match Library::parse(data) {
                    Ok(l) => {
                        // Metal's functionNames omits a Core Image library's extern functions
                        let funcs: Vec<(u32, String)> = l.functions().filter(|f| !matches!(f.stage, FunctionStage::Extern)).map(|f| (function_type(f.stage), f.name.to_string())).collect();
                        let names: Vec<&str> = funcs.iter().map(|f| f.1.as_str()).collect();
                        w.i32(0).u32(funcs.len() as u32);
                        for (ty, n) in &funcs {
                            w.u32(*ty).text(n);
                        }
                        if self.log {
                            eprintln!("mtlvk: library {id:#x}: {len} bytes, functions {names:?}");
                        }
                        // an install name finds it (dynamic_libraries)
                        if l.library_type() == LibraryType::Dynamic {
                            self.dylibs.insert(id);
                        } else {
                            self.dylibs.remove(&id);
                        }
                        self.objs.insert(id, Obj::Lib(l));
                        self.lib_bytes.insert(id, data.to_vec());
                        // The live compiler may know pipelines that use this library: it compiles them now, before
                        // the app asks (the replies are the same bytes; RPS_NEW and CPS_NEW find them cached).
                        #[cfg(feature = "native-agx")]
                        metal2vulkan_runtime::agx_prefetch(data);
                        // Its kernels whose requests are known already start compiling here (CPS_NEW joins them).
                        #[cfg(feature = "native-agx")]
                        self.compile_kernels_ahead(id);
                    }
                    Err(e) => {
                        eprintln!("mtlvk: LIB_NEW {id:#x} ({len} bytes): {e}");
                        w.i32(-1).u32(0).text(&e.to_string());
                    }
                }
                Some(w.0)
            }
            FUNC_NEW => {
                let id = r.u64();
                match self.func_new(id, &mut r) {
                    Ok(ty) => {
                        w.i32(0).u32(ty);
                    }
                    Err(e) => {
                        eprintln!("mtlvk: FUNC_NEW {id:#x}: {e}");
                        w.i32(-1).u32(0).text(&e);
                    }
                }
                Some(w.0)
            }
            CPS_NEW => {
                let (id, f, max_total, multiple) = (r.u64(), r.u64(), r.u32(), r.u32());
                // x86Sim: an optional stage input descriptor follows (older metalhostd sends none)
                let stage_input = if r.at < r.b.len() { stage_input_desc(&mut r) } else { Ok(None) };
                match stage_input.and_then(|si| self.cps_new(id, f, max_total, multiple != 0, si)) {
                    Ok((tew, max, stat)) => {
                        w.i32(0).u32(tew).u32(max).u32(stat);
                    }
                    Err(e) => {
                        // Its compile runs on: the serve loop answers once the compiler is done.
                        if compile_runs_on() {
                            return None;
                        }
                        // As Metal does: this pipeline is nil with an NSError for the app, never a state that skips
                        // the app's dispatches, and the process lives on. The kit's checks count these lines.
                        let name = self.pso_names.get(&id).map_or("?", String::as_str);
                        eprintln!("mtlvk: {}CPS_NEW {id:#x} {name} failed: {e}", refusal());
                        self.objs.insert(id, Obj::PsoFailed);
                        w.i32(-1).u32(0).u32(0).u32(0).text(&refused_text(&e));
                    }
                }
                Some(w.0)
            }
            SAMPLER_NEW => {
                let id = r.u64();
                match self.sampler_new(id, &mut r) {
                    Ok(rid) => {
                        w.i32(0).u32(0).u64(rid);
                    }
                    Err(e) => {
                        eprintln!("{} mtlvk: conn{}: SAMPLER_NEW {id:#x}: {e}", log_time(), self.conn);
                        w.i32(-1).u32(0).u64(0).text(&e);
                    }
                }
                Some(w.0)
            }
            TILE_RPS_NEW => {
                // An older client sends no body: no id or function names to name it by (conn/tile.rs).
                if r.b.is_empty() {
                    let why = if cfg!(feature = "native-agx") { tile::TILE_BODYLESS_ERROR } else { tile::TILE_PIPELINE_ERROR };
                    if cfg!(feature = "native-agx") {
                        eprintln!("mtlvk: NATIVE REFUSAL: native AGX required, TILE_RPS_NEW (a tile pipeline) refused: {why}");
                    } else {
                        eprintln!("mtlvk: TILE_RPS_NEW refused: {why}");
                    }
                    w.i32(-1).u32(0).text(why);
                    return Some(w.0);
                }
                let id = r.u64();
                match self.tile_rps_new(id, &mut r) {
                    Ok((size, align)) => {
                        w.i32(0).u32(0).u32(size).u32(align);
                    }
                    Err(e) => {
                        // Its compile runs on: the serve loop answers once the compiler is done.
                        if compile_runs_on() {
                            return None;
                        }
                        let name = self.pso_names.get(&id).map_or("?", String::as_str);
                        if cfg!(feature = "native-agx") {
                            eprintln!("mtlvk: NATIVE REFUSAL: native AGX required, TILE_RPS_NEW {id:#x} {name} failed: {e}");
                            w.i32(-1).u32(0).text(&format!("native AGX: {e}"));
                        } else {
                            eprintln!("mtlvk: TILE_RPS_NEW {id:#x} {name} refused: {e}");
                            w.i32(-1).u32(0).text(&e);
                        }
                        self.objs.insert(id, Obj::RpsFailed);
                    }
                }
                Some(w.0)
            }
            raster::RRM_NEW => Some(self.rrm_new(&mut r)),
            timestamp::TS_INFO => Some(self.ts_info()),
            RPS_NEW => {
                let id = r.u64();
                let made = self.rps_new(id, &mut r);
                // Its compile runs on: the serve loop answers once the compiler is done.
                if made.is_err() && compile_runs_on() {
                    return None;
                }
                // x86Sim: its fragment linked functions (conn/ftab.rs) are spent
                self.ftab.fragment_answered(id);
                match made {
                    Ok(()) => {
                        w.i32(0).u32(0);
                    }
                    Err(e) => {
                        // Nil with an NSError, as a compute pipeline above.
                        let name = self.pso_names.get(&id).map_or("?", String::as_str);
                        eprintln!("mtlvk: {}RPS_NEW {id:#x} {name} failed: {e}", refusal());
                        self.objs.insert(id, Obj::RpsFailed);
                        w.i32(-1).u32(0).text(&refused_text(&e));
                    }
                }
                Some(w.0)
            }
            MESH_RPS_NEW => {
                let id = r.u64();
                let made = self.mesh_rps_new(id, &mut r);
                // Its compile runs on: the serve loop answers once the compiler is done.
                if made.is_err() && compile_runs_on() {
                    return None;
                }
                match made {
                    Ok(()) => {
                        w.i32(0).u32(0);
                    }
                    Err(e) => {
                        // As Metal does: this pipeline is nil with an NSError for the app, and the process lives on.
                        let name = self.pso_names.get(&id).map_or("?", String::as_str);
                        eprintln!("mtlvk: {}MESH_RPS_NEW {id:#x} {name} failed: {e}", refusal());
                        self.objs.insert(id, Obj::RpsFailed);
                        w.i32(-1).u32(0).text(&refused_text(&e));
                    }
                }
                Some(w.0)
            }
            DSS_NEW => {
                let id = r.u64();
                match self.dss_new(id, &mut r) {
                    Ok(()) => {
                        w.i32(0).u32(0);
                    }
                    Err(e) => {
                        eprintln!("mtlvk: DSS_NEW {id:#x}: {e}");
                        w.i32(-1).u32(0);
                    }
                }
                Some(w.0)
            }
            TEX_NEW_BUF => {
                let (id, buf) = (r.u64(), r.u64());
                let (status, rid) = match self.tex_new_buf(id, buf, &mut r) {
                    Ok(rid) => (0, rid),
                    Err(e) => {
                        if !crate::hang::is_lost() { eprintln!("mtlvk: TEX_NEW_BUF {id:#x}: {e}"); }
                        (-1, 0)
                    }
                };
                w.i32(status).u32(0).u64(rid);
                Some(w.0)
            }
            TEX_VIEW => {
                let (id, parent) = (r.u64(), r.u64());
                let (status, rid) = match self.tex_view(id, parent, &mut r) {
                    Ok(rid) => (0, rid),
                    Err(e) => {
                        if !crate::hang::is_lost() { eprintln!("mtlvk: TEX_VIEW {id:#x} of {parent:#x}: {e}"); }
                        (-1, 0)
                    }
                };
                w.i32(status).u32(0).u64(rid);
                Some(w.0)
            }
            CPS_NEW_LINKED | VFT_NEW | VFT_SET | RPS_LINKED | VFT_NEW_RENDER | RPS_LINK | LINK_REACH => Some(self.ftab_request(op, &mut r)),
            CPS_LINK => self.cps_link(&mut r),
            // indirect command buffers (conn/icb.rs)
            ICB_NEW => {
                let id = r.u64();
                match self.icb_new(id, &mut r) {
                    Ok(rid) => {
                        w.i32(0).u32(0).u64(rid);
                    }
                    Err(e) => {
                        eprintln!("mtlvk: {}ICB_NEW {id:#x}: {e}", refusal());
                        w.i32(-1).u32(0).u64(0).text(&e);
                    }
                }
                Some(w.0)
            }
            ICB_GPU | PSO_RID => {
                let res = if op == ICB_GPU { self.icb_gpu(&mut r) } else { self.pso_rid(&mut r) };
                match res {
                    Ok(rid) => {
                        w.i32(0).u32(0).u64(rid);
                    }
                    Err(e) => {
                        eprintln!("mtlvk: {}: {e}", if op == ICB_GPU { "ICB_GPU" } else { "PSO_RID" });
                        w.i32(-1).u32(0).u64(0).text(&e);
                    }
                }
                Some(w.0)
            }
            ICB_ENCODE | ICB_RESET => {
                let r = if op == ICB_ENCODE { self.icb_encode(&mut r) } else { self.icb_reset(&mut r) };
                if let Err(e) = r {
                    // no reply: the buffer's executions fail (icb.rs marks what it can on the command itself)
                    eprintln!("mtlvk: {}: {e}", if op == ICB_ENCODE { "ICB_ENCODE" } else { "ICB_RESET" });
                }
                None
            }
            _ => {
                eprintln!("mtlvk: unknown op {op}");
                None
            }
        }
    }

    /// Returns whether the buffer is a copy (metalhostd must BUF_WRITE/BUF_READ it).
    fn buf_new(&mut self, id: u64, length: u64, options: u64, off: u64, fd: Option<OwnedFd>, shared: bool) -> Res<bool> {
        if crate::hang::is_lost() { return Err("device lost".into()); }
        crate::limits::within(length, crate::limits::buffer_length(&self.device))?;
        // Pages from metalhostd are host memory whatever storage mode the app asked for (Private buffers too, for
        // now): every buffer is Shared.
        let _ = options;
        let Some(fd) = fd else {
            let b = own_buffer(&self.device, length)?;
            self.objs.insert(id, Obj::Buf(b));
            self.kinds.insert(id, (Kind::BufOwn, length));
            return Ok(false);
        };
        if self.vram_targets {
            // SAFETY: fstat of the fd we were given.
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(fd.as_raw_fd(), &mut st) } == 0 {
                self.buf_keys.insert(id, (st.st_dev as u64, st.st_ino as u64, off));
            }
        }
        // Mapped by whole host pages. A shared buffer that will be imported by address is mapped by whole import
        // blocks when the device needs more than a page (Honeykrisp: 16 KiB). Otherwise the import is refused and the
        // buffer is mirrored. That is only done where those blocks stay within the memfd's pages (a page that lies
        // wholly past its end would fault the import).
        let mut align = page();
        if shared && !self.no_import {
            let ia = import_align(&self.device);
            if ia > align {
                // SAFETY: fstat of the fd we were given.
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                let size = if unsafe { libc::fstat(fd.as_raw_fd(), &mut st) } == 0 { st.st_size.max(0) as u64 } else { 0 };
                let size = (size + align - 1) & !(align - 1);
                if (off + length.max(1) + ia - 1) & !(ia - 1) <= size {
                    align = ia;
                }
            }
        }
        let map_off = off & !(align - 1);
        let delta = off - map_off;
        let map_len = ((delta + length.max(1) + align - 1) & !(align - 1)) as usize;
        // SAFETY: mapping a memfd we were given.
        let base = unsafe { libc::mmap(std::ptr::null_mut(), map_len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd.as_raw_fd(), map_off as libc::off_t) };
        if base == libc::MAP_FAILED {
            return Err(format!("mmap {map_len} at {map_off}: {}", std::io::Error::last_os_error()));
        }
        let map = Arc::new(Mapping { base: base.cast(), len: map_len });
        // SAFETY: inside the mapping.
        let ptr = unsafe { map.base.add(delta as usize) };
        if shared && self.no_import {
            if crate::bufstate::mirrored("import off (MTLVK_NO_IMPORT)") {
                eprintln!("mtlvk: buffer {id:#x}: import off (MTLVK_NO_IMPORT); mirroring it and every buffer after it");
            }
        } else if shared {
            // The whole mapping (page-aligned, whole pages: NVIDIA's and RADV's minImportedHostPointerAlignment is the
            // page; on Honeykrisp, whole 16 KiB blocks, above) is imported as one block, the buffer placed at the plane's offset in it. By its address first
            // (VK_EXT_external_memory_host); where that is refused (amdgpu: libdrm asks USERPTR_ANONONLY, and these
            // pages are shmem), as a udmabuf of the same memfd range (issue #39). Once udmabuf took a buffer whose
            // address import was refused, udmabuf goes first.
            let host = |this: &Self| {
                let keep = map.clone();
                // SAFETY: the pages stay mapped (and writable) until the release drops `keep`, which the runtime runs
                // once the block and every command buffer that used it are gone.
                unsafe { this.device.import_host_memory(NonNull::new(map.base).unwrap(), map_len as u64, Some(Box::new(move || drop(keep)))) }
                    .and_then(|(block, _)| this.device.new_buffer(block.id, delta, length.max(1), None))
                    .map_err(|e| e.to_string())
            };
            let dmabuf = |this: &Self| {
                let dfd = crate::udmabuf::create(fd.as_raw_fd(), map_off, map_len as u64)?;
                // The guest reaches the bytes through its own mapping of the memfd; ours is kept for the life of the
                // block as for an address import. Such a block has no `contents` (only debug logs read it here).
                let keep = map.clone();
                this.device
                    .import_dma_buf(dfd, map_len as u64, Some(Box::new(move || drop(keep))))
                    .and_then(|(block, _)| this.device.new_buffer(block.id, delta, length.max(1), None))
                    .map_err(|e| format!("import_dma_buf: {e}"))
            };
            use std::sync::atomic::Ordering::Relaxed;
            let r = if crate::udmabuf::FIRST.load(Relaxed) {
                dmabuf(self).map(|b| (b, "a udmabuf")).or_else(|e1| host(self).map(|b| (b, "its address")).map_err(|e2| format!("{e1}; {e2}")))
            } else {
                host(self).map(|b| (b, "its address")).or_else(|e1| {
                    let r = dmabuf(self).map(|b| (b, "a udmabuf"));
                    if r.is_ok() && !crate::hang::is_lost() && self.device.loss().is_none() {
                        eprintln!("mtlvk: buffer {id:#x}: address import refused ({e1}); imported as a udmabuf, as are the buffers after it");
                        crate::udmabuf::FIRST.store(true, Relaxed);
                    }
                    r.map_err(|e2| format!("{e1}; udmabuf: {e2}"))
                })
            };
            drop(fd);
            match r {
                Ok((b, how)) => {
                    crate::bufstate::imported(how == "a udmabuf");
                    if self.log {
                        eprintln!("mtlvk: buffer {id:#x}: {length} bytes imported without a copy, as {how}");
                    }
                    self.objs.insert(id, Obj::Buf(b));
                    self.kinds.insert(id, (Kind::BufImported, length));
                    return Ok(false);
                }
                // the reason in full the first time it comes up; later ones only count (mtlvk stats, <socket>.state)
                Err(e) => {
                    if crate::bufstate::mirrored(&e) {
                        eprintln!("mtlvk: buffer {id:#x}: import refused ({e}); mirroring it (further buffers refused for the same reason are mirrored without a line)");
                    }
                }
            }
        }
        let b = own_buffer(&self.device, length)?;
        let m = Mirror { buffer: b.clone(), _map: map, ptr: ptr as usize, len: length as usize, sent: Default::default() };
        m.to_gpu();
        self.objs.insert(id, Obj::Buf(b));
        self.kinds.insert(id, (if shared { Kind::BufMirror } else { Kind::BufCopy }, length));
        if shared {
            let a = m.buffer.gpu_address();
            self.mirror_spans.insert(a, (a + length.max(1), id));
            self.mirrors.insert(id, m);
            Ok(false)
        } else {
            // a snapshot: metalhostd's pages are not these; it copies with BUF_WRITE/BUF_READ
            Ok(true)
        }
    }

    /// A function of a library, specialized with the constant values that come with it.
    fn func_new(&mut self, id: u64, r: &mut Rd) -> Res<u32> {
        let lib = r.u64();
        let (name_len, nconst) = (r.u32(), r.u32());
        let name = String::from_utf8_lossy(r.bytes(name_len as usize)).into_owned();
        let mut consts = FunctionConstantValues::defaults();
        for _ in 0..nconst {
            let (index, ty, size, nl) = (r.u32(), r.u32(), r.u32(), r.u32());
            let cname = String::from_utf8_lossy(r.bytes(nl as usize)).into_owned();
            let bytes = r.bytes(size as usize).to_vec();
            let v = FunctionConstantValue::new(DataType::try_from(ty).map_err(err("constant type"))?, bytes);
            consts = if index == u32::MAX { consts.with_name(cname, v) } else { consts.with_index(index, v) };
        }
        if r.short {
            return Err("truncated FUNC_NEW".into());
        }
        let l = self.lib(lib)?;
        let func = l.function(&name).map_err(err("new_function"))?;
        let ty = function_type(func.info().stage);
        let mut f = FunctionDescriptor::new(func).with_specialized(nconst != 0);
        f.constants = consts;
        if self.log {
            eprintln!("mtlvk: function {id:#x}: {name} type {ty} ({nconst} constants)");
        }
        self.objs.insert(id, Obj::Func(f));
        self.func_src.insert(id, (lib, name));
        Ok(ty)
    }

    /// x86Sim: the native compiler request's dynamic library record for the functions of libraries
    /// `libs` (a kernel's, or a render pipeline's stages): for each install name they were linked
    /// against (`metal -l`), in link order and once, the loaded dynamic library of that name (the
    /// lowest id if several), as a u32 length and its metallib. A name no loaded library has is left
    /// out: the compiler refuses a call it cannot resolve.
    fn dynamic_record(&self, libs: &[u64]) -> Res<Vec<u8>> {
        let mut record = Wr::default();
        let mut names = Vec::new();
        // A library the guest released names none; its pipeline refuses on its missing bytes.
        for l in libs.iter().filter_map(|&lib| self.lib(lib).ok()) {
            names.extend(l.dependencies());
        }
        let loaded = self.dynamic_libraries();
        let mut seen = std::collections::HashSet::new();
        for name in names.into_iter().filter(|name| seen.insert(*name)) {
            if let Some(bytes) = loaded.get(name).and_then(|(id, _)| self.lib_bytes.get(id)) {
                record.u32(bytes.len() as u32).bytes(bytes);
            }
        }
        Ok(record.0)
    }

    /// x86Sim: by install name, the loaded dynamic library a dependency on that name finds, with its id. Metal loads the
    /// file an install name names; mtlvk holds no files, so the name finds the dynamic library of that install name the
    /// client sent (LIB_NEW) and has not released, the lowest id if several (`dynamic_by_install_name`).
    fn dynamic_libraries(&self) -> BTreeMap<&str, (u64, &Library)> {
        dynamic_by_install_name(self.dylibs.iter().filter_map(|&id| match self.objs.get(&id) {
            Some(Obj::Lib(l)) => Some((id, l.library_type(), l.install_name(), l)),
            _ => None,
        }))
    }

    /// x86Sim (plain): stage `f` linking the dynamic libraries this connection holds (`FunctionDescriptor::libraries`),
    /// each loaded for its install name (`dynamic_libraries`). The translator's search takes from them what Metal's
    /// creation does: the libraries the install names of the stage's library reach, then those of its linked functions'
    /// libraries, then theirs, breadth first. Linked functions and dynamic libraries go together here (the native
    /// request refuses the pair). An install name no held library has is a file Metal could not load: the creation
    /// fails if a use of an import survives specialization (`note_dynamic_refusal`). The wire carries no preloaded
    /// libraries: metalhostd's device does not support dynamic libraries (vkmtl.m `supportsDynamicLibraries`). A native
    /// build leaves `f` as it is: the compiler's request carries its libraries (`dynamic_record`).
    fn with_dynamic_libraries(&self, f: FunctionDescriptor) -> FunctionDescriptor {
        if cfg!(feature = "native-agx") || self.dylibs.is_empty() {
            return f;
        }
        let mut libraries = DynamicLibraries::new();
        for (name, (id, l)) in self.dynamic_libraries() {
            match DynamicLibrary::loaded(l.clone()) {
                Ok(d) => libraries = libraries.with_loaded(name, d),
                // a dynamic library's container without its module: its install name finds nothing
                Err(e) => eprintln!("mtlvk: {}dynamic library {id:#x} ({name}) not loaded: {e}", refusal()),
            }
        }
        f.with_libraries(libraries)
    }

    /// x86Sim (plain): a line of its own, named and counted, for pipeline `id` (request `op`) whose translation failed
    /// with `e` over its dynamic libraries (`dynamic_refusal`). Metal's creation fails the same way, and the pipeline
    /// goes as every failed one goes.
    fn note_dynamic_refusal(&self, op: &str, id: u64, e: &metal2vulkan_runtime::Error) {
        if cfg!(feature = "native-agx") {
            return;
        }
        if let Some(why) = dynamic_refusal(e) {
            let n = DYNAMIC_REFUSALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let name = self.pso_names.get(&id).map_or("?", String::as_str);
            eprintln!("mtlvk: {}{op} {id:#x} {name} refused: {why} (dynamic library refusal {n})", refusal());
        }
    }

    /// x86Sim (native): LIB_NEW starts the live compile of each kernel of library `lib` whose CPS_NEW request it can
    /// already write (kernels_ahead): one made by name, without function constants, in a pipeline of Metal's defaults
    /// (no maximum, not a multiple of the execution width, no stage input, no linked functions), as every Godot kernel
    /// is. Its CPS_NEW joins that compile or takes its reply (native_compute_ahead) and never asks a second time; a
    /// kernel the app never makes costs only its compile, which waits for every pipeline's compile. A library linked
    /// against dynamic libraries is left to its pipelines: the libraries it names may not be loaded yet.
    #[cfg(feature = "native-agx")]
    fn compile_kernels_ahead(&self, lib: u64) {
        if crate::hang::is_lost() || !native_requests() {
            return;
        }
        let (Ok(l), Some(bytes)) = (self.lib(lib), self.lib_bytes.get(&lib)) else {
            return;
        };
        if l.dependencies().next().is_some() {
            return;
        }
        let none = FunctionConstantValues::defaults();
        let (header, state) = (compute_header(0, false, false, &none), compute_state(&none, None));
        let names = kernels_ahead(l.functions().map(|f| (f.name, f.stage, !f.constants.is_empty())));
        let started = (names.iter())
            .filter(|name| l.function(name).is_ok_and(|f| default_compute_candidate(f.bitcode())))
            .filter(|name| metal2vulkan_runtime::native_compute_ahead(&compute_request(&header, name, "", &state, bytes, &[])))
            .count();
        if self.log && started != 0 {
            eprintln!("mtlvk: library {lib:#x}: {started} kernel(s) compiling ahead");
        }
    }

    fn cps_new(&mut self, id: u64, f: u64, max_total: u32, multiple: bool, stage_input: Option<StageInputDescriptor>) -> Res<(u32, u32, u32)> {
        if crate::hang::is_lost() { return Err("device lost".into()); }
        if let Some((_, name)) = self.func_src.get(&f) {
            self.pso_names.insert(id, name.clone());
        }
        // An ICB kernel creates commands for later execution. A placeholder pipeline
        // would leave them empty and silently discard downstream work.
        self.icb_refuse_gpu_encoding(&[f], true)?;
        // x86Sim: the native compiler's request (compute_request)
        let mut request = Vec::new();
        // The request keys both the private ahead-of-time cache and the live compiler, as RPS_NEW's.
        let compiler = native_requests();
        let capture = std::env::var_os("MTLVK_CAPTURE_PIPELINES");
        if capture.is_some() || compiler {
            let constants = &self.func(f)?.constants;
            // x86Sim: the stage input descriptor travels in the state (tests/metal/native/compute.py)
            let header = compute_header(max_total, multiple, stage_input.is_some(), constants);
            let state = compute_state(constants, stage_input.as_ref());
            if compiler {
                let (lib, name) = self.func_src.get(&f).ok_or("missing kernel")?;
                let bytes = self.lib_bytes.get(lib).ok_or("missing library")?;
                // x86Sim: the second record bundles a linked kernel's linked functions' libraries
                // (conn/ftab.rs), else the kernel's dynamic libraries; never both
                // x86Sim: CPS_LINK's binary functions follow its functions in the table (and on the
                // `linked:` line); its private functions are the `private:` line
                let (linked, bundle) = self.linked_request(f, &self.ftab.next.table(), &self.ftab.next.private)?;
                let dynamic = self.dynamic_record(&[*lib])?;
                if !linked.is_empty() && !dynamic.is_empty() {
                    return Err("linked functions with dynamic library calls".into());
                }
                let second = if linked.is_empty() { dynamic } else { bundle };
                request = compute_request(&header, name, &linked, &state, bytes, &second);
            }
            if let Some(dir) = capture {
                if let Err(e) = self.capture_pipeline(&dir, id, &[("compute", f)], header, Some(state), &[]) {
                    eprintln!("mtlvk: capture compute {id:#x}: {e}");
                }
            }
        }
        let mut f = self.func(f)?.clone();
        if !self.ftab.next.is_empty() {
            f = f.with_linked(self.linked_functions(&self.ftab.next)?);
        }
        let mut desc = ComputePipelineDescriptor::new(StageSource::Function(self.with_dynamic_libraries(f)));
        desc.max_total_threads_per_threadgroup = if max_total == 0 { None } else { Some(max_total) };
        desc.threadgroup_size_is_multiple_of_execution_width = multiple;
        if self.log {
            if let Some(si) = &stage_input {
                eprintln!("mtlvk: compute pipeline {id:#x}: stage input {si:?}");
            }
        }
        desc.stage_input = stage_input;
        let t0 = std::time::Instant::now();
        #[cfg(feature = "native-agx")]
        let p = self.device.native_compute_pipeline_state(&desc, &request, sampler_ids).map_err(err("native_compute_pipeline_state"))?;
        #[cfg(not(feature = "native-agx"))]
        let p = self.device.new_compute_pipeline_state(&desc, sampler_ids).map_err(|e| {
            self.note_dynamic_refusal("CPS_NEW", id, &e);
            format!("new_compute_pipeline_state: {e}")
        })?;
        let _ = request;
        let r = (p.thread_execution_width(), p.max_total_threads_per_threadgroup(), p.static_threadgroup_memory_length());
        if self.log {
            eprintln!("mtlvk: compute pipeline {id:#x}: width {} max {} static tg {} ({:.1} ms)", r.0, r.1, r.2, t0.elapsed().as_secs_f64() * 1e3);
        }
        self.objs.insert(id, Obj::Pso(p));
        Ok(r)
    }

    fn sampler_new(&mut self, id: u64, r: &mut Rd) -> Res<u64> {
        let mut d = SamplerDescriptor::new();
        d.min_filter = SamplerMinMagFilter::try_from(r.u32()).map_err(err("min filter"))?;
        d.mag_filter = SamplerMinMagFilter::try_from(r.u32()).map_err(err("mag filter"))?;
        d.mip_filter = SamplerMipFilter::try_from(r.u32()).map_err(err("mip filter"))?;
        d.s_address_mode = SamplerAddressMode::try_from(r.u32()).map_err(err("s address"))?;
        d.t_address_mode = SamplerAddressMode::try_from(r.u32()).map_err(err("t address"))?;
        d.r_address_mode = SamplerAddressMode::try_from(r.u32()).map_err(err("r address"))?;
        d.border_color = SamplerBorderColor::try_from(r.u32()).map_err(err("border colour"))?;
        d.normalized_coordinates = r.u32() != 0;
        d.lod_min_clamp = r.f32();
        d.lod_max_clamp = r.f32();
        d.lod_average = r.u32() != 0;
        d.max_anisotropy = r.u32().max(1);
        d.compare_function = CompareFunction::try_from(r.u32()).map_err(err("compare function"))?;
        if r.short {
            return Err("truncated SAMPLER_NEW".into());
        }
        if r.b.len() > r.at + 4 {
            r.u32(); // supportArgumentBuffers
            d.reduction_mode = SamplerReductionMode::try_from(r.u32()).map_err(err("reduction mode"))?;
            d.lod_bias = r.f32();
            if r.short {
                return Err("truncated SAMPLER_NEW".into());
            }
        }
        let key: SamplerKey = std::array::from_fn(|i| match i {
            13 => d.reduction_mode.as_raw(),
            14 => d.lod_bias.to_bits(),
            _ => u32::from_le_bytes(r.b[8 + 4 * i..12 + 4 * i].try_into().unwrap()),
        });
        let made = take_sampler(key, |index| {
            let (name, _) = device_identity(&self.device);
            let reads = sampler_reads(&name);
            // Metal on such a GPU makes the sampler and ignores the property (docs/METAL.md, "Sampler LOD bias and
            // reduction"): so does this, but not in silence.
            static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
            for (said, asks, what) in [
                (&SAID[0], d.lod_bias != 0.0 && !reads.lod_bias, "lodBias"),
                (&SAID[1], d.reduction_mode != SamplerReductionMode::WeightedAverage && !reads.reduction, "reductionMode"),
            ] {
                if asks {
                    said.call_once(|| eprintln!("mtlvk: sampler {id:#x}: {name} has no {what}: it is ignored, as Metal does before Apple10 (said once)"));
                }
            }
            self.device.new_sampler_state_reading(&d, index, reads).map_err(|e| format!("new_sampler_state: {e}"))
        });
        crate::bufstate::indices(made.is_err());
        let s = made.map_err(|e| format!("{e} ({})", index_use()))?;
        let rid = s.gpu_resource_id().to_bits();
        self.objs.insert(id, Obj::Sampler(s));
        if let Some(old) = self.sampler_keys.insert(id, key) {
            give_sampler(&old);
        }
        Ok(rid)
    }

    /// Notes the index object `id` holds now (an earlier one of the same id goes back).
    fn hold_index(&mut self, id: u64, class: IndexClass, index: Option<u32>) {
        let old = match index {
            Some(i) => self.idx.insert(id, (class, i)),
            None => self.idx.remove(&id),
        };
        if let Some((c, i)) = old {
            release_index(c, i);
        }
    }

    /// Makes a texture through `make` with an index taken where shaders reach a texture of `pf` and `usage`; the
    /// index goes back if the make fails.
    fn indexed<T>(&mut self, id: u64, pf: PixelFormat, usage: TextureUsage, make: impl FnOnce(&Self, Option<u32>) -> Res<T>) -> Res<T> {
        let index = if texture_reached(pf, usage) { Some(take_index(IndexClass::Texture)?) } else { None };
        match make(self, index) {
            Ok(t) => {
                self.hold_index(id, IndexClass::Texture, index);
                Ok(t)
            }
            Err(e) => {
                if let Some(i) = index {
                    release_index(IndexClass::Texture, i);
                }
                Err(e)
            }
        }
    }

    fn tex_new(&mut self, id: u64, r: &mut Rd) -> Res<u64> {
        if crate::hang::is_lost() { return Err("device lost".into()); }
        let desc = Self::texdesc(r)?;
        if desc.texture_type == TextureType::TextureBuffer {
            return self.tex_new_texels(id, &desc);
        }
        let t = self.indexed(id, desc.pixel_format, desc.usage, |s, i| s.device.new_texture(&desc, i).map_err(err("new_texture")))?;
        if self.log {
            eprintln!(
                "mtlvk: texture {id:#x}: {:?} {}x{}x{} mips {} usage {:?} sample count {}",
                desc.pixel_format, desc.width, desc.height, desc.depth, desc.mipmap_level_count, desc.usage, desc.sample_count
            );
        }
        let k = if matches!(desc.storage_mode, StorageMode::Private | StorageMode::Memoryless) { Kind::TexPrivate } else { Kind::TexShared };
        self.kinds.insert(id, (k, tex_bytes(&desc)));
        let rid = t.gpu_resource_id().to_bits();
        self.objs.insert(id, Obj::Tex(t));
        Ok(rid)
    }

    /// `newTextureWithDescriptor:` of a texture buffer (`MTLTextureTypeTextureBuffer`), which Metal makes with texels of
    /// its own. The runtime makes a texture buffer only over a buffer the consumer places (`Buffer::new_texture`;
    /// `Device::new_texture` refuses its descriptor, `TextureBufferNotOverBuffer`), so mtlvk places a buffer of its
    /// texels' bytes, as `heap_texture_size_and_align` answers them, and makes the texture buffer over it from its
    /// first byte; the texture keeps the buffer. A descriptor Metal refuses (a height, depth, array length, sample or
    /// level count other than 1, a width of 0 or past the device's texel-buffer elements) is refused by that answer,
    /// before anything is allocated, and TEX_NEW answers nil.
    fn tex_new_texels(&mut self, id: u64, desc: &TextureDescriptor) -> Res<u64> {
        let fit = self.device.heap_texture_size_and_align(desc).map_err(err("texture buffer"))?;
        let b = own_buffer(&self.device, fit.size)?;
        let t = self.indexed(id, desc.pixel_format, desc.usage, |_, i| b.new_texture(desc, i, 0, fit.size).map_err(err("texture buffer new_texture")))?;
        if self.log {
            eprintln!("mtlvk: texture {id:#x}: texture buffer {:?} of {} texels over a buffer of its own ({} bytes)", desc.pixel_format, desc.width, fit.size);
        }
        let k = if desc.storage_mode == StorageMode::Private { Kind::TexPrivate } else { Kind::TexShared };
        self.kinds.insert(id, (k, fit.size));
        let rid = t.gpu_resource_id().to_bits();
        self.objs.insert(id, Obj::Tex(t));
        Ok(rid)
    }

    /// A texture over a buffer's bytes: an IOSurface plane (the surface's memfd pages, imported as the buffer) or
    /// `newTextureWithDescriptor:offset:bytesPerRow:`.
    fn tex_new_buf(&mut self, id: u64, buf: u64, r: &mut Rd) -> Res<u64> {
        if crate::hang::is_lost() { return Err("device lost".into()); }
        let desc = Self::texdesc(r)?;
        tile::persistent(&desc, "buffer-backed texture")?;
        let (offset, bpr, iosurface, planar) = (r.u64(), r.u64(), r.u32(), r.u32());
        let b = self.buf(buf)?.clone();
        // The old runtime's IOSurface plane (IoSurfacePlane) is a texture over the buffer here: the new runtime takes a
        // texture over a buffer in place where the device's linear image fits, and otherwise copies the bytes into an
        // image of its own and back (over a host-memory import, always: over_copies_host_memory).
        let _ = planar;
        if self.log {
            eprintln!(
                "mtlvk: texture {id:#x} over buffer {buf:#x} (+{offset}, row {bpr}{}): {:?} {}x{} usage {:?}",
                if iosurface != 0 { ", IOSurface" } else { "" },
                desc.pixel_format,
                desc.width,
                desc.height,
                desc.usage
            );
        }
        // x86Sim: a large IOSurface render target is drawn in a device-local texture and its texels copied to the
        // surface's buffer once, at the end of each command buffer that wrote it. The runtime's own copy form of a
        // texture over a host import copies the whole surface in before every submission that uses it as well.
        // A sampled-only one (host-written) only where mtlvk can read the surface's bytes to see them change: a
        // mirror, or an import by address (a udmabuf import has no `contents`, and its texture would never be
        // refreshed); and only with ShaderRead usage (an Unknown-usage texture may be drawn into or written).
        let host_readable = self.mirrors.contains_key(&buf) || b.contents().is_some();
        if self.vram_targets
            && iosurface != 0
            && planar == 0
            && (desc.usage.contains(TextureUsage::RENDER_TARGET)
                || (!desc.usage.contains(TextureUsage::SHADER_WRITE) && desc.usage.contains(TextureUsage::SHADER_READ) && host_readable))
            && desc.texture_type == TextureType::Type2D
            && desc.mipmap_level_count == 1
            && desc.sample_count == 1
            && desc.array_length == 1
            && desc.width as u64 * desc.height as u64 >= *VRAM_MIN_PIXELS
        {
            let key = self.buf_keys.get(&buf).map(|k| (k.0, k.1, k.2 + offset, bpr, desc.width as u64, desc.height as u64, desc.pixel_format.as_raw()));
            let shared = key.and_then(|k| self.shared_vram.get(&k).cloned());
            let vram = match shared {
                // a sampled surface's VRAM texture has no RenderTarget usage, and the runtime refuses a pass that
                // draws into it: a render target over that surface draws into the surface itself, which the sampled
                // texture's refresh then sees
                Some((v, _)) if desc.usage.contains(TextureUsage::RENDER_TARGET) && !v.descriptor().usage.contains(TextureUsage::RENDER_TARGET) => {
                    Err("the surface's VRAM texture is a sampled one, made without RenderTarget usage".to_string())
                }
                // The index stays with the proxy that made this texture.
                Some(shared) => Ok(shared),
                None => {
                    // x86Sim (issue #197): every texture over the surface shares this one, whichever was made first.
                    // An app's drawable is a render target only; one made over the same surface later may be
                    // sampled, and the runtime refuses a draw that samples a texture made without ShaderRead.
                    let mut d2 = desc;
                    d2.storage_mode = StorageMode::Private;
                    d2.usage = desc.usage | TextureUsage::SHADER_READ;
                    let (w, h) = (desc.width, desc.height);
                    self.indexed(id, desc.pixel_format, d2.usage, |s, i| {
                        let v = s.device.new_texture(&d2, i).map_err(err("new_texture"))?;
                        let layout = BufferLayout { offset, bytes_per_row: bpr, bytes_per_image: bpr * h as u64 };
                        s.helper_blit(|e| e.copy_from_buffer(&b, layout, [w, h, 1], &v, place(0, 0, [0; 3])))?;
                        Ok((v, Rc::new(SurfaceRefresh::default())))
                    })
                }
            };
            match vram {
                Ok((v, refresh)) => {
                    if let Some(k) = key {
                        self.shared_vram.insert(k, (v.clone(), refresh.clone()));
                        self.proxy_keys.insert(id, k);
                    }
                    let host_written = !desc.usage.contains(TextureUsage::RENDER_TARGET);
                    // noted once the proxy exists, and dropped with the surface's VRAM texture (OBJ_DEL): a key left
                    // behind would match a later surface at the same memfd offset, whose changes would go unseen
                    if let (Some(k), false) = (key, host_written) {
                        self.drawn.insert(k);
                    }
                    if self.log {
                        eprintln!(
                            "mtlvk: texture {id:#x}: {}",
                            if host_written { "kept in VRAM, refreshed from the surface when its bytes change" } else { "drawn in VRAM, copied to the surface after each command buffer" }
                        );
                    }
                    self.proxies.insert(id, Proxy { buf: b, buf_id: buf, offset, bpr, host_written, refresh });
                    let rid = v.gpu_resource_id().to_bits();
                    self.objs.insert(id, Obj::Tex(v));
                    self.kinds.insert(id, (Kind::TexProxy, 0));
                    return Ok(rid);
                }
                Err(e) => eprintln!("mtlvk: texture {id:#x}: no VRAM proxy ({e}); drawing into the surface"),
            }
        }
        // with MTLVK_TIMING (or MTLVK_LOG) only: a video's frames or a layer's surfaces can make one of these per
        // frame, and mtlvk's log is kept for the life of the helper
        if (*TIMING || self.log) && desc.width as u64 * desc.height as u64 >= *VRAM_MIN_PIXELS {
            eprintln!(
                "mtlvk: texture {id:#x} over buffer {buf:#x}{}: {:?} {}x{} usage {:?}, in the runtime's copy form",
                if iosurface != 0 { " (IOSurface)" } else { "" },
                desc.pixel_format,
                desc.width,
                desc.height,
                desc.usage
            );
        }
        let t = self.indexed(id, desc.pixel_format, desc.usage, |_, i| b.new_texture(&desc, i, offset, bpr).map_err(err("buffer new_texture")))?;
        let rid = t.gpu_resource_id().to_bits();
        self.objs.insert(id, Obj::Tex(t));
        self.kinds.insert(id, (Kind::TexOverBuf, 0));
        self.over.insert(id, buf);
        Ok(rid)
    }

    /// x86Sim: newTextureViewWithPixelFormat:[textureType:levels:slices:[swizzle:]]
    fn tex_view(&mut self, id: u64, parent: u64, r: &mut Rd) -> Res<u64> {
        if crate::hang::is_lost() { return Err("device lost".into()); }
        let (pf, ttype) = (r.u32(), r.u32());
        let (l0, ln, s0, sn) = (r.u64(), r.u64(), r.u64(), r.u64());
        let (has_swizzle, sw) = (r.u32(), r.u32());
        let t = match self.objs.get(&parent) {
            Some(Obj::Tex(t)) => t.clone(),
            _ => return Err(format!("no texture {parent:#x}")),
        };
        let root = *self.proxy_views.get(&parent).unwrap_or(&parent);
        if self.proxies.contains_key(&root) {
            self.proxy_views.insert(id, root);
        }
        if let Some(&buf) = self.over.get(&parent) {
            self.over.insert(id, buf);
        }
        let pf = PixelFormat::try_from(pf).map_err(err("pixel format"))?;
        let tt = TextureType::try_from(ttype).map_err(err("texture type"))?;
        let (levels, slices) = (l0 as u32..(l0 + ln) as u32, s0 as u32..(s0 + sn) as u32);
        let swz = if has_swizzle != 0 { Some(swizzle_channels(sw)?) } else { None };
        let usage = t.descriptor().usage;
        let v = self.indexed(id, pf, usage, |_, i| match swz {
            Some(swz) => t.new_texture_view_with_swizzle(pf, tt, levels, slices, swz, i).map_err(err("new_texture_view_with_swizzle")),
            None => t.new_texture_view(pf, tt, levels, slices, i).map_err(err("new_texture_view")),
        })?;
        if self.log {
            eprintln!("mtlvk: texture view {id:#x} of {parent:#x}: {pf:?} {tt:?} levels {l0}+{ln} slices {s0}+{sn}");
        }
        let rid = v.gpu_resource_id().to_bits();
        self.objs.insert(id, Obj::Tex(v));
        self.kinds.insert(id, (Kind::TexView, 0));
        Ok(rid)
    }

    fn texdesc(r: &mut Rd) -> Res<TextureDescriptor> {
        let (ttype, pf) = (r.u32(), r.u32());
        let (w, h, d) = (r.u64(), r.u64(), r.u64());
        let (mips, samples) = (r.u32(), r.u32());
        let array = r.u64();
        let options = r.u64();
        let usage = r.u64();
        let swizzle = r.u32();
        let _allow_opt = r.u32();
        let pf = PixelFormat::try_from(pf).map_err(err("pixel format"))?;
        let tt = TextureType::try_from(ttype).map_err(err("texture type"))?;
        let mut desc = TextureDescriptor::new(tt, pf, w.max(1) as u32, h.max(1) as u32);
        desc.depth = d.max(1) as u32;
        desc.mipmap_level_count = mips.max(1);
        desc.sample_count = samples.max(1);
        desc.array_length = array.max(1) as u32;
        desc.usage = TextureUsage::try_from(usage as u32).map_err(err("usage"))?;
        // x86Sim (issue #197): the descriptor's swizzle. Metal defines one for a texture shaders only read, and the
        // runtime refuses it with any other usage (no usage is every usage): there it stays unread, as it always
        // was here.
        if !desc.usage.is_empty() && !desc.usage.intersects(TextureUsage::SHADER_WRITE | TextureUsage::RENDER_TARGET) {
            desc.swizzle = swizzle_channels(swizzle)?;
        }
        // Managed textures are Shared here: the runtime's Managed texture names bytes of the consumer's, which
        // metalhostd does not hand over (its replaceRegion goes through TEX_REPLACE)
        desc.storage_mode = match (options >> 4) & 0xf {
            2 => StorageMode::Private,
            3 => StorageMode::Memoryless,
            _ => StorageMode::Shared,
        };
        tile::descriptor(&mut desc)?;
        Ok(desc)
    }

    // Private offline compiler inputs. Publish the descriptor last, so readers
    // never mistake a partial capture for a complete one. No guest paths.
    fn capture_pipeline(&self, dir: &std::ffi::OsStr, id: u64, funcs: &[(&str, u64)], mut text: String, state: Option<String>, dynamic: &[u8]) -> Res<()> {
        let dir = std::path::Path::new(dir);
        let key = ((self.conn as u128) << 64) | u128::from(id);
        let save = |suffix: &str, bytes: &[u8]| -> Res<()> {
            use std::os::unix::fs::OpenOptionsExt;
            let path = dir.join(format!("{key:x}{suffix}"));
            std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&path)
                .and_then(|mut f| f.write_all(bytes)).map_err(|e| format!("{}: {e}", path.display()))
        };
        for &(stage, func) in funcs {
            if func == 0 { continue; }
            let (lib, name) = self.func_src.get(&func).ok_or_else(|| format!("missing function {func:#x}"))?;
            let bytes = self.lib_bytes.get(lib).ok_or_else(|| format!("missing library {lib:#x}"))?;
            save(&format!("-{stage}.metallib"), bytes)?;
            text.push_str(&format!("{stage}: {name}\n"));
        }
        if let Some(data) = state { save(".state", data.as_bytes())?; }
        // x86Sim: the dynamic library record a render request frames after the accept record (aot.py)
        if !dynamic.is_empty() { save("-dylib.metallibs", dynamic)?; }
        save(".txt", text.as_bytes())
    }

    /// x86Sim: write a refused pipeline's libraries and descriptor to var/metal/failed/<id>-*. Not for a request whose
    /// compile runs on ([`compile_runs_on`]): what is there has failed for good.
    fn dump_failed(&self, id: u64, funcs: &[(&str, u64)], text: &str) {
        let dir = std::env::var("MTLVK_FAILED_DIR").unwrap_or_else(|_| "var/metal/failed".into());
        let _ = std::fs::create_dir_all(&dir);
        let mut t = String::from(text);
        for (stage, f) in funcs {
            if let Some((lib, name)) = self.func_src.get(f) {
                if let Some(b) = self.lib_bytes.get(lib) {
                    let _ = std::fs::write(format!("{dir}/{id:x}-{stage}.metallib"), b);
                }
                t += &format!("{stage}: {name}\n");
            }
        }
        let _ = std::fs::write(format!("{dir}/{id:x}.txt"), t);
    }

    fn rps_new(&mut self, id: u64, r: &mut Rd) -> Res<()> {
        if crate::hang::is_lost() { return Err("device lost".into()); }
        let (vf, ff) = (r.u64(), r.u64());
        // x86Sim: the fragment linked functions an RPS_LINKED set for this state (conn/ftab.rs)
        let frag_linked = self.take_fragment_linked(id, ff)?;
        self.icb_refuse_gpu_encoding(&[vf, ff], false)?;
        let fname = |f: u64| self.func_src.get(&f).map_or("?", |(_, n)| n.as_str()).to_owned();
        let names = if ff == 0 { fname(vf) } else { format!("{}/{}", fname(vf), fname(ff)) };
        // Optional local inputs for the native replay test. Keep guest names out of paths.
        if names == "Vfx/Xc" {
            if let Some(dir) = std::env::var_os("MTLVK_SAVE_VFX") {
                for (f, file) in [(vf, "Vfx.metallib"), (ff, "Xc.metallib")] {
                    if let Some(b) = self.func_src.get(&f).and_then(|(lib, _)| self.lib_bytes.get(lib)) {
                        use std::io::Write;
                        if let Ok(mut out) = std::fs::File::create_new(std::path::Path::new(&dir).join(file)) {
                            if let Err(e) = out.write_all(b) { eprintln!("mtlvk: {file}: {e}"); }
                        }
                    }
                }
            }
        }
        self.pso_names.insert(id, names);
        let amp_uses = self.amp_function(vf).and(self.amp_function(ff));
        let mut amp_source = None;
        let mut desc = RenderPipelineDescriptor::new(StageSource::Function(self.with_dynamic_libraries(self.func(vf)?.clone())));
        if ff != 0 {
            let mut f = self.func(ff)?.clone();
            if !frag_linked.is_empty() {
                f = f.with_linked(self.linked_functions(&frag_linked)?);
            }
            desc.fragment = Some(StageSource::Function(self.with_dynamic_libraries(f)));
        }
        let mut formats = Vec::new();
        for i in 0..8 {
            let v: Vec<u32> = (0..10).map(|_| r.u32()).collect();
            if v[0] == 0 {
                continue;
            }
            let pf = PixelFormat::try_from(v[0]).map_err(err("color format"))?;
            let mut a = ColorAttachmentDescriptor::new(pf);
            a.blending_enabled = v[1] != 0;
            a.source_rgb_blend_factor = BlendFactor::try_from(v[2]).map_err(err("blend factor"))?;
            a.destination_rgb_blend_factor = BlendFactor::try_from(v[3]).map_err(err("blend factor"))?;
            a.rgb_blend_operation = BlendOperation::try_from(v[4]).map_err(err("blend op"))?;
            a.source_alpha_blend_factor = BlendFactor::try_from(v[5]).map_err(err("blend factor"))?;
            a.destination_alpha_blend_factor = BlendFactor::try_from(v[6]).map_err(err("blend factor"))?;
            a.alpha_blend_operation = BlendOperation::try_from(v[7]).map_err(err("blend op"))?;
            a.write_mask = ColorWriteMask::try_from(v[8]).map_err(err("write mask"))?;
            // TEST (Platforms 2): RealityKit's fsOcclusion writes no color (only a sample mask): Apple GPUs keep the
            // attachment, Vulkan leaves it undefined (NVIDIA: opaque black over visionOS's whole UI layer)
            if (ff == 0 || self.func_src.get(&ff).is_some_and(|(_, n)| n == "fsOcclusion" || n == "fragmentShaderClearAll")) && KNOBS.occlusion_hack {
                a.write_mask = ColorWriteMask::try_from(0u32).map_err(err("write mask"))?;
            }
            formats.push(format!("{i}:{pf:?}{}", if a.blending_enabled { "+blend" } else { "" }));
            desc.color_attachments[i] = Some(a);
        }
        let (df, sf, samples, a2c, a2o, raster) = (r.u32(), r.u32(), r.u32(), r.u32(), r.u32(), r.u32());
        let (topo, has_vd, nl, na) = (r.u32(), r.u32(), r.u32(), r.u32());
        if df != 0 {
            desc.depth_format = Some(PixelFormat::try_from(df).map_err(err("depth format"))?);
        }
        if sf != 0 {
            desc.stencil_format = Some(PixelFormat::try_from(sf).map_err(err("stencil format"))?);
        }
        desc.raster_sample_count = samples.max(1);
        desc.alpha_to_coverage = a2c != 0;
        desc.alpha_to_one = a2o != 0;
        desc.rasterization_enabled = raster != 0;
        desc.input_primitive_topology = PrimitiveTopologyClass::try_from(topo).map_err(err("topology"))?;
        if has_vd != 0 {
            let mut vd = VertexDescriptor::new();
            for _ in 0..nl {
                let (index, stride, step, rate) = (r.u32(), r.u32(), r.u32(), r.u32());
                // ~0: MTLBufferLayoutStrideDynamic, which plain binds as dynamic state and native reads per bind.
                let mut l = VertexBufferLayoutDescriptor::new(layout_stride(stride));
                l.step_function = VertexStepFunction::try_from(step).map_err(err("step function"))?;
                l.step_rate = rate;
                vd.layouts.insert(index, l);
            }
            for _ in 0..na {
                let (index, format, offset, bi) = (r.u32(), r.u32(), r.u32(), r.u32());
                let f = VertexFormat::try_from(format).map_err(err("vertex format"))?;
                vd.attributes.insert(index, VertexAttributeDescriptor::new(f, offset, bi));
            }
            desc.vertex_descriptor = Some(vd);
        }
        if r.short {
            return Err("truncated RPS_NEW".into());
        }
        // The tessellation block after the vertex descriptor (conn/tess.rs): Metal's defaults without one.
        let tess = tess::Tess::parse(r)?;
        desc.tessellation = tess.descriptor()?;
        let mut request = Wr::default();
        // The request keys both the private ahead-of-time cache and the live compiler.
        let compiler = cfg!(feature = "native-agx")
            && (std::env::var_os("ISIM_AGX_COMPILER").is_some() || std::env::var_os("ISIM_AGX_CACHE").is_some());
        let capture = std::env::var_os("MTLVK_CAPTURE_PIPELINES");
        if capture.is_some() || compiler {
            let header = format!("colors {formats:?} depth {df} stencil {sf} samples {samples} topo {topo} vd {has_vd} layouts {nl} attrs {na} a2c {a2c} a2o {a2o} raster {raster}{}\n", tess.header_suffix());
            let state = format!("{:?}\n{:?}\n{:?}\n{:?}\n", desc.color_attachments, desc.vertex_descriptor, self.func(vf)?.constants, self.func(ff).ok().map(|f| &f.constants));
            // x86Sim: the dynamic libraries both stages were linked against (empty for none)
            let libs: Vec<u64> = [vf, ff].iter().filter_map(|f| self.func_src.get(f).map(|(lib, _)| *lib)).collect();
            let dynamic = self.dynamic_record(&libs)?;
            if compiler {
                let (vl, vn) = self.func_src.get(&vf).ok_or("missing vertex")?;
                let mut text = format!("{header}vert: {vn}\n");
                let mut bundle = Vec::new();
                let fragment = if ff == 0 {
                    None
                } else {
                    let (fl, name) = self.func_src.get(&ff).ok_or("missing fragment")?;
                    text.push_str(&format!("frag: {name}\n"));
                    // x86Sim: frag_linked: line; their other libraries follow the fragment's in its record
                    let (linked, b) = self.fragment_linked_request(ff, &frag_linked.table())?;
                    text.push_str(&linked);
                    bundle = b;
                    Some(fl)
                };
                request.text(&text).text(&state);
                let records = request.0.len();
                for (lib, extra) in [(Some(vl), &[][..]), (fragment, &bundle[..])] {
                    if let Some(lib) = lib {
                        let bytes = self.lib_bytes.get(lib).ok_or("missing library")?;
                        request.u32((bytes.len() + extra.len()) as u32).bytes(bytes).bytes(extra);
                    } else {
                        request.u32(0);
                    }
                }
                // After the four records; the runtime moves it behind the driver's accept record.
                if !dynamic.is_empty() {
                    request.u32(dynamic.len() as u32).bytes(&dynamic);
                }
                // A view or layered variant is compiled at its first draw, maybe after the app released these
                // libraries: it keeps this request's records (conn/amplify.rs).
                if amp_uses.id || amp_uses.layer {
                    amp_source = Some(amplify::Source {
                        desc: desc.clone(),
                        header: header.trim_end().to_owned(),
                        names: text[header.len()..].to_owned(),
                        state: state.clone(),
                        records: request.0[records..].to_vec(),
                    });
                }
            }
            if let Some(dir) = capture {
                if let Err(e) = self.capture_pipeline(&dir, id, &[("vert", vf), ("frag", ff)], header, Some(state), &dynamic) {
                    eprintln!("mtlvk: capture render {id:#x}: {e}");
                }
            }
        }
        let t0 = std::time::Instant::now();
        #[cfg(feature = "native-agx")]
        let result = self.device.native_render_pipeline_state(&desc, &request.0, sampler_ids);
        #[cfg(not(feature = "native-agx"))]
        let result = self.device.new_render_pipeline_state(&desc, sampler_ids);
        let p = match result {
            Ok(p) => p,
            Err(e) => {
                self.note_dynamic_refusal("RPS_NEW", id, &e);
                if !compile_runs_on() {
                    self.dump_failed(id, &[("vert", vf), ("frag", ff)], &format!("{e}\ncolors [{}] depth {df} stencil {sf} samples {samples}\n", formats.join(" ")));
                }
                return Err(format!("new_render_pipeline_state: {e}"));
            }
        };
        if self.log || KNOBS.log_passes {
            let name = |f: u64| self.func_src.get(&f).map(|(_, n)| n.clone()).unwrap_or_default();
            PIPE_NAMES.with(|m| m.borrow_mut().insert(id, name(ff)));
            // A fragment function that reads a colour attachment: the runtime notes it on every fetch, ordered within a
            // draw or not (the form the startup line names, and Metrics::split_draw_primitives / unordered_fetch_draws).
            let fetch = p.precision_notes().contains(&metal2vulkan::pipeline::PrecisionNote::UnorderedFetchWithinDraw);
            // Captures do not include the fragment's linked function names and library bundle.
            // Bind the pass log to the full request, including on an in-memory pipeline hit.
            let digest = if KNOBS.log_passes && !request.0.is_empty() {
                format!(" request-sha256={}", hex(&metal2vulkan_air::container::sha256(&request.0)))
            } else {
                String::new()
            };
            eprintln!(
                "mtlvk: render pipeline {id:#x} {}/{}: colors [{}] depth {df} stencil {sf} samples {samples} ({:.1} ms){}{digest}",
                name(vf),
                name(ff),
                formats.join(" "),
                t0.elapsed().as_secs_f64() * 1e3,
                if fetch { " framebuffer fetch" } else { "" }
            );
        }
        self.objs.insert(id, Obj::Rps(p));
        self.fragment_linked_made(id, frag_linked.table());
        self.tess.insert(id, tess);
        if amp_uses != amplify::Uses::default() {
            self.amp.uses.insert(id, amp_uses);
            if let Some(s) = amp_source {
                self.amp.sources.insert(id, s);
            }
        }
        Ok(())
    }

    fn dss_new(&mut self, id: u64, r: &mut Rd) -> Res<()> {
        let mut d = DepthStencilDescriptor::default();
        d.depth_compare_function = CompareFunction::try_from(r.u32()).map_err(err("depth compare"))?;
        d.depth_write_enabled = r.u32() != 0;
        let face = |r: &mut Rd| -> Res<StencilDescriptor> {
            let v: Vec<u32> = (0..8).map(|_| r.u32()).collect();
            let mut s = StencilDescriptor::default();
            if v[0] != 0 {
                s.stencil_compare_function = CompareFunction::try_from(v[1]).map_err(err("stencil compare"))?;
                s.stencil_failure_operation = StencilOperation::try_from(v[2]).map_err(err("stencil op"))?;
                s.depth_failure_operation = StencilOperation::try_from(v[3]).map_err(err("stencil op"))?;
                s.depth_stencil_pass_operation = StencilOperation::try_from(v[4]).map_err(err("stencil op"))?;
                s.read_mask = v[5];
                s.write_mask = v[6];
            }
            Ok(s)
        };
        d.front_face_stencil = face(r)?;
        d.back_face_stencil = face(r)?;
        let s = self.device.new_depth_stencil_state(&d);
        self.objs.insert(id, Obj::Dss(s));
        Ok(())
    }

    fn region(r: &mut Rd) -> Region {
        let (x, y, z, w, h, d) = (r.u64(), r.u64(), r.u64(), r.u64(), r.u64(), r.u64());
        Region { origin: origin3(x, y, z), size: origin3(w, h, d) }
    }

    /// Runs one blit on the helper queue and waits (CPU-side texture access to non-shared storage).
    fn helper_blit(&self, f: impl FnOnce(&mut BlitCommandEncoder) -> Result<(), metal2vulkan_runtime::Error>) -> Res<()> {
        let cb = self.helper.command_buffer().map_err(err("command buffer"))?;
        let mut enc = cb.blit_command_encoder().map_err(err("blit encoder"))?;
        let r = f(&mut enc).map_err(err("blit"));
        enc.end_encoding();
        r?;
        cb.commit().map_err(err("commit"))?;
        cb.wait_until_completed().map_err(err("wait"))?;
        Ok(())
    }

    fn tex_replace(&mut self, r: &mut Rd) -> Res<()> {
        if crate::hang::is_lost() { return Err("device lost".into()); }
        let id = r.u64();
        let region = Self::region(r);
        let (level, slice) = (r.u32(), r.u32());
        let (bpr, bpi, len) = (r.u64(), r.u64(), r.u64());
        let data = r.bytes(len as usize);
        self.mark(id);
        let t = self.tex(id)?.clone();
        tile::persistent(t.descriptor(), "replaceRegion")?;
        if let Some(dir) = &KNOBS.dump_replace {
            let n = format!("{}/{id:x}-f{}-{}x{}-bpr{bpr}-l{level}.raw", dir.to_string_lossy(), t.descriptor().pixel_format.as_raw(), region.size[0], region.size[1]);
            let _ = std::fs::write(n, data);
        }
        match t.replace_region(region, level, slice, HostBytes::from(data), bpr, bpi) {
            Ok(()) => Ok(()),
            Err(e) => {
                if self.log {
                    eprintln!("mtlvk: replace_region direct: {e}; staging");
                }
                let staging = own_buffer(&self.device, data.len() as u64)?;
                if let Some(c) = staging.contents() {
                    // SAFETY: the staging buffer holds data.len() bytes.
                    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), c.as_ptr(), data.len()) };
                }
                let bpi = if bpi == 0 { bpr * region.size[1] as u64 } else { bpi };
                let layout = BufferLayout { offset: 0, bytes_per_row: bpr, bytes_per_image: bpi };
                self.helper_blit(|enc| enc.copy_from_buffer(&staging, layout, region.size, &t, place(slice as u64, level as u64, region.origin)))
            }
        }
    }

    fn tex_getbytes(&mut self, r: &mut Rd) -> Res<Vec<u8>> {
        let id = r.u64();
        let region = Self::region(r);
        let (level, slice) = (r.u32(), r.u32());
        let (bpr, bpi, len) = (r.u64(), r.u64(), r.u64());
        let t = self.tex(id)?.clone();
        tile::persistent(t.descriptor(), "getBytes")?;
        // x86Sim: a host-written proxy holds its surface as of its last refresh, and the guest's CPU may have written
        // the surface since: getBytes reads what the surface holds now
        let root = *self.proxy_views.get(&id).unwrap_or(&id);
        if let Some(p) = self.proxies.get(&root).filter(|p| p.host_written && !self.proxy_keys.get(&root).is_some_and(|k| self.drawn.contains(k))) {
            // This upload bypasses the command buffer's change detection.
            p.refresh.invalidate();
            if let Some(m) = self.mirrors.get(&p.buf_id) {
                m.to_gpu();
            }
            let v = self.tex(root)?;
            let (w, h) = (v.descriptor().width, v.descriptor().height);
            let layout = BufferLayout { offset: p.offset, bytes_per_row: p.bpr, bytes_per_image: p.bpr * h as u64 };
            self.helper_blit(|e| e.copy_from_buffer(&p.buf, layout, [w, h, 1], v, place(0, 0, [0; 3])))?;
        }
        let mut out = vec![0u8; len as usize];
        match t.get_bytes(&mut out, bpr, bpi, region, level, slice) {
            Ok(()) => Ok(out),
            Err(e) => {
                if self.log {
                    eprintln!("mtlvk: get_bytes direct: {e}; staging");
                }
                let bpi = if bpi == 0 { bpr * region.size[1] as u64 } else { bpi };
                let staging = own_buffer(&self.device, len)?;
                let layout = BufferLayout { offset: 0, bytes_per_row: bpr, bytes_per_image: bpi };
                self.helper_blit(|enc| enc.copy_from_texture_to_buffer(&t, place(slice as u64, level as u64, region.origin), region.size, &staging, layout))?;
                let c = staging.contents().ok_or("staging has no contents")?;
                // SAFETY: len bytes of the staging buffer.
                out.copy_from_slice(unsafe { std::slice::from_raw_parts(c.as_ptr(), len as usize) });
                Ok(out)
            }
        }
    }

    /// Command buffer `cb`, which `commit` or `go_on` (conn/hold.rs) could not record to its end, fails with `why`.
    fn refused(&mut self, cb: u64, received: u64, why: &str) {
        if cfg!(feature = "native-agx") && !self.given_up {
            // Loud, not fatal: the kit's checks count these lines.
            eprintln!("mtlvk: NATIVE REFUSAL: native command buffer {cb:#x} refused: {why}");
        }
        if !self.given_up && !crate::hang::is_lost() && self.device.loss().is_none() {
            eprintln!("mtlvk: command buffer {cb:#x}: {why}");
        }
        // refused, it has no GPU times; a device's failed one has some, positive and in order, and so has this
        let (start, end) = (received as f64 / 1e9, mono_ns() as f64 / 1e9);
        (self.out)(EV_CB_DONE, 0, failed::event(cb, start, end, Some((self.failed_code, self.at_command, why))));
        // a lost device ends mtlvk here, with the status sent
        crate::hang::end_if_lost(Some((self.conn, cb)));
    }

    fn cb_commit(&mut self, queue: u64, id: u64, received: u64, r: &mut Rd) -> Res<()> {
        if crate::hang::is_lost() { return Err("device lost".into()); }
        let q = match self.objs.get(&queue) {
            Some(Obj::Queue(q)) => q.clone(),
            _ => return Err(format!("no queue {queue:#x}")),
        };
        let t_recv = std::time::Instant::now();
        let recv_mono = if *TIMING_CB { mono_ns() } else { 0 };
        let prof_cpu0 = if self.prof.is_some() { crate::prof::thread_cpu_ns() } else { 0 };
        self.touched.borrow_mut().clear();
        self.read_proxies.borrow_mut().clear();
        self.visibility.take();
        let count = r.u32();
        r.u32();
        if let Some(p) = self.prof.as_mut().filter(|_| *crate::prof::REPEATS) {
            p.repeats.cb(count, &r.b[r.at..]);
        }
        // GPU-encoded indirect command buffers and sparse mappings: where the work so far is committed and waited for
        let flush_at = self.icb_flush_points(&r.b[r.at..], count);
        let cb = q.command_buffer().map_err(err("command buffer"))?;
        let (sum, invalid_at, npass, dumps, points) = Default::default();
        let recording = Recording { q, cb, next: 0, count, flush_at, sum, invalid_at, npass, dumps, points, t_recv, recv_mono, prof_cpu0 };
        self.record(queue, id, received, r, recording)
    }

    /// Records a command buffer's commands from `next` on and commits it, or puts it aside in the middle (conn/hold.rs).
    fn record(&mut self, queue: u64, id: u64, received: u64, r: &mut Rd, recording: Recording) -> Res<()> {
        let Recording { q, mut cb, next, count, mut flush_at, mut sum, mut invalid_at, mut npass, mut dumps, mut points, t_recv, recv_mono, prof_cpu0 } = recording;
        let mut enc = Enc::None;
        // x86Sim: diagnostics, MTLVK_DUMP_PASSES=<dir>: every render pass's colour attachments are copied out
        // after the pass (in this command buffer) and written to <dir> when it completes (MTLVK_DUMP_MAX command
        // buffers with render passes, default 60)
        let dump_dir = KNOBS.dump_dir.as_deref();
        let mut dump_targets: Vec<(Texture, u64)> = Vec::new();
        // x86Sim modern-raster: the render encoder's rasterization rate map (C_RE_RATE_MAP), if any
        let mut rate = raster::Pass::default();
        let mut amp = amplify::Encoder::default();
        // what the current encoder's own commands set, put back after an indirect command buffer runs (icb.rs)
        // (only an encoder of a client that holds one can run one, and none is made during a commit)
        let mut shadow = icb::Shadow::default();
        let shadowed = !self.icbs.is_empty();
        for n in next..count {
            self.at_command = n;
            if !flush_at.is_empty() && flush_at.remove(&n) {
                enc.end()?;
                if let Some(part) = self.icb_flush(queue, &q, &mut cb, invalid_at, &mut points)? {
                    let recording = Recording { q, cb, next: n, count, flush_at, sum, invalid_at, npass, dumps, points, t_recv, recv_mono, prof_cpu0 };
                    self.hold(queue, id, received, part, recording, &r.b[r.at..]);
                    return Ok(());
                }
            }
            let (kind, size) = (r.u32(), r.u32());
            let body = r.bytes(size as usize);
            if r.short {
                return Err("truncated command".into());
            }
            self.summarize(&mut sum, kind, body);
            if let Some(p) = self.prof.as_mut() {
                p.kind(kind);
            }
            let mut c = Rd::new(body);
            if self.log {
                eprintln!("mtlvk: cb {id:#x}: command {kind} ({size} bytes)");
            }
            match kind {
                C_COPY_BB | C_COPY_BT | C_COPY_TB | C_COPY_TT | C_FILL | C_MIPMAPS => {
                    if !matches!(enc, Enc::Blit(_)) {
                        enc.end()?;
                        enc = Enc::Blit(Box::new(cb.blit_command_encoder().map_err(err("blit encoder"))?));
                    }
                    let Enc::Blit(enc) = &mut enc else { unreachable!() };
                    self.blit_command(enc, kind, &mut c)?;
                    if invalid_at.is_none() && enc.uses_invalid_resource() {
                        invalid_at = Some(n);
                    }
                }
                timestamp::C_TIMESTAMP => {
                    if !matches!(enc, Enc::Blit(_)) {
                        enc.end()?;
                        enc = Enc::Blit(Box::new(cb.blit_command_encoder().map_err(err("blit encoder"))?));
                    }
                    let Enc::Blit(enc) = &mut enc else { unreachable!() };
                    self.timestamp(enc, &mut c)?;
                }
                // barrierAfterQueueStages:beforeStages: in the encoder it came in; a blit encoder's opens the blit
                // encoder where none is (a Metal blit encoder has no begin of its own)
                C_QUEUE_BARRIER => {
                    let (after, before) = (Stages::from_bits(c.u64()), Stages::from_bits(c.u64()));
                    if KNOBS.log_passes {
                        eprintln!("mtlvk: queue barrier after stages {:#x}, before stages {:#x}", after.bits(), before.bits());
                    }
                    match &mut enc {
                        Enc::Compute(ce) => ce.barrier_after_queue_stages(after, before),
                        Enc::Render(re) => re.barrier_after_queue_stages(after, before),
                        Enc::Blit(be) => be.barrier_after_queue_stages(after, before),
                        Enc::Accel => return Err("queue barrier inside an acceleration structure encoder".into()),
                        Enc::None => {
                            let mut be = cb.blit_command_encoder().map_err(err("blit encoder"))?;
                            be.barrier_after_queue_stages(after, before);
                            enc = Enc::Blit(Box::new(be));
                        }
                    }
                }
                C_AS_BEGIN..=C_AS_END => self.accel_command(&cb, &mut enc, kind, &mut c)?,
                // x86Sim Metal 4 sparse: a mapping change, between encoders: the work so far was committed and waited
                // for (`flush_at`), the change is bound, and the command buffer goes on (conn/sparse.rs)
                C_SPARSE_TEXTURE | C_SPARSE_BUFFER => {
                    enc.end()?;
                    self.sparse_command(kind, &mut c).map_err(|e| format!("sparse command {kind}: {e}"))?;
                }
                C_CS_AS => {
                    let Enc::Compute(ce) = &mut enc else {
                        return Err("AS binding outside a compute encoder".into());
                    };
                    self.bind_accel(ce, &mut c)?;
                }
                C_CS_IFT => {
                    let Enc::Compute(ce) = &mut enc else {
                        return Err("intersection function table binding outside a compute encoder".into());
                    };
                    self.bind_ift(ce, &mut c)?;
                }
                C_CS_BEGIN => {
                    enc.end()?;
                    let t = c.u32();
                    if KNOBS.log_passes {
                        eprintln!("mtlvk: compute encoder, dispatch type {t} ({})", if t == 1 { "concurrent" } else { "serial" });
                    }
                    let dt = if t == 1 { DispatchType::Concurrent } else { DispatchType::Serial };
                    self.skip_draws.set(false);
                    self.no_pipeline.set(false);
                    shadow.begin();
                    let mut ce = cb.compute_command_encoder(dt).map_err(err("compute encoder"))?;
                    // x86Sim: Apple's simulator fetches a [[stage_in]] kernel's elements on an encoder that never
                    // set a stage-in region (origin 0, nothing clamped); the runtime wants one set
                    ce.set_stage_in_region(Region { origin: [0; 3], size: [0; 3] });
                    enc = Enc::Compute(Box::new(ce));
                }
                C_CS_END => {
                    if invalid_at.is_none() && matches!(&enc, Enc::Compute(ce) if ce.uses_invalid_resource()) {
                        invalid_at = Some(n);
                    }
                    enc.end()?;
                    // x86Sim: MTLVK_DUMP_PASSES also dumps the textures a compute encoder bound (every level)
                    if let Some(dir) = dump_dir.filter(|_| KNOBS.dump_compute && !dump_targets.is_empty() && DUMPED.load(std::sync::atomic::Ordering::Relaxed) < 400) {
                        let ts = std::mem::take(&mut dump_targets);
                        for (t, _) in ts {
                            for l in 0..t.descriptor().mipmap_level_count as u64 {
                                dump_targets.push((t.clone(), l));
                            }
                        }
                        self.dump_now(&cb, &mut dump_targets, &mut dumps, dir, id, npass, "cs")?;
                        npass += 1;
                    }
                    dump_targets.clear();
                }
                // Every compute encoder command (C_CS_END, matched above, ends one); a new one is numbered
                // after the last, so this range takes it (C_CS_STAGE_IN_REGION was left out of a list here
                // once, and every command buffer that set a stage-in region failed as "unknown command 23").
                C_CS_PIPELINE..=C_CS_LAST | C_CS_VFT | C_CS_STAGE_IN_REGION_INDIRECT | C_CS_IMAGEBLOCK => {
                    if KNOBS.dump_compute {
                        self.dump_compute_command(id, kind, body, &mut dump_targets);
                    }
                    let Enc::Compute(ce) = &mut enc else {
                        return Err(format!("compute command {kind} outside a compute encoder"));
                    };
                    self.compute_command(ce, kind, &mut c).map_err(|e| format!("compute command {kind}: {e}"))?;
                    if shadowed {
                        shadow.compute(kind, body);
                    }
                }
                C_CS_EXECUTE_ICB | C_CS_EXECUTE_ICB_INDIRECT => {
                    let Enc::Compute(ce) = &mut enc else {
                        return Err(format!("compute command {kind} outside a compute encoder"));
                    };
                    self.icb_execute_compute(ce, &shadow, kind, &mut c).map_err(|e| format!("compute command {kind}: {e}"))?;
                }
                C_VISIBILITY_BUFFER => {
                    enc.end()?;
                    self.visibility_buffer(&mut c)?;
                }
                C_RE_VISIBILITY => {
                    let Enc::Render(re) = &mut enc else {
                        return Err(format!("render command {kind} outside a render encoder"));
                    };
                    self.visibility_mode(re, &mut c)?;
                }
                C_RENDER_PASS | C_RENDER_PASS_TILE => {
                    enc.end()?;
                    let mut pass = self.pass(&mut c)?;
                    self.visibility_begin(&mut pass);
                    let native = cfg!(all(unix, feature = "native-agx"));
                    let memory = crate::offers::tile_memory(&self.device);
                    let open = tile::open_tile(&pass, tile::pass_sample_length(body), memory, &r.b[r.at..], count - n - 1);
                    if native && tile::older_client(body, &open) {
                        static SAID: std::sync::Once = std::sync::Once::new();
                        SAID.call_once(|| eprintln!("mtlvk: a pass with {} samples a pixel uses its tiles, and libsimshim named no size for them: it is probably older than this mtlvk. {}x{} is used, and a tile function can miss pixels if the pass's imageblockSampleLength is larger than its colours (said once)", open.samples, open.size[0], open.size[1]));
                    }
                    let tiles = if kind == C_RENDER_PASS_TILE {
                        let block = tile::pass_block(&r.b[r.at..], count - n - 1, |id| match self.objs.get(&id) {
                            Some(Obj::Rps(p)) => p.native_imageblock(),
                            _ => 0,
                        });
                        let colors = tile::color_bytes(&pass);
                        Some(tile::pass_requirements(body, native, colors, block, &open)?)
                    } else {
                        (native && open.needed).then_some(tile::TilePass { size: open.size, block: 0, threadgroup: 0 })
                    };
                    amp = amplify::Encoder::begin(pass.render_target_array_length);
                    mesh::begin(amp.layered);
                    let resolves = pass.color_attachments.iter().any(|a| a.resolve_texture.is_some());
                    let wanted =
                        KNOBS.dump_ids.as_ref().is_none_or(|ids| LAST_PASS_IDS.with(|v| v.borrow().iter().any(|t| ids.contains(t)))) && (!KNOBS.dump_resolves || resolves) && KNOBS.dump_started();
                    if dump_dir.is_some() && wanted {
                        dump_targets = pass
                            .color_attachments
                            .iter()
                            .filter_map(|a| match &a.resolve_texture {
                                Some(r) => Some((r.clone(), a.resolve_level as u64)),
                                None => a.texture.clone().map(|t| (t, a.level as u64)),
                            })
                            .collect();
                    }
                    self.skip_draws.set(false);
                    self.no_pipeline.set(false);
                    rate = raster::Pass::default();
                    shadow.begin();
                    SKIP_PASS_RESOLVES.with(|c| c.set(resolves));
                    SKIP_PASS.with(|c| c.set(KNOBS.skip_resolve_draws && resolves));
                    let encoder = match tiles {
                        None => cb.render_command_encoder(&pass),
                        #[cfg(all(unix, feature = "native-agx"))]
                        Some(tile::TilePass { size, block, threadgroup }) => {
                            // An index for each 16 bytes of the imageblock (metal2vulkan's pass::block_slots).
                            let indices = (0..block.div_ceil(16)).map(|_| tile::imageblock_index(&cb)).collect::<Res<Vec<_>>>()?;
                            if block != 0 && threadgroup == 0 {
                                cb.native_imageblock_encoder(&self.device, &pass, size[0], block, &indices)
                            } else {
                                cb.native_tile_pass_encoder(&self.device, &pass, size, (block, &indices), threadgroup)
                            }
                        }
                        #[cfg(not(all(unix, feature = "native-agx")))]
                        Some(_) => return Err("REFUSED: native imageblock render pass".into()),
                    };
                    enc = Enc::Render(Box::new(encoder.map_err(err("render encoder"))?));
                }
                C_RE_END => {
                    if invalid_at.is_none() && matches!(&enc, Enc::Render(re) if re.uses_invalid_resource()) {
                        invalid_at = Some(n);
                    }
                    enc.end()?;
                    SAMPLED_MATCH.with(|c| c.set(false));
                    let sampled: Vec<(Texture, u64)> = SAMPLED.with(|v| v.borrow_mut().drain(..).collect());
                    if !sampled.is_empty() && dump_dir.is_some() && KNOBS.dump_started() {
                        dump_targets.extend(sampled);
                    }
                    if let Some(dir) = dump_dir {
                        if DUMPED.load(std::sync::atomic::Ordering::Relaxed) < KNOBS.dump_max && !dump_targets.is_empty() {
                            self.dump_now(&cb, &mut dump_targets, &mut dumps, dir, id, npass, "p")?;
                        }
                        npass += 1;
                    }
                }
                // Every render encoder command (C_RE_END, matched above, ends one), as the compute range.
                // and the Metal 4 lane's render barrier (C_RE_BARRIER)
                C_RE_PIPELINE..=C_RE_LAST | C_RE_VFT | C_RE_BARRIER if rate.active() => {
                    let Enc::Render(re) = &mut enc else {
                        return Err(format!("render command {kind} outside a render encoder"));
                    };
                    rate.command(self, re, kind, body).map_err(|e| format!("render command {kind}: {e}"))?;
                    if shadowed {
                        shadow.render(kind, body);
                    }
                    if kind == C_RE_PIPELINE {
                        self.amp_pipeline(re, &mut amp, Rd::new(body).u64())?;
                    }
                }
                C_RE_PIPELINE..=C_RE_LAST | C_RE_VFT | C_RE_BARRIER => {
                    let Enc::Render(re) = &mut enc else {
                        return Err(format!("render command {kind} outside a render encoder"));
                    };
                    // x86Sim modern-raster: amplified draws replay per view (amplify.rs)
                    if !self.amp_command(re, &amp, kind, body).map_err(|e| format!("render command {kind}: {e}"))? {
                        self.render_command(re, kind, &mut c).map_err(|e| format!("render command {kind}: {e}"))?;
                    }
                    if shadowed {
                        shadow.render(kind, body);
                    }
                    if kind == C_RE_PIPELINE {
                        self.amp_pipeline(re, &mut amp, Rd::new(body).u64())?;
                    }
                }
                C_RE_EXECUTE_ICB | C_RE_EXECUTE_ICB_INDIRECT => {
                    let Enc::Render(re) = &mut enc else {
                        return Err(format!("render command {kind} outside a render encoder"));
                    };
                    // x86Sim modern-raster: an indirect command buffer's draws are not replayed per view or zone
                    if amp.count > 1 || rate.active() {
                        return Err("REFUSED: indirect command buffer under vertex amplification or a rate map".into());
                    }
                    self.icb_execute_render(re, &shadow, kind, &mut c).map_err(|e| format!("render command {kind}: {e}"))?;
                }
                // a blit encoder's reset / copy of indirect commands: applied in command order, no GPU work
                C_ICB_BLIT_RESET | C_ICB_BLIT_COPY => {
                    if !matches!(enc, Enc::Blit(_)) {
                        enc.end()?;
                        enc = Enc::Blit(Box::new(cb.blit_command_encoder().map_err(err("blit encoder"))?));
                    }
                    self.icb_blit(kind, &mut c).map_err(|e| format!("blit command {kind}: {e}"))?;
                }
                C_RE_MESH_FIRST..=C_RE_MESH_LAST => {
                    let Enc::Render(re) = &mut enc else {
                        return Err(format!("render command {kind} outside a render encoder"));
                    };
                    let run = |re: &mut RenderCommandEncoder| {
                        self.mesh_command(re, kind, &mut Rd::new(body)).map_err(|e| format!("render command {kind}: {e}"))
                    };
                    // x86Sim modern-raster: a draw is replayed per zone (raster.rs) or view (amplify.rs)
                    if !amplify::is_mesh_draw(kind) {
                        run(re)?;
                    } else if rate.active() {
                        rate.draw(re, run)?;
                    } else {
                        for view in 0..self.amp_views(&amp)? {
                            if view > 0 {
                                amplify::once(re)?;
                            }
                            run(re)?;
                        }
                    }
                }
                // a render encoder call of the simulator client that is not carried (metalhostd's mesh stream):
                // the command buffer fails with it, none of its work runs
                C_RE_REFUSE => {
                    let n = c.u32() as usize;
                    return Err(format!("REFUSED: {}", String::from_utf8_lossy(c.bytes(n))));
                }
                amplify::C_RE_AMPLIFY => {
                    if !matches!(enc, Enc::Render(_)) {
                        return Err("REFUSED: vertex amplification outside a render encoder".into());
                    }
                    amp.set(&mut c)?;
                    // one view is what every pass draws
                    if rate.active() && amp.count > 1 {
                        return Err("REFUSED: vertex amplification in a rate-mapped pass".into());
                    }
                }
                // x86Sim modern-raster: the pass just begun rasterizes through a rate map (raster.rs)
                raster::C_RE_RATE_MAP => {
                    if !matches!(enc, Enc::Render(_)) || rate.active() {
                        return Err("rate map outside the start of a render encoder".into());
                    }
                    rate.set(self.rate_map(c.u64())?);
                }
                C_SIGNAL | C_WAIT => {
                    enc.end()?;
                    let (e, v) = (c.u64(), c.u64());
                    let ev = self.event(e)?;
                    let does = if kind == C_SIGNAL { flow::Does::Signal } else { flow::Does::Wait };
                    points.push(hold::Point { id: e, event: ev.clone(), value: v, does });
                    if kind == C_SIGNAL {
                        cb.encode_signal_event(ev.as_event(), v).map_err(err("signal"))?;
                    } else {
                        match c.rest().first_chunk().map(|t| u64::from_le_bytes(*t)) {
                            Some(ns) if ns != 0 => cb.encode_wait_for_event_within(ev.as_event(), v, std::time::Duration::from_nanos(ns)),
                            _ => cb.encode_wait_for_event(ev.as_event(), v),
                        }
                        .map_err(err("wait"))?;
                    }
                }
                // x86Sim: what the command buffer reaches without naming it (anywhere in it: the mirrors are copied
                // once, around the whole command buffer). Sent only to an mtlvk whose HELLO offered FEATURE_TOUCH.
                C_TOUCH => {
                    let n = c.u32();
                    c.u32();
                    for _ in 0..n {
                        self.touch(c.u64());
                    }
                    if c.short {
                        return Err("truncated touch list".into());
                    }
                }
                // x86Sim: binds with an attribute stride (conn/stride.rs)
                C_CS_BUFFER_STRIDE..=C_CS_BYTES_STRIDE => {
                    let Enc::Compute(ce) = &mut enc else {
                        return Err(format!("compute command {kind} outside a compute encoder"));
                    };
                    let (k, b) = self.compute_stride(ce, kind, &mut c).map_err(|e| format!("compute command {kind}: {e}"))?;
                    if shadowed {
                        shadow.compute(k, &b);
                        shadow.compute_stride(kind, body);
                    }
                }
                C_RE_BUFFER_STRIDE..=C_RE_BYTES_STRIDE => {
                    let Enc::Render(re) = &mut enc else {
                        return Err(format!("render command {kind} outside a render encoder"));
                    };
                    let (k, b) = self.render_stride(re, kind, &mut c).map_err(|e| format!("render command {kind}: {e}"))?;
                    if shadowed {
                        shadow.render(k, &b);
                    }
                }
                // x86Sim pipes: the tile stage (a native build's tile dispatch) and object threadgroup memory
                // (conn/tile.rs)
                C_RE_DISPATCH_TILE | C_RE_TGMEM => {
                    let Enc::Render(re) = &mut enc else {
                        return Err(format!("render command {kind} outside a render encoder"));
                    };
                    // x86Sim modern-raster: a tile dispatch is not replayed per view or zone
                    if kind == C_RE_DISPATCH_TILE && (amp.count > 1 || rate.active()) {
                        return Err("REFUSED: dispatchThreadsPerTile under vertex amplification or a rate map".into());
                    }
                    self.tile_command(re, kind, &mut c)?;
                }
                k => return Err(format!("unknown command {k}")),
            }
        }
        self.at_command = failed::NO_COMMAND;
        enc.end()?;
        let t_recorded = std::time::Instant::now();
        let written = std::mem::take(&mut *self.written.borrow_mut());
        let mut copied_back: Vec<u64> = Vec::new();
        let mut copies: Vec<CopiedBack> = Vec::new();
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        // the surfaces a texture of this connection samples out of VRAM: only their writers matter below
        let sampled: std::collections::HashSet<(u64, u64)> =
            self.proxies.values().filter(|p| p.host_written).filter_map(|p| self.buf_keys.get(&p.buf_id)).map(|k| (k.0, k.1)).collect();
        for id in self.touched.borrow().iter().filter(|_| !sampled.is_empty()) {
            if let (Some(&(dev, ino, at)), Some(Obj::Buf(b))) = (self.buf_keys.get(id), self.objs.get(id)) {
                if sampled.contains(&(dev, ino)) {
                    copies.push(CopiedBack { memfd: (dev, ino), span: at..at + b.length(), buf: b.clone(), at, done: done.clone(), behind: (0, 0), told: Cell::new(false) });
                }
            }
        }
        if !written.is_empty() {
            sum.proxy_copies = written.len();
            let mut be = cb.blit_command_encoder().map_err(err("blit encoder"))?;
            let mut r = Ok(());
            for id in written {
                if let (Some(p), Ok(v)) = (self.proxies.get(&id), self.tex(id)) {
                    copied_back.push(p.buf_id);
                    let (w, h) = (v.descriptor().width, v.descriptor().height);
                    let layout = BufferLayout { offset: p.offset, bytes_per_row: p.bpr, bytes_per_image: p.bpr * h as u64 };
                    r = r.and(be.copy_from_texture_to_buffer(v, place(0, 0, [0; 3]), [w, h, 1], &p.buf, layout).map_err(err("copy back")));
                    if let Some(&(dev, ino, at)) = self.buf_keys.get(&p.buf_id).filter(|k| sampled.contains(&(k.0, k.1))) {
                        let start = at + p.offset;
                        copies.push(CopiedBack { memfd: (dev, ino), span: start..start + p.bpr * h as u64, buf: p.buf.clone(), at, done: done.clone(), behind: (0, 0), told: Cell::new(false) });
                    }
                }
            }
            be.end_encoding();
            r?;
        }
        // x86Sim: a host-written surface the commands read is refreshed into its VRAM texture when its bytes changed
        // since the last refresh (the runtime's copy form copied every such texture in before every submission)
        let t_up = std::time::Instant::now();
        let mut refresh: Vec<u64> = Vec::new();
        // The same surface written by a command buffer not complete yet, through a texture of another format (which has a
        // VRAM texture of its own) or in place: its bytes come after that command buffer, on the GPU, whatever they hash
        // to now.
        self.copied.retain(CopiedBack::pending);
        let mut behind: Vec<(u64, Buffer, u64)> = Vec::new();
        let mut unchanged = 0u32;
        let read = std::mem::take(&mut *self.read_proxies.borrow_mut());
        let mut seen = std::collections::HashSet::new();
        for id in read {
            let (Some(p), Ok(v)) = (self.proxies.get(&id), self.tex(id)) else { continue };
            if self.proxy_keys.get(&id).is_some_and(|k| self.drawn.contains(k) || !seen.insert(*k)) {
                continue;
            }
            let (base, len) = match self.mirrors.get(&p.buf_id) {
                Some(m) => (m.ptr as *const u8, m.len),
                None => match p.buf.contents() {
                    Some(c) => (c.as_ptr() as *const u8, p.buf.length() as usize),
                    None => continue,
                },
            };
            let span = (p.bpr * v.descriptor().height as u64) as usize;
            let (Some(start), Some(end)) = (len.checked_sub(p.offset as usize), (p.offset as usize).checked_add(span)) else { continue };
            if end > len || start == 0 {
                continue;
            }
            if let Some(&(dev, ino, at)) = self.buf_keys.get(&p.buf_id) {
                let plane = at + p.offset..at + p.offset + span as u64;
                let writers: Vec<&CopiedBack> = self.copied.iter().filter(|c| c.reaches((dev, ino), &plane)).collect();
                // The runtime orders two command buffers by the memory both name, and each import of the surface is memory
                // of its own to it. So the copy reads the buffer the plane is written through. Where the plane is written
                // through several, or through one that holds only a part of it, nothing orders one copy behind them all:
                // wait for them (rare), and the hash says what they left.
                let one = writers.last().filter(|c| c.holds(&plane) && writers.iter().all(|o| o.buf.block() == c.buf.block()));
                let until = std::time::Instant::now() + std::time::Duration::from_millis(250);
                let late = one.is_none() && !writers.iter().all(|c| c.finish(until, &self.flow));
                // once for each writer: one that stands at an event is met by every frame until its signal
                if late && writers.iter().filter(|c| c.pending() && !c.told.replace(true)).count() > 0 {
                    eprintln!("mtlvk: surface sampled by {id:#x} is still written after 250 ms, or its writer waits for an event: refreshed now, perhaps too early");
                }
                if let Some(c) = one {
                    behind.push((id, c.buf.clone(), plane.start - c.at));
                    p.refresh.invalidate();
                    continue;
                }
                if late {
                    behind.push((id, p.buf.clone(), p.offset));
                    p.refresh.invalidate();
                    continue;
                }
            }
            if p.refresh.changed(|| {
                // SAFETY: the plane's bytes, inside the guest's live mapping of the surface.
                bytes_hash(unsafe { std::slice::from_raw_parts(base.add(p.offset as usize), span) })
            }) {
                self.touched.borrow_mut().insert(p.buf_id);
                refresh.push(id);
            } else {
                unchanged += 1;
            }
        }
        let touched = std::mem::take(&mut *self.touched.borrow_mut());
        // every mirror for an older client or MTLVK_MIRROR_ALL=1 (both ways), else those the command buffer reaches
        let mirrors: Vec<Mirror> = if self.mirror_all() {
            self.mirrors.values().cloned().collect()
        } else {
            touched.iter().filter_map(|id| self.mirrors.get(id).cloned()).collect()
        };
        for m in &mirrors {
            m.to_gpu();
        }
        // All mirrors are uploaded now. Submit the surface refreshes together and wait
        // once before committing the commands that sample them.
        if !refresh.is_empty() {
            let result = self.helper_blit(|enc| {
                for id in &refresh {
                    let (Some(p), Ok(v)) = (self.proxies.get(id), self.tex(*id)) else { continue };
                    let (w, h) = (v.descriptor().width, v.descriptor().height);
                    let layout = BufferLayout { offset: p.offset, bytes_per_row: p.bpr, bytes_per_image: p.bpr * h as u64 };
                    enc.copy_from_buffer(&p.buf, layout, [w, h, 1], v, place(0, 0, [0; 3]))?;
                }
                Ok(())
            });
            if let Err(e) = result {
                // Never cache a failed upload or sample the previous contents.
                for id in &refresh {
                    if let Some(p) = self.proxies.get(id) {
                        p.refresh.invalidate();
                    }
                }
                return Err(format!("refresh from surfaces failed for textures {refresh:#x?} ({e})"));
            }
        }
        if !behind.is_empty() {
            // On the app's queue, committed before its command buffer and after the one that writes the surface: no wait here.
            let up = q.command_buffer().map_err(err("command buffer"))?;
            let mut be = up.blit_command_encoder().map_err(err("blit encoder"))?;
            let mut r = Ok(());
            for (id, from, offset) in &behind {
                let (Some(p), Ok(v)) = (self.proxies.get(id), self.tex(*id)) else { continue };
                let (w, h) = (v.descriptor().width, v.descriptor().height);
                let layout = BufferLayout { offset: *offset, bytes_per_row: p.bpr, bytes_per_image: p.bpr * h as u64 };
                r = r.and(be.copy_from_buffer(from, layout, [w, h, 1], v, place(0, 0, [0; 3])).map_err(err("refresh behind a copy back")));
            }
            be.end_encoding();
            r?;
            up.commit().map_err(err("commit"))?;
        }
        let up_mb = mirrors.iter().map(|m| m.len).sum::<usize>() as f64 / 1048576.0;
        let up_ms = t_up.elapsed().as_secs_f64() * 1000.0;
        let down: std::collections::HashSet<u64> = touched.iter().chain(copied_back.iter()).copied().collect();
        let mirrors_down: Vec<Mirror> = if self.mirror_all() { mirrors.clone() } else { down.iter().filter_map(|id| self.mirrors.get(id).cloned()).collect() };
        let down_mb = mirrors_down.iter().map(|m| m.len).sum::<usize>() as f64 / 1048576.0;
        if !dumps.is_empty() {
            DUMPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let desc = TIMING_CB.then(|| {
            let largest = sum.targets.iter().max_by_key(|t| t.0 as u64 * t.1 as u64).map(|t| format!("{}x{}", t.0, t.1)).unwrap_or_default();
            let mut big: Vec<String> = touched
                .iter()
                .filter_map(|id| self.mirrors.get(id).map(|m| (id, m.len)))
                .filter(|&(_, len)| len >= 1 << 20)
                .map(|(id, len)| {
                    let textures = self.over.iter().filter(|(_, b)| *b == id).count();
                    format!("{id:#x}:{:.1}MB/{textures}tex", len as f64 / 1048576.0)
                })
                .collect();
            big.sort();
            format!(
                "{} pass(es) [largest {largest}] {} draw(s) {} dispatch(es) {} blit(s) {} proxy copy(ies); surfaces refreshed {} unchanged {unchanged}; big mirrors touched [{}]{}",
                sum.passes,
                sum.draws,
                sum.dispatches,
                sum.blits,
                sum.proxy_copies,
                refresh.len() + behind.len(),
                big.join(" "),
                if self.mirror_all() { " (every mirror copied)" } else { "" }
            )
        });
        let tc_mono = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let tc_mono2 = tc_mono.clone();
        let out = self.out.clone();
        let t_commit = std::sync::Arc::new(std::sync::OnceLock::<std::time::Instant>::new());
        let t_commit2 = t_commit.clone();
        let token = std::sync::Arc::new(std::sync::OnceLock::<u64>::new());
        let token2 = token.clone();
        let conn = self.conn;
        let draws = sum.draws + sum.indirect_draws;
        let prof_on = self.prof.is_some();
        let screen = sum.targets.iter().any(|t| t.0 as u64 * t.1 as u64 >= crate::prof::SCREEN_PIXELS);
        if let Some(p) = self.prof.as_mut() {
            p.cb = crate::prof::Cb {
                commands: count as u64,
                draws: draws as u64,
                dispatches: (sum.dispatches + sum.indirect_dispatches) as u64,
                passes: sum.passes as u64,
                blits: sum.blits as u64,
                screen,
                record_ns: (t_recorded - t_recv).as_nanos() as u64,
                finish_ns: t_recorded.elapsed().as_nanos() as u64,
                ..Default::default()
            };
        }
        let dispatches = sum.dispatches + sum.indirect_dispatches;
        let signals = (!points.is_empty()).then(|| (self.flow.clone(), self.flow.begin(queue, points)));
        let never = signals.clone();
        cb.add_completed_handler(move |cb: &CommandBuffer| {
            if let Some((flow, token)) = &signals {
                flow.done(*token);
            }
            if let Some(&t) = token2.get() {
                crate::hang::done(t, matches!(cb.status(), CommandBufferStatus::Completed), cb.error());
            }
            if *TIMING {
                let now = std::time::Instant::now();
                let tc = *t_commit2.get().unwrap_or(&now);
                let gpu = cb.gpu_end_time().saturating_sub(cb.gpu_start_time()) as f64 / 1e6;
                timing_add((tc - t_recv).as_secs_f64() * 1000.0, (now - tc).as_secs_f64() * 1000.0, gpu);
            }
            for (name, b) in &dumps {
                if let Some(c) = b.contents() {
                    // SAFETY: the buffer's own length.
                    let _ = std::fs::write(name, unsafe { std::slice::from_raw_parts(c.as_ptr(), b.length() as usize) });
                }
            }
            let t_down = std::time::Instant::now();
            for m in &mirrors_down {
                m.to_host();
            }
            done.store(true, std::sync::atomic::Ordering::Release);
            let down_ms = t_down.elapsed().as_secs_f64() * 1000.0;
            if *TIMING {
                mirror_timing_add(up_mb, up_ms, down_mb, down_ms);
            }
            if let Some(desc) = &desc {
                let (tc, gs, ge, now) = (tc_mono2.load(std::sync::atomic::Ordering::Relaxed), cb.gpu_start_time(), cb.gpu_end_time(), mono_ns());
                let ms = |a: u64, b: u64| (b as f64 - a as f64) / 1e6;
                eprintln!(
                    "mtlvk cb {id:#x}: at {recv_mono} {tc} {gs} {ge} {now} | encode {:.1} | commit->gpu start {:.1} | gpu {:.1} | gpu end->done {:.1} | mirrors up {:.1} MB {:.1} ms down {:.1} MB {:.1} ms | {desc}",
                    (t_commit2.get().map(|t| (*t - t_recv).as_secs_f64()).unwrap_or(0.0)) * 1000.0,
                    ms(tc, gs),
                    ms(gs, ge),
                    ms(ge, now),
                    up_mb,
                    up_ms,
                    down_mb,
                    down_ms
                );
            }
            let ok = matches!(cb.status(), CommandBufferStatus::Completed);
            if cfg!(feature = "native-agx") {
                // neither a wait for an event that gave up, the app's own limit, nor a command buffer dropped with its app
                // (QUEUE_ABANDON) is a refusal: the harnesses count these lines
                use metal2vulkan_runtime::CommandBufferError::{NotRun, WaitTimeout};
                if !ok && !matches!(cb.error(), Some(WaitTimeout | NotRun)) {
                    eprintln!("mtlvk: NATIVE REFUSAL: native command buffer {id:#x} failed on GPU");
                }
                if KNOBS.log_passes {
                    eprintln!("mtlvk: native completed {id:#x} draws {draws} dispatches {dispatches} conn {conn}");
                }
            }
            let why = (!ok).then(|| failed::on_gpu(cb.error(), invalid_at));
            let event = failed::event(id, cb.gpu_start_time() as f64 / 1e9, cb.gpu_end_time() as f64 / 1e9, why);
            let event_len = event.len();
            out(EV_CB_DONE, 0, event);
            if prof_on {
                crate::prof::completed(conn, tc_mono2.load(std::sync::atomic::Ordering::Relaxed), cb.gpu_end_time().saturating_sub(cb.gpu_start_time()), screen, event_len);
            }
            crate::startup::mark(crate::startup::Mark::Done);
            if !ok {
                // after its status went to the client: a lost device ends mtlvk, never runs on with draws skipped
                crate::hang::failed(conn, id, cb.error());
            }
        })
        .map_err(err("completed handler"))?;
        let _ = t_commit.set(std::time::Instant::now());
        tc_mono.store(mono_ns(), std::sync::atomic::Ordering::Relaxed);
        // noted before the commit: the completed handler can run before commit() returns
        if cfg!(feature = "native-agx") && KNOBS.log_passes {
            eprintln!("mtlvk: native submitting {id:#x} draws {draws} dispatches {dispatches} conn {conn}");
        }
        let t = crate::hang::committed(self.conn, id, sum);
        let _ = token.set(t);
        // a commit that fails runs no handler: its entry goes now
        let t_commit_call = std::time::Instant::now();
        cb.commit()
            .inspect_err(|_| {
                crate::hang::done(t, false, None);
                if let Some((flow, token)) = &never {
                    flow.done(*token);
                }
            })
            .map_err(err("commit"))?;
        // only now: one that is never committed would stay pending for good
        copies.iter_mut().for_each(|c| c.behind = (queue, self.flow.last()));
        self.copied.append(&mut copies);
        if let Some(p) = self.prof.as_mut() {
            p.cb.commit_ns = t_commit_call.elapsed().as_nanos() as u64;
            p.cb.cpu_ns = crate::prof::thread_cpu_ns() - prof_cpu0;
        }
        Ok(())
    }

    /// x86Sim (issue #37): what one command adds to its command buffer's summary (`crate::hang`), read from the
    /// command's own bytes, apart from its decoding.
    fn summarize(&self, sum: &mut crate::hang::Summary, kind: u32, body: &[u8]) {
        let mut c = Rd::new(body);
        match kind {
            C_COPY_BB | C_COPY_BT | C_COPY_TB | C_COPY_TT | C_FILL | C_MIPMAPS | timestamp::C_TIMESTAMP => sum.blits += 1,
            C_RENDER_PASS | C_RENDER_PASS_TILE => {
                sum.passes += 1;
                if sum.targets.len() < 6 {
                    // the first colour attachment named, or the depth one (MAX_COLOR + 1 records of 9 words + 4 f64)
                    let rec = 8 + 6 * 4 + 4 * 8 + 8 + 4 + 4;
                    let ids = (0..=MAX_COLOR).filter_map(|i| body.get(i * rec..i * rec + 8)).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
                    if let Some(t) = ids.filter(|&t| t != 0).find_map(|t| self.tex(t).ok()) {
                        let d = t.descriptor();
                        sum.targets.push((d.width, d.height));
                    }
                }
            }
            C_SIGNAL | C_WAIT => {
                let (e, v) = (c.u64(), c.u64());
                if kind == C_SIGNAL {
                    sum.signals.push((e, v));
                } else if let Ok(ev) = self.event(e) {
                    sum.waits.push((e, ev.clone(), v));
                }
            }
            C_RE_PIPELINE => {
                let id = c.u64();
                sum.pipeline(self.pso_names.get(&id).map(String::as_str));
            }
            C_CS_PIPELINE => {
                let id = c.u64();
                sum.kernel(self.pso_names.get(&id).map(String::as_str));
            }
            C_CS_DISPATCH => {
                let (k, _) = (c.u32(), c.u32());
                let (g, t) = ([c.u64(), c.u64(), c.u64()], [c.u64(), c.u64(), c.u64()]);
                let n = g.iter().product::<u64>().saturating_mul(if k == 0 { 1 } else { t.iter().product() });
                sum.dispatches += 1;
                sum.max_threads = sum.max_threads.max(n);
            }
            C_CS_DISPATCH_INDIRECT => sum.indirect_dispatches += 1,
            C_RE_DRAW => {
                let (_, _, count, inst) = (c.u32(), c.u32(), c.u32(), c.u32());
                sum.draws += 1;
                sum.max_draw = sum.max_draw.max(count as u64 * inst.max(1) as u64);
            }
            C_RE_DRAW_INDEXED => {
                let (_, count, _, inst) = (c.u32(), c.u32(), c.u32(), c.u32());
                sum.draws += 1;
                sum.max_draw = sum.max_draw.max(count as u64 * inst.max(1) as u64);
            }
            C_RE_DRAW_INDIRECT | C_RE_DRAW_INDEXED_INDIRECT => sum.indirect_draws += 1,
            _ => {}
        }
    }

    /// x86Sim: MTLVK_DUMP_PASSES: log a compute command's buffer bindings, bytes and dispatches, and collect its
    /// textures for the dump at C_CS_END.
    fn dump_compute_command(&self, id: u64, kind: u32, body: &[u8], dump_targets: &mut Vec<(Texture, u64)>) {
        let mut c = Rd::new(body);
        match kind {
            C_CS_DISPATCH => {
                let (k, _) = (c.u32(), c.u32());
                let g = [c.u64(), c.u64(), c.u64(), c.u64(), c.u64(), c.u64()];
                eprintln!("mtlvk: cb {id:#x} dispatch kind {k} {g:?}");
            }
            C_CS_BUFFER | C_CS_BUFFER_OFFSET => {
                let b = if kind == C_CS_BUFFER { c.u64() } else { 0 };
                let (off, index) = (c.u64(), c.u32());
                let mut head = String::new();
                if let Ok(buf) = self.buf(b) {
                    if let (Some(p), true) = (buf.contents(), off < buf.length()) {
                        let n = (buf.length() - off).min(64) as usize;
                        // SAFETY: within the buffer.
                        let bytes = unsafe { std::slice::from_raw_parts(p.as_ptr().add(off as usize), n) };
                        let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
                        head = format!("len {} {words:?}", buf.length());
                    }
                }
                eprintln!("mtlvk: cb {id:#x} compute buffer [{index}] {b:#x} +{off} {head}");
            }
            C_CS_BYTES => {
                let (index, len) = (c.u32(), c.u32());
                let words: Vec<u32> = c
                    .bytes(len as usize)
                    .chunks(4)
                    .map(|w| {
                        let mut a = [0u8; 4];
                        a[..w.len()].copy_from_slice(w);
                        u32::from_le_bytes(a)
                    })
                    .collect();
                eprintln!("mtlvk: cb {id:#x} compute bytes [{index}]: {words:?}");
            }
            C_CS_TEXTURE => {
                if let Ok(t) = self.tex(c.u64()) {
                    dump_targets.push((t.clone(), 0));
                }
            }
            _ => {}
        }
    }

    /// x86Sim: MTLVK_DUMP_PASSES: copy `targets` (texture, level) into new buffers at this point of `cb`.
    #[allow(clippy::too_many_arguments)]
    fn dump_now(&self, cb: &CommandBuffer, targets: &mut Vec<(Texture, u64)>, dumps: &mut Vec<(String, Buffer)>, dir: &str, id: u64, npass: u32, tag: &str) -> Res<()> {
        let n = DUMPED.load(std::sync::atomic::Ordering::Relaxed);
        let mut be = cb.blit_command_encoder().map_err(err("blit encoder"))?;
        for (i, (t, level)) in targets.drain(..).enumerate() {
            let td = *t.descriptor();
            let bpp = match td.pixel_format.as_raw() {
                10 | 13 => 1,
                30 | 25 => 2,
                65 | 70 | 71 | 80 | 81 | 90 | 92 | 93 | 94 | 53 | 54 | 55 => 4,
                105 | 115 => 8,
                125 => 16,
                _ => 0,
            };
            if bpp == 0 || td.sample_count > 1 {
                continue;
            }
            let (w, h) = ((td.width as u64 >> level).max(1), (td.height as u64 >> level).max(1));
            let bpr = (w * bpp).div_ceil(256) * 256;
            let st = own_buffer(&self.device, bpr * h)?;
            let layout = BufferLayout { offset: 0, bytes_per_row: bpr, bytes_per_image: bpr * h };
            if let Err(e) = be.copy_from_texture_to_buffer(&t, place(0, level, [0; 3]), [w as u32, h as u32, 1], &st, layout) {
                eprintln!("mtlvk: dump copy f{} {w}x{h} level {level}: {e}", td.pixel_format.as_raw());
                continue;
            }
            dumps.push((format!("{dir}/cb{n:04}-{id:x}-{tag}{npass:02}-a{i}-l{level}-f{}-{w}x{h}-r{bpr}.raw", td.pixel_format.as_raw()), st));
        }
        be.end_encoding();
        Ok(())
    }

    fn blit_command(&self, enc: &mut BlitCommandEncoder, kind: u32, c: &mut Rd) -> Res<()> {
        match kind {
            C_COPY_BB => {
                let (s, so, d, dof, n) = (c.u64(), c.u64(), c.u64(), c.u64(), c.u64());
                enc.copy_from_buffer_to_buffer(self.buf(s)?, so, self.buf(d)?, dof, n).map_err(err("copy buffer"))?;
            }
            C_COPY_BT => {
                let (s, so, bpr, bpi) = (c.u64(), c.u64(), c.u64(), c.u64());
                let size = origin3(c.u64(), c.u64(), c.u64());
                let d = c.u64();
                let (slice, level) = (c.u32() as u64, c.u32() as u64);
                if KNOBS.log_passes {
                    eprintln!("mtlvk: blit buffer {s:#x} -> texture {d:#x} slice {slice} level {level}");
                }
                let origin = origin3(c.u64(), c.u64(), c.u64());
                self.mark(d);
                let layout = BufferLayout { offset: so, bytes_per_row: bpr, bytes_per_image: bpi };
                enc.copy_from_buffer(self.buf(s)?, layout, size, self.tex(d)?, place(slice, level, origin)).map_err(err("copy buffer to texture"))?;
            }
            C_COPY_TB => {
                let s = c.u64();
                let (slice, level) = (c.u32() as u64, c.u32() as u64);
                let origin = origin3(c.u64(), c.u64(), c.u64());
                let size = origin3(c.u64(), c.u64(), c.u64());
                let (d, dof, bpr, bpi) = (c.u64(), c.u64(), c.u64(), c.u64());
                let layout = BufferLayout { offset: dof, bytes_per_row: bpr, bytes_per_image: bpi };
                enc.copy_from_texture_to_buffer(self.tex(s)?, place(slice, level, origin), size, self.buf(d)?, layout).map_err(err("copy texture to buffer"))?;
            }
            C_COPY_TT => {
                let s = c.u64();
                let (ss, sl) = (c.u32() as u64, c.u32() as u64);
                let so = origin3(c.u64(), c.u64(), c.u64());
                let size = origin3(c.u64(), c.u64(), c.u64());
                let d = c.u64();
                if KNOBS.log_passes {
                    eprintln!("mtlvk: blit texture -> texture {d:#x}");
                }
                let (ds, dl) = (c.u32() as u64, c.u32() as u64);
                let dor = origin3(c.u64(), c.u64(), c.u64());
                self.mark(d);
                enc.copy_from_texture(self.tex(s)?, place(ss, sl, so), size, self.tex(d)?, place(ds, dl, dor)).map_err(err("copy texture"))?;
            }
            C_FILL => {
                let (b, start, len, v) = (c.u64(), c.u64(), c.u64(), c.u32());
                enc.fill_buffer(self.buf(b)?, start..start + len, v as u8).map_err(err("fill"))?;
            }
            _ => {
                let t = c.u64();
                if KNOBS.log_passes {
                    eprintln!("mtlvk: blit kind {kind} texture {t:#x}");
                }
                enc.generate_mipmaps(self.tex(t)?).map_err(err("mipmaps"))?;
            }
        }
        Ok(())
    }

    /// The pipeline command C was read: a nil pipeline (ID 0) is noted, not bound (true). What is drawn before it, and after
    /// the next pipeline, stays. A draw or dispatch while it is noted fails the command buffer ([`Self::pipeline_bound`]).
    fn nil_pipeline(&self, id: u64, c: &Rd) -> bool {
        self.no_pipeline.set(id == 0 && !c.short);
        self.no_pipeline.get()
    }

    /// Before each command but a pipeline's own: one test unless a nil pipeline is noted.
    #[inline(always)]
    fn pipeline_bound(&self, kind: u32) -> Res<()> {
        if self.no_pipeline.get() { Self::needs_pipeline(kind) } else { Ok(()) }
    }

    /// A nil pipeline is noted: fails for a draw or dispatch.
    #[cold]
    fn needs_pipeline(kind: u32) -> Res<()> {
        match kind {
            C_CS_DISPATCH | C_CS_DISPATCH_INDIRECT | C_RE_DRAW | C_RE_DRAW_INDEXED | C_RE_DRAW_INDIRECT | C_RE_DRAW_INDEXED_INDIRECT
            | C_RE_DRAW_MESH_THREADGROUPS | C_RE_DRAW_MESH_THREADS | C_RE_DRAW_MESH_INDIRECT | C_RE_DRAW_PATCHES | C_RE_DRAW_INDEXED_PATCHES
            | C_RE_DISPATCH_TILE => Err("REFUSED: a draw or dispatch with a nil pipeline state".into()),
            _ => Ok(()),
        }
    }

    fn compute_command(&self, enc: &mut ComputeCommandEncoder, kind: u32, c: &mut Rd) -> Res<()> {
        let e = |e: metal2vulkan_runtime::Error| e.to_string();
        self.pipeline_bound(kind)?;
        match kind {
            C_CS_PIPELINE => {
                let id = c.u64();
                if self.nil_pipeline(id, c) {
                    return Ok(());
                }
                let failed = matches!(self.objs.get(&id), Some(Obj::PsoFailed));
                if failed {
                    return Err(format!("{}compute pipeline {id:#x} was refused: no dispatch of it can run", refusal()));
                }
                self.skip_draws.set(false);
                enc.set_compute_pipeline_state(self.pso(id)?).map_err(e)?;
            }
            C_CS_BUFFER => {
                let (b, off, index) = (c.u64(), c.u64(), c.u32());
                let b = if b == 0 { None } else { Some(self.buf(b)?) };
                enc.set_buffer(b, off, index).map_err(e)?;
            }
            C_CS_BUFFER_OFFSET => {
                let (off, index) = (c.u64(), c.u32());
                enc.set_buffer_offset(off, index).map_err(e)?;
            }
            C_CS_STAGE_IN_REGION => {
                let v = [c.u64(), c.u64(), c.u64(), c.u64(), c.u64(), c.u64()];
                let w = |i: usize| u32::try_from(v[i]).unwrap_or(u32::MAX);
                enc.set_stage_in_region(Region { origin: [w(0), w(1), w(2)], size: [w(3), w(4), w(5)] });
            }
            C_CS_STAGE_IN_REGION_INDIRECT => {
                let (b, off) = (c.u64(), c.u64());
                enc.set_stage_in_region_with_indirect_buffer(self.buf(b)?, off).map_err(e)?;
            }
            C_CS_IMAGEBLOCK => {
                let (width, height) = (c.u32(), c.u32());
                enc.set_imageblock_size(width, height).map_err(e)?;
            }
            C_CS_BYTES => {
                let (index, len) = (c.u32(), c.u32());
                let bytes = c.bytes(len as usize);
                self.reach_in_bytes(bytes);
                enc.set_bytes(bytes, index).map_err(e)?;
            }
            C_CS_TEXTURE => {
                let (t, index) = (c.u64(), c.u32());
                if KNOBS.log_passes {
                    eprintln!("mtlvk: compute texture {t:#x} index {index}");
                }
                // a host-written proxy has no ShaderWrite usage: a kernel only reads it, and a copy back would put
                // its last refresh over what the guest's CPU wrote to the surface since
                let root = *self.proxy_views.get(&t).unwrap_or(&t);
                if !self.proxies.get(&root).is_some_and(|p| p.host_written) {
                    self.mark(t);
                }
                let t = if t == 0 { None } else { Some(self.tex(t)?) };
                enc.set_texture(t, index).map_err(e)?;
            }
            C_CS_SAMPLER => {
                let (s, index, has_lod, lmin, lmax) = (c.u64(), c.u32(), c.u32(), c.f32(), c.f32());
                let s = if s == 0 { None } else { Some(self.sampler(s)?) };
                if has_lod != 0 {
                    enc.set_sampler_state_with_lod_clamps(s, lmin, lmax, index).map_err(e)?;
                } else {
                    enc.set_sampler_state(s, index).map_err(e)?;
                }
            }
            C_CS_TGMEM => {
                let (len, index) = (c.u32(), c.u32());
                enc.set_threadgroup_memory_length(len, index).map_err(e)?;
            }
            C_CS_DISPATCH => {
                let (k, _) = (c.u32(), c.u32());
                let grid = origin3(c.u64(), c.u64(), c.u64());
                let group = origin3(c.u64(), c.u64(), c.u64());
                if !self.skip_draws.get() {
                    if k == 0 { enc.dispatch_threads(grid, group) } else { enc.dispatch_threadgroups(grid, group) }.map_err(e)?;
                }
            }
            C_CS_DISPATCH_INDIRECT => {
                let (ib, off) = (c.u64(), c.u64());
                let group = origin3(c.u64(), c.u64(), c.u64());
                if !self.skip_draws.get() {
                    enc.dispatch_threadgroups_with_indirect_buffer(self.buf(ib)?, off, group).map_err(e)?;
                }
            }
            C_CS_BARRIER => {
                // the runtime's barrier covers every scope (buffers, textures, render targets)
                let scope = c.u64();
                if KNOBS.log_passes {
                    eprintln!("mtlvk:   compute barrier, scope {scope:#x}");
                }
                enc.memory_barrier();
            }
            C_CS_USE => {
                let (res, usage, is_tex) = (c.u64(), c.u32(), c.u32());
                let usage = resource_usage(usage);
                let r = match self.objs.get(&res) {
                    Some(Obj::Accel(a)) => Resource::Buffer(a.buffer()),
                    _ if is_tex != 0 => Resource::Texture(self.tex(res)?),
                    _ => Resource::Buffer(self.buf(res)?),
                };
                enc.use_resource(r, usage).map_err(e)?;
            }
            C_CS_VFT => self.cs_vft(enc, c)?,
            _ => return Err(format!("unknown compute command {kind}")),
        }
        Ok(())
    }

    /// Whether a diagnostic knob leaves a pipeline's draws out. Native command buffers cannot report completion for
    /// work that was never encoded.
    fn render_skip(skip: bool, name: &str) -> Res<bool> {
        if cfg!(feature = "native-agx") && skip {
            return Err(format!("native AGX requires every draw, would skip {name}"));
        }
        Ok(skip)
    }

    /// A refused draw records nothing, so its command buffer fails with the reason (CB_COMMIT reports it), as on a
    /// device: never a buffer that completes without the draw.
    fn drawn(r: Result<(), metal2vulkan_runtime::Error>) -> Res<()> {
        if KNOBS.draw_stats {
            static TALLY: std::sync::Mutex<Option<(u64, std::collections::HashMap<String, u64>)>> = std::sync::Mutex::new(None);
            let mut g = TALLY.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let (n, map) = g.get_or_insert_with(Default::default);
            *map.entry(CUR_PSO.with(|c| c.borrow().clone())).or_default() += 1;
            *n += 1;
            if *n % 20000 == 0 {
                let mut v: Vec<_> = map.iter().collect();
                v.sort_by(|a, b| b.1.cmp(a.1));
                eprintln!("mtlvk draw stats after {n} draws:");
                for (k, c) in v.iter().take(30) {
                    eprintln!("  {c:7} {k}");
                }
                map.clear();
            }
        }
        if let Err(e) = r {
            return Err(format!("{}draw refused: {e}", if cfg!(feature = "native-agx") { "native AGX " } else { "" }));
        }
        Ok(())
    }

    fn render_command(&self, enc: &mut RenderCommandEncoder, kind: u32, c: &mut Rd) -> Res<()> {
        let e = |e: metal2vulkan_runtime::Error| e.to_string();
        self.pipeline_bound(kind)?;
        match kind {
            C_RE_PIPELINE => {
                let id = c.u64();
                if self.nil_pipeline(id, c) {
                    return Ok(());
                }
                let failed = matches!(self.objs.get(&id), Some(Obj::RpsFailed));
                if KNOBS.log_passes {
                    eprintln!("mtlvk:   pipeline {id:#x}{}", if failed { " (failed)" } else { "" });
                }
                if let Some(want) = &KNOBS.dump_sampled_by {
                    let m = PIPE_NAMES.with(|p| p.borrow().get(&id).is_some_and(|n| n == want));
                    SAMPLED_MATCH.with(|c| c.set(m));
                }
                let skip_named =
                    SKIP_PASS_RESOLVES.with(|c| c.get()) && KNOBS.skip_frag.as_ref().is_some_and(|l| PIPE_NAMES.with(|p| p.borrow().get(&id).is_some_and(|n| l.split(',').any(|x| x == n))));
                // x86Sim perf: MTLVK_SKIP_PSO=a,b skips the draws of pipelines whose name ("vertex/fragment")
                // holds any of them (what a pipeline costs the GPU, by leaving it out); MTLVK_DRAW_STATS=1
                // counts draws by pipeline name
                let name = self.pso_names.get(&id).map(String::as_str).unwrap_or("?");
                let skip_pso = KNOBS.skip_pso.as_ref().is_some_and(|l| l.split(',').any(|x| !x.is_empty() && name.contains(x)));
                if KNOBS.draw_stats {
                    CUR_PSO.with(|c| *c.borrow_mut() = name.to_string());
                }
                if failed {
                    return Err(format!("{}render pipeline {id:#x} {name} was refused: no draw of it can run", refusal()));
                }
                let skip = SKIP_PASS.with(|c| c.get()) || skip_named || skip_pso;
                self.skip_draws.set(Self::render_skip(skip, name)?);
                self.tess_pipeline(id);
                if !self.mesh_pipeline(enc, id)? {
                    enc.set_render_pipeline_state(self.rps(id)?).map_err(e)?;
                }
            }
            C_RE_BUFFER => {
                let (b, off, stage, index) = (c.u64(), c.u64(), c.u32(), c.u32());
                tile::bind_stage(stage, &[0, 1])?;
                if KNOBS.dump_sampled_by.is_some() {
                    BOUND.with(|m| {
                        m.borrow_mut().insert((stage, index), (b, off));
                    });
                }
                if KNOBS.log_passes {
                    eprintln!("mtlvk:   buffer {b:#x} +{off} stage {stage} index {index}");
                }
                let b = if b == 0 { None } else { Some(self.buf(b)?) };
                if SAMPLED_MATCH.with(|c| c.get()) {
                    if let Some(Some(p)) = b.map(|b| b.contents()) {
                        let n = 64.min(b.map(|b| b.length()).unwrap_or(0).saturating_sub(off)) as usize;
                        let bytes = unsafe { std::slice::from_raw_parts(p.as_ptr().add(off as usize) as *const u8, n) };
                        eprintln!("mtlvk:   stage {stage} buffer {index} +{off}: {:02x?}", bytes);
                    } else {
                        eprintln!("mtlvk:   stage {stage} buffer {index} +{off}: not host-visible");
                    }
                }
                match stage {
                    0 => enc.set_vertex_buffer(b, off, index),
                    TILE_STAGE => enc.set_tile_buffer(b, off, index),
                    _ => enc.set_fragment_buffer(b, off, index),
                }
                .map_err(e)?;
            }
            C_RE_BUFFER_OFFSET => {
                let (off, stage, index) = (c.u64(), c.u32(), c.u32());
                tile::bind_stage(stage, &[0, 1])?;
                if KNOBS.dump_sampled_by.is_some() {
                    BOUND.with(|m| {
                        if let Some(e) = m.borrow_mut().get_mut(&(stage, index)) {
                            e.1 = off;
                        }
                    });
                }
                if KNOBS.log_passes {
                    eprintln!("mtlvk:   buffer offset +{off} stage {stage} index {index}");
                }
                match stage {
                    0 => enc.set_vertex_buffer_offset(off, index),
                    TILE_STAGE => enc.set_tile_buffer_offset(off, index),
                    _ => enc.set_fragment_buffer_offset(off, index),
                }
                .map_err(e)?;
            }
            C_RE_BYTES => {
                let (stage, index, len, _) = (c.u32(), c.u32(), c.u32(), c.u32());
                tile::bind_stage(stage, &[0, 1])?;
                let bytes = c.bytes(len as usize);
                self.reach_in_bytes(bytes);
                if SAMPLED_MATCH.with(|c| c.get()) {
                    eprintln!("mtlvk:   stage {stage} bytes {index}: {:02x?}", &bytes[..bytes.len().min(64)]);
                }
                match stage {
                    0 => enc.set_vertex_bytes(bytes, index),
                    TILE_STAGE => enc.set_tile_bytes(bytes, index),
                    _ => enc.set_fragment_bytes(bytes, index),
                }
                .map_err(e)?;
            }
            C_RE_TEXTURE => {
                let (t, stage, index) = (c.u64(), c.u32(), c.u32());
                tile::bind_stage(stage, &[0, 1, MESH_STAGE_OBJECT, MESH_STAGE_MESH])?;
                if KNOBS.log_passes {
                    let dims = if t == 0 {
                        String::new()
                    } else {
                        self.tex(t).map(|x| format!(" {}x{} f{}", x.descriptor().width, x.descriptor().height, x.descriptor().pixel_format.as_raw())).unwrap_or_default()
                    };
                    eprintln!("mtlvk:   texture {t:#x} stage {stage} index {index}{dims}");
                }
                let t = if t == 0 { None } else { Some(self.tex(t)?) };
                if let Some(t) = t {
                    if SAMPLED_MATCH.with(|c| c.get()) {
                        SAMPLED.with(|v| v.borrow_mut().push((t.clone(), 0)));
                    }
                }
                // Stages as the mesh commands': 2 object, 3 mesh (conn/mesh.rs).
                match stage {
                    0 => enc.set_vertex_texture(t, index),
                    2 => enc.set_object_texture(t, index),
                    3 => enc.set_mesh_texture(t, index),
                    TILE_STAGE => enc.set_tile_texture(t, index),
                    _ => enc.set_fragment_texture(t, index),
                }
                .map_err(e)?;
            }
            C_RE_SAMPLER => {
                let (s, stage, index, has_lod, lmin, lmax) = (c.u64(), c.u32(), c.u32(), c.u32(), c.f32(), c.f32());
                tile::bind_stage(stage, &[0, 1, MESH_STAGE_OBJECT, MESH_STAGE_MESH])?;
                let s = if s == 0 { None } else { Some(self.sampler(s)?) };
                match (stage, has_lod != 0) {
                    (0, true) => enc.set_vertex_sampler_state_with_lod_clamps(s, lmin, lmax, index),
                    (0, false) => enc.set_vertex_sampler_state(s, index),
                    (2, true) => enc.set_object_sampler_state_with_lod_clamps(s, lmin, lmax, index),
                    (2, false) => enc.set_object_sampler_state(s, index),
                    (3, true) => enc.set_mesh_sampler_state_with_lod_clamps(s, lmin, lmax, index),
                    (3, false) => enc.set_mesh_sampler_state(s, index),
                    (TILE_STAGE, true) => enc.set_tile_sampler_state_with_lod_clamps(s, lmin, lmax, index),
                    (TILE_STAGE, false) => enc.set_tile_sampler_state(s, index),
                    (_, true) => enc.set_fragment_sampler_state_with_lod_clamps(s, lmin, lmax, index),
                    (_, false) => enc.set_fragment_sampler_state(s, index),
                }
                .map_err(e)?;
            }
            C_RE_VIEWPORT => {
                let v = viewport(c);
                enc.set_viewport(v).map_err(|x| format!("{x} ({v:?})"))?;
            }
            C_RE_SCISSOR => {
                let s = ScissorRect { x: c.u64(), y: c.u64(), width: c.u64(), height: c.u64() };
                enc.set_scissor_rect(s);
            }
            C_RE_VIEWPORTS => {
                let n = c.u32() as usize;
                c.u32();
                let vs: Vec<Viewport> = (0..n.min(16)).map(|_| viewport(c)).collect();
                enc.set_viewports(&vs).map_err(e)?;
            }
            C_RE_SCISSORS => {
                let n = c.u32() as usize;
                c.u32();
                let rs: Vec<ScissorRect> = (0..n.min(16)).map(|_| ScissorRect { x: c.u64(), y: c.u64(), width: c.u64(), height: c.u64() }).collect();
                enc.set_scissor_rects(&rs).map_err(e)?;
            }
            C_RE_CULL => enc.set_cull_mode(CullMode::try_from(c.u32()).map_err(err("cull mode"))?),
            C_RE_WINDING => enc.set_front_facing_winding(Winding::try_from(c.u32()).map_err(err("winding"))?),
            C_RE_FILL => enc.set_triangle_fill_mode(TriangleFillMode::try_from(c.u32()).map_err(err("fill mode"))?).map_err(e)?,
            C_RE_DEPTH_CLIP => enc.set_depth_clip_mode(DepthClipMode::try_from(c.u32()).map_err(err("clip mode"))?).map_err(e)?,
            C_RE_DEPTH_BIAS => {
                let (b, s, cl) = (c.f32(), c.f32(), c.f32());
                enc.set_depth_bias(b, s, cl);
            }
            C_RE_STENCIL_REF => {
                let (f, b) = (c.u32(), c.u32());
                enc.set_stencil_front_back_reference_value(f, b);
            }
            C_RE_BLEND_COLOR => {
                let (r, g, b, a) = (c.f32(), c.f32(), c.f32(), c.f32());
                enc.set_blend_color(r, g, b, a);
            }
            C_RE_DSS => {
                let id = c.u64();
                let s = if id == 0 { None } else { Some(self.dss(id)?) };
                enc.set_depth_stencil_state(s).map_err(e)?;
            }
            C_RE_DRAW => {
                let (p, start, count, inst, base) = (c.u32(), c.u32(), c.u32(), c.u32(), c.u32());
                if KNOBS.log_passes {
                    eprintln!("mtlvk:   draw {count} vertices x{inst}{}", if self.skip_draws.get() { " skipped" } else { "" });
                }
                if SAMPLED_MATCH.with(|c| c.get()) {
                    let bound: Vec<((u32, u32), (u64, u64))> = BOUND.with(|m| m.borrow().iter().map(|(k, v)| (*k, *v)).collect());
                    for ((stage, index), (b, off)) in bound {
                        if let Ok(b) = self.buf(b) {
                            if let Some(p) = b.contents() {
                                let n = 48.min(b.length().saturating_sub(off)) as usize;
                                let bytes = unsafe { std::slice::from_raw_parts(p.as_ptr().add(off as usize) as *const u8, n) };
                                eprintln!("mtlvk:     at draw: stage {stage} buffer {index} +{off}: {:02x?}", bytes);
                            }
                        }
                    }
                }
                let p = PrimitiveType::try_from(p).map_err(err("primitive"))?;
                if !self.skip_draws.get() {
                    Self::drawn(enc.draw_primitives(p, start, count, inst, base))?;
                }
            }
            C_RE_DRAW_INDEXED => {
                let (p, count, it, inst) = (c.u32(), c.u32(), c.u32(), c.u32());
                if KNOBS.log_passes {
                    eprintln!("mtlvk:   draw indexed {count} x{inst}{}", if self.skip_draws.get() { " skipped" } else { "" });
                }
                let (ib, off, base_vertex, base_inst) = (c.u64(), c.u64(), c.i32(), c.u32());
                let p = PrimitiveType::try_from(p).map_err(err("primitive"))?;
                let it = IndexType::try_from(it).map_err(err("index type"))?;
                if !self.skip_draws.get() {
                    let buffer = self.buf(ib)?;
                    let index = IndexBuffer { buffer, offset: off, index_type: it };
                    Self::drawn(enc.draw_indexed_primitives(p, count, index, inst, base_vertex, base_inst))?;
                }
            }
            C_RE_DRAW_INDIRECT => {
                let (p, _pad, ib, off) = (c.u32(), c.u32(), c.u64(), c.u64());
                let p = PrimitiveType::try_from(p).map_err(err("primitive"))?;
                if !self.skip_draws.get() {
                    let args = self.buf(ib)?;
                    Self::drawn(enc.draw_primitives_indirect(p, args, off))?;
                }
            }
            C_RE_DRAW_INDEXED_INDIRECT => {
                let (p, it, xb, xoff, ib, off) = (c.u32(), c.u32(), c.u64(), c.u64(), c.u64(), c.u64());
                let p = PrimitiveType::try_from(p).map_err(err("primitive"))?;
                let it = IndexType::try_from(it).map_err(err("index type"))?;
                if !self.skip_draws.get() {
                    let (buffer, args) = (self.buf(xb)?, self.buf(ib)?);
                    let index = IndexBuffer { buffer, offset: xoff, index_type: it };
                    Self::drawn(enc.draw_indexed_primitives_indirect(p, index, args, off))?;
                }
            }
            C_RE_USE => {
                let (res, usage, is_tex) = (c.u64(), c.u32(), c.u32());
                let usage = resource_usage(usage);
                let r = if is_tex != 0 { Resource::Texture(self.tex(res)?) } else { Resource::Buffer(self.buf(res)?) };
                enc.use_resource(r, usage).map_err(e)?;
            }
            C_RE_VFT => self.re_vft(enc, c)?,
            C_RE_BARRIER => {
                // every scope and stage: the rendering ends, one global barrier is recorded and it begins again,
                // loading what it stored (the runtime's memory_barrier)
                let (scope, after, before) = (c.u64(), c.u32(), c.u32());
                if KNOBS.log_passes {
                    eprintln!("mtlvk:   render barrier, scope {scope:#x}, stages {after:#x} -> {before:#x}");
                }
                enc.memory_barrier().map_err(e)?;
            }
            _ => return Err(format!("unknown render command {kind}")),
        }
        Ok(())
    }

    fn pass(&self, c: &mut Rd) -> Res<RenderPassDescriptor> {
        LAST_PASS_IDS.with(|v| v.borrow_mut().clear());
        let mut pass = RenderPassDescriptor::default();
        let att = |c: &mut Rd| -> Res<Att> {
            let t = c.u64();
            let (level, slice, plane, load, store, filter) = (c.u32(), c.u32(), c.u32(), c.u32(), c.u32(), c.u32());
            let clear = [c.f64(), c.f64(), c.f64(), c.f64()];
            let (rt, rl, rs) = (c.u64(), c.u32(), c.u32());
            if t != 0 {
                LAST_PASS_IDS.with(|v| v.borrow_mut().push(t));
            }
            if t != 0 && KNOBS.log_passes {
                eprintln!("mtlvk: pass attachment {t:#x} level {level} slice {slice} load {load} store {store} clear {clear:?} resolve {rt:#x}");
            }
            self.mark(t);
            self.mark(rt);
            let tex = if t == 0 { None } else { Some(self.tex(t)?.clone()) };
            let resolve = (if rt == 0 { None } else { Some(self.tex(rt)?.clone()) }, rl, rs);
            if let Some(t) = &tex {
                tile::attachment(t.descriptor(), load, store, rt != 0)?;
            }
            if let Some(t) = &resolve.0 {
                tile::persistent(t.descriptor(), "resolve destination")?;
            }
            Ok(Att { tex, level, slice, plane, load, store, clear, resolve, filter })
        };
        let colors = (0..MAX_COLOR).map(|_| att(c)).collect::<Res<Vec<_>>>()?;
        let (depth, stencil) = (att(c)?, att(c)?);
        for (i, at) in colors.into_iter().enumerate() {
            if at.tex.is_none() || i >= pass.color_attachments.len() {
                continue;
            }
            let a = &mut pass.color_attachments[i];
            a.texture = at.tex;
            a.level = at.level;
            a.slice = at.slice;
            // a 3D texture's depth plane, rendered through a 2D view of that plane (read of no other type)
            a.depth_plane = at.plane;
            a.load_action = load_action(at.load)?;
            a.store_action = store_action(at.store)?;
            a.clear_color = ClearColor::new(at.clear[0], at.clear[1], at.clear[2], at.clear[3]);
            (a.resolve_texture, a.resolve_level, a.resolve_slice) = at.resolve;
        }
        if depth.tex.is_some() {
            let a = &mut pass.depth_attachment;
            a.texture = depth.tex;
            a.level = depth.level;
            a.slice = depth.slice;
            a.load_action = load_action(depth.load)?;
            a.store_action = store_action(depth.store)?;
            a.clear_depth = depth.clear[0];
            (a.resolve_texture, a.resolve_level, a.resolve_slice) = depth.resolve;
            a.depth_resolve_filter = depth_resolve_filter(depth.filter)?;
        }
        if stencil.tex.is_some() {
            let a = &mut pass.stencil_attachment;
            a.texture = stencil.tex;
            a.level = stencil.level;
            a.slice = stencil.slice;
            a.load_action = load_action(stencil.load)?;
            a.store_action = store_action(stencil.store)?;
            a.clear_stencil = stencil.clear[1] as u32;
            (a.resolve_texture, a.resolve_level, a.resolve_slice) = stencil.resolve;
            a.stencil_resolve_filter = stencil_resolve_filter(stencil.filter)?;
        }
        let (w, h, layers, samples) = (c.u64(), c.u64(), c.u64(), c.u64());
        pass.render_target_width = w as u32;
        pass.render_target_height = h as u32;
        pass.render_target_array_length = layers as u32;
        pass.default_raster_sample_count = samples as u32;
        Ok(pass)
    }
}

/// One attachment record of C_RENDER_PASS, its actions still raw (only an attachment with a texture reads them).
struct Att {
    tex: Option<Texture>,
    level: u32,
    slice: u32,
    plane: u32,
    load: u32,
    store: u32,
    clear: [f64; 4],
    resolve: (Option<Texture>, u32, u32),
    /// a depth or stencil attachment's resolve filter (vkmtl_attachment.resolveFilter); 0 for a colour one
    filter: u32,
}

/// Reads one message header, picking up SCM_RIGHTS fds that came with it.
fn recv_header(fd: RawFd) -> std::io::Result<([u8; 16], Option<RawFd>)> {
    let mut hdr = [0u8; 16];
    let mut got = 0usize;
    let mut passed = None;
    while got < 16 {
        let mut iov = libc::iovec { iov_base: hdr[got..].as_mut_ptr().cast(), iov_len: 16 - got };
        let mut cbuf = [0u64; 8];
        // SAFETY: zeroed msghdr filled with valid buffers.
        let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf.as_mut_ptr().cast();
        msg.msg_controllen = std::mem::size_of_val(&cbuf);
        // SAFETY: as above.
        let n = unsafe { libc::recvmsg(fd, &mut msg, libc::MSG_CMSG_CLOEXEC) };
        if n < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        // SAFETY: walking the control messages recvmsg wrote.
        unsafe {
            let mut cm = libc::CMSG_FIRSTHDR(&msg);
            while !cm.is_null() {
                if (*cm).cmsg_level == libc::SOL_SOCKET && (*cm).cmsg_type == libc::SCM_RIGHTS {
                    let fds = ((*cm).cmsg_len as usize - libc::CMSG_LEN(0) as usize) / 4;
                    let data = libc::CMSG_DATA(cm) as *const RawFd;
                    for i in 0..fds {
                        let f = *data.add(i);
                        if passed.is_none() {
                            passed = Some(f);
                        } else {
                            libc::close(f);
                        }
                    }
                }
                cm = libc::CMSG_NXTHDR(&msg, cm);
            }
        }
        got += n as usize;
    }
    Ok((hdr, passed))
}

/// The client of a connection: its host pid and program (SO_PEERCRED), "?" where unknown
/// x86Sim (issue #295): what goes to one connection's client, in the order sent, without ever blocking the sender.
/// The runtime runs every command buffer's completed handler on one thread (m2v-complete) for every connection, and
/// the handler sends EV_CB_DONE: a blocking write to a client that stopped reading its socket (a phone wedged while it
/// dies) held that thread, and with it every other phone's completions, until the dying phone's processes were gone.
/// A message goes straight to the socket where nothing is queued ahead of it and the socket takes it whole at once;
/// otherwise it is queued for the connection's writer thread. A client that leaves more than OUTBOX_MAX queued
/// unread is cut off (its socket shut down), as it would be by a dead peer.
struct Outbox {
    fd: RawFd,
    q: Mutex<OutboxQ>,
    more: std::sync::Condvar,
}

#[derive(Default)]
struct OutboxQ {
    queued: VecDeque<Vec<u8>>,
    bytes: usize,
    /// the writer thread is writing what it took from `queued`
    busy: bool,
    /// the connection ended or the socket failed: nothing more is sent
    closed: bool,
}

const OUTBOX_MAX: usize = 256 << 20;

impl Outbox {
    /// One message; the caller's thread never waits on the client.
    fn send(&self, conn: usize, m: Vec<u8>) {
        let mut q = self.q.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if q.closed {
            return;
        }
        let mut at = 0;
        if !q.busy && q.queued.is_empty() {
            while at < m.len() {
                // SAFETY: the connection's socket, open while the outbox lives; m[at..] is valid.
                let n = unsafe { libc::send(self.fd, m[at..].as_ptr().cast(), m.len() - at, libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL) };
                if n > 0 {
                    at += n as usize;
                    continue;
                }
                let e = std::io::Error::last_os_error();
                match e.kind() {
                    std::io::ErrorKind::Interrupted => continue,
                    std::io::ErrorKind::WouldBlock => break,
                    _ => {
                        q.closed = true;
                        return;
                    }
                }
            }
            if at == m.len() {
                return;
            }
        }
        let rest = if at == 0 { m } else { m[at..].to_vec() };
        q.bytes += rest.len();
        q.queued.push_back(rest);
        if q.bytes > OUTBOX_MAX {
            eprintln!("{} mtlvk: conn{conn}: client read nothing of {} MB sent: cut off", log_time(), q.bytes >> 20);
            q.closed = true;
            q.queued.clear();
            // SAFETY: the connection's socket; its reader sees the end and the connection closes.
            unsafe { libc::shutdown(self.fd, libc::SHUT_RDWR) };
        }
        self.more.notify_one();
    }

    /// The connection ended: nothing more is sent, and a writer blocked on a client that reads nothing is let go.
    fn close(&self) {
        let mut q = self.q.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        q.closed = true;
        q.queued.clear();
        // SAFETY: the connection's socket, still open (serve's stream outlives the outbox's close).
        unsafe { libc::shutdown(self.fd, libc::SHUT_RDWR) };
        self.more.notify_one();
    }

    /// The writer thread: writes what `send` queued, blocking, until the connection ends.
    fn write_queued(&self, mut stream: UnixStream, conn: usize) {
        let mut q = self.q.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            while q.queued.is_empty() && !q.closed {
                q = self.more.wait(q).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if q.closed {
                return;
            }
            let took: Vec<Vec<u8>> = q.queued.drain(..).collect();
            q.bytes = 0;
            q.busy = true;
            drop(q);
            let t0 = std::time::Instant::now();
            let ok = took.iter().all(|m| stream.write_all(m).is_ok());
            let waited = t0.elapsed();
            if waited.as_secs_f64() >= 1.0 {
                eprintln!("{} mtlvk: conn{conn}: client took {:.1} s to read its replies ({})", log_time(), waited.as_secs_f64(), if ok { "read" } else { "gone" });
            }
            q = self.q.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            q.busy = false;
            if !ok {
                q.closed = true;
                q.queued.clear();
            }
        }
    }
}

/// The process's read-back total of GPU-encoded indirect commands, printed at exit if any were read back.
pub fn icb_readback_total() {
    if let Some(line) = icbgpu::readback_total() {
        eprintln!("{line}");
    }
}

/// x86Sim (issue #295): wall-clock local time for mtlvk.log's connect, close and hang lines ("2026-12-11
/// 00:26:34.950"), to line them up with the journal and the phones' logs.
pub fn log_time() -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let t = now.as_secs() as libc::time_t;
    // SAFETY: zeroed tm filled by localtime_r from a valid time_t.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&t, &mut tm) };
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec,
        now.subsec_millis()
    )
}

/// x86Sim (issue #295): the phone a client process belongs to: its systemd scope (a boot's "x86sim-<pid>.scope", the
/// unit the journal names at the phone's end), where it runs in one.
fn scope_of(pid: i32) -> Option<String> {
    let cg = std::fs::read_to_string(format!("/proc/{pid}/cgroup")).ok()?;
    let unit = cg.lines().find_map(|l| l.strip_prefix("0::"))?.rsplit('/').find(|c| c.ends_with(".scope") || c.ends_with(".service"))?;
    Some(unit.to_string())
}

/// the client's process
fn peer_pid(fd: std::os::fd::RawFd) -> Option<i32> {
    let mut cred = libc::ucred { pid: 0, uid: 0, gid: 0 };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: fd is the connection's socket; cred and len are valid for the call
    let r = unsafe { libc::getsockopt(fd, libc::SOL_SOCKET, libc::SO_PEERCRED, &mut cred as *mut _ as *mut libc::c_void, &mut len) };
    (r == 0 && cred.pid > 0).then_some(cred.pid)
}

fn peer_of(fd: std::os::fd::RawFd) -> String {
    let Some(pid) = peer_pid(fd) else { return "?".into() };
    let prog = std::fs::read(format!("/proc/{}/cmdline", pid))
        .ok()
        .and_then(|c| c.split(|b| *b == 0).next().map(|a| String::from_utf8_lossy(a).rsplit('/').next().unwrap_or("").to_string()))
        .unwrap_or_default();
    match scope_of(pid) {
        Some(scope) => format!("pid {} {prog}, {scope}", pid),
        None => format!("pid {} {prog}", pid),
    }
}

pub fn serve(n: usize, device: Device, stream: UnixStream) {
    let fd = stream.as_raw_fd();
    let peer = peer_of(fd);
    let outbox = Arc::new(Outbox { fd, q: Mutex::new(OutboxQ::default()), more: std::sync::Condvar::new() });
    let writer = stream.try_clone().expect("clone stream");
    let ob = outbox.clone();
    if let Err(e) = std::thread::Builder::new().name(format!("conn{n}-out")).spawn(move || ob.write_queued(writer, n)) {
        eprintln!("{} mtlvk: conn{n} ({peer}): no writer thread: {e}", log_time());
        return;
    }
    let ob = outbox.clone();
    let out: Sink = Arc::new(move |op, seq, payload: Vec<u8>| {
        let mut m = Vec::with_capacity(16 + payload.len());
        m.extend_from_slice(&op.to_le_bytes());
        m.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        m.extend_from_slice(&seq.to_le_bytes());
        m.extend_from_slice(&payload);
        ob.send(n, m);
    });
    // the writer thread ends with the connection, whichever way serve returns
    struct CloseOutbox(Arc<Outbox>);
    impl Drop for CloseOutbox {
        fn drop(&mut self) {
            self.0.close();
        }
    }
    let _close = CloseOutbox(outbox);
    let mut state = match State::new(device, out.clone()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{} mtlvk: conn{n} ({peer}): {e}", log_time());
            return;
        }
    };
    // wakes this loop: a part of a command buffer has ended that the rest waits for (conn/hold.rs), or a compile is done
    let wake = waker();
    state.flow.wake = wake.as_ref().map(|(_, wake)| wake.clone());
    state.conn = n;
    state.peer = peer.clone();
    state.peer_pid = peer_pid(fd).unwrap_or(0);
    crate::hang::connected(n, &peer);
    crate::bufstate::indices(true);
    let mut reader = &stream;
    eprintln!("{} mtlvk: conn{n}: connected ({peer}); {}", log_time(), index_use());
    // Render, mesh, tile and compute pipelines whose compile runs on (agx_deferring), each with its message, its request's
    // digest and the dynamic libraries there were when it came (State::dylibs), while this loop serves the app's other
    // messages; the compiling thread wakes the loop.
    #[cfg(feature = "native-agx")]
    let mut waiting: Vec<(u32, Vec<u8>, u64, [u8; 32], BTreeSet<u64>)> = Vec::new();
    // OBJ_DELs of dynamic libraries that came meanwhile (drops_dynamic_library)
    #[cfg(feature = "native-agx")]
    let mut dropped: Vec<Vec<u8>> = Vec::new();
    let closed = |why: String, state: State| {
        let in_flight = crate::hang::in_flight(n);
        drop(state);
        crate::hang::closed(n);
        crate::bufstate::indices(true);
        eprintln!("{} mtlvk: conn{n}: closed ({why}; {peer}; {in_flight} command buffer(s) in flight); {}", log_time(), index_use());
    };
    loop {
        #[cfg(feature = "native-agx")]
        let compiling = !waiting.is_empty();
        #[cfg(not(feature = "native-agx"))]
        let compiling = false;
        if let (true, Some((ready, _))) = (compiling || state.holds(), &wake) {
            let mut fds = [
                libc::pollfd { fd, events: libc::POLLIN, revents: 0 },
                libc::pollfd { fd: ready.as_raw_fd(), events: libc::POLLIN, revents: 0 },
            ];
            // SAFETY: two valid pollfds.
            if unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) } < 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                closed(e.to_string(), state);
                return;
            }
            if fds[1].revents != 0 {
                let mut count = 0u64;
                // SAFETY: an 8-byte read from the nonblocking eventfd.
                unsafe { libc::read(ready.as_raw_fd(), (&mut count as *mut u64).cast(), 8) };
                state.go_on();
                #[cfg(feature = "native-agx")]
                for (op, payload, seq, digest, mut dylibs) in std::mem::take(&mut waiting) {
                    if !metal2vulkan_runtime::agx_ready(&digest) {
                        waiting.push((op, payload, seq, digest, dylibs));
                        continue;
                    }
                    std::mem::swap(&mut state.dylibs, &mut dylibs);
                    let waker = wake.as_ref().map(|(_, wake)| wake.clone()).expect("a compile was deferred");
                    let (reply, again) = metal2vulkan_runtime::agx_deferring(waker, || state.handle(op, &payload, None));
                    std::mem::swap(&mut state.dylibs, &mut dylibs);
                    match (again, reply) {
                        (Some(digest), _) => waiting.push((op, payload, seq, digest, dylibs)),
                        (None, Some(reply)) => out(op | REPLY, seq, reply),
                        (None, None) => {}
                    }
                }
                #[cfg(feature = "native-agx")]
                if waiting.is_empty() {
                    for payload in dropped.drain(..) {
                        state.handle(OBJ_DEL, &payload, None);
                    }
                }
            }
            if fds[0].revents == 0 {
                continue;
            }
        }
        let (hdr, passed) = match recv_header(fd) {
            Ok(h) => h,
            Err(e) => {
                closed(e.to_string(), state);
                return;
            }
        };
        let op = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let size = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let seq = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let mut payload = vec![0u8; size];
        if reader.read_exact(&mut payload).is_err() {
            closed("truncated message".into(), state);
            return;
        }
        if state.log {
            eprintln!("mtlvk: conn{n}: op {op} size {size} seq {seq}{}", if passed.is_some() { " +fd" } else { "" });
        }
        #[cfg(feature = "native-agx")]
        if !waiting.is_empty() && passed.is_none() && drops_dynamic_library(&mut state.dylibs, op, seq, &payload) {
            dropped.push(payload);
            continue;
        }
        // A render, mesh, tile or compute pipeline that needs the live compiler compiles while this loop serves on, so
        // the app's other threads and their pipelines do not queue behind it (the thread that asked waits for
        // its reply in any case). The reply goes out once the compiler is done, with the bytes a wait would give.
        #[cfg(feature = "native-agx")]
        if let (RPS_NEW | MESH_RPS_NEW | CPS_NEW | CPS_LINK | TILE_RPS_NEW, true, None, Some((_, waker))) = (op, seq != 0, passed, &wake) {
            let (reply, deferred) =
                metal2vulkan_runtime::agx_deferring(waker.clone(), || state.handle(op, &payload, None));
            match (deferred, reply) {
                (Some(digest), _) => waiting.push((op, payload, seq, digest, state.dylibs.clone())),
                (None, Some(reply)) => out(op | REPLY, seq, reply),
                (None, None) => {}
            }
            continue;
        }
        // SAFETY: recvmsg gave us this fd; nothing else owns it.
        let t0 = if state.prof.is_some() { crate::prof::now_ns() } else { 0 };
        let reply = state.handle(op, &payload, passed.map(|f| unsafe { OwnedFd::from_raw_fd(f) }));
        if let Some(p) = state.prof.as_mut() {
            p.message(n, &peer, op, size, reply.as_ref().map(Vec::len), crate::prof::now_ns() - t0);
        }
        if let Some(reply) = reply {
            if seq != 0 {
                out(op | REPLY, seq, reply);
            }
        }
    }
}

/// An eventfd that wakes a connection's loop when something it put off can go on, and the waker that signals it; none
/// (every compile, and every part of a command buffer, is waited for) if the kernel gives no eventfd.
fn waker() -> Option<(Arc<OwnedFd>, flow::Wake)> {
    // SAFETY: eventfd returns a new descriptor, or -1.
    let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    if fd < 0 {
        return None;
    }
    // SAFETY: the descriptor is new and only this OwnedFd owns it.
    let ready = Arc::new(unsafe { OwnedFd::from_raw_fd(fd) });
    let signal = ready.clone();
    let waker: flow::Wake = Arc::new(move || {
        let one = 1u64;
        // SAFETY: an 8-byte write to the eventfd this closure keeps open.
        unsafe { libc::write(signal.as_raw_fd(), (&one as *const u64).cast(), 8) };
    });
    Some((ready, waker))
}

mod icb;
mod icbgpu;
mod icbm2v;
#[cfg(feature = "native-agx")]
mod image;
#[cfg(feature = "native-agx")]
mod siri;
mod rt;
mod suite;
mod tile;
// x86Sim modern-raster: rasterization rate maps (requests 90-99, render commands 110-119)
mod raster;
// x86Sim Metal 4 sparse: heaps' pools, sparse textures and buffers, mapping changes (requests 76-79, commands 95-96)
mod sparse;
// x86Sim modern-raster: vertex amplification (render command 111)
mod amplify;
mod visibility;
mod stride;
#[cfg(feature = "native-agx")]
mod compute;
mod mesh;
mod tess;
mod ftab;
// x86Sim Metal 4 counter heaps: GPU timestamps (request 73, command 93)
mod timestamp;
mod failed;
/// isim: the client's waits for shared event values
mod waits;
/// isim: command buffers put aside in the middle, for an event nobody has signalled yet
mod hold;
mod flow;

/// x86Sim: whether pipelines go to the native compiler (the operator's live compiler or ahead-of-time cache): CPS_NEW
/// then writes its request, and LIB_NEW compiles kernels ahead.
fn native_requests() -> bool {
    cfg!(feature = "native-agx")
        && (std::env::var_os("ISIM_AGX_COMPILER").is_some() || std::env::var_os("ISIM_AGX_CACHE").is_some())
}

/// x86Sim: the first line of a compute request's descriptor: CPS_NEW's fields and the kernel's function constants.
fn compute_header(max_total: u32, multiple: bool, stage_input: bool, constants: &FunctionConstantValues) -> String {
    let si = if stage_input { "Some" } else { "None" };
    format!("compute {max_total} multiple {multiple} stage_input {si} constants {constants:?}\n")
}

/// x86Sim: the native compiler's request for a kernel: its descriptor (`header`, the kernel's name, the linked
/// functions' lines), its state, the kernel's library, then the second record: the linked functions' library bundle,
/// else the dynamic libraries the kernel was linked against (empty for none). CPS_NEW and LIB_NEW (compile_kernels_ahead)
/// both write it here, so a pipeline's request is byte for byte the one compiled ahead.
fn compute_request(header: &str, name: &str, linked: &str, state: &str, library: &[u8], second: &[u8]) -> Vec<u8> {
    let mut request = Wr::default();
    request.text(&format!("{header}compute: {name}\n{linked}")).text(state);
    request.u32(library.len() as u32).bytes(library);
    request.u32(second.len() as u32).bytes(second);
    request.0
}

/// Whether `bytes` hold `needle`: every new pipeline looks through its functions' bitcode for a few names.
fn contains(bytes: &[u8], needle: &[u8]) -> bool {
    // SAFETY: both ranges are live slices of these lengths, which memmem only reads.
    unsafe { !libc::memmem(bytes.as_ptr().cast(), bytes.len(), needle.as_ptr().cast(), needle.len()).is_null() }
}

/// A tile function also has kernel stage in the library table. Its imageblock needs a tile descriptor.
/// Stage inputs and linked functions likewise need state LIB_NEW cannot supply. AIR metadata strings
/// can run together in the bitcode string table. A false positive only defers speculative work until
/// the actual descriptor arrives. Never use this hint to classify a pipeline or change its request.
#[cfg(any(feature = "native-agx", test))]
fn default_compute_candidate(bitcode: &[u8]) -> bool {
    !bitcode.is_empty() && !bitcode.windows(4).enumerate().any(|(i, word)| {
        if word != b"air." {
            return false;
        }
        let tag = &bitcode[i + 4..];
        tag.starts_with(b"imageblock") || tag.starts_with(b"stage_in")
            || tag.starts_with(b"visible_function_") || tag.starts_with(b"intersection_function_table")
    })
}

/// x86Sim (native): the most kernels of one library LIB_NEW compiles ahead. A library with more (a framework's, most
/// of whose kernels an app never makes) compiles each kernel when its pipeline asks.
#[cfg_attr(not(feature = "native-agx"), allow(dead_code))]
const AHEAD_KERNELS: usize = 64;

/// x86Sim (native): the functions of a library, as (name, stage, declares function constants), whose CPS_NEW request
/// LIB_NEW can write: kernels without function constants, each by a name no other function of the library has
/// (FUNC_NEW refuses a shared one); none for a library of more than AHEAD_KERNELS of them.
#[cfg_attr(not(feature = "native-agx"), allow(dead_code))]
fn kernels_ahead<'a>(functions: impl Iterator<Item = (&'a str, FunctionStage, bool)>) -> Vec<&'a str> {
    let functions: Vec<_> = functions.collect();
    let shared = |name: &str| functions.iter().filter(|f| f.0 == name).count() > 1;
    let kernels: Vec<&str> = (functions.iter())
        .filter(|&&(name, stage, constants)| matches!(stage, FunctionStage::Kernel) && !constants && !shared(name))
        .map(|f| f.0)
        .collect();
    if kernels.len() > AHEAD_KERNELS {
        return Vec::new();
    }
    kernels
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// x86Sim: a kernel's function constant values as the native compiler's JSON state
/// (`tests/metal/native/compute.py`): `{"constants":[{"index"|"name", "type", "value"}]}`, the
/// type an `MTLDataType` and the value its bytes in hex.
/// x86Sim: a compute request's state record: its function constants and, for a `[[stage_in]]` kernel, its stage
/// input descriptor in raw Metal values (each layout by buffer index, each attribute by attribute index; a dynamic
/// stride is null), which the native compiler hands Apple's as its stage_input_descriptor.
fn compute_state(c: &FunctionConstantValues, stage_input: Option<&StageInputDescriptor>) -> String {
    let quote = |s: &str| {
        let mut q = String::from("\"");
        for ch in s.chars() {
            match ch {
                '"' | '\\' => q.extend(['\\', ch]),
                c if (c as u32) < 0x20 => q.push_str(&format!("\\u{:04x}", c as u32)),
                c => q.push(c),
            }
        }
        q.push('"');
        q
    };
    let item = |key: String, v: &FunctionConstantValue| {
        format!("{{{key},\"type\":{},\"value\":\"{}\"}}", v.ty.as_raw(), hex(&v.bytes))
    };
    let mut items: Vec<String> = c.by_index.iter().map(|(i, v)| item(format!("\"index\":{i}"), v)).collect();
    items.extend(c.by_name.iter().map(|(n, v)| item(format!("\"name\":{}", quote(n)), v)));
    let Some(d) = stage_input else {
        return format!("{{\"constants\":[{}]}}", items.join(","));
    };
    let layouts: Vec<String> = (d.layouts.iter())
        .map(|(i, l)| {
            let stride = l.stride.map_or("null".to_string(), |s| s.to_string());
            format!("{{\"index\":{i},\"stride\":{stride},\"step_function\":{},\"step_rate\":{}}}", l.step_function.as_raw(), l.step_rate)
        })
        .collect();
    let attributes: Vec<String> = (d.attributes.iter())
        .map(|(i, a)| format!("{{\"index\":{i},\"format\":{},\"offset\":{},\"buffer_index\":{}}}", a.format.as_raw(), a.offset, a.buffer_index))
        .collect();
    format!(
        "{{\"constants\":[{}],\"stage_input\":{{\"index_type\":{},\"index_buffer_index\":{},\"layouts\":[{}],\"attributes\":[{}]}}}}",
        items.join(","),
        d.index_type.as_raw(),
        d.index_buffer_index,
        layouts.join(","),
        attributes.join(",")
    )
}

/// FMT_HOLDS as metalhostd asks it, of a Private 2D texture of 8 x 8, one level, of each ETC2 and EAC format and three
/// others, read, read with views of other formats, read and written, and read and rendered: one line a format on
/// stdout. Each descriptor it answers 1 for is made by TEX_NEW (the answer and the make are one plan), and deleted.
/// MTLVK_TEST_FMT_HOLDS runs it alone.
fn selftest_fmt_holds(s: &mut State) -> Res<()> {
    const TYPE_2D: u32 = 2;
    const PRIVATE: u64 = 2 << 4;
    const IDENTITY: u32 = 0x0504_0302;
    const FORMATS: [u32; 13] = [170, 172, 174, 176, 178, 179, 180, 181, 182, 183, 130, 70, 71];
    const USAGES: [(&str, u64); 4] = [("read", 0x1), ("views", 0x1 | 0x10), ("written", 0x1 | 0x2), ("rendered", 0x1 | 0x4)];
    let desc = |w: &mut Wr, pf: u32, usage: u64| {
        w.u32(TYPE_2D).u32(pf).u64(8).u64(8).u64(1).u32(1).u32(1).u64(1).u64(PRIVATE).u64(usage).u32(IDENTITY).u32(1);
    };
    let (mut held, mut asked) = (0, 0);
    for (n, pf) in FORMATS.into_iter().enumerate() {
        let name = PixelFormat::try_from(pf).map_err(err("pixel format"))?;
        let mut line = format!("fmt holds: {name:?}");
        for (k, (what, usage)) in USAGES.into_iter().enumerate() {
            let mut w = Wr::default();
            desc(&mut w, pf, usage);
            let rep = s.handle(FMT_HOLDS, &w.0, None).ok_or("FMT_HOLDS: no answer")?;
            let holds = Rd::new(&rep).u32();
            asked += 1;
            line += &format!(" {what} {holds}");
            if holds == 0 {
                continue;
            }
            held += 1;
            let id = 0x7e70_0000 + (n * USAGES.len() + k) as u64;
            let mut w = Wr::default();
            w.u64(id);
            desc(&mut w, pf, usage);
            let rep = s.handle(TEX_NEW, &w.0, None).ok_or("TEX_NEW: no answer")?;
            if Rd::new(&rep).u32() as i32 != 0 {
                return Err(format!("FMT_HOLDS answered 1 for {name:?} {what}, and TEX_NEW refused it"));
            }
            let mut w = Wr::default();
            w.u64(id);
            s.handle(OBJ_DEL, &w.0, None);
        }
        println!("{line}");
    }
    println!("fmt holds: {held} of {asked} descriptors held directly, each made by TEX_NEW");
    Ok(())
}

/// `newTextureWithDescriptor:` of texture buffers through TEX_NEW, as metalhostd sends a device's or a heap's: one
/// Metal makes is made, over a buffer mtlvk places, and its bytes go in and come back; ones Metal refuses answer nil,
/// and the connection serves on.
fn selftest_texture_buffers(s: &mut State) -> Res<()> {
    const TEXTURE_BUFFER: u32 = 9;
    const R32_UINT: u32 = 53;
    const READ_WRITE: u64 = 0x1 | 0x2;
    let tex_new = |s: &mut State, id: u64, width: u64, height: u64, mips: u32| -> (i32, u64) {
        let mut w = Wr::default();
        w.u64(id).u32(TEXTURE_BUFFER).u32(R32_UINT).u64(width).u64(height).u64(1).u32(mips).u32(1).u64(1).u64(0).u64(READ_WRITE).u32(0x05040302).u32(1);
        let rep = s.handle(TEX_NEW, &w.0, None).unwrap();
        let mut r = Rd::new(&rep);
        let st = r.u32() as i32;
        let _ = r.u32();
        (st, r.u64())
    };
    let get = |s: &mut State, id: u64| -> Res<Vec<u8>> {
        let mut w = Wr::default();
        w.u64(id).u64(0).u64(0).u64(0).u64(64).u64(1).u64(1).u32(0).u32(0).u64(256).u64(256).u64(256);
        let rep = s.handle(TEX_GETBYTES, &w.0, None).unwrap();
        let mut r = Rd::new(&rep);
        if r.u32() as i32 != 0 {
            return Err(format!("texture buffer {id:#x}: TEX_GETBYTES failed"));
        }
        let _ = r.u32();
        let n = r.u64() as usize;
        Ok(r.bytes(n).to_vec())
    };
    let (st, rid) = tex_new(s, 0x40, 64, 1, 1);
    if st != 0 || rid == 0 {
        return Err(format!("texture buffer: TEX_NEW answered status {st}, resource ID {rid:#x}"));
    }
    let texels: Vec<u8> = (0..256u32).map(|i| (i * 7 + 3) as u8).collect();
    let mut w = Wr::default();
    w.u64(0x40).u64(0).u64(0).u64(0).u64(64).u64(1).u64(1).u32(0).u32(0).u64(256).u64(256).u64(256).bytes(&texels);
    s.handle(TEX_REPLACE, &w.0, None);
    if get(s, 0x40)? != texels {
        return Err("texture buffer: TEX_GETBYTES does not answer the bytes TEX_REPLACE wrote".into());
    }
    // what Metal refuses of a texture buffer's descriptor: a height or a level count other than 1, and more texels
    // than the device's texel buffers hold (refused before anything is allocated)
    for (id, width, height, mips) in [(0x41, 64, 2, 1), (0x42, 64, 1, 2), (0x43, 1 << 31, 1, 1)] {
        let (st, _) = tex_new(s, id, width, height, mips);
        if st == 0 {
            return Err(format!("texture buffer {id:#x} ({width}x{height}, {mips} levels): TEX_NEW made what Metal refuses"));
        }
        if s.objs.contains_key(&id) || s.idx.contains_key(&id) {
            return Err(format!("texture buffer {id:#x}: a refused TEX_NEW kept an object or an index"));
        }
    }
    // the connection serves on: the texture buffer made first still answers its bytes
    if get(s, 0x40)? != texels {
        return Err("texture buffer: its bytes changed after the refused makes".into());
    }
    let mut w = Wr::default();
    w.u64(0x40);
    s.handle(OBJ_DEL, &w.0, None);
    println!("texture buffers: TEX_NEW made one (resource ID {rid:#x}) and its bytes round-trip; 3 refused cleanly");
    Ok(())
}

/// Exercises the handlers on this GPU the way metalhostd drives them, with a memfd as the app's memory.
pub fn selftest(device: &Device) -> Res<()> {
    if let Some(path) = std::env::var_os("MTLVK_TEST_SUITE") {
        return suite::run(device, std::path::Path::new(&path));
    }
    #[cfg(feature = "native-agx")]
    if let Some(path) = std::env::var_os("MTLVK_TEST_IMAGE") {
        return image::run(device, std::path::Path::new(&path));
    }
    #[cfg(feature = "native-agx")]
    if let Some(path) = std::env::var_os("MTLVK_TEST_SIRI") {
        return siri::run(device, std::path::Path::new(&path));
    }
    #[cfg(feature = "native-agx")]
    if let Some(path) = std::env::var_os("MTLVK_TEST_COMPUTE") {
        return compute::run(device, std::path::Path::new(&path));
    }
    let (tx, rx) = std::sync::mpsc::channel::<(u32, Vec<u8>)>();
    let tx = Mutex::new(tx);
    let mut s = State::new(
        device.clone(),
        Arc::new(move |op, _, p| {
            let _ = tx.lock().unwrap().send((op, p));
        }),
    )?;
    s.log = true;
    let h = s.handle(HELLO, &[], None).unwrap();
    let mut r = Rd::new(&h);
    let (reg, _, _, _, nl) = (r.u64(), r.u64(), r.u64(), r.u32(), r.u32());
    println!("hello: registryID {reg:#x} name {}", String::from_utf8_lossy(r.bytes(nl as usize)));
    let (_, _, offers) = (r.u32(), r.u32(), r.u32());
    println!("hello: the GPU offers {offers:#x}");

    if std::env::var_os("MTLVK_TEST_FMT_HOLDS").is_some() {
        return selftest_fmt_holds(&mut s);
    }

    #[cfg(feature = "native-agx")]
    if let Some(path) = std::env::var_os("MTLVK_TEST_RENDER_SET") {
        let data = std::fs::read(path).map_err(err("read render set"))?;
        let mut rd = Rd::new(&data);
        let count = rd.u32();
        if count == 0 || count > 4096 {
            return Err("invalid render set count".into());
        }
        for index in 0..count {
            let mut vertex_only = false;
            for (part, op) in [LIB_NEW, FUNC_NEW, LIB_NEW, FUNC_NEW, RPS_NEW].into_iter().enumerate() {
                if part == 3 && vertex_only {
                    continue;
                }
                let len = rd.u32() as usize;
                if part == 2 && !rd.short && len == 0 {
                    vertex_only = true;
                    continue;
                }
                let msg = rd.bytes(len);
                if rd.short || len < 8 || len > 16 << 20 {
                    return Err(format!("invalid render set entry {index}"));
                }
                if op == RPS_NEW && (len < 24 || vertex_only != (msg[16..24] == [0; 8])) {
                    return Err(format!("invalid render set stages {index}"));
                }
                let reply = s.handle(op, msg, None).ok_or("missing pipeline reply")?;
                if reply.get(..4) != Some(&[0; 4]) {
                    return Err(format!("render set entry {index} op {op}"));
                }
                if op == RPS_NEW {
                    s.rps(Rd::new(msg).u64())?;
                }
            }
        }
        println!("native render set: {count} pipelines created");
        return Ok(());
    }

    selftest_texture_buffers(&mut s)?;
    selftest_fmt_holds(&mut s)?;
    let plane = std::env::var_os("MTLVK_TEST_PLANE").map(std::path::PathBuf::from);
    let half = plane.is_some() && std::env::var_os("MTLVK_PLANE_HALF").is_some();
    let bpp = if half { 8usize } else { 4 };
    // the app's buffer: a memfd mapped here (as metalhostd maps it), handed over by fd
    let len = 64 * 64 * bpp;
    // SAFETY: plain syscalls.
    let memfd = unsafe { libc::memfd_create(c"selftest".as_ptr(), 0) };
    unsafe { libc::ftruncate(memfd, (2 * len) as i64) };
    let app = unsafe { libc::mmap(std::ptr::null_mut(), 2 * len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, memfd, 0) } as *mut u8;
    let app = unsafe { std::slice::from_raw_parts_mut(app, 2 * len) };
    for (i, b) in app[..len].iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let mut w = Wr::default();
    w.u64(1).u64((2 * len) as u64).u64(0).u64(0).u32(1).u32(1);
    let rep = s.handle(BUF_NEW, &w.0, Some(unsafe { OwnedFd::from_raw_fd(libc::dup(memfd)) })).unwrap();
    let mut r = Rd::new(&rep);
    let (st, copied) = (r.u32() as i32, r.u32());
    println!("buffer: status {st} copied {copied} mirrored {}", s.mirrors.contains_key(&1));
    if st != 0 {
        return Err("BUF_NEW failed".into());
    }
    let vfx = std::env::var_os("MTLVK_TEST_VFX").map(std::path::PathBuf::from);
    if plane.is_some() && vfx.is_some() {
        return Err("choose either MTLVK_TEST_PLANE or MTLVK_TEST_VFX".into());
    }
    let split = vfx.is_some() || plane.is_some();
    let format = if half { 115 } else if split { 80 } else { 70 };
    let stencil = if plane.is_some() { 253 } else { 0 };
    // texture 64x64 BGRA8, RGBA8 or RGBA16Float, private, render target
    for (id, pf) in [(2, format), (5, 65), (6, stencil)] {
        if id != 2 && plane.is_none() {
            continue;
        }
        let mut w = Wr::default();
        w.u64(id).u32(2).u32(pf).u64(64).u64(64).u64(1).u32(1).u32(1).u64(1).u64(0x20).u64(0x4 | 0x1).u32(0x05040302).u32(1);
        if s.handle(TEX_NEW, &w.0, None).unwrap()[0] != 0 {
            return Err(format!("TEX_NEW failed: format {pf}"));
        }
    }
    let mut w = Wr::default();
    w.u64(3);
    s.handle(QUEUE_NEW, &w.0, None);
    let mut w = Wr::default();
    w.u64(4).u32(1).u32(0);
    s.handle(EVENT_NEW, &w.0, None);

    // cb: clear texture to (0.25, 0.5, 0.75, 1), copy it into the second half of the buffer, copy the first
    // half's first 16 bytes over its last 16 bytes, signal event 4 = 7
    let mut pass = Wr::default();
    for i in 0..MAX_COLOR {
        let id = if i == 0 { 2 } else if i == 1 && plane.is_some() { 5 } else { 0 };
        pass.u64(id).u32(0).u32(0).u32(0).u32(2).u32(1).u32(0);
        pass.f64(0.25).f64(0.5).f64(0.75).f64(1.0).u64(0).u32(0).u32(0);
    }
    for id in [0, if plane.is_some() { 6 } else { 0 }] {
        pass.u64(id).u32(0).u32(0).u32(0).u32(2).u32(1).u32(0).f64(0.0).f64(0.0).f64(0.0).f64(0.0).u64(0).u32(0).u32(0);
    }
    pass.u64(64).u64(64).u64(0).u64(1);
    let mut cmds = Wr::default();
    cmds.u32(C_RENDER_PASS).u32(pass.0.len() as u32).bytes(&pass.0);
    // Optional captured draw through the same wire path. Keep a border of the original clear.
    let readclear = std::env::var_os("MTLVK_TEST_READCLEAR");
    let mut count = 4;
    if readclear.is_some() || split {
        let sources = if let Some(dir) = &plane {
            let fragment = if half { "fca15dheba4" } else { "fca16feba4" };
            [("plane__vertex", dir.join("plane__vertex.metallib")), (fragment, dir.join(format!("{fragment}.metallib")))]
        } else if let Some(dir) = &vfx {
            [("Vfx", dir.join("Vfx.metallib")), ("Xc", dir.join("Xc.metallib"))]
        } else {
            let path = std::path::PathBuf::from(readclear.unwrap());
            [("read_surf_vert", path.clone()), ("attachment_clear_frag_lpf", path)]
        };
        for (i, (name, path)) in sources.iter().enumerate() {
            let id = 100 + i as u64;
            let lib = std::fs::read(path).map_err(err("read captured metallib"))?;
            let mut w = Wr::default();
            w.u64(id).u64(lib.len() as u64).bytes(&lib);
            if s.handle(LIB_NEW, &w.0, None).unwrap()[..4] != [0; 4] {
                return Err("captured LIB_NEW failed".into());
            }
            let mut w = Wr::default();
            w.u64(id + 2).u64(id).u32(name.len() as u32).u32(0).bytes(name.as_bytes());
            if s.handle(FUNC_NEW, &w.0, None).unwrap()[..4] != [0; 4] {
                return Err(format!("captured FUNC_NEW {name}"));
            }
        }
        let mut w = Wr::default();
        w.u64(104).u64(102).u64(103);
        // RenderBox keeps RG16Float in slot 1 but masks all its writes.
        for (pf, mask) in [(format, 15), (if plane.is_some() { 65 } else { 0 }, 0)] {
            w.u32(pf).u32(0).u32(1).u32(0).u32(0).u32(1).u32(0).u32(0).u32(mask).u32(0);
        }
        w.bytes(&[0; 6 * 40]);
        w.u32(0).u32(stencil).u32(1).u32(0).u32(0).u32(1).u32(0);
        if vfx.is_some() {
            w.u32(1).u32(1).u32(4).u32(1).u32(48).u32(1).u32(1);
            for (i, (fmt, off)) in [(31, 0), (29, 16), (29, 24), (27, 32)].into_iter().enumerate() {
                w.u32(i as u32).u32(fmt).u32(off).u32(1);
            }
        } else {
            w.u32(0).u32(0).u32(0);
        }
        s.handle(RPS_NEW, &w.0, None);
        s.rps(104)?;
        cmds.u32(C_RE_PIPELINE).u32(8).u64(104);
        cmds.u32(C_RE_SCISSOR).u32(32).u64(8).u64(8).u64(48).u64(48);
        count += 2;
        if plane.is_some() {
            // The four vertex IDs select 00, 10, 11, 01. VS slot 0 holds two axes, origin and depth.
            // FS slot 0 reads half4 at byte 28. Keep their offsets independent despite sharing buffer 1.
            app[128..140].copy_from_slice(&[0, 0, 1, 0, 2, 0, 0, 0, 2, 0, 3, 0]);
            app[512..1536].fill(0);
            for side in 0..2 {
                let vs = 512 + side * 256;
                let fs = 1024 + side * 256 + 28;
                for (i, value) in [1f32, 0., 0., 2., side as f32 - 1., -1., 2147483648.].into_iter().enumerate() {
                    app[vs + i * 4..vs + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
                }
                app[fs + side * 4 + 1] = 0x3c;
                app[fs + 7] = 0x3c;
            }
            for (stage, offset) in [(0, 512), (1, 1024)] {
                cmds.u32(C_RE_BUFFER).u32(24).u64(1).u64(offset).u32(stage).u32(0);
            }
            count += 2;
            // Left red, offset only the transform, then offset only the color to turn the right blue.
            for change in [None, Some((0, 768)), Some((1, 1280))] {
                if let Some((stage, offset)) = change {
                    cmds.u32(C_RE_BUFFER_OFFSET).u32(16).u64(offset).u32(stage).u32(0);
                    count += 1;
                }
                cmds.u32(C_RE_DRAW_INDEXED).u32(40).u32(3).u32(6).u32(0).u32(1).u64(1).u64(128).u32(0).u32(0);
                count += 1;
            }
        } else if vfx.is_some() {
            // Two indexed quads. Rebind the transform independently of the vertex stream.
            app[128..140].copy_from_slice(&[0, 0, 1, 0, 2, 0, 2, 0, 3, 0, 0, 0]);
            for side in 0..2 {
                let mat = 512 + side * 256;
                let vb = 1024 + side * 256;
                app[mat..mat + 64].fill(0);
                for (k, value) in [(0, 0.5f32), (5, 1.), (10, 1.), (12, side as f32 - 0.5), (15, 1.)] {
                    let at = mat + 4 * k;
                    app[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
                for (i, (x, y)) in [(-1f32, -1f32), (1., -1.), (1., 1.), (-1., 1.)].into_iter().enumerate() {
                    let at = vb + 48 * i;
                    app[at..at + 48].fill(0);
                    app[at..at + 4].copy_from_slice(&x.to_le_bytes());
                    app[at + 4..at + 8].copy_from_slice(&y.to_le_bytes());
                    app[at + 12..at + 16].copy_from_slice(&1f32.to_le_bytes());
                    app[at + 33 + side * 4] = 0x3c;
                    app[at + 39] = 0x3c;
                }
            }
            // Red on the right, move the same stream left, then change to blue on the right.
            for (vb, mat) in [(1024, 768), (1024, 512), (1280, 768)] {
                for (index, off) in [(1, vb), (2, mat)] {
                    cmds.u32(C_RE_BUFFER).u32(24).u64(1).u64(off as u64).u32(0).u32(index);
                }
                cmds.u32(C_RE_DRAW_INDEXED).u32(40).u32(3).u32(6).u32(0).u32(1).u64(1).u64(128).u32(0).u32(0);
                count += 3;
            }
        } else {
            cmds.u32(C_RE_DRAW).u32(20).u32(4).u32(0).u32(4).u32(1).u32(0);
            count += 1;
        }
    }
    let mut tb = Wr::default();
    tb.u64(2).u32(0).u32(0).u64(0).u64(0).u64(0).u64(64).u64(64).u64(1).u64(1).u64(len as u64).u64((64 * bpp) as u64).u64(len as u64).u64(0);
    cmds.u32(C_COPY_TB).u32(tb.0.len() as u32).bytes(&tb.0);
    let mut bb = Wr::default();
    bb.u64(1).u64(0).u64(1).u64((len - 16) as u64).u64(16);
    cmds.u32(C_COPY_BB).u32(bb.0.len() as u32).bytes(&bb.0);
    let mut sg = Wr::default();
    sg.u64(4).u64(7);
    cmds.u32(C_SIGNAL).u32(sg.0.len() as u32).bytes(&sg.0);
    // isim: MTLVK_BENCH=<draws>x<command buffers>: the API path's cost per draw, through the same wire handler, before
    // the checked command buffer below (which clears and redraws, so the pixel checks are unchanged)
    if let Some(spec) = std::env::var("MTLVK_BENCH").ok().filter(|_| vfx.is_some() || plane.is_some()) {
        // without the selftest's line per command, which would be most of what it measures
        let log = std::mem::replace(&mut s.log, false);
        bench(&mut s, &rx, &pass.0, plane.is_some(), &spec)?;
        s.log = log;
    }
    let mut w = Wr::default();
    w.u64(3).u64(10).u32(count).u32(0).bytes(&cmds.0);
    s.handle(CB_COMMIT, &w.0, None);
    let (op, p) = rx.recv_timeout(std::time::Duration::from_secs(10)).map_err(err("completion"))?;
    let mut r = Rd::new(&p);
    let (cb, status, error) = (r.u64(), r.u32(), r.u32());
    println!("completion: op {op} cb {cb} status {status} error {error}");
    if status != 4 {
        return Err("command buffer failed".into());
    }
    let px = &app[len..len + bpp];
    println!("cleared texel via memfd: {px:?}");
    // the device rounds the clear colour its own way (metal2vulkan-degrade-device-color-conversion): +-1 per channel
    let clear = if split { [191u8, 128, 64, 255] } else { [64, 128, 191, 255] };
    if (half && px != [0, 0x34, 0, 0x38, 0, 0x3a, 0, 0x3c]) || (!half && px.iter().zip(clear).any(|(&g, w)| g.abs_diff(w) > 1)) {
        return Err(format!("texel {px:?}"));
    }
    if count > 4 {
        let source = if plane.is_some() { "RenderBox plane" } else { "QuartzCore" };
        for (i, pixel) in app[len..].chunks_exact(bpp).enumerate() {
            let (x, y) = (i % 64, i / 64);
            let inside = (8..56).contains(&x) && (8..56).contains(&y);
            let expected = match (inside, split, x < 32) {
                (false, _, _) => px,
                (true, false, _) => &[0; 4],
                (true, true, true) if half => &[0, 0x3c, 0, 0, 0, 0, 0, 0x3c],
                (true, true, false) if half => &[0, 0, 0, 0, 0, 0x3c, 0, 0x3c],
                (true, true, true) => &[0, 0, 255, 255],
                (true, true, false) => &[255, 0, 0, 255],
            };
            if pixel != expected {
                let mut tiles = std::collections::BTreeMap::new();
                for (i, p) in app[len..].chunks_exact(bpp).enumerate() {
                    let (x, y) = (i % 64, i / 64);
                    let rect = tiles.entry(p).or_insert((x, y, x, y, 0));
                    *rect = (rect.0.min(x), rect.1.min(y), rect.2.max(x), rect.3.max(y), rect.4 + 1);
                }
                for (p, (left, top, right, bottom, n)) in tiles.iter().take(8) {
                    eprintln!("{source}: {p:?} {n} pixels within ({left},{top})..({right},{bottom})");
                }
                return Err(format!("{source} draw ({x},{y}): {pixel:?}, expected {expected:?}"));
            }
        }
        if plane.is_some() {
            let len = 64 * 64 * 4;
            let mut w = Wr::default();
            w.u64(5).u64(0).u64(0).u64(0).u64(64).u64(64).u64(1).u32(0).u32(0).u64(256).u64(len as u64).u64(len as u64);
            let rep = s.handle(TEX_GETBYTES, &w.0, None).unwrap();
            // RG16Float clear (0.25, 0.5), little endian. Check every masked pixel.
            if rep.len() != len + 16 || rep[16..].chunks_exact(4).any(|p| p != [0, 0x34, 0, 0x38]) {
                return Err("RenderBox plane: masked RG16Float attachment changed or readback failed".into());
            }
            println!("RenderBox plane: masked RG16Float attachment intact");
        }
        println!("{source} draw: 4096 pixels including scissor border ok");
    }
    if app[len - 16..len] != app[0..16] {
        return Err("buffer copy not visible".into());
    }
    let mut w = Wr::default();
    w.u64(4);
    let v = u64::from_le_bytes(s.handle(EVENT_GET, &w.0, None).unwrap()[..8].try_into().unwrap());
    println!("event value: {v}");
    if v != 7 {
        return Err("event".into());
    }
    // replaceRegion / getBytes round trip on the private texture
    let src: Vec<u8> = (0..16 * bpp).map(|i| i as u8).collect();
    let row = (4 * bpp) as u64;
    let mut w = Wr::default();
    w.u64(2).u64(8).u64(8).u64(0).u64(4).u64(4).u64(1).u32(0).u32(0).u64(row).u64(row * 4).u64(row * 4).bytes(&src);
    s.handle(TEX_REPLACE, &w.0, None);
    let mut w = Wr::default();
    w.u64(2).u64(8).u64(8).u64(0).u64(4).u64(4).u64(1).u32(0).u32(0).u64(row).u64(row * 4).u64(row * 4);
    let rep = s.handle(TEX_GETBYTES, &w.0, None).unwrap();
    if rep[16..] != src[..] {
        return Err(format!("getBytes {:?}", &rep[16..32]));
    }
    println!("replaceRegion/getBytes round trip ok");

    // x86Sim Speed 1c: IOSurface row pitch must survive VRAM copy-back.
    // Arm64 home is 1206 wide: tight rows are 4824 bytes, IOSurface/ring stride is 4864 (64-byte
    // aligned). A write that uses width*4 into that buffer shows as thin diagonal lines when the
    // ring is read with the real stride (pad/4 = 10 px of shift per row). The x86 device is 1179
    // wide (4716 tight vs 4736 aligned): same class of bug, smaller pad. This probe uses the arm64
    // sizes and checks every row's content and that the 40-byte pad is untouched.
    {
        const W: u64 = 1206;
        const H: u64 = 900; // >= VRAM_MIN_PIXELS (1e6) so the VRAM proxy path runs
        const BPR: u64 = 4864; // align64(1206*4)
        const TIGHT: u64 = W * 4;
        const PAD: u64 = BPR - TIGHT; // 40
        assert_eq!(PAD, 40);
        let bytes = (BPR * H) as usize;
        let memfd = unsafe { libc::memfd_create(c"stride".as_ptr(), 0) };
        unsafe { libc::ftruncate(memfd, bytes as i64) };
        let base = unsafe { libc::mmap(std::ptr::null_mut(), bytes, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, memfd, 0) } as *mut u8;
        let surf = unsafe { std::slice::from_raw_parts_mut(base, bytes) };
        surf.fill(0xCD);
        let mut w = Wr::default();
        w.u64(0x101).u64(bytes as u64).u64(0).u64(0).u32(1).u32(1);
        let rep = s.handle(BUF_NEW, &w.0, Some(unsafe { OwnedFd::from_raw_fd(libc::dup(memfd)) })).unwrap();
        if Rd::new(&rep).u32() != 0 {
            return Err("stride BUF_NEW failed".into());
        }
        // TEX_NEW_BUF: id, buffer, texdesc, offset, bytesPerRow, iosurface=1, planar=0
        // BGRA8Unorm=80, Type2D=2, Shared=0, usage RenderTarget|ShaderRead = 0x4|0x1
        let mut w = Wr::default();
        w.u64(0x102).u64(0x101).u32(2).u32(80).u64(W).u64(H).u64(1).u32(1).u32(1).u64(1).u64(0).u64(0x4 | 0x1).u32(0x05040302).u32(1).u64(0).u64(BPR).u32(1).u32(0);
        let rep = s.handle(TEX_NEW_BUF, &w.0, None).unwrap();
        if rep[0] != 0 {
            return Err(format!("stride TEX_NEW_BUF failed: {:?}", &rep[..4.min(rep.len())]));
        }
        if !s.proxies.contains_key(&0x102) {
            return Err("stride: expected VRAM proxy for 1206x900 IOSurface render target".into());
        }
        let mut w = Wr::default();
        w.u64(0x103);
        s.handle(QUEUE_NEW, &w.0, None);
        // Clear the (proxied) texture to opaque red in BGRA = (0, 0, 255, 255)
        let mut pass = Wr::default();
        for i in 0..MAX_COLOR {
            pass.u64(if i == 0 { 0x102 } else { 0 }).u32(0).u32(0).u32(0).u32(2).u32(1).u32(0);
            pass.f64(1.0).f64(0.0).f64(0.0).f64(1.0).u64(0).u32(0).u32(0);
        }
        for _ in 0..2 {
            pass.u64(0).u32(0).u32(0).u32(0).u32(0).u32(0).u32(0).f64(0.0).f64(0.0).f64(0.0).f64(0.0).u64(0).u32(0).u32(0);
        }
        pass.u64(W).u64(H).u64(0).u64(1);
        let mut cmds = Wr::default();
        cmds.u32(C_RENDER_PASS).u32(pass.0.len() as u32).bytes(&pass.0);
        let mut w = Wr::default();
        w.u64(0x103).u64(0x11).u32(1).u32(0).bytes(&cmds.0);
        s.handle(CB_COMMIT, &w.0, None);
        let (op, p) = rx.recv_timeout(std::time::Duration::from_secs(30)).map_err(err("stride completion"))?;
        let mut r = Rd::new(&p);
        let (cb, status, error) = (r.u64(), r.u32(), r.u32());
        println!("stride completion: op {op} cb {cb} status {status} error {error}");
        if status != 4 {
            return Err("stride command buffer failed".into());
        }
        let mut bad_px = 0u64;
        let mut bad_pad = 0u64;
        for y in 0..H {
            let row = (y * BPR) as usize;
            for x in 0..W {
                let o = row + (x * 4) as usize;
                let px = [surf[o], surf[o + 1], surf[o + 2], surf[o + 3]];
                // BGRA clear red; allow +-1 on the converted channel
                if px[0] > 1 || px[1] > 1 || px[2] < 254 || px[3] < 254 {
                    bad_px += 1;
                    if bad_px <= 3 {
                        println!("stride bad texel ({x},{y}) BGRA={px:?}");
                    }
                }
            }
            for p in 0..PAD {
                if surf[row + TIGHT as usize + p as usize] != 0xCD {
                    bad_pad += 1;
                }
            }
        }
        println!("stride 1206x{H} bpr {BPR}: {bad_px} wrong texels, {bad_pad} pad bytes overwritten (want 0, 0)");
        if bad_px != 0 || bad_pad != 0 {
            return Err(format!("stride mismatch: {bad_px} wrong texels, {bad_pad} pad bytes clobbered (tight write into padded IOSurface)"));
        }
        unsafe {
            libc::munmap(base.cast(), bytes);
            libc::close(memfd);
        }
        println!("IOSurface VRAM copy-back stride 1206/4864 ok");
    }
    // A sampled-only IOSurface texture (a layer's backing store) is kept in VRAM: what the GPU reads of it follows
    // the guest's CPU writes to the surface, at the next command buffer that reads it and through getBytes
    {
        const W: u64 = 1024;
        const H: u64 = 1024;
        const BPR: u64 = W * 4;
        const PASSES: u32 = 400;
        let bytes = (BPR * H) as usize;
        let memfd = unsafe { libc::memfd_create(c"sampled".as_ptr(), 0) };
        unsafe { libc::ftruncate(memfd, (2 * bytes) as i64) };
        let base = unsafe { libc::mmap(std::ptr::null_mut(), 2 * bytes, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, memfd, 0) } as *mut u8;
        let (surf, other) = unsafe { std::slice::from_raw_parts_mut(base, 2 * bytes) }.split_at_mut(bytes);
        surf.fill(0x11);
        let mut w = Wr::default();
        w.u64(0x201).u64((2 * bytes) as u64).u64(0).u64(0).u32(1).u32(1);
        s.handle(BUF_NEW, &w.0, Some(unsafe { OwnedFd::from_raw_fd(libc::dup(memfd)) }));
        let mut w = Wr::default();
        w.u64(0x203).u64((2 * bytes) as u64).u64(0).u64(0).u32(0).u32(0);
        s.handle(BUF_NEW, &w.0, None);
        // Two sampled surfaces in distinct ranges of one allocation and an alias of the first.
        for (id, offset) in [(0x202, 0), (0x205, bytes as u64), (0x206, 0)] {
            let mut w = Wr::default();
            w.u64(id).u64(0x201).u32(2).u32(80).u64(W).u64(H).u64(1).u32(1).u32(1).u64(1).u64(0).u64(0x1).u32(0x05040302).u32(1).u64(offset).u64(BPR).u32(1).u32(0);
            if s.handle(TEX_NEW_BUF, &w.0, None).unwrap()[0] != 0 || !s.proxies.get(&id).is_some_and(|p| p.host_written) {
                return Err(format!("sampled: expected a host-written VRAM proxy for {id:#x}"));
            }
        }
        // Copy both textures into buffer 0x203 in the same command buffer.
        let read_back = |s: &mut State, cb: u64, source: u64| -> Res<[u8; 2]> {
            let mut cmds = Wr::default();
            for (id, offset) in [(source, 0), (0x205, bytes as u64)] {
                let mut body = Wr::default();
                body.u64(id).u32(0).u32(0).u64(0).u64(0).u64(0).u64(W).u64(H).u64(1).u64(0x203).u64(offset).u64(BPR).u64(BPR * H);
                cmds.u32(C_COPY_TB).u32(body.0.len() as u32).bytes(&body.0);
            }
            let mut w = Wr::default();
            w.u64(0x103).u64(cb).u32(2).u32(0).bytes(&cmds.0);
            s.handle(CB_COMMIT, &w.0, None);
            let (_, p) = rx.recv_timeout(std::time::Duration::from_secs(30)).map_err(err("sampled completion"))?;
            let mut r = Rd::new(&p);
            let (_, status) = (r.u64(), r.u32());
            if status != 4 {
                return Err("sampled command buffer failed".into());
            }
            let c = s.buf(0x203)?.contents().ok_or("no contents")?;
            let sample = bytes / 2 + 5;
            // SAFETY: one byte inside each of the two images copied above.
            Ok(unsafe { [*c.as_ptr().add(sample), *c.as_ptr().add(bytes + sample)] })
        };
        let [first, _] = read_back(&mut s, 0x21, 0x202)?;
        surf[bytes / 2..bytes / 2 + 16].fill(0x22);
        other[bytes / 2..bytes / 2 + 16].fill(0x55);
        let before = device.counters().metrics().submissions;
        let [changed, second] = read_back(&mut s, 0x22, 0x202)?;
        let submissions = device.counters().metrics().submissions - before;
        println!("two changed sampled surfaces: {changed:#x}, {second:#x}, {submissions} submissions including readback");
        if second != 0x55 || submissions != 2 {
            return Err("sampled surfaces did not refresh in one submission".into());
        }
        let [unchanged, _] = read_back(&mut s, 0x23, 0x202)?;
        let changes = s.proxies.get(&0x202).map(|p| p.refresh.changes.get());
        surf[bytes / 2..bytes / 2 + 16].fill(0x33);
        let mut w = Wr::default();
        w.u64(0x202).u64(0).u64(H / 2).u64(0).u64(4).u64(1).u64(1).u32(0).u32(0).u64(16).u64(16).u64(16);
        let got = s.handle(TEX_GETBYTES, &w.0, None).unwrap();
        println!("sampled surface: read {first:#x}, after a CPU write {changed:#x}, again {unchanged:#x} (changes in a row {changes:?}), getBytes after another {:#x}", got[16 + 5]);
        if (first, changed, unchanged, changes, got[16 + 5]) != (0x11, 0x22, 0x22, Some(0), 0x33) {
            return Err("sampled surface: the VRAM texture does not follow the surface's bytes".into());
        }
        // getBytes refreshed VRAM to 0x33. Returning to the previous CPU contents
        // must refresh again, even though the last command buffer saw those bytes.
        surf[bytes / 2..bytes / 2 + 16].fill(0x22);
        let [restored, _] = read_back(&mut s, 0x28, 0x202)?;
        surf[bytes / 2..bytes / 2 + 16].fill(0x77);
        let [alias, _] = read_back(&mut s, 0x29, 0x206)?;
        surf[bytes / 2..bytes / 2 + 16].fill(0x22);
        let [original, _] = read_back(&mut s, 0x2a, 0x202)?;
        println!("sampled surface after getBytes {restored:#x}, alias {alias:#x}, original {original:#x}");
        if (restored, alias, original) != (0x22, 0x77, 0x22) {
            return Err("stale sampled surface after getBytes or an alias upload".into());
        }
        // reached only through an argument buffer or a heap (C_TOUCH, no command naming it): refreshed all the same
        // (the hash taken at that commit is the surface's new one, and a later read sees the bytes without another)
        surf[bytes / 2..bytes / 2 + 16].fill(0x44);
        let mut x = Wr::default();
        x.u32(1).u32(0).u64(0x202);
        let mut cmds = Wr::default();
        cmds.u32(C_TOUCH).u32(x.0.len() as u32).bytes(&x.0);
        let mut w = Wr::default();
        w.u64(0x103).u64(0x26).u32(1).u32(0).bytes(&cmds.0);
        s.handle(CB_COMMIT, &w.0, None);
        let (_, p) = rx.recv_timeout(std::time::Duration::from_secs(30)).map_err(err("touch completion"))?;
        let status = Rd::new(&p[8..]).u32();
        let hashed = s.proxies.get(&0x202).and_then(|p| p.refresh.hash.get()) == Some(bytes_hash(surf));
        let [after, _] = read_back(&mut s, 0x27, 0x202)?;
        println!("sampled surface reached only through C_TOUCH: status {status}, refreshed at that commit {hashed}, then reads {after:#x}");
        if status != 4 || !hashed || after != 0x44 {
            return Err("sampled surface reached through C_TOUCH: not refreshed".into());
        }
        // a render target made over the same surface later cannot share the sampled texture (no RenderTarget usage,
        // the runtime refuses the pass): it draws into the surface, and the sampled texture then shows what it drew
        let mut w = Wr::default();
        w.u64(0x204).u64(0x201).u32(2).u32(80).u64(W).u64(H).u64(1).u32(1).u32(1).u64(1).u64(0).u64(0x4 | 0x1).u32(0x05040302).u32(1).u64(0).u64(BPR).u32(1).u32(0);
        if s.handle(TEX_NEW_BUF, &w.0, None).unwrap()[0] != 0 {
            return Err("render target over the sampled surface: TEX_NEW_BUF failed".into());
        }
        let mut pass = Wr::default();
        for i in 0..MAX_COLOR {
            pass.u64(if i == 0 { 0x204 } else { 0 }).u32(0).u32(0).u32(0).u32(2).u32(1).u32(0);
            pass.f64(0.0).f64(1.0).f64(0.0).f64(1.0).u64(0).u32(0).u32(0);
        }
        for _ in 0..2 {
            pass.u64(0).u32(0).u32(0).u32(0).u32(0).u32(0).u32(0).f64(0.0).f64(0.0).f64(0.0).f64(0.0).u64(0).u32(0).u32(0);
        }
        pass.u64(W).u64(H).u64(0).u64(1);
        let mut cmds = Wr::default();
        cmds.u32(C_RENDER_PASS).u32(pass.0.len() as u32).bytes(&pass.0);
        let mut w = Wr::default();
        w.u64(0x103).u64(0x24).u32(1).u32(0).bytes(&cmds.0);
        s.handle(CB_COMMIT, &w.0, None);
        let (_, p) = rx.recv_timeout(std::time::Duration::from_secs(30)).map_err(err("render target completion"))?;
        let status = Rd::new(&p[8..]).u32();
        // a green clear: the byte read back (byte 1 of a BGRA texel) is 255
        let [drawn, _] = read_back(&mut s, 0x25, 0x202)?;
        println!("render target over the sampled surface: status {status}, the sampled texture reads {drawn:#x} where it drew");
        if status != 4 || drawn < 0xfe {
            return Err("render target over a sampled surface: not drawn, or not seen by the sampled texture".into());
        }
        // A surface written while its sampled texture's bytes were hashed long ago: 0x207 draws the second plane in VRAM and
        // copies it back, 0x208 samples it in another format, out of a VRAM texture of its own (0x205, made again, shares
        // 0x207's); 0x204 draws the first plane in place and 0x202 samples it; 0x20a draws the lower half of that plane
        // through a second buffer over the surface, 0x209. A command buffer committed while the drawing is still on the GPU
        // reads what it drew, and so does one committed after it.
        let mut w = Wr::default();
        w.u64(0x205);
        s.handle(OBJ_DEL, &w.0, None);
        for (id, usage, format) in [(0x207u64, 0x4u64, 80u32), (0x208, 0x1, 81), (0x205, 0x1, 80)] {
            let mut w = Wr::default();
            w.u64(id).u64(0x201).u32(2).u32(format).u64(W).u64(H).u64(1).u32(1).u32(1).u64(1).u64(0).u64(usage).u32(0x05040302).u32(1).u64(bytes as u64).u64(BPR).u32(1).u32(0);
            if s.handle(TEX_NEW_BUF, &w.0, None).unwrap()[0] != 0 || s.proxies.get(&id).is_none_or(|p| p.host_written != (id != 0x207)) {
                return Err(format!("written surface: expected a VRAM proxy for {id:#x}"));
            }
        }
        let half = bytes as u64 / 2;
        let mut w = Wr::default();
        w.u64(0x209).u64(half).u64(0).u64(half).u32(1).u32(1);
        s.handle(BUF_NEW, &w.0, Some(unsafe { OwnedFd::from_raw_fd(libc::dup(memfd)) }));
        let mut w = Wr::default();
        w.u64(0x20a).u64(0x209).u32(2).u32(80).u64(W).u64(H / 2).u64(1).u32(1).u32(1).u64(1).u64(0).u64(0x4).u32(0x05040302).u32(1).u64(0).u64(BPR).u32(1).u32(0);
        if s.handle(TEX_NEW_BUF, &w.0, None).unwrap()[0] != 0 {
            return Err("written surface: no target over the half".into());
        }
        for (target, source, first_cb, height, passes) in [(0x207u64, 0x208u64, 0x30u64, H, PASSES), (0x204, 0x202, 0x40, H, PASSES), (0x20a, 0x202, 0x50, H / 2, PASSES / 4)] {
            let [before, _] = read_back(&mut s, first_cb, source)?;
            let mut reads = Vec::new();
            for (n, green) in [(0u64, 1.0), (1, 0.0)] {
                let mut cmds = Wr::default();
                // enough passes that the drawing is still pending when the next command buffer is committed
                for i in 0..passes {
                    let mut pass = Wr::default();
                    for a in 0..MAX_COLOR {
                        pass.u64(if a == 0 { target } else { 0 }).u32(0).u32(0).u32(0).u32(2).u32(1).u32(0);
                        pass.f64(0.0).f64(if i + 1 == passes { green } else { 0.5 }).f64(0.0).f64(1.0).u64(0).u32(0).u32(0);
                    }
                    for _ in 0..2 {
                        pass.u64(0).u32(0).u32(0).u32(0).u32(0).u32(0).u32(0).f64(0.0).f64(0.0).f64(0.0).f64(0.0).u64(0).u32(0).u32(0);
                    }
                    pass.u64(W).u64(height).u64(0).u64(1);
                    cmds.u32(C_RENDER_PASS).u32(pass.0.len() as u32).bytes(&pass.0);
                }
                let mut w = Wr::default();
                w.u64(0x103).u64(first_cb + 1 + 3 * n).u32(passes).u32(0).bytes(&cmds.0);
                s.handle(CB_COMMIT, &w.0, None);
                let mut cmds = Wr::default();
                let mut body = Wr::default();
                body.u64(source).u32(0).u32(0).u64(0).u64(0).u64(0).u64(W).u64(H).u64(1).u64(0x203).u64(0).u64(BPR).u64(BPR * H);
                cmds.u32(C_COPY_TB).u32(body.0.len() as u32).bytes(&body.0);
                let mut w = Wr::default();
                w.u64(0x103).u64(first_cb + 2 + 3 * n).u32(1).u32(0).bytes(&cmds.0);
                let pending = rx.try_recv().is_err();
                s.handle(CB_COMMIT, &w.0, None);
                for _ in 0..2 {
                    let (_, p) = rx.recv_timeout(std::time::Duration::from_secs(60)).map_err(err("written surface completion"))?;
                    if Rd::new(&p[8..]).u32() != 4 {
                        return Err("written surface: a command buffer failed".into());
                    }
                }
                // SAFETY: a green byte inside the image copied above.
                let behind = unsafe { *s.buf(0x203)?.contents().ok_or("no contents")?.as_ptr().add(bytes / 2 + 5) };
                let [later, _] = read_back(&mut s, first_cb + 3 + 3 * n, source)?;
                reads.push((pending, behind, later));
            }
            println!("surface written through {target:#x}, sampled through {source:#x}: {before:#x}, then (drawing pending, read behind it, read later) {reads:x?}");
            if reads.iter().zip([0xffu8, 0]).any(|(&(pending, behind, later), want)| !pending || behind != want || later != want) {
                return Err(format!("written surface: {source:#x} misses what was drawn through {target:#x}"));
            }
        }
        for id in [0x20au64, 0x208, 0x207, 0x204, 0x206, 0x205, 0x202, 0x209, 0x203, 0x201] {
            let mut w = Wr::default();
            w.u64(id);
            s.handle(OBJ_DEL, &w.0, None);
        }
        unsafe {
            libc::munmap(base.cast(), 2 * bytes);
            libc::close(memfd);
        }
        println!("IOSurface sampled texture refresh ok");
    }
    selftest_mirror_merge(device)?;
    waits::selftest(device)?;
    waits::selftest_abandon(device)?;
    selftest_shared_samplers(device, &mut s)
}

/// x86Sim (PR #351): a mirror copied back after a command buffer (`Mirror::to_host`) brings back what the GPU wrote
/// and keeps what the guest's CPU wrote to the pages while the command buffer ran, in other cache lines, in the same
/// cache line as a GPU write, and in a last line shorter than 64 bytes. The command buffer waits on an event the
/// test signals after its CPU writes, so they land between the copy to the GPU and the copy back.
/// MTLVK_BENCH: `cbs` command buffers of `draws` indexed quads each with the captured QuartzCore Vfx pipeline (or the
/// RenderBox plane), in the command mix Core Animation sends (per draw: the vertex stream and the transform rebound,
/// then the draw; every 16 draws the pipeline and scissor again), at most three in flight. Prints the wall and
/// thread CPU time of the CB_COMMIT handler per draw, commit to completion and the GPU's time.
fn bench(s: &mut State, rx: &std::sync::mpsc::Receiver<(u32, Vec<u8>)>, pass: &[u8], plane: bool, spec: &str) -> Res<()> {
    let mut it = spec.split('x');
    let draws: u32 = it.next().and_then(|v| v.parse().ok()).unwrap_or(200).clamp(1, 100_000);
    let cbs: u32 = it.next().and_then(|v| v.parse().ok()).unwrap_or(300).clamp(1, 1_000_000);
    let mut cmds = Wr::default();
    cmds.u32(C_RENDER_PASS).u32(pass.len() as u32).bytes(pass);
    let mut count = 1u32;
    for i in 0..draws {
        if i % 16 == 0 {
            cmds.u32(C_RE_PIPELINE).u32(8).u64(104);
            cmds.u32(C_RE_SCISSOR).u32(32).u64(8).u64(8).u64(48).u64(48);
            count += 2;
        }
        let side = (i & 1) as u64;
        if plane {
            for (stage, base) in [(0u32, 512u64), (1, 1024)] {
                cmds.u32(C_RE_BUFFER).u32(24).u64(1).u64(base + side * 256).u32(stage).u32(0);
            }
        } else {
            cmds.u32(C_RE_BUFFER).u32(24).u64(1).u64(1024 + side * 256).u32(0).u32(1);
            cmds.u32(C_RE_BUFFER).u32(24).u64(1).u64(512 + side * 256).u32(0).u32(2);
        }
        cmds.u32(C_RE_DRAW_INDEXED).u32(40).u32(3).u32(6).u32(0).u32(1).u64(1).u64(128).u32(0).u32(0);
        count += 3;
    }
    cmds.u32(C_RE_END).u32(0);
    count += 1;
    let warm = (cbs / 10).min(20);
    let (mut wall, mut cpu, mut lat, mut gpu) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut rec, mut fin, mut com) = (0u64, 0u64, 0u64);
    let mut sent: HashMap<u64, u64> = HashMap::new();
    let recv_one = |sent: &mut HashMap<u64, u64>, lat: &mut Vec<u64>, gpu: &mut Vec<u64>| -> Res<()> {
        let (op, p) = rx.recv_timeout(std::time::Duration::from_secs(20)).map_err(err("bench completion"))?;
        let now = crate::prof::now_ns();
        let mut r = Rd::new(&p);
        let (id, status, _) = (r.u64(), r.u32(), r.u32());
        let (gs, ge) = (r.f64(), r.f64());
        if op != EV_CB_DONE || status != 4 {
            return Err(format!("bench command buffer {id:#x}: op {op} status {status}"));
        }
        if let Some(t) = sent.remove(&id) {
            if id >= 0x1000 + warm as u64 {
                lat.push(now - t);
                gpu.push(((ge - gs) * 1e9) as u64);
            }
        }
        Ok(())
    };
    let t_all = std::time::Instant::now();
    let mut t_steady = None;
    for k in 0..cbs {
        if sent.len() >= 3 {
            recv_one(&mut sent, &mut lat, &mut gpu)?;
        }
        let id = 0x1000 + k as u64;
        let mut w = Wr::default();
        w.u64(3).u64(id).u32(count).u32(0).bytes(&cmds.0);
        if k == warm {
            t_steady = Some(std::time::Instant::now());
        }
        let (t0, c0) = (crate::prof::now_ns(), crate::prof::thread_cpu_ns());
        s.handle(CB_COMMIT, &w.0, None);
        let (t1, c1) = (crate::prof::now_ns(), crate::prof::thread_cpu_ns());
        sent.insert(id, t1);
        if k >= warm {
            wall.push(t1 - t0);
            cpu.push(c1 - c0);
            if let Some(p) = s.prof.as_ref() {
                (rec, fin, com) = (rec + p.cb.record_ns, fin + p.cb.finish_ns, com + p.cb.commit_ns);
            }
        }
    }
    while !sent.is_empty() {
        recv_one(&mut sent, &mut lat, &mut gpu)?;
    }
    let steady = t_steady.map(|t| t.elapsed().as_secs_f64()).unwrap_or(t_all.elapsed().as_secs_f64());
    let n = wall.len().max(1) as f64;
    let d = draws as f64;
    let ms = |v: &mut Vec<u64>, p: usize| -> f64 {
        v.sort_unstable();
        v.get((v.len() * p / 100).min(v.len().saturating_sub(1))).copied().unwrap_or(0) as f64 / 1e6
    };
    let avg = |v: &Vec<u64>| v.iter().sum::<u64>() as f64 / n;
    let (wall_avg, cpu_avg) = (avg(&wall), avg(&cpu));
    println!(
        "bench: {draws} draws x {} cbs ({} wire bytes/cb, {:.1} B/draw, {count} commands/cb){}",
        cbs - warm,
        cmds.0.len() + 24,
        cmds.0.len() as f64 / d,
        if plane { " RenderBox plane" } else { " QuartzCore Vfx" }
    );
    println!(
        "bench: handler ns/draw avg {:.0} p50 {:.0} p95 {:.0} min {:.0} | thread cpu ns/draw avg {:.0} p50 {:.0}",
        wall_avg / d,
        ms(&mut wall, 50) * 1e6 / d,
        ms(&mut wall, 95) * 1e6 / d,
        ms(&mut wall, 0) * 1e6 / d,
        cpu_avg / d,
        ms(&mut cpu, 50) * 1e6 / d
    );
    if rec > 0 {
        println!("bench: ns/draw record {:.0} finish {:.0} commit {:.0}", rec as f64 / n / d, fin as f64 / n / d, com as f64 / n / d);
    }
    println!(
        "bench: commit->done ms p50 {:.3} p95 {:.3} | gpu ms/cb p50 {:.3} ({:.0} ns/draw) | steady {:.0} draws/s ({:.1} cbs/s) | cpu-bound ceiling {:.0} draws/s",
        ms(&mut lat, 50),
        ms(&mut lat, 95),
        ms(&mut gpu, 50),
        ms(&mut gpu, 50) * 1e6 / d,
        (cbs - warm) as f64 * d / steady,
        (cbs - warm) as f64 / steady,
        1e9 / (wall_avg / d)
    );
    eprintln!("bench: {}", crate::prof::lane_line());
    Ok(())
}

fn selftest_mirror_merge(device: &Device) -> Res<()> {
    const LEN: usize = 4096 + 20;
    // (start, end) of what each side writes; the GPU's fills are 4-byte aligned, as vkCmdFillBuffer needs
    const GPU: [(usize, usize); 3] = [(64, 80), (1024, 2048), (4100, LEN)];
    const CPU: [(usize, usize, u8); 3] = [(80, 96, 0x22), (3001, 3010, 0x33), (4096, 4100, 0x44)];
    let (tx, rx) = std::sync::mpsc::channel::<(u32, Vec<u8>)>();
    let tx = Mutex::new(tx);
    let mut s = State::new(
        device.clone(),
        Arc::new(move |op, _, p| {
            let _ = tx.lock().unwrap().send((op, p));
        }),
    )?;
    s.no_import = true;
    s.handle(HELLO, &[], None);
    // SAFETY: plain syscalls; the mapping is unmapped below.
    let memfd = unsafe { libc::memfd_create(c"merge".as_ptr(), 0) };
    unsafe { libc::ftruncate(memfd, LEN as i64) };
    let base = unsafe { libc::mmap(std::ptr::null_mut(), LEN, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, memfd, 0) } as *mut u8;
    let host = |i: usize| unsafe { std::ptr::read_volatile(base.add(i)) };
    let set = |a: usize, b: usize, v: u8| (a..b).for_each(|i| unsafe { std::ptr::write_volatile(base.add(i), v) });
    set(0, LEN, 0x11);
    let mut w = Wr::default();
    w.u64(0x301).u64(LEN as u64).u64(0).u64(0).u32(1).u32(1);
    // SAFETY: a dup of the memfd, owned by the handler.
    let rep = s.handle(BUF_NEW, &w.0, Some(unsafe { OwnedFd::from_raw_fd(libc::dup(memfd)) })).unwrap();
    if Rd::new(&rep).i32() != 0 || !s.mirrors.contains_key(&0x301) {
        return Err("mirror merge: BUF_NEW did not make a mirror".into());
    }
    let mut w = Wr::default();
    w.u64(0x302);
    s.handle(QUEUE_NEW, &w.0, None);
    let mut w = Wr::default();
    w.u64(0x303).u32(1).u32(0);
    s.handle(EVENT_NEW, &w.0, None);
    let mut cmds = Wr::default();
    let mut wt = Wr::default();
    wt.u64(0x303).u64(1);
    cmds.u32(C_WAIT).u32(wt.0.len() as u32).bytes(&wt.0);
    for (a, b) in GPU {
        let mut f = Wr::default();
        f.u64(0x301).u64(a as u64).u64((b - a) as u64).u32(0xAA);
        cmds.u32(C_FILL).u32(f.0.len() as u32).bytes(&f.0);
    }
    let mut w = Wr::default();
    w.u64(0x302).u64(0x304).u32(1 + GPU.len() as u32).u32(0).bytes(&cmds.0);
    s.handle(CB_COMMIT, &w.0, None);
    for (a, b, v) in CPU {
        set(a, b, v);
    }
    let mut w = Wr::default();
    w.u64(0x303).u64(1);
    s.handle(EVENT_SET, &w.0, None);
    let (_, p) = rx.recv_timeout(std::time::Duration::from_secs(20)).map_err(err("mirror merge completion"))?;
    let mut r = Rd::new(&p);
    let (_, status) = (r.u64(), r.u32());
    let (mut lost_gpu, mut lost_cpu, mut other) = (0, 0, 0);
    for i in 0..LEN {
        let (g, c) = (GPU.iter().any(|&(a, b)| (a..b).contains(&i)), CPU.iter().find(|&&(a, b, _)| (a..b).contains(&i)));
        match (g, c) {
            (true, _) if host(i) != 0xAA => lost_gpu += 1,
            (false, Some(&(_, _, v))) if host(i) != v => lost_cpu += 1,
            (false, None) if host(i) != 0x11 => other += 1,
            _ => {}
        }
    }
    unsafe {
        libc::munmap(base.cast(), LEN);
        libc::close(memfd);
    }
    // MTLVK_MIRROR_CHANGED=0 copies the whole mirror back, over the CPU's writes: they are lost there
    println!("mirror merge: status {status}, GPU bytes lost {lost_gpu}, CPU bytes lost {lost_cpu}{}, others changed {other}", if *MIRROR_CHANGED { "" } else { " (expected: MTLVK_MIRROR_CHANGED=0)" });
    let lost_cpu = if *MIRROR_CHANGED { lost_cpu } else { 0 };
    if status != 4 || lost_gpu + lost_cpu + other != 0 {
        return Err(format!("mirror merge: status {status}, {lost_gpu} GPU bytes and {lost_cpu} CPU bytes lost, {other} others changed"));
    }
    Ok(())
}

/// x86Sim (issue #295): sampler objects of one descriptor share one state and index, on one connection and across
/// two; a descriptor that differs in anything the GPU reads (here the LOD clamp) has its own; the state goes with its
/// last object, and a connection's end gives back what its objects held.
fn selftest_shared_samplers(device: &Device, s: &mut State) -> Res<()> {
    let sampler = |s: &mut State, id: u64, lod_max: f32| -> Res<u64> {
        let mut w = Wr::default();
        w.u64(id).u32(1).u32(1).u32(0).u32(0).u32(0).u32(0).u32(0).u32(1).bytes(&0f32.to_le_bytes()).bytes(&lod_max.to_le_bytes()).u32(0).u32(1).u32(0).u32(0);
        let rep = s.handle(SAMPLER_NEW, &w.0, None).ok_or("no SAMPLER_NEW reply")?;
        let mut r = Rd::new(&rep);
        let (st, _) = (r.u32() as i32, r.u32());
        if st != 0 {
            return Err(format!("SAMPLER_NEW {id:#x} failed"));
        }
        Ok(r.u64())
    };
    let del = |s: &mut State, id: u64| {
        let mut w = Wr::default();
        w.u64(id);
        s.handle(OBJ_DEL, &w.0, None);
    };
    let base = index_use();
    let (a, b, c) = (sampler(s, 900, 8.0)?, sampler(s, 901, 8.0)?, sampler(s, 902, 4.0)?);
    let mut other = State::new(device.clone(), Arc::new(|_, _, _| {}))?;
    let d = sampler(&mut other, 900, 8.0)?;
    let now = index_use();
    println!("shared samplers: ids {a:#x} {b:#x} {c:#x} {d:#x}; {now}");
    if a != b || a != d || a == c {
        return Err("equal sampler descriptors do not share one state, or different ones do".into());
    }
    if now.sampler_used != base.sampler_used + 2 || now.sampler_objects != base.sampler_objects + 4 || now.sampler_states != base.sampler_states + 2 {
        return Err(format!("shared samplers: {base} before, {now} after four objects of two descriptors"));
    }
    del(s, 900);
    del(s, 901);
    if index_use().sampler_states != base.sampler_states + 2 {
        return Err("a shared sampler state went while another connection's object held it".into());
    }
    drop(other);
    del(s, 902);
    let end = index_use();
    if (end.sampler_used, end.sampler_objects, end.sampler_states) != (base.sampler_used, base.sampler_objects, base.sampler_states) {
        return Err(format!("shared samplers not given back: {base} before, {end} after"));
    }
    println!("shared samplers: given back ({end})");
    Ok(())
}

/// Stage 4 on this GPU through the handlers: library, functions (with constants), pipelines, compute
/// dispatches over memfd-imported buffers, setBytes, threadgroup memory, a buffer of GPU addresses.
pub fn selftest_compute(device: &Device, metallib: &[u8]) -> Res<()> {
    let (tx, rx) = std::sync::mpsc::channel::<(u32, Vec<u8>)>();
    let tx = Mutex::new(tx);
    let mut s = State::new(
        device.clone(),
        Arc::new(move |op, _, p| {
            let _ = tx.lock().unwrap().send((op, p));
        }),
    )?;
    s.log = true;
    let mut w = Wr::default();
    w.u64(100).u64(metallib.len() as u64).bytes(metallib);
    let rep = s.handle(LIB_NEW, &w.0, None).unwrap();
    if rep[0..4] != [0, 0, 0, 0] {
        return Err("LIB_NEW failed".into());
    }
    let func = |s: &mut State, id: u64, name: &str, consts: &[(u32, u32, Vec<u8>)]| -> Res<()> {
        let mut w = Wr::default();
        w.u64(id).u64(100).u32(name.len() as u32).u32(consts.len() as u32).bytes(name.as_bytes());
        for (i, t, b) in consts {
            w.u32(*i).u32(*t).u32(b.len() as u32).u32(0).bytes(b);
        }
        let rep = s.handle(FUNC_NEW, &w.0, None).unwrap();
        if rep[0..4] != [0, 0, 0, 0] {
            return Err(format!("FUNC_NEW {name}"));
        }
        let mut w = Wr::default();
        w.u64(id + 1).u64(id).u32(0).u32(0);
        let rep = s.handle(CPS_NEW, &w.0, None).unwrap();
        let mut r = Rd::new(&rep);
        let (st, tew, max) = (r.u32(), r.u32(), r.u32());
        println!("pipeline {name}: status {st} threadExecutionWidth {tew} maxTotalThreadsPerThreadgroup {max}");
        if st != 0 {
            Err(format!("CPS_NEW {name}"))
        } else {
            Ok(())
        }
    };
    func(&mut s, 200, "vadd", &[])?;
    // MTLDataTypeFloat = 3, Bool = 53, Int = 29
    func(&mut s, 210, "fconst", &[(0, 3, 2.5f32.to_le_bytes().to_vec()), (1, 53, vec![1]), (2, 29, 3i32.to_le_bytes().to_vec())])?;
    func(&mut s, 220, "reduce_sum", &[])?;
    func(&mut s, 230, "via_ptr", &[])?;

    const N: usize = 1024;
    let mk = |s: &mut State, id: u64, n: usize, init: &dyn Fn(usize) -> f32| -> Res<&'static mut [f32]> {
        // SAFETY: plain syscalls; the mapping is leaked for the test.
        let fd = unsafe { libc::memfd_create(c"selftest".as_ptr(), 0) };
        unsafe { libc::ftruncate(fd, (n * 4) as i64) };
        let p = unsafe { libc::mmap(std::ptr::null_mut(), n * 4, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) } as *mut f32;
        let v = unsafe { std::slice::from_raw_parts_mut(p, n) };
        for (i, x) in v.iter_mut().enumerate() {
            *x = init(i);
        }
        let mut w = Wr::default();
        w.u64(id).u64((n * 4) as u64).u64(0).u64(0).u32(1).u32(1);
        let rep = s.handle(BUF_NEW, &w.0, Some(unsafe { OwnedFd::from_raw_fd(fd) })).unwrap();
        if rep[0..4] != [0, 0, 0, 0] {
            return Err("BUF_NEW".into());
        }
        Ok(v)
    };
    let a = mk(&mut s, 301, N, &|i| i as f32)?;
    let b = mk(&mut s, 302, N, &|i| 2.0 * i as f32)?;
    let c = mk(&mut s, 303, N, &|_| -1.0)?;
    let d = mk(&mut s, 304, N, &|_| -1.0)?;
    let e = mk(&mut s, 306, N, &|_| -1.0)?;
    let gpu_of = |s: &State, id: u64| s.buf(id).unwrap().gpu_address();
    let mut w = Wr::default();
    w.u64(400);
    s.handle(QUEUE_NEW, &w.0, None);

    let mut cmds = Wr::default();
    let mut n = 0u32;
    let mut cmd = |k: u32, body: &Wr| {
        cmds.u32(k).u32(body.0.len() as u32).bytes(&body.0);
        n += 1;
    };
    let mut x = Wr::default();
    x.u32(0).u32(0);
    cmd(C_CS_BEGIN, &x);
    let mut x = Wr::default();
    x.u64(201);
    cmd(C_CS_PIPELINE, &x);
    for (i, id) in [301u64, 302, 303].iter().enumerate() {
        let mut x = Wr::default();
        x.u64(*id).u64(0).u32(i as u32).u32(0);
        cmd(C_CS_BUFFER, &x);
    }
    let mut x = Wr::default();
    x.u32(0).u32(0).u64(N as u64).u64(1).u64(1).u64(64).u64(1).u64(1);
    cmd(C_CS_DISPATCH, &x);
    // fconst: d = -(a * 2.5 + 3)
    let mut x = Wr::default();
    x.u64(211);
    cmd(C_CS_PIPELINE, &x);
    let mut x = Wr::default();
    x.u64(301).u64(0).u32(0).u32(0);
    cmd(C_CS_BUFFER, &x);
    let mut x = Wr::default();
    x.u64(304).u64(0).u32(1).u32(0);
    cmd(C_CS_BUFFER, &x);
    let mut x = Wr::default();
    x.u32(0).u32(0).u64(N as u64).u64(1).u64(1).u64(64).u64(1).u64(1);
    cmd(C_CS_DISPATCH, &x);
    // via_ptr through setBytes: {src = gpu(a), dst = gpu(e), count}
    let mut x = Wr::default();
    x.u64(231);
    cmd(C_CS_PIPELINE, &x);
    let mut ptrs = Wr::default();
    ptrs.u64(gpu_of(&s, 301)).u64(gpu_of(&s, 306)).u32(N as u32).u32(0);
    let mut x = Wr::default();
    x.u32(0).u32(ptrs.0.len() as u32).bytes(&ptrs.0);
    cmd(C_CS_BYTES, &x);
    for (id, usage) in [(301u64, 1u32), (306, 2)] {
        let mut x = Wr::default();
        x.u64(id).u32(usage).u32(0);
        cmd(C_CS_USE, &x);
    }
    let mut x = Wr::default();
    x.u32(0).u32(0).u64(N as u64).u64(1).u64(1).u64(64).u64(1).u64(1);
    cmd(C_CS_DISPATCH, &x);
    cmd(C_CS_END, &Wr::default());
    let mut w = Wr::default();
    w.u64(400).u64(500).u32(n).u32(0).bytes(&cmds.0);
    s.handle(CB_COMMIT, &w.0, None);
    let (_, p) = rx.recv_timeout(std::time::Duration::from_secs(20)).map_err(err("completion"))?;
    let mut r = Rd::new(&p);
    let (_, status) = (r.u64(), r.u32());
    if status != 4 {
        return Err(format!("compute command buffer status {status}"));
    }
    let bad_add = (0..N).filter(|&i| c[i] != a[i] + b[i]).count();
    let bad_fc = (0..N).filter(|&i| d[i] != -(a[i] * 2.5 + 3.0)).count();
    let bad_ptr = (0..N).filter(|&i| e[i] != a[i] * 2.0 + 1.0).count();
    println!("vadd: {bad_add} wrong; fconst: {bad_fc} wrong (d[1] = {}); via_ptr: {bad_ptr} wrong (e[1] = {})", d[1], e[1]);
    if bad_add + bad_fc + bad_ptr != 0 {
        return Err("compute results".into());
    }

    // x86Sim (issue #197): sample_tex copies a texture's first 4x4 texels into a buffer through a sampler (nearest,
    // clamped to the edge), after an optional render pass in the same command buffer.
    func(&mut s, 240, "sample_tex", &[])?;
    let mut w = Wr::default();
    w.u64(600).u32(0).u32(0).u32(0).u32(0).u32(0).u32(0).u32(0).u32(1).bytes(&0f32.to_le_bytes()).bytes(&f32::MAX.to_le_bytes()).u32(0).u32(1).u32(0);
    if s.handle(SAMPLER_NEW, &w.0, None).unwrap()[0..4] != [0, 0, 0, 0] {
        return Err("SAMPLER_NEW failed".into());
    }
    let sample = |s: &mut State, pass: Option<&Wr>, tex: u64, out: u64, cb: u64| -> Res<()> {
        let mut cmds = Wr::default();
        let mut n = 0u32;
        let mut cmd = |k: u32, body: &Wr| {
            cmds.u32(k).u32(body.0.len() as u32).bytes(&body.0);
            n += 1;
        };
        if let Some(pass) = pass {
            cmd(C_RENDER_PASS, pass);
        }
        let mut x = Wr::default();
        x.u32(0).u32(0);
        cmd(C_CS_BEGIN, &x);
        let mut x = Wr::default();
        x.u64(241);
        cmd(C_CS_PIPELINE, &x);
        let mut x = Wr::default();
        x.u64(tex).u32(0).u32(0);
        cmd(C_CS_TEXTURE, &x);
        let mut x = Wr::default();
        x.u64(600).u32(0).u32(0).bytes(&0f32.to_le_bytes()).bytes(&0f32.to_le_bytes());
        cmd(C_CS_SAMPLER, &x);
        let mut x = Wr::default();
        x.u64(out).u64(0).u32(0).u32(0);
        cmd(C_CS_BUFFER, &x);
        let mut x = Wr::default();
        x.u32(0).u32(0).u64(4).u64(4).u64(1).u64(4).u64(4).u64(1);
        cmd(C_CS_DISPATCH, &x);
        cmd(C_CS_END, &Wr::default());
        let mut w = Wr::default();
        w.u64(400).u64(cb).u32(n).u32(0).bytes(&cmds.0);
        s.handle(CB_COMMIT, &w.0, None);
        let (_, p) = rx.recv_timeout(std::time::Duration::from_secs(20)).map_err(err("completion"))?;
        let mut r = Rd::new(&p);
        let (_, status) = (r.u64(), r.u32());
        if status != 4 {
            Err(format!("sample_tex command buffer {cb} status {status}"))
        } else {
            Ok(())
        }
    };
    // the 4x4 texels sample_tex wrote for a texture `width` wide that are not `want` (to 1/255)
    let wrong = |out: &[f32], width: usize, want: [f32; 4]| -> usize { (0..16).filter(|i| (0..4).any(|c| (out[((i / 4) * width + i % 4) * 4 + c] - want[c]).abs() > 1.0 / 255.0)).count() };

    // A texture made with a swizzle is read through it: RGBA8Unorm texels (0.2, 0.4, 0.8, 1) through
    // [blue, one, red, alpha] (MTLTextureSwizzle: zero 0, one 1, red 2, green 3, blue 4, alpha 5).
    let mut w = Wr::default();
    w.u64(610).u32(2).u32(70).u64(4).u64(4).u64(1).u32(1).u32(1).u64(1).u64(0x20).u64(0x1).u32(4 | 1 << 8 | 2 << 16 | 5 << 24).u32(1);
    if s.handle(TEX_NEW, &w.0, None).unwrap()[0] != 0 {
        return Err("swizzle TEX_NEW failed".into());
    }
    let mut w = Wr::default();
    w.u64(610).u64(0).u64(0).u64(0).u64(4).u64(4).u64(1).u32(0).u32(0).u64(16).u64(64).u64(64).bytes(&[51u8, 102, 204, 255].repeat(16));
    s.handle(TEX_REPLACE, &w.0, None);
    let o = mk(&mut s, 307, 64, &|_| -1.0)?;
    sample(&mut s, None, 610, 307, 501)?;
    let bad = wrong(o, 4, [0.8, 1.0, 0.2, 1.0]);
    println!("descriptor swizzle [blue, one, red, alpha]: texel {:?}, {bad} wrong", &o[..4]);
    if bad != 0 {
        return Err("a texture descriptor's swizzle is not read through".into());
    }

    // An app's drawable is a render target only; a texture made later over the same surface shares its VRAM
    // texture and is sampled, so it reads what the first one drew.
    const W: u64 = 1206;
    const H: u64 = 900; // >= VRAM_MIN_PIXELS
    const BPR: u64 = 4864;
    // SAFETY: plain syscalls; the surface's pages are only mtlvk's here.
    let fd = unsafe { libc::memfd_create(c"surface".as_ptr(), 0) };
    unsafe { libc::ftruncate(fd, (BPR * H) as i64) };
    let mut w = Wr::default();
    w.u64(700).u64(BPR * H).u64(0).u64(0).u32(1).u32(1);
    if s.handle(BUF_NEW, &w.0, Some(unsafe { OwnedFd::from_raw_fd(fd) })).unwrap()[0..4] != [0, 0, 0, 0] {
        return Err("surface BUF_NEW failed".into());
    }
    // BGRA8Unorm over the surface (iosurface = 1): RenderTarget, then RenderTarget | ShaderRead
    for (id, usage) in [(701u64, 0x4u64), (702, 0x4 | 0x1)] {
        let mut w = Wr::default();
        w.u64(id).u64(700).u32(2).u32(80).u64(W).u64(H).u64(1).u32(1).u32(1).u64(1).u64(0).u64(usage).u32(0x05040302).u32(1);
        w.u64(0).u64(BPR).u32(1).u32(0);
        if s.handle(TEX_NEW_BUF, &w.0, None).unwrap()[0] != 0 {
            return Err(format!("surface TEX_NEW_BUF {id} failed"));
        }
    }
    if !s.proxy_keys.contains_key(&701) || s.proxy_keys.get(&701) != s.proxy_keys.get(&702) {
        return Err("expected the two textures over one surface to share a VRAM texture".into());
    }
    // clear the first to (1, 0, 0, 1), then sample the second
    let mut pass = Wr::default();
    for i in 0..MAX_COLOR {
        pass.u64(if i == 0 { 701 } else { 0 }).u32(0).u32(0).u32(0).u32(2).u32(1).u32(0);
        pass.f64(1.0).f64(0.0).f64(0.0).f64(1.0).u64(0).u32(0).u32(0);
    }
    for _ in 0..2 {
        pass.u64(0).u32(0).u32(0).u32(0).u32(0).u32(0).u32(0).f64(0.0).f64(0.0).f64(0.0).f64(0.0).u64(0).u32(0).u32(0);
    }
    pass.u64(W).u64(H).u64(0).u64(1);
    let o = mk(&mut s, 308, 4 * W as usize * 4, &|_| -1.0)?;
    sample(&mut s, Some(&pass), 702, 308, 502)?;
    let bad = wrong(o, W as usize, [1.0, 0.0, 0.0, 1.0]);
    println!("sampled texture over a render-target-only drawable's surface: texel {:?}, {bad} wrong", &o[..4]);
    if bad != 0 {
        return Err("a texture sharing a render-target-only VRAM texture reads nothing".into());
    }
    selftest_reach(device, metallib)
}

/// x86Sim (PR #330): with every buffer mirrored (`no_import`, MTLVK_NO_IMPORT), a buffer the GPU reaches only
/// through an address must still be copied around the command buffer: via_ptr reads `src` and writes `dst` through
/// the addresses in its buffer(0). The CPU rewrites `src` after BUF_NEW (the GPU must see the new values) and the
/// GPU's writes to `dst` must reach the CPU. One command buffer per way of reaching them; a control case where
/// nothing reports them must see the stale copy (else the mirror path is not what is being tested).
fn selftest_reach(device: &Device, metallib: &[u8]) -> Res<()> {
    #[derive(Clone, Copy, PartialEq)]
    enum How {
        /// the argument buffer bound, `src`/`dst` in a C_TOUCH: what metalhostd sends for an argument buffer's slots
        /// and for a used heap's resources
        Touch,
        /// as Touch, `dst` reported as a texture over it (an argument buffer's texture slot)
        TouchTex,
        /// the argument buffer bound, `src`/`dst` declared with useResource (CS_USE)
        Use,
        /// the addresses in setBytes, nothing declared
        Bytes,
        /// the argument buffer bound, nothing reported
        Nothing,
    }
    const N: usize = 256;
    let cases: [(&str, u32, How, bool); 6] = [
        ("argument buffer, slots reported (C_TOUCH)", 2, How::Touch, true),
        ("a texture over dst reported (C_TOUCH), its buffer copied", 2, How::TouchTex, true),
        ("useResource (CS_USE)", 2, How::Use, true),
        ("addresses in setBytes, no useResource", 2, How::Bytes, true),
        ("older client (HELLO version 1), nothing reported", 1, How::Nothing, true),
        ("control: version 2, nothing reported (stale expected)", 2, How::Nothing, false),
    ];
    let mut failed = Vec::new();
    for (ci, &(name, version, how, fresh)) in cases.iter().enumerate() {
        // MTLVK_MIRROR_ALL=1 copies every mirror: the control sees fresh data too
        let fresh = fresh || *MIRROR_ALL;
        let (tx, rx) = std::sync::mpsc::channel::<(u32, Vec<u8>)>();
        let tx = Mutex::new(tx);
        let mut s = State::new(
            device.clone(),
            Arc::new(move |op, _, p| {
                let _ = tx.lock().unwrap().send((op, p));
            }),
        )?;
        s.no_import = true;
        let mut w = Wr::default();
        w.u32(version).u32(std::process::id());
        let hello = s.handle(HELLO, &w.0, None).unwrap();
        let mut r = Rd::new(&hello);
        r.bytes(28);
        let nl = r.u32();
        r.bytes(nl as usize);
        if r.u32() & FEATURE_TOUCH == 0 {
            return Err("HELLO does not offer FEATURE_TOUCH".into());
        }
        let mut w = Wr::default();
        w.u64(100).u64(metallib.len() as u64).bytes(metallib);
        if s.handle(LIB_NEW, &w.0, None).unwrap()[0..4] != [0; 4] {
            return Err("LIB_NEW failed".into());
        }
        let mut w = Wr::default();
        w.u64(230).u64(100).u32(7).u32(0).bytes(b"via_ptr");
        if s.handle(FUNC_NEW, &w.0, None).unwrap()[0..4] != [0; 4] {
            return Err("FUNC_NEW via_ptr".into());
        }
        let mut w = Wr::default();
        w.u64(231).u64(230).u32(0).u32(0);
        if s.handle(CPS_NEW, &w.0, None).unwrap()[0..4] != [0; 4] {
            return Err("CPS_NEW via_ptr".into());
        }
        let mk = |s: &mut State, id: u64, len: usize| -> Res<&'static mut [u8]> {
            // SAFETY: plain syscalls; the mapping is leaked for the test.
            let fd = unsafe { libc::memfd_create(c"selftest".as_ptr(), 0) };
            unsafe { libc::ftruncate(fd, len as i64) };
            let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) } as *mut u8;
            let mut w = Wr::default();
            w.u64(id).u64(len as u64).u64(0).u64(0).u32(1).u32(1);
            if s.handle(BUF_NEW, &w.0, Some(unsafe { OwnedFd::from_raw_fd(fd) })).unwrap()[0..4] != [0; 4] {
                return Err("BUF_NEW".into());
            }
            Ok(unsafe { std::slice::from_raw_parts_mut(p, len) })
        };
        let f32s = |b: &'static mut [u8]| unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut f32, b.len() / 4) };
        let (src, dst, args) = (301u64, 302u64, 303u64);
        let sv = f32s(mk(&mut s, src, N * 4)?);
        let dv = f32s(mk(&mut s, dst, N * 4)?);
        let av = mk(&mut s, args, 24)?;
        if how == How::TouchTex {
            // R32Float, 256x1, shader-read, over dst
            let mut w = Wr::default();
            w.u64(304).u64(dst).u32(2).u32(55).u64(N as u64).u64(1).u64(1).u32(1).u32(1).u64(1).u64(0).u64(1).u32(0x05040302).u32(1);
            w.u64(0).u64((N * 4) as u64).u32(0).u32(0);
            if s.handle(TEX_NEW_BUF, &w.0, None).unwrap()[0..4] != [0; 4] {
                return Err("TEX_NEW_BUF over dst".into());
            }
        }
        if ![src, dst, args].iter().all(|id| s.mirrors.contains_key(id)) {
            return Err("MTLVK_NO_IMPORT: a buffer was not mirrored".into());
        }
        let gpu_of = |s: &State, id: u64| s.buf(id).unwrap().gpu_address();
        let mut ptrs = Wr::default();
        ptrs.u64(gpu_of(&s, src)).u64(gpu_of(&s, dst)).u32(N as u32).u32(0);
        // CPU writes after BUF_NEW (which copied the then-zero pages to the GPU): only a copy at the commit shows them
        for (i, x) in sv.iter_mut().enumerate() {
            *x = 3.0 * i as f32 + 7.0;
        }
        dv.fill(-1.0);
        av.copy_from_slice(&ptrs.0);
        let mut w = Wr::default();
        w.u64(400);
        s.handle(QUEUE_NEW, &w.0, None);
        let mut cmds = Wr::default();
        let mut n = 0u32;
        let mut cmd = |k: u32, body: &Wr| {
            cmds.u32(k).u32(body.0.len() as u32).bytes(&body.0);
            n += 1;
        };
        let mut x = Wr::default();
        x.u32(0).u32(0);
        cmd(C_CS_BEGIN, &x);
        let mut x = Wr::default();
        x.u64(231);
        cmd(C_CS_PIPELINE, &x);
        let mut x = Wr::default();
        if how == How::Bytes {
            x.u32(0).u32(ptrs.0.len() as u32).bytes(&ptrs.0);
            cmd(C_CS_BYTES, &x);
        } else {
            x.u64(args).u64(0).u32(0).u32(0);
            cmd(C_CS_BUFFER, &x);
        }
        if how == How::Use {
            for (id, usage) in [(src, 1u32), (dst, 2)] {
                let mut x = Wr::default();
                x.u64(id).u32(usage).u32(0);
                cmd(C_CS_USE, &x);
            }
        }
        let mut x = Wr::default();
        x.u32(0).u32(0).u64(N as u64).u64(1).u64(1).u64(64).u64(1).u64(1);
        cmd(C_CS_DISPATCH, &x);
        cmd(C_CS_END, &Wr::default());
        if how == How::Touch || how == How::TouchTex {
            // as metalhostd appends it: after the encoders, with an id already deleted (ignored)
            let mut x = Wr::default();
            x.u32(3).u32(0).u64(src).u64(if how == How::Touch { dst } else { 304 }).u64(0xdead);
            cmd(C_TOUCH, &x);
        }
        let mut w = Wr::default();
        w.u64(400).u64(500 + ci as u64).u32(n).u32(0).bytes(&cmds.0);
        s.handle(CB_COMMIT, &w.0, None);
        let (_, p) = rx.recv_timeout(std::time::Duration::from_secs(20)).map_err(err("completion"))?;
        let mut r = Rd::new(&p);
        let (_, status) = (r.u64(), r.u32());
        let wrong = (0..N).filter(|&i| dv[i] != sv[i] * 2.0 + 1.0).count();
        let ok = status == 4 && (wrong == 0) == fresh;
        println!("reach: {name}: status {status}, {wrong}/{N} wrong (dst[1] = {}, {} expected): {}", dv[1], if fresh { "0" } else { "all" }, if ok { "ok" } else { "FAIL" });
        if !ok {
            failed.push(name);
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(format!("buffers reached through an address, mirrored: {}", failed.join("; ")))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn draw_refusal_fails_the_buffer() {
        use super::State;
        assert_eq!(State::drawn(Ok(())), Ok(()));
        assert_eq!(State::render_skip(false, "plane"), Ok(false));
        let err = metal2vulkan_runtime::Error::NoDirectDriverLoading;
        let reason = format!("draw refused: {err}");
        assert!(State::drawn(Err(err)).unwrap_err().ends_with(&reason));
        // the diagnostic knobs (MTLVK_SKIP_PSO, MTLVK_SKIP_FRAG) leave draws out on the plain build only
        let skip = State::render_skip(true, "plane");
        if cfg!(feature = "native-agx") {
            assert_eq!(skip, Err("native AGX requires every draw, would skip plane".into()));
        } else {
            assert_eq!(skip, Ok(true));
        }
    }

    /// The lookup of dynamic libraries by install name, and the refusals of a stage's dynamic libraries.
    mod dynamic_libraries {
        use super::super::{drops_dynamic_library, dynamic_by_install_name, dynamic_refusal, BTreeSet, LibraryType, FUNC_NEW, OBJ_DEL};

        /// (id, type, install name) of a library, as `dynamic_by_install_name` takes it.
        fn held(id: u64, ty: LibraryType, name: Option<&str>) -> (u64, LibraryType, Option<&str>, u64) {
            (id, ty, name, id)
        }

        #[test]
        fn an_install_name_finds_the_dynamic_library_of_that_name() {
            let found = dynamic_by_install_name([
                held(7, LibraryType::Dynamic, Some("liba.metallib")),
                held(3, LibraryType::Executable, None),
                held(9, LibraryType::Dynamic, Some("libb.metallib")),
            ]);
            assert_eq!(found.get("liba.metallib"), Some(&(7, 7)));
            assert_eq!(found.get("libb.metallib"), Some(&(9, 9)));
            assert_eq!(found.len(), 2);
            assert!(!found.contains_key("libc.metallib"));
        }

        #[test]
        fn of_several_dynamic_libraries_of_one_install_name_the_lowest_id_is_found() {
            // in any order, as a HashMap of objects gives them
            for order in [[12, 5, 30], [30, 12, 5], [5, 30, 12]] {
                let found = dynamic_by_install_name(order.map(|id| held(id, LibraryType::Dynamic, Some("libd.metallib"))));
                assert_eq!(found.get("libd.metallib"), Some(&(5, 5)), "{order:?}");
            }
        }

        #[test]
        fn only_a_dynamic_library_is_found_by_its_install_name() {
            // an executable library named as a dependency is not what Metal loads for it; a dynamic library needs a name
            let found = dynamic_by_install_name([
                held(1, LibraryType::Executable, Some("libd.metallib")),
                held(2, LibraryType::Dynamic, None),
            ]);
            assert!(found.is_empty());
            let found = dynamic_by_install_name([
                held(1, LibraryType::Executable, Some("libd.metallib")),
                held(4, LibraryType::Dynamic, Some("libd.metallib")),
            ]);
            assert_eq!(found.get("libd.metallib"), Some(&(4, 4)));
        }

        #[test]
        fn only_letting_go_of_a_dynamic_library_waits_for_the_pipelines() {
            let mut held = BTreeSet::from([5, 1 << 40]);
            assert!(!drops_dynamic_library(&mut held, OBJ_DEL, 0, &6u64.to_le_bytes()), "another object");
            assert!(!drops_dynamic_library(&mut held, OBJ_DEL, 1, &5u64.to_le_bytes()), "someone waits for the answer");
            assert!(!drops_dynamic_library(&mut held, OBJ_DEL, 0, &5u32.to_le_bytes()), "no id");
            assert!(!drops_dynamic_library(&mut held, FUNC_NEW, 0, &5u64.to_le_bytes()));
            assert_eq!(held, BTreeSet::from([5, 1 << 40]));
            assert!(drops_dynamic_library(&mut held, OBJ_DEL, 0, &5u64.to_le_bytes()));
            assert!(drops_dynamic_library(&mut held, OBJ_DEL, 0, &(1u64 << 40).to_le_bytes()));
            assert!(held.is_empty());
        }

        /// A pipeline waits for its compiler, the app drops the library it names, loads another of the same install name
        /// and asks for a second pipeline.
        #[test]
        fn a_waiting_pipeline_keeps_its_library_and_the_next_one_finds_the_new_one() {
            let finds = |dylibs: &BTreeSet<u64>| {
                let libs = dylibs.iter().map(|&id| held(id, LibraryType::Dynamic, Some("libd.metallib")));
                dynamic_by_install_name(libs).get("libd.metallib").map(|found| found.0)
            };
            let mut dylibs = BTreeSet::from([1]);
            let when_it_came = dylibs.clone();
            assert!(drops_dynamic_library(&mut dylibs, OBJ_DEL, 0, &1u64.to_le_bytes()));
            assert_eq!(finds(&dylibs), None, "dropped, although the message waits");
            dylibs.insert(2);
            assert_eq!((finds(&dylibs), finds(&when_it_came)), (Some(2), Some(1)));
        }

        #[test]
        fn a_dynamic_library_refusal_names_the_install_name_or_the_symbol() {
            use metal2vulkan::error::{DiagName, Error as Translation, RuntimeInput};
            let refused = |input| metal2vulkan_runtime::Error::Translation { error: Translation::NeedsInput(input), functions: Box::default() };
            let unloaded = refused(RuntimeInput::DynamicLibrary { install_name: DiagName::new("libd.metallib") });
            let why = dynamic_refusal(&unloaded).expect("an unloaded install name is a dynamic library refusal");
            assert!(why.contains("dynamic library libd.metallib not loaded"), "{why}");
            let undefined = refused(RuntimeInput::DynamicSymbol { symbol: DiagName::new("_Z5scalei") });
            let why = dynamic_refusal(&undefined).expect("an undefined import is a dynamic library refusal");
            assert!(why.contains("undefined symbol _Z5scalei"), "{why}");
            // any other missing input, and any other error, is not
            assert_eq!(dynamic_refusal(&refused(RuntimeInput::VertexDescriptor { attribute: 3 })), None);
            assert_eq!(dynamic_refusal(&metal2vulkan_runtime::Error::Quiesced), None);
        }
    }

    /// LIB_NEW writes a kernel's request as CPS_NEW does for one made by name in a pipeline of Metal's defaults: the
    /// descriptor and state of every kernel the gon1 Godot rows captured (409 of 409), byte for byte.
    #[test]
    fn a_kernel_request_with_metal_s_defaults_is_the_captured_one() {
        use metal2vulkan::library::FunctionConstantValues;
        let none = FunctionConstantValues::defaults();
        let header = super::compute_header(0, false, false, &none);
        assert_eq!(header, "compute 0 multiple false stage_input None constants FunctionConstantValues { by_index: {}, by_name: {} }\n");
        let state = super::compute_state(&none, None);
        assert_eq!(state, "{\"constants\":[]}");
        let request = super::compute_request(&header, "main0", "", &state, b"library", &[]);
        let descriptor = format!("{header}compute: main0\n");
        let mut expected = Vec::new();
        for record in [descriptor.as_bytes(), state.as_bytes(), b"library", b""] {
            expected.extend_from_slice(&(record.len() as u32).to_le_bytes());
            expected.extend_from_slice(record);
        }
        assert_eq!(request, expected);
        // CPS_NEW's other fields change the descriptor, so such a pipeline never takes a compile ahead's reply.
        assert_ne!(super::compute_header(256, false, false, &none), header);
        assert_ne!(super::compute_header(0, true, false, &none), header);
        assert_ne!(super::compute_header(0, false, true, &none), header);
    }

    #[test]
    fn ahead_waits_for_tile_stage_input_and_link_descriptors() {
        use super::default_compute_candidate;
        for tag in ["air.imageblockimplicit", "air.imageblockexplicit", "air.stage_in",
                    "air.visible_function_reference", "air.visible_function_table", "air.intersection_function_table"] {
            assert!(!default_compute_candidate(format!("\0air.arg_type_name{tag}more").as_bytes()), "{tag}");
        }
        assert!(!default_compute_candidate(b""));
        assert!(default_compute_candidate(b"air.kernelair.get_null_intersection_function_table"));
        assert!(default_compute_candidate(b"air.thread_position_in_gridair."));
    }

    #[test]
    fn kernels_ahead_are_kernels_without_constants_by_a_name_of_their_own() {
        use metal2vulkan::library::FunctionStage::{Fragment, Kernel, Vertex};
        let functions = [
            ("main0", Kernel, false),
            ("specialized", Kernel, true),
            ("vertex", Vertex, false),
            ("fragment", Fragment, false),
            ("twice", Kernel, false),
            ("twice", Kernel, false),
            ("blur", Kernel, false),
        ];
        assert_eq!(super::kernels_ahead(functions.into_iter()), ["main0", "blur"]);
        let names: Vec<String> = (0..=super::AHEAD_KERNELS).map(|i| format!("k{i}")).collect();
        assert!(super::kernels_ahead(names.iter().map(|n| (n.as_str(), Kernel, false))).is_empty());
        assert_eq!(super::kernels_ahead(names[1..].iter().map(|n| (n.as_str(), Kernel, false))).len(), super::AHEAD_KERNELS);
    }

    #[test]
    fn gpu_feature_profile_by_gpu() {
        use super::gpu_feature_profile as p;
        assert_eq!(p("Apple M3 Pro (G15S B1)"), 10);
        assert_eq!(p("Apple M4 (G16G B1)"), 10);
        assert_eq!(p("Apple A18 Pro (G17P B1)"), 10);
        assert_eq!(p("Apple M5 Pro (G17S B1)"), 12);
        assert_eq!(p("Apple M1 (G13G B1)"), 8);
        assert_eq!(p("Apple M2 Max (G14C C0)"), 9);
        assert_eq!(p("llvmpipe (LLVM 19.1.7, 256 bits)"), 0);
        assert_eq!(p("Apple M9 (G"), 0);
    }

    /// What each GPU's samplers read, and when a suite check of a sampler property expects a sampler without it: never on
    /// an Apple10 GPU, nor in a translating build, whose samplers have both.
    #[test]
    fn sampler_properties_by_gpu() {
        let native = cfg!(feature = "native-agx");
        for (name, bias, reduction) in [
            ("Apple M3 Pro (G15S B1)", false, false),
            ("Apple M4 (G16G B0)", true, false),
            ("Apple A18 Pro (G17P A0)", true, false),
            ("Apple M5 Pro (G17S B1)", true, true),
        ] {
            let reads = sampler_reads(name);
            assert_eq!((reads.lod_bias, reads.reduction), (bias || !native, reduction || !native), "{name}");
            assert_eq!(suite::instead(name, 0), Ok(native && !bias), "{name}");
            assert_eq!(suite::instead(name, 1), Ok(native && !reduction), "{name}");
        }
        assert!(suite::instead("Apple M5 Pro (G17S B1)", 2).is_err());
    }

    /// HELLO sends the host profile from a native build and 1 from a translating one, whatever the driver states;
    /// libsimshim (shim_process_profile) answers 1 everywhere but user-installed apps, and 10001 for 1 in those.
    #[test]
    fn hello_profile_by_build() {
        use super::hello_profile as h;
        // native on the four chips: the device name's profile (g15s, g16g, g17p: 10; g17s: 12)
        for host in [10, 10, 10, 12] {
            assert_eq!(h(true, host), host);
        }
        // translating: 1 for every chip; simshim answers user apps 10001 and every other process 1
        for host in [0, 10, 12] {
            assert_eq!(h(false, host), 1);
        }
        // a native build on a device name with no profile: 0, metalhostd's own default as before
        assert_eq!(h(true, 0), 0);
    }

    use super::*;

    /// C_RENDER_PASS's resolveFilter word (vkmtl_attachment): Metal's MTLMultisampleDepthResolveFilter and
    /// MTLMultisampleStencilResolveFilter values; 0, what every older metalhostd sent, is sample 0's.
    #[test]
    fn resolve_filters_by_metal_value() {
        assert_eq!(depth_resolve_filter(0), Ok(MultisampleDepthResolveFilter::Sample0));
        assert_eq!(depth_resolve_filter(1), Ok(MultisampleDepthResolveFilter::Min));
        assert_eq!(depth_resolve_filter(2), Ok(MultisampleDepthResolveFilter::Max));
        assert!(depth_resolve_filter(3).is_err());
        assert_eq!(stencil_resolve_filter(0), Ok(MultisampleStencilResolveFilter::Sample0));
        assert_eq!(stencil_resolve_filter(1), Ok(MultisampleStencilResolveFilter::DepthResolvedSample));
        assert!(stencil_resolve_filter(2).is_err());
    }

    /// VKMTL_CPS_NEW's stage input block as metalhostd writes it (vk_put_stage_input): the check
    /// p27-pipeline-layout-descriptors' two floats per thread in x, plus a dynamic-stride layout and an indexed step.
    #[test]
    fn stage_input_block_decodes_as_metalhostd_writes_it() {
        let mut w = Wr::default();
        // has, MTLIndexTypeUInt32, index buffer 4, 2 layouts, 3 attributes, pad
        w.u32(1).u32(1).u32(4).u32(2).u32(3).u32(0);
        w.u32(0).u32(8).u32(5).u32(1); // buffer 0: stride 8, threadPositionInGridX, rate 1
        w.u32(3).u32(u32::MAX).u32(7).u32(2); // buffer 3: MTLBufferLayoutStrideDynamic, x indexed, rate 2
        w.u32(0).u32(28).u32(0).u32(0); // float at 0 of buffer 0
        w.u32(1).u32(28).u32(4).u32(0); // float at 4 of buffer 0
        w.u32(5).u32(9).u32(0).u32(3); // uchar4 normalized at 0 of buffer 3
        let d = stage_input_desc(&mut Rd::new(&w.0)).unwrap().expect("a stage input descriptor");
        assert_eq!(d.index_type, IndexType::UInt32);
        assert_eq!(d.index_buffer_index, 4);
        let l0 = d.layouts[&0];
        assert_eq!((l0.stride, l0.step_function, l0.step_rate), (Some(8), StepFunction::ThreadPositionInGridX, 1));
        let l3 = d.layouts[&3];
        assert_eq!((l3.stride, l3.step_function, l3.step_rate), (None, StepFunction::ThreadPositionInGridXIndexed, 2));
        assert_eq!(d.attributes[&1], StageInputAttributeDescriptor::new(AttributeFormat::Float, 4, 0));
        assert_eq!(d.attributes[&5], StageInputAttributeDescriptor::new(AttributeFormat::UChar4Normalized, 0, 3));
    }

    /// A vertex descriptor layout of stride ~0 on the wire is MTLBufferLayoutStrideDynamic: no stride of its own
    /// (`None`, which the translator binds per draw and the native worker reads as Apple's NSUIntegerMax).
    #[test]
    fn dynamic_layout_stride_is_none() {
        assert_eq!(layout_stride(u32::MAX), None);
        assert_eq!(layout_stride(16), Some(16));
        assert_eq!(layout_stride(0), Some(0));
        let l = VertexBufferLayoutDescriptor::new(layout_stride(u32::MAX));
        assert!(format!("{l:?}").contains("stride: None"), "{l:?}");
    }

    /// The native compiler's state record: constants as before, plus the stage input descriptor in raw values.
    #[test]
    fn compute_state_carries_the_stage_input_descriptor() {
        let c = FunctionConstantValues::default();
        assert_eq!(compute_state(&c, None), r#"{"constants":[]}"#);
        let mut d = StageInputDescriptor::new();
        d.index_type = IndexType::UInt32;
        d.index_buffer_index = 4;
        let mut l = StageInputLayoutDescriptor::new(Some(20));
        l.step_function = StepFunction::ThreadPositionInGridYIndexed;
        l.step_rate = 2;
        d.layouts.insert(3, l);
        let mut dynamic = StageInputLayoutDescriptor::new(None);
        dynamic.step_function = StepFunction::ThreadPositionInGridX;
        d.layouts.insert(0, dynamic);
        d.attributes.insert(0, StageInputAttributeDescriptor::new(AttributeFormat::Float4, 0, 0));
        d.attributes.insert(2, StageInputAttributeDescriptor::new(AttributeFormat::UChar4Normalized, 4, 3));
        assert_eq!(
            compute_state(&c, Some(&d)),
            concat!(
                r#"{"constants":[],"stage_input":{"index_type":1,"index_buffer_index":4,"layouts":["#,
                r#"{"index":0,"stride":null,"step_function":5,"step_rate":1},"#,
                r#"{"index":3,"stride":20,"step_function":8,"step_rate":2}],"attributes":["#,
                r#"{"index":0,"format":31,"offset":0,"buffer_index":0},"#,
                r#"{"index":2,"format":9,"offset":4,"buffer_index":3}]}}"#
            )
        );
    }

    /// A descriptor without attributes travels as has = 0: the pipeline is built without one, as before.
    #[test]
    fn stage_input_block_without_attributes_is_none() {
        let mut w = Wr::default();
        w.u32(0).u32(0).u32(0).u32(0).u32(0).u32(0);
        assert!(stage_input_desc(&mut Rd::new(&w.0)).unwrap().is_none());
    }

    /// x86Sim (issue #295): a client that reads nothing never holds the sender (the runtime's completion thread, which
    /// every connection's completed handlers share), and what it reads later comes in the order sent.
    #[test]
    fn outbox_never_blocks_and_keeps_order() {
        let (a, mut b) = UnixStream::pair().unwrap();
        let ob = Arc::new(Outbox { fd: a.as_raw_fd(), q: Mutex::new(OutboxQ::default()), more: std::sync::Condvar::new() });
        let (w, o) = (a.try_clone().unwrap(), ob.clone());
        let writer = std::thread::spawn(move || o.write_queued(w, 0));
        const N: u32 = 2000;
        const LEN: usize = 4096;
        let t0 = std::time::Instant::now();
        // 8 MB: far past a Unix socket's buffer, unread while sent
        for i in 0..N {
            let mut m = vec![(i % 251) as u8; LEN];
            m[..4].copy_from_slice(&i.to_le_bytes());
            ob.send(0, m);
        }
        assert!(t0.elapsed() < std::time::Duration::from_secs(2), "send blocked on a client that reads nothing");
        let mut m = vec![0u8; LEN];
        for i in 0..N {
            b.read_exact(&mut m).unwrap();
            assert_eq!(u32::from_le_bytes(m[..4].try_into().unwrap()), i);
            assert!(m[4..].iter().all(|&x| x == (i % 251) as u8));
        }
        ob.close();
        writer.join().unwrap();
        // after the close nothing is sent, and nothing blocks
        ob.send(0, vec![1; 16]);
    }

    #[test]
    fn stage_input_block_truncated_or_bad_is_refused() {
        let mut w = Wr::default();
        w.u32(1).u32(0).u32(0).u32(1).u32(0).u32(0).u32(0).u32(8);
        assert!(stage_input_desc(&mut Rd::new(&w.0)).is_err());
        let mut w = Wr::default();
        w.u32(1).u32(0).u32(0).u32(0).u32(1).u32(0).u32(0).u32(999).u32(0).u32(0);
        assert!(stage_input_desc(&mut Rd::new(&w.0)).is_err());
    }

    #[test]
    fn sampled_surface_rechecks_after_volatile_uploads_and_failed_batches() {
        let refresh = super::SurfaceRefresh::default();
        for value in 1..=4 {
            assert!(refresh.changed(|| value));
        }
        for _ in 0..120 {
            assert!(refresh.changed(|| panic!("hashed a volatile frame")));
        }
        // The last unexamined frame can differ from the pre-burst bytes.
        assert!(refresh.changed(|| 4));
        assert!(!refresh.changed(|| 4));
        assert!(refresh.changed(|| 5));
        refresh.invalidate();
        assert!(refresh.changed(|| 5));
    }

    /// A surface is refreshed when its bytes' hash changes: the hash must move on any change, in either path (one
    /// thread below 4 MB, four above), and stay put otherwise.
    #[test]
    fn bytes_hash_moves_on_any_change() {
        for len in [0usize, 1, 7, 8, 9, 4095, 1 << 16, (4 << 20) + 13] {
            let mut a: Vec<u8> = (0..len).map(|i| (i * 7 % 251) as u8).collect();
            let h = bytes_hash(&a);
            assert_eq!(h, bytes_hash(&a), "len {len}: not deterministic");
            for at in [0, len / 3, len / 2, len.saturating_sub(1)] {
                if len == 0 {
                    break;
                }
                a[at] ^= 1;
                assert_ne!(h, bytes_hash(&a), "len {len}: a change at {at} went unseen");
                a[at] ^= 1;
            }
            let mut longer = a.clone();
            longer.push(0);
            assert_ne!(h, bytes_hash(&longer), "len {len}: a trailing byte went unseen");
        }
    }

    /// One row rewritten in a screen-sized plane, as a layer redraw does, is seen by the hash.
    #[test]
    fn bytes_hash_sees_one_changed_row_of_a_screen() {
        let (bpr, rows) = (1320usize * 4, 2868usize);
        let mut plane = vec![0x80u8; bpr * rows];
        let h = bytes_hash(&plane);
        plane[bpr * 1000..bpr * 1001].fill(0x81);
        assert_ne!(h, bytes_hash(&plane));
    }
}

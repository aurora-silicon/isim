//! Mesh render pipelines on the wire (vkmtl_proto.h "Mesh and tessellation"): request
//! `MESH_RPS_NEW` (60) and render commands 75..=80 (81..=84 go to conn/tess.rs).
//!
//! A native AGX build imports the Apple-compiled object, mesh and fragment functions through the
//! private ICD (`Device::native_mesh_render_pipeline_state`). Borealis bakes the mesh and object
//! threadgroups into its stages, so a pipeline keeps one runtime state per
//! `threadsPerObjectThreadgroup` and `threadsPerMeshThreadgroup` pair and each draw binds the one
//! it names; threadgroup memory of an object function's arguments (C_RE_TGMEM with the object
//! stage) is baked in as well, and a draw with more than the pair's states hold makes another.
//! A mesh function that chooses layers has further states for passes of one layer, where nothing
//! may draw past it (`one_layer`).
//! A plain build makes the translated mesh state once. The compiler request of an
//! object pipeline names the object function and its limits after the fragment function, and its
//! third record holds the mesh library then the object library (tests/metal/native/mesh.py).
//!
//! Refused precisely, never drawn approximately, and when the pipeline is made, where the app gets
//! the reason in its NSError and not a failed command buffer: object functions where the driver
//! runs none with this kernel and payloads past its limit, which need no compiler
//! (`object_refusal`), then whatever Apple's compiler, the worker or the driver's import refuses:
//! the pipeline is compiled and imported once for threadgroups of one thread
//! (`Device::check_native_mesh_pipeline`). A draw is refused only for its own threadgroup sizes.
//! Off M5 a native grid past one launch is past Metal's limits too, and draws nothing, direct or
//! indirect, as Metal's.
//! Tessellation commands (81-84) are conn/tess.rs's.
use super::*;
use metal2vulkan::pipeline::MeshPipelineDescriptor;
use metal2vulkan_runtime::NativeObjects;
#[cfg(feature = "native-agx")]
use std::borrow::Cow;

pub(super) struct MeshPso {
    desc: MeshPipelineDescriptor,
    request: Vec<u8>,
    name: String,
    /// Whether the mesh function writes `[[render_target_array_index]]`.
    #[cfg_attr(not(feature = "native-agx"), allow(dead_code))]
    layer: bool,
    /// The plain build's translated state, made at MESH_RPS_NEW.
    plain: Option<RenderPipelineState>,
    /// The native states by whether they are for a pass of one layer (`one_layer`), where the mesh
    /// function chooses one, and by object (zeros without an object function) and mesh threadgroup size,
    /// made at their first draw: one, or more where the object function takes threadgroup memory
    /// and a draw had more of it than those before.
    sizes: RefCell<HashMap<(bool, [[u32; 3]; 2]), Vec<RenderPipelineState>>>,
}

thread_local! {
    /// The mesh pipeline the render encoder's last C_RE_PIPELINE bound (0: a vertex one), and the
    /// object and mesh threadgroup sizes of the native state set for it, zeros where the next draw
    /// has to choose one.
    static BOUND: Cell<(u64, [[u32; 3]; 2])> = const { Cell::new((0, [[0; 3]; 2])) };
    /// Whether the render encoder's pass has more than one layer.
    static LAYERED: Cell<bool> = const { Cell::new(false) };
}

/// A render encoder begins, on a pass of more than one layer or not.
pub(super) fn begin(layered: bool) {
    LAYERED.with(|l| l.set(layered));
}

/// The compiler request of a pipeline for passes of one layer: the descriptor's line says so, and the program the
/// worker makes leaves the layer out (tests/metal/native/meshlayer.py), as Apple's vertex programs do there.
#[cfg_attr(not(feature = "native-agx"), allow(dead_code))]
fn one_layer(request: &[u8]) -> Vec<u8> {
    const SUFFIX: &[u8] = b" layered 0";
    let (length, rest) = request.split_at(4);
    let text = u32::from_le_bytes([length[0], length[1], length[2], length[3]]) + SUFFIX.len() as u32;
    let line = rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len());
    let mut one = Wr::default();
    one.u32(text).bytes(&rest[..line]).bytes(SUFFIX).bytes(&rest[line..]);
    one.0
}

fn attachment(v: &[u32]) -> Res<ColorAttachmentDescriptor> {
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
    Ok(a)
}

fn three(c: &mut Rd) -> [u32; 3] {
    [c.u32(), c.u32(), c.u32()]
}

/// Why a pipeline with an object function is refused when it is made; `None` where the driver runs it, and where an
/// older driver does not say (its import then refuses it at the first draw, as before). `payload` is the descriptor's
/// payloadMemoryLength, 0 where the app left it to the function.
#[cfg_attr(not(feature = "native-agx"), allow(dead_code))]
fn object_refusal(objects: NativeObjects, payload: u32) -> Option<String> {
    match objects {
        NativeObjects::NoKernelStorage => Some(
            "object functions do not run with this kernel: its GPU driver offers no task mesh storage \
             (DRM_ASAHI_FEATURE_TASK_MESH_STORAGE)"
                .into(),
        ),
        NativeObjects::Unsupported => Some("object functions are not supported on this GPU".into()),
        NativeObjects::Payload(most) if payload > most => {
            Some(format!("an object payload of {payload} bytes (payloadMemoryLength): this device takes at most {most}"))
        }
        NativeObjects::Payload(_) | NativeObjects::Unstated => None,
    }
}

impl State {
    /// MESH_RPS_NEW: u64 id, object, mesh and fragment function (0: none); 8 colour attachments
    /// as RPS_NEW's; u32 depth, stencil, samples, alpha to coverage, alpha to one, rasterization;
    /// u32 maxTotalThreadsPerObjectThreadgroup, maxTotalThreadsPerMeshThreadgroup,
    /// maxTotalThreadgroupsPerMeshGrid, payloadMemoryLength (0: Metal's default).
    pub(super) fn mesh_rps_new(&mut self, id: u64, r: &mut Rd) -> Res<()> {
        let (of, mf, ff) = (r.u64(), r.u64(), r.u64());
        let fname = |f: u64| self.func_src.get(&f).map_or("?", |(_, n)| n.as_str()).to_owned();
        let name = format!("{}/{}", fname(mf), fname(ff));
        self.pso_names.insert(id, name.clone());
        let mut desc = MeshPipelineDescriptor::new(StageSource::Function(self.func(mf)?.clone()));
        if of != 0 {
            desc.object = Some(StageSource::Function(self.func(of)?.clone()));
        }
        if ff != 0 {
            desc.fragment = Some(StageSource::Function(self.func(ff)?.clone()));
        }
        let mut formats = Vec::new();
        for i in 0..8 {
            let v: Vec<u32> = (0..10).map(|_| r.u32()).collect();
            if v[0] == 0 {
                continue;
            }
            let a = attachment(&v)?;
            formats.push(format!("{i}:{:?}{}", a.pixel_format, if a.blending_enabled { "+blend" } else { "" }));
            desc.color_attachments[i] = Some(a);
        }
        let (df, sf, samples, a2c, a2o, raster) = (r.u32(), r.u32(), r.u32(), r.u32(), r.u32(), r.u32());
        let (max_object, max_mesh, max_grid, payload) = (r.u32(), r.u32(), r.u32(), r.u32());
        if r.short {
            return Err("truncated MESH_RPS_NEW".into());
        }
        if df != 0 {
            desc.depth_format = Some(PixelFormat::try_from(df).map_err(err("depth format"))?);
        }
        if sf != 0 {
            desc.stencil_format = Some(PixelFormat::try_from(sf).map_err(err("stencil format"))?);
        }
        desc.raster_sample_count = samples.max(1);
        if !self.device.supports_texture_sample_count(desc.raster_sample_count) {
            return Err(format!("{name}: {samples} samples"));
        }
        desc.alpha_to_coverage = a2c != 0;
        desc.alpha_to_one = a2o != 0;
        desc.rasterization_enabled = raster != 0;
        desc.max_total_threads_per_object_threadgroup = (max_object != 0).then_some(max_object);
        desc.max_total_threads_per_mesh_threadgroup = (max_mesh != 0).then_some(max_mesh);
        desc.max_total_threadgroups_per_mesh_grid = (max_grid != 0).then_some(max_grid);
        desc.payload_memory_length = (payload != 0).then_some(payload);
        let mut request = Wr::default();
        if cfg!(feature = "native-agx") {
            if raster == 0 {
                return Err(format!("{name}: a mesh pipeline without rasterization is not imported"));
            }
            if of != 0 {
                if let Some(why) = object_refusal(self.device.native_object_functions(), payload) {
                    return Err(format!("{}/{name}: native mesh state: {why}", fname(of)));
                }
            }
            let (ml, mn) = self.func_src.get(&mf).ok_or("missing mesh function")?;
            // Without a fragment function (a depth-only pass) the request has no frag: line and an empty library.
            let fragment = match ff {
                0 => None,
                _ => Some(self.func_src.get(&ff).ok_or("missing fragment function")?),
            };
            let frag = fragment.map_or(String::new(), |(_, n)| format!("frag: {n}\n"));
            let alpha = if a2c != 0 || a2o != 0 { format!(" a2c {} a2o {}", u32::from(a2c != 0), u32::from(a2o != 0)) } else { String::new() };
            let mut text = format!("mesh colors {formats:?} depth {df} stencil {sf} samples {samples}{alpha}\nmesh: {mn}\n{frag}");
            let mut state = format!(
                "{:?}\n{:?}\n{:?}\n",
                desc.color_attachments,
                self.func(mf)?.constants,
                self.func(ff).ok().map(|f| &f.constants)
            );
            let mesh_lib = self.lib_bytes.get(ml).ok_or("missing library")?;
            let frag_lib = match fragment {
                None => &[][..],
                Some((fl, _)) => self.lib_bytes.get(fl).ok_or("missing library")?,
            };
            if of != 0 {
                let (ol, on) = self.func_src.get(&of).ok_or("missing object function")?;
                text += &format!("obj: {on}\nobject threads {max_object} payload {payload} grid {max_grid}\n");
                state += &format!("{:?}\n", self.func(of)?.constants);
                let object_lib = self.lib_bytes.get(ol).ok_or("missing library")?;
                let mut both = b"MOL1".to_vec();
                both.extend_from_slice(&(mesh_lib.len() as u32).to_le_bytes());
                both.extend_from_slice(mesh_lib);
                both.extend_from_slice(object_lib);
                request.text(&text).text(&state);
                request.u32(both.len() as u32).bytes(&both);
            } else {
                request.text(&text).text(&state);
                request.u32(mesh_lib.len() as u32).bytes(mesh_lib);
            }
            request.u32(frag_lib.len() as u32).bytes(frag_lib);
        }
        #[cfg(not(feature = "native-agx"))]
        let plain = Some(self.device.new_mesh_render_pipeline_state(&desc, sampler_ids).map_err(|e| format!("new_mesh_render_pipeline_state: {e}"))?);
        // What the compiler or the driver refuses is this pipeline's error, not its first draw's. A compile that runs
        // on fails it for now (`compile_runs_on`).
        #[cfg(feature = "native-agx")]
        let plain = {
            self.device.check_native_mesh_pipeline(&desc, &request.0).map_err(|e| format!("{name}: native mesh state: {e}"))?;
            None
        };
        if self.log || KNOBS.log_passes {
            eprintln!("mtlvk: mesh render pipeline {id:#x} {name}: colors [{}] depth {df} stencil {sf} samples {samples}", formats.join(" "));
        }
        // What a draw under two views has to know of the functions (conn/amplify.rs).
        let uses = [of, mf, ff].iter().fold(amplify::Uses::default(), |u, &f| u.and(self.amp_function(f)));
        if uses.refused {
            self.amp.uses.insert(id, uses);
        }
        let layer = contains(self.func(mf)?.function.bitcode(), b"air.set_render_target_array_index_mesh");
        let pso = MeshPso { desc, request: request.0, name, layer, plain, sizes: RefCell::new(HashMap::new()) };
        self.objs.insert(id, Obj::MeshRps(Box::new(pso)));
        Ok(())
    }

    /// C_RE_PIPELINE of `id`: whether it is a mesh pipeline, bound here (the plain build's state
    /// now, a native one at its first draw).
    pub(super) fn mesh_pipeline(&self, enc: &mut RenderCommandEncoder, id: u64) -> Res<bool> {
        let Some(Obj::MeshRps(p)) = self.objs.get(&id) else {
            BOUND.with(|b| b.set((0, [[0; 3]; 2])));
            return Ok(false);
        };
        BOUND.with(|b| b.set((id, [[0; 3]; 2])));
        if let Some(plain) = &p.plain {
            enc.set_render_pipeline_state(plain).map_err(|e| e.to_string())?;
        }
        Ok(true)
    }

    /// Bind the native state of the bound mesh pipeline for a draw's object and mesh threadgroups.
    fn mesh_size(&self, enc: &mut RenderCommandEncoder, object: [u32; 3], mesh: [u32; 3]) -> Res<()> {
        let (id, bound) = BOUND.with(Cell::get);
        let Some(Obj::MeshRps(p)) = self.objs.get(&id) else {
            return Err("mesh draw without a mesh pipeline".into());
        };
        let key = [if p.desc.object.is_some() { object } else { [0; 3] }, mesh];
        if p.plain.is_some() || bound == key {
            return Ok(());
        }
        #[cfg(feature = "native-agx")]
        {
            let memory = enc.object_threadgroup_memory();
            let one = p.layer && !LAYERED.with(Cell::get);
            let mut sizes = p.sizes.borrow_mut();
            let made = sizes.entry((one, key)).or_default();
            let at = match made
                .iter()
                .position(|state| state.holds_object_threadgroup_memory(memory))
            {
                Some(at) => at,
                None => {
                    let request = if one { Cow::Owned(one_layer(&p.request)) } else { Cow::Borrowed(&p.request) };
                    let state = self
                        .device
                        .native_mesh_render_pipeline_state(
                            &p.desc,
                            &request,
                            mesh,
                            key[0],
                            memory,
                            sampler_ids,
                        )
                        .map_err(|e| {
                            format!("{}: native mesh state for threads {key:?}: {e}", p.name)
                        })?;
                    made.push(state);
                    made.len() - 1
                }
            };
            enc.set_render_pipeline_state(&made[at])
                .map_err(|e| e.to_string())?;
        }
        #[cfg(not(feature = "native-agx"))]
        let _ = (enc, &p.desc, &p.request, &p.sizes, &p.name, LAYERED.with(Cell::get));
        BOUND.with(|b| b.set((id, key)));
        Ok(())
    }

    /// setObjectThreadgroupMemoryLength:atIndex:. The next mesh draw chooses its native state by it.
    pub(super) fn object_memory(
        &self,
        enc: &mut RenderCommandEncoder,
        index: u32,
        length: u32,
    ) -> Res<()> {
        BOUND.with(|b| b.set((b.get().0, [[0; 3]; 2])));
        enc.set_object_threadgroup_memory_length(length, index)
            .map_err(|e| format!("setObjectThreadgroupMemoryLength:{length} atIndex:{index}: {e}"))
    }

    /// Render commands 75..=84.
    pub(super) fn mesh_command(&self, enc: &mut RenderCommandEncoder, kind: u32, c: &mut Rd) -> Res<()> {
        self.pipeline_bound(kind)?;
        let e = |e: metal2vulkan_runtime::Error| e.to_string();
        let stage_of = |stage: u32| match stage {
            MESH_STAGE_OBJECT | MESH_STAGE_MESH => Ok(stage),
            _ => Err(format!("mesh command for stage {stage}")),
        };
        match kind {
            C_RE_MESH_BUFFER => {
                let (b, off, stage, index) = (c.u64(), c.u64(), c.u32(), c.u32());
                let b = if b == 0 { None } else { Some(self.buf(b)?) };
                match stage_of(stage)? {
                    MESH_STAGE_OBJECT => enc.set_object_buffer(b, off, index),
                    _ => enc.set_mesh_buffer(b, off, index),
                }
                .map_err(e)
            }
            C_RE_MESH_BUFFER_OFFSET => {
                let (off, stage, index) = (c.u64(), c.u32(), c.u32());
                match stage_of(stage)? {
                    MESH_STAGE_OBJECT => enc.set_object_buffer_offset(off, index),
                    _ => enc.set_mesh_buffer_offset(off, index),
                }
                .map_err(e)
            }
            C_RE_MESH_BYTES => {
                let (stage, index, len, _) = (c.u32(), c.u32(), c.u32(), c.u32());
                let bytes = c.bytes(len as usize);
                match stage_of(stage)? {
                    MESH_STAGE_OBJECT => enc.set_object_bytes(bytes, index),
                    _ => enc.set_mesh_bytes(bytes, index),
                }
                .map_err(e)
            }
            C_RE_DRAW_MESH_THREADGROUPS | C_RE_DRAW_MESH_THREADS => {
                let (grid, object, mesh) = (three(c), three(c), three(c));
                if c.short {
                    return Err("truncated mesh draw".into());
                }
                if self.skip_draws.get() {
                    return Ok(());
                }
                self.mesh_size(enc, object, mesh)?;
                if kind == C_RE_DRAW_MESH_THREADGROUPS {
                    enc.draw_mesh_threadgroups(grid, object, mesh).map_err(e)
                } else {
                    enc.draw_mesh_threads(grid, object, mesh).map_err(e)
                }
            }
            C_RE_DRAW_MESH_INDIRECT => {
                let (b, off, object, mesh) = (c.u64(), c.u64(), three(c), three(c));
                if c.short {
                    return Err("truncated mesh draw".into());
                }
                if self.skip_draws.get() {
                    return Ok(());
                }
                self.mesh_size(enc, object, mesh)?;
                let args = self.buf(b)?;
                enc.draw_mesh_threadgroups_indirect(args, off, object, mesh).map_err(e)
            }
            C_RE_TESS_FACTOR_BUFFER..=C_RE_TESS_FACTOR_SCALE => self.tess_command(enc, kind, c),
            _ => Err(format!("unknown mesh command {kind}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_of_one_layer_has_a_request_of_its_own() {
        let request = |head: &str| {
            let mut r = Wr::default();
            r.text(&format!("{head}\nmesh: layered\nfrag: f\n")).text("state\n").u32(3).bytes(b"lib").u32(0);
            r.0
        };
        let head = "mesh colors [] depth 252 stencil 0 samples 4 a2c 1 a2o 0";
        assert_eq!(one_layer(&request(head)), request(&format!("{head} layered 0")));
    }

    #[test]
    fn an_object_pipeline_is_refused_by_what_the_kernel_offers() {
        for payload in [0, 16, 16384] {
            let why = object_refusal(NativeObjects::NoKernelStorage, payload).unwrap();
            assert!(why.contains("this kernel") && why.contains("task mesh storage"), "{why}");
            let why = object_refusal(NativeObjects::Unsupported, payload).unwrap();
            assert!(why.contains("not supported on this GPU") && !why.contains("kernel"), "{why}");
        }
        // a driver from before the question: its import still refuses at the first draw
        assert_eq!(object_refusal(NativeObjects::Unstated, 16384), None);
    }

    #[test]
    fn a_stated_payload_past_the_device_s_limit_is_refused_with_both_sizes() {
        // 0: the app leaves the length to the function, which only its compile tells
        for (most, taken) in [(1008, [0, 4, 1008]), (16384, [0, 1009, 16384])] {
            for payload in taken {
                assert_eq!(object_refusal(NativeObjects::Payload(most), payload), None);
            }
            let why = object_refusal(NativeObjects::Payload(most), most + 1).unwrap();
            assert!(why.contains(&format!("{} bytes", most + 1)) && why.ends_with(&format!("at most {most}")), "{why}");
        }
    }
}

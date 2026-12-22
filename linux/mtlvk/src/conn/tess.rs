//! Metal tessellation on the wire (vkmtl_proto.h "Mesh and tessellation", tests/metal/native/mesh_tess.md):
//! the tessellation block RPS_NEW (request 19) appends after its vertex descriptor, and render commands
//! 81-84.
//!
//! The native AGX build draws patches on the hardware tessellator through the private ICD
//! (`isim_cmd_draw_patches`, mesa hk_isim_tess.h): the runtime's native render encoder flushes a draw's
//! state as a native `vkCmdDraw` would and records the patch draw with the pipeline's tessellation state,
//! the encoder's factor buffer and scale. Refused by name, never drawn approximately: patch index
//! buffers, control-point index buffers (83) and a patch draw with no factor buffer or with a pipeline
//! whose vertex function is not a native post-tessellation one (the runtime and the driver refuse it;
//! the refusal fails the command buffer). The plain build refuses every tessellation command.
use super::*;
use metal2vulkan::metal::{TessellationControlPointIndexType, TessellationFactorFormat, TessellationFactorStepFunction, TessellationPartitionMode};
use metal2vulkan::pipeline::TessellationDescriptor;

/// 'TESS': the tag of RPS_NEW's tessellation block.
pub(super) const TESS_TAG: u32 = 0x5353_4554;

/// A render pipeline's tessellation fields as RPS_NEW carries them, in wire order: Metal's enum values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Tess {
    pub partition: u32,
    pub step: u32,
    pub format: u32,
    pub max_factor: u32,
    pub winding: u32,
    pub index_type: u32,
    pub scale_enabled: u32,
}

impl Default for Tess {
    /// Metal's defaults: pow2, constant step, half factors, 16, clockwise, no control-point indices, NO.
    fn default() -> Tess {
        Tess { partition: 0, step: 0, format: 0, max_factor: 16, winding: 0, index_type: 0, scale_enabled: 0 }
    }
}

impl Tess {
    /// RPS_NEW's optional tessellation block {u32 'TESS', partition, step, format, maxFactor, winding,
    /// controlPointIndexType, factorScaleEnabled}: Metal's defaults where the message ends before it.
    pub(super) fn parse(r: &mut Rd) -> Res<Tess> {
        if r.at >= r.b.len() {
            return Ok(Tess::default());
        }
        let tag = r.u32();
        if tag != TESS_TAG {
            return Err(format!("RPS_NEW: unknown block {tag:#x} after the vertex descriptor"));
        }
        let t = Tess { partition: r.u32(), step: r.u32(), format: r.u32(), max_factor: r.u32(), winding: r.u32(), index_type: r.u32(), scale_enabled: r.u32() };
        if r.short {
            return Err("truncated RPS_NEW tessellation block".into());
        }
        if r.at != r.b.len() {
            return Err(format!("RPS_NEW: {} bytes after the tessellation block", r.b.len() - r.at));
        }
        t.check()?;
        Ok(t)
    }

    fn check(&self) -> Res<()> {
        let bad = |name: &str, v: u32| Err(format!("RPS_NEW: {name} {v} is not a Metal value"));
        if self.partition > 3 {
            return bad("tessellationPartitionMode", self.partition);
        }
        if self.step > 3 {
            return bad("tessellationFactorStepFunction", self.step);
        }
        if self.format != 0 {
            return bad("tessellationFactorFormat", self.format);
        }
        if !(1..=64).contains(&self.max_factor) {
            return bad("maxTessellationFactor", self.max_factor);
        }
        if self.winding > 1 {
            return bad("tessellationOutputWindingOrder", self.winding);
        }
        if self.index_type > 2 {
            return bad("tessellationControlPointIndexType", self.index_type);
        }
        if self.scale_enabled > 1 {
            return bad("tessellationFactorScaleEnabled", self.scale_enabled);
        }
        Ok(())
    }

    /// The suffix of the compiler request's header line: empty for Metal's defaults, so that every
    /// request made before the block existed keeps its digest.
    pub(super) fn header_suffix(&self) -> String {
        if *self == Tess::default() {
            return String::new();
        }
        let Tess { partition, step, format, max_factor, winding, index_type, scale_enabled } = *self;
        format!(" tess {partition} {step} {format} {max_factor} {winding} {index_type} {scale_enabled}")
    }

    /// The descriptor's tessellation state: `None` (Metal's defaults) for the defaults.
    pub(super) fn descriptor(&self) -> Res<Option<TessellationDescriptor>> {
        if *self == Tess::default() {
            return Ok(None);
        }
        let mut d = TessellationDescriptor::default();
        d.max_tessellation_factor = self.max_factor;
        d.partition_mode = TessellationPartitionMode::try_from(self.partition).map_err(err("partition mode"))?;
        d.factor_format = TessellationFactorFormat::try_from(self.format).map_err(err("factor format"))?;
        d.factor_step_function = TessellationFactorStepFunction::try_from(self.step).map_err(err("factor step function"))?;
        d.output_winding_order = Winding::try_from(self.winding).map_err(err("winding"))?;
        d.control_point_index_type = TessellationControlPointIndexType::try_from(self.index_type).map_err(err("control point index type"))?;
        d.factor_scale_enabled = self.scale_enabled != 0;
        Ok(Some(d))
    }
}

/// 81 C_RE_TESS_FACTOR_BUFFER {u64 buffer, u64 offset, u32 instanceStride, u32 pad}.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct FactorBuffer {
    pub buffer: u64,
    pub offset: u64,
    pub instance_stride: u32,
}

/// 82 C_RE_DRAW_PATCHES {u32 controlPoints, patchStart, patchCount, instanceCount, baseInstance, pad,
/// u64 patchIndexBuffer, u64 patchIndexBufferOffset}; 83 C_RE_DRAW_INDEXED_PATCHES appends
/// {u64 controlPointIndexBuffer, u64 controlPointIndexBufferOffset}.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct PatchDraw {
    pub control_points: u32,
    pub patch_start: u32,
    pub patch_count: u32,
    pub instance_count: u32,
    pub base_instance: u32,
    pub patch_index_buffer: u64,
    pub patch_index_offset: u64,
    /// 83's control-point index buffer and offset; (0, 0) for 82.
    pub control_point_buffer: u64,
    pub control_point_offset: u64,
}

pub(super) fn factor_buffer(c: &mut Rd) -> Res<FactorBuffer> {
    let f = FactorBuffer { buffer: c.u64(), offset: c.u64(), instance_stride: c.u32() };
    let _pad = c.u32();
    if c.short {
        return Err("truncated tessellation factor buffer".into());
    }
    Ok(f)
}

pub(super) fn patch_draw(c: &mut Rd, indexed: bool) -> Res<PatchDraw> {
    let (control_points, patch_start, patch_count, instance_count, base_instance, _pad) = (c.u32(), c.u32(), c.u32(), c.u32(), c.u32(), c.u32());
    let (patch_index_buffer, patch_index_offset) = (c.u64(), c.u64());
    let (control_point_buffer, control_point_offset) = if indexed { (c.u64(), c.u64()) } else { (0, 0) };
    if c.short {
        return Err("truncated patch draw".into());
    }
    Ok(PatchDraw { control_points, patch_start, patch_count, instance_count, base_instance, patch_index_buffer, patch_index_offset, control_point_buffer, control_point_offset })
}

/// 84 C_RE_TESS_FACTOR_SCALE {f32 scale, u32 pad}.
pub(super) fn factor_scale(c: &mut Rd) -> Res<f32> {
    let (scale, _pad) = (c.f32(), c.u32());
    if c.short {
        return Err("truncated tessellation factor scale".into());
    }
    Ok(scale)
}

impl State {
    /// Render commands 81-84.
    pub(super) fn tess_command(&self, enc: &mut RenderCommandEncoder, kind: u32, c: &mut Rd) -> Res<()> {
        if !cfg!(feature = "native-agx") {
            return Err("tessellation is drawn only by the native AGX build (mesh_tess.md)".into());
        }
        let e = |e: metal2vulkan_runtime::Error| e.to_string();
        match kind {
            C_RE_TESS_FACTOR_BUFFER => {
                let f = factor_buffer(c)?;
                let b = if f.buffer == 0 { None } else { Some(self.buf(f.buffer)?) };
                enc.set_tessellation_factor_buffer(b, f.offset, u64::from(f.instance_stride)).map_err(e)
            }
            C_RE_TESS_FACTOR_SCALE => {
                enc.set_tessellation_factor_scale(factor_scale(c)?);
                Ok(())
            }
            C_RE_DRAW_PATCHES | C_RE_DRAW_INDEXED_PATCHES => {
                let d = patch_draw(c, kind == C_RE_DRAW_INDEXED_PATCHES)?;
                if kind == C_RE_DRAW_INDEXED_PATCHES {
                    return Err("control-point index buffers are not imported yet".into());
                }
                if d.patch_index_buffer != 0 {
                    return Err("patch index buffers are not imported yet".into());
                }
                if self.skip_draws.get() {
                    return Ok(());
                }
                let (pipeline, name) = TESS_BOUND.with(Cell::get).map_or((0, "?".to_owned()), |id| (id, self.pso_names.get(&id).cloned().unwrap_or_default()));
                if pipeline == 0 || !self.tess.contains_key(&pipeline) {
                    return Err(format!("patch draw with pipeline {pipeline:#x} {name}: not a render pipeline made by RPS_NEW"));
                }
                if KNOBS.log_passes {
                    eprintln!("mtlvk:   draw patches {} from {} x{} ({} control points) {:?}", d.patch_count, d.patch_start, d.instance_count, d.control_points, self.tess[&pipeline]);
                }
                self.counted(enc, |enc| enc.draw_patches(d.control_points, d.patch_start, d.patch_count, None, d.instance_count, d.base_instance))
                    .map_err(|err| format!("patch draw with {name}: {err}"))
            }
            _ => Err(format!("unknown tessellation command {kind}")),
        }
    }

    /// C_RE_PIPELINE of `id`: notes the render pipeline a patch draw draws with.
    pub(super) fn tess_pipeline(&self, id: u64) {
        TESS_BOUND.with(|b| b.set(self.tess.contains_key(&id).then_some(id)));
    }
}

thread_local! {
    /// The RPS_NEW pipeline the render encoder's last C_RE_PIPELINE bound.
    static TESS_BOUND: Cell<Option<u64>> = const { Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(v: [u32; 7]) -> Vec<u8> {
        let mut w = Wr::default();
        w.u32(TESS_TAG);
        for x in v {
            w.u32(x);
        }
        w.0
    }

    #[test]
    fn absent_block_is_metals_defaults() {
        let t = Tess::parse(&mut Rd::new(&[])).unwrap();
        assert_eq!(t, Tess::default());
        assert_eq!((t.partition, t.step, t.format, t.max_factor, t.winding, t.index_type, t.scale_enabled), (0, 0, 0, 16, 0, 0, 0));
        assert_eq!(t.header_suffix(), "");
        assert!(t.descriptor().unwrap().is_none());
    }

    #[test]
    fn present_block_decodes_in_wire_order() {
        let b = block([2, 1, 0, 64, 1, 0, 1]);
        let t = Tess::parse(&mut Rd::new(&b)).unwrap();
        assert_eq!(t, Tess { partition: 2, step: 1, format: 0, max_factor: 64, winding: 1, index_type: 0, scale_enabled: 1 });
        assert_eq!(t.header_suffix(), " tess 2 1 0 64 1 0 1");
        let d = t.descriptor().unwrap().unwrap();
        assert_eq!(d.partition_mode, TessellationPartitionMode::FractionalOdd);
        assert_eq!(d.factor_step_function, TessellationFactorStepFunction::PerPatch);
        assert_eq!(d.max_tessellation_factor, 64);
        assert_eq!(d.output_winding_order, Winding::CounterClockwise);
        assert!(d.factor_scale_enabled);
        // a block of the defaults keeps the request as it was
        let b = block([0, 0, 0, 16, 0, 0, 0]);
        assert_eq!(Tess::parse(&mut Rd::new(&b)).unwrap().header_suffix(), "");
    }

    #[test]
    fn bad_values_are_refused_by_name() {
        for (v, name) in [
            ([4, 0, 0, 16, 0, 0, 0], "tessellationPartitionMode 4"),
            ([0, 4, 0, 16, 0, 0, 0], "tessellationFactorStepFunction 4"),
            ([0, 0, 1, 16, 0, 0, 0], "tessellationFactorFormat 1"),
            ([0, 0, 0, 0, 0, 0, 0], "maxTessellationFactor 0"),
            ([0, 0, 0, 65, 0, 0, 0], "maxTessellationFactor 65"),
            ([0, 0, 0, 16, 2, 0, 0], "tessellationOutputWindingOrder 2"),
            ([0, 0, 0, 16, 0, 3, 0], "tessellationControlPointIndexType 3"),
            ([0, 0, 0, 16, 0, 0, 2], "tessellationFactorScaleEnabled 2"),
        ] {
            let b = block(v);
            let e = Tess::parse(&mut Rd::new(&b)).unwrap_err();
            assert!(e.contains(name), "{e}");
        }
        let mut b = block([0, 0, 0, 16, 0, 0, 0]);
        b.truncate(20);
        assert!(Tess::parse(&mut Rd::new(&b)).unwrap_err().contains("truncated"));
        let mut b = block([0, 0, 0, 16, 0, 0, 0]);
        b[0] = 0;
        assert!(Tess::parse(&mut Rd::new(&b)).unwrap_err().contains("unknown block"));
        let mut b = block([0, 0, 0, 16, 0, 0, 0]);
        b.extend_from_slice(&[0; 4]);
        assert!(Tess::parse(&mut Rd::new(&b)).unwrap_err().contains("after the tessellation block"));
    }

    #[test]
    fn command_bodies_decode() {
        let mut w = Wr::default();
        w.u64(0x1234).u64(64).u32(48).u32(0);
        assert_eq!(factor_buffer(&mut Rd::new(&w.0)).unwrap(), FactorBuffer { buffer: 0x1234, offset: 64, instance_stride: 48 });
        assert!(factor_buffer(&mut Rd::new(&w.0[..20])).is_err());

        let mut w = Wr::default();
        w.u32(4).u32(1).u32(2).u32(3).u32(5).u32(0).u64(0).u64(0);
        let d = patch_draw(&mut Rd::new(&w.0), false).unwrap();
        assert_eq!((d.control_points, d.patch_start, d.patch_count, d.instance_count, d.base_instance), (4, 1, 2, 3, 5));
        assert_eq!((d.patch_index_buffer, d.control_point_buffer), (0, 0));
        assert!(patch_draw(&mut Rd::new(&w.0), true).is_err(), "83 is 16 bytes longer");
        w.u64(0x99).u64(8);
        let d = patch_draw(&mut Rd::new(&w.0), true).unwrap();
        assert_eq!((d.control_point_buffer, d.control_point_offset), (0x99, 8));

        let mut w = Wr::default();
        w.u32(2.5f32.to_bits()).u32(0);
        assert_eq!(factor_scale(&mut Rd::new(&w.0)).unwrap(), 2.5);
        assert!(factor_scale(&mut Rd::new(&w.0[..4])).is_err());
    }
}

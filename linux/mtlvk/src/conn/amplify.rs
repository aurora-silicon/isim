//! x86Sim modern-raster: vertex amplification (`setVertexAmplificationCount:viewMappings:`) and the layer word
//! Apple-compiled vertex programs write (`[[render_target_array_index]]`).
//!
//! Wire: render command `C_RE_AMPLIFY` (111) `{u32 count, u32 mappings, mappings x {u32 viewportArrayIndexOffset,
//! u32 renderTargetArrayIndexOffset}}`: the encoder's later draws each run `count` times (views).
//!
//! Apple's compiler is given maxVertexAmplificationCount 1 (RPS_NEW carries no maximum). That program loops
//! amplification ids `0..k`, `k` its driver word 84, rewriting the same vertex record each pass (measured, g15s), so
//! with `k = i + 1` the record holds view `i`: `[[amplification_id]] == i` and everything derived from it, such as
//! the layer, viewport index, position and colour. View `i` is the draw replayed through the variant of the
//! pipeline compiled with "view i+1" (the worker reads a descriptor header suffix, batch.driver_values). The worker
//! refuses `[[amplification_count]]` for `k > 1`, which reads the same word. Driver word 108 keeps a written layer
//! only in a layered pass (Apple ANDs the layer with it), so a layer-writing pipeline draws through its
//! "layered 1" variant while the pass has more than one layer.
//!
//! Refused: a count above 2 (Apple GPUs' maximum) or of 0; view mappings with a non-zero offset (the count-1 program
//! never reads them; Apple's count-2 program does, through pointer-table slot 58, and writes one record per view,
//! which needs vertex amplification hardware state Borealis does not program); amplification in a rate-mapped
//! pass; a draw under 2 views with a function that reads `[[amplification_count]]`, or `[[amplification_id]]` outside
//! an ordinary draw's vertex function (a mesh or patch draw that reads neither is the same for each view: it is replayed
//! as it is); a draw under 2 views whose vertex, mesh or object function stores to memory ([`once`]: each view would
//! store again); and, without the native AGX compiler, any amplified draw whose program reads the amplification id
//! (metal2vulkan's own translation has none).
use super::*;

pub(super) const C_RE_AMPLIFY: u32 = 111;
/// `maxVertexAmplificationCount` of Apple GPUs.
const MAX_COUNT: u32 = 2;

/// What one function's own AIR module names. Never a whole library: an app's default.metallib holds every function
/// of the app, and one that reads the count would refuse the pipelines of all the others.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Uses {
    pub id: bool,
    pub layer: bool,
    /// Reads a word that a draw replayed for each view would give it wrong, so 2 views are refused.
    pub refused: bool,
}

impl Uses {
    /// With another function of the pipeline, `f`, which no variant for a view exists of.
    pub fn and(self, f: Uses) -> Uses {
        Uses { refused: self.refused || f.refused || f.id, ..self }
    }
}

const REFUSED_WORDS: &str = "REFUSED: a draw under vertex amplification with a function that reads [[amplification_count]], or \
                             [[amplification_id]] outside an ordinary draw's vertex function";

/// Before a draw runs again, for the next view or the next zone of a rate map (raster.rs): refused where a function
/// before the rasterizer stores to memory, which it would do again.
pub(super) fn once(enc: &RenderCommandEncoder) -> Res<()> {
    if enc.stores_before_rasterizer() {
        return Err("REFUSED: a draw replayed for each view of a vertex amplification or each zone of a rate map, with a \
                    vertex, mesh or object function that writes memory"
            .into());
    }
    Ok(())
}

pub(super) fn uses(code: &[u8]) -> Uses {
    Uses {
        id: contains(code, b"air.amplification_id"),
        layer: contains(code, b"air.render_target_array_index"),
        refused: contains(code, b"air.amplification_count"),
    }
}

/// The parts of a pipeline's RPS_NEW compiler request a variant changes the header of.
#[cfg_attr(not(feature = "native-agx"), allow(dead_code))]
pub(super) struct Source {
    pub desc: RenderPipelineDescriptor,
    /// The descriptor's first line, without its newline.
    pub header: String,
    /// The stage name lines that follow it.
    pub names: String,
    pub state: String,
    /// The request's records after its text, as RPS_NEW sent them: the vertex library, the fragment library with its
    /// linked-function libraries, and the dynamic libraries they name. Kept, not looked up by library id when a
    /// variant is first drawn: an app may release a pipeline's library once the pipeline is made (mtlprobe's
    /// layered-rendering check does), and the pipeline still draws.
    pub records: Vec<u8>,
}

impl Source {
    /// The compiler request of view `view` (1-based) in a layered pass or not: RPS_NEW's own, its header suffixed.
    #[cfg_attr(not(feature = "native-agx"), allow(dead_code))]
    pub fn request(&self, view: u32, layered: bool) -> Vec<u8> {
        variant_request(&self.header, &self.names, &self.state, &self.records, view, layered)
    }
}

/// RPS_NEW's request text and records, the header line suffixed with view `view` and layered or not.
#[cfg_attr(not(feature = "native-agx"), allow(dead_code))]
fn variant_request(header: &str, names: &str, state: &str, records: &[u8], view: u32, layered: bool) -> Vec<u8> {
    let mut request = Wr::default();
    request.text(&format!("{header} view {view} layered {}\n{names}", u8::from(layered))).text(state);
    request.0.extend_from_slice(records);
    request.0
}

/// Per-pipeline amplification facts and compiled variants, by pipeline id.
#[derive(Default)]
pub(super) struct Pipelines {
    pub uses: HashMap<u64, Uses>,
    pub sources: HashMap<u64, Source>,
    variants: HashMap<(u64, u32, bool), RenderPipelineState>,
}

impl Pipelines {
    pub fn remove(&mut self, id: u64) {
        self.uses.remove(&id);
        self.sources.remove(&id);
        self.variants.retain(|k, _| k.0 != id);
    }
}

/// The render encoder's amplification state.
#[derive(Debug, Default)]
pub(super) struct Encoder {
    pub count: u32,
    pub layered: bool,
    pub pipeline: Option<u64>,
}

impl Encoder {
    pub fn begin(layers: u32) -> Self {
        Encoder { count: 1, layered: layers > 1, pipeline: None }
    }

    pub fn set(&mut self, c: &mut Rd) -> Res<()> {
        let (count, n) = (c.u32(), c.u32());
        if count == 0 || count > MAX_COUNT {
            return Err(format!("REFUSED: vertex amplification count {count} (Apple GPUs: 1..={MAX_COUNT})"));
        }
        if n != 0 && n != count {
            return Err(format!("{n} view mappings for amplification count {count}"));
        }
        for _ in 0..n {
            let (vp, rt) = (c.u32(), c.u32());
            if vp != 0 || rt != 0 {
                return Err(format!(
                    "REFUSED: vertex amplification view mapping offsets (viewport {vp}, render target {rt}): the replay runs \
                     Apple's maxVertexAmplificationCount 1 program, which does not read them"
                ));
            }
        }
        if c.short {
            return Err("truncated vertex amplification".into());
        }
        self.count = count;
        Ok(())
    }
}

pub(super) fn is_draw(kind: u32) -> bool {
    matches!(kind, C_RE_DRAW | C_RE_DRAW_INDEXED | C_RE_DRAW_INDIRECT | C_RE_DRAW_INDEXED_INDIRECT)
}

pub(super) fn is_mesh_draw(kind: u32) -> bool {
    matches!(
        kind,
        C_RE_DRAW_MESH_THREADGROUPS | C_RE_DRAW_MESH_THREADS | C_RE_DRAW_MESH_INDIRECT | C_RE_DRAW_PATCHES | C_RE_DRAW_INDEXED_PATCHES
    )
}

impl State {
    /// The pipeline for view `view` (1-based) in a layered pass or not, compiled on first use.
    fn amp_variant(&mut self, id: u64, view: u32, layered: bool) -> Res<RenderPipelineState> {
        if view == 1 && !layered {
            return self.rps(id).cloned();
        }
        if let Some(p) = self.amp.variants.get(&(id, view, layered)) {
            return Ok(p.clone());
        }
        #[cfg(feature = "native-agx")]
        {
            let src = self.amp.sources.get(&id).ok_or_else(|| {
                format!("REFUSED: pipeline {id:#x} has no compiler request for its view {view} / layered variant")
            })?;
            let request = src.request(view, layered);
            let p = self
                .device
                .native_render_pipeline_state(&src.desc, &request, sampler_ids)
                .map_err(|e| format!("pipeline {id:#x} view {view} layered {layered}: {e}"))?;
            self.amp.variants.insert((id, view, layered), p.clone());
            Ok(p)
        }
        #[cfg(not(feature = "native-agx"))]
        Err(format!(
            "REFUSED: vertex amplification view {view} of pipeline {id:#x} needs the native AGX compiler (metal2vulkan's \
             translation has no amplification id)"
        ))
    }

    /// After `C_RE_PIPELINE`: a layer-writing Apple program in a layered pass draws through its layered variant.
    pub(super) fn amp_pipeline(&mut self, enc: &mut RenderCommandEncoder, a: &mut Encoder, id: u64) -> Res<()> {
        a.pipeline = Some(id);
        let u = self.amp.uses.get(&id).copied().unwrap_or_default();
        if cfg!(feature = "native-agx") && a.layered && u.layer && matches!(self.objs.get(&id), Some(Obj::Rps(_))) {
            let p = self.amp_variant(id, 1, true)?;
            enc.set_render_pipeline_state(&p).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// What function `f` reads and writes of the amplification (0: no function).
    pub(super) fn amp_function(&self, f: u64) -> Uses {
        self.func(f).map_or(Uses::default(), |d| uses(d.function.bitcode()))
    }

    /// How often a mesh or patch draw runs: once per view.
    pub(super) fn amp_views(&self, a: &Encoder) -> Res<u32> {
        let uses = a.pipeline.and_then(|id| self.amp.uses.get(&id)).copied().unwrap_or_default();
        if a.count > 1 && (uses.refused || uses.id) {
            return Err(REFUSED_WORDS.into());
        }
        Ok(a.count.max(1))
    }

    /// A render command while the count is above 1: each draw runs once per view. Returns whether it handled it.
    pub(super) fn amp_command(&mut self, enc: &mut RenderCommandEncoder, a: &Encoder, kind: u32, body: &[u8]) -> Res<bool> {
        if a.count <= 1 || !is_draw(kind) {
            return Ok(false);
        }
        let id = a.pipeline.ok_or("amplified draw without a pipeline")?;
        if !matches!(self.objs.get(&id), Some(Obj::Rps(_))) {
            return Err(format!("amplified draw through pipeline {id:#x}, which failed or is gone"));
        }
        let u = self.amp.uses.get(&id).copied().unwrap_or_default();
        if u.refused {
            return Err(REFUSED_WORDS.into());
        }
        let layered = cfg!(feature = "native-agx") && a.layered && u.layer;
        for view in 1..=a.count {
            if view > 1 {
                once(enc)?;
            }
            let p = self.amp_variant(id, if u.id { view } else { 1 }, layered)?;
            enc.set_render_pipeline_state(&p).map_err(|e| e.to_string())?;
            self.render_command(enc, kind, &mut Rd::new(body))?;
        }
        // Leave the pipeline an unamplified draw would use.
        let p = self.amp_variant(id, 1, layered)?;
        enc.set_render_pipeline_state(&p).map_err(|e| e.to_string())?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn counts_and_mappings() {
        let mut a = Encoder::begin(2);
        assert!(a.layered);
        a.set(&mut Rd::new(&body(&[2, 0]))).unwrap();
        assert_eq!(a.count, 2);
        a.set(&mut Rd::new(&body(&[2, 2, 0, 0, 0, 0]))).unwrap();
        for bad in [&[0u32, 0][..], &[3, 0], &[2, 1, 0, 0], &[2, 2, 0, 0, 0, 1], &[2, 2, 1, 0, 0, 0], &[2]] {
            assert!(a.set(&mut Rd::new(&body(bad))).is_err(), "{bad:?}");
        }
        assert!(!Encoder::begin(1).layered);
    }

    #[test]
    fn air_names() {
        assert_eq!(uses(b"..air.amplification_idushortamp..air.render_target_array_index"), Uses { id: true, layer: true, refused: false });
        assert_eq!(uses(b"air.viewport_array_index"), Uses::default());
        let count = uses(b"air.amplification_count air.viewport_array_index");
        assert_eq!(count, Uses { refused: true, ..Uses::default() });
        // an ordinary draw's vertex function may read the id, no function the count
        let (none, id) = (Uses::default(), Uses { id: true, ..Uses::default() });
        assert_eq!(id.and(none), id);
        assert!(none.and(id).refused && id.and(id).refused && none.and(count).refused && count.and(none).refused);
    }

    /// A variant's request is RPS_NEW's with the header suffixed: the same state text and the same records (every
    /// library, the linked and dynamic ones too), whatever the app released since.
    #[test]
    fn variant_request_keeps_the_records() {
        let header = "colors [\"RGBA8Unorm\"] depth 0 stencil 0 samples 1 topo 3";
        let (names, state) = ("vert: feat_layer_vertex\nfrag: feat_k_fragment\n", "[colors]\nNone\n[]\nNone\n");
        // a vertex record, a fragment record with a linked library after its own, a dynamic library record
        let records = body(&[3, 0x41_42_43, 8, 0x46_47_48, 0x6c_69_6e_6b, 5, 0x6479_6e61, 0x6d]);
        let mut want = Wr::default();
        want.text(&format!("{header} view 1 layered 1\n{names}")).text(state);
        want.0.extend_from_slice(&records);
        assert_eq!(variant_request(header, names, state, &records, 1, true), want.0);
        let v2 = variant_request(header, names, state, &records, 2, false);
        assert!(v2.ends_with(&records));
        assert!(String::from_utf8_lossy(&v2).contains(" view 2 layered 0\nvert: feat_layer_vertex\n"));
        assert_eq!(variant_request(header, names, state, &[], 1, true).len() + records.len(), want.0.len());
    }
}

//! x86Sim modern-raster: rasterization rate maps (`MTLRasterizationRateMap`, Metal 3 variable rasterization rate).
//!
//! Wire (requests 90-99 and render commands 110-119 are this module's):
//! * `RRM_NEW` (90) `{u64 id, u64 screenWidth, u64 screenHeight, u32 layerCount, u32 pad,
//!   layerCount x {u32 horizontalCount, u32 verticalCount, f32 horizontal[], f32 vertical[]}}`
//!   -> `{i32 status, u32 layerCount, layerCount x {u64 physicalWidth, u64 physicalHeight}}` or, refused,
//!   `{i32 -1, u32 0, u32 len, text}`.
//! * `C_RE_RATE_MAP` (110) `{u64 rateMap}`: the render pass just begun (`C_RENDER_PASS`) rasterizes through that map
//!   (`MTLRenderPassDescriptor.rasterizationRateMap`); sent before any other command of the encoder.
//!
//! A map splits the screen into a grid of zones, `horizontalCount` columns of equal screen width and `verticalCount`
//! rows of equal screen height, each rasterized at its column's and row's rate: screen `[s0, s1)` of a zone covers
//! physical `[p0, p0 + (s1 - s0) * rate)`, the zones packed from 0, so a physical pixel centre `p` samples screen
//! `s0 + (p - p0) / rate`. Viewports and scissors stay in screen space. That mapping is affine inside each zone,
//! so rasterizing a draw through the zone's affine image of the screen viewport, scissored to the zone's physical
//! rectangle, covers exactly the physical pixels whose screen sample the primitive covers, with the same
//! barycentrics (an affine map keeps them): each draw is replayed once per zone that way. The Apple-compiled
//! programs are the pipeline's own (a rate map is pass state; Apple compiles nothing differently for it).
//!
//! Refused (exact or nothing): a zone whose physical size is not a whole number of pixels, a screen size the
//! zone count does not divide, rates outside (0, 1], more than one layer, viewport or scissor arrays, a scissor
//! edge that maps between physical pixels, a draw in more than one zone whose vertex, mesh or object function stores
//! to memory (each zone would store again), and every render command this module does not know (each draw kind is
//! listed: one it does not replay would draw once through the wrong mapping).
use super::*;
use std::sync::Arc;

pub(super) const RRM_NEW: u32 = 90;
pub(super) const C_RE_RATE_MAP: u32 = 110;

/// Zones per axis accepted (Metal's sample counts per layer axis are small; this bounds the replay).
const MAX_ZONES: usize = 1024;

/// Screen `[s0, s1)` rasterized at physical `[p0, p1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Zone {
    pub s0: u64,
    pub s1: u64,
    pub p0: u64,
    pub p1: u64,
}

impl Zone {
    fn rate(&self) -> f64 {
        (self.p1 - self.p0) as f64 / (self.s1 - self.s0) as f64
    }

    /// Physical coordinate of screen coordinate `s` (affine inside the zone).
    fn map(&self, s: f64) -> f64 {
        self.p0 as f64 + (s - self.s0 as f64) * self.rate()
    }

    /// Screen `[a, b)` cut to the zone, in physical pixels; refused if an edge maps between pixels.
    fn cut(&self, a: u64, b: u64) -> Result<(u64, u64), String> {
        let (a, b) = (a.clamp(self.s0, self.s1), b.clamp(self.s0, self.s1));
        if a >= b {
            return Ok((self.p0, self.p0));
        }
        let (pa, pb) = (self.map(a as f64), self.map(b as f64));
        if pa.fract() != 0.0 || pb.fract() != 0.0 {
            return Err(format!("scissor edge {a}..{b} maps between physical pixels ({pa}..{pb}) at rate {}", self.rate()));
        }
        Ok((pa as u64, pb as u64))
    }
}

/// One axis of a layer: equal screen zones at their rates.
pub(super) fn zones(screen: u64, rates: &[f32]) -> Result<Vec<Zone>, String> {
    let n = rates.len() as u64;
    if rates.is_empty() || rates.len() > MAX_ZONES {
        return Err(format!("{} zones (1..={MAX_ZONES})", rates.len()));
    }
    if screen == 0 || screen % n != 0 {
        return Err(format!("screen size {screen} is not a multiple of the zone count {n}"));
    }
    let w = screen / n;
    let mut out = Vec::with_capacity(rates.len());
    let mut p = 0u64;
    for (i, &r) in rates.iter().enumerate() {
        if !(r > 0.0 && r <= 1.0) {
            return Err(format!("zone {i} rate {r} outside (0, 1]"));
        }
        let size = w as f64 * r as f64;
        if size.fract() != 0.0 {
            return Err(format!("zone {i}: {w} screen pixels at rate {r} are {size} physical pixels, not a whole number"));
        }
        let s0 = i as u64 * w;
        out.push(Zone { s0, s1: s0 + w, p0: p, p1: p + size as u64 });
        p += size as u64;
    }
    Ok(out)
}

pub(super) struct RateMap {
    pub screen: [u64; 2],
    pub x: Vec<Zone>,
    pub y: Vec<Zone>,
}

impl RateMap {
    pub fn physical(&self) -> [u64; 2] {
        [self.x.last().map_or(0, |z| z.p1), self.y.last().map_or(0, |z| z.p1)]
    }

    pub fn read(r: &mut Rd) -> Result<RateMap, String> {
        let (w, h, layers) = (r.u64(), r.u64(), r.u32());
        r.u32();
        if layers != 1 {
            return Err(format!("{layers} layers (one only: per-layer zones need [[render_target_array_index]] routing)"));
        }
        let (nh, nv) = (r.u32() as usize, r.u32() as usize);
        if nh > MAX_ZONES || nv > MAX_ZONES {
            return Err(format!("{nh}x{nv} zones (at most {MAX_ZONES} per axis)"));
        }
        let hs: Vec<f32> = (0..nh).map(|_| f32::from_bits(r.u32())).collect();
        let vs: Vec<f32> = (0..nv).map(|_| f32::from_bits(r.u32())).collect();
        if r.short || r.at != r.b.len() {
            return Err("malformed rate map".into());
        }
        let x = zones(w, &hs).map_err(|e| format!("horizontal: {e}"))?;
        let y = zones(h, &vs).map_err(|e| format!("vertical: {e}"))?;
        Ok(RateMap { screen: [w, h], x, y })
    }
}

/// The current render encoder's rate map and its screen-space viewport and scissor (applied per zone at each draw).
#[derive(Default)]
pub(super) struct Pass {
    map: Option<Arc<RateMap>>,
    viewport: Option<Viewport>,
    scissor: Option<ScissorRect>,
}

impl Pass {
    pub fn active(&self) -> bool {
        self.map.is_some()
    }

    pub fn set(&mut self, map: Arc<RateMap>) {
        *self = Pass { map: Some(map), viewport: None, scissor: None };
    }

    /// A draw of any kind while a rate map is set: `draw` runs once for each zone that the scissor reaches, through
    /// the zone's viewport.
    pub fn draw(&self, enc: &mut RenderCommandEncoder, draw: impl Fn(&mut RenderCommandEncoder) -> Res<()>) -> Res<()> {
        let map = self.map.as_ref().ok_or("no rate map")?;
        let [sw, sh] = map.screen;
        let v = self.viewport.unwrap_or(Viewport { origin_x: 0.0, origin_y: 0.0, width: sw as f64, height: sh as f64, znear: 0.0, zfar: 1.0 });
        let sc = self.scissor.unwrap_or(ScissorRect { x: 0, y: 0, width: sw, height: sh });
        let mut drawn = false;
        for zy in &map.y {
            let (y0, y1) = zy.cut(sc.y, sc.y.saturating_add(sc.height))?;
            for zx in &map.x {
                let (x0, x1) = zx.cut(sc.x, sc.x.saturating_add(sc.width))?;
                if x0 == x1 || y0 == y1 {
                    continue;
                }
                if std::mem::replace(&mut drawn, true) {
                    amplify::once(enc)?;
                }
                let zv = zone_viewport(&v, zx, zy);
                enc.set_viewport(zv).map_err(|e| format!("rate map zone viewport {zv:?}: {e}"))?;
                enc.set_scissor_rect(ScissorRect { x: x0, y: y0, width: x1 - x0, height: y1 - y0 });
                draw(enc)?;
            }
        }
        Ok(())
    }

    /// One render encoder command while a rate map is set: state is kept in screen space, draws are replayed per
    /// zone, other state goes to `render_command` as it is. Commands not listed are refused.
    pub fn command(&mut self, s: &State, enc: &mut RenderCommandEncoder, kind: u32, body: &[u8]) -> Res<()> {
        let mut c = Rd::new(body);
        match kind {
            C_RE_VIEWPORT => self.viewport = Some(viewport(&mut c)),
            C_RE_SCISSOR => self.scissor = Some(ScissorRect { x: c.u64(), y: c.u64(), width: c.u64(), height: c.u64() }),
            C_RE_VIEWPORTS | C_RE_SCISSORS => {
                let n = c.u32();
                c.u32();
                if n != 1 {
                    return Err(format!("{n} viewports or scissors with a rasterization rate map (one only)"));
                }
                if kind == C_RE_VIEWPORTS {
                    self.viewport = Some(viewport(&mut c));
                } else {
                    self.scissor = Some(ScissorRect { x: c.u64(), y: c.u64(), width: c.u64(), height: c.u64() });
                }
            }
            C_RE_DRAW | C_RE_DRAW_INDEXED | C_RE_DRAW_INDIRECT | C_RE_DRAW_INDEXED_INDIRECT => {
                return self.draw(enc, |enc| s.render_command(enc, kind, &mut Rd::new(body)));
            }
            // a barrier orders the draws before it (each drawn in every zone) before those after it: once
            C_RE_PIPELINE..=C_RE_BUFFER_OFFSET | C_RE_CULL..=C_RE_DEPTH_CLIP | C_RE_USE | C_RE_BARRIER => {
                return s.render_command(enc, kind, &mut c);
            }
            k => return Err(format!("render command {k} with a rasterization rate map (not replayed per zone)")),
        }
        if c.short {
            return Err(format!("truncated render command {kind}"));
        }
        Ok(())
    }
}

/// The physical viewport whose transform is the screen viewport `v` followed by the zones' affine maps.
pub(super) fn zone_viewport(v: &Viewport, zx: &Zone, zy: &Zone) -> Viewport {
    Viewport {
        origin_x: zx.map(v.origin_x),
        origin_y: zy.map(v.origin_y),
        width: v.width * zx.rate(),
        height: v.height * zy.rate(),
        znear: v.znear,
        zfar: v.zfar,
    }
}

impl State {
    /// `RRM_NEW`: answers the layer's physical size (`physicalSizeForLayer:`), which the client's map reports.
    pub(super) fn rrm_new(&mut self, r: &mut Rd) -> Vec<u8> {
        let id = r.u64();
        let mut w = Wr::default();
        match RateMap::read(r) {
            Ok(m) => {
                let [pw, ph] = m.physical();
                w.i32(0).u32(1).u64(pw).u64(ph);
                self.rate_maps.insert(id, Arc::new(m));
            }
            Err(e) => {
                eprintln!("mtlvk: {}RRM_NEW {id:#x} refused: {e}", super::refusal());
                w.i32(-1).u32(0).text(&format!("rasterization rate map: {e}"));
            }
        }
        w.0
    }

    pub(super) fn rate_map(&self, id: u64) -> Res<Arc<RateMap>> {
        self.rate_maps.get(&id).cloned().ok_or_else(|| format!("no rasterization rate map {id:#x}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_zone_map() {
        let x = zones(256, &[1.0, 0.25]).unwrap();
        assert_eq!(x, vec![Zone { s0: 0, s1: 128, p0: 0, p1: 128 }, Zone { s0: 128, s1: 256, p0: 128, p1: 160 }]);
        // screen x = 132 is physical 129: one physical column of the quarter-rate zone
        assert_eq!(x[1].map(132.0), 129.0);
        let v = Viewport { origin_x: 0.0, origin_y: 0.0, width: 256.0, height: 64.0, znear: 0.0, zfar: 1.0 };
        let y = zones(64, &[1.0]).unwrap();
        let zv = zone_viewport(&v, &x[1], &y[0]);
        assert_eq!((zv.origin_x, zv.width, zv.height), (96.0, 64.0, 64.0));
        assert_eq!(x[1].cut(0, 256).unwrap(), (128, 160));
        assert_eq!(x[1].cut(0, 128).unwrap(), (128, 128));
        assert!(x[1].cut(0, 130).is_err());
    }

    #[test]
    fn refusals() {
        assert!(zones(256, &[1.0, 0.3]).is_err());
        assert!(zones(255, &[1.0, 0.5]).is_err());
        assert!(zones(256, &[0.0]).is_err());
        assert!(zones(256, &[1.5]).is_err());
        assert!(zones(256, &[]).is_err());
    }
}

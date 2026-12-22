//! The device chrome: one premultiplied ARGB8888 picture drawn over the screen (transparent
//! outside the chassis with a soft ambient drop shadow, floating macOS Simulator.app-style
//! titlebar above the phone, brushed titanium outer frame with antenna breaks, pure-black OLED
//! glass bezel, earpiece speaker slit, metallic side buttons, and an Apple continuous-corner
//! squircle cutout over the display), drawn on the CPU only when the window's size, scale or
//! rotation changes.

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && y >= self.y && x < self.x + self.w && y < self.y + self.h
    }
    pub fn grow(&self, d: f32) -> Rect {
        Rect { x: self.x - d, y: self.y - d, w: self.w + 2.0 * d, h: self.h + 2.0 * d }
    }
    pub fn scale(&self, k: f32) -> Rect {
        Rect { x: self.x * k, y: self.y * k, w: self.w * k, h: self.h * k }
    }
}

/// Signed distance to a rounded rectangle with circular corners (used for pills/buttons/titlebar).
fn sd_round(px: f32, py: f32, r: &Rect, rad: f32) -> f32 {
    let (cx, cy) = (r.x + r.w * 0.5, r.y + r.h * 0.5);
    let rad = rad.min(r.w * 0.5).min(r.h * 0.5).max(0.0);
    let qx = (px - cx).abs() - (r.w * 0.5 - rad);
    let qy = (py - cy).abs() - (r.h * 0.5 - rad);
    let (ox, oy) = (qx.max(0.0), qy.max(0.0));
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - rad
}

/// Approximate Euclidean signed distance to an Apple-style continuous-corner rounded rectangle
/// (superellipse p = 2.85). Exact sign and unit gradient near the boundary for crisp AA.
pub fn sd_squircle(px: f32, py: f32, r: &Rect, rad: f32) -> f32 {
    let (hw, hh) = (r.w * 0.5, r.h * 0.5);
    let rad = rad.min(hw).min(hh).max(0.5);
    let dx = (px - (r.x + hw)).abs() - (hw - rad);
    let dy = (py - (r.y + hh)).abs() - (hh - rad);
    if dx <= 0.0 || dy <= 0.0 {
        return dx.max(dy) - rad;
    }
    const P: f32 = 2.85;
    let ux = dx / rad;
    let uy = dy / rad;
    let up = ux.powf(P) + uy.powf(P);
    let norm = up.powf(1.0 / P);
    let gx = ux.powf(P - 1.0);
    let gy = uy.powf(P - 1.0);
    let grad = (gx * gx + gy * gy).sqrt();
    if grad > 1e-6 {
        rad * (norm - 1.0) * up.powf(1.0 - 1.0 / P) / grad
    } else {
        -rad
    }
}

/// Signed distance to a line segment AB.
fn sd_seg(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let (pax, pay) = (px - ax, py - ay);
    let (bax, bay) = (bx - ax, by - ay);
    let h = ((pax * bax + pay * bay) / (bax * bax + bay * bay).max(1e-6)).clamp(0.0, 1.0);
    ((pax - bax * h).powi(2) + (pay - bay * h).powi(2)).sqrt()
}

fn cov(d: f32) -> f32 {
    (0.5 - d).clamp(0.0, 1.0)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn over(dst: [f32; 4], c: [f32; 3], a: f32) -> [f32; 4] {
    [
        c[0] * a + dst[0] * (1.0 - a),
        c[1] * a + dst[1] * (1.0 - a),
        c[2] * a + dst[2] * (1.0 - a),
        a + dst[3] * (1.0 - a),
    ]
}

pub struct Titlebar {
    /// Floating dark-glass bar rectangle (buffer pixels).
    pub rect: Rect,
    /// Title string rendered centered inside the bar.
    pub title: String,
    /// Close button circle center + radius (buffer pixels).
    pub close: Rect,
    /// Home quick-action button rect (buffer pixels).
    pub home: Rect,
    /// Rotate quick-action button rect (buffer pixels).
    pub rotate: Rect,
    /// Pixel scale factor (buffer px per logical px).
    pub scale: f32,
}

pub struct Frame {
    pub screen: Rect,
    /// Display inner corner radius (buffer pixels; 62 pt on iPhone 17 Pro).
    pub corner: f32,
    /// Pure-black OLED glass bezel thickness around the display (buffer pixels).
    pub glass: f32,
    /// Metallic titanium outer rail thickness around the glass bezel (buffer pixels).
    pub rail: f32,
    /// Ambient drop-shadow blur radius in the transparent outer padding (0 to disable).
    pub shadow_blur: f32,
    /// Vertical offset for the ambient drop shadow (buffer pixels).
    pub shadow_y: f32,
    /// Side button rectangles (buffer pixels).
    pub buttons: Vec<Rect>,
    /// Antenna band rectangles crossing the titanium rail (buffer pixels).
    pub antennas: Vec<Rect>,
    /// Earpiece speaker slit rectangle inside the top glass bezel (buffer pixels).
    pub speaker: Option<Rect>,
    /// Optional floating Simulator.app-style titlebar above the device frame.
    pub titlebar: Option<Titlebar>,
}

impl Frame {
    pub fn bezel(&self) -> f32 {
        self.glass + self.rail
    }
}

// Resolve the desktop face once. Keep font lookup and rasterization off the frame path.
fn title_font() -> Option<&'static ab_glyph::FontVec> {
    use std::sync::OnceLock;
    static FONT: OnceLock<Option<ab_glyph::FontVec>> = OnceLock::new();
    FONT.get_or_init(|| {
        let face = std::process::Command::new("fc-match")
            .args(["-f", "%{file}", "sans-serif:weight=demibold"])
            .output().ok().and_then(|o| String::from_utf8(o.stdout).ok());
        let font = face.as_deref().into_iter().chain([
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/google-noto/NotoSans-SemiBold.ttf",
        ]).find_map(|path| ab_glyph::FontVec::try_from_vec(std::fs::read(path).ok()?).ok());
        font
    }).as_ref()
}

fn draw_title(out: &mut [u32], stride: u32, tb: &Titlebar) {
    use ab_glyph::{point, Font, ScaleFont};
    let Some(face) = title_font() else { return };
    let left = tb.close.x + tb.close.w + 8.0 * tb.scale;
    let right = tb.home.x - 8.0 * tb.scale;
    if right <= left { return; }

    // ab_glyph scales by ascent minus descent. Size the text by em instead.
    let em = face.units_per_em().unwrap_or(face.height_unscaled());
    let font = face.as_scaled(13.0 * tb.scale * face.height_unscaled() / em);
    let mut glyphs = Vec::new();
    let mut width = 0.0;
    for ch in tb.title.chars() {
        let id = font.glyph_id(ch);
        let advance = font.h_advance(id);
        if width + advance > right - left {
            let dots = font.glyph_id('…');
            let end = right - left - font.h_advance(dots);
            while width > end {
                let Some((_, x)) = glyphs.pop() else { return };
                width = x;
            }
            glyphs.push((dots, width));
            width += font.h_advance(dots);
            break;
        }
        glyphs.push((id, width));
        width += advance;
    }

    let center = tb.rect.x + (tb.rect.w - width) * 0.5;
    let x0 = center.max(left).min(right - width).round();
    let baseline = (tb.rect.y + (tb.rect.h + font.ascent() + font.descent()) * 0.5).round();
    for (id, x) in glyphs {
        let Some(g) = font.outline_glyph(id.with_scale_and_position(font.scale(), point(x0 + x, baseline))) else { continue };
        let origin = g.px_bounds().min;
        g.draw(|dx, dy, coverage| {
            let x = origin.x as i32 + dx as i32;
            let y = origin.y as i32 + dy as i32;
            if x < left as i32 || x >= right as i32 || x < 0 || x >= stride as i32 || y < 0 { return; }
            let Some(pixel) = out.get_mut(y as usize * stride as usize + x as usize) else { return };
            let blend = |dst: u8, src: u8| (dst as f32 + (src as f32 - dst as f32) * coverage).round() as u8;
            let [b, g, r, a] = pixel.to_le_bytes();
            *pixel = u32::from_le_bytes([blend(b, 248), blend(g, 243), blend(r, 243), blend(a, 255)]);
        });
    }
}

/// The frame at w x h buffer pixels (all geometry already in buffer pixels), as ARGB8888
/// premultiplied words.
pub fn draw(w: u32, h: u32, f: &Frame) -> Vec<u32> {
    let bezel = f.bezel();
    let body = f.screen.grow(bezel);
    let body_rad = f.corner + bezel;
    let rail = f.rail.max(1.0);
    let mut out = vec![0u32; (w * h) as usize];

    // Fast skip for the transparent display interior (away from rounded screen corners).
    let inner = Rect {
        x: f.screen.x + f.corner + 1.0,
        y: f.screen.y + f.corner + 1.0,
        w: (f.screen.w - 2.0 * (f.corner + 1.0)).max(0.0),
        h: (f.screen.h - 2.0 * (f.corner + 1.0)).max(0.0),
    };
    let (cx, cy) = (body.x + body.w * 0.5, body.y + body.h * 0.5);
    let inv_hw = 1.0 / (body.w * 0.5).max(1.0);
    let inv_hh = 1.0 / (body.h * 0.5).max(1.0);

    // Titanium / Black Titanium Simulator.app palette
    let outer_lip = [0.15, 0.15, 0.16];
    let ti_hi = [0.56, 0.55, 0.54];
    let ti_mid = [0.34, 0.34, 0.35];
    let ti_dark = [0.19, 0.19, 0.20];
    let groove = [0.04, 0.04, 0.05];
    let glass_c = [0.0, 0.0, 0.0];
    let antenna_c = [0.12, 0.12, 0.13];

    for y in 0..h {
        let py = y as f32 + 0.5;
        let row = &mut out[(y * w) as usize..((y + 1) * w) as usize];
        let in_y_mid = inner.h > 0.0 && py > inner.y && py < inner.y + inner.h;
        for x in 0..w {
            let px = x as f32 + 0.5;
            if in_y_mid && px > f.screen.x + 1.0 && px < f.screen.x + f.screen.w - 1.0 {
                continue;
            }
            if inner.w > 0.0 && px > inner.x && px < inner.x + inner.w && py > f.screen.y + 1.0 && py < f.screen.y + f.screen.h - 1.0 {
                continue;
            }

            let mut c = [0.0f32; 4];

            // 0. Floating Simulator.app titlebar above the device frame (if enabled).
            if let Some(tb) = &f.titlebar {
                let rad = (tb.rect.h * 0.32).min(11.0 * tb.scale);
                let pad_tb = f.shadow_blur + 4.0;
                if px >= tb.rect.x - pad_tb && px <= tb.rect.x + tb.rect.w + pad_tb
                    && py >= tb.rect.y - pad_tb && py <= tb.rect.y + tb.rect.h + pad_tb
                {
                    if f.shadow_blur > 0.5 {
                        let d_sh = sd_round(px, py - f.shadow_y * 0.7, &tb.rect, rad);
                        if d_sh > -1.0 && d_sh < f.shadow_blur * 0.8 {
                            let t = (d_sh / (f.shadow_blur * 0.8)).clamp(0.0, 1.0);
                            let a = 0.24 * (1.0 - t).powf(2.4);
                            if a > 0.001 {
                                c = over(c, [0.0, 0.0, 0.0], a);
                            }
                        }
                    }
                    let d_tb = sd_round(px, py, &tb.rect, rad);
                    let a_tb = cov(d_tb);
                    if a_tb > 0.0 {
                        // Frosted dark macOS toolbar pill with subtle top gradient and 1px hairline border
                        let vy = ((py - tb.rect.y) / tb.rect.h.max(1.0)).clamp(0.0, 1.0);
                        let mut bg = lerp3([0.16, 0.16, 0.18], [0.10, 0.10, 0.11], vy);
                        let rim_w = (1.1 * tb.scale).max(1.0);
                        if -d_tb < rim_w {
                            let edge_hi = if vy < 0.35 { [0.36, 0.36, 0.39] } else { [0.24, 0.24, 0.26] };
                            bg = lerp3(edge_hi, bg, ((-d_tb) / rim_w).clamp(0.0, 1.0));
                        }
                        c = over(c, bg, a_tb * 0.90);

                        // Close button (macOS coral-red traffic light circle)
                        let (ccx, ccy) = (tb.close.x + tb.close.w * 0.5, tb.close.y + tb.close.h * 0.5);
                        let cr = tb.close.w.min(tb.close.h) * 0.5;
                        let dc = ((px - ccx).powi(2) + (py - ccy).powi(2)).sqrt() - cr;
                        let ac = cov(dc);
                        if ac > 0.0 {
                            let col = if -dc < 1.0 * tb.scale { [0.85, 0.27, 0.24] } else { [1.0, 0.37, 0.34] };
                            c = over(c, col, ac);
                        }

                        // Home quick-action icon (rounded square outline)
                        let (hcx, hcy) = (tb.home.x + tb.home.w * 0.5, tb.home.y + tb.home.h * 0.5);
                        let hsz = tb.home.w.min(tb.home.h) * 0.62;
                        let hr = Rect { x: hcx - hsz * 0.5, y: hcy - hsz * 0.5, w: hsz, h: hsz };
                        let dh = sd_round(px, py, &hr, hsz * 0.28).abs() - 0.65 * tb.scale;
                        let ah = cov(dh);
                        if ah > 0.0 {
                            c = over(c, [0.84, 0.84, 0.88], ah * 0.88);
                        }

                        // Rotate quick-action icon (open ring + arrow tip)
                        let (rcx, rcy) = (tb.rotate.x + tb.rotate.w * 0.5, tb.rotate.y + tb.rotate.h * 0.5);
                        let rr = tb.rotate.w.min(tb.rotate.h) * 0.30;
                        let dxr = px - rcx;
                        let dyr = py - rcy;
                        let dist_r = (dxr * dxr + dyr * dyr).sqrt();
                        let stroke = 0.65 * tb.scale;
                        let mut d_rot = 1e6f32;
                        // 270-degree arc (leave top-right gap open)
                        if !(dxr > 0.0 && dyr < -0.15 * rr) {
                            d_rot = d_rot.min((dist_r - rr).abs() - stroke);
                        }
                        // Arrow head at top pointing right
                        let ax = rcx + rr * 0.15;
                        let ay = rcy - rr;
                        let tip = 2.6 * tb.scale;
                        d_rot = d_rot.min(sd_seg(px, py, ax, ay, ax - tip, ay - tip * 0.7) - stroke);
                        d_rot = d_rot.min(sd_seg(px, py, ax, ay, ax - tip, ay + tip * 0.7) - stroke);
                        let ar = cov(d_rot);
                        if ar > 0.0 {
                            c = over(c, [0.84, 0.84, 0.88], ar * 0.88);
                        }
                    }
                }
            }

            // 1. Soft translucent ambient drop shadow in the transparent outer padding.
            if f.shadow_blur > 0.5 {
                let d_sh = sd_squircle(px, py - f.shadow_y, &body, body_rad);
                if d_sh > -2.0 && d_sh < f.shadow_blur {
                    let t = (d_sh / f.shadow_blur).clamp(0.0, 1.0);
                    let a = 0.28 * (1.0 - t).powf(2.4);
                    if a > 0.001 {
                        c = over(c, [0.0, 0.0, 0.0], a);
                    }
                }
            }

            // 2. Metallic titanium side buttons.
            for b in &f.buttons {
                if px < b.x - 1.5 || px > b.x + b.w + 1.5 || py < b.y - 1.5 || py > b.y + b.h + 1.5 {
                    continue;
                }
                let a = cov(sd_round(px, py, b, b.w.min(b.h) * 0.45));
                if a > 0.0 {
                    let t_len = if b.h >= b.w {
                        ((py - b.y) / b.h.max(1.0)).clamp(0.0, 1.0)
                    } else {
                        ((px - b.x) / b.w.max(1.0)).clamp(0.0, 1.0)
                    };
                    let sheen = 1.0 - (2.0 * t_len - 1.0).abs();
                    let col = lerp3([0.19, 0.19, 0.20], [0.38, 0.37, 0.37], sheen * 0.75 + 0.15);
                    c = over(c, col, a);
                }
            }

            // 3. Phone chassis: brushed titanium rail + pure-black OLED glass bezel.
            let d_body = sd_squircle(px, py, &body, body_rad);
            let a_body = cov(d_body);
            if a_body > 0.0 {
                let depth = (-d_body).max(0.0);
                let mut col = if depth < rail {
                    let u = (depth / rail).clamp(0.0, 1.0);
                    let nx = (px - cx) * inv_hw;
                    let ny = (py - cy) * inv_hh;
                    let light = (0.55 - 0.22 * ny - 0.14 * nx).clamp(0.0, 1.0);
                    let hi = lerp3(ti_mid, ti_hi, light);
                    let base = if u < 0.18 {
                        lerp3(outer_lip, hi, smoothstep(0.0, 0.18, u))
                    } else if u < 0.55 {
                        lerp3(hi, ti_mid, smoothstep(0.18, 0.55, u))
                    } else if u < 0.85 {
                        lerp3(ti_mid, ti_dark, smoothstep(0.55, 0.85, u))
                    } else {
                        lerp3(ti_dark, groove, smoothstep(0.85, 1.0, u))
                    };
                    let mut out_col = base;
                    for ant in &f.antennas {
                        if px >= ant.x - 1.0 && px <= ant.x + ant.w + 1.0 && py >= ant.y - 1.0 && py <= ant.y + ant.h + 1.0 {
                            let aa = cov(sd_round(px, py, ant, 0.0));
                            if aa > 0.0 {
                                out_col = lerp3(out_col, antenna_c, aa * 0.85);
                            }
                        }
                    }
                    out_col
                } else {
                    let glass_d = depth - rail;
                    if glass_d < 1.5 {
                        lerp3([0.07, 0.07, 0.08], glass_c, smoothstep(0.0, 1.5, glass_d))
                    } else {
                        glass_c
                    }
                };

                // 4. Earpiece speaker micro-slit in the top black glass bezel.
                if let Some(sp) = &f.speaker {
                    if px >= sp.x - 1.5 && px <= sp.x + sp.w + 1.5 && py >= sp.y - 1.5 && py <= sp.y + sp.h + 1.5 {
                        let sa = cov(sd_round(px, py, sp, sp.w.min(sp.h) * 0.5));
                        if sa > 0.0 {
                            let sy = ((py - sp.y) / sp.h.max(1.0)).clamp(0.0, 1.0);
                            let sc = lerp3([0.08, 0.08, 0.09], [0.16, 0.16, 0.18], sy);
                            col = lerp3(col, sc, sa);
                        }
                    }
                }

                c = over(c, col, a_body);

                // 5. Cut out the Apple continuous-corner display hole cleanly.
                let hole = cov(sd_squircle(px, py, &f.screen, f.corner));
                if hole > 0.0 {
                    let keep = 1.0 - hole;
                    c = [c[0] * keep, c[1] * keep, c[2] * keep, c[3] * keep];
                }
            }

            let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
            row[x as usize] = q(c[3]) << 24 | q(c[0]) << 16 | q(c[1]) << 8 | q(c[2]);
        }
    }

    if let Some(tb) = &f.titlebar {
        draw_title(&mut out, w, tb);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hole_and_frame() {
        let mut f = Frame {
            screen: Rect { x: 40.0, y: 70.0, w: 120.0, h: 260.0 },
            corner: 18.5,
            glass: 4.1,
            rail: 1.7,
            shadow_blur: 8.0,
            shadow_y: 2.0,
            buttons: vec![Rect { x: 33.0, y: 110.0, w: 2.5, h: 18.0 }],
            antennas: vec![],
            speaker: Some(Rect { x: 86.0, y: 67.5, w: 28.0, h: 1.5 }),
            titlebar: Some(Titlebar {
                rect: Rect { x: 34.0, y: 20.0, w: 132.0, h: 30.0 },
                title: "iPhone 17 Pro".into(),
                close: Rect { x: 44.0, y: 29.0, w: 12.0, h: 12.0 },
                home: Rect { x: 128.0, y: 27.0, w: 16.0, h: 16.0 },
                rotate: Rect { x: 146.0, y: 27.0, w: 16.0, h: 16.0 },
                scale: 1.0,
            }),
        };
        let p = draw(200, 360, &f);
        let at = |x: u32, y: u32| p[(y * 200 + x) as usize];
        assert_eq!(at(100, 200) >> 24, 0); // screen center: transparent
        assert_eq!(at(37, 200) >> 24, 255); // bezel: opaque
        assert_eq!(at(40, 70) >> 24, 255); // screen square corner: covered by squircle bezel
        assert!((at(100, 35) >> 24) > 200); // floating titlebar: visible
        assert_eq!(at(1, 1) >> 24, 0); // outer padding: transparent

        // A long label must not paint over the controls, even in a narrow window.
        if title_font().is_some() {
            let tb = f.titlebar.as_mut().unwrap();
            tb.title = "iPhone 17 Pro · iOS 27.3".into();
            let mut label = vec![0; 200 * 60];
            draw_title(&mut label, 200, tb);
            assert!(label.iter().any(|p| (1..255).contains(&(p >> 24))));
            for row in label.chunks(200) {
                assert!(row[..64].iter().chain(&row[120..]).all(|&p| p == 0));
            }
        }
    }
}

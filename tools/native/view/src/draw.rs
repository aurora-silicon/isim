//! The optional device frame: one premultiplied ARGB picture drawn over the screen (a transparent hole with the
//! screen's rounded corners, the bezel around it and the side buttons), drawn on the CPU only when the window's size,
//! scale or turn changes. Without --bezel there is no such buffer: the screen is a plain rectangle.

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

/// Signed distance from (px, py) to a rounded rectangle (negative inside)
fn sd_round(px: f32, py: f32, r: &Rect, rad: f32) -> f32 {
    let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
    let rad = rad.min(r.w / 2.0).min(r.h / 2.0);
    let qx = (px - cx).abs() - (r.w / 2.0 - rad);
    let qy = (py - cy).abs() - (r.h / 2.0 - rad);
    let (ox, oy) = (qx.max(0.0), qy.max(0.0));
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - rad
}

fn cov(d: f32) -> f32 {
    (0.5 - d).clamp(0.0, 1.0)
}

fn over(dst: [f32; 4], c: [f32; 3], a: f32) -> [f32; 4] {
    // premultiplied "c at alpha a" over dst
    [c[0] * a + dst[0] * (1.0 - a), c[1] * a + dst[1] * (1.0 - a), c[2] * a + dst[2] * (1.0 - a), a + dst[3] * (1.0 - a)]
}

pub struct Frame {
    pub screen: Rect,
    pub corner: f32,
    pub bezel: f32,
    pub buttons: Vec<Rect>,
}

/// The frame at w x h buffer pixels (all geometry already in buffer pixels), as ARGB8888 premultiplied words
pub fn draw(w: u32, h: u32, f: &Frame) -> Vec<u32> {
    let body = f.screen.grow(f.bezel);
    let body_rad = f.corner + f.bezel;
    let rim = (f.bezel * 0.12).max(1.0);
    let (frame_c, rim_c, btn_c) = ([0.10, 0.10, 0.11], [0.30, 0.30, 0.32], [0.20, 0.20, 0.21]);
    let mut out = vec![0u32; (w * h) as usize];
    // only rows / columns near the frame need the distance functions: inside the screen (minus its corners) is
    // transparent, so skip it by spans
    let inner = Rect { x: f.screen.x + f.corner, y: f.screen.y + f.corner, w: f.screen.w - 2.0 * f.corner, h: f.screen.h - 2.0 * f.corner };
    for y in 0..h {
        let py = y as f32 + 0.5;
        let row = &mut out[(y * w) as usize..((y + 1) * w) as usize];
        for x in 0..w {
            let px = x as f32 + 0.5;
            if inner.w > 0.0 && py > inner.y && py < inner.y + inner.h && px > f.screen.x + 1.0 && px < f.screen.x + f.screen.w - 1.0 {
                continue;
            }
            if px > inner.x && px < inner.x + inner.w && py > f.screen.y + 1.0 && py < f.screen.y + f.screen.h - 1.0 {
                continue;
            }
            let mut c = [0.0f32; 4];
            for b in &f.buttons {
                let a = cov(sd_round(px, py, b, b.w.min(b.h) * 0.45));
                if a > 0.0 {
                    c = over(c, btn_c, a);
                }
            }
            let d_body = sd_round(px, py, &body, body_rad);
            let a_body = cov(d_body);
            if a_body > 0.0 {
                // the rim: a lighter band along the body's outer edge
                let t = ((-d_body) / rim).clamp(0.0, 1.0);
                let col = [rim_c[0] + (frame_c[0] - rim_c[0]) * t, rim_c[1] + (frame_c[1] - rim_c[1]) * t, rim_c[2] + (frame_c[2] - rim_c[2]) * t];
                c = over(c, col, a_body);
                // the screen's hole
                let hole = cov(sd_round(px, py, &f.screen, f.corner));
                if hole > 0.0 {
                    c = [c[0] * (1.0 - hole), c[1] * (1.0 - hole), c[2] * (1.0 - hole), c[3] * (1.0 - hole)];
                }
            }
            let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
            row[x as usize] = q(c[3]) << 24 | q(c[0]) << 16 | q(c[1]) << 8 | q(c[2]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hole_and_frame() {
        let f = Frame { screen: Rect { x: 20.0, y: 20.0, w: 60.0, h: 100.0 }, corner: 10.0, bezel: 8.0, buttons: vec![Rect { x: 6.0, y: 40.0, w: 4.0, h: 12.0 }] };
        let p = draw(100, 140, &f);
        let at = |x: u32, y: u32| p[(y * 100 + x) as usize];
        assert_eq!(at(50, 70) >> 24, 0); // screen: transparent
        assert_eq!(at(15, 70) >> 24, 255); // bezel: opaque
        assert_eq!(at(21, 21) >> 24, 255); // the screen's corner: covered
        assert_eq!(at(1, 1) >> 24, 0); // outside: transparent
        assert_eq!(at(7, 45) >> 24, 255); // a button
    }
}

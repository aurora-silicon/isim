//! QuartzCore Home pipeline 0x17, including a texture-only rebind on one encoder.
use super::*;

fn request(s: &mut State, op: u32, body: &Wr) -> Res<Vec<u8>> {
    let reply = s
        .handle(op, &body.0, None)
        .ok_or_else(|| format!("QuartzCore image: no reply to {op}"))?;
    if !reply.starts_with(&[0; 4]) {
        return Err(format!("QuartzCore image: request {op} failed"));
    }
    Ok(reply)
}

fn region(id: u64) -> Wr {
    let mut w = Wr::default();
    w.u64(id)
        .u64(0)
        .u64(0)
        .u64(0)
        .u64(64)
        .u64(64)
        .u64(1)
        .u32(0)
        .u32(0)
        .u64(256)
        .u64(16384)
        .u64(16384);
    w
}

fn read(s: &mut State, id: u64) -> Res<Vec<u8>> {
    let data = request(s, TEX_GETBYTES, &region(id))?;
    if data.len() != 16 + 16384 || data[8..16] != 16384u64.to_le_bytes() {
        return Err(format!("QuartzCore image: bad readback of {id}"));
    }
    Ok(data[16..].to_vec())
}

fn texel(overlay: bool, x: u8, y: u8) -> [u8; 4] {
    if !overlay {
        [x * 3, y * 2, 37, 255]
    } else if x < 32 {
        [0; 4]
    } else {
        [211, 255 - x * 3, y * 4, 255]
    }
}

fn pipeline(s: &mut State, dir: &std::path::Path) -> Res<()> {
    for (id, stage, name) in [(100, "vert", "VfxU10"), (101, "frag", "TimgXc_Isrc")] {
        let data = std::fs::read(dir.join(format!("17-{stage}.metallib")))
            .map_err(err("QuartzCore image library"))?;
        request(
            s,
            LIB_NEW,
            Wr::default().u64(id).u64(data.len() as u64).bytes(&data),
        )?;
        request(
            s,
            FUNC_NEW,
            Wr::default()
                .u64(id + 2)
                .u64(id)
                .u32(name.len() as u32)
                .u32(0)
                .bytes(name.as_bytes()),
        )?;
    }
    let mut desc = Wr::default();
    desc.u64(0x17).u64(102).u64(103);
    // BGRA8Unorm, premultiplied source-over. One packed vertex stream at slot 1.
    for word in [80, 1, 1, 5, 0, 1, 5, 0, 15, 0] {
        desc.u32(word);
    }
    desc.bytes(&[0; 7 * 40]);
    for word in [0, 0, 1, 0, 0, 1, 0, 1, 1, 4, 1, 48, 1, 1] {
        desc.u32(word);
    }
    for (i, (fmt, offset)) in [(31, 0), (29, 16), (29, 24), (27, 32)]
        .into_iter()
        .enumerate()
    {
        desc.u32(i as u32).u32(fmt).u32(offset).u32(1);
    }
    request(s, RPS_NEW, &desc)?;
    s.rps(0x17)?;
    Ok(())
}

fn geometry(s: &mut State) -> Res<()> {
    // As in Home, one buffer contains FS uniforms, MVP, vertices, LOD bias and UV transform.
    let mut bytes = [0u8; 2048];
    let mut floats = |at: usize, values: &[f32]| {
        for (dst, val) in bytes[at..].chunks_exact_mut(4).zip(values) {
            dst.copy_from_slice(&val.to_le_bytes());
        }
    };
    for i in 0..4 {
        floats(512 + i * 20, &[1.0]);
    }
    for (i, (x, y)) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
        .into_iter()
        .enumerate()
    {
        floats(768 + i * 48, &[x, y, 0., 1., x, y]);
    }
    // AIR VfxU10: uv = texcoord0 * texture_matrix.xy + texture_matrix.zw.
    // The Metal viewport maps clip +Y to row zero. Each UV lands at a texel center.
    floats(1536, &[0.5, -0.5, 0.5, 0.5]);
    bytes[1792..1804].copy_from_slice(&[0, 0, 1, 0, 2, 0, 2, 0, 3, 0, 0, 0]);
    let len = bytes.len() as u64;
    request(
        s,
        BUF_NEW,
        Wr::default().u64(1).u64(len).u64(0).u64(0).u32(0).u32(0),
    )?;
    let mut range = Wr::default();
    range.u64(1).u64(0).u64(len);
    let mut write = Wr::default();
    write.bytes(&range.0).bytes(&bytes);
    s.handle(BUF_WRITE, &write.0, None);
    if request(s, BUF_READ, &range)?.get(8..) != Some(bytes.as_slice()) {
        return Err("QuartzCore image: buffer staging failed".into());
    }
    Ok(())
}

pub(super) fn run(device: &Device, dir: &std::path::Path) -> Res<()> {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut s = State::new(
        device.clone(),
        Arc::new(move |op, _, payload| {
            if op == EV_CB_DONE {
                let _ = tx.send(payload);
            }
        }),
    )?;
    s.log = true;
    pipeline(&mut s, dir)?;
    geometry(&mut s)?;
    for (id, format, usage) in [(2, 80, 5), (3, 70, 1), (4, 70, 1)] {
        request(
            &mut s,
            TEX_NEW,
            Wr::default()
                .u64(id)
                .u32(2)
                .u32(format)
                .u64(64)
                .u64(64)
                .u64(1)
                .u32(1)
                .u32(1)
                .u64(1)
                .u64(0x20)
                .u64(usage)
                .u32(0x05040302)
                .u32(1),
        )?;
        if id != 2 {
            let rgba: Vec<u8> = (0..64)
                .flat_map(|y| (0..64).flat_map(move |x| texel(id == 4, x, y)))
                .collect();
            s.handle(TEX_REPLACE, &region(id).bytes(&rgba).0, None);
            if read(&mut s, id)? != rgba {
                return Err(format!("QuartzCore image: texture {id} staging failed"));
            }
        }
    }
    // Nearest, clamp to edge, normalized coordinates.
    request(
        &mut s,
        SAMPLER_NEW,
        Wr::default()
            .u64(5)
            .bytes(&[0; 28])
            .u32(1)
            .u32(0)
            .u32(f32::MAX.to_bits())
            .u32(0)
            .u32(1)
            .u32(0),
    )?;
    s.handle(QUEUE_NEW, &Wr::default().u64(6).0, None);

    let mut stream = Wr::default();
    let mut count = 0;
    let mut cmd = |op, body: &Wr| {
        stream.u32(op).u32(body.0.len() as u32).bytes(&body.0);
        count += 1;
    };
    let mut pass = Wr::default();
    for i in 0..MAX_COLOR + 2 {
        pass.u64(if i == 0 { 2 } else { 0 })
            .u32(0)
            .u32(0)
            .u32(0)
            .u32(2)
            .u32(1)
            .u32(0)
            .f64(1.)
            .f64(0.)
            .f64(1.)
            .f64(1.)
            .u64(0)
            .u32(0)
            .u32(0);
    }
    pass.u64(64).u64(64).u64(0).u64(1);
    cmd(C_RENDER_PASS, &pass);
    cmd(C_RE_PIPELINE, Wr::default().u64(0x17));
    cmd(C_RE_SCISSOR, Wr::default().u64(8).u64(8).u64(48).u64(48));
    for (stage, slot, offset) in [
        (1, 1, 0),
        (0, 2, 512),
        (0, 1, 768),
        (1, 2, 1280),
        (0, 3, 1536),
    ] {
        cmd(
            C_RE_BUFFER,
            Wr::default().u64(1).u64(offset).u32(stage).u32(slot),
        );
    }
    cmd(
        C_RE_SAMPLER,
        Wr::default().u64(5).u32(1).u32(0).u32(0).u32(0).u32(0),
    );
    // AIR TimgXc_Isrc returns the sample from texture 3, sampler 0, bias at FS slot 2.
    // Transparent black on the second draw's left preserves the first draw there.
    for id in [3, 4] {
        cmd(C_RE_TEXTURE, Wr::default().u64(id).u32(1).u32(3));
        cmd(
            C_RE_DRAW_INDEXED,
            Wr::default()
                .u32(3)
                .u32(6)
                .u32(0)
                .u32(1)
                .u64(1)
                .u64(1792)
                .u32(0)
                .u32(0),
        );
    }
    cmd(C_RE_END, &Wr::default());
    let mut commit = Wr::default();
    commit.u64(6).u64(7).u32(count).u32(0).bytes(&stream.0);
    s.handle(CB_COMMIT, &commit.0, None);
    let result = rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .map_err(err("QuartzCore image completion"))?;
    let mut r = Rd::new(&result);
    let (id, status, error) = (r.u64(), r.u32(), r.u32());
    if r.short || (id, status, error) != (7, 4, 0) || s.skip_draws.get() {
        return Err(format!(
            "QuartzCore image: completion {id}, status {status}, error {error}"
        ));
    }
    let m = device.counters().metrics();
    if m.translations != 0 || m.translations_loaded != 0 || m.render_records_read != 0 {
        return Err("QuartzCore image used translated shaders".into());
    }
    for (i, pixel) in read(&mut s, 2)?.chunks_exact(4).enumerate() {
        let (x, y) = ((i % 64) as u8, (i / 64) as u8);
        let expected = if (8..56).contains(&x) && (8..56).contains(&y) {
            let [r, g, b, a] = texel(x >= 32, x, y);
            [b, g, r, a]
        } else {
            [255, 0, 255, 255]
        };
        if pixel != expected {
            return Err(format!(
                "QuartzCore image ({x},{y}) got {pixel:?}, expected BGRA {expected:?}"
            ));
        }
    }
    println!("QuartzCore image: 4096/4096 BGRA pixels correct including texture rebind and scissor border");
    Ok(())
}

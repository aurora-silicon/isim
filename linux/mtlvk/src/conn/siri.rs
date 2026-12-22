//! Exercise the captured SiriBlur kernel through metalhostd's wire protocol.
use super::*;

const WIDTH: usize = 64;
const BYTES: usize = WIDTH * WIDTH * 4;
const POISON: [u8; 4] = [9, 23, 47, 83];

fn request(s: &mut State, op: u32, body: &Wr) -> Res<Vec<u8>> {
    let reply = s
        .handle(op, &body.0, None)
        .ok_or_else(|| format!("SiriBlur: missing reply for {op}"))?;
    if !reply.starts_with(&[0; 4]) {
        return Err(format!("SiriBlur: request {op} failed"));
    }
    Ok(reply)
}

fn region(id: u64) -> Wr {
    let mut w = Wr::default();
    w.u64(id)
        .u64(0)
        .u64(0)
        .u64(0)
        .u64(WIDTH as u64)
        .u64(WIDTH as u64)
        .u64(1)
        .u32(0)
        .u32(0)
        .u64((WIDTH * 4) as u64)
        .u64(BYTES as u64)
        .u64(BYTES as u64);
    w
}

fn read(s: &mut State, id: u64) -> Res<Vec<u8>> {
    let data = request(s, TEX_GETBYTES, &region(id))?;
    if data.len() != 16 + BYTES || data[8..16] != (BYTES as u64).to_le_bytes() {
        return Err(format!("SiriBlur: invalid texture {id} readback"));
    }
    Ok(data[16..].to_vec())
}

// Five linear samples give nine taps. For an impulse of 114 UNORM8
// units, weights .227027, .316216, .070270 at offsets 0, ±1.384615,
// ±3.230769 round to the following exact bytes, away from tie points.
fn line(distance: usize, blurred: bool) -> u8 {
    if blurred {
        [26, 22, 14, 6, 2].get(distance).copied().unwrap_or(0)
    } else if distance == 0 {
        114
    } else {
        0
    }
}

fn pixel(x: usize, y: usize, horizontal: Option<bool>) -> [u8; 4] {
    let h = horizontal == Some(true);
    let v = horizontal == Some(false);
    let dot = match horizontal {
        Some(true) if y == 19 => line(x.abs_diff(47), true),
        Some(false) if x == 47 => line(y.abs_diff(19), true),
        None if x == 47 && y == 19 => 114,
        _ => 0,
    };
    [line(x.abs_diff(17), h), line(y.abs_diff(41), v), dot, 255]
}

pub(super) fn run(device: &Device, path: &std::path::Path) -> Res<()> {
    if !cfg!(feature = "native-agx") {
        return Err("SiriBlur selftest requires native-agx".into());
    }
    let lib = std::fs::read(path).map_err(err("SiriBlur library"))?;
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
    request(
        &mut s,
        LIB_NEW,
        Wr::default().u64(100).u64(lib.len() as u64).bytes(&lib),
    )?;
    request(
        &mut s,
        FUNC_NEW,
        Wr::default()
            .u64(101)
            .u64(100)
            .u32(8)
            .u32(0)
            .bytes(b"SiriBlur"),
    )?;
    request(
        &mut s,
        CPS_NEW,
        Wr::default().u64(102).u64(101).u32(0).u32(0),
    )?;
    let input: Vec<u8> = (0..WIDTH * WIDTH)
        .flat_map(|i| pixel(i % WIDTH, i / WIDTH, None))
        .collect();
    let initial = POISON.repeat(WIDTH * WIDTH);
    for (id, usage) in [(200, 1), (201, 2), (202, 2)] {
        // Private RGBA8Unorm textures, one level, one layer, identity swizzle.
        let mut w = Wr::default();
        w.u64(id)
            .u32(2)
            .u32(70)
            .u64(WIDTH as u64)
            .u64(WIDTH as u64)
            .u64(1)
            .u32(1)
            .u32(1)
            .u64(1)
            .u64(0x20)
            .u64(usage)
            .u32(0x05040302)
            .u32(1);
        request(&mut s, TEX_NEW, &w)?;
        let bytes = if id == 200 { &input } else { &initial };
        s.handle(TEX_REPLACE, &region(id).bytes(bytes).0, None);
        if &read(&mut s, id)? != bytes {
            return Err(format!("SiriBlur: initialization of texture {id} failed"));
        }
    }
    s.handle(QUEUE_NEW, &Wr::default().u64(300).0, None);
    let mut stream = Wr::default();
    let mut count = 0;
    let mut cmd = |op, body: &Wr| {
        stream.u32(op).u32(body.0.len() as u32).bytes(&body.0);
        count += 1;
    };
    cmd(C_CS_BEGIN, Wr::default().u32(0).u32(0));
    cmd(C_CS_PIPELINE, Wr::default().u64(102));
    cmd(C_CS_TEXTURE, Wr::default().u64(200).u32(0).u32(0));
    cmd(
        C_CS_BYTES,
        Wr::default().u32(0).u32(4).bytes(&0f32.to_le_bytes()),
    );
    // Rebind both the direction constant and the output image on the same
    // encoder. Use dispatchThreadgroups, then a ragged dispatchThreads grid.
    for (id, horizontal, grid) in [(201, 1, 4), (202, 0, 63)] {
        cmd(C_CS_TEXTURE, Wr::default().u64(id).u32(1).u32(0));
        cmd(C_CS_BYTES, Wr::default().u32(1).u32(1).bytes(&[horizontal]));
        cmd(
            C_CS_DISPATCH,
            Wr::default()
                .u32(horizontal as u32)
                .u32(0)
                .u64(grid)
                .u64(grid)
                .u64(1)
                .u64(16)
                .u64(16)
                .u64(1),
        );
    }
    cmd(C_CS_END, &Wr::default());
    let mut commit = Wr::default();
    commit.u64(300).u64(301).u32(count).u32(0).bytes(&stream.0);
    s.handle(CB_COMMIT, &commit.0, None);
    let result = rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .map_err(err("SiriBlur completion"))?;
    let mut r = Rd::new(&result);
    let (id, status, error) = (r.u64(), r.u32(), r.u32());
    if r.short || (id, status, error) != (301, 4, 0) || s.skip_draws.get() {
        return Err(format!(
            "SiriBlur: completion {id}, status {status}, error {error}"
        ));
    }
    let metrics = device.counters().metrics();
    if metrics.translations != 0
        || metrics.translations_loaded != 0
        || metrics.render_records_read != 0
    {
        return Err("SiriBlur used a translated shader".into());
    }
    if read(&mut s, 200)? != input {
        return Err("SiriBlur modified the input texture".into());
    }
    for (id, axis, horizontal, extent) in
        [(201, "horizontal", true, 64), (202, "vertical", false, 63)]
    {
        let bytes = read(&mut s, id)?;
        for (i, actual) in bytes.chunks_exact(4).enumerate() {
            let (x, y) = (i % WIDTH, i / WIDTH);
            let expected = if x < extent && y < extent {
                pixel(x, y, Some(horizontal))
            } else {
                POISON
            };
            if actual != expected {
                return Err(format!(
                    "SiriBlur {axis} ({x},{y}) got {actual:?}, expected {expected:?}"
                ));
            }
        }
        println!("SiriBlur {axis}: 4096/4096 RGBA pixels correct ({extent}x{extent} grid)");
    }
    Ok(())
}

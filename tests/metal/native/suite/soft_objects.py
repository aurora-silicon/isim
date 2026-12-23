"""soft_objects.py OUT REGEX MODULE[:function,...]...: cases with an object function as the gen1 driver runs them, for a renderer
that knows nothing of it, such as lavapipe behind the plain mtlvk: the two functions that the worker rewrites (meshobject.py), a kernel
ahead of the pass and mesh draws of the driver's launches, whose shape a kernel written here works out from its description
(mesh_tess.md). The pictures are the cases' own, so a mismatch is the rewrite's. Writes OUT/cases/NAME.s3d.

One thing differs from the driver: the mesh function takes the record's address and the launch from a buffer, not from
[[threadgroups_per_grid]], which such a renderer fills in itself."""
import importlib
from pathlib import Path
import re
import struct
import sys
import tempfile

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import batch
import mesh
import meshcull
import meshobject
import wire
from wire import u32, u64

WORDS = 28      # the mesh function's buffer with (record lo, hi, launch)
LAUNCHES = 10
UNKNOWN = 64    # entries of a draw whose grid only the GPU knows
# Its grids need far more entries, and nothing here leaves such a draw out: the kernel would write past the buffer.
DRIVER_ONLY = {"mesh_object_no_room"}
# What the driver does on the GPU: takes over an indirect grid, and launches the mesh threadgroups of a record.
HELP = """
kernel void @FN@(device uint *rec [[buffer(0)]], constant uint *grid [[buffer(1)]]) {
    uint n = grid[0] * grid[1] * grid[2];
    rec[1] = n;
    for (int i = 0; i < 3; i++) rec[6 + i] = n ? grid[i] : 0;
}""", """
kernel void @FN@(device uint *rec [[buffer(0)]], device uint4 *out [[buffer(1)]]) {
    uint most = rec[0], tasks = rec[1], most_launch = 524287, most_rows = 65535, row = 32768;
    bool one = ulong(most) * tasks <= most_launch && most <= row && tasks <= most_rows;
    uint width = min(most, row), each = (most + row - 1) / row, lines = each * tasks;
    uint per = most_launch / max(width, 1u), slices = (per + most_rows - 1) / most_rows, high = per / slices;
    for (uint k = 0; k < %d; k++) {
        if (one) { out[k] = k || most * tasks == 0 ? uint4(0) : uint4(most, tasks, 1, 0); continue; }
        uint begin = k * high * slices, left = begin < lines ? min(lines - begin, high * slices) : 0;
        uint y = min(left, high);
        out[k] = left ? uint4(width, y, (left + y - 1) / y, 0) : uint4(0);
    }
}""" % LAUNCHES


def vector(self, what, old=meshobject.Wrapper.vector):
    if what != meshobject.GRID or self.f.kind != "air.mesh" or what in self.vectors:
        return old(self, what)
    p = self.add("<4 x i32> addrspace(2)* noundef", "<4 x i32> addrspace(2)*", f'!"air.buffer", !"air.location_index", i32 {WORDS}, i32 1, '
                 '!"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, '
                 '!"air.arg_type_name", !"uint4", !"air.arg_name", !"words"')
    self.code += [f"  {p}.4 = load <4 x i32>, <4 x i32> addrspace(2)* {p}, align 16",
                  f"  {p}.3 = shufflevector <4 x i32> {p}.4, <4 x i32> undef, <3 x i32> <i32 0, i32 1, i32 2>"]
    self.vectors[what] = f"{p}.3"
    return self.vectors[what]


meshobject.Wrapper.vector = vector


def library(c, air, name, where):
    """The function of AIR module `air`, made in directory `where`."""
    (where / "x.air").write_bytes(air)
    batch.tool(where, "metallib", "x.air", "-o", "x.metallib")
    data, lib, fn = (where / "x.metallib").read_bytes(), c.new_id(), c.new_id()
    c.records += [(wire.LIB_NEW, u64(lib, len(data)) + data), (wire.FUNC_NEW, u64(fn, lib) + u32(len(name), 0) + name.encode())]
    c.functions[fn] = (name, "library", "", ())
    return fn


def convert(c):
    """Rewrites case `c`; the number of its draws with an object function."""
    old, c.records = c.records, []
    libs, functions, pipes, draws = {}, {}, {}, 0
    help_ = None
    for kind, body in old:
        if kind == wire.LIB_NEW:
            libs[struct.unpack_from("<Q", body)[0]] = body[16:]
        elif kind == wire.FUNC_NEW:
            fn, lib, n, constants = struct.unpack_from("<QQII", body)
            functions[fn] = lib, body[24:24 + n].decode()
            if constants:
                raise ValueError("function constants are not carried over")
        elif kind == wire.MESH_RPS_NEW and struct.unpack_from("<Q", body, 8)[0]:
            pid, os_, ms = struct.unpack_from("<3Q", body)
            tail = 32 + 320
            words = list(struct.unpack_from("<10I", body, tail))
            help_ = help_ or [c.compute_pipeline(c.function(h, "kernel")) for h in HELP]
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                airs = [mesh.function_air(libs[functions[f][0]], t, functions[f][1]) for f, t in ((os_, mesh.OBJECT_TYPE), (ms, mesh.MESH_TYPE))]
                if meshcull.culls(airs[1]):  # as the worker does first
                    airs[1] = meshcull.degenerate(d / "c", airs[1], functions[ms][1], batch.tool)
                kernel, rewritten, slot, payload = meshobject.pair(d / "o", airs[0], functions[os_][1], airs[1], functions[ms][1], words[9] or None, batch.tool)
                fk, fm = library(c, kernel, functions[os_][1], d), library(c, rewritten, functions[ms][1], d)
            pipes[pid] = c.compute_pipeline(fk, words[6]), slot, meshobject.stride(payload)
            words[6] = words[9] = 0
            body = u64(pid, 0, fm) + body[24:tail] + u32(*words) + body[tail + 40:]
        elif kind == wire.CB_COMMIT:
            head, count, rest = body[:16], struct.unpack_from("<I", body, 16)[0], body[24:]
            out, ahead, begin, state, cur = [], [], None, {}, None
            tg, touched = {}, []
            for _ in range(count):
                k, n = struct.unpack_from("<2I", rest)
                raw, b, rest = rest[:8 + n], rest[8:8 + n], rest[8 + n:]
                if k in (wire.C_RENDER_PASS, wire.C_RENDER_PASS_TILE):
                    begin, state, tg, cur = len(out), {}, {}, None
                elif k == wire.C_RE_PIPELINE:
                    cur = pipes.get(struct.unpack("<Q", b)[0])
                elif k == wire.C_RE_MESH_BUFFER and struct.unpack_from("<I", b, 16)[0] == wire.OBJECT_STAGE:
                    buf, off, _, i = struct.unpack("<QQII", b)
                    state[i] = [buf, off]
                    continue
                elif k == wire.C_RE_MESH_BUFFER_OFFSET and struct.unpack_from("<I", b, 8)[0] == wire.OBJECT_STAGE:
                    off, _, i = struct.unpack("<QII", b)
                    state[i] = [state[i][0], off]
                    continue
                elif k == wire.C_RE_MESH_BYTES and struct.unpack_from("<I", b)[0] == wire.OBJECT_STAGE:
                    state[struct.unpack_from("<I", b, 4)[0]] = b[16:]
                    continue
                elif k == wire.C_RE_TGMEM and struct.unpack_from("<I", b)[0] == wire.OBJECT_STAGE:
                    _, i, length, _ = struct.unpack("<4I", b)
                    tg[i] = length
                    continue
                elif cur and k in (wire.C_RE_DRAW_MESH_THREADGROUPS, wire.C_RE_DRAW_MESH_INDIRECT, wire.C_RE_DRAW_MESH_THREADS):
                    draws += 1
                    pipe, slot, stride = cur
                    indirect = k == wire.C_RE_DRAW_MESH_INDIRECT
                    if indirect:
                        buf, off, *sizes = struct.unpack("<QQ6I", b)
                        grid, tasks = (0, 0, 0), UNKNOWN
                    else:
                        counts = struct.unpack("<9I", b)
                        grid, sizes = counts[:3], counts[3:]
                        if k == wire.C_RE_DRAW_MESH_THREADS:
                            if any(g % s for g, s in zip(grid, sizes)):
                                raise ValueError("a grid that is not whole object threadgroups")
                            grid = [g // s for g, s in zip(grid, sizes)]
                        tasks = grid[0] * grid[1] * grid[2]
                    entries = c.buffer(b"\xa5" * (stride * tasks))
                    record = c.buffer(u32(0, 0 if indirect else tasks, stride, 0, 0, 0, *grid, 0))
                    c.patch(record, 16, entries)
                    args, where = c.buffer(b"\xff" * (16 * LAUNCHES)), c.buffer(b"".join(u32(0, 0, i, 0) for i in range(LAUNCHES)))
                    for i in range(LAUNCHES):
                        c.patch(where, 16 * i, record)
                    touched += [entries, record]
                    if indirect:
                        ahead += [wire.cs_pipeline(help_[0]), wire.cs_buffer(0, record), wire.cs_buffer(1, buf, off), wire.dispatch_threadgroups((1, 1, 1), (1, 1, 1))]
                    ahead.append(wire.cs_pipeline(pipe))
                    for i, held in state.items():
                        ahead.append(wire.cs_buffer(i, *held) if isinstance(held, list) else wire.cs_bytes(i, held))
                    ahead += [wire.cs_tgmem(i, length) for i, length in tg.items()]
                    ahead += [wire.cs_buffer(slot, record), wire.dispatch_indirect(record, 24, sizes[:3]) if indirect else wire.dispatch_threadgroups(grid, sizes[:3]),
                              wire.cs_pipeline(help_[1]), wire.cs_buffer(0, record), wire.cs_buffer(1, args), wire.dispatch_threadgroups((1, 1, 1), (1, 1, 1))]
                    for i in range(LAUNCHES):
                        out += [wire.mesh_buffer(wire.MESH_STAGE, WORDS, where, 16 * i), wire.draw_mesh_indirect(args, 16 * i, (1, 1, 1), sizes[3:])]
                    continue
                out.append(raw)
                if k == wire.C_RE_END and ahead:
                    out[begin:begin] = [wire.touch(*touched), wire.cs_begin(), *ahead, wire.cs_end()]
                    ahead = []
            body = head + u32(len(out), 0) + b"".join(out)
        c.records.append((kind, body))
    return draws


def main(out, only, *modules):
    out = Path(out)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    for m in modules:
        module, _, names = m.partition(":")
        module = importlib.import_module(f"cases.{module}")
        for make in [getattr(module, n) for n in names.split(",")] if names else module.CASES:
            c = make()
            if c.name in DRIVER_ONLY:
                print(c.name, "left out: it fills the driver's geometry heap, which this renderer does not have")
            elif re.search(only, c.name):
                n = convert(c)
                (out / "cases" / f"{c.name}.s3d").write_bytes(c.encode())
                print(c.name, n, "object draws")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])

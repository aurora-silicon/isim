"""Stencil: every stencil op on stored 0x00/0x80/0xFF (pass, stencil-fail and depth-fail paths), every compare
function with read masks, write masks, separate front/back state and reference values, the clear value, load and
store across passes, overlap counting and a disabled stencil test, on Stencil8 and Depth32Float_Stencil8.

Every case keeps a per-pixel host model of colour, depth and stencil (`Scene`) and derives its expectations from
the draws it records. Stored stencil values are checked by follow-up draws with compare Equal: green with the
expected reference, then red with a reference one bit off, so a stencil test that passes everything shows red.
Stencil8 cases also read the stencil texture back with getBytes as their last check.
"""
from cases.common import *  # noqa: F401,F403
from formats import DEPTH

FMT = "BGRA8Unorm"
GRAY = (0.2, 0.2, 0.2, 1.0)
RED, GREEN, BLUE = PALETTE[0], PALETTE[1], PALETTE[2]
OPS = ["Keep", "Zero", "Replace", "IncrementClamp", "DecrementClamp", "Invert", "IncrementWrap", "DecrementWrap"]
COMPARES = ["Never", "Less", "Equal", "LessEqual", "Greater", "NotEqual", "GreaterEqual", "Always"]
KINDS = {"s8": "Stencil8", "d32fs8": "Depth32Float_Stencil8"}


def _skey(s):
    return None if s is None else (s.compare, s.fail, s.depth_fail, s.passed, s.read, s.write)


class State:
    """A depth-stencil state and the values the host model applies."""

    def __init__(self, sid, compare, write, front, back):
        self.id, self.compare, self.write, self.front, self.back = sid, compare, write, front, back


class Scene:
    """One BGRA8Unorm target and a Stencil8 or Depth32Float_Stencil8 target, with a host model of both.

    Draws are axis-aligned rectangles with integer corners (front-facing = clockwise, or reversed for a
    back-facing one); geometry is recorded first and the command buffer is assembled by commit()."""

    def __init__(self, c, kind):
        self.c, self.kind = c, kind
        self.fmt = KINDS[kind]
        raw = DEPTH[self.fmt]
        self.depth = kind == "d32fs8"
        self.t = c.texture(FMT)
        self.ds = c.texture(self.fmt)
        self.q = Quads(c, [FMT], depth=raw if self.depth else 0, stencil=raw)
        n = c.w * c.h
        self.img = Image(c.w, c.h, CLEAR)
        self.sten = [0] * n
        self.z = [1.0] * n
        self.ops = []
        self.cache = {}

    def state(self, compare="Always", write=False, front=None, back=None):
        """front/back: case.Stencil or None (stencil test disabled); back defaults to front."""
        if not self.depth and (compare != "Always" or write):
            raise ValueError(f"{self.c.name}: a depth test needs Depth32Float_Stencil8")
        back = front if back is None else back
        key = (compare, write, _skey(front), _skey(back))
        if key not in self.cache:
            sid = self.c.depth_stencil(compare, write, front, back)
            self.cache[key] = State(sid, compare, write, front, back)
        return self.cache[key]

    def begin(self, stencil_load=wire.CLEAR, stencil_clear=0, depth_load=wire.CLEAR, depth_clear=1.0):
        """A render pass; the colour attachment is cleared by the first pass and loaded by later ones."""
        first = not any(op[0] == "pass" for op in self.ops)
        n = self.c.w * self.c.h
        if stencil_load == wire.CLEAR:
            self.sten = [stencil_clear & 0xff] * n
        if self.depth and depth_load == wire.CLEAR:
            self.z = [depth_clear] * n
        sa = Attachment(self.ds, load=stencil_load, store=wire.STORE, clear=(0, stencil_clear, 0, 0))
        da = Attachment(self.ds, load=depth_load, store=wire.STORE, clear=(depth_clear, 0, 0, 0)) if self.depth else None
        color = Attachment(self.t, load=wire.CLEAR if first else wire.LOAD, clear=CLEAR)
        self.ops.append(("pass", wire.render_pass([color], self.c.w, self.c.h, depth=da, stencil=sa)))

    def draw(self, rect, color, state, refs=0, back=False, z=0.5):
        """Draw and apply it to the model. refs: one reference for both faces or (front, back)."""
        if not self.ops:
            raise ValueError("draw outside a pass")
        x0, y0, x1, y1 = rect
        pts = ref.rect_tris(x0, y0, x1, y1)
        if back:
            pts = [p for i in (0, 3) for p in reversed(pts[i:i + 3])]
        if ref.front_facing(pts[:3]) == back or ref.front_facing(pts[3:]) == back:
            raise ValueError("facing")
        h = self.q.tris(pts, color, z if self.depth else 0.0)
        refs = refs if isinstance(refs, tuple) else (refs, refs)
        self.ops.append(("draw", h, state, refs))
        st = state.back if back else state.front
        r = refs[1] if back else refs[0]
        w = self.c.w
        for y in range(y0, y1):
            for x in range(x0, x1):
                i = y * w + x
                s = self.sten[i]
                if st is not None and not ref.compare(st.compare, r & st.read, s & st.read):
                    op = st.fail
                elif self.depth and not ref.compare(state.compare, z, self.z[i]):
                    op = st.depth_fail if st is not None else None
                else:
                    op = st.passed if st is not None else None
                    self.img[x, y] = color
                    if state.write:
                        self.z[i] = z
                if op is not None:
                    self.sten[i] = ref.stencil_op(op, s, r, st.write)
        return h

    def value(self, rect):
        x0, y0, x1, y1 = rect
        vals = {self.sten[y * self.c.w + x] for y in range(y0, y1) for x in range(x0, x1)}
        if len(vals) != 1:
            raise ValueError(f"{self.c.name}: rectangle {rect} holds several stencil values {vals}")
        return vals.pop()

    def verify(self, rect, expected):
        """Green where the stencil value equals `expected` (also checked against the model), red where it equals
        expected ^ 1; neither changes the stencil."""
        if self.value(rect) != expected:
            raise ValueError(f"{self.c.name}: model holds {self.value(rect):#x} at {rect}, case expects {expected:#x}")
        eq = self.state(front=Stencil("Equal"))
        self.draw(rect, GREEN, eq, expected)
        self.draw(rect, RED, eq, expected ^ 1)

    def commit(self):
        cmds = []
        cur_state = cur_refs = None
        for op in self.ops:
            if op[0] == "pass":
                if cmds:
                    cmds.append(wire.end())
                cmds += [op[1], self.q.bind()]
                cur_state = cur_refs = None
                continue
            _, h, state, refs = op
            if state is not cur_state:
                cmds.append(wire.dss(state.id))
                cur_state = state
            if refs != cur_refs:
                cmds.append(wire.stencil_ref(*refs))
                cur_refs = refs
            cmds += self.q.draw(h)
        cmds.append(wire.end())
        self.c.commit(cmds)

    def check(self):
        """Colour first; the Stencil8 readback is the last check of the case."""
        self.c.check("color", self.t, FMT, self.img)
        if not self.depth:
            w, h = self.c.w, self.c.h
            self.c.check_raw("stencil", self.ds, 1, wire.spec(wire.UNSIGNED, 1, 1, w), bytes(self.sten),
                             [True] * (w * h), w, h)


def _cell(i, j, size=8):
    return (size * i + 1, size * j + 1, size * i + size - 1, size * j + size - 1)


def ops_case(kind):
    """8 ops x stored {0x00, 0x80, 0xFF} with reference 0x42, on the pass path (compare Always), the stencil-fail
    path (compare Never) and, with a depth format, the depth-fail path (depth compare Never)."""
    paths = ["pass", "fail"] + (["depth_fail"] if kind == "d32fs8" else [])
    stored = [0x00, 0x80, 0xFF]
    REF = 0x42
    c = Case(f"stencil_ops_{kind}", "stencil", f"{KINDS[kind]}: every stencil op on stored 0x00/0x80/0xFF with "
             f"reference 0x42 via the {'/'.join(paths)} paths; verified with Equal draws"
             + ("" if kind == "d32fs8" else " and a stencil readback"), w=64, h=8 * 3 * len(paths))
    s = Scene(c, kind)
    cells = [(_cell(oi, 3 * pi + si), path, v, op) for pi, path in enumerate(paths) for si, v in enumerate(stored)
             for oi, op in enumerate(OPS)]
    s.begin(stencil_clear=0)
    setup = s.state(front=Stencil("Always", passed="Replace"))
    for rect, _, v, _ in cells:
        s.draw(rect, GRAY, setup, v)
    for k, (rect, path, v, op) in enumerate(cells):
        st = {"pass": Stencil("Always", passed=op), "fail": Stencil("Never", fail=op),
              "depth_fail": Stencil("Always", depth_fail=op)}[path]
        s.draw(rect, PALETTE[2 + k % 4], s.state("Never" if path == "depth_fail" else "Always", False, st), REF)
    s.begin(stencil_load=wire.LOAD, depth_load=wire.LOAD)
    for rect, _, v, op in cells:
        s.verify(rect, ref.stencil_op(op, v, REF))
    s.commit()
    s.check()
    return c


def compare_case(kind):
    """8 compare functions x references around a stored 0x5A x read masks 0xFF and 0xF0 (the mask applies to the
    reference and the stored value: 0x57 and 0x5F equal 0x5A under 0xF0)."""
    S = 0x5A
    refs = [0x3C, 0x5A, 0x57, 0x5F, 0x7C]
    rows = [(m, r) for m in (0xFF, 0xF0) for r in refs]
    c = Case(f"stencil_compare_{kind}", "stencil", f"{KINDS[kind]}: the 8 stencil compare functions, reference "
             "(masked) func stored (masked), references below/at/above a cleared 0x5A, read masks 0xFF and 0xF0",
             w=64, h=8 * len(rows))
    s = Scene(c, kind)
    s.begin(stencil_clear=S)
    for i, f in enumerate(COMPARES):
        for j, (mask, r) in enumerate(rows):
            s.draw(_cell(i, j), PALETTE[2 + j], s.state(front=Stencil(f, read=mask)), r)
    passed = sum(1 for p in s.img.px if p != CLEAR)
    if not 0 < passed < 8 * len(rows) * 36:
        raise ValueError("compare case not discriminating")
    s.commit()
    s.check()
    return c


def write_mask_case():
    """Ops through write masks: only the masked bits change."""
    cases = [("Replace", 0x0C), ("Invert", 0x81), ("IncrementWrap", 0x0F), ("DecrementWrap", 0xF0),
             ("Zero", 0x3C), ("IncrementClamp", 0x01), ("Replace", 0x00), ("Invert", 0xFF)]
    stored = [0x00, 0xA5, 0xFF]
    REF = 0x6E
    c = Case("stencil_write_mask_s8", "stencil", "Stencil8: write masks (Replace 0x0C, Invert 0x81, IncrementWrap "
             "0x0F, DecrementWrap 0xF0, Zero 0x3C, IncrementClamp 0x01, Replace 0x00, Invert 0xFF) on stored "
             "0x00/0xA5/0xFF, reference 0x6E; also on the stencil-fail path (bottom rows)", w=64, h=48)
    s = Scene(c, "s8")
    cells = [(_cell(i, 3 * p + j), op, m, v, p) for p in (0, 1) for j, v in enumerate(stored)
             for i, (op, m) in enumerate(cases)]
    s.begin()
    setup = s.state(front=Stencil("Always", passed="Replace"))
    for rect, _, _, v, _ in cells:
        s.draw(rect, GRAY, setup, v)
    for rect, op, m, v, p in cells:
        st = Stencil("Always", passed=op, write=m) if p == 0 else Stencil("Never", fail=op, write=m)
        s.draw(rect, BLUE, s.state(front=st), REF)
    s.begin(stencil_load=wire.LOAD)
    for rect, op, m, v, _ in cells:
        s.verify(rect, ref.stencil_op(op, v, REF, m))
    s.commit()
    s.check()
    return c


def front_back_case(kind):
    """Separate front/back stencil descriptors and separate front/back reference values: writes with different
    ops and references per face, then compares with different functions and read masks per face."""
    c = Case(f"stencil_front_back_{kind}", "stencil", f"{KINDS[kind]}: separate front/back stencil state (op, "
             "compare, read mask) and front/back reference values; front = clockwise, back = counter-clockwise")
    s = Scene(c, kind)
    s.begin(stencil_clear=0x0F)
    rep_inv = s.state(front=Stencil("Always", passed="Replace"), back=Stencil("Always", passed="Invert"))
    inv_rep = s.state(front=Stencil("Always", passed="Invert"), back=Stencil("Always", passed="Replace"))
    rep_rep = s.state(front=Stencil("Always", passed="Replace"), back=Stencil("Always", passed="Replace"))
    regions = [((0, 0, 16, 32), rep_inv, (0x33, 0xCC), False), ((16, 0, 32, 32), rep_inv, (0x33, 0xCC), True),
               ((32, 0, 48, 32), inv_rep, (0x33, 0xCC), True), ((48, 0, 64, 32), inv_rep, (0x33, 0xCC), False),
               ((0, 32, 16, 64), rep_rep, (0x11, 0x22), False), ((16, 32, 32, 64), rep_rep, (0x11, 0x22), True)]
    for rect, st, refs, back in regions:
        s.draw(rect, GRAY, st, refs, back)
    expect = [0x33, 0xF0, 0xCC, 0xF0, 0x11, 0x22, 0x0F, 0x0F]
    rects = [r for r, _, _, _ in regions] + [(32, 32, 48, 64), (48, 32, 64, 64)]
    for r, v in zip(rects, expect):
        if s.value(r) != v:
            raise ValueError(f"front/back model {s.value(r):#x} != {v:#x}")
    s.begin(stencil_load=wire.LOAD, depth_load=wire.LOAD)
    test = s.state(front=Stencil("Equal", read=0xF0), back=Stencil("NotEqual", read=0x0F))
    for x0, y0, x1, y1 in rects:
        mid = (y0 + y1) // 2
        s.draw((x0, y0, x1, mid), GREEN, test, (0x3F, 0x0C), False)
        s.draw((x0, mid, x1, y1), BLUE, test, (0x3F, 0x0C), True)
    s.commit()
    s.check()
    return c


def depth_fail_case():
    """Depth32Float_Stencil8: stencil fail beats depth fail, depth fail picks depthFailureOperation, both passing
    picks depthStencilPassOperation; a fragment that fails the stencil test writes no depth."""
    c = Case("stencil_depth_fail_d32fs8", "stencil", "Depth32Float_Stencil8: stencil-fail / depth-fail / pass op "
             "selection against a stored depth of 0.5, and no depth write when the stencil test fails")
    s = Scene(c, "d32fs8")
    s.begin(stencil_clear=0, depth_clear=1.0)
    s.draw((0, 0, 64, 64), GRAY, s.state("Always", True, Stencil("Always", passed="Replace")), 0x10, z=0.5)
    ops = dict(fail="Zero", depth_fail="Invert", passed="IncrementClamp")
    # (stencil compare, depth compare, z): cells in columns of 16 px
    cells = [("Equal", "Less", 0.25), ("Equal", "Less", 0.75), ("NotEqual", "Less", 0.25),
             ("NotEqual", "Less", 0.75), ("Equal", "Always", 0.75), ("NotEqual", "Always", 0.25),
             ("Equal", "LessEqual", 0.5), ("Equal", "Greater", 0.5)]
    rects = [(16 * (i % 4) + 1, 32 * (i // 4) + 1, 16 * (i % 4) + 15, 32 * (i // 4) + 31) for i in range(8)]
    for (scmp, dcmp, z), rect in zip(cells, rects):
        s.draw(rect, BLUE, s.state(dcmp, True, Stencil(scmp, **ops)), 0x10, z=z)
    s.begin(stencil_load=wire.LOAD, depth_load=wire.LOAD)
    # stencil: top half of each cell; depth: bottom half, a draw at 0.375 with Less passes where 0.5 or 0.75 stayed
    expect = []
    for (scmp, dcmp, z) in cells:
        if not ref.compare(scmp, 0x10, 0x10):
            expect.append(0x00)
        elif not ref.compare(dcmp, z, 0.5):
            expect.append(0xEF)
        else:
            expect.append(0x11)
    probe = s.state("Less", False, None)
    for (x0, y0, x1, y1), v in zip(rects, expect):
        s.verify((x0, y0, x1, y0 + 14), v)
        s.draw((x0, y0 + 16, x1, y1), PALETTE[5], probe, z=0.375)
    s.commit()
    s.check()
    return c


def clear_case(kind):
    c = Case(f"stencil_clear_{kind}", "stencil", f"{KINDS[kind]}: stencil clear value (clearStencil 0x5C, then "
             "0xA3 in a second pass); depth clear 1.0 alongside")
    s = Scene(c, kind)
    s.begin(stencil_clear=0x5C, depth_clear=1.0)
    s.verify((0, 0, 32, 64), 0x5C)
    s.begin(stencil_clear=0xA3, depth_load=wire.LOAD)
    s.verify((32, 0, 64, 64), 0xA3)
    s.commit()
    s.check()
    return c


def load_store_case(kind):
    c = Case(f"stencil_load_store_{kind}", "stencil", f"{KINDS[kind]}: stencil stored by one pass and loaded by the "
             "next two" + (" (depth loaded and stored alongside)" if kind == "d32fs8" else ""))
    s = Scene(c, kind)
    d = kind == "d32fs8"
    s.begin(stencil_clear=0x10)
    s.draw((0, 0, 32, 64), GRAY, s.state("Always", d, Stencil("Always", passed="Replace")), 0x20, z=0.25)
    s.begin(stencil_load=wire.LOAD, depth_load=wire.LOAD)
    s.draw((0, 0, 64, 32), GRAY, s.state(front=Stencil("Always", passed="IncrementClamp")))
    s.begin(stencil_load=wire.LOAD, depth_load=wire.LOAD)
    for rect, v in [((0, 0, 32, 32), 0x21), ((32, 0, 64, 32), 0x11), ((0, 32, 32, 48), 0x20), ((32, 32, 64, 48), 0x10)]:
        s.verify(rect, v)
    if d:
        s.draw((0, 48, 64, 64), BLUE, s.state("Less", False, None), z=0.5)
    else:
        s.verify((0, 48, 32, 64), 0x20)
        s.verify((32, 48, 64, 64), 0x10)
    s.commit()
    s.check()
    return c


def count_case():
    """Overlap counting with IncrementClamp, DecrementClamp at 0, DecrementWrap 0 -> 0xFF, then IncrementClamp at
    0xFF and IncrementWrap 0xFF -> 0; every resulting value painted with its own colour by Equal draws."""
    c = Case("stencil_count_s8", "stencil", "Stencil8: overlap counting and clamp/wrap at 0 and 0xFF, painted per "
             "value with Equal draws, plus readback")
    s = Scene(c, "s8")
    s.begin()
    inc = s.state(front=Stencil("Always", passed="IncrementClamp"))
    for r in [(4, 4, 40, 40), (12, 12, 48, 48), (20, 20, 56, 56), (8, 28, 60, 36), (28, 8, 36, 60)]:
        s.draw(r, GRAY, inc)
    s.draw((2, 50, 20, 62), GRAY, s.state(front=Stencil("Always", passed="DecrementClamp")))
    s.draw((44, 2, 62, 14), GRAY, s.state(front=Stencil("Always", passed="DecrementWrap")))
    s.draw((44, 2, 53, 8), GRAY, inc)
    s.draw((53, 2, 62, 8), GRAY, s.state(front=Stencil("Always", passed="IncrementWrap")))
    s.begin(stencil_load=wire.LOAD)
    values = sorted(set(s.sten))
    if not {0, 1, 2, 3, 4, 5, 0xFF} <= set(values):
        raise ValueError(f"count case values {values}")
    eq = s.state(front=Stencil("Equal"))
    for k, v in enumerate(values):
        s.draw((0, 0, 64, 64), PALETTE[k + 2], eq, v)
    s.commit()
    s.check()
    return c


def disabled_case():
    c = Case("stencil_disabled_s8", "stencil", "Stencil8: a depth-stencil state without stencil descriptors passes "
             "every fragment and leaves the stencil untouched")
    s = Scene(c, "s8")
    s.begin(stencil_clear=0x37)
    off = s.state()
    s.draw((0, 0, 64, 64), BLUE, off, 0x99)
    s.draw((8, 8, 56, 56), PALETTE[3], off, 0x37)
    s.verify((20, 20, 44, 44), 0x37)
    s.commit()
    s.check()
    return c


CASES = [lambda: ops_case("s8"), lambda: ops_case("d32fs8"), lambda: compare_case("s8"),
         lambda: compare_case("d32fs8"), write_mask_case, lambda: front_back_case("s8"),
         lambda: front_back_case("d32fs8"), depth_fail_case, lambda: clear_case("s8"), lambda: clear_case("d32fs8"),
         lambda: load_store_case("s8"), lambda: load_store_case("d32fs8"), count_case, disabled_case]

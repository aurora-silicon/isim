"""Passes that load what a copy or generateMipmaps has just written, in one command buffer.

metal2vulkan moves a texture from Vulkan's undefined layout when a copy from a buffer writes a whole level, and the levels that
generateMipmaps writes. A driver may skip the load of an attachment whose contents such a move has just given up. The copy after the
move writes them again, so the pass must load them: a driver that remembers the move and misses the copy loses them.

Each case therefore has the copy and the pass in one command buffer, the pass first after the copy. It draws, as a pass without a
draw may leave the memory as it was, and changes a part of the texture only (loads_copied_stencil: of its colour, by the stencil test).
The rest must still hold what was copied. A load that is lost gives 0 on an M5 (a depth of 1, a stencil of 0) and anything on the older
GPUs. That may be the right pixels, if the driver drew the copy: a pass on those GPUs alone does not show that the load was there.

Metal promises all of these contents but two: what nothing wrote (loads_first_use), and the filter of generateMipmaps, which its
documentation does not name. The halves of loads_mipmaps are exact for each filter that reads only the 2x2 texels above. A texture over
a buffer that a pass loads after its copy: over_buffer_target."""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases import textures_util as U
from formats import DEPTH, FORMATS

FMT = "BGRA8Unorm"
FAM = "loads"
SIDE = 64
# Drawn in a texture of 64x64, and at the same place in a smaller level: some tiles in part, others not at all.
PART, OTHER = (16, 16, 32, 48), (40, 8, 56, 24)
RED, GREEN = PALETTE[0], PALETTE[1]


def write(c, data, pixel, tex, side=SIDE, slice=0, level=0):
    """The copy of a buffer with DATA into all of a level of a slice."""
    row = side * pixel
    return wire.copy_buffer_to_texture(c.buffer(data), 0, row, row * side, (side, side, 1), tex, slice, level, (0, 0, 0))


def write_color(c, fmt, f, tex, side=SIDE, **place):
    return write(c, U.image_bytes(side, side, f, fmt), FORMATS[fmt].pixel, tex, side, **place)


def load(q, h, tex, side=SIDE, **place):
    """A pass that loads and stores a level of a slice and draws H."""
    return [wire.render_pass([Attachment(tex, load=wire.LOAD, **place)], side, side), q.bind(), q.draw(h), wire.end()]


def picture(f, side=SIDE, *drawn):
    """The value function F with [(rectangle in 64x64, colour)] over it."""
    img = Image(side, side, None)
    for y in range(side):
        for x in range(side):
            img[x, y] = f(x, y)
    for rect, color in drawn:
        ref.fill_rect(img, *(v * side // SIDE for v in rect), color)
    return img


def copied():
    c = Case("loads_copied", FAM, "a buffer copied into all of a private texture, then a pass that loads it and draws over a part, in "
             "one command buffer: BGRA8Unorm, R8Unorm and RGBA16Float")
    for salt, fmt in enumerate((FMT, "R8Unorm", "RGBA16Float")):
        f = lambda x, y, salt=salt: U.pattern(x, y, salt)
        tex, q = c.texture(fmt), Quads(c, [fmt])
        h = q.rect(*PART, RED)
        c.commit(write_color(c, fmt, f, tex), load(q, h, tex))
        c.check(fmt, tex, fmt, picture(f, SIDE, (PART, RED)))
    return c


def copied_parts():
    c = Case("loads_copied_parts", FAM, "copies into one slice or one level of a private array with levels, each with a pass after it "
             "in its command buffer: two load what was copied, the third loads another slice, which the copy leaves alone")
    a, b, d = (lambda x, y, salt=salt: U.pattern(x, y, salt) for salt in (3, 4, 5))
    tex, q = c.texture(FMT, ttype=wire.TEX_2D_ARRAY, mips=2, array=2), Quads(c, [FMT])
    first, second = q.rect(*PART, RED), q.rect(*OTHER, GREEN)
    half = SIDE // 2
    c.commit(write_color(c, FMT, a, tex, slice=1), load(q, first, tex, slice=1))
    c.commit(write_color(c, FMT, b, tex, half, level=1), load(q, first, tex, half, level=1))
    c.check("slice", tex, FMT, picture(a, SIDE, (PART, RED)), slice=1)
    c.commit(write_color(c, FMT, d, tex), load(q, second, tex, slice=1))
    c.check("level", tex, FMT, picture(b, half, (PART, RED)), level=1)
    c.check("other_slice", tex, FMT, picture(a, SIDE, (PART, RED), (OTHER, GREEN)), slice=1)
    c.check("copied_slice", tex, FMT, picture(d))
    return c


def copied_depth():
    c = Case("loads_copied_depth", FAM, "depths copied into all of a private Depth32Float texture, then a pass that loads them and "
             "tests and writes the upper half, in one command buffer")
    raw = DEPTH["Depth32Float"]
    t, dt = c.texture(FMT), c.texture("Depth32Float")
    q = Quads(c, [FMT], depth=raw)
    upper = q.rect(0, 0, 64, 32, RED, z=0.5)
    less = c.depth_stencil("Less", True)
    depth = [0.25 if x < 32 else 0.75 for _ in range(SIDE) for x in range(SIDE)]
    c.commit(write(c, pack("<4096f", *depth), 4, dt),
             target_pass(t, SIDE, SIDE, depth=Attachment(dt, load=wire.LOAD)), q.bind(), wire.dss(less), q.draw(upper), wire.end())
    img = Image(SIDE, SIDE, CLEAR)
    ref.fill_rect(img, 32, 0, 64, 32, RED)
    c.check("color", t, FMT, img)
    want = [0.5 if x >= 32 and y < 32 else depth[x] for y in range(SIDE) for x in range(SIDE)]
    c.check_raw("depth", dt, 4, wire.spec(wire.FLOAT, 4, 4, SIDE), pack("<4096f", *want), [True] * SIDE ** 2, SIDE, SIDE)
    return c


def copied_stencil():
    c = Case("loads_copied_stencil", FAM, "values copied into all of a private Stencil8 texture, then a pass that loads and tests them, "
             "in one command buffer; a later command buffer tests them again")
    raw = DEPTH["Stencil8"]
    t, again, st = c.texture(FMT), c.texture(FMT), c.texture("Stencil8")
    q = Quads(c, [FMT], stencil=raw)
    full = q.rect(0, 0, 64, 64, RED)
    equal = c.depth_stencil(front=Stencil("Equal"))
    test = lambda color, value: [target_pass(color, SIDE, SIDE, stencil=Attachment(st, load=wire.LOAD)), q.bind(), wire.dss(equal),
                                 wire.stencil_ref(value), q.draw(full), wire.end()]
    c.commit(write(c, bytes(1 if x < 32 else 2 for _ in range(SIDE) for x in range(SIDE)), 1, st), test(t, 2))
    c.commit(test(again, 1))
    for label, tex, x0 in (("color", t, 32), ("later", again, 0)):
        img = Image(SIDE, SIDE, CLEAR)
        ref.fill_rect(img, x0, 0, x0 + 32, 64, RED)
        c.check(label, tex, FMT, img)
    return c


def mipmaps():
    c = Case("loads_mipmaps", FAM, "a buffer copied into the first level, generateMipmaps, then passes that load the second and the "
             "last level and draw over a part, in one command buffer, in both orders: BGRA8Unorm and R8Unorm")
    left, right = (0.2, 0.4, 0.6, 1.0), (0.8, 0.0, 0.4, 0.6)      # by halves, so every level is exact
    halves = lambda side: lambda x, y: left if x < side // 2 else right
    for fmt in (FMT, "R8Unorm"):
        q = Quads(c, [fmt])
        h = q.rect(*PART, GREEN)
        for order in ((1, 3), (3, 1)):
            tex = c.texture(fmt, mips=4)
            c.commit(write_color(c, fmt, halves(SIDE), tex), wire.generate_mipmaps(tex),
                     [load(q, h, tex, SIDE >> level, level=level) for level in order])
            for level in range(4):
                side = SIDE >> level
                drawn = [(PART, GREEN)] if level in order else []
                c.check(f"{fmt}-level{order[0]}_first-level{level}", tex, fmt, picture(halves(side), side, *drawn), level=level)
    return c


def first_use():
    """Metal leaves open what a new private texture holds. metal2vulkan promises 0, which it writes in a command buffer of its own."""
    c = Case("loads_first_use", FAM, "passes that load a private colour and a private depth texture nothing wrote: both read 0, which is "
             "metal2vulkan's promise and not Metal's")
    zero = (0.0, 0.0, 0.0, 0.0)
    new, q = c.texture(FMT), Quads(c, [FMT])
    h = q.rect(*PART, RED)
    c.commit(load(q, h, new))
    c.check("color", new, FMT, picture(lambda x, y: zero, SIDE, (PART, RED)))
    # The colour alone shows nothing on an M5, where a lost load gives 0 too. A lost depth is 1, and the draw fails.
    t, dt = c.texture(FMT), c.texture("Depth32Float")
    deep = Quads(c, [FMT], depth=DEPTH["Depth32Float"])
    part = deep.rect(*PART, RED, z=0.5)
    greater = c.depth_stencil("Greater", False)
    c.commit(target_pass(t, SIDE, SIDE, depth=Attachment(dt, load=wire.LOAD)), deep.bind(), wire.dss(greater), deep.draw(part), wire.end())
    c.check("depth", t, FMT, picture(lambda x, y: CLEAR, SIDE, (PART, RED)))
    return c


CASES = [copied, copied_parts, copied_depth, copied_stencil, mipmaps, first_use]

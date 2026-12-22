"""Helpers shared by case families."""
import case as C
from case import Case, Color, Stencil, VertexDescriptor, clip_positions, colors_block, float4s
import ref
from ref import Image
import wire
from wire import VERTEX, FRAGMENT, TRIANGLE, Attachment, f32, u32  # noqa: F401

# Unorm8-exact colour values: k/255 for k in {0, 51, 102, 153, 204, 255}.
PALETTE = [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0), (1.0, 1.0, 0.0, 1.0),
           (0.0, 1.0, 1.0, 1.0), (1.0, 0.0, 1.0, 1.0), (0.2, 0.4, 0.6, 1.0), (0.8, 0.6, 0.4, 1.0),
           (0.4, 0.2, 0.8, 1.0), (0.6, 0.8, 0.2, 1.0), (1.0, 1.0, 1.0, 1.0), (0.2, 0.2, 0.2, 1.0)]
BLACK = (0.0, 0.0, 0.0, 0.0)
CLEAR = (0.0, 0.0, 0.0, 1.0)


class Quads:
    """Constant-colour geometry through VS_POS + FS_CONST (positions at vertex buffer 0, the colour at
    fragment buffer 0, selected per draw with setFragmentBufferOffset)."""

    def __init__(self, case, colors=("RGBA8Unorm",), depth=0, stencil=0, samples=1, a2c=False, topo=0,
                 vs=C.VS_POS, fs=C.FS_CONST, raster=True):
        self.case = case
        self.vs = case.function(vs, "vertex")
        self.fs = case.function(fs, "fragment") if fs else 0
        self.pid = case.pipeline(self.vs, self.fs, colors, depth, stencil, samples, a2c=a2c, topo=topo,
                                 raster=raster)
        self.verts, self.colors = [], []
        self.vb = self.cb = None

    def tris(self, points, color, z=0.0):
        """Window-space triangle list; returns a handle for draw()."""
        if self.vb is not None:
            raise ValueError("geometry added after upload")
        start = len(self.verts)
        self.verts += [(p[0], p[1], p[2] if len(p) > 2 else z) for p in points]
        if color not in self.colors:
            self.colors.append(color)
        return (start, len(points), self.colors.index(color))

    def rect(self, x0, y0, x1, y1, color, z=0.0):
        return self.tris(ref.rect_tris(x0, y0, x1, y1), color, z)

    def upload(self):
        w, h = self.case.w, self.case.h
        self.vb = self.case.buffer(clip_positions(self.verts, w, h))
        self.cb = self.case.buffer(colors_block(self.colors))

    def bind(self):
        if self.vb is None:
            self.upload()
        cmds = [wire.pipeline(self.pid), wire.buffer(VERTEX, 0, self.vb)]
        if self.fs:
            cmds.append(wire.buffer(FRAGMENT, 0, self.cb))
        return cmds

    def draw(self, handle, prim=TRIANGLE, instances=1):
        start, count, color = handle
        cmds = [wire.draw(prim, start, count, instances)]
        if self.fs:
            cmds.insert(0, wire.buffer_offset(FRAGMENT, 0, 256 * color))
        return cmds


def target_pass(tex, w, h, clear=CLEAR, depth=None, stencil=None, load=wire.CLEAR, samples=1, resolve=0,
                store=wire.STORE, **tile):
    return wire.render_pass([Attachment(tex, load=load, clear=clear, resolve=resolve, store=store)], w, h,
                            depth=depth, stencil=stencil, samples=samples, **tile)

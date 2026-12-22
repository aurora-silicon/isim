"""A scene that a launch of box functions must refuse, so the case passes when it FAILS by name.

The NonOpaque option of an instance makes an opaque triangle ask the table, whose functions are for boxes (undefined
in Metal). Only the GPU reads that option. The command buffer must end with InvalidResource, and the log say
"native AGX dispatch refused: linked bounding-box functions over instances of non-opaque triangles".
build.py puts it in refused/, not among the cases, and refused.sh runs it.
"""
from cases.rt_box_instances import Instance, Structure, answer, cover, plain, scene

CASES = [
    scene("nonopaque", "a NonOpaque instance of opaque triangles beside boxes: refused, never an answer",
          [Structure([(0, [cover(0, 0, 7, 3)])]), Structure(triangle=2.0)],
          [Instance(0), Instance(1, options=8)], [plain(0)], [answer],
          refused="native AGX dispatch refused: linked bounding-box functions over instances of non-opaque triangles"),
]

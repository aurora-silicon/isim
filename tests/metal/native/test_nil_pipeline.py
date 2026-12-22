"""A draw or dispatch after `setRenderPipelineState:nil` (id 0 on the wire) fails its command buffer, whatever pipeline
was bound before: never drawn with that one. $MTLVK, or the tree's debug build, gets the suite's own cases with a nil put
before their draws. It needs a Vulkan device with mesh shaders, and is skipped without an mtlvk."""
from struct import pack, unpack_from
import unittest

from mtlvk_case import MTLVK, NO_REPLY, MtlvkCase
import wire
from cases import modern_geometry

SAID = "REFUSED: a draw or dispatch with a nil pipeline state"
COMPLETED, FAILED = 4, 5
CB_DONE = 100
MESH, MESH_INDIRECT = 78, 80


def commands(body):
    """CB_COMMIT's 16 bytes of ids and its [(kind, whole command)]"""
    at, out = 24, []
    for _ in range(unpack_from("<I", body, 16)[0]):
        kind, size = unpack_from("<II", body, at)
        out.append((kind, body[at:at + 8 + size]))
        at += 8 + size
    return body[:16], out


@unittest.skipUnless(MTLVK.is_file(), f"no mtlvk at {MTLVK}")
class NilPipeline(MtlvkCase):
    def play(self, make, kind, *before):
        """The status of the case's command buffer that holds a `kind`, with `before` put in front of each one."""
        found = None
        for op, body in make().records:
            if op in NO_REPLY:
                self.send(op, body)
            elif op == wire.CB_COMMIT:
                head, cmds = commands(body)
                out = [c for k, whole in cmds for c in ((*before, whole) if k == kind else (whole,))]
                body = head + pack("<II", len(out), 0) + b"".join(out)
                status = unpack_from("<I", self.ask(op, body, lambda o, _: o == CB_DONE), 8)[0]
                if any(k == kind for k, _ in cmds):
                    found = status
                else:
                    self.assertEqual(status, COMPLETED)
            elif op < wire.P_WAIT:
                self.ask(op, body)
        return found

    def refused(self, make, kind, *before):
        self.assertEqual(self.play(make, kind), COMPLETED, "as the suite has it")
        self.assertNotIn(SAID, self.log.read_text(errors="replace"))
        self.assertEqual(self.play(make, kind, *before), FAILED, "after nil")
        self.assertIn(SAID, self.log.read_text(errors="replace"))

    def test_mesh(self):
        self.refused(modern_geometry.mesh_multi_tri, MESH, wire.pipeline(0))

    def test_mesh_indirect(self):
        self.refused(modern_geometry.mesh_indirect, MESH_INDIRECT, wire.pipeline(0))

    def test_patches(self):
        # added to a mesh pass: the nil is what they are refused for, in a build without tessellation too
        self.refused(modern_geometry.mesh_multi_tri, MESH, wire.pipeline(0), wire.draw_patches(4, 0, 4))

    def test_tile(self):
        self.refused(modern_geometry.mesh_multi_tri, MESH, wire.pipeline(0), wire.dispatch_tile(32, 32))


if __name__ == "__main__":
    unittest.main()

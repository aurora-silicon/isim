"""No simulator process reaches ray tracing, whatever the device offers. MTLSimDevice answers supportsRaytracing NO and
keeps Apple's raising stubs for acceleration structures and intersection function tables, which libsimshim's respond
table hides from a user app (simshim_respond.h); MetalSerializer carries no acceleration structure or function table
binding, and the mesh encoder setters libsimshim adds for them refuse (simshim_mesh.m enc_not_carried). System
processes keep profile 1. On an M3 Pro both the native and plain test kits reported YES in user apps despite the
raising allocation stub. The client overrides that answer for apps while the renderer can still run RT tests. Client-side ray
tracing for user apps turns this into "allowed for user apps on a ray tracing device, refused elsewhere"."""
import glob
import os
import re
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SIMSHIM = os.path.join(ROOT, "host", "simshim", "compat")
RT = re.compile(r"AccelerationStructure|IntersectionFunctionTable|Raytracing|IntersectionQuery")
# Files that name ray tracing selectors without giving a client one: the respond table (it hides the stubs), the
# coverage probe (it only asks), and the MTL4 descriptor value classes (data, no device entry point).
NAMES_ONLY = {"simshim_respond.h", "simshim_coverage.m", "simshim_mtl4_types.m"}
STUBS = [
    ("_MTLDevice", "newAccelerationStructureWithSize:"),
    ("_MTLHeap", "newAccelerationStructureWithDescriptor:"),
    ("_MTLHeap", "newAccelerationStructureWithSize:"),
    ("MTLSerializerComputeCommandEncoder", "setAccelerationStructure:atBufferIndex:"),
    ("MTLSerializerComputeCommandEncoder", "setIntersectionFunctionTable:atBufferIndex:"),
    ("MTLSimArgumentEncoder", "setIntersectionFunctionTable:atIndex:"),
]


def sources():
    for path in sorted(glob.glob(os.path.join(SIMSHIM, "*.[chm]"))):
        with open(path, errors="replace") as f:
            yield os.path.basename(path), f.read()


class Refused(unittest.TestCase):
    def test_user_app_cannot_reach_the_raising_allocation_stub(self):
        src = dict(sources())["simshim.c"]
        body = src.split("static bool shim_no_client_rt(id self, SEL sel)\n{", 1)[1].split("\n}", 1)[0]
        self.assertEqual(re.findall(r"return ([^;]+);", body), ["false"])
        install = src.split("static void shim_client_rt_install(Class d)\n{", 1)[1].split("\n}", 1)[0]
        self.assertIn("if (!shim_fam_user)\n\t\treturn;", install)
        self.assertIn('SEL s = sel_registerName("supportsRaytracing");', install)
        self.assertIn('strcmp(types, "B16@0:8") == 0', install)
        self.assertIn('class_replaceMethod(d, sel_registerName("supportsRaytracing"), (IMP) shim_no_client_rt, types);', install)
        self.assertIn("shim_client_rt_install(d);", src)

    def test_every_ray_tracing_selector_libsimshim_installs_refuses(self):
        installs = []
        for name, text in sources():
            if name in NAMES_ONLY:
                continue
            for n, line in enumerate(text.splitlines(), 1):
                for sel in re.findall(r'"([\w:]+)"', line):
                    if name == "simshim.c" and sel == "supportsRaytracing" and (
                            line.strip() == 'SEL s = sel_registerName("supportsRaytracing");' or
                            '(IMP) shim_no_client_rt, types);' in line):
                        continue  # The explicit NO checked above.
                    if RT.search(sel) and "enc_not_carried" not in line:
                        installs.append(f"{name}:{n}: {sel}")
        self.assertEqual(installs, [], "a ray tracing selector libsimshim gives a client that does not refuse")

    def test_the_stubs_stay_hidden(self):
        with open(os.path.join(SIMSHIM, "simshim_respond.h")) as f:
            text = f.read()
        block = text[text.index("// ray tracing"):]
        for cls, sel in STUBS:
            self.assertRegex(block, r'\{\s*"' + re.escape(cls) + r'",\s*"' + re.escape(sel) + r'",\s*\'[ra]\'',
                             f"-[{cls} {sel}]")

    def test_the_refusal_reads_no_profile(self):
        for name, text in sources():
            for m in re.finditer(r"enc_not_carried\s*\([^)]*\)\s*\{", text):
                body = text[m.end():text.index("\n}", m.end())]
                self.assertNotRegex(body, r"profile|user_app|shim_fam_user", f"{name}: enc_not_carried reads the profile")


if __name__ == "__main__":
    unittest.main()

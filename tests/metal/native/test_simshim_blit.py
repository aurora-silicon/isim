"""The simulator's own blit helper kernels (host/simshim/compat/simshim_blit.m): MTLSimDriver decodes PVRTC, EAC, ETC2,
ASTC and XR10 uploads with compute kernels of its own default.metallib and fails an assertion when native AGX refuses
one ("Error creating pipeline state ... from DecodeETC2_RGB8": SIGABRT on a Godot app's first ETC2 upload). libsimshim
makes the kernel's pipeline before MTLSimDriver's copy runs; a refusal is one line, "isim: blit helper <kernel>
refused: <reason>", and the copy's command buffer fails with an NSError naming it instead. The kernel table against
MTLSimDriver's switch (iOS 27.3: -[MTLSimBlitCommandEncoder copyFromBuffer:...options:] by pixel format value), the
line, the error, the methods and types it installs by, and the build.
A blit of a memoryless texture is not encoded either, and its command buffer ends with InvalidResource, as on a device
(coverage app: sync/error_invalid_resource, mtl4/feedback_error). Source checks only: no toolchain needed."""
import pathlib
import re
import unittest

from metalenum import PIXELFORMAT
from test_simshim_hooks import after_dlopen, body, sources

ROOT = pathlib.Path(__file__).resolve().parents[3]
BLIT = ROOT / 'host/simshim/compat/simshim_blit.m'
BUILD = ROOT / 'build/mac-build-arm64-shims.sh'

# MTLSimDriver's kernel for each destination pixel format value it decodes (its copy's jump table over 160-183, then
# 552-555; every other format it keeps decompressed gets "astc")
APPLE = {
    'pvrtc2': {160, 161, 164, 165},
    'pvrtc4': {162, 163, 166, 167},
    'DecodeEAC_R11Unorm': {170},
    'DecodeEAC_R11Snorm': {172},
    'DecodeEAC_RG11Unorm': {174},
    'DecodeEAC_RG11Snorm': {176},
    'DecodeEAC_RGBA8': {178, 179},
    'DecodeETC2_RGB8': {180, 181},
    'DecodeETC2_RGB8A1': {182, 183},
    'DecodeBGRA_XR10': {552, 553},
    'DecodeBGR_XR10': {554, 555},
    'astc': set(),
}


def metal_value(name):
    """the raw value of MTLPixelFormat<name> (metal2vulkan's table of the SDK)"""
    found = [raw for raw, metal in PIXELFORMAT.values() if metal == name]
    if not found:
        raise KeyError(name)
    return found[0]


class SimshimBlit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = BLIT.read_text()

    def table(self):
        """{kernel name: its BH_ constant} from bh_names"""
        m = re.search(r'bh_names\[BH_KERNELS\] = \{(.*?)\};', self.src, re.S)
        self.assertIsNotNone(m)
        return {name: const for const, name in re.findall(r'\[(BH_\w+)\] = "(\w+)"', m.group(1))}

    def test_every_kernel_of_the_copy_is_named(self):
        names = self.table()
        self.assertEqual(set(names), set(APPLE))
        consts = re.search(r'enum \{(.*?)\};', self.src, re.S).group(1)
        self.assertEqual([c for c in re.findall(r'BH_\w+', consts) if c != 'BH_KERNELS'], list(names.values()),
                         'bh_names lists every kernel of the enum, in order')

    def test_formats_map_as_mtlsimdriver_does(self):
        fn = body(sources(), 'bh_kernel')
        got, cases = {}, []
        for line in fn.splitlines():
            cases += re.findall(r'case MTLPixelFormat(\w+):', line)
            ret = re.search(r'return (BH_\w+);', line)
            if ret:
                for case in cases:
                    got[metal_value(case)] = ret.group(1)
                cases = []
        self.assertRegex(fn, r'default: return BH_ASTC;', 'every other decompressed format is astc, as in MTLSimDriver')
        by_const = {const: name for name, const in self.table().items()}
        mapped = {}
        for value, const in got.items():
            mapped.setdefault(by_const[const], set()).add(value)
        self.assertEqual(mapped, {k: v for k, v in APPLE.items() if v})

    def test_refusal_line_and_error(self):
        refuse = body(sources(), 'bh_refuse')
        self.assertIn('"isim: blit helper %s refused: %s", bh_names[k], reason', refuse)
        self.assertEqual(len(re.findall(r'\bf?printf\s*\(', refuse)), 1, 'one line per refused kernel')
        self.assertIn('fprintf(stderr, "%s\\n", text)', refuse)
        self.assertIn('@"MTLCommandBufferErrorDomain" code:MTLCommandBufferErrorInternal', refuse)
        self.assertIn('forKey:@"NSLocalizedDescription"', refuse)
        self.assertIn('forKey:@"NSUnderlyingError"', refuse)
        # the reason stays on the line
        self.assertRegex(body(sources(), 'bh_reason'), r"if \(\*p == '\\n' \|\| \*p == '\\r'\) \*p = ' ';")

    def test_a_refused_copy_is_not_encoded(self):
        copy = body(sources(), 'bh_copy')
        refused = copy[copy.index('if (refused) {'):]
        refused = refused[:refused.index('return;')]
        self.assertIn('objc_setAssociatedObject(cb, &bh_key, refused, OBJC_ASSOCIATION_RETAIN)', refused)
        self.assertNotIn('bh_copy_orig', refused)
        self.assertLess(copy.index('bh_ready('), copy.index('bh_copy_orig('), 'the kernel is made before the copy runs')
        self.assertLess(copy.index('if (ml_refused(self, texture, nil)) return;'), copy.index('bh_ready('))
        done = body(sources(), 'bh_done')
        self.assertIn('bh_done_orig(self, _cmd, start, end, refused ? refused : error)', done)

    def test_every_blit_of_a_memoryless_texture_is_refused(self):
        refused = body(sources(), 'ml_refused')
        self.assertIn('if ([a storageMode] != MTLStorageModeMemoryless && [b storageMode] != MTLStorageModeMemoryless) return NO;', refused)
        self.assertIn('@"MTLCommandBufferErrorDomain" code:MTLCommandBufferErrorInvalidResource', refused)
        self.assertIn('shim_carry_fault(cb);', refused)
        calls = re.search(r'\bml_calls\[\] = \{(.*?)\n\};', self.src, re.S).group(1)
        calls = calls.replace('REGION_SEL "', '"' + re.search(r'#define REGION_SEL "(.*)"', self.src).group(1))
        calls = calls.replace('REGION "', '"' + re.search(r'#define REGION "(.*)"', self.src).group(1))
        calls = re.sub(r'"\s*"', '', calls)
        rows = re.findall(r'\{ "([\w:]+)", "([^"]+)",\s*\(IMP\)(\w+), \(IMP\*\)&(\w+) \}', calls)
        copy = ''.join(re.findall(r'"([^"]*)"', re.search(r'k_copy\[\] = (.*?);', self.src, re.S).group(1)))
        # MTLBlitCommandEncoder's calls that name a texture (MTLBlitCommandEncoder.h), with and without options
        region = 'copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:'
        to_texture, to_buffer = 'toTexture:destinationSlice:destinationLevel:destinationOrigin:', \
            'toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:'
        self.assertEqual({sel for sel, *_ in rows} | {copy}, {
            'copyFromTexture:toTexture:', 'generateMipmapsForTexture:', copy, copy[:-len('options:')],
            'copyFromTexture:sourceSlice:sourceLevel:toTexture:destinationSlice:destinationLevel:sliceCount:levelCount:',
            region + to_texture, region + to_texture + 'options:', region + to_buffer, region + to_buffer + 'options:'})
        code = re.sub(r'//.*', '', self.src)
        kinds = {'id': '@', 'NSUInteger': 'Q', 'MTLBlitOption': 'Q', 'MTLSize': '{=QQQ}', 'MTLOrigin': '{=QQQ}'}
        for sel, types, imp, orig in rows:
            with self.subTest(sel):
                self.assertEqual(orig, imp + '_orig')
                # the function, its original and the type string take the same arguments
                takes = re.search(r'static void %s\(id self, SEL _cmd, ([^)]*)\)' % imp, code).group(1)
                takes = [a.split()[0] for a in takes.split(',')]
                passes = re.search(r'static void \(\*%s\)\(id, SEL, ([^)]*)\);' % orig, code).group(1)
                self.assertEqual(takes, [a.strip() for a in passes.split(',')])
                self.assertEqual(types, 'v@:' + ''.join(kinds[a] for a in takes))
                self.assertEqual(sel.count(':'), len(takes))
                self.assertIn('ml_refused(self, ', body(sources(), imp))
        self.assertIn('[t mipmapLevelCount] < 2 || ', body(sources(), 'ml_mipmaps'), 'one level: nothing to do and no error')
        self.assertIn('ml_install(enc);', body(sources(), 'blit_added'))
        # another failure of the command buffer is the one to tell
        self.assertRegex(body(sources(), 'bh_done'), r'if \(error && \[refused code\] == MTLCommandBufferErrorInvalidResource\) \{\s*'
                                                     r'refused = nil;\s*shim_carry_fault_forget\(self\);')
        self.assertRegex(body(sources(), 'bh_copy'), r'if \(cb && \(!before \|\| \[before code\] == MTLCommandBufferErrorInvalidResource\)\) \{\s*'
                                                     r'objc_setAssociatedObject\(cb, &bh_key, refused, OBJC_ASSOCIATION_RETAIN\);\s*shim_carry_fault_forget\(cb\);')

    def test_its_encoder_is_the_one_at_fault(self):
        fault = body(sources(), 'shim_carry_fault')
        self.assertIn('if (!infos_ivar || ![cb isKindOfClass:infos_class] || objc_getAssociatedObject(cb, &own_fault_key)) return;', fault)
        self.assertRegex(fault, r'object_getIvar\(cb, infos_ivar\) count\], 0 \};')
        # what the record says goes first, and this side's own is gone once the command buffer fails for something else
        self.assertIn('objc_getAssociatedObject(self, &fault_key) ?: objc_getAssociatedObject(self, &own_fault_key)', body(sources(), 'cb_infos'))
        self.assertIn('objc_setAssociatedObject(cb, &own_fault_key, nil, OBJC_ASSOCIATION_RETAIN);', body(sources(), 'shim_carry_fault_forget'))

    def test_mtlsimdriver_gets_the_made_pipeline_only_inside_its_copy(self):
        cps = body(sources(), 'bh_cps')
        self.assertIn('int k = bh_copying - 1;', cps)
        self.assertIn('strcmp(name, bh_names[k]) == 0', cps)
        self.assertIn('return [bh_made[k] retain];', cps)
        self.assertIn('return bh_cps_orig(self, _cmd, fn, error);', cps)
        copy = body(sources(), 'bh_copy')
        self.assertRegex(copy, r'bh_copying = k \+ 1;\s*bh_copy_orig\(.*\);\s*bh_copying = outer;')

    def test_installs_together_by_name_and_type(self):
        added = body(sources(), 'blit_added')
        for cls in ('MTLSimBlitCommandEncoder', 'MTLSimDevice', 'MTLSimCommandBuffer', 'MTLSimTexture'):
            self.assertIn('objc_getClass("%s")' % cls, added)
        self.assertRegex(self.src, r'k_copy\[\] = "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:'
                                   r'sourceSize:toTexture:"\s*"destinationSlice:destinationLevel:destinationOrigin:options:";')
        # the types of the iOS 27.3 runtime's methods, as bh_norm writes them
        self.assertIn('bh_method(enc, k_copy, "v@:@QQQ{=QQQ}@QQ{=QQQ}Q", 1)', added)
        self.assertIn('bh_method(dev, "newComputePipelineStateWithFunction:error:", "@@:@^@", 0)', added)
        self.assertIn('bh_method(cb, "didCompleteWithStartTime:endTime:error:", "v@:QQ@", 0)', added)
        self.assertIn('bh_method(tex, "decompressedPixelFormat", "Q@:", 0)', added)
        self.assertIn('bh_method(enc, "commandBuffer", "@@:", 0)', added)
        # nothing is replaced unless every method is there
        check = added.index('if (!copy || !cps || !done_m || !dpf || !ecb) {')
        for replace in ('put(dev,', 'put(cb,', 'method_setImplementation(copy,'):
            self.assertGreater(added.index(replace), check, replace)
        self.assertRegex(added, r'__atomic_exchange_n\(&done, ', 'installs once')
        self.assertRegex(after_dlopen(sources()), r'\bblit_added\s*\(', 'retried after every dlopen')

    def test_built_without_arc_and_linked(self):
        script = BUILD.read_text()
        self.assertRegex(script, r'tar cf - -C "\$X/host/simshim/compat" [^|]*\bsimshim_blit\.m\b')
        self.assertIn('cc -fno-objc-arc -c -o blit.o simshim_blit.m', script)
        self.assertRegex(script, r'-o libsimshim\.dylib [^\n]*\bblit\.o\b')
        self.assertIn('#if __has_feature(objc_arc)\n#error', self.src)


if __name__ == '__main__':
    unittest.main()

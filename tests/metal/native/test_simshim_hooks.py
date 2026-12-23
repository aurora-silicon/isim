"""libsimshim's Metal hooks (host/simshim/compat): each add-image hook that needs a class of MTLSimDriver also runs
after every dlopen. Metal dlopens MTLSimDriver when the first device is made, and dyld calls a dlopen's add-image
callbacks before the image's classes are registered, so a process that loads no image after it never got the hook
(metal4 on x86Sim: "-[MTLSimDevice newMTL4CommandQueue]: unrecognized selector"). shim_metal_dlopen in simshim.c tries
them again once the real dlopen has returned. Source checks only: no toolchain needed."""
import pathlib
import re
import unittest

SRC = pathlib.Path(__file__).resolve().parents[3] / 'host/simshim/compat'
# debug-only hooks, registered only when their variable is set: not retried
DEBUG_ONLY = {'ev_added': 'X86SIM_XR_EVLOG', 'dbg_add_image': 'X86SIM_XR_ERRLOG'}


def sources():
    return {p.name: p.read_text() for p in sorted(SRC.glob('*.c')) + sorted(SRC.glob('*.m'))}


def body(src, name):
    """The text of the function `name` (its braces), from whichever source defines it."""
    for text in src.values():
        m = re.search(r'\n[^\n;]*\b%s\s*\([^;{]*\)\s*\{' % re.escape(name), text)
        if m:
            depth = 0
            for j in range(m.end() - 1, len(text)):
                depth += {'{': 1, '}': -1}.get(text[j], 0)
                if depth == 0:
                    return text[m.end() - 1:j + 1]
    return ''


def metal_driver_hooks(src):
    """add-image hooks whose body looks up an MTLSimDriver class (MTLSim*): {name: the registering line and the five
    before it}"""
    hooks = {}
    for text in src.values():
        lines = text.splitlines()
        for i, line in enumerate(lines):
            for name in re.findall(r'_dyld_register_func_for_add_image\((\w+)\)', line):
                if re.search(r'objc_getClass\("MTLSim\w*"\)', body(src, name)):
                    hooks[name] = '\n'.join(lines[max(0, i - 5):i + 1])
    return hooks


def after_dlopen(src):
    """shim_metal_dlopen's body plus the bodies of the functions it calls (one level)"""
    text = body(src, 'shim_metal_dlopen')
    calls = set(re.findall(r'\b(\w+)\s*\(', text))
    return text + ''.join(body(src, c) for c in sorted(calls) if c != 'shim_metal_dlopen')


class SimshimHooks(unittest.TestCase):
    def test_metal_driver_hooks_run_after_dlopen(self):
        src = sources()
        hooks = metal_driver_hooks(src)
        self.assertIn('m4_added', hooks)
        self.assertIn('rs_added', hooks)
        self.assertIn('mesh_added', hooks)
        self.assertIn('lk_added', hooks)
        self.assertIn('blit_added', hooks)
        self.assertIn('shim_etc_added', hooks)
        self.assertIn('pipelines_added', hooks)
        self.assertIn('rows_added', hooks)
        retried = after_dlopen(src)
        missing = [n for n in hooks if n not in DEBUG_ONLY and not re.search(r'\b%s\s*\(' % n, retried)]
        self.assertEqual(missing, [], 'add-image hooks on MTLSimDriver classes that no dlopen retries')

    def test_debug_only_hooks_are_debug_only(self):
        hooks = metal_driver_hooks(sources())
        for name, var in DEBUG_ONLY.items():
            if name in hooks:
                self.assertIn(var, hooks[name], f'{name} is registered without {var}: retry it after dlopen')

    def test_texture_ids_only_where_resolved(self):
        """A texture's gpuResourceID is MTLSimDriver's 0 in Apple's client processes; hk_tex_rid names one (its
        uniqueIdentifier) only where shim_names_texture_ids() says this process resolves it: a user app, whose Metal 4
        argument tables the replay resolves. int-3.5 cand3 named every process's (Metal 4 installs in all of them since
        2e659f54), and Home drew its icons without their foreground layers. mtlprobe checks both sides on a device."""
        src = sources()
        hk = body(src, 'hk_tex_rid')
        self.assertRegex(hk, r'if \(!r\._impl && shim_names_texture_ids\(\)\)')
        self.assertIn('if (r._impl) reg_put(&reg_tex', hk)
        self.assertIn('shim_fam_user', body(src, 'shim_names_texture_ids'))
        # one test for every path: shim_rid_install's real IDs (and tier 2) take the getter's
        self.assertIn('!shim_names_texture_ids()', body(src, 'shim_rid_install'))
        both = [n for n, t in src.items() if re.search(r'shim_fam_mode(\s*!=\s*0)?\s*&&\s*shim_fam_user', t)]
        self.assertEqual(both, ['simshim.c'])
        self.assertEqual(len(re.findall(r'shim_fam_mode(\s*!=\s*0)?\s*&&\s*shim_fam_user', src['simshim.c'])), 1)
        probe = (SRC.parents[2] / 'tests/metal/mtlprobe.m').read_text()
        self.assertIn('texture gpuResourceID %#llx (want %s)', probe)

    def test_mtl4_residency_mesh_link_blit_and_etc_install_once(self):
        src = sources()
        for name, flag in (('m4_added', 'done'), ('rs_added', 'rs_done'), ('mesh_added', 'done'), ('lk_added', 'done'),
                           ('blit_added', 'done'), ('shim_etc_added', 'shim_etc_done')):
            self.assertRegex(body(src, name), r'__atomic_exchange_n\(&%s, ' % flag, f'{name} can install twice')

    def test_link_client_only_in_user_apps(self):
        """Installed in every process, the linked-function client got Core Animation's effect pipelines refused in
        metalhostd and took the foreground layers off Home's app icons in both modes (int-3.5 cand3): Apple's client
        processes keep MTLSimDriver's own methods."""
        src = sources()
        self.assertIn('#include "simshim_userapp.h"', src['simshim_link.m'])
        setup = body(src, 'shim_link_setup')
        self.assertIn('shim_user_app(', setup)
        gate = setup.index('shim_user_app(')
        self.assertLess(gate, setup.index('lk_on = 1'), 'lk_on is set before the user-app test')
        self.assertLess(gate, setup.index('_dyld_register_func_for_add_image(lk_added)'),
                        'lk_added is registered before the user-app test')
        # a system process installs no link hook: lk_added runs only from the add-image callback registered above
        # and from shim_link_load, which needs lk_on, set only past the test
        self.assertRegex(body(src, 'shim_link_load'), r'if \(lk_on\) lk_added\(')
        self.assertEqual(len(re.findall(r'_dyld_register_func_for_add_image\(lk_added\)', src['simshim_link.m'])), 1)
        # mtlprobe asks libsimshim's own image for each selector lk_added hooks on MTLSimDevice: MTLSimDriver only
        # declares the serializers (a protocol's method list), so "not MTLSimDriver's" is no test (int-3.5 c3b rows)
        probe = (SRC.parents[2] / 'tests/metal/mtlprobe.m').read_text()
        self.assertIn('-[MTLSimDevice %s] is in %s (want %s)', probe)
        self.assertIn('"libsimshim.dylib"', probe)
        self.assertIn('mi.dli_fbase == (const void*)shim', probe)
        for sel in ('serializeRenderPipelineDescriptor:', 'serializeComputePipelineDescriptor:',
                    'newRenderPipelineWithDescriptor:vertexVariant:fragmentVariant:errorMessage:',
                    'newComputePipelineWithDescriptor:variant:errorMessage:'):
            self.assertIn('"%s"' % sel, probe)
            self.assertIn('lk_hook(dev, "%s"' % sel, src['simshim_link.m'])

    def test_probe_names_its_expected_refusals(self):
        """A probe-phase refusal that mtlprobe did not announce is a failure: each check that asks for one, or takes
        one by design, prints EXPECT-REFUSAL <native|plain|any> <feature> <text> first."""
        probe = (SRC.parents[2] / 'tests/metal/mtlprobe.m').read_text()
        lines = re.findall(r'printf\("(EXPECT-REFUSAL [^"]*?)\\n"\);', probe)
        self.assertGreaterEqual(len(lines), 2)
        for line in lines:
            self.assertRegex(line, r'^EXPECT-REFUSAL (native|plain|any) [\w-]+ \S.*$')
        self.assertIn('EXPECT-REFUSAL plain mesh probe_osm', lines)
        self.assertIn('EXPECT-REFUSAL native mesh native mesh state', lines)
        self.assertIn('EXPECT-REFUSAL plain icb mixing CPU and GPU encoding is not implemented', lines)
        self.assertIn('EXPECT-REFUSAL native icb setMeshBuffer:offset:atIndex: (mesh shading) in an indirect command buffer is not implemented', lines)
        self.assertIn('EXPECT-REFUSAL any tile-pipeline dispatchThreadsPerTile:{16, 16, 1}: no tile render pipeline is bound', lines)
        self.assertIn('EXPECT-REFUSAL plain tile-pipeline tile render pipeline feat_tile: mtlvk refused: tile render pipelines run only on native AGX', lines)
        self.assertNotIn('EXPECT-REFUSAL native tile-pipeline', probe)
        self.assertIn('cb.status != MTLCommandBufferStatusError', probe)
        self.assertIn('!rid && !done', probe)
        self.assertIn('return c.wrong != 0 || c.icb_wrong != 0 || c.output_wrong != 0;', probe)

    def test_probe_checks_claimed_results(self):
        probe = (SRC.parents[2] / 'tests/metal/mtlprobe.m').read_text()
        for name in ('feat_function_pointers', 'feat_function_pointers_two'):
            check = probe.split('static void ' + name + '(', 1)[1].split('\n}', 1)[0]
            self.assertIn('if (!p) { c->output_wrong++;', check)
            self.assertIn('if (!feat_wait(name, cb)) { c->output_wrong++; return; }', check)
            self.assertIn('memset(out.contents, 0xff', check)
        mesh = probe.split('static void feat_mesh_pipeline(', 1)[1].split('\n}', 1)[0]
        self.assertIn('MTLStorageModeShared', mesh)
        self.assertIn('getBytes:pixels bytesPerRow:256', mesh)
        self.assertIn('bgra[2] != (x < y ? 255 : 0)', mesh)
        self.assertIn('c->output_wrong += wrong != 0;', mesh)
        self.assertIn('skipped++; continue; }\n\t\t\tc.ran++;', probe)
        self.assertIn('sync and async tile pipeline results differ', probe)
        for target in ('compute', 'render'):
            self.assertIn('EXPECT-REFUSAL plain icb function feat_icb_encode_' + target + ' encodes', probe)
            self.assertNotIn('EXPECT-REFUSAL native icb function feat_icb_encode_' + target, probe)

    def test_incomplete_icb_and_tile_results_fail(self):
        probe = (SRC.parents[2] / 'tests/metal/mtlprobe.m').read_text()
        icb = probe.split('static void feat_icb(', 1)[1].split('\n}', 1)[0]
        self.assertIn('s.ok + s.bad != 10 || s.bad != s.plain_refusals', icb)
        self.assertIn('if (!lib) { c->icb_wrong++; return; }', icb)
        encoder = probe.split('feat_icb_encoder(', 1)[1].split('\n}', 1)[0]
        self.assertIn('probe_translating(s->c->dev) && strstr(why, fn_.UTF8String)', encoder)
        self.assertIn('only kernels on the native build', encoder)
        tile = probe.split('static void feat_tile_pixels(', 1)[1].split('\n}', 1)[0]
        self.assertIn('if (!feat_wait(name, cb)) { c->output_wrong++; return; }', tile)
        self.assertIn('memset(px, 0xa5, sizeof px)', tile)
        for error in ('err', 'aerr'):
            self.assertIn('!probe_translating(c->dev) || !strstr(feat_err(' + error + '), "tile render pipelines run only on native AGX")', probe)

    def test_hooks_line_names_each_group(self):
        """A system process must not install the link, rid or respond hooks: each process that loads Metal
        writes one line naming its hook groups (SIMULATOR_ISIM_HOOKLOG), after the loads in shim_metal_dlopen."""
        src = sources()
        dl = body(src, 'shim_metal_dlopen')
        self.assertIn('shim_hooks_report();', dl)
        for load in ('shim_link_load();', 'shim_carry_load();', 'shim_blit_load();'):
            self.assertGreater(dl.index('shim_hooks_report();'), dl.index(load), load)
        rep = body(src, 'shim_hooks_report')
        self.assertIn('getenv("SIMULATOR_ISIM_HOOKLOG")', rep)
        self.assertIn('simshim: hooks pid=%d user=%d groups=%s system=%s exe=%s\\n', rep)
        self.assertIn('SHIM_SYSTEM_GROUPS', rep)
        self.assertIn('shim_user_app(', rep)
        for name, on in (('link', 'shim_link_on()'), ('mtl4', 'shim_mtl4_on()'), ('carry', 'shim_carry_on()'),
                         ('respond', 'shim_respond_on()'), ('tile', 'true'), ('lossless', 'shim_fam_mode != 0'),
                         ('rid', 'shim_names_texture_ids()'), ('blit', 'true'),
                         ('sizes', 'shim_sizes_on()'), ('reflect', 'shim_reflect_on()'), ('pipelines', 'true'),
                         ('rows', 'shim_rows_on()')):
            self.assertIn('{ "%s", %s }' % (name, on), rep)
        self.assertIn('return lk_on;', body(src, 'shim_link_on'))
        # the groups a system process may install, in one list; every other group the line names is a user app's
        # only, each behind the user-app test, and a new group fails here until it is put on one side
        m = re.search(r'#define SHIM_SYSTEM_GROUPS "([a-z0-9,]+)"', src['simshim.c'])
        self.assertTrue(m)
        system = m.group(1).split(',')
        self.assertEqual(system, ['mtl4', 'tile', 'lossless', 'carry', 'blit', 'pipelines', 'rows'])
        named = re.findall(r'\{ "(\w+)", [^}]+ \}', rep)
        self.assertEqual(set(named) - set(system), {'link', 'rid', 'respond', 'sizes', 'reflect'})
        self.assertLessEqual(set(system), set(named))
        self.assertIn('shim_fam_user', body(src, 'shim_names_texture_ids'))
        self.assertIn('resp_user', body(src, 'shim_respond_on'))
        self.assertIn('return resp_user;', body(src, 'shim_respond_on'))
        self.assertIn('return sz_on;', body(src, 'shim_sizes_on'))
        self.assertRegex(src['simshim_sizes.c'], r'if \(sz_on\) _dyld_register_func_for_add_image')
        self.assertIn('return rf_on;', body(src, 'shim_reflect_on'))
        self.assertRegex(src['simshim_reflect.m'], r'!shim_user_app\(exe, data\)\) return;\n\trf_on = 1;')

    def test_a_constant_buffers_alignment_is_an_apple_gpus(self):
        """Metal's reflection gives a constant buffer the device's smallest offset alignment where its type has a smaller
        one: 256 from the simulator's device, 4 on an Apple GPU (Metal feature set tables; coverage app: reflect/*)"""
        src = sources()
        self.assertIn('return 4;', body(src, 'dev_constant_alignment'))
        added = body(src, 'rf_added')
        self.assertIn('if (class_getInstanceMethod(dev, sel_registerName("minConstantBufferAlignmentBytes")))', added)
        self.assertRegex(added, r'class_replaceMethod\(objc_getClass\("MTLSimDevice"\), sel_registerName\("minConstantBufferAlignmentBytes"\), '
                                r'\(IMP\)dev_constant_alignment, "Q16@0:8"\);\s*else\s*rf_say\("no -\[MTLSimDevice minConstantBufferAlignmentBytes\]')

    def test_four_argument_get_bytes_reads_its_level(self):
        """-[MTLSimTexture getBytes:bytesPerRow:fromRegion:mipmapLevel:] reads level 0 at every level (iOS 27.3): it
        becomes the six-argument form with the same region, bytesPerRow and level, bytesPerImage 0 and slice 0, put in
        by its own add-image hook (retried after dlopen), once, on every platform, and left out with a line when a
        prototype differs. Never twice: one install site, and an install that finds the wrapper in place returns before
        it sets anything; nothing of the four-argument method is kept, so a wrapper is never saved as the original."""
        src = sources()
        wrapper = body(src, 'shim_getbytes4')
        self.assertRegex(wrapper, r'objc_msgSend\)\(self,\s*shim_getbytes6_sel, bytes, bpr, 0, region, level, 0\)')
        install = body(src, 'shim_getbytes_install')
        for name, types in (('getBytes:bytesPerRow:fromRegion:mipmapLevel:', 'v88@0:8^v16Q24{?={?=QQQ}{?=QQQ}}32Q80'),
                            ('getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:',
                             'v104@0:8^v16Q24Q32{?={?=QQQ}{?=QQQ}}40Q88Q96')):
            self.assertIn('"%s"' % name, install)
            self.assertIn('"%s"' % types, install, f'{name}: its type encoding is not checked')
        self.assertRegex(install, r'strcmp\(method_getTypeEncoding\(m\[i\]\), types\[i\]\) != 0\)\s*return names\[i\]')
        # a second install (a fresh done flag, or a second caller) finds the wrapper and changes nothing
        same = install.find('if (method_getImplementation(m[0]) == (IMP) shim_getbytes4)\n\t\treturn NULL;')
        self.assertGreaterEqual(same, 0, 'an install that finds the wrapper in place does not return')
        self.assertLess(same, install.index('shim_getbytes6_sel = method_getName(m[1]);'))
        self.assertLess(same, install.index('class_addMethod('))
        # the only IMP read is that test: the wrapper sends the six-argument selector, no saved original
        self.assertEqual(install.count('method_getImplementation('), 1)
        self.assertNotIn('method_getImplementation', wrapper)
        self.assertRegex(install, r'if \(!class_addMethod\(tex, method_getName\(m\[0\]\), \(IMP\) shim_getbytes4, '
                         r'method_getTypeEncoding\(m\[0\]\)\)\)\s*method_setImplementation\(m\[0\], '
                         r'\(IMP\) shim_getbytes4\);')
        # one install site: its own add-image hook, once, retried after every dlopen
        calls = sum(len(re.findall(r'\bshim_getbytes_install\((?!Class )', text)) for text in src.values())
        self.assertEqual(calls, 1, 'shim_getbytes_install is called from more than its own hook')
        added = body(src, 'shim_getbytes_added')
        once, put = added.find('__atomic_exchange_n(&shim_getbytes_done, '), added.find('shim_getbytes_install(t)')
        self.assertTrue(0 <= once < put, 'shim_getbytes_added can install twice')
        self.assertRegex(added[put:], r'if \(missing\)\s*fprintf\(stderr, "simshim: -\[MTLSimTexture %s\] ')
        self.assertIn('shim_getbytes_added', metal_driver_hooks(src))
        self.assertRegex(after_dlopen(src), r'\bshim_getbytes_added\(NULL, 0\)')
        # on every platform: no preprocessor condition around the block, or open where it starts
        text = src['simshim.c']
        start = text.index('typedef struct { uint64_t origin[3], size[3]; } shim_region;')
        end = text.index('\n}\n', text.index('static void shim_getbytes_setup('))
        self.assertNotRegex(text[start:end], r'\n#\s*if', 'the getBytes wrapper is not on every platform')
        opened = len(re.findall(r'\n#\s*if', text[:start])) - len(re.findall(r'\n#\s*endif', text[:start]))
        self.assertEqual(opened, 0, 'the getBytes wrapper sits inside a preprocessor condition')


if __name__ == '__main__':
    unittest.main()

"""libsimshim's serializer carriers (host/simshim/compat/simshim_carry.m) against metalhostd's decoding of them
(host/metalhostd/vkmtl_proto.h "x86Sim serializer carriers", vkmtl.m). Apple's MetalSerializer drops a compute
encoder's dispatch type, raises for every attribute stride but MTLAttributeStrideStatic, has no
barrierAfterQueueStages:beforeStages: and its deserializer drops render encoders' memory barriers; libsimshim carries
them in calls the stream holds. The two sides share no header with these constants (libsimshim is built against the iOS SDK
alone), so they are checked here. The times by which an app finds the record of its failed command buffer are both sides'
vkmtl_failtime.h: vkmtl_failtime_test.c runs it at the clock rate of an x86 host and at a Mac's 24 MHz. Which encoder is at
fault is vkmtl_fault.h's: vkmtl_fault_test.c has the throws and counts of a phone's log. metalhostd's side of the handshake is
vkmtl_carry.h: vkmtl_carry_test.c is an app that writes to its buffer again; vkmtl_sparse_shim_test.c has one that does so to a
sparse carrier (these need a C compiler).
The rest are source checks."""
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

from test_simshim_hooks import after_dlopen, body, sources

ROOT = pathlib.Path(__file__).resolve().parents[3]
CARRY = ROOT / 'host/simshim/compat/simshim_carry.m'
PROTO = ROOT / 'host/metalhostd/vkmtl_proto.h'
VKMTL = ROOT / 'host/metalhostd/vkmtl.m'
HOST = ROOT / 'host/metalhostd/vkmtl_carry.h'
BUILD = ROOT / 'build/mac-build-arm64-shims.sh'
MTLVK = ROOT / 'linux/mtlvk/src'

# the stride setters MetalSerializer refuses (iOS 27.3), render and compute
RENDER = ('setVertexBuffer:offset:attributeStride:atIndex:', 'setVertexBufferOffset:attributeStride:atIndex:',
          'setVertexBytes:length:attributeStride:atIndex:', 'setVertexBuffers:offsets:attributeStrides:withRange:')
COMPUTE = ('setBuffer:offset:attributeStride:atIndex:', 'setBufferOffset:attributeStride:atIndex:',
           'setBytes:length:attributeStride:atIndex:', 'setBuffers:offsets:attributeStrides:withRange:')


def define(text, name):
    m = re.search(r'#define %s (.+)' % name, text)
    return m.group(1).split('//')[0].strip() if m else None


def c_int(expr):
    """the value of a C integer constant expression of the kinds these files use"""
    e = re.sub(r'(?<=[0-9a-fA-F])(ull|u)\b', '', expr.strip())
    if not re.fullmatch(r'[0-9a-fA-Fx()<>\-+ ]+', e):
        raise ValueError(expr)
    return eval(e)  # noqa: S307: digits, shifts and parentheses only (checked above)


def c_string(lit):
    """the bytes of a C string literal with \\0-\\7 escapes (no NUL added)"""
    s = lit.strip()
    assert s[0] == s[-1] == '"', lit
    return re.sub(r'\\([0-7])', lambda m: chr(int(m.group(1))), s[1:-1]).encode('latin-1')


class SimshimCarry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.carry = CARRY.read_text()
        cls.proto = PROTO.read_text()
        cls.vkmtl = VKMTL.read_text()
        cls.host = HOST.read_text()

    def client(self, pattern):
        m = re.search(pattern, self.carry)
        self.assertIsNotNone(m, pattern)
        return m.group(1)

    def test_magic_and_version_agree(self):
        host = c_string(define(self.proto, 'VKMTL_CARRY_MAGIC'))
        client = c_string(self.client(r'k_carry_magic\[16\] = ("[^"]*");'))
        self.assertEqual(len(host), 16)
        self.assertEqual(client, host)
        self.assertEqual(c_int(self.client(r'CARRY_VERSION = (\w+)')), c_int(define(self.proto, 'VKMTL_CARRY_VERSION')))

    def test_bits_and_layout_agree(self):
        for name in ('DISPATCH_TYPE', 'STRIDE', 'QUEUE_BARRIER', 'RENDER_BARRIER', 'WORKING_SET', 'AMPLIFY', 'SAMPLER',
                     'OFFERS', 'MAX_BUFFER', 'PARALLEL', 'FAILURES'):
            self.assertEqual(c_int(self.client(r'CARRY_%s = (\w+)' % name)),
                             c_int(define(self.proto, 'VKMTL_CARRY_%s' % name)), name)
        # what the client keeps of the answer: a bit missing there is a carrier that is never sent
        known = set(re.findall(r'CARRY_[A-Z_]+', self.client(r'enum \{ CARRY_VERSION = 1, ([^}]+)\}')))
        kept = set(re.findall(r'CARRY_[A-Z_]+', self.client(r'bits = h->carried & \(([^)]+)\)')))
        self.assertEqual(kept, known)
        self.assertEqual(c_int(self.client(r'kCarryTag = ([^;]+);')), c_int(define(self.proto, 'VKMTL_CARRY_TAG')))
        self.assertEqual(c_int(self.client(r'kCarryStrideShift = (\w+)')),
                         c_int(define(self.proto, 'VKMTL_CARRY_STRIDE_SHIFT')))
        self.assertEqual(c_int(self.client(r'kCarryStrideMax = ([^;]+);')),
                         c_int(define(self.proto, 'VKMTL_CARRY_STRIDE_MAX')))
        self.assertEqual(c_int(self.client(r'kCarryOffsetMax = ([^;]+);')),
                         c_int(define(self.proto, 'VKMTL_CARRY_OFFSET_MAX')))
        self.assertEqual(c_int(self.client(r'kCarryScopeTag = ([^;]+);')),
                         c_int(define(self.proto, 'VKMTL_CARRY_SCOPE_TAG')))
        # the fields of the header, in order, on both sides
        fields = r'char magic\[16\];.*?uint32_t version;.*?uint32_t answered;.*?uint32_t carried;.*?uint32_t id;' \
                 r'.*?uint64_t workingSet;.*?uint32_t offers;.*?uint32_t pad;.*?uint64_t maxBuffer;'
        self.assertRegex(self.carry, re.compile(r'typedef struct \{\s*' + fields + r'.*?\} carry_header;', re.S))
        self.assertRegex(self.proto, re.compile(r'typedef struct \{\s*' + fields + r'.*?\} vkmtl_carry_header;', re.S))

    def test_tag_bits_do_not_overlap(self):
        tag = c_int(define(self.proto, 'VKMTL_CARRY_TAG'))
        shift = c_int(define(self.proto, 'VKMTL_CARRY_STRIDE_SHIFT'))
        smax = c_int(define(self.proto, 'VKMTL_CARRY_STRIDE_MAX'))
        omax = c_int(define(self.proto, 'VKMTL_CARRY_OFFSET_MAX'))
        self.assertEqual(omax + 1, 1 << shift, 'the offset fills the bits below the stride')
        self.assertEqual((smax << shift) & tag, 0, 'the stride reaches the tag bit')
        self.assertEqual(tag, 1 << 63)
        self.assertEqual((smax << shift) | omax | tag, (1 << 64) - 1)
        # a carried scope is none of Metal's (MTLBarrierScope bits 0-2) and fits the stream's 16 bits
        scope = c_int(define(self.proto, 'VKMTL_CARRY_SCOPE_TAG'))
        self.assertEqual(scope & 0x7, 0)
        self.assertLess(scope | 0xff, 1 << 16)

    def test_queue_barrier_constants_agree(self):
        for client, host in (('kCarryBufferLength', 'VKMTL_CARRY_BUFFER_LENGTH'), ('kQbarTag', 'VKMTL_CARRY_QBAR_TAG'),
                             ('kQbarBefore', 'VKMTL_CARRY_QBAR_BEFORE'), ('kQbarFillAt', 'VKMTL_CARRY_QBAR_FILL_AT'),
                             ('kQbarFillValue', 'VKMTL_CARRY_QBAR_FILL_VALUE')):
            self.assertEqual(c_int(self.client(r'\b%s = ([^;]+);' % client)), c_int(define(self.proto, host)), client)
        tag, before = c_int(define(self.proto, 'VKMTL_CARRY_QBAR_TAG')), c_int(define(self.proto, 'VKMTL_CARRY_QBAR_BEFORE'))
        mask, stages = c_int(define(self.proto, 'VKMTL_CARRY_QBAR_MASK')), c_int(define(self.proto, 'VKMTL_CARRY_QBAR_STAGES'))
        scope = c_int(define(self.proto, 'VKMTL_CARRY_SCOPE_TAG'))
        # both halves are tagged, fit the stream's 16 bits, and are never the dispatch type's tag (s & 0xff00 == tag)
        for s in (tag | stages, tag | before | stages, tag, tag | before):
            self.assertEqual(s & mask, tag)
            self.assertLess(s, 1 << 16)
            self.assertNotEqual(s & 0xff00, scope)
        self.assertNotEqual(scope & mask, tag)
        self.assertEqual(before & (mask | stages), 0)
        # the blit form's fill stays in the handshake's buffer, past its header
        at = c_int(define(self.proto, 'VKMTL_CARRY_QBAR_FILL_AT'))
        self.assertGreaterEqual(at, 40)
        self.assertLessEqual(at + stages + 1 + stages, c_int(define(self.proto, 'VKMTL_CARRY_BUFFER_LENGTH')))
        self.assertIn('newBufferWithLength:kCarryBufferLength', body({'c': self.carry}, 'carry_carried'))

    def test_queue_barrier_stages_pack_alike(self):
        # MTLStages in 10 bits: bits 0-4 and 26-30; anything else (MTLStageAll) is every stage
        host = body({'h': self.proto}, 'vkmtl_qbar_pack')
        client = body({'c': self.carry}, 'qbar_pack')
        for b in (host, client):
            self.assertIn('0x1full | 0x1full << 26', b)
            self.assertIn('(s & 0x1f) | ', b)
            self.assertIn('(s >> 26 & 0x1f) << 5', b)
        self.assertIn('return VKMTL_CARRY_QBAR_STAGES;', host)
        self.assertIn('return 0x3ff;', client)
        unpack = body({'h': self.proto}, 'vkmtl_qbar_unpack')
        self.assertIn('return 0x7fffffffffffffffull;', unpack)
        self.assertIn('(p >> 5 & 0x1f) << 26', unpack)

    def test_queue_barriers_are_hooked_on_every_encoder(self):
        added = body({'c': self.carry}, 'carry_added')
        for var, imp in (('rc', 're_qbar'), ('cc', 'ce_qbar'), ('bc', 'be_qbar')):
            self.assertRegex(added, r'\bput\(%s, "barrierAfterQueueStages:beforeStages:", \(IMP\)%s, NULL\)' % (var, imp))
        self.assertIn('objc_getClass("MTLSerializerBlitCommandEncoder")', added)
        self.assertIn('objc_getClass("MTLSerializerParallelRenderCommandEncoder")', added)
        # the parallel render encoder has no method to replace: it is added once its sub-encoder and end hooks are in
        self.assertRegex(added, r'put\(pc, "renderCommandEncoder", \(IMP\)pe_sub, \(IMP\*\)&orig_pe_sub\) &&\s*'
                                r'put\(pc, "endEncoding", \(IMP\)pe_end, \(IMP\*\)&orig_pe_end\)\)\s*'
                                r'class_addMethod\(pc, @selector\(barrierAfterQueueStages:beforeStages:\), \(IMP\)pe_qbar, "v32@0:8Q16Q24"\);')
        for f in ('re_qbar', 'ce_qbar', 'be_qbar', 'pe_qbar'):
            self.assertIn('qbar_carried(self, ', body({'c': self.carry}, f), f)
        ce = body({'c': self.carry}, 'ce_qbar')
        self.assertIn('(kQbarTag | qbar_pack(a))', ce)
        self.assertIn('(kQbarTag | kQbarBefore | qbar_pack(b))', ce)
        self.assertLess(ce.index('kQbarTag | qbar_pack(a)'), ce.index('kQbarBefore'), 'the after half goes first')
        # a render encoder's goes as the carrier fence's update (the deserializer drops render memory barriers)
        self.assertIn('fence_carry(self, kFenceQbar | qbar_pack(a) | qbar_pack(b) << 10, ', body({'c': self.carry}, 're_qbar'))
        self.assertIn('range:NSMakeRange(kQbarFillAt + qbar_pack(a), 1 + qbar_pack(b))', body({'c': self.carry}, 'be_qbar'))
        self.assertIn('value:kQbarFillValue', body({'c': self.carry}, 'be_qbar'))
        # the buffer a blit's fill names lives as long as the process
        handshake = body({'c': self.carry}, 'carry_carried')
        self.assertIn('if (bits & (CARRY_QUEUE_BARRIER | CARRY_SAMPLER | CARRY_FAILURES)) carry_buf = b;', handshake)
        # a parallel encoder's barrier reaches a render encoder of it: its next, or one made at its end
        self.assertIn('barrierAfterQueueStages:a beforeStages:b', body({'c': self.carry}, 'pe_sub'))
        end = body({'c': self.carry}, 'pe_end')
        self.assertLess(end.index('orig_pe_sub(self, @selector(renderCommandEncoder))'), end.index('[sub endEncoding]'))
        self.assertLess(end.index('[sub endEncoding]'), end.index('orig_pe_end(self, _cmd)'))

    def test_metalhostd_sends_queue_barriers_in_their_encoder(self):
        self.assertIn('if (gpu->queueBarrier) carried |= VKMTL_CARRY_QUEUE_BARRIER;', body({'h': self.host}, 'vkmtl_carry_answer'))
        self.assertIn('.queueBarrier = g_vk_qbar,', body({'v': self.vkmtl}, 'vk_carry_handshake'))
        self.assertIn('g_vk_qbar = (features & VKMTL_FEATURE_QUEUE_BARRIER) != 0;', self.vkmtl)
        # a compute memory barrier takes a tagged half before anything else
        self.assertRegex(self.vkmtl, r'- \(void\)memoryBarrierWithScope:\(MTLBarrierScope\)s \{\n'
                                     r'\tif \(\[self vkQueueBarrierHalf:s\]\) return;')
        self.assertRegex(self.vkmtl, r'->_carryBuf && value == VKMTL_CARRY_QBAR_FILL_VALUE')
        self.assertIn('[self vkEncode:VKMTL_C_QUEUE_BARRIER data:c size:sizeof(c)];', self.vkmtl)
        # a render encoder's goes in its pass's list (sent after VKMTL_C_RENDER_PASS), the others' in the command buffer
        self.assertIn('- (void)vkEncode:(uint32_t)kind data:(const void*)d size:(uint32_t)n { [self cmd:kind data:d size:n]; }',
                      self.vkmtl)
        self.assertIn('- (void)vkEncode:(uint32_t)kind data:(const void*)d size:(uint32_t)n { [_cb addCommand:kind data:d size:n]; }',
                      self.vkmtl)

    def test_render_barriers_go_as_carrier_fence_updates(self):
        for client, host in (('kFenceQbar', 'VKMTL_CARRY_FENCE_QBAR'), ('kFenceRbar', 'VKMTL_CARRY_FENCE_RBAR')):
            self.assertEqual(c_int(self.client(r'\b%s = ([^;]+);' % client)), c_int(define(self.proto, host)), client)
        mask = c_int(define(self.proto, 'VKMTL_CARRY_FENCE_MASK'))
        qbar, rbar = c_int(define(self.proto, 'VKMTL_CARRY_FENCE_QBAR')), c_int(define(self.proto, 'VKMTL_CARRY_FENCE_RBAR'))
        stages = c_int(define(self.proto, 'VKMTL_CARRY_QBAR_STAGES'))
        for tag in (qbar, rbar):
            self.assertEqual(tag & mask, tag)
            self.assertLess(tag, 1 << 32, 'the serializer writes 32 stage bits')
            self.assertNotEqual(0x1f & mask, tag, "Metal's render stages are never a carrier")
        self.assertNotEqual(qbar, rbar)
        self.assertEqual((stages | stages << 10) & mask, 0, 'both packed sets fit below the tag')
        self.assertEqual((0x1f | 0x1f << 5 | 7 << 10) & mask, 0, 'the scope and stages fit below the tag')
        added = body({'c': self.carry}, 'carry_added')
        for sel, imp, orig in (('memoryBarrierWithScope:afterStages:beforeStages:', 're_bar', 'orig_rbar'),
                               ('memoryBarrierWithResources:count:afterStages:beforeStages:', 're_bar_res', 'orig_rres')):
            self.assertRegex(added, r'\bput\(rc, "%s", \(IMP\)%s, \(IMP\*\)&%s\)' % (re.escape(sel), imp, orig), sel)
        carry = body({'c': self.carry}, 'rbar_carry')
        self.assertIn('CARRY_RENDER_BARRIER', carry)
        self.assertIn('kFenceRbar | (scope & 7) << 10 | (a & 0x1f) | (b & 0x1f) << 5', carry)
        self.assertIn('[(id<MTLRenderCommandEncoder>)e updateFence:f afterStages:(MTLRenderStages)stages];',
                      body({'c': self.carry}, 'fence_carry'))
        # metalhostd: answered where mtlvk takes the render barrier; decoded in the render encoder, sent in its pass
        self.assertIn('if (gpu->renderBarrier) carried |= VKMTL_CARRY_RENDER_BARRIER;', body({'h': self.host}, 'vkmtl_carry_answer'))
        self.assertIn('.renderBarrier = g_vk_re_barrier,', body({'v': self.vkmtl}, 'vk_carry_handshake'))
        render = self.vkmtl.split('@implementation VKMTLRenderCommandEncoder\n', 1)[1].split('\n@end', 1)[0]
        fence = render.split('- (void)updateFence:(id<MTLFence>)f afterStages:(MTLRenderStages)s {', 1)[1].split('\n}', 1)[0]
        self.assertIn('(v & VKMTL_CARRY_FENCE_MASK) == VKMTL_CARRY_FENCE_QBAR', fence)
        self.assertIn('(v & VKMTL_CARRY_FENCE_MASK) == VKMTL_CARRY_FENCE_RBAR', fence)
        self.assertIn('memoryBarrierWithScope:(MTLBarrierScope)(v >> 10 & 7) afterStages:(MTLRenderStages)(v & 0x1f)', fence)
        self.assertIn('[self cmd:VKMTL_C_RE_BARRIER data:&c size:sizeof(c)];', render)
        self.assertNotIn('addCommand:VKMTL_C_RE_BARRIER', self.vkmtl, 'a render barrier sent ahead of its pass')

    def test_vertex_amplification_goes_as_carrier_fence_updates(self):
        tags = [c_int(define(self.proto, 'VKMTL_CARRY_FENCE_' + n)) for n in ('QBAR', 'RBAR', 'AMPLIFY', 'AMPMAP')]
        mask = c_int(define(self.proto, 'VKMTL_CARRY_FENCE_MASK'))
        self.assertEqual(len(set(tags)), 4)
        for client, tag in (('kFenceAmplify', tags[2]), ('kFenceAmpmap', tags[3])):
            self.assertEqual(c_int(self.client(r'\b%s = ([^;]+);' % client)), tag, client)
            self.assertEqual(tag & mask, tag)
        self.assertEqual((1 << 17 | 31 << 12 | 4095) & mask, 0, 'a mapping fits below the tag')
        self.assertEqual(c_int(self.client(r'\bCARRY_AMPLIFY = (\d+)')), c_int(define(self.proto, 'VKMTL_CARRY_AMPLIFY')))
        self.assertIn('put(rc, "setVertexAmplificationCount:viewMappings:", (IMP)re_amplify, (IMP*)&orig_amp);',
                      body({'c': self.carry}, 'carry_added'))
        self.assertIn(' | VKMTL_CARRY_AMPLIFY | ', body({'h': self.host}, 'vkmtl_carry_answer'))
        self.assertIn('[self setVertexAmplificationCount:v & 0xff viewMappings:v & 0x100 ? _ampMap : NULL];', self.vkmtl)

    def test_a_parallel_encoders_later_encoders_say_so(self):
        names = ('QBAR', 'RBAR', 'AMPLIFY', 'AMPMAP', 'PARALLEL')
        tags = [c_int(define(self.proto, 'VKMTL_CARRY_FENCE_' + n)) for n in names]
        self.assertEqual(len(set(tags)), len(names))
        self.assertEqual(tags[-1] & c_int(define(self.proto, 'VKMTL_CARRY_FENCE_MASK')), tags[-1])
        self.assertEqual(c_int(self.client(r'\bkFenceParallel = ([^;]+);')), tags[-1])
        # the client: every encoder but the first of its parallel encoder, before anything else goes into it
        sub = body({'c': self.carry}, 'pe_sub')
        self.assertLess(sub.index('pe_goes_on(self, sub)'), sub.index('barrierAfterQueueStages:a beforeStages:b'))
        mark = body({'c': self.carry}, 'pe_goes_on')
        self.assertRegex(mark, r'if \(!objc_getAssociatedObject\(pe, &first_key\)\)\s*objc_setAssociatedObject\(pe, &first_key, @YES')
        self.assertRegex(mark, r'else if \(carry_carried\(carry_device\(sub\)\) & CARRY_PARALLEL\)\s*fence_carry\(sub, kFenceParallel, ')
        # the one made at its end for a barrier is one of them too, and so is the encoder of a resumed Metal 4 pass
        end = body({'c': self.carry}, 'pe_end')
        self.assertLess(end.index('orig_pe_sub(self, '), end.index('pe_goes_on(self, sub)'))
        self.assertLess(end.index('pe_goes_on(self, sub)'), end.index('barrierAfterQueueStages:a beforeStages:b'))
        self.assertIn('fence_carry(enc, kFenceParallel, ', body({'c': self.carry}, 'shim_pass_resumes'))
        mtl4 = (ROOT / 'host/simshim/compat/simshim_mtl4.m').read_text()
        self.assertIn('else if (o & MTL4RenderEncoderOptionResuming) shim_pass_resumes(r->enc);', mtl4)
        # metalhostd: such an encoder's results go on from those of its parallel encoder's encoders before it, if one had any
        self.assertIn(' | VKMTL_CARRY_PARALLEL | ', body({'h': self.host}, 'vkmtl_carry_answer'))
        render = self.vkmtl.split('@implementation VKMTLRenderCommandEncoder\n', 1)[1].split('\n@end', 1)[0]
        self.assertRegex(render, r'else if \(v == VKMTL_CARRY_FENCE_PARALLEL && !_goesOn\) \{\s*_goesOn = YES;\s*\[_cb vkEncoderGoesOn\];')
        end = render.split('- (void)endEncoding {', 1)[1].split('\n}', 1)[0]
        order = ['if (!_goesOn) _cb->_visBegun = NO;', 'if (_visSent) {', '_visType, _cb->_visBegun };', '_cb->_visBegun = YES;',
                 'addCommand:VKMTL_C_VISIBILITY_BUFFER']
        at = [end.index(s) for s in order]
        self.assertEqual(at, sorted(at))

    def test_sampler_bias_and_reduction_go_in_a_slot(self):
        n = {k: c_int(define(self.proto, 'VKMTL_CARRY_' + k)) for k in (
            'SAMPLER', 'SAMPLER_AT', 'SAMPLERS', 'SAMPLER_CLAIMED', 'SAMPLER_TAG', 'SAMPLER_MASK', 'IDS', 'BUFFER_LENGTH', 'QBAR_FILL_AT')}
        for client, host in ((r'\bCARRY_SAMPLER = (\d+)', 'SAMPLER'), (r'kSlotClaimed = (\d+) ', 'SAMPLER_CLAIMED'), (r'kSamplerAt = (\d+);', 'SAMPLER_AT'),
                             (r'kSamplers = (\d+) ', 'SAMPLERS'), (r'kSamplerTag = (\w+);', 'SAMPLER_TAG'),
                             (r'kSamplerMask = (\w+);', 'SAMPLER_MASK')):
            self.assertEqual(c_int(self.client(client)), n[host], host)
        self.assertGreaterEqual(n['SAMPLER_AT'], n['QBAR_FILL_AT'] + 0x3ff + 0x400, 'a queue barrier fill reaches the slots')
        self.assertLessEqual(n['SAMPLER_AT'] + 16 * n['SAMPLERS'], n['BUFFER_LENGTH'])
        self.assertLessEqual(n['SAMPLERS'], 128)
        last = n['SAMPLER_TAG'] | (n['IDS'] - 1) << 7 | 127
        self.assertEqual(last & n['SAMPLER_MASK'], n['SAMPLER_TAG'])
        self.assertLess(last, 0x7f7fffff, 'a finite float below FLT_MAX, the default lodMaxClamp')
        fields = r'uint32_t filled;.*?uint32_t reductionMode;\s*float lodBias, lodMaxClamp;\s*\} vkmtl_carry_sampler;'
        self.assertRegex(re.sub(r'//.*', '', self.proto), re.compile(fields, re.S))
        self.assertIn('typedef struct { uint32_t filled, reductionMode; float lodBias, lodMaxClamp; } carry_sampler;', self.carry)
        self.assertIn('CARRY_SAMPLER | CARRY_FAILURES)) carry_buf = b;', body({'c': self.carry}, 'carry_carried'))
        dealloc = self.vkmtl.split('@implementation VKMTLBuffer\n', 1)[1].split('- (void)dealloc {', 1)[1].split('\n}', 1)[0]
        self.assertLess(dealloc.index('if (_carryBuf) vkmtl_carry_drop(&g_carry, self);'), dealloc.index('munmap(_contents'))
        self.assertLess(dealloc.index('vkmtl_carry_drop('), dealloc.index('_deallocator(_contents'))

    def test_queue_barrier_wire_numbers_agree_with_mtlvk(self):
        proto = (MTLVK / 'proto.rs').read_text()
        rs = lambda name: c_int(re.search(r'pub const %s: u32 = (\w+);' % name, proto).group(1))  # noqa: E731
        self.assertEqual(rs('C_QUEUE_BARRIER'), int(re.search(r'VKMTL_C_QUEUE_BARRIER = (\d+),', self.proto).group(1)))
        self.assertEqual(rs('FEATURE_QUEUE_BARRIER'), c_int(define(self.proto, 'VKMTL_FEATURE_QUEUE_BARRIER')))
        self.assertEqual((rs('C_QUEUE_BARRIER'), rs('FEATURE_QUEUE_BARRIER')), (100, 0x2000))
        others = [c_int(v) for k, v in re.findall(r'pub const (FEATURE_\w+): u32 = (\w+);', proto) if k != 'FEATURE_QUEUE_BARRIER']
        self.assertNotIn(0x2000, others)
        commands = [int(v) for k, v in re.findall(r'pub const (C_\w+): u32 = (\d+);', proto) if k != 'C_QUEUE_BARRIER']
        self.assertNotIn(100, commands)
        conn = (MTLVK / 'conn.rs').read_text()
        self.assertIn('| FEATURE_QUEUE_BARRIER', conn)
        self.assertRegex(conn, r'C_QUEUE_BARRIER => \{')

    def test_every_stride_setter_and_the_init_are_hooked(self):
        added = body({'c': self.carry}, 'carry_added')
        self.assertIn('objc_getClass("MTLSerializerRenderCommandEncoder")', added)
        self.assertIn('objc_getClass("MTLSerializerComputeCommandEncoder")', added)
        for sel in RENDER:
            self.assertRegex(added, r'\bput\(rc, "%s", \(IMP\)\w+, NULL\)' % re.escape(sel), sel)
        for sel in COMPUTE:
            self.assertRegex(added, r'\bput\(cc, "%s", \(IMP\)\w+, NULL\)' % re.escape(sel), sel)
        self.assertRegex(added, r'\bput\(cc, "initWithCommandBuffer:descriptor:serializer:", \(IMP\)ce_init')
        self.assertRegex(added, r'__atomic_exchange_n\(&done, ', 'carry_added can install twice')

    def test_the_device_says_it_fetches_dynamic_strides_once_carried(self):
        # Metal's pipeline descriptor validation refuses MTLBufferLayoutStrideDynamic unless the device says YES
        added = body({'c': self.carry}, 'carry_added')
        self.assertIn('objc_getClass("MTLSimDevice")', added)
        self.assertRegex(added, r'\bput\(dc, "supportsDynamicAttributeStride", \(IMP\)dev_dyn_stride')
        answer = body({'c': self.carry}, 'dev_dyn_stride')
        self.assertIn('carry_carried(self) & CARRY_STRIDE', answer)
        self.assertIn('orig_dyn_stride(self, _cmd)', answer)
        # the handshake makes a buffer of the device: what the device calls meanwhile on that thread is not carried
        handshake = body({'c': self.carry}, 'carry_carried')
        self.assertIn('carry_asking', handshake.split('pthread_mutex_lock')[0])

    def test_the_concurrent_carrier_is_a_tagged_barrier(self):
        init = body({'c': self.carry}, 'ce_init')
        self.assertIn('MTLDispatchTypeConcurrent', init)
        self.assertIn('CARRY_DISPATCH_TYPE', init)
        self.assertRegex(init, r'memoryBarrierWithScope:\(MTLBarrierScope\)\(kCarryScopeTag \| MTLDispatchTypeConcurrent\)')

    def test_metalhostd_answers_and_decodes(self):
        self.assertRegex(self.vkmtl, r'- \(uint64_t\)gpuAddress\s*\{[^}]*\bvk_carry_handshake\(self\);')
        self.assertIn('vkmtl_carry_answer(&g_carry, b, b->_contents, b->_length, t_client, &gpu, &b->_carryBuf)',
                      body({'v': self.vkmtl}, 'vk_carry_handshake'))
        self.assertEqual(len(re.findall(r'_carryBuf\s*=[^=]', self.vkmtl)), 0, 'only the handshake says which buffer asked')
        # what vkmtl_carry_test.c cannot see: the app's words are read in one place
        answer = body({'h': self.host}, 'vkmtl_carry_answer')
        self.assertEqual(answer.count('vkmtl_copy_in(&h, contents, sizeof h);'), 1)
        self.assertEqual(re.findall(r'\bto->(\w+) = |&to->(\w+), 1', answer),
                         [('carried', ''), ('id', ''), ('workingSet', ''), ('maxBuffer', ''), ('offers', ''), ('', 'answered')])
        self.assertEqual(answer.count('to->'), 6, 'the header is written, not read')
        # the carried dispatch type rewrites the encoder's VKMTL_C_CS_BEGIN payload, past {u32 kind, u32 size}
        self.assertIn('_beginAt = [_cb vkCommandsLength];', self.vkmtl)
        self.assertIn('[_cb vkPatchCommandsAt:_beginAt + 8 data:&v size:4]', self.vkmtl)
        self.assertRegex(self.vkmtl, r'wb_u32\(&_cmds, kind\); wb_u32\(&_cmds, n\); wb_put\(&_cmds, d, n\);')
        # a tagged offset becomes the stride form at each bind that the deserializer calls
        self.assertGreaterEqual(self.vkmtl.count('if (vk_carried_stride(&o, &s))'), 4)
        for sel in ('setBuffer:b offset:o attributeStride:s atIndex:i', 'setBufferOffset:o attributeStride:s atIndex:i',
                    'setVertexBuffer:b offset:o attributeStride:s atIndex:i',
                    'setVertexBufferOffset:o attributeStride:s atIndex:i'):
            self.assertIn('[self %s];' % sel, self.vkmtl, sel)

    def test_built_with_arc_and_linked(self):
        # with ARC, as apicov reads every source; the init hook passes its receiver and result as plain pointers
        build = BUILD.read_text()
        self.assertRegex(build, r'simshim_link\.m simshim_carry\.m ')
        self.assertIn('cc -fobjc-arc -c -o carry.o simshim_carry.m', build)
        init = body({'c': self.carry}, 'ce_init')
        self.assertIn('void* made = orig_ce_init(self, _cmd, cb, desc, ser);', init)
        self.assertIn('return made;', init)
        self.assertRegex(build, r'-o libsimshim\.dylib [^"]*\bcarry\.o\b')
        self.assertIn('#error', self.carry.split('__has_feature(objc_arc)', 1)[1].split('#endif', 1)[0])

    def test_retried_after_dlopen(self):
        src = sources()
        self.assertIn('_dyld_register_func_for_add_image(carry_added)', body(src, 'shim_carry_setup'))
        self.assertIn('carry_added(', body(src, 'shim_carry_load'))
        self.assertRegex(after_dlopen(src), r'\bcarry_added\s*\(')
        self.assertIn('X86SIM_CARRY', body(src, 'shim_carry_setup'))

    def test_failure_records_agree(self):
        for client, host in (('kFailureAt', 'VKMTL_CARRY_FAILURE_AT'), ('kFailures', 'VKMTL_CARRY_FAILURE_SLOTS'),
                             ('kNoEncoder', 'VKMTL_CARRY_NO_ENCODER')):
            self.assertEqual(c_int(self.client(r'%s = (\w+)' % client)), c_int(define(self.proto, host)), client)

        def fields(text, name):
            m = re.search(r'typedef struct \{([^}]*)\} %s;' % name, text)
            self.assertIsNotNone(m, name)
            out = []
            for line in re.sub(r'//.*', '', m.group(1)).split(';'):
                if line.strip():
                    kind, names = line.strip().split(None, 1)
                    out += [(kind, n.strip()) for n in names.split(',')]
            return out
        self.assertEqual(fields(self.carry, 'carry_failure'), fields(self.proto, 'vkmtl_carry_failure'))
        self.assertEqual(fields((VKMTL.parent / 'vkmtl_failtime.h').read_text(), 'vkmtl_failtime_record'), fields(self.proto, 'vkmtl_carry_failure')[:3])
        size = {'uint64_t': 8, 'uint32_t': 4, 'char': 1}
        total = sum(size[k] * int((re.search(r'\[(\d+)\]', n) or [0, 1])[1]) for k, n in fields(self.carry, 'carry_failure'))
        self.assertEqual(total, 512)
        at, slots, length = (c_int(define(self.proto, 'VKMTL_CARRY_' + n)) for n in ('FAILURE_AT', 'FAILURE_SLOTS', 'BUFFER_LENGTH'))
        self.assertEqual(at + slots * total, length)

    def test_a_failure_is_told_before_the_command_buffer_completes(self):
        done = self.vkmtl[self.vkmtl.index('- (void)finishWithStatus:'):]
        done = done[:done.index('\n}\n')]
        self.assertLess(done.index('vk_carry_failure_tell('), done.index('_status = st;'))
        self.assertIn('if (!vkmtl_client_gone(_queue->_order.client)) vk_carry_failure_tell(_queue->_order.client, ', done,
                      'of an app that is gone nobody asks')
        self.assertLess(done.index('vk_carry_failure_tell('), done.index('for (MTLCommandBufferHandler h in done)'))
        # a record in the making reads as none: 0 first, its number last
        tell, told = body({'v': self.vkmtl}, 'vk_carry_failure_tell'), body({'h': self.host}, 'vkmtl_carry_tell')
        self.assertLess(told.index('__atomic_store_n(&to->seq, 0,'), told.index('memcpy(&to->start'))
        self.assertLess(told.index('memcpy(&to->start'), told.index('__atomic_store_n(&to->seq, seq,'))
        # metalhostd says that it writes them, without which no client looks for one
        self.assertIn('if (id && length >= VKMTL_CARRY_BUFFER_LENGTH) carried |= VKMTL_CARRY_FAILURES;',
                      body({'h': self.host}, 'vkmtl_carry_answer'))
        # an app is told of its own and of no other's (vkmtl_carry_test.c)
        self.assertLess(tell.index('if (!client) {'), tell.index('memcpy(f.text, why, n);'))
        self.assertRegex(tell, r'if \(vkmtl_carry_tell\(&g_carry, client, &f, &asked\)\) return;[^}]*VKLOG\("pid %d is not told why ',
                         'a record that reaches nobody is said')
        # the client has the times in mach ticks: 24 MHz on a Mac, where a record in ns is never found
        self.assertIn('.start = vkmtl_failtime_ticks(start, rate), .end = vkmtl_failtime_ticks(end, rate)', tell)
        self.assertIn('vkmtl_failtime_rate(tb.numer, tb.denom)', body({'v': self.vkmtl}, 'vk_tick_rate'))
        self.assertIn('vkmtl_failtime_apart(&last, vk_tick_rate(), t0, t1)', body({'v': self.vkmtl}, 'vk_failed_apart'))
        find = body({'c': self.carry}, 'failure_find')
        self.assertIn('vkmtl_failtime_find((const char*)[carry_buf contents] + kFailureAt, kFailures, sizeof *f, start, end, f)', find)
        for side in (tell, body({'c': self.carry}, 'failure_find'), body({'c': self.carry}, 'cb_done')):
            self.assertNotRegex(side, r'1e9|1000000000')
        self.assertEqual(len(re.findall(r' vkmtl_failtime\.h vkmtl_fault\.h ', BUILD.read_text())), 2, 'both builds take the headers along')
        # work that a flush waits for is not the command's that comes after it (failed.rs has the test of what it is then)
        def in_order(file, function, *order):
            text = (MTLVK / file).read_text().split('fn %s(' % function, 1)[1].split('\n    }\n', 1)[0]
            for s in order:
                self.assertIn(s, text, function)
            at = [text.index(s) for s in order]
            self.assertEqual(at, sorted(at), function)
        in_order('conn/icbgpu.rs', 'icb_flush', 'std::mem::replace(&mut self.at_command, failed::NO_COMMAND)', 'work.commit()',
                 'self.part_ended(&work, invalid_at)?;', 'self.at_command = at;')
        in_order('conn/icbgpu.rs', 'part_ended', 'return Ok(());', 'failed::on_gpu(work.error(), invalid_at)',
                 '(self.failed_code, self.at_command) = (code, command);', 'Err(')
        # nor where the flush was not waited for and the command buffer goes on later (conn/hold.rs)
        in_order('conn/hold.rs', 'go_on', '(self.at_command, self.failed_code, self.given_up) = (failed::NO_COMMAND, ',
                 'self.part_ended(&part.work, recording.invalid_at)', 'self.record(')
        in_order('conn.rs', 'record', 'for n in next..count {', 'self.at_command = n;', 'self.icb_flush(', 'next: n, count', 'self.hold(')
        # an encoder that goes on is its predecessor again, open for the commands that come
        goes_on = self.vkmtl.split('- (void)vkEncoderGoesOn {', 1)[1].split('\n}', 1)[0]
        self.assertRegex(goes_on, r'_nencs--;\s*_encs\[_nencs - 1\]\.end = VK_NO_COMMAND;')
        # every encoder's begin has its end
        self.assertEqual(self.vkmtl.count('vkEncoderBegins];'), 4)
        self.assertEqual(self.vkmtl.count('vkEncoderEnds];'), 4)

    def test_the_encoder_at_fault_is_vkmtl_faults(self):
        # what the header decides vkmtl_fault_test.c runs; here, that both sides ask it, and at every place
        raised, seg = body({'v': self.vkmtl}, 'vk_raised'), body({'v': self.vkmtl}, 'vk_segments')
        self.assertIn('if (t_replayed) vkmtl_fault_raised(&t_raised, (const void*)e, [t_replayed vkOpenEncoder]);', raised)
        self.assertIn('e = g_raised_next(e);', raised, "CoreFoundation's own is called too")
        self.assertIn('in:vkmtl_fault_caught(&t_raised, (const void*)e)];', seg)
        self.assertLess(seg.index('vkmtl_fault_forget(&t_raised);'), seg.index('g_segments(self'))
        self.assertLess(seg.index('cb->_cut = YES;'), seg.index('[cb vkRefuse:'))
        self.assertEqual(self.vkmtl.count('_cut = '), 1, 'nothing else ends a replay')
        self.assertRegex(self.vkmtl, r'vk_carry_failure_tell\(_queue->_order\.client, t0, t1, code, in,\s*vkmtl_fault_count\(_nencs, _cut\), why\);')
        # an exception that is swallowed within a replay is forgotten
        for name in ('vk_xi_obj', 'vk_nil_set'):
            catch = body({'v': self.vkmtl}, name).split('@catch', 1)[1]
            self.assertIn('vkmtl_fault_forget(&t_raised);', catch, name)
        self.assertEqual(self.vkmtl.count('@catch'), 4, 'a new one: does the replay go on after it?')
        self.assertIn('vkmtl_fault_pick(v[0], v[1], (uint32_t)[infos count])', body({'c': self.carry}, 'cb_infos'))
        self.assertLess(seg.index('t_replayed = cb;'), seg.index('g_segments(self'))
        self.assertEqual(seg.count('t_replayed = outer;'), 2, 'on both ways out')
        self.assertIn('g_raised_next = objc_setExceptionPreprocessor(vk_raised);', body({'v': self.vkmtl}, 'vk_segments_hook'))
        self.assertEqual(self.vkmtl.count('objc_setExceptionPreprocessor('), 1)
        self.assertIn('- (void)vkRefuse:(const char*)why { [self vkRefuse:why in:[self vkOpenEncoder]]; }', self.vkmtl)

    @unittest.skipUnless(shutil.which('cc'), 'no host C compiler')
    def test_what_both_sides_work_out_alike(self):
        """an app finds its own record at every clock rate, and the encoder at fault is the one an exception was raised in"""
        for name in ('vkmtl_failtime_test', 'vkmtl_fault_test', 'vkmtl_carry_test', 'vkmtl_sparse_shim_test'):
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                subprocess.run(['cc', '-std=gnu11', '-O1', '-g', '-Wall', '-Werror', '-fsanitize=address,undefined', '-o', d + '/test',
                                VKMTL.parent / (name + '.c'), '-lpthread'], check=True)
                r = subprocess.run([d + '/test'], capture_output=True, text=True, timeout=60)
                passed = 'vkmtl_sparse_shim: all passed\n' if 'sparse' in name else name + ': PASS\n'
                self.assertEqual((r.returncode, r.stdout), (0, passed), r.stderr)


if __name__ == '__main__':
    unittest.main()

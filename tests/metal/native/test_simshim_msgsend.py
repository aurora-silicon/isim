"""Variadic calls through a fixed signature, in the host shims, the on-Mac compiler's shims (build/) and the
test clients the kits carry. On arm64 (Apple's
ABI) a variadic function reads its variable arguments from the stack while a call through a non-variadic prototype
passes them in registers, and the reverse: either way the callee reads garbage (x86-64 passes both in registers, which
hides it on the x86 loop). -[MTLSimCommandBuffer error] built its NSError's userInfo with dictionaryWithObjectsAndKeys:
through a cast objc_msgSend and a user app died with SIGSEGV on the first failed command buffer it asked about.

Each rule names the form it fails:
- a variadic Objective-C method named as a selector (@selector, sel_registerName, sel_getUid, SEL_,
  NSSelectorFromString): it can only be sent through a cast objc_msgSend, which is right only when the cast's
  prototype ends in "..." (counted forms such as dictionaryWithObjects:forKeys:count: take no variable arguments);
- a variadic C function cast to a function pointer type, or looked up with dlsym;
- an interposed variadic C function (DYLD_INTERPOSE / INTERPOSE) whose replacement is not variadic: open's mode,
  fcntl's and ioctl's argument arrive on the stack;
- objc_msgSend declared with "...": an uncast call then passes every argument on the stack."""
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
DIRS = ('build', 'host', 'tests/metal')
SUFFIXES = ('.m', '.c', '.h', '.mm')
VARIADIC_METHODS = {
    'stringWithFormat:', 'initWithFormat:', 'initWithFormat:locale:', 'localizedStringWithFormat:',
    'stringByAppendingFormat:', 'appendFormat:', 'arrayWithObjects:', 'initWithObjects:', 'setWithObjects:',
    'orderedSetWithObjects:', 'dictionaryWithObjectsAndKeys:', 'initWithObjectsAndKeys:', 'predicateWithFormat:',
    'expressionWithFormat:', 'raise:format:', 'handleFailureInMethod:object:file:lineNumber:description:',
    'handleFailureInFunction:file:lineNumber:description:', 'deferredLocalizedIntentsStringWithFormat:',
    'stringWithValidatedFormat:validFormatSpecifiers:error:', 'initWithValidatedFormat:validFormatSpecifiers:error:'}
VARIADIC_C = {
    'printf', 'fprintf', 'sprintf', 'snprintf', 'asprintf', 'dprintf', 'scanf', 'sscanf', 'fscanf', 'syslog', 'asl_log',
    'NSLog', 'CFStringCreateWithFormat', 'CFStringAppendFormat', 'open', 'openat', 'open_dprotected_np',
    'openat_dprotected_np', 'guarded_open_np', 'fcntl', 'ioctl', 'execl', 'execle', 'execlp', 'sem_open', 'shm_open',
    'mq_open', 'syscall', 'semctl', 'ulimit'}
SEL = re.compile(r'@selector\(\s*([\w:]+)\s*\)|(?:sel_registerName|sel_getUid|SEL_)\(\s*"([\w:]+)"\s*\)'
                 r'|NSSelectorFromString\(\s*@"([\w:]+)"\s*\)')
CAST = re.compile(r'\(\s*\*\s*\)\s*\(([^()]*)\)')                     # a function pointer type: (*)(params)
C_CAST = re.compile(r'\(\s*\*\s*\)\s*\(([^()]*)\)\s*\)\s*&?\s*(\w+)\b')  # (ret (*)(params)) name
DLSYM = re.compile(r'dlsym\s*\([^;]*?"_?(\w+)"')
INTERPOSE = re.compile(r'\b(?:DYLD_)?INTERPOSE\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)')
MSGSEND_PROTO = re.compile(r'\bobjc_msgSend\w*\s*\([^;{)]*\.\.\.\s*\)\s*;')


def statement(text, at):
    """the statement around offset `at`: from the previous ; { or } to the next ;"""
    start = max(text.rfind(c, 0, at) for c in ';{}') + 1
    end = text.find(';', at)
    return text[start:end if end >= 0 else len(text)]


def line_of(text, at):
    return text.count('\n', 0, at) + 1


def violations(text):
    """(line, what) of each variadic call through a fixed signature in one source text"""
    out = []
    for m in SEL.finditer(text):
        name = m.group(1) or m.group(2) or m.group(3)
        if name not in VARIADIC_METHODS:
            continue
        protos = CAST.findall(statement(text, m.start()))
        if not protos or not all(p.rstrip().endswith('...') for p in protos):
            out.append((line_of(text, m.start()), f'variadic method {name} named as a selector'))
    for m in C_CAST.finditer(text):
        if m.group(2) in VARIADIC_C and not m.group(1).rstrip().endswith('...'):
            out.append((line_of(text, m.start()), f'variadic {m.group(2)} cast to a fixed prototype'))
    for m in DLSYM.finditer(text):
        if m.group(1) in VARIADIC_C:
            out.append((line_of(text, m.start()), f'variadic {m.group(1)} looked up with dlsym'))
    for m in INTERPOSE.finditer(text):
        repl, name = m.groups()
        if name not in VARIADIC_C:
            continue
        d = re.search(r'\b' + re.escape(repl) + r'\s*\(([^()]*)\)\s*\{', text)
        if not d or not d.group(1).rstrip().endswith('...'):
            out.append((line_of(text, m.start()), f'{repl} replaces variadic {name} without "..."'))
    for m in MSGSEND_PROTO.finditer(text):
        out.append((line_of(text, m.start()), 'objc_msgSend declared variadic'))
    return out


class VariadicCallTest(unittest.TestCase):
    def test_finds_each_bad_form(self):
        cases = [
            ('id i = ((id(*)(id, SEL, id, id, id, id, id))objc_msgSend)(CLS(NSDictionary), '
             '@selector(dictionaryWithObjectsAndKeys:), why,\n\t@"k", e, @"u", nil);\n', 'dictionaryWithObjectsAndKeys:'),
            ('x = MSG(id, id, SEL, id)(c, SEL_("stringWithFormat:"), f);', 'stringWithFormat:'),
            ('static SEL fmt;\nvoid f(void) { fmt = sel_registerName("appendFormat:"); }', 'appendFormat:'),
            ('int r = ((int (*)(int, int, int))fcntl)(fd, F_SETFL, 0);', 'fcntl cast'),
            ('void* p = dlsym(RTLD_NEXT, "open");', 'open looked up'),
            ('static int d_open(const char* p, int f, int m) { return 0; }\nDYLD_INTERPOSE(d_open, open)', 'd_open replaces'),
            ('id objc_msgSend(id self, SEL op, ...);', 'objc_msgSend declared'),
        ]
        for text, what in cases:
            with self.subTest(what=what):
                v = violations(text)
                self.assertEqual(len(v), 1, v)
                self.assertIn(what.split()[0], v[0][1])

    def test_counted_variadic_and_direct_forms_pass(self):
        ok = ('id i = ((id(*)(id, SEL, const id*, const id*, NSUInteger))objc_msgSend)(CLS(NSDictionary),\n'
              '\t@selector(dictionaryWithObjects:forKeys:count:), objs, keys, (NSUInteger)2);\n'
              'NSString* s = [NSString stringWithFormat:@"%d", 1];\n'
              'id t = ((id(*)(id, SEL, id, ...))objc_msgSend)(c, @selector(stringWithFormat:), f, 1);\n'
              'MSG(id, id, SEL, const id*, unsigned long)(a, SEL_("arrayWithObjects:count:"), v, n);\n'
              'x = MSG(id, id, SEL, int, id, id, id)(o, SEL_("initWithFormat:type:identifier:payload:"), 1, t, i, p);\n'
              'static int d_open(const char* p, int f, ...) { return 0; }\nDYLD_INTERPOSE(d_open, open)\n'
              'static int d_mkdir(const char* p, mode_t m) { return 0; }\nDYLD_INTERPOSE(d_mkdir, mkdir)\n'
              'int (*fp)(const char*, ...) = (int (*)(const char*, ...))printf;\n')
        self.assertEqual(violations(ok), [])

    def test_no_variadic_call_through_a_fixed_signature(self):
        files = [p for d in DIRS for p in sorted((ROOT / d).rglob('*')) if p.suffix in SUFFIXES and p.is_file()]
        self.assertGreater(len(files), 50)
        bad = ['%s:%d %s' % (p.relative_to(ROOT), line, what) for p in files
               for line, what in violations(p.read_text(errors='replace'))]
        self.assertEqual(bad, [], 'variadic calls through a fixed signature (wrong on arm64)')


if __name__ == '__main__':
    unittest.main()

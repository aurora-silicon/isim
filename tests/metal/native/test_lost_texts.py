"""build/lost_texts.py: a check whose message is missing in the finished program fails the build. The slip that it is here
for, as metalhostd had it, is compiled below where there is a host compiler."""
import importlib.util
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("lost_texts", ROOT / "build/lost_texts.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

SLIP = r'''
#include <stdio.h>
#include <stdlib.h>
typedef struct { long pad[5]; const int* table; } state;
__attribute__((noinline)) static state* find(int token) { static const int t[2] = { 1, 2 }; static state s = { .table = t }; return token == 7 ? &s : NULL; }
int main(int argc, char** argv)
{
	const char* why = NULL;
	state* pso = NULL;
	if (argc != 3) why = "a malformed table record";
	else if (!(pso = find(atoi(argv[1])))) why = "its pipeline state is gone";
	const int* table = READ;
	int sum = 0;
	for (int i = 0; !why && i < atoi(argv[2]); i++) sum += table[i];
	printf("%s %d\n", why ? why : "a table of the sum", sum);
	return why != NULL;
}
'''


def found(program, preprocessed):
    return [text for _, _, text in tool.lost(program, preprocessed)]


class LostTexts(unittest.TestCase):
    def test_what_is_missing(self):
        source = '# 1 "a.m"\nif (!p) say("first message");\nif (!q) say("second one");\n'
        self.assertEqual(found(b"..first message\0second one\0", source), [])
        self.assertEqual(tool.lost(b"..first message\0", source), [("a.m", 2, "second one")])

    def test_as_the_compiler_reads_them(self):
        for source, text in (('x("one text in " "two parts")', b"one text in two parts"), ('x("one text in "\n@"two parts")', b"one text in two parts"),
                             (r'x("tab\there \x41\101\u00e9")', "tab\there AA\u00e9".encode()), (r'x("a line of it\n")', b"a line of it"),
                             ('x(@"nicht ASCII \u00fc")', "nicht ASCII \u00fc".encode("utf-16-le")), (r'x("magic wo\0\0\1")', b"magic wo\0\0\1"),
                             (r'''x('"', "after a quote")''', b"after a quote")):
            with self.subTest(source):
                self.assertEqual(found(b"\0" + text + b"\0", source), [])
                self.assertEqual(len(found(b"\0", source)), 1)

    def test_what_no_program_has(self):
        for source in ('# 1 "/sdk/x.h" 1 3\nx("of a system header");\n',
                       '# 1 "../ours.h" 1\nx("of a function that this program does not use");\n', '__builtin_nanf("0x7fc00000")', '_Static_assert(sizeof(x) == (4), "it is four bytes");',
                       '__attribute__((section("__DATA,__interpose"))) int x;', '__asm__ volatile ("svc #0xfffe" : : (x) : "memory");',
                       '#pragma clang diagnostic ignored "-Wdeprecated-declarations"', 'x("short")'):
            with self.subTest(source):
                self.assertEqual(found(b"", source), [])
        self.assertEqual(found(b"", '_Static_assert(1, "it is four bytes"); x("what follows it");'), ["what follows it"])
        self.assertEqual(found(b"", '# 1 "/sdk/x.h" 1 3\nx("of a system header");\n# 9 "a.m" 2\nx("and one of ours");'), ["and one of ours"])

    def test_a_source_with_no_texts_is_no_pass(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d, "p")
            p.write_bytes(b"x")
            self.assertEqual(subprocess.run(["python3", ROOT / "build/lost_texts.py", p, p], capture_output=True).returncode, 1)

    @unittest.skipUnless(shutil.which("clang"), "no clang")
    def test_the_slip_it_is_here_for(self):
        for read, slip in (("pso->table", True), ("why ? NULL : pso->table", False)):
            with self.subTest(read), tempfile.TemporaryDirectory() as d:
                pathlib.Path(d, "slip.c").write_text(SLIP)
                cc = ["clang", "-O1", "-w", "-DREAD=" + read, "slip.c", "-o"]
                subprocess.run([*cc, "slip"], cwd=d, check=True)
                subprocess.run([*cc, "slip.i", "-E"], cwd=d, check=True)
                r = subprocess.run(["python3", ROOT / "build/lost_texts.py", "slip", "slip.i"], cwd=d, capture_output=True, text=True)
                # how many of the two checks go is the compiler's business
                self.assertEqual((r.returncode, "slip.c:" in r.stderr), (int(slip), slip), r.stderr)

    def test_the_build_runs_it(self):
        build = (ROOT / "build/mac-build-arm64-shims.sh").read_text()
        for name, program in (("metalhostd", "metalhostd"), ("simshim", "libsimshim.dylib")):
            target = build.split(f"\n{name})\n", 1)[1].split("\" ;;\n", 1)[0]
            self.assertIn(f"python3 $X/build/lost_texts.py {program} *.i", target)


if __name__ == "__main__":
    unittest.main()

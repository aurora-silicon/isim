"""metalhostd has an app's pipelines made side by side (host/metalhostd/metalhostd.m, pipeline_on_worker): which messages it
hands to a worker queue, run here against a stand-in dictionary, and how many at once (vkmtl_places.h). That they
then overlap shows on a phone: touchlat -pipelines N, and touchlat -stress crowd N with more of them than a process has
worker threads (tests/metal/native/touchlat)."""
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

HOST = pathlib.Path(__file__).resolve().parents[3] / "host/metalhostd"
SRC = HOST / "metalhostd.m"
# A message, and what it holds: an object is freed with its last reference, and data then calls its block.
STAND_IN = """
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vkmtl_places.h"
void* _NSConcreteGlobalBlock[32];
typedef struct object { int refs; uint64_t type; const void* command; size_t n; struct object* holds; void (^freed)(void); } *xpc_object_t, *dispatch_data_t;
static xpc_object_t new_object(struct object o) {
	xpc_object_t x = malloc(sizeof o);
	*x = o;
	x->refs = 1;
	return x;
}
static xpc_object_t retain(xpc_object_t x) { x->refs++; return x; }
static void xpc_release(xpc_object_t x) {
	if (--x->refs) return;
	if (x->holds) xpc_release(x->holds);
	if (x->freed) x->freed();
	free(x);
}
static void dispatch_release(dispatch_data_t x) { xpc_release(x); }
static dispatch_data_t dispatch_data_create(const void* p, size_t n, void* queue, void (^freed)(void)) {
	if (!p || !n || queue) puts("empty data is freed at once");
	return new_object((struct object) { .freed = freed });
}
static xpc_object_t xpc_data_create_with_dispatch_data(dispatch_data_t d) { return new_object((struct object) { .holds = retain(d) }); }
static void xpc_dictionary_set_value(xpc_object_t e, const char* k, xpc_object_t v) {
	if (!strcmp(k, "command") || e->holds) puts("a value of the message is lost");
	e->holds = retain(v);
}
static uint64_t xpc_dictionary_get_uint64(xpc_object_t e, const char* k) { return strcmp(k, "messageType") ? 0 : e->type; }
static const void* xpc_dictionary_get_data(xpc_object_t e, const char* k, size_t* n) {
	if (strcmp(k, "command") || !e->command) return NULL;
	*n = e->n;
	return e->command;
}
static void xpc_dictionary_set_uint64(xpc_object_t e, const char* k, uint64_t v) { if (!strcmp(k, "messageType")) e->type = v; }
static int g_server_async;
"""
MAIN = """
static uint64_t after(uint64_t type, const void* command, size_t n) {
	xpc_object_t e = new_object((struct object) { .type = type, .command = command, .n = n });
	pipeline_on_worker(e);
	const uint64_t now = e->type;
	if (e->command != command || e->n != n) puts("the command changed");
	if (e->refs != 1) puts("the message is kept");
	if (g_places.taken != (now != type)) puts("a place exactly for a request that got the other number");
	xpc_release(e);  // the server is done with it, or never began
	if (g_places.taken) puts("the message is gone and its place is not back");
	return now;
}
int main(int argc, char** argv) {
	g_server_async = argc < 2;
	for (uint32_t op = 0; op < 64; op++) {
		_Alignas(8) uint32_t command[8] = { op, 7 };
		printf("%u:%d ", op, (int) after(12, command, sizeof command));
	}
	uint32_t render = 14;
	printf("| %d %d %d |", (int) after(12, &render, 3), (int) after(12, NULL, 0), (int) after(12, &render, 4));
	for (int type = 0; type < 60; type++) if (type != 12 && after(type, &render, 4) != (uint64_t) type) printf(" type %d changed", type);
	printf("|");
	for (int crowd = 0; crowd < 2; crowd++) {
		xpc_object_t e[20];
		for (int i = 0; i < 20; i++) {
			if (i == 18) xpc_release(e[3]);
			pipeline_on_worker(e[i] = new_object((struct object) { .type = 12, .command = &render, .n = 4 }));
			printf(" %d", (int) e[i]->type);
		}
		for (int i = 0; i < 20; i++) if (i != 3) xpc_release(e[i]);
		if (g_places.taken) puts("all messages are gone and a place is not back");
	}
	return 0;
}
"""
# The Objective-C runtime as far as server_async uses it: a serializer that says yes from version 10 on. The program's
# argument is what this runtime lacks.
RUNTIME = """
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct object { int retained; uint32_t version; } *id;
typedef const char *SEL, *Class;
typedef signed char BOOL;
#define nil NULL
#define RTLD_DEFAULT NULL
static const char* lacks = "";
static uint32_t version = 10;
static struct object it;
static const void* dlsym(void* h, const char* n) { return h || strcmp(n, "MTLDeserializerVersion") || !strcmp(lacks, n) ? NULL : &version; }
static Class objc_getClass(const char* n) { return strcmp(n, "MTLSerializer") || !strcmp(lacks, n) ? NULL : "MTLSerializer"; }
static SEL sel_registerName(const char* n) { return n; }
static bool class_respondsToSelector(Class c, SEL s) {
	return c && strcmp(lacks, s) && (!strcmp(s, "supportsAsyncWithReply") ||
		!strcmp(s, "initWithDevice:deserializerGeneratesResourceRefs:deserializerVersion:"));
}
static id class_createInstance(Class c, size_t extra) { it.retained = c && !extra; return &it; }
static void* message(id self, SEL s, id device, int refs, uint32_t v) {
	if (!self) return NULL;
	if (!strcmp(s, "release")) return self->retained--, NULL;
	if (!strcmp(s, "supportsAsyncWithReply")) return (void*) (uintptr_t) (self->version >= 10);
	if (strncmp(s, "initWithDevice:", 15) || device || (BOOL) refs != (v > 1)) puts("not what MTLSimDriver asks");
	self->version = v;
	if (strcmp(lacks, "serializer")) return self;
	self->retained--;
	return NULL;
}
static void (*objc_msgSend)(void) = (void (*)(void)) message;
"""
RUNTIME_MAIN = """
int main(int argc, char** argv) {
	lacks = argv[1];
	version = atoi(argv[2]);
	printf("%d", server_async());
	if (it.retained) printf(" and %d left", it.retained);
	return argc != 3;
}
"""
# 40 threads take a place, hold it for a moment and give it back, 20000 times each.
PLACES = """
#include <pthread.h>
#include <stdio.h>
#include "vkmtl_places.h"
static vkmtl_places p;
static _Atomic int inside, most, refused, had;
static void* turn(void* x) {
	for (int i = 0; i < 20000; i++) {
		if (vkmtl_place_take(&p) != 1) { refused++; continue; }
		int now = ++inside, m = most;
		while (now > m && !atomic_compare_exchange_weak(&most, &m, now)) {}
		had++;
		inside--;
		vkmtl_place_give(&p);
	}
	return x;
}
int main(void) {
	for (int again = 0; again < 2; again++) {
		for (int i = 0; i < VKMTL_PLACES; i++) if (vkmtl_place_take(&p) != 1) puts("no place");
		if (vkmtl_place_take(&p) != -1) puts("the first one without a place is told of");
		if (vkmtl_place_take(&p) || p.taken != VKMTL_PLACES) puts("one too many, or told of twice");
		vkmtl_place_give(&p);
		if (vkmtl_place_take(&p) != 1 || vkmtl_place_take(&p)) puts("told of again before all were free");
		for (int i = 0; i < VKMTL_PLACES; i++) vkmtl_place_give(&p);
	}
	pthread_t t[40];
	for (int i = 0; i < 40; i++) pthread_create(&t[i], NULL, turn, NULL);
	for (int i = 0; i < 40; i++) pthread_join(t[i], NULL);
	if (most > VKMTL_PLACES || p.taken || inside || had + refused != 40 * 20000 || !had)
		printf("most %d, left %d\\n", most, p.taken);
	uint32_t render = 14;
	if (vkmtl_operation(&render, 4) != 14 || vkmtl_operation(&render, 3) || vkmtl_operation(NULL, 4)) puts("no operation");
	return 0;
}
"""


def run(source, *flags, args=((),), cc="cc"):
    """What the C program SOURCE prints, built here with the host's compiler, for each of the argument lists ARGS."""
    with tempfile.TemporaryDirectory() as d:
        c, exe = pathlib.Path(d, "t.c"), pathlib.Path(d, "t")
        c.write_text(source)
        subprocess.run([cc, "-Wall", "-Werror", *flags, "-I", HOST, "-o", exe, c, "-lpthread"], check=True)
        done = [subprocess.run([exe, *a], capture_output=True, text=True, timeout=60) for a in args]
    return [(r.returncode, r.stderr, r.stdout) for r in done]


class MetalhostdPipelines(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang"), "no clang (blocks)")
    def test_only_requests_for_pipelines_go_to_a_worker(self):
        text = SRC.read_text()
        code = re.search(r"^enum \{ XMS_ASK = .*?^static void pipeline_on_worker.*?^\}\n", text, re.M | re.S)
        self.assertIsNotNone(code, "no pipeline_on_worker: an app's pipelines are made one after the other")
        with_51, without = run(STAND_IN + code[0] + MAIN, "-fblocks", "-fsanitize=address,undefined", cc="clang",
                               args=((), ("no 51",)))
        status, errors, out = with_51
        self.assertEqual(status, 0, errors)
        # one line for each of the two crowds
        self.assertRegex(errors, r"\A(metalhostd: 16 pipelines are being made at once, no more: .*\n){2}\Z")
        ops, short, types, many = out.split("|")
        self.assertEqual({int(o) for o, t in (x.split(":") for x in ops.split()) if t == "51"}, {11, 14})
        self.assertEqual({t for _, t in (x.split(":") for x in ops.split())}, {"12", "51"})
        self.assertEqual((short.split(), types), (["12", "12", "51"], ""))
        # 20 at once: 16 places, and the 19th request finds the one of the message that ended before it
        self.assertEqual(many.split(), (["51"] * 16 + ["12"] * 2 + ["51", "12"]) * 2)
        # a server that has no 51 gets every request as it came
        self.assertEqual(without[:2], (0, ""))
        self.assertNotIn("51 ", without[2].replace("51:12 ", ""))
        self.assertEqual(without[2].split("|")[3].split(), ["12"] * 40)

    @unittest.skipUnless(shutil.which("cc"), "no cc")
    def test_only_a_server_that_says_so_gets_51(self):
        code = re.search(r"^static bool server_async\(void\) \{.*?^\}\n", SRC.read_text(), re.M | re.S)
        self.assertIsNotNone(code, "nothing asks the runtime whether its server answers 51")
        init = "initWithDevice:deserializerGeneratesResourceRefs:deserializerVersion:"
        answers = {("", 10): "1", ("", 11): "1", ("", 9): "0", ("", 1): "0", ("", 0): "0"}
        for lacking in "MTLDeserializerVersion", "MTLSerializer", init, "supportsAsyncWithReply", "serializer":
            answers[lacking, 10] = "0"
        # no sanitizer: server_async calls objc_msgSend with the arguments of each message, so not as it is defined here
        got = run(RUNTIME + code[0] + RUNTIME_MAIN, args=[(lacking, str(version)) for lacking, version in answers])
        for (case, answer), result in zip(answers.items(), got):
            with self.subTest(case=case):
                self.assertEqual(result, (0, "", answer))

    def test_it_is_asked_before_the_first_client(self):
        text = SRC.read_text()
        main = text[text.index("\nint main("):]
        self.assertLess(main.index("g_server_async = server_async();"), main.index("\t\t\tinit_with_xpc_connection("))
        self.assertIn("static bool g_server_async;\n", text)  # no, until the runtime has said yes

    @unittest.skipUnless(shutil.which("cc"), "no cc")
    def test_no_more_than_the_places_are_taken(self):
        self.assertEqual(run(PLACES, "-O1", "-fsanitize=address,undefined"), [(0, "", "")])

    def test_every_message_passes_it_before_its_handler(self):
        guard = re.search(r"^static void guarded_set_event_handler.*?^\}\n", SRC.read_text(), re.M | re.S)[0]
        self.assertRegex(guard, r"pipeline_on_worker\(e\);\n\t\thc\(e\);")


if __name__ == "__main__":
    unittest.main()

// x86Sim: tests of vkmtl_link.h (libsimshim's linked function references and what a pipeline stage does with its
// linked functions), on Linux:
//   cc -O1 -Wall -o vkmtl_link_test vkmtl_link_test.c && ./vkmtl_link_test
#include <stdio.h>
#include "vkmtl_link.h"

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

// The deserializer of these tests has functions for references 5 and 6 only (functionWithFunctionRef:).
static int has_function(unsigned long ref) { return ref == 5 || ref == 6; }

// A stage's list as vkmtl.m vk_link_take reads it (refs, as the tag carries them) through to what the stage does
// (reaches: VKMTL_LINK_REACH's answer for its function); *why: the refusal, if any.
static enum vkmtl_link_use stage(const char* refs, int reaches, const char** why) {
	*why = NULL;
	const char* end = refs + strlen(refs);
	int listed = 0, refused = 0;
	while (refs < end && !refused) {
		const char* comma = memchr(refs, ',', (size_t)(end - refs));
		if (!comma) comma = end;
		unsigned long ref = 0;
		if (!vkmtl_link_ref(refs, (size_t)(comma - refs), &ref, why)) refused = 1;
		else if (!has_function(ref)) { *why = "names no function of this device"; refused = 1; }
		else listed = 1;
		refs = comma + 1;
	}
	return vkmtl_link_use(listed, refused, reaches);
}

static void test_refs(void) {
	unsigned long ref = 99;
	const char* why = NULL;
	CHECK(vkmtl_link_ref("12", 2, &ref, &why) && ref == 12);
	// reference 0 parses: the lookup says whether it names a function
	CHECK(vkmtl_link_ref("0", 1, &ref, &why) && ref == 0);
	CHECK(!vkmtl_link_ref("x", 1, &ref, &why) && strstr(why, "not a simulator MTLFunction"));
	CHECK(!vkmtl_link_ref("", 0, &ref, &why) && strstr(why, "malformed"));
	CHECK(!vkmtl_link_ref("1a", 2, &ref, &why) && strstr(why, "malformed"));
	CHECK(!vkmtl_link_ref("x1", 2, &ref, &why) && strstr(why, "malformed"));
	CHECK(!vkmtl_link_ref("-1", 2, &ref, &why) && strstr(why, "malformed"));
	CHECK(!vkmtl_link_ref("12345678901234567", 17, &ref, &why) && strstr(why, "malformed"));
}

static void test_use(void) {
	CHECK(vkmtl_link_use(0, 0, 1) == VKMTL_LINK_NONE);
	CHECK(vkmtl_link_use(0, 0, 0) == VKMTL_LINK_NONE);
	// made: kept, table or not (the compiler resolves calls by name against them)
	CHECK(vkmtl_link_use(1, 0, 1) == VKMTL_LINK_KEEP);
	CHECK(vkmtl_link_use(1, 0, 0) == VKMTL_LINK_KEEP);
	// not made: refused where a table could call them, else made without them
	CHECK(vkmtl_link_use(0, 1, 1) == VKMTL_LINK_REFUSE);
	CHECK(vkmtl_link_use(1, 1, 1) == VKMTL_LINK_REFUSE);
	CHECK(vkmtl_link_use(0, 1, 0) == VKMTL_LINK_DROP);
	CHECK(vkmtl_link_use(1, 1, 0) == VKMTL_LINK_DROP);
}

// Reference 0: what an older libsimshim sends for a linked function the simulator compiled for no stage (RenderBox's
// custom_fn and custom_blend, which iconservicesagent's icon fragments call by name). A fragment that takes no function
// table is made without them, as before linked functions reached metalhostd; one that takes a table is refused by name.
static void test_reference_0(void) {
	const char* why = NULL;
	CHECK(stage("0", 0, &why) == VKMTL_LINK_DROP);
	CHECK(stage("0", 1, &why) == VKMTL_LINK_REFUSE && why && strstr(why, "names no function"));
	CHECK(stage("5,0", 0, &why) == VKMTL_LINK_DROP);
	CHECK(stage("5,0", 1, &why) == VKMTL_LINK_REFUSE);
	// "x" (a newer libsimshim's function with no variant) is the same
	CHECK(stage("x", 0, &why) == VKMTL_LINK_DROP);
	CHECK(stage("6,x", 1, &why) == VKMTL_LINK_REFUSE && why && strstr(why, "not a simulator MTLFunction"));
	// resolved references: kept either way
	CHECK(stage("5,6", 1, &why) == VKMTL_LINK_KEEP && !why);
	CHECK(stage("5,6", 0, &why) == VKMTL_LINK_KEEP && !why);
}

// A function the stage calls directly, by name (an extern [[visible]] declaration, no table), that metalhostd could not
// make. The rule makes the stage without it and does not refuse it: two of RenderBox's own fragments
// call an app's effect and blend functions by name behind function constants,
// calls specialization removes in the pipelines that built before 18a78d06, and the rule sees the function before its
// constants are bound. The compile refuses a call that survives, by name: natively applegpu-nt "unresolved visible
// function reference: <name>", translated metal2vulkan NeedsInput(LinkedFunction { symbol }). The compile gets the
// stage with no linked functions, as before 18a78d06 (vkmtl.m vk_link_drop_unused), never another function in their
// place.
static void test_direct_call(void) {
	const char* why = NULL;
	CHECK(stage("0", 0, &why) == VKMTL_LINK_DROP && why && strstr(why, "names no function"));
	CHECK(stage("x", 0, &why) == VKMTL_LINK_DROP && why && strstr(why, "not a simulator MTLFunction"));
	// beside a function that was made: the stage still goes to the compile without its linked functions
	CHECK(stage("5,0", 0, &why) == VKMTL_LINK_DROP && why);
	// only a table call is the rule's to refuse
	CHECK(stage("0", 1, &why) == VKMTL_LINK_REFUSE);
}

static void test_reach_reply(void) {
	struct { int status; unsigned reach; } ok = { 0, 2 }, refused = { -1, 0 };
	CHECK(vkmtl_link_reach_reply(&ok, sizeof(ok)) == 2);
	// refused, short or absent: every stage keeps its linked functions
	CHECK(vkmtl_link_reach_reply(&refused, sizeof(refused)) == ~0u);
	CHECK(vkmtl_link_reach_reply(&ok, 4) == ~0u);
	CHECK(vkmtl_link_reach_reply(NULL, 0) == ~0u);
}

int main(void) {
	test_refs();
	test_use();
	test_reference_0();
	test_direct_call();
	test_reach_reply();
	printf("vkmtl_link_test: %s\n", failures ? "FAIL" : "PASS");
	return failures != 0;
}

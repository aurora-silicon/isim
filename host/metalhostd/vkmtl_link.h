// x86Sim link: libsimshim's linked function references (host/simshim/compat/simshim_link.m) as metalhostd reads them
// out of a pipeline descriptor's label (vkmtl.m vk_link_take), and what a pipeline stage does with its linked functions
// (MTLLinkedFunctions). Plain C, so vkmtl_link_test.c checks it on any host:
//   cc -O1 -Wall -o vkmtl_link_test vkmtl_link_test.c && ./vkmtl_link_test
#ifndef VKMTL_LINK_H
#define VKMTL_LINK_H

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

// One reference of a stage's list ("12,13": comma-separated, none empty): a decimal MTLFunction reference of the
// deserializer (functionWithFunctionRef:), or "x", a function libsimshim has no simulator function for (Metal compiled
// it for no stage and libsimshim could send no variant of it). Returns 1 with *ref, or 0 with *why. Reference 0 parses:
// whether the deserializer has a function for it (an older libsimshim sends 0 for a linked function the simulator
// compiled for no stage, which names none) is the lookup's answer, not the parser's.
static inline int vkmtl_link_ref(const char* p, size_t len, unsigned long* ref, const char** why) {
	char num[16] = { 0 };
	if (!len || len >= sizeof(num)) { *why = "a malformed linked function reference"; return 0; }
	memcpy(num, p, len);
	if (num[0] == 'x' && len == 1) { *why = "a linked function that is not a simulator MTLFunction"; return 0; }
	if (num[0] < '0' || num[0] > '9') { *why = "a malformed linked function reference"; return 0; }
	char* stop = NULL;
	*ref = strtoul(num, &stop, 10);
	if (!stop || *stop) { *why = "a malformed linked function reference"; return 0; }
	return 1;
}

// What a pipeline stage does with its linked functions.
enum vkmtl_link_use {
	VKMTL_LINK_NONE,    // it lists none: nothing to do
	VKMTL_LINK_KEEP,    // they were all made: the pipeline is made with them
	VKMTL_LINK_DROP,    // one could not be made and the stage's function takes no function table: the pipeline is made
	                    // without any of them, as before linked functions reached metalhostd. Its function can call
	                    // them by name only (extern [[visible]] declarations, visible-function references), and the
	                    // compile fails a call that survives specialization by that name: natively applegpu-nt's
	                    // "unresolved visible function reference: <name>", translated metal2vulkan's
	                    // NeedsInput(LinkedFunction). This rule sees the function before its constants are bound, so it
	                    // leaves that call to the compile: RenderBox's fragments call custom_fn and custom_blend by name
	                    // behind function constants.
	VKMTL_LINK_REFUSE,  // one could not be made and the stage's function takes a function table: the pipeline fails
};

// listed: the stage has linked functions that were made; refused: one of them could not be made (a reference the
// deserializer has no function for, "x"); reaches: mtlvk says the stage's function takes a visible or intersection
// function table (VKMTL_LINK_REACH; an mtlvk that does not answer it, or an error: it does).
static inline enum vkmtl_link_use vkmtl_link_use(int listed, int refused, int reaches) {
	if (refused) return reaches ? VKMTL_LINK_REFUSE : VKMTL_LINK_DROP;
	return listed ? VKMTL_LINK_KEEP : VKMTL_LINK_NONE;
}

// VKMTL_LINK_REACH's reply (rs bytes): bit i set when function i takes a function table. Every bit for a reply that is
// short or refused (status != 0), so a stage nobody could check keeps its refusal.
static inline unsigned vkmtl_link_reach_reply(const void* r, unsigned rs) {
	int status = -1;
	unsigned reach = ~0u;
	if (!r || rs < 8) return ~0u;
	memcpy(&status, r, 4);
	if (status != 0) return ~0u;
	memcpy(&reach, (const char*)r + 4, 4);
	return reach;
}

#endif

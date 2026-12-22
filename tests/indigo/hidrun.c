// tests/indigo: a stand-in for backboardd's SimulatorHID, inside host/indigohid's own process, so the committed binary
// runs as it is, with no phone. test_hid_binary.py inserts this library (DYLD_INSERT_LIBRARIES) under Darling: it hands
// indigohid a registration port of its own for IndigoHIDRegistrationPort, registers there as SimulatorHID does, and
// writes every Indigo message that comes to $HIDRUN_OUT, a line each: "<time stamp, ns> <hex of bytes 0x18..size>", the
// time stamps in the bytes zeroed as in goldens.txt.
#include <fcntl.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern kern_return_t bootstrap_check_in(mach_port_t, const char*, mach_port_t*);

static mach_port_t port_with_send(void) {
	mach_port_t p = MACH_PORT_NULL;
	if (mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &p) ||
	    mach_port_insert_right(mach_task_self(), p, p, MACH_MSG_TYPE_MAKE_SEND)) abort();
	return p;
}

static void* simulator_hid(void* arg) {
	mach_port_t reg = (mach_port_t)(uintptr_t)arg, own = port_with_send();
	const char* path = getenv("HIDRUN_OUT");
	int fd = path ? open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644) : -1;
	if (fd < 0) abort();
	mach_msg_header_t h = {0};
	h.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, MACH_MSG_TYPE_MAKE_SEND);
	h.msgh_size = sizeof h;
	h.msgh_remote_port = reg;
	h.msgh_local_port = own;
	if (mach_msg(&h, MACH_SEND_MSG, sizeof h, 0, MACH_PORT_NULL, 0, MACH_PORT_NULL)) abort();
	for (;;) {
		static union { mach_msg_header_t h; uint8_t b[8192]; } m;
		static char line[2 * sizeof m + 32];
		if (mach_msg(&m.h, MACH_RCV_MSG, 0, sizeof m, own, 0, MACH_PORT_NULL)) abort();
		uint64_t ns;
		memcpy(&ns, m.b + 0x24, sizeof ns);
		for (uint32_t i = 0; i < m.b[0x1c]; i++) memset(m.b + 0x24 + i * 0xa0, 0, 8);
		int n = snprintf(line, sizeof line, "%llu ", (unsigned long long)ns);
		for (uint32_t i = 0x18; i < m.h.msgh_size; i++) n += snprintf(line + n, sizeof line - (size_t)n, "%02x", m.b[i]);
		line[n++] = '\n';
		if (write(fd, line, (size_t)n) != n) abort();
	}
	return NULL;
}

static kern_return_t check_in(mach_port_t bp, const char* name, mach_port_t* out) {
	(void)bp;
	if (strcmp(name, "IndigoHIDRegistrationPort")) return 1102;   // BOOTSTRAP_UNKNOWN_SERVICE
	*out = port_with_send();
	pthread_t t;
	if (pthread_create(&t, NULL, simulator_hid, (void*)(uintptr_t)*out)) abort();
	return 0;
}

__attribute__((used, section("__DATA,__interpose"))) static const struct { const void *with, *was; } interpose[] = {
	{ (const void*)check_in, (const void*)bootstrap_check_in },
};

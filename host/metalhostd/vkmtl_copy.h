// x86Sim: reading memory that an app can write to at any moment, also between two reads here: a buffer's contents.
//
// What is checked has to be what is used. So such bytes are copied here once, and everything is decided from the copy.
#ifndef VKMTL_COPY_H
#define VKMTL_COPY_H
#include <stddef.h>
#include <string.h>

static inline void vkmtl_copy_in(void* to, const void* from, size_t n)
{
	memcpy(to, from, n);
	__asm__ __volatile__("" : : : "memory");  // the compiler may not read `from` again for a use of `to`
}
#endif

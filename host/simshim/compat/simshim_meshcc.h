// x86Sim: the simulator compiler's function type check, for object and mesh functions (simshim_mesh.m).
//
// MTLCompilerService has every function it builds for the simulator checked first (MTLCompiler.framework, iOS 27.3): the
// check reads the function's MTLFunctionType and holds its arguments to the simulator's binding limits.
// For the types it was written for (vertex 1, fragment 2, kernel 3) that is all. For any other type it calls abort()
// before it looks at the arguments, so an object or mesh function never gets its check.
//
//
//
//
//
// The service dies, and the client's pipeline fails with XPC_ERROR_CONNECTION_INTERRUPTED after its retries. The
// three instructions after the load become a test of the type against XMC_TYPES: the set in a register, shifted
// right by the type, and to abort() when bit 0 is clear.
//
//
// Object (8) and mesh (7) functions then get a kernel's checks (the limits; only a fragment function gets the
// fragment checks, which read the type again). Visible (5) and intersection (6) functions still abort, as before.
// w9 is free there (the code after it writes it before reading it, and its calls clobber it).
//
// Plain C: unit tested on Linux (tests/metal/native/test_mesh_client.py).
#ifndef SIMSHIM_MESHCC_H
#define SIMSHIM_MESHCC_H
#include <stddef.h>
#include <stdint.h>
#include "simshim_a64.h"
enum { XMC_TYPES = 1 << 1 | 1 << 2 | 1 << 3 | 1 << 7 | 1 << 8 };

// The check's sequence in `n` words of code: the number of places it is at, where the last is (the index of its sub)
// and the three words that go there. Patch only when there is exactly one.
static inline int xmc_find(const uint32_t* t, size_t n, size_t* at, uint32_t w[3])
{
	int hits = 0;
	for (size_t i = 1; i + 4 < n; i++) {
		if ((t[i - 1] & ~A64_IMM12) != A64_LOAD_W_SP(8, 0) || t[i] != A64_SUB_W(8, 8, 1) || t[i + 1] != A64_COMPARE_W(8, 2) ||
		    (t[i + 2] & ~A64_IMM19(-4)) != A64_BRANCH_IF(A64_HI, 0) || t[i + 3] != A64_COMPARE_W(23, 1))
			continue;
		// where the branch goes, which must be a call (to abort), in reach of the new branch
		int32_t imm = (int32_t)((t[i + 2] >> 5) & 0x7ffff);
		if (imm & 0x40000) imm -= 0x80000;
		int64_t to = (int64_t)(i + 2) + imm;
		if (to < 0 || (uint64_t)to >= n || !A64_IS_CALL(t[to]) || imm < -8192 || imm > 8191)
			continue;
		hits++;
		*at = i;
		w[0] = A64_SET_W(9, XMC_TYPES);
		w[1] = A64_SHIFT_RIGHT_W(9, 9, 8);
		w[2] = A64_BRANCH_IF_BIT0_CLEAR(9, imm);
	}
	return hits;
}
#endif

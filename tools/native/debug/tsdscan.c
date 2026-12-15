// Count Darwin TSD / CPU number reads in a dyld cache file's executable mappings.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

int main(int argc, char **argv) {
	int fd = open(argv[1], O_RDONLY);
	struct stat st; fstat(fd, &st);
	uint8_t *f = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	uint32_t mo = *(uint32_t *)(f + 0x10), mc = *(uint32_t *)(f + 0x14);
	for (uint32_t m = 0; m < mc; m++) {
		uint64_t *e = (uint64_t *)(f + mo + 32 * m);
		uint32_t maxp = *(uint32_t *)(f + mo + 32 * m + 24), initp = *(uint32_t *)(f + mo + 32 * m + 28);
		printf("mapping %u addr %#lx size %#lx off %#lx prot %x/%x\n", m, e[0], e[1], e[2], maxp, initp);
		if (!(initp & 4)) continue;
		uint32_t *w = (uint32_t *)(f + e[2]);
		size_t n = e[1] / 4, ro = 0, ropair = 0, cpu = 0, cpupair = 0, roldr = 0;
		for (size_t i = 0; i < n; i++) {
			uint32_t a = w[i], b = i + 1 < n ? w[i + 1] : 0;
			if ((a & 0xFFFFFFE0u) == 0xD53BD060u) {
				uint32_t rt = a & 31;
				ro++;
				printf("    site %#lx reg %u next %08x\n", e[0] + 4*i, rt, b); if ((b & 0xFFFFFC00u) == 0x927DF000u && (b & 31) == rt && ((b >> 5) & 31) == rt) ropair++;
				else if ((b & 0xFFC00000u) == 0xF9400000u && ((b >> 5) & 31) == rt) roldr++;
			} else if ((a & 0xFFFFFFE0u) == 0xD53BD040u) {
				uint32_t rt = a & 31;
				cpu++;
				uint32_t op = b & 0xFFFFFC00u;
				if ((op == 0x92402C00u || op == 0x12002C00u) && ((b >> 5) & 31) == rt) cpupair++;
			}
		}
		printf("  tpidrro reads %zu (pair with and~7 %zu, directly ldr %zu); tpidr reads %zu (pair with and 0xfff %zu)\n", ro, ropair, roldr, cpu, cpupair);
	}
	return 0;
}

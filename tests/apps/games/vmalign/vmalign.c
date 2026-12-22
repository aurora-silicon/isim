// vmalign: run inside an isim device, the virtual memory calls the Dart VM makes for its heap pages, and checks the
// answers. Dart (Flutter's engine, VirtualMemory::AllocateAligned on iOS) asks for every 512 KB heap page with
// vm_map(mach_task_self(), &a, size, alignment - 1, VM_FLAGS_ANYWHERE, MEMORY_OBJECT_NULL, 0, FALSE, prot, VM_PROT_ALL,
// VM_INHERIT_COPY) and then finds a page's header by masking any object address in it to the alignment. A region
// that is not aligned puts that header in unmapped memory (Flame's SIGSEGV in PageSpace::TryAllocateInFreshPage).
// vm_map goes to darlingserver (MIG); mach_vm_map with the same arguments takes Darling's client trap; mmap + trim is
// Dart's posix way. Each region is touched at both ends. Exit 0 when every answer is aligned and below Darwin's
// arm64 user limit (0x7ffffe000000), 1 otherwise.
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>

#define LIMIT 0x7ffffe000000ULL

static int bad, calls;

static void check(const char* api, uint64_t size, uint64_t align, kern_return_t kr, uint64_t a) {
	calls++;
	int aligned = kr == KERN_SUCCESS && (a & (align - 1)) == 0;
	int low = kr == KERN_SUCCESS && a + size <= LIMIT;
	if (kr == KERN_SUCCESS) {
		((volatile char*)(uintptr_t)a)[0] = 1;
		((volatile char*)(uintptr_t)a)[size - 1] = 1;
	}
	if (kr != KERN_SUCCESS || !aligned || !low) bad++;
	printf("%-12s size %#9llx align %#9llx: kr %d addr %#014llx %s%s\n", api, (unsigned long long)size,
	       (unsigned long long)align, kr, (unsigned long long)a, kr != KERN_SUCCESS ? "FAILED" : aligned ? "aligned" : "MISALIGNED",
	       kr == KERN_SUCCESS && !low ? " HIGH" : "");
}

int main(void) {
	static const uint64_t sizes[] = {256 << 10, 512 << 10, 1 << 20, 2 << 20, 32 << 20};
	for (int round = 0; round < 6; round++) {
		for (unsigned i = 0; i < sizeof sizes / sizeof sizes[0]; i++) {
			uint64_t size = sizes[i], align = sizes[i];
			vm_address_t a = 0;
			kern_return_t kr = vm_map(mach_task_self(), &a, size, align - 1, VM_FLAGS_ANYWHERE, MEMORY_OBJECT_NULL, 0,
			                          FALSE, VM_PROT_READ | VM_PROT_WRITE, VM_PROT_ALL, VM_INHERIT_COPY);
			check("vm_map", size, align, kr, a);
			mach_vm_address_t m = 0;
			kr = mach_vm_map(mach_task_self(), &m, size, align - 1, VM_FLAGS_ANYWHERE, MEMORY_OBJECT_NULL, 0, FALSE,
			                 VM_PROT_READ | VM_PROT_WRITE, VM_PROT_ALL, VM_INHERIT_COPY);
			check("mach_vm_map", size, align, kr, m);
			// Dart's posix path: map size + align, unmap the unaligned head and the tail
			uint64_t total = size + align;
			void* p = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
			uint64_t base = (uint64_t)(uintptr_t)p, al = (base + align - 1) & ~(align - 1);
			if (p != MAP_FAILED) {
				if (al > base) munmap(p, al - base);
				if (base + total > al + size) munmap((void*)(uintptr_t)(al + size), base + total - al - size);
			}
			check("mmap+trim", size, align, p == MAP_FAILED ? KERN_NO_SPACE : KERN_SUCCESS, al);
		}
	}
	printf("vmalign: %d calls, %d failed, misaligned or high: %s\n", calls, bad, bad ? "FAIL" : "PASS");
	return bad ? 1 : 0;
}

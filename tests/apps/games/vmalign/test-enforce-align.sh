#!/usr/bin/env bash
# test-enforce-align.sh MACH_VM_C: host unit test of Darling's vm_map alignment backstop
# (__darling_vm_map_enforce_align in xnu libsyscall/mach/mach_vm.c). The function is cut out of the given source and
# built on the host against a fake address space whose anywhere answers are unaligned and above 2^47, as
# darlingserver's were for the Dart VM's 512 KB heap pages.
set -eu
src=$1
T=$(mktemp -d -t games-align-test.XXXX)
trap 'rm -rf "$T"' EXIT
awk '$0 == "__darling_vm_map_enforce_align(" { print "static kern_return_t"; f = 1 } f { print } f && $0 == "}" { exit }' \
  "$src" > "$T/fn.c"
grep -q mach_vm_deallocate "$T/fn.c" || { echo "FAIL: no __darling_vm_map_enforce_align in $src"; exit 1; }
cat > "$T/t.c" <<'C'
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef int kern_return_t; typedef unsigned mach_port_name_t, mem_entry_name_port_t;
typedef uint64_t mach_vm_address_t, mach_vm_size_t, mach_vm_offset_t, memory_object_offset_t;
typedef int vm_prot_t, vm_inherit_t, boolean_t;
#define KERN_SUCCESS 0
#define KERN_NO_SPACE 3
#define VM_FLAGS_ANYWHERE 1
#define MEMORY_OBJECT_NULL 0
#define FALSE 0
static uint64_t vm_page_size = 0x4000;
#define BASE 0xffff00000000ull
#define NPAGES (1u << 18)              /* 4 GB of 16K pages above BASE */
static unsigned char mapped[NPAGES];
static mach_vm_address_t next_answer; static int fail_maps, maps, deallocs;
static long pg(mach_vm_address_t a) { return (long)((a - BASE) / 0x4000); }
static void set(mach_vm_address_t a, mach_vm_size_t s, int v) {
  for (mach_vm_size_t o = 0; o < s; o += 0x4000) mapped[pg(a + o)] = v;
}
/* the fake: anywhere answers come from next_answer (unaligned on purpose), page-rounded, never reused */
static kern_return_t mach_vm_map(mach_port_name_t t, mach_vm_address_t *a, mach_vm_size_t s, mach_vm_offset_t m,
    int f, mem_entry_name_port_t o, memory_object_offset_t off, boolean_t c, vm_prot_t cp, vm_prot_t mp, vm_inherit_t i) {
  (void)t; (void)m; (void)f; (void)o; (void)off; (void)c; (void)cp; (void)mp; (void)i;
  maps++;
  if (fail_maps) return KERN_NO_SPACE;
  s = (s + 0x3fff) & ~0x3fffull;
  *a = next_answer; set(*a, s, 1); next_answer += s + 0x4000;
  return KERN_SUCCESS;
}
static kern_return_t mach_vm_deallocate(mach_port_name_t t, mach_vm_address_t a, mach_vm_size_t s) {
  (void)t; deallocs++; set(a, (s + 0x3fff) & ~0x3fffull, 0); return KERN_SUCCESS;
}
#include "fn.c"
static int fail;
static void check(int ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) fail = 1; }
static long count(void) { long n = 0; for (long i = 0; i < NPAGES; i++) n += mapped[i]; return n; }
static int only(mach_vm_address_t a, mach_vm_size_t s) {   /* exactly [a, a+s) is mapped */
  for (long i = 0; i < NPAGES; i++) {
    mach_vm_address_t p = BASE + (mach_vm_address_t)i * 0x4000;
    if (mapped[i] != (p >= a && p < a + s)) return 0;
  }
  return 1;
}
/* one anywhere call as the caller sees it: the first answer, then the backstop */
static mach_vm_address_t call(mach_vm_size_t size, mach_vm_offset_t mask, int flags, unsigned obj, kern_return_t *kr) {
  mach_vm_address_t a = 0;
  memset(mapped, 0, sizeof mapped); maps = deallocs = 0;
  mach_vm_map(1, &a, size, mask, flags, obj, 0, 0, 3, 7, 1);
  *kr = __darling_vm_map_enforce_align(1, &a, size, mask, flags, obj, 3, 7, 1);
  return a;
}
int main(void) {
  kern_return_t kr; mach_vm_address_t a;
  static const mach_vm_size_t sizes[] = { 0x40000, 0x80000, 0x100000, 0x200000, 0x2000000 };
  for (unsigned i = 0; i < sizeof sizes / sizeof *sizes; i++) {
    char what[128]; mach_vm_size_t s = sizes[i];
    next_answer = 0xffff80c94000ull;   /* the M5 Flame core's first heap page */
    a = call(s, s - 1, VM_FLAGS_ANYWHERE, 0, &kr);
    snprintf(what, sizeof what, "size %#llx align %#llx: aligned, exactly the size mapped, nothing leaked",
      (unsigned long long)s, (unsigned long long)s);
    check(kr == KERN_SUCCESS && (a & (s - 1)) == 0 && only(a, s) && count() == (long)(s / 0x4000), what);
  }
  next_answer = 0xffff80c94000ull;
  a = call(0x7c000, 0x7ffff, VM_FLAGS_ANYWHERE, 0, &kr);
  check(kr == KERN_SUCCESS && (a & 0x7ffff) == 0 && only(a, 0x7c000), "size below the alignment, not a page multiple of it");
  next_answer = 0xffff80c80000ull;
  a = call(0x80000, 0x7ffff, VM_FLAGS_ANYWHERE, 0, &kr);
  check(a == 0xffff80c80000ull && maps == 1 && deallocs == 0, "an aligned answer is left alone");
  next_answer = 0xffff80c94000ull;
  a = call(0x80000, 0x7ffff, 0, 0, &kr);
  check(a == 0xffff80c94000ull && maps == 1, "a fixed mapping is left alone");
  a = call(0x80000, 0x7ffff, VM_FLAGS_ANYWHERE, 5, &kr);
  check(maps == 1 && deallocs == 0, "a memory object is left alone");
  a = call(0x80000, 0x50000, VM_FLAGS_ANYWHERE, 0, &kr);
  check(maps == 1 && deallocs == 0, "a mask that is not 2^n - 1 is left alone");
  a = call(0x80000, 0x3fff, VM_FLAGS_ANYWHERE, 0, &kr);
  check(maps == 1 && deallocs == 0, "a mask below the page size is left alone");
  next_answer = 0xffff80c94000ull;
  memset(mapped, 0, sizeof mapped); maps = deallocs = 0;
  a = 0; mach_vm_map(1, &a, 0x80000, 0x7ffff, VM_FLAGS_ANYWHERE, 0, 0, 0, 3, 7, 1);
  fail_maps = 1;
  kr = __darling_vm_map_enforce_align(1, &a, 0x80000, 0x7ffff, VM_FLAGS_ANYWHERE, 0, 3, 7, 1);
  fail_maps = 0;
  check(kr == KERN_SUCCESS && a == 0xffff80c94000ull && only(a, 0x80000), "a failed re-map keeps the first answer");
  return fail;
}
C
cc -std=c11 -Wall -Werror -Wno-unused-function -O1 -I"$T" -o "$T/t" "$T/t.c"
"$T/t"

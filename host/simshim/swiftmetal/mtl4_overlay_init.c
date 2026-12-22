// x86Sim: MTLTensorExtents.init?(_: [Int])'s initializing entry point (fc) for the Swift overlay (mtl4_overlay.swift).
// Swift emits only the allocating entry (fC) for a non-@objc convenience init, and that is what callers use, but
// TBDGen lists both and so does the SDK's libswiftMetal.tbd: this one is here so the dylib exports the whole list.
// Swift's method convention: the [Int] (owned: released here), then self (owned: initWithRank:values: consumes it)
// in the swiftself register; the result is Optional<MTLTensorExtents> (nil = none).
#include <objc/message.h>
#include <stdint.h>

extern void swift_bridgeObjectRelease(void*);

#define SWIFT __attribute__((swiftcall, used, visibility("default")))
#define SELF __attribute__((swift_context))  // the swiftself register (x20)

SWIFT void* x86sim_tensor_extents_fc(void* values, SELF void* self) __asm__("_$sSo16MTLTensorExtentsC5MetalEyABSgSaySiGcfc");
SWIFT void* x86sim_tensor_extents_fc(void* values, SELF void* self)
{
	// [Int] is always native storage (Int is not bridged verbatim): count at +16, elements at +32
	uintptr_t s = (uintptr_t)values & 0x0ffffffffffffff8ull;
	unsigned long n = *(const unsigned long*)(s + 16);
	const long* v = (const long*)(s + 32);
	void* r = ((void* (*)(void*, SEL, unsigned long, const long*))objc_msgSend)(self, sel_registerName("initWithRank:values:"), n, v);
	swift_bridgeObjectRelease(values);
	return r;
}

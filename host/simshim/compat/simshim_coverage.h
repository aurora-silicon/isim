// x86Sim: X86SIM_METAL_COVERAGE=<selector list> (simshim_coverage.m): the public Metal methods the objects a real app
// gets do not answer, dumped in apicov's gap format (tests/metal/coverage/apicov.py --live).
#pragma once
#include <stdbool.h>

extern bool shim_coverage_on;   // X86SIM_METAL_COVERAGE names a list with selectors in it
void shim_coverage_load(void);   // after each image and each dlopen: hooks the device's queue maker once
#ifdef __OBJC__
void shim_coverage_present(id drawable);   // from -present: once, after the app's first present
#endif

// vkmtl_fault.h: the encoder at fault, from the throws of one exception to the place in Metal's list. The numbers of
// the_logged_draw are those of the coverage app's sync/error_names_encoder on an Apple M3 Pro and an M5 Pro. Prints what
// fails; exit 1.
#include "vkmtl_fault.h"
#include <stdio.h>

static int bad;
static void check(const char* what, uint32_t got, uint32_t want)
{
	if (got == want) return;
	bad++;
	printf("FAILED %s: encoder %d, not %d\n", what, (int) got, (int) want);
}
static const uint32_t none = VKMTL_FAULT_NONE;
static const char a, b;  // two exceptions

static void the_logged_draw(void)
{
	// three encoders; the second draws without a pipeline: the decoder's throw, then two more once its encoder has ended
	vkmtl_fault_note n;
	vkmtl_fault_forget(&n);
	vkmtl_fault_raised(&n, &a, 1);
	vkmtl_fault_raised(&n, &a, none);
	vkmtl_fault_raised(&n, &a, none);
	check("three throws of one exception", vkmtl_fault_caught(&n, &a), 1);
	check("metalhostd has seen 2 of Metal's 3 encoders, as the replay was cut", vkmtl_fault_pick(1, vkmtl_fault_count(2, true), 3), 1);
	check("both together", vkmtl_fault_pick(vkmtl_fault_caught(&n, &a), vkmtl_fault_count(2, true), 3), 1);
}

static void other_exceptions(void)
{
	vkmtl_fault_note n;
	vkmtl_fault_forget(&n);
	check("none was raised", vkmtl_fault_caught(&n, &a), none);
	vkmtl_fault_raised(&n, &a, none);
	check("raised between two encoders", vkmtl_fault_caught(&n, &a), none);
	vkmtl_fault_raised(&n, &a, 0);
	vkmtl_fault_raised(&n, &b, none);
	check("another one between two encoders", vkmtl_fault_caught(&n, &b), none);
	check("not the one raised last", vkmtl_fault_caught(&n, &a), none);
	vkmtl_fault_raised(&n, &a, 0);
	vkmtl_fault_raised(&n, &b, 2);
	check("another one in a later encoder", vkmtl_fault_caught(&n, &b), 2);
	// a nil pipeline that is set raises, and the replay goes on (vk_nil_set). A later exception may have the same address.
	vkmtl_fault_raised(&n, &a, 0);
	vkmtl_fault_forget(&n);
	vkmtl_fault_raised(&n, &a, none);
	check("after one that was swallowed", vkmtl_fault_caught(&n, &a), none);
}

static void places_in_the_list(void)
{
	check("the same count", vkmtl_fault_pick(1, vkmtl_fault_count(3, false), 3), 1);
	check("2 of 3 encoders, and nothing cut the replay", vkmtl_fault_pick(1, vkmtl_fault_count(2, false), 3), none);
	check("more than Metal's", vkmtl_fault_pick(0, vkmtl_fault_count(4, false), 3), none);
	check("past the list", vkmtl_fault_pick(3, vkmtl_fault_count(4, true), 3), none);
	check("an empty list", vkmtl_fault_pick(0, 0, 0), none);
	check("not known, of 3", vkmtl_fault_pick(none, 3, 3), none);
	check("not known, cut", vkmtl_fault_pick(none, 0, 3), none);
}

int main(void)
{
	the_logged_draw();
	other_exceptions();
	places_in_the_list();
	if (!bad) printf("vkmtl_fault_test: PASS\n");
	return bad != 0;
}

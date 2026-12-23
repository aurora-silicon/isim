// x86Sim: simshim_rows.c itself, run on Linux with stand-ins for the Objective-C runtime, dyld and XPC, and for an MTLSimDriver
// that behaves in one way or another. Each case is a process of its own: what it uploads, and what it says on stderr.
//   tests/metal/native/test_simshim_rows.py builds and runs it (the Apple headers simshim_rows.c includes are empty files there)
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct object* id;
typedef const char* SEL;
typedef void (*IMP)(void);
typedef const struct class_of { const char* name; }* Class;
typedef struct method { const char *name, *types; IMP imp; }* Method;
typedef struct protocol Protocol;
struct objc_method_description { SEL name; const char* types; };
static Class objc_getClass(const char* name);
static Protocol* objc_getProtocol(const char* name) { return !strcmp(name, "MTLTexture") ? (Protocol*) name : NULL; }
static SEL sel_registerName(const char* name) { return name; }
static Method class_getInstanceMethod(Class c, SEL s);
static struct objc_method_description protocol_getMethodDescription(Protocol* p, SEL s, bool required, bool instance)
{
	(void) p; (void) required; (void) instance;
	return (struct objc_method_description) { s, "v-replace" };
}
static const char* method_getTypeEncoding(Method m) { return m->types; }
static IMP method_getImplementation(Method m) { return m->imp; }
static IMP method_setImplementation(Method m, IMP imp) { IMP was = m->imp; m->imp = imp; return was; }
static bool class_addMethod(Class c, SEL s, IMP imp, const char* types) { (void) c; (void) s; (void) imp; (void) types; return false; }
static uint64_t answer(id t, SEL s);
static uint64_t (*volatile objc_msgSend)(id, SEL) = answer;  // (simshim_rows.c calls it as a function that returns a pointer or a bool)

struct mach_header { uint32_t magic; };
struct mach_header_64 { uint32_t magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, reserved; };
struct load_command { uint32_t cmd, cmdsize; };
struct uuid_command { uint32_t cmd, cmdsize; uint8_t uuid[16]; };
enum { MH_MAGIC_64 = 0xfeedfacf, LC_SYMTAB = 2, LC_UUID = 0x1b };
typedef char uuid_string_t[37];
static void uuid_unparse_upper(const uint8_t* u, char* s)
{
	for (int i = 0; i < 16; i++)
		s += sprintf(s, "%s%02X", i == 4 || i == 6 || i == 8 || i == 10 ? "-" : "", u[i]);
}
static void (*added)(const struct mach_header*, intptr_t);
static void _dyld_register_func_for_add_image(void (*f)(const struct mach_header*, intptr_t)) { added = f; }

typedef const void* xpc_connection_t;
typedef const void* xpc_object_t;
typedef const void* xpc_type_t;
static const char dictionary, error;
#define XPC_TYPE_DICTIONARY ((xpc_type_t) &dictionary)
static xpc_type_t xpc_get_type(xpc_object_t o) { return o; }
static void xpc_connection_send_message(xpc_connection_t c, xpc_object_t m);
static xpc_object_t xpc_connection_send_message_with_reply_sync(xpc_connection_t c, xpc_object_t m);

static int image_of(const void* p, Dl_info* at);
static void* symbol(void* h, const char* name);
#define DYLD_INTERPOSE(with, of) static __typeof__(&of) const of##_as_seen = with;  // what MTLSimDriver's calls reach
#define dladdr image_of
#define dlsym symbol
#include "simshim_rows.c"

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

// ---- textures: what the getters answer, and the bytes metalhostd has
enum { SIDE = 64, RGBA8 = 70, ETC2 = 180 };
typedef uint32_t image[SIDE][SIDE];
struct object { uint64_t is[GETTERS]; int kept; image bytes; };
static uint64_t answer(id t, SEL s)
{
	for (int i = 0; i < GETTERS; i++)
		if (!strcmp(s, getters[i].name))
			return t->is[i];
	abort();
}
id objc_retain(id t) { t->kept++; return t; }
void objc_release(id t) { t->kept--; }
static struct object plain(void)
{
	struct object t = { 0 };
	t.is[TYPE] = TYPE_2D, t.is[FORMAT] = t.is[KEPT] = RGBA8, t.is[WIDTH] = t.is[HEIGHT] = SIDE, t.is[MIPS] = t.is[ARRAY] = 1;
	return t;
}

// ---- MTLSimDriver
static enum { WAITS, PAST, SENDS_ONLY, NO_ANSWER, TWICE } how;  // PAST: with functions that interposing does not reach
static const uint8_t other_id[16] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10 };
static struct { struct mach_header_64 h; struct load_command other; uint32_t more[2]; struct uuid_command id; } driver =
	{ { .magic = MH_MAGIC_64, .ncmds = 2 }, { LC_SYMTAB, 16 }, { 0 }, { LC_UUID, 24, { 0 } } };
static const struct class_of texture_class = { "MTLSimTexture" }, device_class = { "MTLSimDevice" };
static bool texture_there, device_there;
static int come_after;  // another thread's dlopen brings both classes after this many lookups
static Class objc_getClass(const char* name)
{
	Class c = texture_there && !strcmp(name, texture_class.name) ? &texture_class : device_there && !strcmp(name, device_class.name) ? &device_class : NULL;
	if (come_after && !--come_after)
		texture_there = device_there = true;
	return c;
}
static int image_of(const void* p, Dl_info* at) { at->dli_fbase = &driver; return p == &texture_class; }

static struct { id texture; region r; const void* data; uint64_t bpr; } upload;  // the message on its way, if texture is set
static int uploads;
static void arrives(void)
{
	if (!upload.texture)
		return;
	uploads++;
	for (uint64_t y = 0; y < upload.r.size[1]; y++)
		memcpy(&upload.texture->bytes[upload.r.origin[1] + y][upload.r.origin[0]], (const char*) upload.data + y * upload.bpr, upload.r.size[0] * 4);
	upload.texture = NULL;
}
static void xpc_connection_send_message(xpc_connection_t c, xpc_object_t m) { (void) c; (void) m; arrives(); }
static xpc_object_t xpc_connection_send_message_with_reply_sync(xpc_connection_t c, xpc_object_t m)
{
	(void) c; (void) m;
	arrives();
	return how == NO_ANSWER ? &error : &dictionary;
}
static void driver_replaces(id t, SEL s, region r, uint64_t level, uint64_t slice, const void* bytes, uint64_t bpr, uint64_t bpi)
{
	(void) s; (void) level; (void) slice; (void) bpi;
	upload.texture = t, upload.r = r, upload.data = bytes, upload.bpr = bpr;
	if (how == SENDS_ONLY)
		xpc_connection_send_message_as_seen(NULL, NULL);
	else
		(how == PAST ? xpc_connection_send_message_with_reply_sync : xpc_connection_send_message_with_reply_sync_as_seen)(NULL, NULL);
	if (how == TWICE)
		xpc_connection_send_message_with_reply_sync_as_seen(NULL, NULL);
}
static struct method replace = { "replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:", "v-replace", (IMP) driver_replaces };
static Method class_getInstanceMethod(Class c, SEL s)
{
	static struct method get[GETTERS];
	CHECK(c == &texture_class);
	if (!strcmp(s, replace.name))
		return &replace;
	for (int i = 0; i < GETTERS; i++)
		if (!strcmp(s, getters[i].name)) {
			static char types[GETTERS][2];
			types[i][0] = getters[i].type;
			get[i].types = types[i];
			return &get[i];
		}
	return NULL;
}
static pf_info info(id d, unsigned long format) { (void) d; return (pf_info) { .flags = format == ETC2 ? BLOCKS : 0, .bytes = format == ETC2 ? 8 : 4 }; }
static void* symbol(void* h, const char* name) { (void) h; return !strcmp(name, "MTLPixelFormatGetInfoForDevice") ? (void*) info : NULL; }

// ---- the app
static void load(bool device, bool texture)  // a dlopen: dyld's callback comes first, before the classes are there
{
	added(NULL, 0);
	device_there |= device, texture_there |= texture;
	shim_rows_load();
}
static image want;
static void rows_of(id t, unsigned from, unsigned to)
{
	for (unsigned y = from; y < to; y++) {
		uint32_t row[SIDE];
		for (unsigned x = 0; x < SIDE; x++)
			row[x] = want[y][x] = (uint32_t) rand();
		const region r = { { 0, y, 0 }, { SIDE, 1, 1 } };
		((replace_fn) replace.imp)(t, replace.name, r, 0, 0, row, sizeof row, 0);
	}
}
// what a test on a phone is told
static bool told(uint64_t uploads, uint64_t sent, const char* why)
{
	uint64_t u, s;
	const char* w = x86sim_texture_rows(&u, &s);
	return u == uploads && s == sent && (why ? w && !strncmp(w, why, strlen(why)) : !w);
}
// uploads there are once another message has gone; the texture has every row by then
static int image_in(id t)
{
	int before = uploads;
	rows_of(t, 0, SIDE);
	xpc_connection_send_message_as_seen(NULL, NULL);
	CHECK(!memcmp(want, t->bytes, sizeof want) && !t->kept);
	return uploads - before;
}

#define ALONE "simshim: rows of an upload go one by one: "
static struct object t;
static void known(void) { memcpy(driver.id.uuid, drivers_read[0], 16); load(true, true); }
static void read_driver(void)
{
	load(false, false);
	CHECK(!shim_rows_on() && told(0, 0, "MTLSimDriver is not loaded"));
	known();
	load(false, false);
	CHECK(shim_rows_on() && told(0, 0, "no row has shown yet"));
	CHECK(image_in(&t) == 2 && told(1, 63, NULL) && image_in(&t) == 1 && image_in(&t) == 1 && told(3, 63 + 2 * SIDE, NULL) && shim_rows_on());
}
static void unread_driver(void) { memcpy(driver.id.uuid, other_id, 16); load(true, true); load(false, false); CHECK(!shim_rows_on() && image_in(&t) == SIDE && told(0, 0, "nobody has read this")); }
static void no_id(void) { driver.h.ncmds = 1; load(true, true); CHECK(image_in(&t) == SIDE); }
static void no_texture_class(void) { load(true, false); load(false, false); CHECK(!shim_rows_on() && image_in(&t) == SIDE); }
static void between_lookups(void)
{
	memcpy(driver.id.uuid, drivers_read[0], 16);
	come_after = 1;
	shim_rows_load();
	CHECK(texture_there);
	shim_rows_load();
	CHECK(shim_rows_on() && image_in(&t) == 2 && image_in(&t) == 1);
}
static void no_driver(void) { load(false, false); load(false, false); CHECK(!shim_rows_on()); }
static void differs(void) { known(); CHECK(image_in(&t) == SIDE && image_in(&t) == SIDE && !shim_rows_on() && told(0, 0, "MTLSimDriver ")); }
static void past(void) { how = PAST; differs(); }
static void sends_only(void) { how = SENDS_ONLY; differs(); }
static void no_answer(void) { how = NO_ANSWER; differs(); }
static void twice(void) { how = TWICE; differs(); }
static void other_textures(void)  // go as before, and do not show how the driver uploads a row
{
	static const struct { int what; uint64_t is; } kinds[] = { { TYPE, 7 }, { FORMAT, FORMAT_GBGR422 }, { FORMAT, ETC2 }, { KEPT, 71 }, { MIPS, 0 }, { ARRAY, 0 },
		{ BUFFER, 1 }, { BACKING, 1 }, { SURFACE, 1 }, { SPARSE, 1 }, { SHAREABLE, 1 } };
	known();
	for (size_t i = 0; i < sizeof kinds / sizeof *kinds; i++) {
		t = plain();
		t.is[kinds[i].what] = kinds[i].is;
		if (kinds[i].is == ETC2)
			t.is[KEPT] = ETC2;
		CHECK(image_in(&t) == SIDE);
		if (kinds[i].what < BUFFER)
			continue;
		struct object view = plain();
		view.is[PARENT] = (uint64_t) (uintptr_t) &t;
		CHECK(image_in(&view) == SIDE);
	}
	CHECK(rows.state == SHIM_ROWS_ASKED);
}

static const struct { const char* name; void (*run)(void); const char* says; } cases[] = {
	{ "a driver that was read", read_driver, "simshim: rows of an upload go together: the first 63 went in one\n" },
	{ "a driver nobody has read", unread_driver, ALONE "nobody has read this MTLSimDriver yet (01234567-89AB-CDEF-FEDC-BA9876543210)\n" },
	{ "a driver without an ID", no_id, ALONE "MTLSimDriver has no LC_UUID\n" },
	{ "a driver without the texture class", no_texture_class, ALONE "MTLSimDriver has no MTLSimTexture\n" },
	{ "a driver another thread loads between two lookups", between_lookups, "simshim: rows of an upload go together: the first 63 went in one\n" },
	{ "a process without a driver", no_driver, "" },
	{ "a driver that sends past us", past, ALONE "MTLSimDriver sent the first row's upload past the interposed functions, or not at once\n" },
	{ "a driver that does not ask for an answer", sends_only, ALONE "MTLSimDriver got no answer to the first row's upload before it went on\n" },
	{ "a driver that gets an error", no_answer, ALONE "MTLSimDriver got no answer to the first row's upload before it went on\n" },
	{ "a driver that sends twice", twice, ALONE "MTLSimDriver sent the first row's upload in more than one message\n" },
	{ "textures whose rows are left alone", other_textures, "" },
};

int main(void)
{
	int bad = 0;
	for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
		fflush(stdout);
		pid_t child = fork();
		if (!child) {
			char said[4096] = "";
			alarm(20);  // (a hang ends the case)
			FILE* f = tmpfile();
			t = plain();
			if (!f || dup2(fileno(f), 2) < 0)
				return 2;
			cases[i].run();
			fflush(stderr);
			rewind(f);
			said[fread(said, 1, sizeof said - 1, f)] = 0;
			CHECK(!strcmp(said, cases[i].says));
			if (failures)
				printf("  in: %s; it said: %s\n", cases[i].name, said);
			fflush(stdout);
			_exit(failures != 0);
		}
		int status;
		bad += waitpid(child, &status, 0) != child || status != 0;
	}
	if (bad)
		return 1;
	printf("simshim_rows_driver_test: PASS\n");
	return 0;
}

// x86Sim: Metal 4 pipeline data sets: Apple's MTL4 pipelines script (the JSON metal-tt and applegpu-nt -N read) and
// its AIR-NT archive (the Mach-O applegpu-nt -N writes and MTL4Archive opens). Plain C, no Objective-C, so the host
// tests build it as it is (tests/metal/native/test_mtl4_archive.py); simshim_mtl4.m turns MTL4 descriptors into the
// trees here. The formats are written down in tests/metal/native/mtl4.md ("Pipeline data sets").
#ifndef SIMSHIM_MTL4_ARCHIVE_H
#define SIMSHIM_MTL4_ARCHIVE_H
#include <stddef.h>
#include <stdint.h>

// A JSON-shaped value. Enumerations are numbers (the JSON writer names them by field, m4v_parse reads names).
enum { M4V_NULL, M4V_BOOL, M4V_INT, M4V_FLT, M4V_STR, M4V_ARR, M4V_OBJ };
typedef struct m4v {
	int t;
	int64_t i;         // BOOL, INT
	double f;          // FLT
	char* s;           // STR
	size_t n, cap;     // ARR, OBJ: items
	struct m4v** v;    // ARR, OBJ: values
	char** k;          // OBJ: keys, in insertion order
} m4v;

m4v* m4v_int(int64_t i);
m4v* m4v_bool(int b);
m4v* m4v_flt(double f);
m4v* m4v_str(const char* s);
m4v* m4v_arr(void);
m4v* m4v_obj(void);
m4v* m4v_set(m4v* o, const char* k, m4v* v);  // takes v (NULL: nothing), replaces an existing key; returns v
m4v* m4v_push(m4v* a, m4v* v);                // takes v
m4v* m4v_get(const m4v* o, const char* k);
m4v* m4v_take(m4v* o, const char* k);         // removes the key, returns its value (the caller's)
m4v* m4v_dup(const m4v* v);
void m4v_free(m4v* v);
int m4v_eq(const m4v* a, const m4v* b);
enum { M4J_SORT = 1, M4J_NAMES = 2 };  // sort object keys; write enumerations by name
char* m4v_json(const m4v* v, int flags);  // malloc'd
// names: enumeration names (by field) become numbers. NULL on a syntax error (err says where).
m4v* m4v_parse(const char* s, size_t n, int names, char* err, size_t errlen);

// The function names a stage, a linked function list or a function group holds, as Apple writes them into a
// descriptor: "__air_resolved__::<name>_<n>" (functions linked across libraries) is <name>.
const char* m4_function_base(const char* name, char* buf, size_t len);

// A pipeline data set: libraries, function descriptors and pipeline descriptors, in the script's form.
// Pipeline kinds are the script's: "render", "compute", "tile_render", "mesh_render".
typedef struct m4set m4set;
m4set* m4set_new(void);
void m4set_free(m4set* s);
// A library: key identifies it (the MTLLibrary), path is where the script says it is (NULL: "<label>.metallib"),
// metallib its bytes (the function hashes the archive's modules carry; NULL: none). Returns its label.
const char* m4set_library(m4set* s, const void* key, const char* path, const char* label_hint, const uint8_t* metallib,
                          size_t len);
// A function descriptor (taken): {"name", "library": label} or {"function_descriptor": label,
// "specialized_name"?, "constant_values"?}. Equal descriptors are one. Returns its label.
const char* m4set_function(m4set* s, m4v* fd);
// The name a function descriptor's function has in a pipeline (a specialized one: its specialized name, else its
// function's), or NULL.
const char* m4set_function_name(const m4set* s, const char* label);
// A function constant's value, as a specialized function descriptor's constant_values entry has it: sets
// "value_type" and "value" of entry from an MTLDataType and the value's bytes. 0, or -1 (no such constant type).
int m4_constant(m4v* entry, uint32_t mtl_data_type, const void* data);
// Libraries added from here on are read for their function hashes only (no AIR_METALLIB UUID): a set that only
// looks pipelines up.
void m4set_hashes_only(m4set* s);
// A pipeline descriptor (taken) of a kind; 1 when new, 0 when the set already holds an equal one, -1 bad kind.
int m4set_pipeline(m4set* s, const char* kind, m4v* desc);
size_t m4set_count(const m4set* s);
char* m4set_script(const m4set* s);  // Apple's MTL4 pipelines script (JSON), malloc'd
m4set* m4set_from_script(const char* json, size_t n, char* err, size_t errlen);
// For tests: the set's pipelines (kind i, j-th): NULL past the end.
const m4v* m4set_pipeline_at(const m4set* s, const char* kind, size_t j);
// For tests: read the metallib bytes of each library whose path is relative to dir (or absolute).
int m4set_load_libraries(m4set* s, const char* dir, char* err, size_t errlen);
// A binary function descriptor (taken): {"function_descriptor": label}, the only field Apple's script takes.
// 1 when new, 0 when the set already holds an equal one, -1 when it names no function descriptor.
int m4set_binary_function(m4set* s, m4v* desc);
size_t m4set_binary_function_count(const m4set* s);
const m4v* m4set_binary_function_at(const m4set* s, size_t i);  // For tests: NULL past the end
// The SHA-256 bitcode hash of a library function descriptor's function (its library has metallib bytes):
// 0, or -1 (a specialized function descriptor, or no hash known).
int m4set_function_hash(const m4set* s, const char* label, uint8_t out[32]);

// The Air.PipelineScript a pipeline descriptor of the set is (what applegpu-nt -N writes into an archive's
// __descriptor section), or NULL and err.
m4v* m4set_air(const m4set* s, const char* kind, const m4v* desc, char* err, size_t errlen);
// The SHA-256 bitcode hashes of the descriptor's stage functions the set knows (library functions of libraries
// with metallib bytes); returns how many (at most max).
int m4set_stage_hashes(const m4set* s, const char* kind, const m4v* desc, uint8_t (*out)[32], int max);

// An AIR-NT archive of the set's pipelines for one GPU (cpusubtype: applegpu_g15g 275, g15s 419, g16g 403,
// g17p 323, g17g 339, g17s 355; 0 when unknown): descriptors and modules, no GPU code. 0 and *out malloc'd, or -1 and err.
int m4set_archive(const m4set* s, uint32_t cpusubtype, uint32_t platform, uint32_t minos, uint8_t** out, size_t* len,
                  char* err, size_t errlen);

// An archive read: the pipelines of every GPU slice (thin AIR-NT Mach-O, fat or Metal's universal container).
typedef struct m4arch m4arch;
m4arch* m4arch_read(const uint8_t* data, size_t len, char* err, size_t errlen);
void m4arch_free(m4arch* a);
size_t m4arch_count(const m4arch* a);
const m4v* m4arch_air(const m4arch* a, size_t i);    // its Air.PipelineScript, as decoded
size_t m4arch_slices(const m4arch* a);
// The pipeline an Air.PipelineScript and its stage function hashes name: its index, or -1.
long m4arch_find(const m4arch* a, const m4v* air, const uint8_t (*hashes)[32], int nh);
// Binary functions (visible functions an Air.FunctionScript describes) of every slice, by module hash.
size_t m4arch_function_count(const m4arch* a);
long m4arch_find_function(const m4arch* a, const uint8_t hash[32]);
// The form m4arch_find compares (for tests and messages): malloc'd JSON.
char* m4_air_canonical(const m4v* air);

// Air.PipelineScript flatbuffers ("AIRP")
uint8_t* m4_airp_encode(const m4v* script, size_t* len);
m4v* m4_airp_decode(const uint8_t* data, size_t len, char* err, size_t errlen);

// A copy (malloc'd, n bytes, every offset kept) of metallib `d` that lists only its function named `name`; *index: its
// index in `d`. NULL and `err`: not a metallib, a malformed function list, no such function.
uint8_t* m4_metallib_one(const uint8_t* d, size_t n, const char* name, long* index, char* err, size_t errlen);

void m4_sha256(const void* data, size_t len, uint8_t out[32]);
void m4_md5(const void* data, size_t len, uint8_t out[16]);
#endif

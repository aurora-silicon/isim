// m4tool: host/simshim/compat/simshim_mtl4_archive.c (MTL4 pipelines scripts and archives) on the host, for
// test_mtl4_archive.py. Every command prints JSON.
//   m4tool script SCRIPT                    the script as m4set_script writes it back
//   m4tool air SCRIPT                       one line a pipeline: {"kind", "air", "canonical"}
//   m4tool encode SCRIPT OUTDIR             OUTDIR/<n>.airp: each pipeline's Air.PipelineScript flatbuffer
//   m4tool airp FILE...                     one line a file: {"air", "canonical"} of the Air.PipelineScript in it
//   m4tool libraries [HINT=]FILE...         the libraries part of the script after m4set_library of each FILE (a
//                                           FILE given twice is one library), with HINT as its label hint
//   m4tool constant MTLDATATYPE HEX         the constant_values entry of a value of that MTLDataType (its bytes)
//   m4tool archive SCRIPT LIBDIR OUT SUB    an AIR-NT archive (cpusubtype SUB) of the script's pipelines
//   m4tool read ARCHIVE                     {"slices", "pipelines": [{"canonical", "air"}], "functions"}
//   m4tool find ARCHIVE SCRIPT LIBDIR       one line: the archive's pipeline index of each of the script's, or -1
//   m4tool find-functions ARCHIVE SCRIPT LIBDIR
//                                           one line: the archive's binary function index of each of the
//                                           script's binary functions, -1 (none), or -2 (its hash is unknown)
//   m4tool one METALLIB NAME OUT           OUT: METALLIB listing only its function NAME (m4_metallib_one); one
//                                           line: {"index"}, the function's index in METALLIB
#include "simshim_mtl4_archive.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* const kinds[] = {"compute", "render", "tile_render", "mesh_render"};

static uint8_t* slurp(const char* path, size_t* n)
{
	FILE* f = fopen(path, "rb");
	if (!f) {
		fprintf(stderr, "m4tool: cannot open %s\n", path);
		exit(2);
	}
	uint8_t* d = NULL;
	size_t cap = 0;
	*n = 0;
	for (;;) {
		if (*n == cap) d = realloc(d, cap = cap ? cap * 2 : 65536);
		size_t r = fread(d + *n, 1, cap - *n, f);
		if (!r) break;
		*n += r;
	}
	fclose(f);
	return d;
}

static m4set* load(const char* path, const char* libdir)
{
	size_t n;
	uint8_t* d = slurp(path, &n);
	char err[256];
	m4set* s = m4set_from_script((const char*)d, n, err, sizeof err);
	free(d);
	if (!s) {
		fprintf(stderr, "m4tool: %s: %s\n", path, err);
		exit(2);
	}
	if (libdir && m4set_load_libraries(s, libdir, err, sizeof err)) {
		fprintf(stderr, "m4tool: %s\n", err);
		exit(2);
	}
	return s;
}

static void die(const char* what, const char* err)
{
	fprintf(stderr, "m4tool: %s: %s\n", what, err);
	exit(1);
}

int main(int argc, char** argv)
{
	if (argc < 3) {
		fprintf(stderr, "usage: m4tool script|air|encode|airp|libraries|constant|archive|read|find|find-functions|one ...\n");
		return 2;
	}
	const char* cmd = argv[1];
	char err[256];
	if (!strcmp(cmd, "script")) {
		m4set* s = load(argv[2], NULL);
		char* j = m4set_script(s);
		puts(j);
		free(j);
		m4set_free(s);
		return 0;
	}
	if (!strcmp(cmd, "air") || (!strcmp(cmd, "encode") && argc == 4)) {
		m4set* s = load(argv[2], NULL);
		int n = 0;
		for (int k = 0; k < 4; k++)
			for (size_t j = 0;; j++) {
				const m4v* d = m4set_pipeline_at(s, kinds[k], j);
				if (!d) break;
				m4v* air = m4set_air(s, kinds[k], d, err, sizeof err);
				if (!air) die(kinds[k], err);
				if (!strcmp(cmd, "air")) {
					char* a = m4v_json(air, M4J_SORT);
					char* c = m4_air_canonical(air);
					printf("{\"kind\": \"%s\", \"air\": %s, \"canonical\": %s}\n", kinds[k], a, c);
					free(a);
					free(c);
				} else {
					size_t len;
					uint8_t* b = m4_airp_encode(air, &len);
					char p[4096];
					snprintf(p, sizeof p, "%s/%d.airp", argv[3], n++);
					FILE* f = fopen(p, "wb");
					if (!f || fwrite(b, 1, len, f) != len) die(p, "cannot write");
					fclose(f);
					free(b);
				}
				m4v_free(air);
			}
		m4set_free(s);
		return 0;
	}
	if (!strcmp(cmd, "airp")) {
		for (int i = 2; i < argc; i++) {
			size_t n;
			uint8_t* d = slurp(argv[i], &n);
			m4v* v = m4_airp_decode(d, n, err, sizeof err);
			free(d);
			if (!v) die(argv[i], err);
			char* j = m4v_json(v, M4J_SORT);
			char* c = m4_air_canonical(v);
			printf("{\"air\": %s, \"canonical\": %s}\n", j, c);
			free(j);
			free(c);
			m4v_free(v);
		}
		return 0;
	}
	if (!strcmp(cmd, "libraries")) {
		m4set* s = m4set_new();
		const char* files[64];
		int nf = 0;
		for (int i = 2; i < argc && nf < 64; i++) {
			char* eq = strchr(argv[i], '=');
			const char* hint = NULL;
			const char* file = argv[i];
			if (eq) {
				*eq = 0;
				hint = argv[i];
				file = eq + 1;
			}
			const void* key = file;  // a file given again: the first one's key
			for (int j = 0; j < nf; j++)
				if (!strcmp(files[j], file)) {
					key = files[j];
					break;
				}
			files[nf++] = file;
			size_t n;
			uint8_t* d = slurp(file, &n);
			m4set_library(s, key, NULL, hint, d, n);
			free(d);
		}
		char* j = m4set_script(s);
		puts(j);
		free(j);
		m4set_free(s);
		return 0;
	}
	if (!strcmp(cmd, "constant") && argc == 4) {
		uint8_t b[256];
		size_t n = strlen(argv[3]) / 2;
		if (n > sizeof b) die("constant", "too long");
		for (size_t i = 0; i < n; i++) {
			unsigned x;
			if (sscanf(argv[3] + 2 * i, "%2x", &x) != 1) die("constant", "bad hex");
			b[i] = (uint8_t)x;
		}
		m4v* e = m4v_obj();
		if (m4_constant(e, (uint32_t)strtoul(argv[2], NULL, 0), b)) die("constant", "no such type");
		char* j = m4v_json(e, 0);
		puts(j);
		free(j);
		m4v_free(e);
		return 0;
	}
	if (!strcmp(cmd, "archive") && argc == 6) {
		m4set* s = load(argv[2], argv[3]);
		uint8_t* out;
		size_t len;
		if (m4set_archive(s, (uint32_t)strtoul(argv[5], NULL, 0), 1, 0x1b0300, &out, &len, err, sizeof err))
			die("archive", err);
		FILE* f = fopen(argv[4], "wb");
		if (!f || fwrite(out, 1, len, f) != len) die(argv[4], "cannot write");
		fclose(f);
		free(out);
		m4set_free(s);
		return 0;
	}
	if (!strcmp(cmd, "read")) {
		size_t n;
		uint8_t* d = slurp(argv[2], &n);
		m4arch* a = m4arch_read(d, n, err, sizeof err);
		free(d);
		if (!a) die(argv[2], err);
		printf("{\"slices\": %zu, \"pipelines\": [", m4arch_slices(a));
		for (size_t i = 0; i < m4arch_count(a); i++) {
			char* c = m4_air_canonical(m4arch_air(a, i));
			char* j = m4v_json(m4arch_air(a, i), M4J_SORT);
			printf("%s{\"canonical\": %s, \"air\": %s}", i ? ", " : "", c, j);
			free(c);
			free(j);
		}
		printf("], \"functions\": %zu}\n", m4arch_function_count(a));
		m4arch_free(a);
		return 0;
	}
	if (!strcmp(cmd, "find-functions") && argc == 5) {
		size_t n;
		uint8_t* d = slurp(argv[2], &n);
		m4arch* a = m4arch_read(d, n, err, sizeof err);
		free(d);
		if (!a) die(argv[2], err);
		m4set* s = load(argv[3], argv[4]);
		printf("[");
		for (size_t j = 0; j < m4set_binary_function_count(s); j++) {
			const char* label = m4v_get(m4set_binary_function_at(s, j), "function_descriptor")->s;
			uint8_t h[32];
			long hit = m4set_function_hash(s, label, h) ? -2 : m4arch_find_function(a, h);
			printf("%s%ld", j ? ", " : "", hit);
		}
		printf("]\n");
		m4set_free(s);
		m4arch_free(a);
		return 0;
	}
	if (!strcmp(cmd, "one") && argc == 5) {
		size_t n;
		uint8_t* d = slurp(argv[2], &n);
		long index;
		uint8_t* out = m4_metallib_one(d, n, argv[3], &index, err, sizeof err);
		free(d);
		if (!out) die(argv[2], err);
		FILE* f = fopen(argv[4], "wb");
		if (!f) die(argv[4], "cannot open");
		size_t w = fwrite(out, 1, n, f);
		if (fclose(f) || w != n) die(argv[4], "cannot write");
		free(out);
		printf("{\"index\": %ld}\n", index);
		return 0;
	}
	if (!strcmp(cmd, "find") && argc == 5) {
		size_t n;
		uint8_t* d = slurp(argv[2], &n);
		m4arch* a = m4arch_read(d, n, err, sizeof err);
		free(d);
		if (!a) die(argv[2], err);
		m4set* s = load(argv[3], argv[4]);
		printf("[");
		int first = 1;
		for (int k = 0; k < 4; k++)
			for (size_t j = 0;; j++) {
				const m4v* desc = m4set_pipeline_at(s, kinds[k], j);
				if (!desc) break;
				m4v* air = m4set_air(s, kinds[k], desc, err, sizeof err);
				if (!air) die(kinds[k], err);
				uint8_t h[3][32];
				int nh = m4set_stage_hashes(s, kinds[k], desc, h, 3);
				printf("%s%ld", first ? "" : ", ", m4arch_find(a, air, (const uint8_t(*)[32])h, nh));
				first = 0;
				m4v_free(air);
			}
		printf("]\n");
		m4set_free(s);
		m4arch_free(a);
		return 0;
	}
	fprintf(stderr, "m4tool: bad command %s\n", cmd);
	return 2;
}

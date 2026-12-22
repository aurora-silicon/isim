// x86Sim: Metal 4 pipeline data sets (simshim_mtl4_archive.h): the MTL4 pipelines script, the Air.PipelineScript
// and Air.FunctionScript descriptors applegpu-nt makes of it, and the AIR-NT archive that holds them.
// tests/metal/native/mtl4.md ("Pipeline data sets") says what each table is and what x86Sim writes and reads.
#include "simshim_mtl4_archive.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void* xrealloc(void* p, size_t n)
{
	void* q = realloc(p, n ? n : 1);
	if (!q) abort();
	return q;
}

static char* xstrdup(const char* s)
{
	size_t n = strlen(s) + 1;
	char* d = xrealloc(NULL, n);
	memcpy(d, s, n);
	return d;
}

static void seterr(char* err, size_t len, const char* fmt, ...) __attribute__((format(printf, 3, 4)));
static void seterr(char* err, size_t len, const char* fmt, ...)
{
	if (!err || !len) return;
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(err, len, fmt, ap);
	va_end(ap);
}

// ---------------------------------------------------------------------------------------------------------------
// Values

static m4v* mk(int t)
{
	m4v* v = calloc(1, sizeof *v);
	if (!v) abort();
	v->t = t;
	return v;
}
m4v* m4v_int(int64_t i)
{
	m4v* v = mk(M4V_INT);
	v->i = i;
	return v;
}
m4v* m4v_bool(int b)
{
	m4v* v = mk(M4V_BOOL);
	v->i = b != 0;
	return v;
}
m4v* m4v_flt(double f)
{
	m4v* v = mk(M4V_FLT);
	v->f = f;
	return v;
}
m4v* m4v_str(const char* s)
{
	m4v* v = mk(M4V_STR);
	v->s = xstrdup(s ? s : "");
	return v;
}
m4v* m4v_arr(void) { return mk(M4V_ARR); }
m4v* m4v_obj(void) { return mk(M4V_OBJ); }

static void grow(m4v* v)
{
	if (v->n < v->cap) return;
	v->cap = v->cap ? v->cap * 2 : 8;
	v->v = xrealloc(v->v, v->cap * sizeof *v->v);
	if (v->t == M4V_OBJ) v->k = xrealloc(v->k, v->cap * sizeof *v->k);
}

m4v* m4v_set(m4v* o, const char* k, m4v* v)
{
	if (!v) return NULL;
	if (!o || o->t != M4V_OBJ) {
		m4v_free(v);
		return NULL;
	}
	for (size_t i = 0; i < o->n; i++)
		if (!strcmp(o->k[i], k)) {
			m4v_free(o->v[i]);
			o->v[i] = v;
			return v;
		}
	grow(o);
	o->k[o->n] = xstrdup(k);
	o->v[o->n++] = v;
	return v;
}

m4v* m4v_push(m4v* a, m4v* v)
{
	if (!v) return NULL;
	if (!a || a->t != M4V_ARR) {
		m4v_free(v);
		return NULL;
	}
	grow(a);
	a->v[a->n++] = v;
	return v;
}

m4v* m4v_get(const m4v* o, const char* k)
{
	if (!o || o->t != M4V_OBJ) return NULL;
	for (size_t i = 0; i < o->n; i++)
		if (!strcmp(o->k[i], k)) return o->v[i];
	return NULL;
}

m4v* m4v_take(m4v* o, const char* k)
{
	if (!o || o->t != M4V_OBJ) return NULL;
	for (size_t i = 0; i < o->n; i++)
		if (!strcmp(o->k[i], k)) {
			m4v* v = o->v[i];
			free(o->k[i]);
			memmove(o->k + i, o->k + i + 1, (o->n - i - 1) * sizeof *o->k);
			memmove(o->v + i, o->v + i + 1, (o->n - i - 1) * sizeof *o->v);
			o->n--;
			return v;
		}
	return NULL;
}

m4v* m4v_dup(const m4v* v)
{
	if (!v) return NULL;
	m4v* d = mk(v->t);
	d->i = v->i;
	d->f = v->f;
	if (v->s) d->s = xstrdup(v->s);
	for (size_t i = 0; i < v->n; i++) {
		if (v->t == M4V_OBJ)
			m4v_set(d, v->k[i], m4v_dup(v->v[i]));
		else
			m4v_push(d, m4v_dup(v->v[i]));
	}
	return d;
}

void m4v_free(m4v* v)
{
	if (!v) return;
	for (size_t i = 0; i < v->n; i++) {
		m4v_free(v->v[i]);
		if (v->k) free(v->k[i]);
	}
	free(v->v);
	free(v->k);
	free(v->s);
	free(v);
}

static int is_num(const m4v* v) { return v && (v->t == M4V_INT || v->t == M4V_BOOL || v->t == M4V_FLT); }
static double num(const m4v* v) { return v->t == M4V_FLT ? v->f : (double)v->i; }

int m4v_eq(const m4v* a, const m4v* b)
{
	if (!a || !b) return a == b;
	if (is_num(a) && is_num(b)) {
		if (a->t != M4V_FLT && b->t != M4V_FLT) return a->i == b->i;
		return num(a) == num(b);
	}
	if (a->t != b->t) return 0;
	switch (a->t) {
	case M4V_NULL: return 1;
	case M4V_STR: return !strcmp(a->s, b->s);
	case M4V_ARR:
		if (a->n != b->n) return 0;
		for (size_t i = 0; i < a->n; i++)
			if (!m4v_eq(a->v[i], b->v[i])) return 0;
		return 1;
	case M4V_OBJ:
		if (a->n != b->n) return 0;
		for (size_t i = 0; i < a->n; i++)
			if (!m4v_eq(a->v[i], m4v_get(b, a->k[i]))) return 0;
		return 1;
	}
	return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Enumerations, named as the script and Apple's descriptors name them (the public Metal names without the type
// prefix). A value with no name is written as a number, which the script's parser takes too.

typedef struct {
	const char* values;  // "Name=value Name=value ..."
	int flags;           // a bit set: an unnamed value is written as its named bits, space-separated
} m4enum;

static const m4enum E_PIXEL = {
	"Invalid=0 A8Unorm=1 R8Unorm=10 R8Unorm_sRGB=11 R8Snorm=12 R8Uint=13 R8Sint=14 R16Unorm=20 R16Snorm=22 "
	"R16Uint=23 R16Sint=24 R16Float=25 RG8Unorm=30 RG8Unorm_sRGB=31 RG8Snorm=32 RG8Uint=33 RG8Sint=34 "
	"B5G6R5Unorm=40 A1BGR5Unorm=41 ABGR4Unorm=42 BGR5A1Unorm=43 RGB8Unorm=45 RGB8Snorm=46 RGB8Uint=47 RGB8Sint=48 "
	"R32Uint=53 R32Sint=54 R32Float=55 RG16Unorm=60 RG16Snorm=62 RG16Uint=63 RG16Sint=64 RG16Float=65 "
	"RGBA8Unorm=70 RGBA8Unorm_sRGB=71 RGBA8Snorm=72 RGBA8Uint=73 RGBA8Sint=74 BGRA8Unorm=80 BGRA8Unorm_sRGB=81 "
	"RGB10A2Unorm=90 RGB10A2Uint=91 RG11B10Float=92 RGB9E5Float=93 BGR10A2Unorm=94 BGR10_XR=554 BGR10_XR_sRGB=555 "
	"RGB16Unorm=95 RGB16Snorm=96 RGB16Uint=97 RGB16Sint=98 RGB16Float=99 RG32Uint=103 RG32Sint=104 RG32Float=105 "
	"RGBA16Unorm=110 RGBA16Snorm=112 RGBA16Uint=113 RGBA16Sint=114 RGBA16Float=115 BGRA10_XR=552 "
	"BGRA10_XR_sRGB=553 RGB32Uint=120 RGB32Sint=121 RGB32Float=122 RGBA32Uint=123 RGBA32Sint=124 RGBA32Float=125 "
	"BC1_RGBA=130 BC1_RGBA_sRGB=131 BC2_RGBA=132 BC2_RGBA_sRGB=133 BC3_RGBA=134 BC3_RGBA_sRGB=135 BC4_RUnorm=140 "
	"BC4_RSnorm=141 BC5_RGUnorm=142 BC5_RGSnorm=143 BC6H_RGBFloat=150 BC6H_RGBUfloat=151 BC7_RGBAUnorm=152 "
	"BC7_RGBAUnorm_sRGB=153 PVRTC_RGB_2BPP=160 PVRTC_RGB_2BPP_sRGB=161 PVRTC_RGB_4BPP=162 PVRTC_RGB_4BPP_sRGB=163 "
	"PVRTC_RGBA_2BPP=164 PVRTC_RGBA_2BPP_sRGB=165 PVRTC_RGBA_4BPP=166 PVRTC_RGBA_4BPP_sRGB=167 EAC_R11Unorm=170 "
	"EAC_R11Snorm=172 EAC_RG11Unorm=174 EAC_RG11Snorm=176 EAC_RGBA8=178 EAC_RGBA8_sRGB=179 ETC2_RGB8=180 "
	"ETC2_RGB8_sRGB=181 ETC2_RGB8A1=182 ETC2_RGB8A1_sRGB=183 ASTC_4x4_sRGB=186 ASTC_5x4_sRGB=187 ASTC_5x5_sRGB=188 "
	"ASTC_6x5_sRGB=189 ASTC_6x6_sRGB=190 ASTC_8x5_sRGB=192 ASTC_8x6_sRGB=193 ASTC_8x8_sRGB=194 ASTC_10x5_sRGB=195 "
	"ASTC_10x6_sRGB=196 ASTC_10x8_sRGB=197 ASTC_10x10_sRGB=198 ASTC_12x10_sRGB=199 ASTC_12x12_sRGB=200 "
	"ASTC_4x4_LDR=204 ASTC_5x4_LDR=205 ASTC_5x5_LDR=206 ASTC_6x5_LDR=207 ASTC_6x6_LDR=208 ASTC_8x5_LDR=210 "
	"ASTC_8x6_LDR=211 ASTC_8x8_LDR=212 ASTC_10x5_LDR=213 ASTC_10x6_LDR=214 ASTC_10x8_LDR=215 ASTC_10x10_LDR=216 "
	"ASTC_12x10_LDR=217 ASTC_12x12_LDR=218 ASTC_4x4_HDR=222 ASTC_5x4_HDR=223 ASTC_5x5_HDR=224 ASTC_6x5_HDR=225 "
	"ASTC_6x6_HDR=226 ASTC_8x5_HDR=228 ASTC_8x6_HDR=229 ASTC_8x8_HDR=230 ASTC_10x5_HDR=231 ASTC_10x6_HDR=232 "
	"ASTC_10x8_HDR=233 ASTC_10x10_HDR=234 ASTC_12x10_HDR=235 ASTC_12x12_HDR=236 GBGR422=240 BGRG422=241 "
	"Depth16Unorm=250 Depth32Float=252 Stencil8=253 Depth24Unorm_Stencil8=255 Depth32Float_Stencil8=260 "
	"X32_Stencil8=261 X24_Stencil8=262 Unspecialized=263 AnyDepth=651 AnyStencil=652",
	0};
static const m4enum E_VERTEX_FORMAT = {
	"Invalid=0 UChar2=1 UChar3=2 UChar4=3 Char2=4 Char3=5 Char4=6 UChar2Normalized=7 UChar3Normalized=8 "
	"UChar4Normalized=9 Char2Normalized=10 Char3Normalized=11 Char4Normalized=12 UShort2=13 UShort3=14 UShort4=15 "
	"Short2=16 Short3=17 Short4=18 UShort2Normalized=19 UShort3Normalized=20 UShort4Normalized=21 "
	"Short2Normalized=22 Short3Normalized=23 Short4Normalized=24 Half2=25 Half3=26 Half4=27 Float=28 Float2=29 "
	"Float3=30 Float4=31 Int=32 Int2=33 Int3=34 Int4=35 UInt=36 UInt2=37 UInt3=38 UInt4=39 Int1010102Normalized=40 "
	"UInt1010102Normalized=41 UChar4Normalized_BGRA=42 UChar=45 Char=46 UCharNormalized=47 CharNormalized=48 "
	"UShort=49 Short=50 UShortNormalized=51 ShortNormalized=52 Half=53 FloatRG11B10=54 FloatRGB9E5=55",
	0};
static const m4enum E_STEP = {"Constant=0 PerVertex=1 PerInstance=2 PerPatch=3 PerPatchControlPoint=4", 0};
static const m4enum E_WRITE_MASK = {"None=0 Alpha=1 Blue=2 Green=4 Red=8 All=15 Unspecialized=16", 1};
static const m4enum E_BLEND_STATE = {"Disabled=0 Enabled=1 Unspecialized=2", 0};
static const m4enum E_BLEND_OP = {"Add=0 Subtract=1 ReverseSubtract=2 Min=3 Max=4 Unspecialized=5", 0};
static const m4enum E_BLEND_FACTOR = {
	"Zero=0 One=1 SourceColor=2 OneMinusSourceColor=3 SourceAlpha=4 OneMinusSourceAlpha=5 DestinationColor=6 "
	"OneMinusDestinationColor=7 DestinationAlpha=8 OneMinusDestinationAlpha=9 SourceAlphaSaturated=10 BlendColor=11 "
	"OneMinusBlendColor=12 BlendAlpha=13 OneMinusBlendAlpha=14 Source1Color=15 OneMinusSource1Color=16 "
	"Source1Alpha=17 OneMinusSource1Alpha=18 Unspecialized=19",
	0};
static const m4enum E_TOPOLOGY = {"Unspecified=0 Point=1 Line=2 Triangle=3", 0};
static const m4enum E_ON_OFF = {"Disabled=0 Enabled=1", 0};
static const m4enum E_MAPPING = {"Identity=0 Inherited=1", 0};
static const m4enum E_VALIDATION = {"Default=0 Disabled=1 Enabled=2", 0};
static const m4enum E_REFLECTION = {"None=0 BindingInfo=1 BufferTypeInfo=2 BuiltInArguments=65536", 1};
static const m4enum E_PROGRESS = {"Automatic=0 Weak=1 SIMDGroupParallel=2", 0};
static const m4enum E_CONTENTION = {"Automatic=0 None=1", 0};
static const m4enum E_LOGIC = {
	"Clear=0 Set=1 Copy=2 InverseCopy=3 Noop=4 Inverse=5 And=6 Nand=7 Or=8 Nor=9 Xor=10 Equiv=11 RevAnd=12 "
	"InvAnd=13 RevOr=14 InvOr=15",
	0};
static const m4enum E_COMPARE = {"Never=0 Less=1 Equal=2 LessEqual=3 Greater=4 NotEqual=5 GreaterEqual=6 Always=7", 0};
static const m4enum E_GENERATOR = {"Unspecified=0 NativeTranslator=1 MetalFramework=2", 0};

static const struct {
	const char* field;
	const m4enum* e;
} enum_fields[] = {
	{"pixel_format", &E_PIXEL},
	{"depth_attachment_pixel_format", &E_PIXEL},
	{"stencil_attachment_pixel_format", &E_PIXEL},
	{"format", &E_VERTEX_FORMAT},
	{"step_function", &E_STEP},
	{"write_mask", &E_WRITE_MASK},
	{"blending_state", &E_BLEND_STATE},
	{"blending_enabled", &E_BLEND_STATE},
	{"alpha_blend_operation", &E_BLEND_OP},
	{"rgb_blend_operation", &E_BLEND_OP},
	{"destination_alpha_blend_factor", &E_BLEND_FACTOR},
	{"destination_rgb_blend_factor", &E_BLEND_FACTOR},
	{"source_alpha_blend_factor", &E_BLEND_FACTOR},
	{"source_rgb_blend_factor", &E_BLEND_FACTOR},
	{"input_primitive_topology", &E_TOPOLOGY},
	{"alpha_to_coverage_state", &E_ON_OFF},
	{"alpha_to_coverage_enabled", &E_ON_OFF},
	{"alpha_to_one_state", &E_ON_OFF},
	{"alpha_to_one_enabled", &E_ON_OFF},
	{"support_indirect_command_buffers", &E_ON_OFF},
	{"color_attachment_mapping_state", &E_MAPPING},
	{"shader_validation", &E_VALIDATION},
	{"shader_reflection", &E_REFLECTION},
	{"forward_progress_usage", &E_PROGRESS},
	{"contention_relief", &E_CONTENTION},
	{"logic_operation", &E_LOGIC},
	{"alpha_test_function", &E_COMPARE},
	{"generator", &E_GENERATOR},
};

static const m4enum* enum_of(const char* field)
{
	if (!field) return NULL;
	for (size_t i = 0; i < sizeof enum_fields / sizeof *enum_fields; i++)
		if (!strcmp(enum_fields[i].field, field)) return enum_fields[i].e;
	return NULL;
}

// The name of a value, into buf: 1, or 0 (none)
static int enum_name(const m4enum* e, int64_t v, char* buf, size_t len)
{
	for (const char* p = e->values; *p;) {
		const char* eq = strchr(p, '=');
		const char* end = strchr(p, ' ');
		if (!end) end = p + strlen(p);
		if (eq && eq < end && strtoll(eq + 1, NULL, 10) == v && (size_t)(eq - p) < len) {
			memcpy(buf, p, eq - p);
			buf[eq - p] = 0;
			return 1;
		}
		p = *end ? end + 1 : end;
	}
	return 0;
}

static int enum_value(const m4enum* e, const char* name, size_t n, int64_t* v)
{
	for (const char* p = e->values; *p;) {
		const char* eq = strchr(p, '=');
		const char* end = strchr(p, ' ');
		if (!end) end = p + strlen(p);
		if (eq && eq < end && (size_t)(eq - p) == n && !memcmp(p, name, n)) {
			*v = strtoll(eq + 1, NULL, 10);
			return 1;
		}
		p = *end ? end + 1 : end;
	}
	return 0;
}

// A bit set's value from "A B C", or a plain enumeration's from its name
static int enum_parse(const m4enum* e, const char* s, int64_t* v)
{
	if (!e->flags) return enum_value(e, s, strlen(s), v);
	int64_t acc = 0;
	int any = 0;
	for (const char* p = s; *p;) {
		while (*p == ' ') p++;
		const char* q = p;
		while (*q && *q != ' ') q++;
		if (q == p) break;
		int64_t b;
		if (!enum_value(e, p, q - p, &b)) return 0;
		acc |= b;
		any = 1;
		p = q;
	}
	*v = acc;
	return any;
}

// ---------------------------------------------------------------------------------------------------------------
// JSON

typedef struct {
	char* p;
	size_t n, cap;
} sbuf;

static void sb_put(sbuf* b, const void* s, size_t n)
{
	if (b->n + n + 1 > b->cap) {
		while (b->n + n + 1 > b->cap) b->cap = b->cap ? b->cap * 2 : 256;
		b->p = xrealloc(b->p, b->cap);
	}
	memcpy(b->p + b->n, s, n);
	b->n += n;
	b->p[b->n] = 0;
}
static void sb_s(sbuf* b, const char* s) { sb_put(b, s, strlen(s)); }
static void sb_f(sbuf* b, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
static void sb_f(sbuf* b, const char* fmt, ...)
{
	char tmp[128];
	va_list ap;
	va_start(ap, fmt);
	int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
	va_end(ap);
	if (n > 0) sb_put(b, tmp, (size_t)n < sizeof tmp ? (size_t)n : sizeof tmp - 1);
}

static void sb_jstr(sbuf* b, const char* s)
{
	sb_s(b, "\"");
	for (const unsigned char* p = (const unsigned char*)s; *p; p++) {
		if (*p == '"' || *p == '\\') {
			char e[2] = {'\\', (char)*p};
			sb_put(b, e, 2);
		} else if (*p < 0x20)
			sb_f(b, "\\u%04x", *p);
		else
			sb_put(b, p, 1);
	}
	sb_s(b, "\"");
}

static void json_val(sbuf* b, const m4v* v, const char* field, int flags)
{
	if (!v) {
		sb_s(b, "null");
		return;
	}
	const m4enum* e = (flags & M4J_NAMES) ? enum_of(field) : NULL;
	char name[64];
	switch (v->t) {
	case M4V_NULL: sb_s(b, "null"); break;
	case M4V_BOOL: sb_s(b, v->i ? "true" : "false"); break;
	case M4V_INT:
		if (e && enum_name(e, v->i, name, sizeof name)) {
			sb_jstr(b, name);
		} else if (e && e->flags && v->i > 0) {  // the named bits, if every bit has a name
			sbuf t = {0};
			int64_t rest = v->i;
			for (int bit = 0; bit < 63 && rest; bit++) {
				int64_t m = (int64_t)1 << bit;
				if (!(rest & m)) continue;
				if (!enum_name(e, m, name, sizeof name)) break;
				if (t.n) sb_s(&t, " ");
				sb_s(&t, name);
				rest &= ~m;
			}
			if (!rest)
				sb_jstr(b, t.p);
			else
				sb_f(b, "%lld", (long long)v->i);
			free(t.p);
		} else if (v->i < 0 && field && !strcmp(field, "stride"))  // MTLBufferLayoutStrideDynamic
			sb_f(b, "%llu", (unsigned long long)v->i);
		else
			sb_f(b, "%lld", (long long)v->i);
		break;
	case M4V_FLT: {
		char t[48];
		snprintf(t, sizeof t, "%.9g", isfinite(v->f) ? v->f : 0.0);
		sb_s(b, t);
		if (!strpbrk(t, ".eEn")) sb_s(b, ".0");
		break;
	}
	case M4V_STR: sb_jstr(b, v->s); break;
	case M4V_ARR:
		sb_s(b, "[");
		for (size_t i = 0; i < v->n; i++) {
			if (i) sb_s(b, ", ");
			json_val(b, v->v[i], field, flags);
		}
		sb_s(b, "]");
		break;
	case M4V_OBJ: {
		size_t* order = xrealloc(NULL, (v->n + 1) * sizeof *order);
		for (size_t i = 0; i < v->n; i++) order[i] = i;
		if (flags & M4J_SORT)  // insertion sort on keys (objects are small)
			for (size_t i = 1; i < v->n; i++)
				for (size_t j = i; j > 0 && strcmp(v->k[order[j - 1]], v->k[order[j]]) > 0; j--) {
					size_t t = order[j];
					order[j] = order[j - 1];
					order[j - 1] = t;
				}
		sb_s(b, "{");
		for (size_t i = 0; i < v->n; i++) {
			if (i) sb_s(b, ", ");
			sb_jstr(b, v->k[order[i]]);
			sb_s(b, ": ");
			json_val(b, v->v[order[i]], v->k[order[i]], flags);
		}
		sb_s(b, "}");
		free(order);
		break;
	}
	}
}

char* m4v_json(const m4v* v, int flags)
{
	sbuf b = {0};
	json_val(&b, v, NULL, flags);
	return b.p ? b.p : xstrdup("");
}

typedef struct {
	const char* s;
	size_t n, at;
	int names, depth;
	char* err;
	size_t errlen;
	int bad;
} jp;

static void jp_ws(jp* p)
{
	while (p->at < p->n && (p->s[p->at] == ' ' || p->s[p->at] == '\t' || p->s[p->at] == '\n' || p->s[p->at] == '\r'))
		p->at++;
}

static m4v* jp_fail(jp* p, const char* what)
{
	if (!p->bad) seterr(p->err, p->errlen, "JSON: %s at byte %zu", what, p->at);
	p->bad = 1;
	return NULL;
}

static char* jp_string(jp* p)
{
	sbuf b = {0};
	p->at++;  // "
	while (p->at < p->n && p->s[p->at] != '"') {
		char c = p->s[p->at++];
		if (c != '\\') {
			sb_put(&b, &c, 1);
			continue;
		}
		if (p->at >= p->n) break;
		c = p->s[p->at++];
		switch (c) {
		case 'n': sb_s(&b, "\n"); break;
		case 't': sb_s(&b, "\t"); break;
		case 'r': sb_s(&b, "\r"); break;
		case 'b': sb_s(&b, "\b"); break;
		case 'f': sb_s(&b, "\f"); break;
		case 'u': {
			if (p->at + 4 > p->n) break;
			char hex[5] = {0};
			memcpy(hex, p->s + p->at, 4);
			p->at += 4;
			unsigned u = (unsigned)strtoul(hex, NULL, 16);
			char o[3];
			if (u < 0x80) {
				o[0] = (char)u;
				sb_put(&b, o, 1);
			} else if (u < 0x800) {
				o[0] = (char)(0xc0 | (u >> 6));
				o[1] = (char)(0x80 | (u & 0x3f));
				sb_put(&b, o, 2);
			} else {
				o[0] = (char)(0xe0 | (u >> 12));
				o[1] = (char)(0x80 | ((u >> 6) & 0x3f));
				o[2] = (char)(0x80 | (u & 0x3f));
				sb_put(&b, o, 3);
			}
			break;
		}
		default: sb_put(&b, &c, 1);
		}
	}
	if (p->at >= p->n) {
		free(b.p);
		jp_fail(p, "unterminated string");
		return NULL;
	}
	p->at++;
	return b.p ? b.p : xstrdup("");
}

static m4v* jp_value(jp* p, const char* field)
{
	jp_ws(p);
	if (p->at >= p->n) return jp_fail(p, "unexpected end");
	if (++p->depth > 64) return jp_fail(p, "too deep");
	char c = p->s[p->at];
	m4v* out = NULL;
	if (c == '{') {
		out = m4v_obj();
		p->at++;
		jp_ws(p);
		if (p->at < p->n && p->s[p->at] == '}')
			p->at++;
		else
			for (;;) {
				jp_ws(p);
				if (p->at >= p->n || p->s[p->at] != '"') {
					m4v_free(out);
					return jp_fail(p, "expected a key");
				}
				char* k = jp_string(p);
				if (!k) {
					m4v_free(out);
					return NULL;
				}
				jp_ws(p);
				if (p->at >= p->n || p->s[p->at] != ':') {
					free(k);
					m4v_free(out);
					return jp_fail(p, "expected ':'");
				}
				p->at++;
				m4v* v = jp_value(p, k);
				if (!v) {
					free(k);
					m4v_free(out);
					return NULL;
				}
				m4v_set(out, k, v);
				free(k);
				jp_ws(p);
				if (p->at < p->n && p->s[p->at] == ',') {
					p->at++;
					continue;
				}
				if (p->at < p->n && p->s[p->at] == '}') {
					p->at++;
					break;
				}
				m4v_free(out);
				return jp_fail(p, "expected ',' or '}'");
			}
	} else if (c == '[') {
		out = m4v_arr();
		p->at++;
		jp_ws(p);
		if (p->at < p->n && p->s[p->at] == ']')
			p->at++;
		else
			for (;;) {
				m4v* v = jp_value(p, field);
				if (!v) {
					m4v_free(out);
					return NULL;
				}
				m4v_push(out, v);
				jp_ws(p);
				if (p->at < p->n && p->s[p->at] == ',') {
					p->at++;
					continue;
				}
				if (p->at < p->n && p->s[p->at] == ']') {
					p->at++;
					break;
				}
				m4v_free(out);
				return jp_fail(p, "expected ',' or ']'");
			}
	} else if (c == '"') {
		char* s = jp_string(p);
		if (!s) return NULL;
		const m4enum* e = p->names ? enum_of(field) : NULL;
		int64_t v;
		if (e && enum_parse(e, s, &v))
			out = m4v_int(v);
		else
			out = m4v_str(s);
		free(s);
	} else if (p->n - p->at >= 4 && !strncmp(p->s + p->at, "true", 4)) {
		p->at += 4;
		out = m4v_bool(1);
	} else if (p->n - p->at >= 5 && !strncmp(p->s + p->at, "false", 5)) {
		p->at += 5;
		out = m4v_bool(0);
	} else if (p->n - p->at >= 4 && !strncmp(p->s + p->at, "null", 4)) {
		p->at += 4;
		out = mk(M4V_NULL);
	} else if (c == '-' || (c >= '0' && c <= '9')) {
		size_t st = p->at;
		int flt = 0;
		while (p->at < p->n && strchr("+-0123456789.eE", p->s[p->at])) {
			if (strchr(".eE", p->s[p->at])) flt = 1;
			p->at++;
		}
		char tmp[64];
		size_t len = p->at - st < sizeof tmp - 1 ? p->at - st : sizeof tmp - 1;
		memcpy(tmp, p->s + st, len);
		tmp[len] = 0;
		if (flt)
			out = m4v_flt(strtod(tmp, NULL));
		else if (tmp[0] != '-' && strtoull(tmp, NULL, 10) > INT64_MAX)
			out = m4v_int((int64_t)strtoull(tmp, NULL, 10));  // u64 values (a dynamic stride) wrap
		else
			out = m4v_int(strtoll(tmp, NULL, 10));
	} else
		return jp_fail(p, "unexpected character");
	p->depth--;
	return out;
}

m4v* m4v_parse(const char* s, size_t n, int names, char* err, size_t errlen)
{
	jp p = {s, n, 0, names, 0, err, errlen, 0};
	m4v* v = jp_value(&p, NULL);
	if (!v) return NULL;
	jp_ws(&p);
	if (p.at != n) {
		m4v_free(v);
		return jp_fail(&p, "trailing characters");
	}
	return v;
}

// ---------------------------------------------------------------------------------------------------------------
// SHA-256 and MD5

static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

void m4_sha256(const void* data, size_t len, uint8_t out[32])
{
	static const uint32_t K[64] = {
		0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
		0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
		0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
		0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
		0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
		0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
		0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
		0xc67178f2};
	uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
	const uint8_t* p = data;
	uint64_t bits = (uint64_t)len * 8;
	size_t total = ((len + 9 + 63) / 64) * 64;
	for (size_t off = 0; off < total; off += 64) {
		uint8_t blk[64];
		for (int i = 0; i < 64; i++) {
			size_t at = off + i;
			blk[i] = at < len ? p[at] : at == len ? 0x80 : 0;
		}
		if (off + 64 == total)
			for (int i = 0; i < 8; i++) blk[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
		uint32_t w[64];
		for (int i = 0; i < 16; i++)
			w[i] = (uint32_t)blk[4 * i] << 24 | (uint32_t)blk[4 * i + 1] << 16 | (uint32_t)blk[4 * i + 2] << 8 | blk[4 * i + 3];
		for (int i = 16; i < 64; i++) {
			uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
			uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
			w[i] = w[i - 16] + s0 + w[i - 7] + s1;
		}
		uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
		for (int i = 0; i < 64; i++) {
			uint32_t t1 = hh + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
			uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
			hh = g;
			g = f;
			f = e;
			e = d + t1;
			d = c;
			c = b;
			b = a;
			a = t1 + t2;
		}
		h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
	}
	for (int i = 0; i < 8; i++)
		for (int j = 0; j < 4; j++) out[4 * i + j] = (uint8_t)(h[i] >> (24 - 8 * j));
}

void m4_md5(const void* data, size_t len, uint8_t out[16])
{
	static const uint32_t K[64] = {
		0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501, 0x698098d8,
		0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340,
		0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87,
		0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
		0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039,
		0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92,
		0xffeff47d, 0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
		0xeb86d391};
	static const int R[64] = {7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9,  14, 20, 5, 9,
	                          14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
	                          4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};
	uint32_t h[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
	const uint8_t* p = data;
	uint64_t bits = (uint64_t)len * 8;
	size_t total = ((len + 9 + 63) / 64) * 64;
	for (size_t off = 0; off < total; off += 64) {
		uint8_t blk[64];
		for (int i = 0; i < 64; i++) {
			size_t at = off + i;
			blk[i] = at < len ? p[at] : at == len ? 0x80 : 0;
		}
		if (off + 64 == total)
			for (int i = 0; i < 8; i++) blk[56 + i] = (uint8_t)(bits >> (8 * i));
		uint32_t m[16];
		for (int i = 0; i < 16; i++)
			m[i] = blk[4 * i] | (uint32_t)blk[4 * i + 1] << 8 | (uint32_t)blk[4 * i + 2] << 16 | (uint32_t)blk[4 * i + 3] << 24;
		uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
		for (int i = 0; i < 64; i++) {
			uint32_t f;
			int g;
			if (i < 16)
				f = (b & c) | (~b & d), g = i;
			else if (i < 32)
				f = (d & b) | (~d & c), g = (5 * i + 1) % 16;
			else if (i < 48)
				f = b ^ c ^ d, g = (3 * i + 5) % 16;
			else
				f = c ^ (b | ~d), g = (7 * i) % 16;
			uint32_t t = d;
			d = c;
			c = b;
			uint32_t x = a + f + K[i] + m[g];
			b = b + ((x << R[i]) | (x >> (32 - R[i])));
			a = t;
		}
		h[0] += a, h[1] += b, h[2] += c, h[3] += d;
	}
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 4; j++) out[4 * i + j] = (uint8_t)(h[i] >> (8 * j));
}

// ---------------------------------------------------------------------------------------------------------------
// The Air.PipelineScript schema ("AIRP"; applegpu-nt's own reflection schema, every field of the tables a
// pipeline descriptor holds). Field ids are the schema's; a scalar at its default is not written.

enum { T_BOOL = 1, T_U8, T_U16, T_U32, T_U64, T_F32, T_STR, T_TAB, T_VSTR, T_VU64, T_VTAB, T_UTYPE, T_UNION, T_VER };
typedef struct m4st m4st;
typedef struct {
	const char* name;
	uint8_t id, type, fn;  // fn: holds function names
	const m4st* sub;
	double def;
} m4sf;
struct m4st {
	const char* name;
	const m4sf* f;
};

#define END {NULL, 0, 0, 0, NULL, 0}
static const m4sf f_version[] = {{"major", 0, T_U32, 0, NULL, 0}, {"minor", 1, T_U32, 0, NULL, 0},
                                 {"sub_minor", 2, T_U32, 0, NULL, 0}, END};
static const m4st S_VERSION = {"Version", f_version};
static const m4sf f_group[] = {{"name", 0, T_STR, 0, NULL, 0}, {"functions", 1, T_VSTR, 1, NULL, 0}, END};
static const m4st S_GROUP = {"FunctionGroup", f_group};
static const m4sf f_linked[] = {{"functions", 0, T_VSTR, 1, NULL, 0},
                                {"private_functions", 1, T_VSTR, 1, NULL, 0},
                                {"groups", 2, T_VTAB, 0, &S_GROUP, 0},
                                END};
static const m4st S_LINKED = {"LinkedFunctions", f_linked};
static const m4sf f_svc[] = {{"enable_bounds_checking", 0, T_BOOL, 0, NULL, 0},
                             {"enable_threadgroup_memory_checks", 1, T_BOOL, 0, NULL, 0},
                             {"enable_texture_checks", 2, T_BOOL, 0, NULL, 0},
                             {"enable_resource_usage_validation", 3, T_BOOL, 0, NULL, 0},
                             {"enable_stack_overflow", 4, T_BOOL, 0, NULL, 0},
                             {"enable_address_space_validation", 5, T_BOOL, 0, NULL, 0},
                             {"enable_tensor_validation", 6, T_BOOL, 0, NULL, 0},
                             {"enable_numerics_checks", 7, T_BOOL, 0, NULL, 0},
                             {"enable_acceleration_structure_checks", 8, T_BOOL, 0, NULL, 0},
                             {"enable_yield_checks", 9, T_BOOL, 0, NULL, 0},
                             END};
static const m4st S_SVC = {"ShaderValidationConfiguration", f_svc};
static const m4sf f_options[] = {{"shader_validation", 0, T_U8, 0, NULL, 0},
                                 {"shader_reflection", 1, T_U64, 0, NULL, 0},
                                 {"shader_validation_configuration", 2, T_TAB, 0, &S_SVC, 0},
                                 {"enable_performance_statistics", 3, T_BOOL, 0, NULL, 0},
                                 {"enable_post_vertex_dump", 4, T_BOOL, 0, NULL, 0},
                                 {"enable_post_mesh_dump", 5, T_BOOL, 0, NULL, 0},
                                 {"enable_acceleration_structure_viewer_instrumentation", 6, T_BOOL, 0, NULL, 0},
                                 {"enable_resource_usage_instrumentation", 7, T_BOOL, 0, NULL, 0},
                                 {"max_num_registers", 8, T_U64, 0, NULL, 0},
                                 {"post_vertex_dump_buffer_index", 9, T_U32, 0, NULL, 0},
                                 END};
static const m4st S_OPTIONS = {"FunctionOptions", f_options};
static const m4sf f_buffer[] = {{"mutability", 0, T_U8, 0, NULL, 0}, END};
static const m4st S_BUFFER = {"PipelineBufferDescriptor", f_buffer};
static const m4sf f_attr[] = {{"format", 0, T_U8, 0, NULL, 0}, {"offset", 1, T_U64, 0, NULL, 0},
                              {"buffer_index", 2, T_U32, 0, NULL, 0}, END};
static const m4st S_ATTR = {"AttributeDescriptor", f_attr};
static const m4sf f_layout[] = {{"step_function", 0, T_U8, 0, NULL, 1}, {"step_rate", 1, T_U64, 0, NULL, 1},
                                {"stride", 2, T_U64, 0, NULL, 0}, END};
static const m4st S_LAYOUT = {"BufferLayoutDescriptor", f_layout};
static const m4sf f_vdesc[] = {{"attributes", 0, T_VTAB, 0, &S_ATTR, 0}, {"layouts", 1, T_VTAB, 0, &S_LAYOUT, 0}, END};
static const m4st S_VDESC = {"VertexDescriptor", f_vdesc};
static const m4sf f_stage_io[] = {{"attributes", 0, T_VTAB, 0, &S_ATTR, 0},
                                  {"layouts", 1, T_VTAB, 0, &S_LAYOUT, 0},
                                  {"index_buffer_index", 2, T_U32, 0, NULL, 0},
                                  {"index_type", 3, T_U8, 0, NULL, 0},
                                  END};
static const m4st S_STAGE_IO = {"StageInputOutputDescriptor", f_stage_io};
static const m4sf f_fca[] = {{"pixel_format", 0, T_U16, 0, NULL, 0},
                             {"write_mask", 1, T_U8, 0, NULL, 15},
                             {"blending_enabled", 2, T_U8, 0, NULL, 0},
                             {"alpha_blend_operation", 3, T_U8, 0, NULL, 0},
                             {"rgb_blend_operation", 4, T_U8, 0, NULL, 0},
                             {"destination_alpha_blend_factor", 5, T_U8, 0, NULL, 0},
                             {"destination_rgb_blend_factor", 6, T_U8, 0, NULL, 0},
                             {"source_alpha_blend_factor", 7, T_U8, 0, NULL, 1},
                             {"source_rgb_blend_factor", 8, T_U8, 0, NULL, 1},
                             END};
static const m4st S_FCA = {"FragmentColorAttachmentDescriptor", f_fca};
static const m4sf f_tca[] = {{"pixel_format", 0, T_U16, 0, NULL, 0}, END};
static const m4st S_TCA = {"TileColorAttachmentDescriptor", f_tca};
static const m4sf f_vertex[] = {{"max_call_stack_depth", 0, T_U64, 0, NULL, 1},
                                {"input_descriptor", 1, T_TAB, 0, &S_VDESC, 0},
                                {"rasterization_enabled", 2, T_BOOL, 0, NULL, 1},
                                {"input_primitive_topology", 3, T_U8, 0, NULL, 0},
                                {"max_tessellation_factor", 4, T_U64, 0, NULL, 16},
                                {"tessellation_factor_scale_enabled", 5, T_BOOL, 0, NULL, 0},
                                {"tessellation_factor_format", 6, T_U8, 0, NULL, 0},
                                {"tessellation_control_point_index_type", 7, T_U8, 0, NULL, 0},
                                {"tessellation_factor_step_function", 8, T_U8, 0, NULL, 0},
                                {"tessellation_output_winding_order", 9, T_U8, 0, NULL, 0},
                                {"tessellation_partition_mode", 10, T_U8, 0, NULL, 0},
                                {"max_vertex_amplification_count", 11, T_U64, 0, NULL, 1},
                                {"vertex_amplification_mode", 12, T_U8, 0, NULL, 0},
                                {"buffers", 13, T_VTAB, 0, &S_BUFFER, 0},
                                {"support_indirect_command_buffers", 14, T_U8, 0, NULL, 0},
                                {"support_external_binary_functions", 15, T_BOOL, 0, NULL, 0},
                                {"texture_write_rounding_mode", 16, T_U8, 0, NULL, 0},
                                {"clip_distance_enable_mask", 17, T_U8, 0, NULL, 255},
                                {"depth_compare_clamp_mask", 18, T_U32, 0, NULL, 0},
                                {"needs_custom_border_color_samplers", 19, T_BOOL, 0, NULL, 0},
                                {"linked_functions", 20, T_TAB, 0, &S_LINKED, 0},
                                {"function_options", 21, T_TAB, 0, &S_OPTIONS, 0},
                                END};
static const m4st S_VERTEX = {"VertexFunctionDescriptor", f_vertex};
static const m4sf f_fragment[] = {{"max_call_stack_depth", 0, T_U64, 0, NULL, 1},
                                  {"rasterization_enabled", 1, T_BOOL, 0, NULL, 1},
                                  {"alpha_to_coverage_enabled", 2, T_U8, 0, NULL, 0},
                                  {"alpha_to_one_enabled", 3, T_U8, 0, NULL, 0},
                                  {"raster_sample_count", 4, T_U64, 0, NULL, 1},
                                  {"color_sample_count", 5, T_U64, 0, NULL, 0},
                                  {"sample_mask", 6, T_U64, 0, NULL, 0},
                                  {"sample_coverage", 7, T_F32, 0, NULL, 1.0},
                                  {"sample_coverage_invert", 8, T_BOOL, 0, NULL, 0},
                                  {"color_attachments", 9, T_VTAB, 0, &S_FCA, 0},
                                  {"depth_attachment_pixel_format", 10, T_U16, 0, NULL, 0},
                                  {"stencil_attachment_pixel_format", 11, T_U16, 0, NULL, 0},
                                  {"buffers", 12, T_VTAB, 0, &S_BUFFER, 0},
                                  {"support_indirect_command_buffers", 13, T_U8, 0, NULL, 0},
                                  {"support_external_binary_functions", 14, T_BOOL, 0, NULL, 0},
                                  {"texture_write_rounding_mode", 15, T_U8, 0, NULL, 0},
                                  {"logic_operation_enabled", 16, T_BOOL, 0, NULL, 0},
                                  {"logic_operation", 17, T_U8, 0, NULL, 0},
                                  {"alpha_test_enabled", 18, T_BOOL, 0, NULL, 0},
                                  {"alpha_test_function", 19, T_U8, 0, NULL, 0},
                                  {"point_smooth_enabled", 20, T_BOOL, 0, NULL, 0},
                                  {"depth_stencil_write_disabled", 21, T_BOOL, 0, NULL, 0},
                                  {"opengl_mode", 22, T_BOOL, 0, NULL, 0},
                                  {"needs_custom_border_color_samplers", 23, T_BOOL, 0, NULL, 0},
                                  {"depth_compare_clamp_mask", 24, T_U32, 0, NULL, 0},
                                  {"linked_functions", 25, T_TAB, 0, &S_LINKED, 0},
                                  {"color_attachment_mapping_state", 26, T_U8, 0, NULL, 0},
                                  {"function_options", 27, T_TAB, 0, &S_OPTIONS, 0},
                                  END};
static const m4st S_FRAGMENT = {"FragmentFunctionDescriptor", f_fragment};
static const m4sf f_compute_fn[] = {{"threadgroup_size_is_multiple_of_thread_execution_width", 0, T_BOOL, 0, NULL, 0},
                                    {"max_total_threads_per_threadgroup", 1, T_U64, 0, NULL, 0},
                                    {"max_call_stack_depth", 2, T_U64, 0, NULL, 1},
                                    {"stage_input_descriptor", 3, T_TAB, 0, &S_STAGE_IO, 0},
                                    {"buffers", 4, T_VTAB, 0, &S_BUFFER, 0},
                                    {"support_indirect_command_buffers", 5, T_U8, 0, NULL, 0},
                                    {"support_external_binary_functions", 6, T_BOOL, 0, NULL, 0},
                                    {"texture_write_rounding_mode", 7, T_U8, 0, NULL, 0},
                                    {"needs_custom_border_color_samplers", 8, T_BOOL, 0, NULL, 0},
                                    {"linked_functions", 9, T_TAB, 0, &S_LINKED, 0},
                                    {"required_threads_per_threadgroup", 10, T_VU64, 0, NULL, 0},
                                    {"function_options", 11, T_TAB, 0, &S_OPTIONS, 0},
                                    {"optimize_for_persistent_kernel", 12, T_BOOL, 0, NULL, 0},
                                    {"forward_progress_usage", 13, T_U8, 0, NULL, 0},
                                    {"contention_relief", 14, T_U8, 0, NULL, 0},
                                    END};
static const m4st S_COMPUTE_FN = {"ComputeFunctionDescriptor", f_compute_fn};
static const m4sf f_tile_fn[] = {{"threadgroup_size_matches_tile_size", 0, T_BOOL, 0, NULL, 0},
                                 {"max_total_threads_per_threadgroup", 1, T_U64, 0, NULL, 0},
                                 {"max_call_stack_depth", 2, T_U64, 0, NULL, 1},
                                 {"raster_sample_count", 3, T_U64, 0, NULL, 1},
                                 {"color_sample_count", 4, T_U64, 0, NULL, 0},
                                 {"color_attachments", 5, T_VTAB, 0, &S_TCA, 0},
                                 {"buffers", 6, T_VTAB, 0, &S_BUFFER, 0},
                                 {"support_external_binary_functions", 7, T_BOOL, 0, NULL, 0},
                                 {"texture_write_rounding_mode", 8, T_U8, 0, NULL, 0},
                                 {"linked_functions", 9, T_TAB, 0, &S_LINKED, 0},
                                 {"required_threads_per_threadgroup", 10, T_VU64, 0, NULL, 0},
                                 {"function_options", 11, T_TAB, 0, &S_OPTIONS, 0},
                                 END};
static const m4st S_TILE_FN = {"TileFunctionDescriptor", f_tile_fn};
static const m4sf f_object_fn[] = {{"threadgroup_size_is_multiple_of_thread_execution_width", 0, T_BOOL, 0, NULL, 0},
                                   {"max_total_threads_per_threadgroup", 1, T_U64, 0, NULL, 0},
                                   {"payload_memory_length", 2, T_U64, 0, NULL, 0},
                                   {"max_total_threadgroups_per_mesh_grid", 3, T_U64, 0, NULL, 0},
                                   {"max_call_stack_depth", 4, T_U64, 0, NULL, 1},
                                   {"max_vertex_amplification_count", 5, T_U64, 0, NULL, 1},
                                   {"vertex_amplification_mode", 6, T_U8, 0, NULL, 0},
                                   {"buffers", 7, T_VTAB, 0, &S_BUFFER, 0},
                                   {"support_indirect_command_buffers", 8, T_U8, 0, NULL, 0},
                                   {"support_external_binary_functions", 9, T_BOOL, 0, NULL, 0},
                                   {"texture_write_rounding_mode", 10, T_U8, 0, NULL, 0},
                                   {"needs_custom_border_color_samplers", 11, T_BOOL, 0, NULL, 0},
                                   {"linked_functions", 12, T_TAB, 0, &S_LINKED, 0},
                                   {"required_threads_per_threadgroup", 13, T_VU64, 0, NULL, 0},
                                   {"function_options", 14, T_TAB, 0, &S_OPTIONS, 0},
                                   END};
static const m4st S_OBJECT_FN = {"ObjectFunctionDescriptor", f_object_fn};
static const m4sf f_mesh_fn[] = {{"threadgroup_size_is_multiple_of_thread_execution_width", 0, T_BOOL, 0, NULL, 0},
                                 {"max_total_threads_per_threadgroup", 1, T_U64, 0, NULL, 0},
                                 {"payload_memory_length", 2, T_U64, 0, NULL, 0},
                                 {"max_call_stack_depth", 3, T_U64, 0, NULL, 1},
                                 {"rasterization_enabled", 4, T_BOOL, 0, NULL, 1},
                                 {"max_vertex_amplification_count", 5, T_U64, 0, NULL, 1},
                                 {"vertex_amplification_mode", 6, T_U8, 0, NULL, 0},
                                 {"buffers", 7, T_VTAB, 0, &S_BUFFER, 0},
                                 {"support_indirect_command_buffers", 8, T_U8, 0, NULL, 0},
                                 {"support_external_binary_functions", 9, T_BOOL, 0, NULL, 0},
                                 {"texture_write_rounding_mode", 10, T_U8, 0, NULL, 0},
                                 {"clip_distance_enable_mask", 11, T_U8, 0, NULL, 255},
                                 {"needs_custom_border_color_samplers", 12, T_BOOL, 0, NULL, 0},
                                 {"linked_functions", 13, T_TAB, 0, &S_LINKED, 0},
                                 {"required_threads_per_threadgroup", 14, T_VU64, 0, NULL, 0},
                                 {"function_options", 15, T_TAB, 0, &S_OPTIONS, 0},
                                 END};
static const m4st S_MESH_FN = {"MeshFunctionDescriptor", f_mesh_fn};
static const m4sf f_render[] = {{"vertex_function", 0, T_STR, 1, NULL, 0},
                                {"fragment_function", 1, T_STR, 1, NULL, 0},
                                {"vertex_descriptor", 2, T_TAB, 0, &S_VERTEX, 0},
                                {"fragment_descriptor", 3, T_TAB, 0, &S_FRAGMENT, 0},
                                END};
static const m4st S_RENDER = {"RenderPipelineDescriptor", f_render};
static const m4sf f_compute[] = {{"compute_function", 0, T_STR, 1, NULL, 0},
                                 {"compute_descriptor", 1, T_TAB, 0, &S_COMPUTE_FN, 0},
                                 END};
static const m4st S_COMPUTE = {"ComputePipelineDescriptor", f_compute};
static const m4sf f_tile[] = {{"tile_function", 0, T_STR, 1, NULL, 0}, {"tile_descriptor", 1, T_TAB, 0, &S_TILE_FN, 0}, END};
static const m4st S_TILE = {"TileRenderPipelineDescriptor", f_tile};
static const m4sf f_mesh[] = {{"object_function", 0, T_STR, 1, NULL, 0},
                              {"mesh_function", 1, T_STR, 1, NULL, 0},
                              {"fragment_function", 2, T_STR, 1, NULL, 0},
                              {"object_descriptor", 3, T_TAB, 0, &S_OBJECT_FN, 0},
                              {"mesh_descriptor", 4, T_TAB, 0, &S_MESH_FN, 0},
                              {"fragment_descriptor", 5, T_TAB, 0, &S_FRAGMENT, 0},
                              END};
static const m4st S_MESH = {"MeshRenderPipelineDescriptor", f_mesh};
static const m4sf f_script[] = {{"version", 0, T_VER, 0, &S_VERSION, 0},
                                {"generator", 1, T_U8, 0, NULL, 0},
                                {"pipeline_type", 2, T_UTYPE, 0, NULL, 0},
                                {"pipeline", 3, T_UNION, 0, NULL, 0},
                                END};
static const m4st S_SCRIPT = {"PipelineScript", f_script};
#undef END

// The Air.PipelineDescriptor union: its variants by type, in the script's kinds
static const struct {
	const char* kind;
	const m4st* t;
	uint32_t record;  // the kind AIR_PIPELINE records carry
} variants[5] = {{NULL, NULL, 0}, {"render", &S_RENDER, 0}, {"compute", &S_COMPUTE, 1}, {"tile_render", &S_TILE, 2},
                 {"mesh_render", &S_MESH, 3}};

static int variant_of(const char* kind)
{
	for (int i = 1; i < 5; i++)
		if (kind && !strcmp(variants[i].kind, kind)) return i;
	return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Flatbuffers: written front to back (every offset points forward, each vtable right before its table)

typedef struct {
	uint8_t* p;
	size_t n, cap;
} fbw;

static size_t fb_room(fbw* w, size_t n)
{
	if (w->n + n > w->cap) {
		while (w->n + n > w->cap) w->cap = w->cap ? w->cap * 2 : 1024;
		w->p = xrealloc(w->p, w->cap);
	}
	memset(w->p + w->n, 0, n);
	size_t at = w->n;
	w->n += n;
	return at;
}
static void fb_align(fbw* w, size_t a, size_t bias)  // pad until (n + bias) % a == 0
{
	while ((w->n + bias) % a) fb_room(w, 1);
}
static void put16(uint8_t* p, uint16_t v) { p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8); }
static void put32(uint8_t* p, uint32_t v)
{
	for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static void put64(uint8_t* p, uint64_t v)
{
	for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static uint16_t get16(const uint8_t* p) { return (uint16_t)(p[0] | p[1] << 8); }
static uint32_t get32(const uint8_t* p) { return p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint64_t get64(const uint8_t* p) { return get32(p) | (uint64_t)get32(p + 4) << 32; }
static uint32_t be32(const uint8_t* p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }
static uint64_t be64(const uint8_t* p) { return (uint64_t)be32(p) << 32 | be32(p + 4); }

static size_t scalar_size(int t)
{
	switch (t) {
	case T_BOOL:
	case T_U8:
	case T_UTYPE: return 1;
	case T_U16: return 2;
	case T_U32:
	case T_F32:
	case T_STR:
	case T_TAB:
	case T_VSTR:
	case T_VU64:
	case T_VTAB:
	case T_UNION: return 4;
	case T_U64: return 8;
	case T_VER: return 12;
	}
	return 0;
}

static int64_t ival(const m4v* v) { return v->t == M4V_FLT ? (int64_t)v->f : v->i; }

static size_t fb_table(fbw* w, const m4st* t, const m4v* o);

static size_t fb_string(fbw* w, const char* s)
{
	size_t n = strlen(s);
	fb_align(w, 4, 0);
	size_t at = fb_room(w, 4 + n + 1);
	put32(w->p + at, (uint32_t)n);
	memcpy(w->p + at + 4, s, n);
	return at;
}

// A field's out-of-line value; returns its position
static size_t fb_child(fbw* w, const m4sf* f, const m4v* v)
{
	switch (f->type) {
	case T_STR: return fb_string(w, v->t == M4V_STR ? v->s : "");
	case T_TAB: return fb_table(w, f->sub, v);
	case T_VU64: {
		fb_align(w, 8, 4);
		size_t at = fb_room(w, 4 + 8 * v->n);
		put32(w->p + at, (uint32_t)v->n);
		for (size_t i = 0; i < v->n; i++) put64(w->p + at + 4 + 8 * i, is_num(v->v[i]) ? (uint64_t)ival(v->v[i]) : 0);
		return at;
	}
	case T_VSTR:
	case T_VTAB: {
		fb_align(w, 4, 0);
		size_t at = fb_room(w, 4 + 4 * v->n);
		put32(w->p + at, (uint32_t)v->n);
		for (size_t i = 0; i < v->n; i++) {
			size_t c;
			if (f->type == T_VSTR)
				c = fb_string(w, v->v[i]->t == M4V_STR ? v->v[i]->s : "");
			else
				c = fb_table(w, f->sub, v->v[i]);
			size_t slot = at + 4 + 4 * i;
			put32(w->p + slot, (uint32_t)(c - slot));
		}
		return at;
	}
	}
	return 0;
}

static size_t fb_table(fbw* w, const m4st* t, const m4v* o)
{
	// the fields written, their slots in the table, the union's type and value
	struct {
		const m4sf* f;
		const m4v* v;
		size_t off;
	} fs[48];
	int nf = 0, maxid = -1;
	const m4v* uval = NULL;
	int utype = 0;
	for (const m4sf* f = t->f; f->name && nf < 48; f++) {
		const m4v* v = m4v_get(o, f->name);
		if (f->type == T_UTYPE) continue;
		if (f->type == T_UNION) {
			if (!v || v->t != M4V_OBJ || v->n != 1 || !(utype = variant_of(v->k[0]))) continue;
			uval = v->v[0];
		}
		if (!v) continue;
		if (f->type <= T_F32 && (!is_num(v) || num(v) == f->def)) continue;
		if ((f->type == T_VSTR || f->type == T_VU64 || f->type == T_VTAB) && v->t != M4V_ARR) continue;
		if ((f->type == T_TAB || f->type == T_VER) && v->t != M4V_OBJ) continue;
		fs[nf].f = f;
		fs[nf].v = v;
		nf++;
		if (f->id > maxid) maxid = f->id;
	}
	const m4sf* tf = NULL;  // the union's type field
	if (uval)
		for (const m4sf* f = t->f; f->name; f++)
			if (f->type == T_UTYPE) {
				tf = f;
				if (f->id > maxid) maxid = f->id;
			}
	// the vtable, then the table (soffset, then fields from the widest down)
	size_t vsize = 4 + 2 * (size_t)(maxid + 1);
	fb_align(w, 2, 0);
	size_t vt = fb_room(w, vsize);
	int wide = 0;
	for (int i = 0; i < nf; i++)
		if (scalar_size(fs[i].f->type) == 8) wide = 1;
	fb_align(w, wide ? 8 : 4, wide ? 4 : 0);
	size_t tab = fb_room(w, 4);
	put32(w->p + tab, (uint32_t)(tab - vt));
	static const size_t order[] = {12, 8, 4, 2, 1};
	for (size_t o_ = 0; o_ < 5; o_++) {
		for (int i = 0; i < nf; i++) {
			const m4sf* f = fs[i].f;
			size_t sz = scalar_size(f->type);
			if (sz != order[o_]) continue;
			fb_align(w, sz == 12 ? 4 : sz, 0);
			size_t at = fb_room(w, sz);
			fs[i].off = at;
			put16(w->p + vt + 4 + 2 * f->id, (uint16_t)(at - tab));
			const m4v* v = fs[i].v;
			switch (f->type) {
			case T_BOOL:
			case T_U8: w->p[at] = (uint8_t)ival(v); break;
			case T_U16: put16(w->p + at, (uint16_t)ival(v)); break;
			case T_U32: put32(w->p + at, (uint32_t)ival(v)); break;
			case T_U64: put64(w->p + at, (uint64_t)ival(v)); break;
			case T_F32: {
				float x = (float)num(v);
				uint32_t u;
				memcpy(&u, &x, 4);
				put32(w->p + at, u);
				break;
			}
			case T_VER:
				for (int k = 0; k < 3; k++) {
					const m4v* c = m4v_get(v, f->sub->f[k].name);
					put32(w->p + at + 4 * k, c && is_num(c) ? (uint32_t)ival(c) : 0);
				}
				break;
			}
		}
		if (order[o_] == 1 && tf) {
			size_t at = fb_room(w, 1);
			w->p[at] = (uint8_t)utype;
			put16(w->p + vt + 4 + 2 * tf->id, (uint16_t)(at - tab));
		}
	}
	put16(w->p + vt, (uint16_t)vsize);
	put16(w->p + vt + 2, (uint16_t)(w->n - tab));
	// out-of-line values, each after its slot
	for (int i = 0; i < nf; i++) {
		const m4sf* f = fs[i].f;
		size_t c;
		if (f->type == T_UNION)
			c = fb_table(w, variants[utype].t, uval);
		else if (f->type >= T_STR && f->type <= T_VTAB)
			c = fb_child(w, f, fs[i].v);
		else
			continue;
		put32(w->p + fs[i].off, (uint32_t)(c - fs[i].off));
	}
	return tab;
}

uint8_t* m4_airp_encode(const m4v* script, size_t* len)
{
	fbw w = {0};
	fb_room(&w, 8);
	memcpy(w.p + 4, "AIRP", 4);
	size_t root = fb_table(&w, &S_SCRIPT, script);
	put32(w.p, (uint32_t)root);
	fb_align(&w, 8, 0);
	*len = w.n;
	return w.p;
}

typedef struct {
	const uint8_t* d;
	size_t n;
	int bad;
} fbr;

static int in(const fbr* r, size_t at, size_t len) { return at <= r->n && len <= r->n - at; }

// The position an offset slot at p points to, or 0 (out of range)
static size_t fb_deref(fbr* r, size_t at)
{
	if (!in(r, at, 4)) return r->bad = 1, 0;
	uint64_t to = (uint64_t)at + get32(r->d + at);
	if (to >= r->n) return r->bad = 1, 0;
	return (size_t)to;
}

static m4v* fb_dtable(fbr* r, size_t tab, const m4st* t, int depth);

static m4v* fb_dstring(fbr* r, size_t at)
{
	if (!in(r, at, 4)) return r->bad = 1, NULL;
	uint32_t n = get32(r->d + at);
	if (!in(r, at + 4, (size_t)n + 1)) return r->bad = 1, NULL;
	char* s = xrealloc(NULL, (size_t)n + 1);
	memcpy(s, r->d + at + 4, n);
	s[n] = 0;
	m4v* v = m4v_str(s);
	free(s);
	return v;
}

static m4v* fb_dtable(fbr* r, size_t tab, const m4st* t, int depth)
{
	if (depth > 16 || !in(r, tab, 4)) return r->bad = 1, NULL;
	int32_t so = (int32_t)get32(r->d + tab);
	int64_t vt = (int64_t)tab - so;
	if (vt < 0 || (size_t)vt >= r->n || !in(r, (size_t)vt, 4)) return r->bad = 1, NULL;
	uint16_t vsize = get16(r->d + vt), tsize = get16(r->d + vt + 2);
	if (vsize < 4 || !in(r, (size_t)vt, vsize) || !in(r, tab, tsize)) return r->bad = 1, NULL;
	m4v* o = m4v_obj();
	int utype = 0;
	for (const m4sf* f = t->f; f->name && !r->bad; f++) {
		size_t slot = 4 + 2 * (size_t)f->id;
		if (slot + 2 > vsize) continue;
		uint16_t fo = get16(r->d + vt + slot);
		if (!fo) continue;
		size_t sz = scalar_size(f->type);
		if ((size_t)fo + sz > tsize) {
			r->bad = 1;
			break;
		}
		size_t at = tab + fo;
		const uint8_t* p = r->d + at;
		switch (f->type) {
		case T_BOOL: m4v_set(o, f->name, m4v_bool(p[0])); break;
		case T_U8: m4v_set(o, f->name, m4v_int(p[0])); break;
		case T_UTYPE:
			utype = p[0];
			m4v_set(o, f->name, m4v_int(p[0]));
			break;
		case T_U16: m4v_set(o, f->name, m4v_int(get16(p))); break;
		case T_U32: m4v_set(o, f->name, m4v_int(get32(p))); break;
		case T_U64: m4v_set(o, f->name, m4v_int((int64_t)get64(p))); break;
		case T_F32: {
			uint32_t u = get32(p);
			float x;
			memcpy(&x, &u, 4);
			m4v_set(o, f->name, m4v_flt(x));
			break;
		}
		case T_VER: {
			m4v* v = m4v_obj();
			for (int k = 0; k < 3; k++) m4v_set(v, f->sub->f[k].name, m4v_int(get32(p + 4 * k)));
			m4v_set(o, f->name, v);
			break;
		}
		case T_STR: m4v_set(o, f->name, fb_dstring(r, fb_deref(r, at))); break;
		case T_TAB: m4v_set(o, f->name, fb_dtable(r, fb_deref(r, at), f->sub, depth + 1)); break;
		case T_UNION: {
			if (utype <= 0 || utype >= 5) {  // the type field comes first (lower id)
				r->bad = 1;
				break;
			}
			m4v* u = m4v_obj();
			m4v_set(u, variants[utype].kind, fb_dtable(r, fb_deref(r, at), variants[utype].t, depth + 1));
			m4v_set(o, f->name, u);
			break;
		}
		case T_VSTR:
		case T_VTAB:
		case T_VU64: {
			size_t v = fb_deref(r, at);
			if (r->bad || !in(r, v, 4)) {
				r->bad = 1;
				break;
			}
			uint32_t n = get32(r->d + v);
			size_t es = f->type == T_VU64 ? 8 : 4;
			if (n > r->n / es || !in(r, v + 4, (size_t)n * es)) {
				r->bad = 1;
				break;
			}
			m4v* a = m4v_arr();
			for (uint32_t i = 0; i < n && !r->bad; i++) {
				size_t e = v + 4 + es * i;
				if (f->type == T_VU64)
					m4v_push(a, m4v_int((int64_t)get64(r->d + e)));
				else if (f->type == T_VSTR)
					m4v_push(a, fb_dstring(r, fb_deref(r, e)));
				else
					m4v_push(a, fb_dtable(r, fb_deref(r, e), f->sub, depth + 1));
			}
			m4v_set(o, f->name, a);
			break;
		}
		}
	}
	if (r->bad) {
		m4v_free(o);
		return NULL;
	}
	return o;
}

m4v* m4_airp_decode(const uint8_t* data, size_t len, char* err, size_t errlen)
{
	fbr r = {data, len, 0};
	if (len < 8 || memcmp(data + 4, "AIRP", 4)) {
		seterr(err, errlen, "not an Air.PipelineScript (no AIRP identifier)");
		return NULL;
	}
	m4v* v = fb_dtable(&r, fb_deref(&r, 0), &S_SCRIPT, 0);
	if (!v || r.bad) {
		m4v_free(v);
		seterr(err, errlen, "a malformed Air.PipelineScript");
		return NULL;
	}
	return v;
}

// A binary function's Air.FunctionScript ("AIRF") as applegpu-nt writes every one: version 0.3.0, generator
// NativeTranslator, function type visible (5), a VisibleFunctionDescriptor with no options (the pipelines script's
// binary function descriptor has nothing but its function).
static const uint8_t airf_visible[52] = {
	0x14, 0, 0, 0, 'A', 'I', 'R', 'F', 0x0c, 0, 0x18, 0, 0x08, 0, 0x06, 0, 0x07, 0, 0x14, 0, 0x0c, 0, 0, 0, 0, 0,
	1, 5, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 4, 0, 4, 0, 4, 0, 0, 0};

// The function type of an Air.FunctionScript (its root's field 2), or 0 when the bytes are not one
static int airf_type(const uint8_t* d, size_t n)
{
	fbr r = {d, n, 0};
	if (n < 8 || memcmp(d + 4, "AIRF", 4)) return 0;
	size_t tab = fb_deref(&r, 0);
	if (r.bad || !in(&r, tab, 4)) return 0;
	int64_t vt = (int64_t)tab - (int32_t)get32(d + tab);
	if (vt < 0 || !in(&r, (size_t)vt, 4)) return 0;
	uint16_t vsize = get16(d + vt), tsize = get16(d + vt + 2);
	if (vsize < 10 || !in(&r, (size_t)vt, vsize) || !in(&r, tab, tsize)) return 0;
	uint16_t fo = get16(d + vt + 8);
	return fo && fo < tsize ? d[tab + fo] : 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Pipeline data sets

typedef struct {
	char* label;
	char* path;
	const void* key;
	int has_md5;
	uint8_t md5[16];
	size_t nf;
	char** fname;
	uint8_t (*fhash)[32];
} m4lib;

struct m4set {
	m4lib* lib;
	size_t nlib;
	int hashes_only;
	m4v* lfd;       // library_function_descriptors
	m4v* sfd;       // specialized_function_descriptors
	m4v* pipes[5];  // by variant
	m4v* bins;      // binary_function_descriptors
};

m4set* m4set_new(void)
{
	m4set* s = calloc(1, sizeof *s);
	if (!s) abort();
	s->lfd = m4v_arr();
	s->sfd = m4v_arr();
	for (int i = 1; i < 5; i++) s->pipes[i] = m4v_arr();
	s->bins = m4v_arr();
	return s;
}

static void lib_clear(m4lib* l)
{
	for (size_t i = 0; i < l->nf; i++) free(l->fname[i]);
	free(l->fname);
	free(l->fhash);
	l->fname = NULL;
	l->fhash = NULL;
	l->nf = 0;
}

void m4set_free(m4set* s)
{
	if (!s) return;
	for (size_t i = 0; i < s->nlib; i++) {
		free(s->lib[i].label);
		free(s->lib[i].path);
		lib_clear(&s->lib[i]);
	}
	free(s->lib);
	m4v_free(s->lfd);
	m4v_free(s->sfd);
	for (int i = 1; i < 5; i++) m4v_free(s->pipes[i]);
	m4v_free(s->bins);
	free(s);
}

void m4set_hashes_only(m4set* s) { s->hashes_only = 1; }

// A metallib's functions: their names and bitcode hashes (the HASH tag; metal2vulkan's container/mtlb.rs
// describes the format), and its UUID as an archive's AIR_METALLIB has it: the MD5 of the file
static void lib_parse(m4lib* l, const uint8_t* d, size_t n, int uuid)
{
	lib_clear(l);
	if (!d || n < 0x58 || memcmp(d, "MTLB", 4)) return;
	if (uuid) {
		m4_md5(d, n, l->md5);
		l->has_md5 = 1;
	}
	uint64_t fo = get64(d + 0x18);
	if (fo > n - 4) return;
	uint32_t count = get32(d + fo);
	size_t at = (size_t)fo + 4;
	for (uint32_t i = 0; i < count && at + 4 <= n; i++) {
		uint32_t size = get32(d + at);
		if (size < 4 || size > n - at) break;
		size_t end = at + size, p = at + 4;
		char* name = NULL;
		const uint8_t* hash = NULL;
		while (p + 4 <= end) {
			if (!memcmp(d + p, "ENDT", 4)) break;
			if (p + 6 > end) break;
			uint16_t tl = get16(d + p + 4);
			if (p + 6 + tl > end) break;
			if (!memcmp(d + p, "NAME", 4) && tl) {
				name = xrealloc(NULL, (size_t)tl + 1);
				memcpy(name, d + p + 6, tl);
				name[tl] = 0;
			} else if (!memcmp(d + p, "HASH", 4) && tl == 32)
				hash = d + p + 6;
			p += 6 + tl;
		}
		if (name && hash) {
			l->fname = xrealloc(l->fname, (l->nf + 1) * sizeof *l->fname);
			l->fhash = xrealloc(l->fhash, (l->nf + 1) * sizeof *l->fhash);
			l->fname[l->nf] = name;
			memcpy(l->fhash[l->nf], hash, 32);
			l->nf++;
		} else
			free(name);
		at = end;
	}
}

// A copy of metallib `d` (n bytes) that lists only its function named `name`. metalhostd's deserializer
// (MetalSerializer's _MTLDeserializer newFunctionWithSerializedMetallib:...) makes a function of a function variant's
// metallib only when the metallib lists exactly one. The function list keeps its place and its size, so no other byte
// and no offset moves: its count becomes 1, and its one entry holds the function's tags, an MDSZ where it had none (a
// module without one ends where the next listed module starts, and the others are no longer listed: metal2vulkan's
// container/mtlb.rs), and XPAD tags (zeros) up to the list's size. A library that lists only that function is copied
// as it is. *index: the function's index in `d`. NULL and `err`: not a metallib, a malformed function list, or no such
// function.
uint8_t* m4_metallib_one(const uint8_t* d, size_t n, const char* name, long* index, char* err, size_t errlen)
{
	*index = -1;
	if (!d || n < 0x58 || memcmp(d, "MTLB", 4)) {
		seterr(err, errlen, "not a metallib");
		return NULL;
	}
	uint64_t fo = get64(d + 0x18), list_size = get64(d + 0x20), bitcode_size = get64(d + 0x50);
	if (fo < 0x58 || fo > n - 4) {
		seterr(err, errlen, "its function list starts past the file");
		return NULL;
	}
	uint32_t count = get32(d + fo);
	size_t start = (size_t)fo + 4, at = start, hit = 0, hit_endt = 0, nlen = strlen(name);
	int hit_mdsz = 0;
	uint64_t hit_bitcode = UINT64_MAX;
	for (uint32_t i = 0; i < count; i++) {
		uint32_t size = at + 4 <= n ? get32(d + at) : 0;
		if (size < 8 || size > n - at) {
			seterr(err, errlen, "a malformed function list (entry %u)", i);
			return NULL;
		}
		size_t end = at + size, p = at + 4, endt = 0;
		int named = 0, mdsz = 0;
		uint64_t bitcode = UINT64_MAX;
		while (p + 4 <= end) {
			if (!memcmp(d + p, "ENDT", 4)) {
				endt = p;
				break;
			}
			uint16_t tl = p + 6 <= end ? get16(d + p + 4) : 0;
			if (p + 6 > end || p + 6 + tl > end) break;
			const uint8_t* v = d + p + 6;
			if (!memcmp(d + p, "NAME", 4) && (tl == nlen || (tl == nlen + 1 && !v[nlen])) && !memcmp(v, name, nlen))
				named = 1;
			else if (!memcmp(d + p, "MDSZ", 4))
				mdsz = 1;
			else if (!memcmp(d + p, "OFFT", 4) && tl == 24)
				bitcode = get64(v + 16);
			p += 6 + tl;
		}
		if (!endt) {
			seterr(err, errlen, "a malformed function list (entry %u)", i);
			return NULL;
		}
		if (named && *index < 0) {
			*index = (long)i;
			hit = at;
			hit_endt = endt;
			hit_mdsz = mdsz;
			hit_bitcode = bitcode;
		}
		at = end;
	}
	if (*index < 0) {
		seterr(err, errlen, "its library lists no function %s", name);
		return NULL;
	}
	size_t list = at - start;
	if (list_size && list_size != list) {
		seterr(err, errlen, "its header gives its function list %llu bytes, and its entries take %zu",
		       (unsigned long long)list_size, list);
		return NULL;
	}
	uint8_t* out = malloc(n);
	if (!out) abort();
	memcpy(out, d, n);
	if (count == 1) return out;
	// MDSZ: up to the next module (the nearest bitcode start past this one's), else to the section's end
	uint64_t mdsz = 0;
	if (!hit_mdsz) {
		uint64_t next = bitcode_size;
		for (size_t e = start; e < at; e += get32(d + e))
			for (size_t p = e + 4; p + 6 <= e + get32(d + e) && memcmp(d + p, "ENDT", 4); p += 6 + get16(d + p + 4))
				if (!memcmp(d + p, "OFFT", 4) && get16(d + p + 4) == 24 && get64(d + p + 22) > hit_bitcode &&
				    get64(d + p + 22) < next)
					next = get64(d + p + 22);
		if (hit_bitcode == UINT64_MAX || next <= hit_bitcode) {
			free(out);
			seterr(err, errlen, "function %s has no MDSZ and no bitcode offset in its section", name);
			return NULL;
		}
		mdsz = next - hit_bitcode;
	}
	size_t tags = hit_endt - (hit + 4), need = 4 + tags + (hit_mdsz ? 0 : 14) + 4, pad = list - need;
	if (need > list || (pad && pad < 6)) {
		free(out);
		seterr(err, errlen, "its function list has no room for function %s alone", name);
		return NULL;
	}
	put32(out + fo, 1);
	uint8_t* w = out + start;
	put32(w, (uint32_t)list);
	memcpy(w + 4, d + hit + 4, tags);
	w += 4 + tags;
	if (!hit_mdsz) {
		memcpy(w, "MDSZ", 4);
		put16(w + 4, 8);
		put64(w + 6, mdsz);
		w += 14;
	}
	while (pad) {
		size_t take = pad - 6 > 0xffff ? 0xffff : pad - 6;
		if (pad - 6 - take && pad - 6 - take < 6) take -= 6;  // what is left must hold a tag
		memcpy(w, "XPAD", 4);
		put16(w + 4, (uint16_t)take);
		memset(w + 6, 0, take);
		w += 6 + take;
		pad -= 6 + take;
	}
	memcpy(w, "ENDT", 4);
	return out;
}

static int label_taken(const m4set* s, const char* label)
{
	for (size_t i = 0; i < s->lfd->n; i++)
		if (!strcmp(m4v_get(s->lfd->v[i], "label")->s, label)) return 1;
	for (size_t i = 0; i < s->sfd->n; i++)
		if (!strcmp(m4v_get(s->sfd->v[i], "label")->s, label)) return 1;
	return 0;
}

static int lib_label_taken(const m4set* s, const char* label)
{
	for (size_t i = 0; i < s->nlib; i++)
		if (!strcmp(s->lib[i].label, label)) return 1;
	return 0;
}

static char* unique(const m4set* s, const char* base, int (*taken)(const m4set*, const char*))
{
	char buf[512];
	snprintf(buf, sizeof buf, "%s", base && *base ? base : "f");
	for (int i = 2; taken(s, buf); i++) snprintf(buf, sizeof buf, "%s_%d", base && *base ? base : "f", i);
	return xstrdup(buf);
}

const char* m4set_library(m4set* s, const void* key, const char* path, const char* label_hint, const uint8_t* metallib,
                          size_t len)
{
	for (size_t i = 0; i < s->nlib; i++)
		if (key && s->lib[i].key == key) return s->lib[i].label;
	char base[256];
	if (label_hint && *label_hint)
		snprintf(base, sizeof base, "%s", label_hint);
	else
		snprintf(base, sizeof base, "library%zu", s->nlib);
	char* label = unique(s, base, lib_label_taken);	/* before the new entry is counted: it has no label yet */
	s->lib = xrealloc(s->lib, (s->nlib + 1) * sizeof *s->lib);
	m4lib* l = &s->lib[s->nlib++];
	memset(l, 0, sizeof *l);
	l->key = key;
	l->label = label;
	if (path)
		l->path = xstrdup(path);
	else {
		char p[600];
		snprintf(p, sizeof p, "%s.metallib", l->label);
		l->path = xstrdup(p);
	}
	lib_parse(l, metallib, len, !s->hashes_only);
	return l->label;
}

static int fd_same(const m4v* a, const m4v* b)  // equal but for the label
{
	m4v* x = m4v_dup(a);
	m4v* y = m4v_dup(b);
	m4v_free(m4v_take(x, "label"));
	m4v_free(m4v_take(y, "label"));
	int eq = m4v_eq(x, y);
	m4v_free(x);
	m4v_free(y);
	return eq;
}

static const m4v* fd_find(const m4set* s, const char* label)
{
	if (!label) return NULL;
	for (size_t i = 0; i < s->lfd->n; i++)
		if (!strcmp(m4v_get(s->lfd->v[i], "label")->s, label)) return s->lfd->v[i];
	for (size_t i = 0; i < s->sfd->n; i++)
		if (!strcmp(m4v_get(s->sfd->v[i], "label")->s, label)) return s->sfd->v[i];
	return NULL;
}

static const char* str_of(const m4v* o, const char* k)
{
	const m4v* v = m4v_get(o, k);
	return v && v->t == M4V_STR ? v->s : NULL;
}

// The name a function descriptor's function has in a pipeline (a specialized one: its specialized name, else its
// function's)
static const char* fd_function_name(const m4set* s, const char* label)
{
	const m4v* fd = fd_find(s, label);
	for (int depth = 0; fd && depth < 8; depth++) {
		if (str_of(fd, "name")) return str_of(fd, "name");
		if (str_of(fd, "specialized_name")) return str_of(fd, "specialized_name");
		fd = fd_find(s, str_of(fd, "function_descriptor"));
	}
	return NULL;
}

const char* m4set_function_name(const m4set* s, const char* label) { return fd_function_name(s, label); }

// MTLDataType -> the script's ConstantValue: the element type's name, its size, its kind (f float, h half, i
// signed, u unsigned, b bool) and the element count
static int constant_type(uint32_t t, const char** name, size_t* size, char* kind, int* count)
{
	static const struct {
		uint32_t first;
		const char* name;
		size_t size;
		char kind;
	} types[] = {{3, "Float", 4, 'f'},   {16, "Half", 2, 'h'},   {29, "Int", 4, 'i'},   {33, "UInt", 4, 'u'},
	             {37, "Short", 2, 'i'},  {41, "UShort", 2, 'u'}, {45, "Char", 1, 'i'},  {49, "UChar", 1, 'u'},
	             {53, "Bool", 1, 'b'},   {81, "Long", 8, 'i'},   {85, "ULong", 8, 'u'}};
	for (size_t i = 0; i < sizeof types / sizeof *types; i++)
		if (t >= types[i].first && t < types[i].first + 4) {
			*name = types[i].name;
			*size = types[i].size;
			*kind = types[i].kind;
			*count = (int)(t - types[i].first) + 1;
			return 0;
		}
	return -1;
}

static double half_to_float(uint16_t h)
{
	int e = (h >> 10) & 31, m = h & 1023;
	double v = e == 0 ? ldexp(m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexp(m + 1024, e - 25);
	return (h & 0x8000) ? -v : v;
}

static m4v* constant_elem(const uint8_t* p, size_t size, char kind)
{
	uint64_t u = 0;
	for (size_t i = 0; i < size; i++) u |= (uint64_t)p[i] << (8 * i);
	switch (kind) {
	case 'f': {
		uint32_t w = (uint32_t)u;
		float f;
		memcpy(&f, &w, 4);
		return m4v_flt(f);
	}
	case 'h': return m4v_flt(half_to_float((uint16_t)u));
	case 'b': return m4v_bool(u != 0);
	case 'i': {
		int64_t v = (int64_t)(u << (64 - 8 * size)) >> (64 - 8 * size);
		return m4v_int(v);
	}
	}
	return m4v_int((int64_t)u);
}

int m4_constant(m4v* entry, uint32_t t, const void* data)
{
	const char* name;
	size_t size;
	char kind;
	int count;
	if (!data || constant_type(t, &name, &size, &kind, &count)) return -1;
	char tn[32];
	if (count > 1)
		snprintf(tn, sizeof tn, "Constant%s%d", name, count);
	else
		snprintf(tn, sizeof tn, "Constant%s", name);
	m4v_set(entry, "value_type", m4v_str(tn));
	m4v* v = m4v_set(entry, "value", m4v_obj());
	if (count == 1)
		m4v_set(v, "data", constant_elem(data, size, kind));
	else {
		m4v* a = m4v_set(v, "data", m4v_arr());
		for (int i = 0; i < count; i++) m4v_push(a, constant_elem((const uint8_t*)data + size * (size_t)i, size, kind));
	}
	return 0;
}

const char* m4set_function(m4set* s, m4v* fd)
{
	if (!fd || fd->t != M4V_OBJ) {
		m4v_free(fd);
		return NULL;
	}
	m4v_free(m4v_take(fd, "label"));
	int lib = str_of(fd, "name") != NULL;
	m4v* list = lib ? s->lfd : s->sfd;
	for (size_t i = 0; i < list->n; i++)
		if (fd_same(list->v[i], fd)) {
			m4v_free(fd);
			return m4v_get(list->v[i], "label")->s;
		}
	char base[300];
	if (lib)
		snprintf(base, sizeof base, "%s", str_of(fd, "name"));
	else if (str_of(fd, "specialized_name"))
		snprintf(base, sizeof base, "%s", str_of(fd, "specialized_name"));
	else {
		const char* inner = fd_function_name(s, str_of(fd, "function_descriptor"));
		snprintf(base, sizeof base, "%s_specialized", inner ? inner : "function");
	}
	char* label = unique(s, base, label_taken);
	// the label first, as Apple's scripts have it
	m4v* o = m4v_obj();
	m4v_set(o, "label", m4v_str(label));
	free(label);
	for (size_t i = 0; i < fd->n; i++) m4v_set(o, fd->k[i], m4v_dup(fd->v[i]));
	m4v_free(fd);
	m4v_push(list, o);
	return m4v_get(o, "label")->s;
}

int m4set_pipeline(m4set* s, const char* kind, m4v* desc)
{
	int k = variant_of(kind);
	if (!k || !desc) {
		m4v_free(desc);
		return -1;
	}
	for (size_t i = 0; i < s->pipes[k]->n; i++)
		if (m4v_eq(s->pipes[k]->v[i], desc)) {
			m4v_free(desc);
			return 0;
		}
	m4v_push(s->pipes[k], desc);
	return 1;
}

int m4set_binary_function(m4set* s, m4v* desc)
{
	if (!desc || desc->t != M4V_OBJ || !fd_find(s, str_of(desc, "function_descriptor"))) {
		m4v_free(desc);
		return -1;
	}
	for (size_t i = 0; i < s->bins->n; i++)
		if (m4v_eq(s->bins->v[i], desc)) {
			m4v_free(desc);
			return 0;
		}
	m4v_push(s->bins, desc);
	return 1;
}

size_t m4set_binary_function_count(const m4set* s) { return s->bins->n; }

const m4v* m4set_binary_function_at(const m4set* s, size_t j) { return j < s->bins->n ? s->bins->v[j] : NULL; }

size_t m4set_count(const m4set* s)
{
	size_t n = 0;
	for (int i = 1; i < 5; i++) n += s->pipes[i]->n;
	return n;
}

const m4v* m4set_pipeline_at(const m4set* s, const char* kind, size_t j)
{
	int k = variant_of(kind);
	return k && j < s->pipes[k]->n ? s->pipes[k]->v[j] : NULL;
}

char* m4set_script(const m4set* s)
{
	m4v* o = m4v_obj();
	m4v_set(o, "generator", m4v_int(2));  // MetalFramework
	m4v* libs = m4v_set(o, "libraries", m4v_arr());
	for (size_t i = 0; i < s->nlib; i++) {
		m4v* l = m4v_push(libs, m4v_obj());
		m4v_set(l, "label", m4v_str(s->lib[i].label));
		m4v_set(l, "path", m4v_str(s->lib[i].path));
	}
	m4v* fds = m4v_set(o, "function_descriptors", m4v_obj());
	if (s->lfd->n) m4v_set(fds, "library_function_descriptors", m4v_dup(s->lfd));
	if (s->sfd->n) m4v_set(fds, "specialized_function_descriptors", m4v_dup(s->sfd));
	m4v* pds = m4v_set(o, "pipeline_descriptors", m4v_obj());
	static const int order[] = {2, 1, 3, 4};  // compute, render, tile, mesh: the schema's order
	for (int i = 0; i < 4; i++) {
		int k = order[i];
		if (!s->pipes[k]->n) continue;
		char key[64];
		snprintf(key, sizeof key, "%s_pipeline_descriptors", variants[k].kind);
		m4v_set(pds, key, m4v_dup(s->pipes[k]));
	}
	if (s->bins->n) m4v_set(o, "binary_function_descriptors", m4v_dup(s->bins));
	char* out = m4v_json(o, M4J_NAMES);
	m4v_free(o);
	return out;
}

m4set* m4set_from_script(const char* json, size_t n, char* err, size_t errlen)
{
	m4v* o = m4v_parse(json, n, 1, err, errlen);
	if (!o) return NULL;
	if (o->t != M4V_OBJ) {
		m4v_free(o);
		seterr(err, errlen, "a script is a JSON object");
		return NULL;
	}
	m4set* s = m4set_new();
	const m4v* libs = m4v_get(o, "libraries");
	for (size_t i = 0; libs && libs->t == M4V_ARR && i < libs->n; i++) {
		const char* label = str_of(libs->v[i], "label");
		if (!label) continue;
		s->lib = xrealloc(s->lib, (s->nlib + 1) * sizeof *s->lib);
		m4lib* l = &s->lib[s->nlib++];
		memset(l, 0, sizeof *l);
		l->label = xstrdup(label);
		l->path = xstrdup(str_of(libs->v[i], "path") ? str_of(libs->v[i], "path") : "");
	}
	const m4v* fds = m4v_get(o, "function_descriptors");
	const m4v* l = m4v_get(fds, "library_function_descriptors");
	for (size_t i = 0; l && l->t == M4V_ARR && i < l->n; i++)
		if (str_of(l->v[i], "label")) m4v_push(s->lfd, m4v_dup(l->v[i]));
	l = m4v_get(fds, "specialized_function_descriptors");
	for (size_t i = 0; l && l->t == M4V_ARR && i < l->n; i++)
		if (str_of(l->v[i], "label")) m4v_push(s->sfd, m4v_dup(l->v[i]));
	const m4v* pds = m4v_get(o, "pipeline_descriptors");
	for (int k = 1; k < 5; k++) {
		char key[64];
		snprintf(key, sizeof key, "%s_pipeline_descriptors", variants[k].kind);
		const m4v* a = m4v_get(pds, key);
		for (size_t i = 0; a && a->t == M4V_ARR && i < a->n; i++) m4v_push(s->pipes[k], m4v_dup(a->v[i]));
	}
	const m4v* b = m4v_get(o, "binary_function_descriptors");
	for (size_t i = 0; b && b->t == M4V_ARR && i < b->n; i++)
		if (str_of(b->v[i], "function_descriptor")) m4v_push(s->bins, m4v_dup(b->v[i]));
	m4v_free(o);
	return s;
}

int m4set_load_libraries(m4set* s, const char* dir, char* err, size_t errlen)
{
	for (size_t i = 0; i < s->nlib; i++) {
		char p[4096];
		const char* path = s->lib[i].path;
		if (path[0] == '/' || !dir)
			snprintf(p, sizeof p, "%s", path);
		else
			snprintf(p, sizeof p, "%s/%s", dir, path);
		FILE* f = fopen(p, "rb");
		if (!f) {
			seterr(err, errlen, "cannot open %s", p);
			return -1;
		}
		uint8_t* d = NULL;
		size_t n = 0, cap = 0;
		for (;;) {
			if (n == cap) d = xrealloc(d, cap = cap ? cap * 2 : 65536);
			size_t r = fread(d + n, 1, cap - n, f);
			if (!r) break;
			n += r;
		}
		fclose(f);
		lib_parse(&s->lib[i], d, n, 1);
		free(d);
	}
	return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// A pipeline descriptor of the script -> its Air.PipelineScript (as applegpu-nt's metal-script stage makes it)

static void cp(m4v* dst, const char* dk, const m4v* src, const char* sk)
{
	const m4v* v = m4v_get(src, sk);
	if (v) m4v_set(dst, dk, m4v_dup(v));
}

static void cp_same(m4v* dst, const m4v* src, const char* const* keys)
{
	for (; *keys; keys++) cp(dst, *keys, src, *keys);
}

static int names_of(const m4set* s, const m4v* labels, m4v* out, char* err, size_t errlen)
{
	for (size_t i = 0; labels && labels->t == M4V_ARR && i < labels->n; i++) {
		const char* name = labels->v[i]->t == M4V_STR ? fd_function_name(s, labels->v[i]->s) : NULL;
		if (!name) {
			seterr(err, errlen, "linked function %s is no function descriptor of the set",
			       labels->v[i]->t == M4V_STR ? labels->v[i]->s : "(not a label)");
			return -1;
		}
		m4v_push(out, m4v_str(name));
	}
	return 0;
}

static int air_linked(const m4set* s, m4v* dst, const m4v* sl, char* err, size_t errlen)
{
	if (!sl || sl->t != M4V_OBJ) return 0;
	m4v* o = m4v_obj();
	m4v* fs = m4v_arr();
	m4v* ps = m4v_arr();
	if (names_of(s, m4v_get(sl, "function_descriptors"), fs, err, errlen) ||
	    names_of(s, m4v_get(sl, "private_function_descriptors"), ps, err, errlen)) {
		m4v_free(fs);
		m4v_free(ps);
		m4v_free(o);
		return -1;
	}
	if (fs->n) m4v_set(o, "functions", fs); else m4v_free(fs);
	if (ps->n) m4v_set(o, "private_functions", ps); else m4v_free(ps);
	const m4v* g = m4v_get(sl, "groups");
	if (g && g->t == M4V_ARR && g->n) m4v_set(o, "groups", m4v_dup(g));
	m4v_set(dst, "linked_functions", o);
	return 0;
}

static int air_function(const m4set* s, m4v* dst, const char* dk, const m4v* src, const char* sk, char* err,
                        size_t errlen)
{
	const char* label = str_of(src, sk);
	if (!label) return 0;
	const char* name = fd_function_name(s, label);
	if (!name) {
		seterr(err, errlen, "%s %s is no function descriptor of the set", sk, label);
		return -1;
	}
	m4v_set(dst, dk, m4v_str(name));
	return 0;
}

// A fragment stage's descriptor: the color attachments and the rasterization state
static m4v* air_fragment(const m4v* d)
{
	m4v* f = m4v_obj();
	static const char* const same[] = {"raster_sample_count", "color_sample_count", "sample_mask", "sample_coverage",
	                                   "sample_coverage_invert", "color_attachment_mapping_state",
	                                   "logic_operation_enabled", "logic_operation", "alpha_test_enabled",
	                                   "alpha_test_function", "point_smooth_enabled", "depth_stencil_write_disabled",
	                                   "needs_custom_border_color_samplers", "support_indirect_command_buffers",
	                                   "rasterization_enabled", NULL};
	cp_same(f, d, same);
	cp(f, "alpha_to_coverage_enabled", d, "alpha_to_coverage_state");
	cp(f, "alpha_to_one_enabled", d, "alpha_to_one_state");
	cp(f, "support_external_binary_functions", d, "support_fragment_binary_linking");
	cp(f, "depth_compare_clamp_mask", d, "fragment_depth_compare_clamp_mask");
	cp(f, "function_options", d, "options");
	const m4v* ca = m4v_get(d, "color_attachments");
	if (ca && ca->t == M4V_ARR) {
		m4v* a = m4v_set(f, "color_attachments", m4v_arr());
		for (size_t i = 0; i < ca->n; i++) {
			m4v* c = m4v_push(a, m4v_dup(ca->v[i]));
			m4v* b = m4v_take(c, "blending_state");
			if (b) m4v_set(c, "blending_enabled", b);
		}
	}
	m4v_set(f, "depth_attachment_pixel_format", m4v_int(651));    // AnyDepth
	m4v_set(f, "stencil_attachment_pixel_format", m4v_int(652));  // AnyStencil
	return f;
}

m4v* m4set_air(const m4set* s, const char* kind, const m4v* d, char* err, size_t errlen)
{
	int k = variant_of(kind);
	if (!k || !d || d->t != M4V_OBJ) {
		seterr(err, errlen, "no pipeline descriptor of kind %s", kind ? kind : "(none)");
		return NULL;
	}
	m4v* p = m4v_obj();
	int bad = 0;
	if (k == 2) {  // compute
		bad |= air_function(s, p, "compute_function", d, "compute_function_descriptor", err, errlen);
		m4v* c = m4v_set(p, "compute_descriptor", m4v_obj());
		static const char* const same[] = {"threadgroup_size_is_multiple_of_thread_execution_width",
		                                   "max_total_threads_per_threadgroup", "required_threads_per_threadgroup",
		                                   "support_indirect_command_buffers", "needs_custom_border_color_samplers",
		                                   "optimize_for_persistent_kernel", "forward_progress_usage",
		                                   "contention_relief", NULL};
		cp_same(c, d, same);
		cp(c, "support_external_binary_functions", d, "support_binary_linking");
		cp(c, "function_options", d, "options");
		bad |= air_linked(s, c, m4v_get(d, "static_linking_descriptor"), err, errlen);
	} else if (k == 1) {  // render
		bad |= air_function(s, p, "vertex_function", d, "vertex_function_descriptor", err, errlen);
		bad |= air_function(s, p, "fragment_function", d, "fragment_function_descriptor", err, errlen);
		m4v* v = m4v_set(p, "vertex_descriptor", m4v_obj());
		cp(v, "input_descriptor", d, "vertex_descriptor");
		static const char* const same[] = {"input_primitive_topology", "max_vertex_amplification_count",
		                                   "support_indirect_command_buffers", "rasterization_enabled",
		                                   "clip_distance_enable_mask", "needs_custom_border_color_samplers", NULL};
		cp_same(v, d, same);
		cp(v, "support_external_binary_functions", d, "support_vertex_binary_linking");
		cp(v, "depth_compare_clamp_mask", d, "vertex_depth_compare_clamp_mask");
		cp(v, "function_options", d, "options");
		bad |= air_linked(s, v, m4v_get(d, "vertex_static_linking_descriptor"), err, errlen);
		m4v* f = m4v_set(p, "fragment_descriptor", air_fragment(d));
		bad |= air_linked(s, f, m4v_get(d, "fragment_static_linking_descriptor"), err, errlen);
	} else if (k == 3) {  // tile
		bad |= air_function(s, p, "tile_function", d, "tile_function_descriptor", err, errlen);
		m4v* t = m4v_set(p, "tile_descriptor", m4v_obj());
		static const char* const same[] = {"threadgroup_size_matches_tile_size", "max_total_threads_per_threadgroup",
		                                   "required_threads_per_threadgroup", "raster_sample_count",
		                                   "color_sample_count", "color_attachments", NULL};
		cp_same(t, d, same);
		cp(t, "support_external_binary_functions", d, "support_binary_linking");
		cp(t, "function_options", d, "options");
		bad |= air_linked(s, t, m4v_get(d, "static_linking_descriptor"), err, errlen);
	} else {  // mesh
		bad |= air_function(s, p, "object_function", d, "object_function_descriptor", err, errlen);
		bad |= air_function(s, p, "mesh_function", d, "mesh_function_descriptor", err, errlen);
		bad |= air_function(s, p, "fragment_function", d, "fragment_function_descriptor", err, errlen);
		m4v* o = m4v_set(p, "object_descriptor", m4v_obj());
		cp(o, "threadgroup_size_is_multiple_of_thread_execution_width", d,
		   "object_threadgroup_size_is_multiple_of_thread_execution_width");
		cp(o, "max_total_threads_per_threadgroup", d, "max_total_threads_per_object_threadgroup");
		cp(o, "required_threads_per_threadgroup", d, "required_threads_per_object_threadgroup");
		static const char* const osame[] = {"payload_memory_length", "max_total_threadgroups_per_mesh_grid",
		                                    "max_vertex_amplification_count", "support_indirect_command_buffers",
		                                    "needs_custom_border_color_samplers", NULL};
		cp_same(o, d, osame);
		cp(o, "support_external_binary_functions", d, "support_object_binary_linking");
		cp(o, "function_options", d, "options");
		bad |= air_linked(s, o, m4v_get(d, "object_static_linking_descriptor"), err, errlen);
		m4v* m = m4v_set(p, "mesh_descriptor", m4v_obj());
		cp(m, "threadgroup_size_is_multiple_of_thread_execution_width", d,
		   "mesh_threadgroup_size_is_multiple_of_thread_execution_width");
		cp(m, "max_total_threads_per_threadgroup", d, "max_total_threads_per_mesh_threadgroup");
		cp(m, "required_threads_per_threadgroup", d, "required_threads_per_mesh_threadgroup");
		static const char* const msame[] = {"payload_memory_length", "max_vertex_amplification_count",
		                                    "support_indirect_command_buffers", "rasterization_enabled",
		                                    "clip_distance_enable_mask", "needs_custom_border_color_samplers", NULL};
		cp_same(m, d, msame);
		cp(m, "support_external_binary_functions", d, "support_mesh_binary_linking");
		cp(m, "function_options", d, "options");
		bad |= air_linked(s, m, m4v_get(d, "mesh_static_linking_descriptor"), err, errlen);
		m4v* f = m4v_set(p, "fragment_descriptor", air_fragment(d));
		bad |= air_linked(s, f, m4v_get(d, "fragment_static_linking_descriptor"), err, errlen);
	}
	if (bad) {
		m4v_free(p);
		return NULL;
	}
	m4v* out = m4v_obj();
	m4v* ver = m4v_set(out, "version", m4v_obj());
	m4v_set(ver, "major", m4v_int(0));
	m4v_set(ver, "minor", m4v_int(4));
	m4v_set(ver, "sub_minor", m4v_int(0));
	m4v_set(out, "generator", m4v_int(1));  // NativeTranslator
	m4v_set(out, "pipeline_type", m4v_int(k));
	m4v* u = m4v_set(out, "pipeline", m4v_obj());
	m4v_set(u, variants[k].kind, p);
	return out;
}

// The stage function descriptors of a pipeline, in AIR_PIPELINE's order
static int stage_keys(int k, const char* keys[3])
{
	switch (k) {
	case 1: keys[0] = "vertex_function_descriptor", keys[1] = "fragment_function_descriptor"; return 2;
	case 2: keys[0] = "compute_function_descriptor"; return 1;
	case 3: keys[0] = "tile_function_descriptor"; return 1;
	case 4:
		keys[0] = "object_function_descriptor", keys[1] = "mesh_function_descriptor";
		keys[2] = "fragment_function_descriptor";
		return 3;
	}
	return 0;
}

// The bitcode hash of a library function descriptor's function (and its library), if the set knows it
static int fd_hash(const m4set* s, const char* label, uint8_t out[32], size_t* lib)
{
	const m4v* fd = fd_find(s, label);
	const char* name = str_of(fd, "name");
	const char* l = str_of(fd, "library");
	if (!name) return 0;
	for (size_t i = 0; i < s->nlib; i++) {
		if (l && strcmp(s->lib[i].label, l)) continue;
		for (size_t j = 0; j < s->lib[i].nf; j++)
			if (!strcmp(s->lib[i].fname[j], name)) {
				memcpy(out, s->lib[i].fhash[j], 32);
				if (lib) *lib = i;
				return 1;
			}
		if (l) return 0;
	}
	return 0;
}

int m4set_function_hash(const m4set* s, const char* label, uint8_t out[32])
{
	return label && fd_hash(s, label, out, NULL) ? 0 : -1;
}

int m4set_stage_hashes(const m4set* s, const char* kind, const m4v* desc, uint8_t (*out)[32], int max)
{
	const char* keys[3];
	int n = stage_keys(variant_of(kind), keys), got = 0;
	for (int i = 0; i < n && got < max; i++) {
		const char* label = str_of(desc, keys[i]);
		if (label && fd_hash(s, label, out[got], NULL)) got++;
	}
	return got;
}

// ---------------------------------------------------------------------------------------------------------------
// The form two Air.PipelineScripts are compared in: the pipeline alone, scalars at their defaults and empty
// tables dropped (Apple writes some, the script cannot say others), function names without the
// "__air_resolved__::" renaming, no max_call_stack_depth (a dynamic linking value, given at build time).

const char* m4_function_base(const char* name, char* buf, size_t len)
{
	static const char pre[] = "__air_resolved__::";
	if (strncmp(name, pre, sizeof pre - 1)) return name;
	const char* b = name + sizeof pre - 1;
	const char* u = strrchr(b, '_');
	size_t n = strlen(b);
	if (u && u[1] && strspn(u + 1, "0123456789") == strlen(u + 1)) n = (size_t)(u - b);
	if (n >= len) n = len - 1;
	memcpy(buf, b, n);
	buf[n] = 0;
	return buf;
}

static int resolved_name(const char* s) { return !strncmp(s, "__air_resolved__::", 18); }

static m4v* canon(const m4v* v, const m4st* t, int* resolved)
{
	m4v* o = m4v_obj();
	for (const m4sf* f = t->f; f->name; f++) {
		const m4v* x = m4v_get(v, f->name);
		if (!x || !strcmp(f->name, "max_call_stack_depth")) continue;
		char buf[512];
		switch (f->type) {
		case T_BOOL:
		case T_U8:
		case T_U16:
		case T_U32:
		case T_U64:
		case T_F32:
			if (is_num(x) && num(x) != f->def) m4v_set(o, f->name, f->type == T_F32 ? m4v_flt(num(x)) : m4v_int(ival(x)));
			break;
		case T_STR:
			if (x->t != M4V_STR) break;
			if (f->fn && resolved_name(x->s)) *resolved = 1;
			m4v_set(o, f->name, m4v_str(f->fn ? m4_function_base(x->s, buf, sizeof buf) : x->s));
			break;
		case T_VSTR:
		case T_VU64: {
			if (x->t != M4V_ARR || !x->n) break;
			m4v* a = m4v_set(o, f->name, m4v_arr());
			for (size_t i = 0; i < x->n; i++) {
				const m4v* e = x->v[i];
				if (e->t == M4V_STR) {
					if (f->fn && resolved_name(e->s)) *resolved = 1;
					m4v_push(a, m4v_str(f->fn ? m4_function_base(e->s, buf, sizeof buf) : e->s));
				} else
					m4v_push(a, m4v_int(is_num(e) ? ival(e) : 0));
			}
			break;
		}
		case T_TAB: {
			if (x->t != M4V_OBJ) break;
			m4v* c = canon(x, f->sub, resolved);
			if (c->n)
				m4v_set(o, f->name, c);
			else
				m4v_free(c);
			break;
		}
		case T_VTAB: {
			if (x->t != M4V_ARR) break;
			m4v* a = m4v_arr();
			for (size_t i = 0; i < x->n; i++) m4v_push(a, x->v[i]->t == M4V_OBJ ? canon(x->v[i], f->sub, resolved) : m4v_obj());
			while (a->n && !a->v[a->n - 1]->n) m4v_free(a->v[--a->n]);
			if (a->n)
				m4v_set(o, f->name, a);
			else
				m4v_free(a);
			break;
		}
		}
	}
	return o;
}

static m4v* canon_script(const m4v* air, int* resolved)
{
	const m4v* u = m4v_get(air, "pipeline");
	if (!u || u->t != M4V_OBJ || u->n != 1) return NULL;
	int k = variant_of(u->k[0]);
	if (!k || u->v[0]->t != M4V_OBJ) return NULL;
	m4v* o = m4v_obj();
	m4v_set(o, variants[k].kind, canon(u->v[0], variants[k].t, resolved));
	return o;
}

char* m4_air_canonical(const m4v* air)
{
	int r = 0;
	m4v* c = canon_script(air, &r);
	char* s = m4v_json(c, M4J_SORT);
	m4v_free(c);
	return s;
}

// ---------------------------------------------------------------------------------------------------------------
// AIR-NT archives: an Apple GPU Mach-O (CPU_TYPE 0x01000013, MH_FILESET-like file type 13) whose __AIR_DATA
// segment holds eight tables, each named by an LC_NOTE whose data is {u64 table offset, u64 count}.

enum { LC_SEGMENT_64 = 0x19, LC_UUID = 0x1b, LC_NOTE = 0x31, LC_BUILD_VERSION = 0x32 };
#define CPU_APPLE_GPU 0x01000013u
static const char* const notes[8] = {"AIR_METALLIB", "AIR_MODULE",   "AIR_DESCRIPTOR", "AIR_OBJECT",
                                     "AIR_OBJECT_INDEX", "AIR_PIPELINE", "AIR_HASHES",  "AIR_STRTABLE"};

typedef struct {
	uint8_t hash[32];
	uint32_t lib;
} module;

static int mod_cmp(const void* a, const void* b) { return memcmp(((const module*)a)->hash, ((const module*)b)->hash, 32); }

typedef struct {
	uint8_t key[32];
	uint8_t* airp;  // an Air.PipelineScript, or a binary function's Air.FunctionScript
	size_t len;
	size_t at;  // file offset
	uint32_t align;
} descr;

// The descriptor of these bytes (equal ones are one; takes b)
static size_t add_descr(descr* ds, size_t* nd, uint8_t* b, size_t len, uint32_t align)
{
	uint8_t key[32];
	m4_sha256(b, len, key);
	for (size_t i = 0; i < *nd; i++)
		if (!memcmp(ds[i].key, key, 32)) {
			free(b);
			return i;
		}
	memcpy(ds[*nd].key, key, 32);
	ds[*nd].airp = b;
	ds[*nd].len = len;
	ds[*nd].align = align;
	return (*nd)++;
}

// The module of a function descriptor's bitcode (added when new), or 0xffffffff when the set does not know it
static uint32_t add_module(const m4set* s, const char* label, module* mods, size_t* nm)
{
	uint8_t h[32];
	size_t lib;
	if (!label || !fd_hash(s, label, h, &lib)) return 0xffffffffu;
	for (size_t i = 0; i < *nm; i++)
		if (!memcmp(mods[i].hash, h, 32)) return (uint32_t)i;
	memcpy(mods[*nm].hash, h, 32);
	mods[*nm].lib = (uint32_t)lib;
	return (uint32_t)(*nm)++;
}

static void put_name16(uint8_t* p, const char* s)
{
	memset(p, 0, 16);
	memcpy(p, s, strlen(s) < 16 ? strlen(s) : 16);
}

int m4set_archive(const m4set* s, uint32_t cpusubtype, uint32_t platform, uint32_t minos, uint8_t** out, size_t* len,
                  char* err, size_t errlen)
{
	*out = NULL;
	*len = 0;
	size_t np = m4set_count(s), nb = s->bins->n;
	if (!np && !nb) {
		seterr(err, errlen, "no pipelines and no binary functions");
		return -1;
	}
	// descriptors (one per pipeline and binary function; equal ones are one), their stages' modules
	descr* ds = calloc(np + nb + 1, sizeof *ds);
	size_t nd = 0;
	size_t* pdesc = calloc(np + 1, sizeof *pdesc);  // pipeline -> descriptor (before sorting)
	int* pkind = calloc(np + 1, sizeof *pkind);
	uint32_t(*pmod)[3] = calloc(np + 1, sizeof *pmod);  // pipeline stage -> module index, or -1; filled below
	int* pstages = calloc(np + 1, sizeof *pstages);
	module* mods = calloc(np * 3 + nb + 1, sizeof *mods);
	size_t* bdesc = calloc(nb + 1, sizeof *bdesc);      // binary function -> descriptor
	uint32_t* bmod = calloc(nb + 1, sizeof *bmod);      // binary function -> module, or -1
	size_t nm = 0, p = 0;
	int rc = -1;
	static const int order[] = {1, 2, 3, 4};  // render, compute, tile, mesh: AIR_PIPELINE's order
	for (int oi = 0; oi < 4; oi++) {
		int k = order[oi];
		for (size_t j = 0; j < s->pipes[k]->n; j++, p++) {
			const m4v* d = s->pipes[k]->v[j];
			m4v* air = m4set_air(s, variants[k].kind, d, err, errlen);
			if (!air) goto done;
			size_t blen;
			uint8_t* b = m4_airp_encode(air, &blen);
			m4v_free(air);
			pdesc[p] = add_descr(ds, &nd, b, blen, 16);
			pkind[p] = k;
			const char* keys[3];
			pstages[p] = stage_keys(k, keys);
			for (int st = 0; st < pstages[p]; st++) {
				const char* label = str_of(d, keys[st]);
				pmod[p][st] = 0xffffffffu;
				if (!label) continue;
				uint32_t mi = add_module(s, label, mods, &nm);
				pmod[p][st] = mi == 0xffffffffu ? 0xfffffffeu : mi;  // 0xfffffffe: a stage with no known module
			}
		}
	}
	// binary functions: an object of the function's module and the visible function script, in no pipeline
	for (size_t j = 0; j < nb; j++) {
		uint8_t* b = malloc(sizeof airf_visible);
		if (!b) abort();
		memcpy(b, airf_visible, sizeof airf_visible);
		bdesc[j] = add_descr(ds, &nd, b, sizeof airf_visible, 4);
		bmod[j] = add_module(s, str_of(s->bins->v[j], "function_descriptor"), mods, &nm);
	}
	// modules and descriptors sorted (by hash, by key) as Apple's are; remap the indices
	{
		module* sorted = calloc(nm + 1, sizeof *sorted);
		memcpy(sorted, mods, nm * sizeof *mods);
		qsort(sorted, nm, sizeof *sorted, mod_cmp);
		for (size_t q = 0; q < np + nb; q++)
			for (int st = 0; st < (q < np ? pstages[q] : 1); st++) {
				uint32_t* m = q < np ? &pmod[q][st] : &bmod[q - np];
				if (*m >= nm) continue;
				for (size_t i = 0; i < nm; i++)
					if (!memcmp(sorted[i].hash, mods[*m].hash, 32)) {
						*m = (uint32_t)i;
						break;
					}
			}
		memcpy(mods, sorted, nm * sizeof *mods);
		free(sorted);
		size_t* rank = calloc(nd + 1, sizeof *rank);
		for (size_t i = 0; i < nd; i++)
			for (size_t j = 0; j < nd; j++)
				if (memcmp(ds[j].key, ds[i].key, 32) < 0) rank[i]++;
		descr* dsorted = calloc(nd + 1, sizeof *dsorted);
		for (size_t i = 0; i < nd; i++) dsorted[rank[i]] = ds[i];
		for (size_t q = 0; q < np; q++) pdesc[q] = rank[pdesc[q]];
		for (size_t q = 0; q < nb; q++) bdesc[q] = rank[bdesc[q]];
		memcpy(ds, dsorted, nd * sizeof *ds);
		free(dsorted);
		free(rank);
	}
	{
		// the libraries in Apple's order (by metallib MD5), and the string table: "" then each library's path
		size_t* lorder = calloc(s->nlib + 1, sizeof *lorder);  // AIR_METALLIB entry -> library
		size_t* lrank = calloc(s->nlib + 1, sizeof *lrank);    // library -> AIR_METALLIB entry
		for (size_t i = 0; i < s->nlib; i++)
			for (size_t j = 0; j < s->nlib; j++) {
				const m4lib *x = &s->lib[j], *y = &s->lib[i];
				int c = x->has_md5 != y->has_md5 ? y->has_md5 - x->has_md5 : memcmp(x->md5, y->md5, 16);
				if (c < 0 || (!c && j < i)) lrank[i]++;
			}
		for (size_t i = 0; i < s->nlib; i++) lorder[lrank[i]] = i;
		sbuf str = {0};
		sb_put(&str, "", 1);
		size_t* stroff = calloc(s->nlib + 1, sizeof *stroff);
		for (size_t i = 0; i < s->nlib; i++) {
			stroff[i] = str.n;
			sb_put(&str, s->lib[lorder[i]].path, strlen(s->lib[lorder[i]].path) + 1);
		}
		size_t nobj = nb;
		for (size_t q = 0; q < np; q++)
			for (int st = 0; st < pstages[q]; st++)
				if (pmod[q][st] != 0xffffffffu) nobj++;
		size_t piplen = 0;
		for (size_t q = 0; q < np; q++) piplen += 4 * (1 + (size_t)pstages[q]);
		// layout: header and load commands, the note headers, the tables, then __TEXT,__descriptor
		const size_t ncmds = 12, sizeofcmds = 72 + 8 * 40 + (72 + 80) + 24 + 24;
		size_t at = 32 + sizeofcmds;
		size_t notehdr = at;
		at += 8 * 16;
		size_t tab[8], cnt[8], tlen[8];
		cnt[0] = s->nlib, tlen[0] = 40 * s->nlib;
		cnt[1] = nm, tlen[1] = 40 * nm;
		cnt[2] = nd, tlen[2] = 56 * nd;
		cnt[3] = nobj, tlen[3] = 36 * nobj;
		cnt[4] = 0, tlen[4] = 0;
		cnt[5] = np, tlen[5] = piplen;
		cnt[6] = 0, tlen[6] = 0;
		cnt[7] = str.n, tlen[7] = str.n;
		for (int i = 0; i < 8; i++) {
			tab[i] = at;
			at += tlen[i];
		}
		size_t text = (at + 15) & ~(size_t)15;
		size_t dat = text;
		for (size_t i = 0; i < nd; i++) {
			dat = (dat + 15) & ~(size_t)15;
			ds[i].at = dat;
			dat += ds[i].len;
		}
		size_t total = (dat + 15) & ~(size_t)15;
		uint8_t* f = calloc(total, 1);
		if (!f) abort();
		// mach_header_64
		put32(f, 0xfeedfacf);
		put32(f + 4, CPU_APPLE_GPU);
		put32(f + 8, cpusubtype);
		put32(f + 12, 13);
		put32(f + 16, (uint32_t)ncmds);
		put32(f + 20, (uint32_t)sizeofcmds);
		uint8_t* c = f + 32;
		// LC_SEGMENT_64 __AIR_DATA: the header up to __TEXT
		put32(c, LC_SEGMENT_64);
		put32(c + 4, 72);
		put_name16(c + 8, "__AIR_DATA");
		put64(c + 24, 0);
		put64(c + 32, text);
		put64(c + 40, 0);
		put64(c + 48, text);
		c += 72;
		for (int i = 0; i < 8; i++, c += 40) {
			put32(c, LC_NOTE);
			put32(c + 4, 40);
			put_name16(c + 8, notes[i]);
			put64(c + 24, notehdr + 16 * (size_t)i);
			put64(c + 32, 16);
			put64(f + notehdr + 16 * (size_t)i, tab[i]);
			put64(f + notehdr + 16 * (size_t)i + 8, cnt[i]);
		}
		// LC_SEGMENT_64 __TEXT with __descriptor (no GPU code: no __compute, __vertex, ... sections)
		put32(c, LC_SEGMENT_64);
		put32(c + 4, 72 + 80);
		put_name16(c + 8, "__TEXT");
		put64(c + 24, text);
		put64(c + 32, total - text);
		put64(c + 40, text);
		put64(c + 48, total - text);
		put32(c + 64, 1);  // nsects
		put_name16(c + 72, "__descriptor");
		put_name16(c + 88, "__TEXT");
		put64(c + 104, text);
		put64(c + 112, dat - text);
		put32(c + 120, (uint32_t)text);
		c += 152;
		put32(c, LC_BUILD_VERSION);
		put32(c + 4, 24);
		put32(c + 8, platform);
		put32(c + 12, minos);
		c += 24;
		put32(c, LC_UUID);
		put32(c + 4, 24);
		uint8_t* uuid = c + 8;
		// the tables
		for (size_t i = 0; i < s->nlib; i++) {  // AIR_METALLIB: {md5 of the metallib, path, 0, external}
			uint8_t* e = f + tab[0] + 40 * i;
			const m4lib* l = &s->lib[lorder[i]];
			if (l->has_md5) memcpy(e, l->md5, 16);
			put64(e + 16, stroff[i]);
			put64(e + 32, 1);
		}
		for (size_t i = 0; i < nm; i++) {  // AIR_MODULE: {bitcode hash, its library's AIR_METALLIB entry}
			memcpy(f + tab[1] + 40 * i, mods[i].hash, 32);
			put64(f + tab[1] + 40 * i + 32, lrank[mods[i].lib]);
		}
		for (size_t i = 0; i < nd; i++) {  // AIR_DESCRIPTOR: {key, offset, size, alignment}
			uint8_t* e = f + tab[2] + 56 * i;
			memcpy(e, ds[i].key, 32);
			put64(e + 32, ds[i].at);
			put64(e + 40, ds[i].len);
			put64(e + 48, ds[i].align);
			memcpy(f + ds[i].at, ds[i].airp, ds[i].len);
		}
		// AIR_OBJECT (a stage: {module, descriptor, no code}) and AIR_PIPELINE ({kind, its stages' objects})
		size_t oi = 0;
		uint8_t* pr = f + tab[5];
		for (size_t q = 0; q < np; q++) {
			put32(pr, variants[pkind[q]].record);
			pr += 4;
			for (int st = 0; st < pstages[q]; st++, pr += 4) {
				if (pmod[q][st] == 0xffffffffu) {
					put32(pr, 0xffffffffu);
					continue;
				}
				uint8_t* e = f + tab[3] + 36 * oi;
				put32(e, pmod[q][st] < nm ? pmod[q][st] : 0xffffffffu);
				put32(e + 4, (uint32_t)pdesc[q]);
				put32(pr, (uint32_t)oi++);
			}
		}
		for (size_t j = 0; j < nb; j++, oi++) {  // binary functions: objects no pipeline names
			uint8_t* e = f + tab[3] + 36 * oi;
			put32(e, bmod[j] < nm ? bmod[j] : 0xffffffffu);
			put32(e + 4, (uint32_t)bdesc[j]);
		}
		memcpy(f + tab[7], str.p, str.n);
		uint8_t h[32];
		m4_sha256(f, total, h);
		memcpy(uuid, h, 16);
		*out = f;
		*len = total;
		rc = 0;
		free(stroff);
		free(lorder);
		free(lrank);
		free(str.p);
	}
done:
	for (size_t i = 0; i < nd; i++) free(ds[i].airp);
	free(ds);
	free(pdesc);
	free(pkind);
	free(pmod);
	free(pstages);
	free(mods);
	free(bdesc);
	free(bmod);
	return rc;
}

typedef struct {
	m4v* air;
	m4v* canon;
	int resolved;
	uint8_t (*h)[32];
	int nh;
} apipe;

struct m4arch {
	apipe* p;
	size_t n;
	size_t slices;
	uint8_t (*fh)[32];  // the binary functions: their modules' bitcode hashes
	size_t nf;
};

void m4arch_free(m4arch* a)
{
	if (!a) return;
	for (size_t i = 0; i < a->n; i++) {
		m4v_free(a->p[i].air);
		m4v_free(a->p[i].canon);
		free(a->p[i].h);
	}
	free(a->p);
	free(a->fh);
	free(a);
}

size_t m4arch_count(const m4arch* a) { return a ? a->n : 0; }
size_t m4arch_function_count(const m4arch* a) { return a ? a->nf : 0; }
size_t m4arch_slices(const m4arch* a) { return a ? a->slices : 0; }
const m4v* m4arch_air(const m4arch* a, size_t i) { return a && i < a->n ? a->p[i].air : NULL; }

// A table a note names: its offset and count, checked to fit entries of es bytes
static int note_table(const uint8_t* d, size_t n, uint64_t off, uint64_t size, size_t es, uint64_t* tab, uint64_t* cnt)
{
	if (size < 16 || off > n || n - off < 16) return -1;
	*tab = get64(d + off);
	*cnt = get64(d + off + 8);
	if (!es) return *tab <= n ? 0 : -1;
	if (*tab > n || *cnt > (n - *tab) / es) return -1;
	return 0;
}

static int read_slice(m4arch* a, const uint8_t* d, size_t n, char* err, size_t errlen)
{
	if (n < 32 || get32(d) != 0xfeedfacf) {
		seterr(err, errlen, "not a 64-bit Mach-O");
		return -1;
	}
	if (get32(d + 4) != CPU_APPLE_GPU) {
		seterr(err, errlen, "a Mach-O of CPU type 0x%x, not an Apple GPU", get32(d + 4));
		return -1;
	}
	uint32_t ncmds = get32(d + 16), sizeofcmds = get32(d + 20);
	if (sizeofcmds > n - 32) {
		seterr(err, errlen, "load commands past the end");
		return -1;
	}
	uint64_t noff[8] = {0}, nsize[8] = {0};
	int have[8] = {0};
	size_t at = 32, end = 32 + (size_t)sizeofcmds;
	for (uint32_t i = 0; i < ncmds; i++) {
		if (at + 8 > end) break;
		uint32_t cmd = get32(d + at), cs = get32(d + at + 4);
		if (cs < 8 || cs > end - at) {
			seterr(err, errlen, "a malformed load command");
			return -1;
		}
		if (cmd == LC_NOTE && cs >= 40)
			for (int k = 0; k < 8; k++)
				if (!strncmp((const char*)d + at + 8, notes[k], 16)) {
					noff[k] = get64(d + at + 24);
					nsize[k] = get64(d + at + 32);
					have[k] = 1;
				}
		at += cs;
	}
	if (!have[2]) {
		seterr(err, errlen, "no AIR_DESCRIPTOR note (not an AIR-NT archive)");
		return -1;
	}
	uint64_t tmod = 0, cmod = 0, tdesc, cdesc, tobj = 0, cobj = 0, tidx = 0, cidx = 0;
	if (note_table(d, n, noff[2], nsize[2], 56, &tdesc, &cdesc) ||
	    (have[1] && note_table(d, n, noff[1], nsize[1], 40, &tmod, &cmod)) ||
	    (have[3] && note_table(d, n, noff[3], nsize[3], 36, &tobj, &cobj)) ||
	    (have[4] && note_table(d, n, noff[4], nsize[4], 24, &tidx, &cidx))) {
		seterr(err, errlen, "an AIR table past the end of the file");
		return -1;
	}
	// each descriptor: a pipeline (an Air.PipelineScript: its entry), a binary function (an Air.FunctionScript of a
	// visible function: -2), or something no lookup can name (-1)
	long* which = calloc((size_t)cdesc + 1, sizeof *which);
	if (!which) abort();
	for (uint64_t i = 0; i < cdesc; i++) {
		const uint8_t* e = d + tdesc + 56 * i;
		uint64_t off = get64(e + 32), size = get64(e + 40);
		which[i] = -1;
		if (off > n || size > n - off) {
			seterr(err, errlen, "descriptor %llu past the end of the file", (unsigned long long)i);
			free(which);
			return -1;
		}
		if (airf_type(d + off, (size_t)size) == 5) {
			which[i] = -2;
			continue;
		}
		if (size >= 8 && memcmp(d + off + 4, "AIRP", 4)) continue;
		char derr[128];
		m4v* air = m4_airp_decode(d + off, (size_t)size, derr, sizeof derr);
		if (!air) {
			seterr(err, errlen, "descriptor %llu: %s", (unsigned long long)i, derr);
			free(which);
			return -1;
		}
		int r = 0;
		m4v* c = canon_script(air, &r);
		if (!c) {  // a kind of pipeline this reader does not know: no lookup finds it
			m4v_free(air);
			continue;
		}
		a->p = xrealloc(a->p, (a->n + 1) * sizeof *a->p);
		apipe* p = &a->p[a->n];
		memset(p, 0, sizeof *p);
		p->air = air;
		p->canon = c;
		p->resolved = r;
		which[i] = (long)a->n++;
	}
	// each object's module: its function's bitcode hash (an object index's first module)
	for (uint64_t i = 0; i < cobj; i++) {
		const uint8_t* e = d + tobj + 36 * i;
		uint32_t x = get32(e), di = get32(e + 4), flags = get32(e + 32);
		if (di >= cdesc || which[di] == -1) continue;
		if (flags & 4) {
			if (x >= cidx) continue;
			x = get32(d + tidx + 24 * (uint64_t)x);
		}
		if (x >= cmod) continue;
		const uint8_t* h = d + tmod + 40 * (uint64_t)x;
		if (which[di] == -2) {
			a->fh = xrealloc(a->fh, (a->nf + 1) * sizeof *a->fh);
			memcpy(a->fh[a->nf++], h, 32);
			continue;
		}
		apipe* p = &a->p[which[di]];
		p->h = xrealloc(p->h, (size_t)(p->nh + 1) * sizeof *p->h);
		memcpy(p->h[p->nh++], h, 32);
	}
	free(which);
	a->slices++;
	return 0;
}

m4arch* m4arch_read(const uint8_t* d, size_t n, char* err, size_t errlen)
{
	m4arch* a = calloc(1, sizeof *a);
	if (!a) abort();
	uint32_t magic = n >= 8 ? be32(d) : 0;
	if (magic == 0xcafebabe || magic == 0xcafebabf || magic == 0xcbfebabe) {
		uint32_t na = be32(d + 4);
		size_t es = magic == 0xcafebabf ? 32 : 20;
		if (na > (n - 8) / es) {
			seterr(err, errlen, "a universal header past the end of the file");
			m4arch_free(a);
			return NULL;
		}
		for (uint32_t i = 0; i < na; i++) {
			const uint8_t* e = d + 8 + es * i;
			uint32_t cpu = be32(e);
			uint64_t off = es == 32 ? be64(e + 8) : be32(e + 8), size = es == 32 ? be64(e + 16) : be32(e + 12);
			if (cpu != CPU_APPLE_GPU) continue;  // AIR slices (0x01000017) hold no pipelines
			if (off > n || size > n - off) {
				seterr(err, errlen, "slice %u past the end of the file", i);
				m4arch_free(a);
				return NULL;
			}
			if (read_slice(a, d + off, (size_t)size, err, errlen)) {
				m4arch_free(a);
				return NULL;
			}
		}
		if (!a->slices) {
			seterr(err, errlen, "no Apple GPU slice");
			m4arch_free(a);
			return NULL;
		}
		return a;
	}
	if (read_slice(a, d, n, err, errlen)) {
		m4arch_free(a);
		return NULL;
	}
	return a;
}

long m4arch_find_function(const m4arch* a, const uint8_t hash[32])
{
	for (size_t i = 0; a && i < a->nf; i++)
		if (!memcmp(a->fh[i], hash, 32)) return (long)i;
	return -1;
}

long m4arch_find(const m4arch* a, const m4v* air, const uint8_t (*hashes)[32], int nh)
{
	if (!a) return -1;
	int r = 0;
	m4v* c = canon_script(air, &r);
	if (!c) return -1;
	long hit = -1;
	for (size_t i = 0; i < a->n && hit < 0; i++) {
		const apipe* p = &a->p[i];
		if (!m4v_eq(p->canon, c)) continue;
		// the stage functions' bitcode: functions linked across libraries are new modules, not checked
		int ok = 1;
		if (!p->resolved && p->nh)
			for (int j = 0; j < nh && ok; j++) {
				int found = 0;
				for (int k = 0; k < p->nh && !found; k++) found = !memcmp(p->h[k], hashes[j], 32);
				ok = found;
			}
		if (ok) hit = (long)i;
	}
	m4v_free(c);
	return hit;
}

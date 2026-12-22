// agx3walk: relocate.instructions() in C, over Mesa's AGX3 decoder (agx3_decode.c and the tables
// gen_agx3_tables.py generates from Mesa's agx3{b,c}_tables.txt).
//
// A walk decodes a whole code buffer in one call: at each pc, every form whose constant bits allow the first byte
// and the rest of the root's constant bits is decoded with agx3_decode_form(), and exactly one must reproduce the
// bytes; otherwise the walk stops there. The result is the instructions up to that point (pc, form, size and the
// nonzero fields). Whether a form decodes depends only on the form and the bytes it covers, so a (form, bytes) pair
// decoded before within the same call takes the earlier result; nothing is kept between calls. agx3walk.py builds
// this file into libagx3walk.so and loads it.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "agx3_decode.h"

#define AGX3WALK_ABI 2

#ifndef AGX3WALK_SOURCES
#error "agx3walk.py defines AGX3WALK_SOURCES: the SHA-256 of the sources this library is built from"
#endif

#define EXPORT __attribute__((visibility("default")))

extern const agx3_table agx3b_table, agx3c_table;

struct agx3walk_isa {
   const agx3_table *t;
   uint32_t bucket[257];      // forms[bucket[b]..bucket[b + 1]] may start with byte b
   uint16_t *forms;
};

struct agx3walk {
   uint32_t n;                // instructions decoded
   int32_t status;            // 0: the whole buffer; 1: no single form at error_pc; -1: out of memory
   uint32_t error_pc;
   uint32_t npairs;
   uint32_t *pc;
   uint16_t *form;
   uint8_t *size;
   uint8_t *nfields;          // instruction i: nfields[i] (field, value) pairs from first[i]
   uint32_t *first;
   uint8_t *field;
   uint64_t *value;
};

EXPORT uint32_t
agx3walk_abi(void)
{
   return AGX3WALK_ABI;
}

EXPORT const char *
agx3walk_sources(void)
{
   return AGX3WALK_SOURCES;
}

static bool
root_fixed_ok(const agx3_table *t, uint32_t form, const uint8_t *data, unsigned size)
{
   const agx3_node *n = &t->nodes[t->forms[form].node];
   for (unsigned i = 0; i < n->fixed_n; ++i) {
      const agx3_fixed *fx = &t->fixeds[n->fixed_off + i];
      if (2u * fx->word + 1u >= size)
         return false;
      const uint16_t w = (uint16_t)(data[2u * fx->word] | ((uint16_t)data[2u * fx->word + 1u] << 8));
      if ((w & fx->mask) != fx->value)
         return false;
   }
   return true;
}

// A form is a candidate for lead byte b unless a constant bit of its first byte differs.
static bool
first_byte_ok(const agx3_table *t, uint32_t form, unsigned b)
{
   const agx3_node *n = &t->nodes[t->forms[form].node];
   for (unsigned i = 0; i < n->fixed_n; ++i) {
      const agx3_fixed *fx = &t->fixeds[n->fixed_off + i];
      if (!fx->word && (b & fx->mask) != (fx->value & 0xffu))
         return false;
   }
   return true;
}

EXPORT struct agx3walk_isa *
agx3walk_open(const char *arch)
{
   const agx3_table *t = !strcmp(arch, "agx3b") ? &agx3b_table : !strcmp(arch, "agx3c") ? &agx3c_table : NULL;
   if (!t)
      return NULL;
   struct agx3walk_isa *isa = calloc(1, sizeof(*isa));
   size_t total = 0;
   for (unsigned b = 0; b < 256; ++b)
      for (uint32_t f = 0; f < t->num_forms; ++f)
         total += first_byte_ok(t, f, b);
   if (!isa || !(isa->forms = malloc((total ? total : 1) * sizeof(*isa->forms)))) {
      free(isa);
      return NULL;
   }
   isa->t = t;
   uint32_t k = 0;
   for (unsigned b = 0; b < 256; ++b) {
      isa->bucket[b] = k;
      for (uint32_t f = 0; f < t->num_forms; ++f) {
         if (first_byte_ok(t, f, b))
            isa->forms[k++] = (uint16_t)f;
      }
   }
   isa->bucket[256] = k;
   return isa;
}

EXPORT uint32_t
agx3walk_num_forms(const struct agx3walk_isa *isa)
{
   return isa->t->num_forms;
}

// Form i as agx3_table.py's forms[i] has it: mnemonic name, ep and size.
EXPORT const char *
agx3walk_form(const struct agx3walk_isa *isa, uint32_t i, uint32_t *ep, uint32_t *size)
{
   if (i >= isa->t->num_forms)
      return NULL;
   *ep = isa->t->forms[i].ep;
   *size = isa->t->forms[i].size;
   return agx3_mnemonic_name((enum agx3_mnemonic)isa->t->forms[i].mnemonic);
}

EXPORT void
agx3walk_free(struct agx3walk *w)
{
   if (!w)
      return;
   free(w->pc);
   free(w->form);
   free(w->size);
   free(w->nfields);
   free(w->first);
   free(w->field);
   free(w->value);
   free(w);
}

static bool
grow(void **p, size_t count, size_t each)
{
   void *q = realloc(*p, count * each);
   if (!q)
      return false;
   *p = q;
   return true;
}

// Of the bytes alone: the forms tried on the same bytes share a probe sequence and are told apart by the form.
static uint64_t
bytes_hash(const uint8_t *data, unsigned n)
{
   uint64_t h = 1469598103934665603ull ^ n;
   for (unsigned i = 0; i < n; ++i)
      h = (h ^ data[i]) * 1099511628211ull;
   return h;
}

// What agx3_decode_form() said of a form at the bytes from pc: instruction 1 + instr decoded as it (its fields are
// that instruction's pairs), or 0 when the bytes do not decode as the form.
struct seen {
   uint32_t pc1;              // 1 + the pc of the bytes; 0: an empty slot
   uint32_t instr;
   uint16_t form;
};

// SEEN again, at least twice as large as NEED entries: each entry placed anew by its bytes' hash.
static bool
rehash(struct seen **seen, size_t *slots, size_t need, const agx3_table *t, const uint8_t *code)
{
   size_t n = *slots;
   while (n < 2 * need)
      n *= 2;
   struct seen *to = calloc(n, sizeof(*to));
   if (!to)
      return false;
   for (size_t i = 0; i < *slots; ++i) {
      const struct seen e = (*seen)[i];
      if (!e.pc1)
         continue;
      size_t s = bytes_hash(code + e.pc1 - 1, t->forms[e.form].size) & (n - 1);
      while (to[s].pc1)
         s = (s + 1) & (n - 1);
      to[s] = e;
   }
   free(*seen);
   *seen = to;
   *slots = n;
   return true;
}

EXPORT struct agx3walk *
agx3walk_run(const struct agx3walk_isa *isa, const uint8_t *code, size_t len)
{
   struct agx3walk *w = calloc(1, sizeof(*w));
   if (!w)
      return NULL;
   // Every instruction is at least 2 bytes: at most len / 2 + 1 of them.
   const size_t cap = len / 2 + 1;
   // The pairs seen: a table that grows with them, at most half full.
   size_t slots = 256, pairs_cap = 1024, used = 0;
   struct seen *seen = calloc(slots, sizeof(*seen));
   if (!seen || !(w->pc = malloc(cap * sizeof(*w->pc))) || !(w->form = malloc(cap * sizeof(*w->form))) ||
       !(w->size = malloc(cap)) || !(w->nfields = malloc(cap)) ||
       !(w->first = malloc(cap * sizeof(*w->first))) || !(w->field = malloc(pairs_cap)) ||
       !(w->value = malloc(pairs_cap * sizeof(*w->value)))) {
      free(seen);
      w->status = -1;
      return w;
   }

   const agx3_table *t = isa->t;
   uint64_t fields[AGX3_MAX_FIELDS], match[AGX3_MAX_FIELDS];
   size_t pc = 0;
   while (pc < len) {
      const uint32_t i = w->n;
      unsigned matches = 0;
      uint32_t form = 0, same = 0;
      size_t slot = 0;
      bool fresh = false;
      // Room for an entry per form this pc may try, so that no entry moves while it is walked.
      const size_t tries = isa->bucket[code[pc] + 1] - isa->bucket[code[pc]];
      if (2 * (used + tries) > slots && !rehash(&seen, &slots, used + tries, t, code)) {
         w->status = -1;
         break;
      }
      for (uint32_t k = isa->bucket[code[pc]]; k < isa->bucket[code[pc] + 1] && matches < 2; ++k) {
         const uint32_t f = isa->forms[k];
         const unsigned n = t->forms[f].size;
         if (n > len - pc || !root_fixed_ok(t, f, code + pc, n))
            continue;
         size_t s = bytes_hash(code + pc, n) & (slots - 1);
         for (; seen[s].pc1; s = (s + 1) & (slots - 1)) {
            if (seen[s].form == f && !memcmp(code + seen[s].pc1 - 1, code + pc, n))
               break;
         }
         bool ok;
         if (seen[s].pc1) {
            ok = seen[s].instr != 0;
            if (ok && !matches) {
               form = f;
               same = seen[s].instr;
            }
         } else {
            ok = agx3_decode_form(t, f, code + pc, n, fields);
            if (!ok) {
               seen[s] = (struct seen){.pc1 = (uint32_t)pc + 1, .instr = 0, .form = (uint16_t)f};
               used++;
            }
            if (ok && !matches) {
               form = f;
               same = 0;
               memcpy(match, fields, sizeof(match));
               fresh = true;
               slot = s;
            }
         }
         matches += ok;
      }
      if (matches != 1) {
         w->status = 1;
         w->error_pc = (uint32_t)pc;
         break;
      }
      w->form[i] = (uint16_t)form;
      w->size[i] = (uint8_t)t->forms[form].size;
      if (same) {
         w->nfields[i] = w->nfields[same - 1];
         w->first[i] = w->first[same - 1];
      } else {
         unsigned nonzero = 0;
         for (unsigned f = 0; f < AGX3_MAX_FIELDS; ++f)
            nonzero += match[f] != 0;
         if (w->npairs + nonzero > pairs_cap) {
            while (w->npairs + nonzero > pairs_cap)
               pairs_cap *= 2;
            if (!grow((void **)&w->field, pairs_cap, 1) || !grow((void **)&w->value, pairs_cap, sizeof(*w->value))) {
               w->status = -1;
               break;
            }
         }
         w->nfields[i] = (uint8_t)nonzero;
         w->first[i] = w->npairs;
         for (unsigned f = 0; f < AGX3_MAX_FIELDS; ++f) {
            if (match[f]) {
               w->field[w->npairs] = (uint8_t)f;
               w->value[w->npairs++] = match[f];
            }
         }
         if (fresh) {
            // The slot the lookup stopped at is still free: only failures were added since.
            while (seen[slot].pc1)
               slot = (slot + 1) & (slots - 1);
            seen[slot] = (struct seen){.pc1 = (uint32_t)pc + 1, .instr = i + 1, .form = (uint16_t)form};
            used++;
         }
      }
      w->pc[i] = (uint32_t)pc;
      w->n++;
      pc += w->size[i];
   }
   free(seen);
   return w;
}

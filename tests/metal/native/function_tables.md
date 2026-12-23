# Visible function tables on native AGX

What Apple's compiler emits for `visible_function_table`, `[[visible]]`
functions and `linkedFunctions`, and how the native path runs it. Facts come
from Apple's own output (`applegpu-nt`, Metal toolchain 27B47, iOS 26
simulator AIR, `-platform_version macos 27.3`) for g15s, g16g, g17p and g17s,
decoded with the exact AGX3 tables (`relocate.isa()`, round trip) and
Borealis's own field maps (`compiler/agx3_mem_core.c`, `agx3_sr_core.h`,
`agx3_alu_core.c`). Field numbers are the tables' anonymous ids. An M5 Pro runs
the default suite's `modern_vft_*` cases: one table and three functions. What is
marked **unrun** below (cases `ftab_*` of the extended set) no M5 has run yet; an
M4 and an A18 Pro have, and every case passes there.

## Pipeline script

`MTLComputePipelineDescriptor.linkedFunctions.functions` is the compute
entry's `linked_functions: {"functions": [names]}` in the pipeline script.
The toolchain also knows `binary_functions`, `private_functions`, `groups`,
`max_call_stack_depth`, `support_adding_binary_functions` and, for render,
`vertex_`/`fragment_`/`mesh_`/`object_linked_functions` and
`support_adding_<stage>_binary_functions`.

* With no linked functions a kernel that calls through a table compiles to
  an empty main (the call is undefined, so Apple drops it).
* `support_adding_binary_functions: true` keeps every call indirect but adds
  a register save/restore prologue (`stscs`/`ldscs`, scratch) and a
  `_agc.force_indirect_function_call_support` stub. Not used: it is a
  different ABI with scratch, not a simplification.

## Code layout: one object

Linked functions are compiled **into the kernel's own object**. `__text`
holds the constant program, main and every callee, each a symbol
(`_agc.main.constant_program`, `_agc.main`, `_<name>`), and each callee ends
in `cndret`. Callees may sit before main (six callees: `_f0`..`_f5` at
0x80..0x1c0, main at 0x200) or after it (two callees after main at 0x80).
Each callee has its own `__GPU_METADATA` blob (`_<name>@md`) with fields
0 (registers), 15 and 29, and 14 and 41 if it uses the stack (below); the
kernel's register count (field 0) already covers the callees. With linked functions the kernel's `GPU_LD_MD` and
`GPU_ARCH_LD_MD` sections can be named `__helpers` instead of `__compute`
(`extract.py` keys on the name: the native worker must find them by segment).

Calling convention seen in these objects (same compile, so Apple can choose
it per pipeline; do not assume a fixed ABI): arguments in r10/r11, result in
r10, return with `cndret`.

**A linked function can already be in the caller's module.** The simulator links
`linkedFunctions` into the caller before it asks for the pipeline: always for a
stitched function, which has no library the pipeline script could name. The
worker leaves out a linked function's module if the link defines the function
already, and, among the modules it links, keeps the one that defines more of the
wanted functions (`batch.linked_modules`). Apple's stitcher also marks
`llvm.compiler.used` in each module it makes; that is a symbol of the file format
(LLVM's `FB_FORMAT`), not a definition two modules could clash over
(`batch.defined_symbols`).

**Stack.** A linked function that calls a helper keeps its return state and live
registers on the thread's stack: `srsave`, `copy` to it (destination kind 4),
`incStk` around the `bl`, `rld` with f23=4 (in a constant program that reads an
input) and `srrestore`. Metadata field 14 is the stack in bytes: main's counts
the functions it calls directly, a function's own blob what it and its callees
use (41 is its own frame). With `cndcall` main cannot know, and its field 14 is
0, so the worker adds the largest field 14 among the linked functions to the
launch's scratch (`ftab.indirect_stack`). It refuses a function that calls
through a table beside one with a stack, and a function that needs more registers
or another resource than main's launch gives. **Unrun**: `ftab_stack`,
`ftab_fragment_stack`.

## Two call shapes

**Indirect** (six callees and more, and every case with more than one
table): main loads the 64-bit table entry and runs a waterfall loop:

    cndst ; cndcall <reg pair> ; b -6 (back to cndcall) ; cndend

so lanes with different targets each get their call. `cndcall` takes the
target from a register pair. Text has no relocations.

**Devirtualised** (two callees): no call. Main computes both callees inline,
compares the loaded entry with each callee's address and selects
(`ldimm`/`bit_xor`/`bit_or`/`isel`). The addresses come from two Mach-O
relocations on `ldimm` immediates (f204 field 14), section-relative
(`r_extern = 0`, section 1 = `__text`):

| `r_type` | meaning |
| --- | --- |
| 3 | low 32 bits of the target's address (addend = its `__text` offset) |
| 4 | high 32 bits (addend 0) |

The `ldimm` immediate is scattered across the instruction (not a contiguous
field), so the loader patches it bit by bit. An entry that is neither
address runs the last callee: Metal leaves that undefined.

Both shapes say the same thing: **a table entry is the 64-bit address of the
callee's code**, the same value relocation 3/4 resolves to. The worker binds
the table contents to exactly that value, so the devirtualised compare and
the indirect call agree by construction.

**Where the compare runs.** If every thread uses the same index (a constant, or a
word of a buffer), Apple moves the load of the entry and the compare into the
**constant program**, and main selects by the uniform it leaves. The relocations
then lie before main. An ISF1 patch says so with bit 1 of its half byte
(`ftab.PROGRAM_PATCH`); a driver that applies them names `CP` in its accept
string, and the worker refuses the pipeline by name for any other. The render
import patches the whole image and needs nothing new. **Unrun**:
`ftab_constant_index`; with five functions or more there is nothing to patch
(`ftab_constant_six`).

**How many functions.** One: the call is inlined. Two to four: devirtualised.
Five and more: `cndcall`, and the functions lie before main. A `noinline` function
is called with `bl` in the devirtualised shape.

## Where main finds a table

A kernel with a `visible_function_table` argument asks for a fixed context of
driver buffer slots in its pointer table (pointer kind 5 = Apple's
`BufferType.UserBuffer`, source = buffer index) plus four `Driver`-kind (0)
entries, sources 0x83D00000..3. Seen on every chip, independent of the
table's index:

    42 43 46 47 49 50 51 56 59 63 64 65 66 67   (g17s: no 66)

The constant program reads its inputs from TPS, not from uniforms: Apple's
live uniform halves (GPU_METADATA table 26 vector 3) are compacted, in
ascending order, into TPS from half 8 (`agx3_cprog_input.h`), and an `rld`
with f23=4 reads TPS half f18. Mapped back through the live list, per table k
(k-th `visible_function_table` argument by **ascending buffer index**):

    rld   r0:r1 <- tps[u word 56]        ; the directory, source 51
    rld   r2:r3 <- tps[table k's own buffer word]
    r2:r3 <- r2:r3 << 3 ; r0:r1 += r2:r3
    lddev r0:r1 <- [r0:r1]               ; 64-bit
    copy  u[B_k], u[B_k+2] <- r0, r1     ; B_k: halves past the ranges

and main loads an entry with

    lddev r <- [u B_k + (index << 3) + 256]   ; f73=3 (64 bits), f75=3, f76=256

So source 51 (byte 56 of the pointer table) is a directory of 64-bit
pointers, table k's own buffer word holds an index into it, and the
directory entry points 256 bytes before table k's first entry. Verified on
every chip with one table at buffer 2, 5, 9 and 30, two tables at 5 and 9 and
three at 7, 3, 5. No program reads another context slot. (An earlier reading
took f18 as a uniform half and named slots 43 and 46/47/49 instead; it was
wrong.) A table inside an argument buffer reads it differently and refuses.

With one linked function Apple inlines the call and omits the table's
buffer word while retaining the reflection entry and the callable symbol.
The worker keeps the ISF1 function and table so the client can still make a
handle. Of several tables only those with a word are passed on
(`ftab.called_tables`). If none has one, the worker keeps the first and uses the
declared, unread source 46 word for the zero index, only when the object has no
indirect calls, address relocations or reads of any context word. A missing slot
or an alias with a buffer fails the import. Not covered, and refused by name: a
kernel with two or more functions that never uses its table.

A fragment asks for the same kind of context (g15s: 59 47 48 51 52 56 55 57
54 61 66, four driver entries, 69 68 62 63, then its buffers) with the
directory at source 57, again at byte 56; the same constant program shape
reads it and the table's buffer word, except that it shifts with `sll`.

`__reflection` (`AIRR` FlatBuffer) lists the arguments: a table argument has
kind 9, buffer index in its field 1, type name `visible_function_table` and
its name.

## Native design (compute)

* **Worker**: put the request's linked functions in the script; find the
  callees by symbol; lay out main first, then every other block 64-byte
  aligned (`relocate.move`, now with `cndcall` admitted), retargeting `bl`
  across blocks; list callee offsets in the new body; turn type 3/4
  relocations into bit-exact patches of the moved `ldimm`s (checked against
  the addend). Read the table arguments from `__reflection`; prove that the
  constant program reads the directory word and, per table, only the
  table's buffer word as a shifted index (`ftab.indexed_words`), that main
  reads neither, and that no instruction reads any other context slot:
  every operand whose kind field selects a uniform (kind 3, `rld` f23=4
  through the TPS inputs) is checked; an instruction outside the audited
  list refuses the pipeline ("Audited instructions"). The ISC1 pointers keep source 51 at
  byte 56 and give table k's buffer word source 46, 47 or 49 (`ftab.context`);
  the header sets flag 64 (linked) and an ISF1 trailer follows.
* **Driver** (`hk_isim_compute.h`): upload the body as usual; callee address
  = main's linked address + offset; apply the patches before first use; fill
  source 51 with a per-dispatch directory {table_k - 256} and source 46/47/49
  with k; refuse anything else.
* **Runtime/wire**: a table is a buffer of 64-bit entries, entry = callee
  address from the pipeline (`functionHandleWithFunction:`); null entries
  are 0. Bound with `setVisibleFunctionTable:atBufferIndex:` like a buffer.

## Native design (fragment)

* **Worker**: the fragment and its linked functions are compiled together;
  callees that follow main stay where they are, and those before it (five
  functions and more) move behind it, since a function offset is one from main
  (`ftab.render_layout`). Record FUNCTIONS (ISR2.md) carries the whole
  pointer table: the directory word takes the table's buffer, the table's
  own word reads zero (index 0), the viewport depth ranges (source 35) take
  code 244 where the fragment reads them (one that stores to a buffer tests
  its depth itself, with `depthf` and `movmsk`), every other context word that nothing reads
  is zero; the constant program inputs from half 64 on (`live_high`); the
  callee offsets and the type 3/4 patches with Apple's addends.
* **Several tables**: the record has no word that holds an index, and one
  directory word cannot point into two buffers. So the directory word reads zero,
  each table's word takes its own buffer, and the constant program's shift by 3
  of that word becomes one by 0 (`ftab.own_directories`): 0 + the table's
  address is where its word 0 lies. Only the `sll` changes, and only if the word
  goes nowhere but through that shift and the sum into the load. **Unrun**:
  `ftab_fragment_tables`.
* **Folded tables**: with one function nothing reads the directory or a table's
  word, and Apple's constant program can be a bare `end`, which the import still
  needs. The buffers stay bound. The driver wants a patch in a record with
  functions, for which the worker appends an `ldimm` that nothing runs
  (`ftab.address_carrier`). **Unrun**: `ftab_fragment_folded`,
  `ftab_fragment_tables_folded`.
* **Table layout**: word 0 = table address + 8 - 256, entry i at byte 8 + 8 i,
  so directory[0] + 256 + 8 i is entry i.
* **Driver** (`hk_isim_render.h`): after upload, patch the constant program
  and main with the image address + offset (checked against the addends),
  publish each callee's address (`isim_shader_functions`), and build the
  pointer range from the record.

## Audited instructions

`ftab.uniform_reads` must see every uniform a kernel reads, so an instruction is
admitted only if its operands are known. The proof is in the encoding tables: a
form's alternative that lets a field hold a uniform half's number (0..511)
requires a kind value beside it. Field f is a uniform if f+6 is 3 (f+7 is the
width in halves: 1 is 16, 2 is 32, 3 is 64 bits), a register if f+7 is 2, an
immediate if f+8 is 1, and a destination by the kind in its own group.
`ftab.unconventional` lists the wide fields for which no kind says what they are.
For the arithmetic, selects, compares, conversions and packing of `REGISTER_OPS`
it finds none in agx3b or agx3c; for the others only known immediates: branch
distances, masks, memory and stack offsets, `ldimm`'s value, tile slots
(test_ftab.py pins the list). `fseli16`, for example, has its two compared and two
selected operands at kinds 23, 40, 57 and 71, each a register, an immediate or a
uniform. Texture, image, threadgroup memory and `stscs`/`ldscs` instructions name
state the kinds do not explain: they refuse the pipeline.

## Not established yet

* What the other context slots (42, 43, 46, 47, 49, 50, 56, 59, 63..67, the
  four driver entries) hold; a program that reads one is refused.
* Tables 4 and up (slot after 49), tables in argument buffers
  (`gpuResourceID`), vertex and tile stages, `binary_functions`, dynamic libraries
  (`MTLDynamicLibrary`, `-dynamiclib`), private functions, intersection
  tables.
* Whether `cndcall` reaches any 64-bit address (`ftab_constant_six`,
  `ftab_stack` and `ftab_fragment_six` will tell; a
  wrong target faults, it does not compute a wrong value).
* Binary archives: Apple-compiled pipelines are what the worker produces
  anyway, so an archive is at most a cache keyed by the same request; never
  a fallback.

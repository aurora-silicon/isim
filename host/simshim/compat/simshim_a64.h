// x86Sim: the few arm64 instructions the client patches look for or write, by name and field, so that a patch says what it
// expects instead of listing words (Arm Architecture Reference Manual for A-profile, DDI 0487, C6.2). Offsets in bytes.
#ifndef SIMSHIM_A64_H
#define SIMSHIM_A64_H
enum { A64_HI = 8, A64_LO = 3, A64_LS = 9 };                                                                        // conditions
#define A64_IMM19(off) (((uint32_t)((off) / 4) & 0x7ffffu) << 5)                                                     // a branch's offset field
#define A64_IMM12 (0xfffu << 10)                                                                                     // an immediate's field
#define A64_LOAD_W_SP(rt, off) (0xb9400000u | (uint32_t)((off) / 4) << 10 | 31u << 5 | (rt))                         // 32 bits from the stack
#define A64_LOAD_X_SP(rt, off) (0xf9400000u | (uint32_t)((off) / 8) << 10 | 31u << 5 | (rt))                         // 64 bits
#define A64_STORE_PAIR_SP(rt, rt2, off) (0xa9000000u | ((uint32_t)((off) / 8) & 0x7fu) << 15 | (uint32_t)(rt2) << 10 | 31u << 5 | (rt))
#define A64_SUB_W(rd, rn, imm) (0x51000000u | (uint32_t)(imm) << 10 | (uint32_t)(rn) << 5 | (rd))
#define A64_COMPARE_W(rn, imm) (0x7100001fu | (uint32_t)(imm) << 10 | (uint32_t)(rn) << 5)
#define A64_COMPARE_W_4K(rn, imm) (A64_COMPARE_W(rn, imm) | 1u << 22)                                                // imm times 4096
#define A64_BRANCH_IF(cond, off) (0x54000000u | A64_IMM19(off) | (uint32_t)(cond))
#define A64_SET_W(rd, imm) (0x52800000u | (uint32_t)(imm) << 5 | (rd))
#define A64_SET_W_HIGH(rd, imm) (0x52a00000u | (uint32_t)(imm) << 5 | (rd))                                          // imm times 65536
#define A64_SHIFT_RIGHT_W(rd, rn, rm) (0x1ac02400u | (uint32_t)(rm) << 16 | (uint32_t)(rn) << 5 | (rd))
#define A64_BRANCH_IF_BIT0_CLEAR(rt, words) (0x36000000u | ((uint32_t)(words) & 0x3fffu) << 5 | (rt))
#define A64_IS_CALL(w) (((w) & 0xfc000000u) == 0x94000000u)
#endif

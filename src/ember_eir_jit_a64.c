// AArch64 (NEON) JIT backend for the Ember register IR — the a64 half of ADR 0005 §3, mirroring
// tools/ember_eir_jit.c op for op: each IR op lowers to one short fixed sequence in a single linear pass,
// with EIR registers pinned onto a static physical role table (the serializer already colored the module to
// the fixed budget, so there is no register allocation here). The reference interpreter
// (ember_eir_interp.c) is the correctness anchor, and where the x64 backend deliberately reproduces an x86
// quirk (fptosi's integer indefinite, MINSD/MAXSD operand order) this file reproduces the same quirk — the
// two backends must agree with each other, not merely each with hardware.
//
// Register roles (AAPCS64):
//   x28         : pinned flat-memory base (host pointer to virtual address 0)
//   x0..x13     : EIR INT registers 0..13 — the whole budget is physical, so unlike x64 none are frame-homed
//   x14, x15    : address scratch          x16, x17 : general scratch
//   x18         : platform register — never touched
//   x29,x30,sp  : frame pointer / link register / machine stack
//   v0..v11     : EIR VEC registers 0..11
//   v16, v17    : general FP scratch       v18, v19 : fcmp-combine scratch
//   v20..v31    : per-function constant cache (see "Prologue constant cache")
// The EIR mem-base register (index == int_budget) always reads 0; folded memory accesses add x28 at the
// machine level so a computed pointer is a plain VA.
//
// Whole modules compile into ONE code buffer: internal calls are direct `bl` branches with the same
// caller-saves convention as x64. Any op the backend cannot lower is a hard error, never a silent skip.
//
// W^X: code is written to a private RW mapping and flipped to RX (Linux), or written through a MAP_JIT
// mapping with the per-thread write-protect toggle (Apple), then the instruction cache is invalidated — an
// a64 core will happily execute stale i-cache lines otherwise.

#include "ember_eir_jit.h"

#include "ember_eir.h"
#include "ember_eir_jit_rt.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sys/mman.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif

// Short local names for the shared runtime/decoder (ember_eir_jit_rt.h), which both backends walk with
// identical code.
typedef EirJitCur Cur;
typedef EirJitV128 JV128;
#define cur_init eir_jit_cur_init
#define cur_u8 eir_jit_cur_u8
#define cur_uleb eir_jit_cur_uleb
#define cur_sleb eir_jit_cur_sleb
#define read_regs eir_jit_read_regs
#define popcount8 eir_jit_popcount8
#define type_bits eir_jit_type_bits
#define width_mask eir_jit_width_mask
#define now_ms eir_jit_now_ms
#define g_alloca_sp eir_jit_alloca_sp
#define g_alloca_limit eir_jit_alloca_limit

// ===================================== AArch64 assembler =====================================

typedef struct {
    uint8_t* buf;
    size_t len;
    size_t cap;
    int oom;
    // Latches when a locally-patched branch displacement did not fit its field. Every such site jumps only
    // a few instructions, but masking an overflowed offset would silently branch somewhere else, so the
    // compile fails instead (checked alongside `oom` at the end of each function).
    int range_err;
} Asm;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void a_reserve(Asm* a, size_t n) {
    if (a->len + n <= a->cap)
        return;
    size_t nc = a->cap ? a->cap * 2 : 4096;
    while (nc < a->len + n)
        nc *= 2;
    uint8_t* nb = (uint8_t*)realloc(a->buf, nc);
    if (!nb) {
        a->oom = 1;
        return;
    }
    a->buf = nb;
    a->cap = nc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Every AArch64 instruction is one little-endian 32-bit word.

static void e32(Asm* a, uint32_t w) {
    a_reserve(a, 4);
    if (a->oom)
        return;
    a->buf[a->len++] = (uint8_t)(w & 0xff);
    a->buf[a->len++] = (uint8_t)((w >> 8) & 0xff);
    a->buf[a->len++] = (uint8_t)((w >> 16) & 0xff);
    a->buf[a->len++] = (uint8_t)((w >> 24) & 0xff);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void e64(Asm* a, uint64_t v) {
    e32(a, (uint32_t)v);
    e32(a, (uint32_t)(v >> 32));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Overwrite an already-emitted word (branch/pool fixups).

static void patch32(Asm* a, size_t at, uint32_t w) {
    if (a->oom || at + 4 > a->len)
        return;
    a->buf[at] = (uint8_t)(w & 0xff);
    a->buf[at + 1] = (uint8_t)((w >> 8) & 0xff);
    a->buf[at + 2] = (uint8_t)((w >> 16) & 0xff);
    a->buf[at + 3] = (uint8_t)((w >> 24) & 0xff);
}

// Condition codes (invert == cc ^ 1, as on x86).
#define CC_EQ 0
#define CC_NE 1
#define CC_HS 2
#define CC_LO 3
#define CC_MI 4
#define CC_PL 5
#define CC_VS 6
#define CC_VC 7
#define CC_HI 8
#define CC_LS 9
#define CC_GE 10
#define CC_LT 11
#define CC_GT 12
#define CC_LE 13

#define ZR 31 // XZR in the shifted-register / logical forms

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ---- Data processing ----
// MOVZ/MOVN/MOVK: opc 0=MOVN, 2=MOVZ, 3=MOVK.

static void mov_wide(Asm* a, int sf, int opc, int Rd, uint16_t imm, int shift) {
    e32(a, ((uint32_t)sf << 31) | ((uint32_t)opc << 29) | (0x25u << 23) | ((uint32_t)shift << 21) | ((uint32_t)imm << 5)
               | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Materialize a 64-bit constant, MOVZ- or MOVN-seeded by whichever needs fewer MOVKs (a value like -1 or a
// sign-extended sleb then costs one instruction instead of four).

static void mov_ri(Asm* a, int Rd, uint64_t imm) {
    if (imm == 0) {
        mov_wide(a, 1, 2, Rd, 0, 0);
        return;
    }
    unsigned nz = 0, no = 0;
    for (int i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(imm >> (16 * i));
        if (h != 0)
            nz++;
        if (h != 0xffff)
            no++;
    }
    if (no < nz) {
        uint64_t inv = ~imm;
        int first = -1;
        for (int i = 0; i < 4 && first < 0; i++)
            if ((uint16_t)(inv >> (16 * i)))
                first = i;
        if (first < 0) { // imm == ~0
            mov_wide(a, 1, 0, Rd, 0, 0);
            return;
        }
        mov_wide(a, 1, 0, Rd, (uint16_t)(inv >> (16 * first)), first);
        for (int i = 0; i < 4; i++) {
            if (i == first)
                continue;
            uint16_t h = (uint16_t)(imm >> (16 * i));
            if (h != 0xffff)
                mov_wide(a, 1, 3, Rd, h, i);
        }
        return;
    }
    int first = -1;
    for (int i = 0; i < 4 && first < 0; i++)
        if ((uint16_t)(imm >> (16 * i)))
            first = i;
    mov_wide(a, 1, 2, Rd, (uint16_t)(imm >> (16 * first)), first);
    for (int i = first + 1; i < 4; i++) {
        uint16_t h = (uint16_t)(imm >> (16 * i));
        if (h)
            mov_wide(a, 1, 3, Rd, h, i);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ADD/SUB (immediate). Rd/Rn == 31 means SP in this form, so callers must never pass the mem-base's
// "reads as zero" register here (int_operand materializes a real zero instead).

static void addsub_imm(Asm* a, int sf, int op, int S, int Rd, int Rn, uint32_t imm12, int sh) {
    e32(a, ((uint32_t)sf << 31) | ((uint32_t)op << 30) | ((uint32_t)S << 29) | (0x22u << 23) | ((uint32_t)sh << 22)
               | ((imm12 & 0xfffu) << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ADD/SUB (shifted register); Rd/Rn == 31 means XZR here.

static void addsub_reg(Asm* a, int sf, int op, int S, int Rd, int Rn, int Rm, int shift, int imm6) {
    e32(a, ((uint32_t)sf << 31) | ((uint32_t)op << 30) | ((uint32_t)S << 29) | (0x0Bu << 24) | ((uint32_t)shift << 22)
               | ((uint32_t)Rm << 16) | ((uint32_t)imm6 << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ADD (extended register), 64-bit: `add Rd, Rn, Wm, uxtw #0`. The only extended form emitted and the only
// one needed: every host pointer built here is the flat base plus a guest VA, and UXTW is what bounds that
// VA to the 4 GiB window (issue #119). Rn == 31 means SP, so never call this with Rn == ZR.
//
// Unlike the UXTW in `ldst_reg` this one is NOT free: an A76 ALU op carrying an extend is 2 cycles where
// the shifted form with shift 0 is 1, and the two call sites are the whole of a64's measured 0.8-1.8%
// regression (the addressing mode alone measures -0.03%; see
// docs/history/2026-08-02-base-narrowing-as-landed.md). The recovery is to narrow inside `mem_addr`
// (`sf = 0`) so both callers can go back to the plain shifted add; not attempted with #119.

static void add_uxtw(Asm* a, int Rd, int Rn, int Rm) {
    e32(a, (1u << 31) | (0x0Bu << 24) | (1u << 21) | ((uint32_t)Rm << 16) | (0x2u << 13) // option = UXTW
               | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// AND/ORR/EOR/ANDS (shifted register): opc 0=AND 1=ORR 2=EOR 3=ANDS.

static void logic_reg(Asm* a, int sf, int opc, int Rd, int Rn, int Rm) {
    e32(a, ((uint32_t)sf << 31) | ((uint32_t)opc << 29) | (0x0Au << 24) | ((uint32_t)Rm << 16) | ((uint32_t)Rn << 5)
               | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void mov_rr(Asm* a, int sf, int Rd, int Rm) {
    if (Rd != Rm)
        logic_reg(a, sf, 1, Rd, ZR, Rm); // orr Rd, xzr, Rm
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// SBFM/BFM/UBFM: opc 0=SBFM 1=BFM 2=UBFM.

static void bfm(Asm* a, int opc, int Rd, int Rn, int immr, int imms) {
    e32(a, (1u << 31) | ((uint32_t)opc << 29) | (0x26u << 23) | (1u << 22) | ((uint32_t)immr << 16)
               | ((uint32_t)imms << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// MADD/MSUB: Rd = Ra ± Rn*Rm (sub=1 selects MSUB).

static void madd(Asm* a, int sf, int Rd, int Rn, int Rm, int Ra, int sub) {
    e32(a, ((uint32_t)sf << 31) | (0x1Bu << 24) | ((uint32_t)Rm << 16) | ((uint32_t)sub << 15) | ((uint32_t)Ra << 10)
               | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// UDIV/SDIV. Both return 0 for a zero divisor — the interpreter's guard, free.

static void divr(Asm* a, int sf, int Rd, int Rn, int Rm, int sgn) {
    e32(a, ((uint32_t)sf << 31) | (0xD6u << 21) | ((uint32_t)Rm << 16) | (1u << 11) | ((uint32_t)sgn << 10)
               | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// LSLV/LSRV/ASRV: op2 0=LSL 1=LSR 2=ASR. Counts mask to 63 (X form), matching the interpreter's
// `count & 63`.

static void shiftv(Asm* a, int sf, int Rd, int Rn, int Rm, int op2) {
    e32(a, ((uint32_t)sf << 31) | (0xD6u << 21) | ((uint32_t)Rm << 16) | (0x2u << 12) | ((uint32_t)op2 << 10)
               | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// CSEL (op2 0) / CSINC (op2 1).

static void csel(Asm* a, int sf, int Rd, int Rn, int Rm, int cond, int op2) {
    e32(a, ((uint32_t)sf << 31) | (0xD4u << 21) | ((uint32_t)Rm << 16) | ((uint32_t)cond << 12) | ((uint32_t)op2 << 10)
               | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void cset(Asm* a, int Rd, int cond) {
    csel(a, 1, Rd, ZR, ZR, cond ^ 1, 1); // csinc Rd, xzr, xzr, !cond
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Shifts / extends by constant, all through the bitfield forms.

static void lsl_imm(Asm* a, int Rd, int Rn, unsigned s) {
    bfm(a, 2, Rd, Rn, (int)((64 - s) & 63), (int)(63 - s));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void lsr_imm(Asm* a, int Rd, int Rn, unsigned s) {
    bfm(a, 2, Rd, Rn, (int)s, 63);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void asr_imm(Asm* a, int Rd, int Rn, unsigned s) {
    bfm(a, 0, Rd, Rn, (int)s, 63);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Zero-extend from `bits`.

static void ubfx_w(Asm* a, int Rd, int Rn, unsigned bits) {
    bfm(a, 2, Rd, Rn, 0, (int)bits - 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Sign-extend from `bits`.

static void sbfx_w(Asm* a, int Rd, int Rn, unsigned bits) {
    bfm(a, 0, Rd, Rn, 0, (int)bits - 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ---- Branches ----

static uint32_t enc_b(int32_t words) {
    return 0x14000000u | ((uint32_t)words & 0x03ffffffu);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t enc_bl(int32_t words) {
    return 0x94000000u | ((uint32_t)words & 0x03ffffffu);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t enc_bcond(int32_t words, int cond) {
    return 0x54000000u | (((uint32_t)words & 0x7ffffu) << 5) | (uint32_t)cond;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t enc_cbz(int sf, int nz, int Rt, int32_t words) {
    return ((uint32_t)sf << 31) | (nz ? 0x35000000u : 0x34000000u) | (((uint32_t)words & 0x7ffffu) << 5) | (uint32_t)Rt;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void blr(Asm* a, int Rn) {
    e32(a, 0xD63F0000u | ((uint32_t)Rn << 5));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Placeholder word for a short forward branch; patch_* fills it in once the target offset is known.

static size_t hole(Asm* a) {
    size_t at = a->len;
    e32(a, 0);
    return at;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Displacement back to a `hole()`. Range-checked even though every current site jumps a handful of
// instructions: a masked overflow would branch to the wrong place silently.

static int64_t hole_words(Asm* a, size_t at) {
    int64_t words = ((int64_t)a->len - (int64_t)at) / 4;
    if (words < -(int64_t)(1 << 18) || words >= (int64_t)(1 << 18))
        a->range_err = 1;
    return words;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void patch_bcond(Asm* a, size_t at, int cond) {
    patch32(a, at, enc_bcond((int32_t)hole_words(a, at), cond));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void patch_cbz(Asm* a, size_t at, int sf, int nz, int Rt) {
    patch32(a, at, enc_cbz(sf, nz, Rt, (int32_t)hole_words(a, at)));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ---- Load / store ----
// Scaled unsigned-offset form [Rn, #imm12*size]; Rn == 31 means SP.

static void ldst_uimm(Asm* a, int size, int V, int opc, int Rt, int Rn, uint32_t scaled) {
    e32(a, ((uint32_t)size << 30) | (0x7u << 27) | ((uint32_t)V << 26) | (1u << 24) | ((uint32_t)opc << 22)
               | ((scaled & 0xfffu) << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rt);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Register-offset form [Rn, Wm, UXTW #0] (option = 0x2). UXTW rather than LSL costs nothing — same
// instruction, same latency — and zero-extends the 32-bit Wm, which keeps a guest-chosen offset inside the
// 4 GiB window (issue #119).

static void ldst_reg(Asm* a, int size, int V, int opc, int Rt, int Rn, int Rm) {
    e32(a, ((uint32_t)size << 30) | (0x7u << 27) | ((uint32_t)V << 26) | ((uint32_t)opc << 22) | (1u << 21)
               | ((uint32_t)Rm << 16) | (0x2u << 13) | (0x2u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rt);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Post-index form [Rn], #imm9 (memset's store loop).

static void ldst_post(Asm* a, int size, int V, int opc, int Rt, int Rn, int imm9) {
    e32(a, ((uint32_t)size << 30) | (0x7u << 27) | ((uint32_t)V << 26) | ((uint32_t)opc << 22)
               | (((uint32_t)imm9 & 0x1ffu) << 12) | (1u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rt);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// LDP/STP (SIMD&FP), signed-offset form, 128-bit (opc=10, offset scaled by 16). The only paired form
// emitted: the flat-memory traffic it fuses is all `ldr q` / `str q`.

static void ldstp_q(Asm* a, int L, int Rt, int Rt2, int Rn, int imm7) {
    e32(a, (2u << 30) | (0x5u << 27) | (1u << 26) | (2u << 23) | ((uint32_t)L << 22) | (((uint32_t)imm7 & 0x7fu) << 15)
               | ((uint32_t)Rt2 << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rt);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// PC-relative literal load: opc 0=32-bit 1=64-bit 2=128-bit(V=1).

static uint32_t enc_ldr_lit(int opc, int V, int Rt, int32_t words) {
    return ((uint32_t)opc << 30) | (0x3u << 27) | ((uint32_t)V << 26) | (((uint32_t)words & 0x7ffffu) << 5)
           | (uint32_t)Rt;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Frame accesses are always [sp, #off] with off a multiple of the access size and well inside the scaled
// imm12 range (the frame is under 3 KiB).

static void ldr_x_sp(Asm* a, int Rt, int32_t off) {
    ldst_uimm(a, 3, 0, 1, Rt, 31, (uint32_t)off / 8);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void str_x_sp(Asm* a, int Rt, int32_t off) {
    ldst_uimm(a, 3, 0, 0, Rt, 31, (uint32_t)off / 8);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ldr_q_sp(Asm* a, int Rt, int32_t off) {
    ldst_uimm(a, 0, 1, 3, Rt, 31, (uint32_t)off / 16);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void str_q_sp(Asm* a, int Rt, int32_t off) {
    ldst_uimm(a, 0, 1, 2, Rt, 31, (uint32_t)off / 16);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ldr_d_sp(Asm* a, int Rt, int32_t off) {
    ldst_uimm(a, 3, 1, 1, Rt, 31, (uint32_t)off / 8);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void str_d_sp(Asm* a, int Rt, int32_t off) {
    ldst_uimm(a, 3, 1, 0, Rt, 31, (uint32_t)off / 8);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ldr_s_sp(Asm* a, int Rt, int32_t off) {
    ldst_uimm(a, 2, 1, 1, Rt, 31, (uint32_t)off / 4);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void str_s_sp(Asm* a, int Rt, int32_t off) {
    ldst_uimm(a, 2, 1, 0, Rt, 31, (uint32_t)off / 4);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ldr_w_sp(Asm* a, int Rt, int32_t off) {
    ldst_uimm(a, 2, 0, 1, Rt, 31, (uint32_t)off / 4);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void str_w_sp(Asm* a, int Rt, int32_t off) {
    ldst_uimm(a, 2, 0, 0, Rt, 31, (uint32_t)off / 4);
}

// ---- Scalar FP ----
// type: 0 = single, 1 = double.
#define FP_S 0
#define FP_D 1

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void fp2(Asm* a, int type, int opcode, int Rd, int Rn, int Rm) {
    e32(a, (0x1Eu << 24) | ((uint32_t)type << 22) | (1u << 21) | ((uint32_t)Rm << 16) | ((uint32_t)opcode << 12)
               | (0x2u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void fp1(Asm* a, int type, int opcode, int Rd, int Rn) {
    e32(a, (0x1Eu << 24) | ((uint32_t)type << 22) | (1u << 21) | ((uint32_t)opcode << 15) | (0x10u << 10)
               | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void fcmp_rr(Asm* a, int type, int Rn, int Rm) {
    e32(a, (0x1Eu << 24) | ((uint32_t)type << 22) | (1u << 21) | ((uint32_t)Rm << 16) | (0x8u << 10)
               | ((uint32_t)Rn << 5));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void fcsel(Asm* a, int type, int Rd, int Rn, int Rm, int cond) {
    e32(a, (0x1Eu << 24) | ((uint32_t)type << 22) | (1u << 21) | ((uint32_t)Rm << 16) | ((uint32_t)cond << 12)
               | (0x3u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void fpint(Asm* a, int sf, int type, int rmode, int opcode, int Rd, int Rn) {
    e32(a, ((uint32_t)sf << 31) | (0x1Eu << 24) | ((uint32_t)type << 22) | (1u << 21) | ((uint32_t)rmode << 19)
               | ((uint32_t)opcode << 16) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}
#define FP1_FMOV 0x00
#define FP1_FABS 0x01
#define FP1_FNEG 0x02
#define FP1_FSQRT 0x03
#define FP1_FCVT_S 0x04 // narrow to single (source type selects the width)
#define FP1_FCVT_D 0x05 // widen to double
#define FP1_FRINTN 0x08
#define FP1_FRINTP 0x09
#define FP1_FRINTM 0x0A
#define FP1_FRINTZ 0x0B
#define FP1_FRINTI 0x0F
#define FP2_FMUL 0x0
#define FP2_FDIV 0x1
#define FP2_FADD 0x2
#define FP2_FSUB 0x3

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// fmov Dd, Xn / fmov Xd, Dn and the single-precision pair: raw bit moves between the two register files.

static void fmov_x_to_d(Asm* a, int Rd, int Rn) {
    fpint(a, 1, FP_D, 0, 7, Rd, Rn);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void fmov_d_to_x(Asm* a, int Rd, int Rn) {
    fpint(a, 1, FP_D, 0, 6, Rd, Rn);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void fmov_w_to_s(Asm* a, int Rd, int Rn) {
    fpint(a, 0, FP_S, 0, 7, Rd, Rn);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void fmov_s_to_w(Asm* a, int Rd, int Rn) {
    fpint(a, 0, FP_S, 0, 6, Rd, Rn);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ---- NEON ----

static void simd3(Asm* a, int Q, int U, int size, int opcode, int Rd, int Rn, int Rm) {
    e32(a, ((uint32_t)Q << 30) | ((uint32_t)U << 29) | (0x0Eu << 24) | ((uint32_t)size << 22) | (1u << 21)
               | ((uint32_t)Rm << 16) | ((uint32_t)opcode << 11) | (1u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void simd2(Asm* a, int Q, int U, int size, int opcode, int Rd, int Rn) {
    e32(a, ((uint32_t)Q << 30) | ((uint32_t)U << 29) | (0x0Eu << 24) | ((uint32_t)size << 22) | (0x10u << 17)
               | ((uint32_t)opcode << 12) | (0x2u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// INS Vd.D[dl], Vn.D[sl] — 64-bit lane copy.

static void ins_d(Asm* a, int Rd, unsigned dlane, int Rn, unsigned slane) {
    uint32_t imm5 = (dlane << 4) | 8u, imm4 = slane << 3;
    e32(a, (1u << 30) | (1u << 29) | (0x0Eu << 24) | (imm5 << 16) | (imm4 << 11) | (1u << 10) | ((uint32_t)Rn << 5)
               | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// UMOV Xd, Vn.D[lane] / UMOV Wd, Vn.S[lane].

static void umov(Asm* a, int Q, uint32_t imm5, int Rd, int Rn) {
    e32(a, ((uint32_t)Q << 30) | (0x0Eu << 24) | (imm5 << 16) | (0x7u << 11) | (1u << 10) | ((uint32_t)Rn << 5)
               | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Vector register move / zero, both via the logical group.

static void vmov(Asm* a, int Q, int Rd, int Rn) {
    if (Rd != Rn || !Q)
        simd3(a, Q, 0, 2, 0x03, Rd, Rn, Rn); // orr Vd.16b, Vn.16b, Vn.16b
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// TBL Vd.16b, {Vn.16b (, Vn+1.16b if len)}, Vm.16b — arbitrary byte permute. An index byte >= 16*(len+1)
// yields 0, which is exactly the "undef lane reads as zero" rule the shuffle lowering owes the interpreter.

static void vtbl(Asm* a, int len, int Rd, int Rn, int Rm) {
    e32(a, 0x4E000000u | ((uint32_t)Rm << 16) | ((uint32_t)len << 13) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

// AdvSIMD permute — TRN1/TRN2/ZIP1/ZIP2/UZP1/UZP2 are one encoding picked by `opcode`. Unlike TBL these need
// no index vector, so a shuffle they cover costs one instruction and no constant.
#define PERM_UZP1 1
#define PERM_TRN1 2
#define PERM_ZIP1 3
#define PERM_UZP2 5
#define PERM_TRN2 6
#define PERM_ZIP2 7

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vperm(Asm* a, int Q, int size, int opcode, int Rd, int Rn, int Rm) {
    e32(a, ((uint32_t)Q << 30) | (0x0Eu << 24) | ((uint32_t)size << 22) | ((uint32_t)Rm << 16)
               | ((uint32_t)opcode << 12) | (2u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// REV64/REV32/REV16: reverse the lanes inside each 8/4/2-byte group.

static void vrev(Asm* a, int Q, int size, int U, int opc, int Rd, int Rn) {
    e32(a, ((uint32_t)Q << 30) | ((uint32_t)U << 29) | (0x0Eu << 24) | ((uint32_t)size << 22) | (0x10u << 17)
               | ((uint32_t)opc << 12) | (2u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// DUP Vd.<T>, Vn.<T>[lane] — a broadcast shuffle.

static void vdupe(Asm* a, int Q, int imm5, int Rd, int Rn) {
    e32(a,
        ((uint32_t)Q << 30) | (0x0Eu << 24) | ((uint32_t)imm5 << 16) | (1u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vzero(Asm* a, int Rd) {
    simd3(a, 1, 1, 0, 0x03, Rd, Rd, Rd); // eor Vd.16b, Vd.16b, Vd.16b
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vnot(Asm* a, int Q, int Rd, int Rn) {
    simd2(a, Q, 1, 0, 0x05, Rd, Rn); // not Vd.16b, Vn.16b
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Packed float arithmetic. `dbl` selects 2D/2S-vs-4S lane width, `Q` the width.

static void vfadd(Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    simd3(a, Q, 0, dbl, 0x1A, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vfsub(Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    simd3(a, Q, 0, 2 | dbl, 0x1A, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vfmul(Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    simd3(a, Q, 1, dbl, 0x1B, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vfdiv(Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    simd3(a, Q, 1, dbl, 0x1F, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vfcmeq(Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    simd3(a, Q, 0, dbl, 0x1C, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vfcmge(Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    simd3(a, Q, 1, dbl, 0x1C, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vfcmgt(Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    simd3(a, Q, 1, 2 | dbl, 0x1C, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// BSL Vd, Vn, Vm : Vd = (Vd & Vn) | (~Vd & Vm) — Vd carries the mask in.

static void vbsl(Asm* a, int Q, int Rd, int Rn, int Rm) {
    simd3(a, Q, 1, 1, 0x03, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// BIT Vd, Vn, Vm : Vd = Vm ? Vn : Vd — the blend whose *destination* is the false operand, so a select into
// one of its own operands needs no copy.

static void vbit(Asm* a, int Q, int Rd, int Rn, int Rm) {
    simd3(a, Q, 1, 2, 0x03, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// BIF Vd, Vn, Vm : Vd = Vm ? Vd : Vn — the same, for the true operand.

static void vbif(Asm* a, int Q, int Rd, int Rn, int Rm) {
    simd3(a, Q, 1, 3, 0x03, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vand(Asm* a, int Q, int Rd, int Rn, int Rm) {
    simd3(a, Q, 0, 0, 0x03, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vorr(Asm* a, int Q, int Rd, int Rn, int Rm) {
    simd3(a, Q, 0, 2, 0x03, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void veor(Asm* a, int Q, int Rd, int Rn, int Rm) {
    simd3(a, Q, 1, 0, 0x03, Rd, Rn, Rm);
}

// ============================ Register role tables + frame layout ============================

#define HB 28  // x28 flat-memory base
#define S0G 16 // x16 scratch (values)
#define S1G 17 // x17 scratch (values)
#define S2G 14 // x14 scratch (addresses)
#define S3G 15 // x15 scratch (addresses / counts)
#define S0X 16 // v16 scratch
#define S1X 17 // v17 scratch
#define VC0 18 // v18 compare-combine scratch
_Static_assert(S1X == S0X + 1, "a two-register TBL table must name consecutive registers");
#define VC1 19        // v19 compare-combine scratch
#define KREG_BASE 20  // v20.. hold the prologue constant cache
#define KREG_MAX 12   // v20..v31 — everything above VC1 is free here
#define IKREG_BASE 19 // x19.. hold the integer half of that cache
#define IKREG_MAX 8   // x19..x26 — x27 is the flat pointer, x28 the base
// x27 holds HB + a flat index, so runs of accesses off one address fold into [x27, #imm] (see Ctx::fptr).
// Callee-saved, so a call needs no extra spill of it.
#define FPTR 27
#define NINT EIR_INT_BUDGET
#define NVEC EIR_VEC_BUDGET

// Frame layout (offsets from sp after the prologue sub). sp stays 16-aligned for the whole function, so
// every 16-byte area is naturally aligned.
#define PHI_OFF 0
#define PHI_BYTES (32 * 16)
#define CSAVE_INT_OFF (PHI_OFF + PHI_BYTES)            // 14 * 8: INT save by EIR index
#define CSAVE_VEC_OFF (CSAVE_INT_OFF + NINT * 8)       // 12 * 16: full 128-bit save
#define ALLOCA_SAVE_OFF (CSAVE_VEC_OFF + NVEC * 16)    // one qword: saved g_alloca_sp
#define IKSAVE_OFF (ALLOCA_SAVE_OFF + 8)               // x19..x27 are callee-saved
#define FPTR_SAVE_OFF (IKSAVE_OFF + IKREG_MAX * 8)     // x27, saved unconditionally
#define LR_SAVE_OFF (IKSAVE_OFF + (IKREG_MAX + 2) * 8) // one qword: saved x30 (+2 pads to 16)
#define VTMP0_OFF (LR_SAVE_OFF + 8)                    // 16 bytes vector scratch A
#define VTMP1_OFF (VTMP0_OFF + 16)                     // 16 bytes vector scratch B
#define VTMP2_OFF (VTMP1_OFF + 16)                     // 16 bytes vector result scratch
#define SPILL_OFF (VTMP2_OFF + 16)                     // 128 slots * 16 bytes
#define FRAME_BYTES (SPILL_OFF + EIR_SPILL_SLOTS_MAX * 16)

// The prologue/epilogue adjust sp with the unshifted imm12 form and sp must stay 16-aligned throughout.
// Both are properties of the constants above, so pin them here rather than discovering a silently wrong
// frame if a slot count grows later.
_Static_assert(FRAME_BYTES <= 4095, "EIR a64 frame no longer fits the imm12 sp adjustment");
_Static_assert(FRAME_BYTES % 16 == 0, "EIR a64 frame must keep sp 16-byte aligned");

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int32_t int_save_off(unsigned idx) {
    return (int32_t)(CSAVE_INT_OFF + idx * 8);
}

// ======================================= Compiler state =======================================

#define BR_UNCOND 16 // Fixup.kind for an unconditional branch

typedef struct {
    int kind;     // BR_UNCOND, or a CC_* condition code
    size_t at;    // offset of the branch instruction to patch
    uint32_t blk; // target block index (or RET_TARGET)
} Fixup;
#define RET_TARGET 0xffffffffu

typedef struct {
    size_t at;     // offset of the bl instruction
    uint32_t func; // target function index
} CallFixup;

// One caller -> callee edge of the module's call graph, collected by the graph pre-pass and consumed by
// compute_clobbers.
typedef struct {
    uint32_t from, to;
} CallEdge;

typedef struct {
    size_t at;    // offset of the ldr-literal instruction
    int opc;      // literal width selector
    int rt;       // destination register
    uint32_t idx; // constant-pool entry index
} PoolFixup;

// One (constant, block) tally from the scan pass — see "Prologue constant cache".
typedef struct {
    JV128 v;
    uint32_t blk;
    uint32_t uses;
    int kind; // 0 = pooled FP/vector constant, 1 = integer constant in a GPR
} KUse;

typedef struct {
    const EirModule* m;
    Asm a;
    unsigned base_idx; // EIR INT register index of the pinned mem base

    // Per-function state (reset for each function being compiled).
    uint32_t nblk;
    uint32_t (*bstart)[3]; // per-block stream offsets
    size_t* blk_code;      // per-block code offset (filled during emit)
    Fixup* fx;
    size_t nfx, capfx;
    size_t epilogue_at;
    int has_alloca;
    unsigned nreload; // highest RELOADed spill slot + 1 (0 = never reloads)
    unsigned cur_int_regs, cur_vec_regs;

    // Prologue constant cache, rebuilt per function. `scanning` marks the tally pass, whose code is
    // discarded.
    int scanning;
    uint32_t cur_blk; // block currently being emitted

    // Compare-into-consumer fusion. A scalar ICMP/FCMP leaves NZCV holding the comparison it just turned
    // into a 0/1 boolean, so a select or br_cond reading that boolean can test NZCV directly instead of
    // rebuilding it. Valid only for the immediately next op in the same block: `nzcv_reg` is the EIR INT
    // register the boolean landed in, `nzcv_cc` the code that reproduces it, and lower_one clears the pair
    // on every op it emits.
    int nzcv_reg, nzcv_cc;

    // Last GEP lowered in this block, for redundant-address elimination. The oidos inner loop takes three
    // addresses off the same `base + i*stride + phase` sum and differs only in the constant tail, so the
    // second and third are one `add imm` off the first instead of a fresh sum each. Valid while every
    // register it names is unwritten — int_result_reg invalidates, block starts and calls clear.
    struct {
        int live;
        unsigned nk, key[4]; // the non-immediate operand registers, in order
        int64_t imm;         // the constant tail already folded into `dst`
        unsigned dst;        // EIR INT register holding sum(key) + imm
    } gep;

    // Flat-pointer aliasing. FPTR holds a real 64-bit address, and `foff[i]` records that EIR INT register
    // i addresses `FPTR + off` — i.e. that `HB + x<i> == FPTR + off`. Every access off such a register is
    // then [x27, #off+disp] and costs no address arithmetic at all, which is what lets a run of accesses
    // down one array share a single pointer.
    //
    // The relation is established when the pointer is formed and propagated along the GEP chain above: a
    // cache hit computes `from + delta`, so its result aliases the pointer at `foff[from] + delta`.
    // Tracking it per register rather than matching the GEP's operand key is what makes it survive the EIR
    // register allocator reusing one of those operands, which it does inside every loop this targets.
    struct {
        int live;
        int64_t off;
    } foff[16];
    size_t blk_start_len; // code offset the current block began at

    // The 128-bit access emitted last, for LDP/STP fusion. `end` is the code length right after it, so
    // `end == a.len` is the whole "nothing has been emitted since" test.
    struct {
        int live;
        size_t end;
        int L, rt, rn;
        int64_t off;
    } lastq;
    uint32_t* bdepth; // per-block loop-nesting depth (filled by the scan pass)
    uint32_t* bcalls; // per-block call count (filled by the scan pass)
    KUse* kuse;
    size_t nkuse, capkuse;
    JV128 kval[KREG_MAX]; // resident values; kval[i] lives in v(KREG_BASE + i)
    int nkval;
    uint64_t ikval[IKREG_MAX]; // resident integers; ikval[i] lives in x(IKREG_BASE + i)
    int nikval;

    // Module-wide state.
    size_t* func_code;
    CallFixup* cfx;
    size_t ncfx, capcfx;

    // Call graph and the transitive clobber counts derived from it. Both are module-wide and complete
    // before the first function is really compiled — see the pre-pass in eir_jit_compile_module.
    CallEdge* edge;
    size_t nedge, capedge;
    uint32_t* clob_int;
    uint32_t* clob_vec;
    uint32_t cur_func; // function being emitted, the `from` of every edge
    int graphing;      // the pre-pass: collect edges, save the full file

    // Constant pool: deduplicated 16-byte entries appended after the code and reached by PC-relative
    // literal loads, so hot loops never materialize FP/vector immediates through GPRs or the stack.
    JV128* pool;
    size_t npool, cappool;
    PoolFixup* pfx;
    size_t npfx, cappfx;

    char* err;
    size_t errlen;
    int failed;
} Ctx;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int fail(Ctx* c, const char* msg) {
    if (c->err && c->errlen)
        snprintf(c->err, c->errlen, "%s", msg);
    c->failed = 1;
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void add_fixup(Ctx* c, int kind, size_t at, uint32_t blk) {
    if (c->nfx >= c->capfx) {
        c->capfx = c->capfx ? c->capfx * 2 : 256;
        c->fx = (Fixup*)realloc(c->fx, c->capfx * sizeof(Fixup));
    }
    c->fx[c->nfx].kind = kind;
    c->fx[c->nfx].at = at;
    c->fx[c->nfx].blk = blk;
    c->nfx++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Every call reloads the constant cache (see emit_restore_all), so the scan pass counts calls per block to
// price that against the loads a hoist saves.

static void note_call(Ctx* c) {
    if (c->scanning && c->bcalls)
        c->bcalls[c->cur_blk]++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Record one call-graph edge. Only the pre-pass collects them — it is the only walk that happens before
// compute_clobbers, so an edge found later could not change an answer. Duplicates are dropped, so a
// function calling the same callee from thirty sites contributes one edge.

static void add_call_edge(Ctx* c, uint32_t to) {
    if (!c->graphing)
        return;
    for (size_t i = 0; i < c->nedge; i++)
        if (c->edge[i].from == c->cur_func && c->edge[i].to == to)
            return;
    if (c->nedge >= c->capedge) {
        size_t cap = c->capedge ? c->capedge * 2 : 64;
        CallEdge* p = (CallEdge*)realloc(c->edge, cap * sizeof(CallEdge));
        if (!p) {
            fail(c, "out of memory (call graph)");
            return;
        }
        c->edge = p;
        c->capedge = cap;
    }
    c->edge[c->nedge].from = c->cur_func;
    c->edge[c->nedge].to = to;
    c->nedge++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void add_call_fixup(Ctx* c, size_t at, uint32_t func) {
    if (c->ncfx >= c->capcfx) {
        c->capcfx = c->capcfx ? c->capcfx * 2 : 64;
        c->cfx = (CallFixup*)realloc(c->cfx, c->capcfx * sizeof(CallFixup));
    }
    c->cfx[c->ncfx].at = at;
    c->cfx[c->ncfx].func = func;
    c->ncfx++;
    note_call(c);
}
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t pool_intern(Ctx* c, JV128 v) {
    for (size_t i = 0; i < c->npool; i++)
        if (c->pool[i].lo == v.lo && c->pool[i].hi == v.hi)
            return (uint32_t)i;
    if (c->npool >= c->cappool) {
        c->cappool = c->cappool ? c->cappool * 2 : 64;
        c->pool = (JV128*)realloc(c->pool, c->cappool * sizeof(JV128));
    }
    c->pool[c->npool] = v;
    return (uint32_t)c->npool++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ldr <S|D|Q>t, =constant — the literal offset is patched once the pool lands.

static void pool_ldr(Ctx* c, int opc, int rt, JV128 v) {
    uint32_t idx = pool_intern(c, v);
    if (c->npfx >= c->cappfx) {
        c->cappfx = c->cappfx ? c->cappfx * 2 : 256;
        c->pfx = (PoolFixup*)realloc(c->pfx, c->cappfx * sizeof(PoolFixup));
    }
    c->pfx[c->npfx].at = c->a.len;
    c->pfx[c->npfx].opc = opc;
    c->pfx[c->npfx].rt = rt;
    c->pfx[c->npfx].idx = idx;
    c->npfx++;
    e32(&c->a, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Branch to a block (or the epilogue) with the offset patched later.

static void emit_branch(Ctx* c, int kind, uint32_t blk) {
    // Blocks are emitted in index order, so a branch to an index at or below the current one is a backedge
    // and every block it spans is loop body. Counting the spans gives a nesting depth good enough to rank
    // constants by how often they actually execute (see select_const_cache).
    if (c->scanning && blk != RET_TARGET && blk <= c->cur_blk && c->bdepth)
        for (uint32_t b = blk; b <= c->cur_blk; b++)
            c->bdepth[b]++;
    size_t at = c->a.len;
    e32(&c->a, 0);
    add_fixup(c, kind, at, blk);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Conditional terminator: b.cc t / b fl, with fallthrough elision — blocks are emitted in index order, so a
// target equal to cur+1 is the next instruction. When the TRUE target falls through, the condition inverts.

static void emit_branch_pair(Ctx* c, int cc, uint32_t t, uint32_t fl, uint32_t cur) {
    if (t == cur + 1) {
        emit_branch(c, cc ^ 1, fl);
        return;
    }
    emit_branch(c, cc, t);
    if (fl != cur + 1)
        emit_branch(c, BR_UNCOND, fl);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ---- Integer operand access ----
// Every EIR INT register is a physical GPR here, so the only special case is the pinned mem base, which
// reads as literal 0. It is materialized into `scratch` rather than answered with XZR because several
// encodings read register 31 as SP, not zero.

static int int_operand(Ctx* c, unsigned idx, int scratch) {
    if (idx == c->base_idx) {
        mov_ri(&c->a, scratch, 0);
        return scratch;
    }
    if (idx >= NINT) {
        fail(c, "EIR INT register index exceeds the a64 backend budget");
        return scratch;
    }
    return (int)idx;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_int_reg(Ctx* c, int into, unsigned regidx) {
    int p = int_operand(c, regidx, into);
    if (p != into)
        mov_rr(&c->a, 1, into, p);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_int_imm(Ctx* c, int into, uint64_t imm) {
    mov_ri(&c->a, into, imm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Every INT result funnels through int_result_reg, so that is where the GEP cache learns a register it
// depends on has been rewritten.

static void gep_cse_kill(Ctx* c, unsigned reg) {
    // Whatever `reg` aliased, it is about to hold something else. FPTR itself needs no invalidation: it
    // holds an address, not a recipe, so the register its value was read out of may be overwritten freely.
    if (reg < 16)
        c->foff[reg].live = 0;

    if (!c->gep.live)
        return;
    if (c->gep.dst == reg) {
        c->gep.live = 0;
        return;
    }
    for (unsigned i = 0; i < c->gep.nk; i++)
        if (c->gep.key[i] == reg) {
            c->gep.live = 0;
            return;
        }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Physical GPR to compute an INT result in. Writing the pinned base is a serializer bug — hard error.

static int int_result_reg(Ctx* c, unsigned dst) {
    gep_cse_kill(c, dst);
    if (dst == c->base_idx) {
        fail(c, "EIR op writes the pinned mem-base register");
        return S0G;
    }
    if (dst >= NINT) {
        fail(c, "EIR INT register index exceeds the a64 backend budget");
        return S0G;
    }
    return (int)dst;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void store_int_reg(Ctx* c, unsigned idx, int from) {
    int r = int_result_reg(c, idx);
    if (c->failed)
        return;
    mov_rr(&c->a, 1, r, from);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void zext_reg(Ctx* c, int r, unsigned bits) {
    if (bits >= 64)
        return;
    ubfx_w(&c->a, r, r, bits);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void sext_reg(Ctx* c, int r, unsigned bits) {
    if (bits >= 64)
        return;
    sbfx_w(&c->a, r, r, bits);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void mask_reg(Ctx* c, int r, unsigned bits) {
    zext_reg(c, r, bits);
}

static int int_const_reg(Ctx* c, int into, uint64_t imm);
static int int_const_page(Ctx* c, int into, uint64_t imm, unsigned* low);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// cmp Rn, #imm / cmp Rn, Rm, choosing the immediate form when it encodes.

static void emit_cmp_imm(Ctx* c, int sf, int rn, uint64_t imm) {
    uint64_t v = sf ? imm : (imm & 0xffffffffu);
    if (v <= 0xfff) {
        addsub_imm(&c->a, sf, 1, 1, ZR, rn, (uint32_t)v, 0); // subs xzr, rn, #imm
        return;
    }
    addsub_reg(&c->a, sf, 1, 1, ZR, rn, int_const_reg(c, S1G, imm), 0, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ---- FP / vector operand access ----

static void set_fp_const(Ctx* c, int x, uint64_t bits, int is32) {
    JV128 v = { is32 ? (bits & 0xffffffffu) : bits, 0 };
    pool_ldr(c, is32 ? 0 : 1, x, v); // ldr St / ldr Dt
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void set_vec_const(Ctx* c, int x, JV128 v) {
    pool_ldr(c, 2, x, v); // ldr Qt
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ---- Prologue constant cache ----
// A pooled constant used as a read-only operand costs one `ldr` per use, every iteration of whatever loop
// it sits in. v20..v31 have no other role here, so the hottest such constants load once in the prologue and
// use sites read the resident register instead. They are caller-saved under AAPCS64, so a call destroys
// them and emit_restore_all rebuilds the cache; select_const_cache prices those reloads before hoisting.
//
// A register's contents are fully determined by the JV128 (ldr S/D/Q all zero the lanes they do not write),
// so one Q-width prologue load serves uses of every width and values key on the JV128 alone.

static void tally_const(Ctx* c, JV128 v, int kind) {
    for (size_t i = 0; i < c->nkuse; i++)
        if (c->kuse[i].kind == kind && c->kuse[i].v.lo == v.lo && c->kuse[i].v.hi == v.hi
            && c->kuse[i].blk == c->cur_blk) {
            c->kuse[i].uses++;
            return;
        }
    if (c->nkuse >= c->capkuse) {
        size_t cap = c->capkuse ? c->capkuse * 2 : 128;
        KUse* p = (KUse*)realloc(c->kuse, cap * sizeof(KUse));
        if (!p)
            return; // a lost tally only costs the hoist, never correctness
        c->kuse = p;
        c->capkuse = cap;
    }
    c->kuse[c->nkuse].v = v;
    c->kuse[c->nkuse].blk = c->cur_blk;
    c->kuse[c->nkuse].uses = 1;
    c->kuse[c->nkuse].kind = kind;
    c->nkuse++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Register holding `v`: the resident one when cached, else `into` after a load.

static int const_reg(Ctx* c, int into, JV128 v, int opc) {
    if (c->scanning)
        tally_const(c, v, 0);
    else
        for (int i = 0; i < c->nkval; i++)
            if (c->kval[i].lo == v.lo && c->kval[i].hi == v.hi)
                return KREG_BASE + i;
    pool_ldr(c, opc, into, v);
    return into;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int fp_const_reg(Ctx* c, int into, uint64_t bits, int is32) {
    JV128 v = { is32 ? (bits & 0xffffffffu) : bits, 0 };
    return const_reg(c, into, v, is32 ? 0 : 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vec_const_reg(Ctx* c, int into, JV128 v) {
    return const_reg(c, into, v, 2);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Instructions mov_ri needs for `imm` — the per-use cost the GPR cache saves.

static unsigned mov_imm_words(uint64_t imm) {
    unsigned nz = 0, no = 0;
    for (int i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(imm >> (16 * i));
        nz += (h != 0);
        no += (h != 0xffff);
    }
    unsigned n = nz < no ? nz : no;
    return n ? n : 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// The integer half of the cache. Every flat-memory VA and every large GEP displacement is otherwise rebuilt
// with a MOVZ/MOVK pair at each use, inside the loop that uses it — three such pairs sat in oidos's inner
// loop feeding three `ldr q`. x19..x27 are callee-saved, so unlike the vector half a call cannot destroy
// this cache and no reload is priced. A one-word immediate is never worth a register: materializing it
// costs the same MOV the cache would.

static int int_const_page(Ctx* c, int into, uint64_t imm, unsigned* low) {
    *low = 0;
    if (mov_imm_words(imm) < 2) {
        mov_ri(&c->a, into, imm);
        return into;
    }
    // Key the cache on the 4 KB page, not the exact value: every VA and displacement in the same page then
    // shares one register and the remainder rides along in an ADD's imm12 — the shape AArch64 itself uses
    // for ADRP/ADD. With nine registers, sharing is what decides whether the hot loop's constants win a
    // slot at all: oidos's inner loop reads three addresses 0x10 apart, one page base between them.
    uint64_t page = imm & ~(uint64_t)0xfff;
    JV128 v = { page, 0 };
    if (c->scanning) {
        tally_const(c, v, 1);
    } else {
        for (int i = 0; i < c->nikval; i++)
            if (c->ikval[i] == page) {
                *low = (unsigned)(imm & 0xfff);
                return IKREG_BASE + i;
            }
    }
    mov_ri(&c->a, into, imm);
    return into;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// The whole constant in one register — the page form when the caller has no add of its own to fold the
// remainder into.

static int int_const_reg(Ctx* c, int into, uint64_t imm) {
    unsigned low = 0;
    int r = int_const_page(c, into, imm, &low);
    if (!low)
        return r;
    addsub_imm(&c->a, 1, 0, 0, into, r, low, 0);
    return into;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Block `b`'s loop depth as a shift: one execution of b is worth 2^depth executions of a function-entry
// block. Saturated so the shift stays defined.

static unsigned depth_shift(const Ctx* c, uint32_t b) {
    uint32_t d = c->bdepth[b];
    return d > 20 ? 20 : d;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Rank the scan pass's tally and pick the residents. Every load is priced by the loop depth of its block: a
// use inside a loop is worth 2^depth loads avoided, and so is each reload a call in that block forces. A
// value is hoisted only when what it saves beats what keeping it resident costs — one prologue load plus
// one reload per call — which keeps a call-heavy function from paying for a hoist it never recovers.

static int rank_const_kind(Ctx* c, int kind, uint64_t reload_cost, JV128* out, int maxn) {
    uint64_t best[KREG_MAX > IKREG_MAX ? KREG_MAX : IKREG_MAX];
    int n = 0;
    for (size_t i = 0; i < c->nkuse; i++) {
        if (c->kuse[i].kind != kind)
            continue;
        JV128 v = c->kuse[i].v;
        int seen = 0;
        for (size_t j = 0; j < i; j++)
            if (c->kuse[j].kind == kind && c->kuse[j].v.lo == v.lo && c->kuse[j].v.hi == v.hi) {
                seen = 1;
                break;
            }
        if (seen)
            continue;
        uint64_t score = 0;
        for (size_t j = i; j < c->nkuse; j++)
            if (c->kuse[j].kind == kind && c->kuse[j].v.lo == v.lo && c->kuse[j].v.hi == v.hi)
                score += (uint64_t)c->kuse[j].uses << depth_shift(c, c->kuse[j].blk);
        if (score <= reload_cost)
            continue;
        int at = n;
        while (at > 0 && best[at - 1] < score)
            at--;
        if (at >= maxn)
            continue;
        int last = (n < maxn ? n : maxn - 1);
        for (int k = last; k > at; k--) {
            best[k] = best[k - 1];
            out[k] = out[k - 1];
        }
        best[at] = score;
        out[at] = v;
        if (n < maxn)
            n++;
    }
    return n;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void select_const_cache(Ctx* c) {
    uint64_t reload_cost = 1; // the prologue load
    for (uint32_t b = 0; b < c->nblk; b++)
        reload_cost += (uint64_t)c->bcalls[b] << depth_shift(c, b);
    c->nkval = rank_const_kind(c, 0, reload_cost, c->kval, KREG_MAX);
    // The integer half survives calls, so its only cost is the prologue's save + materialize — two
    // instructions paid once, against the two every use would otherwise spend rebuilding the immediate.
    // Anything used at all therefore pays for itself; the ranking decides which nine candidates get a
    // register.
    JV128 iv[IKREG_MAX];
    c->nikval = rank_const_kind(c, 1, 0, iv, IKREG_MAX);
    for (int i = 0; i < c->nikval; i++)
        c->ikval[i] = iv[i].lo;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// dx = mask ? ar : br, with the mask already in `m`. BSL/BIT/BIF are the same blend with a different
// register playing the mask, so one of the three always writes dx in place: BSL when dx holds the mask,
// BIF when dx is the true operand, BIT when it is the false one. Picking the matching form keeps a blend at
// two instructions instead of three — worth having in a loop that runs per sample.

static void emit_blend(Ctx* c, int Q, int dx, int m, int ar, int br) {
    if (m == dx)
        vbsl(&c->a, Q, dx, ar, br);
    else if (dx == ar)
        vbif(&c->a, Q, dx, br, m);
    else if (dx == br)
        vbit(&c->a, Q, dx, ar, m);
    else {
        vbsl(&c->a, Q, m, ar, br);
        vmov(&c->a, Q, dx, m);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Copy VEC register `regidx`'s low 64 bits into scratch `into` (scalar use).

static void load_vec_reg(Ctx* c, int into, unsigned regidx) {
    if (regidx >= NVEC) {
        fail(c, "EIR VEC register index exceeds the a64 backend budget");
        return;
    }
    fp1(&c->a, FP_D, FP1_FMOV, into, (int)regidx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Read a v128 constant from the module pool (compile-time).

static JV128 jit_imm_v128(Ctx* c, Cur* ci) {
    uint64_t idx = cur_uleb(ci);
    JV128 r = { 0, 0 };
    if (idx >= c->m->v128_count) {
        ci->overrun = 1;
        return r;
    }
    memcpy(&r.lo, c->m->v128_pool + idx * 16, 8);
    memcpy(&r.hi, c->m->v128_pool + idx * 16 + 8, 8);
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void store_v128_to_frame(Ctx* c, JV128 v, int32_t off) {
    mov_ri(&c->a, S0G, v.lo);
    str_x_sp(&c->a, S0G, off);
    mov_ri(&c->a, S0G, v.hi);
    str_x_sp(&c->a, S0G, off + 8);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Put a full 128-bit vector operand (register or v128 pool constant) into `into`.

static void load_vec128(Ctx* c, int into, int is_imm, unsigned regidx, JV128 imm) {
    if (is_imm) {
        set_vec_const(c, into, imm);
        return;
    }
    if (regidx >= NVEC) {
        fail(c, "EIR VEC register index exceeds the a64 backend budget");
        return;
    }
    vmov(&c->a, 1, into, (int)regidx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// =============== Save/restore of the pinned register file around calls (trimmed like x64) ===============
// Save/restore the first `ni` INT and `nv` VEC registers of the file. Both counts are prefixes because the
// EIR register allocator packs each class from index 0 up, so "the registers a function can touch" is
// exactly a prefix and the clobber set of a whole call subtree is the largest of them.
//
// A call site passes the narrowed counts (see call_save_counts); the runtime-helper sites pass the caller's
// full file, since a native AAPCS64 callee is free to destroy every register this backend pins.

static void emit_save_n(Ctx* c, unsigned ni, unsigned nv) {
    for (unsigned i = 0; i < ni; i++)
        str_x_sp(&c->a, (int)i, int_save_off(i));
    for (unsigned i = 0; i < nv; i++)
        str_q_sp(&c->a, (int)i, (int32_t)(CSAVE_VEC_OFF + i * 16));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_restore_n(Ctx* c, unsigned ni, unsigned nv) {
    c->gep.live = 0; // the call reloaded the register file
    for (unsigned i = 0; i < 16; i++)
        c->foff[i].live = 0;
    for (unsigned i = 0; i < ni; i++)
        ldr_x_sp(&c->a, (int)i, int_save_off(i));
    for (unsigned i = 0; i < nv; i++)
        ldr_q_sp(&c->a, (int)i, (int32_t)(CSAVE_VEC_OFF + i * 16));
    // v20..v31 are caller-saved, so the callee is free to have destroyed the constant cache. Rebuilding it
    // here rather than saving it costs the same loads and keeps every call site's contract identical to the
    // prologue's.
    for (int i = 0; i < c->nkval; i++)
        pool_ldr(c, 2, KREG_BASE + i, c->kval[i]);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static unsigned clamp_regs(unsigned n, unsigned budget) {
    return n < budget ? n : budget;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// The whole file — what a call into native code costs.

static void emit_save_all(Ctx* c) {
    emit_save_n(c, clamp_regs(c->cur_int_regs, NINT), clamp_regs(c->cur_vec_regs, NVEC));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_restore_all(Ctx* c) {
    emit_restore_n(c, clamp_regs(c->cur_int_regs, NINT), clamp_regs(c->cur_vec_regs, NVEC));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Transitive clobber counts over the module's call graph: what an EIR function can destroy in its caller's
// register file is its own used counts unioned with everything its subtree can destroy, because a callee's
// save/restore only covers its own counts and its prologue zeroes every register below them.
//
// Relaxed to a fixpoint rather than walked topologically so a recursive or mutually recursive call graph
// converges without a special case: the update is monotone and bounded by the register budget.

static void compute_clobbers(Ctx* c) {
    uint32_t n = c->m->func_count;
    for (uint32_t f = 0; f < n; f++) {
        EirFuncEntry fe;
        memcpy(&fe, c->m->ftab + (size_t)f * sizeof(fe), sizeof(fe));
        c->clob_int[f] = clamp_regs(fe.int_regs, NINT);
        c->clob_vec[f] = clamp_regs(fe.vec_regs, NVEC);
    }
    for (int changed = 1; changed;) {
        changed = 0;
        for (size_t i = 0; i < c->nedge; i++) {
            uint32_t from = c->edge[i].from, to = c->edge[i].to;
            if (c->clob_int[to] > c->clob_int[from]) {
                c->clob_int[from] = c->clob_int[to];
                changed = 1;
            }
            if (c->clob_vec[to] > c->clob_vec[from]) {
                c->clob_vec[from] = c->clob_vec[to];
                changed = 1;
            }
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// How much of the register file a call to `fidx` has to spill: the part of the caller's file the callee's
// subtree can actually destroy, widened to cover any register an argument is marshalled out of — the
// marshalling reads the saved copies, so an argument register must have been saved even when the callee
// could not have clobbered it. The pre-pass has no table to consult yet and its code is discarded, so the
// full file is the right answer there.

static void call_save_counts(Ctx* c, uint32_t fidx, const EirFuncEntry* fe, const unsigned* arg_reg,
                             const int* arg_is_imm, unsigned nsrc, unsigned* out_ni, unsigned* out_nv) {
    unsigned ni = clamp_regs(c->cur_int_regs, NINT), nv = clamp_regs(c->cur_vec_regs, NVEC);
    if (!c->graphing) {
        unsigned ci = clamp_regs(c->clob_int[fidx], ni), cv = clamp_regs(c->clob_vec[fidx], nv);
        for (unsigned k = 0; k < nsrc; k++) {
            if (arg_is_imm[k])
                continue;
            uint8_t pbyte = c->m->params[fe->params_off + k];
            if ((unsigned)(pbyte >> 4) == c->base_idx)
                continue; // the pinned mem base rides in x28; nothing is read
            if (eir_type_class((EirType)(pbyte & 0xf)) == EIR_RC_VEC) {
                unsigned need = clamp_regs(arg_reg[k] + 1, NVEC);
                if (need > cv)
                    cv = need;
            } else if (arg_reg[k] != c->base_idx) {
                unsigned need = clamp_regs(arg_reg[k] + 1, NINT);
                if (need > ci)
                    ci = need;
            }
        }
        ni = ci;
        nv = cv;
    }
    *out_ni = ni;
    *out_nv = nv;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_call_abs(Ctx* c, void* fn) {
    mov_ri(&c->a, S0G, (uint64_t)(uintptr_t)fn);
    blr(&c->a, S0G);
    note_call(c);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ================================== Instruction lowering helpers ==================================

static int icmp_signed(uint8_t pred) {
    return pred == EIR_ICMP_SGT || pred == EIR_ICMP_SGE || pred == EIR_ICMP_SLT || pred == EIR_ICMP_SLE;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int icmp_cc(uint8_t pred) {
    switch (pred) {
        case EIR_ICMP_EQ:
            return CC_EQ;
        case EIR_ICMP_NE:
            return CC_NE;
        case EIR_ICMP_UGT:
            return CC_HI;
        case EIR_ICMP_UGE:
            return CC_HS;
        case EIR_ICMP_ULT:
            return CC_LO;
        case EIR_ICMP_ULE:
            return CC_LS;
        case EIR_ICMP_SGT:
            return CC_GT;
        case EIR_ICMP_SGE:
            return CC_GE;
        case EIR_ICMP_SLT:
            return CC_LT;
        case EIR_ICMP_SLE:
            return CC_LE;
        default:
            return CC_EQ;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Set NZCV for an integer compare and return the condition code to test. 32/64-bit compares run on the
// pinned operands in place (the W form IS the signed/unsigned 32-bit compare); narrower widths extend into
// scratch first, exactly like the interpreter's zext/sext.

static int emit_icmp_flags(Ctx* c, uint8_t pred, unsigned oty_bits, unsigned a_reg, int b_is_imm, unsigned b_reg,
                           uint64_t b_imm) {
    int sgn = icmp_signed(pred);
    if (oty_bits == 32 || oty_bits == 64) {
        int sf = (oty_bits == 64);
        int ap = int_operand(c, a_reg, S0G);
        if (b_is_imm) {
            emit_cmp_imm(c, sf, ap, b_imm);
        } else {
            int bp = int_operand(c, b_reg, S1G);
            addsub_reg(&c->a, sf, 1, 1, ZR, ap, bp, 0, 0);
        }
        return icmp_cc(pred);
    }
    load_int_reg(c, S0G, a_reg);
    if (sgn)
        sext_reg(c, S0G, oty_bits);
    else
        zext_reg(c, S0G, oty_bits);
    if (b_is_imm)
        load_int_imm(c, S1G, b_imm);
    else
        load_int_reg(c, S1G, b_reg);
    if (sgn)
        sext_reg(c, S1G, oty_bits);
    else
        zext_reg(c, S1G, oty_bits);
    addsub_reg(&c->a, 1, 1, 1, ZR, S0G, S1G, 0, 0);
    return icmp_cc(pred);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// fcmp predicate -> AArch64 plan. `cc` is a single condition code when one suffices; otherwise cc == -1 and
// (cc_a, cc_b) are OR-ed. `constval` >= 0 is the always-true/false answer. Every ordered predicate uses a
// code that is FALSE on unordered (MI/GT/GE/LS/EQ) and every unordered-or-X predicate a code that is TRUE
// on unordered (LT/LE/HI/PL/NE/VS) — the reason OLT is MI rather than LT, which unordered's V=1 satisfies.

static void fcmp_plan(uint8_t pred, int* cc, int* cc_a, int* cc_b, int* constval) {
    *cc = -1;
    *cc_a = *cc_b = -1;
    *constval = -1;
    switch (pred) {
        case EIR_FCMP_OEQ:
            *cc = CC_EQ;
            break;
        case EIR_FCMP_OGT:
            *cc = CC_GT;
            break;
        case EIR_FCMP_OGE:
            *cc = CC_GE;
            break;
        case EIR_FCMP_OLT:
            *cc = CC_MI;
            break;
        case EIR_FCMP_OLE:
            *cc = CC_LS;
            break;
        case EIR_FCMP_ORD:
            *cc = CC_VC;
            break;
        case EIR_FCMP_UNO:
            *cc = CC_VS;
            break;
        case EIR_FCMP_UNE:
            *cc = CC_NE;
            break;
        case EIR_FCMP_UGT:
            *cc = CC_HI;
            break;
        case EIR_FCMP_UGE:
            *cc = CC_PL;
            break;
        case EIR_FCMP_ULT:
            *cc = CC_LT;
            break;
        case EIR_FCMP_ULE:
            *cc = CC_LE;
            break;
        case EIR_FCMP_ONE: // ordered AND not-equal
            *cc_a = CC_MI;
            *cc_b = CC_GT;
            break;
        case EIR_FCMP_UEQ: // equal OR unordered
            *cc_a = CC_EQ;
            *cc_b = CC_VS;
            break;
        case EIR_FCMP_FALSE:
            *constval = 0;
            break;
        case EIR_FCMP_TRUE:
            *constval = 1;
            break;
        default:
            *cc = CC_EQ;
            break;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Scalar fcmp boolean into GPR `dst` (0/1). Operands are already in S0X/S1X. Returns the condition code
// that still reproduces the boolean from live NZCV, or -1 when the result was a constant or needed two
// conditions ORed together (no single code describes it) — see nzcv_reg.

static int emit_fcmp_bool(Ctx* c, uint8_t pred, int is32, int dst) {
    int cc, cc_a, cc_b, cval;
    fcmp_plan(pred, &cc, &cc_a, &cc_b, &cval);
    if (cval >= 0) {
        mov_ri(&c->a, dst, (uint64_t)cval);
        return -1;
    }
    fcmp_rr(&c->a, is32 ? FP_S : FP_D, S0X, S1X);
    if (cc >= 0) {
        cset(&c->a, dst, cc);
        return cc;
    }
    cset(&c->a, dst, cc_a);
    cset(&c->a, S1G, cc_b);
    logic_reg(&c->a, 1, 1, dst, dst, S1G); // orr dst, dst, S1G
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// A single-source shuffle that one AArch64 permute already performs, emitted as that permute instead of a
// TBL. TBL is general but always costs an index vector: a 16-byte pooled constant, a register to hold it,
// and — once a hot loop has more of them than the constant cache has slots — an `ldr q` per use, inside the
// loop. LLVM's oidos loop has no TBL and no shuffle constants at all; ours had four TBLs and two literal
// loads feeding them. Each pattern below is checked against the selector the instruction itself produces,
// so a match is a proof rather than a guess.
//
// Only exact permutations qualify. An undef lane owes a zero (the interpreter's res = {0,0}), which TBL
// gives free via an out-of-range index and none of these instructions can express, so the caller must
// reject undef before asking. Returns 1 when it emitted something.

static int shuffle_permute(Ctx* c, unsigned n, unsigned esz, const uint64_t* sel, int rd, int rn) {
    unsigned total = n * esz;
    if ((total != 8 && total != 16) || n < 2)
        return 0;
    for (unsigned i = 0; i < n; i++)
        if (sel[i] == EIR_SHUF_UNDEF || sel[i] >= n)
            return 0;
    int Q = total == 16;
    int size = esz == 1 ? 0 : esz == 2 ? 1 : esz == 4 ? 2 : 3;
    unsigned h = n / 2;

    unsigned same = 1, ident = 1;
    for (unsigned i = 0; i < n; i++) {
        same &= sel[i] == sel[0];
        ident &= sel[i] == i;
    }
    if (ident) {
        vmov(&c->a, Q, rd, rn);
        return 1;
    }
    if (same) { // DUP Vd, Vn[l]
        vdupe(&c->a, Q, (int)((sel[0] << (size + 1)) | (1u << size)), rd, rn);
        return 1;
    }
    // TRN/ZIP/UZP, each fed both halves from the one source.
    static const struct {
        int op;
        unsigned kind;
    } perms[] = { { PERM_TRN1, 0 }, { PERM_TRN2, 1 }, { PERM_ZIP1, 2 },
                  { PERM_ZIP2, 3 }, { PERM_UZP1, 4 }, { PERM_UZP2, 5 } };
    for (unsigned p = 0; p < sizeof perms / sizeof perms[0]; p++) {
        unsigned ok = 1;
        for (unsigned i = 0; i < n && ok; i++) {
            uint64_t want;
            switch (perms[p].kind) {
                case 0:
                    want = i & ~1u;
                    break; // trn1
                case 1:
                    want = i | 1u;
                    break; // trn2
                case 2:
                    want = i >> 1;
                    break; // zip1
                case 3:
                    want = h + (i >> 1);
                    break; // zip2
                case 4:
                    want = 2 * (i % h);
                    break; // uzp1
                default:
                    want = 2 * (i % h) + 1; // uzp2
            }
            ok = sel[i] == want;
        }
        if (ok) {
            vperm(&c->a, Q, size, perms[p].op, rd, rn, rn);
            return 1;
        }
    }
    // REV64/REV32/REV16 reverse the lanes within each 8/4/2-byte group.
    static const struct {
        unsigned bytes;
        int U, opc;
    } revs[] = { { 8, 0, 0 }, { 4, 1, 0 }, { 2, 0, 1 } };
    for (unsigned r = 0; r < sizeof revs / sizeof revs[0]; r++) {
        unsigned g = revs[r].bytes / esz; // group size in lanes
        if (g < 2 || g > n || revs[r].bytes <= esz)
            continue;
        unsigned ok = 1;
        for (unsigned i = 0; i < n && ok; i++)
            ok = sel[i] == ((i & ~(g - 1)) | ((g - 1) - (i & (g - 1))));
        if (ok) {
            vrev(&c->a, Q, size, revs[r].U, revs[r].opc, rd, rn);
            return 1;
        }
    }
    return 0;
}

// Defined after the lowering they recurse into.
static int compile_block_range(Ctx* c, Cur* co, Cur* cr, Cur* ci, uint32_t blk);
static int decode_advance(Ctx* c, Cur* co, Cur* cr, Cur* ci, int* is_term);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ====================== Block pre-scan (mirror of the interpreter's build_blocks) ======================

static int scan_blocks(Ctx* c, const EirFuncEntry* fe) {
    c->nblk = fe->bb_count;
    c->has_alloca = 0;
    c->nreload = 0;
    c->bstart = (uint32_t(*)[3])malloc((size_t)c->nblk * sizeof(*c->bstart));
    c->blk_code = (size_t*)calloc(c->nblk, sizeof(size_t));
    if (!c->bstart || !c->blk_code)
        return fail(c, "out of memory (block tables)");
    Cur co, cr, ci;
    cur_init(&co, c->m->ops, fe->ops_off, fe->ops_len);
    cur_init(&cr, c->m->regs, fe->regs_off, fe->regs_len);
    cur_init(&ci, c->m->imms, fe->imms_off, fe->imms_len);
    uint32_t blk = 0;
    c->bstart[0][0] = fe->ops_off;
    c->bstart[0][1] = fe->regs_off;
    c->bstart[0][2] = fe->imms_off;
    while (co.p < co.end) {
        int is_term = 0;
        if (*co.p == (uint8_t)EIR_OP_ALLOCA)
            c->has_alloca = 1;
        if (decode_advance(c, &co, &cr, &ci, &is_term) < 0)
            return -1;
        if (co.overrun || cr.overrun || ci.overrun)
            return fail(c, "EIR stream overrun during block scan");
        if (is_term && co.p < co.end) {
            if (blk + 1 >= c->nblk)
                return fail(c, "more blocks than declared bb_count");
            blk++;
            c->bstart[blk][0] = (uint32_t)(co.p - c->m->ops);
            c->bstart[blk][1] = (uint32_t)(cr.p - c->m->regs);
            c->bstart[blk][2] = (uint32_t)(ci.p - c->m->imms);
        }
    }
    if (blk + 1 != c->nblk)
        return fail(c, "decoded block count != bb_count");
    return 0;
}

// The one instruction step: decode + (optionally) emit.
static int lower_one(Ctx* c, Cur* co, Cur* cr, Cur* ci, int emit, uint32_t blk, int* is_term);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_advance(Ctx* c, Cur* co, Cur* cr, Cur* ci, int* is_term) {
    return lower_one(c, co, cr, ci, 0, 0, is_term);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int compile_block_range(Ctx* c, Cur* co, Cur* cr, Cur* ci, uint32_t blk) {
    c->cur_blk = blk;
    // A block is reachable from anywhere, so nothing — flags, GEP cache, flat pointer — carries in.
    c->nzcv_reg = -1;
    c->gep.live = 0;
    for (unsigned i = 0; i < 16; i++)
        c->foff[i].live = 0;
    c->blk_start_len = c->a.len;
    c->lastq.live = 0;
    for (;;) {
        int is_term = 0;
        if (lower_one(c, co, cr, ci, 1, blk, &is_term) < 0)
            return -1;
        if (c->failed)
            return -1;
        if (is_term)
            return 0;
    }
}

// Phi-move batching: a run of MOV/MOV_IMM before the terminator is a parallel copy. Moves whose destination
// is nobody else's pending source go out register-direct; a genuine cycle falls back to a frame-staged
// two-phase copy.
typedef struct {
    int is_vec;
    int is_v128;
    unsigned dst;
    int src_is_imm;
    unsigned src;
    uint64_t imm;
    uint64_t imm_hi;
    EirType ty;
} Mov;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_phi_move_direct(Ctx* c, const Mov* m) {
    if (m->is_v128) {
        if (m->dst >= NVEC)
            return fail(c, "phi vec dst exceeds budget");
        if (m->src_is_imm) {
            JV128 v = { m->imm, m->imm_hi };
            set_vec_const(c, (int)m->dst, v);
        } else {
            if (m->src >= NVEC)
                return fail(c, "phi vec src exceeds budget");
            vmov(&c->a, 1, (int)m->dst, (int)m->src);
        }
    } else if (m->is_vec) {
        if (m->dst >= NVEC)
            return fail(c, "phi vec dst exceeds budget");
        if (m->src_is_imm) {
            set_fp_const(c, (int)m->dst, m->imm, m->ty == EIR_T_F32);
        } else {
            if (m->src >= NVEC)
                return fail(c, "phi vec src exceeds budget");
            if (m->src != m->dst)
                fp1(&c->a, FP_D, FP1_FMOV, (int)m->dst, (int)m->src);
        }
    } else {
        int r = int_result_reg(c, m->dst);
        if (c->failed)
            return -1;
        if (m->src_is_imm)
            load_int_imm(c, r, m->imm);
        else if (m->src != m->dst)
            load_int_reg(c, r, m->src);
    }
    return c->failed ? -1 : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int flush_phi(Ctx* c, Mov* mv, unsigned n) {
    int done[33] = { 0 };
    unsigned remaining = n;
    int progress = 1;
    while (remaining && progress) {
        progress = 0;
        for (unsigned k = 0; k < n; k++) {
            if (done[k])
                continue;
            int clash = 0;
            for (unsigned j = 0; j < n && !clash; j++) {
                if (done[j] || j == k)
                    continue;
                if (!mv[j].src_is_imm && mv[j].is_vec == mv[k].is_vec && mv[j].src == mv[k].dst)
                    clash = 1;
            }
            if (clash)
                continue;
            if (emit_phi_move_direct(c, &mv[k]) < 0)
                return -1;
            done[k] = 1;
            remaining--;
            progress = 1;
        }
    }
    if (!remaining)
        return 0;
    // Cycle fallback: all reads to frame slots, then all writes.
    for (unsigned k = 0; k < n; k++) {
        if (done[k])
            continue;
        int32_t slot = PHI_OFF + (int32_t)k * 16;
        if (mv[k].is_v128) {
            if (mv[k].src_is_imm) {
                JV128 v = { mv[k].imm, mv[k].imm_hi };
                store_v128_to_frame(c, v, slot);
            } else {
                if (mv[k].src >= NVEC)
                    return fail(c, "phi vec src exceeds budget");
                str_q_sp(&c->a, (int)mv[k].src, slot);
            }
        } else if (mv[k].is_vec) {
            int sx = S0X;
            if (mv[k].src_is_imm)
                sx = fp_const_reg(c, S0X, mv[k].imm, mv[k].ty == EIR_T_F32);
            else
                load_vec_reg(c, S0X, mv[k].src);
            str_d_sp(&c->a, sx, slot);
        } else {
            if (mv[k].src_is_imm)
                load_int_imm(c, S0G, mv[k].imm);
            else
                load_int_reg(c, S0G, mv[k].src);
            str_x_sp(&c->a, S0G, slot);
        }
        if (c->failed)
            return -1;
    }
    for (unsigned k = 0; k < n; k++) {
        if (done[k])
            continue;
        int32_t slot = PHI_OFF + (int32_t)k * 16;
        if (mv[k].is_v128) {
            if (mv[k].dst >= NVEC)
                return fail(c, "phi vec dst exceeds budget");
            ldr_q_sp(&c->a, (int)mv[k].dst, slot);
        } else if (mv[k].is_vec) {
            if (mv[k].dst >= NVEC)
                return fail(c, "phi vec dst exceeds budget");
            ldr_d_sp(&c->a, (int)mv[k].dst, slot);
        } else {
            ldr_x_sp(&c->a, S0G, slot);
            store_int_reg(c, mv[k].dst, S0G);
            if (c->failed)
                return -1;
        }
    }
    return 0;
}

// ---- Flat-memory address forming ----
// Leaves the effective virtual address (base register plus signed displacement, summed in 64 bits) in a
// register and returns it; the caller indexes [x28 + w<that>, uxtw], and that UXTW is where the sum wraps
// to u32. The address formed is therefore exactly the interpreter's `(uint32_t)(base + disp)`
// (ember_eir_interp.c:1084) — a divergence x64 still has, because it can only narrow the base and folds
// disp32 into a 64-bit sum on top (issue #119, ADR 0006 §3). Two things ride past that wrap rather than
// through it, both bounded: an access folded onto the flat pointer, whose scaled imm12 lands on an
// already-wrapped pointer (mem_ref_fptr documents that residue), and a MEMSET's fill, which walks forward
// from a wrapped start for its whole length (length bound is #130). Only the address scratch registers are
// touched, so a staged store value in S1G survives.
static int mem_addr(Ctx* c, int has_base, unsigned basereg, int64_t disp);

// Where one access lands: either the register-offset form this backend has always used, or an offset off
// the block's flat pointer.
typedef struct {
    int rn;          // base register of the addressing mode
    int rm;          // offset register, or -1 when the scaled immediate applies
    uint32_t scaled; // byte offset / access size, valid when rm < 0
    int64_t off;     // the same offset in bytes
} MemRef;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Does a byte distance encode as the scaled unsigned immediate of an access of this width? Split out
// because it is the whole of the decision to fold or fall back, and the one part of this scheme that can be
// checked exhaustively on a host that cannot run a byte of the output.

static int fptr_off_fits(int64_t d, unsigned nbytes) {
    if (nbytes == 0 || d < 0)
        return 0;
    return (uint64_t)d % nbytes == 0 && (uint64_t)d / nbytes <= 0xfffu;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Answer the access from FPTR when the base register aliases it, and otherwise make it alias by forming the
// pointer here — the first access down an address chain pays one ADD so every later one pays nothing.
//
// What makes this exact is that FPTR is `HB + uxtw(<the same 64-bit sum mem_addr would have computed>)`:
// the wrap the interpreter owes has happened in the pointer itself, so the anchored access matches the
// register-offset form exactly. The distances folded onto later accesses are differences of displacements
// off that one base, required non-negative and inside the scaled imm12, riding on top of the wrapped
// pointer in 64 bits. That leaves the one residue x64 has everywhere: an access at most imm12*size past a
// pointer anchored just under 4 GiB reaches past the window instead of wrapping into it, which the guard
// band faults on (issue #119).

static int mem_ref_fptr(Ctx* c, unsigned basereg, int64_t disp, unsigned nbytes, MemRef* out) {
    if (basereg >= 16 || basereg >= NINT || nbytes == 0)
        return 0;
    int64_t d, anchor = 0;
    if (c->foff[basereg].live) {
        d = c->foff[basereg].off + disp;
        if (!fptr_off_fits(d, nbytes))
            return 0; // checked before anything is emitted, so a miss costs nothing
    } else {
        // Two shapes are worth forming a pointer for, and neither pays for it. The block's latest GEP
        // result has a chain behind it to amortise the ADD over. A base carrying a displacement spends an
        // instruction per access forming base+disp on the register-offset form, so the pointer replaces
        // that arithmetic instead of adding to it. A bare base with no displacement is neither — its
        // accesses already cost nothing but themselves — so it stays on the register-offset form.
        if (disp == 0 && !(c->gep.live && c->gep.dst == basereg))
            return 0;
        // The displacement rides the access when it encodes, and folds into the pointer when it does not.
        // Folding is what lets a base reached at a large constant offset anchor at all: the lifter hands
        // this backend whole flat-memory VAs as displacements, far past any scaled imm12, and only their
        // differences are small.
        d = disp;
        if (!fptr_off_fits(d, nbytes)) {
            anchor = disp;
            d = 0;
        }
        int ar = anchor ? mem_addr(c, 1, basereg, anchor) : (int)basereg;
        if (c->failed)
            return 0;
        add_uxtw(&c->a, FPTR, HB, ar); // add x27, x28, w<base + anchor>, uxtw
        for (unsigned i = 0; i < 16; i++)
            c->foff[i].live = 0; // the previous pointer is gone with its aliases
        c->foff[basereg].live = 1;
        c->foff[basereg].off = -anchor;
    }
    out->rn = FPTR;
    out->rm = -1;
    out->scaled = (uint32_t)((uint64_t)d / nbytes);
    out->off = d;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void mem_ref(Ctx* c, int has_base, unsigned basereg, int64_t disp, unsigned nbytes, MemRef* out) {
    out->rn = HB;
    out->rm = S2G;
    out->scaled = 0;
    out->off = 0;
    if (has_base && basereg != c->base_idx && mem_ref_fptr(c, basereg, disp, nbytes, out))
        return;
    out->rm = mem_addr(c, has_base, basereg, disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// May two 128-bit accesses at `lo` and `hi` off one base become a pair? They must be exactly one access
// apart, the lower one must encode as the signed 16-scaled imm7, and — for a load only — they must not name
// the same register, which LDP leaves CONSTRAINED UNPREDICTABLE (STP with one source twice is well
// defined). Split out for the same reason as fptr_off_fits: exhaustively checkable off-target.

static int q_pair_ok(int L, int64_t lo, int64_t hi, int lo_rt, int hi_rt) {
    if (hi - lo != 16 || lo % 16 != 0)
        return 0;
    if (lo / 16 > 63 || lo / 16 < -64)
        return 0;
    return !L || lo_rt != hi_rt;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Emit one access through whichever addressing mode `mr` selected, fusing it with the access emitted
// immediately before when the two form an LDP/STP.
//
// The fusion is a peephole on the emitted words rather than a lookahead in the decoder, which is what lets
// it see through the address arithmetic EIR puts between two loads: a displacement folded onto the flat
// pointer emits nothing, so the two accesses really are adjacent by the time they get here. Adjacency also
// settles the ordering question — no third instruction to move across, and the two addresses are 16 bytes
// apart on the same base, so they cannot overlap.

static void mem_emit(Ctx* c, int size, int V, int opc, int Rt, const MemRef* mr) {
    if (mr->rm >= 0) {
        c->lastq.live = 0;
        ldst_reg(&c->a, size, V, opc, Rt, mr->rn, mr->rm);
        return;
    }
    int is_q = V && size == 0 && opc >= 2;
    int L = opc & 1; // q-form: opc 3 loads, 2 stores
    if (is_q && c->lastq.live && c->a.len == c->lastq.end && c->lastq.end - 4 >= c->blk_start_len
        && c->lastq.rn == mr->rn && c->lastq.L == L) {
        int64_t lo = c->lastq.off < mr->off ? c->lastq.off : mr->off;
        int64_t hi = c->lastq.off < mr->off ? mr->off : c->lastq.off;
        int lo_rt = c->lastq.off < mr->off ? c->lastq.rt : Rt;
        int hi_rt = c->lastq.off < mr->off ? Rt : c->lastq.rt;
        if (q_pair_ok(L, lo, hi, lo_rt, hi_rt)) {
            c->a.len = c->lastq.end - 4; // drop the access this pair subsumes
            ldstp_q(&c->a, L, lo_rt, hi_rt, mr->rn, (int)(lo / 16));
            c->lastq.live = 0; // a third access must not fuse into the pair
            return;
        }
    }
    ldst_uimm(&c->a, size, V, opc, Rt, mr->rn, mr->scaled);
    c->lastq.live = is_q;
    c->lastq.end = c->a.len;
    c->lastq.L = L;
    c->lastq.rt = Rt;
    c->lastq.rn = mr->rn;
    c->lastq.off = mr->off;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int mem_addr(Ctx* c, int has_base, unsigned basereg, int64_t disp) {
    if (has_base && basereg != c->base_idx) {
        int bp = int_operand(c, basereg, S2G);
        if (c->failed)
            return S2G;
        if (disp == 0)
            return bp;
        uint64_t mag = disp < 0 ? (uint64_t)(-disp) : (uint64_t)disp;
        if (mag <= 0xfff) {
            addsub_imm(&c->a, 1, disp < 0, 0, S2G, bp, (uint32_t)mag, 0);
            return S2G;
        }
        if ((mag & 0xfff) == 0 && (mag >> 12) <= 0xfff) {
            addsub_imm(&c->a, 1, disp < 0, 0, S2G, bp, (uint32_t)(mag >> 12), 1);
            return S2G;
        }
        int dr = int_const_reg(c, S3G, (uint64_t)disp);
        addsub_reg(&c->a, 1, 0, 0, S2G, bp, dr, 0, 0);
        return S2G;
    }
    // No base (or the pinned base, which reads 0): the displacement IS the VA. Cached, this returns the
    // resident register and the access costs nothing but its own load/store — callers only read what they
    // get back.
    return int_const_reg(c, S2G, (uint64_t)(uint32_t)(uint64_t)disp);
}
// ---- FMT_VAL: packed 128-bit vector value ops ----
typedef struct {
    int is_imm;
    unsigned reg;
    JV128 vimm;
} VecSrc;

// Packed fcmp plan: `op` 0=fcmeq 1=fcmgt 2=fcmge, optionally OR-ed with a second compare and/or
// bitwise-inverted. NEON has no unordered predicates, so every U* predicate is the negation of its ordered
// complement.
typedef struct {
    int op1, swap1;
    int op2, swap2, has2;
    int neg;
    int constval;
} VFcmpPlan;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vfcmp_plan(uint8_t pred, VFcmpPlan* p) {
    memset(p, 0, sizeof(*p));
    p->constval = -1;
    switch (pred) {
        case EIR_FCMP_OEQ:
            p->op1 = 0;
            break;
        case EIR_FCMP_OGT:
            p->op1 = 1;
            break;
        case EIR_FCMP_OGE:
            p->op1 = 2;
            break;
        case EIR_FCMP_OLT:
            p->op1 = 1;
            p->swap1 = 1;
            break;
        case EIR_FCMP_OLE:
            p->op1 = 2;
            p->swap1 = 1;
            break;
        case EIR_FCMP_ONE: // a > b OR a < b
            p->op1 = 1;
            p->op2 = 1;
            p->swap2 = 1;
            p->has2 = 1;
            break;
        case EIR_FCMP_ORD: // a >= b OR a < b
            p->op1 = 2;
            p->op2 = 1;
            p->swap2 = 1;
            p->has2 = 1;
            break;
        case EIR_FCMP_UNO:
            p->op1 = 2;
            p->op2 = 1;
            p->swap2 = 1;
            p->has2 = 1;
            p->neg = 1;
            break;
        case EIR_FCMP_UEQ:
            p->op1 = 1;
            p->op2 = 1;
            p->swap2 = 1;
            p->has2 = 1;
            p->neg = 1;
            break;
        case EIR_FCMP_UNE:
            p->op1 = 0;
            p->neg = 1;
            break;
        case EIR_FCMP_UGT:
            p->op1 = 2;
            p->swap1 = 1;
            p->neg = 1;
            break;
        case EIR_FCMP_UGE:
            p->op1 = 1;
            p->swap1 = 1;
            p->neg = 1;
            break;
        case EIR_FCMP_ULT:
            p->op1 = 2;
            p->neg = 1;
            break;
        case EIR_FCMP_ULE:
            p->op1 = 1;
            p->neg = 1;
            break;
        case EIR_FCMP_FALSE:
            p->constval = 0;
            break;
        case EIR_FCMP_TRUE:
            p->constval = 1;
            break;
        default:
            p->op1 = 0;
            break;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vfcmp_emit(Asm* a, int which, int Q, int dbl, int Rd, int Rn, int Rm) {
    if (which == 0)
        vfcmeq(a, Q, dbl, Rd, Rn, Rm);
    else if (which == 1)
        vfcmgt(a, Q, dbl, Rd, Rn, Rm);
    else
        vfcmge(a, Q, dbl, Rd, Rn, Rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_vec_val(Ctx* c, EirOp op, EirType rty, EirType aux, unsigned dst, VecSrc* src, unsigned nsrc) {
    EirType elem = eir_vec_elem(rty);
    unsigned ebits = type_bits(elem);
    if (dst >= NVEC)
        return fail(c, "EIR vector dst register over budget");
    for (unsigned k = 0; k < nsrc; k++)
        if (!src[k].is_imm && src[k].reg >= NVEC)
            return fail(c, "EIR VEC register index exceeds the a64 backend budget");
    int Q = (eir_vec_bits(rty) == 128); // v2f32 is the half-register form
    int dbl = (ebits == 64);
    int dx = (int)dst;

    switch (op) {
        case EIR_OP_FADD:
        case EIR_OP_FSUB:
        case EIR_OP_FMUL:
        case EIR_OP_FDIV:
        case EIR_OP_FMIN:
        case EIR_OP_FMAX: {
            if (nsrc < 2)
                return fail(c, "EIR packed float op with too few operands");
            int ar = src[0].is_imm ? S0X : (int)src[0].reg;
            int br = src[1].is_imm ? S1X : (int)src[1].reg;
            if (src[0].is_imm)
                set_vec_const(c, S0X, src[0].vimm);
            if (src[1].is_imm)
                set_vec_const(c, S1X, src[1].vimm);
            if (op == EIR_OP_FMIN || op == EIR_OP_FMAX) {
                // x86 MINPD/MAXPD semantics: an unordered or equal lane yields the SECOND operand, which
                // NEON's FMIN/FMAX do not do (they propagate NaN and are commutative on equal). Build the
                // mask with FCMGT — false on unordered and on equal — and blend.
                int m = (dx != ar && dx != br) ? dx : VC0;
                if (op == EIR_OP_FMIN)
                    vfcmgt(&c->a, Q, dbl, m, br, ar); // a < b
                else
                    vfcmgt(&c->a, Q, dbl, m, ar, br); // a > b
                emit_blend(c, Q, dx, m, ar, br);
                break;
            }
            if (op == EIR_OP_FADD)
                vfadd(&c->a, Q, dbl, dx, ar, br);
            else if (op == EIR_OP_FSUB)
                vfsub(&c->a, Q, dbl, dx, ar, br);
            else if (op == EIR_OP_FMUL)
                vfmul(&c->a, Q, dbl, dx, ar, br);
            else
                vfdiv(&c->a, Q, dbl, dx, ar, br);
            break;
        }
        case EIR_OP_FNEG: {
            int ar = src[0].is_imm ? S0X : (int)src[0].reg;
            if (src[0].is_imm)
                set_vec_const(c, S0X, src[0].vimm);
            simd2(&c->a, Q, 1, 2 | dbl, 0x0F, dx, ar); // fneg
            break;
        }
        case EIR_OP_FPTRUNC: {
            if (aux != EIR_T_V2F64 || rty != EIR_T_V2F32)
                return fail(c, "EIR packed fptrunc with unexpected types");
            int ar = src[0].is_imm ? S0X : (int)src[0].reg;
            if (src[0].is_imm)
                set_vec_const(c, S0X, src[0].vimm);
            simd2(&c->a, 0, 0, 1, 0x16, dx, ar); // fcvtn Vd.2s, Vn.2d (zeroes hi)
            break;
        }
        case EIR_OP_FPEXT: {
            if (aux != EIR_T_V2F32 || rty != EIR_T_V2F64)
                return fail(c, "EIR packed fpext with unexpected types");
            int ar = src[0].is_imm ? vec_const_reg(c, S0X, src[0].vimm) : (int)src[0].reg;
            simd2(&c->a, 0, 0, 1, 0x17, dx, ar); // fcvtl Vd.2d, Vn.2s
            break;
        }
        case EIR_OP_AND:
        case EIR_OP_OR:
        case EIR_OP_XOR: {
            if (nsrc < 2)
                return fail(c, "EIR packed logic op with too few operands");
            int ar = src[0].is_imm ? vec_const_reg(c, S0X, src[0].vimm) : (int)src[0].reg;
            int br = src[1].is_imm ? vec_const_reg(c, S1X, src[1].vimm) : (int)src[1].reg;
            if (op == EIR_OP_AND)
                vand(&c->a, Q, dx, ar, br);
            else if (op == EIR_OP_OR)
                vorr(&c->a, Q, dx, ar, br);
            else
                veor(&c->a, Q, dx, ar, br);
            break;
        }
        case EIR_OP_SELECT: {
            // Per-lane blend: BSL is exactly (mask & a) | (~mask & b), the SSE2 andps/andnps/orps triple
            // the interpreter mirrors bit-for-bit. mask=src0, a=src1, b=src2.
            if (nsrc < 3)
                return fail(c, "EIR packed select with too few operands");
            int ar = src[1].is_imm ? vec_const_reg(c, S0X, src[1].vimm) : (int)src[1].reg;
            int br = src[2].is_imm ? vec_const_reg(c, S1X, src[2].vimm) : (int)src[2].reg;
            int m = (dx != ar && dx != br) ? dx : VC0;
            load_vec128(c, m, src[0].is_imm, src[0].is_imm ? 0 : src[0].reg, src[0].vimm);
            emit_blend(c, Q, dx, m, ar, br);
            break;
        }
        case EIR_OP_BITCAST: {
            load_vec128(c, dx, src[0].is_imm, src[0].is_imm ? 0 : src[0].reg, src[0].vimm);
            break;
        }
        case EIR_OP_SEXT:
        case EIR_OP_ZEXT: {
            // In-corpus this is always the identity mask broadening (map_type already carries <N x i1>
            // masks at the destination lane width); a genuine lane-width change is a hard error until a bin
            // needs it.
            unsigned src_ebits = type_bits(eir_vec_elem(aux));
            if (src_ebits != ebits)
                return fail(c, "EIR packed sext/zext with lane-width change not supported by a64 backend");
            load_vec128(c, dx, src[0].is_imm, src[0].is_imm ? 0 : src[0].reg, src[0].vimm);
            break;
        }
        default:
            return fail(c, "unhandled EIR packed vector value op in a64 backend");
    }
    return c->failed ? -1 : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Map a runtime callee onto a hardware rounding instruction, or -1 if it is not one. floor/ceil/trunc pick
// an explicit mode; nearbyint/rint round per FPCR (default RNE — the same fenv the interpreter's libm call
// rounds under, and EIR has no op that changes the mode). Returns the scalar fp1 opcode and fills the NEON
// (U, size-high-bit, opcode) triple for the packed form.

static int round_op_for_callee(uint8_t callee, int* vU, int* vsize_hi, int* vopc) {
    switch (callee) {
        case EIR_CALL_FLOOR:
            *vU = 0;
            *vsize_hi = 0;
            *vopc = 0x19;
            return FP1_FRINTM;
        case EIR_CALL_CEIL:
            *vU = 0;
            *vsize_hi = 2;
            *vopc = 0x18;
            return FP1_FRINTP;
        case EIR_CALL_TRUNC:
            *vU = 0;
            *vsize_hi = 2;
            *vopc = 0x19;
            return FP1_FRINTZ;
        case EIR_CALL_NEARBYINT:
        case EIR_CALL_RINT:
            *vU = 1;
            *vsize_hi = 2;
            *vopc = 0x19;
            return FP1_FRINTI;
        default:
            return -1;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// x86 cvttsd2si semantics for a double already in S0X: NaN or an out-of-range input yields the integer
// indefinite (0x80000000 / 0x8000000000000000), which the interpreter's fptosi_x86 reproduces and the x64
// backend gets from hardware. AArch64's FCVTZS saturates towards the nearest representable integer instead,
// so the range test has to be explicit.

static void emit_fp_to_int_x86(Ctx* c, int wide, int r) {
    JV128 lo = { 0, 0 }, hi = { 0, 0 };
    double dlo = wide ? -9223372036854775808.0 : -2147483648.0;
    double dhi = wide ? 9223372036854775808.0 : 2147483648.0;
    memcpy(&lo.lo, &dlo, 8);
    memcpy(&hi.lo, &dhi, 8);
    fcmp_rr(&c->a, FP_D, S0X, fp_const_reg(c, S1X, lo.lo, 0));
    cset(&c->a, S0G, CC_GE); // ordered && x >= lo (false on NaN)
    fcmp_rr(&c->a, FP_D, S0X, fp_const_reg(c, S1X, hi.lo, 0));
    cset(&c->a, S1G, CC_MI); // ordered && x <  hi (false on NaN)
    // ANDS, so "in range" is readable straight off NZCV; neither FCVTZS nor the MOVZ/MOVK sequence below
    // writes flags, so no separate cmp is needed.
    logic_reg(&c->a, 1, 3, S0G, S0G, S1G);
    fpint(&c->a, wide, FP_D, 3, 0, r, S0X); // fcvtzs W|X r, d16
    mov_ri(&c->a, S1G, wide ? 0x8000000000000000ull : 0x80000000ull);
    csel(&c->a, 1, r, r, S1G, CC_NE, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Put an EIR 0/1 boolean's truth into NZCV so a csel or b.cond can test it with NE. This is the fallback
// path: when the compare that produced the boolean is still the last thing emitted it already owns NZCV and
// its own condition is used instead (see nzcv_reg). Shared by select and br_cond so the two cannot drift.

static void materialize_bool_nzcv(Ctx* c, int scratch, int is_imm, uint64_t imm, unsigned reg) {
    int p = scratch;
    if (is_imm)
        load_int_imm(c, scratch, imm);
    else
        p = int_operand(c, reg, scratch);
    if (c->failed)
        return;
    ubfx_w(&c->a, scratch, p, 1);                  // cond & 1
    addsub_imm(&c->a, 1, 1, 1, ZR, scratch, 0, 0); // cmp cond, #0
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Full lowering of one instruction.

static int lower_one(Ctx* c, Cur* co, Cur* cr, Cur* ci, int emit, uint32_t blk, int* is_term) {
    *is_term = 0;

    // Take the carried compare and clear it in the same breath, so only this op can fuse it and only an op
    // a compare emitted immediately before ever sees one.
    int fuse_reg = -1, fuse_cc = -1;
    if (emit) {
        fuse_reg = c->nzcv_reg;
        fuse_cc = c->nzcv_cc;
        c->nzcv_reg = -1;
    }

    uint8_t opb = cur_u8(co);
    if (opb >= EIR_OP_COUNT)
        return fail(c, "unknown EIR opcode");
    EirOp op = (EirOp)opb;

    // A phi-move run is handled specially so it can be batched as a parallel copy.
    if (op == EIR_OP_MOV || op == EIR_OP_MOV_IMM) {
        Mov mv[33];
        unsigned n = 0;
        for (;;) {
            if (n >= 32)
                return fail(c, "phi-move run exceeds 32");
            if (op == EIR_OP_MOV) {
                EirType ty = (EirType)(cur_u8(co) & 0xf);
                unsigned rs[2];
                read_regs(cr, 2, rs);
                mv[n].is_vec = eir_type_class(ty) == EIR_RC_VEC;
                mv[n].is_v128 = eir_type_is_vec(ty);
                mv[n].dst = rs[0];
                mv[n].src_is_imm = 0;
                mv[n].src = rs[1];
                mv[n].imm_hi = 0;
                mv[n].ty = ty;
            } else {
                uint8_t types = cur_u8(co);
                EirType ty = (EirType)(types & 0xf);
                EirType aux = (EirType)(types >> 4);
                unsigned rs[1];
                read_regs(cr, 1, rs);
                uint64_t bits, hi = 0;
                if (eir_type_is_vec(aux)) {
                    JV128 v = jit_imm_v128(c, ci);
                    bits = v.lo;
                    hi = v.hi;
                } else if (aux == EIR_T_F32) {
                    uint64_t idx = cur_uleb(ci);
                    if (idx >= c->m->f32_count)
                        return fail(c, "mov_imm f32 pool index out of range");
                    float f = c->m->f32_pool[idx];
                    uint32_t lo;
                    memcpy(&lo, &f, 4);
                    bits = lo;
                } else if (aux == EIR_T_F64) {
                    uint64_t idx = cur_uleb(ci);
                    if (idx >= c->m->f64_count)
                        return fail(c, "mov_imm f64 pool index out of range");
                    memcpy(&bits, &c->m->f64_pool[idx], 8);
                } else {
                    int64_t s = cur_sleb(ci);
                    bits = (uint64_t)s & width_mask(type_bits(ty));
                }
                mv[n].is_vec = eir_type_class(ty) == EIR_RC_VEC;
                mv[n].is_v128 = eir_type_is_vec(ty);
                mv[n].dst = rs[0];
                mv[n].src_is_imm = 1;
                mv[n].imm = bits;
                mv[n].imm_hi = hi;
                mv[n].ty = ty;
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR mov ran past stream end");
            n++;
            if (co->p >= co->end)
                break;
            uint8_t nx = *co->p;
            if (nx != EIR_OP_MOV && nx != EIR_OP_MOV_IMM)
                break;
            co->p++;
            op = (EirOp)nx;
        }
        if (emit && flush_phi(c, mv, n) < 0)
            return -1;
        return 0;
    }

    EirFmt fmt = eir_op_fmt(op);

    switch (fmt) {
        case EIR_FMT_VAL: {
            uint8_t types = cur_u8(co);
            EirType rty = (EirType)(types & 0xf);
            EirType aux = (EirType)(types >> 4);
            uint8_t nsrcf = cur_u8(co);
            unsigned nsrc = nsrcf & EIR_VAL_NSRC_MASK;
            uint8_t immmask = (nsrcf & EIR_VAL_HAS_IMM) ? cur_u8(co) : 0;
            unsigned nimm = popcount8(immmask);
            unsigned nreg = 1 + (nsrc - nimm);
            unsigned rs[16];
            read_regs(cr, nreg, rs);

            if (eir_type_is_vec(rty)) {
                VecSrc vsrc[16];
                unsigned reg_iv = 1;
                for (unsigned k = 0; k < nsrc; k++) {
                    if ((immmask >> k) & 1u) {
                        vsrc[k].is_imm = 1;
                        vsrc[k].vimm = jit_imm_v128(c, ci);
                    } else {
                        vsrc[k].is_imm = 0;
                        vsrc[k].reg = rs[reg_iv++];
                    }
                }
                if (co->overrun || cr->overrun || ci->overrun)
                    return fail(c, "EIR vector value op ran past stream end");
                if (!emit)
                    return 0;
                return lower_vec_val(c, op, rty, aux, rs[0], vsrc, nsrc);
            }
            if (eir_type_is_vec(aux) && op != EIR_OP_BITCAST)
                return fail(c, "EIR scalar op with vector operand type not supported");

            struct {
                int is_imm;
                unsigned reg;
                uint64_t ival;
                uint64_t fbits;
                int is_base;
            } src[16];
            unsigned reg_i = 1;
            for (unsigned k = 0; k < nsrc; k++) {
                int is_imm = (immmask >> k) & 1u;
                src[k].is_imm = is_imm;
                src[k].is_base = 0;
                src[k].reg = 0;
                src[k].ival = 0;
                src[k].fbits = 0;
                if (is_imm) {
                    if (aux == EIR_T_F32 || aux == EIR_T_F64) {
                        uint64_t idx = cur_uleb(ci);
                        if (aux == EIR_T_F32) {
                            if (idx >= c->m->f32_count)
                                return fail(c, "f32 pool index out of range");
                            float f = c->m->f32_pool[idx];
                            uint32_t lo;
                            memcpy(&lo, &f, 4);
                            src[k].fbits = lo;
                            src[k].ival = lo;
                        } else {
                            if (idx >= c->m->f64_count)
                                return fail(c, "f64 pool index out of range");
                            memcpy(&src[k].fbits, &c->m->f64_pool[idx], 8);
                            src[k].ival = src[k].fbits;
                        }
                    } else {
                        int64_t s = cur_sleb(ci);
                        src[k].ival = (uint64_t)s;
                    }
                } else {
                    unsigned r = rs[reg_i++];
                    src[k].reg = r;
                    if (r == c->base_idx)
                        src[k].is_base = 1;
                }
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR value op ran past stream end");
            if (!emit)
                return 0;

            unsigned dst = rs[0];
            unsigned wbits = type_bits(rty);
            int rvec = eir_type_class(rty) == EIR_RC_VEC;
            if (rvec && dst >= NVEC)
                return fail(c, "EIR value dst vec register over budget");

            // --- integer binary ops ---
            if (op == EIR_OP_ADD || op == EIR_OP_SUB || op == EIR_OP_MUL || op == EIR_OP_AND || op == EIR_OP_OR
                || op == EIR_OP_XOR) {
                int r = int_result_reg(c, dst);
                if (c->failed)
                    return -1;
                int sf = (wbits > 32);
                int ap;
                if (src[0].is_imm) {
                    load_int_imm(c, S0G, src[0].ival);
                    ap = S0G;
                } else {
                    ap = int_operand(c, src[0].reg, S0G);
                }
                // ADD/SUB fold a small immediate; the logical and multiply forms always take a register (no
                // bitmask-immediate encoder here).
                if (src[1].is_imm && (op == EIR_OP_ADD || op == EIR_OP_SUB)) {
                    int64_t v = (int64_t)src[1].ival;
                    int neg = (op == EIR_OP_SUB);
                    if (v < 0) {
                        v = -v;
                        neg = !neg;
                    }
                    if ((uint64_t)v <= 0xfff) {
                        addsub_imm(&c->a, sf, neg, 0, r, ap, (uint32_t)v, 0);
                        if (wbits < 32)
                            mask_reg(c, r, wbits);
                        return 0;
                    }
                }
                // MUL by a constant: strength-reduce the shapes an array stride actually takes.
                // `mov x17,#48; mul w7,w6,w17` on the oidos address chain becomes
                // `add w7,w6,w6,lsl #1; lsl w7,w7,#4` — same instruction count, a third of the latency, and
                // no scratch register. ADD-with-shifted-ZR *is* LSL, so this needs no new encoder.
                if (op == EIR_OP_MUL && src[1].is_imm && !src[0].is_imm) {
                    uint64_t v = src[1].ival;
                    if (!sf)
                        v &= 0xffffffffu;
                    unsigned lim = sf ? 64 : 32;
                    unsigned s = 0;
                    while (v && !(v & 1)) {
                        v >>= 1;
                        s++;
                    }
                    // v is now odd: 1 for a pure power of two, 2^e+1 otherwise.
                    unsigned e = 0;
                    if (v > 1) {
                        uint64_t t = v - 1;
                        while (t && !(t & 1)) {
                            t >>= 1;
                            e++;
                        }
                        if (t != 1)
                            e = 0; // not 2^e+1 — fall through to MUL
                    }
                    if (src[1].ival != 0 && s < lim && (v == 1 || e) && e < lim) {
                        if (e)
                            addsub_reg(&c->a, sf, 0, 0, r, ap, ap, 0, (int)e);
                        if (s)
                            addsub_reg(&c->a, sf, 0, 0, r, ZR, e ? r : ap, 0, (int)s);
                        else if (!e)
                            mov_rr(&c->a, sf, r, ap);
                        if (wbits < 32)
                            mask_reg(c, r, wbits);
                        return 0;
                    }
                }
                int bp;
                if (src[1].is_imm) {
                    load_int_imm(c, S1G, src[1].ival);
                    bp = S1G;
                } else {
                    bp = int_operand(c, src[1].reg, S1G);
                }
                if (c->failed)
                    return -1;
                switch (op) {
                    case EIR_OP_ADD:
                        addsub_reg(&c->a, sf, 0, 0, r, ap, bp, 0, 0);
                        break;
                    case EIR_OP_SUB:
                        addsub_reg(&c->a, sf, 1, 0, r, ap, bp, 0, 0);
                        break;
                    case EIR_OP_MUL:
                        madd(&c->a, sf, r, ap, bp, ZR, 0);
                        break;
                    case EIR_OP_AND:
                        logic_reg(&c->a, sf, 0, r, ap, bp);
                        break;
                    case EIR_OP_OR:
                        logic_reg(&c->a, sf, 1, r, ap, bp);
                        break;
                    default:
                        logic_reg(&c->a, sf, 2, r, ap, bp);
                        break;
                }
                if (wbits < 32)
                    mask_reg(c, r, wbits);
                return 0;
            }

            // --- shifts ---
            if (op == EIR_OP_SHL || op == EIR_OP_LSHR || op == EIR_OP_ASHR) {
                int r = int_result_reg(c, dst);
                if (c->failed)
                    return -1;
                // Read the count first: the value staging below writes S0G.
                int cnt = -1;
                if (!src[1].is_imm)
                    cnt = int_operand(c, src[1].reg, S1G);
                // Build the value in the destination unless that would clobber the count register before
                // the shift reads it. Staging in S0G otherwise costs a copy in and a copy back out.
                int w = (r == cnt) ? S0G : r;
                if (src[0].is_imm)
                    load_int_imm(c, w, op == EIR_OP_LSHR ? (src[0].ival & width_mask(wbits)) : src[0].ival);
                else
                    load_int_reg(c, w, src[0].reg);
                if (c->failed)
                    return -1;
                if (op == EIR_OP_LSHR)
                    zext_reg(c, w, wbits);
                else if (op == EIR_OP_ASHR)
                    sext_reg(c, w, wbits);
                // The 64-bit shift masks its count to 63, matching the interpreter's `count & 63` on the
                // extended value.
                if (src[1].is_imm) {
                    unsigned s = (unsigned)(src[1].ival & 63);
                    if (s) {
                        if (op == EIR_OP_SHL)
                            lsl_imm(&c->a, w, w, s);
                        else if (op == EIR_OP_LSHR)
                            lsr_imm(&c->a, w, w, s);
                        else
                            asr_imm(&c->a, w, w, s);
                    }
                } else {
                    shiftv(&c->a, 1, w, w, cnt, op == EIR_OP_SHL ? 0 : (op == EIR_OP_LSHR ? 1 : 2));
                }
                // A value already zero-extended to wbits cannot gain bits above wbits under a right shift —
                // the trailing mask is dead there.
                if (op != EIR_OP_LSHR)
                    mask_reg(c, w, wbits);
                mov_rr(&c->a, 1, r, w); // elided when w == r
                return 0;
            }

            // --- funnel shifts (llvm.fshl/fshr; kklangzeug's rol/ror) ---
            if (op == EIR_OP_FSHL || op == EIR_OP_FSHR) {
                unsigned w = wbits ? wbits : 1;
                if (nsrc < 3)
                    return fail(c, "EIR funnel shift with too few operands");
                int primary = (op == EIR_OP_FSHL) ? 0 : 1;
                int other = 1 - primary;
                if (src[other].is_imm)
                    load_int_imm(c, S1G, src[other].ival);
                else
                    load_int_reg(c, S1G, src[other].reg);
                zext_reg(c, S1G, w);
                if (src[primary].is_imm)
                    load_int_imm(c, S0G, src[primary].ival);
                else
                    load_int_reg(c, S0G, src[primary].reg);
                zext_reg(c, S0G, w);
                if (src[2].is_imm)
                    load_int_imm(c, S3G, src[2].ival);
                else
                    load_int_reg(c, S3G, src[2].reg);
                if (c->failed)
                    return -1;
                // s = src2 mod w; w is a power of two, so that is an AND.
                mov_ri(&c->a, S2G, (uint64_t)(w - 1));
                logic_reg(&c->a, 1, 0, S3G, S3G, S2G); // and s, s, w-1
                size_t skip = hole(&c->a);             // cbz s, Lzero
                if (op == EIR_OP_FSHL)
                    shiftv(&c->a, 1, S0G, S0G, S3G, 0); // lsl a, a, s
                else
                    shiftv(&c->a, 1, S0G, S0G, S3G, 1); // lsr b, b, s
                mov_ri(&c->a, S2G, (uint64_t)w);
                addsub_reg(&c->a, 1, 1, 0, S3G, S2G, S3G, 0, 0); // s = w - s
                shiftv(&c->a, 1, S1G, S1G, S3G, op == EIR_OP_FSHL ? 1 : 0);
                logic_reg(&c->a, 1, 1, S0G, S0G, S1G); // orr
                patch_cbz(&c->a, skip, 1, 0, S3G);
                // s == 0 falls through with S0G == the primary operand — exactly the fshl->a / fshr->b
                // zero-shift semantics.
                mask_reg(c, S0G, wbits);
                store_int_reg(c, dst, S0G);
                return 0;
            }

            // --- integer divide / remainder (zero divisor -> 0) ---
            if (op == EIR_OP_UDIV || op == EIR_OP_SDIV || op == EIR_OP_UREM || op == EIR_OP_SREM) {
                int sgn = (op == EIR_OP_SDIV || op == EIR_OP_SREM);
                int want_rem = (op == EIR_OP_UREM || op == EIR_OP_SREM);
                if (src[0].is_imm)
                    load_int_imm(c, S0G, src[0].ival);
                else
                    load_int_reg(c, S0G, src[0].reg);
                if (sgn)
                    sext_reg(c, S0G, wbits);
                else
                    zext_reg(c, S0G, wbits);
                if (src[1].is_imm)
                    load_int_imm(c, S1G, src[1].ival);
                else
                    load_int_reg(c, S1G, src[1].reg);
                if (sgn)
                    sext_reg(c, S1G, wbits);
                else
                    zext_reg(c, S1G, wbits);
                if (c->failed)
                    return -1;
                divr(&c->a, 1, S2G, S0G, S1G, sgn); // 0 for a zero divisor
                if (want_rem) {
                    madd(&c->a, 1, S0G, S2G, S1G, S0G, 1); // msub: a - (a/b)*b
                    addsub_imm(&c->a, 1, 1, 1, ZR, S1G, 0, 0);
                    csel(&c->a, 1, S0G, ZR, S0G, CC_EQ, 0); // b == 0 -> 0
                } else {
                    mov_rr(&c->a, 1, S0G, S2G);
                }
                mask_reg(c, S0G, wbits);
                store_int_reg(c, dst, S0G);
                return 0;
            }

            // --- float arithmetic ---
            if (op == EIR_OP_FADD || op == EIR_OP_FSUB || op == EIR_OP_FMUL || op == EIR_OP_FDIV || op == EIR_OP_FMIN
                || op == EIR_OP_FMAX) {
                int is32 = (rty == EIR_T_F32);
                int type = is32 ? FP_S : FP_D;
                if (nsrc < 2)
                    return fail(c, "EIR float binary op with too few operands");
                if ((!src[0].is_imm && src[0].reg >= NVEC) || (!src[1].is_imm && src[1].reg >= NVEC))
                    return fail(c, "EIR VEC register index exceeds the a64 backend budget");
                int ar = (int)src[0].reg, br = (int)src[1].reg;
                if (src[0].is_imm)
                    ar = fp_const_reg(c, S0X, src[0].fbits, is32);
                if (src[1].is_imm)
                    br = fp_const_reg(c, S1X, src[1].fbits, is32);
                if (op == EIR_OP_FMIN || op == EIR_OP_FMAX) {
                    // x86 MINSD/MAXSD: the SECOND operand wins an unordered or equal compare. MI and GT are
                    // both false in those cases, so the fcsel picks b — NEON's FMIN/FMAX would not.
                    fcmp_rr(&c->a, type, ar, br);
                    fcsel(&c->a, type, (int)dst, ar, br, op == EIR_OP_FMIN ? CC_MI : CC_GT);
                    return 0;
                }
                int opcode = (op == EIR_OP_FADD)   ? FP2_FADD
                             : (op == EIR_OP_FSUB) ? FP2_FSUB
                             : (op == EIR_OP_FMUL) ? FP2_FMUL
                                                   : FP2_FDIV;
                fp2(&c->a, type, opcode, (int)dst, ar, br);
                return 0;
            }
            if (op == EIR_OP_FNEG) {
                int is32 = (rty == EIR_T_F32);
                uint64_t sign = is32 ? 0x80000000ull : 0x8000000000000000ull;
                if (src[0].is_imm) {
                    set_fp_const(c, (int)dst, src[0].fbits ^ sign, is32);
                    return 0;
                }
                if (src[0].reg >= NVEC)
                    return fail(c, "EIR VEC register index exceeds the a64 backend budget");
                fp1(&c->a, is32 ? FP_S : FP_D, FP1_FNEG, (int)dst, (int)src[0].reg);
                return 0;
            }

            // --- select ---
            if (op == EIR_OP_SELECT) {
                if (nsrc < 3)
                    return fail(c, "EIR select with too few operands");
                // The compare that produced this boolean may still own NZCV, in which case its own
                // condition selects directly and the trip out to a GPR and back — the part of this on the
                // critical path — disappears. Nothing below writes NZCV, so the test can stay this far from
                // the fcsel/csel that reads it.
                int scc = CC_NE;
                if (!src[0].is_imm && (int)src[0].reg == fuse_reg) {
                    scc = fuse_cc;
                } else {
                    materialize_bool_nzcv(c, S1G, src[0].is_imm, src[0].ival, src[0].reg);
                    if (c->failed)
                        return -1;
                }
                if (rvec) {
                    int is32 = (rty == EIR_T_F32);
                    int tr = (int)src[1].reg, fr = (int)src[2].reg;
                    if ((!src[1].is_imm && src[1].reg >= NVEC) || (!src[2].is_imm && src[2].reg >= NVEC))
                        return fail(c, "EIR VEC register index exceeds the a64 backend budget");
                    // The pooled constant loads below do not touch NZCV.
                    if (src[1].is_imm)
                        tr = fp_const_reg(c, S0X, src[1].fbits, is32);
                    if (src[2].is_imm)
                        fr = fp_const_reg(c, S1X, src[2].fbits, is32);
                    fcsel(&c->a, is32 ? FP_S : FP_D, (int)dst, tr, fr, scc);
                } else {
                    int tr, fr;
                    if (src[1].is_imm) {
                        load_int_imm(c, S0G, src[1].ival & width_mask(wbits));
                        tr = S0G;
                    } else {
                        tr = int_operand(c, src[1].reg, S0G);
                    }
                    if (src[2].is_imm) {
                        load_int_imm(c, S2G, src[2].ival & width_mask(wbits));
                        fr = S2G;
                    } else {
                        fr = int_operand(c, src[2].reg, S2G);
                    }
                    if (c->failed)
                        return -1;
                    int r = int_result_reg(c, dst);
                    if (c->failed)
                        return -1;
                    csel(&c->a, 1, r, tr, fr, scc, 0);
                    if (wbits < 32)
                        mask_reg(c, r, wbits);
                }
                return 0;
            }

            // --- casts / conversions ---
            switch (op) {
                case EIR_OP_SEXT: {
                    int r = int_result_reg(c, dst);
                    if (c->failed)
                        return -1;
                    load_int_reg(c, r, src[0].reg);
                    sext_reg(c, r, type_bits(aux));
                    mask_reg(c, r, wbits);
                    return 0;
                }
                case EIR_OP_ZEXT: {
                    int r = int_result_reg(c, dst);
                    if (c->failed)
                        return -1;
                    load_int_reg(c, r, src[0].reg);
                    zext_reg(c, r, type_bits(aux));
                    return 0;
                }
                case EIR_OP_TRUNC:
                case EIR_OP_PTRTOINT:
                case EIR_OP_INTTOPTR:
                case EIR_OP_FREEZE: {
                    if (op == EIR_OP_FREEZE && rvec) {
                        if (src[0].is_imm) {
                            set_fp_const(c, (int)dst, src[0].fbits, rty == EIR_T_F32);
                        } else {
                            if (src[0].reg >= NVEC)
                                return fail(c, "EIR VEC register index exceeds the a64 backend budget");
                            if (src[0].reg != dst)
                                fp1(&c->a, FP_D, FP1_FMOV, (int)dst, (int)src[0].reg);
                        }
                        return 0;
                    }
                    int r = int_result_reg(c, dst);
                    if (c->failed)
                        return -1;
                    if (src[0].is_imm)
                        load_int_imm(c, r, src[0].ival & width_mask(wbits));
                    else {
                        load_int_reg(c, r, src[0].reg);
                        mask_reg(c, r, wbits);
                    }
                    return 0;
                }
                case EIR_OP_FPEXT: {
                    int sx = (int)src[0].reg;
                    if (src[0].is_imm) {
                        sx = fp_const_reg(c, S0X, src[0].fbits, 1);
                    } else if (src[0].reg >= NVEC) {
                        return fail(c, "EIR VEC register index exceeds the a64 backend budget");
                    }
                    fp1(&c->a, FP_S, FP1_FCVT_D, (int)dst, sx); // fcvt Dd, Sn
                    return 0;
                }
                case EIR_OP_FPTRUNC: {
                    int sx = (int)src[0].reg;
                    if (src[0].is_imm) {
                        sx = fp_const_reg(c, S0X, src[0].fbits, 0);
                    } else if (src[0].reg >= NVEC) {
                        return fail(c, "EIR VEC register index exceeds the a64 backend budget");
                    }
                    fp1(&c->a, FP_D, FP1_FCVT_S, (int)dst, sx); // fcvt Sd, Dn
                    return 0;
                }
                case EIR_OP_SITOFP:
                case EIR_OP_UITOFP: {
                    unsigned abits = type_bits(aux);
                    load_int_reg(c, S0G, src[0].reg);
                    if (c->failed)
                        return -1;
                    if (op == EIR_OP_SITOFP)
                        sext_reg(c, S0G, abits);
                    else
                        zext_reg(c, S0G, abits);
                    // scvtf/ucvtf from the full 64-bit value, then narrow — the interpreter converts
                    // (double)sext/zext, same order.
                    fpint(&c->a, 1, FP_D, 0, op == EIR_OP_SITOFP ? 2 : 3, (int)dst, S0G);
                    if (rty == EIR_T_F32)
                        fp1(&c->a, FP_D, FP1_FCVT_S, (int)dst, (int)dst);
                    return 0;
                }
                case EIR_OP_FPTOSI:
                case EIR_OP_FPTOUI: {
                    int is32 = (aux == EIR_T_F32);
                    if (src[0].is_imm) {
                        set_fp_const(c, S0X, src[0].fbits, is32);
                    } else {
                        if (src[0].reg >= NVEC)
                            return fail(c, "EIR VEC register index exceeds the a64 backend budget");
                        if (is32)
                            fp1(&c->a, FP_S, FP1_FCVT_D, S0X, (int)src[0].reg);
                        else
                            fp1(&c->a, FP_D, FP1_FMOV, S0X, (int)src[0].reg);
                    }
                    if (is32 && src[0].is_imm)
                        fp1(&c->a, FP_S, FP1_FCVT_D, S0X, S0X);
                    int r = int_result_reg(c, dst);
                    if (c->failed)
                        return -1;
                    // FPTOSI of an i32-or-narrower result converts at 32 bits so an out-of-range input
                    // saturates to the 0x80000000 integer indefinite; FPTOUI (and 64-bit FPTOSI) keeps the
                    // 64-bit width, exactly as the x64 backend selects cvttsd2si.
                    emit_fp_to_int_x86(c, (op == EIR_OP_FPTOSI && wbits <= 32) ? 0 : 1, r);
                    mask_reg(c, r, wbits);
                    return 0;
                }
                case EIR_OP_BITCAST: {
                    if (rvec) {
                        if (src[0].is_imm) {
                            set_fp_const(c, (int)dst, src[0].ival, rty == EIR_T_F32);
                        } else {
                            // FMOV reads any GPR, so the source needs no copy.
                            int sp = int_operand(c, src[0].reg, S0G);
                            if (c->failed)
                                return -1;
                            if (rty == EIR_T_F32)
                                fmov_w_to_s(&c->a, (int)dst, sp);
                            else
                                fmov_x_to_d(&c->a, (int)dst, sp);
                        }
                    } else {
                        int r = int_result_reg(c, dst);
                        if (c->failed)
                            return -1;
                        if (src[0].is_imm) {
                            load_int_imm(c, r, src[0].ival);
                        } else if (eir_type_class(aux) == EIR_RC_VEC) {
                            if (src[0].reg >= NVEC)
                                return fail(c, "bitcast vec src over budget");
                            if (aux == EIR_T_F32)
                                fmov_s_to_w(&c->a, r, (int)src[0].reg);
                            else
                                fmov_d_to_x(&c->a, r, (int)src[0].reg);
                        } else {
                            load_int_reg(c, r, src[0].reg);
                        }
                        mask_reg(c, r, wbits);
                    }
                    return 0;
                }
                case EIR_OP_GEP: {
                    // Sum every operand, then mask — the interpreter's `a += iv[k]` followed by
                    // `& width_mask`.
                    //
                    // The hottest integer op in the backend: an oidos inner loop is three of these per
                    // iteration feeding three `ldr q`, each on the load's critical path. So it avoids
                    // emitting anything it can skip: the pinned base and a zero immediate contribute 0 and
                    // are dropped; the first surviving operand initializes the accumulator rather than
                    // being added to a zeroed one; a 32-bit result accumulates in W, whose implicit
                    // zero-extend *is* the mask; the accumulator is the destination register when no later
                    // source reads it (accumulating in scratch would clobber a live source), so there is no
                    // closing MOV; and a sum this block already has in a register is reused, leaving only
                    // the difference of the constant tails to add (see Ctx::gep).
                    int sf = wbits > 32;
                    // The key: which operands survive, and what the constants they contribute add up to.
                    unsigned nk = 0, key[4];
                    int64_t ksum = 0;
                    int keyable = wbits == 32;
                    unsigned first_live = nsrc;
                    for (unsigned k = 0; k < nsrc; k++) {
                        if (src[k].is_base)
                            continue;
                        if (src[k].is_imm) {
                            ksum += (int64_t)src[k].ival;
                            if (src[k].ival && first_live == nsrc)
                                first_live = k;
                            continue;
                        }
                        if (first_live == nsrc)
                            first_live = k;
                        if (nk < 4)
                            key[nk] = src[k].reg;
                        nk++;
                    }
                    if (nk == 0 || nk > 4)
                        keyable = 0;
                    int hit = keyable && c->gep.live && c->gep.nk == nk;
                    for (unsigned i = 0; hit && i < nk; i++)
                        hit = c->gep.key[i] == key[i];
                    int64_t delta = hit ? ksum - c->gep.imm : 0;
                    if (hit && (delta > 0xfff || delta < -0xfff))
                        hit = 0;
                    if (hit) {
                        unsigned from = c->gep.dst;
                        // This result is `from + delta`, so if `from` aliases the block's flat pointer then
                        // so does this, one delta further along — how a whole chain of addresses down an
                        // array ends up sharing one pointer. Read before int_result_reg, which clears dst's
                        // own entry, and before the operand read, which cannot change it.
                        int alias = from < 16 && c->foff[from].live;
                        int64_t alias_off = alias ? c->foff[from].off + delta : 0;
                        int r2 = int_result_reg(c, dst); // kills the entry
                        if (c->failed)
                            return -1;
                        int fp = int_operand(c, from, S0G);
                        if (c->failed)
                            return -1;
                        if (delta)
                            addsub_imm(&c->a, 0, delta < 0, 0, r2, fp, (uint32_t)(delta < 0 ? -delta : delta), 0);
                        else
                            mov_rr(&c->a, 1, r2, fp); // already a clean 32-bit sum
                        if (alias && dst < 16) {
                            c->foff[dst].live = 1;
                            c->foff[dst].off = alias_off;
                        }
                        goto gep_done;
                    }
                    int r = int_result_reg(c, dst);
                    if (c->failed)
                        return -1;
                    int acc = r;
                    for (unsigned k = first_live + 1; k < nsrc; k++) {
                        if (src[k].is_imm || src[k].is_base || src[k].reg == c->base_idx)
                            continue;
                        if ((int)src[k].reg == r)
                            acc = S0G; // r is read after the first slot — stay off it
                    }
                    // `run` is the register holding the running sum, which is the first operand itself
                    // until something has to be added to it — so a one-operand GEP emits nothing at all,
                    // and a two-operand one emits a single ADD rather than a copy plus an ADD.
                    int run = -1, did_w = 0;
                    for (unsigned k = 0; k < nsrc; k++) {
                        if (src[k].is_base)
                            continue; // the pinned base contributes 0
                        if (src[k].is_imm) {
                            int64_t v = (int64_t)src[k].ival;
                            if (v == 0)
                                continue;
                            int neg = v < 0;
                            uint64_t mag = neg ? (uint64_t)(-v) : (uint64_t)v;
                            if (run < 0) {
                                load_int_imm(c, acc, src[k].ival);
                                run = acc;
                                continue;
                            }
                            if (mag <= 0xfff) {
                                addsub_imm(&c->a, sf, neg, 0, acc, run, (uint32_t)mag, 0);
                            } else {
                                unsigned low = 0;
                                int kr = int_const_page(c, S1G, src[k].ival, &low);
                                addsub_reg(&c->a, sf, 0, 0, acc, run, kr, 0, 0);
                                if (low)
                                    addsub_imm(&c->a, sf, 0, 0, acc, acc, low, 0);
                            }
                        } else {
                            int sp = int_operand(c, src[k].reg, S1G);
                            if (c->failed)
                                return -1;
                            if (run < 0) {
                                run = sp;
                                continue;
                            }
                            addsub_reg(&c->a, sf, 0, 0, acc, run, sp, 0, 0);
                        }
                        did_w = !sf;
                        run = acc;
                    }
                    if (run < 0) {
                        mov_ri(&c->a, acc, 0);
                    } else if (run != acc) {
                        mov_rr(&c->a, 1, acc, run); // single operand, copied whole
                    }
                    // A W-form add already zeroed the top half, so it *is* the 32-bit mask. Without one — a
                    // single operand copied whole, or a narrower width — the mask is still owed.
                    if (!(did_w && wbits == 32))
                        mask_reg(c, acc, wbits);
                    if (acc != r)
                        mov_rr(&c->a, 1, r, acc);
                gep_done:
                    // Record the sum, unless it names a register it just wrote — that entry would describe
                    // a value already gone.
                    c->gep.live = 0;
                    if (keyable && dst != c->base_idx) {
                        for (unsigned i = 0; i < nk; i++)
                            if (key[i] == dst)
                                goto gep_nocache;
                        c->gep.live = 1;
                        c->gep.nk = nk;
                        c->gep.imm = ksum;
                        c->gep.dst = dst;
                        for (unsigned i = 0; i < nk; i++)
                            c->gep.key[i] = key[i];
                    }
                gep_nocache:
                    return 0;
                }
                default:
                    return fail(c, "unhandled EIR value op in a64 backend");
            }
        }

        case EIR_FMT_LOAD: {
            EirType rty = (EirType)(cur_u8(co) & 0xf);
            uint8_t flags = cur_u8(co);
            int has_base = flags & EIR_STORE_HAS_BASE;
            unsigned rs[2];
            read_regs(cr, 1 + (has_base ? 1 : 0), rs);
            int64_t disp = cur_sleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR load ran past stream end");
            if (!emit)
                return 0;
            unsigned dst = rs[0];
            MemRef mr;
            if (eir_type_class(rty) == EIR_RC_VEC) {
                if (dst >= NVEC)
                    return fail(c, "load dst vec over budget");
                // 128-bit vectors load 16 bytes; f64/v2f32 load 8 and f32 loads 4, both zeroing the rest of
                // the register — matching the interpreter's vhi = 0 on half-register loads.
                int size, opc;
                unsigned nb;
                if (eir_type_is_vec(rty) && eir_vec_bits(rty) == 128) {
                    size = 0, opc = 3, nb = 16;
                } else if (!eir_type_is_vec(rty) && rty == EIR_T_F32) {
                    size = 2, opc = 1, nb = 4;
                } else {
                    size = 3, opc = 1, nb = 8;
                }
                mem_ref(c, has_base, has_base ? rs[1] : 0, disp, nb, &mr);
                if (c->failed)
                    return -1;
                mem_emit(c, size, 1, opc, (int)dst, &mr);
                return 0;
            }
            unsigned nb = type_bits(rty) / 8;
            if (nb == 0)
                nb = 1;
            int size = (nb == 1) ? 0 : (nb == 2) ? 1 : (nb == 4) ? 2 : 3;
            // The address first: int_result_reg below can force a deferred GEP out, and doing that after
            // the base register has been read would emit the ADD past its own use.
            mem_ref(c, has_base, has_base ? rs[1] : 0, disp, nb, &mr);
            if (c->failed)
                return -1;
            int r = int_result_reg(c, dst);
            if (c->failed)
                return -1;
            mem_emit(c, size, 0, 1, r, &mr); // ldrb/ldrh/ldr W/ldr X — all zero-extend
            return 0;
        }

        case EIR_FMT_STORE: {
            EirType vty = (EirType)(cur_u8(co) & 0xf);
            uint8_t flags = cur_u8(co);
            int has_base = flags & EIR_STORE_HAS_BASE;
            int val_imm = flags & EIR_STORE_VAL_IMM;
            unsigned nreg = (val_imm ? 0 : 1) + (has_base ? 1 : 0);
            unsigned rs[2];
            read_regs(cr, nreg, rs);
            int64_t disp = cur_sleb(ci);
            uint64_t iimm = 0, fbits = 0;
            JV128 vimm = { 0, 0 };
            int is_vec = eir_type_is_vec(vty);
            if (val_imm) {
                if (is_vec) {
                    vimm = jit_imm_v128(c, ci);
                } else if (vty == EIR_T_F32) {
                    uint64_t idx = cur_uleb(ci);
                    if (idx >= c->m->f32_count)
                        return fail(c, "store f32 idx out of range");
                    float f = c->m->f32_pool[idx];
                    uint32_t lo;
                    memcpy(&lo, &f, 4);
                    fbits = lo;
                } else if (vty == EIR_T_F64) {
                    uint64_t idx = cur_uleb(ci);
                    if (idx >= c->m->f64_count)
                        return fail(c, "store f64 idx out of range");
                    memcpy(&fbits, &c->m->f64_pool[idx], 8);
                } else {
                    iimm = (uint64_t)cur_sleb(ci);
                }
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR store ran past stream end");
            if (!emit)
                return 0;
            unsigned baseidx = val_imm ? 0 : 1;
            int rvec = eir_type_class(vty) == EIR_RC_VEC;
            // Stage an immediate value BEFORE the address: the pooled load and mov_ri sequences use the
            // value scratch, the address the address scratch, so neither clobbers the other.
            int vx = -1, vphys = -1;
            if (rvec) {
                if (val_imm) {
                    vx = is_vec ? vec_const_reg(c, S1X, vimm) : fp_const_reg(c, S1X, fbits, vty == EIR_T_F32);
                } else {
                    if (rs[0] >= NVEC)
                        return fail(c, "store vec value over budget");
                    vx = (int)rs[0];
                }
            } else if (val_imm) {
                load_int_imm(c, S1G, iimm);
                vphys = S1G;
            } else {
                vphys = int_operand(c, rs[0], S1G);
            }
            if (c->failed)
                return -1;
            MemRef mr;
            if (rvec) {
                int size, opc;
                unsigned nb;
                if (is_vec && eir_vec_bits(vty) == 128) {
                    size = 0, opc = 2, nb = 16;
                } else if (!is_vec && vty == EIR_T_F32) {
                    size = 2, opc = 0, nb = 4;
                } else {
                    size = 3, opc = 0, nb = 8;
                }
                mem_ref(c, has_base, has_base ? rs[baseidx] : 0, disp, nb, &mr);
                if (c->failed)
                    return -1;
                mem_emit(c, size, 1, opc, vx, &mr);
                return 0;
            }
            unsigned nb = type_bits(vty) / 8;
            if (nb == 0)
                nb = 1;
            int size = (nb == 1) ? 0 : (nb == 2) ? 1 : (nb == 4) ? 2 : 3;
            mem_ref(c, has_base, has_base ? rs[baseidx] : 0, disp, nb, &mr);
            if (c->failed)
                return -1;
            mem_emit(c, size, 0, 0, vphys, &mr);
            return 0;
        }

        case EIR_FMT_CMP: {
            uint8_t types = cur_u8(co);
            EirType rty = (EirType)(types & 0xf);
            EirType oty = (EirType)(types >> 4);
            uint8_t pred = cur_u8(co);
            uint8_t flags = cur_u8(co);
            int b_imm = flags & EIR_CMP_B_IMM;
            int vec_cmp = eir_type_is_vec(oty);
            unsigned rs[3];
            read_regs(cr, 2 + (b_imm ? 0 : 1), rs);
            uint64_t iimm = 0, fbits = 0;
            JV128 vimm = { 0, 0 };
            if (b_imm) {
                if (vec_cmp) {
                    vimm = jit_imm_v128(c, ci);
                } else if (oty == EIR_T_F32 || oty == EIR_T_F64) {
                    uint64_t idx = cur_uleb(ci);
                    if (oty == EIR_T_F32) {
                        if (idx >= c->m->f32_count)
                            return fail(c, "cmp f32 idx");
                        float f = c->m->f32_pool[idx];
                        uint32_t lo;
                        memcpy(&lo, &f, 4);
                        fbits = lo;
                    } else {
                        if (idx >= c->m->f64_count)
                            return fail(c, "cmp f64 idx");
                        memcpy(&fbits, &c->m->f64_pool[idx], 8);
                    }
                } else {
                    iimm = (uint64_t)cur_sleb(ci);
                }
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR cmp ran past stream end");
            if (!emit)
                return 0;
            (void)rty;
            unsigned dst = rs[0];

            if (vec_cmp) {
                if (dst >= NVEC)
                    return fail(c, "vec cmp dst over budget");
                unsigned lanes = eir_vec_lanes(oty);
                unsigned ebits = type_bits(eir_vec_elem(oty));
                int Q = (eir_vec_bits(oty) == 128);
                int dbl = (ebits == 64);
                if (op == EIR_OP_FCMP) {
                    VFcmpPlan p;
                    vfcmp_plan(pred, &p);
                    if (p.constval >= 0) {
                        // FALSE -> all-zero, TRUE -> all-ones mask. The literal load writes all 128 bits,
                        // so the half-register v2f32 form has to zero the upper half by hand: every other
                        // packed lowering gets that from the Q=0 encoding, and the interpreter builds its
                        // result from res = {0,0} and only ever writes `lanes` lanes.
                        JV128 v;
                        v.lo = p.constval ? ~(uint64_t)0 : 0;
                        v.hi = (eir_vec_bits(oty) == 64) ? 0 : v.lo;
                        set_vec_const(c, (int)dst, v);
                        return 0;
                    }
                    if (rs[1] >= NVEC || (!b_imm && rs[2] >= NVEC))
                        return fail(c, "vec cmp src over budget");
                    int ar = (int)rs[1];
                    int br;
                    if (b_imm) {
                        set_vec_const(c, S1X, vimm);
                        br = S1X;
                    } else {
                        br = (int)rs[2];
                    }
                    vfcmp_emit(&c->a, p.op1, Q, dbl, VC0, p.swap1 ? br : ar, p.swap1 ? ar : br);
                    if (p.has2) {
                        vfcmp_emit(&c->a, p.op2, Q, dbl, VC1, p.swap2 ? br : ar, p.swap2 ? ar : br);
                        vorr(&c->a, Q, VC0, VC0, VC1);
                    }
                    if (p.neg)
                        vnot(&c->a, Q, VC0, VC0);
                    vmov(&c->a, Q, (int)dst, VC0);
                    return 0;
                }
                // Packed icmp: general lane-wise evaluation through GPRs (a rare op — the same shape the
                // x64 backend uses).
                if (rs[1] >= NVEC)
                    return fail(c, "vec cmp src over budget");
                str_q_sp(&c->a, (int)rs[1], VTMP0_OFF);
                if (b_imm) {
                    store_v128_to_frame(c, vimm, VTMP1_OFF);
                } else {
                    if (rs[2] >= NVEC)
                        return fail(c, "vec cmp src over budget");
                    str_q_sp(&c->a, (int)rs[2], VTMP1_OFF);
                }
                int sgn = icmp_signed(pred);
                unsigned esz = ebits / 8;
                for (unsigned l = 0; l < lanes; l++) {
                    int32_t off = (int32_t)(l * esz);
                    if (ebits == 64) {
                        ldr_x_sp(&c->a, S0G, VTMP0_OFF + off);
                        ldr_x_sp(&c->a, S1G, VTMP1_OFF + off);
                    } else {
                        ldr_w_sp(&c->a, S0G, VTMP0_OFF + off);
                        ldr_w_sp(&c->a, S1G, VTMP1_OFF + off);
                    }
                    if (sgn) {
                        sext_reg(c, S0G, ebits);
                        sext_reg(c, S1G, ebits);
                    }
                    addsub_reg(&c->a, 1, 1, 1, ZR, S0G, S1G, 0, 0);
                    cset(&c->a, S0G, icmp_cc(pred));
                    addsub_reg(&c->a, 1, 1, 0, S0G, ZR, S0G, 0, 0); // neg: 1 -> all-ones
                    if (ebits == 64)
                        str_x_sp(&c->a, S0G, VTMP2_OFF + off);
                    else
                        str_w_sp(&c->a, S0G, VTMP2_OFF + off);
                }
                ldr_q_sp(&c->a, (int)dst, VTMP2_OFF);
                return 0;
            }

            int r = int_result_reg(c, dst);
            if (c->failed)
                return -1;
            if (op == EIR_OP_ICMP) {
                int cc = emit_icmp_flags(c, pred, type_bits(oty), rs[1], b_imm, rs[2], iimm);
                if (c->failed)
                    return -1;
                cset(&c->a, r, cc); // CSINC leaves NZCV alone
                c->nzcv_reg = (int)dst;
                c->nzcv_cc = cc;
            } else {
                int is32 = (oty == EIR_T_F32);
                load_vec_reg(c, S0X, rs[1]);
                if (b_imm)
                    set_fp_const(c, S1X, fbits, is32);
                else
                    load_vec_reg(c, S1X, rs[2]);
                if (c->failed)
                    return -1;
                int cc = emit_fcmp_bool(c, pred, is32, r);
                if (cc >= 0) {
                    c->nzcv_reg = (int)dst;
                    c->nzcv_cc = cc;
                }
            }
            return 0;
        }

        case EIR_FMT_BR: {
            uint64_t t = cur_uleb(ci);
            if (co->overrun || ci->overrun)
                return fail(c, "EIR br ran past stream end");
            *is_term = 1;
            if (emit && (uint32_t)t != blk + 1) // fallthrough elision
                emit_branch(c, BR_UNCOND, (uint32_t)t);
            return 1;
        }

        case EIR_FMT_BR_COND: {
            unsigned rs[1];
            read_regs(cr, 1, rs);
            uint64_t t = cur_uleb(ci), fl = cur_uleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR br_cond ran past stream end");
            *is_term = 1;
            if (emit) {
                if (rs[0] == c->base_idx)
                    return fail(c, "br_cond on the pinned mem-base register");
                // Not fused with a preceding compare the way select is: across the whole corpus that fires
                // exactly once, because emit_branch_pair puts the block's phi moves between the compare and
                // the branch. One instruction is not worth a path CI cannot witness.
                materialize_bool_nzcv(c, S0G, 0, 0, rs[0]);
                if (c->failed)
                    return -1;
                emit_branch_pair(c, CC_NE, (uint32_t)t, (uint32_t)fl, blk);
            }
            return 1;
        }

        case EIR_FMT_BR_CMP: {
            uint8_t types = cur_u8(co);
            EirType oty = (EirType)(types & 0xf);
            int is_fcmp = types & EIR_BRCMP_IS_FCMP;
            uint8_t pred = cur_u8(co);
            uint8_t flags = cur_u8(co);
            int b_imm = flags & EIR_CMP_B_IMM;
            unsigned rs[2];
            read_regs(cr, 1 + (b_imm ? 0 : 1), rs);
            uint64_t iimm = 0, fbits = 0;
            if (b_imm) {
                if (oty == EIR_T_F32 || oty == EIR_T_F64) {
                    uint64_t idx = cur_uleb(ci);
                    if (oty == EIR_T_F32) {
                        if (idx >= c->m->f32_count)
                            return fail(c, "brcmp f32 idx");
                        float f = c->m->f32_pool[idx];
                        uint32_t lo;
                        memcpy(&lo, &f, 4);
                        fbits = lo;
                    } else {
                        if (idx >= c->m->f64_count)
                            return fail(c, "brcmp f64 idx");
                        memcpy(&fbits, &c->m->f64_pool[idx], 8);
                    }
                } else {
                    iimm = (uint64_t)cur_sleb(ci);
                }
            }
            uint64_t t = cur_uleb(ci), fl = cur_uleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR br_cmp ran past stream end");
            *is_term = 1;
            if (!emit)
                return 1;
            if (!is_fcmp) {
                int cc = emit_icmp_flags(c, pred, type_bits(oty), rs[0], b_imm, rs[1], iimm);
                if (c->failed)
                    return -1;
                emit_branch_pair(c, cc, (uint32_t)t, (uint32_t)fl, blk);
                return 1;
            }
            int cc, cc_a, cc_b, cval;
            fcmp_plan(pred, &cc, &cc_a, &cc_b, &cval);
            if (cval >= 0) {
                uint32_t tgt = cval ? (uint32_t)t : (uint32_t)fl;
                if (tgt != blk + 1)
                    emit_branch(c, BR_UNCOND, tgt);
                return 1;
            }
            int is32 = (oty == EIR_T_F32);
            if (rs[0] >= NVEC || (!b_imm && rs[1] >= NVEC))
                return fail(c, "EIR VEC register index exceeds the a64 backend budget");
            int ax = (int)rs[0], bx;
            if (b_imm)
                bx = fp_const_reg(c, S1X, fbits, is32);
            else
                bx = (int)rs[1];
            fcmp_rr(&c->a, is32 ? FP_S : FP_D, ax, bx);
            if (cc >= 0) {
                emit_branch_pair(c, cc, (uint32_t)t, (uint32_t)fl, blk);
                return 1;
            }
            // ONE / UEQ: the OR of two condition codes, both branching to t.
            emit_branch(c, cc_a, (uint32_t)t);
            emit_branch(c, cc_b, (uint32_t)t);
            if ((uint32_t)fl != blk + 1)
                emit_branch(c, BR_UNCOND, (uint32_t)fl);
            return 1;
        }

        case EIR_FMT_SWITCH: {
            EirType oty = (EirType)(cur_u8(co) & 0xf);
            unsigned rs[1];
            read_regs(cr, 1, rs);
            uint64_t ncases = cur_uleb(ci);
            uint64_t def = cur_uleb(ci);
            unsigned obits = type_bits(oty);
            if (emit) {
                load_int_reg(c, S0G, rs[0]);
                if (c->failed)
                    return -1;
                zext_reg(c, S0G, obits);
            }
            for (uint64_t k = 0; k < ncases; k++) {
                if (ci->overrun)
                    break;
                int64_t val = cur_sleb(ci);
                uint64_t tgt = cur_uleb(ci);
                if (emit) {
                    emit_cmp_imm(c, 1, S0G, (uint64_t)val & width_mask(obits));
                    emit_branch(c, CC_EQ, (uint32_t)tgt);
                }
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR switch ran past stream end");
            *is_term = 1;
            if (emit && (uint32_t)def != blk + 1)
                emit_branch(c, BR_UNCOND, (uint32_t)def);
            return 1;
        }

        case EIR_FMT_NULLARY: {
            *is_term = 1;
            if (emit) {
                if (op == EIR_OP_RET) {
                    emit_branch(c, BR_UNCOND, RET_TARGET);
                } else {
                    // UNREACHABLE and TRAP both halt loudly: UDF #0 is the permanently-undefined encoding,
                    // so it raises SIGILL like the x64 backend's ud2 — never a fall-through into the next
                    // block.
                    e32(&c->a, 0x00000000u);
                }
            }
            return 1;
        }

        case EIR_FMT_CALL: {
            uint8_t callee = cur_u8(co);
            EirType rty = (EirType)(cur_u8(co) & 0xf);
            uint8_t nsrcf = cur_u8(co);
            unsigned nsrc = nsrcf & EIR_VAL_NSRC_MASK;
            uint8_t immmask = (nsrcf & EIR_VAL_HAS_IMM) ? cur_u8(co) : 0;
            unsigned nimm = popcount8(immmask);
            int has_result = rty != EIR_T_VOID;
            int vec_call = eir_type_is_vec(rty);
            unsigned nreg = (has_result ? 1 : 0) + (nsrc - nimm);
            unsigned rs[16];
            read_regs(cr, nreg, rs);
            struct {
                int is_imm;
                unsigned reg;
                uint64_t fbits;
                JV128 vbits;
            } arg[16];
            unsigned reg_i = has_result ? 1 : 0;
            for (unsigned k = 0; k < nsrc; k++) {
                arg[k].reg = 0;
                arg[k].fbits = 0;
                arg[k].vbits.lo = arg[k].vbits.hi = 0;
                if ((immmask >> k) & 1u) {
                    arg[k].is_imm = 1;
                    if (vec_call) {
                        arg[k].vbits = jit_imm_v128(c, ci);
                    } else {
                        uint64_t idx = cur_uleb(ci);
                        if (rty == EIR_T_F32) {
                            if (idx >= c->m->f32_count)
                                return fail(c, "call f32 idx");
                            float f = c->m->f32_pool[idx];
                            uint32_t lo;
                            memcpy(&lo, &f, 4);
                            arg[k].fbits = lo;
                        } else {
                            if (idx >= c->m->f64_count)
                                return fail(c, "call f64 idx");
                            memcpy(&arg[k].fbits, &c->m->f64_pool[idx], 8);
                        }
                    }
                } else {
                    arg[k].is_imm = 0;
                    arg[k].reg = rs[reg_i++];
                }
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR call ran past stream end");
            if (callee >= EIR_CALL_COUNT)
                return fail(c, "EIR call to unknown runtime callee");
            if (!emit)
                return 0;

            int vU = 0, vsize_hi = 0, vopc = 0;
            int rmode = round_op_for_callee(callee, &vU, &vsize_hi, &vopc);
            if (vec_call) {
                // Fast paths with bit-identical hardware forms: sqrt is the IEEE correctly-rounded result
                // libm returns, fabs is a sign-bit clear, and floor/ceil/trunc/nearbyint/rint are FRINT
                // modes. These skip the save-all / call-out / restore-all sequence in the precompute hot
                // loops.
                if ((rty == EIR_T_V2F64 || rty == EIR_T_V4F32) && nsrc == 1 && has_result
                    && (callee == EIR_CALL_SQRT || callee == EIR_CALL_FABS || rmode >= 0)) {
                    if (rs[0] >= NVEC || (!arg[0].is_imm && arg[0].reg >= NVEC))
                        return fail(c, "call vec reg over budget");
                    int dbl = (rty == EIR_T_V2F64);
                    int dx = (int)rs[0];
                    int sx = arg[0].is_imm ? S0X : (int)arg[0].reg;
                    if (arg[0].is_imm)
                        set_vec_const(c, S0X, arg[0].vbits);
                    if (callee == EIR_CALL_SQRT)
                        simd2(&c->a, 1, 1, 2 | dbl, 0x1F, dx, sx); // fsqrt
                    else if (callee == EIR_CALL_FABS)
                        simd2(&c->a, 1, 0, 2 | dbl, 0x0F, dx, sx); // fabs
                    else
                        simd2(&c->a, 1, vU, vsize_hi | dbl, vopc, dx, sx);
                    return 0;
                }
                // Packed math callee: apply the scalar runtime lane by lane, building the result in VTMP2 —
                // the interpreter's per-lane run_callee loop.
                unsigned lanes = eir_vec_lanes(rty);
                unsigned ebits = type_bits(eir_vec_elem(rty));
                unsigned esz = ebits / 8;
                if (has_result && rs[0] >= NVEC)
                    return fail(c, "call dst vec over budget");
                for (unsigned k = 0; k < nsrc && k < 2; k++)
                    if (!arg[k].is_imm && arg[k].reg >= NVEC)
                        return fail(c, "call vec arg over budget");
                emit_save_all(c);
                vzero(&c->a, S0X);
                str_q_sp(&c->a, S0X, VTMP2_OFF);
                for (unsigned l = 0; l < lanes; l++) {
                    for (unsigned k = 0; k < 2; k++) {
                        int xr = (int)k; // v0 / v1
                        if (k < nsrc) {
                            if (arg[k].is_imm) {
                                uint64_t lane_bits;
                                if (ebits == 64) {
                                    lane_bits = l ? arg[k].vbits.hi : arg[k].vbits.lo;
                                } else {
                                    uint64_t word = (l < 2) ? arg[k].vbits.lo : arg[k].vbits.hi;
                                    lane_bits = (word >> (32u * (l & 1u))) & 0xffffffffu;
                                }
                                set_fp_const(c, xr, lane_bits, ebits == 32);
                                if (ebits == 32)
                                    fp1(&c->a, FP_S, FP1_FCVT_D, xr, xr);
                            } else {
                                int32_t off = (int32_t)(CSAVE_VEC_OFF + arg[k].reg * 16 + l * esz);
                                if (ebits == 32) {
                                    ldr_s_sp(&c->a, xr, off);
                                    fp1(&c->a, FP_S, FP1_FCVT_D, xr, xr);
                                } else {
                                    ldr_d_sp(&c->a, xr, off);
                                }
                            }
                        } else {
                            fpint(&c->a, 1, FP_D, 0, 7, xr, ZR); // fmov Dk, xzr -> 0.0
                        }
                    }
                    mov_ri(&c->a, 0, callee); // w0 = callee
                    emit_call_abs(c, (void*)eir_jit_callee);
                    if (ebits == 32) {
                        fp1(&c->a, FP_D, FP1_FCVT_S, 0, 0);
                        str_s_sp(&c->a, 0, (int32_t)(VTMP2_OFF + l * 4));
                    } else {
                        str_d_sp(&c->a, 0, (int32_t)(VTMP2_OFF + l * 8));
                    }
                }
                emit_restore_all(c);
                if (has_result)
                    ldr_q_sp(&c->a, (int)rs[0], VTMP2_OFF);
                return 0;
            }

            int is32 = (rty == EIR_T_F32);
            if ((rty == EIR_T_F64 || rty == EIR_T_F32) && nsrc == 1 && has_result
                && (callee == EIR_CALL_SQRT || callee == EIR_CALL_FABS || rmode >= 0)) {
                if (rs[0] >= NVEC || (!arg[0].is_imm && arg[0].reg >= NVEC))
                    return fail(c, "call dst vec over budget");
                int dx = (int)rs[0];
                int sx = arg[0].is_imm ? fp_const_reg(c, S0X, arg[0].fbits, is32) : (int)arg[0].reg;
                int type = is32 ? FP_S : FP_D;
                if (callee == EIR_CALL_SQRT)
                    fp1(&c->a, type, FP1_FSQRT, dx, sx);
                else if (callee == EIR_CALL_FABS)
                    fp1(&c->a, type, FP1_FABS, dx, sx);
                else
                    fp1(&c->a, type, rmode, dx, sx);
                return 0;
            }
            // Save all pinned regs, marshal (callee, a, b), call, capture, restore. Arguments come from the
            // saved copies so the d0/d1 setup cannot clobber a source.
            emit_save_all(c);
            for (unsigned k = 0; k < 2; k++) {
                int xr = (int)k;
                if (k < nsrc) {
                    if (arg[k].is_imm) {
                        set_fp_const(c, xr, arg[k].fbits, is32);
                        if (is32)
                            fp1(&c->a, FP_S, FP1_FCVT_D, xr, xr);
                    } else {
                        if (arg[k].reg >= NVEC)
                            return fail(c, "call arg vec over budget");
                        int32_t off = (int32_t)(CSAVE_VEC_OFF + arg[k].reg * 16);
                        if (is32) {
                            ldr_s_sp(&c->a, xr, off);
                            fp1(&c->a, FP_S, FP1_FCVT_D, xr, xr);
                        } else {
                            ldr_d_sp(&c->a, xr, off);
                        }
                    }
                } else {
                    fpint(&c->a, 1, FP_D, 0, 7, xr, ZR); // 0.0
                }
            }
            mov_ri(&c->a, 0, callee);
            emit_call_abs(c, (void*)eir_jit_callee);
            fp1(&c->a, FP_D, FP1_FMOV, S0X, 0); // capture the result in v16
            emit_restore_all(c);
            if (has_result) {
                unsigned dst = rs[0];
                if (dst >= NVEC)
                    return fail(c, "call dst vec over budget");
                if (is32)
                    fp1(&c->a, FP_D, FP1_FCVT_S, (int)dst, S0X);
                else
                    fp1(&c->a, FP_D, FP1_FMOV, (int)dst, S0X);
            }
            return 0;
        }

        case EIR_FMT_MEMSET: {
            uint8_t flags = cur_u8(co);
            int has_base = flags & EIR_STORE_HAS_BASE;
            unsigned rs[1];
            read_regs(cr, has_base ? 1 : 0, rs);
            int64_t disp = cur_sleb(ci);
            int64_t val = cur_sleb(ci);
            uint64_t len = cur_uleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR memset ran past stream end");
            if (!emit)
                return 0;
            if (len == 0)
                return 0;
            int va = mem_addr(c, has_base, has_base ? rs[0] : 0, disp);
            if (c->failed)
                return -1;
            add_uxtw(&c->a, S2G, HB, va); // host pointer; uxtw bounds the VA (issue #119)
            uint8_t b = (uint8_t)(val & 0xff);
            uint64_t pat8 = 0;
            for (int i = 0; i < 8; i++)
                pat8 |= (uint64_t)b << (8 * i);
            mov_ri(&c->a, S1G, pat8);
            // Large fills (Clinkster clears whole-song buffers, tens of MB) run a store loop; unrolling
            // those emitted tens of MB of code.
            if (len > 32) {
                mov_ri(&c->a, S3G, len);
                size_t loop = c->a.len;
                // Compared with the immediate form directly: emit_cmp_imm would fall back to S1G for a wide
                // value, and S1G holds the fill pattern for the whole loop.
                addsub_imm(&c->a, 1, 1, 1, ZR, S3G, 8, 0);
                size_t to_tail = hole(&c->a); // b.lo tail
                ldst_post(&c->a, 3, 0, 0, S1G, S2G, 8);
                addsub_imm(&c->a, 1, 1, 0, S3G, S3G, 8, 0);
                e32(&c->a, enc_b((int32_t)((int64_t)loop - (int64_t)c->a.len) / 4));
                patch_bcond(&c->a, to_tail, CC_LO);
                size_t to_done = hole(&c->a); // cbz count, done
                size_t bloop = c->a.len;
                ldst_post(&c->a, 0, 0, 0, S1G, S2G, 1);
                addsub_imm(&c->a, 1, 1, 1, S3G, S3G, 1, 0); // subs: sets flags
                e32(&c->a, enc_bcond((int32_t)((int64_t)bloop - (int64_t)c->a.len) / 4, CC_NE));
                patch_cbz(&c->a, to_done, 1, 0, S3G);
                return 0;
            }
            uint64_t off = 0;
            while (len - off >= 8) {
                ldst_uimm(&c->a, 3, 0, 0, S1G, S2G, (uint32_t)(off / 8));
                off += 8;
            }
            while (off < len) {
                ldst_uimm(&c->a, 0, 0, 0, S1G, S2G, (uint32_t)off);
                off += 1;
            }
            return 0;
        }

        case EIR_FMT_ALLOCA: {
            unsigned rs[1];
            read_regs(cr, 1, rs);
            uint64_t size = cur_uleb(ci);
            uint64_t align = cur_uleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR alloca ran past stream end");
            if (!emit)
                return 0;
            if (align == 0)
                align = 1;
            if (align & (align - 1))
                return fail(c, "EIR alloca alignment is not a power of two");
            // sp = (g_alloca_sp - size) & ~(align-1); exhaustion traps (the interpreter hard-faults there,
            // and a fault beats silent corruption).
            mov_ri(&c->a, S1G, (uint64_t)(uintptr_t)&g_alloca_sp);
            ldst_uimm(&c->a, 3, 0, 1, S0G, S1G, 0);
            mov_ri(&c->a, S2G, size);
            addsub_reg(&c->a, 1, 1, 0, S0G, S0G, S2G, 0, 0);
            mov_ri(&c->a, S2G, ~(align - 1));
            logic_reg(&c->a, 1, 0, S0G, S0G, S2G);
            ldst_uimm(&c->a, 3, 0, 0, S0G, S1G, 0);
            mov_ri(&c->a, S1G, (uint64_t)(uintptr_t)&g_alloca_limit);
            ldst_uimm(&c->a, 3, 0, 1, S2G, S1G, 0);
            addsub_reg(&c->a, 1, 1, 1, ZR, S0G, S2G, 0, 0); // cmp sp, limit
            size_t ok = hole(&c->a);                        // b.hs ok
            e32(&c->a, 0x00000000u);                        // udf #0: alloca arena exhausted
            patch_bcond(&c->a, ok, CC_HS);
            store_int_reg(c, rs[0], S0G);
            return 0;
        }

        case EIR_FMT_CALL_INTERNAL: {
            EirType rty = (EirType)(cur_u8(co) & 0xf);
            uint8_t nsrcf = cur_u8(co);
            unsigned nsrc = nsrcf & EIR_VAL_NSRC_MASK;
            uint8_t immmask = (nsrcf & EIR_VAL_HAS_IMM) ? cur_u8(co) : 0;
            unsigned nimm = popcount8(immmask);
            int has_result = rty != EIR_T_VOID;
            uint64_t fidx = cur_uleb(ci);
            unsigned nreg = (has_result ? 1 : 0) + (nsrc - nimm);
            unsigned rs[EIR_REG_MAX];
            read_regs(cr, nreg, rs);
            uint64_t arg_imm[EIR_REG_MAX];
            unsigned arg_reg[EIR_REG_MAX];
            int arg_is_imm[EIR_REG_MAX];
            unsigned reg_i = has_result ? 1 : 0;
            for (unsigned k = 0; k < nsrc; k++) {
                arg_imm[k] = 0;
                arg_reg[k] = 0;
                if ((immmask >> k) & 1u) {
                    arg_is_imm[k] = 1;
                    arg_imm[k] = (uint64_t)cur_sleb(ci);
                } else {
                    arg_is_imm[k] = 0;
                    arg_reg[k] = rs[reg_i++];
                }
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR internal call ran past stream end");
            if (has_result)
                return fail(c, "EIR non-void internal call is not supported");
            if (fidx >= c->m->func_count)
                return fail(c, "EIR internal call target out of range");
            EirFuncEntry fe;
            memcpy(&fe, c->m->ftab + (size_t)fidx * sizeof(fe), sizeof(fe));
            if (nsrc != fe.param_count)
                return fail(c, "EIR internal call argument count != callee parameter count");
            if ((size_t)fe.params_off + fe.param_count > c->m->params_size)
                return fail(c, "EIR callee params out of bounds");
            if (!emit)
                return 0;

            // Spill the part of the file this callee's subtree can destroy, marshal the callee's parameter
            // registers from the SAVED copies (so writes cannot clobber a yet-unread source), call,
            // restore. The callee's prologue zeroes every non-parameter register — together this reproduces
            // the interpreter's fresh-register-file-per-call semantics.
            add_call_edge(c, (uint32_t)fidx);
            unsigned save_ni, save_nv;
            call_save_counts(c, (uint32_t)fidx, &fe, arg_reg, arg_is_imm, nsrc, &save_ni, &save_nv);
            emit_save_n(c, save_ni, save_nv);
            for (unsigned k = 0; k < nsrc; k++) {
                uint8_t pbyte = c->m->params[fe.params_off + k];
                unsigned preg = (unsigned)(pbyte >> 4);
                EirType ptype = (EirType)(pbyte & 0xf);
                if (preg >= EIR_REG_MAX)
                    return fail(c, "EIR callee parameter register out of range");
                if (preg == c->base_idx)
                    continue; // the pinned mem base rides in x28
                if (eir_type_class(ptype) == EIR_RC_VEC) {
                    if (arg_is_imm[k])
                        return fail(c, "EIR immediate argument to a vector parameter");
                    if (preg >= NVEC || arg_reg[k] >= NVEC)
                        return fail(c, "EIR vector parameter register over budget");
                    ldr_q_sp(&c->a, (int)preg, (int32_t)(CSAVE_VEC_OFF + arg_reg[k] * 16));
                } else {
                    if (preg >= NINT)
                        return fail(c, "EIR parameter register over budget");
                    if (arg_is_imm[k])
                        mov_ri(&c->a, (int)preg, arg_imm[k] & width_mask(type_bits(ptype)));
                    else if (arg_reg[k] == c->base_idx)
                        mov_ri(&c->a, (int)preg, 0);
                    else if (arg_reg[k] >= NINT)
                        return fail(c, "EIR internal call argument register over budget");
                    else
                        ldr_x_sp(&c->a, (int)preg, int_save_off(arg_reg[k]));
                }
            }
            add_call_fixup(c, c->a.len, (uint32_t)fidx);
            e32(&c->a, 0); // bl <func fidx>
            emit_restore_n(c, save_ni, save_nv);
            return 0;
        }

        case EIR_FMT_SHUFFLE: {
            // shufflevector: per-result-lane source selection from src0 ++ src1. Undef lanes read 0,
            // matching the interpreter's res = {0,0}.
            uint8_t stypes = cur_u8(co);
            EirType rty = (EirType)(stypes & 0xf);
            EirType sty = (EirType)(stypes >> 4);
            uint8_t flags = cur_u8(co);
            int has_src1 = flags & EIR_SHUF_HAS_SRC1;
            unsigned rs[3];
            read_regs(cr, 2 + (has_src1 ? 1 : 0), rs);
            uint64_t nlanes = cur_uleb(ci);
            unsigned ebits = type_bits(eir_vec_elem(rty));
            unsigned src_lanes = eir_vec_lanes(sty);
            uint64_t sel[8];
            if (nlanes > 8)
                return fail(c, "EIR shuffle lane count out of range");
            for (uint64_t l = 0; l < nlanes; l++) {
                sel[l] = cur_uleb(ci);
                if (ci->overrun)
                    break;
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR shuffle ran past stream end");
            if (!emit)
                return 0;
            if (rs[0] >= NVEC || rs[1] >= NVEC || (has_src1 && rs[2] >= NVEC))
                return fail(c, "EIR shuffle register over budget");
            if (ebits == 0 || src_lanes == 0)
                return fail(c, "EIR shuffle with a non-vector type");
            unsigned esz = ebits / 8;
            // One TBL does the whole permute, replacing a frame bounce that cost ~14 memory ops per
            // shuffle, every one a narrow store feeding a 128-bit load — a store-forwarding stall on every
            // use. (The x64 backend grew shufpd/pshufd fast paths for exactly this, in exactly this Oidos
            // loop; TBL covers those cases and the undef ones too, because an out-of-range index byte reads
            // as 0, the interpreter's res = {0,0} for an undef lane.)
            //
            // The index vector needs one byte per result byte, so it only encodes while the result is at
            // most 16 bytes and lanes are at most 8 — always true of an EIR vector type. Anything else, and
            // any selector naming a source that was not passed, is a serializer bug and must not be lowered
            // to something plausible.
            if (esz > 8 || nlanes * esz > 16)
                return fail(c, "EIR shuffle result does not fit a 16-byte permute");
            if (!has_src1 && shuffle_permute(c, (unsigned)nlanes, esz, sel, (int)rs[0], (int)rs[1]))
                return 0;
            uint8_t ib[16];
            memset(ib, 0xFF, sizeof(ib)); // every byte not selected reads 0
            for (uint64_t l = 0; l < nlanes; l++) {
                if (sel[l] == EIR_SHUF_UNDEF)
                    continue;
                if (sel[l] >= (uint64_t)src_lanes * (has_src1 ? 2u : 1u))
                    return fail(c, "EIR shuffle selector names a source operand that is not present");
                unsigned sbase = (unsigned)((sel[l] < src_lanes ? sel[l] : sel[l] - src_lanes) * esz);
                if (sel[l] >= src_lanes)
                    sbase += 16; // the second table register
                for (unsigned b = 0; b < esz; b++)
                    ib[l * esz + b] = (uint8_t)(sbase + b);
            }
            JV128 idx;
            memcpy(&idx.lo, ib, 8);
            memcpy(&idx.hi, ib + 8, 8);
            // Pooled, so #87 keeps a hot loop's index vector resident and the shuffle collapses to the
            // single TBL.
            int ir = vec_const_reg(c, VC0, idx);
            if (has_src1) {
                // A two-register table must name consecutive registers.
                vmov(&c->a, 1, S0X, (int)rs[1]);
                vmov(&c->a, 1, S1X, (int)rs[2]);
                vtbl(&c->a, 1, (int)rs[0], S0X, ir);
            } else {
                vtbl(&c->a, 0, (int)rs[0], (int)rs[1], ir);
            }
            return 0;
        }

        case EIR_FMT_INSERTELT: {
            // insertelement: one scalar into a lane of a base vector. Wire order — regs: dst [, base]
            // [, elt]; imms: [base v128 idx], lane, [elt scalar imm].
            uint8_t types = cur_u8(co);
            EirType ety = (EirType)(types >> 4);
            uint8_t flags = cur_u8(co);
            int base_imm = flags & EIR_INS_BASE_IMM;
            int elt_imm = flags & EIR_INS_ELT_IMM;
            unsigned nreg = 1 + (base_imm ? 0 : 1) + (elt_imm ? 0 : 1);
            unsigned rs[3];
            read_regs(cr, nreg, rs);
            unsigned ebits = type_bits(ety);
            JV128 base_v = { 0, 0 };
            if (base_imm)
                base_v = jit_imm_v128(c, ci);
            uint64_t lane = cur_uleb(ci);
            double delt = 0.0;
            uint64_t ielt = 0;
            if (elt_imm) {
                if (ety == EIR_T_F32 || ety == EIR_T_F64) {
                    uint64_t idx = cur_uleb(ci);
                    if (ety == EIR_T_F32) {
                        if (idx >= c->m->f32_count)
                            return fail(c, "insertelt f32 idx");
                        delt = (double)c->m->f32_pool[idx];
                    } else {
                        if (idx >= c->m->f64_count)
                            return fail(c, "insertelt f64 idx");
                        delt = c->m->f64_pool[idx];
                    }
                } else {
                    ielt = (uint64_t)cur_sleb(ci);
                }
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR insertelt ran past stream end");
            if (!emit)
                return 0;
            if (ebits == 0)
                return fail(c, "EIR insertelt with a void element type");
            unsigned lane_max = (ebits == 64) ? 2 : 4;
            if (lane >= lane_max)
                return fail(c, "EIR insertelt lane out of range");
            if (rs[0] >= NVEC)
                return fail(c, "insertelt dst over budget");
            // Fast path: 64-bit lane insert with both operands already in vector registers — one INS
            // instead of the frame round trip below. This is the shape the x87 register-pair emulation
            // emits on every push.
            if (!base_imm && !elt_imm && ebits == 64 && eir_type_class(ety) == EIR_RC_VEC && rs[1] < NVEC
                && rs[2] < NVEC) {
                int dst = (int)rs[0], base = (int)rs[1], elt = (int)rs[2];
                // Materializing base in dst first would clobber the element when dst aliases elt (and not
                // base) — leave that to the generic path.
                if (dst == base || dst != elt) {
                    vmov(&c->a, 1, dst, base);
                    ins_d(&c->a, dst, (unsigned)lane, elt, 0);
                    return 0;
                }
            }
            unsigned reg_i2 = 1;
            if (base_imm) {
                store_v128_to_frame(c, base_v, VTMP2_OFF);
            } else {
                if (rs[reg_i2] >= NVEC)
                    return fail(c, "insertelt base over budget");
                str_q_sp(&c->a, (int)rs[reg_i2], VTMP2_OFF);
                reg_i2++;
            }
            if (elt_imm) {
                uint64_t elt_bits;
                if (ety == EIR_T_F32) {
                    float f = (float)delt;
                    uint32_t lo;
                    memcpy(&lo, &f, 4);
                    elt_bits = lo;
                } else if (ety == EIR_T_F64) {
                    memcpy(&elt_bits, &delt, 8);
                } else {
                    elt_bits = ielt & width_mask(ebits);
                }
                mov_ri(&c->a, S0G, elt_bits);
            } else {
                unsigned er = rs[reg_i2];
                if (eir_type_class(ety) == EIR_RC_VEC) {
                    if (er >= NVEC)
                        return fail(c, "insertelt elt over budget");
                    if (ety == EIR_T_F32)
                        umov(&c->a, 0, 4, S0G, (int)er); // umov Wd, Vn.S[0]
                    else
                        umov(&c->a, 1, 8, S0G, (int)er); // umov Xd, Vn.D[0]
                } else {
                    load_int_reg(c, S0G, er);
                    if (c->failed)
                        return -1;
                    zext_reg(c, S0G, ebits);
                }
            }
            if (ebits == 64)
                str_x_sp(&c->a, S0G, VTMP2_OFF + (int32_t)(lane * 8));
            else
                str_w_sp(&c->a, S0G, VTMP2_OFF + (int32_t)(lane * (ebits / 8)));
            ldr_q_sp(&c->a, (int)rs[0], VTMP2_OFF);
            return 0;
        }

        case EIR_FMT_EXTRACTELT: {
            uint8_t types = cur_u8(co);
            EirType ety = (EirType)(types & 0xf);
            EirType vty = (EirType)(types >> 4);
            unsigned rs[2];
            read_regs(cr, 2, rs);
            uint64_t lane = cur_uleb(ci);
            unsigned ebits = type_bits(eir_vec_elem(vty));
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR extractelt ran past stream end");
            if (!emit)
                return 0;
            if (ebits == 0)
                return fail(c, "EIR extractelt from a non-vector type");
            unsigned lane_max = (ebits == 64) ? 2 : 4;
            if (lane >= lane_max)
                return fail(c, "EIR extractelt lane out of range");
            if (rs[1] >= NVEC)
                return fail(c, "extractelt src over budget");
            if (ebits == 64)
                umov(&c->a, 1, (uint32_t)((lane << 4) | 8u), S0G, (int)rs[1]);
            else
                umov(&c->a, 0, (uint32_t)((lane << 3) | 4u), S0G, (int)rs[1]);
            if (eir_type_class(ety) == EIR_RC_VEC) {
                if (rs[0] >= NVEC)
                    return fail(c, "extractelt dst over budget");
                // The destination's value IS the scalar, so zeroing the rest of the register is
                // observationally identical for type-correct EIR (the same argument the x64 backend's
                // movq/movd relies on).
                if (ety == EIR_T_F32)
                    fmov_w_to_s(&c->a, (int)rs[0], S0G);
                else
                    fmov_x_to_d(&c->a, (int)rs[0], S0G);
            } else {
                zext_reg(c, S0G, type_bits(ety));
                store_int_reg(c, rs[0], S0G);
            }
            return 0;
        }

        case EIR_FMT_SPILL: {
            // Register spill/reload between a per-frame 16-byte slot and a register. The frame is per
            // native call frame, so slots are private per call exactly like the interpreter's
            // spill_lo/spill_hi.
            EirType ty = (EirType)(cur_u8(co) & 0xf);
            unsigned rs[1];
            read_regs(cr, 1, rs);
            uint64_t slot = cur_uleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR spill/reload ran past stream end");
            if (slot >= EIR_SPILL_SLOTS_MAX)
                return fail(c, "EIR spill slot index out of range");
            // Recorded in the block pre-scan, consumed by the prologue's zeroing of the reloaded slots
            // (issue #123).
            if (op == EIR_OP_RELOAD && slot + 1 > c->nreload)
                c->nreload = (unsigned)slot + 1;
            if (!emit)
                return 0;
            int32_t off = SPILL_OFF + (int32_t)slot * 16;
            int is_vec = eir_type_class(ty) == EIR_RC_VEC;
            int is_v128 = eir_type_is_vec(ty);
            unsigned r = rs[0];
            if (is_vec && r >= NVEC)
                return fail(c, "spill/reload vec reg over budget");
            if (op == EIR_OP_SPILL) {
                if (is_vec) {
                    if (is_v128)
                        str_q_sp(&c->a, (int)r, off);
                    else
                        str_d_sp(&c->a, (int)r, off);
                } else {
                    load_int_reg(c, S0G, r);
                    if (c->failed)
                        return -1;
                    str_x_sp(&c->a, S0G, off);
                }
            } else { // EIR_OP_RELOAD
                if (is_vec) {
                    if (is_v128)
                        ldr_q_sp(&c->a, (int)r, off);
                    else
                        ldr_d_sp(&c->a, (int)r, off); // zeroes the high lane
                } else {
                    ldr_x_sp(&c->a, S0G, off);
                    store_int_reg(c, r, S0G);
                }
            }
            return 0;
        }

        case EIR_FMT_MOV:
        case EIR_FMT_MOV_IMM:
            // Phi moves are batched above (parallel copy) and never reach here.
            return fail(c, "internal: phi move reached the main lowering switch");
    }
    return fail(c, "internal: unhandled EIR format in a64 backend");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ============================================ Driver ============================================

static int fits_signed(int64_t v, int bits) {
    int64_t lim = (int64_t)1 << (bits - 1);
    return v >= -lim && v < lim;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Emit one function end to end: prologue (frame, link-register and alloca-sp save, zero the non-parameter
// register file, load the cached constants), all blocks, epilogue. Run twice per function — see
// compile_function.

static int emit_function(Ctx* c, const EirFuncEntry* fep, const int* int_param, const int* vec_param) {
    const EirFuncEntry fe = *fep;
    Asm* a = &c->a;

    // Prologue. Arguments arrive in their parameter registers, so nothing here may write a GPR/vector
    // register below the budget other than the zeroing itself — the scratch registers (x16/x17) are outside
    // the EIR file.
    addsub_imm(a, 1, 1, 0, 31, 31, FRAME_BYTES, 0); // sub sp, sp, #FRAME_BYTES
    str_x_sp(a, 30, LR_SAVE_OFF);
    if (c->has_alloca) {
        mov_ri(a, S1G, (uint64_t)(uintptr_t)&g_alloca_sp);
        ldst_uimm(a, 3, 0, 1, S0G, S1G, 0);
        str_x_sp(a, S0G, ALLOCA_SAVE_OFF);
    }
    // Zero only registers below this function's used counts: the stream never reads a register at or above
    // them, so the interpreter's fresh-zero-file semantics are unobservable there.
    unsigned zni = c->cur_int_regs < NINT ? c->cur_int_regs : NINT;
    unsigned znv = c->cur_vec_regs < NVEC ? c->cur_vec_regs : NVEC;
    for (unsigned i = 0; i < zni; i++)
        if (!int_param[i])
            mov_ri(a, (int)i, 0);
    for (unsigned i = 0; i < znv; i++)
        if (!vec_param[i])
            vzero(a, (int)i);
    // Zero the spill slots this function RELOADs. `sub sp, sp, #FRAME_BYTES` leaves the slot area holding
    // whatever the C stack had there, so an unpaired RELOAD would read it back into a guest register. The
    // interpreter zeroes the same prefix, so the two engines agree (issue #123).
    for (unsigned s = 0; s < c->nreload; s++) {
        str_x_sp(a, 31, SPILL_OFF + (int32_t)s * 16); // xzr
        str_x_sp(a, 31, SPILL_OFF + (int32_t)s * 16 + 8);
    }
    for (int i = 0; i < c->nkval; i++)
        pool_ldr(c, 2, KREG_BASE + i, c->kval[i]); // ldr q<20+i>, =constant
    for (int i = 0; i < c->nikval; i++) {
        str_x_sp(a, IKREG_BASE + i, (int32_t)(IKSAVE_OFF + i * 8)); // callee-saved
        mov_ri(a, IKREG_BASE + i, c->ikval[i]);
    }
    str_x_sp(a, FPTR, FPTR_SAVE_OFF); // callee-saved, and this frame reuses it

    for (uint32_t b = 0; b < c->nblk; b++) {
        c->blk_code[b] = c->a.len;
        Cur co, cr, ci;
        uint32_t ops_end = fe.ops_off + fe.ops_len;
        cur_init(&co, c->m->ops, c->bstart[b][0], ops_end - c->bstart[b][0]);
        cur_init(&cr, c->m->regs, c->bstart[b][1], (fe.regs_off + fe.regs_len) - c->bstart[b][1]);
        cur_init(&ci, c->m->imms, c->bstart[b][2], (fe.imms_off + fe.imms_len) - c->bstart[b][2]);
        if (compile_block_range(c, &co, &cr, &ci, b) < 0)
            return -1;
        if (c->failed)
            return -1;
    }

    // Epilogue.
    c->epilogue_at = c->a.len;
    if (c->has_alloca) {
        mov_ri(a, S1G, (uint64_t)(uintptr_t)&g_alloca_sp);
        ldr_x_sp(a, S0G, ALLOCA_SAVE_OFF);
        ldst_uimm(a, 3, 0, 0, S0G, S1G, 0);
    }
    for (int i = 0; i < c->nikval; i++)
        ldr_x_sp(a, IKREG_BASE + i, (int32_t)(IKSAVE_OFF + i * 8));
    ldr_x_sp(a, FPTR, FPTR_SAVE_OFF);
    ldr_x_sp(a, 30, LR_SAVE_OFF);
    addsub_imm(a, 1, 0, 0, 31, 31, FRAME_BYTES, 0); // add sp, sp, #FRAME_BYTES
    e32(a, 0xD65F03C0u);                            // ret

    if (a->oom)
        return fail(c, "code buffer OOM");
    if (a->range_err)
        return fail(c, "a64 local branch displacement exceeded its 19-bit field");
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Compile one function into the module's shared code buffer, then patch its intra-function branch fixups.
// `graph_only` stops after the scan walk, which is how the module's call-graph pre-pass gets its edges.
//
// The body is emitted twice. The first pass exists only to learn which pooled constants are worth keeping
// resident and how deeply each block is nested — facts unavailable until the whole function has been
// walked, but that the prologue (emitted first) has to act on. Its output is discarded by rewinding the
// code buffer and the fixup lists; only the tally survives.
//
// With the module-wide `graph_only` pre-pass ahead of it that is three walks of every body per module. They
// are not merged because the tally is per-function state the next function overwrites, while the call graph
// has to be complete before the first function is really emitted — keeping both would mean retaining every
// function's tally at once. The cost does not justify it: a whole compile of jingler, the largest fixture
// at 66 functions and 160 KB of emitted code, is 1.3 ms, paid once per module against spills deleted from
// every rendered sample.

static int compile_function(Ctx* c, uint32_t fi, int graph_only) {
    EirFuncEntry fe;
    memcpy(&fe, c->m->ftab + (size_t)fi * sizeof(fe), sizeof(fe));
    if ((size_t)fe.params_off + fe.param_count > c->m->params_size)
        return fail(c, "function params out of bounds");
    if (fe.int_regs > EIR_INT_BUDGET || fe.vec_regs > EIR_VEC_BUDGET)
        return fail(c, "function used-register counts exceed the budget");
    c->cur_int_regs = fe.int_regs;
    c->cur_vec_regs = fe.vec_regs;
    c->cur_func = fi;

    free(c->bstart);
    free(c->blk_code);
    free(c->bdepth);
    free(c->bcalls);
    c->bstart = NULL;
    c->blk_code = NULL;
    c->bdepth = NULL;
    c->bcalls = NULL;
    c->nfx = 0;

    if (scan_blocks(c, &fe) < 0)
        return -1;
    c->bdepth = (uint32_t*)calloc(c->nblk ? c->nblk : 1, sizeof(uint32_t));
    c->bcalls = (uint32_t*)calloc(c->nblk ? c->nblk : 1, sizeof(uint32_t));
    if (!c->bdepth || !c->bcalls)
        return fail(c, "out of memory (block depth table)");

    // Which EIR registers are parameters (pre-set by the caller; not zeroed).
    int int_param[EIR_REG_MAX] = { 0 };
    int vec_param[EIR_REG_MAX] = { 0 };
    for (unsigned k = 0; k < fe.param_count; k++) {
        uint8_t pbyte = c->m->params[fe.params_off + k];
        unsigned preg = (unsigned)(pbyte >> 4);
        EirType ptype = (EirType)(pbyte & 0xf);
        if (preg >= EIR_REG_MAX)
            return fail(c, "parameter register out of range");
        if (preg == c->base_idx)
            continue; // mem base: pinned x28
        if (eir_type_class(ptype) == EIR_RC_VEC)
            vec_param[preg] = 1;
        else
            int_param[preg] = 1;
    }

    size_t code0 = c->a.len, npfx0 = c->npfx, ncfx0 = c->ncfx;
    c->scanning = 1;
    c->nkuse = 0;
    c->nkval = 0;
    if (emit_function(c, &fe, int_param, vec_param) < 0)
        return -1;
    c->a.len = code0;
    c->npfx = npfx0;
    c->ncfx = ncfx0;
    c->nfx = 0;
    c->scanning = 0;
    if (graph_only)
        return 0; // the pre-pass wanted only the call edges this walk recorded
    select_const_cache(c);

    c->func_code[fi] = c->a.len;
    if (emit_function(c, &fe, int_param, vec_param) < 0)
        return -1;
    Asm* a = &c->a;

    // Patch this function's branch fixups.
    for (size_t i = 0; i < c->nfx; i++) {
        size_t target = (c->fx[i].blk == RET_TARGET) ? c->epilogue_at : c->blk_code[c->fx[i].blk];
        int64_t words = ((int64_t)target - (int64_t)c->fx[i].at) / 4;
        if (c->fx[i].kind == BR_UNCOND) {
            if (!fits_signed(words, 26))
                return fail(c, "branch displacement exceeds the a64 ±128 MiB range");
            patch32(a, c->fx[i].at, enc_b((int32_t)words));
        } else {
            if (!fits_signed(words, 19))
                return fail(c, "conditional branch displacement exceeds the a64 ±1 MiB range");
            patch32(a, c->fx[i].at, enc_bcond((int32_t)words, c->fx[i].kind));
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_jit_compile_module(const EirModule* m, EirJitModule* out, char* err, size_t errlen) {
    memset(out, 0, sizeof(*out));
    Ctx c;
    int rc;
    memset(&c, 0, sizeof(c));
    c.m = m;
    c.base_idx = m->int_budget; // the pinned mem-base register index
    c.err = err;
    c.errlen = errlen;

    if (m->int_budget != EIR_INT_BUDGET || m->vec_budget != EIR_VEC_BUDGET) {
        if (err)
            snprintf(err, errlen, "EIR register budget %u/%u does not match the a64 backend's %u/%u", m->int_budget,
                     m->vec_budget, EIR_INT_BUDGET, EIR_VEC_BUDGET);
        return -1;
    }

    double t0 = now_ms();

    c.func_code = (size_t*)calloc(m->func_count ? m->func_count : 1, sizeof(size_t));
    if (!c.func_code) {
        if (err)
            snprintf(err, errlen, "out of memory (function table)");
        return -1;
    }

    // Host-ABI entry shim at offset 0: save the callee-saved state this backend touches (x28, the link
    // register, and the low halves of v8..v15 — the only part of those AAPCS64 requires preserving), pin
    // x28 to the flat-memory base, and call the module's entry function.
    Asm* a = &c.a;
    const int want_ftz = (m->flags & EIR_FLAG_FTZ) != 0;
    addsub_imm(a, 1, 1, 0, 31, 31, 96, 0); // sub sp, sp, #96
    str_x_sp(a, 30, 0);
    str_x_sp(a, HB, 8);
    for (int i = 0; i < 8; i++)
        str_d_sp(a, 8 + i, 16 + i * 8);
    if (want_ftz) {
        // Run the module with FPCR.FZ set (flush-to-zero), scoped to this call: the caller's FP environment
        // is restored on the way out, so honoring the hint never leaks into the embedding process.
        e32(a, 0xD53B4400u | (uint32_t)S0G); // mrs x16, fpcr
        str_x_sp(a, S0G, 88);
        mov_wide(a, 1, 2, S1G, 0x0100, 1);   // movz x17, #0x100, lsl #16 (bit 24)
        logic_reg(a, 1, 1, S0G, S0G, S1G);   // orr x16, x16, x17
        e32(a, 0xD51B4400u | (uint32_t)S0G); // msr fpcr, x16
    }
    mov_rr(a, 1, HB, 0); // x28 = membase (x0)
    add_call_fixup(&c, a->len, m->entry_func);
    e32(a, 0); // bl <entry function>
    if (want_ftz) {
        ldr_x_sp(a, S0G, 88);
        e32(a, 0xD51B4400u | (uint32_t)S0G); // msr fpcr, x16
    }
    for (int i = 0; i < 8; i++)
        ldr_d_sp(a, 8 + i, 16 + i * 8);
    ldr_x_sp(a, HB, 8);
    ldr_x_sp(a, 30, 0);
    addsub_imm(a, 1, 0, 0, 31, 31, 96, 0); // add sp, sp, #96
    e32(a, 0xD65F03C0u);                   // ret

    // Pre-pass: walk every function once for its call edges alone, so each call site can be told what its
    // callee's subtree actually clobbers. The walk is the ordinary scan pass with its output discarded,
    // costing a third emit per function at compile time — paid once per module, against spills deleted from
    // every call site of every rendered sample.
    c.clob_int = (uint32_t*)calloc(m->func_count ? m->func_count : 1, sizeof(uint32_t));
    c.clob_vec = (uint32_t*)calloc(m->func_count ? m->func_count : 1, sizeof(uint32_t));
    if (!c.clob_int || !c.clob_vec) {
        snprintf(err, errlen, "out of memory (clobber table)");
        goto fail_out;
    }
    c.graphing = 1;
    for (uint32_t fi = 0; fi < m->func_count; fi++)
        if (compile_function(&c, fi, 1) < 0)
            goto fail_out;
    c.graphing = 0;
    compute_clobbers(&c);

    for (uint32_t fi = 0; fi < m->func_count; fi++) {
        if (compile_function(&c, fi, 0) < 0)
            goto fail_out;
    }

    if (a->oom) {
        snprintf(err, errlen, "code buffer OOM");
        goto fail_out;
    }

    // Patch internal-call fixups (cross-function bl).
    for (size_t i = 0; i < c.ncfx; i++) {
        size_t target = c.func_code[c.cfx[i].func];
        int64_t words = ((int64_t)target - (int64_t)c.cfx[i].at) / 4;
        if (!fits_signed(words, 26)) {
            snprintf(err, errlen, "internal call displacement exceeds the a64 ±128 MiB range");
            goto fail_out;
        }
        patch32(a, c.cfx[i].at, enc_bl((int32_t)words));
    }

    // End of the last function's code, before the pool alignment padding.
    size_t funcs_end = a->len;

    // Append the constant pool (16-aligned, read-only data in the RX mapping) and patch every PC-relative
    // literal load to its entry.
    while (a->len & 15)
        e32(a, 0x00000000u); // udf padding — never executed
    {
        size_t pool_base = a->len;
        for (size_t i = 0; i < c.npool; i++) {
            e64(a, c.pool[i].lo);
            e64(a, c.pool[i].hi);
        }
        if (a->oom) {
            snprintf(err, errlen, "code buffer OOM");
            goto fail_out;
        }
        for (size_t i = 0; i < c.npfx; i++) {
            int64_t words = ((int64_t)(pool_base + (size_t)c.pfx[i].idx * 16) - (int64_t)c.pfx[i].at) / 4;
            if (!fits_signed(words, 19)) {
                snprintf(err, errlen, "constant-pool literal load exceeds the a64 ±1 MiB range");
                goto fail_out;
            }
            patch32(a, c.pfx[i].at, enc_ldr_lit(c.pfx[i].opc, 1, c.pfx[i].rt, (int32_t)words));
        }
    }

    // Copy into an executable mapping. AArch64 cores fetch through an instruction cache that is not
    // coherent with the data cache, so freshly written code MUST be flushed before it is branched to — on
    // Apple silicon the write also has to go through a MAP_JIT mapping with the per-thread write-protect
    // toggle off.
    {
        long pg = sysconf(_SC_PAGESIZE);
        if (pg <= 0)
            pg = 4096;
        size_t cap = (a->len + (size_t)pg - 1) & ~((size_t)pg - 1);
#if defined(__APPLE__)
        void* code = mmap(NULL, cap, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
        if (code == MAP_FAILED) {
            snprintf(err, errlen, "mmap MAP_JIT code failed");
            goto fail_out;
        }
        pthread_jit_write_protect_np(0);
        memcpy(code, a->buf, a->len);
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(code, a->len);
#else
        void* code = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (code == MAP_FAILED) {
            snprintf(err, errlen, "mmap code failed");
            goto fail_out;
        }
        memcpy(code, a->buf, a->len);
        if (mprotect(code, cap, PROT_READ | PROT_EXEC) != 0) {
            munmap(code, cap);
            snprintf(err, errlen, "mprotect code RX failed");
            goto fail_out;
        }
        __builtin___clear_cache((char*)code, (char*)code + a->len);
#endif
        out->code = (uint8_t*)code;
        out->code_size = a->len;
        out->code_text_size = funcs_end;
        out->code_cap = cap;
        out->entry = (void (*)(uint8_t*))code;
    }

    // Optional perf symbolization, mirroring the x64 backend: with EMBER_PERF_MAP=1 write the JIT symbol
    // map perf(1) looks for at /tmp/perf-<pid>.map plus the raw code image for offline disassembly. Purely
    // a post-emission record — it does not influence codegen.
    if (getenv("EMBER_PERF_MAP")) {
        char path[64];
        snprintf(path, sizeof(path), "/tmp/perf-%d.map", (int)getpid());
        FILE* f = fopen(path, "a");
        if (f) {
            uintptr_t base = (uintptr_t)out->code;
            size_t first = m->func_count ? c.func_code[0] : funcs_end;
            fprintf(f, "%lx %lx eir_entry_shim\n", (unsigned long)base, (unsigned long)first);
            for (uint32_t fi = 0; fi < m->func_count; fi++) {
                size_t start = c.func_code[fi];
                size_t end = funcs_end;
                for (uint32_t fj = 0; fj < m->func_count; fj++) {
                    if (c.func_code[fj] > start && c.func_code[fj] < end)
                        end = c.func_code[fj];
                }
                fprintf(f, "%lx %lx eir_func_%u\n", (unsigned long)(base + start), (unsigned long)(end - start), fi);
            }
            fclose(f);
        }
        snprintf(path, sizeof(path), "/tmp/eir-jit-%d.bin", (int)getpid());
        f = fopen(path, "wb");
        if (f) {
            fwrite(out->code, 1, out->code_size, f);
            fclose(f);
        }
    }

    out->compile_ms = now_ms() - t0;
    rc = 0;
    goto cleanup;

fail_out:
    rc = -1;
    if (!c.failed && err && err[0] == 0)
        snprintf(err, errlen, "compile failed");

    // One cleanup path for both outcomes: every allocation here is owned by the compile and freed either
    // way, and a second copy of the list is how a new one gets freed on one path and leaked on the other.
cleanup:
    free(c.a.buf);
    free(c.bstart);
    free(c.blk_code);
    free(c.fx);
    free(c.cfx);
    free(c.pool);
    free(c.pfx);
    free(c.func_code);
    free(c.bdepth);
    free(c.bcalls);
    free(c.kuse);
    free(c.edge);
    free(c.clob_int);
    free(c.clob_vec);
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_module_free(EirJitModule* mod) {
    if (mod->code)
        munmap(mod->code, mod->code_cap);
    mod->code = NULL;
    mod->entry = NULL;
}

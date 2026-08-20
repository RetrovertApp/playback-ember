// x64 (SSE2) JIT backend for the Ember register IR.
//
// ADR 0005 macro-assembler: each IR op lowers to one short fixed x86-64 sequence in a
// single linear pass, EIR registers pinned onto a static physical role table (no
// compile-time regalloc — the serializer already colored to the fixed budget). The
// reference interpreter (ember_eir_interp.c) is the correctness anchor; this backend must
// reproduce its per-op semantics. No in-band trace mode by design (issue #74): the single
// compile path is the max-performance path, and divergence is debugged outside codegen.
//
// Register roles (System V x86-64):
//   r15         : pinned flat-memory base (host pointer to virtual address 0)
//   rsp         : machine stack (per-function frame + call/phi scratch)
//   rcx, r11    : scratch (shift count, address/temp)
//   rax rbx rdx rsi rdi rbp r8 r9 r10 r12 r13 r14 : EIR INT registers 0..11
//   [rsp+home]  : EIR INT registers 12..13 (frame slots — the budget is 14 but only 12
//                 GPRs remain once base/stack/scratch are pinned)
//   xmm0..xmm11 : EIR VEC registers 0..11
//   xmm12 xmm13 : fcmp-combine scratch     xmm14 xmm15 : general scratch
// The EIR mem-base register (index == int_budget) always reads 0; folded accesses add r15
// at the machine level so a computed pointer is a plain VA.
//
// Whole modules compile into ONE code buffer (issue #63): internal calls are direct rel32
// with a caller-saves convention trimmed to each function's used-register counts
// (issue #76), mirroring the interpreter's fresh-register-file-per-call semantics for
// every observable register. Any op the backend cannot lower is a hard error — never a
// silent skip (CLAUDE.md).

#include "ember_eir_jit.h"

#include "ember_eir.h"
#include "ember_eir_jit_rt.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sys/mman.h>
#include <unistd.h>

// Short local names for the shared runtime/decoder (ember_eir_jit_rt.h), which both
// backends walk with identical code.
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

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// x64 assembler

typedef struct {
    uint8_t* buf;
    size_t len;
    size_t cap;
    int oom;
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
static void e8(Asm* a, uint8_t b) {
    a_reserve(a, 1);
    if (a->oom)
        return;
    a->buf[a->len++] = b;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void e32(Asm* a, uint32_t v) {
    e8(a, v & 0xff);
    e8(a, (v >> 8) & 0xff);
    e8(a, (v >> 16) & 0xff);
    e8(a, (v >> 24) & 0xff);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void e64(Asm* a, uint64_t v) {
    e32(a, (uint32_t)v);
    e32(a, (uint32_t)(v >> 32));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// REX prefix. w=64-bit; r/x/b are the high bits of the reg/index/base fields. `force` emits
// REX even when all bits are zero (needed for byte access to spl/bpl/sil/dil).
static void rex(Asm* a, int w, int r, int x, int b, int force) {
    uint8_t v = (uint8_t)(0x40 | (w << 3) | ((r >= 8) << 2) | ((x >= 8) << 1) | (b >= 8));
    if (w || r >= 8 || x >= 8 || b >= 8 || force)
        e8(a, v);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void modrm(Asm* a, int mod, int reg, int rm) {
    e8(a, (uint8_t)((mod << 6) | ((reg & 7) << 3) | (rm & 7)));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// reg,reg ALU/mov: opcode with modrm(3, reg, rm).
static void op_rr(Asm* a, int w, uint8_t opcode, int reg, int rm) {
    rex(a, w, reg, 0, rm, 0);
    e8(a, opcode);
    modrm(a, 3, reg, rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// mov rm<-reg (0x89).
static void mov_rr(Asm* a, int w, int dst, int src) {
    op_rr(a, w, 0x89, src, dst);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// mov reg, imm. 32-bit form (zero-extends) when the value fits u32; otherwise movabs.
static void mov_ri(Asm* a, int w, int dst, uint64_t imm) {
    if (!w || imm <= 0xffffffffull) {
        rex(a, 0, 0, 0, dst, 0); // 32-bit mov zero-extends into the 64-bit reg
        e8(a, (uint8_t)(0xB8 + (dst & 7)));
        e32(a, (uint32_t)imm);
    } else {
        rex(a, 1, 0, 0, dst, 0);
        e8(a, (uint8_t)(0xB8 + (dst & 7)));
        e64(a, imm);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ALU reg,imm32 (0x81 /ext). ext: ADD0 OR1 AND4 SUB5 XOR6 CMP7.
static void alu_ri(Asm* a, int w, int ext, int rm, uint32_t imm) {
    rex(a, w, 0, 0, rm, 0);
    e8(a, 0x81);
    modrm(a, 3, ext, rm);
    e32(a, imm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// and/or/xor/add/sub/cmp reg,reg. opcode is the rm,reg form base.
static void alu_rr(Asm* a, int w, uint8_t opcode, int dst, int src) {
    op_rr(a, w, opcode, src, dst);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void imul_rr(Asm* a, int w, int dst, int src) {
    rex(a, w, dst, 0, src, 0);
    e8(a, 0x0F);
    e8(a, 0xAF);
    modrm(a, 3, dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// shift rm by CL: 0xD3 /ext (SHL4 SHR5 SAR7).
static void shift_cl(Asm* a, int w, int ext, int rm) {
    rex(a, w, 0, 0, rm, 0);
    e8(a, 0xD3);
    modrm(a, 3, ext, rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void shift_imm(Asm* a, int w, int ext, int rm, uint8_t cnt) {
    rex(a, w, 0, 0, rm, 0);
    e8(a, 0xC1);
    modrm(a, 3, ext, rm);
    e8(a, cnt);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// test rm, imm32 (0xF7 /0).
static void test_ri(Asm* a, int w, int rm, uint32_t imm) {
    rex(a, w, 0, 0, rm, 0);
    e8(a, 0xF7);
    modrm(a, 3, 0, rm);
    e32(a, imm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void cmp_rr(Asm* a, int w, int lhs, int rhs) {
    op_rr(a, w, 0x39, rhs, lhs); // cmp rm,reg : rm=lhs, reg=rhs
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// test rm,rm (0x85) — reg,reg form.
static void test_rr(Asm* a, int w, int r) {
    op_rr(a, w, 0x85, r, r);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// neg rm (0xF7 /3).
static void neg_r(Asm* a, int w, int rm) {
    rex(a, w, 0, 0, rm, 0);
    e8(a, 0xF7);
    modrm(a, 3, 3, rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// movzx/movsx from 8/16-bit; movsxd from 32.
static void movzx8(Asm* a, int dst, int src) {
    rex(a, 1, dst, 0, src, 1);
    e8(a, 0x0F);
    e8(a, 0xB6);
    modrm(a, 3, dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void movsxd(Asm* a, int dst, int src) {
    rex(a, 1, dst, 0, src, 0);
    e8(a, 0x63);
    modrm(a, 3, dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// setcc rm8 (0F 90+cc). Forces REX so spl/sil/dil are byte-addressable.
static void setcc(Asm* a, int cc, int rm) {
    rex(a, 0, 0, 0, rm, 1);
    e8(a, 0x0F);
    e8(a, (uint8_t)(0x90 + cc));
    modrm(a, 3, 0, rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// cmovcc dst, src (0F 40+cc).
static void cmovcc(Asm* a, int w, int cc, int dst, int src) {
    rex(a, w, dst, 0, src, 0);
    e8(a, 0x0F);
    e8(a, (uint8_t)(0x40 + cc));
    modrm(a, 3, dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// lea dst, [base + disp], 32-bit operand size: truncates the sum to 32 bits and zero-extends
// into dst, matching the interpreter's (uint32_t) VA.
static void lea32_bd(Asm* a, int dst, int base, int32_t disp) {
    rex(a, 0, dst, 0, base, 0);
    e8(a, 0x8D);
    int mod = (disp >= -128 && disp <= 127) ? 1 : 2;
    if ((base & 7) == 4) { // rsp/r12 base needs SIB
        modrm(a, mod, dst, 4);
        e8(a, 0x24);
    } else {
        modrm(a, mod, dst, base);
    }
    if (mod == 1)
        e8(a, (uint8_t)disp);
    else
        e32(a, (uint32_t)disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// lea dst, [base + idx + disp], 32-bit operand size: the whole sum truncates mod 2^32 and
// zero-extends, matching the interpreter's u32 GEP arithmetic in one instruction (issue #76).
// idx must not be rsp (never a pinned EIR register).
static void lea32_bis(Asm* a, int dst, int base, int idx, int32_t disp) {
    rex(a, 0, dst, idx, base, 0);
    e8(a, 0x8D);
    int mod = (disp == 0 && (base & 7) != 5) ? 0 : (disp >= -128 && disp <= 127) ? 1 : 2;
    modrm(a, mod, dst, 4);
    e8(a, (uint8_t)((0 << 6) | ((idx & 7) << 3) | (base & 7)));
    if (mod == 1)
        e8(a, (uint8_t)disp);
    else if (mod == 2)
        e32(a, (uint32_t)disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Memory form [r15 + idx*1] for every flat-memory access (the 32-bit VA is already in idx).
// reg is the /r field (gpr or xmm number); emits the REX only, caller supplies prefix/opcode.
static void mem_r15_idx(Asm* a, int w, int reg, int idx) {
    rex(a, w, reg, idx, 15, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// [r15 + idx*1 + disp]: folded reg+disp addressing (issue #76). Callers narrow idx to u32
// first (issue #119) so it names a VA inside the window; the `+ disp` is summed in 64 bits
// and deliberately does NOT wrap, giving `(u32)base + disp` rather than the interpreter's
// `(u32)(base + disp)`. The guard bands turn that 2^32 crossing into a clean fault. x64 only:
// a64 truncates the whole sum and matches the interpreter, at ~a quarter of the cost. The top
// band is EIR_JIT_MAX_ACCESS taller since the sum bounds only the access's first byte
// (issue #121); see EIR_JIT_GUARD.
static void modrm_r15_bd(Asm* a, int reg, int idx, int32_t disp) {
    int mod = (disp == 0) ? 0 : (disp >= -128 && disp <= 127) ? 1 : 2;
    modrm(a, mod, reg, 4);
    e8(a, (uint8_t)((0 << 6) | ((idx & 7) << 3) | 7)); // scale1, index=idx, base=r15
    if (mod == 1)
        e8(a, (uint8_t)disp);
    else if (mod == 2)
        e32(a, (uint32_t)disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Memory form [r15 + disp32] (no index): a compile-time-constant VA. Only valid for
// disp < 2^31 — the disp32 is sign-extended when added to r15.
static void mem_r15_disp(Asm* a, int w, int reg) {
    rex(a, w, reg, 0, 15, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void modrm_r15_disp(Asm* a, int reg, int32_t disp) {
    modrm(a, 2, reg, 7); // mod=10 rm=111 (r15 via REX.B) + disp32, no SIB
    e32(a, (uint32_t)disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void sse_mem_disp(Asm* a, uint8_t pfx, uint8_t opc, int reg, int32_t disp) {
    if (pfx)
        e8(a, pfx);
    mem_r15_disp(a, 0, reg);
    e8(a, 0x0F);
    e8(a, opc);
    modrm_r15_disp(a, reg, disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// SSE

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void sse_rr(Asm* a, uint8_t pfx, int w, uint8_t opc, int reg, int rm) {
    if (pfx)
        e8(a, pfx);
    rex(a, w, reg, 0, rm, 0);
    e8(a, 0x0F);
    e8(a, opc);
    modrm(a, 3, reg, rm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void sse_rr_imm(Asm* a, uint8_t pfx, uint8_t opc, int reg, int rm, uint8_t ib) {
    if (pfx)
        e8(a, pfx);
    rex(a, 0, reg, 0, rm, 0);
    e8(a, 0x0F);
    e8(a, opc);
    modrm(a, 3, reg, rm);
    e8(a, ib);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void sse_mem(Asm* a, uint8_t pfx, int w, uint8_t opc, int reg, int idx, int32_t disp) {
    if (pfx)
        e8(a, pfx);
    mem_r15_idx(a, w, reg, idx);
    e8(a, 0x0F);
    e8(a, opc);
    modrm_r15_bd(a, reg, idx, disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Load/store to [rsp+disp32] (frame scratch: phi + call save area). gpr_rsp also serves any
// /r-encoded opcode against [rsp+disp] (e.g. 0x0B or, 0xD3 shift-with-/ext-in-reg).
static void gpr_rsp(Asm* a, int w, uint8_t opc, int reg, int32_t disp) {
    rex(a, w, reg, 0, 4, 0);
    e8(a, opc);
    modrm(a, 2, reg, 4);
    e8(a, 0x24); // SIB base=rsp, no index
    e32(a, (uint32_t)disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void sse_rsp(Asm* a, uint8_t pfx, int w, uint8_t opc, int reg, int32_t disp) {
    if (pfx)
        e8(a, pfx);
    rex(a, w, reg, 0, 4, 0);
    e8(a, 0x0F);
    e8(a, opc);
    modrm(a, 2, reg, 4);
    e8(a, 0x24);
    e32(a, (uint32_t)disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// movsd xmm,xmm MERGES: dst[127:64] is preserved, so it carries a false dependency on dst and
// is not move-eliminated at rename. Use only where the merge is the point; a plain scalar copy
// must use movaps_rr (zero latency).
static void movsd_merge_rr(Asm* a, int d, int s) {
    sse_rr(a, 0xF2, 0, 0x10, d, s);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void movaps_rr(Asm* a, int d, int s) {
    sse_rr(a, 0x00, 0, 0x28, d, s);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// movq xmm<-xmm (F3 0F 7E): copies the low 64 bits and ZEROES the upper 64.
static void movq_clear_hi(Asm* a, int d, int s) {
    sse_rr(a, 0xF3, 0, 0x7E, d, s);
}
static void movd_x_g(Asm* a, int xmm, int gpr) { // movd/q xmm <- gpr
    sse_rr(a, 0x66, 0, 0x6E, xmm, gpr);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void movq_x_g(Asm* a, int xmm, int gpr) {
    sse_rr(a, 0x66, 1, 0x6E, xmm, gpr);
}
static void movd_g_x(Asm* a, int gpr, int xmm) { // movd gpr <- xmm
    sse_rr(a, 0x66, 0, 0x7E, xmm, gpr);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void movq_g_x(Asm* a, int gpr, int xmm) {
    sse_rr(a, 0x66, 1, 0x7E, xmm, gpr);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// movlhps xmm,xmm (0F 16 /r): dst[127:64] = src[63:0], dst low 64 untouched.
static void movlhps_rr(Asm* a, int d, int s) {
    sse_rr(a, 0x00, 0, 0x16, d, s);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// movups xmm <-> [rsp+disp] (frame; 16 bytes, alignment-agnostic).
static void movups_load_rsp(Asm* a, int xmm, int32_t disp) {
    sse_rsp(a, 0x00, 0, 0x10, xmm, disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void movups_store_rsp(Asm* a, int xmm, int32_t disp) {
    sse_rsp(a, 0x00, 0, 0x11, xmm, disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// SSE4.1 roundss/roundsd/roundps/roundpd (66 0F 3A 08..0B /r ib).
static void sse4_round(Asm* a, uint8_t opc, int dst, int src, uint8_t mode) {
    e8(a, 0x66);
    rex(a, 0, dst, 0, src, 0);
    e8(a, 0x0F);
    e8(a, 0x3A);
    e8(a, opc);
    modrm(a, 3, dst, src);
    e8(a, mode);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static int host_has_sse41(void) {
    static int v = -1;
    if (v < 0)
        v = __builtin_cpu_supports("sse4.1");
    return v;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// roundsd immediate for a runtime callee, or -1 if it is not a hardware rounding mode.
// floor/ceil/trunc use an explicit mode; nearbyint/rint round per MXCSR (default RNE, the same
// fenv the interpreter's libm call rounds under — EIR has no op that changes rounding mode).
// Bit 3 suppresses the precision exception (we never read the flags).
static int round_mode_for_callee(uint8_t callee) {
    switch (callee) {
        case EIR_CALL_FLOOR:
            return 0x9;
        case EIR_CALL_CEIL:
            return 0xA;
        case EIR_CALL_TRUNC:
            return 0xB;
        case EIR_CALL_NEARBYINT:
        case EIR_CALL_RINT:
            return 0xC;
        default:
            return -1;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Register role tables + frame layout

#define HB 15  // r15 flat-memory base
#define S0G 11 // r11 scratch
#define S1G 1  // rcx scratch / shift count
#define S0X 14 // xmm14 scratch
#define S1X 15 // xmm15 scratch
#define NINT_SLOT 12
#define NINT_HOME 2 // EIR INT regs 12..13 live in frame slots

static const int INT_SLOT[NINT_SLOT] = { 0, 3, 2, 6, 7, 5, 8, 9, 10, 12, 13, 14 };
// rax rbx rdx rsi rdi rbp r8 r9 r10 r12 r13 r14

// Frame layout (offsets from rsp after the prologue sub). All 16-byte areas sit on 16-byte
// boundaries (rsp is 16-aligned inside a function body).
#define PHI_OFF 0 // 32 slots * 16 bytes
#define PHI_BYTES (32 * 16)
#define CSAVE_INT_OFF (PHI_OFF + PHI_BYTES)              // 12 * 8: INT phys save by EIR idx
#define INT_HOME_OFF (CSAVE_INT_OFF + NINT_SLOT * 8)     // 2 * 8: LIVE storage for INT 12..13
#define CSAVE_VEC_OFF (INT_HOME_OFF + NINT_HOME * 8)     // 12 * 16: full 128-bit xmm save
#define ADDR_SAVE_OFF (CSAVE_VEC_OFF + NINT_SLOT * 16)   // spare qword (keeps VTMPs 16-aligned)
#define ALLOCA_SAVE_OFF (ADDR_SAVE_OFF + 8)              // one qword: saved g_alloca_sp
#define VTMP0_OFF (ALLOCA_SAVE_OFF + 8)                  // 16 bytes vector scratch A
#define VTMP1_OFF (VTMP0_OFF + 16)                       // 16 bytes vector scratch B
#define VTMP2_OFF (VTMP1_OFF + 16)                       // 16 bytes vector result scratch
#define SPILL_OFF (VTMP2_OFF + 16)                       // 128 slots * 16 bytes
#define FRAME_END (SPILL_OFF + EIR_SPILL_SLOTS_MAX * 16) // 2928
#define FRAME_BYTES 2936                                 // >= FRAME_END, and == 8 mod 16 so the body runs 16-aligned

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Frame offset of the LIVE home slot of EIR INT register idx (12..13).
static int32_t int_home_off(unsigned idx) {
    return INT_HOME_OFF + (int32_t)(idx - NINT_SLOT) * 8;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Frame offset holding EIR INT register idx's value while the file is saved (post
// emit_save_all): phys regs land in CSAVE_INT, homes ARE their storage.
static int32_t int_save_off(unsigned idx) {
    return idx < NINT_SLOT ? (int32_t)(CSAVE_INT_OFF + idx * 8) : int_home_off(idx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Compiler state

typedef struct {
    int kind;     // 0 jmp, 1..15 jcc
    size_t at;    // offset of the rel32 field to patch
    uint32_t blk; // target block index (or special: RET_TARGET)
} Fixup;
#define RET_TARGET 0xffffffffu

typedef struct {
    size_t at;     // offset of the rel32 field of an internal call
    uint32_t func; // target function index
} CallFixup;

typedef struct {
    size_t at;    // offset of the rip-relative disp32 field
    size_t end;   // offset of the instruction end (disp is rip-relative to it)
    uint32_t idx; // constant-pool entry index
} PoolFixup;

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
    size_t epilogue_at;                  // code offset of the current function's shared epilogue
    int has_alloca;                      // function contains an ALLOCA (needs sp save/restore)
    unsigned nreload;                    // highest RELOADed spill slot + 1 (0 = never reloads)
    unsigned cur_int_regs, cur_vec_regs; // this function's used-register counts

    // EFLAGS reuse across consecutive integer compares of identical operands (issue #76):
    // lower_one rolls lastcmp into lastcmp_prev at the top of every instruction, so
    // lastcmp_prev is only ever the immediately preceding instruction's compare — whose
    // setcc/store tail preserves flags — and emit_icmp_flags can skip re-emitting the cmp.
    struct JitLastCmp {
        int valid;
        unsigned bits; // 32 or 64 (narrower compares extend — never reused)
        unsigned a_reg;
        int b_is_imm;
        unsigned b_reg;
        uint64_t b_imm;
    } lastcmp, lastcmp_prev;

    // Module-wide state.
    size_t* func_code; // per-function code start offsets
    CallFixup* cfx;    // internal-call fixups, patched after all functions emit
    size_t ncfx, capcfx;

    // Constant pool (issue #74): deduplicated 16-byte entries appended after the code and
    // loaded rip-relative, so hot loops never materialize FP/vector immediates through GPRs
    // or the stack.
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
// Physical GPR for EIR INT register index: >=0 phys, -1 for the pinned base (reads as 0),
// -2 for a frame-homed register (12..13).
static int int_phys(Ctx* c, unsigned idx, int* is_base) {
    if (idx == c->base_idx) {
        *is_base = 1;
        return -1;
    }
    *is_base = 0;
    if (idx >= NINT_SLOT)
        return -2;
    return INT_SLOT[idx];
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
static void add_call_fixup(Ctx* c, size_t at, uint32_t func) {
    if (c->ncfx >= c->capcfx) {
        c->capcfx = c->capcfx ? c->capcfx * 2 : 64;
        c->cfx = (CallFixup*)realloc(c->cfx, c->capcfx * sizeof(CallFixup));
    }
    c->cfx[c->ncfx].at = at;
    c->cfx[c->ncfx].func = func;
    c->ncfx++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Intern a 16-byte constant into the module pool (dedup), returning its index.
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
// Two-byte-opcode SSE op (pfx 0F opc) whose memory operand is a pooled constant, rip-relative;
// the disp32 is patched once the pool address is known. The pool is 16-aligned, so 128-bit ops
// (andpd/xorps/...) are alignment-safe.
static void sse_pool_common(Ctx* c, uint8_t pfx, uint8_t opc, int reg, JV128 v, int has_ib, uint8_t ib) {
    uint32_t idx = pool_intern(c, v);
    if (pfx)
        e8(&c->a, pfx);
    rex(&c->a, 0, reg, 0, 0, 0);
    e8(&c->a, 0x0F);
    e8(&c->a, opc);
    modrm(&c->a, 0, reg, 5); // mod=00 rm=101 -> rip+disp32
    if (c->npfx >= c->cappfx) {
        c->cappfx = c->cappfx ? c->cappfx * 2 : 256;
        c->pfx = (PoolFixup*)realloc(c->pfx, c->cappfx * sizeof(PoolFixup));
    }
    size_t fi = c->npfx++;
    c->pfx[fi].at = c->a.len;
    c->pfx[fi].idx = idx;
    e32(&c->a, 0);
    if (has_ib)
        e8(&c->a, ib);
    c->pfx[fi].end = c->a.len; // disp is rip-relative to the instruction end
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void sse_pool(Ctx* c, uint8_t pfx, uint8_t opc, int reg, JV128 v) {
    sse_pool_common(c, pfx, opc, reg, v, 0, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Same, for ops carrying a trailing imm8 (cmpps/cmppd).
static void sse_pool_ib(Ctx* c, uint8_t pfx, uint8_t opc, int reg, JV128 v, uint8_t ib) {
    sse_pool_common(c, pfx, opc, reg, v, 1, ib);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Emit a jmp/jcc to a block (or the epilogue) with a rel32 patched later.
static void emit_branch(Ctx* c, int kind, uint32_t blk) {
    if (kind == 0) {
        e8(&c->a, 0xE9);
    } else {
        e8(&c->a, 0x0F);
        e8(&c->a, (uint8_t)(0x80 + kind));
    }
    size_t at = c->a.len;
    e32(&c->a, 0);
    add_fixup(c, kind, at, blk);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Conditional terminator: jcc t / jmp fl, with fallthrough elision (issue #74) — blocks are
// emitted in index order, so a target equal to cur+1 is the next instruction. When the TRUE
// target falls through, the condition inverts (x86 jcc codes pair as cc^1).
static void emit_branch_pair(Ctx* c, int cc, uint32_t t, uint32_t fl, uint32_t cur) {
    if (t == cur + 1) {
        emit_branch(c, cc ^ 1, fl);
        return;
    }
    emit_branch(c, cc, t);
    if (fl != cur + 1)
        emit_branch(c, 0, fl);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Integer operand access

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Put an INT source into physical GPR `into`. The mem-base index reads as literal 0;
// frame-homed registers (12..13) load from their home slot. Every instruction used here
// preserves flags, so this is safe between a test/cmp and its consumer.
static void load_int_reg(Ctx* c, int into, unsigned regidx) {
    int is_base;
    int p = int_phys(c, regidx, &is_base);
    if (is_base)
        mov_ri(&c->a, 1, into, 0); // flags-preserving zero (NOT xor)
    else if (p == -2)
        gpr_rsp(&c->a, 1, 0x8B, into, int_home_off(regidx));
    else if (p != into) // self-move is a no-op
        mov_rr(&c->a, 1, into, p);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void load_int_imm(Ctx* c, int into, uint64_t imm) {
    mov_ri(&c->a, 1, into, imm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Write physical GPR `from` into EIR INT register `idx` (phys or frame home). Writing the
// pinned base is a serializer bug — hard error.
static void store_int_reg(Ctx* c, unsigned idx, int from) {
    int is_base;
    int p = int_phys(c, idx, &is_base);
    if (is_base) {
        fail(c, "EIR op writes the pinned mem-base register");
        return;
    }
    if (p == -2)
        gpr_rsp(&c->a, 1, 0x89, from, int_home_off(idx));
    else if (p != from) // self-move is a no-op
        mov_rr(&c->a, 1, p, from);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Return a phys GPR holding EIR INT reg idx's CURRENT value — either the pinned phys reg
// itself or `scratch` after a flags-preserving load (base reads as 0). Never written through.
static int int_operand(Ctx* c, unsigned idx, int scratch) {
    int is_base;
    int p = int_phys(c, idx, &is_base);
    if (!is_base && p >= 0)
        return p;
    load_int_reg(c, scratch, idx); // handles base + home
    return scratch;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Physical GPR to compute an INT result in: the destination itself when it is a phys reg
// (dst-direct, issue #74), else S0G. Pair with int_result_store, a no-op in the dst-direct
// case. Only safe for lowerings that read every source before the first write of the result.
static int int_result_reg(Ctx* c, unsigned dst) {
    int is_base;
    int p = int_phys(c, dst, &is_base);
    if (is_base) {
        fail(c, "EIR op writes the pinned mem-base register");
        return S0G;
    }
    return p >= 0 ? p : S0G;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void int_result_store(Ctx* c, unsigned dst, int r) {
    if (r == S0G)
        store_int_reg(c, dst, S0G); // frame-homed destination
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Zero/sign-extend a 64-bit GPR value in-place from `bits` width.
static void zext_reg(Ctx* c, int r, unsigned bits) {
    if (bits >= 64)
        return;
    if (bits == 32) {
        mov_rr(&c->a, 0, r, r); // 32-bit mov clears the high half
    } else {
        alu_ri(&c->a, 1, 4, r, (uint32_t)width_mask(bits)); // and r, mask
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void sext_reg(Ctx* c, int r, unsigned bits) {
    if (bits >= 64)
        return;
    if (bits == 32) {
        movsxd(&c->a, r, r);
    } else {
        shift_imm(&c->a, 1, 4, r, (uint8_t)(64 - bits)); // shl
        shift_imm(&c->a, 1, 7, r, (uint8_t)(64 - bits)); // sar
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void mask_reg(Ctx* c, int r, unsigned bits) {
    zext_reg(c, r, bits);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// FP / vector operand access

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// movss/movsd x, [rip+pool]: one instruction, upper lanes zeroed by the load form — replaces
// the movabs+movq GPR round-trip (issue #74).
static void set_xmm_const(Ctx* c, int x, uint64_t bits, int is32) {
    JV128 v = { is32 ? (bits & 0xffffffffu) : bits, 0 };
    sse_pool(c, is32 ? 0xF3 : 0xF2, 0x10, x, v);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Copy VEC register `regidx` low 64 bits into scratch xmm `into` (scalar use).
static void load_vec_reg(Ctx* c, int into, unsigned regidx) {
    if (regidx >= NINT_SLOT) {
        fail(c, "EIR VEC register index exceeds x64 backend budget");
        return;
    }
    movaps_rr(&c->a, into, (int)regidx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Read a v128 constant from the module pool (compile-time). Overrun-flags the cursor on a bad
// index, mirroring the interpreter's imm_v128.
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
// Materialize a 128-bit constant into a frame slot (via S0G).
static void store_v128_to_frame(Ctx* c, JV128 v, int32_t off) {
    mov_ri(&c->a, 1, S0G, v.lo);
    gpr_rsp(&c->a, 1, 0x89, S0G, off);
    mov_ri(&c->a, 1, S0G, v.hi);
    gpr_rsp(&c->a, 1, 0x89, S0G, off + 8);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Materialize a 128-bit constant into xmm `x`: one rip-relative movups.
static void set_xmm_v128(Ctx* c, int x, JV128 v) {
    sse_pool(c, 0x00, 0x10, x, v);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Put a full 128-bit vector operand (register or v128 pool constant) into xmm `into`. Unlike
// load_vec_reg this copies all 128 bits.
static void load_vec128(Ctx* c, int into, int is_imm, unsigned regidx, JV128 imm) {
    if (is_imm) {
        set_xmm_v128(c, into, imm);
        return;
    }
    if (regidx >= NINT_SLOT) {
        fail(c, "EIR VEC register index exceeds x64 backend budget");
        return;
    }
    if (into != (int)regidx)
        movaps_rr(&c->a, into, (int)regidx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Save/restore of the pinned register file around calls (trimmed, issue #76)
//
// VEC saves are full 128-bit so vector state survives runtime call-outs. Only the current
// function's used-register counts are saved: the serializer guarantees every register named in
// a function's stream is below EirFuncEntry.int_regs/vec_regs (spill scratches bump the
// counts), so higher registers hold no live values across a call.

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void emit_save_all(Ctx* c) {
    int ni = c->cur_int_regs < NINT_SLOT ? (int)c->cur_int_regs : NINT_SLOT;
    int nv = c->cur_vec_regs < NINT_SLOT ? (int)c->cur_vec_regs : NINT_SLOT;
    for (int i = 0; i < ni; i++)
        gpr_rsp(&c->a, 1, 0x89, INT_SLOT[i], CSAVE_INT_OFF + i * 8);
    for (int i = 0; i < nv; i++)
        movups_store_rsp(&c->a, i, CSAVE_VEC_OFF + i * 16);
    // INT homes 12..13 need no copy: their frame slots ARE the live storage and nothing
    // between save and restore writes them.
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void emit_restore_all(Ctx* c) {
    int ni = c->cur_int_regs < NINT_SLOT ? (int)c->cur_int_regs : NINT_SLOT;
    int nv = c->cur_vec_regs < NINT_SLOT ? (int)c->cur_vec_regs : NINT_SLOT;
    for (int i = 0; i < ni; i++)
        gpr_rsp(&c->a, 1, 0x8B, INT_SLOT[i], CSAVE_INT_OFF + i * 8);
    for (int i = 0; i < nv; i++)
        movups_load_rsp(&c->a, i, CSAVE_VEC_OFF + i * 16);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static void emit_call_abs(Ctx* c, void* fn) {
    mov_ri(&c->a, 1, S0G, (uint64_t)(uintptr_t)fn);
    rex(&c->a, 0, 0, 0, S0G, 0);
    e8(&c->a, 0xFF);
    modrm(&c->a, 3, 2, S0G); // call r11
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Instruction lowering helpers

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static int icmp_signed(uint8_t pred) {
    return pred == EIR_ICMP_SGT || pred == EIR_ICMP_SGE || pred == EIR_ICMP_SLT || pred == EIR_ICMP_SLE;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static int icmp_cc(uint8_t pred) {
    switch (pred) {
        case EIR_ICMP_EQ:
            return 4; // e
        case EIR_ICMP_NE:
            return 5;
        case EIR_ICMP_UGT:
            return 7; // a
        case EIR_ICMP_UGE:
            return 3; // ae
        case EIR_ICMP_ULT:
            return 2; // b
        case EIR_ICMP_ULE:
            return 6; // be
        case EIR_ICMP_SGT:
            return 15; // g
        case EIR_ICMP_SGE:
            return 13; // ge
        case EIR_ICMP_SLT:
            return 12; // l
        case EIR_ICMP_SLE:
            return 14; // le
        default:
            return 4;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Set flags for an integer compare and return the condition code to test. 32/64-bit compares
// run on the pinned operands in place (a 32-bit cmp IS the 32-bit compare, signed or not);
// narrower widths extend into scratch first, exactly like the interpreter's zext/sext.
static int emit_icmp_flags(Ctx* c, uint8_t pred, unsigned oty_bits, unsigned a_reg, int b_is_imm, unsigned b_reg,
                           uint64_t b_imm) {
    int sgn = icmp_signed(pred);
    if (oty_bits == 32 || oty_bits == 64) {
        int w = (oty_bits == 64);
        // The preceding instruction compared the same operands and nothing since touched
        // flags or either operand — reuse its EFLAGS instead of re-emitting the cmp
        // (issue #76). Any predicate may consume them; only the condition code differs.
        if (c->lastcmp_prev.valid && c->lastcmp_prev.bits == oty_bits && c->lastcmp_prev.a_reg == a_reg
            && c->lastcmp_prev.b_is_imm == b_is_imm
            && (b_is_imm ? c->lastcmp_prev.b_imm == b_imm : c->lastcmp_prev.b_reg == b_reg)) {
            c->lastcmp = c->lastcmp_prev; // flags stay live for a third consumer
            return icmp_cc(pred);
        }
        int ap = int_operand(c, a_reg, S0G);
        if (b_is_imm) {
            if (!w || (int64_t)(int32_t)b_imm == (int64_t)b_imm) {
                alu_ri(&c->a, w, 7, ap, (uint32_t)b_imm); // cmp reg, imm32
            } else {
                load_int_imm(c, S1G, b_imm);
                cmp_rr(&c->a, w, ap, S1G);
            }
        } else {
            int bp = int_operand(c, b_reg, S1G);
            cmp_rr(&c->a, w, ap, bp);
        }
        c->lastcmp.valid = 1;
        c->lastcmp.bits = oty_bits;
        c->lastcmp.a_reg = a_reg;
        c->lastcmp.b_is_imm = b_is_imm;
        c->lastcmp.b_reg = b_reg;
        c->lastcmp.b_imm = b_imm;
        return icmp_cc(pred);
    }
    // a -> r11
    load_int_reg(c, S0G, a_reg);
    if (sgn)
        sext_reg(c, S0G, oty_bits);
    else
        zext_reg(c, S0G, oty_bits);
    // b -> rcx
    if (b_is_imm)
        load_int_imm(c, S1G, b_imm);
    else
        load_int_reg(c, S1G, b_reg);
    if (sgn)
        sext_reg(c, S1G, oty_bits);
    else
        zext_reg(c, S1G, oty_bits);
    cmp_rr(&c->a, 1, S0G, S1G);
    return icmp_cc(pred);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Emit an icmp boolean into physical GPR `dst_phys` (result 0/1). dst_phys may BE rcx or r11
// (they are dead after the setcc).
static void emit_icmp(Ctx* c, uint8_t pred, unsigned oty_bits, unsigned a_reg, int b_is_imm, unsigned b_reg,
                      uint64_t b_imm, int dst_phys) {
    int cc = emit_icmp_flags(c, pred, oty_bits, a_reg, b_is_imm, b_reg, b_imm);
    setcc(&c->a, cc, dst_phys);
    movzx8(&c->a, dst_phys, dst_phys);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// fcmp predicate -> (imm8, swap, combine). combine: 0 none, 1 OR second, 2 AND.
static void fcmp_plan(uint8_t pred, int* imm, int* swap, int* combine, int* imm2, int* constval) {
    *swap = 0;
    *combine = 0;
    *imm2 = 0;
    *constval = -1;
    switch (pred) {
        case EIR_FCMP_OEQ:
            *imm = 0;
            break;
        case EIR_FCMP_OGT:
            *imm = 1;
            *swap = 1;
            break;
        case EIR_FCMP_OGE:
            *imm = 2;
            *swap = 1;
            break;
        case EIR_FCMP_OLT:
            *imm = 1;
            break;
        case EIR_FCMP_OLE:
            *imm = 2;
            break;
        case EIR_FCMP_UNO:
            *imm = 3;
            break;
        case EIR_FCMP_ORD:
            *imm = 7;
            break;
        case EIR_FCMP_UNE:
            *imm = 4;
            break;
        case EIR_FCMP_UGT:
            *imm = 6;
            break; // nle
        case EIR_FCMP_UGE:
            *imm = 5;
            break; // nlt
        case EIR_FCMP_ULT:
            *imm = 6;
            *swap = 1;
            break;
        case EIR_FCMP_ULE:
            *imm = 5;
            *swap = 1;
            break;
        case EIR_FCMP_UEQ:
            *imm = 0;
            *combine = 1;
            *imm2 = 3;
            break; // eq OR unord
        case EIR_FCMP_ONE:
            *imm = 4;
            *combine = 2;
            *imm2 = 7;
            break; // neq AND ord
        case EIR_FCMP_FALSE:
            *constval = 0;
            *imm = 0;
            break;
        case EIR_FCMP_TRUE:
            *constval = 1;
            *imm = 0;
            break;
        default:
            *imm = 0;
            break;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Scalar fcmp boolean into GPR `dst` (0/1). lhs/rhs already in S0X/S1X order pre-swap; is32
// selects cmpss/cmpsd. Uses xmm12/13 as compare scratch.
static void emit_fcmp_bool(Ctx* c, uint8_t pred, int is32, int dst) {
    int imm, swap, comb, imm2, cval;
    fcmp_plan(pred, &imm, &swap, &comb, &imm2, &cval);
    if (cval >= 0) {
        mov_ri(&c->a, 1, dst, (uint64_t)cval);
        return;
    }
    int lhs = swap ? S1X : S0X, rhs = swap ? S0X : S1X;
    uint8_t pfx = is32 ? 0xF3 : 0xF2;
    if (comb) {
        movaps_rr(&c->a, 12, lhs);
        sse_rr_imm(&c->a, pfx, 0xC2, 12, rhs, (uint8_t)imm);
        movaps_rr(&c->a, 13, lhs);
        sse_rr_imm(&c->a, pfx, 0xC2, 13, rhs, (uint8_t)imm2);
        if (comb == 1)
            sse_rr(&c->a, is32 ? 0x00 : 0x66, 0, 0x56, 12, 13); // orps/orpd
        else
            sse_rr(&c->a, is32 ? 0x00 : 0x66, 0, 0x54, 12, 13); // andps/andpd
        sse_rr(&c->a, is32 ? 0x00 : 0x66, 0, 0x50, dst, 12);    // movmskps/pd
    } else {
        movaps_rr(&c->a, 12, lhs);
        sse_rr_imm(&c->a, pfx, 0xC2, 12, rhs, (uint8_t)imm);
        sse_rr(&c->a, is32 ? 0x00 : 0x66, 0, 0x50, dst, 12);
    }
    alu_ri(&c->a, 1, 4, dst, 1); // and dst, 1
}

// Declared here; defined after the lowering it recurses into is available.
static int compile_block_range(Ctx* c, Cur* co, Cur* cr, Cur* ci, uint32_t blk);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Block pre-scan (mirror of the interpreter's build_blocks): find each basic block's start
// offsets in the three streams by decoding structural bytes.

static int decode_advance(Ctx* c, Cur* co, Cur* cr, Cur* ci, int* is_term);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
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
// decode-only wrapper for the block scan.
static int decode_advance(Ctx* c, Cur* co, Cur* cr, Cur* ci, int* is_term) {
    return lower_one(c, co, cr, ci, 0, 0, is_term);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Compile every instruction of a block until (and including) its terminator.
static int compile_block_range(Ctx* c, Cur* co, Cur* cr, Cur* ci, uint32_t blk) {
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

// Phi-move batching: a run of MOV/MOV_IMM before the terminator is a parallel copy. Moves are
// recorded, then at the terminator emitted all-reads-before-all-writes, which is correct for
// any permutation or cycle.
typedef struct {
    int is_vec;
    int is_v128;  // full 128-bit copy (vector-typed move)
    unsigned dst; // EIR register index
    int src_is_imm;
    unsigned src;    // source EIR reg (when !imm)
    uint64_t imm;    // immediate bits (int or fp lane 0)
    uint64_t imm_hi; // immediate high lane(s), v128 only
    EirType ty;
} Mov;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Emit one phi move register-direct (no frame staging).
static int emit_phi_move_direct(Ctx* c, const Mov* m) {
    if (m->is_v128) {
        if (m->dst >= NINT_SLOT)
            return fail(c, "phi vec dst exceeds budget");
        if (m->src_is_imm) {
            JV128 v = { m->imm, m->imm_hi };
            set_xmm_v128(c, (int)m->dst, v);
        } else {
            if (m->src >= NINT_SLOT)
                return fail(c, "phi vec src exceeds budget");
            if (m->src != m->dst)
                movaps_rr(&c->a, (int)m->dst, (int)m->src);
        }
    } else if (m->is_vec) {
        if (m->dst >= NINT_SLOT)
            return fail(c, "phi vec dst exceeds budget");
        if (m->src_is_imm) {
            set_xmm_const(c, (int)m->dst, m->imm, m->ty == EIR_T_F32);
        } else {
            if (m->src >= NINT_SLOT)
                return fail(c, "phi vec src exceeds budget");
            if (m->src != m->dst)
                movaps_rr(&c->a, (int)m->dst, (int)m->src);
        }
    } else {
        int r = int_result_reg(c, m->dst);
        if (c->failed)
            return -1;
        if (m->src_is_imm)
            load_int_imm(c, r, m->imm);
        else if (m->src != m->dst) // same-index self-copy is a no-op
            load_int_reg(c, r, m->src);
        else
            return 0;
        int_result_store(c, m->dst, r);
    }
    return c->failed ? -1 : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static int flush_phi(Ctx* c, Mov* mv, unsigned n) {
    // Emit register-direct in a dependency-safe order: a move may go now if its destination
    // is not a source of any still-pending move (issue #74). Only a genuine cycle falls back
    // to the frame-staged two-phase copy below.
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
    // Cycle fallback: frame-stage the remaining subset.
    // Phase 1: read every source, store to its phi slot.
    for (unsigned k = 0; k < n; k++) {
        if (done[k])
            continue;
        int32_t slot = PHI_OFF + (int)k * 16;
        if (mv[k].is_v128) {
            if (mv[k].src_is_imm) {
                JV128 v = { mv[k].imm, mv[k].imm_hi };
                store_v128_to_frame(c, v, slot);
            } else {
                if (mv[k].src >= NINT_SLOT)
                    return fail(c, "phi vec src exceeds budget");
                movups_store_rsp(&c->a, (int)mv[k].src, slot);
            }
        } else if (mv[k].is_vec) {
            if (mv[k].src_is_imm) {
                int is32 = (mv[k].ty == EIR_T_F32);
                set_xmm_const(c, S0X, mv[k].imm, is32);
                sse_rsp(&c->a, 0xF2, 0, 0x11, S0X, slot);
            } else {
                load_vec_reg(c, S0X, mv[k].src);
                sse_rsp(&c->a, 0xF2, 0, 0x11, S0X, slot);
            }
        } else {
            if (mv[k].src_is_imm)
                load_int_imm(c, S0G, mv[k].imm);
            else
                load_int_reg(c, S0G, mv[k].src);
            gpr_rsp(&c->a, 1, 0x89, S0G, slot);
        }
        if (c->failed)
            return -1;
    }
    // Phase 2: load each phi slot into its destination. A scalar VEC copy loads only the low
    // 64 bits (the destination's high lane is not part of the value); a v128 copy moves all 128.
    for (unsigned k = 0; k < n; k++) {
        if (done[k])
            continue;
        int32_t slot = PHI_OFF + (int)k * 16;
        if (mv[k].is_v128) {
            if (mv[k].dst >= NINT_SLOT)
                return fail(c, "phi vec dst exceeds budget");
            movups_load_rsp(&c->a, (int)mv[k].dst, slot);
        } else if (mv[k].is_vec) {
            if (mv[k].dst >= NINT_SLOT)
                return fail(c, "phi vec dst exceeds budget");
            sse_rsp(&c->a, 0xF2, 0, 0x10, (int)mv[k].dst, slot);
        } else {
            gpr_rsp(&c->a, 1, 0x8B, S0G, slot);
            store_int_reg(c, mv[k].dst, S0G);
            if (c->failed)
                return -1;
        }
    }
    return 0;
}

// ---- FMT_VAL: packed 128-bit vector value ops (v2, the Oidos SSE2 path) ---
// Decode already happened in lower_one (operand descriptors passed in).
typedef struct {
    int is_imm;
    unsigned reg;
    JV128 vimm;
} VecSrc;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Packed two-operand op computed into dst directly (issue #74): the only case needing scratch
// is a non-commutative op whose dst aliases the second source. Immediate operands fold as
// rip-relative pool memory operands (16-aligned).
static void vec_binop_dst(Ctx* c, uint8_t pfx, uint8_t opc, unsigned dst, const VecSrc* a, const VecSrc* b,
                          int commut) {
    int dx = (int)dst;
    int a_r = a->is_imm ? -1 : (int)a->reg;
    int b_r = b->is_imm ? -1 : (int)b->reg;
    if (b_r == dx && a_r != dx) {
        if (commut) {
            if (a_r >= 0)
                sse_rr(&c->a, pfx, 0, opc, dx, a_r);
            else
                sse_pool(c, pfx, opc, dx, a->vimm);
            return;
        }
        load_vec128(c, S0X, a->is_imm, a->is_imm ? 0 : a->reg, a->vimm);
        sse_rr(&c->a, pfx, 0, opc, S0X, dx);
        movaps_rr(&c->a, dx, S0X);
        return;
    }
    load_vec128(c, dx, a->is_imm, a->is_imm ? 0 : a->reg, a->vimm); // no-op when dst==a
    if (b_r >= 0)
        sse_rr(&c->a, pfx, 0, opc, dx, b_r);
    else
        sse_pool(c, pfx, opc, dx, b->vimm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static int lower_vec_val(Ctx* c, EirOp op, EirType rty, EirType aux, unsigned dst, VecSrc* src, unsigned nsrc) {
    unsigned lanes = eir_vec_lanes(rty);
    EirType elem = eir_vec_elem(rty);
    unsigned ebits = type_bits(elem);
    if (dst >= NINT_SLOT)
        return fail(c, "EIR vector dst register over budget");
    for (unsigned k = 0; k < nsrc; k++)
        if (!src[k].is_imm && src[k].reg >= NINT_SLOT)
            return fail(c, "EIR VEC register index exceeds x64 backend budget");
    int half = (eir_vec_bits(rty) == 64); // v2f32: zero the high 64 after packed ops

    switch (op) {
        case EIR_OP_FADD:
        case EIR_OP_FSUB:
        case EIR_OP_FMUL:
        case EIR_OP_FDIV:
        case EIR_OP_FMIN:
        case EIR_OP_FMAX: {
            // addpd/subpd/mulpd/divpd (66 0F 58/5C/59/5E) or the ps forms: the interpreter's
            // lane-by-lane element-precision arithmetic is exactly what these do. The v2f32
            // half-register form goes through scratch to zero the upper lane.
            // minpd/maxpd (66 0F 5D/5F) are, like sub/div, non-commutative: the hardware
            // returns the SECOND operand on an unordered or equal lane, which is exactly
            // EIR_OP_FMIN/FMAX.
            uint8_t opc = (op == EIR_OP_FADD)   ? 0x58
                          : (op == EIR_OP_FSUB) ? 0x5C
                          : (op == EIR_OP_FMUL) ? 0x59
                          : (op == EIR_OP_FMIN) ? 0x5D
                          : (op == EIR_OP_FMAX) ? 0x5F
                                                : 0x5E;
            uint8_t pfx = (ebits == 64) ? 0x66 : 0x00;
            if (!half) {
                vec_binop_dst(c, pfx, opc, dst, &src[0], &src[1], op == EIR_OP_FADD || op == EIR_OP_FMUL);
            } else {
                load_vec128(c, S0X, src[0].is_imm, src[0].reg, src[0].vimm);
                load_vec128(c, S1X, src[1].is_imm, src[1].reg, src[1].vimm);
                sse_rr(&c->a, pfx, 0, opc, S0X, S1X);
                movq_clear_hi(&c->a, (int)dst, S0X); // lanes 0..1 only; hi = 0 (interp res hi=0)
            }
            break;
        }
        case EIR_OP_FNEG: {
            // xorps with a pooled per-lane sign mask (one rip-relative load).
            JV128 m;
            m.lo = (ebits == 64) ? 0x8000000000000000ull : 0x8000000080000000ull;
            m.hi = m.lo;
            if (!half) {
                load_vec128(c, (int)dst, src[0].is_imm, src[0].reg, src[0].vimm);
                sse_pool(c, 0x00, 0x57, (int)dst, m); // xorps dst, [pool]
            } else {
                load_vec128(c, S0X, src[0].is_imm, src[0].reg, src[0].vimm);
                sse_pool(c, 0x00, 0x57, S0X, m);
                movq_clear_hi(&c->a, (int)dst, S0X);
            }
            break;
        }
        case EIR_OP_FPTRUNC: {
            // cvtpd2ps: v2f64 -> v2f32 in the low 64 bits, upper zeroed — matching the
            // interpreter's res = {0,0} + lanes 0..1 write.
            if (aux != EIR_T_V2F64 || rty != EIR_T_V2F32)
                return fail(c, "EIR packed fptrunc with unexpected types");
            load_vec128(c, S0X, src[0].is_imm, src[0].reg, src[0].vimm);
            sse_rr(&c->a, 0x66, 0, 0x5A, (int)dst, S0X); // cvtpd2ps
            break;
        }
        case EIR_OP_FPEXT: {
            if (aux != EIR_T_V2F32 || rty != EIR_T_V2F64)
                return fail(c, "EIR packed fpext with unexpected types");
            load_vec128(c, S0X, src[0].is_imm, src[0].reg, src[0].vimm);
            sse_rr(&c->a, 0x00, 0, 0x5A, (int)dst, S0X); // cvtps2pd
            break;
        }
        case EIR_OP_AND:
        case EIR_OP_OR:
        case EIR_OP_XOR: {
            uint8_t opc = (op == EIR_OP_AND) ? 0x54 : (op == EIR_OP_OR) ? 0x56 : 0x57;
            if (!half) {
                vec_binop_dst(c, 0x00, opc, dst, &src[0], &src[1], 1); // andps/orps/xorps
                break;
            }
            load_vec128(c, S0X, src[0].is_imm, src[0].reg, src[0].vimm);
            load_vec128(c, S1X, src[1].is_imm, src[1].reg, src[1].vimm);
            sse_rr(&c->a, 0x00, 0, opc, S0X, S1X); // andps/orps/xorps (lane-agnostic)
            movq_clear_hi(&c->a, (int)dst, S0X);
            break;
        }
        case EIR_OP_SELECT: {
            // Per-lane blend (mask & a) | (~mask & b) via andps/andnps/orps, which the
            // interpreter mirrors bit-for-bit. mask=src0, a=src1, b=src2. Blend into dst
            // directly unless a data source lives there — the mask may, it is consumed by
            // the first write.
            int t = 12;
            if (!half && !(!src[1].is_imm && src[1].reg == dst) && !(!src[2].is_imm && src[2].reg == dst))
                t = (int)dst;
            load_vec128(c, t, src[0].is_imm, src[0].reg, src[0].vimm); // t = mask
            movaps_rr(&c->a, 13, t);                                   // xmm13 = mask copy
            if (src[1].is_imm)
                sse_pool(c, 0x00, 0x54, t, src[1].vimm); // t = mask & a
            else
                sse_rr(&c->a, 0x00, 0, 0x54, t, (int)src[1].reg);
            if (src[2].is_imm)
                sse_pool(c, 0x00, 0x55, 13, src[2].vimm); // andnps: xmm13 = ~mask & b
            else
                sse_rr(&c->a, 0x00, 0, 0x55, 13, (int)src[2].reg);
            sse_rr(&c->a, 0x00, 0, 0x56, t, 13); // orps
            if (half)
                movq_clear_hi(&c->a, (int)dst, 12);
            else if (t != (int)dst)
                movaps_rr(&c->a, (int)dst, 12);
            break;
        }
        case EIR_OP_BITCAST: {
            // Vector<->vector bitcast is a raw 128-bit copy (dst-direct).
            load_vec128(c, (int)dst, src[0].is_imm, src[0].reg, src[0].vimm);
            break;
        }
        case EIR_OP_SEXT:
        case EIR_OP_ZEXT: {
            // In-corpus this is always identity: map_type already carries <N x i1> masks at
            // the destination lane width. A genuine lane-width change has no cheap SSE2 form,
            // so it stays a hard error until a corpus bin needs it.
            unsigned src_ebits = type_bits(eir_vec_elem(aux));
            if (src_ebits != ebits)
                return fail(c, "EIR packed sext/zext with lane-width change not supported by x64 backend");
            load_vec128(c, (int)dst, src[0].is_imm, src[0].reg, src[0].vimm);
            break;
        }
        default:
            return fail(c, "unhandled EIR packed vector value op in x64 backend");
    }
    (void)lanes;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Full lowering of one instruction.
static int lower_one(Ctx* c, Cur* co, Cur* cr, Cur* ci, int emit, uint32_t blk, int* is_term) {
    *is_term = 0;

    // Roll the compare-flags state forward: only the compare set by the IMMEDIATELY preceding
    // instruction is reusable (issue #76).
    c->lastcmp_prev = c->lastcmp;
    c->lastcmp.valid = 0;

    // Handle a phi-move run specially so we can batch it as a parallel copy.
    uint8_t opb = cur_u8(co);
    if (opb >= EIR_OP_COUNT)
        return fail(c, "unknown EIR opcode");
    EirOp op = (EirOp)opb;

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
            // Peek next opcode: continue only while still in the move run.
            if (co->p >= co->end)
                break;
            uint8_t nx = *co->p;
            if (nx != EIR_OP_MOV && nx != EIR_OP_MOV_IMM)
                break;
            co->p++;
            op = (EirOp)nx;
        }
        if (emit) {
            if (flush_phi(c, mv, n) < 0)
                return -1;
        }
        // Not a terminator; caller loops to compile the real terminator next.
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

            // Packed vector value op: every operand is a 128-bit register value or a v128 pool
            // immediate (mirrors the interpreter's early vec branch).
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

            // Decode operands: build a per-source descriptor.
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
            if (rvec && dst >= NINT_SLOT)
                return fail(c, "EIR value dst vec register over budget");

            // --- integer binary ops (dst-direct, issue #74) ---
            int int_alu = (op == EIR_OP_ADD || op == EIR_OP_SUB || op == EIR_OP_MUL || op == EIR_OP_AND
                           || op == EIR_OP_OR || op == EIR_OP_XOR);
            if (int_alu) {
                int sz = (wbits <= 32) ? 0 : 1;
                uint8_t rr_opc = (op == EIR_OP_ADD)   ? 0x01
                                 : (op == EIR_OP_SUB) ? 0x29
                                 : (op == EIR_OP_AND) ? 0x21
                                 : (op == EIR_OP_OR)  ? 0x09
                                                      : 0x31; // XOR (MUL handled apart)
                int ri_ext = (op == EIR_OP_ADD)   ? 0
                             : (op == EIR_OP_SUB) ? 5
                             : (op == EIR_OP_AND) ? 4
                             : (op == EIR_OP_OR)  ? 1
                                                  : 6;
                int commut = (op != EIR_OP_SUB);
                int r = int_result_reg(c, dst); // dphys or S0G (frame-homed dst)
                if (c->failed)
                    return -1;
                int isb0 = 0, isb1 = 0;
                int a_phys = src[0].is_imm ? -3 : int_phys(c, src[0].reg, &isb0);
                int b_phys = src[1].is_imm ? -3 : int_phys(c, src[1].reg, &isb1);
                int a_alias = (!src[0].is_imm && !isb0 && a_phys == r);
                int b_alias = (!src[1].is_imm && !isb1 && b_phys == r);
                // 32-bit ADD with the destination off both sources folds to one lea
                // (issue #76): lea reads before it writes, and the 32-bit form
                // truncates+zero-extends like the interpreter's mask.
                if (op == EIR_OP_ADD && wbits == 32 && r != S0G && !a_alias && !b_alias) {
                    if (a_phys >= 0 && b_phys >= 0) {
                        lea32_bis(&c->a, r, a_phys, b_phys, 0);
                        return 0;
                    }
                    if (a_phys >= 0 && src[1].is_imm) {
                        lea32_bd(&c->a, r, a_phys, (int32_t)(uint32_t)src[1].ival);
                        return 0;
                    }
                    if (b_phys >= 0 && src[0].is_imm) {
                        lea32_bd(&c->a, r, b_phys, (int32_t)(uint32_t)src[0].ival);
                        return 0;
                    }
                }
                if (b_alias && !a_alias && !commut) {
                    // dst == b for sub: stage b, then dst = a - b.
                    mov_rr(&c->a, 1, S1G, r);
                    if (src[0].is_imm)
                        load_int_imm(c, r, src[0].ival);
                    else
                        load_int_reg(c, r, src[0].reg);
                    alu_rr(&c->a, sz, 0x29, r, S1G);
                } else {
                    int rhs_is_imm = 0;
                    int rhs_reg = 0;
                    uint64_t rhs_imm = 0;
                    if (b_alias && !a_alias) {
                        // commutative with dst == b: fold a into dst instead.
                        if (src[0].is_imm) {
                            rhs_is_imm = 1;
                            rhs_imm = src[0].ival;
                        } else {
                            rhs_reg = int_operand(c, src[0].reg, S1G);
                        }
                    } else {
                        if (!a_alias) {
                            if (src[0].is_imm)
                                load_int_imm(c, r, src[0].ival);
                            else
                                load_int_reg(c, r, src[0].reg);
                        }
                        if (src[1].is_imm) {
                            rhs_is_imm = 1;
                            rhs_imm = src[1].ival;
                        } else {
                            rhs_reg = int_operand(c, src[1].reg, S1G);
                        }
                    }
                    if (rhs_is_imm) {
                        if (op == EIR_OP_MUL) {
                            load_int_imm(c, S1G, rhs_imm);
                            imul_rr(&c->a, sz, r, S1G);
                        } else if (sz == 0 || (int64_t)(int32_t)rhs_imm == (int64_t)rhs_imm) {
                            alu_ri(&c->a, sz, ri_ext, r, (uint32_t)rhs_imm);
                        } else {
                            load_int_imm(c, S1G, rhs_imm);
                            alu_rr(&c->a, sz, rr_opc, r, S1G);
                        }
                    } else if (op == EIR_OP_MUL) {
                        imul_rr(&c->a, sz, r, rhs_reg);
                    } else {
                        alu_rr(&c->a, sz, rr_opc, r, rhs_reg);
                    }
                }
                if (wbits < 32)
                    mask_reg(c, r, wbits);
                int_result_store(c, dst, r);
                return 0;
            }

            // --- shifts (dst-direct, issue #74) ---
            if (op == EIR_OP_SHL || op == EIR_OP_LSHR || op == EIR_OP_ASHR) {
                int r = int_result_reg(c, dst);
                if (c->failed)
                    return -1;
                int ext = (op == EIR_OP_SHL) ? 4 : (op == EIR_OP_LSHR ? 5 : 7);
                // i32 in-range immediate count needs no lead-in or trailing movs (issue #76):
                // register sources are already zero-extended (issue #74 invariant),
                // immediates mask at load, and the hardware re-zero-extends the result.
                // Counts 32..63 keep the 64-bit path — the interpreter shifts by count&63,
                // which a 32-bit form would mis-mask to count&31.
                if (wbits == 32 && src[1].is_imm && (src[1].ival & 63) < 32) {
                    uint8_t cnt = (uint8_t)(src[1].ival & 63);
                    if (src[0].is_imm)
                        load_int_imm(c, r, src[0].ival & width_mask(32));
                    else
                        load_int_reg(c, r, src[0].reg);
                    if (cnt)
                        shift_imm(&c->a, 0, ext, r, cnt);
                    int_result_store(c, dst, r);
                    return 0;
                }
                // Read the count into rcx BEFORE the value write can clobber a count living in
                // the destination register. The hardware masks a 64-bit count to 63, matching
                // the interpreter's count & 63, so no explicit and (issue #76).
                if (!src[1].is_imm)
                    load_int_reg(c, S1G, src[1].reg);
                // value -> r, extended to width. For LSHR, immediates mask at load and 32-bit
                // register values are already zero-extended (issue #74); narrower ones extend.
                if (src[0].is_imm)
                    load_int_imm(c, r, op == EIR_OP_LSHR ? (src[0].ival & width_mask(wbits)) : src[0].ival);
                else
                    load_int_reg(c, r, src[0].reg);
                if (op == EIR_OP_LSHR && !src[0].is_imm && wbits != 32 && wbits != 64)
                    zext_reg(c, r, wbits);
                else if (op == EIR_OP_ASHR)
                    sext_reg(c, r, wbits);
                if (src[1].is_imm)
                    shift_imm(&c->a, 1, ext, r, (uint8_t)(src[1].ival & 63));
                else
                    shift_cl(&c->a, 1, ext, r);
                // LSHR of a value already zero-extended to wbits cannot set bits above wbits,
                // so the trailing mask is dead (issue #76).
                if (op != EIR_OP_LSHR)
                    mask_reg(c, r, wbits);
                int_result_store(c, dst, r);
                return 0;
            }

            // --- funnel shifts (llvm.fshl/fshr; kklangzeug's rol/ror) ---
            if (op == EIR_OP_FSHL || op == EIR_OP_FSHR) {
                unsigned w = wbits ? wbits : 1;
                // fshl: s==0 -> a, else (a<<s)|(b>>(w-s)). fshr: s==0 -> b, else
                // (a<<(w-s))|(b>>s). The "other" operand shifts in a frame slot (shift m64, cl).
                int primary = (op == EIR_OP_FSHL) ? 0 : 1; // operand that ends in S0G
                int other = 1 - primary;
                // other (zext) -> VTMP0
                if (src[other].is_imm)
                    load_int_imm(c, S0G, src[other].ival);
                else
                    load_int_reg(c, S0G, src[other].reg);
                zext_reg(c, S0G, w);
                gpr_rsp(&c->a, 1, 0x89, S0G, VTMP0_OFF);
                // primary (zext) -> S0G
                if (src[primary].is_imm)
                    load_int_imm(c, S0G, src[primary].ival);
                else
                    load_int_reg(c, S0G, src[primary].reg);
                zext_reg(c, S0G, w);
                // shift count s = src2 mod w (w is a power of two) -> rcx
                if (src[2].is_imm)
                    load_int_imm(c, S1G, src[2].ival);
                else
                    load_int_reg(c, S1G, src[2].reg);
                alu_ri(&c->a, 1, 4, S1G, w - 1); // and rcx, w-1
                test_rr(&c->a, 1, S1G);
                e8(&c->a, 0x74); // jz Lzero (rel8)
                size_t jz_at = c->a.len;
                e8(&c->a, 0);
                if (op == EIR_OP_FSHL) {
                    shift_cl(&c->a, 1, 4, S0G); // shl a, cl
                    neg_r(&c->a, 1, S1G);
                    alu_ri(&c->a, 1, 0, S1G, w);           // rcx = w - s
                    gpr_rsp(&c->a, 1, 0xD3, 5, VTMP0_OFF); // shr qword [rsp+VTMP0], cl
                } else {
                    shift_cl(&c->a, 1, 5, S0G); // shr b, cl
                    neg_r(&c->a, 1, S1G);
                    alu_ri(&c->a, 1, 0, S1G, w);           // rcx = w - s
                    gpr_rsp(&c->a, 1, 0xD3, 4, VTMP0_OFF); // shl qword [rsp+VTMP0], cl
                }
                gpr_rsp(&c->a, 1, 0x0B, S0G, VTMP0_OFF); // or S0G, [rsp+VTMP0]
                c->a.buf[jz_at] = (uint8_t)(c->a.len - (jz_at + 1));
                // s==0 falls through with S0G == primary operand — exactly the fshl->a /
                // fshr->b zero-shift semantics.
                mask_reg(c, S0G, wbits);
                store_int_reg(c, dst, S0G);
                return 0;
            }

            // --- integer divide / remainder (rax/rdx dance, zero-divisor -> 0) ---
            if (op == EIR_OP_UDIV || op == EIR_OP_SDIV || op == EIR_OP_UREM || op == EIR_OP_SREM) {
                int sgn = (op == EIR_OP_SDIV || op == EIR_OP_SREM);
                int want_rem = (op == EIR_OP_UREM || op == EIR_OP_SREM);
                // a -> r11, b -> rcx, extended per signedness at rty width to match the
                // interpreter's zext_to/sext_of before the 64-bit divide.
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
                // rax/rdx are pinned EIR regs — stash them around the divide.
                gpr_rsp(&c->a, 1, 0x89, 0, VTMP0_OFF);     // save rax
                gpr_rsp(&c->a, 1, 0x89, 2, VTMP0_OFF + 8); // save rdx
                test_rr(&c->a, 1, S1G);
                e8(&c->a, 0x74); // jz Lzero
                size_t jz_at = c->a.len;
                e8(&c->a, 0);
                mov_rr(&c->a, 1, 0, S0G); // rax = a
                if (sgn) {
                    rex(&c->a, 1, 0, 0, 0, 0);
                    e8(&c->a, 0x99); // cqo
                    rex(&c->a, 1, 0, 0, S1G, 0);
                    e8(&c->a, 0xF7);
                    modrm(&c->a, 3, 7, S1G); // idiv rcx
                } else {
                    alu_rr(&c->a, 0, 0x31, 2, 2); // xor edx, edx
                    rex(&c->a, 1, 0, 0, S1G, 0);
                    e8(&c->a, 0xF7);
                    modrm(&c->a, 3, 6, S1G); // div rcx
                }
                mov_rr(&c->a, 1, S0G, want_rem ? 2 : 0); // result -> r11
                e8(&c->a, 0xEB);                         // jmp Ldone (rel8)
                size_t jmp_at = c->a.len;
                e8(&c->a, 0);
                c->a.buf[jz_at] = (uint8_t)(c->a.len - (jz_at + 1));
                alu_rr(&c->a, 1, 0x31, S0G, S0G); // Lzero: r11 = 0 (interp's guard)
                c->a.buf[jmp_at] = (uint8_t)(c->a.len - (jmp_at + 1));
                gpr_rsp(&c->a, 1, 0x8B, 0, VTMP0_OFF);     // restore rax
                gpr_rsp(&c->a, 1, 0x8B, 2, VTMP0_OFF + 8); // restore rdx
                mask_reg(c, S0G, wbits);
                store_int_reg(c, dst, S0G);
                return 0;
            }

            // --- float arithmetic (dst-direct, issue #74) ---
            if (op == EIR_OP_FADD || op == EIR_OP_FSUB || op == EIR_OP_FMUL || op == EIR_OP_FDIV || op == EIR_OP_FMIN
                || op == EIR_OP_FMAX) {
                int is32 = (rty == EIR_T_F32);
                uint8_t pfx = is32 ? 0xF3 : 0xF2;
                // minsd/maxsd (F2 0F 5D/5F) are non-commutative like sub/div: the second
                // operand wins an unordered or equal compare, which is the defined meaning of
                // EIR_OP_FMIN/FMAX.
                uint8_t opc = (op == EIR_OP_FADD)   ? 0x58
                              : (op == EIR_OP_FSUB) ? 0x5C
                              : (op == EIR_OP_FMUL) ? 0x59
                              : (op == EIR_OP_FMIN) ? 0x5D
                              : (op == EIR_OP_FMAX) ? 0x5F
                                                    : 0x5E;
                int commut = (op == EIR_OP_FADD || op == EIR_OP_FMUL);
                int dx = (int)dst;
                int a_reg = src[0].is_imm ? -1 : (int)src[0].reg;
                int b_reg = src[1].is_imm ? -1 : (int)src[1].reg;
                if (a_reg >= NINT_SLOT || b_reg >= NINT_SLOT)
                    return fail(c, "EIR VEC register index exceeds x64 backend budget");
                // The scalar op writes dst's low lane in place (hi preserved), so compute into
                // dst directly; scratch is needed only when dst aliases the second operand of
                // a non-commutative op.
                if (b_reg == dx && a_reg != dx) {
                    if (commut && a_reg >= 0) {
                        sse_rr(&c->a, pfx, 0, opc, dx, a_reg); // dst op= a
                    } else if (commut) {
                        JV128 v = { is32 ? (src[0].fbits & 0xffffffffu) : src[0].fbits, 0 };
                        sse_pool(c, pfx, opc, dx, v); // dst op= [pool imm a]
                    } else {
                        if (a_reg < 0)
                            set_xmm_const(c, S0X, src[0].fbits, is32);
                        else
                            movaps_rr(&c->a, S0X, a_reg);
                        sse_rr(&c->a, pfx, 0, opc, S0X, dx);
                        movaps_rr(&c->a, dx, S0X);
                    }
                } else {
                    if (a_reg < 0)
                        set_xmm_const(c, dx, src[0].fbits, is32);
                    else if (dx != a_reg)
                        movaps_rr(&c->a, dx, a_reg);
                    if (b_reg < 0) {
                        JV128 v = { is32 ? (src[1].fbits & 0xffffffffu) : src[1].fbits, 0 };
                        sse_pool(c, pfx, opc, dx, v); // dst op= [pool imm b]
                    } else {
                        sse_rr(&c->a, pfx, 0, opc, dx, b_reg);
                    }
                }
                return 0;
            }
            if (op == EIR_OP_FNEG) {
                int is32 = (rty == EIR_T_F32);
                int dx = (int)dst;
                uint64_t sign = is32 ? 0x80000000ull : 0x8000000000000000ull;
                if (src[0].is_imm) {
                    set_xmm_const(c, dx, src[0].fbits ^ sign, is32); // folded
                    return 0;
                }
                if ((int)src[0].reg >= NINT_SLOT)
                    return fail(c, "EIR VEC register index exceeds x64 backend budget");
                if (dx != (int)src[0].reg)
                    movaps_rr(&c->a, dx, (int)src[0].reg);
                // xorps dst, [pool {sign,0}]: flips only the low lane's sign.
                JV128 m = { sign, 0 };
                sse_pool(c, 0x00, 0x57, dx, m);
                return 0;
            }

            // --- select ---
            if (op == EIR_OP_SELECT) {
                // cond -> rcx; test low bit
                if (src[0].is_imm)
                    load_int_imm(c, S1G, src[0].ival);
                else
                    load_int_reg(c, S1G, src[0].reg);
                test_ri(&c->a, 1, S1G, 1);
                if (rvec) {
                    // xmm14 = false; if cond!=0 overwrite with true
                    if (src[2].is_imm)
                        set_xmm_const(c, S0X, src[2].fbits, rty == EIR_T_F32);
                    else
                        load_vec_reg(c, S0X, src[2].reg);
                    // jz over-true (rel8)
                    e8(&c->a, 0x74);
                    size_t patch = c->a.len;
                    e8(&c->a, 0);
                    if (src[1].is_imm)
                        set_xmm_const(c, S0X, src[1].fbits, rty == EIR_T_F32);
                    else
                        load_vec_reg(c, S0X, src[1].reg);
                    c->a.buf[patch] = (uint8_t)(c->a.len - (patch + 1));
                    movaps_rr(&c->a, (int)dst, S0X);
                } else {
                    // r11 = false; cmovne r11, true. Everything between the test_ri above and
                    // the cmovne MUST preserve flags — load_int_reg / load_int_imm /
                    // int_operand only emit movs, never xor. Immediates load width-masked so
                    // the result never carries sleb sign-extension above the value's width:
                    // the direct-index load/store form needs 32-bit values to stay
                    // zero-extended (issue #74).
                    if (src[2].is_imm)
                        load_int_imm(c, S0G, src[2].ival & width_mask(wbits));
                    else
                        load_int_reg(c, S0G, src[2].reg);
                    int tphys;
                    if (src[1].is_imm) {
                        load_int_imm(c, S1G, src[1].ival & width_mask(wbits)); // mov preserves flags
                        tphys = S1G;
                    } else {
                        tphys = int_operand(c, src[1].reg, S1G);
                    }
                    cmovcc(&c->a, 1, 5, S0G, tphys); // cmovne r11, tphys
                    if (wbits < 32)
                        mask_reg(c, S0G, wbits);
                    store_int_reg(c, dst, S0G);
                }
                return 0;
            }

            // --- casts / conversions ---
            switch (op) {
                case EIR_OP_SEXT: {
                    int r = int_result_reg(c, dst);
                    if (type_bits(aux) == 32) {
                        // movsxd straight from the source phys reg (issue #74).
                        int sp = int_operand(c, src[0].reg, r);
                        movsxd(&c->a, r, sp);
                    } else {
                        load_int_reg(c, r, src[0].reg);
                        sext_reg(c, r, type_bits(aux));
                    }
                    mask_reg(c, r, wbits);
                    int_result_store(c, dst, r);
                    return 0;
                }
                case EIR_OP_ZEXT: {
                    int r = int_result_reg(c, dst);
                    load_int_reg(c, r, src[0].reg);
                    // A 32-bit-typed source is already stored zero-extended (issue #74
                    // invariant), so no re-zeroing mov (issue #76).
                    if (type_bits(aux) != 32)
                        zext_reg(c, r, type_bits(aux));
                    int_result_store(c, dst, r);
                    return 0;
                }
                case EIR_OP_TRUNC:
                case EIR_OP_PTRTOINT:
                case EIR_OP_INTTOPTR: {
                    int r = int_result_reg(c, dst);
                    if (src[0].is_imm) {
                        load_int_imm(c, r, src[0].ival & width_mask(wbits)); // pre-masked
                    } else if (wbits == 32) {
                        // One 32-bit mov truncates and re-zero-extends (issue #76), replacing
                        // the mov64 + self-mov pair.
                        int isb;
                        int sp = int_phys(c, src[0].reg, &isb);
                        if (isb)
                            mov_ri(&c->a, 1, r, 0);
                        else if (sp == -2)
                            gpr_rsp(&c->a, 0, 0x8B, r, int_home_off(src[0].reg)); // 32-bit load zexts
                        else
                            mov_rr(&c->a, 0, r, sp);
                    } else {
                        load_int_reg(c, r, src[0].reg);
                        mask_reg(c, r, wbits);
                    }
                    int_result_store(c, dst, r);
                    return 0;
                }
                case EIR_OP_FREEZE: {
                    if (rvec) {
                        if (src[0].is_imm) {
                            set_xmm_const(c, (int)dst, src[0].fbits, rty == EIR_T_F32);
                        } else {
                            if (src[0].reg >= NINT_SLOT)
                                return fail(c, "EIR VEC register index exceeds x64 backend budget");
                            if ((int)src[0].reg != (int)dst)
                                movaps_rr(&c->a, (int)dst, (int)src[0].reg);
                        }
                    } else {
                        int r = int_result_reg(c, dst);
                        if (src[0].is_imm)
                            load_int_imm(c, r, src[0].ival);
                        else
                            load_int_reg(c, r, src[0].reg);
                        mask_reg(c, r, wbits);
                        int_result_store(c, dst, r);
                    }
                    return 0;
                }
                case EIR_OP_FPEXT: {
                    if (src[0].is_imm) {
                        set_xmm_const(c, (int)dst, src[0].fbits, 1);
                        sse_rr(&c->a, 0xF3, 0, 0x5A, (int)dst, (int)dst); // cvtss2sd
                    } else {
                        if (src[0].reg >= NINT_SLOT)
                            return fail(c, "EIR VEC register index exceeds x64 backend budget");
                        sse_rr(&c->a, 0xF3, 0, 0x5A, (int)dst, (int)src[0].reg);
                    }
                    return 0;
                }
                case EIR_OP_FPTRUNC: {
                    if (src[0].is_imm) {
                        set_xmm_const(c, (int)dst, src[0].fbits, 0);
                        sse_rr(&c->a, 0xF2, 0, 0x5A, (int)dst, (int)dst); // cvtsd2ss
                    } else {
                        if (src[0].reg >= NINT_SLOT)
                            return fail(c, "EIR VEC register index exceeds x64 backend budget");
                        sse_rr(&c->a, 0xF2, 0, 0x5A, (int)dst, (int)src[0].reg);
                    }
                    return 0;
                }
                case EIR_OP_SITOFP:
                case EIR_OP_UITOFP: {
                    // Convert straight off the pinned operand where the stored form already
                    // has the right extension (issue #76): 64-bit sources as-is, 32-bit
                    // unsigned by the issue-#74 zext invariant, 32-bit signed via one movsxd.
                    unsigned abits = type_bits(aux);
                    int sx;
                    if (abits == 64 || (op == EIR_OP_UITOFP && abits == 32)) {
                        sx = int_operand(c, src[0].reg, S0G);
                    } else if (op == EIR_OP_SITOFP && abits == 32) {
                        movsxd(&c->a, S0G, int_operand(c, src[0].reg, S0G));
                        sx = S0G;
                    } else {
                        load_int_reg(c, S0G, src[0].reg);
                        if (op == EIR_OP_SITOFP)
                            sext_reg(c, S0G, abits);
                        else
                            zext_reg(c, S0G, abits);
                        sx = S0G;
                    }
                    sse_rr(&c->a, 0xF2, 1, 0x2A, (int)dst, sx); // cvtsi2sd (64-bit src)
                    if (rty == EIR_T_F32)
                        sse_rr(&c->a, 0xF2, 0, 0x5A, (int)dst, (int)dst); // narrow to f32
                    return 0;
                }
                case EIR_OP_FPTOSI:
                case EIR_OP_FPTOUI: {
                    int is32 = (aux == EIR_T_F32);
                    int sx;
                    if (src[0].is_imm) {
                        set_xmm_const(c, S0X, src[0].fbits, is32);
                        sx = S0X;
                    } else {
                        if (src[0].reg >= NINT_SLOT)
                            return fail(c, "EIR VEC register index exceeds x64 backend budget");
                        sx = (int)src[0].reg;
                    }
                    // cvttsd2si / cvttss2si. FPTOSI of an i32-or-narrower result uses the
                    // 32-bit form so an out-of-range input saturates to the 0x80000000
                    // integer indefinite, matching LLVM's lowering and the interpreter's
                    // fptosi_x86 (issue #73). FPTOUI and 64-bit FPTOSI keep the 64-bit form —
                    // LLVM lowers fptoui i32 through the 64-bit convert.
                    int cvt_w = (op == EIR_OP_FPTOSI && wbits <= 32) ? 0 : 1;
                    int r = int_result_reg(c, dst);
                    sse_rr(&c->a, is32 ? 0xF3 : 0xF2, cvt_w, 0x2C, r, sx);
                    mask_reg(c, r, wbits);
                    int_result_store(c, dst, r);
                    return 0;
                }
                case EIR_OP_BITCAST: {
                    if (rvec) {
                        // int/imm -> xmm bits
                        if (src[0].is_imm) {
                            set_xmm_const(c, (int)dst, src[0].ival, rty == EIR_T_F32);
                        } else {
                            load_int_reg(c, S0G, src[0].reg);
                            if (rty == EIR_T_F32)
                                movd_x_g(&c->a, (int)dst, S0G);
                            else
                                movq_x_g(&c->a, (int)dst, S0G);
                        }
                    } else {
                        // fp/int -> gpr bits
                        int r = int_result_reg(c, dst);
                        if (src[0].is_imm) {
                            load_int_imm(c, r, src[0].ival);
                        } else if (eir_type_class(aux) == EIR_RC_VEC) {
                            if (src[0].reg >= NINT_SLOT)
                                return fail(c, "bitcast vec src over budget");
                            if (aux == EIR_T_F32)
                                movd_g_x(&c->a, r, (int)src[0].reg);
                            else
                                movq_g_x(&c->a, r, (int)src[0].reg);
                        } else {
                            load_int_reg(c, r, src[0].reg);
                        }
                        mask_reg(c, r, wbits);
                        int_result_store(c, dst, r);
                    }
                    return 0;
                }
                case EIR_OP_GEP: {
                    // Address chain (issue #74): compute in the destination with 32-bit adds.
                    // A GEP result is a 32-bit VA and 32-bit ops keep the register
                    // zero-extended, so no trailing mask is needed.
                    int r = int_result_reg(c, dst);
                    if (c->failed)
                        return -1;
                    // Fast path (issue #76): a 32-bit GEP over at most two phys-reg sources
                    // (+ any constants) is one 32-bit lea — lea reads every source before
                    // writing, so aliasing needs no staging, and the 32-bit form truncates
                    // mod 2^32 exactly like the interpreter's masked sum.
                    if (wbits == 32) {
                        int nregsrc = 0, regp[2];
                        int fast = 1;
                        uint32_t isum = 0;
                        for (unsigned k = 0; k < nsrc && fast; k++) {
                            if (src[k].is_base)
                                continue; // pinned base reads 0
                            if (src[k].is_imm) {
                                isum += (uint32_t)src[k].ival;
                                continue;
                            }
                            int isb;
                            int p = int_phys(c, src[k].reg, &isb);
                            if (p < 0 || nregsrc == 2)
                                fast = 0; // frame-homed or 3+ registers
                            else
                                regp[nregsrc++] = p;
                        }
                        if (fast) {
                            if (nregsrc == 2)
                                lea32_bis(&c->a, r, regp[0], regp[1], (int32_t)isum);
                            else if (nregsrc == 1 && isum != 0)
                                lea32_bd(&c->a, r, regp[0], (int32_t)isum);
                            else if (nregsrc == 1)
                                mov_rr(&c->a, 0, r, regp[0]); // truncate+zext (src may be i64)
                            else
                                mov_ri(&c->a, 0, r, isum);
                            int_result_store(c, dst, r);
                            return 0;
                        }
                    }
                    int alias = 0; // later sources aliasing dst force scratch
                    unsigned alias_k = 0;
                    for (unsigned k = 1; k < nsrc; k++) {
                        if (!src[k].is_imm && !src[k].is_base) {
                            int isb;
                            if (int_phys(c, src[k].reg, &isb) == r && !isb) {
                                alias++;
                                alias_k = k;
                            }
                        }
                    }
                    if (alias == 1 && wbits == 32) {
                        // Single-alias reorder: the sum is commutative mod 2^32 and dst
                        // already holds the aliasing source, so start there and accumulate
                        // the rest with 32-bit adds (each re-zero-extends r). Pinned-base
                        // sources and zero imms contribute nothing; if every other operand is
                        // one of those, the explicit mask supplies the truncation the alias
                        // still needs (it may be a 64-bit index).
                        int any = 0;
                        for (unsigned k = 0; k < nsrc; k++) {
                            if (k == alias_k || src[k].is_base)
                                continue;
                            if (src[k].is_imm) {
                                if (src[k].ival == 0)
                                    continue;
                                alu_ri(&c->a, 0, 0, r, (uint32_t)src[k].ival);
                            } else {
                                int sp = int_operand(c, src[k].reg, S1G);
                                alu_rr(&c->a, 0, 0x01, r, sp);
                            }
                            any = 1;
                        }
                        if (!any)
                            mask_reg(c, r, 32);
                        return 0;
                    }
                    if (alias)
                        r = S0G;
                    if (wbits == 32 && nsrc == 2 && !src[0].is_imm && !src[0].is_base && src[1].is_imm) {
                        int isb;
                        int bp = int_phys(c, src[0].reg, &isb);
                        if (bp == -2) {
                            gpr_rsp(&c->a, 1, 0x8B, S1G, int_home_off(src[0].reg));
                            bp = S1G;
                        }
                        lea32_bd(&c->a, r, bp, (int32_t)(uint32_t)src[1].ival);
                        if (r == S0G)
                            store_int_reg(c, dst, S0G);
                        return 0;
                    }
                    if (src[0].is_imm)
                        load_int_imm(c, r, src[0].ival);
                    else
                        load_int_reg(c, r, src[0].reg);
                    int any_add = 0;
                    for (unsigned k = 1; k < nsrc; k++)
                        if (!src[k].is_base)
                            any_add = 1;
                    if (wbits != 32 || !any_add)
                        mask_reg(c, r, wbits); // no 32-bit op will zero the top half
                    for (unsigned k = 1; k < nsrc; k++) {
                        int w32 = (wbits == 32) ? 0 : 1;
                        if (src[k].is_imm) {
                            if (w32 == 0 || (int64_t)(int32_t)src[k].ival == (int64_t)src[k].ival) {
                                alu_ri(&c->a, w32, 0, r, (uint32_t)src[k].ival);
                            } else {
                                load_int_imm(c, S1G, src[k].ival);
                                alu_rr(&c->a, w32, 0x01, r, S1G);
                            }
                        } else if (src[k].is_base) {
                            // + 0
                        } else {
                            int sp = int_operand(c, src[k].reg, S1G);
                            alu_rr(&c->a, w32, 0x01, r, sp);
                        }
                        if (w32 && wbits < 64)
                            mask_reg(c, r, wbits);
                    }
                    if (r == S0G)
                        store_int_reg(c, dst, S0G);
                    return 0;
                }
                default:
                    return fail(c, "unhandled EIR value op in x64 backend");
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
            // Effective VA. idx >= 0 addresses [r15 + idx + adisp], the disp folded into the
            // instruction (issue #76; the guard bands absorb any 2^32 crossing, see
            // EIR_JIT_GUARD). idx < 0 selects the absolute [r15+disp32] form. The base is
            // narrowed into the scratch before folding (issue #119): a module may type an op
            // i64 and hand in a base >= 2^32, which no guard band can contain (ADR 0006 §3).
            int idx = S0G;
            int32_t adisp = 0;
            if (has_base && rs[1] != c->base_idx) {
                int isb;
                int bp = int_phys(c, rs[1], &isb);
                if (bp == -2) {
                    gpr_rsp(&c->a, 1, 0x8B, S0G, int_home_off(rs[1]));
                    bp = S0G;
                }
                if (disp >= INT32_MIN && disp <= INT32_MAX) {
                    mov_rr(&c->a, 0, S0G, bp); // narrow to u32: 32-bit mov zero-extends
                    idx = S0G;
                    adisp = (int32_t)disp;
                } else {
                    lea32_bd(&c->a, S0G, bp, (int32_t)disp); // wraps mod 2^32
                    idx = S0G;
                }
            } else if ((uint32_t)(uint64_t)disp < 0x80000000u) {
                idx = -1;
                adisp = (int32_t)(uint32_t)(uint64_t)disp;
            } else {
                mov_ri(&c->a, 0, S0G, (uint32_t)(uint64_t)disp);
            }
            int rvec = eir_type_class(rty) == EIR_RC_VEC;
            if (rvec) {
                if (dst >= NINT_SLOT)
                    return fail(c, "load dst vec over budget");
                // 128-bit vectors load 16 bytes (movups); v2f32/f64 load 8 via movsd, zeroing
                // the upper lane to match the interpreter's vhi = 0 on half-register loads.
                uint8_t pfx = 0xF2; // movsd
                if (eir_type_is_vec(rty) && eir_vec_bits(rty) == 128)
                    pfx = 0x00; // movups
                else if (!eir_type_is_vec(rty) && rty == EIR_T_F32)
                    pfx = 0xF3; // movss
                if (idx >= 0)
                    sse_mem(&c->a, pfx, 0, 0x10, (int)dst, idx, adisp);
                else
                    sse_mem_disp(&c->a, pfx, 0x10, (int)dst, adisp);
            } else {
                unsigned nb = type_bits(rty) / 8;
                if (nb == 0)
                    nb = 1;
                // Load into a phys dst directly; a frame-homed dst goes through rcx (S1G) then
                // stores to its home slot.
                int isb;
                int dphys = int_phys(c, dst, &isb);
                if (isb)
                    return fail(c, "load writes the pinned mem-base register");
                int into = (dphys == -2) ? S1G : dphys;
                int w = (nb == 4) ? 0 : 1; // mov r32 zero-extends
                int two_byte = (nb <= 2);  // movzx 0F B6/B7
                uint8_t opc = (nb == 1) ? 0xB6 : (nb == 2) ? 0xB7 : 0x8B;
                if (idx >= 0)
                    mem_r15_idx(&c->a, w, into, idx);
                else
                    mem_r15_disp(&c->a, w, into);
                if (two_byte)
                    e8(&c->a, 0x0F);
                e8(&c->a, opc);
                if (idx >= 0)
                    modrm_r15_bd(&c->a, into, idx, adisp);
                else
                    modrm_r15_disp(&c->a, into, adisp);
                if (dphys == -2)
                    gpr_rsp(&c->a, 1, 0x89, S1G, int_home_off(dst));
            }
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
            // Materialize an immediate FP/vector value into xmm15 BEFORE the address
            // computation: set_xmm_const/set_xmm_v128 clobber r11, where the address lives.
            int vx = -1;
            if (rvec) {
                if (val_imm) {
                    if (is_vec)
                        set_xmm_v128(c, S1X, vimm);
                    else
                        set_xmm_const(c, S1X, fbits, vty == EIR_T_F32);
                    vx = S1X;
                } else {
                    if (rs[0] >= NINT_SLOT)
                        return fail(c, "store vec value over budget");
                    vx = (int)rs[0];
                }
            }
            // Effective VA: same three-way form selection as EIR_FMT_LOAD, reg+disp fold and
            // base narrowing included. A frame-homed base reloads through r11, not rcx — rcx
            // stages the store value below.
            int idx = S0G;
            int32_t adisp = 0;
            if (has_base && rs[baseidx] != c->base_idx) {
                int isb;
                int bp = int_phys(c, rs[baseidx], &isb);
                if (bp == -2) {
                    gpr_rsp(&c->a, 1, 0x8B, S0G, int_home_off(rs[baseidx]));
                    bp = S0G;
                }
                if (disp >= INT32_MIN && disp <= INT32_MAX) {
                    mov_rr(&c->a, 0, S0G, bp); // narrow to u32: 32-bit mov zero-extends
                    idx = S0G;
                    adisp = (int32_t)disp;
                } else {
                    lea32_bd(&c->a, S0G, bp, (int32_t)disp); // wraps mod 2^32
                    idx = S0G;
                }
            } else if ((uint32_t)(uint64_t)disp < 0x80000000u) {
                idx = -1;
                adisp = (int32_t)(uint32_t)(uint64_t)disp;
            } else {
                mov_ri(&c->a, 0, S0G, (uint32_t)(uint64_t)disp);
            }
            unsigned nb = type_bits(vty) / 8;
            if (nb == 0)
                nb = 1;
            if (rvec) {
                uint8_t pfx = 0xF2; // movsd (scalar f64 + v2f32 low 8)
                if (is_vec && eir_vec_bits(vty) == 128)
                    pfx = 0x00; // movups
                else if (!is_vec && vty == EIR_T_F32)
                    pfx = 0xF3; // movss
                if (idx >= 0)
                    sse_mem(&c->a, pfx, 0, 0x11, vx, idx, adisp);
                else
                    sse_mem_disp(&c->a, pfx, 0x11, vx, adisp);
            } else {
                int vphys;
                if (val_imm) {
                    load_int_imm(c, S1G, iimm);
                    vphys = S1G;
                } else {
                    vphys = int_operand(c, rs[0], S1G);
                }
                if (nb == 2)
                    e8(&c->a, 0x66);
                int w = (nb == 8) ? 1 : 0;
                uint8_t opc = (nb == 1) ? 0x88 : 0x89;
                if (idx >= 0) {
                    mem_r15_idx(&c->a, w, vphys, idx);
                    e8(&c->a, opc);
                    modrm_r15_bd(&c->a, vphys, idx, adisp);
                } else {
                    mem_r15_disp(&c->a, w, vphys);
                    e8(&c->a, opc);
                    modrm_r15_disp(&c->a, vphys, adisp);
                }
            }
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
                // Packed compare -> per-lane all-ones/all-zero mask in dst.
                if (dst >= NINT_SLOT)
                    return fail(c, "vec cmp dst over budget");
                unsigned lanes = eir_vec_lanes(oty);
                unsigned ebits = type_bits(eir_vec_elem(oty));
                if (op == EIR_OP_FCMP) {
                    int imm, swap, comb, imm2, cval;
                    fcmp_plan(pred, &imm, &swap, &comb, &imm2, &cval);
                    uint8_t pfx = (ebits == 32) ? 0x00 : 0x66; // cmpps / cmppd
                    if (cval >= 0) {
                        // FALSE -> all-zero, TRUE -> all-ones mask. The movups writes all 128
                        // bits, so the half-register v2f32 form zeroes the upper half by
                        // hand: the interpreter builds from res = {0,0} and only writes
                        // `lanes` lanes. Kept in step with the a64 backend.
                        JV128 v;
                        v.lo = cval ? ~(uint64_t)0 : 0;
                        v.hi = (eir_vec_bits(oty) == 64) ? 0 : v.lo;
                        set_xmm_v128(c, (int)dst, v);
                    } else {
                        if (rs[1] >= NINT_SLOT || (!b_imm && rs[2] >= NINT_SLOT))
                            return fail(c, "vec cmp src over budget");
                        // lhs loads into the compare scratch directly; rhs folds as a register
                        // or pooled-immediate memory operand. An immediate lhs (swapped
                        // compare) stages through S1X.
                        int lhs_imm = swap ? b_imm : 0;
                        unsigned lhs_reg = swap ? (b_imm ? 0 : rs[2]) : rs[1];
                        int rhs_imm = swap ? 0 : b_imm;
                        unsigned rhs_reg = swap ? rs[1] : (b_imm ? 0 : rs[2]);
                        // Compute into dst directly when the rhs (read after the first write)
                        // doesn't live there; else stage in xmm12.
                        int cr12 = (!rhs_imm && (unsigned)dst == rhs_reg) ? 12 : (int)dst;
                        if (lhs_imm)
                            set_xmm_v128(c, cr12, vimm);
                        else if (cr12 != (int)lhs_reg)
                            movaps_rr(&c->a, cr12, (int)lhs_reg);
                        if (comb)
                            movaps_rr(&c->a, 13, cr12);
                        if (rhs_imm)
                            sse_pool_ib(c, pfx, 0xC2, cr12, vimm, (uint8_t)imm);
                        else
                            sse_rr_imm(&c->a, pfx, 0xC2, cr12, (int)rhs_reg, (uint8_t)imm);
                        if (comb) {
                            if (rhs_imm)
                                sse_pool_ib(c, pfx, 0xC2, 13, vimm, (uint8_t)imm2);
                            else
                                sse_rr_imm(&c->a, pfx, 0xC2, 13, (int)rhs_reg, (uint8_t)imm2);
                            if (comb == 1)
                                sse_rr(&c->a, 0x00, 0, 0x56, cr12, 13); // orps
                            else
                                sse_rr(&c->a, 0x00, 0, 0x54, cr12, 13); // andps
                        }
                        if (cr12 != (int)dst)
                            movaps_rr(&c->a, (int)dst, 12);
                    }
                } else {
                    // Packed icmp: lane-wise through GPRs, since SSE2 covers only eq/sgt
                    // natively and the op is rare. a -> VTMP0, b -> VTMP1, mask in VTMP2.
                    if (rs[1] >= NINT_SLOT)
                        return fail(c, "vec cmp src over budget");
                    movups_store_rsp(&c->a, (int)rs[1], VTMP0_OFF);
                    if (b_imm) {
                        store_v128_to_frame(c, vimm, VTMP1_OFF);
                    } else {
                        if (rs[2] >= NINT_SLOT)
                            return fail(c, "vec cmp src over budget");
                        movups_store_rsp(&c->a, (int)rs[2], VTMP1_OFF);
                    }
                    int sgn = icmp_signed(pred);
                    unsigned esz = ebits / 8;
                    for (unsigned l = 0; l < lanes; l++) {
                        int32_t off = (int32_t)(l * esz);
                        // lane loads: 32-bit mov zero-extends; 64-bit full
                        gpr_rsp(&c->a, ebits == 64, 0x8B, S0G, VTMP0_OFF + off);
                        gpr_rsp(&c->a, ebits == 64, 0x8B, S1G, VTMP1_OFF + off);
                        if (sgn) {
                            sext_reg(c, S0G, ebits);
                            sext_reg(c, S1G, ebits);
                        }
                        cmp_rr(&c->a, 1, S0G, S1G);
                        setcc(&c->a, icmp_cc(pred), S0G);
                        movzx8(&c->a, S0G, S0G);
                        neg_r(&c->a, 1, S0G); // 0 -> 0, 1 -> all-ones
                        gpr_rsp(&c->a, ebits == 64, 0x89, S0G, VTMP2_OFF + off);
                    }
                    movups_load_rsp(&c->a, (int)dst, VTMP2_OFF);
                }
                return 0;
            }

            int r = int_result_reg(c, dst);
            if (c->failed)
                return -1;
            if (op == EIR_OP_ICMP) {
                emit_icmp(c, pred, type_bits(oty), rs[1], b_imm, rs[2], iimm, r);
                // Writing the boolean into a compared operand kills the reuse window: the next
                // identical-looking cmp reads a new value.
                if (dst == rs[1] || (!b_imm && dst == rs[2]))
                    c->lastcmp.valid = 0;
            } else {
                // fcmp
                int is32 = (oty == EIR_T_F32);
                load_vec_reg(c, S0X, rs[1]);
                if (b_imm)
                    set_xmm_const(c, S1X, fbits, is32);
                else
                    load_vec_reg(c, S1X, rs[2]);
                emit_fcmp_bool(c, pred, is32, r);
            }
            int_result_store(c, dst, r);
            return 0;
        }

        case EIR_FMT_BR: {
            uint64_t t = cur_uleb(ci);
            if (co->overrun || ci->overrun)
                return fail(c, "EIR br ran past stream end");
            *is_term = 1;
            if (emit && (uint32_t)t != blk + 1) // fallthrough elision
                emit_branch(c, 0, (uint32_t)t);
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
                int p = int_operand(c, rs[0], S0G); // test the pinned reg in place
                test_ri(&c->a, 1, p, 1);
                emit_branch_pair(c, 5, (uint32_t)t, (uint32_t)fl, blk); // jnz -> true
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
            if (emit) {
                // Fused compare+branch (issue #74): branch straight off the compare's flags
                // instead of materializing a boolean.
                if (!is_fcmp) {
                    int cc = emit_icmp_flags(c, pred, type_bits(oty), rs[0], b_imm, rs[1], iimm);
                    emit_branch_pair(c, cc, (uint32_t)t, (uint32_t)fl, blk);
                } else {
                    int is32 = (oty == EIR_T_F32);
                    uint8_t upfx = is32 ? 0x00 : 0x66; // ucomiss / ucomisd
                    if (pred == EIR_FCMP_FALSE) {
                        emit_branch(c, 0, (uint32_t)fl);
                        return 1;
                    }
                    if (pred == EIR_FCMP_TRUE) {
                        emit_branch(c, 0, (uint32_t)t);
                        return 1;
                    }
                    if (rs[0] >= NINT_SLOT || (!b_imm && rs[1] >= NINT_SLOT))
                        return fail(c, "EIR VEC register index exceeds x64 backend budget");
                    int ax = (int)rs[0];
                    int bx;
                    if (b_imm) {
                        set_xmm_const(c, S1X, fbits, is32);
                        bx = S1X;
                    } else {
                        bx = (int)rs[1];
                    }
                    // ucomis lhs,rhs: CF = lhs<rhs, ZF = equal, unordered sets ZF=PF=CF=1.
                    // Predicates map onto one or two jcc's (the standard LLVM lowering);
                    // single-jcc predicates get the fallthrough-eliding pair emission.
                    int swap = 0, cc = -1;
                    switch (pred) {
                        case EIR_FCMP_OGT: // ja: !CF && !ZF; unord -> not taken
                            cc = 7;
                            break;
                        case EIR_FCMP_OGE: // jae
                            cc = 3;
                            break;
                        case EIR_FCMP_OLT: // swapped ja
                            cc = 7;
                            swap = 1;
                            break;
                        case EIR_FCMP_OLE: // swapped jae
                            cc = 3;
                            swap = 1;
                            break;
                        case EIR_FCMP_ULT: // jb: CF; unord -> taken
                            cc = 2;
                            break;
                        case EIR_FCMP_ULE: // jbe
                            cc = 6;
                            break;
                        case EIR_FCMP_UGT: // swapped jb
                            cc = 2;
                            swap = 1;
                            break;
                        case EIR_FCMP_UGE: // swapped jbe
                            cc = 6;
                            swap = 1;
                            break;
                        case EIR_FCMP_ORD: // jnp
                            cc = 11;
                            break;
                        case EIR_FCMP_UNO: // jp
                            cc = 10;
                            break;
                        default:
                            break;
                    }
                    if (cc >= 0) {
                        sse_rr(&c->a, upfx, 0, 0x2E, swap ? bx : ax, swap ? ax : bx);
                        emit_branch_pair(c, cc, (uint32_t)t, (uint32_t)fl, blk);
                        return 1;
                    }
                    sse_rr(&c->a, upfx, 0, 0x2E, ax, bx);
                    switch (pred) {
                        case EIR_FCMP_OEQ:                    // ZF && !PF
                            emit_branch(c, 10, (uint32_t)fl); // jp -> false
                            emit_branch(c, 4, (uint32_t)t);   // je -> true
                            break;
                        case EIR_FCMP_UNE:                   // !ZF || PF
                            emit_branch(c, 10, (uint32_t)t); // jp -> true
                            emit_branch(c, 5, (uint32_t)t);  // jne -> true
                            break;
                        case EIR_FCMP_ONE: // ordered && !ZF
                            emit_branch(c, 10, (uint32_t)fl);
                            emit_branch(c, 5, (uint32_t)t);
                            break;
                        case EIR_FCMP_UEQ: // ZF || PF
                            emit_branch(c, 10, (uint32_t)t);
                            emit_branch(c, 4, (uint32_t)t);
                            break;
                        default:
                            return fail(c, "unhandled fcmp predicate in br_cmp");
                    }
                    if ((uint32_t)fl != blk + 1)
                        emit_branch(c, 0, (uint32_t)fl);
                }
            }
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
                zext_reg(c, S0G, obits);
            }
            for (uint64_t k = 0; k < ncases; k++) {
                if (ci->overrun)
                    break;
                int64_t val = cur_sleb(ci);
                uint64_t tgt = cur_uleb(ci);
                if (emit) {
                    uint64_t cval = (uint64_t)val & width_mask(obits);
                    load_int_imm(c, S1G, cval);
                    cmp_rr(&c->a, 1, S0G, S1G);
                    emit_branch(c, 4, (uint32_t)tgt); // je -> case
                }
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR switch ran past stream end");
            *is_term = 1;
            if (emit && (uint32_t)def != blk + 1)
                emit_branch(c, 0, (uint32_t)def);
            return 1;
        }

        case EIR_FMT_NULLARY: {
            *is_term = 1;
            if (emit) {
                if (op == EIR_OP_RET)
                    emit_branch(c, 0, RET_TARGET);
                else {
                    // UNREACHABLE and TRAP (issue #86) both halt loudly: ud2 raises SIGILL,
                    // matching the interpreter's abort. Neither may fall through.
                    e8(&c->a, 0x0F);
                    e8(&c->a, 0x0B); // ud2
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

            int rmode = round_mode_for_callee(callee);
            if (vec_call) {
                // Fast paths whose hardware form is bit-identical to the libm call: sqrt is
                // IEEE correctly-rounded (and the interpreter's f32 widen-sqrt-narrow is safe
                // from double rounding at 53 >= 2*24+2 bits), fabs is a sign-bit mask, and
                // floor/ceil/trunc/nearbyint/rint are SSE4.1 roundp* modes. Skipping the
                // save-all / call-out / restore-all matters in the precompute hot loops
                // (issues #63/#74).
                if ((rty == EIR_T_V2F64 || rty == EIR_T_V4F32) && nsrc == 1 && has_result
                    && (callee == EIR_CALL_SQRT || callee == EIR_CALL_FABS || (rmode >= 0 && host_has_sse41()))) {
                    if (rs[0] >= NINT_SLOT || (!arg[0].is_imm && arg[0].reg >= NINT_SLOT))
                        return fail(c, "call vec reg over budget");
                    int f64lane = (rty == EIR_T_V2F64);
                    int dx = (int)rs[0];
                    if (callee == EIR_CALL_SQRT) {
                        load_vec128(c, S0X, arg[0].is_imm, arg[0].is_imm ? 0 : arg[0].reg, arg[0].vbits);
                        sse_rr(&c->a, f64lane ? 0x66 : 0x00, 0, 0x51, dx, S0X); // sqrtpd/ps
                    } else if (callee == EIR_CALL_FABS) {
                        load_vec128(c, dx, arg[0].is_imm, arg[0].is_imm ? 0 : arg[0].reg, arg[0].vbits);
                        JV128 mask;
                        mask.lo = f64lane ? 0x7fffffffffffffffull : 0x7fffffff7fffffffull;
                        mask.hi = mask.lo;
                        sse_pool(c, 0x00, 0x54, dx, mask); // andps dst, [pool]
                    } else {
                        load_vec128(c, S0X, arg[0].is_imm, arg[0].is_imm ? 0 : arg[0].reg, arg[0].vbits);
                        sse4_round(&c->a, f64lane ? 0x09 : 0x08, dx, S0X, (uint8_t)rmode);
                    }
                    return 0;
                }
                // Packed math callee (llvm.sqrt.v2f64, ...): apply the scalar runtime lane by
                // lane into VTMP2 — exactly the interpreter's per-lane run_callee loop.
                unsigned lanes = eir_vec_lanes(rty);
                unsigned ebits = type_bits(eir_vec_elem(rty));
                unsigned esz = ebits / 8;
                if (has_result && rs[0] >= NINT_SLOT)
                    return fail(c, "call dst vec over budget");
                for (unsigned k = 0; k < nsrc && k < 2; k++)
                    if (!arg[k].is_imm && arg[k].reg >= NINT_SLOT)
                        return fail(c, "call vec arg over budget");
                emit_save_all(c);
                // zero the result scratch (undef lanes of half-register results)
                sse_rr(&c->a, 0x00, 0, 0x57, 0, 0);
                movups_store_rsp(&c->a, 0, VTMP2_OFF);
                for (unsigned l = 0; l < lanes; l++) {
                    for (unsigned k = 0; k < 2; k++) {
                        int xr = (int)k; // xmm0 / xmm1
                        if (k < nsrc) {
                            if (arg[k].is_imm) {
                                // lane value is a compile-time constant
                                uint64_t lane_bits;
                                if (ebits == 64)
                                    lane_bits = l ? arg[k].vbits.hi : arg[k].vbits.lo;
                                else {
                                    uint64_t word = (l < 2) ? arg[k].vbits.lo : arg[k].vbits.hi;
                                    lane_bits = (word >> (32u * (l & 1u))) & 0xffffffffu;
                                }
                                set_xmm_const(c, xr, lane_bits, ebits == 32);
                                if (ebits == 32)
                                    sse_rr(&c->a, 0xF3, 0, 0x5A, xr, xr); // widen to double
                            } else {
                                int32_t off = CSAVE_VEC_OFF + (int)arg[k].reg * 16 + (int32_t)(l * esz);
                                if (ebits == 32) {
                                    sse_rsp(&c->a, 0xF3, 0, 0x10, xr, off); // movss
                                    sse_rr(&c->a, 0xF3, 0, 0x5A, xr, xr);   // cvtss2sd
                                } else {
                                    sse_rsp(&c->a, 0xF2, 0, 0x10, xr, off); // movsd
                                }
                            }
                        } else {
                            sse_rr(&c->a, 0x00, 0, 0x57, xr, xr); // xorps -> 0.0
                        }
                    }
                    mov_ri(&c->a, 0, 7, callee); // edi = callee
                    emit_call_abs(c, (void*)eir_jit_callee);
                    // store result lane (narrowing to f32 rounds like the interp)
                    if (ebits == 32) {
                        sse_rr(&c->a, 0xF2, 0, 0x5A, 0, 0); // cvtsd2ss
                        sse_rsp(&c->a, 0xF3, 0, 0x11, 0, VTMP2_OFF + (int32_t)(l * 4));
                    } else {
                        sse_rsp(&c->a, 0xF2, 0, 0x11, 0, VTMP2_OFF + (int32_t)(l * 8));
                    }
                }
                emit_restore_all(c);
                if (has_result)
                    movups_load_rsp(&c->a, (int)rs[0], VTMP2_OFF);
                return 0;
            }

            int is32 = (rty == EIR_T_F32);
            // Scalar fast paths, same bit-identity argument as the vector ones, dst-direct:
            // sqrtsd/ss, sign-bit andps, SSE4.1 rounds*.
            if ((rty == EIR_T_F64 || rty == EIR_T_F32) && nsrc == 1 && has_result
                && (callee == EIR_CALL_SQRT || callee == EIR_CALL_FABS || (rmode >= 0 && host_has_sse41()))) {
                if (rs[0] >= NINT_SLOT || (!arg[0].is_imm && arg[0].reg >= NINT_SLOT))
                    return fail(c, "call dst vec over budget");
                int dx = (int)rs[0];
                int sx;
                if (arg[0].is_imm) {
                    set_xmm_const(c, S0X, arg[0].fbits, is32);
                    sx = S0X;
                } else {
                    sx = (int)arg[0].reg;
                }
                if (callee == EIR_CALL_SQRT) {
                    sse_rr(&c->a, is32 ? 0xF3 : 0xF2, 0, 0x51, dx, sx); // sqrtss/sd dst,src
                } else if (callee == EIR_CALL_FABS) {
                    if (dx != sx)
                        movaps_rr(&c->a, dx, sx);
                    // andps with all-ones upper lanes: clears only the value lane's sign bit,
                    // leaving the rest of dst untouched.
                    JV128 mask;
                    mask.lo = is32 ? 0xffffffff7fffffffull : 0x7fffffffffffffffull;
                    mask.hi = ~(uint64_t)0;
                    sse_pool(c, 0x00, 0x54, dx, mask);
                } else {
                    sse4_round(&c->a, is32 ? 0x0A : 0x0B, dx, sx, (uint8_t)rmode);
                }
                return 0;
            }
            // Save all pinned regs, marshal (callee,a,b), call, capture, restore.
            emit_save_all(c);
            // args from saved copies (so xmm0/xmm1 setup can't clobber a source).
            for (unsigned k = 0; k < 2; k++) {
                int xr = (int)k; // xmm0/xmm1
                if (k < nsrc) {
                    if (arg[k].is_imm) {
                        set_xmm_const(c, xr, arg[k].fbits, is32);
                        if (is32)
                            sse_rr(&c->a, 0xF3, 0, 0x5A, xr, xr); // widen f32 arg to double
                    } else {
                        if (arg[k].reg >= NINT_SLOT)
                            return fail(c, "call arg vec over budget");
                        sse_rsp(&c->a, is32 ? 0xF3 : 0xF2, 0, 0x10, xr, CSAVE_VEC_OFF + (int)arg[k].reg * 16);
                        if (is32)
                            sse_rr(&c->a, 0xF3, 0, 0x5A, xr, xr);
                    }
                } else {
                    sse_rr(&c->a, 0x00, 0, 0x57, xr, xr); // xorps -> 0.0
                }
            }
            mov_ri(&c->a, 0, 7, callee); // edi = callee
            emit_call_abs(c, (void*)eir_jit_callee);
            movaps_rr(&c->a, S0X, 0); // capture result in xmm14
            emit_restore_all(c);
            if (has_result) {
                unsigned dst = rs[0];
                if (dst >= NINT_SLOT)
                    return fail(c, "call dst vec over budget");
                if (is32)
                    sse_rr(&c->a, 0xF2, 0, 0x5A, (int)dst, S0X); // cvtsd2ss dst, xmm14
                else
                    movaps_rr(&c->a, (int)dst, S0X);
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
            // VA -> r11
            if (has_base && rs[0] != c->base_idx) {
                int isb;
                int bp = int_phys(c, rs[0], &isb);
                if (bp == -2) {
                    gpr_rsp(&c->a, 1, 0x8B, S1G, int_home_off(rs[0]));
                    bp = S1G;
                }
                lea32_bd(&c->a, S0G, bp, (int32_t)disp);
            } else {
                mov_ri(&c->a, 0, S0G, (uint32_t)(uint64_t)disp);
            }
            uint8_t b = (uint8_t)(val & 0xff);
            // Large fills (Clinkster clears whole-song buffers, tens of MB) use rep stosb —
            // unrolling those emitted 78 MB of code. rdi/rax are pinned EIR registers, so
            // stash them around the string op.
            if (len > 32) {
                gpr_rsp(&c->a, 1, 0x89, 7, VTMP0_OFF);     // save rdi
                gpr_rsp(&c->a, 1, 0x89, 0, VTMP0_OFF + 8); // save rax
                mov_rr(&c->a, 1, 7, HB);                   // rdi = membase
                alu_rr(&c->a, 1, 0x01, 7, S0G);            // rdi += VA
                mov_ri(&c->a, 0, 0, b);                    // eax = fill byte
                mov_ri(&c->a, 1, S1G, len);                // rcx = len
                e8(&c->a, 0xF3);
                e8(&c->a, 0xAA);                           // rep stosb
                gpr_rsp(&c->a, 1, 0x8B, 7, VTMP0_OFF);     // restore rdi
                gpr_rsp(&c->a, 1, 0x8B, 0, VTMP0_OFF + 8); // restore rax
                return 0;
            }
            // Small fills stay unrolled (16 bytes for fluxerator): one pattern load, then
            // stores with the offset folded into the addressing, no per-store bump (issue #76).
            uint64_t pat8 = 0;
            for (int i = 0; i < 8; i++)
                pat8 |= (uint64_t)b << (8 * i);
            uint64_t off = 0;
            if (len >= 8)
                mov_ri(&c->a, 1, S1G, pat8);
            while (len - off >= 8) {
                mem_r15_idx(&c->a, 1, S1G, S0G);
                e8(&c->a, 0x89);
                modrm_r15_bd(&c->a, S1G, S0G, (int32_t)off);
                off += 8;
            }
            if (off < len)
                mov_ri(&c->a, 0, S1G, b);
            while (off < len) {
                mem_r15_idx(&c->a, 0, S1G, S0G);
                e8(&c->a, 0x88);
                modrm_r15_bd(&c->a, S1G, S0G, (int32_t)off);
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
            // sp = (g_alloca_sp - size) & ~(align-1); exhaustion -> ud2, where the interpreter
            // hard-faults too — a fault beats silent corruption.
            mov_ri(&c->a, 1, S1G, (uint64_t)(uintptr_t)&g_alloca_sp);
            rex(&c->a, 1, S0G, 0, S1G, 0); // mov r11, [rcx]
            e8(&c->a, 0x8B);
            modrm(&c->a, 0, S0G, S1G);
            alu_ri(&c->a, 1, 5, S0G, (uint32_t)size);         // sub r11, size
            alu_ri(&c->a, 1, 4, S0G, (uint32_t)~(align - 1)); // and r11, ~(align-1)
            rex(&c->a, 1, S0G, 0, S1G, 0);                    // mov [rcx], r11
            e8(&c->a, 0x89);
            modrm(&c->a, 0, S0G, S1G);
            // bounds: r11 must stay >= g_alloca_limit (limit fits u32).
            mov_ri(&c->a, 1, S1G, (uint64_t)(uintptr_t)&g_alloca_limit);
            rex(&c->a, 1, S0G, 0, S1G, 0); // cmp r11, [rcx]
            e8(&c->a, 0x3B);
            modrm(&c->a, 0, S0G, S1G);
            e8(&c->a, 0x73); // jae ok (rel8)
            size_t jae_at = c->a.len;
            e8(&c->a, 0);
            e8(&c->a, 0x0F);
            e8(&c->a, 0x0B); // ud2: alloca arena exhausted
            c->a.buf[jae_at] = (uint8_t)(c->a.len - (jae_at + 1));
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

            // Caller-saves-everything: spill the file, marshal the callee's parameter
            // registers from the SAVED copies (so writes cannot clobber a yet-unread source),
            // call, restore. With the callee prologue zeroing every non-parameter register
            // this reproduces the interpreter's fresh-register-file-per-call semantics.
            emit_save_all(c);
            for (unsigned k = 0; k < nsrc; k++) {
                uint8_t pbyte = c->m->params[fe.params_off + k];
                unsigned preg = (unsigned)(pbyte >> 4);
                EirType ptype = (EirType)(pbyte & 0xf);
                if (preg >= EIR_REG_MAX)
                    return fail(c, "EIR callee parameter register out of range");
                if (preg == c->base_idx)
                    continue; // the pinned mem base rides in r15
                if (eir_type_class(ptype) == EIR_RC_VEC) {
                    if (arg_is_imm[k])
                        return fail(c, "EIR immediate argument to a vector parameter");
                    if (preg >= NINT_SLOT || arg_reg[k] >= NINT_SLOT)
                        return fail(c, "EIR vector parameter register over budget");
                    movups_load_rsp(&c->a, (int)preg, CSAVE_VEC_OFF + (int)arg_reg[k] * 16);
                } else {
                    // Destination: a phys GPR, or for preg 12/13 a carry scratch the callee
                    // prologue stores into its own home slot (12 -> rcx, 13 -> r11).
                    int dphys;
                    if (preg < NINT_SLOT)
                        dphys = INT_SLOT[preg];
                    else if (preg == NINT_SLOT)
                        dphys = S1G;
                    else if (preg == NINT_SLOT + 1)
                        dphys = S0G;
                    else
                        return fail(c, "EIR parameter register over budget");
                    if (arg_is_imm[k])
                        mov_ri(&c->a, 1, dphys, arg_imm[k] & width_mask(type_bits(ptype)));
                    else if (arg_reg[k] == c->base_idx)
                        mov_ri(&c->a, 1, dphys, 0);
                    else
                        gpr_rsp(&c->a, 1, 0x8B, dphys, int_save_off(arg_reg[k]));
                }
            }
            // call rel32 <func fidx>
            e8(&c->a, 0xE8);
            add_call_fixup(c, c->a.len, (uint32_t)fidx);
            e32(&c->a, 0);
            emit_restore_all(c);
            return 0;
        }

        case EIR_FMT_SHUFFLE: {
            // shufflevector: per-result-lane source selection from src0 ++ src1. General
            // lowering parks both sources in VTMP0/VTMP1 and assembles the result lane by lane
            // in VTMP2; undef lanes stay 0, matching the interpreter's res = {0,0}.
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
            if (rs[0] >= NINT_SLOT || rs[1] >= NINT_SLOT || (has_src1 && rs[2] >= NINT_SLOT))
                return fail(c, "EIR shuffle register over budget");
            unsigned esz = ebits / 8;
            // Register fast paths (no undef lanes, full-width result): 2-lane f64 shuffles are
            // one shufpd, 4-lane single-source ones one pshufd. The memory path below is the
            // general/undef fallback — it cost ~10 memory ops per shuffle in Oidos's
            // precompute loop.
            int any_undef = 0;
            for (uint64_t l = 0; l < nlanes; l++)
                if (sel[l] == EIR_SHUF_UNDEF)
                    any_undef = 1;
            if (!any_undef && eir_vec_bits(rty) == 128 && ebits == 64 && nlanes == 2 && src_lanes == 2) {
                // shufpd first,second,imm: result lo = first[imm&1], hi = second[imm>>1&1].
                // Per-lane source registers come from the s0 ++ s1 concatenation.
                int first = (sel[0] < 2) ? (int)rs[1] : (int)rs[2];
                int second = (sel[1] < 2) ? (int)rs[1] : (int)rs[2];
                uint8_t imm = (uint8_t)((sel[0] & 1) | ((sel[1] & 1) << 1));
                int dx = (int)rs[0];
                if (dx == second && dx != first) {
                    // dst aliases only the hi-lane source: stage in scratch.
                    movaps_rr(&c->a, S0X, first);
                    sse_rr_imm(&c->a, 0x66, 0xC6, S0X, second, imm); // shufpd
                    movaps_rr(&c->a, dx, S0X);
                } else {
                    if (dx != first)
                        movaps_rr(&c->a, dx, first);
                    sse_rr_imm(&c->a, 0x66, 0xC6, dx, second, imm); // shufpd
                }
                return 0;
            }
            if (!any_undef && eir_vec_bits(rty) == 128 && ebits == 32 && nlanes == 4 && src_lanes == 4) {
                int from_s0 = 1, from_s1 = 1;
                for (unsigned l = 0; l < 4; l++) {
                    if (sel[l] >= 4)
                        from_s0 = 0;
                    else
                        from_s1 = 0;
                }
                if (from_s0 || from_s1) {
                    int srcx = from_s0 ? (int)rs[1] : (int)rs[2];
                    uint8_t imm = 0;
                    for (unsigned l = 0; l < 4; l++)
                        imm |= (uint8_t)((sel[l] & 3) << (2 * l));
                    sse_rr_imm(&c->a, 0x66, 0x70, (int)rs[0], srcx, imm); // pshufd
                    return 0;
                }
            }
            movups_store_rsp(&c->a, (int)rs[1], VTMP0_OFF);
            if (has_src1)
                movups_store_rsp(&c->a, (int)rs[2], VTMP1_OFF);
            // zero the result slot
            alu_rr(&c->a, 1, 0x31, S0G, S0G);
            gpr_rsp(&c->a, 1, 0x89, S0G, VTMP2_OFF);
            gpr_rsp(&c->a, 1, 0x89, S0G, VTMP2_OFF + 8);
            for (uint64_t l = 0; l < nlanes; l++) {
                if (sel[l] == EIR_SHUF_UNDEF)
                    continue;
                int32_t src_off = (sel[l] < src_lanes) ? VTMP0_OFF : VTMP1_OFF;
                unsigned slane = (unsigned)(sel[l] < src_lanes ? sel[l] : sel[l] - src_lanes);
                gpr_rsp(&c->a, ebits == 64, 0x8B, S0G, src_off + (int32_t)(slane * esz));
                gpr_rsp(&c->a, ebits == 64, 0x89, S0G, VTMP2_OFF + (int32_t)(l * esz));
            }
            movups_load_rsp(&c->a, (int)rs[0], VTMP2_OFF);
            return 0;
        }

        case EIR_FMT_INSERTELT: {
            // insertelement: one scalar into a lane of a base vector, assembled in VTMP2. Wire
            // order — regs: dst [, base] [, elt]; imms: [base v128 idx], lane, [elt scalar].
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
            unsigned lane_max = (ebits == 64) ? 2 : 4;
            if (lane >= lane_max)
                return fail(c, "EIR insertelt lane out of range");
            // Fast path: v2f64 lane insert with both operands already in xmms. The generic
            // path assembles through VTMP2, putting a store->load forwarding round trip inside
            // the FP dependency chain, where one SSE2 register op does the same job. The x87
            // register-stack pair emulation emits this shape on every push, so it is hot.
            if (!base_imm && !elt_imm && ebits == 64 && eir_type_class(ety) == EIR_RC_VEC && rs[0] < NINT_SLOT
                && rs[1] < NINT_SLOT && rs[2] < NINT_SLOT) {
                int dst = (int)rs[0], base = (int)rs[1], elt = (int)rs[2];
                // Both forms first materialise base in dst, so dst aliasing elt (and not base)
                // would clobber the element — that rare case goes to the generic path.
                if (dst == base || dst != elt) {
                    if (dst != base)
                        movaps_rr(&c->a, dst, base);
                    if (lane == 0) {
                        if (dst != elt)
                            movsd_merge_rr(&c->a, dst, elt); // merge low 64, keep dst high
                    } else {
                        movlhps_rr(&c->a, dst, elt); // dst high = elt low
                    }
                    return 0;
                }
            }
            unsigned reg_i2 = 1;
            // base vector -> VTMP2
            if (base_imm) {
                store_v128_to_frame(c, base_v, VTMP2_OFF);
            } else {
                if (rs[reg_i2] >= NINT_SLOT)
                    return fail(c, "insertelt base over budget");
                movups_store_rsp(&c->a, (int)rs[reg_i2], VTMP2_OFF);
                reg_i2++;
            }
            // element bits -> S0G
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
                mov_ri(&c->a, 1, S0G, elt_bits);
            } else {
                unsigned er = rs[reg_i2];
                if (eir_type_class(ety) == EIR_RC_VEC) {
                    if (er >= NINT_SLOT)
                        return fail(c, "insertelt elt over budget");
                    movq_g_x(&c->a, S0G, (int)er);
                    if (ety == EIR_T_F32)
                        zext_reg(c, S0G, 32);
                } else {
                    load_int_reg(c, S0G, er);
                    zext_reg(c, S0G, ebits);
                }
            }
            gpr_rsp(&c->a, ebits == 64, 0x89, S0G, VTMP2_OFF + (int32_t)(lane * (ebits / 8)));
            if (rs[0] >= NINT_SLOT)
                return fail(c, "insertelt dst over budget");
            movups_load_rsp(&c->a, (int)rs[0], VTMP2_OFF);
            return 0;
        }

        case EIR_FMT_EXTRACTELT: {
            // extractelement: one lane of a vector into a scalar register.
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
            unsigned lane_max = (ebits == 64) ? 2 : 4;
            if (lane >= lane_max)
                return fail(c, "EIR extractelt lane out of range");
            if (rs[1] >= NINT_SLOT)
                return fail(c, "extractelt src over budget");
            movups_store_rsp(&c->a, (int)rs[1], VTMP0_OFF);
            gpr_rsp(&c->a, ebits == 64, 0x8B, S0G, VTMP0_OFF + (int32_t)(lane * (ebits / 8)));
            if (eir_type_class(ety) == EIR_RC_VEC) {
                if (rs[0] >= NINT_SLOT)
                    return fail(c, "extractelt dst over budget");
                // The interpreter sets R->v[dst] = bits (f32 masked to 32). movq/movd zero the
                // upper lanes, which is observationally identical for type-correct EIR since
                // the destination's value IS the scalar.
                if (ety == EIR_T_F32)
                    movd_x_g(&c->a, (int)rs[0], S0G);
                else
                    movq_x_g(&c->a, (int)rs[0], S0G);
            } else {
                zext_reg(c, S0G, type_bits(ety));
                store_int_reg(c, rs[0], S0G);
            }
            return 0;
        }

        case EIR_FMT_SPILL: {
            // Register spill/reload (v3): copies between a per-frame 16-byte slot and a
            // register. The frame is per native call frame, so slots are private per call
            // exactly like the interpreter's spill_lo/spill_hi.
            EirType ty = (EirType)(cur_u8(co) & 0xf);
            unsigned rs[1];
            read_regs(cr, 1, rs);
            uint64_t slot = cur_uleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return fail(c, "EIR spill/reload ran past stream end");
            if (slot >= EIR_SPILL_SLOTS_MAX)
                return fail(c, "EIR spill slot index out of range");
            // Recorded in the block pre-scan, consumed by the prologue's zeroing of the
            // reloaded slots (issue #123).
            if (op == EIR_OP_RELOAD && slot + 1 > c->nreload)
                c->nreload = (unsigned)slot + 1;
            if (!emit)
                return 0;
            int32_t off = SPILL_OFF + (int32_t)slot * 16;
            int is_vec = eir_type_class(ty) == EIR_RC_VEC;
            int is_v128 = eir_type_is_vec(ty);
            unsigned r = rs[0];
            if (op == EIR_OP_SPILL) {
                if (is_vec) {
                    if (r >= NINT_SLOT)
                        return fail(c, "spill vec reg over budget");
                    if (is_v128)
                        movups_store_rsp(&c->a, (int)r, off);
                    else
                        sse_rsp(&c->a, 0xF2, 0, 0x11, (int)r, off); // movsd
                } else {
                    load_int_reg(c, S0G, r);
                    gpr_rsp(&c->a, 1, 0x89, S0G, off);
                }
            } else { // EIR_OP_RELOAD
                if (is_vec) {
                    if (r >= NINT_SLOT)
                        return fail(c, "reload vec reg over budget");
                    if (is_v128)
                        movups_load_rsp(&c->a, (int)r, off);
                    else
                        sse_rsp(&c->a, 0xF2, 0, 0x10, (int)r, off); // movsd (zeroes hi)
                } else {
                    gpr_rsp(&c->a, 1, 0x8B, S0G, off);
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
    return fail(c, "internal: unhandled EIR format in x64 backend");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Driver

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Compile one function into the module's shared code buffer: prologue (frame, alloca-sp save,
// zero the non-parameter register file), all blocks, epilogue, then patch this function's
// intra-function branch fixups.
static int compile_function(Ctx* c, uint32_t fi) {
    EirFuncEntry fe;
    memcpy(&fe, c->m->ftab + (size_t)fi * sizeof(fe), sizeof(fe));
    if ((size_t)fe.params_off + fe.param_count > c->m->params_size)
        return fail(c, "function params out of bounds");
    if (fe.int_regs > EIR_INT_BUDGET || fe.vec_regs > EIR_VEC_BUDGET)
        return fail(c, "function used-register counts exceed the budget");
    c->cur_int_regs = fe.int_regs;
    c->cur_vec_regs = fe.vec_regs;

    // Reset per-function state.
    free(c->bstart);
    free(c->blk_code);
    c->bstart = NULL;
    c->blk_code = NULL;
    c->nfx = 0;

    if (scan_blocks(c, &fe) < 0)
        return -1;

    c->func_code[fi] = c->a.len;
    Asm* a = &c->a;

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
            continue; // mem base: pinned r15
        if (eir_type_class(ptype) == EIR_RC_VEC)
            vec_param[preg] = 1;
        else
            int_param[preg] = 1;
    }

    // Prologue: frame, then park any frame-homed INT params (they arrive in the carry scratch
    // regs, EIR 12 -> rcx and 13 -> r11) BEFORE anything clobbers them, then zero the rest of
    // the register file — a fresh interpreter frame.
    rex(a, 1, 0, 0, 4, 0); // sub rsp, FRAME_BYTES
    e8(a, 0x81);
    modrm(a, 3, 5, 4);
    e32(a, FRAME_BYTES);
    if (int_param[NINT_SLOT])
        gpr_rsp(a, 1, 0x89, S1G, int_home_off(NINT_SLOT));
    if (int_param[NINT_SLOT + 1])
        gpr_rsp(a, 1, 0x89, S0G, int_home_off(NINT_SLOT + 1));
    if (c->has_alloca) {
        // save g_alloca_sp for the per-frame restore in the epilogue
        mov_ri(a, 1, S1G, (uint64_t)(uintptr_t)&g_alloca_sp);
        rex(a, 1, S0G, 0, S1G, 0); // mov r11, [rcx]
        e8(a, 0x8B);
        modrm(a, 0, S0G, S1G);
        gpr_rsp(a, 1, 0x89, S0G, ALLOCA_SAVE_OFF);
    }
    // Zero only registers below this function's used counts (issue #76): the stream never
    // reads a register at or above them, so the interpreter's fresh-zero-file semantics are
    // unobservable there.
    int zni = c->cur_int_regs < NINT_SLOT ? (int)c->cur_int_regs : NINT_SLOT;
    int znv = c->cur_vec_regs < NINT_SLOT ? (int)c->cur_vec_regs : NINT_SLOT;
    for (int i = 0; i < zni; i++)
        if (!int_param[i])
            alu_rr(a, 1, 0x31, INT_SLOT[i], INT_SLOT[i]);
    int nhome = 0;
    for (int i = 0; i < NINT_HOME; i++)
        if ((unsigned)(NINT_SLOT + i) < c->cur_int_regs && !int_param[NINT_SLOT + i])
            nhome++;
    if (nhome) {
        alu_rr(a, 1, 0x31, S0G, S0G); // r11 = 0 for zeroing the homes
        for (int i = 0; i < NINT_HOME; i++)
            if ((unsigned)(NINT_SLOT + i) < c->cur_int_regs && !int_param[NINT_SLOT + i])
                gpr_rsp(a, 1, 0x89, S0G, int_home_off(NINT_SLOT + (unsigned)i));
    }
    for (int i = 0; i < znv; i++)
        if (!vec_param[i])
            sse_rr(a, 0x00, 0, 0x57, i, i); // xorps xmmi,xmmi
    // Zero the spill slots this function RELOADs. `sub rsp, FRAME_BYTES` leaves the slot area
    // holding whatever the C stack had there (a saved rbp, a return address), so an unpaired
    // RELOAD would read it back into a guest register. The interpreter zeroes the same prefix,
    // so the two engines agree (issue #123). The corpus never reloads a slot above 57.
    if (c->nreload) {
        alu_rr(a, 1, 0x31, S0G, S0G); // xor r11, r11
        for (unsigned s = 0; s < c->nreload; s++) {
            gpr_rsp(a, 1, 0x89, S0G, SPILL_OFF + (int32_t)s * 16);
            gpr_rsp(a, 1, 0x89, S0G, SPILL_OFF + (int32_t)s * 16 + 8);
        }
    }

    // Compile each block, recording its code offset.
    for (uint32_t b = 0; b < c->nblk; b++) {
        c->blk_code[b] = c->a.len;
        c->lastcmp.valid = 0; // flags never reuse across a block boundary
        c->lastcmp_prev.valid = 0;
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
        mov_ri(a, 1, S1G, (uint64_t)(uintptr_t)&g_alloca_sp);
        gpr_rsp(a, 1, 0x8B, S0G, ALLOCA_SAVE_OFF);
        rex(a, 1, S0G, 0, S1G, 0); // mov [rcx], r11
        e8(a, 0x89);
        modrm(a, 0, S0G, S1G);
    }
    rex(a, 1, 0, 0, 4, 0); // add rsp, FRAME_BYTES
    e8(a, 0x81);
    modrm(a, 3, 0, 4);
    e32(a, FRAME_BYTES);
    e8(a, 0xC3); // ret

    if (a->oom)
        return fail(c, "code buffer OOM");

    // Patch this function's branch fixups.
    for (size_t i = 0; i < c->nfx; i++) {
        size_t target = (c->fx[i].blk == RET_TARGET) ? c->epilogue_at : c->blk_code[c->fx[i].blk];
        int32_t rel = (int32_t)((int64_t)target - (int64_t)(c->fx[i].at + 4));
        memcpy(a->buf + c->fx[i].at, &rel, 4);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
int eir_jit_compile_module(const EirModule* m, EirJitModule* out, char* err, size_t errlen) {
    memset(out, 0, sizeof(*out));
    Ctx c;
    memset(&c, 0, sizeof(c));
    c.m = m;
    c.base_idx = m->int_budget; // the pinned mem-base register index
    c.err = err;
    c.errlen = errlen;

    if (m->int_budget != EIR_INT_BUDGET || m->vec_budget != EIR_VEC_BUDGET) {
        if (err)
            snprintf(err, errlen, "EIR register budget %u/%u does not match the x64 backend's %u/%u", m->int_budget,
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

    // Host-ABI entry shim at offset 0: preserve callee-saved regs, pin r15 to the flat-memory
    // base, align rsp so every internal call site sits on a 16-byte boundary, and call the
    // module's entry function.
    Asm* a = &c.a;
    e8(a, 0x53); // push rbx
    e8(a, 0x55); // push rbp
    e8(a, 0x41);
    e8(a, 0x54); // push r12
    e8(a, 0x41);
    e8(a, 0x55); // push r13
    e8(a, 0x41);
    e8(a, 0x56); // push r14
    e8(a, 0x41);
    e8(a, 0x57); // push r15
    // Scratch below the call site. 8 bytes 16-aligns it; a module that asked for denormal
    // flushing needs 8 more to save and rewrite MXCSR, and 24 keeps the same alignment as 8.
    const int want_ftz = (m->flags & EIR_FLAG_FTZ) != 0;
    const uint8_t shim_scratch = want_ftz ? 24 : 8;
    rex(a, 1, 0, 0, 4, 0); // sub rsp, shim_scratch (16-align the call site)
    e8(a, 0x83);
    modrm(a, 3, 5, 4);
    e8(a, shim_scratch);
    if (want_ftz) {
        // Save the caller's MXCSR at [rsp] and run the module with FTZ|DAZ set. Restored on
        // the way out, so honoring the hint never leaks into the embedding process.
        e8(a, 0x0F); // stmxcsr [rsp]
        e8(a, 0xAE);
        e8(a, 0x1C);
        e8(a, 0x24);
        e8(a, 0x8B); // mov eax, [rsp]
        e8(a, 0x04);
        e8(a, 0x24);
        e8(a, 0x0D); // or eax, 0x8040 (FTZ bit 15 | DAZ bit 6)
        e32(a, 0x8040);
        e8(a, 0x89); // mov [rsp+4], eax
        e8(a, 0x44);
        e8(a, 0x24);
        e8(a, 4);
        e8(a, 0x0F); // ldmxcsr [rsp+4]
        e8(a, 0xAE);
        e8(a, 0x54);
        e8(a, 0x24);
        e8(a, 4);
    }
    mov_rr(a, 1, HB, 7); // mov r15, rdi (membase)
    e8(a, 0xE8);         // call <entry function>
    add_call_fixup(&c, a->len, m->entry_func);
    e32(a, 0);
    if (want_ftz) {
        e8(a, 0x0F); // ldmxcsr [rsp] — restore the caller's FP environment
        e8(a, 0xAE);
        e8(a, 0x14);
        e8(a, 0x24);
    }
    rex(a, 1, 0, 0, 4, 0); // add rsp, shim_scratch
    e8(a, 0x83);
    modrm(a, 3, 0, 4);
    e8(a, shim_scratch);
    e8(a, 0x41);
    e8(a, 0x5F); // pop r15
    e8(a, 0x41);
    e8(a, 0x5E); // pop r14
    e8(a, 0x41);
    e8(a, 0x5D); // pop r13
    e8(a, 0x41);
    e8(a, 0x5C); // pop r12
    e8(a, 0x5D); // pop rbp
    e8(a, 0x5B); // pop rbx
    e8(a, 0xC3); // ret

    // One linear pass per function; internal calls resolve through the call fixups below.
    for (uint32_t fi = 0; fi < m->func_count; fi++) {
        if (compile_function(&c, fi) < 0)
            goto fail_out;
    }

    if (a->oom) {
        snprintf(err, errlen, "code buffer OOM");
        goto fail_out;
    }

    // Patch internal-call fixups (cross-function rel32).
    for (size_t i = 0; i < c.ncfx; i++) {
        size_t target = c.func_code[c.cfx[i].func];
        int32_t rel = (int32_t)((int64_t)target - (int64_t)(c.cfx[i].at + 4));
        memcpy(a->buf + c.cfx[i].at, &rel, 4);
    }

    // End of the last function's code, before pool alignment padding — the size bound for the
    // final function in the perf map below.
    size_t funcs_end = a->len;

    // Append the constant pool (16-aligned, read-only data in the RX mapping) and patch every
    // rip-relative disp32 to its entry.
    while (a->len & 15)
        e8(a, 0xCC);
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
            int32_t rel = (int32_t)((int64_t)(pool_base + (size_t)c.pfx[i].idx * 16) - (int64_t)c.pfx[i].end);
            memcpy(a->buf + c.pfx[i].at, &rel, 4);
        }
    }

    // Copy into an executable (W^X) mapping.
    {
        long pg = sysconf(_SC_PAGESIZE);
        if (pg <= 0)
            pg = 4096;
        size_t cap = (a->len + (size_t)pg - 1) & ~((size_t)pg - 1);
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
        out->code = (uint8_t*)code;
        out->code_size = a->len;
        out->code_text_size = funcs_end;
        out->code_cap = cap;
        out->entry = (void (*)(uint8_t*))code;
    }
    // Optional perf symbolization: with EMBER_PERF_MAP=1 write the map perf(1) looks for at
    // /tmp/perf-<pid>.map ("<hex start> <hex size> <name>") so `perf report` attributes
    // samples to individual EIR functions. Post-emission record only; codegen is unaffected.
    if (getenv("EMBER_PERF_MAP")) {
        char path[64];
        snprintf(path, sizeof(path), "/tmp/perf-%d.map", (int)getpid());
        FILE* f = fopen(path, "a");
        if (f) {
            uintptr_t base = (uintptr_t)out->code;
            // Host-ABI entry shim, emitted at offset 0 ahead of the functions.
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
        // Companion raw code image so sampled addresses can be disassembled (perf cannot
        // recover JIT'd bytes). Disassemble with --adjust-vma=<eir_entry_shim start>.
        snprintf(path, sizeof(path), "/tmp/eir-jit-%d.bin", (int)getpid());
        f = fopen(path, "wb");
        if (f) {
            fwrite(out->code, 1, out->code_size, f);
            fclose(f);
        }
    }

    out->compile_ms = now_ms() - t0;

    free(a->buf);
    free(c.bstart);
    free(c.blk_code);
    free(c.fx);
    free(c.cfx);
    free(c.pool);
    free(c.pfx);
    free(c.func_code);
    return 0;

fail_out:
    free(c.a.buf);
    free(c.bstart);
    free(c.blk_code);
    free(c.fx);
    free(c.cfx);
    free(c.pool);
    free(c.pfx);
    free(c.func_code);
    if (!c.failed && err && err[0] == 0)
        snprintf(err, errlen, "compile failed");
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
void eir_jit_module_free(EirJitModule* mod) {
    if (mod->code)
        munmap(mod->code, mod->code_cap);
    mod->code = NULL;
    mod->entry = NULL;
}

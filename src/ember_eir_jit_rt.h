#ifndef EMBER_EIR_JIT_RT_H
#define EMBER_EIR_JIT_RT_H

/*
 * ember_eir_jit_rt.h — the parts of the EIR JIT that are the same on every ISA.
 *
 * Two backends exist (ember_eir_jit.c for x86-64, ember_eir_jit_a64.c for
 * AArch64) and exactly one is compiled into a build. Everything here is what
 * they must NOT each own a copy of: the shipped runtime math the compiled code
 * calls out to (which decides the rendered audio, so a second copy would be a
 * second set of bits), the alloca arena, the guard-reserved flat region, and the
 * EIR stream decoder both backends walk. Codegen — register roles, frame layout,
 * instruction emission — stays in the per-ISA file.
 */

#include "ember_eir_jit.h" /* EirJitMem + the public API */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Runtime call-out ------------------------------------------------------ */
/* The single target of every EIR_OP_CALL. Compiled code marshals
 * (callee, a, b) per the host ABI and takes the result back in the FP return
 * register. Bit-identical to the interpreter's run_callee — the two must render
 * the same audio, so the polynomial implementations live here once. */
double eir_jit_callee(int callee, double a, double b);

/* ---- Alloca arena ---------------------------------------------------------- */
/* Process-global stack pointer the compiled ALLOCA op bumps, saved/restored per
 * alloca-bearing frame (the interpreter's ctx->alloca_sp mirror). Backends take
 * the address of these at compile time and emit absolute loads/stores. */
extern uint64_t eir_jit_alloca_sp;
extern uint64_t eir_jit_alloca_limit;

/* ---- Misc ------------------------------------------------------------------ */
double eir_jit_now_ms(void);

/* ---- EIR stream decoding --------------------------------------------------- */
/* A cursor over one of the module's three byte streams (ops/regs/imms), mirroring
 * the interpreter's decoder. `overrun` latches on any read past the end so a
 * truncated stream fails the compile instead of reading host memory. */
typedef struct {
    const uint8_t* p;
    const uint8_t* end;
    int overrun;
} EirJitCur;

void eir_jit_cur_init(EirJitCur* c, const uint8_t* base, uint32_t off, uint32_t len);
uint8_t eir_jit_cur_u8(EirJitCur* c);
uint64_t eir_jit_cur_uleb(EirJitCur* c);
int64_t eir_jit_cur_sleb(EirJitCur* c);
/* Unpack `n` 4-bit register indices from the regs stream (two per byte). */
void eir_jit_read_regs(EirJitCur* c, unsigned n, unsigned* out);

unsigned eir_jit_popcount8(uint8_t x);
/* Bit width of an EIR type (128 for the vector class, 64 for v2f32). */
unsigned eir_jit_type_bits(int t);
uint64_t eir_jit_width_mask(unsigned bits);

/* A decoded 128-bit constant (both halves) from the module's v128 pool. */
typedef struct {
    uint64_t lo, hi;
} EirJitV128;

#ifdef __cplusplus
}
#endif

#endif /* EMBER_EIR_JIT_RT_H */

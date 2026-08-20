#ifndef EMBER_EIR_JIT_H
#define EMBER_EIR_JIT_H

/*
 * ember_eir_jit.h — the JIT API for the Ember register IR (EIR), shared by every
 * per-ISA backend (ember_eir_jit.c for x86-64, ember_eir_jit_a64.c for AArch64).
 *
 * The macro-assembler backend of ADR 0005: it lowers every EIR function of a
 * module to native code in a single linear pass — one IR op maps to one short
 * fixed instruction sequence against a static register role table (see the
 * per-ISA file). No IR->IR transformation, no register allocation at compile
 * time: the serializer already colored the module to the fixed EIR budget, so
 * the backend pins EIR INT/VEC registers onto physical GPR/vector roles (on x64
 * the two INT registers above the 12 available GPRs live in fixed frame slots;
 * a64 has enough GPRs that the whole budget stays in registers).
 *
 * The correctness anchor is the reference interpreter (ember_eir_interp.c): the
 * JIT must render bit-for-bit the way the interpreter does, within the existing
 * audio epsilons. There is deliberately no in-band trace mode (issue #74): the
 * one compile path is the max-performance path. Divergence debugging is done
 * outside the codegen — sample-level snapshot compares to localize, then
 * instruction-level lockstep under Unicorn (the lockstep_x87 pattern).
 *
 * Memory model (ADR 0005 §5, guard bands issue #76): a flat region indexed by
 * 32-bit virtual address is carved out of a 4 GiB reservation flanked by
 * PROT_NONE guard bands — 2 GiB below, and 2 GiB plus one widest access above
 * (issue #121). Loads/stores fold their displacement into the addressing as an
 * UN-wrapped 64-bit `base + u32 + disp32` sum; the guard bands make any sum
 * outside [0, 4 GiB) fault cleanly — the same accesses the interpreter's bound
 * check hard-fails — instead of corrupting the host. Code pages are W^X:
 * written RW, then flipped to RX.
 *
 * Internal calls (FMT_CALL_INTERNAL) use a caller-saves convention trimmed to
 * the per-function used-register counts (EirFuncEntry.int_regs/vec_regs,
 * issue #76): the caller spills its own used registers to its frame, marshals
 * arguments positionally into the callee's parameter registers, and restores
 * after the call; the callee's prologue zeroes its own non-parameter used
 * registers — together mirroring the interpreter's
 * fresh-register-file-per-call semantics for every register either side can
 * observe.
 * Allocas bump a process-global stack pointer (eir_jit_set_alloca) that each
 * alloca-bearing function saves/restores per frame, exactly like the
 * interpreter's ctx->alloca_sp discipline.
 */

#include "ember_eir_interp.h" /* EirModule + eir_module_parse */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Backend availability -------------------------------------------------- */
/* Exactly one per-ISA backend is compiled into a build (CMake picks the source
 * file from the target processor). These let a consumer — notably the player in
 * src/ember_player_eir.c — ask "is there a JIT for this ISA?" without each
 * caller re-deriving the arch test and silently falling back to the interpreter
 * on an ISA that does have a backend. Keep in step with the selection in
 * CMakeLists.txt. */
#if defined(EMBER_DISABLE_EIR_JIT)
#define EMBER_EIR_JIT_ARCH "none"
#elif defined(__x86_64__) || defined(_M_X64)
#define EMBER_HAVE_EIR_JIT 1
#define EMBER_EIR_JIT_ARCH "x64"
#elif defined(__aarch64__) || defined(_M_ARM64)
#define EMBER_HAVE_EIR_JIT 1
#define EMBER_EIR_JIT_ARCH "a64"
#else
#define EMBER_EIR_JIT_ARCH "none"
#endif

/* ---- Guard-reserved flat memory ------------------------------------------- */
/* A flat, base-relative memory region: `usable` bytes from base are
 * readable/writable; the rest of the 4 GiB u32 window plus the guard bands
 * around it are PROT_NONE, so any base+u32(+disp) access outside `usable` —
 * including a folded displacement that crosses 2^32 — faults on a guard
 * rather than the host heap. */
#define EIR_JIT_RESERVE ((uint64_t)4 << 30) /* 4 GiB: covers the whole u32 VA space */
#define EIR_JIT_GUARD ((uint64_t)2 << 30)   /* bottom band, and the base of the top one */
/* Widest single access any backend emits: 16 bytes (x64 movups, a64 ldr q). The
 * top band carries this much extra so the LAST byte of the highest foldable
 * access is still inside the reservation, not just its first (issue #121). */
#define EIR_JIT_MAX_ACCESS 16u
typedef struct {
    uint8_t* base;     /* virtual address 0 (2 GiB into the raw reservation) */
    uint64_t usable;   /* RW bytes from base (the flat memory the program sees) */
    uint64_t reserved; /* total: 2 GiB guard + 4 GiB + (2 GiB + max access, page-rounded) */
} EirJitMem;

/* Reserve guard+4 GiB+guard, make the low `usable` bytes from base RW (rounded
 * up to a page), leave everything else as a PROT_NONE guard. Returns 0 on
 * success; -1 (message in err) on fail. */
int eir_jit_mem_reserve(EirJitMem* mem, uint64_t usable, char* err, size_t errlen);
void eir_jit_mem_free(EirJitMem* mem);

/* ---- Compiled module ------------------------------------------------------- */
/* A whole EIR module compiled to native code: one executable RX buffer holding every
 * function plus a host-ABI entry shim. `entry` runs the module's entry function
 * with C signature `void entry(uint8_t* membase)` — membase is the flat region's
 * base (EirJitMem.base); the EIR mem-base register holds VA 0. */
typedef struct {
    uint8_t* code;    /* mmap'd RX buffer */
    size_t code_size; /* bytes emitted (instructions + trailing constant pool) */
    /* Bytes of actual instructions, i.e. where the 16-byte-aligned constant
     * pool starts. Everything in [0, code_text_size) is executable code and
     * nothing after it is — which is what lets a test disassemble the code
     * region without tripping over pool data. */
    size_t code_text_size;
    size_t code_cap; /* reservation size */
    void (*entry)(uint8_t* membase);
    double compile_ms; /* wall time of the compile pass, for the single-pass metric */
} EirJitModule;

/* Compile every function of `m` to the host ISA. Returns 0 on success; -1 with a
 * message in err on any unlowerable op or emit failure. */
int eir_jit_compile_module(const EirModule* m, EirJitModule* out, char* err, size_t errlen);
void eir_jit_module_free(EirJitModule* mod);

/* Seed the alloca arena before calling entry(): sp is the current top (grows
 * down), limit the lowest address it may reach — same contract as the
 * interpreter's EirExecCtx.alloca_sp/alloca_limit. Process-global (the JIT
 * runs one module at a time per process). */
void eir_jit_set_alloca(uint64_t sp, uint64_t limit);

#ifdef __cplusplus
}
#endif

#endif /* EMBER_EIR_JIT_H */

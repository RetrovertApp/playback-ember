#ifndef EMBER_EIR_JIT_H
#define EMBER_EIR_JIT_H

// JIT API for the Ember register IR (EIR), shared by every per-ISA backend
// (ember_eir_jit.c = x86-64, ember_eir_jit_a64.c = AArch64).
//
// ADR 0005 macro-assembler: one linear pass, one IR op -> one short fixed native
// sequence against a static register role table. No IR->IR transform and no
// compile-time regalloc — the serializer already colored the module to the fixed
// EIR budget, so the backend just pins EIR registers onto physical roles (x64
// parks the 2 INT registers that exceed its 12 free GPRs in frame slots).
//
// The reference interpreter (ember_eir_interp.c) is the correctness anchor: the
// JIT must render bit-for-bit the way it does, within the audio epsilons. There
// is deliberately no in-band trace mode (issue #74) — the one compile path is the
// max-performance path; divergence is debugged outside codegen (snapshot compare
// to localize, then Unicorn lockstep).
//
// Memory model (ADR 0005 §5, issue #76): a flat region indexed by 32-bit virtual
// address, carved out of a 4 GiB reservation flanked by PROT_NONE guards — 2 GiB
// below, 2 GiB plus one widest access above (issue #121). Loads/stores fold the
// displacement as an UN-wrapped 64-bit `base + u32 + disp32`, so any sum outside
// [0, 4 GiB) faults on a guard instead of corrupting the host — the same accesses
// the interpreter's bound check hard-fails. Code pages are W^X.
//
// Internal calls (FMT_CALL_INTERNAL) use a caller-saves convention trimmed to the
// per-function used-register counts (EirFuncEntry.int_regs/vec_regs, issue #76):
// caller spills its used registers, marshals args positionally into the callee's
// parameter registers, restores after; the callee's prologue zeroes its own
// non-parameter used registers. Together that mirrors the interpreter's
// fresh-register-file-per-call semantics for every observable register. Allocas
// bump a process-global stack pointer (eir_jit_set_alloca) saved/restored per
// frame, like the interpreter's ctx->alloca_sp.

#include "ember_eir_interp.h" // EirModule + eir_module_parse

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Backend availability
//
// Exactly one per-ISA backend is compiled in (CMake picks the source by target
// processor). Lets a consumer — notably src/ember_player_eir.c — ask "is there a
// JIT for this ISA?" without re-deriving the arch test and silently falling back
// to the interpreter. Keep in step with the selection in CMakeLists.txt.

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

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Guard-reserved flat memory
//
// `usable` bytes from base are RW; the rest of the 4 GiB u32 window plus the
// guard bands are PROT_NONE, so any base+u32(+disp) access past `usable` —
// including a folded displacement that crosses 2^32 — faults on a guard rather
// than the host heap.

#define EIR_JIT_RESERVE ((uint64_t)4 << 30) // 4 GiB: the whole u32 VA space
#define EIR_JIT_GUARD ((uint64_t)2 << 30)   // bottom band, and the base of the top one
// Widest single access any backend emits: 16 bytes (x64 movups, a64 ldr q). The top band carries
// this much extra so the LAST byte of the highest foldable access is still inside the reservation
// (issue #121).
#define EIR_JIT_MAX_ACCESS 16u
typedef struct {
    uint8_t* base;     // virtual address 0 (2 GiB into the raw reservation)
    uint64_t usable;   // RW bytes from base (the flat memory the program sees)
    uint64_t reserved; // total: 2 GiB guard + 4 GiB + (2 GiB + max access, page-rounded)
} EirJitMem;

// Reserve guard+4 GiB+guard, make the low `usable` bytes RW (page-rounded), rest
// PROT_NONE. 0 on success; -1 with a message in err on fail.
int eir_jit_mem_reserve(EirJitMem* mem, uint64_t usable, char* err, size_t errlen);
void eir_jit_mem_free(EirJitMem* mem);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Compiled module
//
// A whole EIR module in one RX buffer: every function plus a host-ABI entry shim.
// `entry` runs the module's entry function with C signature
// `void entry(uint8_t* membase)`, membase being EirJitMem.base; the EIR mem-base
// register holds VA 0.

typedef struct {
    uint8_t* code;    // mmap'd RX buffer
    size_t code_size; // bytes emitted (instructions + trailing constant pool)
    // Instruction bytes only, i.e. where the 16-byte-aligned constant pool starts. Everything in
    // [0, code_text_size) is executable and nothing after it is, which is what lets a test
    // disassemble the code region without tripping over pool data.
    size_t code_text_size;
    size_t code_cap; // reservation size
    void (*entry)(uint8_t* membase);
    double compile_ms; // wall time of the compile pass, for the single-pass metric
} EirJitModule;

// Compile every function of `m` to the host ISA. 0 on success; -1 with a message
// in err on any unlowerable op or emit failure.
int eir_jit_compile_module(const EirModule* m, EirJitModule* out, char* err, size_t errlen);
void eir_jit_module_free(EirJitModule* mod);

// Seed the alloca arena before calling entry(): sp is the current top (grows
// down), limit the lowest address it may reach — same contract as the
// interpreter's EirExecCtx.alloca_sp/alloca_limit. Process-global (one module at
// a time per process).
void eir_jit_set_alloca(uint64_t sp, uint64_t limit);

#ifdef __cplusplus
}
#endif

#endif // EMBER_EIR_JIT_H

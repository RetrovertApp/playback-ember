#ifndef EMBER_EIR_INTERP_H
#define EMBER_EIR_INTERP_H

// Reference interpreter for the Ember register IR — the correctness anchor every EIR
// backend is checked against (ADR 0005). Links only the C runtime + libm; the caller
// supplies the already-decompressed EIR payload.
//
// Wire format is the shared spec in ember_eir.h. Two register files (INT / VEC) mirror
// the serializer's register classes; the pinned flat-memory base lives in INT register
// EIR_INT_BUDGET and holds linear address 0, so a computed pointer is a VA used
// directly as a memory index.

#include "ember_eir.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

// Borrowed view of one decompressed EIR payload, which must outlive the module. The
// f64/f32 pools are copied into aligned arrays we own — on disk they are only 4-byte
// aligned.
typedef struct {
    const uint8_t* pay;
    size_t pay_size;

    uint8_t int_budget;
    uint8_t vec_budget;
    uint8_t flags;       // EIR_FLAG_* module hints (see ember_eir.h)
    uint32_t entry_func; // index of the function the player runs
    uint32_t func_count;
    uint32_t v128_count;
    uint32_t f64_count;
    uint32_t f32_count;

    const uint8_t* v128_pool; // v128_count * 16 raw LE bytes, into pay
    double* f64_pool;         // owned (eir_module_free)
    float* f32_pool;          // owned (eir_module_free)

    const uint8_t* ftab; // func_count * EirFuncEntry, packed, into pay
    const uint8_t* ops;
    const uint8_t* regs;
    const uint8_t* imms;
    const uint8_t* params; // one byte per parameter, packed by function
    uint32_t ops_size;
    uint32_t regs_size;
    uint32_t imms_size;
    uint32_t params_size;
} EirModule;

// Parse the payload header/table and copy the constant pools. Returns 0, or -1 with a
// message in err.
int eir_module_parse(const uint8_t* pay, size_t pay_size, EirModule* m, char* err, size_t errlen);

// Release pool arrays copied by eir_module_parse.
void eir_module_free(EirModule* m);

// Execution context: flat linear memory indexed directly by VA, plus optional tracing.
typedef struct {
    uint8_t* mem;               // flat linear memory, VA-indexed
    uint64_t mem_size;          // bytes; every access is bounds-checked against this
    FILE* trace;                // per-op trace sink, or NULL to disable
    uint64_t trace_cap;         // max traced instructions (0 == unlimited)
    uint64_t instr_count;       // out: instructions executed
    uint32_t watch_addr;        // debug: if nonzero, log stores in [watch_addr, watch_addr_end]
    uint32_t watch_addr_end;    // debug: range end (inclusive); == watch_addr for one address
    FILE* watch;                // debug: sink for watch_addr store logging
    uint64_t trace_from;        // debug: suppress `trace` output until instr_count >= this
    uint64_t progress_interval; // debug: print instr_count every N instrs to stderr (0=off)

    // Alloca arena: a flat-memory region disjoint from the program's own footprint that
    // allocas bump-allocate from, growing DOWN from alloca_sp toward alloca_limit.
    // Saved/restored per call frame so a slot is reclaimed on return. Both 0 == no allocas.
    uint32_t alloca_sp;    // current top of the alloca stack (grows down)
    uint32_t alloca_limit; // lowest address the alloca stack may reach
} EirExecCtx;

// Execute function `fi` from block 0 until it returns. Returns 0 on a clean `ret`; -1 on
// any fault (out-of-range access, unknown op, unreachable, budget violation).
int eir_exec(const EirModule* m, uint32_t fi, EirExecCtx* ctx, char* err, size_t errlen);

#ifdef __cplusplus
}
#endif

#endif // EMBER_EIR_INTERP_H

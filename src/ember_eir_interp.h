#ifndef EMBER_EIR_INTERP_H
#define EMBER_EIR_INTERP_H

/*
 * ember_eir_interp.h — reference interpreter for the Ember register IR (EIR).
 *
 * The correctness anchor for every future EIR backend (ADR 0005, issue #56): a
 * dependency-free C executor that loads the EIR section produced by the rip-time
 * serializer (issue #55), runs it against a flat, base-relative memory region
 * (pinned-base + u32-offset addressing), and renders audio bit-for-bit the way a
 * JIT must. It links only the C runtime + libm; the caller supplies the already
 * decompressed EIR payload (snapshot_eir extracts it via the .emr reader/zstd).
 *
 * The wire format is the shared spec in ember_eir.h; this interpreter walks the
 * same three byte streams the validator (ember_eir_validate.cpp) decodes, but
 * additionally executes each instruction. Two independent register files (INT /
 * VEC) mirror the serializer's two register classes; the pinned flat-memory base
 * lives in INT register EIR_INT_BUDGET and holds linear address 0, so a computed
 * pointer is just the virtual address used directly as a memory index.
 */

#include "ember_eir.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Parsed, borrowed view of one decompressed EIR section payload. The f64/f32
 * constant pools are copied out into aligned arrays we own (the on-disk pools are
 * only 4-byte aligned); everything else points into the caller's payload buffer,
 * which must outlive the module. */
typedef struct {
    const uint8_t* pay;
    size_t pay_size;

    uint8_t int_budget;
    uint8_t vec_budget;
    uint8_t flags;       /* EIR_FLAG_* module hints (see ember_eir.h) */
    uint32_t entry_func; /* index of the function the player runs */
    uint32_t func_count;
    uint32_t v128_count;
    uint32_t f64_count;
    uint32_t f32_count;

    const uint8_t* v128_pool; /* v128_count * 16 raw LE bytes, into pay */
    double* f64_pool;         /* owned (eir_module_free) */
    float* f32_pool;          /* owned (eir_module_free) */

    const uint8_t* ftab; /* func_count * EirFuncEntry, packed, into pay */
    const uint8_t* ops;
    const uint8_t* regs;
    const uint8_t* imms;
    const uint8_t* params; /* one byte per parameter, packed by function */
    uint32_t ops_size;
    uint32_t regs_size;
    uint32_t imms_size;
    uint32_t params_size;
} EirModule;

/* Parse + validate the payload header/table and copy the constant pools. Returns
 * 0 on success; on failure returns -1 and writes a message into err (if given). */
int eir_module_parse(const uint8_t* pay, size_t pay_size, EirModule* m, char* err, size_t errlen);

/* Release pool arrays copied by eir_module_parse. */
void eir_module_free(EirModule* m);

/* Execution context: the flat linear memory (indexed directly by virtual
 * address; the pinned base register holds 0) plus optional per-op tracing. */
typedef struct {
    uint8_t* mem;               /* flat linear memory, VA-indexed */
    uint64_t mem_size;          /* bytes; every access is bounds-checked against this */
    FILE* trace;                /* per-op trace sink, or NULL to disable */
    uint64_t trace_cap;         /* max traced instructions (0 == unlimited) */
    uint64_t instr_count;       /* out: instructions executed */
    uint32_t watch_addr;        /* debug: if nonzero, log stores in [watch_addr, watch_addr_end] */
    uint32_t watch_addr_end;    /* debug: range end (inclusive); == watch_addr for one address */
    FILE* watch;                /* debug: sink for watch_addr store logging */
    uint64_t trace_from;        /* debug: suppress `trace` output until instr_count >= this */
    uint64_t progress_interval; /* debug: print instr_count every N instrs to stderr (0=off) */

    /* Alloca arena: a flat-memory region (disjoint from the program's own
     * footprint) that alloca instructions bump-allocate from, growing DOWN from
     * alloca_sp toward alloca_limit. Saved/restored per call frame so a stack
     * slot is reclaimed on return. The caller (snapshot_eir) sizes the arena and
     * sets both fields before eir_exec; leaving them 0 means "no allocas". */
    uint32_t alloca_sp;    /* current top of the alloca stack (grows down) */
    uint32_t alloca_limit; /* lowest address the alloca stack may reach */
} EirExecCtx;

/* Execute function `fi` from block 0 until it returns. Returns 0 on a clean
 * `ret`; -1 on any fault (out-of-range access, unknown op, unreachable, budget
 * violation) with a message in err. */
int eir_exec(const EirModule* m, uint32_t fi, EirExecCtx* ctx, char* err, size_t errlen);

#ifdef __cplusplus
}
#endif

#endif /* EMBER_EIR_INTERP_H */

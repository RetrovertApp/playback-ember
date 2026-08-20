#pragma once

// ember_eir_validate.h — EIR round-trip decoder + validator (pure C).
//
// Decodes an EIR section straight from an .emr container (or from an already
// decompressed payload) using the shared spec in ember_eir.h, and validates the
// round-trip: every instruction decodes, every branch target lands in range,
// every register field is within its class budget, every constant-pool index
// resolves, each of the three byte streams is consumed exactly to its recorded
// length, and the decoded block count matches the function table.
//
// This is C, not C++, because the shipping player links it: `play_eir` carries
// no libstdc++ and must not start (ADR 0006 §2). It is also the *only* copy of
// the check set — a second one would drift, which is the failure mode ADR 0006
// exists to remove.
//
// The disassembler is deliberately a separate translation unit
// (ember_eir_disasm.c) reached only through the EirDisasmSink function table
// below, so linking the checks alone never pulls in the text composition.
//
// Failure returns fill `err` (a caller-owned buffer, always NUL-terminated) and
// the decoder never guesses past a malformed byte. The negative-path unit test
// that feeds this deliberately-corrupted payloads is tests/test_eir_decode.cpp.

#include <stddef.h>
#include <stdint.h>

#include "ember_eir.h"

#ifdef __cplusplus
extern "C" {
#endif

// Summary of a successful validation (all fields 0 on failure).
typedef struct {
    uint64_t instr_count; // EIR instructions decoded
    uint64_t block_count; // basic blocks across all functions
    uint32_t func_count;  // defined functions
    uint32_t eir_on_disk; // compressed EIR section size (0 if not from a container)
    uint64_t spill_ops;   // FMT_SPILL (RELOAD/SPILL) instructions — 0 if the payload never spilled
} EirValidateSummary;

// Bounds on the two file-derived sizes both JITs consume with no check of their
// own (ADR 0006 §9; the interpreter checks both, the backends check neither).
// Neither can be measured against the actual flat region: this validator sees
// the wire payload only, and `flat_region_size` lives in the Ember_EirHeader
// that eir_extract_payload has already stripped. So each is bounded by the
// largest value any engine could ever honour.
//
// A memset address is a 32-bit VA, so no fill can legitimately run past the
// 4 GiB u32 window the reservation covers (EIR_JIT_RESERVE, ember_eir_jit_rt.c).
// This rejects only the structurally impossible: a large-but-addressable fill
// still walks sequentially into the PROT_NONE band and faults cleanly, so the
// bound is defence in depth rather than the containment. Largest fill measured
// across the corpus is 31.5 MiB (mollusk), ~130x under the bound.
#define EIR_MAX_MEMSET_LEN ((uint64_t)4 << 30)
// Every consumer sizes its alloca arena at 1 MiB — EIR_PLAYER_ALLOCA_ARENA in
// src/ember_player_eir.c, `alloca_arena` in snapshot_eir.c and
// snapshot_eir_jit.c — so a single slot bigger than the whole arena can never be
// satisfied by any of them. Largest alloca measured across the corpus is 240
// bytes, so the bound has four orders of magnitude of headroom.
#define EIR_MAX_ALLOCA_SIZE ((uint64_t)1 << 20)

// Register/immediate fields per instruction. FMT_VAL and FMT_CALL are the
// widest: one destination plus up to EIR_VAL_NSRC_MASK (15) source operands.
// Every packed-register read is bounded against this, BEFORE the read — the
// operand count is file-derived and its arithmetic can underflow.
#define EIR_MAX_REGS_PER_INSTR 16

// One decoded instruction, in the shape the disassembler needs to print it.
// Which fields carry meaning is decided by `fmt`; the rest are zero.
typedef struct {
    EirOp op;
    EirFmt fmt;
    EirType rty;    // result / stored-value / vector type
    EirType aux;    // cast source, vector element, or compare operand type
    EirType imm_ty; // type governing imm[] below (a pool type means pool index)
    uint8_t pred;   // FMT_CMP / FMT_BR_CMP predicate
    uint8_t callee; // FMT_CALL callee id
    uint8_t flags;  // the format's raw flag byte (EIR_STORE_HAS_BASE, EIR_CMP_B_IMM, …)
    int is_fcmp;    // FMT_BR_CMP: fused compare is fcmp rather than icmp
    int has_result; // FMT_CALL / FMT_CALL_INTERNAL: rty is not void

    unsigned nsrc;   // FMT_VAL / FMT_CALL* source-operand count
    uint8_t immmask; // which of those operands are immediates

    unsigned rs[EIR_MAX_REGS_PER_INSTR]; // the decoded register fields, in encoding order
    // imm[i] is the immediate for operand i (set only where immmask bit i is);
    // single-immediate formats use imm[0]. A pool imm_ty makes it a pool index,
    // otherwise it is an int64_t literal reinterpreted.
    uint64_t imm[EIR_MAX_REGS_PER_INSTR];

    int64_t disp;         // FMT_LOAD / FMT_STORE / FMT_MEMSET displacement
    int64_t memset_val;   // FMT_MEMSET fill byte
    uint64_t memset_len;  // FMT_MEMSET length
    uint64_t alloca_size; // FMT_ALLOCA
    uint64_t alloca_align;
    uint64_t lane;       // FMT_INSERTELT / FMT_EXTRACTELT lane index
    uint64_t slot;       // FMT_SPILL slot index
    uint64_t fidx;       // FMT_CALL_INTERNAL target function index
    uint64_t targets[2]; // branch targets; [0] is the sole/true/default target
} EirInstr;

// Optional disassembly sink. The validator calls through this table only when a
// non-NULL sink is passed, which is what keeps ember_eir_disasm.c out of a link
// of the checks alone.
//
// An instruction is composed as instr() then, for FMT_SWITCH / FMT_SHUFFLE, one
// call per variable-length tail item, then endl(). The line is emitted by endl()
// alone, so an instruction that fails validation mid-decode prints nothing.
typedef struct {
    void (*header)(const EirSectionHeader* h);
    void (*func)(uint32_t fi, const EirFuncEntry* fe);
    void (*instr)(const EirInstr* ins);
    void (*sw_case)(int64_t val, uint64_t target);
    void (*shuf_lane)(uint64_t sel);
    void (*endl)(void);
} EirDisasmSink;

// The stdout disassembler (tools/ember_eir_disasm.c). Declared here so callers
// need one header; referencing it is what links that translation unit in.
const EirDisasmSink* eir_disasm_stdout(void);

// Parse the .emr container in [file, file+n), locate the EIR section, decompress
// it and strip its Ember_EirHeader so the result is the serializer wire format.
// Returns a malloc'd payload the caller frees, or NULL on any container/section
// error (with `err` filled). Fills the on-disk size when the pointer is non-null.
uint8_t* eir_extract_payload(const uint8_t* file, size_t n, size_t* payload_size, uint32_t* eir_on_disk, char* err,
                             size_t errlen);

// Decode + validate a decompressed EIR section payload. `dis` may be NULL; when
// it is not, the header, per-function lines and per-instruction disassembly are
// written through it. Fills `out` (instr/block/func counts) on success.
// Returns 0 on success, -1 on failure.
int eir_validate_payload(const uint8_t* pay, size_t pay_size, const EirDisasmSink* dis, char* err, size_t errlen,
                         EirValidateSummary* out);

// Convenience: extract the EIR section from a full .emr image, then validate it.
// Fills the on-disk size in `out` for size reporting. Returns 0 / -1 as above.
int eir_validate_file(const uint8_t* file, size_t n, const EirDisasmSink* dis, char* err, size_t errlen,
                      EirValidateSummary* out);

#ifdef __cplusplus
}
#endif

#pragma once

// EIR round-trip decoder + validator: every instruction decodes, branch targets land in
// range, register fields stay within their class budget, pool indices resolve, each of
// the three byte streams is consumed exactly to its recorded length, and the block count
// matches the function table.
//
// Pure C because the shipping player links it — `play_eir` carries no libstdc++ (ADR
// 0006 §2) — and it is the only copy of the check set, since a second would drift.
// The disassembler is a separate TU reached only through EirDisasmSink below, so linking
// the checks alone never pulls in text composition.
//
// Failure returns fill `err` (caller-owned, always NUL-terminated); the decoder never
// guesses past a malformed byte. Negative-path tests: tests/test_eir_decode.cpp.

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

// Bounds on the two file-derived sizes both JITs consume unchecked (ADR 0006 §9).
// Neither can be measured against the real flat region — this validator sees the wire
// payload only, and `flat_region_size` lives in the stripped Ember_EirHeader — so each
// is bounded by the largest value any engine could honour.
//
// A memset address is a 32-bit VA, so no legitimate fill runs past the 4 GiB u32 window
// the reservation covers (EIR_JIT_RESERVE, ember_eir_jit_rt.c). Defence in depth, not
// the containment: an addressable overlong fill still walks into the PROT_NONE band and
// faults cleanly. Largest corpus fill is 31.5 MiB (mollusk), ~130x under the bound.
#define EIR_MAX_MEMSET_LEN ((uint64_t)4 << 30)
// Every consumer sizes its alloca arena at 1 MiB (EIR_PLAYER_ALLOCA_ARENA,
// src/ember_player_eir.c; `alloca_arena` in snapshot_eir.c / snapshot_eir_jit.c), so a
// slot bigger than the arena can never be satisfied. Largest corpus alloca is 240 bytes.
#define EIR_MAX_ALLOCA_SIZE ((uint64_t)1 << 20)

// Register/immediate fields per instruction. FMT_VAL and FMT_CALL are widest: one dest
// plus up to EIR_VAL_NSRC_MASK (15) sources. Every packed-register read is bounded
// against this BEFORE the read — the operand count is file-derived and can underflow.
#define EIR_MAX_REGS_PER_INSTR 16

// One decoded instruction, shaped for the disassembler. `fmt` decides which fields carry
// meaning; the rest are zero.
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
    // Immediate for operand i, set only where immmask bit i is; single-immediate formats
    // use imm[0]. A pool imm_ty makes it a pool index, else a reinterpreted int64_t.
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

// Optional disassembly sink; a NULL sink keeps ember_eir_disasm.c out of the link.
// An instruction is composed as instr(), then one call per variable-length tail item for
// FMT_SWITCH / FMT_SHUFFLE, then endl(). Only endl() emits the line, so an instruction
// that fails validation mid-decode prints nothing.
typedef struct {
    void (*header)(const EirSectionHeader* h);
    void (*func)(uint32_t fi, const EirFuncEntry* fe);
    void (*instr)(const EirInstr* ins);
    void (*sw_case)(int64_t val, uint64_t target);
    void (*shuf_lane)(uint64_t sel);
    void (*endl)(void);
} EirDisasmSink;

// The stdout disassembler (tools/ember_eir_disasm.c); referencing it links that TU in.
const EirDisasmSink* eir_disasm_stdout(void);

// Locate the EIR section in the .emr image [file, file+n), decompress it and strip its
// Ember_EirHeader, leaving the serializer wire format. Returns a malloc'd payload the
// caller frees, or NULL with `err` filled.
uint8_t* eir_extract_payload(const uint8_t* file, size_t n, size_t* payload_size, uint32_t* eir_on_disk, char* err,
                             size_t errlen);

// Decode + validate a decompressed EIR payload, writing disassembly through `dis` when
// it is non-NULL. Fills `out` on success. Returns 0 / -1.
int eir_validate_payload(const uint8_t* pay, size_t pay_size, const EirDisasmSink* dis, char* err, size_t errlen,
                         EirValidateSummary* out);

// Extract the EIR section from a full .emr image, then validate it. Also fills the
// on-disk size in `out`. Returns 0 / -1.
int eir_validate_file(const uint8_t* file, size_t n, const EirDisasmSink* dis, char* err, size_t errlen,
                      EirValidateSummary* out);

#ifdef __cplusplus
}
#endif

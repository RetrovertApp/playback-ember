#pragma once

// ember_eir.h — shared spec for the Ember register IR ("EIR"), v0.
//
// This header is the single source of truth for the EIR wire format: the
// section header, register budget, opcode/type/predicate/callee enumerations,
// and the mnemonic tables. Both the rip-time serializer
// (tools/ember_eir_serialize.cpp, C++/LLVM) and the disassembler/validator
// (tools/ember_eir_dump.cpp, pure C++) include it, so the two can never drift.
//
// It is intentionally dependency-free (only <stdint.h>) so a future
// dependency-free C player/interpreter can reuse it verbatim. The format spec
// prose lives in docs/design/eir-format-v0.md; keep the two in sync.
//
// v0 (issue #55) covered the single-function op set fluxerator (4klang) emits
// after lift + LLVM O2 (see the spike inventory in
// docs/history/2026-07-19-custom-ir-spike.md). v1 (issue #58) widens it to the
// multi-function .kklangzeug / proto-kzg modules: an entry index in the header,
// per-function parameters (the params stream), internal calls (CALL_INTERNAL),
// one stack alloca (ALLOCA), and the fshl/fshr/freeze/udiv-family ops. v4
// (issue #84) adds FMIN/FMAX, into which the serializer folds the compare+select
// pair the lifter emits for x86 MINPD/MAXPD. v5 (issue #86) adds TRAP, the
// nullary terminator the lifter's llvm.trap guard maps to. The format carries NO
// backward-compatibility promise: breaking changes bump EIR_VERSION and the
// corpus is re-ripped (ADR 0005).

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Container -------------------------------------------------------------

// The section FourCC for the EIR payload inside an .emr container
// (EMBER_SECT_EIR, "EIR0" LE) lives with every other EMBER_SECT_* in
// src/ember_format.h — the container's single source of truth. This header
// stays container-agnostic (only <stdint.h>) so a dependency-free C player can
// reuse it verbatim; it defines only the EIR payload's own magic below.

#define EIR_MAGIC0 'E'
#define EIR_MAGIC1 'I'
#define EIR_MAGIC2 'R'
#define EIR_MAGIC3 '0'

#define EIR_VERSION 5

// Fixed offline register budget (ADR 0005). Physical registers are 0..budget-1;
// INT register EIR_INT_BUDGET (14) is the pinned flat-memory base, and the top
// 4-bit encoding (15) is reserved/future. When a function's peak live INT/VEC
// pressure exceeds the budget (measured: 29% of the 4klang corpus and the
// mentor-class entry), the serializer spills: it reserves the top few colors of
// the class as reload scratch, colors the rest at the reduced budget, and emits
// explicit EIR_OP_RELOAD / EIR_OP_SPILL around the spilled values' uses/defs
// (issue #67). Scratch registers are carved from within 0..budget-1, so every
// emitted register field still satisfies the class range checks unchanged.
#define EIR_INT_BUDGET 14
#define EIR_VEC_BUDGET 12
#define EIR_REG_MAX 16 // 4-bit register field

// Maximum per-function spill slots the reference interpreter reserves per call
// frame (each slot holds up to a 128-bit value). The serializer hard-errors if a
// function needs more; no in-corpus function comes close (mentor's entry, the
// heaviest known spiller, needs ~48).
#define EIR_SPILL_SLOTS_MAX 128

// ---- Value types (4-bit; packed two-per-byte in `types` fields) ------------
typedef enum {
    EIR_T_VOID = 0,
    EIR_T_I1 = 1,
    EIR_T_I8 = 2,
    EIR_T_I16 = 3,
    EIR_T_I32 = 4,
    EIR_T_I64 = 5,
    EIR_T_F32 = 6,
    EIR_T_F64 = 7,
    EIR_T_PTR = 8, // 32-bit pointer (integer register class)
    // 128-bit vector interpretations (v2, issue #59 — the Oidos SSE2 path). All
    // four are the SAME 128-bit VEC register, differing only in how the op reads
    // its lanes. A `<2 x i1>` comparison mask is carried in one of the integer
    // interpretations (V2I64 for a 2-lane / f64 compare, V4I32 for a 4-lane /
    // f32 compare): each true lane is all-ones, matching an SSE2 cmppd/cmpps
    // result so a following select is a per-lane blend.
    EIR_T_V2F64 = 9,
    EIR_T_V4F32 = 10,
    EIR_T_V2I64 = 11,
    EIR_T_V4I32 = 12,
    // v2f32 is a 64-bit half-register vector (2 floats in the low lane), the
    // CVTPD2PS / CVTPS2PD staging type: the low two lanes of an xmm produced by a
    // packed double<->float convert. Unlike the types above it is 64-bit, so it
    // loads/stores 8 bytes and occupies only the low 64 bits of a VEC register.
    EIR_T_V2F32 = 13,
    EIR_T_COUNT
} EirType;

// Register class an EirType lives in.
typedef enum { EIR_RC_NONE = 0, EIR_RC_INT = 1, EIR_RC_VEC = 2 } EirRegClass;

static inline EirRegClass eir_type_class(EirType t) {
    switch (t) {
        case EIR_T_I1:
        case EIR_T_I8:
        case EIR_T_I16:
        case EIR_T_I32:
        case EIR_T_I64:
        case EIR_T_PTR:
            return EIR_RC_INT;
        case EIR_T_F32:
        case EIR_T_F64:
        case EIR_T_V2F64:
        case EIR_T_V4F32:
        case EIR_T_V2I64:
        case EIR_T_V4I32:
        case EIR_T_V2F32:
            return EIR_RC_VEC;
        default:
            return EIR_RC_NONE;
    }
}

// True for the vector interpretations (v2). Scalar f32/f64 are NOT vectors — they
// occupy only the low lane of a VEC register. All are 128-bit except v2f32 (64).
static inline int eir_type_is_vec(EirType t) {
    return t == EIR_T_V2F64 || t == EIR_T_V4F32 || t == EIR_T_V2I64 || t == EIR_T_V4I32 || t == EIR_T_V2F32;
}

// Lane count of a vector type (0 for non-vector types).
static inline unsigned eir_vec_lanes(EirType t) {
    switch (t) {
        case EIR_T_V2F64:
        case EIR_T_V2I64:
        case EIR_T_V2F32:
            return 2;
        case EIR_T_V4F32:
        case EIR_T_V4I32:
            return 4;
        default:
            return 0;
    }
}

// Scalar element type of a vector type (EIR_T_VOID for non-vector).
static inline EirType eir_vec_elem(EirType t) {
    switch (t) {
        case EIR_T_V2F64:
            return EIR_T_F64;
        case EIR_T_V4F32:
        case EIR_T_V2F32:
            return EIR_T_F32;
        case EIR_T_V2I64:
            return EIR_T_I64;
        case EIR_T_V4I32:
            return EIR_T_I32;
        default:
            return EIR_T_VOID;
    }
}

// Total width in bits of a vector type (128 for full-register types; 64 for the
// half-register v2f32). Non-vector types return 0 here — use type width elsewhere.
static inline unsigned eir_vec_bits(EirType t) {
    return t == EIR_T_V2F32 ? 64 : (eir_type_is_vec(t) ? 128 : 0);
}

static inline const char* eir_type_name(EirType t) {
    switch (t) {
        case EIR_T_VOID:
            return "void";
        case EIR_T_I1:
            return "i1";
        case EIR_T_I8:
            return "i8";
        case EIR_T_I16:
            return "i16";
        case EIR_T_I32:
            return "i32";
        case EIR_T_I64:
            return "i64";
        case EIR_T_F32:
            return "f32";
        case EIR_T_F64:
            return "f64";
        case EIR_T_PTR:
            return "ptr";
        case EIR_T_V2F64:
            return "v2f64";
        case EIR_T_V4F32:
            return "v4f32";
        case EIR_T_V2I64:
            return "v2i64";
        case EIR_T_V4I32:
            return "v4i32";
        case EIR_T_V2F32:
            return "v2f32";
        default:
            return "?";
    }
}

// ---- Opcodes (u8) ----------------------------------------------------------
// Grouped by wire format (see FMT_* mapping in eir_op_fmt and the spec doc).
typedef enum {
    // Value-producing generic ops (FMT_VAL): dst + source operands.
    EIR_OP_ADD = 0,
    EIR_OP_SUB,
    EIR_OP_MUL,
    EIR_OP_AND,
    EIR_OP_OR,
    EIR_OP_XOR,
    EIR_OP_SHL,
    EIR_OP_LSHR,
    EIR_OP_ASHR,
    EIR_OP_FADD,
    EIR_OP_FSUB,
    EIR_OP_FMUL,
    EIR_OP_FDIV,
    EIR_OP_FNEG,
    EIR_OP_SELECT,
    EIR_OP_SEXT,
    EIR_OP_ZEXT,
    EIR_OP_TRUNC, // integer truncation
    EIR_OP_FPEXT,
    EIR_OP_FPTRUNC,
    EIR_OP_SITOFP,
    EIR_OP_UITOFP,
    EIR_OP_FPTOSI,
    EIR_OP_FPTOUI,
    EIR_OP_BITCAST,
    EIR_OP_PTRTOINT,
    EIR_OP_INTTOPTR,
    EIR_OP_GEP,    // non-folded getelementptr producing an address value
    EIR_OP_FSHL,   // funnel shift left  (llvm.fshl): dst = fshl(a, b, shift)
    EIR_OP_FSHR,   // funnel shift right (llvm.fshr): dst = fshr(a, b, shift)
    EIR_OP_FREEZE, // freeze: dst = src (poison-resolving pass-through copy)
    EIR_OP_UDIV,   // unsigned integer divide
    EIR_OP_SDIV,   // signed integer divide
    EIR_OP_UREM,   // unsigned integer remainder
    EIR_OP_SREM,   // signed integer remainder

    // Memory (FMT_LOAD / FMT_STORE): folded [base?+disp] against the pinned mem base.
    EIR_OP_LOAD,
    EIR_OP_STORE,

    // Compare producing i1 (FMT_CMP).
    EIR_OP_ICMP,
    EIR_OP_FCMP,

    // Control flow.
    EIR_OP_BR,          // FMT_BR
    EIR_OP_BR_COND,     // FMT_BR_COND
    EIR_OP_BR_CMP,      // FMT_BR_CMP (fused compare+branch)
    EIR_OP_SWITCH,      // FMT_SWITCH
    EIR_OP_RET,         // FMT_NULLARY
    EIR_OP_UNREACHABLE, // FMT_NULLARY

    // Phi resolution moves (FMT_MOV / FMT_MOV_IMM).
    EIR_OP_MOV,
    EIR_OP_MOV_IMM,

    // Calls (FMT_CALL for math intrinsics, FMT_MEMSET for memset).
    EIR_OP_CALL,
    EIR_OP_MEMSET,

    // Stack slot for an alloca (FMT_ALLOCA): dst = base address of `size` bytes
    // reserved in the interpreter's per-call alloca arena (v1, kklangzeug).
    EIR_OP_ALLOCA,

    // Call to a module-internal EIR function by index (FMT_CALL_INTERNAL): args
    // are marshalled positionally into the callee's parameter registers (v1).
    EIR_OP_CALL_INTERNAL,

    // 128-bit vector lane ops (v2, issue #59). Packed vector arithmetic reuses
    // the scalar FADD/FMUL/… and AND/OR/XOR/SELECT/BITCAST/LOAD/STORE/FCMP ops
    // with a vector result type; these three have no scalar equivalent.
    EIR_OP_SHUFFLE,    // FMT_SHUFFLE: shufflevector (per-lane source selection)
    EIR_OP_INSERTELT,  // FMT_INSERTELT: insertelement (one scalar into a lane)
    EIR_OP_EXTRACTELT, // FMT_EXTRACTELT: extractelement (one lane to a scalar)

    // Register-spill support (v3, issue #67). Both use FMT_SPILL: a type byte
    // (register class + width), one register, and a per-function spill-slot
    // index. RELOAD copies slot -> register (before a spilled value's use);
    // SPILL copies register -> slot (after a spilled value's def).
    EIR_OP_RELOAD,
    EIR_OP_SPILL,

    // Float min/max (v4, issue #84). FMT_VAL, two operands, scalar or packed
    // float. Semantics are x86 MINSD/MINPD / MAXSD/MAXPD *exactly*:
    //   FMIN(a, b) = (a <  b) ? a : b
    //   FMAX(a, b) = (a >  b) ? a : b
    // i.e. unordered (either operand NaN) or equal operands yield `b`, and the
    // operands are NOT interchangeable. The serializer only ever forms these by
    // rewriting the `select(fcmp olt/ogt(a, b), a, b)` pair the lifter emits for
    // MINPD/MAXPD, so the rewrite is bit-exact by construction.
    EIR_OP_FMIN,
    EIR_OP_FMAX,

    // Trap (v5, issue #86). FMT_NULLARY terminator, no operands: the lifter's
    // "loud, never silently wrong" escape hatch (llvm.trap) for a path it proved
    // it cannot model — currently the caller-flag validity guard in
    // tools/x86_lift.cpp. Reaching it at runtime is a bug in the lift, so both
    // backends must fail loudly: the interpreter aborts the run with an error,
    // the JIT emits ud2 (SIGILL). Never silently continue.
    EIR_OP_TRAP,

    EIR_OP_COUNT
} EirOp;

// Wire-format classes.
typedef enum {
    EIR_FMT_VAL,
    EIR_FMT_LOAD,
    EIR_FMT_STORE,
    EIR_FMT_CMP,
    EIR_FMT_BR,
    EIR_FMT_BR_COND,
    EIR_FMT_BR_CMP,
    EIR_FMT_SWITCH,
    EIR_FMT_NULLARY,
    EIR_FMT_MOV,
    EIR_FMT_MOV_IMM,
    EIR_FMT_CALL,
    EIR_FMT_MEMSET,
    EIR_FMT_ALLOCA,
    EIR_FMT_CALL_INTERNAL,
    EIR_FMT_SHUFFLE,
    EIR_FMT_INSERTELT,
    EIR_FMT_EXTRACTELT,
    EIR_FMT_SPILL
} EirFmt;

static inline int eir_op_is_terminator(EirOp op) {
    return op == EIR_OP_BR || op == EIR_OP_BR_COND || op == EIR_OP_BR_CMP || op == EIR_OP_SWITCH || op == EIR_OP_RET
           || op == EIR_OP_UNREACHABLE || op == EIR_OP_TRAP;
}

static inline EirFmt eir_op_fmt(EirOp op) {
    switch (op) {
        case EIR_OP_LOAD:
            return EIR_FMT_LOAD;
        case EIR_OP_STORE:
            return EIR_FMT_STORE;
        case EIR_OP_ICMP:
        case EIR_OP_FCMP:
            return EIR_FMT_CMP;
        case EIR_OP_BR:
            return EIR_FMT_BR;
        case EIR_OP_BR_COND:
            return EIR_FMT_BR_COND;
        case EIR_OP_BR_CMP:
            return EIR_FMT_BR_CMP;
        case EIR_OP_SWITCH:
            return EIR_FMT_SWITCH;
        case EIR_OP_RET:
        case EIR_OP_UNREACHABLE:
        case EIR_OP_TRAP:
            return EIR_FMT_NULLARY;
        case EIR_OP_MOV:
            return EIR_FMT_MOV;
        case EIR_OP_MOV_IMM:
            return EIR_FMT_MOV_IMM;
        case EIR_OP_CALL:
            return EIR_FMT_CALL;
        case EIR_OP_MEMSET:
            return EIR_FMT_MEMSET;
        case EIR_OP_ALLOCA:
            return EIR_FMT_ALLOCA;
        case EIR_OP_CALL_INTERNAL:
            return EIR_FMT_CALL_INTERNAL;
        case EIR_OP_SHUFFLE:
            return EIR_FMT_SHUFFLE;
        case EIR_OP_INSERTELT:
            return EIR_FMT_INSERTELT;
        case EIR_OP_EXTRACTELT:
            return EIR_FMT_EXTRACTELT;
        case EIR_OP_RELOAD:
        case EIR_OP_SPILL:
            return EIR_FMT_SPILL;
        default:
            return EIR_FMT_VAL; // all value-producing generic ops
    }
}

static inline const char* eir_op_name(EirOp op) {
    switch (op) {
        case EIR_OP_ADD:
            return "add";
        case EIR_OP_SUB:
            return "sub";
        case EIR_OP_MUL:
            return "mul";
        case EIR_OP_AND:
            return "and";
        case EIR_OP_OR:
            return "or";
        case EIR_OP_XOR:
            return "xor";
        case EIR_OP_SHL:
            return "shl";
        case EIR_OP_LSHR:
            return "lshr";
        case EIR_OP_ASHR:
            return "ashr";
        case EIR_OP_FADD:
            return "fadd";
        case EIR_OP_FSUB:
            return "fsub";
        case EIR_OP_FMUL:
            return "fmul";
        case EIR_OP_FDIV:
            return "fdiv";
        case EIR_OP_FNEG:
            return "fneg";
        case EIR_OP_SELECT:
            return "select";
        case EIR_OP_SEXT:
            return "sext";
        case EIR_OP_ZEXT:
            return "zext";
        case EIR_OP_TRUNC:
            return "trunc";
        case EIR_OP_FPEXT:
            return "fpext";
        case EIR_OP_FPTRUNC:
            return "fptrunc";
        case EIR_OP_SITOFP:
            return "sitofp";
        case EIR_OP_UITOFP:
            return "uitofp";
        case EIR_OP_FPTOSI:
            return "fptosi";
        case EIR_OP_FPTOUI:
            return "fptoui";
        case EIR_OP_BITCAST:
            return "bitcast";
        case EIR_OP_PTRTOINT:
            return "ptrtoint";
        case EIR_OP_INTTOPTR:
            return "inttoptr";
        case EIR_OP_GEP:
            return "gep";
        case EIR_OP_FSHL:
            return "fshl";
        case EIR_OP_FSHR:
            return "fshr";
        case EIR_OP_FREEZE:
            return "freeze";
        case EIR_OP_UDIV:
            return "udiv";
        case EIR_OP_SDIV:
            return "sdiv";
        case EIR_OP_UREM:
            return "urem";
        case EIR_OP_SREM:
            return "srem";
        case EIR_OP_LOAD:
            return "load";
        case EIR_OP_STORE:
            return "store";
        case EIR_OP_ICMP:
            return "icmp";
        case EIR_OP_FCMP:
            return "fcmp";
        case EIR_OP_BR:
            return "br";
        case EIR_OP_BR_COND:
            return "br_cond";
        case EIR_OP_BR_CMP:
            return "br_cmp";
        case EIR_OP_SWITCH:
            return "switch";
        case EIR_OP_RET:
            return "ret";
        case EIR_OP_UNREACHABLE:
            return "unreachable";
        case EIR_OP_MOV:
            return "mov";
        case EIR_OP_MOV_IMM:
            return "mov_imm";
        case EIR_OP_CALL:
            return "call";
        case EIR_OP_MEMSET:
            return "memset";
        case EIR_OP_ALLOCA:
            return "alloca";
        case EIR_OP_CALL_INTERNAL:
            return "call_internal";
        case EIR_OP_SHUFFLE:
            return "shuffle";
        case EIR_OP_INSERTELT:
            return "insertelt";
        case EIR_OP_EXTRACTELT:
            return "extractelt";
        case EIR_OP_RELOAD:
            return "reload";
        case EIR_OP_SPILL:
            return "spill";
        case EIR_OP_FMIN:
            return "fmin";
        case EIR_OP_FMAX:
            return "fmax";
        case EIR_OP_TRAP:
            return "trap";
        default:
            return "?";
    }
}

// ---- Compare predicates (u8) -----------------------------------------------
// Compact EIR numbering (remapped from LLVM's CmpInst::Predicate by the
// serializer so this header stays LLVM-free). Integer and float predicates
// share the byte; which set applies is implied by the opcode (ICMP vs FCMP).
typedef enum {
    // integer predicates
    EIR_ICMP_EQ = 0,
    EIR_ICMP_NE,
    EIR_ICMP_UGT,
    EIR_ICMP_UGE,
    EIR_ICMP_ULT,
    EIR_ICMP_ULE,
    EIR_ICMP_SGT,
    EIR_ICMP_SGE,
    EIR_ICMP_SLT,
    EIR_ICMP_SLE,
    // float predicates
    EIR_FCMP_FALSE = 32,
    EIR_FCMP_OEQ,
    EIR_FCMP_OGT,
    EIR_FCMP_OGE,
    EIR_FCMP_OLT,
    EIR_FCMP_OLE,
    EIR_FCMP_ONE,
    EIR_FCMP_ORD,
    EIR_FCMP_UNO,
    EIR_FCMP_UEQ,
    EIR_FCMP_UGT,
    EIR_FCMP_UGE,
    EIR_FCMP_ULT,
    EIR_FCMP_ULE,
    EIR_FCMP_UNE,
    EIR_FCMP_TRUE
} EirPred;

static inline const char* eir_pred_name(uint8_t p) {
    switch (p) {
        case EIR_ICMP_EQ:
            return "eq";
        case EIR_ICMP_NE:
            return "ne";
        case EIR_ICMP_UGT:
            return "ugt";
        case EIR_ICMP_UGE:
            return "uge";
        case EIR_ICMP_ULT:
            return "ult";
        case EIR_ICMP_ULE:
            return "ule";
        case EIR_ICMP_SGT:
            return "sgt";
        case EIR_ICMP_SGE:
            return "sge";
        case EIR_ICMP_SLT:
            return "slt";
        case EIR_ICMP_SLE:
            return "sle";
        case EIR_FCMP_FALSE:
            return "false";
        case EIR_FCMP_OEQ:
            return "oeq";
        case EIR_FCMP_OGT:
            return "ogt";
        case EIR_FCMP_OGE:
            return "oge";
        case EIR_FCMP_OLT:
            return "olt";
        case EIR_FCMP_OLE:
            return "ole";
        case EIR_FCMP_ONE:
            return "one";
        case EIR_FCMP_ORD:
            return "ord";
        case EIR_FCMP_UNO:
            return "uno";
        case EIR_FCMP_UEQ:
            return "ueq";
        case EIR_FCMP_UGT:
            return "ugt";
        case EIR_FCMP_UGE:
            return "uge";
        case EIR_FCMP_ULT:
            return "ult";
        case EIR_FCMP_ULE:
            return "ule";
        case EIR_FCMP_UNE:
            return "une";
        case EIR_FCMP_TRUE:
            return "true";
        default:
            return "?pred";
    }
}

// ---- Runtime callees for EIR_OP_CALL (u8) ----------------------------------
// The player ships bit-exact implementations of these (from inline_math). The
// serializer maps recognized LLVM intrinsics / libm calls onto this enum and
// hard-errors on anything unknown.
typedef enum {
    EIR_CALL_FLOOR = 0,
    EIR_CALL_CEIL,
    EIR_CALL_TRUNC,
    EIR_CALL_ROUND,
    EIR_CALL_NEARBYINT,
    EIR_CALL_RINT,
    EIR_CALL_FABS,
    EIR_CALL_SQRT,
    EIR_CALL_SIN,
    EIR_CALL_COS,
    EIR_CALL_EXP2,
    EIR_CALL_LOG2,
    EIR_CALL_POW,
    EIR_CALL_FMOD,
    EIR_CALL_ATAN2,
    EIR_CALL_COUNT
} EirCallee;

static inline const char* eir_callee_name(uint8_t c) {
    switch (c) {
        case EIR_CALL_FLOOR:
            return "floor";
        case EIR_CALL_CEIL:
            return "ceil";
        case EIR_CALL_TRUNC:
            return "trunc";
        case EIR_CALL_ROUND:
            return "round";
        case EIR_CALL_NEARBYINT:
            return "nearbyint";
        case EIR_CALL_RINT:
            return "rint";
        case EIR_CALL_FABS:
            return "fabs";
        case EIR_CALL_SQRT:
            return "sqrt";
        case EIR_CALL_SIN:
            return "sin";
        case EIR_CALL_COS:
            return "cos";
        case EIR_CALL_EXP2:
            return "exp2";
        case EIR_CALL_LOG2:
            return "log2";
        case EIR_CALL_POW:
            return "pow";
        case EIR_CALL_FMOD:
            return "fmod";
        case EIR_CALL_ATAN2:
            return "atan2";
        default:
            return "?callee";
    }
}

// ---- On-disk section layout ------------------------------------------------
// The EIR section payload (before the container's own zstd compression) is:
//   EirSectionHeader
//   v128 constant pool: v128_count * 16 raw little-endian bytes (vector consts)
//   f64 constant pool : f64_count doubles, raw little-endian bits
//   f32 constant pool : f32_count floats,  raw little-endian bits
//   function table    : func_count * EirFuncEntry
//   ops  stream       : ops_size    bytes (opcode + structural bytes)
//   regs stream       : regs_size   bytes (packed 4-bit register nibbles)
//   imms stream       : imms_size   bytes (LEB128 immediates / targets / disps)
//   params stream     : params_size bytes (one byte per parameter, see below)
//
// The params stream carries each function's parameter list (v1, multi-function
// modules with real calls): one byte per parameter, `(reg << 4) | type`, in
// LLVM argument order. The pinned flat-memory base parameter (the `i8* mem`
// argument) is encoded with reg == EIR_INT_BUDGET and type == EIR_T_PTR; every
// other parameter carries its colored register and value type. A call marshals
// its arguments positionally into the callee's parameter registers.
//
// The three per-instruction byte kinds are split into separate streams
// (ops / regs / imms) rather than interleaved. Splitting groups low-entropy
// structural bytes away from higher-entropy register/immediate bytes so the
// container's zstd finds longer matches — the spike measured this as the
// difference between compressing better and worse than the old wasm payload, and ADR 0005
// calls byte-stream regularity a format-quality requirement. The decoder walks
// the three streams in lockstep: byte counts are fully determined by the
// opcode and its structural bytes, so the streams never desync.
//
// All multi-byte header/table fields are little-endian; the imms stream uses
// LEB128 and the regs stream packs 4-bit register nibbles two per byte.

// Module flags (EirSectionHeader.flags). This byte was `reserved` and written as
// 0 through EIR v4, so setting a bit here needs no version bump: a reader that
// does not know a flag simply ignores it. Every flag must therefore be an
// OPTIMIZATION HINT whose absence is still correct — never a semantic
// requirement, or old readers would silently mis-render.
//
// EIR_FLAG_FTZ: the module wants denormal results flushed to zero (x86 MXCSR
// FTZ|DAZ, aarch64 FPCR.FZ) for the duration of its render. Set by the Oidos f32
// paired widening (issue #85), where 384 of 4600 partials leave f32's normal
// range and denormal arithmetic measured 4x SLOWER than the f64 baseline —
// without flush-to-zero the whole point of the widening inverts. A reader that
// ignores this renders the same audio to within ~1e-38, just slower.
#define EIR_FLAG_FTZ 0x01u

#pragma pack(push, 1)
typedef struct {
    uint8_t magic[4]; // 'E','I','R','0'
    uint8_t version;  // EIR_VERSION
    uint8_t int_budget;
    uint8_t vec_budget;
    uint8_t flags;       // EIR_FLAG_* (was `reserved`; readers that ignore it still decode correctly)
    uint32_t entry_func; // index of the entry function (the one the player runs)
    uint32_t func_count;
    uint32_t v128_count; // 128-bit vector constants (v2); pool sits before f64
    uint32_t f64_count;
    uint32_t f32_count;
    uint32_t ops_size;
    uint32_t regs_size;
    uint32_t imms_size;
    uint32_t params_size; // bytes in the params stream
} EirSectionHeader;

typedef struct {
    uint32_t ops_off; // byte offsets/lengths of this function's slice in each stream
    uint32_t ops_len;
    uint32_t regs_off;
    uint32_t regs_len;
    uint32_t imms_off;
    uint32_t imms_len;
    uint32_t params_off;  // offset of this function's parameter bytes in the params stream
    uint32_t bb_count;    // basic block count (valid branch targets are 0..bb_count-1)
    uint16_t int_regs;    // INT registers used (<= int_budget)
    uint16_t vec_regs;    // VEC registers used (<= vec_budget)
    uint16_t param_count; // number of parameter bytes at params_off
} EirFuncEntry;
#pragma pack(pop)

// Flag bits shared by encoder and decoder.
#define EIR_VAL_HAS_IMM 0x10u    // in FMT_VAL/FMT_CALL nsrc byte: an immmask byte follows
#define EIR_VAL_NSRC_MASK 0x0fu  // source-operand count in FMT_VAL/FMT_CALL nsrc byte
#define EIR_STORE_HAS_BASE 0x01u // FMT_STORE / FMT_LOAD / FMT_MEMSET flags
#define EIR_STORE_VAL_IMM 0x02u  // FMT_STORE flags: stored value is immediate
#define EIR_CMP_B_IMM 0x01u      // FMT_CMP / FMT_BR_CMP flags: RHS operand is immediate
#define EIR_BRCMP_IS_FCMP 0x10u  // FMT_BR_CMP types byte: fused compare is fcmp (else icmp)

// FMT_SHUFFLE flags (v2). A shuffle mask lane index selects from src0's lanes,
// then src1's lanes (concatenated); the undef sentinel marks a don't-care lane.
#define EIR_SHUF_HAS_SRC1 0x01u // a second source vector register is present
#define EIR_SHUF_UNDEF 0xffu    // per-lane mask value meaning "undef/poison lane"

// FMT_INSERTELT flags (v2): the base vector and/or the inserted scalar element
// are immediates rather than registers.
#define EIR_INS_BASE_IMM 0x01u // base vector is a v128 pool constant (else a reg)
#define EIR_INS_ELT_IMM 0x02u  // inserted scalar element is an immediate (else a reg)

#ifdef __cplusplus
}
#endif

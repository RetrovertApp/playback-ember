// EIR round-trip decoder + validator: decodes every instruction back from the three byte
// streams per the shared spec in tools/ember_eir.h. Agreement between serializer and
// decoder is the round-trip proof — bodies consume exactly to their recorded length,
// branch targets land in range, register fields stay in class budget, pool indices
// resolve. Any mismatch is a hard error; the decoder never guesses past a malformed byte.
//
// The single implementation of the check set (ADR 0006 §2), in C so the shipping player
// can link it. Failure is a sticky flag in VState rather than an exception: every reader
// and check no-ops once it is set, so the decode unwinds by falling through. Loops over
// file-derived counts MUST test it explicitly or a corrupt count spins.
//
// CLI wrapper: tools/ember_eir_dump.c. Negative-path tests: tests/test_eir_decode.cpp.

#include "ember_eir_validate.h"

#include "ember_format.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <zstd.h>

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Failure plumbing, same idiom as tools/ember_eir_interp.c. The first failure wins, so
// the message names the byte that actually broke.

static int eir_fail(char* err, size_t errlen, const char* msg) {
    if (err && errlen) {
        strncpy(err, msg, errlen - 1);
        err[errlen - 1] = 0;
    }
    return -1;
}

// Cursor over one of the three code streams.
typedef struct {
    const uint8_t* p;
    const uint8_t* end;
} Cur;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void cur_init(Cur* c, const uint8_t* base, uint32_t off, uint32_t len) {
    c->p = base + off;
    c->end = base + off + len;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cur_at_end(const Cur* c) {
    return c->p >= c->end;
}

typedef struct {
    uint8_t int_budget; // only for the pinned-base exception; see reg_field_legal
    uint8_t int_regs;   // this function's declared INT count — the real bound
    uint8_t vec_regs;   // ditto for VEC
    uint32_t v128_count;
    uint32_t f64_count;
    uint32_t f32_count;
    uint32_t bb_count;
    uint32_t func_count; // for internal-call target validation
    uint64_t instr_count;
    uint32_t block_count; // function entry starts block 0
    uint64_t spill_ops;   // FMT_SPILL instructions decoded

    const EirDisasmSink* dis;
    char* err;
    size_t errlen;
    int failed;
} VState;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void v_fail(VState* v, const char* msg) {
    if (v->failed)
        return;
    v->failed = 1;
    eir_fail(v->err, v->errlen, msg);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// printf-style variant, for errors that name the offending value.

static void v_failf(VState* v, const char* fmt, ...) {
    if (v->failed)
        return;
    v->failed = 1;
    if (v->err && v->errlen) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(v->err, v->errlen, fmt, ap);
        va_end(ap);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t v_u8(VState* v, Cur* c) {
    if (v->failed)
        return 0;
    if (c->p >= c->end) {
        v_fail(v, "read past end of function body");
        return 0;
    }
    return *c->p++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t v_uleb(VState* v, Cur* c) {
    uint64_t r = 0;
    int shift = 0;
    for (;;) {
        uint8_t b = v_u8(v, c);
        if (v->failed)
            return 0;
        r |= (uint64_t)(b & 0x7f) << shift;
        if (!(b & 0x80))
            break;
        shift += 7;
        if (shift > 63) {
            v_fail(v, "uleb128 too long");
            return 0;
        }
    }
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int64_t v_sleb(VState* v, Cur* c) {
    int64_t r = 0;
    int shift = 0;
    uint8_t b;
    do {
        b = v_u8(v, c);
        if (v->failed)
            return 0;
        r |= (int64_t)(b & 0x7f) << shift;
        shift += 7;
    } while (b & 0x80);
    if (shift < 64 && (b & 0x40))
        r |= -((int64_t)1 << shift);
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// The loosest bound any register field can pass, whatever its class.
//
// The bound is the FUNCTION's count, not the module budget, because that is what the
// engines initialise: the x64 prologue zeroes only registers below fe.int_regs /
// fe.vec_regs, so a module declaring int_regs = 0 and naming r4 would read whatever the
// host left there (rdi, the flat-memory base). The interpreter zeroes its whole file, so
// the engines would also disagree. The pinned base lives outside int_regs by construction
// and is the one legal exception.

static int reg_field_legal(const VState* v, unsigned r) {
    return r < v->int_regs || r < v->vec_regs || r == v->int_budget;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Read `n` packed 4-bit register ids (ceil(n/2) bytes) into `rs`, checking each against
// reg_field_legal. Per-class checks come later from check_reg_class.
//
// `n` is file-derived and its arithmetic can underflow (operand count minus immediate
// count), so it is bounded against the destination BEFORE the read — that underflow is
// exactly the smash ADR 0006 records.

static void read_regs(VState* v, Cur* c, unsigned n, unsigned* rs) {
    unsigned bytes, i, got = 0;
    if (v->failed)
        return;
    if (n > EIR_MAX_REGS_PER_INSTR) {
        v_failf(v, "instruction reads %u register fields, more than the %d an instruction can have", n,
                EIR_MAX_REGS_PER_INSTR);
        return;
    }
    bytes = (n + 1) / 2;
    for (i = 0; i < bytes; i++) {
        uint8_t b = v_u8(v, c);
        if (v->failed)
            return;
        rs[got++] = (unsigned)(b >> 4);
        if (got < n)
            rs[got++] = (unsigned)(b & 0xf);
    }
    for (i = 0; i < got; i++)
        if (!reg_field_legal(v, rs[i])) {
            v_failf(v, "register field %u out of range", rs[i]);
            return;
        }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_reg_class(VState* v, unsigned r, EirRegClass cls) {
    if (v->failed)
        return;
    if (cls == EIR_RC_VEC && r >= v->vec_regs)
        v_failf(v, "vector register %u exceeds the function's VEC register count", r);
    if (cls == EIR_RC_INT && r >= v->int_regs && r != v->int_budget)
        v_failf(v, "integer register %u exceeds the function's INT register count", r);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_target(VState* v, uint64_t t) {
    if (v->failed)
        return;
    if (t >= v->bb_count)
        v_failf(v, "branch target %llu >= bb_count %u", (unsigned long long)t, v->bb_count);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_pool(VState* v, uint64_t idx, uint32_t count, const char* what) {
    if (v->failed)
        return;
    if (idx >= count)
        v_failf(v, "%s pool index out of range", what);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Decode one immediate of auxiliary type `aux`, validating pool indices. Returns a pool
// index for a pool type and an int64_t bit pattern otherwise; the disassembler re-reads
// EirInstr::imm_ty to tell them apart.

static uint64_t decode_imm(VState* v, Cur* c, EirType aux) {
    uint64_t idx;
    if (eir_type_is_vec(aux)) {
        idx = v_uleb(v, c);
        check_pool(v, idx, v->v128_count, "v128");
        return idx;
    }
    if (aux == EIR_T_F32) {
        idx = v_uleb(v, c);
        check_pool(v, idx, v->f32_count, "f32");
        return idx;
    }
    if (aux == EIR_T_F64) {
        idx = v_uleb(v, c);
        check_pool(v, idx, v->f64_count, "f64");
        return idx;
    }
    return (uint64_t)v_sleb(v, c);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static unsigned popcount8(uint8_t x) {
    unsigned n = 0;
    while (x) {
        n += x & 1;
        x >>= 1;
    }
    return n;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Split a packed types byte into result and auxiliary halves. FMT_BR_CMP deliberately
// does NOT use this — its high nibble carries EIR_BRCMP_IS_FCMP, not a second type.

static void decode_types(VState* v, Cur* co, EirType* rty, EirType* aux) {
    uint8_t types = v_u8(v, co);
    *rty = (EirType)(types & 0xf);
    *aux = (EirType)(types >> 4);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Shared tail of FMT_VAL / FMT_CALL / FMT_CALL_INTERNAL: nsrc byte, optional immmask,
// and the operand-count arithmetic. Returns the register field count the operands imply.
// `mask_err` is per-format because the three messages differ and error text is a contract.

static unsigned decode_nsrc(VState* v, Cur* co, EirInstr* ins, const char* mask_err) {
    uint8_t nsrcf = v_u8(v, co);
    uint8_t valid, immmask;
    ins->nsrc = nsrcf & EIR_VAL_NSRC_MASK;
    immmask = (nsrcf & EIR_VAL_HAS_IMM) ? v_u8(v, co) : 0;
    ins->immmask = immmask;
    if (v->failed)
        return 0;
    valid = (ins->nsrc >= 8) ? 0xff : (uint8_t)((1u << ins->nsrc) - 1);
    if (immmask & ~valid) {
        v_fail(v, mask_err);
        return 0;
    }
    return ins->nsrc - popcount8(immmask);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Decode one instruction: opcode + structural bytes from `co`, packed registers from
// `cr`, LEB immediates/targets from `ci`. Byte counts are fully determined by the opcode
// and its structural bytes, so the streams stay in lockstep. A failure sets v->failed and
// every later step falls through, so a malformed instruction never emits a disasm line.

static void decode_instr(VState* v, Cur* co, Cur* cr, Cur* ci) {
    EirInstr ins;
    uint8_t opb, types;
    unsigned i, reg_i, nreg;
    EirOp op;

    memset(&ins, 0, sizeof(ins));

    opb = v_u8(v, co);
    if (v->failed)
        return;
    if (opb >= EIR_OP_COUNT) {
        v_failf(v, "unknown opcode byte %u", opb);
        return;
    }
    op = (EirOp)opb;
    ins.op = op;
    ins.fmt = eir_op_fmt(op);
    v->instr_count++;

    switch (ins.fmt) {
        case EIR_FMT_VAL: {
            int is_cast;
            decode_types(v, co, &ins.rty, &ins.aux);
            ins.imm_ty = ins.aux;
            nreg = 1 + decode_nsrc(v, co, &ins, "immmask has bits set beyond the operand count"); // +1 for dst
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], eir_type_class(ins.rty));
            // A cast's sole register source has the auxiliary (source) type class. Non-cast
            // value ops mix operand classes (a select's i1 condition beside VEC values), so
            // their sources keep only the generic 4-bit bound from read_regs.
            is_cast
                = (op == EIR_OP_SEXT || op == EIR_OP_ZEXT || op == EIR_OP_TRUNC || op == EIR_OP_FPEXT
                   || op == EIR_OP_FPTRUNC || op == EIR_OP_SITOFP || op == EIR_OP_UITOFP || op == EIR_OP_FPTOSI
                   || op == EIR_OP_FPTOUI || op == EIR_OP_BITCAST || op == EIR_OP_PTRTOINT || op == EIR_OP_INTTOPTR);
            if (is_cast && nreg >= 2)
                check_reg_class(v, ins.rs[1], eir_type_class(ins.aux));
            // fmin/fmax are strictly binary over float scalars or vectors; an integer or
            // unary form would mean a mis-encoded fusion.
            if (op == EIR_OP_FMIN || op == EIR_OP_FMAX) {
                EirType et;
                if (!v->failed && ins.nsrc != 2)
                    v_failf(v, "%s takes exactly two operands", eir_op_name(op));
                et = eir_type_is_vec(ins.rty) ? eir_vec_elem(ins.rty) : ins.rty;
                if (!v->failed && et != EIR_T_F32 && et != EIR_T_F64)
                    v_failf(v, "%s on a non-float type", eir_op_name(op));
            }
            for (i = 0; i < ins.nsrc && !v->failed; i++)
                if (ins.immmask & (1u << i))
                    ins.imm[i] = decode_imm(v, ci, ins.aux);
            break;
        }
        case EIR_FMT_LOAD: {
            ins.rty = (EirType)(v_u8(v, co) & 0xf);
            ins.flags = v_u8(v, co);
            nreg = 1 + ((ins.flags & EIR_STORE_HAS_BASE) ? 1 : 0);
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], eir_type_class(ins.rty));
            if (ins.flags & EIR_STORE_HAS_BASE)
                check_reg_class(v, ins.rs[1], EIR_RC_INT); // address base is an integer register
            ins.disp = v_sleb(v, ci);
            break;
        }
        case EIR_FMT_STORE: {
            unsigned baseidx;
            int val_imm;
            ins.rty = (EirType)(v_u8(v, co) & 0xf);
            ins.flags = v_u8(v, co);
            ins.imm_ty = ins.rty;
            val_imm = (ins.flags & EIR_STORE_VAL_IMM) != 0;
            nreg = (val_imm ? 0u : 1u) + ((ins.flags & EIR_STORE_HAS_BASE) ? 1u : 0u);
            read_regs(v, cr, nreg, ins.rs);
            if (!val_imm)
                check_reg_class(v, ins.rs[0], eir_type_class(ins.rty)); // stored value register
            baseidx = val_imm ? 0u : 1u;
            if (ins.flags & EIR_STORE_HAS_BASE)
                check_reg_class(v, ins.rs[baseidx], EIR_RC_INT); // address base
            ins.disp = v_sleb(v, ci);
            if (val_imm)
                ins.imm[0] = decode_imm(v, ci, ins.rty);
            break;
        }
        case EIR_FMT_CMP: {
            decode_types(v, co, &ins.rty, &ins.aux); // rty: i1, or a vector lane mask
            ins.imm_ty = ins.aux;
            ins.pred = v_u8(v, co);
            ins.flags = v_u8(v, co);
            nreg = 2 + ((ins.flags & EIR_CMP_B_IMM) ? 0u : 1u);
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], eir_type_class(ins.rty)); // dst: i1 (INT) or a VEC mask
            check_reg_class(v, ins.rs[1], eir_type_class(ins.aux)); // lhs has the operand type
            if (ins.flags & EIR_CMP_B_IMM)
                ins.imm[0] = decode_imm(v, ci, ins.aux);
            else
                check_reg_class(v, ins.rs[2], eir_type_class(ins.aux)); // rhs same
            break;
        }
        case EIR_FMT_BR: {
            ins.targets[0] = v_uleb(v, ci);
            check_target(v, ins.targets[0]);
            break;
        }
        case EIR_FMT_BR_COND: {
            nreg = 1;
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], EIR_RC_INT); // i1 condition
            ins.targets[0] = v_uleb(v, ci);
            ins.targets[1] = v_uleb(v, ci);
            check_target(v, ins.targets[0]);
            check_target(v, ins.targets[1]);
            break;
        }
        case EIR_FMT_BR_CMP: {
            types = v_u8(v, co);
            ins.aux = (EirType)(types & 0xf);
            ins.imm_ty = ins.aux;
            ins.is_fcmp = (types & EIR_BRCMP_IS_FCMP) != 0;
            ins.pred = v_u8(v, co);
            ins.flags = v_u8(v, co);
            nreg = 1 + ((ins.flags & EIR_CMP_B_IMM) ? 0u : 1u);
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], eir_type_class(ins.aux)); // lhs has the operand type
            if (ins.flags & EIR_CMP_B_IMM)
                ins.imm[0] = decode_imm(v, ci, ins.aux);
            else
                check_reg_class(v, ins.rs[1], eir_type_class(ins.aux)); // rhs same
            ins.targets[0] = v_uleb(v, ci);
            ins.targets[1] = v_uleb(v, ci);
            check_target(v, ins.targets[0]);
            check_target(v, ins.targets[1]);
            break;
        }
        case EIR_FMT_SWITCH: {
            uint64_t ncases, k;
            ins.aux = (EirType)(v_u8(v, co) & 0xf);
            nreg = 1;
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], eir_type_class(ins.aux)); // integer condition
            ncases = v_uleb(v, ci);
            ins.targets[0] = v_uleb(v, ci);
            check_target(v, ins.targets[0]);
            if (v->dis && !v->failed)
                v->dis->instr(&ins);
            // ncases is file-derived and capped only by the stream end, so the loop must
            // also stop on the first failure or a corrupt count spins here.
            for (k = 0; k < ncases && !v->failed; k++) {
                int64_t val = v_sleb(v, ci);
                uint64_t tgt = v_uleb(v, ci);
                check_target(v, tgt);
                if (v->dis && !v->failed)
                    v->dis->sw_case(val, tgt);
            }
            if (v->dis && !v->failed)
                v->dis->endl();
            goto terminator;
        }
        case EIR_FMT_NULLARY:
            break;
        case EIR_FMT_MOV: {
            ins.rty = (EirType)(v_u8(v, co) & 0xf);
            nreg = 2;
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], eir_type_class(ins.rty));
            check_reg_class(v, ins.rs[1], eir_type_class(ins.rty));
            break;
        }
        case EIR_FMT_MOV_IMM: {
            decode_types(v, co, &ins.rty, &ins.aux);
            ins.imm_ty = ins.aux;
            // Both engines read the immediate's SOURCE from `aux` but decide what to DO
            // with it from `rty`, and nothing ties the two, so every mismatch diverges:
            // `rty=i32, aux=f64` lands a raw pool word in a GPR on x64 where the
            // interpreter yields 0, and same-class pairs are no better. Requiring the two
            // to be the SAME type closes the class; the serializer's sole MOV_IMM site
            // already emits `aux == rty`.
            if (!v->failed && ins.rty != ins.aux) {
                v_fail(v, "mov_imm result type and immediate type differ");
                return;
            }
            nreg = 1;
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], eir_type_class(ins.rty));
            ins.imm[0] = decode_imm(v, ci, ins.aux);
            break;
        }
        case EIR_FMT_CALL: {
            ins.callee = v_u8(v, co);
            ins.rty = (EirType)(v_u8(v, co) & 0xf);
            ins.imm_ty = ins.rty;
            ins.has_result = ins.rty != EIR_T_VOID;
            nreg = (ins.has_result ? 1u : 0u)
                   + decode_nsrc(v, co, &ins, "call immmask has bits set beyond the argument count");
            read_regs(v, cr, nreg, ins.rs);
            if (ins.has_result)
                check_reg_class(v, ins.rs[0], eir_type_class(ins.rty)); // result register
            for (i = 0; i < ins.nsrc && !v->failed; i++)
                if (ins.immmask & (1u << i))
                    ins.imm[i] = decode_imm(v, ci, ins.rty);
            break;
        }
        case EIR_FMT_MEMSET: {
            ins.flags = v_u8(v, co);
            nreg = (ins.flags & EIR_STORE_HAS_BASE) ? 1u : 0u;
            read_regs(v, cr, nreg, ins.rs);
            if (ins.flags & EIR_STORE_HAS_BASE)
                check_reg_class(v, ins.rs[0], EIR_RC_INT); // address base
            ins.disp = v_sleb(v, ci);
            ins.memset_val = v_sleb(v, ci);
            ins.memset_len = v_uleb(v, ci);
            if (!v->failed && ins.memset_len > EIR_MAX_MEMSET_LEN) {
                v_failf(v, "memset length %llu exceeds the addressable window", (unsigned long long)ins.memset_len);
                return;
            }
            break;
        }
        case EIR_FMT_ALLOCA: {
            nreg = 1;
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], EIR_RC_INT); // result is a pointer
            ins.alloca_size = v_uleb(v, ci);
            ins.alloca_align = v_uleb(v, ci);
            if (!v->failed && ins.alloca_size > EIR_MAX_ALLOCA_SIZE) {
                v_failf(v, "alloca size %llu exceeds the alloca arena", (unsigned long long)ins.alloca_size);
                return;
            }
            break;
        }
        case EIR_FMT_CALL_INTERNAL: {
            unsigned nsrc_regs;
            ins.rty = (EirType)(v_u8(v, co) & 0xf);
            ins.imm_ty = EIR_T_I64; // internal-call imm args are always integer
            nsrc_regs = decode_nsrc(v, co, &ins, "internal-call immmask has bits set beyond the argument count");
            ins.has_result = ins.rty != EIR_T_VOID;
            // Only void internal calls are supported; the serializer and interpreter both
            // hard-error a non-void one, so reject it here too as a full backstop.
            if (!v->failed && ins.has_result) {
                v_fail(v, "non-void internal call is not supported in EIR v1");
                return;
            }
            ins.fidx = v_uleb(v, ci);
            if (!v->failed && ins.fidx >= v->func_count) {
                v_fail(v, "internal-call target function index out of range");
                return;
            }
            nreg = (ins.has_result ? 1u : 0u) + nsrc_regs;
            read_regs(v, cr, nreg, ins.rs);
            if (ins.has_result)
                check_reg_class(v, ins.rs[0], eir_type_class(ins.rty));
            for (i = 0; i < ins.nsrc && !v->failed; i++)
                if (ins.immmask & (1u << i))
                    ins.imm[i] = (uint64_t)v_sleb(v, ci);
            break;
        }
        case EIR_FMT_SHUFFLE: {
            uint64_t nlanes, k;
            unsigned max_sel;
            decode_types(v, co, &ins.rty, &ins.aux);
            if (!v->failed && (!eir_type_is_vec(ins.rty) || !eir_type_is_vec(ins.aux))) {
                v_fail(v, "shuffle operates on non-vector types");
                return;
            }
            ins.flags = v_u8(v, co);
            nreg = 2 + ((ins.flags & EIR_SHUF_HAS_SRC1) ? 1u : 0u);
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], EIR_RC_VEC);
            check_reg_class(v, ins.rs[1], EIR_RC_VEC);
            if (ins.flags & EIR_SHUF_HAS_SRC1)
                check_reg_class(v, ins.rs[2], EIR_RC_VEC);
            nlanes = v_uleb(v, ci);
            max_sel = ((ins.flags & EIR_SHUF_HAS_SRC1) ? 2u : 1u) * eir_vec_lanes(ins.aux);
            if (v->dis && !v->failed)
                v->dis->instr(&ins);
            // nlanes, like ncases above, is capped only by the stream end.
            for (k = 0; k < nlanes && !v->failed; k++) {
                uint64_t sel = v_uleb(v, ci);
                if (!v->failed && sel != EIR_SHUF_UNDEF && sel >= max_sel) {
                    v_fail(v, "shuffle lane selector out of range");
                    break;
                }
                if (v->dis && !v->failed)
                    v->dis->shuf_lane(sel);
            }
            if (v->dis && !v->failed)
                v->dis->endl();
            goto terminator;
        }
        case EIR_FMT_INSERTELT: {
            decode_types(v, co, &ins.rty, &ins.aux);
            ins.imm_ty = ins.aux;
            if (!v->failed && !eir_type_is_vec(ins.rty)) {
                v_fail(v, "insertelt result is not a vector type");
                return;
            }
            ins.flags = v_u8(v, co);
            nreg = 1 + ((ins.flags & EIR_INS_BASE_IMM) ? 0u : 1u) + ((ins.flags & EIR_INS_ELT_IMM) ? 0u : 1u);
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], EIR_RC_VEC); // dst vector
            reg_i = 1;
            if (!(ins.flags & EIR_INS_BASE_IMM))
                check_reg_class(v, ins.rs[reg_i++], EIR_RC_VEC); // base vector
            if (ins.flags & EIR_INS_BASE_IMM)
                // rty is vector (checked above), so this takes decode_imm's v128-pool
                // branch; going through it avoids a second copy of the bound.
                (void)decode_imm(v, ci, ins.rty);
            ins.lane = v_uleb(v, ci);
            if (!v->failed && ins.lane >= eir_vec_lanes(ins.rty)) {
                v_fail(v, "insertelt lane index out of range");
                return;
            }
            if (ins.flags & EIR_INS_ELT_IMM)
                (void)decode_imm(v, ci, ins.aux);
            else
                check_reg_class(v, ins.rs[reg_i++], eir_type_class(ins.aux)); // scalar element
            break;
        }
        case EIR_FMT_EXTRACTELT: {
            decode_types(v, co, &ins.rty, &ins.aux); // rty: scalar element, aux: source vector
            if (!v->failed && !eir_type_is_vec(ins.aux)) {
                v_fail(v, "extractelt source is not a vector type");
                return;
            }
            nreg = 2;
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], eir_type_class(ins.rty)); // scalar dst
            check_reg_class(v, ins.rs[1], EIR_RC_VEC);              // vector source
            ins.lane = v_uleb(v, ci);
            if (!v->failed && ins.lane >= eir_vec_lanes(ins.aux)) {
                v_fail(v, "extractelt lane index out of range");
                return;
            }
            break;
        }
        case EIR_FMT_SPILL: {
            // Type byte (class + width), one register, a per-function slot index. The
            // slot must fit the interpreter's per-frame spill area.
            ins.rty = (EirType)(v_u8(v, co) & 0xf);
            v->spill_ops++;
            nreg = 1;
            read_regs(v, cr, nreg, ins.rs);
            check_reg_class(v, ins.rs[0], eir_type_class(ins.rty));
            ins.slot = v_uleb(v, ci);
            if (!v->failed && ins.slot >= EIR_SPILL_SLOTS_MAX) {
                v_failf(v, "spill slot index %llu out of range", (unsigned long long)ins.slot);
                return;
            }
            break;
        }
    }

    if (v->failed)
        return;
    if (v->dis) {
        v->dis->instr(&ins);
        v->dis->endl();
    }

terminator:
    if (v->failed)
        return;
    if (eir_op_is_terminator(op) && !cur_at_end(co))
        v->block_count++; // a new block begins after every non-final terminator
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Find and decompress the EIR section out of an .emr container.

uint8_t* eir_extract_payload(const uint8_t* file, size_t n, size_t* payload_size, uint32_t* eir_on_disk, char* err,
                             size_t errlen) {
    Ember_FileHeader hdr;
    size_t table_off;
    uint16_t i;

    if (eir_on_disk)
        *eir_on_disk = 0;
    if (payload_size)
        *payload_size = 0;

    if (n < sizeof(Ember_FileHeader)) {
        eir_fail(err, errlen, "file too small for header");
        return NULL;
    }
    memcpy(&hdr, file, sizeof(hdr));
    if (hdr.magic != EMBER_MAGIC) {
        eir_fail(err, errlen, "not an Ember file (bad magic)");
        return NULL;
    }
    table_off = sizeof(Ember_FileHeader);
    if (n < table_off + (size_t)hdr.section_count * sizeof(Ember_SectionEntry)) {
        eir_fail(err, errlen, "truncated section table");
        return NULL;
    }

    for (i = 0; i < hdr.section_count; i++) {
        Ember_SectionEntry e;
        Ember_EirHeader eh;
        const uint8_t* src;
        uint8_t* buf;
        size_t size;

        memcpy(&e, file + table_off + (size_t)i * sizeof(e), sizeof(e));
        if (e.type != EMBER_SECT_EIR)
            continue;
        if ((size_t)e.offset + e.size > n) {
            eir_fail(err, errlen, "EIR section extends past EOF");
            return NULL;
        }
        src = file + e.offset;
        if (eir_on_disk)
            *eir_on_disk = e.size;

        if (e.compression == EMBER_COMP_NONE) {
            size = e.size;
            buf = (uint8_t*)malloc(size ? size : 1);
            if (!buf) {
                eir_fail(err, errlen, "out of memory decoding the EIR section");
                return NULL;
            }
            memcpy(buf, src, size);
        } else if (e.compression == EMBER_COMP_ZSTD) {
            size_t got;
            size = e.uncompressed_size;
            buf = (uint8_t*)malloc(size ? size : 1);
            if (!buf) {
                eir_fail(err, errlen, "out of memory decoding the EIR section");
                return NULL;
            }
            got = ZSTD_decompress(buf, size, src, e.size);
            if (ZSTD_isError(got) || got != size) {
                free(buf);
                eir_fail(err, errlen, "EIR zstd decompression failed");
                return NULL;
            }
        } else {
            eir_fail(err, errlen, "EIR section uses an unknown compression algorithm");
            return NULL;
        }

        // Strip Ember_EirHeader — the validator decodes the wire format only.
        if (size < sizeof(eh)) {
            free(buf);
            eir_fail(err, errlen, "EIR section too small for its header");
            return NULL;
        }
        memcpy(&eh, buf, sizeof(eh));
        if (eh.header_size < sizeof(eh) || eh.header_size > size) {
            free(buf);
            eir_fail(err, errlen, "EIR header_size out of range");
            return NULL;
        }
        size -= eh.header_size;
        memmove(buf, buf + eh.header_size, size);
        if (payload_size)
            *payload_size = size;
        return buf;
    }

    eir_fail(err, errlen, "no EIR section in file");
    return NULL;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_validate_payload(const uint8_t* pay, size_t pay_size, const EirDisasmSink* dis, char* err, size_t errlen,
                         EirValidateSummary* out) {
    EirSectionHeader h;
    size_t off, v128_bytes, f64_bytes, f32_bytes, ftab_bytes, code_bytes;
    size_t ftab_off, ops_off, regs_off, imms_off, params_off;
    const uint8_t *ops, *regs, *imms, *params;
    uint64_t total_instrs = 0, total_blocks = 0, total_spill_ops = 0;
    uint32_t fi;

    // This function never writes eir_on_disk (only the container path knows it), so zero
    // the whole summary to keep "all fields 0 on failure" and "eir_on_disk is 0 if not
    // from a container" true for a caller that did not zero it.
    if (out)
        memset(out, 0, sizeof(*out));

    if (pay_size < sizeof(EirSectionHeader))
        return eir_fail(err, errlen, "EIR payload smaller than header");
    memcpy(&h, pay, sizeof(h));
    if (h.magic[0] != EIR_MAGIC0 || h.magic[1] != EIR_MAGIC1 || h.magic[2] != EIR_MAGIC2 || h.magic[3] != EIR_MAGIC3)
        return eir_fail(err, errlen, "bad EIR magic");
    if (h.version != EIR_VERSION) {
        char msg[64];
        snprintf(msg, sizeof(msg), "unsupported EIR version %u", h.version);
        return eir_fail(err, errlen, msg);
    }

    off = sizeof(EirSectionHeader);
    v128_bytes = (size_t)h.v128_count * 16;
    f64_bytes = (size_t)h.f64_count * 8;
    f32_bytes = (size_t)h.f32_count * 4;
    ftab_bytes = (size_t)h.func_count * sizeof(EirFuncEntry);
    code_bytes = (size_t)h.ops_size + h.regs_size + h.imms_size + h.params_size;
    if (off + v128_bytes + f64_bytes + f32_bytes + ftab_bytes + code_bytes != pay_size)
        return eir_fail(err, errlen, "EIR payload size does not match header (pools+table+streams)");
    if (h.entry_func >= h.func_count)
        return eir_fail(err, errlen, "entry_func index out of range");
    ftab_off = off + v128_bytes + f64_bytes + f32_bytes;
    ops_off = ftab_off + ftab_bytes;
    regs_off = ops_off + h.ops_size;
    imms_off = regs_off + h.regs_size;
    params_off = imms_off + h.imms_size;
    ops = pay + ops_off;
    regs = pay + regs_off;
    imms = pay + imms_off;
    params = pay + params_off;

    if (dis)
        dis->header(&h);

    for (fi = 0; fi < h.func_count; fi++) {
        EirFuncEntry fe;
        VState v;
        Cur co, cr, ci;
        uint16_t pi, int_seen, vec_seen;

        memcpy(&fe, pay + ftab_off + (size_t)fi * sizeof(fe), sizeof(fe));
        if ((size_t)fe.ops_off + fe.ops_len > h.ops_size || (size_t)fe.regs_off + fe.regs_len > h.regs_size
            || (size_t)fe.imms_off + fe.imms_len > h.imms_size)
            return eir_fail(err, errlen, "function stream range out of bounds");
        if ((size_t)fe.params_off + fe.param_count > h.params_size)
            return eir_fail(err, errlen, "function params range out of bounds");
        if (fe.int_regs > h.int_budget)
            return eir_fail(err, errlen, "func int_regs exceeds budget");
        if (fe.vec_regs > h.vec_budget)
            return eir_fail(err, errlen, "func vec_regs exceeds budget");
        // Parameter descriptors: (reg << 4) | type. The register must be within the
        // function's declared count for its class, the pinned mem base (== int_budget)
        // being the exception that lives outside int_regs by construction.
        //
        // No two parameters may name the same register in the same class: both engines
        // marshal positionally, so `[(r3, ptr), (r3, i64)]` leaves r3 holding the second
        // argument while "the declared type of r3" is ambiguous.
        int_seen = 0;
        vec_seen = 0;
        for (pi = 0; pi < fe.param_count; pi++) {
            uint8_t pb = params[fe.params_off + pi];
            unsigned preg = pb >> 4;
            EirType pt = (EirType)(pb & 0xf);
            uint16_t* seen;
            if (eir_type_class(pt) == EIR_RC_VEC) {
                if (preg >= fe.vec_regs)
                    return eir_fail(err, errlen, "parameter vector register exceeds the function's VEC register count");
                seen = &vec_seen;
            } else {
                if (preg >= fe.int_regs && preg != h.int_budget)
                    return eir_fail(err, errlen, "parameter register out of range");
                seen = &int_seen;
            }
            if (*seen & (uint16_t)(1u << preg))
                return eir_fail(err, errlen, "duplicate parameter register");
            *seen |= (uint16_t)(1u << preg);
        }

        // The entry's parameters are the one set nobody marshals: the host-ABI shim only
        // PUSHes callee-saved registers and the prologue skips zeroing anything declared a
        // parameter, so an entry declaring a parameter in r1 would receive the host's live
        // rbx. Non-entry functions are safe — a validated caller writes theirs. So the
        // entry may declare the pinned memory base and nothing else.
        if (fi == h.entry_func) {
            if (fe.param_count != 1)
                return eir_fail(err, errlen, "entry function must declare exactly one parameter");
            if (params[fe.params_off] != (uint8_t)((unsigned)h.int_budget << 4 | EIR_T_PTR))
                return eir_fail(err, errlen, "entry function parameter is not the pinned memory base");
        }

        if (dis)
            dis->func(fi, &fe);

        memset(&v, 0, sizeof(v));
        v.int_budget = h.int_budget;
        v.int_regs = (uint8_t)fe.int_regs; // both bounded by their budget above
        v.vec_regs = (uint8_t)fe.vec_regs;
        v.v128_count = h.v128_count;
        v.f64_count = h.f64_count;
        v.f32_count = h.f32_count;
        v.bb_count = fe.bb_count;
        v.func_count = h.func_count;
        v.block_count = 1; // function entry starts block 0
        v.dis = dis;
        v.err = err;
        v.errlen = errlen;

        cur_init(&co, ops, fe.ops_off, fe.ops_len);
        cur_init(&cr, regs, fe.regs_off, fe.regs_len);
        cur_init(&ci, imms, fe.imms_off, fe.imms_len);
        while (!cur_at_end(&co) && !v.failed)
            decode_instr(&v, &co, &cr, &ci);
        if (v.failed)
            return -1;
        // Every stream must be consumed exactly to its recorded length.
        if (!cur_at_end(&cr) || !cur_at_end(&ci))
            return eir_fail(err, errlen, "decode did not consume the whole function body (regs/imms stream residue)");
        // The body must have ended on a terminator: block_count already counts entry as
        // block 0, and a trailing terminator does not open a new block.
        if (v.block_count != fe.bb_count) {
            char msg[96];
            snprintf(msg, sizeof(msg), "decoded block count %u != declared bb_count %u", v.block_count, fe.bb_count);
            return eir_fail(err, errlen, msg);
        }
        total_instrs += v.instr_count;
        total_blocks += fe.bb_count;
        total_spill_ops += v.spill_ops;
    }

    if (out) {
        out->instr_count = total_instrs;
        out->block_count = total_blocks;
        out->func_count = h.func_count;
        out->spill_ops = total_spill_ops;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_validate_file(const uint8_t* file, size_t n, const EirDisasmSink* dis, char* err, size_t errlen,
                      EirValidateSummary* out) {
    uint32_t eir_on_disk = 0;
    size_t pay_size = 0;
    uint8_t* payload = eir_extract_payload(file, n, &pay_size, &eir_on_disk, err, errlen);
    int rc;
    if (!payload)
        return -1;
    rc = eir_validate_payload(payload, pay_size, dis, err, errlen, out);
    free(payload);
    if (rc != 0)
        return rc;
    if (out)
        out->eir_on_disk = eir_on_disk;
    return 0;
}

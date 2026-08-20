// Reference interpreter for the Ember register IR: executes an EIR section one
// instruction at a time against a flat, base-relative memory region. It is the
// correctness anchor for the JIT backends (ADR 0005) — what this renders is by
// definition the right answer, and a backend is correct exactly when it matches within
// the audio epsilons.
//
// Decoding mirrors the validator (three streams walked in lockstep, per-instruction byte
// counts fixed by the opcode + structural bytes) but each instruction also has an effect
// on the register files / memory. INT holds i1..i64/ptr, VEC holds f32/f64/vectors; the
// pinned flat-memory base is INT register EIR_INT_BUDGET carrying linear address 0, so
// `[mem+disp]` reads memory[disp] and `[reg+disp]` reads memory[reg+disp].
//
// Phi-resolution moves (MOV / MOV_IMM) precede a terminator and lower as a true parallel
// copy: each is buffered into PhiBuf as decoded and the batch flushes at the terminator,
// so a move never observes an earlier move's result. On a critical edge the serializer
// also splits the edge, so moves can never clobber a register live along a sibling edge.

#include "ember_eir_interp.h"

#include "ember_eir.h"
#include "ember_eir_validate.h" // the load-time gate eir_module_parse calls

#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int eir_fail(char* err, size_t errlen, const char* msg) {
    if (err && errlen) {
        strncpy(err, msg, errlen - 1);
        err[errlen - 1] = 0;
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// printf-style variant, for errors that want the offending address/size.

static int eir_failf(char* err, size_t errlen, const char* fmt, ...) {
    if (err && errlen) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    return -1;
}

// Cursor over one code stream, bounds-checked.
typedef struct {
    const uint8_t* p;
    const uint8_t* end;
    int overrun;
} Cur;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void cur_init(Cur* c, const uint8_t* base, uint32_t off, uint32_t len) {
    c->p = base + off;
    c->end = base + off + len;
    c->overrun = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t cur_u8(Cur* c) {
    if (c->p >= c->end) {
        c->overrun = 1;
        return 0;
    }
    return *c->p++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t cur_uleb(Cur* c) {
    uint64_t r = 0;
    int shift = 0;
    for (;;) {
        uint8_t b = cur_u8(c);
        r |= (uint64_t)(b & 0x7f) << shift;
        if (!(b & 0x80))
            break;
        shift += 7;
        if (shift > 63)
            break;
    }
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int64_t cur_sleb(Cur* c) {
    int64_t r = 0;
    int shift = 0;
    uint8_t b;
    do {
        b = cur_u8(c);
        r |= (int64_t)(b & 0x7f) << shift;
        shift += 7;
    } while ((b & 0x80) && shift < 64);
    if (shift < 64 && (b & 0x40))
        r |= -((int64_t)1 << shift);
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Read `n` packed 4-bit register ids (ceil(n/2) bytes, high nibble first).

static void read_regs(Cur* c, unsigned n, unsigned* out) {
    unsigned bytes = (n + 1) / 2, produced = 0;
    for (unsigned i = 0; i < bytes; i++) {
        uint8_t b = cur_u8(c);
        if (produced < n)
            out[produced++] = (unsigned)(b >> 4);
        if (produced < n)
            out[produced++] = (unsigned)(b & 0xf);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static unsigned popcount8(uint8_t x) {
    unsigned n = 0;
    while (x) {
        n += x & 1u;
        x >>= 1;
    }
    return n;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Type width / register-class helpers.

static unsigned type_bits(EirType t) {
    switch (t) {
        case EIR_T_I1:
            return 1;
        case EIR_T_I8:
            return 8;
        case EIR_T_I16:
            return 16;
        case EIR_T_I32:
            return 32;
        case EIR_T_I64:
            return 64;
        case EIR_T_PTR:
            return 32;
        case EIR_T_F32:
            return 32;
        case EIR_T_F64:
            return 64;
        case EIR_T_V2F64:
        case EIR_T_V4F32:
        case EIR_T_V2I64:
        case EIR_T_V4I32:
            return 128;
        case EIR_T_V2F32:
            return 64; // half-register (2 floats in the low lane)
        default:
            return 0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t width_mask(unsigned bits) {
    return bits >= 64 ? ~(uint64_t)0 : (((uint64_t)1 << bits) - 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t zext_to(uint64_t v, EirType t) {
    return v & width_mask(type_bits(t));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int64_t sext_of(uint64_t v, unsigned bits) {
    if (bits == 0 || bits >= 64)
        return (int64_t)v;
    uint64_t m = width_mask(bits);
    v &= m;
    if (v & ((uint64_t)1 << (bits - 1)))
        v |= ~m;
    return (int64_t)v;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_int_type(EirType t) {
    return t >= EIR_T_I1 && t <= EIR_T_I64;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_fp_type(EirType t) {
    return t == EIR_T_F32 || t == EIR_T_F64;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Reject cast encodings that cannot come from valid scalar LLVM IR. The serializer only
// emits valid CastInsts; the point is to stop a malformed opcode/type pair from silently
// executing as a different cast.

static int validate_cast(EirOp op, EirType dst, EirType src, char* err, size_t errlen) {
    unsigned dbits = type_bits(dst);
    unsigned sbits = type_bits(src);
    switch (op) {
        case EIR_OP_SEXT:
        case EIR_OP_ZEXT:
            if (!is_int_type(src) || !is_int_type(dst) || sbits >= dbits)
                return eir_fail(err, errlen, "EIR integer extension requires a narrower integer source");
            break;
        case EIR_OP_TRUNC:
            if (!is_int_type(src) || !is_int_type(dst) || sbits <= dbits)
                return eir_fail(err, errlen, "EIR trunc requires a wider integer source");
            break;
        case EIR_OP_FPEXT:
            if (!is_fp_type(src) || !is_fp_type(dst) || sbits >= dbits)
                return eir_fail(err, errlen, "EIR fpext requires a narrower floating-point source");
            break;
        case EIR_OP_FPTRUNC:
            if (!is_fp_type(src) || !is_fp_type(dst) || sbits <= dbits)
                return eir_fail(err, errlen, "EIR fptrunc requires a wider floating-point source");
            break;
        case EIR_OP_SITOFP:
        case EIR_OP_UITOFP:
            if (!is_int_type(src) || !is_fp_type(dst))
                return eir_fail(err, errlen, "EIR int-to-fp cast has invalid types");
            break;
        case EIR_OP_FPTOSI:
        case EIR_OP_FPTOUI:
            if (!is_fp_type(src) || !is_int_type(dst))
                return eir_fail(err, errlen, "EIR fp-to-int cast has invalid types");
            break;
        case EIR_OP_PTRTOINT:
            if (src != EIR_T_PTR || !is_int_type(dst))
                return eir_fail(err, errlen, "EIR ptrtoint has invalid types");
            break;
        case EIR_OP_INTTOPTR:
            if (!is_int_type(src) || dst != EIR_T_PTR)
                return eir_fail(err, errlen, "EIR inttoptr has invalid types");
            break;
        case EIR_OP_BITCAST:
            if (sbits != dbits)
                return eir_fail(err, errlen, "EIR bitcast changes bit width");
            if ((src == EIR_T_PTR) != (dst == EIR_T_PTR))
                return eir_fail(err, errlen, "EIR bitcast cannot convert between pointer and non-pointer types");
            break;
        default:
            break;
    }
    return 0;
}

// Register files.
typedef struct {
    uint64_t i[EIR_REG_MAX];   // INT class: canonical zero-extended low-width bits
    uint64_t v[EIR_REG_MAX];   // VEC class low 64 bits: scalar f32(low32)/f64, lane 0
    uint64_t vhi[EIR_REG_MAX]; // VEC class high 64 bits: the upper lane(s)
} Regs;

// A 128-bit vector register value (low ++ high 64-bit halves), matching an SSE2 xmm.
// Scalar f32/f64 live in `lo` (lane 0); `hi` is the upper lane(s).
typedef struct {
    uint64_t lo, hi;
} V128;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 vec128_read(const Regs* R, unsigned r) {
    V128 v = { R->v[r], R->vhi[r] };
    return v;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vec128_write(Regs* R, unsigned r, V128 v) {
    R->v[r] = v.lo;
    R->vhi[r] = v.hi;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Raw bits of one lane of a 128-bit vector (element width 32 or 64), and the inverse.
// Lanes 0/1 occupy `lo`, lanes 2/3 (32-bit only) `hi`.

static uint64_t v128_lane(V128 v, unsigned elem_bits, unsigned lane) {
    if (elem_bits == 64)
        return lane ? v.hi : v.lo;
    uint64_t word = (lane < 2) ? v.lo : v.hi;
    return (word >> (32u * (lane & 1u))) & 0xffffffffu;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void v128_set_lane(V128* v, unsigned elem_bits, unsigned lane, uint64_t bits) {
    if (elem_bits == 64) {
        if (lane)
            v->hi = bits;
        else
            v->lo = bits;
        return;
    }
    uint64_t* word = (lane < 2) ? &v->lo : &v->hi;
    unsigned sh = 32u * (lane & 1u);
    *word = (*word & ~((uint64_t)0xffffffffu << sh)) | ((bits & 0xffffffffu) << sh);
}
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Lane bits <-> double, honoring the element width (f32 rounds through float).

static double v128_lane_f(V128 v, unsigned elem_bits, unsigned lane) {
    uint64_t b = v128_lane(v, elem_bits, lane);
    if (elem_bits == 32) {
        float f;
        uint32_t lo = (uint32_t)b;
        memcpy(&f, &lo, 4);
        return (double)f;
    }
    double d;
    memcpy(&d, &b, 8);
    return d;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void v128_set_lane_f(V128* v, unsigned elem_bits, unsigned lane, double d) {
    uint64_t b;
    if (elem_bits == 32) {
        float f = (float)d;
        uint32_t lo;
        memcpy(&lo, &f, 4);
        b = lo;
    } else {
        memcpy(&b, &d, 8);
    }
    v128_set_lane(v, elem_bits, lane, b);
}

// Per-function block-start table (stream offsets of each basic block), built once by the
// linear pre-scan and cached so a function called many times is not re-scanned per call.
typedef struct {
    uint32_t (*bstart)[3]; // nblk entries, or NULL until built (see `built`)
    uint32_t nblk;
    uint32_t nreload; // highest RELOADed slot + 1 (0 = the function never reloads)
    int built;
} FnBlocks;

// Recursive function runner, defined below eir_step which calls it for internal calls. R
// is pre-populated with the callee's parameters; fb caches block tables for the run.
static int eir_run_function(const EirModule* m, uint32_t fi, EirExecCtx* ctx, Regs* R, FnBlocks* fb, char* err,
                            size_t errlen);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double vec_f64(const Regs* R, unsigned r) {
    double d;
    memcpy(&d, &R->v[r], 8);
    return d;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static float vec_f32(const Regs* R, unsigned r) {
    float f;
    uint32_t lo = (uint32_t)R->v[r];
    memcpy(&f, &lo, 4);
    return f;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void set_vec_f64(Regs* R, unsigned r, double d) {
    memcpy(&R->v[r], &d, 8);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void set_vec_f32(Regs* R, unsigned r, float f) {
    uint32_t lo;
    memcpy(&lo, &f, 4);
    R->v[r] = lo;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double vec_read(const Regs* R, unsigned r, EirType t) {
    return t == EIR_T_F32 ? (double)vec_f32(R, r) : vec_f64(R, r);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void vec_write(Regs* R, unsigned r, EirType t, double d) {
    if (t == EIR_T_F32)
        set_vec_f32(R, r, (float)d);
    else
        set_vec_f64(R, r, d);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Constant-pool immediate decode under an auxiliary type. An int aux is a signed LEB;
// an f32/f64 aux is a pool index resolved to the stored bit pattern.

static double imm_vec(const EirModule* m, Cur* ci, EirType aux) {
    uint64_t idx = cur_uleb(ci);
    // An out-of-range pool index is a malformed module, not a value: raise the overrun
    // flag so the caller's check makes it a hard fault rather than substituting 0.0 and
    // rendering plausible-but-wrong audio.
    if (aux == EIR_T_F32) {
        if (idx >= m->f32_count) {
            ci->overrun = 1;
            return 0.0;
        }
        return (double)m->f32_pool[idx];
    }
    if (idx >= m->f64_count) {
        ci->overrun = 1;
        return 0.0;
    }
    return m->f64_pool[idx];
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Decode a 128-bit vector immediate: a uleb index into the v128 pool resolved to its raw
// 16 bytes. An out-of-range index raises the overrun flag, never a silent zero.

static V128 imm_v128(const EirModule* m, Cur* ci) {
    uint64_t idx = cur_uleb(ci);
    V128 r = { 0, 0 };
    if (idx >= m->v128_count) {
        ci->overrun = 1;
        return r;
    }
    memcpy(&r.lo, m->v128_pool + idx * 16, 8);
    memcpy(&r.hi, m->v128_pool + idx * 16 + 8, 8);
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Runtime math, the player-shipped implementations. floor/round/trunc/nearbyint/fabs/fmod
// are exactly rounded, so libm is bit-identical. sin/cos/exp2/log2 ship the same inline
// polynomials the lifter bakes in (x86_lift.cpp build_inline_*) so a module serialized
// without inline-math folding still renders faithfully; pow and the rest defer to libm.
// Cross-ISA bit-identity is not promised (ADR 0005 §7) — audio epsilons govern.
//
// round_llvm_x86 is llvm.round as LLVM lowers it on x86, there being no half-away
// instruction: trunc(x + copysign(0.5, x)). It disagrees with libm round() at the largest
// double below k+0.5, where x + 0.5 rounds UP and this form yields k+1 instead of k. The
// native reference executes the lowered form, so the interpreter must too — temp_teaser
// hits such a value in the inline-sin reduction and lands a Clinkster oscillator
// transition one sample off otherwise.

static double round_llvm_x86(double x) {
    return trunc(x + copysign(0.5, x));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// fptosi as x86 hardware executes it (cvttsd2si, also what x87 fist stores): an
// out-of-range or NaN input yields the "integer indefinite" 0x8000...0 rather than C's
// UB / low-bit wrap. LLVM lowers fptosi to cvttsd2si of the NEXT machine width up (i16/i8
// go through the 32-bit form and truncate), so saturation happens at 32 or 64 bits and
// the final width mask wraps that. temp_teaser runs a Clinkster phase accumulator past
// 2^31, where a plain wrap yields a different `& 0xffff` wave-table index than native.

static uint64_t fptosi_x86(double x, unsigned wbits) {
    if (wbits > 32) {
        if (!(x >= -9223372036854775808.0 && x < 9223372036854775808.0))
            return 0x8000000000000000ull; // NaN or out of i64 range
        return (uint64_t)(int64_t)x;
    }
    if (!(x >= -2147483648.0 && x < 2147483648.0))
        return 0x80000000u; // NaN or out of i32 range
    return (uint64_t)(int64_t)(int32_t)x;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double inline_sin(double x) {
    double inv_2pi = 1.0 / (2.0 * 3.14159265358979323846);
    // build_inline_sin emits Intrinsic::round here; match its x86 lowering.
    double n = round_llvm_x86(x * inv_2pi);
    double two_pi_hi = 6.283185307179586;
    double two_pi_lo = 2.4492935982947064e-16;
    double xr = (x - n * two_pi_hi) - n * two_pi_lo;
    double half_pi = 1.5707963267948966;
    double pi_val = 3.14159265358979323846;
    if (xr > half_pi)
        xr = pi_val - xr;
    else if (xr < -half_pi)
        xr = -pi_val - xr;
    double x2 = xr * xr;
    double r = -8.2206352466243297e-18;
    r = 2.8114572543455206e-15 + r * x2;
    r = -7.6471637318198165e-13 + r * x2;
    r = 1.6059043836821613e-10 + r * x2;
    r = -2.5052108385441718e-08 + r * x2;
    r = 2.7557319223985893e-06 + r * x2;
    r = -1.9841269841269841e-04 + r * x2;
    r = 8.3333333333333332e-03 + r * x2;
    r = -1.6666666666666666e-01 + r * x2;
    r = 1.0 + r * x2;
    return xr * r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double inline_exp2(double x) {
    double xi = floor(x);
    double xf = x - xi;
    double r = 1.3691488853904124e-12;
    r = 2.5678435993488196e-11 + r * xf;
    r = 4.4455382718708101e-10 + r * xf;
    r = 7.0549116208011209e-09 + r * xf;
    r = 1.0178086009239696e-07 + r * xf;
    r = 1.3215439195445939e-06 + r * xf;
    r = 1.5252733804059841e-05 + r * xf;
    r = 1.5403530393381606e-04 + r * xf;
    r = 1.3333558146428443e-03 + r * xf;
    r = 9.6181291076284769e-03 + r * xf;
    r = 5.5504108664821580e-02 + r * xf;
    r = 2.4022650695910069e-01 + r * xf;
    r = 6.9314718055994529e-01 + r * xf;
    r = 1.0 + r * xf;
    long long xi_i = (long long)xi;
    long long bits = (xi_i + 1023) << 52;
    double pow2i;
    memcpy(&pow2i, &bits, 8);
    return r * pow2i;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double inline_log2(double x) {
    uint64_t bits;
    memcpy(&bits, &x, 8);
    int64_t e_raw = (int64_t)((bits >> 52) & 0x7ff);
    double e_f64 = (double)(e_raw - 1023);
    uint64_t mant_bits = (bits & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull;
    double mm;
    memcpy(&mm, &mant_bits, 8);
    double y = (mm - 1.0) / (mm + 1.0);
    double w = y * y;
    double r = 1.0 / 15.0;
    r = 1.0 / 13.0 + r * w;
    r = 1.0 / 11.0 + r * w;
    r = 1.0 / 9.0 + r * w;
    r = 1.0 / 7.0 + r * w;
    r = 1.0 / 5.0 + r * w;
    r = 1.0 / 3.0 + r * w;
    r = 1.0 + r * w;
    double ln_m = 2.0 * (y * r);
    return e_f64 + ln_m * 1.4426950408889634;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double run_callee(uint8_t callee, double a, double b) {
    switch (callee) {
        case EIR_CALL_FLOOR:
            return floor(a);
        case EIR_CALL_CEIL:
            return ceil(a);
        case EIR_CALL_TRUNC:
            return trunc(a);
        case EIR_CALL_ROUND:
            // llvm.round: match the lowered form the native reference executes, not libm
            // round() (see round_llvm_x86).
            return round_llvm_x86(a);
        case EIR_CALL_NEARBYINT:
            return nearbyint(a);
        case EIR_CALL_RINT:
            return rint(a);
        case EIR_CALL_FABS:
            return fabs(a);
        case EIR_CALL_SQRT:
            return sqrt(a);
        case EIR_CALL_SIN:
            return inline_sin(a);
        case EIR_CALL_COS:
            return inline_sin(a + 1.5707963267948966); // cos(x) = sin(x + pi/2)
        case EIR_CALL_EXP2:
            return inline_exp2(a);
        case EIR_CALL_LOG2:
            return inline_log2(a);
        case EIR_CALL_POW:
            return pow(a, b);
        case EIR_CALL_FMOD:
            return fmod(a, b);
        case EIR_CALL_ATAN2:
            return atan2(a, b);
        default:
            return 0.0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Integer / float predicate evaluation.

static int eval_icmp(uint8_t pred, uint64_t a, uint64_t b, EirType oty) {
    unsigned bits = type_bits(oty);
    uint64_t ua = a & width_mask(bits), ub = b & width_mask(bits);
    int64_t sa = sext_of(a, bits), sb = sext_of(b, bits);
    switch (pred) {
        case EIR_ICMP_EQ:
            return ua == ub;
        case EIR_ICMP_NE:
            return ua != ub;
        case EIR_ICMP_UGT:
            return ua > ub;
        case EIR_ICMP_UGE:
            return ua >= ub;
        case EIR_ICMP_ULT:
            return ua < ub;
        case EIR_ICMP_ULE:
            return ua <= ub;
        case EIR_ICMP_SGT:
            return sa > sb;
        case EIR_ICMP_SGE:
            return sa >= sb;
        case EIR_ICMP_SLT:
            return sa < sb;
        case EIR_ICMP_SLE:
            return sa <= sb;
        default:
            return 0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int eval_fcmp(uint8_t pred, double a, double b) {
    int unord = isnan(a) || isnan(b);
    switch (pred) {
        case EIR_FCMP_FALSE:
            return 0;
        case EIR_FCMP_TRUE:
            return 1;
        case EIR_FCMP_OEQ:
            return a == b;
        case EIR_FCMP_OGT:
            return a > b;
        case EIR_FCMP_OGE:
            return a >= b;
        case EIR_FCMP_OLT:
            return a < b;
        case EIR_FCMP_OLE:
            return a <= b;
        case EIR_FCMP_ONE:
            return (a < b) || (a > b);
        case EIR_FCMP_ORD:
            return !unord;
        case EIR_FCMP_UNO:
            return unord;
        case EIR_FCMP_UEQ:
            return unord || a == b;
        case EIR_FCMP_UGT:
            return unord || a > b;
        case EIR_FCMP_UGE:
            return unord || a >= b;
        case EIR_FCMP_ULT:
            return unord || a < b;
        case EIR_FCMP_ULE:
            return unord || a <= b;
        case EIR_FCMP_UNE:
            return a != b;
        default:
            return 0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Bounded memory access.

static int mem_ok(const EirExecCtx* ctx, uint64_t addr, uint64_t n) {
    return addr + n <= ctx->mem_size && addr + n >= addr;
}

// Phi-move parallel copy. The serializer emits a block's phi-resolution moves as a
// sequential run of MOV/MOV_IMM before the terminator, but their semantics are a PARALLEL
// copy: every source must be read from the pre-copy state. `mov r2=r1; mov r1=r2` is a
// swap that sequential execution corrupts (both land on r1's old value). Buffering each
// move's already-read value and applying all writes at the end of the run is correct for
// any permutation or cycle.
typedef struct {
    int is_vec;  // destination is a VEC register (scalar f32/f64 or a vector)
    int is_v128; // destination is a 128-bit vector: also copy the high lane(s)
    unsigned dst;
    uint64_t bits; // low 64 bits (scalar value / vector lane 0..1)
    uint64_t hi;   // high 64 bits (vector lane 1/2..3), valid iff is_v128
} PhiCopy;

typedef struct {
    PhiCopy c[32];
    unsigned n;
} PhiBuf;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int phibuf_flush(PhiBuf* pb, Regs* R, char* err, size_t errlen) {
    for (unsigned i = 0; i < pb->n; i++) {
        if (pb->c[i].is_vec) {
            R->v[pb->c[i].dst] = pb->c[i].bits;
            if (pb->c[i].is_v128)
                R->vhi[pb->c[i].dst] = pb->c[i].hi;
        } else {
            R->i[pb->c[i].dst] = pb->c[i].bits;
        }
    }
    pb->n = 0;
    (void)err;
    (void)errlen;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Decode one instruction, advancing all three cursors; when exec != 0 also apply its
// effect to R and ctx->mem. On a terminator sets *out_next: >=0 next block, -1 ret,
// -2 unreachable, -3 trap. Returns 1 for a terminator, 0 otherwise, <0 on a fault. Phi
// moves append to `pb` (read-now, write-on-flush) instead of writing directly.

static int eir_step(const EirModule* m, Cur* co, Cur* cr, Cur* ci, int exec, EirExecCtx* ctx, Regs* R, int* out_next,
                    PhiBuf* pb, FnBlocks* fb, uint64_t* spill_lo, uint64_t* spill_hi, uint32_t* scan_nreload, char* err,
                    size_t errlen) {
    uint8_t opb = cur_u8(co);
    if (opb >= EIR_OP_COUNT)
        return eir_fail(err, errlen, "unknown EIR opcode");
    EirOp op = (EirOp)opb;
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

            // validate_cast models scalar cast constraints; vector casts are checked
            // structurally in the vector branch below.
            if (!eir_type_is_vec(rty) && !eir_type_is_vec(aux)) {
                if (validate_cast(op, rty, aux, err, errlen) < 0)
                    return -1;
            }

            // Packed vector value op. A vector result means every operand is VEC-class
            // 128-bit (register value or v128 pool immediate), including a select's lane
            // mask; the op applies lane by lane, bitwise ops on the raw 128 bits. Split
            // out here so the scalar gather below stays untouched.
            if (eir_type_is_vec(rty)) {
                unsigned lanes = eir_vec_lanes(rty);
                EirType elem = eir_vec_elem(rty);
                unsigned ebits = type_bits(elem);
                V128 vv[EIR_REG_MAX];
                unsigned reg_iv = 1;
                for (unsigned k = 0; k < nsrc; k++) {
                    if ((immmask >> k) & 1u)
                        vv[k] = imm_v128(m, ci);
                    else
                        vv[k] = vec128_read(R, rs[reg_iv++]);
                }
                if (co->overrun || cr->overrun || ci->overrun)
                    return eir_fail(err, errlen, "EIR vector value op ran past stream end");
                if (!exec) {
                    *out_next = -1;
                    return 0;
                }
                unsigned dst = rs[0];
                V128 res = { 0, 0 };
                switch (op) {
                    case EIR_OP_FADD:
                    case EIR_OP_FSUB:
                    case EIR_OP_FMUL:
                    case EIR_OP_FDIV:
                        for (unsigned l = 0; l < lanes; l++) {
                            double a = v128_lane_f(vv[0], ebits, l), b = v128_lane_f(vv[1], ebits, l), r = 0.0;
                            // f32 lanes must round in float to match LLVM's
                            // single-precision ops; f64 computes in double.
                            if (ebits == 32) {
                                float fa = (float)a, fb = (float)b, fr = 0.0f;
                                fr = (op == EIR_OP_FADD)   ? fa + fb
                                     : (op == EIR_OP_FSUB) ? fa - fb
                                     : (op == EIR_OP_FMUL) ? fa * fb
                                                           : fa / fb;
                                r = (double)fr;
                            } else {
                                r = (op == EIR_OP_FADD)   ? a + b
                                    : (op == EIR_OP_FSUB) ? a - b
                                    : (op == EIR_OP_FMUL) ? a * b
                                                          : a / b;
                            }
                            v128_set_lane_f(&res, ebits, l, r);
                        }
                        break;
                    case EIR_OP_FMIN:
                    case EIR_OP_FMAX:
                        // minpd/maxpd per lane: (a<b)/(a>b) ? a : b, so an unordered
                        // lane or a tie yields b. f32 compares in float for the same
                        // reason the arithmetic above does.
                        for (unsigned l = 0; l < lanes; l++) {
                            double a = v128_lane_f(vv[0], ebits, l), b = v128_lane_f(vv[1], ebits, l);
                            int take_a;
                            if (ebits == 32)
                                take_a = (op == EIR_OP_FMIN) ? ((float)a < (float)b) : ((float)a > (float)b);
                            else
                                take_a = (op == EIR_OP_FMIN) ? (a < b) : (a > b);
                            v128_set_lane_f(&res, ebits, l, take_a ? a : b);
                        }
                        break;
                    case EIR_OP_FNEG:
                        for (unsigned l = 0; l < lanes; l++)
                            v128_set_lane_f(&res, ebits, l, -v128_lane_f(vv[0], ebits, l));
                        break;
                    // Packed convert (CVTPD2PS / CVTPS2PD): read each lane at the source
                    // element width, write at the result width (v128_set_lane_f rounds to
                    // f32 when narrowing). Lane count is preserved.
                    case EIR_OP_FPTRUNC:
                    case EIR_OP_FPEXT: {
                        unsigned src_ebits = type_bits(eir_vec_elem(aux));
                        for (unsigned l = 0; l < lanes; l++)
                            v128_set_lane_f(&res, ebits, l, v128_lane_f(vv[0], src_ebits, l));
                        break;
                    }
                    // Bitwise ops are lane-agnostic — operate on the raw 128 bits.
                    case EIR_OP_AND:
                        res.lo = vv[0].lo & vv[1].lo;
                        res.hi = vv[0].hi & vv[1].hi;
                        break;
                    case EIR_OP_OR:
                        res.lo = vv[0].lo | vv[1].lo;
                        res.hi = vv[0].hi | vv[1].hi;
                        break;
                    case EIR_OP_XOR:
                        res.lo = vv[0].lo ^ vv[1].lo;
                        res.hi = vv[0].hi ^ vv[1].hi;
                        break;
                    // Per-lane blend from an all-ones/all-zero mask (vv[0]):
                    // (mask & a) | (~mask & b), the SSE2 andpd/andnpd/orpd form.
                    case EIR_OP_SELECT:
                        res.lo = (vv[0].lo & vv[1].lo) | (~vv[0].lo & vv[2].lo);
                        res.hi = (vv[0].hi & vv[1].hi) | (~vv[0].hi & vv[2].hi);
                        break;
                    // Vector<->vector bitcast is a raw 128-bit copy.
                    case EIR_OP_BITCAST:
                        res = vv[0];
                        break;
                    // Packed integer sign/zero-extend, lane by lane. In practice the only
                    // source is a `<N x i1>` compare mask that map_type already carries at
                    // the destination lane width, making this an identity broadening; the
                    // general form is implemented anyway.
                    case EIR_OP_SEXT:
                    case EIR_OP_ZEXT: {
                        unsigned src_ebits = type_bits(eir_vec_elem(aux));
                        for (unsigned l = 0; l < lanes; l++) {
                            uint64_t sv = v128_lane(vv[0], src_ebits, l);
                            if (op == EIR_OP_SEXT && src_ebits < 64 && (sv & (1ull << (src_ebits - 1))))
                                sv |= ~((src_ebits >= 64) ? 0ull : ((1ull << src_ebits) - 1));
                            v128_set_lane(&res, ebits, l, sv);
                        }
                        break;
                    }
                    default:
                        return eir_failf(err, errlen, "unhandled EIR vector value op '%s' (rty=%s)", eir_op_name(op),
                                         eir_type_name(rty));
                }
                vec128_write(R, dst, res);
                if (ctx->trace)
                    fprintf(ctx->trace, "  %s.%s r%u = [%016llx:%016llx]\n", eir_op_name(op), eir_type_name(rty), dst,
                            (unsigned long long)res.hi, (unsigned long long)res.lo);
                *out_next = -1;
                return 0;
            }

            // Gather each source operand (register value or decoded immediate), split by
            // class so we read the right file: the int channel carries INT-class operands
            // plus bitcast's raw source bits, the vec channel VEC-class values. Sized to
            // the full 4-bit EIR_VAL_NSRC range so a spec-legal wide op cannot overflow.
            uint64_t iv[EIR_REG_MAX];
            double dv[EIR_REG_MAX];
            unsigned reg_i = 1;
            for (unsigned k = 0; k < nsrc; k++) {
                int is_imm = (immmask >> k) & 1u;
                // Operand class: casts take the aux (source) class for their sole
                // operand, select's operand 0 is the i1 condition (INT), everything else
                // takes the result class.
                EirRegClass cls;
                if (op == EIR_OP_SELECT && k == 0)
                    cls = EIR_RC_INT;
                else if (op == EIR_OP_SEXT || op == EIR_OP_ZEXT || op == EIR_OP_TRUNC || op == EIR_OP_FPEXT
                         || op == EIR_OP_FPTRUNC || op == EIR_OP_SITOFP || op == EIR_OP_UITOFP || op == EIR_OP_FPTOSI
                         || op == EIR_OP_FPTOUI || op == EIR_OP_BITCAST || op == EIR_OP_PTRTOINT
                         || op == EIR_OP_INTTOPTR)
                    cls = eir_type_class(aux);
                else if (op == EIR_OP_GEP)
                    cls = EIR_RC_INT;
                else
                    cls = eir_type_class(rty);

                if (is_imm) {
                    if (aux == EIR_T_F32 || aux == EIR_T_F64) {
                        dv[k] = imm_vec(m, ci, aux);
                        if (op == EIR_OP_BITCAST) {
                            if (aux == EIR_T_F32) {
                                float f = (float)dv[k];
                                uint32_t lo;
                                memcpy(&lo, &f, 4);
                                iv[k] = lo;
                            } else {
                                memcpy(&iv[k], &dv[k], 8);
                            }
                        } else {
                            iv[k] = 0;
                        }
                    } else {
                        int64_t s = cur_sleb(ci);
                        iv[k] = (uint64_t)s;
                        dv[k] = 0;
                    }
                } else {
                    unsigned r = rs[reg_i++];
                    if (cls == EIR_RC_VEC) {
                        // Narrowing/widening casts read their operand at the source (aux)
                        // type; arithmetic and select at the result type.
                        int cast_from_vec = (op == EIR_OP_FPEXT || op == EIR_OP_FPTRUNC || op == EIR_OP_FPTOSI
                                             || op == EIR_OP_FPTOUI || op == EIR_OP_BITCAST);
                        dv[k] = vec_read(R, r, cast_from_vec ? aux : rty);
                        iv[k] = op == EIR_OP_BITCAST ? R->v[r] : 0;
                    } else {
                        iv[k] = R->i[r];
                        dv[k] = 0;
                    }
                }
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR value op ran past stream end");

            if (!exec) {
                *out_next = -1;
                return 0;
            }
            unsigned dst = rs[0];
            unsigned wbits = type_bits(rty);
            switch (op) {
                case EIR_OP_ADD:
                    R->i[dst] = (iv[0] + iv[1]) & width_mask(wbits);
                    break;
                case EIR_OP_SUB:
                    R->i[dst] = (iv[0] - iv[1]) & width_mask(wbits);
                    break;
                case EIR_OP_MUL:
                    R->i[dst] = (iv[0] * iv[1]) & width_mask(wbits);
                    break;
                // A zero divisor is UB in LLVM and never occurs in a valid render; guard
                // it to 0 so a malformed module cannot fault the host.
                case EIR_OP_UDIV: {
                    uint64_t a = zext_to(iv[0], rty), b = zext_to(iv[1], rty);
                    R->i[dst] = b ? (a / b) & width_mask(wbits) : 0;
                    break;
                }
                case EIR_OP_SDIV: {
                    int64_t a = sext_of(iv[0], wbits), b = sext_of(iv[1], wbits);
                    R->i[dst] = b ? ((uint64_t)(a / b)) & width_mask(wbits) : 0;
                    break;
                }
                case EIR_OP_UREM: {
                    uint64_t a = zext_to(iv[0], rty), b = zext_to(iv[1], rty);
                    R->i[dst] = b ? (a % b) & width_mask(wbits) : 0;
                    break;
                }
                case EIR_OP_SREM: {
                    int64_t a = sext_of(iv[0], wbits), b = sext_of(iv[1], wbits);
                    R->i[dst] = b ? ((uint64_t)(a % b)) & width_mask(wbits) : 0;
                    break;
                }
                // Funnel shifts (llvm.fshl/fshr; x86 rol/ror). Shift amount is modulo the
                // type width, per the LLVM intrinsics. The zero-shift boundary differs by
                // direction — fshl(a,b,0)=a, fshr(a,b,0)=b — so the two must NOT share a
                // branch; they coincide only for the rotate form a==b that x86 emits.
                case EIR_OP_FSHL:
                case EIR_OP_FSHR: {
                    unsigned w = wbits ? wbits : 1;
                    uint64_t a = zext_to(iv[0], rty), b = zext_to(iv[1], rty);
                    unsigned s = (unsigned)(iv[2] % w);
                    uint64_t r;
                    if (op == EIR_OP_FSHL)
                        r = (s == 0) ? a : ((a << s) | (b >> (w - s)));
                    else
                        r = (s == 0) ? b : ((a << (w - s)) | (b >> s));
                    R->i[dst] = r & width_mask(wbits);
                    break;
                }
                case EIR_OP_FREEZE:
                    // Poison-resolving pass-through copy; operands are never poison in a
                    // real render.
                    if (eir_type_class(rty) == EIR_RC_VEC)
                        vec_write(R, dst, rty, dv[0]);
                    else
                        R->i[dst] = iv[0] & width_mask(wbits);
                    break;
                case EIR_OP_AND:
                    R->i[dst] = (iv[0] & iv[1]) & width_mask(wbits);
                    break;
                case EIR_OP_OR:
                    R->i[dst] = (iv[0] | iv[1]) & width_mask(wbits);
                    break;
                case EIR_OP_XOR:
                    R->i[dst] = (iv[0] ^ iv[1]) & width_mask(wbits);
                    break;
                case EIR_OP_SHL:
                    R->i[dst] = (iv[0] << (iv[1] & 63)) & width_mask(wbits);
                    break;
                case EIR_OP_LSHR:
                    R->i[dst] = (zext_to(iv[0], rty) >> (iv[1] & 63)) & width_mask(wbits);
                    break;
                case EIR_OP_ASHR:
                    R->i[dst] = ((uint64_t)(sext_of(iv[0], wbits) >> (iv[1] & 63))) & width_mask(wbits);
                    break;
                // f32 arithmetic must round in float, not double, to stay bit-identical
                // to the LLVM single-precision ops.
                case EIR_OP_FADD:
                    if (rty == EIR_T_F32)
                        set_vec_f32(R, dst, (float)dv[0] + (float)dv[1]);
                    else
                        set_vec_f64(R, dst, dv[0] + dv[1]);
                    break;
                case EIR_OP_FSUB:
                    if (rty == EIR_T_F32)
                        set_vec_f32(R, dst, (float)dv[0] - (float)dv[1]);
                    else
                        set_vec_f64(R, dst, dv[0] - dv[1]);
                    break;
                case EIR_OP_FMUL:
                    if (rty == EIR_T_F32)
                        set_vec_f32(R, dst, (float)dv[0] * (float)dv[1]);
                    else
                        set_vec_f64(R, dst, dv[0] * dv[1]);
                    break;
                case EIR_OP_FDIV:
                    if (rty == EIR_T_F32)
                        set_vec_f32(R, dst, (float)dv[0] / (float)dv[1]);
                    else
                        set_vec_f64(R, dst, dv[0] / dv[1]);
                    break;
                case EIR_OP_FMIN:
                case EIR_OP_FMAX:
                    // minsd/maxsd: (a<b)/(a>b) ? a : b, so unordered or equal yields b.
                    // f32 compares in float, as the arithmetic does.
                    if (rty == EIR_T_F32) {
                        float fa = (float)dv[0], fb = (float)dv[1];
                        int take_a = (op == EIR_OP_FMIN) ? (fa < fb) : (fa > fb);
                        set_vec_f32(R, dst, take_a ? fa : fb);
                    } else {
                        int take_a = (op == EIR_OP_FMIN) ? (dv[0] < dv[1]) : (dv[0] > dv[1]);
                        set_vec_f64(R, dst, take_a ? dv[0] : dv[1]);
                    }
                    break;
                case EIR_OP_FNEG:
                    if (rty == EIR_T_F32)
                        set_vec_f32(R, dst, -(float)dv[0]);
                    else
                        set_vec_f64(R, dst, -dv[0]);
                    break;
                case EIR_OP_SELECT:
                    if (eir_type_class(rty) == EIR_RC_VEC)
                        vec_write(R, dst, rty, (iv[0] & 1) ? dv[1] : dv[2]);
                    else
                        R->i[dst] = (iv[0] & 1) ? (iv[1] & width_mask(wbits)) : (iv[2] & width_mask(wbits));
                    break;
                case EIR_OP_SEXT:
                    R->i[dst] = (uint64_t)sext_of(iv[0], type_bits(aux)) & width_mask(wbits);
                    break;
                case EIR_OP_ZEXT:
                    R->i[dst] = zext_to(iv[0], aux) & width_mask(wbits);
                    break;
                case EIR_OP_TRUNC:
                    R->i[dst] = iv[0] & width_mask(wbits);
                    break;
                case EIR_OP_PTRTOINT:
                case EIR_OP_INTTOPTR:
                    R->i[dst] = iv[0] & width_mask(wbits);
                    break;
                case EIR_OP_FPEXT:
                case EIR_OP_FPTRUNC:
                    vec_write(R, dst, rty, dv[0]);
                    break;
                case EIR_OP_SITOFP:
                    vec_write(R, dst, rty, (double)sext_of(iv[0], type_bits(aux)));
                    break;
                case EIR_OP_UITOFP:
                    vec_write(R, dst, rty, (double)zext_to(iv[0], aux));
                    break;
                case EIR_OP_FPTOSI:
                    R->i[dst] = fptosi_x86(dv[0], wbits) & width_mask(wbits);
                    break;
                case EIR_OP_FPTOUI:
                    R->i[dst] = (uint64_t)dv[0] & width_mask(wbits);
                    break;
                case EIR_OP_BITCAST:
                    if (eir_type_class(rty) == EIR_RC_VEC)
                        R->v[dst] = iv[0] & width_mask(wbits);
                    else
                        R->i[dst] = iv[0] & width_mask(wbits);
                    break;
                case EIR_OP_GEP: {
                    uint64_t a = iv[0];
                    for (unsigned k = 1; k < nsrc; k++)
                        a += iv[k]; // i8-scaled offsets, folded by LLVM
                    R->i[dst] = a & width_mask(wbits);
                    break;
                }
                default:
                    return eir_fail(err, errlen, "unhandled EIR value op");
            }
            if (ctx->trace) {
                if (eir_type_class(rty) == EIR_RC_VEC)
                    fprintf(ctx->trace, "  %s.%s r%u = %.9g\n", eir_op_name(op), eir_type_name(rty), dst,
                            vec_read(R, dst, rty));
                else
                    fprintf(ctx->trace, "  %s.%s r%u = 0x%llx\n", eir_op_name(op), eir_type_name(rty), dst,
                            (unsigned long long)R->i[dst]);
            }
            *out_next = -1;
            return 0;
        }

        case EIR_FMT_LOAD: {
            EirType rty = (EirType)(cur_u8(co) & 0xf);
            uint8_t flags = cur_u8(co);
            int has_base = flags & EIR_STORE_HAS_BASE;
            unsigned rs[2];
            read_regs(cr, 1 + (has_base ? 1 : 0), rs);
            int64_t disp = cur_sleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR load ran past stream end");
            if (!exec) {
                *out_next = -1;
                return 0;
            }
            uint64_t base = has_base ? R->i[rs[1]] : 0;
            uint64_t addr = (uint32_t)(base + (uint64_t)disp);
            unsigned nb = type_bits(rty) / 8;
            if (nb == 0)
                nb = 1; // i1 loads a byte
            if (!mem_ok(ctx, addr, nb))
                return eir_failf(err, errlen, "EIR load out of bounds (addr=0x%llx nb=%u mem_size=0x%llx)",
                                 (unsigned long long)addr, nb, (unsigned long long)ctx->mem_size);
            unsigned dst = rs[0];
            if (eir_type_class(rty) == EIR_RC_VEC) {
                if (eir_type_is_vec(rty)) {
                    // 128-bit vector loads 16 bytes; v2f32 is a 64-bit half-register.
                    memcpy(&R->v[dst], ctx->mem + addr, 8);
                    if (eir_vec_bits(rty) == 128)
                        memcpy(&R->vhi[dst], ctx->mem + addr + 8, 8);
                    else
                        R->vhi[dst] = 0;
                } else if (rty == EIR_T_F32) {
                    uint32_t b;
                    memcpy(&b, ctx->mem + addr, 4);
                    R->v[dst] = b;
                } else {
                    uint64_t b;
                    memcpy(&b, ctx->mem + addr, 8);
                    R->v[dst] = b;
                }
            } else {
                uint64_t v = 0;
                memcpy(&v, ctx->mem + addr, nb);
                R->i[dst] = zext_to(v, rty);
            }
            if (ctx->trace) {
                if (eir_type_class(rty) == EIR_RC_VEC)
                    fprintf(ctx->trace, "  load.%s r%u = [0x%llx] %.9g\n", eir_type_name(rty), dst,
                            (unsigned long long)addr, vec_read(R, dst, rty));
                else
                    fprintf(ctx->trace, "  load.%s r%u = [0x%llx] 0x%llx\n", eir_type_name(rty), dst,
                            (unsigned long long)addr, (unsigned long long)R->i[dst]);
            }
            *out_next = -1;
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
            uint64_t iimm = 0;
            double dimm = 0;
            V128 vimm = { 0, 0 };
            int is_vec = eir_type_is_vec(vty);
            if (val_imm) {
                if (is_vec)
                    vimm = imm_v128(m, ci);
                else if (vty == EIR_T_F32 || vty == EIR_T_F64)
                    dimm = imm_vec(m, ci, vty);
                else
                    iimm = (uint64_t)cur_sleb(ci);
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR store ran past stream end");
            if (!exec) {
                *out_next = -1;
                return 0;
            }
            unsigned baseidx = val_imm ? 0 : 1;
            uint64_t base = has_base ? R->i[rs[baseidx]] : 0;
            uint64_t addr = (uint32_t)(base + (uint64_t)disp);
            unsigned nb = type_bits(vty) / 8;
            if (nb == 0)
                nb = 1;
            if (!mem_ok(ctx, addr, nb))
                return eir_failf(err, errlen, "EIR store out of bounds (addr=0x%llx nb=%u mem_size=0x%llx)",
                                 (unsigned long long)addr, nb, (unsigned long long)ctx->mem_size);
            if (eir_type_class(vty) == EIR_RC_VEC) {
                if (is_vec) {
                    V128 sv = val_imm ? vimm : vec128_read(R, rs[0]);
                    memcpy(ctx->mem + addr, &sv.lo, 8);
                    if (eir_vec_bits(vty) == 128) // v2f32 stores only its low 8 bytes
                        memcpy(ctx->mem + addr + 8, &sv.hi, 8);
                } else if (vty == EIR_T_F32) {
                    float f = val_imm ? (float)dimm : vec_f32(R, rs[0]);
                    memcpy(ctx->mem + addr, &f, 4);
                } else {
                    double d = val_imm ? dimm : vec_f64(R, rs[0]);
                    memcpy(ctx->mem + addr, &d, 8);
                }
            } else {
                uint64_t v = val_imm ? iimm : R->i[rs[0]];
                memcpy(ctx->mem + addr, &v, nb);
            }
            if (ctx->trace) {
                if (eir_type_class(vty) == EIR_RC_VEC)
                    fprintf(ctx->trace, "  store.%s [0x%llx] = %.9g\n", eir_type_name(vty), (unsigned long long)addr,
                            val_imm ? dimm : vec_read(R, rs[0], vty));
                else
                    fprintf(ctx->trace, "  store.%s [0x%llx] = 0x%llx\n", eir_type_name(vty), (unsigned long long)addr,
                            (unsigned long long)(val_imm ? iimm : R->i[rs[0]]));
            }
            if (ctx->watch && ctx->watch_addr && (uint32_t)addr >= ctx->watch_addr
                && (uint32_t)addr <= (ctx->watch_addr_end ? ctx->watch_addr_end : ctx->watch_addr)) {
                if (eir_type_class(vty) == EIR_RC_VEC)
                    fprintf(ctx->watch, "@%llu store.%s [0x%llx] = %.9g\n", (unsigned long long)ctx->instr_count,
                            eir_type_name(vty), (unsigned long long)addr, val_imm ? dimm : vec_read(R, rs[0], vty));
                else
                    fprintf(ctx->watch, "@%llu store.%s [0x%llx] = 0x%llx\n", (unsigned long long)ctx->instr_count,
                            eir_type_name(vty), (unsigned long long)addr,
                            (unsigned long long)(val_imm ? iimm : R->i[rs[0]]));
            }
            *out_next = -1;
            return 0;
        }

        case EIR_FMT_CMP: {
            uint8_t types = cur_u8(co);
            EirType rty = (EirType)(types & 0xf); // i1, or a vector lane mask
            EirType oty = (EirType)(types >> 4);
            uint8_t pred = cur_u8(co);
            uint8_t flags = cur_u8(co);
            int b_imm = flags & EIR_CMP_B_IMM;
            int vec_cmp = eir_type_is_vec(oty);
            unsigned rs[3];
            read_regs(cr, 2 + (b_imm ? 0 : 1), rs);
            uint64_t iimm = 0;
            double dimm = 0;
            V128 vimm = { 0, 0 };
            if (b_imm) {
                if (vec_cmp)
                    vimm = imm_v128(m, ci);
                else if (oty == EIR_T_F32 || oty == EIR_T_F64)
                    dimm = imm_vec(m, ci, oty);
                else
                    iimm = (uint64_t)cur_sleb(ci);
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR cmp ran past stream end");
            if (!exec) {
                *out_next = -1;
                return 0;
            }
            if (vec_cmp) {
                // Packed compare -> a per-lane all-ones/all-zero mask in a VEC register
                // (SSE2 cmppd/cmpps), consumed by a following select.
                unsigned lanes = eir_vec_lanes(oty);
                unsigned ebits = type_bits(eir_vec_elem(oty));
                V128 a = vec128_read(R, rs[1]);
                V128 b = b_imm ? vimm : vec128_read(R, rs[2]);
                V128 res = { 0, 0 };
                uint64_t all = (ebits >= 64) ? ~(uint64_t)0 : 0xffffffffu;
                for (unsigned l = 0; l < lanes; l++) {
                    int t = (op == EIR_OP_FCMP)
                                ? eval_fcmp(pred, v128_lane_f(a, ebits, l), v128_lane_f(b, ebits, l))
                                : eval_icmp(pred, v128_lane(a, ebits, l), v128_lane(b, ebits, l), eir_vec_elem(oty));
                    v128_set_lane(&res, ebits, l, t ? all : 0);
                }
                vec128_write(R, rs[0], res);
                if (ctx->trace)
                    fprintf(ctx->trace, "  %s.%s r%u = [%016llx:%016llx]\n", eir_op_name(op), eir_type_name(oty), rs[0],
                            (unsigned long long)res.hi, (unsigned long long)res.lo);
                *out_next = -1;
                return 0;
            }
            (void)rty;
            int res;
            if (op == EIR_OP_FCMP) {
                double a = vec_read(R, rs[1], oty);
                double b = b_imm ? dimm : vec_read(R, rs[2], oty);
                res = eval_fcmp(pred, a, b);
            } else {
                uint64_t a = R->i[rs[1]];
                uint64_t b = b_imm ? iimm : R->i[rs[2]];
                res = eval_icmp(pred, a, b, oty);
            }
            R->i[rs[0]] = (uint64_t)(res & 1);
            if (ctx->trace)
                fprintf(ctx->trace, "  %s r%u=%d\n", eir_op_name(op), rs[0], res & 1);
            *out_next = -1;
            return 0;
        }

        case EIR_FMT_BR: {
            uint64_t t = cur_uleb(ci);
            if (co->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR br ran past stream end");
            if (exec)
                *out_next = (int)t;
            return 1;
        }

        case EIR_FMT_BR_COND: {
            unsigned rs[1];
            read_regs(cr, 1, rs);
            uint64_t t = cur_uleb(ci), fl = cur_uleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR br_cond ran past stream end");
            if (exec) {
                *out_next = (R->i[rs[0]] & 1) ? (int)t : (int)fl;
                if (ctx->trace)
                    fprintf(ctx->trace, "  br_cond r%u=0x%llx -> b%d\n", rs[0], (unsigned long long)R->i[rs[0]],
                            *out_next);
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
            uint64_t iimm = 0;
            double dimm = 0;
            if (b_imm) {
                if (oty == EIR_T_F32 || oty == EIR_T_F64)
                    dimm = imm_vec(m, ci, oty);
                else
                    iimm = (uint64_t)cur_sleb(ci);
            }
            uint64_t t = cur_uleb(ci), fl = cur_uleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR br_cmp ran past stream end");
            if (exec) {
                int res;
                if (is_fcmp) {
                    double a = vec_read(R, rs[0], oty);
                    double b = b_imm ? dimm : vec_read(R, rs[1], oty);
                    res = eval_fcmp(pred, a, b);
                } else {
                    uint64_t a = R->i[rs[0]];
                    uint64_t b = b_imm ? iimm : R->i[rs[1]];
                    res = eval_icmp(pred, a, b, oty);
                }
                *out_next = res ? (int)t : (int)fl;
                if (ctx->trace) {
                    if (is_fcmp)
                        fprintf(ctx->trace, "  br_fcmp.%s pred=%u a=%.9g -> b%d\n", eir_type_name(oty), pred,
                                vec_read(R, rs[0], oty), *out_next);
                    else
                        fprintf(ctx->trace, "  br_icmp.%s pred=%u a=0x%llx b=0x%llx -> b%d\n", eir_type_name(oty), pred,
                                (unsigned long long)R->i[rs[0]], (unsigned long long)(b_imm ? iimm : R->i[rs[1]]),
                                *out_next);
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
            int chosen = -1;
            uint64_t cond = exec ? R->i[rs[0]] : 0;
            uint64_t cond_masked = cond & width_mask(type_bits(oty));
            for (uint64_t k = 0; k < ncases; k++) {
                // ncases comes straight off the wire; stop as soon as the imm cursor
                // overruns so a bogus huge count cannot spin. Reported as a fault below.
                if (ci->overrun)
                    break;
                int64_t val = cur_sleb(ci);
                uint64_t tgt = cur_uleb(ci);
                if (exec && chosen < 0 && ((uint64_t)val & width_mask(type_bits(oty))) == cond_masked)
                    chosen = (int)tgt;
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR switch ran past stream end");
            if (exec)
                *out_next = chosen >= 0 ? chosen : (int)def;
            return 1;
        }

        case EIR_FMT_NULLARY: {
            if (exec)
                *out_next = (op == EIR_OP_RET) ? -1 : (op == EIR_OP_TRAP) ? -3 : -2;
            return 1;
        }

        case EIR_FMT_MOV: {
            EirType ty = (EirType)(cur_u8(co) & 0xf);
            unsigned rs[2];
            read_regs(cr, 2, rs);
            if (co->overrun || cr->overrun)
                return eir_fail(err, errlen, "EIR mov ran past stream end");
            if (exec) {
                int is_vec = eir_type_class(ty) == EIR_RC_VEC;
                int is_v128 = eir_type_is_vec(ty);
                uint64_t bits = is_vec ? R->v[rs[1]] : R->i[rs[1]];
                uint64_t hi = is_v128 ? R->vhi[rs[1]] : 0;
                if (ctx->trace)
                    fprintf(ctx->trace, "  mov.%s r%u = r%u (0x%llx)\n", eir_type_name(ty), rs[0], rs[1],
                            (unsigned long long)bits);
                if (pb) {
                    if (pb->n >= 32)
                        return eir_fail(err, errlen, "phi-move run exceeds parallel-copy buffer");
                    pb->c[pb->n].is_vec = is_vec;
                    pb->c[pb->n].is_v128 = is_v128;
                    pb->c[pb->n].dst = rs[0];
                    pb->c[pb->n].bits = bits;
                    pb->c[pb->n].hi = hi;
                    pb->n++;
                } else if (is_vec) {
                    R->v[rs[0]] = bits;
                    if (is_v128)
                        R->vhi[rs[0]] = hi;
                } else {
                    R->i[rs[0]] = bits;
                }
            }
            *out_next = -1;
            return 0;
        }

        case EIR_FMT_MOV_IMM: {
            uint8_t types = cur_u8(co);
            EirType ty = (EirType)(types & 0xf);
            EirType aux = (EirType)(types >> 4);
            unsigned rs[1];
            read_regs(cr, 1, rs);
            uint64_t iimm = 0;
            double dimm = 0;
            V128 vimm = { 0, 0 };
            int aux_v128 = eir_type_is_vec(aux);
            if (aux_v128)
                vimm = imm_v128(m, ci);
            else if (aux == EIR_T_F32 || aux == EIR_T_F64)
                dimm = imm_vec(m, ci, aux);
            else
                iimm = (uint64_t)cur_sleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR mov_imm ran past stream end");
            if (exec) {
                int is_vec = eir_type_class(ty) == EIR_RC_VEC;
                int is_v128 = eir_type_is_vec(ty);
                uint64_t bits, hi = 0;
                if (is_v128) {
                    bits = vimm.lo;
                    hi = vimm.hi;
                } else if (is_vec) {
                    if (ty == EIR_T_F32) {
                        float f = (float)dimm;
                        uint32_t lo;
                        memcpy(&lo, &f, 4);
                        bits = lo;
                    } else {
                        memcpy(&bits, &dimm, 8);
                    }
                } else {
                    bits = iimm & width_mask(type_bits(ty));
                }
                if (pb) {
                    if (pb->n >= 32)
                        return eir_fail(err, errlen, "phi-move run exceeds parallel-copy buffer");
                    pb->c[pb->n].is_vec = is_vec;
                    pb->c[pb->n].is_v128 = is_v128;
                    pb->c[pb->n].dst = rs[0];
                    pb->c[pb->n].bits = bits;
                    pb->c[pb->n].hi = hi;
                    pb->n++;
                } else if (is_vec) {
                    R->v[rs[0]] = bits;
                    if (is_v128)
                        R->vhi[rs[0]] = hi;
                } else {
                    R->i[rs[0]] = bits;
                }
            }
            *out_next = -1;
            return 0;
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
            // A packed math callee (llvm.sqrt.v2f64, …) takes vector operands and applies
            // the scalar runtime lane by lane; a scalar callee reads a plain double per arg.
            double args[EIR_REG_MAX]; // scalar-call args
            V128 vargs[EIR_REG_MAX];  // vector-call args
            unsigned reg_i = has_result ? 1 : 0;
            for (unsigned k = 0; k < nsrc; k++) {
                if (vec_call) {
                    if ((immmask >> k) & 1u)
                        vargs[k] = imm_v128(m, ci);
                    else
                        vargs[k] = vec128_read(R, rs[reg_i++]);
                } else if ((immmask >> k) & 1u) {
                    args[k] = imm_vec(m, ci, rty);
                } else {
                    args[k] = vec_read(R, rs[reg_i++], rty);
                }
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR call ran past stream end");
            if (callee >= EIR_CALL_COUNT)
                return eir_fail(err, errlen, "EIR call to unknown runtime callee");
            if (exec) {
                if (vec_call) {
                    unsigned lanes = eir_vec_lanes(rty);
                    unsigned ebits = type_bits(eir_vec_elem(rty));
                    V128 res = { 0, 0 };
                    for (unsigned l = 0; l < lanes; l++) {
                        double a = nsrc > 0 ? v128_lane_f(vargs[0], ebits, l) : 0.0;
                        double b = nsrc > 1 ? v128_lane_f(vargs[1], ebits, l) : 0.0;
                        v128_set_lane_f(&res, ebits, l, run_callee(callee, a, b));
                    }
                    if (has_result)
                        vec128_write(R, rs[0], res);
                } else {
                    double res = run_callee(callee, nsrc > 0 ? args[0] : 0.0, nsrc > 1 ? args[1] : 0.0);
                    if (has_result)
                        vec_write(R, rs[0], rty, res);
                }
                if (ctx->trace)
                    fprintf(ctx->trace, "  call %s.%s\n", eir_callee_name(callee), eir_type_name(rty));
            }
            *out_next = -1;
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
                return eir_fail(err, errlen, "EIR memset ran past stream end");
            if (exec) {
                uint64_t base = has_base ? R->i[rs[0]] : 0;
                uint64_t addr = (uint32_t)(base + (uint64_t)disp);
                if (!mem_ok(ctx, addr, len))
                    return eir_fail(err, errlen, "EIR memset out of bounds");
                memset(ctx->mem + addr, (int)(val & 0xff), (size_t)len);
            }
            *out_next = -1;
            return 0;
        }

        case EIR_FMT_ALLOCA: {
            unsigned rs[1];
            read_regs(cr, 1, rs);
            uint64_t size = cur_uleb(ci);
            uint64_t align = cur_uleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR alloca ran past stream end");
            if (exec) {
                if (align == 0)
                    align = 1;
                // Grow the alloca stack down and align the base; both edges are checked so
                // a slot can never escape the arena.
                uint64_t sp = ctx->alloca_sp;
                if (sp < size || sp - size < ctx->alloca_limit)
                    return eir_fail(err, errlen, "EIR alloca arena exhausted");
                sp = (sp - size) & ~(align - 1);
                if (sp < ctx->alloca_limit)
                    return eir_fail(err, errlen, "EIR alloca arena exhausted");
                ctx->alloca_sp = (uint32_t)sp;
                R->i[rs[0]] = sp;
                if (ctx->trace)
                    fprintf(ctx->trace, "  alloca r%u = 0x%llx (%llu bytes)\n", rs[0], (unsigned long long)sp,
                            (unsigned long long)size);
            }
            *out_next = -1;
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
            // Decode each argument in order: an immediate is an integer sleb, a register
            // arg records the caller-register index (class resolved from the callee's
            // parameter descriptor below).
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
                return eir_fail(err, errlen, "EIR internal call ran past stream end");
            if (has_result)
                return eir_fail(err, errlen, "EIR non-void internal call is not supported");
            if (!exec) {
                *out_next = -1;
                return 0;
            }
            if (fidx >= m->func_count)
                return eir_fail(err, errlen, "EIR internal call target out of range");
            EirFuncEntry fe;
            memcpy(&fe, m->ftab + (size_t)fidx * sizeof(fe), sizeof(fe));
            if (nsrc != fe.param_count)
                return eir_fail(err, errlen, "EIR internal call argument count != callee parameter count");
            if ((size_t)fe.params_off + fe.param_count > m->params_size)
                return eir_fail(err, errlen, "EIR callee params out of bounds");
            // Marshal arguments positionally into the callee's parameter registers, in a
            // fresh register file with the pinned base re-seeded to 0.
            Regs Rc;
            memset(&Rc, 0, sizeof(Rc));
            Rc.i[EIR_INT_BUDGET] = 0;
            for (unsigned k = 0; k < nsrc; k++) {
                uint8_t pbyte = m->params[fe.params_off + k];
                unsigned preg = (unsigned)(pbyte >> 4);
                EirType ptype = (EirType)(pbyte & 0xf);
                if (preg >= EIR_REG_MAX)
                    return eir_fail(err, errlen, "EIR callee parameter register out of range");
                if (eir_type_class(ptype) == EIR_RC_VEC) {
                    if (arg_is_imm[k])
                        return eir_fail(err, errlen, "EIR immediate argument to a vector parameter");
                    Rc.v[preg] = R->v[arg_reg[k]];
                    Rc.vhi[preg] = R->vhi[arg_reg[k]]; // full 128-bit vector param
                } else {
                    Rc.i[preg] = arg_is_imm[k] ? (arg_imm[k] & width_mask(type_bits(ptype))) : R->i[arg_reg[k]];
                }
            }
            if (ctx->trace)
                fprintf(ctx->trace, "  call_internal #%llu\n", (unsigned long long)fidx);
            if (eir_run_function(m, (uint32_t)fidx, ctx, &Rc, fb, err, errlen) != 0)
                return -1;
            *out_next = -1;
            return 0;
        }

        case EIR_FMT_SHUFFLE: {
            // shufflevector: per result lane select a lane from src0 ++ src1 (indices
            // 0..2N-1) or leave it undef. The source may have more lanes than the result
            // (a narrowing shuffle), so its lane count comes from the types byte's high
            // nibble, not the result type.
            uint8_t stypes = cur_u8(co);
            EirType rty = (EirType)(stypes & 0xf);
            EirType sty = (EirType)(stypes >> 4);
            uint8_t flags = cur_u8(co);
            int has_src1 = flags & EIR_SHUF_HAS_SRC1;
            unsigned rs[3];
            read_regs(cr, 2 + (has_src1 ? 1 : 0), rs);
            uint64_t nlanes = cur_uleb(ci);
            unsigned ebits = type_bits(eir_vec_elem(rty)); // shuffle preserves element type
            unsigned src_lanes = eir_vec_lanes(sty);
            V128 res = { 0, 0 };
            V128 s0 = { 0, 0 }, s1 = { 0, 0 };
            if (exec) {
                s0 = vec128_read(R, rs[1]);
                if (has_src1)
                    s1 = vec128_read(R, rs[2]);
            }
            for (uint64_t l = 0; l < nlanes; l++) {
                uint64_t sel = cur_uleb(ci);
                if (ci->overrun)
                    break;
                if (!exec || sel == EIR_SHUF_UNDEF)
                    continue;
                // Index into the concatenation src0 ++ src1.
                V128 src = (sel < src_lanes) ? s0 : s1;
                unsigned slane = (unsigned)(sel < src_lanes ? sel : sel - src_lanes);
                v128_set_lane(&res, ebits, (unsigned)l, v128_lane(src, ebits, slane));
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR shuffle ran past stream end");
            if (exec) {
                vec128_write(R, rs[0], res);
                if (ctx->trace)
                    fprintf(ctx->trace, "  shuffle.%s r%u = [%016llx:%016llx]\n", eir_type_name(rty), rs[0],
                            (unsigned long long)res.hi, (unsigned long long)res.lo);
            }
            *out_next = -1;
            return 0;
        }

        case EIR_FMT_INSERTELT: {
            // insertelement: write one scalar element into a lane of a base vector. Wire
            // order — regs: dst [, base] [, elt]; imms: [base v128 idx], lane, [elt imm].
            // The element register class follows the element type (fp -> VEC, int -> INT).
            uint8_t types = cur_u8(co);
            EirType rty = (EirType)(types & 0xf);
            EirType ety = (EirType)(types >> 4);
            uint8_t flags = cur_u8(co);
            int base_imm = flags & EIR_INS_BASE_IMM;
            int elt_imm = flags & EIR_INS_ELT_IMM;
            unsigned nreg = 1 + (base_imm ? 0 : 1) + (elt_imm ? 0 : 1);
            unsigned rs[3];
            read_regs(cr, nreg, rs);
            unsigned ebits = type_bits(ety);
            V128 base = { 0, 0 };
            if (base_imm)
                base = imm_v128(m, ci);
            uint64_t lane = cur_uleb(ci);
            double delt = 0.0;
            uint64_t ielt = 0;
            if (elt_imm) {
                if (ety == EIR_T_F32 || ety == EIR_T_F64)
                    delt = imm_vec(m, ci, ety);
                else
                    ielt = (uint64_t)cur_sleb(ci);
            }
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR insertelt ran past stream end");
            if (exec) {
                unsigned reg_i = 1;
                if (!base_imm)
                    base = vec128_read(R, rs[reg_i++]);
                uint64_t elt_bits;
                if (elt_imm) {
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
                } else {
                    unsigned er = rs[reg_i++];
                    if (eir_type_class(ety) == EIR_RC_VEC)
                        elt_bits = (ety == EIR_T_F32) ? (R->v[er] & 0xffffffffu) : R->v[er];
                    else
                        elt_bits = R->i[er] & width_mask(ebits);
                }
                v128_set_lane(&base, ebits, (unsigned)lane, elt_bits);
                vec128_write(R, rs[0], base);
                if (ctx->trace)
                    fprintf(ctx->trace, "  insertelt.%s r%u[%llu] <- 0x%llx\n", eir_type_name(rty), rs[0],
                            (unsigned long long)lane, (unsigned long long)elt_bits);
            }
            *out_next = -1;
            return 0;
        }

        case EIR_FMT_EXTRACTELT: {
            // extractelement: read one lane of a vector into a scalar register. The dest
            // register class follows the element type (fp -> VEC, int -> INT).
            uint8_t types = cur_u8(co);
            EirType ety = (EirType)(types & 0xf);
            EirType vty = (EirType)(types >> 4);
            unsigned rs[2];
            read_regs(cr, 2, rs);
            uint64_t lane = cur_uleb(ci);
            unsigned ebits = type_bits(eir_vec_elem(vty));
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR extractelt ran past stream end");
            if (exec) {
                V128 src = vec128_read(R, rs[1]);
                uint64_t bits = v128_lane(src, ebits, (unsigned)lane);
                if (eir_type_class(ety) == EIR_RC_VEC)
                    R->v[rs[0]] = (ety == EIR_T_F32) ? (bits & 0xffffffffu) : bits;
                else
                    R->i[rs[0]] = zext_to(bits, ety);
                if (ctx->trace)
                    fprintf(ctx->trace, "  extractelt.%s r%u = r%u[%llu]\n", eir_type_name(ety), rs[0], rs[1],
                            (unsigned long long)lane);
            }
            *out_next = -1;
            return 0;
        }

        case EIR_FMT_SPILL: {
            // RELOAD copies a per-frame spill slot into a register, SPILL the reverse. The
            // type byte gives the class and, for a 128-bit vector, whether the upper lane
            // travels too. Slots are private per frame and every slot a function RELOADs is
            // zeroed on entry: a well-formed module always SPILLs first, but the format
            // does not enforce it and the alternative is reading host stack residue. The
            // pre-scan records the high-water mark so only slots in play are zeroed.
            EirType ty = (EirType)(cur_u8(co) & 0xf);
            unsigned rs[1];
            read_regs(cr, 1, rs);
            uint64_t slot = cur_uleb(ci);
            if (co->overrun || cr->overrun || ci->overrun)
                return eir_fail(err, errlen, "EIR spill/reload ran past stream end");
            if (slot >= EIR_SPILL_SLOTS_MAX)
                return eir_fail(err, errlen, "EIR spill slot index out of range");
            if (scan_nreload && op == EIR_OP_RELOAD && slot + 1 > *scan_nreload)
                *scan_nreload = (uint32_t)slot + 1;
            if (exec) {
                int is_vec = eir_type_class(ty) == EIR_RC_VEC;
                int is_v128 = eir_type_is_vec(ty);
                unsigned r = rs[0];
                if (op == EIR_OP_SPILL) {
                    if (is_vec) {
                        spill_lo[slot] = R->v[r];
                        spill_hi[slot] = is_v128 ? R->vhi[r] : 0;
                    } else {
                        spill_lo[slot] = R->i[r];
                    }
                } else { // EIR_OP_RELOAD
                    if (is_vec) {
                        R->v[r] = spill_lo[slot];
                        if (is_v128)
                            R->vhi[r] = spill_hi[slot];
                    } else {
                        R->i[r] = spill_lo[slot];
                    }
                }
                if (ctx->trace)
                    fprintf(ctx->trace, "  %s.%s r%u slot%llu\n", eir_op_name(op), eir_type_name(ty), r,
                            (unsigned long long)slot);
            }
            *out_next = -1;
            return 0;
        }
    }
    return eir_fail(err, errlen, "internal: unhandled EIR format");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_module_parse(const uint8_t* pay, size_t pay_size, EirModule* m, char* err, size_t errlen) {
    memset(m, 0, sizeof(*m));

    // The load-time gate (ADR 0006 §2). Every consumer — interpreter, x64 JIT, a64 JIT —
    // reaches its module through here, which is what makes the check set
    // engine-independent: the JIT-compile-failure fallback in src/ember_player_eir.c
    // cannot pick a weaker decoder because both sides are downstream of this call. It also
    // owns the header checks (magic, version, size equality, entry_func), so everything
    // below may treat the header and function table as well-formed.
    if (eir_validate_payload(pay, pay_size, NULL, err, errlen, NULL) != 0)
        return -1;

    EirSectionHeader h;
    memcpy(&h, pay, sizeof(h));

    size_t off = sizeof(EirSectionHeader);
    size_t v128_bytes = (size_t)h.v128_count * 16;
    size_t f64_bytes = (size_t)h.f64_count * 8;
    size_t f32_bytes = (size_t)h.f32_count * 4;
    size_t ftab_bytes = (size_t)h.func_count * sizeof(EirFuncEntry);

    size_t v128_off = off;
    size_t pool_off = v128_off + v128_bytes;
    size_t ftab_off = pool_off + f64_bytes + f32_bytes;
    size_t ops_off = ftab_off + ftab_bytes;
    size_t regs_off = ops_off + h.ops_size;
    size_t imms_off = regs_off + h.regs_size;
    size_t params_off = imms_off + h.imms_size;

    m->pay = pay;
    m->pay_size = pay_size;
    m->int_budget = h.int_budget;
    m->vec_budget = h.vec_budget;
    m->flags = h.flags;
    m->entry_func = h.entry_func;
    m->func_count = h.func_count;
    m->v128_count = h.v128_count;
    m->f64_count = h.f64_count;
    m->f32_count = h.f32_count;
    m->v128_pool = h.v128_count ? pay + v128_off : NULL;
    m->ftab = pay + ftab_off;
    m->ops = pay + ops_off;
    m->regs = pay + regs_off;
    m->imms = pay + imms_off;
    m->params = pay + params_off;
    m->ops_size = h.ops_size;
    m->regs_size = h.regs_size;
    m->imms_size = h.imms_size;
    m->params_size = h.params_size;

    if (h.f64_count) {
        m->f64_pool = (double*)malloc(f64_bytes);
        if (!m->f64_pool)
            return eir_fail(err, errlen, "out of memory (f64 pool)");
        memcpy(m->f64_pool, pay + pool_off, f64_bytes);
    }
    if (h.f32_count) {
        m->f32_pool = (float*)malloc(f32_bytes);
        if (!m->f32_pool) {
            eir_module_free(m);
            return eir_fail(err, errlen, "out of memory (f32 pool)");
        }
        memcpy(m->f32_pool, pay + pool_off + f64_bytes, f32_bytes);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_module_free(EirModule* m) {
    free(m->f64_pool);
    free(m->f32_pool);
    m->f64_pool = NULL;
    m->f32_pool = NULL;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Build (once, cached in fb[fi]) the block-start table for function fi: a linear pre-scan
// recording each block's start offset in all three streams. Mirrors the validator's block
// accounting — a new block begins after every non-final terminator.

static int build_blocks(const EirModule* m, uint32_t fi, EirExecCtx* ctx, FnBlocks* fb, char* err, size_t errlen) {
    if (fb[fi].built)
        return 0;
    EirFuncEntry fe;
    memcpy(&fe, m->ftab + (size_t)fi * sizeof(fe), sizeof(fe));
    if ((size_t)fe.ops_off + fe.ops_len > m->ops_size || (size_t)fe.regs_off + fe.regs_len > m->regs_size
        || (size_t)fe.imms_off + fe.imms_len > m->imms_size)
        return eir_fail(err, errlen, "function stream range out of bounds");
    if (fe.bb_count == 0)
        return eir_fail(err, errlen, "function has no basic blocks");

    uint32_t nblk = fe.bb_count;
    uint32_t(*bstart)[3] = malloc((size_t)nblk * sizeof(*bstart));
    if (!bstart)
        return eir_fail(err, errlen, "out of memory (block table)");
    Cur co, cr, ci;
    cur_init(&co, m->ops, fe.ops_off, fe.ops_len);
    cur_init(&cr, m->regs, fe.regs_off, fe.regs_len);
    cur_init(&ci, m->imms, fe.imms_off, fe.imms_len);
    uint32_t blk = 0;
    bstart[0][0] = fe.ops_off;
    bstart[0][1] = fe.regs_off;
    bstart[0][2] = fe.imms_off;
    Regs dummy;
    memset(&dummy, 0, sizeof(dummy));
    uint32_t nreload = 0;
    while (co.p < co.end) {
        int next;
        int t = eir_step(m, &co, &cr, &ci, 0, ctx, &dummy, &next, NULL, fb, NULL, NULL, &nreload, err, errlen);
        if (t < 0) {
            free(bstart);
            return -1;
        }
        if (t == 1 && co.p < co.end) {
            if (blk + 1 >= nblk) {
                free(bstart);
                return eir_fail(err, errlen, "more blocks than declared bb_count");
            }
            blk++;
            bstart[blk][0] = (uint32_t)(co.p - m->ops);
            bstart[blk][1] = (uint32_t)(cr.p - m->regs);
            bstart[blk][2] = (uint32_t)(ci.p - m->imms);
        }
    }
    if (blk + 1 != nblk) {
        free(bstart);
        return eir_fail(err, errlen, "decoded block count != bb_count");
    }
    if (cr.p != cr.end || ci.p != ci.end) {
        free(bstart);
        return eir_fail(err, errlen, "function body not fully consumed");
    }
    fb[fi].bstart = bstart;
    fb[fi].nblk = nblk;
    fb[fi].nreload = nreload;
    fb[fi].built = 1;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Execute one function to its `ret`, following control flow. R is pre-populated with the
// callee's parameters; internal calls recurse through eir_step back to here with a fresh
// register file. The alloca stack pointer is saved on entry and restored on exit, making
// stack slots a proper per-frame allocation.

static int eir_run_function(const EirModule* m, uint32_t fi, EirExecCtx* ctx, Regs* R, FnBlocks* fb, char* err,
                            size_t errlen) {
    if (fi >= m->func_count)
        return eir_fail(err, errlen, "function index out of range");
    if (build_blocks(m, fi, ctx, fb, err, errlen) != 0)
        return -1;
    EirFuncEntry fe;
    memcpy(&fe, m->ftab + (size_t)fi * sizeof(fe), sizeof(fe));
    uint32_t(*bstart)[3] = fb[fi].bstart;
    uint32_t nblk = fb[fi].nblk;
    uint32_t saved_sp = ctx->alloca_sp; // per-frame alloca discipline

    // Per-frame spill slots. A well-formed module always SPILLs before it RELOADs, but
    // the format does not require it and a crafted one will not: an unpaired RELOAD would
    // hand the guest whatever the C stack left here. Zeroing only the slots the pre-scan
    // saw RELOADed costs nothing for the majority that never reload, and the JIT prologues
    // do the same so both engines read the same value.
    uint64_t spill_lo[EIR_SPILL_SLOTS_MAX];
    uint64_t spill_hi[EIR_SPILL_SLOTS_MAX];
    if (fb[fi].nreload) {
        memset(spill_lo, 0, (size_t)fb[fi].nreload * sizeof(spill_lo[0]));
        memset(spill_hi, 0, (size_t)fb[fi].nreload * sizeof(spill_hi[0]));
    }

    uint32_t blk = 0;
    uint64_t guard = 0;
    const uint64_t GUARD_MAX = (uint64_t)1 << 40; // runaway backstop (per call)
    for (;;) {
        Cur co, cr, ci;
        uint32_t ops_end = fe.ops_off + fe.ops_len;
        cur_init(&co, m->ops, bstart[blk][0], ops_end - bstart[blk][0]);
        cur_init(&cr, m->regs, bstart[blk][1], (fe.regs_off + fe.regs_len) - bstart[blk][1]);
        cur_init(&ci, m->imms, bstart[blk][2], (fe.imms_off + fe.imms_len) - bstart[blk][2]);
        int done = 0;
        PhiBuf pending;
        pending.n = 0;
        while (!done) {
            if (++guard > GUARD_MAX) {
                ctx->alloca_sp = saved_sp;
                return eir_fail(err, errlen, "execution exceeded instruction guard (non-terminating?)");
            }
            ctx->instr_count++;
            if (ctx->progress_interval && (ctx->instr_count % ctx->progress_interval) == 0)
                fprintf(stderr, "[eir progress] %llu instrs, func=%u blk=%u alloca_sp=0x%x\n",
                        (unsigned long long)ctx->instr_count, fi, blk, ctx->alloca_sp);
            // Debug: restrict trace output to the [trace_from, trace_cap] window.
            FILE* saved_trace = ctx->trace;
            if (ctx->trace
                && ((ctx->trace_from && ctx->instr_count < ctx->trace_from)
                    || (ctx->trace_cap && ctx->instr_count > ctx->trace_cap)))
                ctx->trace = NULL;
            if (ctx->trace)
                fprintf(ctx->trace, "#%llu b%u\n", (unsigned long long)ctx->instr_count, blk);
            // A run of phi moves applies as a parallel copy: buffer them and flush all
            // destinations as soon as a non-move instruction (always the terminator) hits.
            uint8_t opb = (co.p < co.end) ? *co.p : 0xff;
            int is_move = (opb == EIR_OP_MOV || opb == EIR_OP_MOV_IMM);
            if (!is_move && pending.n)
                phibuf_flush(&pending, R, err, errlen);
            int next = -1;
            int t = eir_step(m, &co, &cr, &ci, 1, ctx, R, &next, is_move ? &pending : NULL, fb, spill_lo, spill_hi,
                             NULL, err, errlen);
            ctx->trace = saved_trace;
            if (t < 0) {
                ctx->alloca_sp = saved_sp;
                return -1;
            }
            if (t == 1) {
                if (next == -1) { // ret
                    ctx->alloca_sp = saved_sp;
                    return 0;
                }
                if (next == -2) {
                    ctx->alloca_sp = saved_sp;
                    return eir_fail(err, errlen, "reached unreachable");
                }
                if (next == -3) {
                    // EIR_OP_TRAP: the lift proved it cannot model this path. Abort
                    // loudly — never continue with values the lift could not justify.
                    ctx->alloca_sp = saved_sp;
                    return eir_fail(err, errlen, "reached trap");
                }
                if ((uint32_t)next >= nblk) {
                    ctx->alloca_sp = saved_sp;
                    return eir_fail(err, errlen, "branch target out of range");
                }
                blk = (uint32_t)next;
                done = 1;
            }
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_exec(const EirModule* m, uint32_t fi, EirExecCtx* ctx, char* err, size_t errlen) {
    if (fi >= m->func_count)
        return eir_fail(err, errlen, "function index out of range");
    // Cache one block table per function for the whole run; functions are re-entered many
    // times across a render.
    FnBlocks* fb = calloc(m->func_count, sizeof(FnBlocks));
    if (!fb)
        return eir_fail(err, errlen, "out of memory (block cache)");

    // Top-level register file: the pinned flat-memory base holds linear address 0, and
    // the entry takes no value parameters.
    Regs R;
    memset(&R, 0, sizeof(R));
    R.i[EIR_INT_BUDGET] = 0;

    int rc = eir_run_function(m, fi, ctx, &R, fb, err, errlen);

    for (uint32_t i = 0; i < m->func_count; i++)
        free(fb[i].bstart);
    free(fb);
    return rc;
}

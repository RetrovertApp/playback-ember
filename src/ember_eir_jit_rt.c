// ISA-independent half of the EIR JIT (see the header). Lifted verbatim out of the x64 backend when the
// AArch64 backend landed (issue #65): the runtime math decides the rendered audio and the flat-region
// memory model decides what faults, so neither may exist twice with a chance to drift.

#include "ember_eir_jit_rt.h"

#include "ember_eir.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Runtime math (the player-shipped implementations) — bit-identical to the interpreter's run_callee so the
// two render the same audio.
//
// llvm.round as LLVM lowers it on x86; must match round_llvm_x86 in ember_eir_interp.c, which matches the
// native reference.

static double jit_round_llvm_x86(double x) {
    return trunc(x + copysign(0.5, x));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double jit_inline_sin(double x) {
    double inv_2pi = 1.0 / (2.0 * 3.14159265358979323846);
    double n = jit_round_llvm_x86(x * inv_2pi);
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

static double jit_inline_exp2(double x) {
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

static double jit_inline_log2(double x) {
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

double eir_jit_callee(int callee, double a, double b) {
    switch (callee) {
        case EIR_CALL_FLOOR:
            return floor(a);
        case EIR_CALL_CEIL:
            return ceil(a);
        case EIR_CALL_TRUNC:
            return trunc(a);
        case EIR_CALL_ROUND:
            // llvm.round's lowered form, matching the interpreter (issue #73).
            return jit_round_llvm_x86(a);
        case EIR_CALL_NEARBYINT:
            return nearbyint(a);
        case EIR_CALL_RINT:
            return rint(a);
        case EIR_CALL_FABS:
            return fabs(a);
        case EIR_CALL_SQRT:
            return sqrt(a);
        case EIR_CALL_SIN:
            return jit_inline_sin(a);
        case EIR_CALL_COS:
            return jit_inline_sin(a + 1.5707963267948966);
        case EIR_CALL_EXP2:
            return jit_inline_exp2(a);
        case EIR_CALL_LOG2:
            return jit_inline_log2(a);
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

// Alloca arena — process-global stack pointer the compiled ALLOCA op bumps, saved/restored per
// alloca-bearing frame (mirrors the interpreter's alloca_sp).
uint64_t eir_jit_alloca_sp = 0;
uint64_t eir_jit_alloca_limit = 0;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_set_alloca(uint64_t sp, uint64_t limit) {
    eir_jit_alloca_sp = sp;
    eir_jit_alloca_limit = limit;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Guard-reserved flat memory (ADR 0005 §5). EIR_JIT_RESERVE / EIR_JIT_GUARD / EIR_JIT_MAX_ACCESS live in
// ember_eir_jit.h next to EirJitMem — the fault test asserts against the same numbers.
//
// PROT_NONE guard bands surround the 4 GiB window (issue #76). Folded [base_reg + va + disp] addressing
// computes the UN-wrapped 64-bit sum: with va in [0, 2^32) and disp in [-2^31, 2^31) the first byte touched
// stays inside [-2 GiB, 4 GiB + 2 GiB), so an access whose u32 sum would wrap faults on a guard band —
// where the interpreter's mem_ok bound check hard-fails.
//
// The bands are asymmetric because that interval bounds the FIRST byte only. The bottom is exact: the
// largest negative displacement reaches base - 2 GiB. The top is not: the maximum sum is
// base + (2^32 - 1) + (2^31 - 1) = base + 6 GiB - 2, and a 16-byte access there runs 14 bytes past
// base + 6 GiB, so the top band is EIR_JIT_MAX_ACCESS taller (page-rounded). Issue #121.

int eir_jit_mem_reserve(EirJitMem* mem, uint64_t usable, char* err, size_t errlen) {
    memset(mem, 0, sizeof(*mem));
#if defined(_WIN32)
    SYSTEM_INFO system_info;
    GetSystemInfo(&system_info);
    uint64_t pg = system_info.dwPageSize ? system_info.dwPageSize : 4096;
#else
    long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0)
        pg = 4096;
#endif
    uint64_t rw = (usable + (uint64_t)pg - 1) & ~((uint64_t)pg - 1);
    if (rw > EIR_JIT_RESERVE) {
        if (err)
            snprintf(err, errlen, "usable memory %llu exceeds 4 GiB reservation", (unsigned long long)usable);
        return -1;
    }
    // Guard + 4 GiB + top guard as PROT_NONE; every byte of every folded base+disp access lands inside.
    uint64_t guard_hi = (EIR_JIT_GUARD + EIR_JIT_MAX_ACCESS + (uint64_t)pg - 1) & ~((uint64_t)pg - 1);
    uint64_t total = EIR_JIT_GUARD + EIR_JIT_RESERVE + guard_hi;
#if defined(_WIN32)
    void* raw = VirtualAlloc(NULL, (SIZE_T)total, MEM_RESERVE, PAGE_NOACCESS);
    if (!raw) {
        if (err)
            snprintf(err, errlen, "VirtualAlloc flat-memory reservation failed");
        return -1;
    }
#else
    void* raw = mmap(NULL, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) {
        if (err)
            snprintf(err, errlen, "mmap flat-memory reservation failed");
        return -1;
    }
#endif
    uint8_t* base = (uint8_t*)raw + EIR_JIT_GUARD;
    // Only the low `rw` bytes go RW; the rest stays a no-access guard. Pages commit lazily,
    // so a large rw window costs address space, not memory — same as the interpreter's mmap.
    if (rw
#if defined(_WIN32)
        && VirtualAlloc(base, (SIZE_T)rw, MEM_COMMIT, PAGE_READWRITE) == NULL
#else
        && mprotect(base, rw, PROT_READ | PROT_WRITE) != 0
#endif
    ) {
#if defined(_WIN32)
        VirtualFree(raw, 0, MEM_RELEASE);
#else
        munmap(raw, total);
#endif
        if (err)
            snprintf(err, errlen, "cannot make flat region read/write");
        return -1;
    }
    mem->base = base;
    mem->usable = rw;
    mem->reserved = total;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_mem_free(EirJitMem* mem) {
    if (mem->base) {
#if defined(_WIN32)
        VirtualFree(mem->base - EIR_JIT_GUARD, 0, MEM_RELEASE);
#else
        munmap(mem->base - EIR_JIT_GUARD, mem->reserved);
#endif
    }
    mem->base = NULL;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

double eir_jit_now_ms(void) {
#if defined(_WIN32)
    return (double)GetTickCount64();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Cursor over an EIR byte stream (mirrors the interpreter's decoder).

void eir_jit_cur_init(EirJitCur* c, const uint8_t* base, uint32_t off, uint32_t len) {
    c->p = base + off;
    c->end = base + off + len;
    c->overrun = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint8_t eir_jit_cur_u8(EirJitCur* c) {
    if (c->p >= c->end) {
        c->overrun = 1;
        return 0;
    }
    return *c->p++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint64_t eir_jit_cur_uleb(EirJitCur* c) {
    uint64_t r = 0;
    int shift = 0;
    for (;;) {
        uint8_t b = eir_jit_cur_u8(c);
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

int64_t eir_jit_cur_sleb(EirJitCur* c) {
    int64_t r = 0;
    int shift = 0;
    uint8_t b;
    do {
        b = eir_jit_cur_u8(c);
        r |= (int64_t)(b & 0x7f) << shift;
        shift += 7;
    } while ((b & 0x80) && shift < 64);
    if (shift < 64 && (b & 0x40))
        r |= -((int64_t)1 << shift);
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_read_regs(EirJitCur* c, unsigned n, unsigned* out) {
    unsigned bytes = (n + 1) / 2, produced = 0;
    for (unsigned i = 0; i < bytes; i++) {
        uint8_t b = eir_jit_cur_u8(c);
        if (produced < n)
            out[produced++] = (unsigned)(b >> 4);
        if (produced < n)
            out[produced++] = (unsigned)(b & 0xf);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

unsigned eir_jit_popcount8(uint8_t x) {
    unsigned n = 0;
    while (x) {
        n += x & 1u;
        x >>= 1;
    }
    return n;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

unsigned eir_jit_type_bits(int t) {
    switch ((EirType)t) {
        case EIR_T_I1:
            return 1;
        case EIR_T_I8:
            return 8;
        case EIR_T_I16:
            return 16;
        case EIR_T_I32:
        case EIR_T_PTR:
        case EIR_T_F32:
            return 32;
        case EIR_T_I64:
        case EIR_T_F64:
            return 64;
        case EIR_T_V2F64:
        case EIR_T_V4F32:
        case EIR_T_V2I64:
        case EIR_T_V4I32:
            return 128;
        case EIR_T_V2F32:
            return 64;
        default:
            return 0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint64_t eir_jit_width_mask(unsigned bits) {
    return bits >= 64 ? ~(uint64_t)0 : (((uint64_t)1 << bits) - 1);
}

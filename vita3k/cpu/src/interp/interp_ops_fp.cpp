// Vita3K emulator project
// Copyright (C) 2026 Manic EMU team
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along
// with this program; if not, write to the Free Software Foundation, Inc.,
// 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

// Floating point. The host FPCR holds the guest's mode bits while a block runs, so host instructions give
// the guest results (and FPSR flags). Ops that need another FPCR (ASIMD standard value, an explicit rounding
// mode) switch it around themselves; i0 is the FPCR to use and i1 the block's.

#include "interp_compile.h"

#include <bit>
#include <cmath>
#include <type_traits>

namespace interp {

using O = IR::Opcode;

namespace {

constexpr u32 RMODE_SHIFT = 22;
constexpr u32 RMODE_MASK = 3u << RMODE_SHIFT;

// Rounding modes as Dynarmic::FP::RoundingMode
enum : u32 {
    RN = 0,
    RP = 1,
    RM = 2,
    RZ = 3,
    RA = 4,
};

inline float f32(u32 v) { return std::bit_cast<float>(v); }
inline double f64(u64 v) { return std::bit_cast<double>(v); }
inline u32 b32(float v) { return std::bit_cast<u32>(v); }
inline u64 b64(double v) { return std::bit_cast<u64>(v); }

// Keeps the compiler from moving FP work across an FPCR write
template <typename T>
inline void pin(T &v) {
    asm volatile("" : "+w"(v));
}

template <typename T>
inline T fsqrt(T x) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("fsqrt %s0, %s1" : "=w"(r) : "w"(x));
    else
        asm("fsqrt %d0, %d1" : "=w"(r) : "w"(x));
    return r;
}

template <typename T>
inline T fmaxnm(T x, T y) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("fmaxnm %s0, %s1, %s2" : "=w"(r) : "w"(x), "w"(y));
    else
        asm("fmaxnm %d0, %d1, %d2" : "=w"(r) : "w"(x), "w"(y));
    return r;
}

template <typename T>
inline T fminnm(T x, T y) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("fminnm %s0, %s1, %s2" : "=w"(r) : "w"(x), "w"(y));
    else
        asm("fminnm %d0, %d1, %d2" : "=w"(r) : "w"(x), "w"(y));
    return r;
}

// a + b * c, fused
template <typename T>
inline T fmadd(T a, T b, T c) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("fmadd %s0, %s1, %s2, %s3" : "=w"(r) : "w"(b), "w"(c), "w"(a));
    else
        asm("fmadd %d0, %d1, %d2, %d3" : "=w"(r) : "w"(b), "w"(c), "w"(a));
    return r;
}

// a - b * c, fused
template <typename T>
inline T fmsub(T a, T b, T c) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("fmsub %s0, %s1, %s2, %s3" : "=w"(r) : "w"(b), "w"(c), "w"(a));
    else
        asm("fmsub %d0, %d1, %d2, %d3" : "=w"(r) : "w"(b), "w"(c), "w"(a));
    return r;
}

// R: rounding mode, X: exact (FRINTX with the FPCR mode)
template <u32 R, bool X, typename T>
inline T frint(T x) {
    T r;
#define FRINT(insn)                                                    \
    if constexpr (sizeof(T) == 4)                                      \
        asm(insn " %s0, %s1" : "=w"(r) : "w"(x));                      \
    else                                                               \
        asm(insn " %d0, %d1" : "=w"(r) : "w"(x));
    if constexpr (X) {
        FRINT("frintx")
    } else if constexpr (R == RN) {
        FRINT("frintn")
    } else if constexpr (R == RP) {
        FRINT("frintp")
    } else if constexpr (R == RM) {
        FRINT("frintm")
    } else if constexpr (R == RZ) {
        FRINT("frintz")
    } else {
        FRINT("frinta")
    }
#undef FRINT
    return r;
}

// Float to integer with rounding R, saturating; I is u32 or u64
template <u32 R, bool S, typename I, typename F>
inline I fcvt_int(F x) {
    I r;
#define CVT(insn)                                                           \
    if constexpr (sizeof(I) == 4 && sizeof(F) == 4)                         \
        asm(insn " %w0, %s1" : "=r"(r) : "w"(x));                           \
    else if constexpr (sizeof(I) == 4)                                      \
        asm(insn " %w0, %d1" : "=r"(r) : "w"(x));                           \
    else if constexpr (sizeof(F) == 4)                                      \
        asm(insn " %x0, %s1" : "=r"(r) : "w"(x));                           \
    else                                                                    \
        asm(insn " %x0, %d1" : "=r"(r) : "w"(x));
    if constexpr (S) {
        if constexpr (R == RN) {
            CVT("fcvtns")
        } else if constexpr (R == RP) {
            CVT("fcvtps")
        } else if constexpr (R == RM) {
            CVT("fcvtms")
        } else if constexpr (R == RZ) {
            CVT("fcvtzs")
        } else {
            CVT("fcvtas")
        }
    } else {
        if constexpr (R == RN) {
            CVT("fcvtnu")
        } else if constexpr (R == RP) {
            CVT("fcvtpu")
        } else if constexpr (R == RM) {
            CVT("fcvtmu")
        } else if constexpr (R == RZ) {
            CVT("fcvtzu")
        } else {
            CVT("fcvtau")
        }
    }
#undef CVT
    return r;
}

inline float half_to_single(u32 h) {
    const float in = f32(h & 0xFFFF);
    float r;
    asm("fcvt %s0, %h1" : "=w"(r) : "w"(in));
    return r;
}

inline double half_to_double(u32 h) {
    const float in = f32(h & 0xFFFF);
    double r;
    asm("fcvt %d0, %h1" : "=w"(r) : "w"(in));
    return r;
}

inline u32 single_to_half(float x) {
    float r;
    asm("fcvt %h0, %s1" : "=w"(r) : "w"(x));
    return b32(r) & 0xFFFF;
}

inline u32 double_to_half(double x) {
    float r;
    asm("fcvt %h0, %d1" : "=w"(r) : "w"(x));
    return b32(r) & 0xFFFF;
}

template <bool E, typename T>
inline u32 fcmp(T a, T b) {
    u64 f;
    if constexpr (sizeof(T) == 4) {
        if constexpr (E)
            asm("fcmpe %s1, %s2\n\tmrs %0, nzcv" : "=r"(f) : "w"(a), "w"(b) : "cc");
        else
            asm("fcmp %s1, %s2\n\tmrs %0, nzcv" : "=r"(f) : "w"(a), "w"(b) : "cc");
    } else {
        if constexpr (E)
            asm("fcmpe %d1, %d2\n\tmrs %0, nzcv" : "=r"(f) : "w"(a), "w"(b) : "cc");
        else
            asm("fcmp %d1, %d2\n\tmrs %0, nzcv" : "=r"(f) : "w"(a), "w"(b) : "cc");
    }
    return static_cast<u32>(f);
}

} // namespace

// --- scalar

template <typename T>
inline T ldf(const State *st, u16 off) {
    if constexpr (sizeof(T) == 4)
        return f32(ld<u32>(st, off));
    else
        return f64(ld<u64>(st, off));
}

template <typename T>
inline void stf(State *st, u16 off, T v) {
    if constexpr (sizeof(T) == 4)
        sto<u32>(st, off, b32(v));
    else
        sto<u64>(st, off, b64(v));
}

// Kinds: 0 add, 1 sub, 2 mul, 3 div, 4 maxnm, 5 minnm
template <typename T, int K>
HANDLER(h_fp2) {
    const T a = ldf<T>(st, op->a);
    const T b = ldf<T>(st, op->b);
    T r;
    if constexpr (K == 0)
        r = a + b;
    else if constexpr (K == 1)
        r = a - b;
    else if constexpr (K == 2)
        r = a * b;
    else if constexpr (K == 3)
        r = a / b;
    else if constexpr (K == 4)
        r = fmaxnm(a, b);
    else
        r = fminnm(a, b);
    stf<T>(st, op->d, r);
    NEXT();
}

template <typename T, bool SUB>
HANDLER(h_fma) {
    const T a = ldf<T>(st, op->a);
    const T b = ldf<T>(st, op->b);
    const T c = ldf<T>(st, op->c);
    stf<T>(st, op->d, SUB ? fmsub(a, b, c) : fmadd(a, b, c));
    NEXT();
}

template <typename T>
HANDLER(h_fsqrt) {
    stf<T>(st, op->d, fsqrt(ldf<T>(st, op->a)));
    NEXT();
}

// Sign bit operations, no FP exceptions
template <typename T, bool NEG>
HANDLER(h_fsign) {
    if constexpr (sizeof(T) == 4) {
        const u32 v = ld<u32>(st, op->a);
        sto<u32>(st, op->d, NEG ? v ^ 0x80000000u : v & 0x7FFFFFFFu);
    } else {
        const u64 v = ld<u64>(st, op->a);
        sto<u64>(st, op->d, NEG ? v ^ (1ull << 63) : v & ~(1ull << 63));
    }
    NEXT();
}

template <typename T, bool E>
HANDLER(h_fcmp) {
    const T a = ldf<T>(st, op->a);
    const T b = ldf<T>(st, op->b);
    sto<u32>(st, op->d, fcmp<E>(a, b));
    NEXT();
}

template <typename T, u32 R, bool X>
HANDLER(h_frint) {
    stf<T>(st, op->d, frint<R, X>(ldf<T>(st, op->a)));
    NEXT();
}

// Precision conversions. Kinds: 0 s->d, 1 d->s, 2 h->s, 3 h->d, 4 s->h, 5 d->h
template <int K>
HANDLER(h_fcvt) {
    if constexpr (K == 0) {
        sto<u64>(st, op->d, b64(static_cast<double>(f32(ld<u32>(st, op->a)))));
    } else if constexpr (K == 1) {
        sto<u32>(st, op->d, b32(static_cast<float>(f64(ld<u64>(st, op->a)))));
    } else if constexpr (K == 2) {
        sto<u32>(st, op->d, b32(half_to_single(ld<u32>(st, op->a))));
    } else if constexpr (K == 3) {
        sto<u64>(st, op->d, b64(half_to_double(ld<u32>(st, op->a))));
    } else if constexpr (K == 4) {
        sto<u32>(st, op->d, single_to_half(f32(ld<u32>(st, op->a))));
    } else {
        sto<u32>(st, op->d, double_to_half(f64(ld<u64>(st, op->a))));
    }
    NEXT();
}

// Float (SRC 16/32/64) to fixed point (DST 16/32/64) with rounding R; scale 2^fbits in p as double bits
template <int SRC, int DST, bool S, u32 R, bool SCALED>
HANDLER(h_to_fixed) {
    using I = std::conditional_t<DST == 64, u64, u32>;
    I r;
    if constexpr (SRC == 64) {
        double x = f64(ld<u64>(st, op->a));
        if constexpr (SCALED)
            x *= f64(op->p);
        r = fcvt_int<R, S, I>(x);
    } else {
        float x = SRC == 16 ? half_to_single(ld<u32>(st, op->a)) : f32(ld<u32>(st, op->a));
        if constexpr (SCALED)
            x *= static_cast<float>(f64(op->p));
        r = fcvt_int<R, S, I>(x);
    }
    if constexpr (DST == 16) {
        if constexpr (S) {
            const s32 v = static_cast<s32>(r);
            r = static_cast<u32>(v < -32768 ? -32768 : (v > 32767 ? 32767 : v)) & 0xFFFF;
        } else {
            r = r > 0xFFFF ? 0xFFFF : r;
        }
    }
    if constexpr (DST == 64)
        sto<u64>(st, op->d, r);
    else
        sto<u32>(st, op->d, r);
    NEXT();
}

// Fixed point (SRC 16/32/64) to float (DST 32/64): convert with the FPCR rounding, then scale by 2^-fbits (exact)
template <int SRC, int DST, bool S, bool SCALED, bool SW>
HANDLER(h_from_fixed) {
    using F = std::conditional_t<DST == 64, double, float>;
    F r;
    if constexpr (SRC == 64) {
        u64 v = ld<u64>(st, op->a);
        if constexpr (SW) {
            write_fpcr(op->i0);
            pin(v);
        }
        r = S ? static_cast<F>(static_cast<s64>(v)) : static_cast<F>(v);
    } else {
        u32 v = ld<u32>(st, op->a);
        if constexpr (SRC == 16)
            v = S ? static_cast<u32>(static_cast<s32>(static_cast<s16>(v))) : (v & 0xFFFF);
        if constexpr (SW) {
            write_fpcr(op->i0);
            pin(v);
        }
        r = S ? static_cast<F>(static_cast<s32>(v)) : static_cast<F>(v);
    }
    if constexpr (SCALED)
        r *= static_cast<F>(f64(op->p));
    if constexpr (SW) {
        pin(r);
        write_fpcr(op->i1);
    }
    stf<F>(st, op->d, r);
    NEXT();
}

// --- vector

namespace {

inline float32x4_t vf32(uint8x16_t v) { return vreinterpretq_f32_u8(v); }
inline float64x2_t vf64(uint8x16_t v) { return vreinterpretq_f64_u8(v); }
inline uint8x16_t VB(float32x4_t v) { return vreinterpretq_u8_f32(v); }
inline uint8x16_t VB(float64x2_t v) { return vreinterpretq_u8_f64(v); }
inline uint8x16_t VB(uint32x4_t v) { return vreinterpretq_u8_u32(v); }
inline uint8x16_t VB(uint64x2_t v) { return vreinterpretq_u8_u64(v); }
inline uint8x16_t VB(int32x4_t v) { return vreinterpretq_u8_s32(v); }
inline uint8x16_t VB(int64x2_t v) { return vreinterpretq_u8_s64(v); }

inline uint8x16_t paired_add_lower32(float32x4_t a, float32x4_t b) {
    const float32x2_t r = vpadd_f32(vget_low_f32(a), vget_low_f32(b));
    return vcombine_u8(vreinterpret_u8_f32(r), vdup_n_u8(0));
}

inline uint8x16_t paired_add_lower64(float64x2_t a, float64x2_t b) {
    const double r = vgetq_lane_f64(a, 0) + vgetq_lane_f64(b, 0);
    return VB(vsetq_lane_f64(r, vdupq_n_f64(0), 0));
}

inline uint8x16_t to_half32(float32x4_t a) {
    return vcombine_u8(vreinterpret_u8_f16(vcvt_f16_f32(a)), vdup_n_u8(0));
}

inline uint8x16_t from_half32(uint8x16_t a) {
    return VB(vcvt_f32_f16(vreinterpret_f16_u8(vget_low_u8(a))));
}

} // namespace

// Vector FP: one or two operands, FPCR switched when SW
#define FV1_OPS(X)                                                    \
    X(FPVectorRecipEstimate32, VB(vrecpeq_f32(vf32(a))), 1)          \
    X(FPVectorRecipEstimate64, VB(vrecpeq_f64(vf64(a))), 1)          \
    X(FPVectorRSqrtEstimate32, VB(vrsqrteq_f32(vf32(a))), 1)         \
    X(FPVectorRSqrtEstimate64, VB(vrsqrteq_f64(vf64(a))), 1)         \
    X(FPVectorSqrt32, VB(vsqrtq_f32(vf32(a))), 1)                    \
    X(FPVectorSqrt64, VB(vsqrtq_f64(vf64(a))), 1)                    \
    X(FPVectorFromHalf32, from_half32(a), 2)                         \
    X(FPVectorToHalf32, to_half32(vf32(a)), 2)

#define FV2_OPS(X)                                                                  \
    X(FPVectorAdd32, VB(vaddq_f32(vf32(a), vf32(b))), 2)                           \
    X(FPVectorAdd64, VB(vaddq_f64(vf64(a), vf64(b))), 2)                           \
    X(FPVectorSub32, VB(vsubq_f32(vf32(a), vf32(b))), 2)                           \
    X(FPVectorSub64, VB(vsubq_f64(vf64(a), vf64(b))), 2)                           \
    X(FPVectorMul32, VB(vmulq_f32(vf32(a), vf32(b))), 2)                           \
    X(FPVectorMul64, VB(vmulq_f64(vf64(a), vf64(b))), 2)                           \
    X(FPVectorDiv32, VB(vdivq_f32(vf32(a), vf32(b))), 2)                           \
    X(FPVectorDiv64, VB(vdivq_f64(vf64(a), vf64(b))), 2)                           \
    X(FPVectorEqual32, VB(vceqq_f32(vf32(a), vf32(b))), 2)                         \
    X(FPVectorEqual64, VB(vceqq_f64(vf64(a), vf64(b))), 2)                         \
    X(FPVectorGreater32, VB(vcgtq_f32(vf32(a), vf32(b))), 2)                       \
    X(FPVectorGreater64, VB(vcgtq_f64(vf64(a), vf64(b))), 2)                       \
    X(FPVectorGreaterEqual32, VB(vcgeq_f32(vf32(a), vf32(b))), 2)                  \
    X(FPVectorGreaterEqual64, VB(vcgeq_f64(vf64(a), vf64(b))), 2)                  \
    X(FPVectorMax32, VB(vmaxq_f32(vf32(a), vf32(b))), 2)                           \
    X(FPVectorMax64, VB(vmaxq_f64(vf64(a), vf64(b))), 2)                           \
    X(FPVectorMin32, VB(vminq_f32(vf32(a), vf32(b))), 2)                           \
    X(FPVectorMin64, VB(vminq_f64(vf64(a), vf64(b))), 2)                           \
    X(FPVectorMaxNumeric32, VB(vmaxnmq_f32(vf32(a), vf32(b))), 2)                  \
    X(FPVectorMaxNumeric64, VB(vmaxnmq_f64(vf64(a), vf64(b))), 2)                  \
    X(FPVectorMinNumeric32, VB(vminnmq_f32(vf32(a), vf32(b))), 2)                  \
    X(FPVectorMinNumeric64, VB(vminnmq_f64(vf64(a), vf64(b))), 2)                  \
    X(FPVectorPairedAdd32, VB(vpaddq_f32(vf32(a), vf32(b))), 2)                    \
    X(FPVectorPairedAdd64, VB(vpaddq_f64(vf64(a), vf64(b))), 2)                    \
    X(FPVectorPairedAddLower32, paired_add_lower32(vf32(a), vf32(b)), 2)           \
    X(FPVectorPairedAddLower64, paired_add_lower64(vf64(a), vf64(b)), 2)           \
    X(FPVectorRecipStepFused32, VB(vrecpsq_f32(vf32(a), vf32(b))), 2)              \
    X(FPVectorRecipStepFused64, VB(vrecpsq_f64(vf64(a), vf64(b))), 2)              \
    X(FPVectorRSqrtStepFused32, VB(vrsqrtsq_f32(vf32(a), vf32(b))), 2)             \
    X(FPVectorRSqrtStepFused64, VB(vrsqrtsq_f64(vf64(a), vf64(b))), 2)

#define DEF_FV1(OPC, expr, fc)       \
    template <bool SW>               \
    HANDLER(h_##OPC) {               \
        uint8x16_t a = ldq(st, op->a); \
        if constexpr (SW) {          \
            write_fpcr(op->i0);      \
            pin(a);                  \
        }                            \
        uint8x16_t r = expr;         \
        if constexpr (SW) {          \
            pin(r);                  \
            write_fpcr(op->i1);      \
        }                            \
        stq(st, op->d, r);           \
        NEXT();                      \
    }

#define DEF_FV2(OPC, expr, fc)       \
    template <bool SW>               \
    HANDLER(h_##OPC) {               \
        uint8x16_t a = ldq(st, op->a); \
        uint8x16_t b = ldq(st, op->b); \
        if constexpr (SW) {          \
            write_fpcr(op->i0);      \
            pin(a);                  \
            pin(b);                  \
        }                            \
        uint8x16_t r = expr;         \
        if constexpr (SW) {          \
            pin(r);                  \
            write_fpcr(op->i1);      \
        }                            \
        stq(st, op->d, r);           \
        NEXT();                      \
    }

FV1_OPS(DEF_FV1)
FV2_OPS(DEF_FV2)
#undef DEF_FV1
#undef DEF_FV2

template <typename T, bool SW>
HANDLER(h_fv_fma) {
    uint8x16_t a = ldq(st, op->a);
    uint8x16_t b = ldq(st, op->b);
    uint8x16_t c = ldq(st, op->c);
    if constexpr (SW) {
        write_fpcr(op->i0);
        pin(a);
        pin(b);
        pin(c);
    }
    uint8x16_t r;
    if constexpr (sizeof(T) == 4)
        r = VB(vfmaq_f32(vf32(a), vf32(b), vf32(c)));
    else
        r = VB(vfmaq_f64(vf64(a), vf64(b), vf64(c)));
    if constexpr (SW) {
        pin(r);
        write_fpcr(op->i1);
    }
    stq(st, op->d, r);
    NEXT();
}

template <bool NEG>
HANDLER(h_fv_sign32) {
    const uint32x4_t v = vreinterpretq_u32_u8(ldq(st, op->a));
    const uint32x4_t m = vdupq_n_u32(0x80000000u);
    stq(st, op->d, VB(NEG ? veorq_u32(v, m) : vbicq_u32(v, m)));
    NEXT();
}

template <bool NEG>
HANDLER(h_fv_sign64) {
    const uint64x2_t v = vreinterpretq_u64_u8(ldq(st, op->a));
    const uint64x2_t m = vdupq_n_u64(1ull << 63);
    stq(st, op->d, VB(NEG ? veorq_u64(v, m) : vbicq_u64(v, m)));
    NEXT();
}

template <bool NEG>
HANDLER(h_fv_sign16) {
    const uint16x8_t v = vreinterpretq_u16_u8(ldq(st, op->a));
    const uint16x8_t m = vdupq_n_u16(0x8000);
    stq(st, op->d, vreinterpretq_u8_u16(NEG ? veorq_u16(v, m) : vbicq_u16(v, m)));
    NEXT();
}

template <typename T, u32 R, bool X, bool SW>
HANDLER(h_fv_round) {
    uint8x16_t a = ldq(st, op->a);
    if constexpr (SW) {
        write_fpcr(op->i0);
        pin(a);
    }
    uint8x16_t r;
    if constexpr (sizeof(T) == 4) {
        const float32x4_t v = vf32(a);
        if constexpr (X)
            r = VB(vrndxq_f32(v));
        else if constexpr (R == RN)
            r = VB(vrndnq_f32(v));
        else if constexpr (R == RP)
            r = VB(vrndpq_f32(v));
        else if constexpr (R == RM)
            r = VB(vrndmq_f32(v));
        else if constexpr (R == RZ)
            r = VB(vrndq_f32(v));
        else
            r = VB(vrndaq_f32(v));
    } else {
        const float64x2_t v = vf64(a);
        if constexpr (X)
            r = VB(vrndxq_f64(v));
        else if constexpr (R == RN)
            r = VB(vrndnq_f64(v));
        else if constexpr (R == RP)
            r = VB(vrndpq_f64(v));
        else if constexpr (R == RM)
            r = VB(vrndmq_f64(v));
        else if constexpr (R == RZ)
            r = VB(vrndq_f64(v));
        else
            r = VB(vrndaq_f64(v));
    }
    if constexpr (SW) {
        pin(r);
        write_fpcr(op->i1);
    }
    stq(st, op->d, r);
    NEXT();
}

// Lanes to fixed point; p holds 2^fbits as double bits
template <typename T, bool S, u32 R, bool SW>
HANDLER(h_fv_to_fixed) {
    uint8x16_t a = ldq(st, op->a);
    if constexpr (SW) {
        write_fpcr(op->i0);
        pin(a);
    }
    uint8x16_t r;
    if constexpr (sizeof(T) == 4) {
        float32x4_t v = vf32(a);
        if (op->p)
            v = vmulq_n_f32(v, static_cast<float>(f64(op->p)));
        if constexpr (S) {
            if constexpr (R == RN)
                r = VB(vcvtnq_s32_f32(v));
            else if constexpr (R == RP)
                r = VB(vcvtpq_s32_f32(v));
            else if constexpr (R == RM)
                r = VB(vcvtmq_s32_f32(v));
            else if constexpr (R == RZ)
                r = VB(vcvtq_s32_f32(v));
            else
                r = VB(vcvtaq_s32_f32(v));
        } else {
            if constexpr (R == RN)
                r = VB(vcvtnq_u32_f32(v));
            else if constexpr (R == RP)
                r = VB(vcvtpq_u32_f32(v));
            else if constexpr (R == RM)
                r = VB(vcvtmq_u32_f32(v));
            else if constexpr (R == RZ)
                r = VB(vcvtq_u32_f32(v));
            else
                r = VB(vcvtaq_u32_f32(v));
        }
    } else {
        float64x2_t v = vf64(a);
        if (op->p)
            v = vmulq_n_f64(v, f64(op->p));
        if constexpr (S) {
            if constexpr (R == RN)
                r = VB(vcvtnq_s64_f64(v));
            else if constexpr (R == RP)
                r = VB(vcvtpq_s64_f64(v));
            else if constexpr (R == RM)
                r = VB(vcvtmq_s64_f64(v));
            else if constexpr (R == RZ)
                r = VB(vcvtq_s64_f64(v));
            else
                r = VB(vcvtaq_s64_f64(v));
        } else {
            if constexpr (R == RN)
                r = VB(vcvtnq_u64_f64(v));
            else if constexpr (R == RP)
                r = VB(vcvtpq_u64_f64(v));
            else if constexpr (R == RM)
                r = VB(vcvtmq_u64_f64(v));
            else if constexpr (R == RZ)
                r = VB(vcvtq_u64_f64(v));
            else
                r = VB(vcvtaq_u64_f64(v));
        }
    }
    if constexpr (SW) {
        pin(r);
        write_fpcr(op->i1);
    }
    stq(st, op->d, r);
    NEXT();
}

// Lanes from fixed point; p holds 2^-fbits as double bits (0 when fbits is 0)
template <typename T, bool S, bool SW>
HANDLER(h_fv_from_fixed) {
    uint8x16_t a = ldq(st, op->a);
    if constexpr (SW) {
        write_fpcr(op->i0);
        pin(a);
    }
    uint8x16_t r;
    if constexpr (sizeof(T) == 4) {
        float32x4_t v = S ? vcvtq_f32_s32(vreinterpretq_s32_u8(a)) : vcvtq_f32_u32(vreinterpretq_u32_u8(a));
        if (op->p)
            v = vmulq_n_f32(v, static_cast<float>(f64(op->p)));
        r = VB(v);
    } else {
        float64x2_t v = S ? vcvtq_f64_s64(vreinterpretq_s64_u8(a)) : vcvtq_f64_u64(vreinterpretq_u64_u8(a));
        if (op->p)
            v = vmulq_n_f64(v, f64(op->p));
        r = VB(v);
    }
    if constexpr (SW) {
        pin(r);
        write_fpcr(op->i1);
    }
    stq(st, op->d, r);
    NEXT();
}

// --- compile

namespace {

// FPCR an op wants: the block's, or the ASIMD standard value when it isn't FPCR controlled
u32 vector_fpcr(const Ctx &c, IR::Inst *inst, std::size_t fc_arg) {
    const bool controlled = inst->GetArg(fc_arg).GetU1();
    return controlled || c.ignore_standard_fpcr ? c.fpcr : c.fpcr_std;
}

void set_fpcr_fields(Op &o, const Ctx &c, u32 want) {
    o.i0 = want;
    o.i1 = c.fpcr;
}

double pow2(int n) {
    return std::ldexp(1.0, n);
}

template <typename T>
Handler round_scalar(u32 rounding, bool exact) {
    if (exact)
        return &h_frint<T, RN, true>;
    switch (rounding) {
    case RN: return &h_frint<T, RN, false>;
    case RP: return &h_frint<T, RP, false>;
    case RM: return &h_frint<T, RM, false>;
    case RZ: return &h_frint<T, RZ, false>;
    case RA: return &h_frint<T, RA, false>;
    default: return nullptr;
    }
}

template <typename T, bool SW>
Handler round_vector(u32 rounding, bool exact) {
    if (exact)
        return &h_fv_round<T, RN, true, SW>;
    switch (rounding) {
    case RN: return &h_fv_round<T, RN, false, SW>;
    case RP: return &h_fv_round<T, RP, false, SW>;
    case RM: return &h_fv_round<T, RM, false, SW>;
    case RZ: return &h_fv_round<T, RZ, false, SW>;
    case RA: return &h_fv_round<T, RA, false, SW>;
    default: return nullptr;
    }
}

template <int SRC, int DST, bool S, bool SCALED>
Handler to_fixed_scalar(u32 rounding) {
    switch (rounding) {
    case RN: return &h_to_fixed<SRC, DST, S, RN, SCALED>;
    case RP: return &h_to_fixed<SRC, DST, S, RP, SCALED>;
    case RM: return &h_to_fixed<SRC, DST, S, RM, SCALED>;
    case RZ: return &h_to_fixed<SRC, DST, S, RZ, SCALED>;
    case RA: return &h_to_fixed<SRC, DST, S, RA, SCALED>;
    default: return nullptr;
    }
}

template <typename T, bool S, bool SW>
Handler to_fixed_vector(u32 rounding) {
    switch (rounding) {
    case RN: return &h_fv_to_fixed<T, S, RN, SW>;
    case RP: return &h_fv_to_fixed<T, S, RP, SW>;
    case RM: return &h_fv_to_fixed<T, S, RM, SW>;
    case RZ: return &h_fv_to_fixed<T, S, RZ, SW>;
    case RA: return &h_fv_to_fixed<T, S, RA, SW>;
    default: return nullptr;
    }
}

template <int SRC, int DST, bool S>
bool compile_to_fixed(Ctx &c, IR::Inst *inst) {
    const u32 fbits = inst->GetArg(1).GetU8();
    const u32 rounding = inst->GetArg(2).GetU8();
    const Handler fn = fbits ? to_fixed_scalar<SRC, DST, S, true>(rounding) : to_fixed_scalar<SRC, DST, S, false>(rounding);
    if (!fn)
        return false;
    const u16 a = c.src(inst->GetArg(0));
    const u16 d = c.dst(inst);
    Op &o = c.emit(fn);
    o.d = d;
    o.a = a;
    o.p = b64(pow2(static_cast<int>(fbits)));
    return true;
}

template <int SRC, int DST, bool S>
bool compile_from_fixed(Ctx &c, IR::Inst *inst) {
    const u32 fbits = inst->GetArg(1).GetU8();
    const u32 rounding = inst->GetArg(2).GetU8();
    if (rounding > RZ)
        return false;
    const u32 want = (c.fpcr & ~RMODE_MASK) | (rounding << RMODE_SHIFT);
    const bool sw = want != c.fpcr;
    Handler fn;
    if (fbits)
        fn = sw ? &h_from_fixed<SRC, DST, S, true, true> : &h_from_fixed<SRC, DST, S, true, false>;
    else
        fn = sw ? &h_from_fixed<SRC, DST, S, false, true> : &h_from_fixed<SRC, DST, S, false, false>;
    const u16 a = c.src(inst->GetArg(0));
    const u16 d = c.dst(inst);
    Op &o = c.emit(fn);
    o.d = d;
    o.a = a;
    o.p = b64(pow2(-static_cast<int>(fbits)));
    set_fpcr_fields(o, c, want);
    return true;
}

// d = f(a [, b]) with the FPCR of a vector op
void vector_op(Ctx &c, IR::Inst *inst, int operands, std::size_t fc_arg, Handler plain, Handler switched) {
    const u32 want = vector_fpcr(c, inst, fc_arg);
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = operands >= 2 ? c.src(inst->GetArg(1)) : 0;
    const u16 cc = operands >= 3 ? c.src(inst->GetArg(2)) : 0;
    const u16 d = c.dst(inst);
    Op &o = c.emit(want == c.fpcr ? plain : switched);
    o.d = d;
    o.a = a;
    o.b = b;
    o.c = cc;
    set_fpcr_fields(o, c, want);
}

template <typename T, bool S>
void compile_vector_to_fixed(Ctx &c, IR::Inst *inst, bool &ok) {
    const u32 fbits = inst->GetArg(1).GetU8();
    const u32 rounding = inst->GetArg(2).GetU8();
    const u32 want = vector_fpcr(c, inst, 3);
    const bool sw = want != c.fpcr;
    const Handler fn = sw ? to_fixed_vector<T, S, true>(rounding) : to_fixed_vector<T, S, false>(rounding);
    if (!fn) {
        ok = false;
        return;
    }
    const u16 a = c.src(inst->GetArg(0));
    const u16 d = c.dst(inst);
    Op &o = c.emit(fn);
    o.d = d;
    o.a = a;
    o.p = fbits ? b64(pow2(static_cast<int>(fbits))) : 0;
    set_fpcr_fields(o, c, want);
}

template <typename T, bool S>
void compile_vector_from_fixed(Ctx &c, IR::Inst *inst) {
    const u32 fbits = inst->GetArg(1).GetU8();
    const u32 want = vector_fpcr(c, inst, 3);
    const bool sw = want != c.fpcr;
    const u16 a = c.src(inst->GetArg(0));
    const u16 d = c.dst(inst);
    Op &o = c.emit(sw ? &h_fv_from_fixed<T, S, true> : &h_fv_from_fixed<T, S, false>);
    o.d = d;
    o.a = a;
    o.p = fbits ? b64(pow2(-static_cast<int>(fbits))) : 0;
    set_fpcr_fields(o, c, want);
}

template <typename T>
bool compile_vector_round(Ctx &c, IR::Inst *inst) {
    const u32 rounding = inst->GetArg(1).GetU8();
    const bool exact = inst->GetArg(2).GetU1();
    u32 want = vector_fpcr(c, inst, 3);
    // FRINTX rounds with the FPCR mode, which has to be the one asked for
    if (exact && rounding <= RZ)
        want = (want & ~RMODE_MASK) | (rounding << RMODE_SHIFT);
    const bool sw = want != c.fpcr;
    const Handler fn = sw ? round_vector<T, true>(rounding, exact) : round_vector<T, false>(rounding, exact);
    if (!fn)
        return false;
    const u16 a = c.src(inst->GetArg(0));
    const u16 d = c.dst(inst);
    Op &o = c.emit(fn);
    o.d = d;
    o.a = a;
    set_fpcr_fields(o, c, want);
    return true;
}

} // namespace

bool compile_fp(Ctx &c, IR::Inst *inst) {
    switch (inst->GetOpcode()) {
    // Scalar arithmetic
    case O::FPAdd32: c.op2(inst, &h_fp2<float, 0>); return true;
    case O::FPAdd64: c.op2(inst, &h_fp2<double, 0>); return true;
    case O::FPSub32: c.op2(inst, &h_fp2<float, 1>); return true;
    case O::FPSub64: c.op2(inst, &h_fp2<double, 1>); return true;
    case O::FPMul32: c.op2(inst, &h_fp2<float, 2>); return true;
    case O::FPMul64: c.op2(inst, &h_fp2<double, 2>); return true;
    case O::FPDiv32: c.op2(inst, &h_fp2<float, 3>); return true;
    case O::FPDiv64: c.op2(inst, &h_fp2<double, 3>); return true;
    case O::FPMaxNumeric32: c.op2(inst, &h_fp2<float, 4>); return true;
    case O::FPMaxNumeric64: c.op2(inst, &h_fp2<double, 4>); return true;
    case O::FPMinNumeric32: c.op2(inst, &h_fp2<float, 5>); return true;
    case O::FPMinNumeric64: c.op2(inst, &h_fp2<double, 5>); return true;
    case O::FPMulAdd32: c.op3(inst, &h_fma<float, false>); return true;
    case O::FPMulAdd64: c.op3(inst, &h_fma<double, false>); return true;
    case O::FPMulSub32: c.op3(inst, &h_fma<float, true>); return true;
    case O::FPMulSub64: c.op3(inst, &h_fma<double, true>); return true;
    case O::FPSqrt32: c.op1(inst, &h_fsqrt<float>); return true;
    case O::FPSqrt64: c.op1(inst, &h_fsqrt<double>); return true;
    case O::FPAbs32: c.op1(inst, &h_fsign<float, false>); return true;
    case O::FPAbs64: c.op1(inst, &h_fsign<double, false>); return true;
    case O::FPNeg32: c.op1(inst, &h_fsign<float, true>); return true;
    case O::FPNeg64: c.op1(inst, &h_fsign<double, true>); return true;
    case O::FPCompare32:
        c.op2(inst, inst->GetArg(2).GetU1() ? &h_fcmp<float, true> : &h_fcmp<float, false>);
        return true;
    case O::FPCompare64:
        c.op2(inst, inst->GetArg(2).GetU1() ? &h_fcmp<double, true> : &h_fcmp<double, false>);
        return true;
    case O::FPRoundInt32:
    case O::FPRoundInt64: {
        const u32 rounding = inst->GetArg(1).GetU8();
        const bool exact = inst->GetArg(2).GetU1();
        const Handler fn = inst->GetOpcode() == O::FPRoundInt32 ? round_scalar<float>(rounding, exact) : round_scalar<double>(rounding, exact);
        if (!fn)
            return false;
        c.op1(inst, fn);
        return true;
    }

    // Precision conversions (the rounding argument always matches the FPCR here)
    case O::FPSingleToDouble: c.op1(inst, &h_fcvt<0>); return true;
    case O::FPDoubleToSingle: c.op1(inst, &h_fcvt<1>); return true;
    case O::FPHalfToSingle: c.op1(inst, &h_fcvt<2>); return true;
    case O::FPHalfToDouble: c.op1(inst, &h_fcvt<3>); return true;
    case O::FPSingleToHalf: c.op1(inst, &h_fcvt<4>); return true;
    case O::FPDoubleToHalf: c.op1(inst, &h_fcvt<5>); return true;

    // To fixed point
    case O::FPHalfToFixedS16: return compile_to_fixed<16, 16, true>(c, inst);
    case O::FPHalfToFixedS32: return compile_to_fixed<16, 32, true>(c, inst);
    case O::FPHalfToFixedS64: return compile_to_fixed<16, 64, true>(c, inst);
    case O::FPHalfToFixedU16: return compile_to_fixed<16, 16, false>(c, inst);
    case O::FPHalfToFixedU32: return compile_to_fixed<16, 32, false>(c, inst);
    case O::FPHalfToFixedU64: return compile_to_fixed<16, 64, false>(c, inst);
    case O::FPSingleToFixedS16: return compile_to_fixed<32, 16, true>(c, inst);
    case O::FPSingleToFixedS32: return compile_to_fixed<32, 32, true>(c, inst);
    case O::FPSingleToFixedS64: return compile_to_fixed<32, 64, true>(c, inst);
    case O::FPSingleToFixedU16: return compile_to_fixed<32, 16, false>(c, inst);
    case O::FPSingleToFixedU32: return compile_to_fixed<32, 32, false>(c, inst);
    case O::FPSingleToFixedU64: return compile_to_fixed<32, 64, false>(c, inst);
    case O::FPDoubleToFixedS16: return compile_to_fixed<64, 16, true>(c, inst);
    case O::FPDoubleToFixedS32: return compile_to_fixed<64, 32, true>(c, inst);
    case O::FPDoubleToFixedS64: return compile_to_fixed<64, 64, true>(c, inst);
    case O::FPDoubleToFixedU16: return compile_to_fixed<64, 16, false>(c, inst);
    case O::FPDoubleToFixedU32: return compile_to_fixed<64, 32, false>(c, inst);
    case O::FPDoubleToFixedU64: return compile_to_fixed<64, 64, false>(c, inst);

    // From fixed point
    case O::FPFixedS16ToSingle: return compile_from_fixed<16, 32, true>(c, inst);
    case O::FPFixedU16ToSingle: return compile_from_fixed<16, 32, false>(c, inst);
    case O::FPFixedS16ToDouble: return compile_from_fixed<16, 64, true>(c, inst);
    case O::FPFixedU16ToDouble: return compile_from_fixed<16, 64, false>(c, inst);
    case O::FPFixedS32ToSingle: return compile_from_fixed<32, 32, true>(c, inst);
    case O::FPFixedU32ToSingle: return compile_from_fixed<32, 32, false>(c, inst);
    case O::FPFixedS32ToDouble: return compile_from_fixed<32, 64, true>(c, inst);
    case O::FPFixedU32ToDouble: return compile_from_fixed<32, 64, false>(c, inst);
    case O::FPFixedS64ToSingle: return compile_from_fixed<64, 32, true>(c, inst);
    case O::FPFixedU64ToSingle: return compile_from_fixed<64, 32, false>(c, inst);
    case O::FPFixedS64ToDouble: return compile_from_fixed<64, 64, true>(c, inst);
    case O::FPFixedU64ToDouble: return compile_from_fixed<64, 64, false>(c, inst);

    // Vector
    case O::FPVectorAbs16: c.op1(inst, &h_fv_sign16<false>); return true;
    case O::FPVectorAbs32: c.op1(inst, &h_fv_sign32<false>); return true;
    case O::FPVectorAbs64: c.op1(inst, &h_fv_sign64<false>); return true;
    case O::FPVectorNeg16: c.op1(inst, &h_fv_sign16<true>); return true;
    case O::FPVectorNeg32: c.op1(inst, &h_fv_sign32<true>); return true;
    case O::FPVectorNeg64: c.op1(inst, &h_fv_sign64<true>); return true;
#define CASE_FV1(OPC, expr, fc) \
    case O::OPC:                \
        vector_op(c, inst, 1, fc, &h_##OPC<false>, &h_##OPC<true>); \
        return true;
#define CASE_FV2(OPC, expr, fc) \
    case O::OPC:                \
        vector_op(c, inst, 2, fc, &h_##OPC<false>, &h_##OPC<true>); \
        return true;
        FV1_OPS(CASE_FV1)
        FV2_OPS(CASE_FV2)
#undef CASE_FV1
#undef CASE_FV2
    case O::FPVectorMulAdd32:
        vector_op(c, inst, 3, 3, &h_fv_fma<float, false>, &h_fv_fma<float, true>);
        return true;
    case O::FPVectorMulAdd64:
        vector_op(c, inst, 3, 3, &h_fv_fma<double, false>, &h_fv_fma<double, true>);
        return true;
    case O::FPVectorRoundInt32:
        return compile_vector_round<float>(c, inst);
    case O::FPVectorRoundInt64:
        return compile_vector_round<double>(c, inst);
    case O::FPVectorToSignedFixed32:
    case O::FPVectorToSignedFixed64:
    case O::FPVectorToUnsignedFixed32:
    case O::FPVectorToUnsignedFixed64: {
        bool ok = true;
        switch (inst->GetOpcode()) {
        case O::FPVectorToSignedFixed32: compile_vector_to_fixed<float, true>(c, inst, ok); break;
        case O::FPVectorToSignedFixed64: compile_vector_to_fixed<double, true>(c, inst, ok); break;
        case O::FPVectorToUnsignedFixed32: compile_vector_to_fixed<float, false>(c, inst, ok); break;
        default: compile_vector_to_fixed<double, false>(c, inst, ok); break;
        }
        return ok;
    }
    case O::FPVectorFromSignedFixed32:
        compile_vector_from_fixed<float, true>(c, inst);
        return true;
    case O::FPVectorFromSignedFixed64:
        compile_vector_from_fixed<double, true>(c, inst);
        return true;
    case O::FPVectorFromUnsignedFixed32:
        compile_vector_from_fixed<float, false>(c, inst);
        return true;
    case O::FPVectorFromUnsignedFixed64:
        compile_vector_from_fixed<double, false>(c, inst);
        return true;
    default:
        return false;
    }
}

} // namespace interp

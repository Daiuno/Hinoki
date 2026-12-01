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

// Integer vector (NEON) ops. Host saturating instructions set the host FPSR.QC, which is the guest's
// while guest code runs, exactly like Dynarmic's arm64 backend.

#include "interp_compile.h"

#include <type_traits>

namespace interp {

using O = IR::Opcode;

namespace {

// --- reinterpretation between the 128-bit value and NEON types

template <typename T>
inline T as(uint8x16_t v);
#define AS(T, suffix) \
    template <>       \
    inline T as<T>(uint8x16_t v) { return vreinterpretq_##suffix##_u8(v); }
template <>
inline uint8x16_t as<uint8x16_t>(uint8x16_t v) { return v; }
AS(int8x16_t, s8)
AS(uint16x8_t, u16)
AS(int16x8_t, s16)
AS(uint32x4_t, u32)
AS(int32x4_t, s32)
AS(uint64x2_t, u64)
AS(int64x2_t, s64)
AS(poly8x16_t, p8)
#undef AS

inline uint8x16_t B(uint8x16_t v) { return v; }
inline uint8x16_t B(int8x16_t v) { return vreinterpretq_u8_s8(v); }
inline uint8x16_t B(uint16x8_t v) { return vreinterpretq_u8_u16(v); }
inline uint8x16_t B(int16x8_t v) { return vreinterpretq_u8_s16(v); }
inline uint8x16_t B(uint32x4_t v) { return vreinterpretq_u8_u32(v); }
inline uint8x16_t B(int32x4_t v) { return vreinterpretq_u8_s32(v); }
inline uint8x16_t B(uint64x2_t v) { return vreinterpretq_u8_u64(v); }
inline uint8x16_t B(int64x2_t v) { return vreinterpretq_u8_s64(v); }
inline uint8x16_t B(poly8x16_t v) { return vreinterpretq_u8_p8(v); }
inline uint8x16_t B(poly16x8_t v) { return vreinterpretq_u8_p16(v); }

// 64-bit results zero the upper half
inline uint8x16_t L(uint8x8_t v) { return vcombine_u8(v, vdup_n_u8(0)); }
inline uint8x16_t L(int8x8_t v) { return L(vreinterpret_u8_s8(v)); }
inline uint8x16_t L(uint16x4_t v) { return L(vreinterpret_u8_u16(v)); }
inline uint8x16_t L(int16x4_t v) { return L(vreinterpret_u8_s16(v)); }
inline uint8x16_t L(uint32x2_t v) { return L(vreinterpret_u8_u32(v)); }
inline uint8x16_t L(int32x2_t v) { return L(vreinterpret_u8_s32(v)); }

template <typename T>
inline auto lo(T v) {
    if constexpr (std::is_same_v<T, uint8x16_t>)
        return vget_low_u8(v);
    else if constexpr (std::is_same_v<T, int8x16_t>)
        return vget_low_s8(v);
    else if constexpr (std::is_same_v<T, uint16x8_t>)
        return vget_low_u16(v);
    else if constexpr (std::is_same_v<T, int16x8_t>)
        return vget_low_s16(v);
    else if constexpr (std::is_same_v<T, uint32x4_t>)
        return vget_low_u32(v);
    else if constexpr (std::is_same_v<T, int32x4_t>)
        return vget_low_s32(v);
    else if constexpr (std::is_same_v<T, poly8x16_t>)
        return vget_low_p8(v);
    else
        static_assert(sizeof(T) == 0);
}

inline void set_qc() {
    write_fpsr(read_fpsr() | (1u << 27));
}

// --- ops without a single NEON instruction

inline uint8x16_t mul64(uint8x16_t a, uint8x16_t b) {
    const uint64x2_t x = as<uint64x2_t>(a);
    const uint64x2_t y = as<uint64x2_t>(b);
    const u64 r0 = vgetq_lane_u64(x, 0) * vgetq_lane_u64(y, 0);
    const u64 r1 = vgetq_lane_u64(x, 1) * vgetq_lane_u64(y, 1);
    return B(vcombine_u64(vdup_n_u64(r0), vdup_n_u64(r1)));
}

template <bool S>
inline uint8x16_t max64(uint8x16_t a, uint8x16_t b, bool want_max) {
    uint64x2_t gt;
    if constexpr (S)
        gt = vcgtq_s64(as<int64x2_t>(a), as<int64x2_t>(b));
    else
        gt = vcgtq_u64(as<uint64x2_t>(a), as<uint64x2_t>(b));
    return want_max ? B(vbslq_u64(gt, as<uint64x2_t>(a), as<uint64x2_t>(b))) : B(vbslq_u64(gt, as<uint64x2_t>(b), as<uint64x2_t>(a)));
}

inline uint8x16_t equal128(uint8x16_t a, uint8x16_t b) {
    const bool eq = vminvq_u8(vceqq_u8(a, b)) == 0xFF;
    return vdupq_n_u8(eq ? 0xFF : 0);
}

inline uint8x16_t sext64(uint8x16_t a) {
    const int64x1_t v = vget_low_s64(as<int64x2_t>(a));
    return B(vcombine_s64(v, vshr_n_s64(v, 63)));
}

inline uint8x16_t zext64(uint8x16_t a) {
    return B(vcombine_u64(vget_low_u64(as<uint64x2_t>(a)), vdup_n_u64(0)));
}

// Carry-less 64 x 64 -> 128 multiply of the low lanes
inline uint8x16_t pmull64(uint8x16_t a, uint8x16_t b) {
    const u64 x = vgetq_lane_u64(as<uint64x2_t>(a), 0);
    const u64 y = vgetq_lane_u64(as<uint64x2_t>(b), 0);
    u64 lo_part = 0;
    u64 hi_part = 0;
    for (int i = 0; i < 64; ++i) {
        if ((y >> i) & 1) {
            lo_part ^= x << i;
            if (i)
                hi_part ^= x >> (64 - i);
        }
    }
    return B(vcombine_u64(vdup_n_u64(lo_part), vdup_n_u64(hi_part)));
}

// SQSHLU by an immediate: negative lanes become 0, every clamped lane sets QC
template <typename I, typename U>
inline uint8x16_t sqshlu(uint8x16_t a, u32 n) {
    constexpr int lanes = 16 / sizeof(I);
    I in[lanes];
    U out[lanes];
    std::memcpy(in, &a, 16);
    bool sat = false;
    constexpr u32 bits = 8 * sizeof(I);
    for (int i = 0; i < lanes; ++i) {
        const I x = in[i];
        const U ux = static_cast<U>(x);
        if (x < 0) {
            out[i] = 0;
            sat = true;
        } else if (n != 0 && x != 0 && (n >= bits || (ux >> (bits - n)) != 0)) {
            out[i] = static_cast<U>(~U{ 0 });
            sat = true;
        } else {
            out[i] = n >= bits ? U{ 0 } : static_cast<U>(ux << n);
        }
    }
    if (sat)
        set_qc();
    uint8x16_t r;
    std::memcpy(&r, out, 16);
    return r;
}

const uint8x16_t IOTA = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
const uint8x16_t UPPER_FF = { 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };

} // namespace

// --- one vector in, one vector out

#define VEC1_OPS(X)                                                                  \
    X(VectorAbs8, int8x16_t, vabsq_s8(a))                                            \
    X(VectorAbs16, int16x8_t, vabsq_s16(a))                                          \
    X(VectorAbs32, int32x4_t, vabsq_s32(a))                                          \
    X(VectorAbs64, int64x2_t, vabsq_s64(a))                                          \
    X(VectorCountLeadingZeros8, uint8x16_t, vclzq_u8(a))                             \
    X(VectorCountLeadingZeros16, uint16x8_t, vclzq_u16(a))                           \
    X(VectorCountLeadingZeros32, uint32x4_t, vclzq_u32(a))                           \
    X(VectorNot, uint8x16_t, vmvnq_u8(a))                                            \
    X(VectorPairedAddSignedWiden8, int8x16_t, vpaddlq_s8(a))                         \
    X(VectorPairedAddSignedWiden16, int16x8_t, vpaddlq_s16(a))                       \
    X(VectorPairedAddSignedWiden32, int32x4_t, vpaddlq_s32(a))                       \
    X(VectorPairedAddUnsignedWiden8, uint8x16_t, vpaddlq_u8(a))                      \
    X(VectorPairedAddUnsignedWiden16, uint16x8_t, vpaddlq_u16(a))                    \
    X(VectorPairedAddUnsignedWiden32, uint32x4_t, vpaddlq_u32(a))                    \
    X(VectorPopulationCount, uint8x16_t, vcntq_u8(a))                                \
    X(VectorReverseElementsInHalfGroups8, uint8x16_t, vrev16q_u8(a))                 \
    X(VectorReverseElementsInWordGroups8, uint8x16_t, vrev32q_u8(a))                 \
    X(VectorReverseElementsInWordGroups16, uint16x8_t, vrev32q_u16(a))               \
    X(VectorReverseElementsInLongGroups8, uint8x16_t, vrev64q_u8(a))                 \
    X(VectorReverseElementsInLongGroups16, uint16x8_t, vrev64q_u16(a))               \
    X(VectorReverseElementsInLongGroups32, uint32x4_t, vrev64q_u32(a))               \
    X(VectorSignExtend8, int8x16_t, vmovl_s8(lo(a)))                                 \
    X(VectorSignExtend16, int16x8_t, vmovl_s16(lo(a)))                               \
    X(VectorSignExtend32, int32x4_t, vmovl_s32(lo(a)))                               \
    X(VectorSignExtend64, uint8x16_t, sext64(a))                                     \
    X(VectorZeroExtend8, uint8x16_t, vmovl_u8(lo(a)))                                \
    X(VectorZeroExtend16, uint16x8_t, vmovl_u16(lo(a)))                              \
    X(VectorZeroExtend32, uint32x4_t, vmovl_u32(lo(a)))                              \
    X(VectorZeroExtend64, uint8x16_t, zext64(a))                                     \
    X(VectorZeroUpper, uint8x16_t, zext64(a))                                        \
    X(VectorSignedSaturatedAbs8, int8x16_t, vqabsq_s8(a))                            \
    X(VectorSignedSaturatedAbs16, int16x8_t, vqabsq_s16(a))                          \
    X(VectorSignedSaturatedAbs32, int32x4_t, vqabsq_s32(a))                          \
    X(VectorSignedSaturatedAbs64, int64x2_t, vqabsq_s64(a))                          \
    X(VectorSignedSaturatedNeg8, int8x16_t, vqnegq_s8(a))                            \
    X(VectorSignedSaturatedNeg16, int16x8_t, vqnegq_s16(a))                          \
    X(VectorSignedSaturatedNeg32, int32x4_t, vqnegq_s32(a))                          \
    X(VectorSignedSaturatedNeg64, int64x2_t, vqnegq_s64(a))                          \
    X(VectorNarrow16, uint16x8_t, L(vmovn_u16(a)))                                   \
    X(VectorNarrow32, uint32x4_t, L(vmovn_u32(a)))                                   \
    X(VectorNarrow64, uint64x2_t, L(vmovn_u64(a)))                                   \
    X(VectorSignedSaturatedNarrowToSigned16, int16x8_t, L(vqmovn_s16(a)))            \
    X(VectorSignedSaturatedNarrowToSigned32, int32x4_t, L(vqmovn_s32(a)))            \
    X(VectorSignedSaturatedNarrowToSigned64, int64x2_t, L(vqmovn_s64(a)))            \
    X(VectorSignedSaturatedNarrowToUnsigned16, int16x8_t, L(vqmovun_s16(a)))         \
    X(VectorSignedSaturatedNarrowToUnsigned32, int32x4_t, L(vqmovun_s32(a)))         \
    X(VectorSignedSaturatedNarrowToUnsigned64, int64x2_t, L(vqmovun_s64(a)))         \
    X(VectorUnsignedSaturatedNarrow16, uint16x8_t, L(vqmovn_u16(a)))                 \
    X(VectorUnsignedSaturatedNarrow32, uint32x4_t, L(vqmovn_u32(a)))                 \
    X(VectorUnsignedSaturatedNarrow64, uint64x2_t, L(vqmovn_u64(a)))                 \
    X(VectorUnsignedRecipEstimate, uint32x4_t, vrecpeq_u32(a))                       \
    X(VectorUnsignedRecipSqrtEstimate, uint32x4_t, vrsqrteq_u32(a))

// --- two vectors in, one vector out

#define VEC2_OPS(X)                                                                                      \
    X(VectorAdd8, uint8x16_t, vaddq_u8(a, b))                                                            \
    X(VectorAdd16, uint16x8_t, vaddq_u16(a, b))                                                          \
    X(VectorAdd32, uint32x4_t, vaddq_u32(a, b))                                                          \
    X(VectorAdd64, uint64x2_t, vaddq_u64(a, b))                                                          \
    X(VectorSub8, uint8x16_t, vsubq_u8(a, b))                                                            \
    X(VectorSub16, uint16x8_t, vsubq_u16(a, b))                                                          \
    X(VectorSub32, uint32x4_t, vsubq_u32(a, b))                                                          \
    X(VectorSub64, uint64x2_t, vsubq_u64(a, b))                                                          \
    X(VectorAnd, uint8x16_t, vandq_u8(a, b))                                                             \
    X(VectorAndNot, uint8x16_t, vbicq_u8(a, b))                                                          \
    X(VectorEor, uint8x16_t, veorq_u8(a, b))                                                             \
    X(VectorOr, uint8x16_t, vorrq_u8(a, b))                                                              \
    X(VectorEqual8, uint8x16_t, vceqq_u8(a, b))                                                          \
    X(VectorEqual16, uint16x8_t, vceqq_u16(a, b))                                                        \
    X(VectorEqual32, uint32x4_t, vceqq_u32(a, b))                                                        \
    X(VectorEqual64, uint64x2_t, vceqq_u64(a, b))                                                        \
    X(VectorEqual128, uint8x16_t, equal128(a, b))                                                        \
    X(VectorGreaterS8, int8x16_t, vcgtq_s8(a, b))                                                        \
    X(VectorGreaterS16, int16x8_t, vcgtq_s16(a, b))                                                      \
    X(VectorGreaterS32, int32x4_t, vcgtq_s32(a, b))                                                      \
    X(VectorGreaterS64, int64x2_t, vcgtq_s64(a, b))                                                      \
    X(VectorHalvingAddS8, int8x16_t, vhaddq_s8(a, b))                                                    \
    X(VectorHalvingAddS16, int16x8_t, vhaddq_s16(a, b))                                                  \
    X(VectorHalvingAddS32, int32x4_t, vhaddq_s32(a, b))                                                  \
    X(VectorHalvingAddU8, uint8x16_t, vhaddq_u8(a, b))                                                   \
    X(VectorHalvingAddU16, uint16x8_t, vhaddq_u16(a, b))                                                 \
    X(VectorHalvingAddU32, uint32x4_t, vhaddq_u32(a, b))                                                 \
    X(VectorHalvingSubS8, int8x16_t, vhsubq_s8(a, b))                                                    \
    X(VectorHalvingSubS16, int16x8_t, vhsubq_s16(a, b))                                                  \
    X(VectorHalvingSubS32, int32x4_t, vhsubq_s32(a, b))                                                  \
    X(VectorHalvingSubU8, uint8x16_t, vhsubq_u8(a, b))                                                   \
    X(VectorHalvingSubU16, uint16x8_t, vhsubq_u16(a, b))                                                 \
    X(VectorHalvingSubU32, uint32x4_t, vhsubq_u32(a, b))                                                 \
    X(VectorRoundingHalvingAddS8, int8x16_t, vrhaddq_s8(a, b))                                           \
    X(VectorRoundingHalvingAddS16, int16x8_t, vrhaddq_s16(a, b))                                         \
    X(VectorRoundingHalvingAddS32, int32x4_t, vrhaddq_s32(a, b))                                         \
    X(VectorRoundingHalvingAddU8, uint8x16_t, vrhaddq_u8(a, b))                                          \
    X(VectorRoundingHalvingAddU16, uint16x8_t, vrhaddq_u16(a, b))                                        \
    X(VectorRoundingHalvingAddU32, uint32x4_t, vrhaddq_u32(a, b))                                        \
    X(VectorMaxS8, int8x16_t, vmaxq_s8(a, b))                                                            \
    X(VectorMaxS16, int16x8_t, vmaxq_s16(a, b))                                                          \
    X(VectorMaxS32, int32x4_t, vmaxq_s32(a, b))                                                          \
    X(VectorMaxS64, uint8x16_t, max64<true>(a, b, true))                                                 \
    X(VectorMaxU8, uint8x16_t, vmaxq_u8(a, b))                                                           \
    X(VectorMaxU16, uint16x8_t, vmaxq_u16(a, b))                                                         \
    X(VectorMaxU32, uint32x4_t, vmaxq_u32(a, b))                                                         \
    X(VectorMaxU64, uint8x16_t, max64<false>(a, b, true))                                                \
    X(VectorMinS8, int8x16_t, vminq_s8(a, b))                                                            \
    X(VectorMinS16, int16x8_t, vminq_s16(a, b))                                                          \
    X(VectorMinS32, int32x4_t, vminq_s32(a, b))                                                          \
    X(VectorMinS64, uint8x16_t, max64<true>(a, b, false))                                                \
    X(VectorMinU8, uint8x16_t, vminq_u8(a, b))                                                           \
    X(VectorMinU16, uint16x8_t, vminq_u16(a, b))                                                         \
    X(VectorMinU32, uint32x4_t, vminq_u32(a, b))                                                         \
    X(VectorMinU64, uint8x16_t, max64<false>(a, b, false))                                               \
    X(VectorMultiply8, uint8x16_t, vmulq_u8(a, b))                                                       \
    X(VectorMultiply16, uint16x8_t, vmulq_u16(a, b))                                                     \
    X(VectorMultiply32, uint32x4_t, vmulq_u32(a, b))                                                     \
    X(VectorMultiply64, uint8x16_t, mul64(a, b))                                                         \
    X(VectorMultiplySignedWiden8, int8x16_t, vmull_s8(lo(a), lo(b)))                                     \
    X(VectorMultiplySignedWiden16, int16x8_t, vmull_s16(lo(a), lo(b)))                                   \
    X(VectorMultiplySignedWiden32, int32x4_t, vmull_s32(lo(a), lo(b)))                                   \
    X(VectorMultiplyUnsignedWiden8, uint8x16_t, vmull_u8(lo(a), lo(b)))                                  \
    X(VectorMultiplyUnsignedWiden16, uint16x8_t, vmull_u16(lo(a), lo(b)))                                \
    X(VectorMultiplyUnsignedWiden32, uint32x4_t, vmull_u32(lo(a), lo(b)))                                \
    X(VectorPairedAddLower8, uint8x16_t, L(vpadd_u8(lo(a), lo(b))))                                      \
    X(VectorPairedAddLower16, uint16x8_t, L(vpadd_u16(lo(a), lo(b))))                                    \
    X(VectorPairedAddLower32, uint32x4_t, L(vpadd_u32(lo(a), lo(b))))                                    \
    X(VectorPolynomialMultiply8, poly8x16_t, vmulq_p8(a, b))                                             \
    X(VectorPolynomialMultiplyLong8, poly8x16_t, vmull_p8(lo(a), lo(b)))                                 \
    X(VectorPolynomialMultiplyLong64, uint8x16_t, pmull64(a, b))                                         \
    X(VectorRoundingShiftLeftS8, int8x16_t, vrshlq_s8(a, b))                                             \
    X(VectorRoundingShiftLeftS16, int16x8_t, vrshlq_s16(a, b))                                           \
    X(VectorRoundingShiftLeftS32, int32x4_t, vrshlq_s32(a, b))                                           \
    X(VectorRoundingShiftLeftS64, int64x2_t, vrshlq_s64(a, b))                                           \
    X(VectorRoundingShiftLeftU8, uint8x16_t, vrshlq_u8(a, vreinterpretq_s8_u8(b)))                       \
    X(VectorRoundingShiftLeftU16, uint16x8_t, vrshlq_u16(a, vreinterpretq_s16_u16(b)))                   \
    X(VectorRoundingShiftLeftU32, uint32x4_t, vrshlq_u32(a, vreinterpretq_s32_u32(b)))                   \
    X(VectorRoundingShiftLeftU64, uint64x2_t, vrshlq_u64(a, vreinterpretq_s64_u64(b)))                   \
    X(VectorArithmeticVShift8, int8x16_t, vshlq_s8(a, b))                                                \
    X(VectorArithmeticVShift16, int16x8_t, vshlq_s16(a, b))                                              \
    X(VectorArithmeticVShift32, int32x4_t, vshlq_s32(a, b))                                              \
    X(VectorArithmeticVShift64, int64x2_t, vshlq_s64(a, b))                                              \
    X(VectorLogicalVShift8, uint8x16_t, vshlq_u8(a, vreinterpretq_s8_u8(b)))                             \
    X(VectorLogicalVShift16, uint16x8_t, vshlq_u16(a, vreinterpretq_s16_u16(b)))                         \
    X(VectorLogicalVShift32, uint32x4_t, vshlq_u32(a, vreinterpretq_s32_u32(b)))                         \
    X(VectorLogicalVShift64, uint64x2_t, vshlq_u64(a, vreinterpretq_s64_u64(b)))                         \
    X(VectorSignedAbsoluteDifference8, int8x16_t, vabdq_s8(a, b))                                        \
    X(VectorSignedAbsoluteDifference16, int16x8_t, vabdq_s16(a, b))                                      \
    X(VectorSignedAbsoluteDifference32, int32x4_t, vabdq_s32(a, b))                                      \
    X(VectorUnsignedAbsoluteDifference8, uint8x16_t, vabdq_u8(a, b))                                     \
    X(VectorUnsignedAbsoluteDifference16, uint16x8_t, vabdq_u16(a, b))                                   \
    X(VectorUnsignedAbsoluteDifference32, uint32x4_t, vabdq_u32(a, b))                                   \
    X(VectorSignedSaturatedAdd8, int8x16_t, vqaddq_s8(a, b))                                             \
    X(VectorSignedSaturatedAdd16, int16x8_t, vqaddq_s16(a, b))                                           \
    X(VectorSignedSaturatedAdd32, int32x4_t, vqaddq_s32(a, b))                                           \
    X(VectorSignedSaturatedAdd64, int64x2_t, vqaddq_s64(a, b))                                           \
    X(VectorSignedSaturatedSub8, int8x16_t, vqsubq_s8(a, b))                                             \
    X(VectorSignedSaturatedSub16, int16x8_t, vqsubq_s16(a, b))                                           \
    X(VectorSignedSaturatedSub32, int32x4_t, vqsubq_s32(a, b))                                           \
    X(VectorSignedSaturatedSub64, int64x2_t, vqsubq_s64(a, b))                                           \
    X(VectorUnsignedSaturatedAdd8, uint8x16_t, vqaddq_u8(a, b))                                          \
    X(VectorUnsignedSaturatedAdd16, uint16x8_t, vqaddq_u16(a, b))                                        \
    X(VectorUnsignedSaturatedAdd32, uint32x4_t, vqaddq_u32(a, b))                                        \
    X(VectorUnsignedSaturatedAdd64, uint64x2_t, vqaddq_u64(a, b))                                        \
    X(VectorUnsignedSaturatedSub8, uint8x16_t, vqsubq_u8(a, b))                                          \
    X(VectorUnsignedSaturatedSub16, uint16x8_t, vqsubq_u16(a, b))                                        \
    X(VectorUnsignedSaturatedSub32, uint32x4_t, vqsubq_u32(a, b))                                        \
    X(VectorUnsignedSaturatedSub64, uint64x2_t, vqsubq_u64(a, b))                                        \
    X(VectorSignedSaturatedDoublingMultiplyHigh16, int16x8_t, vqdmulhq_s16(a, b))                        \
    X(VectorSignedSaturatedDoublingMultiplyHigh32, int32x4_t, vqdmulhq_s32(a, b))                        \
    X(VectorSignedSaturatedDoublingMultiplyHighRounding16, int16x8_t, vqrdmulhq_s16(a, b))               \
    X(VectorSignedSaturatedDoublingMultiplyHighRounding32, int32x4_t, vqrdmulhq_s32(a, b))               \
    X(VectorSignedSaturatedDoublingMultiplyLong16, int16x8_t, vqdmull_s16(lo(a), lo(b)))                 \
    X(VectorSignedSaturatedDoublingMultiplyLong32, int32x4_t, vqdmull_s32(lo(a), lo(b)))                 \
    X(VectorSignedSaturatedShiftLeft8, int8x16_t, vqshlq_s8(a, b))                                       \
    X(VectorSignedSaturatedShiftLeft16, int16x8_t, vqshlq_s16(a, b))                                     \
    X(VectorSignedSaturatedShiftLeft32, int32x4_t, vqshlq_s32(a, b))                                     \
    X(VectorSignedSaturatedShiftLeft64, int64x2_t, vqshlq_s64(a, b))                                     \
    X(VectorUnsignedSaturatedShiftLeft8, uint8x16_t, vqshlq_u8(a, vreinterpretq_s8_u8(b)))               \
    X(VectorUnsignedSaturatedShiftLeft16, uint16x8_t, vqshlq_u16(a, vreinterpretq_s16_u16(b)))           \
    X(VectorUnsignedSaturatedShiftLeft32, uint32x4_t, vqshlq_u32(a, vreinterpretq_s32_u32(b)))           \
    X(VectorUnsignedSaturatedShiftLeft64, uint64x2_t, vqshlq_u64(a, vreinterpretq_s64_u64(b)))           \
    X(VectorDeinterleaveEven8, uint8x16_t, vuzp1q_u8(a, b))                                              \
    X(VectorDeinterleaveEven16, uint16x8_t, vuzp1q_u16(a, b))                                            \
    X(VectorDeinterleaveEven32, uint32x4_t, vuzp1q_u32(a, b))                                            \
    X(VectorDeinterleaveEven64, uint64x2_t, vuzp1q_u64(a, b))                                            \
    X(VectorDeinterleaveOdd8, uint8x16_t, vuzp2q_u8(a, b))                                               \
    X(VectorDeinterleaveOdd16, uint16x8_t, vuzp2q_u16(a, b))                                             \
    X(VectorDeinterleaveOdd32, uint32x4_t, vuzp2q_u32(a, b))                                             \
    X(VectorDeinterleaveOdd64, uint64x2_t, vuzp2q_u64(a, b))                                             \
    X(VectorDeinterleaveEvenLower8, uint8x16_t, L(vuzp1_u8(lo(a), lo(b))))                               \
    X(VectorDeinterleaveEvenLower16, uint16x8_t, L(vuzp1_u16(lo(a), lo(b))))                             \
    X(VectorDeinterleaveEvenLower32, uint32x4_t, L(vuzp1_u32(lo(a), lo(b))))                             \
    X(VectorDeinterleaveOddLower8, uint8x16_t, L(vuzp2_u8(lo(a), lo(b))))                                \
    X(VectorDeinterleaveOddLower16, uint16x8_t, L(vuzp2_u16(lo(a), lo(b))))                              \
    X(VectorDeinterleaveOddLower32, uint32x4_t, L(vuzp2_u32(lo(a), lo(b))))                              \
    X(VectorInterleaveLower8, uint8x16_t, vzip1q_u8(a, b))                                               \
    X(VectorInterleaveLower16, uint16x8_t, vzip1q_u16(a, b))                                             \
    X(VectorInterleaveLower32, uint32x4_t, vzip1q_u32(a, b))                                             \
    X(VectorInterleaveLower64, uint64x2_t, vzip1q_u64(a, b))                                             \
    X(VectorInterleaveUpper8, uint8x16_t, vzip2q_u8(a, b))                                               \
    X(VectorInterleaveUpper16, uint16x8_t, vzip2q_u16(a, b))                                             \
    X(VectorInterleaveUpper32, uint32x4_t, vzip2q_u32(a, b))                                             \
    X(VectorInterleaveUpper64, uint64x2_t, vzip2q_u64(a, b))

// --- one vector and an immediate (i0)

#define VEC_IMM_OPS(X)                                                                                    \
    X(VectorArithmeticShiftRight8, int8x16_t, vshlq_s8(a, vdupq_n_s8(-static_cast<s8>(n))))               \
    X(VectorArithmeticShiftRight16, int16x8_t, vshlq_s16(a, vdupq_n_s16(-static_cast<s16>(n))))           \
    X(VectorArithmeticShiftRight32, int32x4_t, vshlq_s32(a, vdupq_n_s32(-static_cast<s32>(n))))           \
    X(VectorArithmeticShiftRight64, int64x2_t, vshlq_s64(a, vdupq_n_s64(-static_cast<s64>(n))))           \
    X(VectorLogicalShiftLeft8, uint8x16_t, vshlq_u8(a, vdupq_n_s8(static_cast<s8>(n))))                   \
    X(VectorLogicalShiftLeft16, uint16x8_t, vshlq_u16(a, vdupq_n_s16(static_cast<s16>(n))))               \
    X(VectorLogicalShiftLeft32, uint32x4_t, vshlq_u32(a, vdupq_n_s32(static_cast<s32>(n))))               \
    X(VectorLogicalShiftLeft64, uint64x2_t, vshlq_u64(a, vdupq_n_s64(static_cast<s64>(n))))               \
    X(VectorLogicalShiftRight8, uint8x16_t, vshlq_u8(a, vdupq_n_s8(-static_cast<s8>(n))))                 \
    X(VectorLogicalShiftRight16, uint16x8_t, vshlq_u16(a, vdupq_n_s16(-static_cast<s16>(n))))             \
    X(VectorLogicalShiftRight32, uint32x4_t, vshlq_u32(a, vdupq_n_s32(-static_cast<s32>(n))))             \
    X(VectorLogicalShiftRight64, uint64x2_t, vshlq_u64(a, vdupq_n_s64(-static_cast<s64>(n))))             \
    X(VectorSignedSaturatedShiftLeftUnsigned8, uint8x16_t, (sqshlu<s8, u8>(a, n)))                        \
    X(VectorSignedSaturatedShiftLeftUnsigned16, uint8x16_t, (sqshlu<s16, u16>(a, n)))                     \
    X(VectorSignedSaturatedShiftLeftUnsigned32, uint8x16_t, (sqshlu<s32, u32>(a, n)))                     \
    X(VectorSignedSaturatedShiftLeftUnsigned64, uint8x16_t, (sqshlu<s64, u64>(a, n)))

#define DEF1(OPC, T, expr)                \
    HANDLER(h_##OPC) {                    \
        const T a = as<T>(ldq(st, op->a)); \
        stq(st, op->d, B(expr));          \
        NEXT();                           \
    }
#define DEF2(OPC, T, expr)                \
    HANDLER(h_##OPC) {                    \
        const T a = as<T>(ldq(st, op->a)); \
        const T b = as<T>(ldq(st, op->b)); \
        stq(st, op->d, B(expr));          \
        NEXT();                           \
    }
#define DEF_IMM(OPC, T, expr)             \
    HANDLER(h_##OPC) {                    \
        const T a = as<T>(ldq(st, op->a)); \
        const u32 n = op->i0;             \
        stq(st, op->d, B(expr));          \
        NEXT();                           \
    }

VEC1_OPS(DEF1)
VEC2_OPS(DEF2)
VEC_IMM_OPS(DEF_IMM)

#undef DEF1
#undef DEF2
#undef DEF_IMM

// --- lanes, broadcasts and permutes

template <typename T>
HANDLER(h_dup) {
    const T v = ld<T>(st, op->a);
    if constexpr (sizeof(T) == 1)
        stq(st, op->d, vdupq_n_u8(v));
    else if constexpr (sizeof(T) == 2)
        stq(st, op->d, B(vdupq_n_u16(v)));
    else if constexpr (sizeof(T) == 4)
        stq(st, op->d, B(vdupq_n_u32(v)));
    else
        stq(st, op->d, B(vdupq_n_u64(v)));
    NEXT();
}

// Lane read: a already points at the lane
template <typename T>
HANDLER(h_lane_get) {
    const T v = ld<T>(st, op->a);
    if constexpr (sizeof(T) == 8)
        sto<u64>(st, op->d, v);
    else
        sto<u32>(st, op->d, v);
    NEXT();
}

// d = a with the lane at byte i0 replaced by b
template <typename T>
HANDLER(h_lane_set) {
    const uint8x16_t v = ldq(st, op->a);
    const T x = ld<T>(st, op->b);
    stq(st, op->d, v);
    sto<T>(st, op->d + op->i0, x);
    NEXT();
}

HANDLER(h_zero_vector) {
    stq(st, op->d, vdupq_n_u8(0));
    NEXT();
}

// EXT: bytes i0.. of a:b
HANDLER(h_extract) {
    const uint8x16x2_t t = { { ldq(st, op->a), ldq(st, op->b) } };
    const uint8x16_t idx = vaddq_u8(IOTA, vdupq_n_u8(static_cast<u8>(op->i0)));
    stq(st, op->d, vqtbl2q_u8(t, idx));
    NEXT();
}

HANDLER(h_extract_lower) {
    const uint8x16_t t = vcombine_u8(vget_low_u8(ldq(st, op->a)), vget_low_u8(ldq(st, op->b)));
    const uint8x16_t idx = vorrq_u8(vaddq_u8(IOTA, vdupq_n_u8(static_cast<u8>(op->i0))), UPPER_FF);
    stq(st, op->d, vqtbl1q_u8(t, idx));
    NEXT();
}

template <typename T, bool PART>
HANDLER(h_transpose) {
    const uint8x16_t a = ldq(st, op->a);
    const uint8x16_t b = ldq(st, op->b);
    uint8x16_t r;
    if constexpr (sizeof(T) == 1)
        r = PART ? vtrn2q_u8(a, b) : vtrn1q_u8(a, b);
    else if constexpr (sizeof(T) == 2)
        r = B(PART ? vtrn2q_u16(as<uint16x8_t>(a), as<uint16x8_t>(b)) : vtrn1q_u16(as<uint16x8_t>(a), as<uint16x8_t>(b)));
    else if constexpr (sizeof(T) == 4)
        r = B(PART ? vtrn2q_u32(as<uint32x4_t>(a), as<uint32x4_t>(b)) : vtrn1q_u32(as<uint32x4_t>(a), as<uint32x4_t>(b)));
    else
        r = B(PART ? vtrn2q_u64(as<uint64x2_t>(a), as<uint64x2_t>(b)) : vtrn1q_u64(as<uint64x2_t>(a), as<uint64x2_t>(b)));
    stq(st, op->d, r);
    NEXT();
}

// Table of i0 entries at the locations packed in p; a: defaults, b: indices. Out of range takes the default.
HANDLER(h_tbl64) {
    const u64 defaults = ld<u64>(st, op->a);
    const u64 indices = ld<u64>(st, op->b);
    const u32 n = op->i0;
    uint8x16x2_t t = { { vdupq_n_u8(0), vdupq_n_u8(0) } };
    u64 entries[4] = {};
    for (u32 i = 0; i < n; ++i)
        entries[i] = ld<u64>(st, static_cast<u16>(op->p >> (16 * i)));
    std::memcpy(&t, entries, sizeof(entries));
    const uint8x16_t idx = vcombine_u8(vcreate_u8(indices), vdup_n_u8(0xFF));
    const uint8x16_t looked = vqtbl2q_u8(t, idx);
    const uint8x16_t in_range = vcltq_u8(idx, vdupq_n_u8(static_cast<u8>(8 * n)));
    const uint8x16_t r = vbslq_u8(in_range, looked, vcombine_u8(vcreate_u8(defaults), vdup_n_u8(0)));
    sto<u64>(st, op->d, vgetq_lane_u64(vreinterpretq_u64_u8(r), 0));
    NEXT();
}

HANDLER(h_tbl128) {
    const uint8x16_t defaults = ldq(st, op->a);
    const uint8x16_t idx = ldq(st, op->b);
    const u32 n = op->i0;
    uint8x16x4_t t = { { vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0) } };
    for (u32 i = 0; i < n; ++i)
        t.val[i] = ldq(st, static_cast<u16>(op->p >> (16 * i)));
    const uint8x16_t looked = vqtbl4q_u8(t, idx);
    const uint8x16_t in_range = vcltq_u8(idx, vdupq_n_u8(static_cast<u8>(16 * n)));
    stq(st, op->d, vbslq_u8(in_range, looked, defaults));
    NEXT();
}

template <typename T>
static void compile_broadcast(Ctx &c, IR::Inst *inst, bool element) {
    u16 a = c.src(inst->GetArg(0));
    if (element)
        a = static_cast<u16>(a + sizeof(T) * inst->GetArg(1).GetU8());
    const u16 d = c.dst(inst);
    Op &o = c.emit(&h_dup<T>);
    o.d = d;
    o.a = a;
}

template <typename T>
static void compile_get_element(Ctx &c, IR::Inst *inst) {
    const u16 a = static_cast<u16>(c.src(inst->GetArg(0)) + sizeof(T) * inst->GetArg(1).GetU8());
    const u16 d = c.dst(inst);
    Op &o = c.emit(&h_lane_get<T>);
    o.d = d;
    o.a = a;
}

template <typename T>
static void compile_set_element(Ctx &c, IR::Inst *inst) {
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = c.src(inst->GetArg(2));
    const u16 d = c.dst(inst);
    Op &o = c.emit(&h_lane_set<T>);
    o.d = d;
    o.a = a;
    o.b = b;
    o.i0 = static_cast<u32>(sizeof(T) * inst->GetArg(1).GetU8());
}

template <typename T>
static void compile_transpose(Ctx &c, IR::Inst *inst) {
    const bool part = inst->GetArg(2).GetU1();
    c.op2(inst, part ? &h_transpose<T, true> : &h_transpose<T, false>);
}

static void compile_table_lookup(Ctx &c, IR::Inst *inst, bool wide) {
    IR::Inst *table = inst->GetArg(1).GetInst();
    u64 p = 0;
    u32 n = 0;
    for (std::size_t i = 0; i < table->NumArgs() && n < 4; ++i) {
        const IR::Value entry = table->GetArg(i);
        if (entry.IsEmpty())
            break;
        p |= static_cast<u64>(c.src(entry)) << (16 * n);
        ++n;
    }
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = c.src(inst->GetArg(2));
    const u16 d = c.dst(inst);
    Op &o = c.emit(wide ? &h_tbl128 : &h_tbl64);
    o.d = d;
    o.a = a;
    o.b = b;
    o.i0 = n;
    o.p = p;
}

bool compile_vec(Ctx &c, IR::Inst *inst) {
    switch (inst->GetOpcode()) {
#define CASE1(OPC, T, expr)      \
    case O::OPC:                 \
        c.op1(inst, &h_##OPC);   \
        return true;
#define CASE2(OPC, T, expr)      \
    case O::OPC:                 \
        c.op2(inst, &h_##OPC);   \
        return true;
#define CASE_IMM(OPC, T, expr)     \
    case O::OPC:                   \
        c.op1_imm(inst, &h_##OPC); \
        return true;
        VEC1_OPS(CASE1)
        VEC2_OPS(CASE2)
        VEC_IMM_OPS(CASE_IMM)
#undef CASE1
#undef CASE2
#undef CASE_IMM

    case O::VectorBroadcast8:
        compile_broadcast<u8>(c, inst, false);
        return true;
    case O::VectorBroadcast16:
        compile_broadcast<u16>(c, inst, false);
        return true;
    case O::VectorBroadcast32:
        compile_broadcast<u32>(c, inst, false);
        return true;
    case O::VectorBroadcast64:
        compile_broadcast<u64>(c, inst, false);
        return true;
    case O::VectorBroadcastElement8:
        compile_broadcast<u8>(c, inst, true);
        return true;
    case O::VectorBroadcastElement16:
        compile_broadcast<u16>(c, inst, true);
        return true;
    case O::VectorBroadcastElement32:
        compile_broadcast<u32>(c, inst, true);
        return true;
    case O::VectorBroadcastElement64:
        compile_broadcast<u64>(c, inst, true);
        return true;
    case O::VectorGetElement8:
        compile_get_element<u8>(c, inst);
        return true;
    case O::VectorGetElement16:
        compile_get_element<u16>(c, inst);
        return true;
    case O::VectorGetElement32:
        compile_get_element<u32>(c, inst);
        return true;
    case O::VectorGetElement64:
        compile_get_element<u64>(c, inst);
        return true;
    case O::VectorSetElement8:
        compile_set_element<u8>(c, inst);
        return true;
    case O::VectorSetElement16:
        compile_set_element<u16>(c, inst);
        return true;
    case O::VectorSetElement32:
        compile_set_element<u32>(c, inst);
        return true;
    case O::VectorSetElement64:
        compile_set_element<u64>(c, inst);
        return true;
    case O::ZeroVector: {
        const u16 d = c.dst(inst);
        c.emit(&h_zero_vector).d = d;
        return true;
    }
    case O::VectorExtract:
    case O::VectorExtractLower: {
        const u16 a = c.src(inst->GetArg(0));
        const u16 b = c.src(inst->GetArg(1));
        const u16 d = c.dst(inst);
        Op &o = c.emit(inst->GetOpcode() == O::VectorExtract ? &h_extract : &h_extract_lower);
        o.d = d;
        o.a = a;
        o.b = b;
        o.i0 = inst->GetArg(2).GetU8() / 8;
        return true;
    }
    case O::VectorTranspose8:
        compile_transpose<u8>(c, inst);
        return true;
    case O::VectorTranspose16:
        compile_transpose<u16>(c, inst);
        return true;
    case O::VectorTranspose32:
        compile_transpose<u32>(c, inst);
        return true;
    case O::VectorTranspose64:
        compile_transpose<u64>(c, inst);
        return true;
    case O::VectorTableLookup64:
        compile_table_lookup(c, inst, false);
        return true;
    case O::VectorTableLookup128:
        compile_table_lookup(c, inst, true);
        return true;
    default:
        return false;
    }
}

} // namespace interp

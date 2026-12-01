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

// IR ops the other interpreter files do not lower. Semantics follow Dynarmic's ARM64 backend.
// Half-precision arithmetic goes through Dynarmic's software FP so it does not need FEAT_FP16.
// AES and SHA are software too: the crypto instructions are not baseline on every arm64 host.

#include "interp_compile.h"

#include <dynarmic/common/fp/fpcr.h>
#include <dynarmic/common/fp/fpsr.h>
#include <dynarmic/common/fp/op.h>
#include <dynarmic/common/fp/rounding_mode.h>

#include <limits>
#include <type_traits>

namespace interp {

using O = IR::Opcode;

namespace {

constexpr u32 QC_BIT = 1u << 27;

void set_qc() {
    write_fpsr(read_fpsr() | QC_BIT);
}

u32 ror32(u32 v, u32 n) {
    return (v >> n) | (v << (32u - n));
}

// --- integer ---

template <typename T>
HANDLER(h_copy_n) {
    sto<T>(st, op->d, ld<T>(st, op->a));
    NEXT();
}

HANDLER(h_msb) {
    sto<u32>(st, op->d, ld<u32>(st, op->a) >> 31);
    NEXT();
}

HANDLER(h_testbit) {
    const u32 bit = ld<u32>(st, op->b) & 63u;
    sto<u32>(st, op->d, static_cast<u32>((ld<u64>(st, op->a) >> bit) & 1u));
    NEXT();
}

HANDLER(h_pack2x64) {
    const u64 lo = ld<u64>(st, op->a);
    const u64 hi = ld<u64>(st, op->b);
    stq(st, op->d, vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi))));
    NEXT();
}

// ARM register shifts mask the count (31 or 63) in the instruction itself.
template <typename T, int KIND>
HANDLER(h_shift_masked) {
    constexpr u32 mask = sizeof(T) == 4 ? 31u : 63u;
    const T a = ld<T>(st, op->a);
    const u32 n = static_cast<u32>(ld<T>(st, op->b)) & mask;
    T r;
    if constexpr (KIND == 0) {
        r = a << n;
    } else if constexpr (KIND == 1) {
        r = a >> n;
    } else if constexpr (KIND == 2) {
        using S = std::make_signed_t<T>;
        r = static_cast<T>(static_cast<S>(a) >> n);
    } else if (n == 0) {
        r = a;
    } else {
        r = (a >> n) | (a << (mask + 1u - n));
    }
    sto<T>(st, op->d, r);
    NEXT();
}

template <bool SIGNED>
HANDLER(h_mulhi64) {
    const u64 a = ld<u64>(st, op->a);
    const u64 b = ld<u64>(st, op->b);
    u64 hi;
    if constexpr (SIGNED) {
        const __int128 p = static_cast<__int128>(static_cast<s64>(a)) * static_cast<s64>(b);
        hi = static_cast<u64>(static_cast<unsigned __int128>(p) >> 64);
    } else {
        const unsigned __int128 p = static_cast<unsigned __int128>(a) * b;
        hi = static_cast<u64>(p >> 64);
    }
    sto<u64>(st, op->d, hi);
    NEXT();
}

// SDIV/UDIV: a zero divisor yields 0. Signed min / -1 yields the dividend.
template <typename T, bool SIGNED>
HANDLER(h_div) {
    const T a = ld<T>(st, op->a);
    const T b = ld<T>(st, op->b);
    T r = 0;
    if (b != 0) {
        if constexpr (SIGNED) {
            using S = std::make_signed_t<T>;
            const S sa = static_cast<S>(a);
            const S sb = static_cast<S>(b);
            if (sa == std::numeric_limits<S>::min() && sb == S(-1))
                r = a;
            else
                r = static_cast<T>(sa / sb);
        } else {
            r = a / b;
        }
    }
    sto<T>(st, op->d, r);
    NEXT();
}

// EXTR: arg1 is the high half, arg0 the low half. lsb 0 returns arg0.
HANDLER(h_extr32) {
    const u32 lsb = op->i0 & 31u;
    const u64 pair = (static_cast<u64>(ld<u32>(st, op->b)) << 32) | ld<u32>(st, op->a);
    sto<u32>(st, op->d, static_cast<u32>(pair >> lsb));
    NEXT();
}

HANDLER(h_extr64) {
    const u32 lsb = op->i0 & 63u;
    const u64 lo = ld<u64>(st, op->a);
    const u64 hi = ld<u64>(st, op->b);
    const u64 r = lsb == 0 ? lo : (lo >> lsb) | (hi << (64u - lsb));
    sto<u64>(st, op->d, r);
    NEXT();
}

// Sign-extend one bit to the whole register: LSL so the bit is the sign, then ASR.
template <typename T>
HANDLER(h_replicate_bit) {
    constexpr u32 top = sizeof(T) == 4 ? 31u : 63u;
    u32 bit = op->i0;
    if (bit > top)
        bit = top;
    const T v = ld<T>(st, op->a);
    const T shifted = v << (top - bit);
    using S = std::make_signed_t<T>;
    sto<T>(st, op->d, static_cast<T>(static_cast<S>(shifted) >> top));
    NEXT();
}

template <typename T, bool SIGNED, bool WANT_MAX>
HANDLER(h_minmax) {
    const T a = ld<T>(st, op->a);
    const T b = ld<T>(st, op->b);
    bool take_a;
    if constexpr (SIGNED) {
        using S = std::make_signed_t<T>;
        take_a = WANT_MAX ? static_cast<S>(a) >= static_cast<S>(b) : static_cast<S>(a) <= static_cast<S>(b);
    } else {
        take_a = WANT_MAX ? a >= b : a <= b;
    }
    sto<T>(st, op->d, take_a ? a : b);
    NEXT();
}

template <typename S, typename W>
S sat_add(S a, S b, bool &sat) {
    const W s = static_cast<W>(a) + static_cast<W>(b);
    constexpr W lo = std::numeric_limits<S>::min();
    constexpr W hi = std::numeric_limits<S>::max();
    if (s > hi) {
        sat = true;
        return static_cast<S>(hi);
    }
    if (s < lo) {
        sat = true;
        return static_cast<S>(lo);
    }
    sat = false;
    return static_cast<S>(s);
}

template <typename S, typename W>
S sat_sub(S a, S b, bool &sat) {
    const W s = static_cast<W>(a) - static_cast<W>(b);
    constexpr W lo = std::numeric_limits<S>::min();
    constexpr W hi = std::numeric_limits<S>::max();
    if (s > hi) {
        sat = true;
        return static_cast<S>(hi);
    }
    if (s < lo) {
        sat = true;
        return static_cast<S>(lo);
    }
    sat = false;
    return static_cast<S>(s);
}

template <typename U>
U usat_add(U a, U b, bool &sat) {
    const U s = static_cast<U>(a + b);
    sat = s < a;
    return sat ? static_cast<U>(~U{ 0 }) : s;
}

template <typename U>
U usat_sub(U a, U b, bool &sat) {
    sat = a < b;
    return sat ? U{ 0 } : static_cast<U>(a - b);
}

// Narrow results are zero-extended into the slot so a later 32-bit read sees the same bits.
template <int BITS, bool SIGNED, bool SUB>
HANDLER(h_sat_bin) {
    bool sat = false;
    if constexpr (BITS == 8 && SIGNED) {
        const s8 r = SUB ? sat_sub<s8, s16>(static_cast<s8>(ld<u32>(st, op->a)), static_cast<s8>(ld<u32>(st, op->b)), sat)
                         : sat_add<s8, s16>(static_cast<s8>(ld<u32>(st, op->a)), static_cast<s8>(ld<u32>(st, op->b)), sat);
        sto<u32>(st, op->d, static_cast<u8>(r));
    } else if constexpr (BITS == 16 && SIGNED) {
        const s16 r = SUB ? sat_sub<s16, s32>(static_cast<s16>(ld<u32>(st, op->a)), static_cast<s16>(ld<u32>(st, op->b)), sat)
                          : sat_add<s16, s32>(static_cast<s16>(ld<u32>(st, op->a)), static_cast<s16>(ld<u32>(st, op->b)), sat);
        sto<u32>(st, op->d, static_cast<u16>(r));
    } else if constexpr (BITS == 32 && SIGNED) {
        const s32 r = SUB ? sat_sub<s32, s64>(static_cast<s32>(ld<u32>(st, op->a)), static_cast<s32>(ld<u32>(st, op->b)), sat)
                          : sat_add<s32, s64>(static_cast<s32>(ld<u32>(st, op->a)), static_cast<s32>(ld<u32>(st, op->b)), sat);
        sto<u32>(st, op->d, static_cast<u32>(r));
    } else if constexpr (BITS == 64 && SIGNED) {
        const s64 r = SUB ? sat_sub<s64, __int128>(static_cast<s64>(ld<u64>(st, op->a)), static_cast<s64>(ld<u64>(st, op->b)), sat)
                          : sat_add<s64, __int128>(static_cast<s64>(ld<u64>(st, op->a)), static_cast<s64>(ld<u64>(st, op->b)), sat);
        sto<u64>(st, op->d, static_cast<u64>(r));
    } else if constexpr (BITS == 8) {
        const u8 r = SUB ? usat_sub<u8>(static_cast<u8>(ld<u32>(st, op->a)), static_cast<u8>(ld<u32>(st, op->b)), sat)
                         : usat_add<u8>(static_cast<u8>(ld<u32>(st, op->a)), static_cast<u8>(ld<u32>(st, op->b)), sat);
        sto<u32>(st, op->d, r);
    } else if constexpr (BITS == 16) {
        const u16 r = SUB ? usat_sub<u16>(static_cast<u16>(ld<u32>(st, op->a)), static_cast<u16>(ld<u32>(st, op->b)), sat)
                          : usat_add<u16>(static_cast<u16>(ld<u32>(st, op->a)), static_cast<u16>(ld<u32>(st, op->b)), sat);
        sto<u32>(st, op->d, r);
    } else if constexpr (BITS == 32) {
        const u32 r = SUB ? usat_sub<u32>(ld<u32>(st, op->a), ld<u32>(st, op->b), sat)
                          : usat_add<u32>(ld<u32>(st, op->a), ld<u32>(st, op->b), sat);
        sto<u32>(st, op->d, r);
    } else {
        const u64 r = SUB ? usat_sub<u64>(ld<u64>(st, op->a), ld<u64>(st, op->b), sat)
                          : usat_add<u64>(ld<u64>(st, op->a), ld<u64>(st, op->b), sat);
        sto<u64>(st, op->d, r);
    }
    if (sat)
        set_qc();
    NEXT();
}

// SQDMULH. Doubling the product overflows only for the minimum times itself.
template <int BITS>
HANDLER(h_sqdmulh) {
    bool sat = false;
    if constexpr (BITS == 16) {
        const s32 p = static_cast<s32>(static_cast<s16>(ld<u32>(st, op->a))) * static_cast<s32>(static_cast<s16>(ld<u32>(st, op->b)));
        sat = p == 0x40000000;
        sto<u32>(st, op->d, sat ? 0x7fffu : static_cast<u16>(static_cast<u32>(p) >> 15));
    } else {
        const s64 p = static_cast<s64>(static_cast<s32>(ld<u32>(st, op->a))) * static_cast<s64>(static_cast<s32>(ld<u32>(st, op->b)));
        sat = p == (static_cast<s64>(1) << 62);
        sto<u32>(st, op->d, sat ? 0x7fffffffu : static_cast<u32>(static_cast<u64>(p) >> 31));
    }
    if (sat)
        set_qc();
    NEXT();
}

u32 crc_bytes(u32 crc, u64 data, int nbytes, u32 poly) {
    for (int i = 0; i < nbytes; ++i) {
        crc ^= static_cast<u32>(data & 0xffu);
        data >>= 8;
        for (int b = 0; b < 8; ++b) {
            const u32 mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (poly & mask);
        }
    }
    return crc;
}

template <u32 POLY>
HANDLER(h_crc64) {
    sto<u32>(st, op->d, crc_bytes(ld<u32>(st, op->a), ld<u64>(st, op->b), 8, POLY));
    NEXT();
}

// --- AES / SM4 / SHA ---

u8 aes_xtime(u8 a) {
    return static_cast<u8>(static_cast<u8>(a << 1) ^ ((a & 0x80u) ? 0x1bu : 0u));
}

u8 aes_gmul(u8 a, u8 b) {
    u8 r = 0;
    while (b) {
        if (b & 1u)
            r ^= a;
        a = aes_xtime(a);
        b = static_cast<u8>(b >> 1);
    }
    return r;
}

u8 aes_inv_byte(u8 a) {
    if (a == 0)
        return 0;
    u8 r = 1;
    u8 base = a;
    for (int e = 254; e; e >>= 1) {
        if (e & 1)
            r = aes_gmul(r, base);
        base = aes_gmul(base, base);
    }
    return r;
}

u8 aes_rotl(u8 b, int n) {
    return static_cast<u8>(static_cast<u8>(b << n) | static_cast<u8>(b >> (8 - n)));
}

struct AesBoxes {
    u8 s[256];
    u8 si[256];
};

const AesBoxes &aes_boxes() {
    static const AesBoxes boxes = [] {
        AesBoxes b{};
        for (int i = 0; i < 256; ++i) {
            const u8 v = aes_inv_byte(static_cast<u8>(i));
            b.s[i] = static_cast<u8>(v ^ aes_rotl(v, 1) ^ aes_rotl(v, 2) ^ aes_rotl(v, 3) ^ aes_rotl(v, 4) ^ 0x63u);
        }
        for (int i = 0; i < 256; ++i)
            b.si[b.s[i]] = static_cast<u8>(i);
        return b;
    }();
    return boxes;
}

void aes_shift(u8 s[16], bool inv) {
    u8 t[16];
    for (int row = 0; row < 4; ++row) {
        const int k = inv ? (4 - row) & 3 : row;
        for (int col = 0; col < 4; ++col)
            t[col * 4 + row] = s[((col + k) & 3) * 4 + row];
    }
    std::memcpy(s, t, 16);
}

void aes_mix(u8 s[16], bool inv) {
    for (int col = 0; col < 4; ++col) {
        u8 *p = s + col * 4;
        const u8 a = p[0];
        const u8 b = p[1];
        const u8 c = p[2];
        const u8 d = p[3];
        if (!inv) {
            p[0] = static_cast<u8>(aes_xtime(a) ^ static_cast<u8>(aes_xtime(b) ^ b) ^ c ^ d);
            p[1] = static_cast<u8>(a ^ aes_xtime(b) ^ static_cast<u8>(aes_xtime(c) ^ c) ^ d);
            p[2] = static_cast<u8>(a ^ b ^ aes_xtime(c) ^ static_cast<u8>(aes_xtime(d) ^ d));
            p[3] = static_cast<u8>(static_cast<u8>(aes_xtime(a) ^ a) ^ b ^ c ^ aes_xtime(d));
        } else {
            p[0] = static_cast<u8>(aes_gmul(a, 0x0e) ^ aes_gmul(b, 0x0b) ^ aes_gmul(c, 0x0d) ^ aes_gmul(d, 0x09));
            p[1] = static_cast<u8>(aes_gmul(a, 0x09) ^ aes_gmul(b, 0x0e) ^ aes_gmul(c, 0x0b) ^ aes_gmul(d, 0x0d));
            p[2] = static_cast<u8>(aes_gmul(a, 0x0d) ^ aes_gmul(b, 0x09) ^ aes_gmul(c, 0x0e) ^ aes_gmul(d, 0x0b));
            p[3] = static_cast<u8>(aes_gmul(a, 0x0b) ^ aes_gmul(b, 0x0d) ^ aes_gmul(c, 0x09) ^ aes_gmul(d, 0x0e));
        }
    }
}

// The round-key XOR is its own IR op. What remains is AESE/AESD against a zero key.
template <bool ENC>
HANDLER(h_aes_round) {
    const AesBoxes &boxes = aes_boxes();
    u8 s[16];
    const uint8x16_t in = ldq(st, op->a);
    std::memcpy(s, &in, 16);
    aes_shift(s, !ENC);
    for (u8 &byte : s)
        byte = ENC ? boxes.s[byte] : boxes.si[byte];
    uint8x16_t out;
    std::memcpy(&out, s, 16);
    stq(st, op->d, out);
    NEXT();
}

template <bool INV>
HANDLER(h_aes_mix) {
    u8 s[16];
    const uint8x16_t in = ldq(st, op->a);
    std::memcpy(s, &in, 16);
    aes_mix(s, INV);
    uint8x16_t out;
    std::memcpy(&out, s, 16);
    stq(st, op->d, out);
    NEXT();
}

// GM/T 0002 S-box. SM4 is an A64 opcode; the table is here so the IR op still runs.
constexpr u8 SM4_SBOX[256] = {
    0xD6, 0x90, 0xE9, 0xFE, 0xCC, 0xE1, 0x3D, 0xB7, 0x16, 0xB6, 0x14, 0xC2, 0x28, 0xFB, 0x2C, 0x05,
    0x2B, 0x67, 0x9A, 0x76, 0x2A, 0xBE, 0x04, 0xC3, 0xAA, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99,
    0x9C, 0x42, 0x50, 0xF4, 0x91, 0xEF, 0x98, 0x7A, 0x33, 0x54, 0x0B, 0x43, 0xED, 0xCF, 0xAC, 0x62,
    0xE4, 0xB3, 0x1C, 0xA9, 0xC9, 0x08, 0xE8, 0x95, 0x80, 0xDF, 0x94, 0xFA, 0x75, 0x8F, 0x3F, 0xA6,
    0x47, 0x07, 0xA7, 0xFC, 0xF3, 0x73, 0x17, 0xBA, 0x83, 0x59, 0x3C, 0x19, 0xE6, 0x85, 0x4F, 0xA8,
    0x68, 0x6B, 0x81, 0xB2, 0x71, 0x64, 0xDA, 0x8B, 0xF8, 0xEB, 0x0F, 0x4B, 0x70, 0x56, 0x9D, 0x35,
    0x1E, 0x24, 0x0E, 0x5E, 0x63, 0x58, 0xD1, 0xA2, 0x25, 0x22, 0x7C, 0x3B, 0x01, 0x21, 0x78, 0x87,
    0xD4, 0x00, 0x46, 0x57, 0x9F, 0xD3, 0x27, 0x52, 0x4C, 0x36, 0x02, 0xE7, 0xA0, 0xC4, 0xC8, 0x9E,
    0xEA, 0xBF, 0x8A, 0xD2, 0x40, 0xC7, 0x38, 0xB5, 0xA3, 0xF7, 0xF2, 0xCE, 0xF9, 0x61, 0x15, 0xA1,
    0xE0, 0xAE, 0x5D, 0xA4, 0x9B, 0x34, 0x1A, 0x55, 0xAD, 0x93, 0x32, 0x30, 0xF5, 0x8C, 0xB1, 0xE3,
    0x1D, 0xF6, 0xE2, 0x2E, 0x82, 0x66, 0xCA, 0x60, 0xC0, 0x29, 0x23, 0xAB, 0x0D, 0x53, 0x4E, 0x6F,
    0xD5, 0xDB, 0x37, 0x45, 0xDE, 0xFD, 0x8E, 0x2F, 0x03, 0xFF, 0x6A, 0x72, 0x6D, 0x6C, 0x5B, 0x51,
    0x8D, 0x1B, 0xAF, 0x92, 0xBB, 0xDD, 0xBC, 0x7F, 0x11, 0xD9, 0x5C, 0x41, 0x1F, 0x10, 0x5A, 0xD8,
    0x0A, 0xC1, 0x31, 0x88, 0xA5, 0xCD, 0x7B, 0xBD, 0x2D, 0x74, 0xD0, 0x12, 0xB8, 0xE5, 0xB4, 0xB0,
    0x89, 0x69, 0x97, 0x4A, 0x0C, 0x96, 0x77, 0x7E, 0x65, 0xB9, 0xF1, 0x09, 0xC5, 0x6E, 0xC6, 0x84,
    0x18, 0xF0, 0x7D, 0xEC, 0x3A, 0xDC, 0x4D, 0x20, 0x79, 0xEE, 0x5F, 0x3E, 0xD7, 0xCB, 0x39, 0x48,
};

HANDLER(h_sm4) {
    sto<u32>(st, op->d, SM4_SBOX[ld<u32>(st, op->a) & 0xffu]);
    NEXT();
}

void load_u32x4(const State *st, u16 off, u32 w[4]) {
    const uint8x16_t v = ldq(st, off);
    std::memcpy(w, &v, 16);
}

void store_u32x4(State *st, u16 off, const u32 w[4]) {
    uint8x16_t v;
    std::memcpy(&v, w, 16);
    stq(st, off, v);
}

u32 sha_sigma0_sched(u32 v) {
    return ror32(v, 7) ^ ror32(v, 18) ^ (v >> 3);
}

u32 sha_sigma1_sched(u32 v) {
    return ror32(v, 17) ^ ror32(v, 19) ^ (v >> 10);
}

u32 sha_choose(u32 x, u32 y, u32 z) {
    return ((y ^ z) & x) ^ z;
}

u32 sha_majority(u32 x, u32 y, u32 z) {
    return (x & y) | ((x | y) & z);
}

u32 sha_sum0(u32 x) {
    return ror32(x, 2) ^ ror32(x, 13) ^ ror32(x, 22);
}

u32 sha_sum1(u32 x) {
    return ror32(x, 6) ^ ror32(x, 11) ^ ror32(x, 25);
}

// SHA256SU0, matching Dynarmic's polyfill: sigma0 of EXT(x, y, 32), then add x.
HANDLER(h_sha_su0) {
    u32 x[4], y[4], r[4];
    load_u32x4(st, op->a, x);
    load_u32x4(st, op->b, y);
    const u32 t[4] = { x[1], x[2], x[3], y[0] };
    for (int i = 0; i < 4; ++i)
        r[i] = sha_sigma0_sched(t[i]) + x[i];
    store_u32x4(st, op->d, r);
    NEXT();
}

// SHA256SU1, matching Dynarmic's polyfill.
HANDLER(h_sha_su1) {
    u32 x[4], y[4], z[4];
    load_u32x4(st, op->a, x);
    load_u32x4(st, op->b, y);
    load_u32x4(st, op->c, z);
    const u32 t0[4] = { y[1], y[2], y[3], z[0] };
    const u32 rotated_z[4] = { z[2], z[3], z[0], z[1] };
    u32 tmp[4];
    for (int i = 0; i < 4; ++i)
        tmp[i] = sha_sigma1_sched(rotated_z[i]) + x[i] + t0[i];
    const u32 lower[4] = { tmp[0], tmp[1], 0, 0 };
    const u32 shx[4] = { x[2], x[3], x[0], x[1] };
    const u32 sht[4] = { t0[2], t0[3], t0[0], t0[1] };
    u32 upper[4];
    for (int i = 0; i < 4; ++i)
        upper[i] = sha_sigma1_sched(lower[i]) + shx[i] + sht[i];
    const u32 out[4] = { lower[0], lower[1], upper[0], upper[1] };
    store_u32x4(st, op->d, out);
    NEXT();
}

// Four rounds. part1 (SHA256H) returns the updated x; SHA256H2 returns y.
HANDLER(h_sha_hash) {
    u32 x[4], y[4], w[4];
    load_u32x4(st, op->a, x);
    load_u32x4(st, op->b, y);
    load_u32x4(st, op->c, w);
    for (int i = 0; i < 4; ++i) {
        const u32 t = y[3] + sha_sum1(y[0]) + sha_choose(y[0], y[1], y[2]) + w[i];
        const u32 new_x = t + sha_sum0(x[0]) + sha_majority(x[0], x[1], x[2]);
        const u32 new_y = t + x[3];
        const u32 ox0 = x[0], ox1 = x[1], ox2 = x[2];
        const u32 oy0 = y[0], oy1 = y[1], oy2 = y[2];
        x[0] = new_x;
        x[1] = ox0;
        x[2] = ox1;
        x[3] = ox2;
        y[0] = new_y;
        y[1] = oy0;
        y[2] = oy1;
        y[3] = oy2;
    }
    store_u32x4(st, op->d, op->i0 ? x : y);
    NEXT();
}

// --- vector ---

// i0 selects the pairwise op. Lower forms use the low 64 bits and zero the rest.
enum PairKind : u32 {
    PAIR_ADD8,
    PAIR_ADD16,
    PAIR_ADD32,
    PAIR_ADD64,
    PAIR_MAX_S8,
    PAIR_MAX_S16,
    PAIR_MAX_S32,
    PAIR_MAX_U8,
    PAIR_MAX_U16,
    PAIR_MAX_U32,
    PAIR_MIN_S8,
    PAIR_MIN_S16,
    PAIR_MIN_S32,
    PAIR_MIN_U8,
    PAIR_MIN_U16,
    PAIR_MIN_U32,
};

template <bool LOWER>
HANDLER(h_paired) {
    const uint8x16_t a = ldq(st, op->a);
    const uint8x16_t b = ldq(st, op->b);
    uint8x16_t r = vdupq_n_u8(0);
    switch (op->i0) {
    case PAIR_ADD8:
        if constexpr (LOWER)
            r = vcombine_u8(vpadd_u8(vget_low_u8(a), vget_low_u8(b)), vdup_n_u8(0));
        else
            r = vpaddq_u8(a, b);
        break;
    case PAIR_ADD16:
        if constexpr (LOWER)
            r = vreinterpretq_u8_u16(vcombine_u16(vpadd_u16(vget_low_u16(vreinterpretq_u16_u8(a)), vget_low_u16(vreinterpretq_u16_u8(b))), vdup_n_u16(0)));
        else
            r = vreinterpretq_u8_u16(vpaddq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        break;
    case PAIR_ADD32:
        if constexpr (LOWER)
            r = vreinterpretq_u8_u32(vcombine_u32(vpadd_u32(vget_low_u32(vreinterpretq_u32_u8(a)), vget_low_u32(vreinterpretq_u32_u8(b))), vdup_n_u32(0)));
        else
            r = vreinterpretq_u8_u32(vpaddq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        break;
    case PAIR_ADD64:
        r = vreinterpretq_u8_u64(vpaddq_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
        break;
    case PAIR_MAX_S8:
        if constexpr (LOWER)
            r = vreinterpretq_u8_s8(vcombine_s8(vpmax_s8(vget_low_s8(vreinterpretq_s8_u8(a)), vget_low_s8(vreinterpretq_s8_u8(b))), vdup_n_s8(0)));
        else
            r = vreinterpretq_u8_s8(vpmaxq_s8(vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b)));
        break;
    case PAIR_MAX_S16:
        if constexpr (LOWER)
            r = vreinterpretq_u8_s16(vcombine_s16(vpmax_s16(vget_low_s16(vreinterpretq_s16_u8(a)), vget_low_s16(vreinterpretq_s16_u8(b))), vdup_n_s16(0)));
        else
            r = vreinterpretq_u8_s16(vpmaxq_s16(vreinterpretq_s16_u8(a), vreinterpretq_s16_u8(b)));
        break;
    case PAIR_MAX_S32:
        if constexpr (LOWER)
            r = vreinterpretq_u8_s32(vcombine_s32(vpmax_s32(vget_low_s32(vreinterpretq_s32_u8(a)), vget_low_s32(vreinterpretq_s32_u8(b))), vdup_n_s32(0)));
        else
            r = vreinterpretq_u8_s32(vpmaxq_s32(vreinterpretq_s32_u8(a), vreinterpretq_s32_u8(b)));
        break;
    case PAIR_MAX_U8:
        if constexpr (LOWER)
            r = vcombine_u8(vpmax_u8(vget_low_u8(a), vget_low_u8(b)), vdup_n_u8(0));
        else
            r = vpmaxq_u8(a, b);
        break;
    case PAIR_MAX_U16:
        if constexpr (LOWER)
            r = vreinterpretq_u8_u16(vcombine_u16(vpmax_u16(vget_low_u16(vreinterpretq_u16_u8(a)), vget_low_u16(vreinterpretq_u16_u8(b))), vdup_n_u16(0)));
        else
            r = vreinterpretq_u8_u16(vpmaxq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        break;
    case PAIR_MAX_U32:
        if constexpr (LOWER)
            r = vreinterpretq_u8_u32(vcombine_u32(vpmax_u32(vget_low_u32(vreinterpretq_u32_u8(a)), vget_low_u32(vreinterpretq_u32_u8(b))), vdup_n_u32(0)));
        else
            r = vreinterpretq_u8_u32(vpmaxq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        break;
    case PAIR_MIN_S8:
        if constexpr (LOWER)
            r = vreinterpretq_u8_s8(vcombine_s8(vpmin_s8(vget_low_s8(vreinterpretq_s8_u8(a)), vget_low_s8(vreinterpretq_s8_u8(b))), vdup_n_s8(0)));
        else
            r = vreinterpretq_u8_s8(vpminq_s8(vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b)));
        break;
    case PAIR_MIN_S16:
        if constexpr (LOWER)
            r = vreinterpretq_u8_s16(vcombine_s16(vpmin_s16(vget_low_s16(vreinterpretq_s16_u8(a)), vget_low_s16(vreinterpretq_s16_u8(b))), vdup_n_s16(0)));
        else
            r = vreinterpretq_u8_s16(vpminq_s16(vreinterpretq_s16_u8(a), vreinterpretq_s16_u8(b)));
        break;
    case PAIR_MIN_S32:
        if constexpr (LOWER)
            r = vreinterpretq_u8_s32(vcombine_s32(vpmin_s32(vget_low_s32(vreinterpretq_s32_u8(a)), vget_low_s32(vreinterpretq_s32_u8(b))), vdup_n_s32(0)));
        else
            r = vreinterpretq_u8_s32(vpminq_s32(vreinterpretq_s32_u8(a), vreinterpretq_s32_u8(b)));
        break;
    case PAIR_MIN_U8:
        if constexpr (LOWER)
            r = vcombine_u8(vpmin_u8(vget_low_u8(a), vget_low_u8(b)), vdup_n_u8(0));
        else
            r = vpminq_u8(a, b);
        break;
    case PAIR_MIN_U16:
        if constexpr (LOWER)
            r = vreinterpretq_u8_u16(vcombine_u16(vpmin_u16(vget_low_u16(vreinterpretq_u16_u8(a)), vget_low_u16(vreinterpretq_u16_u8(b))), vdup_n_u16(0)));
        else
            r = vreinterpretq_u8_u16(vpminq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        break;
    case PAIR_MIN_U32:
        if constexpr (LOWER)
            r = vreinterpretq_u8_u32(vcombine_u32(vpmin_u32(vget_low_u32(vreinterpretq_u32_u8(a)), vget_low_u32(vreinterpretq_u32_u8(b))), vdup_n_u32(0)));
        else
            r = vreinterpretq_u8_u32(vpminq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        break;
    default:
        break;
    }
    stq(st, op->d, r);
    NEXT();
}

HANDLER(h_rbit) {
    stq(st, op->d, vrbitq_u8(ldq(st, op->a)));
    NEXT();
}

// ADDV into lane 0. 64-bit is ADDP of the two lanes. The rest of the register is zero.
HANDLER(h_reduce_add) {
    const uint8x16_t a = ldq(st, op->a);
    uint8x16_t r = vdupq_n_u8(0);
    switch (op->i0) {
    case 8:
        r = vsetq_lane_u8(vaddvq_u8(a), r, 0);
        break;
    case 16:
        r = vreinterpretq_u8_u16(vsetq_lane_u16(vaddvq_u16(vreinterpretq_u16_u8(a)), vreinterpretq_u16_u8(r), 0));
        break;
    case 32:
        r = vreinterpretq_u8_u32(vsetq_lane_u32(vaddvq_u32(vreinterpretq_u32_u8(a)), vreinterpretq_u32_u8(r), 0));
        break;
    default: {
        const uint64x2_t v = vreinterpretq_u64_u8(a);
        const u64 sum = vgetq_lane_u64(v, 0) + vgetq_lane_u64(v, 1);
        r = vreinterpretq_u8_u64(vsetq_lane_u64(sum, vdupq_n_u64(0), 0));
        break;
    }
    }
    stq(st, op->d, r);
    NEXT();
}

// EXT of the vector with itself. The immediate is a bit count, and vext's index has to be a constant.
uint8x16_t ext_self(uint8x16_t a, u32 bytes) {
    switch (bytes & 15u) {
    case 0: return a;
    case 1: return vextq_u8(a, a, 1);
    case 2: return vextq_u8(a, a, 2);
    case 3: return vextq_u8(a, a, 3);
    case 4: return vextq_u8(a, a, 4);
    case 5: return vextq_u8(a, a, 5);
    case 6: return vextq_u8(a, a, 6);
    case 7: return vextq_u8(a, a, 7);
    case 8: return vextq_u8(a, a, 8);
    case 9: return vextq_u8(a, a, 9);
    case 10: return vextq_u8(a, a, 10);
    case 11: return vextq_u8(a, a, 11);
    case 12: return vextq_u8(a, a, 12);
    case 13: return vextq_u8(a, a, 13);
    case 14: return vextq_u8(a, a, 14);
    default: return vextq_u8(a, a, 15);
    }
}

HANDLER(h_rotate_whole) {
    stq(st, op->d, ext_self(ldq(st, op->a), op->i0 / 8u));
    NEXT();
}

// Low 16 bits of each lane product, and the high 16, written to the two pseudos.
// d is GetLower, c is GetUpper (the sink when that half is unused).
HANDLER(h_mul_widen) {
    const uint8x16_t a = ldq(st, op->a);
    const uint8x16_t b = ldq(st, op->b);
    uint8x16_t lo = vdupq_n_u8(0);
    uint8x16_t hi = lo;
    switch (op->i0) {
    case 0: {
        const int16x8_t av = vreinterpretq_s16_u8(a);
        const int16x8_t bv = vreinterpretq_s16_u8(b);
        const int32x4_t p0 = vmull_s16(vget_low_s16(av), vget_low_s16(bv));
        const int32x4_t p1 = vmull_s16(vget_high_s16(av), vget_high_s16(bv));
        lo = vreinterpretq_u8_s16(vcombine_s16(vmovn_s32(p0), vmovn_s32(p1)));
        hi = vreinterpretq_u8_s16(vcombine_s16(vshrn_n_s32(p0, 16), vshrn_n_s32(p1, 16)));
        break;
    }
    case 1: {
        const int32x4_t av = vreinterpretq_s32_u8(a);
        const int32x4_t bv = vreinterpretq_s32_u8(b);
        const int64x2_t p0 = vmull_s32(vget_low_s32(av), vget_low_s32(bv));
        const int64x2_t p1 = vmull_s32(vget_high_s32(av), vget_high_s32(bv));
        lo = vreinterpretq_u8_s32(vcombine_s32(vmovn_s64(p0), vmovn_s64(p1)));
        hi = vreinterpretq_u8_s32(vcombine_s32(vshrn_n_s64(p0, 32), vshrn_n_s64(p1, 32)));
        break;
    }
    case 2: {
        const uint16x8_t av = vreinterpretq_u16_u8(a);
        const uint16x8_t bv = vreinterpretq_u16_u8(b);
        const uint32x4_t p0 = vmull_u16(vget_low_u16(av), vget_low_u16(bv));
        const uint32x4_t p1 = vmull_u16(vget_high_u16(av), vget_high_u16(bv));
        lo = vreinterpretq_u8_u16(vcombine_u16(vmovn_u32(p0), vmovn_u32(p1)));
        hi = vreinterpretq_u8_u16(vcombine_u16(vshrn_n_u32(p0, 16), vshrn_n_u32(p1, 16)));
        break;
    }
    default: {
        const uint32x4_t av = vreinterpretq_u32_u8(a);
        const uint32x4_t bv = vreinterpretq_u32_u8(b);
        const uint64x2_t p0 = vmull_u32(vget_low_u32(av), vget_low_u32(bv));
        const uint64x2_t p1 = vmull_u32(vget_high_u32(av), vget_high_u32(bv));
        lo = vreinterpretq_u8_u32(vcombine_u32(vmovn_u64(p0), vmovn_u64(p1)));
        hi = vreinterpretq_u8_u32(vcombine_u32(vshrn_n_u64(p0, 32), vshrn_n_u64(p1, 32)));
        break;
    }
    }
    stq(st, op->d, lo);
    stq(st, op->c, hi);
    NEXT();
}

// arg1 is the accumulator, arg0 the other operand. SUQADD / USQADD set FPSR.QC themselves.
HANDLER(h_sat_acc) {
    const uint8x16_t operand = ldq(st, op->a);
    const uint8x16_t accum = ldq(st, op->b);
    uint8x16_t r = accum;
    switch (op->i0) {
    case 0:
        r = vreinterpretq_u8_s8(vuqaddq_s8(vreinterpretq_s8_u8(accum), operand));
        break;
    case 1:
        r = vreinterpretq_u8_s16(vuqaddq_s16(vreinterpretq_s16_u8(accum), vreinterpretq_u16_u8(operand)));
        break;
    case 2:
        r = vreinterpretq_u8_s32(vuqaddq_s32(vreinterpretq_s32_u8(accum), vreinterpretq_u32_u8(operand)));
        break;
    case 3:
        r = vreinterpretq_u8_s64(vuqaddq_s64(vreinterpretq_s64_u8(accum), vreinterpretq_u64_u8(operand)));
        break;
    case 4:
        r = vsqaddq_u8(accum, vreinterpretq_s8_u8(operand));
        break;
    case 5:
        r = vreinterpretq_u8_u16(vsqaddq_u16(vreinterpretq_u16_u8(accum), vreinterpretq_s16_u8(operand)));
        break;
    case 6:
        r = vreinterpretq_u8_u32(vsqaddq_u32(vreinterpretq_u32_u8(accum), vreinterpretq_s32_u8(operand)));
        break;
    default:
        r = vreinterpretq_u8_u64(vsqaddq_u64(vreinterpretq_u64_u8(accum), vreinterpretq_s64_u8(operand)));
        break;
    }
    stq(st, op->d, r);
    NEXT();
}

template <typename T>
HANDLER(h_dup_lower) {
    const T v = ld<T>(st, op->a);
    uint8x16_t r;
    if constexpr (sizeof(T) == 1)
        r = vcombine_u8(vdup_n_u8(v), vdup_n_u8(0));
    else if constexpr (sizeof(T) == 2)
        r = vreinterpretq_u8_u16(vcombine_u16(vdup_n_u16(v), vdup_n_u16(0)));
    else
        r = vreinterpretq_u8_u32(vcombine_u32(vdup_n_u32(v), vdup_n_u32(0)));
    stq(st, op->d, r);
    NEXT();
}

// --- floating point ---

template <typename T>
T load_fp(const State *st, u16 off) {
    T v;
    std::memcpy(&v, reinterpret_cast<const u8 *>(st) + off, sizeof(T));
    return v;
}

template <typename T>
void store_fp(State *st, u16 off, T v) {
    std::memcpy(reinterpret_cast<u8 *>(st) + off, &v, sizeof(T));
}

template <typename T>
T fp_max(T x, T y) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("fmax %s0, %s1, %s2" : "=w"(r) : "w"(x), "w"(y));
    else
        asm("fmax %d0, %d1, %d2" : "=w"(r) : "w"(x), "w"(y));
    return r;
}

template <typename T>
T fp_min(T x, T y) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("fmin %s0, %s1, %s2" : "=w"(r) : "w"(x), "w"(y));
    else
        asm("fmin %d0, %d1, %d2" : "=w"(r) : "w"(x), "w"(y));
    return r;
}

template <typename T>
T fp_mulx(T x, T y) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("fmulx %s0, %s1, %s2" : "=w"(r) : "w"(x), "w"(y));
    else
        asm("fmulx %d0, %d1, %d2" : "=w"(r) : "w"(x), "w"(y));
    return r;
}

template <typename T>
T fp_recpe(T x) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("frecpe %s0, %s1" : "=w"(r) : "w"(x));
    else
        asm("frecpe %d0, %d1" : "=w"(r) : "w"(x));
    return r;
}

template <typename T>
T fp_recpx(T x) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("frecpx %s0, %s1" : "=w"(r) : "w"(x));
    else
        asm("frecpx %d0, %d1" : "=w"(r) : "w"(x));
    return r;
}

template <typename T>
T fp_recps(T x, T y) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("frecps %s0, %s1, %s2" : "=w"(r) : "w"(x), "w"(y));
    else
        asm("frecps %d0, %d1, %d2" : "=w"(r) : "w"(x), "w"(y));
    return r;
}

template <typename T>
T fp_rsqrte(T x) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("frsqrte %s0, %s1" : "=w"(r) : "w"(x));
    else
        asm("frsqrte %d0, %d1" : "=w"(r) : "w"(x));
    return r;
}

template <typename T>
T fp_rsqrts(T x, T y) {
    T r;
    if constexpr (sizeof(T) == 4)
        asm("frsqrts %s0, %s1, %s2" : "=w"(r) : "w"(x), "w"(y));
    else
        asm("frsqrts %d0, %d1, %d2" : "=w"(r) : "w"(x), "w"(y));
    return r;
}

// 0 max, 1 min, 2 mulx, 3 recpe, 4 recpx, 5 recps, 6 rsqrte, 7 rsqrts
template <typename T, int KIND>
HANDLER(h_fp_special) {
    const T a = load_fp<T>(st, op->a);
    T r;
    if constexpr (KIND == 0)
        r = fp_max(a, load_fp<T>(st, op->b));
    else if constexpr (KIND == 1)
        r = fp_min(a, load_fp<T>(st, op->b));
    else if constexpr (KIND == 2)
        r = fp_mulx(a, load_fp<T>(st, op->b));
    else if constexpr (KIND == 3)
        r = fp_recpe(a);
    else if constexpr (KIND == 4)
        r = fp_recpx(a);
    else if constexpr (KIND == 5)
        r = fp_recps(a, load_fp<T>(st, op->b));
    else if constexpr (KIND == 6)
        r = fp_rsqrte(a);
    else
        r = fp_rsqrts(a, load_fp<T>(st, op->b));
    store_fp<T>(st, op->d, r);
    NEXT();
}

HANDLER(h_fabs16) {
    sto<u32>(st, op->d, ld<u32>(st, op->a) & 0x7fffu);
    NEXT();
}

HANDLER(h_fneg16) {
    sto<u32>(st, op->d, (ld<u32>(st, op->a) ^ 0x8000u) & 0xffffu);
    NEXT();
}

using FPCR = Dynarmic::FP::FPCR;
using FPSR = Dynarmic::FP::FPSR;

FPSR take_fpsr() {
    return FPSR(static_cast<u32>(read_fpsr()));
}

void put_fpsr(FPSR fpsr) {
    write_fpsr(fpsr.Value());
}

// p holds the FPCR the op wants. Half ops never emit FEAT_FP16 instructions.
HANDLER(h_fma16) {
    FPSR fpsr = take_fpsr();
    const u16 r = Dynarmic::FP::FPMulAdd<u16>(static_cast<u16>(ld<u32>(st, op->a)), static_cast<u16>(ld<u32>(st, op->b)),
        static_cast<u16>(ld<u32>(st, op->c)), FPCR(static_cast<u32>(op->p)), fpsr);
    put_fpsr(fpsr);
    sto<u32>(st, op->d, r);
    NEXT();
}

HANDLER(h_fms16) {
    FPSR fpsr = take_fpsr();
    const u16 r = Dynarmic::FP::FPMulSub<u16>(static_cast<u16>(ld<u32>(st, op->a)), static_cast<u16>(ld<u32>(st, op->b)),
        static_cast<u16>(ld<u32>(st, op->c)), FPCR(static_cast<u32>(op->p)), fpsr);
    put_fpsr(fpsr);
    sto<u32>(st, op->d, r);
    NEXT();
}

enum Half1 : u32 { H_RECPE, H_RECPX, H_RSQRTE };

HANDLER(h_half1) {
    FPSR fpsr = take_fpsr();
    const FPCR fpcr(static_cast<u32>(op->p));
    const u16 a = static_cast<u16>(ld<u32>(st, op->a));
    u16 r = 0;
    switch (op->i0) {
    case H_RECPE:
        r = Dynarmic::FP::FPRecipEstimate<u16>(a, fpcr, fpsr);
        break;
    case H_RECPX:
        r = Dynarmic::FP::FPRecipExponent<u16>(a, fpcr, fpsr);
        break;
    default:
        r = Dynarmic::FP::FPRSqrtEstimate<u16>(a, fpcr, fpsr);
        break;
    }
    put_fpsr(fpsr);
    sto<u32>(st, op->d, r);
    NEXT();
}

HANDLER(h_half_recps) {
    FPSR fpsr = take_fpsr();
    const u16 r = Dynarmic::FP::FPRecipStepFused<u16>(static_cast<u16>(ld<u32>(st, op->a)), static_cast<u16>(ld<u32>(st, op->b)),
        FPCR(static_cast<u32>(op->p)), fpsr);
    put_fpsr(fpsr);
    sto<u32>(st, op->d, r);
    NEXT();
}

HANDLER(h_half_rsqrts) {
    FPSR fpsr = take_fpsr();
    const u16 r = Dynarmic::FP::FPRSqrtStepFused<u16>(static_cast<u16>(ld<u32>(st, op->a)), static_cast<u16>(ld<u32>(st, op->b)),
        FPCR(static_cast<u32>(op->p)), fpsr);
    put_fpsr(fpsr);
    sto<u32>(st, op->d, r);
    NEXT();
}

HANDLER(h_frint16) {
    FPSR fpsr = take_fpsr();
    const u64 r = Dynarmic::FP::FPRoundInt<u16>(static_cast<u16>(ld<u32>(st, op->a)), FPCR(static_cast<u32>(op->p)),
        static_cast<Dynarmic::FP::RoundingMode>(op->i0), op->i1 != 0, fpsr);
    put_fpsr(fpsr);
    sto<u32>(st, op->d, static_cast<u16>(r));
    NEXT();
}

void with_fpcr(u32 want, u32 restore) {
    if (want != restore)
        write_fpcr(want);
}

void restore_fpcr(u32 want, u32 restore) {
    if (want != restore)
        write_fpcr(restore);
}

template <typename T>
void pin_fp(T &v) {
    asm volatile("" : "+w"(v));
}

template <bool DBL>
HANDLER(h_vmulx) {
    with_fpcr(op->i0, op->i1);
    uint8x16_t r;
    if constexpr (DBL) {
        float64x2_t v = vmulxq_f64(vreinterpretq_f64_u8(ldq(st, op->a)), vreinterpretq_f64_u8(ldq(st, op->b)));
        pin_fp(v);
        r = vreinterpretq_u8_f64(v);
    } else {
        float32x4_t v = vmulxq_f32(vreinterpretq_f32_u8(ldq(st, op->a)), vreinterpretq_f32_u8(ldq(st, op->b)));
        pin_fp(v);
        r = vreinterpretq_u8_f32(v);
    }
    restore_fpcr(op->i0, op->i1);
    stq(st, op->d, r);
    NEXT();
}

void load_halves(const State *st, u16 off, u16 h[8]) {
    const uint8x16_t v = ldq(st, off);
    std::memcpy(h, &v, 16);
}

void store_halves(State *st, u16 off, const u16 h[8]) {
    uint8x16_t v;
    std::memcpy(&v, h, 16);
    stq(st, off, v);
}

HANDLER(h_veq16) {
    u16 a[8], b[8], r[8];
    load_halves(st, op->a, a);
    load_halves(st, op->b, b);
    FPSR fpsr = take_fpsr();
    const FPCR fpcr(static_cast<u32>(op->p));
    for (int i = 0; i < 8; ++i)
        r[i] = Dynarmic::FP::FPCompareEQ<u16>(a[i], b[i], fpcr, fpsr) ? 0xffffu : 0u;
    put_fpsr(fpsr);
    store_halves(st, op->d, r);
    NEXT();
}

HANDLER(h_vfma16) {
    u16 a[8], b[8], c[8], r[8];
    load_halves(st, op->a, a);
    load_halves(st, op->b, b);
    load_halves(st, op->c, c);
    FPSR fpsr = take_fpsr();
    const FPCR fpcr(static_cast<u32>(op->p));
    for (int i = 0; i < 8; ++i)
        r[i] = Dynarmic::FP::FPMulAdd<u16>(a[i], b[i], c[i], fpcr, fpsr);
    put_fpsr(fpsr);
    store_halves(st, op->d, r);
    NEXT();
}

enum HalfVec1 : u32 { HV_RECPE, HV_RSQRTE };

HANDLER(h_vhalf1) {
    u16 a[8], r[8];
    load_halves(st, op->a, a);
    FPSR fpsr = take_fpsr();
    const FPCR fpcr(static_cast<u32>(op->p));
    for (int i = 0; i < 8; ++i) {
        if (op->i0 == HV_RECPE)
            r[i] = Dynarmic::FP::FPRecipEstimate<u16>(a[i], fpcr, fpsr);
        else
            r[i] = Dynarmic::FP::FPRSqrtEstimate<u16>(a[i], fpcr, fpsr);
    }
    put_fpsr(fpsr);
    store_halves(st, op->d, r);
    NEXT();
}

HANDLER(h_vhalf_step) {
    u16 a[8], b[8], r[8];
    load_halves(st, op->a, a);
    load_halves(st, op->b, b);
    FPSR fpsr = take_fpsr();
    const FPCR fpcr(static_cast<u32>(op->p));
    for (int i = 0; i < 8; ++i) {
        if (op->i0 == 0)
            r[i] = Dynarmic::FP::FPRecipStepFused<u16>(a[i], b[i], fpcr, fpsr);
        else
            r[i] = Dynarmic::FP::FPRSqrtStepFused<u16>(a[i], b[i], fpcr, fpsr);
    }
    put_fpsr(fpsr);
    store_halves(st, op->d, r);
    NEXT();
}

HANDLER(h_vrint16) {
    u16 a[8], r[8];
    load_halves(st, op->a, a);
    FPSR fpsr = take_fpsr();
    const FPCR fpcr(static_cast<u32>(op->p));
    const auto mode = static_cast<Dynarmic::FP::RoundingMode>(op->i0);
    const bool exact = op->i1 != 0;
    for (int i = 0; i < 8; ++i)
        r[i] = static_cast<u16>(Dynarmic::FP::FPRoundInt<u16>(a[i], fpcr, mode, exact, fpsr));
    put_fpsr(fpsr);
    store_halves(st, op->d, r);
    NEXT();
}

template <bool SIGNED>
HANDLER(h_vtofixed16) {
    u16 a[8];
    load_halves(st, op->a, a);
    u16 r[8];
    FPSR fpsr = take_fpsr();
    const FPCR fpcr(static_cast<u32>(op->p));
    const auto mode = static_cast<Dynarmic::FP::RoundingMode>(op->i1);
    for (int i = 0; i < 8; ++i)
        r[i] = static_cast<u16>(Dynarmic::FP::FPToFixed<u16>(16, a[i], op->i0, !SIGNED, fpcr, mode, fpsr));
    put_fpsr(fpsr);
    store_halves(st, op->d, r);
    NEXT();
}

// --- compile ---

u32 vector_fpcr(const Ctx &c, IR::Inst *inst, std::size_t fc_arg) {
    const bool controlled = inst->GetArg(fc_arg).GetU1();
    return controlled || c.ignore_standard_fpcr ? c.fpcr : c.fpcr_std;
}

void pair_op(Ctx &c, IR::Inst *inst, u32 kind, bool lower) {
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = c.src(inst->GetArg(1));
    const u16 d = c.dst(inst);
    Op &o = c.emit(lower ? &h_paired<true> : &h_paired<false>);
    o.d = d;
    o.a = a;
    o.b = b;
    o.i0 = kind;
}

void reduce_op(Ctx &c, IR::Inst *inst, u32 bits) {
    const u16 a = c.src(inst->GetArg(0));
    const u16 d = c.dst(inst);
    Op &o = c.emit(&h_reduce_add);
    o.d = d;
    o.a = a;
    o.i0 = bits;
}

void sat_acc(Ctx &c, IR::Inst *inst, u32 kind) {
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = c.src(inst->GetArg(1));
    const u16 d = c.dst(inst);
    Op &o = c.emit(&h_sat_acc);
    o.d = d;
    o.a = a;
    o.b = b;
    o.i0 = kind;
}

void widen_mul(Ctx &c, IR::Inst *inst, u32 kind) {
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = c.src(inst->GetArg(1));
    Op &o = c.emit(&h_mul_widen);
    o.a = a;
    o.b = b;
    o.d = c.pseudo(inst, O::GetLowerFromOp);
    o.c = c.pseudo(inst, O::GetUpperFromOp);
    o.i0 = kind;
}

template <typename T>
void dup_lower(Ctx &c, IR::Inst *inst, bool element) {
    u16 a = c.src(inst->GetArg(0));
    if (element)
        a = static_cast<u16>(a + sizeof(T) * inst->GetArg(1).GetU8());
    const u16 d = c.dst(inst);
    Op &o = c.emit(&h_dup_lower<T>);
    o.d = d;
    o.a = a;
}

void extr(Ctx &c, IR::Inst *inst, Handler fn) {
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = c.src(inst->GetArg(1));
    const u16 d = c.dst(inst);
    Op &o = c.emit(fn);
    o.d = d;
    o.a = a;
    o.b = b;
    o.i0 = static_cast<u32>(inst->GetArg(2).GetImmediateAsU64());
}

void half_unary(Ctx &c, IR::Inst *inst, Handler fn, u32 kind) {
    const u16 a = c.src(inst->GetArg(0));
    const u16 d = c.dst(inst);
    Op &o = c.emit(fn);
    o.d = d;
    o.a = a;
    o.i0 = kind;
    o.p = c.fpcr;
}

void half_binary(Ctx &c, IR::Inst *inst, Handler fn) {
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = c.src(inst->GetArg(1));
    const u16 d = c.dst(inst);
    Op &o = c.emit(fn);
    o.d = d;
    o.a = a;
    o.b = b;
    o.p = c.fpcr;
}

void half_fma(Ctx &c, IR::Inst *inst, Handler fn) {
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = c.src(inst->GetArg(1));
    const u16 cc = c.src(inst->GetArg(2));
    const u16 d = c.dst(inst);
    Op &o = c.emit(fn);
    o.d = d;
    o.a = a;
    o.b = b;
    o.c = cc;
    o.p = c.fpcr;
}

void vec_fp(Ctx &c, IR::Inst *inst, Handler fn, int operands, std::size_t fc_arg) {
    const u32 want = vector_fpcr(c, inst, fc_arg);
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = operands >= 2 ? c.src(inst->GetArg(1)) : 0;
    const u16 cc = operands >= 3 ? c.src(inst->GetArg(2)) : 0;
    const u16 d = c.dst(inst);
    Op &o = c.emit(fn);
    o.d = d;
    o.a = a;
    o.b = b;
    o.c = cc;
    o.i0 = want;
    o.i1 = c.fpcr;
    o.p = want;
}

} // namespace

bool compile_rest(Ctx &c, IR::Inst *inst) {
    switch (inst->GetOpcode()) {
    case O::NZCVFromPackedFlags:
        c.op1(inst, &h_copy_n<u32>);
        return true;
    case O::Pack2x64To1x128:
        c.op2(inst, &h_pack2x64);
        return true;
    case O::MostSignificantBit:
        c.op1(inst, &h_msb);
        return true;
    case O::TestBit:
        c.op2(inst, &h_testbit);
        return true;
    case O::LogicalShiftLeftMasked32:
        c.op2(inst, &h_shift_masked<u32, 0>);
        return true;
    case O::LogicalShiftLeftMasked64:
        c.op2(inst, &h_shift_masked<u64, 0>);
        return true;
    case O::LogicalShiftRightMasked32:
        c.op2(inst, &h_shift_masked<u32, 1>);
        return true;
    case O::LogicalShiftRightMasked64:
        c.op2(inst, &h_shift_masked<u64, 1>);
        return true;
    case O::ArithmeticShiftRightMasked32:
        c.op2(inst, &h_shift_masked<u32, 2>);
        return true;
    case O::ArithmeticShiftRightMasked64:
        c.op2(inst, &h_shift_masked<u64, 2>);
        return true;
    case O::RotateRightMasked32:
        c.op2(inst, &h_shift_masked<u32, 3>);
        return true;
    case O::RotateRightMasked64:
        c.op2(inst, &h_shift_masked<u64, 3>);
        return true;
    case O::SignedMultiplyHigh64:
        c.op2(inst, &h_mulhi64<true>);
        return true;
    case O::UnsignedMultiplyHigh64:
        c.op2(inst, &h_mulhi64<false>);
        return true;
    case O::UnsignedDiv32:
        c.op2(inst, &h_div<u32, false>);
        return true;
    case O::UnsignedDiv64:
        c.op2(inst, &h_div<u64, false>);
        return true;
    case O::SignedDiv32:
        c.op2(inst, &h_div<u32, true>);
        return true;
    case O::SignedDiv64:
        c.op2(inst, &h_div<u64, true>);
        return true;
    case O::ExtractRegister32:
        extr(c, inst, &h_extr32);
        return true;
    case O::ExtractRegister64:
        extr(c, inst, &h_extr64);
        return true;
    case O::ReplicateBit32:
        c.op1_imm(inst, &h_replicate_bit<u32>);
        return true;
    case O::ReplicateBit64:
        c.op1_imm(inst, &h_replicate_bit<u64>);
        return true;
    case O::MaxSigned32:
        c.op2(inst, &h_minmax<u32, true, true>);
        return true;
    case O::MaxSigned64:
        c.op2(inst, &h_minmax<u64, true, true>);
        return true;
    case O::MaxUnsigned32:
        c.op2(inst, &h_minmax<u32, false, true>);
        return true;
    case O::MaxUnsigned64:
        c.op2(inst, &h_minmax<u64, false, true>);
        return true;
    case O::MinSigned32:
        c.op2(inst, &h_minmax<u32, true, false>);
        return true;
    case O::MinSigned64:
        c.op2(inst, &h_minmax<u64, true, false>);
        return true;
    case O::MinUnsigned32:
        c.op2(inst, &h_minmax<u32, false, false>);
        return true;
    case O::MinUnsigned64:
        c.op2(inst, &h_minmax<u64, false, false>);
        return true;
    case O::SignedSaturatedAdd8:
        c.op2(inst, &h_sat_bin<8, true, false>);
        return true;
    case O::SignedSaturatedAdd16:
        c.op2(inst, &h_sat_bin<16, true, false>);
        return true;
    case O::SignedSaturatedAdd32:
        c.op2(inst, &h_sat_bin<32, true, false>);
        return true;
    case O::SignedSaturatedAdd64:
        c.op2(inst, &h_sat_bin<64, true, false>);
        return true;
    case O::SignedSaturatedSub8:
        c.op2(inst, &h_sat_bin<8, true, true>);
        return true;
    case O::SignedSaturatedSub16:
        c.op2(inst, &h_sat_bin<16, true, true>);
        return true;
    case O::SignedSaturatedSub32:
        c.op2(inst, &h_sat_bin<32, true, true>);
        return true;
    case O::SignedSaturatedSub64:
        c.op2(inst, &h_sat_bin<64, true, true>);
        return true;
    case O::UnsignedSaturatedAdd8:
        c.op2(inst, &h_sat_bin<8, false, false>);
        return true;
    case O::UnsignedSaturatedAdd16:
        c.op2(inst, &h_sat_bin<16, false, false>);
        return true;
    case O::UnsignedSaturatedAdd32:
        c.op2(inst, &h_sat_bin<32, false, false>);
        return true;
    case O::UnsignedSaturatedAdd64:
        c.op2(inst, &h_sat_bin<64, false, false>);
        return true;
    case O::UnsignedSaturatedSub8:
        c.op2(inst, &h_sat_bin<8, false, true>);
        return true;
    case O::UnsignedSaturatedSub16:
        c.op2(inst, &h_sat_bin<16, false, true>);
        return true;
    case O::UnsignedSaturatedSub32:
        c.op2(inst, &h_sat_bin<32, false, true>);
        return true;
    case O::UnsignedSaturatedSub64:
        c.op2(inst, &h_sat_bin<64, false, true>);
        return true;
    case O::SignedSaturatedDoublingMultiplyReturnHigh16:
        c.op2(inst, &h_sqdmulh<16>);
        return true;
    case O::SignedSaturatedDoublingMultiplyReturnHigh32:
        c.op2(inst, &h_sqdmulh<32>);
        return true;
    case O::CRC32Castagnoli64:
        c.op2(inst, &h_crc64<0x82F63B78u>);
        return true;
    case O::CRC32ISO64:
        c.op2(inst, &h_crc64<0xEDB88320u>);
        return true;
    case O::AESEncryptSingleRound:
        c.op1(inst, &h_aes_round<true>);
        return true;
    case O::AESDecryptSingleRound:
        c.op1(inst, &h_aes_round<false>);
        return true;
    case O::AESMixColumns:
        c.op1(inst, &h_aes_mix<false>);
        return true;
    case O::AESInverseMixColumns:
        c.op1(inst, &h_aes_mix<true>);
        return true;
    case O::SM4AccessSubstitutionBox:
        c.op1(inst, &h_sm4);
        return true;
    case O::SHA256MessageSchedule0:
        c.op2(inst, &h_sha_su0);
        return true;
    case O::SHA256MessageSchedule1:
        c.op3(inst, &h_sha_su1);
        return true;
    case O::SHA256Hash: {
        const u16 a = c.src(inst->GetArg(0));
        const u16 b = c.src(inst->GetArg(1));
        const u16 cc = c.src(inst->GetArg(2));
        const u16 d = c.dst(inst);
        Op &o = c.emit(&h_sha_hash);
        o.d = d;
        o.a = a;
        o.b = b;
        o.c = cc;
        o.i0 = inst->GetArg(3).GetU1() ? 1u : 0u;
        return true;
    }
    case O::VectorBroadcastLower8:
        dup_lower<u8>(c, inst, false);
        return true;
    case O::VectorBroadcastLower16:
        dup_lower<u16>(c, inst, false);
        return true;
    case O::VectorBroadcastLower32:
        dup_lower<u32>(c, inst, false);
        return true;
    case O::VectorBroadcastElementLower8:
        dup_lower<u8>(c, inst, true);
        return true;
    case O::VectorBroadcastElementLower16:
        dup_lower<u16>(c, inst, true);
        return true;
    case O::VectorBroadcastElementLower32:
        dup_lower<u32>(c, inst, true);
        return true;
    case O::VectorPairedAdd8:
        pair_op(c, inst, PAIR_ADD8, false);
        return true;
    case O::VectorPairedAdd16:
        pair_op(c, inst, PAIR_ADD16, false);
        return true;
    case O::VectorPairedAdd32:
        pair_op(c, inst, PAIR_ADD32, false);
        return true;
    case O::VectorPairedAdd64:
        pair_op(c, inst, PAIR_ADD64, false);
        return true;
    case O::VectorPairedMaxS8:
        pair_op(c, inst, PAIR_MAX_S8, false);
        return true;
    case O::VectorPairedMaxS16:
        pair_op(c, inst, PAIR_MAX_S16, false);
        return true;
    case O::VectorPairedMaxS32:
        pair_op(c, inst, PAIR_MAX_S32, false);
        return true;
    case O::VectorPairedMaxU8:
        pair_op(c, inst, PAIR_MAX_U8, false);
        return true;
    case O::VectorPairedMaxU16:
        pair_op(c, inst, PAIR_MAX_U16, false);
        return true;
    case O::VectorPairedMaxU32:
        pair_op(c, inst, PAIR_MAX_U32, false);
        return true;
    case O::VectorPairedMinS8:
        pair_op(c, inst, PAIR_MIN_S8, false);
        return true;
    case O::VectorPairedMinS16:
        pair_op(c, inst, PAIR_MIN_S16, false);
        return true;
    case O::VectorPairedMinS32:
        pair_op(c, inst, PAIR_MIN_S32, false);
        return true;
    case O::VectorPairedMinU8:
        pair_op(c, inst, PAIR_MIN_U8, false);
        return true;
    case O::VectorPairedMinU16:
        pair_op(c, inst, PAIR_MIN_U16, false);
        return true;
    case O::VectorPairedMinU32:
        pair_op(c, inst, PAIR_MIN_U32, false);
        return true;
    case O::VectorPairedMaxLowerS8:
        pair_op(c, inst, PAIR_MAX_S8, true);
        return true;
    case O::VectorPairedMaxLowerS16:
        pair_op(c, inst, PAIR_MAX_S16, true);
        return true;
    case O::VectorPairedMaxLowerS32:
        pair_op(c, inst, PAIR_MAX_S32, true);
        return true;
    case O::VectorPairedMaxLowerU8:
        pair_op(c, inst, PAIR_MAX_U8, true);
        return true;
    case O::VectorPairedMaxLowerU16:
        pair_op(c, inst, PAIR_MAX_U16, true);
        return true;
    case O::VectorPairedMaxLowerU32:
        pair_op(c, inst, PAIR_MAX_U32, true);
        return true;
    case O::VectorPairedMinLowerS8:
        pair_op(c, inst, PAIR_MIN_S8, true);
        return true;
    case O::VectorPairedMinLowerS16:
        pair_op(c, inst, PAIR_MIN_S16, true);
        return true;
    case O::VectorPairedMinLowerS32:
        pair_op(c, inst, PAIR_MIN_S32, true);
        return true;
    case O::VectorPairedMinLowerU8:
        pair_op(c, inst, PAIR_MIN_U8, true);
        return true;
    case O::VectorPairedMinLowerU16:
        pair_op(c, inst, PAIR_MIN_U16, true);
        return true;
    case O::VectorPairedMinLowerU32:
        pair_op(c, inst, PAIR_MIN_U32, true);
        return true;
    case O::VectorReverseBits:
        c.op1(inst, &h_rbit);
        return true;
    case O::VectorReduceAdd8:
        reduce_op(c, inst, 8);
        return true;
    case O::VectorReduceAdd16:
        reduce_op(c, inst, 16);
        return true;
    case O::VectorReduceAdd32:
        reduce_op(c, inst, 32);
        return true;
    case O::VectorReduceAdd64:
        reduce_op(c, inst, 64);
        return true;
    case O::VectorRotateWholeVectorRight:
        c.op1_imm(inst, &h_rotate_whole);
        return true;
    case O::VectorSignedMultiply16:
        widen_mul(c, inst, 0);
        return true;
    case O::VectorSignedMultiply32:
        widen_mul(c, inst, 1);
        return true;
    case O::VectorUnsignedMultiply16:
        widen_mul(c, inst, 2);
        return true;
    case O::VectorUnsignedMultiply32:
        widen_mul(c, inst, 3);
        return true;
    case O::VectorSignedSaturatedAccumulateUnsigned8:
        sat_acc(c, inst, 0);
        return true;
    case O::VectorSignedSaturatedAccumulateUnsigned16:
        sat_acc(c, inst, 1);
        return true;
    case O::VectorSignedSaturatedAccumulateUnsigned32:
        sat_acc(c, inst, 2);
        return true;
    case O::VectorSignedSaturatedAccumulateUnsigned64:
        sat_acc(c, inst, 3);
        return true;
    case O::VectorUnsignedSaturatedAccumulateSigned8:
        sat_acc(c, inst, 4);
        return true;
    case O::VectorUnsignedSaturatedAccumulateSigned16:
        sat_acc(c, inst, 5);
        return true;
    case O::VectorUnsignedSaturatedAccumulateSigned32:
        sat_acc(c, inst, 6);
        return true;
    case O::VectorUnsignedSaturatedAccumulateSigned64:
        sat_acc(c, inst, 7);
        return true;
    case O::FPAbs16:
        c.op1(inst, &h_fabs16);
        return true;
    case O::FPNeg16:
        c.op1(inst, &h_fneg16);
        return true;
    case O::FPMax32:
        c.op2(inst, &h_fp_special<float, 0>);
        return true;
    case O::FPMax64:
        c.op2(inst, &h_fp_special<double, 0>);
        return true;
    case O::FPMin32:
        c.op2(inst, &h_fp_special<float, 1>);
        return true;
    case O::FPMin64:
        c.op2(inst, &h_fp_special<double, 1>);
        return true;
    case O::FPMulX32:
        c.op2(inst, &h_fp_special<float, 2>);
        return true;
    case O::FPMulX64:
        c.op2(inst, &h_fp_special<double, 2>);
        return true;
    case O::FPRecipEstimate32:
        c.op1(inst, &h_fp_special<float, 3>);
        return true;
    case O::FPRecipEstimate64:
        c.op1(inst, &h_fp_special<double, 3>);
        return true;
    case O::FPRecipExponent32:
        c.op1(inst, &h_fp_special<float, 4>);
        return true;
    case O::FPRecipExponent64:
        c.op1(inst, &h_fp_special<double, 4>);
        return true;
    case O::FPRecipStepFused32:
        c.op2(inst, &h_fp_special<float, 5>);
        return true;
    case O::FPRecipStepFused64:
        c.op2(inst, &h_fp_special<double, 5>);
        return true;
    case O::FPRSqrtEstimate32:
        c.op1(inst, &h_fp_special<float, 6>);
        return true;
    case O::FPRSqrtEstimate64:
        c.op1(inst, &h_fp_special<double, 6>);
        return true;
    case O::FPRSqrtStepFused32:
        c.op2(inst, &h_fp_special<float, 7>);
        return true;
    case O::FPRSqrtStepFused64:
        c.op2(inst, &h_fp_special<double, 7>);
        return true;
    case O::FPMulAdd16:
        half_fma(c, inst, &h_fma16);
        return true;
    case O::FPMulSub16:
        half_fma(c, inst, &h_fms16);
        return true;
    case O::FPRecipEstimate16:
        half_unary(c, inst, &h_half1, H_RECPE);
        return true;
    case O::FPRecipExponent16:
        half_unary(c, inst, &h_half1, H_RECPX);
        return true;
    case O::FPRSqrtEstimate16:
        half_unary(c, inst, &h_half1, H_RSQRTE);
        return true;
    case O::FPRecipStepFused16:
        half_binary(c, inst, &h_half_recps);
        return true;
    case O::FPRSqrtStepFused16:
        half_binary(c, inst, &h_half_rsqrts);
        return true;
    case O::FPRoundInt16: {
        const u16 a = c.src(inst->GetArg(0));
        const u16 d = c.dst(inst);
        Op &o = c.emit(&h_frint16);
        o.d = d;
        o.a = a;
        o.i0 = inst->GetArg(1).GetU8();
        o.i1 = inst->GetArg(2).GetU1() ? 1u : 0u;
        o.p = c.fpcr;
        return true;
    }
    case O::FPVectorMulX32:
        vec_fp(c, inst, &h_vmulx<false>, 2, 2);
        return true;
    case O::FPVectorMulX64:
        vec_fp(c, inst, &h_vmulx<true>, 2, 2);
        return true;
    case O::FPVectorEqual16:
        vec_fp(c, inst, &h_veq16, 2, 2);
        return true;
    case O::FPVectorMulAdd16:
        vec_fp(c, inst, &h_vfma16, 3, 3);
        return true;
    case O::FPVectorRecipEstimate16: {
        vec_fp(c, inst, &h_vhalf1, 1, 1);
        c.ops.back().i0 = HV_RECPE;
        return true;
    }
    case O::FPVectorRSqrtEstimate16: {
        vec_fp(c, inst, &h_vhalf1, 1, 1);
        c.ops.back().i0 = HV_RSQRTE;
        return true;
    }
    case O::FPVectorRecipStepFused16: {
        vec_fp(c, inst, &h_vhalf_step, 2, 2);
        c.ops.back().i0 = 0;
        return true;
    }
    case O::FPVectorRSqrtStepFused16: {
        vec_fp(c, inst, &h_vhalf_step, 2, 2);
        c.ops.back().i0 = 1;
        return true;
    }
    case O::FPVectorRoundInt16: {
        const u32 rounding = inst->GetArg(1).GetU8();
        const u32 exact = inst->GetArg(2).GetU1() ? 1u : 0u;
        vec_fp(c, inst, &h_vrint16, 1, 3);
        c.ops.back().i0 = rounding;
        c.ops.back().i1 = exact;
        return true;
    }
    case O::FPVectorToSignedFixed16: {
        const u32 fbits = inst->GetArg(1).GetU8();
        const u32 rounding = inst->GetArg(2).GetU8();
        vec_fp(c, inst, &h_vtofixed16<true>, 1, 3);
        c.ops.back().i0 = fbits;
        c.ops.back().i1 = rounding;
        return true;
    }
    case O::FPVectorToUnsignedFixed16: {
        const u32 fbits = inst->GetArg(1).GetU8();
        const u32 rounding = inst->GetArg(2).GetU8();
        vec_fp(c, inst, &h_vtofixed16<false>, 1, 3);
        c.ops.back().i0 = fbits;
        c.ops.back().i1 = rounding;
        return true;
    }
    default:
        return false;
    }
}

} // namespace interp

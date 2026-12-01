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

// Integer data processing, flags and A32 context ops.

#include "interp_compile.h"
#include "interp_cond.h"

#include <dynarmic/frontend/A32/a32_location_descriptor.h>

#include <bit>

namespace interp {

using O = IR::Opcode;

namespace {

inline u32 L32(const State *st, u16 off) { return ld<u32>(st, off); }
inline u64 L64(const State *st, u16 off) { return ld<u64>(st, off); }
inline void S32(State *st, u16 off, u32 v) { sto<u32>(st, off, v); }
inline void S64(State *st, u16 off, u64 v) { sto<u64>(st, off, v); }

// p packs three u16 locations
inline u16 p0(const Op *op) { return static_cast<u16>(op->p); }
inline u16 p1(const Op *op) { return static_cast<u16>(op->p >> 16); }
inline u16 p2(const Op *op) { return static_cast<u16>(op->p >> 32); }
inline u64 pack3(u16 a, u16 b, u16 c) { return a | (static_cast<u64>(b) << 16) | (static_cast<u64>(c) << 32); }

inline u32 nz32(u32 v) { return (v & 0x80000000u) | (v == 0 ? 0x40000000u : 0u); }
inline u32 nz64(u64 v) { return (static_cast<u32>(v >> 32) & 0x80000000u) | (v == 0 ? 0x40000000u : 0u); }

} // namespace

// --- generic binary ops: B is immediate (i0 / p) or a location (b)

#define BIN32(name, expr) \
    struct name {         \
        static inline u32 f(u32 a, u32 b) { return expr; } \
    };
#define BIN64(name, expr) \
    struct name {         \
        static inline u64 f(u64 a, u64 b) { return expr; } \
    };

BIN32(And32F, a & b)
BIN32(AndNot32F, a & ~b)
BIN32(Eor32F, a ^ b)
BIN32(Or32F, a | b)
BIN32(Mul32F, a * b)
BIN64(And64F, a & b)
BIN64(AndNot64F, a & ~b)
BIN64(Eor64F, a ^ b)
BIN64(Or64F, a | b)
BIN64(Mul64F, a * b)

template <typename F, bool BI>
HANDLER(h_bin32) {
    const u32 a = L32(st, op->a);
    const u32 b = BI ? op->i0 : L32(st, op->b);
    S32(st, op->d, F::f(a, b));
    NEXT();
}

template <typename F, bool BI>
HANDLER(h_bin64) {
    const u64 a = L64(st, op->a);
    const u64 b = BI ? op->p : L64(st, op->b);
    S64(st, op->d, F::f(a, b));
    NEXT();
}

template <typename F>
static void bin32(Ctx &c, IR::Inst *inst) {
    const IR::Value bv = inst->GetArg(1);
    const u16 a = c.src(inst->GetArg(0));
    if (bv.IsImmediate()) {
        const u16 d = c.dst(inst);
        Op &o = c.emit(&h_bin32<F, true>);
        o.d = d;
        o.a = a;
        o.i0 = static_cast<u32>(bv.GetImmediateAsU64());
        return;
    }
    const u16 b = c.src(bv);
    const u16 d = c.dst(inst);
    Op &o = c.emit(&h_bin32<F, false>);
    o.d = d;
    o.a = a;
    o.b = b;
}

template <typename F>
static void bin64(Ctx &c, IR::Inst *inst) {
    const IR::Value bv = inst->GetArg(1);
    const u16 a = c.src(inst->GetArg(0));
    if (bv.IsImmediate()) {
        const u16 d = c.dst(inst);
        Op &o = c.emit(&h_bin64<F, true>);
        o.d = d;
        o.a = a;
        o.p = bv.GetImmediateAsU64();
        return;
    }
    const u16 b = c.src(bv);
    const u16 d = c.dst(inst);
    Op &o = c.emit(&h_bin64<F, false>);
    o.d = d;
    o.a = a;
    o.b = b;
}

// --- unary ops

#define UN(name, T, U, expr)                    \
    HANDLER(name) {                             \
        const T a = ld<T>(st, op->a);           \
        sto<U>(st, op->d, static_cast<U>(expr)); \
        NEXT();                                 \
    }

UN(h_not32, u32, u32, ~a)
UN(h_not64, u64, u64, ~a)
UN(h_sxtb, u32, u32, static_cast<u32>(static_cast<s32>(static_cast<s8>(a))))
UN(h_sxth, u32, u32, static_cast<u32>(static_cast<s32>(static_cast<s16>(a))))
UN(h_sxtb64, u32, u64, static_cast<u64>(static_cast<s64>(static_cast<s8>(a))))
UN(h_sxth64, u32, u64, static_cast<u64>(static_cast<s64>(static_cast<s16>(a))))
UN(h_sxtw64, u32, u64, static_cast<u64>(static_cast<s64>(static_cast<s32>(a))))
UN(h_uxtb, u32, u32, a & 0xFFu)
UN(h_uxth, u32, u32, a & 0xFFFFu)
UN(h_uxtb64, u32, u64, static_cast<u64>(a & 0xFFu))
UN(h_uxth64, u32, u64, static_cast<u64>(a & 0xFFFFu))
UN(h_uxtw64, u32, u64, static_cast<u64>(a))
UN(h_lsw, u64, u32, static_cast<u32>(a))
UN(h_msw, u64, u32, static_cast<u32>(a >> 32))
UN(h_rev32, u32, u32, __builtin_bswap32(a))
UN(h_rev16, u32, u32, __builtin_bswap16(static_cast<u16>(a)))
UN(h_rev64, u64, u64, __builtin_bswap64(a))
UN(h_clz32, u32, u32, a == 0 ? 32u : static_cast<u32>(__builtin_clz(a)))
UN(h_clz64, u64, u64, a == 0 ? 64ull : static_cast<u64>(__builtin_clzll(a)))
UN(h_iszero32, u32, u32, a == 0 ? 1u : 0u)
UN(h_iszero64, u64, u32, a == 0 ? 1u : 0u)
UN(h_nz32, u32, u32, nz32(a))
UN(h_nz64, u64, u32, nz64(a))
UN(h_cflag_from_nzcv, u32, u32, (a >> 29) & 1u)

HANDLER(h_msw_c) {
    const u64 a = L64(st, op->a);
    S32(st, op->d, static_cast<u32>(a >> 32));
    S32(st, op->c, static_cast<u32>(a >> 31) & 1u);
    NEXT();
}

HANDLER(h_zext_quad) {
    const u64 a = L64(st, op->a);
    S64(st, op->d, a);
    S64(st, op->d + 8, 0);
    NEXT();
}

HANDLER(h_pack2x32) {
    const u32 lo = L32(st, op->a);
    const u32 hi = L32(st, op->b);
    S64(st, op->d, lo | (static_cast<u64>(hi) << 32));
    NEXT();
}

// --- add / sub

// Sub(a, b, c) is a + ~b + c, like ARM SBC
template <bool SUB, bool BI, bool CL>
HANDLER(h_addsub32) {
    const u32 a = L32(st, op->a);
    u32 b = BI ? op->i0 : L32(st, op->b);
    const u32 c = CL ? L32(st, op->c) : op->i1;
    if constexpr (SUB)
        b = ~b;
    S32(st, op->d, a + b + c);
    NEXT();
}

template <bool SUB, bool BI, bool CL>
HANDLER(h_addsub64) {
    const u64 a = L64(st, op->a);
    u64 b = BI ? static_cast<u64>(op->i0) : L64(st, op->b);
    const u64 c = CL ? L32(st, op->c) : op->i1;
    if constexpr (SUB)
        b = ~b;
    S64(st, op->d, a + b + c);
    NEXT();
}

template <bool SUB, typename T>
inline T addsub_flags(T a, T b, u32 c, u32 &nzcv) {
    T r;
    u64 f;
    if constexpr (sizeof(T) == 4) {
        if constexpr (SUB)
            asm("cmp %w[c], #1\n\tsbcs %w[r], %w[a], %w[b]\n\tmrs %[f], nzcv" : [r] "=r"(r), [f] "=r"(f) : [a] "r"(a), [b] "r"(b), [c] "r"(c) : "cc");
        else
            asm("cmp %w[c], #1\n\tadcs %w[r], %w[a], %w[b]\n\tmrs %[f], nzcv" : [r] "=r"(r), [f] "=r"(f) : [a] "r"(a), [b] "r"(b), [c] "r"(c) : "cc");
    } else {
        if constexpr (SUB)
            asm("cmp %w[c], #1\n\tsbcs %x[r], %x[a], %x[b]\n\tmrs %[f], nzcv" : [r] "=r"(r), [f] "=r"(f) : [a] "r"(a), [b] "r"(b), [c] "r"(c) : "cc");
        else
            asm("cmp %w[c], #1\n\tadcs %x[r], %x[a], %x[b]\n\tmrs %[f], nzcv" : [r] "=r"(r), [f] "=r"(f) : [a] "r"(a), [b] "r"(b), [c] "r"(c) : "cc");
    }
    nzcv = static_cast<u32>(f);
    return r;
}

// FULL: NZCV to p0, carry to p1, overflow to p2; else NZCV only to p0
template <typename T, bool SUB, bool BI, bool CL, bool FULL>
HANDLER(h_addsub_flags) {
    const T a = ld<T>(st, op->a);
    const T b = BI ? static_cast<T>(op->i0) : ld<T>(st, op->b);
    const u32 c = CL ? L32(st, op->c) : op->i1;
    u32 nzcv;
    const T r = addsub_flags<SUB, T>(a, b, c, nzcv);
    sto<T>(st, op->d, r);
    S32(st, p0(op), nzcv);
    if constexpr (FULL) {
        S32(st, p1(op), (nzcv >> 29) & 1u);
        S32(st, p2(op), (nzcv >> 28) & 1u);
    }
    NEXT();
}

template <typename T, bool SUB, bool BI, bool CL>
static Handler addsub_flags_handler(bool full) {
    return full ? &h_addsub_flags<T, SUB, BI, CL, true> : &h_addsub_flags<T, SUB, BI, CL, false>;
}

static void compile_addsub(Ctx &c, IR::Inst *inst, bool sub, bool wide) {
    const IR::Value bv = inst->GetArg(1);
    const IR::Value cv = inst->GetArg(2);
    const bool bi = bv.IsImmediate() && (!wide || bv.GetImmediateAsU64() <= 0xFFFFFFFFull);
    const bool cl = !cv.IsImmediate();
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = bi ? 0 : c.src(bv);
    const u16 cloc = cl ? c.src(cv) : 0;
    const u32 bimm = bi ? static_cast<u32>(bv.GetImmediateAsU64()) : 0;
    const u32 cimm = cl ? 0 : (cv.GetU1() ? 1u : 0u);

    const bool want_nzcv = c.has_pseudo(inst, O::GetNZCVFromOp);
    const bool want_c = c.has_pseudo(inst, O::GetCarryFromOp);
    const bool want_v = c.has_pseudo(inst, O::GetOverflowFromOp);

    Handler fn;
    u64 p = 0;
    if (!want_nzcv && !want_c && !want_v) {
        if (wide)
            fn = sub ? (bi ? (cl ? &h_addsub64<true, true, true> : &h_addsub64<true, true, false>) : (cl ? &h_addsub64<true, false, true> : &h_addsub64<true, false, false>))
                     : (bi ? (cl ? &h_addsub64<false, true, true> : &h_addsub64<false, true, false>) : (cl ? &h_addsub64<false, false, true> : &h_addsub64<false, false, false>));
        else
            fn = sub ? (bi ? (cl ? &h_addsub32<true, true, true> : &h_addsub32<true, true, false>) : (cl ? &h_addsub32<true, false, true> : &h_addsub32<true, false, false>))
                     : (bi ? (cl ? &h_addsub32<false, true, true> : &h_addsub32<false, true, false>) : (cl ? &h_addsub32<false, false, true> : &h_addsub32<false, false, false>));
    } else {
        const bool full = want_c || want_v;
        const u16 nzcv = c.pseudo(inst, O::GetNZCVFromOp);
        const u16 carry = c.pseudo(inst, O::GetCarryFromOp);
        const u16 overflow = c.pseudo(inst, O::GetOverflowFromOp);
        p = pack3(nzcv, carry, overflow);
#define PICK(T)                                                                                                                                  \
    (sub ? (bi ? (cl ? addsub_flags_handler<T, true, true, true>(full) : addsub_flags_handler<T, true, true, false>(full))                       \
                : (cl ? addsub_flags_handler<T, true, false, true>(full) : addsub_flags_handler<T, true, false, false>(full)))                  \
         : (bi ? (cl ? addsub_flags_handler<T, false, true, true>(full) : addsub_flags_handler<T, false, true, false>(full))                   \
               : (cl ? addsub_flags_handler<T, false, false, true>(full) : addsub_flags_handler<T, false, false, false>(full))))
        fn = wide ? PICK(u64) : PICK(u32);
#undef PICK
    }
    const u16 d = c.dst(inst);
    Op &o = c.emit(fn);
    o.d = d;
    o.a = a;
    o.b = b;
    o.c = cloc;
    o.i0 = bimm;
    o.i1 = cimm;
    o.p = p;
}

// --- shifts. Kinds: 0 LSL, 1 LSR, 2 ASR, 3 ROR

template <int K>
inline u32 shift32(u32 v, u32 n, u32 carry_in, u32 &carry) {
    n &= 0xFF;
    if (n == 0) {
        carry = carry_in;
        return v;
    }
    if constexpr (K == 0) {
        if (n < 32) {
            carry = (v >> (32 - n)) & 1;
            return v << n;
        }
        carry = n == 32 ? (v & 1) : 0;
        return 0;
    } else if constexpr (K == 1) {
        if (n < 32) {
            carry = (v >> (n - 1)) & 1;
            return v >> n;
        }
        carry = n == 32 ? (v >> 31) : 0;
        return 0;
    } else if constexpr (K == 2) {
        if (n < 32) {
            carry = (v >> (n - 1)) & 1;
            return static_cast<u32>(static_cast<s32>(v) >> n);
        }
        carry = v >> 31;
        return static_cast<u32>(static_cast<s32>(v) >> 31);
    } else {
        const u32 r = std::rotr(v, static_cast<int>(n & 31));
        carry = r >> 31;
        return r;
    }
}

template <int K>
inline u32 shift32_nc(u32 v, u32 n) {
    n &= 0xFF;
    if constexpr (K == 0)
        return n < 32 ? v << n : 0;
    else if constexpr (K == 1)
        return n < 32 ? v >> n : 0;
    else if constexpr (K == 2)
        return static_cast<u32>(static_cast<s32>(v) >> (n < 31 ? n : 31));
    else
        return std::rotr(v, static_cast<int>(n & 31));
}

template <int K>
inline u64 shift64(u64 v, u32 n) {
    n &= 0xFF;
    if constexpr (K == 0)
        return n < 64 ? v << n : 0;
    else if constexpr (K == 1)
        return n < 64 ? v >> n : 0;
    else if constexpr (K == 2)
        return static_cast<u64>(static_cast<s64>(v) >> (n < 63 ? n : 63));
    else
        return std::rotr(v, static_cast<int>(n & 63));
}

// Amount in b, carry in from c, carry out to p0
template <int K>
HANDLER(h_shift32_rc) {
    const u32 v = L32(st, op->a);
    const u32 n = L32(st, op->b);
    const u32 cin = L32(st, op->c);
    u32 carry;
    const u32 r = shift32<K>(v, n, cin, carry);
    S32(st, op->d, r);
    S32(st, p0(op), carry);
    NEXT();
}

template <int K>
HANDLER(h_shift32_r) {
    const u32 v = L32(st, op->a);
    const u32 n = L32(st, op->b);
    S32(st, op->d, shift32_nc<K>(v, n));
    NEXT();
}

// Constant amount 1..31 in i0
template <int K>
HANDLER(h_shift32_i) {
    const u32 v = L32(st, op->a);
    const u32 n = op->i0;
    u32 r;
    if constexpr (K == 0)
        r = v << n;
    else if constexpr (K == 1)
        r = v >> n;
    else if constexpr (K == 2)
        r = static_cast<u32>(static_cast<s32>(v) >> n);
    else
        r = std::rotr(v, static_cast<int>(n));
    S32(st, op->d, r);
    NEXT();
}

template <int K>
HANDLER(h_shift32_ic) {
    const u32 v = L32(st, op->a);
    const u32 n = op->i0;
    u32 carry;
    const u32 r = shift32<K>(v, n, 0, carry);
    S32(st, op->d, r);
    S32(st, op->c, carry);
    NEXT();
}

template <int K>
HANDLER(h_shift64_r) {
    const u64 v = L64(st, op->a);
    const u32 n = L32(st, op->b);
    S64(st, op->d, shift64<K>(v, n));
    NEXT();
}

template <int K>
HANDLER(h_shift64_i) {
    const u64 v = L64(st, op->a);
    S64(st, op->d, shift64<K>(v, op->i0));
    NEXT();
}

template <bool C>
HANDLER(h_rrx) {
    const u32 v = L32(st, op->a);
    const u32 cin = L32(st, op->b) & 1;
    S32(st, op->d, (cin << 31) | (v >> 1));
    if constexpr (C)
        S32(st, op->c, v & 1);
    NEXT();
}

template <int K>
static void compile_shift32(Ctx &c, IR::Inst *inst) {
    const IR::Value amount = inst->GetArg(1);
    const bool want_c = c.has_pseudo(inst, O::GetCarryFromOp);
    if (amount.IsImmediate()) {
        const u32 n = amount.GetU8();
        if (n == 0) {
            const u16 a = c.src(inst->GetArg(0));
            u16 cin = 0;
            u64 cimm = 0;
            const bool cin_loc = want_c && c.src_or_imm(inst->GetArg(2), cin, cimm);
            const u16 carry = want_c ? c.pseudo(inst, O::GetCarryFromOp) : 0;
            const u16 d = c.dst(inst);
            if (want_c) {
                if (cin_loc)
                    c.copy(carry, cin, 4);
                else
                    c.imm32(carry, static_cast<u32>(cimm));
            }
            c.copy(d, a, 4);
            return;
        }
        if (n < 32) {
            const u16 a = c.src(inst->GetArg(0));
            if (want_c) {
                const u16 carry = c.pseudo(inst, O::GetCarryFromOp);
                const u16 d = c.dst(inst);
                Op &o = c.emit(&h_shift32_ic<K>);
                o.d = d;
                o.a = a;
                o.c = carry;
                o.i0 = n;
            } else {
                const u16 d = c.dst(inst);
                Op &o = c.emit(&h_shift32_i<K>);
                o.d = d;
                o.a = a;
                o.i0 = n;
            }
            return;
        }
    }
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = c.src(amount);
    if (want_c) {
        const u16 cin = c.src(inst->GetArg(2));
        const u16 carry = c.pseudo(inst, O::GetCarryFromOp);
        const u16 d = c.dst(inst);
        Op &o = c.emit(&h_shift32_rc<K>);
        o.d = d;
        o.a = a;
        o.b = b;
        o.c = cin;
        o.p = pack3(carry, 0, 0);
    } else {
        const u16 d = c.dst(inst);
        Op &o = c.emit(&h_shift32_r<K>);
        o.d = d;
        o.a = a;
        o.b = b;
    }
}

template <int K>
static void compile_shift64(Ctx &c, IR::Inst *inst) {
    const IR::Value amount = inst->GetArg(1);
    const u16 a = c.src(inst->GetArg(0));
    if (amount.IsImmediate()) {
        const u16 d = c.dst(inst);
        Op &o = c.emit(&h_shift64_i<K>);
        o.d = d;
        o.a = a;
        o.i0 = amount.GetU8();
        return;
    }
    const u16 b = c.src(amount);
    const u16 d = c.dst(inst);
    Op &o = c.emit(&h_shift64_r<K>);
    o.d = d;
    o.a = a;
    o.b = b;
}

// --- conditional select

template <int C, int W>
HANDLER(h_csel) {
    const bool take_a = cond_holds<C>(st->cpsr_nzcv);
    if constexpr (W == 64) {
        const u64 a = L64(st, op->a);
        const u64 b = L64(st, op->b);
        S64(st, op->d, take_a ? a : b);
    } else {
        const u32 a = L32(st, op->a);
        const u32 b = L32(st, op->b);
        S32(st, op->d, take_a ? a : b);
    }
    NEXT();
}

template <int W>
static Handler csel_handler(IR::Cond cond) {
    switch (cond) {
#define CSEL_CASE(c) \
    case IR::Cond::c: return &h_csel<static_cast<int>(IR::Cond::c), W>;
        CSEL_CASE(EQ)
        CSEL_CASE(NE)
        CSEL_CASE(CS)
        CSEL_CASE(CC)
        CSEL_CASE(MI)
        CSEL_CASE(PL)
        CSEL_CASE(VS)
        CSEL_CASE(VC)
        CSEL_CASE(HI)
        CSEL_CASE(LS)
        CSEL_CASE(GE)
        CSEL_CASE(LT)
        CSEL_CASE(GT)
        CSEL_CASE(LE)
#undef CSEL_CASE
    default:
        return &h_csel<static_cast<int>(IR::Cond::AL), W>;
    }
}

// --- saturation

template <bool SUB>
HANDLER(h_qaddsub32) {
    const s32 a = static_cast<s32>(L32(st, op->a));
    const s32 b = static_cast<s32>(L32(st, op->b));
    s32 r;
    const bool overflow = SUB ? __builtin_sub_overflow(a, b, &r) : __builtin_add_overflow(a, b, &r);
    // Either way the sign of a picks the bound on overflow
    if (overflow)
        r = a < 0 ? INT32_MIN : INT32_MAX;
    S32(st, op->d, static_cast<u32>(r));
    S32(st, op->c, overflow ? 1u : 0u);
    NEXT();
}

// Signed saturation to i0 bits (1..32)
HANDLER(h_ssat) {
    const s64 v = static_cast<s32>(L32(st, op->a));
    const u32 n = op->i0;
    const s64 hi = (s64{ 1 } << (n - 1)) - 1;
    const s64 lo = -(s64{ 1 } << (n - 1));
    s64 r = v;
    u32 sat = 0;
    if (v > hi) {
        r = hi;
        sat = 1;
    } else if (v < lo) {
        r = lo;
        sat = 1;
    }
    S32(st, op->d, static_cast<u32>(r));
    S32(st, op->c, sat);
    NEXT();
}

// Unsigned saturation of a signed value to i0 bits (0..31)
HANDLER(h_usat) {
    const s64 v = static_cast<s32>(L32(st, op->a));
    const u32 n = op->i0;
    const s64 hi = (s64{ 1 } << n) - 1;
    s64 r = v;
    u32 sat = 0;
    if (v > hi) {
        r = hi;
        sat = 1;
    } else if (v < 0) {
        r = 0;
        sat = 1;
    }
    S32(st, op->d, static_cast<u32>(r));
    S32(st, op->c, sat);
    NEXT();
}

// --- packed (SIMD within a register)

namespace {

struct Lanes8 {
    static constexpr int N = 4;
    static u32 get(u32 v, int i) { return (v >> (8 * i)) & 0xFF; }
    static s32 gets(u32 v, int i) { return static_cast<s8>(v >> (8 * i)); }
    static u32 put(u32 lane, int i) { return (lane & 0xFF) << (8 * i); }
    static u32 mask(int i) { return 0xFFu << (8 * i); }
};

struct Lanes16 {
    static constexpr int N = 2;
    static u32 get(u32 v, int i) { return (v >> (16 * i)) & 0xFFFF; }
    static s32 gets(u32 v, int i) { return static_cast<s16>(v >> (16 * i)); }
    static u32 put(u32 lane, int i) { return (lane & 0xFFFF) << (16 * i); }
    static u32 mask(int i) { return 0xFFFFu << (16 * i); }
};

// Kinds: 0 add, 1 sub, 2 halving add, 3 halving sub, 4 saturated add, 5 saturated sub
template <typename L, bool S, int K>
inline u32 packed(u32 a, u32 b, u32 &ge) {
    constexpr int bits = 32 / L::N;
    constexpr s32 smax = (1 << (bits - 1)) - 1;
    constexpr s32 smin = -(1 << (bits - 1));
    constexpr s32 umax = (1 << bits) - 1;
    u32 r = 0;
    ge = 0;
    for (int i = 0; i < L::N; ++i) {
        const s32 x = S ? L::gets(a, i) : static_cast<s32>(L::get(a, i));
        const s32 y = S ? L::gets(b, i) : static_cast<s32>(L::get(b, i));
        s32 v = (K == 0 || K == 2 || K == 4) ? x + y : x - y;
        bool g;
        if (K == 0)
            g = S ? v >= 0 : v > umax;
        else
            g = v >= 0;
        if (K == 2 || K == 3)
            v >>= 1;
        if (K == 4 || K == 5) {
            if (S)
                v = v > smax ? smax : (v < smin ? smin : v);
            else
                v = v > umax ? umax : (v < 0 ? 0 : v);
        }
        r |= L::put(static_cast<u32>(v), i);
        if (g)
            ge |= L::mask(i);
    }
    return r;
}

// Exchange variants on halfwords: ASX (add high, sub low) when ADD_HI, else SAX
template <bool S, bool ADD_HI, bool HALVING>
inline u32 packed_asx(u32 a, u32 b, u32 &ge) {
    const s32 alo = S ? static_cast<s16>(a) : static_cast<s32>(a & 0xFFFF);
    const s32 ahi = S ? static_cast<s16>(a >> 16) : static_cast<s32>(a >> 16);
    const s32 blo = S ? static_cast<s16>(b) : static_cast<s32>(b & 0xFFFF);
    const s32 bhi = S ? static_cast<s16>(b >> 16) : static_cast<s32>(b >> 16);
    s32 lo = ADD_HI ? alo - bhi : alo + bhi;
    s32 hi = ADD_HI ? ahi + blo : ahi - blo;
    ge = 0;
    if (S) {
        if (lo >= 0)
            ge |= 0x0000FFFF;
        if (hi >= 0)
            ge |= 0xFFFF0000;
    } else {
        // Add lanes: carry out; sub lanes: no borrow
        if (ADD_HI ? lo >= 0 : lo >= 0x10000)
            ge |= 0x0000FFFF;
        if (ADD_HI ? hi >= 0x10000 : hi >= 0)
            ge |= 0xFFFF0000;
    }
    if (HALVING) {
        lo >>= 1;
        hi >>= 1;
    }
    return (static_cast<u32>(lo) & 0xFFFF) | (static_cast<u32>(hi) << 16);
}

} // namespace

template <typename L, bool S, int K, bool GE>
HANDLER(h_packed) {
    const u32 a = L32(st, op->a);
    const u32 b = L32(st, op->b);
    u32 ge;
    const u32 r = packed<L, S, K>(a, b, ge);
    S32(st, op->d, r);
    if constexpr (GE)
        S32(st, op->c, ge);
    NEXT();
}

template <bool S, bool ADD_HI, bool HALVING, bool GE>
HANDLER(h_packed_asx) {
    const u32 a = L32(st, op->a);
    const u32 b = L32(st, op->b);
    u32 ge;
    const u32 r = packed_asx<S, ADD_HI, HALVING>(a, b, ge);
    S32(st, op->d, r);
    if constexpr (GE)
        S32(st, op->c, ge);
    NEXT();
}

HANDLER(h_usad8) {
    const u32 a = L32(st, op->a);
    const u32 b = L32(st, op->b);
    u32 sum = 0;
    for (int i = 0; i < 4; ++i) {
        const s32 x = (a >> (8 * i)) & 0xFF;
        const s32 y = (b >> (8 * i)) & 0xFF;
        sum += static_cast<u32>(x > y ? x - y : y - x);
    }
    S32(st, op->d, sum);
    NEXT();
}

HANDLER(h_packed_select) {
    const u32 ge = L32(st, op->a);
    const u32 a = L32(st, op->b);
    const u32 b = L32(st, op->c);
    S32(st, op->d, (ge & b) | (~ge & a));
    NEXT();
}

template <typename H>
static void compile_with_ge(Ctx &c, IR::Inst *inst, Handler plain, Handler with_ge) {
    const u16 a = c.src(inst->GetArg(0));
    const u16 b = c.src(inst->GetArg(1));
    const bool ge = c.has_pseudo(inst, O::GetGEFromOp);
    const u16 g = ge ? c.pseudo(inst, O::GetGEFromOp) : 0;
    const u16 d = c.dst(inst);
    Op &o = c.emit(ge ? with_ge : plain);
    o.d = d;
    o.a = a;
    o.b = b;
    o.c = g;
}

#define PACKED(L, S, K) compile_with_ge<void>(c, inst, &h_packed<L, S, K, false>, &h_packed<L, S, K, true>)
#define PACKED_ASX(S, HI, HALF) compile_with_ge<void>(c, inst, &h_packed_asx<S, HI, HALF, false>, &h_packed_asx<S, HI, HALF, true>)

// --- CRC32 (ARMv8 only, kept for completeness)

template <u32 POLY, int BYTES>
HANDLER(h_crc32) {
    u32 crc = L32(st, op->a);
    const u32 value = L32(st, op->b);
    crc ^= BYTES == 4 ? value : (value & ((1u << (8 * BYTES)) - 1));
    for (int i = 0; i < 8 * BYTES; ++i)
        crc = (crc >> 1) ^ (POLY & (0u - (crc & 1)));
    S32(st, op->d, crc);
    NEXT();
}

// --- A32 context

HANDLER(h_get_cpsr) {
    const u32 ge = st->cpsr_ge;
    const u32 upper = st->upper;
    u32 cpsr = st->cpsr_nzcv | st->cpsr_q | st->cpsr_jaifm;
    cpsr |= (ge & 0x80000000) ? 1u << 19 : 0;
    cpsr |= (ge & 0x00800000) ? 1u << 18 : 0;
    cpsr |= (ge & 0x00008000) ? 1u << 17 : 0;
    cpsr |= (ge & 0x00000080) ? 1u << 16 : 0;
    cpsr |= (upper & 2) ? 1u << 9 : 0;
    cpsr |= (upper & 1) ? 1u << 5 : 0;
    cpsr |= upper & 0b11111100'00000000;
    cpsr |= (upper & 0b00000011'00000000) << 17;
    S32(st, op->d, cpsr);
    NEXT();
}

HANDLER(h_set_cpsr) {
    const u32 cpsr = L32(st, op->a);
    st->cpsr_nzcv = cpsr & 0xF0000000;
    st->cpsr_q = cpsr & (1u << 27);
    u32 ge = 0;
    ge |= (cpsr & (1u << 19)) ? 0xFF000000 : 0;
    ge |= (cpsr & (1u << 18)) ? 0x00FF0000 : 0;
    ge |= (cpsr & (1u << 17)) ? 0x0000FF00 : 0;
    ge |= (cpsr & (1u << 16)) ? 0x000000FF : 0;
    st->cpsr_ge = ge;
    st->cpsr_jaifm = cpsr & 0x010001DF;
    u32 upper = st->upper & 0xFFFF0000;
    upper |= cpsr & 0xFC00;
    upper |= (cpsr >> 17) & 0x300;
    upper |= (cpsr >> 8) & 2;
    upper |= (cpsr >> 5) & 1;
    st->upper = upper;
    NEXT();
}

HANDLER(h_set_nzcv) {
    st->cpsr_nzcv = L32(st, op->a);
    NEXT();
}

HANDLER(h_set_nzcv_raw) {
    st->cpsr_nzcv = L32(st, op->a) & 0xF0000000;
    NEXT();
}

HANDLER(h_set_nzcvq) {
    const u32 v = L32(st, op->a);
    st->cpsr_nzcv = v & 0xF0000000;
    st->cpsr_q = v & 0x08000000;
    NEXT();
}

HANDLER(h_set_nz) {
    const u32 nz = L32(st, op->a);
    st->cpsr_nzcv = (st->cpsr_nzcv & 0x30000000) | nz;
    NEXT();
}

// Carry from b, or the constant in i0 when CI
template <bool CI>
HANDLER(h_set_nzc) {
    const u32 nz = L32(st, op->a);
    const u32 carry = CI ? op->i0 : (L32(st, op->b) << 29);
    st->cpsr_nzcv = (st->cpsr_nzcv & 0x10000000) | nz | carry;
    NEXT();
}

// NZ worked out from the value itself (folded GetNZFromOp)
template <bool W64>
inline u32 nz_of(const State *st, u16 off) {
    if constexpr (W64)
        return nz64(L64(st, off));
    else
        return nz32(L32(st, off));
}

template <bool W64>
HANDLER(h_set_nz_of) {
    const u32 nz = nz_of<W64>(st, op->a);
    st->cpsr_nzcv = (st->cpsr_nzcv & 0x30000000) | nz;
    NEXT();
}

template <bool W64, bool CI>
HANDLER(h_set_nzc_of) {
    const u32 nz = nz_of<W64>(st, op->a);
    const u32 carry = CI ? op->i0 : (L32(st, op->b) << 29);
    st->cpsr_nzcv = (st->cpsr_nzcv & 0x10000000) | nz | carry;
    NEXT();
}

template <bool W64>
HANDLER(h_set_nzcv_of) {
    st->cpsr_nzcv = nz_of<W64>(st, op->a);
    NEXT();
}

HANDLER(h_get_c) {
    S32(st, op->d, (st->cpsr_nzcv >> 29) & 1u);
    NEXT();
}

HANDLER(h_or_q) {
    st->cpsr_q |= (L32(st, op->a) & 1u) << 27;
    NEXT();
}

HANDLER(h_set_ge_compressed) {
    const u32 g = L32(st, op->a) >> 16;
    u32 ge = 0;
    ge |= (g & 1) ? 0x000000FF : 0;
    ge |= (g & 2) ? 0x0000FF00 : 0;
    ge |= (g & 4) ? 0x00FF0000 : 0;
    ge |= (g & 8) ? 0xFF000000 : 0;
    st->cpsr_ge = ge;
    NEXT();
}

// PC and upper descriptor in one go: i0 is the upper descriptor without the T bit
HANDLER(h_bx) {
    const u32 pc = L32(st, op->a);
    if (pc & 1) {
        st->regs[15] = pc & ~1u;
        st->upper = op->i0 | 1;
    } else {
        st->regs[15] = pc & ~3u;
        st->upper = op->i0;
    }
    NEXT();
}

HANDLER(h_bx_imm) {
    st->regs[15] = op->i0;
    st->upper = op->i1;
    NEXT();
}

HANDLER(h_get_fpscr) {
    const u32 fpsr = static_cast<u32>(read_fpsr()) & FPSR_MASK;
    S32(st, op->d, (st->upper & 0xFFFF0000) | fpsr | st->fpsr_nzcv);
    NEXT();
}

HANDLER(h_set_fpscr) {
    const u32 v = L32(st, op->a);
    st->fpsr_nzcv = v & 0xF0000000;
    st->fpsr = v & FPSR_MASK;
    st->upper = (st->upper & 0x0000FFFF) | (v & FPSCR_MODE_MASK);
    write_fpsr(v & FPSR_MASK);
    write_fpcr(st->upper & HOST_FPCR_MASK);
    NEXT();
}

HANDLER(h_push_rsb) {
    const u64 loc = op->i0 | (static_cast<u64>(op->i1) << 32);
    const Op *target = reinterpret_cast<const Op *>(op->p);
    if (!target) [[unlikely]] {
        const Engine::FastEntry &e = st->engine->fast[Engine::fast_index(loc)];
        if (e.loc == loc && e.block) {
            target = e.block->ops();
            const_cast<Op *>(op)->p = reinterpret_cast<u64>(target);
        }
    }
    const u32 index = st->rsb_index;
    st->rsb_loc[index] = loc;
    st->rsb_target[index] = target;
    st->rsb_index = (index + 1) & (RSB_SIZE - 1);
    NEXT();
}

namespace {

u32 upper_without_step(const IR::LocationDescriptor &loc) {
    return static_cast<u32>(loc.Value() >> 32) & ~UPPER_SINGLE_STEP;
}

void store_imm32(Ctx &c, u16 loc, u32 value) {
    c.imm32(loc, value);
}

void copy32(Ctx &c, u16 to, u16 from) {
    c.copy(to, from, 4);
}

} // namespace

bool compile_int(Ctx &c, IR::Inst *inst) {
    switch (inst->GetOpcode()) {
    // Values
    case O::Pack2x32To1x64:
        c.op2(inst, &h_pack2x32);
        return true;
    case O::LeastSignificantWord:
        c.op1(inst, &h_lsw);
        return true;
    case O::LeastSignificantHalf:
        c.op1(inst, &h_uxth);
        return true;
    case O::LeastSignificantByte:
        c.op1(inst, &h_uxtb);
        return true;
    case O::MostSignificantWord:
        if (c.has_pseudo(inst, O::GetCarryFromOp)) {
            const u16 a = c.src(inst->GetArg(0));
            const u16 carry = c.pseudo(inst, O::GetCarryFromOp);
            const u16 d = c.dst(inst);
            Op &o = c.emit(&h_msw_c);
            o.d = d;
            o.a = a;
            o.c = carry;
        } else {
            c.op1(inst, &h_msw);
        }
        return true;
    case O::IsZero32:
        c.op1(inst, &h_iszero32);
        return true;
    case O::IsZero64:
        c.op1(inst, &h_iszero64);
        return true;
    case O::GetNZFromOp:
    case O::GetNZCVFromOp: {
        // Identity removal can leave the producer as a raw immediate. GetInst asserts unless the value is an instruction.
        const IR::Value arg = inst->GetArg(0);
        const u16 d = c.dst(inst);
        if (arg.IsImmediate()) {
            const u64 bits = arg.GetImmediateAsU64();
            u32 flags = 0;
            switch (arg.GetType()) {
            case IR::Type::U64:
                flags = nz64(bits);
                break;
            case IR::Type::U32:
                flags = nz32(static_cast<u32>(bits));
                break;
            case IR::Type::U16:
                flags = (static_cast<u32>(bits) & 0x8000u ? 0x80000000u : 0u) | ((bits & 0xffffu) == 0 ? 0x40000000u : 0u);
                break;
            case IR::Type::U8:
            case IR::Type::U1:
                flags = (static_cast<u32>(bits) & 0x80u ? 0x80000000u : 0u) | ((bits & 0xffu) == 0 ? 0x40000000u : 0u);
                break;
            default:
                c.unimplemented(inst);
                return true;
            }
            c.imm32(d, flags);
            return true;
        }
        IR::Inst *x = arg.GetInst();
        const bool wide = x->GetType() == IR::Type::U64;
        const u16 a = c.src(arg);
        Op &o = c.emit(wide ? &h_nz64 : &h_nz32);
        o.d = d;
        o.a = a;
        return true;
    }
    case O::GetCFlagFromNZCV:
        c.op1(inst, &h_cflag_from_nzcv);
        return true;
    case O::ConditionalSelect32:
    case O::ConditionalSelectNZCV:
    case O::ConditionalSelect64: {
        const IR::Cond cond = inst->GetArg(0).GetCond();
        const u16 a = c.src(inst->GetArg(1));
        const u16 b = c.src(inst->GetArg(2));
        const u16 d = c.dst(inst);
        Op &o = c.emit(inst->GetOpcode() == O::ConditionalSelect64 ? csel_handler<64>(cond) : csel_handler<32>(cond));
        o.d = d;
        o.a = a;
        o.b = b;
        return true;
    }

    // Shifts
    case O::LogicalShiftLeft32:
        compile_shift32<0>(c, inst);
        return true;
    case O::LogicalShiftRight32:
        compile_shift32<1>(c, inst);
        return true;
    case O::ArithmeticShiftRight32:
        compile_shift32<2>(c, inst);
        return true;
    case O::RotateRight32:
        compile_shift32<3>(c, inst);
        return true;
    case O::LogicalShiftLeft64:
        compile_shift64<0>(c, inst);
        return true;
    case O::LogicalShiftRight64:
        compile_shift64<1>(c, inst);
        return true;
    case O::ArithmeticShiftRight64:
        compile_shift64<2>(c, inst);
        return true;
    case O::RotateRight64:
        compile_shift64<3>(c, inst);
        return true;
    case O::RotateRightExtended: {
        const bool want_c = c.has_pseudo(inst, O::GetCarryFromOp);
        const u16 a = c.src(inst->GetArg(0));
        const u16 b = c.src(inst->GetArg(1));
        const u16 carry = want_c ? c.pseudo(inst, O::GetCarryFromOp) : 0;
        const u16 d = c.dst(inst);
        Op &o = c.emit(want_c ? &h_rrx<true> : &h_rrx<false>);
        o.d = d;
        o.a = a;
        o.b = b;
        o.c = carry;
        return true;
    }

    // Arithmetic and logic
    case O::Add32:
        compile_addsub(c, inst, false, false);
        return true;
    case O::Add64:
        compile_addsub(c, inst, false, true);
        return true;
    case O::Sub32:
        compile_addsub(c, inst, true, false);
        return true;
    case O::Sub64:
        compile_addsub(c, inst, true, true);
        return true;
    case O::Mul32:
        bin32<Mul32F>(c, inst);
        return true;
    case O::Mul64:
        bin64<Mul64F>(c, inst);
        return true;
    case O::And32:
        bin32<And32F>(c, inst);
        return true;
    case O::And64:
        bin64<And64F>(c, inst);
        return true;
    case O::AndNot32:
        bin32<AndNot32F>(c, inst);
        return true;
    case O::AndNot64:
        bin64<AndNot64F>(c, inst);
        return true;
    case O::Eor32:
        bin32<Eor32F>(c, inst);
        return true;
    case O::Eor64:
        bin64<Eor64F>(c, inst);
        return true;
    case O::Or32:
        bin32<Or32F>(c, inst);
        return true;
    case O::Or64:
        bin64<Or64F>(c, inst);
        return true;
    case O::Not32:
        c.op1(inst, &h_not32);
        return true;
    case O::Not64:
        c.op1(inst, &h_not64);
        return true;

    // Extension and bit ops
    case O::SignExtendByteToWord:
        c.op1(inst, &h_sxtb);
        return true;
    case O::SignExtendHalfToWord:
        c.op1(inst, &h_sxth);
        return true;
    case O::SignExtendByteToLong:
        c.op1(inst, &h_sxtb64);
        return true;
    case O::SignExtendHalfToLong:
        c.op1(inst, &h_sxth64);
        return true;
    case O::SignExtendWordToLong:
        c.op1(inst, &h_sxtw64);
        return true;
    case O::ZeroExtendByteToWord:
        c.op1(inst, &h_uxtb);
        return true;
    case O::ZeroExtendHalfToWord:
        c.op1(inst, &h_uxth);
        return true;
    case O::ZeroExtendByteToLong:
        c.op1(inst, &h_uxtb64);
        return true;
    case O::ZeroExtendHalfToLong:
        c.op1(inst, &h_uxth64);
        return true;
    case O::ZeroExtendWordToLong:
        c.op1(inst, &h_uxtw64);
        return true;
    case O::ZeroExtendLongToQuad:
        c.op1(inst, &h_zext_quad);
        return true;
    case O::ByteReverseWord:
        c.op1(inst, &h_rev32);
        return true;
    case O::ByteReverseHalf:
        c.op1(inst, &h_rev16);
        return true;
    case O::ByteReverseDual:
        c.op1(inst, &h_rev64);
        return true;
    case O::CountLeadingZeros32:
        c.op1(inst, &h_clz32);
        return true;
    case O::CountLeadingZeros64:
        c.op1(inst, &h_clz64);
        return true;

    // Saturation
    case O::SignedSaturatedAddWithFlag32:
    case O::SignedSaturatedSubWithFlag32: {
        const u16 a = c.src(inst->GetArg(0));
        const u16 b = c.src(inst->GetArg(1));
        const u16 v = c.pseudo(inst, O::GetOverflowFromOp);
        const u16 d = c.dst(inst);
        Op &o = c.emit(inst->GetOpcode() == O::SignedSaturatedSubWithFlag32 ? &h_qaddsub32<true> : &h_qaddsub32<false>);
        o.d = d;
        o.a = a;
        o.b = b;
        o.c = v;
        return true;
    }
    case O::SignedSaturation:
    case O::UnsignedSaturation: {
        const u16 a = c.src(inst->GetArg(0));
        const u16 v = c.pseudo(inst, O::GetOverflowFromOp);
        const u16 d = c.dst(inst);
        Op &o = c.emit(inst->GetOpcode() == O::SignedSaturation ? &h_ssat : &h_usat);
        o.d = d;
        o.a = a;
        o.c = v;
        o.i0 = inst->GetArg(1).GetU8();
        return true;
    }

    // Packed
    case O::PackedAddU8:
        PACKED(Lanes8, false, 0);
        return true;
    case O::PackedAddS8:
        PACKED(Lanes8, true, 0);
        return true;
    case O::PackedSubU8:
        PACKED(Lanes8, false, 1);
        return true;
    case O::PackedSubS8:
        PACKED(Lanes8, true, 1);
        return true;
    case O::PackedAddU16:
        PACKED(Lanes16, false, 0);
        return true;
    case O::PackedAddS16:
        PACKED(Lanes16, true, 0);
        return true;
    case O::PackedSubU16:
        PACKED(Lanes16, false, 1);
        return true;
    case O::PackedSubS16:
        PACKED(Lanes16, true, 1);
        return true;
    case O::PackedAddSubU16:
        PACKED_ASX(false, true, false);
        return true;
    case O::PackedAddSubS16:
        PACKED_ASX(true, true, false);
        return true;
    case O::PackedSubAddU16:
        PACKED_ASX(false, false, false);
        return true;
    case O::PackedSubAddS16:
        PACKED_ASX(true, false, false);
        return true;
    case O::PackedHalvingAddU8:
        PACKED(Lanes8, false, 2);
        return true;
    case O::PackedHalvingAddS8:
        PACKED(Lanes8, true, 2);
        return true;
    case O::PackedHalvingSubU8:
        PACKED(Lanes8, false, 3);
        return true;
    case O::PackedHalvingSubS8:
        PACKED(Lanes8, true, 3);
        return true;
    case O::PackedHalvingAddU16:
        PACKED(Lanes16, false, 2);
        return true;
    case O::PackedHalvingAddS16:
        PACKED(Lanes16, true, 2);
        return true;
    case O::PackedHalvingSubU16:
        PACKED(Lanes16, false, 3);
        return true;
    case O::PackedHalvingSubS16:
        PACKED(Lanes16, true, 3);
        return true;
    case O::PackedHalvingAddSubU16:
        PACKED_ASX(false, true, true);
        return true;
    case O::PackedHalvingAddSubS16:
        PACKED_ASX(true, true, true);
        return true;
    case O::PackedHalvingSubAddU16:
        PACKED_ASX(false, false, true);
        return true;
    case O::PackedHalvingSubAddS16:
        PACKED_ASX(true, false, true);
        return true;
    case O::PackedSaturatedAddU8:
        PACKED(Lanes8, false, 4);
        return true;
    case O::PackedSaturatedAddS8:
        PACKED(Lanes8, true, 4);
        return true;
    case O::PackedSaturatedSubU8:
        PACKED(Lanes8, false, 5);
        return true;
    case O::PackedSaturatedSubS8:
        PACKED(Lanes8, true, 5);
        return true;
    case O::PackedSaturatedAddU16:
        PACKED(Lanes16, false, 4);
        return true;
    case O::PackedSaturatedAddS16:
        PACKED(Lanes16, true, 4);
        return true;
    case O::PackedSaturatedSubU16:
        PACKED(Lanes16, false, 5);
        return true;
    case O::PackedSaturatedSubS16:
        PACKED(Lanes16, true, 5);
        return true;
    case O::PackedAbsDiffSumU8:
        c.op2(inst, &h_usad8);
        return true;
    case O::PackedSelect:
        c.op3(inst, &h_packed_select);
        return true;

    case O::CRC32Castagnoli8:
        c.op2(inst, &h_crc32<0x82F63B78u, 1>);
        return true;
    case O::CRC32Castagnoli16:
        c.op2(inst, &h_crc32<0x82F63B78u, 2>);
        return true;
    case O::CRC32Castagnoli32:
        c.op2(inst, &h_crc32<0x82F63B78u, 4>);
        return true;
    case O::CRC32ISO8:
        c.op2(inst, &h_crc32<0xEDB88320u, 1>);
        return true;
    case O::CRC32ISO16:
        c.op2(inst, &h_crc32<0xEDB88320u, 2>);
        return true;
    case O::CRC32ISO32:
        c.op2(inst, &h_crc32<0xEDB88320u, 4>);
        return true;

    // A32 context
    case O::A32SetCheckBit: {
        const IR::Value v = inst->GetArg(0);
        if (v.IsImmediate())
            store_imm32(c, offsetof(State, check_bit), v.GetU1() ? 1 : 0);
        else
            copy32(c, offsetof(State, check_bit), c.src(v));
        return true;
    }
    case O::A32GetCpsr: {
        const u16 d = c.dst(inst);
        c.emit(&h_get_cpsr).d = d;
        return true;
    }
    case O::A32SetCpsr: {
        const u16 a = c.src(inst->GetArg(0));
        c.emit(&h_set_cpsr).a = a;
        return true;
    }
    case O::A32SetCpsrNZCV: {
        if (IR::Inst *x = c.fused_nz(inst)) {
            const u16 a = c.src(IR::Value(x));
            c.emit(x->GetType() == IR::Type::U64 ? &h_set_nzcv_of<true> : &h_set_nzcv_of<false>).a = a;
            return true;
        }
        const IR::Value v = inst->GetArg(0);
        if (v.IsImmediate()) {
            // Empty NZCV marker carries no bits. A folded integer immediate is already the flag word.
            const u32 flags = v.GetType() == IR::Type::NZCVFlags ? 0 : (v.GetU32() & 0xF0000000);
            store_imm32(c, OFF_NZCV, flags);
            return true;
        }
        const u16 a = c.src(v);
        if (a != OFF_NZCV)
            c.emit(&h_set_nzcv).a = a;
        return true;
    }
    case O::A32SetCpsrNZCVRaw: {
        const u16 a = c.src(inst->GetArg(0));
        c.emit(&h_set_nzcv_raw).a = a;
        return true;
    }
    case O::A32SetCpsrNZCVQ: {
        const u16 a = c.src(inst->GetArg(0));
        c.emit(&h_set_nzcvq).a = a;
        return true;
    }
    case O::A32SetCpsrNZ: {
        if (IR::Inst *x = c.fused_nz(inst)) {
            const u16 a = c.src(IR::Value(x));
            c.emit(x->GetType() == IR::Type::U64 ? &h_set_nz_of<true> : &h_set_nz_of<false>).a = a;
            return true;
        }
        const u16 a = c.src(inst->GetArg(0));
        c.emit(&h_set_nz).a = a;
        return true;
    }
    case O::A32SetCpsrNZC: {
        const IR::Value carry = inst->GetArg(1);
        const bool ci = carry.IsImmediate();
        if (IR::Inst *x = c.fused_nz(inst)) {
            const u16 a = c.src(IR::Value(x));
            const u16 b = ci ? 0 : c.src(carry);
            const bool wide = x->GetType() == IR::Type::U64;
            Op &o = c.emit(wide ? (ci ? &h_set_nzc_of<true, true> : &h_set_nzc_of<true, false>)
                                : (ci ? &h_set_nzc_of<false, true> : &h_set_nzc_of<false, false>));
            o.a = a;
            o.b = b;
            o.i0 = ci && carry.GetU1() ? 0x20000000u : 0u;
            return true;
        }
        const u16 a = c.src(inst->GetArg(0));
        const u16 b = ci ? 0 : c.src(carry);
        Op &o = c.emit(ci ? &h_set_nzc<true> : &h_set_nzc<false>);
        o.a = a;
        o.b = b;
        o.i0 = ci && carry.GetU1() ? 0x20000000u : 0u;
        return true;
    }
    case O::A32GetCFlag: {
        const u16 d = c.dst(inst);
        c.emit(&h_get_c).d = d;
        return true;
    }
    case O::A32OrQFlag: {
        const IR::Value v = inst->GetArg(0);
        if (v.IsImmediate()) {
            if (v.GetU1()) {
                const u16 a = c.src(v);
                c.emit(&h_or_q).a = a;
            }
            return true;
        }
        const u16 a = c.src(v);
        c.emit(&h_or_q).a = a;
        return true;
    }
    case O::A32GetGEFlags: {
        const u16 d = c.dst(inst);
        copy32(c, d, offsetof(State, cpsr_ge));
        return true;
    }
    case O::A32SetGEFlags: {
        const IR::Value v = inst->GetArg(0);
        if (v.IsImmediate())
            store_imm32(c, offsetof(State, cpsr_ge), v.GetU32());
        else
            copy32(c, offsetof(State, cpsr_ge), c.src(v));
        return true;
    }
    case O::A32SetGEFlagsCompressed: {
        const u16 a = c.src(inst->GetArg(0));
        c.emit(&h_set_ge_compressed).a = a;
        return true;
    }
    case O::A32BXWritePC: {
        const Dynarmic::A32::LocationDescriptor end{ c.block.EndLocation() };
        const u32 upper_without_t = upper_without_step(end.SetSingleStepping(false)) & ~1u;
        const IR::Value v = inst->GetArg(0);
        if (v.IsImmediate()) {
            const u32 pc = v.GetU32();
            Op &o = c.emit(&h_bx_imm);
            o.i0 = (pc & 1) ? pc & ~1u : pc & ~3u;
            o.i1 = upper_without_t | (pc & 1);
        } else {
            const u16 a = c.src(v);
            Op &o = c.emit(&h_bx);
            o.a = a;
            o.i0 = upper_without_t;
        }
        return true;
    }
    case O::A32UpdateUpperLocationDescriptor: {
        for (IR::Inst &other : c.block) {
            if (other.GetOpcode() == O::A32BXWritePC)
                return true;
        }
        const u32 old_upper = upper_without_step(c.block.Location());
        const u32 new_upper = upper_without_step(c.block.EndLocation());
        if (old_upper != new_upper)
            store_imm32(c, offsetof(State, upper), new_upper);
        return true;
    }
    case O::A32GetFpscr: {
        const u16 d = c.dst(inst);
        c.emit(&h_get_fpscr).d = d;
        return true;
    }
    case O::A32SetFpscr: {
        const u16 a = c.src(inst->GetArg(0));
        c.emit(&h_set_fpscr).a = a;
        return true;
    }
    case O::A32GetFpscrNZCV: {
        const u16 d = c.dst(inst);
        copy32(c, d, offsetof(State, fpsr_nzcv));
        return true;
    }
    case O::A32SetFpscrNZCV: {
        const IR::Value v = inst->GetArg(0);
        if (v.IsImmediate())
            store_imm32(c, offsetof(State, fpsr_nzcv), v.GetU32() & 0xF0000000);
        else
            copy32(c, offsetof(State, fpsr_nzcv), c.src(v));
        return true;
    }
    case O::PushRSB: {
        const u64 loc = inst->GetArg(0).GetU64();
        Op &o = c.emit(&h_push_rsb);
        o.i0 = static_cast<u32>(loc);
        o.i1 = static_cast<u32>(loc >> 32);
        o.p = 0;
        return true;
    }
    default:
        return false;
    }
}

} // namespace interp

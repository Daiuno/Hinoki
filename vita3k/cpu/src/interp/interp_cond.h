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

#pragma once

#include "interp_core.h"

#include <dynarmic/ir/cond.h>

namespace interp {

/// ARM condition C (an IR::Cond value) against NZCV in bits 31..28.
template <int C>
inline bool cond_holds(u32 f) {
    const bool n = (f >> 31) & 1;
    const bool z = (f >> 30) & 1;
    const bool c = (f >> 29) & 1;
    const bool v = (f >> 28) & 1;
    using Dynarmic::IR::Cond;
    switch (static_cast<Cond>(C)) {
    case Cond::EQ: return z;
    case Cond::NE: return !z;
    case Cond::CS: return c;
    case Cond::CC: return !c;
    case Cond::MI: return n;
    case Cond::PL: return !n;
    case Cond::VS: return v;
    case Cond::VC: return !v;
    case Cond::HI: return c && !z;
    case Cond::LS: return !c || z;
    case Cond::GE: return n == v;
    case Cond::LT: return n != v;
    case Cond::GT: return !z && n == v;
    case Cond::LE: return z || n != v;
    default: return true;
    }
}

} // namespace interp

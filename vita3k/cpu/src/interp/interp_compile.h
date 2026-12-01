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

#include <dynarmic/ir/basic_block.h>
#include <dynarmic/ir/microinstruction.h>
#include <dynarmic/ir/opcodes.h>
#include <dynarmic/ir/value.h>

#include <vector>

namespace interp {

namespace IR = Dynarmic::IR;

constexpr u16 OFF_SINK = offsetof(State, sink);
constexpr u16 OFF_ZERO = offsetof(State, zero);
constexpr u16 OFF_NZCV = offsetof(State, cpsr_nzcv);

/// Per-value facts the compiler works out before emitting.
struct ValueInfo {
    int def = -1;          // position of the inst
    int last_use = -1;     // position of the last op that reads it
    u16 loc = 0;           // where the value lives once defined
    bool has_loc = false;
    bool owns_slot = false;
    bool elided = false;   // no op of its own
    bool alias = false;    // a register read that reads the register itself
};

/// Compilation state of one block; the ops files emit through it.
class Ctx {
public:
    Ctx(Engine &engine, IR::Block &block);

    Engine &engine;
    IR::Block &block;
    MemMode mem_mode;
    u32 fpcr;       // host FPCR the block runs with
    u32 fpcr_std;   // ASIMD standard value
    bool ignore_standard_fpcr;
    u32 block_pc;
    bool failed = false;

    std::vector<Op> ops;

    // --- for the ops files

    /// Appends an op. Compute every operand (src/dst) before calling: those may emit ops too.
    Op &emit(Handler fn);
    /// Location of a value, an immediate is copied to a temporary first.
    u16 src(const IR::Value &value);
    /// Location of a 32-bit-or-smaller value, or nothing if immediate (then `imm` is set).
    bool src_or_imm(const IR::Value &value, u16 &loc, u64 &imm);
    /// Where an inst writes its result (the sink when nothing reads it).
    u16 dst(IR::Inst *inst);
    /// Where a producer writes the result of its pseudo-op (the sink if there is none).
    u16 pseudo(IR::Inst *inst, IR::Opcode pseudo_op);
    bool has_pseudo(IR::Inst *inst, IR::Opcode pseudo_op);
    /// The value a SetCpsrNZ/NZC/NZCV reads NZ from directly (its NZ pseudo-op was folded), if any.
    IR::Inst *fused_nz(IR::Inst *inst) const;
    /// Address operand of a memory op: base location plus a folded constant offset.
    void address(const IR::Value &vaddr, u16 &base, u32 &offset);
    /// Location of a register that a Get aliases or a Set writes.
    static u16 reg_loc(unsigned reg);
    static u16 ext_loc(unsigned byte_offset);
    /// Logs and makes the block stop at the inst.
    void unimplemented(IR::Inst *inst);
    u32 inst_pc(IR::Inst *inst) const;

    /// Plain copies (4, 8 or 16 bytes) and constants into a location.
    void copy(u16 to, u16 from, unsigned bytes);
    void imm32(u16 to, u32 value);
    void imm64(u16 to, u64 value);

    // Shapes most ops take
    void op1(IR::Inst *inst, Handler fn);
    void op2(IR::Inst *inst, Handler fn);
    void op3(IR::Inst *inst, Handler fn);
    void op1_imm(IR::Inst *inst, Handler fn); // d = f(a, i0 = arg1)

    // --- driver
    void analyse();
    void emit_body();
    void release_after(IR::Inst *inst);

    std::vector<IR::Inst *> insts;
    std::vector<ValueInfo> info;
    std::vector<IR::Inst *> nz_source; // per inst: folded NZ source
    std::vector<IR::Inst *> addr_add;  // per inst: folded address add
    std::vector<u16> free_slots;
    std::vector<u16> temps;
    int position = 0;

    ValueInfo &vi(const IR::Inst *inst) { return info[inst->GetName()]; }
    const ValueInfo &vi(const IR::Inst *inst) const { return info[inst->GetName()]; }
    u16 alloc_slot();
    void free_slot(u16 loc) { free_slots.push_back(loc); }
};

// Each returns false when it does not handle the opcode
bool compile_int(Ctx &c, IR::Inst *inst);
bool compile_mem(Ctx &c, IR::Inst *inst);
bool compile_vec(Ctx &c, IR::Inst *inst);
bool compile_fp(Ctx &c, IR::Inst *inst);
bool compile_rest(Ctx &c, IR::Inst *inst);

/// Handler that logs once and stops the CPU (unimplemented IR, failed compile).
void emit_stop_op(Ctx &c, u32 pc, const char *what);

} // namespace interp

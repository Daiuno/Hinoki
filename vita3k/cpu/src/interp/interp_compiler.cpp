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

#include "interp_compile.h"
#include "interp_cond.h"

#include <chrono>
#include <thread>

#if defined(VITA3K_PLATFORM_IOS)
#include <sched.h>
#endif

#include <util/log.h>

#include <dynarmic/frontend/A32/a32_location_descriptor.h>
#include <dynarmic/frontend/A32/a32_types.h>
#include <dynarmic/frontend/A32/translate/a32_translate.h>
#include <dynarmic/frontend/A32/translate/translate_callbacks.h>
#include <dynarmic/interface/A32/arch_version.h>
#include <dynarmic/ir/opt/passes.h>
#include <dynarmic/ir/terminal.h>

#include <algorithm>
#include <new>

namespace interp {

namespace A32 = Dynarmic::A32;
using O = IR::Opcode;

// --- copies and constants

HANDLER(h_mov32) {
    sto<u32>(st, op->d, ld<u32>(st, op->a));
    NEXT();
}

HANDLER(h_mov64) {
    sto<u64>(st, op->d, ld<u64>(st, op->a));
    NEXT();
}

HANDLER(h_mov128) {
    stq(st, op->d, ldq(st, op->a));
    NEXT();
}

// A D register read as a vector: the upper half is zero
HANDLER(h_mov64_zx) {
    const u64 v = ld<u64>(st, op->a);
    sto<u64>(st, op->d, v);
    sto<u64>(st, op->d + 8, 0);
    NEXT();
}

HANDLER(h_imm32) {
    sto<u32>(st, op->d, op->i0);
    NEXT();
}

HANDLER(h_imm64) {
    sto<u64>(st, op->d, op->p);
    NEXT();
}

HANDLER(h_stop) {
    {
        HostFpScope fp;
        st->engine->callbacks().unimplemented(reinterpret_cast<const char *>(op->p), op->i0);
    }
    st->regs[15] = op->i0;
}

// A linked block never returns to Engine::run, so a guest spin is invisible there.
// Sample the jump sites. The clock is read once every 65536 jumps.
#if defined(VITA3K_PLATFORM_IOS)
static void note_guest_progress(State *st, u32 pc) {
    thread_local u32 steps = 0;
    thread_local u32 last_pc = ~0u;
    thread_local u32 repeat = 0;
    thread_local std::chrono::steady_clock::time_point last{};
    if ((++steps & 0xFFFFu) != 0)
        return;
    // A guest spin never executes YIELD. Give the core to the thread that should store the flag.
    if (pc == last_pc) {
        if ((++repeat & 31u) == 0)
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        else
            sched_yield();
    } else {
        last_pc = pc;
        repeat = 0;
    }
    const auto now = std::chrono::steady_clock::now();
    if (last.time_since_epoch().count() != 0 && now - last < std::chrono::seconds(2))
        return;
    const u32 counted = steps;
    steps = 0;
    last = now;
    HostFpScope fp;
    st->engine->callbacks().spin(pc, st->regs[14], counted);
}
#else
static void note_guest_progress(State *, u32) {}
#endif

// --- terminals

template <int Kind> // 0: same upper, 1: store upper, 2: store upper and host FPCR
HANDLER(t_link) {
    if constexpr (Kind >= 1)
        st->upper = op->i1;
    if constexpr (Kind == 2)
        write_fpcr(op->i1 & HOST_FPCR_MASK);
    if (st->halt.load(std::memory_order_relaxed)) [[unlikely]] {
        st->regs[15] = op->i0;
        return;
    }
    const Op *next = reinterpret_cast<const Op *>(op->p);
    if (!next) [[unlikely]] {
        {
            HostFpScope fp;
            next = st->engine->link_entry(op->i0 | (static_cast<u64>(op->i1) << 32));
        }
        if (!next) {
            st->regs[15] = op->i0;
            return;
        }
        const_cast<Op *>(op)->p = reinterpret_cast<u64>(next);
    }
    note_guest_progress(st, op->i0);
    JUMP(next);
}

template <int Kind>
HANDLER(t_exit_pc) {
    if constexpr (Kind >= 1)
        st->upper = op->i1;
    if constexpr (Kind == 2)
        write_fpcr(op->i1 & HOST_FPCR_MASK);
    st->regs[15] = op->i0;
}

HANDLER(t_exit) {
}

HANDLER(t_dispatch) {
    if (st->halt.load(std::memory_order_relaxed)) [[unlikely]]
        return;
    const u64 loc = location_of(st);
    const Engine::FastEntry &e = st->engine->fast[Engine::fast_index(loc)];
    if (e.loc == loc && e.block) [[likely]] {
        note_guest_progress(st, st->regs[15]);
        JUMP(e.block->ops());
    }
}

HANDLER(t_pop_rsb) {
    if (st->halt.load(std::memory_order_relaxed)) [[unlikely]]
        return;
    const u64 loc = location_of(st);
    const u32 index = (st->rsb_index - 1) & (RSB_SIZE - 1);
    st->rsb_index = index;
    const Op *target = st->rsb_target[index];
    if (st->rsb_loc[index] == loc && target) [[likely]] {
        note_guest_progress(st, st->regs[15]);
        JUMP(target);
    }
    const Engine::FastEntry &e = st->engine->fast[Engine::fast_index(loc)];
    if (e.loc == loc && e.block)
        JUMP(e.block->ops());
}

HANDLER(t_check_halt) {
    if (st->halt.load(std::memory_order_relaxed)) [[unlikely]]
        return;
    NEXT();
}

HANDLER(t_check_bit) {
    if (st->check_bit)
        JUMP(op + op->i0);
    NEXT();
}

template <int C>
HANDLER(t_if) {
    if (cond_holds<C>(st->cpsr_nzcv))
        JUMP(op + op->i0);
    NEXT();
}

template <int C>
HANDLER(t_cond_failed) {
    if (!cond_holds<C>(st->cpsr_nzcv))
        JUMP(op + op->i0);
    NEXT();
}

template <template <int> class H>
static Handler by_cond(IR::Cond cond) {
    switch (cond) {
#define COND_CASE(c) \
    case IR::Cond::c: return H<static_cast<int>(IR::Cond::c)>::fn;
        COND_CASE(EQ)
        COND_CASE(NE)
        COND_CASE(CS)
        COND_CASE(CC)
        COND_CASE(MI)
        COND_CASE(PL)
        COND_CASE(VS)
        COND_CASE(VC)
        COND_CASE(HI)
        COND_CASE(LS)
        COND_CASE(GE)
        COND_CASE(LT)
        COND_CASE(GT)
        COND_CASE(LE)
#undef COND_CASE
    default:
        return nullptr;
    }
}

template <int C>
struct IfH {
    static constexpr Handler fn = &t_if<C>;
};
template <int C>
struct CondFailedH {
    static constexpr Handler fn = &t_cond_failed<C>;
};

void emit_stop_op(Ctx &c, u32 pc, const char *what) {
    Op &o = c.emit(&h_stop);
    o.i0 = pc;
    o.p = reinterpret_cast<u64>(what);
}

namespace {

u32 upper_of(const IR::LocationDescriptor &loc) {
    return static_cast<u32>(loc.Value() >> 32) & ~UPPER_SINGLE_STEP;
}

struct TermEmitter {
    using result_type = void;

    Ctx &c;
    u32 initial_upper;
    bool single_step;

    void link(const IR::LocationDescriptor &next) {
        const u32 pc = static_cast<u32>(next.Value());
        const u32 upper = upper_of(next);
        const int kind = upper == initial_upper ? 0 : (((upper ^ initial_upper) & HOST_FPCR_MASK) ? 2 : 1);
        Handler fn;
        if (single_step)
            fn = kind == 0 ? &t_exit_pc<0> : (kind == 1 ? &t_exit_pc<1> : &t_exit_pc<2>);
        else
            fn = kind == 0 ? &t_link<0> : (kind == 1 ? &t_link<1> : &t_link<2>);
        Op &o = c.emit(fn);
        o.i0 = pc;
        o.i1 = upper;
        o.p = 0;
    }

    void operator()(const IR::Term::Invalid &) { emit_stop_op(c, c.block_pc, "block without a terminal"); }
    void operator()(const IR::Term::Interpret &t) { emit_stop_op(c, static_cast<u32>(t.next.Value()), "interpret terminal"); }
    void operator()(const IR::Term::ReturnToDispatch &) { c.emit(single_step ? &t_exit : &t_dispatch); }
    void operator()(const IR::Term::LinkBlock &t) { link(t.next); }
    void operator()(const IR::Term::LinkBlockFast &t) { link(t.next); }
    void operator()(const IR::Term::PopRSBHint &) { c.emit(single_step ? &t_exit : &t_pop_rsb); }
    void operator()(const IR::Term::FastDispatchHint &) { c.emit(single_step ? &t_exit : &t_dispatch); }
    void operator()(const IR::Term::If &t) {
        const std::size_t at = c.ops.size();
        c.emit(by_cond<IfH>(t.if_));
        if (!c.ops[at].fn) {
            // AL/NV: always the then branch
            c.ops.pop_back();
            emit(t.then_);
            return;
        }
        emit(t.else_);
        c.ops[at].i0 = static_cast<u32>(c.ops.size() - at);
        emit(t.then_);
    }
    void operator()(const IR::Term::CheckBit &t) {
        const std::size_t at = c.ops.size();
        c.emit(&t_check_bit);
        emit(t.else_);
        c.ops[at].i0 = static_cast<u32>(c.ops.size() - at);
        emit(t.then_);
    }
    void operator()(const IR::Term::CheckHalt &t) {
        c.emit(&t_check_halt);
        emit(t.else_);
    }
    void emit(const IR::Term::Terminal &t) { boost::apply_visitor(*this, t); }
};

bool is_pseudo(O op) {
    switch (op) {
    case O::GetCarryFromOp:
    case O::GetOverflowFromOp:
    case O::GetGEFromOp:
    case O::GetNZCVFromOp:
    case O::GetNZFromOp:
    case O::GetUpperFromOp:
    case O::GetLowerFromOp:
        return true;
    default:
        return false;
    }
}

bool is_add_sub(O op) {
    return op == O::Add32 || op == O::Add64 || op == O::Sub32 || op == O::Sub64;
}

// Pseudo-ops whose value the producer's own op writes
bool producer_computes(IR::Inst *pseudo) {
    switch (pseudo->GetOpcode()) {
    case O::GetCarryFromOp:
    case O::GetOverflowFromOp:
    case O::GetGEFromOp:
        return true;
    case O::GetNZCVFromOp: {
        const IR::Value arg = pseudo->GetArg(0);
        if (arg.IsImmediate())
            return false;
        return is_add_sub(arg.GetInst()->GetOpcode());
    }
    case O::GetUpperFromOp:
    case O::GetLowerFromOp: {
        // Widening lane multiplies have no result of their own; the two halves are these pseudos.
        const IR::Value arg = pseudo->GetArg(0);
        if (arg.IsImmediate())
            return false;
        switch (arg.GetInst()->GetOpcode()) {
        case O::VectorSignedMultiply16:
        case O::VectorSignedMultiply32:
        case O::VectorUnsignedMultiply16:
        case O::VectorUnsignedMultiply32:
            return true;
        default:
            return false;
        }
    }
    default:
        return false;
    }
}

bool is_memory_access(O op) {
    switch (op) {
    case O::A32ReadMemory8:
    case O::A32ReadMemory16:
    case O::A32ReadMemory32:
    case O::A32ReadMemory64:
    case O::A32ExclusiveReadMemory8:
    case O::A32ExclusiveReadMemory16:
    case O::A32ExclusiveReadMemory32:
    case O::A32ExclusiveReadMemory64:
    case O::A32WriteMemory8:
    case O::A32WriteMemory16:
    case O::A32WriteMemory32:
    case O::A32WriteMemory64:
    case O::A32ExclusiveWriteMemory8:
    case O::A32ExclusiveWriteMemory16:
    case O::A32ExclusiveWriteMemory32:
    case O::A32ExclusiveWriteMemory64:
        return true;
    default:
        return false;
    }
}

// Ops that read or write cpsr_nzcv (or run host code that may)
bool touches_nzcv(IR::Inst *inst) {
    switch (inst->GetOpcode()) {
    case O::A32GetCFlag:
    case O::A32GetCpsr:
    case O::A32SetCpsr:
    case O::A32SetCpsrNZCV:
    case O::A32SetCpsrNZCVRaw:
    case O::A32SetCpsrNZCVQ:
    case O::A32SetCpsrNZ:
    case O::A32SetCpsrNZC:
    case O::ConditionalSelect32:
    case O::ConditionalSelect64:
    case O::ConditionalSelectNZCV:
    case O::A32ExceptionRaised:
    case O::A32CallSupervisor:
    case O::CallHostFunction:
    case O::A32CoprocInternalOperation:
    case O::A32CoprocSendOneWord:
    case O::A32CoprocSendTwoWords:
    case O::A32CoprocGetOneWord:
    case O::A32CoprocGetTwoWords:
    case O::A32CoprocLoadWords:
    case O::A32CoprocStoreWords:
        return true;
    case O::Add32:
    case O::Add64:
    case O::Sub32:
    case O::Sub64:
        return inst->GetAssociatedPseudoOperation(O::GetNZCVFromOp) != nullptr;
    default:
        return false;
    }
}

// State byte range a register access covers
struct RegRange {
    u16 begin = 0;
    u16 end = 0;
    bool valid() const { return end > begin; }
    bool overlaps(const RegRange &o) const { return begin < o.end && o.begin < end; }
};

RegRange ext_range(A32::ExtReg reg) {
    const std::size_t n = A32::RegNumber(reg);
    const u16 base = offsetof(State, ext);
    if (A32::IsSingleExtReg(reg))
        return { static_cast<u16>(base + 4 * n), static_cast<u16>(base + 4 * n + 4) };
    if (A32::IsDoubleExtReg(reg))
        return { static_cast<u16>(base + 8 * n), static_cast<u16>(base + 8 * n + 8) };
    return { static_cast<u16>(base + 16 * n), static_cast<u16>(base + 16 * n + 16) };
}

RegRange core_range(A32::Reg reg) {
    const u16 off = static_cast<u16>(4 * static_cast<unsigned>(reg));
    return { off, static_cast<u16>(off + 4) };
}

// Range a Get reads (and aliases), invalid if it cannot alias
RegRange get_range(IR::Inst *inst) {
    switch (inst->GetOpcode()) {
    case O::A32GetRegister:
        return core_range(inst->GetArg(0).GetA32RegRef());
    case O::A32GetExtendedRegister32:
    case O::A32GetExtendedRegister64:
        return ext_range(inst->GetArg(0).GetA32ExtRegRef());
    case O::A32GetVector: {
        const A32::ExtReg reg = inst->GetArg(0).GetA32ExtRegRef();
        return ext_range(reg);
    }
    default:
        return {};
    }
}

// Range a Set (or PC write) writes
RegRange set_range(IR::Inst *inst) {
    switch (inst->GetOpcode()) {
    case O::A32SetRegister:
        return core_range(inst->GetArg(0).GetA32RegRef());
    case O::A32BXWritePC:
        return core_range(A32::Reg::PC);
    case O::A32SetExtendedRegister32:
    case O::A32SetExtendedRegister64:
    case O::A32SetVector:
        return ext_range(inst->GetArg(0).GetA32ExtRegRef());
    default:
        return {};
    }
}

} // namespace

// --- Ctx

Ctx::Ctx(Engine &engine, IR::Block &block)
    : engine(engine)
    , block(block) {
    const EngineConfig &cfg = engine.config();
    mem_mode = cfg.mem_mode;
    ignore_standard_fpcr = cfg.ignore_standard_fpcr;
    const u32 upper = static_cast<u32>(block.Location().Value() >> 32);
    fpcr = upper & HOST_FPCR_MASK;
    // ASIMD standard value: flush-to-zero, default NaN, round to nearest, AHP kept
    fpcr_std = (fpcr & (1u << 26)) | (1u << 25) | (1u << 24);
    block_pc = static_cast<u32>(block.Location().Value());
}

Op &Ctx::emit(Handler fn) {
    ops.push_back(Op{ fn, 0, 0, 0, 0, 0, 0, 0 });
    return ops.back();
}

u16 Ctx::reg_loc(unsigned reg) {
    return static_cast<u16>(offsetof(State, regs) + 4 * reg);
}

u16 Ctx::ext_loc(unsigned byte_offset) {
    return static_cast<u16>(offsetof(State, ext) + byte_offset);
}

u16 Ctx::alloc_slot() {
    if (!free_slots.empty()) {
        const u16 loc = free_slots.back();
        free_slots.pop_back();
        return loc;
    }
    failed = true;
    return OFF_SINK;
}

u16 Ctx::src(const IR::Value &value) {
    if (value.IsImmediate()) {
        const u16 loc = alloc_slot();
        temps.push_back(loc);
        // IsImmediate is true for every non-instruction. The flag pass uses an empty NZCV marker, which has no integer payload.
        if (value.GetType() == IR::Type::NZCVFlags) {
            imm32(loc, 0);
            return loc;
        }
        Op &o = emit(&h_imm64);
        o.d = loc;
        o.p = value.GetImmediateAsU64();
        return loc;
    }
    const ValueInfo &v = vi(value.GetInst());
    if (!v.has_loc) {
        failed = true;
        return OFF_SINK;
    }
    return v.loc;
}

bool Ctx::src_or_imm(const IR::Value &value, u16 &loc, u64 &imm) {
    if (value.IsImmediate()) {
        imm = value.GetType() == IR::Type::NZCVFlags ? 0 : value.GetImmediateAsU64();
        return false;
    }
    loc = src(value);
    return true;
}

u16 Ctx::dst(IR::Inst *inst) {
    ValueInfo &v = vi(inst);
    if (v.has_loc)
        return v.loc;
    if (v.last_use < 0)
        return OFF_SINK;
    v.loc = alloc_slot();
    v.has_loc = true;
    v.owns_slot = true;
    return v.loc;
}

u16 Ctx::pseudo(IR::Inst *inst, IR::Opcode pseudo_op) {
    IR::Inst *p = inst->GetAssociatedPseudoOperation(pseudo_op);
    if (!p)
        return OFF_SINK;
    return dst(p);
}

bool Ctx::has_pseudo(IR::Inst *inst, IR::Opcode pseudo_op) {
    IR::Inst *p = inst->GetAssociatedPseudoOperation(pseudo_op);
    return p && (vi(p).last_use >= 0 || vi(p).has_loc);
}

IR::Inst *Ctx::fused_nz(IR::Inst *inst) const {
    return nz_source[inst->GetName()];
}

void Ctx::address(const IR::Value &vaddr, u16 &base, u32 &offset) {
    if (vaddr.IsImmediate()) {
        base = OFF_ZERO;
        offset = vaddr.GetU32();
        return;
    }
    IR::Inst *a = vaddr.GetInst();
    const O aop = a->GetOpcode();
    if ((aop == O::Add32 || aop == O::Sub32) && vi(a).elided && !vi(a).alias) {
        base = src(a->GetArg(0));
        const u32 k = a->GetArg(1).GetU32();
        offset = a->GetOpcode() == O::Add32 ? k : 0u - k;
        return;
    }
    base = src(vaddr);
    offset = 0;
}

void Ctx::unimplemented(IR::Inst *inst) {
    LOG_ERROR("CPU interpreter: no handler for IR {} (block at 0x{:08X})", IR::GetNameOf(inst->GetOpcode()), block_pc);
    emit_stop_op(*this, block_pc, "IR instruction without an interpreter handler");
}

u32 Ctx::inst_pc(IR::Inst *) const {
    return block_pc;
}

void Ctx::copy(u16 to, u16 from, unsigned bytes) {
    if (to == from)
        return;
    Op &o = emit(bytes == 4 ? &h_mov32 : (bytes == 8 ? &h_mov64 : &h_mov128));
    o.d = to;
    o.a = from;
}

void Ctx::imm32(u16 to, u32 value) {
    Op &o = emit(&h_imm32);
    o.d = to;
    o.i0 = value;
}

void Ctx::imm64(u16 to, u64 value) {
    Op &o = emit(&h_imm64);
    o.d = to;
    o.p = value;
}

void Ctx::op1(IR::Inst *inst, Handler fn) {
    const u16 a = src(inst->GetArg(0));
    const u16 d = dst(inst);
    Op &o = emit(fn);
    o.d = d;
    o.a = a;
}

void Ctx::op2(IR::Inst *inst, Handler fn) {
    const u16 a = src(inst->GetArg(0));
    const u16 b = src(inst->GetArg(1));
    const u16 d = dst(inst);
    Op &o = emit(fn);
    o.d = d;
    o.a = a;
    o.b = b;
}

void Ctx::op3(IR::Inst *inst, Handler fn) {
    const u16 a = src(inst->GetArg(0));
    const u16 b = src(inst->GetArg(1));
    const u16 cc = src(inst->GetArg(2));
    const u16 d = dst(inst);
    Op &o = emit(fn);
    o.d = d;
    o.a = a;
    o.b = b;
    o.c = cc;
}

void Ctx::op1_imm(IR::Inst *inst, Handler fn) {
    const u16 a = src(inst->GetArg(0));
    const u16 d = dst(inst);
    Op &o = emit(fn);
    o.d = d;
    o.a = a;
    o.i0 = static_cast<u32>(inst->GetArg(1).GetImmediateAsU64());
}

// Calls f for every value inst reads when its op runs
template <typename F>
static void for_each_read(Ctx &c, IR::Inst *inst, F &&f) {
    const auto read = [&](const IR::Value &v) {
        if (v.IsEmpty() || v.IsImmediate())
            return;
        f(v.GetInst());
    };
    const O op = inst->GetOpcode();
    if (is_pseudo(op)) {
        if (!producer_computes(inst))
            read(inst->GetArg(0));
        return;
    }
    if (op == O::VectorTable)
        return;
    if (op == O::VectorTableLookup64 || op == O::VectorTableLookup128) {
        read(inst->GetArg(0));
        read(inst->GetArg(2));
        IR::Inst *table = inst->GetArg(1).GetInst();
        for (std::size_t i = 0; i < table->NumArgs(); ++i)
            read(table->GetArg(i));
        return;
    }
    if (IR::Inst *x = c.nz_source[inst->GetName()]) {
        f(x);
        for (std::size_t i = 1; i < inst->NumArgs(); ++i)
            read(inst->GetArg(i));
        return;
    }
    if (IR::Inst *a = c.addr_add[inst->GetName()]) {
        for (std::size_t i = 0; i < inst->NumArgs(); ++i) {
            if (i == 1)
                read(a->GetArg(0));
            else
                read(inst->GetArg(i));
        }
        return;
    }
    for (std::size_t i = 0; i < inst->NumArgs(); ++i)
        read(inst->GetArg(i));
}

void Ctx::analyse() {
    unsigned n = 0;
    for (IR::Inst &inst : block) {
        inst.SetName(n++);
        insts.push_back(&inst);
    }
    info.assign(n, ValueInfo{});
    nz_source.assign(n, nullptr);
    addr_add.assign(n, nullptr);
    for (unsigned i = 0; i < n; ++i)
        info[i].def = static_cast<int>(i);

    free_slots.reserve(NUM_SLOTS);
    for (int i = NUM_SLOTS - 1; i >= 0; --i)
        free_slots.push_back(static_cast<u16>(offsetof(State, slots) + 16 * i));

    // Pseudo-ops a producer computes live from the producer on
    for (IR::Inst *inst : insts) {
        if (is_pseudo(inst->GetOpcode()) && producer_computes(inst)) {
            ValueInfo &v = vi(inst);
            v.def = vi(inst->GetArg(0).GetInst()).def;
            v.elided = true;
        }
    }

    // SetCpsrNZ*/NZCV of a single-use NZ: read the value itself
    for (IR::Inst *inst : insts) {
        const O op = inst->GetOpcode();
        if (op != O::A32SetCpsrNZ && op != O::A32SetCpsrNZC && op != O::A32SetCpsrNZCV)
            continue;
        const IR::Value arg = inst->GetArg(0);
        if (arg.IsImmediate())
            continue;
        IR::Inst *p = arg.GetInst();
        if (p->UseCount() != 1 || p->GetArg(0).IsImmediate())
            continue;
        const O pop = p->GetOpcode();
        IR::Inst *x = p->GetArg(0).GetInst();
        const bool nz_only = pop == O::GetNZFromOp || (pop == O::GetNZCVFromOp && !is_add_sub(x->GetOpcode()));
        if (!nz_only)
            continue;
        const IR::Type t = x->GetType();
        if (t != IR::Type::U32 && t != IR::Type::U64)
            continue;
        nz_source[inst->GetName()] = x;
        vi(p).elided = true;
    }

    // Add/Sub flags straight into cpsr_nzcv when nothing in between looks at it
    for (std::size_t s = 0; s < insts.size(); ++s) {
        IR::Inst *set = insts[s];
        if (set->GetOpcode() != O::A32SetCpsrNZCV || nz_source[set->GetName()])
            continue;
        const IR::Value arg = set->GetArg(0);
        if (arg.IsImmediate())
            continue;
        IR::Inst *p = arg.GetInst();
        if (p->GetOpcode() != O::GetNZCVFromOp || p->UseCount() != 1 || p->GetArg(0).IsImmediate())
            continue;
        IR::Inst *x = p->GetArg(0).GetInst();
        if (!is_add_sub(x->GetOpcode()))
            continue;
        const std::size_t from = x->GetName();
        bool clear = true;
        for (std::size_t k = from + 1; k < s && clear; ++k)
            clear = !touches_nzcv(insts[k]);
        if (!clear)
            continue;
        ValueInfo &pv = vi(p);
        pv.loc = OFF_NZCV;
        pv.has_loc = true;
        pv.owns_slot = false;
        vi(set).elided = true;
    }

    // Address adds that only feed memory ops fold into the access
    for (IR::Inst *inst : insts) {
        const O op = inst->GetOpcode();
        if (op != O::Add32 && op != O::Sub32)
            continue;
        if (inst->GetArg(0).IsImmediate() || !inst->GetArg(1).IsImmediate() || !inst->GetArg(2).IsImmediate())
            continue;
        if (inst->GetArg(2).GetU1() != (op == O::Sub32))
            continue;
        if (inst->HasAssociatedPseudoOperation())
            continue;
        std::size_t uses = 0;
        bool only_addresses = true;
        for (IR::Inst *user : insts) {
            for (std::size_t i = 0; i < user->NumArgs(); ++i) {
                const IR::Value v = user->GetArg(i);
                if (v.IsImmediate() || v.IsEmpty() || v.GetInst() != inst)
                    continue;
                ++uses;
                if (!is_memory_access(user->GetOpcode()) || i != 1)
                    only_addresses = false;
            }
        }
        if (!only_addresses || uses == 0 || uses != inst->UseCount())
            continue;
        vi(inst).elided = true;
        for (IR::Inst *user : insts) {
            if (is_memory_access(user->GetOpcode()) && !user->GetArg(1).IsImmediate() && user->GetArg(1).GetInst() == inst)
                addr_add[user->GetName()] = inst;
        }
    }

    for (IR::Inst *inst : insts) {
        if (inst->GetOpcode() == O::VectorTable)
            vi(inst).elided = true;
    }

    // Liveness at the positions the reads really happen
    for (std::size_t pos = 0; pos < insts.size(); ++pos) {
        IR::Inst *inst = insts[pos];
        if (vi(inst).elided)
            continue;
        for_each_read(*this, inst, [&](IR::Inst *v) {
            ValueInfo &info_v = vi(v);
            info_v.last_use = std::max(info_v.last_use, static_cast<int>(pos));
        });
    }

    // Register writes, by position
    struct WriteEvent {
        int pos;
        RegRange range;
        IR::Inst *set;
    };
    std::vector<WriteEvent> writes;
    for (std::size_t pos = 0; pos < insts.size(); ++pos) {
        const RegRange r = set_range(insts[pos]);
        if (r.valid())
            writes.push_back({ static_cast<int>(pos), r, insts[pos] });
    }

    // A Get reads the register itself while nothing writes the register over its lifetime
    for (IR::Inst *inst : insts) {
        RegRange r = get_range(inst);
        if (!r.valid())
            continue;
        if (inst->GetOpcode() == O::A32GetVector && !A32::IsQuadExtReg(inst->GetArg(0).GetA32ExtRegRef()))
            continue;
        ValueInfo &v = vi(inst);
        if (v.last_use < 0)
            continue;
        bool ok = true;
        for (const WriteEvent &w : writes) {
            if (w.pos > v.def && w.pos < v.last_use && w.range.overlaps(r)) {
                ok = false;
                break;
            }
        }
        if (!ok)
            continue;
        v.alias = true;
        v.elided = true;
        v.has_loc = true;
        v.loc = r.begin;
    }

    // A Set takes its value straight from the producer when moving the write up changes nothing
    for (WriteEvent &w : writes) {
        IR::Inst *set = w.set;
        const O op = set->GetOpcode();
        if (op == O::A32BXWritePC)
            continue;
        const IR::Value value = set->GetArg(1);
        if (value.IsImmediate())
            continue;
        IR::Inst *x = value.GetInst();
        ValueInfo &xv = vi(x);
        if (xv.elided || xv.has_loc || is_pseudo(x->GetOpcode()))
            continue;
        const IR::Type want = op == O::A32SetRegister || op == O::A32SetExtendedRegister32 ? IR::Type::U32
            : op == O::A32SetExtendedRegister64                                            ? IR::Type::U64
                                                                                           : IR::Type::U128;
        if (x->GetType() != want)
            continue;
        if (op == O::A32SetVector && !A32::IsQuadExtReg(set->GetArg(0).GetA32ExtRegRef()))
            continue;
        const int p = xv.def;
        const int s = w.pos;
        bool ok = true;
        // Nothing may read the register between the producer and the Set
        for (int k = p + 1; k < s && ok; ++k) {
            IR::Inst *between = insts[k];
            const RegRange gr = get_range(between);
            if (gr.valid() && gr.overlaps(w.range))
                ok = false;
            const O bop = between->GetOpcode();
            if (bop == O::A32ExceptionRaised || bop == O::A32CallSupervisor || bop == O::CallHostFunction)
                ok = false;
        }
        for (std::size_t k = 0; k < static_cast<std::size_t>(p) && ok; ++k) {
            IR::Inst *before = insts[k];
            const ValueInfo &bv = vi(before);
            if (!bv.alias)
                continue;
            if (get_range(before).overlaps(w.range) && bv.last_use > p)
                ok = false;
        }
        // Nothing else may write the register while the value still lives there
        for (const WriteEvent &other : writes) {
            if (&other == &w || !ok)
                continue;
            if (other.range.overlaps(w.range) && other.pos > p && other.pos < xv.last_use)
                ok = false;
        }
        if (!ok)
            continue;
        xv.loc = w.range.begin;
        xv.has_loc = true;
        xv.owns_slot = false;
        vi(set).elided = true;
        w.pos = p;
    }
}

void Ctx::release_after(IR::Inst *inst) {
    for_each_read(*this, inst, [&](IR::Inst *v) {
        ValueInfo &info_v = vi(v);
        if (info_v.owns_slot && info_v.last_use == position) {
            info_v.owns_slot = false;
            free_slot(info_v.loc);
        }
    });
    for (const u16 t : temps)
        free_slot(t);
    temps.clear();
}

static bool compile_registers(Ctx &c, IR::Inst *inst) {
    switch (inst->GetOpcode()) {
    case O::A32GetRegister: {
        const u16 d = c.dst(inst);
        Op &o = c.emit(&h_mov32);
        o.d = d;
        o.a = Ctx::reg_loc(static_cast<unsigned>(inst->GetArg(0).GetA32RegRef()));
        return true;
    }
    case O::A32GetExtendedRegister32:
    case O::A32GetExtendedRegister64:
    case O::A32GetVector: {
        const RegRange r = ext_range(inst->GetArg(0).GetA32ExtRegRef());
        const u16 d = c.dst(inst);
        Handler fn = &h_mov128;
        if (inst->GetOpcode() == O::A32GetExtendedRegister32)
            fn = &h_mov32;
        else if (inst->GetOpcode() == O::A32GetExtendedRegister64)
            fn = &h_mov64;
        else if (r.end - r.begin == 8)
            fn = &h_mov64_zx;
        Op &o = c.emit(fn);
        o.d = d;
        o.a = r.begin;
        return true;
    }
    case O::A32SetRegister:
    case O::A32SetExtendedRegister32:
    case O::A32SetExtendedRegister64:
    case O::A32SetVector: {
        const RegRange r = set_range(inst);
        const unsigned bytes = r.end - r.begin;
        const IR::Value value = inst->GetArg(1);
        if (value.IsImmediate()) {
            const u64 imm = value.GetImmediateAsU64();
            if (bytes == 4) {
                Op &o = c.emit(&h_imm32);
                o.d = r.begin;
                o.i0 = static_cast<u32>(imm);
            } else {
                Op &o = c.emit(&h_imm64);
                o.d = r.begin;
                o.p = imm;
            }
            return true;
        }
        const u16 a = c.src(value);
        if (a == r.begin)
            return true;
        Op &o = c.emit(bytes == 4 ? &h_mov32 : (bytes == 8 ? &h_mov64 : &h_mov128));
        o.d = r.begin;
        o.a = a;
        return true;
    }
    case O::Void:
    case O::Identity:
        return true;
    default:
        return false;
    }
}

void Ctx::emit_body() {
    for (std::size_t pos = 0; pos < insts.size(); ++pos) {
        position = static_cast<int>(pos);
        IR::Inst *inst = insts[pos];
        const ValueInfo &v = vi(inst);
        if (v.elided)
            continue;
        if (!compile_registers(*this, inst) && !compile_int(*this, inst) && !compile_mem(*this, inst)
            && !compile_vec(*this, inst) && !compile_fp(*this, inst) && !compile_rest(*this, inst)) {
            // Later reads of this result have no slot and would discard the stop as "too many slots".
            unimplemented(inst);
            return;
        }
        release_after(inst);
        if (failed)
            return;
    }
}

// --- translation

namespace {

struct TranslateHooks final : A32::TranslateCallbacks {
    Callbacks &cb;
    explicit TranslateHooks(Callbacks &cb)
        : cb(cb) {}
    std::optional<std::uint32_t> MemoryReadCode(A32::VAddr vaddr) override { return cb.read_code(vaddr); }
    bool PreCodeReadHook(bool, A32::VAddr, A32::IREmitter &) override { return true; }
    void PreCodeTranslationHook(bool is_thumb, A32::VAddr pc, A32::IREmitter &ir) override { cb.pre_translation(is_thumb, pc, ir); }
    std::uint64_t GetTicksForCode(bool, A32::VAddr, std::uint32_t) override { return 1; }
};

} // namespace

Block *compile_block(Engine &engine, u64 loc) {
    TranslateHooks hooks(engine.callbacks());
    const A32::LocationDescriptor descriptor{ IR::LocationDescriptor{ loc } };
    IR::Block ir = A32::Translate(descriptor, &hooks, { A32::ArchVersion::v7, false, true });

    namespace Opt = Dynarmic::Optimization;
    Opt::PolyfillPass(ir, {});
    if (!engine.config().accurate) {
        Opt::A32GetSetElimination(ir, { .convert_nzc_to_nz = true });
        Opt::DeadCodeElimination(ir);
        Opt::ConstantPropagation(ir);
        Opt::DeadCodeElimination(ir);
    }
    Opt::IdentityRemovalPass(ir);

    const bool single_step = descriptor.SingleStepping();
    const u32 initial_upper = upper_of(ir.Location());

    Ctx c(engine, ir);
    c.analyse();
    c.ops.reserve(ir.size() * 2 + 8);

    std::size_t cond_at = SIZE_MAX;
    if (ir.GetCondition() != IR::Cond::AL) {
        Handler fn = by_cond<CondFailedH>(ir.GetCondition());
        if (fn) {
            cond_at = c.ops.size();
            c.emit(fn);
        }
    }
    c.emit_body();
    if (c.failed) {
        LOG_ERROR("CPU interpreter: block at 0x{:08X} needs more value slots than there are", c.block_pc);
        c.ops.clear();
        emit_stop_op(c, c.block_pc, "block too large for the interpreter");
    } else {
        TermEmitter term{ c, initial_upper, single_step };
        term.emit(ir.GetTerminal());
        if (cond_at != SIZE_MAX) {
            c.ops[cond_at].i0 = static_cast<u32>(c.ops.size() - cond_at);
            term.link(ir.ConditionFailedLocation());
        }
    }

    const std::size_t bytes = sizeof(Block) + c.ops.size() * sizeof(Op);
    void *memory = engine.arena_alloc(bytes);
    if (!memory)
        return nullptr;
    Block *block = new (memory) Block{};
    block->loc = loc;
    block->start_pc = static_cast<u32>(ir.Location().Value());
    block->end_pc = static_cast<u32>(ir.EndLocation().Value());
    block->num_ops = static_cast<u32>(c.ops.size());
    std::memcpy(block->ops(), c.ops.data(), c.ops.size() * sizeof(Op));
    return block;
}

} // namespace interp

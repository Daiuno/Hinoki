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

#include "interp_core.h"

#include <cpu/functions.h>
#include <cpu/impl/interp_cpu.h>
#include <cpu/state.h>
#include <mem/functions.h>
#include <mem/ptr.h>
#include <mem/util.h>
#include <util/log.h>
#include <util/recent_imports.h>

#include <dynarmic/frontend/A32/a32_ir_emitter.h>
#include <dynarmic/frontend/A32/a32_types.h>
#include <dynarmic/interface/A32/config.h>

#include <algorithm>
#include <atomic>
#include <bit>

using Dynarmic::A32::Exception;

static constexpr bool LOG_INVALID_ACCESS = false;

/// Guest memory, code fetch and exceptions for the interpreter, as ArmDynarmicCallback does for the JIT.
class InterpCallbacks final : public interp::Callbacks {
    CPUState *parent;
    InterpCPU *cpu;

    // Write watch: the guest instruction now running (memory callbacks don't see PC)
    uint32_t watch_pc = 0;
    bool watch_thumb = false;

public:
    InterpCallbacks(CPUState &parent, InterpCPU &cpu)
        : parent(&parent)
        , cpu(&cpu) {}

    std::optional<uint32_t> read_code(uint32_t addr) override {
        if (cpu->log_mem)
            LOG_TRACE("Instruction fetch at address 0x{:X}", addr);
        if (addr < KiB(4))
            return std::nullopt;
        MemState &mem = *parent->mem;
        if (addr >= mem.host_page_size && !is_valid_addr(mem, addr)) {
            // Stop a jump into empty memory at the jump instead of running zeros through it
            static std::atomic_flag reported = ATOMIC_FLAG_INIT;
            if (!reported.test_and_set())
                report_wild_jump(addr);
            return std::nullopt;
        }
        return read32(addr);
    }

    void report_wild_jump(uint32_t addr) {
        MemState &mem = *parent->mem;
        const CPUContext ctx = cpu->save_context();
        const uint32_t lr = cpu->get_lr();
        const bool thumb_caller = lr & 1;
        std::string out = fmt::format("Thread {} jumped to unmapped address 0x{:08X}; LR 0x{:08X} ({} caller)\n{}", parent->thread_id, addr, lr,
            thumb_caller ? "Thumb" : "ARM", ctx.description());
        const uint32_t ret = lr & ~1u;
        if (ret >= 0x20 && is_valid_addr(mem, ret - 0x20)) {
            out += "Code before the return address:\n";
            for (uint32_t at = ret - 0x20; at < ret + 4;) {
                uint16_t size = 0;
                const std::string insn = disassemble(*parent, at, thumb_caller, &size);
                out += fmt::format("  {}{:08X}: {}\n", at == ret ? "> " : "  ", at, insn);
                at += size ? size : (thumb_caller ? 2 : 4);
            }
        }
        out += fmt::format("Last system calls of thread {} (oldest first):\n{}", parent->thread_id, recent_imports::describe());
        LOG_CRITICAL("{}", out);
    }

    static void trace_instruction(uint64_t self_, uint64_t address, uint64_t is_thumb) {
        InterpCallbacks &self = *reinterpret_cast<InterpCallbacks *>(self_);
        const bool valid = is_valid_addr(*self.parent->mem, static_cast<Address>(address));
        const std::string disassembly = valid ? disassemble(*self.parent, address, is_thumb != 0, nullptr) : "invalid address";
        LOG_TRACE("{} ({}): {} {}", log_hex(self_), self.parent->thread_id, log_hex(address), disassembly);
    }

    static void note_watch_pc(uint64_t self_, uint64_t pc_thumb, uint64_t) {
        InterpCallbacks &self = *reinterpret_cast<InterpCallbacks *>(self_);
        self.watch_pc = static_cast<uint32_t>(pc_thumb);
        self.watch_thumb = (pc_thumb >> 32) != 0;
    }

    void pre_translation(bool is_thumb, uint32_t pc, Dynarmic::A32::IREmitter &ir) override {
        if (write_watch::active())
            ir.CallHostFunction(&note_watch_pc, ir.Imm64(reinterpret_cast<uint64_t>(this)), ir.Imm64(pc | (static_cast<uint64_t>(is_thumb) << 32)),
                ir.Pack2x32To1x64(ir.GetRegister(Dynarmic::A32::Reg::SP), ir.GetRegister(Dynarmic::A32::Reg::LR)));
        if (cpu->log_code)
            ir.CallHostFunction(&trace_instruction, ir.Imm64(reinterpret_cast<uint64_t>(this)), ir.Imm64(pc), ir.Imm64(is_thumb));
    }

    template <typename T>
    void report_watched_write(uint32_t addr, T value) {
        if (!write_watch::may_report())
            return;
        MemState &mem = *parent->mem;
        const std::string insn = watch_pc >= mem.host_page_size && is_valid_addr(mem, watch_pc) ? disassemble(*parent, watch_pc, watch_thumb, nullptr) : std::string("?");
        LOG_CRITICAL("Watch: thread {} wrote {}-bit 0x{:X} at 0x{:08X} from 0x{:08X} ({}): {} | LR 0x{:08X}", parent->thread_id, sizeof(T) * 8,
            static_cast<uint64_t>(value), addr, watch_pc, watch_thumb ? "Thumb" : "ARM", insn, cpu->get_lr());
    }

    // Logs and returns true if guest code may not access addr
    bool invalid_access(const char *access, uint32_t addr) {
        MemState &mem = *parent->mem;
        if (addr >= mem.host_page_size && is_valid_addr(mem, addr))
            return false;
        const uint32_t pc = cpu->get_pc();
        if (LOG_INVALID_ACCESS) {
            LOG_ERROR("Invalid {} at 0x{:x}\n{}", access, addr, cpu->save_context().description());
        } else if (!mem.invalid_access_logged.test_and_set()) {
            LOG_ERROR("Invalid {} at 0x{:x} by thread {} (pc 0x{:x}). Set LOG_INVALID_ACCESS for full reports", access, addr, parent->thread_id, pc);
        } else {
            LOG_ERROR("Invalid {} at 0x{:x} by thread {} (pc 0x{:x})", access, addr, parent->thread_id, pc);
        }
        return true;
    }

    void resolve_memory(uint32_t vaddr, bool write) override {
        prepare_guest_access(*parent->mem, vaddr, 1, write);
    }

    template <typename T>
    T read(uint32_t addr) {
        if (invalid_access("read", addr))
            return 0;
        prepare_guest_access(*parent->mem, addr, sizeof(T), false);
        T *const host = Ptr<T>(addr).get(*parent->mem);
        // Same order as the fast path: the Vita's in-order core never showed a later store first.
        T ret;
        if ((reinterpret_cast<uintptr_t>(host) % alignof(T)) == 0)
            ret = __atomic_load_n(host, __ATOMIC_ACQUIRE);
        else {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            ret = *host;
        }
        if (cpu->log_mem)
            LOG_TRACE("Read uint{}_t at address: 0x{:x}, val = 0x{:x}", sizeof(T) * 8, addr, ret);
        return ret;
    }

    template <typename T>
    void write(uint32_t addr, T value) {
        if (invalid_access("write", addr))
            return;
        if (write_watch::hits(addr, sizeof(T)))
            report_watched_write(addr, value);
        prepare_guest_access(*parent->mem, addr, sizeof(T), true);
        T *const host = Ptr<T>(addr).get(*parent->mem);
        if ((reinterpret_cast<uintptr_t>(host) % alignof(T)) == 0)
            __atomic_store_n(host, value, __ATOMIC_RELEASE);
        else {
            *host = value;
            __atomic_thread_fence(__ATOMIC_RELEASE);
        }
        if (cpu->log_mem)
            LOG_TRACE("Write uint{}_t at addr: 0x{:x}, val = 0x{:x}", sizeof(T) * 8, addr, value);
    }

    template <typename T>
    bool write_exclusive(uint32_t addr, T value, T expected) {
        if (invalid_access("exclusive write", addr))
            return false;
        if (write_watch::hits(addr, sizeof(T)))
            report_watched_write(addr, value);
        prepare_guest_access(*parent->mem, addr, sizeof(T), true);
        const bool result = Ptr<T>(addr).atomic_compare_and_swap(*parent->mem, value, expected);
        if (cpu->log_mem)
            LOG_TRACE("Write uint{}_t at addr: 0x{:x}, val = 0x{:x}, expected = 0x{:x}", sizeof(T) * 8, addr, value, expected);
        return result;
    }

    uint8_t read8(uint32_t addr) override { return read<uint8_t>(addr); }
    uint16_t read16(uint32_t addr) override { return read<uint16_t>(addr); }
    uint32_t read32(uint32_t addr) override { return read<uint32_t>(addr); }
    uint64_t read64(uint32_t addr) override { return read<uint64_t>(addr); }
    void write8(uint32_t addr, uint8_t value) override { write(addr, value); }
    void write16(uint32_t addr, uint16_t value) override { write(addr, value); }
    void write32(uint32_t addr, uint32_t value) override { write(addr, value); }
    void write64(uint32_t addr, uint64_t value) override { write(addr, value); }
    bool write_exclusive8(uint32_t addr, uint8_t value, uint8_t expected) override { return write_exclusive(addr, value, expected); }
    bool write_exclusive16(uint32_t addr, uint16_t value, uint16_t expected) override { return write_exclusive(addr, value, expected); }
    bool write_exclusive32(uint32_t addr, uint32_t value, uint32_t expected) override { return write_exclusive(addr, value, expected); }
    bool write_exclusive64(uint32_t addr, uint64_t value, uint64_t expected) override { return write_exclusive(addr, value, expected); }

    void exception(uint32_t pc, uint32_t raw) override {
        const auto exception = static_cast<Exception>(raw);
        switch (exception) {
        case Exception::Breakpoint:
            cpu->break_ = true;
            cpu->engine->halt(interp::HALT_STOP);
            cpu->set_pc(cpu->is_thumb_mode() ? pc | 1 : pc);
            break;
        case Exception::NoExecuteFault:
            if (const uint32_t resume = null_register_branch_return(pc, cpu->get_lr(), *parent->mem)) {
                cpu->set_pc(resume);
                break;
            }
            LOG_CRITICAL("PC is 0x{:x}, stopping thread {}\n{}", pc, parent->thread_id, cpu->save_context().description());
            [[fallthrough]];
        case Exception::WaitForInterrupt:
            cpu->halted = true;
            cpu->engine->halt(interp::HALT_STOP);
            break;
        case Exception::PreloadDataWithIntentToWrite:
        case Exception::PreloadData:
        case Exception::PreloadInstruction:
        case Exception::SendEvent:
        case Exception::SendEventLocal:
        case Exception::WaitForEvent:
        case Exception::Yield:
            break;
        case Exception::UndefinedInstruction:
        case Exception::UnpredictableInstruction: {
            // Skipped, as the JIT does; logged a few times only
            static std::atomic<int> logged{ 0 };
            if (logged.fetch_add(1, std::memory_order_relaxed) < 16)
                LOG_WARN("{} instruction at address 0x{:X}, instruction 0x{:X} ({}), skipped",
                    exception == Exception::UndefinedInstruction ? "Undefined" : "Unpredictable", pc, read_code(pc).value_or(0),
                    disassemble(*parent, pc, nullptr));
            break;
        }
        case Exception::DecodeError:
            LOG_WARN("Decode error at address 0x{:X}, instruction 0x{:X} ({})", pc, read_code(pc).value_or(0), disassemble(*parent, pc, nullptr));
            break;
        default:
            LOG_WARN("Unknown exception {} raised at pc = 0x{:x}", raw, pc);
        }
    }

    void unimplemented(const char *what, uint32_t pc) override {
        // Running on would repeat the same block forever: the thread stops as if it returned
        LOG_CRITICAL("CPU interpreter: {} at 0x{:08X} is not supported, stopping thread {}\n{}", what, pc, parent->thread_id,
            cpu->save_context().description());
        cpu->halted = true;
        cpu->engine->halt(interp::HALT_STOP);
    }

    void spin(interp::u32 pc, interp::u32 lr, interp::u32 steps) override {
        const bool thumb = cpu->is_thumb_mode();
        const auto word = read_code(pc);
        const std::string raw = word ? fmt::format("0x{:08X}", *word) : std::string("unmapped");
        const std::string insn = word ? disassemble(*parent, pc, thumb, nullptr) : std::string("unmapped");
        LOG_WARN("CPU interpreter: thread {} ran {} blocks without a system call, PC 0x{:08X} LR 0x{:08X} SP 0x{:08X} r0 0x{:08X} {} {} ({})\nLast system calls:\n{}",
            parent->thread_id, steps, pc, lr, cpu->get_sp(), cpu->get_reg(0), thumb ? "Thumb" : "ARM", raw, insn,
            recent_imports::describe(8));
    }
};

InterpCPU::InterpCPU(CPUState *state, std::size_t processor_id, bool cpu_opt)
    : parent(state)
    , cb(std::make_unique<InterpCallbacks>(*state, *this))
    , engine(std::make_unique<interp::Engine>(*cb))
    , core_id(processor_id)
    , cpu_opt(cpu_opt) {
    configure();
}

InterpCPU::~InterpCPU() = default;

void InterpCPU::configure() {
    MemState &mem = *parent->mem;
    interp::EngineConfig config;
    // A write watch needs every guest write to come through the callbacks
    const bool slow_memory = log_mem || write_watch::active() || !cpu_opt;
    if (slow_memory) {
        config.mem_mode = interp::MemMode::Slow;
    } else if (mem.use_page_table) {
        config.mem_mode = interp::MemMode::PageTable;
        config.page_table = reinterpret_cast<uint8_t **>(mem.page_table.get());
    } else {
        config.mem_mode = interp::MemMode::Direct;
        config.membase = mem.memory.get();
    }
    config.page_perm = mem.host_page_perm.get();
    config.perm_epoch = &mem.perm_epoch;
    config.host_page_shift = mem.host_page_shift;
#if defined(VITA3K_PLATFORM_IOS)
    config.accurate = !cpu_opt || get_ios_accurate_cpu();
    config.ignore_standard_fpcr = cpu_opt && get_ios_fast_cpu();
#else
    config.accurate = !cpu_opt;
#endif
    engine->configure(config);
}

CPUStop InterpCPU::run() {
    halted = false;
    break_ = false;
    interp::State &st = engine->state();
    st.svc_called = 0;
    uint32_t reason;
    do {
        reason = engine->run(false);
    } while (reason == interp::HALT_STEP || reason == interp::HALT_CACHE_INVALIDATION);
    const bool svc = st.svc_called != 0;
    // The import's NID is the word after the SVC
    const uint32_t nid = svc ? *Ptr<uint32_t>(get_pc() + 4).get(*parent->mem) : 0;
    return { .kernel_call = svc, .nid = nid, .returned = halted };
}

CPUStop InterpCPU::step() {
    interp::State &st = engine->state();
    st.svc_called = 0;
    engine->run(true);
    const bool svc = st.svc_called != 0;
    const uint32_t nid = svc ? *Ptr<uint32_t>(get_pc() + 4).get(*parent->mem) : 0;
    return { .kernel_call = svc, .nid = nid };
}

void InterpCPU::stop() {
    engine->halt(interp::HALT_STOP);
}

bool InterpCPU::hit_breakpoint() {
    return break_;
}

void InterpCPU::trigger_breakpoint() {
    break_ = true;
    stop();
}

void InterpCPU::set_log_code(bool log) {
    if (log_code == log)
        return;
    log_code = log;
    // The trace hooks are compiled into the blocks
    engine->clear_cache();
}

void InterpCPU::set_log_mem(bool log) {
    if (log_mem == log)
        return;
    log_mem = log;
    configure();
}

bool InterpCPU::get_log_mem() {
    return log_mem;
}

uint32_t InterpCPU::get_reg(uint8_t idx) {
    return engine->state().regs[idx];
}

void InterpCPU::set_reg(uint8_t idx, uint32_t val) {
    engine->state().regs[idx] = val;
}

uint32_t InterpCPU::get_sp() {
    return engine->state().regs[13];
}

void InterpCPU::set_sp(uint32_t val) {
    engine->state().regs[13] = val;
}

uint32_t InterpCPU::get_pc() {
    return engine->state().regs[15];
}

void InterpCPU::set_pc(uint32_t val) {
    if (val & 1) {
        set_cpsr(get_cpsr() | 0x20);
        val = val & 0xFFFFFFFE;
    } else {
        set_cpsr(get_cpsr() & 0xFFFFFFDF);
        val = val & 0xFFFFFFFC;
    }
    engine->state().regs[15] = val;
}

uint32_t InterpCPU::get_lr() {
    return engine->state().regs[14];
}

void InterpCPU::set_lr(uint32_t val) {
    engine->state().regs[14] = val;
}

uint32_t InterpCPU::get_cpsr() {
    return engine->cpsr();
}

void InterpCPU::set_cpsr(uint32_t val) {
    engine->set_cpsr(val);
}

uint32_t InterpCPU::get_tpidruro() {
    return engine->state().cp15_tpidruro;
}

void InterpCPU::set_tpidruro(uint32_t val) {
    engine->state().cp15_tpidruro = val;
}

uint32_t InterpCPU::get_tpidrurw() {
    return engine->state().cp15_tpidrurw;
}

void InterpCPU::set_tpidrurw(uint32_t val) {
    engine->state().cp15_tpidrurw = val;
}

float InterpCPU::get_float_reg(uint8_t idx) {
    return std::bit_cast<float>(engine->state().ext[idx]);
}

void InterpCPU::set_float_reg(uint8_t idx, float val) {
    engine->state().ext[idx] = std::bit_cast<uint32_t>(val);
}

uint32_t InterpCPU::get_fpscr() {
    return engine->fpscr();
}

void InterpCPU::set_fpscr(uint32_t val) {
    engine->set_fpscr(val);
}

CPUContext InterpCPU::save_context() {
    const interp::State &st = engine->state();
    CPUContext ctx;
    std::copy(std::begin(st.regs), std::end(st.regs), ctx.cpu_registers.begin());
    for (std::size_t i = 0; i < ctx.fpu_registers.size(); ++i)
        ctx.fpu_registers[i] = std::bit_cast<float>(st.ext[i]);
    ctx.fpscr = engine->fpscr();
    ctx.cpsr = engine->cpsr();
    return ctx;
}

void InterpCPU::load_context(const CPUContext &ctx) {
    interp::State &st = engine->state();
    std::copy(ctx.cpu_registers.begin(), ctx.cpu_registers.end(), std::begin(st.regs));
    for (std::size_t i = 0; i < ctx.fpu_registers.size(); ++i)
        st.ext[i] = std::bit_cast<uint32_t>(ctx.fpu_registers[i]);
    engine->set_cpsr(ctx.cpsr);
    engine->set_fpscr(ctx.fpscr);
}

bool InterpCPU::is_thumb_mode() {
    return engine->state().upper & 1;
}

void InterpCPU::clear_exclusive() {
    interp::clear_monitor(&engine->state());
}

void InterpCPU::reset_for_reuse() {
    // Keep a pending cache invalidation: take_pooled_cpu may just have asked for one
    engine->clear_halt(~interp::HALT_CACHE_INVALIDATION);
    halted = false;
    break_ = false;
    engine->state().svc_called = 0;
    configure();
}

std::size_t InterpCPU::processor_id() const {
    return core_id;
}

void InterpCPU::invalidate_jit_cache(Address start, size_t length) {
    engine->request_invalidation(start, length);
}

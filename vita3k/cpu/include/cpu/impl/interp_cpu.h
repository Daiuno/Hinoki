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

#include <cpu/functions.h>
#include <cpu/impl/interface.h>

#include <memory>

namespace interp {
class Engine;
}
class InterpCallbacks;

/// CPU backend without JIT: Dynarmic's frontend and IR passes, run by a threaded interpreter
/// (cpu/src/interp). Same guest-visible behaviour as DynarmicCPU.
class InterpCPU : public CPUInterface {
    friend class InterpCallbacks;

    CPUState *parent;
    std::unique_ptr<InterpCallbacks> cb;
    std::unique_ptr<interp::Engine> engine;

    std::size_t core_id = 0;

    bool halted = false;
    bool break_ = false;

    bool log_mem = false;
    bool log_code = false;
    bool cpu_opt;

    // Memory mode and IR options from the current settings
    void configure();

public:
    InterpCPU(CPUState *state, std::size_t processor_id, bool cpu_opt);
    ~InterpCPU() override;
    CPUStop run() override;
    CPUStop step() override;
    void stop() override;

    uint32_t get_reg(uint8_t idx) override;
    void set_reg(uint8_t idx, uint32_t val) override;

    uint32_t get_sp() override;
    void set_sp(uint32_t val) override;

    uint32_t get_pc() override;
    void set_pc(uint32_t val) override;

    uint32_t get_lr() override;
    void set_lr(uint32_t val) override;

    uint32_t get_cpsr() override;
    void set_cpsr(uint32_t val) override;

    uint32_t get_tpidruro() override;
    void set_tpidruro(uint32_t val) override;

    uint32_t get_tpidrurw() override;
    void set_tpidrurw(uint32_t val) override;

    float get_float_reg(uint8_t idx) override;
    void set_float_reg(uint8_t idx, float val) override;

    uint32_t get_fpscr() override;
    void set_fpscr(uint32_t val) override;

    CPUContext save_context() override;
    void load_context(const CPUContext &ctx) override;

    bool is_thumb_mode() override;

    bool hit_breakpoint() override;
    void trigger_breakpoint() override;
    void set_log_code(bool log) override;
    void set_log_mem(bool log) override;
    bool get_log_mem() override;

    void clear_exclusive() override;
    void reset_for_reuse() override;
    std::size_t processor_id() const override;
    void invalidate_jit_cache(Address start, size_t length) override;
};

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

#include <util/log.h>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <new>

namespace interp {

Block *compile_block(Engine &engine, u64 loc);

namespace {
// The whole cache is dropped (at the dispatcher) once its ops take more than this
constexpr std::size_t ARENA_LIMIT = 64ull * 1024 * 1024;
constexpr std::size_t FIRST_CHUNK = 512 * 1024;
constexpr std::size_t CHUNK = 4 * 1024 * 1024;
} // namespace

Engine::Engine(Callbacks &cb)
    : cb(cb) {
    void *memory = std::aligned_alloc(alignof(State), sizeof(State));
    if (!memory)
        throw std::bad_alloc();
    st = new (memory) State();
    st->engine = this;
    for (FastEntry &e : fast)
        e = { ~0ull, nullptr };
    for (u32 i = 0; i < RSB_SIZE; ++i) {
        st->rsb_loc[i] = ~0ull;
        st->rsb_target[i] = nullptr;
    }
}

Engine::~Engine() {
    st->~State();
    std::free(st);
}

void Engine::configure(const EngineConfig &config) {
    const bool changed = config.mem_mode != cfg.mem_mode || config.membase != cfg.membase || config.page_table != cfg.page_table
        || config.accurate != cfg.accurate || config.ignore_standard_fpcr != cfg.ignore_standard_fpcr;
    cfg = config;
    if (changed)
        clear_cache();
}

void *Engine::arena_alloc(std::size_t size) {
    size = (size + 63) & ~std::size_t(63);
    if (chunk_cur && chunk_cur + size <= chunk_end) {
        void *p = chunk_cur;
        chunk_cur += size;
        return p;
    }
    const std::size_t chunk_size = std::max(size, chunks.empty() ? FIRST_CHUNK : CHUNK);
    if (arena_used + chunk_size > ARENA_LIMIT) {
        cache_full = true;
        return nullptr;
    }
    std::unique_ptr<u8[]> chunk(new (std::nothrow) u8[chunk_size + 64]);
    if (!chunk) {
        cache_full = true;
        return nullptr;
    }
    u8 *base = reinterpret_cast<u8 *>((reinterpret_cast<uintptr_t>(chunk.get()) + 63) & ~uintptr_t(63));
    chunks.push_back(std::move(chunk));
    arena_used += chunk_size;
    chunk_cur = base + size;
    chunk_end = base + chunk_size;
    return base;
}

void Engine::clear_cache() {
    blocks.clear();
    // Keep the first chunk: most threads never need more
    if (chunks.size() > 1)
        chunks.resize(1);
    if (!chunks.empty()) {
        u8 *base = reinterpret_cast<u8 *>((reinterpret_cast<uintptr_t>(chunks[0].get()) + 63) & ~uintptr_t(63));
        chunk_cur = base;
        chunk_end = base + FIRST_CHUNK;
        arena_used = FIRST_CHUNK;
    } else {
        chunk_cur = chunk_end = nullptr;
        arena_used = 0;
    }
    cache_full = false;
    for (FastEntry &e : fast)
        e = { ~0ull, nullptr };
    for (u32 i = 0; i < RSB_SIZE; ++i) {
        st->rsb_loc[i] = ~0ull;
        st->rsb_target[i] = nullptr;
    }
    code_map.fill(0);
}

void Engine::mark_code(u32 start, u32 end) {
    if (end <= start)
        end = start + 4;
    for (u32 g = start >> 16; g <= ((end - 1) >> 16); ++g)
        code_map[g >> 6] |= 1ull << (g & 63);
}

bool Engine::overlaps_code(u32 start, u64 length) const {
    if (length == 0)
        return false;
    const u64 last = std::min<u64>(static_cast<u64>(start) + length - 1, 0xFFFFFFFFull);
    for (u64 g = start >> 16; g <= (last >> 16); ++g) {
        if (code_map[g >> 6] & (1ull << (g & 63)))
            return true;
    }
    return false;
}

void Engine::request_invalidation(u32 start, u64 length) {
    {
        const std::lock_guard lock(invalidation_mutex);
        invalidation_ranges.emplace_back(start, length);
    }
    halt(HALT_CACHE_INVALIDATION);
}

void Engine::perform_invalidation() {
    std::vector<std::pair<u32, u64>> ranges;
    {
        const std::lock_guard lock(invalidation_mutex);
        ranges.swap(invalidation_ranges);
    }
    for (const auto &[start, length] : ranges) {
        if (overlaps_code(start, length)) {
            clear_cache();
            return;
        }
    }
}

void Engine::fast_insert(u64 loc, Block *block) {
    fast[fast_index(loc)] = { loc, block };
}

Block *Engine::compile(u64 loc) {
    if (cache_full)
        return nullptr;
    Block *block = nullptr;
    try {
        block = compile_block(*this, loc);
    } catch (const std::exception &e) {
        LOG_ERROR("CPU interpreter: compiling the block at 0x{:08X} failed: {}", static_cast<u32>(loc), e.what());
        return nullptr;
    }
    if (!block)
        return nullptr;
    blocks.emplace(loc, block);
    mark_code(block->start_pc, block->end_pc);
    fast_insert(loc, block);
    return block;
}

Block *Engine::get_block(u64 loc) {
    const FastEntry &e = fast[fast_index(loc)];
    if (e.loc == loc && e.block)
        return e.block;
    const auto it = blocks.find(loc);
    if (it != blocks.end()) {
        fast_insert(loc, it->second);
        return it->second;
    }
    return compile(loc);
}

const Op *Engine::find_entry(u64 loc) {
    const FastEntry &e = fast[fast_index(loc)];
    if (e.loc == loc && e.block)
        return e.block->ops();
    const auto it = blocks.find(loc);
    if (it != blocks.end())
        return it->second->ops();
    return nullptr;
}

const Op *Engine::link_entry(u64 loc) {
    Block *block = get_block(loc);
    return block ? block->ops() : nullptr;
}

u32 Engine::run(bool step) {
    if (st->halt.load() & HALT_CACHE_INVALIDATION) {
        clear_halt(HALT_CACHE_INVALIDATION);
        perform_invalidation();
    }

    const u64 host_fpcr = read_fpcr();
    const u64 host_fpsr = read_fpsr();
    u8 *const mem = cfg.mem_mode == MemMode::PageTable ? reinterpret_cast<u8 *>(cfg.page_table) : cfg.membase;

    const auto enter_guest_fp = [&] {
        write_fpcr(st->upper & HOST_FPCR_MASK);
        write_fpsr(st->fpsr);
    };
    const auto leave_guest_fp = [&] {
        st->fpsr = static_cast<u32>(read_fpsr()) & FPSR_MASK;
        write_fpcr(host_fpcr);
        write_fpsr(host_fpsr);
    };

    if (step) {
        // Like Dynarmic's step: only when nothing else is pending
        u32 expected = 0;
        if (st->halt.compare_exchange_strong(expected, HALT_STEP)) {
            Block *block = get_block(location_of(st) | (static_cast<u64>(UPPER_SINGLE_STEP) << 32));
            if (!block && cache_full) {
                clear_cache();
                block = get_block(location_of(st) | (static_cast<u64>(UPPER_SINGLE_STEP) << 32));
            }
            if (block) {
                enter_guest_fp();
                block->ops()->fn(block->ops(), st, mem);
                leave_guest_fp();
            } else {
                cb.unimplemented("compile", st->regs[15]);
            }
        }
    } else {
        enter_guest_fp();
        while (st->halt.load(std::memory_order_acquire) == 0) {
            const u64 loc = location_of(st);
            const FastEntry &e = fast[fast_index(loc)];
            Block *block = e.loc == loc ? e.block : nullptr;
            if (!block) {
                HostFpScope fp;
                block = get_block(loc);
                if (!block && cache_full) {
                    clear_cache();
                    block = get_block(loc);
                }
                if (!block) {
                    cb.unimplemented("compile", st->regs[15]);
                    break;
                }
            }
            block->ops()->fn(block->ops(), st, mem);
        }
        leave_guest_fp();
    }

    const u32 reasons = st->halt.exchange(0);
    if (reasons & HALT_CACHE_INVALIDATION)
        perform_invalidation();
    return reasons;
}

u32 Engine::cpsr() const {
    u32 cpsr = st->cpsr_nzcv | st->cpsr_q;
    cpsr |= (st->cpsr_ge & 0x80000000) ? 1u << 19 : 0;
    cpsr |= (st->cpsr_ge & 0x00800000) ? 1u << 18 : 0;
    cpsr |= (st->cpsr_ge & 0x00008000) ? 1u << 17 : 0;
    cpsr |= (st->cpsr_ge & 0x00000080) ? 1u << 16 : 0;
    cpsr |= (st->upper & 2) ? 1u << 9 : 0;
    cpsr |= (st->upper & 1) ? 1u << 5 : 0;
    cpsr |= st->upper & 0b11111100'00000000;
    cpsr |= (st->upper & 0b00000011'00000000) << 17;
    cpsr |= st->cpsr_jaifm;
    return cpsr;
}

void Engine::set_cpsr(u32 cpsr) {
    st->cpsr_nzcv = cpsr & 0xF0000000;
    st->cpsr_q = cpsr & (1u << 27);
    st->cpsr_ge = 0;
    st->cpsr_ge |= (cpsr & (1u << 19)) ? 0xFF000000 : 0;
    st->cpsr_ge |= (cpsr & (1u << 18)) ? 0x00FF0000 : 0;
    st->cpsr_ge |= (cpsr & (1u << 17)) ? 0x0000FF00 : 0;
    st->cpsr_ge |= (cpsr & (1u << 16)) ? 0x000000FF : 0;
    u32 upper = st->upper & 0xFFFF0000;
    upper |= (cpsr & (1u << 9)) ? 2 : 0;
    upper |= (cpsr & (1u << 5)) ? 1 : 0;
    upper |= cpsr & 0b11111100'00000000;
    upper |= (cpsr >> 17) & 0b00000011'00000000;
    st->upper = upper;
    st->cpsr_jaifm = cpsr & 0x010001DF;
}

u32 Engine::fpscr() const {
    return (st->upper & 0xFFFF0000) | st->fpsr | st->fpsr_nzcv;
}

void Engine::set_fpscr(u32 fpscr) {
    st->fpsr_nzcv = fpscr & 0xF0000000;
    st->fpsr = fpscr & FPSR_MASK;
    st->upper = (st->upper & 0x0000FFFF) | (fpscr & FPSCR_MODE_MASK);
}

} // namespace interp

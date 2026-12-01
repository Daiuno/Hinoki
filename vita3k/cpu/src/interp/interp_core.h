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

// Threaded interpreter for guest A32/Thumb code, for hosts that can't map executable memory.
// Dynarmic's frontend and IR passes make the blocks; each IR instruction becomes one or more
// fixed-size ops whose handlers tail-call the next one, with values kept in a per-CPU state.

#pragma once

#if !defined(__aarch64__) || !defined(__clang__)
#error "The threaded interpreter needs clang on an arm64 host"
#endif

#include <arm_neon.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Dynarmic::A32 {
class IREmitter;
}

namespace interp {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using s8 = std::int8_t;
using s16 = std::int16_t;
using s32 = std::int32_t;
using s64 = std::int64_t;

#if __has_attribute(preserve_none)
#define INTERP_CC __attribute__((preserve_none))
#else
#define INTERP_CC
#endif

struct State;
struct Op;

/// Every op handler: `mem` is the guest memory base (direct mode) or the page table.
using Handler = void(INTERP_CC *)(const Op *op, State *st, u8 *mem);

/// One step of a compiled block. d/a/b/c are byte offsets into State.
struct Op {
    Handler fn;
    u16 d, a, b, c;
    u32 i0, i1;
    u64 p;
};
static_assert(sizeof(Op) == 32);

#define HANDLER(name) static INTERP_CC void name(const Op *op, State *st, u8 *mem)
#define NEXT() [[clang::musttail]] return op[1].fn(op + 1, st, mem)
#define JUMP(target)                                \
    {                                               \
        const Op *jump_to_ = (target);              \
        [[clang::musttail]] return jump_to_->fn(jump_to_, st, mem); \
    }

// Halt reasons, the same bits as Dynarmic::HaltReason
enum : u32 {
    HALT_STEP = 0x00000001,
    HALT_CACHE_INVALIDATION = 0x00000002,
    HALT_MEMORY_ABORT = 0x00000004,
    HALT_STOP = 0x01000000,
    HALT_SVC = 0x80000000,
};

// Upper location descriptor bits (see A32::LocationDescriptor::UniqueHash)
constexpr u32 UPPER_SINGLE_STEP = 4;
constexpr u32 FPSCR_MODE_MASK = 0x07F70000;
constexpr u32 FPSR_MASK = 0x0800009F;
// Host FPCR bits that guest FPSCR controls: AHP, DN, FZ, RMode
constexpr u32 HOST_FPCR_MASK = 0x07C00000;

constexpr u32 RSB_SIZE = 16;
constexpr u32 NUM_SLOTS = 3840;

class Engine;
struct Block;

/// Guest state plus the value slots of the running block; all of it within 64 KiB so ops address it with u16.
struct alignas(64) State {
    u32 regs[16];
    u32 upper;
    u32 cpsr_nzcv;  // bits 31..28
    u32 cpsr_q;     // bit 27
    u32 cpsr_ge;    // one 0x00/0xFF byte per GE bit
    u32 cpsr_jaifm;
    u32 fpsr;       // cumulative flags while no guest code runs
    u32 fpsr_nzcv;
    u32 check_bit;
    std::atomic<u32> halt;
    u32 svc_called;
    u32 excl_valid;
    u32 excl_addr;
    u64 excl_value;
    u32 cp15_tpidruro;
    u32 cp15_tpidrurw;
    u32 cp15_sctlr;
    u32 cp15_dacr;
    Engine *engine;
    u32 rsb_index;
    u32 monitor_slot; // 0 until the global exclusive monitor assigns one
    u64 rsb_loc[RSB_SIZE];
    const Op *rsb_target[RSB_SIZE];
    alignas(16) u8 sink[16];
    alignas(16) u8 zero[16];
    alignas(16) u32 ext[64];
    alignas(16) u8 slots[NUM_SLOTS][16];
};
static_assert(sizeof(State) <= 65536);

// Drops this CPU's reservation in the global exclusive monitor (SVC and CLREX).
void clear_monitor(State *st);
static_assert(offsetof(State, regs) == 0);

template <typename T>
inline T ld(const State *st, u16 off) {
    T v;
    __builtin_memcpy(&v, reinterpret_cast<const u8 *>(st) + off, sizeof(T));
    return v;
}

template <typename T>
inline void sto(State *st, u16 off, T v) {
    __builtin_memcpy(reinterpret_cast<u8 *>(st) + off, &v, sizeof(T));
}

inline uint8x16_t ldq(const State *st, u16 off) {
    return vld1q_u8(reinterpret_cast<const u8 *>(st) + off);
}

inline void stq(State *st, u16 off, uint8x16_t v) {
    vst1q_u8(reinterpret_cast<u8 *>(st) + off, v);
}

inline u64 location_of(const State *st) {
    return st->regs[15] | (static_cast<u64>(st->upper) << 32);
}

inline u64 read_fpcr() {
    u64 v;
    asm volatile("mrs %0, fpcr" : "=r"(v));
    return v;
}

inline void write_fpcr(u64 v) {
    asm volatile("msr fpcr, %0" ::"r"(v) : "memory");
}

inline u64 read_fpsr() {
    u64 v;
    asm volatile("mrs %0, fpsr" : "=r"(v));
    return v;
}

inline void write_fpsr(u64 v) {
    asm volatile("msr fpsr, %0" ::"r"(v) : "memory");
}

/// Host C++ code called from a handler runs with the default FP environment, not the guest's.
struct HostFpScope {
    u64 fpcr = read_fpcr();
    u64 fpsr = read_fpsr();
    HostFpScope() { write_fpcr(0); }
    ~HostFpScope() {
        write_fpcr(fpcr);
        write_fpsr(fpsr);
    }
};

/// A compiled block: a header followed by its ops in the arena.
struct Block {
    u64 loc;
    u32 start_pc;
    u32 end_pc;
    u32 num_ops;
    u32 pad;
    u64 pad2;
    Op *ops() { return reinterpret_cast<Op *>(this + 1); }
};
static_assert(sizeof(Block) == 32);

enum class MemMode : u8 {
    Direct,    // host = base + vaddr
    PageTable, // host = page_table[vaddr >> 12] + vaddr, callbacks for unmapped pages
    Slow,      // every access through the callbacks
};

/// What the interpreter needs from its embedder (the CPU backend).
class Callbacks {
public:
    virtual ~Callbacks() = default;

    virtual std::optional<u32> read_code(u32 vaddr) = 0;
    virtual void pre_translation(bool thumb, u32 pc, Dynarmic::A32::IREmitter &ir) = 0;
    // Dynarmic::A32::Exception values
    virtual void exception(u32 pc, u32 exception) = 0;
    virtual void unimplemented(const char *what, u32 pc) = 0;
    /// A guest thread has run many blocks without returning to the kernel. Default is silent.
    virtual void spin(u32 pc, u32 lr, u32 steps) { (void)pc; (void)lr; (void)steps; }

    virtual u8 read8(u32 vaddr) = 0;
    virtual u16 read16(u32 vaddr) = 0;
    virtual u32 read32(u32 vaddr) = 0;
    virtual u64 read64(u32 vaddr) = 0;
    virtual void write8(u32 vaddr, u8 value) = 0;
    virtual void write16(u32 vaddr, u16 value) = 0;
    virtual void write32(u32 vaddr, u32 value) = 0;
    virtual void write64(u32 vaddr, u64 value) = 0;
    virtual bool write_exclusive8(u32 vaddr, u8 value, u8 expected) = 0;
    virtual bool write_exclusive16(u32 vaddr, u16 value, u16 expected) = 0;
    virtual bool write_exclusive32(u32 vaddr, u32 value, u32 expected) = 0;
    virtual bool write_exclusive64(u32 vaddr, u64 value, u64 expected) = 0;
    /// Open a guest page that is protected or not committed yet, before a raw access.
    virtual void resolve_memory(u32 vaddr, bool write) = 0;
};

struct EngineConfig {
    MemMode mem_mode = MemMode::Slow;
    u8 *membase = nullptr;
    u8 **page_table = nullptr;
    // Host-page permissions (see MemState::host_page_perm). Null skips the check.
    u8 *page_perm = nullptr;
    std::atomic<u32> *perm_epoch = nullptr;
    u32 host_page_shift = 12;
    // Leave out Dynarmic's get/set elimination and constant propagation
    bool accurate = false;
    // Vector FP keeps the guest FPCR instead of the ASIMD standard value
    bool ignore_standard_fpcr = false;
};

/// Per-CPU interpreter: guest state, block cache and dispatcher.
class Engine {
public:
    explicit Engine(Callbacks &cb);
    ~Engine();
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;

    State &state() { return *st; }
    const State &state() const { return *st; }
    Callbacks &callbacks() { return cb; }
    const EngineConfig &config() const { return cfg; }

    /// Call between runs; any change drops the compiled code.
    void configure(const EngineConfig &config);

    /// Runs until halted (or one block when stepping); returns and clears the halt reasons.
    u32 run(bool step);
    /// Async-signal-safe.
    void halt(u32 reason) { st->halt.fetch_or(reason, std::memory_order_seq_cst); }
    void clear_halt(u32 mask) { st->halt.fetch_and(~mask, std::memory_order_seq_cst); }
    /// Thread-safe; done at the next safe point.
    void request_invalidation(u32 start, u64 length);
    void clear_cache();

    u32 cpsr() const;
    void set_cpsr(u32 value);
    u32 fpscr() const;
    void set_fpscr(u32 value);

    // Used by terminal handlers, inside a run
    const Op *find_entry(u64 loc);
    const Op *link_entry(u64 loc);
    void fast_insert(u64 loc, Block *block);

    struct FastEntry {
        u64 loc;
        Block *block;
    };
    static constexpr u32 FAST_SIZE = 8192;
    static u32 fast_index(u64 loc) {
        const u32 pc = static_cast<u32>(loc);
        const u32 upper = static_cast<u32>(loc >> 32);
        return ((pc >> 1) ^ (pc >> 13) ^ (upper * 0x9E3779B1u >> 20)) & (FAST_SIZE - 1);
    }
    FastEntry fast[FAST_SIZE];

private:
    Block *get_block(u64 loc);
    Block *compile(u64 loc);
    void *arena_alloc(std::size_t size);
    void perform_invalidation();
    void mark_code(u32 start, u32 end);
    bool overlaps_code(u32 start, u64 length) const;

    Callbacks &cb;
    EngineConfig cfg;
    State *st = nullptr;

    std::unordered_map<u64, Block *> blocks;
    std::vector<std::unique_ptr<u8[]>> chunks;
    u8 *chunk_cur = nullptr;
    u8 *chunk_end = nullptr;
    std::size_t arena_used = 0;
    bool cache_full = false;

    // 64 KiB granules that hold compiled guest code
    std::array<u64, 1024> code_map{};

    std::mutex invalidation_mutex;
    std::vector<std::pair<u32, u64>> invalidation_ranges;

    friend Block *compile_block(Engine &engine, u64 loc);
};

} // namespace interp

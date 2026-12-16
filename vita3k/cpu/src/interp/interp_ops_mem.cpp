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

// Memory, exclusives, barriers, exceptions, SVC, host calls and coprocessors.

#include "interp_compile.h"

#include <util/log.h>

#include <dynarmic/interface/A32/config.h>

#include <atomic>

namespace interp {

// Same rule as Dynarmic's ExclusiveMonitor: one reservation per guest CPU, exact address,
// and a successful STREX drops every CPU that reserved that address. A plain STR does not.
// A hashed epoch collided libult's own stack slots and made STREXD fail forever.
constexpr u32 kMonitorSlots = 1024;
constexpr u32 kNoReservation = 0xFFFFFFFFu;

struct GlobalMonitor {
    std::atomic_flag spin = ATOMIC_FLAG_INIT;
    std::atomic<u32> next{ 1 };
    u32 addr[kMonitorSlots];
    u64 value[kMonitorSlots];

    GlobalMonitor() {
        for (u32 &slot : addr)
            slot = kNoReservation;
    }

    void lock() {
        while (spin.test_and_set(std::memory_order_acquire))
            ;
    }

    void unlock() {
        spin.clear(std::memory_order_release);
    }
};

GlobalMonitor &monitor() {
    static GlobalMonitor instance;
    return instance;
}

u32 monitor_slot(State *st) {
    if (st->monitor_slot != 0)
        return st->monitor_slot;
    GlobalMonitor &table = monitor();
    const u32 id = table.next.fetch_add(1, std::memory_order_relaxed);
    st->monitor_slot = id < kMonitorSlots ? id : (id % (kMonitorSlots - 1)) + 1;
    return st->monitor_slot;
}

void monitor_clear_slot(State *st) {
    if (st->monitor_slot == 0)
        return;
    GlobalMonitor &table = monitor();
    table.lock();
    table.addr[st->monitor_slot] = kNoReservation;
    table.unlock();
}

void clear_monitor(State *st) {
    st->excl_valid = 0;
    monitor_clear_slot(st);
}

using O = IR::Opcode;
using Exception = Dynarmic::A32::Exception;

namespace {

template <typename T>
T slow_read(State *st, u32 vaddr) {
    HostFpScope fp;
    Callbacks &cb = st->engine->callbacks();
    if constexpr (sizeof(T) == 1)
        return cb.read8(vaddr);
    else if constexpr (sizeof(T) == 2)
        return cb.read16(vaddr);
    else if constexpr (sizeof(T) == 4)
        return cb.read32(vaddr);
    else
        return cb.read64(vaddr);
}

template <typename T>
void slow_write(State *st, u32 vaddr, T value) {
    HostFpScope fp;
    Callbacks &cb = st->engine->callbacks();
    if constexpr (sizeof(T) == 1)
        cb.write8(vaddr, value);
    else if constexpr (sizeof(T) == 2)
        cb.write16(vaddr, value);
    else if constexpr (sizeof(T) == 4)
        cb.write32(vaddr, value);
    else
        cb.write64(vaddr, value);
}

template <typename T>
bool slow_write_exclusive(State *st, u32 vaddr, T value, T expected) {
    HostFpScope fp;
    Callbacks &cb = st->engine->callbacks();
    if constexpr (sizeof(T) == 1)
        return cb.write_exclusive8(vaddr, value, expected);
    else if constexpr (sizeof(T) == 2)
        return cb.write_exclusive16(vaddr, value, expected);
    else if constexpr (sizeof(T) == 4)
        return cb.write_exclusive32(vaddr, value, expected);
    else
        return cb.write_exclusive64(vaddr, value, expected);
}

// CDRAM is the lowest region a guest pointer can name. One compare, not taken for real RAM.
constexpr u32 GUEST_RAM_FLOOR = 0x60000000u;

inline bool below_guest_ram(u32 vaddr) {
    return vaddr < GUEST_RAM_FLOOR;
}

// Host address of a guest access, or null when it has to go through the callbacks
template <MemMode M>
inline u8 *host_address(u8 *mem, u32 vaddr) {
    if constexpr (M == MemMode::Direct) {
        return mem + vaddr;
    } else if constexpr (M == MemMode::PageTable) {
        u8 *const entry = reinterpret_cast<u8 *const *>(mem)[vaddr >> 12];
        return entry ? entry + vaddr : nullptr;
    } else {
        return nullptr;
    }
}

// A page this thread has already seen as readable, at a given permission epoch.
// Reads dominate; remembering them avoids a permission-byte load on every instruction.
struct OpenPage {
    u32 page = ~0u;
    u32 epoch = 0;
};

thread_local OpenPage open_read_pages[32];

// Direct mode can hit a page the GPU has marked read-only, or one that is not committed yet.
// On iOS the page stays writable and the restriction lives in the permission byte: a hardware
// fault is delivered to the debugger before the signal handler can open the page.
// One check per access. Guest LDR/STR are not barriers; a second check after the access doubled
// the cost of every load and store for a race of a single instruction.
template <MemMode M>
inline void ensure_mapped(State *st, u32 vaddr, u32 bytes, bool write) {
    if constexpr (M != MemMode::Direct)
        return;
    const EngineConfig &cfg = st->engine->config();
    u8 *perm = cfg.page_perm;
    if (!perm || bytes == 0)
        return;
    const u32 shift = cfg.host_page_shift;
    const u8 need = write ? 2 : 1;
    const u32 first = vaddr >> shift;
    const u32 last = (vaddr + bytes - 1) >> shift;
    // Reads may use a page recorded at this epoch. A null epoch must not cache: nothing would
    // ever invalidate it. Writes always re-read the byte so a texture protect is noticed.
    const u32 epoch = (!write && cfg.perm_epoch) ? cfg.perm_epoch->load(std::memory_order_relaxed) : 0;

    auto allowed = [&](u32 page) {
        if (!write && cfg.perm_epoch) {
            OpenPage &slot = open_read_pages[page & 31];
            if (slot.page == page && slot.epoch == epoch)
                return true;
        }
        const u8 got = __atomic_load_n(perm + page, __ATOMIC_RELAXED);
        if (got < need)
            return false;
        if (!write && cfg.perm_epoch) {
            OpenPage &slot = open_read_pages[page & 31];
            slot.page = page;
            slot.epoch = epoch;
        }
        return true;
    };

    const bool first_ok = allowed(first);
    const bool last_ok = last == first || allowed(last);
    if (first_ok && last_ok)
        return;
    HostFpScope fp;
    if (!first_ok)
        st->engine->callbacks().resolve_memory(vaddr, write);
    if (!last_ok)
        st->engine->callbacks().resolve_memory(vaddr + bytes - 1, write);
}

// Guest code was written for the Vita's in-order Cortex-A9. On that core a flag store that
// follows a pointer store is observed in that order. Apple's CPUs, and the A19 in particular,
// reorder relaxed accesses: a waiter can see the flag and still load a null pointer, branch
// through it, and skip the store that would have cleared a spinlock. The workers then sit in
// LDREX forever (Uncharted Golden Abyss). Acquire loads and release stores keep that order
// without a fence on every instruction. A guest DMB is still its own barrier.
template <typename T, MemMode M>
inline T read(State *st, u8 *mem, u32 vaddr) {
    if (u8 *host = host_address<M>(mem, vaddr)) [[likely]] {
        if ((reinterpret_cast<uintptr_t>(host) % alignof(T)) == 0)
            return __atomic_load_n(reinterpret_cast<const T *>(host), __ATOMIC_ACQUIRE);
        T v;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        __builtin_memcpy(&v, host, sizeof(T));
        return v;
    }
    return slow_read<T>(st, vaddr);
}

template <typename T, MemMode M>
inline void write(State *st, u8 *mem, u32 vaddr, T value) {
    if (u8 *host = host_address<M>(mem, vaddr)) [[likely]] {
        if ((reinterpret_cast<uintptr_t>(host) % alignof(T)) == 0)
            __atomic_store_n(reinterpret_cast<T *>(host), value, __ATOMIC_RELEASE);
        else {
            __builtin_memcpy(host, &value, sizeof(T));
            __atomic_thread_fence(__ATOMIC_RELEASE);
        }
        return;
    }
    slow_write<T>(st, vaddr, value);
}

} // namespace

// Address: base location a plus constant offset i0
template <typename T, MemMode M>
HANDLER(h_read) {
    const u32 vaddr = ld<u32>(st, op->a) + op->i0;
    // Opening this as a zero page put 0 in the destination register; Uncharted then
    // branched through it (PC 0). Real RAM never sits this low, so skip the fault path.
    if (below_guest_ram(vaddr)) {
        if constexpr (sizeof(T) == 8)
            sto<u64>(st, op->d, 0);
        else
            sto<u32>(st, op->d, 0);
        NEXT();
    }
    ensure_mapped<M>(st, vaddr, sizeof(T), false);
    const T v = read<T, M>(st, mem, vaddr);
    if constexpr (sizeof(T) == 8)
        sto<u64>(st, op->d, v);
    else
        sto<u32>(st, op->d, v);
    NEXT();
}

template <typename T, MemMode M>
HANDLER(h_write) {
    const u32 vaddr = ld<u32>(st, op->a) + op->i0;
    if (below_guest_ram(vaddr))
        NEXT();
    const T v = static_cast<T>(ld<std::conditional_t<sizeof(T) == 8, u64, u32>>(st, op->b));
    ensure_mapped<M>(st, vaddr, sizeof(T), true);
    write<T, M>(st, mem, vaddr, v);
    NEXT();
}

template <typename T, MemMode M>
HANDLER(h_xread) {
    const u32 vaddr = ld<u32>(st, op->a) + op->i0;
    if (below_guest_ram(vaddr)) {
        st->excl_valid = 0;
        if constexpr (sizeof(T) == 8)
            sto<u64>(st, op->d, 0);
        else
            sto<u32>(st, op->d, 0);
        NEXT();
    }
    ensure_mapped<M>(st, vaddr, sizeof(T), false);
    GlobalMonitor &table = monitor();
    table.lock();
    const T v = read<T, M>(st, mem, vaddr);
    const u32 slot = monitor_slot(st);
    table.addr[slot] = vaddr;
    table.value[slot] = v;
    st->excl_valid = 1;
    st->excl_addr = vaddr;
    st->excl_value = v;
    table.unlock();
    if constexpr (sizeof(T) == 8)
        sto<u64>(st, op->d, v);
    else
        sto<u32>(st, op->d, v);
    NEXT();
}

// 0 when the store happened, 1 when the reservation was lost
template <typename T, MemMode M>
HANDLER(h_xwrite) {
    const u32 vaddr = ld<u32>(st, op->a) + op->i0;
    if (below_guest_ram(vaddr)) {
        st->excl_valid = 0;
        sto<u32>(st, op->d, 1);
        NEXT();
    }
    const T v = static_cast<T>(ld<std::conditional_t<sizeof(T) == 8, u64, u32>>(st, op->b));
    ensure_mapped<M>(st, vaddr, sizeof(T), true);
    GlobalMonitor &table = monitor();
    table.lock();
    const u32 slot = monitor_slot(st);
    u32 status = 1;
    if (table.addr[slot] == vaddr) {
        // Snapshot first. Clearing every reservation before the store made a failed STREX drop
        // the other waiters' reservations too, so every contender retried and none stored.
        const T expected = static_cast<T>(table.value[slot]);
        bool stored = false;
        if (u8 *host = host_address<M>(mem, vaddr)) [[likely]] {
            // A 4-byte-aligned LDREXD is a real guest pattern (tagged pointers). The atomic builtin faults on it.
            if ((reinterpret_cast<uintptr_t>(host) % alignof(T)) == 0) {
                T *p = reinterpret_cast<T *>(host);
                T seen = expected;
                stored = __atomic_compare_exchange_n(p, &seen, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            } else {
                stored = slow_write_exclusive<T>(st, vaddr, v, expected);
            }
        } else {
            stored = slow_write_exclusive<T>(st, vaddr, v, expected);
        }
        if (stored) {
            for (u32 &reserved : table.addr) {
                if (reserved == vaddr)
                    reserved = kNoReservation;
            }
            status = 0;
        }
    }
    // STREX clears this CPU's monitor whether or not the store happened.
    table.addr[slot] = kNoReservation;
    st->excl_valid = 0;
    table.unlock();
    sto<u32>(st, op->d, status);
    NEXT();
}

HANDLER(h_clear_exclusive) {
    clear_monitor(st);
    NEXT();
}

HANDLER(h_barrier) {
    // Inner-shareable, matching a guest DMB. A system-wide fence drains more than the guest asked for.
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
    NEXT();
}

// i0: guest PC, i1: Dynarmic::A32::Exception
HANDLER(h_exception) {
    {
        HostFpScope fp;
        st->engine->callbacks().exception(op->i0, op->i1);
    }
    NEXT();
}

HANDLER(h_svc) {
    st->svc_called = 1;
    st->halt.fetch_or(HALT_SVC, std::memory_order_seq_cst);
    NEXT();
}

// p: function, a/b/c: its arguments
HANDLER(h_call_host) {
    const u64 a = ld<u64>(st, op->a);
    const u64 b = ld<u64>(st, op->b);
    const u64 c = ld<u64>(st, op->c);
    {
        HostFpScope fp;
        reinterpret_cast<void (*)(u64, u64, u64)>(op->p)(a, b, c);
    }
    NEXT();
}

template <MemMode M>
static Handler pick_read(O op) {
    switch (op) {
    case O::A32ReadMemory8: return &h_read<u8, M>;
    case O::A32ReadMemory16: return &h_read<u16, M>;
    case O::A32ReadMemory32: return &h_read<u32, M>;
    case O::A32ReadMemory64: return &h_read<u64, M>;
    case O::A32ExclusiveReadMemory8: return &h_xread<u8, M>;
    case O::A32ExclusiveReadMemory16: return &h_xread<u16, M>;
    case O::A32ExclusiveReadMemory32: return &h_xread<u32, M>;
    case O::A32ExclusiveReadMemory64: return &h_xread<u64, M>;
    case O::A32WriteMemory8: return &h_write<u8, M>;
    case O::A32WriteMemory16: return &h_write<u16, M>;
    case O::A32WriteMemory32: return &h_write<u32, M>;
    case O::A32WriteMemory64: return &h_write<u64, M>;
    case O::A32ExclusiveWriteMemory8: return &h_xwrite<u8, M>;
    case O::A32ExclusiveWriteMemory16: return &h_xwrite<u16, M>;
    case O::A32ExclusiveWriteMemory32: return &h_xwrite<u32, M>;
    case O::A32ExclusiveWriteMemory64: return &h_xwrite<u64, M>;
    default: return nullptr;
    }
}

static Handler memory_handler(MemMode mode, O op) {
    switch (mode) {
    case MemMode::Direct: return pick_read<MemMode::Direct>(op);
    case MemMode::PageTable: return pick_read<MemMode::PageTable>(op);
    default: return pick_read<MemMode::Slow>(op);
    }
}

namespace {

bool is_read(O op) {
    switch (op) {
    case O::A32ReadMemory8:
    case O::A32ReadMemory16:
    case O::A32ReadMemory32:
    case O::A32ReadMemory64:
    case O::A32ExclusiveReadMemory8:
    case O::A32ExclusiveReadMemory16:
    case O::A32ExclusiveReadMemory32:
    case O::A32ExclusiveReadMemory64:
        return true;
    default:
        return false;
    }
}

bool is_exclusive_write(O op) {
    return op == O::A32ExclusiveWriteMemory8 || op == O::A32ExclusiveWriteMemory16 || op == O::A32ExclusiveWriteMemory32
        || op == O::A32ExclusiveWriteMemory64;
}

void log_ignored_coprocessor(int coproc, const char *what) {
    static std::atomic<int> logged{ 0 };
    if (logged.fetch_add(1) < 32)
        LOG_WARN("Unhandled coprocessor instruction ({} on p{}): ignored", what, coproc);
}

// The CP15 registers Vita code uses, by (two, opc1, CRn, CRm, opc2); 0 when not one of them
u16 cp15_register(const IR::Value::CoprocessorInfo &info) {
    const bool two = info[1] != 0;
    const unsigned opc1 = info[2];
    const unsigned crn = info[3];
    const unsigned crm = info[4];
    const unsigned opc2 = info[5];
    if (opc1 != 0 || crm != 0)
        return 0;
    if (crn == 13 && opc2 == 3)
        return offsetof(State, cp15_tpidruro);
    if (!two && crn == 13 && opc2 == 2)
        return offsetof(State, cp15_tpidrurw);
    if (!two && crn == 1 && opc2 == 0)
        return offsetof(State, cp15_sctlr);
    if (!two && crn == 3 && opc2 == 0)
        return offsetof(State, cp15_dacr);
    return 0;
}

} // namespace

bool compile_mem(Ctx &c, IR::Inst *inst) {
    const O op = inst->GetOpcode();
    if (Handler fn = memory_handler(c.mem_mode, op)) {
        u16 base;
        u32 offset;
        c.address(inst->GetArg(1), base, offset);
        if (is_read(op)) {
            const u16 d = c.dst(inst);
            Op &o = c.emit(fn);
            o.d = d;
            o.a = base;
            o.i0 = offset;
        } else {
            const u16 value = c.src(inst->GetArg(2));
            const u16 d = is_exclusive_write(op) ? c.dst(inst) : 0;
            Op &o = c.emit(fn);
            o.d = d;
            o.a = base;
            o.b = value;
            o.i0 = offset;
        }
        return true;
    }

    switch (op) {
    case O::A32ClearExclusive:
        c.emit(&h_clear_exclusive);
        return true;
    case O::A32DataSynchronizationBarrier:
    case O::A32DataMemoryBarrier:
    case O::A32InstructionSynchronizationBarrier:
        c.emit(&h_barrier);
        return true;
    case O::A32ExceptionRaised: {
        const u32 pc = inst->GetArg(0).GetU32();
        const auto exception = static_cast<Exception>(inst->GetArg(1).GetU64());
        switch (exception) {
        case Exception::PreloadData:
        case Exception::PreloadDataWithIntentToWrite:
        case Exception::PreloadInstruction:
        case Exception::SendEvent:
        case Exception::SendEventLocal:
        case Exception::WaitForEvent:
        case Exception::Yield:
            return true;
        default:
            break;
        }
        Op &o = c.emit(&h_exception);
        o.i0 = pc;
        o.i1 = static_cast<u32>(exception);
        return true;
    }
    case O::A32CallSupervisor:
        c.emit(&h_svc);
        return true;
    case O::CallHostFunction: {
        const auto arg = [&](std::size_t i) -> u16 {
            const IR::Value v = inst->GetArg(i);
            if (v.IsEmpty())
                return OFF_ZERO;
            return c.src(v);
        };
        const u16 a = arg(1);
        const u16 b = arg(2);
        const u16 cc = arg(3);
        Op &o = c.emit(&h_call_host);
        o.a = a;
        o.b = b;
        o.c = cc;
        o.p = inst->GetArg(0).GetU64();
        return true;
    }
    case O::Breakpoint:
        return true;

    case O::A32CoprocGetOneWord:
    case O::A32CoprocSendOneWord: {
        const auto info = inst->GetArg(0).GetCoprocInfo();
        const bool get = op == O::A32CoprocGetOneWord;
        const u16 reg = info[0] == 15 ? cp15_register(info) : 0;
        if (!reg) {
            if (info[0] == 15)
                LOG_WARN("Unhandled CP15 MCR or MRC: two={} opc1={} CRn={} CRm={} opc2={}", info[1], info[2], info[3], info[4], info[5]);
            log_ignored_coprocessor(info[0], get ? "MRC" : "MCR");
            if (get)
                c.imm32(c.dst(inst), 0);
            return true;
        }
        if (get) {
            c.copy(c.dst(inst), reg, 4);
        } else {
            const IR::Value v = inst->GetArg(1);
            if (v.IsImmediate())
                c.imm32(reg, v.GetU32());
            else
                c.copy(reg, c.src(v), 4);
        }
        return true;
    }
    case O::A32CoprocGetTwoWords: {
        log_ignored_coprocessor(inst->GetArg(0).GetCoprocInfo()[0], "MRRC");
        c.imm64(c.dst(inst), 0);
        return true;
    }
    case O::A32CoprocInternalOperation:
        log_ignored_coprocessor(inst->GetArg(0).GetCoprocInfo()[0], "CDP");
        return true;
    case O::A32CoprocSendTwoWords:
        log_ignored_coprocessor(inst->GetArg(0).GetCoprocInfo()[0], "MCRR");
        return true;
    case O::A32CoprocLoadWords:
        log_ignored_coprocessor(inst->GetArg(0).GetCoprocInfo()[0], "LDC");
        return true;
    case O::A32CoprocStoreWords:
        log_ignored_coprocessor(inst->GetArg(0).GetCoprocInfo()[0], "STC");
        return true;
    default:
        return false;
    }
}

} // namespace interp

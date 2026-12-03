// evmone: Fast Ethereum Virtual Machine implementation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstdint>

namespace evmone
{
#ifdef HOST_EXEC
/// Cooperative abort of this thread's execution: while `p` is set and `*p == on`, the storage,
/// call, create, keccak, log, selfdestruct and external-account instructions fail their frame
/// (EVMC_FAILURE) and set `fired`. Fired is sticky: every frame up the stack fails as its child
/// returns (EVMONE_ABORT_UNWIND), so no instruction runs after it. The run is garbage: discard it.
struct AbortWatch
{
    const std::atomic<uint8_t>* p = nullptr;
    uint8_t on = 0;
    bool fired = false;
};
inline thread_local AbortWatch abort_watch;

[[gnu::always_inline]] inline bool abort_requested() noexcept
{
    auto& w = abort_watch;
    if (w.fired) [[unlikely]]
        return true;
    if (w.p == nullptr || w.p->load(std::memory_order_relaxed) != w.on) [[likely]]
        return false;
    w.fired = true;
    return true;
}

/// Watches *p for `on` within the scope; `fired()` says whether an instruction saw it.
struct AbortWatchScope
{
    AbortWatchScope(const std::atomic<uint8_t>* p, uint8_t on) noexcept
    {
        abort_watch = {p, on, false};
    }
    ~AbortWatchScope() { abort_watch = {}; }
    bool fired() const noexcept { return abort_watch.fired; }
    AbortWatchScope(const AbortWatchScope&) = delete;
    AbortWatchScope& operator=(const AbortWatchScope&) = delete;
};
#define EVMONE_ABORT_POINT(gas_left)          \
    do                                        \
    {                                         \
        if (::evmone::abort_requested())      \
            return {EVMC_FAILURE, (gas_left)}; \
    } while (0)
#define EVMONE_ABORT_UNWIND(gas_left)          \
    do                                         \
    {                                          \
        if (::evmone::abort_watch.fired)       \
            return {EVMC_FAILURE, (gas_left)}; \
    } while (0)
#else
#define EVMONE_ABORT_POINT(gas_left) \
    do                               \
    {                                \
    } while (0)
#define EVMONE_ABORT_UNWIND(gas_left) EVMONE_ABORT_POINT(gas_left)
#endif
}  // namespace evmone

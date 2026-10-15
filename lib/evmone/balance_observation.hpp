// evmone: Fast Ethereum Virtual Machine implementation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <intx/intx.hpp>

namespace evmone
{
#ifdef HOST_EXEC
/// While set, the next Host::get_balance on this thread is a sufficiency check
/// (is the balance at least *threshold?), not a read of the value. A client
/// re-using speculative results can then re-check the threshold instead of
/// requiring the exact balance. Host builds only: guests never set it.
inline thread_local const intx::uint256* balance_check_threshold = nullptr;

struct BalanceCheckScope
{
    explicit BalanceCheckScope(const intx::uint256& v) noexcept { balance_check_threshold = &v; }
    ~BalanceCheckScope() { balance_check_threshold = nullptr; }
    BalanceCheckScope(const BalanceCheckScope&) = delete;
    BalanceCheckScope& operator=(const BalanceCheckScope&) = delete;
};
#else
struct BalanceCheckScope
{
    explicit BalanceCheckScope(const intx::uint256&) noexcept {}
};
#endif
}  // namespace evmone

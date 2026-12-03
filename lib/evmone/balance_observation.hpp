// evmone: Fast Ethereum Virtual Machine implementation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <evmc/evmc.hpp>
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

/// The balance of `addr`, asked only to compare it with `at_least` (the sufficiency checks of
/// a value-carrying call and of a CREATE endowment): a threshold for the host, not a read.
[[gnu::always_inline]] inline intx::uint256 balance_for_check(
    evmc::HostContext& host, const evmc::address& addr, const intx::uint256& at_least) noexcept
{
    const BalanceCheckScope check{at_least};
    return intx::be::load<intx::uint256>(host.get_balance(addr));
}
/// As above, through the C++ host when there is one, seeded with the frame's account node.
[[gnu::always_inline]] inline intx::uint256 balance_for_check(evmc::HostContext& host,
    evmc::Host* cpp_host, void* acc_in, const evmc::address& addr,
    const intx::uint256& at_least) noexcept
{
    const BalanceCheckScope check{at_least};
    return intx::be::load<intx::uint256>(
        cpp_host != nullptr ? cpp_host->get_balance(addr, acc_in) : host.get_balance(addr));
}
#else
/// Guests record nothing: this is the plain read the check always was.
[[gnu::always_inline]] inline intx::uint256 balance_for_check(
    evmc::HostContext& host, const evmc::address& addr, const intx::uint256&) noexcept
{
    return intx::be::load<intx::uint256>(host.get_balance(addr));
}
[[gnu::always_inline]] inline intx::uint256 balance_for_check(evmc::HostContext& host,
    evmc::Host* cpp_host, void* acc_in, const evmc::address& addr,
    const intx::uint256&) noexcept
{
    return intx::be::load<intx::uint256>(
        cpp_host != nullptr ? cpp_host->get_balance(addr, acc_in) : host.get_balance(addr));
}
#endif
}  // namespace evmone

// evmone: Fast Ethereum Virtual Machine implementation
// Copyright 2026 The zvm1 Authors (modifications)
// Copyright 2018 The evmone Authors (original)
// SPDX-License-Identifier: Apache-2.0

/// @file
/// EVMC instance (class VM) and entry point of evmone is defined here.

#include "vm.hpp"
#include "baseline.hpp"
#include <evmone/evmone.h>
#ifdef HOST_EXEC
#include <evmone_precompiles/keccak.hpp>
#include <cstring>
#endif
#include <cassert>

/// Whether the built-in tracers (the "trace", "histogram" and "opcode.count" options) are
/// available. They pull in <iostream> and tracing.cpp, and through them the whole standard
/// library stream and locale machinery, which is dead weight for embedders that never enable
/// them -- notably zkVM guests, where it is a large fraction of the program image.
#ifndef EVMONE_TRACING
#define EVMONE_TRACING 1
#endif

#if EVMONE_TRACING
#include <iostream>
#endif

/// Whether the "advanced" option, which selects the advanced interpreter, is available. Naming
/// advanced::execute here keeps that interpreter and its instruction tables (op_tables is 32 KB)
/// in the binary even when nothing selects it, which costs a zkVM guest that copies its read-only
/// data into RAM at the start of every run. Embedders that only run the baseline interpreter
/// compile it out.
#ifndef EVMONE_ADVANCED
#define EVMONE_ADVANCED 1
#endif

#if EVMONE_ADVANCED
#include "advanced_execution.hpp"
#endif

namespace evmone
{
namespace
{
void destroy(evmc_vm* vm) noexcept
{
    // assert(vm != nullptr);
    delete static_cast<VM*>(vm);
}

evmc_set_option_result set_option(evmc_vm* c_vm, char const* c_name, char const* c_value) noexcept
{
    const auto name = (c_name != nullptr) ? std::string_view{c_name} : std::string_view{};
    // Both are unused if neither the cgoto option nor the tracers are compiled in.
    [[maybe_unused]] const auto value =
        (c_value != nullptr) ? std::string_view{c_value} : std::string_view{};
    [[maybe_unused]] auto& vm = *static_cast<VM*>(c_vm);

#if EVMONE_ADVANCED
    if (name == "advanced")
    {
        c_vm->execute = evmone::advanced::execute;
        return EVMC_SET_OPTION_SUCCESS;
    }
    else
#endif
    if (name == "cgoto")
    {
#if EVMONE_CGOTO_SUPPORTED
        if (value == "no")
        {
            vm.cgoto = false;
            return EVMC_SET_OPTION_SUCCESS;
        }
        return EVMC_SET_OPTION_INVALID_VALUE;
#else
        return EVMC_SET_OPTION_INVALID_NAME;
#endif
    }
#if EVMONE_TRACING
    else if (name == "trace")
    {
        vm.add_tracer(create_instruction_tracer(std::clog));
        return EVMC_SET_OPTION_SUCCESS;
    }
    else if (name == "histogram")
    {
        vm.add_tracer(create_histogram_tracer(std::clog));
        return EVMC_SET_OPTION_SUCCESS;
    }
    else if (name == "opcode.count")
    {
        vm.add_tracer(create_instruction_counter(value));
    }
#endif
    return EVMC_SET_OPTION_INVALID_NAME;
}

}  // namespace


VM::VM() noexcept
  : evmc_vm{
        EVMC_ABI_VERSION,
        "evmone",
        PROJECT_VERSION,
        evmone::destroy,
        evmone::baseline::execute,
        evmone::set_option,
    }
{
    m_execution_states.reserve(1025);
}

ExecutionState& VM::get_execution_state(size_t depth) noexcept
{
    // Vector already has the capacity for all possible depths,
    // so reallocation never happens (therefore: noexcept).
    // The ExecutionStates are lazily created because they pre-allocate EVM memory and stack.
    // assert(depth < m_execution_states.capacity());
    if (m_execution_states.size() <= depth)
        m_execution_states.resize(depth + 1);
    return m_execution_states[depth];
}

#if !EVMONE_LEAN_CODE_CACHE
std::shared_ptr<baseline::CodeAnalysis> CodeCache::get(const evmc::bytes32& code_hash)
{
    const auto it = map_.find(code_hash);
    if (it == map_.end())
        return nullptr;
    lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
    return it->second->second;
}

void CodeCache::put(const evmc::bytes32& code_hash, std::shared_ptr<baseline::CodeAnalysis> code)
{
    auto it = map_.find(code_hash);
    lru_list_.emplace_front(code_hash, std::move(code));
    if (it != map_.end())
    {
        lru_list_.erase(it->second);
        map_.erase(it);
    }
    map_[code_hash] = lru_list_.begin();

    if (map_.size() > SIZE)
    {
        auto last = lru_list_.end();
        --last;
        map_.erase(last->first);
        lru_list_.pop_back();
    }
}
#endif

bool VM::has_cached_execution() const noexcept
{
    return execute == static_cast<decltype(execute)>(baseline::execute);
}

#ifdef HOST_EXEC
std::shared_ptr<const baseline::CodeAnalysis> SharedCodeCache::get(const evmc::bytes32& code_hash)
{
    auto& s = shard(code_hash);
    std::lock_guard lk{s.mu};
    const auto it = s.map.find(code_hash);
    if (it == s.map.end())
    {
        ++s.misses;
        return nullptr;
    }
    ++s.hits;
    s.lru.splice(s.lru.begin(), s.lru, it->second);
    return it->second->analysis;
}

std::shared_ptr<const baseline::CodeAnalysis> SharedCodeCache::put(
    const evmc::bytes32& code_hash, bytes_view code)
{
    auto analysis = std::make_shared<const baseline::CodeAnalysis>(baseline::analyze(code));
    // Verify outside the lock; a miss is rare and one keccak pass is ~1 us per KiB.
    const bool genuine =
        !code.empty() &&
        std::memcmp(ethash::keccak256(code.data(), code.size()).bytes, code_hash.bytes, 32) == 0;
    auto& s = shard(code_hash);
    std::lock_guard lk{s.mu};
    if (!genuine)
    {
        ++s.rejected;
        return analysis;
    }
    if (const auto it = s.map.find(code_hash); it != s.map.end())
        return it->second->analysis;  // another thread analyzed it first; keep the first copy
    const auto c = cost(code.size());
    s.lru.push_front(Entry{code_hash, analysis, c});
    s.map.emplace(code_hash, s.lru.begin());
    s.bytes += c;
    while (s.bytes > m_shard_budget && s.lru.size() > 1)
    {
        const auto& victim = s.lru.back();
        s.bytes -= victim.cost;
        s.map.erase(victim.hash);
        s.lru.pop_back();
    }
    return analysis;
}

uint64_t SharedCodeCache::hits() const noexcept
{
    uint64_t n = 0;
    for (const auto& s : m_shards)
    {
        std::lock_guard lk{s.mu};
        n += s.hits;
    }
    return n;
}

uint64_t SharedCodeCache::misses() const noexcept
{
    uint64_t n = 0;
    for (const auto& s : m_shards)
    {
        std::lock_guard lk{s.mu};
        n += s.misses;
    }
    return n;
}

uint64_t SharedCodeCache::rejected() const noexcept
{
    uint64_t n = 0;
    for (const auto& s : m_shards)
    {
        std::lock_guard lk{s.mu};
        n += s.rejected;
    }
    return n;
}

size_t SharedCodeCache::bytes() const noexcept
{
    size_t n = 0;
    for (const auto& s : m_shards)
    {
        std::lock_guard lk{s.mu};
        n += s.bytes;
    }
    return n;
}

#endif

}  // namespace evmone

extern "C" {
EVMC_EXPORT evmc_vm* evmc_create_evmone() noexcept
{
    return new evmone::VM{};
}
}

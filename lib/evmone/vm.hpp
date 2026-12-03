// evmone: Fast Ethereum Virtual Machine implementation
// Copyright 2026 The zvm1 Authors (modifications)
// Copyright 2021 The evmone Authors (original)
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "baseline.hpp"
#include "execution_state.hpp"
#include "tracing.hpp"
#include <evmc/evmc.h>

#include <list>
#include <vector>
#ifdef HOST_EXEC
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define EVMONE_CGOTO_SUPPORTED 0
#else
#define EVMONE_CGOTO_SUPPORTED 1
#endif

#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || \
    (defined(SP1) && defined(__riscv)) || defined(EVMONE_RV32_DISPATCH_TEST) || defined(ZISK)
/// The code cache holds the analyses by value in the map, without LRU eviction: a guest runs one
/// block on a fresh VM, so the LRU eviction never fires on mainnet blocks and the LRU list, the
/// shared_ptr and the per-hit splice are pure overhead. EVMONE_RV32_DISPATCH_TEST builds it on
/// the host for testing; the host keeps the bounded LRU cache.
#define EVMONE_LEAN_CODE_CACHE 1
#else
#define EVMONE_LEAN_CODE_CACHE 0
#endif

namespace evmone
{
#if EVMONE_LEAN_CODE_CACHE
class CodeCache
{
    /// The map is node-based: the analysis of a running frame stays put while a nested call
    /// inserts (and rehashes). The key is the full 32-byte hash (the guest's std::hash only
    /// takes its last word, so equality must not rely on it).
    std::unordered_map<evmc::bytes32, baseline::CodeAnalysis> map_;

public:
    /// Returns the analysis of code_hash, made with analyze() when missing. The pointer stays
    /// valid for the lifetime of the cache.
    template <typename Analyze>
    const baseline::CodeAnalysis* get_or_analyze(const evmc::bytes32& code_hash, Analyze&& analyze)
    {
        const auto it = map_.find(code_hash);
        if (it != map_.end())
            return &it->second;
        return &map_.emplace(code_hash, analyze()).first->second;
    }
};
#else
class CodeCache
{
    // TODO: Make configurable by VM API.
    static constexpr size_t SIZE = 5000;

    using LRUList = std::list<std::pair<evmc::bytes32, std::shared_ptr<baseline::CodeAnalysis>>>;
    LRUList lru_list_;
    std::unordered_map<evmc::bytes32, LRUList::iterator> map_;

public:
    std::shared_ptr<baseline::CodeAnalysis> get(const evmc::bytes32& code_hash);

    void put(const evmc::bytes32& code_hash, std::shared_ptr<baseline::CodeAnalysis> code);

    template <typename Analyze>
    std::shared_ptr<baseline::CodeAnalysis> get_or_analyze(
        const evmc::bytes32& code_hash, Analyze&& analyze)
    {
        auto p = get(code_hash);
        if (p == nullptr)
        {
            p = std::make_shared<baseline::CodeAnalysis>(analyze());
            put(code_hash, p);
        }
        return p;
    }
};
#endif

#ifdef HOST_EXEC  // host builds only: guests are single-threaded and have no std::mutex
/// A code-analysis cache shared by many VMs on many threads: analysis depends
/// only on the code bytes, so it is valid across blocks, transactions and
/// threads. Sharded by code hash, each shard under its own mutex, bounded by
/// bytes and evicting the least recently used entry.
///
/// An entry is stored only when keccak256(code) equals the hash it is stored
/// under, so code that a database returned wrong or empty is never cached: the
/// caller still executes it (and fails the block's root check), but a re-run
/// that reads the right code is not served the wrong analysis.
class SharedCodeCache
{
public:
    static constexpr size_t SHARDS = 64;

    /// `budget_bytes` bounds the estimated memory of all entries (padded code,
    /// jumpdest bitmap and bookkeeping). Each shard keeps at least its newest entry.
    explicit SharedCodeCache(size_t budget_bytes = size_t{256} << 20) noexcept
      : m_shard_budget{budget_bytes / SHARDS > 0 ? budget_bytes / SHARDS : 1}
    {}

    std::shared_ptr<const baseline::CodeAnalysis> get(const evmc::bytes32& code_hash);

    /// Analyzes `code` and returns the analysis. Stores it under `code_hash` only
    /// if `code` is not empty and hashes to `code_hash`; if another thread stored
    /// it first, returns that copy.
    std::shared_ptr<const baseline::CodeAnalysis> put(
        const evmc::bytes32& code_hash, bytes_view code);

    uint64_t hits() const noexcept;
    uint64_t misses() const noexcept;
    uint64_t rejected() const noexcept;  ///< analyses not stored: empty or wrong code
    size_t bytes() const noexcept;

    /// The memory an entry for `code_size` bytes of code is charged.
    static constexpr size_t cost(size_t code_size) noexcept
    {
        return code_size + code_size / 8 + 33 + 160;
    }

private:
    struct Entry
    {
        evmc::bytes32 hash;
        std::shared_ptr<const baseline::CodeAnalysis> analysis;
        size_t cost;
    };
    struct alignas(64) Shard
    {
        mutable std::mutex mu;
        std::list<Entry> lru;  ///< most recently used first
        std::unordered_map<evmc::bytes32, std::list<Entry>::iterator> map;
        size_t bytes = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t rejected = 0;
    };
    Shard& shard(const evmc::bytes32& h) noexcept { return m_shards[h.bytes[31] % SHARDS]; }

    size_t m_shard_budget;
    std::array<Shard, SHARDS> m_shards;
};

#endif

/// The evmone EVMC instance.
class VM : public evmc_vm
{
public:
    bool cgoto = EVMONE_CGOTO_SUPPORTED;

private:
    std::vector<ExecutionState> m_execution_states;
    CodeCache m_code_cache;
#ifdef HOST_EXEC
    SharedCodeCache* m_shared_code_cache = nullptr;
#endif
    std::unique_ptr<Tracer> m_first_tracer;

public:
    VM() noexcept;

    /// Whether execute_cached_code() applies: only the Baseline interpreter caches analyses.
    [[nodiscard]] bool has_cached_execution() const noexcept;

    /// Executes msg in the Baseline interpreter with the cached analysis of code_hash (made with
    /// get_code when missing). The result is built in the caller's return slot: a raw
    /// evmc_result cost a release_raw() copy and a re-wrap per message, and a
    /// std::optional<evmc::Result> two moves. get_code is a template parameter, not a
    /// std::function: the call is resolved in the caller's lambda with no type erasure.
    template <typename GetCode>
    evmc::Result execute_cached_code(evmc::Host& host, evmc_revision rev, const evmc_message& msg,
        const evmc::bytes32& code_hash, GetCode&& get_code) noexcept
    {
#ifdef HOST_EXEC
        // The code is fetched on every cached execution, hit or miss: a host that records
        // code reads (a witness) sees the same reads with the caches on or off.
        const auto code = get_code(msg.code_address);
        if (m_shared_code_cache != nullptr)
        {
            auto sp = m_shared_code_cache->get(code_hash);
            if (sp == nullptr)
                sp = m_shared_code_cache->put(code_hash, code);
            return baseline::execute(
                *this, evmc::Host::get_interface(), host.to_context(), rev, msg, *sp);
        }
        const auto p = m_code_cache.get_or_analyze(code_hash, [&] { return baseline::analyze(code); });
        return baseline::execute(
            *this, evmc::Host::get_interface(), host.to_context(), rev, msg, *p);
#else
        const auto p = m_code_cache.get_or_analyze(
            code_hash, [&] { return baseline::analyze(get_code(msg.code_address)); });
        return baseline::execute(
            *this, evmc::Host::get_interface(), host.to_context(), rev, msg, *p);
#endif
    }

    [[nodiscard]] ExecutionState& get_execution_state(size_t depth) noexcept;

    void add_tracer(std::unique_ptr<Tracer> tracer) noexcept
    {
        // Find the first empty unique_ptr and assign the new tracer to it.
        auto* end = &m_first_tracer;
        while (*end)
            end = &(*end)->m_next_tracer;
        *end = std::move(tracer);
    }

    void remove_tracers() noexcept { m_first_tracer.reset(); }

#ifdef HOST_EXEC
    /// Use `cache` (shared, thread-safe) instead of this VM's own LRU. On a hit
    /// the code is still fetched through `get_code`, so a host that records
    /// which code a block read (a witness) sees exactly the reads it would see
    /// without the cache; only the analysis is skipped.
    void set_shared_code_cache(SharedCodeCache* cache) noexcept { m_shared_code_cache = cache; }
#endif

    [[nodiscard]] Tracer* get_tracer() const noexcept { return m_first_tracer.get(); }
};
}  // namespace evmone

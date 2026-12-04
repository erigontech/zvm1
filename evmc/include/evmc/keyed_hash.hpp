// EVMC: Ethereum Client-VM Connector API.
// Copyright 2026 The zvm1 Authors (modifications)
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

// Lemire-Kaser MULTILINEAR over 32-bit chunks: strongly universal.
namespace evmc::keyed_hash
{
inline constexpr size_t address_chunks = 5;
inline constexpr size_t bytes32_chunks = 8;
inline constexpr size_t key_words = 1 + bytes32_chunks;

inline uint32_t hash_chunks(const uint8_t* p, size_t n, const uint64_t* m) noexcept
{
    p = static_cast<const uint8_t*>(__builtin_assume_aligned(p, 4));
    uint64_t acc = m[0];
    for (size_t i = 0; i < n; ++i)
    {
        uint32_t x;
        std::memcpy(&x, p + 4 * i, 4);
        acc += m[i + 1] * x;
    }
    return static_cast<uint32_t>(acc >> 32);
}

inline uint32_t hash_address(const uint8_t* bytes, const uint64_t* m) noexcept
{
    return hash_chunks(bytes, address_chunks, m);
}

inline uint32_t hash_bytes32(const uint8_t* bytes, const uint64_t* m) noexcept
{
    return hash_chunks(bytes, bytes32_chunks, m);
}

// Set once, before any keyed container fills.
inline uint64_t g_key[key_words];
}  // namespace evmc::keyed_hash

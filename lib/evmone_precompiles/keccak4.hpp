// evmone: Fast Ethereum Virtual Machine implementation
// Copyright 2026 The evmone Authors.
// SPDX-License-Identifier: Apache-2.0

/// @file
/// Multi-buffer (4-way AVX2) keccak-256 for batches of independent hashes.
///
/// The four inputs share one permutation schedule: each lane absorbs its next
/// block into the shared state and one Keccak-f[1600] permutation runs for all
/// four. A lane whose input ends early absorbs nothing further (its digest is
/// extracted right after the permute that followed its last block), so every
/// lane's digest is exactly ethash_keccak256(data, size) of its own input.
///
/// Runtime selection inside keccak256_x4(): a CPUID check performed once;
/// without AVX2 it runs four scalar ethash keccak256() calls, so callers need
/// no branch of their own and results are bit-identical on any x86-64.

#pragma once

#include "keccak.h"
#include "keccak.hpp"

namespace ethash
{
/// Whether the 4-way AVX2 path is available on this CPU (checked once).
bool have_keccak4() noexcept;

/// Batch keccak-256 of four independent inputs: out[i] = keccak256(data[i],
/// size[i]). Bit-identical to four scalar calls on any CPU.
void keccak256_x4(
    const uint8_t* const data[4], const size_t size[4], hash256 out[4]) noexcept;

}  // namespace ethash
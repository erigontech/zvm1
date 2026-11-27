// evmone: Fast Ethereum Virtual Machine implementation
// Copyright 2026 The evmone Authors.
// SPDX-License-Identifier: Apache-2.0

/// @file
/// 4-way AVX2 keccak-256. Layout: st[i] holds word i (= 5y + x, as in the
/// scalar reference keccak.c) of the four batched states in the four 64-bit
/// lanes. Every round computes exactly the same arithmetic as the scalar
/// implementation, plane by plane, so a lane's digest equals the scalar
/// ethash_keccak256() of its input on every input.
///
/// The public keccak256_x4() gates on CPUID: without AVX2 it runs four scalar
/// ethash keccak256() calls, so callers need no branch of their own.

#include "keccak4.hpp"

#include <cstring>

#if defined(__x86_64__) && !defined(_MSC_VER) && !defined(SP1) && !defined(SP1TURBO)
#define KECCAK4_X86 1
#include <immintrin.h>
#endif

namespace ethash
{
#if KECCAK4_X86

namespace
{
constexpr size_t kRate = 136;                       // keccak-256 rate, bytes
constexpr uint64_t kLastBit = uint64_t{1} << 63;    // the 0x80 of the pad
constexpr uint64_t kPadBit = 1;                     // the 0x01 of the pad

constexpr uint64_t kRC[24] = {
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
    0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
    0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008};

__attribute__((target("avx2"))) inline __m256i rol64(__m256i v, unsigned s) noexcept
{
    if (s == 0)
        return v;
    const int sl = static_cast<int>(s);
    return _mm256_or_si256(_mm256_slli_epi64(v, sl), _mm256_srli_epi64(v, 64 - sl));
}

// chi: out = b0 ^ (~b1 & b2)
__attribute__((target("avx2"))) inline __m256i chi(__m256i b0, __m256i b1, __m256i b2) noexcept
{
    return _mm256_xor_si256(b0, _mm256_andnot_si256(b1, b2));
}

__attribute__((target("avx2"))) void keccakf1600_x4(__m256i st[25]) noexcept
{
    for (unsigned n = 0; n < 24; ++n)
    {
        // Theta: lane-aligned column parities C[x].
        const __m256i c0 = st[0] ^ st[5] ^ st[10] ^ st[15] ^ st[20];
        const __m256i c1 = st[1] ^ st[6] ^ st[11] ^ st[16] ^ st[21];
        const __m256i c2 = st[2] ^ st[7] ^ st[12] ^ st[17] ^ st[22];
        const __m256i c3 = st[3] ^ st[8] ^ st[13] ^ st[18] ^ st[23];
        const __m256i c4 = st[4] ^ st[9] ^ st[14] ^ st[19] ^ st[24];
        // D[x] = C[x-1] ^ ROT(C[x+1], 1).
        const __m256i d0 = c4 ^ rol64(c1, 1);
        const __m256i d1 = c0 ^ rol64(c2, 1);
        const __m256i d2 = c1 ^ rol64(c3, 1);
        const __m256i d3 = c2 ^ rol64(c4, 1);
        const __m256i d4 = c3 ^ rol64(c0, 1);

        // Rho + Pi + Chi + Iota, one block per output y-plane; transcribed from
        // the scalar reference's round (A -> E planes), B[x][y] in x order so
        // chi is uniform. The comments name the scalar assignments they mirror.
        {
            // y=0: Ba=A[0][0]^D0; Be=rot(A[1][1]^D1,44); Bi=rot(A[2][2]^D2,43);
            //      Bo=rot(A[3][3]^D3,21); Bu=rot(A[4][4]^D4,14)
            const __m256i b0 = st[0] ^ d0;
            const __m256i b1 = rol64(st[6] ^ d1, 44);
            const __m256i b2 = rol64(st[12] ^ d2, 43);
            const __m256i b3 = rol64(st[18] ^ d3, 21);
            const __m256i b4 = rol64(st[24] ^ d4, 14);
            st[0] = chi(b0, b1, b2) ^ _mm256_set1_epi64x(static_cast<long long>(kRC[n]));
            st[1] = chi(b1, b2, b3);
            st[2] = chi(b2, b3, b4);
            st[3] = chi(b3, b4, b0);
            st[4] = chi(b4, b0, b1);
        }
        {
            // y=1: B0=rot(A[3][0]^D3,28); B1=rot(A[4][1]^D4,20); B2=rot(A[0][2]^D0,3);
            //      B3=rot(A[1][3]^D1,45); B4=rot(A[2][4]^D2,61)
            const __m256i b0 = rol64(st[3] ^ d3, 28);
            const __m256i b1 = rol64(st[9] ^ d4, 20);
            const __m256i b2 = rol64(st[10] ^ d0, 3);
            const __m256i b3 = rol64(st[16] ^ d1, 45);
            const __m256i b4 = rol64(st[21] ^ d2, 61);
            st[5] = chi(b0, b1, b2);
            st[6] = chi(b1, b2, b3);
            st[7] = chi(b2, b3, b4);
            st[8] = chi(b3, b4, b0);
            st[9] = chi(b4, b0, b1);
        }
        {
            // y=2: B0=rot(A[1][0]^D1,1); B1=rot(A[2][1]^D2,6); B2=rot(A[3][2]^D3,25);
            //      B3=rot(A[4][3]^D4,8); B4=rot(A[0][4]^D0,18)
            const __m256i b0 = rol64(st[1] ^ d1, 1);
            const __m256i b1 = rol64(st[7] ^ d2, 6);
            const __m256i b2 = rol64(st[13] ^ d3, 25);
            const __m256i b3 = rol64(st[19] ^ d4, 8);
            const __m256i b4 = rol64(st[20] ^ d0, 18);
            st[10] = chi(b0, b1, b2);
            st[11] = chi(b1, b2, b3);
            st[12] = chi(b2, b3, b4);
            st[13] = chi(b3, b4, b0);
            st[14] = chi(b4, b0, b1);
        }
        {
            // y=3: B0=rot(A[4][0]^D4,27); B1=rot(A[0][1]^D0,36); B2=rot(A[1][2]^D1,10);
            //      B3=rot(A[2][3]^D2,15); B4=rot(A[3][4]^D3,56)
            const __m256i b0 = rol64(st[4] ^ d4, 27);
            const __m256i b1 = rol64(st[5] ^ d0, 36);
            const __m256i b2 = rol64(st[11] ^ d1, 10);
            const __m256i b3 = rol64(st[17] ^ d2, 15);
            const __m256i b4 = rol64(st[23] ^ d3, 56);
            st[15] = chi(b0, b1, b2);
            st[16] = chi(b1, b2, b3);
            st[17] = chi(b2, b3, b4);
            st[18] = chi(b3, b4, b0);
            st[19] = chi(b4, b0, b1);
        }
        {
            // y=4: B0=rot(A[2][0]^D2,62); B1=rot(A[3][1]^D3,55); B2=rot(A[4][2]^D4,39);
            //      B3=rot(A[0][3]^D0,41); B4=rot(A[1][4]^D1,2)
            const __m256i b0 = rol64(st[2] ^ d2, 62);
            const __m256i b1 = rol64(st[8] ^ d3, 55);
            const __m256i b2 = rol64(st[14] ^ d4, 39);
            const __m256i b3 = rol64(st[15] ^ d0, 41);
            const __m256i b4 = rol64(st[22] ^ d1, 2);
            st[20] = chi(b0, b1, b2);
            st[21] = chi(b1, b2, b3);
            st[22] = chi(b2, b3, b4);
            st[23] = chi(b3, b4, b0);
            st[24] = chi(b4, b0, b1);
        }
    }
}

// XORs word W of lane L into st[ID L]. The lane index of _mm256_insert_epi64
// must be an immediate, so the four lanes are spelled out.
#define KECCAK4_ABSORB_AT(IDX, L, W)                                       \
    switch (L)                                                             \
    {                                                                      \
        case 0:                                                            \
            st[IDX] = _mm256_xor_si256(st[IDX],                            \
                _mm256_insert_epi64(_mm256_setzero_si256(),                \
                    static_cast<long long>(W), 0));                        \
            break;                                                         \
        case 1:                                                            \
            st[IDX] = _mm256_xor_si256(st[IDX],                            \
                _mm256_insert_epi64(_mm256_setzero_si256(),                \
                    static_cast<long long>(W), 1));                        \
            break;                                                         \
        case 2:                                                            \
            st[IDX] = _mm256_xor_si256(st[IDX],                            \
                _mm256_insert_epi64(_mm256_setzero_si256(),                \
                    static_cast<long long>(W), 2));                        \
            break;                                                         \
        default:                                                           \
            st[IDX] = _mm256_xor_si256(st[IDX],                            \
                _mm256_insert_epi64(_mm256_setzero_si256(),                \
                    static_cast<long long>(W), 3));                        \
            break;                                                         \
    }

}  // namespace

// The AVX2 body. Not the public entry: keccak256_x4() below checks the CPU
// first, so a CPU without AVX2 never executes this.
__attribute__((target("avx2"))) void keccak256_x4_avx2(
    const uint8_t* const data[4], const size_t size[4], hash256 out[4]) noexcept
{
    __m256i st[25];
    for (auto& s : st)
        s = _mm256_setzero_si256();

    const uint8_t* p[4];
    size_t left[4];
    // 0 = absorbing data, 1 = its data ended on a block boundary (a pad-only
    // block comes next), 2 = extracted (absorbs nothing more).
    int phase[4];
    for (unsigned l = 0; l < 4; ++l)
    {
        p[l] = data[l];
        left[l] = size[l];
        phase[l] = 0;
    }

    for (bool any = true; any;)
    {
        any = false;
        bool became_final[4] = {false, false, false, false};
        for (unsigned l = 0; l < 4; ++l)
        {
            if (phase[l] == 2)
                continue;
            any = true;
            if (phase[l] == 0)
            {
                const size_t take = left[l] < kRate ? left[l] : kRate;
                const uint8_t* d = p[l];
                size_t i = 0;
                for (; i + 8 <= take; i += 8)
                {
                    uint64_t w;
                    std::memcpy(&w, d + i, 8);
                    KECCAK4_ABSORB_AT(i / 8, l, w)
                }
                uint64_t tail = 0;
                if (i < take)
                    std::memcpy(&tail, d + i, take - i);
                if (take == kRate)
                {
                    left[l] -= kRate;
                    p[l] = d + kRate;
                    if (left[l] == 0)
                        phase[l] = 1;  // pad-only block next step
                    continue;
                }
                // Final data block: the tail, then 0x01 right after the data.
                if ((take & 7) == 0)
                {
                    if (take < kRate)
                        KECCAK4_ABSORB_AT(take / 8, l, kPadBit)
                }
                else
                {
                    tail |= kPadBit << ((take & 7) * 8);
                    KECCAK4_ABSORB_AT(i / 8, l, tail)
                }
                // The last rate bit is in word 16 for any take <= 135.
                KECCAK4_ABSORB_AT(16, l, kLastBit)
                became_final[l] = true;
            }
            else  // phase 1: pad-only block (the data ended at a boundary)
            {
                KECCAK4_ABSORB_AT(0, l, kPadBit)
                KECCAK4_ABSORB_AT(16, l, kLastBit)
                became_final[l] = true;
            }
        }
        if (!any)
            break;
        keccakf1600_x4(st);
        for (unsigned l = 0; l < 4; ++l)
        {
            if (became_final[l])
            {
                for (unsigned j = 0; j < 4; ++j)
                {
                    uint64_t w;
                    switch (l)
                    {
                        case 0:
                            w = static_cast<uint64_t>(_mm256_extract_epi64(st[j], 0));
                            break;
                        case 1:
                            w = static_cast<uint64_t>(_mm256_extract_epi64(st[j], 1));
                            break;
                        case 2:
                            w = static_cast<uint64_t>(_mm256_extract_epi64(st[j], 2));
                            break;
                        default:
                            w = static_cast<uint64_t>(_mm256_extract_epi64(st[j], 3));
                            break;
                    }
                    std::memcpy(out[l].bytes + 8 * j, &w, 8);
                }
                phase[l] = 2;
            }
        }
    }
#undef KECCAK4_ABSORB_AT
}

bool have_keccak4() noexcept
{
    static const bool ok = [] {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
#else
        return false;
#endif
    }();
    return ok;
}

// The public entry: four scalar calls on a CPU without AVX2 (the node's
// non-AVX2 machines, e.g. Arrow Lake is fine, but keep the gate for anything
// older), the 4-way path otherwise.
void keccak256_x4(const uint8_t* const data[4], const size_t size[4], hash256 out[4]) noexcept
{
    if (!have_keccak4())
    {
        for (unsigned l = 0; l < 4; ++l)
            out[l] = keccak256(data[l], size[l]);
        return;
    }
    keccak256_x4_avx2(data, size, out);
}

#else  // !KECCAK4_X86

void keccak256_x4(
    const uint8_t* const data[4], const size_t size[4], hash256 out[4]) noexcept
{
    for (unsigned l = 0; l < 4; ++l)
        out[l] = keccak256(data[l], size[l]);
}

bool have_keccak4() noexcept { return false; }

#endif  // KECCAK4_X86

}  // namespace ethash
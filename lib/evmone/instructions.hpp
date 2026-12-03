// evmone: Fast Ethereum Virtual Machine implementation
// Copyright 2026 The zvm1 Authors (modifications)
// Copyright 2019 The evmone Authors (original)
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "abort_watch.hpp"
#include "baseline.hpp"
#include "constants.hpp"
#include "execution_state.hpp"
#include "instructions_traits.hpp"
#include "instructions_xmacro.hpp"
#include "word_layout.hpp"
#include <evmone_precompiles/keccak.hpp>
#include <bit>
#include <new>

#ifdef SP1
#include <sp1_syscalls.hpp>
#elif defined(ZISK)
#include <zisk_precompiles.hpp>
#endif

namespace evmone
{
using code_iterator = const uint8_t*;

#if defined(ZISK)
/// Index of the single set bit, else -1.
[[gnu::always_inline]] inline int pow2_bit(const uint256& x) noexcept
{
    int bit = -1;
    for (int i = 0; i < 4; ++i)
    {
        const auto w = x[i];
        if (w == 0)
            continue;
        if (bit >= 0 || (w & (w - 1)) != 0)
            return -1;
        bit = 64 * i + static_cast<int>(std::countr_zero(w));
    }
    return bit;
}
#endif  // ZISK

#if (defined(__riscv) && !defined(__riscv_zbb)) || defined(EVMONE_RV32_DISPATCH_TEST)
/// A 32-bit word of a uint256 (stored as 64-bit words): may alias them. Every word access to a
/// stack item or other uint256 goes through it: through plain uint32_t, GCC's type-based alias
/// analysis takes the access not to touch the uint64_t words, and may drop stores as dead or move
/// loads ahead of the stores they read. Named, since `auto` would deduce plain uint32_t.
typedef uint32_t __attribute__((may_alias)) word32;
#endif

/// Represents the pointer to the stack top item
/// and allows retrieving stack items and manipulating the pointer.
class StackTop
{
    uint256* m_end;  ///< Pointer to the stack end (1 slot above the stack top item).

public:
    explicit(false) StackTop(uint256* end) noexcept
      : m_end{std::assume_aligned<sizeof(uint256)>(end)}
    {}

    /// Returns the pointer to the stack end (the stack slot above the top item).
    [[nodiscard]] uint256* end() noexcept { return m_end; }

    /// Returns the reference to the stack item by index, where 0 means the top item
    /// and positive index values the items further down the stack.
    /// Using [-1] is also valid, but .push() should be used instead.
    [[nodiscard]] uint256& operator[](int index) noexcept { return m_end[-1 - index]; }

    /// Returns the reference to the stack top item.
    [[nodiscard]] uint256& top() noexcept { return m_end[-1]; }

    /// Returns the current top item and move the stack top pointer down.
    /// The value is returned by reference because the stack slot remains valid.
    [[nodiscard]] uint256& pop() noexcept { return *--m_end; }

    /// Assigns the value to the stack top and moves the stack top pointer up.
    void push(const uint256& value) noexcept { *m_end++ = value; }

    /// push() of a value of at most 64 bits (an integral one converts to it, not to uint256):
    /// each word of the new slot is stored once. Converted to a uint256 first, the value went
    /// through a temporary on the C stack that GCC stored to before copying it to the slot.
    void push(uint64_t value) noexcept
    {
#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST)
        // 32-bit words, so that the zero words are stores of the zero register.
        word32* const w = reinterpret_cast<word32*>(m_end++);
        w[0] = static_cast<uint32_t>(value);
        w[1] = static_cast<uint32_t>(value >> 32);
        w[2] = 0;
        w[3] = 0;
        w[4] = 0;
        w[5] = 0;
        w[6] = 0;
        w[7] = 0;
#else
        auto& r = *m_end++;
        r[0] = value;
        r[1] = 0;
        r[2] = 0;
        r[3] = 0;
#endif
    }
};


/// Instruction execution result.
struct Result
{
    evmc_status_code status;
    int64_t gas_left;
};

/// Instruction result indicating that execution terminates unconditionally.
struct TermResult : Result
{};


/// Swap two values.
#if defined(AIRBENDER) && defined(__riscv)
inline void fast_swap(uint256& x, uint256& y) noexcept
{
    // Use BigInt CSR MEMCOPY for 256-bit swap via temp buffer.
    // 3 CSR calls vs ~32 rv32im instructions for manual word-by-word swap.
    // Use uninitialized buffer: MEMCOPY overwrites immediately, skip zero-init.
    // Requires x and y to be 32-byte aligned (stack slots always are).
    alignas(32) char tmp_raw_[sizeof(uint256)];
    const uintptr_t pTmp = reinterpret_cast<uintptr_t>(tmp_raw_);
    const uintptr_t pX = reinterpret_cast<uintptr_t>(&x);
    const uintptr_t pY = reinterpret_cast<uintptr_t>(&y);

    // Fused 3-way MEMCOPY swap in a single asm block.
    // x12 must be re-set before each CSR call (CSR may modify x12).
    asm volatile(
        // Step 1: tmp = x
        "mv x10, %[pTmp]\n\t"
        "mv x11, %[pX]\n\t"
        "li x12, 0x80\n\t"
        "csrrw x0, 0x7CA, x0\n\t"
        // Step 2: x = y
        "mv x10, %[pX]\n\t"
        "mv x11, %[pY]\n\t"
        "li x12, 0x80\n\t"
        "csrrw x0, 0x7CA, x0\n\t"
        // Step 3: y = tmp
        "mv x10, %[pY]\n\t"
        "mv x11, %[pTmp]\n\t"
        "li x12, 0x80\n\t"
        "csrrw x0, 0x7CA, x0\n\t"
        :
        : [pTmp] "r"(pTmp), [pX] "r"(pX), [pY] "r"(pY)
        : "x10", "x11", "x12", "memory"
    );
}
#else
constexpr void fast_swap(uint256& x, uint256& y) noexcept
{
    // The simple std::swap(stack.top(), stack[N]) is not used to work around
    // clang missed optimization: https://github.com/llvm/llvm-project/issues/59116
    // TODO(clang): Check if #59116 bug fix has been released.

    auto t0 = x[0];
    auto t1 = x[1];
    auto t2 = x[2];
    auto t3 = x[3];
    x = y;
    y[0] = t0;
    y[1] = t1;
    y[2] = t2;
    y[3] = t3;
}
#endif

/// Decode DUPN/SWAPN immediate. Returns the stack depth n [17–235],
/// or std::nullopt if the immediate is in the forbidden range [0x5b–0x7f].
constexpr std::optional<int> decode_dupn_swapn_imm(uint8_t imm) noexcept
{
    if (imm >= 0x5b && imm <= 0x7f)
        return std::nullopt;
    return static_cast<uint8_t>(imm + 0x91);
}

/// Decode EXCHANGE immediate. Returns the pair (n, m) with 1 <= n < m and n + m <= 30,
/// or std::nullopt if the immediate is in the forbidden range [0x52–0x7f].
constexpr std::optional<std::pair<int, int>> decode_exchange_imm(uint8_t imm) noexcept
{
    if (imm >= 0x52 && imm <= 0x7f)
        return std::nullopt;
    const auto k = imm ^ 0x8f;
    const auto q = k / 16;
    const auto r = k % 16;
    return (q < r) ? std::pair{q + 1, r + 1} : std::pair{r + 1, 29 - q};
}

constexpr auto max_buffer_size = std::numeric_limits<uint32_t>::max();

/// The size of the EVM 256-bit word.
constexpr auto word_size = 32;

/// Returns number of words what would fit to provided number of bytes,
/// i.e. it rounds up the number bytes to number of words.
constexpr int64_t num_words(uint64_t size_in_bytes) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // A 32-bit add and shift on rv32im. The sum would wrap only for sizes within 31 bytes of
    // 4 GiB, and every caller passes a size whose memory check_memory() has already charged for,
    // which the gas limit keeps orders of magnitude below that.
    return static_cast<int64_t>(static_cast<uint32_t>(size_in_bytes + 31) >> 5);
#else
    return static_cast<int64_t>((size_in_bytes + (word_size - 1)) / word_size);
#endif
}

/// Computes gas cost of copying the given amount of bytes to/from EVM memory.
constexpr int64_t copy_cost(uint64_t size_in_bytes) noexcept
{
    constexpr auto WordCopyCost = 3;
    return num_words(size_in_bytes) * WordCopyCost;
}

/// Grows EVM memory and checks its cost.
///
/// This function should not be inlined because this may affect other inlining decisions:
/// - making check_memory() too costly to inline,
/// - making mload()/mstore()/mstore8() too costly to inline.
///
/// TODO: This function should be moved to Memory class.
[[gnu::noinline]] inline int64_t grow_memory(
    int64_t gas_left, Memory& memory, uint64_t new_size) noexcept
{
    // This implementation recomputes memory.size(). This value is already known to the caller
    // and can be passed as a parameter, but this makes no difference to the performance.

    // Use unsigned arithmetic to avoid signed division overhead on rv32im.
    // new_size is at most 2 * max_buffer_size, so the word counts stay below 2^28.
    const auto new_words = static_cast<uint32_t>((new_size + (word_size - 1)) / word_size);
    const auto current_words = static_cast<uint32_t>(memory.size() >> 5);  // / 32
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    if (new_words < 65536) [[likely]]
    {
        // Below 2 MB of memory both squares fit 32 bits, so the cost does: on rv32 this is one
        // mul per cost instead of a mul/mulhu pair and 64-bit adds and shifts, and the gas
        // deduction is a 32-bit subtract with a borrow instead of a 64-bit one. Every growth on
        // the 200-block corpus is below this (72% of them are by a single word).
        const auto new_cost = 3 * new_words + (new_words * new_words >> 9);
        const auto current_cost = 3 * current_words + (current_words * current_words >> 9);
        const auto cost = new_cost - current_cost;  // new_words > current_words.
        const auto g = static_cast<uint64_t>(gas_left);
        const auto lo = static_cast<uint32_t>(g);
        const auto borrow = static_cast<uint32_t>(lo < cost);
        gas_left = static_cast<int64_t>(
            (uint64_t{static_cast<uint32_t>(g >> 32) - borrow} << 32) | (lo - cost));
        if (gas_left >= 0) [[likely]]
            memory.grow(static_cast<size_t>(new_words) * word_size);
        return gas_left;
    }
#endif
#if defined(ZISK)
    if (new_words == current_words + 1) [[likely]]
    {
        // C(n + 1) - C(n), exact at any size.
        const uint64_t n = current_words;
        const auto cost = 3 + static_cast<int64_t>((((n * n) & 511) + 2 * n + 1) >> 9);
        gas_left -= cost;
        if (gas_left >= 0) [[likely]]
            memory.grow(static_cast<size_t>(new_words) * word_size);
        return gas_left;
    }
#endif
    // The square must be computed in 64 bits: it wraps uint32 once memory crosses
    // 2MB (65536 words), which turns the cost delta negative-then-huge and OOGs the
    // frame. On rv32im a 32x32->64 multiply is still a single mul/mulhu pair.
    const auto new_cost =
        3 * static_cast<uint64_t>(new_words) + (static_cast<uint64_t>(new_words) * new_words >> 9);  // / 512
    const auto current_cost =
        3 * static_cast<uint64_t>(current_words) + (static_cast<uint64_t>(current_words) * current_words >> 9);
    const auto cost = static_cast<int64_t>(new_cost - current_cost);

    gas_left -= cost;
    if (gas_left >= 0) [[likely]]
        memory.grow(static_cast<size_t>(new_words) * word_size);
    return gas_left;
}

/// Check memory requirements of a reasonable size.
inline bool check_memory(
    int64_t& gas_left, Memory& memory, const uint256& offset, uint64_t size) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // On rv32im, use 32-bit word checks to avoid 64-bit OR decomposition overhead.
    // Check that all uint32 words above word[0] are zero (offset fits in 32 bits).
    const word32* const w = reinterpret_cast<const word32*>(&offset);
    if ((w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0)
        return false;

    // offset fits in 32 bits. On rv32, size_t is 32-bit and memory.size() < 2^32.
    // size is at most max_buffer_size (32-bit). new_size may need 33 bits in theory,
    // but EVM gas limits keep real memory under ~8MB, so 32-bit is safe in practice.
    // Use uint64_t for new_size to avoid any theoretical overflow.
    const auto new_size = static_cast<uint64_t>(w[0]) + size;
    if (new_size > memory.size())
    {
        gas_left = grow_memory(gas_left, memory, new_size);
        if (gas_left < 0) [[unlikely]]
            return false;
    }
    return true;
#else
    // TODO: This should be done in intx.
    // There is "branchless" variant of this using | instead of ||, but benchmarks difference
    // is within noise. This should be decided when moving the implementation to intx.
    if (((offset[3] | offset[2] | offset[1]) != 0) || (offset[0] > max_buffer_size))
        return false;

    const auto new_size = static_cast<uint64_t>(offset) + size;
    if (new_size > memory.size())
    {
        gas_left = grow_memory(gas_left, memory, new_size);
        if (gas_left < 0) [[unlikely]]
            return false;
    }

    return true;
#endif
}

#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST)
/// gas_left -= cost; false once that is negative. cost is a non-negative 16-bit value.
///
/// On rv32 the int64 subtract-and-test is 6 instructions. Subtract from the low word and test
/// its sign: 2 instructions. A borrow always leaves the low word negative (at least
/// 2^32 - 2^15). A non-negative low word therefore borrowed nothing and is the exact 64-bit
/// result, still non-negative. A negative one (a borrow, or a low word of 2^31 or more) takes
/// the full 64-bit path, which recovers the borrow from the new low word alone.
[[gnu::always_inline]] inline bool deduct_gas(int64_t& gas_left, uint32_t cost) noexcept
{
    const auto g = static_cast<uint64_t>(gas_left);
    auto lo = static_cast<uint32_t>(g) - cost;
    asm("" : "+r"(lo));  // Keep GCC from folding lo + cost below back into the old low word.
    if (static_cast<int32_t>(lo) >= 0) [[likely]]
    {
        gas_left = static_cast<int64_t>((g & 0xffffffff00000000) | lo);
        return true;
    }
    const auto borrow = static_cast<uint32_t>(lo + cost < cost);
    const auto hi = static_cast<uint32_t>(g >> 32) - borrow;
    gas_left = static_cast<int64_t>((uint64_t{hi} << 32) | lo);
    return gas_left >= 0;
}

/// check_memory() for a 32-byte access (MLOAD), which also gives the offset it checked.
///
/// The access lies inside the memory when the offset is below Memory::limit32(): one compare,
/// where the size test adds 32 to the offset and compares the 64-bit sum. Above the limit the
/// memory grows to the 64-bit end offset, as check_memory() does, which also takes the offsets
/// near 4 GiB that a 32-bit sum would wrap.
[[gnu::always_inline]] inline bool check_memory32(
    int64_t& gas_left, Memory& memory, const uint256& offset, size_t& at) noexcept
{
    const word32* const w = reinterpret_cast<const word32*>(&offset);
    if ((w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0)
        return false;

    const uint32_t w0 = w[0];
    if (w0 >= memory.limit32())
    {
        gas_left = grow_memory(gas_left, memory, uint64_t{w0} + 32);
        if (gas_left < 0) [[unlikely]]
            return false;
    }
    at = w0;
    return true;
}

/// check_memory32() for the 32 bytes of MSTORE. A store starting at or below the end of the memory
/// grows it by one word (85% of MSTORE's growths on mainnet blocks), which is made here rather
/// than in grow_memory(). From n to n + 1 words the cost is 3 + (n + 1)^2 / 512 - n^2 / 512
/// (floored divisions), that is 3 + (n^2 % 512 + 2n + 1) / 512, and n^2 % 512 is the low 9 bits
/// of the wrapped 32-bit square: exact at any size.
inline bool check_memory_for_mstore(
    int64_t& gas_left, Memory& memory, const uint256& offset, size_t& at) noexcept
{
    const word32* const w = reinterpret_cast<const word32*>(&offset);
    if ((w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0)
        return false;

    const uint32_t w0 = w[0];
    // Unlikely: GCC otherwise lays out the growth inline and the stores that do not grow the
    // memory (most of them) pay for the jump around it.
    if (w0 >= memory.limit32()) [[unlikely]]
    {
        // The store ends past the memory. A start at most at its end grows it by one word.
        const auto size = memory.size();
        if (w0 <= size && size + word_size <= memory.capacity())
        {
            const auto n = static_cast<uint32_t>(size >> 5);
            const auto cost = 3 + ((((n * n) & 511) + 2 * n + 1) >> 9);
            // A plain 64-bit subtraction: a deduct_gas()-style low-word update keeps gas_left in a
            // register pair across every MSTORE.
            if ((gas_left -= cost) < 0)
                return false;
            memory.grow_word_for_store(w0);
        }
        else
        {
            gas_left = grow_memory(gas_left, memory, uint64_t{w0} + 32);
            if (gas_left < 0) [[unlikely]]
                return false;
        }
    }
    at = w0;
    return true;
}
#endif

#if defined(ZISK)
/// rv64 port of the rv32 check_memory32() above.
[[gnu::always_inline]] inline bool check_memory32(
    int64_t& gas_left, Memory& memory, const uint256& offset, size_t& at) noexcept
{
    const uint64_t* const w = reinterpret_cast<const uint64_t*>(&offset);
    if ((w[3] | w[2] | w[1]) != 0) [[unlikely]]
        return false;

    const uint64_t w0 = w[0];
    if (w0 >= memory.limit32()) [[unlikely]]
    {
        if (w0 > max_buffer_size)
            return false;
        gas_left = grow_memory(gas_left, memory, w0 + 32);
        if (gas_left < 0) [[unlikely]]
            return false;
    }
    at = static_cast<size_t>(w0);
    return true;
}

/// rv64 port of the rv32 check_memory_for_mstore() above.
[[gnu::always_inline]] inline bool check_memory_for_mstore(
    int64_t& gas_left, Memory& memory, const uint256& offset, size_t& at) noexcept
{
    const uint64_t* const w = reinterpret_cast<const uint64_t*>(&offset);
    if ((w[3] | w[2] | w[1]) != 0) [[unlikely]]
        return false;

    const uint64_t w0 = w[0];
    if (w0 >= memory.limit32()) [[unlikely]]
    {
        if (w0 == 0x40 && memory.size() == 0) [[unlikely]]
        {
            // Solidity prologue: 3 words cost 9.
            if ((gas_left -= 9) < 0)
                return false;
            memory.grow_empty_for_store_at_64();
            at = 0x40;
            return true;
        }
        const auto size = memory.size();
        if (w0 <= size && size + word_size <= memory.capacity())
        {
            const auto n = size >> 5;
            const auto cost = 3 + static_cast<int64_t>((((n * n) & 511) + 2 * n + 1) >> 9);
            if ((gas_left -= cost) < 0)
                return false;
            memory.grow_word_for_store(static_cast<size_t>(w0));
        }
        else
        {
            // Only growing can pass the cap.
            if (w0 > max_buffer_size)
                return false;
            gas_left = grow_memory(gas_left, memory, w0 + 32);
            if (gas_left < 0) [[unlikely]]
                return false;
        }
    }
    at = static_cast<size_t>(w0);
    return true;
}
#endif

/// Check memory requirements for "copy" instructions.
inline bool check_memory(
    int64_t& gas_left, Memory& memory, const uint256& offset, const uint256& size) noexcept
{
    if (size == 0)  // Copy of size 0 is always valid (even if offset is huge).
        return true;

#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // On rv32im, use 32-bit word checks to avoid 64-bit OR decomposition overhead.
    const word32* const sw = reinterpret_cast<const word32*>(&size);
    if ((sw[1] | sw[2] | sw[3] | sw[4] | sw[5] | sw[6] | sw[7]) != 0)
        return false;
#else
    // This check has 3 same word checks with the check above.
    // However, compilers do decent although not perfect job unifying common instructions.
    // TODO: This should be done in intx.
    if (((size[3] | size[2] | size[1]) != 0) || (size[0] > max_buffer_size))
        return false;
#endif

    return check_memory(gas_left, memory, offset, static_cast<uint64_t>(size));
}

namespace instr::core
{

/// Low limb first: most values are nonzero.
inline bool is_zero_fast(const uint256& x) noexcept
{
    if (x[0] != 0) [[likely]]
        return false;
    return (x[1] | x[2] | x[3]) == 0;
}

/// High limb first: unequal usually differ high.
inline bool eq_fast(const uint256& a, const uint256& b) noexcept
{
    if (a[3] != b[3])
        return false;
    if (a[2] != b[2])
        return false;
    if (a[1] != b[1])
        return false;
    return a[0] == b[0];
}

/// The "core" instruction implementations.
///
/// These are minimal EVM instruction implementations which assume:
/// - the stack requirements (overflow, underflow) have already been checked,
/// - the "base" gas const has already been charged,
/// - the `stack` pointer points to the EVM stack top element.
/// Moreover, these implementations _do not_ inform about new stack height
/// after execution. The adjustment must be performed by the caller.
inline void noop(StackTop /*stack*/) noexcept {}
inline constexpr auto pop = noop;
inline constexpr auto jumpdest = noop;

template <evmc_status_code Status>
inline TermResult stop_impl(
    StackTop /*stack*/, int64_t gas_left, ExecutionState& /*state*/) noexcept
{
    return {Status, gas_left};
}
inline constexpr auto stop = stop_impl<EVMC_SUCCESS>;
inline constexpr auto invalid = stop_impl<EVMC_INVALID_INSTRUCTION>;

inline void add(StackTop stack) noexcept
{
#if defined(ZISK)
    zisk::add256(&stack[0][0], &stack[1][0], 0, &stack[1][0]);  // c may alias b.
#elif defined(AIRBENDER) && defined(__riscv)
    // CSR ADD: *x10 += *x11, result at *x10.
    // stack[0] = top, stack[1] = below. Result goes into stack[1] (new top after dispatch -1).
    register uintptr_t r10 asm("x10") = reinterpret_cast<uintptr_t>(&stack[1]);
    register uintptr_t r11 asm("x11") = reinterpret_cast<uintptr_t>(&stack[0]);
    register uint32_t r12 asm("x12") = 0x01;  // ADD
    asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");
#else
    stack.top() += stack.pop();
#endif
}

inline void mul(StackTop stack) noexcept
{
#if defined(ZISK)
    zisk::arith256(&stack[0][0], &stack[1][0], &zisk::kZero256[0], &stack[1][0],
        &stack[0][0]);  // dh into popped slot.
#elif defined(AIRBENDER) && defined(__riscv)
    // CSR MUL_LOW: *x10 = low256(*x10 * *x11), result at *x10.
    // EVM MUL is mod 2^256 = low word. x10 != x11 (adjacent stack slots).
    register uintptr_t r10 asm("x10") = reinterpret_cast<uintptr_t>(&stack[1]);
    register uintptr_t r11 asm("x11") = reinterpret_cast<uintptr_t>(&stack[0]);
    register uint32_t r12 asm("x12") = 0x08;  // MUL_LOW
    asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");
#else
    stack.top() *= stack.pop();
#endif
}

inline void sub(StackTop stack) noexcept
{
#if defined(AIRBENDER) && defined(__riscv)
    // EVM SUB: stack[1] = stack[0] - stack[1].
    // CSR SUB_AND_NEGATE (0x04): *x10 = *x11 - *x10 (reverse subtraction).
    // x10 = &stack[1], x11 = &stack[0] → stack[1] = stack[0] - stack[1].
    // Single CSR call vs previous SUB + MEMCOPY (saves 4 instructions).
    register uintptr_t r10 asm("x10") = reinterpret_cast<uintptr_t>(&stack[1]);
    register uintptr_t r11 asm("x11") = reinterpret_cast<uintptr_t>(&stack[0]);
    register uint32_t r12 asm("x12") = 0x04;  // SUB_AND_NEGATE
    asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");
#else
    stack[1] = stack[0] - stack[1];
#endif
}

#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST)
/// Leading zeros of a non-zero word. The call-free one on rv32, where libgcc's __clzsi2 is a call.
[[gnu::always_inline]] inline unsigned clz_nonzero(uint32_t x) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    return intx::internal::div32::clz_nonzero(x);
#else
    return static_cast<unsigned>(std::countl_zero(x));
#endif
}

/// Word I of x >> (32 * WS + bs), bs < 32, into q. Both shifts of the carried-in bits stay below
/// 32 (a shift by 32 is undefined), as in the PUSH1 SHR handlers.
template <unsigned WS, unsigned I>
[[gnu::always_inline]] inline void shr_word_to(
    word32* q, const word32* x, unsigned bs, unsigned rs) noexcept
{
    if constexpr (I + WS > 7)
        q[I] = 0;
    else if constexpr (I + WS == 7)
        q[I] = x[7] >> bs;
    else
        q[I] = (x[I + WS] >> bs) | ((x[I + WS + 1] << 1) << rs);
}

/// q = x >> (32 * WS + bs), bs < 32. q and x are different uint256 (the divisor's stack slot and
/// the dividend's), so every word of x is read before it can be overwritten.
template <unsigned WS>
[[gnu::always_inline]] inline void shr_words_to(word32* q, const word32* x, unsigned bs) noexcept
{
    const unsigned rs = 31 - bs;
    shr_word_to<WS, 0>(q, x, bs, rs);
    shr_word_to<WS, 1>(q, x, bs, rs);
    shr_word_to<WS, 2>(q, x, bs, rs);
    shr_word_to<WS, 3>(q, x, bs, rs);
    shr_word_to<WS, 4>(q, x, bs, rs);
    shr_word_to<WS, 5>(q, x, bs, rs);
    shr_word_to<WS, 6>(q, x, bs, rs);
    shr_word_to<WS, 7>(q, x, bs, rs);
}

/// v = x / v for a divisor whose top non-zero word is word T, with the OR of the words below it
/// in `low`. It is a power of two only if that word has a single bit and nothing is below it:
/// 2^224 + 1 has the single-bit top word 1.
template <unsigned T>
[[gnu::always_inline]] inline void div_top(
    const uint256& x, uint256& v, uint32_t top, uint32_t low) noexcept
{
    if (((top & (top - 1)) | low) == 0)
    {
        shr_words_to<T>(reinterpret_cast<word32*>(&v), reinterpret_cast<const word32*>(&x),
            31 - clz_nonzero(top));
        return;
    }
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // The quotient alone, written straight into the divisor's slot, for a divisor of T + 1 words.
    intx::internal::div32::udiv(x, v, v, T + 1);
#else
    v = x / v;
#endif
}

inline void div(StackTop stack) noexcept
{
    // Powers of two of any width become word shifts into the divisor's slot. The words the zero
    // test loads give the top non-zero word, and each branch below goes straight to its own case.
    uint256& v = stack[1];
    const uint256& x = stack[0];
    const word32* const vw = reinterpret_cast<const word32*>(&v);
    const uint32_t w0 = vw[0], w1 = vw[1], w2 = vw[2], w3 = vw[3];
    const uint32_t w4 = vw[4], w5 = vw[5], w6 = vw[6], w7 = vw[7];
    if ((w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) == 0) [[unlikely]]
    {
        v = 0;
        return;
    }
    if (w7 != 0)
        div_top<7>(x, v, w7, w0 | w1 | w2 | w3 | w4 | w5 | w6);
    else if (w6 != 0)
        div_top<6>(x, v, w6, w0 | w1 | w2 | w3 | w4 | w5);
    else if (w5 != 0)
        div_top<5>(x, v, w5, w0 | w1 | w2 | w3 | w4);
    else if (w4 != 0)
        div_top<4>(x, v, w4, w0 | w1 | w2 | w3);
    else if (w3 != 0)
        div_top<3>(x, v, w3, w0 | w1 | w2);
    else if (w2 != 0)
        div_top<2>(x, v, w2, w0 | w1);
    else if (w1 != 0)
        div_top<1>(x, v, w1, w0);
    else
        div_top<0>(x, v, w0, 0);
}
#elif defined(ZISK)
inline void div(StackTop stack) noexcept
{
    auto& v = stack[1];
    if (is_zero_fast(v)) [[unlikely]]
    {
        v = 0;
        return;
    }
    // Pow2 shift beats the hint fcall.
    if ((v[3] | v[2] | v[1]) == 0)
    {
        const auto d = v[0];
        if ((d & (d - 1)) == 0)
        {
            const auto shift = static_cast<unsigned>(__builtin_ctzll(d));
            v = stack[0] >> shift;
            return;
        }
    }
    if (const int bit = pow2_bit(v); bit > 0)
    {
        v = stack[0] >> bit;
        return;
    }
    // Fcall hint, verified guest-side (H1).
    v = zisk::udivrem(stack[0], v).quot;
}
#else
inline void div(StackTop stack) noexcept
{
    auto& v = stack[1];
    if (v == 0) [[unlikely]]
    {
        v = 0;
        return;
    }
    // Fast path: if divisor fits in a single 64-bit word (top 3 words are zero),
    // we can avoid the expensive multi-word Knuth division.
    if ((v[3] | v[2] | v[1]) == 0)
    {
        const auto d = v[0];
        // Power-of-2 fast path: shift instead of divide.
        if ((d & (d - 1)) == 0)
        {
            const auto shift = static_cast<unsigned>(__builtin_ctzll(d));
            v = stack[0] >> shift;
            return;
        }
        v = stack[0] / v;
    }
    else
    {
        v = stack[0] / v;
    }
}
#endif

#if defined(ZISK)
inline void sdiv(StackTop stack) noexcept
{
    auto& v = stack[1];
    v = zisk::sdivrem256(stack[0], v).quot;
}
#else
inline void sdiv(StackTop stack) noexcept
{
    auto& v = stack[1];
    v = v != 0 ? intx::sdivrem(stack[0], v).quot : 0;
}
#endif

inline void mod(StackTop stack) noexcept
{
    auto& v = stack[1];
    if (v == 0) [[unlikely]]
    {
        v = 0;
        return;
    }
    // Fast path: power-of-2 modulus uses bitwise AND.
    if ((v[3] | v[2] | v[1]) == 0)
    {
        const auto d = v[0];
        if ((d & (d - 1)) == 0)
        {
            v = stack[0];
            v[0] &= (d - 1);
            v[1] = 0;
            v[2] = 0;
            v[3] = 0;
            return;
        }
    }
#if defined(ZISK)
    // Constrained precompile; no hint verification needed.
    v = zisk::umod256(stack[0], v);
#elif defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // The remainder alone, written straight into the divisor's slot.
    intx::internal::div32::urem(stack[0], v, v);
#else
    v = stack[0] % v;
#endif
}

#if defined(ZISK)
inline void smod(StackTop stack) noexcept
{
    auto& v = stack[1];
    v = zisk::sdivrem256(stack[0], v).rem;
}
#else
inline void smod(StackTop stack) noexcept
{
    auto& v = stack[1];
    v = v != 0 ? intx::sdivrem(stack[0], v).rem : 0;
}
#endif

#if ((defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || \
        defined(EVMONE_RV32_DISPATCH_TEST)) && \
    !(defined(SP1TURBO) || defined(SP1))
/// a < b on 8 words, most significant first: usually decided by the top word.
[[gnu::always_inline]] inline bool lt8(const word32* a, const word32* b) noexcept
{
#pragma GCC unroll 8
    for (int i = 7; i > 0; --i)
        if (a[i] != b[i])
            return a[i] < b[i];
    return a[0] < b[0];
}

/// Sets m = (x + y) % m, in m's slot, when x < m and y < m (which also excludes m == 0);
/// otherwise returns false with m untouched. The 64-bit carry emulation of intx::addmod costs
/// about twice as much on rv32. Kept out of line so that its temporaries stay out of the
/// registers of the interpreter loop.
[[gnu::noinline]] inline bool addmod_reduced(
    word32* m, const word32* x, const word32* y) noexcept
{
    if (!lt8(x, m) || !lt8(y, m))
        return false;

    // x + y < 2m, so one subtraction of m reduces it, when the sum reached 2^256 or m.
    // The sum stays in registers: m is read in full before its slot is written.
    uint32_t s[8];
    s[0] = x[0] + y[0];
    uint32_t carry = s[0] < x[0];
#pragma GCC unroll 8
    for (int i = 1; i < 8; ++i)
    {
        const uint32_t t = x[i] + y[i];
        const uint32_t c1 = t < x[i];
        s[i] = t + carry;
        carry = c1 | (s[i] < t);
    }

    if (carry || !lt8(s, m))
    {
        uint32_t borrow = 0;
#pragma GCC unroll 8
        for (int i = 0; i < 8; ++i)
        {
            const uint32_t mi = m[i];
            const uint32_t d = s[i] - mi;
            const uint32_t b1 = s[i] < mi;
            m[i] = d - borrow;
            borrow = b1 | (d < borrow);
        }
    }
    else
    {
#pragma GCC unroll 8
        for (int i = 0; i < 8; ++i)
            m[i] = s[i];
    }
    return true;
}
#endif

inline void addmod(StackTop stack) noexcept
{
    auto& x = stack.pop();
    auto& y = stack.pop();
    auto& m = stack.top();

#if ((defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || \
        defined(EVMONE_RV32_DISPATCH_TEST)) && \
    !(defined(SP1TURBO) || defined(SP1))
    if (addmod_reduced(
            reinterpret_cast<word32*>(&m), reinterpret_cast<const word32*>(&x),
            reinterpret_cast<const word32*>(&y)))
        return;
#endif

    if (m == 0) [[unlikely]]
    {
        m = 0;
        return;
    }

#if defined(SP1TURBO) || defined(SP1)
    auto [sum, carry] = intx::addc(x, y);
    x = m;
    m = sum;
    y = 1;
    sp1::mulmod(m, std::span<const uint256, 2>{&y, 2});

    if (carry)
    {
        auto s = m;
        m = uint256{1} << 128;
        y = m;
        sp1::mulmod(m, std::span<const uint256, 2>{&y, 2});
        m += s;
        if (m >= x)  // TODO: untested.
            m -= x;
    }
#elif defined(ZISK)
    m = zisk::addmod256(x, y, m);
#else
    m = intx::addmod(x, y, m);
#endif
}

inline void mulmod(StackTop stack) noexcept
{
    auto& x = stack[0];
    const auto& y = stack[1];
    auto& m = stack[2];

#if defined(ZISK)
    if (is_zero_fast(m)) [[unlikely]]
#else
    if (m == 0) [[unlikely]]
#endif
    {
        m = 0;
        return;
    }

#if defined(SP1TURBO) || defined(SP1)
    // SP1 syscall expects &x and &(y || m).
    // Because the EVM stack grows downwards, we start with m, y, x.
    // So swap to get x, y, m.
    std::swap(x, m);
    // The result will be in the &m position (now containing x) as expected by EVM.
    sp1::mulmod(m, std::span<const uint256, 2>{&y, 2});
#elif defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // The 512-bit product straight from MUL_LOW and MUL_HIGH, which overwrite their first operand:
    // two copies of x, multiplied by y in its stack slot. Then only its remainder, into m's slot,
    // in closed form for the sparse moduli that programs reduce by.
    alignas(32) intx::uint512 p{intx::uint512::uninit_tag{}};
    word32* const pw = reinterpret_cast<word32*>(&p);
    const word32* const xw = reinterpret_cast<const word32*>(&x);
    for (size_t i = 0; i < 8; ++i)
        pw[i] = pw[i + 8] = xw[i];
    register uintptr_t r10 asm("x10") = reinterpret_cast<uintptr_t>(&pw[0]);
    register uintptr_t r11 asm("x11") = reinterpret_cast<uintptr_t>(&y);
    register uint32_t r12 asm("x12") = 0x08;  // MUL_LOW
    asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");
    r10 = reinterpret_cast<uintptr_t>(&pw[8]);
    r12 = 0x10;  // MUL_HIGH
    asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");
    intx::internal::div32::mulmod_reduce(p, m);
#elif defined(ZISK)
    m = zisk::mulmod256(x, y, m);
#else
    m = intx::mulmod(x, y, m);
#endif
}

#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST)
/// The bit width of @p x from its count of significant bytes @p n (that of the gas charge): 8 bits
/// for each byte below the top one, whose own width is 8 less its leading zeros. intx::bit_width()
/// counts leading zeros on a 64-bit word, a call to libgcc's __clzdi2 on rv32 around which the
/// caller spills its live registers. A uint256 is little-endian, so its byte k is byte k of the
/// object, and a char read is no alias of the words.
[[gnu::always_inline]] inline unsigned bit_width_by_bytes(const uint256& x, unsigned n) noexcept
{
    if (n == 0)
        return 0;
    const auto top = reinterpret_cast<const uint8_t*>(&x)[n - 1];
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    return 8 * n - intx::internal::div32::clz_byte_table[top];
#else
    return 8 * n - static_cast<unsigned>(std::countl_zero(top));
#endif
}
#endif

/// Out of line, as before the word-store paths: inlined into the op wrapper and the interpreter
/// loop it would change their size and layout for a rare instruction.
[[gnu::noinline]] inline Result exp(
    StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    const auto& base = stack.pop();
    auto& exponent = stack.top();

    const auto exponent_significant_bytes =
        static_cast<int>(intx::count_significant_bytes(exponent));
    const auto exponent_cost = state.rev >= EVMC_SPURIOUS_DRAGON ? 50 : 10;
    const auto additional_cost = exponent_significant_bytes * exponent_cost;
    if ((gas_left -= additional_cost) < 0)
        return {EVMC_OUT_OF_GAS, gas_left};

#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST)
    // The result is written as words into the exponent's stack slot; the base is read as words.
    word32* const ew = reinterpret_cast<word32*>(&exponent);
    const word32* const bwd = reinterpret_cast<const word32*>(&base);

    // exponent == 0 => result = 1 (also 0^0), with no loop setup.
    if (exponent_significant_bytes == 0)
    {
        for (int i = 1; i < 8; ++i)
            ew[i] = 0;
        ew[0] = 1;
        return {EVMC_SUCCESS, gas_left};
    }

    // Power-of-two base 2^j with j < 32 (2, 256, 2^16, ...): (2^j)^e mod 2^256 is 2^(j*e) if
    // j*e < 256, else 0, and base 1 (j == 0) gives 1 for every exponent. That is a few word stores
    // instead of the square-and-multiply loop. Other bases take the loop below.
    const uint32_t b0 = bwd[0];
    if ((bwd[1] | bwd[2] | bwd[3] | bwd[4] | bwd[5] | bwd[6] | bwd[7]) == 0 && b0 != 0 &&
        (b0 & (b0 - 1)) == 0)
    {
        // j = log2(b0) by de Bruijn multiplication: __builtin_ctz is a libgcc call on rv32im.
        static constexpr uint8_t debruijn_log2[32] = {0, 1, 28, 2, 29, 14, 24, 3, 30, 22, 20, 15,
            25, 17, 4, 8, 31, 27, 13, 23, 21, 19, 16, 7, 26, 12, 18, 6, 11, 5, 10, 9};
        const uint32_t j = debruijn_log2[(b0 * 0x077CB531u) >> 27];
        // A one-byte exponent keeps j*e below 2^13; a longer one is at least 256 and j >= 1 gives 0
        // (the product may wrap 32 bits, so it is not computed). Base 1 is tested first: 1^e = 1.
        const uint32_t s = (j == 0) ? 0 : (exponent_significant_bytes == 1 ? j * ew[0] : 256);
        for (int i = 0; i < 8; ++i)
            ew[i] = 0;
        if (s < 256)
            ew[s >> 5] = uint32_t{1} << (s & 31);
        return {EVMC_SUCCESS, gas_left};
    }
#endif

#if defined(ZISK)
    // (2^j)^e is a shift, or 0.
    if (const int j = pow2_bit(base); j >= 0)
    {
        uint64_t s = 256;
        if (j == 0)
            s = 0;
        else if ((exponent[3] | exponent[2] | exponent[1]) == 0 && exponent[0] < 256)
            s = static_cast<uint64_t>(j) * exponent[0];
        exponent = 0;
        if (s < 256)
            exponent[s >> 6] = uint64_t{1} << (s & 63);
        return {EVMC_SUCCESS, gas_left};
    }

    if ((exponent[3] | exponent[2] | exponent[1] | exponent[0]) == 0) [[unlikely]]
    {
        exponent = 1;  // Also 0^0.
        return {EVMC_SUCCESS, gas_left};
    }

    // Left-to-right square-and-multiply.
    const auto bw = static_cast<unsigned>(intx::bit_width(exponent));
    alignas(32) uint256 result = base;
    alignas(32) uint256 dh;
    for (unsigned i = bw - 1; i > 0; --i)
    {
        zisk::arith256(&result[0], &result[0], &zisk::kZero256[0], &result[0], &dh[0]);
        if ((exponent[(i - 1) >> 6] >> ((i - 1) & 63)) & 1)
            zisk::arith256(&result[0], &base[0], &zisk::kZero256[0], &result[0], &dh[0]);
    }
    exponent = result;
    return {EVMC_SUCCESS, gas_left};
#elif defined(AIRBENDER) && defined(__riscv)
    // CSR-accelerated binary exponentiation.
    // We keep result and tmp as fixed aligned buffers and use CSR MUL_LOW + MEMCOPY
    // to avoid the per-multiply copy overhead of intx::operator*.
    // Each square: 1 MEMCOPY + 1 MUL_LOW (vs 4 memcpy + 1 MUL_LOW in generic path).
    // Each multiply-by-base: 1 MUL_LOW (vs 3 memcpy + 1 MUL_LOW in generic path).

#if __riscv_xlen != 32
    // Handle base == 2 fast path (shift, no CSR benefit). On rv32 the path above covers it.
    if (base == 2)
    {
        exponent = uint256{1} << exponent;
        return {EVMC_SUCCESS, gas_left};
    }
#endif

    // Copy exponent before overwriting with result.
    alignas(32) uint256 exp_copy = exponent;
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    const unsigned bw =
        bit_width_by_bytes(exp_copy, static_cast<unsigned>(exponent_significant_bytes));
#else
    const auto bw = intx::bit_width(exp_copy);
#endif

    if (bw == 0)
    {
        // exponent == 0 => result = 1.
        exponent = 1;
        return {EVMC_SUCCESS, gas_left};
    }

    // result lives at &exponent (stack top), starts as 1.
    // base_buf holds the base for multiply steps.
    alignas(32) uint256 base_buf = base;
    // Use uninitialized buffer for tmp: MEMCOPY overwrites before any read.
    alignas(32) char tmp_raw_exp_[sizeof(uint256)];
    auto& tmp = *reinterpret_cast<uint256*>(tmp_raw_exp_);

    // Initialize result = 1 at &exponent.
    exponent = 1;

    register uintptr_t r10 asm("x10");
    register uintptr_t r11 asm("x11");
    register uint32_t r12 asm("x12");

    for (size_t i = bw; i > 0; --i)
    {
        // Square: result = result * result.
        // Step 1: MEMCOPY tmp = result.
        r10 = reinterpret_cast<uintptr_t>(&tmp);
        r11 = reinterpret_cast<uintptr_t>(&exponent);
        r12 = 0x80;  // MEMCOPY
        asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");

        // Step 2: MUL_LOW result = result * tmp.
        r10 = reinterpret_cast<uintptr_t>(&exponent);
        r11 = reinterpret_cast<uintptr_t>(&tmp);
        r12 = 0x08;  // MUL_LOW
        asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");

        // Conditional multiply by base.
        if (intx::bit_test(exp_copy, i - 1))
        {
            // MUL_LOW result = result * base_buf.
            r10 = reinterpret_cast<uintptr_t>(&exponent);
            r11 = reinterpret_cast<uintptr_t>(&base_buf);
            r12 = 0x08;  // MUL_LOW
            asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");
        }
    }
#else
    exponent = intx::exp(base, exponent);
#endif
    return {EVMC_SUCCESS, gas_left};
}

#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST)
/// SIGNEXTEND of x from byte e < 31 (counted from the least significant), in place on 32-bit
/// words. The sign byte is in word e / 4: shifting it up to the top of the word and back down
/// arithmetically extends it through the word, and the words above take its sign. The 64-bit word
/// code needs 64-bit shifts, which take 8-9 instructions each on rv32.
[[gnu::always_inline]] inline void signextend_words(word32* x, unsigned e) noexcept
{
    const unsigned wi = e / 4;
    const unsigned sh = 24 - 8 * (e % 4);
    const int32_t w = static_cast<int32_t>(x[wi] << sh) >> sh;
    x[wi] = static_cast<uint32_t>(w);
    const uint32_t sign = static_cast<uint32_t>(w >> 31);
    switch (wi)  // Every word above wi, up to word 7.
    {
    case 0:
        x[1] = sign;
        [[fallthrough]];
    case 1:
        x[2] = sign;
        [[fallthrough]];
    case 2:
        x[3] = sign;
        [[fallthrough]];
    case 3:
        x[4] = sign;
        [[fallthrough]];
    case 4:
        x[5] = sign;
        [[fallthrough]];
    case 5:
        x[6] = sign;
        [[fallthrough]];
    case 6:
        x[7] = sign;
        break;
    default:  // wi == 7: the sign word is the top one.
        break;
    }
}
#endif

inline void signextend(StackTop stack) noexcept
{
    const auto& ext = stack.pop();
    auto& x = stack.top();

#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST)
    // On rv32im, check ext < 31 using 32-bit words to avoid constructing uint256{31}.
    const word32* const ew = reinterpret_cast<const word32*>(&ext);
    if ((ew[1] | ew[2] | ew[3] | ew[4] | ew[5] | ew[6] | ew[7]) == 0 && ew[0] < 31)
        signextend_words(reinterpret_cast<word32*>(&x), ew[0]);
#else
    if (ext < 31)  // For 31 we also don't need to do anything.
    {
        const auto e = ext[0];  // uint256 -> uint64.
        const auto sign_word_index =
            static_cast<size_t>(e / sizeof(e));      // Index of the word with the sign bit.
        const auto sign_byte_index = e % sizeof(e);  // Index of the sign byte in the sign word.
        auto& sign_word = x[sign_word_index];

        const auto sign_byte_offset = sign_byte_index * 8;
        const auto sign_byte = sign_word >> sign_byte_offset;  // Move sign byte to position 0.

        // Sign-extend the "sign" byte and move it to the right position. Value bits are zeros.
        const auto sext_byte = static_cast<uint64_t>(int64_t{static_cast<int8_t>(sign_byte)});
        const auto sext = sext_byte << sign_byte_offset;

        const auto sign_mask = ~uint64_t{0} << sign_byte_offset;
        const auto value = sign_word & ~sign_mask;  // Reset extended bytes.
        sign_word = sext | value;                   // Combine the result word.

        // Produce bits (all zeros or ones) for extended words. This is done by SAR of
        // the sign-extended byte. Shift by any value 7-63 would work.
        const auto sign_ex = static_cast<uint64_t>(static_cast<int64_t>(sext_byte) >> 8);

        for (size_t i = 3; i > sign_word_index; --i)
            x[i] = sign_ex;  // Clear extended words.
    }
#endif
}

inline void lt(StackTop stack) noexcept
{
#if defined(AIRBENDER) && defined(__riscv)
    // LT: is old_top < new_top?
    // CSR SUB(&old_top, &new_top) → borrow = (old_top < new_top).
    // old_top is the popped slot (scratch OK). Result → new_top (stack[0] after pop).
    auto& x = stack.pop();  // non-const: we allow CSR to modify the popped slot.
    register uintptr_t r10 asm("x10") = reinterpret_cast<uintptr_t>(&x);
    register uintptr_t r11 asm("x11") = reinterpret_cast<uintptr_t>(&stack[0]);
    register uint32_t r12 asm("x12") = 0x02;  // SUB
    asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");
    stack[0] = uint64_t{r12 != 0};  // borrow != 0 means x < stack[0]
#else
    const auto& x = stack.pop();
    stack[0] = uint64_t{x < stack[0]};
#endif
}

inline void gt(StackTop stack) noexcept
{
#if defined(AIRBENDER) && defined(__riscv)
    // GT: is new_top < old_top?  (arguments swapped in EVM spec)
    // CSR SUB(&new_top, &old_top) → borrow = (new_top < old_top).
    // The popped slot (old_top) is preserved as x11. new_top (stack[0]) is clobbered then overwritten.
    auto& x = stack.pop();
    register uintptr_t r10 asm("x10") = reinterpret_cast<uintptr_t>(&stack[0]);
    register uintptr_t r11 asm("x11") = reinterpret_cast<uintptr_t>(&x);
    register uint32_t r12 asm("x12") = 0x02;  // SUB
    asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");
    stack[0] = uint64_t{r12 != 0};  // borrow != 0 means stack[0] < x
#else
    const auto& x = stack.pop();
    stack[0] = uint64_t{stack[0] < x};  // Arguments are swapped and < is used.
#endif
}

inline void slt(StackTop stack) noexcept
{
    const auto& x = stack.pop();
    stack[0] = uint64_t{slt(x, stack[0])};
}

inline void sgt(StackTop stack) noexcept
{
    const auto& x = stack.pop();
    stack[0] = uint64_t{slt(stack[0], x)};  // Arguments are swapped and SLT is used.
}

inline void eq(StackTop stack) noexcept
{
#if defined(AIRBENDER) && defined(__riscv)
    // Stack items are 32-byte aligned — use BigInt CSR EQ directly, no copies.
    register uintptr_t r10 asm("x10") = reinterpret_cast<uintptr_t>(&stack[0]);
    register uintptr_t r11 asm("x11") = reinterpret_cast<uintptr_t>(&stack[1]);
    register uint32_t r12 asm("x12") = 0x20;  // EQ
    asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");
    stack[1] = uint64_t{r12 != 0};
#elif defined(ZISK)
    stack[1] = uint64_t{eq_fast(stack[0], stack[1])};
#else
    stack[1] = uint64_t{stack[0] == stack[1]};
#endif
}

inline void iszero(StackTop stack) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // On rv32im, use 32-bit word checks with early exit for the common case.
    // Most EVM values tested for zero (booleans, counters, addresses) have non-zero
    // low bits, so checking the low 32-bit word first avoids loading all 8 words.
    auto& x = stack.top();
    const word32* const w = reinterpret_cast<const word32*>(&x);
    // Fast path: if any of the low 2 words (first uint64_t) are non-zero,
    // value is not zero → result is 0.
    if ((w[0] | w[1]) != 0)
    {
        x = 0;
        return;
    }
    // Slow path: low 64 bits are zero, check remaining.
    const uint32_t upper = w[2] | w[3] | w[4] | w[5] | w[6] | w[7];
    x = uint64_t{upper == 0};
#elif defined(ZISK)
    auto& x = stack.top();
    x = uint64_t{is_zero_fast(x)};
#else
    // Direct word check avoids constructing a uint256{0} for comparison.
    auto& x = stack.top();
    x = uint64_t{(x[0] | x[1] | x[2] | x[3]) == 0};
#endif
}

inline void and_(StackTop stack) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // In-place 32-bit word ops: 32 insns vs ~48 for temp+copy via operator&=.
    auto& y = stack.pop();
    word32* const xw = reinterpret_cast<word32*>(&stack.top());
    const word32* const yw = reinterpret_cast<const word32*>(&y);
    xw[0] &= yw[0]; xw[1] &= yw[1]; xw[2] &= yw[2]; xw[3] &= yw[3];
    xw[4] &= yw[4]; xw[5] &= yw[5]; xw[6] &= yw[6]; xw[7] &= yw[7];
#else
    stack.top() &= stack.pop();
#endif
}

inline void or_(StackTop stack) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    auto& y = stack.pop();
    word32* const xw = reinterpret_cast<word32*>(&stack.top());
    const word32* const yw = reinterpret_cast<const word32*>(&y);
    xw[0] |= yw[0]; xw[1] |= yw[1]; xw[2] |= yw[2]; xw[3] |= yw[3];
    xw[4] |= yw[4]; xw[5] |= yw[5]; xw[6] |= yw[6]; xw[7] |= yw[7];
#else
    stack.top() |= stack.pop();
#endif
}

inline void xor_(StackTop stack) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    auto& y = stack.pop();
    word32* const xw = reinterpret_cast<word32*>(&stack.top());
    const word32* const yw = reinterpret_cast<const word32*>(&y);
    xw[0] ^= yw[0]; xw[1] ^= yw[1]; xw[2] ^= yw[2]; xw[3] ^= yw[3];
    xw[4] ^= yw[4]; xw[5] ^= yw[5]; xw[6] ^= yw[6]; xw[7] ^= yw[7];
#else
    stack.top() ^= stack.pop();
#endif
}

inline void not_(StackTop stack) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // In-place inversion: 24 insns vs ~32 for operator~ + assign.
    word32* const w = reinterpret_cast<word32*>(&stack.top());
    w[0] = ~w[0]; w[1] = ~w[1]; w[2] = ~w[2]; w[3] = ~w[3];
    w[4] = ~w[4]; w[5] = ~w[5]; w[6] = ~w[6]; w[7] = ~w[7];
#else
    stack.top() = ~stack.top();
#endif
}

inline void byte(StackTop stack) noexcept
{
    const auto& n = stack.pop();
    auto& x = stack.top();

#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // On rv32im, check if n < 32 using 32-bit words to avoid constructing uint256{32}.
    // n < 32 iff upper words are all zero and low word < 32.
    const word32* const nw = reinterpret_cast<const word32*>(&n);
    const bool n_valid =
        (nw[1] | nw[2] | nw[3] | nw[4] | nw[5] | nw[6] | nw[7]) == 0 && nw[0] < 32;
#else
    const bool n_valid = n < 32;
#endif
    const uint64_t byte_mask = (n_valid ? 0xff : 0);

    const auto index = 31 - static_cast<unsigned>(n[0] % 32);
    const auto word = x[index / 8];
    const auto byte_index = index % 8;
    const auto byte = (word >> (byte_index * 8)) & byte_mask;
    x = byte;
}

inline void shl(StackTop stack) noexcept
{
    stack.top() <<= stack.pop();
}

inline void shr(StackTop stack) noexcept
{
    stack.top() >>= stack.pop();
}

inline void sar(StackTop stack) noexcept
{
    const auto& y = stack.pop();
    auto& x = stack.top();

    const bool is_neg = static_cast<int64_t>(x[3]) < 0;  // Inspect the top bit (words are LE).
    const auto sign_mask = is_neg ? ~uint256{} : uint256{};

    const auto mask_shift = (y < 256) ? (256 - y[0]) : 0;
    x = (x >> y) | (sign_mask << mask_shift);
}

inline void clz(StackTop stack) noexcept
{
    stack.top() = clz(stack.top());
}

#if defined(EVMONE_WORD_LAYOUT) || defined(ZISK)
namespace keccak_memo
{
/// The longest input memoized: one Keccak block less the padding byte, a single permutation.
inline constexpr size_t MAX_SIZE = 135;

#if defined(ZISK)
using word_t = uint64_t;
inline constexpr word_t MULT = 0x9E3779B97F4A7C15;
// 8192 slots: subset-measured over 4096.
inline constexpr unsigned BITS = 13;
#else
using word_t = uint32_t;
inline constexpr word_t MULT = 0x9E3779B1u;
/// Index bits: 2048 slots on the guest (352 KiB of .bss, which Airbender RAM starts zeroed); a few
/// on the host, whose tests run VMs on several threads and should see evictions.
#if defined(AIRBENDER)
inline constexpr unsigned BITS = 11;
#else
inline constexpr unsigned BITS = 3;
#endif
#endif

inline constexpr size_t VALUE_WORDS = 256 / (8 * sizeof(word_t));
inline constexpr size_t KEY_WORDS = (MAX_SIZE + sizeof(word_t) - 1) / sizeof(word_t);

/// An input of 1..MAX_SIZE bytes and the number KECCAK256 pushes for it.
struct Slot
{
    word_t size;  ///< The input size; 0 while the slot is empty (an empty input is never kept).
    word_t value[VALUE_WORDS];  ///< The words of the result as a uint256.
    word_t key[KEY_WORDS];  ///< The input words, the bytes past its end zero.
};

#ifdef ZISK
static_assert(sizeof(Slot) == 176);  // u64 words: 8 + 32 + 17*8
#endif

[[nodiscard]] inline Slot* table() noexcept
{
#if defined(AIRBENDER) || defined(ZISK)
    static Slot slots[size_t{1} << BITS];
#else
    thread_local Slot slots[size_t{1} << BITS];
#endif
    return slots;
}

template <typename W>
[[nodiscard]] inline size_t index_of(const W* w, size_t n, W tail, W s) noexcept
{
#ifdef ZISK
    // xor fold; full compare decides hits
    W h = s;
    for (size_t i = 0; i + 1 < n; ++i)
        h ^= w[i];
    h = (h ^ tail) * MULT;
#else
    W h = s;
    for (size_t i = 0; i + 1 < n; ++i)
        h = (h ^ w[i]) * MULT;
    h = (h ^ tail) * MULT;
#endif
    return static_cast<size_t>(h >> (8 * sizeof(W) - BITS));
}

template <typename W>
[[nodiscard]] inline bool matches(const Slot& slot, const W* w, size_t n, W tail, W s) noexcept
{
    if (slot.size == s) [[likely]]
    {
        for (size_t i = 0; i + 1 < n; ++i)
            if (slot.key[i] != w[i]) [[unlikely]]
                return false;
        return slot.key[n - 1] == tail;
    }
    return false;
}

template <typename W>
inline void copy_value(const Slot& slot, W* out) noexcept
{
    for (size_t j = 0; j < VALUE_WORDS; ++j)
        out[j] = slot.value[j];
}

/// Hit: null. Miss: the slot to fill.
template <typename W>
[[nodiscard]] inline Slot* lookup_or_reserve(const W* w, size_t n, W tail, W s, W* out) noexcept
{
    Slot& slot = table()[index_of(w, n, tail, s)];
    if (matches(slot, w, n, tail, s))
    {
        copy_value(slot, out);
        return nullptr;
    }
    return &slot;
}

template <typename W>
inline void fill(Slot& slot, const W* w, size_t n, W tail, W s, const W* value) noexcept
{
    slot.size = s;
    for (size_t i = 0; i + 1 < n; ++i)
        slot.key[i] = w[i];
    slot.key[n - 1] = tail;
    for (size_t j = 0; j < VALUE_WORDS; ++j)
        slot.value[j] = value[j];
}

#if defined(ZISK)
// Memoized KECCAK256 of 1..135 aligned bytes.
[[gnu::noinline]] inline void refill64(uint256& out, const uint8_t* p, Slot& slot) noexcept
{
    const auto w = reinterpret_cast<const word_t*>(p);
    const auto x = intx::be::load<uint256>(ethash::keccak256(p, 64));
    out = x;
    slot.size = 64;
    for (int i = 0; i < 8; ++i)
        slot.key[i] = w[i];
    for (int j = 0; j < 4; ++j)
        slot.value[j] = x[j];
}

[[gnu::noinline]] inline void refill(uint256& out, const uint8_t* p, Slot& slot, size_t s) noexcept
{
    const auto w = reinterpret_cast<const word_t*>(p);
    const auto x = intx::be::load<uint256>(ethash::keccak256(p, s));
    out = x;
    const size_t n = (s + 7) / 8;
    const unsigned tail_bits = unsigned{s & 7} * 8;
    const word_t tail = w[n - 1] & (tail_bits != 0 ? (word_t{1} << tail_bits) - 1 : ~word_t{0});
    fill<word_t>(slot, w, n, tail, word_t{s}, reinterpret_cast<const word_t*>(&out));
}

[[gnu::always_inline]] inline void hash(uint256& out, const uint8_t* p, size_t s) noexcept
{
    p = static_cast<const uint8_t*>(__builtin_assume_aligned(p, 8));
    const auto w = reinterpret_cast<const word_t*>(p);
    const auto o = reinterpret_cast<word_t*>(&out);
    if (s == 64) [[likely]]
    {
        word_t h = 64;
        for (int i = 0; i < 8; ++i)
            h ^= w[i];
        h *= MULT;
        auto& slot = table()[h >> (8 * sizeof(word_t) - BITS)];
        if (slot.size == 64 && slot.key[0] == w[0] && slot.key[1] == w[1] && slot.key[2] == w[2] &&
            slot.key[3] == w[3] && slot.key[4] == w[4] && slot.key[5] == w[5] &&
            slot.key[6] == w[6] && slot.key[7] == w[7]) [[likely]]
        {
            for (int j = 0; j < 4; ++j)
                out[j] = slot.value[j];
            return;
        }
        refill64(out, p, slot);
        return;
    }

    const size_t n = (s + 7) / 8;
    const unsigned tail_bits = unsigned{s & 7} * 8;
    const word_t tail = w[n - 1] & (tail_bits != 0 ? (word_t{1} << tail_bits) - 1 : ~word_t{0});
    if (Slot* const miss = lookup_or_reserve<word_t>(w, n, tail, word_t{s}, o)) [[unlikely]]
        refill(out, p, *miss, s);
}
#endif
}  // namespace keccak_memo
#endif

#ifdef EVMONE_WORD_LAYOUT
static_assert(sizeof(keccak_memo::Slot) == 4 + 32 + 136);

/// Stores the hash of the n bytes at the W pointer p, which the hash reads as bytes, in x. Out of
/// line, to keep both conversions out of the interpreter loop.
///
/// Inputs of one block are memoized: the aligned 64-byte ones go to the memo of
/// ethash_keccak256_64_be() before they get here, the rest (keccak(a . b) of two addresses,
/// CREATE2 addresses a router derives, ABI-encoded structs, misaligned mapping slots) repeat as
/// much, 63% of the KECCAK256 hashes of a mainnet block. A hit compares the whole input.
[[gnu::noinline]] inline void keccak256_w(uint256& x, const uint8_t* p, size_t n) noexcept
{
    // The scratch copy is word-aligned and holds whole words; the bytes after the input in its
    // last word are not the input's and are masked off.
    uint8_t* const b = wl::scratch(wl::round_up4(n));
    wl::copy_w2b(b, p, n);
    const wl::word_t* const w = reinterpret_cast<const wl::word_t*>(b);
    keccak_memo::Slot* slot = nullptr;
    size_t last = 0;  // The index of the last input word.
    uint32_t last_word = 0;
    if (n - 1 < keccak_memo::MAX_SIZE)
    {
        last = (n - 1) / 4;
        const auto tail_bits = static_cast<unsigned>(n & 3) * 8;
        last_word = w[last] & (tail_bits != 0 ? (uint32_t{1} << tail_bits) - 1 : ~uint32_t{0});
        slot = keccak_memo::lookup_or_reserve<wl::word_t>(
            w, last + 1, last_word, static_cast<wl::word_t>(n), reinterpret_cast<wl::word_t*>(&x));
        if (slot == nullptr)
            return;
    }

    const auto hash = ethash::keccak256(b, n);
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // The hash is a local, so its words can be loaded: reversed straight into the stack slot
    // instead of building the value and copying it there.
    static_assert(alignof(ethash::hash256) >= 4);
    intx::be::unsafe::load_aligned_into(x, hash.bytes);
#else
    x = intx::be::load<uint256>(hash);
#endif
    if (slot != nullptr)
        keccak_memo::fill<wl::word_t>(
            *slot, w, last + 1, last_word, static_cast<wl::word_t>(n),
            reinterpret_cast<const wl::word_t*>(&x));
}
#endif

/// The general KECCAK256: any size and offset, growing the memory as needed.
///
/// On rv32 it is out of line, so that the fast path in keccak256() stays small enough to be
/// inlined into the interpreter loop with it.
#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST)
[[gnu::noinline]]
#endif
inline Result keccak256_general(
    const uint256& index, uint256& size, int64_t gas_left, ExecutionState& state) noexcept
{
    if (!check_memory(gas_left, state.memory, index, size))
        return {EVMC_OUT_OF_GAS, gas_left};

    const auto i = static_cast<size_t>(index);
    const auto s = static_cast<size_t>(size);
    const auto w = num_words(s);
    const auto cost = w * 6;
    if ((gas_left -= cost) < 0)
        return {EVMC_OUT_OF_GAS, gas_left};

#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // 64 bytes are the mapping slots keccak(key . slot), mostly hashed before in the block: they
    // are memoized, and the result is stored as the big-endian number directly. The memo reads
    // words, so it takes aligned inputs, which are all but a few.
    if (s == 64)
    {
        const auto data = &state.memory[i];
        if ((reinterpret_cast<uintptr_t>(data) & 3) == 0) [[likely]]
        {
            ethash_keccak256_64_be(
                reinterpret_cast<ethash_w32*>(&size), reinterpret_cast<const ethash_w32*>(data));
            return {EVMC_SUCCESS, gas_left};
        }
    }
#endif
#if defined(ZISK)
    // Short hashes repeat within the block.
    const auto data = s != 0 ? &state.memory[i] : nullptr;
    if (s - 1 < keccak_memo::MAX_SIZE && (reinterpret_cast<uintptr_t>(data) & 7) == 0) [[likely]]
    {
        keccak_memo::hash(size, data, s);
        return {EVMC_SUCCESS, gas_left};
    }
    size = intx::be::load<uint256>(ethash::keccak256(data, s));
    return {EVMC_SUCCESS, gas_left};
#else
#ifdef EVMONE_WORD_LAYOUT
    keccak256_w(size, s != 0 ? &state.memory[i] : nullptr, s);
#else
    auto data = s != 0 ? &state.memory[i] : nullptr;
    size = intx::be::load<uint256>(ethash::keccak256(data, s));
#endif
    return {EVMC_SUCCESS, gas_left};
#endif
}

#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST)
/// Stores the hash of the 64 bytes at @p data as the number KECCAK256 pushes: the fast path's
/// hash for what the memo does not take (a misaligned input). Out of line, to keep the number's
/// byte reversal out of the interpreter loop.
[[gnu::noinline]] inline void keccak256_64_plain(uint256& out, const uint8_t* data) noexcept
{
#ifdef EVMONE_WORD_LAYOUT
    keccak256_w(out, data, 64);
#else
    out = intx::be::load<uint256>(ethash::keccak256(data, 64));
#endif
}
#endif

inline Result keccak256(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    EVMONE_ABORT_POINT(gas_left);
    const auto& index = stack.pop();
    auto& size = stack.top();

#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST)
    // The usual hash is 64 bytes (the mapping slots, see keccak256_general()) at an offset inside
    // the memory: there are no growth and no size to convert, and the 2 words cost 12 gas.
    // Whatever else (another size, a size or offset above 32 bits, an end past the memory or
    // wrapped around 4 GiB) takes the general code, which fails or grows as it always did.
    const word32* const sw = reinterpret_cast<const word32*>(&size);
    const word32* const iw = reinterpret_cast<const word32*>(&index);
    if (sw[0] == 64 && (sw[1] | sw[2] | sw[3] | sw[4] | sw[5] | sw[6] | sw[7] | iw[1] | iw[2] |
                           iw[3] | iw[4] | iw[5] | iw[6] | iw[7]) == 0)
    {
        const uint32_t begin = iw[0];
        const uint32_t end = begin + 64;
        // The sum wraps for the offsets within 64 of 4 GiB: that is not an end inside the memory.
        if (end >= begin && end <= state.memory.size()) [[likely]]
        {
            if (!deduct_gas(gas_left, 12))
                return {EVMC_OUT_OF_GAS, gas_left};

            const auto data = &state.memory[begin];
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
            if ((reinterpret_cast<uintptr_t>(data) & 3) == 0) [[likely]]
            {
                ethash_keccak256_64_be(reinterpret_cast<ethash_w32*>(&size),
                    reinterpret_cast<const ethash_w32*>(data));
                return {EVMC_SUCCESS, gas_left};
            }
#endif
            // Hashed here, not by the general code: that would charge the 12 gas again.
            keccak256_64_plain(size, data);
            return {EVMC_SUCCESS, gas_left};
        }
    }
#endif

    return keccak256_general(index, size, gas_left, state);
}

#if defined(__riscv) && !defined(__riscv_zbb)
/// Writes the 20 big-endian bytes at s (an address, at any alignment) to the stack slot at w as a
/// 256-bit value: byte loads and stores reverse them into the low 5 words, and the 3 high words
/// are zeroed. intx::be::load() of 20 bytes zeroes a temporary, copies the bytes into it with a
/// memcpy call, swaps all 8 words and copies the result to the slot. One asm block keeps it to a
/// single scratch register, see intx::internal::bswap256_bytes().
[[gnu::always_inline]] inline void load_address_into(word32* w, const uint8_t* s) noexcept
{
    using Bytes = uint8_t[20];
    uint32_t t;
#define EVMONE_RB(si, di) "lbu %[t], " #si "(%[s])\n\tsb %[t], " #di "(%[d])\n\t"
    asm(EVMONE_RB(19, 0) EVMONE_RB(18, 1) EVMONE_RB(17, 2) EVMONE_RB(16, 3)
        EVMONE_RB(15, 4) EVMONE_RB(14, 5) EVMONE_RB(13, 6) EVMONE_RB(12, 7)
        EVMONE_RB(11, 8) EVMONE_RB(10, 9) EVMONE_RB(9, 10) EVMONE_RB(8, 11)
        EVMONE_RB(7, 12) EVMONE_RB(6, 13) EVMONE_RB(5, 14) EVMONE_RB(4, 15)
        EVMONE_RB(3, 16) EVMONE_RB(2, 17) EVMONE_RB(1, 18) EVMONE_RB(0, 19)
        : [t] "=&r"(t), "=m"(*reinterpret_cast<Bytes*>(w))
        : [d] "r"(w), [s] "r"(s), "m"(*reinterpret_cast<const Bytes*>(s)));
#undef EVMONE_RB
    w[5] = 0;
    w[6] = 0;
    w[7] = 0;
}

/// Pushes the address at a: see load_address_into().
[[gnu::always_inline]] inline void push_address(StackTop stack, const evmc_address& a) noexcept
{
    load_address_into(reinterpret_cast<word32*>(stack.end()), a.bytes);
}
#endif

inline void address(StackTop stack, ExecutionState& state) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    push_address(stack, state.msg->recipient);
#else
    stack.push(intx::be::load<uint256>(state.msg->recipient));
#endif
}

inline Result balance(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    EVMONE_ABORT_POINT(gas_left);
    auto& x = stack.top();
    const auto addr = intx::be::trunc<evmc::address>(x);

    if (state.rev >= EVMC_BERLIN && state.host.access_account(addr) == EVMC_ACCESS_COLD)
    {
        if ((gas_left -= additional_cold_account_access(static_cast<evmc_revision>(state.rev))) < 0)
            return {EVMC_OUT_OF_GAS, gas_left};
    }

    x = intx::be::load<uint256>(state.host.get_balance(addr));
    return {EVMC_SUCCESS, gas_left};
}

inline void origin(StackTop stack, ExecutionState& state) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    push_address(stack, state.get_tx_context().tx_origin);
#else
    stack.push(intx::be::load<uint256>(state.get_tx_context().tx_origin));
#endif
}

inline void caller(StackTop stack, ExecutionState& state) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    push_address(stack, state.msg->sender);
#else
    stack.push(intx::be::load<uint256>(state.msg->sender));
#endif
}

inline void callvalue(StackTop stack, ExecutionState& state) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // Call values are mostly zero, and the conversion stores a leading zero word as one store.
    // The value is word-aligned in the message, so no alignment test is needed.
    static_assert(alignof(evmc_uint256be) >= 4);
    intx::be::unsafe::load_aligned_into(*stack.end(), state.msg->value.bytes);
#else
    stack.push(intx::be::load<uint256>(state.msg->value));
#endif
}

#if defined(__riscv) && !defined(__riscv_zbb)
// Without a byte-reverse instruction a word costs more to swap in registers than its bytes cost to
// move one by one: a 64-bit swap is 13 ALU instructions plus its 4 mask constants. The 32 bytes of
// a word are reversed with byte loads and stores instead, 2 instructions a byte at any alignment,
// and from a 4-byte aligned big-endian side a 32-bit word at a time, a leading zero word in 3
// instructions: the conversions of the rv32 guest (intx::internal::bswap256_bytes() and its
// word-wise variants), which are the same instructions on rv64. PUSH data shorter than a word
// is assembled in big-endian order directly.

/// Big-endian value of the Len bytes at p. The empty asm keeps GCC's bswap pass from taking the
/// bytes for an unaligned load and a byte swap, which it expands back into a longer shift-and-mask
/// sequence (as in the rv32 push_data_word()): 3 instructions for each byte after the first.
template <size_t Len>
[[gnu::always_inline]] inline uint64_t load_be_bytes(const uint8_t* p) noexcept
{
    uint64_t v = p[0];
    for (size_t i = 1; i < Len; ++i)
    {
        asm("" : "+r"(v));
        v = (v << 8) | p[i];
    }
    return v;
}

/// Loads the 32 big-endian bytes at p into x, which must not overlap them.
[[gnu::always_inline]] inline void load_be_word(uint256& x, const uint8_t* p) noexcept
{
    intx::be::unsafe::load_into(x, p);
}

/// Stores x as 32 big-endian bytes at p, which must not overlap it.
[[gnu::always_inline]] inline void store_be_word(uint8_t* p, const uint256& x) noexcept
{
    if (intx::internal::is_aligned4(p)) [[likely]]
        intx::internal::bswap256_to_aligned(p, &x);
    else
        intx::internal::bswap256_bytes(p, &x);
}
#else
[[gnu::always_inline]] inline void load_be_word(uint256& x, const uint8_t* p) noexcept
{
    x = intx::be::unsafe::load<uint256>(p);
}

[[gnu::always_inline]] inline void store_be_word(uint8_t* p, const uint256& x) noexcept
{
    intx::be::unsafe::store(p, x);
}
#endif

#if defined(EVMONE_WORD_LAYOUT) || (defined(__riscv) && !defined(__riscv_zbb))
/// CALLDATALOAD of an index that calldataload() does not load whole: one at or past cd_lim, or
/// above 32 bits. That is 0 at or past the end of the input, else the bytes up to its end followed
/// by zeros: fewer than 32. Out of line, as the loads of the instruction are long: with them all
/// inline GCC took calldataload() for too large to inline into the dispatch loop, and called it
/// for every CALLDATALOAD.
[[gnu::noinline]] inline void calldataload_tail(uint256& index, ExecutionState& state) noexcept
{
#ifdef EVMONE_WORD_LAYOUT
    const word32* const iw = reinterpret_cast<const word32*>(&index);
    if ((iw[1] | iw[2] | iw[3] | iw[4] | iw[5] | iw[6] | iw[7]) != 0 ||
        state.msg->input_size <= iw[0])
    {
        index = 0;
        return;
    }
    const auto begin = static_cast<size_t>(iw[0]);
#else
    if (state.msg->input_size <= index)
    {
        index = 0;
        return;
    }
    const auto begin = static_cast<size_t>(index);
#endif
    const auto len = state.msg->input_size - begin;
#ifdef EVMONE_WORD_LAYOUT
    if ((state.msg->flags & wl::FLAG_WORD_INPUT) != 0) [[likely]]
    {
        wl::load_u256_partial(index, state.msg->input_data + begin, len);
        return;
    }
#endif
    uint8_t data[32] = {};
    std::memcpy(data, state.msg->input_data + begin, len);
    index = intx::be::load<uint256>(data);
}

#ifdef EVMONE_WORD_LAYOUT
/// The whole word at src of a byte-order input (the calldata of a transaction), out of line for
/// the same reason.
[[gnu::noinline]] inline void calldataload_bytes(uint256& index, const uint8_t* src) noexcept
{
    load_be_word(index, src);
}
#endif

/// CALLDATALOAD on RISC-V. The whole word lies inside the input when the index is below cd_lim
/// (input_size - 31, see ExecutionState): one compare, then the full load in place. In the word
/// layout the calldata of a call is the caller's memory, and its whole word is 8 word copies.
[[gnu::always_inline]] inline void calldataload(StackTop stack, ExecutionState& state) noexcept
{
    auto& index = stack.top();
#ifdef EVMONE_WORD_LAYOUT
    const word32* const iw = reinterpret_cast<const word32*>(&index);
    if ((iw[1] | iw[2] | iw[3] | iw[4] | iw[5] | iw[6] | iw[7]) != 0 || iw[0] >= state.cd_lim)
        [[unlikely]]
        return calldataload_tail(index, state);
    const uint8_t* const src = state.msg->input_data + iw[0];
    if ((state.msg->flags & wl::FLAG_WORD_INPUT) != 0) [[likely]]
        wl::load_u256(index, src);
    else
        calldataload_bytes(index, src);
#else
    if ((index[1] | index[2] | index[3]) != 0 || index[0] >= state.cd_lim) [[unlikely]]
        return calldataload_tail(index, state);
    load_be_word(index, state.msg->input_data + index[0]);
#endif
}
#else
inline void calldataload(StackTop stack, ExecutionState& state) noexcept
{
    auto& index = stack.top();

    // An index at the end loads 0 here as well, so that below the input has a byte at begin and
    // input_data is not null (an empty input may have none, which memcpy must not get).
    if (state.msg->input_size <= index)
        index = 0;
    else
    {
        const auto begin = static_cast<size_t>(index);
        const auto end = std::min(begin + 32, state.msg->input_size);
        const auto len = end - begin;

        if (len == 32) [[likely]]
        {
            // Fast path: full 32-byte load, skip temporary buffer.
            load_be_word(index, state.msg->input_data + begin);
        }
        else
        {
            uint8_t data[32] = {};
            std::memcpy(data, state.msg->input_data + begin, len);
            index = intx::be::load<uint256>(data);
        }
    }
}
#endif

inline void calldatasize(StackTop stack, ExecutionState& state) noexcept
{
    stack.push(state.msg->input_size);
}

inline Result calldatacopy(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    const auto& mem_index = stack.pop();
    const auto& input_index = stack.pop();
    const auto& size = stack.pop();

    if (!check_memory(gas_left, state.memory, mem_index, size))
        return {EVMC_OUT_OF_GAS, gas_left};

    auto dst = static_cast<size_t>(mem_index);
    auto src = state.msg->input_size < input_index ? state.msg->input_size :
                                                     static_cast<size_t>(input_index);
    auto s = static_cast<size_t>(size);
    auto copy_size = std::min(s, state.msg->input_size - src);

    if (const auto cost = copy_cost(s); (gas_left -= cost) < 0)
        return {EVMC_OUT_OF_GAS, gas_left};

#ifdef EVMONE_WORD_LAYOUT
    if (copy_size > 0)
    {
        if ((state.msg->flags & wl::FLAG_WORD_INPUT) != 0)
            wl::copy_w2w(&state.memory[dst], &state.msg->input_data[src], copy_size);
        else
            wl::copy_b2w(&state.memory[dst], &state.msg->input_data[src], copy_size);
    }

    if (s - copy_size > 0)
        wl::zero(&state.memory[dst + copy_size], s - copy_size);
#else
    if (copy_size > 0)
        std::memcpy(&state.memory[dst], &state.msg->input_data[src], copy_size);

    if (s - copy_size > 0)
        std::memset(&state.memory[dst + copy_size], 0, s - copy_size);
#endif

    return {EVMC_SUCCESS, gas_left};
}

inline void codesize(StackTop stack, ExecutionState& state) noexcept
{
    stack.push(state.original_code.size());
}

inline Result codecopy(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    // TODO: Similar to calldatacopy().

    const auto& mem_index = stack.pop();
    const auto& input_index = stack.pop();
    const auto& size = stack.pop();

    if (!check_memory(gas_left, state.memory, mem_index, size))
        return {EVMC_OUT_OF_GAS, gas_left};

    const auto code_size = state.original_code.size();
    const auto dst = static_cast<size_t>(mem_index);
    const auto src = code_size < input_index ? code_size : static_cast<size_t>(input_index);
    const auto s = static_cast<size_t>(size);
    const auto copy_size = std::min(s, code_size - src);

    if (const auto cost = copy_cost(s); (gas_left -= cost) < 0)
        return {EVMC_OUT_OF_GAS, gas_left};

    // TODO: Add unit tests for each combination of conditions.
#ifdef EVMONE_WORD_LAYOUT
    if (copy_size > 0)
        wl::copy_b2w(&state.memory[dst], &state.original_code[src], copy_size);

    if (s - copy_size > 0)
        wl::zero(&state.memory[dst + copy_size], s - copy_size);
#else
    if (copy_size > 0)
        std::memcpy(&state.memory[dst], &state.original_code[src], copy_size);

    if (s - copy_size > 0)
        std::memset(&state.memory[dst + copy_size], 0, s - copy_size);
#endif

    return {EVMC_SUCCESS, gas_left};
}


inline void gasprice(StackTop stack, ExecutionState& state) noexcept
{
    stack.push(intx::be::load<uint256>(state.get_tx_context().tx_gas_price));
}

inline void basefee(StackTop stack, ExecutionState& state) noexcept
{
    stack.push(intx::be::load<uint256>(state.get_tx_context().block_base_fee));
}

inline void blobhash(StackTop stack, ExecutionState& state) noexcept
{
    auto& index = stack.top();
    const auto& tx = state.get_tx_context();

    index = (index < tx.blob_hashes_count) ?
                intx::be::load<uint256>(tx.blob_hashes[static_cast<size_t>(index)]) :
                0;
}

inline void blobbasefee(StackTop stack, ExecutionState& state) noexcept
{
    stack.push(intx::be::load<uint256>(state.get_tx_context().blob_base_fee));
}

inline void slotnum(StackTop stack, ExecutionState& state) noexcept
{
    stack.push(state.get_tx_context().block_slot_number);
}

inline Result extcodesize(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    EVMONE_ABORT_POINT(gas_left);
    auto& x = stack.top();
    const auto addr = intx::be::trunc<evmc::address>(x);

    if (state.rev >= EVMC_BERLIN && state.host.access_account(addr) == EVMC_ACCESS_COLD)
    {
        if ((gas_left -= additional_cold_account_access(static_cast<evmc_revision>(state.rev))) < 0)
            return {EVMC_OUT_OF_GAS, gas_left};
    }

    x = state.host.get_code_size(addr);
    return {EVMC_SUCCESS, gas_left};
}

inline Result extcodecopy(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    EVMONE_ABORT_POINT(gas_left);
    const auto addr = intx::be::trunc<evmc::address>(stack.pop());
    const auto& mem_index = stack.pop();
    const auto& input_index = stack.pop();
    const auto& size = stack.pop();

    if (!check_memory(gas_left, state.memory, mem_index, size))
        return {EVMC_OUT_OF_GAS, gas_left};

    const auto s = static_cast<size_t>(size);
    if (const auto cost = copy_cost(s); (gas_left -= cost) < 0)
        return {EVMC_OUT_OF_GAS, gas_left};

    if (state.rev >= EVMC_BERLIN && state.host.access_account(addr) == EVMC_ACCESS_COLD)
    {
        if ((gas_left -= additional_cold_account_access(static_cast<evmc_revision>(state.rev))) < 0)
            return {EVMC_OUT_OF_GAS, gas_left};
    }

    // The account is read even for a 0-byte copy, whose memory offset may be out of bounds.
    const auto src =
        (max_buffer_size < input_index) ? max_buffer_size : static_cast<size_t>(input_index);
    const auto dst = static_cast<size_t>(mem_index);
#ifdef EVMONE_WORD_LAYOUT
    if (s == 0)
        (void)state.host.copy_code(addr, src, nullptr, 0);
    else
    {
        // The host writes bytes in byte order, into the memory itself, which then turns them into
        // the layout: a buffer would be as large as the size asked for, not the code there is.
        const auto num_bytes_copied = wl::write_b2w(&state.memory[dst], s,
            [&state, &addr, src, s](uint8_t* p) noexcept {
                return state.host.copy_code(addr, src, p, s);
            });
        assert(num_bytes_copied <= s);
        if (const auto num_bytes_to_clear = s - num_bytes_copied; num_bytes_to_clear > 0)
            wl::zero(&state.memory[dst + num_bytes_copied], num_bytes_to_clear);
    }
#else
    const auto num_bytes_copied =
        state.host.copy_code(addr, src, s != 0 ? &state.memory[dst] : nullptr, s);
    assert(num_bytes_copied <= s);
    if (const auto num_bytes_to_clear = s - num_bytes_copied; num_bytes_to_clear > 0)
        std::memset(&state.memory[dst + num_bytes_copied], 0, num_bytes_to_clear);
#endif

    return {EVMC_SUCCESS, gas_left};
}

inline void returndatasize(StackTop stack, ExecutionState& state) noexcept
{
    stack.push(state.return_data.size());
}

inline Result returndatacopy(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    const auto& mem_index = stack.pop();
    const auto& input_index = stack.pop();
    const auto& size = stack.pop();

    if (!check_memory(gas_left, state.memory, mem_index, size))
        return {EVMC_OUT_OF_GAS, gas_left};

    auto dst = static_cast<size_t>(mem_index);
    auto s = static_cast<size_t>(size);

    if (state.return_data.size() < input_index)
        return {EVMC_INVALID_MEMORY_ACCESS, gas_left};
    auto src = static_cast<size_t>(input_index);

    if (src + s > state.return_data.size())
        return {EVMC_INVALID_MEMORY_ACCESS, gas_left};

    if (const auto cost = copy_cost(s); (gas_left -= cost) < 0)
        return {EVMC_OUT_OF_GAS, gas_left};

#ifdef EVMONE_WORD_LAYOUT
    if (s > 0)
        wl::copy_w2w(&state.memory[dst], state.return_data.data() + src, s);
#else
    if (s > 0)
        std::memcpy(&state.memory[dst], &state.return_data[src], s);
#endif

    return {EVMC_SUCCESS, gas_left};
}

inline Result extcodehash(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    EVMONE_ABORT_POINT(gas_left);
    auto& x = stack.top();
    const auto addr = intx::be::trunc<evmc::address>(x);

    if (state.rev >= EVMC_BERLIN && state.host.access_account(addr) == EVMC_ACCESS_COLD)
    {
        if ((gas_left -= additional_cold_account_access(static_cast<evmc_revision>(state.rev))) < 0)
            return {EVMC_OUT_OF_GAS, gas_left};
    }

    x = intx::be::load<uint256>(state.host.get_code_hash(addr));
    return {EVMC_SUCCESS, gas_left};
}


inline void blockhash(StackTop stack, ExecutionState& state) noexcept
{
    auto& number = stack.top();

    const auto upper_bound = state.get_tx_context().block_number;
    const auto lower_bound = std::max(upper_bound - 256, decltype(upper_bound){0});
    const auto n = static_cast<int64_t>(number);
    const auto header =
        (number < upper_bound && n >= lower_bound) ? state.host.get_block_hash(n) : evmc::bytes32{};
    number = intx::be::load<uint256>(header);
}

inline void coinbase(StackTop stack, ExecutionState& state) noexcept
{
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    push_address(stack, state.get_tx_context().block_coinbase);
#else
    stack.push(intx::be::load<uint256>(state.get_tx_context().block_coinbase));
#endif
}

inline void timestamp(StackTop stack, ExecutionState& state) noexcept
{
    // TODO: Add tests for negative timestamp?
    stack.push(static_cast<uint64_t>(state.get_tx_context().block_timestamp));
}

inline void number(StackTop stack, ExecutionState& state) noexcept
{
    // TODO: Add tests for negative block number?
    stack.push(static_cast<uint64_t>(state.get_tx_context().block_number));
}

inline void prevrandao(StackTop stack, ExecutionState& state) noexcept
{
    stack.push(intx::be::load<uint256>(state.get_tx_context().block_prev_randao));
}

inline void gaslimit(StackTop stack, ExecutionState& state) noexcept
{
    stack.push(static_cast<uint64_t>(state.get_tx_context().block_gas_limit));
}

inline void chainid(StackTop stack, ExecutionState& state) noexcept
{
    stack.push(intx::be::load<uint256>(state.get_tx_context().chain_id));
}

inline void selfbalance(StackTop stack, ExecutionState& state) noexcept
{
    // TODO: introduce selfbalance in EVMC?
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // The balance is received as the C struct (word-aligned), then reversed straight into the
    // stack slot; the message's address is passed in place.
    static_assert(alignof(evmc_uint256be) >= 4);
    const evmc_uint256be balance =
        state.host.get_balance_raw(evmc::internal::as_cpp(&state.msg->recipient));
    intx::be::unsafe::load_aligned_into(*stack.end(), balance.bytes);
#else
    // Fills the frame's node for later ops.
    const auto balance = state.cpp_host != nullptr ?
                             state.cpp_host->get_balance(
                                 state.msg->recipient, state.acc_handle, &state.acc_handle) :
                             state.host.get_balance(state.msg->recipient);
    stack.push(intx::be::load<uint256>(balance));
#endif
}

inline Result mload(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    auto& index = stack.top();

#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST) || \
    defined(ZISK)
    size_t at = 0;
    if (!check_memory32(gas_left, state.memory, index, at))
        return {EVMC_OUT_OF_GAS, gas_left};
#else
    if (!check_memory(gas_left, state.memory, index, 32))
        return {EVMC_OUT_OF_GAS, gas_left};
    const auto at = static_cast<size_t>(index);
#endif

#ifdef EVMONE_WORD_LAYOUT
    wl::load_u256(index, &state.memory[at]);
#else
    load_be_word(index, &state.memory[at]);  // Straight into the stack slot.
#endif
    return {EVMC_SUCCESS, gas_left};
}

inline Result mstore(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    const auto& index = stack.pop();
    const auto& value = stack.pop();

#if (defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32) || defined(EVMONE_RV32_DISPATCH_TEST) || \
    defined(ZISK)
    // The fast path leaves a new word the store covers whole unzeroed: the store below writes
    // all 32 bytes.
    size_t at = 0;
    if (!check_memory_for_mstore(gas_left, state.memory, index, at))
        return {EVMC_OUT_OF_GAS, gas_left};
#else
    if (!check_memory(gas_left, state.memory, index, 32))
        return {EVMC_OUT_OF_GAS, gas_left};
    const auto at = static_cast<size_t>(index);
#endif

#ifdef EVMONE_WORD_LAYOUT
    wl::store_u256(&state.memory[at], value);
#else
    store_be_word(&state.memory[at], value);
#endif
    return {EVMC_SUCCESS, gas_left};
}

inline Result mstore8(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    const auto& index = stack.pop();
    const auto& value = stack.pop();

    if (!check_memory(gas_left, state.memory, index, 1))
        return {EVMC_OUT_OF_GAS, gas_left};

#ifdef EVMONE_WORD_LAYOUT
    // The byte of the address; the word holding it lies inside the memory (a multiple of 32).
    state.memory[static_cast<size_t>(index) ^ 3] = static_cast<uint8_t>(value);
#else
    state.memory[static_cast<size_t>(index)] = static_cast<uint8_t>(value);
#endif
    return {EVMC_SUCCESS, gas_left};
}

Result sload(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept;

Result sstore(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept;

#if EVMONE_JUMP_SKIPS_JUMPDEST
/// The cost of the JUMPDEST a taken jump lands on and therefore never dispatches.
/// JUMP pays it in its dispatch cost, JUMPI inline once the branch is known taken.
inline constexpr auto JUMPDEST_GAS = instr::gas_costs[EVMC_FRONTIER][OP_JUMPDEST];
static_assert(instr::has_const_gas_cost(OP_JUMPDEST),
    "skipping JUMPDEST assumes its cost is the same in every revision");
#endif

/// Internal jump implementation for JUMP/JUMPI instructions.
inline code_iterator jump_impl(ExecutionState& state, const uint256& dst) noexcept
{
    // Bound once: the map read may alias the state, which makes the compiler load the pointer
    // again for code().
    const auto& analysis = *state.analysis.baseline;
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // On rv32im, use 32-bit word checks: dst must fit in word[0] (32-bit code offsets).
    const word32* const w = reinterpret_cast<const word32*>(&dst);
    const auto hi_part_is_nonzero = (w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0;
    if (hi_part_is_nonzero || !analysis.check_jumpdest(w[0])) [[unlikely]]
#else
    // Read once: the lazy scan check_jumpdest() may run writes memory, which could be the stack
    // item for all GCC knows, so it would read the destination again for the landing address.
    // The whole word, not a size_t: a 32-bit build would drop its high half.
    const uint64_t offset = dst[0];
    const auto hi_part_is_nonzero = (dst[3] | dst[2] | dst[1]) != 0;
    if (hi_part_is_nonzero || !analysis.check_jumpdest(offset)) [[unlikely]]
#endif
    {
        state.status = EVMC_BAD_JUMP_DESTINATION;
        return nullptr;
    }

#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    return &analysis.code()[w[0]];
#elif EVMONE_JUMP_SKIPS_JUMPDEST
    // The code padding keeps dst + 1 inside the buffer: a JUMPDEST as the last byte of the code
    // lands on the padding, which dispatches as STOP.
    const auto target = analysis.code().data() + static_cast<size_t>(offset) + 1;
    // A code position is never null. Unless told, GCC tests the landing address of every jump
    // against the failure return, as the interpreter loop does with every instruction's.
    if (target == nullptr)
        __builtin_unreachable();
    return target;
#else
    return &analysis.code()[static_cast<size_t>(offset)];
#endif
}

/// JUMP instruction implementation using baseline::CodeAnalysis.
inline code_iterator jump(StackTop stack, ExecutionState& state, code_iterator /*pos*/) noexcept
{
    return jump_impl(state, stack.pop());
}

#if EVMONE_JUMP_SKIPS_JUMPDEST
/// JUMPI instruction implementation using baseline::CodeAnalysis. It charges its own gas once the
/// branch is known: a taken jump pays for the JUMPDEST it lands on as well (see
/// DISPATCH_GAS_COST in baseline_execution.cpp).
inline code_iterator jumpi(
    StackTop stack, ExecutionState& state, int64_t& gas_left, code_iterator pos) noexcept
{
    static constexpr auto BASE_GAS = instr::gas_costs[EVMC_FRONTIER][OP_JUMPI];

    const auto& dst = stack.pop();
    const auto& cond = stack.pop();

    if (!cond)
    {
        if ((gas_left -= BASE_GAS) < 0) [[unlikely]]
        {
            state.status = EVMC_OUT_OF_GAS;
            return nullptr;
        }
        return pos + 1;
    }

    if ((gas_left -= BASE_GAS + JUMPDEST_GAS) < 0) [[unlikely]]
    {
        state.status = EVMC_OUT_OF_GAS;
        return nullptr;
    }
    return jump_impl(state, dst);
}
#else
/// JUMPI instruction implementation using baseline::CodeAnalysis.
inline code_iterator jumpi(StackTop stack, ExecutionState& state, code_iterator pos) noexcept
{
    const auto& dst = stack.pop();
    const auto& cond = stack.pop();
    return cond ? jump_impl(state, dst) : pos + 1;
}
#endif

inline code_iterator pc(StackTop stack, ExecutionState& state, code_iterator pos) noexcept
{
    stack.push(static_cast<uint64_t>(pos - state.analysis.baseline->code().data()));
    return pos + 1;
}

inline void msize(StackTop stack, ExecutionState& state) noexcept
{
    stack.push(state.memory.size());
}

inline Result gas(StackTop stack, int64_t gas_left, ExecutionState& /*state*/) noexcept
{
    stack.push(static_cast<uint64_t>(gas_left));
    return {EVMC_SUCCESS, gas_left};
}

inline void tload(StackTop stack, ExecutionState& state) noexcept
{
    auto& x = stack.top();
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // The conversions write all 32 bytes, so the locals need no zero-initialization, and skip
    // the zero words: most values have few significant words.
    alignas(4) evmc_bytes32 key;
    intx::be::unsafe::store(key.bytes, x);
    alignas(4) const evmc_bytes32 value =
        state.host.get_transient_storage_raw(state.msg->recipient, evmc::internal::as_cpp(&key));
    intx::be::unsafe::load_aligned_into(x, value.bytes);
#else
    const auto key = intx::be::store<evmc::bytes32>(x);
    // Fills the frame's node for later ops.
    const auto value = state.cpp_host != nullptr ?
                           state.cpp_host->get_transient_storage(
                               state.msg->recipient, key, state.acc_handle, &state.acc_handle) :
                           state.host.get_transient_storage(state.msg->recipient, key);
    x = intx::be::load<uint256>(value);
#endif
}

inline Result tstore(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    EVMONE_ABORT_POINT(gas_left);
    if (state.in_static_mode())
        return {EVMC_STATIC_MODE_VIOLATION, gas_left};

#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
    // As in tload().
    alignas(4) evmc_bytes32 key;
    intx::be::unsafe::store(key.bytes, stack.pop());
    alignas(4) evmc_bytes32 value;
    intx::be::unsafe::store_aligned(value.bytes, stack.pop());
    state.host.set_transient_storage(
        state.msg->recipient, evmc::internal::as_cpp(&key), evmc::internal::as_cpp(&value));
#else
    const auto key = intx::be::store<evmc::bytes32>(stack.pop());
    const auto value = intx::be::store<evmc::bytes32>(stack.pop());
    if (state.cpp_host != nullptr)
        state.cpp_host->set_transient_storage(state.msg->recipient, key, value,
            state.acc_handle, &state.acc_handle);
    else
        state.host.set_transient_storage(state.msg->recipient, key, value);
#endif
    return {EVMC_SUCCESS, gas_left};
}

inline void push0(StackTop stack) noexcept
{
    stack.push({});
}


template <size_t Len>
inline uint64_t load_partial_push_data(code_iterator pos) noexcept
{
    // static_assert(Len > 4 && Len < 8);

    // It loads up to 3 additional bytes.
    return intx::be::unsafe::load<uint64_t>(pos) >> (8 * (sizeof(uint64_t) - Len));
}

template <>
inline uint64_t load_partial_push_data<1>(code_iterator pos) noexcept
{
    return pos[0];
}

template <>
inline uint64_t load_partial_push_data<2>(code_iterator pos) noexcept
{
#if defined(ZISK)
    // Barrier blocks the lhu+rev8 re-fold.
    uint64_t hi = static_cast<uint8_t>(pos[0]);
    asm("" : "+r"(hi));
    return (hi << 8) | static_cast<uint8_t>(pos[1]);
#else
    return intx::be::unsafe::load<uint16_t>(pos);
#endif
}

template <>
inline uint64_t load_partial_push_data<3>(code_iterator pos) noexcept
{
    // It loads 1 additional byte.
    return intx::be::unsafe::load<uint32_t>(pos) >> 8;
}

template <>
inline uint64_t load_partial_push_data<4>(code_iterator pos) noexcept
{
    return intx::be::unsafe::load<uint32_t>(pos);
}

#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
/// Word K (K = 0 is the least significant) of a Len-byte big-endian immediate at d, assembled from
/// byte loads: code offsets are unaligned, and rv32 has no byte-reverse instruction.
///
/// The empty asm keeps GCC's bswap pass from recognising the byte assembly as "unaligned load +
/// byte swap", which it would then expand back into a longer shift-and-mask sequence (rv32 has no
/// rev8): 3 instructions per extra byte this way.
template <size_t Len, size_t K>
[[gnu::always_inline]] inline uint32_t push_data_word(const uint8_t* d) noexcept
{
    constexpr int hi = static_cast<int>(Len) - 4 * static_cast<int>(K) - 1;  // least significant byte
    constexpr int lo = hi - 3 < 0 ? 0 : hi - 3;
    uint32_t v = d[lo];
#pragma GCC unroll 4
    for (int i = lo + 1; i <= hi; ++i)
    {
        asm("" : "+r"(v));
        v = (v << 8) | d[i];
    }
    return v;
}

/// PUSH instruction implementation for rv32: the generic version below assembles 64-bit words
/// with byte swaps and 64-bit shifts, all emulated on rv32, after zeroing the whole slot. Here
/// every 32-bit word of the new slot is stored exactly once.
template <size_t Len>
inline code_iterator push(StackTop stack, ExecutionState& /*state*/, code_iterator pos) noexcept
{
    static constexpr size_t NUM_DATA_WORDS = (Len + 3) / 4;
    word32* const w = reinterpret_cast<word32*>(stack.end());
    const uint8_t* const d = pos + 1;  // Skip the opcode.
    if constexpr (Len == 32)
    {
        // Byte loads and stores reverse a whole word in 8 instructions where building it takes
        // 11 (see intx::internal::bswap256_bytes()); one asm block each for the two common long
        // pushes (constants and masks, addresses) keeps it to a single scratch register.
        intx::internal::bswap256_bytes(w, d);
    }
    else if constexpr (Len == 20)
    {
        load_address_into(w, d);
    }
    else
    {
        [&]<size_t... K>(std::index_sequence<K...>) noexcept {
            ((w[K] = push_data_word<Len, K>(d)), ...);
        }(std::make_index_sequence<NUM_DATA_WORDS>{});
#pragma GCC unroll 8
        for (size_t k = NUM_DATA_WORDS; k < 8; ++k)
            w[k] = 0;
    }
    return d + Len;
}
#elif defined(__riscv) && !defined(__riscv_zbb)
/// PUSH instruction implementation for RISC-V without a byte-swap instruction: each word of the
/// immediate is assembled in big-endian order straight from its bytes.
/// @tparam Len The number of push data bytes, e.g. PUSH3 is push<3>.
template <size_t Len>
inline code_iterator push(StackTop stack, ExecutionState& /*state*/, code_iterator pos) noexcept
{
    using word_type = uint256::word_type;
    static constexpr auto NUM_FULL_WORDS = Len / sizeof(word_type);
    static constexpr auto NUM_PARTIAL_BYTES = Len % sizeof(word_type);
    static constexpr auto NUM_DATA_WORDS = NUM_FULL_WORDS + (NUM_PARTIAL_BYTES != 0 ? 1 : 0);

    // The two common long pushes (constants and masks, addresses) as the rv32 guest makes them:
    // byte loads and stores reverse the immediate straight into the new slot, 2 instructions a
    // byte where assembling a word takes 3.
    if constexpr (Len == 32)
    {
        intx::internal::bswap256_bytes(stack.end(), pos + 1);
        return pos + 33;
    }
    else if constexpr (Len == 20)
    {
        load_address_into(reinterpret_cast<word32*>(stack.end()), pos + 1);
        return pos + 21;
    }

    // Each word of the new slot is stored once: pushing zero first leaves dead stores, and a
    // uint256 built first GCC keeps in a stack temporary for some lengths.
    auto& r = *stack.end();
    pos += 1;  // Skip the opcode.
    if constexpr (NUM_PARTIAL_BYTES != 0)
    {
        r[NUM_FULL_WORDS] = load_be_bytes<NUM_PARTIAL_BYTES>(pos);
        pos += NUM_PARTIAL_BYTES;
    }
    for (size_t i = 0; i < NUM_FULL_WORDS; ++i)
    {
        r[NUM_FULL_WORDS - 1 - i] = load_be_bytes<sizeof(word_type)>(pos);
        pos += sizeof(word_type);
    }
    for (size_t i = NUM_DATA_WORDS; i < 4; ++i)
        r[i] = 0;
    return pos;
}
#elif defined(ZISK)
/// ZisK PUSH: each slot word stored once.
template <size_t Len>
inline code_iterator push(StackTop stack, ExecutionState& /*state*/, code_iterator pos) noexcept
{
    using word_type = uint256::word_type;
    static constexpr auto NUM_FULL_WORDS = Len / sizeof(word_type);
    static constexpr auto NUM_PARTIAL_BYTES = Len % sizeof(word_type);
    static constexpr auto NUM_DATA_WORDS = NUM_FULL_WORDS + (NUM_PARTIAL_BYTES != 0 ? 1 : 0);

    auto& r = *stack.end();
    pos += 1;  // Skip the opcode.
    if constexpr (NUM_PARTIAL_BYTES != 0)
    {
        r[NUM_FULL_WORDS] = load_partial_push_data<NUM_PARTIAL_BYTES>(pos);
        pos += NUM_PARTIAL_BYTES;
    }
    for (size_t i = 0; i < NUM_FULL_WORDS; ++i)
    {
        r[NUM_FULL_WORDS - 1 - i] = intx::be::unsafe::load<word_type>(pos);
        pos += sizeof(word_type);
    }
    for (size_t i = NUM_DATA_WORDS; i < 4; ++i)
        r[i] = 0;
    return pos;
}
#else
/// PUSH instruction implementation.
/// @tparam Len The number of push data bytes, e.g. PUSH3 is push<3>.
///
/// It assumes that at least 32 bytes of data are available, so code padding is required.
template <size_t Len>
inline code_iterator push(StackTop stack, ExecutionState& /*state*/, code_iterator pos) noexcept
{
    using word_type = uint256::word_type;
    static constexpr auto NUM_FULL_WORDS = Len / sizeof(word_type);
    static constexpr auto NUM_PARTIAL_BYTES = Len % sizeof(word_type);

    stack.push({});
    auto& r = stack.top();
    pos += 1;  // Skip the opcode.

    // Load the top partial word.
    if constexpr (NUM_PARTIAL_BYTES != 0)
    {
        r[NUM_FULL_WORDS] = load_partial_push_data<NUM_PARTIAL_BYTES>(pos);
        pos += NUM_PARTIAL_BYTES;
    }

    // Load full words.
    if constexpr (NUM_FULL_WORDS != 0)
    {
        for (size_t i = 0; i < NUM_FULL_WORDS; ++i)
        {
            r[NUM_FULL_WORDS - 1 - i] = intx::be::unsafe::load<word_type>(pos);
            pos += sizeof(word_type);
        }
    }

    return pos;
}
#endif

/// DUP instruction implementation.
/// @tparam N  The number as in the instruction definition, e.g. DUP3 is dup<3>.
template <int N>
inline void dup(StackTop stack) noexcept
{
    static_assert(N >= 1 && N <= 16);
#if defined(AIRBENDER) && defined(__riscv)
    // Use BigInt CSR MEMCOPY for single-cycle 256-bit copy.
    // Destination: stack.end() = m_end (the next free slot on the stack).
    // Source: stack[N-1] = m_end[-N].
    // Both are 32-byte aligned and in RAM.
    // The dispatch loop adjusts stack_end separately via stack_height_change (+1 for DUP).
    register uintptr_t r10 asm("x10") = reinterpret_cast<uintptr_t>(stack.end());
    register uintptr_t r11 asm("x11") = reinterpret_cast<uintptr_t>(&stack[N - 1]);
    register uint32_t r12 asm("x12") = 0x80;  // MEMCOPY
    asm volatile("csrrw x0, 0x7CA, x0" : "+r"(r12) : "r"(r10), "r"(r11) : "memory");
#else
    stack.push(stack[N - 1]);
#endif
}

/// SWAP instruction implementation.
/// @tparam N  The number as in the instruction definition, e.g. SWAP3 is swap<3>.
template <int N>
inline void swap(StackTop stack) noexcept
{
    static_assert(N >= 1 && N <= 16);
#if defined(AIRBENDER) && defined(__riscv)
    // fast_swap() with the two stack slots addressed from the stack end inside the asm: the
    // offsets are immediates, so GCC does not compute both addresses into registers first.
    alignas(32) char tmp_raw_[sizeof(uint256)];
    asm volatile(
        "mv x10, %[tmp]\n\t"
        "addi x11, %[end], %[x]\n\t"
        "li x12, 0x80\n\t"
        "csrrw x0, 0x7CA, x0\n\t"
        "addi x10, %[end], %[x]\n\t"
        "addi x11, %[end], %[y]\n\t"
        "li x12, 0x80\n\t"
        "csrrw x0, 0x7CA, x0\n\t"
        "addi x10, %[end], %[y]\n\t"
        "mv x11, %[tmp]\n\t"
        "li x12, 0x80\n\t"
        "csrrw x0, 0x7CA, x0\n\t"
        :
        : [tmp] "r"(tmp_raw_), [end] "r"(stack.end()), [x] "I"(-32), [y] "I"(-32 * (N + 1))
        : "x10", "x11", "x12", "memory");
#else
    fast_swap(stack.top(), stack[N]);
#endif
}

inline code_iterator dupn(StackTop stack, ExecutionState& state, code_iterator pos) noexcept
{
    const auto n = decode_dupn_swapn_imm(pos[1]);
    if (!n)
    {
        state.status = EVMC_UNDEFINED_INSTRUCTION;
        return nullptr;
    }

    // Stack overflow is checked by check_requirements() (stack_height_change=+1).
    const auto stack_size = stack.end() - state.stack_space.bottom();
    if (*n > stack_size)
    {
        state.status = EVMC_STACK_UNDERFLOW;
        return nullptr;
    }

    stack.push(stack[*n - 1]);
    return pos + 2;
}

inline code_iterator swapn(StackTop stack, ExecutionState& state, code_iterator pos) noexcept
{
    const auto n = decode_dupn_swapn_imm(pos[1]);
    if (!n)
    {
        state.status = EVMC_UNDEFINED_INSTRUCTION;
        return nullptr;
    }

    if (const auto stack_size = stack.end() - state.stack_space.bottom(); *n >= stack_size)
    {
        state.status = EVMC_STACK_UNDERFLOW;
        return nullptr;
    }

    fast_swap(stack.top(), stack[*n]);
    return pos + 2;
}

inline code_iterator exchange(StackTop stack, ExecutionState& state, code_iterator pos) noexcept
{
    const auto decoded = decode_exchange_imm(pos[1]);
    if (!decoded)
    {
        state.status = EVMC_UNDEFINED_INSTRUCTION;
        return nullptr;
    }

    const auto [n, m] = *decoded;
    if (const auto stack_size = stack.end() - state.stack_space.bottom(); m >= stack_size)
    {
        state.status = EVMC_STACK_UNDERFLOW;
        return nullptr;
    }

    fast_swap(stack[n], stack[m]);
    return pos + 2;
}

inline Result mcopy(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    const auto& dst_u256 = stack.pop();
    const auto& src_u256 = stack.pop();
    const auto& size_u256 = stack.pop();

    if (!check_memory(gas_left, state.memory, std::max(dst_u256, src_u256), size_u256))
        return {EVMC_OUT_OF_GAS, gas_left};

    const auto dst = static_cast<size_t>(dst_u256);
    const auto src = static_cast<size_t>(src_u256);
    const auto size = static_cast<size_t>(size_u256);

    if (const auto cost = copy_cost(size); (gas_left -= cost) < 0)
        return {EVMC_OUT_OF_GAS, gas_left};

#ifdef EVMONE_WORD_LAYOUT
    if (size > 0)
        wl::move_w2w(&state.memory[dst], &state.memory[src], size);
#else
    if (size > 0)
        std::memmove(&state.memory[dst], &state.memory[src], size);
#endif

    return {EVMC_SUCCESS, gas_left};
}

template <size_t NumTopics>
inline Result log(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    EVMONE_ABORT_POINT(gas_left);
    static_assert(NumTopics <= 4);

    if (state.in_static_mode())
        return {EVMC_STATIC_MODE_VIOLATION, gas_left};

    const auto& offset = stack.pop();
    const auto& size = stack.pop();

    if (!check_memory(gas_left, state.memory, offset, size))
        return {EVMC_OUT_OF_GAS, gas_left};

    const auto o = static_cast<size_t>(offset);
    const auto s = static_cast<size_t>(size);

    const auto cost = int64_t(s) * 8;
    if ((gas_left -= cost) < 0)
        return {EVMC_OUT_OF_GAS, gas_left};

    // The topics are converted straight into storage that implicitly holds the evmc::bytes32
    // objects: std::array<evmc::bytes32, NumTopics> zeroes them first, and each conversion went
    // through a zeroed temporary and a copy. Each conversion writes all 32 bytes of its topic.
    alignas(evmc::bytes32) std::byte
        topic_storage[sizeof(evmc::bytes32) * std::max(NumTopics, size_t{1})];
    evmc::bytes32* const topics = std::launder(reinterpret_cast<evmc::bytes32*>(topic_storage));
    if constexpr (NumTopics > 0)
    {
        for (size_t i = 0; i < NumTopics; ++i)
        {
#if defined(AIRBENDER) && defined(__riscv) && __riscv_xlen == 32
            static_assert(alignof(evmc::bytes32) >= 4);
            intx::be::unsafe::store_aligned(topics[i].bytes, stack.pop());
#else
            intx::be::unsafe::store(topics[i].bytes, stack.pop());
#endif
        }
    }

    // With the word layout the data is a W pointer; the state Host converts it. The message's
    // address is passed in place: converting it to evmc::address copies it.
    const auto data = s != 0 ? &state.memory[o] : nullptr;
    state.host.emit_log(
        evmc::internal::as_cpp(&state.msg->recipient), data, s, topics, NumTopics);
    return {EVMC_SUCCESS, gas_left};
}


template <Opcode Op>
Result call_impl(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept;
inline constexpr auto call = call_impl<OP_CALL>;
inline constexpr auto callcode = call_impl<OP_CALLCODE>;
inline constexpr auto delegatecall = call_impl<OP_DELEGATECALL>;
inline constexpr auto staticcall = call_impl<OP_STATICCALL>;

template <Opcode Op>
Result create_impl(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept;
inline constexpr auto create = create_impl<OP_CREATE>;
inline constexpr auto create2 = create_impl<OP_CREATE2>;

template <evmc_status_code StatusCode>
inline TermResult return_impl(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
    const auto& offset = stack[0];
    const auto& size = stack[1];

    if (!check_memory(gas_left, state.memory, offset, size))
        return {EVMC_OUT_OF_GAS, gas_left};

    state.output_size = static_cast<size_t>(size);
    if (state.output_size != 0)
        state.output_offset = static_cast<size_t>(offset);
    return {StatusCode, gas_left};
}
inline constexpr auto return_ = return_impl<EVMC_SUCCESS>;
inline constexpr auto revert = return_impl<EVMC_REVERT>;

inline TermResult selfdestruct(StackTop stack, int64_t gas_left, ExecutionState& state) noexcept
{
#ifdef HOST_EXEC
    if (::evmone::abort_requested())
        return {EVMC_FAILURE, gas_left};
#endif
    if (state.in_static_mode())
        return {EVMC_STATIC_MODE_VIOLATION, gas_left};

    const auto beneficiary = intx::be::trunc<evmc::address>(stack[0]);

    if (state.rev >= EVMC_BERLIN && state.host.access_account(beneficiary) == EVMC_ACCESS_COLD)
    {
        if ((gas_left -= cold_account_access(static_cast<evmc_revision>(state.rev))) < 0)
            return {EVMC_OUT_OF_GAS, gas_left};
    }

    if (state.rev >= EVMC_TANGERINE_WHISTLE)
    {
        if (state.rev == EVMC_TANGERINE_WHISTLE || state.host.get_balance(state.msg->recipient))
        {
            // After TANGERINE_WHISTLE apply additional cost of
            // sending value to a non-existing account.
            if (!state.host.account_exists(beneficiary))
            {
                if (state.rev >= EVMC_AMSTERDAM)
                {
                    // Balance update costs ACCOUNT_WRITE, charged first so in case of OOG
                    // the state-gas is not consumed.
                    if ((gas_left -= ACCOUNT_WRITE) < 0)
                        return {EVMC_OUT_OF_GAS, gas_left};
                    if (!state.state_gas.charge(gas_left, NEW_ACCOUNT_STATE_GAS))
                        return {EVMC_OUT_OF_GAS, gas_left};
                }
                else
                {
                    if ((gas_left -= 25000) < 0)
                        return {EVMC_OUT_OF_GAS, gas_left};
                }
            }
        }
    }

    const auto first_time = state.host.selfdestruct(state.msg->recipient, beneficiary);

    if (first_time && state.rev < EVMC_LONDON)
        state.gas_refund += 24000;

    return {EVMC_SUCCESS, gas_left};
}


/// Maps an opcode to the instruction implementation.
///
/// The set of template specializations which map opcodes `Op` to the function
/// implementing the instruction identified by the opcode.
///     instr::impl<OP_DUP1>(/*...*/);
/// The unspecialized template is invalid and should never to used.
template <Opcode Op>
inline constexpr auto impl = nullptr;

#undef ON_OPCODE_IDENTIFIER
#define ON_OPCODE_IDENTIFIER(OPCODE, IDENTIFIER) \
    template <>                                  \
    inline constexpr auto impl<OPCODE> = IDENTIFIER;  // opcode -> implementation
MAP_OPCODES
#undef ON_OPCODE_IDENTIFIER
#define ON_OPCODE_IDENTIFIER ON_OPCODE_IDENTIFIER_DEFAULT
}  // namespace instr::core
}  // namespace evmone

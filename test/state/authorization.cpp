// evmone: Fast Ethereum Virtual Machine implementation
// Copyright 2026 The evmone Authors.
// SPDX-License-Identifier: Apache-2.0

#include "authorization.hpp"
#include "hash_utils.hpp"
// TODO: Move the RLP encoder down into the state library, next to rlp_common.hpp. It lives in
//   evmone.testutils, which links against evmone::state, so this include points the wrong way.
//   It works only because the encoder is header-only.
#include "../utils/rlp.hpp"
#include <evmone_precompiles/secp256k1.hpp>
#ifdef HOST_EXEC
#include <zilk_core/core/crypto/ecdsa.h>
#include <cstring>
#endif

namespace evmone::state
{
namespace
{
/// Computes the hash the authorization tuple is signed over (EIP-7702):
/// keccak256(0x05 || rlp([chain_id, address, nonce])).
bytes32 compute_authorization_signing_hash(const Authorization& auth) noexcept
{
    static constexpr uint8_t MAGIC = 0x05;

    // TODO: The preimage is at most 66 bytes, so it can be encoded in a local buffer.
    //   Find helpers in compute_create_address() and process_authorization_list().
    return keccak256(bytes{MAGIC} + rlp::encode_tuple(auth.chain_id, auth.addr, auth.nonce));
}
}  // namespace

std::optional<address> recover_authority(const Authorization& auth) noexcept
{
    if (auth.y_parity > 1)
        return std::nullopt;

    const auto h = compute_authorization_signing_hash(auth);
    const auto r = intx::be::store<bytes32>(auth.r);
    const auto s = intx::be::store<bytes32>(auth.s);
#ifdef HOST_EXEC
    // Host builds recover through the node's one entry point (libsecp256k1).
    // It takes s in [1, n-1]; EIP-7702 also wants EIP-2's low s, checked here,
    // which is what RecoveryMode::strict adds.
    using namespace intx;
    static constexpr auto SECP256K1N_HALF =
        0x7fffffffffffffffffffffffffffffff5d576e7357a4501ddfe92f46681b20a0_u256;
    if (auth.s > SECP256K1N_HALF)
        return std::nullopt;
    uint8_t sig[64];
    std::memcpy(sig, r.bytes, 32);
    std::memcpy(sig + 32, s.bytes, 32);
    address out;
    if (!silkworm_recover_address(out.bytes, h.bytes, sig, auth.y_parity))
        return std::nullopt;
    return out;
#else
    return crypto::secp256k1::ecrecover(
        h.bytes, r.bytes, s.bytes, auth.y_parity == 1, crypto::secp256k1::RecoveryMode::strict);
#endif
}
}  // namespace evmone::state

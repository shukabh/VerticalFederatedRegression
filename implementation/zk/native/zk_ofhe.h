// zk_ofhe.h -- OpenFHE 1.5.1 harness (no OpenFHE types in the interface).
#pragma once
#include "zk_core.h"

#include <memory>

namespace zk {

struct OfheKeyset {
    uint32_t N = 0;
    std::vector<int8_t> s;
    std::vector<KeyPub> keys;   // pk first, then one key per (automorphism index, digit)
};

class OfheCtx {
public:
    OfheCtx(uint32_t logN, uint32_t depth, uint32_t sms, uint32_t fms, uint32_t dnum, bool sec128);
    OfheKeyset keygen_single(const std::vector<uint32_t>& indices) const;
    std::vector<u64> to_coeff(const std::vector<u64>& eval_rows, bool QP) const;
    std::vector<u64> pmodq() const;
    std::vector<u64> qs, ps;
    std::vector<uint32_t> evalsum_idx;
    uint32_t N = 0, dnum_ = 0, alpha = 0;

private:
    struct Impl;
    std::shared_ptr<Impl> impl;
};

}  // namespace zk

// zk_internal.h -- field arithmetic, modular NTT and the public challenge computation shared by prover and verifier.
#pragma once
#include "zk_core.h"

#include <functional>
#include <stdexcept>
#include <thread>

namespace zk {

// ------------------------------------------------------------------ F_p, p = 2^61 - 1 (emp-zk's field)
static constexpr u64 P61 = (1ULL << 61) - 1;
inline u64 fred(u64 x) {
    x = (x & P61) + (x >> 61);
    return x >= P61 ? x - P61 : x;
}
inline u64 fred128(u128 x) {
    u64 lo = (u64)x & P61, mid = (u64)(x >> 61) & P61, hi = (u64)(x >> 122);
    return fred(lo + mid + hi);
}
inline u64 fmul(u64 a, u64 b) { return fred128((u128)a * b); }
inline u64 fadd(u64 a, u64 b) {
    u64 r = a + b;
    return r >= P61 ? r - P61 : r;
}
inline u64 fsub(u64 a, u64 b) { return a >= b ? a - b : a + P61 - b; }
inline u64 fneg(u64 a) { return a ? P61 - a : 0; }
inline u64 f_from_i128(i128 v) {
    i128 r = v % (i128)P61;
    if (r < 0) r += P61;
    return (u64)r;
}
inline u64 f_from_i64(i64 v) { return f_from_i128((i128)v); }

// ------------------------------------------------------------------ Z_q
inline u64 mulmod_slow(u64 a, u64 b, u64 q) { return (u64)(((u128)a * b) % q); }
// a b mod q for a, b < q < 2^62 (floating-point quotient estimate, exact correction; NTL's MulMod technique)
inline u64 mulmod(u64 a, u64 b, u64 q) {
    static thread_local u64 lq          = 0;
    static thread_local long double lqi = 0;
    if (q != lq) lq = q, lqi = 1.0L / (long double)q;
    long double qi = lqi;
    u64 quo        = (u64)((long double)a * (long double)b * qi);
    i64 r          = (i64)(a * b - quo * q);   // exact modulo 2^64; true remainder lies in (-2q, 2q)
    while (r < 0) r += (i64)q;
    while (r >= (i64)q) r -= (i64)q;
    return (u64)r;
}
inline u64 addmod(u64 a, u64 b, u64 q) {
    u64 r = a + b;
    return (r >= q || r < a) ? r - q : r;
}
inline u64 submod(u64 a, u64 b, u64 q) { return a >= b ? a - b : a + q - b; }
u64 powmod(u64 a, u64 e, u64 q);
inline u64 mod_i64(i64 v, u64 q) {
    i128 r = (i128)v % (i128)q;
    if (r < 0) r += q;
    return (u64)r;
}
inline i64 centre(u64 v, u64 q) { return v > q / 2 ? (i64)v - (i64)q : (i64)v; }

struct NTT {
    uint32_t N, logN;
    u64 q;
    std::vector<u64> psi, psi_sh, ipsi, ipsi_sh;  // bit-reversed powers and Shoup constants
    u64 ninv, ninv_sh;
    NTT(uint32_t N, u64 q);
    void forward(u64* a) const;
    void inverse(u64* a) const;
};
const NTT& ntt_for(uint32_t N, u64 q);   // cached

// sigma_t (X -> X^t) as a signed permutation: position and sign of coefficient m
struct AutoMap {
    std::vector<uint32_t> pos;
    std::vector<uint8_t> neg;
};
AutoMap auto_map(uint32_t N, uint32_t t);

// ------------------------------------------------------------------ XOF (SHAKE-256)
std::vector<uint8_t> shake(const std::string& in, size_t outlen);
std::vector<u64> xof_mod(const std::string& in, size_t count, u64 q);   // uniform in [0, q)

// ------------------------------------------------------------------ public challenge
// For each prime: t = sum_uses <r, b> mod q; cs = sum_uses (-Pi^T A^T r + g r) mod q (coefficient of s);
// r of every use (coefficient of e_k).
struct PrimeChallenge {
    u64 t = 0;
    std::vector<u64> cs;                  // N
    std::vector<std::vector<u64>> r;      // per use, N
};
std::vector<PrimeChallenge> derive_challenge(const Statement& st, const Layout& L, const std::string& seed,
                                             const std::string& digest);

// greedy digit decomposition of v = e + B_e (best effort for out-of-range values)
void decompose(const Statement& st, i64 v, i64* x);

int nthreads(const Statement& st);
void par_for(int T, size_t n, const std::function<void(size_t, size_t, int)>& f);

}  // namespace zk

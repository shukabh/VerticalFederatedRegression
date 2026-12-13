// zk_core.h -- shared declarations of the key well-formedness proof (no emp / OpenFHE types here).
//
// Statement (all public, chosen before the proof):
//   ring R = Z[X]/(X^N + 1), N a power of two;
//   a list of keys k = 0..K-1, each with
//     moduli q_{k,0..T_k-1}   (NTT-friendly primes < 2^62, 2N | q - 1),
//     a_k, b_k                (T_k x N residues, COEFFICIENT form),
//     auto index t_k          (odd, in [1, 2N)): the a-term multiplies sigma_{t_k}(s), sigma_t: X -> X^t,
//     gadget g_{k,i}          (in [0, q_{k,i})): the constant that multiplies s modulo q_{k,i};
//   bounds B_e (l_inf of every error), optional squared l2 bounds.
// Relation: there exist s in {-1,0,1}^N and integer polynomials e_0..e_{K-1} with ||e_k||_inf <= B_e
// (and, if requested, ||e_k||_2^2 <= B2e, ||s||_2^2 <= Hs) such that for every key k and every tower i
//     b_k = -a_k * sigma_{t_k}(s) + e_k + g_{k,i} s   (mod q_{k,i}),
// with ONE integer s and ONE integer e_k across all towers of key k.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace zk {

using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using i128 = __int128;

struct KeyPub {
    std::string name;
    std::vector<u64> moduli;   // T
    std::vector<u64> a, b;     // T * N, row-major (tower-major), coefficient form
    uint32_t auto_t = 1;       // sigma_t applied to s in the a-term
    std::vector<u64> gadget;   // T
};

struct Digit {
    int radix;   // the digit x lies in [0, radix - 1] (checked by prod_{v<radix} (x - v) = 0)
    i64 weight;  // e + B_e = sum_d weight_d x_d
};

struct Statement {
    uint32_t N = 0;
    std::vector<KeyPub> keys;
    i64 Be = 0;                       // l_inf bound of every error polynomial
    std::vector<Digit> digits;        // mixed-radix decomposition of e + B_e, exact range [0, 2 B_e]
    i64 B2e = 0;                      // squared l2 bound per error polynomial (0: not proved)
    i64 Hs = 0;                       // bound on ||s||_2^2 (0: not proved)
    int W = 30;                       // limb width for the integer reduction modulo q
    int threads = 0;                  // 0: hardware concurrency
};

// derived public quantities, identical at both parties
struct PrimeInfo {
    u64 q;
    std::vector<std::pair<int, int>> uses;   // (key index, tower index) of every key that has this prime
    int nbk = 0, nbc = 0;                     // bit lengths of the quotient k and the carry c
    size_t off = 0;                           // index of the first committed bit of k (then c)
    i64 L1 = 0;                               // l1 bound of the witness entries in this prime's relation
    double log2_Z1 = 0, log2_Z2 = 0;          // no-wraparound margins (log2 of the bound on |Z|)
};

struct Layout {
    uint32_t N = 0;
    int K = 0, nd = 0;
    std::vector<PrimeInfo> primes;
    int nby_e = 0, nby_s = 0;   // bits of the l2 slacks
    // committed-value index ranges
    size_t off_s = 0, off_dig = 0, off_ye = 0, off_ys = 0, n_phase1 = 0;
    size_t off_kc = 0, n_total = 0;   // phase 2: per prime nbk bits of k then nbc bits of c
    int D = 0;                        // degree of the batched polynomial check
};

Layout make_layout(const Statement& st);   // validates the statement, throws std::runtime_error

// statement digest (SHA-256 over everything public), both parties compare it before proving
std::string statement_digest(const Statement& st);

// direct (non-ZK) check of the relation for a given witness: per key, true iff the relation holds
// modulo every tower with the given errors; and the bounds.
struct PlainReport {
    std::vector<bool> key_ok;
    bool s_ternary = false, e_linf_ok = false, e_l2_ok = false, s_l2_ok = false;
    i64 max_abs_e = 0, max_l2e = 0, l2s = 0;
};
PlainReport plain_check(const Statement& st, const std::vector<int8_t>& s, const std::vector<i64>& e /* K*N */);

// recover the errors from s: e_k = b_k + a_k sigma(s) - g s mod q_{k,0}, centred; and whether the same integer
// polynomial satisfies every tower.  Returns K*N errors; consistent[k] says whether tower consistency holds.
std::vector<i64> recover_errors(const Statement& st, const std::vector<int8_t>& s, std::vector<bool>& consistent);

struct ProofStats {
    bool accepted = false;
    std::string reason;
    double t_setup = 0, t_commit = 0, t_linear = 0, t_derive = 0, t_poly = 0, t_total = 0;
    uint64_t bytes_sent = 0, bytes_recv = 0;
    uint64_t n_committed = 0;
    int D = 0;
};

// fd: a connected stream socket (duplicated internally).  The prover returns accepted = the verifier's verdict.
ProofStats run_prover(int fd, const Statement& st, const std::vector<int8_t>& s, const std::vector<i64>& e, bool strict);
ProofStats run_verifier(int fd, const Statement& st);

// negacyclic helpers (exposed for tests)
std::vector<u64> negacyclic_mul(const std::vector<u64>& x, const std::vector<u64>& y, u64 q);
std::vector<u64> negacyclic_mul_naive(const std::vector<u64>& x, const std::vector<u64>& y, u64 q);

}  // namespace zk

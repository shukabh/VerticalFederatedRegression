// zk_common.cpp -- statement layout and bounds, modular NTT, public challenge, plain (non-ZK) relation check.
#include "zk_internal.h"

#include <openssl/evp.h>
#include <openssl/sha.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <set>

namespace zk {

u64 powmod(u64 a, u64 e, u64 q) {
    u64 r = 1 % q;
    a %= q;
    while (e) {
        if (e & 1) r = mulmod(r, a, q);
        a = mulmod(a, a, q);
        e >>= 1;
    }
    return r;
}

int nthreads(const Statement& st) {
    if (st.threads > 0) return st.threads;
    unsigned h = std::thread::hardware_concurrency();
    return h ? (int)h : 1;
}

void par_for(int T, size_t n, const std::function<void(size_t, size_t, int)>& f) {
    if (T <= 1 || n < 2) {
        f(0, n, 0);
        return;
    }
    T = (int)std::min<size_t>((size_t)T, n);
    std::vector<std::thread> th;
    size_t chunk = (n + T - 1) / T;
    for (int t = 1; t < T; ++t) {
        size_t lo = t * chunk, hi = std::min(n, lo + chunk);
        if (lo >= hi) break;
        th.emplace_back(f, lo, hi, t);
    }
    f(0, std::min(n, chunk), 0);
    for (auto& x : th) x.join();
}

// ------------------------------------------------------------------ NTT (negacyclic, Longa-Naehrig layout)
static inline u64 shoup_pre(u64 w, u64 q) { return (u64)(((u128)w << 64) / q); }
static inline u64 shoup_mul(u64 a, u64 w, u64 wsh, u64 q) {
    u64 hi = (u64)(((u128)a * wsh) >> 64);
    u64 r  = a * w - hi * q;
    return r >= q ? r - q : r;
}
static uint32_t bitrev(uint32_t x, uint32_t bits) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < bits; ++i) r |= ((x >> i) & 1) << (bits - 1 - i);
    return r;
}

NTT::NTT(uint32_t N_, u64 q_) : N(N_), q(q_) {
    logN = 0;
    while ((1u << logN) < N) ++logN;
    if ((1u << logN) != N) throw std::runtime_error("NTT: N must be a power of two");
    if ((q - 1) % (2 * (u64)N) != 0) throw std::runtime_error("NTT: q is not 1 mod 2N");
    if (q >= (1ULL << 62)) throw std::runtime_error("NTT: q must be < 2^62");
    // primitive 2N-th root of unity
    u64 root = 0;
    for (u64 g = 2; g < 1000000; ++g) {
        u64 c = powmod(g, (q - 1) / (2 * (u64)N), q);
        if (powmod(c, N, q) == q - 1) {
            root = c;
            break;
        }
    }
    if (!root) throw std::runtime_error("NTT: no 2N-th root of unity found (is q prime?)");
    u64 iroot = powmod(root, q - 2, q);
    psi.resize(N), psi_sh.resize(N), ipsi.resize(N), ipsi_sh.resize(N);
    u64 p = 1, ip = 1;
    std::vector<u64> pw(N), ipw(N);
    for (uint32_t i = 0; i < N; ++i) {
        pw[i] = p, ipw[i] = ip;
        p = mulmod(p, root, q), ip = mulmod(ip, iroot, q);
    }
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t r = bitrev(i, logN);
        psi[i] = pw[r], ipsi[i] = ipw[r];
        psi_sh[i] = shoup_pre(psi[i], q), ipsi_sh[i] = shoup_pre(ipsi[i], q);
    }
    ninv    = powmod(N, q - 2, q);
    ninv_sh = shoup_pre(ninv, q);
}
static inline u64 shoup_lazy(u64 a, u64 w, u64 wsh, u64 q) {   // in [0, 2q) for any a < 2^64
    u64 hi = (u64)(((u128)a * wsh) >> 64);
    return a * w - hi * q;
}
// Harvey's lazy butterflies: values kept in [0, 4q) (q < 2^62), reduced at the end
void NTT::forward(u64* a) const {
    const u64 q2 = 2 * q;
    uint32_t t   = N;
    for (uint32_t m = 1; m < N; m <<= 1) {
        t >>= 1;
        for (uint32_t i = 0; i < m; ++i) {
            uint32_t j1 = 2 * i * t;
            u64 S = psi[m + i], Ssh = psi_sh[m + i];
            u64* x = a + j1;
            u64* y = a + j1 + t;
            for (uint32_t j = 0; j < t; ++j) {
                u64 X = x[j];
                X     = X >= q2 ? X - q2 : X;
                u64 T = shoup_lazy(y[j], S, Ssh, q);
                x[j]  = X + T;
                y[j]  = X - T + q2;
            }
        }
    }
    for (uint32_t j = 0; j < N; ++j) {
        u64 v = a[j];
        v     = v >= q2 ? v - q2 : v;
        a[j]  = v >= q ? v - q : v;
    }
}
void NTT::inverse(u64* a) const {
    const u64 q2 = 2 * q;
    uint32_t t   = 1;
    for (uint32_t m = N; m > 1; m >>= 1) {
        uint32_t j1 = 0, h = m >> 1;
        for (uint32_t i = 0; i < h; ++i) {
            u64 S = ipsi[h + i], Ssh = ipsi_sh[h + i];
            u64* x = a + j1;
            u64* y = a + j1 + t;
            for (uint32_t j = 0; j < t; ++j) {   // inputs in [0, 2q)
                u64 X = x[j], Y = y[j];
                u64 U = X + Y;
                x[j]  = U >= q2 ? U - q2 : U;
                y[j]  = shoup_lazy(X - Y + q2, S, Ssh, q);
            }
            j1 += 2 * t;
        }
        t <<= 1;
    }
    for (uint32_t j = 0; j < N; ++j) a[j] = shoup_mul(a[j], ninv, ninv_sh, q);
}
const NTT& ntt_for(uint32_t N, u64 q) {
    static std::mutex mu;
    static std::map<std::pair<uint32_t, u64>, std::unique_ptr<NTT>> cache;
    std::lock_guard<std::mutex> g(mu);
    auto& p = cache[{N, q}];
    if (!p) p = std::make_unique<NTT>(N, q);
    return *p;
}

std::vector<u64> negacyclic_mul(const std::vector<u64>& x, const std::vector<u64>& y, u64 q) {
    uint32_t N = x.size();
    if (y.size() != N) throw std::runtime_error("negacyclic_mul: size mismatch");
    const NTT& T = ntt_for(N, q);
    std::vector<u64> X(x), Y(y);
    T.forward(X.data()), T.forward(Y.data());
    for (uint32_t i = 0; i < N; ++i) X[i] = mulmod(X[i], Y[i], q);
    T.inverse(X.data());
    return X;
}
std::vector<u64> negacyclic_mul_naive(const std::vector<u64>& x, const std::vector<u64>& y, u64 q) {
    uint32_t N = x.size();
    std::vector<u64> z(N, 0);
    for (uint32_t i = 0; i < N; ++i)
        for (uint32_t j = 0; j < N; ++j) {
            u64 p = mulmod(x[i], y[j], q);
            uint32_t k = i + j;
            if (k < N) z[k] = addmod(z[k], p, q);
            else z[k - N] = submod(z[k - N], p, q);
        }
    return z;
}

AutoMap auto_map(uint32_t N, uint32_t t) {
    AutoMap m;
    m.pos.resize(N), m.neg.resize(N);
    u64 M2 = 2 * (u64)N;
    for (uint32_t i = 0; i < N; ++i) {
        u64 p = ((u64)t * i) % M2;
        m.neg[i] = p >= N;
        m.pos[i] = (uint32_t)(p >= N ? p - N : p);
    }
    return m;
}

// ------------------------------------------------------------------ XOF
std::vector<uint8_t> shake(const std::string& in, size_t outlen) {
    std::vector<uint8_t> out(outlen);
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx || EVP_DigestInit_ex(ctx, EVP_shake256(), nullptr) != 1 ||
        EVP_DigestUpdate(ctx, in.data(), in.size()) != 1 || EVP_DigestFinalXOF(ctx, out.data(), outlen) != 1) {
        if (ctx) EVP_MD_CTX_free(ctx);
        throw std::runtime_error("SHAKE-256 failed");
    }
    EVP_MD_CTX_free(ctx);
    return out;
}
// AES-256-CTR keystream under key SHA-256(in), IV 0 (a PRF expansion of the label; prefix-consistent)
static void aes_ctr_stream(const std::string& in, std::vector<uint8_t>& out, size_t nbytes) {
    unsigned char key[32], iv[16] = {0};
    SHA256((const unsigned char*)in.data(), in.size(), key);
    out.assign(nbytes, 0);
    EVP_CIPHER_CTX* c = EVP_CIPHER_CTX_new();
    int len = 0;
    if (!c || EVP_EncryptInit_ex(c, EVP_aes_256_ctr(), nullptr, key, iv) != 1 ||
        EVP_EncryptUpdate(c, out.data(), &len, out.data(), (int)nbytes) != 1) {
        if (c) EVP_CIPHER_CTX_free(c);
        throw std::runtime_error("AES-CTR failed");
    }
    EVP_CIPHER_CTX_free(c);
}
// uniform values in [0, q) by rejection sampling of the keystream (masked to the bit length of q)
static void xof_mod_into(const std::string& in, u64* dst, size_t count, u64 q) {
    static thread_local std::vector<uint8_t> buf;
    int bits      = 64 - __builtin_clzll(q);
    u64 mask      = bits == 64 ? ~0ULL : ((1ULL << bits) - 1);
    size_t nbytes = count * 8 * 9 / 4 + 64;   // acceptance >= 1/2
    while (true) {
        aes_ctr_stream(in, buf, nbytes);   // a longer stream extends the shorter one
        size_t got = 0;
        for (size_t off = 0; off + 8 <= buf.size() && got < count; off += 8) {
            u64 v;
            memcpy(&v, buf.data() + off, 8);
            v &= mask;
            if (v < q) dst[got++] = v;
        }
        if (got == count) return;
        nbytes *= 2;
    }
}
std::vector<u64> xof_mod(const std::string& in, size_t count, u64 q) {
    std::vector<u64> out(count);
    xof_mod_into(in, out.data(), count, q);
    return out;
}

// ------------------------------------------------------------------ layout
static int bitlen(u128 x) {
    int b = 0;
    while (x) ++b, x >>= 1;
    return b;
}

void decompose(const Statement& st, i64 v, i64* x) {
    int nd = st.digits.size();
    std::vector<int> ord(nd);
    for (int d = 0; d < nd; ++d) ord[d] = d;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return st.digits[a].weight > st.digits[b].weight; });
    i64 rem = v;
    for (int ii = 0; ii < nd; ++ii) {
        int d = ord[ii];
        i64 w = st.digits[d].weight, r = st.digits[d].radix;
        i64 xd = rem >= 0 ? rem / w : -((-rem + w - 1) / w);   // floor
        if (ii + 1 < nd) xd = std::max<i64>(0, std::min<i64>(r - 1, xd));
        x[d] = xd;
        rem -= xd * w;
    }
}

Layout make_layout(const Statement& st) {
    Layout L;
    uint32_t N = st.N;
    if (N < 2 || (N & (N - 1))) throw std::runtime_error("N must be a power of two");
    L.N = N, L.K = st.keys.size(), L.nd = st.digits.size();
    if (L.K == 0) throw std::runtime_error("empty key set");
    if (st.Be < 1) throw std::runtime_error("B_e must be >= 1");
    if (L.nd == 0) throw std::runtime_error("no digits");
    if (st.W < 8 || st.W > 40) throw std::runtime_error("bad limb width");
    // digits: soundness needs sum_d w_d (r_d - 1) = 2 B_e with positive weights (then e + B_e in [0, 2 B_e]);
    // completeness needs the greedy decomposition to work on all of [0, 2 B_e]
    i128 mx = 0;
    int D   = 3;   // s: radix 3
    for (auto& d : st.digits) {
        if (d.radix < 2 || d.radix > 64 || d.weight < 1) throw std::runtime_error("bad digit");
        mx += (i128)d.weight * (d.radix - 1);
        D = std::max(D, d.radix);
    }
    if (mx != 2 * (i128)st.Be) throw std::runtime_error("digits do not span exactly [0, 2 B_e]");
    if (2 * st.Be <= (1 << 22)) {
        std::vector<i64> x(L.nd);
        for (i64 v = 0; v <= 2 * st.Be; ++v) {
            decompose(st, v, x.data());
            i64 acc = 0;
            for (int d = 0; d < L.nd; ++d) {
                if (x[d] < 0 || x[d] >= st.digits[d].radix) throw std::runtime_error("digit decomposition fails");
                acc += x[d] * st.digits[d].weight;
            }
            if (acc != v) throw std::runtime_error("digit decomposition fails");
        }
    }
    // keys
    std::map<u64, int> pidx;
    for (int k = 0; k < L.K; ++k) {
        const KeyPub& kp = st.keys[k];
        size_t T = kp.moduli.size();
        if (T == 0) throw std::runtime_error("key without moduli");
        if (kp.a.size() != T * N || kp.b.size() != T * N || kp.gadget.size() != T)
            throw std::runtime_error("key " + kp.name + ": bad array sizes");
        if (kp.auto_t % 2 == 0 || kp.auto_t >= 2 * N) throw std::runtime_error("bad automorphism index");
        std::set<u64> seen;
        for (size_t i = 0; i < T; ++i) {
            u64 q = kp.moduli[i];
            if (q < 3 || q >= (1ULL << 62) || (q - 1) % (2 * (u64)N)) throw std::runtime_error("bad modulus");
            if (!seen.insert(q).second) throw std::runtime_error("repeated modulus in one key");
            if (kp.gadget[i] >= q) throw std::runtime_error("gadget constant not reduced");
            for (size_t n = 0; n < N; ++n)
                if (kp.a[i * N + n] >= q || kp.b[i * N + n] >= q) throw std::runtime_error("residue not reduced");
            auto it = pidx.find(q);
            if (it == pidx.end()) {
                pidx[q] = L.primes.size();
                PrimeInfo pi;
                pi.q = q;
                L.primes.push_back(pi);
                it = pidx.find(q);
            }
            L.primes[it->second].uses.push_back({k, (int)i});
        }
    }
    // l2 slacks
    if (st.B2e > 0) {
        if ((u128)N * st.Be * st.Be + (u128)2 * st.B2e >= P61) throw std::runtime_error("l2 bound too large");
        L.nby_e = bitlen((u128)st.B2e);
        D       = std::max(D, 2);
    }
    if (st.Hs > 0) {
        if (st.Hs > (i64)N) throw std::runtime_error("Hs > N is vacuous");
        L.nby_s = bitlen((u128)st.Hs);
    }
    L.off_s   = 0;
    L.off_dig = N;
    L.off_ye  = L.off_dig + (size_t)L.K * L.nd * N;
    L.off_ys  = L.off_ye + (st.B2e > 0 ? (size_t)L.K * L.nby_e : 0);
    L.n_phase1 = L.off_ys + (st.Hs > 0 ? L.nby_s : 0);
    // per-prime integer reduction: S = S_lo + 2^W S_hi, Z1 = S_lo - t_lo - k q_lo - 2^W c, Z2 = S_hi - t_hi - k q_hi + c
    size_t off = L.n_phase1;
    L.off_kc   = off;
    for (auto& pi : L.primes) {
        u128 W2 = (u128)1 << st.W;
        u128 L1 = (u128)N + (u128)pi.uses.size() * N * st.Be;
        u128 clo = W2 - 1, chi = (u128)(pi.q - 1) >> st.W;
        u128 Slo = clo * L1, Shi = chi * L1;
        u128 kmax = L1 + 1;
        pi.nbk = bitlen(kmax + 1) + 1;   // 2^(nbk-1) >= kmax + 1
        u128 Kb = (u128)1 << (pi.nbk - 1);
        u128 Xmax = Slo + clo + kmax * clo;
        u128 cmax = Xmax / W2 + 1;
        pi.nbc = bitlen(cmax + 1) + 1;
        u128 Cb = (u128)1 << (pi.nbc - 1);
        // soundness: with |k| <= Kb, |c| <= Cb (proved by the bits), |Z1|, |Z2| < p, so Z = 0 in F_p => Z = 0 in Z
        u128 Z1 = Slo + clo + Kb * clo + W2 * Cb;
        u128 Z2 = Shi + chi + Kb * chi + Cb;
        if (Z1 >= P61 || Z2 >= P61)
            throw std::runtime_error("integer reduction does not fit in F_p: lower W, B_e or the key count per prime");
        pi.log2_Z1 = std::log2((double)Z1), pi.log2_Z2 = std::log2((double)Z2);
        pi.L1  = (i64)L1;
        pi.off = off;
        off += pi.nbk + pi.nbc;
    }
    L.n_total = off;
    L.D       = D;
    return L;
}

std::string statement_digest(const Statement& st) {
    SHA256_CTX c;
    SHA256_Init(&c);
    auto put = [&](const void* p, size_t n) { SHA256_Update(&c, p, n); };
    const char tag[] = "VFR-ZK-KEYS-v1";
    put(tag, sizeof(tag));
    put(&st.N, sizeof(st.N));
    put(&st.Be, sizeof(st.Be));
    put(&st.B2e, sizeof(st.B2e));
    put(&st.Hs, sizeof(st.Hs));
    put(&st.W, sizeof(st.W));
    uint32_t nd = st.digits.size();
    put(&nd, 4);
    for (auto& d : st.digits) put(&d.radix, sizeof(d.radix)), put(&d.weight, sizeof(d.weight));
    uint32_t K = st.keys.size();
    put(&K, 4);
    for (auto& k : st.keys) {
        uint32_t T = k.moduli.size();
        put(&T, 4);
        put(k.moduli.data(), T * 8);
        put(k.gadget.data(), T * 8);
        put(&k.auto_t, 4);
        put(k.a.data(), k.a.size() * 8);
        put(k.b.data(), k.b.size() * 8);
    }
    unsigned char out[32];
    SHA256_Final(out, &c);
    return std::string((char*)out, 32);
}

// ------------------------------------------------------------------ public challenge
std::vector<PrimeChallenge> derive_challenge(const Statement& st, const Layout& L, const std::string& seed,
                                             const std::string& digest) {
    uint32_t N = st.N;
    std::vector<PrimeChallenge> out(L.primes.size());
    // flatten the (prime, use) pairs
    std::vector<std::pair<int, int>> jobs;
    for (size_t j = 0; j < L.primes.size(); ++j) {
        out[j].cs.assign(N, 0);
        out[j].r.resize(L.primes[j].uses.size());
        for (size_t u = 0; u < L.primes[j].uses.size(); ++u) jobs.push_back({(int)j, (int)u});
    }
    // allocate every output up front (large per-job allocations are mmap'ed by glibc and serialise the threads)
    std::vector<u64> contrib(jobs.size() * (size_t)N);
    std::vector<u64> tpart(jobs.size(), 0);
    for (size_t jb = 0; jb < jobs.size(); ++jb) out[jobs[jb].first].r[jobs[jb].second].resize(N);
    std::vector<AutoMap> amaps(st.keys.size());
    for (size_t k = 0; k < st.keys.size(); ++k) amaps[k] = auto_map(N, st.keys[k].auto_t);
    for (auto& pi : L.primes) ntt_for(N, pi.q);
    par_for(nthreads(st), jobs.size(), [&](size_t lo, size_t hi, int) {
        std::vector<u64> X(N), Y(N);
        for (size_t jb = lo; jb < hi; ++jb) {
            int j = jobs[jb].first, u = jobs[jb].second;
            u64 q            = L.primes[j].q;
            int k            = L.primes[j].uses[u].first, i = L.primes[j].uses[u].second;
            const KeyPub& kp = st.keys[k];
            const NTT& T     = ntt_for(N, q);
            std::string lab  = "VFR-ZK-rho|" + digest + "|" + seed + "|" + std::to_string(k) + "|" + std::to_string(i);
            u64* r           = out[j].r[u].data();
            xof_mod_into(lab, r, N, q);
            const u64* a = &kp.a[(size_t)i * N];
            const u64* b = &kp.b[(size_t)i * N];
            u128 acc     = 0;
            for (uint32_t n = 0; n < N; ++n) {
                acc += (u128)r[n] * b[n];
                if ((n & 7) == 7) acc %= q;   // each product < 2^124: reduce every 8 terms
            }
            tpart[jb] = (u64)(acc % q);
            // v = A^T r = r(X) a(X^-1), negacyclic
            Y[0] = a[0];
            for (uint32_t m = 1; m < N; ++m) Y[m] = a[N - m] ? q - a[N - m] : 0;
            memcpy(X.data(), r, N * 8);
            T.forward(X.data()), T.forward(Y.data());
            for (uint32_t m = 0; m < N; ++m) X[m] = mulmod(X[m], Y[m], q);
            T.inverse(X.data());
            const AutoMap& am = amaps[k];
            u64 g             = kp.gadget[i];
            u64* c            = &contrib[jb * (size_t)N];
            for (uint32_t m = 0; m < N; ++m) {
                u64 pv = X[am.pos[m]];
                if (am.neg[m]) pv = pv ? q - pv : 0;       // (Pi^T v)_m
                c[m] = submod(mulmod(g, r[m], q), pv, q);  // -Pi^T A^T r + g r
            }
        }
    });
    for (size_t jb = 0; jb < jobs.size(); ++jb) {
        int j     = jobs[jb].first;
        out[j].t = addmod(out[j].t, tpart[jb], L.primes[j].q);
    }
    par_for(nthreads(st), N, [&](size_t lo, size_t hi, int) {
        for (size_t jb = 0; jb < jobs.size(); ++jb) {
            int j          = jobs[jb].first;
            u64 q          = L.primes[j].q;
            u64* cs        = out[j].cs.data();
            const u64* src = &contrib[jb * (size_t)N];
            for (size_t m = lo; m < hi; ++m) cs[m] = addmod(cs[m], src[m], q);
        }
    });
    return out;
}

// ------------------------------------------------------------------ plain checks
// e_k mod q_{k,i} implied by s: b + a sigma(s) - g s
static std::vector<u64> implied_error(const Statement& st, int k, int i, const std::vector<int8_t>& s) {
    uint32_t N       = st.N;
    const KeyPub& kp = st.keys[k];
    u64 q            = kp.moduli[i];
    AutoMap am       = auto_map(N, kp.auto_t);
    std::vector<u64> ss(N, 0), sv(N);
    for (uint32_t m = 0; m < N; ++m) {
        i64 v = am.neg[m] ? -(i64)s[m] : (i64)s[m];
        ss[am.pos[m]] = mod_i64(v, q);
        sv[m]         = mod_i64(s[m], q);
    }
    std::vector<u64> a(kp.a.begin() + (size_t)i * N, kp.a.begin() + (size_t)(i + 1) * N);
    std::vector<u64> prod = negacyclic_mul(a, ss, q);
    std::vector<u64> e(N);
    for (uint32_t n = 0; n < N; ++n)
        e[n] = submod(addmod(kp.b[(size_t)i * N + n], prod[n], q), mulmod(kp.gadget[i], sv[n], q), q);
    return e;
}

std::vector<i64> recover_errors(const Statement& st, const std::vector<int8_t>& s, std::vector<bool>& consistent) {
    uint32_t N = st.N;
    if (s.size() != N) throw std::runtime_error("s has the wrong length");
    int K = st.keys.size();
    std::vector<i64> e((size_t)K * N);
    consistent.assign(K, true);
    std::vector<uint8_t> cons(K, 1);
    par_for(nthreads(st), K, [&](size_t lo, size_t hi, int) {
        for (size_t k = lo; k < hi; ++k) {
            const KeyPub& kp = st.keys[k];
            std::vector<u64> e0 = implied_error(st, k, 0, s);
            for (uint32_t n = 0; n < N; ++n) e[k * N + n] = centre(e0[n], kp.moduli[0]);
            for (size_t i = 1; i < kp.moduli.size(); ++i) {
                std::vector<u64> ei = implied_error(st, k, i, s);
                for (uint32_t n = 0; n < N; ++n)
                    if (ei[n] != mod_i64(e[k * N + n], kp.moduli[i])) {
                        cons[k] = 0;
                        break;
                    }
            }
        }
    });
    for (int k = 0; k < K; ++k) consistent[k] = cons[k];
    return e;
}

PlainReport plain_check(const Statement& st, const std::vector<int8_t>& s, const std::vector<i64>& e) {
    uint32_t N = st.N;
    int K      = st.keys.size();
    if (s.size() != N || e.size() != (size_t)K * N) throw std::runtime_error("plain_check: bad witness sizes");
    PlainReport R;
    R.key_ok.assign(K, true);
    std::vector<uint8_t> ok(K, 1);
    par_for(nthreads(st), K, [&](size_t lo, size_t hi, int) {
        for (size_t k = lo; k < hi; ++k)
            for (size_t i = 0; i < st.keys[k].moduli.size() && ok[k]; ++i) {
                u64 q                = st.keys[k].moduli[i];
                std::vector<u64> imp = implied_error(st, k, i, s);
                for (uint32_t n = 0; n < N; ++n)
                    if (imp[n] != mod_i64(e[k * N + n], q)) {
                        ok[k] = 0;
                        break;
                    }
            }
    });
    for (int k = 0; k < K; ++k) R.key_ok[k] = ok[k];
    R.s_ternary = true;
    for (auto v : s) R.s_ternary &= (v >= -1 && v <= 1), R.l2s += (i64)v * v;
    R.e_linf_ok = true;
    for (int k = 0; k < K; ++k) {
        i64 l2 = 0;
        for (uint32_t n = 0; n < N; ++n) {
            i64 v       = e[(size_t)k * N + n];
            R.max_abs_e = std::max<i64>(R.max_abs_e, v < 0 ? -v : v);
            l2 += v * v;
        }
        R.max_l2e = std::max(R.max_l2e, l2);
    }
    R.e_linf_ok = R.max_abs_e <= st.Be;
    R.e_l2_ok   = st.B2e <= 0 || R.max_l2e <= st.B2e;
    R.s_l2_ok   = st.Hs <= 0 || R.l2s <= st.Hs;
    return R;
}

}  // namespace zk

// zk_proto.cpp -- the interactive VOLE-based proof (QuickSilver-style checks over F_p, p = 2^61 - 1) of key
// well-formedness.  VOLE correlations come from emp-ot's malicious F_p sVOLE (Ferret/LPN based); every check on top
// of them is implemented here.
//
// Commitments: the prover holds (w, M), the verifier (K, Delta) with M = K + w Delta.  A linear form of committed
// values with a public constant c is committed with (val + c, M) / (K - c Delta).
//
// Messages (R = prover, O = verifier):
//   0. coin-flipped session root; statement digests compared; sVOLE bootstrap
//   1. R -> O : lam_1 = r - w for every phase-1 value (ternary digit of s, digits of the errors, l2 slacks)
//   2. O -> R : seed_rho                  (random linear combination modulo every prime)
//   3. R -> O : lam_2 for the bits of the per-prime quotient k and carry c
//   4. O -> R : seed_chi                  (batching of the polynomial check)
//   5. R -> O : masked coefficients A'_0..A'_{D-1}; MACs of the 2 zero-forms per prime
//   6. O -> R : verdict byte
#include "zk_internal.h"

#include "emp-ot/emp-ot.h"
#include "emp-tool/emp-tool.h"

#include <openssl/sha.h>
#include <unistd.h>

#include <sys/socket.h>

#include <cerrno>
#include <chrono>
#include <cstring>

namespace zk {

namespace {

using clk = std::chrono::steady_clock;
double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

std::string sha256(const std::string& s) {
    unsigned char out[32];
    SHA256((const unsigned char*)s.data(), s.size(), out);
    return std::string((char*)out, 32);
}

std::string rand_bytes(size_t n) {
    std::string s(n, '\0');
    emp::PRG prg;   // seeded from the OS
    prg.random_data(&s[0], n);
    return s;
}

std::vector<u64> xof_field(const std::string& lab, size_t n) { return xof_mod(lab, n, P61); }

// the authenticated-value side of one party
struct Side {
    bool prover;
    u64 delta = 0;                 // verifier only
    std::vector<u64> val, mac;     // prover: value and MAC; verifier: key in mac, val unused
};

struct Session {
    std::unique_ptr<emp::NetIO> io;
    std::unique_ptr<emp::FpVOLE<emp::AuthValueFp>> vole;
    bool prover;
    u64 delta = 0;
    emp::block root_;

    Session(int fd, bool prover_) : prover(prover_) {
        int d = dup(fd);
        if (d < 0) throw std::runtime_error("dup failed");
        io = std::make_unique<emp::NetIO>(d, true);
    }
    void send(const void* p, size_t n) { io->send_data(p, n); }
    void recv(void* p, size_t n) { io->recv_data(p, n); }
    void flush() { io->flush(); }

    // commit-then-open coin flip for the session root (domain separation of the sVOLE instances)
    void session_root() {
        std::string mine = rand_bytes(16), theirs(16, '\0');
        emp::block root;
        if (prover) {
            std::string c = sha256("VFR-ZK-root|" + mine);
            send(c.data(), 32);
            flush();
            recv(&theirs[0], 16);
            send(mine.data(), 16);
            flush();
            std::string h = sha256(mine + theirs);
            memcpy(&root, h.data(), 16);
        }
        else {
            std::string c(32, '\0');
            recv(&c[0], 32);
            send(mine.data(), 16);
            flush();
            recv(&theirs[0], 16);
            if (sha256("VFR-ZK-root|" + theirs) != c) throw std::runtime_error("session-root opening mismatch");
            std::string h = sha256(theirs + mine);
            memcpy(&root, h.data(), 16);
        }
        root_ = root;
    }
    void start_vole() {
        // F_p convention of emp-ot: ALICE holds Delta.  The verifier holds Delta.
        vole = std::make_unique<emp::FpVOLE<emp::AuthValueFp>>(prover ? emp::BOB : emp::ALICE, io.get());
        vole->set_sid(emp::SessionID(root_));
        if (!prover) delta = vole->delta();
        vole->begin();
    }
    void raw(std::vector<emp::AuthValueFp>& out, size_t n) {
        out.resize(n);
        if (n) vole->next_n(out.data(), (int64_t)n);
    }
    // commit values w[0..n) (prover) / receive commitments (verifier); appends to the side
    void commit(Side& S, const std::vector<u64>& w, size_t n) {
        std::vector<emp::AuthValueFp> r;
        raw(r, n);
        std::vector<u64> lam(n);
        size_t base = S.mac.size();
        S.mac.resize(base + n);
        if (prover) {
            S.val.resize(base + n);
            for (size_t i = 0; i < n; ++i) {
                lam[i]            = fsub(r[i].val, w[i]);
                S.val[base + i]   = w[i];
                S.mac[base + i]   = r[i].mac;
            }
            send(lam.data(), n * 8);
            flush();
        }
        else {
            recv(lam.data(), n * 8);
            for (size_t i = 0; i < n; ++i) {
                if (lam[i] >= P61) throw std::runtime_error("non-canonical field element");
                S.mac[base + i] = fadd(r[i].mac, fmul(lam[i], delta));   // K' = K + Delta lam
            }
        }
    }
    void vole_end() {
        if (vole) vole->end();
        flush();
    }
    // Tear down emp's channel, then a 1-byte handshake on the raw socket.  NetIO reads ahead into a staging buffer,
    // so the last emp-level message is the verifier's verdict (the prover sends nothing after it through NetIO) and
    // the final byte is read exactly: no byte of the caller's next message can be swallowed by either side.
    void close(int fd, ProofStats& PS) {
        flush();
        PS.bytes_sent = io->send_counter;
        PS.bytes_recv = io->recv_counter;
        vole.reset();
        io.reset();
        char c = 'D';
        ssize_t n;
        if (prover) {
            do n = ::send(fd, &c, 1, MSG_NOSIGNAL);
            while (n < 0 && errno == EINTR);
            if (n != 1) throw std::runtime_error("final handshake: send failed");
        }
        else {
            do n = ::recv(fd, &c, 1, MSG_WAITALL);
            while (n < 0 && errno == EINTR);
            if (n != 1 || c != 'D') throw std::runtime_error("final handshake: recv failed");
        }
        PS.bytes_sent += prover, PS.bytes_recv += !prover;
    }
};

// value/MAC (prover) or key (verifier) of a linear form sum coef_i [v_i] + c
struct Auth {
    u64 v = 0, m = 0;
};

}  // namespace

// ============================================================================================================
static ProofStats run(int fd, const Statement& st, bool prover, const std::vector<int8_t>* s_in,
                      const std::vector<i64>* e_in, bool strict) {
    ProofStats PS;
    auto t0      = clk::now();
    Layout L     = make_layout(st);
    PS.D         = L.D;
    uint32_t N   = st.N;
    int K = L.K, nd = L.nd, T = nthreads(st);
    std::string digest = statement_digest(st);

    if (prover) {
        if (s_in->size() != N || e_in->size() != (size_t)K * N) throw std::runtime_error("prover: bad witness sizes");
        if (strict) {
            PlainReport R = plain_check(st, *s_in, *e_in);
            for (int k = 0; k < K; ++k)
                if (!R.key_ok[k]) throw std::runtime_error("prover: key " + st.keys[k].name + " does not satisfy its relation");
            if (!R.s_ternary) throw std::runtime_error("prover: s is not ternary");
            if (!R.e_linf_ok) throw std::runtime_error("prover: an error exceeds B_e");
            if (!R.e_l2_ok) throw std::runtime_error("prover: an error exceeds the l2 bound");
            if (!R.s_l2_ok) throw std::runtime_error("prover: ||s||^2 exceeds Hs");
        }
    }

    Session SS(fd, prover);
    SS.session_root();
    // statement digests
    {
        char ok = 0;
        if (prover) {
            SS.send(digest.data(), 32);
            SS.flush();
            SS.recv(&ok, 1);
        }
        else {
            std::string d(32, '\0');
            SS.recv(&d[0], 32);
            ok = (d == digest);
            SS.send(&ok, 1);
            SS.flush();
        }
        if (!ok) {
            PS.accepted = false;
            PS.reason   = "statement digest mismatch";
            SS.close(fd, PS);
            PS.t_total = secs(t0);
            return PS;
        }
    }
    SS.start_vole();
    PS.t_setup = secs(t0);

    Side S;
    S.prover = prover;
    S.delta  = SS.delta;
    const u64 Delta = SS.delta;

    // ---------------------------------------------------------------- phase 1: commit
    auto t1 = clk::now();
    std::vector<u64> w1;
    std::vector<i64> l2e(K, 0);
    i64 l2s = 0;
    if (prover) {
        const auto& s = *s_in;
        const auto& e = *e_in;
        w1.assign(L.n_phase1, 0);
        for (uint32_t n = 0; n < N; ++n) w1[L.off_s + n] = f_from_i64((i64)s[n] + 1), l2s += (i64)s[n] * s[n];
        par_for(T, K, [&](size_t lo, size_t hi, int) {
            std::vector<i64> x(nd);
            for (size_t k = lo; k < hi; ++k) {
                i64 acc = 0;
                for (uint32_t n = 0; n < N; ++n) {
                    i64 ev = e[k * N + n];
                    acc += ev * ev;
                    decompose(st, ev + st.Be, x.data());
                    for (int d = 0; d < nd; ++d) w1[L.off_dig + (k * nd + d) * N + n] = f_from_i64(x[d]);
                }
                l2e[k] = acc;
            }
        });
        if (st.B2e > 0)
            for (int k = 0; k < K; ++k) {
                i64 y = st.B2e - l2e[k];   // >= 0 for an honest prover; a cheating one commits y mod 2^nby
                for (int b = 0; b < L.nby_e; ++b) w1[L.off_ye + (size_t)k * L.nby_e + b] = ((u64)y >> b) & 1;
            }
        if (st.Hs > 0) {
            i64 y = st.Hs - l2s;
            for (int b = 0; b < L.nby_s; ++b) w1[L.off_ys + b] = ((u64)y >> b) & 1;
        }
    }
    SS.commit(S, w1, L.n_phase1);
    w1.clear();
    w1.shrink_to_fit();

    // authenticated s_n = x_s - 1 and e_{k,n} = sum_d w_d x_{k,d} - B_e
    std::vector<Auth> As(N), Ae((size_t)K * N);
    auto const_auth = [&](i64 c) {   // public constant c
        Auth a;
        if (prover) a.v = f_from_i64(c), a.m = 0;
        else a.m = fneg(fmul(f_from_i64(c), Delta));
        return a;
    };
    {
        Auth cm1 = const_auth(-1), cmB = const_auth(-st.Be);
        for (uint32_t n = 0; n < N; ++n) {
            size_t idx = L.off_s + n;
            As[n].v    = prover ? fadd(S.val[idx], cm1.v) : 0;
            As[n].m    = fadd(S.mac[idx], cm1.m);
        }
        std::vector<u64> wts(nd);
        for (int d = 0; d < nd; ++d) wts[d] = f_from_i64(st.digits[d].weight);
        par_for(T, (size_t)K * N, [&](size_t lo, size_t hi, int) {
            for (size_t kn = lo; kn < hi; ++kn) {
                size_t k = kn / N, n = kn % N;
                u64 v = cmB.v, m = cmB.m;
                for (int d = 0; d < nd; ++d) {
                    size_t idx = L.off_dig + (k * nd + d) * N + n;
                    if (prover) v = fadd(v, fmul(wts[d], S.val[idx]));
                    m = fadd(m, fmul(wts[d], S.mac[idx]));
                }
                Ae[kn].v = prover ? v : 0;
                Ae[kn].m = m;
            }
        });
    }
    PS.t_commit = secs(t1);

    // ---------------------------------------------------------------- phase 2: random combination modulo q
    auto t2 = clk::now();
    std::string seed_rho(32, '\0');
    if (prover) SS.recv(&seed_rho[0], 32);
    else {
        seed_rho = rand_bytes(32);
        SS.send(seed_rho.data(), 32);
        SS.flush();
    }
    auto td = clk::now();
    std::vector<PrimeChallenge> PC = derive_challenge(st, L, seed_rho, digest);
    PS.t_derive = secs(td);
    const int W  = st.W;
    const u64 WM = (1ULL << W) - 1;
    size_t np    = L.primes.size();
    // linear forms S_lo, S_hi per prime (auth); prover also the exact integers
    std::vector<Auth> Slo(np), Shi(np);
    std::vector<i128> Slo_int(np, 0), Shi_int(np, 0);
    par_for(T, np, [&](size_t lo, size_t hi, int) {
        for (size_t j = lo; j < hi; ++j) {
            const PrimeChallenge& C = PC[j];
            u64 vlo = 0, mlo = 0, vhi = 0, mhi = 0;
            i128 ilo = 0, ihi = 0;
            auto add_term = [&](u64 c, const Auth& a, i64 wint) {
                u64 clo = c & WM, chi = c >> W;
                mlo = fadd(mlo, fmul(clo, a.m));
                mhi = fadd(mhi, fmul(chi, a.m));
                if (prover) {
                    vlo = fadd(vlo, fmul(clo, a.v));
                    vhi = fadd(vhi, fmul(chi, a.v));
                    ilo += (i128)clo * wint;
                    ihi += (i128)chi * wint;
                }
            };
            for (uint32_t n = 0; n < N; ++n) add_term(C.cs[n], As[n], prover ? (i64)(*s_in)[n] : 0);
            for (size_t u = 0; u < L.primes[j].uses.size(); ++u) {
                int k = L.primes[j].uses[u].first;
                const auto& r = C.r[u];
                for (uint32_t n = 0; n < N; ++n)
                    add_term(r[n], Ae[(size_t)k * N + n], prover ? (*e_in)[(size_t)k * N + n] : 0);
            }
            Slo[j] = {vlo, mlo}, Shi[j] = {vhi, mhi};
            Slo_int[j] = ilo, Shi_int[j] = ihi;
        }
    });
    // prover: quotient k and carry c per prime, committed as offset bits
    std::vector<u64> w2(L.n_total - L.n_phase1, 0);
    if (prover) {
        for (size_t j = 0; j < np; ++j) {
            const PrimeInfo& pi = L.primes[j];
            u64 q = pi.q, qlo = q & WM, qhi = q >> W;
            i128 t = (i128)PC[j].t, tlo = t & WM, thi = t >> W;
            i128 Sint = Slo_int[j] + (Shi_int[j] << W);
            i128 diff = Sint - t;
            i128 kq   = diff >= 0 ? diff / (i128)q : -((-diff + (i128)q - 1) / (i128)q);   // floor
            i128 X    = Slo_int[j] - tlo - kq * (i128)qlo;
            i128 c    = X >= 0 ? X >> W : -((-X + (i128)WM) >> W);                         // floor(X / 2^W)
            u64 ko = (u64)(kq + ((i128)1 << (pi.nbk - 1)));
            u64 co = (u64)(c + ((i128)1 << (pi.nbc - 1)));
            size_t o = pi.off - L.n_phase1;
            for (int b = 0; b < pi.nbk; ++b) w2[o + b] = (ko >> b) & 1;
            for (int b = 0; b < pi.nbc; ++b) w2[o + pi.nbk + b] = (co >> b) & 1;
            (void)thi;
            (void)qhi;
        }
    }
    SS.commit(S, w2, w2.size());
    PS.t_linear = secs(t2);

    // zero forms Z1, Z2 per prime
    std::vector<Auth> Z(2 * np);
    for (size_t j = 0; j < np; ++j) {
        const PrimeInfo& pi = L.primes[j];
        u64 q = pi.q, qlo = q & WM, qhi = q >> W, t = PC[j].t, tlo = t & WM, thi = t >> W;
        // k and c from bits
        Auth ka = const_auth(-((i64)1 << (pi.nbk - 1))), ca = const_auth(-((i64)1 << (pi.nbc - 1)));
        for (int b = 0; b < pi.nbk; ++b) {
            size_t idx = pi.off + b;
            u64 pw     = 1ULL << b;
            ka.m       = fadd(ka.m, fmul(pw, S.mac[idx]));
            if (prover) ka.v = fadd(ka.v, fmul(pw, S.val[idx]));
        }
        for (int b = 0; b < pi.nbc; ++b) {
            size_t idx = pi.off + pi.nbk + b;
            u64 pw     = 1ULL << b;
            ca.m       = fadd(ca.m, fmul(pw, S.mac[idx]));
            if (prover) ca.v = fadd(ca.v, fmul(pw, S.val[idx]));
        }
        Auth ctlo = const_auth(-(i64)tlo), cthi = const_auth(-(i64)thi);
        u64 W2    = 1ULL << W;
        // Z1 = S_lo - t_lo - qlo k - 2^W c
        Auth z1;
        z1.m = fsub(fsub(fadd(Slo[j].m, ctlo.m), fmul(qlo, ka.m)), fmul(W2, ca.m));
        z1.v = prover ? fsub(fsub(fadd(Slo[j].v, ctlo.v), fmul(qlo, ka.v)), fmul(W2, ca.v)) : 0;
        // Z2 = S_hi - t_hi - qhi k + c
        Auth z2;
        z2.m = fadd(fsub(fadd(Shi[j].m, cthi.m), fmul(qhi, ka.m)), ca.m);
        z2.v = prover ? fadd(fsub(fadd(Shi[j].v, cthi.v), fmul(qhi, ka.v)), ca.v) : 0;
        Z[2 * j] = z1, Z[2 * j + 1] = z2;
    }

    // ---------------------------------------------------------------- phase 3: batched polynomial check
    auto t3 = clk::now();
    std::string seed_chi(32, '\0');
    if (prover) SS.recv(&seed_chi[0], 32);
    else {
        seed_chi = rand_bytes(32);
        SS.send(seed_chi.data(), 32);
        SS.flush();
    }
    const int D = L.D;
    size_t nvar = L.n_total;
    int ncons   = (st.B2e > 0 ? K : 0) + (st.Hs > 0 ? 1 : 0);
    std::vector<u64> chi = xof_field("VFR-ZK-chi|" + digest + "|" + seed_rho + "|" + seed_chi, nvar + ncons);
    // radix of every committed value
    auto radix_of = [&](size_t idx) -> int {
        if (idx < L.off_dig) return 3;
        if (idx < L.off_ye) return st.digits[((idx - L.off_dig) / N) % nd].radix;
        return 2;
    };
    // Delta powers and v Delta for the verifier
    std::vector<u64> dpow(D + 1, 1);
    for (int h = 1; h <= D; ++h) dpow[h] = fmul(dpow[h - 1], Delta);
    std::vector<u64> mask_coef;   // prover: masked A'; verifier: received
    std::vector<emp::AuthValueFp> mvole;
    SS.raw(mvole, D - 1);
    std::vector<u64> zmac(2 * np);

    if (prover) {
        // A(X) = sum_i chi_i prod_{v<r_i} ((x_i - v) X - M_i) X^{D - r_i} + sum_cons chi_c h_c(X) X^{D-2}
        std::vector<std::vector<u64>> Apart(T, std::vector<u64>(D + 1, 0));
        par_for(T, nvar, [&](size_t lo, size_t hi, int tid) {
            std::vector<u64>& A = Apart[tid];
            u64 P[80];
            for (size_t i = lo; i < hi; ++i) {
                int r = radix_of(i);
                u64 x = S.val[i], M = S.mac[i], mM = fneg(M);
                // P(X) = prod_v ((x - v) X - M), degree r
                P[0]  = 1;
                int deg = 0;
                for (int v = 0; v < r; ++v) {
                    u64 a1 = fsub(x, (u64)v);   // coefficient of X in the factor
                    P[deg + 1] = fmul(P[deg], a1);
                    for (int h = deg; h >= 1; --h) P[h] = fadd(fmul(P[h], mM), fmul(P[h - 1], a1));
                    P[0] = fmul(P[0], mM);
                    ++deg;
                }
                int sh = D - r;
                u64 c  = chi[i];
                for (int h = 0; h <= r; ++h) A[h + sh] = fadd(A[h + sh], fmul(c, P[h]));
            }
        });
        std::vector<u64> A(D + 1, 0);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h <= D; ++h) A[h] = fadd(A[h], Apart[t][h]);
        // l2 constraints: sum_n (e_n X - M_n)^2 + (y X - M_y) X - B2 X^2, times X^{D-2}
        auto add_l2 = [&](const Auth* vals, size_t cnt, size_t yoff, int nby, i64 B2, u64 c) {
            u64 c2 = 0, c1 = 0, c0 = 0;
            for (size_t n = 0; n < cnt; ++n) {
                c2 = fadd(c2, fmul(vals[n].v, vals[n].v));
                c1 = fsub(c1, fmul(2, fmul(vals[n].v, vals[n].m)));
                c0 = fadd(c0, fmul(vals[n].m, vals[n].m));
            }
            u64 yv = 0, ym = 0;
            for (int b = 0; b < nby; ++b) {
                yv = fadd(yv, fmul(1ULL << b, S.val[yoff + b]));
                ym = fadd(ym, fmul(1ULL << b, S.mac[yoff + b]));
            }
            c2 = fsub(fadd(c2, yv), f_from_i64(B2));
            c1 = fsub(c1, ym);
            int sh = D - 2;
            A[sh]     = fadd(A[sh], fmul(c, c0));
            A[sh + 1] = fadd(A[sh + 1], fmul(c, c1));
            A[sh + 2] = fadd(A[sh + 2], fmul(c, c2));
        };
        int ci = 0;
        if (st.B2e > 0)
            for (int k = 0; k < K; ++k, ++ci)
                add_l2(&Ae[(size_t)k * N], N, L.off_ye + (size_t)k * L.nby_e, L.nby_e, st.B2e, chi[nvar + ci]);
        if (st.Hs > 0) add_l2(As.data(), N, L.off_ys, L.nby_s, st.Hs, chi[nvar + ci]);
        // A[D] = sum chi f(w) must be 0 for an honest prover; it is not sent
        mask_coef.assign(D, 0);
        for (int h = 0; h < D; ++h) mask_coef[h] = A[h];
        for (int j = 0; j + 1 < D; ++j) {   // mask m(X) = sum_j (rho_j X - M_j) X^j
            mask_coef[j]     = fsub(mask_coef[j], mvole[j].mac);
            mask_coef[j + 1] = fadd(mask_coef[j + 1], mvole[j].val);
        }
        for (size_t j = 0; j < 2 * np; ++j) zmac[j] = Z[j].m;
        SS.send(mask_coef.data(), D * 8);
        SS.send(zmac.data(), zmac.size() * 8);
        SS.flush();
        SS.vole_end();
        char verdict = 0;
        SS.recv(&verdict, 1);
        PS.accepted = verdict == 1;
        PS.reason   = PS.accepted ? "accepted" : "rejected by the verifier";
    }
    else {
        mask_coef.resize(D);
        SS.recv(mask_coef.data(), D * 8);
        SS.recv(zmac.data(), zmac.size() * 8);
        SS.vole_end();
        bool canon = true;
        for (auto v : mask_coef) canon &= v < P61;
        for (auto v : zmac) canon &= v < P61;
        // B = sum_i chi_i prod_v (-K_i - v Delta) Delta^{D - r_i} + ...
        std::vector<u64> Bpart(T, 0);
        std::vector<u64> vD(65);
        for (int v = 0; v <= 64; ++v) vD[v] = fmul((u64)v, Delta);
        par_for(T, nvar, [&](size_t lo, size_t hi, int tid) {
            u64 acc = 0;
            for (size_t i = lo; i < hi; ++i) {
                int r   = radix_of(i);
                u64 mK  = fneg(S.mac[i]);
                u64 pr  = 1;
                for (int v = 0; v < r; ++v) pr = fmul(pr, fsub(mK, vD[v]));
                acc = fadd(acc, fmul(chi[i], fmul(pr, dpow[D - r])));
            }
            Bpart[tid] = acc;
        });
        u64 B = 0;
        for (int t = 0; t < T; ++t) B = fadd(B, Bpart[t]);
        auto add_l2 = [&](const Auth* vals, size_t cnt, size_t yoff, int nby, i64 B2, u64 c) {
            u64 acc = 0;
            for (size_t n = 0; n < cnt; ++n) acc = fadd(acc, fmul(vals[n].m, vals[n].m));   // (-K)^2
            u64 ym = 0;
            for (int b = 0; b < nby; ++b) ym = fadd(ym, fmul(1ULL << b, S.mac[yoff + b]));
            acc = fsub(acc, fmul(ym, Delta));                     // (-K_y) Delta
            acc = fsub(acc, fmul(f_from_i64(B2), dpow[2]));       // - B2 Delta^2
            B   = fadd(B, fmul(c, fmul(acc, dpow[D - 2])));
        };
        int ci = 0;
        if (st.B2e > 0)
            for (int k = 0; k < K; ++k, ++ci)
                add_l2(&Ae[(size_t)k * N], N, L.off_ye + (size_t)k * L.nby_e, L.nby_e, st.B2e, chi[nvar + ci]);
        if (st.Hs > 0) add_l2(As.data(), N, L.off_ys, L.nby_s, st.Hs, chi[nvar + ci]);
        // mask: m(Delta) = sum_j (-K_j) Delta^j
        for (int j = 0; j + 1 < D; ++j) B = fsub(B, fmul(mvole[j].mac, dpow[j]));
        u64 rhs = 0;
        for (int h = 0; h < D; ++h) rhs = fadd(rhs, fmul(mask_coef[h], dpow[h]));
        bool poly_ok = canon && (B == rhs);
        bool zero_ok = true;
        for (size_t j = 0; j < 2 * np; ++j) zero_ok &= (zmac[j] == Z[j].m);
        PS.accepted = poly_ok && zero_ok;
        PS.reason   = PS.accepted ? "accepted" : (!poly_ok ? "polynomial (range / norm) check failed" : "linear (key relation) check failed");
        char verdict = PS.accepted ? 1 : 0;
        SS.send(&verdict, 1);
        SS.flush();
    }
    PS.t_poly = secs(t3);
    SS.close(fd, PS);
    PS.n_committed = L.n_total;
    PS.t_total     = secs(t0);
    return PS;
}

ProofStats run_prover(int fd, const Statement& st, const std::vector<int8_t>& s, const std::vector<i64>& e, bool strict) {
    return run(fd, st, true, &s, &e, strict);
}
ProofStats run_verifier(int fd, const Statement& st) { return run(fd, st, false, nullptr, nullptr, false); }

}  // namespace zk

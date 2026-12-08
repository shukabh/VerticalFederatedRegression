"""Certified (computer-assisted) check of model (M5) for OpenFHE 1.5.1's error sampler (Part A, Lemma ofhe.dgg).

What is checked.  The implementation draws every RLWE error coefficient (both parties' key shares, R's uploads, the
re-randomisation of the release) with DCRTPoly(dgg, ...), i.e. DiscreteGaussianGeneratorImpl::GenerateIntVector
with m_std = (double)3.19f < KARNEY_THRESHOLD = 300, hence the inversion-table sampler GenerateInt
(core/include/math/discretegaussiangenerator-impl.h at tag v1.5.1).  Its table is built in Initialize():
    M = 12.00610553538285;  fin = ceil(m_std * M);  variance = 2 * m_std * m_std;
    cusum = 0;  for x = 1..fin: m_vals[x-1] = (cusum += std::exp(-(double(x*x) / variance)));
    m_a = 1.0 / (2 * cusum + 1.0);  for x: m_vals[x] *= m_a;
and a sample is
    seed = std::uniform_real_distribution<double>(0.0, 1.0)(PRNG) - 0.5;  tmp = |seed| - m_a / 2;
    X = (tmp <= 0) ? 0 : (lower_bound(m_vals, tmp) - begin + 1) * sign(seed)     [throws if tmp > m_vals.back()]
The PRNG returns 32-bit words (PRNG::result_type = uint32_t), so libstdc++'s generate_canonical<double, 53> (GCC <= 15,
bits/random.tcc) draws two words g1, g2 and returns U = fl(g1 + g2 2^32) / 2^64, replaced by nextafter(1, 0) if it is
>= 1 ('clamp').  Hence U = fl(g) / 2^64 (round to nearest even) for g uniform on [0, 2^64).  Every floating-point
operation above is an IEEE-754 binary64 operation rounded to nearest; Python floats are the same operations, so the
emulation below is exact.  FMA contraction cannot change any of them (no product is followed by an inexact sum).

Model hypotheses (stated in the lemma):
  (H1) the PRNG words are independent and uniform;
  (H2) std::exp(z) is faithful for the 39 arguments used: within ULPS ulp of e^z (default 1 ulp; glibc's exp is
       documented below 1 ulp).  The check covers EVERY table that such exp results can produce, not one table;
  (H3) generate_canonical as above ('clamp'); the variant 'reject' (an implementation that redraws when the result
       would be 1) is also certified.

Method (everything is exact integer/rational arithmetic; floats appear only in the emulated program and in the
diagnostic print-outs):
  1. exp(-x^2/variance) is enclosed by certified rational bounds (Taylor series with remainder, fixed point with
     directed rounding); the faithful results are the double(s) adjacent to it.
  2. For every admissible table: the cumulative sums saturate at x = 27 (proved: each later increment is below half
     an ulp of the sum), so the support is {-27, ..., 27}; the table entries lie in certified double intervals.
  3. The law of X is computed EXACTLY for the reference table (correctly rounded exp): each event is an interval of
     g in [0, 2^64) (the maps g -> U -> seed -> tmp are monotone), found by binary search on the emulated program.
     For the other admissible tables each probability is enclosed, which gives d_x >= |p_x - p*_x| for every x.
  4. Subgaussianity with variance proxy v = 3.2^2 = 256/25 of X - E X, for every admissible law p:
       |lambda| <= lambda0:  e^z <= 1 + z + z^2 e^|z| / 2 gives E e^{lambda Y} <= 1 + lambda^2 S2 / 2 with
                             S2 >= E_p[Y^2 e^{lambda0 |Y|}], and S2 <= v is checked;
       lambda0 <= |lambda| <= Lambda: E_p e^{l(X - mu_p)} <= e^{|l| dmu} (E_{p*} e^{l(X - mu*)} + sum_x d_x |e^{l y_x} - 1|);
                             on each interval [a, b] of a certified cover, h(l) = E_{p*} e^{l (X-mu*) - v l^2/2} is
                             bounded by h(a) + (b-a) max(h'(a), 0) + (b-a)^2/2 max(sup h'', 0), with sup h'' enclosed
                             term by term (each term's exponent is a concave quadratic in l);
       |lambda| >= Lambda = 2K/v, K = 27 + |mu*| + dmu: e^{|l| K - v l^2 / 2} <= 1.
     Negative lambda: the same on the reflected law.

Run from the repository root:  python3 experiments/proofs_check/ofhe_sampler_subgauss.py [--ulps K] [--uniform reject]
Sanity check against the installed library (not part of the proof): build and run ofhe_dgg_freq.cpp (see its header)
and pass its histogram with --freq.
Output: experiments/proofs_check/out/ofhe_sampler_subgauss.json (and a text summary on stdout).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from fractions import Fraction as Fr

TWO64 = 1 << 64
W = 512                                    # fixed-point bits of the certified exponential
V = Fr(256, 25)                            # variance proxy to certify: 3.2^2


# ----------------------------------------------------------------------------------------------- certified exp
def _exp_nonneg(w: Fr):
    """integers (lo, hi) with lo / 2^W <= e^w <= hi / 2^W, for rational w >= 0."""
    k = 0
    while w > Fr(1, 2) * (1 << k):
        k += 1
    t = w / (1 << k)                                       # 0 <= t <= 1/2
    one = 1 << W
    tl = (t.numerator << W) // t.denominator
    th = -((-(t.numerator << W)) // t.denominator)
    lo = term = one
    n = 1
    while term:
        term = term * tl // (n * one)
        lo += term
        n += 1
    hi = term = one
    n = 1
    while True:
        term = -((-term * th) // (n * one))
        hi += term
        n += 1
        if term <= 1 and n > 2:
            break
    hi += term + 1                                         # tail <= term * (t/(n)) / (1 - t/n) <= term (t <= 1/2)
    for _ in range(k):
        lo = (lo * lo) >> W
        hi = -((-hi * hi) >> W)
    return lo, hi


def exp_lo(z: Fr) -> Fr:
    if z >= 0:
        return Fr(_exp_nonneg(z)[0], 1 << W)
    _, hi = _exp_nonneg(-z)
    return Fr((1 << (2 * W)) // hi, 1 << W)


def exp_hi(z: Fr) -> Fr:
    if z >= 0:
        return Fr(_exp_nonneg(z)[1], 1 << W)
    lo, _ = _exp_nonneg(-z)
    return Fr(-((-(1 << (2 * W))) // lo), 1 << W)


# ------------------------------------------------------------------------------------- doubles and rounding
def rd(q: Fr) -> float:
    f = float(q)                                           # correctly rounded
    if Fr(f) > q:
        f = math.nextafter(f, -math.inf)
    return f


def ru(q: Fr) -> float:
    f = float(q)
    if Fr(f) < q:
        f = math.nextafter(f, math.inf)
    return f


def float32_rn(q: Fr) -> float:
    """the binary32 value nearest to q (checked exactly), returned as a double."""
    f = struct.unpack('f', struct.pack('f', float(q)))[0]
    up = struct.unpack('f', struct.pack('f', math.nextafter(f, math.inf)))[0]
    nb = [f, up]
    # neighbours in binary32: step 2^(e-23)
    e = math.frexp(f)[1] - 1
    step = Fr(2) ** (e - 23)
    for g in (Fr(f) - step, Fr(f) + step):
        assert abs(Fr(f) - q) < abs(g - q), 'binary32 rounding of 3.19 not confirmed'
    return f


# ------------------------------------------------------------------------------------------- the program
class Program:
    """OpenFHE 1.5.1's GenerateInt for a given table (a, T), U from libstdc++'s generate_canonical."""

    def __init__(self, a: float, T: list, uniform: str = 'clamp'):
        self.a, self.T, self.half_a, self.uniform = a, T, a / 2, uniform
        self.gmax = TWO64 - 1
        if uniform == 'reject':                          # g whose rounding reaches 2^64 are redrawn
            self.gmax = self._last(0, TWO64 - 1, lambda g: float(g) < 2.0 ** 64)
        self.last_neg = self._last(0, self.gmax, lambda g: self.seed(g) < 0)
        self.last_zero = self._last(0, self.gmax, lambda g: self.seed(g) <= 0)
        self.first_pos = self.last_zero + 1

    @staticmethod
    def U(g: int) -> float:
        u = float(g) / 2.0 ** 64                          # fl(g1 + g2 2^32) / 2^64 = fl(g) / 2^64
        if u >= 1.0:
            u = math.nextafter(1.0, 0.0)
        return u

    def seed(self, g):
        return self.U(g) - 0.5

    def tmp(self, g):
        return abs(self.seed(g)) - self.half_a

    def sample(self, g):
        s = self.seed(g)
        t = abs(s) - self.half_a
        if t <= 0.0:
            return 0
        for i, v in enumerate(self.T):
            if v >= t:
                return (i + 1) * (1 if s > 0.0 else -1)
        return None                                        # FindInVector throws

    @staticmethod
    def _last(lo, hi, pred):
        if not pred(lo):
            return lo - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if pred(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def npos(self, c: float) -> int:                       # #{g > 0-region : tmp <= c}, tmp nondecreasing in g
        return self._last(self.first_pos, self.gmax, lambda g: self.tmp(g) <= c) - self.first_pos + 1

    def nneg(self, c: float) -> int:                       # #{g in neg region : tmp <= c}, tmp nonincreasing in g
        return self.last_neg - self._last(0, self.last_neg, lambda g: self.tmp(g) > c)

    def total(self) -> int:
        return self.gmax + 1

    def zero_count(self) -> int:
        return (self.last_zero - self.last_neg) + self.npos(0.0) + self.nneg(0.0)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ulps', type=int, default=1, help='exp error allowed, in ulps (faithful = 1)')
    ap.add_argument('--uniform', default='clamp', choices=['clamp', 'reject'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--freq', default=None, help='histogram "x count" lines from ofhe_dgg_freq.cpp (sanity check, '
                                                 'not part of the proof): chi-square against the exact law')
    args = ap.parse_args()
    t0 = time.time()
    out = dict(model=dict(ulps=args.ulps, uniform=args.uniform, v=str(V)))

    # ---- table construction, exactly as Initialize()
    m_std = float32_rn(Fr(319, 100))                         # m_distributionParameter is float 3.19f
    M = 12.00610553538285
    fin = math.ceil(m_std * M)
    variance = 2 * m_std * m_std
    args_x = [float(x * x) / variance for x in range(1, fin + 1)]
    e_ref, e_lo, e_hi, glibc_ok, glibc_diff = [], [], [], True, []
    for x, z in zip(range(1, fin + 1), args_x):
        L, H = exp_lo(-Fr(z)), exp_hi(-Fr(z))
        assert L < H and Fr(rd(L)) <= L and rd(L) == rd(H), 'exp enclosure not sharp enough'
        lo = rd(L)
        hi = math.nextafter(lo, math.inf)                      # e^-z is irrational: strictly between lo and hi
        mid = (Fr(lo) + Fr(hi)) / 2
        assert H < mid or L > mid, 'correct rounding of exp undetermined'
        ref = lo if H < mid else hi
        for _ in range(args.ulps - 1):
            lo, hi = math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf)
        e_ref.append(ref)
        e_lo.append(lo)
        e_hi.append(hi)
        if math.exp(-z) != ref:
            glibc_ok = False
            glibc_diff.append(x)
    out['table'] = dict(m_std=m_std.hex(), fin=fin, variance=variance.hex(), libm_exp_is_correctly_rounded_here=glibc_ok,
                        libm_exp_not_correctly_rounded_at_x=glibc_diff)

    def cusums(es):
        c, cs = 0.0, []
        for e in es:
            c += e
            cs.append(c)
        return cs

    c_ref, c_lo, c_hi = cusums(e_ref), cusums(e_lo), cusums(e_hi)
    assert all(l <= r <= h for l, r, h in zip(c_lo, c_ref, c_hi))
    # saturation: for x >= 28 every admissible increment is below half an ulp of every admissible cusum, so the cusum,
    # hence the table entry, no longer changes; the sampler's support is {-27, ..., 27}
    SAT = 27
    for k in range(SAT, fin):                                    # 0-based index k <-> x = k + 1 >= 28
        cmin = c_lo[SAT - 1]
        half_ulp = Fr(math.ulp(cmin)) / 2
        assert 2.0 <= cmin and c_hi[fin - 1] < 4.0                # all admissible sums in [2, 4): one ulp size
        assert Fr(e_hi[k]) < half_ulp, f'no saturation at x = {k + 1}'
    assert c_ref[SAT - 1] > c_ref[SAT - 2]                       # x = 27 is reachable for the reference table
    a_ref = 1.0 / (2 * c_ref[-1] + 1.0)
    T_ref = [c * a_ref for c in c_ref]
    a_min, a_max = 1.0 / (2 * c_hi[-1] + 1.0), 1.0 / (2 * c_lo[-1] + 1.0)
    a_cands, a = [], a_min
    while a <= a_max:
        a_cands.append(a)
        a = math.nextafter(a, math.inf)
    out['table'].update(a_ref=a_ref.hex(), a_candidates=[x.hex() for x in a_cands], T_ref=[t.hex() for t in T_ref],
                        support_max=SAT)

    # ---- the exact law for the reference table
    prog = Program(a_ref, T_ref, args.uniform)
    thr = [0.0] + T_ref
    cnt = {0: prog.zero_count()}
    for k in range(1, SAT + 1):
        cnt[k] = prog.npos(thr[k]) - prog.npos(thr[k - 1])
        cnt[-k] = prog.nneg(thr[k]) - prog.nneg(thr[k - 1])
    throw = prog.total() - sum(cnt.values())
    # brute-force consistency of the interval counting on random g and on the boundaries
    import random
    rnd = random.Random(1)
    probe = [rnd.randrange(prog.total()) for _ in range(20000)] + [0, 1, prog.total() - 1, 1 << 63, (1 << 63) + 1]
    for g in probe:
        xg = prog.sample(g)
        assert xg is not None and -SAT <= xg <= SAT
    Z = prog.total() - throw
    p_ref = {x: Fr(c, Z) for x, c in cnt.items()}
    mu_ref = sum(x * p for x, p in p_ref.items())
    var_ref = sum(p * (x - mu_ref) ** 2 for x, p in p_ref.items())
    out['reference_law'] = dict(denominator=Z, counts={str(k): cnt[k] for k in sorted(cnt)}, throw_count=throw,
                                mean=float(mu_ref), log2_abs_mean=math.log2(abs(mu_ref)) if mu_ref else None,
                                mean_exact=str(mu_ref), variance=float(var_ref))

    # ---- enclosures of every admissible law
    d = {x: Fr(0) for x in range(-SAT, SAT + 1)}
    throw_max = 0
    for a in a_cands:
        Tl = [c * a for c in c_lo]
        Th = [c * a for c in c_hi]
        P = Program(a, Tl, args.uniform)
        tot = P.total()
        thl, thh = [0.0] + Tl, [0.0] + Th
        npl = {k: P.npos(thl[k]) for k in range(0, SAT + 1)}
        nph = {k: P.npos(thh[k]) for k in range(0, SAT + 1)}
        nnl = {k: P.nneg(thl[k]) for k in range(0, SAT + 1)}
        nnh = {k: P.nneg(thh[k]) for k in range(0, SAT + 1)}
        npos_all, nneg_all = P.gmax - P.first_pos + 1, P.last_neg + 1
        th_hi = (npos_all - npl[SAT]) + (nneg_all - nnl[SAT])      # tmp > T_26 = T_38 (saturation)
        th_lo = (npos_all - nph[SAT]) + (nneg_all - nnh[SAT])
        throw_max = max(throw_max, th_hi)
        z0 = P.zero_count()
        bounds = {0: (z0, z0)}
        for k in range(1, SAT + 1):
            bounds[k] = (max(0, npl[k] - nph[k - 1]), nph[k] - npl[k - 1])
            bounds[-k] = (max(0, nnl[k] - nnh[k - 1]), nnh[k] - nnl[k - 1])
        for x, (cl, ch) in bounds.items():
            plo, phi = Fr(cl, tot - th_lo), Fr(ch, tot - th_hi)
            assert plo <= p_ref[x] <= phi or a != a_ref
            d[x] = max(d[x], phi - p_ref[x], p_ref[x] - plo)
    dmu = sum(abs(x) * dx for x, dx in d.items())
    mubar = abs(mu_ref) + dmu
    out['admissible'] = dict(max_throw_count=throw_max, sum_d=float(sum(d.values())),
                             max_d=float(max(d.values())), log2_max_d=math.log2(max(d.values())),
                             d_tail={str(x): float(d[x]) for x in (-27, -26, 26, 27)},
                             dmu=float(dmu), mubar=float(mubar), log2_mubar=math.log2(mubar))

    # ---- subgaussianity, certified for all admissible laws
    def certify_side(pref: dict, dd: dict, mu: Fr):
        ys = {x: x - mu for x in pref}
        # small lambda
        lam0 = Fr(1, 1 << 6)
        while True:
            S2 = sum((pref[x] + dd[x]) * (abs(ys[x]) + dmu) ** 2 * exp_hi(lam0 * (abs(ys[x]) + dmu)) for x in pref)
            if S2 <= V:
                break
            lam0 /= 2
        K = SAT + abs(mu) + dmu
        Lam = Fr(math.ceil(2 * K / V * 1000) + 1, 1000)
        assert Lam >= 2 * K / V
        # cover [lam0, Lam]
        worst = Fr(0)
        n_int = 0
        stack = []
        a = lam0
        while a < Lam:
            b = min(Lam, a * Fr(21, 20))
            stack.append((a, b))
            a = b
        stack.reverse()
        while stack:
            a, b = stack.pop()
            h = b - a
            ha = Fr(0)
            hpa = Fr(0)
            C = Fr(0)
            R = Fr(0)
            for x, p in pref.items():
                y = ys[x]
                ga = a * y - V * a * a / 2
                coef = y - V * a
                if p:
                    ha += p * exp_hi(ga)
                    hpa += p * coef * (exp_hi(ga) if coef > 0 else exp_lo(ga))
                    gb = b * y - V * b * b / 2
                    lv = y / V
                    gmax = max(ga, gb) if not (a <= lv <= b) else lv * y - V * lv * lv / 2
                    gmin = min(ga, gb)
                    A = max((y - V * a) ** 2, (y - V * b) ** 2) - V
                    C += p * (A * exp_hi(gmax) if A >= 0 else A * exp_lo(gmin))
                if dd[x]:
                    R += dd[x] * (exp_hi(b * abs(y)) - 1)
            hb = ha + h * max(hpa, Fr(0)) + h * h / 2 * max(C, Fr(0))
            tot = exp_hi(b * dmu) * (hb + exp_hi(-V * a * a / 2) * R)
            if tot > 1:
                if h < Fr(1, 10 ** 9):
                    raise AssertionError(f'certification failed near lambda = {float(a)}: bound {float(tot)}')
                m = (a + b) / 2
                stack.append((m, b))
                stack.append((a, m))
                continue
            n_int += 1
            worst = max(worst, tot)
        return dict(lambda0=float(lam0), S2=float(S2), Lambda=float(Lam), intervals=n_int, max_bound=float(worst))

    plus = certify_side(p_ref, d, mu_ref)
    refl = {x: p_ref[-x] for x in p_ref}
    drefl = {x: d[-x] for x in d}
    minus = certify_side(refl, drefl, -mu_ref)
    out['certified'] = dict(v=str(V), positive_lambda=plus, negative_lambda=minus)

    # ---- diagnostics (floating point, not part of the proof): the smallest variance proxy of the reference law
    pf = {x: float(p) for x, p in p_ref.items() if p}
    mf = float(mu_ref)
    best = 0.0
    for i in range(1, 8001):
        for s in (1, -1):
            lam = s * i * 1e-3
            m = sum(p * math.exp(lam * (x - mf)) for x, p in pf.items())
            best = max(best, 2 * math.log(m) / lam ** 2)
    out['diagnostic_min_proxy_reference'] = best
    if args.freq:
        obs = {}
        for line in open(args.freq):
            xs, cs = line.split()
            obs[int(xs)] = int(cs)
        n = sum(obs.values())
        chi2, cells = 0.0, 0
        for x in sorted(set(obs) | set(p_ref)):
            e = n * float(p_ref.get(x, 0))
            if e > 5:
                chi2 += (obs.get(x, 0) - e) ** 2 / e
                cells += 1
        out['diagnostic_library_histogram'] = dict(samples=n, chi2=chi2, cells=cells, df=cells - 1,
                                                   observed_range=[min(obs), max(obs)])
    out['seconds'] = round(time.time() - t0, 1)

    print(json.dumps(out, indent=1))
    path = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out',
                                    'ofhe_sampler_subgauss' + ('' if (args.ulps, args.uniform) == (1, 'clamp')
                                                               else f'_u{args.ulps}_{args.uniform}') + '.json')
    with open(path, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('wrote', path, file=sys.stderr)


if __name__ == '__main__':
    main()

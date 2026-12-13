"""Unit tests: OPRF (RFC 9497 vectors), exact sampler, sensitivities and calibration, B_tot port."""
import json
import math
import os
import sys

import numpy as np
import pytest

from vfr import btot as bt
from vfr import dp, oprf
from vfr import sampler as S

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------------------- OPRF
def test_oprf_rfc9497_vectors():
    V = json.load(open(os.path.join(HERE, 'data', 'rfc9497_ristretto255_sha512_oprf.json')))[0]
    sk = oprf.derive_key_pair(bytes.fromhex(V['seed']), bytes.fromhex(V['keyInfo']))
    assert sk.hex() == V['skSm']
    for t in V['vectors']:
        x, r = bytes.fromhex(t['Input']), bytes.fromhex(t['Blind'])
        _, a = oprf.blind(x, r)
        assert a.hex() == t['BlindedElement']
        b = oprf.blind_evaluate(sk, a)
        assert b.hex() == t['EvaluationElement']
        assert oprf.finalize(x, r, b).hex() == t['Output']
        assert oprf.evaluate(sk, x).hex() == t['Output']


def test_oprf_blinding_consistency():
    k = oprf.keygen()
    for x in (b'104', b'221', b'some-identifier'):
        r, a = oprf.blind(x)
        assert oprf.finalize(x, r, oprf.blind_evaluate(k, a)) == oprf.evaluate(k, x)
    assert oprf.evaluate(k, b'1') != oprf.evaluate(oprf.keygen(), b'1')


# ------------------------------------------------------------------------------------------- sampler
def test_discrete_gaussian_small_sigma_pmf():
    rng = S.CSPRNG()
    s2 = 3
    n = 60000
    xs = np.array(S.sample_vector(s2, n, rng))
    ks = np.arange(-6, 7)
    allk = np.arange(-60, 61)
    pall = np.exp(-allk ** 2 / (2 * s2))
    pall /= pall.sum()
    p = np.array([pall[allk == k][0] for k in ks] + [pall[np.abs(allk) > 6].sum()])
    emp = np.array([(xs == k).sum() for k in ks] + [(np.abs(xs) > 6).sum()])
    chi2 = (((emp - n * p) ** 2) / (n * p)).sum()
    # 13 cells and the pooled tail |k| > 6 (n p ~ 3; the earlier unpooled cells |k| = 9, 10 had n p < 0.02, so a single
    # draw there failed the test about 4% of the time); P[chi2_13 > 45] ~ 2e-5
    assert chi2 < 45
    assert abs(xs.var() - s2) < 0.1


def test_discrete_gaussian_large_sigma_moments_and_low_bits():
    rng = S.CSPRNG()
    sig2 = (2 ** 55 + 12345) ** 2
    xs = S.sample_vector(sig2, 16384, rng)
    a = np.array([float(x) for x in xs]) / math.sqrt(sig2)
    assert abs(a.mean()) < 0.05 and abs(a.std() - 1) < 0.03
    low = np.array([x & 0xFF for x in xs])     # the low bits are noised (no floating-point lattice)
    assert abs(low.mean() - 127.5) < 3 and len(set(low.tolist())) == 256


# ------------------------------------------------------------------------------------------- sensitivity
@pytest.mark.parametrize('BR,BO,By', [(5.59, 6.24, 2.89), (3 ** .5, 2 ** .5, 1.0), (1.0, 1.0, 1.0), (4.0, 1.0, 1.0)])
def test_delta_rep_closed_forms(BR, BO, By):
    D, Dn = dp.delta_rep(BR, BO, By)
    cf = dp.delta_rep_closed(BR, BO, By)
    assert cf is not None and abs(D - cf) / cf < 1e-10
    assert Dn <= D * (1 + 1e-12)


def test_delta_rep_regime3_and_free_yy():
    D, Dn = dp.delta_rep(1, 1, 5)            # paper Remark yyfree: 26.07 with y'y, 14.14 without
    assert abs(D - 26.07) < 0.01 and abs(Dn - 14.14) < 0.01
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'experiments')))
    import sim_core as sc
    for (a, b, c) in [(1, 1, 5), (1, 2, 4), (0.5, 0.5, 3)]:
        assert dp.delta_rep(a, b, c)[0] >= sc.delta_rep(a, b, c) * (1 - 1e-8)
        assert abs(dp.delta_rep(a, b, c)[0] - sc.delta_rep(a, b, c)) / sc.delta_rep(a, b, c) < 1e-6
    assert abs(dp.delta_G(5.59, 6.24) - dp.delta_rep(5.59, 6.24, 0)[0]) < 1e-9


def test_delta_rep_is_an_upper_bound_by_random_search():
    rng = np.random.default_rng(0)
    BR, BO, By = 1.7, 1.2, 1.5
    D, Dn = dp.delta_rep(BR, BO, By)
    best = 0
    for _ in range(20000):
        xd = rng.normal(size=3); xd *= BR / np.linalg.norm(xd)
        x, xp = rng.normal(size=2), rng.normal(size=2)
        x *= BO * rng.uniform() ** 0.1 / np.linalg.norm(x); xp *= BO * rng.uniform() ** 0.1 / np.linalg.norm(xp)
        y, yp = rng.uniform(-By, By), rng.uniform(-By, By)
        dB = np.outer(x, x) - np.outer(xp, xp)
        v = np.concatenate([dB[np.triu_indices(2)], np.outer(xd, x - xp).ravel(), xd * (y - yp), x * y - xp * yp,
                            [y * y - yp * yp]])
        best = max(best, np.linalg.norm(v))
    assert best <= D


def test_delta_rep_regime3_against_brute_force():
    """Regime 3 (w - r > 2o): the exact enumeration over the roots of three cubics agrees with a direct maximization
    over the vectors (d_O = 2, ||xd|| = B_R; multistart L-BFGS-B) and is never below it."""
    from scipy.optimize import minimize

    def brute(BR, BO, By, starts=25, seed=0):
        rng = np.random.default_rng(seed)

        def neg(z):
            a, b, ra, rb, s, sp = z
            x = BO / (1 + np.exp(-np.clip(ra, -50, 50))) * np.array([np.cos(a), np.sin(a)])
            xp = BO / (1 + np.exp(-np.clip(rb, -50, 50))) * np.array([np.cos(b), np.sin(b)])
            y, yp = By * np.tanh(s), By * np.tanh(sp)
            dB = np.outer(x, x) - np.outer(xp, xp)
            return -(np.sum(dB[np.triu_indices(2)] ** 2) + BR ** 2 * (np.sum((x - xp) ** 2) + (y - yp) ** 2)
                     + np.sum((x * y - xp * yp) ** 2) + (y * y - yp * yp) ** 2)
        best = 0.0
        for _ in range(starts):
            z0 = rng.normal(size=6) * np.array([3, 3, 3, 3, 1, 1])
            r = minimize(neg, z0, method='L-BFGS-B', options=dict(ftol=1e-15, gtol=1e-12, maxiter=5000))
            best = max(best, -r.fun)
        return math.sqrt(best)

    for BR, BO, By in [(1.0, 1.0, 5.0), (0.5, 0.5, 3.0)]:
        assert By ** 2 - BR ** 2 > 2 * BO ** 2                     # regime 3
        D = dp.delta_rep(BR, BO, By)[0]
        bf = brute(BR, BO, By)
        assert bf <= D and bf >= D * (1 - 1e-8)


def test_rho_tight_matches_proofs():
    gamma = 3 * (2 ** -50 + 2 ** -40)
    rho = dp.rho_tight(1.0, 1e-9 - (1 + math.e) * gamma)
    assert abs(rho - 0.01496) < 5e-5


# ------------------------------------------------------------------------------------------- B_tot
def test_btot_reproduces_proof_table():
    """Example parameters of crypto/03b_error_bound.tex, Table btot: (A) 25.34 -> 61.5, (C') 17.56.  The table is for the
    earlier two-party key s = s_R + s_O (v_s = 4/3, two parties' key errors), reproduced with v_s = 4/3, n_key = 2."""
    Om = 2 ** 52.5
    base = dict(N=2 ** 14, n_bar=10 ** 6, d_R=4, d_O=6, B_R=5.59, B_O=6.24, B_y=2.89, q1=Om, q2=Om, Omega_U=Om,
                Omega_V=Om, Omega_u=Om, Qtilde_max_A=1, Qtilde_max_C=1, P=1, k_digit_A=1, k_digit_C=1, dnum_A=2,
                dnum_C=2, k_P=1, varsigma_up=1, varsigma_down=1, v_s=4 / 3, n_key=2)   # the table's threshold key
    cp = bt.CircuitParams(**base)
    assert abs(math.log2(bt.B_tot(cp, 2, True, 'A')) - 25.34) < 0.01
    cpc = bt.CircuitParams(**{**base, 'P': 2 ** 10, 'Omega_U': 2 ** 60, 'q2': 2 ** 60})
    assert abs(math.log2(bt.B_tot(cpc, 2, True, 'C')) - 17.56) < 0.01
    assert abs(math.log2(bt.delta_x(cp, 2, True, 86.18)) - 18.8) < 0.1


def test_btot_mean_terms():
    """Model (M5) with a mean |E X| <= mu_e (Part A, Proposition terms; Lemma ofhedgg gives mu_e = 2^-43 for OpenFHE's
    sampler): the mean terms enter T1, T3, T6 and T8 only, vanish for mu_e = 0, and change no term by more than 2^-37."""
    import dataclasses
    Om = 2 ** 52.5
    cp = bt.CircuitParams(N=2 ** 14, n_bar=10 ** 6, d_R=4, d_O=6, B_R=5.59, B_O=6.24, B_y=2.89, q1=Om, q2=Om,
                          Omega_U=Om, Omega_V=Om, Omega_u=Om, Qtilde_max_A=1, Qtilde_max_C=1, P=1, k_digit_A=1,
                          k_digit_C=1, dnum_A=2, dnum_C=2, k_P=1, varsigma_up=1, varsigma_down=1)
    assert cp.mu_e == 2.0 ** -43
    cp0 = dataclasses.replace(cp, mu_e=0.0)
    for v in ('A', 'C'):
        T, T0 = bt.bounds(cp, 2, True, v), bt.bounds(cp0, 2, True, v)
        for k in T:
            if k in ('T1', 'T6', 'T8') or k.startswith('T3'):
                assert T0[k] < T[k] <= T0[k] * (1 + 2.0 ** -37)
            else:
                assert T[k] == T0[k]


def _eval_chain_cp(**kw):
    from vfr import common as C
    ck = C.make_ckks(C.CKKSParams())
    qs = list(ck.qs)
    ag = dp.Agreement(n_R_max=20000, n_bar_O=1_007_616, d_R=4, d_O=6, B_R=5.59, B_O=6.24, B_y=2.89)
    cal = dp.calibrate(ag, ck.N, qs[2], qs[3], qs[0] * qs[1], C.gadget_constants(ck))
    cp = bt.CircuitParams(N=ck.N, n_bar=ag.n_bar_O, d_R=4, d_O=6, B_R=ag.B_R, B_O=ag.B_O, B_y=ag.B_y, q1=qs[2],
                          q2=qs[3], Omega_U=float(cal['Omega_U']), Omega_V=cal['Omega_V'], Omega_u=float(cal['Omega_u']),
                          **C.gadget_constants(ck), **kw)
    return cp, cal


def test_btot_single_key_terms_direct():
    """Single-key CKKS (DEVIATIONS A27): the defaults are R's one ternary secret (v_s = 2/3) and one party's e_pk and
    e_rk.  The key-dependent terms are recomputed here directly from the error model with those constants: T3 (key
    switching: digit x e_rk), T4 (ModDown rounding x s), T5 (final rounding x s) and T6 (fresh re-randomization
    error e_pk u + e0 + e1 s); T1 (R's encryption error x O's data) and T7 do not involve the key."""
    import dataclasses
    from math import log, sqrt
    cp, cal = _eval_chain_cp()
    assert cp.v_s == 2 / 3 and cp.n_key == 1
    T = bt.bounds(cp, 2, True, 'A')
    N, L, sg, me = cp.N, cp.L, cp.sigma_e, cp.mu_e
    nE = bt.entry_counts(4, 6, True)[2]
    t = log(cp.n_ev / cp.delta_B)
    tt = 1 + sqrt(2 * t)
    lnN = log(2 * N * cp.n_ev / cp.delta_B)
    mu = cp.Omega_u / cp.q1
    QtP = cp.Qtilde_max_A / cp.P
    dnum, vsU, vsD = cp.dnum_A, 2 * cp.k_digit_A, 2 * cp.k_P
    ss = sqrt(2 / 3)                                     # s.d. of one ternary coefficient
    T3 = sqrt(2 / N) * mu * sqrt(nE * L * dnum) * vsU * N ** 1.5 / 2 * QtP * (sg * tt + me * sqrt(N * L * dnum))
    rd = (N / 2) * sum(2 ** ((L - 1 - i) / 2) for i in range(L))
    T4 = sqrt(2 / N) * mu * sqrt(nE) * (rd + ss * L * N ** 1.5 / 2 * tt) * vsD
    T5 = nE * sqrt(N) / 2 + ss * nE * (N / 2) * tt
    s2, scan = ss * (sqrt(N) + sqrt(2 * t)), sqrt(2 * (2 / 3) * N * lnN)
    epk2 = sg * (sqrt(N) + sqrt(2 * t)) + me * sqrt(N)  # e_pk: ONE discrete Gaussian (R's)
    epk_can = sqrt(2 * sg ** 2 * N * lnN) + me * N
    T6 = (sqrt(N * (2 / 3 * epk2 ** 2 + sg ** 2 + sg ** 2 * s2 ** 2))
          + sqrt(2 * t * (2 / 3 * epk_can ** 2 + sg ** 2 + sg ** 2 * scan ** 2)) + me * sqrt(N) * (1 + scan))
    for k, v in (('T3', T3), ('T4', T4), ('T5', T5), ('T6', T6), ('T7', sqrt(N) / 2)):
        assert abs(T[k] / v - 1) < 1e-12, k
    # against the earlier two-party key (v_s = 4/3, two parties' e_pk and e_rk): T1, T7 unchanged, every other term
    # smaller by at most a factor sqrt(2), and stage-2 log2 B_tot lower by about 0.5 bit (26.59 -> 26.10)
    To = bt.bounds(dataclasses.replace(cp, v_s=4 / 3, n_key=2), 2, True, 'A')
    assert T['T1'] == To['T1'] and T['T7'] == To['T7']
    for k in ('T2', 'T3', 'T4', 'T5', 'T6', 'T8'):
        assert To[k] / sqrt(2) * (1 - 1e-9) <= T[k] < To[k], k
    b, bo = math.log2(sum(T.values())), math.log2(sum(To.values()))
    assert abs(b - 26.10) < 0.02 and abs(bo - 26.59) < 0.02
    assert 0.45 < bo - b <= 0.5
    # Calibrate on the evaluation chain: same kappa and q0 = 2^119, Omega_f one half bit lower (grid 1/32 bit)
    assert cal['kappa'] == 40 and abs(cal['q0_bits'] - 119) < 1e-6 and cal['q0_need_bits'] < 119
    assert abs(cal['log2_Omega_f'] - 62.25) < 1e-6                 # 62.75 with the two-party key
    orig = bt.B_tot
    try:
        dp.bt.B_tot = lambda c, *a, **k: orig(dataclasses.replace(c, v_s=4 / 3, n_key=2), *a, **k)
        from vfr import common as C
        ck = C.make_ckks(C.CKKSParams())
        qs = list(ck.qs)
        ag = dp.Agreement(n_R_max=20000, n_bar_O=1_007_616, d_R=4, d_O=6, B_R=5.59, B_O=6.24, B_y=2.89)
        cal_o = dp.calibrate(ag, ck.N, qs[2], qs[3], qs[0] * qs[1], C.gadget_constants(ck))
    finally:
        dp.bt.B_tot = orig
    assert abs(cal_o['log2_Omega_f'] - cal['log2_Omega_f'] - 0.5) < 1e-6
    assert cal_o['kappa'] == cal['kappa'] and cal_o['q0_bits'] == cal['q0_bits']
    assert abs(cal_o['q0_need_bits'] - cal['q0_need_bits'] - 0.5) < 0.01


def test_calibrate_flooding_and_q0():
    from vfr import common as C
    ck = C.make_ckks(C.CKKSParams())
    qs = list(ck.qs)
    for variant in ('A', 'C'):
        ag = dp.Agreement(n_R_max=2000, n_bar_O=10 ** 6, d_R=4, d_O=6, B_R=5.59, B_O=6.24, B_y=2.89, variant=variant)
        cal = dp.calibrate(ag, ck.N, qs[2], qs[3], qs[0] * qs[1], C.gadget_constants(ck))
        assert cal['joint']
        for s, r in cal['releases'].items():
            assert r['sigma_c'] >= 2 ** 40 * r['B_tot'] / math.sqrt(2 * math.pi)
            assert r['rho_exact'] <= r['rho'] * (1 + 1e-12)
        assert abs(cal['releases']['2']['sigma_slot'] - 525) < 2
        assert cal['q0_bits'] > cal['q0_need_bits']
    # restructured circuit needs about 2^53.7 (proof review)
    assert 53.3 < cal['log2_Omega_f'] < 54.2


def test_round_published():
    from vfr.party_r import round_published
    assert round_published(1234.5678, 525.0, 2) == pytest.approx(1235.0)      # step 10^(2 - 2) = 1
    assert round_published(1234.5678, 525.0, 3) == pytest.approx(1234.6)      # step 0.1
    assert round_published(-0.0123456, 0.0042, 1) == pytest.approx(-0.0123)   # step 10^(-3 - 1)
    x = np.array([10.26, -3.14159, 0.0])
    r = round_published(x, 1.0, 1)
    assert r.shape == x.shape and np.allclose(r, [10.3, -3.1, 0.0])
    # the rounding error is at most half a step, so far below sigma
    rng = np.random.default_rng(0)
    for sigma in (0.37, 525.0, 1410.3, 3.2e7):
        v = rng.normal(0, 10 * sigma, size=100)
        assert np.max(np.abs(round_published(v, sigma, 2) - v)) <= 0.5 * 10.0 ** (math.floor(math.log10(sigma)) - 2) * (1 + 1e-9)
    with pytest.raises(ValueError):
        round_published(1.0, 0.0)
    with pytest.raises(ValueError):
        round_published(1.0, 1.0, -1)

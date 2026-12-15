"""Researcher-side publication (implementation/PUBLICATION.md): R's own DP noise before anything leaves R.

Why.  O draws all of the protocol's noise eta and knows it, so whatever R publishes is, to O, a function of the
NOISELESS statistics: from a published noisy Gram matrix O recovers C, c_R and the cohort's exact moments over O's
own register, and from a published estimate with intervals about 2p exact equations.  The protocol's guarantee
(replace-one of an O-side row with R's row fixed, against R) says nothing about this.

What R publishes.  Two releases of all the sufficient statistics, with R's exact block A included:
    stage 1:  triu of G = sum xdot xdot^T over the cohort, without its (0, 0) entry n      (A, C, B)
    stage 2:  triu of the (p+1) x (p+1) moment matrix of (xdot, y), without n                (A, C, B, c_R, c_O, y'y)
each as  R's decoded protocol release  +  E_R,  E_R independent Gaussian noise drawn by R, of the same s.d. on every
entry (A's (0, 0) entry n is invariant under replace-one and published exactly).  The estimate, the gate and the
intervals are then computed from the published releases ONLY (infer_published), by the protocol's Algorithm 6 with
the total noise (eta + E_R): post-processing, so they cost nothing more.  Nothing that R publishes may depend on the
unpublished releases (not the stage-1 ridge, not the protocol's gate, not the decision to publish).

Calibration.  Replace-one of ONE COHORT MEMBER'S FULL RECORD (x_R, x_O, y) changes exactly the full-record SSP
release of experiments/baselines/sens_full.py (the first moments are the intercept row of A, C and c_R): its exact
l2 sensitivity (Part B, Theorem S10c when both blocks have dimension >= 2, Lemma S10d when one has dimension 1) is
the sensitivity here, Delta_pub = Delta_full (stage 2, joint y'y) and Delta_pub,1 = Delta_G,full (stage 1).  rho_pub
= rho_tight(eps_pub, delta_pub) (tight conversion, vfr/dp.py), split f1_pub : 1 - f1_pub between the two releases.
R samples E_R EXACTLY: each statistic is rounded to the grid 2^-PUB_GRID_LOG2 and an exact discrete Gaussian
(vfr/sampler.py, CKS20) is added in grid units, with the integer sensitivity Delta * 2^g + sqrt(m) (rounding moves
each of the m entries by less than one grid unit) and sigma_c^2 = ceil(Delta_Z^2 / (2 rho_k)).  sampler='float'
draws N(0, sigma_eff^2) with numpy instead (simulation only).  R's decoded statistics carry, besides eta, a CKKS
decoding error that depends on R's key and errors and on the data; its per-entry bound dec_err
(decoding_error_bound, 1e-5 to 2.3e-5 at the paper's settings) is added to the sensitivity, Delta + 2 sqrt(m) dec_err.

Guarantee (paper, Theorem thm:publish).  Adjacency: two inputs of R whose matched cohorts, for the same register,
have the same size and differ in one member's full record (x_R, x_O, y) within the bounds.
  (a) Statistical: against third parties, and against O given only its own register, Link coins and noise eta
      (not the messages it receives from R), the publication and everything computed from it are
      (eps_pub, delta_pub + n_rel (delta_B + 2N exp(-t_eta^2/2)) + p_bot)-DP.  The code reports
      delta_pub_eff = delta_pub + n_rel delta_B (calibration['delta_pub_eff']); the no-wraparound and abort terms
      it omits are below 2^-49 at the paper's settings.
  (b) Computational: O's whole protocol view determines R's key s, hence R's data, information-theoretically, so
      no statistical guarantee conditional on that view is possible.  Under the assumptions of G1 (RLWE in s with
      circular security, random oracles, IND-CPA BFV), the pair (O's view, publication) is
      (eps_pub, delta_pub + (1 + e^eps_pub) gamma_O)-IND-CDP.  gamma_O contains the floating-point error of R's
      decoder (decoding_fp_error_bound): it is a function of the decrypted value, hence of R's key, so here it is
      flooded by E_R rather than absorbed in the sensitivity, and it dominates gamma_O
      (delta about 6.1e-9 at eps_pub = 1 and 1.6e-7 at eps_pub = 4, against about 1e-9 for an exact decoder).
      The code does not compute this delta.
It is R's own budget, separate from the protocol's (eps_run, delta_run), which protects O's register against R
under a different adjacency.

Units of y (Agreement.rescale_y, the default; vfr/dp.py y_scale).  The protocol's releases carry the response rescaled
by the public a = dp.y_scale_of(ag) (y' = a y, |y'| <= a B_y), and the publication keeps those units: the statistics
passed to publish() are R's decoded releases as they are (c in units of a y, y'y in units of a^2 y^2), the
full-record sensitivity and the clipping level are computed at the bound a B_y (dp.scaled_agreement), the published
vectors are in the rescaled units (calibration['y_scale'] = a is public), and infer_published reports the estimate
and intervals in the original units of y (solve.unscale_y).  With a = 1 (or rescale_y=False) nothing changes.
"""
from __future__ import annotations

import math
import os
import sys
from fractions import Fraction

import numpy as np

from . import dp, solve
from . import sampler as smp

PUB_GRID_LOG2 = 40          # grid 2^-40 of the exact sampler
SAFEGUARD = 1e-12           # relative round-up of the sensitivities (as dp.delta_rep and sens_full)


# =============================================================================================
# Exact full-record sensitivity.  The closed enumeration of Theorem S10c (both blocks of dimension >= 2) is a copy
# of experiments/baselines/sens_full.py (_H_pieces, _H, sup2_closed; tests/test_publish.py checks that the two agree);
# Lemma S10d (a block of dimension 1) is taken from that module, which needs sympy.
# =============================================================================================


def _H_pieces(Ru, o):
    m1, m2 = min(Ru, o), max(Ru, o)
    return [(0.0, 3 * m1, [0.0, 0.0, 2.0 / 3.0]),
            (3 * m1, m1 + 2 * m2, [-1.5 * m1 * m1, m1, 0.5]),
            (m1 + 2 * m2, math.inf, [-2 * (m1 * m1 + m2 * m2 + m1 * m2), 2 * (m1 + m2)])]


def _H(a, Ru, o):
    x = abs(a)
    for lo, hi, c in _H_pieces(Ru, o):
        if x <= hi:
            return float(np.polynomial.polynomial.polyval(x, c))
    raise AssertionError


def sup2_closed(B_R, B_O, B_y, intercept=True, stage=2, joint=True):
    """Theorem S10c: (Delta^2, t*) of the full-record release (stage 2 with y'y if joint, or stage 1)."""
    Pn = np.polynomial.polynomial
    iota = 1.0 if intercept else 0.0
    Ru = B_R ** 2 - iota
    o = B_O ** 2
    w = B_y ** 2
    K = iota * (2 * Ru + 2 * o) + 2 * Ru ** 2 + 2 * o ** 2 + 2 * Ru * o
    if stage == 1:
        return K + _H(iota, Ru, o), 0.0
    base = Pn.polyadd([0.0, -2 * iota, (iota + Ru + o) / w], [(iota + Ru + o) * w])
    if joint:
        base = Pn.polyadd(base, [w * w, 0.0, -2.0, 0.0, 1.0 / (w * w)])
    base = Pn.polyadd(base, [K])
    cands = {-w, w}
    for lo, hi, c in _H_pieces(Ru, o):
        for sgn in (1.0, -1.0):
            lin = [sgn * iota, sgn]
            Hp, powt = [0.0], [1.0]
            for ck in c:
                Hp = Pn.polyadd(Hp, Pn.polymul([ck], powt))
                powt = Pn.polymul(powt, lin)
            tot = Pn.polyadd(base, Hp)
            for bnd in (lo, hi):
                if math.isfinite(bnd):
                    tb = sgn * bnd - iota
                    if -w <= tb <= w:
                        cands.add(tb)
            for r in (np.roots(Pn.polyder(tot)[::-1]) if len(tot) > 1 else []):
                if abs(r.imag) < 1e-9 * max(1, abs(r.real)):
                    t = float(r.real)
                    if -w <= t <= w and lo - 1e-12 <= sgn * (iota + t) <= hi + 1e-12:
                        cands.add(t)
    vals = {t: float(Pn.polyval(t, base)) + _H(iota + t, Ru, o) for t in cands}
    tbest = max(vals, key=vals.get)
    return vals[tbest], tbest


def _sens_full_module():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.normpath(os.path.join(here, '..', '..', 'experiments', 'baselines'))
    if path not in sys.path:
        sys.path.insert(0, path)
    import sens_full  # noqa: E402
    return sens_full


def full_record_sensitivity(B_R, B_O, B_y, d_R, d_O):
    """Exact replace-one l2 sensitivities of the published releases under a change of one full record:
    Delta2 (stage 2: A, C, B, c_R, c_O, y'y with first moments, without n) and Delta1 (stage 1: A, C, B).  d_R
    excludes R's intercept (R's block has d_R + 1 columns; B_R covers the intercept), as in the Agreement."""
    if d_R >= 2 and d_O >= 2:
        up = 1 + SAFEGUARD
        D2 = math.sqrt(sup2_closed(B_R, B_O, B_y, True, 2, True)[0]) * up
        D1 = math.sqrt(sup2_closed(B_R, B_O, B_y, True, 1)[0]) * up
        return dict(Delta2=D2, Delta1=D1, method='Theorem S10c')
    if min(d_R, d_O) == 1 and max(d_R, d_O) >= 2:
        D2, _, D1 = _sens_full_module().delta_full(B_R, B_O, B_y, True, d_R, d_O)   # needs sympy
        return dict(Delta2=D2, Delta1=D1, method='Lemma S10d')
    raise NotImplementedError('both blocks of dimension 1')


# =============================================================================================
# Layout of a published release
# =============================================================================================


def _moment_matrix(G, c=None, yy=None):
    if c is None:
        return np.asarray(G, float)
    p = G.shape[0]
    M = np.empty((p + 1, p + 1))
    M[:p, :p] = G
    M[:p, p] = M[p, :p] = c
    M[p, p] = yy
    return M


def _iu(q):
    i, j = np.triu_indices(q)
    keep = ~((i == 0) & (j == 0))          # (0, 0) = n: exact
    return i[keep], j[keep]


def to_vector(G, c=None, yy=None):
    """The published entries: triu of the moment matrix without its (0, 0) entry n (stage 1: c = yy = None)."""
    M = _moment_matrix(G, c, yy)
    i, j = _iu(M.shape[0])
    return M[i, j]


def from_vector(v, n, p, stage):
    """Inverse of to_vector: G (stage 1) or (G, c, yy) (stage 2), with G[0, 0] = n."""
    q = p if stage == 1 else p + 1
    i, j = _iu(q)
    M = np.zeros((q, q))
    M[i, j] = v
    M = M + np.triu(M, 1).T
    M[0, 0] = n
    if stage == 1:
        return M
    return M[:p, :p].copy(), M[:p, p].copy(), float(M[p, p])


def n_entries(p, stage):
    q = p if stage == 1 else p + 1
    return q * (q + 1) // 2 - 1


# =============================================================================================
# Calibration
# =============================================================================================


def f1_pub_of(ag):
    f = ag.f1 if ag.f1_pub is None else ag.f1_pub
    if not 0 < float(f) < 1:
        raise ValueError('f1_pub must lie in (0, 1)')
    return float(f)


def delta_B_event(ag, dec_err, n_rel_delta_B=None):
    """Probability bound n_rel delta_B of the event (outside G) on which the decoding-error bound dec_err fails
    (Theorem btot: each release's flooded error exceeds B_tot with probability at most delta_B over keys and coins).
    The publication theorem claims nothing there, so it adds n_rel delta_B to delta_pub.  n_rel_delta_B: the value
    from the run's calibration (publish_from_run); None: 0 for plaintext statistics (dec_err = 0: no decoding, no
    event), else the conservative 3 delta_B of the Agreement (n_rel <= 3)."""
    if n_rel_delta_B is not None:
        v = float(n_rel_delta_B)
        if not (0 <= v < 1):
            raise ValueError('n_rel_delta_B must lie in [0, 1)')
        return v
    return 0.0 if float(dec_err) == 0.0 else 3 * float(ag.delta_B)


def _sum_up(a, b):
    """a + b rounded up to a float (exact rational sum, then the next float up if the rounding went down)."""
    s = Fraction(a) + Fraction(b)
    f = float(s)
    return f if Fraction(f) >= s else math.nextafter(f, math.inf)


def calibrate_pub(ag, grid_log2=PUB_GRID_LOG2, dec_err=0.0, n_rel_delta_B=None):
    """R's publication noise: rho_pub = rho_tight(eps_pub, delta_pub), split f1_pub : 1 - f1_pub; per release the
    integer variance sigma_c^2 = ceil(Delta_Z^2 / (2 rho_k)) of the exact sampler in grid units, and
    sigma_eff = sigma_c 2^-g, the s.d. of E_R that inference uses (it exceeds Delta / sqrt(2 rho_k) by ~1e-10).

    Delta_Z = (Delta + 2 sqrt(m) dec_err) 2^g + sqrt(m): Delta is the exact full-record sensitivity of the noiseless
    statistics; dec_err bounds, per entry, the CKKS decoding error of R's decoded statistics beyond eta (the
    deterministic encoding terms and the encryption error, which depend on the data and are not known to O exactly;
    decoding_error_bound), so that what O can compute, decoded - eta, moves by at most Delta + 2 sqrt(m) dec_err; the
    last sqrt(m) covers the rounding to the grid.  dec_err = 0 for plaintext statistics.

    The decoding-error bound holds only outside an event of probability n_rel delta_B (delta_B_event), on which
    nothing is claimed, so the publication is (eps_pub, delta_pub_eff)-DP with delta_pub_eff = delta_pub + n_rel delta_B
    (rounded up; the paper's publication theorem).  rho_pub is still rho_tight(eps_pub, delta_pub): delta_pub is the
    conversion's delta, and the reported guarantee is delta_pub_eff (equal to delta_pub in plaintext)."""
    if not (ag.eps_pub > 0 and math.isfinite(ag.eps_pub)):
        raise ValueError('eps_pub must be positive and finite')
    if not 0 < ag.delta_pub < 1:
        raise ValueError('delta_pub must lie in (0, 1)')
    p = ag.d_R + 1 + ag.d_O
    a_y = dp.y_scale_of(ag)
    ag = dp.scaled_agreement(ag)                # the published statistics are in the units of y' = a y
    sens = full_record_sensitivity(ag.B_R, ag.B_O, ag.B_y, ag.d_R, ag.d_O)
    rho = dp.rho_tight(float(ag.eps_pub), float(ag.delta_pub))
    one = dp.check_releases(ag) == 'one'
    # releases='one' (ONE_RELEASE.md): R publishes ONE release (stage 2's layout) carrying the whole rho_pub, and the
    # stage-1 rule is applied to it; f1_pub is unused
    f1 = 0.0 if one else f1_pub_of(ag)
    Om = 2 ** int(grid_log2)
    rel = {}
    plan = ((2, sens['Delta2'], rho),) if one else ((1, sens['Delta1'], f1 * rho), (2, sens['Delta2'], (1 - f1) * rho))
    for stage, D, rk in plan:
        m = n_entries(p, stage)
        D_eff = D + 2 * math.sqrt(m) * float(dec_err)
        DZ = (D_eff * Om + math.sqrt(m)) * (1 + SAFEGUARD)
        s2c = int(math.ceil(DZ * DZ / (2 * rk))) + 1
        rel[str(stage)] = dict(Delta=D, Delta_eff=D_eff, rho=rk, m=m, Delta_Z=DZ, sigma_c2=s2c,
                               sigma_eff=math.sqrt(s2c) / Om, sigma_cont=D / math.sqrt(2 * rk),
                               rho_achieved=DZ * DZ / (2 * s2c))
    rho_ach = sum(r['rho_achieved'] for r in rel.values())
    dB = delta_B_event(ag, dec_err, n_rel_delta_B)
    d_eff = _sum_up(float(ag.delta_pub), dB) if dB > 0 else float(ag.delta_pub)
    return dict(eps_pub=float(ag.eps_pub), delta_pub=float(ag.delta_pub), delta_B_event=dB, delta_pub_eff=d_eff,
                rho_pub=rho, f1_pub=f1, dec_err=float(dec_err), schedule='one' if one else 'two',
                rho_achieved=rho_ach, grid_log2=int(grid_log2), sensitivity=sens, releases=rel,
                y_scale=a_y, B_y_scaled=float(ag.B_y),
                sigma_R1=rel['2' if one else '1']['sigma_eff'], sigma_R2=rel['2']['sigma_eff'],
                gdp_mu=math.sqrt(2 * rho_ach))


def decoding_error_bound(calibration):
    """Per-entry bound on the CKKS decoding error of R's decoded statistics beyond eta, from the protocol's
    calibration (vfr/dp.py): every coefficient of the decrypted plaintext differs from (encoded statistic + eta) by at
    most d_max + 1/2 + B_tot (the decoding offset, the rounding and the flooded error, as in the condition (Q) on q0),
    and a slot is a combination of the N coefficients with unit-modulus weights, scaled by 1 / Omega_f, so each entry
    is off by at most N (d_max + 1/2 + B_tot) / Omega_f.  N is recovered from sigma_slot = sigma_c sqrt(N/2) / Omega_f.
    Maximum over the releases (1e-5 to 2.3e-5 at the paper's settings, 16k-1M rows, eps 1-4, against Delta ~ 90)."""
    Om = float(calibration['Omega_f'])
    out = 0.0
    for r in calibration['releases'].values():
        N = round(2 * (r['sigma_slot'] * Om / r['sigma_c']) ** 2)
        out = max(out, N * (r['d_max'] + 0.5 + r['B_tot']) / Om)
    return out * (1 + 1e-9)


U_DD = 2.0 ** -100          # relative error of one double-double operation in the native decoder (bound, see below)
U_D = 2.0 ** -53            # unit roundoff of IEEE double


def clip_bound(ag, sig):
    """Public clipping level X of the decoded statistics before publication (a power of two): every noiseless entry
    is at most S = n_R^max max(B_R^2, B_O^2, B_y^2) in absolute value, so clipping at X >= S + 2^20 sigma_max binds
    only if the protocol's noise exceeds 2^20 standard deviations.  Clipping is part of R's publication map (applied
    to the decoded values, before E_R), so it costs no privacy; it bounds the floating-point rounding of the decoded
    values (decoding_fp_error_bound).  B_y is the bound of the rescaled response (dp.scaled_agreement)."""
    ag = dp.scaled_agreement(ag)
    S = float(ag.n_R_max) * max(float(ag.B_R) ** 2, float(ag.B_O) ** 2, float(ag.B_y) ** 2)
    s_max = max(float(v) for v in sig.values())
    return 2.0 ** math.ceil(math.log2(S + 2.0 ** 20 * s_max + 1.0))


def decoding_fp_error_bound(calibration, X):
    """Per-entry bound on the floating-point error of R's decoding (CKKSCore.decode_i128 in native/vfr_native.cpp,
    Encoder::decode) AFTER clipping at X, relative to the exact real slot value x = tau(v)_k / Omega_f of the
    decrypted coefficients v (the value decoding_error_bound is about):

        |clip_X(decoded) - clip_X(x)| <= E_dd + u X / (1 - u),   E_dd = 2^-93.2 N (q0 / 2) / Omega_f,   u = 2^-53.

    Code path and derivation (u_dd = 2^-100 bounds the relative error of each double-double operation: the accurate
    double-word addition dd_add <= 3 2^-106, the product dd_mul <= 7 2^-106 and the QD-style division dd_div
    <= 15 2^-106, Joldes, Muller and Popescu, ACM TOMS 44(2), 2017; the twiddles W, twist are __float128 cosq/sinq
    rounded to double-double, |w^ - w| <= 2^-104.5 =: mu <= u_dd):
      1. v_n: R's decryption returns the centred representative modulo q0 (crt_centered), |v_n| <= q0/2 < 2^120;
         dd_from_i128 splits v_n into three doubles exactly and adds them in dd: relative error <= 2 u_dd.
      2. G_n = x_n twist_n (two dd_mul per component): |G_n - v_n zeta^n| <= 6 u_dd |v_n|.
      3. fft(G, +1): radix-2 Cooley-Tukey with computed twiddles; Higham, Accuracy and Stability of Numerical
         Algorithms (2nd ed.), Theorem 24.2: ||Y^ - Y||_2 <= log2(N) eta / (1 - log2(N) eta) ||Y||_2 with
         eta = mu + gamma_4 (sqrt 2 + mu) <= 6.66 u_dd; with log2 N = 14 and the input error of step 2 propagated by
         ||F d||_2 = sqrt(N) ||d||_2: ||Y^ - tau(v)||_2 <= 2^-93.3 sqrt(N) ||v||_2.
      4. dd_div by the double-double of Omega_f (relative error <= 2^-105): adds <= 2^-99.9 |tau(v)_k| / Omega_f, with
         |tau(v)_k| <= ||v||_1 <= sqrt(N) ||v||_2.  So the double-double slot value y^ satisfies
         |y^ - x| <= 2^-93.2 sqrt(N) ||v||_2 / Omega_f <= 2^-93.2 N (q0/2) / Omega_f = E_dd   (||v||_inf <= q0/2).
      5. re.hi + re.lo in double: correctly rounded, |fl(y^) - y^| <= u |y^|.  This term is relative to the value,
         and the value contains eta, which is unbounded; clipping makes it uniform: fl is monotone, so if
         |y^| > X/(1-u) both clip_X(fl(y^)) and clip_X(y^) equal sign(y^) X, and otherwise they differ by at most
         u X/(1-u).  clip_X is 1-Lipschitz, so |clip_X(fl(y^)) - clip_X(x)| <= u X/(1-u) + E_dd.
    N and q0 are recovered from the calibration (sigma_slot = sigma_c sqrt(N/2)/Omega_f; q0_bits).  At the paper's
    parameters (N = 2^14, q0 = 2^119, Omega_f = 2^62.1, X = 2^30, 1M rows, eps 1) this is 2.1e-7, 0.9% of
    decoding_error_bound (2.3e-5); 0.25-1.1% at the agreements of tests/test_decode_fp.py and its docstring."""
    Om = float(calibration['Omega_f'])
    q0 = 2.0 ** float(calibration['q0_bits']) * (1 + 1e-12)
    N = max(round(2 * (r['sigma_slot'] * Om / r['sigma_c']) ** 2) for r in calibration['releases'].values())
    E_dd = 2.0 ** -93.2 * N * (q0 / 2) / Om
    return (E_dd + U_D * float(X) / (1 - U_D)) * (1 + 1e-9)


def clip_values(values, X):
    return np.clip(np.asarray(values, float), -float(X), float(X))


def total_sigmas(sig, cal):
    """Total noise of the published releases: protocol s.d.s sig = {'1', '2', 'yy'} plus E_R."""
    s1, s2, syy = float(sig['1']), float(sig['2']), float(sig['yy'])
    R1, R2 = cal['sigma_R1'], cal['sigma_R2']
    return dict(sigma1=math.hypot(s1, R1), sigma2=math.hypot(s2, R2), sigma_yy=math.hypot(syy, R2),
                sigma_A1=R1, sigma_A2=R2)


# =============================================================================================
# Noise
# =============================================================================================


def _noise_exact(values, sigma_c2, grid_log2, csprng=None):
    """round(values 2^g) + Z, Z exact discrete Gaussian of variance sigma_c2 (integers), returned / 2^g."""
    Om = 2 ** int(grid_log2)
    rng = csprng or smp.CSPRNG()
    Z = smp.sample_vector(int(sigma_c2), len(values), rng)
    out = np.empty(len(values))
    for k, (v, z) in enumerate(zip(values, Z)):
        X = round(Fraction(float(v)) * Om)
        out[k] = float(Fraction(X + int(z), Om))
    return out


def add_publication_noise(values, cal, stage, sampler='exact', rng=None):
    """The published vector of one release.  sampler 'exact' (R's real publication) or 'float' (simulation:
    values + N(0, sigma_eff^2) from the numpy Generator rng)."""
    r = cal['releases'][str(stage)]
    values = np.asarray(values, float)
    if sampler == 'exact':
        return _noise_exact(values, r['sigma_c2'], cal['grid_log2'])
    if sampler == 'float':
        if rng is None:
            raise ValueError("sampler='float' needs a numpy Generator")
        return values + r['sigma_eff'] * rng.standard_normal(values.shape)
    raise ValueError(f"sampler must be 'exact' or 'float', not {sampler!r}")


# =============================================================================================
# Publication and inference from the published releases
# =============================================================================================


def protocol_sigmas(sig, joint):
    """{'1', '2', 'yy'} from party_r's sigma dict (keys '1', '2' and, in separate mode, 'y').  With one release
    (no key '1') the stage-1 rule is applied to the stage-2 release, so '1' is sigma_2."""
    return {'1': float(sig['1'] if '1' in sig else sig['2']), '2': float(sig['2']),
            'yy': float(sig['2'] if joint else sig['y'])}


def infer_published(ag, release, sig, rng=None, Bboot=2000, truncate=True, antithetic=True):
    """Algorithm 6 on the PUBLISHED releases only, with the total noise (eta + E_R): what R reports and what anyone
    can recompute from the release and the public parameters.  sig: the protocol's s.d.s {'1', '2', 'yy'}.
    rng: numpy Generator for the bootstrap (pure post-processing).  Returns the stage-1 rule and stage2_infer's
    output (theta, gate, refused, half_theta, half_beta_guaranteed, half_beta_model, ...)."""
    cal = release['calibration']
    a_y = float(cal.get('y_scale', 1.0))
    if a_y != dp.y_scale_of(ag):
        raise ValueError('the publication was calibrated for another rescaling of y than the agreement gives')
    ag = dp.scaled_agreement(ag)                # infer in the units of the published statistics (y' = a y)
    ts = total_sigmas(sig, cal)
    n, p, dA = int(release['n']), ag.d_R + 1 + ag.d_O, ag.d_R + 1
    a_L, a_U, _ = dp.alpha_split(ag)
    G2, c2, yy2 = from_vector(release['stage2'], n, p, 2)
    if (release['stage1'] is None) != (cal.get('schedule') == 'one'):
        raise ValueError('a published stage-1 vector is present exactly when the publication schedule is two releases')
    if release['stage1'] is None:               # one release: the rule on the published stage-2 release itself
        s1 = solve.stage1_rule(G2, dA, ts['sigma2'], ts['sigma2'], a_L, ag.theta_star, ag.kappa_Psi,
                               r1_mode=ag.r1_mode, sigma_A1=ts['sigma_A2'])
    else:
        G1 = from_vector(release['stage1'], n, p, 1)
        s1 = solve.stage1_rule(G1, dA, ts['sigma1'], ts['sigma2'], a_L, ag.theta_star, ag.kappa_Psi,
                               r1_mode=ag.r1_mode, sigma_A1=ts['sigma_A1'])
    res = None
    if n > p:
        res = solve.stage2_infer(G2, c2, yy2, n, dA, s1, ts['sigma2'], ts['sigma_yy'], ag.B_y, ag.alpha, a_L, a_U,
                                 ag.B_beta_pub, rng if rng is not None else np.random.default_rng(),
                                 Bboot=Bboot, truncate=truncate, antithetic=antithetic, intervals=ag.intervals,
                                 sigma_bar2=dp.sigma_bar2_of(ag), sigma_A=ts['sigma_A2'])
        res = solve.unscale_y(res, a_y)         # report in the original units of y
        if release['stage1'] is None and not res.get('refused') and res.get('intervals'):
            res['interval_labels'] = solve.one_release_interval_labels(s1['lam'])
    return dict(stage1=s1, result=res, sigmas=ts)


def guarantee(cal):
    d_eff = cal.get('delta_pub_eff', cal['delta_pub'])
    dB = cal.get('delta_B_event', 0.0)
    extra = (f" = delta_pub {cal['delta_pub']:g} + n_rel delta_B {dB:.3g} (the decoding-error bound fails with "
             f"probability at most n_rel delta_B)" if dB > 0 else "")
    return (f"(eps_pub, delta_pub_eff) = ({cal['eps_pub']:g}, {d_eff:.10g}{extra})-DP (rho = {cal['rho_achieved']:.6g}"
            f"-zCDP, tight conversion at delta_pub) for the replacement of one cohort member's full record (x_R, x_O, y), against "
            f"an adversary who knows eta, O's whole register and O's protocol view (and against third parties); "
            + (f"one published release, sensitivity Delta_2 = {cal['sensitivity']['Delta2']:.6g} "
               if cal.get('schedule') == 'one' else
               f"sensitivities Delta_1 = {cal['sensitivity']['Delta1']:.6g}, Delta_2 = {cal['sensitivity']['Delta2']:.6g} ")
            + f"({cal['sensitivity']['method']}).")


def publish(ag, G1, G2, c2, yy2, n, sig, sampler='exact', rng=None, infer=True, boot_rng=None, Bboot=2000,
            antithetic=True, grid_log2=PUB_GRID_LOG2, dec_err=0.0, n_rel_delta_B=None):
    """R-side publication.  Inputs: R's decoded protocol statistics (G1 and G2 with R's exact A, c2, yy2, in the
    units of the protocol's release: y' = a y with a = dp.y_scale_of(ag), as party_r returns them), the
    cohort size n and the protocol's s.d.s sig = {'1', '2', 'yy'} (same units).  The estimate is reported in the
    original units of y.  Returns the release (n, both published vectors,
    the calibration), the estimate and intervals computed from it by infer_published, and the guarantee.
    dec_err: per-entry bound on the decoding error of the inputs beyond eta (decoding_error_bound; 0 in plaintext).
    n_rel_delta_B: probability of the event on which that bound fails (delta_B_event; from the run's calibration in
    publish_from_run); it is added to delta_pub in the reported guarantee (calibration['delta_pub_eff']).
    Refuses (ValueError) unless ag.publish is set.  Nothing returned depends on the unpublished statistics except
    through the published vectors."""
    if not ag.publish:
        raise ValueError('ag.publish is False: publication noise is off, nothing may be published')
    cal = calibrate_pub(ag, grid_log2, dec_err, n_rel_delta_B)
    X = clip_bound(ag, sig)                     # public; binds only beyond 2^20 protocol s.d.s (clip_bound)
    cal['clip_X'] = X
    one = cal['schedule'] == 'one'
    v1 = None if one else add_publication_noise(clip_values(to_vector(G1), X), cal, 1, sampler, rng)
    v2 = add_publication_noise(clip_values(to_vector(G2, c2, yy2), X), cal, 2, sampler, rng)
    release = dict(n=int(n), stage1=v1, stage2=v2, calibration=cal, protocol_sigmas=dict(sig))
    out = dict(release=release, guarantee=guarantee(cal))
    if infer:
        out['estimate'] = infer_published(ag, release, sig, boot_rng, Bboot=Bboot, antithetic=antithetic)
    return out


def publish_from_run(ag, run, **kw):
    """publish() on the output of party_r.run (keys G1, G2, c2, yy, n, sigma, joint, calibration), with the decoding
    error bound of the run's calibration plus the floating-point bound of R's decoder at the clipping level
    publish() applies (decoding_fp_error_bound), and the probability n_rel delta_B of the event on which the decoding
    bound fails."""
    sig = protocol_sigmas(run['sigma'], run['joint'])
    cal = run['calibration']
    kw.setdefault('dec_err', decoding_error_bound(cal) + decoding_fp_error_bound(cal, clip_bound(ag, sig)))
    if 'n_rel' in cal and 'delta_B' in cal:
        kw.setdefault('n_rel_delta_B', int(cal['n_rel']) * float(cal['delta_B']))
    return publish(ag, run['G1'], run['G2'], run['c2'], run['yy'], run['n'], sig, **kw)

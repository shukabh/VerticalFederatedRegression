"""Shared pieces of the v2 statistical experiments (referee round): real-data coverage on the 29 datasets, small
cohorts, baselines, Monte Carlo standard errors.

Everything is a plaintext simulation of the protocol's OUTPUT (the encrypted protocol's decrypted noise has the
calibrated law, reports/v31_more), built on the earlier evaluation code, which in turn calls the implementation:

  * experiments/v31_eval/common.py (`ev`): calibration via vfr/dp.py Calibrate, stage-2 noise (solve.masked_noise),
    the gate and the solve, per-party preprocessing of real data;
  * experiments/v31_settings/scommon.py (`cs`): the vectorized stage-1 rule of a named setting (checked against
    solve.stage1_rule draw for draw), n_off;
  * experiments/v31_more/mcommon.py (`mc`): settings from vfr/dp.py SETTINGS (I, and P = the re-selected P2),
    binomial / release-clustered coverage summaries;
  * implementation/vfr/solve.py stage2_infer: the implementation's inference (Bboot = 2,000 antithetic pairs,
    truncation, the Wald interval for theta_lambda and the bias-aware interval for beta).

New here: the baselines (one-release SSP, Xu-Yuan-Wu functional mechanism, idealized AdaSSP on the protocol's
design), and Monte Carlo standard-error helpers.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
for _p in (os.path.join(ROOT, 'experiments', 'v31_more'), os.path.join(ROOT, 'experiments', 'v31_settings'),
           os.path.join(ROOT, 'experiments', 'v31_eval')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mcommon as mc  # noqa: E402
from mcommon import cs, ev, dp, solve  # noqa: E402

REPORT = os.path.join(ROOT, 'reports', 'v2_stats')
WORK = os.path.join(ROOT, 'experiments', '_work', 'v2_stats')
FIGDIR = os.path.join(REPORT, 'figures')
for _d in (REPORT, WORK, FIGDIR):
    os.makedirs(_d, exist_ok=True)

EPS = [0.5, 1.0, 2.0, 4.0, 8.0]          # the papers' epsilons
DELTA = 1e-9                             # the papers' delta (1e-6 only in the 29-dataset benchmark, as Wang)
TARGET = mc.TARGET                       # 1 - alpha_CI = 0.955 per coefficient (setting I)
BBOOT = mc.BBOOT                         # 2,000 antithetic pairs, the implementation's default
BASE_SEED = 20261213
Z95 = 1.959963984540054


def setting(name):
    """'I' or 'P' (= P2, the current dp.SETTINGS['P']) as a scommon-style dict."""
    return mc.setting(name)


def p_diag(st):
    """Setting P has no intervals.  For a DIAGNOSTIC Wald interval for theta_lambda under P's ridge we run
    stage2_infer with alpha = 0.05, alpha_L = alpha_U = 0.0025 (alpha_CI = 0.045, target 0.955).  The Wald interval
    does not use alpha_L (only alpha_CI); P's bias-aware interval is not reported (its radius is a 25% quantile)."""
    d = dict(st)
    d.update(alpha=0.05, alpha_L_inf=0.0025, alpha_U=0.0025, intervals=True)
    return d


# ------------------------------------------------------------------------------------------- Monte Carlo SEs
def mean_se(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float(np.mean(x)) if len(x) else float('nan'), float('nan')
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def prop_se(b):
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    n = len(b)
    if n == 0:
        return float('nan'), float('nan')
    p = float(b.mean())
    return p, math.sqrt(max(p * (1 - p), 0.0) / n) if n > 1 else float('nan')


def ratio_se(a, b):
    """mean(a) / mean(b) for paired replicates, delta-method SE."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    ma, mb = a.mean(), b.mean()
    r = ma / mb
    if n < 2:
        return float(r), float('nan')
    C = np.cov(np.vstack([a, b]))
    v = (C[0, 0] / mb ** 2 + ma ** 2 * C[1, 1] / mb ** 4 - 2 * ma * C[0, 1] / mb ** 3) / n
    return float(r), float(math.sqrt(max(v, 0.0)))


def rmse_ratio_se(se2_a, se2_b):
    """sqrt(mean a / mean b) for paired squared errors (RMSE ratio), delta-method SE."""
    r, s = ratio_se(se2_a, se2_b)
    rr = math.sqrt(r)
    return rr, 0.5 * s / rr


def coverage(cov):
    """cov: (R, p) 0/1, NaN rows = refused.  Pooled coverage with its release-clustered MC SE (coefficients of one
    release share its noise), the 95% clustered interval, per-coefficient coverage, and the binomial band: the
    interval in which the pooled coverage of an exactly-calibrated interval falls with probability 0.95, given the
    observed design effect (target +- 1.96 SE_cluster), and a Bonferroni band at the number of cells (set later)."""
    s = mc.coverage_summary(cov)
    if s.get('releases', 0) == 0:
        return dict(releases=0)
    lo, hi = s['clustered']
    se = (hi - lo) / (2 * 1.96)
    C = np.asarray(cov, float)
    C = C[~np.isnan(C).any(axis=1)]
    R, p = C.shape
    deff = s['design_effect'] if s['design_effect'] is not None else 1.0
    se0 = math.sqrt(TARGET * (1 - TARGET) / (R * p) * max(deff, 1.0))   # SE under the target, clustered
    return dict(releases=R, refused=s['refused'], coverage=s['coverage'], se=se, ci=[lo, hi],
                se_at_target=se0, z=(s['coverage'] - TARGET) / se0 if se0 > 0 else float('nan'),
                design_effect=s['design_effect'], per_coef=s['per_coef'], per_coef_min=s['per_coef_min'],
                per_coef_max=s['per_coef_max'], per_coef_below_target_p05=s['per_coef_below_target_p05'])


# ------------------------------------------------------------------------------------------- the protocol
def protocol_estimate(Gs, cs_, yys, dA, cal, st, rng):
    """One release per row of the batch (Gs (R,p,p), cs_ (R,p), yys (R,)): stage-1 release and the setting's rule,
    independent stage-2 release, the gate, the solve.  Returns theta (refused -> 0), the raw solve, s1, and the
    stage-2 statistics (for stage2_infer).  Random numbers: stage-1 noise, then stage-2 noise, from rng."""
    R, p, _ = Gs.shape
    s1 = cs.stage1_batch(Gs, dA, cal, rng, R, st)
    E, f, g = ev.stage2_noise(p, dA, cal, rng, R)
    G2, c2, yy2 = Gs + E, cs_ + f, yys + g
    so = ev.stage2_solve(G2, c2, s1['lam'], s1['Psi'], cal['sigma2'])
    th = np.where(so['refused'][:, None], 0.0, so['theta'])
    return dict(theta=th, theta_raw=so['theta'], refused=so['refused'], gate=so['gate'], s1=s1, G2=G2, c2=c2, yy2=yy2)


def infer_one(G2, c2, yy2, n, dA, s1r, sigma2, sigma_yy, B_y, st, rng, sigma_bar2=None):
    """solve.stage2_infer on one release; st may be p_diag(P) (diagnostic Wald under P)."""
    aL = st.get('alpha_L_inf', st['alpha_L'])
    return solve.stage2_infer(G2, c2, yy2, n, dA, s1r, sigma2, sigma_yy, B_y, st['alpha'], aL, st['alpha_U'],
                              np.inf, rng, Bboot=BBOOT, intervals=True, sigma_bar2=sigma_bar2)


# ------------------------------------------------------------------------------------------- baseline: one-release SSP
def ssp1_sigmas(cal, st):
    """One-release SSP at the protocol's total budget: the whole rho_run on ONE release of the O-dependent
    statistics (triu B, C, c, and y'y in the same release when it is free, else its own release with f_y as in the
    protocol), so the stage-1 share f1 goes to the single release.  sigma_2 of the protocol scales as
    1 / sqrt(share of rho), so sigma_ssp = sigma_2 sqrt(1 - f1) (joint) or sigma_2 sqrt((1 - f1 - f_y) / (1 - f_y))
    (separate); sigma_yy is unchanged in separate mode and equals sigma_ssp in joint mode.  This keeps the protocol's
    exact calibration (slack, slot-domain encoding terms) rather than re-deriving it."""
    f1 = st['f1']
    if cal['joint']:
        s = cal['sigma2'] * math.sqrt(1 - f1)
        return dict(sigma=s, sigma_yy=s)
    fy = ev.F_Y
    return dict(sigma=cal['sigma2'] * math.sqrt((1 - f1 - fy) / (1 - fy)), sigma_yy=cal['sigma_yy'])


def ssp1_estimate(Gs, cs_, yys, dA, cal, st, rng):
    """One-release SSP: a single noisy release (A exact, as in the protocol: R's block needs no noise under the
    adjacency), the ridge chosen by the setting's stage-1 rule applied to THAT release (sigma_1 = sigma_2 =
    sigma_ssp; no separate stage, so lambda depends on the noise of the release it is applied to), the gate and the
    solve on the same release."""
    R, p, _ = Gs.shape
    sg = ssp1_sigmas(cal, st)
    E = solve.masked_noise(rng, R, p, dA, sg['sigma'])
    f = sg['sigma'] * rng.standard_normal((R, p))
    g = sg['sigma_yy'] * rng.standard_normal(R)
    G2, c2, yy2 = Gs + E, cs_ + f, yys + g
    s1 = cs.stage1_vec(G2, dA, sg['sigma'], sg['sigma'], st)
    so = ev.stage2_solve(G2, c2, s1['lam'], s1['Psi'], sg['sigma'])
    th = np.where(so['refused'][:, None], 0.0, so['theta'])
    return dict(theta=th, theta_raw=so['theta'], refused=so['refused'], s1=s1, G2=G2, c2=c2, yy2=yy2, sig=sg)


# ------------------------------------------------------------------------------------------- baseline: Xu et al.
def fm_l1_sensitivity(B_R, B_O, B_y, d_R, d_O):
    """L1 sensitivity of the functional mechanism's polynomial coefficients for least squares (Zhang et al. 2012,
    Lemma/Algorithm 1; used by Xu, Yuan and Wu 2019 for vertically partitioned linear regression), replace-one of a
    full record.  The objective of one record is (y - x'w)^2 = y^2 - 2 y sum_j x_j w_j + sum_{j<=l} c_jl x_j x_l w_j w_l
    with c_jj = 1, c_jl = 2: the sum of the absolute coefficients is y^2 + 2|y| ||x||_1 + ||x||_1^2 = (|y| + ||x||_1)^2,
    and Delta_1 = 2 max (|y| + ||x||_1)^2.  Zhang et al. bound ||x||_1 <= d (|x_j| <= 1) and |y| <= 1, which gives
    their 2 (1 + 2d + d^2).  With the protocol's per-block l2 bounds (R's block including the intercept 1):
    ||x||_1 <= 1 + sqrt(d_R) sqrt(B_R^2 - 1) + sqrt(d_O) B_O."""
    L = 1.0 + math.sqrt(d_R) * math.sqrt(max(B_R ** 2 - 1.0, 0.0)) + math.sqrt(d_O) * B_O
    return 2.0 * (B_y + L) ** 2


def xu_fm_estimate(Gs, cs_, eps, bounds, d_R, d_O, rng, reg=True):
    """Functional mechanism (Zhang et al. 2012) as used for vertically partitioned linear regression by Xu, Yuan and
    Wu (2019): every polynomial coefficient of the least-squares objective (all of G, including R's block and n, and
    c) gets independent Laplace(Delta_1 / eps) noise, pure eps-DP for the replacement of a whole record; in Xu et
    al. the single-party coefficients are perturbed by their owners and the cross-party ones after secure
    aggregation, with one round of noise per coefficient, so the release has the law of the centralized FM simulated
    here.  The noisy quadratic is made bounded as in Zhang et al. (Section 5): a regularization term reg_lambda ||w||^2
    and spectral trimming (eigen-directions with non-positive eigenvalue are dropped; the minimizer is taken in the
    remaining subspace).  reg_lambda = sqrt(2p) b (b = Laplace scale), the expected operator norm of the noise matrix
    (our choice: Zhang et al. leave it as a tuning constant); reg=False: trimming only.  The coefficient of w_j w_l
    (j < l) is 2 G_jl, so its noise enters G_jl halved; that of w_j is -2 c_j, likewise."""
    R, p, _ = Gs.shape
    b = fm_l1_sensitivity(*bounds, d_R, d_O) / eps
    N = rng.laplace(0.0, b, (R, p, p))
    U = np.triu(N, 1) / 2.0
    E = U + np.swapaxes(U, 1, 2)
    E[:, np.arange(p), np.arange(p)] = N[:, np.arange(p), np.arange(p)]
    f = rng.laplace(0.0, b, (R, p)) / 2.0
    Gt = Gs + E
    ct = cs_ + f
    lam = math.sqrt(2 * p) * b if reg else 0.0
    w, V = np.linalg.eigh(Gt + lam * np.eye(p)[None])
    keep = w > 0
    winv = np.where(keep, 1.0 / np.where(keep, w, 1.0), 0.0)
    proj = np.einsum('rji,rj->ri', V, ct)
    th = np.einsum('rij,rj->ri', V, winv * proj)
    return dict(theta=th, lam=lam, laplace_scale=b, trimmed=(~keep).sum(axis=1))


# ------------------------------------------------------------------------------------------- baseline: AdaSSP
def adassp_ideal_estimate(Gs, cs_, dA, cal, bounds, delta, rng):
    """AdaSSP (Wang 2018) on the protocol's design, idealized as the 'matched' arm of the earlier benchmark
    (experiments/v31_eval/common.adassp_matched), generalized to the protocol's bounds and intercept: the protocol's
    rho_run (same accountant and slack) is split as AdaSSP splits it, rho/3 on a noisy lambda_min(G) and 2 rho/3 on
    ONE release of the O-dependent statistics (triu B, C, c; y'y is not needed), A exact.  Replace-one of (x_O, y)
    with x_R fixed changes lambda_min(G) by at most ||x x' - x' x'^T||_op <= B_R^2 + B_O^2 (Weyl), so the
    lambda_min release has that sensitivity; the statistics release has Delta_noyy (vfr/dp.py delta_rep).  Wang's
    downward shift sigma_lmin sqrt(log(6/delta)) and threshold eta = sigma sqrt(p log(2p^2/varrho)) (varrho = 0.05)
    are kept; lambda = max(0, eta - lambda_min~), estimate (G~ + lambda I)^-1 c~.
    IDEALIZED: the lambda_min step needs lambda_min of the JOINED Gram matrix computed exactly before noise, which no
    party holds in the vertical setting (R lacks B and C, O lacks A) and which the protocol's circuit does not
    compute (an eigenvalue under CKKS is not among its operations)."""
    R, p, _ = Gs.shape
    B_R, B_O, B_y = bounds
    rho = float(cal['rho_run'])
    sig = float(cal['Delta_noyy']) / math.sqrt(2 * (2 * rho / 3))
    sl = (B_R ** 2 + B_O ** 2) / math.sqrt(2 * (rho / 3))
    shift = sl * math.sqrt(math.log(6 / delta))
    eta = sig * math.sqrt(p * math.log(2 * p * p / ev.VARRHO))
    lmin = np.linalg.eigvalsh(Gs)[:, 0]
    lt = np.maximum(lmin + sl * rng.standard_normal(R) - shift, 0.0)
    lam = np.maximum(0.0, eta - lt)
    E = solve.masked_noise(rng, R, p, dA, sig)
    f = sig * rng.standard_normal((R, p))
    Gh = Gs + E + lam[:, None, None] * np.eye(p)[None]
    try:
        th = np.linalg.solve(Gh, (cs_ + f)[..., None])[..., 0]
    except np.linalg.LinAlgError:
        th = np.einsum('rij,rj->ri', np.linalg.pinv(Gh), cs_ + f)
    return dict(theta=th, lam=lam, sigma=sig, sigma_lmin=sl, eta=eta)


def save_json(obj, path):
    ev.save_json(obj, path)


def load_json(path):
    return ev.load_json(path)

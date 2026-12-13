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

import hashlib
import json
import math
import os
import sys
import zlib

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



def seed_of(name):
    """Stable per-dataset seed component (crc32 of the name; sum(map(ord, name)) collided: autompg = housing)."""
    return int(zlib.crc32(name.encode()))


def n_bar_O_for(N):
    """Register bound for Calibrate: max(32768, smallest power of two >= N).  It enters the CKKS-side checks
    (q0 condition, decoding offset); sigma is unaffected unless Calibrate refuses."""
    return max(32768, 1 << int(math.ceil(math.log2(max(int(N), 1)))))


# ------------------------------------------------------------------------------------------- cell files
def code_version(*paths):
    """sha256 over common2.py and the given scripts: any code change invalidates every stored cell."""
    h = hashlib.sha256()
    for pth in (os.path.abspath(__file__),) + tuple(paths):
        with open(pth, 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def cfg_hash(cfg, *paths):
    h = hashlib.sha256()
    h.update(json.dumps(ev.jsonable(cfg), sort_keys=True).encode())
    h.update(code_version(*paths).encode())
    return h.hexdigest()[:24]


def save_cell(path, chash, **arrays):
    """Atomic write: temp file in the same directory, then os.replace; the config hash is stored in the file."""
    tmp = path[:-4] + f'.tmp{os.getpid()}.npz'
    np.savez_compressed(tmp, cfg_hash=np.array(chash), **arrays)
    os.replace(tmp, path)


def cell_ok(path, chash):
    """True only if the file exists, loads, and carries the expected config hash (stale or truncated: False)."""
    if not os.path.exists(path):
        return False
    try:
        with np.load(path, allow_pickle=True) as d:
            return str(d['cfg_hash']) == chash
    except Exception:
        return False


class Failures:
    """Per-replicate exception guard: counts failures by exception type."""

    def __init__(self):
        self.counts = {}

    def add(self, exc):
        k = type(exc).__name__
        self.counts[k] = self.counts.get(k, 0) + 1

    @property
    def n(self):
        return sum(self.counts.values())

    def arrays(self, prefix=''):
        return {prefix + 'n_fail': np.array(self.n), prefix + 'fail_types': np.array(json.dumps(self.counts))}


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



def tmean(x, prop=0.1):
    """Symmetric trimmed mean (prop cut from each tail)."""
    x = np.sort(np.asarray(x, float)[np.isfinite(x)])
    k = int(math.floor(prop * len(x)))
    return float(x[k:len(x) - k].mean()) if len(x) - 2 * k > 0 else float('nan')


def robust_ratio(a, b, nboot=500, seed=0):
    """Paired heavy-tail-robust comparison of per-replicate losses a (arm) and b (reference): ratios of medians and
    of 10%-trimmed means, each with a paired bootstrap SE (nboot resamples of replicates), and the arm's own median
    and trimmed mean with bootstrap SEs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < 3:
        return dict(n=n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (nboot, n))
    A, B = a[idx], b[idx]
    med_a, med_b = np.median(A, 1), np.median(B, 1)
    k = int(math.floor(0.1 * n))
    tm_a = np.sort(A, 1)[:, k:n - k].mean(1)
    tm_b = np.sort(B, 1)[:, k:n - k].mean(1)
    return dict(n=n, median=[float(np.median(a)), float(med_a.std(ddof=1))],
                tmean=[tmean(a), float(tm_a.std(ddof=1))],
                median_ratio=[float(np.median(a) / np.median(b)), float((med_a / med_b).std(ddof=1))],
                tmean_ratio=[float(tmean(a) / tmean(b)), float((tm_a / tm_b).std(ddof=1))])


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
def _l1_parts(B_R, d_R, B_O, d_O):
    """l1-norm bounds of R's block (intercept included) and O's block from the per-block l2 bounds (Cauchy-Schwarz)."""
    a = 1.0 + math.sqrt(d_R) * math.sqrt(max(B_R ** 2 - 1.0, 0.0))
    b = math.sqrt(d_O) * B_O
    return a, b


def fm_l1_sensitivity(B_R, B_O, B_y, d_R, d_O, adjacency='full'):
    """L1 sensitivity of the functional mechanism's polynomial coefficients for least squares (Zhang et al. 2012,
    Section 4 / Algorithm 1; used by Xu, Yuan and Wu 2019 for vertically partitioned linear regression).

    One record contributes (y - x'w)^2 = y^2 - 2 y sum_j x_j w_j + sum_{j<=l} c_jl x_j x_l w_j w_l (c_jj = 1,
    c_jl = 2).  Delta_1 = max over neighbours of the l1 change of the coefficient vector <= 2 max over one record of
    the sum of |coefficients| that can change.  With a = ||x_R||_1 (R's block with its intercept), b = ||x_O||_1:

    'full' (Zhang et al.: replace a whole record; every coefficient, the constant y^2 included):
        sum = y^2 + 2|y| (a + b) + (a + b)^2 = (|y| + a + b)^2,  Delta_1 = 2 (B_y + a + b)^2
        (Zhang's 2 (1 + 2d + d^2) is this with |x_j| <= 1 and |y| <= 1);
    'protocol' (the protocol's adjacency: replace (x_O, y) with x_R fixed; the constant y^2 is dropped since it does
        not affect the minimiser, and the coefficients of R's block do not change, so they get no noise):
        sum = 2|y|(a + b) + (a + b)^2 - a^2 = 2|y|(a + b) + 2ab + b^2,  Delta_1 = 2 (2 B_y (a + b) + 2ab + b^2)
        (a cross coefficient 2 u_j v_l with u fixed changes by |2 u_j (v_l - v'_l)| <= 2|u_j| (|v_l| + |v'_l|), the
        same factor 2).
    a <= 1 + sqrt(d_R) sqrt(B_R^2 - 1), b <= sqrt(d_O) B_O."""
    a, b = _l1_parts(B_R, d_R, B_O, d_O)
    if adjacency == 'full':
        return 2.0 * (B_y + a + b) ** 2
    if adjacency == 'protocol':
        return 2.0 * (2.0 * B_y * (a + b) + 2.0 * a * b + b * b)
    raise ValueError(adjacency)


FM_VARIANTS = {'XuFM': 'floor', 'XuFM_trim': 'trim', 'XuFM_adj': 'protocol_floor'}


def xu_fm_estimate(Gs, cs_, eps, bounds, d_R, d_O, rng, variant='floor'):
    """Functional mechanism (Zhang et al. 2012) as used for vertically partitioned linear regression by Xu, Yuan and
    Wu (2019): independent Laplace(Delta_1 / eps) noise on every polynomial coefficient of the least-squares
    objective that the adjacency can change; PURE eps-DP (delta = 0).  In Xu et al. the single-party coefficients are
    perturbed by their owners and the cross-party ones after secure aggregation, one round of noise per coefficient,
    so the output has the law of the centralized FM simulated here.  The coefficient of w_j w_l (j < l) is 2 G_jl and
    that of w_j is -2 c_j, so their noise enters G_jl and c_j halved.

    variant (how the noisy quadratic is made bounded; Zhang et al., Section 5, regularize and trim):
      'floor'           full-record adjacency (all of G, R's block and n included, gets noise); eigenvalues of
                        G~ + lambda I floored at lambda = sqrt(2p) b (b = Laplace scale; sqrt(2p) b is the expected
                        operator norm of the noise matrix), so no draw inverts a near-singular matrix;
      'trim'            full-record adjacency; spectral trimming at a POSITIVE threshold: eigen-directions of G~ with
                        eigenvalue <= tau = sqrt(2p) b are dropped, the minimiser is taken in the remaining subspace;
      'protocol_floor'  the protocol's adjacency (x_R fixed, y^2 dropped): A exact, Laplace noise on B, C and c only,
                        fm_l1_sensitivity(..., 'protocol'); eigenvalue floor as in 'floor'.
    The constant sqrt(2p) b is our choice (Zhang et al. leave the regularization as a tuning parameter)."""
    R, p, _ = Gs.shape
    adj = 'protocol' if variant == 'protocol_floor' else 'full'
    b = fm_l1_sensitivity(*bounds, d_R, d_O, adj) / eps
    N = rng.laplace(0.0, b, (R, p, p))
    U = np.triu(N, 1) / 2.0
    E = U + np.swapaxes(U, 1, 2)
    E[:, np.arange(p), np.arange(p)] = N[:, np.arange(p), np.arange(p)]
    if adj == 'protocol':
        E[:, :d_R + 1, :d_R + 1] = 0.0
    f = rng.laplace(0.0, b, (R, p)) / 2.0
    Gt = Gs + E
    ct = cs_ + f
    thr = math.sqrt(2 * p) * b
    if variant == 'trim':
        lam = 0.0
        w, V = np.linalg.eigh(Gt)
        keep = w > thr
        winv = np.where(keep, 1.0 / np.where(keep, w, 1.0), 0.0)
    elif variant in ('floor', 'protocol_floor'):
        lam = thr
        w, V = np.linalg.eigh(Gt + lam * np.eye(p)[None])
        keep = w > lam
        winv = 1.0 / np.maximum(w, lam)
    else:
        raise ValueError(variant)
    proj = np.einsum('rji,rj->ri', V, ct)
    th = np.einsum('rij,rj->ri', V, winv * proj)
    return dict(theta=th, lam=lam, laplace_scale=b, threshold=thr, floored_or_trimmed=(~keep).sum(axis=1))


# ------------------------------------------------------------------------------------------- baseline: AdaSSP
def lmin_sensitivity(B_R, B_O):
    """Exact replace-one sensitivity of lambda_min(G) under the protocol's adjacency: x = (u, v) -> x' = (u, v'),
    R's row u fixed with ||u||^2 = r in [1, B_R^2] (the intercept is 1), ||v||^2 = s, ||v'||^2 = s' in [0, B_O^2].

    G' = G + M, M = x'x'^T - x x^T.  Weyl: lambda_min(G) + lambda_min(M) <= lambda_min(G') <= lambda_min(G) +
    lambda_max(M), so |lambda_min(G') - lambda_min(G)| <= ||M||_op, with equality at G = c I (either sign, by swapping
    x and x'); the supremum of ||M||_op over the box is therefore the sensitivity.  For M = x x^T - y y^T the
    eigenvalues solve t^2 - (|x|^2 - |y|^2) t - (|x|^2 |y|^2 - (x.y)^2) = 0, so
        ||M||_op = ( | |x|^2 - |y|^2 | + sqrt( (|x|^2 + |y|^2)^2 - 4 (x.y)^2 ) ) / 2,
    decreasing in (x.y)^2.  Here |x|^2 = r + s, |y|^2 = r + s', x.y = r + v.v' with v.v' >= -sqrt(s s'), so the
    smallest (x.y)^2 is max(0, r - sqrt(s s'))^2.  The remaining maximization over (r, s, s') is done on a 41^3 grid,
    refined by L-BFGS-B, and rounded up by 1e-9 (relative).  Unit blocks (B_R^2 = 2, B_O = 1): 2 sqrt 2 (r = 2,
    s = s' = 1, v' = -v).  With s = s' = S <= r the value is 2 sqrt(r S): 2 B_R B_O whenever B_O^2 <= B_R^2."""
    from scipy.optimize import minimize

    def F(z):
        r, s_, t_ = z
        xx, yy = r + s_, r + t_
        dot = max(0.0, r - math.sqrt(max(s_ * t_, 0.0)))
        return 0.5 * (abs(xx - yy) + math.sqrt(max((xx + yy) ** 2 - 4 * dot * dot, 0.0)))
    rs = np.linspace(1.0, B_R ** 2, 41)
    ss = np.linspace(0.0, B_O ** 2, 41)
    best, zb = -1.0, None
    for r in rs:
        for s_ in ss:
            for t_ in ss:
                v = F((r, s_, t_))
                if v > best:
                    best, zb = v, (r, s_, t_)
    res = minimize(lambda z: -F(z), np.array(zb), method='L-BFGS-B',
                   bounds=[(1.0, B_R ** 2), (0.0, B_O ** 2), (0.0, B_O ** 2)])
    return max(best, -float(res.fun)) * (1 + 1e-9)


_LMS = {}


def _lmin_sens_cached(B_R, B_O):
    if (B_R, B_O) not in _LMS:
        _LMS[(B_R, B_O)] = lmin_sensitivity(B_R, B_O)
    return _LMS[(B_R, B_O)]


def adassp_ideal_estimate(Gs, cs_, dA, cal, bounds, delta, rng):
    """AdaSSP (Wang 2018) on the protocol's design, idealized as the 'matched' arm of the earlier benchmark
    (experiments/v31_eval/common.adassp_matched), generalized to the protocol's bounds and intercept: the protocol's
    rho_run (same accountant and slack) is split as AdaSSP splits it, rho/3 on a noisy lambda_min(G) and 2 rho/3 on
    ONE release of the O-dependent statistics (triu B, C, c; y'y is not needed), A exact.  The lambda_min release
    has the exact replace-one sensitivity lmin_sensitivity(B_R, B_O) (x_R fixed; 2 sqrt 2 for unit blocks); the
    statistics release has Delta_noyy (vfr/dp.py delta_rep).  Wang's
    downward shift sigma_lmin sqrt(log(6/delta)) and threshold eta = sigma sqrt(p log(2p^2/varrho)) (varrho = 0.05)
    are kept; lambda = max(0, eta - lambda_min~), estimate (G~ + lambda I)^-1 c~.
    IDEALIZED: the lambda_min step needs lambda_min of the JOINED Gram matrix computed exactly before noise, which no
    party holds in the vertical setting (R lacks B and C, O lacks A) and which the protocol's circuit does not
    compute (an eigenvalue under CKKS is not among its operations)."""
    R, p, _ = Gs.shape
    B_R, B_O, B_y = bounds
    rho = float(cal['rho_run'])
    sig = float(cal['Delta_noyy']) / math.sqrt(2 * (2 * rho / 3))
    sl = _lmin_sens_cached(float(B_R), float(B_O)) / math.sqrt(2 * (rho / 3))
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


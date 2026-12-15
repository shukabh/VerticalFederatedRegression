"""Phase 5 at R: Algorithm 6 (Solve and infer), corrected version of paper/algorithms.tex.

Port of the proof review's scratch_stats/alg6.py (same random-number consumption, so the stage-2 estimate
and intervals can be compared draw for draw), with the corrections of the paper:
  * r_1 one-sided radius sigma_1 (2 sqrt p + 2 sqrt(ln(1/alpha_L))) (r1_mode 'union', the default);
  * optionally (r1_mode 'exact') r_1 = sigma_1 q, q an upper confidence bound on the (1 - alpha_L) quantile of
    lambda_max of the unit stage-1 noise matrix, computed offline by Monte Carlo from the public noise structure
    (it depends on (d_A, d_O, alpha_L) only, so it costs no privacy; see r1_quantile_exact);
  * lambda_O by the closed form of Lemma S3(c) instead of bisection (paper tocheck: "replace the bisection");
  * bootstrap truncation ||P~^{1/2} E* P~^{1/2}||_op <= 1/2 (paper: required for the moments to exist);
  * U_yy = min{ yy^ + z_{1-alpha_U/2} sigma_yy + B_y^2 sqrt(n ln(2/alpha_U)/2), n B_y^2 }, sigma_yy = sigma_2 (joint)
    or sigma_y (separate)  (alg6.py's U_spec uses z_{1-alpha_U} and ln(1/alpha_U); both are returned);
  * two bias-aware intervals for beta (paper check item #9): 'guaranteed', with the sampling variance
    sigma_bar^2 P~ G2 P~ from the public bound sigma_bar^2 on the conditional variances of the clipped response
    (Agreement.sigma_bar2, default B_y^2; valid for the projection coefficient beta* whether or not clipping binds,
    proofs Part B, Proposition S10b), and 'model', with the data-driven s~^2 (valid only under the working model:
    homoskedastic clipped errors, e.g. clipping not binding).  The Wald interval for theta_lambda is unchanged.
  * researcher-side publication (vfr/publish.py, PUBLICATION.md): stage1_rule(sigma_A1=...) and
    stage2_infer(sigma_A=...) run Algorithm 6 on R's published releases, whose block A carries R's noise E_R and
    whose other entries carry eta + E_R (block_noise, r1_unit_blocks); with sigma_A = 0 (the default) every output
    is bit-identical to before.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom, norm

Z = norm.ppf


def masked_noise(rng, R, p, dA, sigma):
    """Same draws as alg6.masked_noise."""
    M = rng.standard_normal((R, p, p))
    E = np.triu(M, 1)
    E = E + np.swapaxes(E, -1, -2)
    E[..., np.arange(p), np.arange(p)] = rng.standard_normal((R, p))
    E[..., :dA, :dA] = 0.0
    return sigma * E


def block_noise(rng, R, p, dA, sigma, sigma_A=0.0, exact00=True):
    """Noise of a published release (vfr/publish.py): s.d. sigma on every entry outside R's block A (as
    masked_noise, same draws first) and s.d. sigma_A on A's upper triangle, mirrored; A's (0, 0) entry (the cohort
    size n, invariant under replace-one) is left exact when exact00.  sigma_A = 0 returns masked_noise unchanged
    (same draws, same random-number consumption)."""
    E = masked_noise(rng, R, p, dA, sigma)
    if not sigma_A:
        return E
    M = rng.standard_normal((R, dA, dA))
    EA = np.triu(M, 1)
    EA = EA + np.swapaxes(EA, -1, -2)
    EA[..., np.arange(dA), np.arange(dA)] = rng.standard_normal((R, dA))
    if exact00:
        EA[..., 0, 0] = 0.0
    E[..., :dA, :dA] = sigma_A * EA
    return E


# =============================================================================================
# The stage-1 radius r_1: union bound, or the exact (1 - alpha_L) quantile by Monte Carlo
# =============================================================================================

R1_MODES = ('union', 'exact')
R1_CONF = 0.99                 # confidence of the upper bound on the Monte Carlo quantile
R1_MIN_DRAWS = 200_000
R1_EXCEED = 2_500              # draws: at least this many expected exceedances of the quantile
R1_MAX_DRAWS = 4_000_000
R1_SEED = 20261024             # public; the quantile is a function of public quantities only
R1_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r1_quantiles.json')
_CHUNK = 20_000                # draws per batch (fewer for large p: about 2e7 / p^2, so memory stays bounded)


def r1_union_unit(p, alpha_L):
    """Union-bound radius in units of sigma_1: 2 sqrt p + 2 sqrt(ln(1/alpha_L))."""
    return 2 * math.sqrt(p) + 2 * math.sqrt(math.log(1 / alpha_L))


def r1_draws(alpha_L):
    """Monte Carlo draws for the exact quantile: at least R1_EXCEED expected exceedances, at least
    R1_MIN_DRAWS, at most R1_MAX_DRAWS."""
    return int(min(R1_MAX_DRAWS, max(R1_MIN_DRAWS, math.ceil(R1_EXCEED / alpha_L))))


def _r1_key(dA, dO, alpha_L, draws, conf, seed):
    return f'dA={dA},dO={dO},alpha_L={float(alpha_L)!r},draws={draws},conf={float(conf)!r},seed={seed}'


def _read_cache(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _write_cache(path, key, entry):
    """Atomic read-merge-write; a lost race only costs a recomputation later."""
    try:
        d = _read_cache(path)
        d[key] = entry
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix='.r1_', suffix='.json')
        with os.fdopen(fd, 'w') as fh:
            json.dump(dict(sorted(d.items())), fh, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass


def r1_quantile_mc(dA, dO, alpha_L, draws, conf=R1_CONF, seed=R1_SEED):
    """Monte Carlo of lambda_max(E) for the unit stage-1 noise matrix E: symmetric (p x p, p = dA + dO), zero on
    R's block A (dA x dA), independent N(0, 1) on the released entries (upper triangle of B with its diagonal,
    and C), mirrored.  Returns the point estimate of the (1 - alpha_L) quantile and an upper confidence bound at
    level conf: the k-th order statistic with k - 1 the conf-quantile of Binomial(draws, 1 - alpha_L), so that
    P[ucb >= true quantile] >= conf."""
    p = dA + dO
    rng = np.random.default_rng([seed, dA, dO])
    lm = np.empty(draws)
    chunk = min(_CHUNK, max(500, int(2e7 / p ** 2)))     # = _CHUNK for p <= 31
    for s in range(0, draws, chunk):
        k = min(chunk, draws - s)
        lm[s:s + k] = np.linalg.eigvalsh(masked_noise(rng, k, p, dA, 1.0))[:, -1]
    j = int(binom.ppf(conf, draws, 1 - alpha_L))          # 0-based index of the order statistic
    j = min(j, draws - 1)
    point = float(np.quantile(lm, 1 - alpha_L))
    ucb = float(np.partition(lm, j)[j])
    return dict(point=point, ucb=ucb, draws=draws, conf=conf, seed=seed, index=j, dA=dA, dO=dO,
                alpha_L=float(alpha_L), union=r1_union_unit(p, alpha_L))


@lru_cache(maxsize=None)
def r1_quantile_exact(dA, dO, alpha_L, draws=None, conf=R1_CONF, seed=R1_SEED, cache_path=R1_CACHE):
    """Exact-mode radius in units of sigma_1: the upper confidence bound on the (1 - alpha_L) quantile of
    lambda_max of the unit stage-1 noise matrix (r1_quantile_mc).  Depends on (dA, dO, alpha_L) only.
    Cached in memory and in vfr/r1_quantiles.json (keyed by every input, so a cached value is reproducible)."""
    if not 0 < alpha_L < 1:
        raise ValueError('alpha_L must lie in (0, 1)')
    dA, dO = int(dA), int(dO)
    draws = r1_draws(alpha_L) if draws is None else int(draws)
    key = _r1_key(dA, dO, alpha_L, draws, conf, seed)
    if cache_path:
        hit = _read_cache(cache_path).get(key)
        if hit is not None:
            return float(hit['ucb'])
    entry = r1_quantile_mc(dA, dO, alpha_L, draws, conf, seed)
    if cache_path:
        _write_cache(cache_path, key, entry)
    return entry['ucb']


def r1_unit(p, dA, alpha_L, mode='union'):
    """r_1 / sigma_1 for the given mode."""
    if mode == 'union':
        return r1_union_unit(p, alpha_L)
    if mode == 'exact':
        return r1_quantile_exact(dA, p - dA, alpha_L)
    raise ValueError(f'r1_mode must be one of {R1_MODES}, not {mode!r}')


# Stage-1 radius for a published release (vfr/publish.py): the noise is sigma on B, C (the protocol's eta plus R's
# E_R) and sigma_A = ratio * sigma on A (E_R only), with A's (0, 0) entry exact.  The union bound needs only that
# every entry has variance <= sigma^2 (proofs Part B, Lemma S2 allows any mask and any variances <= sigma^2), so
# the union radius is unchanged; the exact mode uses a Monte Carlo of this structure, cached in its own file.
R1_PUB_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r1_quantiles_pub.json')


def r1_quantile_mc_blocks(dA, dO, alpha_L, ratio, draws, conf=R1_CONF, seed=R1_SEED):
    """As r1_quantile_mc for the unit noise of block_noise(sigma=1, sigma_A=ratio)."""
    p = dA + dO
    rng = np.random.default_rng([seed, dA, dO, 1])
    lm = np.empty(draws)
    chunk = min(_CHUNK, max(500, int(2e7 / p ** 2)))
    for s in range(0, draws, chunk):
        k = min(chunk, draws - s)
        lm[s:s + k] = np.linalg.eigvalsh(block_noise(rng, k, p, dA, 1.0, float(ratio)))[:, -1]
    j = min(int(binom.ppf(conf, draws, 1 - alpha_L)), draws - 1)
    return dict(point=float(np.quantile(lm, 1 - alpha_L)), ucb=float(np.partition(lm, j)[j]), draws=draws,
                conf=conf, seed=seed, index=j, dA=dA, dO=dO, alpha_L=float(alpha_L), ratio=float(ratio),
                union=r1_union_unit(p, alpha_L))


@lru_cache(maxsize=None)
def r1_quantile_exact_blocks(dA, dO, alpha_L, ratio, draws=None, conf=R1_CONF, seed=R1_SEED,
                             cache_path=R1_PUB_CACHE):
    """Exact-mode radius (units of sigma) for the published noise structure; cached as r1_quantile_exact."""
    if not 0 < alpha_L < 1:
        raise ValueError('alpha_L must lie in (0, 1)')
    if not 0 <= ratio <= 1:
        raise ValueError('ratio = sigma_A / sigma must lie in [0, 1]')
    dA, dO = int(dA), int(dO)
    draws = r1_draws(alpha_L) if draws is None else int(draws)
    key = _r1_key(dA, dO, alpha_L, draws, conf, seed) + f',ratio={float(ratio)!r}'
    if cache_path:
        hit = _read_cache(cache_path).get(key)
        if hit is not None:
            return float(hit['ucb'])
    entry = r1_quantile_mc_blocks(dA, dO, alpha_L, ratio, draws, conf, seed)
    if cache_path:
        _write_cache(cache_path, key, entry)
    return entry['ucb']


def r1_unit_blocks(p, dA, alpha_L, mode='union', ratio=0.0):
    """r_1 / sigma for noise of s.d. sigma off R's block and ratio * sigma on it; ratio = 0 is r1_unit."""
    if not ratio:
        return r1_unit(p, dA, alpha_L, mode)
    if mode == 'union':
        return r1_union_unit(p, alpha_L)
    if mode == 'exact':
        return r1_quantile_exact_blocks(dA, p - dA, alpha_L, float(ratio))
    raise ValueError(f'r1_mode must be one of {R1_MODES}, not {mode!r}')


def lambda_O_closed(A, B1, C1, gamma):
    """min{lam >= 0: lam_min(G1 + lam Pi_O) >= gamma} (Lemma S3(c)); inf if lam_min(A) <= gamma."""
    lamA = np.linalg.eigvalsh(A)[0]
    if lamA <= gamma:
        return np.inf
    S = B1 - C1.T @ np.linalg.solve(A - gamma * np.eye(A.shape[0]), C1)
    return max(0.0, gamma - np.linalg.eigvalsh(S)[0])


def cv_alpha(t, alpha):
    t = abs(t)
    f = lambda c: norm.cdf(c - t) - norm.cdf(-c - t) - (1 - alpha)
    return brentq(f, 0.0, t + 10.0)


def bias_aware_half(bbar, V, alpha):
    """Half-widths cv_alpha(bbar_j / sd_j) sd_j of the bias-aware interval, sd_j = sqrt(V_jj); inf where the bias
    bound is infinite, or where the noisy variance estimate V_jj is not positive (no valid finite interval exists,
    so the interval is unbounded rather than an error)."""
    v = np.diag(V)
    ok = np.isfinite(v) & (v > 0)
    sd = np.sqrt(np.where(ok, v, 1.0))
    return np.array([cv_alpha(bbar[j] / sd[j], alpha) * sd[j] if (ok[j] and np.isfinite(bbar[j])) else np.inf
                     for j in range(len(bbar))])


def assemble(A, B_triu, C):
    """G from R's exact A, the released upper triangle of B (mirrored) and C."""
    dA, dO = A.shape[0], B_triu.shape[0]
    B = np.triu(B_triu) + np.triu(B_triu, 1).T
    G = np.zeros((dA + dO, dA + dO))
    G[:dA, :dA] = A
    G[:dA, dA:] = C
    G[dA:, :dA] = C.T
    G[dA:, dA:] = B
    return G


def stage1_rule(G1, dA, sigma1, sigma2, alpha_L, theta_star, kappa_Psi, r1_mode='union', sigma_A1=0.0):
    """Stage-1 ridge rule.  r1_mode 'union': r_1 = sigma_1 (2 sqrt p + 2 sqrt(ln(1/alpha_L))); 'exact':
    r_1 = sigma_1 times the Monte Carlo (1 - alpha_L) quantile of lambda_max of the unit noise (upper bound).
    sigma_A1 > 0 (a published release, vfr/publish.py): R's block A carries noise of s.d. sigma_A1 <= sigma_1,
    and sigma_1, sigma_2 are the total s.d.s off A; sigma_A1 = 0 is the protocol's rule unchanged."""
    p = G1.shape[0]
    if sigma_A1:
        r1 = sigma1 * r1_unit_blocks(p, dA, alpha_L, r1_mode, sigma_A1 / sigma1)
    else:
        r1 = sigma1 * r1_unit(p, dA, alpha_L, r1_mode)
    lmin1 = np.linalg.eigvalsh(G1)[0]
    L_hat = max(0.0, lmin1 - r1)
    g_star = 2 * theta_star * sigma2 * np.sqrt(p)
    lam_I = max(0.0, g_star + r1 - lmin1)
    lam_O = lambda_O_closed(G1[:dA, :dA], G1[dA:, dA:], G1[:dA, dA:], g_star + r1)
    PiO = np.zeros((p, p))
    PiO[dA:, dA:] = np.eye(p - dA)
    if lam_O <= kappa_Psi * lam_I:
        lam, Psi, kind = lam_O, PiO, 'O'
    else:
        lam, Psi, kind = lam_I, np.eye(p), 'I'
    return dict(r1=r1, L_hat=L_hat, g_star=g_star, lam=float(lam), Psi=Psi, kind=kind, lam_I=float(lam_I),
                lam_O=float(lam_O), lmin1=float(lmin1), r1_mode=r1_mode)


def rss_fun(G, c, yy, lam, Psi):
    th = np.linalg.solve(G + lam * Psi, c[..., None])[..., 0]
    return yy - np.einsum('...i,...i->...', c, th) - lam * np.einsum('...i,ij,...j->...', th, Psi, th), th


def stage2_infer(G2, c2, yy2, n, dA, s1, sigma2, sigma_yy, B_y, alpha, alpha_L, alpha_U, B_pub, rng,
                 Bboot=2000, truncate=True, antithetic=True, intervals=True, sigma_bar2=None, sigma_A=0.0):
    """Gate, estimate, parametric bootstrap, RSS correction, the intervals.  rng: numpy Generator.
    intervals=False (a setting without the interval guarantee, e.g. the prediction setting): gate and estimate
    only; alpha and alpha_U are then unused and alpha_L only sized the stage-1 radius.

    sigma_bar2: public bound on Var(y~_i | X) (None: B_y^2).  Returned intervals (half-widths):
      half_theta            Wald interval for theta_lambda (mechanism variance only);
      half_beta_guaranteed  bias-aware interval for beta with V_guaranteed = Vmech + sigma_bar2 P~ G2 P~: the one
                            the protocol reports as guaranteed (Proposition S10b);
      half_beta_model       bias-aware interval with V_model = Vmech + s~^2 P~ G2 P~: valid only under the working
                            model (homoskedastic clipped errors, clipping not binding).
    half_beta and V are kept as aliases of half_beta_model and V_model (the earlier output, so that earlier results
    reproduce); new code should use the explicit names.  The random-number consumption is unchanged.

    sigma_A > 0 (a published release, vfr/publish.py): R's block A carries noise of s.d. sigma_A (R's own E_R),
    and sigma2, sigma_yy are the TOTAL s.d.s of the other entries (eta and E_R); the gate, the bootstrap (which then
    adds both noises) and the intervals use them.  sigma_A = 0 is the protocol's inference, bit for bit."""
    p = G2.shape[0]
    lam, Psi = s1['lam'], s1['Psi']
    Gl2 = G2 + lam * Psi
    gate = np.linalg.eigvalsh(Gl2)[0] / (2 * sigma2 * np.sqrt(p))
    out = dict(theta_hat_gate=float(gate))
    if gate < 1:
        out['refused'] = True
        return out
    out['refused'] = False
    P2 = np.linalg.inv(Gl2)
    th = P2 @ c2
    RSS = yy2 - c2 @ th - lam * th @ Psi @ th
    if not intervals:
        out.update(theta=th, RSS=float(RSS), P2=P2, shrinkage=-lam * P2 @ Psi @ th,
                   sigma2_trP=float(sigma2 * np.trace(P2)), intervals=False)
        return out
    sb2 = float(B_y) ** 2 if sigma_bar2 is None else float(sigma_bar2)
    if not (np.isfinite(sb2) and sb2 > 0):
        raise ValueError('sigma_bar2 must be a positive finite number')
    a_CI = alpha - alpha_L - alpha_U
    if not a_CI > 0:
        raise ValueError('alpha_CI = alpha - alpha_L - alpha_U must be positive when intervals are computed')
    Es = block_noise(rng, Bboot, p, dA, sigma2, sigma_A)
    fs = sigma2 * rng.standard_normal((Bboot, p))
    gs = sigma_yy * rng.standard_normal(Bboot)
    if antithetic:
        Es = np.concatenate([Es, -Es]); fs = np.concatenate([fs, -fs]); gs = np.concatenate([gs, -gs])
    Gb = G2[None] + Es
    keep = np.ones(len(Gb), bool)
    if truncate:
        w, U = np.linalg.eigh(Gl2)
        Wm = U @ np.diag(w ** -0.5) @ U.T
        nr = np.abs(np.linalg.eigvalsh(Wm[None] @ Es @ Wm[None]))
        keep = nr.max(axis=1) <= 0.5
    RSSb, thb = rss_fun(Gb[keep], c2[None] + fs[keep], yy2 + gs[keep], lam, Psi)
    Vmech = np.cov(thb, rowvar=False)
    Corr = RSSb.mean() - RSS
    s2 = max(RSS - Corr, 0.0) / (n - p)
    z = Z(1 - a_CI / 2)
    se_m = np.sqrt(np.diag(Vmech))
    PGP = P2 @ G2 @ P2
    V = Vmech + s2 * PGP                       # working model (data-driven s~^2)
    V_g = Vmech + sb2 * PGP                    # guaranteed (public bound sigma_bar^2)
    U_spec = yy2 + Z(1 - alpha_U) * sigma_yy + B_y ** 2 * np.sqrt(n * np.log(1 / alpha_U) / 2)
    U_yy = min(yy2 + Z(1 - alpha_U / 2) * sigma_yy + B_y ** 2 * np.sqrt(n * np.log(2 / alpha_U) / 2), n * B_y ** 2)
    L_hat = s1['L_hat']
    priv = np.sqrt(U_yy / L_hat) if L_hat > 0 else np.inf
    Bb = min(B_pub, priv)
    bbar = lam * np.linalg.norm(Psi @ P2, axis=0) * Bb
    half_beta = bias_aware_half(bbar, V, a_CI)
    half_g = bias_aware_half(bbar, V_g, a_CI)
    out.update(theta=th, RSS=float(RSS), Corr=float(Corr), s2=float(s2), Vmech=Vmech, V=V, half_theta=z * se_m,
               half_beta=half_beta, half_beta_model=half_beta, V_model=V, half_beta_guaranteed=half_g,
               V_guaranteed=V_g, sigma_bar2=sb2, U_yy=float(U_yy), U_spec=float(U_spec), B_beta=float(Bb), bbar=bbar, P2=P2,
               kept=float(keep.mean()), shrinkage=-lam * P2 @ Psi @ th, sigma2_trP=float(sigma2 * np.trace(P2)),
               z=float(z), alpha_CI=float(a_CI), intervals=True)
    return out


# Outputs of stage2_infer by their power of the units of y (rescale_y, vfr/dp.py y_scale): estimates, half-widths and
# bounds on beta scale with y; variances, the RSS and the bounds on y'y with y^2.  Everything else (the gate, P2,
# lambda, the kept share, z, alpha_CI) depends on G and its noise only.
Y_POWER = dict(theta=1, shrinkage=1, sigma2_trP=1, half_theta=1, half_beta=1, half_beta_model=1,
               half_beta_guaranteed=1, B_beta=1, bbar=1,
               RSS=2, Corr=2, s2=2, Vmech=2, V=2, V_model=2, V_guaranteed=2, sigma_bar2=2, U_yy=2, U_spec=2)


def unscale_y(res, a):
    """stage2_infer's output for the rescaled response y' = a y, mapped back to the original units of y: each entry of
    Y_POWER divided by a or a^2 (an interval theta' +- h' becomes theta'/a +- h'/a, a > 0, so it covers theta iff the
    scaled one covers a theta).  The ridge rule (lambda, Psi, L_hat, the gate) depends on G and its noise only, so it
    needs no mapping.  a = 1 returns the same values; the result records y_scale = a."""
    if res is None:
        return None
    a = float(a)
    if not a > 0:
        raise ValueError('the rescaling a must be positive')
    out = dict(res)
    if a != 1.0:
        for k, pw in Y_POWER.items():
            if k in out and out[k] is not None:
                out[k] = out[k] / a ** pw
    out['y_scale'] = a
    return out


def one_release_interval_labels(lam: float) -> dict:
    """What the intervals of a ONE-release run (Agreement.releases = 'one') are guaranteed to do (paper, Appendix E,
    Section S11; ONE_RELEASE.md).  lambda and L_hat are read from the same noisy release as the estimate, so the
    two-release guarantees do not carry over:
      * Wald interval for theta_lambda: only the finite-sample bound of Theorem S11c (alpha_CI plus selection and
        remainder terms, vacuous at the operating point) and its first-order asymptotics; with the ridge off also
        Theorem S11b (the two-release bound at sigma_one plus pi_on);
      * bias-aware intervals for beta: with the ridge off (lambda = 0) the bias term vanishes and Theorem S11b's
        union bound gives the guarantee; with the ridge on it is open (not proved; simulation evidence only).
    The two-release outputs carry no labels (their guarantees are those of the paper, unchanged)."""
    off = float(lam) == 0.0
    wald = ('one release: Theorem S11c bound (finite sample with selection terms; first-order asymptotic), '
            + ('and S11b with the ridge off' if off else 'not an exact 1 - alpha_CI guarantee'))
    ba = 'ridge off: guaranteed (S11b)' if off else 'ridge on: not proved, simulation evidence only'
    return dict(schedule='one', ridge_on=not off, half_theta=wald, half_beta_guaranteed=ba,
                half_beta_model=ba + ' (and only under the working model)')

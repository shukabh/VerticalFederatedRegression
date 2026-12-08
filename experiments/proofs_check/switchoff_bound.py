"""A spectral bound on where the stage-1 ridge switches off (proofs, Part B, Theorem S8b), and its check against the
simulated switch-off of the evaluation (reports/v31_settings/sim_I.json, reports/v31_eval/sim_accuracy.json,
reports/v31_P2/sim_P2.json, reports/v31_settings/sim_P.json).

Theorem S8b (proved): for a fixed symmetric G, the masked stage-1 noise E_1 of scale sigma_1 and any t, s >= 0,
    P[lambda_min(G + E_1) <= t] <= P[X <= t + s] / Phi(s / (sqrt(2) sigma_1)),
    X = lambda_min(diag(mu(G)) + sigma_1 W),  W a GOE matrix (off-diagonal variance 1, diagonal variance 2),
so (s = 0) the ridge is on with probability at most 2 P[X < g*_1].  The law of X depends on the eigenvalues mu(G)
only and is stochastically increasing in them.  With G = n Sigma the switch-off size of the GOE comparison,
    N* = inf{n : lambda_min(n diag(mu(Sigma)) + sigma_1 W) >= g*_1},
gives P[ridge on at n] <= 2 P[N* > n], so the (1 - alpha/2) quantile of N* is a size from which the ridge is off with
probability at least 1 - alpha.  In units of n_off = g*_1 / ell, m* = N*/n_off depends only on
t = g*_1/sigma_1 (public, the same at every epsilon) and on the spectrum of Sigma/ell.

The quantile is computed like the exact radius r_1 (Proposition S7): M independent draws of m*, the order statistic
m_(j+1) with j the c-quantile of Bin(M, 1 - alpha/2); P[m_(j+1) >= true quantile] >= c (c = 0.99).  Each m* is the
root of the concave increasing function m -> lambda_min(m t D + W) - t (D = diag(mu(Sigma)/ell)), found by Newton's
method from m = 0, which increases monotonically to the root.

Checks: (1) the direct masked-noise switch-off for G = m n_off Sigma with Sigma's own eigenvectors; (2) the shares
reported by the evaluation (fresh cohort per release); (3) the bound averaged over the evaluation's cohorts
(same seeds as run_noff), which bounds the unconditional share; (4) reproduction of the evaluation's shares from those
cohorts with the stage-1 rule (vectorized, scommon.stage1_vec), which validates t.

Run from the repository root:  python3 experiments/proofs_check/switchoff_bound.py   (about 20 minutes on 4 cores)
Output: experiments/proofs_check/out/switchoff_bound.json and switchoff_bound.txt.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import binom, beta as beta_dist, norm

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
for sub in ('experiments/v31_P2', 'experiments/v31_settings', 'experiments/v31_eval', 'implementation'):
    sys.path.insert(0, os.path.join(ROOT, sub))

import scommon as cs  # noqa: E402
import sim_accuracy as sa  # noqa: E402
import p2common as pc  # noqa: E402
from vfr import solve  # noqa: E402

OUT = os.path.join(ROOT, 'experiments', 'proofs_check', 'out')
os.makedirs(OUT, exist_ok=True)
P, DA = 11, 5
M_DRAWS = int(os.environ.get("SWITCHOFF_M", 1_000_000))
CONF = 0.99
CHUNK = 100_000
SEED = 20261208
ALPHAS = (0.05, 0.01)
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def goe(rng, R, p):
    Z = rng.standard_normal((R, p, p))
    return (Z + np.swapaxes(Z, 1, 2)) / math.sqrt(2.0)          # off-diagonal N(0,1), diagonal N(0,2)


def mstar(D, t, W, tol=1e-11, it=60):
    """Per draw: inf{m >= 0: lambda_min(m t diag(D) + W) >= t}, D >= 1 sorted.  Newton from m = 0."""
    R = W.shape[0]
    m = np.zeros(R)
    TD = t * D
    act = np.ones(R, bool)
    w0 = np.linalg.eigvalsh(W)[:, 0]
    m[w0 >= t] = 0.0
    act &= w0 < t
    for _ in range(it):
        if not act.any():
            break
        idx = np.where(act)[0]
        A = W[idx] + m[idx, None, None] * np.diag(TD)[None]
        w, v = np.linalg.eigh(A)
        f = w[:, 0] - t
        fp = np.einsum('ri,i,ri->r', v[:, :, 0], TD, v[:, :, 0])
        step = -f / fp
        m[idx] = m[idx] + step
        act[idx] = np.abs(step) > tol * np.maximum(1.0, m[idx])
    return m


def mstar_draws(D, t, M=M_DRAWS, seed=SEED):
    rng = np.random.default_rng([seed, len(D)])
    out = np.empty(M)
    for s in range(0, M, CHUNK):
        k = min(CHUNK, M - s)
        out[s:s + k] = mstar(D, t, goe(rng, k, len(D)))
    return out


def order_stat_ucb(x, a, conf=CONF):
    """Upper confidence bound (level conf) on the (1 - a) quantile of x's law; exact level (M - j)/(M + 1)."""
    M = len(x)
    j = int(binom.ppf(conf, M, 1 - a))
    j = min(j, M - 1)
    return float(np.partition(x, j)[j]), (M - j) / (M + 1), float(np.quantile(x, 1 - a))


def cp_upper(k, n, conf=CONF):
    return 1.0 if k >= n else float(beta_dist.ppf(conf, k + 1, n - k))


# --------------------------------------------------------------------------------------------- inputs
def settings_t():
    """t = (g* + r_1)/sigma_1 for each setting, from the evaluation's own numbers.  sigma_1 = r_1/q."""
    qI = solve.r1_unit(P, DA, 0.0025, 'exact')
    qP = solve.r1_unit(P, DA, 0.75, 'exact')
    qP0 = solve.r1_unit(P, DA, 0.5, 'exact')
    qU = solve.r1_unit(P, DA, 0.0025, 'union')
    jI = json.load(open(os.path.join(ROOT, 'reports/v31_settings/sim_I.json')))['noff_check']
    jP = json.load(open(os.path.join(ROOT, 'reports/v31_P2/sim_P2.json')))['noff_check']
    jP0 = json.load(open(os.path.join(ROOT, 'reports/v31_settings/sim_P.json')))['noff_check']
    jprev = json.load(open(os.path.join(ROOT, 'reports/v31_eval/sim_accuracy.json')))['noff_check']
    out = {}
    # sigma_2/sigma_1 = (Delta/Delta_G) sqrt(f1/(1-f1)): read it off setting I (f1 = 0.25) and rescale for f1 = 0.1
    ratios = {}
    for r in jI:
        ratios[r['eps']] = r['g_star'] / (2 * 2.5 * math.sqrt(P)) / (r['r1'] / qI)
    rat = ratios[1.0]
    log('sigma_2/sigma_1 at f1 = 0.25 (std population), by eps:', {k: round(v, 6) for k, v in ratios.items()})
    def entry(name, pop, theta, q, rows, f1, sig_ratio=None):
        rows = [r for r in rows if r.get('pop', 'std') == pop and r.get('setting', name) in (name, 'P2')]
        if sig_ratio is None:
            r = [x for x in rows if x['eps'] == 1.0][0]
            s1 = r['r1'] / q
            sig_ratio = r['g_star'] / (2 * theta * math.sqrt(P)) / s1
        t = 2 * theta * math.sqrt(P) * sig_ratio + q
        shares = {}
        for x in rows:
            shares.setdefault(x['mult'], []).append(x['frac_off'])
        return dict(theta=theta, q=q, f1=f1, sigma2_over_sigma1=sig_ratio, t=t, pop=pop,
                    sim_share_off={str(k): v for k, v in sorted(shares.items())},
                    eps=sorted({x['eps'] for x in rows}), n_off={str(x['eps']): x['n_off'] for x in rows
                                                                 if x['mult'] == 1.0})
    out['I'] = entry('I', 'std', 2.5, qI, jI, 0.25)
    out['prev'] = entry('prev', 'std', 2.5, qU, jprev, 0.1, sig_ratio=rat * math.sqrt((0.1 / 0.9) / (0.25 / 0.75)))
    out['P'] = entry('P2', 'std', 1.5, qP, jP, 0.25)
    out['P0'] = entry('P_old', 'std', 0.5, qP0, jP0, 0.2)
    out['P_bn'] = entry('P2', 'bn', 1.5, qP, jP, 0.25)
    return out


def sigma_of(kind):
    M = sa.pop_moments(0.5) if kind == 'std' else pc.pop_moments('bn', 0.5)
    S = np.asarray(M['Sigma'])
    return S, float(M['ell'])


def masked_share_off(S, ell, t, ms, rng, R=200_000):
    """Direct check: G = m n_off Sigma (Sigma's eigenvectors), masked noise; share with lambda_min >= g*_1."""
    w, V = np.linalg.eigh(S)
    res = {}
    for m in ms:
        G = (V * (m * t * w / ell)) @ V.T          # in units of sigma_1
        k = 0
        for s in range(0, R, CHUNK):
            r = min(CHUNK, R - s)
            k += int(np.sum(np.linalg.eigvalsh(G[None] + solve.masked_noise(rng, r, P, DA, 1.0))[:, 0] >= t))
        res[m] = k / R
    return res


def cohort_check(name, st_entry, S_kind, ms, reps=200, eps=1.0, R_goe=20_000):
    """The evaluation's cohorts (seeds of run_noff): (a) stage-1 rule share off, reproduced; (b) the conditional
    bound 2 P[X < g*_1 | spectrum of G] averaged over the cohorts (bounds the unconditional share on)."""
    pop = sa.population(0.5)
    ell = st_entry['ell']
    t = st_entry['t']
    q = st_entry['q']
    n_off = st_entry['n_off'][str(eps)]
    out = {}
    rng_goe = np.random.default_rng([SEED, 3])
    for m in ms:
        n = int(round(m * n_off))
        ss = np.random.SeedSequence([cs.BASE_SEED, 7, int(eps * 10), int(m * 100)])
        rd, rn = [np.random.default_rng(s) for s in ss.spawn(2)]
        Gs = np.empty((reps, P, P))
        for r in range(reps):
            if name == 'I' or name == 'prev':
                Z, _, _ = pop.draw(n, rd)
            else:
                Zd, _ = pc.draw_both(pop, n, rd)
                Z = Zd[S_kind]
            Gs[r] = Z.T @ Z
        # sigma_1 for this eps: g*_1 = n_off ell = t sigma_1
        s1 = n_off * ell / t
        s2 = st_entry['sigma2_over_sigma1'] * s1
        st = dict(theta_star=st_entry['theta'], kappa_Psi=2.0, alpha_L=st_entry['alpha_L'],
                  r1_mode=st_entry['r1_mode'])
        E1 = solve.masked_noise(rn, reps, P, DA, s1)
        v = cs.stage1_vec(Gs + E1, DA, s1, s2, st)
        share_rule = float(np.mean(v['lam'] == 0))
        # conditional bound per cohort
        mus = np.linalg.eigvalsh(Gs) / s1
        W = goe(rng_goe, R_goe, P)
        bnd = []
        for mu in mus:
            X = np.linalg.eigvalsh(np.diag(mu)[None] + W)[:, 0]
            bnd.append(min(1.0, 2 * np.mean(X < t)))
        out[m] = dict(n=n, share_off_rule=share_rule, bound_on_mean=float(np.mean(bnd)),
                      bound_on_cohort_median=float(np.median(bnd)),
                      lmin_G_over_noff_ell_range=[float(mus[:, 0].min() * s1 / (n_off * ell)),
                                                   float(mus[:, 0].max() * s1 / (n_off * ell))])
    return out


def main():
    t0 = time.time()
    T = settings_t()
    alphaL = {'I': 0.0025, 'prev': 0.0025, 'P': 0.75, 'P0': 0.5, 'P_bn': 0.75}
    mode = {'I': 'exact', 'prev': 'union', 'P': 'exact', 'P0': 'exact', 'P_bn': 'exact'}
    Sig = {k: sigma_of(k) for k in ('std', 'bn')}
    res = {}
    for name, e in T.items():
        S, ell = Sig[e['pop']]
        e['ell'] = ell
        e['alpha_L'] = alphaL[name]
        e['r1_mode'] = mode[name]
        mu = np.linalg.eigvalsh(S)
        D = mu / ell
        e['spectrum_Sigma'] = [float(x) for x in mu]
        e['bracket_upper_0.05'] = 1 + 6.303 / e['t']
        log(f'\n[{name}] pop={e["pop"]} t = g*_1/sigma_1 = {e["t"]:.4f}  (theta*={e["theta"]}, q={e["q"]:.4f}, '
            f'sigma2/sigma1={e["sigma2_over_sigma1"]:.4f}); ell={ell:.5f}; mu/ell[:4]={np.round(D[:4], 4)}')
        ms = mstar_draws(D, e['t'])
        e['mstar_mean'] = float(ms.mean())
        e['mstar_quantiles'] = {str(a): float(np.quantile(ms, a)) for a in (0.01, 0.05, 0.5, 0.95, 0.975, 0.995)}
        e['switchoff_bound'] = {}
        for a in ALPHAS:
            ucb, lev, pt = order_stat_ucb(ms, a / 2)
            e['switchoff_bound'][str(a)] = dict(m_ucb=ucb, exact_level_one_draw=lev, m_point=pt,
                                                guaranteed_prob_on_at_most=2 * lev)
            log(f'   alpha = {a}: ridge off w.p. >= 1 - alpha from m = {ucb:.4f} n_off (point {pt:.4f}; '
                f'exact level of P[m* > m_hat] = {lev:.5f})')
        log(f'   bracket (Weyl, worst case over spectra) at alpha 0.05: {e["bracket_upper_0.05"]:.4f} n_off')
        grid = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
        e['bound_on_grid'] = {str(m): min(1.0, 2 * float(np.mean(ms > m))) for m in grid}
        e['bound_on_grid_cp99'] = {str(m): min(1.0, 2 * cp_upper(int(np.sum(ms > m)), len(ms))) for m in grid}
        rng = np.random.default_rng([SEED, 11, len(res)])
        direct = masked_share_off(S, ell, e['t'], grid, rng)
        e['direct_share_off_fixedG'] = {str(m): v for m, v in direct.items()}
        log('   m   | bound on P(on) | direct P(on), G = m n_off Sigma | simulated share on (fresh cohorts, by eps)')
        for m in grid:
            sim = e['sim_share_off'].get(str(m))
            sims = '' if sim is None else ' '.join(f'{1 - x:.3f}' for x in sim)
            log(f'   {m:.1f} | {e["bound_on_grid"][str(m)]:.4f} | {1 - direct[m]:.4f} | {sims}')
        res[name] = e
        log(f'   [{time.time() - t0:.0f}s]')
    # cohort checks at eps = 1
    for name, kind in (('I', 'std'), ('P', 'std'), ('P_bn', 'bn'), ('prev', 'std')):
        cc = cohort_check(name, res[name], kind, (1.0, 1.2, 1.4))
        res[name]['cohort_check_eps1'] = {str(m): v for m, v in cc.items()}
        log(f'\n[{name}] cohorts of the evaluation (eps = 1, 200 each):')
        for m, v in cc.items():
            log(f'   m = {m}: rule share off = {v["share_off_rule"]:.3f} (reported '
                f'{res[name]["sim_share_off"].get(str(m), ["-"])[1] if str(m) in res[name]["sim_share_off"] else "-"});'
                f' mean over cohorts of the bound on P(on) = {v["bound_on_mean"]:.4f};'
                f' lmin(G)/(n_off ell) in {np.round(v["lmin_G_over_noff_ell_range"], 3)}')
    json.dump(res, open(os.path.join(OUT, 'switchoff_bound.json'), 'w'), indent=1)
    open(os.path.join(OUT, 'switchoff_bound.txt'), 'w').write('\n'.join(LOG) + '\n')
    log(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()

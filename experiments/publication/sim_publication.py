"""Researcher-side publication (implementation/PUBLICATION.md, vfr/publish.py): utility cost and membership inference.

Plaintext simulation on the synthetic population (sim_core.Population(r2=0.5, seed=0), the one of
experiments/v31_settings and v31_P2): the protocol's releases are simulated exactly as in those studies (vfr/dp.py
Calibrate, vfr/solve.py noise and Algorithm 6), and R's publication adds E_R as vfr/publish.py does (sampler='float';
the exact sampler differs only by the 2^-40 grid).  The mechanism is identical to the encrypted one.

Grid: settings I and P (vfr/dp.py SETTINGS), protocol eps in {1, 4} (delta 1e-9), publication off or
eps_pub in {1, 4} (delta_pub 1e-9, f1_pub = f1), n in the usual grid (100 ... 100,000), 200 cohorts per n (the
cohorts of experiments/v31_eval/sim_accuracy.py at R^2 = 0.5).  Per cohort and eps one protocol run (stage-1 and
stage-2 noise) shared by the three publication arms; per arm the stage-1 rule, the gate and the solve on what that
arm reports (off: the protocol's statistics; on: the published releases, total noise), and under setting I the
intervals of solve.stage2_infer (B = 2000 antithetic pairs).

Membership inference against O (mi): O knows eta and its whole register, so from a release it recovers the
cohort's moments over its register up to E_R:  T = sum_{i in cohort} phi(x_O,i, y_i) + E_R  (phi = x_O, y,
triu(x_O x_O^T), x_O y, y^2; 35 entries; stage 1 and stage 2 combined by inverse variance).  For a target record j
(O-row known), H1: j in the cohort, H0: not.  The attack is the Gaussian likelihood-ratio test
s = a^T (T - n mu),  a = (n Sigma_phi + D)^{-1} (phi_j - mu),  threshold at the midpoint; analytic advantage
2 Phi(M~_j / 2) - 1 with M~_j^2 = (phi_j - mu)^T (n Sigma_phi + D)^{-1} (phi_j - mu) (D = 0: 2 Phi(M_j/(2 sqrt n)) - 1).

    python experiments/publication/sim_publication.py run [--reps 200] [--workers 4]
    python experiments/publication/sim_publication.py mi
    python experiments/publication/sim_publication.py summarize
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'v31_settings'))
import scommon as cs  # noqa: E402
from scommon import ev, solve, dp  # noqa: E402
import sim_accuracy as sa  # noqa: E402  (experiments/v31_eval/sim_accuracy.py)
from vfr import publish as pb  # noqa: E402

REPORT = os.path.join(ROOT, 'reports', 'publication')
WORK = os.path.join(ROOT, 'experiments', '_work', 'publication')
os.makedirs(REPORT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)

NS = sa.NS
EPS = [1.0, 4.0]
EPS_PUB = [None, 1.0, 4.0]          # None: publication off (what R holds; equals the protocol's own outputs)
DELTA_PUB = 1e-9
SETTINGS = ['I', 'P']
P, DA, R2 = 11, 5, 0.5


def arm(e):
    return 'off' if e is None else f'pub{e:g}'


def agreement(pop, st, eps_pub=1.0):
    return dp.Agreement(n_R_max=1, n_bar_O=1, d_R=pop.d_R, d_O=pop.d_O, B_R=pop.B_R, B_O=pop.B_O, B_y=pop.B_y,
                        publish=True, eps_pub=eps_pub, delta_pub=DELTA_PUB, **st)


def sigmas(pop, st, eps, eps_pub):
    """Protocol calibration and the total s.d.s of what the arm reports."""
    cl = cs.calibrate(eps, pop.B_R, pop.B_O, pop.B_y, pop.d_R, pop.d_O, st['f1'])
    sig = {'1': cl['sigma1'], '2': cl['sigma2'], 'yy': cl['sigma_yy']}
    if eps_pub is None:
        return cl, None, dict(sigma1=sig['1'], sigma2=sig['2'], sigma_yy=sig['yy'], sigma_A1=0.0, sigma_A2=0.0)
    cal = pb.calibrate_pub(agreement(pop, st, eps_pub))
    return cl, cal, pb.total_sigmas(sig, cal)


def r1_of(ts, st):
    ratio = ts['sigma_A1'] / ts['sigma1']
    return ts['sigma1'] * solve.r1_unit_blocks(P, DA, st['alpha_L'], st['r1_mode'], ratio)


def stage1(Gs, ts, st):
    """Vectorized stage-1 rule (scommon.stage1_vec) with the arm's radius: stage1_vec uses sigma1 only through
    r_1 = sigma1 * r1_unit, so it is passed sigma1_eff = r_1 / r1_unit."""
    s1eff = r1_of(ts, st) / cs.r1_unit(P, DA, st)
    return cs.stage1_vec(Gs, DA, s1eff, ts['sigma2'], st)


def n_off(ts, st, ell):
    g = 2 * st['theta_star'] * ts['sigma2'] * math.sqrt(P)
    r1 = r1_of(ts, st)
    return (g + r1) / ell, g, r1


def run_cell(name, n, reps):
    t0 = time.time()
    st = dp.setting(name)
    pop = sa.population(R2)
    M = sa.pop_moments(R2)
    ss = np.random.SeedSequence([cs.BASE_SEED, int(round(R2 * 100)), n])        # the cohorts of sim_accuracy.py
    ss_data = ss.spawn(1)[0]
    ss_run = np.random.SeedSequence([cs.BASE_SEED, 4242, n, SETTINGS.index(name)])
    ss_eps = ss_run.spawn(len(EPS) + 1)
    rng_d = np.random.default_rng(ss_data)
    Gs = np.empty((reps, P, P)); cv = np.empty((reps, P)); yys = np.empty(reps); b_ols = np.empty((reps, P))
    for r in range(reps):
        Z, y, _ = pop.draw(n, rng_d)
        Gs[r], cv[r], yys[r] = Z.T @ Z, Z.T @ y, float(y @ y)
        b_ols[r] = np.linalg.solve(Gs[r], cv[r])
    nA, nE = len(EPS_PUB), len(EPS)
    out = dict(n=n, reps=reps, b_ols=b_ols, mse_ols=sa.pred_mse(b_ols, M),
               theta=np.empty((nE, nA, reps, P)), theta_lam=np.empty((nE, nA, reps, P)),
               lam=np.empty((nE, nA, reps)), refused=np.empty((nE, nA, reps), bool),
               gate=np.empty((nE, nA, reps)), mse_pred=np.empty((nE, nA, reps)))
    infer = st['intervals']
    if infer:
        for k in ('half_theta', 'half_beta_g'):
            out[k] = np.full((nE, nA, reps, P), np.nan)
        out['kept'] = np.full((nE, nA, reps), np.nan)
    rng_inf = np.random.default_rng(ss_eps[-1])
    for k, eps in enumerate(EPS):
        rng = np.random.default_rng(ss_eps[k])
        Z1 = solve.masked_noise(rng, reps, P, DA, 1.0)               # protocol: stage 1, stage 2, c, y'y (unit)
        Z2 = solve.masked_noise(rng, reps, P, DA, 1.0)
        f2 = rng.standard_normal((reps, P)); g2 = rng.standard_normal(reps)
        ER1 = solve.block_noise(rng, reps, P, DA, 1.0, 1.0)          # R's E_R (unit; common to both eps_pub)
        ER2 = solve.block_noise(rng, reps, P, DA, 1.0, 1.0)
        fR = rng.standard_normal((reps, P)); gR = rng.standard_normal(reps)
        for a, ep in enumerate(EPS_PUB):
            cl, cal, ts = sigmas(pop, st, eps, ep)
            R1 = 0.0 if cal is None else cal['sigma_R1']
            R2_ = 0.0 if cal is None else cal['sigma_R2']
            G1 = Gs + cl['sigma1'] * Z1 + R1 * ER1
            G2 = Gs + cl['sigma2'] * Z2 + R2_ * ER2
            c2 = cv + cl['sigma2'] * f2 + R2_ * fR
            yy2 = yys + cl['sigma_yy'] * g2 + R2_ * gR
            s1 = stage1(G1, ts, st)
            so = ev.stage2_solve(G2, c2, s1['lam'], s1['Psi'], ts['sigma2'])
            out['theta'][k, a], out['refused'][k, a], out['gate'][k, a] = so['theta'], so['refused'], so['gate']
            out['lam'][k, a] = s1['lam']
            out['theta_lam'][k, a] = np.linalg.solve(Gs + s1['lam'][:, None, None] * s1['Psi'], cv[..., None])[..., 0]
            thz = np.where(so['refused'][:, None], 0.0, so['theta'])
            out['mse_pred'][k, a] = sa.pred_mse(thz, M)
            if infer:
                for r in range(reps):
                    if so['refused'][r]:
                        continue
                    sd = dict(lam=s1['lam'][r], Psi=s1['Psi'][r], L_hat=s1['L_hat'][r])
                    res = solve.stage2_infer(G2[r], c2[r], yy2[r], n, DA, sd, ts['sigma2'], ts['sigma_yy'], pop.B_y,
                                             st['alpha'], st['alpha_L'], st['alpha_U'], np.inf, rng_inf,
                                             sigma_A=ts['sigma_A2'])
                    out['half_theta'][k, a, r] = res['half_theta']
                    out['half_beta_g'][k, a, r] = res['half_beta_guaranteed']
                    out['kept'][k, a, r] = res['kept']
    np.savez_compressed(os.path.join(WORK, f'cell_{name}_n_{n}.npz'), **out)
    return f'[{name}] n={n}: {time.time() - t0:.0f}s'


def _r1_job(args):
    alpha_L, ratio = args
    return args, solve.r1_quantile_mc_blocks(DA, P - DA, alpha_L, ratio, solve.r1_draws(alpha_L))


def precompute_r1(workers):
    """Fill vfr/r1_quantiles_pub.json for every (setting, eps, eps_pub) ratio, in worker processes."""
    pop = sa.population(R2)
    todo = set()
    for name in SETTINGS:
        st = dp.setting(name)
        for eps in EPS:
            for ep in EPS_PUB[1:]:
                _, _, ts = sigmas(pop, st, eps, ep)
                todo.add((st['alpha_L'], float(ts['sigma_A1'] / ts['sigma1'])))
    have = solve._read_cache(solve.R1_PUB_CACHE)
    jobs = []
    for al, ra in sorted(todo):
        key = solve._r1_key(DA, P - DA, al, solve.r1_draws(al), solve.R1_CONF, solve.R1_SEED) + f',ratio={ra!r}'
        if key not in have:
            jobs.append((al, ra))
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for (al, ra), entry in ex.map(_r1_job, jobs):
                key = solve._r1_key(DA, P - DA, al, entry['draws'], entry['conf'], entry['seed']) + f',ratio={ra!r}'
                solve._write_cache(solve.R1_PUB_CACHE, key, entry)
                print(f'r1 pub: alpha_L={al} ratio={ra:.4f}: {entry["ucb"]:.4f} (union {entry["union"]:.4f})', flush=True)
        solve.r1_quantile_exact_blocks.cache_clear()


def cmd_run(a):
    sa.pop_moments(R2)
    for name in SETTINGS:
        st = dp.setting(name)
        if st['r1_mode'] == 'exact':
            solve.r1_quantile_exact(DA, P - DA, st['alpha_L'])
    precompute_r1(a.workers)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        jobs = [ex.submit(run_cell, name, n, a.reps) for n in sorted(NS, reverse=True) for name in SETTINGS
                if a.force or not os.path.exists(os.path.join(WORK, f'cell_{name}_n_{n}.npz'))]
        for j in jobs:
            print(j.result(), flush=True)


# ------------------------------------------------------------------------------------------- membership inference
def phi(Z, y):
    """O-register moments of each row: x_O, y, triu(x_O x_O^T), x_O y, y^2 (35 entries for d_O = 6)."""
    xO = Z[:, DA:]
    iu = np.triu_indices(xO.shape[1])
    quad = (xO[:, :, None] * xO[:, None, :])[:, iu[0], iu[1]]
    return np.hstack([xO, y[:, None], quad, xO * y[:, None], (y * y)[:, None]])


def noise_diag(cal, dO=6):
    """Variance of E_R on each phi entry after O subtracts eta: entries of both releases (x_O sums, triu B)
    combined by inverse variance; entries with y only in stage 2."""
    if cal is None:
        return np.zeros(dO + 1 + dO * (dO + 1) // 2 + dO + 1)
    v1, v2 = cal['sigma_R1'] ** 2, cal['sigma_R2'] ** 2
    both = 1.0 / (1.0 / v1 + 1.0 / v2)
    return np.concatenate([np.full(dO, both), [v2], np.full(dO * (dO + 1) // 2, both), np.full(dO, v2), [v2]])


MI_NS = [25, 100, 250, 1000, 2500, 10000]
MI_NS_ANALYTIC = [25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 100000]
MI_POOL = 1_000_000
MI_TRIALS = 50000


def cmd_mi(a):
    t0 = time.time()
    pop = sa.population(R2)
    st = dp.setting('I')                                         # f1_pub = f1 = 0.25 in both settings
    rng = np.random.default_rng([cs.BASE_SEED, 8080])
    rows = []
    for s in range(0, MI_POOL, 250_000):
        Z, y, _ = pop.draw(250_000, rng)
        rows.append(phi(Z, y))
    Phi = np.vstack(rows)
    mu = Phi.mean(0)
    Sig = np.cov(Phi, rowvar=False)
    Dv = Phi - mu
    Minv = np.linalg.inv(Sig)
    M2 = np.einsum('ij,jk,ik->i', Dv, Minv, Dv)
    Mj = np.sqrt(M2)
    q = {'median': 0.5, 'p90': 0.9, 'p99': 0.99}
    targets = {k: int(np.argsort(Mj)[int(v * (len(Mj) - 1))]) for k, v in q.items()}
    cals = {arm(e): (None if e is None else pb.calibrate_pub(agreement(pop, st, e))) for e in EPS_PUB}
    sub = Dv[rng.choice(len(Dv), 20000, replace=False)]           # records for the record-averaged advantage
    analytic = []
    for n in MI_NS_ANALYTIC:
        for name, cal in cals.items():
            C = n * Sig + np.diag(noise_diag(cal))
            Ci = np.linalg.inv(C)
            row = dict(n=n, arm=name)
            for tk, j in targets.items():
                m = math.sqrt(Dv[j] @ Ci @ Dv[j])
                row[f'adv_{tk}'] = 2 * norm.cdf(m / 2) - 1
                row[f'M_{tk}'] = float(Mj[j])
            mt = np.sqrt(np.einsum('ij,jk,ik->i', sub, Ci, sub))
            row['adv_mean'] = float(np.mean(2 * norm.cdf(mt / 2) - 1))
            row['adv_formula_median'] = 2 * norm.cdf(Mj[targets['median']] / (2 * math.sqrt(n))) - 1
            analytic.append(row)
    # empirical LR attack (common random numbers across the arms)
    empirical = []
    for n in MI_NS:
        for tk in ('median', 'p99'):
            j = targets[tk]
            A, shift, nsd = [], [], []
            for name in cals:
                C = n * Sig + np.diag(noise_diag(cals[name]))
                aj = np.linalg.solve(C, Dv[j])
                A.append(aj); shift.append(float(aj @ Dv[j]))
                nsd.append(math.sqrt(float(aj @ (noise_diag(cals[name]) * aj))))
            A = np.array(A).T                                      # (35, arms)
            V = Dv @ A                                             # per-record contributions a^T (phi_i - mu)
            r2 = np.random.default_rng([cs.BASE_SEED, 8081, n, len(tk)])
            s0 = np.zeros((MI_TRIALS, len(cals))); s1 = np.zeros((MI_TRIALS, len(cals)))
            chunk = max(1, 2_000_000 // n)
            for t in range(0, MI_TRIALS, chunk):
                k = min(chunk, MI_TRIALS - t)
                s0[t:t + k] = V[r2.integers(0, len(V), (k, n))].sum(1)
                s1[t:t + k] = V[r2.integers(0, len(V), (k, n - 1))].sum(1)
            s0 += r2.standard_normal(s0.shape) * np.array(nsd)
            s1 += r2.standard_normal(s1.shape) * np.array(nsd) + np.array(shift)
            for c_, name in enumerate(cals):
                thr = shift[c_] / 2
                tpr, fpr = float(np.mean(s1[:, c_] > thr)), float(np.mean(s0[:, c_] > thr))
                ana = next(r[f'adv_{tk}'] for r in analytic if r['n'] == n and r['arm'] == name) \
                    if n in MI_NS_ANALYTIC else None
                empirical.append(dict(n=n, target=tk, arm=name, tpr=tpr, fpr=fpr, adv=tpr - fpr,
                                      se=math.sqrt((tpr * (1 - tpr) + fpr * (1 - fpr)) / MI_TRIALS), analytic=ana))
    bounds = {}
    for name, cal in cals.items():
        if cal is None:
            bounds[name] = dict(gdp_mu=None, adv_gdp=1.0, adv_eps_delta=1.0)
        else:
            e = cal['eps_pub']
            bounds[name] = dict(gdp_mu=cal['gdp_mu'], adv_gdp=2 * norm.cdf(cal['gdp_mu'] / 2) - 1,
                                adv_eps_delta=(math.exp(e) - 1 + 2 * DELTA_PUB) / (math.exp(e) + 1),
                                sigma_R1=cal['sigma_R1'], sigma_R2=cal['sigma_R2'])
    res = dict(targets={k: dict(M=float(Mj[j]), quantile=q[k]) for k, j in targets.items()},
               M_quantiles={str(v): float(np.quantile(Mj, v)) for v in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999)},
               d_phi=int(Phi.shape[1]), pool=MI_POOL, trials=MI_TRIALS, analytic=analytic, empirical=empirical,
               dp_bounds=bounds)
    ev.save_json(res, os.path.join(REPORT, 'membership.json'))
    print(f'mi done in {time.time() - t0:.0f}s', flush=True)


# ------------------------------------------------------------------------------------------- summaries
def loglog_match(ns, ref, cur):
    """For each n with reference value ref[n], the n' at which the curve cur equals it (log-log interpolation);
    returns the factors n'/n (None where cur never reaches the value inside the grid)."""
    ns = np.asarray(ns, float); lr = np.log(np.asarray(cur, float))
    out = []
    for n, v in zip(ns, ref):
        lv = math.log(v)
        f = None
        for i in range(len(ns) - 1):
            a, b = lr[i], lr[i + 1]
            if (a - lv) * (b - lv) <= 0 and a != b:
                x = math.log(ns[i]) + (lv - a) * (math.log(ns[i + 1]) - math.log(ns[i])) / (b - a)
                f = math.exp(x) / n
                break
        out.append(f)
    return out


def summarize_setting(name):
    st = dp.setting(name)
    pop = sa.population(R2)
    M = sa.pop_moments(R2)
    beta, bclip, ell = pop.beta_true, M['beta_clip'], float(M['ell'])
    sl = slice(1, P)
    rows = []
    for n in NS:
        D = dict(np.load(os.path.join(WORK, f'cell_{name}_n_{n}.npz')))
        rr_ols = np.sqrt(np.mean((D['b_ols'][:, sl] - beta[sl]) ** 2, 1))
        for k, eps in enumerate(EPS):
            for a, ep in enumerate(EPS_PUB):
                ok = ~D['refused'][k, a]
                th = D['theta'][k, a]
                thz = np.where(ok[:, None], th, 0.0)
                rrz = np.sqrt(np.mean((thz[:, sl] - beta[sl]) ** 2, 1))
                row = dict(setting=name, n=n, eps=eps, arm=arm(ep), refused=float(np.mean(~ok)),
                           frac_ridge_on=float(np.mean(D['lam'][k, a] > 0)),
                           rmse_pooled=float(np.sqrt(np.mean(rrz ** 2))), rmse_median=float(np.median(rrz)),
                           ols_rmse_pooled=float(np.sqrt(np.mean(rr_ols ** 2))),
                           mse_pred=float(np.mean(D['mse_pred'][k, a])), mse_ols=float(D['mse_ols'].mean()),
                           pred_ratio=float(np.mean(D['mse_pred'][k, a]) / D['mse_ols'].mean()))
                row['coef_ratio'] = row['rmse_pooled'] / row['ols_rmse_pooled']
                if 'half_theta' in D and ok.sum() >= 5:
                    ht, hb = D['half_theta'][k, a][ok], D['half_beta_g'][k, a][ok]
                    tl = D['theta_lam'][k, a][ok]
                    fin = np.isfinite(hb[:, sl])
                    cov_w = np.abs(th[ok] - tl) <= ht
                    cov_b = np.abs(th[ok] - bclip) <= hb
                    row.update(n_inferred=int(ok.sum()), wald_cov_theta_lam=float(cov_w[:, sl].mean()),
                               wald_cov_min_coef=float(cov_w[:, sl].mean(0).min()),
                               ba_cov_beta_clip=float(cov_b[:, sl].mean()),
                               ba_cov_beta_true=float((np.abs(th[ok] - beta) <= hb)[:, sl].mean()),
                               ba_frac_finite=float(fin.mean()),
                               wald_half_median=float(np.median(ht[:, sl])),
                               ba_half_median=float(np.median(hb[:, sl][fin])) if fin.any() else None,
                               boot_kept=float(np.nanmean(D['kept'][k, a][ok])))
                rows.append(row)
    noff, factors = [], []
    for eps in EPS:
        base = n_off(sigmas(pop, st, eps, None)[2], st, ell)
        ref = [r for r in rows if r['eps'] == eps and r['arm'] == 'off']
        for ep in EPS_PUB[1:]:
            _, cal, ts = sigmas(pop, st, eps, ep)
            no = n_off(ts, st, ell)
            noff.append(dict(setting=name, eps=eps, arm=arm(ep), n_off_off=base[0], n_off_pub=no[0],
                             ratio=no[0] / base[0], g_star_ratio=no[1] / base[1], r1_ratio=no[2] / base[2],
                             sigma2_ratio=ts['sigma2'] / sigmas(pop, st, eps, None)[2]['sigma2'],
                             sigma1_ratio=ts['sigma1'] / sigmas(pop, st, eps, None)[2]['sigma1'],
                             sigma_R1=cal['sigma_R1'], sigma_R2=cal['sigma_R2']))
            cur = [r for r in rows if r['eps'] == eps and r['arm'] == arm(ep)]
            for metric, tr in (('coef_excess', lambda r: r['rmse_pooled'] ** 2 - r['ols_rmse_pooled'] ** 2),
                               ('pred_excess', lambda r: r['mse_pred'] - r['mse_ols'])):
                rv = [max(tr(r), 1e-300) for r in ref]
                cv_ = [max(tr(r), 1e-300) for r in cur]
                fs = loglog_match(NS, rv, cv_)
                factors.append(dict(setting=name, eps=eps, arm=arm(ep), metric=metric,
                                    factors={str(n): f for n, f in zip(NS, fs)}))
    return dict(rows=rows, n_off=noff, factors=factors,
                meta=dict(setting=st, B_R=pop.B_R, B_O=pop.B_O, B_y=pop.B_y, ell=ell, p=P, d_R_block=DA))


def cmd_summarize(a):
    pop = sa.population(R2)
    out = dict(settings={nm: summarize_setting(nm) for nm in SETTINGS})
    st = dp.setting('I')
    out['calibration'] = {}
    for eps in EPS:
        for ep in EPS_PUB[1:]:
            cl, cal, ts = sigmas(pop, st, eps, ep)
            out['calibration'][f'eps={eps:g},{arm(ep)}'] = dict(
                protocol=dict(sigma1=cl['sigma1'], sigma2=cl['sigma2'], Delta=cl['Delta'], Delta_G=cl['Delta_G']),
                publication=dict(Delta1=cal['sensitivity']['Delta1'], Delta2=cal['sensitivity']['Delta2'],
                                 rho_pub=cal['rho_pub'], sigma_R1=cal['sigma_R1'], sigma_R2=cal['sigma_R2'],
                                 gdp_mu=cal['gdp_mu']),
                total=ts)
    ev.save_json(out, os.path.join(REPORT, 'results.json'))
    print('written', os.path.join(REPORT, 'results.json'))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run'); r.add_argument('--reps', type=int, default=200); r.add_argument('--workers', type=int, default=4)
    r.add_argument('--force', action='store_true')
    sp.add_parser('mi')
    sp.add_parser('summarize')
    a = ap.parse_args()
    {'run': cmd_run, 'mi': cmd_mi, 'summarize': cmd_summarize}[a.cmd](a)


if __name__ == '__main__':
    main()

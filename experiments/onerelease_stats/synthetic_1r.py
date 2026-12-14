"""Task S (PLAN.md): one release on the synthetic population: coverage and accuracy, rules I and P.

Population, cohorts and budget exactly as experiments/v2_stats/synthetic.py: sim_core.Population(r2 = 0.5, seed = 0)
(p = 11, d_R = 4 plus R's intercept, d_O = 6, per-party standardization with public constants, 99.5% bounds),
delta = 1e-9, eps in {0.5, 1, 2, 4, 8}, fully matched cohorts n = n_R; per n the same cohorts as synthetic.py (seed
[BASE_SEED, 2, n]), shared by every eps and arm.  n in {1k, 2k, 3k, 5k} with 1,000 cohorts, n in {10k, 20k, 50k}
with 500 cohorts; INFERENCE ON EVERY n (synthetic.py inferred only at n <= 5k; one release switches the ridge off
sooner, so the ridge-off regime with finite bias-aware intervals lies mostly at n >= 5k).

Arms (estimates; the same seeds as synthetic.py, so SSP1_*, XuFM*, AdaSSP and OLS reproduce reports/v2_stats/
synthetic.json exactly at the full replicate counts, checked by `summarize`):
  SSP1_I, SSP1_P      the one-release protocol, rule I / rule P on the SAME release (seed [BASE_SEED, 4, n, k]);
  Full1_I, Full1_P    full-record SSP in one release (common1.fullrecord_1r; whole-record adjacency; new seed 8);
  XuFM, XuFM_trim, XuFM_adj, AdaSSP (idealized), OLS   as synthetic.py.
Inference (solve.stage2_infer on the one release, bootstrap at sigma_o, lambda-hat fixed; common1.infer_1r) for
SSP1_I (Wald interval for theta_lambda-hat, bias-aware interval for beta: guaranteed sigma_bar^2 = B_y^2 and working
model, against the true and the clipped-population beta) and SSP1_P (diagnostic Wald only); per release also the
coverage of theta_0 (the cohort's OLS) by the same Wald interval (= theta_lambda-hat coverage where lambda-hat = 0).

    python experiments/onerelease_stats/synthetic_1r.py run [--workers 3] [--reps-small 1000] [--reps-large 500]
    python experiments/onerelease_stats/synthetic_1r.py summarize
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common1 as c1  # noqa: E402
from common1 import c2, cs  # noqa: E402

sys.path.insert(0, os.path.join(c1.ROOT, 'experiments', 'v31_eval'))
import sim_accuracy as sa  # noqa: E402

SMALL = [1000, 2000, 3000, 5000]
LARGE = [10000, 20000, 50000]
R_SMALL, R_LARGE = 1000, 500
P_, DA = 11, 5
R2 = 0.5
STREAM = int(os.environ.get('ONEREL_STREAM', '0'))   # 0: the canonical run; s > 0: a fresh-seed recheck (PLAN.md)
WORKDIR = c1.work_dir('synthetic' + (f'_recheck{STREAM}' if STREAM else ''))
OUT = c1.report_path('synthetic_1r' + (f'_recheck{STREAM}' if STREAM else '') + '.json')
EST_ARMS = ['SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP']
INF_ARMS = {'SSP1_I': 'I', 'SSP1_P': 'P'}
V2_JSON = os.path.join(c1.ROOT, 'reports', 'v2_stats', 'synthetic.json')


def cell_path(n, eps):
    return os.path.join(WORKDIR, f'n_{n}_eps_{eps:g}.npz')


def chash(n, eps, R):
    return c1.cfg_hash(dict(task='synthetic_1r', n=int(n), eps=float(eps), R=int(R), delta=c1.DELTA, r2=R2,
                            arms=EST_ARMS, inf=INF_ARMS, Bboot=c1.BBOOT, stream=STREAM), os.path.abspath(__file__))


def seed(*tail):
    """Seeds of synthetic.py for the canonical run; a recheck prefixes 100 + STREAM (fresh cohorts and noise)."""
    return [c1.BASE_SEED, *tail] if not STREAM else [c1.BASE_SEED, 100 + STREAM, *tail]


def cohorts(pop, n, R):
    """As synthetic.py (same seed, same draws)."""
    rng = np.random.default_rng(seed(2, n))
    Gs = np.empty((R, P_, P_)); cv = np.empty((R, P_)); yy = np.empty(R)
    for r in range(R):
        Z, y, _ = pop.draw(n, rng)
        Gs[r], cv[r], yy[r] = Z.T @ Z, Z.T @ y, float(y @ y)
    return Gs, cv, yy


def run_cell(n, eps, R):
    t0 = time.time()
    pop = sa.population(R2)
    M = sa.pop_moments(R2)
    beta, bclip = pop.beta_true, M['beta_clip']
    bounds = (pop.B_R, pop.B_O, pop.B_y)
    Gs, cv, yy = cohorts(pop, n, R)
    b_ols = np.linalg.solve(Gs, cv[..., None])[..., 0]
    out = dict(n=n, eps=eps, R=R, se2_ols=np.sum((b_ols - beta)[:, 1:] ** 2, 1), mse_ols=sa.pred_mse(b_ols, M))
    st = c1.settings()
    nbo = c2.n_bar_O_for(n)
    cal = cs.calibrate(eps, *bounds, pop.d_R, pop.d_O, st['I']['f1'], delta=c1.DELTA, n_bar_O=nbo)
    k = int(eps * 10)
    res = {}
    rel = c1.release_1r(Gs, cv, yy, DA, cal, st['I']['f1'], np.random.default_rng(seed(4, n, k)))
    for s in c1.RULES:
        res['SSP1_' + s] = c1.rule_1r(rel, DA, st[s])
        res['Full1_' + s] = c1.fullrecord_1r(Gs, cv, DA, eps, bounds, pop.d_R, pop.d_O, st[s], c1.DELTA,
                                             np.random.default_rng(seed(8, n, k)))
    for nm, var in c2.FM_VARIANTS.items():
        res[nm] = c2.xu_fm_estimate(Gs, cv, eps, bounds, pop.d_R, pop.d_O,
                                    np.random.default_rng(seed(5, n, k)), variant=var)
    res['AdaSSP'] = c2.adassp_ideal_estimate(Gs, cv, DA, cal, bounds, c1.DELTA,
                                             np.random.default_rng(seed(6, n, k)))
    for a in EST_ARMS:
        th = res[a]['theta']
        out[f'{a}_se2'] = np.sum((th - beta)[:, 1:] ** 2, 1)
        out[f'{a}_mse'] = sa.pred_mse(th, M)
        if 'refused' in res[a]:
            out[f'{a}_refused'] = res[a]['refused']
        if 's1' in res[a]:
            out[f'{a}_lam'] = res[a]['s1']['lam']
            out[f'{a}_kindO'] = res[a]['s1']['kind'] == 'O'
            out[f'{a}_Lpos'] = res[a]['s1']['L_hat'] > 0
        elif 'lam' in res[a]:
            out[f'{a}_lam'] = np.broadcast_to(np.asarray(res[a]['lam'], float), (R,)).copy()
    meta = dict(sigma1=cal['sigma1'], sigma2=cal['sigma2'], sigma_yy=cal['sigma_yy'], joint=cal['joint'],
                kappa=cal['kappa'], sigma_o=rel['sig']['sigma'], sigma_yy_o=rel['sig']['sigma_yy'],
                sigma_full_o=res['Full1_I']['sigma'], full_joint=res['Full1_I']['joint'], n_bar_O=nbo,
                gamma_o_I=float(res['SSP1_I']['s1']['g_star'] + res['SSP1_I']['s1']['r1']),
                gamma_o_P=float(res['SSP1_P']['s1']['g_star'] + res['SSP1_P']['s1']['r1']),
                n_off_o_I=float((res['SSP1_I']['s1']['g_star'] + res['SSP1_I']['s1']['r1']) / float(M['ell'])),
                n_off_o_P=float((res['SSP1_P']['s1']['g_star'] + res['SSP1_P']['s1']['r1']) / float(M['ell'])))
    fails = c2.Failures()
    th0 = b_ols
    for a, rule in INF_ARMS.items():
        ri = np.random.default_rng(seed(21, n, k, c1.RULES.index(rule)))
        s1 = res[a]['s1']
        cov_t, cov_0, hw = (np.full((R, P_), np.nan) for _ in range(3))
        cb = {key: np.full((R, P_), np.nan) for key in ('g_true', 'g_clip', 'm_true', 'm_clip')}
        hb = np.full((R, P_), np.nan)
        fin = np.full(R, np.nan)
        refused_inf = np.zeros(R, bool)
        for r in range(R):
            try:
                o, sd = c1.infer_1r(rel, r, s1, n, DA, pop.B_y, st[rule], rule, ri)
                if o['refused']:
                    refused_inf[r] = True
                    continue
                th = o['theta']
                thl = np.linalg.solve(Gs[r] + sd['lam'] * sd['Psi'], cv[r])
            except Exception as exc:          # one replicate never loses the cell (stays NaN)
                fails.add(exc)
                continue
            cov_t[r] = np.abs(th - thl) <= o['half_theta']
            cov_0[r] = np.abs(th - th0[r]) <= o['half_theta']
            hw[r] = o['half_theta']
            if rule == 'I':
                hg, hm = o['half_beta_guaranteed'], o['half_beta_model']
                hb[r] = hg
                cb['g_true'][r] = np.abs(th - beta) <= hg
                cb['g_clip'][r] = np.abs(th - bclip) <= hg
                cb['m_true'][r] = np.abs(th - beta) <= hm
                cb['m_clip'][r] = np.abs(th - bclip) <= hm
                fin[r] = float(np.all(np.isfinite(hg)))
        out[f'{a}_cov_theta'] = cov_t
        out[f'{a}_cov_theta0'] = cov_0
        out[f'{a}_half_theta'] = hw
        out[f'{a}_refused_inf'] = refused_inf
        if rule == 'I':
            for key, v in cb.items():
                out[f'{a}_cov_beta_{key}'] = v
            out[f'{a}_finite'] = fin
            out[f'{a}_half_beta_g'] = hb
    c2.save_cell(cell_path(n, eps), chash(n, eps, R), **out, **fails.arrays(), meta=np.array([meta], dtype=object))
    return f'n={n} eps={eps:g} R={R}: {time.time() - t0:.0f}s, failures {fails.n}'


def _job(args):
    try:
        return run_cell(*args)
    except Exception as exc:
        import traceback
        return f'FAILED {args}: {exc!r}\n{traceback.format_exc()}'


def cmd_run(a):
    sa.pop_moments(R2)                                      # cache before the workers start
    ns = a.n or (SMALL + LARGE)
    jobs = [(n, e, a.reps_small if n in SMALL else a.reps_large) for n in ns for e in (a.eps or c1.EPS)]
    jobs = [j for j in jobs if a.force or not c2.cell_ok(cell_path(j[0], j[1]), chash(*j))]
    jobs.sort(key=lambda j: -j[0] * j[2])                   # the long cells first
    print(f'{len(jobs)} cells', flush=True)
    if a.workers <= 1:
        for j in jobs:
            print(_job(j), flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for msg in ex.map(_job, jobs):
                print(msg, flush=True)
    print('done', flush=True)


def _v2_cells():
    try:
        d = c2.load_json(V2_JSON)
    except Exception:
        return {}
    return {(c['n'], c['eps']): c for c in d['cells']}


def summarize():
    v2 = _v2_cells()
    cells, repro = [], []
    for n in SMALL + LARGE:
        for eps in c1.EPS:
            f = cell_path(n, eps)
            if not os.path.exists(f):
                continue
            d = dict(np.load(f, allow_pickle=True))
            if str(d['cfg_hash']) != chash(n, eps, int(d['R'])):
                print(f'skipping stale cell {f}')
                continue
            meta = d['meta'][0]
            rec = dict(n=n, eps=eps, R=int(d['R']), **{k: (float(v) if not isinstance(v, bool) else v) for k, v in meta.items()})
            rec['ols_slope_rmse'] = float(np.sqrt(d['se2_ols'].mean()))
            rec['ols_pred_mse'] = c2.mean_se(d['mse_ols'])
            rec['failed_replicates'] = int(d['n_fail'])
            rec['fail_types'] = str(d['fail_types'])
            arms = {}
            for a in EST_ARMS:
                A = dict(slope_rmse=float(np.sqrt(d[f'{a}_se2'].mean())),
                         slope_rmse_ratio_vs_ols=c2.rmse_ratio_se(d[f'{a}_se2'], d['se2_ols']),
                         pred_mse_ratio_vs_ols=c2.ratio_se(d[f'{a}_mse'], d['mse_ols']),
                         slope_se2_robust=c2.robust_ratio(d[f'{a}_se2'], d['se2_ols']),
                         pred_mse_robust=c2.robust_ratio(d[f'{a}_mse'], d['mse_ols']))
                if f'{a}_refused' in d:
                    A['refused'] = c2.prop_se(d[f'{a}_refused'].astype(float))
                if f'{a}_lam' in d:
                    A['ridge_on'] = c2.prop_se((d[f'{a}_lam'] > 0).astype(float))
                    A['lam_median'] = float(np.median(d[f'{a}_lam']))
                if f'{a}_kindO' in d:
                    A['psiO'] = float(np.mean(d[f'{a}_kindO']))
                    A['L_hat_pos'] = c2.prop_se(d[f'{a}_Lpos'].astype(float))
                if f'{a}_cov_theta' in d:
                    lam = d[f'{a}_lam']
                    off, on = lam == 0, lam > 0
                    A['refused_inference'] = int(d[f'{a}_refused_inf'].sum())
                    A['wald'] = c2.coverage(d[f'{a}_cov_theta'])
                    A['wald_slopes'] = c2.coverage(d[f'{a}_cov_theta'][:, 1:])
                    A['wald_ridge_on'] = c2.coverage(d[f'{a}_cov_theta'][on]) if on.sum() > 1 else None
                    A['wald_ridge_off'] = c2.coverage(d[f'{a}_cov_theta'][off]) if off.sum() > 1 else None
                    A['wald_theta0'] = c2.coverage(d[f'{a}_cov_theta0'])
                    A['half_theta_median'] = float(np.nanmedian(d[f'{a}_half_theta'][:, 1:]))
                if f'{a}_finite' in d:
                    fin = d[f'{a}_finite']
                    A['ba_finite_share'] = c2.prop_se(fin)
                    for key in ('g_true', 'g_clip', 'm_true', 'm_clip'):
                        C = d[f'{a}_cov_beta_{key}']
                        A[f'ba_{key}'] = c2.coverage(C)
                        A[f'ba_{key}_finite'] = c2.coverage(C[fin == 1]) if np.nansum(fin) > 1 else None
                    hb = d[f'{a}_half_beta_g'][:, 1:]
                    A['half_beta_g_median_finite'] = (float(np.nanmedian(hb[np.isfinite(hb).all(1)]))
                                                      if np.isfinite(hb).all(1).any() else None)
                arms[a] = A
            rec['arms'] = arms
            # reproduction of reports/v2_stats/synthetic.json (same seeds; only at the same replicate count)
            old = v2.get((n, eps))
            if old is not None and old['R'] == rec['R']:
                for a in ('SSP1_I', 'SSP1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP'):
                    for key in ('slope_rmse',):
                        x, y = arms[a][key], old['arms'][a][key]
                        repro.append(dict(n=n, eps=eps, arm=a, key=key, new=x, old=y, rel=abs(x / y - 1)))
                o = old['arms']['SSP1_I'].get('wald')
                if o:
                    w = arms['SSP1_I']['wald']
                    rec['SSP1_I_wald_v2'] = dict(old=o['coverage'], old_se=o['se'], new=w['coverage'], new_se=w['se'],
                                                 z=(w['coverage'] - o['coverage']) / np.hypot(o['se'], w['se']))
            cells.append(rec)
    sub = [dict(dataset=None, n=c['n'], eps=c['eps'], rule=r, wald=c['arms'][a]['wald']) for c in cells
           for a, r in INF_ARMS.items()]
    nc, zb, flags = c1.bands(sub)
    out = dict(design=__doc__.split('\n\n')[1:3], delta=c1.DELTA, eps=c1.EPS, target=c1.TARGET, Bboot=c1.BBOOT,
               settings=c1.settings(), small=SMALL, large=LARGE, cells=cells, wald_cells=nc, z_bonferroni=zb,
               wald_flags_outside95=flags, n_outside95=len(flags), n_outside95_expected=0.05 * nc,
               n_outside_bonferroni=sum(f['outside_bonferroni'] for f in flags),
               reproduction_vs_v2=dict(compared=len(repro), max_rel=max([r['rel'] for r in repro], default=None),
                                       rows=repro),
               total_refused=sum(int(c['arms'][a]['refused'][0] * c['R'] + 0.5) for c in cells for a in INF_ARMS),
               total_failed=sum(c['failed_replicates'] for c in cells))
    c1.save_json(out, OUT)
    print('wrote', OUT)
    for r in cells:
        A = r['arms']
        print(f"n={r['n']:6d} eps={r['eps']:3g} R={r['R']} noff_I={r['n_off_o_I']:.0f} "
              + ' '.join(f"{a}:{A[a]['slope_rmse_ratio_vs_ols'][0]:.2f}/{A[a]['pred_mse_ratio_vs_ols'][0]:.3f}"
                         for a in EST_ARMS))
        for a in INF_ARMS:
            w = A[a]['wald']
            line = (f"    {a}: ridge on {A[a]['ridge_on'][0]:.3f} refused {A[a]['refused'][0]:.3f} "
                    f"Wald {w['coverage']:.4f}+-{w['se']:.4f} theta0 {A[a]['wald_theta0']['coverage']:.4f}")
            if 'ba_finite_share' in A[a]:
                line += (f" BA fin {A[a]['ba_finite_share'][0]:.3f} BAg(true) {A[a]['ba_g_true']['coverage']:.4f}"
                         f" BAm(clip) {A[a]['ba_m_clip']['coverage']:.4f}")
            print(line)
    print(f"Wald outside 95% band: {len(flags)} of {nc} (expected {0.05 * nc:.1f}); Bonferroni {out['n_outside_bonferroni']}")
    print(f"reproduction vs v2_stats: {len(repro)} values, max rel diff {out['reproduction_vs_v2']['max_rel']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--reps-small', type=int, default=R_SMALL)
    r.add_argument('--reps-large', type=int, default=R_LARGE)
    r.add_argument('--n', type=int, nargs='+')
    r.add_argument('--eps', type=float, nargs='+')
    r.add_argument('--workers', type=int, default=1)
    r.add_argument('--force', action='store_true')
    sub.add_parser('summarize')
    a = ap.parse_args()
    cmd_run(a) if a.cmd == 'run' else summarize()


if __name__ == '__main__':
    main()

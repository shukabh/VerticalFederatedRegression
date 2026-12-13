"""Tasks 2 and 3 (synthetic part): small cohorts under settings I and P, and the baselines on the same cohorts and
budget.

Population: the paper's synthetic population (experiments/sim_core.Population(r2 = 0.5, seed = 0): p = 11, d_R = 4
plus R's intercept, d_O = 6, per-party standardization with public constants, 99.5% bounds), delta = 1e-9, eps in
{0.5, 1, 2, 4, 8}.  The cohort is fully matched: n = n_R.  Per n, R fresh cohorts are drawn once and shared by every
eps and every arm (common cohorts); arms of the same family share their noise (I and P have the same f_1 = 0.25,
so the same sigma_1, sigma_2: they differ only in the stage-1 rule).

  small cohorts (task 2): n in {1,000, 2,000, 3,000, 5,000}, 1,000 cohorts, with inference:
    I        the protocol under setting I: estimate, Wald interval for theta_lambda, bias-aware interval for beta
             (guaranteed variance sigma_bar^2 = B_y^2 and working-model variance), against the true beta and the
             clipped-population beta;
    P        setting P (= P2): estimate; a DIAGNOSTIC Wald interval for theta_lambda (P has no intervals);
    SSP1_I   one-release SSP (common2.ssp1_estimate) with I's rule on the same release, and its Wald and bias-aware
             intervals computed as if lambda were independent of the release (what the separate stage buys);
  larger n (task 3 accuracy curve): n in {10,000, 20,000, 50,000}, 500 cohorts, estimates only.
  Estimate-only arms everywhere: SSP1_P (P's rule on one release), Xu-FM (common2.xu_fm_estimate: full-record
  adjacency with an eigenvalue floor 'XuFM', or Zhang's positive-threshold trimming 'XuFM_trim'; the protocol's
  adjacency 'XuFM_adj'; all PURE eps-DP), AdaSSP (idealized), OLS.  Losses are summarized by means (delta-method SE)
  and, robust to heavy tails, by medians and 10%-trimmed means with paired bootstrap SEs.

    python experiments/v2_stats/synthetic.py run [--workers 2]
    python experiments/v2_stats/synthetic.py summarize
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
import common2 as c2  # noqa: E402
from common2 import cs, ev  # noqa: E402

import sim_accuracy as sa  # noqa: E402  (population, pop_moments, pred_mse)

SMALL = [1000, 2000, 3000, 5000]
LARGE = [10000, 20000, 50000]
R_SMALL, R_LARGE = 1000, 500
P_, DA = 11, 5
R2 = 0.5
WORKDIR = os.path.join(c2.WORK, 'synthetic')
os.makedirs(WORKDIR, exist_ok=True)
OUT = os.path.join(c2.REPORT, 'synthetic.json')
EST_ARMS = ['I', 'P', 'SSP1_I', 'SSP1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP']


def cell_path(n, eps):
    return os.path.join(WORKDIR, f'n_{n}_eps_{eps:g}.npz')


def cfg(n, eps, R, infer):
    return dict(task='synthetic', n=int(n), eps=float(eps), R=int(R), infer=bool(infer), delta=c2.DELTA, r2=R2,
                arms=EST_ARMS, Bboot=c2.BBOOT)


def chash(n, eps, R, infer):
    return c2.cfg_hash(cfg(n, eps, R, infer), os.path.abspath(__file__))


def cohorts(pop, n, R):
    rng = np.random.default_rng([c2.BASE_SEED, 2, n])
    Gs = np.empty((R, P_, P_)); cv = np.empty((R, P_)); yy = np.empty(R)
    for r in range(R):
        Z, y, _ = pop.draw(n, rng)
        Gs[r], cv[r], yy[r] = Z.T @ Z, Z.T @ y, float(y @ y)
    return Gs, cv, yy


def run_cell(n, eps, R, infer):
    t0 = time.time()
    pop = sa.population(R2)
    M = sa.pop_moments(R2)
    beta, bclip = pop.beta_true, M['beta_clip']
    bounds = (pop.B_R, pop.B_O, pop.B_y)
    Gs, cv, yy = cohorts(pop, n, R)
    b_ols = np.linalg.solve(Gs, cv[..., None])[..., 0]
    out = dict(n=n, eps=eps, R=R, se2_ols=np.sum((b_ols - beta)[:, 1:] ** 2, 1), mse_ols=sa.pred_mse(b_ols, M))
    st = {'I': c2.setting('I'), 'P': c2.setting('P')}
    nbo = c2.n_bar_O_for(n)
    cal = cs.calibrate(eps, *bounds, pop.d_R, pop.d_O, st['I']['f1'], delta=c2.DELTA, n_bar_O=nbo)
    assert cal == cs.calibrate(eps, *bounds, pop.d_R, pop.d_O, st['P']['f1'], delta=c2.DELTA, n_bar_O=nbo)
    k = int(eps * 10)
    res = {}
    for s in ('I', 'P'):
        res[s] = c2.protocol_estimate(Gs, cv, yy, DA, cal, st[s], np.random.default_rng([c2.BASE_SEED, 3, n, k]))
        res['SSP1_' + s] = c2.ssp1_estimate(Gs, cv, yy, DA, cal, st[s], np.random.default_rng([c2.BASE_SEED, 4, n, k]))
    for nm, var in c2.FM_VARIANTS.items():
        res[nm] = c2.xu_fm_estimate(Gs, cv, eps, bounds, pop.d_R, pop.d_O, np.random.default_rng([c2.BASE_SEED, 5, n, k]),
                                    variant=var)
    res['AdaSSP'] = c2.adassp_ideal_estimate(Gs, cv, DA, cal, bounds, c2.DELTA, np.random.default_rng([c2.BASE_SEED, 6, n, k]))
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
    for a in c2.FM_VARIANTS:
        out[f'{a}_trimmed'] = res[a]['floored_or_trimmed']
    meta = dict(sigma1=cal['sigma1'], sigma2=cal['sigma2'], sigma_yy=cal['sigma_yy'], joint=cal['joint'],
                kappa=cal['kappa'], sigma_ssp=c2.ssp1_sigmas(cal, st['I'])['sigma'],
                fm_laplace_scale=res['XuFM']['laplace_scale'], fm_lambda=res['XuFM']['lam'],
                fm_adj_laplace_scale=res['XuFM_adj']['laplace_scale'], n_bar_O=nbo,
                adassp_sigma=res['AdaSSP']['sigma'], adassp_eta=res['AdaSSP']['eta'],
                adassp_sigma_lmin=res['AdaSSP']['sigma_lmin'],
                n_off_I=cs.n_off(cal, float(M['ell']), P_, DA, st['I'])[0],
                n_off_P=cs.n_off(cal, float(M['ell']), P_, DA, st['P'])[0])
    fails = c2.Failures()
    if infer:
        ri = np.random.default_rng([c2.BASE_SEED, 7, n, k])
        for a, sti in (('I', st['I']), ('P', c2.p_diag(st['P'])), ('SSP1_I', st['I'])):
            r_ = res[a]
            if a.startswith('SSP1'):
                s2, syy = r_['sig']['sigma'], r_['sig']['sigma_yy']
            else:
                s2, syy = cal['sigma2'], cal['sigma_yy']
            cov_t = np.full((R, P_), np.nan)
            cb = {key: np.full((R, P_), np.nan) for key in ('g_true', 'g_clip', 'm_true', 'm_clip')}
            fin = np.full(R, np.nan)
            hw = np.full((R, P_), np.nan)
            hb = np.full((R, P_), np.nan)
            for r in range(R):
                s1 = r_['s1']
                sd = dict(lam=s1['lam'][r], Psi=s1['Psi'][r], L_hat=s1['L_hat'][r])
                try:
                    o = c2.infer_one(r_['G2'][r], r_['c2'][r], r_['yy2'][r], n, DA, sd, s2, syy, pop.B_y, sti, ri)
                    if o['refused']:
                        continue
                    th = o['theta']
                    thl = np.linalg.solve(Gs[r] + sd['lam'] * sd['Psi'], cv[r])
                except Exception as exc:          # one replicate never loses the cell (stays NaN)
                    fails.add(exc)
                    continue
                cov_t[r] = np.abs(th - thl) <= o['half_theta']
                hw[r] = o['half_theta']
                if a != 'P':
                    hg, hm = o['half_beta_guaranteed'], o['half_beta_model']
                    hb[r] = hg
                    cb['g_true'][r] = np.abs(th - beta) <= hg
                    cb['g_clip'][r] = np.abs(th - bclip) <= hg
                    cb['m_true'][r] = np.abs(th - beta) <= hm
                    cb['m_clip'][r] = np.abs(th - bclip) <= hm
                    fin[r] = float(np.all(np.isfinite(hg)))
            out[f'{a}_cov_theta'] = cov_t
            out[f'{a}_half_theta'] = hw
            if a != 'P':
                for key, v in cb.items():
                    out[f'{a}_cov_beta_{key}'] = v
                out[f'{a}_finite'] = fin
                out[f'{a}_half_beta_g'] = hb
    c2.save_cell(cell_path(n, eps), chash(n, eps, R, infer), **out, **fails.arrays(), meta=np.array([meta], dtype=object))
    return f'n={n} eps={eps:g} R={R} infer={infer}: {time.time() - t0:.0f}s'


def _job(args):
    try:
        return run_cell(*args)
    except Exception as exc:
        import traceback
        return f'FAILED {args}: {exc!r}\n{traceback.format_exc()}'


def cmd_run(a):
    sa.pop_moments(R2)                                      # cache before the workers start
    jobs = [(n, e, a.reps_small, True) for n in SMALL for e in c2.EPS] + \
           [(n, e, a.reps_large, False) for n in LARGE for e in c2.EPS]
    jobs = [j for j in jobs if a.force or not c2.cell_ok(cell_path(j[0], j[1]), chash(*j))]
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


def summarize():
    cells = []
    for n in SMALL + LARGE:
        for eps in c2.EPS:
            f = cell_path(n, eps)
            if not os.path.exists(f):
                continue
            d = dict(np.load(f, allow_pickle=True))
            if str(d['cfg_hash']) != chash(n, eps, int(d['R']), n in SMALL):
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
                if f'{a}_trimmed' in d:
                    A['trimmed_any'] = float(np.mean(d[f'{a}_trimmed'] > 0))
                if f'{a}_cov_theta' in d:
                    A['wald'] = c2.coverage(d[f'{a}_cov_theta'])
                    A['wald_slopes'] = c2.coverage(d[f'{a}_cov_theta'][:, 1:])
                    off = d[f'{a}_lam'] == 0
                    on = ~off
                    A['wald_ridge_on'] = c2.coverage(d[f'{a}_cov_theta'][on]) if on.any() else None
                    A['wald_ridge_off'] = c2.coverage(d[f'{a}_cov_theta'][off]) if off.any() else None
                    A['half_theta_median'] = float(np.nanmedian(d[f'{a}_half_theta'][:, 1:]))
                if f'{a}_finite' in d:
                    fin = d[f'{a}_finite']
                    A['ba_finite_share'] = c2.prop_se(fin)
                    for key in ('g_true', 'g_clip', 'm_true', 'm_clip'):
                        C = d[f'{a}_cov_beta_{key}']
                        A[f'ba_{key}'] = c2.coverage(C)
                        A[f'ba_{key}_finite'] = c2.coverage(C[fin == 1]) if np.nansum(fin) > 1 else None
                        off = (d[f'{a}_lam'] == 0)
                        A[f'ba_{key}_ridge_off'] = c2.coverage(C[off]) if off.sum() > 1 else None
                    hb = d[f'{a}_half_beta_g'][:, 1:]
                    A['half_beta_g_median_finite'] = (float(np.nanmedian(hb[np.isfinite(hb).all(1)]))
                                                      if np.isfinite(hb).all(1).any() else None)
                arms[a] = A
            rec['arms'] = arms
            cells.append(rec)
    out = dict(design=__doc__.split('\n\n')[1:3], delta=c2.DELTA, eps=c2.EPS, target=c2.TARGET, Bboot=c2.BBOOT,
               settings={'I': c2.setting('I'), 'P': c2.setting('P')}, small=SMALL, large=LARGE, cells=cells)
    c2.save_json(out, OUT)
    print('wrote', OUT)
    for r in cells:
        A = r['arms']
        line = f"n={r['n']:6d} eps={r['eps']:3g} noffI={r['n_off_I']:.0f} "
        for a in EST_ARMS:
            line += f"{a}:{A[a]['slope_rmse_ratio_vs_ols'][0]:.2f}/{A[a]['pred_mse_ratio_vs_ols'][0]:.2f} "
        print(line)
        if 'wald' in A['I']:
            print(f"    I: Wald {A['I']['wald']['coverage']:.4f}+-{A['I']['wald']['se']:.4f} BA fin {A['I']['ba_finite_share'][0]:.3f} "
                  f"ridge on {A['I']['ridge_on'][0]:.3f} BAg(true) {A['I']['ba_g_true']['coverage']:.4f}  "
                  f"P: Wald {A['P']['wald']['coverage']:.4f} ridge on {A['P']['ridge_on'][0]:.3f} refused {A['P']['refused'][0]:.3f}  "
                  f"SSP1_I: Wald {A['SSP1_I']['wald']['coverage']:.4f}+-{A['SSP1_I']['wald']['se']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--reps-small', type=int, default=R_SMALL)
    r.add_argument('--reps-large', type=int, default=R_LARGE)
    r.add_argument('--workers', type=int, default=1)
    r.add_argument('--force', action='store_true')
    sub.add_parser('summarize')
    a = ap.parse_args()
    cmd_run(a) if a.cmd == 'run' else summarize()


if __name__ == '__main__':
    main()

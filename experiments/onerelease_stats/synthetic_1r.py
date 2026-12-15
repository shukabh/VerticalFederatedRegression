"""Task S (PLAN.md): one release on the synthetic population: coverage and accuracy, rules I and P.

Population, cohorts and budget as experiments/v2_stats/synthetic.py: sim_core.Population(r2 = 0.5, seed = 0)
(p = 11, d_R = 4 plus R's intercept, d_O = 6, per-party standardization with public constants, 99.5% bounds),
delta = 1e-9, eps in {0.5, 1, 2, 4, 8}, fully matched cohorts n = n_R, per n shared by every eps and arm.
n in {1k, 2k, 3k, 5k} with 1,000 cohorts, n in {10k, 20k, 50k} with 500 cohorts; INFERENCE ON EVERY n.

Seeds (common1.seed): the seed TAGS of synthetic.py (cohorts 2, release 4, FM 5, AdaSSP 6) and new tags (full-record
8, inference 21) on the COUNTED base seed common1.NEW_BASE_SEED; with ONEREL_SEEDS=v2 the v2 base seed, under which
SSP1_*, XuFM*, AdaSSP and OLS must reproduce reports/v2_stats/synthetic.json exactly (a code check, repro_* files).
Arms: SSP1_I, SSP1_P (the one-release protocol, both rules on the SAME release); Full1_I, Full1_P (full-record SSP in
one release); XuFM, XuFM_trim, XuFM_adj; AdaSSP (idealized); OLS.  Inference (common1.infer_1r) for SSP1_I (Wald for
theta_lambda-hat; bias-aware for beta, guaranteed and working model, true and clipped beta) and SSP1_P (diagnostic
Wald); per release also the coverage of theta_0 (the cohort's OLS) by the Wald interval.

    python experiments/onerelease_stats/synthetic_1r.py run [--workers 3] [--cells N:EPS ...] [--reps-small R] [--reps-large R]
    python experiments/onerelease_stats/synthetic_1r.py summarize
    python experiments/onerelease_stats/synthetic_1r.py recheck [--workers 3]    # PLAN.md rule 4: stream 2, 1,500 cohorts
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common1 as c1  # noqa: E402
from common1 import c2, cs  # noqa: E402

if c1.STUDY != 'stats':        # the synthetic population's response is not rescaled (a = 1): not part of that study
    raise SystemExit(f'synthetic_1r.py belongs to the closed study only, not ONEREL_STUDY={c1.STUDY}')

sys.path.insert(0, os.path.join(c1.ROOT, 'experiments', 'v31_eval'))
import sim_accuracy as sa  # noqa: E402

SMALL = [1000, 2000, 3000, 5000]
LARGE = [10000, 20000, 50000]
R_SMALL, R_LARGE = 1000, 500
R_RECHECK = 1500
P_, DA = 11, 5
R2 = 0.5
EST_ARMS = ['SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP']
INF_ARMS = {'SSP1_I': 'I', 'SSP1_P': 'P'}
V2_JSON = os.path.join(c1.ROOT, 'reports', 'v2_stats', 'synthetic.json')


def out_path(stream=None):
    return c1.report_path('synthetic_1r.json', stream)


def cell_path(n, eps, stream=None):
    return os.path.join(c1.work_dir('synthetic', stream), f'n_{n}_eps_{eps:g}.npz')


def chash(n, eps, R):
    return c1.cfg_hash(dict(task='synthetic_1r', n=int(n), eps=float(eps), R=int(R), delta=c1.DELTA, r2=R2,
                            arms=EST_ARMS, inf=INF_ARMS, Bboot=c1.BBOOT), os.path.abspath(__file__))


def seed(*tail):
    return c1.seed(*tail)


def cohorts(pop, n, R):
    """As synthetic.py (same seed tag, same draws)."""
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
    c2.save_cell(cell_path(n, eps), chash(n, eps, R), **out, **fails.arrays(), n_inferences=np.array(2 * R),
                 seed_entropy=np.array(str(c1.seed('*', n, k))), meta=np.array([meta], dtype=object))
    return f'n={n} eps={eps:g} R={R}: {time.time() - t0:.0f}s, failures {fails.n}'


def _job(args):
    try:
        return run_cell(*args)
    except Exception as exc:
        import traceback
        return f'FAILED {args}: {exc!r}\n{traceback.format_exc()}'


def cmd_run(a):
    c1.banner(__file__, 'run')
    c1.precheck_radii([(P_, DA)])
    sa.pop_moments(R2)                                      # cache before the workers start
    if a.cells:
        cells = [(int(x.split(':')[0]), float(x.split(':')[1])) for x in a.cells]
    else:
        cells = [(n, e) for n in SMALL + LARGE for e in c1.EPS]
    jobs = [(n, e, a.reps_small if n in SMALL else a.reps_large) for n, e in cells]
    jobs = [j for j in jobs if a.force or not c2.cell_ok(cell_path(j[0], j[1]), chash(*j))]
    jobs.sort(key=lambda j: -j[0] * j[2])                   # the long cells first
    print(f'{len(jobs)} cells', flush=True)
    c1.run_jobs(_job, jobs, a.workers)
    print(f'[{c1.stamp()}] done', flush=True)


def _v2_cells():
    try:
        d = c2.load_json(V2_JSON)
    except Exception:
        return {}
    return {(c['n'], c['eps']): c for c in d['cells']}


def summarize(stream=None, expected=None):
    """Summary JSON of the cells of `stream` (default: this process's).  Missing and stale cells are listed and make
    complete = false.  The canonical summary merges the recheck (stream 2) of every cell flagged below its band."""
    stream = c1.STREAM if stream is None else stream
    v2 = _v2_cells() if c1.REPRO else {}
    cells, repro, missing, stale = [], [], [], []
    grid = expected or [(n, e) for n in SMALL + LARGE for e in c1.EPS]
    for n, eps in grid:
        f = cell_path(n, eps, stream)
        if not os.path.exists(f):
            missing.append(dict(n=n, eps=eps))
            continue
        d = dict(np.load(f, allow_pickle=True))
        if str(d['cfg_hash']) != chash(n, eps, int(d['R'])):
            stale.append(dict(n=n, eps=eps))
            continue
        meta = d['meta'][0]
        rec = dict(n=n, eps=eps, R=int(d['R']), seed_entropy=str(d['seed_entropy']),
                   **{k: (float(v) if not isinstance(v, bool) else v) for k, v in meta.items()})
        rec['ols_slope_rmse'] = float(np.sqrt(d['se2_ols'].mean()))
        rec['ols_pred_mse'] = c2.mean_se(d['mse_ols'])
        rec['failed_inferences'] = int(d['n_fail'])
        rec['inferences'] = int(d['n_inferences'])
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
                A['refused_count'] = int(d[f'{a}_refused'].sum())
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
        old = v2.get((n, eps))
        if old is not None and old['R'] == rec['R']:            # code check (ONEREL_SEEDS=v2 only)
            for a in ('SSP1_I', 'SSP1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP'):
                for key in ('slope_rmse', 'pred_mse_ratio_vs_ols', 'ridge_on'):
                    if key not in old['arms'][a]:
                        continue
                    x, y = arms[a][key], old['arms'][a][key]
                    x, y = (x[0], y[0]) if isinstance(x, (list, tuple)) else (x, y)
                    repro.append(dict(n=n, eps=eps, arm=a, key=key, new=x, old=y,
                                      rel=abs(x - y) / max(abs(y), 1e-300)))
            x, y = rec['ols_slope_rmse'], old['ols_slope_rmse']
            repro.append(dict(n=n, eps=eps, arm='OLS', key='slope_rmse', new=x, old=y, rel=abs(x / y - 1)))
            o = old['arms']['SSP1_I'].get('wald')
            if o:   # SAME releases as v2, only the bootstrap stream differs: a code check, not evidence
                rec['code_check_SSP1_I_wald_same_releases_as_v2'] = dict(old=o['coverage'], new=arms['SSP1_I']['wald']['coverage'])
        cells.append(rec)
    sub = [dict(n=c['n'], eps=c['eps'], rule=r, wald=c['arms'][a]['wald']) for c in cells for a, r in INF_ARMS.items()]
    nc, zb, flags = c1.bands(sub)
    out = dict(design=__doc__.split('\n\n')[1:3], seeds=c1.SEEDS, base_seed=c1.BASE_SEED, stream=stream,
               delta=c1.DELTA, eps=c1.EPS, target=c1.TARGET, Bboot=c1.BBOOT,
               settings=c1.settings(), small=SMALL, large=LARGE, cells=cells, wald_cells=nc, z_bonferroni=zb,
               bonferroni_family='all Wald cells of this task, both rules (descriptive; cells share cohorts/releases)',
               wald_flags_outside95=flags, n_outside95=len(flags), n_outside95_expected=0.05 * nc,
               n_outside95_below=sum(f['side'] == 'below' for f in flags),
               n_outside_bonferroni=sum(f['outside_bonferroni'] for f in flags),
               missing=missing, stale=stale, complete=not missing and not stale,
               total_refused_estimate=sum(c['arms'][a]['refused_count'] for c in cells for a in EST_ARMS
                                          if 'refused_count' in c['arms'][a]),
               total_refused_inference=sum(c['arms'][a]['refused_inference'] for c in cells for a in INF_ARMS),
               total_failed_inferences=sum(c['failed_inferences'] for c in cells),
               total_inferences=sum(c['inferences'] for c in cells))
    if c1.REPRO:
        out['reproduction_vs_v2'] = dict(compared=len(repro), max_rel=max([r['rel'] for r in repro], default=None),
                                         rows=repro)
    if not stream:
        merge_rechecks(out)
    c1.save_json(out, out_path(stream))
    print('wrote', out_path(stream))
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
                line += (f" BA fin {A[a]['ba_finite_share'][0]:.3f} BAg(clip) {A[a]['ba_g_clip']['coverage']:.4f}"
                         f" BAm(clip) {A[a]['ba_m_clip']['coverage']:.4f}")
            print(line)
    print(f"Wald outside 95% band: {len(flags)} of {nc} (expected {0.05 * nc:.1f}; below {out['n_outside95_below']}); "
          f"Bonferroni {out['n_outside_bonferroni']}")
    print(f"refused: estimate {out['total_refused_estimate']}, inference {out['total_refused_inference']}; "
          f"failed inferences {out['total_failed_inferences']} of {out['total_inferences']}")
    if 'reproduction_vs_v2' in out:
        print(f"code check, reproduction vs v2_stats: {len(repro)} values, max rel diff {out['reproduction_vs_v2']['max_rel']}")
    if 'rechecks' in out:
        for rc_ in out['rechecks']:
            print('recheck', rc_)
    if not out['complete']:
        print(f'INCOMPLETE: missing {missing} stale {stale}')
    return out


def below_cells(out):
    """Cells (n, eps) with a Wald cell of either rule below its 95% band (PLAN.md rule 4)."""
    return sorted({(f['cell']['n'], f['cell']['eps']) for f in out['wald_flags_outside95'] if c1.needs_recheck(f)})


def merge_rechecks(out):
    """Attach the stream-2 recheck of every flagged-below (cell, rule): verdict on the fresh replicates alone,
    pooled value descriptive only.  The rule of the recheck that was not flagged is recorded but not used."""
    path = out_path(c1.RECHECK_STREAM)
    flagged = [f for f in out['wald_flags_outside95'] if c1.needs_recheck(f)]
    out['rechecks_needed'] = [dict(n=f['cell']['n'], eps=f['cell']['eps'], rule=f['cell']['rule']) for f in flagged]
    if not flagged or not os.path.exists(path):
        return
    rc_ = {(c['n'], c['eps']): c for c in c2.load_json(path)['cells']}
    res = []
    m = len(flagged)
    for f in flagged:
        n, eps, rule = f['cell']['n'], f['cell']['eps'], f['cell']['rule']
        arm = 'SSP1_' + rule
        orig = [c for c in out['cells'] if c['n'] == n and c['eps'] == eps][0]['arms'][arm]['wald']
        fresh = rc_.get((n, eps))
        if fresh is None:
            res.append(dict(n=n, eps=eps, rule=rule, status='recheck missing'))
            continue
        fw = fresh['arms'][arm]['wald']
        res.append(dict(n=n, eps=eps, rule=rule, original=orig['coverage'], original_se=orig['se'],
                        fresh=fw['coverage'], fresh_se=fw['se'], fresh_releases=fw['releases'],
                        pooled_descriptive=c1.pooled(orig, fw), **c1.recheck_verdict(fw, m)))
    out['rechecks'] = res


def cmd_recheck(a):
    """Rerun every flagged-below cell on stream 2 with 1,500 cohorts, summarize it, merge into the canonical JSON."""
    c1.banner(__file__, 'recheck')
    if c1.STREAM:
        raise SystemExit('run recheck from the canonical environment (ONEREL_STREAM unset)')
    out = summarize()
    cells = below_cells(out)
    print(f'{len(cells)} cells to recheck: {cells}', flush=True)
    if cells:
        env = dict(os.environ, ONEREL_STREAM=str(c1.RECHECK_STREAM))
        cmd = [sys.executable, os.path.abspath(__file__), 'run', '--workers', str(a.workers),
               '--reps-small', str(50 if c1.TEST_RECHECK else R_RECHECK),
               '--reps-large', str(50 if c1.TEST_RECHECK else R_RECHECK), '--cells'] + [f'{n}:{e:g}' for n, e in cells]
        print(' '.join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), 'summarize', '--cells']
                       + [f'{n}:{e:g}' for n, e in cells], env=env, check=True)
        summarize()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--reps-small', type=int, default=R_SMALL)
    r.add_argument('--reps-large', type=int, default=R_LARGE)
    r.add_argument('--cells', nargs='+', help='N:EPS pairs (default: the whole grid)')
    r.add_argument('--workers', type=int, default=1)
    r.add_argument('--force', action='store_true')
    s = sub.add_parser('summarize')
    s.add_argument('--cells', nargs='+')
    rr = sub.add_parser('recheck')
    rr.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    if a.cmd == 'run':
        cmd_run(a)
    elif a.cmd == 'recheck':
        cmd_recheck(a)
    else:
        exp = [(int(x.split(':')[0]), float(x.split(':')[1])) for x in a.cells] if a.cells else None
        out = summarize(expected=exp)
        if not out['complete']:
            sys.exit(2)


if __name__ == '__main__':
    main()

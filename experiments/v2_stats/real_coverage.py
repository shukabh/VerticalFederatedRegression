"""Task 1: coverage on all 29 real datasets (Wang's published collection, experiments/adassp/datasets.py), setting I.

Population and cohorts.  Per dataset, fold-0 split of the earlier evaluation (experiments/v31_eval/real_data.py
Data.split(0)): 10% public reference rows fix the per-party block normalization and the bound B_y
(ev.per_party_preprocess(..., 'blocknorm'): each party scales its own block of every row to unit norm, B_R^2 = 2
with R's intercept, B_O = 1, y standardized and clipped at the reference 99.5% quantile).  The other rows are the
finite POPULATION (N rows).  beta* = least squares of the clipped y on the clipped design over the population.
Each replicate draws a FRESH cohort of n = N rows i.i.d. from the population (with replacement), so beta* is
exactly the target of the sampling, and runs one independent release of the mechanism on it: the coverage is over
sampling and noise together, which is what the bias-aware interval claims (a fixed cohort only checks the Wald
interval; reports/v31_more #27).

Mechanism.  Setting I (vfr/dp.py SETTINGS['I']), sigma_1, sigma_2, sigma_yy from the implementation's Calibrate at
delta = 1e-9 and eps in {0.5, 1, 2, 4, 8} (kappa 40, 40, 40, 44, 48), stage-1 rule, stage-2 release, gate,
solve.stage2_infer with 2,000 antithetic bootstrap pairs.  Recorded per release: Wald coverage of theta_lambda (the
cohort's ridge target given the release's lambda), bias-aware coverage of beta* with the guaranteed variance
(sigma_bar^2 = B_y^2, the interval the protocol reports) and with the working-model variance (s~^2), whether the
bias-aware interval is finite, lambda, L_hat, the gate.

    python experiments/v2_stats/real_coverage.py run [--reps 400] [--reps-gas 100] [--workers 2]
    python experiments/v2_stats/real_coverage.py summarize
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common2 as c2  # noqa: E402
from common2 import cs, ev, mc  # noqa: E402

import real_data as rdm  # noqa: E402
import datasets as WD  # noqa: E402

NAMES = list(WD.PUBLISHED_ORDER)
WORKDIR = os.path.join(c2.WORK, 'real_cov')
os.makedirs(WORKDIR, exist_ok=True)
OUT = os.path.join(c2.REPORT, 'real_coverage.json')


IDENT_TOL = 1e-10      # lambda_min / lambda_max of Z'Z/N below this (or a zero column): beta* not identified
ILLCOND = 1e4          # condition number above this: flagged as badly conditioned (still identified)


def population(name):
    D = rdm.Data(name)
    te, ref, m = D.split(0)
    Z, yz, yc, b, sy = ev.per_party_preprocess(D.F, D.y, ref, D.dR, 'blocknorm')
    pop = np.sort(np.concatenate([te, m]))
    Zp, yp = Z[pop], yc[pop]
    beta = np.linalg.lstsq(Zp, yp, rcond=None)[0]
    return D, Zp, yp, b, beta


def diagnostics(Zp, yp, beta, B_y):
    """Identification and misspecification diagnostics of the population (dataset-level).
    Identification: eigenvalues of S = Z'Z/N, condition number, zero columns; beta* is NOT identified when
    lambda_min/lambda_max < IDENT_TOL or a column is identically zero (then beta* = the minimum-norm fit and
    coverage of it, and OLS, are not reported).
    Misspecification (item 9): the guaranteed bias-aware variance uses sigma_bar^2 = B_y^2 as a bound on
    E[(y - x'beta*)^2 | x], the second moment of the population residual about the TARGET.  With |y| <= B_y the
    residual is at most B_y + |x'beta*|, so the bound can fail where x'beta* is large.  Reported: resid_max =
    max |y_i - x_i'beta*|, the share of rows with r_i^2 > B_y^2, and the sandwich check: the population sampling
    variance of the least-squares fit, diag((Z'Z)^-1 Z' diag(r^2) Z (Z'Z)^-1), against B_y^2 diag((Z'Z)^-1) (the
    variance the guaranteed interval assumes); if any ratio exceeds 1 the guaranteed coverage is NOT covered by its
    assumptions for that dataset."""
    N, p = Zp.shape
    S = Zp.T @ Zp / N
    ev_ = np.linalg.eigvalsh(S)
    lmin, lmax = float(ev_[0]), float(ev_[-1])
    zero_cols = [int(j) for j in range(p) if not np.any(Zp[:, j] != 0)]
    ratio = lmin / lmax if lmax > 0 else 0.0
    identified = (ratio >= IDENT_TOL) and not zero_cols
    r = yp - Zp @ beta
    out = dict(lmin=lmin, lmax=lmax, cond=(lmax / lmin if lmin > 0 else float('inf')), lmin_over_lmax=ratio,
               zero_columns=zero_cols, identified=bool(identified), ill_conditioned=bool(identified and lmax / lmin > ILLCOND),
               resid_max=float(np.max(np.abs(r))), share_resid_sq_above_By2=float(np.mean(r * r > B_y ** 2)),
               mean_resid_sq_over_By2=float(np.mean(r * r) / B_y ** 2))
    if identified:
        Sinv = np.linalg.inv(Zp.T @ Zp)
        meat = (Zp * (r * r)[:, None]).T @ Zp
        V_sand = np.diag(Sinv @ meat @ Sinv)
        V_g = B_y ** 2 * np.diag(Sinv)
        out['sandwich_over_guaranteed_max'] = float(np.max(V_sand / V_g))
        out['guaranteed_assumption_violated'] = bool(np.max(V_sand / V_g) > 1.0)
    else:
        out['sandwich_over_guaranteed_max'] = None
        out['guaranteed_assumption_violated'] = None
    return out


def cell_path(name, eps):
    return os.path.join(WORKDIR, f'{name}_eps_{eps:g}.npz')


def cfg(name, eps, reps):
    return dict(task='real_coverage', name=name, eps=float(eps), reps=int(reps), delta=c2.DELTA, setting='I',
                Bboot=c2.BBOOT, seed=[c2.BASE_SEED, 1, NAMES.index(name)])


def chash(name, eps, reps):
    return c2.cfg_hash(cfg(name, eps, reps), os.path.abspath(__file__))


def run_cell(name, eps, reps):
    t0 = time.time()
    D, Zp, yp, b, beta = population(name)
    N, p = Zp.shape
    dA = D.dR + 1
    st = c2.setting('I')
    dg = diagnostics(Zp, yp, beta, b['B_y'])
    cal = cs.calibrate(eps, b['B_R'], b['B_O'], b['B_y'], D.dR, D.dO, st['f1'], delta=c2.DELTA,
                       n_bar_O=c2.n_bar_O_for(N))
    ss = np.random.SeedSequence([c2.BASE_SEED, 1, NAMES.index(name), int(eps * 10)])
    s_data, s_noise, s_inf = ss.spawn(3)
    rd, rn, ri = (np.random.default_rng(s) for s in (s_data, s_noise, s_inf))
    keys = ('cov_theta', 'cov_beta_g', 'cov_beta_m', 'fin_g', 'fin_m', 'half_theta', 'half_beta_g')
    out = {k: np.full((reps, p), np.nan) for k in keys}
    sc = dict(lam=np.full(reps, np.nan), kindO=np.zeros(reps, bool), L_hat=np.full(reps, np.nan),
              gate=np.full(reps, np.nan), refused=np.zeros(reps, bool), failed=np.zeros(reps, bool),
              lmin_G_over_n=np.full(reps, np.nan))
    est_err = np.full((reps, p), np.nan)
    ols_err = np.full((reps, p), np.nan)
    fails, ols_fail = c2.Failures(), 0
    for r in range(reps):
        w = np.bincount(rd.integers(0, N, N), minlength=N).astype(float)     # i.i.d. draw of N rows
        try:
            Zw = Zp * w[:, None]
            G, c, yy = Zw.T @ Zp, Zw.T @ yp, float(w @ (yp * yp))
            sc['lmin_G_over_n'][r] = np.linalg.eigvalsh(G)[0] / N
            pe = c2.protocol_estimate(G[None], c[None], np.array([yy]), dA, cal, st, rn)
            s1 = pe['s1']
            sc['lam'][r], sc['kindO'][r], sc['L_hat'][r] = s1['lam'][0], s1['kind'][0] == 'O', s1['L_hat'][0]
            sd = dict(lam=s1['lam'][0], Psi=s1['Psi'][0], L_hat=s1['L_hat'][0])
            res = c2.infer_one(pe['G2'][0], pe['c2'][0], pe['yy2'][0], N, dA, sd, cal['sigma2'], cal['sigma_yy'],
                               b['B_y'], st, ri)
            sc['gate'][r] = res['theta_hat_gate']
            if dg['identified']:
                try:
                    ols_err[r] = np.linalg.solve(G, c) - beta
                except np.linalg.LinAlgError:
                    ols_fail += 1
            if res['refused']:
                sc['refused'][r] = True
                continue
            th = res['theta']
            thl = np.linalg.solve(G + sd['lam'] * sd['Psi'], c)
            est_err[r] = th - beta
            out['cov_theta'][r] = np.abs(th - thl) <= res['half_theta']
            out['half_theta'][r] = res['half_theta']
            hg, hm = res['half_beta_guaranteed'], res['half_beta_model']
            out['half_beta_g'][r] = hg
            out['cov_beta_g'][r] = np.abs(th - beta) <= hg
            out['cov_beta_m'][r] = np.abs(th - beta) <= hm
            out['fin_g'][r] = np.isfinite(hg)
            out['fin_m'][r] = np.isfinite(hm)
        except Exception as exc:                 # one replicate never loses the cell
            fails.add(exc)
            sc['failed'][r] = True
            for k in keys:
                out[k][r] = np.nan
            est_err[r] = np.nan
    c2.save_cell(cell_path(name, eps), chash(name, eps, reps), **out, **sc, est_err=est_err, ols_err=ols_err,
                 ols_linalg_errors=np.array(ols_fail), **fails.arrays(), diag=np.array(json.dumps(dg)),
                 beta=beta, N=N, p=p, dA=dA, eps=eps, sigma1=cal['sigma1'], sigma2=cal['sigma2'],
                 sigma_yy=cal['sigma_yy'], joint=cal['joint'], kappa=cal['kappa'], n_bar_O=c2.n_bar_O_for(N),
                 bounds=np.array([b['B_R'], b['B_O'], b['B_y']]),
                 clip_y=float(np.mean(np.abs(yp) >= b['B_y'] - 1e-12)))
    cv = mc.coverage_summary(out['cov_theta'])
    return (f"{name} N={N} p={p} eps={eps:g}: Wald {cv.get('coverage', float('nan')):.4f} "
            f"ridge on {np.nanmean(sc['lam'] > 0):.2f} refused {sc['refused'].mean():.3f} failed {fails.n} "
            f"identified {dg['identified']} [{time.time() - t0:.0f}s]")


def _job(args):
    try:
        return run_cell(*args)
    except Exception as exc:  # report, keep going
        import traceback
        return f'FAILED {args}: {exc!r}\n{traceback.format_exc()}'


def cmd_run(a):
    names = a.datasets or NAMES
    jobs = []
    for nm in names:
        reps = a.reps_gas if nm == 'gas' else a.reps
        for eps in c2.EPS:
            if a.force or not c2.cell_ok(cell_path(nm, eps), chash(nm, eps, reps)):
                jobs.append((nm, eps, reps))
    jobs.sort(key=lambda j: j[0] != 'gas')            # the long gas cells first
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
    for nm in NAMES:
        for eps in c2.EPS:
            f = cell_path(nm, eps)
            if not os.path.exists(f):
                continue
            d = dict(np.load(f, allow_pickle=True))
            if str(d['cfg_hash']) != chash(nm, eps, len(d['lam'])):
                print(f'skipping stale cell {f}')
                continue
            dg = json.loads(str(d['diag']))
            ok = ~d['refused'] & ~d['failed']
            fin_all = d['fin_g'][ok].all(axis=1) if ok.any() else np.array([], bool)
            cw = c2.coverage(d['cov_theta'])
            rec = dict(
                dataset=nm, eps=float(eps), N=int(d['N']), p=int(d['p']), dA=int(d['dA']), reps=int(len(d['lam'])),
                sigma1=float(d['sigma1']), sigma2=float(d['sigma2']), joint=bool(d['joint']), kappa=int(d['kappa']),
                n_bar_O=int(d['n_bar_O']), bounds=d['bounds'].tolist(), clip_y=float(d['clip_y']), diagnostics=dg,
                failed=int(d['n_fail']), fail_types=json.loads(str(d['fail_types'])),
                ols_linalg_errors=int(d['ols_linalg_errors']),
                ridge_on=c2.prop_se((d['lam'][~d['failed']] > 0).astype(float)),
                psiO=float(np.mean(d['kindO'][~d['failed']])),
                L_hat_pos=c2.prop_se((d['L_hat'][~d['failed']] > 0).astype(float)),
                refused=c2.prop_se(d['refused'][~d['failed']].astype(float)),
                lam_median=float(np.nanmedian(d['lam'])), wald=cw,
                ba_finite_share=list(c2.prop_se(fin_all.astype(float))) if fin_all.size else [float('nan')] * 2,
                half_theta_median=float(np.nanmedian(d['half_theta'][:, 1:])) if ok.any() else None)
            if dg['identified']:
                # bias-aware coverage of beta*: over all accepted releases (an unbounded interval covers), and over
                # the releases whose interval is finite in every coefficient
                rec['ba_guaranteed'] = c2.coverage(d['cov_beta_g'])
                rec['ba_model'] = c2.coverage(d['cov_beta_m'])
                rec['ba_guaranteed_finite'] = c2.coverage(d['cov_beta_g'][ok][fin_all]) if fin_all.any() else dict(releases=0)
                rec['ba_model_finite'] = c2.coverage(d['cov_beta_m'][ok][fin_all]) if fin_all.any() else dict(releases=0)
                both = ok & np.isfinite(d['ols_err']).all(axis=1) & np.isfinite(d['est_err']).all(axis=1)
                e2 = np.sum(d['est_err'][both][:, 1:] ** 2, axis=1)
                o2 = np.sum(d['ols_err'][both][:, 1:] ** 2, axis=1)
                rec['slope_rmse_ratio_vs_ols'] = list(c2.rmse_ratio_se(e2, o2)) if both.sum() > 2 else None
                rec['slope_se2_robust_vs_ols'] = c2.robust_ratio(e2, o2) if both.sum() > 2 else None
            else:
                rec['beta_excluded_reason'] = (f"beta* not identified: lambda_min/lambda_max of Z'Z/N = "
                                               f"{dg['lmin_over_lmax']:.2e}" + (f", zero columns {dg['zero_columns']}"
                                                                                if dg['zero_columns'] else ''))
            cells.append(rec)
    nc = len(cells)
    from scipy import stats
    zb = float(stats.norm.ppf(1 - 0.025 / max(nc, 1)))
    flags = []
    for c in cells:
        w = c['wald']
        if w.get('releases', 0) == 0:
            continue
        lo95, hi95 = c2.TARGET - 1.96 * w['se_at_target'], c2.TARGET + 1.96 * w['se_at_target']
        loB, hiB = c2.TARGET - zb * w['se_at_target'], c2.TARGET + zb * w['se_at_target']
        c['band95'] = [lo95, hi95]
        c['band_bonferroni'] = [loB, hiB]
        c['outside95'] = not (lo95 <= w['coverage'] <= hi95)
        c['outside_bonferroni'] = not (loB <= w['coverage'] <= hiB)
        if c['outside95']:
            flags.append(dict(dataset=c['dataset'], eps=c['eps'], coverage=w['coverage'], se=w['se'], z=w['z'],
                              side='below' if w['coverage'] < c2.TARGET else 'above',
                              outside_bonferroni=c['outside_bonferroni'], ridge_on=c['ridge_on'][0],
                              refused=c['refused'][0], N=c['N'], p=c['p']))
    # per dataset, pooled over eps (independent cells): z of the mean coverage
    per_ds = []
    for nm in NAMES:
        cc = [c for c in cells if c['dataset'] == nm and c['wald'].get('releases', 0) > 0]
        if not cc:
            continue
        m = float(np.mean([c['wald']['coverage'] for c in cc]))
        se = float(math.sqrt(sum(c['wald']['se'] ** 2 for c in cc)) / len(cc))
        se0 = float(math.sqrt(sum(c['wald']['se_at_target'] ** 2 for c in cc)) / len(cc))
        per_ds.append(dict(dataset=nm, N=cc[0]['N'], p=cc[0]['p'], wald_mean=m, se=se, z=(m - c2.TARGET) / se0,
                           identified=cc[0]['diagnostics']['identified'], diagnostics=cc[0]['diagnostics'],
                           ba_g_cov_min=min([c['ba_guaranteed']['coverage'] for c in cc
                                             if c.get('ba_guaranteed', {}).get('releases', 0) > 0], default=None),
                           ba_finite_share=[c['ba_finite_share'][0] for c in cc],
                           ridge_on=[c['ridge_on'][0] for c in cc], refused=[c['refused'][0] for c in cc]))
    out = dict(design=__doc__.split('\n\n')[1:4], setting=c2.setting('I'), delta=c2.DELTA, eps=c2.EPS,
               target=c2.TARGET, Bboot=c2.BBOOT, n_cells=nc, z_bonferroni=zb, cells=cells, per_dataset=per_ds,
               flags_outside95=flags,
               n_outside95=len(flags), n_outside95_expected=0.05 * nc,
               n_outside_bonferroni=sum(1 for f in flags if f['outside_bonferroni']),
               not_identified=[r['dataset'] for r in per_ds if not r['identified']],
               ill_conditioned=[r['dataset'] for r in per_ds if r['diagnostics']['ill_conditioned']],
               guaranteed_assumption_violated=[r['dataset'] for r in per_ds
                                               if r['diagnostics'].get('guaranteed_assumption_violated')],
               total_failed_replicates=sum(c['failed'] for c in cells),
               total_ols_linalg_errors=sum(c['ols_linalg_errors'] for c in cells))
    c2.save_json(out, OUT)
    print('wrote', OUT)
    for c in cells:
        w = c['wald']
        if w.get('releases', 0) == 0:
            print(f"{c['dataset']:13s} eps={c['eps']:g}: all refused")
            continue
        print(f"{c['dataset']:13s} N={c['N']:6d} p={c['p']:3d} eps={c['eps']:3g} ridge={c['ridge_on'][0]:.2f} "
              f"ref={c['refused'][0]:.3f} Wald={w['coverage']:.4f}+-{w['se']:.4f} z={w['z']:+.2f} "
              f"fin={c['ba_finite_share'][0]:.2f} fail={c['failed']} "
              + (f"BAg={c['ba_guaranteed']['coverage']:.3f} "
                 f"BAg|fin={c['ba_guaranteed_finite'].get('coverage', float('nan')):.3f} "
                 f"BAm|fin={c['ba_model_finite'].get('coverage', float('nan')):.3f}" if 'ba_guaranteed' in c
                 else 'beta* not identified')
              + ('  <-- outside 95% band' if c.get('outside95') else ''))
    print(f"outside 95% band: {len(flags)} of {nc} (expected {0.05 * nc:.1f}); Bonferroni: {out['n_outside_bonferroni']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--datasets', nargs='+')
    r.add_argument('--reps', type=int, default=400)
    r.add_argument('--reps-gas', type=int, default=100)
    r.add_argument('--workers', type=int, default=2)
    r.add_argument('--force', action='store_true')
    sub.add_parser('summarize')
    a = ap.parse_args()
    if a.cmd == 'run':
        cmd_run(a)
    else:
        summarize()


if __name__ == '__main__':
    main()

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


def population(name):
    D = rdm.Data(name)
    te, ref, m = D.split(0)
    Z, yz, yc, b, sy = ev.per_party_preprocess(D.F, D.y, ref, D.dR, 'blocknorm')
    pop = np.sort(np.concatenate([te, m]))
    Zp, yp = Z[pop], yc[pop]
    beta = np.linalg.lstsq(Zp, yp, rcond=None)[0]
    return D, Zp, yp, b, beta


def cell_path(name, eps):
    return os.path.join(WORKDIR, f'{name}_eps_{eps:g}.npz')


def run_cell(name, eps, reps):
    t0 = time.time()
    D, Zp, yp, b, beta = population(name)
    N, p = Zp.shape
    dA = D.dR + 1
    st = c2.setting('I')
    cal = cs.calibrate(eps, b['B_R'], b['B_O'], b['B_y'], D.dR, D.dO, st['f1'], delta=c2.DELTA)
    ss = np.random.SeedSequence([c2.BASE_SEED, 1, sum(map(ord, name)), int(eps * 10)])
    s_data, s_noise, s_inf = ss.spawn(3)
    rd, rn, ri = (np.random.default_rng(s) for s in (s_data, s_noise, s_inf))
    keys = ('cov_theta', 'cov_beta_g', 'cov_beta_m', 'fin_g', 'fin_m', 'half_theta', 'half_beta_g')
    out = {k: np.full((reps, p), np.nan) for k in keys}
    sc = dict(lam=np.empty(reps), kindO=np.zeros(reps, bool), L_hat=np.empty(reps), gate=np.empty(reps),
              refused=np.zeros(reps, bool), lmin_G_over_n=np.empty(reps))
    est_err = np.full((reps, p), np.nan)
    ols_err = np.full((reps, p), np.nan)
    for r in range(reps):
        w = np.bincount(rd.integers(0, N, N), minlength=N).astype(float)     # i.i.d. draw of N rows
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
        try:
            bo = np.linalg.solve(G, c)
            ols_err[r] = bo - beta
        except np.linalg.LinAlgError:
            pass
        if res['refused']:
            sc['refused'][r] = True
            continue
        th = res['theta']
        try:
            thl = np.linalg.solve(G + sd['lam'] * sd['Psi'], c)
        except np.linalg.LinAlgError:
            thl = np.linalg.lstsq(G + sd['lam'] * sd['Psi'], c, rcond=None)[0]
        est_err[r] = th - beta
        out['cov_theta'][r] = np.abs(th - thl) <= res['half_theta']
        out['half_theta'][r] = res['half_theta']
        hg, hm = res['half_beta_guaranteed'], res['half_beta_model']
        out['half_beta_g'][r] = hg
        out['cov_beta_g'][r] = np.abs(th - beta) <= hg
        out['cov_beta_m'][r] = np.abs(th - beta) <= hm
        out['fin_g'][r] = np.isfinite(hg)
        out['fin_m'][r] = np.isfinite(hm)
    np.savez_compressed(cell_path(name, eps), **out, **sc, est_err=est_err, ols_err=ols_err, beta=beta, N=N, p=p,
                        dA=dA, eps=eps, sigma1=cal['sigma1'], sigma2=cal['sigma2'], sigma_yy=cal['sigma_yy'],
                        joint=cal['joint'], kappa=cal['kappa'], bounds=np.array([b['B_R'], b['B_O'], b['B_y']]),
                        ell=float(np.linalg.eigvalsh(Zp.T @ Zp / N)[0]),
                        resid_max=float(np.max(np.abs(yp - Zp @ beta))),
                        clip_y=float(np.mean(np.abs(yp) >= b['B_y'] - 1e-12)))
    cv = mc.coverage_summary(out['cov_theta'])
    return (f"{name} N={N} p={p} eps={eps:g}: Wald {cv.get('coverage', float('nan')):.4f} "
            f"ridge on {np.mean(sc['lam'] > 0):.2f} refused {sc['refused'].mean():.3f} [{time.time() - t0:.0f}s]")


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
            if a.force or not os.path.exists(cell_path(nm, eps)):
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
            d = dict(np.load(f))
            ok = ~d['refused']
            fin_all = d['fin_g'][ok].all(axis=1) if ok.any() else np.array([])
            cw = c2.coverage(d['cov_theta'])
            # bias-aware coverage: over all accepted releases (an unbounded interval covers), and over the releases
            # whose interval is finite (all coefficients finite)
            cbg = c2.coverage(d['cov_beta_g'])
            cbm = c2.coverage(d['cov_beta_m'])
            cbg_fin = c2.coverage(d['cov_beta_g'][ok][fin_all]) if fin_all.any() else dict(releases=0)
            cbm_fin = c2.coverage(d['cov_beta_m'][ok][fin_all]) if fin_all.any() else dict(releases=0)
            fs, fse = c2.prop_se(fin_all.astype(float)) if fin_all.size else (float('nan'), float('nan'))
            e2 = np.nansum(d['est_err'][:, 1:] ** 2, axis=1)[ok]
            o2 = np.nansum(d['ols_err'][:, 1:] ** 2, axis=1)[ok]
            rr = c2.rmse_ratio_se(e2, o2) if ok.sum() > 2 else (float('nan'), float('nan'))
            cells.append(dict(
                dataset=nm, eps=float(eps), N=int(d['N']), p=int(d['p']), dA=int(d['dA']), reps=int(len(d['lam'])),
                sigma1=float(d['sigma1']), sigma2=float(d['sigma2']), joint=bool(d['joint']), kappa=int(d['kappa']),
                bounds=d['bounds'].tolist(), ell=float(d['ell']), resid_max=float(d['resid_max']),
                clip_y=float(d['clip_y']),
                ridge_on=c2.prop_se((d['lam'] > 0).astype(float)), psiO=float(np.mean(d['kindO'])),
                L_hat_pos=c2.prop_se((d['L_hat'] > 0).astype(float)), refused=c2.prop_se(d['refused'].astype(float)),
                lam_median=float(np.median(d['lam'])), lam_over_n_median=float(np.median(d['lam'])) / int(d['N']),
                wald=cw, ba_guaranteed=cbg, ba_model=cbm, ba_guaranteed_finite=cbg_fin, ba_model_finite=cbm_fin,
                ba_finite_share=[fs, fse],
                half_theta_median=float(np.nanmedian(d['half_theta'][:, 1:])) if ok.any() else None,
                slope_rmse_ratio_vs_ols=list(rr)))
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
                           ba_g_cov_min=min(c['ba_guaranteed']['coverage'] for c in cc
                                            if c['ba_guaranteed'].get('releases', 0) > 0),
                           ba_finite_share=[c['ba_finite_share'][0] for c in cc],
                           ridge_on=[c['ridge_on'][0] for c in cc], refused=[c['refused'][0] for c in cc]))
    out = dict(design=__doc__.split('\n\n')[1:4], setting=c2.setting('I'), delta=c2.DELTA, eps=c2.EPS,
               target=c2.TARGET, Bboot=c2.BBOOT, n_cells=nc, z_bonferroni=zb, cells=cells, per_dataset=per_ds,
               flags_outside95=flags,
               n_outside95=len(flags), n_outside95_expected=0.05 * nc,
               n_outside_bonferroni=sum(1 for f in flags if f['outside_bonferroni']))
    c2.save_json(out, OUT)
    print('wrote', OUT)
    for c in cells:
        w = c['wald']
        if w.get('releases', 0) == 0:
            print(f"{c['dataset']:13s} eps={c['eps']:g}: all refused")
            continue
        print(f"{c['dataset']:13s} N={c['N']:6d} p={c['p']:3d} eps={c['eps']:3g} ridge={c['ridge_on'][0]:.2f} "
              f"ref={c['refused'][0]:.3f} Wald={w['coverage']:.4f}+-{w['se']:.4f} z={w['z']:+.2f} "
              f"BAg={c['ba_guaranteed']['coverage']:.3f} fin={c['ba_finite_share'][0]:.2f} "
              f"BAg|fin={c['ba_guaranteed_finite'].get('coverage', float('nan')):.3f} "
              f"BAm|fin={c['ba_model_finite'].get('coverage', float('nan')):.3f}"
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

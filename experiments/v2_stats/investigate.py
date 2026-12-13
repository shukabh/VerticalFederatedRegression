"""Investigation of the real-data cells outside their binomial band (real_coverage.json).

1. Below the band: re-run each such cell with fresh seeds and --reps-recheck resampled cohorts (as the earlier
   recheck in experiments/v31_more/coverage_real.py), to tell a fluctuation from a shortfall.
2. Above the band (over-coverage with the ridge on): on a FIXED cohort (the whole population, so theta_lambda is a
   fixed function of the data and lambda) compare, per coefficient, the empirical s.d. of theta~ - theta_lambda over
   independent releases with the median mechanism s.e. the Wald interval uses (the parametric-bootstrap s.d., i.e.
   half_theta / z).  A ratio below 1 means the bootstrap overstates the mechanism variance (conservative interval).
   The bootstrap is centred at the NOISY released Gram matrix G~_2 + lambda Psi, and the inverse is operator convex,
   so its spread of (G~_2 + E* + lambda Psi)^-1 c~ tends to exceed that of (G_2 + E + lambda Psi)^-1 c; the effect
   grows with sigma_2 / lambda_min(G + lambda Psi), which is largest when the ridge is on and p is large.  We record
   that ratio as the explanatory variable.

    python experiments/v2_stats/investigate.py [--reps-recheck 1500] [--reps-fixed 300] [--workers 2]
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
from common2 import cs  # noqa: E402
import real_coverage as rc  # noqa: E402

OUT = os.path.join(c2.REPORT, 'investigation.json')
WORKDIR = os.path.join(c2.WORK, 'investigate')
os.makedirs(WORKDIR, exist_ok=True)


def recheck(name, eps, reps, seed_offset=0):
    """Fresh-seed rerun of one real_coverage cell (resampled cohorts)."""
    D, Zp, yp, b, beta = rc.population(name)
    N, p = Zp.shape
    dA = D.dR + 1
    st = c2.setting('I')
    cal = cs.calibrate(eps, b['B_R'], b['B_O'], b['B_y'], D.dR, D.dO, st['f1'], delta=c2.DELTA, n_bar_O=c2.n_bar_O_for(N))
    ss = np.random.SeedSequence([c2.BASE_SEED + seed_offset, 77, rc.NAMES.index(name), int(eps * 10)])
    rd, rn, ri = (np.random.default_rng(s) for s in ss.spawn(3))
    cov = np.full((reps, p), np.nan)
    fails = c2.Failures()
    for r in range(reps):
        w = np.bincount(rd.integers(0, N, N), minlength=N).astype(float)
        try:
            Zw = Zp * w[:, None]
            G, c, yy = Zw.T @ Zp, Zw.T @ yp, float(w @ (yp * yp))
            pe = c2.protocol_estimate(G[None], c[None], np.array([yy]), dA, cal, st, rn)
            s1 = pe['s1']
            sd = dict(lam=s1['lam'][0], Psi=s1['Psi'][0], L_hat=s1['L_hat'][0])
            res = c2.infer_one(pe['G2'][0], pe['c2'][0], pe['yy2'][0], N, dA, sd, cal['sigma2'], cal['sigma_yy'],
                               b['B_y'], st, ri)
            if res['refused']:
                continue
            thl = np.linalg.solve(G + sd['lam'] * sd['Psi'], c)
            cov[r] = np.abs(res['theta'] - thl) <= res['half_theta']
        except Exception as exc:
            fails.add(exc)
    return dict(kind='recheck', dataset=name, eps=eps, reps=reps, wald=c2.coverage(cov), failures=fails.counts)


def fixed(name, eps, reps):
    """Fixed cohort (the whole population): empirical s.d. of theta~ - theta_lambda vs the bootstrap s.e."""
    D, Zp, yp, b, beta = rc.population(name)
    N, p = Zp.shape
    dA = D.dR + 1
    st = c2.setting('I')
    cal = cs.calibrate(eps, b['B_R'], b['B_O'], b['B_y'], D.dR, D.dO, st['f1'], delta=c2.DELTA, n_bar_O=c2.n_bar_O_for(N))
    G, c, yy = Zp.T @ Zp, Zp.T @ yp, float(yp @ yp)
    ss = np.random.SeedSequence([c2.BASE_SEED, 78, rc.NAMES.index(name), int(eps * 10)])
    rn, ri = (np.random.default_rng(s) for s in ss.spawn(2))
    dev = np.full((reps, p), np.nan)
    se = np.full((reps, p), np.nan)
    cov = np.full((reps, p), np.nan)
    lam = np.full(reps, np.nan)
    lmin_ratio = np.full(reps, np.nan)
    fails = c2.Failures()
    for r in range(reps):
        try:
            pe = c2.protocol_estimate(G[None], c[None], np.array([yy]), dA, cal, st, rn)
            s1 = pe['s1']
            sd = dict(lam=s1['lam'][0], Psi=s1['Psi'][0], L_hat=s1['L_hat'][0])
            res = c2.infer_one(pe['G2'][0], pe['c2'][0], pe['yy2'][0], N, dA, sd, cal['sigma2'], cal['sigma_yy'],
                               b['B_y'], st, ri)
            if res['refused']:
                continue
            Gl = G + sd['lam'] * sd['Psi']
            thl = np.linalg.solve(Gl, c)
            dev[r] = res['theta'] - thl
            se[r] = res['half_theta'] / res['z']
            cov[r] = np.abs(dev[r]) <= res['half_theta']
            lam[r] = sd['lam']
            lmin_ratio[r] = cal['sigma2'] * math.sqrt(p) / np.linalg.eigvalsh(Gl)[0]
        except Exception as exc:
            fails.add(exc)
    ok = np.isfinite(dev).all(axis=1)
    emp = dev[ok].std(axis=0, ddof=1)
    boot = np.median(se[ok], axis=0)
    ratio = emp / boot
    # MC SE of the s.d. ratio per coefficient: sd of an s.d. estimate ~ s / sqrt(2 (R - 1))
    return dict(kind='fixed', dataset=name, eps=eps, reps=int(ok.sum()), wald=c2.coverage(cov),
                sd_ratio_per_coef=ratio.tolist(), sd_ratio_mean=float(ratio.mean()),
                sd_ratio_mean_se=float(np.mean(ratio) / math.sqrt(2 * (ok.sum() - 1)) / math.sqrt(p)),
                ridge_on=float(np.mean(lam[ok] > 0)), sigma2_sqrt_p_over_lmin=float(np.median(lmin_ratio[ok])),
                failures=fails.counts)


def _job(a):
    kind, name, eps, reps = a
    t0 = time.time()
    try:
        out = recheck(name, eps, reps) if kind == 'recheck' else fixed(name, eps, reps)
    except Exception as exc:
        import traceback
        return dict(kind=kind, dataset=name, eps=eps, error=repr(exc), tb=traceback.format_exc())
    out['seconds'] = time.time() - t0
    return out


def extra_3droad():
    """3droad at eps = 1 stayed below the band in the first recheck: a second independent resampled recheck (seed
    offset 1, 1,500 cohorts) and a fixed-cohort check with 3,000 releases.  Written to investigation_3droad.json."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(recheck, '3droad', 1.0, 1500, 1)
        f2 = ex.submit(fixed, '3droad', 1.0, 3000)
        out = dict(recheck_seed_offset_1=f1.result(), fixed_3000=f2.result())
    c2.save_json(out, os.path.join(c2.REPORT, 'investigation_3droad.json'))
    print(out['recheck_seed_offset_1']['wald']['coverage'], out['fixed_3000']['wald']['coverage'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps-recheck', type=int, default=1500)
    ap.add_argument('--reps-fixed', type=int, default=300)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--extra-3droad', action='store_true')
    a = ap.parse_args()
    if a.extra_3droad:
        return extra_3droad()
    R = c2.load_json(rc.OUT)
    below = [(f['dataset'], f['eps']) for f in R['flags_outside95'] if f['side'] == 'below']
    above = sorted([f for f in R['flags_outside95'] if f['side'] == 'above'], key=lambda f: -f['z'])
    # fixed-cohort variance check: the most over-covering cell of each flagged dataset (excluding gas: p = 129 is
    # 9 s per release), plus ridge-off controls
    seen, fx = set(), []
    for f in above:
        if f['dataset'] in seen or f['dataset'] == 'gas':
            continue
        seen.add(f['dataset'])
        fx.append((f['dataset'], f['eps']))
    controls = [('3droad', 2.0), ('kin40k', 2.0), ('tamielectric', 2.0)]
    jobs = [('recheck', n, e, a.reps_recheck) for n, e in below] + \
           [('fixed', n, e, a.reps_fixed) for n, e in fx + controls]
    print(f'{len(jobs)} jobs', flush=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(_job, jobs))
    for r in res:
        if 'error' in r:
            print('FAILED', r['dataset'], r['eps'], r['error'])
        elif r['kind'] == 'recheck':
            print(f"recheck {r['dataset']} eps={r['eps']:g}: {r['wald']['coverage']:.4f} +- {r['wald']['se']:.4f} (z {r['wald']['z']:+.2f})")
        else:
            print(f"fixed {r['dataset']:12s} eps={r['eps']:g}: ridge on {r['ridge_on']:.2f} sd ratio {r['sd_ratio_mean']:.3f} "
                  f"+- {r['sd_ratio_mean_se']:.3f} sigma2 sqrt(p)/lmin {r['sigma2_sqrt_p_over_lmin']:.3f} Wald {r['wald']['coverage']:.4f}")
    fixed_rows = [r for r in res if r.get('kind') == 'fixed' and 'error' not in r]
    if len(fixed_rows) > 2:
        x = np.log([r['sigma2_sqrt_p_over_lmin'] for r in fixed_rows])
        y = np.array([r['sd_ratio_mean'] for r in fixed_rows])
        corr = float(np.corrcoef(x, y)[0, 1])
    else:
        corr = None
    c2.save_json(dict(doc=__doc__, below_band=below, results=res,
                      corr_log_noise_to_curvature_vs_sd_ratio=corr), OUT)
    print('wrote', OUT, 'corr', corr)


if __name__ == '__main__':
    main()

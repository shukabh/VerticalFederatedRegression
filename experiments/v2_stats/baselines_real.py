"""Task 3 (real data): the baselines against the protocol on Wang's 29 datasets, same data, same design, same budget.

Design of the paper's 29-dataset benchmark (experiments/v31_settings/real_settings.py, arm (d)): 10-fold
cross-validation on the earlier folds, 10% public reference rows per fold, every other training row matched, each
party normalizes its own block of every row (B_R^2 = 2 with R's intercept, B_O = 1, B_y from the reference rows),
delta = 1e-6 as in Wang's evaluation and the paper's benchmark, eps in {0.5, 1, 2, 4, 8}, 50 noise draws per fold.
Every arm sees the same matched rows and the same clipped design, and is tested on the held-out fold (standardized,
unclipped y, reported on Wang's common y scale as in the paper).  Arms:

  I, P        the protocol (two releases, stage-1 rule, gate; a refused release outputs theta = 0); I and P share noise;
  SSP1_I/P    one-release SSP at the same total budget, ridge by I's / P's rule on that single release;
  XuFM        Xu-Yuan-Wu functional mechanism (Laplace on every coefficient, pure eps-DP, full record), regularized;
  XuFM_trim   the same with spectral trimming only;
  AdaSSP      AdaSSP on the protocol's design and accountant (idealized: needs lambda_min of the joined Gram);
  np          non-private (Z'Z + I)^-1 Z'y on the same rows (Wang's non-private estimator).

Monte Carlo / sampling error: per dataset the 10 folds are the independent units (each fold's value averages its 50
draws); arm-vs-arm comparisons are paired over folds (t interval), as in the paper.

    python experiments/v2_stats/baselines_real.py run [--workers 2]
    python experiments/v2_stats/baselines_real.py summarize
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
from common2 import cs, ev  # noqa: E402

import real_data as rdm  # noqa: E402
import datasets as WD  # noqa: E402

NAMES = list(WD.PUBLISHED_ORDER)
K = rdm.K
R = 50
DELTA_B = 1e-6
ARMS = ['I', 'P', 'SSP1_I', 'SSP1_P', 'XuFM', 'XuFM_trim', 'AdaSSP']
WORKDIR = os.path.join(c2.WORK, 'baselines_real')
os.makedirs(WORKDIR, exist_ok=True)
OUT = os.path.join(c2.REPORT, 'baselines_real.json')


def ds_path(name):
    return os.path.join(WORKDIR, f'{name}.npz')


def run_dataset(name, R_=R):
    t0 = time.time()
    D = rdm.Data(name)
    E = len(c2.EPS)
    st = {'I': c2.setting('I'), 'P': c2.setting('P')}
    mse = {a: np.zeros((E, K)) for a in ARMS}
    extra = {f'{a}_{x}': np.full((E, K), np.nan) for a in ARMS for x in ('refused', 'ridge_on', 'lam')}
    np_mse = np.zeros(K)
    for f in range(K):
        te, ref, m = D.split(f)
        Z, yz, yc, b, sy = ev.per_party_preprocess(D.F, D.y, ref, D.dR, 'blocknorm')
        unit = (sy / D.Mw) ** 2
        Zm, ym = Z[m], yc[m]
        G, c, yy = Zm.T @ Zm, Zm.T @ ym, float(ym @ ym)
        Zt, yt = Z[te], yz[te]
        np_mse[f] = ev.test_mse(Zt, yt, ev.ridge1(Zm, ym)) * unit
        bounds = (b['B_R'], b['B_O'], b['B_y'])
        dA = D.dR + 1
        Gs, cv, yys = np.broadcast_to(G, (R_,) + G.shape).copy(), np.broadcast_to(c, (R_, len(c))).copy(), np.full(R_, yy)
        for e, eps in enumerate(c2.EPS):
            cal = cs.calibrate(eps, *bounds, D.dR, D.dO, st['I']['f1'], delta=DELTA_B)
            key = [c2.BASE_SEED, 9, sum(map(ord, name)), f, e]
            res = {}
            for s in ('I', 'P'):
                res[s] = c2.protocol_estimate(Gs, cv, yys, dA, cal, st[s], np.random.default_rng(key + [1]))
                res['SSP1_' + s] = c2.ssp1_estimate(Gs, cv, yys, dA, cal, st[s], np.random.default_rng(key + [2]))
            for nm, reg in (('XuFM', True), ('XuFM_trim', False)):
                res[nm] = c2.xu_fm_estimate(Gs, cv, eps, bounds, D.dR, D.dO, np.random.default_rng(key + [3]), reg=reg)
            res['AdaSSP'] = c2.adassp_ideal_estimate(Gs, cv, dA, cal, bounds, DELTA_B, np.random.default_rng(key + [4]))
            for a in ARMS:
                mse[a][e, f] = float(np.mean(ev.test_mse(Zt, yt, res[a]['theta']))) * unit
                if 'refused' in res[a]:
                    extra[f'{a}_refused'][e, f] = float(np.mean(res[a]['refused']))
                lam = res[a]['s1']['lam'] if 's1' in res[a] else np.broadcast_to(np.asarray(res[a]['lam'], float), (R_,))
                extra[f'{a}_ridge_on'][e, f] = float(np.mean(lam > 0))
                extra[f'{a}_lam'][e, f] = float(np.median(lam))
    np.savez_compressed(ds_path(name), np_mse=np_mse, n=D.n, d=D.d, dR=D.dR, dO=D.dO,
                        **{f'mse_{a}': v for a, v in mse.items()}, **extra)
    return f'{name}: {time.time() - t0:.0f}s'


def _job(name):
    try:
        return run_dataset(name)
    except Exception as exc:
        import traceback
        return f'FAILED {name}: {exc!r}\n{traceback.format_exc()}'


def cmd_run(a):
    names = [n for n in (a.datasets or NAMES) if a.force or not os.path.exists(ds_path(n))]
    names.sort(key=lambda n: n != 'gas')
    if a.workers <= 1:
        for n in names:
            print(_job(n), flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for msg in ex.map(_job, names):
                print(msg, flush=True)
    print('done', flush=True)


def paired(a, b):
    """Paired over folds: mean of a/b - 1 per fold? No: mean difference with t interval, and the ratio of means."""
    d = a - b
    k = len(d)
    t = ev.t95(k)
    md, sd = float(d.mean()), float(d.std(ddof=1))
    hw = t * sd / math.sqrt(k)
    verdict = 'lower' if md + hw < 0 else ('higher' if md - hw > 0 else 'n.s.')
    return dict(mean_diff=md, se=sd / math.sqrt(k), hw95=hw, verdict=verdict, ratio=float(a.mean() / b.mean()))


def summarize():
    per = []
    for nm in NAMES:
        f = ds_path(nm)
        if not os.path.exists(f):
            continue
        d = dict(np.load(f))
        rec = dict(dataset=nm, n=int(d['n']), d=int(d['d']), np_mse=c2.mean_se(d['np_mse']), eps={})
        for e, eps in enumerate(c2.EPS):
            E_ = {}
            for a in ARMS:
                v = d[f'mse_{a}'][e]
                E_[a] = dict(mse=c2.mean_se(v), ratio_np=c2.ratio_se(v, d['np_mse']),
                             refused=float(np.nanmean(d[f'{a}_refused'][e])) if np.isfinite(d[f'{a}_refused'][e]).any() else None,
                             ridge_on=float(np.mean(d[f'{a}_ridge_on'][e])), lam_median=float(np.median(d[f'{a}_lam'][e])))
            E_['vs_I'] = {a: paired(d[f'mse_{a}'][e], d['mse_I'][e]) for a in ARMS if a != 'I'}
            E_['vs_P'] = {a: paired(d[f'mse_{a}'][e], d['mse_P'][e]) for a in ARMS if a not in ('P',)}
            rec['eps'][str(eps)] = E_
        per.append(rec)
    agg = {}
    for eps in c2.EPS:
        k = str(eps)
        A = {}
        for ref in ('I', 'P'):
            for a in ARMS:
                if a == ref:
                    continue
                cmp_ = [r['eps'][k][f'vs_{ref}'][a] for r in per]
                A[f'{a}_vs_{ref}'] = dict(lower=sum(c['verdict'] == 'lower' for c in cmp_),
                                          higher=sum(c['verdict'] == 'higher' for c in cmp_),
                                          median_gap=float(np.median([c['ratio'] - 1 for c in cmp_])),
                                          datasets=len(cmp_))
        A['median_ratio_np'] = {a: float(np.median([r['eps'][k][a]['ratio_np'][0] for r in per])) for a in ARMS}
        agg[k] = A
    out = dict(design=__doc__.split('\n\n')[1:3], delta=DELTA_B, eps=c2.EPS, folds=K, draws=R, arms=ARMS,
               per_dataset=per, aggregate=agg)
    c2.save_json(out, OUT)
    print('wrote', OUT)
    for k, A in agg.items():
        print(f'eps={k}: median ratio to non-private ' + ', '.join(f"{a} {v:.3f}" for a, v in A['median_ratio_np'].items()))
        for key in ('SSP1_I_vs_I', 'SSP1_P_vs_P', 'XuFM_vs_I', 'XuFM_vs_P', 'AdaSSP_vs_I', 'AdaSSP_vs_P', 'P_vs_I'):
            v = A[key]
            print(f"   {key}: lower {v['lower']} / higher {v['higher']} of {v['datasets']}, median gap {v['median_gap']:+.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--datasets', nargs='+')
    r.add_argument('--workers', type=int, default=1)
    r.add_argument('--force', action='store_true')
    sub.add_parser('summarize')
    a = ap.parse_args()
    cmd_run(a) if a.cmd == 'run' else summarize()


if __name__ == '__main__':
    main()

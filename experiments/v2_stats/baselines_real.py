"""Task 3 (real data): the baselines against the protocol on Wang's 29 datasets, same data, same design, same budget.

Design of the paper's 29-dataset benchmark (experiments/v31_settings/real_settings.py, arm (d)): 10-fold
cross-validation on the earlier folds, 10% public reference rows per fold, every other training row matched, each
party normalizes its own block of every row (B_R^2 = 2 with R's intercept, B_O = 1, B_y from the reference rows),
delta = 1e-6 as in Wang's evaluation and the paper's benchmark, eps in {0.5, 1, 2, 4, 8}, 50 noise draws per fold.
Every arm sees the same matched rows and the same clipped design, and is tested on the held-out fold (standardized,
unclipped y, reported on Wang's common y scale as in the paper).  Arms:

  I, P        the protocol (two releases, stage-1 rule, gate; a refused release outputs theta = 0); I and P share noise;
  SSP1_I/P    one-release SSP at the same total budget, ridge by I's / P's rule on that single release;
  XuFM        Xu-Yuan-Wu functional mechanism (Laplace on every coefficient, PURE eps-DP, full-record adjacency),
              eigenvalues of the regularized noisy Gram floored at the regularization;
  XuFM_trim   the same noise, Zhang et al.'s spectral trimming at a positive threshold, no regularization;
  XuFM_adj    the functional mechanism under the protocol's adjacency (x_R fixed, y^2 dropped, A exact), floored;
  AdaSSP      AdaSSP on the protocol's design and accountant (idealized: needs lambda_min of the joined Gram);
  np          non-private (Z'Z + I)^-1 Z'y on the same rows (Wang's non-private estimator).

Monte Carlo / sampling error: per dataset each fold's value summarizes its 50 draws (mean; and, robust to the heavy
tails of some arms, the median and the 10%-trimmed mean); arm-vs-arm comparisons are paired over the 10 folds with the
Nadeau-Bengio corrected resampled t-test (the training sets of cross-validation folds overlap), and fold means carry
the same corrected SE.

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
ARMS = ['I', 'P', 'SSP1_I', 'SSP1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP']
WORKDIR = os.path.join(c2.WORK, 'baselines_real')
os.makedirs(WORKDIR, exist_ok=True)
OUT = os.path.join(c2.REPORT, 'baselines_real.json')


def ds_path(name):
    return os.path.join(WORKDIR, f'{name}.npz')


def chash(name):
    return c2.cfg_hash(dict(task='baselines_real', name=name, R=R, K=K, delta=DELTA_B, eps=c2.EPS, arms=ARMS,
                            seed=[c2.BASE_SEED, 9, NAMES.index(name)]), os.path.abspath(__file__))


def run_dataset(name, R_=R):
    t0 = time.time()
    D = rdm.Data(name)
    E = len(c2.EPS)
    st = {'I': c2.setting('I'), 'P': c2.setting('P')}
    draws = {a: np.full((E, K, R_), np.nan) for a in ARMS}            # per-draw test MSE (Wang's y scale)
    extra = {f'{a}_{x}': np.full((E, K), np.nan) for a in ARMS for x in ('refused', 'ridge_on', 'lam')}
    np_mse = np.zeros(K)
    n_test, n_train = np.zeros(K), np.zeros(K)
    fails = c2.Failures()
    for f in range(K):
        te, ref, m = D.split(f)
        n_test[f], n_train[f] = len(te), len(m)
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
            cal = cs.calibrate(eps, *bounds, D.dR, D.dO, st['I']['f1'], delta=DELTA_B, n_bar_O=c2.n_bar_O_for(D.n))
            key = [c2.BASE_SEED, 9, NAMES.index(name), f, e]
            jobs = {}
            for s_ in ('I', 'P'):
                jobs[s_] = lambda s_=s_: c2.protocol_estimate(Gs, cv, yys, dA, cal, st[s_], np.random.default_rng(key + [1]))
                jobs['SSP1_' + s_] = lambda s_=s_: c2.ssp1_estimate(Gs, cv, yys, dA, cal, st[s_], np.random.default_rng(key + [2]))
            for nm, var in c2.FM_VARIANTS.items():
                jobs[nm] = lambda var=var: c2.xu_fm_estimate(Gs, cv, eps, bounds, D.dR, D.dO,
                                                             np.random.default_rng(key + [3]), variant=var)
            jobs['AdaSSP'] = lambda: c2.adassp_ideal_estimate(Gs, cv, dA, cal, bounds, DELTA_B, np.random.default_rng(key + [4]))
            for a in ARMS:
                try:
                    r_ = jobs[a]()
                    draws[a][e, f] = ev.test_mse(Zt, yt, r_['theta']) * unit
                    if 'refused' in r_:
                        extra[f'{a}_refused'][e, f] = float(np.mean(r_['refused']))
                    lam = r_['s1']['lam'] if 's1' in r_ else np.broadcast_to(np.asarray(r_['lam'], float), (R_,))
                    extra[f'{a}_ridge_on'][e, f] = float(np.mean(lam > 0))
                    extra[f'{a}_lam'][e, f] = float(np.median(lam))
                except Exception as exc:              # one (fold, eps, arm) never loses the dataset
                    fails.add(exc)
    c2.save_cell(ds_path(name), chash(name), np_mse=np_mse, n=D.n, d=D.d, dR=D.dR, dO=D.dO, n_test=n_test,
                 n_train=n_train, **fails.arrays(), **{f'draws_{a}': v for a, v in draws.items()}, **extra)
    return f'{name}: {time.time() - t0:.0f}s, failures {fails.n}'


def _job(name):
    try:
        return run_dataset(name)
    except Exception as exc:
        import traceback
        return f'FAILED {name}: {exc!r}\n{traceback.format_exc()}'


def cmd_run(a):
    names = [n for n in (a.datasets or NAMES) if a.force or not c2.cell_ok(ds_path(n), chash(n))]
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


def paired_nb(a, b, n_test, n_train):
    """Paired comparison over the K cross-validation folds with the Nadeau-Bengio (2003) corrected resampled t-test:
    the training sets overlap, so the variance of the mean fold difference is (1/K + n_test/n_train) s^2 instead of
    s^2 / K; t with K - 1 degrees of freedom."""
    d = np.asarray(a, float) - np.asarray(b, float)
    k = len(d)
    md, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd * math.sqrt(1.0 / k + float(np.mean(n_test) / np.mean(n_train)))
    hw = ev.t95(k) * se
    verdict = 'lower' if md + hw < 0 else ('higher' if md - hw > 0 else 'n.s.')
    return dict(mean_diff=md, se_nb=se, hw95=hw, verdict=verdict, ratio=float(np.mean(a) / np.mean(b)))


def fold_values(D3, stat):
    """(E, K, R) per-draw MSE -> (E, K) fold values: mean, median or 10%-trimmed mean over the draws."""
    if stat == 'mean':
        return np.nanmean(D3, axis=2)
    if stat == 'median':
        return np.nanmedian(D3, axis=2)
    return np.apply_along_axis(c2.tmean, 2, D3)


def nb_mean_se(v, n_test, n_train):
    """Mean over folds and its Nadeau-Bengio corrected SE."""
    k = len(v)
    return [float(np.mean(v)), float(np.std(v, ddof=1) * math.sqrt(1.0 / k + float(np.mean(n_test) / np.mean(n_train))))]


def summarize():
    per = []
    for nm in NAMES:
        f = ds_path(nm)
        if not os.path.exists(f):
            continue
        d = dict(np.load(f))
        if str(d['cfg_hash']) != chash(nm):
            print(f'skipping stale {f}')
            continue
        nt, ntr = d['n_test'], d['n_train']
        FV = {(a, st_): fold_values(d[f'draws_{a}'], st_) for a in ARMS for st_ in ('mean', 'median', 'tmean')}
        rec = dict(dataset=nm, n=int(d['n']), d=int(d['d']), np_mse=nb_mean_se(d['np_mse'], nt, ntr),
                   failures=int(d['n_fail']), fail_types=str(d['fail_types']), eps={})
        for e, eps in enumerate(c2.EPS):
            E_ = {}
            for a in ARMS:
                E_[a] = dict(mse=nb_mean_se(FV[(a, 'mean')][e], nt, ntr),
                             ratio_np=float(FV[(a, 'mean')][e].mean() / d['np_mse'].mean()),
                             ratio_np_median=float(FV[(a, 'median')][e].mean() / d['np_mse'].mean()),
                             ratio_np_tmean=float(FV[(a, 'tmean')][e].mean() / d['np_mse'].mean()),
                             refused=(float(np.nanmean(d[f'{a}_refused'][e])) if np.isfinite(d[f'{a}_refused'][e]).any() else None),
                             ridge_on=float(np.nanmean(d[f'{a}_ridge_on'][e])), lam_median=float(np.nanmedian(d[f'{a}_lam'][e])))
            for ref in ('I', 'P'):
                for st_ in ('mean', 'tmean'):
                    E_[f'vs_{ref}_{st_}'] = {a: paired_nb(FV[(a, st_)][e], FV[(ref, st_)][e], nt, ntr)
                                             for a in ARMS if a != ref}
            rec['eps'][str(eps)] = E_
        per.append(rec)
    agg = {}
    for eps in c2.EPS:
        k = str(eps)
        A = {}
        for ref in ('I', 'P'):
            for st_ in ('mean', 'tmean'):
                for a in ARMS:
                    if a == ref:
                        continue
                    cmp_ = [r['eps'][k][f'vs_{ref}_{st_}'][a] for r in per]
                    A[f'{a}_vs_{ref}_{st_}'] = dict(lower=sum(c['verdict'] == 'lower' for c in cmp_),
                                                    higher=sum(c['verdict'] == 'higher' for c in cmp_),
                                                    median_gap=float(np.median([c['ratio'] - 1 for c in cmp_])),
                                                    datasets=len(cmp_))
        for st_ in ('', '_median', '_tmean'):
            A['median_ratio_np' + st_] = {a: float(np.median([r['eps'][k][a]['ratio_np' + st_] for r in per])) for a in ARMS}
        agg[k] = A
    out = dict(design=__doc__.split('\n\n')[1:3], delta=DELTA_B, eps=c2.EPS, folds=K, draws=R, arms=ARMS,
               test='Nadeau-Bengio corrected resampled paired t-test over folds (variance factor 1/K + n_test/n_train)',
               per_dataset=per, aggregate=agg, total_failures=sum(r['failures'] for r in per))
    c2.save_json(out, OUT)
    print('wrote', OUT)
    for k, A in agg.items():
        print(f'eps={k}: median ratio to non-private (mean over draws) '
              + ', '.join(f"{a} {v:.3f}" for a, v in A['median_ratio_np'].items()))
        print('        (trimmed) ' + ', '.join(f"{a} {v:.3f}" for a, v in A['median_ratio_np_tmean'].items()))
        for key in ('SSP1_I_vs_I', 'SSP1_P_vs_P', 'XuFM_vs_I', 'XuFM_adj_vs_I', 'XuFM_adj_vs_P', 'AdaSSP_vs_I',
                    'AdaSSP_vs_P', 'P_vs_I'):
            v = A[key + '_mean']
            w = A[key + '_tmean']
            print(f"   {key}: lower {v['lower']} / higher {v['higher']} of {v['datasets']}, median gap {v['median_gap']:+.3f}"
                  f"  [trimmed: {w['lower']}/{w['higher']}, {w['median_gap']:+.3f}]")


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

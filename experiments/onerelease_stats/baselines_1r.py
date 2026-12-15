"""Task B (PLAN.md): accuracy of the ONE-RELEASE protocol against the baselines on Wang's 29 datasets.

Design as experiments/v2_stats/baselines_real.py (whose per-draw results were not kept), with its seed TAGS on the
counted base seed common1.NEW_BASE_SEED; with ONEREL_SEEDS=v2 the v2 base seed, under which SSP1_*, XuFM*, AdaSSP
and the non-private fit reproduce reports/v2_stats/baselines_real.json exactly (a code check; repro_* files): 10-fold cross-validation on the earlier folds, 10% public reference rows
per fold, every other training row matched, per-party block normalization (B_R^2 = 2 with R's intercept, B_O = 1, B_y
from the reference rows), delta = 1e-6 (Wang's evaluation), eps in {0.5, 1, 2, 4, 8}, 50 noise draws per fold, test MSE
on the held-out fold on Wang's common y scale.  Arms:

  SSP1_I, SSP1_P   the one-release protocol (common1.release_1r + rule_1r), rule I / rule P on the SAME release;
  Full1_I, Full1_P full-record SSP in one release (common1.fullrecord_1r: A noised too, whole-record replace-one);
  XuFM, XuFM_trim, XuFM_adj   Xu-Yuan-Wu functional mechanism (pure eps-DP; common2.xu_fm_estimate);
  AdaSSP           idealized AdaSSP on the protocol's design and accountant (common2.adassp_ideal_estimate);
  np               non-private (Z'Z + I)^-1 Z'y on the same rows.

Per-draw test MSEs are stored (experiments/_work/onerelease_stats/baselines/<dataset>.npz).  Comparisons are paired
over the 10 folds with the Nadeau-Bengio corrected resampled t-test, with the one-release protocol as the REFERENCE
(SSP1_I and SSP1_P in turn), on fold means and on fold 10%-trimmed means.

    python experiments/onerelease_stats/baselines_1r.py run [--workers 3]
    python experiments/onerelease_stats/baselines_1r.py summarize
With ONEREL_STUDY=rescale the same script runs the rescale study (reports/onerelease_rescale/PREREGISTRATION.md): the
response is rescaled by the public a = vfr/dp.py y_scale of the bounds (common1.RESCALE), its own report and work
directories and seeds (common1); unset, the closed study is unchanged.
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
from common1 import c2, cs, ev  # noqa: E402

import baselines_real as br  # noqa: E402  (experiments/v2_stats: paired_nb, fold_values, nb_mean_se; unchanged)
import real_data as rdm  # noqa: E402
import datasets as WD  # noqa: E402

NAMES = list(WD.PUBLISHED_ORDER)
K = rdm.K
R = 50
DELTA_B = 1e-6
ARMS = ['SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP']
# the rescale study (common1.STUDY = 'rescale') adds the closed study's one-release arms WITHOUT the rescaling, on the
# same seeds: they reproduce reports/onerelease_stats/baselines_1r.json and give the paired old-vs-new comparison
OLD_ARMS = ['SSP1old_I', 'SSP1old_P', 'Full1old_I', 'Full1old_P'] if c1.STUDY == 'rescale' else []
ARMS = ARMS + OLD_ARMS
REFS = ['SSP1_I', 'SSP1_P']
WORKDIR = c1.work_dir('baselines')
OUT = c1.report_path('baselines_1r.json')
assert not c1.STREAM, 'the baselines have no recheck streams'
V2_JSON = os.path.join(c1.ROOT, 'reports', 'v2_stats', 'baselines_real.json')


def ds_path(name):
    return os.path.join(WORKDIR, f'{name}.npz')


def chash(name, R_):
    return c1.cfg_hash(dict(task='baselines_1r', name=name, R=R_, K=K, delta=DELTA_B, eps=c1.EPS, arms=ARMS,
                            seed=[c1.B_BASE_SEED, 9, NAMES.index(name)]), os.path.abspath(__file__))


def run_dataset(name, R_=R):
    t0 = time.time()
    D = rdm.Data(name)
    E = len(c1.EPS)
    st = c1.settings()
    draws = {a: np.full((E, K, R_), np.nan) for a in ARMS}            # per-draw test MSE (Wang's y scale)
    extra = {f'{a}_{x}': np.full((E, K), np.nan) for a in ARMS for x in ('refused', 'ridge_on', 'lam')}
    sig = {x: np.full((E, K), np.nan) for x in ('sigma_o', 'sigma_full_o', 'y_scale', 'joint', 'n_rel_one',
                                                 'cal_plain', 'one_refused_table_kappa')}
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
        ay = c1.y_scale(bounds)                  # 1 unless the rescale study rescales y in this fold
        dA = D.dR + 1
        Gs, cv, yys = np.broadcast_to(G, (R_,) + G.shape).copy(), np.broadcast_to(c, (R_, len(c))).copy(), np.full(R_, yy)
        for e, eps in enumerate(c1.EPS):
            # cal0: Calibrate at B_y (the baselines' accountant, and the closed study's release); cal: at a B_y
            cal0 = cs.calibrate(eps, *bounds, D.dR, D.dO, st['I']['f1'], delta=DELTA_B, n_bar_O=c2.n_bar_O_for(D.n))
            cal = cal0 if ay == 1.0 else cs.calibrate(eps, bounds[0], bounds[1], ay * bounds[2], D.dR, D.dO,
                                                      st['I']['f1'], delta=DELTA_B, n_bar_O=c2.n_bar_O_for(D.n))
            sig['y_scale'][e, f], sig['joint'][e, f] = ay, float(cal['joint'])
            one = c1.one_release_check(eps, bounds, D.dR, D.dO, DELTA_B, c2.n_bar_O_for(D.n))
            sig['n_rel_one'][e, f] = one['n_rel'] or np.nan
            sig['one_refused_table_kappa'][e, f] = float(one['refused_table_kappa'] is not None)
            sig['cal_plain'][e, f] = float(cal['source'] != 'dp.calibrate')   # Calibrate refused: calibrate_plain
            key = [c1.B_BASE_SEED, 9, NAMES.index(name), f, e]
            res = {}
            for tag, a_, cal_ in (('', ay, cal),) + ((('old', 1.0, cal0),) if OLD_ARMS else ()):
                try:
                    rel = c1.release_1r(Gs, cv, yys, dA, cal_, st['I']['f1'], np.random.default_rng(key + [2]), a=a_)
                    if not tag:
                        sig['sigma_o'][e, f] = rel['sig']['sigma']
                    for s_ in c1.RULES:
                        res[f'SSP1{tag}_' + s_] = c1.rule_1r(rel, dA, st[s_])
                except Exception as exc:
                    fails.add(exc)
            jobs = {}
            for s_ in c1.RULES:
                jobs['Full1_' + s_] = lambda s_=s_: c1.fullrecord_1r(Gs, cv, dA, eps, bounds, D.dR, D.dO, st[s_], DELTA_B,
                                                                    np.random.default_rng(key + [5]), a=ay)
                if OLD_ARMS:
                    jobs['Full1old_' + s_] = lambda s_=s_: c1.fullrecord_1r(Gs, cv, dA, eps, bounds, D.dR, D.dO, st[s_],
                                                                           DELTA_B, np.random.default_rng(key + [5]))
            for nm, var in c2.FM_VARIANTS.items():
                jobs[nm] = lambda var=var: c2.xu_fm_estimate(Gs, cv, eps, bounds, D.dR, D.dO,
                                                             np.random.default_rng(key + [3]), variant=var)
            jobs['AdaSSP'] = lambda: c2.adassp_ideal_estimate(Gs, cv, dA, cal0, bounds, DELTA_B, np.random.default_rng(key + [4]))
            for a in ARMS:
                try:
                    r_ = res[a] if a in res else jobs[a]()
                    draws[a][e, f] = ev.test_mse(Zt, yt, r_['theta']) * unit
                    if 'refused' in r_:
                        extra[f'{a}_refused'][e, f] = float(np.mean(r_['refused']))
                    lam = r_['s1']['lam'] if 's1' in r_ else np.broadcast_to(np.asarray(r_['lam'], float), (R_,))
                    extra[f'{a}_ridge_on'][e, f] = float(np.mean(lam > 0))
                    extra[f'{a}_lam'][e, f] = float(np.median(lam))
                    if a == 'Full1_I':
                        sig['sigma_full_o'][e, f] = r_['sigma']
                except Exception as exc:              # one (fold, eps, arm) never loses the dataset
                    fails.add(exc)
    c2.save_cell(ds_path(name), chash(name, R_), np_mse=np_mse, n=D.n, d=D.d, dR=D.dR, dO=D.dO, n_test=n_test,
                 n_train=n_train, R=R_, **fails.arrays(), **{f'draws_{a}': v for a, v in draws.items()}, **extra, **sig)
    return f'{name}: {time.time() - t0:.0f}s, failures {fails.n}'


def _job(args):
    try:
        return run_dataset(*args)
    except Exception as exc:
        import traceback
        return f'FAILED {args}: {exc!r}\n{traceback.format_exc()}'


def cmd_run(a):
    c1.banner(__file__, 'run')
    c1.precheck_radii(c1.real_dims().values())
    names = [n for n in (a.datasets or NAMES) if a.force or not c2.cell_ok(ds_path(n), chash(n, a.draws))]
    names.sort(key=lambda n: n != 'gas')
    jobs = [(n, a.draws) for n in names]
    print(f'{len(jobs)} datasets', flush=True)
    c1.run_jobs(_job, jobs, a.workers)
    print(f'[{c1.stamp()}] done', flush=True)


def summarize():
    v2 = {}
    if c1.SEEDS == 'v2':                           # code check only
        v2 = {r['dataset']: r for r in c2.load_json(V2_JSON)['per_dataset']}
    per, repro, missing, stale = [], [], [], []
    for nm in NAMES:
        f = ds_path(nm)
        if not os.path.exists(f):
            missing.append(nm)
            continue
        d = dict(np.load(f))
        R_ = int(d['R'])
        if str(d['cfg_hash']) != chash(nm, R_):
            stale.append(nm)
            continue
        nt, ntr = d['n_test'], d['n_train']
        FV = {(a, st_): br.fold_values(d[f'draws_{a}'], st_) for a in ARMS for st_ in ('mean', 'median', 'tmean')}
        rec = dict(dataset=nm, n=int(d['n']), d=int(d['d']), draws=R_, np_mse=br.nb_mean_se(d['np_mse'], nt, ntr),
                   failures=int(d['n_fail']), fail_types=str(d['fail_types']), eps={})
        if nm in v2:
            repro.append(dict(dataset=nm, eps=None, arm='np', new=rec['np_mse'][0], old=v2[nm]['np_mse'][0],
                              rel=abs(rec['np_mse'][0] / v2[nm]['np_mse'][0] - 1)))
        for e, eps in enumerate(c1.EPS):
            E_ = dict(sigma_o=float(np.nanmean(d['sigma_o'][e])), sigma_full_o=float(np.nanmean(d['sigma_full_o'][e])))
            if 'y_scale' in d:                     # the rescaling of y per fold, and the one-release Calibrate's n_rel
                E_.update(y_scale=[float(np.min(d['y_scale'][e])), float(np.max(d['y_scale'][e]))],
                          folds_rescaled=int(np.sum(d['y_scale'][e] < 1.0)), joint_all=bool(np.all(d['joint'][e] == 1.0)),
                          n_rel_one=sorted({str(v) for v in d['n_rel_one'][e]}),
                          folds_cal_plain=int(np.nansum(d['cal_plain'][e])),
                          folds_one_refused_table_kappa=int(np.nansum(d['one_refused_table_kappa'][e])))
            for a in ARMS:
                E_[a] = dict(mse=br.nb_mean_se(FV[(a, 'mean')][e], nt, ntr),
                             ratio_np=float(FV[(a, 'mean')][e].mean() / d['np_mse'].mean()),
                             ratio_np_median=float(FV[(a, 'median')][e].mean() / d['np_mse'].mean()),
                             ratio_np_tmean=float(FV[(a, 'tmean')][e].mean() / d['np_mse'].mean()),
                             refused=(float(np.nanmean(d[f'{a}_refused'][e])) if np.isfinite(d[f'{a}_refused'][e]).any() else None),
                             ridge_on=float(np.nanmean(d[f'{a}_ridge_on'][e])), lam_median=float(np.nanmedian(d[f'{a}_lam'][e])))
            for ref in REFS:
                for st_ in ('mean', 'tmean'):
                    E_[f'vs_{ref}_{st_}'] = {a: br.paired_nb(FV[(a, st_)][e], FV[(ref, st_)][e], nt, ntr)
                                             for a in ARMS if a != ref}
            rec['eps'][str(eps)] = E_
            if nm in v2 and R_ == R:
                for a in ('SSP1_I', 'SSP1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP'):
                    x, y = E_[a]['mse'][0], v2[nm]['eps'][str(eps)][a]['mse'][0]
                    repro.append(dict(dataset=nm, eps=eps, arm=a, new=x, old=y, rel=abs(x / y - 1)))
        per.append(rec)
    agg = {}
    for eps in c1.EPS:
        k = str(eps)
        A = {}
        for ref in REFS:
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
        A['refused_max'] = {a: max([r['eps'][k][a]['refused'] or 0.0 for r in per])
                            for a in ['SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P'] + OLD_ARMS}
        agg[k] = A
    out = dict(design=__doc__.split('\n\n')[1:3], delta=DELTA_B, eps=c1.EPS, folds=K, draws=R, arms=ARMS, refs=REFS,
               test='Nadeau-Bengio corrected resampled paired t-test over folds (variance factor 1/K + n_test/n_train)',
               seeds=c1.SEEDS, base_seed=c1.BASE_SEED, b_base_seed=c1.B_BASE_SEED, study=c1.STUDY, rescale=c1.RESCALE,
               missing=missing, stale=stale,
               complete=not missing and not stale and all(r['draws'] == R for r in per),
               per_dataset=per, aggregate=agg, total_failures=sum(r['failures'] for r in per),
               total_refused=sum(int(round((r['eps'][str(e)][a]['refused'] or 0.0) * K * r['draws']))
                                 for r in per for e in c1.EPS for a in ['SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P'] + OLD_ARMS))
    if c1.SEEDS == 'v2':
        out['reproduction_vs_v2'] = dict(compared=len(repro), max_rel=max([r['rel'] for r in repro], default=None),
                                         rows=repro)
    c1.save_json(out, OUT)
    print('wrote', OUT)
    for k, A in agg.items():
        print(f'eps={k}: median ratio to non-private (mean over draws) '
              + ', '.join(f"{a} {v:.3f}" for a, v in A['median_ratio_np'].items()))
        print('        (trimmed) ' + ', '.join(f"{a} {v:.3f}" for a, v in A['median_ratio_np_tmean'].items()))
        print(f"        refused (max over datasets): {A['refused_max']}")
        for ref in REFS:
            for a in ARMS:
                if a == ref:
                    continue
                v, w = A[f'{a}_vs_{ref}_mean'], A[f'{a}_vs_{ref}_tmean']
                print(f"   {a} vs {ref}: lower {v['lower']} / higher {v['higher']} of {v['datasets']}, "
                      f"median gap {v['median_gap']:+.3f}  [trimmed: {w['lower']}/{w['higher']}, {w['median_gap']:+.3f}]")
    if c1.SEEDS == 'v2':
        print(f"code check, reproduction vs v2_stats: {len(repro)} values, max rel diff {out['reproduction_vs_v2']['max_rel']}")
    print(f"failures {out['total_failures']}, refused {out['total_refused']}")
    if not out['complete']:
        print(f'INCOMPLETE: missing {missing} stale {stale}')
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--datasets', nargs='+')
    r.add_argument('--draws', type=int, default=R)
    r.add_argument('--workers', type=int, default=3)
    r.add_argument('--force', action='store_true')
    sub.add_parser('summarize')
    a = ap.parse_args()
    if a.cmd == 'run':
        cmd_run(a)
    elif not summarize()['complete']:
        sys.exit(2)


if __name__ == '__main__':
    main()

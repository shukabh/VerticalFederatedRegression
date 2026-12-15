"""Summarizer of the rescale study (reports/onerelease_rescale/PREREGISTRATION.md): results.json and key_numbers.md.

Reads the study's own summaries, written by the closed study's scripts run with ONEREL_STUDY=rescale
(experiments/onerelease_stats/{real_coverage_1r,baselines_1r}.py), and the closed study's summaries
(reports/onerelease_stats), and reports, pass or fail:

  * integrity: completeness, refusals, failures, n_rel = 1 in every release (the implementation's one-release
    Calibrate at the cell's bounds, and the y'y-free release the simulation uses), the rescaling of every cell, and
    in task B the exact reproduction of the closed study's baselines and of its one-release arms without rescaling;
  * task R: Wald coverage (rules I and P), bands, rechecks, bias-aware coverage, per cell and per dataset, with the
    closed study's value of the same cell next to it (descriptive: different cohorts and noise);
  * task B: median ratios to the non-private fit over all 29 datasets, the Nadeau-Bengio comparisons with the
    rescaled one release as the reference, and the paired old-vs-new comparison (same seeds, same standard normals).

    python experiments/onerelease_rescale/report_rs.py            # counted files
    ONEREL_SMOKE=1 python experiments/onerelease_rescale/report_rs.py   # smoke files (smoke_results.json, ...)
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
NEW = os.path.join(ROOT, 'reports', 'onerelease_rescale')
OLD = os.path.join(ROOT, 'reports', 'onerelease_stats')
SMOKE = os.environ.get('ONEREL_SMOKE') == '1'
PRE = 'smoke_' if SMOKE else ''
TARGET = 0.955
RULES = ('I', 'P')
EPS = [0.5, 1.0, 2.0, 4.0, 8.0]
# arms of the closed study that the rescale study must reproduce exactly (same seeds): new name -> closed name
REPRO_ARMS = {'XuFM': 'XuFM', 'XuFM_trim': 'XuFM_trim', 'XuFM_adj': 'XuFM_adj', 'AdaSSP': 'AdaSSP',
              'SSP1old_I': 'SSP1_I', 'SSP1old_P': 'SSP1_P', 'Full1old_I': 'Full1_I', 'Full1old_P': 'Full1_P'}


def load(path):
    with open(path) as fh:
        return json.load(fh)


def rel(x, y):
    if x is None or y is None:
        return None
    if x == y:
        return 0.0
    return abs(x - y) / max(abs(x), abs(y))


def f4(x):
    return 'n/a' if x is None or (isinstance(x, float) and not math.isfinite(x)) else f'{x:.4f}'


def f3(x):
    return 'n/a' if x is None or (isinstance(x, float) and not math.isfinite(x)) else f'{x:.3f}'


# ------------------------------------------------------------------------------------------- task R
def task_R():
    path = os.path.join(NEW, PRE + 'real_coverage_1r.json')
    if not os.path.exists(path):
        return dict(present=False, path=os.path.relpath(path, ROOT))
    d = load(path)
    old = {(c['dataset'], c['eps'], c['rule']): c for c in load(os.path.join(OLD, 'real_coverage_1r.json'))['cells']}
    cells, per_ds = [], {}
    for c in d['cells']:
        o = old.get((c['dataset'], c['eps'], c['rule']))
        one = c.get('one_release') or {}
        row = dict(dataset=c['dataset'], eps=c['eps'], rule=c['rule'], N=c['N'], p=c['p'], y_scale=c.get('y_scale'),
                   n_rel_one_release=one.get('n_rel'), joint=c['joint'], cal_source=c.get('cal_source'),
                   one_release_refused_table_kappa=one.get('refused_table_kappa') is not None, refused=c['refused_count'], failed=c['failed'],
                   sigma_o=c['sigma_o'], sigma_o_old=o['sigma_o'] if o else None,
                   sigma_ratio=(c['sigma_o'] / o['sigma_o']) if o else None, joint_old=o['joint'] if o else None,
                   wald=c['wald'].get('coverage'), wald_se=c['wald'].get('se'), z=c['wald'].get('z'),
                   outside95=c['wald'].get('outside95'), band95=c['wald'].get('band95'),
                   wald_old=o['wald'].get('coverage') if o else None, wald_old_se=o['wald'].get('se') if o else None,
                   ridge_on=c['ridge_on'][0], ridge_on_old=o['ridge_on'][0] if o else None,
                   lam_median=c['lam_median'], lam_median_old=o['lam_median'] if o else None,
                   half_theta_median=c.get('half_theta_median'),
                   half_theta_median_old=o.get('half_theta_median') if o else None,
                   slope_rmse_ratio_vs_ols=(c.get('slope_rmse_ratio_vs_ols') or [None])[0],
                   slope_rmse_ratio_vs_ols_old=((o.get('slope_rmse_ratio_vs_ols') or [None])[0]) if o else None)
        if c['rule'] == 'I':
            row.update(ba_finite_share=c['ba_finite_share'][0],
                       ba_finite_share_old=o['ba_finite_share'][0] if o else None,
                       ba_guaranteed=(c.get('ba_guaranteed') or {}).get('coverage'),
                       ba_guaranteed_old=((o.get('ba_guaranteed') or {}).get('coverage')) if o else None,
                       ba_model_finite=(c.get('ba_model_finite') or {}).get('coverage'))
        cells.append(row)
    for pd in d['per_dataset']:
        o = [x for x in load(os.path.join(OLD, 'real_coverage_1r.json'))['per_dataset']
             if x['dataset'] == pd['dataset'] and x['rule'] == pd['rule']]
        per_ds.setdefault(pd['dataset'], {})[pd['rule']] = dict(
            wald_mean=pd['wald_mean'], z=pd['z'], wald_mean_old=o[0]['wald_mean'] if o else None,
            z_old=o[0]['z'] if o else None)
    on = {r: [x['wald'] for x in cells if x['rule'] == r and x['wald'] is not None and x['ridge_on'] > 0.5]
          for r in RULES}
    off = {r: [x['wald'] for x in cells if x['rule'] == r and x['wald'] is not None and x['ridge_on'] <= 0.5]
           for r in RULES}
    integ = dict(complete=d['complete'], missing=d['missing'], stale=d['stale'],
                 refused=d['total_refused'], failed=d['total_failed_rule_replicates'],
                 rule_replicates=d['total_rule_replicates'],
                 n_rel_values=d.get('one_release_n_rel'),
                 all_n_rel_one=all(x['n_rel_one_release'] == 1 for x in cells),
                 all_joint=all(x['joint'] for x in cells),
                 all_rescaled=all((x['y_scale'] or 1.0) < 1.0 for x in cells),
                 cells_calibrate_plain=sorted({f"{x['dataset']}:{x['eps']:g}" for x in cells
                                               if x['cal_source'] not in (None, 'dp.calibrate')}),
                 cells_one_release_refused_at_table_kappa=sorted({f"{x['dataset']}:{x['eps']:g}" for x in cells
                                                                  if x['one_release_refused_table_kappa']}),
                 rescale=d.get('rescale'), base_seed=d['base_seed'])
    integ['pass'] = bool(integ['complete'] and integ['refused'] == 0 and integ['failed'] == 0
                         and integ['all_n_rel_one'] and integ['all_joint'] and integ['all_rescaled'] and integ['rescale'])
    summ = dict(n_cells=d['n_cells'], n_outside95=d['n_outside95'], n_outside95_below=d['n_outside95_below'],
                n_outside95_expected=d['n_outside95_expected'], n_outside_bonferroni=d['n_outside_bonferroni'],
                n_outside_bonferroni_below=d['n_outside_bonferroni_below'], z_bonferroni=d['z_bonferroni'],
                rechecks_needed=d.get('rechecks_needed', []), rechecks=d.get('rechecks', []))
    for r in RULES:
        for nm, v in (('ridge_on', on[r]), ('ridge_off', off[r])):
            summ[f'wald_{r}_{nm}'] = (dict(cells=len(v), min=min(v), max=max(v), mean=float(np.mean(v)))
                                      if v else dict(cells=0))
        w = [x['wald'] for x in cells if x['rule'] == r and x['wald'] is not None]
        wo = [x['wald_old'] for x in cells if x['rule'] == r and x['wald_old'] is not None]
        summ[f'wald_{r}_all'] = dict(cells=len(w), mean=float(np.mean(w)) if w else None,
                                     mean_old_same_cells=float(np.mean(wo)) if wo else None)
    sr = [x['sigma_ratio'] for x in cells if x['sigma_ratio'] is not None and x['rule'] == 'I']
    summ['sigma_ratio_new_over_old'] = dict(min=min(sr), max=max(sr)) if sr else None
    return dict(present=True, path=os.path.relpath(path, ROOT), integrity=integ, summary=summ, cells=cells,
                per_dataset=per_ds)


# ------------------------------------------------------------------------------------------- task B
def task_B():
    path = os.path.join(NEW, PRE + 'baselines_1r.json')
    if not os.path.exists(path):
        return dict(present=False, path=os.path.relpath(path, ROOT))
    d = load(path)
    oldj = load(os.path.join(OLD, 'baselines_1r.json'))
    old = {r['dataset']: r for r in oldj['per_dataset']}
    repro, unchanged, per = [], [], []
    n_rel_vals, joint_all, rescaled_cells, cal_plain, ref_tab = set(), True, 0, [], []
    for r in d['per_dataset']:
        o = old.get(r['dataset'])
        drow = dict(dataset=r['dataset'], eps={})
        if o is not None and r['draws'] == o['draws']:
            repro.append(dict(dataset=r['dataset'], eps=None, arm='np', rel=rel(r['np_mse'][0], o['np_mse'][0])))
        for k, E in r['eps'].items():
            n_rel_vals |= set(E.get('n_rel_one', ['missing']))
            joint_all &= bool(E.get('joint_all', False))
            rescaled_cells += E.get('folds_rescaled', 0)
            if E.get('folds_cal_plain'):
                cal_plain.append(f"{r['dataset']}:{float(k):g} ({E['folds_cal_plain']} folds)")
            if E.get('folds_one_refused_table_kappa'):
                ref_tab.append(f"{r['dataset']}:{float(k):g} ({E['folds_one_refused_table_kappa']} folds)")
            Eo = o['eps'][k] if o is not None else None
            if Eo is not None and r['draws'] == o['draws']:
                for new_a, old_a in REPRO_ARMS.items():
                    if new_a in E:
                        repro.append(dict(dataset=r['dataset'], eps=float(k), arm=new_a,
                                          rel=rel(E[new_a]['mse'][0], Eo[old_a]['mse'][0])))
                if E.get('folds_rescaled', 1) == 0:         # a = 1 in every fold: the new arms are the old ones
                    for a in ('SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P'):
                        unchanged.append(dict(dataset=r['dataset'], eps=float(k), arm=a,
                                              rel=rel(E[a]['mse'][0], Eo[a]['mse'][0])))
            row = dict(folds_rescaled=E.get('folds_rescaled'), y_scale=E.get('y_scale'),
                       sigma_o=E['sigma_o'], sigma_full_o=E['sigma_full_o'])
            for a in ('SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P', 'SSP1old_I', 'SSP1old_P', 'Full1old_I', 'Full1old_P',
                      'XuFM', 'XuFM_adj', 'AdaSSP'):
                if a in E:
                    row[a] = E[a]['ratio_np']
            for a in ('SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P'):
                ref = a.replace('1_', '1old_')
                if ref in E and a in E:
                    row[f'{a}_new_over_old'] = E[a]['mse'][0] / E[ref]['mse'][0]
                    cmp_ = E.get(f'vs_SSP1_{a[-1]}_mean', {}).get(ref) if a.startswith('SSP1') else None
                    if cmp_ is not None:            # old arm against the new reference: 'higher' = new is better
                        row[f'{a}_old_vs_new_verdict'] = cmp_['verdict']
            drow['eps'][k] = row
        per.append(drow)
    agg = d['aggregate']
    old_vs_new = {}
    for k in agg:
        old_vs_new[k] = {r_: agg[k].get(f'SSP1old_{r_}_vs_SSP1_{r_}_mean') for r_ in RULES}
        old_vs_new[k].update({f'{r_}_tmean': agg[k].get(f'SSP1old_{r_}_vs_SSP1_{r_}_tmean') for r_ in RULES})
    mx = max([x['rel'] for x in repro if x['rel'] is not None], default=None)
    mxu = max([x['rel'] for x in unchanged if x['rel'] is not None], default=None)
    integ = dict(complete=d['complete'], missing=d['missing'], stale=d['stale'], failures=d['total_failures'],
                 refused=d['total_refused'], n_rel_values=sorted(n_rel_vals), all_n_rel_one=n_rel_vals == {'1.0'},
                 all_joint=joint_all, folds_eps_rescaled=rescaled_cells,
                 calibrate_plain=cal_plain, one_release_refused_at_table_kappa=ref_tab,
                 calibrate_plain_note=('Calibrate at the fixed kappa table refused (no scale floods), so the '
                                       'simulation used calibrate_plain (sigma agrees to ~1e-12) and the integrity '
                                       'record used the protocol rule kappa = auto; informational, not a failure'),
                 reproduction=dict(compared=len(repro), max_rel=mx,
                                   note='XuFM*, AdaSSP, non-private and the unrescaled one-release arms against '
                                        'reports/onerelease_stats/baselines_1r.json (same seeds)'),
                 unchanged_datasets=dict(compared=len(unchanged), max_rel=mxu,
                                         datasets=sorted({x['dataset'] for x in unchanged}),
                                         note='datasets with a = 1 in every fold: the rescaled arms equal the old'),
                 b_base_seed=d.get('b_base_seed'), rescale=d.get('rescale'))
    integ['pass'] = bool(integ['complete'] and integ['failures'] == 0 and integ['refused'] == 0
                         and integ['all_n_rel_one'] and integ['all_joint'] and integ['rescale']
                         and (SMOKE or (mx == 0.0 and (mxu in (0.0, None)))))
    names = [r['dataset'] for r in d['per_dataset']]        # old medians over the same datasets as the new ones
    med = {k: dict(new=agg[k]['median_ratio_np'],
                   old={a: float(np.median([old[n]['eps'][k][a]['ratio_np'] for n in names if n in old]))
                        for a in ('SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP')})
           for k in agg}
    vs = {k: {key: v for key, v in agg[k].items() if '_vs_SSP1_' in key and 'old' not in key.split('_vs_')[0]}
          for k in agg}
    return dict(present=True, path=os.path.relpath(path, ROOT), integrity=integ, median_ratio_np=med,
                old_vs_new=old_vs_new, comparisons=vs, per_dataset=per, datasets=len(d['per_dataset']))


# ------------------------------------------------------------------------------------------- key numbers
def key_numbers(res):
    L = ['# One-release protocol with the rescaled response: key numbers', '',
         'Generated by `experiments/onerelease_rescale/report_rs.py` from the JSON files of this directory and of '
         '`reports/onerelease_stats` (the closed study, "old"). Everything is reported, pass or fail '
         '(`PREREGISTRATION.md`). ± = Monte Carlo standard error. Target 0.955 per coefficient.', '']
    R = res['R']
    L += ['## Integrity', '']
    if R['present']:
        i = R['integrity']
        L += [f"* R (`{R['path']}`): pass = {i['pass']}; complete = {i['complete']} (missing {i['missing']}, stale "
              f"{i['stale']}); refused {i['refused']}, failed {i['failed']} of {i['rule_replicates']} rule-replicates; "
              f"n_rel of the one-release Calibrate {i['n_rel_values']}; every release joint (y'y in it) "
              f"{i['all_joint']}; every cell rescaled (a < 1) {i['all_rescaled']}; base seed {i['base_seed']}.",
              f"* R: σ from calibrate_plain (Calibrate refused at the κ table): {i['cells_calibrate_plain'] or 'none'}; "
              f"one-release Calibrate refused at the table's κ: {i['cells_one_release_refused_at_table_kappa'] or 'none'}."]
    else:
        L += [f"* R: not present ({R['path']})."]
    B = res['B']
    if B['present']:
        i = B['integrity']
        L += [f"* B (`{B['path']}`): pass = {i['pass']}; complete = {i['complete']}; failures {i['failures']}, "
              f"refused {i['refused']}; n_rel of the one-release Calibrate {i['n_rel_values']} in every (dataset, "
              f"fold, eps); all releases joint {i['all_joint']}; (fold, eps) pairs rescaled {i['folds_eps_rescaled']}.",
              f"* B: Calibrate at the fixed κ table refused, so σ came from calibrate_plain: {i['calibrate_plain'] or 'none'}; "
              f"one-release Calibrate refused at the table's κ (checked at κ by the rule): "
              f"{i['one_release_refused_at_table_kappa'] or 'none'}.",
              f"* B reproduction of the closed study (same seeds; {i['reproduction']['note']}): "
              f"{i['reproduction']['compared']} values, max relative difference {i['reproduction']['max_rel']}.",
              f"* B datasets with a = 1 in every fold ({', '.join(i['unchanged_datasets']['datasets']) or 'none'}): "
              f"{i['unchanged_datasets']['compared']} values of the rescaled arms against the old, max relative "
              f"difference {i['unchanged_datasets']['max_rel']}."]
    else:
        L += [f"* B: not present ({B['path']})."]
    L += ['']
    if R['present']:
        s = R['summary']
        L += ['## R: coverage on the rescaled datasets (δ = 1e-9)', '',
              f"* Wald cells outside the 95% band: {s['n_outside95']} of {s['n_cells']} (expected "
              f"{s['n_outside95_expected']:.1f}; below {s['n_outside95_below']}); outside Bonferroni "
              f"(z = {s['z_bonferroni']:.2f}): {s['n_outside_bonferroni']} (below {s['n_outside_bonferroni_below']}).",
              f"* Rechecks needed (cells below their band): {s['rechecks_needed']}; results: {s['rechecks']}."]
        for r in RULES:
            for nm in ('ridge_on', 'ridge_off'):
                v = s[f'wald_{r}_{nm}']
                if v['cells']:
                    L += [f"* Wald {r}, {nm.replace('_', ' ')}: {v['cells']} cells, {v['min']:.4f}–{v['max']:.4f}, "
                          f"mean {v['mean']:.4f}."]
            a = s[f'wald_{r}_all']
            L += [f"* Wald {r}, all cells: mean {f4(a['mean'])} (old, same cells: {f4(a['mean_old_same_cells'])})."]
        if s['sigma_ratio_new_over_old']:
            L += [f"* σ∘ new / old over the cells: {s['sigma_ratio_new_over_old']['min']:.3f}–"
                  f"{s['sigma_ratio_new_over_old']['max']:.3f}."]
        L += ['', 'Per cell (rule I; P in `results.json`). Old = the closed study (different cohorts and noise: '
              'descriptive only).', '',
              '| dataset | eps | a | σ∘ new/old | ridge on new (old) | Wald I new | Wald I old | BA guaranteed new (old) '
              '| BA finite new (old) | slope RMSE/OLS new (old) |', '|---|---|---|---|---|---|---|---|---|---|']
        for x in R['cells']:
            if x['rule'] != 'I':
                continue
            L += [f"| {x['dataset']} | {x['eps']:g} | {f3(x['y_scale'])} | {f3(x['sigma_ratio'])} | "
                  f"{f3(x['ridge_on'])} ({f3(x['ridge_on_old'])}) | {f4(x['wald'])} ± {f4(x['wald_se'])}"
                  f"{' *' if x['outside95'] else ''} | {f4(x['wald_old'])} | {f3(x.get('ba_guaranteed'))} "
                  f"({f3(x.get('ba_guaranteed_old'))}) | {f3(x.get('ba_finite_share'))} "
                  f"({f3(x.get('ba_finite_share_old'))}) | {f3(x['slope_rmse_ratio_vs_ols'])} "
                  f"({f3(x['slope_rmse_ratio_vs_ols_old'])}) |"]
        L += ['', '\\* outside the 95% band.', '', 'Per dataset, mean Wald over ε (z against the target):', '',
              '| dataset | I new (z) | I old (z) | P new (z) | P old (z) |', '|---|---|---|---|---|']
        for nm, v in R['per_dataset'].items():
            cols = []
            for r in RULES:
                w = v.get(r, {})
                cols += [f"{f4(w.get('wald_mean'))} ({w.get('z', float('nan')):+.2f})",
                         f"{f4(w.get('wald_mean_old'))} ({(w.get('z_old') or float('nan')):+.2f})"]
            L += [f"| {nm} | " + ' | '.join(cols) + ' |']
        L += ['']
    if B['present']:
        L += ['## B: accuracy on the 29 datasets (δ = 1e-6; Nadeau–Bengio test over 10 folds)', '',
              'Median over datasets of test MSE / non-private (new = rescaled; old = the closed study):', '',
              '| eps | SSP1_I new (old) | SSP1_P new (old) | Full1_I new (old) | Full1_P new (old) | XuFM | XuFM_adj '
              '| AdaSSP |', '|---|---|---|---|---|---|---|---|']
        for k, m in B['median_ratio_np'].items():
            n, o = m['new'], m['old'] or {}
            L += [f"| {float(k):g} | " + ' | '.join(f"{n[a]:.3f} ({o.get(a, float('nan')):.3f})"
                                                     for a in ('SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P'))
                  + f" | {n['XuFM']:.3f} | {n['XuFM_adj']:.3f} | {n['AdaSSP']:.3f} |"]
        L += ['', 'Old against new one release, paired (same seeds; NB test on fold means; "higher" = the old arm '
              'has the higher MSE, i.e. the rescaled one is better):', '',
              '| eps | I: lower / higher, median gap of old | P: lower / higher, median gap of old |', '|---|---|---|']
        for k, v in B['old_vs_new'].items():
            L += [f"| {float(k):g} | " + ' | '.join(
                (f"{v[r]['lower']} / {v[r]['higher']}, {v[r]['median_gap']:+.4f}" if v.get(r) else 'n/a')
                for r in RULES) + ' |']
        L += ['', 'Against the rescaled one release (datasets lower / higher, median gap):', '',
              '| eps | arm | vs SSP1_I | vs SSP1_P |', '|---|---|---|---|']
        for k, v in B['comparisons'].items():
            for a in ('SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP'):
                cI, cP = v.get(f'{a}_vs_SSP1_I_mean'), v.get(f'{a}_vs_SSP1_P_mean')
                fmt = lambda c: f"{c['lower']} / {c['higher']}, {c['median_gap']:+.4f}" if c else '—'
                L += [f"| {float(k):g} | {a} | {fmt(cI)} | {fmt(cP)} |"]
        L += ['', 'Per dataset, MSE ratio new / old of the one release (rule P), and the folds rescaled:', '',
              '| dataset | ' + ' | '.join(f'ε={e:g}' for e in EPS) + ' |', '|---|' + '---|' * len(EPS)]
        for r in B['per_dataset']:
            cols = []
            for e in EPS:
                x = r['eps'].get(str(e), {})
                cols.append(f"{f4(x.get('SSP1_P_new_over_old'))} ({x.get('folds_rescaled')})")
            L += [f"| {r['dataset']} | " + ' | '.join(cols) + ' |']
    return '\n'.join(L) + '\n'


def main():
    res = dict(smoke=SMOKE, R=task_R(), B=task_B())
    res['integrity_pass'] = all(res[t]['integrity']['pass'] for t in ('R', 'B') if res[t]['present'])
    out = os.path.join(NEW, PRE + 'results.json')
    tmp = out + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    os.replace(tmp, out)
    kn = os.path.join(NEW, PRE + 'key_numbers.md')
    with open(kn, 'w') as fh:
        fh.write(key_numbers(res))
    print('wrote', out, kn)
    for t in ('R', 'B'):
        if res[t]['present']:
            print(t, 'integrity', json.dumps(res[t]['integrity'], default=float))
    print('integrity pass:', res['integrity_pass'])
    sys.exit(0 if res['integrity_pass'] else 2)


if __name__ == '__main__':
    main()

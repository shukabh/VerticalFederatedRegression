"""key_numbers.md for reports/onerelease_stats from synthetic_1r.json, real_coverage_1r.json and baselines_1r.json.
Every number names its source file and JSON path (tables name the path pattern in their caption).

    python experiments/onerelease_stats/report_1r.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common1 as c1  # noqa: E402

SY, RC, BR = 'synthetic_1r.json', 'real_coverage_1r.json', 'baselines_1r.json'


def f(x, k=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return 'n/a'
    return f'{x:.{k}f}'


def cov(w, k=4):
    if not w or not w.get('releases'):
        return 'n/a'
    return f"{w['coverage']:.{k}f} ± {w['se']:.{k}f}" if np.isfinite(w.get('se', np.nan)) else f"{w['coverage']:.{k}f}"


def load(name):
    p = c1.report_path(name)
    return (c1.c2.load_json(p), os.path.basename(p)) if os.path.exists(p) else (None, os.path.basename(p))


def sec_synthetic(sy, fn):
    L = [f'## S: synthetic population (`{fn}`)', '',
         f"Status: complete = {sy['complete']}; missing {sy['missing']}; stale {sy['stale']} "
         f"(`complete`, `missing`, `stale`). Seeds: base {sy['base_seed']} (`base_seed`).", '',
         f"* Refusals: estimator {sy['total_refused_estimate']} (`total_refused_estimate`), inference "
         f"{sy['total_refused_inference']} (`total_refused_inference`). Failed inferences "
         f"{sy['total_failed_inferences']} of {sy['total_inferences']} (`total_failed_inferences`, `total_inferences`).",
         f"* Wald cells outside the 95% band: {sy['n_outside95']} of {sy['wald_cells']} (expected "
         f"{sy['n_outside95_expected']:.1f}; below {sy['n_outside95_below']}); outside Bonferroni "
         f"(z = {sy['z_bonferroni']:.2f}): {sy['n_outside_bonferroni']} (`n_outside95`, `wald_cells`, "
         f"`n_outside95_below`, `n_outside_bonferroni`; list in `wald_flags_outside95`).", '']
    for rc_ in sy.get('rechecks', []):
        L.append(f"* Recheck (n = {rc_['n']}, eps = {rc_['eps']:g}, rule {rc_['rule']}): original {f(rc_['original'])}, "
                 f"fresh {f(rc_.get('fresh'))} ± {f(rc_.get('fresh_se'))} ({rc_.get('fresh_releases')} releases), "
                 f"z_fresh {f(rc_.get('z_fresh'), 2)}, shortfall {rc_.get('shortfall')} (`rechecks[]`).")
    L += ['', '### Coverage (rule I primary; P diagnostic)', '',
          'Path per row: `cells[n, eps].arms.SSP1_I|SSP1_P.{ridge_on[0], wald, wald_ridge_off, ba_finite_share[0], '
          'ba_g_clip, ba_m_clip}`; Wald = coverage of theta_lambda-hat ± release-clustered MC SE.', '',
          '| n | eps | ridge on (I) | Wald I | Wald I, ridge off | ridge on (P) | Wald P | BA finite (I) | BA guaranteed, clipped beta | BA working model, clipped beta |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for c in sy['cells']:
        I, P = c['arms']['SSP1_I'], c['arms']['SSP1_P']
        L.append(f"| {c['n']:,} | {c['eps']:g} | {f(I['ridge_on'][0], 3)} | {cov(I['wald'])} | {cov(I['wald_ridge_off'])} | "
                 f"{f(P['ridge_on'][0], 3)} | {cov(P['wald'])} | {f(I['ba_finite_share'][0], 3)} | {cov(I['ba_g_clip'])} | "
                 f"{cov(I['ba_m_clip'])} |")
    arms = ['SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P', 'XuFM', 'XuFM_adj', 'XuFM_trim', 'AdaSSP']
    L += ['', '### Accuracy: slope RMSE / OLS and prediction MSE / OLS', '',
          'Path: `cells[n, eps].arms.<arm>.slope_rmse_ratio_vs_ols[0]` / `pred_mse_ratio_vs_ols[0]` (means, delta-method '
          'SE in [1]; medians in `pred_mse_robust`).', '',
          '| n | eps | ' + ' | '.join(arms) + ' |', '|---|---|' + '---|' * len(arms)]
    for c in sy['cells']:
        A = c['arms']
        L.append(f"| {c['n']:,} | {c['eps']:g} | " + ' | '.join(
            f"{A[a]['slope_rmse_ratio_vs_ols'][0]:.2f} / {A[a]['pred_mse_ratio_vs_ols'][0]:.3f}" for a in arms) + ' |')
    L += ['', f"Switch-off point gamma_o / ell (`cells[].n_off_o_I`, `n_off_o_P`): " + ', '.join(
        f"eps {c['eps']:g}: I {c['n_off_o_I']:,.0f}, P {c['n_off_o_P']:,.0f}" for c in sy['cells'] if c['n'] == sy['cells'][0]['n']), '']
    return L


def sec_real(rc, fn):
    cells = rc['cells']
    L = [f'## R: 29 real datasets (`{fn}`)', '',
         f"Status: complete = {rc['complete']}; missing {len(rc['missing'])}; stale {len(rc['stale'])}. Seeds: base "
         f"{rc['base_seed']}.", '',
         f"* Refusals {rc['total_refused']} (`total_refused`); failed rule-replicates {rc['total_failed_rule_replicates']} "
         f"of {rc['total_rule_replicates']} (`total_failed_rule_replicates`, `total_rule_replicates`); OLS linalg errors "
         f"{rc['total_ols_linalg_errors']}.",
         f"* Wald cells outside the 95% band: {rc['n_outside95']} of {rc['n_cells']} (expected "
         f"{rc['n_outside95_expected']:.1f}); below {rc['n_outside95_below']}; outside Bonferroni (z = "
         f"{rc['z_bonferroni']:.2f}) {rc['n_outside_bonferroni']}, below {rc['n_outside_bonferroni_below']} "
         f"(`n_outside95`, `n_outside95_below`, `n_outside_bonferroni`, `n_outside_bonferroni_below`).", '']
    for r in ('I', 'P'):
        for lab, sel in (('ridge on in > 50% of releases', lambda c: c['ridge_on'][0] > 0.5),
                         ('ridge off in >= 50% of releases', lambda c: c['ridge_on'][0] <= 0.5)):
            v = [c['wald']['coverage'] for c in cells if c['rule'] == r and c['wald'].get('releases') and sel(c)]
            if v:
                L.append(f"* Rule {r}, {lab}: {len(v)} cells, Wald coverage {min(v):.4f}–{max(v):.4f}, mean "
                         f"{np.mean(v):.4f} (`cells[rule={r}].wald.coverage`).")
    bg = [c['ba_guaranteed']['coverage'] for c in cells if c['rule'] == 'I' and c.get('ba_guaranteed', {}).get('releases')]
    bgf = [c['ba_guaranteed_finite']['coverage'] for c in cells
           if c['rule'] == 'I' and c.get('ba_guaranteed_finite', {}).get('releases')]
    bmf = [(c['ba_model_finite']['coverage'], c['dataset'], c['eps']) for c in cells
           if c['rule'] == 'I' and c.get('ba_model_finite', {}).get('releases')]
    if bg:
        L.append(f"* Bias-aware (I, guaranteed), identified datasets: coverage >= {min(bg):.4f} over all releases "
                 f"(`cells[rule=I].ba_guaranteed.coverage`); over finite releases {f(min(bgf) if bgf else None)}–"
                 f"{f(max(bgf) if bgf else None)} in {len(bgf)} cells (`ba_guaranteed_finite`).")
    if bmf:
        lo = min(bmf)
        L.append(f"* Bias-aware (I, working model), finite releases: {min(b[0] for b in bmf):.4f}–{max(b[0] for b in bmf):.4f}"
                 f" in {len(bmf)} cells; lowest {lo[1]} eps = {lo[2]:g} (`ba_model_finite`).")
    L.append(f"* Not identified (no beta coverage): {sorted({c['dataset'] for c in cells if 'beta_excluded_reason' in c})}.")
    for rc_ in rc.get('rechecks', []):
        L.append(f"* Recheck {rc_['cell']}: original {f(rc_.get('original'))}, fresh {f(rc_.get('fresh'))} ± "
                 f"{f(rc_.get('fresh_se'))} ({rc_.get('fresh_releases')} releases), z_fresh {f(rc_.get('z_fresh'), 2)}, "
                 f"shortfall {rc_.get('shortfall')}, pooled (descriptive) "
                 f"{f((rc_.get('pooled_descriptive') or {}).get('coverage'))} (`rechecks[]`).")
    L += ['', '### Per cell', '', 'Path: `cells[dataset, eps, rule].{ridge_on[0], wald, ba_finite_share[0], ba_guaranteed}`;'
          ' flag: outside the 95% band (`wald.outside95`).', '',
          '| dataset | N | p | eps | ridge on I | Wald I | ridge on P | Wald P | BA finite I | BA guaranteed I | 2-stage I (v2, context) |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    idx = {(c['dataset'], c['eps'], c['rule']): c for c in cells}
    for (nm, eps, r), c in idx.items():
        if r != 'I':
            continue
        P = idx.get((nm, eps, 'P'))
        fl = lambda w: (' *' if w.get('outside95') else '')
        L.append(f"| {nm} | {c['N']:,} | {c['p']} | {eps:g} | {f(c['ridge_on'][0], 2)} | {cov(c['wald'])}{fl(c['wald'])} | "
                 f"{f(P['ridge_on'][0], 2) if P else 'n/a'} | {cov(P['wald']) + fl(P['wald']) if P else 'n/a'} | "
                 f"{f(c['ba_finite_share'][0], 2)} | {cov(c.get('ba_guaranteed'), 3)} | "
                 f"{f(c.get('two_stage_I_v2', {}).get('wald'))} |")
    L.append('')
    return L


def sec_base(br, fn):
    arms = br['arms']
    L = [f'## B: accuracy on the 29 datasets (`{fn}`)', '',
         f"Status: complete = {br['complete']}; missing {br['missing']}; stale {br['stale']}; failures "
         f"{br['total_failures']}; refusals {br['total_refused']} (`total_failures`, `total_refused`).", '',
         'Median over datasets of test MSE / non-private (`aggregate[eps].median_ratio_np[arm]`; trimmed: '
         '`median_ratio_np_tmean`):', '', '| eps | ' + ' | '.join(arms) + ' |', '|---|' + '---|' * len(arms)]
    for e, A in br['aggregate'].items():
        L.append(f'| {float(e):g} | ' + ' | '.join(f"{A['median_ratio_np'][a]:.3f}" for a in arms) + ' |')
    for ref in br['refs']:
        others = [a for a in arms if a != ref]
        L += ['', f'Against {ref} (NB test, fold means): lower / higher / median gap '
              f'(`aggregate[eps].<arm>_vs_{ref}_mean`; trimmed `_tmean`):', '',
              '| eps | ' + ' | '.join(others) + ' |', '|---|' + '---|' * len(others)]
        for e, A in br['aggregate'].items():
            L.append(f'| {float(e):g} | ' + ' | '.join(
                f"{A[f'{a}_vs_{ref}_mean']['lower']} / {A[f'{a}_vs_{ref}_mean']['higher']}, "
                f"{100 * A[f'{a}_vs_{ref}_mean']['median_gap']:+.1f}%" for a in others) + ' |')
    L.append('')
    return L


def main():
    sy, fs = load(SY)
    rc, fr = load(RC)
    br, fb = load(BR)
    L = ['# One-release evidence: key numbers', '',
         'Generated by `experiments/onerelease_stats/report_1r.py` from the JSON files in this directory. ± = Monte Carlo '
         'standard error (release-clustered for coverage). Target 0.955 per coefficient.', '']
    if sy:
        L += sec_synthetic(sy, fs)
    if rc:
        L += sec_real(rc, fr)
    if br:
        L += sec_base(br, fb)
    out = c1.report_path('key_numbers.md')
    with open(out, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main()

"""Figures and key_numbers.md for reports/v2_stats from the JSON files written by real_coverage.py, synthetic.py and
baselines_real.py.  Every number in key_numbers.md names its source file and field.

    python experiments/v2_stats/report.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common2 as c2  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# categorical slots (fixed order) and an ordinal one-hue ramp for eps (validated reference palette)
CAT = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
EPS_RAMP = ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0e3d7e']
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
ARM_COLOR = {'I': CAT[0], 'P': CAT[1], 'SSP1_I': CAT[2], 'SSP1_P': CAT[3], 'XuFM': CAT[4], 'XuFM_adj': CAT[5],
             'AdaSSP': CAT[6], 'XuFM_trim': CAT[7]}
ARM_LABEL = {'I': 'protocol, setting I', 'P': 'protocol, setting P', 'SSP1_I': 'one-release SSP, I rule',
             'SSP1_P': 'one-release SSP, P rule', 'XuFM': 'Xu et al. FM, full record (floor)',
             'XuFM_trim': 'Xu et al. FM, full record (trim)', 'XuFM_adj': 'Xu et al. FM, protocol adjacency',
             'AdaSSP': 'AdaSSP (idealized)'}
RC, SY, BR = 'real_coverage.json', 'synthetic.json', 'baselines_real.json'


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def load(name):
    p = os.path.join(c2.REPORT, name)
    return c2.load_json(p) if os.path.exists(p) else None


def f(x, k=4):
    return 'n/a' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{k}f}'


# ------------------------------------------------------------------------------------------- figures
def fig_real(rc):
    names = sorted({c['dataset'] for c in rc['cells']}, key=lambda n: -[c['N'] for c in rc['cells'] if c['dataset'] == n][0])
    fig, axes = plt.subplots(1, 3, figsize=(13, 8.5), sharey=True)
    y = {n: i for i, n in enumerate(names)}
    off = np.linspace(-0.3, 0.3, len(c2.EPS))
    for k, eps in enumerate(c2.EPS):
        cc = [c for c in rc['cells'] if c['eps'] == eps and c['wald'].get('releases', 0) > 0]
        if not cc:
            continue
        yy = np.array([y[c['dataset']] for c in cc]) + off[k]
        w = np.array([c['wald']['coverage'] for c in cc]); s = np.array([c['wald']['se'] for c in cc])
        axes[0].errorbar(w, yy, xerr=1.96 * s, fmt='o', ms=4, color=EPS_RAMP[k], ecolor=EPS_RAMP[k], elinewidth=1,
                         label=f'eps = {eps:g}')
        fin = np.array([c['ba_finite_share'][0] for c in cc])
        axes[1].plot(fin, yy, 'o', ms=4, color=EPS_RAMP[k])
        bg = []
        for c in cc:
            g = c.get('ba_guaranteed_finite') or {}
            cov_, se_ = g.get('coverage'), g.get('se')
            bg.append((cov_ if cov_ is not None else np.nan,
                       se_ if (se_ is not None and np.isfinite(se_)) else 0.0))
        bg = np.array(bg, float).reshape(-1, 2)
        axes[2].errorbar(bg[:, 0], yy, xerr=1.96 * bg[:, 1], fmt='o', ms=4, color=EPS_RAMP[k], elinewidth=1)
    # band: target +- 1.96 SE under the target (median SE over cells)
    se0 = np.median([c['wald']['se_at_target'] for c in rc['cells'] if c['wald'].get('releases', 0) > 0])
    axes[0].axvline(c2.TARGET, color=INK, lw=1)
    axes[0].axvspan(c2.TARGET - 1.96 * se0, c2.TARGET + 1.96 * se0, color=GRID, alpha=0.8, lw=0)
    axes[2].axvline(c2.TARGET, color=INK, lw=1)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels([f"{n} ({[c['N'] for c in rc['cells'] if c['dataset'] == n][0]:,})" for n in names], fontsize=8)
    axes[0].set_xlabel('Wald coverage of theta_lambda (95% MC interval)', fontsize=9)
    axes[1].set_xlabel('share of releases with a finite bias-aware interval', fontsize=9)
    axes[2].set_xlabel('bias-aware coverage of beta*, finite intervals only\n(identified datasets)', fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False, loc='lower center', ncol=5)
    for ax in axes:
        style(ax)
    fig.suptitle('Setting I on the 29 real datasets: resampled cohorts of the population size (N), delta = 1e-9; '
                 'grey band: 0.955 +- 1.96 MC SE (median over cells)', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(c2.FIGDIR, 'real_coverage.png'), dpi=150)
    plt.close(fig)


def fig_small(sy):
    cells = [c for c in sy['cells'] if c['n'] in sy['small']]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for k, eps in enumerate(c2.EPS):
        cc = sorted([c for c in cells if c['eps'] == eps], key=lambda c: c['n'])
        if not cc:
            continue
        n = np.array([c['n'] for c in cc])
        for s, ls in (('I', '-'), ('P', '--')):
            r = np.array([c['arms'][s]['slope_rmse_ratio_vs_ols'] for c in cc])
            axes[0, 0].errorbar(n, r[:, 0], yerr=1.96 * r[:, 1], ls=ls, marker='o', ms=4, lw=2, color=EPS_RAMP[k],
                                label=f'eps = {eps:g}' if s == 'I' else None)
            r = np.array([c['arms'][s]['pred_mse_ratio_vs_ols'] for c in cc])
            axes[0, 1].errorbar(n, r[:, 0], yerr=1.96 * r[:, 1], ls=ls, marker='o', ms=4, lw=2, color=EPS_RAMP[k])
            on = np.array([c['arms'][s]['ridge_on'][0] for c in cc])
            axes[0, 2].plot(n, 1 - on, ls=ls, marker='o', ms=4, lw=2, color=EPS_RAMP[k])
        w = np.array([(c['arms']['I']['wald']['coverage'], c['arms']['I']['wald']['se']) for c in cc])
        axes[1, 0].errorbar(n, w[:, 0], yerr=1.96 * w[:, 1], marker='o', ms=4, lw=2, color=EPS_RAMP[k])
        w = np.array([(c['arms']['P']['wald']['coverage'], c['arms']['P']['wald']['se']) for c in cc])
        axes[1, 0].errorbar(n, w[:, 0], yerr=1.96 * w[:, 1], marker='s', ms=4, lw=1, ls='--', color=EPS_RAMP[k])
        fin = np.array([c['arms']['I']['ba_finite_share'] for c in cc])
        axes[1, 1].errorbar(n, fin[:, 0], yerr=1.96 * fin[:, 1], marker='o', ms=4, lw=2, color=EPS_RAMP[k])
        b = np.array([(c['arms']['I']['ba_g_true']['coverage'], c['arms']['I']['ba_g_true']['se']) for c in cc])
        axes[1, 2].errorbar(n, b[:, 0], yerr=1.96 * b[:, 1], marker='o', ms=4, lw=2, color=EPS_RAMP[k])
    axes[0, 0].set_yscale('log')
    axes[0, 0].set_title('slope RMSE / OLS (solid I, dashed P)', fontsize=9)
    axes[0, 1].set_title('prediction MSE / OLS (solid I, dashed P)', fontsize=9)
    axes[0, 2].set_title('share of releases with lambda = 0 (switch-off)', fontsize=9)
    axes[1, 0].set_title('Wald coverage of theta_lambda (I solid; P diagnostic dashed)', fontsize=9)
    axes[1, 1].set_title('I: share with a finite bias-aware interval', fontsize=9)
    axes[1, 2].set_title('I: bias-aware coverage of true beta (unbounded = covers)', fontsize=9)
    for ax in (axes[1, 0], axes[1, 2]):
        ax.axhline(c2.TARGET, color=INK, lw=1)
    axes[0, 0].legend(fontsize=8, frameon=False)
    for ax in axes.ravel():
        style(ax)
        ax.set_xlabel('matched records n = n_R', fontsize=8)
    fig.suptitle('Small cohorts on the synthetic population (delta = 1e-9, 1,000 cohorts per cell; bars: 95% MC intervals)',
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(c2.FIGDIR, 'small_cohorts.png'), dpi=150)
    plt.close(fig)


def fig_base_syn(sy):
    arms = ['I', 'P', 'SSP1_I', 'SSP1_P', 'XuFM', 'XuFM_adj', 'AdaSSP']
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.5), sharex=True)
    for k, eps in enumerate(c2.EPS):
        cc = sorted([c for c in sy['cells'] if c['eps'] == eps], key=lambda c: c['n'])
        if not cc:
            continue
        n = np.array([c['n'] for c in cc])
        for a in arms:
            r = np.array([c['arms'][a]['slope_se2_robust']['median_ratio'] for c in cc])
            r = np.column_stack([np.sqrt(r[:, 0]), 0.5 * r[:, 1] / np.sqrt(r[:, 0])])     # ratio of median errors
            axes[0, k].errorbar(n, r[:, 0], yerr=1.96 * r[:, 1], marker='o', ms=3, lw=1.6, color=ARM_COLOR[a],
                                label=ARM_LABEL[a])
            r = np.array([c['arms'][a]['pred_mse_robust']['median_ratio'] for c in cc])
            axes[1, k].errorbar(n, r[:, 0], yerr=1.96 * r[:, 1], marker='o', ms=3, lw=1.6, color=ARM_COLOR[a])
        axes[0, k].set_title(f'eps = {eps:g}', fontsize=9)
        for ax in axes[:, k]:
            ax.set_xscale('log'); ax.set_yscale('log'); style(ax)
        axes[1, k].set_xlabel('matched records n', fontsize=8)
    axes[0, 0].set_ylabel('median slope error / OLS', fontsize=9)
    axes[1, 0].set_ylabel('median prediction MSE / OLS', fontsize=9)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle('Baselines on the synthetic population, same cohorts and budget (delta = 1e-9; medians over cohorts; '
                 'bars: 95% bootstrap intervals; FM is pure eps-DP)',
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(c2.FIGDIR, 'baselines_synthetic.png'), dpi=150)
    plt.close(fig)


def fig_base_real(br):
    arms = ['I', 'P', 'SSP1_I', 'SSP1_P', 'XuFM', 'XuFM_adj', 'AdaSSP']
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.8), sharey=True)
    for k, eps in enumerate(c2.EPS):
        ax = axes[k]
        for j, a in enumerate(arms):
            v = np.array([r['eps'][str(eps)][a]['ratio_np_tmean'] for r in br['per_dataset']])
            ax.boxplot(np.log10(v), positions=[j], widths=0.6, patch_artist=True, showfliers=True,
                       boxprops=dict(facecolor=ARM_COLOR[a], color=ARM_COLOR[a], alpha=0.6),
                       medianprops=dict(color=INK), flierprops=dict(marker='.', ms=3, markeredgecolor=INK2),
                       whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([ARM_LABEL[a].replace(', ', '\n').replace(' (', '\n(') for a in arms], fontsize=6, rotation=0)
        ax.set_title(f'eps = {eps:g}', fontsize=9)
        style(ax)
    axes[0].set_ylabel('log10 test MSE / non-private (per dataset;\n10%-trimmed mean over draws)', fontsize=9)
    fig.suptitle('Baselines on the 29 datasets (block normalization, delta = 1e-6, 10 folds x 50 draws)', fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(c2.FIGDIR, 'baselines_real.png'), dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- key numbers
def key_numbers(rc, sy, br):
    L = ['# Key numbers (generated by experiments/v2_stats/report.py)', '',
         'Every value is followed by its Monte Carlo standard error (+- SE) where it is an MC estimate, and by its source',
         '(file in reports/v2_stats/ and JSON path).  Coverage SEs are release-clustered (coefficients of one release',
         'share its noise).', '']
    if rc:
        L += ['## Task 1: real-data coverage, setting I, 29 datasets (`real_coverage.json`)', '',
              f"Cells: {rc['n_cells']} (29 datasets x eps in {rc['eps']}); delta = {rc['delta']:g}; target {rc['target']}.",
              f"Cells outside the 95% binomial band (target +- 1.96 SE_at_target): **{rc['n_outside95']}** "
              f"(expected by chance {rc['n_outside95_expected']:.1f}; `n_outside95`); outside the Bonferroni band "
              f"(z = {rc['z_bonferroni']:.2f}): **{rc['n_outside_bonferroni']}** (`n_outside_bonferroni`).",
              f"Failed replicates: {rc['total_failed_replicates']} (`total_failed_replicates`); OLS LinAlgErrors: "
              f"{rc['total_ols_linalg_errors']} (`total_ols_linalg_errors`).",
              f"beta* not identified (excluded from beta* coverage and OLS): {', '.join(rc['not_identified'])} "
              f"(`not_identified`); badly conditioned (cond > 1e4, kept): {', '.join(rc['ill_conditioned'])} "
              f"(`ill_conditioned`); guaranteed-variance assumption violated (sandwich > B_y^2 variance): "
              f"{', '.join(rc['guaranteed_assumption_violated']) or 'none'} (`guaranteed_assumption_violated`).", '',
              '### Dataset diagnostics (`per_dataset[i].diagnostics`)', '',
              '| dataset | N | p | lambda_min/lambda_max | zero cols | identified | resid_max | B_y | share r^2 > B_y^2 | max sandwich / guaranteed var |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for r in rc['per_dataset']:
            dg = r['diagnostics']
            By = [c for c in rc['cells'] if c['dataset'] == r['dataset']][0]['bounds'][2]
            L.append(f"| {r['dataset']} | {r['N']} | {r['p']} | {dg['lmin_over_lmax']:.1e} | {dg['zero_columns'] or ''} | "
                     f"{dg['identified']} | {dg['resid_max']:.2f} | {By:.2f} | {dg['share_resid_sq_above_By2']:.4f} | "
                     f"{f(dg['sandwich_over_guaranteed_max'], 3)} |")
        L += ['', '### Cells', '',
              '| dataset | N | p | eps | ridge on | refused | failed | Wald coverage +- SE | z | BA finite share +- SE | BA cov. (guar.) all +- SE | BA cov. (guar.) finite +- SE | BA cov. (model) finite +- SE |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for c in rc['cells']:
            w = c['wald']
            if w.get('releases', 0) == 0:
                L.append(f"| {c['dataset']} | {c['N']} | {c['p']} | {c['eps']:g} | | {f(c['refused'][0], 3)} | {c['failed']} | all refused | | | | | |")
                continue
            if 'ba_guaranteed' in c:
                g, gf, mf = c['ba_guaranteed'], c['ba_guaranteed_finite'], c['ba_model_finite']
                gs = f"{f(g['coverage'])} +- {f(g['se'])}"
                gfs = f"{f(gf['coverage'])} +- {f(gf.get('se'))}" if gf.get('releases', 0) > 1 else 'none finite'
                mfs = f"{f(mf['coverage'])} +- {f(mf.get('se'))}" if mf.get('releases', 0) > 1 else 'none finite'
            else:
                gs = gfs = mfs = 'not identified'
            L.append(f"| {c['dataset']} | {c['N']} | {c['p']} | {c['eps']:g} | {f(c['ridge_on'][0], 3)} | {f(c['refused'][0], 3)} | "
                     f"{c['failed']} | {f(w['coverage'])} +- {f(w['se'])} | {w['z']:+.2f}{' **' if c.get('outside95') else ''} | "
                     f"{f(c['ba_finite_share'][0], 3)} +- {f(c['ba_finite_share'][1], 3)} | {gs} | {gfs} | {mfs} |")
        L += ['', 'Source: `real_coverage.json` `cells[i].wald.coverage/se/z`, `ridge_on[0]`, `refused[0]`, `failed`,',
              '`ba_finite_share`, `ba_guaranteed`, `ba_guaranteed_finite`, `ba_model_finite`.  ** = outside the 95% band.', '',
              '### Datasets pooled over eps (`real_coverage.json` `per_dataset`)', '',
              '| dataset | mean Wald coverage +- SE | z |', '|---|---|---|']
        for r in rc['per_dataset']:
            L.append(f"| {r['dataset']} | {f(r['wald_mean'])} +- {f(r['se'])} | {r['z']:+.2f} |")
        L.append('')
    if sy:
        L += ['## Task 2: small cohorts (`synthetic.json`, n in ' + str(sy['small']) + ', 1,000 cohorts per cell)', '',
              '| n | eps | n_off I / P | arm | slope RMSE/OLS +- SE | pred. MSE/OLS +- SE | lambda = 0 share | refused | Wald cov. +- SE | BA finite +- SE | BA cov. true beta (guar.) +- SE | BA cov. true beta, finite only +- SE | BA cov. clipped beta (model), finite +- SE |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for c in sy['cells']:
            if c['n'] not in sy['small']:
                continue
            for a in ('I', 'P', 'SSP1_I'):
                A = c['arms'][a]
                w = A.get('wald')
                ba = A.get('ba_g_true')
                baf = A.get('ba_g_true_finite')
                bmf = A.get('ba_m_clip_finite')
                L.append(f"| {c['n']} | {c['eps']:g} | {c['n_off_I']:.0f} / {c['n_off_P']:.0f} | {a} | "
                         f"{f(A['slope_rmse_ratio_vs_ols'][0], 3)} +- {f(A['slope_rmse_ratio_vs_ols'][1], 3)} | "
                         f"{f(A['pred_mse_ratio_vs_ols'][0], 3)} +- {f(A['pred_mse_ratio_vs_ols'][1], 3)} | "
                         f"{f(1 - A['ridge_on'][0], 3)} | {f(A['refused'][0], 3)} | "
                         + (f"{f(w['coverage'])} +- {f(w['se'])} | " if w else '| ')
                         + (f"{f(A['ba_finite_share'][0], 3)} +- {f(A['ba_finite_share'][1], 3)} | " if 'ba_finite_share' in A else 'n/a | ')
                         + (f"{f(ba['coverage'])} +- {f(ba['se'])} | " if ba else 'n/a | ')
                         + (f"{f(baf['coverage'])} +- {f(baf['se'])} | " if baf else 'n/a | ')
                         + (f"{f(bmf['coverage'])} +- {f(bmf['se'])} |" if bmf else 'n/a |'))
        L += ['', 'Source: `synthetic.json` `cells[i].arms.<arm>` (`slope_rmse_ratio_vs_ols`, `pred_mse_ratio_vs_ols`, `ridge_on`,',
              '`refused`, `wald`, `ba_finite_share`, `ba_g_true`, `ba_g_true_finite`, `ba_m_clip_finite`); n_off from `n_off_I`, `n_off_P`.',
              'P\'s Wald coverage is a diagnostic (P has no intervals).  SSP1_I\'s intervals ignore that its lambda depends on the',
              'same release.', '']
        BA = ('I', 'P', 'SSP1_I', 'SSP1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP')
        L += ['## Task 3: baselines on the synthetic population (`synthetic.json`, all n)', '',
              'Median prediction MSE / median OLS prediction MSE, paired bootstrap SE (`arms.<arm>.pred_mse_robust.median_ratio`):', '',
              '| n | eps | ' + ' | '.join(BA) + ' |', '|---|---|' + '---|' * len(BA)]
        for c in sy['cells']:
            L.append(f"| {c['n']} | {c['eps']:g} | " + ' | '.join(
                f"{f(c['arms'][a]['pred_mse_robust']['median_ratio'][0], 3)} +- {f(c['arms'][a]['pred_mse_robust']['median_ratio'][1], 3)}"
                for a in BA) + ' |')
        L += ['', 'Median squared slope error / median OLS squared slope error, paired bootstrap SE (`arms.<arm>.slope_se2_robust.median_ratio`):', '',
              '| n | eps | ' + ' | '.join(BA) + ' |', '|---|---|' + '---|' * len(BA)]
        for c in sy['cells']:
            L.append(f"| {c['n']} | {c['eps']:g} | " + ' | '.join(
                f"{f(c['arms'][a]['slope_se2_robust']['median_ratio'][0], 3)} +- {f(c['arms'][a]['slope_se2_robust']['median_ratio'][1], 3)}"
                for a in BA) + ' |')
        L += ['', '10%-trimmed-mean ratios (`tmean_ratio`) are in the JSON.  Means (delta-method SEs, not reliable for heavy tails):', '',
              '| n | eps | ' + ' | '.join(f'{ARM_LABEL[a]} slope RMSE/OLS' for a in ('I', 'P', 'SSP1_I', 'SSP1_P', 'XuFM', 'AdaSSP')) + ' |',
              '|---|---|' + '---|' * 6]
        for c in sy['cells']:
            L.append(f"| {c['n']} | {c['eps']:g} | " + ' | '.join(
                f"{f(c['arms'][a]['slope_rmse_ratio_vs_ols'][0], 3)} +- {f(c['arms'][a]['slope_rmse_ratio_vs_ols'][1], 3)}"
                for a in ('I', 'P', 'SSP1_I', 'SSP1_P', 'XuFM', 'AdaSSP')) + ' |')
        L += ['', '| n | eps | ' + ' | '.join(f'{ARM_LABEL[a]} pred. MSE/OLS' for a in ('I', 'P', 'SSP1_I', 'SSP1_P', 'XuFM', 'AdaSSP')) + ' |',
              '|---|---|' + '---|' * 6]
        for c in sy['cells']:
            L.append(f"| {c['n']} | {c['eps']:g} | " + ' | '.join(
                f"{f(c['arms'][a]['pred_mse_ratio_vs_ols'][0], 3)} +- {f(c['arms'][a]['pred_mse_ratio_vs_ols'][1], 3)}"
                for a in ('I', 'P', 'SSP1_I', 'SSP1_P', 'XuFM', 'AdaSSP')) + ' |')
        L += ['', 'Source: `synthetic.json` `cells[i].arms.<arm>.slope_rmse_ratio_vs_ols` / `pred_mse_ratio_vs_ols` ([value, SE]).', '']
    if br:
        L += ['## Task 3: baselines on the 29 datasets (`baselines_real.json`)', '',
              'Median over datasets of test MSE / non-private; per dataset the fold value is the mean (or 10%-trimmed mean) over',
              'the 50 draws (`aggregate.<eps>.median_ratio_np`, `median_ratio_np_tmean`):', '',
              '| eps | summary | ' + ' | '.join(ARM_LABEL[a] for a in br['arms']) + ' |', '|---|---|' + '---|' * len(br['arms'])]
        for k, A in br['aggregate'].items():
            for st_, lab in (('', 'mean'), ('_tmean', 'trimmed')):
                L.append(f'| {float(k):g} | {lab} | ' + ' | '.join(f"{A['median_ratio_np' + st_][a]:.3f}" for a in br['arms']) + ' |')
        L += ['', 'Paired verdicts over the 10 folds, Nadeau-Bengio corrected resampled t-test (datasets where the arm has',
              'significantly lower / higher test MSE than the protocol; median gap = median over datasets of the ratio of',
              'fold-averaged MSEs minus 1; `aggregate.<eps>.<arm>_vs_<I|P>_<mean|tmean>`):', '',
              '| eps | comparison | lower / higher (mean) | median gap (mean) | lower / higher (trimmed) | median gap (trimmed) |',
              '|---|---|---|---|---|---|']
        for k, A in br['aggregate'].items():
            for key in ('SSP1_I_vs_I', 'SSP1_P_vs_P', 'XuFM_vs_I', 'XuFM_vs_P', 'XuFM_adj_vs_I', 'XuFM_adj_vs_P',
                        'AdaSSP_vs_I', 'AdaSSP_vs_P', 'P_vs_I'):
                v, w = A[key + '_mean'], A[key + '_tmean']
                L.append(f"| {float(k):g} | {key} | {v['lower']} / {v['higher']} | {v['median_gap']:+.3f} | "
                         f"{w['lower']} / {w['higher']} | {w['median_gap']:+.3f} |")
        L.append(f"Failures (fold, eps, arm): {br['total_failures']} (`total_failures`).")
        L.append('')
    with open(os.path.join(c2.REPORT, 'key_numbers.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('wrote key_numbers.md')


def main():
    rc, sy, br = load(RC), load(SY), load(BR)
    if rc:
        fig_real(rc)
    if sy:
        if any(c['n'] in sy['small'] for c in sy['cells']):
            fig_small(sy)
        fig_base_syn(sy)
    if br:
        fig_base_real(br)
    key_numbers(rc, sy, br)


if __name__ == '__main__':
    main()

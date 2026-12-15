"""Figures for the one-release evidence, from synthetic_1r.json and real_coverage_1r.json (reports/onerelease_stats).
Palette and axis style are those of experiments/v2_stats/report.py (imported, not modified).

    python experiments/onerelease_stats/figures_1r.py
    ONEREL_STUDY=rescale python experiments/onerelease_stats/figures_1r.py   # real data: rescaled + closed study

With ONEREL_STUDY=rescale only the real-data figure is drawn, from real_coverage_1r_combined.json
(experiments/onerelease_rescale/paper_numbers.py: the rescaled study on the 22 datasets with a < 1, the closed study on
the other 7); the synthetic population has a = 1 and its figure is that of the closed study.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common1 as c1  # noqa: E402

import report as rp  # noqa: E402  (experiments/v2_stats/report.py: style, EPS_RAMP, INK, GRID)
plt = rp.plt

FIGDIR = os.path.join(c1.REPORT, c1.prefix() + 'figures')
os.makedirs(FIGDIR, exist_ok=True)


def fig_cohorts(sy):
    """Synthetic population, every n: accuracy, switch-off, Wald coverage (I solid, P dashed), bias-aware (I)."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for k, eps in enumerate(c1.EPS):
        cc = sorted([c for c in sy['cells'] if c['eps'] == eps], key=lambda c: c['n'])
        if not cc:
            continue
        n = np.array([c['n'] for c in cc])
        for a, ls, mk in (('SSP1_I', '-', 'o'), ('SSP1_P', '--', 's')):
            r = np.array([c['arms'][a]['slope_rmse_ratio_vs_ols'] for c in cc])
            axes[0, 0].errorbar(n, r[:, 0], yerr=1.96 * r[:, 1], ls=ls, marker=mk, ms=4, lw=2, color=rp.EPS_RAMP[k],
                                label=f'eps = {eps:g}' if a == 'SSP1_I' else None)
            r = np.array([c['arms'][a]['pred_mse_ratio_vs_ols'] for c in cc])
            axes[0, 1].errorbar(n, r[:, 0], yerr=1.96 * r[:, 1], ls=ls, marker=mk, ms=4, lw=2, color=rp.EPS_RAMP[k])
            axes[0, 2].plot(n, [1 - c['arms'][a]['ridge_on'][0] for c in cc], ls=ls, marker=mk, ms=4, lw=2,
                            color=rp.EPS_RAMP[k])
            w = np.array([(c['arms'][a]['wald']['coverage'], c['arms'][a]['wald']['se']) for c in cc])
            axes[1, 0].errorbar(n, w[:, 0], yerr=1.96 * w[:, 1], ls=ls, marker=mk, ms=4, lw=2 if a == 'SSP1_I' else 1,
                                color=rp.EPS_RAMP[k])
        fin = np.array([c['arms']['SSP1_I']['ba_finite_share'] for c in cc])
        axes[1, 1].errorbar(n, fin[:, 0], yerr=1.96 * fin[:, 1], marker='o', ms=4, lw=2, color=rp.EPS_RAMP[k])
        for key, ls in (('ba_g_clip', '-'), ('ba_m_clip', '--')):
            b = np.array([(c['arms']['SSP1_I'][key]['coverage'], c['arms']['SSP1_I'][key]['se']) for c in cc])
            axes[1, 2].errorbar(n, b[:, 0], yerr=1.96 * np.nan_to_num(b[:, 1]), marker='o', ms=4, ls=ls,
                                lw=2 if ls == '-' else 1, color=rp.EPS_RAMP[k])
    axes[0, 0].set_yscale('log')
    titles = ['slope RMSE / OLS (solid I rule, dashed P rule)', 'prediction MSE / OLS (solid I, dashed P)',
              'share of releases with lambda-hat = 0', 'Wald coverage of theta_lambda-hat (I solid; P diagnostic dashed)',
              'I: share with a finite bias-aware interval',
              'I: bias-aware coverage of clipped-population beta\n(solid guaranteed, dashed working model; unbounded = covers)']
    for ax, t in zip(axes.ravel(), titles):
        ax.set_title(t, fontsize=9)
        ax.set_xscale('log')
        rp.style(ax)
        ax.set_xlabel('matched records n = n_R', fontsize=8)
    for ax in (axes[1, 0], axes[1, 2]):
        ax.axhline(c1.TARGET, color=rp.INK, lw=1)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle('One release on the synthetic population (delta = 1e-9; bars: 95% MC intervals)', fontsize=10,
                 color=rp.INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, 'cohorts_1r.png'), dpi=150)
    plt.close(fig)


def fig_real(rc):
    """29 datasets: Wald coverage per rule (one panel each), finite share and bias-aware coverage (rule I)."""
    cells = [c for c in rc['cells'] if c['wald'].get('releases', 0) > 0]
    Ns = {c['dataset']: c['N'] for c in cells}
    names = sorted(Ns, key=lambda n: -Ns[n])
    y = {n: i for i, n in enumerate(names)}
    off = np.linspace(-0.3, 0.3, len(c1.EPS))
    fig, axes = plt.subplots(1, 4, figsize=(16, 8.5), sharey=True)
    for k, eps in enumerate(c1.EPS):
        for j, rule in enumerate(c1.RULES):
            cc = [c for c in cells if c['eps'] == eps and c['rule'] == rule]
            if not cc:
                continue
            yy = np.array([y[c['dataset']] for c in cc]) + off[k]
            w = np.array([c['wald']['coverage'] for c in cc]); s = np.array([c['wald']['se'] for c in cc])
            axes[j].errorbar(w, yy, xerr=1.96 * s, fmt='o', ms=4, color=rp.EPS_RAMP[k], elinewidth=1,
                             label=f'eps = {eps:g}' if rule == 'I' else None)
        cc = [c for c in cells if c['eps'] == eps and c['rule'] == 'I']
        yy = np.array([y[c['dataset']] for c in cc]) + off[k]
        axes[2].plot([c['ba_finite_share'][0] for c in cc], yy, 'o', ms=4, color=rp.EPS_RAMP[k])
        bg = np.array([((c.get('ba_guaranteed_finite') or {}).get('coverage', np.nan) or np.nan,
                        (c.get('ba_guaranteed_finite') or {}).get('se', 0.0) or 0.0) for c in cc], float).reshape(-1, 2)
        bg[~np.isfinite(bg[:, 1]), 1] = 0.0
        axes[3].errorbar(bg[:, 0], yy, xerr=1.96 * bg[:, 1], fmt='o', ms=4, color=rp.EPS_RAMP[k], elinewidth=1)
    se0 = np.median([c['wald']['se_at_target'] for c in cells]) if cells else 0.0
    for j in (0, 1):
        axes[j].axvline(c1.TARGET, color=rp.INK, lw=1)
        axes[j].axvspan(c1.TARGET - 1.96 * se0, c1.TARGET + 1.96 * se0, color=rp.GRID, alpha=0.8, lw=0)
    axes[3].axvline(c1.TARGET, color=rp.INK, lw=1)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels([f'{n} ({Ns[n]:,})' for n in names], fontsize=8)
    for ax, t in zip(axes, ['I rule: Wald coverage of theta_lambda-hat', 'P rule: Wald coverage (diagnostic)',
                            'I rule: share with a finite bias-aware interval',
                            'I rule: bias-aware coverage of beta*\n(guaranteed, finite intervals, identified)']):
        ax.set_xlabel(t, fontsize=9)
        rp.style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False, loc='lower center', ncol=5)
    fig.suptitle('One release on the 29 real datasets: resampled cohorts of size N, delta = 1e-9; '
                 'grey band: 0.955 +- 1.96 MC SE (median over cells)', fontsize=10, color=rp.INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(FIGDIR, 'real_coverage_1r.png'), dpi=150)
    plt.close(fig)


def main():
    inputs = ((('real_coverage_1r_combined.json', fig_real),) if c1.STUDY == 'rescale' else
              (('synthetic_1r.json', fig_cohorts), ('real_coverage_1r.json', fig_real)))
    for name, fn in inputs:
        p = c1.report_path(name)
        if os.path.exists(p):
            fn(c1.c2.load_json(p))
            print('figure from', p)


if __name__ == '__main__':
    main()

"""Two-panel figure for the PoPETs paper: coefficient error of the two-stage protocol against one-release SSP under
the same stage-1 rule, on the synthetic population (eps = 1 and 4).  Reads reports/v2_stats/synthetic.json (no new
runs); same quantity as the top row of reports/v2_stats/figures/baselines_synthetic.png.

    python experiments/v2_stats/fig_onerelease.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common2 as c2  # noqa: E402
from report import CAT, INK, INK2, load, style  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'popets', 'figures', 'one_vs_two_release.pdf')
# colour = stage-1 rule, line style = design
ARMS = [('I', CAT[0], '-', 'two-stage, I'), ('SSP1_I', CAT[0], '--', 'one release, I rule'),
        ('P', CAT[1], '-', 'two-stage, P'), ('SSP1_P', CAT[1], '--', 'one release, P rule')]


def main():
    sy = load('synthetic.json')
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.65), sharex=True)
    for ax, eps in zip(axes, (1, 4)):
        cc = sorted([c for c in sy['cells'] if c['eps'] == eps], key=lambda c: c['n'])
        n = np.array([c['n'] for c in cc])
        for a, col, ls, lab in ARMS:
            r = np.array([c['arms'][a]['slope_se2_robust']['median_ratio'] for c in cc])
            m, se = np.sqrt(r[:, 0]), 0.5 * r[:, 1] / np.sqrt(r[:, 0])   # ratio of median errors and its s.e.
            ax.errorbar(n, m, yerr=1.96 * se, color=col, ls=ls, lw=1.3 if ls == '-' else 1.1, marker='o', ms=2.2, elinewidth=0.8,
                        capsize=0, label=lab)
        ax.set_xscale('log'); ax.set_yscale('log'); style(ax)
        ax.yaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20]))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(labelsize=6.5)
        ax.set_title(f'$\\varepsilon = {eps}$', fontsize=8, color=INK)
        ax.set_xlabel('matched records $n$', fontsize=7, color=INK2)
    axes[0].set_ylabel('slope error / least squares', fontsize=7, color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.78), w_pad=0.6)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.replace('.pdf', '.png'), dpi=300)
    print(OUT, 'eps cells:', [len([c for c in sy['cells'] if c['eps'] == e]) for e in (1, 4)], c2.EPS)


if __name__ == '__main__':
    main()

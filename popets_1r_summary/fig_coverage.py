"""Figure for popets_1r_summary: Wald coverage of theta_lambda-hat, rule I, 29 real datasets x 5 eps (plaintext
simulations: reports/onerelease_rescale/real_coverage_1r_combined.json, the rescaled study's 22 datasets plus the closed study's 7 with a = 1), with the pre-registered encrypted runs
(reports/encrypted_1r/results.json: eps 2, 8; reports/encrypted_1r_lowe/results.json: eps 0.5, 1) overlaid.  Run from the repository root."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(ROOT, 'reports/onerelease_rescale/real_coverage_1r_combined.json')))
E = json.load(open(os.path.join(ROOT, 'reports/encrypted_1r/results.json')))
EL = json.load(open(os.path.join(ROOT, 'reports/encrypted_1r_lowe/results.json')))
ENC = {'I05': (0.5, EL), 'I1': (1, EL), 'I2': (2, E), 'I8': (8, E)}
BLUE, ORANGE, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
EPS = [0.5, 1, 2, 4, 8]
target = R['target']
cells = [c for c in R['cells'] if c['rule'] == 'I']
se_med = float(np.median([c['wald']['se_at_target'] for c in cells]))

plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6})
fig, ax = plt.subplots(figsize=(3.33, 0.9))
ax.axhspan(target - 1.96 * se_med, target + 1.96 * se_med, color='#efefef', lw=0, zorder=0)
ax.axhline(target, color=INK2, lw=0.8, ls='--', zorder=1)
rng = np.random.default_rng(0)
for i, e in enumerate(EPS):
    ce = [c for c in cells if abs(c['eps'] - e) < 1e-9]
    cov = np.array([c['wald']['coverage'] for c in ce])
    off = np.array([c['ridge_on'][0] < 0.5 for c in ce])  # ridge off in at least half of the releases
    x = i - 0.12 + rng.uniform(-0.13, 0.13, len(cov))
    ax.scatter(x[~off], cov[~off], s=12, color=BLUE, edgecolor='white', linewidth=0.4, zorder=3,
               label='plaintext, real' if i == 0 else None)
    ax.scatter(x[off], cov[off], s=12, facecolor='white', edgecolor=BLUE, linewidth=0.9, zorder=3,
               label='ridge off' if i == 0 else None)
for cfg, (e, src) in ENC.items():
    h = src['results'][cfg]['H1_wald_theta_lambda']
    i = EPS.index(e)
    ax.errorbar(i + 0.22, h['coverage'], yerr=1.96 * h['mc_se_clustered'], fmt='D', ms=4, color=ORANGE,
                mec='white', mew=0.5, elinewidth=1, capsize=1.5, zorder=4,
                label='encrypted (95% CI)' if cfg == 'I05' else None)
    pc = src['results'][cfg]['plain']['wald']['coverage']  # plaintext comparator of H1
    ax.plot([i + 0.32, i + 0.48], [pc, pc], color=INK, lw=1.4, zorder=4,
            label='plaintext ref.' if cfg == 'I05' else None)
ax.set_xticks(range(len(EPS)), [f'{e:g}' for e in EPS])
ax.set_xlabel(r'$\varepsilon$', labelpad=0)
ax.set_ylabel(r"coverage", labelpad=1)
ax.set_ylim(0.93, 0.98)
ax.set_yticks([0.94, 0.96, 0.98])
ax.tick_params(length=2, pad=1)
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
ax.set_xlim(-0.55, len(EPS) - 0.45)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.grid(axis='y', color='#e6e6e6', lw=0.5, zorder=0)
hl = dict(zip(*ax.get_legend_handles_labels()[::-1]))
order = ['plaintext, real', 'ridge off', 'encrypted (95% CI)', 'plaintext ref.']
ax.legend([hl[k] for k in order], order, loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, fontsize=5.5, handletextpad=0.2, handlelength=1.2,
          borderaxespad=0.1, ncol=4, columnspacing=0.7)
fig.tight_layout(pad=0.3)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures', 'coverage.pdf')
fig.savefig(out)
fig.savefig(out.replace('.pdf', '.png'), dpi=200)
print(out, 'ridge-off cells', sum(c['ridge_on'][0] < 0.5 for c in cells), 'band se', round(se_med, 4), 'min', min(c['wald']['coverage'] for c in cells),
      'max', max(c['wald']['coverage'] for c in cells))

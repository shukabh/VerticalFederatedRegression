"""Figure for popets_1r_summary: median over the 29 real datasets of test MSE / non-private, by eps, for the two
settings and two baselines (reports/onerelease_rescale/baselines_1r.json, aggregate[eps].median_ratio_np).
Run from anywhere."""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = json.load(open(os.path.join(ROOT, 'reports/onerelease_rescale/baselines_1r.json')))
agg = B['aggregate']
EPS = [0.5, 1, 2, 4, 8]
key = lambda e: next(k for k in agg if abs(float(k) - e) < 1e-9)
ARMS = [('SSP1_I', 'this protocol, setting I', '#257de0', 'o'),
        ('SSP1_P', 'this protocol, setting P', '#f47230', 's'),
        ('XuFM_adj', 'functional mech., our adjacency', '#00b894', '^'),
        ('AdaSSP', 'AdaSSP (idealized, joint Gram)', '#f2a600', 'D')]
INK, INK2 = '#191919', '#666666'
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6})
fig, ax = plt.subplots(figsize=(3.33, 0.72))
for arm, lab, col, m in ARMS:
    y = [agg[key(e)]['median_ratio_np'][arm] for e in EPS]
    ax.plot(EPS, y, color=col, lw=1.4, marker=m, ms=3.5, mec='white', mew=0.5, label=lab, zorder=3)
ax.set_xscale('log', base=2)
ax.set_xticks(EPS, [f'{e:g}' for e in EPS])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel(r'$\varepsilon$', labelpad=0)
ax.set_ylabel('rel. MSE', labelpad=2)
ax.set_yticks([1.2, 1.4, 1.6])
ax.tick_params(length=2, pad=1)
ax.grid(axis='y', color='#e6e6e6', lw=0.5, zorder=0)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=6, loc='center left', bbox_to_anchor=(1.0, 0.5), handlelength=1.6,
          borderaxespad=0.2)
fig.tight_layout(pad=0.3)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures', 'accuracy.pdf')
fig.savefig(out); fig.savefig(out.replace('.pdf', '.png'), dpi=200)
for arm, *_ in ARMS:
    print(arm, [round(agg[key(e)]['median_ratio_np'][arm], 3) for e in EPS])

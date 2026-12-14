"""Comparison table (markdown) from per_dataset.json, and hit rates of three predictors against the observed verdicts."""
import json, math, numpy as np
from scipy.stats import spearmanr
d = json.load(open('per_dataset.json'))
rows = sorted(d.items(), key=lambda kv: kv[1]['rho'])
f = lambda x: '>4.5' if x is None else f'{x:.2f}'
print('| dataset | p | ρ=σ2/σ1 | ρ*_γ | ρ*_λ (data) | ρ*_R (data) | E λ two / one (MC) | median λ two / one (obs.) | Pr[λ∘≥λ] | predicted ratio (1st order) | MC ratio fold 0 | observed ratio | observed verdict | predicted winner |')
print('|' + '---|' * 14)
pred_lab = {}
for n, r in rows:
    off = r['on2'] < 0.5 and r['on1'] < 0.5
    lr = math.log(r['pred_ratio'])
    pw = ('one' if lr < 0 else 'two') + (' (ridge off, ~0)' if off else (' (small)' if abs(lr) < 0.003 else ''))
    pred_lab[n] = 'one' if lr < 0 else 'two'
    ov = {'higher': 'two-stage', 'lower': 'one release', 'n.s.': 'n.s.'}[r['obs_verdict']]
    print(f"| {n} | {r['p']} | {r['rho']:.2f} | {r['rho_gamma']:.2f} | {f(r['rho_star_lam_grid']) if not off else '–'} | {f(r['rho_star_R']) if not off else '–'} | {r['lam2_mean']:.0f} / {r['lam1_mean']:.0f} | {r['obs_lam2']:.0f} / {r['obs_lam1']:.0f} | {r['P_lam1_ge_lam2']:.2f} | {r['pred_ratio']:.4f} | {r['mc_ratio']:.4f} | {r['obs_ratio']:.4f} | {ov} | {pw} |")
pr = [r['pred_ratio'] for n, r in rows]; ob = [r['obs_ratio'] for n, r in rows]; rh = [r['rho'] for n, r in rows]
print()
print('Spearman(pred, obs) = %.3f; Spearman(rho, obs) = %.3f; Pearson(log pred, log obs) = %.3f' % (
    spearmanr(pr, ob)[0], spearmanr(rh, ob)[0], np.corrcoef(np.log(pr), np.log(ob))[0, 1]))
sig = [(n, r) for n, r in rows if r['obs_verdict'] != 'n.s.']
truth = {n: ('two' if r['obs_verdict'] == 'higher' else 'one') for n, r in sig}
rules = {
    'universal rho*_gamma(p)': lambda r: 'two' if r['rho'] > r['rho_gamma'] else 'one',
    'fixed 1.55': lambda r: 'two' if r['rho'] > 1.55 else 'one',
    'rho*_lambda(data)': lambda r: 'two' if r['rho'] > (r['rho_star_lam_grid'] if r['on2'] > .5 else 9) else 'one',
    'rho*_R(data)': lambda r: 'two' if r['rho'] > (r['rho_star_R'] or 9) else 'one',
    'sign of 1st-order risk': lambda r: pred_lab[[k for k in d if d[k] is r][0]],
}
for nm, fn in rules.items():
    hit = [n for n, r in sig if fn(r) == truth[n]]
    print(f'{nm}: {len(hit)}/{len(sig)} significant verdicts; misses: {[n for n, r in sig if fn(r) != truth[n]]}')
ns = [(n, r) for n, r in rows if r['obs_verdict'] == 'n.s.']
print('n.s. datasets: |log pred ratio| median %.4f, max %.4f (%s)' % (np.median([abs(math.log(r['pred_ratio'])) for n, r in ns]),
      max(abs(math.log(r['pred_ratio'])) for n, r in ns), max(ns, key=lambda x: abs(math.log(x[1]['pred_ratio'])))[0]))

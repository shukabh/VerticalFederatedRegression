"""Numbers quoted in the papers' real-data paragraphs, from the rescaled study combined with the closed study.

The rescaled study (reports/onerelease_rescale) reran the 22 datasets whose response is rescaled (a < 1); on the
other 7 datasets a = 1 and the one release is unchanged, so their cells are taken from the closed study
(reports/onerelease_stats).  With --old the closed study alone is used (to check this script against the numbers
the papers quoted before the rescaling).  Writes reports/onerelease_rescale/real_coverage_1r_combined.json (cells
only, for the figures) unless --old.  Run from the repository root."""
import json, sys
import numpy as np

OLD = json.load(open('reports/onerelease_stats/real_coverage_1r.json'))
NEW = json.load(open('reports/onerelease_rescale/real_coverage_1r.json'))
old_only = '--old' in sys.argv
new_ds = {c['dataset'] for c in NEW['cells']}
cells = OLD['cells'] if old_only else [c for c in OLD['cells'] if c['dataset'] not in new_ds] + NEW['cells']
assert len(cells) == 290 and len({(c['dataset'], c['eps'], c['rule']) for c in cells}) == 290
if not old_only:
    json.dump({'target': NEW['target'], 'source': {'rescaled': sorted(new_ds), 'closed_study': sorted(
        {c['dataset'] for c in cells} - new_ds)}, 'cells': cells},
        open('reports/onerelease_rescale/real_coverage_1r_combined.json', 'w'), indent=1)

def summary(rule):
    cs = [c for c in cells if c['rule'] == rule]
    on = [c for c in cs if c['ridge_on'][0] >= 0.5]
    off = [c for c in cs if c['ridge_on'][0] < 0.5]
    cov = lambda L: [c['wald']['coverage'] for c in L]
    out = {'cells': len(cs), 'ridge_on': len(on), 'ridge_off': len(off),
           'on_range': [min(cov(on)), max(cov(on))], 'off_range': [min(cov(off)), max(cov(off))] if off else None,
           'mean': float(np.mean(cov(cs)))}
    out['above_band'] = sum(c['wald']['coverage'] > c['wald']['band95'][1] for c in cs)
    out['below_band'] = [(c['dataset'], c['eps'], c['wald']['coverage']) for c in cs
                         if c['wald']['coverage'] < c['wald']['band95'][0]]
    ident = [c for c in cs if c['diagnostics']['identified']]
    out['identified_datasets'] = len({c['dataset'] for c in ident})
    fin = [c['ba_guaranteed_finite']['coverage'] for c in ident if (c.get('ba_finite_share') or [0])[0] > 0
           and (c.get('ba_guaranteed_finite') or {}).get('coverage') is not None]
    out['ba_finite_min_cov_identified'] = min(fin) if fin else None
    out['ba_finite_some_cells'] = sum((c.get('ba_finite_share') or [0])[0] > 0 for c in cs)
    t0on = [c['wald_theta0']['coverage'] for c in ident if c['ridge_on'][0] >= 0.5]
    t0off = [c['wald_theta0']['coverage'] for c in ident if c['ridge_on'][0] < 0.5]
    out['theta0_on'] = {'cells': len(t0on), 'range': [min(t0on), max(t0on)], 'median': float(np.median(t0on))}
    out['theta0_off'] = {'cells': len(t0off), 'range': [min(t0off), max(t0off)] if t0off else None}
    return out

res = {r: summary(r) for r in ('I', 'P')}
print(json.dumps(res, indent=1, default=float))

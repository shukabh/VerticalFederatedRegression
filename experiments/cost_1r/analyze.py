"""Analysis of the one-release cost runs (experiments/cost_1r/PLAN.md, section 'Analysis'), fixed before the runs.

Records: reports/cost_v2/raw/onerelease.jsonl.  Counted: contended = false, no error, no refused_run, not skipped.
Per configuration and schedule: median (min, max) over the counted repetitions.  Paired one/two ratio: median of the
per-repetition ratios over pairs whose two members are both counted; a pair with one counted member is excluded from
the ratio (its member still counts in its schedule's median); no complete pair: ratio of medians, flagged 'unpaired'.

    python experiments/cost_1r/analyze.py   -> reports/cost_1r/summary.json, reports/cost_1r/tables.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'cost_v2'))
import ccommon as cc  # noqa: E402

RAW = os.path.join(cc.RAW, 'onerelease.jsonl')
OUT = os.path.join(ROOT, 'reports', 'cost_1r')
MiB = 2 ** 20


def counted(r):
    return ('wall' in r and not r.get('contended') and not r.get('error') and 'refused_run' not in r
            and not r.get('skipped'))


def pair_key(cfg_id):
    return cfg_id.replace('_releasestwo', '').replace('_releasesone', '')


def quantities(r):
    ph = r['phases']
    q = dict(wall=r['wall'], O_total=r['O_total'], R_total=r['R_total'],
             peak_O_MiB=r['peak_rss_MB']['O'], peak_R_MiB=r['peak_rss_MB']['R'],
             cpu_O=r['cpu_total']['O'], cpu_R=r['cpu_total']['R'],
             comm_MiB=r['comm_bytes_wire'] / MiB, rounds=r['rounds_framed'],
             release_MiB=sum(v['bytes'] for k, v in r['messages'].items() if k.endswith(':release')) / MiB)
    for k, v in ph.items():
        q['ph.' + k] = v
    return q


def stats(vals):
    v = np.asarray(vals, float)
    return dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()), n=int(v.size))


def main():
    recs = cc.load_jsonl(RAW)
    skipped = [dict(cfg=r['cfg'], rep=r['rep'], reason=r.get('reason')) for r in recs if r.get('skipped')]
    cnt = [r for r in recs if counted(r)]
    by = {}
    for r in cnt:
        by.setdefault(r['cfg'], {})[r['rep']] = r          # a re-run repetition: the last counted record
    out = dict(source=os.path.relpath(RAW, ROOT), records=len(recs), counted=len(cnt), skipped=skipped,
               contended=sum(1 for r in recs if r.get('contended')), configs={}, pairs={})
    for cid, reps in sorted(by.items()):
        qs = [quantities(r) for r in reps.values()]
        r0 = next(iter(reps.values()))
        out['configs'][cid] = dict(releases=r0.get('releases'), n_bar_O=r0['n_bar_O'], p=r0['p'],
                                   n_rel=r0['calibration'].get('n_rel'), reps=sorted(reps),
                                   psi_exact=all(r.get('psi_exact') for r in reps.values()),
                                   stats={k: stats([q[k] for q in qs]) for k in qs[0]})
    for pk in sorted({pair_key(c) for c in by}):
        two, one = by.get(pk + '_releasestwo', {}), by.get(pk + '_releasesone', {})
        both = sorted(set(two) & set(one))
        res = dict(pairs=len(both), two_reps=sorted(two), one_reps=sorted(one))
        if both:
            res['first'] = {rep: ('one' if one[rep]['t0']['O'] < two[rep]['t0']['O'] else 'two') for rep in both}
            keys = quantities(two[both[0]]).keys()
            res['ratio'] = {}
            for k in keys:
                rs = [quantities(one[rep])[k] / quantities(two[rep])[k] for rep in both
                      if quantities(two[rep]).get(k) and k in quantities(one[rep])]
                if rs:
                    res['ratio'][k] = float(np.median(rs))
            res['unpaired'] = False
        elif two and one:
            mt = {k: np.median([quantities(r)[k] for r in two.values()]) for k in quantities(next(iter(two.values())))}
            mo = {k: np.median([quantities(r)[k] for r in one.values()]) for k in quantities(next(iter(one.values())))}
            res['ratio'] = {k: float(mo[k] / mt[k]) for k in mt if k in mo and mt[k]}
            res['unpaired'] = True
        out['pairs'][pk] = res
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'summary.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    L = ['| n_bar_O | p | schedule | reps | wall (s) | O total (s) | O.release (s) | peak O / R (MiB) | traffic (MiB) | release msgs (MiB) |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for cid, c in sorted(out['configs'].items(), key=lambda kv: (kv[1]['p'], kv[1]['n_bar_O'], kv[1]['releases'] != 'two')):
        s = c['stats']
        L.append(f"| {c['n_bar_O']:,} | {c['p']} | {c['releases']} | {len(c['reps'])} | {s['wall']['median']:.1f} | "
                 f"{s['O_total']['median']:.1f} | {s['ph.O.release']['median']:.2f} | {s['peak_O_MiB']['median']:.0f} / "
                 f"{s['peak_R_MiB']['median']:.0f} | {s['comm_MiB']['median']:.1f} | {s['release_MiB']['median']:.2f} |")
    L += ['', '| pair | pairs | wall one/two | O total | O.release | R.release | peak O | traffic | release msgs |',
          '|---|---|---|---|---|---|---|---|---|']
    for pk, p in out['pairs'].items():
        r = p.get('ratio', {})
        f = lambda k: f"{r[k]:.3f}" if k in r else '-'   # noqa: E731
        L.append(f"| {pk.split('_', 1)[1]} | {p['pairs']}{' (unpaired)' if p.get('unpaired') else ''} | {f('wall')} | "
                 f"{f('O_total')} | {f('ph.O.release')} | {f('ph.R.release')} | {f('peak_O_MiB')} | {f('comm_MiB')} | "
                 f"{f('release_MiB')} |")
    with open(os.path.join(OUT, 'tables.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()

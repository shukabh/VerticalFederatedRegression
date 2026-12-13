"""Cost of the single-key CKKS design (DEVIATIONS A27) at 10^5 and 10^6 register rows, in the configuration of the
paper's cost table (experiments/eng/run_large_eng.py: cells A100k_Istd_e1 and A1M_Istd_e1, setting I, eps = 1,
n_R^max = 20,000, 4 OpenMP threads per party, 4 parallel entries, release padding 'auto').  One run per cell.

    python experiments/singlekey/run_large_singlekey.py --label after  [--cells ...]
    # the 'before' run: experiments/eng/run_large_eng.py of the commit before A27, on the same machine

Records go to experiments/_work/singlekey/; the summary to reports/singlekey/run_large_<label>.json.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'large'))
import lcommon as lc  # noqa: E402
import run_large as RL  # noqa: E402
from lcommon import ev  # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', nargs='+', default=['A100k_Istd_e1', 'A1M_Istd_e1'])
    ap.add_argument('--label', default='after')
    a = ap.parse_args()
    work = os.path.join(ROOT, 'experiments', '_work', 'singlekey')
    os.makedirs(work, exist_ok=True)
    out = dict(stamp=time.strftime('%Y-%m-%d %H:%M'), git_head=lc.git_head(), label=a.label, load_before=os.getloadavg(),
               runs=[])
    for cid in a.cells:
        cell = lc.CELLS[cid]
        assert cell['n_bar_O'] <= 1_007_616
        built = lc.build(cell)
        ref = RL.reference(cell, built)
        ag = lc.agreement(cell, built)
        assert ag.release_pad == 'auto'
        rec = RL.one_run(cell, built, ag, ref, 0, work)
        with open(os.path.join(work, f'run_large_{a.label}.jsonl'), 'a') as fh:
            fh.write(json.dumps(ev.jsonable(rec)) + '\n')
        TO, TR = rec['timings_O'], rec['timings_R']
        ph = dict(rec['phases'])
        rel = TO['release']
        ph['O.release'] = TO['release_calibrate'] + sum(r['busy'] + r['held'] for r in rel.values())
        r = dict(id=cid, n_bar_O=cell['n_bar_O'], n_R_max=cell['n_R_max'], wall_run=rec['wall'],
                 psi_exact=rec['psi_exact'], A_exact=rec['A_exact'], phases=ph,
                 O_total=sum(v for k, v in ph.items() if k.startswith('O.')),
                 R_total=sum(v for k, v in ph.items() if k.startswith('R.')),
                 release=dict(deadline=TO['release_deadline'], calibrate=TO['release_calibrate'], per_release=rel,
                              latency_R=TR.get('release_latency_R', {})),
                 peak_rss_MB=rec['peak_rss_MB'], comm_MB=sum(s['bytes'] for s in rec['messages_R'].values()) / 2 ** 20,
                 messages_MB={k: v['bytes'] / 2 ** 20 for k, v in rec['messages_R'].items()},
                 calibration=rec['calibration'], sigma=rec['sigma'],
                 slots_sd={s: v['sd'] for s, v in rec['slots'].items()}, refused=rec['refused'])
        print(json.dumps(dict(id=cid, O_total=r['O_total'], wall=rec['wall'], comm=r['comm_MB'],
                              log2_Omega_f=rec['calibration']['log2_Omega_f']), default=float), flush=True)
        out['runs'].append(r)
        del built
    os.makedirs(os.path.join(ROOT, 'reports', 'singlekey'), exist_ok=True)
    with open(os.path.join(ROOT, 'reports', 'singlekey', f'run_large_{a.label}.json'), 'w') as fh:
        json.dump(ev.jsonable(out), fh, indent=1)

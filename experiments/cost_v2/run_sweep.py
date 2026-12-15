"""Driver of the end-to-end cost runs (reports/cost_v2/PLAN.md).  Resumable: completed repetitions are read back
from reports/cost_v2/raw/<sweep>.jsonl and skipped.  A repetition flagged `contended` (1-min load average before the
run > 1.5 after the cool-down, or external load during the run > 1.5) is kept in the file and re-run, up to
MAX_RETRY extra attempts per repetition; the analysis uses only uncontended records.

    python experiments/cost_v2/run_sweep.py --sweep nbar [--only ID ...] [--dry] [--releases one]
    sweeps: nbar, nR, p, pcheck, zk, wan, all; onerelease (experiments/cost_1r/PLAN.md: two and one release, paired)
    --releases one: run the sweep's configurations with the one-release schedule (implementation/ONE_RELEASE.md);
    ids gain '_releasesone' and records go to <sweep>_1r.jsonl, so two-release records are never mixed in.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ccommon as cc  # noqa: E402

MAX_RETRY = 3
N_R_A, COH_A, N_A = 20_000, 15_000, 12_000          # the paper's cost configuration (old cost table)
NBAR_SCOPES = [16_000, 100_000, 300_000, 1_000_000, 2_000_000, 2_500_000, 3_000_000]
# memory guards (amendment 2026-12-14): (config run before, minimum MemAvailable it must have left in every run, GB)
#   2.5M: the 2M runs used at most 8.5 GB of the machine (15.7 GB total)  ->  >= 7.2 GB left
#   3M:   >= 6.0 GB left by every 2.5M run
#   p=145 at 106k: >= 3.0 GB left by every p=129 run (p=145 adds ~2 GB), and >= 13 GB available right before the run
CODE = cc.code_version()
P_GRID = [11, 21, 33, 65, 97, 129, 145]             # p = d_R + d_O + 1, d_R = floor((p - 1) / 2)
NR_GRID = [2_000, 10_000, 50_000, 100_000, 200_000]  # plus 20,000 from the nbar sweep
WAN_106K = [(10, 20), (10, 50), (10, 100), (100, 20), (100, 50), (100, 100)]
WAN_1M = [(10, 100), (100, 50)]
WAN_ZK = [(10, 100), (100, 20)]


def paper_cfg(sweep, ns, n_R_max=N_R_A, coh=COH_A, n=N_A, reps=3, **kw):
    cid = f'{CODE}_{sweep}_paper_ns{ns}_nR{n_R_max}' + ''.join(f'_{k}{v}' for k, v in sorted(kw.items())
                                                       if k not in ('transport', 'wan', 'publish_bench', 'id_sfx', 'mem_guard',
                                                                    'pair'))
    return dict(id=cid, sweep=sweep, data='paper', n_scope=ns, n_R_max=n_R_max, n_cohort=coh, n=n,
                seed=10_000 + ns // 1000, setting='I', eps=1.0, reps=reps, **kw)


def dims_cfg(sweep, p, ns, reps=3, **kw):
    dR = (p - 1) // 2
    dO = p - 1 - dR
    return dict(id=f'{CODE}_{sweep}_p{p}_ns{ns}', sweep=sweep, data='dims', d_R=dR, d_O=dO, n_scope=ns, n_R_max=N_R_A,
                n_cohort=COH_A, n=N_A, seed=20_000 + p, setting='I', eps=1.0, reps=reps, **kw)


def configs(sweep):
    out = []
    if sweep == 'nbar':
        for ns in NBAR_SCOPES:
            out.append(paper_cfg('nbar', ns, reps=5 if ns <= 16_000 else 3,
                                 publish_bench=ns in (100_000, 1_000_000)))
        out[-2]['mem_guard'] = (out[-3]['id'], 7.2, None)
        out[-1]['mem_guard'] = (out[-2]['id'], 6.0, None)
    elif sweep == 'nR':
        for nR in NR_GRID:
            out.append(paper_cfg('nR', 1_000_000, n_R_max=nR, coh=int(0.75 * nR), n=int(0.6 * nR)))
    elif sweep == 'p':
        for p in P_GRID:
            out.append(dims_cfg('p', p, 100_000, publish_bench=True))
        out[-1]['mem_guard'] = (out[-2]['id'], 3.0, 13.0)
    elif sweep == 'pcheck':                          # held-out points of the (p, n_bar) aggregation model
        out += [dims_cfg('pcheck', 33, 1_000_000, reps=3, publish_bench=True),
                dims_cfg('pcheck', 65, 500_000, reps=3, publish_bench=True)]
    elif sweep == 'zk':                              # key proof off/on, interleaved per repetition (see main)
        for ns in (100_000, 1_000_000):
            for kp in (False, True):
                out.append(paper_cfg('zk', ns, key_proof=kp))
    elif sweep == 'wan':
        out.append(paper_cfg('wan', 100_000, transport='tcp'))
        for r, rtt in WAN_106K:
            out.append(paper_cfg('wan', 100_000, transport='wan', wan=dict(rate_mbit=r, rtt_ms=rtt),
                                 id_sfx=f'_r{r}_rtt{rtt}'))
        for r, rtt in WAN_ZK:
            out.append(paper_cfg('wan', 100_000, transport='wan', wan=dict(rate_mbit=r, rtt_ms=rtt), key_proof=True,
                                 reps=2, id_sfx=f'_r{r}_rtt{rtt}'))
        out.append(paper_cfg('wan', 1_000_000, transport='tcp', reps=2))
        for r, rtt in WAN_1M:
            out.append(paper_cfg('wan', 1_000_000, transport='wan', wan=dict(rate_mbit=r, rtt_ms=rtt), reps=2,
                                 id_sfx=f'_r{r}_rtt{rtt}'))
    elif sweep == 'onerelease':                      # one vs two releases, paired (interleaved per repetition)
        for ns in (100_000, 1_000_000, 3_000_000):                # n_bar_O = 106,496 / 1,007,616 / 3,006,464
            for rel in ('two', 'one'):                            # the pair runs back to back on the same data
                out.append(paper_cfg('onerelease', ns, releases=rel, publish_bench=(ns == 100_000), pair=f'ns{ns}'))
        for rel in ('two', 'one'):
            out.append(dims_cfg('onerelease', 129, 100_000, releases=rel, pair='p129'))
            out[-1]['id'] += f'_releases{rel}'
            out[-1]['mem_guard'] = (None, None, 13.0)             # p = 129: >= 13 GB available right before the run
        for c in out:
            if c['n_scope'] == 3_000_000:
                c['mem_guard'] = (None, None, 10.0)               # 3M: >= 10 GB available right before the run
    else:
        raise ValueError(sweep)
    for c in out:
        c['id'] += c.pop('id_sfx', '') + ('_' + c['transport'] if c.get('transport') else '')
    return out


def done_reps(path, cid):
    return {r['rep'] for r in cc.load_jsonl(path) if r['cfg'] == cid and not r.get('contended')
            and 'refused_run' not in r and not r.get('error') and not r.get('skipped')}


def attempts(path, cid, rep):
    return sum(1 for r in cc.load_jsonl(path) if r['cfg'] == cid and r['rep'] == rep and not r.get('skipped'))


def skip_record(path, c, rep, sweep, why):
    """A memory-guard skip is recorded (it is not a run and never counts as done or as an attempt)."""
    cc.append_jsonl(path, dict(cfg=c['id'], sweep=sweep, rep=rep, skipped=True, reason=why,
                               stamp=time.strftime('%Y-%m-%d %H:%M:%S'), git_head=cc.git_head()))


def run_cfgs(sweep, cfgs, interleave=False, path=None):
    path = path or os.path.join(cc.RAW, f'{sweep}.jsonl')
    # interleave: repetition-major order (rep 0 of every config, then rep 1, ...), for paired comparisons
    order = []
    if interleave:
        for rep in range(max(c['reps'] for c in cfgs)):
            row = [c for c in cfgs if rep < c['reps']]
            if rep % 2 == 1:                         # paired configs: alternate which member runs first
                i = 0
                while i < len(row):
                    j = i
                    while j + 1 < len(row) and row[i].get('pair') and row[j + 1].get('pair') == row[i]['pair']:
                        j += 1
                    row[i:j + 1] = row[i:j + 1][::-1]
                    i = j + 1
            order += [(c, rep) for c in row]
    else:
        order = [(c, rep) for c in cfgs for rep in range(c['reps'])]
    built_key, built = None, None
    for c, rep in order:
        if rep in done_reps(path, c['id']):
            continue
        if c.get('mem_guard') and c['mem_guard'][0] is not None:   # only if the previous config left room (above)
            prev_id, min_left, min_now = c['mem_guard']
            prev = [r for r in cc.load_jsonl(path) if r['cfg'] == prev_id and 'mem_available_min_GB' in r]
            if not prev or min(r['mem_available_min_GB'] for r in prev) < min_left:
                why = f"memory guard: {prev_id} left {[r.get('mem_available_min_GB') for r in prev]} GB, need {min_left}"
                skip_record(path, c, rep, sweep, why)
                print(f"[{c['id']}] skipped: {why}", flush=True)
                continue
        while rep not in done_reps(path, c['id']) and attempts(path, c['id'], rep) <= MAX_RETRY:
            try:
                key = (c['data'], c['n_scope'], c['n_R_max'], c.get('d_R'), c.get('d_O'))
                if key == built_key:
                    built = dict(built, ag=cc.agreement(c, built['bounds']))   # same data, this config's agreement
                else:
                    built, built_key = None, None
                    gc.collect()
                    t0 = time.time()
                    built = cc.build(c)
                    built_key = key
                    print(f'[{sweep}] built {c["id"]} in {time.time() - t0:.0f}s', flush=True)
                if c.get('mem_guard') and c['mem_guard'][2] is not None:
                    gc.collect()
                    now = cc.meminfo()['mem_available_GB']
                    if now < c['mem_guard'][2]:
                        why = f'memory guard: only {now:.1f} GB available before the run, need {c["mem_guard"][2]}'
                        skip_record(path, c, rep, sweep, why)
                        print(f"[{c['id']}] skipped: {why}", flush=True)
                        break
                rec = cc.one_run(c, built, rep, transport=c.get('transport', 'socketpair'), wan=c.get('wan'),
                                 publish_bench=c.get('publish_bench', False))
            except Exception as exc:  # noqa: BLE001  (recorded, not retried silently)
                rec = dict(cfg=c['id'], sweep=sweep, rep=rep, error=repr(exc)[:4000],
                           stamp=time.strftime('%Y-%m-%d %H:%M:%S'))
                cc.append_jsonl(path, rec)
                print(f'[{c["id"]}] rep {rep}: ERROR {exc!r}'[:2000], flush=True)
                break
            cc.append_jsonl(path, rec)
            print(f"[{c['id']}] rep {rep}: wall {rec['wall']:.1f}s O {rec.get('O_total', 0):.1f}s "
                  f"R {rec.get('R_total', 0):.1f}s comm {rec.get('comm_bytes', 0) / cc.MB:.1f}MiB "
                  f"peak O/R {rec.get('peak_rss_MB', {}).get('O', 0):.0f}/{rec.get('peak_rss_MB', {}).get('R', 0):.0f}MB "
                  f"load {rec['load_before']:.2f} ext {rec['ext_load']:.2f} contended={rec['contended']} "
                  f"psi_exact={rec.get('psi_exact')} {rec.get('refused_run', '')}", flush=True)
            # a refused run is retried like a contended one (it does not count as done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweep', required=True)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--releases', default=None, choices=['one'],
                    help="run the sweep with the one-release schedule (separate ids and raw file)")
    a = ap.parse_args()
    sweeps = ['nbar', 'zk', 'p', 'pcheck', 'nR', 'wan'] if a.sweep == 'all' else [a.sweep]
    for sw in sweeps:
        cfgs = configs(sw)
        path = None
        if a.releases == 'one':
            if sw == 'onerelease':
                raise SystemExit('the onerelease sweep already runs both schedules')
            for c in cfgs:
                c['releases'] = 'one'
                c['id'] += '_releasesone'
                if c.get('mem_guard') and c['mem_guard'][0] is not None:     # the guard refers to a suffixed id too
                    c['mem_guard'] = (c['mem_guard'][0] + '_releasesone',) + tuple(c['mem_guard'][1:])
            path = os.path.join(cc.RAW, f'{sw}_1r.jsonl')
        cfgs = [c for c in cfgs if not a.only or c['id'] in a.only]
        if a.dry:
            for c in cfgs:
                print(sw, c['id'], c['reps'], c.get('transport', 'socketpair'), c.get('wan'))
            continue
        print(f'[{sw}] start {time.strftime("%H:%M:%S")} {cc.meminfo()}', flush=True)
        run_cfgs(sw, cfgs, interleave=(sw in ('zk', 'onerelease')), path=path)
        print(f'[{sw}] end {time.strftime("%H:%M:%S")}', flush=True)


if __name__ == '__main__':
    main()

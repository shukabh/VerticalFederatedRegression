"""Offline, public precomputation for setting I at every p of the study, timed (reports/cost_v2/raw/offline.jsonl):
  * the protocol's exact stage-1 radius r1_quantile_exact(d_A, d_O, alpha_L = 0.0025): 10^6 Monte Carlo draws of
    lambda_max of a p x p unit noise matrix (vfr/solve.py), cached in implementation/vfr/r1_quantiles.json;
  * the published release's radius r1_quantile_exact_blocks(d_A, d_O, alpha_L, ratio) (vfr/publish.py), whose ratio
    sigma_A1 / sigma_1 follows from the run's calibration exactly as publish_from_run computes it, cached in
    implementation/vfr/r1_quantiles_pub.json.
Both depend on public quantities only (no data), so a party computes them once per (d_A, d_O, alpha_L) before any
run; R's setup would otherwise compute the protocol's quantile on its first run.  Each item runs in its own process;
up to --jobs items run at once (wall time per item is then inflated by sharing; process CPU time is recorded too).
The JSON caches are written by the implementation's own functions (file lock-free: items write different keys, and
this script writes them one at a time from the parent).

    python experiments/cost_v2/precompute_quantiles.py [--jobs 4]
"""
from __future__ import annotations

import os

# single-threaded BLAS/OpenMP in this process and (inherited at spawn) in every worker, set before numpy is imported
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse
import dataclasses
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ccommon as cc  # noqa: E402
import run_sweep as RS  # noqa: E402


def pub_ratio(ag):
    """sigma_A1 / sigma_1 of the published stage-1 release (with one release: of the one published release, to
    which the rule is applied), as publish.publish_from_run derives it from R's
    calibration (R's calibration is dp.calibrate(ag, ...), recomputed here from public parameters)."""
    from vfr import common as C, dp, publish as PB
    ck = C.make_ckks(C.CKKSParams())
    qs = list(ck.qs)
    cal = dp.calibrate(ag, ck.N, qs[2], qs[3], qs[0] * qs[1], C.gadget_constants(ck))
    sigma = {s: cal['releases'][s]['sigma_slot'] for s in cal['releases']}
    sig = PB.protocol_sigmas(sigma, cal['joint'])
    agp = dataclasses.replace(ag, publish=True, eps_pub=1.0, delta_pub=1e-9)
    X = PB.clip_bound(agp, sig)
    dec = PB.decoding_error_bound(cal) + PB.decoding_fp_error_bound(cal, X)
    nrd = int(cal['n_rel']) * float(cal['delta_B']) if 'n_rel' in cal and 'delta_B' in cal else None
    calp = PB.calibrate_pub(agp, dec_err=dec, n_rel_delta_B=nrd)
    ts = PB.total_sigmas(sig, calp)
    return ts['sigma_A1'] / ts['sigma1']


def _mc(kind, dA, dO, alpha_L, ratio):
    from vfr import solve
    t0, c0 = time.time(), time.process_time()
    if kind == 'protocol':
        draws = solve.r1_draws(alpha_L)
        e = solve.r1_quantile_mc(dA, dO, alpha_L, draws, solve.R1_CONF, solve.R1_SEED)
        key = solve._r1_key(dA, dO, alpha_L, draws, solve.R1_CONF, solve.R1_SEED)
    else:
        draws = solve.r1_draws(alpha_L)
        e = solve.r1_quantile_mc_blocks(dA, dO, alpha_L, ratio, draws, solve.R1_CONF, solve.R1_SEED)
        key = solve._r1_key(dA, dO, alpha_L, draws, solve.R1_CONF, solve.R1_SEED) + f',ratio={float(ratio)!r}'
    return dict(kind=kind, dA=dA, dO=dO, p=dA + dO, alpha_L=alpha_L, ratio=ratio, draws=draws, key=key, entry=e,
                wall=time.time() - t0, cpu=time.process_time() - c0)


def items():
    from vfr import dp, solve
    seen, out = set(), []
    cfgs = RS.configs('p') + RS.configs('pcheck') + RS.configs('nbar') + RS.configs('zk') + RS.configs('onerelease')
    for c in cfgs:
        b = dict(B_R=2 ** 0.5, B_O=1.0, B_y=3.0) if c['data'] == 'dims' else \
            {k: v for k, v in __import__('lcommon').bounds_for('std').items()}
        ag = cc.agreement(c, b)
        a_L = dp.alpha_split(ag)[0]
        dA, dO = ag.d_R + 1, ag.d_O
        k1 = ('protocol', dA, dO, a_L, None)
        if k1 not in seen and solve._read_cache(solve.R1_CACHE).get(
                solve._r1_key(dA, dO, a_L, solve.r1_draws(a_L), solve.R1_CONF, solve.R1_SEED)) is None:
            out.append(k1)
        seen.add(k1)
        if c.get('publish_bench'):
            r = pub_ratio(ag)
            k2 = ('publish', dA, dO, a_L, r)
            key = solve._r1_key(dA, dO, a_L, solve.r1_draws(a_L), solve.R1_CONF, solve.R1_SEED) + f',ratio={float(r)!r}'
            if k2 not in seen and solve._read_cache(solve.R1_PUB_CACHE).get(key) is None:
                out.append(k2)
            seen.add(k2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    todo = items()
    for t in todo:
        print('todo', t, flush=True)
    if a.dry:
        return
    import multiprocessing as mp
    from vfr import solve
    # largest p first, so the long items start early
    todo.sort(key=lambda t: -(t[1] + t[2]))
    with ProcessPoolExecutor(max_workers=a.jobs, mp_context=mp.get_context('spawn')) as ex:
        futs = [(t, ex.submit(_mc, *t)) for t in todo]
        for t, f in futs:
            try:
                r = f.result()
            except Exception as exc:  # noqa: BLE001  (one failing item does not stop the others)
                cc.append_jsonl(os.path.join(cc.RAW, 'offline.jsonl'),
                                dict(item=list(t), error=repr(exc)[:2000], stamp=time.strftime('%Y-%m-%d %H:%M:%S')))
                print('FAILED', t, repr(exc)[:500], flush=True)
                continue
            path = solve.R1_CACHE if r['kind'] == 'protocol' else solve.R1_PUB_CACHE
            solve._write_cache(path, r['key'], r['entry'])
            rec = {k: v for k, v in r.items() if k != 'entry'}
            rec.update(ucb=r['entry']['ucb'], stamp=time.strftime('%Y-%m-%d %H:%M:%S'), jobs=a.jobs,
                       git_head=cc.git_head())
            cc.append_jsonl(os.path.join(cc.RAW, 'offline.jsonl'), rec)
            print(json.dumps(cc.jsonable(rec)), flush=True)


if __name__ == '__main__':
    main()

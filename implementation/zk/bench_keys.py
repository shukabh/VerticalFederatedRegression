"""Cost of the key well-formedness proof at the evaluation parameters; writes reports/zk_keys/key_numbers.{md,json}.

    python3 -m zk.bench_keys [--reps 3] [--out ../reports/zk_keys]     (from implementation/)

Keys: OpenFHE 1.5.1 single-key KeyGen + EvalAutomorphismKeyGen for the 13 EvalSum indices (hybrid key switching,
dnum = 2) at N = 2^14 and the repo's chain (log QP = 357).  Both parties run as separate processes on this machine,
over a Unix socketpair (no network latency or bandwidth limit: communication is reported separately)."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import time

import numpy as np

from . import btot_proved as bp
from . import keys_zk as K


def alu_scaling():
    """Wall time of a fixed CPU-bound numpy workload split over 1, 2, 4 concurrent processes (documents how parallel
    this machine really is)."""
    out = {}
    n = 60_000_000
    for T in (1, 2, 4):
        t0 = time.time()
        procs = [subprocess.Popen(['python3', '-c', f'import numpy as np\nx = np.arange({n // T}, dtype=np.uint64)\n'
                                  'for _ in range(20): x = x * np.uint64(6364136223846793005) + np.uint64(1)'])
                 for _ in range(T)]
        for p in procs:
            p.wait()
        out[T] = time.time() - t0
    return out


def run(reps: int, outdir: str):
    params = K.ZKParams()
    ctx = K.ofhe_context()
    N = ctx.N
    t0 = time.time()
    keys, s, e = K.keygen_single(ctx, params=params)
    t_keygen = time.time() - t0
    t0 = time.time()
    st = K.build_statement(params, keys)
    t_stmt = time.time() - t0
    t0 = time.time()
    e2, cons = K.recover_errors(st, s)
    t_recover = time.time() - t0
    assert all(cons) and (e2 == e).all()
    lay = st.layout()
    key_bytes = sum(k['b'].nbytes for k in keys)              # what R sends (b only; a from O's seed)
    configs = [('1 thread per party', 1), ('2 threads per party', 2), ('4 threads per party', 4)]
    rows = []
    for label, th in configs:
        meas = []
        for _ in range(reps):
            t0 = time.time()
            pv, vv = K.run_local(params, st, s, e, threads_each=th)
            wall = time.time() - t0
            assert pv['accepted'] and vv['accepted'], (pv, vv)
            meas.append(dict(wall=wall, prover=pv, verifier=vv))
        med = lambda f: statistics.median(f(m) for m in meas)   # noqa: E731
        rows.append(dict(config=label, threads=th, reps=reps,
                         wall_s=med(lambda m: m['wall']),
                         proof_wall_s=med(lambda m: m['verifier']['t_total']),
                         prover_cpu_s=med(lambda m: m['prover']['cpu_s']),
                         verifier_cpu_s=med(lambda m: m['verifier']['cpu_s']),
                         setup_s=med(lambda m: m['verifier']['t_setup']),
                         commit_s=med(lambda m: m['prover']['t_commit']),
                         linear_s=med(lambda m: m['verifier']['t_linear']),
                         derive_s=med(lambda m: m['verifier']['t_derive']),
                         poly_s=med(lambda m: m['verifier']['t_poly']),
                         prover_peak_rss_mb=med(lambda m: m['prover']['peak_rss_kb']) / 1024,
                         verifier_peak_rss_mb=med(lambda m: m['verifier']['peak_rss_kb']) / 1024,
                         bytes_R_to_O=meas[0]['prover']['bytes_sent'], bytes_O_to_R=meas[0]['prover']['bytes_recv']))
    # fixed (VOLE bootstrap) vs per-committed-value communication: a tiny statement
    small = K.ofhe_context(dict(logN=10, depth=3, scaling_mod_size=59, first_mod_size=60, dnum=2, sec128=False))
    ks, ss, es = K.keygen_single(small, params=params)
    st_s = K.build_statement(params, ks)
    pv_s, _ = K.run_local(params, st_s, ss, es)
    n_full, n_small = lay['n_committed'], st_s.layout()['n_committed']
    b_full, b_small = rows[0]['bytes_R_to_O'], pv_s['bytes_sent']
    per_value = (b_full - b_small) / (n_full - n_small)
    fixed = b_full - per_value * n_full
    # B_tot under the proved bounds
    ag = bp.evaluation_agreement()
    cp = bp.example_circuit(ag)
    B_e, beta2, Hs = bp.proved_bounds_from_params(N, params)
    btot = {}
    for name, model, kw in [('threshold (vfr/btot.py, current)', 'threshold', {}),
                            ('single key, honest R (model M5)', 'single', {}),
                            ('single key, proved bounds (l_inf + l2 + HW)', 'proved', dict(B_e=B_e, beta2=beta2, Hs=Hs)),
                            ('single key, proved l_inf only', 'proved', dict(B_e=B_e, beta2=math.sqrt(N) * B_e, Hs=N))]:
        cal = bp.calibrate(ag, model, **kw)
        btot[name] = dict(log2_B_tot={s: math.log2(v['B_tot']) for s, v in cal['releases'].items()},
                          terms_stage2={k: math.log2(v) for k, v in bp.bounds(cp, 2, True, 'A', model=model, **kw).items()},
                          log2_Omega_f=cal['log2_Omega_f'], q0_need_bits=cal['q0_need_bits'], q0_bits=cal['q0_bits'],
                          kappa=cal['kappa'],
                          sigma_slot={s: v['sigma_slot'] for s, v in cal['releases'].items()})
    D = lay['D']
    p = (1 << 61) - 1
    qmin = min(min(k['moduli']) for k in keys)
    eps = 1 / qmin + (D + 1) / p + 1 / p
    res = dict(machine=dict(platform=platform.platform(), cpus=os.cpu_count(), alu_scaling_s=alu_scaling()),
               params=dict(N=N, logQP=sum(math.log2(q) for q in list(ctx.qs) + list(ctx.ps)), qs=list(ctx.qs),
                           ps=list(ctx.ps), dnum=ctx.dnum, rotation_indices=list(ctx.evalsum_indices),
                           n_keys=len(keys), zk=params.as_dict(), B2e=params.B2e(N), Hs=params.Hs(N)),
               layout=lay, key_bytes_b_only=key_bytes, t_keygen_openfhe_s=t_keygen, t_statement_s=t_stmt,
               t_recover_errors_s=t_recover, runs=rows,
               comm_model=dict(fixed_bytes=fixed, bytes_per_committed_value=per_value, n_committed=n_full),
               soundness=dict(D=D, q_min=qmin, log2_eps=math.log2(eps)),
               btot=btot, proved=dict(B_e=B_e, beta2=beta2, Hs=Hs))
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'key_numbers.json'), 'w') as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(outdir, 'key_numbers.md'), 'w') as f:
        f.write(render(res))
    return res


def render(r) -> str:
    P, L = r['params'], r['layout']
    mb = lambda b: b / 2 ** 20   # noqa: E731
    out = ['# Key well-formedness proof: measured cost at the evaluation parameters', '',
           '_Generated by `python3 -m zk.bench_keys` (implementation/zk/bench_keys.py); raw numbers in key_numbers.json._', '',
           '## Statement', '',
           f"* N = {P['N']}, log QP = {P['logQP']:.1f} ({len(P['qs'])} primes of Q, {len(P['ps'])} of P), dnum = {P['dnum']}",
           f"* keys: {P['n_keys']} relations = public key (over Q) + {len(P['rotation_indices'])} rotation keys x "
           f"{P['dnum']} digits (over QP), generated by OpenFHE 1.5.1 (single key)",
           f"* bounds proved: s ternary, ||s||_2^2 <= Hs = {P['Hs']}; every error ||e||_inf <= B_e = {P['zk']['B_e']}, "
           f"||e||_2^2 <= B2e = {P['B2e']}",
           f"* committed values: {L['n_committed']} (degree of the batched check D = {L['D']}); "
           f"soundness error <= 2^{r['soundness']['log2_eps']:.1f}",
           f"* R's keys on the wire (b only, a from O's seed): {mb(r['key_bytes_b_only']):.1f} MiB", '',
           '## Time and communication (median of the repetitions)', '',
           'Both parties run concurrently on this machine (Unix socketpair).  CPU = process CPU time of each party, all '
           'threads.  Note: on this VM a pure-ALU workload speeds up only '
           f"{r['machine']['alu_scaling_s'][1] / r['machine']['alu_scaling_s'][4]:.2f}x from 1 to 4 concurrent "
           'processes, so the per-party CPU time is the more portable number.', '',
           '| configuration | proof wall (s) | prover CPU (s) | verifier CPU (s) | VOLE setup (s) | commit (s) | linear (s) | poly check (s) | R->O (MiB) | O->R (MiB) | peak RSS R / O (MiB) |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for x in r['runs']:
        out.append(f"| {x['config']} | {x['proof_wall_s']:.2f} | {x['prover_cpu_s']:.2f} | {x['verifier_cpu_s']:.2f} | "
                   f"{x['setup_s']:.2f} | {x['commit_s']:.2f} | {x['linear_s']:.2f} | {x['poly_s']:.2f} | "
                   f"{mb(x['bytes_R_to_O']):.1f} | {mb(x['bytes_O_to_R']):.2f} | "
                   f"{x['prover_peak_rss_mb']:.0f} / {x['verifier_peak_rss_mb']:.0f} |")
    cm = r['comm_model']
    out += ['', f"Communication model (fitted on two sizes): {mb(cm['fixed_bytes']):.1f} MiB fixed (emp-ot's sVOLE "
            f"bootstrap: base OTs, Ferret, the COPE-based base sVOLE of its fixed pre-stage) + "
            f"{cm['bytes_per_committed_value']:.2f} bytes per committed value ({cm['n_committed']} values).", '',
            f"Outside the proof: OpenFHE key generation {r['t_keygen_openfhe_s']:.2f} s; building the statement "
            f"{r['t_statement_s']:.2f} s; R's error recovery {r['t_recover_errors_s']:.2f} s.", '',
            '## Effect of the proved bounds on B_tot and Calibrate (evaluation agreement, joint releases, circuit A)', '',
            '| model | log2 B_tot stage 1 | stage 2 | log2 Omega_f | q0 needed / available (bits) | slot noise s.d. stage 1, 2 |',
            '|---|---|---|---|---|---|']
    for name, b in r['btot'].items():
        lb = b['log2_B_tot']
        out.append(f"| {name} | {lb['1']:.2f} | {lb['2']:.2f} | {b['log2_Omega_f']:.2f} | "
                   f"{b['q0_need_bits']:.1f} / {b['q0_bits']:.1f} | {b['sigma_slot']['1']:.4g}, {b['sigma_slot']['2']:.4g} |")
    out += ['', 'Stage-2 terms (log2):', '', '| model | ' + ' | '.join(next(iter(r['btot'].values()))['terms_stage2']) + ' |',
            '|---|' + '---|' * len(next(iter(r['btot'].values()))['terms_stage2'])]
    for name, b in r['btot'].items():
        out.append(f'| {name} | ' + ' | '.join(f'{v:.1f}' for v in b['terms_stage2'].values()) + ' |')
    out.append('')
    return '\n'.join(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), '..', '..', 'reports', 'zk_keys'))
    a = ap.parse_args()
    r = run(a.reps, os.path.normpath(a.out))
    print(render(r))

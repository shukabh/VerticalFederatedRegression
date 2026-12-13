"""B_tot, Omega_f and the q0 chain for the single-key CKKS design (DEVIATIONS A27) against the earlier two-party
threshold key, on the evaluation chain (logN = 14, q0 = p0 p1, q1 = p2, q2 = p3, dnum = 2).

'single' is vfr/btot.py as it is (v_s = 2/3, one party's e_pk and e_rk); 'threshold' is the same code with
v_s = 4/3 and n_key = 2 (s = s_R + s_O, e_pk and e_rk summed over two parties), which reproduces the earlier
implementation term by term.  Both go through the full Calibrate (Algorithm 7) so that Omega_f, sigma_c and the q0
condition are each design's own.  Writes reports/singlekey/btot.json.

    python experiments/singlekey/btot_singlekey.py
"""
import dataclasses
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'implementation'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'large'))
from vfr import btot as bt  # noqa: E402
from vfr import common as C  # noqa: E402
from vfr import dp  # noqa: E402
import lcommon as lc  # noqa: E402


def calibrate_as(design, ag, ck, qs, g):
    orig = bt.B_tot
    if design == 'threshold':
        bt.B_tot = lambda cp, *a, **k: orig(dataclasses.replace(cp, v_s=4 / 3, n_key=2), *a, **k)
    try:
        return dp.calibrate(ag, ck.N, qs[2], qs[3], qs[0] * qs[1], g)
    finally:
        bt.B_tot = orig


def terms(cal, ag, ck, qs, g, design):
    cp = bt.CircuitParams(N=ck.N, n_bar=ag.n_bar_O, d_R=ag.d_R, d_O=ag.d_O, B_R=ag.B_R, B_O=ag.B_O, B_y=ag.B_y,
                          q1=qs[2], q2=qs[3], Omega_U=float(cal['Omega_U']), Omega_V=cal['Omega_V'],
                          Omega_u=float(cal['Omega_u']), delta_B=ag.delta_B, **g)
    if design == 'threshold':
        cp = dataclasses.replace(cp, v_s=4 / 3, n_key=2)
    out = {}
    for s in cal['releases']:
        T = bt.bounds(cp, C.stage_key(s), cal['joint'], ag.variant)
        out[s] = {k: math.log2(v) for k, v in T.items()}
        out[s]['B_tot'] = math.log2(sum(T.values()))
    return out


def main():
    ck = C.make_ckks(C.CKKSParams())
    qs = list(ck.qs)
    g = C.gadget_constants(ck)
    rows = []
    for nbar in (106_496, 1_007_616):
        for eps in (1.0, 4.0):
            ag = dp.Agreement(n_R_max=20000, n_bar_O=nbar, d_R=4, d_O=6, eps_run=eps, delta_run=1e-9,
                              kappa='auto', **lc.bounds_for('std'), **dp.setting('I'))
            r = dict(n_bar_O=nbar, eps=eps)
            for design in ('threshold', 'single'):
                cal = calibrate_as(design, ag, ck, qs, g)
                r[design] = dict(kappa=cal['kappa'], log2_Omega_f=cal['log2_Omega_f'], q0_bits=cal['q0_bits'],
                                 q0_need_bits=cal['q0_need_bits'], q0_need_Q_bits=cal['q0_need_Q_bits'],
                                 log2_QP=cal['log2_QP'],
                                 log2_sigma_c={s: 0.5 * math.log2(v['sigma_c2']) for s, v in cal['releases'].items()},
                                 sigma_slot={s: v['sigma_slot'] for s, v in cal['releases'].items()},
                                 terms_log2=terms(cal, ag, ck, qs, g, design))
            r['diff'] = dict(B_tot_stage2_bits=r['threshold']['terms_log2']['2']['B_tot'] - r['single']['terms_log2']['2']['B_tot'],
                             Omega_f_bits=r['threshold']['log2_Omega_f'] - r['single']['log2_Omega_f'],
                             q0_need_bits=r['threshold']['q0_need_bits'] - r['single']['q0_need_bits'])
            rows.append(r)
            print(json.dumps(dict(n_bar_O=nbar, eps=eps, kappa=r['single']['kappa'],
                                  B2=(round(r['threshold']['terms_log2']['2']['B_tot'], 3), round(r['single']['terms_log2']['2']['B_tot'], 3)),
                                  Omf=(round(r['threshold']['log2_Omega_f'], 3), round(r['single']['log2_Omega_f'], 3)),
                                  q0need=(round(r['threshold']['q0_need_bits'], 2), round(r['single']['q0_need_bits'], 2)),
                                  q0=r['single']['q0_bits'],
                                  sig_slot2=(round(r['threshold']['sigma_slot']['2'], 3), round(r['single']['sigma_slot']['2'], 3)))))
    os.makedirs(os.path.join(ROOT, 'reports', 'singlekey'), exist_ok=True)
    with open(os.path.join(ROOT, 'reports', 'singlekey', 'btot.json'), 'w') as fh:
        json.dump(dict(chain=dict(logN=14, log2_q=[math.log2(q) for q in qs], log2_P=math.log2(g['P']), dnum=ck.dnum),
                       setting='I', n_R_max=20000, rows=rows), fh, indent=1)


if __name__ == '__main__':
    main()

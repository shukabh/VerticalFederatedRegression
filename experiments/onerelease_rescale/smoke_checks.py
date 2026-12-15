"""Code checks of the rescale study before the counted run (reports/onerelease_rescale/PREREGISTRATION.md, item 5).

    python experiments/onerelease_rescale/smoke_checks.py repro   # (a) rescaling OFF, closed seeds: exact reproduction
    python experiments/onerelease_rescale/smoke_checks.py smoke   # (b) rescaling ON, smoke seeds: integrity
    python experiments/onerelease_rescale/smoke_checks.py sigma   # (c) sigma on B, C drops by the predicted factor

(a) compares reports/onerelease_rescale/smoke_repro_onerel_{real_coverage_1r,baselines_1r}.json (written by the closed
    study's scripts with ONEREL_STUDY=rescale ONEREL_SEEDS=onerel: rescaling off, base 20261215) with the closed
    reports/onerelease_stats/{real_coverage_1r,baselines_1r}.json, value by value: they must agree exactly (relative
    difference 0, at most 1e-12 for values summed in a different order).
(b) reads the smoke summaries (ONEREL_STUDY=rescale ONEREL_SMOKE=1, base 20261298) through report_rs.py's integrity
    checks: n_rel = 1 in every release, no refusals, no failures.
(c) for third-regime datasets, the one release's sigma with and without the rescaling, from the experiments'
    Calibrate (common2.ssp1_sigmas over cs.calibrate) and from the implementation's one-release Calibrate, against
    the prediction: a (y'y already free) or a sqrt(1 - f_y) (y'y had its own release), after matching rho_run.
Each writes reports/onerelease_rescale/smoke_check_<name>.json and exits 1 if the check fails.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
NEW = os.path.join(ROOT, 'reports', 'onerelease_rescale')
OLD = os.path.join(ROOT, 'reports', 'onerelease_stats')
TOL = 1e-12


def load(p):
    with open(p) as fh:
        return json.load(fh)


def rel(x, y):
    if x == y:
        return 0.0
    if x is None or y is None:
        return float('inf')
    return abs(x - y) / max(abs(x), abs(y))


def save(name, obj):
    path = os.path.join(NEW, f'smoke_check_{name}.json')
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=1, default=float)
    print('wrote', path)


def _num(c, path):
    v = c
    for k in path:
        if v is None:
            return None
        v = v[k] if isinstance(k, int) else v.get(k)
    return v


R_FIELDS = [('wald', 'coverage'), ('wald', 'se'), ('wald', 'design_effect'), ('wald_ridge_on', 'coverage'),
            ('wald_ridge_off', 'coverage'), ('wald_theta0', 'coverage'), ('ridge_on', 0), ('L_hat_pos', 0),
            ('refused', 0), ('gate_min',), ('lam_median',), ('psiO',), ('half_theta_median',), ('sigma_o',),
            ('sigma_yy_o',), ('sigma2',), ('ba_finite_share', 0), ('ba_guaranteed', 'coverage'),
            ('ba_model', 'coverage'), ('ba_guaranteed_finite', 'coverage'), ('ba_model_finite', 'coverage'),
            ('slope_rmse_ratio_vs_ols', 0), ('failed',)]


def cmd_repro():
    out = dict(R=None, B=None)
    ok = True
    pR = os.path.join(NEW, 'smoke_repro_onerel_real_coverage_1r.json')
    if os.path.exists(pR):
        new = load(pR)
        old = {(c['dataset'], c['eps'], c['rule']): c for c in load(os.path.join(OLD, 'real_coverage_1r.json'))['cells']}
        rows = []
        for c in new['cells']:
            o = old[(c['dataset'], c['eps'], c['rule'])]
            for f in R_FIELDS:
                x, y = _num(c, f), _num(o, f)
                if x is None and y is None:
                    continue
                rows.append(dict(cell=f"{c['dataset']}:{c['eps']:g}:{c['rule']}", field='.'.join(map(str, f)),
                                 new=x, old=y, rel=rel(x, y)))
        mx = max(r['rel'] for r in rows)
        cells = sorted({(c['dataset'], c['eps'], c['joint'], c.get('y_scale')) for c in new['cells']})
        out['R'] = dict(cells=[dict(dataset=a, eps=b, joint=j, y_scale=y) for a, b, j, y in cells],
                        compared=len(rows), max_rel=mx, rescale=new.get('rescale'), base_seed=new['base_seed'],
                        rows=rows)
        ok &= mx <= TOL and new.get('rescale') is False and new['base_seed'] == 20261215
        print(f"R: {len(rows)} values over {len(cells)} cells, max relative difference {mx}")
    pB = os.path.join(NEW, 'smoke_repro_onerel_baselines_1r.json')
    if os.path.exists(pB):
        new = load(pB)
        old = {r['dataset']: r for r in load(os.path.join(OLD, 'baselines_1r.json'))['per_dataset']}
        rows = []
        for r in new['per_dataset']:
            o = old[r['dataset']]
            rows.append(dict(dataset=r['dataset'], eps=None, arm='np', rel=rel(r['np_mse'][0], o['np_mse'][0])))
            for k, E in r['eps'].items():
                Eo = o['eps'][k]
                for a in ('SSP1_I', 'SSP1_P', 'Full1_I', 'Full1_P', 'XuFM', 'XuFM_trim', 'XuFM_adj', 'AdaSSP'):
                    for fld in ('mse', 'ratio_np', 'ratio_np_tmean', 'ridge_on', 'lam_median'):
                        x = E[a][fld][0] if fld == 'mse' else E[a][fld]
                        y = Eo[a][fld][0] if fld == 'mse' else Eo[a][fld]
                        rows.append(dict(dataset=r['dataset'], eps=float(k), arm=a, field=fld, rel=rel(x, y)))
                    # the paired NB comparisons against the one release as reference
                    for ref in ('SSP1_I', 'SSP1_P'):
                        if a != ref:
                            x, y = E[f'vs_{ref}_mean'][a]['ratio'], Eo[f'vs_{ref}_mean'][a]['ratio']
                            rows.append(dict(dataset=r['dataset'], eps=float(k), arm=a, field=f'vs_{ref}',
                                             rel=rel(x, y)))
                for a in ('SSP1old_I', 'SSP1old_P', 'Full1old_I', 'Full1old_P'):   # = the main arms in this mode
                    rows.append(dict(dataset=r['dataset'], eps=float(k), arm=a, field='mse',
                                     rel=rel(E[a]['mse'][0], Eo[a.replace('old', '')]['mse'][0])))
                for fld in ('sigma_o', 'sigma_full_o'):
                    rows.append(dict(dataset=r['dataset'], eps=float(k), arm='-', field=fld, rel=rel(E[fld], Eo[fld])))
        mx = max(r['rel'] for r in rows)
        out['B'] = dict(datasets=[r['dataset'] for r in new['per_dataset']], draws=new['draws'], compared=len(rows),
                        max_rel=mx, rescale=new.get('rescale'), b_base_seed=new.get('b_base_seed'),
                        failures=new['total_failures'], rows=rows)
        ok &= mx <= TOL and new.get('rescale') is False
        print(f"B: {len(rows)} values over {len(new['per_dataset'])} datasets, max relative difference {mx}")
    out['pass'] = bool(ok and out['R'] is not None and out['B'] is not None)
    save('repro', out)
    print('pass:', out['pass'])
    return out['pass']


def cmd_smoke():
    env = dict(os.environ, ONEREL_SMOKE='1')
    p = subprocess.run([sys.executable, os.path.join(HERE, 'report_rs.py')], env=env, capture_output=True, text=True)
    print(p.stdout[-4000:], p.stderr[-2000:])
    res = load(os.path.join(NEW, 'smoke_results.json'))
    out = dict(R=res['R'].get('integrity'), B=res['B'].get('integrity'),
               R_cells=[dict(dataset=c['dataset'], eps=c['eps'], rule=c['rule'], y_scale=c['y_scale'],
                             n_rel=c['n_rel_one_release'], joint=c['joint'], wald=c['wald'], refused=c['refused'],
                             failed=c['failed'], sigma_ratio=c['sigma_ratio']) for c in res['R'].get('cells', [])])
    # smoke grids are partial: completeness is not required, everything else is
    ok = True
    for t in ('R', 'B'):
        i = out[t]
        ok &= bool(i and i['refused'] == 0 and i.get('failed', i.get('failures')) == 0 and i['all_n_rel_one']
                   and i['all_joint'] and i['rescale'])
    out['pass'] = ok
    save('smoke', out)
    print('pass:', ok)
    return ok


def cmd_sigma():
    sys.path.insert(0, os.path.join(ROOT, 'experiments', 'onerelease_stats'))
    os.environ['ONEREL_STUDY'] = 'rescale'
    os.environ['ONEREL_SMOKE'] = '1'
    import common1 as c1
    import real_coverage as rc
    dp, cs, c2 = c1.dp, c1.cs, c1.c2
    f1, fy = c1.settings()['I']['f1'], c1.ev.F_Y
    rows, ok = [], True
    for nm in ('housing', 'gas', 'solar', 'airfoil', 'yacht', 'servo'):
        D, Zp, yp, b, beta = rc.population(nm)
        N = Zp.shape[0]
        bounds = (b['B_R'], b['B_O'], b['B_y'])
        a = dp.y_scale(*bounds)
        for eps in (1.0, 8.0):
            old = cs.calibrate(eps, *bounds, D.dR, D.dO, f1, delta=c1.DELTA, n_bar_O=c2.n_bar_O_for(N))
            new = cs.calibrate(eps, b['B_R'], b['B_O'], a * b['B_y'], D.dR, D.dO, f1, delta=c1.DELTA,
                               n_bar_O=c2.n_bar_O_for(N))
            so, sn = c2.ssp1_sigmas(old, dict(f1=f1)), c2.ssp1_sigmas(new, dict(f1=f1))
            k = math.sqrt(new['rho_run'] / old['rho_run'])
            pred = a * (1.0 if old['joint'] else math.sqrt(1 - fy))
            # the implementation's one-release Calibrate, with rescale_y on (the default) and off
            def one(resc):
                N_, q1, q2, q0, g = c1.ev._ckks()
                ag = dp.Agreement(n_R_max=1, n_bar_O=c2.n_bar_O_for(N), d_R=D.dR, d_O=D.dO, B_R=bounds[0],
                                  B_O=bounds[1], B_y=bounds[2], eps_run=eps, delta_run=c1.DELTA,
                                  kappa=c1.ev.kappa_for(eps), releases='one', rescale_y=resc)
                return dp.calibrate(ag, N_, q1, q2, q0, g)
            on, off = one(True), one(False)
            ko = math.sqrt(on['rho_run'] / off['rho_run'])
            r_sim = sn['sigma'] / so['sigma']
            r_dp = on['releases']['2']['sigma_slot'] / off['releases']['2']['sigma_slot']
            row = dict(dataset=nm, eps=eps, B_y=b['B_y'], a=a, joint_before=old['joint'], joint_after=new['joint'],
                       n_rel_before=off['n_rel'], n_rel_after=on['n_rel'], predicted=pred,
                       sigma_old=so['sigma'], sigma_new=sn['sigma'], ratio_sim=r_sim, ratio_sim_rho_matched=r_sim * k,
                       ratio_dp_one=r_dp, ratio_dp_one_rho_matched=r_dp * ko,
                       c_noise_ratio_original_units=r_sim / a,
                       yy_noise_ratio_original_units=(sn['sigma_yy'] / a ** 2) / so['sigma_yy'],
                       sim_vs_dp_one=sn['sigma'] / on['releases']['2']['sigma_slot'])
            good = (abs(row['ratio_sim_rho_matched'] / pred - 1) < 1e-6 and abs(row['ratio_dp_one_rho_matched'] / pred - 1)
                    < 1e-6 and new['joint'] and on['n_rel'] == 1 and (a < 1 or r_sim == 1.0))
            row['pass'] = bool(good)
            ok &= good
            rows.append(row)
            print(f"{nm:9s} eps={eps:g} a={a:.4f} joint before {old['joint']} n_rel {off['n_rel']}->{on['n_rel']}: "
                  f"sigma {so['sigma']:.3f} -> {sn['sigma']:.3f}, ratio {r_sim:.6f} (rho-matched {r_sim * k:.6f}; "
                  f"predicted {pred:.6f}); one-release Calibrate ratio {r_dp * ko:.6f}; noise on c in original "
                  f"units x{r_sim / a:.4f}, on y'y x{row['yy_noise_ratio_original_units']:.4f}")
    save('sigma', dict(rows=rows, pass_=ok, note='ratios after matching rho_run (n_rel changes the slack gamma, ~1e-4)'))
    print('pass:', ok)
    return ok


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    fn = dict(repro=cmd_repro, smoke=cmd_smoke, sigma=cmd_sigma).get(cmd)
    if fn is None:
        raise SystemExit(__doc__)
    sys.exit(0 if fn() else 1)

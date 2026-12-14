"""Task R (PLAN.md): coverage of the ONE-RELEASE protocol on all 29 real datasets, rules I and P.

Design exactly as experiments/v2_stats/real_coverage.py (imported for the population and the diagnostics): per
dataset the fold-0 split, 10% public reference rows fixing each party's block normalization and B_y, the other N rows
the finite population, beta* = least squares of the clipped y on the clipped design over it.  Each replicate draws a
fresh cohort of N rows i.i.d. from the population (THE SAME COHORTS as real_coverage.py: same data seed stream), and
runs ONE release of the one-release protocol on it (common1.release_1r: sigma_o from the implementation's Calibrate
at delta = 1e-9, eps in {0.5, 1, 2, 4, 8}); rules I and P are applied to the same release.  Inference per rule:
solve.stage2_infer on the release, 2,000 antithetic pairs, the parametric bootstrap at sigma_o around the release
with lambda-hat (and Psi-hat, L-hat) of the same release held fixed (common1.infer_1r).  I: Wald interval for
theta_lambda-hat, bias-aware interval for beta* (guaranteed sigma_bar^2 = B_y^2 and working model); P: diagnostic
Wald interval only.  Also recorded: coverage of theta_0 (the cohort's OLS) by the Wald interval, lambda-hat, Psi
kind, L-hat, the gate (must never refuse: Lemma S11a(b)), estimation error against beta* and the OLS error.

400 replicates per cell, 100 for gas (p = 129).

    python experiments/onerelease_stats/real_coverage_1r.py run [--reps 400] [--reps-gas 100] [--workers 3]
    python experiments/onerelease_stats/real_coverage_1r.py summarize
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common1 as c1  # noqa: E402
from common1 import c2, cs, mc  # noqa: E402

import real_coverage as rc  # noqa: E402  (experiments/v2_stats: population, diagnostics, NAMES; imported unchanged)

NAMES = rc.NAMES
WORKDIR = c1.work_dir('real_cov')
STREAM = int(os.environ.get('ONEREL_STREAM', '0'))   # 0: the canonical run; s > 0: a fresh-seed recheck (PLAN.md)
if STREAM:
    WORKDIR = c1.work_dir(f'real_cov_recheck{STREAM}')
    OUT = c1.report_path(f'real_coverage_1r_recheck{STREAM}.json')
if not STREAM:
    OUT = c1.report_path('real_coverage_1r.json')
V2_JSON = os.path.join(c1.ROOT, 'reports', 'v2_stats', 'real_coverage.json')


def cell_path(name, eps):
    return os.path.join(WORKDIR, f'{name}_eps_{eps:g}.npz')


def chash(name, eps, reps):
    return c1.cfg_hash(dict(task='real_coverage_1r', name=name, eps=float(eps), reps=int(reps), delta=c1.DELTA,
                            rules=list(c1.RULES), Bboot=c1.BBOOT,
                            seed_data=[c1.BASE_SEED, 1, NAMES.index(name)], seed_noise=[c1.BASE_SEED, 31, NAMES.index(name)], stream=STREAM),
                       os.path.abspath(__file__), os.path.abspath(rc.__file__))


def run_cell(name, eps, reps):
    t0 = time.time()
    D, Zp, yp, b, beta = rc.population(name)
    N, p = Zp.shape
    dA = D.dR + 1
    st = c1.settings()
    dg = rc.diagnostics(Zp, yp, beta, b['B_y'])
    cal = cs.calibrate(eps, b['B_R'], b['B_O'], b['B_y'], D.dR, D.dO, st['I']['f1'], delta=c1.DELTA,
                       n_bar_O=c2.n_bar_O_for(N))
    k = int(eps * 10)
    # cohorts: the data stream of real_coverage.py (same SeedSequence, first spawned child) -> the same cohorts
    # a recheck (STREAM > 0) draws fresh cohorts and fresh noise from [BASE_SEED, 100 + STREAM, ...]
    if STREAM:
        s_data, s_noise, s_inf_I, s_inf_P = np.random.SeedSequence([c1.BASE_SEED, 100 + STREAM, NAMES.index(name), k]).spawn(4)
    else:
        s_data = np.random.SeedSequence([c1.BASE_SEED, 1, NAMES.index(name), k]).spawn(3)[0]
        s_noise, s_inf_I, s_inf_P = np.random.SeedSequence([c1.BASE_SEED, 31, NAMES.index(name), k]).spawn(3)
    rd = np.random.default_rng(s_data)
    rn = np.random.default_rng(s_noise)
    ri = {'I': np.random.default_rng(s_inf_I), 'P': np.random.default_rng(s_inf_P)}
    keys = ('cov_theta', 'cov_theta0', 'half_theta')
    keysI = ('cov_beta_g', 'cov_beta_m', 'fin_g', 'fin_m', 'half_beta_g')
    out = {f'{r}_{x}': np.full((reps, p), np.nan) for r in c1.RULES for x in keys}
    out.update({f'I_{x}': np.full((reps, p), np.nan) for x in keysI})
    sc = {}
    for r in c1.RULES:
        sc.update({f'{r}_lam': np.full(reps, np.nan), f'{r}_kindO': np.zeros(reps, bool),
                   f'{r}_L_hat': np.full(reps, np.nan), f'{r}_gate': np.full(reps, np.nan),
                   f'{r}_refused': np.zeros(reps, bool), f'{r}_est_err': np.full((reps, p), np.nan)})
    sc.update(failed=np.zeros(reps, bool), lmin_G_over_n=np.full(reps, np.nan))
    ols_err = np.full((reps, p), np.nan)
    fails, ols_fail = c2.Failures(), 0
    sig = None
    for rep in range(reps):
        w = np.bincount(rd.integers(0, N, N), minlength=N).astype(float)     # i.i.d. draw of N rows
        try:
            Zw = Zp * w[:, None]
            G, c, yy = Zw.T @ Zp, Zw.T @ yp, float(w @ (yp * yp))
            sc['lmin_G_over_n'][rep] = np.linalg.eigvalsh(G)[0] / N
            rel = c1.release_1r(G[None], c[None], np.array([yy]), dA, cal, st['I']['f1'], rn)
            sig = rel['sig']
            th0 = None
            try:
                th0 = np.linalg.solve(G, c)
                if dg['identified']:
                    ols_err[rep] = th0 - beta
            except np.linalg.LinAlgError:
                ols_fail += 1
            for r in c1.RULES:
                s1 = c1.rule_1r(rel, dA, st[r])['s1']
                sc[f'{r}_lam'][rep], sc[f'{r}_kindO'][rep] = s1['lam'][0], s1['kind'][0] == 'O'
                sc[f'{r}_L_hat'][rep] = s1['L_hat'][0]
                res, sd = c1.infer_1r(rel, 0, s1, N, dA, b['B_y'], st[r], r, ri[r])
                sc[f'{r}_gate'][rep] = res['theta_hat_gate']
                if res['refused']:
                    sc[f'{r}_refused'][rep] = True
                    continue
                th = res['theta']
                thl = np.linalg.solve(G + sd['lam'] * sd['Psi'], c)
                sc[f'{r}_est_err'][rep] = th - beta
                out[f'{r}_cov_theta'][rep] = np.abs(th - thl) <= res['half_theta']
                if th0 is not None:
                    out[f'{r}_cov_theta0'][rep] = np.abs(th - th0) <= res['half_theta']
                out[f'{r}_half_theta'][rep] = res['half_theta']
                if r == 'I':
                    hg, hm = res['half_beta_guaranteed'], res['half_beta_model']
                    out['I_half_beta_g'][rep] = hg
                    out['I_cov_beta_g'][rep] = np.abs(th - beta) <= hg
                    out['I_cov_beta_m'][rep] = np.abs(th - beta) <= hm
                    out['I_fin_g'][rep] = np.isfinite(hg)
                    out['I_fin_m'][rep] = np.isfinite(hm)
        except Exception as exc:                 # one replicate never loses the cell
            fails.add(exc)
            sc['failed'][rep] = True
            for kk in out:
                out[kk][rep] = np.nan
            for r in c1.RULES:
                sc[f'{r}_est_err'][rep] = np.nan
    c1.c2.save_cell(cell_path(name, eps), chash(name, eps, reps), **out, **sc, ols_err=ols_err,
                    ols_linalg_errors=np.array(ols_fail), **fails.arrays(), diag=np.array(json.dumps(dg)),
                    beta=beta, N=N, p=p, dA=dA, eps=eps, sigma1=cal['sigma1'], sigma2=cal['sigma2'],
                    sigma_yy=cal['sigma_yy'], joint=cal['joint'], kappa=cal['kappa'], n_bar_O=c2.n_bar_O_for(N),
                    sigma_o=sig['sigma'] if sig else np.nan, sigma_yy_o=sig['sigma_yy'] if sig else np.nan,
                    bounds=np.array([b['B_R'], b['B_O'], b['B_y']]),
                    clip_y=float(np.mean(np.abs(yp) >= b['B_y'] - 1e-12)))
    cv = {r: mc.coverage_summary(out[f'{r}_cov_theta']) for r in c1.RULES}
    return (f"{name} N={N} p={p} eps={eps:g}: " + ' '.join(
        f"{r}: Wald {cv[r].get('coverage', float('nan')):.4f} ridge on {np.nanmean(sc[f'{r}_lam'] > 0):.2f} "
        f"refused {sc[f'{r}_refused'].mean():.3f}" for r in c1.RULES)
        + f" failed {fails.n} identified {dg['identified']} [{time.time() - t0:.0f}s]")


def _job(args):
    try:
        return run_cell(*args)
    except Exception as exc:  # report, keep going
        import traceback
        return f'FAILED {args}: {exc!r}\n{traceback.format_exc()}'


def cmd_run(a):
    names = a.datasets or NAMES
    jobs = []
    for nm in names:
        reps = a.reps_gas if nm == 'gas' else a.reps
        for eps in (a.eps or c1.EPS):
            if a.force or not c2.cell_ok(cell_path(nm, eps), chash(nm, eps, reps)):
                jobs.append((nm, eps, reps))
    jobs.sort(key=lambda j: j[0] != 'gas')            # the long gas cells first
    print(f'{len(jobs)} cells', flush=True)
    if a.workers <= 1:
        for j in jobs:
            print(_job(j), flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for msg in ex.map(_job, jobs):
                print(msg, flush=True)
    print('done', flush=True)


def _v2_cells():
    try:
        d = c2.load_json(V2_JSON)
    except Exception:
        return {}
    return {(c['dataset'], c['eps']): c for c in d['cells']}


def summarize():
    v2 = _v2_cells()
    cells = []
    for nm in NAMES:
        for eps in c1.EPS:
            f = cell_path(nm, eps)
            if not os.path.exists(f):
                continue
            d = dict(np.load(f, allow_pickle=True))
            reps = len(d['I_lam'])
            if str(d['cfg_hash']) != chash(nm, eps, reps):
                print(f'skipping stale cell {f}')
                continue
            dg = json.loads(str(d['diag']))
            nf = ~d['failed']
            for r in c1.RULES:
                ok = ~d[f'{r}_refused'] & nf
                rec = dict(dataset=nm, eps=float(eps), rule=r, N=int(d['N']), p=int(d['p']), dA=int(d['dA']),
                           reps=reps, sigma2=float(d['sigma2']), sigma_o=float(d['sigma_o']),
                           sigma_yy_o=float(d['sigma_yy_o']), joint=bool(d['joint']), kappa=int(d['kappa']),
                           n_bar_O=int(d['n_bar_O']), bounds=d['bounds'].tolist(), clip_y=float(d['clip_y']),
                           diagnostics=dg, failed=int(d['n_fail']), fail_types=json.loads(str(d['fail_types'])),
                           ols_linalg_errors=int(d['ols_linalg_errors']),
                           ridge_on=c2.prop_se((d[f'{r}_lam'][nf] > 0).astype(float)),
                           psiO=float(np.mean(d[f'{r}_kindO'][nf])),
                           L_hat_pos=c2.prop_se((d[f'{r}_L_hat'][nf] > 0).astype(float)),
                           refused=c2.prop_se(d[f'{r}_refused'][nf].astype(float)),
                           gate_min=float(np.nanmin(d[f'{r}_gate'])) if np.isfinite(d[f'{r}_gate']).any() else None,
                           lam_median=float(np.nanmedian(d[f'{r}_lam'])),
                           wald=c2.coverage(d[f'{r}_cov_theta']),
                           half_theta_median=float(np.nanmedian(d[f'{r}_half_theta'][:, 1:])) if ok.any() else None)
                lam = d[f'{r}_lam']
                on, off = (lam > 0) & ok, (lam == 0) & ok
                rec['wald_ridge_on'] = c2.coverage(d[f'{r}_cov_theta'][on]) if on.sum() > 1 else None
                rec['wald_ridge_off'] = c2.coverage(d[f'{r}_cov_theta'][off]) if off.sum() > 1 else None
                if dg['identified']:
                    rec['wald_theta0'] = c2.coverage(d[f'{r}_cov_theta0'])
                if r == 'I':
                    fin_all = d['I_fin_g'][ok].all(axis=1) if ok.any() else np.array([], bool)
                    rec['ba_finite_share'] = list(c2.prop_se(fin_all.astype(float))) if fin_all.size else [float('nan')] * 2
                    if dg['identified']:
                        rec['ba_guaranteed'] = c2.coverage(d['I_cov_beta_g'])
                        rec['ba_model'] = c2.coverage(d['I_cov_beta_m'])
                        rec['ba_guaranteed_finite'] = (c2.coverage(d['I_cov_beta_g'][ok][fin_all]) if fin_all.any()
                                                       else dict(releases=0))
                        rec['ba_model_finite'] = (c2.coverage(d['I_cov_beta_m'][ok][fin_all]) if fin_all.any()
                                                  else dict(releases=0))
                    else:
                        rec['beta_excluded_reason'] = (f"beta* not identified: lambda_min/lambda_max of Z'Z/N = "
                                                       f"{dg['lmin_over_lmax']:.2e}" + (f", zero columns {dg['zero_columns']}"
                                                                                        if dg['zero_columns'] else ''))
                if dg['identified']:
                    both = ok & np.isfinite(d['ols_err']).all(axis=1) & np.isfinite(d[f'{r}_est_err']).all(axis=1)
                    e2 = np.sum(d[f'{r}_est_err'][both][:, 1:] ** 2, axis=1)
                    o2 = np.sum(d['ols_err'][both][:, 1:] ** 2, axis=1)
                    rec['slope_rmse_ratio_vs_ols'] = list(c2.rmse_ratio_se(e2, o2)) if both.sum() > 2 else None
                    rec['slope_se2_robust_vs_ols'] = c2.robust_ratio(e2, o2) if both.sum() > 2 else None
                old = v2.get((nm, float(eps)))
                if r == 'I' and old is not None and old['wald'].get('releases', 0) > 0:
                    rec['two_stage_I_v2'] = dict(wald=old['wald']['coverage'], wald_se=old['wald']['se'],
                                                 ridge_on=old['ridge_on'][0], sigma2=old['sigma2'])
                cells.append(rec)
    nc, zb, flags = c1.bands(cells)
    per_ds = []
    for nm in NAMES:
        for r in c1.RULES:
            cc = [c for c in cells if c['dataset'] == nm and c['rule'] == r and c['wald'].get('releases', 0) > 0]
            if not cc:
                continue
            m = float(np.mean([c['wald']['coverage'] for c in cc]))
            se = float(math.sqrt(sum(c['wald']['se'] ** 2 for c in cc)) / len(cc))
            se0 = float(math.sqrt(sum(c['wald']['se_at_target'] ** 2 for c in cc)) / len(cc))
            per_ds.append(dict(dataset=nm, rule=r, N=cc[0]['N'], p=cc[0]['p'], wald_mean=m, se=se,
                               z=(m - c1.TARGET) / se0, identified=cc[0]['diagnostics']['identified'],
                               ridge_on=[c['ridge_on'][0] for c in cc], refused=[c['refused'][0] for c in cc],
                               ba_g_cov_min=min([c['ba_guaranteed']['coverage'] for c in cc
                                                 if c.get('ba_guaranteed', {}).get('releases', 0) > 0], default=None)))
    out = dict(design=__doc__.split('\n\n')[1:3], settings=c1.settings(), delta=c1.DELTA, eps=c1.EPS,
               target=c1.TARGET, Bboot=c1.BBOOT, n_cells=nc, z_bonferroni=zb, cells=cells, per_dataset=per_ds,
               flags_outside95=flags, n_outside95=len(flags), n_outside95_expected=0.05 * nc,
               n_outside95_below=sum(f['side'] == 'below' for f in flags),
               n_outside_bonferroni=sum(f['outside_bonferroni'] for f in flags),
               n_outside_bonferroni_below=sum(f['outside_bonferroni'] and f['side'] == 'below' for f in flags),
               total_refused=sum(round(c['refused'][0] * c['reps']) for c in cells),
               total_failed_replicates=sum(c['failed'] for c in cells if c['rule'] == 'I'),
               total_ols_linalg_errors=sum(c['ols_linalg_errors'] for c in cells if c['rule'] == 'I'))
    c1.save_json(out, OUT)
    print('wrote', OUT)
    for c in cells:
        w = c['wald']
        if w.get('releases', 0) == 0:
            print(f"{c['dataset']:13s} eps={c['eps']:g} {c['rule']}: no accepted release")
            continue
        line = (f"{c['dataset']:13s} N={c['N']:6d} p={c['p']:3d} eps={c['eps']:3g} {c['rule']} "
                f"ridge={c['ridge_on'][0]:.2f} ref={c['refused'][0]:.3f} Wald={w['coverage']:.4f}+-{w['se']:.4f} "
                f"z={w['z']:+.2f}")
        if c['rule'] == 'I':
            line += f" fin={c['ba_finite_share'][0]:.2f}"
            if 'ba_guaranteed' in c:
                line += (f" BAg={c['ba_guaranteed']['coverage']:.3f}"
                         f" BAm|fin={c['ba_model_finite'].get('coverage', float('nan')):.3f}")
            if 'two_stage_I_v2' in c:
                line += f" [2-stage I: {c['two_stage_I_v2']['wald']:.4f}]"
        print(line + ('  <-- outside 95% band' if w.get('outside95') else ''))
    print(f"outside 95% band: {len(flags)} of {nc} (expected {0.05 * nc:.1f}; below {out['n_outside95_below']}); "
          f"Bonferroni: {out['n_outside_bonferroni']} (below {out['n_outside_bonferroni_below']}); "
          f"refused {out['total_refused']}, failed {out['total_failed_replicates']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--datasets', nargs='+')
    r.add_argument('--eps', type=float, nargs='+')
    r.add_argument('--reps', type=int, default=400)
    r.add_argument('--reps-gas', type=int, default=100)
    r.add_argument('--workers', type=int, default=3)
    r.add_argument('--force', action='store_true')
    sub.add_parser('summarize')
    a = ap.parse_args()
    cmd_run(a) if a.cmd == 'run' else summarize()


if __name__ == '__main__':
    main()

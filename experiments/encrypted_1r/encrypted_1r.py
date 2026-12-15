"""Encrypted validation of the one-release schedule (Agreement.releases = 'one'; implementation/ONE_RELEASE.md).

Plan of record: reports/encrypted_1r/PREREGISTRATION.md (committed before any counted run).
Modelled on experiments/encrypted_v2/encrypted_v2.py, whose design it reuses unchanged (that script is
pre-registered and is imported here, never modified): fixed design X of synthetic(16384, 12000, 11000, 10000,
seed=11), fresh outcome noise per run, targets theta_lambda (the run's own lambda) and beta* (fixed).

The protocol runs with releases='one': ONE release of every O-dependent entry at sigma_one carrying the whole
rho_run; R applies the stage-1 rule (sigma_1 = sigma_2 = sigma_one), the gate and the inference to that release.

    python experiments/encrypted_1r/encrypted_1r.py design                     # plaintext regime check (no runs)
    python experiments/encrypted_1r/encrypted_1r.py run --cfg I2 --reps N [--smoke]
    python experiments/encrypted_1r/encrypted_1r.py plain --cfg I2 --reps 10000 [--smoke]
    python experiments/encrypted_1r/encrypted_1r.py summarize [--smoke]

--smoke writes to experiments/_work/encrypted_1r/ (never counted, never in reports/).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
for _p in (os.path.join(ROOT, 'experiments', 'encrypted_v2'), os.path.join(ROOT, 'experiments', 'v2_stats')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import encrypted_v2 as E2  # noqa: E402  (dataset, outcome, targets, jsonl, coverage and noise statistics)
from encrypted_v2 import mc, cs, ev, dp, solve, em  # noqa: E402
from vfr import common as VC  # noqa: E402
from vfr import protocol  # noqa: E402

REPORT = os.path.join(ROOT, 'reports', 'encrypted_1r')
SMOKE = os.path.join(ROOT, 'experiments', '_work', 'encrypted_1r')

SEED = 20261214
P, DA = E2.P, E2.DA
CFG = {'I2': ('I', 2.0), 'I8': ('I', 8.0), 'P1': ('P', 1.0)}
ID = {'I2': 11, 'I8': 12, 'P1': 13}         # distinct from encrypted_v2's 1, 2, 3
REPS = {'I2': 160, 'I8': 160, 'P1': 60}     # pre-registered counts (PREREGISTRATION.md)
MAX_RETRY = 2                               # a crashed run k is retried at most twice with the same seeds
PREREG = os.path.join('reports', 'encrypted_1r', 'PREREGISTRATION.md')
PLAIN_REPS = 10000
TARGET_THETA, TARGET_BETA = E2.TARGET_THETA, E2.TARGET_BETA
ABS_TOL, REL_TOL = E2.ABS_TOL, E2.REL_TOL


def raw_dir(smoke):
    d = os.path.join(SMOKE if smoke else REPORT, 'raw')
    os.makedirs(d, exist_ok=True)
    return d


def agreement(cfg, meta, b):
    name, eps = CFG[cfg]
    return dataclasses.replace(em.agreement(name, eps, meta, b), releases='one')


def calibration(ag):
    ck = VC.make_ckks(VC.CKKSParams())
    qs = list(ck.qs)
    return dp.calibrate(ag, ck.N, qs[2], qs[3], qs[0] * qs[1], VC.gadget_constants(ck))


def sigmas(cal):
    rel = cal['releases']
    s = rel['2']['sigma_slot']
    return dict(sigma=s, sigma_yy=s if cal['joint'] else rel['y']['sigma_slot'])


# ------------------------------------------------------------------------------------------- design check
def cmd_design(a):
    """Plaintext regime check of the design (no encrypted run): per configuration, over 200 one-release draws,
    the fraction with the ridge on, with Psi = Pi_O, with L_hat > 0, with a finite bias-aware interval, and the
    gate's minimum; sigma_one against the simulations' sigma_2 sqrt(1 - f1)."""
    dR_, dO_, b, meta, mu_O, Z, oidx, pop = E2.dataset()
    G, beta_star = E2.targets(Z, oidx, mu_O, pop)
    out = {}
    for cfg, (name, eps) in CFG.items():
        ag = agreement(cfg, meta, b)
        cal = calibration(ag)
        sg = sigmas(cal)
        st = mc.setting(name)
        two = calibration(dataclasses.replace(ag, releases='two'))
        sim = two['releases']['2']['sigma_slot'] * math.sqrt(1 - st['f1'])
        rng = np.random.default_rng([SEED, ID[cfg], 7])
        R = 200
        E, f, g = ev.stage2_noise(P, DA, dict(sigma2=sg['sigma'], sigma_yy=sg['sigma_yy']), rng, R)
        s1 = cs.stage1_vec(G[None] + E, DA, sg['sigma'], sg['sigma'], st)
        so = ev.stage2_solve(G[None] + E, np.zeros((R, P)) + f, s1['lam'], s1['Psi'], sg['sigma'])
        out[cfg] = dict(eps=eps, setting=name, sigma_one=sg['sigma'], sigma_sim=sim, n_rel=cal['n_rel'],
                        joint=cal['joint'], kappa=cal['kappa'], ridge_on=float(np.mean(s1['lam'] > 0)),
                        psi_O=float(np.mean(s1['kind'] == 'O')), Lhat_pos=float(np.mean(s1['L_hat'] > 0)),
                        gate_min=float(so['gate'].min()), refused=float(so['refused'].mean()))
    print(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------------------------------- encrypted runs
def raw_path(cfg, smoke):
    return os.path.join(raw_dir(smoke), f'encrypted_{cfg}.jsonl')


def preregistered():
    """True iff the pre-registration is a tracked file at HEAD (git ls-files --error-unmatch)."""
    import subprocess
    r = subprocess.run(['git', '-C', ROOT, 'ls-files', '--error-unmatch', PREREG], capture_output=True)
    return r.returncode == 0 and os.path.exists(os.path.join(ROOT, PREREG))


def crash_path(cfg, smoke):
    return os.path.join(raw_dir(smoke), f'crashes_{cfg}.jsonl')


def cmd_run(a):
    name, eps = CFG[a.cfg]
    head, dirty = E2.git_state()
    if not a.smoke:                                  # counted runs: committed code and plan, pre-registered counts
        if dirty or dirty is None or head is None:
            raise SystemExit(f'refused: uncommitted tracked changes or no git state ({dirty!r})')
        if not preregistered():
            raise SystemExit(f'refused: {PREREG} is missing or untracked')
        if a.reps > REPS[a.cfg]:
            raise SystemExit(f'refused: --reps {a.reps} exceeds the pre-registered {REPS[a.cfg]} for {a.cfg}')
    dR_, dO_, b, meta, mu_O, Z, oidx, pop = E2.dataset()
    G, beta_star = E2.targets(Z, oidx, mu_O, pop)
    ag = agreement(a.cfg, meta, b)
    path = raw_path(a.cfg, a.smoke)
    prev = E2.read_jsonl(path, repair=True)
    if [r['k'] for r in prev] != list(range(len(prev))):
        raise RuntimeError(f'{path}: run indices are not 0..{len(prev) - 1}')
    if not a.smoke:                                  # resume only at the same commit, from a clean tree
        bad = [r['k'] for r in prev if r.get('git_head') != head or (r.get('git_dirty') or '') != '']
        if bad:
            raise SystemExit(f'refused: records {bad[:5]}... were made at another git head or a dirty tree')
    iu = np.triu_indices(P)
    mask = np.ones((P, P), bool)
    mask[:DA, :DA] = False
    sel = mask[iu]
    ents = VC.entries(4, 6, True)
    used2 = [e['slot'] for e in VC.release_entries(ents, 2)]
    for k in range(len(prev), a.reps):
        ent = [SEED, ID[a.cfg], 9 if a.smoke else 0, k]
        y = E2.outcome(mu_O, pop, ent)
        dO_k = dict(dO_, y=y)
        yc = y[oidx]
        c, yy = Z.T @ yc, float(yc @ yc)
        solve_seed = (10 ** 6) * ID[a.cfg] + k + (500000 if a.smoke else 0)
        R = err = None
        wall = 0.0
        crashes = [r for r in E2.read_jsonl(crash_path(a.cfg, a.smoke)) if r['k'] == k]
        for attempt in range(len(crashes), MAX_RETRY + 1):     # first attempt plus at most MAX_RETRY retries
            with tempfile.TemporaryDirectory() as td:
                t0 = time.time()
                try:
                    R, O = protocol.run(ag, VC.CKKSParams(), dR_, dO_k, dict(omp_threads=1, solve_seed=solve_seed),
                                        dict(omp_threads=1, ledger_path=os.path.join(td, 'ledger.json')))
                    err = None
                except Exception as exc:  # noqa: BLE001  (crash or timeout: logged, same k and seeds again)
                    R, err = None, repr(exc)[-4000:]
                wall = time.time() - t0
            if R is not None:
                break
            with open(crash_path(a.cfg, a.smoke), 'a') as fh:
                fh.write(json.dumps(dict(k=k, attempt=attempt, error=err, git_head=head, wall=wall,
                                         time=time.strftime('%Y-%m-%d %H:%M:%S'))) + '\n')
            print(f"[{a.cfg}] run {k}: crashed (attempt {attempt})", flush=True)
        base = dict(cfg=a.cfg, smoke=bool(a.smoke), k=k, seed_entropy=ent, solve_seed=solve_seed, setting=name,
                    eps=eps, releases='one', wall=wall, git_head=head, git_dirty=dirty, c=c.tolist(), yy=yy)
        if R is None:                                # crashed 1 + MAX_RETRY times: recorded, the chain goes on
            rec = dict(base, crashed=True, refused=True, release_refused=True,
                       refusal_reason=f'crashed {MAX_RETRY + 1} times: {err}')
        elif 'stage1' not in R:                      # a release refused by O: a result, never re-run
            rec = dict(base, refused=True, release_refused=True, refusal_reason=str(R.get('refused')))
        else:
            assert R['joint'] and R['n'] == E2.N_MATCHED and R['G1'] is None and R['releases'] == 'one'
            res = R['result'] or {}
            s1, sg = R['stage1'], R['sigma']
            z2 = np.concatenate([((np.asarray(R['G2']) - G)[iu][sel]) / sg['2'], (np.asarray(R['c2']) - c) / sg['2']])
            zyy = (float(R['yy']) - yy) / sg['2']
            th_lam = np.linalg.solve(G + s1['lam'] * np.asarray(s1['Psi']), c)
            arr = lambda key: np.asarray(res[key]).tolist() if key in res else None   # noqa: E731
            rec = dict(base, release_refused=False, refusal_reason=None, n=R['n'], n_rel=R['calibration']['n_rel'],
                       lam=float(s1['lam']), kind=s1['kind'], L_hat=float(s1['L_hat']), r1=float(s1['r1']),
                       sigma=sg, refused=bool(res.get('refused', True)), gate=res.get('theta_hat_gate'),
                       theta_lam=th_lam.tolist(), theta=arr('theta'), half_theta=arr('half_theta'),
                       half_beta_g=arr('half_beta_guaranteed'), half_beta_m=arr('half_beta_model'),
                       interval_labels=res.get('interval_labels'), z_stage2=z2.tolist(), z_yy=zyy,
                       A_exact=bool(np.allclose(np.asarray(R['G2'])[:DA, :DA], G[:DA, :DA], rtol=1e-9, atol=1e-6)),
                       slots={'2': em.slot_stats(R['decoded']['2'], used2, sg['2'])},
                       log2_Omega_f=math.log2(R['Omega_f']), timings_O=O['timings'].get('aggregate'))
        with open(path, 'a') as fh:
            fh.write(json.dumps(ev.jsonable(rec)) + '\n')
        print(f"[{a.cfg}{' smoke' if a.smoke else ''}] run {k}: {wall:.1f}s", flush=True)   # no results printed


# ------------------------------------------------------------------------------------------- plaintext replicates
def plain_releases(cfg, reps, Bboot=mc.BBOOT):
    """reps plaintext replicates of the same design and the one-release mechanism: fresh outcomes (plaintext seed
    stream), one release at the encrypted runs' calibrated sigma_one (dp.calibrate with releases='one'), the rule
    on that release (scommon.stage1_vec), R's inference (solve.stage2_infer, sigma_bar^2 = B_y^2)."""
    name, eps = CFG[cfg]
    dR_, dO_, b, meta, mu_O, Z, oidx, pop = E2.dataset()
    G, beta_star = E2.targets(Z, oidx, mu_O, pop)
    st = mc.setting(name)
    sg = sigmas(calibration(agreement(cfg, meta, b)))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, ID[cfg], 1, 10 ** 6]))
    E, f, g = ev.stage2_noise(P, DA, dict(sigma2=sg['sigma'], sigma_yy=sg['sigma_yy']), rng, reps)
    s1 = cs.stage1_vec(G[None] + E, DA, sg['sigma'], sg['sigma'], st)
    keys = ('lam', 'L_hat', 'refused', 'theta', 'theta_lam', 'half_theta', 'half_beta_g', 'half_beta_m', 'kindO')
    out = {k: [] for k in keys}
    nanv = np.full(P, np.nan)
    for r in range(reps):
        y = E2.outcome(mu_O, pop, [SEED, ID[cfg], 1, r])
        yc = y[oidx]
        c, yy = Z.T @ yc, float(yc @ yc)
        sd = dict(lam=s1['lam'][r], Psi=s1['Psi'][r], L_hat=s1['L_hat'][r])
        res = solve.stage2_infer(G + E[r], c + f[r], yy + g[r], E2.N_MATCHED, DA, sd, sg['sigma'], sg['sigma_yy'],
                                 b['B_y'], st['alpha'], st['alpha_L'], st['alpha_U'], np.inf,
                                 np.random.default_rng([SEED, ID[cfg], 2, r]), Bboot=Bboot, intervals=st['intervals'],
                                 sigma_bar2=b['B_y'] ** 2)
        out['lam'].append(float(s1['lam'][r]))
        out['L_hat'].append(float(s1['L_hat'][r]))
        out['kindO'].append(bool(s1['kind'][r] == 'O'))
        out['refused'].append(bool(res['refused']))
        out['theta_lam'].append(np.linalg.solve(G + s1['lam'][r] * s1['Psi'][r], c))
        out['theta'].append(res.get('theta', nanv))
        for k, rk in (('half_theta', 'half_theta'), ('half_beta_g', 'half_beta_guaranteed'),
                      ('half_beta_m', 'half_beta_model')):
            out[k].append(res.get(rk, nanv) if st['intervals'] else nanv)
    out = {k: np.asarray(v) for k, v in out.items()}
    out['sigma'] = np.array([sg['sigma'], sg['sigma_yy']])
    out['beta_star'] = beta_star
    out['reps'] = np.array(reps)
    out['git_head'] = np.array(E2.git_state()[0] or '')
    out['git_dirty'] = np.array(E2.git_state()[1] or '')
    out['noise_entropy'] = np.array([SEED, ID[cfg], 1, 10 ** 6])
    out['outcome_entropy_prefix'] = np.array([SEED, ID[cfg], 1])
    out['boot_entropy_prefix'] = np.array([SEED, ID[cfg], 2])
    return out


def cmd_plain(a):
    t0 = time.time()
    o = plain_releases(a.cfg, a.reps)
    np.savez_compressed(os.path.join(raw_dir(a.smoke), f'plain_{a.cfg}.npz'), **o)
    print(f'[{a.cfg}] {a.reps} plaintext replicates in {time.time() - t0:.0f}s', flush=True)


# ------------------------------------------------------------------------------------------- analysis
def reproduce(runs, G, b, st):
    """Each run's decrypted release rebuilt from its recorded noise: (i) through R's functions (solve.stage1_rule
    with sigma_1 = sigma_2 = sigma_one, solve.stage2_infer with the run's solve seed): lambda, theta, the gate
    decision and the Wald half-widths must come back to ABS_TOL + REL_TOL |run|; (ii) through the plaintext
    one-release estimator experiments/v2_stats/common2.py ssp1_estimate (an independent implementation of the rule
    and the solve) fed the same noise: lambda, Psi and theta."""
    import common2 as c2
    iu = np.triu_indices(P)
    mask = np.ones((P, P), bool)
    mask[:DA, :DA] = False
    sel = mask[iu]

    def noise(z, s):
        M = np.zeros((P, P))
        vals = np.zeros(len(sel))
        vals[sel] = np.asarray(z) * s
        M[iu] = vals
        return M + np.triu(M, 1).T

    def sc(x, ref):
        x, ref = np.asarray(x, float), np.asarray(ref, float)
        return float(np.max(np.abs(x - ref) / (ABS_TOL + REL_TOL * np.abs(ref))))

    class Replay:
        def __init__(self, arrays):
            self.q = list(arrays)

        def standard_normal(self, size=None):
            return np.array(self.q.pop(0), float)
    err = dict(lam=0.0, theta=0.0, half_theta=0.0, ssp1_lam=0.0, ssp1_theta=0.0)
    agree = dict(replayed=0, refusal_agree=0, refusal_disagree=0, ssp1_kind_disagree=0, release_refused=0)
    for r in runs:
        if r.get('release_refused'):
            agree['release_refused'] += 1
            continue
        agree['replayed'] += 1
        s = r['sigma']['2']
        z2 = np.asarray(r['z_stage2'])
        E = noise(z2[:51], s)
        G2 = G + E
        c2v = np.asarray(r['c']) + z2[51:] * s
        yy2 = r['yy'] + r['z_yy'] * s
        S1 = solve.stage1_rule(G2, DA, s, s, st['alpha_L'], st['theta_star'], st['kappa_Psi'], r1_mode=st['r1_mode'])
        res = solve.stage2_infer(G2, c2v, yy2, r['n'], DA, S1, s, s, b['B_y'], st['alpha'], st['alpha_L'],
                                 st['alpha_U'], np.inf, np.random.default_rng(r['solve_seed']),
                                 intervals=st['intervals'], sigma_bar2=b['B_y'] ** 2)
        err['lam'] = max(err['lam'], sc(S1['lam'], r['lam']))
        if bool(res['refused']) == bool(r['refused']):
            agree['refusal_agree'] += 1
        else:
            agree['refusal_disagree'] += 1
            continue
        if not res['refused']:
            err['theta'] = max(err['theta'], sc(res['theta'], r['theta']))
            if st['intervals']:
                err['half_theta'] = max(err['half_theta'], sc(res['half_theta'], r['half_theta']))
        # (ii) the plaintext one-release estimator on the same noise (cal so that its sigma is sigma_one)
        cal = dict(joint=True, sigma2=s / math.sqrt(1 - st['f1']), sigma_yy=s)
        so = c2.ssp1_sigmas(cal, st)['sigma']
        rp = Replay([np.triu(E, 1)[None] / so, np.diag(E)[None] / so, (z2[51:] * s)[None] / so,
                     np.array([r['z_yy'] * s]) / so])
        o = c2.ssp1_estimate(G[None], np.asarray(r['c'])[None], np.array([r['yy']]), DA, cal, st, rp)
        err['ssp1_lam'] = max(err['ssp1_lam'], sc(o['s1']['lam'][0], r['lam']))
        if o['s1']['kind'][0] != r['kind']:
            agree['ssp1_kind_disagree'] += 1
        if not r['refused']:
            err['ssp1_theta'] = max(err['ssp1_theta'], sc(o['theta_raw'][0], r['theta']))
    return dict(scaled_error=err, abs_tol=ABS_TOL, rel_tol=REL_TOL, **agree)


def load_runs(cfg, smoke, check=True):
    runs = E2.read_jsonl(raw_path(cfg, smoke))
    if check and not smoke:
        ks = [r['k'] for r in runs]
        if ks != list(range(REPS[cfg])):
            raise RuntimeError(f'{cfg}: run indices are not 0..{REPS[cfg] - 1} (have {len(ks)} records)')
        heads = sorted(set(r.get('git_head') for r in runs))
        if len(heads) != 1 or heads[0] is None:
            raise RuntimeError(f'{cfg}: runs come from git heads {heads}')
        if any((r.get('git_dirty') is None) or r['git_dirty'] != '' for r in runs):
            raise RuntimeError(f'{cfg}: some runs were made with uncommitted tracked changes')
    return runs


def summarize_cfg(cfg, G, beta_star, b, plain, smoke):
    from scipy import stats
    runs = load_runs(cfg, smoke)
    rel = [r for r in runs if not r.get('release_refused')]
    name, eps = CFG[cfg]
    st = mc.setting(name)
    ok = [r for r in rel if not r['refused']]
    for r in rel:
        if abs(r['sigma']['2'] / plain['sigma'][0] - 1) >= 1e-9:
            raise RuntimeError(f"{cfg} run {r['k']}: sigma {r['sigma']} differs from the comparator's {plain['sigma']}")
    out = dict(cfg=cfg, setting=name, eps=eps, runs=len(runs), crashed=int(sum(bool(r.get('crashed')) for r in runs)),
               release_refused=len(runs) - len(rel),
               gate_refused=len(rel) - len(ok), refusal_reasons=[r['refusal_reason'] for r in runs if r.get('release_refused')],
               n_rel=sorted(set(r.get('n_rel') for r in rel)),
               wall=dict(median=float(np.median([r['wall'] for r in runs])), total_h=float(sum(r['wall'] for r in runs) / 3600)),
               A_exact_psi_matching=all(r['A_exact'] for r in rel), reproduced=reproduce(runs, G, b, st),
               ridge_on_runs=int(sum(r['lam'] > 0 for r in rel)), psiO_runs=int(sum(r['kind'] == 'O' for r in rel)),
               Lhat_pos_runs=int(sum(r['L_hat'] > 0 for r in rel)))
    pl_ok = ~plain['refused']
    out['plain'] = dict(reps=int(plain['lam'].size), refused=int(plain['refused'].sum()),
                        ridge_on=float(np.mean(plain['lam'] > 0)), Lhat_pos=float(np.mean(plain['L_hat'] > 0)))
    if st['intervals'] and ok:
        th = np.array([r['theta'] for r in ok])
        tl = np.array([r['theta_lam'] for r in ok])
        ht = np.array([r['half_theta'] for r in ok])
        hg = np.array([r['half_beta_g'] for r in ok])
        hm = np.array([r['half_beta_m'] for r in ok])
        off = np.array([r['lam'] == 0 for r in ok])
        out['H1_wald_theta_lambda'] = E2.cov_block(np.abs(th - tl) <= ht, TARGET_THETA)
        out['H2_bias_aware_beta_star'] = E2.cov_block(np.abs(th - beta_star[None]) <= hg, TARGET_BETA)
        out['H2_ridge_off_runs'] = int(off.sum())
        if off.any():
            out['H2_bias_aware_ridge_off'] = E2.cov_block((np.abs(th - beta_star[None]) <= hg)[off], TARGET_BETA)
        if (~off).any():
            out['descr_bias_aware_ridge_on'] = E2.cov_block((np.abs(th - beta_star[None]) <= hg)[~off], TARGET_BETA)
        out['descr_bias_aware_model'] = E2.cov_block(np.abs(th - beta_star[None]) <= hm, TARGET_BETA)
        out['H2_finite_fraction'] = float(np.isfinite(hg).mean())
        pth, ptl = plain['theta'][pl_ok], plain['theta_lam'][pl_ok]
        pc = E2.cov_block(np.abs(pth - ptl) <= plain['half_theta'][pl_ok], TARGET_THETA)
        pg = E2.cov_block(np.abs(pth - beta_star[None]) <= plain['half_beta_g'][pl_ok], TARGET_BETA)
        out['plain'].update(wald=pc, beta_g=pg)
        d = out['H1_wald_theta_lambda']['coverage'] - pc['coverage']
        se = math.hypot(out['H1_wald_theta_lambda']['mc_se_clustered'], pc['mc_se_clustered'])
        out['H4_wald_enc_minus_plain'] = dict(diff=d, mc_se=se, ci95=(d - 1.959964 * se, d + 1.959964 * se))
    z2 = np.concatenate([np.append(r['z_stage2'], r['z_yy']) for r in rel]) if rel else np.zeros(0)
    if rel:
        out['H3_noise'] = dict(release=E2.sd_test(z2, 1 - 0.05 / 3), ks_p=float(stats.kstest(z2, 'norm').pvalue))
        mu = np.array([r['slots']['2']['mean'] for r in rel])
        nn = np.array([r['slots']['2']['n'] for r in rel])
        sdv = np.array([r['slots']['2']['sd'] for r in rel])
        pv = float(np.sum(nn * (sdv ** 2 + mu ** 2)) / nn.sum())
        out['H3_noise_all_slots'] = dict(values=int(nn.sum()), mean=float(np.sum(mu * nn) / nn.sum()),
                                         mean_mc_se=float(1 / math.sqrt(nn.sum())), sd=math.sqrt(pv),
                                         sd_mc_se=float(math.sqrt(pv) / math.sqrt(2 * nn.sum())))
        lam_e = np.array([r['lam'] for r in rel])
        out['H4_lambda'] = dict(ks=E2.ks2(lam_e, plain['lam']), enc_median=float(np.median(lam_e)),
                                plain_median=float(np.median(plain['lam'])))
    if ok:
        th = np.array([r['theta'] for r in ok])
        pth = plain['theta'][pl_ok]
        kss = [E2.ks2(th[:, j], pth[:, j]) for j in range(P)]
        out['H4_theta'] = dict(per_coef=kss, bonferroni_p=float(min(1.0, P * min(k['p'] for k in kss))))
    return out


def verdicts(r):
    """The acceptance rules of PREREGISTRATION.md, applied mechanically."""
    v = {}
    if 'H1_wald_theta_lambda' in r:
        h = r['H1_wald_theta_lambda']
        v['H1a_pooled_not_below'] = h['ci95_clustered'][1] >= TARGET_THETA
        v['H1b_pooled_within_band'] = 0.94 <= h['coverage'] <= 0.97
        v['H1c_no_coef_below'] = h['per_coef_sig_below_bonferroni'] == 0
        if r['cfg'] == 'I8' and 'H2_bias_aware_ridge_off' in r:          # S11b: ridge off
            g = r['H2_bias_aware_ridge_off']
            v['H2a_pooled_not_below'] = g['cp95_naive'][1] >= TARGET_BETA and g['ci95_clustered'][1] >= TARGET_BETA
            v['H2b_no_coef_below'] = g['per_coef_sig_below_bonferroni'] == 0
        d = r['H4_wald_enc_minus_plain']
        v['H4c_coverage_matches_plain'] = d['ci95'][0] <= 0 <= d['ci95'][1]
    if 'H3_noise' in r:
        n = r['H3_noise']['release']
        v['H3_sd_ci_contains_1'] = n['ci'][0] <= 1 <= n['ci'][1]
        v['H3_mean_ok'] = abs(n['mean_z']) <= 2.394                   # two-sided 0.05/3
        v['H3_slots_sd_band'] = abs(r['H3_noise_all_slots']['sd'] - 1) <= 0.003
        v['H3_slots_mean_band'] = abs(r['H3_noise_all_slots']['mean']) <= 0.003
        v['H4a_lambda_ks'] = r['H4_lambda']['ks']['p'] >= 0.01
    if 'H4_theta' in r:
        v['H4b_theta_ks_bonferroni'] = r['H4_theta']['bonferroni_p'] >= 0.01
    rp = r['reproduced']
    v['H4d_reproduced'] = (max(rp['scaled_error'].values()) <= 1.0 and rp['refusal_disagree'] == 0
                           and rp['ssp1_kind_disagree'] == 0)
    v['H4e_no_gate_refusal'] = r['gate_refused'] == 0                 # Lemma S11a(b): the gate never refuses
    v['H4f_n_rel_one'] = r['n_rel'] in ([1], [])
    return {k: bool(x) for k, x in v.items()}


def cmd_summarize(a):
    dR_, dO_, b, meta, mu_O, Z, oidx, pop = E2.dataset()
    G, beta_star = E2.targets(Z, oidx, mu_O, pop)
    out = dict(design=meta, beta_star=beta_star.tolist(), results={}, verdicts={}, smoke=bool(a.smoke))
    for cfg in CFG:
        pp = os.path.join(raw_dir(a.smoke), f'plain_{cfg}.npz')
        if not os.path.exists(pp):
            if a.smoke:
                continue
            raise FileNotFoundError(f'{pp}: run `encrypted_1r.py plain --cfg {cfg}` first')
        plain = dict(np.load(pp))
        if not a.smoke:
            if plain['lam'].size != PLAIN_REPS or int(plain.get('reps', -1)) != PLAIN_REPS:
                raise RuntimeError(f'{pp}: {plain["lam"].size} replicates, {PLAIN_REPS} pre-registered')
            if (list(plain.get('noise_entropy', [])) != [SEED, ID[cfg], 1, 10 ** 6]
                    or list(plain.get('outcome_entropy_prefix', [])) != [SEED, ID[cfg], 1]
                    or list(plain.get('boot_entropy_prefix', [])) != [SEED, ID[cfg], 2]):
                raise RuntimeError(f'{pp}: seed entropies differ from the pre-registration')
            heads = {r.get('git_head') for r in load_runs(cfg, a.smoke, check=False)}
            if str(plain.get('git_head')) not in heads or len(heads) != 1 or str(plain.get('git_dirty', 'x')) != '':
                raise RuntimeError(f'{pp}: made at git head {plain.get("git_head")}, runs at {heads}, or dirty')
        out.setdefault('plain_provenance', {})[cfg] = dict(git_head=str(plain.get('git_head')),
                                                           reps=int(plain.get('reps', plain['lam'].size)))
        if not load_runs(cfg, a.smoke, check=False):
            continue
        r = summarize_cfg(cfg, G, beta_star, b, plain, a.smoke)
        out['results'][cfg] = r
        out['verdicts'][cfg] = verdicts(r)
    out['overall'] = E2.rollup(out['verdicts'])
    dst = os.path.join(SMOKE if a.smoke else REPORT, 'results.json')
    ev.save_json(out, dst)
    print(json.dumps(ev.jsonable(out['verdicts']), indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('design')
    r = sub.add_parser('run')
    r.add_argument('--cfg', required=True, choices=list(CFG))
    r.add_argument('--reps', type=int, required=True)
    r.add_argument('--smoke', action='store_true')
    p_ = sub.add_parser('plain')
    p_.add_argument('--cfg', required=True, choices=list(CFG))
    p_.add_argument('--reps', type=int, default=PLAIN_REPS)
    p_.add_argument('--smoke', action='store_true')
    s = sub.add_parser('summarize')
    s.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    {'design': cmd_design, 'run': cmd_run, 'plain': cmd_plain, 'summarize': cmd_summarize}[a.cmd](a)


if __name__ == '__main__':
    main()

"""Pre-registered encrypted coverage replication with the single-key CKKS implementation (DEVIATIONS A27).

Protocol of record: reports/encrypted_v2/PREREGISTRATION.md (committed before any counted run).  This script only
implements what is written there; nothing in it may be changed after the counted runs start except to fix a crash
(which would be logged in reports/encrypted_v2/README.md).

Design.  Fixed design X, fresh outcomes.  The features, identities, register (12,000 rows padded to 16,384) and
cohort (11,000, of whom 10,000 matched) are the synthetic dataset of every earlier encrypted check (vfr/data.py
synthetic(), seed 11; reproduced here draw for draw, the only addition being that the noise-free mean of each row's
outcome is kept).  Each run draws fresh outcome noise for O's rows, y_i = clip(mu_i + sd e_i, +-B_y), from its own
seed, so that

  * theta_lambda = (G + lambda Psi)^{-1} c of the run's own data is the target of the Wald interval (H1), and
  * beta*(X) = G^{-1} Z' E[y~ | X], the projection coefficient of the clipped outcome given the design, is a FIXED
    target of the bias-aware interval (H2) across runs (E[clip(m + sd e)] in closed form for Gaussian e).

Configurations: I2 (setting I, eps 2, ridge on), I8 (setting I, eps 8, ridge off), P1 (setting P, eps 1; no
intervals).  Seeds: outcome noise of encrypted run k of configuration c: SeedSequence([20261213, ID[c], 0, k]);
R's solve (bootstrap) seed: 20261213 * 0 + 10**6 * ID[c] + k; plaintext replicate r: SeedSequence([20261213, ID[c],
1, r]).  The protocol's own randomness (keys, encryption errors, eta) comes from the OS CSPRNG and is not seeded.

    python experiments/encrypted_v2/encrypted_v2.py run --cfg I2 --reps N [--pilot]
    python experiments/encrypted_v2/encrypted_v2.py plain --cfg I2 --reps 10000
    python experiments/encrypted_v2/encrypted_v2.py summarize
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'v31_more'))
import mcommon as mc  # noqa: E402
from mcommon import cs, ev, dp, solve  # noqa: E402
import encrypted_more as em  # noqa: E402  (slot_stats, mean_tests, agreement, git_head)
from vfr import common as VC  # noqa: E402
from vfr import data, protocol  # noqa: E402

REPORT = os.path.join(ROOT, 'reports', 'encrypted_v2')
RAW = os.path.join(REPORT, 'raw')
os.makedirs(RAW, exist_ok=True)

SEED = 20261213
P, DA = 11, 5
N_MATCHED, X_SEED, SLOTS = 10000, 11, 8192
CFG = {'I2': ('I', 2.0), 'I8': ('I', 8.0), 'P1': ('P', 1.0)}
ID = {'I2': 1, 'I8': 2, 'P1': 3}
TARGET_THETA = 0.955      # per-coefficient level 1 - alpha_CI of the Wald interval (alpha 0.05, alpha_L = alpha_U = 0.0025)
TARGET_BETA = 0.95        # guaranteed level of the bias-aware interval (1 - alpha)


# ------------------------------------------------------------------------------------------- data
def dataset():
    """data.synthetic(16384, 12000, 11000, 10000, seed=11) reproduced draw for draw, keeping the noise-free means.
    Returns data_R, data_O (original outcomes), bounds, meta, mu_O (mean of each of O's rows, data_O order),
    the matched design Z (rows in R's order) with the index of each matched row in data_O."""
    pop = data.population()
    n_scope = int(1.2 * N_MATCHED)
    n_bar = int(math.ceil(n_scope / SLOTS) * SLOTS)
    n_R = N_MATCHED + 1000
    rng = np.random.default_rng(X_SEED)
    taken = set()
    ids_m = data._ids(rng, N_MATCHED, taken)
    ids_O_only = data._ids(rng, n_scope - N_MATCHED, taken)
    ids_R_only = data._ids(rng, n_R - N_MATCHED, taken)

    def draw(n):                                   # pop.draw with the mean kept (same rng consumption)
        X = pop._features(n, rng)
        Zs = (X - pop.mu) / pop.s
        mu = Zs @ pop.beta_std
        y = mu + pop.noise_sd * rng.standard_normal(n)
        zR, zO = Zs[:, :pop.d_R], Zs[:, pop.d_R:]
        nR, nO = np.linalg.norm(zR, axis=1), np.linalg.norm(zO, axis=1)
        zR = zR * np.minimum(1.0, pop.B_R_rows / np.maximum(nR, 1e-300))[:, None]
        zO = zO * np.minimum(1.0, pop.B_O / np.maximum(nO, 1e-300))[:, None]
        y = np.clip(y, -pop.B_y, pop.B_y)
        return np.hstack([np.ones((n, 1)), zR, zO]), y, mu
    Zm, ym, mum = draw(N_MATCHED)
    Zo, yo, muo = draw(n_scope - N_MATCHED)
    Zr, _, _ = draw(n_R - N_MATCHED)
    dR = pop.d_R
    XR = np.vstack([Zm[:, 1:1 + dR], Zr[:, 1:1 + dR]])
    ids_R = ids_m + ids_R_only
    XO = np.vstack([Zm[:, 1 + dR:], Zo[:, 1 + dR:]])
    yO = np.concatenate([ym, yo])
    muO = np.concatenate([mum, muo])
    ids_O = ids_m + ids_O_only
    pR = rng.permutation(n_R)
    pO = rng.permutation(n_scope)
    data_R = dict(ids=[ids_R[i] for i in pR], X=XR[pR])
    data_O = dict(ids=[ids_O[i] for i in pO], X=XO[pO], y=yO[pO])
    mu_O = muO[pO]
    b = dict(B_R=pop.B_R, B_O=pop.B_O, B_y=pop.B_y)
    # matched design in the protocol's coordinates (both parties' clipping), as data.plaintext_stats builds it
    ps = data.plaintext_stats(data_R, data_O, b['B_R'], b['B_O'], b['B_y'])
    Omap = {i: k for k, i in enumerate(data_O['ids'])}
    lim = np.sqrt(b['B_R'] ** 2 - 1)
    XRa = np.asarray(data_R['X'], float)
    XRc = XRa * np.minimum(1.0, lim / np.maximum(np.linalg.norm(XRa, axis=1), 1e-300))[:, None]
    XOa = np.asarray(data_O['X'], float)
    XOc = XOa * np.minimum(1.0, b['B_O'] / np.maximum(np.linalg.norm(XOa, axis=1), 1e-300))[:, None]
    rows, oidx = [], []
    for k, i in enumerate(data_R['ids']):
        if i in Omap:
            rows.append(np.concatenate([[1.0], XRc[k], XOc[Omap[i]]]))
            oidx.append(Omap[i])
    Z = np.array(rows)
    oidx = np.array(oidx)
    assert np.allclose(Z.T @ Z, ps['G'], rtol=1e-12, atol=1e-8)
    assert np.allclose(Z.T @ np.clip(data_O['y'][oidx], -b['B_y'], b['B_y']), ps['c'], rtol=1e-12, atol=1e-8)
    meta = dict(n=N_MATCHED, n_scope=n_scope, n_bar_O=n_bar, n_R=n_R, x_seed=X_SEED, delta=mc.DELTA,
                noise_sd=float(pop.noise_sd), B_y=float(pop.B_y))
    return data_R, data_O, b, meta, mu_O, Z, oidx, pop


def clipped_mean(mu, sd, B):
    """E[clip(mu + sd e, -B, B)], e ~ N(0, 1)."""
    from scipy.stats import norm
    a, bb = (-B - mu) / sd, (B - mu) / sd
    return (-B * norm.cdf(a) + B * norm.sf(bb) + mu * (norm.cdf(bb) - norm.cdf(a)) + sd * (norm.pdf(a) - norm.pdf(bb)))


def outcome(mu_O, pop, ss_entropy):
    rng = np.random.default_rng(np.random.SeedSequence(ss_entropy))
    return np.clip(mu_O + pop.noise_sd * rng.standard_normal(mu_O.size), -pop.B_y, pop.B_y)


def targets(Z, oidx, mu_O, pop):
    G = Z.T @ Z
    Ey = clipped_mean(mu_O[oidx], pop.noise_sd, pop.B_y)
    return G, np.linalg.solve(G, Z.T @ Ey)


# ------------------------------------------------------------------------------------------- encrypted runs
def raw_path(cfg, pilot):
    return os.path.join(RAW, f'pilot_{cfg}.jsonl' if pilot else f'encrypted_{cfg}.jsonl')


def git_state():
    """(HEAD, porcelain status of the working tree; '' when clean)."""
    import subprocess
    try:
        dirty = subprocess.check_output(['git', '-C', ROOT, 'status', '--porcelain', '--untracked-files=no'], text=True)
    except Exception:  # noqa: BLE001
        dirty = None
    return em.git_head(), dirty


def read_jsonl(path, repair=False):
    """Records of a jsonl file.  A truncated last line (a run killed while writing) is dropped; with repair=True the
    file is rewritten without it, so that run k is made again with the same seeds (Amendment 2)."""
    if not os.path.exists(path):
        return []
    lines = open(path).read().split('\n')
    recs, bad = [], []
    for i, l in enumerate(lines):
        if not l.strip():
            continue
        try:
            recs.append(json.loads(l))
        except json.JSONDecodeError:
            bad.append(i)
    if bad:
        if bad != [max(i for i, l in enumerate(lines) if l.strip())]:
            raise RuntimeError(f'{path}: unparsable line(s) {bad} other than the last one')
        if repair:
            with open(path, 'w') as fh:
                fh.write(''.join(json.dumps(r) + '\n' for r in recs))
            print(f'{path}: dropped a truncated last line; run {len(recs)} will be made again', flush=True)
    return recs


def cmd_run(a):
    name, eps = CFG[a.cfg]
    dR_, dO_, b, meta, mu_O, Z, oidx, pop = dataset()
    G, beta_star = targets(Z, oidx, mu_O, pop)
    ag = em.agreement(name, eps, meta, b)
    path = raw_path(a.cfg, a.pilot)
    prev = read_jsonl(path, repair=True)
    if [r['k'] for r in prev] != list(range(len(prev))):
        raise RuntimeError(f'{path}: run indices are not 0..{len(prev) - 1}')
    done = len(prev)
    iu = np.triu_indices(P)
    mask = np.ones((P, P), bool)
    mask[:DA, :DA] = False
    sel = mask[iu]
    ents = VC.entries(4, 6, True)
    used = {s: [e['slot'] for e in VC.release_entries(ents, s)] for s in (1, 2)}
    head, dirty = git_state()
    for k in range(done, a.reps):
        ent = [SEED, ID[a.cfg], 9 if a.pilot else 0, k]
        y = outcome(mu_O, pop, ent)
        dO_k = dict(dO_, y=y)
        yc = y[oidx]
        c, yy = Z.T @ yc, float(yc @ yc)
        solve_seed = (10 ** 6) * ID[a.cfg] + k + (500000 if a.pilot else 0)
        with tempfile.TemporaryDirectory() as td:
            t0 = time.time()
            R, O = protocol.run(ag, VC.CKKSParams(), dR_, dO_k, dict(omp_threads=1, solve_seed=solve_seed),
                                dict(omp_threads=1, ledger_path=os.path.join(td, 'ledger.json')))
            wall = time.time() - t0
        base = dict(cfg=a.cfg, pilot=bool(a.pilot), k=k, seed_entropy=ent, solve_seed=solve_seed, setting=name,
                    eps=eps, wall=wall, git_head=head, git_dirty=dirty, c=c.tolist(), yy=yy)
        if 'stage1' not in R:
            # a release refused by O (deadline overrun or sampler budget, DEVIATIONS A24): a result, never re-run
            rec = dict(base, refused=True, release_refused=True, refusal_reason=str(R.get('refused')))
        else:
            assert R['joint'] and R['n'] == N_MATCHED
            res = R['result'] or {}
            s1 = R['stage1']
            sg = R['sigma']
            z1 = ((np.asarray(R['G1']) - G)[iu][sel]) / sg['1']
            z2 = np.concatenate([((np.asarray(R['G2']) - G)[iu][sel]) / sg['2'], (np.asarray(R['c2']) - c) / sg['2']])
            zyy = (float(R['yy']) - yy) / sg['2']
            th_lam = np.linalg.solve(G + s1['lam'] * np.asarray(s1['Psi']), c)
            rec = dict(base, release_refused=False, refusal_reason=None, n=R['n'], lam=float(s1['lam']),
                       kind=s1['kind'], L_hat=float(s1['L_hat']), r1=float(s1['r1']), sigma=sg,
                       refused=bool(res.get('refused', True)), gate=res.get('theta_hat_gate'), theta_lam=th_lam.tolist(),
                       theta=np.asarray(res['theta']).tolist() if 'theta' in res else None,
                       half_theta=np.asarray(res['half_theta']).tolist() if 'half_theta' in res else None,
                       half_beta_g=np.asarray(res['half_beta_guaranteed']).tolist() if 'half_beta_guaranteed' in res else None,
                       half_beta_m=np.asarray(res['half_beta_model']).tolist() if 'half_beta_model' in res else None,
                       z_stage1=z1.tolist(), z_stage2=z2.tolist(), z_yy=zyy,
                       # PSI / matching check: R's exact block A (its own data over the matched set) equals the truth
                       A_exact=bool(np.allclose(np.asarray(R['G2'])[:DA, :DA], G[:DA, :DA], rtol=1e-9, atol=1e-6)
                                    and np.allclose(np.asarray(R['G1'])[:DA, :DA], G[:DA, :DA], rtol=1e-9, atol=1e-6)),
                       slots={str(s): em.slot_stats(R['decoded'][str(s)], used[s], sg[str(s)]) for s in (1, 2)},
                       log2_Omega_f=math.log2(R['Omega_f']), timings_O=O['timings'].get('aggregate'))
        with open(path, 'a') as fh:
            fh.write(json.dumps(ev.jsonable(rec)) + '\n')
        print(f"[{a.cfg}{' pilot' if a.pilot else ''}] run {k}: {wall:.1f}s", flush=True)   # no results printed


# ------------------------------------------------------------------------------------------- plaintext replicates
def plain_releases(cfg, reps, Bboot=mc.BBOOT, chunk=None):
    """reps independent replicates of the same design in plaintext: fresh outcomes (plaintext seed stream), the
    v3.1 mechanism with the encrypted runs' calibrated sigmas (vfr/dp.py via cs.calibrate), R's solve
    (solve.stage2_infer, Bboot antithetic pairs, sigma_bar^2 = B_y^2)."""
    name, eps = CFG[cfg]
    dR_, dO_, b, meta, mu_O, Z, oidx, pop = dataset()
    G, beta_star = targets(Z, oidx, mu_O, pop)
    st = mc.setting(name)
    cal = cs.calibrate(eps, b['B_R'], b['B_O'], b['B_y'], 4, 6, st['f1'], n_bar_O=meta['n_bar_O'])
    cal = dict(sigma1=cal['sigma1'], sigma2=cal['sigma2'], sigma_yy=cal['sigma2'])
    rng = np.random.default_rng(np.random.SeedSequence([SEED, ID[cfg], 1, 10 ** 6]))
    s1 = cs.stage1_batch(G, DA, cal, rng, reps, st)
    E, f, g = ev.stage2_noise(P, DA, cal, rng, reps)
    keys = ('lam', 'L_hat', 'refused', 'theta', 'theta_lam', 'half_theta', 'half_beta_g', 'half_beta_m', 'kindO')
    out = {k: [] for k in keys}
    for r in range(reps):
        y = outcome(mu_O, pop, [SEED, ID[cfg], 1, r])
        yc = y[oidx]
        c, yy = Z.T @ yc, float(yc @ yc)
        sd = dict(lam=s1['lam'][r], Psi=s1['Psi'][r], L_hat=s1['L_hat'][r])
        res = solve.stage2_infer(G + E[r], c + f[r], yy + g[r], N_MATCHED, DA, sd, cal['sigma2'], cal['sigma_yy'],
                                 b['B_y'], st['alpha'], st['alpha_L'], st['alpha_U'], np.inf,
                                 np.random.default_rng([SEED, ID[cfg], 2, r]), Bboot=Bboot, intervals=st['intervals'],
                                 sigma_bar2=b['B_y'] ** 2)
        out['lam'].append(float(s1['lam'][r]))
        out['L_hat'].append(float(s1['L_hat'][r]))
        out['kindO'].append(bool(s1['kind'][r] == 'O'))
        out['refused'].append(bool(res['refused']))
        out['theta_lam'].append(np.linalg.solve(G + s1['lam'][r] * s1['Psi'][r], c))
        nanv = np.full(P, np.nan)
        out['theta'].append(res.get('theta', nanv))
        out['half_theta'].append(res.get('half_theta', nanv) if st['intervals'] else nanv)
        out['half_beta_g'].append(res.get('half_beta_guaranteed', nanv) if st['intervals'] else nanv)
        out['half_beta_m'].append(res.get('half_beta_model', nanv) if st['intervals'] else nanv)
    out = {k: np.asarray(v) for k, v in out.items()}
    out['sigma'] = np.array([cal['sigma1'], cal['sigma2']])
    out['beta_star'] = beta_star
    return out


def cmd_plain(a):
    t0 = time.time()
    o = plain_releases(a.cfg, a.reps)
    np.savez_compressed(os.path.join(RAW, f'plain_{a.cfg}.npz'), **o)
    print(f'[{a.cfg}] {a.reps} plaintext replicates in {time.time() - t0:.0f}s', flush=True)


# ------------------------------------------------------------------------------------------- analysis
REPS = {'I2': 200, 'I8': 200, 'P1': 100}     # pre-registered counts
PLAIN_REPS = 10000
ABS_TOL, REL_TOL = 1e-10, 1e-9             # H4d reproduction tolerance: |replay - run| <= ABS_TOL + REL_TOL |run|


def load_runs(cfg, check=True):
    """The counted runs of a configuration.  With check (summarize): exactly the pre-registered number, k = 0..N-1
    with no gap or duplicate, one git head, a clean working tree (Amendment 2)."""
    runs = read_jsonl(raw_path(cfg, False))
    if check:
        ks = [r['k'] for r in runs]
        if ks != list(range(REPS[cfg])):
            raise RuntimeError(f'{cfg}: run indices are not 0..{REPS[cfg] - 1} (have {len(ks)} records)')
        heads = sorted(set(r.get('git_head') for r in runs))
        if len(heads) != 1 or heads[0] is None:
            raise RuntimeError(f'{cfg}: runs come from git heads {heads}')
    return runs


def cp(k, n, a=0.05):
    return mc.clopper_pearson(int(k), int(n), a)


def cov_block(C, target):
    """C: (R, p) 0/1 over non-refused runs.  Pooled coverage with run-clustered SE and 95% CI (normal on the
    per-run fractions, which are i.i.d. across runs), per-coefficient exact binomial (Clopper-Pearson) 95% CIs and
    two-sided exact binomial p against the target, naive pooled Clopper-Pearson for reference."""
    from scipy import stats
    C = np.asarray(C, float)
    R, p = C.shape
    k, N = int(C.sum()), int(C.size)
    frac = C.mean(axis=1)
    se = float(frac.std(ddof=1) / math.sqrt(R))
    kc = C.sum(axis=0).astype(int)
    pv = [float(stats.binomtest(int(x), R, target).pvalue) for x in kc]
    below = [bool(kc[j] / R < target and pv[j] < 0.05 / p) for j in range(p)]
    return dict(runs=R, covered=k, total=N, coverage=k / N, mc_se_clustered=se,
                ci95_clustered=(k / N - 1.959964 * se, k / N + 1.959964 * se),
                mc_se_binomial_naive=math.sqrt((k / N) * (1 - k / N) / N), cp95_naive=cp(k, N),
                per_coef=(kc / R).tolist(), per_coef_mc_se=np.sqrt(kc / R * (1 - kc / R) / R).tolist(),
                per_coef_cp95=[cp(x, R) for x in kc], per_coef_binom_p=pv,
                per_coef_sig_below_bonferroni=int(sum(below)),
                full_cover_runs=int(np.sum(C.min(axis=1) == 1)))


def ks2(a, b):
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(np.concatenate([a, b])) == 0:
        return dict(stat=0.0, p=1.0)
    r = stats.ks_2samp(a, b)
    return dict(stat=float(r.statistic), p=float(r.pvalue))


def sd_test(z, level=0.975):
    """s.d. of standardized noise (mean known 0 under H0) with an exact chi-square CI at the given level."""
    from scipy import stats
    z = np.asarray(z, float)
    n = z.size
    s2 = float(np.sum(z * z) / n)
    lo, hi = stats.chi2.ppf([(1 - level) / 2, (1 + level) / 2], n)
    return dict(n=int(n), sd=math.sqrt(s2), mc_se=math.sqrt(s2) / math.sqrt(2 * n),
                ci=(math.sqrt(n * s2 / hi), math.sqrt(n * s2 / lo)), level=level,
                mean=float(z.mean()), mean_mc_se=1 / math.sqrt(n), mean_z=float(z.mean() * math.sqrt(n)))


def reproduce(runs, G, b, st):
    """Each run's decrypted releases rebuilt from its recorded noise through the plaintext solver with the run's
    solve seed: lambda, theta and the half-widths must come back.  Errors are reported as max |replay - run| /
    (ABS_TOL + REL_TOL |run|) (pass if <= 1), and the gate's refusal decision of the replay is compared with the run's.
    Runs with a release refused by O have no releases and are skipped (counted in 'release_refused')."""
    iu = np.triu_indices(P)
    mask = np.ones((P, P), bool)
    mask[:DA, :DA] = False
    sel = mask[iu]

    def build(z, s):
        M = np.zeros((P, P))
        vals = np.zeros(len(sel))
        vals[sel] = np.asarray(z) * s
        M[iu] = vals
        return G + M + np.triu(M, 1).T
    err = dict(lam=0.0, theta=0.0, half_theta=0.0)
    agree = dict(replayed=0, refusal_agree=0, refusal_disagree=0, release_refused=0)

    def sc(x, ref):
        x, ref = np.asarray(x, float), np.asarray(ref, float)
        return float(np.max(np.abs(x - ref) / (ABS_TOL + REL_TOL * np.abs(ref))))
    for r in runs:
        if r.get('release_refused'):
            agree['release_refused'] += 1
            continue
        agree['replayed'] += 1
        s1, s2 = r['sigma']['1'], r['sigma']['2']
        z2 = np.asarray(r['z_stage2'])
        G1, G2 = build(r['z_stage1'], s1), build(z2[:51], s2)
        S1 = solve.stage1_rule(G1, DA, s1, s2, st['alpha_L'], st['theta_star'], st['kappa_Psi'], r1_mode=st['r1_mode'])
        res = solve.stage2_infer(G2, np.asarray(r['c']) + z2[51:] * s2, r['yy'] + r['z_yy'] * s2, r['n'], DA, S1, s2,
                                 s2, b['B_y'], st['alpha'], st['alpha_L'], st['alpha_U'], np.inf,
                                 np.random.default_rng(r['solve_seed']), intervals=st['intervals'],
                                 sigma_bar2=b['B_y'] ** 2)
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
    return dict(scaled_error=err, abs_tol=ABS_TOL, rel_tol=REL_TOL, **agree)


def summarize_cfg(cfg, G, beta_star, b, plain):
    from scipy import stats
    runs = load_runs(cfg)
    rel = [r for r in runs if not r.get('release_refused')]       # runs whose two releases reached R
    name, eps = CFG[cfg]
    st = mc.setting(name)
    ok = [r for r in rel if not r['refused']]
    for r in rel:                                                  # hard check: the encrypted runs used the comparator's sigmas
        if not (abs(r['sigma']['1'] / plain['sigma'][0] - 1) < 1e-9 and abs(r['sigma']['2'] / plain['sigma'][1] - 1) < 1e-9):
            raise RuntimeError(f"{cfg} run {r['k']}: sigma {r['sigma']} differs from the comparator's {plain['sigma']}")
    out = dict(cfg=cfg, setting=name, eps=eps, kappa=cs.kappa_for(eps), runs=len(runs), refused=len(runs) - len(ok),
               git_heads=sorted(set(r['git_head'] for r in runs if r.get('git_head'))),
               wall=dict(median=float(np.median([r['wall'] for r in runs])), total_h=float(sum(r['wall'] for r in runs) / 3600)),
               release_refused=len(runs) - len(rel), gate_refused=len(rel) - len(ok),
               refusal_reasons=[r['refusal_reason'] for r in runs if r.get('release_refused')],
               git_dirty=sorted(set(r.get('git_dirty') or '' for r in runs)),
               sigma_encrypted=rel[0]['sigma'] if rel else None, sigma_plaintext=plain['sigma'].tolist(), sigma_match=True,
               A_exact_psi_matching=all(r['A_exact'] for r in rel), reproduced=reproduce(runs, G, b, st),
               ridge_on_runs=int(sum(r['lam'] > 0 for r in rel)), Lhat_pos_runs=int(sum(r['L_hat'] > 0 for r in rel)))
    pl_ok = ~plain['refused']
    out['plain'] = dict(reps=int(plain['lam'].size), refused=int(plain['refused'].sum()),
                        ridge_on=float(np.mean(plain['lam'] > 0)), Lhat_pos=float(np.mean(plain['L_hat'] > 0)))
    # H1 / H2: coverage
    if st['intervals'] and ok:
        th = np.array([r['theta'] for r in ok])
        tl = np.array([r['theta_lam'] for r in ok])
        ht = np.array([r['half_theta'] for r in ok])
        hg = np.array([r['half_beta_g'] for r in ok])
        hm = np.array([r['half_beta_m'] for r in ok])
        out['H1_wald_theta_lambda'] = cov_block(np.abs(th - tl) <= ht, TARGET_THETA)
        out['H2_bias_aware_beta_star_guaranteed'] = cov_block(np.abs(th - beta_star[None]) <= hg, TARGET_BETA)
        out['H2_finite_fraction'] = float(np.isfinite(hg).mean())
        out['H2_finite_runs'] = int(np.all(np.isfinite(hg), axis=1).sum())
        fin = np.all(np.isfinite(hg), axis=1)
        if fin.any():
            out['H2_guaranteed_among_finite_runs'] = cov_block((np.abs(th - beta_star[None]) <= hg)[fin], TARGET_BETA)
        out['secondary_bias_aware_beta_star_model'] = cov_block(np.abs(th - beta_star[None]) <= hm, TARGET_BETA)
        # plaintext comparator of the same design
        pth, ptl = plain['theta'][pl_ok], plain['theta_lam'][pl_ok]
        pc = cov_block(np.abs(pth - ptl) <= plain['half_theta'][pl_ok], TARGET_THETA)
        pg = cov_block(np.abs(pth - beta_star[None]) <= plain['half_beta_g'][pl_ok], TARGET_BETA)
        pm = cov_block(np.abs(pth - beta_star[None]) <= plain['half_beta_m'][pl_ok], TARGET_BETA)
        out['plain'].update(wald=pc, beta_g=pg, beta_m=pm, beta_g_finite_fraction=float(np.isfinite(plain['half_beta_g'][pl_ok]).mean()))
        d = out['H1_wald_theta_lambda']['coverage'] - pc['coverage']
        se = math.hypot(out['H1_wald_theta_lambda']['mc_se_clustered'], pc['mc_se_clustered'])
        out['H4_wald_enc_minus_plain'] = dict(diff=d, mc_se=se, ci95=(d - 1.959964 * se, d + 1.959964 * se))
        d = out['H2_bias_aware_beta_star_guaranteed']['coverage'] - pg['coverage']
        se = math.hypot(out['H2_bias_aware_beta_star_guaranteed']['mc_se_clustered'], pg['mc_se_clustered'])
        out['secondary_beta_g_enc_minus_plain'] = dict(diff=d, mc_se=se, ci95=(d - 1.959964 * se, d + 1.959964 * se))
    # H3: noise
    z1 = np.concatenate([r['z_stage1'] for r in rel])
    z2 = np.concatenate([np.append(r['z_stage2'], r['z_yy']) for r in rel])
    out['H3_noise'] = dict(stage1=sd_test(z1, 1 - 0.05 / 6), stage2=sd_test(z2, 1 - 0.05 / 6),
                           stage1_ks_p=float(stats.kstest(z1, 'norm').pvalue), stage2_ks_p=float(stats.kstest(z2, 'norm').pvalue))
    sl = {}
    for s in ('1', '2'):
        mu = np.array([r['slots'][s]['mean'] for r in rel])
        nn = np.array([r['slots'][s]['n'] for r in rel])
        sdv = np.array([r['slots'][s]['sd'] for r in rel])
        pm_ = float(np.sum(mu * nn) / nn.sum())
        pv_ = float(np.sum(nn * (sdv ** 2 + mu ** 2)) / nn.sum())
        sl[s] = dict(values=int(nn.sum()), mean=pm_, mean_mc_se=float(1 / math.sqrt(nn.sum())), sd=math.sqrt(pv_),
                     sd_mc_se=float(math.sqrt(pv_) / math.sqrt(2 * nn.sum())), max_abs=float(max(r['slots'][s]['max_abs'] for r in rel)))
    out['H3_noise_all_slots'] = sl
    # H4: agreement in distribution with the plaintext replicates
    lam_e = np.array([r['lam'] for r in rel])
    out['H4_lambda'] = dict(ks=ks2(lam_e, plain['lam']), enc_median=float(np.median(lam_e)), plain_median=float(np.median(plain['lam'])),
                            enc_mean=float(lam_e.mean()), enc_mean_mc_se=float(lam_e.std(ddof=1) / math.sqrt(lam_e.size)),
                            plain_mean=float(plain['lam'].mean()), plain_mean_mc_se=float(plain['lam'].std(ddof=1) / math.sqrt(plain['lam'].size)))
    if ok:
        th = np.array([r['theta'] for r in ok])
        pth = plain['theta'][pl_ok]
        kss = [ks2(th[:, j], pth[:, j]) for j in range(P)]
        out['H4_theta'] = dict(per_coef=kss, min_p=float(min(k['p'] for k in kss)),
                               bonferroni_p=float(min(1.0, P * min(k['p'] for k in kss))),
                               enc_mean=th.mean(0).tolist(), enc_mean_mc_se=(th.std(0, ddof=1) / math.sqrt(len(th))).tolist(),
                               plain_mean=pth.mean(0).tolist(), enc_sd=th.std(0, ddof=1).tolist(), plain_sd=pth.std(0, ddof=1).tolist())
    rp = (len(runs) - len(ok)) / len(runs)
    out['H4_refusal'] = dict(enc=rp, enc_cp95=cp(len(runs) - len(ok), len(runs)), plain=float(plain['refused'].mean()))
    return out


def verdicts(r):
    """The pre-registered acceptance rules (PREREGISTRATION.md, section 'Acceptance'), applied mechanically."""
    v = {}
    if 'H1_wald_theta_lambda' in r:
        h = r['H1_wald_theta_lambda']
        v['H1a_pooled_not_below'] = h['ci95_clustered'][1] >= TARGET_THETA
        v['H1b_pooled_within_band'] = 0.94 <= h['coverage'] <= 0.97
        v['H1c_no_coef_below'] = h['per_coef_sig_below_bonferroni'] == 0
        g = r['H2_bias_aware_beta_star_guaranteed']
        v['H2a_pooled_not_below'] = g['cp95_naive'][1] >= TARGET_BETA and g['ci95_clustered'][1] >= TARGET_BETA
        v['H2b_no_coef_below'] = g['per_coef_sig_below_bonferroni'] == 0
        d = r['H4_wald_enc_minus_plain']
        v['H4c_coverage_matches_plain'] = d['ci95'][0] <= 0 <= d['ci95'][1]
    n = r['H3_noise']
    for s in ('stage1', 'stage2'):
        v[f'H3_{s}_sd_ci_contains_1'] = n[s]['ci'][0] <= 1 <= n[s]['ci'][1]       # exact chi-square CI, level 1 - 0.05/6
        v[f'H3_{s}_mean_ok'] = abs(n[s]['mean_z']) <= 2.638                     # two-sided 0.05/6
    for s in ('1', '2'):
        v[f'H3_slots{s}_sd_band'] = abs(r['H3_noise_all_slots'][s]['sd'] - 1) <= 0.003
        v[f'H3_slots{s}_mean_band'] = abs(r['H3_noise_all_slots'][s]['mean']) <= 0.003
    v['H4a_lambda_ks'] = r['H4_lambda']['ks']['p'] >= 0.01
    if 'H4_theta' in r:
        v['H4b_theta_ks_bonferroni'] = r['H4_theta']['bonferroni_p'] >= 0.01
    v['H4d_reproduced'] = (max(r['reproduced']['scaled_error'].values()) <= 1.0
                           and r['reproduced']['refusal_disagree'] == 0)
    v['H4e_no_refusal_excess'] = r['H4_refusal']['enc_cp95'][0] <= max(r['H4_refusal']['plain'], 1e-12) or r['refused'] == 0
    return {k: bool(x) for k, x in v.items()}


def rollup(verd):
    """Overall verdict per hypothesis (pre-registration: a hypothesis passes if every criterion holds in every
    configuration it applies to; H3's primary criteria are the pooled ones, with the per-configuration ones)."""
    out = {}
    for h in ('H1', 'H2', 'H3', 'H4'):
        crit = {f'{cfg}:{k}': x for cfg, v in verd.items() for k, x in v.items() if k.startswith(h)}
        out[h] = dict(passed=bool(crit) and all(crit.values()), failed=sorted(k for k, x in crit.items() if not x),
                      criteria=len(crit))
    return out


def cmd_summarize(a):
    dR_, dO_, b, meta, mu_O, Z, oidx, pop = dataset()
    G, beta_star = targets(Z, oidx, mu_O, pop)
    out = dict(design=meta, beta_star=beta_star.tolist(), beta_true=pop.beta_true.tolist(), results={}, verdicts={})
    for cfg in CFG:
        pp = os.path.join(RAW, f'plain_{cfg}.npz')
        if not os.path.exists(pp):
            raise FileNotFoundError(f'{pp}: run `encrypted_v2.py plain --cfg {cfg}` first')
        plain = dict(np.load(pp))
        if plain['lam'].size != PLAIN_REPS:
            raise RuntimeError(f'{pp}: {plain["lam"].size} replicates, {PLAIN_REPS} pre-registered')
        r = summarize_cfg(cfg, G, beta_star, b, plain)
        out['results'][cfg] = r
        out['verdicts'][cfg] = verdicts(r)
    # pooled noise over all configurations (primary H3 test)
    allr = [r for cfg in CFG for r in load_runs(cfg) if not r.get('release_refused')]
    heads = sorted(set(r['git_head'] for cfg in CFG for r in load_runs(cfg)))
    if len(heads) != 1:
        raise RuntimeError(f'the configurations ran at different git heads {heads}')
    if allr:
        z1 = np.concatenate([r['z_stage1'] for r in allr])
        z2 = np.concatenate([np.append(r['z_stage2'], r['z_yy']) for r in allr])
        out['H3_pooled'] = dict(stage1=sd_test(z1), stage2=sd_test(z2))
        out['verdicts']['pooled'] = {f'H3_pooled_{s}_sd_ci_contains_1': bool(out['H3_pooled'][s]['ci'][0] <= 1 <= out['H3_pooled'][s]['ci'][1])
                                     for s in ('stage1', 'stage2')}
        out['verdicts']['pooled'].update({f'H3_pooled_{s}_sd_band': bool(abs(out['H3_pooled'][s]['sd'] - 1) <= 0.02) for s in ('stage1', 'stage2')})
    out['overall'] = rollup(out['verdicts'])
    ev.save_json(out, os.path.join(REPORT, 'results.json'))
    print(json.dumps(ev.jsonable(out['verdicts']), indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--cfg', required=True, choices=list(CFG))
    r.add_argument('--reps', type=int, required=True)
    r.add_argument('--pilot', action='store_true')
    p_ = sub.add_parser('plain')
    p_.add_argument('--cfg', required=True, choices=list(CFG))
    p_.add_argument('--reps', type=int, default=10000)
    sub.add_parser('summarize')
    a = ap.parse_args()
    {'run': cmd_run, 'plain': cmd_plain, 'summarize': cmd_summarize}[a.cmd](a)


if __name__ == '__main__':
    main()

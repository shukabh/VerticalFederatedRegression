"""Shared pieces of the ONE-RELEASE plaintext evidence (experiments/onerelease_stats/PLAN.md).

The one-release estimator is the one already in experiments/v2_stats/common2.py (imported unchanged, its behaviour
untouched): the whole run budget on ONE release of the O-dependent statistics (A exact) at

    sigma_o = sigma_2 sqrt(1 - f1)                                  (joint y'y)
    sigma_o = sigma_2 sqrt((1 - f1 - f_y) / (1 - f_y)),  sigma_yy unchanged   (separate y'y)

(common2.ssp1_sigmas), the setting's ridge rule (I or P, vfr/dp.py SETTINGS via common2.setting) applied to THAT
release with sigma_1 = sigma_2 = sigma_o (cs.stage1_vec; so gamma_o = 2 theta* sigma_o sqrt(p) + r_1 sigma_o), the gate
and the solve on the same release (Appendix E, S11; Lemma S11a(b): the gate never refuses).

What this module adds:
  * release_1r / rule_1r: the one release drawn ONCE and the two rules applied to it (I and P share the noise).  The
    random-number consumption is that of common2.ssp1_estimate (masked noise, f, g from one generator), so with the
    same seed the estimates equal common2.ssp1_estimate's draw for draw (check_vs_ssp1);
  * infer_1r: the implementation's inference (solve.stage2_infer, 2,000 antithetic pairs, truncation) on the one
    release, the parametric bootstrap at sigma_o (and sigma_yy of the release) around the released statistics, with
    lambda-hat, Psi-hat and L-hat (all read off the same release) treated as FIXED.  This is what an implementation
    of one release computes: there is no other release to take them from.  Setting P has no intervals; for P a
    DIAGNOSTIC Wald interval is computed at the same alpha_CI = 0.045 (common2.p_diag), its bias-aware interval is
    not reported (its L-hat is a 25% bound);
  * fullrecord_1r: one-release FULL-RECORD SSP (every entry noised, A included, whole-record replace-one sensitivity
    of experiments/baselines/sens_full.py; budget split and accountant of experiments/baselines/bcommon.cal_full, then
    the whole budget on one release exactly as ssp1_sigmas does for the protocol's statistics; the rule's radius is
    the exact-mode quantile of the FULL noise matrix, read from reports/baselines/r1_full_quantiles.json, never
    computed or written here).
"""
from __future__ import annotations

import json
import math
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
V2 = os.path.join(ROOT, 'experiments', 'v2_stats')
if V2 not in sys.path:
    sys.path.insert(0, V2)


def _native_shim():
    """vfr.vfr_native (the CKKS extension, a git-ignored build artifact) is needed by Calibrate.  In a checkout where
    it is not built, VFR_NATIVE_DIR may name a directory holding the built module (e.g. the main checkout's
    implementation/vfr); it is appended to the vfr package path.  Nothing in implementation/ is written."""
    impl = os.path.join(ROOT, 'implementation')
    if impl not in sys.path:
        sys.path.insert(0, impl)
    import vfr
    extra = os.environ.get('VFR_NATIVE_DIR')
    if extra and extra not in vfr.__path__:
        vfr.__path__.append(extra)


_native_shim()

import common2 as c2  # noqa: E402
from common2 import cs, ev, mc, solve  # noqa: E402,F401

REPORT = os.path.join(ROOT, 'reports', 'onerelease_stats')
WORK = os.path.join(ROOT, 'experiments', '_work', 'onerelease_stats')
for _d in (REPORT, WORK):
    os.makedirs(_d, exist_ok=True)

EPS, DELTA, TARGET, BBOOT, BASE_SEED = c2.EPS, c2.DELTA, c2.TARGET, c2.BBOOT, c2.BASE_SEED
RULES = ('I', 'P')
SMOKE = os.environ.get('ONEREL_SMOKE') == '1'      # smoke runs write to a separate work/report subdirectory


def work_dir(task):
    d = os.path.join(WORK, ('smoke_' if SMOKE else '') + task)
    os.makedirs(d, exist_ok=True)
    return d


def report_path(name):
    return os.path.join(REPORT, ('smoke_' if SMOKE else '') + name)


def cfg_hash(cfg, *paths):
    """common2.cfg_hash over common2.py, this module and the given scripts."""
    return c2.cfg_hash(cfg, os.path.abspath(__file__), *paths)


def settings():
    st = {r: c2.setting(r) for r in RULES}
    assert st['I']['f1'] == st['P']['f1'], 'I and P must share f1 (then they share sigma_o and the release)'
    return st


# ------------------------------------------------------------------------------------------- the one release
def release_1r(Gs, cs_, yys, dA, cal, f1, rng):
    """ONE release per row of the batch at sigma_o (common2.ssp1_sigmas), same draws as common2.ssp1_estimate."""
    R, p, _ = Gs.shape
    sg = c2.ssp1_sigmas(cal, dict(f1=f1))
    E = solve.masked_noise(rng, R, p, dA, sg['sigma'])
    f = sg['sigma'] * rng.standard_normal((R, p))
    g = sg['sigma_yy'] * rng.standard_normal(R)
    return dict(G2=Gs + E, c2=cs_ + f, yy2=yys + g, sig=sg)


def rule_1r(rel, dA, st):
    """The setting's ridge rule on the release (sigma_1 = sigma_2 = sigma_o), gate and solve on the same release."""
    s = rel['sig']['sigma']
    s1 = cs.stage1_vec(rel['G2'], dA, s, s, st)
    so = ev.stage2_solve(rel['G2'], rel['c2'], s1['lam'], s1['Psi'], s)
    th = np.where(so['refused'][:, None], 0.0, so['theta'])
    return dict(theta=th, theta_raw=so['theta'], refused=so['refused'], gate=so['gate'], s1=s1)


def infer_1r(rel, r, s1, n, dA, B_y, st, rule, rng):
    """solve.stage2_infer on release r: bootstrap at sigma_o around the release, lambda-hat / Psi-hat / L-hat of that
    release held fixed; P gets the diagnostic alpha split (common2.p_diag, Wald interval only)."""
    sd = dict(lam=s1['lam'][r], Psi=s1['Psi'][r], L_hat=s1['L_hat'][r])
    sti = c2.p_diag(st) if rule == 'P' else st
    o = c2.infer_one(rel['G2'][r], rel['c2'][r], rel['yy2'][r], n, dA, sd, rel['sig']['sigma'],
                     rel['sig']['sigma_yy'], B_y, sti, rng)
    return o, sd


def check_vs_ssp1(Gs, cs_, yys, dA, cal, seed):
    """release_1r + rule_1r reproduce common2.ssp1_estimate draw for draw, for both rules."""
    st = settings()
    rel = release_1r(Gs, cs_, yys, dA, cal, st['I']['f1'], np.random.default_rng(seed))
    worst = 0.0
    for r in RULES:
        a = rule_1r(rel, dA, st[r])
        b = c2.ssp1_estimate(Gs, cs_, yys, dA, cal, st[r], np.random.default_rng(seed))
        worst = max(worst, float(np.max(np.abs(a['theta'] - b['theta']))),
                    float(np.max(np.abs(a['s1']['lam'] - b['s1']['lam']))))
    return worst


# ------------------------------------------------------------------------------------------- full-record SSP, one release
_BC = None


def _bc():
    """experiments/baselines/bcommon, imported lazily (it disables the implementation's radius-cache writer)."""
    global _BC
    if _BC is None:
        p = os.path.join(ROOT, 'experiments', 'baselines')
        if p not in sys.path:
            sys.path.insert(0, p)
        import bcommon
        _BC = bcommon
    return _BC


def r1_full_cached(p, intercept, alpha_L):
    """Exact-mode radius of the full-record noise matrix from reports/baselines/r1_full_quantiles.json ONLY."""
    bc = _bc()
    with open(bc.R1_FULL_CACHE) as fh:
        hit = json.load(fh).get(bc._r1_full_key(p, intercept, alpha_L))
    if hit is None:
        raise KeyError(f'full-record radius missing for p={p}, intercept={intercept}, alpha_L={alpha_L}')
    return float(hit['ucb'])


def fullrecord_sigmas(eps, bounds, d_R, d_O, st, delta):
    """One-release full-record noise: bcommon.cal_full (exact full-record sensitivities, the protocol's accountant and
    slack, split f1 : 1 - f1), then the whole budget on one release as common2.ssp1_sigmas does."""
    bc = _bc()
    cf = bc.cal_full(eps, *bounds, True, d_R, d_O, st['f1'], delta)
    return c2.ssp1_sigmas(cf, st), cf


def fullrecord_1r(Gs, cs_, dA, eps, bounds, d_R, d_O, st, delta, rng):
    """Full-record SSP, one release: noise on every entry of triu G except n (bcommon.full_noise) and on c, the
    setting's rule with the full-noise radius, gate and solve on the same release."""
    bc = _bc()
    R, p, _ = Gs.shape
    sg, cf = fullrecord_sigmas(eps, bounds, d_R, d_O, st, delta)
    s = sg['sigma']
    G2 = Gs + bc.full_noise(rng, R, p, True, s)
    c2_ = cs_ + s * rng.standard_normal((R, p))
    q = r1_full_cached(p, True, st['alpha_L'])
    s1 = bc.stage1_q(G2, dA, s, s, st, q)
    so = ev.stage2_solve(G2, c2_, s1['lam'], s1['Psi'], s)
    th = np.where(so['refused'][:, None], 0.0, so['theta'])
    return dict(theta=th, refused=so['refused'], s1=s1, sigma=s, joint=cf['joint'])


# ------------------------------------------------------------------------------------------- summaries
def coverage(cov):
    return c2.coverage(cov)


def bands(cells, key='wald'):
    """Per-cell 95% binomial band (target +- 1.96 SE_at_target, design effect included) and the Bonferroni band over
    the cells that have the statistic; marks each cell, returns (n_cells, z_bonferroni, flags)."""
    from scipy import stats
    have = [c for c in cells if c.get(key) and c[key].get('releases', 0) > 0]
    nc = len(have)
    zb = float(stats.norm.ppf(1 - 0.025 / max(nc, 1)))
    flags = []
    for c in have:
        w = c[key]
        se0 = w['se_at_target']
        c[key]['band95'] = [TARGET - 1.96 * se0, TARGET + 1.96 * se0]
        c[key]['outside95'] = not (TARGET - 1.96 * se0 <= w['coverage'] <= TARGET + 1.96 * se0)
        c[key]['outside_bonferroni'] = not (TARGET - zb * se0 <= w['coverage'] <= TARGET + zb * se0)
        if c[key]['outside95']:
            flags.append(dict(cell={k: c[k] for k in ('dataset', 'n', 'eps', 'rule') if k in c},
                              coverage=w['coverage'], se=w['se'], z=w['z'],
                              side='below' if w['coverage'] < TARGET else 'above',
                              outside_bonferroni=c[key]['outside_bonferroni']))
    return nc, zb, flags


def save_json(obj, path):
    c2.save_json(obj, path)

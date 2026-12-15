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
from common2 import cs, dp, ev, mc, solve  # noqa: E402,F401

# ------------------------------------------------------------------------------------------- the study
# ONEREL_STUDY=rescale (experiments/onerelease_rescale/PREREGISTRATION.md): the same tasks with the response rescaled
# by the public a = dp.y_scale(B_R, B_O, B_y) (Agreement.rescale_y, the protocol's default since 2026-12-15), so that
# y'y is always in the one release.  Unset (or 'stats'): the closed study reports/onerelease_stats, unchanged
# (no rescaling).  The rescale study writes to its own report and work directories and has its own base seed.
STUDY = os.environ.get('ONEREL_STUDY', 'stats')
if STUDY not in ('stats', 'rescale'):
    raise SystemExit(f'ONEREL_STUDY must be stats or rescale, not {STUDY!r}')
REPORT = os.path.join(ROOT, 'reports', 'onerelease_' + STUDY)
WORK = os.path.join(ROOT, 'experiments', '_work', 'onerelease_' + STUDY)
for _d in (REPORT, WORK):
    os.makedirs(_d, exist_ok=True)

EPS, DELTA, TARGET, BBOOT = c2.EPS, c2.DELTA, c2.TARGET, c2.BBOOT
RULES = ('I', 'P')

# ------------------------------------------------------------------------------------------- seeds, modes, streams
# Amendment 2026-12-14 (PLAN.md): the COUNTED run uses a NEW base seed, so its draws are fresh confirmatory evidence
# (none of them seen in v2_stats or in the smoke tests).  ONEREL_SEEDS=v2 switches to the v2_stats base seed: a code
# check only (the estimates must reproduce reports/v2_stats exactly), written to repro_* files, never counted.
V2_BASE_SEED = c2.BASE_SEED                # 20261213 (v2_stats)
NEW_BASE_SEED = 20261215                   # the counted run of the closed one-release study (reports/onerelease_stats)
ONEREL_BASE_SEED = NEW_BASE_SEED
# the rescale study's bases (its own counted base and smoke base; experiments/onerelease_rescale/seeds_check.py checks
# them against every earlier seed).  NEW_BASE_SEED and SMOKE_BASE_SEED stay integer literals: the seed check of
# experiments/encrypted_1r_lowe reads them from this file's source.
RESCALE_BASE_SEED = 20261217
RESCALE_SMOKE_BASE_SEED = 20261298
SEEDS = os.environ.get('ONEREL_SEEDS', 'new')
# ONEREL_SEEDS=onerel (rescale study only): a code check, the closed study's counted base with the rescaling OFF, so
# the cells must reproduce reports/onerelease_stats exactly (repro_onerel_* files, never counted)
if SEEDS not in ('new', 'v2') + (('onerel',) if STUDY == 'rescale' else ()):
    raise SystemExit(f'ONEREL_SEEDS={SEEDS!r} is not a mode of study {STUDY!r}')
REPRO = SEEDS in ('v2', 'onerel')
SMOKE = os.environ.get('ONEREL_SMOKE') == '1'      # smoke runs write to smoke_* files
SMOKE_BASE_SEED = 20261299                 # smoke tests never draw the counted seeds
_COUNTED = RESCALE_BASE_SEED if STUDY == 'rescale' else NEW_BASE_SEED
_SMOKE = RESCALE_SMOKE_BASE_SEED if STUDY == 'rescale' else SMOKE_BASE_SEED
BASE_SEED = (V2_BASE_SEED if SEEDS == 'v2' else ONEREL_BASE_SEED if SEEDS == 'onerel'
             else (_SMOKE if SMOKE else _COUNTED))
# rescale the response (dp.y_scale) in this run: the rescale study, except its code check against the closed study
RESCALE = STUDY == 'rescale' and SEEDS != 'onerel'
# Task B of the rescale study keeps the closed study's B seeds (ONEREL_BASE_SEED, or the smoke base in smoke runs): the
# baselines (XuFM*, AdaSSP, the non-private fit) then reproduce reports/onerelease_stats/baselines_1r.json draw for draw,
# and the one release of each (fold, eps) uses the same standard normals with and without the rescaling, so old and
# new differ only by the rescaling (PREREGISTRATION.md).
B_BASE_SEED = (BASE_SEED if STUDY == 'stats' or SEEDS in ('v2', 'onerel')
               else (_SMOKE if SMOKE else ONEREL_BASE_SEED))
# Recheck streams: s > 0 prefixes 100 + s to every seed (fresh cohorts and noise).  Stream 1 was used by the smoke tests
# (with the v2 base) and is declared SPENT; the counted rechecks use RECHECK_STREAM = 2.
SPENT_STREAMS = (1,)
RECHECK_STREAM = 2
STREAM = int(os.environ.get('ONEREL_STREAM', '0'))
if STREAM in SPENT_STREAMS and not SMOKE:
    raise SystemExit(f'stream {STREAM} is spent (PLAN.md); rechecks use stream {RECHECK_STREAM}')


# smoke only: ONEREL_TEST_RECHECK=1 treats every flagged cell (either side) as a recheck candidate, to exercise the
# recheck launch and merge code; refused outside smoke mode.
TEST_RECHECK = os.environ.get('ONEREL_TEST_RECHECK') == '1'
if TEST_RECHECK and not SMOKE:
    raise SystemExit('ONEREL_TEST_RECHECK is for smoke tests only')


def needs_recheck(flag):
    return flag['side'] == 'below' or TEST_RECHECK


def seed(*tail, stream=None):
    """Seed list of a canonical draw ([BASE, *tail]) or of a recheck ([BASE, 100 + stream, *tail])."""
    s = STREAM if stream is None else stream
    return [BASE_SEED, *tail] if not s else [BASE_SEED, 100 + s, *tail]


def prefix():
    return ('smoke_' if SMOKE else '') + ('repro_' if SEEDS == 'v2' else 'repro_onerel_' if SEEDS == 'onerel' else '')


def suffix(stream=None):
    s = STREAM if stream is None else stream
    return f'_recheck{s}' if s else ''


def work_dir(task, stream=None):
    d = os.path.join(WORK, prefix() + task + suffix(stream))
    os.makedirs(d, exist_ok=True)
    return d


def report_path(name, stream=None):
    stem, ext = os.path.splitext(name)
    return os.path.join(REPORT, prefix() + stem + suffix(stream) + ext)


def banner(script, cmd):
    import datetime
    print(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] {os.path.basename(script)} {cmd}: "
          f"STUDY={STUDY} RESCALE={RESCALE} SEEDS={SEEDS} (base {BASE_SEED}, B base {B_BASE_SEED}) STREAM={STREAM} "
          f"SMOKE={SMOKE} "
          f"VFR_NATIVE_DIR={os.environ.get('VFR_NATIVE_DIR')} -> {prefix() or 'COUNTED '}files", flush=True)


def stamp():
    import datetime
    return datetime.datetime.now().strftime('%H:%M:%S')


# ------------------------------------------------------------------------------------------- cache keys
DEPS = [os.path.join(ROOT, *p.split('/')) for p in (
    'experiments/v2_stats/common2.py', 'experiments/v2_stats/real_coverage.py', 'experiments/v2_stats/baselines_real.py',
    'experiments/v31_settings/scommon.py', 'experiments/v31_more/mcommon.py', 'experiments/v31_eval/common.py',
    'experiments/v31_eval/sim_accuracy.py', 'experiments/v31_eval/real_data.py', 'experiments/adassp/datasets.py',
    'experiments/baselines/bcommon.py', 'experiments/baselines/sens_full.py', 'experiments/sim_core.py',
    'implementation/vfr/solve.py', 'implementation/vfr/dp.py', 'implementation/vfr/r1_quantiles.json',
    'reports/baselines/r1_full_quantiles.json')]
_DEP_HASH = None


def deps_hash():
    """sha256 over every file the cells depend on (code, radius caches, the native build)."""
    global _DEP_HASH
    if _DEP_HASH is None:
        import hashlib
        h = hashlib.sha256()
        paths = list(DEPS)
        try:
            from vfr import vfr_native
            paths.append(vfr_native.__file__)
        except Exception:
            pass
        for pth in paths:
            if os.path.exists(pth):
                with open(pth, 'rb') as fh:
                    h.update(pth.encode() + b'\0' + fh.read())
            else:
                h.update(b'missing:' + pth.encode())
        _DEP_HASH = h.hexdigest()[:16]
    return _DEP_HASH


def cfg_hash(cfg, *paths):
    """common2.cfg_hash over common2.py, this module, the given scripts and every dependency (deps_hash)."""
    cfg = dict(cfg, deps=deps_hash(), seeds=SEEDS, base_seed=BASE_SEED, stream=STREAM)
    if STUDY != 'stats':                     # the closed study's hashes are unchanged by these keys
        cfg.update(study=STUDY, rescale=RESCALE, b_base_seed=B_BASE_SEED)
    return c2.cfg_hash(cfg, os.path.abspath(__file__), *paths)


def precheck_radii(ps):
    """Every exact-mode radius the run needs must already be cached (masked: implementation/vfr/r1_quantiles.json,
    full: reports/baselines/r1_full_quantiles.json); nothing is computed or written.  ps: iterable of (p, dA)."""
    _bc()                                    # disables solve._write_cache: a missing masked radius raises
    st = settings()
    missing = []
    for p, dA in sorted(set(ps)):
        for r in RULES:
            try:
                solve.r1_unit(p, dA, st[r]['alpha_L'], st[r]['r1_mode'])
            except Exception as exc:
                missing.append(f'masked p={p} dA={dA} {r}: {exc!r}')
            try:
                r1_full_cached(p, True, st[r]['alpha_L'])
            except KeyError as exc:
                missing.append(str(exc))
    if missing:
        raise SystemExit('radii missing from the caches:\n' + '\n'.join(missing))


def real_dims():
    """(p, dA) of the 29 datasets (block normalization: R's intercept in A) from the earlier benchmark summary."""
    prev = ev.load_json(os.path.join(cs.REPORT_EVAL, 'adassp_benchmark.json'))
    return {s['name']: (s['d'] + 1, s['d_R'] + 1) for s in prev['summary']}


# The datasets of the rescale study's task R: those whose response is rescaled (a < 1 at the bounds of the population's
# public reference rows, fold 0), fixed in reports/onerelease_rescale/PREREGISTRATION.md; real_coverage_1r.py checks
# the list against dp.y_scale before running.  The closed study: all 29.
RESCALE_DATASETS = ('3droad', 'airfoil', 'autompg', 'bike', 'concrete', 'elevators', 'fertility', 'forest', 'gas',
                    'housing', 'kin40k', 'machine', 'parkinsons', 'pendulum', 'protein', 'pumadyn32nm', 'skillcraft',
                    'sml', 'solar', 'stock', 'wine', 'yacht')


def settings():
    st = {r: c2.setting(r) for r in RULES}
    assert st['I']['f1'] == st['P']['f1'], 'I and P must share f1 (then they share sigma_o and the release)'
    return st


# ------------------------------------------------------------------------------------------- the one release
def y_scale(bounds):
    """The public rescaling a of the response in this run: vfr/dp.py y_scale of the bounds (B_R, B_O, B_y) in the
    rescale study (RESCALE), else 1.  With a < 1 the release is calibrated at the bound a B_y (then y'y is free, one
    release) and carries a c and a^2 y'y; the estimate and intervals are mapped back to the units of y."""
    return dp.y_scale(*bounds) if RESCALE else 1.0


def release_1r(Gs, cs_, yys, dA, cal, f1, rng, a=1.0):
    """ONE release per row of the batch at sigma_o (common2.ssp1_sigmas), same draws as common2.ssp1_estimate.
    a: the rescaling of y (y_scale); the release carries a c and a^2 y'y, cal must be calibrated at a B_y.  a = 1 is
    the closed study's release bit for bit (x * 1.0 == x)."""
    R, p, _ = Gs.shape
    sg = c2.ssp1_sigmas(cal, dict(f1=f1))
    E = solve.masked_noise(rng, R, p, dA, sg['sigma'])
    f = sg['sigma'] * rng.standard_normal((R, p))
    g = sg['sigma_yy'] * rng.standard_normal(R)
    return dict(G2=Gs + E, c2=a * cs_ + f, yy2=(a * a) * yys + g, sig=sg, a=float(a))


_ONE_CHECK = {}


def one_release_check(eps, bounds, d_R, d_O, delta, n_bar_O):
    """The implementation's ONE-release Calibrate (Agreement(releases='one'), rescale_y = RESCALE) at these public
    bounds: n_rel (1 when y'y is in the release), joint, the rescaling a and the one release's sigma (in the units of
    a y).  An integrity record: the plaintext release above is derived from the two-release Calibrate
    (common2.ssp1_sigmas); this is what an implementation of one release would calibrate.  kappa is the experiments'
    fixed table (ev.kappa_for) first; if Calibrate refuses there (no admissible scale floods at that kappa, which
    happens for gas at eps = 8 and delta = 1e-6 once sigma is smaller), the protocol's own rule kappa = 'auto' is
    used and the refusal at the table's kappa is recorded (refused_table_kappa)."""
    key = (float(eps), *map(float, bounds), int(d_R), int(d_O), float(delta), int(n_bar_O), RESCALE)
    if key not in _ONE_CHECK:
        N, q1, q2, q0, gadget = ev._ckks()
        rec = dict(n_rel=None, joint=None, y_scale=None, sigma_one=None, kappa=None, refused_table_kappa=None,
                   refused=None)
        for kap in (ev.kappa_for(eps), 'auto'):
            ag = dp.Agreement(n_R_max=1, n_bar_O=int(n_bar_O), d_R=int(d_R), d_O=int(d_O), B_R=float(bounds[0]),
                              B_O=float(bounds[1]), B_y=float(bounds[2]), eps_run=float(eps), delta_run=float(delta),
                              kappa=kap, releases='one', rescale_y=RESCALE)
            rec['y_scale'] = dp.y_scale_of(ag)
            try:
                cal = dp.calibrate(ag, N, q1, q2, q0, gadget)
            except dp.CalibrationRefused as exc:
                rec['refused_table_kappa' if kap != 'auto' else 'refused'] = str(exc)
                continue
            rec.update(n_rel=int(cal['n_rel']), joint=bool(cal['joint']), sigma_one=float(cal['releases']['2']['sigma_slot']),
                       kappa=int(cal['kappa']))
            break
        _ONE_CHECK[key] = rec
    return dict(_ONE_CHECK[key])


def rule_1r(rel, dA, st):
    """The setting's ridge rule on the release (sigma_1 = sigma_2 = sigma_o), gate and solve on the same release.
    The rule and the gate use G and its noise only; theta is returned in the original units of y (divided by a)."""
    s = rel['sig']['sigma']
    a = rel.get('a', 1.0)
    s1 = cs.stage1_vec(rel['G2'], dA, s, s, st)
    so = ev.stage2_solve(rel['G2'], rel['c2'], s1['lam'], s1['Psi'], s)
    th = np.where(so['refused'][:, None], 0.0, so['theta'] / a)
    return dict(theta=th, theta_raw=so['theta'] / a, refused=so['refused'], gate=so['gate'], s1=s1)


def infer_1r(rel, r, s1, n, dA, B_y, st, rule, rng):
    """solve.stage2_infer on release r: bootstrap at sigma_o around the release, lambda-hat / Psi-hat / L-hat of that
    release held fixed; P gets the diagnostic alpha split (common2.p_diag, Wald interval only).  B_y in the original
    units; with a rescaled release (rel['a'] = a) the inference runs at the bound a B_y (sigma_bar^2 = a^2 B_y^2) and
    its output is mapped back to the original units of y (solve.unscale_y; a = 1 changes no value)."""
    a = rel.get('a', 1.0)
    sd = dict(lam=s1['lam'][r], Psi=s1['Psi'][r], L_hat=s1['L_hat'][r])
    sti = c2.p_diag(st) if rule == 'P' else st
    o = c2.infer_one(rel['G2'][r], rel['c2'][r], rel['yy2'][r], n, dA, sd, rel['sig']['sigma'],
                     rel['sig']['sigma_yy'], a * B_y, sti, rng)
    return (solve.unscale_y(o, a) if a != 1.0 else o), sd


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


def fullrecord_1r(Gs, cs_, dA, eps, bounds, d_R, d_O, st, delta, rng, a=1.0):
    """Full-record SSP, one release: noise on every entry of triu G except n (bcommon.full_noise) and on c, the
    setting's rule with the full-noise radius, gate and solve on the same release.  a: the rescaling of y (the
    protocol's public a, y_scale; vfr/publish.py applies the same a): the full-record sensitivity is taken at the
    bound a B_y, the release carries a c, and theta is returned in the original units (a = 1: the closed study)."""
    bc = _bc()
    R, p, _ = Gs.shape
    bnd = (bounds[0], bounds[1], a * bounds[2]) if a != 1.0 else bounds
    sg, cf = fullrecord_sigmas(eps, bnd, d_R, d_O, st, delta)
    s = sg['sigma']
    G2 = Gs + bc.full_noise(rng, R, p, True, s)
    c2_ = a * cs_ + s * rng.standard_normal((R, p))
    q = r1_full_cached(p, True, st['alpha_L'])
    s1 = bc.stage1_q(G2, dA, s, s, st, q)
    so = ev.stage2_solve(G2, c2_, s1['lam'], s1['Psi'], s)
    th = np.where(so['refused'][:, None], 0.0, so['theta'] / a)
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
    """Atomic: temp file in the same directory, then os.replace."""
    tmp = path + f'.tmp{os.getpid()}'
    c2.save_json(obj, tmp)
    os.replace(tmp, path)


def run_jobs(fn, jobs, workers):
    """Run jobs (tuples of arguments of fn) with timely, timestamped progress lines (as_completed)."""
    if workers <= 1:
        for j in jobs:
            print(f'[{stamp()}] ' + fn(j), flush=True)
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        for fu in as_completed(futs):
            print(f'[{stamp()}] ' + fu.result(), flush=True)


def pooled(a, b):
    """Descriptive pooling of two coverage summaries (weights = releases)."""
    ra, rb = a['releases'], b['releases']
    cov = (a['coverage'] * ra + b['coverage'] * rb) / (ra + rb)
    se = math.sqrt((a['se'] * ra) ** 2 + (b['se'] * rb) ** 2) / (ra + rb)
    return dict(coverage=cov, se=se, releases=ra + rb)


def recheck_verdict(fresh, m):
    """Verdict on the FRESH replicates alone: z1 = (coverage - target) / SE_at_target of the recheck; shortfall if
    z1 < -1.96 (primary), and also reported against the Bonferroni threshold over the m rechecked cells."""
    from scipy import stats
    z1 = (fresh['coverage'] - TARGET) / fresh['se_at_target']
    zb = float(stats.norm.ppf(1 - 0.025 / max(m, 1)))
    return dict(z_fresh=z1, shortfall=bool(z1 < -1.96), shortfall_bonferroni=bool(z1 < -zb), z_bonferroni=zb,
                rechecked=m)

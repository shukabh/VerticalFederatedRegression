"""Low-epsilon extension of the one-release encrypted validation: setting I at eps = 0.5 (I05) and eps = 1 (I1).

Plan of record: reports/encrypted_1r_lowe/PREREGISTRATION.md (committed before any counted run).

This driver is a thin layer over experiments/encrypted_1r/encrypted_1r.py (the closed, pre-registered study), which
is imported and NEVER modified: the run loop, the crash/retry rule, the resume provenance check, the plaintext
comparator, the replays, the statistics and the acceptance rules (verdicts, except H1(b) amended before launch) are that file's functions.
Only these module-level names are rebound before any of them is called:

    CFG, ID, REPS, SEED      new configurations, new seed constant and new config IDs (disjoint streams)
    REPORT, SMOKE, PREREG    new output directories and the new pre-registration (the closed study's raw files,
                             results.json and PREREGISTRATION.md are never opened for writing)
    agreement                kappa from the paper's rule (dp.Agreement(kappa='auto'), Calibrate's derivation), checked
                             against the fixed table cs.kappa_for (they must agree, else the driver refuses)
    load_runs                the closed load_runs, then 'inf' strings (infinite bias-aware half-widths at eps = 0.5,
                             written so by ev.jsonable) decoded back to floats
    verdicts                 the closed verdicts with H1(b) amended before launch (coverage >= 0.94, no upper bound)
    cmd_design, cmd_summarize  the closed ones, plus the kappa / log2 Omega_f record, H2 marked not applicable and
                             the closed H1(b) band as a descriptive line

    python experiments/encrypted_1r_lowe/encrypted_1r_lowe.py design                 # plaintext regime check
    python experiments/encrypted_1r_lowe/encrypted_1r_lowe.py seeds                  # seed-disjointness check
    python experiments/encrypted_1r_lowe/encrypted_1r_lowe.py run --cfg I05 --reps N [--smoke]
    python experiments/encrypted_1r_lowe/encrypted_1r_lowe.py plain --cfg I05 --reps 10000 [--smoke]
    python experiments/encrypted_1r_lowe/encrypted_1r_lowe.py summarize [--smoke]

--smoke writes to experiments/_work/encrypted_1r_lowe/ (never counted, never in reports/).
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'encrypted_1r'))
import encrypted_1r as E1  # noqa: E402  (the closed study's driver: imported, never modified)
from encrypted_1r import E2, cs, dp, em, ev  # noqa: E402

# ------------------------------------------------------------------------------------------- the extension
SEED = 20261216                              # new seed constant, unused elsewhere in the repository (cmd_seeds)
CFG = {'I05': ('I', 0.5), 'I1': ('I', 1.0)}
ID = {'I05': 21, 'I1': 22}                   # new config IDs (encrypted_v2: 1-3, encrypted_1r: 11-13)
REPS = {'I05': 160, 'I1': 160}               # pre-registered counts (PREREGISTRATION.md)
PREREG = os.path.join('reports', 'encrypted_1r_lowe', 'PREREGISTRATION.md')
REPORT = os.path.join(ROOT, 'reports', 'encrypted_1r_lowe')
SMOKE = os.path.join(ROOT, 'experiments', '_work', 'encrypted_1r_lowe')

# Every earlier stream of this design (constants of the closed scripts, read from them, not copied).
EARLIER = {'encrypted_v2': (E2.SEED, dict(E2.ID)), 'encrypted_1r': (E1.SEED, dict(E1.ID))}


def _const(rel, name):
    """An integer constant `name = <int>` of a script, read from its source (the script is not imported: importing
    onerelease_stats/common1.py reads environment switches and sets up its own work directories)."""
    import re
    m = re.search(rf'^{name}\s*=\s*(\d+)', open(os.path.join(ROOT, rel)).read(), re.M)
    return int(m.group(1))


# Base seeds of the onerelease_stats / v2_stats families: every entropy they use is [BASE, ...] (common1.seed,
# real_coverage_1r, synthetic_1r with stream tags such as 21), so the whole family is the prefix set below.
EARLIER_BASES = {
    'onerelease_stats:NEW_BASE_SEED': _const('experiments/onerelease_stats/common1.py', 'NEW_BASE_SEED'),
    'onerelease_stats:SMOKE_BASE_SEED': _const('experiments/onerelease_stats/common1.py', 'SMOKE_BASE_SEED'),
    'v2_stats:BASE_SEED': _const('experiments/v2_stats/common2.py', 'BASE_SEED'),
}


def canon(e):
    """SeedSequence entropy in canonical form: numpy treats [a, b, c] and [a, b, c, 0] as the same entropy (the words
    are zero-padded), so trailing zeros are stripped; an integer seed n is the entropy [n]."""
    e = list(e) if isinstance(e, (tuple, list)) else [e]
    while len(e) > 1 and e[-1] == 0:
        e.pop()
    return tuple(int(x) for x in e)


def repo_base_seeds():
    """Every 8-digit 2026MMDD-style integer literal assigned or passed as a seed anywhere under experiments/ and
    implementation/ (other than this script): our SEED must not be one of them."""
    import re
    found = {}
    for top in ('experiments', 'implementation'):
        for d, _, fs in os.walk(os.path.join(ROOT, top)):
            if '_work' in d:
                continue
            for f in fs:
                if f.endswith('.py') and f != os.path.basename(__file__):
                    for m in re.finditer(r'\b(20\d{6})\b', open(os.path.join(d, f), errors='ignore').read()):
                        found.setdefault(int(m.group(1)), os.path.relpath(os.path.join(d, f), ROOT))
    return found


def agreement(cfg, meta, b):
    """The one-release agreement of the closed study (em.agreement, releases='one') with kappa='auto': Calibrate
    derives kappa by the paper's rule (max(kappa_min, kappa_run, kappa_L), implementation/vfr/dp.py)."""
    name, eps = CFG[cfg]
    return dataclasses.replace(E1.em.agreement(name, eps, meta, b), releases='one', kappa='auto')


def kappa_check(cfg, meta, b):
    """(kappa by the rule, kappa of the fixed table, log2 Omega_f, sigma_one); refuses if rule and table disagree."""
    cal = E1.calibration(agreement(cfg, meta, b))
    tab = cs.kappa_for(CFG[cfg][1])
    if int(cal['kappa']) != int(tab):
        raise SystemExit(f'refused: {cfg}: kappa by the rule {cal["kappa"]} differs from the table {tab}')
    return dict(kappa_rule=int(cal['kappa']), kappa_table=int(tab), n_rel=cal['n_rel'],
                sigma_one=E1.sigmas(cal)['sigma'], log2_Omega_f=calib_log2_omega(cal))


def calib_log2_omega(cal):
    for k in ('Omega_f', 'omega_f', 'Omega'):
        if k in cal:
            return math.log2(float(cal[k]))
    return None


def streams(cfg, reps, plain_reps, smoke_reps=2):
    """Every seed this study uses for cfg, canonical (canon): SeedSequence entropies and integer bootstrap seeds."""
    s, i = SEED, ID[cfg]
    ent = {(s, i, 0, k) for k in range(reps)} | {(s, i, 9, k) for k in range(smoke_reps)}
    ent |= {(s, i, 1, r) for r in range(plain_reps)} | {(s, i, 1, 10 ** 6)} | {(s, i, 2, r) for r in range(plain_reps)}
    ent |= {(s, i, 7)}
    ent |= {10 ** 6 * i + k for k in range(reps)} | {10 ** 6 * i + k + 500000 for k in range(smoke_reps)}
    return {canon(e) for e in ent}


def cmd_seeds(verbose=True):
    """Disjointness of this study's streams (canonical entropies, trailing zeros stripped) from each other, from every
    stream of encrypted_v2 and encrypted_1r (all configurations; counted, pilot/smoke, comparator and design streams
    at maximal counts), from the onerelease_stats / v2_stats families (every entropy with their base seed first), and
    from every 2026MMDD-style seed literal in the repository."""
    mine = {c: streams(c, REPS[c], E1.PLAIN_REPS) for c in CFG}
    old = {}
    for study, (s, ids) in EARLIER.items():
        for c, i in ids.items():
            ent = {(s, i, t, k) for t in (0, 9, 1, 2) for k in range(E1.PLAIN_REPS)} | {(s, i, 1, 10 ** 6), (s, i, 7)}
            ent |= {10 ** 6 * i + k for k in range(1000)} | {10 ** 6 * i + 500000 + k for k in range(1000)}
            old[f'{study}:{c}'] = {canon(e) for e in ent}
    out = {}
    cfgs = list(CFG)
    for x in range(len(cfgs)):
        for y in range(x + 1, len(cfgs)):
            out[f'{cfgs[x]}~{cfgs[y]}'] = len(mine[cfgs[x]] & mine[cfgs[y]])
    for c, e in mine.items():
        for k, eo in old.items():
            out[f'{c}~{k}'] = len(e & eo)
        for k, base in EARLIER_BASES.items():                 # the whole [base, ...] family
            out[f'{c}~{k}({base})'] = sum(1 for t in e if t[0] == base)
    bad = {k: v for k, v in out.items() if v}
    lits = repo_base_seeds()
    clash = {SEED: lits[SEED]} if SEED in lits else {}
    # integer bootstrap seeds elsewhere: encrypted_v2 < 4e6, encrypted_1r in [11e6, 14e6), other harnesses below 1e5
    # (500/900/1000 + k, encrypted_more 9000 + 1000 part + k, run_large ~5e4); ours lie in [21e6, 23e6)
    ints = sorted(t[0] for e in mine.values() for t in e if len(t) == 1)
    res = dict(SEED=SEED, ID=ID, earlier={k: dict(SEED=s, ID=ids) for k, (s, ids) in EARLIER.items()},
               earlier_bases=EARLIER_BASES, overlaps=out, seed_literal_clash=clash, all_disjoint=not bad and not clash,
               solve_seed_range=[ints[0], ints[-1]])
    if verbose:
        print(json.dumps(res, indent=1))
    if (bad or clash or SEED in {s for s, _ in EARLIER.values()} | set(EARLIER_BASES.values())
            or set(ID.values()) & {i for _, ids in EARLIER.values() for i in ids.values()} or ints[0] < 2 * 10 ** 7):
        raise SystemExit(f'seed streams overlap: {bad} {clash}')
    return res


_load_runs_closed = E1.load_runs
_NUM = ('theta', 'theta_lam', 'half_theta', 'half_beta_g', 'half_beta_m')


def _num(v):
    return float('nan') if v is None else float(v)     # ev.jsonable wrote +-inf as 'inf'/'-inf' and nan as null


def load_runs(cfg, smoke, check=True):
    """The closed study's load_runs, with the numeric vectors decoded back to floats. At eps = 0.5 the bias-aware
    half-widths are infinite (L_hat = 0 with the ridge on), which ev.jsonable stores as the string 'inf'; in the
    closed study they were always finite, so its summarize never met the string. Nothing else changes."""
    runs = _load_runs_closed(cfg, smoke, check)
    for r in runs:
        for k in _NUM:
            if isinstance(r.get(k), list):
                r[k] = [_num(v) for v in r[k]]
    return runs


_verdicts_closed = E1.verdicts


def verdicts(r):
    """The closed study's verdicts with H1(b) as amended before launch (PREREGISTRATION.md, Amendment A1): pooled
    Wald coverage >= 0.94, no upper bound. Every other key is the closed rule, unchanged."""
    v = _verdicts_closed(r)
    if 'H1b_pooled_within_band' in v:
        del v['H1b_pooled_within_band']
        v['H1b_pooled_not_below_094'] = bool(r['H1_wald_theta_lambda']['coverage'] >= 0.94)
    return v


def install():
    """Rebind the closed driver's module globals to this study (before any of its functions is called)."""
    E1.SEED, E1.CFG, E1.ID, E1.REPS = SEED, CFG, ID, REPS
    E1.PREREG, E1.REPORT, E1.SMOKE = PREREG, REPORT, SMOKE
    E1.agreement, E1.load_runs, E1.verdicts = agreement, load_runs, verdicts
    assert os.path.realpath(E1.REPORT) != os.path.realpath(os.path.join(ROOT, 'reports', 'encrypted_1r'))


_summarize_closed, _design_closed = E1.cmd_summarize, E1.cmd_design   # the closed study's, kept before rebinding


def cmd_summarize(a):
    """The closed study's summarize (same statistics and verdicts), then kappa and log2 Omega_f per configuration
    (rule vs table, and the values the runs recorded) added to this study's results.json."""
    _summarize_closed(a)
    dst = os.path.join(SMOKE if a.smoke else REPORT, 'results.json')
    out = json.load(open(dst))
    dR_, dO_, b, meta, *_ = E2.dataset()
    cal = {}
    for cfg in CFG:
        runs = E2.read_jsonl(E1.raw_path(cfg, a.smoke))
        lo = sorted({round(r['log2_Omega_f'], 6) for r in runs if r.get('log2_Omega_f') is not None})
        cal[cfg] = dict(kappa_check(cfg, meta, b), log2_Omega_f_runs=lo,
                        ridge_on_runs=out['results'].get(cfg, {}).get('ridge_on_runs'),
                        runs=out['results'].get(cfg, {}).get('runs'))
    out['calibration'] = cal
    out['seeds'] = dict(SEED=SEED, ID=ID)
    # H2 (bias-aware, ridge off) applies to no configuration of this study: rollup's 'passed: false, criteria: 0'
    # would read as a failure
    out['overall']['H2'] = dict(applicable=False)
    # descriptive only (not a verdict): the closed study's H1(b) band, so these results read on the same terms as I2
    out['descriptive_closed_H1b_band'] = {
        cfg: dict(coverage=r['H1_wald_theta_lambda']['coverage'], band=[0.94, 0.97],
                  within=bool(0.94 <= r['H1_wald_theta_lambda']['coverage'] <= 0.97))
        for cfg, r in out['results'].items() if 'H1_wald_theta_lambda' in r}
    ev.save_json(out, dst)
    print(json.dumps(cal, indent=1))


def cmd_design(a):
    dR_, dO_, b, meta, *_ = E2.dataset()
    for cfg in CFG:
        print(cfg, json.dumps(kappa_check(cfg, meta, b)))
    return _design_closed(a)


def main():
    install()
    if len(sys.argv) > 1 and sys.argv[1] == 'seeds':
        cmd_seeds()
        return
    cmd_seeds(verbose=False)                        # refuses before anything runs if any stream overlaps
    if len(sys.argv) > 1 and sys.argv[1] in ('run', 'plain'):
        dR_, dO_, b, meta, *_ = E2.dataset()
        for cfg in CFG:
            kappa_check(cfg, meta, b)               # refuses if the rule and the table disagree
    E1.cmd_summarize, E1.cmd_design = cmd_summarize, cmd_design
    # E1.main builds its dispatch table from the names below at call time
    E1.main()


if __name__ == '__main__':
    main()

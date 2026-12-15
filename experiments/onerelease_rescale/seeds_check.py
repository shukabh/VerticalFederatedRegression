"""Seed check of the rescale study (reports/onerelease_rescale/PREREGISTRATION.md), run by run_all.sh before anything.

The study's draws are [BASE, ...] SeedSequence entropies (experiments/onerelease_stats/common1.py: R uses
[BASE, 1, idx, k] for the cohorts, [BASE, 31, idx, k] for the noise and inference, and [BASE, 100 + s, idx, k] for a
recheck stream s), so a base that no earlier study uses gives draws that no earlier study drew.  Checked here:

  1. the counted base RESCALE_BASE_SEED (20261217) and the smoke base RESCALE_SMOKE_BASE_SEED (20261298) are integer
     literals nowhere else under experiments/ or implementation/ (every 8-digit 20YYMMDD-style literal of every .py and
     .sh file, as experiments/encrypted_1r_lowe's check), and differ from every earlier base seed: v2_stats, the closed
     one-release study and its smoke base, encrypted_v2, encrypted_1r, encrypted_1r_lowe;
  2. the integer seeds of the earlier encrypted studies (below 2.3e7, per study ranges in encrypted_1r_lowe) are not
     the canonical entropy [BASE] of ours (numpy treats an integer n as the entropy [n]): neither base lies in a range
     they use;
  3. the documented exception: task B reuses the closed study's B streams [20261215, 9, idx, f, e, tag] on purpose
     (common1.B_BASE_SEED), so the baselines reproduce and old and new one-release arms share their standard normals;
     B is an accuracy comparison with no coverage claim.  The check prints it and verifies B_BASE_SEED is that base.

    python experiments/onerelease_rescale/seeds_check.py      # exit 0 if disjoint, 1 otherwise; prints a JSON record
"""
from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
COMMON1 = os.path.join(ROOT, 'experiments', 'onerelease_stats', 'common1.py')


def const(rel, name):
    """An integer constant `name = <int>` read from a script's source (nothing is imported)."""
    m = re.search(rf'^{name}\s*=\s*(\d+)', open(os.path.join(ROOT, rel)).read(), re.M)
    if m is None:
        raise SystemExit(f'{rel}: no integer literal {name}')
    return int(m.group(1))


def literals(skip_lines):
    """{literal: [files]} of every 8-digit 20xxxxxx integer in .py and .sh files under experiments/ and implementation/,
    except the lines that define our own bases (skip_lines: (path, regex) pairs) and this study's directory."""
    found = {}
    for top in ('experiments', 'implementation'):
        for d, _, fs in os.walk(os.path.join(ROOT, top)):
            if '_work' in d or os.path.abspath(d).startswith(HERE):
                continue
            for f in fs:
                if not f.endswith(('.py', '.sh')):
                    continue
                path = os.path.join(d, f)
                for line in open(path, errors='ignore'):
                    if any(os.path.abspath(path) == p and re.match(rx, line) for p, rx in skip_lines):
                        continue
                    for m in re.finditer(r'\b(20\d{6})\b', line):
                        found.setdefault(int(m.group(1)), []).append(os.path.relpath(path, ROOT))
    return found


def main():
    mine = {'RESCALE_BASE_SEED': const('experiments/onerelease_stats/common1.py', 'RESCALE_BASE_SEED'),
            'RESCALE_SMOKE_BASE_SEED': const('experiments/onerelease_stats/common1.py', 'RESCALE_SMOKE_BASE_SEED')}
    earlier = {'v2_stats': const('experiments/v2_stats/common2.py', 'BASE_SEED'),
               'onerelease_stats': const('experiments/onerelease_stats/common1.py', 'NEW_BASE_SEED'),
               'onerelease_stats:smoke': const('experiments/onerelease_stats/common1.py', 'SMOKE_BASE_SEED'),
               'encrypted_v2': const('experiments/encrypted_v2/encrypted_v2.py', 'SEED'),
               'encrypted_1r': const('experiments/encrypted_1r/encrypted_1r.py', 'SEED'),
               'encrypted_1r_lowe': const('experiments/encrypted_1r_lowe/encrypted_1r_lowe.py', 'SEED')}
    lits = literals([(COMMON1, r'^RESCALE_(SMOKE_)?BASE_SEED\s*=')])
    clash = {k: lits[v] for k, v in mine.items() if v in lits}
    equal = {k: [e for e, s in earlier.items() if s == v] for k, v in mine.items()}
    equal = {k: v for k, v in equal.items() if v}
    # integer seeds of the encrypted studies: encrypted_v2 < 4e6, encrypted_1r in [11e6, 14e6), encrypted_1r_lowe in
    # [21e6, 23e6), other harnesses below 1e5 (experiments/encrypted_1r_lowe/encrypted_1r_lowe.py, cmd_seeds)
    int_ranges = [(0, 4 * 10 ** 6), (11 * 10 ** 6, 14 * 10 ** 6), (21 * 10 ** 6, 23 * 10 ** 6)]
    in_int = {k: v for k, v in mine.items() if any(lo <= v < hi for lo, hi in int_ranges)}
    same = len(set(mine.values())) == len(mine)
    sys.path.insert(0, os.path.join(ROOT, 'experiments', 'onerelease_stats'))
    os.environ['ONEREL_STUDY'] = 'rescale'
    for k in ('ONEREL_SMOKE', 'ONEREL_SEEDS', 'ONEREL_STREAM', 'ONEREL_TEST_RECHECK'):
        os.environ.pop(k, None)
    import common1 as c1                                   # the counted configuration of the rescale study
    b_ok = c1.B_BASE_SEED == earlier['onerelease_stats'] and c1.BASE_SEED == mine['RESCALE_BASE_SEED'] and c1.RESCALE
    res = dict(mine=mine, earlier=earlier, literal_clash=clash, equal_to_earlier=equal, in_integer_seed_ranges=in_int,
               bases_distinct=same, counted_R_base=c1.BASE_SEED, counted_B_base=c1.B_BASE_SEED,
               b_exception=('task B reuses the closed study B streams [20261215, 9, idx, f, e, tag] on purpose: the '
                            'baselines reproduce and old/new one-release arms share their standard normals'),
               b_exception_ok=b_ok, recheck_stream=c1.RECHECK_STREAM, spent_streams=list(c1.SPENT_STREAMS),
               all_disjoint=not clash and not equal and not in_int and same and b_ok)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res['all_disjoint'] else 1)


if __name__ == '__main__':
    main()

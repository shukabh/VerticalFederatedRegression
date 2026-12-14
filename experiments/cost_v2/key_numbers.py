"""Write reports/cost_v2/key_numbers.md: every headline number with its file and JSON path (from summary.json, which
analyze.py builds from raw/*.jsonl), so each can be checked.

    python experiments/cost_v2/key_numbers.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ccommon as cc  # noqa: E402

SUM = os.path.join(cc.REPORT, 'summary.json')


def get(d, path):
    for k in path:
        if isinstance(d, list):
            d = d[int(k)]
        else:
            d = d[k]
    return d


def main():
    S = json.load(open(SUM))
    sw = S['sweeps']

    def cid(sweep, frag):
        ks = [k for k in sw[sweep] if frag in k or k.endswith(frag.rstrip('$'))] if not frag.endswith('$') else \
            [k for k in sw[sweep] if k.endswith(frag[:-1])]
        if len(ks) != 1:
            raise KeyError((sweep, frag, ks))
        return ks[0]
    rows = []

    def add(label, path, unit='', d=1, note=''):
        v = get(S, path)
        if isinstance(v, float):
            v = f'{v:,.{d}f}'
        rows.append((label, f'{v} {unit}'.strip(), 'reports/cost_v2/summary.json', '.'.join(map(str, path)), note))
    M = 'median'
    for ns, lab in (('ns100000_', '106,496'), ('ns300000_', '303,104'), ('ns1000000_', '1,007,616'),
                    ('ns2000000_', '2,007,040'), ('ns2500000_', '2,506,752'), ('ns3000000_', '3,006,464')):
        c = cid('nbar', ns)
        add(f'run, end to end (parties\' span), n_bar_O = {lab}, p = 11', ['sweeps', 'nbar', c, 'span', M], 's')
        add(f'O total (no waiting), n_bar_O = {lab}', ['sweeps', 'nbar', c, 'O_total', M], 's')
        add(f'R total (no waiting), n_bar_O = {lab}', ['sweeps', 'nbar', c, 'R_total', M], 's')
        add(f'O peak RSS (VmHWM), n_bar_O = {lab}', ['sweeps', 'nbar', c, 'peak_O_MB', M], 'MB', 0)
        add(f'R peak RSS (VmHWM), n_bar_O = {lab}', ['sweeps', 'nbar', c, 'peak_R_MB', M], 'MB', 0)
        add(f'traffic incl. frame prefixes, n_bar_O = {lab}', ['sweeps', 'nbar', c, 'comm_MB', M], 'MiB')
    c = cid('nbar', 'ns1000000_')
    for ph in ('O.oprf_self', 'O.psi_preprocess', 'O.psi_eval', 'O.psi_sanitize', 'O.upload_convert', 'O.aggregate',
               'O.release', 'O.keygen', 'R.upload_encrypt', 'R.oprf', 'R.psi_link', 'R.keygen'):
        add(f'{ph}, n_bar_O = 1,007,616', ['sweeps', 'nbar', c, ph, M], 's', 2)
    add('O CPU time all threads, n_bar_O = 1,007,616', ['sweeps', 'nbar', c, 'cpu_O', M], 's', 0)
    add('upload bytes (R->O), n_bar_O = 1,007,616', ['sweeps', 'nbar', c, '_cfg', 'messages', 'sent:upload', 'bytes'], 'B')
    add('upload ciphertexts (c0 halves + seeds), n_bar_O = 1,007,616',
        ['sweeps', 'nbar', c, '_cfg', 'ciphertexts', 'R->O:upload', 'fields', 'upload_c0', 0])
    add('key message bytes (seed, p0, 13 rotation keys)', ['sweeps', 'nbar', c, '_cfg', 'messages', 'sent:keygen_R', 'bytes'], 'B')
    for p in (11, 21, 33, 65, 97, 129, 145):
        c = cid('p', f'_p{p}_')
        add(f'run, p = {p}, n_bar_O = 106,496', ['sweeps', 'p', c, 'span', M], 's')
        add(f'O aggregate, p = {p}', ['sweeps', 'p', c, 'O.aggregate', M], 's')
        add(f'O peak RSS, p = {p}', ['sweeps', 'p', c, 'peak_O_MB', M], 'MB', 0)
        add(f'R peak RSS, p = {p}', ['sweeps', 'p', c, 'peak_R_MB', M], 'MB', 0)
        add(f'traffic, p = {p}', ['sweeps', 'p', c, 'comm_MB', M], 'MiB')
        add(f'publication noise, R time, p = {p}', ['sweeps', 'p', c, 'publish_s', M], 's', 3)
    for nR in (2000, 10000, 50000, 100000, 200000):
        c = cid('nR', f'_nR{nR}$')
        add(f'run, n_R^max = {nR:,}, n_bar_O = 1,007,616', ['sweeps', 'nR', c, 'span', M], 's')
        add(f'O total, n_R^max = {nR:,}', ['sweeps', 'nR', c, 'O_total', M], 's')
        add(f'traffic, n_R^max = {nR:,}', ['sweeps', 'nR', c, 'comm_MB', M], 'MiB')
    for nb in ('4005888', '10002432'):
        add(f'O total, component measurement, n_bar_O = {int(nb):,}', ['comp', nb, 'O_total', M], 's')
        add(f'R total, component measurement, n_bar_O = {int(nb):,}', ['comp', nb, 'R_total', M], 's')
        add(f'peak RSS of the single component process, n_bar_O = {int(nb):,}', ['comp', nb, 'peak_MB', M], 'MB', 0)
        add(f'traffic (computed sizes), n_bar_O = {int(nb):,}', ['comp', nb, 'bytes_total_MB', M], 'MiB')
        add(f'run, e2e model EXTRAPOLATED, n_bar_O = {int(nb):,}', ['extrapolated', nb, 'span'], 's')
        add(f'O peak RSS, EXTRAPOLATED, n_bar_O = {int(nb):,}', ['extrapolated', nb, 'peak_O_MB'], 'MB', 0)
        add(f'R peak RSS, EXTRAPOLATED, n_bar_O = {int(nb):,}', ['extrapolated', nb, 'peak_R_MB'], 'MB', 0)
        for cond in ('10Mbit_100ms', '100Mbit_20ms', '100Mbit_100ms', '1000Mbit_20ms'):
            add(f'run over WAN {cond}, MODELLED + EXTRAPOLATED, n_bar_O = {int(nb):,}',
                ['wan', 'extrapolated', cond, 'predicted', nb], 's')
    for nb in ('106496', '1007616'):
        for k in ('O.keygen', 'R.keygen', 'span', 'comm_incl_zk_MB', 'zk_time_R', 'zk_time_O'):
            for side in ('off', 'on', 'delta'):
                try:
                    add(f'key proof {side}: {k}, n_bar_O = {int(nb):,}', ['zk', nb, k, side], '', 2)
                except (KeyError, TypeError):
                    pass
    for i, r in enumerate(S['wan']['emulated']):
        add(f"emulated run, {r['n_bar_O']:,} rows, {r['transport']} {r['wan']}, key proof {r['key_proof']}",
            ['wan', 'emulated', i, 'measured_span'], 's')
        if r.get('model_ratio'):
            add(f"replay model / emulated, same", ['wan', 'emulated', i, 'model_ratio'], '', 3)
    add('zk_rounds fitted', ['wan', 'zk_rounds_fit'])
    add('pre-specified hold-out checks passed', ['validation_pass', 'ok'], f"of {S['validation_pass']['checked']}")
    add('post-hoc model hold-out checks passed', ['validation_posthoc', 'ok'], f"of {S['validation_posthoc']['checked']}")
    for i, r in enumerate(S['offline']):
        add(f"offline quantile ({r['kind']}), p = {r['p']}, 10^6 draws, wall (4 jobs in parallel)", ['offline', i, 'wall'], 's', 0)
    with open(os.path.join(cc.REPORT, 'key_numbers.md'), 'w') as fh:
        fh.write('# cost_v2: key numbers\n\nGenerated by `experiments/cost_v2/key_numbers.py` from `summary.json` '
                 '(itself built by `analyze.py` from `raw/*.jsonl`). Medians over the uncontended repetitions. '
                 '"EXTRAPOLATED" and "MODELLED" mark numbers that were not measured.\n\n'
                 '| quantity | value | file | JSON path |\n|---|---|---|---|\n')
        for lab, v, f, p, _ in rows:
            fh.write(f'| {lab} | {v} | {f} | `{p}` |\n')
    print(len(rows), 'rows')


if __name__ == '__main__':
    main()

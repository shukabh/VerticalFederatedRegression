"""Medians of the one-release records of raw_partial_onerelease.jsonl, per code version, register size and p.
Only records with releases == 'one' and contended == False are used.  Run: python3 summarize.py"""
import json, os, statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PHASES = {  # protocol phase -> (O phase keys, R phase keys, message keys)
    'setup': (['keygen'], ['keygen'], ['O->R:public_params', 'R->O:keygen_R']),
    'link': (['oprf_self', 'psi_preprocess', 'oprf_requests', 'psi_eval', 'psi_sanitize'],
             ['oprf', 'psi_bfv', 'psi_link'],
             ['R->O:oprf_request', 'O->R:oprf_response', 'R->O:psi_keys', 'R->O:psi_query', 'O->R:psi_response']),
    'upload': (['upload_convert'], ['upload_encrypt'], ['R->O:upload']),
    'aggregate': (['aggregate'], [], []),
    'release': (['release'], ['release'], ['R->O:release_request', 'O->R:release']),
}


def phase(rec, party, key):
    ph = rec['phases']
    if party in ph:                       # nested schema (code version aba14f1d)
        return ph[party].get(key, 0.0)
    return ph.get(f'{party}.{key}', 0.0)  # flat schema (code version 3d0968af)


def summarize(rec):
    out = dict(wall=rec['wall'], O_cpu=rec['cpu_total']['O'], R_cpu=rec['cpu_total']['R'],
               comm_MiB=rec['comm_bytes'] / 2 ** 20, O_rss_MB=rec['peak_rss_MB']['O'],
               R_rss_MB=rec['peak_rss_MB']['R'], O_total=rec['O_total'], R_total=rec['R_total'])
    for name, (ok, rk, mk) in PHASES.items():
        out[f'{name}_O_s'] = sum(phase(rec, 'O', k) for k in ok)
        out[f'{name}_R_s'] = sum(phase(rec, 'R', k) for k in rk)
        out[f'{name}_MiB'] = sum(rec['ciphertexts'].get(k, {}).get('bytes', 0) for k in mk) / 2 ** 20
    return out


recs = [json.loads(l) for l in open(os.path.join(HERE, 'raw_partial_onerelease.jsonl')) if l.strip()]
cells = defaultdict(list)
for r in recs:
    if r['releases'] == 'one' and not r['contended']:
        cells[(r['code_version'], r['n_bar_O'], r['p'])].append(r)
for (cv, nb, p), rs in sorted(cells.items()):
    s = [summarize(r) for r in rs]
    med = {k: st.median(x[k] for x in s) for k in s[0]}
    print(f"code {cv}  n_bar_O {nb:,}  p {p}  reps {len(rs)}  n_rel {[r['calibration']['n_rel'] for r in rs]}  "
          f"threads {rs[0]['threads']}  matched n {rs[0]['n']}  n_R_max {rs[0].get('n_R_max')}")
    print('   ' + '  '.join(f'{k} {v:.2f}' for k, v in med.items()))

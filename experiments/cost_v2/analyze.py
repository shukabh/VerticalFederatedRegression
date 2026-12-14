"""Analysis of the cost_v2 runs (reports/cost_v2/PLAN.md and its amendment): medians, the pre-specified fits with
their hold-out validation, the component measurements and the extrapolation to 10^7 rows, the WAN validation and
the modelled WAN grid, tables (markdown + LaTeX), figures and summary.json.  Reads reports/cost_v2/raw/*.jsonl only.

    python experiments/cost_v2/analyze.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ccommon as cc  # noqa: E402
import wan_model as W  # noqa: E402

REP = cc.REPORT
RAW = cc.RAW
FIG = os.path.join(REP, 'figures')
TAB = os.path.join(REP, 'tables')
MB = 2 ** 20
TOTAL_MEM_GB = 15.71
SUMMARY = {}
SOURCES = {}          # key -> (file, json path) for key_numbers.md

PHASES_O = ['O.keygen', 'O.oprf_self', 'O.psi_preprocess', 'O.oprf_requests', 'O.psi_eval', 'O.psi_sanitize',
            'O.upload_convert', 'O.aggregate', 'O.release']
PHASES_R = ['R.keygen', 'R.oprf', 'R.psi_link', 'R.psi_bfv', 'R.upload_encrypt', 'R.release']
NB_TRAIN_MAX = 1_007_616


# ------------------------------------------------------------------------------------------- loading
def good(r):
    return (not r.get('error') and 'refused_run' not in r and not r.get('contended') and r.get('psi_exact') is True)


def load(sweep):
    return cc.load_jsonl(os.path.join(RAW, f'{sweep}.jsonl'))


def party_span(r):
    return max(r['t0'][x] + r['party_wall'][x] for x in ('R', 'O')) - min(r['t0'].values())


def metrics(r):
    m = dict(wall=r['wall'], span=party_span(r), O_total=r['O_total'], R_total=r['R_total'],
             O_total_old_def=r.get('O_total_old_def'), cpu_O=r['cpu_total']['O'], cpu_R=r['cpu_total']['R'],
             peak_O_MB=r['peak_rss_MB']['O'], peak_R_MB=r['peak_rss_MB']['R'],
             machine_used_GB=r['mem_before']['mem_available_GB'] - r['mem_available_min_GB'],
             comm_MB=r['comm_bytes_wire'] / MB, load_before=r['load_before'], ext_load=r['ext_load'])
    if 'comm_bytes_incl_zk' in r:
        m['comm_incl_zk_MB'] = r['comm_bytes_incl_zk'] / MB
        m['zk_MB'] = r['zk_bytes'] / MB
    for k, v in r['phases'].items():
        m[k] = v
    for k, v in r.get('phases_old_def', {}).items():
        m['old:' + k] = v
    for k, v in (r.get('zk_time') or {}).items():
        if v is not None:
            m['zk_time_' + k] = v
    if r.get('publish') and 'median' in r['publish']:
        m['publish_s'] = r['publish']['median']
        m['solve_s'] = r['publish']['solve_protocol_s']
    return m


def summarize(recs):
    """Median, min, max of every metric over the good records of one configuration."""
    ms = [metrics(r) for r in recs]
    keys = sorted(set().union(*[m.keys() for m in ms]))
    out = {}
    for k in keys:
        v = [m[k] for m in ms if m.get(k) is not None]
        if v:
            out[k] = dict(median=float(np.median(v)), min=float(min(v)), max=float(max(v)), n=len(v))
    r0 = recs[0]
    out['_cfg'] = dict(cfg=r0['cfg'], n_bar_O=r0['n_bar_O'], n_R_max=r0['n_R_max'], d_R=r0['d_R'], d_O=r0['d_O'],
                       p=r0['p'], key_proof=r0['key_proof'], transport=r0['transport'], wan=r0['wan'],
                       m=-(-r0['n_bar_O'] // 8192), T=r0['psi_O']['tables'], alpha=r0['psi_O']['alpha'],
                       D=r0['psi_O']['D'], n_rel=r0['calibration']['n_rel'], joint=r0['joint'],
                       E=(r0.get('aggregate_detail') or {}).get('n_entries'), reps=len(recs),
                       messages={k: v for k, v in r0['messages'].items()},
                       ciphertexts=r0['ciphertexts'], rounds_framed=r0['rounds_framed'],
                       code_version=r0.get('code_version'))
    return out


def by_cfg(recs):
    d = {}
    for r in recs:
        if good(r):
            d.setdefault(r['cfg'], []).append(r)
    return d


def med(s, k):
    return s[k]['median'] if k in s else None


# ------------------------------------------------------------------------------------------- fits
POSTHOC = False      # set by main(): the post-hoc PSI-evaluation model (see README), used only where labelled


def feats(name, c):
    nb, m, nR, T, al, E, dR, nrel = (c['n_bar_O'], c['m'], c['n_R_max'], c['T'], c['alpha'], c['E'], c['d_R'],
                                     c['n_rel'])
    if POSTHOC and name in ('O.psi_eval', 'R.psi_bfv'):
        D = c['D']                                   # powers cost ~ D per table, partition products ~ alpha D
        return [T * D, T * al * D]
    if name in ('O.oprf_self', 'O.psi_preprocess'):
        return [1.0, nb]
    if name in ('O.oprf_requests', 'R.oprf'):
        return [1.0, nR]
    if name in ('O.psi_eval', 'O.psi_sanitize', 'R.psi_bfv'):
        return [T, T * al]
    if name == 'R.psi_link':
        return [1.0, T, T * al]
    if name in ('O.upload_convert', 'R.upload_encrypt'):
        return [1.0, (dR + 2) * m]
    if name == 'O.aggregate':
        return [1.0, E * m, E]
    if name in ('O.release', 'R.release'):
        return [nrel]
    if name in ('O.keygen', 'R.keygen'):
        return [1.0]
    if name in ('peak_O_MB', 'peak_R_MB', 'machine_used_GB'):
        return [1.0, nb, (dR + 2) * m, E]
    raise KeyError(name)


def nnls_fit(rows, y):
    from scipy.optimize import nnls
    X = np.asarray(rows, float)
    y = np.asarray(y, float)
    w = 1.0 / np.maximum(np.abs(y), 1e-9)
    sc = np.maximum(np.abs(X).max(axis=0), 1e-300)
    coef, _ = nnls((X / sc) * w[:, None], y * w)
    return coef / sc


def predict_phase(fit, name, c):
    return float(np.dot(fit[name], feats(name, c)))


def wall_feats(pred_phases):
    s = pred_phases['O_total'] + pred_phases['R.upload_encrypt'] + pred_phases['R.oprf'] + pred_phases['R.psi_link']
    return [1.0, s]


def fit_all(train):
    """train: list of summaries.  Returns {name: coef}."""
    fit = {}
    for name in PHASES_O + PHASES_R + ['peak_O_MB', 'peak_R_MB', 'machine_used_GB']:
        rows, y = [], []
        for s in train:
            if name in s and s[name]['median'] > 0:
                rows.append(feats(name, s['_cfg']))
                y.append(s[name]['median'])
        if rows:
            fit[name] = nnls_fit(rows, y)
    rows, y = [], []
    for s in train:
        pp = predict_all(fit, s['_cfg'], with_wall=False)
        rows.append(wall_feats(pp))
        y.append(s['span']['median'])
    fit['span'] = nnls_fit(rows, y)
    return fit


def predict_all(fit, c, with_wall=True):
    out = {n: predict_phase(fit, n, c) for n in PHASES_O + PHASES_R + ['peak_O_MB', 'peak_R_MB', 'machine_used_GB']
           if n in fit}
    out['O_total'] = sum(out[n] for n in PHASES_O)
    out['R_total'] = sum(out[n] for n in PHASES_R if n != 'R.psi_bfv')
    if with_wall:
        out['span'] = float(np.dot(fit['span'], wall_feats(out)))
    return out


def validate(fit, tests, label):
    rows = []
    for s in tests:
        p = predict_all(fit, s['_cfg'])
        for name in PHASES_O + PHASES_R + ['O_total', 'R_total', 'span', 'peak_O_MB', 'peak_R_MB']:
            if name in s and name in p:
                meas = s[name]['median']
                big = name in ('O_total', 'R_total', 'span') or name.startswith('peak') or meas >= 2.0
                tol = 0.15 if name in ('O_total', 'span') else 0.25
                ratio = p[name] / meas if meas else None
                rows.append(dict(set=label, cfg=s['_cfg']['cfg'], n_bar_O=s['_cfg']['n_bar_O'], p=s['_cfg']['p'],
                                 n_R_max=s['_cfg']['n_R_max'], name=name, measured=meas, predicted=p[name],
                                 ratio=ratio, checked=big and not name.startswith('peak'),
                                 ok=(abs(ratio - 1) <= tol) if (ratio is not None and big) else None))
    return rows


# ------------------------------------------------------------------------------------------- component runs
COMP_MAP = {'O.keygen': ['O.keygen'], 'O.oprf_self': ['O.oprf_self'], 'O.psi_preprocess': ['O.psi_preprocess'],
            'O.oprf_requests': ['O.oprf_requests'], 'O.psi_eval': ['O.psi_eval'], 'O.psi_sanitize': ['O.psi_sanitize'],
            'O.aggregate': ['O.aggregate'], 'O.release': ['O.release'], 'R.keygen': ['R.keygen'],
            'R.oprf': ['R.oprf_blind', 'R.oprf_finalize'], 'R.psi_bfv': ['R.psi_query', 'R.psi_decode'],
            'R.psi_link': ['R.psi_keys_cuckoo', 'R.psi_query', 'R.psi_decode', 'R.link_finish'],
            'R.release': ['R.release']}


def comp_phases(r):
    ph = r['phases']
    out = {k: sum(ph[x]['wall'] for x in v if x in ph) for k, v in COMP_MAP.items()}
    out['O.upload_convert'] = ph['upload_streamed']['O_load']
    out['R.upload_encrypt'] = ph['upload_streamed']['R_encrypt']
    out['O.setup'] = ph['O.setup']['wall']
    out['O.psi_load_keys'] = ph['O.psi_load_keys']['wall']
    out['O_total'] = sum(out[n] for n in PHASES_O)
    out['R_total'] = sum(out[n] for n in PHASES_R if n != 'R.psi_bfv')
    out['peak_MB'] = r['peak_rss_MB']
    out['bytes_total_MB'] = r['bytes']['total'] / MB
    out['upload_MB'] = r['bytes']['upload'] / MB
    return out


def comp_summary(recs):
    d = {}
    for r in recs:
        if r.get('contended') or not r.get('psi_exact') or 'phases' not in r:
            continue
        d.setdefault(r['n_bar_O'], []).append(comp_phases(r) | dict(_r=r))
    out = {}
    for nb, lst in sorted(d.items()):
        keys = [k for k in lst[0] if k != '_r']
        out[nb] = {k: dict(median=float(np.median([x[k] for x in lst])), min=float(min(x[k] for x in lst)),
                           max=float(max(x[k] for x in lst)), n=len(lst)) for k in keys}
        r0 = lst[0]['_r']
        out[nb]['_cfg'] = dict(n_bar_O=nb, n_R_max=r0['n_R_max'], m=r0['m'], E=r0['n_entries'], d_R=4, d_O=6,
                               T=r0['phases']['O.setup']['tables'], alpha=r0['phases']['O.setup']['alpha'],
                               D=r0['phases']['O.setup']['D'],
                               n_rel=3 if not r0['joint'] else 2, p=11, cfg=f'comp_{nb}', reps=len(lst),
                               bytes=r0['bytes'])
    return out


# ------------------------------------------------------------------------------------------- WAN
def wan_analysis(lan_by_ns, lan_zk_by_ns, wan_recs):
    out = dict(emulated=[], zk_rounds=None, grid={})
    groups = by_cfg(wan_recs)
    # zk_rounds: fit on one condition, check on the other
    zk_pairs = {}
    for cid, recs in groups.items():
        r0 = recs[0]
        if r0['key_proof'] and r0['transport'] == 'wan':
            lan = lan_zk_by_ns.get(r0['n_bar_O'], [])
            zk_pairs[(r0['wan']['rate_mbit'], r0['wan']['rtt_ms'])] = [(l, e) for l in lan for e in recs]
    fits = {}
    for cond, pairs in zk_pairs.items():
        if pairs:
            z, _ = W.fit_zk_rounds(pairs, grid=range(0, 1001, 5))
            fits[str(cond)] = z
    out['zk_rounds_fit'] = fits
    zr = int(np.median(list(fits.values()))) if fits else 0
    out['zk_rounds'] = zr
    for cid, recs in sorted(groups.items()):
        r0 = recs[0]
        nb = r0['n_bar_O']
        lan = (lan_zk_by_ns if r0['key_proof'] else lan_by_ns).get(nb, [])
        meas = float(np.median([party_span(r) for r in recs]))
        row = dict(cfg=cid, n_bar_O=nb, transport=r0['transport'], key_proof=r0['key_proof'], wan=r0['wan'],
                   reps=len(recs), measured_span=meas, measured_wall=float(np.median([r['wall'] for r in recs])),
                   lan_span=float(np.median([party_span(l) for l in lan])) if lan else None)
        if r0['transport'] == 'wan' and lan:
            rate, rtt = r0['wan']['rate_mbit'], r0['wan']['rtt_ms']
            # for the key-proof conditions, the rounds fitted on the OTHER condition (out of sample)
            z = zr
            if r0['key_proof']:
                other = [v for k, v in fits.items() if k != str((rate, rtt))]
                z = other[0] if other else zr
            pred = float(np.median([W.replay(l, rate, rtt, zk_rounds=z)['wall'] for l in lan]))
            naive = float(np.median([W.simple_bound(l, rate, rtt) for l in lan]))
            row.update(model_span=pred, model_ratio=pred / meas, naive=naive, naive_ratio=naive / meas,
                       zk_rounds_used=z)
        out['emulated'].append(row)
    return out


def wan_grid(lan_groups, zr, rates=(10, 50, 100, 1000), rtts=(20, 50, 100)):
    grid = {}
    for cid, recs in lan_groups.items():
        g = {}
        for rate in rates:
            for rtt in rtts:
                g[f'{rate}Mbit_{rtt}ms'] = float(np.median([W.replay(r, rate, rtt, zk_rounds=zr)['wall'] for r in recs]))
        g['lan'] = float(np.median([party_span(r) for r in recs]))
        grid[cid] = g
    return grid


# ------------------------------------------------------------------------------------------- tables / figures
def fmt(x, d=1):
    if x is None:
        return '--'
    if isinstance(x, str):
        return x
    if abs(x) >= 1000 and d <= 1:
        return f'{x:,.0f}'
    return f'{x:.{d}f}'


def md_table(header, rows):
    s = '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n'
    for r in rows:
        s += '| ' + ' | '.join(str(x) for x in r) + ' |\n'
    return s


def tex_table(header, rows, caption, label, align=None):
    align = align or ('l' + 'r' * (len(header) - 1))
    esc = lambda x: str(x).replace('_', '\\_').replace('%', '\\%')   # noqa: E731
    s = ('\\begin{table}[ht]\n\\centering\\small\n\\caption{' + caption + '}\n\\label{' + label + '}\n'
         '\\begin{tabular}{@{}' + align + '@{}}\n\\toprule\n' + ' & '.join(esc(h) for h in header) + ' \\\\\n\\midrule\n')
    for r in rows:
        s += ' & '.join(esc(x) for x in r) + ' \\\\\n'
    return s + '\\bottomrule\n\\end{tabular}\n\\end{table}\n'


def put(key, value, file, path):
    SUMMARY[key] = value
    SOURCES[key] = (file, path)


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    S = {}
    raw = {sw: load(sw) for sw in ('nbar', 'zk', 'p', 'pcheck', 'nR', 'wan')}
    for sw, recs in raw.items():
        S[sw] = {cid: summarize(rs) for cid, rs in by_cfg(recs).items()}
    counts = {sw: dict(records=len(rs), good=sum(1 for r in rs if good(r)),
                       contended=sum(1 for r in rs if r.get('contended')),
                       errors=sum(1 for r in rs if r.get('error')),
                       refused=sum(1 for r in rs if 'refused_run' in r),
                       psi_not_exact=sum(1 for r in rs if 'psi_exact' in r and not r['psi_exact']))
              for sw, rs in raw.items()}
    SUMMARY['run_counts'] = counts
    nbar = sorted(S['nbar'].values(), key=lambda s: s['_cfg']['n_bar_O'])
    psw = sorted(S['p'].values(), key=lambda s: s['_cfg']['p'])
    pck = list(S['pcheck'].values())
    nRs = sorted(S['nR'].values(), key=lambda s: s['_cfg']['n_R_max'])
    nR20 = [s for s in nbar if s['_cfg']['n_bar_O'] == NB_TRAIN_MAX]
    # ---------------- fits (pre-specified training / hold-out sets)
    train = [s for s in nbar if s['_cfg']['n_bar_O'] <= NB_TRAIN_MAX] + \
            [s for s in psw if s['_cfg']['p'] <= 65] + [s for s in nRs if s['_cfg']['n_R_max'] <= 50_000]
    hold = dict(nbar=[s for s in nbar if s['_cfg']['n_bar_O'] > NB_TRAIN_MAX],
                p=[s for s in psw if s['_cfg']['p'] > 65] + pck,
                nR=[s for s in nRs if s['_cfg']['n_R_max'] > 50_000])
    fit = fit_all(train)
    val = []
    for k, v in hold.items():
        val += validate(fit, v, 'holdout_' + k)
    val += validate(fit, train, 'train')
    comp = comp_summary(cc.load_jsonl(os.path.join(RAW, 'comp.jsonl')))
    comp_hold = [c for nb, c in comp.items() if nb > 2_600_000]
    for c in comp_hold:                                   # compute phases only (no wall, no memory comparable)
        p = predict_all(fit, c['_cfg'])
        for name in PHASES_O + PHASES_R + ['O_total', 'R_total']:
            meas = c[name]['median']
            big = name in ('O_total', 'R_total') or meas >= 2.0
            tol = 0.15 if name == 'O_total' else 0.25
            val.append(dict(set='holdout_comp', cfg=c['_cfg']['cfg'], n_bar_O=c['_cfg']['n_bar_O'], p=11,
                            n_R_max=c['_cfg']['n_R_max'], name=name, measured=meas, predicted=p[name],
                            ratio=p[name] / meas if meas else None, checked=big,
                            ok=(abs(p[name] / meas - 1) <= tol) if (meas and big) else None))
    fit_full_pre = fit_all(train + sum(hold.values(), []))
    SUMMARY['fit'] = dict(train=[s['_cfg']['cfg'] for s in train], coef={k: list(map(float, v)) for k, v in fit.items()},
                          coef_refit_all={k: list(map(float, v)) for k, v in fit_full_pre.items()})
    SUMMARY['validation'] = val
    chk = [v for v in val if v['set'] != 'train' and v['checked']]
    SUMMARY['validation_pass'] = dict(checked=len(chk), ok=sum(1 for v in chk if v['ok']),
                                      failed=[(v['set'], v['cfg'], v['name'], round(v['ratio'], 3)) for v in chk
                                              if not v['ok']])
    # post-hoc model for the PSI evaluation (not pre-specified; labelled as such in the report)
    global POSTHOC
    POSTHOC = True
    fit_ph = fit_all(train)
    val_ph = []
    for k, v in hold.items():
        val_ph += validate(fit_ph, v, 'holdout_' + k)
    for c in comp_hold:
        p = predict_all(fit_ph, c['_cfg'])
        for name in PHASES_O + PHASES_R + ['O_total', 'R_total']:
            meas = c[name]['median']
            val_ph.append(dict(set='holdout_comp', cfg=c['_cfg']['cfg'], n_bar_O=c['_cfg']['n_bar_O'], p=11,
                               name=name, measured=meas, predicted=p[name], ratio=p[name] / meas if meas else None,
                               checked=name in ('O_total', 'R_total') or meas >= 2.0,
                               ok=(abs(p[name] / meas - 1) <= (0.15 if name == 'O_total' else 0.25)) if meas else None))
    chk = [v for v in val_ph if v['checked']]
    SUMMARY['validation_posthoc'] = dict(model='O.psi_eval, R.psi_bfv ~ T (a D + b alpha D)', rows=val_ph,
                                         checked=len(chk), ok=sum(1 for v in chk if v['ok']),
                                         failed=[(v['set'], v['cfg'], v['name'], round(v['ratio'], 3))
                                                 for v in chk if not v['ok']])
    fit_full = fit_all(train + sum(hold.values(), []))      # refit on all e2e points, post-hoc PSI model
    SUMMARY['fit']['coef_refit_all_posthoc'] = {k: list(map(float, v)) for k, v in fit_full.items()}
    # comp vs e2e at 1M and 2M
    cve = []
    for s in nbar:
        nb = s['_cfg']['n_bar_O']
        if nb in comp:
            for name in PHASES_O + PHASES_R + ['O_total']:
                if name in s:
                    cve.append(dict(n_bar_O=nb, name=name, e2e=s[name]['median'], comp=comp[nb][name]['median'],
                                    ratio=comp[nb][name]['median'] / s[name]['median'] if s[name]['median'] else None))
            cve.append(dict(n_bar_O=nb, name='bytes_MB', e2e=s['comm_MB']['median'],
                            comp=comp[nb]['bytes_total_MB']['median'],
                            ratio=comp[nb]['bytes_total_MB']['median'] / s['comm_MB']['median']))
    SUMMARY['comp_vs_e2e'] = cve
    SUMMARY['comp'] = {str(k): {kk: vv for kk, vv in v.items() if kk != '_cfg'} | dict(cfg=v['_cfg'])
                       for k, v in comp.items()}
    # extrapolation of the e2e model (refit on all) to 4M and 10^7
    extra = {}
    for nb in sorted(set([4_005_888, 10_002_432] + list(comp.keys()))):
        c = dict(n_bar_O=nb, m=-(-nb // 8192), n_R_max=20_000, d_R=4, d_O=6, p=11,
                 E=nbar[0]['_cfg']['E'], n_rel=nbar[0]['_cfg']['n_rel'])
        from vfr import psi as P
        pp = P.PSIParams()
        D, al, _ = pp.sizes(nb)
        c.update(T=pp.tables(20_000)[0], alpha=al, D=D)
        e = predict_all(fit_full, c)
        e['upload_MB'] = (4 + 2) * c['m'] * (524_288 + 32) / MB
        extra[str(nb)] = e
    SUMMARY['extrapolated'] = extra
    # ---------------- WAN
    lan_by_ns = {}
    for cid, rs in by_cfg(raw['nbar']).items():
        lan_by_ns.setdefault(rs[0]['n_bar_O'], []).extend(rs)
    lan_zk = {}
    for cid, rs in by_cfg(raw['zk']).items():
        if rs[0]['key_proof']:
            lan_zk.setdefault(rs[0]['n_bar_O'], []).extend(rs)
    wa = wan_analysis(lan_by_ns, lan_zk, raw['wan'])
    lan_groups = {}
    for sw in ('nbar', 'p', 'pcheck', 'nR', 'zk'):
        lan_groups.update(by_cfg(raw[sw]))
    wa['grid'] = wan_grid(lan_groups, wa['zk_rounds'])
    # WAN at sizes without a trace: extra time over LAN = a + b x (upload bits / rate), fitted per condition on the
    # paper-configuration LAN replays (n_bar sweep), then applied to the extrapolated LAN run (labelled modelled)
    wext = {}
    for cond in next(iter(wa['grid'].values())):
        if cond == 'lan':
            continue
        rate = float(cond.split('Mbit')[0])
        xs, ys = [], []
        for s in nbar:
            g = wa['grid'].get(s['_cfg']['cfg'])
            up = s['_cfg']['messages']['sent:upload']['bytes']
            xs.append(8.0 * up / (rate * 1e6))
            ys.append(g[cond] - g['lan'])
        b, a = np.polyfit(xs, ys, 1)
        resid = max(abs((a + b * x) - y) / max(y, 1e-9) for x, y in zip(xs, ys))
        e = {}
        for nb, ex in extra.items():
            up = (4 + 2) * (-(-int(nb) // 8192)) * (524_288 + 32 + 40)
            e[nb] = ex['span'] + a + b * 8.0 * up / (rate * 1e6)
        wext[cond] = dict(a=float(a), b=float(b), max_rel_resid=float(resid), predicted=e)
    wa['extrapolated'] = wext
    SUMMARY['wan'] = wa
    # ---------------- zk and publication increments
    zk = {}
    for nb in sorted({s['_cfg']['n_bar_O'] for s in S['zk'].values()}):
        off = [s for s in S['zk'].values() if s['_cfg']['n_bar_O'] == nb and not s['_cfg']['key_proof']]
        on = [s for s in S['zk'].values() if s['_cfg']['n_bar_O'] == nb and s['_cfg']['key_proof']]
        if off and on:
            a, b = off[0], on[0]
            zk[str(nb)] = {k: dict(off=med(a, k), on=med(b, k), delta=(med(b, k) - med(a, k))
                                   if med(a, k) is not None and med(b, k) is not None else None)
                           for k in ('span', 'wall', 'O_total', 'R_total', 'O.keygen', 'R.keygen', 'peak_O_MB',
                                     'peak_R_MB', 'comm_MB', 'comm_incl_zk_MB', 'zk_time_R', 'zk_time_O', 'cpu_O',
                                     'cpu_R')}
    SUMMARY['zk'] = zk
    pub = []
    for s in nbar + psw + pck:
        if 'publish_s' in s:
            pub.append(dict(cfg=s['_cfg']['cfg'], p=s['_cfg']['p'], n_bar_O=s['_cfg']['n_bar_O'],
                            publish_s=med(s, 'publish_s'), solve_s=med(s, 'solve_s'), R_total=med(s, 'R_total')))
    SUMMARY['publication'] = pub
    SUMMARY['offline'] = [r for r in cc.load_jsonl(os.path.join(RAW, 'offline.jsonl')) if 'error' not in r]
    SUMMARY['sweeps'] = {sw: {cid: s for cid, s in v.items()} for sw, v in S.items()}
    with open(os.path.join(REP, 'summary.json'), 'w') as fh:
        json.dump(cc.jsonable(SUMMARY), fh, indent=1)
    zkw = []
    for f in ('zk', 'wan'):
        for r in raw[f]:
            if good(r) and r['key_proof']:
                e = [x for x in r['events_R'] if x['ev'] == 'zk'][0]
                zkw.append(dict(sweep=f, n_bar_O=r['n_bar_O'], wan=r['wan'], block_s=e['t_done'] - e['t_call'],
                                proof_s=e['stats'].get('t_total'), bytes=r['zk_bytes']))
    SUMMARY['zk_blocks'] = zkw
    with open(os.path.join(REP, 'summary.json'), 'w') as fh:
        json.dump(cc.jsonable(SUMMARY), fh, indent=1)
    write_tables(S, nbar, psw, pck, nRs, comp, extra, wa, zk, pub)
    figures(nbar, psw, pck, nRs, comp, extra, fit_full, wa)
    print(json.dumps(SUMMARY['validation_pass'], indent=1))
    print(json.dumps(counts, indent=1))


def write_tables(S, nbar, psw, pck, nRs, comp, extra, wa, zk, pub):
    T = {}
    # n_bar sweep
    hdr = ['n_bar_O', 'reps', 'run (s)', 'O total (s)', 'R total (s)'] + [p.split('.', 1)[1] for p in PHASES_O] + \
          ['peak O / R (MB)', 'machine used (GB)', 'traffic (MiB)', 'load before (max)', 'ext load (max)']
    rows = []
    for s in nbar:
        c = s['_cfg']
        rows.append([f"{c['n_bar_O']:,}", c['reps'], fmt(med(s, 'span')), fmt(med(s, 'O_total')),
                     fmt(med(s, 'R_total'))] + [fmt(med(s, p), 2) for p in PHASES_O] +
                    [f"{med(s, 'peak_O_MB'):,.0f} / {med(s, 'peak_R_MB'):,.0f}", fmt(med(s, 'machine_used_GB'), 2),
                     fmt(med(s, 'comm_MB')), fmt(s['load_before']['max'], 2), fmt(s['ext_load']['max'], 2)])
    T['nbar'] = md_table(hdr, rows)
    # p sweep
    hdr = ['p', 'd_R / d_O', 'entries |E|', 'n_bar_O', 'reps', 'run (s)', 'O total (s)', 'O aggregate (s)',
           'R total (s)', 'R upload enc. (s)', 'peak O / R (MB)', 'traffic (MiB)', 'publication (s)']
    rows = []
    for s in psw + pck:
        c = s['_cfg']
        rows.append([c['p'], f"{c['d_R']} / {c['d_O']}", c['E'], f"{c['n_bar_O']:,}", c['reps'], fmt(med(s, 'span')),
                     fmt(med(s, 'O_total')), fmt(med(s, 'O.aggregate')), fmt(med(s, 'R_total')),
                     fmt(med(s, 'R.upload_encrypt'), 2), f"{med(s, 'peak_O_MB'):,.0f} / {med(s, 'peak_R_MB'):,.0f}",
                     fmt(med(s, 'comm_MB')), fmt(med(s, 'publish_s'), 3)])
    T['p'] = md_table(hdr, rows)
    # nR sweep (with 20k from nbar)
    hdr = ['n_R^max', 'tables', 'reps', 'run (s)', 'O total (s)', 'O.oprf_requests', 'O.psi_eval', 'O.psi_sanitize',
           'R.oprf', 'R.psi_link', 'peak O / R (MB)', 'traffic (MiB)']
    rows = []
    nr_all = sorted(nRs + [s for s in nbar if s['_cfg']['n_bar_O'] == NB_TRAIN_MAX], key=lambda s: s['_cfg']['n_R_max'])
    for s in nr_all:
        c = s['_cfg']
        rows.append([f"{c['n_R_max']:,}", c['T'], c['reps'], fmt(med(s, 'span')), fmt(med(s, 'O_total')),
                     fmt(med(s, 'O.oprf_requests'), 2), fmt(med(s, 'O.psi_eval')), fmt(med(s, 'O.psi_sanitize')),
                     fmt(med(s, 'R.oprf')), fmt(med(s, 'R.psi_link')),
                     f"{med(s, 'peak_O_MB'):,.0f} / {med(s, 'peak_R_MB'):,.0f}", fmt(med(s, 'comm_MB'))])
    T['nR'] = md_table(hdr, rows)
    # component + extrapolation
    hdr = ['n_bar_O', 'source', 'O total (s)', 'R total (s)', 'O.oprf_self', 'O.psi_preprocess', 'O.psi_eval',
           'O.psi_sanitize', 'O.upload_convert', 'O.aggregate', 'R.upload_encrypt', 'run (s)', 'peak (MB)',
           'traffic (MiB)']
    rows = []
    for nb, c in comp.items():
        rows.append([f'{nb:,}', f"component, measured ({c['_cfg']['reps']} reps)", fmt(c['O_total']['median']),
                     fmt(c['R_total']['median']), fmt(c['O.oprf_self']['median']), fmt(c['O.psi_preprocess']['median']),
                     fmt(c['O.psi_eval']['median']), fmt(c['O.psi_sanitize']['median']),
                     fmt(c['O.upload_convert']['median']), fmt(c['O.aggregate']['median']),
                     fmt(c['R.upload_encrypt']['median']), '--', f"{c['peak_MB']['median']:,.0f} (one process)",
                     fmt(c['bytes_total_MB']['median'])])
    for nb, e in extra.items():
        rows.append([f'{int(nb):,}', 'e2e model, EXTRAPOLATED' if int(nb) > 3_100_000 else 'e2e model (fit)',
                     fmt(e['O_total']), fmt(e['R_total']), fmt(e['O.oprf_self']), fmt(e['O.psi_preprocess']),
                     fmt(e['O.psi_eval']), fmt(e['O.psi_sanitize']), fmt(e['O.upload_convert']), fmt(e['O.aggregate']),
                     fmt(e['R.upload_encrypt']), fmt(e['span']),
                     f"O {e['peak_O_MB']:,.0f} / R {e['peak_R_MB']:,.0f}", '--'])
    T['large'] = md_table(hdr, rows)
    # WAN emulated
    hdr = ['n_bar_O', 'link', 'key proof', 'reps', 'emulated run (s)', 'LAN run (s)', 'replay model (s)',
           'model / emulated', 'naive model / emulated']
    rows = []
    for r in wa['emulated']:
        link = 'TCP, unshaped' if r['transport'] == 'tcp' else f"{r['wan']['rate_mbit']} Mbit/s, {r['wan']['rtt_ms']} ms"
        rows.append([f"{r['n_bar_O']:,}", link, 'on' if r['key_proof'] else 'off', r['reps'], fmt(r['measured_span']),
                     fmt(r['lan_span']), fmt(r.get('model_span')), fmt(r.get('model_ratio'), 3),
                     fmt(r.get('naive_ratio'), 3)])
    T['wan_emulated'] = md_table(hdr, rows)
    # WAN modelled grid for the paper configuration sizes
    keys = ['lan', '10Mbit_20ms', '10Mbit_100ms', '50Mbit_50ms', '100Mbit_20ms', '100Mbit_100ms', '1000Mbit_20ms']
    rows = []
    for s in nbar:
        g = wa['grid'].get(s['_cfg']['cfg'])
        if g:
            rows.append([f"{s['_cfg']['n_bar_O']:,}"] + [fmt(g[k]) for k in keys])
    T['wan_modelled'] = md_table(['n_bar_O (paper config)'] + keys, rows)
    rows = []
    for cond, v in wa.get('extrapolated', {}).items():
        rows.append([cond, fmt(v['b'], 3), fmt(v['a'], 2), fmt(v['max_rel_resid'], 3)] +
                    [fmt(v['predicted'][k]) for k in sorted(v['predicted'], key=int) if int(k) > 3_100_000])
    T['wan_extrapolated'] = md_table(['condition', 'slope on upload/rate', 'intercept (s)', 'max rel. resid. (fit)',
                                      '4,005,888: run (s), MODELLED+EXTRAPOLATED',
                                      '10,002,432: run (s), MODELLED+EXTRAPOLATED'], rows)
    # zk / publication
    rows = []
    for nb, z in zk.items():
        for k, v in z.items():
            rows.append([f'{int(nb):,}', k, fmt(v['off'], 2), fmt(v['on'], 2), fmt(v['delta'], 2)])
    T['zk'] = md_table(['n_bar_O', 'metric', 'key proof off', 'on', 'increment'], rows)
    T['publication'] = md_table(['config', 'p', 'n_bar_O', 'publication (s, R)', "R's solve (s)", 'R total (s)'],
                                [[p['cfg'], p['p'], f"{p['n_bar_O']:,}", fmt(p['publish_s'], 3), fmt(p['solve_s'], 3),
                                  fmt(p['R_total'])] for p in pub])
    # bytes per message (paper configuration)
    msgs = sorted({k for s in nbar for k in s['_cfg']['messages']})
    rows = []
    for k in msgs:
        rows.append([k] + [fmt(s['_cfg']['messages'].get(k, {}).get('bytes', 0) / MB, 3) for s in nbar])
    T['messages'] = md_table(['message (R\'s view)'] + [f"{s['_cfg']['n_bar_O']:,}" for s in nbar], rows)
    # old (threshold era) vs new (single key)
    T['old_vs_new'], tex = old_vs_new(nbar, nRs)
    for k, v in T.items():
        with open(os.path.join(TAB, f'{k}.md'), 'w') as fh:
            fh.write(v)
    with open(os.path.join(TAB, 'old_vs_new.tex'), 'w') as fh:
        fh.write(tex)
    with open(os.path.join(TAB, 'scaling.tex'), 'w') as fh:
        fh.write(scaling_tex(nbar, psw, nRs, comp, extra))


OLD_LARGE = os.path.join(cc.ROOT, 'reports', 'large', 'summary.json')
OLD_SK = os.path.join(cc.ROOT, 'reports', 'singlekey', 'summary.json')


def old_vs_new(nbar, nRs):
    ol = json.load(open(OLD_LARGE))
    sk = json.load(open(OLD_SK))
    sizes = [(106_496, '100k', 'A100k_Istd_e1'), (303_104, '300k', None), (1_007_616, '1M', 'A1M_Istd_e1')]
    new = {s['_cfg']['n_bar_O']: s for s in nbar}
    n100 = [s for s in nRs if s['_cfg']['n_R_max'] == 100_000]
    hdr = ['', '106,496', '303,104', '1,007,616', '1,007,616 (n_R^max 100k)']
    rows = []

    def oldv(size, f):
        key = size if size != '1M100' else '1M, n_R^max 100k'
        return f(ol['cost'][key]) if key in ol['cost'] else None

    def skv(cell, f):
        return f(sk['cost'][cell]['before']) if cell and cell in sk['cost'] else None
    cols = [(106_496, '100k', 'A100k_Istd_e1'), (303_104, '300k', None), (1_007_616, '1M', 'A1M_Istd_e1'),
            ('1M100', '1M100', None)]

    def newv(nb, k):
        s = n100[0] if nb == '1M100' and n100 else new.get(nb)
        return med(s, k) if s else None
    spec = [
        ('O total, threshold key, 1-thread OPRF (old, s)', lambda nb, sz, cell: oldv(sz, lambda c: c['O_total']['measured'])),
        ('O total, threshold key, parallel OPRF (old, s)', lambda nb, sz, cell: skv(cell, lambda c: c['O_total'])),
        ('O total, single key (new, old phase definitions, s)', lambda nb, sz, cell: newv(nb, 'O_total_old_def')),
        ('O total, single key (new, no waiting, s)', lambda nb, sz, cell: newv(nb, 'O_total')),
        ('run end to end, threshold, 1-thread OPRF (old, s)', lambda nb, sz, cell: oldv(sz, lambda c: c['wall_run'])),
        ('run end to end, threshold, parallel OPRF (old, s)', lambda nb, sz, cell: skv(cell, lambda c: c['wall_run'])),
        ('run end to end, single key (new, s)', lambda nb, sz, cell: newv(nb, 'wall')),
        ('O CPU, all threads, threshold 1-thread OPRF (old, s)', lambda nb, sz, cell: float(ol['cpu_O'][sz if sz != '1M100' else '1M, n_R^max 100k'])),
        ('O CPU, all threads, single key (new, s)', lambda nb, sz, cell: newv(nb, 'cpu_O')),
        ('peak RSS O, old (ru_maxrss, may be floored by the harness, MB)', lambda nb, sz, cell: oldv(sz, lambda c: c['peak_rss_MB']['O'])),
        ('peak RSS R, old (ru_maxrss, may be floored by the harness, MB)', lambda nb, sz, cell: oldv(sz, lambda c: c['peak_rss_MB']['R'])),
        ('peak RSS O, new (VmHWM, MB)', lambda nb, sz, cell: newv(nb, 'peak_O_MB')),
        ('peak RSS R, new (VmHWM, MB)', lambda nb, sz, cell: newv(nb, 'peak_R_MB')),
        ('traffic, threshold (old, MiB)', lambda nb, sz, cell: oldv(sz, lambda c: c['comm_MB'])),
        ('traffic, single key (new, MiB, incl. 8-byte frame prefixes)', lambda nb, sz, cell: newv(nb, 'comm_MB')),
    ]
    for name, f in spec:
        vals = []
        for nb, sz, cell in cols:
            try:
                vals.append(f(nb, sz, cell))
            except Exception:  # noqa: BLE001
                vals.append(None)
        rows.append([name] + [fmt(v) for v in vals])
    tex = tex_table(hdr, rows, 'Cost of one run, threshold-key design of earlier drafts (old: reports/large, mean of 3 runs; '
                    'reports/singlekey "before", one run) against the single-key design (new: reports/cost\\_v2, median of '
                    '3 runs). Setting I, $\\varepsilon = 1$, four threads per party, four parallel entries at O.',
                    'tab:cost_v2_old_new', 'l' + 'r' * 4)
    return md_table(hdr, rows), tex


def scaling_tex(nbar, psw, nRs, comp, extra):
    rows = [[f"{s['_cfg']['n_bar_O']:,}", fmt(med(s, 'O_total')), fmt(med(s, 'R_total')), fmt(med(s, 'span')),
             f"{med(s, 'peak_O_MB') / 1024:.2f} / {med(s, 'peak_R_MB') / 1024:.2f}", fmt(med(s, 'comm_MB')), 'measured']
            for s in nbar]
    for nb, c in comp.items():
        if nb > 3_100_000:
            rows.append([f'{nb:,}', fmt(c['O_total']['median']), fmt(c['R_total']['median']), '--',
                         f"{c['peak_MB']['median'] / 1024:.2f} (1 process)", fmt(c['bytes_total_MB']['median']),
                         'component'])
    for nb, e in extra.items():
        if int(nb) > 3_100_000:
            rows.append([f'{int(nb):,}', fmt(e['O_total']), fmt(e['R_total']), fmt(e['span']),
                         f"{e['peak_O_MB'] / 1024:.2f} / {e['peak_R_MB'] / 1024:.2f}", '--', 'extrapolated'])
    t1 = tex_table(['$\\bar n_O$', 'O (s)', 'R (s)', 'run (s)', 'peak O / R (GB)', 'traffic (MiB)', 'source'], rows,
                   'Single-key cost against the register size ($p = 11$, $n_R^{\\max} = 20{,}000$).', 'tab:cost_v2_nbar')
    rows = [[s['_cfg']['p'], s['_cfg']['E'], fmt(med(s, 'O.aggregate')), fmt(med(s, 'O_total')), fmt(med(s, 'span')),
             f"{med(s, 'peak_O_MB') / 1024:.2f} / {med(s, 'peak_R_MB') / 1024:.2f}", fmt(med(s, 'comm_MB'))] for s in psw]
    t2 = tex_table(['$p$', '$|\\mathcal E|$', 'O aggregate (s)', 'O (s)', 'run (s)', 'peak O / R (GB)', 'traffic (MiB)'],
                   rows, 'Single-key cost against the number of features ($\\bar n_O = 106{,}496$).', 'tab:cost_v2_p')
    return t1 + '\n' + t2


def figures(nbar, psw, pck, nRs, comp, extra, fit, wa):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
    # 1: O's phases and totals vs n_bar, with component points and extrapolation
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    x = [s['_cfg']['n_bar_O'] for s in nbar]
    for i, ph in enumerate(['O.oprf_self', 'O.psi_preprocess', 'O.psi_eval', 'O.aggregate', 'O.upload_convert']):
        ax[0].plot(x, [med(s, ph) for s in nbar], 'o-', color=C[i], lw=2, ms=4, label=ph)
        cx = sorted(comp)
        ax[0].plot(cx, [comp[k][ph]['median'] for k in cx], 's', mfc='none', color=C[i], ms=6)
    ax[0].plot(x, [med(s, 'O_total') for s in nbar], 'o-', color='#191919', lw=2, ms=4, label='O total')
    cx = sorted(comp)
    ax[0].plot(cx, [comp[k]['O_total']['median'] for k in cx], 's', mfc='none', color='#191919', ms=6,
               label='component measurement')
    ex = sorted(int(k) for k in extra)
    ax[0].plot(ex, [extra[str(k)]['O_total'] for k in ex], '--', color='#191919', lw=1, label='e2e model (refit)')
    ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_xlabel('register rows n_bar_O'); ax[0].set_ylabel('wall time (s)')
    ax[0].set_title("O's phases (p = 11, n_R^max = 20,000)")
    ax[0].legend(fontsize=7, frameon=False, loc='upper left')
    ax[1].plot(x, [med(s, 'peak_O_MB') / 1024 for s in nbar], 'o-', color=C[0], lw=2, ms=4, label='O peak RSS')
    ax[1].plot(x, [med(s, 'peak_R_MB') / 1024 for s in nbar], 'o-', color=C[1], lw=2, ms=4, label='R peak RSS')
    ax[1].plot(x, [med(s, 'comm_MB') / 1024 for s in nbar], 'o-', color=C[2], lw=2, ms=4, label='traffic (GiB)')
    ax[1].plot(ex, [extra[str(k)]['peak_O_MB'] / 1024 for k in ex], '--', color=C[0], lw=1)
    ax[1].plot(ex, [extra[str(k)]['peak_R_MB'] / 1024 for k in ex], '--', color=C[1], lw=1)
    ax[1].plot(cx, [comp[k]['bytes_total_MB']['median'] / 1024 for k in cx], 's', mfc='none', color=C[2], ms=6)
    ax[1].axhline(TOTAL_MEM_GB, color='#666666', lw=0.8, ls=':')
    ax[1].text(x[0], TOTAL_MEM_GB * 1.05, 'machine memory', fontsize=7, color='#666666')
    ax[1].set_xscale('log'); ax[1].set_yscale('log')
    ax[1].set_xlabel('register rows n_bar_O'); ax[1].set_ylabel('GB / GiB')
    ax[1].set_title('memory and traffic (dashed: extrapolated)')
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'cost_nbar.png'), dpi=160); plt.close(fig)
    # 2: p sweep
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    xp = [s['_cfg']['p'] for s in psw]
    ax[0].plot(xp, [med(s, 'O.aggregate') for s in psw], 'o-', color=C[0], lw=2, ms=4, label='O aggregate')
    ax[0].plot(xp, [med(s, 'O_total') for s in psw], 'o-', color='#191919', lw=2, ms=4, label='O total')
    ax[0].plot(xp, [med(s, 'R_total') for s in psw], 'o-', color=C[1], lw=2, ms=4, label='R total')
    ax[0].plot(xp, [predict_all(fit, s['_cfg'])['O.aggregate'] for s in psw], '--', color=C[0], lw=1,
               label='model (refit)')
    ax[0].set_xlabel('p (features + intercept)'); ax[0].set_ylabel('wall time (s)')
    ax[0].set_title('cost vs p (n_bar_O = 106,496)'); ax[0].legend(fontsize=7, frameon=False)
    ax[1].plot(xp, [med(s, 'peak_O_MB') / 1024 for s in psw], 'o-', color=C[0], lw=2, ms=4, label='O peak RSS')
    ax[1].plot(xp, [med(s, 'peak_R_MB') / 1024 for s in psw], 'o-', color=C[1], lw=2, ms=4, label='R peak RSS')
    ax[1].plot(xp, [med(s, 'comm_MB') / 1024 for s in psw], 'o-', color=C[2], lw=2, ms=4, label='traffic (GiB)')
    ax[1].set_xlabel('p'); ax[1].set_ylabel('GB / GiB'); ax[1].legend(fontsize=7, frameon=False)
    ax[1].set_title('memory and traffic vs p')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'cost_p.png'), dpi=160); plt.close(fig)
    # 3: nR sweep
    nr_all = sorted(nRs + [s for s in nbar if s['_cfg']['n_bar_O'] == NB_TRAIN_MAX], key=lambda s: s['_cfg']['n_R_max'])
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    xr = [s['_cfg']['n_R_max'] for s in nr_all]
    for i, ph in enumerate(['O.psi_eval', 'O.psi_sanitize', 'O.oprf_requests', 'R.oprf', 'R.psi_link']):
        ax.plot(xr, [med(s, ph) for s in nr_all], 'o-', color=C[i], lw=2, ms=4, label=ph)
    ax.plot(xr, [med(s, 'span') for s in nr_all], 'o-', color='#191919', lw=2, ms=4, label='run')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('n_R^max'); ax.set_ylabel('wall time (s)')
    ax.set_title('cost vs n_R^max (n_bar_O = 1,007,616)'); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'cost_nR.png'), dpi=160); plt.close(fig)
    # 4: WAN emulated vs modelled
    em = [r for r in wa['emulated'] if r.get('model_span')]
    if em:
        fig, ax = plt.subplots(figsize=(5, 4))
        for r in em:
            col = C[0] if r['n_bar_O'] < 500_000 else C[1]
            ax.plot(r['measured_span'], r['model_span'], 'D' if r['key_proof'] else 'o', color=col, ms=6)
        lim = [0, max(max(r['measured_span'], r['model_span']) for r in em) * 1.1]
        ax.plot(lim, lim, color='#666666', lw=0.8)
        ax.plot(lim, [v * 1.1 for v in lim], ':', color='#666666', lw=0.8)
        ax.plot(lim, [v * 0.9 for v in lim], ':', color='#666666', lw=0.8)
        ax.set_xlabel('emulated run (s)'); ax.set_ylabel('trace-replay model (s)')
        ax.set_title('WAN: model vs userspace emulation\n(blue 106k, orange 1M; diamonds: key proof; dotted +-10%)',
                     fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, 'wan_validation.png'), dpi=160); plt.close(fig)
    # 5: bytes per message type vs n_bar
    fig, ax = plt.subplots(figsize=(6, 3.8))
    msgs = ['sent:keygen_R', 'sent:psi_keys', 'sent:psi_query', 'recv:psi_response', 'sent:upload', 'recv:release']
    bottom = np.zeros(len(nbar))
    xl = [f"{s['_cfg']['n_bar_O'] / 1e6:.2g}M" for s in nbar]
    for i, k in enumerate(msgs):
        v = np.array([s['_cfg']['messages'].get(k, {}).get('bytes', 0) / MB for s in nbar])
        ax.bar(xl, v, bottom=bottom, color=C[i], label=k, edgecolor='white', linewidth=1)
        bottom += v
    ax.set_ylabel('MiB per run'); ax.set_xlabel('n_bar_O'); ax.legend(fontsize=7, frameon=False)
    ax.set_title('traffic per message type (p = 11, n_R^max = 20,000)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'traffic_messages.png'), dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()

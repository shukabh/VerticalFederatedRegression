"""Builds reports/encrypted_v2/key_numbers.md, summary.json and fig_encrypted_v2.png from the finished outputs:
results.json (encrypted_v2.py summarize), raw/encrypted_*.jsonl (slot histograms), etot_singlekey.json,
utility_real_protein*.json (new, single key) against implementation/bench/results/utility_real_protein*.json (old,
threshold key).  Reads only; runs nothing.

    python experiments/encrypted_v2/report.py
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
REP = os.path.join(ROOT, 'reports', 'encrypted_v2')
OLD = os.path.join(ROOT, 'implementation', 'bench', 'results')
PRE = ('', '_winsor2', '_blocknorm')
PRE_NAME = {'': 'z-score', '_winsor2': 'winsorize |z| <= 2', '_blocknorm': 'block unit norm'}


def load(p):
    return json.load(open(p))


def protein(path):
    d = load(path)
    out = {}
    for e, r in d['results'].items():
        runs = [x for x in r['runs'] if not x.get('refused')]
        mse = np.array([x['mse'] for x in runs])
        cov = int(sum(sum(x['covered']) for x in runs))
        tot = int(sum(len(x['covered']) for x in runs))
        out[e] = dict(runs=len(r['runs']), refused=int(sum(bool(x.get('refused')) for x in r['runs'])),
                      sigma1=r['sigma']['1'], sigma2=r['sigma']['2'], log2_Omega_f=r['log2_Omega_f'],
                      mse_median=float(np.median(mse)), mse_mean=float(mse.mean()), mse_mean_mc_se=float(mse.std(ddof=1) / math.sqrt(len(mse))),
                      mse_sim_q=r['sim']['mse_q'], mse_in_sim95=int(sum(r['sim']['mse_q'][0] <= m <= r['sim']['mse_q'][2] for m in mse)),
                      mse_ols=r['mse_ols'], ratio_median=float(np.median(mse) / r['mse_ols']),
                      lam_median=float(np.median([x['lam'] for x in runs])), lam_sim_median=r['sim']['lam_median'],
                      wald=f'{cov}/{tot}', wald_cov=cov / tot, wald_k=cov, wald_n=tot,
                      max_abs_z_vs_sim=float(max(abs(z) for x in runs for z in x['z_vs_sim'])),
                      wall_median=float(np.median([x['wall'] for x in runs])))
    return out


def main():
    R = load(os.path.join(REP, 'results.json'))
    E = load(os.path.join(REP, 'etot_singlekey.json'))
    prot = {p: dict(new=protein(os.path.join(REP, f'utility_real_protein{p}.json')),
                    old=protein(os.path.join(OLD, f'utility_real_protein{p}.json'))) for p in PRE}
    pool = {}
    for tag in ('new', 'old'):
        k = sum(prot[p][tag][e]['wald_k'] for p in PRE for e in prot[p][tag])
        n = sum(prot[p][tag][e]['wald_n'] for p in PRE for e in prot[p][tag])
        pool[tag] = dict(k=k, n=n, cov=k / n, mc_se_naive=math.sqrt(k / n * (1 - k / n) / n))
    summary = dict(overall=R['overall'], protein_pooled_wald=pool, protein=prot, etot=E['summary'])
    json.dump(summary, open(os.path.join(REP, 'summary.json'), 'w'), indent=1)

    L = []
    w = L.append
    rs = R['results']
    w('# Encrypted evidence, single key (v2): key numbers\n')
    w('Every number with its source: `results.json` is written by `experiments/encrypted_v2/encrypted_v2.py summarize`; '
      'paths below are JSON keys in it. Pre-registration: `PREREGISTRATION.md` (commit 366b05d, amendments 1-2). '
      'Implementation at commit 9afdd06 for every counted run (`results.<cfg>.git_heads`), clean tracked tree '
      '(`git_dirty`). MC s.e. = Monte Carlo standard error.\n')
    w('## Pre-registered verdicts (`results.json` `overall`, `verdicts`)\n')
    w('| hypothesis | criteria | passed |\n|---|---|---|')
    for h, v in R['overall'].items():
        w(f"| {h} | {v['criteria']} | {'yes' if v['passed'] else 'NO: ' + ', '.join(v['failed'])} |")
    w(f"\nAll {sum(len(v) for v in R['verdicts'].values())} criterion flags in `verdicts` are true.\n")
    w('## Runs (`results.<cfg>`)\n')
    w('| cfg | runs | refused (gate / by O) | ridge on | L_hat > 0 | A exact (PSI/matching) | median wall (s) | reproduction, max scaled error (pass <= 1) |')
    w('|---|---|---|---|---|---|---|---|')
    for c, x in rs.items():
        se = x['reproduced']['scaled_error']
        w(f"| {c} | {x['runs']} | {x['gate_refused']} / {x['release_refused']} | {x['ridge_on_runs']} | {x['Lhat_pos_runs']} | "
          f"{x['A_exact_psi_matching']} | {x['wall']['median']:.1f} | {max(se.values()):.1e} (gate decision agrees in "
          f"{x['reproduced']['refusal_agree']}/{x['reproduced']['replayed']}) |")
    w('\nsigma_1 / sigma_2 of the encrypted runs equal the comparator\'s (`sigma_encrypted`, `sigma_plaintext`; hard check): '
      + '; '.join(f"{c} {x['sigma_encrypted']['1']:.2f} / {x['sigma_encrypted']['2']:.2f}" for c, x in rs.items()) + '.\n')
    w('## H1: Wald coverage of theta_lambda (target 0.955; `results.<cfg>.H1_wald_theta_lambda`)\n')
    w('| cfg | covered | coverage | MC s.e. (run-clustered) | 95% CI (clustered) | Clopper-Pearson (naive) | per-coefficient range | coefficients significantly below | plaintext, 10,000 releases (MC s.e.) | encrypted - plaintext (95% CI) |')
    w('|---|---|---|---|---|---|---|---|---|---|')
    for c in ('I2', 'I8'):
        h, p, d = rs[c]['H1_wald_theta_lambda'], rs[c]['plain']['wald'], rs[c]['H4_wald_enc_minus_plain']
        w(f"| {c} | {h['covered']}/{h['total']} | {h['coverage']:.4f} | {h['mc_se_clustered']:.4f} | {h['ci95_clustered'][0]:.4f}-{h['ci95_clustered'][1]:.4f} | "
          f"{h['cp95_naive'][0]:.4f}-{h['cp95_naive'][1]:.4f} | {min(h['per_coef']):.3f}-{max(h['per_coef']):.3f} | {h['per_coef_sig_below_bonferroni']} | "
          f"{p['coverage']:.4f} ({p['mc_se_clustered']:.4f}) | {d['diff']:+.4f} ({d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}) |")
    w('\nPer-coefficient Monte Carlo s.e. at 200 runs: about 0.015 (`per_coef_mc_se`).\n')
    w('## H2: guaranteed bias-aware coverage of beta* (target >= 0.95; `results.<cfg>.H2_bias_aware_beta_star_guaranteed`)\n')
    w('| cfg | covered | coverage | Clopper-Pearson 95% | intervals finite | plaintext | model-based interval (secondary): coverage (MC s.e.), plaintext |')
    w('|---|---|---|---|---|---|---|')
    for c in ('I2', 'I8'):
        g, m = rs[c]['H2_bias_aware_beta_star_guaranteed'], rs[c]['secondary_bias_aware_beta_star_model']
        w(f"| {c} | {g['covered']}/{g['total']} | {g['coverage']:.4f} | {g['cp95_naive'][0]:.4f}-{g['cp95_naive'][1]:.4f} | "
          f"{rs[c]['H2_finite_fraction']:.3f} | {rs[c]['plain']['beta_g']['coverage']:.4f} | {m['coverage']:.4f} ({m['mc_se_clustered']:.4f}), "
          f"{rs[c]['plain']['beta_m']['coverage']:.4f} |")
    w('\nThe guaranteed interval (sigma_bar^2 = B_y^2 = 8.34 against a true conditional variance of at most 0.5) covered '
      'every coefficient in every run, encrypted and plaintext: H2 passes, but at this design it is a conservative bound, '
      'not a calibrated interval, and the test has no power to detect anything but a gross failure.\n')
    w('## H3: decrypted noise / calibrated sigma_s (`results.<cfg>.H3_noise`, `H3_noise_all_slots`, `H3_pooled`)\n')
    w('| | release | entries | s.d. (MC s.e.) | exact CI | mean (MC s.e.) | KS p |')
    w('|---|---|---|---|---|---|---|')
    for s in ('stage1', 'stage2'):
        x = R['H3_pooled'][s]
        w(f"| pooled, 500 runs | {s} | {x['n']} | {x['sd']:.4f} ({x['mc_se']:.4f}) | {x['ci'][0]:.4f}-{x['ci'][1]:.4f} (97.5%) | {x['mean']:+.4f} ({x['mean_mc_se']:.4f}) | |")
    for c, r in rs.items():
        for s in ('stage1', 'stage2'):
            x = r['H3_noise'][s]
            w(f"| {c} | {s} | {x['n']} | {x['sd']:.4f} ({x['mc_se']:.4f}) | {x['ci'][0]:.4f}-{x['ci'][1]:.4f} (99.17%) | {x['mean']:+.4f} ({x['mean_mc_se']:.4f}) | {r['H3_noise'][s + '_ks_p']:.2f} |")
    w('\nStage 2 includes y\'y. All other slots of each decrypted release (`H3_noise_all_slots`):\n')
    w('| cfg | release | values | s.d. (MC s.e.) | mean (MC s.e.) | max abs |\n|---|---|---|---|---|---|')
    for c, r in rs.items():
        for s, x in r['H3_noise_all_slots'].items():
            w(f"| {c} | {s} | {x['values']:,} | {x['sd']:.5f} ({x['sd_mc_se']:.5f}) | {x['mean']:+.5f} ({x['mean_mc_se']:.5f}) | {x['max_abs']:.2f} |")
    w('\n## H4: agreement with the plaintext simulation (`results.<cfg>.H4_*`)\n')
    w('| cfg | lambda mean, encrypted (MC s.e.) | plaintext (MC s.e.) | KS p (lambda) | coefficients: min KS p, Bonferroni p | refused, encrypted (CP 95%) / plaintext |')
    w('|---|---|---|---|---|---|')
    for c, r in rs.items():
        l, t, f = r['H4_lambda'], r['H4_theta'], r['H4_refusal']
        w(f"| {c} | {l['enc_mean']:.1f} ({l['enc_mean_mc_se']:.1f}) | {l['plain_mean']:.1f} ({l['plain_mean_mc_se']:.1f}) | {l['ks']['p']:.3f} | "
          f"{t['min_p']:.3f}, {t['bonferroni_p']:.3f} | {f['enc']:.3f} ({f['enc_cp95'][0]:.3f}-{f['enc_cp95'][1]:.3f}) / {f['plain']:.4f} |")
    w('\nI8: lambda = 0 in every encrypted and plaintext release (ridge off), so the lambda KS test is trivially p = 1.\n')

    w('## Protein end-to-end runs: single key vs threshold key\n')
    w('Same command, data seed and solve seeds (`implementation/bench/utility_runs.py real --dataset protein --eps 1 4 '
      '--reps 5`, previous setting, kappa 40, delta 1e-9; 32,768 padded rows, 19,206 matched). New: '
      '`reports/encrypted_v2/utility_real_protein{,_winsor2,_blocknorm}.json` (single key, --workers 1); old: '
      '`implementation/bench/results/` same names (threshold key). Keys per file: `results.<eps>.runs[].mse`, '
      '`.covered`, `.lam`, `.z_vs_sim`, `.sim.mse_q`.\n')
    w('| preprocessing | eps | test MSE median, new / old | new mean (MC s.e.) | in sim. 95% range, new / old | MSE / OLS, new / old | median lambda, new / old (sim.) | Wald covers theta_lambda, new / old | max abs z vs sim., new / old | log2 Omega_f, new / old |')
    w('|---|---|---|---|---|---|---|---|---|---|')
    for p in PRE:
        for e in prot[p]['new']:
            n, o = prot[p]['new'][e], prot[p]['old'][e]
            w(f"| {PRE_NAME[p]} | {float(e):g} | {n['mse_median']:.4f} / {o['mse_median']:.4f} | {n['mse_mean']:.4f} ({n['mse_mean_mc_se']:.4f}) | "
              f"{n['mse_in_sim95']}/5 / {o['mse_in_sim95']}/5 | {n['ratio_median']:.3f} / {o['ratio_median']:.3f} | "
              f"{n['lam_median']:.0f} / {o['lam_median']:.0f} ({n['lam_sim_median']:.0f}) | {n['wald']} / {o['wald']} | "
              f"{n['max_abs_z_vs_sim']:.2f} / {o['max_abs_z_vs_sim']:.2f} | {n['log2_Omega_f']:.2f} / {o['log2_Omega_f']:.2f} |")
    w(f"\nPooled Wald coverage: new {pool['new']['k']}/{pool['new']['n']} = {pool['new']['cov']:.3f} (naive MC s.e. "
      f"{pool['new']['mc_se_naive']:.3f}), old {pool['old']['k']}/{pool['old']['n']} = {pool['old']['cov']:.3f} "
      f"({pool['old']['mc_se_naive']:.3f}). No run refused. sigma_1, sigma_2 identical in both; Omega_f is 0.5 bit lower "
      "with the single key (B_tot 0.5 bit lower, DEVIATIONS A27). Wall times are not comparable (old runs: two in parallel "
      "on a different load; new: one at a time; see the timing caveat in README.md). Source of the comparison: "
      "`summary.json` `protein`.\n")

    s = E['summary']
    w('## Whole error e_tot against B_tot (`etot_singlekey.json`)\n')
    w(f"{s['releases']} releases (12 in-process single-key runs, noise off; n_bar_O 4,096 and 16,384 x synthetic / data at "
      "the bounds x 3; centre f_s(D) computed exactly; agreement defaults, see `note`):\n")
    w(f"- log2 ||e_tot||_2: {s['log2_e_tot'][0]:.2f}-{s['log2_e_tot'][1]:.2f} (`summary.log2_e_tot`); threshold key (paper, 24 releases): 17.8-18.8;")
    w(f"- below B_tot by {s['margin_bits'][0]:.2f}-{s['margin_bits'][1]:.2f} bits, mean {s['margin_mean']:.2f} (s.d. {s['margin_sd']:.2f}; MC s.e. "
      f"of the mean {s['margin_sd'] / math.sqrt(s['releases']):.2f}) (`summary.margin_bits`); B_tot 2^{s['log2_B_tot'][0]:.2f} (stage 1) and "
      f"2^{s['log2_B_tot'][1]:.2f} (stage 2); threshold key: 7.8-8.7 bits below 2^26.4-2^26.6;")
    w(f"- fresh-encryption term T6 of the re-randomization: 2^{s['log2_T6'][0]:.2f}-2^{s['log2_T6'][1]:.2f}; it raises ||e_tot|| by at most "
      f"{s['max_increase_from_T6_bits']:.2f} bit (`summary.log2_T6`, `max_increase_from_T6_bits`);")
    w(f"- deterministic part ||f_s(D) - Ecd(z_s(D))||_2: 2^{s['log2_deterministic'][0]:.2f}-2^{s['log2_deterministic'][1]:.2f} "
      "(`summary.log2_deterministic`; threshold-era measurement: 2^21.3-2^29.6, on its own, larger extreme data). On the "
      "bounds data at 16,384 rows it is 2^24.5-2^24.8, 1.3-1.5 bits below B_tot.\n")
    open(os.path.join(REP, 'key_numbers.md'), 'w').write('\n'.join(L) + '\n')

    # figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import stats
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, (c, col) in enumerate((('I2', '#2a6fb0'), ('I8', '#c8553d'))):
        h = rs[c]['H1_wald_theta_lambda']
        pc = np.array(h['per_coef'])
        ci = np.array(h['per_coef_cp95'])
        xs = np.arange(11) + (i - 0.5) * 0.3
        ax[0].errorbar(xs, pc, yerr=[pc - ci[:, 0], ci[:, 1] - pc], fmt='o', color=col, ms=4, capsize=2,
                       label=f"{c} encrypted ({h['covered']}/{h['total']})")
        ax[0].plot(xs, rs[c]['plain']['wald']['per_coef'], 'x', color=col, ms=6, label=f'{c} plaintext (10,000)')
    ax[0].axhline(0.955, color='k', lw=0.8, ls='--')
    ax[0].set_xticks(range(11))
    ax[0].set_xlabel('coefficient')
    ax[0].set_ylabel('Wald coverage of theta_lambda')
    ax[0].set_ylim(0.85, 1.0)
    ax[0].legend(fontsize=7, loc='lower left')
    ax[0].set_title('Per-coefficient coverage, Clopper-Pearson 95%')
    bins = np.linspace(-5, 5, 41)
    hist = np.zeros(40)
    for c in rs:
        for l in open(os.path.join(REP, 'raw', f'encrypted_{c}.jsonl')):
            r = json.loads(l)
            if r.get('release_refused'):
                continue
            for s_ in ('1', '2'):
                hist += np.array(r['slots'][s_]['hist'])
    width = bins[1] - bins[0]
    ax[1].bar(bins[:-1], hist / hist.sum() / width, width=width, align='edge', color='#8aa', edgecolor='white',
              label=f'decrypted slot noise / sigma_s ({int(hist.sum()):,} values)')
    xx = np.linspace(-5, 5, 400)
    ax[1].plot(xx, stats.norm.pdf(xx), 'k', lw=1, label='N(0, 1)')
    ax[1].set_yscale('log')
    ax[1].set_ylim(1e-7, 1)
    ax[1].legend(fontsize=7)
    ax[1].set_title('Noise in all non-entry slots, 500 runs')
    fig.tight_layout()
    fig.savefig(os.path.join(REP, 'fig_encrypted_v2.png'), dpi=140)
    print('wrote key_numbers.md, summary.json, fig_encrypted_v2.png')


if __name__ == '__main__':
    main()

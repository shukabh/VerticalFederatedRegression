# Encrypted evidence, single key (v2): key numbers

Every number with its source: `results.json` is written by `experiments/encrypted_v2/encrypted_v2.py summarize`; paths below are JSON keys in it. Pre-registration: `PREREGISTRATION.md` (commit 366b05d, amendments 1-2). Implementation at commit 9afdd06 for every counted run (`results.<cfg>.git_heads`), clean tracked tree (`git_dirty`). MC s.e. = Monte Carlo standard error.

## Pre-registered verdicts (`results.json` `overall`, `verdicts`)

| hypothesis | criteria | passed |
|---|---|---|
| H1 | 6 | yes |
| H2 | 4 | yes |
| H3 | 28 | yes |
| H4 | 14 | yes |

All 52 criterion flags in `verdicts` are true.

## Runs (`results.<cfg>`)

| cfg | runs | refused (gate / by O) | ridge on | L_hat > 0 | A exact (PSI/matching) | median wall (s) | reproduction, max scaled error (pass <= 1) |
|---|---|---|---|---|---|---|---|
| I2 | 200 | 0 / 0 | 200 | 200 | True | 26.4 | 6.1e-05 (gate decision agrees in 200/200) |
| I8 | 200 | 0 / 0 | 0 | 200 | True | 26.1 | 2.8e-05 (gate decision agrees in 200/200) |
| P1 | 100 | 0 / 0 | 100 | 28 | True | 26.7 | 2.2e-05 (gate decision agrees in 100/100) |

sigma_1 / sigma_2 of the encrypted runs equal the comparator's (`sigma_encrypted`, `sigma_plaintext`; hard check): I2 461.03 / 297.13; I8 127.62 / 82.25; P1 892.44 / 575.17.

## H1: Wald coverage of theta_lambda (target 0.955; `results.<cfg>.H1_wald_theta_lambda`)

| cfg | covered | coverage | MC s.e. (run-clustered) | 95% CI (clustered) | Clopper-Pearson (naive) | per-coefficient range | coefficients significantly below | plaintext, 10,000 releases (MC s.e.) | encrypted - plaintext (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| I2 | 2115/2200 | 0.9614 | 0.0046 | 0.9523-0.9704 | 0.9524-0.9690 | 0.940-0.975 | 0 | 0.9578 (0.0006) | +0.0035 (-0.0056, +0.0127) |
| I8 | 2105/2200 | 0.9568 | 0.0049 | 0.9471-0.9665 | 0.9475-0.9649 | 0.920-0.975 | 0 | 0.9577 (0.0007) | -0.0009 (-0.0107, +0.0089) |

Per-coefficient Monte Carlo s.e. at 200 runs: about 0.015 (`per_coef_mc_se`).

## H2: guaranteed bias-aware coverage of beta* (target >= 0.95; `results.<cfg>.H2_bias_aware_beta_star_guaranteed`)

| cfg | covered | coverage | Clopper-Pearson 95% | intervals finite | plaintext | model-based interval (secondary): coverage (MC s.e.), plaintext |
|---|---|---|---|---|---|---|
| I2 | 2200/2200 | 1.0000 | 0.9983-1.0000 | 1.000 | 1.0000 | 1.0000 (0.0000), 1.0000 |
| I8 | 2200/2200 | 1.0000 | 0.9983-1.0000 | 1.000 | 1.0000 | 0.9550 (0.0047), 0.9572 |

The guaranteed interval (sigma_bar^2 = B_y^2 = 8.34 against a true conditional variance of at most 0.5) covered every coefficient in every run, encrypted and plaintext: H2 passes, but at this design it is a conservative bound, not a calibrated interval, and the test has no power to detect anything but a gross failure.

## H3: decrypted noise / calibrated sigma_s (`results.<cfg>.H3_noise`, `H3_noise_all_slots`, `H3_pooled`)

| | release | entries | s.d. (MC s.e.) | exact CI | mean (MC s.e.) | KS p |
|---|---|---|---|---|---|---|
| pooled, 500 runs | stage1 | 25500 | 1.0083 (0.0045) | 0.9984-1.0184 (97.5%) | -0.0032 (0.0063) | |
| pooled, 500 runs | stage2 | 31500 | 1.0044 (0.0040) | 0.9955-1.0135 (97.5%) | +0.0002 (0.0056) | |
| I2 | stage1 | 10200 | 1.0101 (0.0071) | 0.9917-1.0291 (99.17%) | -0.0016 (0.0099) | 0.51 |
| I2 | stage2 | 12600 | 0.9966 (0.0063) | 0.9802-1.0134 (99.17%) | -0.0052 (0.0089) | 0.77 |
| I8 | stage1 | 10200 | 1.0120 (0.0071) | 0.9937-1.0311 (99.17%) | -0.0112 (0.0099) | 0.07 |
| I8 | stage2 | 12600 | 1.0072 (0.0063) | 0.9907-1.0242 (99.17%) | +0.0018 (0.0089) | 0.62 |
| P1 | stage1 | 5100 | 0.9974 (0.0099) | 0.9720-1.0241 (99.17%) | +0.0096 (0.0140) | 0.86 |
| P1 | stage2 | 6300 | 1.0146 (0.0090) | 0.9913-1.0390 (99.17%) | +0.0079 (0.0126) | 0.93 |

Stage 2 includes y'y. All other slots of each decrypted release (`H3_noise_all_slots`):

| cfg | release | values | s.d. (MC s.e.) | mean (MC s.e.) | max abs |
|---|---|---|---|---|---|
| I2 | 1 | 3,266,600 | 0.99968 (0.00039) | -0.00051 (0.00055) | 4.90 |
| I2 | 2 | 3,264,200 | 0.99932 (0.00039) | -0.00041 (0.00055) | 5.46 |
| I8 | 1 | 3,266,600 | 0.99988 (0.00039) | +0.00051 (0.00055) | 5.06 |
| I8 | 2 | 3,264,200 | 1.00009 (0.00039) | +0.00028 (0.00055) | 5.23 |
| P1 | 1 | 1,633,300 | 0.99995 (0.00055) | +0.00029 (0.00078) | 4.95 |
| P1 | 2 | 1,632,100 | 1.00000 (0.00055) | -0.00084 (0.00078) | 5.26 |

## H4: agreement with the plaintext simulation (`results.<cfg>.H4_*`)

| cfg | lambda mean, encrypted (MC s.e.) | plaintext (MC s.e.) | KS p (lambda) | coefficients: min KS p, Bonferroni p | refused, encrypted (CP 95%) / plaintext |
|---|---|---|---|---|---|
| I2 | 3346.6 (34.7) | 3350.0 (4.3) | 0.062 | 0.020, 0.220 | 0.000 (0.000-0.018) / 0.0000 |
| I8 | 0.0 (0.0) | 0.0 (0.0) | 1.000 | 0.114, 1.000 | 0.000 (0.000-0.018) / 0.0000 |
| P1 | 6246.8 (78.3) | 6233.3 (7.8) | 0.357 | 0.018, 0.200 | 0.000 (0.000-0.036) / 0.0000 |

I8: lambda = 0 in every encrypted and plaintext release (ridge off), so the lambda KS test is trivially p = 1.

## Protein end-to-end runs: single key vs threshold key

Same command, data seed and solve seeds (`implementation/bench/utility_runs.py real --dataset protein --eps 1 4 --reps 5`, previous setting, kappa 40, delta 1e-9; 32,768 padded rows, 19,206 matched). New: `reports/encrypted_v2/utility_real_protein{,_winsor2,_blocknorm}.json` (single key, --workers 1); old: `implementation/bench/results/` same names (threshold key). Keys per file: `results.<eps>.runs[].mse`, `.covered`, `.lam`, `.z_vs_sim`, `.sim.mse_q`.

| preprocessing | eps | test MSE median, new / old | new mean (MC s.e.) | in sim. 95% range, new / old | MSE / OLS, new / old | median lambda, new / old (sim.) | Wald covers theta_lambda, new / old | max abs z vs sim., new / old | log2 Omega_f, new / old |
|---|---|---|---|---|---|---|---|---|---|
| z-score | 1 | 0.8822 / 0.8826 | 0.8819 (0.0029) | 5/5 / 5/5 | 1.212 / 1.212 | 28199 / 29678 (28888) | 48/50 / 50/50 | 2.46 / 1.74 | 62.06 / 62.56 |
| z-score | 4 | 0.8149 / 0.8151 | 0.8144 (0.0010) | 5/5 / 5/5 | 1.120 / 1.120 | 7371 / 7321 (7302) | 49/50 / 49/50 | 1.98 / 2.17 | 63.97 / 64.47 |
| winsorize |z| <= 2 | 1 | 0.8445 / 0.8499 | 0.8461 (0.0024) | 5/5 / 5/5 | 1.163 / 1.171 | 12056 / 12552 (12318) | 48/50 / 48/50 | 2.29 / 2.70 | 63.19 / 63.69 |
| winsorize |z| <= 2 | 4 | 0.7896 / 0.7882 | 0.7891 (0.0012) | 5/5 / 5/5 | 1.088 / 1.086 | 2882 / 3088 (3091) | 48/50 / 46/50 | 2.20 / 2.82 | 65.06 / 65.56 |
| block unit norm | 1 | 0.7912 / 0.7927 | 0.7915 (0.0010) | 5/5 / 4/5 | 1.063 / 1.065 | 1376 / 1385 (1372) | 46/50 / 47/50 | 2.31 / 2.35 | 65.44 / 65.94 |
| block unit norm | 4 | 0.7593 / 0.7589 | 0.7593 (0.0003) | 5/5 / 4/5 | 1.020 / 1.019 | 338 / 338 (338) | 48/50 / 46/50 | 2.27 / 2.95 | 67.34 / 67.84 |

Pooled Wald coverage: new 287/300 = 0.957 (naive MC s.e. 0.012), old 286/300 = 0.953 (0.012). No run refused. sigma_1, sigma_2 identical in both; Omega_f is 0.5 bit lower with the single key (B_tot 0.5 bit lower, DEVIATIONS A27). Wall times are not comparable (old runs: two in parallel on a different load; new: one at a time; see the timing caveat in README.md). Source of the comparison: `summary.json` `protein`.

## Whole error e_tot against B_tot (`etot_singlekey.json`)

24 releases (12 in-process single-key runs, noise off; n_bar_O 4,096 and 16,384 x synthetic / data at the bounds x 3; centre f_s(D) computed exactly; agreement defaults, see `note`):

- log2 ||e_tot||_2: 17.40-18.27 (`summary.log2_e_tot`); threshold key (paper, 24 releases): 17.8-18.8;
- below B_tot by 7.80-8.60 bits, mean 8.15 (s.d. 0.25; MC s.e. of the mean 0.05) (`summary.margin_bits`); B_tot 2^25.94 (stage 1) and 2^26.10 (stage 2); threshold key: 7.8-8.7 bits below 2^26.4-2^26.6;
- fresh-encryption term T6 of the re-randomization: 2^15.85-2^15.90; it raises ||e_tot|| by at most 0.10 bit (`summary.log2_T6`, `max_increase_from_T6_bits`);
- deterministic part ||f_s(D) - Ecd(z_s(D))||_2: 2^18.01-2^24.76 (`summary.log2_deterministic`; threshold-era measurement: 2^21.3-2^29.6, on its own, larger extreme data). On the bounds data at 16,384 rows it is 2^24.5-2^24.8, 1.3-1.5 bits below B_tot.


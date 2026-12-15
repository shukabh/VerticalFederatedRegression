# Key numbers: encrypted validation at low ε (ε = 0.5 and ε = 1)

Source: `reports/encrypted_1r_lowe/results.json`. Paths are relative to `results.<cfg>` unless they start at the root.
Launch HEAD 616335907bd8af0153e16e742e6188b6516798f6 (2026-12-15 05:52:42 UTC, clean tree). SEED 20261216 (`seeds`).
320 counted runs: I05 160, I1 160. Pre-registration: `PREREGISTRATION.md` with pre-launch amendments A1–A3.

## Overall verdicts (`overall`)

| hypothesis | passed | criteria |
|---|---|---|
| H1 Wald coverage (H1(b) as amended: pooled ≥ 0.94) | yes | 6 |
| H2 bias-aware coverage, ridge off | not applicable (ridge on in all 320 runs) | – |
| H3 noise law | yes | 8 |
| H4 agreement and replay | yes | 12 |

Every per-configuration criterion in `verdicts.<cfg>` is true.

## Runs (`runs`, `crashed`, `release_refused`, `gate_refused`, `n_rel`, `wall`)

| cfg | ε | runs | crashed | release refused | gate refused | n_rel | median wall (s) | total (h) |
|---|---|---|---|---|---|---|---|---|
| I05 | 0.5 | 160 | 0 | 0 | 0 | [1] | 25.3 | 1.14 |
| I1 | 1.0 | 160 | 0 | 0 | 0 | [1] | 23.7 | 1.06 |

No crash file exists under `raw/`; there were no crashes and no retries.

## Calibration (root `calibration.<cfg>`)

| cfg | κ (rule) | κ (used) | σ | log2 Ω_f |
|---|---|---|---|---|
| I05 | 40 | 40 | 969.29 | 61.375 |
| I1 | 40 | 40 | 498.06 | 62.3125 |

## Regime (`ridge_on_runs`, `psiO_runs`, `Lhat_pos_runs`)

| cfg | ridge on | Ψ = Π_O | L̂ > 0 (encrypted) | L̂ > 0 (plaintext, `plain.Lhat_pos`) |
|---|---|---|---|---|
| I05 | 160/160 | 0 | 0/160 | 0.0 |
| I1 | 160/160 | 0 | 158/160 | 0.9894 |

## H1: Wald coverage of θ_λ (`H1_wald_theta_lambda`), target 0.955

| cfg | coverage | clustered MC s.e. | 95% CI (clustered) | per-coef min–max | coefs sig. below (Bonferroni) | in closed band [0.94, 0.97]? (descriptive) |
|---|---|---|---|---|---|---|
| I05 | 0.9580 | 0.0048 | [0.9486, 0.9673] | 0.9187–0.9812 | 0 | yes |
| I1 | 0.9614 | 0.0045 | [0.9525, 0.9702] | 0.9313–0.9938 | 0 | yes |

## H4(c): encrypted vs plaintext comparator (`plain.wald`, `H4_wald_enc_minus_plain`)

| cfg | plaintext coverage (10,000 reps) | plaintext 95% CI | encrypted − plaintext | 95% CI of difference |
|---|---|---|---|---|
| I05 | 0.9596 | [0.9584, 0.9608] | -0.0016 | [-0.0111, +0.0078] |
| I1 | 0.9605 | [0.9593, 0.9617] | +0.0009 | [-0.0081, +0.0098] |

## H3: noise law (`H3_noise`, `H3_noise_all_slots`), standardized by σ

| cfg | released values | s.d. | s.d. CI | mean (z) | KS p | all-slot values | all-slot mean | all-slot s.d. |
|---|---|---|---|---|---|---|---|---|
| I05 | 10080 | 0.9989 | [0.9824, 1.0160] | +0.0036 (+0.37) | 0.758 | 2611360 | +0.00005 | 0.9993 |
| I1 | 10080 | 0.9995 | [0.9829, 1.0166] | -0.0083 (-0.83) | 0.111 | 2611360 | -0.00032 | 0.9994 |

## H4(a,b,d): distributions and replay (`H4_lambda`, `H4_theta`, `reproduced`)

| cfg | λ KS p | median λ enc / plain | min θ KS p (11 coefs, Bonferroni 0.05/11) | replayed | max scaled error θ |
|---|---|---|---|---|---|
| I05 | 0.709 | 20111 / 20069 | 0.044 | 160/160 | 5.97e-06 |
| I1 | 0.223 | 6978 / 7046 | 0.015 | 160/160 | 1.30e-05 |

## Bias-aware interval (descriptive; `H2_bias_aware_beta_star`, `H2_finite_fraction`)

H2 is not applicable: the ridge was on in every run. Descriptively, bias-aware coverage of β* is 1.0 in both configurations.
- I05: finite half-width in 0.0000 of runs.
- I1: finite half-width in 0.9875 of runs.
At ε = 0.5, L̂ = 0 in every run, so the half-width is infinite and coverage is trivially 1; at ε = 1, 158/160 runs have L̂ > 0.

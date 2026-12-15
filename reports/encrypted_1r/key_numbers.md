# Key numbers: encrypted validation of the one-release schedule

Source: `reports/encrypted_1r/results.json`. Every number below gives its JSON path, relative to that file's
`results.<cfg>` unless the path starts at the root. The runs used launch HEAD e9d6a2c7c2729b746ccfc99cbe1517f5b5f3727c.
There were 380 counted runs: I2 160, I8 160, P1 60.

## Overall verdicts (`overall`)

| hypothesis | passed | criteria |
|---|---|---|
| H1 Wald coverage | yes | 6 |
| H2 bias-aware coverage, ridge off (I8) | yes | 2 |
| H3 noise law | yes | 12 |
| H4 agreement and replay | yes | 17 |

Every per-configuration criterion in `verdicts.<cfg>` is true.

## Runs (`runs`, `crashed`, `release_refused`, `gate_refused`, `n_rel`, `wall`)

| cfg | runs | crashed records | release refused | gate refused | n_rel | median wall (s) | total (h) |
|---|---|---|---|---|---|---|---|
| I2 | 160 | 0 | 0 | 0 | [1] | 28.4 | 1.30 |
| I8 | 160 | 0 | 0 | 0 | [1] | 27.5 | 1.22 |
| P1 | 60 | 0 | 0 | 0 | [1] | 27.5 | 0.46 |

There was **one crash**: I2, k = 126, attempt 0, logged in `raw/crashes_I2.jsonl`. It was a ChaCha20 nonce-counter
overflow in the sampler (see README). The pre-registered retry with the same seeds succeeded, so no `crashed` record
exists.

## Regime (`ridge_on_runs`, `psiO_runs`, `Lhat_pos_runs`)

| cfg | ridge on | Ψ = Π_O | L̂ > 0 |
|---|---|---|---|
| I2 | 160/160 | 17/160 | 160/160 |
| I8 | 0/160 (λ = 0; reported as kind 'O' at λ = 0) | 160 | 160/160 |
| P1 | 60/60 | 0 | 60/60 |

## H1: Wald coverage of θ_λ (`H1_wald_theta_lambda`), target 0.955

| cfg | coverage | run-clustered MC s.e. | 95% CI (clustered) | naive CP 95% | per-coef min-max | coefs sig. below |
|---|---|---|---|---|---|---|
| I2 | **0.9676** | 0.0045 | [0.9588, 0.9765] | [0.9582, 0.9754] | 0.944-0.994 | 0 |
| I8 | **0.9602** | 0.0047 | [0.9509, 0.9695] | [0.9500, 0.9689] | 0.944-0.981 | 0 |

Plaintext comparator, 10,000 replicates (`plain.wald`):

| cfg | coverage | s.e. |
|---|---|---|
| I2 | 0.9605 | 0.00064 |
| I8 | 0.9555 | 0.00068 |

Encrypted minus plain (`H4_wald_enc_minus_plain`):

| cfg | difference | s.e. | 95% CI |
|---|---|---|---|
| I2 | +0.0071 | 0.0046 | [−0.0018, 0.0161] |
| I8 | +0.0047 | 0.0048 | [−0.0047, 0.0141] |

## H2: bias-aware interval for β* (`H2_bias_aware_ridge_off`; I8 only), target ≥ 0.95

| cfg | runs | coverage | naive CP 95% | finite intervals |
|---|---|---|---|---|
| I8 (ridge off, S11b) | 160 | 1.000 | [0.9979, 1] | 1.0 (`H2_finite_fraction`) |

Descriptive only, not pre-registered as hypotheses:

| quantity | path | value |
|---|---|---|
| I2 bias-aware, ridge on (open in theory) | `I2.descr_bias_aware_ridge_on.coverage` | 1.000 |
| I2 working-model interval | `I2.descr_bias_aware_model.coverage` | 0.9983 (s.e. 0.0010) |
| I8 working-model interval | `I8.descr_bias_aware_model.coverage` | 0.9540 (s.e. 0.0049) |
| comparator, guaranteed bias-aware, I2 | `plain.beta_g.coverage` | 0.9997 |
| comparator, guaranteed bias-aware, I8 | `plain.beta_g.coverage` | 1.000 |

## H3: noise of the one release (`H3_noise.release`, `H3_noise_all_slots`)

Released entries: the 51 entries of G, the 11 of c and y'y, standardized by σ∘.

| cfg | values | s.d. (MC s.e.) | exact χ² CI, level 1 − 0.05/3 | mean (s.e.) | z | KS p |
|---|---|---|---|---|---|---|
| I2 | 10,080 | 0.9917 (0.0070) | [0.9752, 1.0087] | 0.0081 (0.0100) | 0.81 | 0.40 |
| I8 | 10,080 | 0.9980 (0.0070) | [0.9814, 1.0151] | 0.0050 (0.0100) | 0.50 | 0.89 |
| P1 | 3,780 | 1.0097 (0.0116) | [0.9826, 1.0382] | −0.0172 (0.0163) | −1.06 | 0.19 |

All other slots of the decrypted release:

| cfg | values | mean (s.e.) | s.d. (s.e.) |
|---|---|---|---|
| I2 | 2,611,360 | −5.5e-6 (6.2e-4) | 1.00065 (4.4e-4) |
| I8 | 2,611,360 | −6.4e-4 (6.2e-4) | 0.99944 (4.4e-4) |
| P1 | 979,260 | −3.4e-4 (1.0e-3) | 1.00067 (7.2e-4) |

## H4: agreement with the plaintext one-release simulation, and replay

| cfg | λ KS stat, p (`H4_lambda.ks`) | λ median enc / plain | θ KS Bonferroni p (`H4_theta.bonferroni_p`) |
|---|---|---|---|
| I2 | 0.040, 0.95 | 609.1 / 616.7 | 0.86 |
| I8 | 0, 1 (λ = 0 in all) | 0 / 0 | 0.26 |
| P1 | 0.089, 0.70 | 2293 / 2257 | 1.00 |

Replay (`reproduced.scaled_error`): each error is the largest |replay − run| / (1e-10 + 1e-9 |run|), so a value of 1
or less passes.

| cfg | λ | θ | Wald half-width | ssp1 λ | ssp1 θ | gate disagreements | Ψ disagreements |
|---|---|---|---|---|---|---|---|
| I2 | 2.3e-3 | 1.6e-4 | 9.2e-5 | 2.3e-3 | 1.6e-4 | 0 | 0 |
| I8 | 0 | 2.8e-5 | 6.4e-6 | 0 | 2.9e-5 | 0 | 0 |
| P1 | 1.3e-4 | 2.1e-5 | 0 | 1.3e-4 | 2.1e-5 | 0 | 0 |

Other checks:
- No gate refusal in any run (`gate_refused` = 0), as Lemma S11a(b) predicts.
- R's block A was exact in every run (`A_exact_psi_matching`).
- Comparator provenance (`plain_provenance`): 10,000 replicates per configuration, all at the launch HEAD.

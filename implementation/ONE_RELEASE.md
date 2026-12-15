# One-release schedule (`Agreement.releases = 'one'`)

The protocol v3.1 makes two releases per run. Stage 1 releases triu B and C at s.d. σ1, using the share f1 of ρ_run. R
chooses the ridge (λ, Ψ) from that release. Stage 2 then releases every O-dependent entry at σ2. In separate mode y'y
also gets its own release, at the share f_y.

`Agreement(..., releases='one')` drops stage 1. The run makes ONE release of every O-dependent entry, which carries the
whole ρ_run. In separate mode y'y still has its own release, at its unchanged share f_y. R applies the stage-1 rule,
the gate, the solve and the inference to that one release. This is the encrypted counterpart of the plaintext
estimator `experiments/v2_stats/common2.py` `ssp1_sigmas` / `ssp1_estimate`. The default is `releases='two'`. With it every
statistic, calibration and charge is **numerically unchanged**: `dp.calibrate` and `calibrate_pub` dumps are
byte-identical to 8e8a83d apart from the new keys. The outputs and the wire format are not byte-identical:
- `public_params` gains `agreement.releases` and `calibration.releases_schedule`;
- R's output and the ledger's run meta gain `releases`;
- R has a new refusal check, 'release schedule mismatch';
- a request for a stage outside the schedule is now refused by O ('release s not in the schedule') instead of
  crashing O.

**Rescaling of y (since 2026-12-15, `Agreement.rescale_y = True`, the default; DEVIATIONS A32).** Calibrate rescales
the clipped response by the public a = min(1, sqrt((B_R² + 2B_O²)/B_y²)) (`dp.y_scale`), so y'y is always free and
separate mode no longer occurs: a one-release run makes exactly one release (n_rel = 1), with y'y in it. R reports in
the original units of y (`solve.unscale_y`). The separate-mode text below applies only with `rescale_y=False`, kept to
reproduce earlier results. Tests: `tests/test_rescale_y.py`.

## What changed, by place

| place | `'two'` (default) | `'one'` |
|---|---|---|
| `vfr/common.py` `release_stages(joint, releases)` (new) | `[1, 2]` / `[1, 2, 'y']` | `[2]` / `[2, 'y']` |
| `vfr/dp.py` `Agreement.releases`, `check_releases` (called from `alpha_split` and `calibrate`) | | validated: 'one' or 'two', otherwise ValueError / CalibrationRefused |
| `dp.calibrate`: n_rel | 2 (joint) / 3 | **1 (joint) / 2 (separate)** |
| `dp.calibrate`: ρ split | ρ1 = f1 ρ_run; ρ_y = f_y ρ_run; ρ2 = the rest | no ρ1; ρ_y = f_y ρ_run; **ρ2 = ρ_run − ρ_y** (rounded down as before) |
| `dp.calibrate`: sensitivities | {1: Δ_G, 2: Δ or Δ_noyy, y: B_y²} | {2: Δ or Δ_noyy, y: B_y²} |
| γ, δ_DP, ρ_run | γ = n_rel(δ_B + 2^-κ(1+2^-80) + 2^-97 + ξ_T) | the same formula at the smaller n_rel |
| κ (`choose_kappa(ag, n_rel)`) | κ_run, κ_L at n_rel | the same rules at the smaller n_rel (κ_run and κ_L can only drop; κ_min = 40 usually binds) |
| scale search, flooding, sampler budget, q0 / (Q) checks, d_max | over releases 1, 2, (y) | over releases 2, (y): the loop runs over `stages`, unchanged code |
| output | | adds `releases_schedule`; `releases` has no key '1' |
| ledger (`run_cost`, `Ledger.admit_run`) | charges n_rel releases | charges n_rel = 1 / 2 releases (SD: γ; hockey-stick: ε' = n_rel ε'(κ, δ') and γ = n_rel(δ_B + δ' + ξ_T)). The admission meta records `releases` |
| O, `party_o.py` | aggregates and packs M1, M2, (M_y) | packs **M2 (and M_y) only**: the one release is stage 2's M2, with the same entries, slots, circuit, B_tot and Δ_x. There is no M1, so the aggregation does not pay for a stage-1 sum. The release deadline ('auto') uses the largest σ_c² of the run's releases, as before |
| R, `party_r.py`, public checks | recomputes Calibrate; compares σ_c² and the sampler budget per release, and Ω_V | also compares `releases` in the agreement and **the set of release keys, n_rel, the schedule and ledger_cost** (the cost to a relative 1e-12) against O's published calibration; tested by tampering O's public parameters (`test_tamper_pub`, test-only) |
| O, a release request outside the schedule (e.g. stage 1 with 'one') | raised (crash) | **refused** (`refuse`, nothing sent; tested with R's test-only `test_request_stage`) |
| R, interval labels | none (the paper's guarantees) | `result['interval_labels']` (`solve.one_release_interval_labels`); see "Intervals" below; also in `publish.infer_published` and `run_protocol.py` |
| R, release requests | 1, then 2, then (y) | 2, then (y) |
| R, ridge rule | `stage1_rule(G1, σ1, σ2)` on release 1 | `stage1_rule(G2, σ∘, σ∘)` on the one release (G2 assembled from R's exact A and the released B, C), so γ∘ = σ∘(2ϑ*√p + q) |
| R, gate, solve, intervals | `stage2_infer` at σ2 | the same call at σ∘ on the same release (bootstrap at σ∘ around it, λ treated as fixed; L̂ comes from the same release). σ_yy = σ∘ (joint) or σ_y (separate) |
| R output | `G1`, `rel1`, `decoded['1']` | these are `None`; adds `releases` |
| `vfr/publish.py` | two published vectors at f1_pub : 1 − f1_pub of ρ_pub | ONE published vector (stage 2's layout) at the whole ρ_pub. `release['stage1'] = None`, `calibration['schedule'] = 'one'`, and σ_R1 := σ_R2. `infer_published` applies the rule to the published G2 with σ1 = σ2 = total s.d. and σ_A1 = σ_R2. `protocol_sigmas` maps the missing '1' to σ2. The n_rel δ_B event uses the run's n_rel |
| key proof (`zk/`) | | independent of the schedule. With `key_proof=True`, Calibrate bounds B_tot by `btot_proved` for releases 2 and y, as before |
| `run_protocol.py` | | `--releases one`, with interval labels; warns that `--f1` has no effect |
| `bench/validate.py`, `bench/bench_e2e.py`, `bench/cost_model.py` | | `--releases one`. Outputs go to `validation_1r.json`, `e2e_..._1r.json` and `cost_model_1r.*`; the two-release files are never overwritten. In `cost_model`, `model(..., n_rel=)`, `predict_run(..., n_rel=)` and `n_rel_of(releases, joint)` are added, with defaults unchanged |
| `experiments/v31_settings/encrypted_settings.py` | | `--releases one` (one-release simulation comparator; output `encrypted_spot_1r.json`) |
| `experiments/cost_v2` | | `agreement()` reads `cfg['releases']`, records carry `releases`, and `run_sweep.py` gains `--releases one` and the paired sweep `onerelease` (`experiments/cost_1r/PLAN.md`) |
| `experiments/encrypted_v2/encrypted_v2.py` | | **not modified**: it is pre-registered. The one-release variant is `experiments/encrypted_1r/encrypted_1r.py`, which imports its design and statistics (`experiments/encrypted_1r/PLAN.md`) |
| full-record SSP baseline (`calibrate(..., fullrecord_sens=...)`) | | refused with 'one' (it is not a protocol mode) |

## σ∘ is derived directly

Calibrate derives σ∘ from ρ2 = (1 − f_y[separate]) ρ_run at the stage-2 sensitivity. It does so with the usual
Δ_enc → σ_c² = ⌈Δ_enc²/(2ρ2)⌉ → σ_slot chain. It does not rescale σ2. The plaintext simulations use σ2·√(1−f1)
(joint) or σ2·√((1−f1−f_y)/(1−f_y)) (separate), and the two agree. The relative difference is below 1e-9 once the two
runs' ρ_run are matched (`test_sigma_one_vs_sqrt_one_minus_f1`). The one-release run has a smaller n_rel, so its γ is
smaller, δ_DP is larger and ρ_run is larger by about 1e-4 relative. Unmatched, σ∘ is therefore about 1e-4 BELOW the
simulations' value, so the simulations are very slightly conservative. In separate mode σ_y is unchanged once ρ_run is
matched (below 1e-12). Ω_f can differ by a fraction of a bit, because the scale search is rerun for the releases that
remain.

## The ridge rule and the gate on one release

- **The rule.** `stage1_rule(G2, dA, σ∘, σ∘, α_L, ϑ*, κ_Ψ, r1_mode)` gives r1 = σ∘ q and g* = 2ϑ*σ∘√p, so the
  threshold is γ∘ = σ∘(2ϑ*√p + q).
- **The radius q.** The B, C noise of the one release has the masked structure of a stage-1 release: the same entries,
  zero on A, and unit s.d. after scaling. So q is `solve.r1_unit(p, dA, α_L, r1_mode)` unchanged. For `r1_mode='exact'`
  it is the cached Monte Carlo UCB in `vfr/r1_quantiles.json`, keyed by (d_A, d_O, α_L), and no new cache entries are
  needed.
- **The gate cannot refuse.** λ makes λmin(G2 + λΨ) ≥ γ∘, so the gate statistic is at least ϑ* + q/(2√p). That bound
  is ≥ 1 in every named setting (`test_gate_cannot_refuse_on_one_release`). The gate stays in `stage2_infer` as a
  check. It could refuse only in a setting with ϑ* + q/(2√p) < 1, and none exists.

## Intervals: what is guaranteed with one release (Appendix E, §S11)

λ̂ and L̂ are read from the same noisy release as the estimate, so the two-release guarantees do not carry over.
R's one-release result therefore carries `interval_labels`. The two-release outputs carry no labels: their
guarantees are the paper's, unchanged.

| interval | ridge off (λ̂ = 0) | ridge on |
|---|---|---|
| Wald, `half_theta` | Theorem S11b: the two-release bound at σ∘ plus π_on | Theorem S11c only: a finite-sample bound with selection terms, vacuous at the operating point, and first-order asymptotics. Not an exact 1 − α_CI guarantee |
| bias-aware, `half_beta_guaranteed` | **'ridge off: guaranteed (S11b)'** | **'ridge on: not proved, simulation evidence only'** (§S11, `\status{open}`) |
| working model, `half_beta_model` | as above, and only under the working model | as above, and only under the working model |

## Tests (`tests/test_one_release.py`, 34 tests)

- **Calibration:**
  - schedule validation;
  - the σ∘ relation, joint and separate at f1 ∈ {0.1, 0.25}, plus the direct formula Δ2/√(2ρ2);
  - n_rel, γ, κ_run at n_rel = 1;
  - κ_L for both ledger accountings;
  - flooding and q0;
  - key-proof calibration.
- **Ledger:** the charge equals `run_cost(n_rel, ...)` for both accountings, and admission spends exactly that.
- **Rule and gate:** gate ≥ ϑ* + q/(2√p) ≥ 1 for the settings prev, I, P and P0.
- **End to end** (R and O as processes):
  - toy, η = 0;
  - toy in separate mode, η = 0;
  - a sampler failure is refused, with the cost charged;
  - a bad schedule is refused at Setup;
  - toy with key proof;
  - **R's schedule check fires** when O's public parameters gain a stage-1 entry, or have a different n_rel or charge;
  - **O refuses a stage-1 request** in one-release mode, sends nothing, and the charge stays.
- **Noise on, joint** (synthetic, n = 300): one release, the n_rel = 1 charge, noise at σ∘.
- **Noise on, separate** (B_y = 50):
  - release 2 and release y;
  - σ_yy = σ_y in U_yy, checked against the formula;
  - the n_rel = 2 charge;
  - the publication's n_rel δ_B = 2δ_B.
- **Replay, joint and separate:** with the noise recorded in R's decoded release, `common2.ssp1_estimate` reproduces
  the encrypted path's λ, Ψ, L̂, θ̃ and gate. It is an independent implementation of the rule and the solve
  (`scommon.stage1_vec`, `v31_eval.stage2_solve`). The interval comparison through `common2.infer_one` is a wiring
  check only, since it shares `solve.stage2_infer` and the seed.
- **Independent inference check, joint and separate:**
  - θ and the gate are recomputed directly;
  - the Wald half-widths are checked against an independent 40,000-draw Monte Carlo of the mechanism around the same
    release (own generator and noise construction; tolerance 5%);
  - U_yy, B_β, the bias bound and the bias-aware half-widths are recomputed from their formulas (3%);
  - the labels are checked.
- **Ψ = Π_O replay** (plaintext): R's functions (assemble, `stage1_rule` at σ∘, `stage2_infer`) against
  `ssp1_estimate` on the same noise, on a design whose O block is nearly singular.
- **Publication:** one published vector at the whole ρ_pub, the rule on it with σ_A = σ_R, n_rel δ_B = δ_B.

## Unsure / not done

1. **Release key.** The one release reuses key 2 (`cal['releases']['2']`, `Ms[2]`, the stage string '2' on the wire).
   It is exactly stage 2's packing, so btot, aggregate and the entry map need no change. A separate key such as 'o'
   would be clearer in transcripts, but it would touch btot and every per-stage table.
2. **Statistical validity.** (See "Intervals" above for what is proved and how outputs are labelled.) The coverage of the Wald and bias-aware intervals, with λ and L̂ chosen from the same
   noisy release, rests on Appendix E §S11 and `reports/onerelease/`. I implemented what the task specifies (bootstrap
   at σ∘, λ fixed, the same α_L / α_U / α_CI split) and did not re-derive the theory. In particular, I did not check
   that L̂ (an α_L event on the same noise) and the interval's α_CI still combine by a union bound here.
3. **κ with the statistical-distance ledger.** κ can drop with n_rel, so the per-release slack can be larger. The
   run's γ can then exceed the two-release γ (observed in separate mode), though it stays within the rule. This is
   correct, but the one-release run is not uniformly cheaper in γ.
4. **Publication in exact mode.** With `r1_mode='exact'` and publication on, the published structure has a NEW ratio
   σ_R/σ_total. The first call then runs the 1e6-draw Monte Carlo for `r1_quantiles_pub.json`. The tests use 'union'.
5. **Bench scripts.** `bench/validate.py`, `bench/bench_e2e.py` and `bench/cost_model.py` take `--releases one`.
   `bench/utility_runs.py`, `bench/scale_options.py` and `btot.table` still assume two releases.
6. **`f1`.** f1 stays in the agreement and in R's equality check, but it is unused with 'one'. `f1_pub` is likewise
   unused when publishing.
7. **Paper text.** `popets/sections/05_privacy.tex` states n_rel ∈ {2, 3} and ρ1 = f1ρ_run. The privacy proof is
   generic in the releases, so the guarantee carries over to n_rel ∈ {1, 2}, but the text does not say so. A sentence
   is needed there and in Appendix D. Per my instructions I did not touch `paper/` or `popets/`. DEVIATIONS.md A30
   records the deviation.
8. **Conversion.** ρ_run = rho_tight(ε, δ_DP) (the CKS zCDP conversion) is valid for any number of Gaussian releases.
   For a single Gaussian release the analytic Gaussian conversion would be tighter, a possible gain that is not used.

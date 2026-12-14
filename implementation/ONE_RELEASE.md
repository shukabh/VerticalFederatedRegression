# One-release schedule (`Agreement.releases = 'one'`)

The protocol v3.1 makes two releases per run. Stage 1 releases triu B and C at s.d. σ1, using the share f1 of ρ_run. R
chooses the ridge (λ, Ψ) from that release. Stage 2 then releases every O-dependent entry at σ2. In separate mode y'y
also gets its own release, at the share f_y.

`Agreement(..., releases='one')` drops stage 1. The run makes ONE release of every O-dependent entry, which carries the
whole ρ_run. In separate mode y'y still has its own release, at its unchanged share f_y. R applies the stage-1 rule,
the gate, the solve and the inference to that one release. This is the encrypted counterpart of the plaintext
estimator `experiments/v2_stats/common2.py` `ssp1_sigmas` / `ssp1_estimate`. The default is `releases='two'`, and with
it every output is unchanged (the full test suite passes as before).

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
| R, `party_r.py`, public checks | recomputes Calibrate; compares σ_c² and the sampler budget per release, and Ω_V | also compares `releases` in the agreement, **the set of release keys, n_rel and ledger_cost** against O's published calibration |
| R, release requests | 1, then 2, then (y) | 2, then (y) |
| R, ridge rule | `stage1_rule(G1, σ1, σ2)` on release 1 | `stage1_rule(G2, σ∘, σ∘)` on the one release (G2 assembled from R's exact A and the released B, C), so γ∘ = σ∘(2ϑ*√p + q) |
| R, gate, solve, intervals | `stage2_infer` at σ2 | the same call at σ∘ on the same release (bootstrap at σ∘ around it, λ treated as fixed; L̂ comes from the same release). σ_yy = σ∘ (joint) or σ_y (separate) |
| R output | `G1`, `rel1`, `decoded['1']` | these are `None`; adds `releases` |
| `vfr/publish.py` | two published vectors at f1_pub : 1 − f1_pub of ρ_pub | ONE published vector (stage 2's layout) at the whole ρ_pub. `release['stage1'] = None`, `calibration['schedule'] = 'one'`, and σ_R1 := σ_R2. `infer_published` applies the rule to the published G2 with σ1 = σ2 = total s.d. and σ_A1 = σ_R2. `protocol_sigmas` maps the missing '1' to σ2. The n_rel δ_B event uses the run's n_rel |
| key proof (`zk/`) | | independent of the schedule. With `key_proof=True`, Calibrate bounds B_tot by `btot_proved` for releases 2 and y, as before |
| `run_protocol.py` | | `--releases one` |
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

## Tests (`tests/test_one_release.py`, 25 tests, about 100 s)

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
  - toy, η = 0: one release ciphertext, whose statistics equal toy.json;
  - toy in separate mode, η = 0: release 2 plus y, exact statistics;
  - a sampler failure on the one release is refused and the one-release cost stays charged;
  - a bad schedule is refused at Setup and nothing is charged;
  - toy with key proof;
  - synthetic, noise on: one release, the ledger charge, noise at σ∘.
- **Replay:** with the noise recorded in R's decoded release (unit noise fed through a Generator stand-in, at the same
  σ), `common2.ssp1_estimate` + `common2.infer_one` reproduce the encrypted path:
  - the ridge (λ, Ψ, L̂), θ̃ and the gate;
  - Vmech and the Wald and both bias-aware half-widths;
  - RSS, U_yy and B_β, to rtol 1e-7 or tighter.

  The simulations' own σ (two-release calibration × √(1−f1)) matches σ∘ to 1e-3.
- **Publication:** one published vector at the whole ρ_pub, the rule on it with σ_A = σ_R, n_rel δ_B = δ_B.

## Unsure / not done

1. **Release key.** The one release reuses key 2 (`cal['releases']['2']`, `Ms[2]`, the stage string '2' on the wire).
   It is exactly stage 2's packing, so btot, aggregate and the entry map need no change. A separate key such as 'o'
   would be clearer in transcripts, but it would touch btot and every per-stage table.
2. **Statistical validity.** The coverage of the Wald and bias-aware intervals, with λ and L̂ chosen from the same
   noisy release, rests on Appendix E §S11 and `reports/onerelease/`. I implemented what the task specifies (bootstrap
   at σ∘, λ fixed, the same α_L / α_U / α_CI split) and did not re-derive the theory. In particular, I did not check
   that L̂ (an α_L event on the same noise) and the interval's α_CI still combine by a union bound here.
3. **κ with the statistical-distance ledger.** κ can drop with n_rel, so the per-release slack can be larger. The
   run's γ can then exceed the two-release γ (observed in separate mode), though it stays within the rule. This is
   correct, but the one-release run is not uniformly cheaper in γ.
4. **Publication in exact mode.** With `r1_mode='exact'` and publication on, the published structure has a NEW ratio
   σ_R/σ_total. The first call then runs the 1e6-draw Monte Carlo for `r1_quantiles_pub.json`. The tests use 'union'.
5. **Bench scripts.** `bench/validate.py`, `bench/utility_runs.py`, `bench/scale_options.py` and `btot.table` still
   assume two releases. They were not changed.
6. **`f1`.** f1 stays in the agreement and in R's equality check, but it is unused with 'one'. `f1_pub` is likewise
   unused when publishing.

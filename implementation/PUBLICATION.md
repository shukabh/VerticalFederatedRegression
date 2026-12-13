# Researcher-side publication: R's own noise before anything is published

Code: `vfr/publish.py` (R side), `vfr/solve.py` (inference with the total noise), `vfr/dp.py` (Agreement fields).
Tests: `tests/test_publish.py`. Experiment: `experiments/publication/sim_publication.py`, results in
`reports/publication/`. Paper block: `implementation/publication_section.tex`.

## 1. The problem: post-publication leakage to O

The protocol's guarantee is to O (the register holder) against R: replace-one of an O-side row (x_O, y) with R's
row fixed, (eps_run, delta_run)-DP, with all of the noise eta drawn by O. Nothing protects the cohort against O
itself after R publishes, because O knows eta exactly:

* if R publishes its decoded statistics Ĝ₂ = G₂ + η₂, O subtracts η₂ and obtains the exact C, c_R and the cohort's
  exact moments over O's own register (B, c_O, yᵀy, n, Σx_O, Σy);
* if R publishes θ̃ with intervals, O knows every noise term entering them except R's exact block A, so θ̃ and the
  interval ends give about 2p exact equations in the noiseless statistics.

From the moments over its register O can test whether a record of its register is in the cohort. With O's
register moments φ(x_O, y) = (x_O, y, triu(x_O x_Oᵀ), x_O y, y²) (35 entries for d_O = 6), the likelihood-ratio test
for "j is in the cohort" has advantage ≈ 2Φ(M_j / (2√n)) − 1, M_j the Mahalanobis distance of φ_j from the population
mean (measured in `reports/publication/`: 0.07 for a median record at n = 1,000). This is the two-party obstruction of
Hwang et al. (hwang2025insecurity; paper Remark rem:whoknows) seen from the other side: noise that one party drew
gives no protection against that party. The protocol's η protects O's register against R (and, by post-processing,
against anyone who does not know η); against O, only noise that O does not know can help. So R's noise must suffice
alone against O.

## 2. The mechanism

R publishes two releases of **all** the sufficient statistics, including its own exact block A, each perturbed by
noise E_R that R draws and never discloses:

| release | entries (upper-triangle conventions of the protocol) | published value |
|---|---|---|
| stage 1 | triu of G = Σ ẋẋᵀ over the cohort (A, C, triu B), without G₀₀ = n | Ĝ₁ + E_R1 |
| stage 2 | triu of the (p+1)×(p+1) moment matrix of (ẋ, y) (A, C, triu B, c_R, c_O, yᵀy), without n | Ĝ₂ + E_R2 |

(ẋ = (1, x_R, x_O); the first row of A is (n, Σx_R), of C is Σx_O and the first entry of c_R is Σy, so the first
moments are included.) n is published exactly: it is invariant under replace-one. E_R1, E_R2 are independent
Gaussian vectors with i.i.d. entries of s.d. σ_R1, σ_R2 on every published entry (m₁ = p(p+1)/2 − 1 = 65 and
m₂ = (p+1)(p+2)/2 − 1 = 77 entries at p = 11).

The published estimate, gate and intervals are computed **from the two published releases only**
(`publish.infer_published`), by Algorithm 6 with the total noise (Section 5). Anyone can recompute them from the
release and the public parameters.

Why both releases, not only Ĝ₂ + E_R: the protocol's ridge (λ, Ψ) and L̂ come from the stage-1 release, and
λ_I = g* + r₁ − λ_min(Ĝ₁) is, to O, an exact function of the noiseless (A, C, B). Publishing a θ̃ that uses the
protocol's λ would leak it. Either stage 1 is published with noise too (our choice: it reuses the protocol's stage-1
information and keeps Algorithm 6 unchanged), or a ridge rule must be computed from the stage-2 publication alone
(by Gaussian noise splitting, which is equivalent to a budget split).

What must not happen (each would leak an exact function of the noiseless statistics to O):

* publishing anything computed from Ĝ₁, Ĝ₂ (the protocol's estimate, its gate decision, its λ);
* deciding *whether* to publish from the unpublished statistics (e.g. only when the protocol's gate passes). R
  publishes the release unconditionally once it has decided to publish; the published gate is a post-processing;
* reusing E_R for a second publication, or publishing a second model from Ĝ₂ with fresh noise without charging it.
  Other models fitted from the published release are free (post-processing).

### Variant: publishing only θ̃ and the intervals

The guarantee is the same: θ̃ and the intervals are post-processing of the noised statistics, so not publishing the
statistics themselves buys no privacy (and loses reproducibility and the possibility of other analyses). Noising the
statistics remains the right mechanism for this variant:

* output perturbation of θ̃ needs its full-record sensitivity, ≈ 2 B_x (B_y + B_x‖θ‖)·‖(G+λΨ)⁻¹‖, which is
  data-dependent (it needs a private lower bound on λ_min, i.e. a propose-test-release step) and, at the simulation
  bounds (B_x² = B_R² + B_O², ‖θ‖ ≈ 0.7), is larger than Δ_pub ≈ 93 per unit of ‖P‖;
* the intervals depend on the data through P, the bootstrap covariance and s̃²; with the statistics noised they cost
  nothing, while output perturbation would have to privatize them too;
* for the Gaussian mechanism the per-entry noise depends only on the ℓ₂ sensitivity, not on the dimension, and
  dropping entries barely lowers the sensitivity (dropping yᵀy leaves Δ = 92.67 unchanged on the simulation
  population). So publishing all sufficient statistics costs nothing over publishing the subset θ̃ needs.

## 3. Calibration

**Adjacency.** Replace one cohort member's **full** record (x_R, x_O, y) by another admissible one (the same box:
‖ẋ_R‖ ≤ B_R including the intercept, ‖x_O‖ ≤ B_O, |y| ≤ B_y). This is the membership adjacency at fixed n ("this
person or another one"), and it is what protects a cohort member against O, who may hold any row of its register.

**Sensitivity — exactly the full-record SSP quantity.** Replacing a record w = (x_R, x_O, y) by w′ changes the
stage-2 release by the first moments (w − w′) (the intercept row) and triu(w wᵀ − w′ w′ᵀ): this is, entry for entry,
the release of the full-record SSP baseline (`experiments/baselines/sens_full.py`, `release_change`, with
`intercept=True`), whose exact ℓ₂ sensitivity is Part B, Theorem S10c (both blocks of dimension ≥ 2) and Lemma S10d
(one block of dimension 1) of `docs/proofs/stats_s7_s10.tex`. The published statistics include R's block A and
C, c_R, B, c_O, yᵀy — all of those entries and nothing else — so the same quantity applies exactly:

* Δ_pub,2 = Δ_full (stage 2, joint yᵀy) = **92.6696** on the simulation population (B_R = 5.591, B_O = 6.242,
  B_y = 2.888, d_R = 4, d_O = 6), against the protocol's Δ = 86.18 (R's row fixed);
* Δ_pub,1 = Δ_G,full (stage 1) = **85.8156**, against the protocol's Δ_G = 77.20.

`publish.full_record_sensitivity` computes them with a copy of the closed enumeration of Theorem S10c (checked equal
to `sens_full.sup2_closed` in the tests) and, for a block of dimension 1, with `sens_full.delta_full` (Lemma S10d,
needs sympy). `tests/test_publish.py` checks the layout (the change of the published vector equals the full-record
release change in norm for random records) and that a direct maximization over actual record pairs on small boxes
never exceeds the value and attains it to 2e-3.

**Decoding error.** R's decoded statistics are G + η + e, with e the CKKS decoding error (deterministic encoding
terms and the flooded encryption error), which depends on the data and which O does not know exactly. Per entry,
|e| ≤ N (d_max + 1/2 + B_tot)/Ω_f (`publish.decoding_error_bound`, from the run's calibration; 1e-5 to 2.3e-5 at the
paper's settings, 16k-1M rows, eps 1-4). So the quantity O can compute, decoded − η, has sensitivity at most Δ + 2√m · dec_err (relative
increase 2e-5). In the plaintext simulation dec_err = 0.

The bound on e holds on the event G that every release's flooded error stays within B_tot, which fails with
probability at most n_rel δ_B over the keys and coins (n_rel = 2 releases in joint mode, 3 with a separate yᵀy;
δ_B = 2^−50 by default). Nothing is claimed outside G, so the publication's unconditional δ is
**delta_pub_eff = delta_pub + n_rel δ_B** (`publish.delta_B_event`; `calibration['delta_pub_eff']`, rounded up, and
`out['guarantee']` report it). `publish_from_run` takes n_rel and δ_B from the run's calibration; `publish(...)` takes
`n_rel_delta_B` directly, and without it uses 0 for plaintext statistics (dec_err = 0: there is no decoding and no
event) and the conservative 3 δ_B otherwise. ρ_pub is still calibrated at delta_pub (below), so the noise is
unchanged: at the paper's parameters n_rel δ_B = 2^−49 ≈ 1.8e-15 against delta_pub = 1e-9, i.e. delta_pub_eff =
1.0000018e-9.

**Floating-point decoding (DEVIATIONS A29).** R's decoder (`CKKSCore.decode_i128`) computes the slot values with a
double-double FFT and rounds them to double. `publish.decoding_fp_error_bound` bounds the difference from the exact
real slot value with the code path: E_dd = 2^−93.2 N (q0/2)/Ω_f for the double-double part (|v_n| ≤ q0/2 after the
centred CRT) plus u|x|, u = 2^−53, for the final rounding. Because the second term grows with the value, which
contains η, R clips its decoded statistics at a public power of two X ≥ n_R^max max(B_R², B_O², B_y²) + 2^20 σ_max
(`publish.clip_bound`) before adding E_R; then the error is at most E_dd + uX/(1−u) for every value, and
`publish_from_run` adds it to dec_err. At the paper's parameters (1M rows, eps 1) this is 2.1e-7, 0.9% of the decoding bound (2.3e-5).
`tests/test_decode_fp.py` checks the decoder against an exact integer reference.

**Noise (zCDP, tight conversion, exact sampler).** ρ_pub = `dp.rho_tight(eps_pub, delta_pub)` (the
Canonne–Kamath–Steinke conversion used for the protocol), split ρ₁ = f1_pub ρ_pub and ρ₂ = (1 − f1_pub) ρ_pub
(default f1_pub = f1). R rounds each statistic to the grid 2^−40 and adds an exact discrete Gaussian
(`vfr/sampler.py`, CKS20) with integer variance σ_c,k² = ⌈Δ_Z,k² / (2ρ_k)⌉, Δ_Z,k = (Δ_k + 2√m_k dec_err)·2^40 + √m_k
(rounding moves each entry by less than one grid unit), so each release is ρ_k-zCDP exactly and the two compose to
ρ_pub. The effective s.d. σ_R,k = σ_c,k 2^−40 exceeds Δ_k/√(2ρ_k) by about 1e-10 (relative). On the simulation
population at eps_pub = 1, delta_pub = 1e-9, f1_pub = 0.25: σ_R1 = 991.8, σ_R2 = 618.4 (the protocol at eps = 1
under setting I: σ₁ = 892.4, σ₂ = 575.2).

## 4. Budget

R's own (eps_pub, delta_pub), set in the Agreement (the guarantee reported is (eps_pub, delta_pub_eff), Section 3) (`publish`, `eps_pub`, `delta_pub`, `f1_pub`; default off).
It is not charged to O's ledger and plays no part in Calibrate. The two budgets protect different parties under
different adjacencies against different adversaries:

| | protocol (eps_run, delta_run) | publication (eps_pub, delta_pub_eff = delta_pub + n_rel δ_B) |
|---|---|---|
| protects | O's register rows | cohort members' full records |
| adjacency | replace one O-side row (x_O, y), R's row fixed | replace one cohort member's (x_R, x_O, y) |
| against | R (and, by post-processing, anyone not knowing η) | O, who knows η and its register (and third parties) |
| noise it rests on | η (drawn by O) | E_R (drawn by R) |
| accounted by | O's ledger, across runs on the register | R, across publications about the same people |

Neither noise helps against the party that drew it. Against third parties both guarantees hold at once (the
publication is a post-processing of R's protocol output, so the protocol's guarantee extends to it). Several
publications about overlapping cohorts compose in zCDP on R's side.

## 5. Inference from the published releases

The published releases carry the total noise: on B, C (and c, yᵀy in stage 2) the protocol's η plus E_R, on R's
block A only E_R:

  σ_tot,1 = √(σ₁² + σ_R1²) off A, σ_R1 on A;  σ_tot,2 = √(σ₂² + σ_R2²) off A and on c, σ_R2 on A;
  σ_tot,yy = √(σ_yy² + σ_R2²).

`solve.stage1_rule(..., sigma_A1=σ_R1)` and `solve.stage2_infer(..., sigma_A=σ_R2)` take σ₁ = σ_tot,1,
σ₂ = σ_tot,2, σ_yy = σ_tot,yy; with sigma_A = 0 (the default) both are bit-identical to before. What changes:

* **Stage-1 radius.** r₁ must bound λ_max of the total stage-1 noise. The union radius
  σ_tot,1(2√p + 2√ln(1/α_L)) is unchanged (Part B, Lemma S2 allows any mask and any variances ≤ σ²); the exact
  radius is the Monte Carlo upper confidence bound for the published noise structure (A block at ratio σ_R1/σ_tot,1,
  A₀₀ exact; `solve.r1_quantile_exact_blocks`, cached in `vfr/r1_quantiles_pub.json`). It rises slightly with the
  ratio (setting I, α_L = 0.0025: 7.434, 7.607, 7.836 for ratios 0.29, 0.74, 0.97, against 7.415 for the protocol's mask).
* **Ridge threshold and gate.** g* = 2θ*σ_tot,2√p, and the gate/validity ratio is
  λ_min(Ĝ₂,pub + λΨ)/(2σ_tot,2√p): σ_tot,2 is the largest entry s.d. of the total noise.
* **Parametric bootstrap.** Each bootstrap draw adds both noises: `solve.block_noise` (η's masked structure at
  σ_tot,2 plus an independent A block at σ_R2), c at σ_tot,2, yᵀy at σ_tot,yy; the truncation is unchanged. The
  mechanism covariance V_mech of the Wald interval for θ_λ, and its part in the bias-aware interval, therefore include
  E_R. A bootstrap that forgets E_R under-covers (`test_published_interval_coverage`).
* **Bias-aware interval.** L̂ = max(0, λ_min(Ĝ₁,pub) − r₁) with the radius above, U_yy with σ_tot,yy, and the
  variance V = V_mech + σ̄² P̃ Ĝ₂ P̃ with everything computed from the published release.

## 6. Guarantee

**Theorem (publication).** Let D, D′ be cohorts of the same size n that differ in one member's full record, all
records in the agreed box. Fix any value v of everything O holds: its register, its keys and coins, η₁, η₂ and its
whole protocol view. Then for every measurable S,

  Pr[Pub(D) ∈ S | V_O = v] ≤ e^{eps_pub} Pr[Pub(D′) ∈ S | V_O = v] + delta_pub,

outside the event (probability at most n_rel δ_B over the keys and coins, Section 3) on which some release's
flooded error exceeds B_tot, where Pub is the pair of published releases together with everything computed from
them (θ̃, gate, intervals). Unconditionally on that event the publication is (eps_pub, delta_pub + n_rel δ_B)-DP
(`delta_pub_eff`). The same holds for an adversary with any side information independent of R's publication coins,
and in particular for third parties. For plaintext statistics (simulation) there is no such event and the δ is
delta_pub.

*Proof sketch.* Given V_O = v, the stage-k release is round(z_k(D)·2^40) + Z_k over 2^40, with
z_k(D) = (decoded statistics) − η_k + η_k and η_k fixed by v; the shift by the known η_k is a bijection, so it
suffices that round((G_k(D) + e_k(D))·2^40) + Z_k is ρ_k-zCDP. Its ℓ₂ sensitivity in grid units is at most
(Δ_k + 2√m_k dec_err)·2^40 + √m_k = Δ_Z,k (exact full-record sensitivity, decoding error, rounding). Z_k is an exact
discrete Gaussian of variance σ_c,k² ≥ Δ_Z,k²/(2ρ_k), drawn by R from a CSPRNG independent of v and of D, so the
release is ρ_k-zCDP (Canonne, Kamath and Steinke 2020, discrete Gaussian mechanism), conditionally on v. The two
releases compose to ρ_pub-zCDP, which implies (eps_pub, delta_pub)-DP by the tight conversion, for every value of
R's keys and coins in G (Δ_Z,k uses the decoding-error bound, valid on G only); outside G, of probability at most
n_rel δ_B, nothing is claimed, which adds n_rel δ_B to δ; θ̃, the gate and the intervals are post-processing (the bootstrap uses fresh coins independent of D). Conditioning on V_O = v is allowed
because E_R is independent of V_O; O's view itself may depend on D only through the protocol, whose transcript to O
is simulatable from O's input (the protocol's security against O, G1/G2), and the statement above is conditional on
it. ∎

What the theorem does not cover: anything R discloses that is not a function of the published release (e.g. the
protocol's own estimate, or facts about which of R's records matched); re-publication with fresh noise (charged by
composition); the record-level box (records outside the bounds are clipped by the parties, as in the protocol).

Membership inference, consequently: for every record and every test, TPR ≤ e^ε FPR + δ, so the advantage is at most
(e^ε − 1 + 2δ)/(e^ε + 1) = 0.462 at eps_pub = 1; the Gaussian mechanism is moreover μ-GDP with μ = √(2ρ_pub), which
caps the advantage at 2Φ(μ/2) − 1 = 0.069 at eps_pub = 1 and 0.252 at eps_pub = 4 for the worst-case record. Results of
the attack: `reports/publication/README.md`.

## 7. Interface

```python
from vfr import dp, publish
ag = dp.Agreement(..., publish=True, eps_pub=1.0, delta_pub=1e-9)           # f1_pub=None: f1
run = party_r.run(...)                                                       # R's protocol output
out = publish.publish_from_run(ag, run, boot_rng=np.random.default_rng())   # exact sampler, dec_err from the run
out['release']      # n, stage1, stage2 (published vectors), calibration (sigma_R1, sigma_R2, Delta, rho,
                    #   delta_B_event = n_rel delta_B, delta_pub_eff = delta_pub + n_rel delta_B, ...)
out['estimate']     # infer_published: stage-1 rule and stage2_infer on the release (theta, gate, intervals)
out['guarantee']    # the statement with the numbers
publish.infer_published(ag, out['release'], sig, rng)   # what anyone can recompute from the release
```

`publish.publish(ag, G1, G2, c2, yy2, n, sig, sampler='exact'|'float', ...)` takes the decoded statistics directly;
`sampler='float'` (numpy Gaussian) is for simulation only. With `ag.publish` False, `publish` refuses and no output
of the protocol changes.

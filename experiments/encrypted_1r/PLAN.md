# Plan (draft pre-registration): encrypted validation of the one-release schedule

**Status: DRAFT. No counted run has been made.** The plan becomes the pre-registration when it is committed on its
own with `encrypted_1r.py` and `launch.sh`, under a clean tree, as `reports/encrypted_1r/PREREGISTRATION.md`. Its
commit hash then goes in `reports/encrypted_1r/README.md`. From that commit on, the rules of
`reports/encrypted_v2/PREREGISTRATION.md` apply unchanged:

- no run is added, dropped, re-run or re-weighted because of what it shows;
- the acceptance rules are not changed;
- every result is reported, pass or fail;
- a crash (no record) is re-run with the same k and seeds and logged;
- a refusal is a result.

## What is tested

This is the full two-process protocol with `Agreement.releases = 'one'` (`implementation/ONE_RELEASE.md`):

- O makes ONE release of every O-dependent entry, triu B, C, c_R, c_O and y'y. The design is joint, so y'y has no
  release of its own.
- The release is re-randomized under R's public key, with η at σ∘ carrying the whole ρ_run.
- R applies the stage-1 rule to that release with σ1 = σ2 = σ∘, so γ∘ = σ∘(2ϑ*√p + q).
- R then applies the gate, the solve and the inference (parametric bootstrap, Bboot = 2,000 antithetic pairs, λ treated
  as fixed) to the same release.

Single-key CKKS, at the commit of the pre-registration. One protocol run at a time (two processes, 1 OpenMP thread
each).

**What is guaranteed in one-release mode** (Appendix E, §S11):

- **Gate.** It never refuses (Lemma S11a(b)).
- **Ridge off (λ̂ = 0).** The Wald and bias-aware intervals have the two-release bound at σ∘ plus π_on (Theorem
  S11b).
- **Ridge on.** The Wald interval has only Theorem S11c: a finite-sample bound with selection terms, vacuous at the
  operating point, plus first-order asymptotics. The bias-aware interval is **open**: not proved, simulation evidence
  only.

R's output labels its intervals this way (`result['interval_labels']`). The hypotheses below are therefore
EMPIRICAL checks where no theorem applies, and they are worded as such.

## Design (identical to encrypted_v2)

- **Data.** Fixed design X of `synthetic(16384, 12000, 11000, 10000, seed=11)`, reproduced by
  `encrypted_v2.dataset()` (imported, not modified):
  - n = 10,000 matched records, p = 11;
  - O's register: 12,000 rows padded to 16,384;
  - R's cohort: 11,000;
  - bounds B_R = 5.591, B_O = 6.242, B_y = 2.888.
- **Privacy parameters.** δ_run = 1e-9; κ = 40 (ε ≤ 2) and 48 (ε = 8), as in encrypted_v2.
- **Fresh outcomes.** Each run draws y_i = clip(μ_i + 0.7071 e_i, ±B_y).
- **Targets.**
  - θ_λ = (G + λ̂Ψ̂)^{-1} c, with the run's own λ̂, Ψ̂ and data.
  - β* = G^{-1} Z'E[ỹ | X], the same β* as encrypted_v2.

## Configurations, counts and regimes

Regimes come from `encrypted_1r.py design`: a plaintext check with 200 one-release draws per configuration, made
when this draft was written. It inspects only the regime, not coverage.

| cfg | setting | ε | σ∘ (σ2·√(1−f1) of the simulations) | regime in the design check | intervals | encrypted runs |
|---|---|---|---|---|---|---|
| I2 | I | 2 | 257.27 (257.32) | ridge on in 99.5% (Ψ = Π_O in 10.5%), L̂ > 0 in 100%, gate ≥ 3.6 | yes | **120** |
| I8 | I | 8 | 71.21 (71.23) | ridge off in 100% (λ = 0; the rule reports kind 'O' at λ = 0, which is the unpenalized solve), gate ≥ 11.9 | yes | **120** |
| P1 | P | 1 | 498.06 (498.11) | ridge on in 100% | no | **60** |

**300 counted encrypted runs.**

**Plaintext comparator.** 10,000 replicates per configuration (`encrypted_1r.py plain`). They use:
- fresh outcomes from a separate seed stream;
- one release at the encrypted runs' calibrated σ∘ (`dp.calibrate` with `releases='one'`, not the √(1−f1)
  shortcut);
- the rule on that release (`scommon.stage1_vec`) and `solve.stage2_infer`.

**Order.** I2 k = 0..119, then I8 k = 0..119, then P1 k = 0..59, in one sequential chain (lane A). Lane B runs the
comparators. Then `summarize`. All of this is in `launch.sh`, which refuses to start on a dirty tree.

**Seeds** (`SEED = 20261214`, ID = {I2: 11, I8: 12, P1: 13}, all distinct from encrypted_v2):

| what | seed |
|---|---|
| outcome noise of run k | `SeedSequence([SEED, ID, 0, k])` |
| R's bootstrap | `10**6·ID + k` |
| plaintext replicate r: outcomes | `[SEED, ID, 1, r]` |
| plaintext replicate r: release noise | `[SEED, ID, 1, 10**6]` |
| plaintext replicate r: bootstrap | `[SEED, ID, 2, r]` |

The protocol's own randomness (keys, encryption errors, η, the OPRF key, the shuffle) comes from the OS CSPRNG.

**Smoke tests (not counted).** Before this draft, one run each of I2, I8 and P1 was made with `--smoke`:
- seed stream 9, written only to `experiments/_work/encrypted_1r/`;
- 28.2 s per run;
- 40 plaintext replicates each, and `summarize --smoke`.

Their only use was to check the mechanics. Every field was present, the reproduction error was ≤ 2e-4 of the
tolerance on both replay paths, no gate refused, and n_rel = 1. With one run, the coverage verdicts are undefined and
were not considered.

## Hypotheses

- **H1 (Wald coverage, empirical; I2 and I8).** The Wald interval for θ_λ covers at its nominal per-coefficient level
  1 − α_CI = 0.955.
  - Reading in I8 (ridge off): a check of S11b's asymptotic regime.
  - Reading in I2 (ridge on): an empirical check only, since S11c's bound is vacuous here.
- **H2 (bias-aware coverage, ridge off; I8 only).** The bias-aware interval reported as guaranteed covers β* at
  least at 0.95 per coefficient, on the runs with λ̂ = 0 (S11b). For I2 (ridge on) the same coverage is reported
  **descriptively** (open in theory), together with the working-model interval.
- **H3 (noise law).** The decrypted noise of the one release, standardized by σ∘, has mean 0 and s.d. 1. This holds on
  the 63 released O-dependent entries (51 of G, 11 of c, y'y) and on all other slots of the decrypted release.
- **H4 (agreement and replay).**
  - (a, b) The encrypted runs and the plaintext replicates have the same distribution of λ and of each coefficient.
  - (c) The same Wald coverage.
  - (d) Every run's release, rebuilt from its recorded noise, reproduces the run's λ, θ, gate decision and Wald
    half-widths through R's functions with the run's seed. Through the independent plaintext one-release estimator
    `common2.ssp1_estimate`, it reproduces λ, Ψ and θ.
  - (e) No gate refusal.
  - (f) n_rel = 1 in every run.

## Analysis

`encrypted_1r.py summarize` writes `reports/encrypted_1r/results.json`. It uses the same statistics as encrypted_v2:
- Coverage over runs whose release reached R. Per coefficient: Clopper-Pearson and an exact binomial test against the
  target. Pooled: a run-clustered s.e. (primary) and the naive Clopper-Pearson.
- Noise: an exact χ² CI of the s.d. and a z test of the mean.
- Two-sample KS tests for λ and for θ (Bonferroni over 11).
- Every figure with its Monte Carlo s.e.

## Power and sizing

**Wald coverage per configuration (120 runs × 11 intervals).**
- The design effect of encrypted_v2 was 1.27-1.30, giving a run-clustered s.e. ≈ 0.0065 at 0.955 and a 95% CI
  half-width ≈ 0.013.
- H1(a) fails when the upper CI end is < 0.955, i.e. when the observed coverage is < 0.942. If the true coverage is
  0.935 (a 2-point shortfall), this happens with probability ≈ Φ((0.942 − 0.935)/0.0078) ≈ 0.83, and with
  probability ≈ 0.5 at a 1.3-point shortfall.
- Per coefficient (binomial s.e. ≈ 0.019, Bonferroni over 11), only shortfalls of about 7 points or more are
  detectable.
- H4(c): the comparator's s.e. is ≈ 0.0015, so the difference has s.e. ≈ 0.0067.

**Bias-aware coverage, I8.** It was 1.00 in encrypted_v2 at the same ε with two releases, so H2 has little power
against small shortfalls by design. It is a one-sided check.

**Noise.**
- Released entries: 63 × 120 = 7,560 values per configuration, so the s.d. CI is ±0.016.
- All slots: about 16,320 values per run, about 1.96 M per configuration for I2 and I8. The band 0.003 is about 4.3
  s.e. for the mean and 6 s.e. for the s.d. For P1 (0.98 M values) it is about 3.0 s.e. for the mean: a false-failure
  probability of about 0.3% under H3.

**Compute.**
- Encrypted chain: 300 runs × 28.2 s ≈ 2.4 h on about one core, one run at a time.
- Comparator: 3 × 10,000 replicates, ≈ 25 min on a second core (encrypted_v2 needed 25 min).
- `summarize`: a few minutes (two replays per run).
- Total ≈ 2.5 h wall on two cores. Memory < 1 GB per process.

## Acceptance (applied mechanically by `verdicts()` in the script)

A hypothesis **passes** if every criterion holds in every configuration it applies to (`rollup`).

**H1** (I2, I8):
- (a) The upper end of the run-clustered 95% CI of pooled Wald coverage is ≥ 0.955.
- (b) Pooled coverage lies in [0.94, 0.97].
- (c) No coefficient is significantly below 0.955: exact binomial, p < 0.05/11 and k_j/R < 0.955.

**H2** (I8, runs with λ̂ = 0):
- (a) The upper ends of both the naive Clopper-Pearson CI and the run-clustered 95% CI are ≥ 0.95.
- (b) No coefficient is significantly below 0.95 (as H1(c)).

**H3** (per configuration):
- The exact (1 − 0.05/3) χ² CI of the s.d. of the released entries contains 1.
- |z of the mean| ≤ 2.394.
- All slots: |s.d. − 1| ≤ 0.003 and |mean| ≤ 0.003.

**H4:**
- (a) KS p ≥ 0.01 for λ.
- (b) Bonferroni KS p ≥ 0.01 for θ.
- (c) (I2, I8) The 95% CI of encrypted minus plaintext pooled Wald coverage contains 0.
- (d) Both replays within |replay − run| ≤ 1e-10 + 1e-9|run|, with no gate-decision or Ψ disagreement.
- (e) Zero gate refusals.
- (f) n_rel = 1.

**Not hypotheses** (reported descriptively): the I2 bias-aware coverage (ridge on, open), the working-model interval,
the fraction of finite intervals, the Ψ = Π_O fraction, wall times, and σ∘ against σ2·√(1−f1) (deterministic, about
2e-4 apart).

## Commands

```
experiments/encrypted_1r/launch.sh        # lanes A and B, then summarize; refuses a dirty tree
```

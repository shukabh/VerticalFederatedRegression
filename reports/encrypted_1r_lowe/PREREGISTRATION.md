# Pre-registration: encrypted validation of the one-release schedule at low ε (extension)

Written 2026-12-15, **before any counted run**, and committed with the script that implements it
(`experiments/encrypted_1r_lowe/encrypted_1r_lowe.py`) and the launcher (`experiments/encrypted_1r_lowe/launch.sh`).

This is a NEW study that extends the closed, pre-registered study `reports/encrypted_1r/` (I2, I8, P1; 380 runs;
H1-H4 passed) to setting I at ε = 0.5 and ε = 1, so that the coverage figure has encrypted points there too. The
closed study's `PREREGISTRATION.md`, raw files and `results.json` are not modified; nothing of this study is written
into `reports/encrypted_1r/`.

**Pre-launch amendments (2026-12-15, after the independent pre-launch review, before any counted run; approved by
the user).**
- **A1. H1(b) is "pooled Wald coverage ≥ 0.94"**, with no upper bound (the closed study's band was [0.94, 0.97]).
  Reason: ridge-on Wald coverage is conservative in the plaintext estimator itself (the bootstrap is centred at the
  noisy release). The plaintext expectation at this design is ≈ 0.960 at both ε (the reviewer's scratch estimate:
  I05 0.9601, I1 0.9604), so P(pooled > 0.97 | correct implementation) ≈ 2% per configuration: the upper end of the
  band tests a property of the plaintext estimator, not of the encryption. Agreement of the encrypted runs with the
  plaintext comparator is tested by H4(c), unchanged. The closed band [0.94, 0.97] is reported as a **descriptive
  line only** (`results.json: descriptive_closed_H1b_band`), so these results can be read on the same terms as I2.
  Implemented in the driver's `verdicts` wrapper, which recomputes only this key (`H1b_pooled_not_below_094`).
- **A2. SEED = 20261216** (the draft's 20261215 was already onerelease_stats' NEW_BASE_SEED), and a stricter seed
  check (Seeds below).
- **A3. H2 is marked not applicable** in the roll-up (`results.json: overall.H2 = {applicable: false}`), instead of
  the generic roll-up's "passed: false, criteria: 0".

**Code version.** The code version is the commit HEAD at launch. `launch.sh` appends `date HEAD` to
`experiments/_work/encrypted_1r_lowe/launch_head.txt`; every record carries `git_head` and `git_dirty`, and the
README of the results will state the launch commit. From that commit on:

- no run is added, dropped, re-run or re-weighted because of what it shows;
- the acceptance rules are not changed;
- every result is reported, pass or fail;
- a refusal is a result (it is counted, never re-run).

**Crashes** (the closed study's rule, same code). A run whose `protocol.run` raises (a crash or a timeout) leaves no
record. Each such crash is appended to `raw/crashes_{cfg}.jsonl` with k, the error, the git head and the time. The
same k is re-run with the same seeds, at most 2 times. If all 3 attempts crash, a record `crashed = true` is written
for that k. It counts as a run whose release did not reach R: it is excluded from coverage, noise and replay and
reported. The chain then continues.

**Order.** One configuration that stops does not stop the other: `launch.sh` runs each configuration whatever the
previous one's exit status (each lane's subshell runs with `set +e`).

**Provenance** (the closed study's guards, same code):
- Counted runs refuse to start unless the tree is clean (no uncommitted tracked change), this file is tracked, and
  `--reps` is at most the count below.
- A resume refuses if any earlier record has another git head or a dirty tree.
- `summarize` refuses if:
  - the runs span more than one git head, or any run was made dirty, or the run indices are not 0..159;
  - the comparator files differ from the runs' head, or were made dirty;
  - the comparator files hold other than 10,000 replicates, or other seed entropies than below.
- `launch.sh` refuses a dirty tree, an untracked pre-registration, a second launch (flock on
  `experiments/_work/encrypted_1r_lowe/.launch.lock`), and seed streams that overlap (`encrypted_1r_lowe.py seeds`).
- Every command of the driver re-checks seed disjointness, and `run`/`plain` refuse if κ by the paper's rule differs
  from the fixed table.

## What is tested

Identical to the closed study (`reports/encrypted_1r/PREREGISTRATION.md`, "What is tested"): the full two-process
protocol with `Agreement.releases = 'one'`; O makes ONE release of every O-dependent entry (triu B, C, c_R, c_O, y'y;
joint design), re-randomized under R's public key with η at σ∘ carrying the whole ρ_run; R applies the stage-1 rule
with σ1 = σ2 = σ∘, the gate, the solve and the inference (parametric bootstrap, Bboot = 2,000 antithetic pairs, λ
treated as fixed) to that release. Single-key CKKS. One protocol run at a time (two processes, 1 OpenMP thread each).

**Generator.** These runs use the exact sampler with the ChaCha20 block-counter fix (`implementation/DEVIATIONS.md`
A31, 2026-12-15): the counter starts at 0 with a random 12-byte nonce and the stream is rekeyed before 2^32 blocks.
The closed study ran before this fix (one counter-overflow crash of O in its 380 runs). The fix changes no
distribution.

**What is guaranteed** (Appendix E, §S11): the gate never refuses (Lemma S11a(b)). With the ridge on, the Wald
interval has only Theorem S11c (vacuous at the operating point, plus first-order asymptotics); the bias-aware
interval is open (simulation evidence only). Both configurations below are ridge-on, so H1 is an EMPIRICAL check, as
it was for I2.

## Design (identical to encrypted_1r / encrypted_v2)

- **Data.** Fixed design X of `synthetic(16384, 12000, 11000, 10000, seed=11)` (`encrypted_v2.dataset()`): n = 10,000
  matched records, p = 11; O's register 12,000 rows padded to 16,384; R's cohort 11,000; B_R = 5.591, B_O = 6.242,
  B_y = 2.888.
- **Privacy parameters.** δ_run = 1e-9. **κ by the paper's rule** (`Agreement(kappa='auto')`: κ = max(κ_min,
  κ_run, κ_L), derived by Calibrate), not the fixed table. The driver checks that the rule and the table
  (`cs.kappa_for`) agree and refuses otherwise; both give **κ = 40** at ε = 0.5 and 1. κ is not in the per-run
  record (the closed run loop fixes its fields); it is re-derived by Calibrate (deterministic in the agreement) and
  recorded with log2 Ω_f in `results.json` (`calibration`), and every run records the log2 Ω_f Calibrate gave it,
  which `calibration.log2_Omega_f_runs` lists against the re-derived value.
- **Fresh outcomes.** Each run draws y_i = clip(μ_i + 0.7071 e_i, ±B_y).
- **Targets.** θ_λ = (G + λ̂Ψ̂)^{-1} c (the run's own λ̂, Ψ̂ and data); β* = G^{-1} Z'E[ỹ | X], as before.

## Configurations, counts and regimes

Regimes come from `encrypted_1r_lowe.py design` (a plaintext check with 200 one-release draws per configuration;
it inspects only the regime, not coverage):

| cfg | setting | ε | κ (rule = table) | log2 Ω_f | σ∘ (σ2·√(1−f1) of the simulations) | regime in the design check | encrypted runs |
|---|---|---|---|---|---|---|---|
| I05 | I | 0.5 | 40 | 61.375 | 969.29 (969.36) | ridge on in 100% (Ψ = Π_O in 0%), L̂ > 0 in 0%, gate ≥ 3.6, no refusal | **160** |
| I1 | I | 1 | 40 | 62.3125 | 498.06 (498.11) | ridge on in 100% (Ψ = Π_O in 0%), L̂ > 0 in 99.5%, gate ≥ 3.6, no refusal | **160** |

**320 counted encrypted runs.**

Consequences of the regime:
- The ridge is on in essentially every run, so **H2 (bias-aware, ridge off) does not apply** to either
  configuration (`verdicts()` evaluates H2 only for I8). The bias-aware interval is reported **descriptively**
  (open in theory), as for I2, with the working-model interval.
- At ε = 0.5, L̂ = 0 in every design draw, so the bias-aware interval is infinite (finite fraction ≈ 0) and its
  descriptive coverage is trivially 1. This is reported as is. (Infinite half-widths are stored as the string
  `'inf'` by `ev.jsonable`; the driver's `load_runs` decodes them back to floats before the closed study's
  `summarize_cfg` runs. Nothing else in the analysis differs.)

**Plaintext comparator.** 10,000 replicates per configuration (`encrypted_1r_lowe.py plain`), as in the closed study:
fresh outcomes from a separate seed stream; one release at the encrypted runs' calibrated σ∘ (`dp.calibrate` with
`releases='one'`, κ by the rule); the rule on that release (`scommon.stage1_vec`) and `solve.stage2_infer`.

**Order.** I05 k = 0..159, then I1 k = 0..159, in one sequential chain (lane A). Lane B runs the comparators. Then
`summarize`. All of this is in `launch.sh`.

**Seeds** (`SEED = 20261216`, ID = {I05: 21, I1: 22}):

| what | seed |
|---|---|
| outcome noise of run k | `SeedSequence([SEED, ID, 0, k])` |
| R's bootstrap of run k | `10**6·ID + k` (21,000,000-21,000,159 and 22,000,000-22,000,159) |
| plaintext replicate r: outcomes | `[SEED, ID, 1, r]` |
| plaintext replicates: release noise | `[SEED, ID, 1, 10**6]` |
| plaintext replicate r: bootstrap | `[SEED, ID, 2, r]` |
| smoke runs (not counted) | outcomes `[SEED, ID, 9, k]`, bootstrap `10**6·ID + 500000 + k` |
| design check (not counted) | `[SEED, ID, 7]` |

Disjointness (`encrypted_1r_lowe.py seeds`, run by every command and by `launch.sh`, which refuse on any overlap):
- Entropies are compared in canonical form, with trailing zeros stripped (numpy's SeedSequence treats [a, b, c] and
  [a, b, c, 0] as the same entropy); an integer seed n is the entropy [n].
- The canonical sets of I05 and I1 (counted, smoke, comparator, design and bootstrap seeds) do not meet each other,
  nor any stream of encrypted_v2 (SEED 20261213, IDs 1-3) or encrypted_1r (SEED 20261214, IDs 11-13), enumerated at
  maximal counts.
- No entropy of ours starts with a base seed of the onerelease_stats / v2_stats families (20261215, 20261299,
  20261213), whose every entropy is [BASE, ...] (read from `common1.py` and `common2.py`).
- 20261216 appears as a seed literal nowhere else under `experiments/` or `implementation/` (the check scans them).
- Integer bootstrap seeds: ours are 21,000,000-22,500,001. Elsewhere: encrypted_v2 below 4·10^6, encrypted_1r in
  [11·10^6, 14·10^6), other harnesses below 10^5 (500/900/1000 + k, encrypted_more 9000 + 1000·part + k,
  run_large ≈ 5·10^4).

The protocol's own randomness (keys, encryption errors, η, the OPRF key, the shuffle) comes from the OS CSPRNG. (As in
the closed study, a smoke comparator reuses the first replicates of the counted comparator streams; smoke files are
never counted.)

**Smoke tests (not counted).** Before this pre-registration, 2 runs each of I05 and I1 were made with `--smoke`
(seed stream 9, written only to `experiments/_work/encrypted_1r_lowe/`; repeated after the amendments with SEED
20261216), 23-25 s per run at load ≈ 2, 30
plaintext replicates each, and `summarize --smoke`. Their only use was to check the mechanics: every field was
present, both replay paths reproduced λ, θ and the Wald half-widths to ≤ 1.2e-5 of the tolerance, with no gate,
refusal or Ψ-kind disagreement; no gate refused; n_rel = 1; κ = 40 and log2 Ω_f as above in every run; ridge on in
every run; nothing was written outside the smoke directory. With 2 runs the verdicts are undefined and were not
considered.

## Hypotheses (copied from the closed study, restricted to I05 and I1)

- **H1 (Wald coverage, empirical; I05 and I1).** The Wald interval for θ_λ covers at its nominal per-coefficient level
  1 − α_CI = 0.955. Ridge on: an empirical check only, since S11c's bound is vacuous here.
- **H2.** Not applicable (no ridge-off runs expected; see above); the roll-up records `H2: {applicable: false}`
  (A3). If some runs have λ̂ = 0, their bias-aware coverage is reported descriptively, with no verdict.
- **H3 (noise law).** The decrypted noise of the one release, standardized by σ∘, has mean 0 and s.d. 1, on the 63
  released O-dependent entries (51 of G, 11 of c, y'y) and on all other slots of the decrypted release.
- **H4 (agreement and replay).**
  - (a, b) The encrypted runs and the plaintext replicates have the same distribution of λ and of each coefficient.
  - (c) The same Wald coverage.
  - (d) Every run's release, rebuilt from its recorded noise, reproduces the run's λ, θ, gate decision and Wald
    half-widths through R's functions with the run's seed; through the independent plaintext one-release estimator
    `common2.ssp1_estimate`, it reproduces λ, Ψ and θ.
  - (e) No gate refusal.
  - (f) n_rel = 1 in every run.

## Analysis

`encrypted_1r_lowe.py summarize` writes `reports/encrypted_1r_lowe/results.json` with the closed study's
`summarize_cfg` and `verdicts` (same code): coverage over runs whose release reached R (per coefficient
Clopper-Pearson and exact binomial test against the target; pooled run-clustered s.e. (primary) and naive
Clopper-Pearson); noise (exact χ² CI of the s.d., z test of the mean); two-sample KS tests for λ and θ (Bonferroni
over 11); every figure with its Monte Carlo s.e. It adds `calibration` (κ by rule and table, n_rel, σ∘, log2 Ω_f of
Calibrate and of the runs) and `seeds`.

## Power and sizing

The exact decision rule of H1(a) (fails when ĉ + 1.96·ŝe_clustered(ĉ) < 0.955), simulated by
`experiments/encrypted_1r/power.py` (beta-binomial run fractions, 20,000 repetitions):

| true coverage | 0.955 | 0.945 | 0.940 | 0.935 | 0.930 |
|---|---|---|---|---|---|
| P(H1(a) fails), **160 runs**, deff 1.3 | 0.016 | 0.34 | 0.65 | **0.88** | 0.97 |
| same, deff 1.0 | 0.018 | 0.44 | 0.77 | 0.94 | 0.99 |
| for reference: 140 runs, deff 1.3 | 0.016 | 0.30 | 0.59 | 0.83 | 0.95 |

160 runs per configuration is the smallest of the counts considered with power ≥ 0.85 against 0.935 at the
conservative design effect 1.3 (observed in the closed study: 1.14 for I2, 1.04 for I8), and it keeps the closed
study's count for I2/I8. H4(c): comparator s.e. ≈ 0.0007, so the difference has s.e. ≈ 0.0057. Noise: 63 × 160 =
10,080 released values per configuration (χ² CI of the s.d. about ±0.017); all slots ≈ 2.6 M values (the 0.003 band
is about 4.8 s.e. for the mean and 6.8 s.e. for the s.d.).

**Known risk, stated in the draft (resolved by A1).** The closed H1(b) required pooled coverage ≤ 0.97. Ridge-on Wald coverage is
conservative (the bootstrap is centred at the noisy release): I2 gave 0.9676 encrypted, and the plaintext synthetic
cells of `reports/onerelease_stats` gave 0.9565-0.9638 with the ridge on. If coverage at ε ≤ 1 exceeds 0.97, H1(b)
would fail for a reason unrelated to the encryption. A1 drops the upper end from the verdict and keeps it as a
descriptive line.

**Compute.** Smoke: 23-24 s per run (the circuit does not depend on ε). Encrypted chain: 320 runs × 24-28 s ≈
2.1-2.5 h, up to about 3.5 h on a loaded machine. Comparator: 2 × 10,000 replicates, ≈ 20 min on a second core.
`summarize`: a few minutes. Total ≈ 2.5-3.5 h wall on two cores. Memory < 1.3 GB per process.

## Acceptance (applied mechanically by `verdicts()`, the closed study's code)

A hypothesis **passes** if every criterion holds in every configuration it applies to (`rollup`).

**H1** (I05, I1):
- (a) The upper end of the run-clustered 95% CI of pooled Wald coverage is ≥ 0.955.
- (b) Pooled coverage is ≥ 0.94 (amended before launch, A1). Descriptive only: whether it lies in the closed
  study's band [0.94, 0.97].
- (c) No coefficient is significantly below 0.955: exact binomial, p < 0.05/11 and k_j/R < 0.955.

**H2:** not evaluated (ridge on); `overall.H2 = {applicable: false}`.

**H3** (per configuration):
- The exact (1 − 0.05/3) χ² CI of the s.d. of the released entries contains 1.
- |z of the mean| ≤ 2.394.
- All slots: |s.d. − 1| ≤ 0.003 and |mean| ≤ 0.003.

**H4:**
- (a) KS p ≥ 0.01 for λ.
- (b) Bonferroni KS p ≥ 0.01 for θ.
- (c) The 95% CI of encrypted minus plaintext pooled Wald coverage contains 0.
- (d) Both replays within |replay − run| ≤ 1e-10 + 1e-9|run|, with no gate-decision or Ψ disagreement.
- (e) Zero gate refusals.
- (f) n_rel = 1.

**Not hypotheses** (reported descriptively): the bias-aware coverage (ridge on, open; infinite at ε = 0.5), the
working-model interval, the fraction of finite intervals, the Ψ = Π_O fraction, wall times, κ and log2 Ω_f, and σ∘
against σ2·√(1−f1).

## Commands

```
experiments/encrypted_1r_lowe/launch.sh        # seed check, lanes A and B, then summarize; refuses a dirty tree
```

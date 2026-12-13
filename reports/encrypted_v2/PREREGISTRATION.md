# Pre-registration: encrypted coverage replication with the single-key implementation

Written 2026-12-13, **before any counted run**, and committed on its own (together with the script that implements
it, `experiments/encrypted_v2/encrypted_v2.py`). The commit hash is recorded in `README.md`. After this commit no
run will be added, dropped, re-run or re-weighted because of what it shows, the acceptance rules below will not be
changed, and every result is reported whether it passes or fails.

## Why

A referee noted that the earlier encrypted coverage evidence deviated from its plan: "about 50 runs per
configuration" became 100 after a look at the first 22-26 runs, and a replication (I2r) followed a low draw
(I2: 1037/1100 = 0.943; `reports/v31_more/README.md`, #31). Those 450 runs, the 78 large runs and the protein
end-to-end runs were also made with the earlier two-party threshold key; the implementation now uses a single
CKKS key held by R (`implementation/DEVIATIONS.md` A27, A28). This is a fresh, fixed-size replication with the
single-key implementation. Model: honest-but-curious.

## Implementation under test

The full two-process protocol of `implementation/vfr/protocol.py` (OPRF, labeled PSI, single-key CKKS upload under
R's key, aggregation by O, two releases each re-randomized under R's public key with exact discrete-Gaussian
noise eta added by O, R's decryption, R's solve with the parametric bootstrap, Bboot = 2,000 antithetic pairs),
at the commit of this pre-registration (native module built from `implementation/native/vfr_native.cpp` at that
commit). One protocol run at a time (two processes, 1 OpenMP thread each).

## Design: fixed design, fresh outcomes

* Features, identities, register and cohort: the synthetic dataset of all earlier encrypted checks
  (`vfr/data.py` `synthetic(16384, 12000, 11000, 10000, seed=11)`, reproduced draw for draw): n = 10,000 matched
  records (p = 11 with the intercept; R holds 4 features, O 6 and y), O's register 12,000 rows padded to 16,384,
  R's cohort 11,000; bounds B_R = 5.591, B_O = 6.242, B_y = 2.888 (simulation population, 99.5% quantiles);
  delta_run = 1e-9; kappa = 40 (eps <= 2) and 48 (eps = 8).
* Each run draws **fresh outcome noise** for O's rows: y_i = clip(mu_i + 0.7071 e_i, -B_y, B_y) with mu_i the
  noise-free mean of the population model and e_i ~ N(0, 1) from the run's own seed. The design X (hence G) is
  fixed, the cross-products c and y'y change from run to run.
* Targets:
  * **theta_lambda** = (G + lambda Psi)^{-1} c of the run's own data and the run's stage-1 (lambda, Psi): target of
    the Wald interval;
  * **beta\*** = G^{-1} Z' E[y~ | X], the projection coefficient of the clipped outcome given the design, computed
    exactly (closed form of E[clip(m + s e)] for Gaussian e). It is the same in every run: target of the bias-aware
    interval reported as guaranteed (`half_beta_guaranteed`, sigma_bar^2 = B_y^2, no model). beta\* =
    (0.0010, 0.4481, -0.2690, 0.1834, 0.0901, 0.3570, -0.2235, 0.1338, 0.0460, -0.0899, 0.2715).

## Configurations and number of runs

| cfg | setting (vfr/dp.py SETTINGS) | eps | regime (plaintext design check, 100 releases) | intervals | encrypted runs |
|---|---|---|---|---|---|
| I2 | I | 2 | ridge on in 100%, L_hat > 0 in 100%, bias-aware interval finite in 100% | yes | **200** |
| I8 | I | 8 | ridge off (lambda = 0) in 100%, bias-aware interval finite in 100% | yes | **200** |
| P1 | P | 1 | ridge on in 100% | no (setting P reports none) | **100** |

**500 counted encrypted runs.** Plaintext comparator: **10,000** plaintext replicates per configuration of the same
design and mechanism (fresh outcomes from a separate seed stream, the same calibrated sigma_1, sigma_2, the
implementation's stage-1 rule and `solve.stage2_infer`), `encrypted_v2.py plain`.

Sizing. A pilot of **2 encrypted runs of I2 (not counted)**, made with this script before this document was written,
took 27.3 s and 27.1 s per run (wall, one run at a time, about one core). Only the wall time and the presence of
every recorded field were looked at; no statistic of the pilot was computed or inspected. 500 runs x 27.2 s is
about 3.8 h on one core; the plaintext comparator (about 25 min) runs alongside on the second core. The pilot
records are kept in `raw/pilot_I2.jsonl`, marked `pilot: true`, and excluded from every analysis.

Order: I2 runs k = 0..199, then I8 k = 0..199, then P1 k = 0..99, in one sequential chain.

Seeds. Outcome noise of encrypted run k of configuration c: `SeedSequence([20261213, ID[c], 0, k])`, ID = {I2: 1,
I8: 2, P1: 3}; R's solve (bootstrap) seed `10**6 * ID[c] + k`; plaintext replicate r: outcomes
`SeedSequence([20261213, ID[c], 1, r])`, release noise `SeedSequence([20261213, ID[c], 1, 10**6])`, bootstrap
`[20261213, ID[c], 2, r]`. The protocol's own randomness (R's key, encryption errors, (u, e0, e1), eta, the OPRF key,
the shuffle) comes from the OS CSPRNG and is not seeded.

Crashes. A run that raises an exception (no result recorded) is re-run with the same k and seeds; this is logged.
A release refused by the protocol (gate, deadline, sampler budget) is a result: it is counted and reported, never
re-run. Runs are not inspected while the chain is in progress (the progress line prints only the wall time).

## Hypotheses

* **H1 (Wald coverage).** The Wald interval for theta_lambda covers at its nominal per-coefficient level
  1 - alpha_CI = 0.955 (alpha = 0.05, alpha_L = alpha_U = 0.0025) in I2 and I8.
* **H2 (bias-aware coverage).** The bias-aware interval reported as guaranteed covers beta\* at least at
  1 - alpha = 0.95 per coefficient in I2 (ridge on, bias bound active) and I8 (ridge off). It is a one-sided
  guarantee (conservative by design), so only coverage *below* 0.95 is evidence against it.
* **H3 (noise).** The decrypted released noise, standardized by the calibrated slot s.d. sigma_s, has mean 0 and
  s.d. 1: on the released entries (stage 1: the 51 O-dependent entries of G; stage 2: those 51, the 11 of c and
  y'y) and on all other slots of each decrypted release.
* **H4 (agreement with the plaintext simulation).** The encrypted runs and the plaintext replicates of the same
  design have the same distribution of lambda and of each estimated coefficient, the same Wald coverage and the same
  refusal rate; and every run's decrypted releases, rebuilt from its recorded noise and fed to the plaintext solver
  with the run's seed, reproduce its lambda, estimate and half-widths.

## Analysis (implemented in `encrypted_v2.py summarize`, writes `results.json`)

Coverage is computed over the non-refused runs; each run contributes 11 coefficient intervals.
* Per coefficient: covered in k_j of R runs, runs independent, so k_j ~ Binomial(R, pi_j): Clopper-Pearson exact 95%
  CIs, exact two-sided binomial test against the target, Monte Carlo s.e. sqrt(p(1-p)/R).
* Pooled over coefficients: coverage = covered / (11 R). The 11 indicators of one run share its noise, so the
  primary pooled CI is run-clustered: s.e. = s.d.(per-run covered fraction) / sqrt(R), 95% CI +- 1.96 s.e. The naive
  pooled Clopper-Pearson CI is reported alongside.
* Noise: entries standardized by sigma_s are i.i.d. N(0, 1) under H3 (the slot noise is the canonical embedding of an
  exact discrete Gaussian with log2 sigma_c about 60), so the s.d. (mean known to be 0) has an exact chi-square CI
  and the mean a z test; all-slot statistics are pooled over runs with s.e. 1/sqrt(n) (mean) and sd/sqrt(2n) (s.d.).
* Distributions: two-sample Kolmogorov-Smirnov tests, encrypted vs plaintext replicates, for lambda and for each
  coefficient (Bonferroni over the 11).
* Every coverage, mean, s.d. and difference is reported with its Monte Carlo standard error.

## Acceptance (fixed now; applied mechanically by `verdicts()` in the script)

A hypothesis **passes** if every criterion below holds in every configuration it applies to.

* **H1** (I2, I8): (a) the upper end of the run-clustered 95% CI of pooled Wald coverage is >= 0.955; (b) pooled
  coverage lies in [0.94, 0.97]; (c) no coefficient is significantly below 0.955 (exact binomial two-sided
  p < 0.05/11 with k_j/R < 0.955).
* **H2** (I2, I8): (a) the upper ends of both the naive pooled Clopper-Pearson 95% CI and the run-clustered 95% CI of
  pooled guaranteed bias-aware coverage of beta\* are >= 0.95; (b) no coefficient is significantly below 0.95
  (exact binomial two-sided p < 0.05/11 with k_j/R < 0.95).
* **H3.** Primary, pooled over all 500 runs, per release (stage 1, stage 2 with y'y): the exact 97.5% chi-square CI of
  the s.d. contains 1 and |s.d. - 1| <= 0.02. Per configuration and release (Bonferroni over 3 x 2): the exact
  (1 - 0.05/6) CI of the s.d. contains 1, and |z of the mean| <= 2.638; all-slot noise per configuration and release:
  |s.d. - 1| <= 0.003 and |mean| <= 0.003 (more than 5 Monte Carlo s.e. at the expected 1.6-3.2 million values) [wording corrected in Amendment 2].
* **H4** (all configurations): (a) KS p >= 0.01 for lambda; (b) Bonferroni-adjusted KS p (11 x min p) >= 0.01 for the
  coefficients; (c) (I2, I8) the 95% CI of encrypted minus plaintext pooled Wald coverage (run-clustered s.e. of
  both, combined) contains 0; (d) the reproduction error of lambda, theta and the half-widths is <= 1e-9 (relative);
  (e) no refusal excess: either no encrypted run is refused or the lower end of the Clopper-Pearson CI of the
  encrypted refusal rate is <= the plaintext rate.

Not hypotheses (reported descriptively): the bias-aware interval under the working model (`half_beta_model`), the
coverage among runs with finite intervals, the fraction of finite intervals, wall times.

## Also planned (descriptive, not hypothesis tests; fixed now)

1. **Protein end-to-end runs** (Section 7.6 of the PoPETs draft cites five per configuration from the threshold-key
   implementation, `implementation/bench/results/utility_real_protein*.json`): rerun with the single key exactly as
   before, `implementation/bench/utility_runs.py real --dataset protein --eps 1 4 --reps 5` for preprocessing
   zscore, winsor2 and blocknorm (6 configurations, 30 runs; previous evaluation setting, delta 1e-9, kappa 40, data
   seed 0, solve seeds 1000 + k), one run at a time, output to `reports/encrypted_v2/`; compared with the old files.
2. **Whole-error measurement** (Section 5.2 cites "24 releases (threshold-key runs) 7.8-8.7 bits below the bound";
   no script for it is in the repository): 12 in-process runs with fresh single keys (`tests/helpers.py` Pipeline,
   the parties' own native and aggregate code, noise off), n_bar_O in {4096, 16384} x {synthetic population, data at
   the clipping bounds} x 3, both releases: ||v - f_s(D)||_2 with the centre f_s(D) of Definition def:centre
   computed exactly in integer arithmetic, against B_tot; also before re-randomization, and the deterministic part
   ||f_s(D) - Ecd_{Omega_f}(z_s(D))||_2.

## Amendment 1 (2026-12-13, before any result was seen)

At the coordinator's request (the user asked that every experiment script be checked for correctness before the
experiments run), the counted chain was **stopped for a pre-launch code review** after 54 completed I2 runs
(about 16:45 UTC). Those 54 runs were never summarised or inspected: only the progress lines (run index and wall
time) were seen. Their raw file and the plaintext comparator files made alongside (whose only output looked at was
the run time) were moved unread out of the report to `experiments/_work/encrypted_v2/stopped_20261213/` (not
committed) and are excluded from every analysis. The descriptive whole-error measurement was stopped as well; its
partial output was moved the same way. (One code check of that measurement script, a single uncounted run at
n_bar_O = 4096 with seed 9900, printed its own two release errors; it is not part of the planned 12 runs.)

After the review the replication will be **restarted from scratch with the same plan, counts, order, seeds and
acceptance rules** (outcome and solve seeds are deterministic, so the restarted runs reuse exactly the seeds above;
the protocol's CSPRNG randomness is fresh). Any change the review requires to the scripts will be listed here, dated,
before the restart.

## Amendment 2 (2026-12-13, after an independent code review, before the restart; no counted result has been seen)

Changes to the scripts and to the procedure, all made before the restart:

1. **Refusals by O are recorded, not re-run.** A release refused by O (deadline overrun or sampler budget) makes R
   return no statistics; the earlier script would have crashed on it, and the crash rule would have re-run the run,
   contrary to the rule that a refusal is a result. Now such a run is written with `refused = true`,
   `release_refused = true`, the reason, and no statistics. It counts as refused in H4(e) (together with runs whose
   release the gate refused) and is excluded from the noise (H3), lambda, theta and reproduction analyses, which need
   the releases; coverage is over non-refused runs as before. The number of such runs and their reasons are reported.
   The same fix is made in `implementation/bench/utility_runs.py` (protein reruns), which now also writes every
   finished run to a jsonl file at once and the JSON after every configuration.
2. **Protein reruns one at a time:** the command line is `utility_runs.py real ... --workers 1` (the script's default
   is 2).
3. **H4(d) tolerance** is absolute plus relative: a run is reproduced if |replay - run| <= 1e-10 + 1e-9 |run| for
   lambda, every coefficient and every half-width (a purely relative tolerance fails spuriously for coefficients near
   0). In addition the replay's gate decision (refused or not) must equal the run's in every run; disagreements are
   counted and reported and fail H4(d).
4. **Integrity checks in `summarize`** (it stops with an error instead of reporting): a missing comparator file or one
   with other than 10,000 replicates; other than 200 / 200 / 100 runs, run indices other than 0..N-1, duplicates or
   gaps; more than one git head across all counted runs; any run whose calibrated sigma_1, sigma_2 differ from the
   comparator's by more than 1e-9 (relative). Each run also records `git status --porcelain` (tracked files) next to its
   git head.
5. **Truncated records.** If a run is killed while its record is being written, the unparsable last line of the jsonl
   file is dropped when the chain resumes and that run k is made again with the same seeds (it produced no result).
   An unparsable line anywhere else stops the script.
6. **Overall verdict per hypothesis** (`results.json` key `overall`): H1, H2, H3, H4 each pass if and only if every
   criterion of that hypothesis passes in every configuration it applies to (for H3 including the pooled criteria),
   as the acceptance section states; failed criteria are listed.
7. **Wording.** A_exact (R's block A equals the truth in both releases) is a check of the PSI and matching, not of the
   releases. In the acceptance section, the all-slot band of 0.003 is about 5.4 Monte Carlo s.e. per configuration and
   release for I2 and I8 (200 runs, ~3.2 million values) but **3.8 s.e. for P1** (100 runs, ~1.6 million values), not
   "more than 5" there. The band itself is unchanged.
8. **Launch script.** The run order and thread limits are enforced by the committed
   `experiments/encrypted_v2/launch.sh` (OMP/OpenBLAS/MKL threads 1 for every process; lane A the encrypted chain
   I2 -> I8 -> P1, lane B the comparator, then the whole-error measurement, then the protein reruns; summarize after
   both; it refuses to start with uncommitted tracked changes).
9. **Whole-error measurement** (descriptive): it uses the Agreement defaults (previous setting, eps 1, n_R^max 600 and
   3,000), not the replication's settings (B_tot does not depend on eps or the statistical setting), and its
   "bounds" data (rows at their clipping norms, nonnegative coordinates, y = +B_y) is large but not literally the
   worst case; both are stated in its output.

Unchanged: hypotheses, configurations, counts, order, seeds, analysis and acceptance thresholds.

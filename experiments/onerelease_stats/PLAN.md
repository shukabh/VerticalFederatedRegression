# One-release plaintext evidence: plan (for review before the long run)

**Amended 2026-12-14 after the independent review, before any counted run: see Amendment A1 at the end. Where A1
and the text above it differ, A1 governs. Superseded statements are marked [A1].**

Purpose: the plaintext evidence for a standalone paper on the **one-release** protocol. The paper does not mention
the two-stage protocol. Everything is a plaintext simulation of the released output: Gaussian noise at the calibrated
s.d., as in `reports/v2_stats`. Nothing here runs the encrypted protocol.

## The estimator (unchanged, `experiments/v2_stats/common2.py`)

* **One release** of the O-dependent statistics (A exact) at σ∘ = σ2·√(1−f1) with joint y'y, or
  σ2·√((1−f1−f_y)/(1−f_y)) with separate y'y (σ_yy unchanged). This is `common2.ssp1_sigmas`, and σ2 and σ_yy come
  from the implementation's Calibrate.
* The **ridge rule** of setting I or P (`vfr/dp.py` SETTINGS via `common2.setting`) is applied to that release with
  σ1 = σ2 = σ∘ (`cs.stage1_vec`), so γ∘ = 2ϑ*σ∘√p + r1·σ∘.
* The **gate and the solve** use the same release.
* `common1.release_1r` + `rule_1r` draw the release once and apply both rules to it. They reproduce
  `common2.ssp1_estimate` draw for draw (`check_vs_ssp1`: max difference 0.0).
* **Inference** (`common1.infer_1r`): `solve.stage2_infer` on the one release, with 2,000 antithetic pairs and
  truncation. The parametric bootstrap runs at σ∘ (and the release's σ_yy) around the released statistics. λ̂, Ψ̂ and
  L̂, all read off the same release, are held **fixed**. With one release there is no other place to take them from,
  so this is what an implementation computes. The α split is the same as the two-stage setting I: α_CI = 0.045, target
  0.955 per coefficient. Rule P has no intervals, so it gets a diagnostic Wald interval at the same α_CI
  (`common2.p_diag`). P's bias-aware interval is not reported, because its L̂ is only a 25% bound.
* **Full-record SSP, one release** (`common1.fullrecord_1r`, new arm): every entry of triu G is noised except n,
  A included. It uses the whole-record replace-one sensitivities of `experiments/baselines/sens_full.py` and the
  accountant of `bcommon.cal_full`, then puts the whole budget on one release exactly as `ssp1_sigmas` does. The rule
  radius is the exact-mode quantile of the full noise matrix, read only from `reports/baselines/r1_full_quantiles.json`
  (all needed keys exist). Note: under block normalization the stage-2 full-record sensitivity equals the protocol's
  when B_y is large enough (`reports/baselines_v2`; only Δ_G differs). [A1] So σ∘ is **about** equal, not equal:
  within 2% on the smoke datasets (wine 45.12 vs 45.83, gas 47.87 vs 48.34), and 7.5% larger on the synthetic
  population, which is not block-normalized. Both values are stored per cell (`sigma_o`, `sigma_full_o`). The other
  differences are the noise on A and the larger radius.
* [A1] Calibration slack: σ∘ rescales the two-stage Calibrate output, whose slack γ counts n_rel = 2 or 3 releases. A
  one-release Calibrate would count 1 or 2. The difference is of order 2^-50 in δ and immaterial.

## Tasks, cells, replicates, seeds

| task | script | cells | replicates | seeds |
|---|---|---|---|---|
| S: synthetic coverage and accuracy | `synthetic_1r.py` | n ∈ {1k,2k,3k,5k} × 5 ε (1,000 cohorts); n ∈ {10k,20k,50k} × 5 ε (500 cohorts); δ = 1e-9; inference for both rules at **every** n | 35 cells; 55,000 inferences | cohorts `[BASE,2,n]`, release `[BASE,4,n,k]`, FM `[BASE,5,n,k]`, AdaSSP `[BASE,6,n,k]` (the tags of `v2_stats/synthetic.py`); full-record `[BASE,8,n,k]`; inference `[BASE,21,n,k,rule]` |
| R: real-data coverage | `real_coverage_1r.py` | 29 datasets × 5 ε, δ = 1e-9, rules I and P on the same release | 400 cohorts per cell (100 on gas); 290 Wald cells | cohorts: the data stream of `v2_stats/real_coverage.py` (`SeedSequence([BASE,1,idx,k]).spawn(3)[0]`), so the cohorts are **the same** as the two-stage run [A1: only under the v2 base of the code check; the counted run draws new cohorts]; noise and inference `SeedSequence([BASE,31,idx,k]).spawn(3)` |
| B: accuracy baselines | `baselines_1r.py` | 29 datasets × 10 folds × 5 ε, δ = 1e-6 | 50 draws per fold | as `v2_stats/baselines_real.py` (`[BASE,9,idx,f,e]+[2]` SSP1, `+[3]` FM, `+[4]` AdaSSP); `+[5]` full-record |
| Fig | `figures_1r.py` | cohort figure (task 4; all n, not only 1k–5k) and real-coverage figure | | |

[A1] BASE = 20261215 for the counted run (20261213, the v2 base, only for the code check; 20261299 for smoke
tests); k = int(10ε). Per-replicate raw arrays go to `experiments/_work/onerelease_stats/` (git-ignored).
They are written atomically with a hash of the configuration and the code (`common2.py`, `common1.py`, the script;
[A1] and every dependency, see A1).
Every replicate runs inside an exception guard. Summaries go to `reports/onerelease_stats/{synthetic_1r,
real_coverage_1r,baselines_1r}.json`. Per-draw test MSEs are now stored, so the pairwise tests can be recomputed
later without a rerun.

Arms in S and B: SSP1_I, SSP1_P (the protocol); Full1_I, Full1_P (full-record SSP, one release); XuFM (both
variants: full-record floor and protocol adjacency), XuFM_trim, idealized AdaSSP, and OLS (S) or the non-private fit
(B). B's comparisons use the Nadeau–Bengio corrected paired t-test over folds, on fold means and on 10%-trimmed fold
means, with **SSP1_I and SSP1_P as the reference arms** in turn.

Recorded per release in S and R:

* Wald coverage of θ_λ̂, split into ridge-on and ridge-off releases;
* coverage of θ0 (the cohort's OLS) by the same interval;
* bias-aware coverage of β under rule I: guaranteed (σ̄² = B_y²) and working-model; true and clipped β in S, β* in
  R; over all releases and over finite ones; the finite share;
* λ̂, the Ψ kind, L̂ > 0, the gate, refusals;
* slope and prediction error ratios to OLS (S), and slope error against β* (R).

R also keeps the identification and conditioning diagnostics of `real_coverage.py`: β* is not identified on
autos, bike, elevators, energy, sml and solar, so they get no β coverage.

## Compute (4-core machine; measured in the smoke tests; run with `nice -n 19`, 3 workers)

| task | measured | estimate |
|---|---|---|
| S | 156 s for (1k, ε=8, 1,000 cohorts, both rules); 68 s for (50k, ε=8, 400) | ≈ 20 × 150 s + 15 × 85 s ≈ **1.2 CPU-h** |
| R | eps = 1, 6 reps on all 29 datasets: ≈ 8 s/rep summed over the 28 non-gas datasets; gas ≈ 13 s/rep (p = 129, two bootstraps) | 28 × 400 × 5 → ≈ 4.6 CPU-h; gas 100 × 5 × 13 s ≈ 1.8 CPU-h; **≈ 6.5 CPU-h** (±50%) |
| B | 5–9 s per small dataset at 50 draws; gas 45 s | **≈ 0.3 CPU-h** |
| total | | **≈ 8 CPU-h, about 3 h wall** at 3 workers (gas cells first) |

Commands, run from the repo root. `VFR_NATIVE_DIR` is needed only where `implementation/vfr/vfr_native*.so` is not
built; the worktree uses the main checkout's build, read-only.

[A1: superseded by `run_all.sh`, see A1]

## What is reused, and why it is valid

* **No raw results can be reused.** The per-replicate files of `v2_stats` were not kept:
  `experiments/_work/v2_stats/` holds only an empty `baselines_real/`. `synthetic.json` and `baselines_real.json` are
  summaries only, so the SSP1 tests against SSP1 as reference cannot be recomputed without a rerun. Task B is cheap
  (0.3 CPU-h), so it is rerun.
* `synthetic.json` has SSP1_I Wald and bias-aware coverage only for n ≤ 5k, and SSP1_P has no inference at all.
  Rather than splice old and new runs, S reruns every cell (1.2 CPU-h). [A1] It uses **new** seeds; the v2 seeds
  are used only for the code check.
* **Reused as checks only** ([A1] only in the code-check mode `ONEREL_SEEDS=v2`, never in the counted run):
  * S's SSP1_I/P, XuFM\*, AdaSSP and OLS must reproduce `reports/v2_stats/synthetic.json` exactly at the full
    replicate counts.
  * B's SSP1_I/P, XuFM\*, AdaSSP and non-private fit must reproduce `reports/v2_stats/baselines_real.json` exactly.
  * [A1] The SSP1_I Wald coverage in code-check mode uses the SAME releases as v2 (only the bootstrap differs). It is
    recorded as a code check, not as evidence, and no z is computed.
  * [A1] R prints the stored two-stage I coverage next to each cell for context only. The counted run uses new
    cohorts.
* **Reused code, imported unchanged:**
  * `common2` (estimators, MC SEs, coverage summaries, cell files);
  * `real_coverage.population/diagnostics`;
  * `baselines_real.paired_nb/fold_values/nb_mean_se`;
  * `bcommon.cal_full/full_noise/stage1_q` and the full-record radius cache;
  * the palette and style of `report.py`.

  No file outside `experiments/onerelease_stats/` was modified.

## Acceptance and reporting rules (fixed before the run)

1. **Refusals must be 0 in every cell, for both rules** (Lemma S11a(b)). Any refusal means a bug: stop and report.
2. **Reproduction (code check, before the counted run):** the values above must match the v2 JSONs to a relative
   1e-9. On a mismatch, stop. The first smoke round got exactly 0.0 on 6 synthetic values and 209 baseline values;
   the second round (A1) got 1.4e-15 on 38 and 0.0 on 124.
3. **Failures:** 0 expected. Every failure is reported by exception type. [A1] Denominators: S has 2R inferences per
   cell, R has R replicates per rule per cell. If any cell has more than 1% failures, the cause is fixed and the whole
   task is rerun (a code change changes the hash). The failures are reported as such.
4. **Coverage verdicts.** Target 0.955. Each cell has a 95% band of 0.955 ± 1.96·SE_at_target (binomial, inflated by
   the cell's release-clustered design effect), plus a Bonferroni band over the cells of the task: S has 70 Wald cells
   (35 per rule), R has 290 (145 per rule). The count outside the 95% band is reported against its expectation
   (5% of the cells), split into above and below.
   * **Recheck.** Every cell **below** its 95% band gets one fresh-seed recheck with fresh cohorts and noise:
     [A1] `ONEREL_STREAM=2` (stream 1 is spent), via the `recheck` subcommand. It uses 1,500 replicates (300 on gas;
     S: 1,500 cohorts). The original, the recheck and the pooled estimate are all reported.
   * **Shortfall.** [A1] The verdict uses the fresh replicates alone. See A1.
   * No cell is dropped or re-seeded beyond this one recheck.
   * Cells above the band are reported as conservative. No recheck.
5. **Bias-aware interval (rule I).** Reported for identified datasets only (the six above are excluded, as in v2):
   * coverage over all releases (an unbounded interval covers);
   * coverage over finite releases;
   * the finite share.

   The guaranteed version is the primary one, the working-model version secondary. For one release with the ridge
   on, this interval has no theorem (Remark S11, "open"). The numbers are reported as measured.
6. **Primary versus diagnostic.** Rule I's intervals are primary. Rule P's Wald interval is a diagnostic.
7. **Baselines (B).**
   * Verdicts per (dataset, ε) from the NB test at the 5% level, two-sided, with no multiplicity correction (as v2).
   * Medians over datasets of the ratio to non-private, and of the gap to the reference arm.
   * Mean-based and trimmed summaries are both reported. The mean is primary.
   * XuFM is pure ε-DP under whole-record adjacency, Full1 is (ε, δ) under whole-record adjacency, and AdaSSP is
     idealized. These are stated with every comparison.

## Smoke tests, first round (before the review; v2 seeds; these files were replaced in the second round, A1)


**S.** (1k, ε=8, 1,000 cohorts) reproduces `synthetic.json` exactly. SSP1_I Wald coverage is 0.9613 ± 0.0018,
against the stored 0.9617 ± 0.0018 (z = −0.17). Other cells:

| cell | ridge | SSP1_I Wald coverage | bias-aware (working model, clipped β) |
|---|---|---|---|
| (5k, ε=8, 200 cohorts) | off | 0.9650 ± 0.0041 | 0.961 |
| (20k, ε=8, 400, fresh seed) | off | 0.9534 ± 0.0033 | 0.952 |
| (50k, ε=8, 400, fresh seed) | off | 0.9559 ± 0.0031 | 0.955 |

The same 50k cell had given 0.930 ± 0.010 with 60 cohorts, so the fresh seed shows a fluctuation. Ridge-on cells come
out at 0.961–0.968, conservative as in the two-stage run.

**R.**

* 29 datasets × ε = 1 × 6 cohorts: all run, 0 refusals, 0 failures.
* 5 datasets × ε ∈ {1, 8} × 150 cohorts: Wald coverage 0.951–0.972 (I) and 0.956–0.977 (P); 0 below the band.
* Recheck stream: housing ε = 8, 0.9636.

**B.** All 29 datasets run (5 draws; the full 50 on housing, yacht, servo, airfoil, 3droad and gas). Reproduction
is exact: 209 values, max relative difference 0.0. 0 refusals, 0 failures.

## Amendment A1 (2026-12-14, written after the independent review and BEFORE any counted run)

Review: `/tmp/claude-0/s/738663870738/scratchpad/review_onerelease_stats.md`. No blocker, 4 should-fixes (S1–S4) and
12 minor findings (M1–M12). Changes:

1. **New seeds for the counted run (S4).**
   * The counted run uses `NEW_BASE_SEED = 20261215`, so none of its draws were seen in v2_stats or in any smoke test.
     The seed tags are unchanged.
   * `ONEREL_SEEDS=v2` switches to the v2 base 20261213. That mode is a **code check only**: SSP1_*, XuFM\*, AdaSSP
     and OLS (or the non-private fit) must reproduce `reports/v2_stats/{synthetic,baselines_real}.json` (rule 2). It
     writes `repro_*` files.
   * Smoke tests use their own base, 20261299.
   * The v2-vs-new Wald "z" is dropped. In code-check mode the same-release value is recorded as
     `code_check_SSP1_I_wald_same_releases_as_v2`.
2. **Streams (S1).** Stream 1 was used by the first-round smoke tests and is declared **spent**; the code refuses it
   outside smoke mode. Rechecks use stream 2 (`RECHECK_STREAM`), with seeds `[BASE, 102, ...]` on the counted base.
   The smoke tests of round 2 used stream 2 on the smoke base 20261299 only.
3. **Recheck rule, mechanical (S2).**
   * `synthetic_1r.py recheck` and `real_coverage_1r.py recheck` read the canonical summary and select every Wald
     cell below its 95% band, **for either rule**. They launch the stream-2 run (1,500 replicates; gas 300) and
     summarize it. Then the canonical summary is rewritten with `rechecks`: original, fresh, and pooled (descriptive
     only).
   * **Verdict on the fresh replicates alone:** a shortfall if z_fresh = (fresh − 0.955)/SE_at_target(fresh) < −1.96
     (primary). The Bonferroni threshold over the number of rechecked (cell, rule) pairs is also reported.
   * P cells are rechecked as well, but they stay diagnostic (rule 6). A recheck of a cell also gives a value for the
     other rule, which is recorded in the recheck JSON but not used.
   * The headline "outside band" counts are on the originals only.
4. **Incomplete runs are visible (S3).** Every `summarize` lists `missing` and `stale` cells, sets `complete`, and
   exits with status 2 when incomplete. Refusals are counted: S reports estimator and inference refusals, and R and B
   report refusals.
5. **Cache keys (M1).** The hash also covers:
   * `scommon.py`, `mcommon.py`, `v31_eval/common.py`, `sim_accuracy.py`, `real_data.py`, `datasets.py`;
   * `bcommon.py`, `sens_full.py`, `sim_core.py`, `vfr/solve.py`, `vfr/dp.py`, `real_coverage.py`,
     `baselines_real.py`;
   * both radius caches, and the native build;
   * the seed mode and the stream.

   At the start of `run`, every radius (masked and full, I and P, every p) is pre-checked against the caches, and
   nothing is computed or written (M10).
6. **Long-run hygiene (M2).**
   * Each command prints a timestamped banner with SEEDS, base, STREAM, SMOKE and VFR_NATIVE_DIR.
   * Smoke, code-check and recheck outputs go to differently named files (`smoke_`, `repro_`, `_recheck2`), so a
     leftover variable cannot overwrite counted results.
   * Progress is printed per completed cell (`as_completed`), with timestamps.
   * The runs are launched by `run_all.sh` under `setsid nohup nice -n 19`, with 3 workers (never 4 on gas: 2.2 GB
     per p = 129 bootstrap). Logs go to `reports/onerelease_stats/log_*.txt`.
   * Summary JSONs are written atomically (M11), and the actual SeedSequence entropy is recorded per cell.
7. **Reproduction check widened (M3):** slope RMSE, prediction-MSE ratio and ridge-on share of each arm, plus the OLS
   slope RMSE.
8. **Full-record σ∘ (M4):** "about equal (within 2%) under block normalization", corrected in the text above.
9. **Bonferroni family (M5).** One family per task over all Wald cells of both rules: S has 70, R has 290. The cells
   are not independent (I and P share releases; S cells share cohorts across ε), so the count outside the 95% band
   is compared with 5% **descriptively**, not as a binomial test.
10. **R failures (M6).** There is one exception guard per rule, so a failure in P no longer erases I. The per-rule
    `failed` count is reported. Note that `wald.refused` from `c2.coverage` counts NaN rows (refused **or** failed).
11. **Figures (M8):** the S panel shows the guaranteed bias-aware coverage (solid, primary) and the working model
    (dashed).
12. **Slack (M9):** stated in the estimator section.

**Smoke tests, second round (on the final code):**

* **Code check, v2 seeds.**
  * S cells (1k, 8) and (2k, 4) at 1,000 cohorts: 38 values, max relative difference 1.4e-15.
  * B on housing, servo, yacht and airfoil at 50 draws: 124 values, 0.0.
* **Smoke seeds.**
  * S (1k, 1), (5k, 8), (50k, 8) at 150/100 cohorts: Wald 0.958–0.963 (I). 0 refusals, 0 failed inferences of 800.
  * R on gas, housing, concreteslump, kin40k and tamielectric at 100 replicates (gas 4): 0.942–0.978. 0 refusals,
    0 failures.
  * B on gas, housing and fertility at 5 draws: 0 failures.
* **Recheck path**, smoke-only `ONEREL_TEST_RECHECK=1`, which treats any flagged cell as a candidate:
  * R selected kin40k ε = 8, launched stream 2, merged, and reported a fresh-only verdict.
  * The S merge was checked with a fabricated flag.

Logs: `reports/onerelease_stats/smoke_log_*.txt`.

**Commands of the counted run:** `experiments/onerelease_stats/run_all.sh`. It runs synthetic, then baselines, then
real coverage, then the rechecks, then the figures, each step logged to `reports/onerelease_stats/log_*.txt`.

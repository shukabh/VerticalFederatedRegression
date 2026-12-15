# One-release protocol with the rescaled response: pre-registration

Written 2026-12-15, **before any counted run** of this study. The code, this plan and the launcher are committed
together; `experiments/onerelease_rescale/run_all.sh` refuses to start on a dirty tree or without this file tracked,
and appends the HEAD of every launch to `launch_head.txt`. Nothing below was chosen after seeing a counted result.

## Purpose

The protocol now **always rescales the response** (decision of 2026-12-15). Calibrate multiplies the clipped y by
the public constant

    a = min(1, sqrt((r + 2o) / w)),   r = B_R^2, o = B_O^2, w = B_y^2,

computed from the public bounds only. This is a change of units: the clip bound becomes a·B_y, and w' = a²w ≤ r + 2o,
so y'y is always free (Δ = Δ_noyy). Every run therefore makes **exactly one release** (n_rel = 1), with y'y in it.
R reports everything in the original units of y.

The plaintext evidence for the one-release paper (`reports/onerelease_stats`, the closed study, "old" below) was
produced without the rescaling. This study reruns the parts that change:

* R, the real-data coverage study, on the datasets whose response is rescaled;
* the one-release arms of B, the accuracy study.

Everything else stays the same. Old and new are reported side by side, per dataset.

## The rule as implemented

* `vfr/dp.py`:
  * `y_scale(B_R, B_O, B_y)` computes a. `Agreement.rescale_y = True` is the default.
  * `scaled_agreement(ag)` gives the agreement in the units of y' = a·y: B_y' = a·B_y, σ̄²' = a²σ̄² (when
    declared; the default σ̄² = B_y² follows), and B_β^pub' = a·B_β^pub. It clears `rescale_y`, so a is applied once.
  * `calibrate` runs on the scaled agreement. It records `y_scale` and `B_y_scaled`, and is always joint.
  * `rescale_y=False` keeps the earlier behaviour: a separate y'y release with f_y = 0.1. It exists only to reproduce
    earlier results.
  * The full-record baseline circuit (`fullrecord_sens=`) is calibrated as given, without rescaling: its
    sensitivities come from the caller.
* `vfr/party_o.py`: O clips y at B_y, then multiplies it by a.
* `vfr/party_r.py`: R checks that `rescale_y` agrees with O's. It infers at the scaled bounds, then maps the result
  back with `solve.unscale_y`:
  * divided by a: the estimate, the shrinkage, the Wald and both bias-aware half-widths, B_β and the bias bound b̄;
  * divided by a²: the variances V, V_mech, V_model and V_guaranteed, RSS, the RSS correction, s̃², σ̄², U_yy and U_spec.

  The releases stay in the scaled units (`out['y_scale']`).
* **The ridge rule needs no mapping.** λ̂, Ψ̂, L̂ and the gate are functions of the released G and its noise
  s.d. only (`solve.stage1_rule`, `stage2_infer`'s gate), and G does not involve y.
  * L̂ = λ_min(G̃) − r₁ is a bound on λ_min(G) in the units of G.
  * U_yy and c enter only the inference. U_yy bounds y'y, B_β^priv = √(U_yy/L̂) bounds ‖β‖, and both scale with y.
    They are computed in the scaled units and mapped back.

  The ridge still changes in practice, because σ on G is smaller (by a, or by a·√(1−f_y)), so λ̂ is smaller.
* `vfr/publish.py` (researcher-side publication) applies **the same a**:
  * the published statistics are R's decoded releases as they are, in the units of a·y;
  * the full-record sensitivity and the clipping level are taken at a·B_y;
  * `calibration['y_scale'] = a` is public;
  * `infer_published` reports in the original units, and refuses a release whose a differs from the agreement's.

**What the rescaling does to the noise** (smoke check (c), `smoke_check_sigma.json`), in the original units:

| case | noise on B, C | noise on c | noise on y'y |
|---|---|---|---|
| y'y had its own release (10 datasets) | ×a√(1−f_y) | ×√(1−f_y) = 0.949 | ×0.548 |
| y'y already free (12 datasets, third regime) | ×a | unchanged | ×1/a |

In the second case only the inference's RSS correction and U_yy use y'y. The ridge, the estimate and the Wald interval
do not.

For the published release the full-record sensitivity scales the same way: on G by a or less, on c by ≤ 1, and on y'y
by 1.25–1.63 in the original units, for B_y from 2.5 to 50.

## Datasets

**Task R** uses the bounds of the population's public reference rows (fold 0), as in the closed study, so B_R² = 2
and B_O = 1, and a < 1 iff B_y > 2. The datasets with a < 1 are recomputed from these bounds
(`common1.RESCALE_DATASETS`, re-checked by `real_coverage_1r.py run` before it starts). The list matches the 22
announced:

> 3droad, airfoil, autompg, bike, concrete, elevators, fertility, forest, gas, housing, kin40k, machine, parkinsons,
> pendulum, protein, pumadyn32nm, skillcraft, sml, solar, stock, wine, yacht.

Unchanged (a = 1): autos, breastcancer, concreteslump, energy, pol, servo, tamielectric.

**A discrepancy with the announced picture.** Only 10 of the 22 had a separate y'y release in the closed study:
3droad, elevators, forest, gas, housing, kin40k, pumadyn32nm, skillcraft, solar and stock. In the third regime y'y
stays free up to about B_y ≈ 2.82 (at B_R² = 2, B_O = 1). The other 12 were already joint (n_rel = 1), and for them
the change is the one described in the noise table above.

| dataset | B_y (R) | a (R) | closed study (R) | B: folds with a < 1 | B: a over folds |
|---|---|---|---|---|---|
| 3droad | 3.433 | 0.5826 | separate | 10/10 | 0.566–0.583 |
| airfoil | 2.500 | 0.8000 | joint | 10/10 | 0.700–0.864 |
| autompg | 2.596 | 0.7703 | joint | 9/10 | 0.714–1.000 |
| autos | 1.755 | 1 | joint | 5/10 | 0.836–1.000 |
| bike | 2.696 | 0.7420 | joint | 10/10 | 0.642–0.742 |
| breastcancer | 1.938 | 1 | joint | 3/10 | 0.823–1.000 |
| concrete | 2.503 | 0.7991 | joint | 10/10 | 0.744–0.902 |
| concreteslump | 1.871 | 1 | joint | 4/10 | 0.894–1.000 |
| elevators | 3.669 | 0.5451 | separate | 10/10 | 0.535–0.574 |
| energy | 1.929 | 1 | joint | 4/10 | 0.928–1.000 |
| fertility | 2.513 | 0.7959 | joint | 5/10 | 0.766–1.000 |
| forest | 3.603 | 0.5551 | separate | 10/10 | 0.555–0.810 |
| gas | 3.082 | 0.6490 | separate | 10/10 | 0.611–0.729 |
| housing | 3.009 | 0.6647 | separate | 10/10 | 0.595–0.809 |
| kin40k | 2.827 | 0.7075 | separate | 10/10 | 0.664–0.727 |
| machine | 2.106 | 0.9498 | joint | 6/10 | 0.741–1.000 |
| parkinsons | 2.347 | 0.8523 | joint | 10/10 | 0.782–0.871 |
| pendulum | 2.787 | 0.7176 | joint | 10/10 | 0.464–0.841 |
| pol | 1.693 | 1 | joint | 0/10 | 1 |
| protein | 2.453 | 0.8154 | joint | 10/10 | 0.804–0.829 |
| pumadyn32nm | 2.857 | 0.6999 | separate | 10/10 | 0.661–0.784 |
| servo | 1.716 | 1 | joint | 6/10 | 0.698–1.000 |
| skillcraft | 2.975 | 0.6722 | separate | 10/10 | 0.613–0.718 |
| sml | 2.089 | 0.9572 | joint | 10/10 | 0.932–0.996 |
| solar | 5.202 | 0.3845 | separate | 10/10 | 0.352–0.480 |
| stock | 2.938 | 0.6806 | separate | 10/10 | 0.529–0.907 |
| tamielectric | 1.719 | 1 | joint | 0/10 | 1 |
| wine | 2.579 | 0.7754 | joint | 10/10 | 0.597–0.818 |
| yacht | 2.306 | 0.8672 | joint | 7/10 | 0.761–1.000 |

**Task B** fixes B_y per fold from that fold's reference rows, so a varies by fold. 27 datasets have at least one
rescaled fold. Only pol and tamielectric have a = 1 in every fold. B is cheap, so it is **rerun on all 29 datasets**
rather than on 22 and merged with 7 stored ones. This also needs no stored per-draw results, and none exist: the
closed study's `_work` files were not kept.

The comparisons and medians over 29 datasets come directly from the rerun. For pol and tamielectric the rescaled arms
must equal the old arms exactly, as an integrity check.

**Synthetic population (task S): not rerun.** Its bounds are (5.591, 6.242, 2.888), so w/(r+2o) = 0.076 and
w/(r+o) = 0.119. Hence a = 1, and the closed results stand unchanged. `synthetic_1r.py` refuses to run in this study.

## Design (as the closed study, `experiments/onerelease_stats/PLAN.md` with Amendment A1, except as stated)

**Code reuse.** The closed study's scripts run unchanged in design, with `ONEREL_STUDY=rescale`. That switch sets:

* the report directory `reports/onerelease_rescale` and the work directory `experiments/_work/onerelease_rescale`;
* the seeds below;
* the rescaling (`common1.RESCALE`). The release is calibrated at a·B_y, carries a·c and a²·y'y, and is mapped back:
  `release_1r(a=)`, `rule_1r`, `infer_1r`, `fullrecord_1r(a=)`.

With a = 1 each of these is the closed code bit for bit (x·1.0 = x). Smoke check (a) verifies this.

**R**: 22 datasets × ε ∈ {0.5, 1, 2, 4, 8} × rules I and P on the same release, at δ = 1e-9.

* 400 resampled cohorts per cell, 100 on gas.
* Inference: `solve.stage2_infer` with 2,000 antithetic pairs and truncation; λ̂, Ψ̂ and L̂ of the release are held
  fixed; α_CI = 0.045, so the target is 0.955.
* Rule I's intervals are primary. Rule P's Wald interval is a diagnostic.
* Bias-aware intervals for β* on the identified datasets only. bike, elevators, sml and solar are not identified;
  autos and energy are not in this grid.
* This makes 220 Wald cells: 110 per rule, one Bonferroni family over both rules.

**B**: 29 datasets × 10 folds × 5 ε, 50 noise draws per fold, at δ = 1e-6. Arms:

* **SSP1_I, SSP1_P**: the one release, rescaled.
* **Full1_I, Full1_P**: full-record SSP in one release, **rescaled with the same a**.
  * Full1 is the comparator "our release under whole-record adjacency", and the publication path (`publish.py`) now
    uses that a.
  * Without the rescaling it would be compared with a release that has a different unit convention, which would
    confound the cost of the whole-record guarantee with the rescaling.
  * Its sensitivity is taken at a·B_y (`sens_full.delta_full`), the release carries a·c, and θ is divided by a.
  * It is reported next to its unrescaled version (Full1old), so both views are available.
* **SSP1old_I/P, Full1old_I/P**: the same arms **without** the rescaling, on the same seeds. They reproduce the closed
  study and give the paired old-vs-new comparison.
* **XuFM, XuFM_trim, XuFM_adj, AdaSSP, non-private**: unchanged. They do not depend on our release. AdaSSP keeps the
  Calibrate at B_y (Δ_noyy, ρ_run), as before.

Nadeau–Bengio tests over folds, with SSP1_I and SSP1_P (rescaled) as the reference arms; medians over the 29
datasets.

## Seeds

**R, counted: new base 20261217** (`common1.RESCALE_BASE_SEED`), with the closed study's tags:

* cohorts `SeedSequence([20261217, 1, idx, k]).spawn(3)[0]`;
* noise and the two inference streams `SeedSequence([20261217, 31, idx, k]).spawn(3)`;
* recheck stream 2: `[20261217, 102, idx, k]`. Stream 1 is declared spent, as in the closed study.

idx is the dataset's index among all 29, and k = 10ε.

**Smoke base: 20261298.**

**Code-check base: 20261215** (`ONEREL_SEEDS=onerel`), the closed study's counted base, with the rescaling off. It is
used only to reproduce the closed study, and writes `smoke_repro_onerel_*` files.

**B: the closed study's B streams `[20261215, 9, idx, f, e, tag]`, on purpose** (`common1.B_BASE_SEED`). The tags are
+[2] for the one release (old and new), +[3] FM, +[4] AdaSSP and +[5] full record.

* Reason: the baselines must be unchanged, and with these seeds they reproduce the closed study draw for draw.
* The rescaled and unrescaled one releases share their standard normals, so old and new differ only by the rescaling.
* B is an accuracy comparison with no coverage claim, so fresh draws are not needed for its validity.

`experiments/onerelease_rescale/seeds_check.py` runs first in `run_all.sh`. It checks:

* 20261217 and 20261298 appear as literals nowhere else under `experiments/` or `implementation/`;
* both differ from every earlier base: v2_stats 20261213, onerelease_stats 20261215 and its smoke base 20261299,
  encrypted_v2 20261213, encrypted_1r 20261214, encrypted_1r_lowe 20261216;
* neither lies in the integer-seed ranges of the encrypted studies;
* the B exception is configured as stated.

## What will be reported (everything, pass or fail)

`experiments/onerelease_rescale/report_rs.py` writes `results.json` and `key_numbers.md`.

* **Integrity.**
  * Completeness, refusals and failures, for R and B.
  * n_rel = 1 in every release. Each R cell and each B (dataset, fold, ε) records the n_rel of the implementation's
    one-release Calibrate (`common1.one_release_check`) and the joint flag of the release used.
  * In R, a < 1 in every cell.
  * In B, the exact reproduction of the closed study:
    * XuFM*, AdaSSP and the non-private MSE;
    * SSP1old_* and Full1old_* against the closed SSP1_* and Full1_*;
    * the rescaled arms against the old ones on pol and tamielectric, where a = 1 in every fold.
* **R, per cell and rule.**
  * Wald coverage of θ_λ̂ ± release-clustered SE, overall, ridge-on and ridge-off.
  * The 95% band and the Bonferroni band, the count outside them, and the rechecks.
  * Bias-aware coverage (guaranteed, working model, finite share).
  * λ̂, the ridge-on share, σ∘ new/old, and the slope RMSE against OLS.
  * Next to each, the closed study's value of the same cell. That value comes from different cohorts and noise, so
    the comparison is descriptive only.
  * Per dataset: the mean Wald over ε and its z, new and old.
* **B.**
  * Per dataset and ε: the ratio to non-private of every arm, and the MSE new/old of SSP1 and Full1.
  * The NB verdict of old against new on the same seeds.
  * Over the 29 datasets: medians of the ratio to non-private, new and old; NB counts of every arm against the
    rescaled SSP1_I and SSP1_P.

## Integrity checks (the only pass/fail criteria)

1. **n_rel = 1 in every release.** R: every cell. B: every (dataset, fold, ε). The release is joint.
2. **No refusals.** The gate cannot refuse on one release (Lemma S11a(b)). A refusal means a bug: stop and report.
3. **No failures.** Failures are reported by exception type. As in A1 rule 3: if more than 1% of a cell fails, the
   cause is fixed and the task rerun.
4. **B reproduction.** Max relative difference 0 for the unchanged arms and the unrescaled one-release arms, and for
   the rescaled arms where a = 1 in every fold.
5. **Completeness.** 110 R cells per rule and 29 B datasets, all with current hashes.

## Recheck rule (unchanged from A1 rule 4)

* Every R Wald cell **below** its 95% band, for either rule, gets one fresh-seed recheck: `real_coverage_1r.py recheck`,
  stream 2, 1,500 replicates (300 on gas).
* The verdict uses the fresh replicates alone: a shortfall if z_fresh < −1.96. The Bonferroni threshold over the
  rechecked cells is also reported. The pooled value is descriptive.
* Headline counts are on the originals. No cell is dropped or re-seeded beyond this. Cells above the band are reported
  as conservative.

## Expected outcomes (not hypotheses)

* Coverage of θ_λ̂ near 0.955 in every cell. As in the closed study, it will probably be conservative while the ridge
  is on (0.95–0.97).
* With smaller σ on G the ridge switches off at smaller n, so more ridge-off cells.
* Accuracy on the rescaled datasets equal or better than the old one release:
  * MSE new/old ≤ 1 in most (dataset, ε);
  * medians of SSP1_* over 29 datasets at most the old ones.

  The reason is that the noise on B and C is lower by a (or a√(1−f_y)) and the noise on c is not higher.
* No refusals, no failures, n_rel = 1 everywhere.

## Compute estimate (4 cores; 3 workers; `nice -n 19`)

| task | basis | estimate |
|---|---|---|
| R | the closed study's log: these 22 datasets took 16,400 CPU-s, of which gas 7,600 | ≈ 4.5 CPU-h, about 1.5–2 h wall at 3 workers (the gas cells first) |
| B | closed run: 1.3 min wall; 4 more arms (Full1old as costly as Full1) | ≈ 0.1–0.2 CPU-h, under 10 min wall |
| recheck | only if a cell is below its band: 1,500 replicates per cell (≈ 1–4 CPU-min small datasets; gas 300 × 13 s ≈ 1.1 CPU-h) | 0–1 h |
| total | | **≈ 5 CPU-h, about 2–3 h wall** |

## Launch (not yet launched)

From the root of the worktree that holds this commit (`.claude/worktrees/agent-afe1446dd63bc944e`; the script `cd`s
to its own repository root, so outputs land in that worktree's `reports/onerelease_rescale/`), on a clean tree:

```bash
setsid nohup bash experiments/onerelease_rescale/run_all.sh > reports/onerelease_rescale/log_run_all.txt 2>&1 &
```

`VFR_NATIVE_DIR` defaults to the main checkout's build (`implementation/vfr`), as in the closed study. The run is
resumable: relaunching skips every cell whose stored hash is current.

## Code checks before launch (smoke; not evidence)

Run by `experiments/onerelease_rescale/smoke.sh` on the committed code (dd4206f) before any counted run. Files:
`smoke_*` in this directory (`smoke_check_{repro,smoke,sigma}.json`, `smoke_log_*.txt`, `smoke_results.json`,
`smoke_key_numbers.md`).

**(a) Rescaling off, the closed study's seeds (base 20261215), reproduction of `reports/onerelease_stats`.**

R reproduces six cells at 400 cohorts **exactly**: 227 values, maximum relative difference 0.0. The values include
Wald, the bands' inputs, the ridge, the half-widths, σ∘, the bias-aware coverage and the slope RMSE. The cells:

* housing ε = 8 and stock ε = 1: separate y'y in the closed study;
* yacht ε = 1, airfoil ε = 8 and fertility ε = 2: joint, rescaled in this study;
* servo ε = 4: a = 1.

B reproduces housing, yacht, servo, airfoil and stock at 50 draws **exactly**: 1,505 values, maximum relative
difference 0.0. They cover every arm's MSE, the ratios, the ridge share, λ, every NB ratio against SSP1_I and SSP1_P,
and σ∘ and σ_full; the unrescaled SSP1old/Full1old arms equal the closed SSP1/Full1.

**(b) Rescaling on, smoke base 20261298** (`smoke_check_smoke.json`: pass).

* R: housing, airfoil and stock at 40 cohorts and gas at 4, × 5 ε, 1,240 rule-replicates.
  * Refused 0, failed 0.
  * n_rel of the one-release Calibrate = 1 in every cell; every release joint; a < 1 in every cell.
  * Wald I 0.933–0.979 (40 cohorts). One cell outside its band, above.
  * The recheck path ran with the smoke-only `ONEREL_TEST_RECHECK=1`: housing ε = 8, stream 2, merged, fresh-only
    verdict.
* B: housing, airfoil, stock, pol and gas at 5 draws.
  * Failures 0, refusals 0.
  * n_rel = 1 in every (dataset, fold, ε); all releases joint.
  * On pol (a = 1 in every fold) the rescaled arms equal the old ones exactly.
  * MSE new/old of SSP1_P: 0.88–0.96 on gas, housing and stock; 0.95–1.00 on airfoil (1.001 at ε = 8, 5 draws).
* **Finding (not a failure).** At δ = 1e-6, B's δ, the implementation's one-release Calibrate at the experiments'
  fixed κ table (κ = 48 at ε = 8) **refuses** for gas at ε = 8 in all 10 folds once σ is smaller: "no admissible scale
  floods". At κ by the protocol's own rule (`kappa='auto'`, the Agreement default) it gives κ = 40 and succeeds, with
  n_rel = 1.
  * The integrity record therefore falls back to κ = 'auto' and records the refusal at the table's κ
    (`one_release_refused_at_table_kappa`).
  * The simulation's σ comes from the two-release harness, which did not refuse there (`calibrate_plain` share 0).
  * Amended before launch, after the independent code review: the same happens at **3droad, ε = 8**, in both tasks.
    In R (δ = 1e-9) the one-release Calibrate refuses at the table's κ and the integrity record falls back to
    κ = 'auto'. In B, in all 10 folds, the two-release `cs.calibrate` at a·B_y also refuses at the table's κ, so σ
    comes from `calibrate_plain` (`source='plain'`). These are informational, not integrity failures; the σ difference
    is negligible. Any other such case is reported as found.

**(c) σ on B and C drops by the predicted factor** (`smoke_check_sigma.json`: pass).

Ratios are new/old of the one release's σ, after matching ρ_run (n_rel changes the slack, so ρ_run shifts by about
1e-4), and equal the prediction to 1e-6, both in the simulation's derivation and in the implementation's one-release
Calibrate:

| dataset | a | closed study | predicted = measured | noise on c, original units | noise on y'y, original units |
|---|---|---|---|---|---|
| housing | 0.6647 | separate (n_rel 2 → 1) | a√0.9 = 0.6306 | ×0.949 | ×0.548 |
| gas | 0.6490 | separate | 0.6157 | ×0.949 | ×0.548 |
| solar | 0.3845 | separate | 0.3648 | ×0.949 | ×0.548 |
| airfoil | 0.8000 | joint | a = 0.8000 | ×1.000 | ×1.250 |
| yacht | 0.8672 | joint | a = 0.8672 | ×1.000 | ×1.153 |
| servo | 1 | joint | 1 (unchanged) | ×1 | ×1 |

**Seeds** (`smoke_log_seeds.txt`): all disjoint, and the B exception is as stated.

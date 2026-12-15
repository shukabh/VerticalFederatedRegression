# One-release protocol with the rescaled response: counted run

Launched 2026-12-15 18:46 UTC at f7c5c08 (`launch_head.txt`), 3 workers; finished 20:14 UTC. Plan:
`PREREGISTRATION.md`. Full numbers: `key_numbers.md` and `results.json` (written by
`experiments/onerelease_rescale/report_rs.py`).

## Integrity (the only pass/fail criteria): all pass

* n_rel = 1 and a joint release (y'y inside) in every R cell and every B (dataset, fold, ε).
* No refusals, no failures (R: 85,000 rule-replicates; B: 29 datasets × 10 folds × 5 ε).
* Complete: 110 R cells per rule (22 rescaled datasets × 5 ε), 29 B datasets.
* B reproduction of the closed study on the same seeds: 1,189 values, max relative difference 0.0; pol and
  tamielectric (a = 1 in every fold) reproduce the old one-release arms exactly (40 values, 0.0).
* Informational: at the fixed κ table, 3droad ε = 8 (R and B) and gas ε = 8 (B) are refused by the one-release
  Calibrate, so σ came from `calibrate_plain` (agrees to ~1e-12); the protocol's κ rule accepts them.

## R: coverage of θ_λ̂ (22 rescaled datasets, target 0.955)

* Rule I: ridge on 99 cells, 0.9495–0.9664; ridge off 11 cells, 0.9478–0.9594; mean 0.9585 (old 0.9576).
* Rule P: ridge on 96 cells, 0.9527–0.9734; ridge off 14 cells, 0.9467–0.9675; mean 0.9630 (old 0.9625).
* Outside the 95% band: 111 of 220 (expected 11), all but 2 above (conservative). Below: kin40k ε = 8, I and P;
  the pre-registered fresh-seed rechecks gave 0.9549 and 0.9553 (no shortfall).
* σ∘ new/old: 0.365–0.957 (= a, or a·√(1−f_y) for the 10 formerly separate datasets).

## B: accuracy (29 datasets, δ = 1e-6)

* Medians of test MSE / non-private fall at every ε, e.g. SSP1_P 1.497 (old 1.610) at ε = 0.5 and 1.072 (1.148) at
  ε = 8; SSP1_I 1.609 (1.762) and 1.176 (1.186).
* Paired against the old one release (same seeds, NB test): the rescaled arm is significantly better on 14–16
  datasets and worse on at most 1 at every ε and rule.
* MSE new/old per dataset 0.868–1.003; the few above 1 (forest, pumadyn32nm, ≤ 1.003) are not significant.
* Note: the B draws reuse the closed study's seeds by design (paired comparison).

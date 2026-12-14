# Plan (draft): cost of the one-release schedule against two releases

**Status: DRAFT. Nothing has run.** These runs must be made on an **idle machine**: no other experiment, test suite
or agent may run during them. The cost_v2 cool-down and contention rules enforce this:
- a run waits until the 1-min load is ≤ 1.5;
- a run with external load > 0.5 during it is flagged `contended`, kept and re-run, at most 3 extra attempts.

## Reused machinery (experiments/cost_v2, unchanged rules)

- `run_sweep.py --sweep onerelease` defines and drives the runs.
- `ccommon.one_run` measures each one. It records per-phase wall and CPU per party, peak RSS (VmHWM), bytes per
  message type, rounds, ciphertext counts, `releases` and `calibration.n_rel`.
- Each party uses 4 OpenMP threads, and O runs 4 parallel aggregation entries.
- Records go to `reports/cost_v2/raw/onerelease.jsonl`, keyed by a configuration id that contains the code version and
  `_releasestwo` / `_releasesone`. One-release records can never mix with the earlier sweeps.
- `run_sweep.py --sweep <any> --releases one` is also available. It reruns any cost_v2 sweep with one release, into
  `<sweep>_1r.jsonl`, but it is not part of this plan.

## Configurations: paired, interleaved per repetition

| data | p | n_bar_O | n_R^max / cohort / matched | schedules | reps |
|---|---|---|---|---|---|
| paper (d_R = 4, d_O = 6), setting I, ε = 1 | 11 | 106,496 | 20,000 / 15,000 / 12,000 | two, one | 3 each |
| paper | 11 | 1,007,616 | same | two, one | 3 each |
| paper | 11 | 3,006,464 | same | two, one | 3 each |
| block-normalized synthetic (d_R = 64, d_O = 64) | 129 | 106,496 | same | two, one | 3 each |

- **Order.** Runs are repetition-major: rep 0 of all 8 configurations, then rep 1, then rep 2. Within a repetition the
  two schedules of a configuration run back to back on the same data (paired). Which member runs first alternates by
  repetition: 'two' first in reps 0 and 2, 'one' first in rep 1. With 3 repetitions this leaves a 2:1 imbalance,
  reported.
- **Results.** Medians of the 3 repetitions, and the paired ratio (one / two) per phase.
- **Publication cost.** At 106,496 rows, `publish_bench`: R's researcher-side publication cost on each run's output.

**p = 129 at 1,007,616 and 3,006,464 is excluded.** At p = 129, O holds (d_R + 2)·m uploaded ciphertexts plus about
6,370 entry results and masks. At 10^6 rows that is about 15 GB (reports/cost_v2/PLAN.md), the machine's whole
memory, and it is more at 3M. The one-release schedule does not change this: every entry is still computed once; only
the stage-1 packing and its release are dropped. The two-release `p` sweep was limited to 106,496 for the same reason.

**Memory guards.**
- p = 129 needs ≥ 13 GB available right before the run. A p = 129 run at 106k left 7.0-7.1 GB of 15.7 GB.
- 3,006,464 needs ≥ 10 GB available. The two-release 3M runs left 6.9-7.1 GB.
- `ccommon` aborts a run if MemAvailable falls below 0.6 GB.

## Offline step (before the runs; public, no data)

`experiments/cost_v2/precompute_quantiles.py --jobs 4` now includes the onerelease configurations. Its dry run lists
one new item: the published-release radius for p = 11 at the one-release publication ratio σ_A/σ = 0.7322. That is a
1e6-draw Monte Carlo of a few minutes, cached in `implementation/vfr/r1_quantiles_pub.json`.

The protocol's own radius for (d_A, d_O, α_L) = (5, 6, 0.0025) and (65, 64, 0.0025) is already cached: the
one-release rule uses the same q.

## Analysis (fixed now; to be implemented in `experiments/cost_1r/analyze.py` before the runs)

**Which records count.** Only records with `contended = false`, no `error`, no `refused_run` and no `skipped`.
- A contended repetition is re-run, up to 3 extra attempts, by `run_sweep`.
- A configuration that ends with fewer than 3 uncontended repetitions is reported with the number it has.
- A memory-guard skip writes a `skipped` record (reason, available GB). It is reported, never counted.

**Per configuration and schedule.** The **median over the uncontended repetitions**, and their min and max, of:
- end-to-end wall time;
- O's and R's phase wall times: setup, keygen, OPRF, PSI, upload, aggregate, release, solve;
- CPU per party, peak RSS per party, total bytes, release-message bytes, and rounds.

**Paired comparison.** A pair is the two schedules of one configuration in the same repetition.
- The paired ratio one/two of a quantity is the **median of the per-repetition ratios**, over the pairs whose two
  members are both uncontended.
- If only one member of a pair is uncontended, the pair is excluded from the ratio. Its uncontended member still
  counts in that schedule's per-configuration median.
- If no complete pair remains for a configuration, the ratio is reported as the ratio of the two medians, flagged
  "unpaired".
- The number of pairs behind each ratio, and which member ran first, are reported.

**Expected, to be checked rather than assumed.**
- The `O.release` and `R.release` phases and the release bytes halve: n_rel goes from 2 to 1 (joint).
- The aggregation is unchanged, up to the stage-1 packing additions.
- The end-to-end time drops by one release plus its padding (`release_pad='auto'`, margin 2).

**Cost model.** `implementation/bench/cost_model.py --releases one` prices n_rel = 1 and writes
`cost_model_1r.json/.md`, never overwriting `cost_model.json`. It is compared with these medians.

## Time estimate

Taken from the two-release cost_v2 medians, so the one-release runs should be slightly shorter.

| configuration | wall per run |
|---|---|
| 106k, p = 11 | 28 s |
| 1M, p = 11 | 93 s |
| 3M, p = 11 | 236 s |
| 106k, p = 129 | 540 s |

- Runs: 2 schedules × 3 reps × (28 + 93 + 236 + 540) s ≈ 1.5 h.
- Data builds (3M and p = 129, rebuilt each repetition): about 0.2 h.
- Cool-downs: up to 15 min each, typically under 1 min on an idle machine.
- Offline quantile: about 5 min.
- **Total ≈ 2-2.5 h**, single machine, nothing else running.

## Commands (to be run only on an idle machine; not run yet)

```
experiments/cost_1r/run.sh       # offline quantile, then the paired sweep; resumable
```

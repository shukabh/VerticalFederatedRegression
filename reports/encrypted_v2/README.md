# Encrypted evidence with the single-key implementation (v2)

**Pre-registration:** [PREREGISTRATION.md](PREREGISTRATION.md), committed on its own before any counted run in
commit `366b05d7799a1f9c30a714e7c0a013aacc422763`. Amendment 1 (commit `afaae06`): the first chain was stopped
after 54 I2 runs for a pre-launch code review; those runs were never inspected and are excluded. Amendment 2
(commit `9afdd06`): the fixes from the independent review, made before the restart. Every counted run ran at commit
`9afdd06` on a clean tracked tree. Model: honest-but-curious. Implementation: single CKKS key held by R
(`implementation/DEVIATIONS.md` A27, A28). Headline numbers with sources: [key_numbers.md](key_numbers.md).

## What was run (exactly the pre-registered plan)

* **Coverage replication** (`experiments/encrypted_v2/encrypted_v2.py`, launched by `launch.sh`). There were 500 full
  two-process protocol runs, made one at a time, on a fixed synthetic design: n = 10,000 matched records, a register
  of 12,000 rows padded to 16,384, and fresh outcome noise in each run.
  * The configurations were I2 (setting I, eps 2, ridge on; 200 runs), I8 (setting I, eps 8, ridge off; 200 runs) and
    P1 (setting P, eps 1, no intervals; 100 runs).
  * The comparator was 10,000 plaintext replicates per configuration of the same design and mechanism.
  * The analysis and acceptance rules are in `encrypted_v2.py summarize`, which writes `results.json`.
  * No run was added, dropped or re-run. No release was refused, either by O or by the gate.
* **Protein end-to-end reruns** (`implementation/bench/utility_runs.py`, same command and seeds as the threshold-key
  runs, `--workers 1`): 30 runs, giving `utility_real_protein*.json` (with per-run `*_runs.jsonl`).
* **Whole-error measurement** (`experiments/encrypted_v2/etot_measure.py`, new): 24 releases, giving
  `etot_singlekey.json`. It is descriptive. The centre f_s(D) is computed exactly in integer arithmetic.
* `experiments/encrypted_v2/report.py` builds `key_numbers.md`, `summary.json` and `fig_encrypted_v2.png` from these
  outputs.

## Results against the pre-registered criteria

**All four hypotheses pass; all 52 criterion flags are true** (`results.json` `overall`, `verdicts`). MC s.e. is the
Monte Carlo standard error.

* **H1, Wald coverage of theta_lambda (target 0.955): passed.**
  * I2: 2115/2200 = **0.9614** (run-clustered MC s.e. 0.0046, 95% CI 0.952-0.970).
  * I8: 2105/2200 = **0.9568** (MC s.e. 0.0049, 95% CI 0.947-0.967).
  * Per-coefficient coverage was 0.94-0.975 (I2) and 0.92-0.975 (I8), with a per-coefficient MC s.e. of about 0.015.
    No coefficient was significantly below 0.955.
  * Plaintext coverage of the same mechanism was 0.9578 and 0.9577 (MC s.e. 0.0007). The encrypted minus plaintext
    difference was +0.0035 (95% CI -0.006 to +0.013) and -0.0009 (-0.011 to +0.009).
* **H2, guaranteed bias-aware coverage of beta* (target >= 0.95): passed.** The coverage was 2200/2200 = 1.000 in both
  I2 and I8 (Clopper-Pearson 0.998-1), encrypted and plaintext alike, and every interval was finite.
  * Caveat: with sigma_bar^2 = B_y^2 = 8.34 against a conditional variance of at most 0.5, the guaranteed interval is
    very conservative at this design. The criterion can only detect a gross failure.
  * The model-based interval (secondary) covered 0.955 (MC s.e. 0.005) in I8, against 0.957 in plaintext. In I2 it
    covered 1.000, because the ridge-bias bound is large when L_hat is small.
* **H3, decrypted noise / sigma_s: passed.**
  * Pooled over 500 runs, the s.d. was **1.0083** (MC s.e. 0.0045) on 25,500 stage-1 entries and **1.0044** (0.0040)
    on 31,500 stage-2 entries. The means were -0.003 and +0.000, with MC s.e. 0.006.
  * Per configuration, the s.d. was 0.997-1.015. In all other slots (16.3 million values) the s.d. was
    0.9993-1.0001 per configuration and release (MC s.e. 0.0004-0.0006), and the means were within 0.0009 of 0.
* **H4, agreement with the plaintext simulation: passed.**
  * Lambda: KS p = 0.062 (I2) and 0.36 (P1); I8 is always lambda = 0. The mean lambda was 3347 (MC s.e. 35) against
    3350 in plaintext (I2), and 6247 (78) against 6233 (P1).
  * Coefficients: the Bonferroni-adjusted KS p was 0.22, 1.0 and 0.20.
  * Coverage difference: as under H1.
  * Every run, replayed from its recorded decrypted noise through the plaintext solver, reproduced lambda, theta and
    the half-widths within 6e-5 of the tolerance 1e-10 + 1e-9|x|. The gate decision agreed in 500/500 runs.
  * Refusals: none, encrypted or plaintext.

Compared with the threshold-era 450 runs (`reports/v31_more`): the earlier I2 batch's low draw (0.943) does not recur
(0.961 here, at a fixed size).

![per-coefficient coverage and slot noise](fig_encrypted_v2.png)

## Protein end-to-end runs: single key vs threshold key

These are the same configurations and seeds as `implementation/bench/results/utility_real_protein*.json`, which is
what Section 7.6 of the PoPETs draft cites; the full table is in key_numbers.md.

* Every encrypted run's test MSE lies inside the plaintext simulation's 95% range (30/30; the threshold runs had
  28/30).
* The median MSE matches the threshold-era values to within 0.006, and the MSE/OLS ratios are unchanged: block
  normalization gives 1.063 and 1.020, against 1.065 and 1.019 before. The draft's "within 2-6%" still holds.
* Wald coverage of theta_lambda was 287/300 = 0.957 (naive MC s.e. 0.012), against 286/300 = 0.953 before.
* The maximum |z| against the simulation was 1.98-2.46, against 1.74-2.95 before.
* sigma_1 and sigma_2 are identical. Omega_f is 0.5 bit lower, as expected from B_tot (A27). No run was refused.

## Whole error vs B_tot (the 24-release measurement)

These are single-key runs at the circuit's evaluation chain, using the Agreement defaults; B_tot depends only on the
circuit, the bounds and n_bar_O.

* ||e_tot||_2 was 2^17.40-2^18.27, against **2^17.8-2^18.8 with the threshold key**.
* It was **7.80-8.60 bits below B_tot** (2^25.94 / 2^26.10), with a mean of 8.15 and an s.d. of 0.25. With the
  threshold key it was 7.8-8.7 bits below 2^26.4-2^26.6.
* So the error and the bound both fell by about half a bit and the margin is unchanged.
* The re-randomization term T6 is 2^15.9 and adds at most 0.10 bit.
* The deterministic part that centring removes was 2^18.0-2^24.8 (up to 1.3 bits below B_tot on the data at the
  bounds at 16,384 rows), against 2^21.3-2^29.6 measured before.
* There is no earlier script, so the two "extreme data" designs differ. Ours (rows at their clipping norms,
  nonnegative coordinates, y = +B_y) is large but not the worst case, and the conclusion that the mechanism must be
  centred rests on the earlier, larger value.

## Floating-point decoding gap (task 4; DEVIATIONS A29)

R's decoder, `CKKSCore.decode_i128`, uses a double-double FFT and rounds the result to double.
`publish.decoding_fp_error_bound` bounds its error analytically, citing the code path (Joldes-Muller-Popescu bounds
for the double-double operations; Higham Theorem 24.2 for the FFT).

* The double-double part is at most 2^-93.2 N (q0/2)/Omega_f, plus 2^-53 |x| for the final rounding.
* R now clips its decoded statistics at a public power of two X before publishing (`publish.clip_bound`; it binds
  only beyond 2^20 protocol s.d.s and costs no privacy). This makes the bound hold for every value:
  E_dd + uX/(1-u).
* `publish_from_run` adds the bound to dec_err. It is 0.25-1.1% of the existing decoding bound (2.1e-7 against
  2.3e-5 at 1M rows, eps 1).
* `implementation/tests/test_decode_fp.py` checks the decoder against an exact integer reference, for worst-case and
  realistic coefficients.

## Timing caveat

From about 18:50 to 19:07 UTC the main checkout's pytest suite ran at the same time as lane A. By the cumulative wall
times that window covers roughly I2 runs 190-199 and I8 runs 0-35, so their wall times may be inflated. The median
wall time in that window (24.9 s) is not above the overall median (26.4 s). The other agent's simulations ran
throughout. Wall times are reported only descriptively; coverage, noise and utility results do not depend on timing.
The protein wall times (median 31-33 s, one at a time) are not comparable with the threshold-era ones (41-44 s, two
in parallel, different load).

## Tests

Full suite in this worktree (`cd implementation && python -m pytest -q`, native and zk modules built, 21:04 UTC):
217 passed, 1 failed. The failure was `tests/test_release_timing.py::test_auto_deadline_latency_is_the_deadline`
(`assert max(busy) < d`: 0.225 s against the calibrated release deadline of 0.218 s), at load average 5 on 4 cores
while another agent's simulations were running. This is a wall-clock test, and none of the files it exercises
changed here. The file then passed 3 times in a row (9/9 each).

## Files

| file | what |
|---|---|
| `PREREGISTRATION.md` | plan, hypotheses, acceptance rules; amendments 1-2 |
| `results.json` | summarize output: all statistics, verdicts, overall verdict |
| `raw/encrypted_{I2,I8,P1}.jsonl` | one record per counted encrypted run (standardized noise, estimates, intervals) |
| `raw/plain_{I2,I8,P1}.npz` | plaintext comparator, 10,000 replicates each |
| `raw/pilot_I2.jsonl` | the 2-run pilot (timing only, not counted) |
| `utility_real_protein*.json`, `*_runs.jsonl` | protein reruns, single key |
| `etot_singlekey.json` | whole-error measurement |
| `summary.json`, `key_numbers.md`, `fig_encrypted_v2.png` | built by `experiments/encrypted_v2/report.py` |

# Encrypted validation of the one-release schedule at low ε (ε = 0.5, ε = 1)

This study extends the closed study `reports/encrypted_1r/` (I2, I8, P1) down to ε = 0.5 (I05) and ε = 1 (I1),
setting I, ridge rule on, κ = 40, through the full two-process encrypted protocol (labeled PSI, CKKS aggregation by
O, one exact discrete Gaussian, decryption by R). It was pre-registered in `PREREGISTRATION.md`; amendments A1–A3
were made before launch and are recorded there (A1: H1(b) is "pooled coverage ≥ 0.94"; the closed band
[0.94, 0.97] is descriptive only. A2: new seed 20261216 with a stricter disjointness check. A3: H2 not applicable).

- Launch: 2026-12-15 05:52:42 UTC, HEAD 616335907bd8af0153e16e742e6188b6516798f6, clean tree. Finished 08:05 UTC.
- Code: `experiments/encrypted_1r_lowe/` (a wrapper over the closed study's `encrypted_1r.py`; verdict code unchanged).
- Raw data: `raw/encrypted_I05.jsonl`, `raw/encrypted_I1.jsonl` (one record per run), `raw/plain_I05.npz`,
  `raw/plain_I1.npz` (10,000 plaintext comparator replicates each). Summary: `results.json`.
- Every number is in `key_numbers.md` with its JSON path.

## Result

All four hypotheses pass as pre-registered (H2 not applicable). 160/160 runs per configuration, no crashes, no
refusals, n_rel = 1 in every run.

| cfg | ε | σ | encrypted Wald coverage (95% CI) | plaintext comparator | enc − plain (95% CI) |
|---|---|---|---|---|---|
| I05 | 0.5 | 969.29 | 0.9580 [0.9486, 0.9673] | 0.9596 | −0.0016 [−0.0111, +0.0078] |
| I1 | 1 | 498.06 | 0.9614 [0.9525, 0.9702] | 0.9605 | +0.0009 [−0.0081, +0.0098] |

- **H1** Coverage is at the 0.955 target at both ε; no coefficient is significantly below it after Bonferroni.
  Both pooled values also lie in the closed study's band [0.94, 0.97] (descriptive).
- **H3** The released noise, standardized by σ, has s.d. 0.999 and mean within 1 s.e. of 0 at both ε; KS p = 0.76
  and 0.11. Over all 2.6 M slots, mean and s.d. are within the pre-registered 0.003 bands.
- **H4** Encrypted λ and θ distributions agree with the plaintext comparator (KS, Bonferroni); every run replays
  from its seeds to scaled error ≤ 7e-6; encrypted coverage matches plaintext coverage.

## Descriptive notes

- At ε = 0.5 the estimated bias bound L̂ is 0 in every run (encrypted and plaintext), so the bias-aware half-width
  is infinite and its coverage is trivially 1. At ε = 1, L̂ > 0 in 158/160 runs, and the finite bias-aware
  intervals all cover β*. This is the expected behaviour of the bias-aware interval when the noise dominates.
- Wall time per run: median 25.3 s (I05) and 23.7 s (I1); the circuit does not depend on ε.

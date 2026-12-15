# Encrypted validation of the one-release schedule (`Agreement.releases = 'one'`)

**All four pre-registered hypotheses passed** (`results.json` → `overall`). The numbers, each with its JSON path, are in
`key_numbers.md`.

## Provenance

- **Plan of record.** `PREREGISTRATION.md`, committed in e9d6a2c before any counted run, together with the driver
  `experiments/encrypted_1r/encrypted_1r.py` and the launcher `experiments/encrypted_1r/launch.sh`.
- **Launch.** 2026-12-14 20:59:30 UTC at HEAD e9d6a2c7c2729b746ccfc99cbe1517f5b5f3727c (`logs/launch_head.txt`), from
  a clean tree.
- **Design.** That of `reports/encrypted_v2`: n = 10,000 matched records, p = 11, register 16,384 rows, fixed design,
  fresh outcomes per run.
- **Runs.** 380 counted encrypted runs (I2 160, I8 160, P1 60), one at a time. The plaintext comparator had 10,000
  replicates per configuration.
- **Integrity.** Every counted run and every comparator file is at that HEAD with a clean tree. `summarize` checks this
  and stops otherwise. The run indices are complete (0..N−1).
- **Files.**
  - `raw/`: per-run records, the crash log and the comparator files.
  - `results.json`: the summary.
  - `logs/`: the launcher, chain, comparator and summarize logs.

## What was tested and what it showed

- **Protocol under test.** The full two-process protocol with ONE release of every O-dependent entry at σ∘ (n_rel = 1
  in every run). R applies the stage-1 rule (σ1 = σ2 = σ∘), the gate and the inference to that one release.
- **H1, Wald coverage of θ_λ (target 0.955).** Pooled coverage passed every criterion in both configurations, and no
  coefficient was significantly below target:

  | cfg | regime | encrypted coverage (s.e.) | plaintext comparator | difference (95% CI) |
  |---|---|---|---|---|
  | I2 | ridge on in all 160 runs | 0.9676 (0.0045) | 0.9605 | +0.0071 (−0.0018, 0.0161) |
  | I8 | ridge off in all runs | 0.9602 (0.0047) | 0.9555 | +0.0047 (−0.0047, 0.0141) |

  With the ridge on there is no exact guarantee (Appendix E, Theorem S11c is vacuous at this operating point), so the
  I2 result is empirical evidence, as the pre-registration states.
- **H2, bias-aware coverage of β*, ridge off (I8; Theorem S11b).** Coverage was 1.000 over 160 runs (Clopper-Pearson
  [0.998, 1]). It is conservative by design.
  - The I2 bias-aware coverage with the ridge on is open in theory and was reported descriptively only: 1.000.
- **H3, noise law.** The decrypted noise of the one release, standardized by σ∘, has s.d. 0.992 / 0.998 / 1.010 (I2 /
  I8 / P1). Every exact χ² CI contains 1, and every mean is within 1.1 s.e. of 0. All other slots: s.d. within
  0.0007 of 1, mean within 0.0007 of 0, over 2.6 M values (I2, I8) and 0.98 M values (P1).
- **H4, agreement and replay.**
  - The λ and θ distributions agree with the plaintext one-release simulation: KS p ≥ 0.26 everywhere after
    Bonferroni.
  - Every run is reproduced from its recorded noise by R's functions and by the independent plaintext estimator
    `ssp1_estimate`. The largest scaled error is 2.3e-3 (≤ 1 passes), with no disagreement in the gate decision or in
    Ψ.
  - No gate refusal in any run, as Lemma S11a(b) predicts.
  - n_rel = 1 in every run.

Wall time per run: a median of 27.5-28.4 s. Total encrypted time: 2.98 h.

## Crash (reported as the pre-registration requires)

One crash: I2, run k = 126, attempt 0, at 2026-12-14 22:01:52 UTC (`raw/crashes_I2.jsonl`). O's process raised:

```
ValueError: Exceeded the maximum number of bytes that can be encrypted with ChaCha20 for this nonce.
The 32-bit counter portion of the nonce would overflow.
```

It came from the CSPRNG of the exact sampler (`implementation/vfr/sampler.py`), during the PSI flooding samples. The
pre-registered rule re-ran k = 126 with the same seeds, and the retry succeeded (`logs/chain.log`). The run therefore
has a normal record and was analysed like every other run. No run needed a `crashed` record.

## Post-run fix (does not affect the counted results)

The cause was the generator's nonce. `CSPRNG` passed a random 16-byte value as ChaCha20's nonce. In the
`cryptography` library that value holds the 32-bit block counter (the first 4 bytes, little-endian) and the 96-bit
nonce. A random counter start can therefore reach 2^32 within one run. The chance per generator is (64-byte blocks it
consumes) / 2^32, so one crash in 380 runs corresponds to about 10^7 blocks (about 0.7 GB) per run. That figure is
inferred from the crash rate, not measured.

The fix (a separate commit after this report) zeroes the 4 counter bytes and draws only the 12-byte nonce at random.
It also rekeys the stream before the counter could overflow. It is recorded in `implementation/DEVIATIONS.md` (A31).

The counted results are unaffected, for three reasons:
- The failure depends only on the generator's random nonce, never on the data, the noise values or anything released.
- The crashed attempt released nothing: it failed during O's PSI flooding, before any release ciphertext existed, and
  its partial transcript was discarded.
- The retry is a fresh, independent draw of the protocol's randomness with the same pre-registered seeds, exactly as
  the pre-registration's crash rule prescribes.

The output distribution of the generator is unchanged by the fix: the ChaCha20 keystream is used the same way, only
from a counter that starts at 0.

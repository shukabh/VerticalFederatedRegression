# Zero-knowledge proof of well-formed CKKS keys (R to O): results

What: in the single-key design R generates the only CKKS secret and all keys; O must check, before using any of them,
that there are a ternary `s` and short errors (one integer error per key across all RNS primes) with
`b_k = -a_k sigma_{t_k}(s) + e_k + g_{k,i} s mod q_{k,i}` for the public key and every rotation-key digit. Design,
soundness and zero-knowledge argument: `implementation/zk/DESIGN.md`; paper text: `implementation/zk/proof_section.tex`.

Files

* `key_numbers.md`, `key_numbers.json`: measured cost at the evaluation parameters and the effect of the proved
  bounds on B_tot / Calibrate. Regenerate with `cd implementation && python3 -m zk.bench_keys --reps 3`.

Headline (N = 2^14, log QP = 357, dnum = 2, public key + 13 rotation keys x 2 digits = 27 relations, keys from
OpenFHE 1.5.1):

| quantity | value |
|---|---|
| proved | s ternary, HW(s) <= 0.7 N; every error ||e||_inf <= 27 (exact, OpenFHE's sampler bound) and ||e||_2^2 <= 1.25 N 3.2^2 |
| soundness error | <= 1/q_min + (D+2)/p < 2^-56.9 (VOLE-hybrid model; p = 2^61 - 1, D = 11) |
| zero knowledge | perfect in the VOLE-hybrid model, against a malicious O (designated verifier, interactive) |
| communication | 38.9 MiB R->O (32.0 MiB fixed sVOLE bootstrap + 8 B per committed value, 901,926 values), 0.7 MiB O->R |
| time | proof wall 1.05 s (1 thread per party) / 0.61 s (4 threads); CPU 0.8 s (R), 0.6 s (O) |
| memory | about 250 MiB peak per party |
| B_tot (stage 2) | 2^26.6 today (threshold, random keys) -> 2^31.4 with adversarial keys within the proved bounds (2^34.0 with the l_inf bound only) |
| Calibrate | scale +4.8 bits, q0 still sufficient (93.7 of 119 bits), kappa and the slot-domain noise unchanged |

Machine: 4-core Intel Xeon VM (see key_numbers.json), shared with another job during the measurement (load average
about 6); per-party CPU time is the more portable number.

Tests: `implementation/tests/test_zk_keys.py` (honest keys at the evaluation parameters and at N = 2^10; pk error K at
one coefficient; exact boundary |e| = 27 vs 28; non-ternary s; rotation-key error out of range; l2 and weight bounds;
wrong automorphism; tower-inconsistent (CRT) error; 24 random malformations all rejected; statement mismatch;
message boundary on a shared socket; dead prover; the vfr_native key layout; the party hooks and an end-to-end toy run
with the proof switched on).

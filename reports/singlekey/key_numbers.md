# Single-key CKKS (DEVIATIONS A27): key numbers

R holds the only CKKS key (one uniform ternary s); O holds pk and rotation keys only. Honest-but-curious model.
Evaluation chain: logN 14, q = [60, 59, 59, 59] bits, P = 2 x 60 bits, dnum 2, q0 = p0 p1 = 2^119.

## Error bound and scale (setting I, n_R^max = 20,000; `btot.json`)

| | two-party key (before) | single key (after) |
|---|---|---|
| s variance v_s | 4/3 | 2/3 |
| e_pk, e_rk variance / mean bound | 2 sigma_e^2 / 2 mu_e | sigma_e^2 / mu_e |
| stage-2 log2 B_tot (eps 1, 100k or 1M) | 26.59 | 26.10 |
| stage-1 log2 B_tot | 26.43 | 25.94 |
| log2 Omega_f, eps = 1 | 62.625 | 62.125 |
| log2 Omega_f, eps = 4 | 65.5 | 65.0 |
| q0 needed, 1M rows, eps 1 / eps 4 (bits) | 88.85 / 91.73 | 88.35 / 91.23 |
| q0 (bits) | 119 | 119 (chain unchanged) |
| kappa (eps 1 / 4) | 40 / 41 | 40 / 41 |
| slot-domain sigma_s (stage 2, eps 1 / 4) | 575.17 / 155.12 | 575.17 / 155.12 (unchanged) |

Per term (stage 2): T1 (R's encryption error x O's data) and T7 unchanged; T2-T6 and T8 each 0.50 bit lower
(the dominant T3, T4: 25.28 -> 24.78, 25.68 -> 25.19).

## Cost, one run per cell (setting I, eps 1, n_R^max = 20,000, 4 threads per party, padding on; same machine, back to back)

| | 100k before | 100k after | 1M before | 1M after |
|---|---|---|---|---|
| O total (s) | 24.9 | 25.2 | 83.6 | 84.6 |
| O keygen (s) | 1.18 | 0.89 | 2.22 | 1.88 |
| O upload: conversion -> load (s) | 0.42 | 0.39 | 4.26 | 3.90 |
| O aggregate (s) | 4.93 | 5.05 | 17.18 | 17.75 |
| O release incl. deadline calibration and hold (s) | 0.67 | 0.74 | 0.71 | 0.83 |
| R keygen (s) | 0.93 | 0.39 | 0.92 | 0.38 |
| run end to end (s) | 31.2 | 31.5 | 104.1 | 105.2 |
| traffic (MB) | 132.81 | 132.31 | 474.93 | 474.43 |
| peak memory O / R (MB) | 803 / 365 | 788 / 365 | 2,417 / 1,735 | 2,424 / 1,734 |

Traffic: the O -> R pk share (0.5 MB, `keygen_O`) is gone; R -> O keygen stays 20.0 MB (rotation keys' b parts,
p0, 32-byte seed); releases 1.0 MB (two ring elements mod q0 each, as before). The O-total differences (+0.3 s, +1.0 s)
are within run-to-run noise (single runs; the phases the change touches all got faster); in short, the cost is
unchanged. Earlier reference (reports/eng, 2026-10-26): O 28.6 s / 91.1 s.

## Encrypted vs plaintext simulation (`encrypted_validation.json`)

50 full encrypted runs (n = 10,000 matched, register 16,384, eps 2, synthetic population, fixed data), each against the
plaintext simulation of the same mechanism (experiments/v31_eval/encrypted_spot.py):
- decrypted noise / calibrated sigma_s: stage 2 sd 1.020 (n = 3,100, mean 0.009), stage 1 sd 0.984 (n = 2,550,
  mean -0.032); A exact in every run; no run refused;
- estimates vs simulation (z over 550 coefficients): mean -0.05, sd 1.025, 5.8% beyond 1.96; given each run's lambda:
  mean -0.04, sd 1.028, 5.5%; max |z| 4.52 (run 13, which also holds the largest single noise draw, 4.1 sd of 3,100);
- lambda inside the simulation's 95% range in 48/50 runs; interval coverage 524/550 (95.3%);
- sigma_s of the encrypted runs equals the evaluation Calibrate (728.95 stage 1, 271.24 stage 2).

# Single-key CKKS (2026-12-13)

The two-party threshold CKKS key (s = s_R + s_O) was replaced by a single key that R holds (author's decision,
honest-but-curious model; implementation/DEVIATIONS.md A27). Headline numbers: [key_numbers.md](key_numbers.md).

## What changed in the protocol

- Keygen: R samples one uniform ternary s, generates pk = (-a s + e_pk, a) and the 13 EvalSum rotation keys
  (dnum 2, OpenFHE hybrid layout), every `a` from a 32-byte seed R draws (SHAKE-256), and sends (seed, p0, b) in one
  message. O generates no CKKS key material; the CRS in the public parameters and O's `keygen_O` message are gone.
- Upload: the same seeded symmetric encryption, directly under s; O rebuilds (c0, a) from the seed (no conversion).
- Aggregate: unchanged.
- Release: O re-randomizes under R's pk with fresh (u, e0, e1), adds the exact eta (same budgeted sampler, padding and
  deadline) to c0', and sends the ciphertext (c0' + eta, c1'); R decrypts with s. R's view is (c1', v - c1' s),
  v = Delta_s(D) + e_tot + eta, as before. Ledger, admission, noise law, kappa rule, sensitivities unchanged.
- B_tot / Calibrate: v_s = 2/3 and one party's e_pk and e_rk (`btot.CircuitParams.v_s`, `n_key`); T1 and T7
  unchanged, the other terms fall by up to sqrt(2); stage-2 B_tot 2^26.59 -> 2^26.10, Omega_f 0.5 bit lower, q0
  chain unchanged.

## Files

| file | what | script |
|---|---|---|
| `btot.json` | B_tot per term, Omega_f, sigma, q0 need, both designs, 100k and 1M, eps 1 and 4 | `experiments/singlekey/btot_singlekey.py` |
| `run_large_{before,after}_{A100k,A1M}_Istd_e1.json` | one full run per cell and design, back to back on an idle machine (load 4-4.5 from the runs themselves) | `experiments/singlekey/run_large_singlekey.py` (before: the same script in a checkout of commit 2f6d996) |
| `contended/` | the same four runs made first while another job loaded the machine (O total up to 270 s, PSI evaluation 10x slower); kept for the record, not used | same |
| `encrypted_validation.json` | 50 encrypted runs vs the plaintext simulation | `experiments/v31_eval/encrypted_spot.py --reps 50 --out ...` |
| `summary.json` | the numbers of key_numbers.md | (assembled from the files above) |

Machine: 4-core Xeon, 15 GB. The cost runs use the configuration of the paper's cost table
(`experiments/eng/run_large_eng.py`): cells A100k_Istd_e1 (n_bar_O = 106,496) and A1M_Istd_e1 (1,007,616), setting I,
eps 1, n_R^max 20,000, 4 OpenMP threads per party, 4 parallel entries, release padding 'auto'.

# Researcher-side publication: utility cost and membership inference

Design and guarantee: `implementation/PUBLICATION.md`. Code: `implementation/vfr/publish.py`. Experiment:
`experiments/publication/sim_publication.py` (run, mi, summarize) and `report_publication.py` (key numbers, figure).
Files here: `results.json` (all cells), `membership.json` (attack), `key_numbers.md` (tables), `publication.png/pdf`.

## Setup

Plaintext simulation of the mechanism, which is the same one as in the encrypted run: protocol releases as in
`experiments/v31_settings` (vfr/dp.py Calibrate, vfr/solve.py noise and Algorithm 6), and R's publication noise E_R
as `vfr/publish.py` adds it (`sampler='float'`; the exact sampler differs only by the 2^-40 grid). Population
`sim_core.Population(r2 = 0.5, seed = 0)` (p = 11, d_R = 4 + intercept, d_O = 6), the cohorts of
`experiments/v31_eval/sim_accuracy.py`, 200 per n, n from 100 to 100,000. Settings I and P (`vfr/dp.py` SETTINGS),
protocol eps in {1, 4} (delta 1e-9), three arms per protocol run: publication off (the protocol's own outputs),
eps_pub = 1, eps_pub = 4 (delta_pub 1e-9, f1_pub = f1 = 0.25). The arms share the protocol noise and R's unit noise,
so differences are the publication's. Setting I: the published Wald and bias-aware intervals (B = 2000 antithetic
bootstrap pairs adding both noises).

## Calibration

Sensitivity (exact, full record, Theorem S10c = the full-record SSP quantity): Delta_pub,2 = 92.67, Delta_pub,1 =
85.82 (protocol: 86.18 and 77.20). sigma_R2 = 618.4 at eps_pub = 1 and 166.6 at eps_pub = 4 (sigma_R1 = 991.8, 267.2).
The total stage-2 s.d. grows by 1.468x when eps_pub = eps (both 1 or both 4), by 1.041x at (eps, eps_pub) = (1, 4) and
by 4.11x at (4, 1).

## Results

**(a) Coverage of the published intervals (setting I).** Over all published cells with at least 50 inferred cohorts,
the Wald interval covers theta_lambda in 0.947 - 0.972 of slope coordinates (mean 0.958; nominal 1 - alpha_CI = 0.955),
the same as without publication noise; the bias-aware interval (guaranteed, sigma_bar^2 = B_y^2) covers beta* in
0.975 - 1.000 (mean 0.997). Widths: the Wald half-width is the same order as without publication noise (it measures
mechanism noise around theta_lambda, and the ridge absorbs most of it); the bias-aware interval becomes finite later
(it needs L_hat > 0): at eps = eps_pub = 1 from n ~ 50,000 (finite in 92% at 25,000) instead of n ~ 25,000, with
median half-width 0.059 vs 0.044 at 50,000 and 0.032 vs 0.026 at 100,000; at eps = eps_pub = 4 from 10,000 (vs 5,000),
0.031 vs 0.029 at 50,000.

**(b) Coefficient and prediction error.** Same total noise, same Algorithm 6, so the cost is a shift along n. At
eps = eps_pub = 1 the slope RMSE (relative to OLS) is 23.9 vs 20.0 at n = 10,000, 20.2 vs 8.6 at 25,000, 4.7 vs 3.3 at
100,000; test MSE / OLS 1.53 vs 1.37 at 10,000, 1.16 vs 1.03 at 25,000, 1.003 vs 1.001 at 100,000 (setting I; P is
similar, `key_numbers.md`). With eps_pub = 4 at eps = 1 the cost is small (20.5 vs 20.0, 9.8 vs 8.6). Publishing with a
budget much smaller than the protocol's (eps = 4, eps_pub = 1) costs a lot: R's noise then dominates (4.1x the s.d.).

**(c) Matched records needed for the same accuracy.** The switch-off size n_off = (g* + r_1)/ell grows by **1.50x**
(1.495 under I, 1.510 under P) when eps_pub = eps: g* scales with sigma_tot,2 (1.468x) and r_1 with sigma_tot,1 and
the slightly larger exact quantile (1.53x - 1.57x). Matching the excess error over OLS along the n grid gives a median
factor of 1.45 - 1.51 (coefficients and prediction, both settings), within the prior estimate 1.4 - 1.5x. eps_pub = 4
at eps = 1 costs 1.03 - 1.05x; eps_pub = 1 at eps = 4 costs 4.3x.

**(d) Membership inference by O.** O knows eta and its register, so it sees the cohort's moments over its register
exactly without publication noise, and up to E_R with it. Gaussian likelihood-ratio attack on the 35 register moments
(both published releases combined), analytic and empirical (50,000 trials per hypothesis):

| n | no publication noise: median / 99th-pct record | eps_pub = 1 | eps_pub = 4 |
|---|---|---|---|
| 25 | 0.352 / 0.898 (empirical 0.356 / 0.918) | 0.004 / 0.021 | 0.014 / 0.078 |
| 100 | 0.180 / 0.586 (0.175 / 0.596) | 0.004 / 0.021 | 0.014 / 0.077 |
| 1,000 | 0.058 / 0.204 (0.054 / 0.204) | 0.004 / 0.021 | 0.014 / 0.068 |
| 10,000 | 0.018 / 0.065 (0.018 / 0.062) | 0.004 / 0.019 | 0.011 / 0.043 |
| 100,000 | 0.006 / 0.021 | 0.003 / 0.013 | 0.005 / 0.019 |

The empirical advantages agree with the analytic formula 2 Phi(M_j / (2 sqrt n)) - 1 (M_j = 4.56 for the median
record, 16.35 at the 99th percentile) within about 2 s.e. With publication noise the advantage no longer decays like
1/sqrt(n) from a large value: it is flat at about |phi_j - mu| / (2.5 sigma_R) and is bounded for every record and
every test by the guarantee, 2 Phi(mu/2) - 1 = 0.069 (eps_pub = 1) and 0.252 (eps_pub = 4), mu = sqrt(2 rho_pub). At
n = 1,000 publication noise cuts the median record's advantage from 0.058 to 0.004 (eps_pub = 1) or 0.014 (eps_pub =
4), and an outlier's from 0.20 to 0.021 or 0.068. The attack uses only O's register moments; C and c_R (which involve
x_R, unknown to O) could add a little without noise, and the DP bound covers every test.

![figure](publication.png)

Panel (a): slope RMSE relative to OLS; (b): median half-width of the bias-aware interval where it is finite in most
cohorts; (c): attack advantage for the median record (lines analytic, points empirical +-2 s.e., dotted the
worst-case bound of the guarantee). Solid: protocol eps = 1, dashed: eps = 4.

## Reproduce

    python experiments/publication/sim_publication.py run --workers 3     # ~35 min on 3 cores (setting I inference)
    python experiments/publication/sim_publication.py mi                  # ~3 min
    python experiments/publication/sim_publication.py summarize
    python experiments/publication/report_publication.py

# Cost scaling of the single-key v3.1 protocol: plan (for review before the long runs)

Code: `experiments/cost_v2/` (this commit). Nothing in `implementation/vfr/`, `paper/`, `popets/` or `docs/` is
modified; the harness only wraps `vfr.wire.Channel` and `zk.hooks` inside the spawned party processes to record
message timestamps and the key proof's statistics. Outputs: `reports/cost_v2/raw/*.jsonl` (one record per run),
then `reports/cost_v2/` (README, key_numbers, tables, figures) from the analysis script written after the runs.

## What one end-to-end run is

The production path of `vfr.protocol.run`: R and O as two spawned OS processes, exact discrete-Gaussian noise,
budgeted sampler, release padding `'auto'`, a fresh single-run ledger, 4 OpenMP threads per party and 4 parallel
aggregation entries at O (the configuration of the old cost table), setting I, eps = 1, delta = 1e-9,
kappa = 'auto', 2 felts per PSI item, N = 2^14 (`ccommon.one_run`). Recorded per run:

* wall time per party per phase (parties' timers and phase marks: wall, process CPU over all threads, peak RSS), the
  derived phases of the old table (`experiments/large/lcommon.measured_phases_from`), O's and R's totals, run wall;
* peak RSS per party (ru_maxrss at each phase mark; the key proof's forked children separately);
* every framed message: type, direction, bytes, and fields grouped by prefix (ciphertext/key counts: `c0`/`seed`
  upload pairs, `w` PSI query ciphertexts, `S`/`Q` PSI reply ciphertexts, release `c0`/`c1`, `p0`, `rotkey`),
  the times each party called and returned from send/recv; the key proof's own bytes (it bypasses the framing);
* PSI correctness against the plaintext join (match set and positions);
* machine-wide minimum of MemAvailable during the run (both parties + harness), sampled every 0.5 s;
* machine state: 1-min load average right before the run, after a cool-down that waits until it is <= 1.5 (at most
  15 min); the external load during the run = (busy CPU-s of the machine from /proc/stat, incl. steal, minus the
  CPU-s of the harness and both parties) / wall. A run with load-before > 1.5 or external load > 1.5 is flagged
  `contended`, kept in the raw file, and re-run (up to 3 extra attempts). Only uncontended runs are analysed.
  (The run itself raises the load average to about 4-5, so the load average *during* a run is not a usable
  criterion; the external load is the share of the machine used by anything else, e.g. pdflatex.)

Timings reported: median over the uncontended repetitions of each configuration, with min/max.

## Configurations

Paper configuration ("paper"): simulation population, d_R = 4, d_O = 6 (p = 11), 'std' preprocessing,
n_R^max = 20,000 (15,000 real cohort rows, 12,000 matched), as in the old cost table.

| sweep | configurations | reps | est. wall |
|---|---|---|---|
| `nbar` | paper; n_bar_O = 16,384 / 106,496 / 303,104 / 1,007,616 / 2,007,040 / 2,506,752 / 3,006,464 (3M only if every 2.5M run left >= 6 GB available) | 5 at 16k, 3 otherwise | ~1.1 h |
| `zk` | paper; n_bar_O = 106,496 and 1,007,616; key_proof off/on interleaved (off, on, off, on, ...) | 3 each | ~0.45 h |
| `p` | n_bar_O = 106,496, n_R^max = 20,000, block-normalized synthetic data of dimension d, d_R = floor(d/2), d_O = d - d_R; p = 11, 21, 33, 65, 97, 129, 145 | 3 | ~2.0 h |
| `pcheck` | held-out (p, n_bar) points: p = 33 at 1,007,616; p = 65 at 507,904 | 2 | ~0.4 h |
| `nR` | paper at n_bar_O = 1,007,616; n_R^max = 2,000 / 10,000 / 50,000 / 100,000 / 200,000 (cohort 0.75, matched 0.6 of n_R^max); 20,000 from `nbar` | 3 | ~1.1 h |
| `wan` | paper at 106,496: unshaped TCP; emulated (rate Mbit/s, RTT ms) = (10, 20), (10, 50), (10, 100), (100, 20), (100, 50), (100, 100); with key proof at (10, 100), (100, 20) (2 reps). At 1,007,616: unshaped TCP, (10, 100), (100, 50) (2 reps) | 3 / 2 | ~1.6 h |
| offline | setting I's exact stage-1 quantiles (written by the implementation's own cache functions to `implementation/vfr/r1_quantiles.json` and `r1_quantiles_pub.json`; these cache files gain entries, nothing else in `implementation/` changes) for every new (d_A, d_O) (protocol: 10^6 Monte Carlo draws of lambda_max of a p x p matrix) and for publication's noise structure, `precompute_quantiles.py`, 4 in parallel | 1 | ~0.7 h |
| `comp` | component measurement (below) at n_bar_O = 1,007,616 and 2,007,040 (validation against e2e) and 4,005,888 and 10,002,432 | 2 each | ~1.1 h |

Total about 8.5 h of machine time (plus re-runs of contended points), run sequentially by `run_all.sh` in the
order nbar, zk, offline, p, pcheck, nR, wan, comp (logs in `experiments/_work/cost_v2/`).

Smoke tests made before this plan (not part of the results): paper configuration at 16,384 rows on the three
transports and with the key proof (9-11 s per run, PSI exact, replay identity exact); 106,496 rows (29 s; O 0.80 GB,
R 0.37 GB, as the single-key runs in `reports/singlekey`); 2,007,040 rows (150 s; O 4.3 GB, R 3.3 GB, at least
9.4 GB of the 15.7 GB still available, hence 2.5M and conditionally 3M); p = 129 and 145 at 16,384 rows (m = 2):
O's aggregation 355 s and 460 s (EvalSum dominates: 6,370 / 8,030 entries x 13 rotations), O peak 6.2 / 7.7 GB,
R 2.3 / 2.9 GB; the component benchmark at 100k rows (its PSI evaluation took 19.7 s in one run and 11.3 s in a
repeat, against 11.6 s end to end: single runs vary, hence medians and the validation against e2e).

Why these ranges. p: the papers' largest dataset has d = 128 (gas, p = 129); p = 145 is the largest p whose
|E| = d_O(d_O+1)/2 + (d_R+1)(d_O+1) + 1 released entries (8,030) still fit the 8,192 slots of one release
ciphertext, the limit of the implementation's packing (beyond it every release needs a second ciphertext; reported
as a modelled cost only). The p sweep runs at ~10^5 rows because O holds (d_R + 2) m uploaded ciphertexts of 1 MiB
(m = n_bar/8192) plus |E| entry results and masks (~0.9 MiB per entry): at p = 129 and 10^6 rows that is ~15 GB.
n_bar: the end-to-end runs hold both parties on one 15 GB machine; at 10^6 rows O peaks at ~2.4 GB and R at ~1.7 GB,
so 2.5M is the largest size that fits with margin (checked by the 2M run first: if O + R + harness at 2M exceed
8.5 GB, 2.5M is dropped). n_R^max: 200,000 is ten times the papers' configuration (20 cuckoo tables).

## Component measurement at 4M and 10^7 rows (`comp_bench.py`)

An end-to-end run at 10^7 rows needs ~15 GB at O alone (7.3 GB of loaded upload, plus the received frame and its
slices) and ~10 GB at R, so it cannot run here. `comp_bench.py` runs both parties' library calls in protocol order in
ONE process, with the same functions, arguments and thread settings as `party_o.py` / `party_r.py`, and streams the
upload (each seeded ciphertext is loaded by O right after R makes it). It measures every phase's wall time, CPU time
and the process's peak RSS, and computes the bytes on the wire from the sizes of the objects that would be sent. It
does not measure the transport, the parties' overlap, or end-to-end memory. It is validated against the end-to-end
runs at 1M and 2M (phase by phase), and labelled "component measurement" in every table.

## Key proof and publication noise

* key_proof: paired e2e runs (off/on interleaved) at 106k and 1M rows; incremental wall time per party, bytes, peak
  memory (incl. the proof's forked process), and end-to-end; under WAN at 106k for two conditions.
* Publication noise (`vfr/publish.publish_from_run`, R only, no communication): after the runs of `p` (every p),
  `pcheck` and `nbar` (106k, 1M), on R's actual output: 1 cold call (which would compute the exact-mode quantile of
  the published noise structure if it were not cached; precomputed offline) and 3 timed calls; reported as R's
  incremental time, plus the offline quantile's time from `precompute_quantiles.py`.

## WAN

`tc netem` does not work here (iproute2 installs, but the kernel has no `sch_netem`; `tbf` works but gives no delay),
so the WAN runs use a userspace link emulator (`shaper.py`): per direction a FIFO link of the given rate with an
unbounded queue and one-way delay RTT/2, between two loopback TCP connections (TCP_NODELAY). Labelled "emulated
(userspace link emulator)", never "measured on a WAN". The unshaped TCP runs separate the emulator's own overhead.

All other conditions are modelled by `wan_model.py`: a trace-driven replay of each LAN run (measured compute
segments of each party between its message calls; each message serialized FIFO at the link rate and delivered RTT/2
after its last bit; the key proof as a block of measured duration + bytes/rate + zk_rounds x RTT). With infinite rate
and zero RTT the replay reproduces the measured run exactly (checked). Validation (pre-specified): replay of the
LAN runs of the same configuration vs the emulated runs; target |model/emulated - 1| <= 10% for the end-to-end time.
Modelled grid: rate 10 / 50 / 100 / 1000 Mbit/s x RTT 20 / 50 / 100 ms, for every LAN configuration and for the
10^7 extrapolation; labelled "modelled".

## Fits and extrapolation (pre-specified)

Per phase, on the medians of the uncontended runs, weighted least squares with weights 1/y^2 (relative error),
non-negative coefficients; m = ceil(n_bar/8192), T = PSI tables(n_R^max), alpha = PSI partitions(n_bar),
|E| = released entries, n_rel = releases:

| phase | model |
|---|---|
| O.oprf_self, O.psi_preprocess, O.setup | a + b n_bar |
| O.oprf_requests, R.oprf | a + b n_R^max |
| O.psi_eval, O.psi_sanitize, R.psi_bfv | T (a + b alpha) |
| O.upload_convert, R.upload_encrypt | a + b (d_R + 2) m |
| O.aggregate | a + |E| (b m + c) |
| O.release, R.release, keygen | a + b n_rel (constant within a sweep) |
| peak RSS O, R | a + b n_bar + c (d_R + 2) m + e |E| |
| bytes per message type | exact linear count in m, T, alpha, n_R^max (equals the transcripts) |
| run wall | a + b (O_total + R.upload_encrypt + R.oprf + R.psi_bfv) |

Hold-out validation:
* n_bar: fit on 16k-1M; predict 2M, 2.5M (e2e) and 4M, 10^7 (component measurements).
* p: fit O.aggregate's (b, c) on the `nbar` sweep (p = 11, varying m) and `p` at p <= 65; predict p = 97, 129, 145
  (m = 13) and `pcheck` (p = 33 at m = 123; p = 65 at m = 62).
* n_R^max: fit on 2k-50k; predict 100k and 200k.
Target: every phase of >= 2 s within 25%, O's total and the run within 15%. The result is reported whatever it is;
a failed target is reported as such, the model is then refitted on all points and labelled accordingly.
Final numbers at 10^7: component measurement (compute per phase, bytes exact) and the refitted e2e model (run wall,
O/R totals, peak memory), each labelled; WAN at 10^7 from the replay model applied to the extrapolated phases.

## Report (after the runs)

`reports/cost_v2/`: README.md, key_numbers.md (every number with file and JSON path), summary.json, raw JSONL,
tables (markdown + LaTeX snippets for the papers; old threshold-era rows from `reports/large` and
`reports/singlekey` next to the new single-key rows where the configuration is the same: 106k / 303k / 1M,
n_R^max 20k and 100k), figures (phases vs n_bar with extrapolation, vs p, vs n_R^max, bytes per message, WAN
emulated vs modelled, modelled WAN grid). Then the full test suite (`cd implementation && python -m pytest -q`).

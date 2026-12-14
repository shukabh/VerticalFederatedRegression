# Cost of the single-key v3.1 protocol as it scales (2026-12-14)

Measured cost of the single-key protocol (R holds the only CKKS key; DEVIATIONS A27) as it scales in the number of
features p, R's maximum cohort n_R^max, O's padded register n_bar_O (up to 10^7) and network conditions, plus the
incremental cost of the key well-formedness proof and of researcher-side publication noise. Plan and its dated
amendment (made after the independent review, before any counted data): [PLAN.md](PLAN.md). Every headline number
with its file and JSON path: [key_numbers.md](key_numbers.md). Everything below is computed by
`experiments/cost_v2/analyze.py` from `raw/*.jsonl`.

Machine: 4-core Xeon @ 2.8 GHz, 15.7 GB RAM, nothing else running during the sweep. Code: implementation at
`f9c7c68` (unchanged), measurement scripts at `ac61b56` (code-version hash `1c771270` in every configuration id).
Configuration of every run: the production path (two spawned processes, exact noise, budgeted sampler, release
padding 'auto', fresh single-run ledger), setting I, eps = 1, delta = 1e-9, kappa 'auto', N = 2^14, 4 OpenMP threads
per party, 4 parallel aggregation entries at O. "Paper configuration": d_R = 4, d_O = 6 (p = 11), n_R^max = 20,000
(15,000 cohort rows, 12,000 matched). Timings are medians of 3 repetitions (5 at 16k, 2 for some WAN cells).

## Data quality

* 108 end-to-end runs, all counted: none contended (load average before <= 1.5 after the cool-down, external load
  during the run <= 0.5: the largest was 0.15), no errors, no refusals, PSI exact (match set and positions) in every
  run (`summary.json: run_counts`). 10 component runs, all uncontended (external load <= 0.11), PSI exact.
* Spread: the end-to-end time of the 3 repetitions of a cell lies within +-4% of the median in most cells; the widest
  are 2.0M (159-175 s), p = 129 (509-560 s) and p = 145 (581-628 s) (`tables/*.md` give medians, `summary.json` min/max).
* Peak memory is each party's own VmHWM (the review found that `ru_maxrss` of a spawned child starts at the
  parent's peak). At the sizes of the old tables the two agree (old 2,332 / 1,732 MB at 1M vs 2,424 / 1,735 MB now),
  so the old memory rows were not inflated by the harness.
* Phases contain no waiting for the other party (amendment item 3). O's setup (shuffle, Calibrate, PSI checks) is
  not a phase of the old table and is not in "O total"; it is inside the end-to-end time (2.1 s at 1M, 22.8 s at
  10^7 in the component runs).

## 1. Register size n_bar_O (paper configuration)

| n_bar_O | run (s) | O total (s) | R total (s) | O peak / R peak (MB) | machine used (GB) | traffic (MiB) | source |
|---|---|---|---|---|---|---|---|
| 16,384 | 13.7 | 9.1 | 4.5 | 560 / 275 | 0.78 | 88.3 | measured e2e |
| 106,496 | 27.2 | 21.6 | 5.6 | 775 / 366 | 1.01 | 132.3 | measured e2e |
| 303,104 | 38.0 | 30.1 | 7.1 | 1,064 / 664 | 1.52 | 204.3 | measured e2e |
| 1,007,616 | 92.3 | 72.6 | 14.0 | 2,424 / 1,735 | 3.39 | 474.4 | measured e2e |
| 2,007,040 | 169.3 | 134.7 | 23.5 | 4,337 / 3,258 | 5.61 | 856.6 | measured e2e |
| 2,506,752 | 209.6 | 166.9 | 27.5 | 5,295 / 4,016 | 6.55 | 1,047.6 | measured e2e |
| 3,006,464 | 233.1 | 183.4 | 30.4 | 6,177 / 4,774 | 7.65 | 1,234.7 | measured e2e |
| 4,005,888 | -- | 245.0 | 41.2 | 4,111 (one process, streamed upload) | -- | 1,617 | component measurement |
| 10,002,432 | -- | 592.7 | 95.8 | 9,649 (one process, streamed upload) | -- | 3,889 | component measurement |
| 4,005,888 | 276 | 228 | 39 | 8,060 / 6,286 | -- | -- | e2e model, EXTRAPOLATED |
| 10,002,432 | 652 | 541 | 91 | 19,320 / 15,363 | -- | -- | e2e model, EXTRAPOLATED |

"run" = from the first party's start to the last party's end (the harness's own wall adds 1-2 s of process start).
Per phase at 1M: O's OPRF over its register 16.5 s, PSI preprocessing 14.9 s, PSI evaluation 15.2 s,
sanitization 5.5 s, upload loading 3.2 s, aggregation 16.3 s, releases 0.23 s, key loading 0.14 s; R's upload
encryption 8.4 s (`tables/nbar.md`). O's work is linear in n_bar_O from about 300k rows on; below, the
PSI evaluation (fixed per cuckoo table) dominates.

**10^7 rows.** An end-to-end run at 10^7 does not fit here: the fitted memory model gives O 19.3 GB and R 15.4 GB
(EXTRAPOLATED; O holds the received upload frame, its slices and the 7.3 GB of loaded ciphertexts; R its blobs and
the frame), against 15.7 GB for the whole machine. The component measurement (`experiments/cost_v2/comp_bench.py`:
both parties' library calls in protocol order in one process, upload streamed, same functions and threads) ran at
4M and 10^7. Its phases agree with the end-to-end runs at 1M and 2M within 12% for every phase of >= 2 s except
O's PSI preprocessing at 1M (1.20) and upload loading at 2M (0.87); O's total within 7% (1.07, 0.98)
(`summary.json: comp_vs_e2e`). At 10^7, O's computation is 593 s (OPRF 169 s, PSI preprocessing 163 s,
aggregation 137 s, PSI evaluation 46 s, sanitization 39 s, upload loading 31 s) and R's 96 s (upload encryption
86 s). The end-to-end time at 10^7 is estimated at about 650-750 s (11-12.5 min): 652 s from the e2e model refitted
on all end-to-end points (EXTRAPOLATED), 688 s from the component phases on the critical path (O total + R's upload
encryption, OPRF and link work; this sum is within 1% of the measured e2e time at 1M and 9% below it at 2M).
Traffic at 10^7: 3,889 MiB, of which the upload 3,663 MiB (exact sizes; the component runs' computed bytes equal the
e2e transcripts to 0.02% at 1M and 2M).

## 2. Number of features p (n_bar_O = 106,496, n_R^max = 20,000, d_R = floor((p-1)/2))

| p | entries | run (s) | O aggregate (s) | O total (s) | R total (s) | O / R peak (MB) | traffic (MiB) | publication (s) |
|---|---|---|---|---|---|---|---|---|
| 11 | 57 | 29.5 | 4.4 | 22.6 | 6.7 | 776 / 393 | 139.3 | 0.10 |
| 21 | 187 | 38.3 | 14.5 | 31.2 | 7.0 | 968 / 529 | 171.8 | 0.15 |
| 33 | 442 | 62.6 | 34.6 | 53.7 | 8.2 | 1,272 / 693 | 210.8 | 0.39 |
| 65 | 1,650 | 159.3 | 129.0 | 147.2 | 10.2 | 2,695 / 1,127 | 314.9 | 1.35 |
| 97 | 3,626 | 326.5 | 289.4 | 309.1 | 12.9 | 4,795 / 1,768 | 418.9 | 3.22 |
| 129 | 6,370 | 551.1 | 509.2 | 529.9 | 13.6 | 7,572 / 2,783 | 522.9 | 5.43 |
| 145 | 8,030 | 612.4 | 569.4 | 588.9 | 14.7 | 9,214 / 3,383 | 574.9 | 7.49 |
| 33 at 1,007,616 | 442 | 193.0 | 104.4 | 158.0 | 26.9 | 5,178 / 4,786 | 1,213 | 0.33 |
| 65 at 507,904 | 1,650 | 294.0 | 226.9 | 262.5 | 24.6 | 5,784 / 4,568 | 1,152 | 1.36 |

The aggregation is |E| entries x (m products + one EvalSum of 13 rotations); its cost per entry is about 0.08 s at
m = 13 (EvalSum dominates), so O's time grows as p^2: p = 129 (the papers' largest dataset, gas, d = 128) takes
9.2 min, p = 145 (the largest p whose entries fit one release ciphertext) 10.2 min. O's memory grows with the entry
results and masks (~1 MB per entry): 9.2 GB at p = 145, the largest point that fits this machine at 10^5 rows.
Beyond p = 145 the implementation would need a second release ciphertext (not implemented; not measured).
Traffic grows only through R's upload ((d_R + 2) m seeded ciphertexts) and the extra release.

Offline, public precomputation for setting I at a new p (once per (d_A, d_O, alpha_L)): the exact stage-1
quantile (10^6 Monte Carlo draws) took 235 s at p = 65, 502 s at p = 97 and 1,116 s at p = 145, and the published
release's quantile 9 s (p = 11) to 1,253 s (p = 145) (`summary.json: offline`; 4 items ran in parallel, wall ~ CPU).
The protocol quantiles for p = 11, 21, 33 and 129 were already in the repository's cache and were not re-timed.

## 3. R's maximum cohort n_R^max (paper configuration, n_bar_O = 1,007,616)

| n_R^max | cuckoo tables | run (s) | O total (s) | O PSI eval / sanitize (s) | R OPRF (s) | traffic (MiB) |
|---|---|---|---|---|---|---|
| 2,000 | 1 | 70.3 | 55.5 | 6.3 / 2.3 | 0.3 | 438.8 |
| 10,000 | 1 | 75.9 | 59.2 | 6.6 / 2.2 | 1.5 | 439.3 |
| 20,000 | 2 | 92.3 | 72.6 | 15.2 / 5.5 | 3.5 | 474.4 |
| 50,000 | 5 | 110.3 | 87.9 | 29.3 / 10.8 | 7.9 | 579.9 |
| 100,000 | 10 | 164.1 | 134.9 | 62.1 / 23.6 | 15.9 | 755.7 |
| 200,000 | 20 | 270.3 | 224.3 | 125.9 / 44.7 | 31.8 | 1,107 |

The PSI evaluation and sanitization grow with the number of cuckoo tables (about 6.3 + 2.2 s per table at 1M rows),
the OPRF with n_R^max; memory hardly changes (O 2,421-2,436 MB).

## 4. Network

`tc netem` is not available in this container (the kernel has no `sch_netem`), so WAN conditions were EMULATED by a
userspace link emulator (`experiments/cost_v2/shaper.py`: FIFO link of the given rate, unbounded queue, one-way
delay RTT/2, between two loopback TCP connections with TCP_NODELAY; no loss, no congestion control). Unshaped TCP
costs 0.7 s (106k) and 4 s (1M) over the socketpair LAN runs.

| n_bar_O | link (emulated) | key proof | run, emulated (s) | trace-replay model (s) | model / emulated |
|---|---|---|---|---|---|
| 106,496 | 10 Mbit/s, 20 / 50 / 100 ms | off | 136.7 / 137.1 / 138.6 | 137.4 / 137.6 / 137.9 | 1.005 / 1.003 / 0.994 |
| 106,496 | 100 Mbit/s, 20 / 50 / 100 ms | off | 39.2 / 40.7 / 41.0 | 38.0 / 38.1 / 38.4 | 0.968 / 0.936 / 0.938 |
| 106,496 | 10 Mbit/s, 100 ms | on | 171.8 | 172.5 | 1.004 |
| 106,496 | 100 Mbit/s, 20 ms | on | 42.3 | 42.6 | 1.007 |
| 1,007,616 | 10 Mbit/s, 100 ms | off | 495.0 | 489.9 | 0.990 |
| 1,007,616 | 100 Mbit/s, 50 ms | off | 137.4 | 131.9 | 0.960 |

The trace-replay model (`wan_model.py`: each party's measured compute between its message calls, messages
serialized at the link rate and delivered RTT/2 after their last bit) is within 7% of every emulated condition
(pre-specified target 10%). The run is bandwidth-bound: the critical path carries almost every byte (R's 20 MB keys,
49 MB PSI query, the upload), while the paper configuration has only 10-12 framed message direction changes (more with more cuckoo tables: 48 at n_R^max = 200k), so RTT between 20 and 100 ms
changes the run by at most 2 s. The key proof's own rounds are negligible end to end: fitting `zk_rounds` gives 0
(grid step 5) on both emulated conditions; its block grew from 1.2 s on LAN to 52 s at 10 Mbit/s mostly because its
traffic (39.6 MiB) and R's preceding 20 MB key message share the link.
MODELLED run time for other links (`tables/wan_modelled.md`; replay of the LAN runs):

| n_bar_O | LAN | 10 Mbit/s | 50 Mbit/s, 50 ms | 100 Mbit/s | 1 Gbit/s, 20 ms |
|---|---|---|---|---|---|
| 106,496 | 27 s | 137-138 s | 49 s | 38 s | 28 s |
| 1,007,616 | 92 s | 489-490 s | 172 s | 132 s | 96 s |
| 3,006,464 | 233 s | 1,268 s | 440 s | 336 s | 244 s |
| 10,002,432 (MODELLED + EXTRAPOLATED) | 652 s | 3,933 s | 1,308 s | 980 s | 685 s |

(10^7: the extrapolated LAN run plus a per-condition fit of the replayed WAN extra time on upload bits / rate over
the n_bar sweep, slope 1.04-1.05, max relative residual 7-10% at 10-100 Mbit/s and up to 29% at 1 Gbit/s, where
the extra is small; `tables/wan_extrapolated.md`.)

## 5. Key proof and publication noise

* **Key proof** (paired, off/on interleaved, 3 + 3 runs per size, LAN): +39.6 MiB of traffic (41,546,803 bytes,
  the proof's own, unframed), +1.1-1.3 s in R's key generation and +1.2-1.3 s in O's key phase (the proof itself
  0.6-0.7 s per party), O's and R's CPU unchanged within noise. End to end: -0.4 s at 106k and +2.4 s at 1M,
  i.e. within the run-to-run spread. Peak memory of the parties unchanged; the proof's forked process adds at most
  ~310 MB (ru_maxrss of the child, an upper bound that includes pages shared at fork). Over WAN it costs its
  bytes/rate: +33 s at 10 Mbit/s, +3 s at 100 Mbit/s (`tables/zk.md`, `wan_emulated.md`).
* **Publication noise** (R only, no communication; `vfr/publish.publish_from_run` on the run's own output, median of
  3 calls): 0.05-0.10 s at p = 11, 0.39 s at p = 33, 1.35 s at p = 65, 5.4 s at p = 129, 7.5 s at p = 145, about
  the same as the protocol's own solve (bootstrap intervals) and independent of n_bar_O (`tables/publication.md`).
  Its offline exact-mode quantile is a one-off public computation (above).

## 6. Old (threshold-key) vs new (single-key) rows

`tables/old_vs_new.md` / `.tex` put the old numbers (reports/large: threshold key, single-threaded OPRF, mean of 3;
reports/singlekey "before": threshold key, parallel OPRF, one run) next to the new medians at 106k, 303k, 1M and 1M
with n_R^max = 100k. With the same phase definitions as the old tables, O's total is 23.0 / 31.6 / 74.8 / 139.7 s
(old, single-threaded OPRF: 34.5 / 56.6 / 151.9 / 270.5 s; old, parallel OPRF: 24.9 / -- / 83.6 / --), and the run
28.1 / 38.9 / 93.6 / 165.4 s (old: 41.9 / 66.8 / 178.5 / 312.6 s; parallel OPRF: 31.2 / -- / 104.1 / --). Most of
the difference to the single-threaded rows is the parallel OPRF; the rest is the single key and run-to-run variation
between days (the paired single-key comparison in reports/singlekey found no difference beyond noise). Traffic falls
by 0.5 MiB (O's former key share). The old table's `O.keygen` included waiting for R and `O.oprf_requests` was CPU
time, so "no waiting" totals are 1.4-4.8 s lower than the old-definition totals.

## 7. Models and validation

Pre-specified per-phase models (PLAN.md), fitted (non-negative, relative-error weights) on the n_bar sweep up to 1M,
the p sweep up to p = 65 and the n_R^max sweep up to 50k; held out: 2M-3M, p = 97-145, the two pcheck points,
n_R^max = 100k and 200k, and the component runs at 4M and 10^7. **130 of 138 checks pass** (phase >= 2 s within
25%, O total and run within 15%). Failures: O's PSI evaluation in 6 cells (ratios 0.66-1.88) and the run time at
n_R^max = 100k / 200k (1.16, 1.18). O's total at 4M and 10^7 is predicted to 0.99 and 0.98 of the component
measurement. The PSI-evaluation model T (a + b alpha) misses that the cost of the powers scales with the PSI degree
D (26 at 16k rows, 64 from 100k on); a POST-HOC model T (a D + b alpha D), not pre-specified, passes 137 of 138
(R's PSI decoding at 10^7: 0.75). The refitted model used for the 10^7 extrapolation uses the post-hoc PSI term.
The run-time failure at large n_R^max: R's growing OPRF partly overlaps O's work, which the additive wall model does
not capture (the trace replay does).

## Files

| file | what |
|---|---|
| `PLAN.md` | plan and the 2026-12-14 amendment |
| `raw/{nbar,zk,p,pcheck,nR,wan}.jsonl` | one record per end-to-end run (phases, marks, events with timestamps, bytes and ciphertext counts per message, peak RSS, load) |
| `raw/comp.jsonl`, `raw/offline.jsonl` | component runs; offline quantile timings |
| `summary.json` | medians/min/max per configuration, fits, validation, component vs e2e, extrapolation, WAN |
| `key_numbers.md` | every headline number with file and JSON path |
| `tables/*.md`, `tables/old_vs_new.tex`, `tables/scaling.tex` | tables (LaTeX snippets for the papers; nothing in paper/ or popets/ was edited) |
| `figures/cost_nbar.png`, `cost_p.png`, `cost_nR.png`, `wan_validation.png`, `traffic_messages.png` | figures |

Scripts: `experiments/cost_v2/` (`run_all.sh`, `run_sweep.py`, `ccommon.py`, `shaper.py`, `wan_model.py`,
`comp_bench.py`, `precompute_quantiles.py`, `analyze.py`, `key_numbers.py`). The offline step added entries to
`implementation/vfr/r1_quantiles.json` and `r1_quantiles_pub.json` (caches written by the implementation's own
functions).

## Test suite

`cd implementation && python -m pytest -q` (no -x), after the runs: **220 passed, 1 failed** in 217 s. The failure is
`tests/test_zk_keys.py::test_protocol_hooks_refuse_malformed_share`, in its honest-key case (O's verifier returned
False for the unmodified keys, `assert (False == True)` at line 376). It is intermittent: re-run alone it passed 6 of 6
times and failed 3 of 80. The test generates fresh honest keys at N = 2^10 with `strict=False`, so R does not
regenerate keys that miss the proof's bounds; a plausible cause (not verified) is the Hamming-weight bound
HW(s) <= 0.7 N, which a uniform ternary s of length 1,024 exceeds with probability of about 1%. Nothing in
`implementation/` was changed by this work except the two quantile caches.

# Cost of the one-release protocol: partial sweep

`raw_partial_onerelease.jsonl` is the raw log of a cost sweep of the one-release protocol. It is copied unchanged
(sha256 `cc95fd9e...faaf21`) from the uncommitted file `reports/cost_v2/raw/onerelease.jsonl` of the worktree
`agent-ac8705d5f598746de`.

The sweep did not finish. A container restart interrupted it, and the user then stopped it. The log therefore has
1 or 2 repetitions per cell instead of the planned number.

Contents (19 end-to-end runs; setting I, eps = 1, delta = 1e-9, kappa 'auto', N = 2^14; both parties on one
machine, connected by a local socket pair; 4 threads per party; 15.7 GiB RAM as recorded in `mem_before`; no run is
flagged `contended`):

* Two code versions, visible in the configuration ids: `aba14f1d` (15 runs) and the later `3d0968af` (4 runs). Do not
  pool the two versions within a cell.
* `releases = one` is the one-release protocol. Records with `releases = two` belong to another design and are not
  used by the paper.
* Paper configuration: d_R = 4, d_O = 6 (p = 11), n_R^max = 20,000, 12,000 matched records; n_bar_O = 106,496,
  1,007,616 and 3,006,464 padded register rows. Also p = 129 at n_bar_O = 106,496 (version `aba14f1d` only). At
  p = 129, y'y is not free, so the run has a separate y'y release (`calibration.n_rel = 2`).

| version | n_bar_O | p | one-release runs |
|---|---|---|---|
| aba14f1d | 106,496 | 11 | 2 |
| aba14f1d | 1,007,616 | 11 | 2 |
| aba14f1d | 3,006,464 | 11 | 2 |
| aba14f1d | 106,496 | 129 | 2 |
| 3d0968af | 106,496 | 11 | 1 |
| 3d0968af | 1,007,616 | 11 | 1 |

`python3 summarize.py` prints, per version and cell, the medians over the one-release runs of: wall time, CPU time
per party, traffic, peak memory per party, and time and traffic per protocol phase. The phases are setup (keys),
link (OPRF and PSI), upload, aggregate and release.

| n_bar_O | source | O total (s) | R total (s) | O.oprf_self | O.psi_preprocess | O.psi_eval | O.psi_sanitize | O.upload_convert | O.aggregate | R.upload_encrypt | run (s) | peak (MB) | traffic (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,007,616 | component, measured (2 reps) | 77.8 | 13.5 | 18.5 | 17.8 | 15.1 | 5.1 | 3.0 | 17.5 | 8.4 | -- | 1,328 (one process) | 474.3 |
| 2,007,040 | component, measured (2 reps) | 132.1 | 22.9 | 35.2 | 32.1 | 19.5 | 9.0 | 6.2 | 29.3 | 17.2 | -- | 2,272 (one process) | 856.4 |
| 4,005,888 | component, measured (3 reps) | 245.0 | 41.2 | 66.5 | 63.5 | 27.1 | 18.5 | 12.1 | 57.4 | 33.6 | -- | 4,111 (one process) | 1,617 |
| 10,002,432 | component, measured (3 reps) | 592.7 | 95.8 | 168.7 | 163.3 | 46.3 | 38.9 | 30.7 | 137.0 | 85.5 | -- | 9,649 (one process) | 3,889 |
| 1,007,616 | e2e model (fit) | 68.4 | 13.3 | 16.7 | 14.1 | 13.4 | 4.9 | 3.1 | 15.5 | 8.1 | 84.2 | O 2,430 / R 1,747 | -- |
| 2,007,040 | e2e model (fit) | 122.3 | 22.0 | 33.2 | 28.1 | 18.1 | 8.7 | 6.1 | 27.5 | 16.1 | 148.9 | O 4,306 / R 3,260 | -- |
| 4,005,888 | e2e model, EXTRAPOLATED | 228.1 | 39.3 | 66.0 | 56.2 | 26.3 | 15.3 | 12.2 | 51.5 | 32.2 | 276.0 | O 8,060 / R 6,286 | -- |
| 10,002,432 | e2e model, EXTRAPOLATED | 541.1 | 90.6 | 164.6 | 140.3 | 48.6 | 33.3 | 30.4 | 123.3 | 80.3 | 652.4 | O 19,320 / R 15,363 | -- |

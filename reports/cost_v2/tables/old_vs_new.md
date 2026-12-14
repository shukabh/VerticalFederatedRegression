|  | 106,496 | 303,104 | 1,007,616 | 1,007,616 (n_R^max 100k) |
|---|---|---|---|---|
| O total, threshold key, 1-thread OPRF (old, s) | 34.5 | 56.6 | 151.9 | 270.5 |
| O total, threshold key, parallel OPRF (old, s) | 24.9 | -- | 83.6 | -- |
| O total, single key (new, old phase definitions, s) | 23.0 | 31.6 | 74.8 | 139.7 |
| O total, single key (new, no waiting, s) | 21.6 | 30.1 | 72.6 | 134.9 |
| run end to end, threshold, 1-thread OPRF (old, s) | 41.9 | 66.8 | 178.5 | 312.6 |
| run end to end, threshold, parallel OPRF (old, s) | 31.2 | -- | 104.1 | -- |
| run end to end, single key (new, s) | 28.1 | 38.9 | 93.6 | 165.4 |
| O CPU, all threads, threshold 1-thread OPRF (old, s) | 77.9 | 108.7 | 256.2 | 549.9 |
| O CPU, all threads, single key (new, s) | 70.2 | 93.6 | 214.0 | 411.3 |
| peak RSS O, old (ru_maxrss, may be floored by the harness, MB) | 761.1 | 990.0 | 2,332 | 2,337 |
| peak RSS R, old (ru_maxrss, may be floored by the harness, MB) | 362.4 | 659.7 | 1,732 | 1,790 |
| peak RSS O, new (VmHWM, MB) | 774.8 | 1,064 | 2,424 | 2,429 |
| peak RSS R, new (VmHWM, MB) | 365.9 | 663.5 | 1,735 | 1,789 |
| traffic, threshold (old, MiB) | 132.8 | 204.8 | 474.9 | 756.2 |
| traffic, single key (new, MiB, incl. 8-byte frame prefixes) | 132.3 | 204.3 | 474.4 | 755.7 |

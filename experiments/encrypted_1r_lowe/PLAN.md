# Low-epsilon extension of the one-release encrypted validation: plan

The plan of record is the pre-registration, `reports/encrypted_1r_lowe/PREREGISTRATION.md`, committed before any
counted run. The driver is `encrypted_1r_lowe.py`, a thin layer over the closed study's
`experiments/encrypted_1r/encrypted_1r.py` (imported, never modified; same run loop, guards, comparator, replays,
statistics and verdicts). The launcher is `launch.sh`.

Why a sibling study and not new rows in `reports/encrypted_1r/`: that study is closed and pre-registered; its raw
files, `results.json` and `PREREGISTRATION.md` stay untouched. Every output of this extension goes to
`reports/encrypted_1r_lowe/` (counted) or `experiments/_work/encrypted_1r_lowe/` (smoke, logs).

Generator: these runs use the exact sampler with the ChaCha20 block-counter fix (`implementation/DEVIATIONS.md`
A31), which the closed study did not have (it had one counter-overflow crash of O in 380 runs, retried per its
pre-registration). The fix changes no distribution.

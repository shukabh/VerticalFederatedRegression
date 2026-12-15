#!/usr/bin/env bash
# Code checks of the rescale study before the counted run (PREREGISTRATION.md, "Code checks"); not evidence.
#   bash experiments/onerelease_rescale/smoke.sh            # all three; logs reports/onerelease_rescale/smoke_log_*.txt
# (a) rescaling OFF, the closed study's seeds: R cells and B datasets reproduce reports/onerelease_stats exactly;
# (b) rescaling ON, smoke seeds (base 20261298): R and B on a few datasets, the recheck path, report_rs integrity;
# (c) sigma on B, C drops by the predicted factor.  Smoke files only (smoke_*); the counted files are never written.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=reports/onerelease_rescale
S=experiments/onerelease_stats
C=experiments/onerelease_rescale/smoke_checks.py
W="${WORKERS:-2}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ONEREL_STUDY=rescale
unset ONEREL_STREAM ONEREL_TEST_RECHECK
rm -rf experiments/_work/onerelease_rescale/smoke_*            # smoke cells only: always recomputed
# (a) closed seeds, rescaling off: 3 separate-mode and 3 joint-mode cells (R), 5 datasets (B, 50 draws)
RC="housing:8 stock:1 yacht:1 airfoil:8 fertility:2 servo:4"
( export ONEREL_SEEDS=onerel ONEREL_SMOKE=1
  nice -n 19 python $S/real_coverage_1r.py run --workers "$W" --cells $RC
  python $S/real_coverage_1r.py summarize --cells $RC ) > $LOG/smoke_log_repro_onerel_R.txt 2>&1
( export ONEREL_SEEDS=onerel ONEREL_SMOKE=1
  nice -n 19 python $S/baselines_1r.py run --workers "$W" --datasets housing yacht servo airfoil stock
  python $S/baselines_1r.py summarize ) > $LOG/smoke_log_repro_onerel_B.txt 2>&1
python $C repro > $LOG/smoke_log_check_repro.txt 2>&1; echo "check (a) exit $?"
# (b) rescaling on, smoke seeds
RS=$(for d in housing airfoil stock gas; do for e in 0.5 1 2 4 8; do echo -n "$d:$e "; done; done)
( export ONEREL_SMOKE=1
  nice -n 19 python $S/baselines_1r.py run --workers "$W" --draws 5 --datasets housing airfoil stock pol gas
  python $S/baselines_1r.py summarize ) > $LOG/smoke_log_B.txt 2>&1
( export ONEREL_SMOKE=1
  nice -n 19 python $S/real_coverage_1r.py run --workers "$W" --datasets housing airfoil stock gas --reps 40 --reps-gas 4
  python $S/real_coverage_1r.py summarize --cells $RS ) > $LOG/smoke_log_R.txt 2>&1
( export ONEREL_SMOKE=1 ONEREL_TEST_RECHECK=1                  # the recheck path: any flagged cell is a candidate
  nice -n 19 python $S/real_coverage_1r.py recheck --workers "$W"
  python $S/real_coverage_1r.py summarize --cells $RS ) > $LOG/smoke_log_R_testrecheck.txt 2>&1
python $C smoke > $LOG/smoke_log_check_smoke.txt 2>&1; echo "check (b) exit $?"
# (c)
python $C sigma > $LOG/smoke_log_check_sigma.txt 2>&1; echo "check (c) exit $?"
python experiments/onerelease_rescale/seeds_check.py > $LOG/smoke_log_seeds.txt 2>&1; echo "seed check exit $?"

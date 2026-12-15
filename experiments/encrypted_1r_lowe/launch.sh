#!/usr/bin/env bash
# Launch the low-epsilon extension of the one-release encrypted validation
# (reports/encrypted_1r_lowe/PREREGISTRATION.md) on at most two busy cores.  Modelled on experiments/encrypted_1r/launch.sh.
#   lane A: the encrypted chain I05 (160) ; I1 (160), one protocol run at a time (two processes, ~1 core).
#           Each configuration runs whether or not the previous one exited cleanly (a crash of one run is logged and
#           retried by the driver; a configuration that stops must not stop the other).
#   lane B: the plaintext comparator (10,000 per configuration), single-threaded
#   then:   summarize (after both lanes)
# Logs go to experiments/_work/encrypted_1r_lowe/.  Refuses to start with uncommitted tracked changes, without a
# tracked pre-registration, or while another launch holds the lock.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "uncommitted tracked changes; commit first" >&2; exit 1
fi
if ! git ls-files --error-unmatch reports/encrypted_1r_lowe/PREREGISTRATION.md >/dev/null 2>&1; then
    echo "reports/encrypted_1r_lowe/PREREGISTRATION.md is not a tracked file: commit the plan first" >&2; exit 1
fi
LOG=experiments/_work/encrypted_1r_lowe
mkdir -p "$LOG"
exec 9> "$LOG/.launch.lock"
if ! flock -n 9; then
    echo "another launch is running (lock $LOG/.launch.lock)" >&2; exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
S=experiments/encrypted_1r_lowe/encrypted_1r_lowe.py
python $S seeds > "$LOG/seeds.log" 2>&1 || { echo "seed check failed (see $LOG/seeds.log)" >&2; exit 1; }
echo "$(date '+%F %T') $(git rev-parse HEAD)" >> "$LOG/launch_head.txt"
( set +e     # set -e is inherited by subshells: without this a failed I05 would skip I1
  python $S run --cfg I05 --reps 160; echo "I05 exit $?"
  python $S run --cfg I1 --reps 160;  echo "I1 exit $?" ) >> "$LOG/chain.log" 2>&1 &
A=$!
( set +e
  python $S plain --cfg I05 --reps 10000; echo "plain I05 exit $?"
  python $S plain --cfg I1 --reps 10000;  echo "plain I1 exit $?" ) >> "$LOG/laneB.log" 2>&1 &
B=$!
set +e
wait $A; echo "chain exit $?" >> "$LOG/chain.log"
wait $B; echo "lane B exit $?" >> "$LOG/laneB.log"
python $S summarize > "$LOG/summarize.log" 2>&1
echo "done $?" >> "$LOG/summarize.log"

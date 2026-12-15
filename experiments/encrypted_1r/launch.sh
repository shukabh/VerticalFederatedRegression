#!/usr/bin/env bash
# Launch the one-release encrypted validation (reports/encrypted_1r/PREREGISTRATION.md) on at most two busy cores.
#   lane A: the encrypted chain I2 (160) ; I8 (160) ; P1 (60), one protocol run at a time (two processes, ~1 core).
#           Each configuration runs whether or not the previous one exited cleanly (a crash of one run is logged and
#           retried by the driver; a configuration that stops must not stop the others).
#   lane B: the plaintext comparator (10,000 per configuration), single-threaded
#   then:   summarize (after both lanes)
# Logs go to experiments/_work/encrypted_1r/.  Refuses to start with uncommitted tracked changes, without a tracked
# pre-registration, or while another launch holds the lock.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "uncommitted tracked changes; commit first" >&2; exit 1
fi
if ! git ls-files --error-unmatch reports/encrypted_1r/PREREGISTRATION.md >/dev/null 2>&1; then
    echo "reports/encrypted_1r/PREREGISTRATION.md is not a tracked file: commit the plan first" >&2; exit 1
fi
LOG=experiments/_work/encrypted_1r
mkdir -p "$LOG"
exec 9> "$LOG/.launch.lock"
if ! flock -n 9; then
    echo "another launch is running (lock $LOG/.launch.lock)" >&2; exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
S=experiments/encrypted_1r/encrypted_1r.py
echo "$(date '+%F %T') $(git rev-parse HEAD)" >> "$LOG/launch_head.txt"
( python $S run --cfg I2 --reps 160; echo "I2 exit $?"
  python $S run --cfg I8 --reps 160; echo "I8 exit $?"
  python $S run --cfg P1 --reps 60;  echo "P1 exit $?" ) >> "$LOG/chain.log" 2>&1 &
A=$!
( python $S plain --cfg I2 --reps 10000; echo "plain I2 exit $?"
  python $S plain --cfg I8 --reps 10000; echo "plain I8 exit $?"
  python $S plain --cfg P1 --reps 10000; echo "plain P1 exit $?" ) >> "$LOG/laneB.log" 2>&1 &
B=$!
set +e
wait $A; echo "chain exit $?" >> "$LOG/chain.log"
wait $B; echo "lane B exit $?" >> "$LOG/laneB.log"
python $S summarize > "$LOG/summarize.log" 2>&1
echo "done $?" >> "$LOG/summarize.log"

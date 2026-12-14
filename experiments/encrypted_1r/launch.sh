#!/usr/bin/env bash
# Launch the one-release encrypted validation (experiments/encrypted_1r/PLAN.md) on at most two busy cores.
#   lane A: the encrypted chain I2 (120) -> I8 (120) -> P1 (60), one protocol run at a time (two processes, ~1 core)
#   lane B: the plaintext comparator (10,000 per configuration), single-threaded
#   then:   summarize (after both lanes)
# Logs go to experiments/_work/encrypted_1r/.  Refuses to start with uncommitted tracked changes.  NOT TO BE RUN until
# PLAN.md is committed as reports/encrypted_1r/PREREGISTRATION.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "uncommitted tracked changes; commit first" >&2; exit 1
fi
if [ ! -f reports/encrypted_1r/PREREGISTRATION.md ]; then
    echo "reports/encrypted_1r/PREREGISTRATION.md missing: commit the plan first" >&2; exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG=experiments/_work/encrypted_1r
mkdir -p "$LOG"
S=experiments/encrypted_1r/encrypted_1r.py
git rev-parse HEAD > "$LOG/launch_head.txt"
( python $S run --cfg I2 --reps 120 && python $S run --cfg I8 --reps 120 && python $S run --cfg P1 --reps 60 ) \
    > "$LOG/chain.log" 2>&1 &
A=$!
( python $S plain --cfg I2 --reps 10000 && python $S plain --cfg I8 --reps 10000 && python $S plain --cfg P1 --reps 10000 ) \
    > "$LOG/laneB.log" 2>&1 &
B=$!
set +e
wait $A; echo "chain exit $?" >> "$LOG/chain.log"
wait $B; echo "lane B exit $?" >> "$LOG/laneB.log"
python $S summarize > "$LOG/summarize.log" 2>&1
echo done >> "$LOG/summarize.log"

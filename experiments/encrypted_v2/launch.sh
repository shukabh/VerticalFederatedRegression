#!/usr/bin/env bash
# Launch the pre-registered plan (reports/encrypted_v2/PREREGISTRATION.md, Amendment 2) on at most two busy cores.
#   lane A: the encrypted chain I2 (200) -> I8 (200) -> P1 (100), one protocol run at a time (two processes, ~1 core)
#   lane B: the plaintext comparator (10,000 per configuration), then the whole-error measurement, then the protein
#           reruns (one run at a time), each single-threaded
#   then:   summarize (after both lanes)
# Logs go to experiments/_work/encrypted_v2/.  Refuses to start on a working tree with uncommitted tracked changes.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "uncommitted tracked changes; commit first" >&2; exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG=experiments/_work/encrypted_v2
mkdir -p "$LOG"
S=experiments/encrypted_v2/encrypted_v2.py
git rev-parse HEAD > "$LOG/launch_head.txt"

( python $S run --cfg I2 --reps 200 && python $S run --cfg I8 --reps 200 && python $S run --cfg P1 --reps 100 ) \
    > "$LOG/chain.log" 2>&1 &
A=$!
( python $S plain --cfg I2 --reps 10000 && python $S plain --cfg I8 --reps 10000 && python $S plain --cfg P1 --reps 10000 \
  && python experiments/encrypted_v2/etot_measure.py --reps 3 \
  && for pp in zscore winsor2 blocknorm; do
       python implementation/bench/utility_runs.py real --dataset protein --eps 1 4 --reps 5 --workers 1 \
           --preproc $pp --outdir reports/encrypted_v2 || exit 1
     done ) > "$LOG/laneB.log" 2>&1 &
B=$!
set +e
wait $A; echo "chain exit $?" >> "$LOG/chain.log"
wait $B; echo "lane B exit $?" >> "$LOG/laneB.log"
python $S summarize > "$LOG/summarize.log" 2>&1
echo done >> "$LOG/summarize.log"

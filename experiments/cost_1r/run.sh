#!/usr/bin/env bash
# Cost runs of the one-release schedule against two releases (experiments/cost_1r/PLAN.md).  IDLE MACHINE ONLY.
# Resumable (completed repetitions are skipped).  Launch detached:
#   setsid nohup experiments/cost_1r/run.sh > experiments/_work/cost_1r/run.out 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "uncommitted tracked changes; commit first" >&2; exit 1
fi
LOG=experiments/_work/cost_1r
mkdir -p "$LOG"
PY=python3
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG/run.log"; }
step offline;    $PY experiments/cost_v2/precompute_quantiles.py --jobs 4 >> "$LOG/offline.log" 2>&1
step onerelease; $PY experiments/cost_v2/run_sweep.py --sweep onerelease >> "$LOG/onerelease.log" 2>&1
step analyze;    $PY experiments/cost_1r/analyze.py >> "$LOG/analyze.log" 2>&1
step done

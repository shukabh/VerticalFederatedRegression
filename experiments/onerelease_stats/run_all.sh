#!/usr/bin/env bash
# The counted one-release run (PLAN.md, Amendment A1).  Launch from anywhere:
#   setsid nohup bash experiments/onerelease_stats/run_all.sh > reports/onerelease_stats/log_run_all.txt 2>&1 &
# Each step is resumable (cells with a matching hash are skipped).  Logs: reports/onerelease_stats/log_*.txt.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$HERE/../../reports/onerelease_stats"
mkdir -p "$LOG"
unset ONEREL_SMOKE ONEREL_STREAM ONEREL_SEEDS ONEREL_TEST_RECHECK
export VFR_NATIVE_DIR="${VFR_NATIVE_DIR:-/home/user/VerticalFederatedRegression/implementation/vfr}"
W="${WORKERS:-3}"
cd "$HERE"
step() { echo "[$(date -Is)] start $1"; shift; "$@"; echo "[$(date -Is)] end (status $?)"; }
step synthetic   nice -n 19 python synthetic_1r.py run --workers "$W"      >> "$LOG/log_S.txt" 2>&1
step synthetic-s python synthetic_1r.py summarize                         >> "$LOG/log_S.txt" 2>&1
step baselines   nice -n 19 python baselines_1r.py run --workers "$W"      >> "$LOG/log_B.txt" 2>&1
step baselines-s python baselines_1r.py summarize                         >> "$LOG/log_B.txt" 2>&1
step real        nice -n 19 python real_coverage_1r.py run --workers "$W"  >> "$LOG/log_R.txt" 2>&1
step real-s      python real_coverage_1r.py summarize                     >> "$LOG/log_R.txt" 2>&1
step recheck-S   nice -n 19 python synthetic_1r.py recheck --workers "$W"     >> "$LOG/log_S_recheck.txt" 2>&1
step recheck-R   nice -n 19 python real_coverage_1r.py recheck --workers "$W" >> "$LOG/log_R_recheck.txt" 2>&1
step figures     python figures_1r.py                                     >> "$LOG/log_figures.txt" 2>&1
echo "[$(date -Is)] all done"

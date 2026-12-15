#!/usr/bin/env bash
# The counted run of the rescale study (reports/onerelease_rescale/PREREGISTRATION.md).  Launch from the repo root:
#   setsid nohup bash experiments/onerelease_rescale/run_all.sh > reports/onerelease_rescale/log_run_all.txt 2>&1 &
# The closed study's scripts run with ONEREL_STUDY=rescale (rescaled response, own report/work directories, base seed
# 20261217 for R; task B on the closed study's B seeds, see the pre-registration).  Every step is resumable: cells
# whose stored hash matches are skipped, so relaunching after an interruption continues where it stopped.  Refuses to
# start with uncommitted tracked changes, without a tracked pre-registration, if the seed check fails, or while
# another launch holds the lock.  Logs: reports/onerelease_rescale/log_*.txt; the HEAD of every launch is appended to
# reports/onerelease_rescale/launch_head.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "uncommitted tracked changes; commit first" >&2; exit 1
fi
if ! git ls-files --error-unmatch reports/onerelease_rescale/PREREGISTRATION.md >/dev/null 2>&1; then
    echo "reports/onerelease_rescale/PREREGISTRATION.md is not tracked: commit the plan first" >&2; exit 1
fi
LOG=reports/onerelease_rescale
mkdir -p "$LOG" experiments/_work/onerelease_rescale
exec 9> experiments/_work/onerelease_rescale/.launch.lock
if ! flock -n 9; then
    echo "another launch is running (lock experiments/_work/onerelease_rescale/.launch.lock)" >&2; exit 1
fi
unset ONEREL_SMOKE ONEREL_STREAM ONEREL_SEEDS ONEREL_TEST_RECHECK
export ONEREL_STUDY=rescale
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VFR_NATIVE_DIR="${VFR_NATIVE_DIR:-/home/user/VerticalFederatedRegression/implementation/vfr}"
W="${WORKERS:-3}"                  # never 4 on gas: 2.2 GB per p = 129 bootstrap
python experiments/onerelease_rescale/seeds_check.py > "$LOG/log_seeds.txt" 2>&1 \
    || { echo "seed check failed (see $LOG/log_seeds.txt)" >&2; exit 1; }
echo "$(date -Is) $(git rev-parse HEAD) workers=$W VFR_NATIVE_DIR=$VFR_NATIVE_DIR" >> "$LOG/launch_head.txt"
S=experiments/onerelease_stats
set +e                             # a failing step is logged; the next steps still run (each is resumable)
step() { echo "[$(date -Is)] start $1"; shift; "$@"; echo "[$(date -Is)] end (status $?)"; }
step baselines   nice -n 19 python $S/baselines_1r.py run --workers "$W"          >> "$LOG/log_B.txt" 2>&1
step baselines-s python $S/baselines_1r.py summarize                              >> "$LOG/log_B.txt" 2>&1
step real        nice -n 19 python $S/real_coverage_1r.py run --workers "$W"      >> "$LOG/log_R.txt" 2>&1
step real-s      python $S/real_coverage_1r.py summarize                          >> "$LOG/log_R.txt" 2>&1
step recheck-R   nice -n 19 python $S/real_coverage_1r.py recheck --workers "$W"  >> "$LOG/log_R_recheck.txt" 2>&1
step report      python experiments/onerelease_rescale/report_rs.py                >> "$LOG/log_report.txt" 2>&1
echo "[$(date -Is)] all done"

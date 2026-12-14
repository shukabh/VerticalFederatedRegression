#!/usr/bin/env bash
# All long runs of reports/cost_v2/PLAN.md, in order; resumable (each step skips completed repetitions).
# Launch detached (Bash background jobs of the agent environment die after 2 h):
#   setsid nohup experiments/cost_v2/run_all.sh > experiments/_work/cost_v2/run_all.out 2>&1 &
# Before a resume, kill leftover party processes: pkill -f 'multiprocessing.spawn' ; pkill -f comp_bench.py
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=experiments/_work/cost_v2
mkdir -p "$LOG"
PY=python3
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG/run_all.log"; }

# offline first, so that every publication benchmark (also p = 11 in nbar/zk) finds its quantile precomputed
step offline; $PY experiments/cost_v2/precompute_quantiles.py --jobs 4 >> "$LOG/offline.log" 2>&1
step nbar;    $PY experiments/cost_v2/run_sweep.py --sweep nbar  >> "$LOG/nbar.log" 2>&1
step zk;      $PY experiments/cost_v2/run_sweep.py --sweep zk    >> "$LOG/zk.log" 2>&1
step p;       $PY experiments/cost_v2/run_sweep.py --sweep p     >> "$LOG/p.log" 2>&1
step pcheck;  $PY experiments/cost_v2/run_sweep.py --sweep pcheck >> "$LOG/pcheck.log" 2>&1
step nR;      $PY experiments/cost_v2/run_sweep.py --sweep nR    >> "$LOG/nR.log" 2>&1
step wan;     $PY experiments/cost_v2/run_sweep.py --sweep wan   >> "$LOG/wan.log" 2>&1
step comp

count() {   # records for (n_scope, rep): "<uncontended> <all>"; truncated lines are skipped
  $PY - "$1" "$2" <<'EOF'
import json, os, sys
p = 'reports/cost_v2/raw/comp.jsonl'
ns, rep = int(sys.argv[1]), int(sys.argv[2])
rs = []
if os.path.exists(p):
    for line in open(p):
        try:
            rs.append(json.loads(line))
        except ValueError:
            pass
sel = [r for r in rs if r.get('n_scope') == ns and r.get('rep') == rep]
print(sum(1 for r in sel if not r.get('contended')), len(sel))
EOF
}
for rep in 0 1 2; do
  for ns in 1000000 2000000 4000000 10000000; do
    [ "$rep" = "2" ] && [ "$ns" -lt 4000000 ] && continue      # 3rd repetition only at the component-only sizes
    read -r ok all < <(count "$ns" "$rep")
    tries=0
    while [ "$ok" = "0" ] && [ $tries -le 2 ]; do
      $PY experiments/cost_v2/comp_bench.py --n_scope "$ns" --rep "$rep" >> "$LOG/comp.log" 2>&1
      rc=$?
      tries=$((tries + 1))
      prev_all=$all
      read -r ok all < <(count "$ns" "$rep")
      if [ "$all" = "$prev_all" ]; then                           # crashed without a record: do not retry
        echo "comp n_scope=$ns rep=$rep exited $rc without a record; not retried" | tee -a "$LOG/run_all.log"
        break
      fi
    done
  done
done
step done

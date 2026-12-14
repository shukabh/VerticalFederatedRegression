#!/usr/bin/env bash
# All long runs of reports/cost_v2/PLAN.md, in order; resumable (each step skips completed repetitions).
# Usage: experiments/cost_v2/run_all.sh  (from the repository root; logs in experiments/_work/cost_v2/)
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=experiments/_work/cost_v2
mkdir -p "$LOG"
PY=python3
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG/run_all.log"; }

step nbar;    $PY experiments/cost_v2/run_sweep.py --sweep nbar  >> "$LOG/nbar.log" 2>&1
step zk;      $PY experiments/cost_v2/run_sweep.py --sweep zk    >> "$LOG/zk.log" 2>&1
step offline; $PY experiments/cost_v2/precompute_quantiles.py --jobs 4 >> "$LOG/offline.log" 2>&1
step p;       $PY experiments/cost_v2/run_sweep.py --sweep p     >> "$LOG/p.log" 2>&1
step pcheck;  $PY experiments/cost_v2/run_sweep.py --sweep pcheck >> "$LOG/pcheck.log" 2>&1
step nR;      $PY experiments/cost_v2/run_sweep.py --sweep nR    >> "$LOG/nR.log" 2>&1
step wan;     $PY experiments/cost_v2/run_sweep.py --sweep wan   >> "$LOG/wan.log" 2>&1
step comp
for rep in 0 1; do
  for ns in 1000000 2000000 4000000 10000000; do
    n_done=$($PY - "$ns" "$rep" <<'EOF'
import json, os, sys
p = 'reports/cost_v2/raw/comp.jsonl'
ns, rep = int(sys.argv[1]), int(sys.argv[2])
rs = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
print(sum(1 for r in rs if r['n_scope'] == ns and r['rep'] == rep and not r.get('contended')))
EOF
)
    tries=0
    while [ "$n_done" = "0" ] && [ $tries -le 2 ]; do
      $PY experiments/cost_v2/comp_bench.py --n_scope "$ns" --rep "$rep" >> "$LOG/comp.log" 2>&1
      tries=$((tries + 1))
      n_done=$($PY -c "
import json,os
p='reports/cost_v2/raw/comp.jsonl'
rs=[json.loads(l) for l in open(p)] if os.path.exists(p) else []
print(sum(1 for r in rs if r['n_scope']==$ns and r['rep']==$rep and not r.get('contended')))")
    done
  done
done
step done

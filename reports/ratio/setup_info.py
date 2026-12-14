"""Per-dataset fold-0 quantities at eps=1: sigma1, sigma2, joint, p, dA, whether q is cached."""
import os, sys, json, math
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, '/home/user/VerticalFederatedRegression/experiments/v2_stats')
import baselines_real as br
import common2 as c2
from common2 import cs, ev, solve
import real_data as rdm
st = c2.setting('I')
cache = solve._read_cache(solve.R1_CACHE)
out = {}
for name in br.NAMES:
    D = rdm.Data(name)
    te, ref, m = D.split(0)
    Z, yz, yc, b, sy = ev.per_party_preprocess(D.F, D.y, ref, D.dR, 'blocknorm')
    cal = cs.calibrate(1.0, b['B_R'], b['B_O'], b['B_y'], D.dR, D.dO, st['f1'], delta=br.DELTA_B, n_bar_O=c2.n_bar_O_for(D.n))
    p = Z.shape[1]; dA = D.dR + 1
    key = solve._r1_key(dA, p - dA, st['alpha_L'], solve.r1_draws(st['alpha_L']), solve.R1_CONF, solve.R1_SEED)
    out[name] = dict(sigma1=cal['sigma1'], sigma2=cal['sigma2'], sigma_yy=cal['sigma_yy'], joint=cal['joint'], p=p, dA=dA,
                     q=cache[key]['ucb'] if key in cache else None, n=D.n)
    print(name, out[name], flush=True)
json.dump(out, open('/tmp/claude-0/s/738663870738/scratchpad/ratio/setup_info.json', 'w'), indent=1)

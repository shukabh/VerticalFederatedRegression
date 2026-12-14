"""Universal brackets for the ridge-ordering critical ratio, and the Gaussian-concentration bound on Pr[ordering reversed].
rho*(m) = (q + m) / (s (a + q + m) - a),  a = 2 theta* sqrt(p).  1/s <= rho*(m_W) <= rho*(m1) <= rho*(0)."""
import os, sys, json, math
sys.path.insert(0, '/home/user/VerticalFederatedRegression/experiments/v2_stats')
import numpy as np
import common2 as c2
from common2 import cs, solve
st = c2.setting('I')
d = json.load(open('per_dataset.json'))
rs = lambda q, a, s, m: (q + m) / (s * (a + q + m) - a) if s * (a + q + m) > a else math.inf
# synthetic population: p = 11, dA = 5, joint mode
p, dA = 11, 5
q = cs.r1_unit(p, dA, st); a = 5 * math.sqrt(p); s = math.sqrt(0.75)
W = solve.masked_noise(np.random.default_rng(3), 4000, p, dA, 1.0)
mW = float(np.linalg.eigvalsh(W)[:, -1].mean())
rho = 1119.3260387804876 / 1736.7556861101132
Dlo = q + a * rho - rho * s * (a + q)          # lower bound on (E lam - E lam_o)/sigma1 (threshold part only)
bound = math.exp(-Dlo ** 2 / (4 * (1 + (rho * s) ** 2)))
print(f'synthetic p=11 dA=5: q={q:.3f} a={a:.3f} s={s:.4f} mW={mW:.3f}  1/s={1/s:.3f} rho*(mW)={rs(q,a,s,mW):.3f} rho*(0)={rs(q,a,s,0):.3f}'
      f'  rho={rho:.3f}  (gamma-gamma_o)/sigma1={Dlo:.3f}  Pr[lam_o>lam] <= {bound:.4f}')
print('dataset rho 1/s rho*(mW) rho*(m1) rho*(0) | D/sigma1 (MC means) concentration bound Pr[order reversed]')
for n, r in sorted(d.items(), key=lambda kv: kv[1]['rho']):
    q, a, s, mW, m1 = r['q'], r['a'], r['s'], r['mW'], r['m1']
    D = (r['lam1_mean'] - r['lam2_mean'])
    b = math.exp(-D ** 2 / (4 * (r['sigma1'] ** 2 + r['sigma_o'] ** 2)))
    print(f"{n:14s} {r['rho']:.2f} {1/s:.3f} {rs(q,a,s,mW):.3f} {rs(q,a,s,m1):.3f} {rs(q,a,s,0):.3f} | {D/r['sigma1']:+.2f} {b:.3g}  (MC Pr[lam_o>=lam]={r['P_lam1_ge_lam2']:.2f})")

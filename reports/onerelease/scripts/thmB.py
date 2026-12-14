import numpy as np, math
from scipy.stats import norm
from core import *
N = np.sort(np.load('opnorm_draws.npy')); p = 11; sq = math.sqrt(p); q = Q_EX; a = 0.045
z = norm.ppf(1-a/2)
def aR_closed(e): return min(1.0, 2*math.exp(-max(e-2*sq, 0)**2/4)) if e > 2*sq else 1.0
def aR_mc(e): return 1 - np.searchsorted(N, e)/len(N)
def thmB(ts, Theta=0.0, kap=1.0, law='closed'):
    gam = 2*ts*sq + q; best = (np.inf,)
    for e in np.linspace(2.0, gam/2, 300):
        aR = aR_closed(e) if law == 'closed' else aR_mc(e)
        eta = e/(gam-e); Lr = (1+2*math.sqrt(2)*Theta)*math.log((gam+e)/(gam-e))
        for w in np.linspace(0.01, z-0.01, 300):
            rem = (eta/(1-eta))**2*kap*(sq+Theta*e)**2/w**2
            b = a + 2*w*norm.pdf(z-w) + 2*norm.pdf(z-w)/math.sqrt(2*math.pi)*Lr + aR + rem
            if b < best[0]: best = (b, e, w, aR, Lr)
    return best
print('Theorem B (one release, any regime, Psi=I branch), kappa_j=1')
for ts in [2.5, 5, 10, 20, 50, 100]:
    r0 = thmB(ts, 0.0); r0m = thmB(ts, 0.0, law='mc'); r1 = thmB(ts, 1.0, law='mc')
    print(ts, 'Theta=0 closed', round(r0[0], 4), ' Theta=0 MC-law', round(r0m[0], 4), ' Theta=1 MC-law', round(r1[0], 4), ' (e,varpi)=', np.round(r0m[1:3], 3))
print('S5(iii) at omega=p=11 for parity:', [round(S5_bound(t, om=11), 4) for t in [2.5, 5, 10, 20, 50, 100]])
print('S5(iii) at omega=1:', [round(S5_bound(t), 4) for t in [2.5, 5, 10, 20, 50, 100]])
